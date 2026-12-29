const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const eg = @import("root.zig");
const Id = eg.Id;
const rel = eg.relational;
const c = eg.c_abi;

// ============================================================================
// 1. G20 Pillar 1: Unified Relational Database Tree & Exact Shared-DAG Extractor
// ============================================================================

fn buildSharedDiamondRelDb(allocator: Allocator) !struct {
    db: rel.Database,
    t_leaf: rel.TableId,
    t_heavy: rel.TableId,
    t_cheap: rel.TableId,
    t_join: rel.TableId,
    t_cost: rel.TableId,
    root: rel.Value,
} {
    var db = rel.Database.init(allocator);
    errdefer db.deinit();

    // Constructor tables: last column is produced e-class Value, earlier eq_sort cols are children.
    const t_leaf = try db.addTable(.{ .name = "Leaf", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b10 });
    const t_heavy = try db.addTable(.{ .name = "Heavy", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b11 });
    const t_cheap = try db.addTable(.{ .name = "Cheap", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b11 });
    const t_join = try db.addTable(.{ .name = "Join", .arity = 3, .n_keys = 2, .eq_sort_mask = 0b111 });
    const t_cost = try db.addTable(.{ .name = "LatCost", .arity = 2, .n_keys = 1, .merge = .min });

    const x = try db.makeId();
    _ = try db.insert(t_leaf, &.{ 1, x });

    // Shared subexpression `s` can be computed as `Heavy(x)` (cost 10) OR `Cheap(x)` (cost 6):
    const s = try db.makeId();
    _ = try db.insert(t_heavy, &.{ x, s });
    // Now create two outputs sharing `s`, PLUS an alternative independent path `Alt(x)` for root
    // that looks cheaper under tree cost (because tree cost double-counts `s`!) while DAG cost
    // shares `s` once!
    // Path 1 (shared): Join(s, s) where `s = Heavy(x)` (cost 6) + Join (cost 1)
    //   Tree cost = 1 + (6+1) + (6+1) = 15, Shared DAG cost = 1 + 6 + 1 = 8!
    // Path 2 (unshared alt): Cheap(x) directly -> cost 12 (Tree cost = 13 < 15, DAG cost = 13 > 8!)
    const s2 = try db.makeId();
    _ = try db.insert(t_cheap, &.{ x, s2 });
    const root = try db.makeId();
    _ = try db.insert(t_join, &.{ s, s, root });
    // Add a zero-cost cycle on `root` (`Join(root, root) -> root`) to verify cycle safety!
    _ = try db.insert(t_join, &.{ root, root, root });
    // Union `s2` with `root` so `root` has BOTH `Join(s, s)` (shared) AND `Cheap(x)` (unshared)!
    _ = try db.union_(root, s2);
    _ = try db.rebuild();

    // Optional lattice cost table adding +2 to class `x`.
    _ = try db.insert(t_cost, &.{ db.find(x), 2 });

    return .{
        .db = db,
        .t_leaf = t_leaf,
        .t_heavy = t_heavy,
        .t_cheap = t_cheap,
        .t_join = t_join,
        .t_cost = t_cost,
        .root = db.find(root),
    };
}

test "G20 Relational extractRelationalTree vs extractRelationalDagOptimal beats tree cost on shared DAG + cycles" {
    var fx = try buildSharedDiamondRelDb(testing.allocator);
    defer fx.db.deinit();

    const specs = [_]eg.TermTableSpec{
        .{ .table = fx.t_leaf, .base_cost = 1.0 },
        .{ .table = fx.t_heavy, .base_cost = 6.0 },
        .{ .table = fx.t_cheap, .base_cost = 12.0 },
        .{ .table = fx.t_join, .base_cost = 1.0 },
    };

    // Tree extractor double-counts `s` (`1 + 7 + 7 = 15`), so it picks `Cheap(x)` (cost `12 + 1 = 13`)!
    var tree = try fx.db.extractTree(testing.allocator, &specs, &.{fx.root}, .{});
    defer tree.deinit(testing.allocator);
    try testing.expect(tree.is_exact);
    try testing.expectEqual(@as(f64, 13.0), tree.total_cost);

    // Exact shared-DAG extractor shares `s` ONCE (`Join=1 + Heavy=6 + Leaf=1 = 8 < 13`)!
    var dag = try fx.db.extractDagOptimal(testing.allocator, &specs, &.{fx.root}, .{});
    defer dag.deinit(testing.allocator);
    try testing.expect(dag.is_exact);
    try testing.expectEqual(@as(f64, 8.0), dag.total_cost);
    try testing.expectEqual(@as(f64, 8.0), dag.dagCost());
    try testing.expectEqual(@as(usize, 3), dag.nodeCount());

    // With external `:merge min` lattice cost table (+2 on leaf `x`): DAG cost becomes `8 + 2 = 10`!
    var dag_lat = try fx.db.extractDagOptimal(testing.allocator, &specs, &.{fx.root}, .{
        .lattice_cost_table = fx.t_cost,
    });
    defer dag_lat.deinit(testing.allocator);
    try testing.expect(dag_lat.is_exact);
    try testing.expectEqual(@as(f64, 10.0), dag_lat.total_cost);
}

fn relExtractOomFixture(allocator: Allocator) !void {
    var fx = try buildSharedDiamondRelDb(allocator);
    defer fx.db.deinit();
    const specs = [_]eg.TermTableSpec{
        .{ .table = fx.t_leaf, .base_cost = 1.0 },
        .{ .table = fx.t_heavy, .base_cost = 6.0 },
        .{ .table = fx.t_cheap, .base_cost = 12.0 },
        .{ .table = fx.t_join, .base_cost = 1.0 },
    };
    var t = try fx.db.extractTree(allocator, &specs, &.{fx.root}, .{});
    defer t.deinit(allocator);
    var d = try fx.db.extractDagOptimal(allocator, &specs, &.{fx.root}, .{ .lattice_cost_table = fx.t_cost });
    defer d.deinit(allocator);
    try testing.expectEqual(@as(f64, 10.0), d.total_cost);
}

test "OOM safety: G20 Relational Tree & Optimal Shared-DAG extraction" {
    try testing.checkAllAllocationFailures(testing.allocator, relExtractOomFixture, .{});
}

// ============================================================================
// 2. G20 Pillar 2: Zero-Copy Streaming EGRPH03 Unified Snapshots + CLI + C99
// ============================================================================

const SnapLang = union(enum) {
    num: i64,
    add: [2]Id,
    mul: [2]Id,
    pub fn children(self: *const @This()) []const Id {
        return switch (self.*) {
            .num => &.{},
            .add => |*ch| ch,
            .mul => |*ch| ch,
        };
    }
    pub fn childrenMut(self: *@This()) []Id {
        return switch (self.*) {
            .num => &.{},
            .add => |*ch| ch,
            .mul => |*ch| ch,
        };
    }
};

fn egrph03OomFixture(allocator: Allocator) !void {
    var db = rel.Database.init(allocator);
    defer db.deinit();
    const t_edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2, .eq_sort_mask = 0b11 });
    const t_reach = try db.addTable(.{ .name = "Reach", .arity = 2, .n_keys = 1, .merge = .bit_or });
    const t_range = try db.addTable(.{ .name = "Range", .arity = 2, .n_keys = 1, .merge = .interval_join });
    const a = try db.makeId();
    const b = try db.makeId();
    const c_id = try db.makeId();
    _ = try db.insert(t_edge, &.{ a, b });
    _ = try db.insert(t_edge, &.{ b, c_id });
    _ = try db.subsumeKey(t_edge, &.{ b, c_id });
    _ = try db.insert(t_reach, &.{ a, 0b101 });
    _ = try db.insert(t_reach, &.{ a, 0b010 });
    _ = try db.insert(t_range, &.{ a, rel.packInterval(-3, 5) });
    _ = try db.insert(t_range, &.{ a, rel.packInterval(2, 19) });
    _ = try db.union_(b, c_id);
    _ = try db.rebuild();

    var g = eg.EGraph(SnapLang, eg.NoAnalysis).init(allocator);
    defer g.deinit();
    const n1 = try g.add(.{ .num = 10 });
    const n2 = try g.add(.{ .num = 20 });
    const s = try g.add(.{ .add = .{ n1, n2 } });
    const n30 = try g.add(.{ .num = 30 });
    _ = try g.union_(s, n30);
    _ = try g.rebuild();

    // Standalone DB EGRPH03 roundtrip
    const db_bytes = try eg.saveDatabaseSnapshot(allocator, &db);
    defer allocator.free(db_bytes);
    const any_hdr = try eg.verifyAnySnapshot(db_bytes);
    try testing.expect(any_hdr == .unified_v3);
    var loaded_db = try eg.loadDatabaseSnapshot(allocator, db_bytes);
    defer loaded_db.deinit();
    try testing.expectEqual(db.tables.items.len, loaded_db.tables.items.len);
    try testing.expectEqual(db.find(b), loaded_db.find(c_id));
    var rbuf: [2]rel.Value = undefined;
    loaded_db.getTable(t_reach).getRow(loaded_db.lookup(t_reach, &.{a}).?, &rbuf);
    try testing.expectEqual(@as(rel.Value, 0b111), rbuf[1]);
    loaded_db.getTable(t_range).getRow(loaded_db.lookup(t_range, &.{a}).?, &rbuf);
    try testing.expectEqual(rel.packInterval(-3, 19), rbuf[1]);
    try testing.expectEqual(@as(usize, 1), loaded_db.getTable(t_edge).subsumed_rows);

    // Unified EGraph + DB atomic EGRPH03 roundtrip
    const uni_bytes = try eg.saveUnifiedSnapshot(SnapLang, eg.NoAnalysis, allocator, &g, &db);
    defer allocator.free(uni_bytes);
    var uni = try eg.loadUnifiedSnapshot(SnapLang, eg.NoAnalysis, allocator, uni_bytes, .{});
    defer uni.egraph.deinit();
    defer uni.db.deinit();
    try testing.expect(uni.egraph.areEquivalent(s, n30));
    try testing.expectEqual(db.find(b), uni.db.find(c_id));
    try uni.egraph.checkInvariants();
}

test "G20 EGRPH03 streaming Database + Unified snapshots: roundtrip, tamper & truncation rejection" {
    try egrph03OomFixture(testing.allocator);

    // Tamper & truncation tests
    var db = rel.Database.init(testing.allocator);
    defer db.deinit();
    const t = try db.addTable(.{ .name = "T", .arity = 2, .n_keys = 1, .merge = .min });
    _ = try db.insert(t, &.{ 1, 42 });
    const bytes = try eg.saveDatabaseSnapshot(testing.allocator, &db);
    defer testing.allocator.free(bytes);

    // 1-bit flip -> ChecksumMismatch
    const bad = try testing.allocator.dupe(u8, bytes);
    defer testing.allocator.free(bad);
    bad[bad.len / 2] ^= 0x01;
    try testing.expectError(error.ChecksumMismatch, eg.verifyDatabaseSnapshot(bad));
    try testing.expectError(error.ChecksumMismatch, eg.loadDatabaseSnapshot(testing.allocator, bad));

    // Truncated -> TruncatedSnapshot
    try testing.expectError(error.TruncatedSnapshot, eg.verifyDatabaseSnapshot(bytes[0..20]));

    // CLI (save-db) / (verify-snapshot) / (load-db) roundtrip!
    var sess = eg.dsl.DslSession.init(testing.allocator);
    defer sess.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(testing.allocator);
    try sess.evalSource(
        \\(function Cost (i64) i64 :merge min)
        \\(set (Cost 1) 10)
        \\(set (Cost 1) 3)
        \\(save-db "mem.egdb")
        \\(verify-snapshot "mem.egdb")
        \\(set (Cost 1) 1)
        \\(load-db "mem.egdb")
        \\(check (Cost 1 3))
    , &out);
    try testing.expect(std.mem.indexOf(u8, out.items, "ok EGRPH03") != null);
}

test "OOM safety: G20 EGRPH03 Database & Unified Snapshot save/verify/load" {
    try testing.checkAllAllocationFailures(testing.allocator, egrph03OomFixture, .{});
}

// ============================================================================
// 3. G20 Pillar 3: O(delta) Push/Pop Checkpoint / Rollback / Commit + Speculative Runner
// ============================================================================

const SpecConstAnalysis = struct {
    pub const Data = ?i64;
    pub fn make(egraph: anytype, enode: *const SnapLang) Data {
        return switch (enode.*) {
            .num => |v| v,
            .add => |ch| if (egraph.classData(ch[0]).* != null and egraph.classData(ch[1]).* != null)
                egraph.classData(ch[0]).*.? +| egraph.classData(ch[1]).*.?
            else
                null,
            .mul => |ch| if (egraph.classData(ch[0]).* != null and egraph.classData(ch[1]).* != null)
                egraph.classData(ch[0]).*.? *| egraph.classData(ch[1]).*.?
            else
                null,
        };
    }
    pub fn merge(a: *Data, b: Data) eg.DidMerge {
        if (a.* == null and b != null) {
            a.* = b;
            return eg.DidMerge.left;
        }
        return eg.DidMerge.none;
    }
};

fn checkpointNestedFixture(allocator: Allocator) !void {
    var g = eg.EGraph(SnapLang, SpecConstAnalysis).init(allocator);
    defer g.deinit();

    const a = try g.add(.{ .num = 2 });
    const b = try g.add(.{ .num = 3 });
    const c_v = try g.add(.{ .num = 5 });
    const ab = try g.add(.{ .add = .{ a, b } });
    const root = try g.add(.{ .mul = .{ ab, c_v } });
    _ = try g.rebuild();
    try g.checkInvariants();

    const base_nodes = g.nodeCount();
    const base_classes = g.classCount();

    // Push outer checkpoint cp1
    const cp1 = try g.checkpoint();
    try testing.expectEqual(@as(usize, 1), g.checkpointDepth());

    // Speculative inner mutation 1 -> commit into cp1!
    const cp2 = try g.checkpoint();
    try testing.expectEqual(@as(usize, 2), g.checkpointDepth());
    const ba = try g.add(.{ .add = .{ b, a } });
    _ = try g.union_(ab, ba);
    _ = try g.rebuild();
    try g.checkInvariants();
    try testing.expect(g.areEquivalent(ab, ba));
    try g.commitCheckpoint(cp2);
    try testing.expectEqual(@as(usize, 1), g.checkpointDepth());
    try testing.expect(g.areEquivalent(ab, ba));

    // Speculative inner mutation 2 -> reject & rollback cp3 only!
    const cp3 = try g.checkpoint();
    const bad_z = try g.add(.{ .num = 999 });
    _ = try g.union_(root, bad_z);
    _ = try g.rebuild();
    try testing.expect(g.areEquivalent(root, bad_z));
    try g.rollback(cp3);
    try g.checkInvariants();
    // Inner committed cp2 (`ab == ba`) MUST still be alive, while `bad_z` is completely gone!
    try testing.expect(g.areEquivalent(ab, ba));
    try testing.expectEqual(@as(?Id, null), try g.lookup(.{ .num = 999 }));

    // Now roll back outer cp1 -> MUST revert BOTH cp1 and committed cp2 back to exact initial state!
    try g.rollback(cp1);
    try testing.expectEqual(@as(usize, 0), g.checkpointDepth());
    try g.checkInvariants();
    try testing.expectEqual(base_nodes, g.nodeCount());
    try testing.expectEqual(base_classes, g.classCount());
    try testing.expectEqual(@as(?Id, null), try g.lookup(.{ .add = .{ b, a } }));
    try testing.expectEqual(@as(?i64, 25), g.classData(root).*);
}

test "G20 Incremental O(delta) nested checkpoint / commitCheckpoint / rollback + Runner.runSpeculative" {
    try checkpointNestedFixture(testing.allocator);

    // Verify Runner.runSpeculative reject + accept cleanly!
    const PN = eg.PatternNode(SnapLang);
    const RW = eg.Rewrite(SnapLang, eg.NoAnalysis);
    const v0 = eg.Var.fromIndex(0);
    const v1 = eg.Var.fromIndex(1);
    const l_ac = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .add = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const r_ac = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .add = .{ Id.fromIndex(1), Id.fromIndex(0) } } } };
    const rules = [_]RW{RW.init("add-comm", .{ .nodes = &l_ac }, .{ .nodes = &r_ac })};

    var g = eg.EGraph(SnapLang, eg.NoAnalysis).init(testing.allocator);
    defer g.deinit();
    const x = try g.add(.{ .num = 1 });
    const y = try g.add(.{ .num = 2 });
    const xy = try g.add(.{ .add = .{ x, y } });
    _ = try g.rebuild();
    const n0 = g.nodeCount();

    const runner = eg.Runner(SnapLang, eg.NoAnalysis).init(.{ .iter_limit = 2, .node_limit = 100 });
    const Reject = struct {
        fn decide(_: void, _: *const eg.EGraph(SnapLang, eg.NoAnalysis), _: *const eg.RunReport) bool {
            return false;
        }
    };
    var res_rej = try runner.runSpeculative(&g, &rules, {}, Reject.decide);
    defer res_rej.report.deinit(testing.allocator);
    try testing.expect(!res_rej.accepted);
    try testing.expectEqual(n0, g.nodeCount());
    try testing.expectEqual(@as(?Id, null), try g.lookup(.{ .add = .{ y, x } }));
    try g.checkInvariants();

    const Accept = struct {
        fn decide(_: void, _: *const eg.EGraph(SnapLang, eg.NoAnalysis), _: *const eg.RunReport) bool {
            return true;
        }
    };
    var res_acc = try runner.runSpeculative(&g, &rules, {}, Accept.decide);
    defer res_acc.report.deinit(testing.allocator);
    try testing.expect(res_acc.accepted);
    try testing.expect(g.areEquivalent(xy, (try g.lookup(.{ .add = .{ y, x } })).?));
    try g.checkInvariants();
}

test "OOM safety: G20 Incremental O(delta) nested checkpoint/rollback/commit" {
    try testing.checkAllAllocationFailures(testing.allocator, checkpointNestedFixture, .{});
}

// ============================================================================
// 4. G20 C99 EGRPH03 & Relational Extract ABI Exhaustive OOM
// ============================================================================

fn cabiG20OomFixture(allocator: Allocator) !void {
    const db = try c.createRelDb(allocator);
    defer c.destroyRelDb(db);
    const t_leaf = try c.relAddTableWithAllocator(db, "Leaf", 2, 1, 0b10, c.EGRAPH_REL_MERGE_OVERWRITE, null, null);
    const t_heavy = try c.relAddTableWithAllocator(db, "Heavy", 2, 1, 0b11, c.EGRAPH_REL_MERGE_OVERWRITE, null, null);
    const t_join = try c.relAddTableWithAllocator(db, "Join", 3, 2, 0b111, c.EGRAPH_REL_MERGE_OVERWRITE, null, null);
    const x = try db.db.makeId();
    const s = try db.db.makeId();
    const r = try db.db.makeId();
    _ = try db.db.insert(@enumFromInt(t_leaf), &.{ 1, x });
    _ = try db.db.insert(@enumFromInt(t_heavy), &.{ x, s });
    _ = try db.db.insert(@enumFromInt(t_join), &.{ s, s, r });

    const bytes = try c.relSaveSnapshotWithAllocator(allocator, db);
    defer allocator.free(bytes);
    const loaded = try c.relLoadSnapshotWithAllocator(allocator, bytes);
    defer c.destroyRelDb(loaded);

    const specs = [_]c.EGraphRelTermSpec{
        .{ .table_id = t_leaf, .base_cost = 1.0 },
        .{ .table_id = t_heavy, .base_cost = 6.0 },
        .{ .table_id = t_join, .base_cost = 1.0 },
    };
    const rep = try c.relExtractDagWithAllocator(allocator, loaded, &specs, &.{r}, true, c.EGRAPH_INVALID_ID);
    try testing.expectEqual(@as(f64, 8.0), rep.total_cost);
    try testing.expectEqual(@as(c_int, 1), rep.is_exact);
}

test "OOM safety: G20 C99 egraph_rel_save/load_snapshot & egraph_rel_extract_dag" {
    try testing.checkAllAllocationFailures(testing.allocator, cabiG20OomFixture, .{});
}
