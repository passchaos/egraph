const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const eg = @import("root.zig");
const Id = eg.Id;
const rel = eg.relational;
const c = eg.c_abi;

// ============================================================================
// 1. G19 Pillar 1: Low-RSS CompactMatchBuf + Monotone No-Op Elision & 1T==4T==8T
// ============================================================================

const CmpLang = union(enum) {
    num: i64,
    add: [2]Id,
    mul: [2]Id,
    neg: [1]Id,

    pub fn children(self: *const @This()) []const Id {
        return switch (self.*) {
            .num => &.{},
            .add => |*ch| ch,
            .mul => |*ch| ch,
            .neg => |*ch| ch,
        };
    }
    pub fn childrenMut(self: *@This()) []Id {
        return switch (self.*) {
            .num => &.{},
            .add => |*ch| ch,
            .mul => |*ch| ch,
            .neg => |*ch| ch,
        };
    }
};

fn buildCompactGraph(allocator: Allocator, n_blocks: usize) !eg.EGraph(CmpLang, eg.NoAnalysis) {
    var g = eg.EGraph(CmpLang, eg.NoAnalysis).init(allocator);
    errdefer g.deinit();
    const zero = try g.add(.{ .num = 0 });
    const one = try g.add(.{ .num = 1 });
    for (0..n_blocks) |i| {
        const x = try g.add(.{ .num = @intCast(i + 2) });
        const y = try g.add(.{ .num = @intCast(i + 10_002) });
        const a0 = try g.add(.{ .add = .{ x, zero } });
        const m1 = try g.add(.{ .mul = .{ a0, one } });
        const a2 = try g.add(.{ .add = .{ m1, y } });
        const n1 = try g.add(.{ .neg = .{a2} });
        _ = try g.add(.{ .neg = .{n1} });
    }
    return g;
}

test "G19 Low-RSS CompactMatchBuf + monotone no-op elision keeps exact BackoffScheduler & 1T==4T==8T parity" {
    const PN = eg.PatternNode(CmpLang);
    const RW = eg.Rewrite(CmpLang, eg.NoAnalysis);
    const v0 = eg.Var.fromIndex(0);
    const v1 = eg.Var.fromIndex(1);

    const l_a0 = [_]PN{ .{ .variable = v0 }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .add = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const r_x = [_]PN{.{ .variable = v0 }};
    const l_m1 = [_]PN{ .{ .variable = v0 }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .mul = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const l_nn = [_]PN{ .{ .variable = v0 }, .{ .enode = .{ .neg = .{Id.fromIndex(0)} } }, .{ .enode = .{ .neg = .{Id.fromIndex(1)} } } };
    const l_ac = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .add = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const r_ac = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .add = .{ Id.fromIndex(1), Id.fromIndex(0) } } } };
    const rules = [_]RW{
        RW.init("add-zero", .{ .nodes = &l_a0 }, .{ .nodes = &r_x }),
        RW.init("mul-one", .{ .nodes = &l_m1 }, .{ .nodes = &r_x }),
        RW.init("neg-neg", .{ .nodes = &l_nn }, .{ .nodes = &r_x }),
        RW.init("add-comm", .{ .nodes = &l_ac }, .{ .nodes = &r_ac }),
    };

    // Verify exact 1T == 4T == 8T parity under BOTH simple and backoff schedulers!
    for ([_]eg.runner.SchedulerConfig{ .simple, .{ .backoff = .{ .match_limit = 500, .ban_length = 2 } } }) |sched| {
        var g1 = try buildCompactGraph(testing.allocator, 250);
        defer g1.deinit();
        var r1 = try eg.Runner(CmpLang, eg.NoAnalysis).init(.{ .iter_limit = 4, .node_limit = 50_000, .scheduler = sched, .num_threads = 1 }).run(&g1, &rules);
        defer r1.deinit(testing.allocator);

        const p4 = try eg.parallel.ParallelPool.init(testing.allocator, 4);
        defer p4.deinit();
        var g4 = try buildCompactGraph(testing.allocator, 250);
        defer g4.deinit();
        var r4 = try eg.Runner(CmpLang, eg.NoAnalysis).init(.{ .iter_limit = 4, .node_limit = 50_000, .scheduler = sched, .num_threads = 4 }).runWithPool(&g4, &rules, p4);
        defer r4.deinit(testing.allocator);

        const p8 = try eg.parallel.ParallelPool.init(testing.allocator, 8);
        defer p8.deinit();
        var g8 = try buildCompactGraph(testing.allocator, 250);
        defer g8.deinit();
        var r8 = try eg.Runner(CmpLang, eg.NoAnalysis).init(.{ .iter_limit = 4, .node_limit = 50_000, .scheduler = sched, .num_threads = 8 }).runWithPool(&g8, &rules, p8);
        defer r8.deinit(testing.allocator);

        try testing.expectEqual(g1.nodeCount(), g4.nodeCount());
        try testing.expectEqual(g1.nodeCount(), g8.nodeCount());
        try testing.expectEqual(g1.classCount(), g4.classCount());
        try testing.expectEqual(g1.classCount(), g8.classCount());
        try testing.expectEqual(r1.total_matches, r4.total_matches);
        try testing.expectEqual(r1.total_matches, r8.total_matches);
    }
}

fn compactRunnerOomFixture(allocator: Allocator) !void {
    const PN = eg.PatternNode(CmpLang);
    const RW = eg.Rewrite(CmpLang, eg.NoAnalysis);
    const v0 = eg.Var.fromIndex(0);
    const v1 = eg.Var.fromIndex(1);
    const l_a0 = [_]PN{ .{ .variable = v0 }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .add = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const r_x = [_]PN{.{ .variable = v0 }};
    const l_ac = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .add = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const r_ac = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .add = .{ Id.fromIndex(1), Id.fromIndex(0) } } } };
    const rules = [_]RW{
        RW.init("add-zero", .{ .nodes = &l_a0 }, .{ .nodes = &r_x }),
        RW.init("add-comm", .{ .nodes = &l_ac }, .{ .nodes = &r_ac }),
    };
    var g = try buildCompactGraph(allocator, 8);
    defer g.deinit();
    var r = try eg.Runner(CmpLang, eg.NoAnalysis).init(.{ .iter_limit = 3, .node_limit = 5_000, .num_threads = 1 }).run(&g, &rules);
    defer r.deinit(allocator);
}

test "OOM safety: G19 CompactMatchBuf Runner saturation" {
    try testing.checkAllAllocationFailures(testing.allocator, compactRunnerOomFixture, .{});
}

// ============================================================================
// 2. G19 Pillar 2: Algebraic Semilattices (bit_or, interval_meet/join, custom) + DRed
// ============================================================================

fn gcdMerge(_: ?*anyopaque, a: rel.Value, b: rel.Value, _: *rel.RelUnionFind) rel.Value {
    var x = a;
    var y = b;
    while (y != 0) {
        const t = x % y;
        x = y;
        y = t;
    }
    return x;
}

fn verifyDbTableParity(a: *const rel.Database, b: *const rel.Database, tid: rel.TableId) !void {
    const ta = a.getTable(tid);
    const tb = b.getTable(tid);
    try testing.expectEqual(ta.activeRowCount(), tb.activeRowCount());
    var row_a: [rel.max_arity]rel.Value = undefined;
    var row_b: [rel.max_arity]rel.Value = undefined;
    for (0..ta.num_rows) |ri| {
        const r: rel.RowId = @intCast(ri);
        if (!ta.isAlive(r) or ta.isSubsumed(r)) continue;
        ta.getRow(r, &row_a);
        const rb = tb.lookupKey(row_a[0..ta.spec.n_keys]) orelse return error.TableParityMismatch;
        tb.getRow(rb, &row_b);
        try testing.expectEqualSlices(rel.Value, row_a[0..ta.spec.arity], row_b[0..tb.spec.arity]);
    }
}

test "G19 Algebraic semilattice merges (bit_or, interval_join/meet, custom GCD) in Database & cyclic DRed" {
    // Part A: Cyclic CFG Reaching-Definitions (`:merge bit_or`) with DRed edge retraction!
    {
        var db = rel.Database.init(testing.allocator);
        defer db.deinit();
        const edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
        const reach = try db.addTable(.{ .name = "Reach", .arity = 2, .n_keys = 1, .merge = .bit_or });
        // Cycle: 0 -> 1 -> 2 -> 1, plus 2 -> 3
        _ = try db.insert(edge, &.{ 0, 1 });
        _ = try db.insert(edge, &.{ 1, 2 });
        _ = try db.insert(edge, &.{ 2, 1 });
        _ = try db.insert(edge, &.{ 2, 3 });
        _ = try db.insert(reach, &.{ 0, 0b001 });
        _ = try db.insert(reach, &.{ 1, 0b010 });
        _ = try db.insert(reach, &.{ 2, 0b100 });

        const rules = [_]rel.RelationalRule{.{
            .name = "flow",
            .query = .{ .atoms = &.{
                .{ .table = reach, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 } } },
            } },
            .actions = &.{.{ .insert = .{ .table = reach, .args = &.{ .{ .variable = 2 }, .{ .variable = 1 } } } }},
        }};

        var dred = try db.beginDRedMaintenance(&rules, .{});
        defer dred.deinit();
        const rep0 = try dred.run(64);
        try testing.expect(rep0.saturated);

        // Before retraction: cycle merges all 3 bits into nodes 1, 2, 3!
        var rbuf: [2]rel.Value = undefined;
        db.getTable(reach).getRow(db.lookup(reach, &.{1}).?, &rbuf);
        try testing.expectEqual(@as(rel.Value, 0b111), rbuf[1]);
        db.getTable(reach).getRow(db.lookup(reach, &.{3}).?, &rbuf);
        try testing.expectEqual(@as(rel.Value, 0b111), rbuf[1]);

        // Retract back-edge `2 -> 1`: node 1 MUST shrink from `0b111` back to `0b011` while 2 & 3 stay `0b111`!
        try testing.expect(try dred.retractFact(edge, &.{ 2, 1 }));
        const rep1 = try dred.run(64);
        try testing.expect(rep1.saturated);

        // Compare against fresh database oracle!
        var fresh = rel.Database.init(testing.allocator);
        defer fresh.deinit();
        const fe = try fresh.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
        const fr = try fresh.addTable(.{ .name = "Reach", .arity = 2, .n_keys = 1, .merge = .bit_or });
        _ = try fresh.insert(fe, &.{ 0, 1 });
        _ = try fresh.insert(fe, &.{ 1, 2 });
        _ = try fresh.insert(fe, &.{ 2, 3 });
        _ = try fresh.insert(fr, &.{ 0, 0b001 });
        _ = try fresh.insert(fr, &.{ 1, 0b010 });
        _ = try fresh.insert(fr, &.{ 2, 0b100 });
        try testing.expect((try fresh.runRules(&rules, 64)).saturated);
        try verifyDbTableParity(&db, &fresh, reach);
        db.getTable(reach).getRow(db.lookup(reach, &.{1}).?, &rbuf);
        try testing.expectEqual(@as(rel.Value, 0b011), rbuf[1]);

        // Re-insert back-edge 2 -> 1 and retract 0 -> 1: bit 0 (value 1) MUST completely
        // vanish from the cyclic SCC 1 <-> 2 and node 3 (zero cyclic ghost bits)!
        try testing.expect(try dred.insertFact(edge, &.{ 2, 1 }));
        try testing.expect((try dred.run(64)).saturated);
        try testing.expect(try dred.retractFact(edge, &.{ 0, 1 }));
        try testing.expect((try dred.run(64)).saturated);
        db.getTable(reach).getRow(db.lookup(reach, &.{1}).?, &rbuf);
        try testing.expectEqual(@as(rel.Value, 0b110), rbuf[1]);
        db.getTable(reach).getRow(db.lookup(reach, &.{2}).?, &rbuf);
        try testing.expectEqual(@as(rel.Value, 0b110), rbuf[1]);
        db.getTable(reach).getRow(db.lookup(reach, &.{3}).?, &rbuf);
        try testing.expectEqual(@as(rel.Value, 0b110), rbuf[1]);
    }

    // Part B: Packed Interval Lattice (`interval_join` + `interval_add_vars` + `interval_meet`) + DRed!
    {
        try testing.expectEqual(rel.packInterval(5, 8), rel.intervalMeet(rel.packInterval(1, 8), rel.packInterval(5, 12)));
        try testing.expectEqual(rel.interval_empty, rel.intervalMeet(rel.packInterval(1, 4), rel.packInterval(5, 12)));
        try testing.expectEqual(rel.packInterval(-5, 20), rel.intervalJoin(rel.packInterval(-5, 2), rel.packInterval(10, 20)));
        try testing.expectEqual(rel.packInterval(3, 12), rel.intervalAdd(rel.packInterval(1, 5), rel.packInterval(2, 7)));

        var db = rel.Database.init(testing.allocator);
        defer db.deinit();
        const shift = try db.addTable(.{ .name = "Shift", .arity = 3, .n_keys = 3 });
        const range = try db.addTable(.{ .name = "Range", .arity = 2, .n_keys = 1, .merge = .interval_join });
        _ = try db.insert(range, &.{ 0, rel.packInterval(1, 3) });
        _ = try db.insert(range, &.{ 2, rel.packInterval(10, 12) });
        _ = try db.insert(shift, &.{ 0, 1, rel.packInterval(1, 2) }); // node 0 -> 1 adds [1,2] => [2,5]
        _ = try db.insert(shift, &.{ 2, 1, rel.packInterval(0, 8) }); // node 2 -> 1 adds [0,8] => [10,20]

        const rules = [_]rel.RelationalRule{.{
            .name = "prop-range",
            .query = .{ .atoms = &.{
                .{ .table = range, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = shift, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 }, .{ .variable = 3 } } },
            } },
            .actions = &.{.{ .insert = .{ .table = range, .args = &.{ .{ .variable = 2 }, .{ .interval_add_vars = .{ 1, 3 } } } } }},
        }};

        var dred = try db.beginDRedMaintenance(&rules, .{});
        defer dred.deinit();
        try testing.expect((try dred.run(32)).saturated);
        var rbuf: [2]rel.Value = undefined;
        db.getTable(range).getRow(db.lookup(range, &.{1}).?, &rbuf);
        try testing.expectEqual(rel.packInterval(2, 20), rbuf[1]);

        // Retract branch `2 -> 1`: node 1's interval MUST tighten exactly back to `[2, 5]`!
        try testing.expect(try dred.retractFact(shift, &.{ 2, 1, rel.packInterval(0, 8) }));
        try testing.expect((try dred.run(32)).saturated);
        db.getTable(range).getRow(db.lookup(range, &.{1}).?, &rbuf);
        try testing.expectEqual(rel.packInterval(2, 5), rbuf[1]);
    }

    // Part C: User-defined custom semilattice (`gcdMerge`, `is_semilattice = true`) inside DRed!
    {
        var db = rel.Database.init(testing.allocator);
        defer db.deinit();
        const edge = try db.addTable(.{ .name = "E", .arity = 2, .n_keys = 2 });
        const align_t = try db.addTable(.{
            .name = "Align",
            .arity = 2,
            .n_keys = 1,
            .merge = .{ .custom = .{ .func = gcdMerge, .is_semilattice = true } },
        });
        _ = try db.insert(edge, &.{ 0, 2 });
        _ = try db.insert(edge, &.{ 1, 2 });
        _ = try db.insert(align_t, &.{ 0, 128 });
        _ = try db.insert(align_t, &.{ 1, 96 });
        const rules = [_]rel.RelationalRule{.{
            .name = "prop-gcd",
            .query = .{ .atoms = &.{
                .{ .table = align_t, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 } } },
            } },
            .actions = &.{.{ .insert = .{ .table = align_t, .args = &.{ .{ .variable = 2 }, .{ .variable = 1 } } } }},
        }};
        var dred = try db.beginDRedMaintenance(&rules, .{});
        defer dred.deinit();
        try testing.expect((try dred.run(16)).saturated);
        var rbuf: [2]rel.Value = undefined;
        db.getTable(align_t).getRow(db.lookup(align_t, &.{2}).?, &rbuf);
        try testing.expectEqual(@as(rel.Value, 32), rbuf[1]); // gcd(128, 96) == 32!

        // Retract 96-aligned edge -> alignment recovers to 128!
        try testing.expect(try dred.retractFact(edge, &.{ 1, 2 }));
        try testing.expect((try dred.run(16)).saturated);
        db.getTable(align_t).getRow(db.lookup(align_t, &.{2}).?, &rbuf);
        try testing.expectEqual(@as(rel.Value, 128), rbuf[1]);
    }
}

fn semilatticeDredOomFixture(allocator: Allocator) !void {
    var db = rel.Database.init(allocator);
    defer db.deinit();
    const edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
    const reach = try db.addTable(.{ .name = "Reach", .arity = 2, .n_keys = 1, .merge = .bit_or });
    _ = try db.insert(edge, &.{ 0, 1 });
    _ = try db.insert(edge, &.{ 1, 2 });
    _ = try db.insert(edge, &.{ 2, 1 });
    _ = try db.insert(reach, &.{ 0, 1 });
    _ = try db.insert(reach, &.{ 1, 2 });
    _ = try db.insert(reach, &.{ 2, 4 });
    const rules = [_]rel.RelationalRule{.{
        .name = "flow",
        .query = .{ .atoms = &.{
            .{ .table = reach, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
            .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 } } },
        } },
        .actions = &.{.{ .insert = .{ .table = reach, .args = &.{ .{ .variable = 2 }, .{ .variable = 1 } } } }},
    }};
    var dred = try db.beginDRedMaintenance(&rules, .{});
    defer dred.deinit();
    _ = try dred.run(32);
    _ = try dred.retractFact(edge, &.{ 2, 1 });
    _ = try dred.run(32);
}

test "OOM safety: G19 Algebraic semilattice DRed maintenance (bit_or cyclic retraction)" {
    try testing.checkAllAllocationFailures(testing.allocator, semilatticeDredOomFixture, .{});
}

// ============================================================================
// 3. G19 Pillar 3: C99 Relational FreeJoin + Lattice ABI & Exhaustive OOM
// ============================================================================

fn cCustomGcd(_: ?*anyopaque, a: u32, b: u32) callconv(.c) u32 {
    var x = a;
    var y = b;
    while (y != 0) {
        const t = x % y;
        x = y;
        y = t;
    }
    return x;
}

fn cRowCounter(raw: ?*anyopaque, bindings: [*]const u32, num_vars: usize) callconv(.c) void {
    const sum_ptr: *usize = @ptrCast(@alignCast(raw.?));
    if (num_vars > 0) sum_ptr.* += bindings[0];
}

fn relCabiOomFixture(allocator: Allocator) !void {
    const db = try c.createRelDb(allocator);
    defer c.destroyRelDb(db);

    const t_edge = try c.relAddTableWithAllocator(db, "Edge", 2, 2, 0, c.EGRAPH_REL_MERGE_OVERWRITE, null, null);
    const t_align = try c.relAddTableWithAllocator(db, "Align", 2, 1, 0, c.EGRAPH_REL_MERGE_CUSTOM, cCustomGcd, null);
    const t_dead = try c.relAddTableWithAllocator(db, "Dead", 1, 1, 0, c.EGRAPH_REL_MERGE_OVERWRITE, null, null);

    _ = try db.db.insert(@enumFromInt(t_edge), &.{ 0, 1 });
    _ = try db.db.insert(@enumFromInt(t_edge), &.{ 1, 2 });
    _ = try db.db.insert(@enumFromInt(t_align), &.{ 0, 64 });
    _ = try db.db.insert(@enumFromInt(t_align), &.{ 1, 96 });
    _ = try db.db.insert(@enumFromInt(t_dead), &.{2});

    const a_terms = [_]c.EGraphRelTerm{ .{ .var_idx = 0 }, .{ .var_idx = 1 } };
    const e_terms = [_]c.EGraphRelTerm{ .{ .var_idx = 0 }, .{ .var_idx = 2 } };
    const atoms = [_]c.EGraphRelAtom{
        .{ .table_id = t_align, .num_terms = 2, .terms = &a_terms },
        .{ .table_id = t_edge, .num_terms = 2, .terms = &e_terms },
    };
    const args = [_]c.EGraphRelActionTerm{
        .{ .kind = 0, .v0 = 2 },
        .{ .kind = 0, .v0 = 1 },
    };
    const rules = [_]c.EGraphRelRule{.{
        .num_atoms = 2,
        .atoms = &atoms,
        .target_table = t_align,
        .num_args = 2,
        .args = &args,
    }};
    const rep = try c.relRunRulesWithAllocator(db, &rules, 16);
    try testing.expect(rep.saturated);

    // Query with anti-join `not_in Dead(?u)`: excludes node 2!
    const q_terms = [_]c.EGraphRelTerm{ .{ .var_idx = 0 }, .{ .var_idx = 1 } };
    const neg_terms = [_]c.EGraphRelTerm{.{ .var_idx = 0 }};
    const q_atoms = [_]c.EGraphRelAtom{.{ .table_id = t_align, .num_terms = 2, .terms = &q_terms }};
    const neg_atoms = [_]c.EGraphRelAtom{.{ .table_id = t_dead, .num_terms = 1, .terms = &neg_terms }};
    var sum: usize = 0;
    const cnt = try c.relQueryFreeJoinWithAllocator(db, &q_atoms, &.{}, &neg_atoms, cRowCounter, &sum);
    try testing.expectEqual(@as(usize, 2), cnt);
    try testing.expectEqual(@as(usize, 1), sum); // nodes 0 + 1
}

test "G19 C99 egraph_rel_* ABI: custom lattice merge, rule fixpoint, anti-join & FreeJoin" {
    try relCabiOomFixture(testing.allocator);
}

test "OOM safety: G19 C99 egraph_rel_* Relational & FreeJoin ABI" {
    try testing.checkAllAllocationFailures(testing.allocator, relCabiOomFixture, .{});
}
