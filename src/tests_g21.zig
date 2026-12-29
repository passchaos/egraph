const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const eg = @import("root.zig");
const Id = eg.Id;
const rel = eg.relational;
const c = eg.c_abi;

// ============================================================================
// Pillar 1: Exact Multi-Objective Pareto Frontier DAG Extractor
// ============================================================================

const ParetoLang = union(enum) {
    input: u8,
    /// Non-convex 3-way kernel choices per stage:
    /// - fast_wide: latency=10, out=64, scratch=160 -> peak 288
    /// - mid_nonconvex: latency=17, out=64, scratch=96 -> peak 224 (strictly ABOVE chord between fast & slow!)
    /// - slow_tight: latency=20, out=64, scratch=32 -> peak 160
    fast_wide: [1]Id,
    mid_nonconvex: [1]Id,
    slow_tight: [1]Id,
    join: [2]Id,

    pub fn children(self: *const @This()) []const Id {
        return switch (self.*) {
            .input => &.{},
            .fast_wide => |*ch| ch,
            .mid_nonconvex => |*ch| ch,
            .slow_tight => |*ch| ch,
            .join => |*ch| ch,
        };
    }

    pub fn childrenMut(self: *@This()) []Id {
        return switch (self.*) {
            .input => &.{},
            .fast_wide => |*ch| ch,
            .mid_nonconvex => |*ch| ch,
            .slow_tight => |*ch| ch,
            .join => |*ch| ch,
        };
    }
};

const ParetoCost = struct {
    pub fn nodeCost(_: *const @This(), n: *const ParetoLang) f64 {
        return switch (n.*) {
            .input => 0.0,
            .fast_wide => 10.0,
            .mid_nonconvex => 17.0, // Non-convex interior Pareto point!
            .slow_tight => 20.0,
            .join => 1.0,
        };
    }

    pub fn outputBytes(_: *const @This(), n: *const ParetoLang) u64 {
        return switch (n.*) {
            .input => 64,
            .fast_wide, .mid_nonconvex, .slow_tight, .join => 64,
        };
    }

    pub fn scratchBytes(_: *const @This(), n: *const ParetoLang) u64 {
        return switch (n.*) {
            .input => 0,
            .fast_wide => 160,
            .mid_nonconvex => 96,
            .slow_tight => 32,
            .join => 0,
        };
    }

    pub fn nodeResource(_: *const @This(), n: *const ParetoLang) f64 {
        return switch (n.*) {
            .input => 0.0,
            .fast_wide => 16.0,
            .mid_nonconvex => 9.0,
            .slow_tight => 4.0,
            .join => 1.0,
        };
    }
};

test "G21 Exact Pareto Frontier finds non-convex interior points & matches brute-force oracle" {
    var g = eg.EGraph(ParetoLang, eg.NoAnalysis).init(testing.allocator);
    defer g.deinit();

    const x = try g.add(.{ .input = 0 });
    const f1 = try g.add(.{ .fast_wide = .{x} });
    const m1 = try g.add(.{ .mid_nonconvex = .{x} });
    const s1 = try g.add(.{ .slow_tight = .{x} });
    _ = try g.union_(f1, m1);
    _ = try g.union_(f1, s1);

    const f2 = try g.add(.{ .fast_wide = .{f1} });
    const m2 = try g.add(.{ .mid_nonconvex = .{f1} });
    const s2 = try g.add(.{ .slow_tight = .{f1} });
    _ = try g.union_(f2, m2);
    _ = try g.union_(f2, s2);
    _ = try g.rebuild();

    const cf = ParetoCost{};
    var frontier = try eg.extractParetoFrontier(
        ParetoLang,
        eg.NoAnalysis,
        ParetoCost,
        testing.allocator,
        &g,
        &cf,
        &.{g.find(f2)},
        .{},
    );
    defer frontier.deinit(testing.allocator);

    try testing.expect(frontier.is_complete);
    try testing.expect(frontier.verifyNonDominated());
    // Exact brute-force Pareto points over 2 stages:
    //  1) (fast, fast)   -> lat=20, peak=64+64+160=288
    //  2) (mid,  mid)    -> lat=34, peak=64+64+96 =224 (NON-CONVEX! missed by weighted sum!)
    //  3) (slow, slow)   -> lat=40, peak=64+64+32 =160
    try testing.expectEqual(@as(usize, 3), frontier.points.len);
    try testing.expectApproxEqAbs(@as(f64, 20.0), frontier.points[0].latency, 1e-9);
    try testing.expectEqual(@as(u64, 288), frontier.points[0].peak_bytes);
    try testing.expectApproxEqAbs(@as(f64, 34.0), frontier.points[1].latency, 1e-9);
    try testing.expectEqual(@as(u64, 224), frontier.points[1].peak_bytes);
    try testing.expectApproxEqAbs(@as(f64, 40.0), frontier.points[2].latency, 1e-9);
    try testing.expectEqual(@as(u64, 160), frontier.points[2].peak_bytes);

    // Query helpers!
    const b230 = frontier.bestUnderBudget(230).?;
    try testing.expectEqual(@as(u64, 224), b230.peak_bytes);
    try testing.expect(frontier.bestUnderBudget(100) == null);
    const l35 = frontier.bestUnderLatency(35.0).?;
    try testing.expectEqual(@as(u64, 224), l35.peak_bytes);

    // Also test cumulative resource Pareto frontier (`(latency, registers)`):
    // 2 stages: (20,32), (27,25), (30,20), (34,18), (37,13), (40,8) -> 6 non-dominated points!
    var rfront = try eg.extractResourceParetoFrontier(
        ParetoLang,
        eg.NoAnalysis,
        ParetoCost,
        testing.allocator,
        &g,
        &cf,
        &.{g.find(f2)},
        .{ .resource_step = 1.0 },
    );
    defer rfront.deinit(testing.allocator);
    try testing.expect(rfront.is_complete);
    try testing.expect(rfront.verifyNonDominated());
    try testing.expectEqual(@as(usize, 6), rfront.points.len);
    const exp_lat = [_]f64{ 20.0, 27.0, 30.0, 34.0, 37.0, 40.0 };
    const exp_res = [_]f64{ 32.0, 25.0, 20.0, 18.0, 13.0, 8.0 };
    for (rfront.points, exp_lat, exp_res) |pt, el, er| {
        try testing.expectApproxEqAbs(el, pt.latency, 1e-9);
        try testing.expectApproxEqAbs(er, pt.resource, 1e-9);
    }
}

test "G21 Relational Database exact Pareto Frontier extraction (extractRelationalParetoFrontier)" {
    var db = rel.Database.init(testing.allocator);
    defer db.deinit();

    const t_in = try db.addTable(.{ .name = "In", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b10, .merge = .union_val });
    const t_fast = try db.addTable(.{ .name = "Fast", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b11, .merge = .union_val });
    const t_mid = try db.addTable(.{ .name = "Mid", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b11, .merge = .union_val });
    const t_slow = try db.addTable(.{ .name = "Slow", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b11, .merge = .union_val });

    const x = try db.makeId();
    _ = try db.insert(t_in, &.{ 0, x });
    const f1 = try db.makeId();
    const m1 = try db.makeId();
    const s1 = try db.makeId();
    _ = try db.insert(t_fast, &.{ x, f1 });
    _ = try db.insert(t_mid, &.{ x, m1 });
    _ = try db.insert(t_slow, &.{ x, s1 });
    _ = try db.union_(f1, m1);
    _ = try db.union_(f1, s1);
    _ = try db.rebuild();

    const specs = [_]eg.TermTableSpec{
        .{ .table = t_in, .base_cost = 0.0, .output_bytes = 64, .scratch_bytes = 0 },
        .{ .table = t_fast, .base_cost = 10.0, .output_bytes = 64, .scratch_bytes = 160 },
        .{ .table = t_mid, .base_cost = 17.0, .output_bytes = 64, .scratch_bytes = 96 },
        .{ .table = t_slow, .base_cost = 20.0, .output_bytes = 64, .scratch_bytes = 32 },
    };
    var rf = try db.extractParetoFrontier(testing.allocator, &specs, &.{f1}, .{}, .{});
    defer rf.deinit(testing.allocator);

    try testing.expect(rf.is_complete);
    try testing.expect(rf.verifyNonDominated());
    try testing.expectEqual(@as(usize, 3), rf.points.len);
    try testing.expectEqual(@as(u64, 288), rf.points[0].peak_bytes);
    try testing.expectEqual(@as(u64, 224), rf.points[1].peak_bytes);
    try testing.expectEqual(@as(u64, 160), rf.points[2].peak_bytes);
}

fn oomParetoExtract(allocator: Allocator) !void {
    var g = eg.EGraph(ParetoLang, eg.NoAnalysis).init(allocator);
    defer g.deinit();
    const x = try g.add(.{ .input = 0 });
    const f1 = try g.add(.{ .fast_wide = .{x} });
    const m1 = try g.add(.{ .mid_nonconvex = .{x} });
    const s1 = try g.add(.{ .slow_tight = .{x} });
    _ = try g.union_(f1, m1);
    _ = try g.union_(f1, s1);
    _ = try g.rebuild();

    const cf = ParetoCost{};
    var fr = try eg.extractParetoFrontier(ParetoLang, eg.NoAnalysis, ParetoCost, allocator, &g, &cf, &.{g.find(f1)}, .{});
    defer fr.deinit(allocator);
    try testing.expectEqual(@as(usize, 3), fr.points.len);

    // Also cover C99 Pareto ABI path under OOM!
    const h = try c.createHandle(allocator);
    defer c.destroyHandle(h);
    const cx = try h.egraph.add(.{ .op = 0, .arity = 0 });
    const cf1 = try h.egraph.add(.{ .op = 1, .arity = 1, .children_buf = .{ cx, .invalid, .invalid, .invalid } });
    const cs1 = try h.egraph.add(.{ .op = 2, .arity = 1, .children_buf = .{ cx, .invalid, .invalid, .invalid } });
    _ = try h.egraph.union_(cf1, cs1);
    _ = try h.egraph.rebuild();
    const costs = [_]f64{ 0.0, 10.0, 20.0 };
    const outs = [_]u64{ 64, 64, 64 };
    const scrs = [_]u64{ 0, 160, 32 };
    var cres = try c.extractParetoWithAllocator(allocator, h, &.{@intFromEnum(cf1)}, &costs, &outs, &scrs, &.{}, .{});
    defer c.freeParetoResultWithAllocator(allocator, &cres);
    try testing.expectEqual(@as(usize, 2), cres.num_points);
}

test "OOM safety: G21 Exact Pareto Frontier & C99 egraph_extract_pareto" {
    try testing.checkAllAllocationFailures(testing.allocator, oomParetoExtract, .{});
}

// ============================================================================
// Pillar 2: O(delta) Checkpoint / Commit / Rollback on Database & AcEGraph
// ============================================================================

test "G21 Database O(delta) nested checkpoint / commitCheckpoint / rollback (inserts + semilattice + unions + deletes + subsumptions)" {
    var db = rel.Database.init(testing.allocator);
    defer db.deinit();

    const t_edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
    const t_cost = try db.addTable(.{ .name = "Cost", .arity = 2, .n_keys = 1, .merge = .min });
    const t_term = try db.addTable(.{ .name = "F", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b11, .merge = .union_val });

    const a = try db.makeId();
    const b = try db.makeId();
    const fa = try db.makeId();
    const fb = try db.makeId();
    _ = try db.insert(t_edge, &.{ 1, 2 });
    _ = try db.insert(t_edge, &.{ 2, 3 });
    _ = try db.insert(t_cost, &.{ 1, 50 });
    _ = try db.insert(t_cost, &.{ 2, 40 });
    _ = try db.insert(t_term, &.{ a, fa });
    _ = try db.insert(t_term, &.{ b, fb });
    _ = try db.rebuild();

    // Outer checkpoint 1
    const cp1 = try db.checkpoint();
    try testing.expectEqual(@as(usize, 1), db.checkpointDepth());

    // Mutate: insert, semilattice min-update, subsume, delete, union + congruence rebuild!
    _ = try db.insert(t_edge, &.{ 3, 4 });
    _ = try db.insert(t_cost, &.{ 1, 10 }); // lowers 50 -> 10
    _ = try db.subsumeKey(t_edge, &.{ 1, 2 });
    _ = try db.deleteKeyChecked(t_edge, &.{ 2, 3 });
    _ = try db.union_(a, b);
    _ = try db.rebuild();
    try testing.expectEqual(db.find(fa), db.find(fb));
    try testing.expectEqual(@as(u32, 10), db.getTable(t_cost).getCell(db.lookup(t_cost, &.{1}).?, 1));
    try testing.expectEqual(@as(usize, 1), db.getTable(t_edge).activeRowCount());

    // Nested checkpoint 2: commit inner into outer, then roll back outer!
    const cp2 = try db.checkpoint();
    try testing.expectEqual(@as(usize, 2), db.checkpointDepth());
    _ = try db.insert(t_cost, &.{ 1, 3 });
    _ = try db.insert(t_cost, &.{ 99, 7 });
    const t_tmp = try db.addTable(.{ .name = "Tmp", .arity = 1, .n_keys = 1 });
    _ = try db.insert(t_tmp, &.{123});
    try db.commitCheckpoint(cp2);
    try testing.expectEqual(@as(usize, 1), db.checkpointDepth());
    try testing.expectEqual(@as(u32, 3), db.getTable(t_cost).getCell(db.lookup(t_cost, &.{1}).?, 1));

    // Roll back outer cp1 -> MUST undo BOTH cp1 AND committed cp2 cleanly!
    try db.rollback(cp1);
    try testing.expectEqual(@as(usize, 0), db.checkpointDepth());
    try testing.expectEqual(@as(usize, 3), db.tables.items.len);
    try testing.expect(db.find(a) != db.find(b));
    try testing.expect(db.find(fa) != db.find(fb));
    try testing.expectEqual(@as(u32, 50), db.getTable(t_cost).getCell(db.lookup(t_cost, &.{1}).?, 1));
    try testing.expect(db.lookup(t_cost, &.{99}) == null);
    try testing.expectEqual(@as(usize, 2), db.getTable(t_edge).activeRowCount());
    try testing.expect(db.lookup(t_edge, &.{ 1, 2 }) != null);
    try testing.expect(db.lookup(t_edge, &.{ 2, 3 }) != null);
    try testing.expect(db.lookup(t_edge, &.{ 3, 4 }) == null);

    // Subsequent checkpoint + top-level commit keeps mutations!
    const cp3 = try db.checkpoint();
    _ = try db.insert(t_cost, &.{ 1, 12 });
    try db.commitCheckpoint(cp3);
    try testing.expectEqual(@as(usize, 0), db.checkpointDepth());
    try testing.expectEqual(@as(u32, 12), db.getTable(t_cost).getCell(db.lookup(t_cost, &.{1}).?, 1));
}

test "G21 AcEGraph O(delta) nested checkpoint / commitCheckpoint / rollback" {
    var ac = eg.AcEGraph.init(testing.allocator);
    defer ac.deinit();

    const op_add: u16 = 0;
    const op_sym: u16 = 1;
    const op_zero: u16 = 2;
    const z = try ac.addLeaf(op_zero, 0);
    try ac.registerAc(.{ .op = op_add, .identity = z });

    const a = try ac.addLeaf(op_sym, 'a');
    const b = try ac.addLeaf(op_sym, 'b');
    const c_id = try ac.addLeaf(op_sym, 'c');
    const sum_ab = try ac.addAc(op_add, &.{ a, b });
    const base_nodes = ac.nodeCount();
    const base_classes = ac.classCount();

    const cp1 = try ac.checkpoint();
    const sum_abc = try ac.addAc(op_add, &.{ sum_ab, c_id });
    _ = try ac.union_(c_id, z);
    _ = try ac.rebuild();
    // Since c == 0, Add(a, b, c) collapses to Add(a, b)!
    try testing.expectEqual(ac.find(sum_ab), ac.find(sum_abc));

    const cp2 = try ac.checkpoint();
    _ = try ac.union_(a, b);
    _ = try ac.rebuild();
    try testing.expectEqual(ac.find(a), ac.find(b));
    try ac.commitCheckpoint(cp2);

    try ac.rollback(cp1);
    try testing.expectEqual(@as(usize, 0), ac.checkpointDepth());
    try testing.expectEqual(base_nodes, ac.nodeCount());
    try testing.expectEqual(base_classes, ac.classCount());
    try testing.expect(ac.find(a) != ac.find(b));
    try testing.expect(ac.find(c_id) != ac.find(z));
    // Re-adding canonical Add(b, a) must STILL hit exact pre-checkpoint memo!
    const sum_ba = try ac.addAc(op_add, &.{ b, a });
    try testing.expectEqual(ac.find(sum_ab), ac.find(sum_ba));
    try testing.expectEqual(base_nodes, ac.nodeCount());
}

fn oomDbAndAcCheckpoint(allocator: Allocator) !void {
    var db = rel.Database.init(allocator);
    defer db.deinit();
    const t_c = try db.addTable(.{ .name = "C", .arity = 2, .n_keys = 1, .merge = .min });
    const t_f = try db.addTable(.{ .name = "F", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b11, .merge = .union_val });
    const x = try db.makeId();
    const y = try db.makeId();
    const fx = try db.makeId();
    const fy = try db.makeId();
    _ = try db.insert(t_c, &.{ 1, 100 });
    _ = try db.insert(t_f, &.{ x, fx });
    _ = try db.insert(t_f, &.{ y, fy });

    const cp = try db.checkpoint();
    _ = try db.insert(t_c, &.{ 1, 5 });
    _ = try db.insert(t_c, &.{ 2, 9 });
    _ = try db.subsumeKey(t_c, &.{1});
    _ = try db.union_(x, y);
    _ = try db.rebuild();
    try db.rollback(cp);
    try testing.expect(db.find(fx) != db.find(fy));
    try testing.expectEqual(@as(u32, 100), db.getTable(t_c).getCell(db.lookup(t_c, &.{1}).?, 1));

    var ac = eg.AcEGraph.init(allocator);
    defer ac.deinit();
    const z = try ac.addLeaf(2, 0);
    try ac.registerAc(.{ .op = 0, .identity = z });
    const a = try ac.addLeaf(1, 1);
    const b = try ac.addLeaf(1, 2);
    const ab = try ac.addAc(0, &.{ a, b });
    const acp = try ac.checkpoint();
    _ = try ac.union_(b, z);
    _ = try ac.rebuild();
    try ac.rollback(acp);
    try testing.expect(ac.find(ab) != ac.find(a));
}

test "OOM safety: G21 Database & AcEGraph O(delta) checkpoint / rollback" {
    try testing.checkAllAllocationFailures(testing.allocator, oomDbAndAcCheckpoint, .{});
}

// ============================================================================
// Pillar 3: Rule-Indexed Relational Congruence + Zero-Trust EGPRF02 Proofs
// ============================================================================

test "G21 Rule-indexed Relational Database emits congruence-compressed EGPRF02 verified by zero-trust ProofVerifier" {
    var db = rel.Database.init(testing.allocator);
    defer db.deinit();
    try db.enableProofs();

    const op_num: u16 = 0;
    const op_add: u16 = 1;
    const op_neg: u16 = 2;

    const t_num = try db.addTable(.{ .name = "Num", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b10, .merge = .union_val });
    const t_add = try db.addTable(.{ .name = "Add", .arity = 3, .n_keys = 2, .eq_sort_mask = 0b111, .merge = .union_val });
    const t_neg = try db.addTable(.{ .name = "Neg", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b11, .merge = .union_val });

    try db.registerProofTermTable(.{ .table = t_num, .op = op_num, .output_col = 1, .payload_col = 0, .child_col_mask = 0 });
    try db.registerProofTermTable(.{ .table = t_add, .op = op_add, .output_col = 2, .child_col_mask = 0b011 });
    try db.registerProofTermTable(.{ .table = t_neg, .op = op_neg, .output_col = 1, .child_col_mask = 0b01 });

    // Build shared diamond:
    //   z = Num(0), x = Num(7)
    //   s = Add(x, z)
    //   lhs_d = Add(Neg(s), Neg(s))  (diamond sharing Neg(s)!)
    //   rhs_d = Add(Neg(x), Neg(x))
    const z = try db.makeId();
    const x = try db.makeId();
    const s = try db.makeId();
    const ns = try db.makeId();
    const nx = try db.makeId();
    const lhs_d = try db.makeId();
    const rhs_d = try db.makeId();

    _ = try db.insert(t_num, &.{ 0, z });
    _ = try db.insert(t_num, &.{ 7, x });
    _ = try db.insert(t_add, &.{ x, z, s });
    _ = try db.insert(t_neg, &.{ s, ns });
    _ = try db.insert(t_neg, &.{ x, nx });
    _ = try db.insert(t_add, &.{ ns, ns, lhs_d });
    _ = try db.insert(t_add, &.{ nx, nx, rhs_d });

    // Declarative relational rule: Add(?v0, Num(0)) -> ?v0 (`rule.name = "add-zero"`!)
    const rules = [_]rel.RelationalRule{.{
        .name = "add-zero",
        .query = .{
            .atoms = &.{
                .{ .table = t_num, .terms = &.{ .{ .constant = 0 }, .{ .variable = 1 } } },
                .{ .table = t_add, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 } } },
            },
        },
        .actions = &.{
            .{ .union_vars = .{ 2, 0 } },
        },
    }};

    const stats = try db.runRules(&rules, 8);
    try testing.expect(stats.saturated);
    try testing.expectEqual(db.find(lhs_d), db.find(rhs_d));

    // Export EGPRF02 certificate & verify with UNMODIFIED 234-line zero-trust ProofVerifier
    // INCLUDING ground pattern soundness check for "add-zero"!
    var cert = try db.exportProofCert(testing.allocator, lhs_d, rhs_d);
    defer cert.deinit(testing.allocator);
    try testing.expectEqual(@as(u32, eg.proof_cert.format_version_v2), cert.version);
    try testing.expect(cert.reused_subproofs >= 1); // Diamond Neg(s)==Neg(x) sub-proof reused!

    const add_zero_lhs = [_]eg.proof_verifier.PatternNode{
        .{ .variable = 0 },
        .{ .app = .{ .op = op_num, .payload = 0 } },
        .{ .app = .{ .op = op_add, .children = &.{ 0, 1 } } },
    };
    const add_zero_rhs = [_]eg.proof_verifier.PatternNode{
        .{ .variable = 0 },
    };
    const rule_specs = [_]eg.VerifierRuleSpec{.{
        .name = "add-zero",
        .lhs = &add_zero_lhs,
        .rhs = &add_zero_rhs,
        .lhs_root = 2,
        .rhs_root = 0,
    }};

    const bytes = try eg.saveProofCert(testing.allocator, &cert);
    defer testing.allocator.free(bytes);

    const rep = try eg.verifyProofBytes(testing.allocator, bytes, &rule_specs);
    try testing.expectEqual(@as(u32, 2), rep.version);
    try testing.expect(rep.rule_steps_checked >= 1);
    try testing.expect(rep.cong_steps_checked >= 2);

    // 1-bit tamper MUST fail zero-trust SHA-256 verification!
    var tampered = try testing.allocator.dupe(u8, bytes);
    defer testing.allocator.free(tampered);
    tampered[tampered.len / 2] ^= 0x01;
    try testing.expectError(error.ChecksumMismatch, eg.verifyProofBytes(testing.allocator, tampered, &rule_specs));

    // Wrong rule spec MUST fail ground pattern verification!
    const bad_lhs = [_]eg.proof_verifier.PatternNode{
        .{ .variable = 0 },
        .{ .app = .{ .op = op_num, .payload = 99 } },
        .{ .app = .{ .op = op_add, .children = &.{ 0, 1 } } },
    };
    const bad_specs = [_]eg.VerifierRuleSpec{.{
        .name = "add-zero",
        .lhs = &bad_lhs,
        .rhs = &add_zero_rhs,
        .lhs_root = 2,
        .rhs_root = 0,
    }};
    try testing.expectError(error.RulePatternMismatch, eg.verifyProofBytes(testing.allocator, bytes, &bad_specs));
}

fn oomRelationalProof(allocator: Allocator) !void {
    const h = try c.createRelDb(allocator);
    defer c.destroyRelDb(h);
    try h.db.enableProofs();
    const t_num = try h.db.addTable(.{ .name = "Num", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b10, .merge = .union_val });
    const t_neg = try h.db.addTable(.{ .name = "Neg", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b11, .merge = .union_val });
    try h.db.registerProofTermTable(.{ .table = t_num, .op = 0, .output_col = 1, .payload_col = 0, .child_col_mask = 0 });
    try h.db.registerProofTermTable(.{ .table = t_neg, .op = 2, .output_col = 1, .child_col_mask = 0b01 });

    const a = try h.db.makeId();
    const b = try h.db.makeId();
    const na = try h.db.makeId();
    const nb = try h.db.makeId();
    _ = try h.db.insert(t_num, &.{ 1, a });
    _ = try h.db.insert(t_num, &.{ 2, b });
    _ = try h.db.insert(t_neg, &.{ a, na });
    _ = try h.db.insert(t_neg, &.{ b, nb });
    _ = try h.db.unionWithRule(a, b, "eq-ab");
    _ = try h.db.rebuild();

    const bytes = try c.relExportProofWithAllocator(allocator, h, na, nb);
    defer allocator.free(bytes);
    const vr = try c.verifyProofCertWithAllocator(allocator, bytes);
    try testing.expectEqual(@as(u32, 2), vr.version);
    try testing.expect(vr.cong_steps >= 1);
}

test "OOM safety: G21 Rule-indexed Relational EGPRF02 Proof Export & Zero-Trust Verification" {
    try testing.checkAllAllocationFailures(testing.allocator, oomRelationalProof, .{});
}

test "G21 SlottedEGraph O(delta) nested checkpoint / commitCheckpoint / rollback" {
    var sg = eg.SlottedEGraph.init(testing.allocator);
    defer sg.deinit();

    const s0 = eg.Slot.fromIndex(0);
    const s1 = eg.Slot.fromIndex(1);
    var a = try sg.add(.{ .op = 0, .direct_slots = &.{s0} });
    defer a.deinit(testing.allocator);
    var b = try sg.add(.{ .op = 0, .direct_slots = &.{s1} });
    defer b.deinit(testing.allocator);
    var pair = try sg.add(.{ .op = 2, .children = &.{ a, b } });
    defer pair.deinit(testing.allocator);

    const base_classes = sg.liveClassCount();
    const base_nodes = sg.nodeCount();
    const base_sym = sg.symmetryElementCount();

    const cp1 = try sg.checkpoint();
    // Self-union with swapped slots discovers Z2 symmetry, plus add & merge another node!
    var pair_swapped = try sg.add(.{ .op = 2, .children = &.{ b, a } });
    defer pair_swapped.deinit(testing.allocator);
    _ = try sg.unionApplied(pair, pair_swapped);
    _ = try sg.rebuild();
    try testing.expect(try sg.areEquiv(pair, pair_swapped));
    try testing.expect(sg.symmetryElementCount() > base_sym);

    const cp2 = try sg.checkpoint();
    var c_app = try sg.add(.{ .op = 3, .direct_slots = &.{s0} });
    defer c_app.deinit(testing.allocator);
    _ = try sg.unionApplied(a, c_app);
    _ = try sg.rebuild();
    try sg.commitCheckpoint(cp2);

    try sg.rollback(cp1);
    try testing.expectEqual(@as(usize, 0), sg.checkpointDepth());
    try testing.expectEqual(base_classes, sg.liveClassCount());
    try testing.expectEqual(base_nodes, sg.nodeCount());
    try testing.expectEqual(base_sym, sg.symmetryElementCount());
    // Re-adding alpha-equivalent `op=2(a, b)` still hits pre-checkpoint hashcons!
    var pair_again = try sg.add(.{ .op = 2, .children = &.{ a, b } });
    defer pair_again.deinit(testing.allocator);
    try testing.expect(try sg.areEquiv(pair, pair_again));
    try testing.expectEqual(base_classes, sg.liveClassCount());
}

fn oomSlottedCheckpoint(allocator: Allocator) !void {
    var sg = eg.SlottedEGraph.init(allocator);
    defer sg.deinit();
    const s0 = eg.Slot.fromIndex(0);
    const s1 = eg.Slot.fromIndex(1);
    var a = try sg.add(.{ .op = 0, .direct_slots = &.{s0} });
    defer a.deinit(allocator);
    var b = try sg.add(.{ .op = 1, .direct_slots = &.{s1} });
    defer b.deinit(allocator);
    var p = try sg.add(.{ .op = 2, .children = &.{ a, b } });
    defer p.deinit(allocator);
    const base_c = sg.liveClassCount();

    const cp = try sg.checkpoint();
    var p2 = try sg.add(.{ .op = 2, .children = &.{ b, a } });
    defer p2.deinit(allocator);
    _ = try sg.unionApplied(p, p2);
    _ = try sg.rebuild();
    try sg.rollback(cp);
    try testing.expectEqual(base_c, sg.liveClassCount());
}

test "OOM safety: G21 SlottedEGraph O(delta) checkpoint / rollback" {
    try testing.checkAllAllocationFailures(testing.allocator, oomSlottedCheckpoint, .{});
}
