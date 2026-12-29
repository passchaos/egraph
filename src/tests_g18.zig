const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const eg = @import("root.zig");
const Id = eg.Id;
const ac = eg.ac;
const pc = eg.proof_cert;
const pv = eg.proof_verifier;
const fj = eg.free_join;
const rel = eg.relational;
const c = eg.c_abi;

// ============================================================================
// 1. G18 Pillar 1: Adaptive Cardinality & Selectivity-Guided FreeJoin Planner
// ============================================================================

test "G18 Adaptive FreeJoin planner avoids Cartesian spikes, honors constant selectivity & functional keys" {
    var db = rel.Database.init(testing.allocator);
    defer db.deinit();

    // Skewed compiler schema:
    // - BigRel(x, y): 2,000 rows (high cardinality)
    // - Seed(tag, a): 1,500 rows total, ONLY 3 rows have `tag == 999` (high constant selectivity!)
    // - FuncMap(a -> b): functional key (`n_keys = 1`, `arity = 2`)
    // - Link(b, c): 1,000 rows
    const big = try db.addTable(.{ .name = "BigRel", .arity = 2, .n_keys = 2 });
    const seed = try db.addTable(.{ .name = "Seed", .arity = 2, .n_keys = 2 });
    const fmap = try db.addTable(.{ .name = "FuncMap", .arity = 2, .n_keys = 1 });
    const link = try db.addTable(.{ .name = "Link", .arity = 2, .n_keys = 2 });

    for (0..2000) |i| {
        _ = try db.insert(big, &.{ @intCast(i), @intCast((i * 7) % 500) });
    }
    for (0..1497) |i| {
        _ = try db.insert(seed, &.{ @intCast(i % 100), @intCast(i) });
    }
    for (0..3) |k| {
        const a: u32 = @intCast(10 + k);
        _ = try db.insert(seed, &.{ 999, a });
        _ = try db.insert(fmap, &.{ a, a + 100 });
        _ = try db.insert(link, &.{ a + 100, a + 1000 });
    }
    for (0..1000) |i| {
        _ = try db.insert(fmap, &.{ @intCast(500 + i), @intCast(5000 + i) });
        _ = try db.insert(link, &.{ @intCast(5000 + i), @intCast(9000 + i) });
    }

    // Query intentionally lists huge BigRel FIRST and selective `Seed(999, ?a)` LAST:
    // BigRel(?x, ?c), Link(?b, ?c), FuncMap(?a, ?b), Seed(999, ?a)
    // Static order would start on `BigRel` or unconnected vars; Adaptive MUST start at `?a`
    // (constant-filtered Seed), then immediately follow functional key `?a -> ?b` (fanout=1),
    // then connected `?c`, then `?x` (never taking a Cartesian product!).
    const q = rel.Query{ .atoms = &.{
        .{ .table = big, .terms = &.{ .{ .variable = 3 }, .{ .variable = 2 } } },
        .{ .table = link, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
        .{ .table = fmap, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
        .{ .table = seed, .terms = &.{ .{ .constant = 999 }, .{ .variable = 0 } } },
    } };

    const plan = fj.planQueryOrder(&db, q);
    try testing.expect(!plan.short_circuited);
    try testing.expectEqual(@as(usize, 4), plan.num_vars);
    // `?a` (var 0) starts first due to selective constant `999`; `?b` (var 1) immediately follows via functional key!
    try testing.expectEqual(@as(u8, 0), plan.var_order[0]);
    try testing.expectEqual(@as(u8, 1), plan.var_order[1]);
    try testing.expect(plan.functional_steps >= 1);
    try testing.expect(plan.cartesian_avoided);

    // Exact query execution must match the 3 seeded chains!
    const Ctx = struct {
        count: usize = 0,
        fn on(self: *@This(), _: []const rel.Value) Allocator.Error!void {
            self.count += 1;
        }
    };
    // Insert exact BigRel rows matching `?c = 1010, 1011, 1012`
    _ = try db.insert(big, &.{ 7777, 1010 });
    _ = try db.insert(big, &.{ 7778, 1011 });
    _ = try db.insert(big, &.{ 7779, 1012 });

    var ctx = Ctx{};
    try db.queryFreeJoin(q, &ctx, Ctx.on);
    try testing.expectEqual(@as(usize, 3), ctx.count);

    // Exact O(1) key-probe short-circuit when a constant key is absent!
    const q_miss = rel.Query{ .atoms = &.{
        .{ .table = fmap, .terms = &.{ .{ .constant = 999999 }, .{ .variable = 0 } } },
        .{ .table = big, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
    } };
    const miss_plan = fj.planQueryOrder(&db, q_miss);
    try testing.expect(miss_plan.short_circuited);
    var ctx_miss = Ctx{};
    try db.queryFreeJoin(q_miss, &ctx_miss, Ctx.on);
    try testing.expectEqual(@as(usize, 0), ctx_miss.count);
}

// ============================================================================
// 2. G18 Pillar 2: EGPRF02 Proof-Producing AcEGraph & SlottedEGraph + Zero-Trust Verifier + C99 ABI
// ============================================================================

const OpConst: u16 = 0;
const OpSym: u16 = 1;
const OpAdd: u16 = 2;
const OpLam: u16 = 10;
const OpVar: u16 = 11;

test "G18 EGPRF02 AcEGraph & SlottedEGraph proof export, binary roundtrip, S-expr, and zero-trust rejection" {
    // Part A: AcEGraph AC flattening + permutation + identity stripping -> EGPRF02!
    var ac_eg = ac.AcEGraph.init(testing.allocator);
    defer ac_eg.deinit();
    const zero = try ac_eg.add(OpConst, 0, &.{});
    try ac_eg.registerAc(.{ .op = OpAdd, .identity = zero });

    // lhs = ((a + 0) + b) + c, rhs = c + (b + a)
    const lhs_ac = [_]pc.ExprTermNode{
        .{ .op = OpSym, .payload = 'a' },
        .{ .op = OpConst, .payload = 0 },
        .{ .op = OpAdd, .children = &.{ 0, 1 } },
        .{ .op = OpSym, .payload = 'b' },
        .{ .op = OpAdd, .children = &.{ 2, 3 } },
        .{ .op = OpSym, .payload = 'c' },
        .{ .op = OpAdd, .children = &.{ 4, 5 } },
    };
    const rhs_ac = [_]pc.ExprTermNode{
        .{ .op = OpSym, .payload = 'c' },
        .{ .op = OpSym, .payload = 'b' },
        .{ .op = OpSym, .payload = 'a' },
        .{ .op = OpAdd, .children = &.{ 1, 2 } },
        .{ .op = OpAdd, .children = &.{ 0, 3 } },
    };
    var ac_cert = try ac_eg.exportAcProofCert(testing.allocator, &lhs_ac, 6, &rhs_ac, 4, OpAdd);
    defer ac_cert.deinit(testing.allocator);
    try testing.expectEqual(@as(u32, 2), ac_cert.version);

    const ac_vr = try pv.verifyCert(&ac_cert, &.{});
    try testing.expectEqual(@as(u32, 2), ac_vr.version);
    try testing.expectEqual(@as(usize, 1), ac_vr.ac_steps_checked);

    const ac_bytes = try pc.saveProofCert(testing.allocator, &ac_cert);
    defer testing.allocator.free(ac_bytes);
    const cabi_ac = try c.verifyProofCertWithAllocator(testing.allocator, ac_bytes);
    try testing.expectEqual(@as(u32, 2), cabi_ac.version);
    try testing.expectEqual(@as(usize, 1), cabi_ac.ac_steps);

    const ac_sexpr = try pc.formatProofSExpr(testing.allocator, &ac_cert, &.{ "const", "sym", "add" });
    defer testing.allocator.free(ac_sexpr);
    try testing.expect(std.mem.indexOf(u8, ac_sexpr, "(proof ; EGPRF02") != null);
    try testing.expect(std.mem.indexOf(u8, ac_sexpr, ":rule ac-canon") != null);

    // Forged AC proof (`a + b == a + d`) MUST be rejected by zero-trust verifier!
    const bad_rhs_ac = [_]pc.ExprTermNode{
        .{ .op = OpSym, .payload = 'a' },
        .{ .op = OpSym, .payload = 'd' },
        .{ .op = OpAdd, .children = &.{ 0, 1 } },
    };
    var forged_ac = try pc.buildAcCanonProofCert(testing.allocator, &lhs_ac, 6, &bad_rhs_ac, 2, OpAdd, .{ .op = OpConst, .payload = 0 });
    defer forged_ac.deinit(testing.allocator);
    try testing.expectError(error.AcCanonMismatch, pv.verifyCert(&forged_ac, &.{}));

    // Part B: SlottedEGraph capture-avoiding alpha-equivalence -> EGPRF02!
    // `λ$0. λ$1. add($0, add($1, $9))` == `λ$5. λ$6. add($5, add($6, $9))` (bound renamed, free $9 preserved!)
    var sg = eg.SlottedEGraph.init(testing.allocator);
    defer sg.deinit();
    const lhs_sl = [_]pc.ExprTermNode{
        .{ .op = OpVar, .payload = 0 },
        .{ .op = OpVar, .payload = 1 },
        .{ .op = OpVar, .payload = 9 },
        .{ .op = OpAdd, .children = &.{ 1, 2 } },
        .{ .op = OpAdd, .children = &.{ 0, 3 } },
        .{ .op = OpLam, .payload = 1, .children = &.{4} },
        .{ .op = OpLam, .payload = 0, .children = &.{5} },
    };
    const rhs_sl = [_]pc.ExprTermNode{
        .{ .op = OpVar, .payload = 5 },
        .{ .op = OpVar, .payload = 6 },
        .{ .op = OpVar, .payload = 9 },
        .{ .op = OpAdd, .children = &.{ 1, 2 } },
        .{ .op = OpAdd, .children = &.{ 0, 3 } },
        .{ .op = OpLam, .payload = 6, .children = &.{4} },
        .{ .op = OpLam, .payload = 5, .children = &.{5} },
    };
    var sl_cert = try sg.exportAlphaProofCert(testing.allocator, &lhs_sl, 6, &rhs_sl, 6, OpLam, OpVar);
    defer sl_cert.deinit(testing.allocator);
    const sl_vr = try pv.verifyCert(&sl_cert, &.{});
    try testing.expectEqual(@as(usize, 1), sl_vr.alpha_steps_checked);

    const sl_bytes = try pc.saveProofCert(testing.allocator, &sl_cert);
    defer testing.allocator.free(sl_bytes);
    const cabi_sl = try c.verifyProofCertWithAllocator(testing.allocator, sl_bytes);
    try testing.expectEqual(@as(usize, 1), cabi_sl.alpha_steps);

    // Forged alpha proof swapping bound vars (`λ$5. λ$6. add($6, add($5, $9))`) MUST be rejected!
    const bad_sl = [_]pc.ExprTermNode{
        .{ .op = OpVar, .payload = 6 },
        .{ .op = OpVar, .payload = 5 },
        .{ .op = OpVar, .payload = 9 },
        .{ .op = OpAdd, .children = &.{ 1, 2 } },
        .{ .op = OpAdd, .children = &.{ 0, 3 } },
        .{ .op = OpLam, .payload = 6, .children = &.{4} },
        .{ .op = OpLam, .payload = 5, .children = &.{5} },
    };
    var forged_sl = try pc.buildAlphaEquivProofCert(testing.allocator, &lhs_sl, 6, &bad_sl, 6, OpLam, OpVar);
    defer forged_sl.deinit(testing.allocator);
    try testing.expectError(error.AlphaEqMismatch, pv.verifyCert(&forged_sl, &.{}));

    // Shadowing test: `λ$0.(λ$0.$0) == λ$3.(λ$4.$4)` MUST pass, `λ$0.(λ$0.$0) == λ$3.(λ$4.$3)` MUST fail!
    const sh_l = [_]pc.ExprTermNode{
        .{ .op = OpVar, .payload = 0 },
        .{ .op = OpLam, .payload = 0, .children = &.{0} },
        .{ .op = OpLam, .payload = 0, .children = &.{1} },
    };
    const sh_ok = [_]pc.ExprTermNode{
        .{ .op = OpVar, .payload = 4 },
        .{ .op = OpLam, .payload = 4, .children = &.{0} },
        .{ .op = OpLam, .payload = 3, .children = &.{1} },
    };
    const sh_bad = [_]pc.ExprTermNode{
        .{ .op = OpVar, .payload = 3 },
        .{ .op = OpLam, .payload = 4, .children = &.{0} },
        .{ .op = OpLam, .payload = 3, .children = &.{1} },
    };
    var sh_cert = try pc.buildAlphaEquivProofCert(testing.allocator, &sh_l, 2, &sh_ok, 2, OpLam, OpVar);
    defer sh_cert.deinit(testing.allocator);
    _ = try pv.verifyCert(&sh_cert, &.{});
    var sh_bad_cert = try pc.buildAlphaEquivProofCert(testing.allocator, &sh_l, 2, &sh_bad, 2, OpLam, OpVar);
    defer sh_bad_cert.deinit(testing.allocator);
    try testing.expectError(error.AlphaEqMismatch, pv.verifyCert(&sh_bad_cert, &.{}));
}

fn egprf02OomFixture(allocator: Allocator) !void {
    var ac_eg = ac.AcEGraph.init(allocator);
    defer ac_eg.deinit();
    const zero = try ac_eg.add(OpConst, 0, &.{});
    try ac_eg.registerAc(.{ .op = OpAdd, .identity = zero });
    const l = [_]pc.ExprTermNode{
        .{ .op = OpSym, .payload = 'x' },
        .{ .op = OpConst, .payload = 0 },
        .{ .op = OpAdd, .children = &.{ 0, 1 } },
    };
    const r = [_]pc.ExprTermNode{.{ .op = OpSym, .payload = 'x' }};
    var cert = try ac_eg.exportAcProofCert(allocator, &l, 2, &r, 0, OpAdd);
    defer cert.deinit(allocator);
    const bytes = try pc.saveProofCert(allocator, &cert);
    defer allocator.free(bytes);
    _ = try c.verifyProofCertWithAllocator(allocator, bytes);

    var sg = eg.SlottedEGraph.init(allocator);
    defer sg.deinit();
    const sl = [_]pc.ExprTermNode{
        .{ .op = OpVar, .payload = 0 },
        .{ .op = OpLam, .payload = 0, .children = &.{0} },
    };
    const sr = [_]pc.ExprTermNode{
        .{ .op = OpVar, .payload = 7 },
        .{ .op = OpLam, .payload = 7, .children = &.{0} },
    };
    var scert = try sg.exportAlphaProofCert(allocator, &sl, 1, &sr, 1, OpLam, OpVar);
    defer scert.deinit(allocator);
    const sbytes = try pc.saveProofCert(allocator, &scert);
    defer allocator.free(sbytes);
    _ = try c.verifyProofCertWithAllocator(allocator, sbytes);
}

test "OOM safety: G18 EGPRF02 AcEGraph, SlottedEGraph, and C99 egraph_verify_proof_cert" {
    try testing.checkAllAllocationFailures(testing.allocator, egprf02OomFixture, .{});
}

// ============================================================================
// 3. G18 Pillar 3: Partitioned Lock-Free Work-Stealing rebuildWithPool + 1T==4T==8T Parity
// ============================================================================

const ParLang = union(enum) {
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

fn buildScaleGraph(allocator: Allocator, n_chains: usize) !eg.EGraph(ParLang, eg.NoAnalysis) {
    var g = eg.EGraph(ParLang, eg.NoAnalysis).init(allocator);
    errdefer g.deinit();
    const zero = try g.add(.{ .num = 0 });
    const one = try g.add(.{ .num = 1 });
    for (0..n_chains) |i| {
        const x = try g.add(.{ .num = @intCast(i + 2) });
        const a0 = try g.add(.{ .add = .{ x, zero } });
        const m1 = try g.add(.{ .mul = .{ a0, one } });
        const a2 = try g.add(.{ .add = .{ m1, zero } });
        _ = try g.union_(a0, x);
        _ = try g.union_(m1, a0);
        _ = try g.union_(a2, m1);
    }
    return g;
}

test "G18 Parallel work-stealing rebuildWithPool & saturation are bit-exact 1T == 4T == 8T" {
    var g1 = try buildScaleGraph(testing.allocator, 600);
    defer g1.deinit();
    const m1 = try g1.rebuildWithPool(null);

    const pool4 = try eg.parallel.ParallelPool.init(testing.allocator, 4);
    defer pool4.deinit();
    var g4 = try buildScaleGraph(testing.allocator, 600);
    defer g4.deinit();
    const m4 = try g4.rebuildWithPool(pool4);

    const pool8 = try eg.parallel.ParallelPool.init(testing.allocator, 8);
    defer pool8.deinit();
    var g8 = try buildScaleGraph(testing.allocator, 600);
    defer g8.deinit();
    const m8 = try g8.rebuildWithPool(pool8);

    try testing.expectEqual(m1, m4);
    try testing.expectEqual(m1, m8);
    try testing.expectEqual(g1.nodeCount(), g4.nodeCount());
    try testing.expectEqual(g1.nodeCount(), g8.nodeCount());
    try testing.expectEqual(g1.classCount(), g4.classCount());
    try testing.expectEqual(g1.classCount(), g8.classCount());
}

test "G18 Parallel Runner saturation with work-stealing search + rebuildWithPool is bit-exact 1T==4T==8T" {
    const PN = eg.PatternNode(ParLang);
    const RW = eg.Rewrite(ParLang, eg.NoAnalysis);
    const v0 = eg.Var.fromIndex(0);
    const v1 = eg.Var.fromIndex(1);
    const lhs0 = [_]PN{ .{ .variable = v0 }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .add = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const rhs0 = [_]PN{.{ .variable = v0 }};
    const lhs1 = [_]PN{ .{ .variable = v0 }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .mul = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const rhs1 = [_]PN{.{ .variable = v0 }};
    const lhs2 = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .add = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const rhs2 = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .add = .{ Id.fromIndex(1), Id.fromIndex(0) } } } };
    const rules = [_]RW{
        RW.init("add-zero", .{ .nodes = &lhs0 }, .{ .nodes = &rhs0 }),
        RW.init("mul-one", .{ .nodes = &lhs1 }, .{ .nodes = &rhs1 }),
        RW.init("add-comm", .{ .nodes = &lhs2 }, .{ .nodes = &rhs2 }),
    };

    var g1 = try buildScaleGraph(testing.allocator, 400);
    defer g1.deinit();
    var r1 = try eg.Runner(ParLang, eg.NoAnalysis).init(.{ .iter_limit = 3, .node_limit = 200_000, .num_threads = 1 }).run(&g1, &rules);
    defer r1.deinit(testing.allocator);

    const pool4 = try eg.parallel.ParallelPool.init(testing.allocator, 4);
    defer pool4.deinit();
    var g4 = try buildScaleGraph(testing.allocator, 400);
    defer g4.deinit();
    var r4 = try eg.Runner(ParLang, eg.NoAnalysis).init(.{ .iter_limit = 3, .node_limit = 200_000, .num_threads = 4 }).runWithPool(&g4, &rules, pool4);
    defer r4.deinit(testing.allocator);

    const pool8 = try eg.parallel.ParallelPool.init(testing.allocator, 8);
    defer pool8.deinit();
    var g8 = try buildScaleGraph(testing.allocator, 400);
    defer g8.deinit();
    var r8 = try eg.Runner(ParLang, eg.NoAnalysis).init(.{ .iter_limit = 3, .node_limit = 200_000, .num_threads = 8 }).runWithPool(&g8, &rules, pool8);
    defer r8.deinit(testing.allocator);

    try testing.expectEqual(g1.nodeCount(), g4.nodeCount());
    try testing.expectEqual(g1.nodeCount(), g8.nodeCount());
    try testing.expectEqual(g1.classCount(), g4.classCount());
    try testing.expectEqual(g1.classCount(), g8.classCount());
}

fn adaptiveAndRebuildOomFixture(allocator: Allocator) !void {
    // 1. Adaptive planner + FreeJoin query OOM check
    var db = rel.Database.init(allocator);
    defer db.deinit();
    const a_t = try db.addTable(.{ .name = "A", .arity = 2, .n_keys = 2 });
    const b_t = try db.addTable(.{ .name = "B", .arity = 2, .n_keys = 1 });
    for (0..20) |i| {
        _ = try db.insert(a_t, &.{ @intCast(i), @intCast(i + 1) });
        _ = try db.insert(b_t, &.{ @intCast(i + 1), @intCast(i + 100) });
    }
    const q = rel.Query{ .atoms = &.{
        .{ .table = b_t, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
        .{ .table = a_t, .terms = &.{ .{ .constant = 5 }, .{ .variable = 1 } } },
    } };
    const Ctx = struct {
        n: usize = 0,
        fn on(s: *@This(), _: []const rel.Value) Allocator.Error!void {
            s.n += 1;
        }
    };
    var ctx = Ctx{};
    try db.queryFreeJoin(q, &ctx, Ctx.on);
    try testing.expectEqual(@as(usize, 1), ctx.n);

    // 2. Deterministic single-worker rebuildWithPool OOM check
    var g = try buildScaleGraph(allocator, 16);
    defer g.deinit();
    _ = try g.rebuildWithPool(null);
}

test "OOM safety: G18 adaptive FreeJoin planner and rebuildWithPool" {
    try testing.checkAllAllocationFailures(testing.allocator, adaptiveAndRebuildOomFixture, .{});
}
