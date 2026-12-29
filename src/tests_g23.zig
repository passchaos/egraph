const std = @import("std");
const testing = std.testing;
const root = @import("root.zig");
const Id = root.Id;
const EGraph = root.EGraph;
const NoAnalysis = root.NoAnalysis;
const IntervalAnalysis = root.IntervalAnalysis;
const I64Interval = root.I64Interval;
const F64FiniteRange = root.F64FiniteRange;
const IntervalData = root.IntervalData;
const Pattern = root.Pattern;
const PatternNode = root.PatternNode;
const Rewrite = root.Rewrite;
const Subst = root.Subst;
const guarded = root.guarded_rewrite;
const proof_cert = root.proof_cert;
const proof_verifier = root.proof_verifier;
const incr = root.extract_incremental;
const hw_sched = root.extract_schedule;
const treewidth = root.treewidth;
const snapshot = root.snapshot;
const rel = root.relational;
const hybrid = root.hybrid;
const parallel = root.parallel;
const dsl = root.dsl;

const GuardLang = union(enum) {
    num: i64,
    sym: u32,
    div: [2]Id,
    add: [2]Id,
    vec_load: [1]Id,
    tma_fast: [1]Id,

    pub fn children(self: *const @This()) []const Id {
        return switch (self.*) {
            .num, .sym => &.{},
            .div, .add => |*pair| pair[0..],
            .vec_load, .tma_fast => |*single| single[0..],
        };
    }

    pub fn childrenMut(self: *@This()) []Id {
        return switch (self.*) {
            .num, .sym => &.{},
            .div, .add => |*pair| pair[0..],
            .vec_load, .tma_fast => |*single| single[0..],
        };
    }

    pub fn eql(a: @This(), b: @This()) bool {
        return std.meta.eql(a, b);
    }
};

const GuardIntervalHooks = struct {
    pub fn eval(egraph: anytype, enode: GuardLang) IntervalData {
        _ = egraph;
        return switch (enode) {
            .num => |v| IntervalData.fromI64(v),
            .sym => .{},
            .add => .{},
            .div => .{},
            .vec_load => .{},
            .tma_fast => .{},
        };
    }
};

const GuardIntervalAnalysis = IntervalAnalysis(GuardLang, GuardIntervalHooks);

fn guardTermCodec(node: *const GuardLang) proof_cert.EncodedOp {
    return switch (node.*) {
        .num => |v| .{ .op = 0, .payload = v },
        .sym => |s| .{ .op = 1, .payload = @intCast(s) },
        .div => .{ .op = 2, .payload = 0 },
        .add => .{ .op = 3, .payload = 0 },
        .vec_load => .{ .op = 4, .payload = 0 },
        .tma_fast => .{ .op = 5, .payload = 0 },
    };
}

test "G23 Pillar 1: GuardOracle positive/negative caching, witness digests & zero-trust EGPRF02 verification" {
    const alloc = testing.allocator;
    const EG = EGraph(GuardLang, GuardIntervalAnalysis);
    var eg = EG.initWithAnalysis(alloc, .{});
    defer eg.deinit();
    try eg.enableExplanations();

    // Classes:
    //  - c16 = 16 (provably non-zero & align16!)
    //  - c0  = 0  (refuted non-zero!)
    //  - c7  = 7  (non-zero, refuted align16!)
    //  - cx  = sym(10) (initially unknown; later merged with c16 to test negative-cache invalidation!)
    const c16 = try eg.add(.{ .num = 16 });
    const c0 = try eg.add(.{ .num = 0 });
    const c7 = try eg.add(.{ .num = 7 });
    const cx = try eg.add(.{ .sym = 10 });

    const d_16 = try eg.add(.{ .div = .{ c16, c16 } });
    const d_0 = try eg.add(.{ .div = .{ c0, c0 } });
    const d_x = try eg.add(.{ .div = .{ cx, cx } });
    const v_16 = try eg.add(.{ .vec_load = .{c16} });
    const v_7 = try eg.add(.{ .vec_load = .{c7} });
    const one_id = try eg.add(.{ .num = 1 });
    const tma_16 = try eg.add(.{ .tma_fast = .{c16} });
    const tma_7 = try eg.add(.{ .tma_fast = .{c7} });
    _ = try eg.rebuild();

    // Rules:
    //   1. div-self (guard 0: x != 0): div(?0, ?0) -> num(1)
    //   2. vec-tma  (guard 3: align16): vec_load(?0) -> tma_fast(?0)
    const div_lhs_nodes = [_]PatternNode(GuardLang){
        .{ .variable = @enumFromInt(0) },
        .{ .enode = .{ .div = .{ Id.fromIndex(0), Id.fromIndex(0) } } },
    };
    const div_rhs_nodes = [_]PatternNode(GuardLang){
        .{ .enode = .{ .num = 1 } },
    };
    const vec_lhs_nodes = [_]PatternNode(GuardLang){
        .{ .variable = @enumFromInt(0) },
        .{ .enode = .{ .vec_load = .{Id.fromIndex(0)} } },
    };
    const vec_rhs_nodes = [_]PatternNode(GuardLang){
        .{ .variable = @enumFromInt(0) },
        .{ .enode = .{ .tma_fast = .{Id.fromIndex(0)} } },
    };

    const gvars0 = [_]root.Var{@enumFromInt(0)};
    const rules = [_]guarded.GuardedRewrite(GuardLang, GuardIntervalAnalysis){
        guarded.GuardedRewrite(GuardLang, GuardIntervalAnalysis).guarded(
            "div-self",
            Pattern(GuardLang).fromSlice(&div_lhs_nodes),
            Pattern(GuardLang).fromSlice(&div_rhs_nodes),
            0,
            &gvars0,
        ),
        guarded.GuardedRewrite(GuardLang, GuardIntervalAnalysis).guarded(
            "vec-tma",
            Pattern(GuardLang).fromSlice(&vec_lhs_nodes),
            Pattern(GuardLang).fromSlice(&vec_rhs_nodes),
            3,
            &gvars0,
        ),
    };

    var grunner = guarded.GuardedRunner(GuardLang, GuardIntervalAnalysis).init(alloc, .{
        .iter_limit = 5,
    });
    defer grunner.deinit();
    const oracle = guarded.intervalGuardOracle(GuardLang, GuardIntervalAnalysis);

    const st1 = try grunner.run(&eg, &rules, oracle);
    try testing.expect(st1.saturated);
    try testing.expect(eg.find(d_16) == eg.find(one_id));
    try testing.expect(eg.find(d_0) != eg.find(one_id)); // refuted: 0/0 MUST NOT fire!
    try testing.expect(eg.find(d_x) != eg.find(one_id)); // unknown: sym/sym MUST NOT fire yet!
    try testing.expect(eg.find(v_16) == eg.find(tma_16)); // align16 proved!
    try testing.expect(eg.find(v_7) != eg.find(tma_7)); // align16 refuted!
    // Memoization worked across iterations!
    try testing.expect(st1.pos_cache_hits > 0);
    try testing.expect(st1.neg_cache_hits > 0);
    try testing.expectEqual(@as(usize, 5), st1.oracle_calls); // c16(g0), c0(g0), cx(g0), c16(g3), c7(g3) ONLY ONCE EACH!
    try testing.expectEqual(@as(usize, 2), grunner.witnesses().len);

    // Now tighten `cx` by merging `cx == c16`! Negative cache MUST auto-invalidate on `Analysis.Data` tightening!
    _ = try eg.unionWithReason(cx, c16, "assume-x-eq-16");
    _ = try eg.rebuild();
    const st2 = try grunner.run(&eg, &rules, oracle);
    try testing.expect(eg.find(d_x) == eg.find(one_id));
    // `cx` now canonicalizes to `c16` -> hits positive cache without even re-calling SMT!
    try testing.expectEqual(st1.oracle_calls, st2.oracle_calls);

    // Export certified `EGPRF02` proof certificate for `d_16 == one_id` and audit with zero-trust `ProofVerifier`!
    var cert = try proof_cert.buildDagProofCert(GuardLang, guardTermCodec, alloc, eg.explanations.?, d_16, one_id);
    defer cert.deinit(alloc);
    const cert_bytes = try proof_cert.saveProofCert(alloc, &cert);
    defer alloc.free(cert_bytes);

    // Verify WITHOUT rules AND WITH algebraic `VerifierRuleSpec` matching stripped base rule name `"div-self"`!
    const vrep = try proof_verifier.verifyProofBytes(alloc, cert_bytes, &.{});
    try testing.expect(vrep.steps_checked >= 1);
    try testing.expectEqual(@as(usize, 1), vrep.guard_steps_checked);

    const rule_specs = [_]proof_verifier.VerifierRuleSpec{
        .{
            .name = "div-self",
            .lhs = &.{ .{ .variable = 0 }, .{ .app = .{ .op = 2, .payload = 0, .children = &.{ 0, 0 } } } },
            .rhs = &.{.{ .app = .{ .op = 0, .payload = 1, .children = &.{} } }},
            .lhs_root = 1,
            .rhs_root = 0,
        },
    };
    const vrep_checked = try proof_verifier.verifyProofBytes(alloc, cert_bytes, &rule_specs);
    try testing.expectEqual(@as(usize, 1), vrep_checked.guard_steps_checked);

    // Negative security test: corrupting the `@guard:` digest format MUST fail `error.InvalidGuardDigest`!
    var bad_cert = try proof_cert.loadProofCert(alloc, cert_bytes);
    defer bad_cert.deinit(alloc);
    for (bad_cert.rule_names) |*rn| {
        if (std.mem.indexOf(u8, rn.*, "@guard:") != null) {
            alloc.free(rn.*);
            rn.* = try alloc.dupe(u8, "div-self@guard:NOTHEX!!");
        }
    }
    try testing.expectError(error.InvalidGuardDigest, proof_verifier.verifyCert(&bad_cert, &rule_specs));
}

test "G23 Pillar 1: GuardedRunner exhaustive OOM safety" {
    const Runner = struct {
        fn run(alloc: std.mem.Allocator) !void {
            const EG = EGraph(GuardLang, GuardIntervalAnalysis);
            var eg = EG.initWithAnalysis(alloc, .{});
            defer eg.deinit();
            try eg.enableExplanations();
            const c16 = try eg.add(.{ .num = 16 });
            const c0 = try eg.add(.{ .num = 0 });
            const d16 = try eg.add(.{ .div = .{ c16, c16 } });
            _ = try eg.add(.{ .div = .{ c0, c0 } });
            const one = try eg.add(.{ .num = 1 });
            _ = try eg.rebuild();

            const div_lhs = [_]PatternNode(GuardLang){
                .{ .variable = @enumFromInt(0) },
                .{ .enode = .{ .div = .{ Id.fromIndex(0), Id.fromIndex(0) } } },
            };
            const div_rhs = [_]PatternNode(GuardLang){.{ .enode = .{ .num = 1 } }};
            const gvars = [_]root.Var{@enumFromInt(0)};
            const rules = [_]guarded.GuardedRewrite(GuardLang, GuardIntervalAnalysis){
                guarded.GuardedRewrite(GuardLang, GuardIntervalAnalysis).guarded(
                    "div-self",
                    Pattern(GuardLang).fromSlice(&div_lhs),
                    Pattern(GuardLang).fromSlice(&div_rhs),
                    0,
                    &gvars,
                ),
            };
            var gr = guarded.GuardedRunner(GuardLang, GuardIntervalAnalysis).init(alloc, .{ .iter_limit = 3 });
            defer gr.deinit();
            _ = try gr.run(&eg, &rules, guarded.intervalGuardOracle(GuardLang, GuardIntervalAnalysis));
            try testing.expect(eg.find(d16) == eg.find(one));
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Runner.run, .{});
}

// ============================================================================
// Pillar 2 Tests: Incremental Cost-Delta Re-Extraction & Hot-Spot Re-Scheduling
// ============================================================================

const MlOpLang = dsl.DynNode;
fn mlLeaf(op: u32) MlOpLang {
    return MlOpLang.makeCtor(@intCast(op), &.{});
}
fn mlUnary(op: u32, a: Id) MlOpLang {
    return MlOpLang.makeCtor(@intCast(op), &.{a});
}
fn mlBinary(op: u32, a: Id, b: Id) MlOpLang {
    return MlOpLang.makeCtor(@intCast(op), &.{ a, b });
}

const MlCostTable = struct {
    pub const Cost = f64;
    costs: []f64,
    pub fn nodeCost(self: *const @This(), node: *const MlOpLang) f64 {
        return self.costs[node.op];
    }
};

fn buildDiamondMlGraph(alloc: std.mem.Allocator, layers: usize) !struct {
    eg: EGraph(MlOpLang, NoAnalysis),
    root: Id,
    layer_out_ids: []Id,
} {
    var eg = EGraph(MlOpLang, NoAnalysis).init(alloc);
    errdefer eg.deinit();
    const out_ids = try alloc.alloc(Id, layers);
    errdefer alloc.free(out_ids);

    // Per layer l (0..layers):
    //   op 0: input leaf
    //   op 1 + 4*l: left branch proj
    //   op 2 + 4*l: right branch proj
    //   op 3 + 4*l: unfused diamond join(left, right)
    //   op 4 + 4*l: fused direct kernel(prev) -> equivalent to join(left, right)!
    var prev = try eg.add(mlLeaf(0));
    for (0..layers) |l| {
        const base_op: u32 = @intCast(1 + l * 4);
        const left = try eg.add(mlUnary(base_op, prev));
        const right = try eg.add(mlUnary(base_op + 1, prev));
        const unfused = try eg.add(mlBinary(base_op + 2, left, right));
        const fused = try eg.add(mlUnary(base_op + 3, prev));
        _ = try eg.union_(unfused, fused);
        out_ids[l] = unfused;
        prev = unfused;
    }
    _ = try eg.rebuild();
    return .{ .eg = eg, .root = prev, .layer_out_ids = out_ids };
}

test "G23 Pillar 2: IncrementalDagExtractor bit-exact cost parity on 64L ML diamond DAGs" {
    const alloc = testing.allocator;
    const layers: usize = 64;
    var built = try buildDiamondMlGraph(alloc, layers);
    defer built.eg.deinit();
    defer alloc.free(built.layer_out_ids);

    const costs = try alloc.alloc(f64, 1 + layers * 4);
    defer alloc.free(costs);
    costs[0] = 1.0;
    for (0..layers) |l| {
        const base = 1 + l * 4;
        costs[base] = 3.0; // left
        costs[base + 1] = 4.0; // right
        costs[base + 2] = 2.0; // join => unfused total = 9.0
        costs[base + 3] = if (l % 2 == 0) 7.5 else 11.0; // alternating fused vs unfused optimal!
    }
    const cf = MlCostTable{ .costs = costs };

    var inc = incr.IncrementalDagExtractor(MlOpLang, NoAnalysis, MlCostTable).init(alloc);
    defer inc.deinit();
    const roots = [_]Id{built.root};
    const st0 = try inc.build(&built.eg, &cf, &roots);
    try testing.expect(st0.is_exact);
    try testing.expectEqual(@as(usize, layers + 1), st0.total_segments);

    // Compare initial exact cost against full `treewidth.extractOptimalAuto`!
    {
        var full = try treewidth.extractOptimalAuto(MlOpLang, NoAnalysis, MlCostTable, alloc, &built.eg, &cf, &roots, .{}, .{});
        defer full.deinit(alloc);
        try testing.expectApproxEqAbs(full.cost, st0.total_cost, 1e-9);
    }

    // Perform 6 targeted profiling mutations on single layers (flipping fused <-> unfused!)
    const mutated_layers = [_]usize{ 0, 17, 31, 42, 55, 63 };
    for (mutated_layers, 0..) |ml, step| {
        const fused_op: u32 = @intCast(1 + ml * 4 + 3);
        // Flip optimal choice!
        costs[fused_op] = if (step % 2 == 0) 5.25 else 15.0;

        const st = try inc.updateOpCosts(&built.eg, &cf, &.{fused_op});
        try testing.expect(st.is_exact);
        try testing.expectEqual(@as(usize, 1), st.dirty_segments);
        try testing.expectEqual(@as(usize, layers), st.clean_segments_reused);

        var full = try treewidth.extractOptimalAuto(MlOpLang, NoAnalysis, MlCostTable, alloc, &built.eg, &cf, &roots, .{}, .{});
        defer full.deinit(alloc);
        try testing.expectApproxEqAbs(full.cost, st.total_cost, 1e-9);

        // Also check materialized DAG evaluates to the exact same total cost!
        var mat = try inc.materializeDag(alloc, &built.eg);
        defer mat.deinit(alloc);
        var mat_sum: f64 = 0.0;
        for (mat.nodes.items) |*nd| mat_sum += cf.nodeCost(nd);
        try testing.expectApproxEqAbs(full.cost, mat_sum, 1e-9);
    }

    // Also test `updateClasses` directly on layer 20!
    costs[1 + 20 * 4 + 3] = 2.0;
    const st_cls = try inc.updateClasses(&built.eg, &cf, &.{built.layer_out_ids[20]});
    try testing.expectEqual(@as(usize, 1), st_cls.dirty_segments);
    var full_cls = try treewidth.extractOptimalAuto(MlOpLang, NoAnalysis, MlCostTable, alloc, &built.eg, &cf, &roots, .{}, .{});
    defer full_cls.deinit(alloc);
    try testing.expectApproxEqAbs(full_cls.cost, st_cls.total_cost, 1e-9);
}

const HwMutCost = struct {
    pub const Cost = f64;
    // op 0: input, op 1: tma_prefetch (stream 0), op 2: tc_bal (stream 1), op 3: tc_tight (stream 1)
    // plus layer-specific ops `4 + 2*l` (tc_bal_l) & `5 + 2*l` (tc_tight_l)!
    costs: []f64,
    regs: []u32,
    pub fn nodeCost(self: *const @This(), node: *const MlOpLang) f64 {
        return self.costs[node.op];
    }
    pub fn outputBytes(_: *const @This(), _: *const MlOpLang) u64 {
        return 16;
    }
    pub fn scratchBytes(_: *const @This(), _: *const MlOpLang) u64 {
        return 0;
    }
    pub fn outputRegs(_: *const @This(), _: *const MlOpLang) u32 {
        return 8;
    }
    pub fn scratchRegs(self: *const @This(), node: *const MlOpLang) u32 {
        return self.regs[node.op];
    }
    pub fn streamMask(_: *const @This(), node: *const MlOpLang) u8 {
        return if (node.op == 1) 0b01 else if (node.op == 0) 0b11 else 0b10;
    }
};

test "G23 Pillar 2: IncrementalHwScheduleCache dual-stream + register-pressure hot-spot parity" {
    const alloc = testing.allocator;
    const layers: usize = 16;
    var eg = EGraph(MlOpLang, NoAnalysis).init(alloc);
    defer eg.deinit();

    const costs = try alloc.alloc(f64, 4 + layers * 2);
    defer alloc.free(costs);
    const regs = try alloc.alloc(u32, 4 + layers * 2);
    defer alloc.free(regs);
    costs[0] = 1.0;
    regs[0] = 0;
    costs[1] = 6.0; // TMA prefetch on stream 0
    regs[1] = 8;

    var prev = try eg.add(mlLeaf(0));
    var tc_classes: [layers]Id = undefined;
    for (0..layers) |l| {
        const op_bal: u32 = @intCast(4 + l * 2);
        const op_tight: u32 = op_bal + 1;
        costs[op_bal] = 10.0;
        regs[op_bal] = 64;
        costs[op_tight] = 13.0;
        regs[op_tight] = 32;

        const tma = try eg.add(mlUnary(1, prev));
        const tc_b = try eg.add(mlBinary(op_bal, prev, tma));
        const tc_t = try eg.add(mlBinary(op_tight, prev, tma));
        _ = try eg.union_(tc_b, tc_t);
        tc_classes[l] = tc_b;
        prev = tc_b;
    }
    _ = try eg.rebuild();

    const cf = HwMutCost{ .costs = costs, .regs = regs };
    const cfg = hw_sched.HwScheduleConfig{
        .num_streams = 2,
        .memory_budget = 256,
        .register_budget = 128,
    };

    var cache = incr.IncrementalHwScheduleCache(MlOpLang, NoAnalysis, HwMutCost).init(alloc, cfg);
    defer cache.deinit();
    const roots = [_]Id{prev};
    const st0 = try cache.build(&eg, &cf, &roots);
    try testing.expect(st0.is_exact);

    // Mutation 1: Layer 8 `tc_bal` register count spikes to 140 > 128 -> MUST switch to `tc_tight` (13.0)!
    regs[4 + 8 * 2] = 140;
    const st1 = try cache.updateHotspotClass(&eg, &cf, tc_classes[8]);
    try testing.expect(st1.used_fast_patch);
    try testing.expect(st1.peak_regs <= 128);
    {
        var full = try hw_sched.extractHardwareScheduleOptimal(MlOpLang, NoAnalysis, HwMutCost, alloc, &eg, &cf, &roots, cfg);
        defer full.deinit(alloc);
        try testing.expectApproxEqAbs(full.makespan, st1.makespan, 1e-9);
        try testing.expectApproxEqAbs(full.cost, st1.cost, 1e-9);
        try testing.expectEqual(full.peak_bytes, st1.peak_bytes);
        try testing.expectEqual(full.peak_regs, st1.peak_regs);
    }

    // Mutation 2: Layer 8 `tc_tight` speeds up from 13.0 -> 11.5 (falls back cleanly & matches exact full!)
    costs[4 + 8 * 2 + 1] = 11.5;
    const st2 = try cache.updateHotspotClass(&eg, &cf, tc_classes[8]);
    {
        var full = try hw_sched.extractHardwareScheduleOptimal(MlOpLang, NoAnalysis, HwMutCost, alloc, &eg, &cf, &roots, cfg);
        defer full.deinit(alloc);
        try testing.expectApproxEqAbs(full.makespan, st2.makespan, 1e-9);
        try testing.expectApproxEqAbs(full.cost, st2.cost, 1e-9);
        try testing.expectEqual(full.peak_bytes, st2.peak_bytes);
        try testing.expectEqual(full.peak_regs, st2.peak_regs);
    }
}

test "G23 Pillar 2: IncrementalDagExtractor exhaustive OOM safety" {
    const Runner = struct {
        fn run(alloc: std.mem.Allocator) !void {
            var built = try buildDiamondMlGraph(alloc, 4);
            defer built.eg.deinit();
            defer alloc.free(built.layer_out_ids);

            var costs: [1 + 4 * 4]f64 = undefined;
            costs[0] = 1.0;
            for (0..4) |l| {
                costs[1 + l * 4] = 3.0;
                costs[1 + l * 4 + 1] = 4.0;
                costs[1 + l * 4 + 2] = 2.0;
                costs[1 + l * 4 + 3] = 7.0;
            }
            const cf = MlCostTable{ .costs = &costs };
            var inc = incr.IncrementalDagExtractor(MlOpLang, NoAnalysis, MlCostTable).init(alloc);
            defer inc.deinit();
            _ = try inc.build(&built.eg, &cf, &.{built.root});
            costs[1 + 2 * 4 + 3] = 12.0;
            _ = try inc.updateOpCosts(&built.eg, &cf, &.{1 + 2 * 4 + 3});
            var dag = try inc.materializeDag(alloc, &built.eg);
            defer dag.deinit(alloc);
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Runner.run, .{});
}

// ============================================================================
// Pillar 3 Tests: EGRPH04 Delta-Snapshots & Multi-Threaded Hybrid Saturation
// ============================================================================

test "G23 Pillar 3: Subsumption-Aware EGRPH04 Delta-Snapshots, SHA-256 chain & tamper rejection" {
    const alloc = testing.allocator;
    var db = rel.Database.init(alloc);
    defer db.deinit();

    const edge_t = try db.addTable(.{ .name = "edge", .arity = 2, .n_keys = 2, .eq_sort_mask = 0b11 });
    const cost_t = try db.addTable(.{ .name = "cost", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b01, .merge = .min });
    for (0..1200) |i| {
        const u = try db.makeId();
        _ = try db.insert(edge_t, &.{ u, @intCast((i + 1) % 1200) });
        _ = try db.insert(cost_t, &.{ u, @intCast(500 + (i % 100)) });
    }
    _ = try db.rebuild();

    // Save EGRPH03 base snapshot and capture `DeltaBaseMarker`!
    const base_bytes = try snapshot.saveDatabaseSnapshot(alloc, &db);
    defer alloc.free(base_bytes);
    var base_marker = try snapshot.captureDeltaBase(alloc, &db, base_bytes);
    defer base_marker.deinit(alloc);

    // Mutate DB after baseline:
    //  1. 20 new rows in `edge`, 8 of which are subsumed!
    for (0..20) |k| {
        const u = try db.makeId();
        _ = try db.insert(edge_t, &.{ u, @intCast(k) });
        if (k < 8) _ = try db.subsumeKey(edge_t, &.{ u, @intCast(k) });
    }
    //  2. Delete 4 pre-base rows, subsume 3 pre-base rows, tighten 5 pre-base semilattice `min` costs!
    for (0..4) |d| _ = db.deleteRow(edge_t, @intCast(d));
    for (10..13) |s| _ = try db.subsumeRow(edge_t, @intCast(s));
    for (20..25) |m| _ = try db.insert(cost_t, &.{ @intCast(m), 42 }); // min(500+m, 42) = 42!
    //  3. Apply 2 UF merges & add a brand-new table!
    _ = try db.union_(100, 101);
    _ = try db.union_(200, 201);
    const meta_t = try db.addTable(.{ .name = "meta", .arity = 2, .n_keys = 2 });
    _ = try db.insert(meta_t, &.{ 7, 77 });
    _ = try db.rebuild();

    // Emit BOTH exact delta AND subsumption-omitting compact delta!
    const delta_exact = try snapshot.saveDatabaseDeltaSnapshot(alloc, &db, &base_marker, .{ .omit_subsumed_rows = false });
    defer alloc.free(delta_exact);
    const delta_compact = try snapshot.saveDatabaseDeltaSnapshot(alloc, &db, &base_marker, .{ .omit_subsumed_rows = true });
    defer alloc.free(delta_compact);

    // Compact delta MUST be dramatically smaller than full EGRPH03 base AND smaller than non-omitting delta!
    try testing.expect(delta_compact.len < delta_exact.len);
    try testing.expect(delta_compact.len * 10 < base_bytes.len);

    // Verify zero-copy header inspection via `verifyAnySnapshot`!
    const any_hdr = try snapshot.verifyAnySnapshot(delta_compact);
    try testing.expect(any_hdr == .delta_v4);
    try testing.expectEqual(@as(u32, 2), any_hdr.delta_v4.num_base_tables);
    try testing.expectEqual(@as(u32, 1), any_hdr.delta_v4.num_new_tables);

    // Reconstruct from `base_bytes + delta_exact` and verify bit-exact equality!
    var restored = try snapshot.loadDatabaseWithDelta(alloc, base_bytes, delta_exact);
    defer restored.deinit();
    try testing.expectEqual(db.tables.items.len, restored.tables.items.len);
    try testing.expectEqual(db.getTable(edge_t).live_rows, restored.getTable(edge_t).live_rows);
    try testing.expectEqual(db.getTable(edge_t).subsumed_rows, restored.getTable(edge_t).subsumed_rows);
    try testing.expectEqual(db.getTable(meta_t).live_rows, restored.getTable(meta_t).live_rows);
    try testing.expectEqual(db.find(100), restored.find(101));
    try testing.expectEqual(db.find(200), restored.find(201));
    for (20..25) |m| {
        const rid = restored.getTable(cost_t).lookupKey(&.{@intCast(m)}).?;
        try testing.expectEqual(@as(u32, 42), restored.getTable(cost_t).cols[1].items[rid]);
    }

    // Reconstruct from `base_bytes + delta_compact`: the 8 newly-added subsumed rows were omitted!
    var restored_cmp = try snapshot.loadDatabaseWithDelta(alloc, base_bytes, delta_compact);
    defer restored_cmp.deinit();
    try testing.expectEqual(db.getTable(edge_t).live_rows - 8, restored_cmp.getTable(edge_t).live_rows);

    // Tamper & SHA-256 chain integrity checks!
    const bad = try alloc.dupe(u8, delta_compact);
    defer alloc.free(bad);
    bad[bad.len / 2] ^= 0x01;
    try testing.expectError(error.ChecksumMismatch, snapshot.verifyDatabaseDeltaSnapshot(bad));
    try testing.expectError(error.TruncatedSnapshot, snapshot.verifyDatabaseDeltaSnapshot(delta_compact[0..40]));

    var other_db = rel.Database.init(alloc);
    defer other_db.deinit();
    _ = try other_db.addTable(.{ .name = "edge", .arity = 2, .n_keys = 2 });
    const other_base = try snapshot.saveDatabaseSnapshot(alloc, &other_db);
    defer alloc.free(other_base);
    try testing.expectError(error.BaseChecksumMismatch, snapshot.loadDatabaseWithDelta(alloc, other_base, delta_compact));
}

test "G23 Pillar 3: EGRPH04 delta-snapshot exhaustive OOM safety" {
    const Runner = struct {
        fn run(alloc: std.mem.Allocator) !void {
            var db = rel.Database.init(alloc);
            defer db.deinit();
            const t = try db.addTable(.{ .name = "t", .arity = 2, .n_keys = 1, .merge = .min });
            _ = try db.insert(t, &.{ 1, 100 });
            _ = try db.insert(t, &.{ 2, 200 });
            _ = try db.rebuild();

            const base = try snapshot.saveDatabaseSnapshot(alloc, &db);
            defer alloc.free(base);
            var marker = try snapshot.captureDeltaBase(alloc, &db, base);
            defer marker.deinit(alloc);

            _ = try db.insert(t, &.{ 1, 50 });
            _ = try db.insert(t, &.{ 3, 300 });
            _ = try db.rebuild();

            const delta = try snapshot.saveDatabaseDeltaSnapshot(alloc, &db, &marker, .{ .omit_subsumed_rows = true });
            defer alloc.free(delta);
            var rdb = try snapshot.loadDatabaseWithDelta(alloc, base, delta);
            defer rdb.deinit();
            try testing.expectEqual(@as(u32, 3), rdb.getTable(t).live_rows);
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Runner.run, .{});
}

test "G23 Pillar 3: Deterministic Multi-Threaded HybridEngine.runHybridSaturationParallel (1T == 4T == 8T) & CLI EGRPH04" {
    const alloc = testing.allocator;

    const RunResult = struct {
        eg_nodes: usize,
        eg_classes: usize,
        reach_rows: u32,
        cost_rows: u32,
    };

    const runWithThreads = struct {
        fn exec(a: std.mem.Allocator, n_threads: usize) !RunResult {
            var eng = hybrid.HybridEngine(MlOpLang, NoAnalysis).init(a);
            defer eng.deinit();

            // Build a 16-node algebraic chain in EGraph + relational reachability & min-cost lattice rules!
            var cur = try eng.egraph.add(mlLeaf(0));
            for (0..16) |i| {
                const n1 = try eng.egraph.add(mlUnary(@intCast(1 + (i % 4)), cur));
                const n2 = try eng.egraph.add(mlBinary(@intCast(5 + (i % 3)), cur, n1));
                cur = n2;
            }
            _ = try eng.egraph.rebuild();

            const edge_t = try eng.db.addTable(.{ .name = "h_edge", .arity = 2, .n_keys = 2 });
            const reach_t = try eng.db.addTable(.{ .name = "h_reach", .arity = 2, .n_keys = 2 });
            const lcost_t = try eng.db.addTable(.{ .name = "h_cost", .arity = 2, .n_keys = 1, .merge = .min });
            for (0..40) |i| {
                _ = try eng.db.insert(edge_t, &.{ @intCast(i), @intCast((i + 1) % 40) });
                _ = try eng.db.insert(reach_t, &.{ @intCast(i), @intCast((i + 1) % 40) });
                _ = try eng.db.insert(lcost_t, &.{ @intCast(i), @intCast(100 - (i % 30)) });
            }
            _ = try eng.db.rebuild();

            // 8 relational rules sharing `edge_t`/`reach_t`/`lcost_t` indices!
            var r_atoms_tc = [_]rel.Atom{
                .{ .table = reach_t, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = edge_t, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
            };
            var r_acts_tc = [_]rel.RuleAction{
                .{ .insert = .{ .table = reach_t, .args = &.{ .{ .variable = 0 }, .{ .variable = 2 } } } },
            };
            var r_atoms_cost = [_]rel.Atom{
                .{ .table = edge_t, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = lcost_t, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 } } },
            };
            var r_acts_cost = [_]rel.RuleAction{
                .{ .insert = .{ .table = lcost_t, .args = &.{ .{ .variable = 1 }, .{ .add_var_const = .{ .variable = 2, .delta = 1 } } } } },
            };
            const rel_rules = [_]rel.RelationalRule{
                .{ .name = "tc", .query = .{ .atoms = &r_atoms_tc }, .actions = &r_acts_tc },
                .{ .name = "cost_prop", .query = .{ .atoms = &r_atoms_cost }, .actions = &r_acts_cost },
            };

            const pool: ?*parallel.ParallelPool = if (n_threads > 1) try parallel.ParallelPool.init(a, n_threads) else null;
            defer if (pool) |p| p.deinit();

            _ = try eng.runHybridSaturationParallel(
                &.{},
                &rel_rules,
                .{ .max_rounds = 4, .batch_config = .{ .max_iters = 4 } },
                pool,
            );

            return .{
                .eg_nodes = eng.egraph.nodeCount(),
                .eg_classes = eng.egraph.classCount(),
                .reach_rows = eng.db.getTable(reach_t).live_rows,
                .cost_rows = eng.db.getTable(lcost_t).live_rows,
            };
        }
    };

    const r1 = try runWithThreads.exec(alloc, 1);
    const r4 = try runWithThreads.exec(alloc, 4);
    const r8 = try runWithThreads.exec(alloc, 8);
    try testing.expectEqual(r1, r4);
    try testing.expectEqual(r1, r8);
    try testing.expect(r1.reach_rows > 40);

    // Also test CLI DSL `(save-db-delta ...)` / `(verify-snapshot ...)` / `(apply-db-delta ...)`!
    var sess = dsl.DslSession.init(alloc);
    defer sess.deinit();
    var out_buf: std.ArrayList(u8) = .empty;
    defer out_buf.deinit(alloc);
    try sess.evalSource(
        \\(relation r (i64 i64))
        \\(r 1 2)
        \\(r 2 3)
        \\(save-db "mem_base.egdb")
        \\(r 3 4)
        \\(save-db-delta "mem_base.egdb" "mem_patch.egdelta")
        \\(verify-snapshot "mem_patch.egdelta")
        \\(apply-db-delta "mem_base.egdb" "mem_patch.egdelta")
        \\(query (r ?x ?y))
    , &out_buf);
    try testing.expect(std.mem.indexOf(u8, out_buf.items, "ok EGRPH04") != null);
    try testing.expect(std.mem.indexOf(u8, out_buf.items, "ok apply-delta added=1") != null);
}
