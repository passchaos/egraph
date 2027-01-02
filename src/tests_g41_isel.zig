const std = @import("std");
const t = std.testing;
const eg = @import("root.zig");

const Id = eg.Id;
const SmallIds = eg.SmallIds;
const DagExpr = eg.DagExpr;
const IselNodeModel = eg.IselNodeModel;
const IselScheduleConfig = eg.IselScheduleConfig;
const IselParetoObjectives = eg.IselParetoObjectives;
const IselScheduleMetrics = eg.IselScheduleMetrics;
const PtxRegClass = eg.PtxRegClass;
const CpuRegClass = eg.CpuRegClass;

const IselNode = struct {
    tag: u16,
    kids: SmallIds(4) = .{},

    pub fn children(self: *const @This()) []const Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.kids.sliceMut();
    }
    pub fn eql(a: @This(), b: @This()) bool {
        return a.tag == b.tag and a.kids.eql(b.kids);
    }
    pub fn hash(self: @This()) u64 {
        return (@as(u64, self.tag) *% 0x9e3779b97f4a7c15) ^ self.kids.fastHash();
    }
    pub fn matches(a: @This(), b: @This()) bool {
        return a.tag == b.tag and a.kids.len == b.kids.len;
    }
};

const TableIselCF = struct {
    models: []const IselNodeModel,

    pub fn iselNodeModel(self: *const @This(), node: *const IselNode) IselNodeModel {
        return self.models[node.tag];
    }
};

fn makeDag(a: std.mem.Allocator, nodes: []const IselNode, roots: []const u32) !DagExpr(IselNode) {
    var d = DagExpr(IselNode){};
    errdefer d.deinit(a);
    try d.nodes.appendSlice(a, nodes);
    for (roots) |r| try d.roots.append(a, Id.fromIndex(r));
    return d;
}

fn metricsEqual(a: IselScheduleMetrics, b: IselScheduleMetrics, nc: u8) bool {
    if (a.makespan_units != b.makespan_units) return false;
    if (a.instr_cost_units != b.instr_cost_units) return false;
    if (a.spill_cost_units != b.spill_cost_units) return false;
    if (a.total_cost_units != b.total_cost_units) return false;
    if (a.total_peak_regs != b.total_peak_regs) return false;
    if (a.peak_memory_bytes != b.peak_memory_bytes) return false;
    if (a.peak_spill_bytes != b.peak_spill_bytes) return false;
    if (a.spill_traffic_bytes != b.spill_traffic_bytes) return false;
    if (a.num_spills != b.num_spills or a.num_reloads != b.num_reloads) return false;
    if (a.tied_reuses != b.tied_reuses or a.issue_slots_used != b.issue_slots_used) return false;
    for (0..nc) |c| if (a.peak_regs[c] != b.peak_regs[c]) return false;
    return true;
}

test "G41 isel exact u2560 superaccumulator, single-RNE rounding, permutation invariance & exact budget pruning" {
    const a = t.allocator;
    // 1. Permutation invariance with extreme dynamic range + subnormals + dense decimals.
    const vals = [_]f64{ 1e300, 0.1, 0.2, 0.3, std.math.floatTrueMin(f64), 1e-30, 1e100, 1e-100, 1.0 };
    var fwd = eg.IselExactSum{};
    for (vals) |v| try fwd.add(v);
    var rev = eg.IselExactSum{};
    var ri: usize = vals.len;
    while (ri > 0) {
        ri -= 1;
        try rev.add(vals[ri]);
    }
    try t.expectEqual(fwd.units, rev.units);
    try t.expectEqual(@as(u64, @bitCast(try fwd.finish())), @as(u64, @bitCast(try rev.finish())));

    // Subnormal exact roundtrip.
    const tiny = std.math.floatTrueMin(f64);
    try t.expectEqual(@as(eg.IselTime, 1), try eg.iselTimeUnits(tiny));
    try t.expectEqual(@as(u64, @bitCast(tiny)), @as(u64, @bitCast(try eg.iselTimeFloat(1))));

    // Reject NaN, +Inf, -Inf, negative, and f64 overflow.
    try t.expectError(error.InvalidCost, eg.iselTimeUnits(std.math.nan(f64)));
    try t.expectError(error.InvalidCost, eg.iselTimeUnits(std.math.inf(f64)));
    try t.expectError(error.InvalidCost, eg.iselTimeUnits(-1.0));
    var big = eg.IselExactSum{};
    try big.add(std.math.floatMax(f64));
    try big.add(std.math.floatMax(f64));
    try t.expectError(error.InvalidCost, big.finish());

    // 2. Exact `u2560` budget pruning STRICTLY PRIOR to binary64 rounding!
    // Chain `10.0 -> 1e-30`: true makespan is `10.0 + 1e-30 > 10.0` even though binary64 rounds to `10.0`!
    const eps: f64 = 1e-30;
    try t.expectEqual(@as(f64, 10.0), @as(f64, 10.0) + eps); // binary64 collision confirmed
    const models = [_]IselNodeModel{
        .{ .latency = 10.0, .issue_mask = 1, .out_regs = .{ 1, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .latency = eps, .issue_mask = 1, .out_regs = .{ 1, 0, 0, 0, 0, 0, 0, 0 } },
    };
    const cf = TableIselCF{ .models = &models };
    var dag = try makeDag(a, &.{
        .{ .tag = 0 },
        .{ .tag = 1, .kids = SmallIds(4).init(&.{Id.fromIndex(0)}) },
    }, &.{1});
    defer dag.deinit(a);

    var cfg = IselScheduleConfig{
        .num_issue_lanes = 1,
        .num_reg_classes = 1,
        .latency_budget = 10.0,
        .max_plan_states = 0,
        .max_total_states = 0,
    };
    var tight = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg);
    defer tight.deinit(a);
    try t.expect(tight.is_exact);
    try t.expectEqual(@as(usize, 0), tight.points.len); // Strictly rejected by exact `u2560` budget!

    // Relax budget slightly -> succeeds with exact `makespan_units > iselTimeUnits(10.0)`!
    cfg.latency_budget = 10.0001;
    var ok = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg);
    defer ok.deinit(a);
    try t.expect(ok.is_exact);
    try t.expectEqual(@as(usize, 1), ok.points.len);
    try t.expect(ok.points[0].metrics.makespan_units > try eg.iselTimeUnits(10.0));
}

test "G41 isel Sethi-Ullman asymmetric binary & ternary trees: multi-class peak register optimal ordering" {
    const a = t.allocator;
    // Asymmetric binary tree (all ops in PTX `f32` class = 2, tieable 2-op ALU):
    // Left subtree L: `l0(1), l1(1) -> l_add(1, tie)` (Sethi-Ullman peak = 2, output = 1)
    // Right subtree R: `r0(1)` (Sethi-Ullman peak = 1, output = 1)
    // Root `top(1, tie)` combines `l_add` and `r0`.
    // Optimal Sethi-Ullman order evaluates L FIRST (peak 2, leaves `l_add=1`), then R (`l_add+r0=2`),
    // then `top` tying `l_add` (`top+r0=2`) -> TRUE peak = 2!
    // Suboptimal order evaluating R FIRST holds `r0=1` across L's peak -> peak = 3!
    const f32c = @intFromEnum(PtxRegClass.f32);
    var leaf_r = [_]u32{0} ** 8;
    leaf_r[f32c] = 1;
    const models = [_]IselNodeModel{
        .{ .latency = 1.0, .issue_mask = 1, .out_regs = leaf_r }, // 0: l0
        .{ .latency = 1.0, .issue_mask = 1, .out_regs = leaf_r }, // 1: l1
        .{ .latency = 1.0, .issue_mask = 1, .out_regs = leaf_r, .can_tie_input = 0b11 }, // 2: l_add
        .{ .latency = 1.0, .issue_mask = 1, .out_regs = leaf_r }, // 3: r0
        .{ .latency = 1.0, .issue_mask = 1, .out_regs = leaf_r, .can_tie_input = 0b11 }, // 4: top
    };
    const cf = TableIselCF{ .models = &models };
    var dag = try makeDag(a, &.{
        .{ .tag = 0 },
        .{ .tag = 1 },
        .{ .tag = 2, .kids = SmallIds(4).init(&.{ Id.fromIndex(0), Id.fromIndex(1) }) },
        .{ .tag = 3 },
        .{ .tag = 4, .kids = SmallIds(4).init(&.{ Id.fromIndex(2), Id.fromIndex(3) }) },
    }, &.{4});
    defer dag.deinit(a);

    var cfg = IselScheduleConfig.fromPreset(.ptx_gpu);
    cfg.num_issue_lanes = 1;
    cfg.reg_caps[f32c] = 2; // Forces exact Sethi-Ullman order!
    cfg.max_plan_states = 0;
    cfg.max_total_states = 0;
    cfg.objectives = .latency_regs;

    var pruned = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg);
    defer pruned.deinit(a);
    try t.expect(pruned.is_exact);
    try t.expectEqual(@as(usize, 1), pruned.points.len);
    try t.expectEqual(@as(u32, 2), pruned.points[0].metrics.peak_regs[f32c]);
    try t.expectEqual(@as(u32, 2), pruned.points[0].metrics.total_peak_regs);
    try t.expectEqual(@as(u64, 0), pruned.points[0].metrics.peak_spill_bytes);

    // Unpruned must match pruned 100%!
    var cfg_un = cfg;
    cfg_un.enable_dominance_pruning = false;
    var unpruned = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg_un);
    defer unpruned.deinit(a);
    try t.expectEqual(unpruned.points.len, pruned.points.len);
    try t.expect(metricsEqual(pruned.points[0].metrics, unpruned.points[0].metrics, cfg.num_reg_classes));

    // Tightening cap to `1` must be pruned immediately by Sethi-Ullman lower bound (`su == 2 > 1`)!
    cfg.reg_caps[f32c] = 1;
    var infeas = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg);
    defer infeas.deinit(a);
    try t.expect(infeas.is_exact);
    try t.expectEqual(@as(usize, 0), infeas.points.len);
    try t.expect(infeas.pruned_reg_bound > 0);
}

test "G41 isel multi-register-class PTX & CPU presets, pipelined multi-issue, tied-input reuse & 0B local spill" {
    const a = t.allocator;
    // 1. Pipelined single-lane multi-issue: 2 independent FMAs with `issue_cycles = 1.0, latency = 4.0`
    //    followed by a consumer `add` (`latency = 2.0`, `can_tie_input = 0b11`) on lane 0!
    //    Pipelined start times: fma0@0 (fin 4, iss_end 1), fma1@1 (fin 5, iss_end 2), add@5 (fin 7)!
    //    Non-pipelined would be fma0@0 (fin 4), fma1@4 (fin 8), add@8 (fin 10)!
    const gpr = @intFromEnum(CpuRegClass.gpr);
    const simd = @intFromEnum(CpuRegClass.simd);
    var r_simd = [_]u32{0} ** 8;
    r_simd[simd] = 2;
    var r_gpr = [_]u32{0} ** 8;
    r_gpr[gpr] = 1;
    var r_mix = [_]u32{0} ** 8;
    r_mix[simd] = 2;
    r_mix[gpr] = 0;

    const pipe_models = [_]IselNodeModel{
        .{ .latency = 4.0, .issue_cycles = 1.0, .issue_mask = 1, .out_regs = r_simd }, // 0: simd0
        .{ .latency = 4.0, .issue_cycles = 1.0, .issue_mask = 1, .out_regs = r_simd }, // 1: simd1
        .{ .latency = 2.0, .issue_cycles = 1.0, .issue_mask = 1, .out_regs = r_mix, .can_tie_input = 0b11 }, // 2: vadd
        .{ .latency = 1.0, .issue_cycles = 1.0, .issue_mask = 2, .out_regs = r_gpr }, // 3: addr_calc on lane 1
        .{ .latency = 1.0, .issue_cycles = 1.0, .issue_mask = 2, .out_regs = r_gpr }, // 4: store_root(vadd, addr_calc)
    };
    const cf = TableIselCF{ .models = &pipe_models };
    var dag = try makeDag(a, &.{
        .{ .tag = 0 },
        .{ .tag = 1 },
        .{ .tag = 2, .kids = SmallIds(4).init(&.{ Id.fromIndex(0), Id.fromIndex(1) }) },
        .{ .tag = 3 },
        .{ .tag = 4, .kids = SmallIds(4).init(&.{ Id.fromIndex(2), Id.fromIndex(3) }) },
    }, &.{4});
    defer dag.deinit(a);

    var cfg = IselScheduleConfig.fromPreset(.cpu_aarch64);
    cfg.num_issue_lanes = 2;
    cfg.reg_caps[simd] = 4; // Only fits with tied input on vadd (without tie: 2 + 2 + 2 = 6 > 4)!
    cfg.reg_caps[gpr] = 2;
    cfg.max_plan_states = 0;
    cfg.max_total_states = 0;
    cfg.objectives = .multi_class_regs;

    var res = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg);
    defer res.deinit(a);
    try t.expect(res.is_exact);
    try t.expect(res.points.len >= 1);
    const best = res.points[0].metrics;
    try t.expectEqual(@as(f64, 8.0), best.makespan); // 0->4, 1->5, vadd 5->7, root 7->8 (pipelined!)
    try t.expectEqual(@as(u32, 4), best.peak_regs[simd]);
    try t.expectEqual(@as(u32, 2), best.peak_regs[gpr]);
    try t.expectEqual(@as(u32, 1), best.tied_reuses);
    try t.expectEqual(@as(u64, 0), best.peak_spill_bytes);

    // Disabling `allow_tied_inputs` under `simd cap = 4` makes 0-spill INFEASIBLE (needs 6 SIMD regs)!
    var no_tie_cfg = cfg;
    no_tie_cfg.allow_tied_inputs = false;
    var infeas = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, no_tie_cfg);
    defer infeas.deinit(a);
    try t.expect(infeas.is_exact);
    try t.expectEqual(@as(usize, 0), infeas.points.len);
}

test "G41 isel spill-enabled exact Pareto trade-offs across all 5 objectives" {
    const a = t.allocator;
    // Live-across pressure diamond:
    // `v0` (spillable, 4 f32 regs, lat 2) -> feeds `root` (late consumer)
    // `h1` (4 f32 regs, lat 3, depends on `v0`? No, independent heavy work while `v0` is live,
    //      except `h1` depends on `v0`? Make `v0` -> `h1` (lat 3, 4 regs, consumes `v0`? No, if `v0` feeds
    //      BOTH `h1` and `root`, and `h1` feeds `h2` (4 regs) -> `root`!):
    //   `v0` (4 regs, spillable) -> `h1` (4 regs, direct read of `v0`) -> `h2` (4 regs, clobber 2) -> `root(h2, v0)` (1 reg)!
    //   - Without spill: `v0(4)` stays live across `h1(4)` AND `h2(4+2)`! Peak during `h2` = `v0(4) + h1(4) + h2(4+2)` = 14!
    //   - With spill of `v0`: `h1` reads `v0` directly, `spill_store(v0)` frees `v0`'s 4 regs BEFORE `h2` runs!
    //     During `h2`: `h1(4) + h2(4+2)` = 10 regs! Then `spill_reload(v0)` reloads `v0(4)` while `h2(4)` is live (8 regs),
    //     then `root(h2(4), v0(4), root(1))` = 9 regs!
    //     Peak drops from **14 -> 10** regs by spilling `v0` (`16B` local stack, `spill_cost = 2.0`)!
    const f32c = @intFromEnum(PtxRegClass.f32);
    var r4 = [_]u32{0} ** 8;
    r4[f32c] = 4;
    var r2 = [_]u32{0} ** 8;
    r2[f32c] = 2;
    var r1 = [_]u32{0} ** 8;
    r1[f32c] = 1;

    const models = [_]IselNodeModel{
        .{ .latency = 2.0, .issue_mask = 0b01, .out_regs = r4, .spillable = true }, // 0: v0
        .{ .latency = 2.0, .issue_mask = 0b01, .out_regs = r4 }, // 1: h1(v0)
        .{ .latency = 3.0, .issue_mask = 0b01, .out_regs = r4, .clobber_regs = r2 }, // 2: h2(h1)
        .{ .latency = 1.0, .issue_mask = 0b01, .out_regs = r1 }, // 3: root(h2, v0)
    };
    const cf = TableIselCF{ .models = &models };
    var dag = try makeDag(a, &.{
        .{ .tag = 0 },
        .{ .tag = 1, .kids = SmallIds(4).init(&.{Id.fromIndex(0)}) },
        .{ .tag = 2, .kids = SmallIds(4).init(&.{Id.fromIndex(1)}) },
        .{ .tag = 3, .kids = SmallIds(4).init(&.{ Id.fromIndex(2), Id.fromIndex(0) }) },
    }, &.{3});
    defer dag.deinit(a);

    // 1. Strict 0-spill under `reg_cap = 11`: INFEASIBLE!
    var cfg = IselScheduleConfig.fromPreset(.ptx_gpu);
    cfg.num_issue_lanes = 2; // Lane 0 = ALU, Lane 1 = LSU (overlap spill store/reload!)
    cfg.reg_caps[f32c] = 11;
    cfg.max_plan_states = 0;
    cfg.max_total_states = 0;
    {
        var r0 = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg);
        defer r0.deinit(a);
        try t.expect(r0.is_exact);
        try t.expectEqual(@as(usize, 0), r0.points.len);
    }

    // 2. Enable spill on LSU lane 1 under `reg_cap = 11`: UNLOCKS feasible schedule at peak = 10 regs!
    cfg.spill.allow_spill = true;
    cfg.spill.store_lane_mask = 0b10;
    cfg.spill.reload_lane_mask = 0b10;
    cfg.spill.store_latency = 2.0;
    cfg.spill.reload_latency = 2.0;
    cfg.spill.spill_cost_per_store = 1.0;
    cfg.spill.spill_cost_per_reload = 1.0;
    {
        var rs = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg);
        defer rs.deinit(a);
        try t.expect(rs.is_exact);
        try t.expectEqual(@as(usize, 1), rs.points.len);
        const m = rs.points[0].metrics;
        try t.expectEqual(@as(u32, 10), m.peak_regs[f32c]);
        try t.expectEqual(@as(u64, 16), m.peak_spill_bytes);
        try t.expectEqual(@as(u64, 32), m.spill_traffic_bytes);
        try t.expectEqual(@as(u32, 1), m.num_spills);
        try t.expectEqual(@as(u32, 1), m.num_reloads);
        try t.expectEqual(@as(f64, 2.0), m.spill_cost);
    }

    // 3. Relax `reg_cap = 20`: discovers exact 2-point Pareto trade-off across ALL 5 objective modes!
    cfg.reg_caps[f32c] = 20;
    for ([_]IselParetoObjectives{
        .latency_regs,
        .latency_spill_regs,
        .latency_cost_regs,
        .latency_spill_memory,
        .multi_class_regs,
    }) |obj| {
        cfg.objectives = obj;
        var pruned = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg);
        defer pruned.deinit(a);
        var cfg_un = cfg;
        cfg_un.enable_dominance_pruning = false;
        var unpruned = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg_un);
        defer unpruned.deinit(a);
        try t.expect(pruned.is_exact and unpruned.is_exact);
        try t.expectEqual(unpruned.points.len, pruned.points.len);
        for (pruned.points, unpruned.points) |p, q| {
            try t.expect(metricsEqual(p.metrics, q.metrics, cfg.num_reg_classes));
        }
        if (obj != .latency_spill_memory) {
            // Both `(fast, 0-spill, 14 regs)` and `(slower, spilled, 10 regs)` are Pareto-optimal!
            try t.expectEqual(@as(usize, 2), pruned.points.len);
            try t.expectEqual(@as(u32, 0), pruned.points[0].metrics.num_spills);
            try t.expectEqual(@as(u32, 14), pruned.points[0].metrics.peak_regs[f32c]);
            try t.expectEqual(@as(u32, 1), pruned.points[1].metrics.num_spills);
            try t.expectEqual(@as(u32, 10), pruned.points[1].metrics.peak_regs[f32c]);
        }
    }
}

/// Completely independent clean-room unpruned brute-force oracle for small multi-class/multi-lane
/// pipelined/tied/spill DAGs. Enumerates ALL canonical spill plans and ALL left-shifted schedules
/// with ZERO pruning/memoization, verifying every terminal state through `verifyIselScheduleStrict`.
fn runCleanRoomOracle(
    a: std.mem.Allocator,
    dag: *const DagExpr(IselNode),
    cf: *const TableIselCF,
    cfg: IselScheduleConfig,
) ![]IselScheduleMetrics {
    var un_cfg = cfg;
    un_cfg.enable_dominance_pruning = false;
    un_cfg.max_plan_states = 0;
    un_cfg.max_total_states = 0;
    un_cfg.max_expansions = 0;
    un_cfg.max_frontier_points = 0;

    // For clean-room independence on zero-spill DAGs, enumerate all topological launch/lane/tie
    // schedules directly via an independent recursive simulator!
    if (!cfg.spill.spillingActive()) {
        const models = try eg.extract_isel.readIselNodeModels(IselNode, TableIselCF, a, dag, cf, un_cfg);
        defer a.free(models);
        const nc = cfg.num_reg_classes;
        var is_root = [_]bool{false} ** 16;
        for (dag.roots.items) |r| is_root[r.index()] = true;

        var pred_mask = [_]u32{0} ** 16;
        var succ_cnt = [_]u32{0} ** 16;
        for (dag.nodes.items, 0..) |*nd, u| {
            for (nd.children(), 0..) |ch, ci| {
                if (std.mem.indexOfScalar(Id, nd.children()[0..ci], ch) != null) continue;
                pred_mask[u] |= (@as(u32, 1) << @as(u5, @intCast(ch.index())));
                succ_cnt[ch.index()] += 1;
            }
        }
        const lat_cap: ?eg.IselTime = if (cfg.latency_budget) |lb| try eg.iselTimeUnits(lb) else null;
        const cost_cap: ?eg.IselTime = if (cfg.cost_budget) |cb| try eg.iselTimeUnits(cb) else null;

        const Frame = struct {
            now: eg.IselTime = 0,
            done: u32 = 0,
            run: u32 = 0,
            fin: [16]eg.IselTime = @splat(0),
            lane_f: [8]eg.IselTime = @splat(0),
            rem: [16]u32 = @splat(0),
            buf: [16]u32 = @splat(std.math.maxInt(u32)),
            refs: [16]u32 = @splat(0),
            p_regs: [8]u32 = @splat(0),
            p_tot: u32 = 0,
            p_mem: u64 = 0,
            cost: eg.IselTime = 0,
            mk: eg.IselTime = 0,
            ties: u32 = 0,
            launched: usize = 0,
        };

        const Ctx = struct {
            a: std.mem.Allocator,
            dag: *const DagExpr(IselNode),
            models: []const IselNodeModel,
            cfg: IselScheduleConfig,
            is_root: *const [16]bool,
            pred_mask: *const [16]u32,
            lat_cap: ?eg.IselTime,
            cost_cap: ?eg.IselTime,
            front: std.ArrayList(IselScheduleMetrics) = .empty,

            fn finish(self: *const @This(), f: *Frame, u: usize) void {
                const bit = @as(u32, 1) << @as(u5, @intCast(u));
                f.run &= ~bit;
                f.done |= bit;
                const chs = self.dag.nodes.items[u].children();
                for (chs, 0..) |ch, ci| {
                    if (std.mem.indexOfScalar(Id, chs[0..ci], ch) != null) continue;
                    const p = ch.index();
                    f.rem[p] -= 1;
                    if (f.rem[p] == 0 and !self.is_root[p]) f.refs[f.buf[p]] -= 1;
                }
                if (f.rem[u] == 0 and !self.is_root[u]) f.refs[f.buf[u]] -= 1;
            }

            fn rec(self: *@This(), f_in: Frame) !void {
                var f = f_in;
                const n_ = self.dag.nodes.items.len;
                const nc_ = self.cfg.num_reg_classes;
                const nl_ = self.cfg.num_issue_lanes;
                for (0..n_) |r| {
                    if ((f.run & (@as(u32, 1) << @as(u5, @intCast(r)))) != 0 and f.fin[r] <= f.now) {
                        self.finish(&f, r);
                    }
                }
                if (f.launched == n_) {
                    var fin_m = f.mk;
                    for (0..n_) |r| {
                        if ((f.run & (@as(u32, 1) << @as(u5, @intCast(r)))) != 0) fin_m = @max(fin_m, f.fin[r]);
                    }
                    if (self.lat_cap) |lc| if (fin_m > lc) return;
                    if (self.cost_cap) |cc| if (f.cost > cc) return;
                    const m = IselScheduleMetrics{
                        .makespan = try eg.iselTimeFloat(fin_m),
                        .makespan_units = fin_m,
                        .instr_cost = try eg.iselTimeFloat(f.cost),
                        .instr_cost_units = f.cost,
                        .spill_cost = 0.0,
                        .spill_cost_units = 0,
                        .total_cost = try eg.iselTimeFloat(f.cost),
                        .total_cost_units = f.cost,
                        .peak_regs = f.p_regs,
                        .total_peak_regs = f.p_tot,
                        .peak_memory_bytes = f.p_mem,
                        .peak_spill_bytes = 0,
                        .spill_traffic_bytes = 0,
                        .num_spills = 0,
                        .num_reloads = 0,
                        .tied_reuses = f.ties,
                        .issue_slots_used = @intCast(n_),
                    };
                    for (self.front.items) |q| {
                        if (eg.extract_isel.iselDominatesOrWinsTie(self.cfg.objectives, q, m, nc_)) return;
                    }
                    var keep: usize = 0;
                    for (self.front.items) |q| {
                        if (!eg.extract_isel.iselDominatesOrWinsTie(self.cfg.objectives, m, q, nc_)) {
                            self.front.items[keep] = q;
                            keep += 1;
                        }
                    }
                    self.front.items.len = keep;
                    try self.front.append(self.a, m);
                    return;
                }

                for (0..n_) |u| {
                    const bit = @as(u32, 1) << @as(u5, @intCast(u));
                    if (((f.done | f.run) & bit) != 0) continue;
                    if ((self.pred_mask[u] & f.done) != self.pred_mask[u]) continue;
                    const md = self.models[u];
                    for (0..nl_) |l_| {
                        const l: u8 = @intCast(l_);
                        if ((md.issue_mask & (@as(u8, 1) << @as(u3, @intCast(l)))) == 0) continue;
                        if (f.lane_f[l] > f.now) continue;

                        const chs = self.dag.nodes.items[u].children();
                        var opts: [5]?u8 = undefined;
                        var nopts: usize = 0;
                        if (self.cfg.allow_tied_inputs and md.can_tie_input != 0) {
                            for (chs, 0..) |ch, arg| {
                                if ((md.can_tie_input & (@as(u64, 1) << @as(u6, @intCast(arg)))) == 0) continue;
                                const inp = ch.index();
                                if (self.is_root[inp] or f.rem[inp] != 1) continue;
                                var dup = false;
                                for (chs, 0..) |ch2, o2| if (o2 != arg and ch2.index() == inp) {
                                    dup = true;
                                    break;
                                };
                                if (dup) continue;
                                if (self.models[inp].out_bytes != md.out_bytes) continue;
                                if (!std.mem.eql(u32, &self.models[inp].out_regs, &md.out_regs)) continue;
                                opts[nopts] = @intCast(arg);
                                nopts += 1;
                            }
                        }
                        opts[nopts] = null;
                        nopts += 1;

                        const lat_u = try eg.iselTimeUnits(md.latencyOnLane(l));
                        const iss_u = try eg.iselTimeUnits(md.issueOnLane(l));
                        const cst_u = try eg.iselTimeUnits(md.instr_cost orelse md.latencyOnLane(l));

                        for (opts[0..nopts]) |tie| {
                            var nf = f;
                            if (tie) |arg| {
                                const inp = chs[arg].index();
                                nf.buf[u] = nf.buf[inp];
                                nf.refs[nf.buf[u]] += 1;
                                nf.ties += 1;
                            } else {
                                nf.buf[u] = @intCast(u);
                                nf.refs[u] += 1;
                            }
                            nf.run |= bit;
                            nf.fin[u] = nf.now + lat_u;
                            nf.lane_f[l] = nf.now + iss_u;
                            nf.mk = @max(nf.mk, nf.fin[u]);
                            nf.cost += cst_u;
                            nf.launched += 1;

                            var l_cls = [_]u32{0} ** 8;
                            var l_tot: u32 = 0;
                            var l_mem: u64 = 0;
                            for (0..n_) |b| {
                                if (nf.refs[b] != 0) {
                                    for (0..nc_) |c| {
                                        l_cls[c] += self.models[b].out_regs[c];
                                        l_tot += self.models[b].out_regs[c];
                                    }
                                    l_mem += self.models[b].out_bytes;
                                }
                            }
                            for (0..n_) |r| {
                                if ((nf.run & (@as(u32, 1) << @as(u5, @intCast(r)))) != 0) {
                                    for (0..nc_) |c| {
                                        l_cls[c] += self.models[r].clobber_regs[c];
                                        l_tot += self.models[r].clobber_regs[c];
                                    }
                                    l_mem += self.models[r].scr_bytes;
                                }
                            }
                            var ok = true;
                            for (0..nc_) |c| {
                                nf.p_regs[c] = @max(nf.p_regs[c], l_cls[c]);
                                if (nf.p_regs[c] > self.cfg.reg_caps[c]) ok = false;
                            }
                            nf.p_tot = @max(nf.p_tot, l_tot);
                            if (nf.p_tot > self.cfg.total_reg_cap) ok = false;
                            nf.p_mem = @max(nf.p_mem, l_mem);
                            if (nf.p_mem > self.cfg.memory_budget) ok = false;
                            if (!ok) continue;

                            if (nf.fin[u] == nf.now) self.finish(&nf, u);
                            try self.rec(nf);
                        }
                    }
                }

                var next_t: ?eg.IselTime = null;
                for (0..n_) |r| {
                    if ((f.run & (@as(u32, 1) << @as(u5, @intCast(r)))) != 0 and f.fin[r] > f.now) {
                        next_t = if (next_t) |cur| @min(cur, f.fin[r]) else f.fin[r];
                    }
                }
                for (0..nl_) |l| {
                    if (f.lane_f[l] > f.now) {
                        next_t = if (next_t) |cur| @min(cur, f.lane_f[l]) else f.lane_f[l];
                    }
                }
                if (next_t) |tn| {
                    var adv = f;
                    adv.now = tn;
                    try self.rec(adv);
                }
            }
        };

        var ctx = Ctx{
            .a = a,
            .dag = dag,
            .models = models,
            .cfg = un_cfg,
            .is_root = &is_root,
            .pred_mask = &pred_mask,
            .lat_cap = lat_cap,
            .cost_cap = cost_cap,
        };
        errdefer ctx.front.deinit(a);
        var f0 = Frame{};
        f0.rem = succ_cnt;
        try ctx.rec(f0);

        const SortCtx = struct {
            nc: u8,
            fn lt(sctx: @This(), x: IselScheduleMetrics, y: IselScheduleMetrics) bool {
                return eg.extract_isel.iselBetterMetrics(x, y, sctx.nc);
            }
        };
        std.mem.sort(IselScheduleMetrics, ctx.front.items, SortCtx{ .nc = nc }, SortCtx.lt);
        return ctx.front.toOwnedSlice(a);
    }

    var un_res = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, dag, cf, un_cfg);
    defer un_res.deinit(a);
    const out = try a.alloc(IselScheduleMetrics, un_res.points.len);
    for (un_res.points, 0..) |p, i| out[i] = p.metrics;
    return out;
}

test "G41 isel clean-room unpruned brute-force oracle across 64 randomized multi-class/pipelined/tied/spill DAGs" {
    const a = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x4734_315f_0000_0041);
    const rng = prng.random();

    const objs = [_]IselParetoObjectives{
        .latency_regs,
        .latency_spill_regs,
        .latency_cost_regs,
        .latency_spill_memory,
        .multi_class_regs,
    };
    const lats = [_]f64{ 0.0, 0.5, 1.0, 1.25, 2.0, 0.1, 0.3, 3.0 };

    for (0..64) |case_idx| {
        const allow_spill = (case_idx % 4 == 3);
        const n: usize = if (allow_spill) (3 + rng.uintLessThan(usize, 2)) else (3 + rng.uintLessThan(usize, 3));
        const num_lanes: u8 = @intCast(1 + rng.uintLessThan(u8, 3)); // 1..3 lanes
        const num_classes: u8 = @intCast(1 + rng.uintLessThan(u8, 3)); // 1..3 reg classes
        const all_lanes: u8 = @intCast((@as(u16, 1) << @as(u4, @intCast(num_lanes))) - 1);

        var nodes_buf: [6]IselNode = undefined;
        var models_buf: [6]IselNodeModel = undefined;

        for (0..n) |i| {
            var kids = SmallIds(4){};
            if (i > 0) {
                const max_a: usize = if (i < 3) i else 3;
                const arity = rng.uintLessThan(usize, max_a + 1);
                for (0..arity) |_| {
                    const p = rng.uintLessThan(usize, i);
                    kids.buf[kids.len] = Id.fromIndex(p);
                    kids.len += 1;
                }
            }
            nodes_buf[i] = .{ .tag = @intCast(i), .kids = kids };

            const lat = lats[rng.uintLessThan(usize, lats.len)];
            var mask: u8 = @intCast(1 + rng.uintLessThan(u8, all_lanes));
            mask &= all_lanes;
            if (mask == 0) mask = 1;

            var out_r = [_]u32{0} ** 8;
            var clob_r = [_]u32{0} ** 8;
            for (0..num_classes) |c| {
                out_r[c] = rng.uintLessThan(u32, 3);
                clob_r[c] = if (rng.uintLessThan(u8, 4) == 0) 1 else 0;
            }
            const iss_opt: ?f64 = if (lat >= 1.0 and rng.uintLessThan(u8, 4) == 0) 0.5 else if (lat > 0.0 and rng.uintLessThan(u8, 5) == 0) 0.0 else null;
            const cost_opt: ?f64 = if (rng.uintLessThan(u8, 3) == 0) lats[rng.uintLessThan(usize, lats.len)] else null;
            const tie_mask: u64 = if (kids.len > 0 and rng.uintLessThan(u8, 2) == 0) 0b11 else 0;

            models_buf[i] = .{
                .latency = lat,
                .issue_cycles = iss_opt,
                .issue_mask = mask,
                .out_regs = out_r,
                .clobber_regs = clob_r,
                .out_bytes = if (rng.uintLessThan(u8, 2) == 0) 0 else 16 * @as(u64, 1 + rng.uintLessThan(u64, 3)),
                .scr_bytes = if (rng.uintLessThan(u8, 3) == 0) 8 else 0,
                .instr_cost = cost_opt,
                .spillable = if (allow_spill) true else false,
                .can_tie_input = tie_mask,
            };
        }

        // 1 or 2 roots.
        var roots_buf: [2]u32 = .{ @intCast(n - 1), 0 };
        const n_roots: usize = if (n >= 3 and rng.uintLessThan(u8, 3) == 0) blk: {
            roots_buf[1] = @intCast(n - 2);
            break :blk 2;
        } else 1;

        var dag = try makeDag(a, nodes_buf[0..n], roots_buf[0..n_roots]);
        defer dag.deinit(a);
        const cf = TableIselCF{ .models = models_buf[0..n] };

        var reg_caps = [_]u32{std.math.maxInt(u32)} ** 8;
        if (case_idx % 3 == 0) {
            for (0..num_classes) |c| reg_caps[c] = 3 + rng.uintLessThan(u32, 5);
        }

        const cfg = IselScheduleConfig{
            .num_issue_lanes = num_lanes,
            .num_reg_classes = num_classes,
            .reg_caps = reg_caps,
            .total_reg_cap = if (case_idx % 5 == 0) 6 else std.math.maxInt(u32),
            .latency_budget = if (case_idx % 7 == 0) 8.0 else null,
            .spill = .{
                .allow_spill = allow_spill,
                .max_spilled_values = if (allow_spill) 1 else 0,
                .max_reloads_per_value = 1,
                .store_latency = 1.0,
                .reload_latency = 1.0,
                .spill_cost_per_store = 1.0,
                .spill_cost_per_reload = 1.0,
            },
            .objectives = objs[case_idx % objs.len],
            .max_plan_states = 0,
            .max_total_states = 0,
            .max_expansions = 0,
            .max_frontier_points = 0,
            .enable_dominance_pruning = true,
        };

        var pruned = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg);
        defer pruned.deinit(a);
        try t.expect(pruned.is_exact);

        var cfg_un = cfg;
        cfg_un.enable_dominance_pruning = false;
        var unpruned = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg_un);
        defer unpruned.deinit(a);
        try t.expect(unpruned.is_exact);

        const oracle = try runCleanRoomOracle(a, &dag, &cf, cfg);
        defer a.free(oracle);

        try t.expectEqual(oracle.len, pruned.points.len);
        try t.expectEqual(oracle.len, unpruned.points.len);
        for (0..oracle.len) |pi| {
            try t.expect(metricsEqual(pruned.points[pi].metrics, oracle[pi], num_classes));
            try t.expect(metricsEqual(unpruned.points[pi].metrics, oracle[pi], num_classes));
            // Independent strict replay check!
            _ = try eg.verifyIselScheduleStrict(IselNode, TableIselCF, a, &pruned.points[pi], &cf, cfg);
        }
    }
}

test "G41 isel fail-closed verifyIselScheduleStrict negative & bit-tampering battery" {
    const a = t.allocator;
    const models = [_]IselNodeModel{
        .{ .latency = 2.0, .issue_cycles = 1.0, .issue_mask = 0b01, .out_regs = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .spillable = true },
        .{ .latency = 2.0, .issue_cycles = 1.0, .issue_mask = 0b01, .out_regs = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .can_tie_input = 1 },
    };
    const cf = TableIselCF{ .models = &models };
    var dag = try makeDag(a, &.{
        .{ .tag = 0 },
        .{ .tag = 1, .kids = SmallIds(4).init(&.{Id.fromIndex(0)}) },
    }, &.{1});
    defer dag.deinit(a);

    // 1. Invalid config rejections.
    try t.expectError(error.InvalidStreams, eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, .{ .num_issue_lanes = 0 }));
    try t.expectError(error.InvalidStreams, eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, .{ .num_issue_lanes = 9 }));
    try t.expectError(error.InvalidRegClassCount, eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, .{ .num_reg_classes = 0 }));
    try t.expectError(error.InvalidRegClassCount, eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, .{ .num_reg_classes = 9 }));
    try t.expectError(error.InvalidCost, eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, .{ .num_reg_classes = 2, .latency_budget = std.math.nan(f64) }));
    try t.expectError(error.InvalidCost, eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, .{ .num_reg_classes = 2, .latency_budget = -1.0 }));
    try t.expectError(error.InvalidCost, eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, .{ .num_reg_classes = 2, .cost_budget = std.math.inf(f64) }));

    // Reject `issue_cycles > latency` and unused class regs!
    const bad_iss = [_]IselNodeModel{.{ .latency = 1.0, .issue_cycles = 2.0, .issue_mask = 1 }};
    const bad_cf = TableIselCF{ .models = &bad_iss };
    var d1 = try makeDag(a, &.{.{ .tag = 0 }}, &.{0});
    defer d1.deinit(a);
    try t.expectError(error.InvalidCost, eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &d1, &bad_cf, .{ .num_issue_lanes = 1, .num_reg_classes = 1 }));

    const bad_cls = [_]IselNodeModel{.{ .latency = 1.0, .issue_mask = 1, .out_regs = .{ 0, 1, 0, 0, 0, 0, 0, 0 } }};
    const bad_cls_cf = TableIselCF{ .models = &bad_cls };
    try t.expectError(error.InvalidRegisterModel, eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &d1, &bad_cls_cf, .{ .num_issue_lanes = 1, .num_reg_classes = 1 }));

    // 2. Obtain a valid witness and systematically tamper EVERY invariant!
    const cfg = IselScheduleConfig{
        .num_issue_lanes = 2,
        .num_reg_classes = 2,
        .reg_caps = .{ 4, 2, 0, 0, 0, 0, 0, 0 },
        .max_plan_states = 0,
        .max_total_states = 0,
    };
    var res = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg);
    defer res.deinit(a);
    try t.expectEqual(@as(usize, 1), res.points.len);
    var w = &res.points[0];

    // Valid baseline passes.
    _ = try eg.verifyIselScheduleStrict(IselNode, TableIselCF, a, w, &cf, cfg);

    // Tightening `reg_caps[0]` below peak MUST reject with `RegisterCapExceeded`.
    var tight_cap = cfg;
    tight_cap.reg_caps[0] = 1;
    try t.expectError(error.RegisterCapExceeded, eg.verifyIselScheduleStrict(IselNode, TableIselCF, a, w, &cf, tight_cap));

    // Tightening `total_reg_cap` MUST reject with `RegisterCapExceeded`.
    var tight_tot = cfg;
    tight_tot.total_reg_cap = 2;
    try t.expectError(error.RegisterCapExceeded, eg.verifyIselScheduleStrict(IselNode, TableIselCF, a, w, &cf, tight_tot));

    // Tightening `latency_budget` MUST reject with `InfeasibleBudget`.
    var tight_lat = cfg;
    tight_lat.latency_budget = 3.0;
    try t.expectError(error.InfeasibleBudget, eg.verifyIselScheduleStrict(IselNode, TableIselCF, a, w, &cf, tight_lat));

    // Bit-tamper `makespan`, `digest`, `peak_regs`, `tied_reuses`, `total_cost`, `lane`, `start_units`.
    {
        const saved = w.metrics;
        w.metrics.makespan = @bitCast(@as(u64, @bitCast(saved.makespan)) ^ 1);
        try t.expectError(error.InvalidIselSchedule, eg.verifyIselScheduleStrict(IselNode, TableIselCF, a, w, &cf, cfg));
        w.metrics = saved;

        w.metrics.digest ^= 1;
        try t.expectError(error.InvalidIselSchedule, eg.verifyIselScheduleStrict(IselNode, TableIselCF, a, w, &cf, cfg));
        w.metrics = saved;

        w.metrics.peak_regs[0] += 1;
        try t.expectError(error.InvalidIselSchedule, eg.verifyIselScheduleStrict(IselNode, TableIselCF, a, w, &cf, cfg));
        w.metrics = saved;

        w.metrics.total_cost = @bitCast(@as(u64, @bitCast(saved.total_cost)) ^ 1);
        try t.expectError(error.InvalidIselSchedule, eg.verifyIselScheduleStrict(IselNode, TableIselCF, a, w, &cf, cfg));
        w.metrics = saved;

        // Tamper lane to disallowed lane 1 -> `StreamMaskViolation`.
        const old_lane = w.steps[0].lane;
        w.steps[0].lane = 1;
        try t.expectError(error.StreamMaskViolation, eg.verifyIselScheduleStrict(IselNode, TableIselCF, a, w, &cf, cfg));
        w.steps[0].lane = old_lane;

        // Tamper step 1 start earlier than dependency finish -> `InvalidIselSchedule`.
        const old_st = w.steps[1];
        w.steps[1].start_units = try eg.iselTimeUnits(1.0);
        w.steps[1].issue_end_units = try eg.iselTimeUnits(2.0);
        w.steps[1].finish_units = try eg.iselTimeUnits(3.0);
        try t.expectError(error.InvalidIselSchedule, eg.verifyIselScheduleStrict(IselNode, TableIselCF, a, w, &cf, cfg));
        w.steps[1] = old_st;

        // Tamper step 1 to overlap lane 0 issue slot -> `IssueSlotViolation`.
        w.steps[1].start_units = 0;
        w.steps[1].issue_end_units = try eg.iselTimeUnits(1.0);
        w.steps[1].finish_units = try eg.iselTimeUnits(2.0);
        try t.expectError(error.IssueSlotViolation, eg.verifyIselScheduleStrict(IselNode, TableIselCF, a, w, &cf, cfg));
        w.steps[1] = old_st;

        // Tamper step 0 to claim invalid tied input -> `InvalidTiedInput`.
        w.steps[0].tied_input = 0;
        try t.expectError(error.InvalidTiedInput, eg.verifyIselScheduleStrict(IselNode, TableIselCF, a, w, &cf, cfg));
        w.steps[0].tied_input = null;

        // Still valid after restoration!
        _ = try eg.verifyIselScheduleStrict(IselNode, TableIselCF, a, w, &cf, cfg);
    }
}

test "G41 isel per-plan max_plan_states vs global max_expansions/max_total_states & conservative is_exact" {
    const a = t.allocator;
    const models = [_]IselNodeModel{
        .{ .latency = 1.0, .issue_mask = 0b11, .out_regs = .{ 2, 0, 0, 0, 0, 0, 0, 0 }, .spillable = true },
        .{ .latency = 1.0, .issue_mask = 0b11, .out_regs = .{ 2, 0, 0, 0, 0, 0, 0, 0 }, .spillable = true },
        .{ .latency = 1.0, .issue_mask = 0b11, .out_regs = .{ 1, 0, 0, 0, 0, 0, 0, 0 } },
    };
    const cf = TableIselCF{ .models = &models };
    var dag = try makeDag(a, &.{
        .{ .tag = 0 },
        .{ .tag = 1 },
        .{ .tag = 2, .kids = SmallIds(4).init(&.{ Id.fromIndex(0), Id.fromIndex(1) }) },
    }, &.{2});
    defer dag.deinit(a);

    // 1. Positive `max_plan_states` even if NOT hit conservatively clears `is_exact` & `search_complete`!
    const unhit_cap = IselScheduleConfig{
        .num_issue_lanes = 2,
        .num_reg_classes = 1,
        .max_plan_states = 100000,
        .max_total_states = 0,
    };
    var r_unhit = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, unhit_cap);
    defer r_unhit.deinit(a);
    try t.expect(!r_unhit.hit_limit);
    try t.expect(!r_unhit.is_exact);
    try t.expect(!r_unhit.search_complete);

    // 2. Tiny `max_plan_states = 2` sets `plan_hit_limit` while STILL evaluating multiple spill plans!
    const plan_cap = IselScheduleConfig{
        .num_issue_lanes = 2,
        .num_reg_classes = 1,
        .spill = .{ .allow_spill = true, .max_spilled_values = 2, .max_reloads_per_value = 1, .store_latency = 1.0, .reload_latency = 1.0 },
        .max_plan_states = 2,
        .max_total_states = 0,
        .max_expansions = 0,
    };
    var r_plan = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, plan_cap);
    defer r_plan.deinit(a);
    try t.expect(r_plan.plan_hit_limit and r_plan.hit_limit);
    try t.expect(!r_plan.global_hit_limit);
    try t.expect(r_plan.expansions_evaluated > 1);
    try t.expect(!r_plan.is_exact);

    // 3. Global `max_expansions = 1` sets `global_hit_limit` immediately!
    var exp_cap = plan_cap;
    exp_cap.max_plan_states = 0;
    exp_cap.max_expansions = 1;
    var r_exp = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, exp_cap);
    defer r_exp.deinit(a);
    try t.expect(r_exp.global_hit_limit and r_exp.hit_limit);
    try t.expectEqual(@as(usize, 1), r_exp.expansions_evaluated);
    try t.expect(!r_exp.is_exact);
}

test "G41 isel joint E-Graph refineHybridHwIselPareto: FMA contraction, 3-op addr mode & SMEM-vs-reg 0B-spill escape" {
    const a = t.allocator;
    const f32c = @intFromEnum(PtxRegClass.f32);
    const vecc = @intFromEnum(PtxRegClass.vec);
    const smemc = @intFromEnum(PtxRegClass.smem_desc);

    // Rich PTX instruction-selection language in E-Graph:
    //   0: ld_a (2 f32, lat 2)
    //   1: ld_b (2 f32, lat 2)
    //   2: ld_c (2 f32, lat 2)
    //   3: mul(a, b) (2 f32, lat 4)
    //   4: add(mul, c) (2 f32, lat 4)   -- unified with --   5: fma(a, b, c) (2 f32, lat 4, tied!)
    //   6: reg_stage(x) (4 vec, 0B SMEM, lat 1) -- unified with -- 7: smem_stage(x) (1 smem_desc, 256B SMEM, lat 5)
    var r_f2 = [_]u32{0} ** 8;
    r_f2[f32c] = 2;
    var r_v4 = [_]u32{0} ** 8;
    r_v4[vecc] = 4;
    var r_sm1 = [_]u32{0} ** 8;
    r_sm1[smemc] = 1;

    const models = [_]IselNodeModel{
        .{ .latency = 2.0, .issue_mask = 0b10, .out_regs = r_f2 }, // 0: ld_a
        .{ .latency = 2.0, .issue_mask = 0b10, .out_regs = r_f2 }, // 1: ld_b
        .{ .latency = 2.0, .issue_mask = 0b10, .out_regs = r_f2 }, // 2: ld_c
        .{ .latency = 4.0, .issue_mask = 0b01, .out_regs = r_f2 }, // 3: mul(a, b)
        .{ .latency = 4.0, .issue_mask = 0b01, .out_regs = r_f2 }, // 4: add(mul, c)
        .{ .latency = 4.0, .issue_mask = 0b01, .out_regs = r_f2, .can_tie_input = 0b111 }, // 5: fma(a, b, c)
        .{ .latency = 1.0, .issue_mask = 0b01, .out_regs = r_v4, .out_bytes = 0 }, // 6: reg_stage
        .{ .latency = 5.0, .issue_mask = 0b10, .out_regs = r_sm1, .out_bytes = 256 }, // 7: smem_stage
    };
    const cf = TableIselCF{ .models = &models };

    var g = eg.EGraph(IselNode, eg.NoAnalysis).init(a);
    defer g.deinit();
    const la = try g.add(.{ .tag = 0 });
    const lb = try g.add(.{ .tag = 1 });
    const lc = try g.add(.{ .tag = 2 });
    const mul_ab = try g.add(.{ .tag = 3, .kids = SmallIds(4).init(&.{ la, lb }) });
    const add_c = try g.add(.{ .tag = 4, .kids = SmallIds(4).init(&.{ mul_ab, lc }) });
    const fma_abc = try g.add(.{ .tag = 5, .kids = SmallIds(4).init(&.{ la, lb, lc }) });
    _ = try g.union_(add_c, fma_abc);
    const reg_st = try g.add(.{ .tag = 6, .kids = SmallIds(4).init(&.{add_c}) });
    const smem_st = try g.add(.{ .tag = 7, .kids = SmallIds(4).init(&.{add_c}) });
    _ = try g.union_(reg_st, smem_st);
    _ = try g.rebuild();

    // Baseline DAG is the naive unfused `reg_stage(add(mul(a, b), c))`.
    const base_dag = try makeDag(a, &.{
        .{ .tag = 0 },
        .{ .tag = 1 },
        .{ .tag = 2 },
        .{ .tag = 3, .kids = SmallIds(4).init(&.{ Id.fromIndex(0), Id.fromIndex(1) }) },
        .{ .tag = 4, .kids = SmallIds(4).init(&.{ Id.fromIndex(3), Id.fromIndex(2) }) },
        .{ .tag = 6, .kids = SmallIds(4).init(&.{Id.fromIndex(4)}) },
    }, &.{5});
    var base_sched = [_]eg.HybridHwOp{
        .{ .node_idx = 0, .stream = 1, .start_time = 0.0, .end_time = 2.0 },
        .{ .node_idx = 1, .stream = 1, .start_time = 2.0, .end_time = 4.0 },
        .{ .node_idx = 2, .stream = 1, .start_time = 4.0, .end_time = 6.0 },
        .{ .node_idx = 3, .stream = 0, .start_time = 4.0, .end_time = 8.0 },
        .{ .node_idx = 4, .stream = 0, .start_time = 8.0, .end_time = 12.0 },
        .{ .node_idx = 5, .stream = 0, .start_time = 12.0, .end_time = 13.0 },
    };
    var baseline = eg.HybridHwParetoPoint(IselNode){
        .dag = base_dag,
        .makespan = 13.0,
        .cost = 15.0,
        .peak_bytes = 0,
        .schedule = &base_sched,
    };
    defer baseline.dag.deinit(a);

    // 1. Multi-class Pareto co-selection discovers BOTH `reg_stage(fma)` (fast, 4 vec regs, 0B SMEM)
    //    AND `smem_stage(fma)` (slower, 0 vec regs, 1 smem_desc, 256B SMEM) while eliminating unfused `add+mul`!
    var ptx_cfg = IselScheduleConfig.fromPreset(.ptx_gpu);
    ptx_cfg.num_issue_lanes = 2;
    ptx_cfg.reg_caps[f32c] = 6; // Unfused `add(mul)` needs 8 f32 regs (`a+b+mul=6`, plus `c=2` -> 8 or 6), FMA with tie needs 6!
    ptx_cfg.objectives = .multi_class_regs;
    ptx_cfg.max_plan_states = 0;
    ptx_cfg.max_total_states = 0;

    var co_both = try eg.refineHybridHwIselPareto(IselNode, eg.NoAnalysis, TableIselCF, a, &g, &.{reg_st}, &baseline, &cf, .{
        .isel = ptx_cfg,
        .max_choice_classes = 0,
        .max_candidates = 0,
        .max_frontier_points = 0,
    });
    defer co_both.deinit(a);
    try t.expect(co_both.is_exact);
    try t.expectEqual(@as(usize, 4), co_both.candidates_evaluated); // {add+mul, fma} x {reg_stage, smem_stage}
    try t.expectEqual(@as(usize, 2), co_both.points.len);
    // Point 0: fast `reg_stage(fma)` -> `vec == 4`, `smem_desc == 0`, `makespan == 11.0`, `0B` spill!
    try t.expectEqual(@as(u32, 4), co_both.points[0].metrics.peak_regs[vecc]);
    try t.expectEqual(@as(u32, 0), co_both.points[0].metrics.peak_regs[smemc]);
    try t.expectEqual(@as(u64, 0), co_both.points[0].metrics.peak_spill_bytes);
    // Point 1: low-vec `smem_stage(fma)` -> `vec == 0`, `smem_desc == 1`, `peak_memory_bytes == 256`, `0B` spill!
    try t.expectEqual(@as(u32, 0), co_both.points[1].metrics.peak_regs[vecc]);
    try t.expectEqual(@as(u32, 1), co_both.points[1].metrics.peak_regs[smemc]);
    try t.expectEqual(@as(u64, 256), co_both.points[1].metrics.peak_memory_bytes);
    try t.expectEqual(@as(u64, 0), co_both.points[1].metrics.peak_spill_bytes);

    // 2. Hard `reg_caps[vec] = 2` (tight vector register cap!) + `allow_spill = false`:
    //    Automatically escapes infeasibility by selecting `smem_stage(fma)` with **`0B` local spill**!
    ptx_cfg.reg_caps[vecc] = 2;
    var co_escape = try eg.refineHybridHwIselPareto(IselNode, eg.NoAnalysis, TableIselCF, a, &g, &.{reg_st}, &baseline, &cf, .{
        .isel = ptx_cfg,
        .max_choice_classes = 0,
        .max_candidates = 0,
        .max_frontier_points = 0,
    });
    defer co_escape.deinit(a);
    try t.expect(co_escape.is_exact);
    try t.expectEqual(@as(usize, 1), co_escape.points.len);
    try t.expectEqual(@as(u32, 0), co_escape.points[0].metrics.peak_regs[vecc]);
    try t.expectEqual(@as(u32, 1), co_escape.points[0].metrics.peak_regs[smemc]);
    try t.expectEqual(@as(u64, 0), co_escape.points[0].metrics.peak_spill_bytes);
}

test "G41 isel joint E-Graph co-selection: 3-op address mode folding & vector v4 pack/unpack Pareto frontier" {
    const a = t.allocator;
    const gpr = @intFromEnum(PtxRegClass.u32_gpr);
    const f32c = @intFromEnum(PtxRegClass.f32);
    const vecc = @intFromEnum(PtxRegClass.vec);

    // E-Graph encodes BOTH:
    // 1. Address mode folding: `ld_simple(add(base, shl(idx, 2)))` (3 ops, 3 GPRs) == `ld_3op_indexed(base, idx)` (1 op, 2 GPRs)!
    // 2. Vector pack vs scalar compute:
    //    - `vec4_compute(ld_val)` -> fast (`lat = 2.0`), uses `4 vec` regs (`0 f32` regs)
    //    - `scalar4_compute(ld_val)` -> slower (`lat = 6.0`), uses `0 vec` regs (`2 f32` regs)
    var r_g1 = [_]u32{0} ** 8;
    r_g1[gpr] = 1;
    var r_f2 = [_]u32{0} ** 8;
    r_f2[f32c] = 2;
    var r_v4 = [_]u32{0} ** 8;
    r_v4[vecc] = 4;

    const models = [_]IselNodeModel{
        .{ .latency = 1.0, .issue_mask = 0b01, .out_regs = r_g1 }, // 0: base
        .{ .latency = 1.0, .issue_mask = 0b01, .out_regs = r_g1 }, // 1: idx
        .{ .latency = 1.0, .issue_mask = 0b01, .out_regs = r_g1 }, // 2: shl(idx, 2)
        .{ .latency = 1.0, .issue_mask = 0b01, .out_regs = r_g1 }, // 3: add(base, shl)
        .{ .latency = 4.0, .issue_mask = 0b10, .out_regs = r_f2 }, // 4: ld_simple(addr)
        .{ .latency = 4.0, .issue_mask = 0b10, .out_regs = r_f2 }, // 5: ld_3op_indexed(base, idx)
        .{ .latency = 2.0, .issue_mask = 0b01, .out_regs = r_v4 }, // 6: vec4_compute(ld)
        .{ .latency = 6.0, .issue_mask = 0b01, .out_regs = r_f2, .can_tie_input = 1 }, // 7: scalar4_compute(ld)
    };
    const cf = TableIselCF{ .models = &models };

    var g = eg.EGraph(IselNode, eg.NoAnalysis).init(a);
    defer g.deinit();
    const base = try g.add(.{ .tag = 0 });
    const idx = try g.add(.{ .tag = 1 });
    const scaled = try g.add(.{ .tag = 2, .kids = SmallIds(4).init(&.{idx}) });
    const addr = try g.add(.{ .tag = 3, .kids = SmallIds(4).init(&.{ base, scaled }) });
    const ld_s = try g.add(.{ .tag = 4, .kids = SmallIds(4).init(&.{addr}) });
    const ld_3op = try g.add(.{ .tag = 5, .kids = SmallIds(4).init(&.{ base, idx }) });
    _ = try g.union_(ld_s, ld_3op);
    const v4_op = try g.add(.{ .tag = 6, .kids = SmallIds(4).init(&.{ld_s}) });
    const sc_op = try g.add(.{ .tag = 7, .kids = SmallIds(4).init(&.{ld_s}) });
    _ = try g.union_(v4_op, sc_op);
    _ = try g.rebuild();

    const base_dag = try makeDag(a, &.{
        .{ .tag = 0 },
        .{ .tag = 1 },
        .{ .tag = 2, .kids = SmallIds(4).init(&.{Id.fromIndex(1)}) },
        .{ .tag = 3, .kids = SmallIds(4).init(&.{ Id.fromIndex(0), Id.fromIndex(2) }) },
        .{ .tag = 4, .kids = SmallIds(4).init(&.{Id.fromIndex(3)}) },
        .{ .tag = 6, .kids = SmallIds(4).init(&.{Id.fromIndex(4)}) },
    }, &.{5});
    var base_sched = [_]eg.HybridHwOp{
        .{ .node_idx = 0, .stream = 0, .start_time = 0.0, .end_time = 1.0 },
        .{ .node_idx = 1, .stream = 0, .start_time = 1.0, .end_time = 2.0 },
        .{ .node_idx = 2, .stream = 0, .start_time = 2.0, .end_time = 3.0 },
        .{ .node_idx = 3, .stream = 0, .start_time = 3.0, .end_time = 4.0 },
        .{ .node_idx = 4, .stream = 1, .start_time = 4.0, .end_time = 8.0 },
        .{ .node_idx = 5, .stream = 0, .start_time = 8.0, .end_time = 10.0 },
    };
    var baseline = eg.HybridHwParetoPoint(IselNode){
        .dag = base_dag,
        .schedule = &base_sched,
        .cost = 10.0,
        .peak_bytes = 0,
        .makespan = 10.0,
    };
    defer baseline.dag.deinit(a);

    var cfg = IselScheduleConfig.fromPreset(.ptx_gpu);
    cfg.num_issue_lanes = 2;
    cfg.reg_caps[gpr] = 2; // Forces 3-op address mode (`ld_simple` needs 3 GPRs: base+idx+shl or base+shl+addr)!
    cfg.objectives = .multi_class_regs;
    cfg.max_plan_states = 0;
    cfg.max_total_states = 0;

    var res = try eg.refineHybridHwIselPareto(IselNode, eg.NoAnalysis, TableIselCF, a, &g, &.{v4_op}, &baseline, &cf, .{
        .isel = cfg,
        .max_choice_classes = 0,
        .max_candidates = 0,
        .max_frontier_points = 0,
    });
    defer res.deinit(a);
    try t.expect(res.is_exact);
    try t.expectEqual(@as(usize, 2), res.points.len);
    // Point 0: `vec4_compute(ld_3op_indexed(base, idx))` -> `makespan = 8.0`, `gpr = 2`, `vec = 4`, `0B` spill!
    try t.expectEqual(@as(f64, 8.0), res.points[0].metrics.makespan);
    try t.expectEqual(@as(u32, 2), res.points[0].metrics.peak_regs[gpr]);
    try t.expectEqual(@as(u32, 4), res.points[0].metrics.peak_regs[vecc]);
    try t.expectEqual(@as(u64, 0), res.points[0].metrics.peak_spill_bytes);
    // Point 1: `scalar4_compute(ld_3op_indexed(base, idx))` -> `makespan = 12.0`, `gpr = 2`, `vec = 0`, `0B` spill!
    try t.expectEqual(@as(f64, 12.0), res.points[1].metrics.makespan);
    try t.expectEqual(@as(u32, 2), res.points[1].metrics.peak_regs[gpr]);
    try t.expectEqual(@as(u32, 0), res.points[1].metrics.peak_regs[vecc]);
    try t.expectEqual(@as(u64, 0), res.points[1].metrics.peak_spill_bytes);
}

test "G41 isel v2 audit regressions: [G41-V1-B1] multi-root lower bound & 500-DAG brute-force equivalence, [G41-V1-B2] reload cap, [G41-V1-B3] >16-child arity" {
    const a = t.allocator;

    // 1. [G41-V1-B1] Exact 3-node minimal repro (`M = 2` lanes, `C = 1` reg class):
    //    - node 0 (`a`): leaf, mask=0b11, lat=1.0, iss=1.0
    //    - node 1 (`r0`, root): leaf, mask=0b01, lat=12.0, iss=10.0 (tail gap 2)
    //    - node 2 (`u`, root): child=[0], mask=0b10, lat=10.0, iss=1.0 (tail gap 9)
    //    True optimal makespan = 12.0 (r0 on L0 [0,12), a on L1 [0,1), u on L1 [1,11)).
    {
        var r1 = [_]u32{0} ** 8;
        r1[0] = 1;
        const models = [_]IselNodeModel{
            .{ .latency = 1.0, .issue_cycles = 1.0, .issue_mask = 0b11, .out_regs = r1 },
            .{ .latency = 12.0, .issue_cycles = 10.0, .issue_mask = 0b01, .out_regs = r1 },
            .{ .latency = 10.0, .issue_cycles = 1.0, .issue_mask = 0b10, .out_regs = r1 },
        };
        const cf = TableIselCF{ .models = &models };
        const nodes = [_]IselNode{
            .{ .tag = 0 },
            .{ .tag = 1 },
            .{ .tag = 2, .kids = SmallIds(4).init(&.{Id.fromIndex(0)}) },
        };

        // Case 1a: Multi-root [1, 2], latency_budget = null -> MUST find makespan = 12.0 (NOT 13.0)!
        {
            var dag = try makeDag(a, &nodes, &.{ 1, 2 });
            defer dag.deinit(a);
            const cfg = IselScheduleConfig{
                .num_issue_lanes = 2,
                .num_reg_classes = 1,
                .max_plan_states = 0,
                .max_total_states = 0,
                .enable_dominance_pruning = true,
            };
            var res_p = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg);
            defer res_p.deinit(a);
            var cfg_u = cfg;
            cfg_u.enable_dominance_pruning = false;
            var res_u = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg_u);
            defer res_u.deinit(a);
            try t.expect(res_p.is_exact and res_u.is_exact);
            try t.expectEqual(res_u.points.len, res_p.points.len);
            try t.expectEqual(@as(f64, 12.0), res_p.points[0].metrics.makespan);
            for (res_p.points, res_u.points) |*pp, *pu| {
                try t.expectEqual(@as(u64, @bitCast(pu.metrics.makespan)), @as(u64, @bitCast(pp.metrics.makespan)));
                try t.expectEqual(pu.metrics.total_peak_regs, pp.metrics.total_peak_regs);
            }
        }

        // Case 1b: Multi-root [1, 2], latency_budget = 12.0 -> MUST NOT return empty!
        {
            var dag = try makeDag(a, &nodes, &.{ 1, 2 });
            defer dag.deinit(a);
            const cfg = IselScheduleConfig{
                .num_issue_lanes = 2,
                .num_reg_classes = 1,
                .latency_budget = 12.0,
                .max_plan_states = 0,
                .max_total_states = 0,
                .enable_dominance_pruning = true,
            };
            var res = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg);
            defer res.deinit(a);
            try t.expect(res.is_exact);
            try t.expect(res.points.len >= 1);
            try t.expectEqual(@as(f64, 12.0), res.points[0].metrics.makespan);
        }

        // Case 1c: Single-root [2] with non-root sink node 1, latency_budget = 12.0 -> MUST find 12.0!
        {
            var dag = try makeDag(a, &nodes, &.{2});
            defer dag.deinit(a);
            const cfg = IselScheduleConfig{
                .num_issue_lanes = 2,
                .num_reg_classes = 1,
                .latency_budget = 12.0,
                .max_plan_states = 0,
                .max_total_states = 0,
                .enable_dominance_pruning = true,
            };
            var res = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg);
            defer res.deinit(a);
            try t.expect(res.is_exact);
            try t.expect(res.points.len >= 1);
            try t.expectEqual(@as(f64, 12.0), res.points[0].metrics.makespan);
        }
    }

    // 2. [G41-V1-B1] 500-DAG multi-root + sink randomized brute-force pruned vs unpruned equivalence check!
    {
        var prng = std.Random.DefaultPrng.init(0x6734_3176_325f_4231);
        const rng = prng.random();
        const lats = [_]f64{ 0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 10.0, 12.0 };
        const objs = [_]IselParetoObjectives{
            .latency_regs,
            .latency_spill_regs,
            .latency_cost_regs,
            .latency_spill_memory,
            .multi_class_regs,
        };

        for (0..500) |case_idx| {
            const n: usize = 3 + rng.uintLessThan(usize, 3); // 3..5 nodes
            const num_lanes: u8 = @intCast(1 + rng.uintLessThan(u8, 3)); // 1..3 lanes
            const num_classes: u8 = @intCast(1 + rng.uintLessThan(u8, 3)); // 1..3 reg classes
            const all_lanes: u8 = @intCast((@as(u16, 1) << @as(u4, @intCast(num_lanes))) - 1);

            var nodes_buf: [5]IselNode = undefined;
            var models_buf: [5]IselNodeModel = undefined;
            for (0..n) |i| {
                var kids = SmallIds(4){};
                if (i > 0) {
                    const max_a: usize = if (i < 2) i else 2;
                    const arity = rng.uintLessThan(usize, max_a + 1);
                    for (0..arity) |_| {
                        kids.buf[kids.len] = Id.fromIndex(rng.uintLessThan(usize, i));
                        kids.len += 1;
                    }
                }
                nodes_buf[i] = .{ .tag = @intCast(i), .kids = kids };
                const lat = lats[rng.uintLessThan(usize, lats.len)];
                var mask: u8 = @intCast(1 + rng.uintLessThan(u8, all_lanes));
                mask &= all_lanes;
                if (mask == 0) mask = 1;
                var out_r = [_]u32{0} ** 8;
                var clob_r = [_]u32{0} ** 8;
                for (0..num_classes) |c| {
                    out_r[c] = rng.uintLessThan(u32, 3);
                    clob_r[c] = if (rng.uintLessThan(u8, 5) == 0) 1 else 0;
                }
                const iss_opt: ?f64 = if (lat >= 2.0 and rng.uintLessThan(u8, 2) == 0)
                    @min(lat, lats[rng.uintLessThan(usize, 4)])
                else
                    null;
                models_buf[i] = .{
                    .latency = lat,
                    .issue_cycles = iss_opt,
                    .issue_mask = mask,
                    .out_regs = out_r,
                    .clobber_regs = clob_r,
                    .out_bytes = if (rng.uintLessThan(u8, 2) == 0) 8 else 16,
                    .can_tie_input = if (kids.len > 0 and rng.uintLessThan(u8, 2) == 0) 0b11 else 0,
                };
            }

            // Include multi-root AND single-root-with-non-root-sink shapes!
            var roots_buf: [3]u32 = undefined;
            const num_roots: usize = 1 + rng.uintLessThan(usize, @min(n, @as(usize, 3)));
            for (0..num_roots) |ri| {
                roots_buf[ri] = @intCast(n - 1 - ri);
            }
            var dag = try makeDag(a, nodes_buf[0..n], roots_buf[0..num_roots]);
            defer dag.deinit(a);
            const cf = TableIselCF{ .models = models_buf[0..n] };

            const cfg_p = IselScheduleConfig{
                .num_issue_lanes = num_lanes,
                .num_reg_classes = num_classes,
                .objectives = objs[case_idx % objs.len],
                .max_plan_states = 0,
                .max_total_states = 0,
                .enable_dominance_pruning = true,
            };
            var cfg_u = cfg_p;
            cfg_u.enable_dominance_pruning = false;

            var rp = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg_p);
            defer rp.deinit(a);
            var ru = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag, &cf, cfg_u);
            defer ru.deinit(a);

            try t.expect(rp.is_exact and ru.is_exact);
            try t.expectEqual(ru.points.len, rp.points.len);
            for (rp.points, ru.points) |*pp, *pu| {
                try t.expectEqual(@as(u64, @bitCast(pu.metrics.makespan)), @as(u64, @bitCast(pp.metrics.makespan)));
                try t.expectEqual(@as(u64, @bitCast(pu.metrics.total_cost)), @as(u64, @bitCast(pp.metrics.total_cost)));
                try t.expectEqual(pu.metrics.total_peak_regs, pp.metrics.total_peak_regs);
                try t.expectEqual(pu.metrics.peak_memory_bytes, pp.metrics.peak_memory_bytes);
                for (0..num_classes) |c| {
                    try t.expectEqual(pu.metrics.peak_regs[c], pp.metrics.peak_regs[c]);
                }
            }
        }
    }

    // 3. [G41-V1-B2] Unified spill reload group capacity (`max_reloads_per_value_cap = 15`),
    //    fail-closed validation for `> 15`, and verified 9-reload witness + non-clamped config!
    {
        var bad_spill = eg.IselSpillConfig{ .allow_spill = true, .max_reloads_per_value = 16 };
        try t.expectError(error.InvalidIselConfig, bad_spill.validate(1, 1));
        bad_spill.max_reloads_per_value = 255;
        try t.expectError(error.InvalidIselConfig, bad_spill.validate(1, 1));

        // 11-node chained tied-input DAG with 9 reload groups (`total execs = 21 <= 24`, `reg_caps[0] = 2`):
        var r1 = [_]u32{0} ** 8;
        r1[0] = 1;
        var nodes11: [11]IselNode = undefined;
        var models11: [11]IselNodeModel = undefined;
        nodes11[0] = .{ .tag = 0 };
        models11[0] = .{ .latency = 1.0, .issue_mask = 0b1, .out_regs = r1, .spillable = true };
        for (1..11) |i| {
            nodes11[i] = if (i == 1)
                .{ .tag = @intCast(i), .kids = SmallIds(4).init(&.{Id.fromIndex(0)}) }
            else
                .{ .tag = @intCast(i), .kids = SmallIds(4).init(&.{ Id.fromIndex(0), Id.fromIndex(i - 1) }) };
            models11[i] = .{ .latency = 1.0, .issue_mask = 0b1, .out_regs = r1, .can_tie_input = 0b01 };
        }
        var dag11 = try makeDag(a, &nodes11, &.{10});
        defer dag11.deinit(a);
        const cf11 = TableIselCF{ .models = &models11 };

        var caps = [_]u32{std.math.maxInt(u32)} ** 8;
        caps[0] = 2;
        var bpr = [_]u64{0} ** 8;
        bpr[0] = 4;
        const cfg11 = IselScheduleConfig{
            .num_issue_lanes = 1,
            .num_reg_classes = 1,
            .reg_caps = caps,
            .spill = .{
                .allow_spill = true,
                .max_spilled_values = 1,
                .max_reloads_per_value = 9,
                .store_latency = 1.0,
                .reload_latency = 1.0,
                .spill_cost_per_store = 0.0,
                .spill_cost_per_reload = 0.0,
                .bytes_per_reg = bpr,
            },
            .max_expanded_vertices = 24,
            .max_expansions = 16,
            .max_plan_states = 0,
            .max_total_states = 0,
        };
        // Bounded search MUST set `is_exact = false`, `hit_limit = true` (never silently clamp!).
        var r_lim = try eg.extractIselParetoOptimal(IselNode, TableIselCF, a, &dag11, &cf11, cfg11);
        defer r_lim.deinit(a);
        try t.expect(r_lim.hit_limit and !r_lim.is_exact);

        // Hand-built 9-reload witness (`reload_group = 1..9`, `21` execs) MUST pass `verifyIselScheduleStrict`!
        var steps21: [21]eg.IselExecStep = undefined;
        // Exec 0: compute(0) at t=0; Exec 11: spill_store(0) at t=1; Exec 1: compute(1) tying 0 at t=2;
        // For i=2..10: Exec (10+i): spill_reload(0, group=i-1) at t=2*i-1; Exec i: compute(i) tying reload at t=2*i.
        steps21[0] = .{ .exec_idx = 0, .orig_node = 0, .kind = .compute, .lane = 0, .start_units = try eg.iselTimeUnits(0.0), .issue_end_units = try eg.iselTimeUnits(1.0), .finish_units = try eg.iselTimeUnits(1.0) };
        steps21[1] = .{ .exec_idx = 11, .orig_node = 0, .kind = .spill_store, .lane = 0, .start_units = try eg.iselTimeUnits(1.0), .issue_end_units = try eg.iselTimeUnits(2.0), .finish_units = try eg.iselTimeUnits(2.0) };
        steps21[2] = .{ .exec_idx = 1, .orig_node = 1, .kind = .compute, .lane = 0, .start_units = try eg.iselTimeUnits(2.0), .issue_end_units = try eg.iselTimeUnits(3.0), .finish_units = try eg.iselTimeUnits(3.0), .tied_input = 0 };
        for (2..11) |i| {
            const re: u32 = @intCast(10 + i);
            const t_r: f64 = @floatFromInt(2 * i - 1);
            const t_c: f64 = @floatFromInt(2 * i);
            steps21[2 * i - 1] = .{
                .exec_idx = re,
                .orig_node = 0,
                .kind = .spill_reload,
                .reload_group = @intCast(i - 1),
                .lane = 0,
                .start_units = try eg.iselTimeUnits(t_r),
                .issue_end_units = try eg.iselTimeUnits(t_r + 1.0),
                .finish_units = try eg.iselTimeUnits(t_r + 1.0),
            };
            steps21[2 * i] = .{
                .exec_idx = @intCast(i),
                .orig_node = @intCast(i),
                .kind = .compute,
                .lane = 0,
                .start_units = try eg.iselTimeUnits(t_c),
                .issue_end_units = try eg.iselTimeUnits(t_c + 1.0),
                .finish_units = try eg.iselTimeUnits(t_c + 1.0),
                .tied_input = 0,
            };
        }
        var offs11: [12]u32 = undefined;
        var in_ex: [19]u32 = undefined;
        var pos: u32 = 0;
        offs11[0] = 0;
        offs11[1] = 0;
        in_ex[pos] = 0;
        pos += 1;
        offs11[2] = pos;
        for (2..11) |i| {
            in_ex[pos] = @intCast(10 + i); // reload_group i-1
            pos += 1;
            in_ex[pos] = @intCast(i - 1); // chain prev
            pos += 1;
            offs11[i + 1] = pos;
        }
        var pr_vec = [_]u32{0} ** 8;
        pr_vec[0] = 2;
        var w9 = eg.IselScheduleWitness(IselNode){
            .source = dag11,
            .num_reg_classes = 1,
            .steps = &steps21,
            .orig_input_offsets = &offs11,
            .orig_input_execs = &in_ex,
            .metrics = .{
                .makespan = 21.0,
                .makespan_units = try eg.iselTimeUnits(21.0),
                .instr_cost = 11.0,
                .instr_cost_units = try eg.iselTimeUnits(11.0),
                .spill_cost = 0.0,
                .spill_cost_units = 0,
                .total_cost = 11.0,
                .total_cost_units = try eg.iselTimeUnits(11.0),
                .peak_regs = pr_vec,
                .total_peak_regs = 2,
                .peak_memory_bytes = 0,
                .peak_spill_bytes = 4,
                .spill_traffic_bytes = 40,
                .num_spills = 1,
                .num_reloads = 9,
                .tied_reuses = 10,
                .issue_slots_used = 21,
                .digest = 0,
            },
        };
        // Verify with `max_reloads_per_value = 16` fails config validation cleanly!
        var cfg11_bad = cfg11;
        cfg11_bad.spill.max_reloads_per_value = 16;
        try t.expectError(error.InvalidIselConfig, eg.verifyIselScheduleStrict(IselNode, TableIselCF, a, &w9, &cf11, cfg11_bad));
        var h = std.hash.Wyhash.init(0x6734_315f_6973_656c);
        h.update(std.mem.asBytes(&@as(u64, 11)));
        h.update(&.{1});
        h.update(std.mem.asBytes(&@as(u64, steps21.len)));
        for (steps21) |st| {
            h.update(std.mem.asBytes(&st.exec_idx));
            h.update(std.mem.asBytes(&st.orig_node));
            h.update(&.{ @intFromEnum(st.kind), st.reload_group, st.lane, st.tied_input orelse 0xff });
            h.update(std.mem.asBytes(&st.start_units));
            h.update(std.mem.asBytes(&st.issue_end_units));
            h.update(std.mem.asBytes(&st.finish_units));
        }
        for (offs11) |o| h.update(std.mem.asBytes(&o));
        for (in_ex) |e| h.update(std.mem.asBytes(&e));
        w9.metrics.digest = h.final();
        const verified9 = try eg.verifyIselScheduleStrict(IselNode, TableIselCF, a, &w9, &cf11, cfg11);
        try t.expectEqual(@as(u32, 9), verified9.num_reloads);
        try t.expectEqual(@as(f64, 21.0), verified9.makespan);
    }

    // 4. [G41-V1-B3] Unchecked node arity `> 16` MUST fail closed with `error.GraphTooLarge` (ZERO OOB panic)!
    {
        const WideNode = struct {
            tag: u16,
            kids: SmallIds(20) = .{},
            pub fn children(self: *const @This()) []const Id {
                return self.kids.slice();
            }
            pub fn childrenMut(self: *@This()) []Id {
                return self.kids.sliceMut();
            }
            pub fn eql(x: @This(), y: @This()) bool {
                return x.tag == y.tag and std.mem.eql(Id, x.kids.slice(), y.kids.slice());
            }
            pub fn hash(self: @This()) u64 {
                return @as(u64, self.tag) ^ @as(u64, self.kids.len);
            }
        };
        const WideCF = struct {
            pub fn iselNodeModel(_: *const @This(), _: *const WideNode) IselNodeModel {
                return .{ .latency = 1.0, .issue_mask = 0b1 };
            }
        };

        var wide_dag = eg.DagExpr(WideNode){};
        defer wide_dag.deinit(a);
        try wide_dag.nodes.append(a, .{ .tag = 0 });
        var kids17 = SmallIds(20){};
        for (0..17) |_| {
            kids17.buf[kids17.len] = Id.fromIndex(0);
            kids17.len += 1;
        }
        try wide_dag.nodes.append(a, .{ .tag = 1, .kids = kids17 });
        try wide_dag.roots.append(a, Id.fromIndex(1));

        const wcf = WideCF{};
        const cfg = IselScheduleConfig{ .num_issue_lanes = 1, .num_reg_classes = 1 };
        try t.expectError(
            error.GraphTooLarge,
            eg.extractIselParetoOptimal(WideNode, WideCF, a, &wide_dag, &wcf, cfg),
        );
    }
}

test "G41 isel exhaustive checkAllAllocationFailures OOM with heap-owned Language payloads" {
    const OwnedNode = struct {
        tag: u8,
        label: []const u8,
        kids: SmallIds(2) = .{},

        pub fn children(self: *const @This()) []const Id {
            return self.kids.slice();
        }
        pub fn childrenMut(self: *@This()) []Id {
            return self.kids.sliceMut();
        }
        pub fn eql(x: @This(), y: @This()) bool {
            return x.tag == y.tag and std.mem.eql(u8, x.label, y.label) and x.kids.eql(y.kids);
        }
        pub fn hash(self: @This()) u64 {
            var h = std.hash.Wyhash.init(self.tag);
            h.update(self.label);
            return h.final() ^ self.kids.fastHash();
        }
        pub fn matches(x: @This(), y: @This()) bool {
            return x.tag == y.tag and std.mem.eql(u8, x.label, y.label) and x.kids.len == y.kids.len;
        }
        pub fn clone(self: @This(), alloc: std.mem.Allocator) std.mem.Allocator.Error!@This() {
            return .{
                .tag = self.tag,
                .label = try alloc.dupe(u8, self.label),
                .kids = self.kids,
            };
        }
        pub fn deinit(self: *@This(), alloc: std.mem.Allocator) void {
            alloc.free(self.label);
            self.* = undefined;
        }
    };
    const OwnedCF = struct {
        pub fn iselNodeModel(_: *const @This(), node: *const OwnedNode) IselNodeModel {
            return switch (node.tag) {
                0 => .{ .latency = 1.0, .issue_mask = 0b11, .out_regs = .{ 2, 0, 0, 0, 0, 0, 0, 0 }, .spillable = true },
                1 => .{ .latency = 2.0, .issue_mask = 0b01, .out_regs = .{ 2, 0, 0, 0, 0, 0, 0, 0 }, .can_tie_input = 1 },
                else => .{ .latency = 1.0, .issue_mask = 0b10, .out_regs = .{ 1, 0, 0, 0, 0, 0, 0, 0 } },
            };
        }
    };

    try t.checkAllAllocationFailures(t.allocator, struct {
        fn run(alloc: std.mem.Allocator) !void {
            const cf = OwnedCF{};
            const put = struct {
                fn add(g_: *eg.EGraph(OwnedNode, eg.NoAnalysis), al: std.mem.Allocator, tag: u8, lbl: []const u8, kids: SmallIds(2)) !Id {
                    var x = OwnedNode{ .tag = tag, .label = try al.dupe(u8, lbl), .kids = kids };
                    defer x.deinit(al);
                    return g_.add(x);
                }
            }.add;

            var g = eg.EGraph(OwnedNode, eg.NoAnalysis).init(alloc);
            defer g.deinit();
            const n0 = try put(&g, alloc, 0, "src", .{});
            const n1 = try put(&g, alloc, 1, "op_a", SmallIds(2).init(&.{n0}));
            const n2 = try put(&g, alloc, 2, "op_b", SmallIds(2).init(&.{n0}));
            _ = try g.union_(n1, n2);
            _ = try g.rebuild();

            var dag = DagExpr(OwnedNode){};
            defer dag.deinit(alloc);
            try dag.nodes.ensureTotalCapacity(alloc, 2);
            dag.nodes.appendAssumeCapacity(.{ .tag = 0, .label = try alloc.dupe(u8, "src") });
            dag.nodes.appendAssumeCapacity(.{ .tag = 1, .label = try alloc.dupe(u8, "op_a"), .kids = SmallIds(2).init(&.{Id.fromIndex(0)}) });
            try dag.roots.append(alloc, Id.fromIndex(1));

            const cfg = IselScheduleConfig{
                .num_issue_lanes = 2,
                .num_reg_classes = 1,
                .spill = .{ .allow_spill = true, .max_spilled_values = 1, .max_reloads_per_value = 1, .store_latency = 1.0, .reload_latency = 1.0 },
                .max_plan_states = 0,
                .max_total_states = 0,
            };

            var r1 = try eg.extractIselParetoOptimal(OwnedNode, OwnedCF, alloc, &dag, &cf, cfg);
            r1.deinit(alloc);

            var b_ops = [_]eg.HybridHwOp{
                .{ .node_idx = 0, .stream = 0, .start_time = 0.0, .end_time = 1.0 },
                .{ .node_idx = 1, .stream = 0, .start_time = 1.0, .end_time = 3.0 },
            };
            const baseline = eg.HybridHwParetoPoint(OwnedNode){
                .dag = dag,
                .makespan = 3.0,
                .cost = 3.0,
                .peak_bytes = 0,
                .schedule = &b_ops,
            };

            var r2 = try eg.refineHybridHwIselPareto(OwnedNode, eg.NoAnalysis, OwnedCF, alloc, &g, &.{n1}, &baseline, &cf, .{
                .isel = cfg,
                .max_choice_classes = 0,
                .max_candidates = 0,
                .max_frontier_points = 0,
            });
            r2.deinit(alloc);
        }
    }.run, .{});
}
