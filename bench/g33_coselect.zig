//! G33 paired ReleaseFast benchmark driver:
//! compares G32 single-DAG refinement (`refineHybridHwSchedule`) vs G33 bounded multi-choice
//! E-Graph + async hardware-schedule co-selection (`refineHybridHwCoSelect`) on identical
//! multi-choice, cyclic, tight-budget, and zero-choice synthetic compiler-style workloads.
const std = @import("std");
const eg = @import("egraph");
const Allocator = std.mem.Allocator;
const Id = eg.Id;
const DynNode = eg.dsl.DynNode;

fn nowNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn mkDyn(op: u16, payload: i64, ch: []const Id) DynNode {
    var nd = DynNode{ .op = op, .payload = payload, .arity = @intCast(ch.len) };
    for (ch, 0..) |c, i| nd.children_buf[i] = c;
    return nd;
}

const DynHwCost = struct {
    pub const Cost = f64;
    costs: []const f64,
    out_b: []const u64,
    scr_b: []const u64,
    smask: []const u8,
    pub fn nodeCost(self: *const @This(), node: *const DynNode) f64 {
        return if (node.op < self.costs.len) self.costs[node.op] else 1.0;
    }
    pub fn outputBytes(self: *const @This(), node: *const DynNode) u64 {
        return if (node.op < self.out_b.len) self.out_b[node.op] else 1024;
    }
    pub fn scratchBytes(self: *const @This(), node: *const DynNode) u64 {
        return if (node.op < self.scr_b.len) self.scr_b[node.op] else 0;
    }
    pub fn streamMask(self: *const @This(), node: *const DynNode) u8 {
        return if (node.op < self.smask.len) self.smask[node.op] else 0b11;
    }
};

const BenchCase = struct {
    g: eg.EGraph(DynNode, eg.NoAnalysis),
    roots: std.ArrayList(Id) = .empty,
    baseline: eg.HybridHwParetoPoint(DynNode),
    memory_budget: u64,
    max_choice_classes: usize,
    max_candidates: usize,
    max_states: usize,
    max_frontier_points: usize,

    fn deinit(self: *@This(), allocator: Allocator) void {
        self.baseline.deinit(allocator);
        self.roots.deinit(allocator);
        self.g.deinit();
    }
};

fn buildSerialBaselineFromChain(
    allocator: Allocator,
    nodes: []const DynNode,
    roots: []const u32,
    cf: *const DynHwCost,
) !eg.HybridHwParetoPoint(DynNode) {
    var dag = eg.DagExpr(DynNode){};
    var dag_owned = true;
    errdefer if (dag_owned) dag.deinit(allocator);
    try dag.nodes.appendSlice(allocator, nodes);
    for (roots) |r| try dag.roots.append(allocator, Id.fromIndex(r));

    const n = nodes.len;
    const sched = try allocator.alloc(eg.HybridHwOp, n);
    var sched_owned = true;
    errdefer if (sched_owned) allocator.free(sched);
    const s = try allocator.alloc(f64, n);
    defer allocator.free(s);
    const f = try allocator.alloc(f64, n);
    defer allocator.free(f);
    const l = try allocator.alloc(u8, n);
    defer allocator.free(l);

    var t: f64 = 0.0;
    for (nodes, 0..) |nd, u| {
        const lane: u8 = @intCast(@ctz(cf.streamMask(&nd)));
        const d = cf.nodeCost(&nd);
        s[u] = t;
        f[u] = t + d;
        l[u] = lane;
        sched[u] = .{ .node_idx = @intCast(u), .stream = lane, .start_time = t, .end_time = t + d };
        t = f[u];
    }
    const ver = try eg.verifyDagScheduleStrict(DynNode, DynHwCost, allocator, cf, &dag, s, f, l, 2);
    dag_owned = false;
    sched_owned = false;
    return .{
        .dag = dag,
        .schedule = sched,
        .cost = ver.metrics.cost,
        .peak_bytes = ver.metrics.peak_bytes,
        .makespan = ver.metrics.makespan,
    };
}

/// Op table for fused-vs-split and pipeline-4stage-split:
/// 0: resident input leaf (d=0, out=0, scr=0, mask=0b11)
/// 1: fused single-stream kernel (d=9, out=0, scr=3072, mask=0b01)
/// 2: split part A on S0 (d=4, out=2048, scr=1024, mask=0b01)
/// 3: split part B on S1 (d=4, out=2048, scr=1024, mask=0b10)
/// 4: zero-dur join (d=0, out=0, scr=0, mask=0b11)
fn buildFusedVsSplitStages(
    allocator: Allocator,
    stages: usize,
    cf: *const DynHwCost,
    memory_budget: u64,
    max_choice_classes: usize,
    max_candidates: usize,
    max_states: usize,
    max_frontier_points: usize,
) !BenchCase {
    var g = eg.EGraph(DynNode, eg.NoAnalysis).init(allocator);
    errdefer g.deinit();

    var base_nodes: std.ArrayList(DynNode) = .empty;
    defer base_nodes.deinit(allocator);

    var salt: i64 = 1;
    var cur = try g.add(mkDyn(0, salt, &.{}));
    try base_nodes.append(allocator, mkDyn(0, salt, &.{}));

    for (0..stages) |si| {
        salt += 1;
        const fused_salt = salt;
        const fused = try g.add(mkDyn(1, fused_salt, &.{cur}));
        try base_nodes.append(allocator, mkDyn(1, fused_salt, &.{Id.fromIndex(@intCast(si))}));

        salt += 1;
        const pa = try g.add(mkDyn(2, salt, &.{cur}));
        salt += 1;
        const pb = try g.add(mkDyn(3, salt, &.{cur}));
        salt += 1;
        const join = try g.add(mkDyn(4, salt, &.{ pa, pb }));
        _ = try g.union_(fused, join);
        cur = fused;
    }
    _ = try g.rebuild();

    var roots: std.ArrayList(Id) = .empty;
    errdefer roots.deinit(allocator);
    try roots.append(allocator, cur);

    const baseline = try buildSerialBaselineFromChain(allocator, base_nodes.items, &.{@intCast(stages)}, cf);
    return .{
        .g = g,
        .roots = roots,
        .baseline = baseline,
        .memory_budget = memory_budget,
        .max_choice_classes = max_choice_classes,
        .max_candidates = max_candidates,
        .max_states = max_states,
        .max_frontier_points = max_frontier_points,
    };
}

/// Op table for scratch-swap-4stage:
/// 0: resident input leaf (d=0, out=0, scr=0, mask=0b11)
/// 1: high-scratch monolithic kernel on S0 (d=5, out=0, scr=16384, mask=0b01)
/// 2: tiled half A on S0 (d=4.5, out=2048, scr=2048, mask=0b01)
/// 3: tiled half B on S1 (d=4.5, out=2048, scr=2048, mask=0b10)
/// 4: zero-dur tiled concat (d=0, out=0, scr=0, mask=0b11)
fn buildScratchSwap4Stage(allocator: Allocator, cf: *const DynHwCost) !BenchCase {
    return buildFusedVsSplitStages(allocator, 4, cf, 32768, 4, 24, 512, 8);
}

/// Medium cyclic 3-root multi-highway e-graph with 6 fused-vs-split decision pockets + cyclic back-edges.
/// Op table:
/// 0: input (d=0, out=1024, scr=0, mask=0b11)
/// 1: slow S0 fused op (d=8, out=1024, scr=2048, mask=0b01)
/// 2: split A S0 (d=3.5, out=1024, scr=1024, mask=0b01)
/// 3: split B S1 (d=3.5, out=1024, scr=1024, mask=0b10)
/// 4: zero-dur join (d=0, out=1024, scr=0, mask=0b11)
/// 5: side highway op S1 (d=3, out=1024, scr=1024, mask=0b10)
/// 6: output combine S0/S1 (d=2, out=1024, scr=0, mask=0b11)
/// 7: cyclic rewrite back-edge (d=5, out=1024, scr=1024, mask=0b11)
fn buildMed3HighwayCo(allocator: Allocator, cf: *const DynHwCost) !BenchCase {
    var g = eg.EGraph(DynNode, eg.NoAnalysis).init(allocator);
    errdefer g.deinit();

    var base_nodes: std.ArrayList(DynNode) = .empty;
    defer base_nodes.deinit(allocator);

    var salt: i64 = 10;
    const in0 = try g.add(mkDyn(0, 1, &.{}));
    const in1 = try g.add(mkDyn(0, 2, &.{}));
    const in2 = try g.add(mkDyn(0, 3, &.{}));
    try base_nodes.append(allocator, mkDyn(0, 1, &.{}));
    try base_nodes.append(allocator, mkDyn(0, 2, &.{}));
    try base_nodes.append(allocator, mkDyn(0, 3, &.{}));

    var a = in0;
    var b = in1;
    var c = in2;
    var ba: u32 = 0;
    var bb: u32 = 1;
    var bc: u32 = 2;

    var pocket_heads: [6]Id = undefined;
    for (0..6) |pi| {
        // Highway A: fused single-stream (d=8) vs 2-stream parallel split (d=3.5+3.5)
        salt += 1;
        const fs = salt;
        const a_fused = try g.add(mkDyn(1, fs, &.{a}));
        const next_ba: u32 = @intCast(base_nodes.items.len);
        try base_nodes.append(allocator, mkDyn(1, fs, &.{Id.fromIndex(ba)}));

        salt += 1;
        const pa = try g.add(mkDyn(2, salt, &.{a}));
        salt += 1;
        const pb = try g.add(mkDyn(3, salt, &.{a}));
        salt += 1;
        const a_split = try g.add(mkDyn(4, salt, &.{ pa, pb }));
        _ = try g.union_(a_fused, a_split);
        pocket_heads[pi] = a_fused;

        // Highway B (S1) and Highway C (S0/S1)
        salt += 1;
        const bs = salt;
        const nb = try g.add(mkDyn(5, bs, &.{b}));
        const next_bb: u32 = @intCast(base_nodes.items.len);
        try base_nodes.append(allocator, mkDyn(5, bs, &.{Id.fromIndex(bb)}));

        salt += 1;
        const cs = salt;
        const nc = try g.add(mkDyn(6, cs, &.{ c, nb }));
        const next_bc: u32 = @intCast(base_nodes.items.len);
        try base_nodes.append(allocator, mkDyn(6, cs, &.{ Id.fromIndex(bc), Id.fromIndex(next_bb) }));

        a = a_fused;
        b = nb;
        c = nc;
        ba = next_ba;
        bb = next_bb;
        bc = next_bc;
    }

    // Add cyclic union back-edges between pockets to exercise cycle filtering during co-selection.
    salt += 1;
    const cyc0 = try g.add(mkDyn(7, salt, &.{pocket_heads[2]}));
    _ = try g.union_(pocket_heads[0], cyc0);
    salt += 1;
    const cyc1 = try g.add(mkDyn(7, salt, &.{pocket_heads[5]}));
    _ = try g.union_(pocket_heads[3], cyc1);

    salt += 1;
    const r0_s = salt;
    const r0 = try g.add(mkDyn(6, r0_s, &.{ a, b }));
    const br0: u32 = @intCast(base_nodes.items.len);
    try base_nodes.append(allocator, mkDyn(6, r0_s, &.{ Id.fromIndex(ba), Id.fromIndex(bb) }));

    salt += 1;
    const r1_s = salt;
    const r1 = try g.add(mkDyn(6, r1_s, &.{ b, c }));
    const br1: u32 = @intCast(base_nodes.items.len);
    try base_nodes.append(allocator, mkDyn(6, r1_s, &.{ Id.fromIndex(bb), Id.fromIndex(bc) }));

    salt += 1;
    const r2_s = salt;
    const r2 = try g.add(mkDyn(6, r2_s, &.{ a, c }));
    const br2: u32 = @intCast(base_nodes.items.len);
    try base_nodes.append(allocator, mkDyn(6, r2_s, &.{ Id.fromIndex(ba), Id.fromIndex(bc) }));

    _ = try g.rebuild();

    var roots: std.ArrayList(Id) = .empty;
    errdefer roots.deinit(allocator);
    try roots.appendSlice(allocator, &.{ r0, r1, r2 });

    const baseline = try buildSerialBaselineFromChain(allocator, base_nodes.items, &.{ br0, br1, br2 }, cf);
    return .{
        .g = g,
        .roots = roots,
        .baseline = baseline,
        .memory_budget = 65536,
        .max_choice_classes = 6,
        .max_candidates = 24,
        .max_states = 256,
        .max_frontier_points = 8,
    };
}

/// Zero-choice 65-node serial chain (honest overhead / zero-gain baseline).
fn buildSerialNoChoice64(allocator: Allocator, cf: *const DynHwCost) !BenchCase {
    var g = eg.EGraph(DynNode, eg.NoAnalysis).init(allocator);
    errdefer g.deinit();
    var base_nodes: std.ArrayList(DynNode) = .empty;
    defer base_nodes.deinit(allocator);

    var cur = try g.add(mkDyn(0, 1, &.{}));
    try base_nodes.append(allocator, mkDyn(0, 1, &.{}));
    for (0..64) |i| {
        const s: i64 = @intCast(i + 2);
        cur = try g.add(mkDyn(1, s, &.{cur}));
        try base_nodes.append(allocator, mkDyn(1, s, &.{Id.fromIndex(@intCast(i))}));
    }
    _ = try g.rebuild();
    var roots: std.ArrayList(Id) = .empty;
    errdefer roots.deinit(allocator);
    try roots.append(allocator, cur);
    const baseline = try buildSerialBaselineFromChain(allocator, base_nodes.items, &.{64}, cf);
    return .{
        .g = g,
        .roots = roots,
        .baseline = baseline,
        .memory_budget = 65536,
        .max_choice_classes = 6,
        .max_candidates = 24,
        .max_states = 512,
        .max_frontier_points = 8,
    };
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, gpa);
    defer it.deinit();
    _ = it.next();
    const mode = it.next() orelse return error.MissingMode;
    const case_name = it.next() orelse return error.MissingCase;

    var buf: [2048]u8 = undefined;
    var out = std.Io.File.stdout().writer(init.io, &buf);

    const fused_costs = [_]f64{ 0.0, 9.0, 4.0, 4.0, 0.0 };
    const fused_out = [_]u64{ 0, 0, 2048, 2048, 0 };
    const fused_scr = [_]u64{ 0, 3072, 1024, 1024, 0 };
    const fused_mask = [_]u8{ 0b11, 0b01, 0b01, 0b10, 0b11 };

    const swap_costs = [_]f64{ 0.0, 5.0, 4.5, 4.5, 0.0 };
    const swap_out = [_]u64{ 0, 0, 2048, 2048, 0 };
    const swap_scr = [_]u64{ 0, 16384, 2048, 2048, 0 };
    const swap_mask = [_]u8{ 0b11, 0b01, 0b01, 0b10, 0b11 };

    const med_costs = [_]f64{ 0.0, 8.0, 3.5, 3.5, 0.0, 3.0, 2.0, 5.0 };
    const med_out = [_]u64{ 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024 };
    const med_scr = [_]u64{ 0, 2048, 1024, 1024, 0, 1024, 0, 1024 };
    const med_mask = [_]u8{ 0b11, 0b01, 0b01, 0b10, 0b11, 0b10, 0b11, 0b11 };

    const ser_costs = [_]f64{ 2.0, 3.0 };
    const ser_out = [_]u64{ 2048, 2048 };
    const ser_scr = [_]u64{ 0, 1024 };
    const ser_mask = [_]u8{ 0b01, 0b10 };

    const cf: DynHwCost = if (std.mem.eql(u8, case_name, "scratch-swap-4stage"))
        .{ .costs = &swap_costs, .out_b = &swap_out, .scr_b = &swap_scr, .smask = &swap_mask }
    else if (std.mem.eql(u8, case_name, "med-3highway-co"))
        .{ .costs = &med_costs, .out_b = &med_out, .scr_b = &med_scr, .smask = &med_mask }
    else if (std.mem.eql(u8, case_name, "serial-nochoice-64"))
        .{ .costs = &ser_costs, .out_b = &ser_out, .scr_b = &ser_scr, .smask = &ser_mask }
    else
        .{ .costs = &fused_costs, .out_b = &fused_out, .scr_b = &fused_scr, .smask = &fused_mask };

    var bc = if (std.mem.eql(u8, case_name, "fused-vs-split-exact"))
        try buildFusedVsSplitStages(gpa, 1, &cf, 16384, 0, 0, 0, 0)
    else if (std.mem.eql(u8, case_name, "pipeline-4stage-split"))
        try buildFusedVsSplitStages(gpa, 4, &cf, 16384, 4, 24, 512, 8)
    else if (std.mem.eql(u8, case_name, "scratch-swap-4stage"))
        try buildScratchSwap4Stage(gpa, &cf)
    else if (std.mem.eql(u8, case_name, "med-3highway-co"))
        try buildMed3HighwayCo(gpa, &cf)
    else if (std.mem.eql(u8, case_name, "tight-budget-tie"))
        try buildFusedVsSplitStages(gpa, 4, &cf, 4096, 4, 24, 512, 8)
    else if (std.mem.eql(u8, case_name, "serial-nochoice-64"))
        try buildSerialNoChoice64(gpa, &cf)
    else
        return error.UnknownCase;
    defer bc.deinit(gpa);

    if (std.mem.eql(u8, mode, "g32")) {
        const t0 = nowNs();
        var ref = try eg.refineHybridHwSchedule(DynNode, DynHwCost, gpa, &bc.baseline, &cf, .{
            .num_streams = 2,
            .memory_budget = bc.memory_budget,
            .cap_to_incumbent_peaks = false,
            .max_states = bc.max_states,
        });
        const t1 = nowNs();
        defer ref.deinit(gpa);
        try out.interface.print(
            "mode=g32_single case={s} nodes={d} time_us={d:.1} base_mk={d:.1} mk={d:.1} base_peak={d} peak_bytes={d} candidates=1 frontier=1 states={d} switched=false kept={} hit_limit={} exact={} complete={}\n",
            .{
                case_name,
                ref.point.dag.nodes.items.len,
                @as(f64, @floatFromInt(t1 - t0)) / 1e3,
                ref.baseline_metrics.makespan,
                ref.refined_metrics.makespan,
                ref.baseline_metrics.peak_bytes,
                ref.refined_metrics.peak_bytes,
                ref.search_states,
                ref.kept_incumbent,
                ref.hit_limit,
                ref.is_exact,
                ref.search_complete,
            },
        );
    } else if (std.mem.eql(u8, mode, "g33")) {
        const t0 = nowNs();
        var co = try eg.refineHybridHwCoSelect(DynNode, eg.NoAnalysis, DynHwCost, gpa, &bc.g, bc.roots.items, &bc.baseline, &cf, .{
            .num_streams = 2,
            .memory_budget = bc.memory_budget,
            .cap_to_incumbent_peaks = false,
            .max_choice_classes = bc.max_choice_classes,
            .max_candidates = bc.max_candidates,
            .max_states_per_candidate = bc.max_states,
            .max_frontier_points = bc.max_frontier_points,
        });
        const t1 = nowNs();
        defer co.deinit(gpa);
        try out.interface.print(
            "mode=g33_coselect case={s} nodes={d} time_us={d:.1} base_mk={d:.1} g32_mk={d:.1} mk={d:.1} base_peak={d} peak_bytes={d} choices={d}/{d} candidates={d} frontier={d} states={d} switched={} kept={} hit_limit={} exact={} complete={}\n",
            .{
                case_name,
                co.points[0].point.dag.nodes.items.len,
                @as(f64, @floatFromInt(t1 - t0)) / 1e3,
                co.baseline_metrics.makespan,
                co.g32_baseline_metrics.makespan,
                co.best_metrics.makespan,
                co.baseline_metrics.peak_bytes,
                co.best_metrics.peak_bytes,
                co.active_choice_classes,
                co.total_choice_classes,
                co.candidates_evaluated,
                co.points.len,
                co.total_search_states,
                co.switched_choice,
                co.kept_incumbent,
                co.hit_limit,
                co.is_exact,
                co.search_complete,
            },
        );
    } else {
        return error.UnknownMode;
    }
    try out.interface.flush();
}
