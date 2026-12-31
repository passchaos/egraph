//! G34 paired ReleaseFast benchmark driver:
//! compares G33 `.per_dag_min_makespan` vs G34 `.full_multi_objective` (2D & 3D Pareto)
//! AND dominance-pruned vs unpruned single-DAG Pareto B&B on synthetic Blackwell-style
//! SMEM (`<= 228 KiB`) and register-constrained multi-stream compiler DAGs & e-graphs.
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
    out_r: []const u32,
    scr_r: []const u32,
    smask: []const u8,
    pub fn nodeCost(self: *const @This(), node: *const DynNode) f64 {
        return self.costs[node.op];
    }
    pub fn outputBytes(self: *const @This(), node: *const DynNode) u64 {
        return self.out_b[node.op];
    }
    pub fn scratchBytes(self: *const @This(), node: *const DynNode) u64 {
        return self.scr_b[node.op];
    }
    pub fn outputRegs(self: *const @This(), node: *const DynNode) u32 {
        return self.out_r[node.op];
    }
    pub fn scratchRegs(self: *const @This(), node: *const DynNode) u32 {
        return self.scr_r[node.op];
    }
    pub fn streamMask(self: *const @This(), node: *const DynNode) u8 {
        return self.smask[node.op];
    }
};

fn buildSerialBaseline(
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

/// 10-node Blackwell SMEM single DAG: 3 parallel TMA->TensorCore tile pipelines + epilogue join.
/// Overlapping tiles minimizes makespan but exceeds 228 KiB workspace; staggering tiles reduces
/// the minimum footprint to 208 KiB, with a substantial makespan trade-off.
fn buildBlackwellSmemDag(allocator: Allocator) !eg.DagExpr(DynNode) {
    var dag = eg.DagExpr(DynNode){};
    errdefer dag.deinit(allocator);
    // Tile 0 (S0): ld(0) -> mma(1)
    try dag.nodes.append(allocator, mkDyn(0, 1, &.{}));
    try dag.nodes.append(allocator, mkDyn(1, 2, &.{Id.fromIndex(0)}));
    // Tile 1 (S1): ld(2) -> mma(3)
    try dag.nodes.append(allocator, mkDyn(2, 3, &.{}));
    try dag.nodes.append(allocator, mkDyn(3, 4, &.{Id.fromIndex(2)}));
    // Tile 2 (flex): ld(4) -> mma(5)
    try dag.nodes.append(allocator, mkDyn(4, 5, &.{}));
    try dag.nodes.append(allocator, mkDyn(5, 6, &.{Id.fromIndex(4)}));
    // Aux scale (flex): scale(6)
    try dag.nodes.append(allocator, mkDyn(6, 7, &.{}));
    // Pair joins & root epilogue
    try dag.nodes.append(allocator, mkDyn(7, 8, &.{ Id.fromIndex(1), Id.fromIndex(3) }));
    try dag.nodes.append(allocator, mkDyn(7, 9, &.{ Id.fromIndex(5), Id.fromIndex(6) }));
    try dag.nodes.append(allocator, mkDyn(8, 10, &.{ Id.fromIndex(7), Id.fromIndex(8) }));
    try dag.roots.append(allocator, Id.fromIndex(9));
    return dag;
}

/// 12-node fork-join dominance-pruning stress DAG (4 branches x 2 ops + binary reduction tree).
fn buildPruningStress12Dag(allocator: Allocator) !eg.DagExpr(DynNode) {
    var dag = eg.DagExpr(DynNode){};
    errdefer dag.deinit(allocator);
    // 4 branches: (0->1), (2->3), (4->5), (6->7)
    try dag.nodes.append(allocator, mkDyn(0, 1, &.{}));
    try dag.nodes.append(allocator, mkDyn(1, 2, &.{Id.fromIndex(0)}));
    try dag.nodes.append(allocator, mkDyn(2, 3, &.{}));
    try dag.nodes.append(allocator, mkDyn(3, 4, &.{Id.fromIndex(2)}));
    try dag.nodes.append(allocator, mkDyn(4, 5, &.{}));
    try dag.nodes.append(allocator, mkDyn(5, 6, &.{Id.fromIndex(4)}));
    try dag.nodes.append(allocator, mkDyn(6, 7, &.{}));
    try dag.nodes.append(allocator, mkDyn(1, 8, &.{Id.fromIndex(6)}));
    // Reduction tree: 8=(1,3), 9=(5,7), 10=(8,9), 11=(10)
    try dag.nodes.append(allocator, mkDyn(7, 9, &.{ Id.fromIndex(1), Id.fromIndex(3) }));
    try dag.nodes.append(allocator, mkDyn(7, 10, &.{ Id.fromIndex(5), Id.fromIndex(7) }));
    try dag.nodes.append(allocator, mkDyn(7, 11, &.{ Id.fromIndex(8), Id.fromIndex(9) }));
    try dag.nodes.append(allocator, mkDyn(8, 12, &.{Id.fromIndex(10)}));
    try dag.roots.append(allocator, Id.fromIndex(11));
    return dag;
}

/// Near-critical independent kernels: +2% makespan buys -33.3% workspace/register peaks.
fn buildNearCriticalDag(allocator: Allocator) !eg.DagExpr(DynNode) {
    var dag = eg.DagExpr(DynNode){};
    errdefer dag.deinit(allocator);
    try dag.nodes.append(allocator, mkDyn(0, 1, &.{}));
    try dag.nodes.append(allocator, mkDyn(1, 2, &.{}));
    try dag.roots.append(allocator, Id.fromIndex(0));
    try dag.roots.append(allocator, Id.fromIndex(1));
    return dag;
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

    // Blackwell SMEM/Reg table (bytes in real bytes; 228 KiB = 233472 B)
    const bw_costs = [_]f64{ 2.0, 4.0, 2.0, 4.0, 2.5, 3.5, 2.0, 1.0, 0.0 };
    const bw_out_b = [_]u64{ 65536, 16384, 65536, 16384, 49152, 16384, 32768, 16384, 16384 };
    const bw_scr_b = [_]u64{ 0, 114688, 0, 114688, 0, 98304, 49152, 16384, 0 };
    const bw_out_r = [_]u32{ 16, 24, 16, 16, 12, 20, 8, 8, 8 };
    const bw_scr_r = [_]u32{ 0, 48, 0, 64, 0, 40, 24, 8, 0 };
    const bw_mask = [_]u8{ 0b01, 0b01, 0b10, 0b10, 0b11, 0b11, 0b11, 0b11, 0b11 };
    const bw_cf = DynHwCost{
        .costs = &bw_costs,
        .out_b = &bw_out_b,
        .scr_b = &bw_scr_b,
        .out_r = &bw_out_r,
        .scr_r = &bw_scr_r,
        .smask = &bw_mask,
    };

    if (std.mem.eql(u8, case_name, "blackwell-smem-single") or
        std.mem.eql(u8, case_name, "blackwell-3d-smem-regs") or
        std.mem.eql(u8, case_name, "pruning-stress-12n") or
        std.mem.eql(u8, case_name, "near-critical-smem-regs"))
    {
        const near_critical = std.mem.eql(u8, case_name, "near-critical-smem-regs");
        const nc_cf = DynHwCost{
            .costs = &.{ 2.0, 100.0 },
            .out_b = &.{ 0, 0 },
            .scr_b = &.{ 160 * 1024, 80 * 1024 },
            .out_r = &.{ 0, 0 },
            .scr_r = &.{ 64, 32 },
            .smask = &.{ 0b01, 0b10 },
        };
        const cf = if (near_critical) &nc_cf else &bw_cf;
        var dag = if (near_critical)
            try buildNearCriticalDag(gpa)
        else if (std.mem.eql(u8, case_name, "pruning-stress-12n"))
            try buildPruningStress12Dag(gpa)
        else
            try buildBlackwellSmemDag(gpa);
        defer dag.deinit(gpa);

        const obj: eg.ParetoObjectives = if (near_critical or std.mem.eql(u8, case_name, "blackwell-3d-smem-regs"))
            .makespan_scratch_regs
        else
            .makespan_scratch;

        if (std.mem.eql(u8, mode, "g33")) {
            const t0 = nowNs();
            var sol = try eg.solveFixedDagSchedule(DynNode, DynHwCost, gpa, &dag, cf, .{
                .num_streams = 2,
                .max_states = 0,
            }, std.math.inf(f64));
            const t1 = nowNs();
            defer sol.deinit(gpa);
            const fits_228k: usize = if (sol.found and sol.metrics.peak_bytes <= 233472) 1 else 0;
            try out.interface.print(
                "mode=g33_min_mk case={s} nodes={d} time_us={d:.1} frontier=1 fits_228k={d} min_mk={d:.1} max_mk={d:.1} min_peak={d} max_peak={d} min_regs={d} states={d} pruned_dom=0 exact={}\n",
                .{
                    case_name,
                    dag.nodes.items.len,
                    @as(f64, @floatFromInt(t1 - t0)) / 1e3,
                    fits_228k,
                    sol.metrics.makespan,
                    sol.metrics.makespan,
                    sol.metrics.peak_bytes,
                    sol.metrics.peak_bytes,
                    sol.metrics.peak_regs,
                    sol.search_states,
                    sol.is_exact,
                },
            );
        } else if (std.mem.eql(u8, mode, "g34") or std.mem.eql(u8, mode, "g34_unpruned")) {
            const prune = std.mem.eql(u8, mode, "g34");
            const t0 = nowNs();
            var res = try eg.solveFixedDagParetoSchedule(DynNode, DynHwCost, gpa, &dag, cf, .{
                .num_streams = 2,
                .objectives = obj,
                .max_states = 0,
                .max_frontier_points = 0,
                .enable_dominance_pruning = prune,
            });
            const t1 = nowNs();
            defer res.deinit(gpa);

            var min_peak: u64 = std.math.maxInt(u64);
            var max_peak: u64 = 0;
            var min_regs: u32 = std.math.maxInt(u32);
            var fits_228k: usize = 0;
            for (res.points) |*pt| {
                min_peak = @min(min_peak, pt.metrics.peak_bytes);
                max_peak = @max(max_peak, pt.metrics.peak_bytes);
                min_regs = @min(min_regs, pt.metrics.peak_regs);
                if (pt.metrics.peak_bytes <= 233472) fits_228k += 1;
            }
            try out.interface.print(
                "mode={s} case={s} nodes={d} time_us={d:.1} frontier={d} fits_228k={d} min_mk={d:.1} max_mk={d:.1} min_peak={d} max_peak={d} min_regs={d} states={d} pruned_dom={d} exact={}\n",
                .{
                    if (prune) "g34_pareto" else "g34_unpruned",
                    case_name,
                    dag.nodes.items.len,
                    @as(f64, @floatFromInt(t1 - t0)) / 1e3,
                    res.points.len,
                    fits_228k,
                    res.points[0].metrics.makespan,
                    res.points[res.points.len - 1].metrics.makespan,
                    min_peak,
                    max_peak,
                    min_regs,
                    res.search_states,
                    res.pruned_dominated,
                    res.is_exact,
                },
            );
        } else return error.UnknownMode;
    } else if (std.mem.eql(u8, case_name, "coselect-smem-egraph") or std.mem.eql(u8, case_name, "coselect-3d-pipeline")) {
        // Multi-choice e-graph:
        //   0: input (d=0, out=0, scr=0, r=0, sr=0)
        //   1: ultra-low-SMEM slow serial fallback (d=18, out=16K, scr=48K, r=16, sr=16, S0) -> peak=64K, mk=18
        //   2: branch A ld S0 (d=2, out=64K, scr=0, r=16, sr=0)
        //   3: branch A mma S0 (d=4, out=16K, scr=112K, r=24, sr=48)
        //   4: branch B ld S1 (d=2, out=64K, scr=0, r=16, sr=0)
        //   5: branch B mma S1 (d=4, out=16K, scr=112K, r=16, sr=64)
        //   6: branch C aux flex (d=2, out=32K, scr=48K, r=8, sr=24)
        //   7: 0-dur combine (d=0, out=16K, scr=0, r=8, sr=0)
        //   8: high-SMEM fast monolithic kernel (d=7, out=16K, scr=256K, r=32, sr=64, S0) -> peak=272K, mk=7
        const c_costs = [_]f64{ 0.0, 18.0, 2.0, 4.0, 2.0, 4.0, 2.0, 0.0, 7.0 };
        const c_out_b = [_]u64{ 0, 16384, 65536, 16384, 65536, 16384, 32768, 16384, 16384 };
        const c_scr_b = [_]u64{ 0, 49152, 0, 114688, 0, 114688, 49152, 0, 262144 };
        const c_out_r = [_]u32{ 0, 16, 16, 24, 16, 16, 8, 8, 32 };
        const c_scr_r = [_]u32{ 0, 16, 0, 48, 0, 64, 24, 0, 64 };
        const c_mask = [_]u8{ 0b11, 0b01, 0b01, 0b01, 0b10, 0b10, 0b11, 0b11, 0b01 };
        const c_cf = DynHwCost{
            .costs = &c_costs,
            .out_b = &c_out_b,
            .scr_b = &c_scr_b,
            .out_r = &c_out_r,
            .scr_r = &c_scr_r,
            .smask = &c_mask,
        };

        const stages: usize = if (std.mem.eql(u8, case_name, "coselect-3d-pipeline")) 2 else 1;
        const obj: eg.ParetoObjectives = if (std.mem.eql(u8, case_name, "coselect-3d-pipeline"))
            .makespan_scratch_regs
        else
            .makespan_scratch;
        const state_cap: usize = if (stages == 1) 0 else 2048;

        var g = eg.EGraph(DynNode, eg.NoAnalysis).init(gpa);
        defer g.deinit();
        var base_nodes: std.ArrayList(DynNode) = .empty;
        defer base_nodes.deinit(gpa);

        var salt: i64 = 1;
        var cur = try g.add(mkDyn(0, salt, &.{}));
        try base_nodes.append(gpa, mkDyn(0, salt, &.{}));

        for (0..stages) |si| {
            salt += 1;
            const s_slow = salt;
            const slow = try g.add(mkDyn(1, s_slow, &.{cur}));
            try base_nodes.append(gpa, mkDyn(1, s_slow, &.{Id.fromIndex(@intCast(si))}));

            salt += 1;
            const mono = try g.add(mkDyn(8, salt, &.{cur}));
            _ = try g.union_(slow, mono);

            salt += 1;
            const la = try g.add(mkDyn(2, salt, &.{cur}));
            salt += 1;
            const ma = try g.add(mkDyn(3, salt, &.{la}));
            salt += 1;
            const lb = try g.add(mkDyn(4, salt, &.{cur}));
            salt += 1;
            const mb = try g.add(mkDyn(5, salt, &.{lb}));
            salt += 1;
            const j_ab = try g.add(mkDyn(7, salt, &.{ ma, mb }));
            if (stages == 1) {
                salt += 1;
                const aux = try g.add(mkDyn(6, salt, &.{cur}));
                salt += 1;
                const j_all = try g.add(mkDyn(7, salt, &.{ j_ab, aux }));
                _ = try g.union_(slow, j_all);
            } else {
                _ = try g.union_(slow, j_ab);
            }
            cur = slow;
        }
        _ = try g.rebuild();

        var baseline = try buildSerialBaseline(gpa, base_nodes.items, &.{@intCast(stages)}, &c_cf);
        defer baseline.deinit(gpa);

        const pmode: eg.HybridHwParetoMode = if (std.mem.eql(u8, mode, "g33")) .per_dag_min_makespan else .full_multi_objective;
        const t0 = nowNs();
        var co = try eg.refineHybridHwCoSelect(DynNode, eg.NoAnalysis, DynHwCost, gpa, &g, &.{cur}, &baseline, &c_cf, .{
            .num_streams = 2,
            .max_choice_classes = 0,
            .max_candidates = 0,
            .max_states_per_candidate = state_cap,
            .max_frontier_points = 0,
            .per_dag_max_frontier_points = 0,
            .pareto_mode = pmode,
            .pareto_objectives = obj,
        });
        const t1 = nowNs();
        defer co.deinit(gpa);

        var min_peak: u64 = std.math.maxInt(u64);
        var max_peak: u64 = 0;
        var min_regs: u32 = std.math.maxInt(u32);
        var fits_228k: usize = 0;
        var best_mk_under_228k: f64 = std.math.inf(f64);
        for (co.points) |*pt| {
            min_peak = @min(min_peak, pt.metrics.peak_bytes);
            max_peak = @max(max_peak, pt.metrics.peak_bytes);
            min_regs = @min(min_regs, pt.metrics.peak_regs);
            if (pt.metrics.peak_bytes <= 233472) {
                fits_228k += 1;
                best_mk_under_228k = @min(best_mk_under_228k, pt.metrics.makespan);
            }
        }
        try out.interface.print(
            "mode={s} case={s} nodes={d} time_us={d:.1} cands={d} frontier={d} fits_228k={d} best_mk_228k={d:.1} min_mk={d:.1} max_mk={d:.1} min_peak={d} max_peak={d} min_regs={d} states={d} pruned_dom={d} exact={}\n",
            .{
                if (pmode == .per_dag_min_makespan) "g33_coselect" else "g34_true_pareto",
                case_name,
                co.points[0].point.dag.nodes.items.len,
                @as(f64, @floatFromInt(t1 - t0)) / 1e3,
                co.candidates_evaluated,
                co.points.len,
                fits_228k,
                best_mk_under_228k,
                co.points[0].metrics.makespan,
                co.points[co.points.len - 1].metrics.makespan,
                min_peak,
                max_peak,
                min_regs,
                co.total_search_states,
                co.pruned_dominated,
                co.is_exact,
            },
        );
    } else if (std.mem.eql(u8, case_name, "serial-tie-64")) {
        const s_costs = [_]f64{ 2.0, 3.0 };
        const s_out_b = [_]u64{ 2048, 2048 };
        const s_scr_b = [_]u64{ 0, 1024 };
        const s_out_r = [_]u32{ 4, 4 };
        const s_scr_r = [_]u32{ 0, 2 };
        const s_mask = [_]u8{ 0b01, 0b10 };
        const s_cf = DynHwCost{
            .costs = &s_costs,
            .out_b = &s_out_b,
            .scr_b = &s_scr_b,
            .out_r = &s_out_r,
            .scr_r = &s_scr_r,
            .smask = &s_mask,
        };
        var g = eg.EGraph(DynNode, eg.NoAnalysis).init(gpa);
        defer g.deinit();
        var base_nodes: std.ArrayList(DynNode) = .empty;
        defer base_nodes.deinit(gpa);
        var cur = try g.add(mkDyn(0, 1, &.{}));
        try base_nodes.append(gpa, mkDyn(0, 1, &.{}));
        for (0..64) |i| {
            const s: i64 = @intCast(i + 2);
            cur = try g.add(mkDyn(1, s, &.{cur}));
            try base_nodes.append(gpa, mkDyn(1, s, &.{Id.fromIndex(@intCast(i))}));
        }
        _ = try g.rebuild();
        var baseline = try buildSerialBaseline(gpa, base_nodes.items, &.{64}, &s_cf);
        defer baseline.deinit(gpa);

        const pmode: eg.HybridHwParetoMode = if (std.mem.eql(u8, mode, "g33")) .per_dag_min_makespan else .full_multi_objective;
        const t0 = nowNs();
        var co = try eg.refineHybridHwCoSelect(DynNode, eg.NoAnalysis, DynHwCost, gpa, &g, &.{cur}, &baseline, &s_cf, .{
            .num_streams = 2,
            .max_states_per_candidate = 512,
            .pareto_mode = pmode,
        });
        const t1 = nowNs();
        defer co.deinit(gpa);
        try out.interface.print(
            "mode={s} case={s} nodes=65 time_us={d:.1} cands={d} frontier={d} fits_228k=1 best_mk_228k={d:.1} min_mk={d:.1} max_mk={d:.1} min_peak={d} max_peak={d} min_regs={d} states={d} pruned_dom={d} exact={}\n",
            .{
                if (pmode == .per_dag_min_makespan) "g33_coselect" else "g34_true_pareto",
                case_name,
                @as(f64, @floatFromInt(t1 - t0)) / 1e3,
                co.candidates_evaluated,
                co.points.len,
                co.best_metrics.makespan,
                co.best_metrics.makespan,
                co.best_metrics.makespan,
                co.best_metrics.peak_bytes,
                co.best_metrics.peak_bytes,
                co.best_metrics.peak_regs,
                co.total_search_states,
                co.pruned_dominated,
                co.is_exact,
            },
        );
    } else return error.UnknownCase;

    try out.interface.flush();
}
