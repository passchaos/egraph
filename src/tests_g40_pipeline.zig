const std = @import("std");
const eg = @import("root.zig");
const t = std.testing;
const Id = eg.Id;
const A = std.mem.Allocator;
const Time = eg.PipelineTime;
const ep = eg.extract_pipeline;

const Node = struct {
    tag: u16,
    d: f64 = 1.0,
    lm: u8 = 0xff,
    ld: ?[8]f64 = null,
    b: u64 = 0,
    sb: u64 = 0,
    r: u32 = 0,
    sr: u32 = 0,
    stage_buffered: bool = true,
    kids: eg.SmallIds(4) = .{},

    pub fn children(self: *const @This()) []const Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.kids.sliceMut();
    }
    pub fn mapChildren(self: @This(), f: anytype) @This() {
        var out = self;
        for (out.kids.sliceMut()) |*c| c.* = f(c.*);
        return out;
    }
};

const CF = struct {
    pub fn nodeCost(_: @This(), n: *const Node) f64 {
        return n.d;
    }
    pub fn laneMask(_: @This(), n: *const Node) u8 {
        return n.lm;
    }
    pub fn laneDurations(_: @This(), n: *const Node) ?[8]f64 {
        return n.ld;
    }
    pub fn outputBytes(_: @This(), n: *const Node) u64 {
        return n.b;
    }
    pub fn scratchBytes(_: @This(), n: *const Node) u64 {
        return n.sb;
    }
    pub fn outputRegs(_: @This(), n: *const Node) u32 {
        return n.r;
    }
    pub fn scratchRegs(_: @This(), n: *const Node) u32 {
        return n.sr;
    }
    pub fn isStageBuffered(_: @This(), n: *const Node) bool {
        return n.stage_buffered;
    }
};

fn dagOf(a: A, nodes: []const Node, roots: []const u32) !eg.DagExpr(Node) {
    var d = eg.DagExpr(Node){};
    errdefer d.deinit(a);
    try d.nodes.appendSlice(a, nodes);
    for (roots) |r| try d.roots.append(a, Id.fromIndex(r));
    return d;
}

fn exactCfg() eg.PipelineScheduleConfig {
    return .{
        .num_lanes = 2,
        .min_stages = 1,
        .max_stages = 3,
        .num_iterations = 16,
        .max_plan_states = 0,
        .max_total_states = 0,
        .max_expansions = 0,
        .max_frontier_points = 0,
        .max_vertices = 12,
    };
}

/// Independent clean-room unpruned brute-force oracle for multi-stage modulo scheduling.
/// Enumerates EVERY `(S, II, lanes, stages, lane_orders)` with ZERO dominance/stage pruning,
/// independently solves difference constraints via naive Bellman-Ford in `i2688`, checks every
/// constraint directly, and computes the exact Pareto frontier for direct parity comparison!
fn bruteForcePipelineOracle(
    a: A,
    dag: *const eg.DagExpr(Node),
    cf: *const CF,
    config: eg.PipelineScheduleConfig,
) ![]eg.PipelineScheduleMetrics {
    const n = dag.nodes.items.len;
    const m = config.num_lanes;
    const SignedT = i2688;

    // Collect deduplicated edges (implicit d=0 + explicit loop_deps).
    const OEdge = struct { p: usize, c: usize, d: u32, extra: Time, req_mb: bool };
    var edges: [64]OEdge = undefined;
    var elen: usize = 0;
    for (dag.nodes.items, 0..) |nd, u| {
        const kids = nd.children();
        for (kids, 0..) |kid, ki| {
            if (std.mem.indexOfScalar(Id, kids[0..ki], kid) != null) continue;
            edges[elen] = .{ .p = kid.index(), .c = u, .d = 0, .extra = 0, .req_mb = false };
            elen += 1;
        }
    }
    for (config.loop_deps) |ld| {
        const ex = try ep.pipelineTimeUnits(ld.extra_latency);
        var found = false;
        for (edges[0..elen]) |*e| {
            if (e.p == ld.producer and e.c == ld.consumer and e.d == ld.distance) {
                e.extra = @max(e.extra, ex);
                e.req_mb = e.req_mb or ld.requires_mbarrier;
                found = true;
                break;
            }
        }
        if (!found) {
            edges[elen] = .{ .p = ld.producer, .c = ld.consumer, .d = ld.distance, .extra = ex, .req_mb = ld.requires_mbarrier };
            elen += 1;
        }
    }

    var models: [16]eg.PipelineNodeModel = undefined;
    try ep.readPipelineNodeModels(Node, CF, dag, cf, config, &models);

    // Build candidate II list independently.
    var cand_iis: std.ArrayList(Time) = .empty;
    defer cand_iis.deinit(a);
    const ii_bud: ?Time = if (config.ii_budget) |b| try ep.pipelineTimeUnits(b) else null;
    const min_ii_u: Time = if (config.min_ii) |b| try ep.pipelineTimeUnits(b) else 0;
    if (config.ii_candidates.len > 0) {
        for (config.ii_candidates) |c| {
            const u = try ep.pipelineTimeUnits(c);
            if (u == 0 or u < min_ii_u) continue;
            if (config.max_ii) |mx| if (u > try ep.pipelineTimeUnits(mx)) continue;
            if (ii_bud) |b| if (u > b) continue;
            try cand_iis.append(a, u);
        }
    } else {
        const step = try ep.pipelineTimeUnits(config.ii_step);
        var upper: Time = if (config.max_ii) |mx| try ep.pipelineTimeUnits(mx) else blk: {
            var serial: Time = 0;
            for (0..n) |u| {
                var w: Time = 0;
                for (0..m) |l| if ((models[u].hw.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l)))) != 0) {
                    w = @max(w, try ep.pipelineTimeUnits(models[u].hw.onLane(@intCast(l))));
                };
                serial += w;
            }
            for (edges[0..elen]) |e| {
                var mx: Time = 0;
                for (0..m) |lp| for (0..m) |lc| {
                    mx = @max(mx, try ep.pipelineTimeUnits(try config.transfers.transferLatency(@intCast(lp), @intCast(lc), models[e.p].hw.out_bytes)));
                };
                serial += mx + e.extra;
            }
            break :blk ((@max(serial, step) + step - 1) / step) * step;
        };
        if (ii_bud) |b| upper = @min(upper, b);
        const start_k = (@max(min_ii_u, step) + step - 1) / step;
        var cur = start_k * step;
        while (cur <= upper) : (cur += step) try cand_iis.append(a, cur);
    }

    var frontier: std.ArrayList(eg.PipelineScheduleMetrics) = .empty;
    errdefer frontier.deinit(a);

    const D = struct { from: usize, to: usize, w: SignedT };

    const State = struct {
        a: A,
        n: usize,
        m: u8,
        models: *const [16]eg.PipelineNodeModel,
        edges: []const OEdge,
        config: eg.PipelineScheduleConfig,
        frontier: *std.ArrayList(eg.PipelineScheduleMetrics),
        S: u8 = 1,
        ii: Time = 1,
        lanes: [16]u8 = @splat(0),
        stages: [16]u8 = @splat(0),
        lane_load: [8]Time = @splat(0),

        fn evalOrders(self: *@This(), l_idx: usize, l_tasks: *[8][16]usize, l_cnt: *const [8]usize, diffs: *[160]D, dlen: usize) eg.PipelineError!void {
            var l = l_idx;
            while (l < self.m and l_cnt[l] <= 1) : (l += 1) {}
            if (l >= self.m) {
                var dist: [16]SignedT = @splat(0);
                const ii_s: SignedT = @intCast(self.ii);
                for (0..self.n) |_| {
                    for (diffs[0..dlen]) |de| {
                        if (dist[de.from] + de.w > dist[de.to]) dist[de.to] = dist[de.from] + de.w;
                    }
                }
                for (diffs[0..dlen]) |de| if (dist[de.from] + de.w > dist[de.to]) return;
                for (0..self.n) |u| if (dist[u] < 0 or dist[u] >= ii_s) return;

                var durs: [16]Time = undefined;
                var starts: [16]Time = undefined;
                var ends: [16]Time = undefined;
                var sbuf: u64 = 0;
                var sregs: u64 = 0;
                var lscr: [8]u64 = @splat(0);
                var lsreg: [8]u32 = @splat(0);
                var iter_lat: Time = 0;
                var cost = ep.PipelineExactSum{};
                for (0..self.n) |u| {
                    const lu = self.lanes[u];
                    const d = try ep.pipelineTimeUnits(self.models[u].hw.onLane(lu));
                    if (d > self.ii) return;
                    durs[u] = d;
                    const off: Time = @intCast(dist[u]);
                    starts[u] = @as(Time, self.stages[u]) * self.ii + off;
                    ends[u] = starts[u] + d;
                    iter_lat = @max(iter_lat, ends[u]);
                    try cost.addUnits(d);
                    const R: u64 = if (self.models[u].stage_buffered) self.S else 1;
                    sbuf += R * self.models[u].hw.out_bytes;
                    sregs += R * @as(u64, self.models[u].hw.out_regs);
                    lscr[lu] = @max(lscr[lu], self.models[u].hw.scr_bytes);
                    lsreg[lu] = @max(lsreg[lu], self.models[u].hw.scr_regs);
                }
                var scr_sum: u64 = 0;
                var sreg_sum: u64 = 0;
                for (0..self.m) |ll| {
                    scr_sum += lscr[ll];
                    sreg_sum += lsreg[ll];
                }
                const mem = sbuf + scr_sum;
                const regs = sregs + sreg_sum;
                if (mem > self.config.memory_budget or regs > self.config.register_budget) return;

                // Verify modulo lane non-overlap independently.
                for (0..self.n) |u| for (u + 1..self.n) |v| {
                    if (self.lanes[u] == self.lanes[v]) {
                        const ou: Time = @intCast(dist[u]);
                        const ov: Time = @intCast(dist[v]);
                        if (durs[u] > 0 and durs[v] > 0) {
                            const ok_ab = (ou + durs[u] <= ov) and (ov + durs[v] <= ou + self.ii);
                            const ok_ba = (ov + durs[v] <= ou) and (ou + durs[u] <= ov + self.ii);
                            if (!(ok_ab or ok_ba)) return;
                        } else if (durs[u] == 0 and durs[v] > 0) {
                            if (ov + durs[v] <= self.ii) {
                                if (ou > ov and ou < ov + durs[v]) return;
                            } else if (ou > ov or ou < (ov + durs[v]) - self.ii) return;
                        } else if (durs[v] == 0 and durs[u] > 0) {
                            if (ou + durs[u] <= self.ii) {
                                if (ov > ou and ov < ou + durs[u]) return;
                            } else if (ov > ou or ov < (ou + durs[u]) - self.ii) return;
                        }
                    }
                };

                var mbar: u32 = 0;
                var sync: u32 = 0;
                for (self.edges) |e| {
                    const lp = self.lanes[e.p];
                    const lc = self.lanes[e.c];
                    const xfer = try ep.pipelineTimeUnits(try self.config.transfers.transferLatency(lp, lc, self.models[e.p].hw.out_bytes));
                    const delay = xfer + e.extra;
                    try cost.addUnits(delay);
                    if (self.config.transfers.active() and lp != lc) sync += 1;
                    const fa = ends[e.p] + delay;
                    const fw = starts[e.c] + @as(Time, e.d) * self.ii;
                    if (fw < fa) return;
                    const needs_mb = e.req_mb or (self.config.require_cross_lane_mbarrier and lp != lc);
                    const R: u8 = if (self.models[e.p].stage_buffered) self.S else 1;
                    if (self.models[e.p].hw.out_bytes > 0 or self.models[e.p].hw.out_regs > 0 or needs_mb) {
                        if (starts[e.p] + @as(Time, R) * self.ii < fw + durs[e.c]) return;
                    }
                    if (needs_mb) mbar += R;
                }
                if (self.config.transfers.max_sync_events) |cap| if (sync > cap) return;
                if (self.config.max_mbarriers) |cap| if (mbar > cap) return;

                const N = self.config.num_iterations;
                const pro_u = self.ii * @min(@as(u64, self.S - 1), N - 1);
                const std_u = self.ii * (if (N >= self.S) N - self.S else 0);
                const tot_u = pro_u + std_u + iter_lat;
                const tot_f = try ep.pipelineTimeFloat(tot_u);
                if (self.config.latency_budget) |lb| if (tot_u > try ep.pipelineTimeUnits(lb)) return;

                const met = eg.PipelineScheduleMetrics{
                    .ii = try ep.pipelineTimeFloat(self.ii),
                    .iter_latency = try ep.pipelineTimeFloat(iter_lat),
                    .prologue_latency = try ep.pipelineTimeFloat(pro_u),
                    .steady_state_latency = try ep.pipelineTimeFloat(std_u),
                    .epilogue_latency = try ep.pipelineTimeFloat(iter_lat),
                    .total_latency = tot_f,
                    .cost = try cost.finish(),
                    .stage_buffer_bytes = sbuf,
                    .lane_scratch_bytes = scr_sum,
                    .stage_memory_bytes = mem,
                    .peak_regs = @intCast(regs),
                    .mbarrier_slots = mbar,
                    .sync_events = sync,
                    .num_stages = self.S,
                    .num_iterations = N,
                };
                for (self.frontier.items) |q| if (ep.pipelineDominatesOrWinsTie(self.config.objectives, q, met)) return;
                var keep: usize = 0;
                for (self.frontier.items) |q| {
                    if (!ep.pipelineDominatesOrWinsTie(self.config.objectives, met, q)) {
                        self.frontier.items[keep] = q;
                        keep += 1;
                    }
                }
                self.frontier.items.len = keep;
                try self.frontier.append(self.a, met);
                return;
            }
            const k = l_cnt[l];
            try self.permLane(l, 0, k, l_tasks, l_cnt, diffs, dlen);
        }

        fn permLane(self: *@This(), l: usize, pos: usize, k: usize, l_tasks: *[8][16]usize, l_cnt: *const [8]usize, diffs: *[160]D, dlen: usize) eg.PipelineError!void {
            if (pos == k) {
                var len = dlen;
                const ii_s: SignedT = @intCast(self.ii);
                for (0..k - 1) |i| {
                    const u = l_tasks[l][i];
                    const v = l_tasks[l][i + 1];
                    const du: SignedT = @intCast(try ep.pipelineTimeUnits(self.models[u].hw.onLane(@intCast(l))));
                    diffs[len] = .{ .from = u, .to = v, .w = du };
                    len += 1;
                }
                const last = l_tasks[l][k - 1];
                const first = l_tasks[l][0];
                const dl: SignedT = @intCast(try ep.pipelineTimeUnits(self.models[last].hw.onLane(@intCast(l))));
                diffs[len] = .{ .from = last, .to = first, .w = dl - ii_s };
                len += 1;
                try self.evalOrders(l + 1, l_tasks, l_cnt, diffs, len);
                return;
            }
            for (pos..k) |i| {
                std.mem.swap(usize, &l_tasks[l][pos], &l_tasks[l][i]);
                try self.permLane(l, pos + 1, k, l_tasks, l_cnt, diffs, dlen);
                std.mem.swap(usize, &l_tasks[l][pos], &l_tasks[l][i]);
            }
        }

        fn enumAssign(self: *@This(), u: usize) !void {
            if (u == self.n) {
                const ii_s: SignedT = @intCast(self.ii);
                var diffs: [160]D = undefined;
                var dlen: usize = 0;
                for (self.edges) |e| {
                    const lp = self.lanes[e.p];
                    const lc = self.lanes[e.c];
                    const dp = try ep.pipelineTimeUnits(self.models[e.p].hw.onLane(lp));
                    const dc = try ep.pipelineTimeUnits(self.models[e.c].hw.onLane(lc));
                    const xfer = try ep.pipelineTimeUnits(try self.config.transfers.transferLatency(lp, lc, self.models[e.p].hw.out_bytes));
                    const sd: SignedT = @as(SignedT, self.stages[e.c]) + @as(SignedT, e.d) - @as(SignedT, self.stages[e.p]);
                    diffs[dlen] = .{ .from = e.p, .to = e.c, .w = @as(SignedT, @intCast(dp + xfer + e.extra)) - sd * ii_s };
                    dlen += 1;
                    const needs_mb = e.req_mb or (self.config.require_cross_lane_mbarrier and lp != lc);
                    if (self.models[e.p].hw.out_bytes > 0 or self.models[e.p].hw.out_regs > 0 or needs_mb) {
                        const R: SignedT = if (self.models[e.p].stage_buffered) self.S else 1;
                        const sld: SignedT = @as(SignedT, self.stages[e.p]) + R - @as(SignedT, self.stages[e.c]) - @as(SignedT, e.d);
                        diffs[dlen] = .{ .from = e.c, .to = e.p, .w = @as(SignedT, @intCast(dc)) - sld * ii_s };
                        dlen += 1;
                    }
                }
                // Check relaxed feasibility once before permuting lane orders.
                var rdist: [16]SignedT = @splat(0);
                for (0..self.n) |_| for (diffs[0..dlen]) |de| {
                    if (rdist[de.from] + de.w > rdist[de.to]) rdist[de.to] = rdist[de.from] + de.w;
                };
                for (diffs[0..dlen]) |de| if (rdist[de.from] + de.w > rdist[de.to]) return;
                for (0..self.n) |k| if (rdist[k] < 0 or rdist[k] >= ii_s) return;

                var lt: [8][16]usize = undefined;
                var lc: [8]usize = @splat(0);
                var has_pos: [8]bool = @splat(false);
                for (0..self.n) |k| if ((try ep.pipelineTimeUnits(self.models[k].hw.onLane(self.lanes[k]))) > 0) {
                    has_pos[self.lanes[k]] = true;
                };
                for (0..self.n) |k| if (has_pos[self.lanes[k]]) {
                    lt[self.lanes[k]][lc[self.lanes[k]]] = k;
                    lc[self.lanes[k]] += 1;
                };
                try self.evalOrders(0, &lt, &lc, &diffs, dlen);
                return;
            }
            for (0..self.m) |l| {
                if ((self.models[u].hw.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l)))) == 0) continue;
                const d = try ep.pipelineTimeUnits(self.models[u].hw.onLane(@intCast(l)));
                if (self.lane_load[l] + d > self.ii) continue;
                self.lanes[u] = @intCast(l);
                self.lane_load[l] += d;
                for (0..self.S) |st| {
                    self.stages[u] = @intCast(st);
                    try self.enumAssign(u + 1);
                }
                self.lane_load[l] -= d;
            }
        }
    };

    var st = State{
        .a = a,
        .n = n,
        .m = m,
        .models = &models,
        .edges = edges[0..elen],
        .config = config,
        .frontier = &frontier,
    };

    var S: u8 = config.min_stages;
    while (S <= config.max_stages) : (S += 1) {
        st.S = S;
        for (cand_iis.items) |ii| {
            st.ii = ii;
            try st.enumAssign(0);
        }
    }

    std.mem.sort(eg.PipelineScheduleMetrics, frontier.items, {}, struct {
        fn lt(_: void, x: eg.PipelineScheduleMetrics, y: eg.PipelineScheduleMetrics) bool {
            return ep.pipelineBetterMetrics(x, y);
        }
    }.lt);
    return frontier.toOwnedSlice(a);
}

test "G40 Blackwell TMA->WGMMA->Epilogue single/double/triple-buffering Pareto trade-off & slot-aliasing escape" {
    const a = t.allocator;
    const cf = CF{};

    // Warp-specialized 3-lane Blackwell SM110 FA4/GEMM loop body:
    //   n0 (TMA Load):   lane 0 only, dur = 8,  out = 16384 B (SMEM tile, stage-buffered)
    //   n1 (UMMA/WGMMA): lane 1 only, dur = 10, out = 8192 B  (TMEM/SMEM pipe, stage-buffered)
    //   n2 (Epilogue):   lane 2 only, dur = 6,  out = 0 B     (HBM store)
    var dag = try dagOf(a, &.{
        .{ .tag = 1, .d = 8.0, .lm = 0b001, .b = 16384, .r = 16 },
        .{ .tag = 2, .d = 10.0, .lm = 0b010, .b = 8192, .r = 32, .kids = .init(&.{Id.fromIndex(0)}) },
        .{ .tag = 3, .d = 6.0, .lm = 0b100, .b = 0, .r = 8, .kids = .init(&.{Id.fromIndex(1)}) },
    }, &.{2});
    defer dag.deinit(a);

    // Include async TMA->WGMMA & WGMMA->Epilogue inter-lane barrier delays (4 cycles each):
    // single-iter span = 8 + 4 + 10 + 4 + 6 = 32 -> exact 3-point S=1 / S=2 / S=3 Pareto frontier!
    // - S=3 (triple-buffered): II=10.0 (ResMII!), mem=73728 B, prologue=20, steady=130, epilogue=32, total=182!
    // - S=2 (double-buffered): II=14.0, mem=49152 B!
    // - S=1 (single-buffered): II=27.0, mem=24576 B!
    const pipe_deps = [_]eg.LoopDepEdge{
        .{ .producer = 0, .consumer = 1, .distance = 0, .extra_latency = 4.0 },
        .{ .producer = 1, .consumer = 2, .distance = 0, .extra_latency = 4.0 },
    };
    var cfg = exactCfg();
    cfg.num_lanes = 3;
    cfg.min_stages = 1;
    cfg.max_stages = 3;
    cfg.num_iterations = 16;
    cfg.loop_deps = &pipe_deps;
    cfg.objectives = .ii_memory;

    var res = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, cfg);
    defer res.deinit(a);

    try t.expect(res.is_exact and res.search_complete);
    try t.expectEqual(@as(usize, 3), res.points.len);
    const fast = res.points[0];
    try t.expectEqual(@as(f64, 10.0), fast.metrics.ii);
    try t.expectEqual(@as(u8, 3), fast.metrics.num_stages);
    try t.expectEqual(@as(u64, 73728), fast.metrics.stage_memory_bytes);
    try t.expectEqual(@as(f64, 20.0), fast.metrics.prologue_latency);
    try t.expectEqual(@as(f64, 130.0), fast.metrics.steady_state_latency);
    try t.expectEqual(@as(f64, 32.0), fast.metrics.epilogue_latency);
    try t.expectEqual(@as(f64, 182.0), fast.metrics.total_latency);
    try t.expectEqual(@as(u32, 6), fast.metrics.mbarrier_slots);
    try t.expectEqual(@as(usize, 2), fast.mbarriers.len);

    const mid = res.points[1];
    try t.expectEqual(@as(u8, 2), mid.metrics.num_stages);
    try t.expectEqual(@as(f64, 14.0), mid.metrics.ii);
    try t.expectEqual(@as(u64, 49152), mid.metrics.stage_memory_bytes);

    const small = res.points[2];
    try t.expectEqual(@as(u8, 1), small.metrics.num_stages);
    try t.expectEqual(@as(u64, 24576), small.metrics.stage_memory_bytes);
    try t.expectEqual(@as(f64, 27.0), small.metrics.ii);

    // Slot-aliasing escape test: force `S = 2` vs `S = 3` on a producer-consumer pair with `extra_latency = 4`
    // (`dur_p = 8`, `extra = 4`, `dur_c = 10` -> `end_c = 22 > 20 = 2 * II` at `II = 10`!):
    // `S = 2` CANNOT achieve `II = 10` due to `(iter % 2)` slot aliasing, while `S = 3` CAN!
    var pair_dag = try dagOf(a, &.{
        .{ .tag = 10, .d = 8.0, .lm = 0b01, .b = 4096 },
        .{ .tag = 11, .d = 10.0, .lm = 0b10, .b = 0, .kids = .init(&.{Id.fromIndex(0)}) },
    }, &.{1});
    defer pair_dag.deinit(a);

    const deps = [_]eg.LoopDepEdge{.{ .producer = 0, .consumer = 1, .distance = 0, .extra_latency = 4.0 }};
    var cfg_s2 = exactCfg();
    cfg_s2.min_stages = 2;
    cfg_s2.max_stages = 2;
    cfg_s2.loop_deps = &deps;
    cfg_s2.ii_budget = 10.0;
    var r_s2 = try eg.extractPipelineParetoOptimal(Node, CF, a, &pair_dag, &cf, cfg_s2);
    defer r_s2.deinit(a);
    try t.expectEqual(@as(usize, 0), r_s2.points.len); // S=2 infeasible at II=10!

    var cfg_s3 = cfg_s2;
    cfg_s3.max_stages = 3;
    var r_s3 = try eg.extractPipelineParetoOptimal(Node, CF, a, &pair_dag, &cf, cfg_s3);
    defer r_s3.deinit(a);
    try t.expectEqual(@as(usize, 1), r_s3.points.len);
    try t.expectEqual(@as(u8, 3), r_s3.points[0].metrics.num_stages);
    try t.expectEqual(@as(f64, 10.0), r_s3.points[0].metrics.ii);
}

test "G40 cross-iteration dependence distances d>=1 (RecMII) & exact u2560 RNE superaccumulator precision" {
    const a = t.allocator;
    const cf = CF{};

    // 1. Recurrence cycle: `n0 -> n1 (d=0, dur=6)`, `n1 -> n0 (d=1, dur=6, extra=2)`:
    //    Total cycle latency = 6 + 6 + 2 = 14, distance = 1 => exact `RecMII = 14.0`!
    //    With `d = 2`, `RecMII = ceil(14 / 2) = 7.0`!
    var dag = try dagOf(a, &.{
        .{ .tag = 1, .d = 6.0, .lm = 0b01, .b = 128 },
        .{ .tag = 2, .d = 6.0, .lm = 0b10, .b = 128, .kids = .init(&.{Id.fromIndex(0)}) },
    }, &.{1});
    defer dag.deinit(a);

    const rec_d1 = [_]eg.LoopDepEdge{.{ .producer = 1, .consumer = 0, .distance = 1, .extra_latency = 2.0 }};
    var cfg1 = exactCfg();
    cfg1.min_stages = 1;
    cfg1.max_stages = 3;
    cfg1.loop_deps = &rec_d1;
    var r1 = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, cfg1);
    defer r1.deinit(a);
    try t.expect(r1.is_exact and r1.points.len >= 1);
    try t.expectEqual(@as(f64, 14.0), r1.points[0].metrics.ii);

    const rec_d2 = [_]eg.LoopDepEdge{.{ .producer = 1, .consumer = 0, .distance = 2, .extra_latency = 2.0 }};
    var cfg2 = cfg1;
    cfg2.loop_deps = &rec_d2;
    var r2 = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, cfg2);
    defer r2.deinit(a);
    try t.expect(r2.is_exact and r2.points.len >= 1);
    try t.expectEqual(@as(f64, 7.0), r2.points[0].metrics.ii);

    // 2. Self-recurrence (`p == c`, `d = 1`, `dur = 4`, `extra = 3` -> `II >= 7`).
    var self_dag = try dagOf(a, &.{.{ .tag = 9, .d = 4.0, .lm = 0b01, .b = 64 }}, &.{0});
    defer self_dag.deinit(a);
    const self_dep = [_]eg.LoopDepEdge{.{ .producer = 0, .consumer = 0, .distance = 1, .extra_latency = 3.0, .requires_mbarrier = true }};
    var cfg_self = exactCfg();
    cfg_self.num_lanes = 1;
    cfg_self.min_stages = 2;
    cfg_self.max_stages = 2;
    cfg_self.loop_deps = &self_dep;
    var rs = try eg.extractPipelineParetoOptimal(Node, CF, a, &self_dag, &cf, cfg_self);
    defer rs.deinit(a);
    try t.expect(rs.is_exact and rs.points.len == 1);
    try t.expectEqual(@as(f64, 7.0), rs.points[0].metrics.ii);
    try t.expectEqual(@as(u32, 2), rs.points[0].metrics.mbarrier_slots);

    // 3. Exact `u2560` RNE superaccumulator: non-losing tie-to-even + huge trip count `N = 1_000_000_000`!
    //    `1.0 + 2^-53 + 2^-53` rounds to `1.0 + 2^-52` in exact `u2560` (naive f64 drops both `2^-53`!).
    const half_ulp: f64 = @bitCast(@as(u64, (1023 - 53)) << 52);
    const one_plus_ulp: f64 = @bitCast((@as(u64, 1023) << 52) | 1);
    var sum = eg.PipelineExactSum{};
    try sum.add(1.0);
    try sum.add(half_ulp);
    try sum.add(half_ulp);
    try t.expectEqual(one_plus_ulp, try sum.finish());

    // Exact tie-to-even: `1.0 + 2^-53` -> `1.0` (even mantissa 0), while `(1.0 + 2^-52) + 2^-53` -> `1.0 + 2*2^-52` (even mantissa 2)!
    var tie_even = eg.PipelineExactSum{};
    try tie_even.add(1.0);
    try tie_even.add(half_ulp);
    try t.expectEqual(@as(f64, 1.0), try tie_even.finish());

    var tie_odd = eg.PipelineExactSum{};
    try tie_odd.add(one_plus_ulp);
    try tie_odd.add(half_ulp);
    const one_plus_2ulp: f64 = @bitCast((@as(u64, 1023) << 52) | 2);
    try t.expectEqual(one_plus_2ulp, try tie_odd.finish());

    // Subnormal preservation + exact huge `N = 1_000_000_000` pipeline total_latency!
    var sub_dag = try dagOf(a, &.{.{ .tag = 1, .d = 0.3, .lm = 0b01, .b = 16 }}, &.{0});
    defer sub_dag.deinit(a);
    var cfg_big = exactCfg();
    cfg_big.num_lanes = 1;
    cfg_big.min_stages = 2;
    cfg_big.max_stages = 2;
    cfg_big.num_iterations = 1_000_000_000;
    cfg_big.ii_candidates = &.{0.3};
    var r_big = try eg.extractPipelineParetoOptimal(Node, CF, a, &sub_dag, &cf, cfg_big);
    defer r_big.deinit(a);
    try t.expectEqual(@as(usize, 1), r_big.points.len);
    const expected_tot = try ep.pipelineTimeFloat(try ep.mulTimeU64(try ep.pipelineTimeUnits(0.3), 1_000_000_000));
    try t.expectEqual(@as(u64, @bitCast(expected_tot)), @as(u64, @bitCast(r_big.points[0].metrics.total_latency)));
}

test "G40 all 4 Pareto objective modes, fixed-schedule extractPipelineForSchedule, and non-stage-buffered ops" {
    const a = t.allocator;
    const cf = CF{};

    var dag = try dagOf(a, &.{
        .{ .tag = 1, .d = 6.0, .lm = 0b11, .b = 256, .sb = 64, .stage_buffered = true },
        .{ .tag = 2, .d = 6.0, .lm = 0b11, .b = 128, .sb = 64, .stage_buffered = false, .kids = .init(&.{Id.fromIndex(0)}) },
        .{ .tag = 3, .d = 4.0, .lm = 0b11, .b = 0, .sb = 32, .stage_buffered = false, .kids = .init(&.{Id.fromIndex(1)}) },
    }, &.{2});
    defer dag.deinit(a);

    // Verify all 4 objective modes produce valid, exact, strictly verified frontiers!
    for ([_]eg.PipelineParetoObjectives{ .ii_memory, .latency_memory, .ii_latency_memory, .ii_memory_mbarriers }) |obj| {
        var cfg = exactCfg();
        cfg.objectives = obj;
        cfg.min_stages = 1;
        cfg.max_stages = 3;
        var r = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, cfg);
        defer r.deinit(a);
        try t.expect(r.is_exact and r.points.len >= 1);
        for (r.points) |*w| {
            _ = try eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, w, cfg);
            // n1 & n2 have `stage_buffered = false` -> ring_slots must be 1!
            try t.expectEqual(w.num_stages, w.ring_slots[0]);
            try t.expectEqual(@as(u8, 1), w.ring_slots[1]);
            try t.expectEqual(@as(u8, 1), w.ring_slots[2]);
        }
    }

    // Fixed-schedule `extractPipelineForSchedule`: supply a valid 2-lane single-iteration schedule
    // (converted from G35/G36 `u2176` via `fromHwTime`!):
    //   n0 on lane 0: [0, 6)
    //   n1 on lane 1: [6, 12)
    //   n2 on lane 1: [12, 16)
    const t0 = ep.fromHwTime(try eg.extract_schedule.exactHardwareTimeUnits(0.0));
    const t6 = ep.fromHwTime(try eg.extract_schedule.exactHardwareTimeUnits(6.0));
    const t12 = ep.fromHwTime(try eg.extract_schedule.exactHardwareTimeUnits(12.0));
    const t16 = ep.fromHwTime(try eg.extract_schedule.exactHardwareTimeUnits(16.0));
    const starts = [_]Time{ t0, t6, t12 };
    const ends = [_]Time{ t6, t12, t16 };
    const lanes = [_]u8{ 0, 1, 1 };
    const order = [_]u32{ 0, 1, 2 };

    var fcfg = exactCfg();
    fcfg.min_stages = 1;
    fcfg.max_stages = 3;
    var fr = try eg.extractPipelineForSchedule(Node, CF, a, &dag, &cf, &starts, &ends, &lanes, &order, fcfg);
    defer fr.deinit(a);
    try t.expect(fr.is_exact and fr.points.len >= 2);
    // At S=2, II=10.0: n0=[0,6) stage 0, n1=[6,12) stage 0 offset 6, n2=[12,16) stage 1 offset 2 -> lane 1 loads 6+4=10!
    // Check n1 non-stage-buffered (R=1): n2 finishes at 16 <= n1_start(6) + 1*10 = 16 -> EXACTLY SAFE!
    try t.expectEqual(@as(f64, 10.0), fr.points[0].metrics.ii);
    try t.expectEqual(@as(u8, 2), fr.points[0].metrics.num_stages);
    // At S=1, II=13.0: single-buffered, exact minimal II allowing n1=[6,12) & n2=[12,16) to wrap mod 13!
    try t.expectEqual(@as(f64, 13.0), fr.points[fr.points.len - 1].metrics.ii);
    try t.expectEqual(@as(u8, 1), fr.points[fr.points.len - 1].metrics.num_stages);
}

test "G40 independent clean-room brute-force oracle across 48 randomized multi-lane multi-stage DAGs (96 solves, 0 discrepancies)" {
    const a = t.allocator;
    const cf = CF{};
    var prng = std.Random.DefaultPrng.init(0x640_9193_a1b2);
    const rng = prng.random();

    const objs = [_]eg.PipelineParetoObjectives{
        .ii_memory,
        .latency_memory,
        .ii_latency_memory,
        .ii_memory_mbarriers,
    };
    const lane_choices = [_]u8{ 1, 2, 3, 4, 8 };

    var total_solves: usize = 0;
    for (0..48) |case_idx| {
        const num_lanes: u8 = lane_choices[case_idx % lane_choices.len];
        const high_s = (case_idx % 12 == 11);
        const n: usize = if (high_s) 2 else 2 + rng.uintLessThan(usize, if (num_lanes >= 4) 2 else 3);
        const final_min_s: u8 = if (high_s) 6 else 1;
        const final_max_s: u8 = if (high_s) 8 else if (n >= 4) 2 else if (case_idx % 8 == 7) 4 else 3;

        const use_decimals = (case_idx % 3 == 2);
        var nodes: [6]Node = undefined;
        const lane_bits: u8 = if (num_lanes == 8) 0xff else (@as(u8, 1) << @as(u3, @intCast(num_lanes))) - 1;

        for (0..n) |u| {
            var lm: u8 = 0;
            if (num_lanes >= 4) {
                // Keep oracle fast on M=4/8 by assigning 1-2 eligible lanes per node!
                const l1 = rng.uintLessThan(u8, num_lanes);
                const l2 = rng.uintLessThan(u8, num_lanes);
                lm = (@as(u8, 1) << @as(u3, @intCast(l1))) | (@as(u8, 1) << @as(u3, @intCast(l2)));
            } else {
                lm = (rng.int(u8) & lane_bits);
                if (lm == 0) lm = @as(u8, 1) << @as(u3, @intCast(rng.uintLessThan(u8, num_lanes)));
            }

            const zero_dur = (u == 0 and case_idx % 7 == 0);
            const base_d: f64 = if (zero_dur)
                0.0
            else if (use_decimals)
                @as(f64, @floatFromInt(1 + rng.uintLessThan(u32, 6))) * 0.5
            else
                @as(f64, @floatFromInt(1 + rng.uintLessThan(u32, 4)));

            var ld: ?[8]f64 = null;
            if (case_idx % 5 == 0 and !zero_dur) {
                var arr: [8]f64 = @splat(base_d);
                for (0..num_lanes) |l| {
                    arr[l] = if (use_decimals)
                        @as(f64, @floatFromInt(1 + rng.uintLessThan(u32, 6))) * 0.5
                    else
                        @as(f64, @floatFromInt(1 + rng.uintLessThan(u32, 4)));
                }
                ld = arr;
            }

            var kbuf: [2]Id = undefined;
            var klen: usize = 0;
            if (u > 0) {
                kbuf[0] = Id.fromIndex(@intCast(rng.uintLessThan(usize, u)));
                klen = 1;
                if (u > 1 and rng.boolean()) {
                    kbuf[1] = Id.fromIndex(@intCast(rng.uintLessThan(usize, u)));
                    klen = 2;
                }
            }
            const kids = eg.SmallIds(4).init(kbuf[0..klen]);

            nodes[u] = .{
                .tag = @intCast(100 + u),
                .d = base_d,
                .lm = lm,
                .ld = ld,
                .b = @as(u64, rng.uintLessThan(u64, 4)) * 64,
                .sb = @as(u64, rng.uintLessThan(u64, 3)) * 32,
                .r = rng.uintLessThan(u32, 8),
                .sr = rng.uintLessThan(u32, 4),
                .stage_buffered = (rng.uintLessThan(u8, 4) != 0),
                .kids = kids,
            };
        }

        var dag = try dagOf(a, nodes[0..n], &.{@intCast(n - 1)});
        defer dag.deinit(a);

        // Optional cross-iteration `d >= 1` recurrence edge!
        var loop_dep_buf: [2]eg.LoopDepEdge = undefined;
        var ld_len: usize = 0;
        if (case_idx % 2 == 1) {
            loop_dep_buf[0] = .{
                .producer = @intCast(n - 1),
                .consumer = 0,
                .distance = 1 + rng.uintLessThan(u32, 2),
                .extra_latency = if (use_decimals) 0.5 else @as(f64, @floatFromInt(rng.uintLessThan(u32, 2))),
                .requires_mbarrier = rng.boolean(),
            };
            ld_len = 1;
        }

        // Optional active G36 cross-lane transfers & sync caps!
        var transfers = eg.MultiLaneSpec{};
        if (case_idx % 4 == 1 and num_lanes >= 2) {
            for (0..num_lanes) |x| for (0..num_lanes) |y| {
                if (x != y) transfers.inter_lane_latency[x][y] = if (use_decimals) 0.5 else 1.0;
            };
            if (case_idx % 8 == 5) transfers.max_sync_events = 2;
        }

        var cfg = exactCfg();
        cfg.num_lanes = num_lanes;
        cfg.min_stages = final_min_s;
        cfg.max_stages = final_max_s;
        cfg.num_iterations = if (case_idx % 6 == 0) 1 else 4 + rng.uintLessThan(u64, 16);
        cfg.transfers = transfers;
        cfg.loop_deps = loop_dep_buf[0..ld_len];
        cfg.require_cross_lane_mbarrier = (case_idx % 5 != 4);
        cfg.ii_step = if (use_decimals) 0.5 else 1.0;
        cfg.objectives = objs[case_idx % objs.len];
        if (case_idx % 9 == 0) cfg.max_mbarriers = 6;

        const oracle_pts = try bruteForcePipelineOracle(a, &dag, &cf, cfg);
        defer a.free(oracle_pts);

        // Compare BOTH pruned (`enable_dominance_pruning = true`) AND unpruned (`false`) production solves!
        for ([2]bool{ true, false }) |prune| {
            var pcfg = cfg;
            pcfg.enable_dominance_pruning = prune;
            var got = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, pcfg);
            defer got.deinit(a);
            total_solves += 1;

            try t.expect(got.is_exact and got.search_complete);
            try t.expectEqual(oracle_pts.len, got.points.len);
            for (oracle_pts, got.points) |exp, *w| {
                _ = try eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, w, pcfg);
                try t.expectEqual(@as(u64, @bitCast(exp.ii)), @as(u64, @bitCast(w.metrics.ii)));
                try t.expectEqual(@as(u64, @bitCast(exp.total_latency)), @as(u64, @bitCast(w.metrics.total_latency)));
                try t.expectEqual(exp.stage_memory_bytes, w.metrics.stage_memory_bytes);
                try t.expectEqual(exp.num_stages, w.metrics.num_stages);
                try t.expectEqual(exp.mbarrier_slots, w.metrics.mbarrier_slots);
                try t.expectEqual(@as(u64, @bitCast(exp.iter_latency)), @as(u64, @bitCast(w.metrics.iter_latency)));
                try t.expectEqual(@as(u64, @bitCast(exp.cost)), @as(u64, @bitCast(w.metrics.cost)));
                try t.expectEqual(exp.peak_regs, w.metrics.peak_regs);
                try t.expectEqual(exp.sync_events, w.metrics.sync_events);
            }
        }
    }
    try t.expectEqual(@as(usize, 96), total_solves);
}

test "G40 fail-closed verifyPipelineScheduleStrict negative, budget, slot-aliasing, mbarrier-phase, and metric-tampering battery" {
    const a = t.allocator;
    const cf = CF{};

    var dag = try dagOf(a, &.{
        .{ .tag = 1, .d = 4.0, .lm = 0b01, .b = 256, .sb = 32, .r = 8, .sr = 4 },
        .{ .tag = 2, .d = 4.0, .lm = 0b10, .b = 128, .sb = 32, .r = 8, .sr = 4, .kids = .init(&.{Id.fromIndex(0)}) },
    }, &.{1});
    defer dag.deinit(a);

    var cfg = exactCfg();
    cfg.min_stages = 2;
    cfg.max_stages = 2;
    cfg.num_iterations = 8;

    var res = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, cfg);
    defer res.deinit(a);
    try t.expectEqual(@as(usize, 1), res.points.len);
    const good = &res.points[0];
    _ = try eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, good, cfg);

    // 1. Invalid config budgets (NaN, <=0, neg, +inf, -inf, invalid lanes/stages/iterations/loop_deps)!
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);
    for ([_]f64{ nan, 0.0, -1.0, inf, -inf }) |bad| {
        var c = cfg;
        c.ii_budget = bad;
        try t.expectError(error.InvalidCost, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, good, c));
        var c2 = cfg;
        c2.min_ii = bad;
        try t.expectError(error.InvalidCost, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, good, c2));
        var c3 = cfg;
        c3.ii_step = bad;
        try t.expectError(error.InvalidCost, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, good, c3));
        var c4 = cfg;
        c4.ii_candidates = &.{bad};
        try t.expectError(error.InvalidCost, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, good, c4));
    }
    for ([_]f64{ nan, -0.0001, inf, -inf }) |bad| {
        var c = cfg;
        c.latency_budget = bad;
        try t.expectError(error.InvalidCost, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, good, c));
    }
    {
        var c = cfg;
        c.num_lanes = 0;
        try t.expectError(error.InvalidStreams, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, good, c));
        c.num_lanes = 9;
        try t.expectError(error.InvalidStreams, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, good, c));
    }
    {
        var c = cfg;
        c.min_stages = 0;
        try t.expectError(error.InvalidStageCount, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, good, c));
        c.min_stages = 1;
        c.max_stages = 9;
        try t.expectError(error.InvalidStageCount, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, good, c));
        c.min_stages = 3;
        c.max_stages = 2;
        try t.expectError(error.InvalidStageCount, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, good, c));
    }
    {
        var c = cfg;
        c.num_iterations = 0;
        try t.expectError(error.InvalidPipelineConfig, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, good, c));
    }
    {
        // Self-loop at d == 0 rejected with CycleDetected!
        var c = cfg;
        c.loop_deps = &.{.{ .producer = 0, .consumer = 0, .distance = 0 }};
        try t.expectError(error.CycleDetected, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, good, c));
    }

    // 2. Violated dependence distance (`stage_c * II + t_c < stage_p * II + t_p + lat_p`)!
    {
        var w = good.*;
        var stages_bad = [_]u8{ 0, 0 }; // n1 moved to stage 0 offset 0 -> starts at 0 < end_0(4)!
        var starts_bad = [_]Time{ 0, 0 };
        var ends_bad = [_]Time{ try ep.pipelineTimeUnits(4.0), try ep.pipelineTimeUnits(4.0) };
        w.stages = &stages_bad;
        w.starts = &starts_bad;
        w.ends = &ends_bad;
        try t.expectError(error.DependenceDistanceViolation, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &w, cfg));
    }

    // 3. Violated zero-duration intra-iteration rank race (`d == 0, lat == 0`, consumer ranked before producer)!
    {
        var z_dag = try dagOf(a, &.{
            .{ .tag = 1, .d = 0.0, .lm = 0b01, .b = 0 },
            .{ .tag = 2, .d = 0.0, .lm = 0b01, .b = 0, .kids = .init(&.{Id.fromIndex(0)}) },
        }, &.{1});
        defer z_dag.deinit(a);
        var zcfg = exactCfg();
        zcfg.num_lanes = 1;
        zcfg.min_stages = 1;
        zcfg.max_stages = 1;
        var zr = try eg.extractPipelineParetoOptimal(Node, CF, a, &z_dag, &cf, zcfg);
        defer zr.deinit(a);
        var zw = zr.points[0];
        var bad_ord = [_]u32{ 1, 0 };
        zw.order = &bad_ord;
        try t.expectError(error.DependenceDistanceViolation, eg.verifyPipelineScheduleStrict(Node, CF, a, &z_dag, &cf, &zw, zcfg));
    }

    // 4. Violated circular stage-buffer `(iter % S)` slot aliasing!
    //    Put n0 at stage 0 t=0 (dur 4), n1 at stage 1 t=1 (dur 4) with II=4, S=2:
    //    n1 finishes at 1*4 + 1 + 4 = 9 > n0_next(2*4 + 0 = 8) -> StageBufferSlotAliasing!
    {
        var w = good.*;
        const t1 = try ep.pipelineTimeUnits(1.0);
        const t4 = try ep.pipelineTimeUnits(4.0);
        const t5 = try ep.pipelineTimeUnits(5.0);
        const t9 = try ep.pipelineTimeUnits(9.0);
        var off_bad = [_]Time{ 0, t1 };
        var st_bad = [_]Time{ 0, t5 };
        var en_bad = [_]Time{ t4, t9 };
        w.offsets = &off_bad;
        w.starts = &st_bad;
        w.ends = &en_bad;
        try t.expectError(error.StageBufferSlotAliasing, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &w, cfg));
    }

    // 5. MBarrier phase mismatch & token conservation attacks!
    {
        var mb_bad = try a.dupe(eg.MBarrierChannelWitness, good.mbarriers);
        defer a.free(mb_bad);
        var w = good.*;
        w.mbarriers = mb_bad;
        mb_bad[0].init_phase = 1;
        try t.expectError(error.MBarrierPhaseMismatch, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &w, cfg));

        mb_bad[0].init_phase = 0;
        mb_bad[0].next_wrap_phase = 0;
        try t.expectError(error.MBarrierPhaseMismatch, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &w, cfg));

        mb_bad[0].next_wrap_phase = 1;
        mb_bad[0].initial_empty_tokens = 1; // forged token count (must be 2!)
        try t.expectError(error.MBarrierTokenViolation, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &w, cfg));

        // Dropped mbarrier channel!
        w.mbarriers = &.{};
        try t.expectError(error.MBarrierTokenViolation, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &w, cfg));
    }

    // 6. Modulo lane overlap attack (two positive-duration tasks on same lane wrapping over II)!
    {
        var lap_dag = try dagOf(a, &.{
            .{ .tag = 1, .d = 3.0, .lm = 0b01, .b = 0 },
            .{ .tag = 2, .d = 3.0, .lm = 0b01, .b = 0, .kids = .init(&.{Id.fromIndex(0)}) },
        }, &.{1});
        defer lap_dag.deinit(a);
        var w = good.*;
        w.source = lap_dag;
        const t3 = try ep.pipelineTimeUnits(3.0);
        const t4 = try ep.pipelineTimeUnits(4.0);
        const t7 = try ep.pipelineTimeUnits(7.0);
        var lanes_same = [_]u8{ 0, 0 };
        var stages_same = [_]u8{ 0, 1 };
        var off_same = [_]Time{ 0, 0 }; // both start at modulo offset 0 on lane 0 with dur=3, II=4!
        var st_same = [_]Time{ 0, t4 };
        var en_same = [_]Time{ t3, t7 };
        w.lanes = &lanes_same;
        w.stages = &stages_same;
        w.offsets = &off_same;
        w.starts = &st_same;
        w.ends = &en_same;
        w.mbarriers = &.{};
        try t.expectError(error.StreamOverlapViolation, eg.verifyPipelineScheduleStrict(Node, CF, a, &lap_dag, &cf, &w, cfg));
    }

    // 7. `witness_validated == false`, `-0.0` bit tampering, and ±1 tampering on EVERY metric field!
    {
        var w = good.*;
        w.witness_validated = false;
        try t.expectError(error.InvalidPipelineSchedule, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &w, cfg));
    }
    {
        var w = good.*;
        w.metrics.ii += 1.0;
        try t.expectError(error.InvalidPipelineSchedule, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &w, cfg));
    }
    {
        var w = good.*;
        w.metrics.total_latency += 1.0;
        try t.expectError(error.InvalidPipelineSchedule, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &w, cfg));
    }
    {
        var w = good.*;
        w.metrics.prologue_latency = -0.0;
        try t.expectError(error.InvalidPipelineSchedule, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &w, cfg));
    }
    {
        var w = good.*;
        w.metrics.stage_memory_bytes -= 1;
        try t.expectError(error.InvalidPipelineSchedule, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &w, cfg));
    }
    {
        var w = good.*;
        w.metrics.mbarrier_slots -= 1;
        try t.expectError(error.InvalidPipelineSchedule, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &w, cfg));
    }
    {
        var w = good.*;
        w.metrics.peak_regs -= 1;
        try t.expectError(error.InvalidPipelineSchedule, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &w, cfg));
    }
}

test "G40 strict limit separation (max_plan_states vs max_total_states/max_expansions) & conservative is_exact contract" {
    const a = t.allocator;
    const cf = CF{};

    var dag = try dagOf(a, &.{
        .{ .tag = 1, .d = 2.0, .lm = 0b11, .b = 64 },
        .{ .tag = 2, .d = 2.0, .lm = 0b11, .b = 64, .kids = .init(&.{Id.fromIndex(0)}) },
        .{ .tag = 3, .d = 2.0, .lm = 0b11, .b = 64, .kids = .init(&.{Id.fromIndex(1)}) },
    }, &.{2});
    defer dag.deinit(a);

    // 1. `max_plan_states = 2` hits per-plan limit, sets `plan_hit_limit = true, hit_limit = true, global_hit_limit = false`,
    //    clears `is_exact`/`search_complete`, AND CONTINUES evaluating remaining `(S, II)` plans!
    {
        var cfg = exactCfg();
        cfg.min_stages = 1;
        cfg.max_stages = 3;
        cfg.enable_dominance_pruning = false;
        cfg.max_plan_states = 2;
        var r = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, cfg);
        defer r.deinit(a);
        try t.expect(r.plan_hit_limit);
        try t.expect(r.hit_limit);
        try t.expect(!r.global_hit_limit);
        try t.expect(!r.is_exact and !r.search_complete);
        try t.expect(r.expansions_evaluated > 1); // Continued past first hit plan!
    }

    // 2. `max_total_states = 3` halts globally (`global_hit_limit = true, hit_limit = true`).
    {
        var cfg = exactCfg();
        cfg.min_stages = 1;
        cfg.max_stages = 3;
        cfg.max_total_states = 3;
        var r = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, cfg);
        defer r.deinit(a);
        try t.expect(r.global_hit_limit and r.hit_limit);
        try t.expect(!r.is_exact and !r.search_complete);
    }

    // 3. `max_expansions = 1` halts globally after 1 plan!
    {
        var cfg = exactCfg();
        cfg.min_stages = 1;
        cfg.max_stages = 3;
        cfg.max_expansions = 1;
        var r = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, cfg);
        defer r.deinit(a);
        try t.expect(r.global_hit_limit and r.hit_limit);
        try t.expectEqual(@as(usize, 1), r.expansions_evaluated);
        try t.expect(!r.is_exact and !r.search_complete);
    }

    // 4. Verbatim conservative `is_exact` contract:
    //    - Positive NON-HIT `max_plan_states` or `max_total_states` STILL clears `is_exact` & `search_complete`!
    //    - Positive NON-HIT `max_expansions` & `max_frontier_points` PRESERVE `is_exact = search_complete = true` when both state caps are 0!
    {
        var cfg = exactCfg();
        cfg.max_plan_states = 100_000; // never hit
        var r = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, cfg);
        defer r.deinit(a);
        try t.expect(!r.hit_limit and !r.plan_hit_limit and !r.global_hit_limit);
        try t.expect(!r.is_exact and !r.search_complete);
    }
    {
        var cfg = exactCfg();
        cfg.max_total_states = 100_000; // never hit
        var r = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, cfg);
        defer r.deinit(a);
        try t.expect(!r.hit_limit);
        try t.expect(!r.is_exact and !r.search_complete);
    }
    {
        var cfg = exactCfg();
        cfg.max_expansions = 1000;
        cfg.max_frontier_points = 64;
        var r = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, cfg);
        defer r.deinit(a);
        try t.expect(!r.hit_limit and !r.frontier_truncated);
        try t.expect(r.is_exact and r.search_complete);
    }
}

test "G40 joint E-Graph refineHybridHwPipelinePareto co-selection & exhaustive checkAllAllocationFailures OOM" {
    const a = t.allocator;
    const cf = CF{};

    // E-Graph with 2 equivalent rewrites for root:
    // - Choice A (monolithic heavy op on lane 0): dur = 12, out = 256 B -> min II = 12.0!
    // - Choice B (decomposed producer/consumer split across lane 0 -> lane 1):
    //   producer (lane 0, dur = 6, out = 128 B) -> consumer (lane 1, dur = 6, out = 0 B)
    //   -> double-buffered S=2 achieves `II = 6.0` with `stage_memory = 2 * 128 = 256 B`!
    // Under tight `ii_budget = 8.0` and `memory_budget = 300 B`, ONLY Choice B via joint co-selection succeeds!
    var g = eg.EGraph(Node, eg.NoAnalysis).init(a);
    defer g.deinit();

    const leaf = try g.add(.{ .tag = 1, .d = 2.0, .lm = 0b01, .b = 32 });
    const choice_a = try g.add(.{ .tag = 2, .d = 12.0, .lm = 0b01, .b = 256, .kids = .init(&.{leaf}) });
    const split_p = try g.add(.{ .tag = 3, .d = 4.0, .lm = 0b01, .b = 96, .kids = .init(&.{leaf}) });
    const choice_b = try g.add(.{ .tag = 4, .d = 6.0, .lm = 0b10, .b = 0, .kids = .init(&.{split_p}) });
    _ = try g.union_(choice_a, choice_b);
    _ = try g.rebuild();

    const root = g.find(choice_a);
    var base_dag = try dagOf(a, &.{
        .{ .tag = 1, .d = 2.0, .lm = 0b01, .b = 32 },
        .{ .tag = 2, .d = 12.0, .lm = 0b01, .b = 256, .kids = .init(&.{Id.fromIndex(0)}) },
    }, &.{1});
    defer base_dag.deinit(a);

    var base_sched = [_]eg.HybridHwOp{
        .{ .node_idx = 0, .stream = 0, .start_time = 0.0, .end_time = 2.0 },
        .{ .node_idx = 1, .stream = 0, .start_time = 2.0, .end_time = 14.0 },
    };
    var baseline = eg.HybridHwParetoPoint(Node){
        .dag = base_dag,
        .schedule = &base_sched,
        .cost = 14.0,
        .peak_bytes = 288,
        .makespan = 14.0,
    };

    var pcfg = exactCfg();
    pcfg.num_lanes = 2;
    pcfg.min_stages = 1;
    pcfg.max_stages = 2;
    pcfg.ii_budget = 8.0;
    pcfg.memory_budget = 300;
    pcfg.max_expansions = 64;

    var co_res = try eg.refineHybridHwPipelinePareto(Node, eg.NoAnalysis, CF, a, &g, &.{root}, &baseline, &cf, .{
        .pipeline = pcfg,
        .max_choice_classes = 4,
        .max_candidates = 16,
        .max_frontier_points = 16,
    });
    defer co_res.deinit(a);

    try t.expect(co_res.is_exact and co_res.search_complete);
    try t.expect(co_res.choice_space_complete);
    try t.expectEqual(@as(usize, 2), co_res.candidates_evaluated);
    try t.expectEqual(@as(usize, 1), co_res.points.len);
    // Choice B selected: leaf(2) + split_p(4) = 6 on lane 0, choice_b(6) on lane 1 -> II = 6.0, S = 2, mem = 2*(32+96) = 256 <= 300!
    try t.expectEqual(@as(f64, 6.0), co_res.points[0].metrics.ii);
    try t.expectEqual(@as(u64, 256), co_res.points[0].metrics.stage_memory_bytes);
    try t.expectEqual(@as(usize, 3), co_res.points[0].source.nodes.items.len);

    // Exhaustive `checkAllAllocationFailures` OOM across all 3 entrypoints (0 leaks, 0 double-frees)!
    const OomCtx = struct {
        fn run(alloc: A) !void {
            const c = CF{};
            var d = try dagOf(alloc, &.{
                .{ .tag = 1, .d = 4.0, .lm = 0b01, .b = 128 },
                .{ .tag = 2, .d = 4.0, .lm = 0b10, .b = 0, .kids = .init(&.{Id.fromIndex(0)}) },
            }, &.{1});
            defer d.deinit(alloc);

            var cfg = exactCfg();
            cfg.min_stages = 1;
            cfg.max_stages = 2;
            cfg.max_frontier_points = 1; // also exercises frontier eviction under OOM!
            var r = try eg.extractPipelineParetoOptimal(Node, CF, alloc, &d, &c, cfg);
            defer r.deinit(alloc);

            const t0 = try ep.pipelineTimeUnits(0.0);
            const t4 = try ep.pipelineTimeUnits(4.0);
            const t8 = try ep.pipelineTimeUnits(8.0);
            var rf = try eg.extractPipelineForSchedule(Node, CF, alloc, &d, &c, &.{ t0, t4 }, &.{ t4, t8 }, &.{ 0, 1 }, &.{ 0, 1 }, cfg);
            defer rf.deinit(alloc);

            var eg_local = eg.EGraph(Node, eg.NoAnalysis).init(alloc);
            defer eg_local.deinit();
            const n0 = try eg_local.add(.{ .tag = 1, .d = 4.0, .lm = 0b01, .b = 128 });
            const n1 = try eg_local.add(.{ .tag = 2, .d = 4.0, .lm = 0b10, .b = 0, .kids = .init(&.{n0}) });
            const n1_alt = try eg_local.add(.{ .tag = 3, .d = 6.0, .lm = 0b10, .b = 0, .kids = .init(&.{n0}) });
            _ = try eg_local.union_(n1, n1_alt);
            _ = try eg_local.rebuild();
            const rt = eg_local.find(n1);
            var b_ops = [_]eg.HybridHwOp{
                .{ .node_idx = 0, .stream = 0, .start_time = 0.0, .end_time = 4.0 },
                .{ .node_idx = 1, .stream = 1, .start_time = 4.0, .end_time = 8.0 },
            };
            var b_pt = eg.HybridHwParetoPoint(Node){
                .dag = d,
                .schedule = &b_ops,
                .cost = 8.0,
                .peak_bytes = 128,
                .makespan = 8.0,
            };
            var hr = try eg.refineHybridHwPipelinePareto(Node, eg.NoAnalysis, CF, alloc, &eg_local, &.{rt}, &b_pt, &c, .{
                .pipeline = cfg,
                .max_choice_classes = 2,
                .max_candidates = 4,
                .max_frontier_points = 1,
            });
            defer hr.deinit(alloc);
        }
    };
    try t.checkAllAllocationFailures(a, OomCtx.run, .{});
}

test "G40 v2 audit regressions: [B3] out_regs slot aliasing, [B4] exact u2560 budgets, [B5] fixed-schedule unbounded II" {
    const a = t.allocator;
    const cf = CF{};

    // [B3a] Same-lane rotating-register producer (`out_bytes = 0, out_regs = 16`, `d = 1, S = 1, R = 1, II = 8, durs = [4, 4]`):
    //       n0(iter 1) overwrites register slot 0 at t=8 before n1(iter 1) finishes reading n0(iter 0) at [12, 16)!
    //       MUST be rejected by solver, fixed-schedule extractor, AND `verifyPipelineScheduleStrict`!
    {
        var dag = try dagOf(a, &.{
            .{ .tag = 1, .d = 4.0, .lm = 0b01, .b = 0, .r = 16 },
            .{ .tag = 2, .d = 4.0, .lm = 0b01, .b = 0, .r = 0 },
        }, &.{1});
        defer dag.deinit(a);

        var cfg = exactCfg();
        cfg.num_lanes = 1;
        cfg.min_stages = 1;
        cfg.max_stages = 1;
        cfg.ii_candidates = &.{8.0};
        cfg.loop_deps = &.{.{ .producer = 0, .consumer = 1, .distance = 1 }};

        const t0 = try ep.pipelineTimeUnits(0.0);
        const t4 = try ep.pipelineTimeUnits(4.0);
        const t8 = try ep.pipelineTimeUnits(8.0);

        // 1. Free solver MUST NOT emit the colliding `[n0@0..4, n1@4..8]` ordering at `S = 1`:
        //    only the anti-aliased ordering `[n1@0..4, n0@4..8]` satisfies `empty_wait(12) >= empty_arrive(12)`!
        var r1 = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, cfg);
        defer r1.deinit(a);
        try t.expect(r1.is_exact and r1.search_complete);
        try t.expectEqual(@as(usize, 1), r1.points.len);
        try t.expectEqual(t4, r1.points[0].starts[0]);
        try t.expectEqual(t0, r1.points[0].starts[1]);
        _ = try eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &r1.points[0], cfg);

        // 2. Fixed-schedule `[n0@0..4, n1@4..8]` at `S = 1, R = 1, II = 8` MUST be rejected (`empty_wait=8 < empty_arrive=16`),
        //    while `S = 2, R = 2` (`empty_wait=16 >= empty_arrive=16`) IS accepted!
        var rf = try eg.extractPipelineForSchedule(Node, CF, a, &dag, &cf, &.{ t0, t4 }, &.{ t4, t8 }, &.{ 0, 0 }, &.{ 0, 1 }, cfg);
        defer rf.deinit(a);
        try t.expectEqual(@as(usize, 0), rf.points.len);

        var cfg_s2 = cfg;
        cfg_s2.max_stages = 2;
        var rf_s2 = try eg.extractPipelineForSchedule(Node, CF, a, &dag, &cf, &.{ t0, t4 }, &.{ t4, t8 }, &.{ 0, 0 }, &.{ 0, 1 }, cfg_s2);
        defer rf_s2.deinit(a);
        try t.expectEqual(@as(usize, 1), rf_s2.points.len);
        try t.expectEqual(@as(u8, 2), rf_s2.points[0].num_stages);
        try t.expectEqual(@as(u32, 32), rf_s2.points[0].metrics.peak_regs);
        _ = try eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &rf_s2.points[0], cfg_s2);

        // 3. Forged `[n0@0..4, n1@4..8], S = 1, R = 1, II = 8` witness MUST fail `verifyPipelineScheduleStrict`!
        var lanes_f = [_]u8{ 0, 0 };
        var stages_f = [_]u8{ 0, 0 };
        var off_f = [_]Time{ t0, t4 };
        var st_f = [_]Time{ t0, t4 };
        var en_f = [_]Time{ t4, t8 };
        var ord_f = [_]u32{ 0, 1 };
        var rsl_f = [_]u8{ 1, 1 };
        var forged = eg.PipelineScheduleWitness(Node){
            .source = dag,
            .num_stages = 1,
            .ii_units = t8,
            .lanes = &lanes_f,
            .stages = &stages_f,
            .offsets = &off_f,
            .starts = &st_f,
            .ends = &en_f,
            .order = &ord_f,
            .ring_slots = &rsl_f,
            .mbarriers = &.{},
            .metrics = .{
                .ii = 8.0,
                .iter_latency = 8.0,
                .prologue_latency = 0.0,
                .steady_state_latency = 56.0,
                .epilogue_latency = 8.0,
                .total_latency = 64.0,
                .cost = 8.0,
                .stage_buffer_bytes = 0,
                .lane_scratch_bytes = 0,
                .stage_memory_bytes = 0,
                .peak_regs = 16,
                .mbarrier_slots = 0,
                .sync_events = 0,
                .num_stages = 1,
                .num_iterations = 8,
            },
            .witness_validated = true,
        };
        try t.expectError(error.StageBufferSlotAliasing, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &forged, cfg));

        // 4. With `d = 2, S = 1, R = 1, II = 8` (`out_bytes = 0, out_regs = 16`), NO ordering can satisfy
        //    `start[0] + 1*8 >= start[1] + 2*8 + 4` -> solver MUST return 0 points at `S = 1`, and require `S = 2`!
        var cfg_d2 = cfg;
        cfg_d2.loop_deps = &.{.{ .producer = 0, .consumer = 1, .distance = 2 }};
        var rd2_s1 = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, cfg_d2);
        defer rd2_s1.deinit(a);
        try t.expectEqual(@as(usize, 0), rd2_s1.points.len);
        cfg_d2.max_stages = 2;
        var rd2_s2 = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, cfg_d2);
        defer rd2_s2.deinit(a);
        try t.expectEqual(@as(usize, 1), rd2_s2.points.len);
        try t.expectEqual(@as(u8, 2), rd2_s2.points[0].num_stages);
        try t.expectEqual(@as(u32, 32), rd2_s2.points[0].metrics.peak_regs);
        _ = try eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &rd2_s2.points[0], cfg_d2);
    }

    // [B3b] Cross-lane rotating-register overwrite with `require_cross_lane_mbarrier = false` (`d = 0, S = 1, II = 4, durs = [4, 4]`):
    {
        var dag = try dagOf(a, &.{
            .{ .tag = 1, .d = 4.0, .lm = 0b01, .b = 0, .r = 16 },
            .{ .tag = 2, .d = 4.0, .lm = 0b10, .b = 0, .r = 0, .kids = .init(&.{Id.fromIndex(0)}) },
        }, &.{1});
        defer dag.deinit(a);

        var cfg = exactCfg();
        cfg.num_lanes = 2;
        cfg.min_stages = 1;
        cfg.max_stages = 1;
        cfg.require_cross_lane_mbarrier = false;
        cfg.ii_candidates = &.{4.0};

        var r = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, cfg);
        defer r.deinit(a);
        try t.expectEqual(@as(usize, 0), r.points.len);
    }

    // [B4] Exact `u2560` `ii_budget` & `latency_budget` enforcement (NO fail-open f64 rounding on `1.0 + 2^-53 > 1.0`)!
    {
        const eps_half_ulp: f64 = @as(f64, @bitCast(@as(u64, 0x3ca0_0000_0000_0000))); // exact 2^-53
        const eps_one_ulp: f64 = @as(f64, @bitCast(@as(u64, 0x3cb0_0000_0000_0000))); // exact 2^-52
        try t.expectEqual(@as(f64, 1.0), 1.0 + eps_half_ulp); // confirms f64 rounds 1.0 + 2^-53 down to 1.0!

        var dag = try dagOf(a, &.{
            .{ .tag = 1, .d = 1.0, .lm = 0b01, .b = 0 },
            .{ .tag = 2, .d = eps_half_ulp, .lm = 0b01, .b = 0, .kids = .init(&.{Id.fromIndex(0)}) },
        }, &.{1});
        defer dag.deinit(a);

        var cfg = exactCfg();
        cfg.num_lanes = 1;
        cfg.min_stages = 1;
        cfg.max_stages = 1;
        cfg.num_iterations = 1;
        cfg.ii_candidates = &.{2.0};
        cfg.latency_budget = 1.0;

        // Exact `total_units = 1.0 + 2^-53 > 1.0` -> MUST be rejected by solver & fixed-schedule!
        var r_rej = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, cfg);
        defer r_rej.deinit(a);
        try t.expectEqual(@as(usize, 0), r_rej.points.len);
        try t.expect(r_rej.pruned_budget >= 1);

        const tu0 = try ep.pipelineTimeUnits(0.0);
        const tu1 = try ep.pipelineTimeUnits(1.0);
        const tu1e = tu1 + try ep.pipelineTimeUnits(eps_half_ulp);
        var rf_rej = try eg.extractPipelineForSchedule(Node, CF, a, &dag, &cf, &.{ tu0, tu1 }, &.{ tu1, tu1e }, &.{ 0, 0 }, &.{ 0, 1 }, cfg);
        defer rf_rej.deinit(a);
        try t.expectEqual(@as(usize, 0), rf_rej.points.len);

        // Relax `latency_budget` to `1.0 + 2^-52` -> ACCEPTED; then re-verify under `latency_budget = 1.0` -> REJECTED!
        var cfg_ok = cfg;
        cfg_ok.latency_budget = 1.0 + eps_one_ulp;
        var r_ok = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, cfg_ok);
        defer r_ok.deinit(a);
        try t.expectEqual(@as(usize, 1), r_ok.points.len);
        _ = try eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &r_ok.points[0], cfg_ok);
        try t.expectError(error.InfeasibleBudget, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &r_ok.points[0], cfg));

        // Exact `ii_budget = 1.0`: forged `w.ii_units = 1.0 + 2^-53` rounds to `ii = 1.0` in f64, MUST fail `verifyPipelineScheduleStrict`!
        var dag_ii = try dagOf(a, &.{.{ .tag = 1, .d = 1.0, .lm = 0b01, .b = 0 }}, &.{0});
        defer dag_ii.deinit(a);
        var c_ii = exactCfg();
        c_ii.num_lanes = 1;
        c_ii.min_stages = 1;
        c_ii.max_stages = 1;
        c_ii.num_iterations = 1;
        c_ii.ii_budget = 1.0;
        var r_ii = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag_ii, &cf, c_ii);
        defer r_ii.deinit(a);
        try t.expectEqual(@as(usize, 1), r_ii.points.len);
        var w_forged_ii = r_ii.points[0];
        w_forged_ii.ii_units = tu1e; // exact 1.0 + 2^-53 > 1.0!
        try t.expectError(error.InfeasibleBudget, eg.verifyPipelineScheduleStrict(Node, CF, a, &dag_ii, &cf, &w_forged_ii, c_ii));
    }

    // [B5] `extractPipelineForSchedule` with `max_ii == null` MUST find feasible `II > serial` when fixed `starts` exceed `serial`!
    {
        var dag = try dagOf(a, &.{
            .{ .tag = 1, .d = 4.0, .lm = 0b01, .b = 0 },
            .{ .tag = 2, .d = 4.0, .lm = 0b01, .b = 0, .kids = .init(&.{Id.fromIndex(0)}) },
        }, &.{1});
        defer dag.deinit(a);

        // Fixed schedule with an intentional 6-cycle idle gap: starts = [0, 10], ends = [4, 14] (serial = 8 < 14)!
        // At `S = 1`, `stages[1] = 10 / II < 1` requires `II >= 11` AND modulo non-overlap requires `14 - 0 <= II` -> `II = 14.0`!
        const t0 = try ep.pipelineTimeUnits(0.0);
        const t4 = try ep.pipelineTimeUnits(4.0);
        const t10 = try ep.pipelineTimeUnits(10.0);
        const t14 = try ep.pipelineTimeUnits(14.0);

        var cfg = exactCfg();
        cfg.num_lanes = 1;
        cfg.min_stages = 1;
        cfg.max_stages = 1;
        cfg.ii_step = 1.0;
        cfg.max_ii = null;

        var rf_auto = try eg.extractPipelineForSchedule(Node, CF, a, &dag, &cf, &.{ t0, t10 }, &.{ t4, t14 }, &.{ 0, 0 }, &.{ 0, 1 }, cfg);
        defer rf_auto.deinit(a);
        try t.expect(rf_auto.is_exact and rf_auto.search_complete);
        try t.expectEqual(@as(usize, 1), rf_auto.points.len);
        try t.expectEqual(@as(f64, 14.0), rf_auto.points[0].metrics.ii);
        _ = try eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &rf_auto.points[0], cfg);

        // Also test a `d = 1` back-edge whose delay pushes required `II` past both `serial` and `iter_lat` (`II = 24.0`):
        var cfg_back = cfg;
        cfg_back.loop_deps = &.{.{ .producer = 1, .consumer = 0, .distance = 1, .extra_latency = 10.0 }};
        var rf_back = try eg.extractPipelineForSchedule(Node, CF, a, &dag, &cf, &.{ t0, t10 }, &.{ t4, t14 }, &.{ 0, 0 }, &.{ 0, 1 }, cfg_back);
        defer rf_back.deinit(a);
        try t.expect(rf_back.is_exact and rf_back.search_complete);
        try t.expectEqual(@as(usize, 1), rf_back.points.len);
        try t.expectEqual(@as(f64, 24.0), rf_back.points[0].metrics.ii);
        _ = try eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &rf_back.points[0], cfg_back);
    }
}

test "G40 v3 audit regressions: [V2-B3] overflow-free u2560 ceiling & [V2-B4] exact u2560 budget pruning before pipelineTimeFloat" {
    const a = t.allocator;
    const cf = CF{};

    // [V2-B3.1] `starts = [maxInt(Time) - 5]` MUST fail cleanly with `error.InvalidCost` (ZERO SIGABRT overflow!).
    {
        var dag = try dagOf(a, &.{.{ .tag = 1, .d = 0.0, .lm = 0b01, .b = 0 }}, &.{0});
        defer dag.deinit(a);
        var cfg = exactCfg();
        cfg.num_lanes = 1;
        cfg.min_stages = 1;
        cfg.max_stages = 1;
        cfg.ii_step = 1.0;
        cfg.max_ii = null;
        const huge: Time = std.math.maxInt(Time) - 5;
        try t.expectError(
            error.InvalidCost,
            eg.extractPipelineForSchedule(Node, CF, a, &dag, &cf, &.{huge}, &.{huge}, &.{0}, &.{0}, cfg),
        );
    }

    // [V2-B3.2] `starts = [maxInt(Time) - 2, 0]`, `d = 10` back-edge MUST fail cleanly with `error.InvalidCost` (ZERO SIGABRT!).
    {
        var dag = try dagOf(a, &.{
            .{ .tag = 1, .d = 0.0, .lm = 0b01, .b = 0 },
            .{ .tag = 2, .d = 0.0, .lm = 0b01, .b = 0 },
        }, &.{1});
        defer dag.deinit(a);
        var cfg = exactCfg();
        cfg.num_lanes = 1;
        cfg.min_stages = 1;
        cfg.max_stages = 1;
        cfg.max_ii = null;
        cfg.loop_deps = &.{.{ .producer = 0, .consumer = 1, .distance = 10 }};
        const huge: Time = std.math.maxInt(Time) - 2;
        try t.expectError(
            error.InvalidCost,
            eg.extractPipelineForSchedule(Node, CF, a, &dag, &cf, &.{ huge, 0 }, &.{ huge, 0 }, &.{ 0, 0 }, &.{ 1, 0 }, cfg),
        );
    }

    // [V2-B4.1] `dur = 8e306` on lanes 0 & 1, `N = 20`, `ii_step = 8e306`, `latency_budget = 1.7e308`:
    //           `II = 8e306` yields valid finite `total_latency = 1.6e308 <= 1.7e308`;
    //           second candidate `II = 1.6e307` has `lb_total = 3.12e308 > floatMax(f64)` and MUST prune
    //           in exact `u2560` BEFORE `pipelineTimeFloat` instead of aborting with `error.InvalidCost`!
    {
        var dag = try dagOf(a, &.{
            .{ .tag = 1, .d = 8.0e306, .lm = 0b01, .b = 0 },
            .{ .tag = 2, .d = 8.0e306, .lm = 0b10, .b = 0 },
        }, &.{1});
        defer dag.deinit(a);
        var cfg = exactCfg();
        cfg.num_lanes = 2;
        cfg.min_stages = 1;
        cfg.max_stages = 1;
        cfg.num_iterations = 20;
        cfg.ii_step = 8.0e306;
        cfg.latency_budget = 1.7e308;

        var r = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag, &cf, cfg);
        defer r.deinit(a);
        try t.expect(r.is_exact and r.search_complete);
        try t.expectEqual(@as(usize, 1), r.points.len);
        try t.expectEqual(@as(f64, 8.0e306), r.points[0].metrics.ii);
        try t.expectEqual(@as(f64, 1.6e308), r.points[0].metrics.total_latency);
        _ = try eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &r.points[0], cfg);

        const t0: Time = 0;
        const td = try ep.pipelineTimeUnits(8.0e306);
        var rf = try eg.extractPipelineForSchedule(Node, CF, a, &dag, &cf, &.{ t0, t0 }, &.{ td, td }, &.{ 0, 1 }, &.{ 0, 1 }, cfg);
        defer rf.deinit(a);
        try t.expect(rf.is_exact and rf.search_complete);
        try t.expectEqual(@as(usize, 1), rf.points.len);
        try t.expectEqual(@as(f64, 8.0e306), rf.points[0].metrics.ii);
        try t.expectEqual(@as(f64, 1.6e308), rf.points[0].metrics.total_latency);
        _ = try eg.verifyPipelineScheduleStrict(Node, CF, a, &dag, &cf, &rf.points[0], cfg);
    }

    // [V2-B4.2] `dur = 1e308` on lane 0, `dur = 0.7e308` on lane 1 (finite `cost = 1.7e308`),
    //           `N = 1`, `ii_step = 1e308`, `max_ii = null`: `ceilMultiple(serial, step) = 2e308 > floatMax(f64)`
    //           MUST clamp cleanly and return the exact optimal finite schedule at `II = 1e308`!
    //           Also verify `dur = [1e308, 1e308]` (`cost = 2e308 > floatMax(f64)`) completes cleanly without aborting!
    {
        var dag_fin = try dagOf(a, &.{
            .{ .tag = 1, .d = 1.0e308, .lm = 0b01, .b = 0 },
            .{ .tag = 2, .d = 0.7e308, .lm = 0b10, .b = 0 },
        }, &.{1});
        defer dag_fin.deinit(a);
        var cfg = exactCfg();
        cfg.num_lanes = 2;
        cfg.min_stages = 1;
        cfg.max_stages = 1;
        cfg.num_iterations = 1;
        cfg.ii_step = 1.0e308;
        cfg.max_ii = null;

        var r_fin = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag_fin, &cf, cfg);
        defer r_fin.deinit(a);
        try t.expect(r_fin.is_exact and r_fin.search_complete);
        try t.expectEqual(@as(usize, 1), r_fin.points.len);
        try t.expectEqual(@as(f64, 1.0e308), r_fin.points[0].metrics.ii);
        try t.expectEqual(@as(f64, 1.0e308), r_fin.points[0].metrics.total_latency);
        _ = try eg.verifyPipelineScheduleStrict(Node, CF, a, &dag_fin, &cf, &r_fin.points[0], cfg);

        var dag_ovf = try dagOf(a, &.{
            .{ .tag = 1, .d = 1.0e308, .lm = 0b01, .b = 0 },
            .{ .tag = 2, .d = 1.0e308, .lm = 0b10, .b = 0 },
        }, &.{1});
        defer dag_ovf.deinit(a);
        var r_ovf = try eg.extractPipelineParetoOptimal(Node, CF, a, &dag_ovf, &cf, cfg);
        defer r_ovf.deinit(a);
        try t.expectEqual(@as(usize, 0), r_ovf.points.len);
    }
}
