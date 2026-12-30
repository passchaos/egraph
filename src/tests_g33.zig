//! G33 regression, f64 boundary, independent E-Graph x Schedule brute-force oracle,
//! fail-closed negative controls, and exhaustive OOM tests.
const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang = @import("language.zig");
const NoAnalysis = @import("analysis.zig").NoAnalysis;
const EGraph = @import("egraph.zig").EGraph;
const hw_sched = @import("extract_schedule.zig");
const hybrid = @import("extract_hybrid.zig");

const F64Node = struct {
    tag: u32,
    d: f64 = 1.0,
    b: u64 = 0,
    sb: u64 = 0,
    r: u32 = 0,
    sr: u32 = 0,
    mask: u8 = 0b11,
    req_alias: bool = false,
    kids: lang.SmallIds(4) = .{},

    pub fn children(self: *const @This()) []const Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.kids.sliceMut();
    }
};

const F64CF = struct {
    pub const Cost = f64;
    pub fn nodeCost(_: *const @This(), n: *const F64Node) f64 {
        return n.d;
    }
    pub fn outputBytes(_: *const @This(), n: *const F64Node) u64 {
        return n.b;
    }
    pub fn scratchBytes(_: *const @This(), n: *const F64Node) u64 {
        return n.sb;
    }
    pub fn outputRegs(_: *const @This(), n: *const F64Node) u32 {
        return n.r;
    }
    pub fn scratchRegs(_: *const @This(), n: *const F64Node) u32 {
        return n.sr;
    }
    pub fn streamMask(_: *const @This(), n: *const F64Node) u8 {
        return n.mask;
    }
    pub fn requiresAlias(_: *const @This(), n: *const F64Node) bool {
        return n.req_alias;
    }
};

fn mkF64Dag(allocator: Allocator, nodes: []const F64Node, roots: []const u32) !lang.DagExpr(F64Node) {
    var d = lang.DagExpr(F64Node){};
    errdefer d.deinit(allocator);
    try d.nodes.appendSlice(allocator, nodes);
    for (roots) |r| try d.roots.append(allocator, Id.fromIndex(r));
    return d;
}

test "G33 f64 boundary 1: extreme dynamic-range reordering falls back cleanly to verified baseline" {
    const alloc = testing.allocator;
    const cf = F64CF{};

    const pairs = [_][2]f64{
        .{ 0.3, 1e13 },
        .{ 1.007, 1e14 },
        .{ 1e-6, 1e12 },
        .{ 1.0, 1e16 },
    };

    for (pairs) |pair| {
        const small = pair[0];
        const big = pair[1];
        var dag = try mkF64Dag(alloc, &.{
            .{ .tag = 0, .d = small, .mask = 0b01 },
            .{ .tag = 1, .d = big, .mask = 0b01 },
        }, &.{ 0, 1 });
        defer dag.deinit(alloc);

        // Baseline schedules `small` at t=0 and `big` second (valid in IEEE-754 f64).
        const bs = [_]f64{ 0.0, small };
        const bf = [_]f64{ small, small + big };
        const bl = [_]u8{ 0, 0 };

        const bver = try hw_sched.verifyDagScheduleStrict(F64Node, F64CF, alloc, &cf, &dag, &bs, &bf, &bl, 1);

        var ref = try hw_sched.refineDagHardwareSchedule(
            F64Node,
            F64CF,
            alloc,
            &dag,
            &cf,
            &bs,
            &bf,
            &bl,
            .{ .num_streams = 1, .max_states = 0 },
        );
        defer ref.deinit(alloc);

        // Must NOT abort with InvalidSchedule; retains verified baseline with honest non-exact flags!
        try testing.expect(ref.kept_incumbent and !ref.improved);
        try testing.expect(!ref.is_exact and !ref.search_complete);
        try testing.expect(ref.witness_validated);
        try testing.expectEqual(bver.metrics.makespan, ref.refined_metrics.makespan);

        // Also verify `refineHybridHwSchedule` falls back cleanly with `fixed_dag_exact = false`.
        const pt_dag = try mkF64Dag(alloc, dag.nodes.items, &.{ 0, 1 });
        const pt_sched = try alloc.dupe(hybrid.HybridHwOp, &.{
            .{ .node_idx = 0, .stream = 0, .start_time = bs[0], .end_time = bf[0] },
            .{ .node_idx = 1, .stream = 0, .start_time = bs[1], .end_time = bf[1] },
        });
        var pt = hybrid.HybridHwParetoPoint(F64Node){
            .dag = pt_dag,
            .schedule = pt_sched,
            .cost = small + big,
            .peak_bytes = 0,
            .makespan = bf[1],
        };
        defer pt.deinit(alloc);

        var href = try hybrid.refineHybridHwSchedule(F64Node, F64CF, alloc, &pt, &cf, .{
            .num_streams = 1,
            .max_states = 0,
        });
        defer href.deinit(alloc);
        try testing.expect(href.kept_incumbent and !href.improved);
        try testing.expect(!href.fixed_dag_exact and !href.is_exact and !href.search_complete);
        try testing.expect(href.witness_validated);
    }

    // On 2 lanes (`small` on S1, `big` on S0), refinement can overlap both at t=0 cleanly!
    {
        var dag = try mkF64Dag(alloc, &.{
            .{ .tag = 0, .d = 1.007, .mask = 0b10 },
            .{ .tag = 1, .d = 1e14, .mask = 0b01 },
        }, &.{ 0, 1 });
        defer dag.deinit(alloc);
        var ref = try hw_sched.refineDagHardwareSchedule(
            F64Node,
            F64CF,
            alloc,
            &dag,
            &cf,
            &.{ 0.0, 1.007 },
            &.{ 1.007, 1.007 + 1e14 },
            &.{ 1, 0 },
            .{ .num_streams = 2, .max_states = 0 },
        );
        defer ref.deinit(alloc);
        try testing.expect(ref.improved and !ref.kept_incumbent and ref.witness_validated);
        try testing.expectEqual(@as(f64, 1e14), ref.refined_metrics.makespan);
    }
}

test "G33 f64 boundary 2: sub-1e-12 duration tie precision improves strictly with exact optimality" {
    const alloc = testing.allocator;
    const cf = F64CF{};

    for ([_]f64{ 1e-12, 1e-15, 1e-100, 1e-300 }) |d| {
        var dag = try mkF64Dag(alloc, &.{
            .{ .tag = 0, .d = d, .mask = 0b01 },
            .{ .tag = 1, .d = d, .mask = 0b10 },
        }, &.{ 0, 1 });
        defer dag.deinit(alloc);

        var ref = try hw_sched.refineDagHardwareSchedule(
            F64Node,
            F64CF,
            alloc,
            &dag,
            &cf,
            &.{ 0.0, d },
            &.{ d, d + d },
            &.{ 0, 1 },
            .{ .num_streams = 2, .max_states = 0 },
        );
        defer ref.deinit(alloc);
        try testing.expect(ref.improved and !ref.kept_incumbent);
        try testing.expect(ref.is_exact and ref.search_complete and !ref.hit_limit);
        try testing.expectEqual(d, ref.refined_metrics.makespan);
    }

    // Sub-1e-12 makespan budget check must also reject over-budget inputs cleanly.
    {
        const d: f64 = 1e-15;
        var dag = try mkF64Dag(alloc, &.{
            .{ .tag = 0, .d = d, .mask = 0b01 },
            .{ .tag = 1, .d = d, .mask = 0b10 },
        }, &.{ 0, 1 });
        defer dag.deinit(alloc);
        try testing.expectError(
            error.InfeasibleBudget,
            hw_sched.refineDagHardwareSchedule(
                F64Node,
                F64CF,
                alloc,
                &dag,
                &cf,
                &.{ 0.0, d },
                &.{ d, d + d },
                &.{ 0, 1 },
                .{ .num_streams = 2, .makespan_budget = 1.5e-15, .max_states = 0 },
            ),
        );
    }
}

test "G33 f64 boundary 3: legacy verifyHardwareSchedule rejects cost=+Inf and f64 rounding distortion" {
    const alloc = testing.allocator;
    const cf = F64CF{};

    // 1. cost = +Inf (2 * 1e308) must return error.InvalidCost!
    {
        var dag = try mkF64Dag(alloc, &.{
            .{ .tag = 0, .d = 1e308, .mask = 0b01 },
            .{ .tag = 1, .d = 1e308, .mask = 0b10 },
        }, &.{ 0, 1 });
        defer dag.deinit(alloc);
        try testing.expectError(
            error.InvalidCost,
            hw_sched.verifyHardwareSchedule(F64Node, F64CF, alloc, &cf, &dag, &.{ 0.0, 0.0 }, &.{ 1e308, 1e308 }, &.{ 0, 1 }, &.{ null, null }, 2),
        );
    }

    // 2. st = 2^52, d = 1.4 -> st + d = 2^52 + 1.0 (-28.6% distortion) must return error.InvalidSchedule!
    {
        const st: f64 = @floatFromInt(@as(u64, 1) << 52);
        const d: f64 = 1.4;
        var dag = try mkF64Dag(alloc, &.{.{ .tag = 0, .d = d, .mask = 0b01 }}, &.{0});
        defer dag.deinit(alloc);
        try testing.expectError(
            error.InvalidSchedule,
            hw_sched.verifyHardwareSchedule(F64Node, F64CF, alloc, &cf, &dag, &.{st}, &.{st + d}, &.{0}, &.{null}, 1),
        );
    }

    // 3. st = 1e14, d = 1.007 -> st + d = 1e14 + 1.0 (-0.7% distortion) must return error.InvalidSchedule!
    {
        const st: f64 = 1e14;
        const d: f64 = 1.007;
        var dag = try mkF64Dag(alloc, &.{.{ .tag = 0, .d = d, .mask = 0b01 }}, &.{0});
        defer dag.deinit(alloc);
        try testing.expectError(
            error.InvalidSchedule,
            hw_sched.verifyHardwareSchedule(F64Node, F64CF, alloc, &cf, &dag, &.{st}, &.{st + d}, &.{0}, &.{null}, 1),
        );
    }

    // 4. Legitimate representable schedule at st = 1e12, d = 1.0 passes cleanly.
    {
        var dag = try mkF64Dag(alloc, &.{.{ .tag = 0, .d = 1.0, .mask = 0b01 }}, &.{0});
        defer dag.deinit(alloc);
        const m = try hw_sched.verifyHardwareSchedule(F64Node, F64CF, alloc, &cf, &dag, &.{1e12}, &.{1e12 + 1.0}, &.{0}, &.{null}, 1);
        try testing.expectEqual(@as(f64, 1e12 + 1.0), m.makespan);
    }
}

test "G33 co-selection: fused single-stream vs parallelizable 2-stream pair unlocks overlap and Pareto frontier" {
    const alloc = testing.allocator;
    const cf = F64CF{};

    var g = EGraph(F64Node, NoAnalysis).init(alloc);
    defer g.deinit();

    // Shared input leaf: zero-duration, 0B (models already-resident tensor).
    const inp = try g.add(.{ .tag = 0, .d = 0.0, .b = 0, .sb = 0, .r = 0, .sr = 0, .mask = 0b11 });
    // Choice 1 (incumbent): fused single-stream kernel (dur=9, scratch=3B).
    const fused = try g.add(.{ .tag = 1, .d = 9.0, .b = 0, .sb = 3, .r = 1, .sr = 0, .mask = 0b01, .kids = lang.SmallIds(4).init(&.{inp}) });
    // Choice 2 (alternative): parallelizable 2-stream pair (dur=4+4 across S0/S1, concurrent peak=6B) + 0-dur join.
    const part_a = try g.add(.{ .tag = 2, .d = 4.0, .b = 2, .sb = 1, .r = 1, .sr = 0, .mask = 0b01, .kids = lang.SmallIds(4).init(&.{inp}) });
    const part_b = try g.add(.{ .tag = 3, .d = 4.0, .b = 2, .sb = 1, .r = 1, .sr = 0, .mask = 0b10, .kids = lang.SmallIds(4).init(&.{inp}) });
    const split = try g.add(.{ .tag = 4, .d = 0.0, .b = 0, .sb = 0, .r = 0, .sr = 0, .mask = 0b11, .kids = lang.SmallIds(4).init(&.{ part_a, part_b }) });
    _ = try g.union_(fused, split);
    _ = try g.rebuild();

    // Build explicit `fused` baseline point (mk=9, peak=3B).
    var base_dag = lang.DagExpr(F64Node){};
    try base_dag.nodes.append(alloc, .{ .tag = 0, .d = 0.0, .b = 0, .sb = 0, .r = 0, .sr = 0, .mask = 0b11 });
    try base_dag.nodes.append(alloc, .{ .tag = 1, .d = 9.0, .b = 0, .sb = 3, .r = 1, .sr = 0, .mask = 0b01, .kids = lang.SmallIds(4).init(&.{Id.fromIndex(0)}) });
    try base_dag.roots.append(alloc, Id.fromIndex(1));
    const base_sched = try alloc.dupe(hybrid.HybridHwOp, &.{
        .{ .node_idx = 0, .stream = 0, .start_time = 0.0, .end_time = 0.0 },
        .{ .node_idx = 1, .stream = 0, .start_time = 0.0, .end_time = 9.0 },
    });
    var baseline = hybrid.HybridHwParetoPoint(F64Node){
        .dag = base_dag,
        .schedule = base_sched,
        .cost = 9.0,
        .peak_bytes = 3,
        .makespan = 9.0,
    };
    defer baseline.deinit(alloc);

    // G32 single-DAG refinement cannot switch e-class choice -> stays at mk=9.
    var g32 = try hybrid.refineHybridHwSchedule(F64Node, F64CF, alloc, &baseline, &cf, .{
        .num_streams = 2,
        .memory_budget = 16,
        .cap_to_incumbent_peaks = false,
        .max_states = 0,
    });
    defer g32.deinit(alloc);
    try testing.expectEqual(@as(f64, 9.0), g32.refined_metrics.makespan);
    try testing.expect(g32.kept_incumbent and !g32.improved);
    try testing.expect(!g32.is_exact and !g32.search_complete and g32.fixed_dag_exact);

    // G33 co-selection under budget 16B: unlocks mk=4 (peak=6B) AND retains mk=9 (peak=3B) on Pareto frontier!
    var co = try hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, &.{fused}, &baseline, &cf, .{
        .num_streams = 2,
        .memory_budget = 16,
        .max_choice_classes = 0,
        .max_candidates = 0,
        .max_states_per_candidate = 0,
        .max_frontier_points = 0,
    });
    defer co.deinit(alloc);

    try testing.expect(co.is_exact and co.search_complete and !co.hit_limit);
    try testing.expect(co.improved and co.improved_over_g32 and co.switched_choice and !co.kept_incumbent);
    try testing.expect(co.witness_validated);
    try testing.expectEqual(@as(usize, 2), co.candidates_evaluated);
    try testing.expectEqual(@as(usize, 2), co.points.len);
    try testing.expectEqual(@as(f64, 4.0), co.best_metrics.makespan);
    try testing.expectEqual(@as(u64, 6), co.best_metrics.peak_bytes);
    try testing.expectEqual(@as(f64, 9.0), co.points[1].metrics.makespan);
    try testing.expectEqual(@as(u64, 3), co.points[1].metrics.peak_bytes);
    for (co.points) |*pt| {
        try hybrid.verifyDagEGraphEquivalence(F64Node, NoAnalysis, alloc, &g, &.{fused}, &pt.point.dag);
    }

    // Under tight budget 4B: `split` (6B) is infeasible; G33 keeps `fused` (mk=9, 3B) AND certifies exactness!
    var tight = try hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, &.{fused}, &baseline, &cf, .{
        .num_streams = 2,
        .memory_budget = 4,
        .max_choice_classes = 0,
        .max_candidates = 0,
        .max_states_per_candidate = 0,
        .max_frontier_points = 0,
    });
    defer tight.deinit(alloc);
    try testing.expect(tight.is_exact and tight.search_complete and !tight.hit_limit);
    try testing.expect(tight.kept_incumbent and !tight.improved_over_g32 and !tight.switched_choice);
    try testing.expectEqual(@as(f64, 9.0), tight.best_metrics.makespan);
    try testing.expectEqual(@as(u64, 3), tight.best_metrics.peak_bytes);

    // Under cap_to_incumbent_peaks=true with memory_budget=16B: cap tightens to 3B, keeping fused,
    // and honestly reports is_exact=false because faster schedules exist inside memory_budget=16B!
    var capped = try hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, &.{fused}, &baseline, &cf, .{
        .num_streams = 2,
        .memory_budget = 16,
        .cap_to_incumbent_peaks = true,
        .max_choice_classes = 0,
        .max_candidates = 0,
        .max_states_per_candidate = 0,
        .max_frontier_points = 0,
    });
    defer capped.deinit(alloc);
    try testing.expect(capped.kept_incumbent and !capped.improved_over_g32 and !capped.switched_choice);
    try testing.expect(!capped.is_exact and !capped.search_complete and capped.witness_validated);
    try testing.expectEqual(@as(f64, 9.0), capped.best_metrics.makespan);
    try testing.expectEqual(@as(u64, 3), capped.best_metrics.peak_bytes);
}

// ============================================================================
// Independent Handwritten Brute-Force E-Graph x Hardware-Schedule Oracle
// (Zero calls to production schedulers, verifiers, or co-selection code!)
// ============================================================================

const OracleMetrics = struct {
    makespan: u32,
    cost: u32,
    peak_bytes: u64,
    peak_regs: u32,
    peak_vals: u32,

    fn better(a: OracleMetrics, b: OracleMetrics) bool {
        if (a.makespan != b.makespan) return a.makespan < b.makespan;
        if (a.cost != b.cost) return a.cost < b.cost;
        if (a.peak_bytes != b.peak_bytes) return a.peak_bytes < b.peak_bytes;
        if (a.peak_regs != b.peak_regs) return a.peak_regs < b.peak_regs;
        return a.peak_vals < b.peak_vals;
    }
};

const OracleDagNode = struct {
    d: u16,
    b: u64,
    sb: u64,
    r: u32,
    sr: u32,
    mask: u8,
    kids: [4]u8 = .{0} ** 4,
    klen: u8 = 0,
};

const OracleSchedState = struct {
    now: u32 = 0,
    cost: u32 = 0,
    status: [10]u8 = .{0} ** 10,
    end: [10]u32 = .{0} ** 10,
    lane: [10]u8 = .{0} ** 10,
    uses: [10]u8 = .{0} ** 10,
    bytes: u64 = 0,
    regs: u32 = 0,
    vals: u32 = 0,
    pb: u64 = 0,
    pr: u32 = 0,
    pv: u32 = 0,
};

const IndependentDagSchedOracle = struct {
    ns: []const OracleDagNode,
    roots: [10]bool,
    k: usize,
    mb: u64,
    rb: u32,
    vb: u32,
    best: ?OracleMetrics = null,

    fn finish(self: *const @This(), s: *OracleSchedState, u: usize) void {
        s.status[u] = 2;
        s.bytes -= self.ns[u].sb;
        s.regs -= self.ns[u].sr;
        const ch = self.ns[u].kids[0..self.ns[u].klen];
        for (ch, 0..) |c, j| {
            if (std.mem.indexOfScalar(u8, ch[0..j], c) != null) continue;
            s.uses[c] -= 1;
            if (s.uses[c] == 0 and !self.roots[c]) {
                s.bytes -= self.ns[c].b;
                s.regs -= self.ns[c].r;
                s.vals -= 1;
            }
        }
        if (s.uses[u] == 0 and !self.roots[u]) {
            s.bytes -= self.ns[u].b;
            s.regs -= self.ns[u].r;
            s.vals -= 1;
        }
    }

    fn visit(self: *@This(), s: OracleSchedState) void {
        if (self.best) |b| {
            if (s.now > b.makespan) return;
        }
        var done = true;
        for (0..self.ns.len) |u| {
            if (s.status[u] != 2) done = false;
        }
        if (done) {
            const m = OracleMetrics{
                .makespan = s.now,
                .cost = s.cost,
                .peak_bytes = s.pb,
                .peak_regs = s.pr,
                .peak_vals = s.pv,
            };
            if (self.best == null or OracleMetrics.better(m, self.best.?)) {
                self.best = m;
            }
            return;
        }

        // Branch A: launch any ready node on any allowed free lane.
        for (self.ns, 0..) |nd, u| {
            if (s.status[u] != 0) continue;
            var ready = true;
            for (nd.kids[0..nd.klen]) |c| {
                if (s.status[c] != 2) ready = false;
            }
            if (!ready) continue;
            for (0..self.k) |lane| {
                if ((nd.mask & (@as(u8, 1) << @intCast(lane))) == 0) continue;
                var busy = false;
                for (0..self.ns.len) |v| {
                    if (s.status[v] == 1 and s.lane[v] == lane) busy = true;
                }
                if (busy) continue;
                var next = s;
                next.bytes += nd.b + nd.sb;
                next.regs += nd.r + nd.sr;
                next.vals += 1;
                if (next.bytes > self.mb or next.regs > self.rb or next.vals > self.vb) continue;
                next.pb = @max(next.pb, next.bytes);
                next.pr = @max(next.pr, next.regs);
                next.pv = @max(next.pv, next.vals);
                next.cost += nd.d;
                next.status[u] = 1;
                next.lane[u] = @intCast(lane);
                next.end[u] = s.now + nd.d;
                if (nd.d == 0) self.finish(&next, u);
                self.visit(next);
            }
        }

        // Branch B: advance time to earliest running finish (deliberate idling supported).
        var next_ev: ?u32 = null;
        for (0..self.ns.len) |u| {
            if (s.status[u] == 1) {
                next_ev = if (next_ev) |et| @min(et, s.end[u]) else s.end[u];
            }
        }
        if (next_ev) |et| {
            var next = s;
            next.now = et;
            for (0..self.ns.len) |u| {
                if (next.status[u] == 1 and next.end[u] == et) self.finish(&next, u);
            }
            self.visit(next);
        }
    }

    fn solve(self: *@This()) ?OracleMetrics {
        var s = OracleSchedState{};
        for (self.ns) |nd| {
            const ch = nd.kids[0..nd.klen];
            for (ch, 0..) |c, j| {
                if (std.mem.indexOfScalar(u8, ch[0..j], c) == null) s.uses[c] += 1;
            }
        }
        self.visit(s);
        return self.best;
    }
};

fn solveIndependentEGraphCoOracle(
    egraph: *const EGraph(F64Node, NoAnalysis),
    roots: []const Id,
    k: usize,
    mb: u64,
    rb: u32,
    vb: u32,
) ?OracleMetrics {
    // Collect reachable canonical e-classes via simple fixed-buffer BFS (<= 10 classes).
    var cls_ids: [10]Id = undefined;
    var num_cls: usize = 0;
    var root_ci: [4]u8 = undefined;

    const findOrAdd = struct {
        fn run(ids: *[10]Id, cnt: *usize, cid: Id) u8 {
            for (0..cnt.*) |i| {
                if (ids[i] == cid) return @intCast(i);
            }
            const idx: u8 = @intCast(cnt.*);
            ids[cnt.*] = cid;
            cnt.* += 1;
            return idx;
        }
    }.run;

    for (roots, 0..) |r, ri| {
        root_ci[ri] = findOrAdd(&cls_ids, &num_cls, egraph.find(r));
    }
    var head: usize = 0;
    while (head < num_cls) : (head += 1) {
        const cls = egraph.getClass(cls_ids[head]);
        for (cls.nodes.items) |*nd| {
            for (nd.children()) |ch| {
                _ = findOrAdd(&cls_ids, &num_cls, egraph.find(ch));
            }
        }
    }

    const EnumCtx = struct {
        eg: *const EGraph(F64Node, NoAnalysis),
        cls_ids: []const Id,
        roots: []const u8,
        k: usize,
        mb: u64,
        rb: u32,
        vb: u32,
        chosen: [10]i16 = .{-1} ** 10,
        best: ?OracleMetrics = null,

        fn findClassIdx(self: *const @This(), cid: Id) u8 {
            for (self.cls_ids, 0..) |id, i| {
                if (id == cid) return @intCast(i);
            }
            unreachable;
        }

        fn evalChoice(self: *@This()) void {
            // Find active reachable classes from `roots` under `self.chosen`, checking acyclicity.
            var active: [10]bool = .{false} ** 10;
            var stack: [10]u8 = undefined;
            var sp: usize = 0;
            for (self.roots) |r| {
                if (!active[r]) {
                    active[r] = true;
                    stack[sp] = r;
                    sp += 1;
                }
            }
            while (sp > 0) {
                sp -= 1;
                const c = stack[sp];
                const ni: usize = @intCast(self.chosen[c]);
                const nd = &self.eg.getClass(self.cls_ids[c]).nodes.items[ni];
                for (nd.children()) |ch| {
                    const v = self.findClassIdx(self.eg.find(ch));
                    if (!active[v]) {
                        active[v] = true;
                        stack[sp] = v;
                        sp += 1;
                    }
                }
            }

            // Build compact DAG and verify acyclicity by brute-force DFS colors (0=white, 1=gray, 2=black).
            var color: [10]u8 = .{0} ** 10;
            const Cyc = struct {
                fn hasCycle(ctx: *const @This(), ectx: anytype, col: *[10]u8, u: u8) bool {
                    _ = ctx;
                    col[u] = 1;
                    const ni: usize = @intCast(ectx.chosen[u]);
                    const nd = &ectx.eg.getClass(ectx.cls_ids[u]).nodes.items[ni];
                    for (nd.children()) |ch| {
                        const v = ectx.findClassIdx(ectx.eg.find(ch));
                        if (col[v] == 1) return true;
                        if (col[v] == 0 and hasCycle(&.{}, ectx, col, v)) return true;
                    }
                    col[u] = 2;
                    return false;
                }
            };
            for (0..self.cls_ids.len) |c| {
                if (active[c] and color[c] == 0) {
                    if (Cyc.hasCycle(&.{}, self, &color, @intCast(c))) return;
                }
            }

            var map: [10]u8 = .{255} ** 10;
            var dnodes: [10]OracleDagNode = undefined;
            var dlen: usize = 0;
            for (0..self.cls_ids.len) |c| {
                if (active[c]) {
                    map[c] = @intCast(dlen);
                    dlen += 1;
                }
            }
            const lane_mask: u8 = @intCast((@as(u16, 1) << @intCast(self.k)) - 1);
            for (0..self.cls_ids.len) |c| {
                if (!active[c]) continue;
                const ni: usize = @intCast(self.chosen[c]);
                const nd = &self.eg.getClass(self.cls_ids[c]).nodes.items[ni];
                if (nd.req_alias or (nd.mask & lane_mask) == 0) return;
                var od = OracleDagNode{
                    .d = @intFromFloat(nd.d),
                    .b = nd.b,
                    .sb = nd.sb,
                    .r = nd.r,
                    .sr = nd.sr,
                    .mask = nd.mask & lane_mask,
                    .klen = @intCast(nd.children().len),
                };
                for (nd.children(), 0..) |ch, chi| {
                    od.kids[chi] = map[self.findClassIdx(self.eg.find(ch))];
                }
                dnodes[map[c]] = od;
            }
            var d_roots: [10]bool = .{false} ** 10;
            for (self.roots) |r| d_roots[map[r]] = true;

            var soracle = IndependentDagSchedOracle{
                .ns = dnodes[0..dlen],
                .roots = d_roots,
                .k = self.k,
                .mb = self.mb,
                .rb = self.rb,
                .vb = self.vb,
            };
            if (soracle.solve()) |m| {
                if (self.best == null or OracleMetrics.better(m, self.best.?)) {
                    self.best = m;
                }
            }
        }

        fn go(self: *@This(), c: usize) void {
            if (c == self.cls_ids.len) {
                self.evalChoice();
                return;
            }
            const cls = self.eg.getClass(self.cls_ids[c]);
            for (0..cls.nodes.items.len) |ni| {
                self.chosen[c] = @intCast(ni);
                self.go(c + 1);
            }
            self.chosen[c] = -1;
        }
    };

    var ectx = EnumCtx{
        .eg = egraph,
        .cls_ids = cls_ids[0..num_cls],
        .roots = root_ci[0..roots.len],
        .k = k,
        .mb = mb,
        .rb = rb,
        .vb = vb,
    };
    ectx.go(0);
    return ectx.best;
}

test "G33 independent brute-force E-Graph x Schedule Co-Extraction Oracle (72 diverse multi-choice e-graphs)" {
    const alloc = testing.allocator;
    const cf = F64CF{};
    var prng = std.Random.DefaultPrng.init(0x6733_0a0c_1e55_7711);
    const rand = prng.random();

    var exact_matches: usize = 0;
    var strict_co_wins: usize = 0;

    for (0..72) |case_idx| {
        var g = EGraph(F64Node, NoAnalysis).init(alloc);
        defer g.deinit();

        const k: u8 = if (case_idx % 9 == 0) 1 else 2;
        const allow_zero = (case_idx >= 24);
        const add_cycle = (case_idx % 4 == 0);
        const two_roots = (case_idx % 5 == 0);
        const dup_roots = (case_idx % 12 == 11);

        var tag: u32 = 1;
        const randNode = struct {
            fn mk(r: std.Random, t: *u32, zero_ok: bool, streams: u8, kids: []const Id) F64Node {
                t.* += 1;
                const d_u8: u8 = if (zero_ok) r.uintLessThan(u8, 4) else 1 + r.uintLessThan(u8, 3);
                const m: u8 = if (streams == 1) 0b01 else (1 + r.uintLessThan(u8, 3));
                return .{
                    .tag = t.*,
                    .d = @floatFromInt(d_u8),
                    .b = 1 + r.uintLessThan(u64, 4),
                    .sb = r.uintLessThan(u64, 4),
                    .r = 1 + r.uintLessThan(u32, 3),
                    .sr = r.uintLessThan(u32, 3),
                    .mask = m,
                    .kids = lang.SmallIds(4).init(kids),
                };
            }
        }.mk;

        // Build layered multi-choice e-graph: 2 base leaves (c0, c1) + mid classes (c2, c3) + root (c4) [+ second root c5].
        const c0 = try g.add(randNode(rand, &tag, allow_zero, k, &.{}));
        const c1 = try g.add(randNode(rand, &tag, allow_zero, k, &.{}));
        // Add alternative leaf in c0 (Pareto/stream diversity!).
        const c0_alt = try g.add(randNode(rand, &tag, allow_zero, k, &.{}));
        _ = try g.union_(c0, c0_alt);

        const c2 = try g.add(randNode(rand, &tag, allow_zero, k, &.{c0}));
        // Alternative implementation for c2 (possibly using c1 or duplicate operand c0, c0).
        const c2_alt = try g.add(if (case_idx % 3 == 0)
            randNode(rand, &tag, allow_zero, k, &.{ c0, c0 })
        else
            randNode(rand, &tag, allow_zero, k, &.{c1}));
        _ = try g.union_(c2, c2_alt);

        const c3 = try g.add(randNode(rand, &tag, allow_zero, k, &.{c1}));
        // Nested alternative branch for c3 (introduces extra class c_extra only on alt branch!).
        if (case_idx % 2 == 0) {
            const c_extra = try g.add(randNode(rand, &tag, allow_zero, k, &.{c0}));
            const c_extra_alt = try g.add(randNode(rand, &tag, allow_zero, k, &.{c1}));
            _ = try g.union_(c_extra, c_extra_alt);
            const c3_alt = try g.add(randNode(rand, &tag, allow_zero, k, &.{c_extra}));
            _ = try g.union_(c3, c3_alt);
        } else {
            const c3_alt = try g.add(randNode(rand, &tag, allow_zero, k, &.{ c0, c1 }));
            _ = try g.union_(c3, c3_alt);
        }

        // Root class c4: fused single-child choice vs parallelizable 2-child join choice!
        const c4_fused = try g.add(.{
            .tag = blk: {
                tag += 1;
                break :blk tag;
            },
            .d = @floatFromInt(3 + rand.uintLessThan(u8, 4)),
            .b = 1 + rand.uintLessThan(u64, 3),
            .sb = rand.uintLessThan(u64, 3),
            .r = 1 + rand.uintLessThan(u32, 2),
            .sr = rand.uintLessThan(u32, 2),
            .mask = 0b01,
            .kids = lang.SmallIds(4).init(&.{c0}),
        });
        const c4_split = try g.add(randNode(rand, &tag, allow_zero, k, &.{ c2, c3 }));
        _ = try g.union_(c4_fused, c4_split);

        // Optional cyclic union back-edge (self-loop or 2-cycle) to ensure cyclic e-graphs stay exact!
        if (add_cycle) {
            const cyc_self = try g.add(randNode(rand, &tag, allow_zero, k, &.{c4_fused}));
            _ = try g.union_(c4_fused, cyc_self);
            const cyc_back = try g.add(randNode(rand, &tag, allow_zero, k, &.{c4_fused}));
            _ = try g.union_(c2, cyc_back);
        }

        var root_buf: [2]Id = undefined;
        var root_len: usize = 1;
        root_buf[0] = c4_fused;
        if (two_roots) {
            root_buf[1] = if (dup_roots) c4_split else c3;
            root_len = 2;
        }
        _ = try g.rebuild();
        const roots = root_buf[0..root_len];

        // Build a valid serial baseline DAG directly from `c0 -> c4_fused` [+ `c1 -> c3` if two distinct roots].
        var bdag = lang.DagExpr(F64Node){};
        defer bdag.deinit(alloc);
        const c0_node = g.getClass(g.find(c0)).nodes.items[0];
        try bdag.nodes.append(alloc, .{
            .tag = c0_node.tag,
            .d = c0_node.d,
            .b = c0_node.b,
            .sb = c0_node.sb,
            .r = c0_node.r,
            .sr = c0_node.sr,
            .mask = c0_node.mask,
        });
        const c4_canon_cls = g.getClass(g.find(c4_fused));
        var fused_nd: ?F64Node = null;
        for (c4_canon_cls.nodes.items) |nd| {
            if (nd.children().len == 1 and g.find(nd.children()[0]) == g.find(c0)) {
                fused_nd = nd;
                break;
            }
        }
        var fnode = fused_nd.?;
        fnode.kids = lang.SmallIds(4).init(&.{Id.fromIndex(0)});
        try bdag.nodes.append(alloc, fnode);
        try bdag.roots.append(alloc, Id.fromIndex(1));

        if (two_roots) {
            if (dup_roots) {
                try bdag.roots.append(alloc, Id.fromIndex(1));
            } else {
                const c1_node = g.getClass(g.find(c1)).nodes.items[0];
                const idx_c1: u32 = @intCast(bdag.nodes.items.len);
                try bdag.nodes.append(alloc, .{
                    .tag = c1_node.tag,
                    .d = c1_node.d,
                    .b = c1_node.b,
                    .sb = c1_node.sb,
                    .r = c1_node.r,
                    .sr = c1_node.sr,
                    .mask = c1_node.mask,
                });
                const c3_cls = g.getClass(g.find(c3));
                var c3_nd: ?F64Node = null;
                for (c3_cls.nodes.items) |nd| {
                    if (nd.children().len == 1 and g.find(nd.children()[0]) == g.find(c1)) {
                        c3_nd = nd;
                        break;
                    }
                }
                var nd3 = c3_nd.?;
                nd3.kids = lang.SmallIds(4).init(&.{Id.fromIndex(idx_c1)});
                const idx_c3: u32 = @intCast(bdag.nodes.items.len);
                try bdag.nodes.append(alloc, nd3);
                try bdag.roots.append(alloc, Id.fromIndex(idx_c3));
            }
        }

        const bn = bdag.nodes.items.len;
        const bsched = try alloc.alloc(hybrid.HybridHwOp, bn);
        defer alloc.free(bsched);
        var b_s = try alloc.alloc(f64, bn);
        defer alloc.free(b_s);
        var b_f = try alloc.alloc(f64, bn);
        defer alloc.free(b_f);
        var b_l = try alloc.alloc(u8, bn);
        defer alloc.free(b_l);
        var t_cur: f64 = 0.0;
        for (bdag.nodes.items, 0..) |nd, u| {
            const lane: u8 = @intCast(@ctz(nd.mask));
            b_s[u] = t_cur;
            b_f[u] = t_cur + nd.d;
            b_l[u] = lane;
            bsched[u] = .{ .node_idx = @intCast(u), .stream = lane, .start_time = t_cur, .end_time = t_cur + nd.d };
            t_cur = b_f[u] + 1.0;
        }
        const bver = try hw_sched.verifyDagScheduleStrict(F64Node, F64CF, alloc, &cf, &bdag, b_s, b_f, b_l, k);
        const baseline = hybrid.HybridHwParetoPoint(F64Node){
            .dag = bdag,
            .schedule = bsched,
            .cost = bver.metrics.cost,
            .peak_bytes = bver.metrics.peak_bytes,
            .makespan = bver.metrics.makespan,
        };

        // Vary tight vs relaxed resource budgets across cases!
        const tight_mem = (case_idx % 3 == 0);
        const mb: u64 = if (tight_mem) bver.metrics.peak_bytes + 2 else 64;
        const rb: u32 = if (tight_mem) bver.metrics.peak_regs + 2 else 64;
        const vb: u32 = if (tight_mem) bver.metrics.peak_live_values + 2 else 10;

        const oracle_opt = solveIndependentEGraphCoOracle(&g, roots, k, mb, rb, vb) orelse return error.OracleNoSolution;

        // 1. Exact unbounded co-selection must match the independent brute-force oracle BIT-FOR-BIT!
        var exact_co = try hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, roots, &baseline, &cf, .{
            .num_streams = k,
            .memory_budget = mb,
            .register_budget = rb,
            .max_live_values = vb,
            .cap_to_incumbent_peaks = false,
            .max_choice_classes = 0,
            .max_candidates = 0,
            .max_states_per_candidate = 0,
            .max_frontier_points = 0,
        });
        defer exact_co.deinit(alloc);

        try testing.expect(exact_co.is_exact and exact_co.search_complete and !exact_co.hit_limit and exact_co.witness_validated);
        try testing.expectEqual(@as(f64, @floatFromInt(oracle_opt.makespan)), exact_co.best_metrics.makespan);
        try testing.expectEqual(@as(f64, @floatFromInt(oracle_opt.cost)), exact_co.best_metrics.cost);
        try testing.expectEqual(oracle_opt.peak_bytes, exact_co.best_metrics.peak_bytes);
        try testing.expectEqual(oracle_opt.peak_regs, exact_co.best_metrics.peak_regs);
        try testing.expectEqual(oracle_opt.peak_vals, exact_co.best_metrics.peak_live_values);
        // Never worse than G32 single-DAG baseline!
        try testing.expect(exact_co.best_metrics.makespan <= exact_co.g32_baseline_metrics.makespan);
        if (exact_co.improved_over_g32) strict_co_wins += 1;
        exact_matches += 1;

        // Independently verify EVERY emitted Pareto point (e-graph equivalence + strict ordered schedule + non-dominance)!
        for (exact_co.points, 0..) |*pt, pi| {
            try testing.expect(pt.witness_validated and pt.fixed_dag_exact);
            try hybrid.verifyDagEGraphEquivalence(F64Node, NoAnalysis, alloc, &g, roots, &pt.point.dag);
            const pn = pt.point.dag.nodes.items.len;
            const ps = try alloc.alloc(f64, pn);
            defer alloc.free(ps);
            const pf = try alloc.alloc(f64, pn);
            defer alloc.free(pf);
            const pl = try alloc.alloc(u8, pn);
            defer alloc.free(pl);
            const pord = try alloc.alloc(u32, pn);
            defer alloc.free(pord);
            for (pt.point.schedule, 0..) |op, oi| {
                ps[op.node_idx] = op.start_time;
                pf[op.node_idx] = op.end_time;
                pl[op.node_idx] = op.stream;
                pord[oi] = op.node_idx;
            }
            const vm = try hw_sched.verifyDagScheduleStrictOrdered(F64Node, F64CF, alloc, &cf, &pt.point.dag, ps, pf, pl, pord, k);
            try testing.expectEqual(pt.metrics.makespan, vm.metrics.makespan);
            try testing.expectEqual(pt.metrics.peak_bytes, vm.metrics.peak_bytes);
            try testing.expectEqual(pt.metrics.peak_regs, vm.metrics.peak_regs);
            try testing.expectEqual(pt.metrics.peak_live_values, vm.metrics.peak_live_values);
            try testing.expect(vm.metrics.peak_bytes <= mb and vm.metrics.peak_regs <= rb and vm.metrics.peak_live_values <= vb);
            for (exact_co.points, 0..) |*other, pj| {
                if (pi == pj) continue;
                const dom = other.metrics.makespan <= pt.metrics.makespan and
                    other.metrics.peak_bytes <= pt.metrics.peak_bytes and
                    other.metrics.peak_regs <= pt.metrics.peak_regs and
                    other.metrics.peak_live_values <= pt.metrics.peak_live_values and
                    other.metrics.cost <= pt.metrics.cost;
                try testing.expect(!dom);
            }
        }

        // 2. Bounded configurations must NEVER worsen vs G32 and MUST report honest non-exact flags!
        const bounded_cfgs = [_]hybrid.HybridHwCoSelectConfig{
            .{ .num_streams = k, .memory_budget = mb, .register_budget = rb, .max_live_values = vb, .max_choice_classes = 1, .max_candidates = 8, .max_states_per_candidate = 0 },
            .{ .num_streams = k, .memory_budget = mb, .register_budget = rb, .max_live_values = vb, .max_choice_classes = 0, .max_candidates = 2, .max_states_per_candidate = 0 },
            .{ .num_streams = k, .memory_budget = mb, .register_budget = rb, .max_live_values = vb, .max_choice_classes = 0, .max_candidates = 0, .max_states_per_candidate = 16 },
        };
        for (bounded_cfgs) |bcfg| {
            var bco = try hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, roots, &baseline, &cf, bcfg);
            defer bco.deinit(alloc);
            try testing.expect(bco.witness_validated);
            try testing.expect(bco.best_metrics.makespan <= bco.g32_baseline_metrics.makespan);
            try testing.expect(!bco.is_exact and !bco.search_complete);
            try testing.expect(bco.best_metrics.makespan >= @as(f64, @floatFromInt(oracle_opt.makespan)));
        }
    }

    try testing.expectEqual(@as(usize, 72), exact_matches);
    try testing.expect(strict_co_wins > 0);
}

test "G33 fail-closed negative controls, alias skip honesty, and non-canonical baseline handling" {
    const alloc = testing.allocator;
    const cf = F64CF{};

    var g = EGraph(F64Node, NoAnalysis).init(alloc);
    defer g.deinit();
    const leaf = try g.add(.{ .tag = 1, .d = 2.0, .b = 8, .mask = 0b01 });
    const alt = try g.add(.{ .tag = 2, .d = 1.0, .b = 8, .mask = 0b10 });
    _ = try g.union_(leaf, alt);
    // Dirty e-graph must fail closed BEFORE rebuild!
    var dummy_dag = try mkF64Dag(alloc, &.{.{ .tag = 1, .d = 2.0, .b = 8, .mask = 0b01 }}, &.{0});
    defer dummy_dag.deinit(alloc);
    const dummy_sched = try alloc.dupe(hybrid.HybridHwOp, &.{.{ .node_idx = 0, .stream = 0, .start_time = 0.0, .end_time = 2.0 }});
    defer alloc.free(dummy_sched);
    const dummy_pt = hybrid.HybridHwParetoPoint(F64Node){ .dag = dummy_dag, .schedule = dummy_sched, .cost = 2.0, .peak_bytes = 8, .makespan = 2.0 };

    try testing.expectError(error.EGraphNotClean, hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, &.{leaf}, &dummy_pt, &cf, .{}));
    _ = try g.rebuild();

    // Invalid configs / bounds.
    try testing.expectError(error.InvalidStreams, hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, &.{leaf}, &dummy_pt, &cf, .{ .num_streams = 0 }));
    try testing.expectError(error.InvalidStreams, hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, &.{leaf}, &dummy_pt, &cf, .{ .num_streams = 3 }));
    try testing.expectError(error.InvalidGraph, hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, &.{}, &dummy_pt, &cf, .{}));
    try testing.expectError(error.InvalidGraph, hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, &.{Id.fromIndex(999)}, &dummy_pt, &cf, .{}));
    try testing.expectError(error.GraphTooLarge, hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, &.{leaf}, &dummy_pt, &cf, .{ .max_vertices = 0 }));
    try testing.expectError(error.InvalidCost, hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, &.{leaf}, &dummy_pt, &cf, .{ .makespan_budget = std.math.nan(f64) }));
    try testing.expectError(error.InfeasibleBudget, hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, &.{leaf}, &dummy_pt, &cf, .{ .makespan_budget = -1.0 }));
    try testing.expectError(error.SemanticEquivalenceMismatch, hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, &.{ leaf, leaf }, &dummy_pt, &cf, .{}));

    // Foreign e-node not in egraph -> SemanticEquivalenceMismatch.
    {
        var bad_dag = try mkF64Dag(alloc, &.{.{ .tag = 777, .d = 2.0, .b = 8, .mask = 0b01 }}, &.{0});
        defer bad_dag.deinit(alloc);
        const bad_pt = hybrid.HybridHwParetoPoint(F64Node){ .dag = bad_dag, .schedule = dummy_sched, .cost = 2.0, .peak_bytes = 8, .makespan = 2.0 };
        try testing.expectError(error.SemanticEquivalenceMismatch, hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, &.{leaf}, &bad_pt, &cf, .{}));
    }

    // Wrong root e-class -> SemanticEquivalenceMismatch.
    {
        const other = try g.add(.{ .tag = 99, .d = 2.0, .b = 8, .mask = 0b01 });
        _ = try g.rebuild();
        try testing.expectError(error.SemanticEquivalenceMismatch, hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, &.{other}, &dummy_pt, &cf, .{}));
    }

    // Reachable `requiresAlias` e-node is skipped safely and forces `is_exact = false, search_complete = false`!
    {
        var ag = EGraph(F64Node, NoAnalysis).init(alloc);
        defer ag.deinit();
        const a0 = try ag.add(.{ .tag = 10, .d = 3.0, .b = 4, .mask = 0b01 });
        const a1 = try ag.add(.{ .tag = 11, .d = 1.0, .b = 4, .mask = 0b01, .req_alias = true, .kids = lang.SmallIds(4).init(&.{a0}) });
        const a2 = try ag.add(.{ .tag = 12, .d = 2.0, .b = 4, .mask = 0b01, .kids = lang.SmallIds(4).init(&.{a0}) });
        _ = try ag.union_(a1, a2);
        _ = try ag.rebuild();

        var adag = try mkF64Dag(alloc, &.{
            .{ .tag = 10, .d = 3.0, .b = 4, .mask = 0b01 },
            .{ .tag = 12, .d = 2.0, .b = 4, .mask = 0b01, .kids = lang.SmallIds(4).init(&.{Id.fromIndex(0)}) },
        }, &.{1});
        defer adag.deinit(alloc);
        const asched = try alloc.dupe(hybrid.HybridHwOp, &.{
            .{ .node_idx = 0, .stream = 0, .start_time = 0.0, .end_time = 3.0 },
            .{ .node_idx = 1, .stream = 0, .start_time = 3.0, .end_time = 5.0 },
        });
        defer alloc.free(asched);
        const apt = hybrid.HybridHwParetoPoint(F64Node){ .dag = adag, .schedule = asched, .cost = 5.0, .peak_bytes = 8, .makespan = 5.0 };

        var res = try hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &ag, &.{a2}, &apt, &cf, .{
            .max_choice_classes = 0,
            .max_candidates = 0,
            .max_states_per_candidate = 0,
            .max_frontier_points = 0,
        });
        defer res.deinit(alloc);
        try testing.expect(!res.is_exact and !res.search_complete and res.witness_validated);
        try testing.expectEqual(@as(f64, 5.0), res.best_metrics.makespan);
    }

    // Non-canonical baseline (extra dead non-root node): co-selection cleanly replaces it with canonical DAG!
    {
        var ndag = try mkF64Dag(alloc, &.{
            .{ .tag = 1, .d = 2.0, .b = 8, .mask = 0b01 },
            .{ .tag = 2, .d = 1.0, .b = 8, .mask = 0b10 },
        }, &.{0}); // node 1 is an unreachable dead node in the baseline DAG
        defer ndag.deinit(alloc);
        const nsched = try alloc.dupe(hybrid.HybridHwOp, &.{
            .{ .node_idx = 0, .stream = 0, .start_time = 0.0, .end_time = 2.0 },
            .{ .node_idx = 1, .stream = 1, .start_time = 0.0, .end_time = 1.0 },
        });
        defer alloc.free(nsched);
        const npt = hybrid.HybridHwParetoPoint(F64Node){ .dag = ndag, .schedule = nsched, .cost = 3.0, .peak_bytes = 16, .makespan = 2.0 };

        var res = try hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, &.{leaf}, &npt, &cf, .{
            .max_choice_classes = 0,
            .max_candidates = 0,
            .max_states_per_candidate = 0,
            .max_frontier_points = 0,
        });
        defer res.deinit(alloc);
        try testing.expect(res.is_exact and res.improved_over_g32 and res.switched_choice);
        try testing.expectEqual(@as(f64, 1.0), res.best_metrics.makespan);
        try testing.expectEqual(@as(u64, 8), res.best_metrics.peak_bytes);
        try testing.expectEqual(@as(usize, 1), res.points[0].point.dag.nodes.items.len);
    }

    // Zero-union E-Graph (lazy union-find not yet materialized: !egraph.has_unions) works cleanly!
    {
        var zg = EGraph(F64Node, NoAnalysis).init(alloc);
        defer zg.deinit();
        const z0 = try zg.add(.{ .tag = 201, .d = 2.0, .b = 8, .mask = 0b01 });
        const z1 = try zg.add(.{ .tag = 202, .d = 3.0, .b = 8, .mask = 0b10, .kids = lang.SmallIds(4).init(&.{z0}) });
        _ = try zg.rebuild();
        try testing.expect(!zg.has_unions);

        var zdag = try mkF64Dag(alloc, &.{
            .{ .tag = 201, .d = 2.0, .b = 8, .mask = 0b01 },
            .{ .tag = 202, .d = 3.0, .b = 8, .mask = 0b10, .kids = lang.SmallIds(4).init(&.{Id.fromIndex(0)}) },
        }, &.{1});
        defer zdag.deinit(alloc);
        const zsched = try alloc.dupe(hybrid.HybridHwOp, &.{
            .{ .node_idx = 0, .stream = 0, .start_time = 0.0, .end_time = 2.0 },
            .{ .node_idx = 1, .stream = 1, .start_time = 2.0, .end_time = 5.0 },
        });
        defer alloc.free(zsched);
        const zpt = hybrid.HybridHwParetoPoint(F64Node){ .dag = zdag, .schedule = zsched, .cost = 5.0, .peak_bytes = 16, .makespan = 5.0 };

        var res = try hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &zg, &.{z1}, &zpt, &cf, .{
            .max_choice_classes = 0,
            .max_candidates = 0,
            .max_states_per_candidate = 0,
            .max_frontier_points = 0,
        });
        defer res.deinit(alloc);
        try testing.expect(res.is_exact and res.search_complete and res.kept_incumbent and !res.switched_choice);
        try testing.expectEqual(@as(usize, 0), res.total_choice_classes);
        try testing.expectEqual(@as(f64, 5.0), res.best_metrics.makespan);
    }
}

const OwnedCoNode = struct {
    op: u8,
    label: []u8,
    kids: lang.SmallIds(2) = .{},

    pub fn children(self: *const @This()) []const Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.kids.sliceMut();
    }
    pub fn clone(self: @This(), allocator: Allocator) Allocator.Error!@This() {
        return .{
            .op = self.op,
            .label = try allocator.dupe(u8, self.label),
            .kids = self.kids,
        };
    }
    pub fn deinit(self: *@This(), allocator: Allocator) void {
        allocator.free(self.label);
        self.* = undefined;
    }
    pub fn matches(a: @This(), b: @This()) bool {
        return a.op == b.op and std.mem.eql(u8, a.label, b.label) and a.kids.eql(b.kids);
    }
};

fn oomCoSelectFixture(allocator: Allocator) !void {
    const OwnedCoCF = struct {
        pub const Cost = f64;
        pub fn nodeCost(_: *const @This(), n: *const OwnedCoNode) f64 {
            return switch (n.op) {
                0 => 0.0, // input leaf
                1 => 9.0, // slow low-mem fused S0
                2 => 4.0, // parallel part A S0
                3 => 4.0, // parallel part B S1
                4 => 0.0, // 0-dur join
                else => 6.0, // mid-tier Pareto point
            };
        }
        pub fn outputBytes(_: *const @This(), n: *const OwnedCoNode) u64 {
            return switch (n.op) {
                0, 1, 4 => 0,
                2, 3 => 2,
                else => 0,
            };
        }
        pub fn scratchBytes(_: *const @This(), n: *const OwnedCoNode) u64 {
            return switch (n.op) {
                1 => 3,
                2, 3 => 1,
                5 => 4,
                else => 0,
            };
        }
        pub fn streamMask(_: *const @This(), n: *const OwnedCoNode) u8 {
            return switch (n.op) {
                1, 2, 5 => 0b01,
                3 => 0b10,
                else => 0b11,
            };
        }
    };
    const cf = OwnedCoCF{};

    var g = EGraph(OwnedCoNode, NoAnalysis).init(allocator);
    defer g.deinit();

    const addOwned = struct {
        fn put(eg_: *EGraph(OwnedCoNode, NoAnalysis), a: Allocator, op: u8, txt: []const u8, ch: []const Id) !Id {
            var nd = OwnedCoNode{
                .op = op,
                .label = try a.dupe(u8, txt),
                .kids = lang.SmallIds(2).init(ch),
            };
            defer nd.deinit(a);
            return eg_.add(nd);
        }
    }.put;

    const inp = try addOwned(&g, allocator, 0, "in_tensor", &.{});
    const fused = try addOwned(&g, allocator, 1, "fused_s0", &.{inp});
    const mid = try addOwned(&g, allocator, 5, "mid_s0", &.{inp});
    const pa = try addOwned(&g, allocator, 2, "part_a_s0", &.{inp});
    const pb = try addOwned(&g, allocator, 3, "part_b_s1", &.{inp});
    const split = try addOwned(&g, allocator, 4, "join_zero", &.{ pa, pb });
    _ = try g.union_(fused, mid);
    _ = try g.union_(fused, split);
    _ = try g.rebuild();

    var bdag = lang.DagExpr(OwnedCoNode){};
    var bdag_owned = true;
    errdefer if (bdag_owned) bdag.deinit(allocator);
    {
        var n0 = OwnedCoNode{ .op = 0, .label = try allocator.dupe(u8, "in_tensor") };
        errdefer n0.deinit(allocator);
        try bdag.nodes.append(allocator, n0);
    }
    {
        var n1 = OwnedCoNode{ .op = 1, .label = try allocator.dupe(u8, "fused_s0"), .kids = lang.SmallIds(2).init(&.{Id.fromIndex(0)}) };
        errdefer n1.deinit(allocator);
        try bdag.nodes.append(allocator, n1);
    }
    try bdag.roots.append(allocator, Id.fromIndex(1));

    const bsched = try allocator.dupe(hybrid.HybridHwOp, &.{
        .{ .node_idx = 0, .stream = 0, .start_time = 0.0, .end_time = 0.0 },
        .{ .node_idx = 1, .stream = 0, .start_time = 0.0, .end_time = 9.0 },
    });
    bdag_owned = false;
    var baseline = hybrid.HybridHwParetoPoint(OwnedCoNode){
        .dag = bdag,
        .schedule = bsched,
        .cost = 9.0,
        .peak_bytes = 3,
        .makespan = 9.0,
    };
    defer baseline.deinit(allocator);

    // Exercise full co-selection + frontier eviction (`max_frontier_points = 2` on 3 Pareto points!) under OOM.
    var res = try hybrid.refineHybridHwCoSelect(OwnedCoNode, NoAnalysis, OwnedCoCF, allocator, &g, &.{fused}, &baseline, &cf, .{
        .num_streams = 2,
        .memory_budget = 16,
        .max_choice_classes = 4,
        .max_candidates = 16,
        .max_states_per_candidate = 0,
        .max_frontier_points = 2,
    });
    defer res.deinit(allocator);
    try testing.expect(res.witness_validated and res.improved_over_g32 and res.switched_choice);
    try testing.expect(res.hit_limit and !res.is_exact and !res.search_complete); // truncated from 3 to 2 Pareto points!
    try testing.expectEqual(@as(f64, 4.0), res.best_metrics.makespan);
    try testing.expectEqual(@as(usize, 2), res.points.len);
}

test "G33 f64 lower-bound admissibility on large DAGs (501-node 0.3->100, 301-node 1+1.2e-13->1024, rem_excl drift, 2000-node chain)" {
    const alloc = testing.allocator;
    const cf = F64CF{};

    // 1. Plain decimal 501-node chain (0.3 x 500 -> 100.0, ratio 333:1):
    //    must solve cleanly AND discover optimal S1 peak=3520 B in refineHybridHwCoSelect with is_exact=true!
    {
        const num_tiny: usize = 500;
        const n = num_tiny + 1;
        var dag = lang.DagExpr(F64Node){};
        defer dag.deinit(alloc);
        for (0..num_tiny) |i| {
            const kids = if (i == 0) lang.SmallIds(4){} else lang.SmallIds(4).init(&.{Id.fromIndex(@intCast(i - 1))});
            try dag.nodes.append(alloc, .{ .tag = @intCast(i), .d = 0.3, .b = 0, .sb = 0, .mask = 0b11, .kids = kids });
        }
        try dag.nodes.append(alloc, .{ .tag = 999, .d = 100.0, .b = 0, .sb = 0, .mask = 0b11, .kids = lang.SmallIds(4).init(&.{Id.fromIndex(@intCast(num_tiny - 1))}) });
        try dag.roots.append(alloc, Id.fromIndex(@intCast(num_tiny)));

        const s = try alloc.alloc(f64, n);
        defer alloc.free(s);
        const f = try alloc.alloc(f64, n);
        defer alloc.free(f);
        const l = try alloc.alloc(u8, n);
        defer alloc.free(l);
        var t: f64 = 0.0;
        for (0..n) |i| {
            s[i] = t;
            f[i] = t + dag.nodes.items[i].d;
            l[i] = 0;
            t = f[i];
        }
        const ver = try hw_sched.verifyDagScheduleStrict(F64Node, F64CF, alloc, &cf, &dag, s, f, l, 2);
        var sol = try hw_sched.solveFixedDagSchedule(F64Node, F64CF, alloc, &dag, &cf, .{ .num_streams = 2, .max_states = 0 }, ver.metrics.makespan);
        defer sol.deinit(alloc);
        try testing.expect(sol.found and sol.is_exact and !sol.precision_fallback);
        try testing.expectEqual(ver.metrics.makespan, sol.metrics.makespan);

        // Co-select with S1 memory trap (4510 -> 3520 B) under +Inf makespan_budget.
        var g = EGraph(F64Node, NoAnalysis).init(alloc);
        defer g.deinit();
        const slow = try g.add(.{ .tag = 1, .d = 300.0, .b = 100, .mask = 0b01 });
        var ch = try g.add(.{ .tag = 10, .d = 0.3, .mask = 0b11 });
        for (1..num_tiny) |i| {
            ch = try g.add(.{ .tag = @intCast(10 + i), .d = 0.3, .mask = 0b11, .kids = lang.SmallIds(4).init(&.{ch}) });
        }
        ch = try g.add(.{ .tag = 999, .d = 100.0, .mask = 0b11, .kids = lang.SmallIds(4).init(&.{ch}) });
        const la = try g.add(.{ .tag = 1000, .d = 1.0, .b = 1000, .mask = 0b10 });
        const lb = try g.add(.{ .tag = 1001, .d = 1.0, .b = 1000, .mask = 0b10 });
        const ua = try g.add(.{ .tag = 1002, .d = 1.0, .b = 10, .sb = 2500, .mask = 0b10, .kids = lang.SmallIds(4).init(&.{la}) });
        const ub = try g.add(.{ .tag = 1003, .d = 1.0, .b = 10, .sb = 2500, .mask = 0b10, .kids = lang.SmallIds(4).init(&.{lb}) });
        const js1 = try g.add(.{ .tag = 1004, .d = 0.0, .mask = 0b11, .kids = lang.SmallIds(4).init(&.{ ua, ub }) });
        const alt = try g.add(.{ .tag = 1005, .d = 0.0, .mask = 0b11, .kids = lang.SmallIds(4).init(&.{ ch, js1 }) });
        _ = try g.union_(slow, alt);
        _ = try g.rebuild();

        const bdag = try mkF64Dag(alloc, &.{.{ .tag = 1, .d = 300.0, .b = 100, .mask = 0b01 }}, &.{0});
        const bsched = try alloc.dupe(hybrid.HybridHwOp, &.{.{ .node_idx = 0, .stream = 0, .start_time = 0.0, .end_time = 300.0 }});
        var base = hybrid.HybridHwParetoPoint(F64Node){ .dag = bdag, .schedule = bsched, .cost = 300.0, .peak_bytes = 100, .makespan = 300.0 };
        defer base.deinit(alloc);

        var co = try hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, &.{slow}, &base, &cf, .{
            .num_streams = 2,
            .memory_budget = 10000,
            .makespan_budget = std.math.inf(f64),
            .max_choice_classes = 0,
            .max_candidates = 0,
            .max_states_per_candidate = 0,
            .max_frontier_points = 0,
        });
        defer co.deinit(alloc);
        try testing.expect(co.is_exact and co.search_complete and co.switched_choice);
        try testing.expectEqual(@as(u64, 3520), co.best_metrics.peak_bytes);
        try testing.expectEqual(ver.metrics.makespan, co.best_metrics.makespan);
    }

    // 2. 301-node chain (1.0 + 1.2e-13 x 300 -> 1024.0, ratio 1024:1) with tight memory_budget=400:
    //    greedy fails (peak 460 > 400); DFS MUST NOT prune at root and MUST switch to strictly faster alt (peak 370)!
    {
        const num_tiny: usize = 300;
        const slow_mk: f64 = 1324.000000000045;
        var g = EGraph(F64Node, NoAnalysis).init(alloc);
        defer g.deinit();
        const slow = try g.add(.{ .tag = 1, .d = slow_mk, .b = 100, .mask = 0b01 });
        var ch = try g.add(.{ .tag = 10, .d = 1.0 + 1.2e-13, .mask = 0b11 });
        for (1..num_tiny) |i| {
            ch = try g.add(.{ .tag = @intCast(10 + i), .d = 1.0 + 1.2e-13, .mask = 0b11, .kids = lang.SmallIds(4).init(&.{ch}) });
        }
        ch = try g.add(.{ .tag = 500, .d = 1024.0, .mask = 0b11, .kids = lang.SmallIds(4).init(&.{ch}) });
        const la = try g.add(.{ .tag = 600, .d = 1.0, .b = 100, .mask = 0b10 });
        const lb = try g.add(.{ .tag = 601, .d = 1.0, .b = 100, .mask = 0b10 });
        const ua = try g.add(.{ .tag = 602, .d = 1.0, .b = 10, .sb = 250, .mask = 0b10, .kids = lang.SmallIds(4).init(&.{la}) });
        const ub = try g.add(.{ .tag = 603, .d = 1.0, .b = 10, .sb = 250, .mask = 0b10, .kids = lang.SmallIds(4).init(&.{lb}) });
        const js1 = try g.add(.{ .tag = 604, .d = 0.0, .mask = 0b11, .kids = lang.SmallIds(4).init(&.{ ua, ub }) });
        const alt = try g.add(.{ .tag = 605, .d = 0.0, .mask = 0b11, .kids = lang.SmallIds(4).init(&.{ ch, js1 }) });
        _ = try g.union_(slow, alt);
        _ = try g.rebuild();

        const bdag = try mkF64Dag(alloc, &.{.{ .tag = 1, .d = slow_mk, .b = 100, .mask = 0b01 }}, &.{0});
        const bsched = try alloc.dupe(hybrid.HybridHwOp, &.{.{ .node_idx = 0, .stream = 0, .start_time = 0.0, .end_time = slow_mk }});
        var base = hybrid.HybridHwParetoPoint(F64Node){ .dag = bdag, .schedule = bsched, .cost = slow_mk, .peak_bytes = 100, .makespan = slow_mk };
        defer base.deinit(alloc);

        var co = try hybrid.refineHybridHwCoSelect(F64Node, NoAnalysis, F64CF, alloc, &g, &.{slow}, &base, &cf, .{
            .num_streams = 2,
            .memory_budget = 400,
            .makespan_budget = slow_mk,
            .max_choice_classes = 0,
            .max_candidates = 0,
            .max_states_per_candidate = 0,
            .max_frontier_points = 0,
        });
        defer co.deinit(alloc);
        try testing.expect(co.is_exact and co.search_complete and co.switched_choice and !co.kept_incumbent);
        try testing.expect(co.best_metrics.makespan < slow_mk);
        try testing.expectEqual(@as(u64, 370), co.best_metrics.peak_bytes);
    }

    // 3. rem_excl[0] index-order drift (1e12 at index 0 + 1.000062 x 260 on S0 + S1 peak trap 460 -> 370):
    //    node 0 has big=1e12 at vertex index 0 depending on chain 1 -> 2 -> ... -> 260 so rem_excl[0]
    //    accumulates 1e12 first and then 260 x 1.000062 in vertex-index order!
    {
        const num_tiny: usize = 260;
        const n = 1 + num_tiny + 4;
        var dag = lang.DagExpr(F64Node){};
        defer dag.deinit(alloc);
        // Index 0: big=1e12 depending on node num_tiny (end of chain 1..260).
        try dag.nodes.append(alloc, .{ .tag = 0, .d = 1e12, .mask = 0b01, .kids = lang.SmallIds(4).init(&.{Id.fromIndex(@intCast(num_tiny))}) });
        for (1..1 + num_tiny) |i| {
            const kids = if (i == 1) lang.SmallIds(4){} else lang.SmallIds(4).init(&.{Id.fromIndex(@intCast(i - 1))});
            try dag.nodes.append(alloc, .{ .tag = @intCast(i), .d = 1.000062, .mask = 0b01, .kids = kids });
        }
        const i_a: u32 = @intCast(1 + num_tiny);
        const i_b: u32 = i_a + 1;
        const i_ua: u32 = i_a + 2;
        const i_ub: u32 = i_a + 3;
        try dag.nodes.append(alloc, .{ .tag = i_a, .d = 1.0, .b = 100, .mask = 0b10 });
        try dag.nodes.append(alloc, .{ .tag = i_b, .d = 1.0, .b = 100, .mask = 0b10 });
        try dag.nodes.append(alloc, .{ .tag = i_ua, .d = 1.0, .b = 10, .sb = 250, .mask = 0b10, .kids = lang.SmallIds(4).init(&.{Id.fromIndex(i_a)}) });
        try dag.nodes.append(alloc, .{ .tag = i_ub, .d = 1.0, .b = 10, .sb = 250, .mask = 0b10, .kids = lang.SmallIds(4).init(&.{Id.fromIndex(i_b)}) });
        try dag.roots.appendSlice(alloc, &.{ Id.fromIndex(0), Id.fromIndex(i_ua), Id.fromIndex(i_ub) });

        const s = try alloc.alloc(f64, n);
        defer alloc.free(s);
        const f = try alloc.alloc(f64, n);
        defer alloc.free(f);
        const l = try alloc.alloc(u8, n);
        defer alloc.free(l);
        var t: f64 = 0.0;
        for (1..1 + num_tiny) |i| {
            s[i] = t;
            f[i] = t + 1.000062;
            l[i] = 0;
            t = f[i];
        }
        s[0] = t;
        f[0] = t + 1e12;
        l[0] = 0;
        s[i_a] = 0.0;
        f[i_a] = 1.0;
        l[i_a] = 1;
        s[i_b] = 1.0;
        f[i_b] = 2.0;
        l[i_b] = 1;
        s[i_ua] = 2.0;
        f[i_ua] = 3.0;
        l[i_ua] = 1;
        s[i_ub] = 3.0;
        f[i_ub] = 4.0;
        l[i_ub] = 1;

        var ref = try hw_sched.refineDagHardwareSchedule(F64Node, F64CF, alloc, &dag, &cf, s, f, l, .{
            .num_streams = 2,
            .max_states = 0,
            .cap_to_incumbent_peaks = false,
        });
        defer ref.deinit(alloc);
        try testing.expect(ref.improved and !ref.kept_incumbent and ref.is_exact and ref.search_complete and ref.witness_validated);
        try testing.expectEqual(@as(u64, 370), ref.refined_metrics.peak_bytes);
        try testing.expect(ref.search_states > 0);

        // Tight memory_budget = 400 (greedy peak=460 fails; DFS finds peak=370 with is_exact=true).
        var sol = try hw_sched.solveFixedDagSchedule(F64Node, F64CF, alloc, &dag, &cf, .{
            .num_streams = 2,
            .memory_budget = 400,
            .max_states = 0,
        }, ref.baseline_metrics.makespan);
        defer sol.deinit(alloc);
        try testing.expect(sol.found and sol.is_exact and !sol.precision_fallback);
        try testing.expectEqual(@as(u64, 370), sol.metrics.peak_bytes);
    }

    // 4. 2000-node chain (0.3 x 1999 -> 500.0): verifies scaledMkTol + f64AddDown across large DAGs
    //    (both lower-bound pruning AND cost_tol semantic check!).
    {
        const n: usize = 2000;
        var dag = lang.DagExpr(F64Node){};
        defer dag.deinit(alloc);
        // Place big tail at index 0 to also stress index-order vs launch-order cost_tol!
        try dag.nodes.append(alloc, .{ .tag = 0, .d = 500.0, .mask = 0b01, .kids = lang.SmallIds(4).init(&.{Id.fromIndex(@intCast(n - 1))}) });
        for (1..n) |i| {
            const kids = if (i == 1) lang.SmallIds(4){} else lang.SmallIds(4).init(&.{Id.fromIndex(@intCast(i - 1))});
            try dag.nodes.append(alloc, .{ .tag = @intCast(i), .d = 0.3, .mask = 0b01, .kids = kids });
        }
        try dag.roots.append(alloc, Id.fromIndex(0));

        const s = try alloc.alloc(f64, n);
        defer alloc.free(s);
        const f = try alloc.alloc(f64, n);
        defer alloc.free(f);
        const l = try alloc.alloc(u8, n);
        defer alloc.free(l);
        var t: f64 = 0.0;
        for (1..n) |i| {
            s[i] = t;
            f[i] = t + 0.3;
            l[i] = 0;
            t = f[i];
        }
        s[0] = t;
        f[0] = t + 500.0;
        l[0] = 0;

        const ver = try hw_sched.verifyDagScheduleStrict(F64Node, F64CF, alloc, &cf, &dag, s, f, l, 2);
        var sol = try hw_sched.solveFixedDagSchedule(F64Node, F64CF, alloc, &dag, &cf, .{ .num_streams = 2, .max_states = 0 }, ver.metrics.makespan);
        defer sol.deinit(alloc);
        try testing.expect(sol.found and sol.is_exact and !sol.precision_fallback);
        try testing.expectEqual(ver.metrics.makespan, sol.metrics.makespan);

        var ref = try hw_sched.refineDagHardwareSchedule(F64Node, F64CF, alloc, &dag, &cf, s, f, l, .{
            .num_streams = 2,
            .max_states = 0,
        });
        defer ref.deinit(alloc);
        try testing.expect(ref.witness_validated and ref.is_exact and ref.search_complete);
    }
}

test "G33 exhaustive OOM safety (checkAllAllocationFailures) on refineHybridHwCoSelect with heap-owned Language payloads" {
    try oomCoSelectFixture(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, oomCoSelectFixture, .{});
}
