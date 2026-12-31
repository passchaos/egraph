//! G35 independent no-memo/no-bound ALL-lane event oracle, decimal regressions and OOM.
const std = @import("std");
const t = std.testing;
const eg = @import("root.zig");
const hw = @import("extract_schedule.zig");
const hy = @import("extract_hybrid.zig");
const Id = eg.Id;
const A = std.mem.Allocator;

pub const Node = struct {
    tag: u32 = 0,
    d: f64 = 1,
    b: u64 = 0,
    sb: u64 = 0,
    r: u32 = 0,
    sr: u32 = 0,
    lane_mask: u8 = 255,
    lane_durations: ?[8]f64 = null,
    alias: bool = false,
    kids: eg.language.SmallIds(4) = .{},
    pub fn children(self: *const @This()) []const Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.kids.sliceMut();
    }
};
pub const CF = struct {
    pub const Cost = f64;
    fn raw(n: anytype) Node {
        return if (@hasField(@TypeOf(n.*), "data")) n.data else n.*;
    }
    pub fn nodeCost(_: *const @This(), n: anytype) f64 {
        return raw(n).d;
    }
    pub fn outputBytes(_: *const @This(), n: anytype) u64 {
        return raw(n).b;
    }
    pub fn scratchBytes(_: *const @This(), n: anytype) u64 {
        return raw(n).sb;
    }
    pub fn outputRegs(_: *const @This(), n: anytype) u32 {
        return raw(n).r;
    }
    pub fn scratchRegs(_: *const @This(), n: anytype) u32 {
        return raw(n).sr;
    }
    pub fn streamMask(_: *const @This(), n: anytype) u8 {
        return raw(n).lane_mask;
    }
    pub fn laneMask(_: *const @This(), n: anytype) u8 {
        return raw(n).lane_mask;
    }
    pub fn laneDurations(_: *const @This(), n: anytype) ?[8]f64 {
        return raw(n).lane_durations;
    }
    pub fn requiresAlias(_: *const @This(), n: anytype) bool {
        return raw(n).alias;
    }
};
fn dagOf(a: A, nodes: []const Node, roots: []const u32) !eg.DagExpr(Node) {
    var d = eg.DagExpr(Node){};
    errdefer d.deinit(a);
    try d.nodes.appendSlice(a, nodes);
    for (roots) |r| try d.roots.append(a, Id.fromIndex(r));
    return d;
}

// Independent 34-limb superaccumulator (production uses a single u2176).
// Add significands with explicit carries and round by examining discarded bits.
fn costReference(ds: []const f64) f64 {
    var limbs: [34]u64 = @splat(0);
    for (ds) |d| {
        const bits: u64 = @bitCast(d);
        const exp = (bits >> 52) & 2047;
        const sig = (bits & 0xfffffffffffff) | (if (exp == 0) @as(u64, 0) else @as(u64, 1) << 52);
        const shift: usize = if (exp == 0) 0 else @intCast(exp - 1);
        var word = shift / 64;
        const off: u6 = @intCast(shift % 64);
        var add: u128 = @as(u128, sig) << off;
        while (add != 0) : (word += 1) {
            const sum: u128 = @as(u128, limbs[word]) + @as(u64, @truncate(add));
            limbs[word] = @truncate(sum);
            add = (add >> 64) + (sum >> 64);
        }
    }
    var top: usize = 2176;
    while (top > 0 and (limbs[(top - 1) / 64] >> @as(u6, @intCast((top - 1) % 64))) & 1 == 0) top -= 1;
    if (top <= 52) return @bitCast(limbs[0]);
    var shift = top - 53;
    var sig: u64 = 0;
    for (0..53) |i| sig |= ((limbs[(shift + i) / 64] >> @as(u6, @intCast((shift + i) % 64))) & 1) << @as(u6, @intCast(i));
    if (shift > 0) {
        const half = (limbs[(shift - 1) / 64] >> @as(u6, @intCast((shift - 1) % 64))) & 1;
        var sticky = false;
        for (0..shift - 1) |i| if ((limbs[i / 64] >> @as(u6, @intCast(i % 64))) & 1 != 0) {
            sticky = true;
            break;
        };
        if (half != 0 and (sticky or sig & 1 != 0)) sig += 1;
    }
    if (sig == @as(u64, 1) << 53) {
        sig >>= 1;
        shift += 1;
    }
    return @bitCast((@as(u64, @intCast(shift + 1)) << 52) | (sig & 0xfffffffffffff));
}

const Metrics = hw.HwScheduleMetrics;
fn better(x: Metrics, y: Metrics) bool {
    if (x.makespan != y.makespan) return x.makespan < y.makespan;
    if (x.cost != y.cost) return x.cost < y.cost;
    if (x.peak_bytes != y.peak_bytes) return x.peak_bytes < y.peak_bytes;
    if (x.peak_regs != y.peak_regs) return x.peak_regs < y.peak_regs;
    return x.peak_live_values < y.peak_live_values;
}
fn dominates(obj: hw.ParetoObjectives, x: Metrics, y: Metrics) bool {
    if (x.makespan > y.makespan or x.peak_bytes > y.peak_bytes or (obj == .makespan_scratch_regs and x.peak_regs > y.peak_regs)) return false;
    if (x.makespan != y.makespan or x.peak_bytes != y.peak_bytes or (obj == .makespan_scratch_regs and x.peak_regs != y.peak_regs)) return true;
    return !better(y, x);
}
fn insert(a: A, fr: *std.ArrayList(Metrics), m: Metrics, obj: hw.ParetoObjectives) !void {
    for (fr.items) |x| if (dominates(obj, x, m)) return;
    var keep: usize = 0;
    for (fr.items) |x| if (!dominates(obj, m, x)) {
        fr.items[keep] = x;
        keep += 1;
    };
    fr.items.len = keep;
    try fr.append(a, m);
}
const State = struct {
    status: [8]u8 = @splat(0),
    live: [8]bool = @splat(false),
    ends: [8]f64 = @splat(0),
    lanes: [8]u8 = @splat(0),
    uses: [8]u32 = @splat(0),
    bytes: u64 = 0,
    regs: u32 = 0,
    vals: u32 = 0,
    pb: u64 = 0,
    pr: u32 = 0,
    pv: u32 = 0,
    done: usize = 0,
    now: f64 = 0,
};
const Oracle = struct {
    a: A,
    dag: *const eg.DagExpr(Node),
    cfg: hw.MultiLaneParetoConfig,
    pinned: [8]bool = @splat(false),
    fr: std.ArrayList(Metrics) = .empty,
    fn release(self: *const @This(), s: *State, u: usize) void {
        if (!s.live[u]) return;
        s.live[u] = false;
        s.bytes -= self.dag.nodes.items[u].b;
        s.regs -= self.dag.nodes.items[u].r;
        s.vals -= 1;
    }
    fn finish(self: *const @This(), s: *State, u: usize) void {
        const nd = self.dag.nodes.items[u];
        s.status[u] = 2;
        s.done += 1;
        s.bytes -= nd.sb;
        s.regs -= nd.sr;
        for (nd.children(), 0..) |c, i| {
            if (std.mem.indexOfScalar(Id, nd.children()[0..i], c) != null) continue;
            s.uses[c.index()] -= 1;
            if (s.uses[c.index()] == 0 and !self.pinned[c.index()]) self.release(s, c.index());
        }
        if (s.uses[u] == 0 and !self.pinned[u]) self.release(s, u);
    }
    fn dfs(self: *@This(), s: State) !void {
        const n = self.dag.nodes.items.len;
        if (s.done == n) {
            var ds: [8]f64 = undefined;
            for (self.dag.nodes.items, 0..) |nd, u| ds[u] = if (nd.lane_durations) |ls| ls[s.lanes[u]] else nd.d;
            try insert(self.a, &self.fr, .{ .makespan = s.now, .cost = costReference(ds[0..n]), .peak_bytes = s.pb, .peak_regs = s.pr, .peak_live_values = s.pv }, self.cfg.objectives);
            return;
        }
        var occupied: [8]bool = @splat(false);
        for (0..n) |u| if (s.status[u] == 1) {
            occupied[s.lanes[u]] = true;
        };
        for (self.dag.nodes.items, 0..) |nd, u| {
            if (s.status[u] != 0) continue;
            var ready = true;
            for (nd.children()) |c| if (s.status[c.index()] != 2) {
                ready = false;
                break;
            };
            if (!ready) continue;
            for (0..self.cfg.num_lanes) |lane| {
                if (occupied[lane] or nd.lane_mask & (@as(u8, 1) << @as(u3, @intCast(lane))) == 0) continue;
                const d = if (nd.lane_durations) |ls| ls[lane] else nd.d;
                var next = s;
                next.status[u] = 1;
                next.lanes[u] = @intCast(lane);
                next.ends[u] = s.now + d;
                if (next.ends[u] > self.cfg.makespan_budget) continue;
                next.live[u] = true;
                next.bytes += nd.b + nd.sb;
                next.regs += nd.r + nd.sr;
                next.vals += 1;
                if (next.bytes > self.cfg.memory_budget or next.regs > self.cfg.register_budget or next.vals > self.cfg.max_live_values) continue;
                next.pb = @max(next.pb, next.bytes);
                next.pr = @max(next.pr, next.regs);
                next.pv = @max(next.pv, next.vals);
                if (d == 0) self.finish(&next, u);
                try self.dfs(next);
            }
        }
        var time = std.math.inf(f64);
        for (0..n) |u| if (s.status[u] == 1) {
            time = @min(time, s.ends[u]);
        };
        if (std.math.isFinite(time)) {
            var next = s;
            next.now = time;
            for (0..n) |u| if (s.status[u] == 1 and s.ends[u] == time) self.finish(&next, u);
            try self.dfs(next);
        }
    }
};
fn oracle(a: A, dag: *const eg.DagExpr(Node), cfg: hw.MultiLaneParetoConfig) ![]Metrics {
    std.debug.assert(dag.nodes.items.len <= 8);
    var ctx = Oracle{ .a = a, .dag = dag, .cfg = cfg };
    errdefer ctx.fr.deinit(a);
    var state = State{};
    for (dag.roots.items) |r| ctx.pinned[r.index()] = true;
    for (dag.nodes.items) |nd| for (nd.children(), 0..) |c, i| {
        if (std.mem.indexOfScalar(Id, nd.children()[0..i], c) == null) state.uses[c.index()] += 1;
    };
    try ctx.dfs(state);
    std.mem.sort(Metrics, ctx.fr.items, {}, struct {
        fn lt(_: void, x: Metrics, y: Metrics) bool {
            return better(x, y);
        }
    }.lt);
    return ctx.fr.toOwnedSlice(a);
}
fn compare(a: A, dag: *const eg.DagExpr(Node), cfg: hw.MultiLaneParetoConfig) !void {
    const cf = CF{};
    const gold = try oracle(a, dag, cfg);
    defer a.free(gold);
    var result = try hw.extractMultiLaneParetoOptimal(Node, CF, a, dag, &cf, cfg);
    defer result.deinit(a);
    try t.expect(result.is_exact and result.search_complete and !result.precision_fallback and !result.hit_limit and !result.frontier_truncated);
    try t.expectEqual(gold.len, result.points.len);
    for (result.points, 0..) |*p, i| {
        try t.expectEqual(gold[i], p.metrics);
        _ = try hw.verifyMultiLaneDagSchedulePoint(Node, CF, a, &cf, dag, p, cfg.num_lanes);
    }
}

test "G35 exact superaccumulator: decimal node permutations, ties, subnormals and overflow" {
    const ds = [_]f64{ 2.2, 0.1, 0.3, 0, 10, 1e-307, std.math.floatTrueMin(f64) };
    const expected = costReference(&ds);
    var rev = ds;
    std.mem.reverse(f64, &rev);
    try t.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(try hw.exactMultiLaneCost(&ds))));
    try t.expectEqual(expected, try hw.exactMultiLaneCost(&rev));
    try t.expectEqual(@as(f64, 0), try hw.exactMultiLaneCost(&.{-0.0}));
    try t.expectEqual(std.math.floatTrueMin(f64) * 3, try hw.exactMultiLaneCost(&.{ std.math.floatTrueMin(f64), std.math.floatTrueMin(f64), std.math.floatTrueMin(f64) }));
    try t.expectError(error.InvalidCost, hw.exactMultiLaneCost(&.{std.math.nan(f64)}));
    try t.expectError(error.InvalidCost, hw.exactMultiLaneCost(&.{ std.math.floatMax(f64), std.math.floatMax(f64) }));
    const one: f64 = 1;
    const half: f64 = std.math.floatEps(f64) / 2;
    try t.expectEqual(one, try hw.exactMultiLaneCost(&.{ one, half }));
    try t.expectEqual(std.math.nextAfter(f64, one, std.math.inf(f64)), try hw.exactMultiLaneCost(&.{ one, half, std.math.floatTrueMin(f64) }));
}

test "G35 independent ALL-lane Pareto oracle: 72 integer/dense-decimal DAGs M=1,2,3,4,8 and symmetry parity" {
    const a = t.allocator;
    const cf = CF{};
    var rng = std.Random.DefaultPrng.init(0x6735_c001_d35e_0088);
    const r = rng.random();
    for (0..72) |case| {
        const m = ([_]u8{ 1, 2, 3, 4, 8 })[case % 5];
        const n: usize = if (m == 8) 3 else 4;
        var nodes: [4]Node = undefined;
        for (0..n) |u| {
            const decimals = case >= 36;
            nodes[u] = .{ .tag = @intCast(u), .d = if (case % 13 == 0 and u == 0) 0 else if (decimals) @as(f64, @floatFromInt(1 + r.uintLessThan(u8, 25))) / 10 else @floatFromInt(1 + r.uintLessThan(u8, 4)), .b = r.uintLessThan(u64, 5), .sb = r.uintLessThan(u64, 8), .r = r.uintLessThan(u32, 5), .sr = r.uintLessThan(u32, 8) };
            nodes[u].lane_mask = if (case % 4 == 0) @intCast((@as(u16, 1) << @as(u4, @intCast(m))) - 1) else (@as(u8, 1) << @as(u3, @intCast(r.uintLessThan(u8, m)))) | (@as(u8, 1) << @as(u3, @intCast(r.uintLessThan(u8, m))));
            if (u > 0 and case % 3 != 0) nodes[u].kids = .init(&.{Id.fromIndex(r.uintLessThan(usize, u))});
            if (m >= 3 and case % 2 != 0) {
                var durations: [8]f64 = @splat(nodes[u].d);
                for (0..m) |l| durations[l] += if (decimals) @as(f64, @floatFromInt(l)) / 10 else @floatFromInt(l);
                nodes[u].lane_durations = durations;
            }
        }
        var dag = try dagOf(a, nodes[0..n], &.{@intCast(n - 1)});
        defer dag.deinit(a);
        for ([_]hw.ParetoObjectives{ .makespan_scratch, .makespan_scratch_regs }) |obj| {
            const cfg = hw.MultiLaneParetoConfig{ .num_lanes = m, .objectives = obj, .max_states = 0, .max_frontier_points = 0, .homogeneous_lane_groups = @splat(0), .memory_budget = if (case % 7 == 0) 12 else std.math.maxInt(u64), .register_budget = if (case % 11 == 0) 12 else std.math.maxInt(u32) };
            try compare(a, &dag, cfg);
            var off = cfg;
            off.enable_lane_symmetry = false;
            off.enable_dominance_pruning = false;
            try compare(a, &dag, off);
            if (m <= 2) {
                var modern = try hw.extractMultiLaneParetoOptimal(Node, CF, a, &dag, &cf, cfg);
                defer modern.deinit(a);
                var legacy = try hw.solveFixedDagParetoSchedule(Node, CF, a, &dag, &cf, .{ .num_streams = m, .objectives = obj, .max_states = 0, .max_frontier_points = 0, .memory_budget = cfg.memory_budget, .register_budget = cfg.register_budget });
                defer legacy.deinit(a);
                try t.expect(legacy.is_exact);
                try t.expectEqual(legacy.points.len, modern.points.len);
                for (modern.points, legacy.points) |mp, lp| {
                    try t.expectEqual(lp.metrics.makespan, mp.metrics.makespan);
                    try t.expectEqual(lp.metrics.peak_bytes, mp.metrics.peak_bytes);
                    try t.expectEqual(lp.metrics.peak_regs, mp.metrics.peak_regs);
                    try t.expectEqual(lp.metrics.peak_live_values, mp.metrics.peak_live_values);
                    if (case < 36) try t.expectEqual(lp.metrics, mp.metrics);
                }
            }
        }
    }
}

test "G35 heterogeneous lane-local zero durations and node-permutation invariance M=1,2,3,4,8" {
    const a = t.allocator;
    const cf = CF{};
    for ([_]u8{ 1, 2, 3, 4, 8 }) |m| {
        var d = try dagOf(a, &.{
            .{ .tag = 0, .d = 9, .b = 3, .sb = 7, .r = 2, .sr = 9, .lane_durations = .{ 0, 0.5, 0.3, 0.2, 0.4, 0.7, 0.6, 0.1 } },
            .{ .tag = 1, .d = 9, .b = 4, .sb = 9, .r = 4, .sr = 7, .lane_durations = .{ 0.7, 0.5, 0.6, 0.2, 0.4, 0.3, 0.8, 0.1 } },
            .{ .tag = 2, .d = 9, .b = 1, .r = 1, .lane_durations = .{ 0.3, 0.4, 0.1, 0.2, 0.7, 0.6, 0.5, 0.8 }, .kids = .init(&.{ Id.fromIndex(0), Id.fromIndex(1) }) },
        }, &.{2});
        defer d.deinit(a);
        var reversed = eg.DagExpr(Node){};
        defer reversed.deinit(a);
        var i = d.nodes.items.len;
        while (i > 0) {
            i -= 1;
            var nd = d.nodes.items[i];
            for (nd.childrenMut()) |*c| c.* = Id.fromIndex(2 - c.index());
            try reversed.nodes.append(a, nd);
        }
        try reversed.roots.append(a, Id.fromIndex(0));
        for ([_]hw.ParetoObjectives{ .makespan_scratch, .makespan_scratch_regs }) |obj| {
            const cfg = hw.MultiLaneParetoConfig{ .num_lanes = m, .objectives = obj, .max_states = 0, .max_frontier_points = 0, .homogeneous_lane_groups = @splat(0) };
            try compare(a, &d, cfg);
            try compare(a, &reversed, cfg);
            var x = try hw.extractMultiLaneParetoOptimal(Node, CF, a, &d, &cf, cfg);
            defer x.deinit(a);
            var y = try hw.extractMultiLaneParetoOptimal(Node, CF, a, &reversed, &cf, cfg);
            defer y.deinit(a);
            try t.expect(x.is_exact and y.is_exact);
            try t.expectEqual(x.points.len, y.points.len);
            for (x.points, y.points) |xp, yp| try t.expectEqual(xp.metrics, yp.metrics);
        }
    }
}

test "G35 certified homogeneous groups: speedup and invalid local-only symmetry guard" {
    const a = t.allocator;
    const cf = CF{};
    var dag = try dagOf(a, &.{ .{ .tag = 0, .d = 2, .sb = 10 }, .{ .tag = 1, .d = 3, .sb = 10 }, .{ .tag = 2, .d = 1, .sb = 10 }, .{ .tag = 3, .d = 4, .sb = 10 } }, &.{ 0, 1, 2, 3 });
    defer dag.deinit(a);
    const cfg = hw.MultiLaneParetoConfig{ .num_lanes = 4, .max_states = 0, .max_frontier_points = 0, .homogeneous_lane_groups = @splat(0) };
    var on = try hw.extractMultiLaneParetoOptimal(Node, CF, a, &dag, &cf, cfg);
    defer on.deinit(a);
    var offcfg = cfg;
    offcfg.enable_lane_symmetry = false;
    var off = try hw.extractMultiLaneParetoOptimal(Node, CF, a, &dag, &cf, offcfg);
    defer off.deinit(a);
    try t.expect(on.pruned_symmetry > 0 and on.search_states < off.search_states);
    try t.expectEqual(on.points.len, off.points.len);
    for (on.points, off.points) |x, y| try t.expectEqual(x.metrics, y.metrics);
    // A flexible op must not be assigned lane0 only merely because its own
    // durations match: a later ready operation distinguishes lane0 from lane1.
    dag.nodes.items[1].lane_mask = 1;
    dag.nodes.items[2].lane_mask = 4;
    try compare(a, &dag, cfg);
    offcfg.enable_lane_symmetry = false;
    try compare(a, &dag, offcfg);
}

fn makeChoiceDag(a: A, choice: u2, m: u8, decimal: bool) !eg.DagExpr(Node) {
    var d = eg.DagExpr(Node){};
    errdefer d.deinit(a);
    const mask: u8 = @intCast((@as(u16, 1) << @as(u4, @intCast(m))) - 1);
    try d.nodes.append(a, .{ .tag = 0, .d = 0, .b = 1, .lane_mask = mask });
    var prev: u32 = 0;
    for (0..2) |stage| {
        if (choice & (@as(u2, 1) << @as(u1, @intCast(stage))) == 0) {
            try d.nodes.append(a, .{ .tag = @intCast(1 + stage * 4), .d = if (decimal) 7.1 else 7, .b = 1, .sb = 1, .lane_mask = 1, .kids = .init(&.{Id.fromIndex(prev)}) });
            prev = @intCast(d.nodes.items.len - 1);
        } else {
            const first: u32 = @intCast(d.nodes.items.len);
            try d.nodes.append(a, .{ .tag = @intCast(2 + stage * 4), .d = if (decimal) 3.1 else 3, .b = 2, .sb = 10, .r = 2, .sr = 10, .lane_mask = 1, .kids = .init(&.{Id.fromIndex(prev)}) });
            try d.nodes.append(a, .{ .tag = @intCast(3 + stage * 4), .d = if (decimal) 4.2 else 4, .b = 2, .sb = 10, .r = 2, .sr = 10, .lane_mask = @as(u8, 1) << @as(u3, @intCast(m - 1)), .kids = .init(&.{Id.fromIndex(prev)}) });
            try d.nodes.append(a, .{ .tag = @intCast(4 + stage * 4), .d = 0, .b = 1, .lane_mask = mask, .kids = .init(&.{ Id.fromIndex(first), Id.fromIndex(first + 1) }) });
            prev = @intCast(d.nodes.items.len - 1);
        }
    }
    try d.roots.append(a, Id.fromIndex(prev));
    return d;
}
fn serialOps(a: A, comptime L: type, dag: *const eg.DagExpr(L), m: u8) ![]hy.HybridHwOp {
    const ops = try a.alloc(hy.HybridHwOp, dag.nodes.items.len);
    errdefer a.free(ops);
    const cf = CF{};
    var now: f64 = 0;
    for (dag.nodes.items, 0..) |*nd, u| {
        const model = try hw.readMultiLaneNodeHwModel(CF, &cf, nd, m);
        const l: u8 = @intCast(@ctz(model.lane_mask));
        const end = now + model.onLane(l);
        ops[u] = .{ .node_idx = @intCast(u), .stream = l, .start_time = now, .end_time = end };
        now = end;
    }
    return ops;
}

test "G35 independent E-Graph x M-lane co-selection oracle: 20 integer/decimal four-choice pipelines" {
    const a = t.allocator;
    const cf = CF{};
    for (0..20) |case| {
        const m = ([_]u8{ 1, 2, 3, 4, 8 })[case % 5];
        var g = eg.EGraph(Node, eg.NoAnalysis).init(a);
        defer g.deinit();
        const mask: u8 = @intCast((@as(u16, 1) << @as(u4, @intCast(m))) - 1);
        var cur = try g.add(.{ .tag = 0, .d = 0, .b = 1, .lane_mask = mask });
        for (0..2) |stage| {
            const fused = try g.add(.{ .tag = @intCast(1 + stage * 4), .d = if (case >= 10) 7.1 else 7, .b = 1, .sb = 1, .lane_mask = 1, .kids = .init(&.{cur}) });
            const x = try g.add(.{ .tag = @intCast(2 + stage * 4), .d = if (case >= 10) 3.1 else 3, .b = 2, .sb = 10, .r = 2, .sr = 10, .lane_mask = 1, .kids = .init(&.{cur}) });
            const y = try g.add(.{ .tag = @intCast(3 + stage * 4), .d = if (case >= 10) 4.2 else 4, .b = 2, .sb = 10, .r = 2, .sr = 10, .lane_mask = @as(u8, 1) << @as(u3, @intCast(m - 1)), .kids = .init(&.{cur}) });
            const j = try g.add(.{ .tag = @intCast(4 + stage * 4), .d = 0, .b = 1, .lane_mask = mask, .kids = .init(&.{ x, y }) });
            _ = try g.union_(fused, j);
            cur = fused;
        }
        _ = try g.rebuild();
        var base = try makeChoiceDag(a, 0, m, case >= 10);
        defer base.deinit(a);
        const ops = try serialOps(a, Node, &base, m);
        defer a.free(ops);
        const bp = hy.HybridHwParetoPoint(Node){ .dag = base, .schedule = ops, .cost = 0, .peak_bytes = 0, .makespan = 0 };
        for ([_]hw.ParetoObjectives{ .makespan_scratch, .makespan_scratch_regs }) |obj| {
            const cfg = hw.MultiLaneParetoConfig{ .num_lanes = m, .objectives = obj, .max_states = 0, .max_frontier_points = 0 };
            var gold: std.ArrayList(Metrics) = .empty;
            defer gold.deinit(a);
            for (0..4) |c| {
                var d = try makeChoiceDag(a, @intCast(c), m, case >= 10);
                defer d.deinit(a);
                const pts = try oracle(a, &d, cfg);
                defer a.free(pts);
                for (pts) |pt| try insert(a, &gold, pt, obj);
            }
            std.mem.sort(Metrics, gold.items, {}, struct {
                fn lt(_: void, x: Metrics, y: Metrics) bool {
                    return better(x, y);
                }
            }.lt);
            var result = try hy.refineHybridHwMultiLanePareto(Node, eg.NoAnalysis, CF, a, &g, &.{cur}, &bp, &cf, .{ .scheduling = cfg, .max_choice_classes = 0, .max_candidates = 0, .max_frontier_points = 0 });
            defer result.deinit(a);
            try t.expect(result.is_exact and result.search_complete and !result.precision_fallback and !result.frontier_truncated);
            try t.expectEqual(@as(usize, 4), result.candidates_evaluated);
            try t.expectEqual(gold.items.len, result.points.len);
            for (result.points, 0..) |*pt, i| {
                try t.expectEqual(gold.items[i], pt.metrics);
                try hy.verifyDagEGraphEquivalence(Node, eg.NoAnalysis, a, &g, &.{cur}, &pt.point.dag);
                var starts: [8]f64 = undefined;
                var ends: [8]f64 = undefined;
                var lanes: [8]u8 = undefined;
                var order: [8]u32 = undefined;
                const k = pt.point.dag.nodes.items.len;
                for (pt.point.schedule, 0..) |op, pos| {
                    starts[op.node_idx] = op.start_time;
                    ends[op.node_idx] = op.end_time;
                    lanes[op.node_idx] = op.stream;
                    order[pos] = op.node_idx;
                }
                const replay = try hw.verifyMultiLaneDagScheduleStrictOrdered(Node, CF, a, &cf, &pt.point.dag, starts[0..k], ends[0..k], lanes[0..k], order[0..k], m);
                try t.expectEqual(pt.metrics, replay.metrics);
                try t.expectEqual(pt.semantic_digest, replay.semantic_digest);
            }
        }
        if (case == 3) {
            var cfg = hy.HybridHwMultiLaneParetoConfig{ .scheduling = .{ .num_lanes = m, .max_states = 0, .max_frontier_points = 0 }, .max_choice_classes = 0, .max_candidates = 0, .max_frontier_points = 0 };
            cfg.max_candidates = 1;
            var candidate_cap = try hy.refineHybridHwMultiLanePareto(Node, eg.NoAnalysis, CF, a, &g, &.{cur}, &bp, &cf, cfg);
            defer candidate_cap.deinit(a);
            try t.expect(candidate_cap.hit_limit and !candidate_cap.is_exact);
            cfg.max_candidates = 0;
            cfg.max_choice_classes = 1;
            var class_cap = try hy.refineHybridHwMultiLanePareto(Node, eg.NoAnalysis, CF, a, &g, &.{cur}, &bp, &cf, cfg);
            defer class_cap.deinit(a);
            try t.expect(class_cap.hit_limit and !class_cap.is_exact);
            cfg.max_choice_classes = 0;
            cfg.scheduling.max_frontier_points = 1;
            var per_dag_cap = try hy.refineHybridHwMultiLanePareto(Node, eg.NoAnalysis, CF, a, &g, &.{cur}, &bp, &cf, cfg);
            defer per_dag_cap.deinit(a);
            try t.expect(per_dag_cap.frontier_truncated and !per_dag_cap.is_exact);
            cfg.scheduling.max_frontier_points = 0;
            cfg.max_frontier_points = 1;
            var global_cap = try hy.refineHybridHwMultiLanePareto(Node, eg.NoAnalysis, CF, a, &g, &.{cur}, &bp, &cf, cfg);
            defer global_cap.deinit(a);
            try t.expect(global_cap.frontier_truncated and !global_cap.is_exact);
            cfg.max_frontier_points = 0;
            cfg.scheduling.max_states = 1;
            var state_cap = try hy.refineHybridHwMultiLanePareto(Node, eg.NoAnalysis, CF, a, &g, &.{cur}, &bp, &cf, cfg);
            defer state_cap.deinit(a);
            try t.expect(state_cap.hit_limit and !state_cap.is_exact);
            cfg.scheduling.max_states = 0;
            cfg.cap_to_incumbent_peaks = true;
            var peak_cap = try hy.refineHybridHwMultiLanePareto(Node, eg.NoAnalysis, CF, a, &g, &.{cur}, &bp, &cf, cfg);
            defer peak_cap.deinit(a);
            try t.expect(!peak_cap.is_exact and !peak_cap.search_complete);
            cfg.cap_to_incumbent_peaks = false;
            const alias = try g.add(.{ .tag = 100, .d = 1, .alias = true, .lane_mask = 1 });
            _ = try g.union_(cur, alias);
            _ = try g.rebuild();
            var skipped = try hy.refineHybridHwMultiLanePareto(Node, eg.NoAnalysis, CF, a, &g, &.{cur}, &bp, &cf, cfg);
            defer skipped.deinit(a);
            try t.expect(!skipped.is_exact and !skipped.search_complete and skipped.witness_validated);
        }
    }
}

test "G35 strict proof-carrying verifier: all lanes, illegal affinities, overlap, zero-deps and metric tampering" {
    const a = t.allocator;
    const cf = CF{};
    var d = try dagOf(a, &.{ .{ .tag = 0, .d = 2, .b = 2, .sb = 3, .r = 2, .sr = 3, .lane_mask = 4 }, .{ .tag = 1, .d = 0, .b = 1, .lane_mask = 4, .kids = .init(&.{Id.fromIndex(0)}) } }, &.{1});
    defer d.deinit(a);
    var r = try hw.extractMultiLaneParetoOptimal(Node, CF, a, &d, &cf, .{ .num_lanes = 3, .max_states = 0, .max_frontier_points = 0 });
    defer r.deinit(a);
    const p = &r.points[0];
    _ = try hw.verifyMultiLaneDagSchedulePoint(Node, CF, a, &cf, &d, p, 3);
    const saved = p.metrics;
    const digest = p.semantic_digest;
    p.semantic_digest +%= 1;
    try t.expectError(error.InvalidSchedule, hw.verifyMultiLaneDagSchedulePoint(Node, CF, a, &cf, &d, p, 3));
    p.semantic_digest = digest;
    p.witness_validated = false;
    try t.expectError(error.InvalidSchedule, hw.verifyMultiLaneDagSchedulePoint(Node, CF, a, &cf, &d, p, 3));
    p.witness_validated = true;
    p.metrics.cost += 1;
    try t.expectError(error.InvalidSchedule, hw.verifyMultiLaneDagSchedulePoint(Node, CF, a, &cf, &d, p, 3));
    p.metrics = saved;
    p.metrics.peak_bytes += 1;
    try t.expectError(error.InvalidSchedule, hw.verifyMultiLaneDagSchedulePoint(Node, CF, a, &cf, &d, p, 3));
    p.metrics = saved;
    p.metrics.peak_regs += 1;
    try t.expectError(error.InvalidSchedule, hw.verifyMultiLaneDagSchedulePoint(Node, CF, a, &cf, &d, p, 3));
    p.metrics = saved;
    p.metrics.peak_live_values += 1;
    try t.expectError(error.InvalidSchedule, hw.verifyMultiLaneDagSchedulePoint(Node, CF, a, &cf, &d, p, 3));
    p.metrics = saved;
    p.lanes[0] = 0;
    try t.expectError(error.StreamMaskViolation, hw.verifyMultiLaneDagSchedulePoint(Node, CF, a, &cf, &d, p, 3));
    p.lanes[0] = 2;
    try t.expectError(error.DependencyViolation, hw.verifyMultiLaneDagScheduleStrictOrdered(Node, CF, a, &cf, &d, &.{ 0, 0 }, &.{ 2, 0 }, &.{ 2, 2 }, &.{ 1, 0 }, 3));
    var independent = try dagOf(a, &.{ .{ .tag = 0, .d = 2, .lane_mask = 8 }, .{ .tag = 1, .d = 2, .lane_mask = 8 } }, &.{ 0, 1 });
    defer independent.deinit(a);
    try t.expectError(error.StreamOverlapViolation, hw.verifyMultiLaneDagScheduleStrictOrdered(Node, CF, a, &cf, &independent, &.{ 0, 0 }, &.{ 2, 2 }, &.{ 3, 3 }, &.{ 0, 1 }, 4));
    try t.expectError(error.InvalidStreams, hw.extractMultiLaneParetoOptimal(Node, CF, a, &d, &cf, .{ .num_lanes = 0 }));
    try t.expectError(error.InvalidStreams, hw.extractMultiLaneParetoOptimal(Node, CF, a, &d, &cf, .{ .num_lanes = 9 }));
    const old_mask = d.nodes.items[0].lane_mask;
    d.nodes.items[0].lane_mask = 0;
    try t.expectError(error.InvalidStreams, hw.extractMultiLaneParetoOptimal(Node, CF, a, &d, &cf, .{ .num_lanes = 3 }));
    d.nodes.items[0].lane_mask = old_mask;
    d.nodes.items[0].lane_durations = @splat(1.0);
    d.nodes.items[0].lane_durations.?[7] = std.math.nan(f64);
    try t.expectError(error.InvalidCost, hw.extractMultiLaneParetoOptimal(Node, CF, a, &d, &cf, .{ .num_lanes = 3 }));
    d.nodes.items[0].lane_durations = null;
    d.nodes.items[0].kids = .init(&.{Id.fromIndex(1)});
    try t.expectError(error.CycleDetected, hw.extractMultiLaneParetoOptimal(Node, CF, a, &d, &cf, .{ .num_lanes = 3 }));
}

test "G35 multi-lane B1/B2 decimal traps and binade-safe precision fallback / exactness caps" {
    const a = t.allocator;
    const cf = CF{};
    var d = try dagOf(a, &.{ .{ .tag = 0, .d = 0.7, .lane_mask = 1 }, .{ .tag = 1, .d = 0.1, .lane_mask = 1, .kids = .init(&.{Id.fromIndex(2)}) }, .{ .tag = 2, .d = 0.4, .lane_mask = 1 }, .{ .tag = 3, .d = 2.6, .sb = 1000, .sr = 100, .lane_mask = 1, .kids = .init(&.{ Id.fromIndex(0), Id.fromIndex(1) }) }, .{ .tag = 4, .d = 1.3, .lane_mask = 2 }, .{ .tag = 5, .d = 2.5, .lane_mask = 2, .kids = .init(&.{Id.fromIndex(4)}) }, .{ .tag = 6, .d = 0.5, .sb = 1000, .sr = 100, .lane_mask = 2, .kids = .init(&.{Id.fromIndex(5)}) }, .{ .tag = 7, .d = 1.3, .lane_mask = 4 } }, &.{ 3, 6, 7 });
    defer d.deinit(a);
    for ([_]u8{ 3, 4, 8 }) |m| for ([_]hw.ParetoObjectives{ .makespan_scratch, .makespan_scratch_regs }) |obj| try compare(a, &d, .{ .num_lanes = m, .objectives = obj, .max_states = 0, .max_frontier_points = 0 });
    var b2 = try dagOf(a, &.{ .{ .tag = 0, .d = 2.2, .r = 60, .lane_mask = 1 }, .{ .tag = 1, .d = 0.1, .lane_mask = 1, .kids = .init(&.{ Id.fromIndex(2), Id.fromIndex(3) }) }, .{ .tag = 2, .d = 0.3, .lane_mask = 1, .kids = .init(&.{Id.fromIndex(3)}) }, .{ .tag = 3, .d = 0, .r = 50, .lane_mask = 1 }, .{ .tag = 4, .d = 10, .lane_mask = 4 } }, &.{ 0, 1, 4 });
    defer b2.deinit(a);
    try compare(a, &b2, .{ .num_lanes = 3, .max_states = 0, .max_frontier_points = 0 });
    var extreme = try dagOf(a, &.{ .{ .tag = 0, .d = 0.001, .lane_mask = 1 }, .{ .tag = 1, .d = 4503599627370496.0, .lane_mask = 1 } }, &.{ 0, 1 });
    defer extreme.deinit(a);
    var er = try hw.extractMultiLaneParetoOptimal(Node, CF, a, &extreme, &cf, .{ .num_lanes = 8, .max_states = 0, .max_frontier_points = 0 });
    defer er.deinit(a);
    try t.expect(er.points.len > 0 and er.precision_fallback and !er.is_exact and !er.search_complete);
    var bounded = try hw.extractMultiLaneParetoOptimal(Node, CF, a, &b2, &cf, .{ .num_lanes = 3, .max_states = 1 });
    defer bounded.deinit(a);
    try t.expect(bounded.hit_limit and !bounded.is_exact);
    var nonhit = try hw.extractMultiLaneParetoOptimal(Node, CF, a, &b2, &cf, .{ .num_lanes = 3, .max_states = 512 });
    defer nonhit.deinit(a);
    try t.expect(!nonhit.is_exact and !nonhit.search_complete);
    var multi = try dagOf(a, &.{ .{ .tag = 0, .d = 2, .sb = 10 }, .{ .tag = 1, .d = 2, .sb = 10 } }, &.{ 0, 1 });
    defer multi.deinit(a);
    var truncated = try hw.extractMultiLaneParetoOptimal(Node, CF, a, &multi, &cf, .{ .num_lanes = 3, .max_states = 0, .max_frontier_points = 1 });
    defer truncated.deinit(a);
    try t.expect(truncated.frontier_truncated and !truncated.is_exact);
}

const Owned = struct {
    data: Node,
    label: []u8,
    pub fn children(self: *const @This()) []const Id {
        return self.data.children();
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.data.childrenMut();
    }
    pub fn clone(self: @This(), a: A) !@This() {
        return .{ .data = self.data, .label = try a.dupe(u8, self.label) };
    }
    pub fn deinit(self: *@This(), a: A) void {
        a.free(self.label);
    }
    pub fn matches(x: @This(), y: @This()) bool {
        return std.meta.eql(x.data, y.data) and std.mem.eql(u8, x.label, y.label);
    }
};
fn oomFixture(a: A) !void {
    const cf = CF{};
    var g = eg.EGraph(Owned, eg.NoAnalysis).init(a);
    defer g.deinit();
    const put = struct {
        fn add(g_: *@TypeOf(g), a_: A, nd: Node, label: []const u8) !Id {
            var x = Owned{ .data = nd, .label = try a_.dupe(u8, label) };
            defer x.deinit(a_);
            return g_.add(x);
        }
    }.add;
    const fused = try put(&g, a, .{ .tag = 0, .d = 9, .b = 1, .sb = 1 }, "fused");
    const x = try put(&g, a, .{ .tag = 1, .d = 3, .b = 2, .sb = 10 }, "x");
    const y = try put(&g, a, .{ .tag = 2, .d = 4, .b = 2, .sb = 10 }, "y");
    const join = try put(&g, a, .{ .tag = 3, .d = 0, .b = 1, .kids = .init(&.{ x, y }) }, "join");
    _ = try g.union_(fused, join);
    _ = try g.rebuild();
    var dag = eg.DagExpr(Owned){};
    defer dag.deinit(a);
    try dag.nodes.ensureTotalCapacity(a, 1);
    dag.nodes.appendAssumeCapacity(.{ .data = .{ .tag = 0, .d = 9, .b = 1, .sb = 1 }, .label = try a.dupe(u8, "fused") });
    try dag.roots.append(a, Id.fromIndex(0));
    var fixed = try hw.extractMultiLaneParetoOptimal(Owned, CF, a, &dag, &cf, .{ .num_lanes = 3, .max_states = 0, .max_frontier_points = 0 });
    defer fixed.deinit(a);
    try t.expect(fixed.is_exact);
    const ops = try serialOps(a, Owned, &dag, 3);
    defer a.free(ops);
    const bp = hy.HybridHwParetoPoint(Owned){ .dag = dag, .schedule = ops, .cost = 9, .peak_bytes = 2, .makespan = 9 };
    var result = try hy.refineHybridHwMultiLanePareto(Owned, eg.NoAnalysis, CF, a, &g, &.{fused}, &bp, &cf, .{ .scheduling = .{ .num_lanes = 3, .max_states = 0, .max_frontier_points = 0 }, .max_choice_classes = 0, .max_candidates = 0, .max_frontier_points = 2 });
    defer result.deinit(a);
    try t.expect(result.frontier_truncated and !result.is_exact and result.witness_validated);
}
test "G35 exhaustive allocation-failure safety: multi-lane fixed DAG and co-selection, heap payloads and eviction" {
    try oomFixture(t.allocator);
    try t.checkAllAllocationFailures(t.allocator, oomFixture, .{});
}
