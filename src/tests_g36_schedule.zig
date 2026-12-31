//! Independent event oracle: no memo/bounds/symmetry, including transfer arrivals.
const std = @import("std");
const t = std.testing;
const eg = @import("root.zig");
const hw = @import("extract_schedule.zig");
const A = std.mem.Allocator;
const Id = eg.Id;
const Node = struct {
    tag: u32 = 0,
    d: f64 = 1,
    b: u64 = 0,
    sb: u64 = 0,
    r: u32 = 0,
    sr: u32 = 0,
    lane_mask: u8 = 255,
    lane_durations: ?[8]f64 = null,
    kids: eg.language.SmallIds(3) = .{},
    pub fn children(self: *const @This()) []const Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.kids.sliceMut();
    }
};
const CF = struct {
    pub const Cost = f64;
    pub fn nodeCost(_: *const @This(), n: *const Node) f64 {
        return n.d;
    }
    pub fn outputBytes(_: *const @This(), n: *const Node) u64 {
        return n.b;
    }
    pub fn scratchBytes(_: *const @This(), n: *const Node) u64 {
        return n.sb;
    }
    pub fn outputRegs(_: *const @This(), n: *const Node) u32 {
        return n.r;
    }
    pub fn scratchRegs(_: *const @This(), n: *const Node) u32 {
        return n.sr;
    }
    pub fn laneMask(_: *const @This(), n: *const Node) u8 {
        return n.lane_mask;
    }
    pub fn laneDurations(_: *const @This(), n: *const Node) ?[8]f64 {
        return n.lane_durations;
    }
};
fn dagOf(a: A, nodes: []const Node, roots: []const u32) !eg.DagExpr(Node) {
    var d = eg.DagExpr(Node){};
    errdefer d.deinit(a);
    try d.nodes.appendSlice(a, nodes);
    for (roots) |r| try d.roots.append(a, Id.fromIndex(r));
    return d;
}
fn latency(spec: eg.MultiLaneSpec, src: u8, dst: u8, bytes: u64) f64 {
    return if (src == dst) 0 else spec.inter_lane_latency[src][dst] + spec.bytes_per_byte * @as(f64, @floatFromInt(bytes));
}
fn active(spec: eg.MultiLaneSpec) bool {
    if (spec.max_sync_events != null or spec.bytes_per_byte != 0) return true;
    for (spec.inter_lane_latency) |row| for (row) |v| if (v != 0) return true;
    return false;
}
fn duration(n: Node, l: u8) f64 {
    return if (n.lane_durations) |ds| ds[l] else n.d;
}
fn dominates(obj: hw.ParetoObjectives, x: hw.HwScheduleMetrics, y: hw.HwScheduleMetrics) bool {
    if (x.makespan > y.makespan or x.peak_bytes > y.peak_bytes or (obj == .makespan_scratch_regs and x.peak_regs > y.peak_regs)) return false;
    if (x.makespan < y.makespan or x.peak_bytes < y.peak_bytes or (obj == .makespan_scratch_regs and x.peak_regs < y.peak_regs)) return true;
    if (x.cost != y.cost) return x.cost < y.cost;
    if (x.peak_regs != y.peak_regs) return x.peak_regs < y.peak_regs;
    if (x.peak_live_values != y.peak_live_values) return x.peak_live_values < y.peak_live_values;
    return x.sync_events <= y.sync_events;
}
fn insert(a: A, fr: *std.ArrayList(hw.HwScheduleMetrics), m: hw.HwScheduleMetrics, obj: hw.ParetoObjectives) !void {
    for (fr.items) |x| if (dominates(obj, x, m)) return;
    var keep: usize = 0;
    for (fr.items) |x| if (!dominates(obj, m, x)) {
        fr.items[keep] = x;
        keep += 1;
    };
    fr.items.len = keep;
    try fr.append(a, m);
}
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

const State = struct { status: [8]u8 = @splat(0), live: [8]bool = @splat(false), ends: [8]f64 = @splat(0), lanes: [8]u8 = @splat(0), uses: [8]u32 = @splat(0), bytes: u64 = 0, regs: u32 = 0, vals: u32 = 0, pb: u64 = 0, pr: u32 = 0, pv: u32 = 0, done: usize = 0, now: f64 = 0, events: u32 = 0 };
const Oracle = struct {
    a: A,
    dag: *const eg.DagExpr(Node),
    cfg: eg.MultiLaneParetoConfig,
    pinned: [8]bool = @splat(false),
    fr: std.ArrayList(hw.HwScheduleMetrics) = .empty,
    fn ready(self: *const @This(), s: State, u: usize) bool {
        if (s.status[u] != 0) return false;
        for (self.dag.nodes.items[u].children()) |c| if (s.status[c.index()] != 2) return false;
        return true;
    }
    fn arrival(self: *const @This(), s: State, u: usize, l: u8) f64 {
        var time: f64 = 0;
        for (self.dag.nodes.items[u].children()) |c| {
            const v = c.index();
            time = @max(time, s.ends[v] + latency(self.cfg.transfers, s.lanes[v], l, self.dag.nodes.items[v].b));
        }
        return time;
    }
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
        const kids = nd.children();
        for (kids, 0..) |c, i| {
            if (std.mem.indexOfScalar(Id, kids[0..i], c) != null) continue;
            const v = c.index();
            s.uses[v] -= 1;
            if (s.uses[v] == 0 and !self.pinned[v]) self.release(s, v);
        }
        if (s.uses[u] == 0 and !self.pinned[u]) self.release(s, u);
    }
    fn dfs(self: *@This(), s: State) !void {
        if (s.done == self.dag.nodes.items.len) {
            var ds: [72]f64 = undefined;
            var count: usize = 0;
            for (self.dag.nodes.items, 0..) |n, u| {
                ds[count] = duration(n, s.lanes[u]);
                count += 1;
                const kids = n.children();
                for (kids, 0..) |c, i| {
                    if (std.mem.indexOfScalar(Id, kids[0..i], c) != null) continue;
                    ds[count] = latency(self.cfg.transfers, s.lanes[c.index()], s.lanes[u], self.dag.nodes.items[c.index()].b);
                    count += 1;
                }
            }
            if (s.now > self.cfg.makespan_budget) return;
            try insert(self.a, &self.fr, .{ .makespan = s.now, .cost = costReference(ds[0..count]), .peak_bytes = s.pb, .peak_regs = s.pr, .peak_live_values = s.pv, .sync_events = s.events }, self.cfg.objectives);
            return;
        }
        for (self.dag.nodes.items, 0..) |n, u| {
            if (!self.ready(s, u)) continue;
            for (0..self.cfg.num_lanes) |l_| {
                const l: u8 = @intCast(l_);
                if (n.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l))) == 0) continue;
                var occupied = false;
                for (s.status, 0..) |st, v| if (st == 1 and s.lanes[v] == l) {
                    occupied = true;
                    break;
                };
                if (occupied or self.arrival(s, u, l) > s.now) continue;
                var events = s.events;
                const kids = n.children();
                if (active(self.cfg.transfers)) for (kids, 0..) |c, i| {
                    if (std.mem.indexOfScalar(Id, kids[0..i], c) == null and s.lanes[c.index()] != l) events += 1;
                };
                if (self.cfg.transfers.max_sync_events) |cap| if (events > cap) continue;
                var q = s;
                q.events = events;
                q.bytes += n.b + n.sb;
                q.regs += n.r + n.sr;
                q.vals += 1;
                if (q.bytes > self.cfg.memory_budget or q.regs > self.cfg.register_budget or q.vals > self.cfg.max_live_values) continue;
                q.pb = @max(q.pb, q.bytes);
                q.pr = @max(q.pr, q.regs);
                q.pv = @max(q.pv, q.vals);
                q.status[u] = 1;
                q.live[u] = true;
                q.lanes[u] = l;
                q.ends[u] = q.now + duration(n, l);
                if (duration(n, l) == 0) self.finish(&q, u);
                try self.dfs(q);
            }
        }
        var next = std.math.inf(f64);
        for (self.dag.nodes.items, 0..) |n, u| {
            if (s.status[u] == 1) next = @min(next, s.ends[u]);
            if (self.ready(s, u)) for (0..self.cfg.num_lanes) |l| {
                if (n.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l))) == 0) continue;
                const time = self.arrival(s, u, @intCast(l));
                if (time > s.now) next = @min(next, time);
            };
        }
        if (std.math.isFinite(next) and next > s.now) {
            var q = s;
            q.now = next;
            for (self.dag.nodes.items, 0..) |_, u| if (q.status[u] == 1 and q.ends[u] == next) self.finish(&q, u);
            try self.dfs(q);
        }
    }
};
fn oracle(a: A, dag: *const eg.DagExpr(Node), cfg: eg.MultiLaneParetoConfig) ![]hw.HwScheduleMetrics {
    var o = Oracle{ .a = a, .dag = dag, .cfg = cfg };
    errdefer o.fr.deinit(a);
    for (dag.roots.items) |r| o.pinned[r.index()] = true;
    var s = State{};
    for (dag.nodes.items) |n| {
        const kids = n.children();
        for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) {
            s.uses[c.index()] += 1;
        };
    }
    try o.dfs(s);
    std.mem.sort(hw.HwScheduleMetrics, o.fr.items, {}, struct {
        fn lt(_: void, x: hw.HwScheduleMetrics, y: hw.HwScheduleMetrics) bool {
            return hw.paretoBetterMetrics(x, y);
        }
    }.lt);
    return o.fr.toOwnedSlice(a);
}
fn compare(a: A, d: *const eg.DagExpr(Node), cfg: eg.MultiLaneParetoConfig) !void {
    const gold = try oracle(a, d, cfg);
    defer a.free(gold);
    const cf = CF{};
    var r = try eg.extractMultiLaneParetoOptimal(Node, CF, a, d, &cf, cfg);
    defer r.deinit(a);
    if (!r.is_exact or r.points.len != gold.len) {
        std.debug.print("G36 oracle mismatch M={d} gold={any} got={any} exact={} PF={}\n", .{ cfg.num_lanes, gold, r.points, r.is_exact, r.precision_fallback });
        return error.FrontierMismatch;
    }
    for (r.points, gold) |*p, g| {
        try t.expectEqual(g, p.metrics);
        _ = try eg.verifyMultiLaneDagSchedulePoint(Node, CF, a, &cf, d, p, cfg);
    }
}
fn config(m: u8, decimal: bool) eg.MultiLaneParetoConfig {
    var cfg = eg.MultiLaneParetoConfig{ .num_lanes = m, .max_states = 0, .max_frontier_points = 0, .homogeneous_lane_groups = @splat(0) };
    for (0..m) |i| for (0..m) |j| if (i != j) {
        cfg.transfers.inter_lane_latency[i][j] = if (decimal) @as(f64, @floatFromInt((i + 2 * j) % 3 + 1)) / 10 else @as(f64, @floatFromInt((i + 2 * j) % 3 + 1));
    };
    cfg.transfers.bytes_per_byte = if (decimal) 0.01 else 0.25;
    return cfg;
}

test "G36 transfer frontier oracle: 60 integer/decimal DAGs M=1..8, diamonds and event caps" {
    const a = t.allocator;
    var rng = std.Random.DefaultPrng.init(0x6736_7777);
    const random = rng.random();
    for (0..60) |case| {
        const m: u8 = @intCast(case % 8 + 1);
        const decimal = case >= 30;
        var nodes: [5]Node = undefined;
        for (&nodes, 0..) |*n, u| {
            n.* = .{ .tag = @intCast(u), .d = if (decimal) @as(f64, @floatFromInt(random.uintLessThan(u8, 10))) / 10 else @as(f64, @floatFromInt(random.uintLessThan(u8, 4))), .b = random.uintLessThan(u8, 5), .sb = random.uintLessThan(u8, 4), .r = random.uintLessThan(u8, 3), .sr = random.uintLessThan(u8, 3), .lane_mask = if (case % 3 == 0) @as(u8, 1) << @as(u3, @intCast(u % m)) else 255 };
            if (m > 3 and case % 3 != 0) n.lane_mask = (@as(u8, 1) << @as(u3, @intCast(random.uintLessThan(u8, m)))) | (@as(u8, 1) << @as(u3, @intCast(random.uintLessThan(u8, m))));
            if (u == 1 or u == 2) n.kids = .init(&.{Id.fromIndex(0)});
            if (u == 3) n.kids = .init(&.{ Id.fromIndex(1), Id.fromIndex(2) });
            if (u == 4) n.kids = .init(&.{Id.fromIndex(3)});
            if (case % 4 == 0) {
                var ds: [8]f64 = undefined;
                for (&ds, 0..) |*v, l| v.* = n.d + @as(f64, @floatFromInt(l % 3)) * (if (decimal) @as(f64, 0.1) else 1);
                n.lane_durations = ds;
            }
        }
        var dag = try dagOf(a, &nodes, &.{4});
        defer dag.deinit(a);
        for ([_]hw.ParetoObjectives{ .makespan_scratch, .makespan_scratch_regs }) |obj| {
            var cfg = config(m, decimal);
            cfg.objectives = obj;
            if (case % 5 == 0) cfg.transfers.max_sync_events = @intCast(case % 4);
            if (case % 7 == 0) cfg.memory_budget = 10;
            if (case % 11 == 0) cfg.register_budget = 7;
            try compare(a, &dag, cfg);
            cfg.enable_lane_symmetry = false;
            cfg.enable_dominance_pruning = false;
            try compare(a, &dag, cfg);
        }
    }
}

test "G36 completed producer origins: event-cap and payload symmetry diamond escape" {
    const a = t.allocator;
    const cf = CF{};
    var d = try dagOf(a, &.{
        .{ .tag = 0, .d = 1, .b = 1, .lane_mask = 3 },
        .{ .tag = 1, .d = 2, .b = 1, .lane_mask = 3 },
        .{ .tag = 2, .d = 10, .lane_mask = 4 },
        .{ .tag = 3, .d = 3, .lane_mask = 3, .kids = .init(&.{ Id.fromIndex(0), Id.fromIndex(2) }) },
        .{ .tag = 4, .d = 4, .lane_mask = 3, .kids = .init(&.{Id.fromIndex(1)}) },
    }, &.{ 3, 4 });
    defer d.deinit(a);
    var cfg = eg.MultiLaneParetoConfig{ .num_lanes = 3, .max_states = 0, .max_frontier_points = 0, .homogeneous_lane_groups = @splat(0), .transfers = .{ .max_sync_events = 1 } };
    for (0..2) |mode| {
        if (mode == 1) {
            cfg.transfers.max_sync_events = null;
            cfg.transfers.bytes_per_byte = 2;
        }
        try compare(a, &d, cfg);
        var result = try eg.extractMultiLaneParetoOptimal(Node, CF, a, &d, &cf, cfg);
        defer result.deinit(a);
        try t.expectEqual(@as(f64, 13), result.points[0].metrics.makespan);
        try t.expectEqual(@as(f64, 20), result.points[0].metrics.cost);
        try t.expectEqual(@as(u32, 1), result.points[0].metrics.sync_events);
        try t.expectEqual(@as(usize, 0), result.pruned_symmetry);
    }
    // Full eight-lane affinity, not only sparse masks on the wide random DAGs.
    var full = try dagOf(a, &.{ .{ .d = 1, .b = 2 }, .{ .d = 2, .b = 1, .kids = .init(&.{Id.fromIndex(0)}) }, .{ .d = 0, .b = 1, .kids = .init(&.{Id.fromIndex(1)}) } }, &.{2});
    defer full.deinit(a);
    try compare(a, &full, config(8, true));
}

test "G36 strict transfer/event certificate, pending-arrival clock and unsafe symmetry negatives" {
    const a = t.allocator;
    const cf = CF{};
    var d = try dagOf(a, &.{ .{ .tag = 0, .d = 2, .b = 8, .lane_mask = 1 }, .{ .tag = 1, .d = 1, .lane_mask = 2, .kids = .init(&.{ Id.fromIndex(0), Id.fromIndex(0) }) } }, &.{1});
    defer d.deinit(a);
    var cfg = config(2, false);
    cfg.transfers.inter_lane_latency[0][1] = 3;
    cfg.transfers.bytes_per_byte = 0.5;
    cfg.transfers.max_sync_events = 1;
    var r = try eg.extractMultiLaneParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer r.deinit(a);
    try t.expect(r.is_exact);
    try t.expectEqual(@as(usize, 1), r.points.len);
    const p = &r.points[0];
    try t.expectEqual(@as(f64, 10), p.metrics.makespan);
    try t.expectEqual(@as(f64, 10), p.metrics.cost);
    try t.expectEqual(@as(u32, 1), p.metrics.sync_events);
    try t.expectEqual(@as(f64, 9), p.start_times[1]);
    p.metrics.sync_events = 0;
    try t.expectError(error.InvalidSchedule, eg.verifyMultiLaneDagSchedulePoint(Node, CF, a, &cf, &d, p, cfg));
    p.metrics.sync_events = 1;
    const end = p.end_times[1];
    p.start_times[1] = 2;
    p.end_times[1] = 3;
    try t.expectError(error.DependencyViolation, eg.verifyMultiLaneDagSchedulePoint(Node, CF, a, &cf, &d, p, cfg));
    p.start_times[1] = 9;
    p.end_times[1] = end;
    cfg.transfers.max_sync_events = 0;
    try t.expectError(error.InfeasibleBudget, eg.verifyMultiLaneDagSchedulePoint(Node, CF, a, &cf, &d, p, cfg));
    try compare(a, &d, cfg);
    cfg.transfers.max_sync_events = null;
    cfg.transfers.inter_lane_latency[7][6] = std.math.nan(f64);
    try t.expectError(error.InvalidCost, eg.extractMultiLaneParetoOptimal(Node, CF, a, &d, &cf, cfg));
    cfg.transfers.inter_lane_latency[7][6] = 0;
    cfg.transfers.inter_lane_latency[1][1] = 1;
    try t.expectError(error.InvalidCost, eg.extractMultiLaneParetoOptimal(Node, CF, a, &d, &cf, cfg));
    // Both lanes are idle after the producer finishes on lane1. A cap0 must keep
    // consumer lane1, not incorrectly choose the lower-index idle lane0.
    var symmetric = try dagOf(a, &.{ .{ .d = 1, .lane_mask = 2 }, .{ .d = 1, .kids = .init(&.{Id.fromIndex(0)}) } }, &.{1});
    defer symmetric.deinit(a);
    var eventcfg = eg.MultiLaneParetoConfig{ .num_lanes = 2, .max_states = 0, .max_frontier_points = 0, .homogeneous_lane_groups = @splat(0), .transfers = .{ .max_sync_events = 0 } };
    try compare(a, &symmetric, eventcfg);
    eventcfg.transfers.max_sync_events = null;
    eventcfg.transfers.bytes_per_byte = 1;
    try compare(a, &symmetric, eventcfg);
    var extreme = try dagOf(a, &.{ .{ .d = 1e300, .lane_mask = 1 }, .{ .d = 0, .lane_mask = 2, .kids = .init(&.{Id.fromIndex(0)}) } }, &.{1});
    defer extreme.deinit(a);
    var bad = config(2, true);
    bad.transfers.inter_lane_latency[0][1] = 1e-300;
    bad.transfers.bytes_per_byte = 0;
    var pf = try eg.extractMultiLaneParetoOptimal(Node, CF, a, &extreme, &cf, bad);
    defer pf.deinit(a);
    try t.expect(pf.precision_fallback and !pf.is_exact);
}

fn coFixture(a: A, all: bool) !void {
    const cf = CF{};
    var g = eg.EGraph(Node, eg.NoAnalysis).init(a);
    defer g.deinit();
    const input = try g.add(.{ .tag = 0, .d = 0, .lane_mask = 1 });
    const fused = try g.add(.{ .tag = 1, .d = 9, .b = 1, .sb = 1, .lane_mask = 1, .kids = .init(&.{input}) });
    const x = try g.add(.{ .tag = 2, .d = 3, .b = 10, .sb = 2, .lane_mask = 3, .kids = .init(&.{input}) });
    const y = try g.add(.{ .tag = 3, .d = 4, .b = 5, .sb = 2, .lane_mask = 3, .kids = .init(&.{input}) });
    const join = try g.add(.{ .tag = 4, .d = 0, .b = 1, .lane_mask = 3, .kids = .init(&.{ x, y }) });
    _ = try g.union_(fused, join);
    _ = try g.rebuild();
    var base = try dagOf(a, &.{ .{ .tag = 0, .d = 0, .lane_mask = 1 }, .{ .tag = 1, .d = 9, .b = 1, .sb = 1, .lane_mask = 1, .kids = .init(&.{Id.fromIndex(0)}) } }, &.{1});
    defer base.deinit(a);
    const ops_ = try a.dupe(eg.HybridHwOp, &.{ .{ .node_idx = 0, .stream = 0, .start_time = 0, .end_time = 0 }, .{ .node_idx = 1, .stream = 0, .start_time = 0, .end_time = 9 } });
    defer a.free(ops_);
    const bp = eg.HybridHwParetoPoint(Node){ .dag = base, .schedule = ops_, .cost = 9, .makespan = 9, .peak_bytes = 2 };
    var split = try dagOf(a, &.{ .{ .tag = 0, .d = 0, .lane_mask = 1 }, .{ .tag = 2, .d = 3, .b = 10, .sb = 2, .lane_mask = 3, .kids = .init(&.{Id.fromIndex(0)}) }, .{ .tag = 3, .d = 4, .b = 5, .sb = 2, .lane_mask = 3, .kids = .init(&.{Id.fromIndex(0)}) }, .{ .tag = 4, .d = 0, .b = 1, .lane_mask = 3, .kids = .init(&.{ Id.fromIndex(1), Id.fromIndex(2) }) } }, &.{3});
    defer split.deinit(a);
    for ([_]u8{ 1, 2, 4, 8 }) |m| for ([_]u32{ 0, 1, 4 }) |cap| {
        if (!all and (m != 2 or cap != 4)) continue;
        const cfg = config(m, true);
        var mc = cfg;
        mc.transfers.max_sync_events = cap;
        var gold: std.ArrayList(hw.HwScheduleMetrics) = .empty;
        defer gold.deinit(a);
        for ([_]*const eg.DagExpr(Node){ &base, &split }) |dag| {
            const fr = try oracle(a, dag, mc);
            defer a.free(fr);
            for (fr) |p| try insert(a, &gold, p, mc.objectives);
        }
        var result = try eg.refineHybridHwMultiLanePareto(Node, eg.NoAnalysis, CF, a, &g, &.{fused}, &bp, &cf, .{ .scheduling = mc, .max_choice_classes = 0, .max_candidates = 0, .max_frontier_points = 0 });
        defer result.deinit(a);
        try t.expect(result.is_exact and result.search_complete);
        try t.expectEqual(@as(usize, 2), result.candidates_evaluated);
        try t.expectEqual(gold.items.len, result.points.len);
        for (result.points) |*p| {
            var match = false;
            for (gold.items) |q| {
                if (std.meta.eql(p.metrics, q)) match = true;
            }
            try t.expect(match);
            try eg.verifyDagEGraphEquivalence(Node, eg.NoAnalysis, a, &g, &.{fused}, &p.point.dag);
            var starts: [8]f64 = undefined;
            var ends: [8]f64 = undefined;
            var lanes: [8]u8 = undefined;
            var order: [8]u32 = undefined;
            const n = p.point.dag.nodes.items.len;
            for (p.point.schedule, 0..) |op, pos| {
                starts[op.node_idx] = op.start_time;
                ends[op.node_idx] = op.end_time;
                lanes[op.node_idx] = op.stream;
                order[pos] = op.node_idx;
            }
            const certificate = eg.MultiLaneParetoPoint{ .metrics = p.metrics, .semantic_digest = p.semantic_digest, .order = order[0..n], .lanes = lanes[0..n], .start_times = starts[0..n], .end_times = ends[0..n], .witness_validated = true };
            _ = try eg.verifyMultiLaneDagSchedulePoint(Node, CF, a, &cf, &p.point.dag, &certificate, mc);
        }
    };
}
test "G36 E-Graph x transfer/event co-selection oracle: 12 model/cap combinations" {
    try coFixture(t.allocator, true);
}
fn oomFixture(a: A) !void {
    var d = try dagOf(a, &.{ .{ .d = 1, .b = 4 }, .{ .d = 3, .b = 3, .kids = .init(&.{Id.fromIndex(0)}) }, .{ .d = 2, .b = 3, .kids = .init(&.{Id.fromIndex(0)}) }, .{ .d = 0, .kids = .init(&.{ Id.fromIndex(1), Id.fromIndex(2) }) } }, &.{3});
    defer d.deinit(a);
    const cf = CF{};
    var cfg = config(3, false);
    cfg.max_frontier_points = 1;
    var r = try eg.extractMultiLaneParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer r.deinit(a);
    try coFixture(a, false);
}
test "G36 exhaustive OOM: transfer fixed-DAG/co-selection and frontier eviction" {
    try t.checkAllAllocationFailures(t.allocator, oomFixture, .{});
}

test "G36 v2 150-DAG active/inactive transfer symmetry on-off bit-exact frontier fuzz" {
    const a = t.allocator;
    const cf = CF{};
    var prng = std.Random.DefaultPrng.init(0x36_2026_51_150);
    const random = prng.random();
    for (0..150) |case| {
        const m: u8 = @intCast(case % 8 + 1);
        var nodes: [4]Node = undefined;
        for (&nodes, 0..) |*n, u| {
            n.* = .{ .tag = @intCast(u), .d = @as(f64, @floatFromInt(random.uintLessThan(u8, 20))) / 10, .b = random.uintLessThan(u8, 5), .sb = random.uintLessThan(u8, 4), .r = random.uintLessThan(u8, 3), .sr = random.uintLessThan(u8, 3), .lane_mask = (@as(u8, 1) << @as(u3, @intCast(random.uintLessThan(u8, m)))) | (@as(u8, 1) << @as(u3, @intCast(random.uintLessThan(u8, m)))) };
            if (u > 0 and case % 3 != 0) n.kids = .init(&.{Id.fromIndex(random.uintLessThan(usize, u))});
            if (u == 3 and case % 5 == 0) n.kids = .init(&.{ Id.fromIndex(1), Id.fromIndex(2) });
        }
        var d = try dagOf(a, &nodes, &.{3});
        defer d.deinit(a);
        var cfg = config(m, true);
        if (case % 4 == 0) cfg.transfers = .{} else if (case % 4 == 1) cfg.transfers = .{ .max_sync_events = 3 };
        cfg.objectives = if (case % 2 == 0) .makespan_scratch else .makespan_scratch_regs;
        var on = try eg.extractMultiLaneParetoOptimal(Node, CF, a, &d, &cf, cfg);
        defer on.deinit(a);
        cfg.enable_lane_symmetry = false;
        var off = try eg.extractMultiLaneParetoOptimal(Node, CF, a, &d, &cf, cfg);
        defer off.deinit(a);
        try t.expect(on.is_exact and off.is_exact);
        try t.expectEqual(off.points.len, on.points.len);
        for (on.points, off.points) |*x, *y| {
            try t.expectEqual(y.metrics, x.metrics);
            _ = try eg.verifyMultiLaneDagSchedulePoint(Node, CF, a, &cf, &d, x, cfg);
        }
    }
}
