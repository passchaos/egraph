const std = @import("std");
const t = std.testing;
const eg = @import("root.zig");
const rem = @import("extract_remat.zig");
const hw = @import("extract_schedule.zig");
const Id = eg.Id;
const A = std.mem.Allocator;
const Node = struct {
    tag: u32 = 0,
    d: f64 = 1,
    b: u64 = 0,
    sb: u64 = 0,
    r: u32 = 0,
    sr: u32 = 0,
    lane_mask: u8 = 1,
    lane_durations: ?[8]f64 = null,
    can_remat: bool = false,
    side_effecting: bool = false,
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
};
fn dagOf(a: A, nodes: []const Node, roots: []const u32) !eg.DagExpr(Node) {
    var d = eg.DagExpr(Node){};
    errdefer d.deinit(a);
    try d.nodes.appendSlice(a, nodes);
    for (roots) |r| try d.roots.append(a, Id.fromIndex(r));
    return d;
}
fn fixture(a: A) !eg.DagExpr(Node) {
    return dagOf(a, &.{ .{ .tag = 0, .d = 1, .b = 100, .r = 10, .can_remat = true }, .{ .tag = 1, .d = 1, .kids = .init(&.{Id.fromIndex(0)}) }, .{ .tag = 2, .d = 5, .sb = 150, .sr = 15, .kids = .init(&.{Id.fromIndex(1)}) }, .{ .tag = 3, .d = 1, .kids = .init(&.{ Id.fromIndex(0), Id.fromIndex(2) }) } }, &.{3});
}
fn config() eg.RematScheduleConfig {
    return .{ .scheduling = .{ .num_lanes = 1, .max_states = 0, .max_frontier_points = 0 }, .max_expansions = 0, .max_total_states = 0 };
}
test "G37 rematerialization makes tight scratch/register scheduling feasible" {
    const a = t.allocator;
    const cf = CF{};
    var d = try fixture(a);
    defer d.deinit(a);
    var cfg = config();
    cfg.scheduling.memory_budget = 200;
    cfg.scheduling.register_budget = 20;
    var old = try eg.extractMultiLaneParetoOptimal(Node, CF, a, &d, &cf, cfg.scheduling);
    defer old.deinit(a);
    try t.expect(old.is_exact and old.points.len == 0);
    var r = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer r.deinit(a);
    try t.expect(r.is_exact);
    try t.expectEqual(@as(usize, 1), r.points.len);
    const p = &r.points[0];
    try t.expectEqual(@as(f64, 9), p.metrics.makespan);
    try t.expectEqual(@as(f64, 9), p.metrics.cost);
    try t.expectEqual(@as(u64, 150), p.metrics.peak_bytes);
    try t.expectEqual(@as(u32, 15), p.metrics.peak_regs);
    try t.expectEqual(@as(u32, 1), p.recomputations);
    _ = try eg.verifyRematScheduleStrict(Node, CF, a, &d, &cf, p, cfg);
    cfg.scheduling.memory_budget = std.math.maxInt(u64);
    cfg.scheduling.register_budget = std.math.maxInt(u32);
    var all = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer all.deinit(a);
    try t.expect(all.is_exact);
    try t.expectEqual(@as(usize, 2), all.points.len);
}
test "G37 exact u2176 timeline rounds once, not at each node" {
    const a = t.allocator;
    const cf = CF{};
    var d = try dagOf(a, &.{ .{ .d = 0.1 }, .{ .d = 0.2, .kids = .init(&.{Id.fromIndex(0)}) }, .{ .d = 0.3, .kids = .init(&.{Id.fromIndex(1)}) } }, &.{2});
    defer d.deinit(a);
    const cfg = config();
    var r = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer r.deinit(a);
    try t.expect(r.is_exact);
    try t.expectEqual(@as(f64, 0.6), r.points[0].metrics.makespan);
    try t.expectEqual(r.points[0].metrics.cost, r.points[0].metrics.makespan);
    _ = try eg.verifyRematScheduleStrict(Node, CF, a, &d, &cf, &r.points[0], cfg);
}

fn coFixture(a: A) !void {
    const cf = CF{};
    var g = eg.EGraph(Node, eg.NoAnalysis).init(a);
    defer g.deinit();
    const cheap = try g.add(.{ .tag = 0, .d = 1, .b = 100, .r = 10 });
    const alternate = try g.add(.{ .tag = 10, .d = 1, .b = 100, .r = 10, .can_remat = true });
    _ = try g.union_(cheap, alternate);
    const early = try g.add(.{ .tag = 1, .d = 1, .kids = .init(&.{cheap}) });
    const long = try g.add(.{ .tag = 2, .d = 5, .sb = 150, .sr = 15, .kids = .init(&.{early}) });
    const late = try g.add(.{ .tag = 3, .d = 1, .kids = .init(&.{ cheap, long }) });
    _ = try g.rebuild();
    var d = try fixture(a);
    defer d.deinit(a);
    d.nodes.items[0].can_remat = false;
    const ops = try a.dupe(eg.HybridHwOp, &.{ .{ .node_idx = 0, .stream = 0, .start_time = 0, .end_time = 1 }, .{ .node_idx = 1, .stream = 0, .start_time = 1, .end_time = 2 }, .{ .node_idx = 2, .stream = 0, .start_time = 2, .end_time = 7 }, .{ .node_idx = 3, .stream = 0, .start_time = 7, .end_time = 8 } });
    defer a.free(ops);
    const baseline = eg.HybridHwParetoPoint(Node){ .dag = d, .schedule = ops, .cost = 8, .makespan = 8, .peak_bytes = 250 };
    var cfg = config();
    cfg.scheduling.memory_budget = 200;
    cfg.scheduling.register_budget = 20;
    var r = try eg.refineHybridHwRematPareto(Node, eg.NoAnalysis, CF, a, &g, &.{late}, &baseline, &cf, .{ .scheduling = cfg, .max_choice_classes = 0, .max_candidates = 0, .max_frontier_points = 0 });
    defer r.deinit(a);
    try t.expect(r.is_exact and r.choice_space_complete);
    try t.expectEqual(@as(usize, 2), r.candidates_evaluated);
    try t.expectEqual(@as(usize, 1), r.points.len);
    try t.expectEqual(@as(f64, 9), r.points[0].metrics.makespan);
    try t.expectEqual(@as(u32, 1), r.points[0].recomputations);
    try eg.verifyDagEGraphEquivalence(Node, eg.NoAnalysis, a, &g, &.{late}, &r.points[0].source);
    _ = try eg.verifyRematScheduleStrict(Node, CF, a, &r.points[0].source, &cf, &r.points[0], cfg);
}
test "G37 E-Graph choice plus recomputation unlocks globally infeasible once-only scheduling" {
    try coFixture(t.allocator);
}
fn oomFixture(a: A) !void {
    const cf = CF{};
    var d = try fixture(a);
    defer d.deinit(a);
    var cfg = config();
    cfg.scheduling.max_frontier_points = 1;
    var r = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer r.deinit(a);
    try coFixture(a);
}
test "G37 exhaustive OOM for rematerialization, co-selection and frontier eviction" {
    try t.checkAllAllocationFailures(t.allocator, oomFixture, .{});
}

// Independent u2304 exact event oracle (no memo, bounds or partition generator).
fn referenceUnits(d: f64) u2304 {
    const bits: u64 = @bitCast(d);
    const e = (bits >> 52) & 2047;
    const sig = (bits & 0xfffffffffffff) | (if (e == 0) @as(u64, 0) else @as(u64, 1) << 52);
    return @as(u2304, sig) << @as(u12, @intCast(if (e == 0) 0 else e - 1));
}
fn referenceRound(units: u2304) f64 {
    if (units == 0) return 0;
    const len: usize = 2304 - @as(usize, @intCast(@clz(units)));
    if (len <= 52) return @bitCast(@as(u64, @intCast(units)));
    var shift: u12 = @intCast(len - 53);
    var mant: u64 = @intCast(units >> shift);
    if (shift > 0) {
        const tail = units - (@as(u2304, mant) << shift);
        const half = @as(u2304, 1) << (shift - 1);
        if (tail > half or (tail == half and mant & 1 != 0)) mant += 1;
    }
    if (mant == @as(u64, 1) << 53) {
        mant >>= 1;
        shift += 1;
    }
    return @bitCast((@as(u64, shift + 1) << 52) | (mant & 0xfffffffffffff));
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

const State = struct { status: [16]u8 = @splat(0), live: [16]bool = @splat(false), ends: [16]u2304 = @splat(0), lanes: [16]u8 = @splat(0), uses: [16]u32 = @splat(0), bytes: u64 = 0, regs: u32 = 0, vals: u32 = 0, pb: u64 = 0, pr: u32 = 0, pv: u32 = 0, done: usize = 0, now: u2304 = 0, positive_phase: bool = false, events: u32 = 0 };
const Oracle = struct {
    a: A,
    dag: *const eg.DagExpr(Node),
    cfg: eg.MultiLaneParetoConfig,
    pinned: [16]bool = @splat(false),
    fr: std.ArrayList(hw.HwScheduleMetrics) = .empty,
    fn ready(self: *const @This(), s: State, u: usize) bool {
        if (s.status[u] != 0) return false;
        for (self.dag.nodes.items[u].children()) |c| if (s.status[c.index()] != 2) return false;
        return true;
    }
    fn arrival(self: *const @This(), s: State, u: usize, l: u8) u2304 {
        var time: u2304 = 0;
        for (self.dag.nodes.items[u].children()) |c| {
            const v = c.index();
            time = @max(time, s.ends[v] + referenceUnits(latency(self.cfg.transfers, s.lanes[v], l, self.dag.nodes.items[v].b)));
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
            if (referenceRound(s.now) > self.cfg.makespan_budget) return;
            try insert(self.a, &self.fr, .{ .makespan = referenceRound(s.now), .cost = costReference(ds[0..count]), .peak_bytes = s.pb, .peak_regs = s.pr, .peak_live_values = s.pv, .sync_events = s.events }, self.cfg.objectives);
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
                if (occupied or self.arrival(s, u, l) > s.now or (duration(n, l) == 0 and s.positive_phase)) continue;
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
                q.ends[u] = q.now + referenceUnits(duration(n, l));
                if (duration(n, l) == 0) self.finish(&q, u) else q.positive_phase = true;
                try self.dfs(q);
            }
        }
        var next: u2304 = std.math.maxInt(u2304);
        for (self.dag.nodes.items, 0..) |n, u| {
            if (s.status[u] == 1) next = @min(next, s.ends[u]);
            if (self.ready(s, u)) for (0..self.cfg.num_lanes) |l| {
                if (n.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l))) == 0) continue;
                const time = self.arrival(s, u, @intCast(l));
                if (time > s.now) next = @min(next, time);
            };
        }
        if (next != std.math.maxInt(u2304) and next > s.now) {
            var q = s;
            q.now = next;
            q.positive_phase = false;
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

test "G37 independent exact-time remat Pareto oracle: 64 integer/decimal DAGs M=1..8" {
    const a = t.allocator;
    const cf = CF{};
    var prng = std.Random.DefaultPrng.init(0x37_2026_64);
    const random = prng.random();
    for (0..64) |case| {
        const m: u8 = @intCast(case % 8 + 1);
        const decimal = case >= 32;
        var d = try fixture(a);
        defer d.deinit(a);
        for (d.nodes.items, 0..) |*n, u| {
            n.d = if (decimal) @as(f64, @floatFromInt(random.uintLessThan(u8, 20))) / 10 else @as(f64, @floatFromInt(random.uintLessThan(u8, 4)));
            n.b = if (u == 0) random.uintLessThan(u8, 15) + 5 else random.uintLessThan(u8, 5);
            n.sb = random.uintLessThan(u8, 10);
            n.r = random.uintLessThan(u8, 5);
            n.sr = random.uintLessThan(u8, 5);
            n.lane_mask = (@as(u8, 1) << @as(u3, @intCast(random.uintLessThan(u8, m)))) | (@as(u8, 1) << @as(u3, @intCast(random.uintLessThan(u8, m))));
            if (case % 4 == 0) {
                var ds: [8]f64 = undefined;
                for (&ds, 0..) |*v, l| v.* = n.d + @as(f64, @floatFromInt(l % 2)) * (if (decimal) @as(f64, 0.1) else 1);
                n.lane_durations = ds;
            }
        }
        var split = try dagOf(a, d.nodes.items, &.{3});
        defer split.deinit(a);
        try split.nodes.append(a, d.nodes.items[0]);
        split.nodes.items[3].kids = .init(&.{ Id.fromIndex(4), Id.fromIndex(2) });
        for ([_]hw.ParetoObjectives{ .makespan_scratch, .makespan_scratch_regs }) |obj| {
            var cfg = config();
            cfg.scheduling.num_lanes = m;
            cfg.scheduling.objectives = obj;
            if (case % 7 == 0) cfg.scheduling.memory_budget = 25;
            if (case % 9 == 0) cfg.scheduling.register_budget = 12;
            if (case % 3 == 0) {
                cfg.scheduling.transfers.bytes_per_byte = 0.05;
                for (0..m) |i| for (0..m) |j| if (i != j) {
                    cfg.scheduling.transfers.inter_lane_latency[i][j] = @as(f64, @floatFromInt((i + j) % 3)) / 10;
                };
            }
            if (case % 5 == 0) cfg.scheduling.transfers.max_sync_events = @intCast(case % 4);
            var gold: std.ArrayList(hw.HwScheduleMetrics) = .empty;
            defer gold.deinit(a);
            for ([_]*const eg.DagExpr(Node){ &d, &split }) |variant| {
                const fr = try oracle(a, variant, cfg.scheduling);
                defer a.free(fr);
                for (fr) |p| try insert(a, &gold, p, obj);
            }
            std.mem.sort(hw.HwScheduleMetrics, gold.items, {}, struct {
                fn lt(_: void, x: hw.HwScheduleMetrics, y: hw.HwScheduleMetrics) bool {
                    return hw.paretoBetterMetrics(x, y);
                }
            }.lt);
            for ([_]bool{ true, false }) |pruning| {
                cfg.scheduling.enable_dominance_pruning = pruning;
                var result = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, cfg);
                defer result.deinit(a);
                try t.expect(result.is_exact and result.search_complete);
                try t.expectEqual(gold.items.len, result.points.len);
                for (result.points, gold.items) |*p, expected| {
                    try t.expectEqual(expected, p.metrics);
                    _ = try eg.verifyRematScheduleStrict(Node, CF, a, &d, &cf, p, cfg);
                }
            }
        }
    }
}

test "G37 remat eligibility, exact witness tampering, caps and V=10 boundary" {
    const a = t.allocator;
    const cf = CF{};
    var d = try fixture(a);
    defer d.deinit(a);
    var cfg = config();
    cfg.scheduling.memory_budget = 200;
    cfg.scheduling.register_budget = 20;
    var result = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer result.deinit(a);
    const p = &result.points[0];
    const saved = p.metrics;
    p.metrics.cost += 1;
    try t.expectError(error.InvalidSchedule, eg.verifyRematScheduleStrict(Node, CF, a, &d, &cf, p, cfg));
    p.metrics = saved;
    p.witness_validated = false;
    try t.expectError(error.InvalidRematerialization, eg.verifyRematScheduleStrict(Node, CF, a, &d, &cf, p, cfg));
    p.witness_validated = true;
    const old = p.starts[0];
    p.starts[0] = std.math.maxInt(rem.Time);
    try t.expectError(error.InvalidSchedule, eg.verifyRematScheduleStrict(Node, CF, a, &d, &cf, p, cfg));
    p.starts[0] = old;
    const origin = p.origins[0];
    p.origins[0] = 999;
    try t.expectError(error.InvalidRematerialization, eg.verifyRematScheduleStrict(Node, CF, a, &d, &cf, p, cfg));
    p.origins[0] = origin;
    cfg.max_duplications = 0;
    try t.expectError(error.InvalidRematerialization, eg.verifyRematScheduleStrict(Node, CF, a, &d, &cf, p, cfg));
    cfg.max_duplications = 1;
    d.nodes.items[0].side_effecting = true;
    var forbidden = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer forbidden.deinit(a);
    try t.expect(forbidden.is_exact and forbidden.points.len == 0);
    d.nodes.items[0].side_effecting = false;
    cfg.max_expansions = 1;
    var limited = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer limited.deinit(a);
    try t.expect(limited.hit_limit and !limited.is_exact);
    cfg.max_expansions = 0;
    cfg.scheduling.max_states = 1;
    var states = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer states.deinit(a);
    try t.expect(states.hit_limit and !states.is_exact);
    cfg.scheduling.max_states = 0;
    cfg.max_expanded_vertices = 4;
    var vertices = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer vertices.deinit(a);
    try t.expect(vertices.frontier_truncated and !vertices.is_exact);
    var nodes: [10]Node = undefined;
    for (&nodes, 0..) |*n, u| {
        n.* = .{ .tag = @intCast(u), .d = 1 };
        if (u > 0) n.kids = .init(&.{Id.fromIndex(u - 1)});
    }
    var chain = try dagOf(a, &nodes, &.{9});
    defer chain.deinit(a);
    cfg = config();
    var ten = try eg.extractRematParetoOptimal(Node, CF, a, &chain, &cf, cfg);
    defer ten.deinit(a);
    try t.expect(ten.is_exact);
    try t.expectEqual(@as(f64, 10), ten.points[0].metrics.makespan);
    const gold = try oracle(a, &chain, cfg.scheduling);
    defer a.free(gold);
    try t.expectEqual(gold[0], ten.points[0].metrics);
}

test "G37 recursive rematerialization keeps every recompute input live" {
    const a = t.allocator;
    const cf = CF{};
    var d = try dagOf(a, &.{
        .{ .tag = 0, .d = 1, .b = 100, .r = 10, .can_remat = true },
        .{ .tag = 1, .d = 1, .b = 80, .r = 8, .can_remat = true, .kids = .init(&.{Id.fromIndex(0)}) },
        .{ .tag = 2, .d = 1, .kids = .init(&.{Id.fromIndex(1)}) },
        .{ .tag = 3, .d = 5, .sb = 150, .sr = 15, .kids = .init(&.{Id.fromIndex(2)}) },
        .{ .tag = 4, .d = 1, .kids = .init(&.{ Id.fromIndex(1), Id.fromIndex(3) }) },
    }, &.{4});
    defer d.deinit(a);
    var cfg = config();
    cfg.scheduling.memory_budget = 200;
    cfg.scheduling.register_budget = 20;
    var r = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer r.deinit(a);
    try t.expect(r.is_exact);
    try t.expectEqual(@as(usize, 1), r.points.len);
    try t.expectEqual(@as(f64, 11), r.points[0].metrics.makespan);
    try t.expectEqual(@as(u64, 180), r.points[0].metrics.peak_bytes);
    try t.expectEqual(@as(u32, 2), r.points[0].recomputations);
    _ = try eg.verifyRematScheduleStrict(Node, CF, a, &d, &cf, &r.points[0], cfg);
    d.nodes.items[0].can_remat = false;
    var blocked = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer blocked.deinit(a);
    try t.expect(blocked.is_exact and blocked.points.len == 0);
}
test "G37 verifyRematScheduleStrict rejects NaN and negative makespan_budget" {
    const a = t.allocator;
    const cf = CF{};
    var d = try fixture(a);
    defer d.deinit(a);
    var cfg = config();
    cfg.scheduling.memory_budget = 200;
    cfg.scheduling.register_budget = 20;
    var r = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer r.deinit(a);
    try t.expectEqual(@as(usize, 1), r.points.len);
    const p = &r.points[0];
    _ = try eg.verifyRematScheduleStrict(Node, CF, a, &d, &cf, p, cfg);
    cfg.scheduling.makespan_budget = 9.0;
    _ = try eg.verifyRematScheduleStrict(Node, CF, a, &d, &cf, p, cfg);
    cfg.scheduling.makespan_budget = 8.5;
    try t.expectError(error.InfeasibleBudget, eg.verifyRematScheduleStrict(Node, CF, a, &d, &cf, p, cfg));
    for ([_]f64{ std.math.nan(f64), -1.0, -std.math.inf(f64) }) |bad_budget| {
        cfg.scheduling.makespan_budget = bad_budget;
        try t.expectError(error.InvalidCost, eg.verifyRematScheduleStrict(Node, CF, a, &d, &cf, p, cfg));
        try t.expectError(error.InvalidCost, eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, cfg));
    }
}

test "G37 per-expansion scheduling.max_states does not abort later remat expansions" {
    const a = t.allocator;
    const cf = CF{};
    var d = try fixture(a);
    defer d.deinit(a);
    for (d.nodes.items) |*nd| nd.lane_mask = 3;

    var unbounded = config();
    unbounded.scheduling.num_lanes = 2;
    unbounded.scheduling.memory_budget = 200;
    unbounded.scheduling.register_budget = 20;
    var full = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, unbounded);
    defer full.deinit(a);
    try t.expect(full.is_exact and full.search_complete and !full.hit_limit);
    try t.expectEqual(@as(usize, 2), full.expansions_evaluated);
    try t.expectEqual(@as(usize, 246), full.search_states);
    try t.expectEqual(@as(usize, 1), full.points.len);

    // Exact audit repro: hitting scheduling.max_states=5 on expansion #1 still visits expansion #2.
    var cap5 = unbounded;
    cap5.scheduling.max_states = 5;
    cap5.max_total_states = 1000;
    var r5 = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, cap5);
    defer r5.deinit(a);
    try t.expectEqual(@as(usize, 2), r5.expansions_evaluated);
    try t.expectEqual(@as(usize, 10), r5.search_states);
    try t.expect(r5.hit_limit and !r5.is_exact and !r5.search_complete);

    // With a larger per-expansion budget on 2 lanes, expansion #2 finds the verified remat point.
    var cap100 = unbounded;
    cap100.scheduling.max_states = 100;
    cap100.max_total_states = 1000;
    var r100 = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, cap100);
    defer r100.deinit(a);
    try t.expectEqual(@as(usize, 2), r100.expansions_evaluated);
    try t.expectEqual(@as(usize, 113), r100.search_states);
    try t.expectEqual(@as(usize, 1), r100.points.len);
    try t.expect(r100.hit_limit and !r100.is_exact and !r100.search_complete);
    _ = try eg.verifyRematScheduleStrict(Node, CF, a, &d, &cf, &r100.points[0], cap100);

    // Exact boundary: expansion #1 completes in 13 states, so max_total_states=13 stops before expansion #2.
    var total13 = unbounded;
    total13.max_total_states = 13;
    var r13 = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, total13);
    defer r13.deinit(a);
    try t.expectEqual(@as(usize, 1), r13.expansions_evaluated);
    try t.expectEqual(@as(usize, 13), r13.search_states);
    try t.expect(r13.hit_limit and !r13.is_exact and !r13.search_complete);

    // Expansion #1 hits scheduling.max_states=20 (needs 41 states), yet expansion #2 still finds points=1.
    for (d.nodes.items) |*nd| nd.lane_mask = 0x0F;
    var four_lane = config();
    four_lane.scheduling.num_lanes = 4;
    four_lane.scheduling.memory_budget = 190;
    four_lane.scheduling.register_budget = 19;
    four_lane.scheduling.max_states = 20;
    four_lane.max_total_states = 1000;
    var r4 = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, four_lane);
    defer r4.deinit(a);
    try t.expectEqual(@as(usize, 2), r4.expansions_evaluated);
    try t.expectEqual(@as(usize, 40), r4.search_states);
    try t.expectEqual(@as(usize, 1), r4.points.len);
    try t.expectEqual(@as(f64, 9), r4.points[0].metrics.makespan);
    try t.expectEqual(@as(u64, 150), r4.points[0].metrics.peak_bytes);
    try t.expectEqual(@as(u32, 15), r4.points[0].metrics.peak_regs);
    try t.expectEqual(@as(u32, 1), r4.points[0].recomputations);
    try t.expect(r4.hit_limit and !r4.is_exact and !r4.search_complete);
    _ = try eg.verifyRematScheduleStrict(Node, CF, a, &d, &cf, &r4.points[0], four_lane);

    // Global max_total_states still halts globally across expansions.
    four_lane.max_total_states = 20;
    var r4_stop1 = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, four_lane);
    defer r4_stop1.deinit(a);
    try t.expectEqual(@as(usize, 1), r4_stop1.expansions_evaluated);
    try t.expectEqual(@as(usize, 20), r4_stop1.search_states);
    try t.expectEqual(@as(usize, 0), r4_stop1.points.len);
    try t.expect(r4_stop1.hit_limit and !r4_stop1.is_exact and !r4_stop1.search_complete);

    four_lane.max_total_states = 25;
    var r4_stop2 = try eg.extractRematParetoOptimal(Node, CF, a, &d, &cf, four_lane);
    defer r4_stop2.deinit(a);
    try t.expectEqual(@as(usize, 2), r4_stop2.expansions_evaluated);
    try t.expectEqual(@as(usize, 25), r4_stop2.search_states);
    try t.expect(r4_stop2.hit_limit and !r4_stop2.is_exact and !r4_stop2.search_complete);

    const OomContinuation = struct {
        fn run(alloc: A) !void {
            const local_cf = CF{};
            var local_d = try fixture(alloc);
            defer local_d.deinit(alloc);
            for (local_d.nodes.items) |*nd| nd.lane_mask = 0x0F;
            var local_cfg = config();
            local_cfg.scheduling.num_lanes = 4;
            local_cfg.scheduling.memory_budget = 190;
            local_cfg.scheduling.register_budget = 19;
            local_cfg.scheduling.max_states = 20;
            local_cfg.max_total_states = 1000;
            var res = try eg.extractRematParetoOptimal(Node, CF, alloc, &local_d, &local_cf, local_cfg);
            defer res.deinit(alloc);
            try t.expectEqual(@as(usize, 1), res.points.len);
        }
    };
    try t.checkAllAllocationFailures(a, OomContinuation.run, .{});
}

test "G37 is_exact semantics for non-hit state caps vs expansion, frontier and choice caps" {
    const a = t.allocator;
    const cf = CF{};
    var single = try dagOf(a, &.{.{ .tag = 0, .d = 1, .b = 8, .r = 1 }}, &.{0});
    defer single.deinit(a);

    var exact_cfg = config();
    exact_cfg.max_expansions = 64;
    exact_cfg.scheduling.max_frontier_points = 32;
    var exact_res = try eg.extractRematParetoOptimal(Node, CF, a, &single, &cf, exact_cfg);
    defer exact_res.deinit(a);
    try t.expectEqual(@as(usize, 1), exact_res.points.len);
    try t.expect(!exact_res.hit_limit and exact_res.is_exact and exact_res.search_complete);

    var per_plan_cap = exact_cfg;
    per_plan_cap.scheduling.max_states = 4096;
    var r_plan = try eg.extractRematParetoOptimal(Node, CF, a, &single, &cf, per_plan_cap);
    defer r_plan.deinit(a);
    try t.expectEqual(@as(usize, 1), r_plan.points.len);
    try t.expect(!r_plan.hit_limit and !r_plan.is_exact and !r_plan.search_complete);

    var total_cap = exact_cfg;
    total_cap.max_total_states = 32768;
    var r_total = try eg.extractRematParetoOptimal(Node, CF, a, &single, &cf, total_cap);
    defer r_total.deinit(a);
    try t.expectEqual(@as(usize, 1), r_total.points.len);
    try t.expect(!r_total.hit_limit and !r_total.is_exact and !r_total.search_complete);

    var r_default = try eg.extractRematParetoOptimal(Node, CF, a, &single, &cf, .{});
    defer r_default.deinit(a);
    try t.expectEqual(@as(usize, 1), r_default.points.len);
    try t.expect(!r_default.hit_limit and !r_default.is_exact and !r_default.search_complete);

    // Co-selection with positive non-hit choice/frontier/expansion caps and zero state caps yields is_exact=true.
    var g = eg.EGraph(Node, eg.NoAnalysis).init(a);
    defer g.deinit();
    const n0 = try g.add(.{ .tag = 0, .d = 1, .b = 8, .r = 1 });
    const n1 = try g.add(.{ .tag = 1, .d = 2, .b = 8, .r = 1 });
    _ = try g.union_(n0, n1);
    _ = try g.rebuild();
    const ops = try a.dupe(eg.HybridHwOp, &.{.{ .node_idx = 0, .stream = 0, .start_time = 0, .end_time = 1 }});
    defer a.free(ops);
    const baseline = eg.HybridHwParetoPoint(Node){ .dag = single, .schedule = ops, .cost = 1, .makespan = 1, .peak_bytes = 8 };
    var co_exact = try eg.refineHybridHwRematPareto(Node, eg.NoAnalysis, CF, a, &g, &.{n0}, &baseline, &cf, .{
        .scheduling = exact_cfg,
        .max_choice_classes = 6,
        .max_candidates = 32,
        .max_frontier_points = 32,
    });
    defer co_exact.deinit(a);
    try t.expect(co_exact.is_exact and co_exact.search_complete and co_exact.choice_space_complete and !co_exact.hit_limit);
    try t.expectEqual(@as(usize, 2), co_exact.candidates_evaluated);

    var co_bounded = try eg.refineHybridHwRematPareto(Node, eg.NoAnalysis, CF, a, &g, &.{n0}, &baseline, &cf, .{
        .scheduling = total_cap,
        .max_choice_classes = 6,
        .max_candidates = 32,
        .max_frontier_points = 32,
    });
    defer co_bounded.deinit(a);
    try t.expect(!co_bounded.is_exact and !co_bounded.search_complete and co_bounded.choice_space_complete and !co_bounded.hit_limit);
}
