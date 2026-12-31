const std = @import("std");
const t = std.testing;
const eg = @import("root.zig");
const sp = @import("extract_spill.zig");
const hw = @import("extract_schedule.zig");
const Id = eg.Id;
const A = std.mem.Allocator;

const Node = struct {
    tag: u32 = 0,
    d: f64 = 1.0,
    b: u64 = 0,
    sb: u64 = 0,
    r: u32 = 0,
    sr: u32 = 0,
    lane_mask: u8 = 1,
    lane_durations: ?[8]f64 = null,
    can_remat: bool = false,
    can_spill: bool = false,
    side_effecting: bool = false,
    spill_store_latency: ?f64 = null,
    spill_reload_latency: ?f64 = null,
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

fn baseConfig() eg.TieredScheduleConfig {
    return .{
        .scheduling = .{ .num_lanes = 1, .max_states = 0, .max_frontier_points = 0 },
        .spill = .{
            .store_fixed_latency = 1.5,
            .reload_fixed_latency = 1.5,
            .max_reloads = 1,
            .max_spilled_tensors = 2,
        },
        .objectives = .makespan_scratch,
        .max_expansions = 0,
        .max_total_states = 0,
    };
}

fn diamondFixture(a: A, producer_d: f64, can_remat: bool, can_spill: bool, side_effecting: bool) !eg.DagExpr(Node) {
    return dagOf(a, &.{
        .{ .tag = 0, .d = producer_d, .b = 100, .r = 10, .can_remat = can_remat, .can_spill = can_spill, .side_effecting = side_effecting },
        .{ .tag = 1, .d = 1, .kids = .init(&.{Id.fromIndex(0)}) },
        .{ .tag = 2, .d = 5, .sb = 150, .sr = 15, .kids = .init(&.{Id.fromIndex(1)}) },
        .{ .tag = 3, .d = 1, .kids = .init(&.{ Id.fromIndex(0), Id.fromIndex(2) }) },
    }, &.{3});
}

test "G38 3-action co-optimization: spill beats remat on expensive ops, remat beats spill on cheap ops, side-effects spill safely" {
    const a = t.allocator;
    const cf = CF{};

    // 1. Expensive op (`d = 10`, store+reload = `3`): `spill_to_tier2` wins (`20.0` vs remat `27.0`)!
    {
        var d = try diamondFixture(a, 10.0, true, true, false);
        defer d.deinit(a);
        var cfg = baseConfig();
        cfg.scheduling.memory_budget = 200;
        cfg.scheduling.register_budget = 20;

        var res = try eg.extractTieredParetoOptimal(Node, CF, a, &d, &cf, cfg);
        defer res.deinit(a);
        try t.expect(res.is_exact and res.search_complete);
        try t.expectEqual(@as(usize, 1), res.points.len);
        const p = &res.points[0];
        try t.expectEqual(eg.TensorAction.spill_to_tier2, p.actions[0]);
        try t.expectEqual(@as(f64, 20.0), p.metrics.base.makespan);
        try t.expectEqual(@as(f64, 20.0), p.metrics.base.cost);
        try t.expectEqual(@as(u64, 150), p.metrics.base.peak_bytes);
        try t.expectEqual(@as(u32, 15), p.metrics.base.peak_regs);
        try t.expectEqual(@as(u64, 100), p.metrics.peak_tier2_bytes);
        try t.expectEqual(@as(u64, 200), p.metrics.spill_traffic_bytes);
        try t.expectEqual(@as(u32, 1), p.metrics.spills);
        try t.expectEqual(@as(u32, 1), p.metrics.reloads);
        try t.expectEqual(@as(u32, 0), p.metrics.recomputations);
        _ = try eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, p, cfg);

        // Under 4D `(makespan, peak_bytes, peak_regs, spill_traffic_bytes)` with unconstrained Tier-1,
        // ALL 3 distinct hardware actions appear on the Pareto frontier!
        cfg.scheduling.memory_budget = std.math.maxInt(u64);
        cfg.scheduling.register_budget = std.math.maxInt(u32);
        cfg.objectives = .makespan_scratch_regs_traffic;
        var all3 = try eg.extractTieredParetoOptimal(Node, CF, a, &d, &cf, cfg);
        defer all3.deinit(a);
        try t.expect(all3.is_exact);
        try t.expectEqual(@as(usize, 3), all3.points.len);
        // Point 0: keep_resident (mk=17, peak=250, traffic=0)
        try t.expectEqual(eg.TensorAction.keep_resident, all3.points[0].actions[0]);
        try t.expectEqual(@as(f64, 17.0), all3.points[0].metrics.base.makespan);
        try t.expectEqual(@as(u64, 250), all3.points[0].metrics.base.peak_bytes);
        try t.expectEqual(@as(u64, 0), all3.points[0].metrics.spill_traffic_bytes);
        // Point 1: spill_to_tier2 (mk=20, peak=150, traffic=200)
        try t.expectEqual(eg.TensorAction.spill_to_tier2, all3.points[1].actions[0]);
        try t.expectEqual(@as(f64, 20.0), all3.points[1].metrics.base.makespan);
        try t.expectEqual(@as(u64, 150), all3.points[1].metrics.base.peak_bytes);
        try t.expectEqual(@as(u64, 200), all3.points[1].metrics.spill_traffic_bytes);
        // Point 2: rematerialize (mk=27, peak=150, traffic=0)
        try t.expectEqual(eg.TensorAction.rematerialize, all3.points[2].actions[0]);
        try t.expectEqual(@as(f64, 27.0), all3.points[2].metrics.base.makespan);
        try t.expectEqual(@as(u64, 150), all3.points[2].metrics.base.peak_bytes);
        try t.expectEqual(@as(u64, 0), all3.points[2].metrics.spill_traffic_bytes);
        for (all3.points) |*pt| _ = try eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, pt, cfg);
    }

    // 2. Cheap op (`d = 1`, store+reload = `3`): `rematerialize` wins (`9.0` vs spill `11.0`)!
    {
        var d = try diamondFixture(a, 1.0, true, true, false);
        defer d.deinit(a);
        var cfg = baseConfig();
        cfg.scheduling.memory_budget = 200;
        cfg.scheduling.register_budget = 20;
        var res = try eg.extractTieredParetoOptimal(Node, CF, a, &d, &cf, cfg);
        defer res.deinit(a);
        try t.expect(res.is_exact);
        try t.expectEqual(@as(usize, 1), res.points.len);
        try t.expectEqual(eg.TensorAction.rematerialize, res.points[0].actions[0]);
        try t.expectEqual(@as(f64, 9.0), res.points[0].metrics.base.makespan);
        try t.expectEqual(@as(u32, 1), res.points[0].metrics.recomputations);
        try t.expectEqual(@as(u32, 0), res.points[0].metrics.spills);
        _ = try eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, &res.points[0], cfg);
    }

    // 3. Side-effecting op (`side_effecting = true`, `can_remat = true`, `can_spill = true`):
    //    `rematerialize` is forbidden, yet `spill_to_tier2` safely saves the computed output!
    {
        var d = try diamondFixture(a, 1.0, true, true, true);
        defer d.deinit(a);
        var cfg = baseConfig();
        cfg.scheduling.memory_budget = 200;
        cfg.scheduling.register_budget = 20;
        var res = try eg.extractTieredParetoOptimal(Node, CF, a, &d, &cf, cfg);
        defer res.deinit(a);
        try t.expect(res.is_exact);
        try t.expectEqual(@as(usize, 1), res.points.len);
        try t.expectEqual(eg.TensorAction.spill_to_tier2, res.points[0].actions[0]);
        try t.expectEqual(@as(f64, 11.0), res.points[0].metrics.base.makespan);
        try t.expectEqual(@as(u32, 0), res.points[0].metrics.recomputations);
        try t.expectEqual(@as(u32, 1), res.points[0].metrics.spills);
        _ = try eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, &res.points[0], cfg);
    }

    // 4. Simultaneous mixed actions in one DAG: cheap `n0` rematerializes while expensive `n1` spills!
    {
        var d = try dagOf(a, &.{
            .{ .tag = 0, .d = 1, .b = 100, .r = 10, .can_remat = true, .can_spill = true },
            .{ .tag = 1, .d = 10, .b = 100, .r = 10, .can_remat = true, .can_spill = true },
            .{ .tag = 2, .d = 1, .kids = .init(&.{ Id.fromIndex(0), Id.fromIndex(1) }) },
            .{ .tag = 3, .d = 5, .sb = 150, .sr = 15, .kids = .init(&.{Id.fromIndex(2)}) },
            .{ .tag = 4, .d = 1, .kids = .init(&.{ Id.fromIndex(0), Id.fromIndex(1), Id.fromIndex(3) }) },
        }, &.{4});
        defer d.deinit(a);
        var cfg = baseConfig();
        cfg.scheduling.memory_budget = 210;
        cfg.scheduling.register_budget = 21;
        var res = try eg.extractTieredParetoOptimal(Node, CF, a, &d, &cf, cfg);
        defer res.deinit(a);
        try t.expect(res.is_exact);
        try t.expectEqual(@as(usize, 1), res.points.len);
        const p = &res.points[0];
        try t.expectEqual(eg.TensorAction.rematerialize, p.actions[0]);
        try t.expectEqual(eg.TensorAction.spill_to_tier2, p.actions[1]);
        try t.expectEqual(@as(u32, 1), p.metrics.recomputations);
        try t.expectEqual(@as(u32, 1), p.metrics.spills);
        _ = try eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, p, cfg);
    }

    // 5. Compute Lane 0 + DMA Spill/Reload Lane 1 overlap (`store` overlaps with `n1` on Lane 0!).
    {
        var d = try diamondFixture(a, 10.0, false, true, false);
        defer d.deinit(a);
        for (d.nodes.items) |*nd| nd.lane_mask = 0b01; // Compute on Lane 0 only
        var cfg = baseConfig();
        cfg.scheduling.num_lanes = 2;
        cfg.scheduling.memory_budget = 200;
        cfg.scheduling.register_budget = 20;
        cfg.spill.store_lane_mask = 0b10; // DMA Lane 1
        cfg.spill.reload_lane_mask = 0b10; // DMA Lane 1
        var res = try eg.extractTieredParetoOptimal(Node, CF, a, &d, &cf, cfg);
        defer res.deinit(a);
        try t.expect(res.is_exact);
        try t.expectEqual(@as(usize, 1), res.points.len);
        // `n0(0..10)` -> `n1(10..11)` on L0 || `store(10..11.5)` on L1 -> `n2(11.5..16.5)` on L0
        // -> `reload(16.5..18.0)` on L1 -> `n3(18.0..19.0)` on L0 => makespan = 19.0 (1.0 faster than 1-lane 20.0!).
        try t.expectEqual(@as(f64, 19.0), res.points[0].metrics.base.makespan);
        _ = try eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, &res.points[0], cfg);
    }
}

// ============================================================================
// Independent Clean-Room u2304 Brute-Force Oracle (Zero Pruning / Zero Sharing)
// ============================================================================

fn refUnits(d: f64) u2304 {
    const bits: u64 = @bitCast(d);
    const e = (bits >> 52) & 2047;
    const sig = (bits & 0xfffffffffffff) | (if (e == 0) @as(u64, 0) else @as(u64, 1) << 52);
    return @as(u2304, sig) << @as(u12, @intCast(if (e == 0) 0 else e - 1));
}

fn refRound(units: u2304) f64 {
    if (units == 0) return 0.0;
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

fn refCost(ds: []const f64) f64 {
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

fn refTransferLatency(spec: eg.MultiLaneSpec, src: u8, dst: u8, bytes: u64) f64 {
    return if (src == dst) 0.0 else spec.inter_lane_latency[src][dst] + spec.bytes_per_byte * @as(f64, @floatFromInt(bytes));
}

fn refTransferActive(spec: eg.MultiLaneSpec) bool {
    if (spec.max_sync_events != null or spec.bytes_per_byte != 0.0) return true;
    for (spec.inter_lane_latency) |row| for (row) |v| if (v != 0.0) return true;
    return false;
}

fn refDominates(obj: sp.TieredParetoObjectives, x: sp.TieredScheduleMetrics, y: sp.TieredScheduleMetrics) bool {
    const x_le = switch (obj) {
        .makespan_scratch => x.base.makespan <= y.base.makespan and x.base.peak_bytes <= y.base.peak_bytes,
        .makespan_scratch_regs => x.base.makespan <= y.base.makespan and x.base.peak_bytes <= y.base.peak_bytes and x.base.peak_regs <= y.base.peak_regs,
        .makespan_scratch_traffic => x.base.makespan <= y.base.makespan and x.base.peak_bytes <= y.base.peak_bytes and x.spill_traffic_bytes <= y.spill_traffic_bytes,
        .makespan_scratch_regs_traffic => x.base.makespan <= y.base.makespan and x.base.peak_bytes <= y.base.peak_bytes and x.base.peak_regs <= y.base.peak_regs and x.spill_traffic_bytes <= y.spill_traffic_bytes,
    };
    if (!x_le) return false;
    const eq = switch (obj) {
        .makespan_scratch => x.base.makespan == y.base.makespan and x.base.peak_bytes == y.base.peak_bytes,
        .makespan_scratch_regs => x.base.makespan == y.base.makespan and x.base.peak_bytes == y.base.peak_bytes and x.base.peak_regs == y.base.peak_regs,
        .makespan_scratch_traffic => x.base.makespan == y.base.makespan and x.base.peak_bytes == y.base.peak_bytes and x.spill_traffic_bytes == y.spill_traffic_bytes,
        .makespan_scratch_regs_traffic => x.base.makespan == y.base.makespan and x.base.peak_bytes == y.base.peak_bytes and x.base.peak_regs == y.base.peak_regs and x.spill_traffic_bytes == y.spill_traffic_bytes,
    };
    if (!eq) return true;
    return !sp.tieredBetterMetrics(y, x);
}

fn refInsert(a: A, fr: *std.ArrayList(sp.TieredScheduleMetrics), m: sp.TieredScheduleMetrics, obj: sp.TieredParetoObjectives) !void {
    for (fr.items) |x| if (refDominates(obj, x, m)) return;
    var keep: usize = 0;
    for (fr.items) |x| if (!refDominates(obj, m, x)) {
        fr.items[keep] = x;
        keep += 1;
    };
    fr.items.len = keep;
    try fr.append(a, m);
}

const OraclePlan = struct {
    k: usize,
    kinds: [16]sp.ExecKind,
    origins: [16]u32,
    dep_counts: [16]u8,
    deps: [16][4]u32,
    pinned: [16]bool,
    recomps: u32,
    spills: u32,
    reloads: u32,
    traffic: u64,
};

const OracleState = struct {
    status: [16]u8 = @splat(0),
    ends: [16]u2304 = @splat(0),
    lanes: [16]u8 = @splat(0),
    uses_t1: [16]u32 = @splat(0),
    uses_t2: [16]u32 = @splat(0),
    b1: u64 = 0,
    r1: u32 = 0,
    v1: u32 = 0,
    b2: u64 = 0,
    pb: u64 = 0,
    pr: u32 = 0,
    pv: u32 = 0,
    pt2: u64 = 0,
    done: usize = 0,
    now: u2304 = 0,
    positive_phase: bool = false,
    events: u32 = 0,
};

const Oracle = struct {
    a: A,
    dag: *const eg.DagExpr(Node),
    plan: *const OraclePlan,
    cfg: eg.TieredScheduleConfig,
    fr: *std.ArrayList(sp.TieredScheduleMetrics),

    fn nodeDur(self: *const @This(), e: usize, lane: u8) f64 {
        const nd = self.dag.nodes.items[self.plan.origins[e]];
        return switch (self.plan.kinds[e]) {
            .compute => if (nd.lane_durations) |ds| ds[lane] else nd.d,
            .spill_store => nd.spill_store_latency orelse (self.cfg.spill.store_fixed_latency + self.cfg.spill.store_per_byte_latency * @as(f64, @floatFromInt(nd.b))),
            .spill_reload => nd.spill_reload_latency orelse (self.cfg.spill.reload_fixed_latency + self.cfg.spill.reload_per_byte_latency * @as(f64, @floatFromInt(nd.b))),
        };
    }

    fn nodeMask(self: *const @This(), e: usize) u8 {
        const nd = self.dag.nodes.items[self.plan.origins[e]];
        const all: u8 = @intCast((@as(u16, 1) << @as(u4, @intCast(self.cfg.scheduling.num_lanes))) - 1);
        return switch (self.plan.kinds[e]) {
            .compute => nd.lane_mask & all,
            .spill_store => if (self.cfg.spill.store_lane_mask) |m| (m & all) else all,
            .spill_reload => if (self.cfg.spill.reload_lane_mask) |m| (m & all) else all,
        };
    }

    fn ready(self: *const @This(), s: OracleState, e: usize) bool {
        if (s.status[e] != 0) return false;
        for (self.plan.deps[e][0..self.plan.dep_counts[e]]) |p| if (s.status[p] != 2) return false;
        return true;
    }

    fn arrival(self: *const @This(), s: OracleState, e: usize, l: u8) u2304 {
        var time: u2304 = 0;
        for (self.plan.deps[e][0..self.plan.dep_counts[e]]) |p| {
            const delay = refTransferLatency(self.cfg.scheduling.transfers, s.lanes[p], l, self.dag.nodes.items[self.plan.origins[p]].b);
            time = @max(time, s.ends[p] + refUnits(delay));
        }
        return time;
    }

    fn finish(self: *const @This(), s: *OracleState, e: usize) void {
        s.status[e] = 2;
        s.done += 1;
        const nd = self.dag.nodes.items[self.plan.origins[e]];
        switch (self.plan.kinds[e]) {
            .compute => {
                s.b1 -= nd.sb;
                s.r1 -= nd.sr;
            },
            .spill_store => {
                s.b1 -= self.cfg.spill.store_scratch_bytes;
                s.r1 -= self.cfg.spill.store_scratch_regs;
            },
            .spill_reload => {
                s.b1 -= self.cfg.spill.reload_scratch_bytes;
                s.r1 -= self.cfg.spill.reload_scratch_regs;
            },
        }
        const deps = self.plan.deps[e][0..self.plan.dep_counts[e]];
        for (deps, 0..) |p, i| {
            if (std.mem.indexOfScalar(u32, deps[0..i], p) != null) continue;
            const pnd = self.dag.nodes.items[self.plan.origins[p]];
            if (self.plan.kinds[p] == .spill_store) {
                s.uses_t2[p] -= 1;
                if (s.uses_t2[p] == 0) s.b2 -= pnd.b;
            } else {
                s.uses_t1[p] -= 1;
                if (s.uses_t1[p] == 0 and !self.plan.pinned[p]) {
                    s.b1 -= pnd.b;
                    s.r1 -= pnd.r;
                    s.v1 -= 1;
                }
            }
        }
        switch (self.plan.kinds[e]) {
            .compute, .spill_reload => {
                if (s.uses_t1[e] == 0 and !self.plan.pinned[e]) {
                    s.b1 -= nd.b;
                    s.r1 -= nd.r;
                    s.v1 -= 1;
                }
            },
            .spill_store => {
                if (s.uses_t2[e] == 0) s.b2 -= nd.b;
            },
        }
    }

    fn dfs(self: *@This(), s: OracleState) !void {
        if (s.done == self.plan.k) {
            var ds: [96]f64 = undefined;
            var count: usize = 0;
            for (0..self.plan.k) |e| {
                ds[count] = self.nodeDur(e, s.lanes[e]);
                count += 1;
                const deps = self.plan.deps[e][0..self.plan.dep_counts[e]];
                for (deps, 0..) |p, i| {
                    if (std.mem.indexOfScalar(u32, deps[0..i], p) != null) continue;
                    ds[count] = refTransferLatency(self.cfg.scheduling.transfers, s.lanes[p], s.lanes[e], self.dag.nodes.items[self.plan.origins[p]].b);
                    count += 1;
                }
            }
            const mk = refRound(s.now);
            if (mk > self.cfg.scheduling.makespan_budget) return;
            try refInsert(self.a, self.fr, .{
                .base = .{
                    .makespan = mk,
                    .cost = refCost(ds[0..count]),
                    .peak_bytes = s.pb,
                    .peak_regs = s.pr,
                    .peak_live_values = s.pv,
                    .sync_events = s.events,
                },
                .peak_tier2_bytes = s.pt2,
                .spill_traffic_bytes = self.plan.traffic,
                .recomputations = self.plan.recomps,
                .spills = self.plan.spills,
                .reloads = self.plan.reloads,
            }, self.cfg.objectives);
            return;
        }
        for (0..self.plan.k) |e| {
            if (!self.ready(s, e)) continue;
            const mask = self.nodeMask(e);
            for (0..self.cfg.scheduling.num_lanes) |l_| {
                const l: u8 = @intCast(l_);
                if ((mask & (@as(u8, 1) << @as(u3, @intCast(l)))) == 0) continue;
                var occ = false;
                for (0..self.plan.k) |v| if (s.status[v] == 1 and s.lanes[v] == l) {
                    occ = true;
                    break;
                };
                const dur = self.nodeDur(e, l);
                if (occ or self.arrival(s, e, l) > s.now or (dur == 0.0 and s.positive_phase)) continue;
                var events = s.events;
                const deps = self.plan.deps[e][0..self.plan.dep_counts[e]];
                if (refTransferActive(self.cfg.scheduling.transfers)) {
                    for (deps, 0..) |p, i| if (std.mem.indexOfScalar(u32, deps[0..i], p) == null and s.lanes[p] != l) {
                        events += 1;
                    };
                }
                if (self.cfg.scheduling.transfers.max_sync_events) |cap| if (events > cap) continue;
                var q = s;
                q.events = events;
                const nd = self.dag.nodes.items[self.plan.origins[e]];
                switch (self.plan.kinds[e]) {
                    .compute => {
                        q.b1 += nd.b + nd.sb;
                        q.r1 += nd.r + nd.sr;
                        q.v1 += 1;
                    },
                    .spill_store => {
                        q.b1 += self.cfg.spill.store_scratch_bytes;
                        q.r1 += self.cfg.spill.store_scratch_regs;
                        q.b2 += nd.b;
                    },
                    .spill_reload => {
                        q.b1 += nd.b + self.cfg.spill.reload_scratch_bytes;
                        q.r1 += nd.r + self.cfg.spill.reload_scratch_regs;
                        q.v1 += 1;
                    },
                }
                if (q.b1 > self.cfg.scheduling.memory_budget or
                    q.r1 > self.cfg.scheduling.register_budget or
                    q.v1 > self.cfg.scheduling.max_live_values or
                    q.b2 > self.cfg.spill.tier2_memory_budget) continue;
                q.pb = @max(q.pb, q.b1);
                q.pr = @max(q.pr, q.r1);
                q.pv = @max(q.pv, q.v1);
                q.pt2 = @max(q.pt2, q.b2);
                q.status[e] = 1;
                q.lanes[e] = l;
                q.ends[e] = q.now + refUnits(dur);
                if (dur == 0.0) self.finish(&q, e) else q.positive_phase = true;
                try self.dfs(q);
            }
        }
        var next: u2304 = std.math.maxInt(u2304);
        for (0..self.plan.k) |e| {
            if (s.status[e] == 1) next = @min(next, s.ends[e]);
            if (self.ready(s, e)) {
                const mask = self.nodeMask(e);
                for (0..self.cfg.scheduling.num_lanes) |l| if (mask & (@as(u8, 1) << @as(u3, @intCast(l))) != 0) {
                    const tm = self.arrival(s, e, @intCast(l));
                    if (tm > s.now) next = @min(next, tm);
                };
            }
        }
        if (next != std.math.maxInt(u2304) and next > s.now) {
            var q = s;
            q.now = next;
            q.positive_phase = false;
            for (0..self.plan.k) |e| if (q.status[e] == 1 and q.ends[e] == next) self.finish(&q, e);
            try self.dfs(q);
        }
    }
};

fn runOraclePlan(a: A, dag: *const eg.DagExpr(Node), plan: *const OraclePlan, cfg: eg.TieredScheduleConfig, fr: *std.ArrayList(sp.TieredScheduleMetrics)) !void {
    if (plan.traffic > cfg.spill.max_spill_traffic_bytes) return;
    var o = Oracle{ .a = a, .dag = dag, .plan = plan, .cfg = cfg, .fr = fr };
    var s = OracleState{};
    for (0..plan.k) |e| {
        const deps = plan.deps[e][0..plan.dep_counts[e]];
        for (deps, 0..) |p, i| if (std.mem.indexOfScalar(u32, deps[0..i], p) == null) {
            if (plan.kinds[p] == .spill_store) s.uses_t2[p] += 1 else s.uses_t1[p] += 1;
        };
    }
    try o.dfs(s);
}

/// Builds ALL 5 exact 3-action variants for our 4-node diamond (`n0` eligible for remat + spill):
/// 0: keep_resident
/// 1: rematerialize (`n0_a -> n1`, `n0_b -> n3`)
/// 2: spill (`n0 -> n1, store`; `reload -> n3`)
/// 3: spill (`n0 -> n3, store`; `reload -> n1`)
/// 4: spill (`n0 -> store`; `reload -> n1, n3`)
fn oracleAllDiamondVariants(a: A, dag: *const eg.DagExpr(Node), cfg: eg.TieredScheduleConfig) ![]sp.TieredScheduleMetrics {
    var fr: std.ArrayList(sp.TieredScheduleMetrics) = .empty;
    errdefer fr.deinit(a);
    const n0_b = dag.nodes.items[0].b;

    // 0: keep_resident
    {
        var p = OraclePlan{
            .k = 4,
            .kinds = @splat(.compute),
            .origins = .{ 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
            .dep_counts = .{ 0, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
            .deps = @splat(@splat(0)),
            .pinned = @splat(false),
            .recomps = 0,
            .spills = 0,
            .reloads = 0,
            .traffic = 0,
        };
        p.deps[1][0] = 0;
        p.deps[2][0] = 1;
        p.deps[3][0] = 0;
        p.deps[3][1] = 2;
        p.pinned[3] = true;
        try runOraclePlan(a, dag, &p, cfg, &fr);
    }

    // 1: rematerialize (`n0` pure & eligible)
    if (dag.nodes.items[0].can_remat and !dag.nodes.items[0].side_effecting and cfg.max_duplications >= 1) {
        var p = OraclePlan{
            .k = 5,
            .kinds = @splat(.compute),
            .origins = .{ 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
            .dep_counts = .{ 0, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
            .deps = @splat(@splat(0)),
            .pinned = @splat(false),
            .recomps = 1,
            .spills = 0,
            .reloads = 0,
            .traffic = 0,
        };
        p.deps[1][0] = 0;
        p.deps[2][0] = 1;
        p.deps[3][0] = 4;
        p.deps[3][1] = 2;
        p.pinned[3] = true;
        try runOraclePlan(a, dag, &p, cfg, &fr);
    }

    // 2..4: spill_to_tier2 (3 consumer assignments for {n1, n3} with 1 reload copy)
    if (dag.nodes.items[0].can_spill and cfg.spill.max_reloads >= 1 and cfg.spill.max_spilled_tensors >= 1) {
        const assigns = [_][2]u32{
            .{ 0, 5 }, // n1 -> compute(0), n3 -> reload(5)
            .{ 5, 0 }, // n1 -> reload(5), n3 -> compute(0)
            .{ 5, 5 }, // n1 -> reload(5), n3 -> reload(5)
        };
        for (assigns) |pair| {
            var p = OraclePlan{
                .k = 6,
                .kinds = .{ .compute, .compute, .compute, .compute, .spill_store, .spill_reload, .compute, .compute, .compute, .compute, .compute, .compute, .compute, .compute, .compute, .compute },
                .origins = .{ 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
                .dep_counts = .{ 0, 1, 1, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
                .deps = @splat(@splat(0)),
                .pinned = @splat(false),
                .recomps = 0,
                .spills = 1,
                .reloads = 1,
                .traffic = n0_b * 2,
            };
            p.deps[1][0] = pair[0];
            p.deps[2][0] = 1;
            p.deps[3][0] = pair[1];
            p.deps[3][1] = 2;
            p.deps[4][0] = 0; // store consumes compute(0)
            p.deps[5][0] = 4; // reload consumes store(4)
            p.pinned[3] = true;
            try runOraclePlan(a, dag, &p, cfg, &fr);
        }
    }

    std.mem.sort(sp.TieredScheduleMetrics, fr.items, {}, struct {
        fn lt(_: void, x: sp.TieredScheduleMetrics, y: sp.TieredScheduleMetrics) bool {
            return sp.tieredBetterMetrics(x, y);
        }
    }.lt);
    return fr.toOwnedSlice(a);
}

test "G38 clean-room u2304 brute-force oracle: 48 randomized multi-lane DAGs M=1..8, all 4 objectives, 0 discrepancies" {
    const a = t.allocator;
    const cf = CF{};
    var prng = std.Random.DefaultPrng.init(0x38_2026_48);
    const rng = prng.random();
    const all_objs = [_]sp.TieredParetoObjectives{
        .makespan_scratch,
        .makespan_scratch_regs,
        .makespan_scratch_traffic,
        .makespan_scratch_regs_traffic,
    };

    var total_solves: usize = 0;
    var spill_beat_remat_cases: usize = 0;
    var remat_beat_spill_cases: usize = 0;

    for (0..48) |case| {
        const m: u8 = @intCast(case % 8 + 1);
        const decimal = case >= 24;
        // Alternate expensive-op cases (spill favored) and cheap-op cases (remat favored).
        const expensive_n0 = (case % 2 == 0);
        var d = try diamondFixture(a, if (expensive_n0) 6.0 else 0.5, true, true, false);
        defer d.deinit(a);

        for (d.nodes.items, 0..) |*nd, u| {
            if (u == 0) {
                nd.d = if (expensive_n0)
                    (if (decimal) 4.5 + @as(f64, @floatFromInt(rng.uintLessThan(u8, 10))) / 10.0 else @as(f64, @floatFromInt(5 + rng.uintLessThan(u8, 4))))
                else
                    (if (decimal) @as(f64, @floatFromInt(1 + rng.uintLessThan(u8, 5))) / 10.0 else @as(f64, @floatFromInt(rng.uintLessThan(u8, 2))));
            } else {
                nd.d = if (decimal) @as(f64, @floatFromInt(rng.uintLessThan(u8, 15))) / 10.0 else @as(f64, @floatFromInt(rng.uintLessThan(u8, 4)));
            }
            nd.b = if (u == 0) 10 + rng.uintLessThan(u8, 12) else rng.uintLessThan(u8, 5);
            nd.sb = if (u == 2) 12 + rng.uintLessThan(u8, 10) else rng.uintLessThan(u8, 6);
            nd.r = if (u == 0) 4 + rng.uintLessThan(u8, 4) else rng.uintLessThan(u8, 3);
            nd.sr = if (u == 2) 5 + rng.uintLessThan(u8, 4) else rng.uintLessThan(u8, 3);
            // Keep lane masks tight (1-2 lanes per node) so unpruned oracle stays fast across all M=1..8!
            const l0 = rng.uintLessThan(u8, m);
            const l1 = if (case % 3 == 0) rng.uintLessThan(u8, m) else l0;
            nd.lane_mask = (@as(u8, 1) << @as(u3, @intCast(l0))) | (@as(u8, 1) << @as(u3, @intCast(l1)));
            if (case % 4 == 0) {
                var ds: [8]f64 = undefined;
                for (&ds, 0..) |*v, l| v.* = nd.d + @as(f64, @floatFromInt(l % 2)) * (if (decimal) @as(f64, 0.1) else 1.0);
                nd.lane_durations = ds;
            }
        }

        const obj = all_objs[case % all_objs.len];
        var cfg = baseConfig();
        cfg.scheduling.num_lanes = m;
        cfg.objectives = obj;
        const sl = rng.uintLessThan(u8, m);
        const rl = rng.uintLessThan(u8, m);
        cfg.spill.store_lane_mask = @as(u8, 1) << @as(u3, @intCast(sl));
        cfg.spill.reload_lane_mask = @as(u8, 1) << @as(u3, @intCast(rl));
        cfg.spill.store_fixed_latency = if (decimal) 0.7 else 1.0;
        cfg.spill.reload_fixed_latency = if (decimal) 0.8 else 1.0;
        cfg.spill.store_per_byte_latency = if (case % 5 == 0) 0.02 else 0.0;
        cfg.spill.reload_per_byte_latency = if (case % 5 == 0) 0.02 else 0.0;
        if (case % 3 == 0) {
            cfg.scheduling.memory_budget = d.nodes.items[2].sb + d.nodes.items[2].b + d.nodes.items[1].b + 2;
        }
        if (case % 6 == 0) {
            cfg.spill.tier2_memory_budget = d.nodes.items[0].b;
        }
        if (case % 7 == 0) {
            cfg.spill.max_spill_traffic_bytes = d.nodes.items[0].b * 2;
        }
        if (case % 4 == 0) {
            cfg.scheduling.transfers.bytes_per_byte = 0.05;
            for (0..m) |i| for (0..m) |j| if (i != j) {
                cfg.scheduling.transfers.inter_lane_latency[i][j] = @as(f64, @floatFromInt((i + j) % 3)) / 10.0;
            };
        }
        if (case % 8 == 0) {
            cfg.scheduling.transfers.max_sync_events = 3;
        }

        const gold = try oracleAllDiamondVariants(a, &d, cfg);
        defer a.free(gold);

        for (gold) |g| {
            if (g.spills > 0) spill_beat_remat_cases += 1;
            if (g.recomputations > 0) remat_beat_spill_cases += 1;
        }

        for ([_]bool{ true, false }) |pruning| {
            cfg.scheduling.enable_dominance_pruning = pruning;
            var res = try eg.extractTieredParetoOptimal(Node, CF, a, &d, &cf, cfg);
            defer res.deinit(a);
            try t.expect(res.is_exact and res.search_complete);
            try t.expectEqual(gold.len, res.points.len);
            for (res.points, gold) |*pt, expected| {
                try t.expectEqual(expected, pt.metrics);
                _ = try eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, pt, cfg);
            }
            total_solves += 1;
        }
    }
    try t.expectEqual(@as(usize, 96), total_solves);
    try t.expect(spill_beat_remat_cases > 0);
    try t.expect(remat_beat_spill_cases > 0);
}

test "G38 fail-closed verifyTieredScheduleStrict: budgets, missing reload, side-effects, and tampering" {
    const a = t.allocator;
    const cf = CF{};
    var d = try diamondFixture(a, 10.0, true, true, false);
    defer d.deinit(a);
    var cfg = baseConfig();
    cfg.scheduling.memory_budget = 200;
    cfg.scheduling.register_budget = 20;

    var res = try eg.extractTieredParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer res.deinit(a);
    try t.expectEqual(@as(usize, 1), res.points.len);
    const p = &res.points[0];
    _ = try eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, p, cfg);

    // 1. NaN / negative / -inf `makespan_budget` fail closed with `error.InvalidCost`!
    for ([_]f64{ std.math.nan(f64), -1.0, -std.math.inf(f64) }) |bad| {
        var c = cfg;
        c.scheduling.makespan_budget = bad;
        try t.expectError(error.InvalidCost, eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, p, c));
        try t.expectError(error.InvalidCost, eg.extractTieredParetoOptimal(Node, CF, a, &d, &cf, c));
    }
    // 2. NaN / negative / +inf spill latencies fail closed!
    for ([_]f64{ std.math.nan(f64), -0.5, std.math.inf(f64) }) |bad| {
        var c1 = cfg;
        c1.spill.store_fixed_latency = bad;
        try t.expectError(error.InvalidCost, eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, p, c1));
        var c2 = cfg;
        c2.spill.reload_per_byte_latency = bad;
        try t.expectError(error.InvalidCost, eg.extractTieredParetoOptimal(Node, CF, a, &d, &cf, c2));
    }
    // 3. Tightened Tier-2 capacity / traffic / makespan budgets reject witness!
    {
        var c = cfg;
        c.spill.tier2_memory_budget = 99;
        try t.expectError(error.InfeasibleBudget, eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, p, c));
    }
    {
        var c = cfg;
        c.spill.max_spill_traffic_bytes = 199;
        try t.expectError(error.InfeasibleBudget, eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, p, c));
    }
    {
        var c = cfg;
        c.scheduling.makespan_budget = 19.5;
        try t.expectError(error.InfeasibleBudget, eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, p, c));
    }
    // 4. Tampered `witness_validated`, `metrics`, `actions`, `u2176` timestamp overflow!
    p.witness_validated = false;
    try t.expectError(error.InvalidTieredSchedule, eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, p, cfg));
    p.witness_validated = true;

    const saved_metrics = p.metrics;
    p.metrics.spill_traffic_bytes -= 1;
    try t.expectError(error.InvalidSchedule, eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, p, cfg));
    p.metrics = saved_metrics;

    p.metrics.base.cost += 1.0;
    try t.expectError(error.InvalidSchedule, eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, p, cfg));
    p.metrics = saved_metrics;

    const saved_action = p.actions[0];
    p.actions[0] = .keep_resident;
    try t.expectError(error.InvalidTieredSchedule, eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, p, cfg));
    p.actions[0] = saved_action;

    const saved_start = p.starts[0];
    p.starts[0] = std.math.maxInt(sp.Time);
    try t.expectError(error.InvalidSchedule, eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, p, cfg));
    p.starts[0] = saved_start;

    // 5. Missing reload before use: tamper consumer `n3` to depend directly on `spill_store`!
    var store_idx: usize = 0;
    var reload_idx: usize = 0;
    for (p.kinds, 0..) |kd, idx| {
        if (kd == .spill_store) store_idx = idx;
        if (kd == .spill_reload) reload_idx = idx;
    }
    var patched_dep_pos: ?usize = null;
    for (p.deps_flat, 0..) |dep, di| {
        if (dep == reload_idx) {
            p.deps_flat[di] = @intCast(store_idx);
            patched_dep_pos = di;
            break;
        }
    }
    try t.expect(patched_dep_pos != null);
    try t.expectError(error.InvalidTieredSchedule, eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, p, cfg));
    p.deps_flat[patched_dep_pos.?] = @intCast(reload_idx);

    // 6. Un-reloaded root: tamper `root_execs[0]` to point at `spill_store`!
    const saved_root = p.root_execs[0];
    p.root_execs[0] = @intCast(store_idx);
    try t.expectError(error.InvalidTieredSchedule, eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, p, cfg));
    p.root_execs[0] = saved_root;

    // 7. Side-effecting remat witness rejected by strict verifier!
    {
        var cheap_d = try diamondFixture(a, 1.0, true, false, false);
        defer cheap_d.deinit(a);
        var rem_res = try eg.extractTieredParetoOptimal(Node, CF, a, &cheap_d, &cf, cfg);
        defer rem_res.deinit(a);
        try t.expectEqual(eg.TensorAction.rematerialize, rem_res.points[0].actions[0]);
        cheap_d.nodes.items[0].side_effecting = true;
        rem_res.points[0].source.nodes.items[0].side_effecting = true;
        try t.expectError(error.InvalidTieredSchedule, eg.verifyTieredScheduleStrict(Node, CF, a, &cheap_d, &cf, &rem_res.points[0], cfg));
    }

    // 8. Non-spillable op spill witness rejected by strict verifier!
    {
        d.nodes.items[0].can_spill = false;
        p.source.nodes.items[0].can_spill = false;
        try t.expectError(error.InvalidTieredSchedule, eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, p, cfg));
    }
}

test "G38 per-expansion scheduling.max_states vs global max_total_states/max_expansions and conservative is_exact" {
    const a = t.allocator;
    const cf = CF{};
    var d = try diamondFixture(a, 10.0, true, true, false);
    defer d.deinit(a);
    for (d.nodes.items) |*nd| nd.lane_mask = 0b11;

    var unbounded = baseConfig();
    unbounded.scheduling.num_lanes = 2;
    unbounded.scheduling.memory_budget = 200;
    unbounded.scheduling.register_budget = 20;

    var full = try eg.extractTieredParetoOptimal(Node, CF, a, &d, &cf, unbounded);
    defer full.deinit(a);
    try t.expect(full.is_exact and full.search_complete and !full.hit_limit);
    try t.expectEqual(@as(usize, 5), full.expansions_evaluated); // 1 resident + 1 remat + 3 spill assignments!
    try t.expectEqual(@as(usize, 1), full.points.len);

    // Per-expansion `scheduling.max_states = 5` hits `plan_hit_limit` on earlier plans yet STILL visits all 5 expansions!
    var per_plan = unbounded;
    per_plan.scheduling.max_states = 5;
    per_plan.max_total_states = 1000;
    var r_plan = try eg.extractTieredParetoOptimal(Node, CF, a, &d, &cf, per_plan);
    defer r_plan.deinit(a);
    try t.expectEqual(@as(usize, 5), r_plan.expansions_evaluated);
    try t.expectEqual(@as(usize, 25), r_plan.search_states);
    try t.expect(r_plan.hit_limit and !r_plan.is_exact and !r_plan.search_complete);

    // Global `max_total_states = 10` halts globally before visiting all 5 expansions!
    var global_states = unbounded;
    global_states.scheduling.max_states = 5;
    global_states.max_total_states = 10;
    var r_gs = try eg.extractTieredParetoOptimal(Node, CF, a, &d, &cf, global_states);
    defer r_gs.deinit(a);
    try t.expectEqual(@as(usize, 2), r_gs.expansions_evaluated);
    try t.expectEqual(@as(usize, 10), r_gs.search_states);
    try t.expect(r_gs.hit_limit and !r_gs.is_exact and !r_gs.search_complete);

    // Global `max_expansions = 2` halts globally after 2 expansions!
    var global_exp = unbounded;
    global_exp.max_expansions = 2;
    var r_ge = try eg.extractTieredParetoOptimal(Node, CF, a, &d, &cf, global_exp);
    defer r_ge.deinit(a);
    try t.expectEqual(@as(usize, 2), r_ge.expansions_evaluated);
    try t.expect(r_ge.hit_limit and !r_ge.is_exact and !r_ge.search_complete);

    // Conservative `is_exact` semantics: positive non-hit state caps ALWAYS clear `is_exact`,
    // while positive non-hit expansion/frontier caps with zero state caps keep `is_exact = true`!
    var single = try dagOf(a, &.{.{ .tag = 0, .d = 1, .b = 8, .r = 1 }}, &.{0});
    defer single.deinit(a);

    var exact_cfg = baseConfig();
    exact_cfg.max_expansions = 64;
    exact_cfg.scheduling.max_frontier_points = 32;
    var r_ex = try eg.extractTieredParetoOptimal(Node, CF, a, &single, &cf, exact_cfg);
    defer r_ex.deinit(a);
    try t.expect(!r_ex.hit_limit and r_ex.is_exact and r_ex.search_complete);

    var cap_per_plan = exact_cfg;
    cap_per_plan.scheduling.max_states = 4096;
    var r_cpp = try eg.extractTieredParetoOptimal(Node, CF, a, &single, &cf, cap_per_plan);
    defer r_cpp.deinit(a);
    try t.expect(!r_cpp.hit_limit and !r_cpp.is_exact and !r_cpp.search_complete);

    var cap_total = exact_cfg;
    cap_total.max_total_states = 32768;
    var r_ct = try eg.extractTieredParetoOptimal(Node, CF, a, &single, &cf, cap_total);
    defer r_ct.deinit(a);
    try t.expect(!r_ct.hit_limit and !r_ct.is_exact and !r_ct.search_complete);
}

fn coSelectFixture(a: A) !void {
    const cf = CF{};
    var g = eg.EGraph(Node, eg.NoAnalysis).init(a);
    defer g.deinit();

    // E-Class offers two equivalent implementations of expensive `n0`:
    //   - `non_spill`: cannot remat, cannot spill -> infeasible under 200 B / 20 reg budget;
    //   - `spillable`: side-effecting (cannot remat!), CAN spill -> unlocks feasibility at makespan 20!
    const non_spill = try g.add(.{ .tag = 0, .d = 10, .b = 100, .r = 10 });
    const spillable = try g.add(.{ .tag = 10, .d = 10, .b = 100, .r = 10, .can_spill = true, .side_effecting = true });
    _ = try g.union_(non_spill, spillable);
    const n1 = try g.add(.{ .tag = 1, .d = 1, .kids = .init(&.{non_spill}) });
    const n2 = try g.add(.{ .tag = 2, .d = 5, .sb = 150, .sr = 15, .kids = .init(&.{n1}) });
    const n3 = try g.add(.{ .tag = 3, .d = 1, .kids = .init(&.{ non_spill, n2 }) });
    _ = try g.rebuild();

    var d = try diamondFixture(a, 10.0, false, false, false);
    defer d.deinit(a);
    const ops = try a.dupe(eg.HybridHwOp, &.{
        .{ .node_idx = 0, .stream = 0, .start_time = 0, .end_time = 10 },
        .{ .node_idx = 1, .stream = 0, .start_time = 10, .end_time = 11 },
        .{ .node_idx = 2, .stream = 0, .start_time = 11, .end_time = 16 },
        .{ .node_idx = 3, .stream = 0, .start_time = 16, .end_time = 17 },
    });
    defer a.free(ops);
    const baseline = eg.HybridHwParetoPoint(Node){
        .dag = d,
        .schedule = ops,
        .cost = 17,
        .makespan = 17,
        .peak_bytes = 250,
    };

    var cfg = baseConfig();
    cfg.scheduling.memory_budget = 200;
    cfg.scheduling.register_budget = 20;

    var r = try eg.refineHybridHwTieredPareto(Node, eg.NoAnalysis, CF, a, &g, &.{n3}, &baseline, &cf, .{
        .scheduling = cfg,
        .max_choice_classes = 6,
        .max_candidates = 32,
        .max_frontier_points = 32,
    });
    defer r.deinit(a);
    try t.expect(r.is_exact and r.search_complete and r.choice_space_complete);
    try t.expectEqual(@as(usize, 2), r.candidates_evaluated);
    try t.expectEqual(@as(usize, 1), r.points.len);
    try t.expectEqual(eg.TensorAction.spill_to_tier2, r.points[0].actions[0]);
    try t.expectEqual(@as(f64, 20.0), r.points[0].metrics.base.makespan);
    try eg.verifyDagEGraphEquivalence(Node, eg.NoAnalysis, a, &g, &.{n3}, &r.points[0].source);
    _ = try eg.verifyTieredScheduleStrict(Node, CF, a, &r.points[0].source, &cf, &r.points[0], cfg);
}

test "G38 E-Graph refineHybridHwTieredPareto unlocks infeasible once-only DAG via tiered spill" {
    try coSelectFixture(t.allocator);
}

fn oomSpillFixture(a: A) !void {
    const cf = CF{};
    var d = try diamondFixture(a, 10.0, true, true, false);
    defer d.deinit(a);
    var cfg = baseConfig();
    cfg.objectives = .makespan_scratch_regs_traffic;
    cfg.scheduling.max_frontier_points = 2; // Exercises frontier truncation + eviction under OOM!
    var r = try eg.extractTieredParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer r.deinit(a);
    try coSelectFixture(a);
}

test "G38 repeated operands, zero-duration spill, and multi-root spill-and-reload" {
    const a = t.allocator;
    const cf = CF{};
    // Multi-root DAG: `n0` (100 B) is BOTH a root AND feeds `n1(n0, n0)` (repeated operand!),
    // while `n2` needs 150 B scratch. Under 200 B Tier-1 budget, `n0` spills after `n1` and reloads
    // after `n2` to satisfy the root liveness contract!
    var d = try dagOf(a, &.{
        .{ .tag = 0, .d = 4, .b = 100, .r = 10, .can_spill = true },
        .{ .tag = 1, .d = 1, .kids = .init(&.{ Id.fromIndex(0), Id.fromIndex(0) }) },
        .{ .tag = 2, .d = 5, .sb = 150, .sr = 15, .kids = .init(&.{Id.fromIndex(1)}) },
    }, &.{ 0, 2 });
    defer d.deinit(a);

    var cfg = baseConfig();
    cfg.scheduling.memory_budget = 200;
    cfg.scheduling.register_budget = 20;
    cfg.spill.store_fixed_latency = 0.0;
    cfg.spill.reload_fixed_latency = 0.0;
    var res = try eg.extractTieredParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer res.deinit(a);
    try t.expect(res.is_exact);
    try t.expectEqual(@as(usize, 1), res.points.len);
    const p = &res.points[0];
    try t.expectEqual(eg.TensorAction.spill_to_tier2, p.actions[0]);
    try t.expectEqual(@as(f64, 10.0), p.metrics.base.makespan);
    try t.expectEqual(@as(u64, 150), p.metrics.base.peak_bytes);
    try t.expectEqual(@as(u64, 100), p.metrics.peak_tier2_bytes);
    try t.expectEqual(@as(u64, 200), p.metrics.spill_traffic_bytes);
    try t.expectEqual(eg.ExecKind.spill_reload, p.kinds[p.root_execs[0]]);
    _ = try eg.verifyTieredScheduleStrict(Node, CF, a, &d, &cf, p, cfg);
}

test "G38 exhaustive OOM for tiered spill+remat, frontier eviction, and E-Graph co-selection" {
    try t.checkAllAllocationFailures(t.allocator, oomSpillFixture, .{});
}
