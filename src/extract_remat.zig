//! G37 bounded pure recomputation. Enumerate canonical consumer partitions,
//! then exact integer-quantum multi-lane event schedules with resource B&B.
//! Times are u2176 multiples of 2^-1074, rounded only in reported metrics.
const std = @import("std");
const lang = @import("language.zig");
const hw = @import("extract_schedule.zig");
const Id = @import("id.zig").Id;
const A = std.mem.Allocator;
pub const Time = hw.ExactHardwareTime;
pub const max_executions: usize = 24;
const invalid: u32 = std.math.maxInt(u32);
pub const Error = hw.HwDagRefineError || error{InvalidRematerialization};
pub const RematScheduleConfig = struct {
    scheduling: hw.MultiLaneParetoConfig = .{},
    max_original_vertices: usize = 10,
    max_expanded_vertices: usize = 20,
    max_duplications: u8 = 1,
    max_expansions: usize = 64,
    max_total_states: usize = 32768,
};
pub const timeUnits = hw.exactHardwareTimeUnits;
pub const timeFloat = hw.exactHardwareTimeFloat;
fn addTime(x: Time, y: Time) Error!Time {
    const sum = @addWithOverflow(x, y);
    if (sum[1] != 0) return error.InvalidSchedule;
    return sum[0];
}
pub fn RematScheduleWitness(comptime L: type) type {
    return struct {
        source: lang.DagExpr(L),
        expanded: lang.DagExpr(L),
        origins: []u32,
        starts: []Time,
        ends: []Time,
        lanes: []u8,
        order: []u32,
        metrics: hw.HwScheduleMetrics,
        recomputations: u32,
        witness_validated: bool,
        pub fn deinit(self: *@This(), a: A) void {
            self.source.deinit(a);
            self.expanded.deinit(a);
            a.free(self.origins);
            a.free(self.starts);
            a.free(self.ends);
            a.free(self.lanes);
            a.free(self.order);
            self.* = undefined;
        }
    };
}
pub fn RematParetoResult(comptime L: type) type {
    return struct {
        points: []RematScheduleWitness(L),
        is_exact: bool,
        search_complete: bool,
        hit_limit: bool = false,
        frontier_truncated: bool = false,
        precision_fallback: bool = false,
        expansions_evaluated: usize = 0,
        candidates_evaluated: usize = 1,
        choice_space_complete: bool = true,
        search_states: usize = 0,
        pruned_budget: usize = 0,
        pruned_dominated: usize = 0,
        pub fn deinit(self: *@This(), a: A) void {
            for (self.points) |*p| p.deinit(a);
            a.free(self.points);
            self.* = undefined;
        }
    };
}
fn cloneDag(comptime L: type, a: A, d: *const lang.DagExpr(L)) A.Error!lang.DagExpr(L) {
    var out = lang.DagExpr(L){};
    errdefer out.deinit(a);
    try out.nodes.ensureTotalCapacity(a, d.nodes.items.len);
    for (d.nodes.items) |n| out.nodes.appendAssumeCapacity(try lang.cloneNode(L, n, a));
    try out.roots.appendSlice(a, d.roots.items);
    return out;
}
fn duplicationLimit(comptime CF: type, cf: *const CF, n: anytype, config: RematScheduleConfig) u8 {
    const T = @TypeOf(n.*);
    const declared = if (@hasDecl(CF, "canRemat")) cf.canRemat(n) else if (@hasField(T, "can_remat")) n.can_remat else if (@hasDecl(CF, "maxRematDuplications")) cf.maxRematDuplications(n) > 0 else if (@hasField(T, "max_remat_duplications")) n.max_remat_duplications > 0 else false;
    const side = if (@hasDecl(CF, "hasSideEffects")) cf.hasSideEffects(n) else if (@hasField(T, "side_effecting")) n.side_effecting else false;
    if (!declared or side) return 0;
    const cap = if (@hasDecl(CF, "maxRematDuplications")) cf.maxRematDuplications(n) else if (@hasField(T, "max_remat_duplications")) n.max_remat_duplications else config.max_duplications;
    return @min(config.max_duplications, cap);
}
fn topology(comptime L: type, d: *const lang.DagExpr(L), topo: *[max_executions]u32) Error!void {
    const n = d.nodes.items.len;
    if (n == 0 or n > max_executions or d.roots.items.len == 0 or d.roots.items.len > max_executions) return error.InvalidGraph;
    var degree: [max_executions]u32 = @splat(0);
    for (d.roots.items) |r| if (!r.isValid() or r.index() >= n) return error.InvalidGraph;
    for (d.nodes.items, 0..) |nd, u| {
        const kids = nd.children();
        if (kids.len > max_executions) return error.GraphTooLarge;
        for (kids, 0..) |c, i| {
            if (!c.isValid() or c.index() >= n) return error.InvalidGraph;
            if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) degree[u] += 1;
        }
    }
    var used: [max_executions]bool = @splat(false);
    for (0..n) |pos| {
        var next: ?u32 = null;
        for (0..n) |u| if (!used[u] and degree[u] == 0) {
            next = @intCast(u);
            break;
        };
        const u = next orelse return error.CycleDetected;
        used[u] = true;
        topo[pos] = u;
        for (d.nodes.items, 0..) |nd, v| {
            if (used[v]) continue;
            for (nd.children()) |c| if (c.index() == u) {
                degree[v] -= 1;
                break;
            };
        }
    }
}
fn sameSource(comptime L: type, a: A, x: *const lang.DagExpr(L), y: *const lang.DagExpr(L)) Error!void {
    if (x.nodes.items.len != y.nodes.items.len or !std.mem.eql(Id, x.roots.items, y.roots.items)) return error.InvalidRematerialization;
    for (x.nodes.items, y.nodes.items) |xn, yn| {
        if (!lang.eqlValue(L, xn, yn)) return error.InvalidRematerialization;
    }
    _ = a;
}

/// Structural induction on origin/operand maps proves identical value trees;
/// purity is an explicit supplied model contract, not arbitrary kernel proof.
/// Replay uses only carried exact event times, never trusted peak/cost claims.
pub fn verifyRematScheduleStrict(comptime L: type, comptime CF: type, a: A, original: *const lang.DagExpr(L), cf: *const CF, w: *const RematScheduleWitness(L), config: RematScheduleConfig) Error!hw.HwScheduleMetrics {
    try config.scheduling.transfers.validate();
    const m = config.scheduling.num_lanes;
    if (m == 0 or m > 8) return error.InvalidStreams;
    if (std.math.isNan(config.scheduling.makespan_budget) or config.scheduling.makespan_budget < 0) return error.InvalidCost;
    const n = original.nodes.items.len;
    const k = w.expanded.nodes.items.len;
    if (n > config.max_original_vertices or k > config.max_expanded_vertices or k > max_executions) return error.GraphTooLarge;
    var topo: [max_executions]u32 = undefined;
    try topology(L, original, &topo);
    try sameSource(L, a, original, &w.source);
    try topology(L, &w.expanded, &topo);
    if (w.origins.len != k or w.starts.len != k or w.ends.len != k or w.lanes.len != k or w.order.len != k or w.expanded.roots.items.len != original.roots.items.len or !w.witness_validated) return error.InvalidRematerialization;
    var models: [max_executions]hw.MultiLaneNodeHwModel = undefined;
    var counts: [max_executions]u32 = @splat(0);
    for (original.nodes.items, 0..) |*nd, u| models[u] = try hw.readMultiLaneNodeHwModel(CF, cf, nd, m);
    for (w.origins) |u| {
        if (u >= n) return error.InvalidRematerialization;
        counts[u] += 1;
    }
    for (original.nodes.items, 0..) |*nd, u| if (counts[u] == 0 or counts[u] > 1 + @as(u32, duplicationLimit(CF, cf, nd, config))) return error.InvalidRematerialization;
    if (w.recomputations != k - n) return error.InvalidRematerialization;
    for (w.expanded.nodes.items, 0..) |nd, e| {
        const orig = w.origins[e];
        const kids = nd.children();
        const source = original.nodes.items[orig];
        if (kids.len != source.children().len) return error.InvalidRematerialization;
        var canonical = try lang.cloneNode(L, nd, a);
        defer lang.deinitNode(L, &canonical, a);
        for (kids, source.children(), 0..) |child, expected, i| {
            if (w.origins[child.index()] != expected.index()) return error.InvalidRematerialization;
            for (kids[0..i], source.children()[0..i]) |prev, expected_prev| if (expected_prev == expected and prev != child) return error.InvalidRematerialization;
            canonical.childrenMut()[i] = expected;
        }
        if (!lang.eqlValue(L, canonical, source)) return error.InvalidRematerialization;
    }
    for (w.expanded.roots.items, original.roots.items) |r, expected| if (w.origins[r.index()] != expected.index()) return error.InvalidRematerialization;
    var seen: [max_executions]bool = @splat(false);
    var rank: [max_executions]u32 = undefined;
    var previous: Time = 0;
    var positives = false;
    for (w.order, 0..) |u, pos| {
        if (u >= k or seen[u]) return error.InvalidSchedule;
        seen[u] = true;
        rank[u] = @intCast(pos);
        if (pos > 0 and w.starts[u] < previous) return error.InvalidSchedule;
        if (w.starts[u] != previous) positives = false;
        const zero = w.ends[u] == w.starts[u];
        if (zero and positives) return error.InvalidSchedule;
        if (!zero) positives = true;
        previous = w.starts[u];
    }
    var uses: [max_executions]u32 = @splat(0);
    var pinned: [max_executions]bool = @splat(false);
    for (w.expanded.roots.items) |r| pinned[r.index()] = true;
    var cost: Time = 0;
    var events: u32 = 0;
    var makespan: Time = 0;
    for (w.expanded.nodes.items, 0..) |nd, u| {
        const md = models[w.origins[u]];
        const lane = w.lanes[u];
        if (lane >= m or md.lane_mask & (@as(u8, 1) << @as(u3, @intCast(lane))) == 0) return error.StreamMaskViolation;
        const d = try timeUnits(md.onLane(lane));
        if (w.ends[u] != try addTime(w.starts[u], d)) return error.InvalidSchedule;
        cost += d;
        makespan = @max(makespan, w.ends[u]);
        const kids = nd.children();
        for (kids, 0..) |c, i| {
            if (std.mem.indexOfScalar(Id, kids[0..i], c) != null) continue;
            const v = c.index();
            uses[v] += 1;
            const delay = try timeUnits(try config.scheduling.transfers.transferLatency(w.lanes[v], lane, models[w.origins[v]].out_bytes));
            if (w.starts[u] < try addTime(w.ends[v], delay) or (w.ends[v] == w.starts[u] and w.starts[v] == w.starts[u] and rank[v] >= rank[u])) return error.DependencyViolation;
            cost += delay;
            if (config.scheduling.transfers.active() and w.lanes[v] != lane) events += 1;
        }
    }
    var event_times: [2 * max_executions]Time = undefined;
    for (0..k) |u| {
        event_times[2 * u] = w.starts[u];
        event_times[2 * u + 1] = w.ends[u];
    }
    std.mem.sort(Time, event_times[0 .. 2 * k], {}, std.sort.asc(Time));
    var status: [max_executions]u8 = @splat(0);
    var live: [max_executions]bool = @splat(false);
    var occupied: [8]u32 = @splat(invalid);
    var bytes: u64 = 0;
    var regs: u32 = 0;
    var vals: u32 = 0;
    var pb: u64 = 0;
    var pr: u32 = 0;
    var pv: u32 = 0;
    const Finish = struct {
        fn run(u: u32, dag: *const lang.DagExpr(L), origins: []const u32, ms: []const hw.MultiLaneNodeHwModel, st: *[max_executions]u8, lv: *[max_executions]bool, ru: *[max_executions]u32, pin: *const [max_executions]bool, b: *u64, r: *u32, v: *u32) void {
            st[u] = 2;
            const md = ms[origins[u]];
            b.* -= md.scr_bytes;
            r.* -= md.scr_regs;
            const kids = dag.nodes.items[u].children();
            for (kids, 0..) |c, i| {
                if (std.mem.indexOfScalar(Id, kids[0..i], c) != null) continue;
                const p = c.index();
                ru[p] -= 1;
                if (ru[p] == 0 and !pin[p]) {
                    lv[p] = false;
                    b.* -= ms[origins[p]].out_bytes;
                    r.* -= ms[origins[p]].out_regs;
                    v.* -= 1;
                }
            }
            if (ru[u] == 0 and !pin[u]) {
                lv[u] = false;
                b.* -= md.out_bytes;
                r.* -= md.out_regs;
                v.* -= 1;
            }
        }
    };
    for (event_times[0 .. 2 * k], 0..) |time, idx| {
        if (idx > 0 and time == event_times[idx - 1]) continue;
        for (0..k) |u| if (status[u] == 1 and w.ends[u] == time) {
            occupied[w.lanes[u]] = invalid;
            Finish.run(@intCast(u), &w.expanded, w.origins, models[0..n], &status, &live, &uses, &pinned, &bytes, &regs, &vals);
        };
        for (w.order) |u| if (w.starts[u] == time) {
            if (status[u] != 0 or occupied[w.lanes[u]] != invalid) return error.StreamOverlapViolation;
            for (w.expanded.nodes.items[u].children()) |c| if (status[c.index()] != 2 or !live[c.index()]) return error.DependencyViolation;
            const md = models[w.origins[u]];
            const nb = @as(u128, bytes) + md.out_bytes + md.scr_bytes;
            const nr = @as(u64, regs) + md.out_regs + md.scr_regs;
            if (nb > config.scheduling.memory_budget or nr > config.scheduling.register_budget or vals + 1 > config.scheduling.max_live_values) return error.InfeasibleBudget;
            bytes = @intCast(nb);
            regs = @intCast(nr);
            vals += 1;
            pb = @max(pb, bytes);
            pr = @max(pr, regs);
            pv = @max(pv, vals);
            status[u] = 1;
            live[u] = true;
            occupied[w.lanes[u]] = u;
            if (w.ends[u] == time) {
                occupied[w.lanes[u]] = invalid;
                Finish.run(u, &w.expanded, w.origins, models[0..n], &status, &live, &uses, &pinned, &bytes, &regs, &vals);
            }
        };
    }
    for (status[0..k]) |st| if (st != 2) return error.InvalidSchedule;
    const metrics = hw.HwScheduleMetrics{ .makespan = try timeFloat(makespan), .cost = try timeFloat(cost), .peak_bytes = pb, .peak_regs = pr, .peak_live_values = pv, .sync_events = events };
    if (config.scheduling.transfers.max_sync_events) |cap| if (events > cap) return error.InfeasibleBudget;
    if (metrics.makespan > config.scheduling.makespan_budget) return error.InfeasibleBudget;
    if (!std.meta.eql(metrics, w.metrics) or @as(u64, @bitCast(metrics.cost)) != @as(u64, @bitCast(w.metrics.cost)) or @as(u64, @bitCast(metrics.makespan)) != @as(u64, @bitCast(w.metrics.makespan))) return error.InvalidSchedule;
    return metrics;
}

const Plan = struct { len: usize = 0, origins: [max_executions]u32 = @splat(invalid), deps: [max_executions][max_executions]u32 = @splat(@splat(invalid)), roots: [max_executions]u32 = @splat(invalid) };
const State = struct { status: [max_executions]u8 = @splat(0), live: [max_executions]bool = @splat(false), starts: [max_executions]Time = @splat(0), ends: [max_executions]Time = @splat(0), lanes: [max_executions]u8 = @splat(0), uses: [max_executions]u32 = @splat(0), order: [max_executions]u32 = @splat(invalid), started: usize = 0, done: usize = 0, now: Time = 0, positive_phase: bool = false, bytes: u64 = 0, regs: u32 = 0, vals: u32 = 0, pb: u64 = 0, pr: u32 = 0, pv: u32 = 0, events: u32 = 0 };

pub fn extractRematParetoOptimal(comptime L: type, comptime CF: type, a: A, dag: *const lang.DagExpr(L), cf: *const CF, config: RematScheduleConfig) Error!RematParetoResult(L) {
    const n = dag.nodes.items.len;
    if (n > config.max_original_vertices or config.max_original_vertices > max_executions or config.max_expanded_vertices > max_executions or config.max_expanded_vertices < n) return error.GraphTooLarge;
    if (config.scheduling.num_lanes == 0 or config.scheduling.num_lanes > 8) return error.InvalidStreams;
    if (std.math.isNan(config.scheduling.makespan_budget) or config.scheduling.makespan_budget < 0) return error.InvalidCost;
    try config.scheduling.transfers.validate();
    var topo: [max_executions]u32 = undefined;
    try topology(L, dag, &topo);
    var models: [max_executions]hw.MultiLaneNodeHwModel = undefined;
    for (dag.nodes.items, 0..) |*nd, u| {
        models[u] = try hw.readMultiLaneNodeHwModel(CF, cf, nd, config.scheduling.num_lanes);
        for (0..config.scheduling.num_lanes) |x| for (0..config.scheduling.num_lanes) |y| {
            _ = try config.scheduling.transfers.transferLatency(@intCast(x), @intCast(y), models[u].out_bytes);
        };
    }
    const Runner = struct {
        a: A,
        dag: *const lang.DagExpr(L),
        cf: *const CF,
        cfg: RematScheduleConfig,
        models: []const hw.MultiLaneNodeHwModel,
        topo: []const u32,
        points: std.ArrayList(RematScheduleWitness(L)) = .empty,
        expansions: usize = 0,
        states: usize = 0,
        plan_states: usize = 0,
        plan_hit_limit: bool = false,
        global_hit_limit: bool = false,
        hit_limit: bool = false,
        frontier_truncated: bool = false,
        precision: bool = false,
        pruned_budget: usize = 0,
        pruned_dominated: usize = 0,
        fn globalStop(self: *const @This()) bool {
            return self.global_hit_limit;
        }
        fn addPoint(self: *@This(), expanded: *const lang.DagExpr(L), origins: []const u32, s: State) Error!void {
            var cost: Time = 0;
            for (expanded.nodes.items, 0..) |nd, u| {
                cost += try timeUnits(self.models[origins[u]].onLane(s.lanes[u]));
                const kids = nd.children();
                for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) {
                    cost += try timeUnits(try self.cfg.scheduling.transfers.transferLatency(s.lanes[c.index()], s.lanes[u], self.models[origins[c.index()]].out_bytes));
                };
            }
            const mk = timeFloat(s.now) catch {
                self.precision = true;
                return;
            };
            const total = timeFloat(cost) catch {
                self.precision = true;
                return;
            };
            const metrics = hw.HwScheduleMetrics{ .makespan = mk, .cost = total, .peak_bytes = s.pb, .peak_regs = s.pr, .peak_live_values = s.pv, .sync_events = s.events };
            if (mk > self.cfg.scheduling.makespan_budget) return;
            for (self.points.items) |p| if (hw.paretoDominatesOrWinsTie(self.cfg.scheduling.objectives, p.metrics, metrics)) return;
            const k = expanded.nodes.items.len;
            const borrowed = RematScheduleWitness(L){ .source = self.dag.*, .expanded = expanded.*, .origins = @constCast(origins), .starts = @constCast(s.starts[0..k]), .ends = @constCast(s.ends[0..k]), .lanes = @constCast(s.lanes[0..k]), .order = @constCast(s.order[0..k]), .metrics = metrics, .recomputations = @intCast(k - self.dag.nodes.items.len), .witness_validated = true };
            _ = try verifyRematScheduleStrict(L, CF, self.a, self.dag, self.cf, &borrowed, self.cfg);
            var source = try cloneDag(L, self.a, self.dag);
            errdefer source.deinit(self.a);
            var clone = try cloneDag(L, self.a, expanded);
            errdefer clone.deinit(self.a);
            const out_origins = try self.a.dupe(u32, origins);
            errdefer self.a.free(out_origins);
            const starts = try self.a.dupe(Time, s.starts[0..k]);
            errdefer self.a.free(starts);
            const ends = try self.a.dupe(Time, s.ends[0..k]);
            errdefer self.a.free(ends);
            const lanes = try self.a.dupe(u8, s.lanes[0..k]);
            errdefer self.a.free(lanes);
            const order = try self.a.dupe(u32, s.order[0..k]);
            errdefer self.a.free(order);
            try self.points.ensureUnusedCapacity(self.a, 1);
            var keep: usize = 0;
            for (self.points.items) |*p| {
                if (hw.paretoDominatesOrWinsTie(self.cfg.scheduling.objectives, metrics, p.metrics)) p.deinit(self.a) else {
                    self.points.items[keep] = p.*;
                    keep += 1;
                }
            }
            self.points.items.len = keep;
            self.points.appendAssumeCapacity(.{ .source = source, .expanded = clone, .origins = out_origins, .starts = starts, .ends = ends, .lanes = lanes, .order = order, .metrics = metrics, .recomputations = @intCast(k - self.dag.nodes.items.len), .witness_validated = true });
            if (self.cfg.scheduling.max_frontier_points != 0 and self.points.items.len > self.cfg.scheduling.max_frontier_points) {
                self.frontier_truncated = true;
                self.sort();
                for (self.points.items[self.cfg.scheduling.max_frontier_points..]) |*p| p.deinit(self.a);
                self.points.items.len = self.cfg.scheduling.max_frontier_points;
            }
        }
        fn sort(self: *@This()) void {
            std.mem.sort(RematScheduleWitness(L), self.points.items, {}, struct {
                fn lt(_: void, x: RematScheduleWitness(L), y: RematScheduleWitness(L)) bool {
                    return hw.paretoBetterMetrics(x.metrics, y.metrics);
                }
            }.lt);
        }
        fn ready(_: *const @This(), expanded: *const lang.DagExpr(L), s: State, u: usize) bool {
            if (s.status[u] != 0) return false;
            for (expanded.nodes.items[u].children()) |c| if (s.status[c.index()] != 2) return false;
            return true;
        }
        fn arrival(self: *const @This(), expanded: *const lang.DagExpr(L), origins: []const u32, s: State, u: usize, l: u8) Error!Time {
            var time: Time = 0;
            for (expanded.nodes.items[u].children()) |c| {
                const v = c.index();
                time = @max(time, s.ends[v] + try timeUnits(try self.cfg.scheduling.transfers.transferLatency(s.lanes[v], l, self.models[origins[v]].out_bytes)));
            }
            return time;
        }
        fn finish(self: *const @This(), expanded: *const lang.DagExpr(L), origins: []const u32, pinned: []const bool, s: *State, u: usize) void {
            s.status[u] = 2;
            s.done += 1;
            const md = self.models[origins[u]];
            s.bytes -= md.scr_bytes;
            s.regs -= md.scr_regs;
            const kids = expanded.nodes.items[u].children();
            for (kids, 0..) |c, i| {
                if (std.mem.indexOfScalar(Id, kids[0..i], c) != null) continue;
                const v = c.index();
                s.uses[v] -= 1;
                if (s.uses[v] == 0 and !pinned[v]) {
                    s.live[v] = false;
                    s.bytes -= self.models[origins[v]].out_bytes;
                    s.regs -= self.models[origins[v]].out_regs;
                    s.vals -= 1;
                }
            }
            if (s.uses[u] == 0 and !pinned[u]) {
                s.live[u] = false;
                s.bytes -= md.out_bytes;
                s.regs -= md.out_regs;
                s.vals -= 1;
            }
        }
        fn dfs(self: *@This(), expanded: *const lang.DagExpr(L), origins: []const u32, pinned: []const bool, s: State) Error!void {
            if (self.globalStop() or self.plan_hit_limit) return;
            if (self.cfg.max_total_states != 0 and self.states >= self.cfg.max_total_states) {
                self.hit_limit = true;
                self.global_hit_limit = true;
                return;
            }
            if (self.cfg.scheduling.max_states != 0 and self.plan_states >= self.cfg.scheduling.max_states) {
                self.hit_limit = true;
                self.plan_hit_limit = true;
                return;
            }
            self.states += 1;
            self.plan_states += 1;
            const k = expanded.nodes.items.len;
            if (s.done == k) return self.addPoint(expanded, origins, s);
            // Admissible resource and exact-time lower bounds (relax occupation,
            // transfers and dependency tails rather than guessing an upper bound).
            var lb = s.now;
            var lower_b: u128 = s.pb;
            var lower_r: u64 = s.pr;
            for (expanded.nodes.items, 0..) |nd, u| if (s.status[u] == 0) {
                const md = self.models[origins[u]];
                var duration_min: Time = std.math.maxInt(Time);
                for (0..self.cfg.scheduling.num_lanes) |l| if (md.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l))) != 0) {
                    duration_min = @min(duration_min, try timeUnits(md.onLane(@intCast(l))));
                };
                lb = @max(lb, s.now + duration_min);
                var req_b: u128 = @as(u128, md.out_bytes) + md.scr_bytes;
                var req_r: u64 = @as(u64, md.out_regs) + md.scr_regs;
                const kids = nd.children();
                for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) {
                    req_b += self.models[origins[c.index()]].out_bytes;
                    req_r += self.models[origins[c.index()]].out_regs;
                };
                lower_b = @max(lower_b, req_b);
                lower_r = @max(lower_r, req_r);
            };
            for (0..k) |u| if (s.status[u] == 1) {
                lb = @max(lb, s.ends[u]);
            };
            const lb_float = timeFloat(lb) catch {
                self.precision = true;
                return;
            };
            if (lower_b > self.cfg.scheduling.memory_budget or lower_r > self.cfg.scheduling.register_budget or lb_float > self.cfg.scheduling.makespan_budget) {
                self.pruned_budget += 1;
                return;
            }
            if (self.cfg.scheduling.enable_dominance_pruning) for (self.points.items) |p| {
                if (p.metrics.makespan <= lb_float and p.metrics.peak_bytes <= lower_b and (self.cfg.scheduling.objectives != .makespan_scratch_regs or p.metrics.peak_regs <= lower_r) and (p.metrics.makespan < lb_float or p.metrics.peak_bytes < lower_b or (self.cfg.scheduling.objectives == .makespan_scratch_regs and p.metrics.peak_regs < lower_r))) {
                    self.pruned_dominated += 1;
                    return;
                }
            };
            for (expanded.nodes.items, 0..) |nd, u| {
                if (!self.ready(expanded, s, u)) continue;
                const md = self.models[origins[u]];
                for (0..self.cfg.scheduling.num_lanes) |l_| {
                    const l: u8 = @intCast(l_);
                    if (md.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l))) == 0) continue;
                    var occupied = false;
                    for (0..k) |v| if (s.status[v] == 1 and s.lanes[v] == l) {
                        occupied = true;
                        break;
                    };
                    if (occupied or try self.arrival(expanded, origins, s, u, l) > s.now) continue;
                    const duration = try timeUnits(md.onLane(l));
                    if (duration == 0 and s.positive_phase) continue;
                    var q = s;
                    const nb = @as(u128, s.bytes) + md.out_bytes + md.scr_bytes;
                    const nr = @as(u64, s.regs) + md.out_regs + md.scr_regs;
                    if (nb > self.cfg.scheduling.memory_budget or nr > self.cfg.scheduling.register_budget or s.vals + 1 > self.cfg.scheduling.max_live_values) {
                        self.pruned_budget += 1;
                        continue;
                    }
                    const kids = nd.children();
                    if (self.cfg.scheduling.transfers.active()) for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null and s.lanes[c.index()] != l) {
                        q.events += 1;
                    };
                    if (self.cfg.scheduling.transfers.max_sync_events) |cap| if (q.events > cap) {
                        self.pruned_budget += 1;
                        continue;
                    };
                    q.status[u] = 1;
                    q.live[u] = true;
                    q.starts[u] = s.now;
                    q.ends[u] = s.now + duration;
                    q.lanes[u] = l;
                    q.order[q.started] = @intCast(u);
                    q.started += 1;
                    q.bytes = @intCast(nb);
                    q.regs = @intCast(nr);
                    q.vals += 1;
                    q.pb = @max(q.pb, q.bytes);
                    q.pr = @max(q.pr, q.regs);
                    q.pv = @max(q.pv, q.vals);
                    if (duration == 0) self.finish(expanded, origins, pinned, &q, u) else q.positive_phase = true;
                    try self.dfs(expanded, origins, pinned, q);
                    if (self.globalStop() or self.plan_hit_limit) return;
                }
            }
            var next: ?Time = null;
            for (expanded.nodes.items, 0..) |nd, u| {
                if (s.status[u] == 1) next = if (next) |old| @min(old, s.ends[u]) else s.ends[u];
                if (self.ready(expanded, s, u)) for (0..self.cfg.scheduling.num_lanes) |l| {
                    if (self.models[origins[u]].lane_mask & (@as(u8, 1) << @as(u3, @intCast(l))) == 0) continue;
                    const arrival_time = try self.arrival(expanded, origins, s, u, @intCast(l));
                    if (arrival_time > s.now) next = if (next) |old| @min(old, arrival_time) else arrival_time;
                };
                _ = nd;
            }
            if (next) |time| {
                if (time <= s.now) return error.InvalidSchedule;
                var q = s;
                q.now = time;
                q.positive_phase = false;
                for (0..k) |u| if (q.status[u] == 1 and q.ends[u] == time) self.finish(expanded, origins, pinned, &q, u);
                try self.dfs(expanded, origins, pinned, q);
            }
        }
        fn evaluate(self: *@This(), plan: Plan) Error!void {
            if (self.globalStop()) return;
            if (self.cfg.max_expansions != 0 and self.expansions >= self.cfg.max_expansions) {
                self.hit_limit = true;
                self.global_hit_limit = true;
                return;
            }
            if (self.cfg.max_total_states != 0 and self.states >= self.cfg.max_total_states) {
                self.hit_limit = true;
                self.global_hit_limit = true;
                return;
            }
            self.expansions += 1;
            self.plan_states = 0;
            self.plan_hit_limit = false;
            var expanded = lang.DagExpr(L){};
            defer expanded.deinit(self.a);
            try expanded.nodes.ensureTotalCapacity(self.a, plan.len);
            for (plan.origins[0..plan.len], 0..) |u, e| {
                var node = try lang.cloneNode(L, self.dag.nodes.items[u], self.a);
                errdefer lang.deinitNode(L, &node, self.a);
                for (node.childrenMut(), 0..) |*slot, chi| slot.* = Id.fromIndex(plan.deps[e][chi]);
                expanded.nodes.appendAssumeCapacity(node);
            }
            for (0..self.dag.roots.items.len) |ri| try expanded.roots.append(self.a, Id.fromIndex(plan.roots[ri]));
            var pinned: [max_executions]bool = @splat(false);
            for (expanded.roots.items) |r| pinned[r.index()] = true;
            var s = State{};
            for (expanded.nodes.items) |nd| {
                const kids = nd.children();
                for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) {
                    s.uses[c.index()] += 1;
                };
            }
            try self.dfs(&expanded, plan.origins[0..plan.len], pinned[0..plan.len], s);
        }
        const Ref = struct { exec: u32, slot: u32 };
        fn partition(self: *@This(), plan: Plan, pos: usize, u: u32, refs: []const Ref, labels: *[max_executions + 1]u8, at: usize, groups: u8, max_groups: u8) Error!void {
            if (self.globalStop()) return;
            if (at < refs.len) {
                const upper = @min(groups, max_groups - 1);
                for (0..@as(usize, upper) + 1) |label| {
                    if (self.globalStop()) return;
                    labels[at] = @intCast(label);
                    try self.partition(plan, pos, u, refs, labels, at + 1, @max(groups, @as(u8, @intCast(label + 1))), max_groups);
                }
                return;
            }
            const count = @max(@as(u8, 1), groups);
            if (plan.len + count > self.cfg.max_expanded_vertices) {
                self.frontier_truncated = true;
                return;
            }
            var next = plan;
            const first: usize = next.len;
            for (0..count) |i| {
                next.origins[first + i] = u;
                next.len += 1;
            }
            for (refs, 0..) |ref, i| {
                const exec = first + labels[i];
                if (ref.exec == invalid) {
                    for (self.dag.roots.items, 0..) |r, ri| if (r.index() == u) {
                        next.roots[ri] = @intCast(exec);
                    };
                } else {
                    const original_consumer = self.dag.nodes.items[next.origins[ref.exec]];
                    for (original_consumer.children(), 0..) |c, chi| if (c.index() == u) {
                        next.deps[ref.exec][chi] = @intCast(exec);
                    };
                }
            }
            try self.expand(next, pos);
        }
        fn expand(self: *@This(), plan: Plan, pos: usize) Error!void {
            if (self.globalStop()) return;
            if (pos == 0) return self.evaluate(plan);
            const u = self.topo[pos - 1];
            var refs: [max_executions + 1]Ref = undefined;
            var length: usize = 0;
            for (self.dag.roots.items) |r| if (r.index() == u) {
                refs[length] = .{ .exec = invalid, .slot = 0 };
                length += 1;
                break;
            };
            for (plan.origins[0..plan.len], 0..) |orig, e| for (self.dag.nodes.items[orig].children(), 0..) |c, chi| if (c.index() == u) {
                refs[length] = .{ .exec = @intCast(e), .slot = @intCast(chi) };
                length += 1;
                break;
            };
            var labels: [max_executions + 1]u8 = @splat(0);
            const max_groups: u8 = @intCast(@min(@as(usize, duplicationLimit(CF, self.cf, &self.dag.nodes.items[u], self.cfg)) + 1, @max(@as(usize, 1), length)));
            // Restricted-growth partitions quotient only identical clone labels.
            try self.partition(plan, pos - 1, u, refs[0..length], &labels, if (length == 0) 0 else 1, if (length == 0) 0 else 1, max_groups);
        }
    };
    var runner = Runner{ .a = a, .dag = dag, .cf = cf, .cfg = config, .models = models[0..n], .topo = topo[0..n] };
    errdefer {
        for (runner.points.items) |*p| p.deinit(a);
        runner.points.deinit(a);
    }
    try runner.expand(.{}, n);
    runner.sort();
    const exact = !runner.hit_limit and !runner.frontier_truncated and !runner.precision and config.scheduling.max_states == 0 and config.max_total_states == 0;
    return .{ .points = try runner.points.toOwnedSlice(a), .is_exact = exact, .search_complete = exact, .hit_limit = runner.hit_limit, .frontier_truncated = runner.frontier_truncated, .precision_fallback = runner.precision, .expansions_evaluated = runner.expansions, .search_states = runner.states, .pruned_budget = runner.pruned_budget, .pruned_dominated = runner.pruned_dominated };
}
