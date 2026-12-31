//! G38 exact bounded 3-action tiered memory-spill + rematerialization Pareto B&B.
//!
//! Each eligible source tensor chooses among 3 hardware actions:
//!   - `keep_resident`: single compute execution, kept live in Tier-1 across uses;
//!   - `rematerialize`: pure recomputation across canonical consumer partitions (G37);
//!   - `spill_to_tier2`: single compute execution + explicit `spill_store` (Tier-1 -> Tier-2)
//!     freeing Tier-1 SMEM/registers across the intervening live range + explicit
//!     `spill_reload` execution(s) (Tier-2 -> Tier-1) before later uses, charging exact
//!     `spill_store_latency`, `spill_reload_latency`, `peak_tier2_bytes`, and
//!     `spill_traffic_bytes`.
//!
//! Event timestamps use exact `u2176` multiples of `2^-1074` (rounded once to binary64
//! RNE in reported `makespan` and `cost`). All G33-G37 safety, strict replay, per-plan
//! vs global state-limit separation, and conservative `is_exact` invariants are preserved.

const std = @import("std");
const lang = @import("language.zig");
const hw = @import("extract_schedule.zig");
const Id = @import("id.zig").Id;
const A = std.mem.Allocator;

pub const Time = hw.ExactHardwareTime;
pub const max_executions: usize = 24;
const invalid: u32 = std.math.maxInt(u32);

pub const Error = hw.HwDagRefineError || error{InvalidTieredSchedule};

pub const TensorAction = enum(u8) {
    keep_resident,
    rematerialize,
    spill_to_tier2,
};

pub const ExecKind = enum(u8) {
    compute,
    spill_store,
    spill_reload,
};

pub const TieredParetoObjectives = enum {
    /// 2D: `(makespan, peak_bytes)` — matches G34-G37 `.makespan_scratch`.
    makespan_scratch,
    /// 3D: `(makespan, peak_bytes, peak_regs)` — matches G34-G37 `.makespan_scratch_regs`.
    makespan_scratch_regs,
    /// 3D: `(makespan, peak_bytes, spill_traffic_bytes)`.
    makespan_scratch_traffic,
    /// 4D: `(makespan, peak_bytes, peak_regs, spill_traffic_bytes)`.
    makespan_scratch_regs_traffic,
};

pub const SpillModelConfig = struct {
    store_fixed_latency: f64 = 0.0,
    store_per_byte_latency: f64 = 0.0,
    reload_fixed_latency: f64 = 0.0,
    reload_per_byte_latency: f64 = 0.0,
    /// Optional lane mask for `spill_store` executions (`null` = all active lanes).
    store_lane_mask: ?u8 = null,
    /// Optional lane mask for `spill_reload` executions (`null` = all active lanes).
    reload_lane_mask: ?u8 = null,
    /// Transient Tier-1 workspace required while executing a `spill_store`.
    store_scratch_bytes: u64 = 0,
    store_scratch_regs: u32 = 0,
    /// Transient Tier-1 workspace required while executing a `spill_reload`.
    reload_scratch_bytes: u64 = 0,
    reload_scratch_regs: u32 = 0,
    /// Hard ceiling on simultaneous Tier-2 (VRAM/L2) spilled bytes.
    tier2_memory_budget: u64 = std.math.maxInt(u64),
    /// Hard ceiling on cumulative Tier-2 spill traffic bytes (stores + reloads).
    max_spill_traffic_bytes: u64 = std.math.maxInt(u64),
    /// Maximum reload executions per spilled tensor (`0` disables spilling).
    max_reloads: u8 = 1,
    /// Maximum distinct source vertices choosing `spill_to_tier2` in one plan (`0` disables spilling).
    max_spilled_tensors: u8 = 4,
    /// When `false` (default), spilling is opt-in via `CF.canSpill` or `Node.can_spill`.
    /// When `true`, any node without an explicit `false` declaration may spill.
    allow_spill_all: bool = false,

    pub fn validate(self: @This(), num_lanes: u8) Error!void {
        if (num_lanes == 0 or num_lanes > 8) return error.InvalidStreams;
        for ([_]f64{
            self.store_fixed_latency,
            self.store_per_byte_latency,
            self.reload_fixed_latency,
            self.reload_per_byte_latency,
        }) |v| {
            if (!std.math.isFinite(v) or v < 0.0) return error.InvalidCost;
        }
        const all: u8 = @intCast((@as(u16, 1) << @as(u4, @intCast(num_lanes))) - 1);
        if (self.store_lane_mask) |mask| {
            if (mask == 0) return error.InvalidStreams;
            if ((mask & all) == 0) return error.StreamMaskViolation;
        }
        if (self.reload_lane_mask) |mask| {
            if (mask == 0) return error.InvalidStreams;
            if ((mask & all) == 0) return error.StreamMaskViolation;
        }
    }

    pub fn effectiveStoreMask(self: @This(), num_lanes: u8) u8 {
        const all: u8 = @intCast((@as(u16, 1) << @as(u4, @intCast(num_lanes))) - 1);
        return if (self.store_lane_mask) |m| (m & all) else all;
    }

    pub fn effectiveReloadMask(self: @This(), num_lanes: u8) u8 {
        const all: u8 = @intCast((@as(u16, 1) << @as(u4, @intCast(num_lanes))) - 1);
        return if (self.reload_lane_mask) |m| (m & all) else all;
    }
};

pub const TieredScheduleConfig = struct {
    scheduling: hw.MultiLaneParetoConfig = .{},
    spill: SpillModelConfig = .{},
    objectives: TieredParetoObjectives = .makespan_scratch,
    max_original_vertices: usize = 10,
    max_expanded_vertices: usize = 20,
    max_duplications: u8 = 1,
    max_expansions: usize = 64,
    max_total_states: usize = 32768,
};

pub const TieredScheduleMetrics = struct {
    base: hw.HwScheduleMetrics,
    peak_tier2_bytes: u64 = 0,
    spill_traffic_bytes: u64 = 0,
    recomputations: u32 = 0,
    spills: u32 = 0,
    reloads: u32 = 0,
};

pub const timeUnits = hw.exactHardwareTimeUnits;
pub const timeFloat = hw.exactHardwareTimeFloat;

fn addTime(x: Time, y: Time) Error!Time {
    const sum = @addWithOverflow(x, y);
    if (sum[1] != 0) return error.InvalidSchedule;
    return sum[0];
}

pub fn tieredBetterMetrics(a: TieredScheduleMetrics, b: TieredScheduleMetrics) bool {
    if (a.base.makespan != b.base.makespan) return a.base.makespan < b.base.makespan;
    if (a.base.cost != b.base.cost) return a.base.cost < b.base.cost;
    if (a.base.peak_bytes != b.base.peak_bytes) return a.base.peak_bytes < b.base.peak_bytes;
    if (a.base.peak_regs != b.base.peak_regs) return a.base.peak_regs < b.base.peak_regs;
    if (a.base.peak_live_values != b.base.peak_live_values) return a.base.peak_live_values < b.base.peak_live_values;
    if (a.base.sync_events != b.base.sync_events) return a.base.sync_events < b.base.sync_events;
    if (a.spill_traffic_bytes != b.spill_traffic_bytes) return a.spill_traffic_bytes < b.spill_traffic_bytes;
    if (a.peak_tier2_bytes != b.peak_tier2_bytes) return a.peak_tier2_bytes < b.peak_tier2_bytes;
    if (a.spills != b.spills) return a.spills < b.spills;
    if (a.reloads != b.reloads) return a.reloads < b.reloads;
    return a.recomputations < b.recomputations;
}

pub fn tieredPrimaryEqual(obj: TieredParetoObjectives, a: TieredScheduleMetrics, b: TieredScheduleMetrics) bool {
    return switch (obj) {
        .makespan_scratch => a.base.makespan == b.base.makespan and a.base.peak_bytes == b.base.peak_bytes,
        .makespan_scratch_regs => a.base.makespan == b.base.makespan and a.base.peak_bytes == b.base.peak_bytes and a.base.peak_regs == b.base.peak_regs,
        .makespan_scratch_traffic => a.base.makespan == b.base.makespan and a.base.peak_bytes == b.base.peak_bytes and a.spill_traffic_bytes == b.spill_traffic_bytes,
        .makespan_scratch_regs_traffic => a.base.makespan == b.base.makespan and a.base.peak_bytes == b.base.peak_bytes and a.base.peak_regs == b.base.peak_regs and a.spill_traffic_bytes == b.spill_traffic_bytes,
    };
}

pub fn tieredWeaklyDominates(obj: TieredParetoObjectives, a: TieredScheduleMetrics, b: TieredScheduleMetrics) bool {
    return switch (obj) {
        .makespan_scratch => a.base.makespan <= b.base.makespan and a.base.peak_bytes <= b.base.peak_bytes,
        .makespan_scratch_regs => a.base.makespan <= b.base.makespan and a.base.peak_bytes <= b.base.peak_bytes and a.base.peak_regs <= b.base.peak_regs,
        .makespan_scratch_traffic => a.base.makespan <= b.base.makespan and a.base.peak_bytes <= b.base.peak_bytes and a.spill_traffic_bytes <= b.spill_traffic_bytes,
        .makespan_scratch_regs_traffic => a.base.makespan <= b.base.makespan and a.base.peak_bytes <= b.base.peak_bytes and a.base.peak_regs <= b.base.peak_regs and a.spill_traffic_bytes <= b.spill_traffic_bytes,
    };
}

pub fn tieredDominatesOrWinsTie(obj: TieredParetoObjectives, a: TieredScheduleMetrics, b: TieredScheduleMetrics) bool {
    if (!tieredWeaklyDominates(obj, a, b)) return false;
    if (!tieredPrimaryEqual(obj, a, b)) return true;
    return !tieredBetterMetrics(b, a);
}

fn strictlyDominatesLowerBound(
    obj: TieredParetoObjectives,
    p: TieredScheduleMetrics,
    lb_mk: f64,
    lb_bytes: u128,
    lb_regs: u64,
    lb_traffic: u128,
) bool {
    return switch (obj) {
        .makespan_scratch => p.base.makespan <= lb_mk and p.base.peak_bytes <= lb_bytes and
            (p.base.makespan < lb_mk or p.base.peak_bytes < lb_bytes),
        .makespan_scratch_regs => p.base.makespan <= lb_mk and p.base.peak_bytes <= lb_bytes and p.base.peak_regs <= lb_regs and
            (p.base.makespan < lb_mk or p.base.peak_bytes < lb_bytes or p.base.peak_regs < lb_regs),
        .makespan_scratch_traffic => p.base.makespan <= lb_mk and p.base.peak_bytes <= lb_bytes and p.spill_traffic_bytes <= lb_traffic and
            (p.base.makespan < lb_mk or p.base.peak_bytes < lb_bytes or p.spill_traffic_bytes < lb_traffic),
        .makespan_scratch_regs_traffic => p.base.makespan <= lb_mk and p.base.peak_bytes <= lb_bytes and p.base.peak_regs <= lb_regs and p.spill_traffic_bytes <= lb_traffic and
            (p.base.makespan < lb_mk or p.base.peak_bytes < lb_bytes or p.base.peak_regs < lb_regs or p.spill_traffic_bytes < lb_traffic),
    };
}

pub fn TieredScheduleWitness(comptime L: type) type {
    return struct {
        source: lang.DagExpr(L),
        /// Selected hardware action for each original vertex `0..source.len()`.
        actions: []TensorAction,
        /// Execution kind for each scheduled execution `0..k`.
        kinds: []ExecKind,
        /// Original source vertex index for each scheduled execution `0..k`.
        origins: []u32,
        /// CSR offsets (length `k + 1`) into `deps_flat`.
        deps_offsets: []u32,
        /// Flat dependency execution indices.
        deps_flat: []u32,
        /// Scheduled execution supplying each original root `0..source.roots.len`.
        root_execs: []u32,
        starts: []Time,
        ends: []Time,
        lanes: []u8,
        order: []u32,
        metrics: TieredScheduleMetrics,
        witness_validated: bool,

        pub fn execDeps(self: *const @This(), e: usize) []const u32 {
            return self.deps_flat[self.deps_offsets[e]..self.deps_offsets[e + 1]];
        }

        pub fn deinit(self: *@This(), a: A) void {
            self.source.deinit(a);
            a.free(self.actions);
            a.free(self.kinds);
            a.free(self.origins);
            a.free(self.deps_offsets);
            a.free(self.deps_flat);
            a.free(self.root_execs);
            a.free(self.starts);
            a.free(self.ends);
            a.free(self.lanes);
            a.free(self.order);
            self.* = undefined;
        }
    };
}

pub fn TieredParetoResult(comptime L: type) type {
    return struct {
        points: []TieredScheduleWitness(L),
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

fn duplicationLimit(comptime CF: type, cf: *const CF, n: anytype, config: TieredScheduleConfig) u8 {
    const T = @TypeOf(n.*);
    const declared = if (@hasDecl(CF, "canRemat"))
        cf.canRemat(n)
    else if (@hasField(T, "can_remat"))
        n.can_remat
    else if (@hasDecl(CF, "maxRematDuplications"))
        cf.maxRematDuplications(n) > 0
    else if (@hasField(T, "max_remat_duplications"))
        n.max_remat_duplications > 0
    else
        false;
    const side = if (@hasDecl(CF, "hasSideEffects"))
        cf.hasSideEffects(n)
    else if (@hasField(T, "side_effecting"))
        n.side_effecting
    else
        false;
    if (!declared or side) return 0;
    const cap = if (@hasDecl(CF, "maxRematDuplications"))
        cf.maxRematDuplications(n)
    else if (@hasField(T, "max_remat_duplications"))
        n.max_remat_duplications
    else
        config.max_duplications;
    return @min(config.max_duplications, cap);
}

fn spillEligible(comptime CF: type, cf: *const CF, n: anytype, config: TieredScheduleConfig) bool {
    if (config.spill.max_reloads == 0 or config.spill.max_spilled_tensors == 0) return false;
    const T = @TypeOf(n.*);
    if (@hasDecl(CF, "canSpill")) return cf.canSpill(n);
    if (@hasField(T, "can_spill")) {
        return n.can_spill;
    }
    return config.spill.allow_spill_all;
}

fn readSpillStoreLatency(comptime CF: type, cf: *const CF, n: anytype, out_bytes: u64, cfg: SpillModelConfig) Error!f64 {
    const T = @TypeOf(n.*);
    const val: f64 = if (@hasDecl(CF, "spillStoreLatency"))
        @floatCast(cf.spillStoreLatency(n))
    else if (@hasField(T, "spill_store_latency"))
        (if (@typeInfo(@FieldType(T, "spill_store_latency")) == .optional)
            n.spill_store_latency orelse (cfg.store_fixed_latency + cfg.store_per_byte_latency * @as(f64, @floatFromInt(out_bytes)))
        else
            @as(f64, @floatCast(n.spill_store_latency)))
    else
        cfg.store_fixed_latency + cfg.store_per_byte_latency * @as(f64, @floatFromInt(out_bytes));
    if (!std.math.isFinite(val) or val < 0.0) return error.InvalidCost;
    return val;
}

fn readSpillReloadLatency(comptime CF: type, cf: *const CF, n: anytype, out_bytes: u64, cfg: SpillModelConfig) Error!f64 {
    const T = @TypeOf(n.*);
    const val: f64 = if (@hasDecl(CF, "spillReloadLatency"))
        @floatCast(cf.spillReloadLatency(n))
    else if (@hasField(T, "spill_reload_latency"))
        (if (@typeInfo(@FieldType(T, "spill_reload_latency")) == .optional)
            n.spill_reload_latency orelse (cfg.reload_fixed_latency + cfg.reload_per_byte_latency * @as(f64, @floatFromInt(out_bytes)))
        else
            @as(f64, @floatCast(n.spill_reload_latency)))
    else
        cfg.reload_fixed_latency + cfg.reload_per_byte_latency * @as(f64, @floatFromInt(out_bytes));
    if (!std.math.isFinite(val) or val < 0.0) return error.InvalidCost;
    return val;
}

const SourceNodeModel = struct {
    hw: hw.MultiLaneNodeHwModel,
    store_latency: f64,
    reload_latency: f64,
    dup_limit: u8,
    can_spill: bool,
};

fn readSourceModels(
    comptime L: type,
    comptime CF: type,
    dag: *const lang.DagExpr(L),
    cf: *const CF,
    config: TieredScheduleConfig,
    out: *[max_executions]SourceNodeModel,
) Error!void {
    const m = config.scheduling.num_lanes;
    for (dag.nodes.items, 0..) |*nd, u| {
        const md = try hw.readMultiLaneNodeHwModel(CF, cf, nd, m);
        for (0..m) |x| for (0..m) |y| {
            _ = try config.scheduling.transfers.transferLatency(@intCast(x), @intCast(y), md.out_bytes);
        };
        const st_lat = try readSpillStoreLatency(CF, cf, nd, md.out_bytes, config.spill);
        const rl_lat = try readSpillReloadLatency(CF, cf, nd, md.out_bytes, config.spill);
        if (@as(u128, md.out_bytes) + config.spill.store_scratch_bytes > std.math.maxInt(u64)) return error.InvalidMemoryModel;
        if (@as(u64, md.out_regs) + config.spill.store_scratch_regs > std.math.maxInt(u32)) return error.InvalidRegisterModel;
        if (@as(u128, md.out_bytes) + config.spill.reload_scratch_bytes > std.math.maxInt(u64)) return error.InvalidMemoryModel;
        if (@as(u64, md.out_regs) + config.spill.reload_scratch_regs > std.math.maxInt(u32)) return error.InvalidRegisterModel;
        out[u] = .{
            .hw = md,
            .store_latency = st_lat,
            .reload_latency = rl_lat,
            .dup_limit = duplicationLimit(CF, cf, nd, config),
            .can_spill = spillEligible(CF, cf, nd, config),
        };
    }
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

fn verifyExecAcyclic(k: usize, deps_offsets: []const u32, deps_flat: []const u32) Error!void {
    if (k == 0 or k > max_executions) return error.InvalidGraph;
    if (deps_offsets.len != k + 1 or deps_offsets[0] != 0 or deps_offsets[k] != deps_flat.len) return error.InvalidTieredSchedule;
    var degree: [max_executions]u32 = @splat(0);
    for (0..k) |u| {
        const lo = deps_offsets[u];
        const hi = deps_offsets[u + 1];
        if (lo > hi or hi > deps_flat.len or hi - lo > max_executions) return error.InvalidTieredSchedule;
        const deps = deps_flat[lo..hi];
        for (deps, 0..) |d, i| {
            if (d >= k) return error.InvalidTieredSchedule;
            if (std.mem.indexOfScalar(u32, deps[0..i], d) == null) degree[u] += 1;
        }
    }
    var used: [max_executions]bool = @splat(false);
    for (0..k) |_| {
        var next: ?u32 = null;
        for (0..k) |u| if (!used[u] and degree[u] == 0) {
            next = @intCast(u);
            break;
        };
        const u = next orelse return error.CycleDetected;
        used[u] = true;
        for (0..k) |v| {
            if (used[v]) continue;
            const deps = deps_flat[deps_offsets[v]..deps_offsets[v + 1]];
            for (deps) |d| if (d == u) {
                degree[v] -= 1;
                break;
            };
        }
    }
}

fn sameSource(comptime L: type, x: *const lang.DagExpr(L), y: *const lang.DagExpr(L)) Error!void {
    if (x.nodes.items.len != y.nodes.items.len or !std.mem.eql(Id, x.roots.items, y.roots.items)) return error.InvalidTieredSchedule;
    for (x.nodes.items, y.nodes.items) |xn, yn| {
        if (!lang.eqlValue(L, xn, yn)) return error.InvalidTieredSchedule;
    }
}

fn execDuration(kind: ExecKind, sm: SourceNodeModel, lane: u8) f64 {
    return switch (kind) {
        .compute => sm.hw.onLane(lane),
        .spill_store => sm.store_latency,
        .spill_reload => sm.reload_latency,
    };
}

fn execLaneMask(kind: ExecKind, sm: SourceNodeModel, cfg: TieredScheduleConfig) u8 {
    return switch (kind) {
        .compute => sm.hw.lane_mask,
        .spill_store => cfg.spill.effectiveStoreMask(cfg.scheduling.num_lanes),
        .spill_reload => cfg.spill.effectiveReloadMask(cfg.scheduling.num_lanes),
    };
}

/// Fail-closed zero-trust strict verifier for tiered memory-spill + remat witnesses.
/// Independently validates config budgets, source identity, 3-action eligibility,
/// structural value-tree & spill/reload wiring, exact `u2176` event timestamps,
/// non-overlapping lanes, Tier-1 & Tier-2 liveness/capacities, traffic, sync events,
/// and exact bit-for-bit metrics. Never trusts `witness_validated` or claimed metrics.
pub fn verifyTieredScheduleStrict(
    comptime L: type,
    comptime CF: type,
    a: A,
    original: *const lang.DagExpr(L),
    cf: *const CF,
    w: *const TieredScheduleWitness(L),
    config: TieredScheduleConfig,
) Error!TieredScheduleMetrics {
    _ = a;
    try config.scheduling.transfers.validate();
    const m = config.scheduling.num_lanes;
    if (m == 0 or m > 8) return error.InvalidStreams;
    try config.spill.validate(m);
    if (std.math.isNan(config.scheduling.makespan_budget) or config.scheduling.makespan_budget < 0.0) return error.InvalidCost;

    const n = original.nodes.items.len;
    const k = w.kinds.len;
    if (n > config.max_original_vertices or config.max_original_vertices > max_executions or config.max_expanded_vertices > max_executions or config.max_expanded_vertices < n or k > config.max_expanded_vertices or k > max_executions) return error.GraphTooLarge;
    var topo: [max_executions]u32 = undefined;
    try topology(L, original, &topo);
    try sameSource(L, original, &w.source);

    if (!w.witness_validated or
        w.actions.len != n or
        w.origins.len != k or
        w.deps_offsets.len != k + 1 or
        w.root_execs.len != original.roots.items.len or
        w.starts.len != k or
        w.ends.len != k or
        w.lanes.len != k or
        w.order.len != k)
    {
        return error.InvalidTieredSchedule;
    }
    try verifyExecAcyclic(k, w.deps_offsets, w.deps_flat);

    var models: [max_executions]SourceNodeModel = undefined;
    try readSourceModels(L, CF, original, cf, config, &models);

    var compute_counts: [max_executions]u32 = @splat(0);
    var store_counts: [max_executions]u32 = @splat(0);
    var reload_counts: [max_executions]u32 = @splat(0);

    for (0..k) |e| {
        const u = w.origins[e];
        if (u >= n) return error.InvalidTieredSchedule;
        switch (w.kinds[e]) {
            .compute => compute_counts[u] += 1,
            .spill_store => store_counts[u] += 1,
            .spill_reload => reload_counts[u] += 1,
        }
    }

    var total_recomps: u32 = 0;
    var total_spills: u32 = 0;
    var total_reloads: u32 = 0;
    var spilled_vertices: u32 = 0;

    for (0..n) |u| {
        const cc = compute_counts[u];
        const sc = store_counts[u];
        const rc = reload_counts[u];
        if (cc == 0) return error.InvalidTieredSchedule;
        switch (w.actions[u]) {
            .keep_resident => {
                if (cc != 1 or sc != 0 or rc != 0) return error.InvalidTieredSchedule;
            },
            .rematerialize => {
                if (cc < 2 or cc > 1 + @as(u32, models[u].dup_limit) or sc != 0 or rc != 0) return error.InvalidTieredSchedule;
                total_recomps += cc - 1;
            },
            .spill_to_tier2 => {
                if (!models[u].can_spill or cc != 1 or sc != 1 or rc == 0 or rc > config.spill.max_reloads) return error.InvalidTieredSchedule;
                total_spills += sc;
                total_reloads += rc;
                spilled_vertices += 1;
            },
        }
    }
    if (spilled_vertices > config.spill.max_spilled_tensors) return error.InvalidTieredSchedule;

    // Structural operand & spill/reload wiring check.
    for (0..k) |e| {
        const u = w.origins[e];
        const deps = w.execDeps(e);
        switch (w.kinds[e]) {
            .compute => {
                const orig_kids = original.nodes.items[u].children();
                if (deps.len != orig_kids.len) return error.InvalidTieredSchedule;
                for (deps, orig_kids, 0..) |dep, expected_kid, i| {
                    if (w.kinds[dep] == .spill_store) return error.InvalidTieredSchedule; // missing reload before use!
                    if (w.origins[dep] != expected_kid.index()) return error.InvalidTieredSchedule;
                    for (deps[0..i], orig_kids[0..i]) |prev_dep, prev_expected| {
                        if (prev_expected == expected_kid and prev_dep != dep) return error.InvalidTieredSchedule;
                    }
                }
            },
            .spill_store => {
                if (deps.len != 1) return error.InvalidTieredSchedule;
                const p = deps[0];
                if (w.kinds[p] != .compute or w.origins[p] != u) return error.InvalidTieredSchedule;
            },
            .spill_reload => {
                if (deps.len != 1) return error.InvalidTieredSchedule;
                const st = deps[0];
                if (w.kinds[st] != .spill_store or w.origins[st] != u) return error.InvalidTieredSchedule;
            },
        }
    }

    // Roots must be supplied by Tier-1 values (`compute` or `spill_reload`), never un-reloaded `spill_store`.
    for (w.root_execs, original.roots.items) |re, orig_root| {
        if (re >= k) return error.InvalidTieredSchedule;
        if (w.kinds[re] == .spill_store) return error.InvalidTieredSchedule;
        if (w.origins[re] != orig_root.index()) return error.InvalidTieredSchedule;
    }

    // Order & 3-phase start monotonicity check.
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

    // Per-execution duration, lane mask, dependency deadline, exact cost, and use-count check.
    var uses_t1: [max_executions]u32 = @splat(0);
    var uses_t2: [max_executions]u32 = @splat(0);
    var pinned_t1: [max_executions]bool = @splat(false);
    for (w.root_execs) |r| pinned_t1[r] = true;

    var cost: Time = 0;
    var events: u32 = 0;
    var makespan: Time = 0;
    var spill_traffic: u128 = 0;

    for (0..k) |e| {
        const sm = models[w.origins[e]];
        const kind = w.kinds[e];
        const lane = w.lanes[e];
        const lmask = execLaneMask(kind, sm, config);
        if (lane >= m or (lmask & (@as(u8, 1) << @as(u3, @intCast(lane)))) == 0) return error.StreamMaskViolation;
        const d = try timeUnits(execDuration(kind, sm, lane));
        if (w.ends[e] != try addTime(w.starts[e], d)) return error.InvalidSchedule;
        cost = try addTime(cost, d);
        makespan = @max(makespan, w.ends[e]);
        if (kind == .spill_store or kind == .spill_reload) {
            spill_traffic += sm.hw.out_bytes;
        }
        const deps = w.execDeps(e);
        for (deps, 0..) |v, i| {
            if (std.mem.indexOfScalar(u32, deps[0..i], v) != null) continue;
            if (w.kinds[v] == .spill_store) {
                uses_t2[v] += 1;
            } else {
                uses_t1[v] += 1;
            }
            const delay = try timeUnits(try config.scheduling.transfers.transferLatency(w.lanes[v], lane, models[w.origins[v]].hw.out_bytes));
            const ready_at = try addTime(w.ends[v], delay);
            if (w.starts[e] < ready_at or (w.ends[v] == w.starts[e] and w.starts[v] == w.starts[e] and rank[v] >= rank[e])) {
                return error.DependencyViolation;
            }
            cost = try addTime(cost, delay);
            if (config.scheduling.transfers.active() and w.lanes[v] != lane) events += 1;
        }
    }
    if (spill_traffic > std.math.maxInt(u64)) return error.InvalidMemoryModel;
    if (spill_traffic > config.spill.max_spill_traffic_bytes) return error.InfeasibleBudget;

    // Three-phase timeline replay tracking BOTH Tier-1 (bytes/regs/live_vals) AND Tier-2 (bytes)!
    var event_times: [2 * max_executions]Time = undefined;
    for (0..k) |e| {
        event_times[2 * e] = w.starts[e];
        event_times[2 * e + 1] = w.ends[e];
    }
    std.mem.sort(Time, event_times[0 .. 2 * k], {}, std.sort.asc(Time));

    var status: [max_executions]u8 = @splat(0);
    var live_t1: [max_executions]bool = @splat(false);
    var live_t2: [max_executions]bool = @splat(false);
    var occupied: [8]u32 = @splat(invalid);
    var t1_bytes: u64 = 0;
    var t1_regs: u32 = 0;
    var t1_vals: u32 = 0;
    var t2_bytes: u64 = 0;
    var pb: u64 = 0;
    var pr: u32 = 0;
    var pv: u32 = 0;
    var pt2: u64 = 0;

    const Finish = struct {
        fn run(
            e: u32,
            wit: *const TieredScheduleWitness(L),
            ms: []const SourceNodeModel,
            cfg: TieredScheduleConfig,
            st: *[max_executions]u8,
            lt1: *[max_executions]bool,
            lt2: *[max_executions]bool,
            ut1: *[max_executions]u32,
            ut2: *[max_executions]u32,
            pin: *const [max_executions]bool,
            b1: *u64,
            r1: *u32,
            v1: *u32,
            b2: *u64,
        ) void {
            st[e] = 2;
            const kind = wit.kinds[e];
            const md = ms[wit.origins[e]].hw;
            switch (kind) {
                .compute => {
                    b1.* -= md.scr_bytes;
                    r1.* -= md.scr_regs;
                },
                .spill_store => {
                    b1.* -= cfg.spill.store_scratch_bytes;
                    r1.* -= cfg.spill.store_scratch_regs;
                },
                .spill_reload => {
                    b1.* -= cfg.spill.reload_scratch_bytes;
                    r1.* -= cfg.spill.reload_scratch_regs;
                },
            }
            const deps = wit.execDeps(e);
            for (deps, 0..) |p, i| {
                if (std.mem.indexOfScalar(u32, deps[0..i], p) != null) continue;
                const pmd = ms[wit.origins[p]].hw;
                if (wit.kinds[p] == .spill_store) {
                    ut2[p] -= 1;
                    if (ut2[p] == 0) {
                        lt2[p] = false;
                        b2.* -= pmd.out_bytes;
                    }
                } else {
                    ut1[p] -= 1;
                    if (ut1[p] == 0 and !pin[p]) {
                        lt1[p] = false;
                        b1.* -= pmd.out_bytes;
                        r1.* -= pmd.out_regs;
                        v1.* -= 1;
                    }
                }
            }
            switch (kind) {
                .compute, .spill_reload => {
                    if (ut1[e] == 0 and !pin[e]) {
                        lt1[e] = false;
                        b1.* -= md.out_bytes;
                        r1.* -= md.out_regs;
                        v1.* -= 1;
                    }
                },
                .spill_store => {
                    if (ut2[e] == 0) {
                        lt2[e] = false;
                        b2.* -= md.out_bytes;
                    }
                },
            }
        }
    };

    for (event_times[0 .. 2 * k], 0..) |time, idx| {
        if (idx > 0 and time == event_times[idx - 1]) continue;
        // Phase 1: finish positive-duration executions completing at `time`.
        for (0..k) |e| if (status[e] == 1 and w.ends[e] == time) {
            occupied[w.lanes[e]] = invalid;
            Finish.run(@intCast(e), w, models[0..n], config, &status, &live_t1, &live_t2, &uses_t1, &uses_t2, &pinned_t1, &t1_bytes, &t1_regs, &t1_vals, &t2_bytes);
        };
        // Phase 2 & 3: start executions in witness `order`.
        for (w.order) |e| if (w.starts[e] == time) {
            if (status[e] != 0 or occupied[w.lanes[e]] != invalid) return error.StreamOverlapViolation;
            const kind = w.kinds[e];
            const deps = w.execDeps(e);
            for (deps) |p| {
                if (status[p] != 2) return error.DependencyViolation;
                if (w.kinds[p] == .spill_store) {
                    if (!live_t2[p]) return error.DependencyViolation;
                } else {
                    if (!live_t1[p]) return error.DependencyViolation;
                }
            }
            const md = models[w.origins[e]].hw;
            var nb1: u128 = t1_bytes;
            var nr1: u64 = t1_regs;
            var nv1: u64 = t1_vals;
            var nb2: u128 = t2_bytes;
            switch (kind) {
                .compute => {
                    nb1 += @as(u128, md.out_bytes) + md.scr_bytes;
                    nr1 += @as(u64, md.out_regs) + md.scr_regs;
                    nv1 += 1;
                },
                .spill_store => {
                    nb1 += config.spill.store_scratch_bytes;
                    nr1 += config.spill.store_scratch_regs;
                    nb2 += md.out_bytes;
                },
                .spill_reload => {
                    nb1 += @as(u128, md.out_bytes) + config.spill.reload_scratch_bytes;
                    nr1 += @as(u64, md.out_regs) + config.spill.reload_scratch_regs;
                    nv1 += 1;
                },
            }
            if (nb1 > config.scheduling.memory_budget or
                nr1 > config.scheduling.register_budget or
                nv1 > config.scheduling.max_live_values or
                nb2 > config.spill.tier2_memory_budget)
            {
                return error.InfeasibleBudget;
            }
            t1_bytes = @intCast(nb1);
            t1_regs = @intCast(nr1);
            t1_vals = @intCast(nv1);
            t2_bytes = @intCast(nb2);
            pb = @max(pb, t1_bytes);
            pr = @max(pr, t1_regs);
            pv = @max(pv, t1_vals);
            pt2 = @max(pt2, t2_bytes);
            status[e] = 1;
            if (kind == .spill_store) {
                live_t2[e] = true;
            } else {
                live_t1[e] = true;
            }
            occupied[w.lanes[e]] = e;
            if (w.ends[e] == time) {
                occupied[w.lanes[e]] = invalid;
                Finish.run(e, w, models[0..n], config, &status, &live_t1, &live_t2, &uses_t1, &uses_t2, &pinned_t1, &t1_bytes, &t1_regs, &t1_vals, &t2_bytes);
            }
        };
    }

    for (status[0..k]) |st| if (st != 2) return error.InvalidSchedule;
    for (w.root_execs) |r| if (!live_t1[r]) return error.InvalidSchedule;

    const metrics = TieredScheduleMetrics{
        .base = .{
            .makespan = try timeFloat(makespan),
            .cost = try timeFloat(cost),
            .peak_bytes = pb,
            .peak_regs = pr,
            .peak_live_values = pv,
            .sync_events = events,
        },
        .peak_tier2_bytes = pt2,
        .spill_traffic_bytes = @intCast(spill_traffic),
        .recomputations = total_recomps,
        .spills = total_spills,
        .reloads = total_reloads,
    };
    if (config.scheduling.transfers.max_sync_events) |cap| if (events > cap) return error.InfeasibleBudget;
    if (metrics.base.makespan > config.scheduling.makespan_budget) return error.InfeasibleBudget;
    if (!std.meta.eql(metrics, w.metrics) or
        @as(u64, @bitCast(metrics.base.cost)) != @as(u64, @bitCast(w.metrics.base.cost)) or
        @as(u64, @bitCast(metrics.base.makespan)) != @as(u64, @bitCast(w.metrics.base.makespan)))
    {
        return error.InvalidSchedule;
    }
    return metrics;
}

const Plan = struct {
    len: usize = 0,
    spilled_count: u8 = 0,
    actions: [max_executions]TensorAction = @splat(.keep_resident),
    kinds: [max_executions]ExecKind = @splat(.compute),
    origins: [max_executions]u32 = @splat(invalid),
    dep_counts: [max_executions]u8 = @splat(0),
    deps: [max_executions][max_executions]u32 = @splat(@splat(invalid)),
    roots: [max_executions]u32 = @splat(invalid),
};

const FlatPlan = struct {
    k: usize,
    actions: []const TensorAction,
    kinds: []const ExecKind,
    origins: []const u32,
    deps_offsets: [max_executions + 1]u32,
    deps_flat: [max_executions * max_executions]u32,
    deps_len: usize,
    root_execs: []const u32,
    pinned_t1: [max_executions]bool,
    plan_traffic: u128,
    recomps: u32,
    spills: u32,
    reloads: u32,

    fn execDeps(self: *const @This(), e: usize) []const u32 {
        return self.deps_flat[self.deps_offsets[e]..self.deps_offsets[e + 1]];
    }
};

const State = struct {
    status: [max_executions]u8 = @splat(0),
    live_t1: [max_executions]bool = @splat(false),
    live_t2: [max_executions]bool = @splat(false),
    starts: [max_executions]Time = @splat(0),
    ends: [max_executions]Time = @splat(0),
    lanes: [max_executions]u8 = @splat(0),
    uses_t1: [max_executions]u32 = @splat(0),
    uses_t2: [max_executions]u32 = @splat(0),
    order: [max_executions]u32 = @splat(invalid),
    started: usize = 0,
    done: usize = 0,
    now: Time = 0,
    positive_phase: bool = false,
    t1_bytes: u64 = 0,
    t1_regs: u32 = 0,
    t1_vals: u32 = 0,
    t2_bytes: u64 = 0,
    pb: u64 = 0,
    pr: u32 = 0,
    pv: u32 = 0,
    pt2: u64 = 0,
    events: u32 = 0,
};

/// Exact bounded Pareto B&B over `{keep_resident, rematerialize, spill_to_tier2}`
/// x 1..8 non-preemptive hardware lanes with Tier-1 and Tier-2 capacity enforcement.
pub fn extractTieredParetoOptimal(
    comptime L: type,
    comptime CF: type,
    a: A,
    dag: *const lang.DagExpr(L),
    cf: *const CF,
    config: TieredScheduleConfig,
) Error!TieredParetoResult(L) {
    const n = dag.nodes.items.len;
    if (n > config.max_original_vertices or
        config.max_original_vertices > max_executions or
        config.max_expanded_vertices > max_executions or
        config.max_expanded_vertices < n)
    {
        return error.GraphTooLarge;
    }
    if (config.scheduling.num_lanes == 0 or config.scheduling.num_lanes > 8) return error.InvalidStreams;
    if (std.math.isNan(config.scheduling.makespan_budget) or config.scheduling.makespan_budget < 0.0) return error.InvalidCost;
    try config.scheduling.transfers.validate();
    try config.spill.validate(config.scheduling.num_lanes);

    var topo: [max_executions]u32 = undefined;
    try topology(L, dag, &topo);
    var models: [max_executions]SourceNodeModel = undefined;
    try readSourceModels(L, CF, dag, cf, config, &models);

    const Runner = struct {
        a: A,
        dag: *const lang.DagExpr(L),
        cf: *const CF,
        cfg: TieredScheduleConfig,
        models: []const SourceNodeModel,
        topo: []const u32,
        points: std.ArrayList(TieredScheduleWitness(L)) = .empty,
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

        fn sort(self: *@This()) void {
            std.mem.sort(TieredScheduleWitness(L), self.points.items, {}, struct {
                fn lt(_: void, x: TieredScheduleWitness(L), y: TieredScheduleWitness(L)) bool {
                    return tieredBetterMetrics(x.metrics, y.metrics);
                }
            }.lt);
        }

        fn addPoint(self: *@This(), fp: *const FlatPlan, s: State) Error!void {
            var cost: Time = 0;
            for (0..fp.k) |e| {
                const sm = self.models[fp.origins[e]];
                cost = try addTime(cost, try timeUnits(execDuration(fp.kinds[e], sm, s.lanes[e])));
                const deps = fp.execDeps(e);
                for (deps, 0..) |v, i| if (std.mem.indexOfScalar(u32, deps[0..i], v) == null) {
                    const delay = try self.cfg.scheduling.transfers.transferLatency(s.lanes[v], s.lanes[e], self.models[fp.origins[v]].hw.out_bytes);
                    cost = try addTime(cost, try timeUnits(delay));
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
            if (mk > self.cfg.scheduling.makespan_budget) return;
            const metrics = TieredScheduleMetrics{
                .base = .{
                    .makespan = mk,
                    .cost = total,
                    .peak_bytes = s.pb,
                    .peak_regs = s.pr,
                    .peak_live_values = s.pv,
                    .sync_events = s.events,
                },
                .peak_tier2_bytes = s.pt2,
                .spill_traffic_bytes = @intCast(fp.plan_traffic),
                .recomputations = fp.recomps,
                .spills = fp.spills,
                .reloads = fp.reloads,
            };
            for (self.points.items) |p| if (tieredDominatesOrWinsTie(self.cfg.objectives, p.metrics, metrics)) return;

            const k = fp.k;
            const borrowed = TieredScheduleWitness(L){
                .source = self.dag.*,
                .actions = @constCast(fp.actions),
                .kinds = @constCast(fp.kinds),
                .origins = @constCast(fp.origins),
                .deps_offsets = @constCast(fp.deps_offsets[0 .. k + 1]),
                .deps_flat = @constCast(fp.deps_flat[0..fp.deps_len]),
                .root_execs = @constCast(fp.root_execs),
                .starts = @constCast(s.starts[0..k]),
                .ends = @constCast(s.ends[0..k]),
                .lanes = @constCast(s.lanes[0..k]),
                .order = @constCast(s.order[0..k]),
                .metrics = metrics,
                .witness_validated = true,
            };
            _ = try verifyTieredScheduleStrict(L, CF, self.a, self.dag, self.cf, &borrowed, self.cfg);

            var source = try cloneDag(L, self.a, self.dag);
            errdefer source.deinit(self.a);
            const actions = try self.a.dupe(TensorAction, fp.actions);
            errdefer self.a.free(actions);
            const kinds = try self.a.dupe(ExecKind, fp.kinds);
            errdefer self.a.free(kinds);
            const origins = try self.a.dupe(u32, fp.origins);
            errdefer self.a.free(origins);
            const deps_offsets = try self.a.dupe(u32, fp.deps_offsets[0 .. k + 1]);
            errdefer self.a.free(deps_offsets);
            const deps_flat = try self.a.dupe(u32, fp.deps_flat[0..fp.deps_len]);
            errdefer self.a.free(deps_flat);
            const root_execs = try self.a.dupe(u32, fp.root_execs);
            errdefer self.a.free(root_execs);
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
                if (tieredDominatesOrWinsTie(self.cfg.objectives, metrics, p.metrics)) {
                    p.deinit(self.a);
                } else {
                    self.points.items[keep] = p.*;
                    keep += 1;
                }
            }
            self.points.items.len = keep;
            self.points.appendAssumeCapacity(.{
                .source = source,
                .actions = actions,
                .kinds = kinds,
                .origins = origins,
                .deps_offsets = deps_offsets,
                .deps_flat = deps_flat,
                .root_execs = root_execs,
                .starts = starts,
                .ends = ends,
                .lanes = lanes,
                .order = order,
                .metrics = metrics,
                .witness_validated = true,
            });
            if (self.cfg.scheduling.max_frontier_points != 0 and self.points.items.len > self.cfg.scheduling.max_frontier_points) {
                self.frontier_truncated = true;
                self.sort();
                for (self.points.items[self.cfg.scheduling.max_frontier_points..]) |*p| p.deinit(self.a);
                self.points.items.len = self.cfg.scheduling.max_frontier_points;
            }
        }

        fn ready(_: *const @This(), fp: *const FlatPlan, s: State, e: usize) bool {
            if (s.status[e] != 0) return false;
            for (fp.execDeps(e)) |p| if (s.status[p] != 2) return false;
            return true;
        }

        fn arrival(self: *const @This(), fp: *const FlatPlan, s: State, e: usize, l: u8) Error!Time {
            var time: Time = 0;
            for (fp.execDeps(e)) |v| {
                const delay = try self.cfg.scheduling.transfers.transferLatency(s.lanes[v], l, self.models[fp.origins[v]].hw.out_bytes);
                time = @max(time, try addTime(s.ends[v], try timeUnits(delay)));
            }
            return time;
        }

        fn finish(self: *const @This(), fp: *const FlatPlan, s: *State, e: usize) void {
            s.status[e] = 2;
            s.done += 1;
            const kind = fp.kinds[e];
            const md = self.models[fp.origins[e]].hw;
            switch (kind) {
                .compute => {
                    s.t1_bytes -= md.scr_bytes;
                    s.t1_regs -= md.scr_regs;
                },
                .spill_store => {
                    s.t1_bytes -= self.cfg.spill.store_scratch_bytes;
                    s.t1_regs -= self.cfg.spill.store_scratch_regs;
                },
                .spill_reload => {
                    s.t1_bytes -= self.cfg.spill.reload_scratch_bytes;
                    s.t1_regs -= self.cfg.spill.reload_scratch_regs;
                },
            }
            const deps = fp.execDeps(e);
            for (deps, 0..) |p, i| {
                if (std.mem.indexOfScalar(u32, deps[0..i], p) != null) continue;
                const pmd = self.models[fp.origins[p]].hw;
                if (fp.kinds[p] == .spill_store) {
                    s.uses_t2[p] -= 1;
                    if (s.uses_t2[p] == 0) {
                        s.live_t2[p] = false;
                        s.t2_bytes -= pmd.out_bytes;
                    }
                } else {
                    s.uses_t1[p] -= 1;
                    if (s.uses_t1[p] == 0 and !fp.pinned_t1[p]) {
                        s.live_t1[p] = false;
                        s.t1_bytes -= pmd.out_bytes;
                        s.t1_regs -= pmd.out_regs;
                        s.t1_vals -= 1;
                    }
                }
            }
            switch (kind) {
                .compute, .spill_reload => {
                    if (s.uses_t1[e] == 0 and !fp.pinned_t1[e]) {
                        s.live_t1[e] = false;
                        s.t1_bytes -= md.out_bytes;
                        s.t1_regs -= md.out_regs;
                        s.t1_vals -= 1;
                    }
                },
                .spill_store => {
                    if (s.uses_t2[e] == 0) {
                        s.live_t2[e] = false;
                        s.t2_bytes -= md.out_bytes;
                    }
                },
            }
        }

        fn dfs(self: *@This(), fp: *const FlatPlan, s: State) Error!void {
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

            const k = fp.k;
            if (s.done == k) return self.addPoint(fp, s);

            // Admissible lower bounds on makespan, Tier-1 bytes/regs, Tier-2 bytes, and traffic.
            var lb = s.now;
            var lower_b: u128 = s.pb;
            var lower_r: u64 = s.pr;
            var lower_t2: u128 = s.pt2;
            for (0..k) |e| if (s.status[e] == 0) {
                const sm = self.models[fp.origins[e]];
                const kind = fp.kinds[e];
                const lmask = execLaneMask(kind, sm, self.cfg);
                var dur_min: Time = std.math.maxInt(Time);
                for (0..self.cfg.scheduling.num_lanes) |l| if (lmask & (@as(u8, 1) << @as(u3, @intCast(l))) != 0) {
                    dur_min = @min(dur_min, try timeUnits(execDuration(kind, sm, @intCast(l))));
                };
                lb = @max(lb, try addTime(s.now, dur_min));
                switch (kind) {
                    .compute => {
                        var req_b: u128 = @as(u128, sm.hw.out_bytes) + sm.hw.scr_bytes;
                        var req_r: u64 = @as(u64, sm.hw.out_regs) + sm.hw.scr_regs;
                        const deps = fp.execDeps(e);
                        for (deps, 0..) |p, i| if (std.mem.indexOfScalar(u32, deps[0..i], p) == null) {
                            req_b += self.models[fp.origins[p]].hw.out_bytes;
                            req_r += self.models[fp.origins[p]].hw.out_regs;
                        };
                        lower_b = @max(lower_b, req_b);
                        lower_r = @max(lower_r, req_r);
                    },
                    .spill_store => {
                        const req_b: u128 = @as(u128, sm.hw.out_bytes) + self.cfg.spill.store_scratch_bytes;
                        const req_r: u64 = @as(u64, sm.hw.out_regs) + self.cfg.spill.store_scratch_regs;
                        lower_b = @max(lower_b, req_b);
                        lower_r = @max(lower_r, req_r);
                        lower_t2 = @max(lower_t2, sm.hw.out_bytes);
                    },
                    .spill_reload => {
                        const req_b: u128 = @as(u128, sm.hw.out_bytes) + self.cfg.spill.reload_scratch_bytes;
                        const req_r: u64 = @as(u64, sm.hw.out_regs) + self.cfg.spill.reload_scratch_regs;
                        lower_b = @max(lower_b, req_b);
                        lower_r = @max(lower_r, req_r);
                    },
                }
            };
            for (0..k) |e| if (s.status[e] == 1) {
                lb = @max(lb, s.ends[e]);
            };
            const lb_float = timeFloat(lb) catch {
                self.precision = true;
                return;
            };
            if (lower_b > self.cfg.scheduling.memory_budget or
                lower_r > self.cfg.scheduling.register_budget or
                lower_t2 > self.cfg.spill.tier2_memory_budget or
                fp.plan_traffic > self.cfg.spill.max_spill_traffic_bytes or
                lb_float > self.cfg.scheduling.makespan_budget)
            {
                self.pruned_budget += 1;
                return;
            }
            if (self.cfg.scheduling.enable_dominance_pruning) {
                for (self.points.items) |p| {
                    if (strictlyDominatesLowerBound(self.cfg.objectives, p.metrics, lb_float, lower_b, lower_r, fp.plan_traffic)) {
                        self.pruned_dominated += 1;
                        return;
                    }
                }
            }

            // Branch 1: launch any ready execution on any free allowed lane at `s.now`.
            for (0..k) |e| {
                if (!self.ready(fp, s, e)) continue;
                const sm = self.models[fp.origins[e]];
                const kind = fp.kinds[e];
                const lmask = execLaneMask(kind, sm, self.cfg);
                for (0..self.cfg.scheduling.num_lanes) |l_| {
                    const l: u8 = @intCast(l_);
                    if ((lmask & (@as(u8, 1) << @as(u3, @intCast(l)))) == 0) continue;
                    var occupied = false;
                    for (0..k) |v| if (s.status[v] == 1 and s.lanes[v] == l) {
                        occupied = true;
                        break;
                    };
                    if (occupied or try self.arrival(fp, s, e, l) > s.now) continue;
                    const duration = try timeUnits(execDuration(kind, sm, l));
                    if (duration == 0 and s.positive_phase) continue;

                    var nb1: u128 = s.t1_bytes;
                    var nr1: u64 = s.t1_regs;
                    var nv1: u64 = s.t1_vals;
                    var nb2: u128 = s.t2_bytes;
                    switch (kind) {
                        .compute => {
                            nb1 += @as(u128, sm.hw.out_bytes) + sm.hw.scr_bytes;
                            nr1 += @as(u64, sm.hw.out_regs) + sm.hw.scr_regs;
                            nv1 += 1;
                        },
                        .spill_store => {
                            nb1 += self.cfg.spill.store_scratch_bytes;
                            nr1 += self.cfg.spill.store_scratch_regs;
                            nb2 += sm.hw.out_bytes;
                        },
                        .spill_reload => {
                            nb1 += @as(u128, sm.hw.out_bytes) + self.cfg.spill.reload_scratch_bytes;
                            nr1 += @as(u64, sm.hw.out_regs) + self.cfg.spill.reload_scratch_regs;
                            nv1 += 1;
                        },
                    }
                    if (nb1 > self.cfg.scheduling.memory_budget or
                        nr1 > self.cfg.scheduling.register_budget or
                        nv1 > self.cfg.scheduling.max_live_values or
                        nb2 > self.cfg.spill.tier2_memory_budget)
                    {
                        self.pruned_budget += 1;
                        continue;
                    }
                    var q = s;
                    const deps = fp.execDeps(e);
                    if (self.cfg.scheduling.transfers.active()) {
                        for (deps, 0..) |v, i| if (std.mem.indexOfScalar(u32, deps[0..i], v) == null and s.lanes[v] != l) {
                            q.events += 1;
                        };
                    }
                    if (self.cfg.scheduling.transfers.max_sync_events) |cap| if (q.events > cap) {
                        self.pruned_budget += 1;
                        continue;
                    };
                    q.status[e] = 1;
                    if (kind == .spill_store) q.live_t2[e] = true else q.live_t1[e] = true;
                    q.starts[e] = s.now;
                    q.ends[e] = try addTime(s.now, duration);
                    q.lanes[e] = l;
                    q.order[q.started] = @intCast(e);
                    q.started += 1;
                    q.t1_bytes = @intCast(nb1);
                    q.t1_regs = @intCast(nr1);
                    q.t1_vals = @intCast(nv1);
                    q.t2_bytes = @intCast(nb2);
                    q.pb = @max(q.pb, q.t1_bytes);
                    q.pr = @max(q.pr, q.t1_regs);
                    q.pv = @max(q.pv, q.t1_vals);
                    q.pt2 = @max(q.pt2, q.t2_bytes);
                    if (duration == 0) self.finish(fp, &q, e) else q.positive_phase = true;
                    try self.dfs(fp, q);
                    if (self.globalStop() or self.plan_hit_limit) return;
                }
            }

            // Branch 2: advance time to next completion or transfer arrival event.
            var next: ?Time = null;
            for (0..k) |e| {
                if (s.status[e] == 1) next = if (next) |old| @min(old, s.ends[e]) else s.ends[e];
                if (self.ready(fp, s, e)) {
                    const lmask = execLaneMask(fp.kinds[e], self.models[fp.origins[e]], self.cfg);
                    for (0..self.cfg.scheduling.num_lanes) |l| {
                        if ((lmask & (@as(u8, 1) << @as(u3, @intCast(l)))) == 0) continue;
                        const arrival_time = try self.arrival(fp, s, e, @intCast(l));
                        if (arrival_time > s.now) next = if (next) |old| @min(old, arrival_time) else arrival_time;
                    }
                }
            }
            if (next) |time| {
                if (time <= s.now) return error.InvalidSchedule;
                var q = s;
                q.now = time;
                q.positive_phase = false;
                for (0..k) |e| if (q.status[e] == 1 and q.ends[e] == time) self.finish(fp, &q, e);
                try self.dfs(fp, q);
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

            const k = plan.len;
            const n_src = self.dag.nodes.items.len;
            var fp = FlatPlan{
                .k = k,
                .actions = plan.actions[0..n_src],
                .kinds = plan.kinds[0..k],
                .origins = plan.origins[0..k],
                .deps_offsets = undefined,
                .deps_flat = undefined,
                .deps_len = 0,
                .root_execs = plan.roots[0..self.dag.roots.items.len],
                .pinned_t1 = @splat(false),
                .plan_traffic = 0,
                .recomps = 0,
                .spills = 0,
                .reloads = 0,
            };
            var cursor: usize = 0;
            for (0..k) |e| {
                fp.deps_offsets[e] = @intCast(cursor);
                const dc = plan.dep_counts[e];
                for (0..dc) |di| {
                    fp.deps_flat[cursor] = plan.deps[e][di];
                    cursor += 1;
                }
                const kind = plan.kinds[e];
                if (kind == .spill_store) {
                    fp.spills += 1;
                    fp.plan_traffic += self.models[plan.origins[e]].hw.out_bytes;
                } else if (kind == .spill_reload) {
                    fp.reloads += 1;
                    fp.plan_traffic += self.models[plan.origins[e]].hw.out_bytes;
                }
            }
            fp.deps_offsets[k] = @intCast(cursor);
            fp.deps_len = cursor;
            fp.recomps = @intCast(k - fp.spills - fp.reloads - n_src);

            if (fp.plan_traffic > std.math.maxInt(u64)) return error.InvalidMemoryModel;
            if (fp.plan_traffic > self.cfg.spill.max_spill_traffic_bytes) {
                self.pruned_budget += 1;
                return;
            }

            for (fp.root_execs) |r| fp.pinned_t1[r] = true;
            var s = State{};
            for (0..k) |e| {
                const deps = fp.execDeps(e);
                for (deps, 0..) |p, i| if (std.mem.indexOfScalar(u32, deps[0..i], p) == null) {
                    if (fp.kinds[p] == .spill_store) {
                        s.uses_t2[p] += 1;
                    } else {
                        s.uses_t1[p] += 1;
                    }
                };
            }
            try self.dfs(&fp, s);
        }

        const Ref = struct { exec: u32 };

        fn wireRef(self: *const @This(), next: *Plan, u: u32, ref: Ref, exec: u32) void {
            if (ref.exec == invalid) {
                for (self.dag.roots.items, 0..) |r, ri| if (r.index() == u) {
                    next.roots[ri] = exec;
                };
            } else {
                const orig_consumer = self.dag.nodes.items[next.origins[ref.exec]];
                for (orig_consumer.children(), 0..) |c, chi| if (c.index() == u) {
                    next.deps[ref.exec][chi] = exec;
                };
            }
        }

        /// Enumerates canonical restricted-growth rematerialization partitions
        /// (`groups >= 2`, since `groups == 1` is covered by `keep_resident`).
        fn rematPartition(
            self: *@This(),
            plan: Plan,
            pos: usize,
            u: u32,
            refs: []const Ref,
            labels: *[max_executions + 1]u8,
            at: usize,
            groups: u8,
            max_groups: u8,
        ) Error!void {
            if (self.globalStop()) return;
            if (at < refs.len) {
                const upper = @min(groups, max_groups - 1);
                for (0..@as(usize, upper) + 1) |label| {
                    if (self.globalStop()) return;
                    labels[at] = @intCast(label);
                    try self.rematPartition(plan, pos, u, refs, labels, at + 1, @max(groups, @as(u8, @intCast(label + 1))), max_groups);
                }
                return;
            }
            if (groups < 2) return;
            if (plan.len + groups > self.cfg.max_expanded_vertices) {
                self.frontier_truncated = true;
                return;
            }
            var next = plan;
            next.actions[u] = .rematerialize;
            const first = next.len;
            const arity: u8 = @intCast(self.dag.nodes.items[u].children().len);
            for (0..groups) |i| {
                next.kinds[first + i] = .compute;
                next.origins[first + i] = u;
                next.dep_counts[first + i] = arity;
                next.len += 1;
            }
            for (refs, 0..) |ref, i| {
                self.wireRef(&next, u, ref, @intCast(first + labels[i]));
            }
            try self.expand(next, pos);
        }

        /// Enumerates canonical `spill_to_tier2` consumer assignments:
        /// `label == 0` -> immediate Tier-1 use of `compute`;
        /// `label == 1..reload_groups` -> use of canonical `spill_reload` copy `label - 1`.
        /// Requires at least one reloaded consumer (`reload_groups >= 1`).
        fn spillAssign(
            self: *@This(),
            plan: Plan,
            pos: usize,
            u: u32,
            refs: []const Ref,
            labels: *[max_executions + 1]u8,
            at: usize,
            reload_groups: u8,
            max_reloads: u8,
        ) Error!void {
            if (self.globalStop()) return;
            if (at < refs.len) {
                // Label 0: stay resident in Tier-1 for this consumer.
                labels[at] = 0;
                try self.spillAssign(plan, pos, u, refs, labels, at + 1, reload_groups, max_reloads);
                if (self.globalStop()) return;
                // Labels 1..min(reload_groups+1, max_reloads): canonical reload group.
                const upper = @min(reload_groups + 1, max_reloads);
                for (1..@as(usize, upper) + 1) |label| {
                    if (self.globalStop()) return;
                    labels[at] = @intCast(label);
                    try self.spillAssign(plan, pos, u, refs, labels, at + 1, @max(reload_groups, @as(u8, @intCast(label))), max_reloads);
                }
                return;
            }
            if (reload_groups == 0) return;
            const added: usize = 2 + @as(usize, reload_groups);
            if (plan.len + added > self.cfg.max_expanded_vertices) {
                self.frontier_truncated = true;
                return;
            }
            var next = plan;
            next.actions[u] = .spill_to_tier2;
            next.spilled_count += 1;
            const arity: u8 = @intCast(self.dag.nodes.items[u].children().len);

            const c_exec: u32 = @intCast(next.len);
            next.kinds[c_exec] = .compute;
            next.origins[c_exec] = u;
            next.dep_counts[c_exec] = arity;
            next.len += 1;

            const st_exec: u32 = @intCast(next.len);
            next.kinds[st_exec] = .spill_store;
            next.origins[st_exec] = u;
            next.dep_counts[st_exec] = 1;
            next.deps[st_exec][0] = c_exec;
            next.len += 1;

            const rl_base: u32 = @intCast(next.len);
            for (0..reload_groups) |g| {
                const rl_exec: u32 = rl_base + @as(u32, @intCast(g));
                next.kinds[rl_exec] = .spill_reload;
                next.origins[rl_exec] = u;
                next.dep_counts[rl_exec] = 1;
                next.deps[rl_exec][0] = st_exec;
                next.len += 1;
            }

            for (refs, 0..) |ref, i| {
                const exec: u32 = if (labels[i] == 0) c_exec else rl_base + @as(u32, labels[i] - 1);
                self.wireRef(&next, u, ref, exec);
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
                refs[length] = .{ .exec = invalid };
                length += 1;
                break;
            };
            for (0..plan.len) |e| {
                if (plan.kinds[e] != .compute) continue;
                const orig = plan.origins[e];
                for (self.dag.nodes.items[orig].children()) |c| if (c.index() == u) {
                    refs[length] = .{ .exec = @intCast(e) };
                    length += 1;
                    break;
                };
            }

            // Action 1: `keep_resident` (always permitted).
            if (plan.len + 1 > self.cfg.max_expanded_vertices) {
                self.frontier_truncated = true;
            } else {
                var next = plan;
                next.actions[u] = .keep_resident;
                const exec: u32 = @intCast(next.len);
                next.kinds[exec] = .compute;
                next.origins[exec] = u;
                next.dep_counts[exec] = @intCast(self.dag.nodes.items[u].children().len);
                next.len += 1;
                for (refs[0..length]) |ref| self.wireRef(&next, u, ref, exec);
                try self.expand(next, pos - 1);
                if (self.globalStop()) return;
            }

            // Action 2: `rematerialize` (pure recomputation, >= 2 copies).
            const dup_lim = self.models[u].dup_limit;
            if (dup_lim >= 1 and length >= 2) {
                var labels: [max_executions + 1]u8 = @splat(0);
                const max_groups: u8 = @intCast(@min(@as(usize, dup_lim) + 1, length));
                try self.rematPartition(plan, pos - 1, u, refs[0..length], &labels, 1, 1, max_groups);
                if (self.globalStop()) return;
            }

            // Action 3: `spill_to_tier2` (store Tier-1 -> Tier-2, reload Tier-2 -> Tier-1).
            if (self.models[u].can_spill and
                length >= 1 and
                plan.spilled_count < self.cfg.spill.max_spilled_tensors and
                self.cfg.spill.max_reloads >= 1)
            {
                var labels: [max_executions + 1]u8 = @splat(0);
                const max_reloads: u8 = @intCast(@min(@as(usize, self.cfg.spill.max_reloads), length));
                try self.spillAssign(plan, pos - 1, u, refs[0..length], &labels, 0, 0, max_reloads);
            }
        }
    };

    var runner = Runner{
        .a = a,
        .dag = dag,
        .cf = cf,
        .cfg = config,
        .models = models[0..n],
        .topo = topo[0..n],
    };
    errdefer {
        for (runner.points.items) |*p| p.deinit(a);
        runner.points.deinit(a);
    }

    try runner.expand(.{}, n);
    runner.sort();

    const exact = !runner.hit_limit and
        !runner.frontier_truncated and
        !runner.precision and
        config.scheduling.max_states == 0 and
        config.max_total_states == 0;
    return .{
        .points = try runner.points.toOwnedSlice(a),
        .is_exact = exact,
        .search_complete = exact,
        .hit_limit = runner.hit_limit,
        .frontier_truncated = runner.frontier_truncated,
        .precision_fallback = runner.precision,
        .expansions_evaluated = runner.expansions,
        .search_states = runner.states,
        .pruned_budget = runner.pruned_budget,
        .pruned_dominated = runner.pruned_dominated,
    };
}
