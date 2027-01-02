//! G40 exact software-pipelined producer-consumer schedule synthesis (`stages S = 1..8`,
//! producer/consumer lanes `M = 1..8`) with exact `u2560` RNE superaccumulator, double/triple-
//! buffered circular stage memory `(iter % S)`, explicit cross-iteration dependence distances
//! `d >= 0`, mbarrier token/phase conservation, and fail-closed strict verification.
//!
//! Directly serves asynchronous warp-specialized producer/consumer kernels (e.g., Blackwell
//! SM110 TMA + UMMA/WGMMA FA4/GEMM double/triple-buffered loops, Forge, and Elen).
//! All costs, memory footprints, and mbarrier schedules are deterministic CPU compiler models.
//!
//! Exactness theorem (Continuous-Time Difference-Constraint Modulo Scheduling):
//! For fixed stage count `S in 1..8`, exact initiation interval `II > 0` (`u2560`), lane
//! assignment `lane[u]`, stage assignment `stage[u] in 0..S-1`, and per-lane modulo offset order,
//! every intra-iteration (`d == 0`) and cross-iteration (`d >= 1`) dependence, circular stage
//! buffer `(iter % S)` non-aliasing bound, mbarrier full/empty deadline, and modulo lane
//! non-overlap constraint reduces to a pure difference-constraint system `t[v] - t[u] >= w(u, v)`
//! over exact signed `i2688` time units (`2^-1074`). A feasible continuous `t in [0, II)^n` exists
//! iff the constraint graph has no positive-weight cycle AND the unique component-wise minimal
//! Bellman-Ford longest-path vector `t*` satisfies `t*[u] < II` for all `u` — simultaneously
//! minimizing `iter_latency`, `epilogue_latency`, and `total_latency = (N - 1)*II + iter_latency`.

const std = @import("std");
const lang = @import("language.zig");
const hw = @import("extract_schedule.zig");
const Id = @import("id.zig").Id;
const A = std.mem.Allocator;

/// Exact unsigned time in units of `2^-1074`. `u2560` provides 462 bits of headroom above
/// `floatMax(f64)` (< `2^2098` quanta), supporting exact `num_iterations * II + iter_latency`
/// across `u64` trip counts and 8-stage pipelines with zero intermediate rounding.
pub const Time = u2560;
const SignedTime = i2688;

pub const max_vertices: usize = 16;
pub const max_stages_limit: u8 = 8;
pub const max_edges: usize = 64;

pub const PipelineError = hw.HwDagRefineError || error{
    InvalidStageCount,
    InvalidPipelineConfig,
    InvalidPipelineSchedule,
    DependenceDistanceViolation,
    StageBufferSlotAliasing,
    MBarrierTokenViolation,
    MBarrierPhaseMismatch,
};

/// Exact `u2560` positive-f64 RNE superaccumulator (units of `2^-1074`).
pub const PipelineExactSum = struct {
    units: Time = 0,

    pub fn add(self: *@This(), d: f64) PipelineError!void {
        const u = try pipelineTimeUnits(d);
        self.units = try addTime(self.units, u);
    }

    pub fn addUnits(self: *@This(), u: Time) PipelineError!void {
        self.units = try addTime(self.units, u);
    }

    pub fn addMulU64(self: *@This(), u: Time, k: u64) PipelineError!void {
        const prod = try mulTimeU64(u, k);
        self.units = try addTime(self.units, prod);
    }

    pub fn finish(self: @This()) PipelineError!f64 {
        return pipelineTimeFloat(self.units);
    }
};

pub fn fromHwTime(t: hw.ExactHardwareTime) Time {
    return @as(Time, t);
}

pub fn pipelineTimeUnits(value: f64) PipelineError!Time {
    if (!std.math.isFinite(value) or value < 0.0) return error.InvalidCost;
    const bits: u64 = @bitCast(value);
    const e = (bits >> 52) & 0x7ff;
    const mant = bits & 0x000f_ffff_ffff_ffff;
    const sig: u64 = if (e == 0) mant else mant | (@as(u64, 1) << 52);
    const shift: u12 = if (e == 0) 0 else @intCast(e - 1);
    return @as(Time, sig) << shift;
}

/// Exact single round-to-nearest, ties-to-even (RNE) conversion from `u2560` units of `2^-1074`
/// to IEEE-754 binary64.
pub fn pipelineTimeFloat(units: Time) PipelineError!f64 {
    if (units == 0) return 0.0;
    const bit_len: usize = 2560 - @as(usize, @intCast(@clz(units)));
    if (bit_len <= 52) return @bitCast(@as(u64, @intCast(units)));
    var shift: u12 = @intCast(bit_len - 53);
    var sig: u64 = @intCast(units >> shift);
    if (shift > 0) {
        const remainder = units - (@as(Time, sig) << shift);
        const half = @as(Time, 1) << (shift - 1);
        if (remainder > half or (remainder == half and (sig & 1) != 0)) sig += 1;
    }
    if (sig == (@as(u64, 1) << 53)) {
        sig >>= 1;
        shift += 1;
    }
    const e: u64 = @as(u64, shift) + 1;
    if (e >= 0x7ff) return error.InvalidCost;
    return @bitCast((e << 52) | (sig & 0x000f_ffff_ffff_ffff));
}

pub fn addTime(x: Time, y: Time) PipelineError!Time {
    const res = @addWithOverflow(x, y);
    if (res[1] != 0) return error.InvalidCost;
    return res[0];
}

pub fn mulTimeU64(x: Time, k: u64) PipelineError!Time {
    const res = @mulWithOverflow(x, @as(Time, k));
    if (res[1] != 0) return error.InvalidCost;
    return res[0];
}

/// Overflow-free `ceil(a / b)` for `b > 0` (`u2560`).
fn ceilDivTime(a_val: Time, b_val: Time) Time {
    std.debug.assert(b_val > 0);
    if (a_val == 0) return 0;
    return (a_val - 1) / b_val + 1;
}

/// Overflow-free `ceil(a / step) * step` (`u2560`), returning `null` on `u2560` overflow.
fn ceilMultipleTime(a_val: Time, step: Time) ?Time {
    const k = ceilDivTime(a_val, step);
    const prod = @mulWithOverflow(k, step);
    if (prod[1] != 0) return null;
    return prod[0];
}

inline fn sameFloatBits(a: f64, b: f64) bool {
    return @as(u64, @bitCast(a)) == @as(u64, @bitCast(b));
}

/// Explicit intra-iteration (`distance == 0`) or loop-carried (`distance >= 1`) dependence edge.
pub const LoopDepEdge = struct {
    producer: u32,
    consumer: u32,
    /// Iteration distance `d >= 0`: producer in iteration `k` feeds consumer in iteration `k + d`.
    distance: u32 = 0,
    /// Additional finite non-negative communication / barrier delay (`>= 0.0`).
    extra_latency: f64 = 0.0,
    /// When `true`, explicitly requires a full/empty mbarrier channel even on the same lane.
    requires_mbarrier: bool = false,
};

pub const PipelineParetoObjectives = enum {
    /// 2D: minimize `(ii, stage_memory_bytes)`.
    ii_memory,
    /// 2D: minimize `(total_latency, stage_memory_bytes)` (prologue + steady-state + epilogue).
    latency_memory,
    /// 3D: minimize `(ii, total_latency, stage_memory_bytes)`.
    ii_latency_memory,
    /// 3D: minimize `(ii, stage_memory_bytes, mbarrier_slots)`.
    ii_memory_mbarriers,
};

pub const PipelineScheduleConfig = struct {
    num_lanes: u8 = 2,
    min_stages: u8 = 1,
    max_stages: u8 = 4,
    /// Loop trip count `N >= 1` used for exact `u2560` prologue/steady-state/epilogue latency.
    num_iterations: u64 = 16,
    /// Optional inter-lane transfer & synchronization spec (G36 model).
    transfers: hw.MultiLaneSpec = .{},
    /// Optional explicit intra/cross-iteration dependence edges (`d >= 0`).
    loop_deps: []const LoopDepEdge = &.{},
    /// When `true`, every cross-lane dependence edge automatically requires a producer/consumer
    /// full+empty circular mbarrier channel with strict token & parity-phase conservation.
    require_cross_lane_mbarrier: bool = true,
    /// Hard ceiling on total pipeline memory (`stage_buffer_bytes + lane_scratch_bytes`).
    memory_budget: u64 = std.math.maxInt(u64),
    register_budget: u32 = std.math.maxInt(u32),
    /// Optional hard ceiling on total allocated circular mbarrier slots (`sum_ch ring_slots`).
    max_mbarriers: ?u32 = null,
    /// Optional hard ceiling on initiation interval `II` (`null` = unbounded; `NaN`/`<=0`/`±inf` rejected).
    ii_budget: ?f64 = null,
    /// Optional hard ceiling on total `N`-iteration latency (`null` = unbounded; `NaN`/`<0`/`±inf` rejected).
    latency_budget: ?f64 = null,
    /// Optional explicit list of candidate `II` values (each finite `> 0.0`). When empty, searches
    /// the discrete grid `{ k * ii_step }` over `[max(min_ii, MII), max_ii]`.
    ii_candidates: []const f64 = &.{},
    min_ii: ?f64 = null,
    max_ii: ?f64 = null,
    ii_step: f64 = 1.0,
    objectives: PipelineParetoObjectives = .ii_memory,
    max_vertices: usize = 12,
    /// Per-`(S, II)`-plan state cap (`0` = unbounded). Hitting this sets `plan_hit_limit`
    /// and `hit_limit` while continuing to evaluate remaining `(S, II)` plans.
    max_plan_states: usize = 4096,
    /// Global cap on evaluated `(S, II)` plans (`0` = unbounded). Hitting this sets
    /// `global_hit_limit` and `hit_limit` and halts immediately.
    max_expansions: usize = 256,
    /// Global cap on total search states across all plans (`0` = unbounded). Hitting this sets
    /// `global_hit_limit` and `hit_limit` and halts immediately.
    max_total_states: usize = 65536,
    max_frontier_points: usize = 32,
    enable_dominance_pruning: bool = true,

    pub fn validate(self: @This()) PipelineError!void {
        if (self.num_lanes == 0 or self.num_lanes > 8) return error.InvalidStreams;
        if (self.min_stages == 0 or self.max_stages == 0 or self.min_stages > self.max_stages or self.max_stages > max_stages_limit) {
            return error.InvalidStageCount;
        }
        if (self.num_iterations == 0) return error.InvalidPipelineConfig;
        try self.transfers.validate();
        if (self.ii_budget) |b| {
            if (!std.math.isFinite(b) or b <= 0.0) return error.InvalidCost;
        }
        if (self.latency_budget) |b| {
            if (!std.math.isFinite(b) or b < 0.0) return error.InvalidCost;
        }
        if (self.min_ii) |b| {
            if (!std.math.isFinite(b) or b <= 0.0) return error.InvalidCost;
        }
        if (self.max_ii) |b| {
            if (!std.math.isFinite(b) or b <= 0.0) return error.InvalidCost;
        }
        if (self.min_ii != null and self.max_ii != null and self.min_ii.? > self.max_ii.?) {
            return error.InvalidCost;
        }
        if (self.ii_candidates.len == 0) {
            if (!std.math.isFinite(self.ii_step) or self.ii_step <= 0.0) return error.InvalidCost;
        } else {
            for (self.ii_candidates) |c| {
                if (!std.math.isFinite(c) or c <= 0.0) return error.InvalidCost;
            }
        }
        for (self.loop_deps) |e| {
            if (!std.math.isFinite(e.extra_latency) or e.extra_latency < 0.0) return error.InvalidCost;
        }
        if (self.max_vertices == 0 or self.max_vertices > max_vertices) return error.GraphTooLarge;
    }
};

pub const PipelineNodeModel = struct {
    hw: hw.MultiLaneNodeHwModel,
    /// When `true` (default), output buffer & mbarrier channels use `S` circular stage slots `(iter % S)`.
    /// When `false`, uses a single slot (`1` slot, requiring non-wrapping single-iteration lifetime).
    stage_buffered: bool = true,
};

/// Verified producer-consumer asynchronous mbarrier channel witness.
pub const MBarrierChannelWitness = struct {
    producer: u32,
    consumer: u32,
    distance: u32,
    /// Circular ring depth (`S` for stage-buffered producers, `1` for non-stage-buffered).
    ring_slots: u8,
    /// Initial pre-loaded empty tokens before iteration 0 (must equal `ring_slots`).
    initial_empty_tokens: u8,
    /// Exact steady-state producer `full_mbarrier.arrive` offset (`stage_p*II + t_p + dur_p + xfer + extra`).
    full_arrive_time: Time,
    /// Exact steady-state consumer `full_mbarrier.wait` offset (`(stage_c + d)*II + t_c`).
    full_wait_time: Time,
    /// Exact steady-state consumer `empty_mbarrier.arrive` offset (`(stage_c + d)*II + t_c + dur_c`).
    empty_arrive_time: Time,
    /// Exact steady-state producer next-slot `empty_mbarrier.wait` offset (`(stage_p + ring_slots)*II + t_p`).
    empty_wait_time: Time,
    /// Initial parity phase at iteration `0` (must be `0`).
    init_phase: u1 = 0,
    /// Expected flipped parity phase after `ring_slots` iterations (must be `1`).
    next_wrap_phase: u1 = 1,
};

pub const PipelineScheduleMetrics = struct {
    /// Initiation interval `II` (exact `u2560` rounded once RNE to binary64).
    ii: f64 = 0.0,
    /// Exact single-iteration span `max_u (stage[u]*II + offset[u] + dur[u])`.
    iter_latency: f64 = 0.0,
    /// Exact prologue fill latency (`min(S - 1, N - 1) * II`).
    prologue_latency: f64 = 0.0,
    /// Exact steady-state kernel latency (`max(0, N - S) * II`).
    steady_state_latency: f64 = 0.0,
    /// Exact epilogue drain latency (`iter_latency`).
    epilogue_latency: f64 = 0.0,
    /// Exact total `N`-iteration latency (`prologue + steady_state + epilogue == (N - 1)*II + iter_latency`).
    total_latency: f64 = 0.0,
    /// Exact per-iteration compute + transfer + extra edge latency sum.
    cost: f64 = 0.0,
    /// Circular stage buffer footprint (`sum_u ring_slots[u] * out_bytes[u]`).
    stage_buffer_bytes: u64 = 0,
    /// Per-lane non-preemptive scratch workspace (`sum_L max_{u on L} scr_bytes[u]`).
    lane_scratch_bytes: u64 = 0,
    /// Total pipeline memory footprint (`stage_buffer_bytes + lane_scratch_bytes`).
    stage_memory_bytes: u64 = 0,
    /// Rotating stage registers + per-lane scratch registers.
    peak_regs: u32 = 0,
    /// Total circular mbarrier slots (`sum_ch ring_slots`).
    mbarrier_slots: u32 = 0,
    /// Distinct active cross-lane sync edges (G36 `MultiLaneSpec` parity).
    sync_events: u32 = 0,
    /// Pipeline depth `S in 1..8`.
    num_stages: u8 = 1,
    /// Trip count `N >= 1`.
    num_iterations: u64 = 1,
};

pub fn pipelineBetterMetrics(a: PipelineScheduleMetrics, b: PipelineScheduleMetrics) bool {
    if (a.ii != b.ii) return a.ii < b.ii;
    if (a.total_latency != b.total_latency) return a.total_latency < b.total_latency;
    if (a.stage_memory_bytes != b.stage_memory_bytes) return a.stage_memory_bytes < b.stage_memory_bytes;
    if (a.num_stages != b.num_stages) return a.num_stages < b.num_stages;
    if (a.mbarrier_slots != b.mbarrier_slots) return a.mbarrier_slots < b.mbarrier_slots;
    if (a.iter_latency != b.iter_latency) return a.iter_latency < b.iter_latency;
    if (a.cost != b.cost) return a.cost < b.cost;
    if (a.peak_regs != b.peak_regs) return a.peak_regs < b.peak_regs;
    return a.sync_events < b.sync_events;
}

pub fn pipelinePrimaryEqual(obj: PipelineParetoObjectives, a: PipelineScheduleMetrics, b: PipelineScheduleMetrics) bool {
    return switch (obj) {
        .ii_memory => a.ii == b.ii and a.stage_memory_bytes == b.stage_memory_bytes,
        .latency_memory => a.total_latency == b.total_latency and a.stage_memory_bytes == b.stage_memory_bytes,
        .ii_latency_memory => a.ii == b.ii and a.total_latency == b.total_latency and a.stage_memory_bytes == b.stage_memory_bytes,
        .ii_memory_mbarriers => a.ii == b.ii and a.stage_memory_bytes == b.stage_memory_bytes and a.mbarrier_slots == b.mbarrier_slots,
    };
}

pub fn pipelineWeaklyDominates(obj: PipelineParetoObjectives, a: PipelineScheduleMetrics, b: PipelineScheduleMetrics) bool {
    return switch (obj) {
        .ii_memory => a.ii <= b.ii and a.stage_memory_bytes <= b.stage_memory_bytes,
        .latency_memory => a.total_latency <= b.total_latency and a.stage_memory_bytes <= b.stage_memory_bytes,
        .ii_latency_memory => a.ii <= b.ii and a.total_latency <= b.total_latency and a.stage_memory_bytes <= b.stage_memory_bytes,
        .ii_memory_mbarriers => a.ii <= b.ii and a.stage_memory_bytes <= b.stage_memory_bytes and a.mbarrier_slots <= b.mbarrier_slots,
    };
}

pub fn pipelineDominatesOrWinsTie(obj: PipelineParetoObjectives, a: PipelineScheduleMetrics, b: PipelineScheduleMetrics) bool {
    if (!pipelineWeaklyDominates(obj, a, b)) return false;
    if (!pipelinePrimaryEqual(obj, a, b)) return true;
    return !pipelineBetterMetrics(b, a);
}

fn strictlyDominatesLowerBound(
    obj: PipelineParetoObjectives,
    p: PipelineScheduleMetrics,
    lb_ii: f64,
    lb_total_lat: f64,
    lb_mem: u64,
    lb_mbar: u32,
) bool {
    return switch (obj) {
        .ii_memory => p.ii <= lb_ii and p.stage_memory_bytes <= lb_mem and
            (p.ii < lb_ii or p.stage_memory_bytes < lb_mem),
        .latency_memory => p.total_latency <= lb_total_lat and p.stage_memory_bytes <= lb_mem and
            (p.total_latency < lb_total_lat or p.stage_memory_bytes < lb_mem),
        .ii_latency_memory => p.ii <= lb_ii and p.total_latency <= lb_total_lat and p.stage_memory_bytes <= lb_mem and
            (p.ii < lb_ii or p.total_latency < lb_total_lat or p.stage_memory_bytes < lb_mem),
        .ii_memory_mbarriers => p.ii <= lb_ii and p.stage_memory_bytes <= lb_mem and p.mbarrier_slots <= lb_mbar and
            (p.ii < lb_ii or p.stage_memory_bytes < lb_mem or p.mbarrier_slots < lb_mbar),
    };
}

pub fn PipelineScheduleWitness(comptime L: type) type {
    return struct {
        source: lang.DagExpr(L),
        /// Pipeline depth `S in 1..8`.
        num_stages: u8,
        /// Exact initiation interval in `u2560` quanta (`2^-1074`).
        ii_units: Time,
        /// Per-node lane assignment (`0..num_lanes-1`).
        lanes: []u8,
        /// Per-node pipeline stage (`0..num_stages-1`).
        stages: []u8,
        /// Per-node modulo stage offset `t_u in [0, ii_units)`.
        offsets: []Time,
        /// Per-node absolute iteration-0 start time `stage[u]*ii_units + offsets[u]`.
        starts: []Time,
        /// Per-node absolute iteration-0 end time `starts[u] + dur[u]`.
        ends: []Time,
        /// Canonical topological execution order within iteration 0.
        order: []u32,
        /// Per-node circular ring buffer depth (`S` for stage-buffered, `1` for non-stage-buffered).
        ring_slots: []u8,
        /// Exact verified producer-consumer mbarrier token/phase channels.
        mbarriers: []MBarrierChannelWitness,
        metrics: PipelineScheduleMetrics,
        witness_validated: bool,

        pub fn deinit(self: *@This(), a: A) void {
            self.source.deinit(a);
            a.free(self.lanes);
            a.free(self.stages);
            a.free(self.offsets);
            a.free(self.starts);
            a.free(self.ends);
            a.free(self.order);
            a.free(self.ring_slots);
            a.free(self.mbarriers);
            self.* = undefined;
        }
    };
}

pub fn PipelineParetoResult(comptime L: type) type {
    return struct {
        points: []PipelineScheduleWitness(L),
        is_exact: bool,
        search_complete: bool,
        hit_limit: bool = false,
        plan_hit_limit: bool = false,
        global_hit_limit: bool = false,
        frontier_truncated: bool = false,
        precision_fallback: bool = false,
        expansions_evaluated: usize = 0,
        search_states: usize = 0,
        bf_solves: usize = 0,
        pruned_budget: usize = 0,
        pruned_dominated: usize = 0,
        candidates_evaluated: usize = 1,
        choice_space_complete: bool = true,

        pub fn deinit(self: *@This(), a: A) void {
            for (self.points) |*p| p.deinit(a);
            a.free(self.points);
            self.* = undefined;
        }
    };
}

const ConsolidatedEdge = struct {
    producer: u32,
    consumer: u32,
    distance: u32,
    extra_units: Time,
    requires_mbarrier: bool,
    is_dag_edge: bool,
};

fn cloneDag(comptime L: type, a: A, dag: *const lang.DagExpr(L)) PipelineError!lang.DagExpr(L) {
    var out = lang.DagExpr(L){};
    errdefer out.deinit(a);
    try out.nodes.ensureTotalCapacity(a, dag.nodes.items.len);
    for (dag.nodes.items) |nd| out.nodes.appendAssumeCapacity(try lang.cloneNode(L, nd, a));
    try out.roots.appendSlice(a, dag.roots.items);
    return out;
}

fn readStageBuffered(comptime CF: type, cf: *const CF, nd: anytype) bool {
    const T = @TypeOf(nd.*);
    if (@hasDecl(CF, "isStageBuffered")) {
        return cf.isStageBuffered(nd);
    } else if (@hasField(T, "stage_buffered")) {
        return nd.stage_buffered;
    }
    return true;
}

pub fn readPipelineNodeModels(
    comptime L: type,
    comptime CF: type,
    dag: *const lang.DagExpr(L),
    cf: *const CF,
    config: PipelineScheduleConfig,
    out: *[max_vertices]PipelineNodeModel,
) PipelineError!void {
    const m = config.num_lanes;
    for (dag.nodes.items, 0..) |*nd, u| {
        const md = try hw.readMultiLaneNodeHwModel(CF, cf, nd, m);
        for (0..m) |x| for (0..m) |y| {
            _ = try config.transfers.transferLatency(@intCast(x), @intCast(y), md.out_bytes);
        };
        out[u] = .{
            .hw = md,
            .stage_buffered = readStageBuffered(CF, cf, nd),
        };
    }
}

fn buildEdgesAndTopo(
    comptime L: type,
    dag: *const lang.DagExpr(L),
    config: PipelineScheduleConfig,
    edges_out: *[max_edges]ConsolidatedEdge,
    topo_out: *[max_vertices]u32,
) PipelineError!usize {
    const n = dag.nodes.items.len;
    if (n == 0 or n > max_vertices or dag.roots.items.len == 0 or dag.roots.items.len > max_vertices) {
        return error.InvalidGraph;
    }
    for (dag.roots.items) |r| if (!r.isValid() or r.index() >= n) return error.InvalidGraph;

    var edge_len: usize = 0;

    // 1. Implicit intra-iteration `d == 0` edges from DAG children (deduplicated per child).
    for (dag.nodes.items, 0..) |nd, u| {
        const kids = nd.children();
        if (kids.len > max_vertices) return error.GraphTooLarge;
        for (kids, 0..) |c, ci| {
            if (!c.isValid() or c.index() >= n) return error.InvalidGraph;
            if (std.mem.indexOfScalar(Id, kids[0..ci], c) != null) continue;
            const p: u32 = @intCast(c.index());
            if (p == u) return error.CycleDetected;
            if (edge_len >= max_edges) return error.GraphTooLarge;
            edges_out[edge_len] = .{
                .producer = p,
                .consumer = @intCast(u),
                .distance = 0,
                .extra_units = 0,
                .requires_mbarrier = false,
                .is_dag_edge = true,
            };
            edge_len += 1;
        }
    }

    // 2. Explicit intra/cross-iteration edges (`d >= 0`), merged on matching `(p, c, d)`.
    for (config.loop_deps) |ld| {
        if (ld.producer >= n or ld.consumer >= n) return error.InvalidGraph;
        if (ld.distance == 0 and ld.producer == ld.consumer) return error.CycleDetected;
        const extra = try pipelineTimeUnits(ld.extra_latency);
        var merged = false;
        for (edges_out[0..edge_len]) |*e| {
            if (e.producer == ld.producer and e.consumer == ld.consumer and e.distance == ld.distance) {
                e.extra_units = @max(e.extra_units, extra);
                e.requires_mbarrier = e.requires_mbarrier or ld.requires_mbarrier;
                merged = true;
                break;
            }
        }
        if (!merged) {
            if (edge_len >= max_edges) return error.GraphTooLarge;
            edges_out[edge_len] = .{
                .producer = ld.producer,
                .consumer = ld.consumer,
                .distance = ld.distance,
                .extra_units = extra,
                .requires_mbarrier = ld.requires_mbarrier,
                .is_dag_edge = false,
            };
            edge_len += 1;
        }
    }

    // 3. Deterministic canonical sort of edges by `(producer, consumer, distance)`.
    std.mem.sort(ConsolidatedEdge, edges_out[0..edge_len], {}, struct {
        fn lt(_: void, x: ConsolidatedEdge, y: ConsolidatedEdge) bool {
            if (x.producer != y.producer) return x.producer < y.producer;
            if (x.consumer != y.consumer) return x.consumer < y.consumer;
            return x.distance < y.distance;
        }
    }.lt);

    // 4. Verify strict acyclicity of all `distance == 0` edges & compute topological order.
    var degree: [max_vertices]u32 = @splat(0);
    for (edges_out[0..edge_len]) |e| {
        if (e.distance == 0) degree[e.consumer] += 1;
    }
    var used: [max_vertices]bool = @splat(false);
    for (0..n) |pos| {
        var next: ?u32 = null;
        for (0..n) |u| if (!used[u] and degree[u] == 0) {
            next = @intCast(u);
            break;
        };
        const u = next orelse return error.CycleDetected;
        used[u] = true;
        topo_out[pos] = u;
        for (edges_out[0..edge_len]) |e| {
            if (e.distance == 0 and e.producer == u and !used[e.consumer]) {
                degree[e.consumer] -= 1;
            }
        }
    }

    return edge_len;
}

fn sameSource(comptime L: type, x: *const lang.DagExpr(L), y: *const lang.DagExpr(L)) PipelineError!void {
    if (x.nodes.items.len != y.nodes.items.len or !std.mem.eql(Id, x.roots.items, y.roots.items)) {
        return error.InvalidPipelineSchedule;
    }
    for (x.nodes.items, y.nodes.items) |xn, yn| {
        if (!lang.eqlValue(L, xn, yn)) return error.InvalidPipelineSchedule;
    }
}

fn edgeNeedsMBarrier(e: ConsolidatedEdge, lane_p: u8, lane_c: u8, config: PipelineScheduleConfig) bool {
    return e.requires_mbarrier or (config.require_cross_lane_mbarrier and lane_p != lane_c);
}

/// Returns `true` when producer `md_p` occupies circular storage slots (`R = nodeRingSlots(md_p, S)`)
/// across stage buffers (`out_bytes > 0`), rotating registers (`out_regs > 0`), or explicit/cross-lane
/// mbarriers (`needs_mb`), so producer iteration `iter + R` must not overwrite slot `(iter % R)`
/// before consumer iteration `iter + d` finishes reading.
fn edgeNeedsSlotCheck(md_p: PipelineNodeModel, needs_mb: bool) bool {
    return md_p.hw.out_bytes > 0 or md_p.hw.out_regs > 0 or needs_mb;
}

fn nodeRingSlots(md: PipelineNodeModel, num_stages: u8) u8 {
    return if (md.stage_buffered) num_stages else 1;
}

fn moduloIntervalsOverlap(off_a: Time, dur_a: Time, off_b: Time, dur_b: Time, ii: Time) bool {
    if (dur_a > 0 and dur_b > 0) {
        const a_before_b = (off_a + dur_a <= off_b) and (off_b + dur_b <= off_a + ii);
        const b_before_a = (off_b + dur_b <= off_a) and (off_a + dur_a <= off_b + ii);
        return !(a_before_b or b_before_a);
    }
    if (dur_a == 0 and dur_b > 0) {
        if (off_b + dur_b <= ii) {
            return off_a > off_b and off_a < off_b + dur_b;
        } else {
            const wrap_end = (off_b + dur_b) - ii;
            return off_a > off_b or off_a < wrap_end;
        }
    }
    if (dur_b == 0 and dur_a > 0) {
        return moduloIntervalsOverlap(off_b, dur_b, off_a, dur_a, ii);
    }
    return false;
}

/// Concrete multi-iteration `u2560` mbarrier token & parity-phase conservation verifier.
/// Simulates `K_sim` full loop iterations across all mbarrier channels and slots, checking
/// `empty + full + in_flight == 1`, exact parity-phase match on every wait, and full token
/// recovery at epilogue drain.
fn simulateMBarrierConservation(
    mbarriers: []const MBarrierChannelWitness,
    ii: Time,
    num_stages: u8,
    num_iterations: u64,
    max_dist: u32,
) PipelineError!void {
    if (mbarriers.len == 0) return;
    const min_sim: u64 = @max(@as(u64, 3) * num_stages + max_dist + 2, 16);
    const k_sim: u64 = @min(num_iterations, min_sim);

    const EventKind = enum(u8) {
        full_arrive = 0,
        empty_arrive = 1,
        empty_wait = 2,
        full_wait = 3,
    };
    const Ev = struct {
        time: Time,
        kind: EventKind,
        iter: u64,
    };

    for (mbarriers) |mb| {
        const R: u64 = mb.ring_slots;
        if (R == 0 or R > max_stages_limit) return error.MBarrierTokenViolation;
        if (mb.initial_empty_tokens != mb.ring_slots) return error.MBarrierTokenViolation;
        if (mb.init_phase != 0 or mb.next_wrap_phase != 1) return error.MBarrierPhaseMismatch;

        if (mb.full_wait_time < mb.full_arrive_time) return error.DependenceDistanceViolation;
        if (mb.empty_wait_time < mb.empty_arrive_time) return error.StageBufferSlotAliasing;

        var evs: [256]Ev = undefined;
        const sim_iters: usize = @intCast(@min(k_sim, 64));
        var ev_len: usize = 0;

        const r_ii = try mulTimeU64(ii, R);
        if (mb.empty_wait_time < r_ii) return error.MBarrierTokenViolation;
        const prod_start_0 = mb.empty_wait_time - r_ii;
        if (mb.full_arrive_time < prod_start_0) return error.MBarrierTokenViolation;
        if (mb.empty_arrive_time < mb.full_wait_time) return error.MBarrierTokenViolation;

        for (0..sim_iters) |k_idx| {
            const k: u64 = @intCast(k_idx);
            const k_ii = try mulTimeU64(ii, k);
            evs[ev_len] = .{ .time = try addTime(prod_start_0, k_ii), .kind = .empty_wait, .iter = k };
            ev_len += 1;
            evs[ev_len] = .{ .time = try addTime(mb.full_arrive_time, k_ii), .kind = .full_arrive, .iter = k };
            ev_len += 1;
            evs[ev_len] = .{ .time = try addTime(mb.full_wait_time, k_ii), .kind = .full_wait, .iter = k };
            ev_len += 1;
            evs[ev_len] = .{ .time = try addTime(mb.empty_arrive_time, k_ii), .kind = .empty_arrive, .iter = k };
            ev_len += 1;
        }

        std.mem.sort(Ev, evs[0..ev_len], {}, struct {
            fn lt(_: void, x: Ev, y: Ev) bool {
                if (x.time != y.time) return x.time < y.time;
                // Strictly transitive lexicographic order: at equal timestamp, earlier iteration
                // releases (e.g. iter k empty_arrive) always precede later iteration acquires
                // (e.g. iter k+R empty_wait), and same-iteration events follow causal order.
                if (x.iter != y.iter) return x.iter < y.iter;
                const rank_of = struct {
                    fn r(k: EventKind) u8 {
                        return switch (k) {
                            .empty_wait => 0,
                            .full_arrive => 1,
                            .full_wait => 2,
                            .empty_arrive => 3,
                        };
                    }
                }.r;
                return rank_of(x.kind) < rank_of(y.kind);
            }
        }.lt);

        var empty_tok: [max_stages_limit]u8 = @splat(0);
        var full_tok: [max_stages_limit]u8 = @splat(0);
        var in_prod: [max_stages_limit]u8 = @splat(0);
        var in_cons: [max_stages_limit]u8 = @splat(0);
        var empty_phase: [max_stages_limit]u1 = @splat(0);
        var full_phase: [max_stages_limit]u1 = @splat(0);
        for (0..mb.ring_slots) |s| empty_tok[s] = 1;

        for (evs[0..ev_len]) |ev| {
            const s: usize = @intCast(ev.iter % R);
            const expected_cycle_phase: u1 = @truncate((ev.iter / R) & 1);
            switch (ev.kind) {
                .empty_wait => {
                    if (empty_tok[s] != 1) return error.MBarrierTokenViolation;
                    if (empty_phase[s] != expected_cycle_phase) return error.MBarrierPhaseMismatch;
                    empty_tok[s] = 0;
                    in_prod[s] += 1;
                },
                .full_arrive => {
                    if (in_prod[s] != 1 or full_tok[s] != 0) return error.MBarrierTokenViolation;
                    in_prod[s] = 0;
                    full_tok[s] = 1;
                    full_phase[s] ^= 1;
                },
                .full_wait => {
                    if (full_tok[s] != 1) return error.MBarrierTokenViolation;
                    if (full_phase[s] != (expected_cycle_phase ^ 1)) return error.MBarrierPhaseMismatch;
                    full_tok[s] = 0;
                    in_cons[s] += 1;
                },
                .empty_arrive => {
                    if (in_cons[s] != 1 or empty_tok[s] != 0) return error.MBarrierTokenViolation;
                    in_cons[s] = 0;
                    empty_tok[s] = 1;
                    empty_phase[s] ^= 1;
                },
            }
            if (empty_tok[s] + full_tok[s] + in_prod[s] + in_cons[s] != 1) {
                return error.MBarrierTokenViolation;
            }
        }

        var total_empty: u32 = 0;
        for (0..mb.ring_slots) |s| {
            if (empty_tok[s] != 1 or full_tok[s] != 0 or in_prod[s] != 0 or in_cons[s] != 0) {
                return error.MBarrierTokenViolation;
            }
            total_empty += empty_tok[s];
        }
        if (total_empty != mb.initial_empty_tokens) return error.MBarrierTokenViolation;
    }
}

/// Fail-closed zero-trust verifier for multi-stage software-pipelined schedules.
/// Independently validates config budgets, `u2560` arithmetic, modulo lane non-overlap,
/// intra- and cross-iteration dependence distances (`d >= 0`), circular `(iter % S)` stage-buffer
/// slot non-aliasing, concrete multi-iteration mbarrier token & parity-phase conservation,
/// resource ceilings, and exact bit-for-bit metrics. Never trusts `witness_validated` or claimed metrics.
pub fn verifyPipelineScheduleStrict(
    comptime L: type,
    comptime CF: type,
    a: A,
    original: *const lang.DagExpr(L),
    cf: *const CF,
    w: *const PipelineScheduleWitness(L),
    config: PipelineScheduleConfig,
) PipelineError!PipelineScheduleMetrics {
    _ = a;
    try config.validate();
    const m = config.num_lanes;
    const n = original.nodes.items.len;
    if (n == 0 or n > config.max_vertices or n > max_vertices) return error.GraphTooLarge;

    var edges: [max_edges]ConsolidatedEdge = undefined;
    var topo: [max_vertices]u32 = undefined;
    const edge_len = try buildEdgesAndTopo(L, original, config, &edges, &topo);
    try sameSource(L, original, &w.source);

    if (!w.witness_validated or
        w.lanes.len != n or
        w.stages.len != n or
        w.offsets.len != n or
        w.starts.len != n or
        w.ends.len != n or
        w.order.len != n or
        w.ring_slots.len != n)
    {
        return error.InvalidPipelineSchedule;
    }

    const S = w.num_stages;
    if (S < config.min_stages or S > config.max_stages or S == 0 or S > max_stages_limit) {
        return error.InvalidStageCount;
    }
    if (w.ii_units == 0) return error.InvalidPipelineSchedule;
    if (config.ii_budget) |b| {
        if (w.ii_units > try pipelineTimeUnits(b)) return error.InfeasibleBudget;
    }
    const ii_f64 = try pipelineTimeFloat(w.ii_units);

    var models: [max_vertices]PipelineNodeModel = undefined;
    try readPipelineNodeModels(L, CF, original, cf, config, &models);

    var seen: [max_vertices]bool = @splat(false);
    var rank: [max_vertices]u32 = undefined;
    var prev_start: Time = 0;
    var positives = false;
    for (w.order, 0..) |u, pos| {
        if (u >= n or seen[u]) return error.InvalidPipelineSchedule;
        seen[u] = true;
        rank[u] = @intCast(pos);
        if (pos > 0 and w.starts[u] < prev_start) return error.InvalidPipelineSchedule;
        if (w.starts[u] != prev_start) positives = false;
        const zero = w.ends[u] == w.starts[u];
        if (zero and positives) return error.InvalidPipelineSchedule;
        if (!zero) positives = true;
        prev_start = w.starts[u];
    }

    var durs: [max_vertices]Time = undefined;
    var iter_latency_units: Time = 0;
    var cost_sum = PipelineExactSum{};
    var stage_buffer_bytes: u64 = 0;
    var lane_max_scr_bytes: [8]u64 = @splat(0);
    var stage_out_regs: u64 = 0;
    var lane_max_scr_regs: [8]u32 = @splat(0);

    for (0..n) |u| {
        const md = models[u];
        const l = w.lanes[u];
        if (l >= m or (md.hw.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l)))) == 0) {
            return error.StreamMaskViolation;
        }
        const st = w.stages[u];
        if (st >= S) return error.InvalidStageCount;
        if (w.offsets[u] >= w.ii_units) return error.InvalidPipelineSchedule;
        const d = try pipelineTimeUnits(md.hw.onLane(l));
        if (d > w.ii_units) return error.StreamOverlapViolation;
        durs[u] = d;

        const expected_start = try addTime(try mulTimeU64(w.ii_units, st), w.offsets[u]);
        if (w.starts[u] != expected_start) return error.InvalidPipelineSchedule;
        const expected_end = try addTime(expected_start, d);
        if (w.ends[u] != expected_end) return error.InvalidPipelineSchedule;

        iter_latency_units = @max(iter_latency_units, expected_end);
        try cost_sum.addUnits(d);

        const expected_slots = nodeRingSlots(md, S);
        if (w.ring_slots[u] != expected_slots) return error.InvalidPipelineSchedule;

        const buf_u = @mulWithOverflow(@as(u64, expected_slots), md.hw.out_bytes);
        if (buf_u[1] != 0) return error.InvalidMemoryModel;
        const sbuf_next = @addWithOverflow(stage_buffer_bytes, buf_u[0]);
        if (sbuf_next[1] != 0) return error.InvalidMemoryModel;
        stage_buffer_bytes = sbuf_next[0];

        lane_max_scr_bytes[l] = @max(lane_max_scr_bytes[l], md.hw.scr_bytes);
        stage_out_regs += @as(u64, expected_slots) * @as(u64, md.hw.out_regs);
        lane_max_scr_regs[l] = @max(lane_max_scr_regs[l], md.hw.scr_regs);
    }

    var lane_scratch_bytes: u64 = 0;
    var lane_scratch_regs: u64 = 0;
    for (0..m) |l| {
        const next_scr = @addWithOverflow(lane_scratch_bytes, lane_max_scr_bytes[l]);
        if (next_scr[1] != 0) return error.InvalidMemoryModel;
        lane_scratch_bytes = next_scr[0];
        lane_scratch_regs += lane_max_scr_regs[l];
    }
    const mem_sum = @addWithOverflow(stage_buffer_bytes, lane_scratch_bytes);
    if (mem_sum[1] != 0) return error.InvalidMemoryModel;
    const stage_memory_bytes = mem_sum[0];
    if (stage_memory_bytes > config.memory_budget) return error.InfeasibleBudget;

    const total_regs_u64 = stage_out_regs + lane_scratch_regs;
    if (total_regs_u64 > std.math.maxInt(u32) or total_regs_u64 > config.register_budget) {
        return error.InfeasibleBudget;
    }
    const peak_regs: u32 = @intCast(total_regs_u64);

    for (0..n) |u| {
        for (u + 1..n) |v| {
            if (w.lanes[u] == w.lanes[v]) {
                if (moduloIntervalsOverlap(w.offsets[u], durs[u], w.offsets[v], durs[v], w.ii_units)) {
                    return error.StreamOverlapViolation;
                }
            }
        }
    }

    var expected_mbarriers: [max_edges]MBarrierChannelWitness = undefined;
    var exp_mb_len: usize = 0;
    var sync_events: u32 = 0;
    var max_dist: u32 = 0;

    for (edges[0..edge_len]) |e| {
        const p: usize = e.producer;
        const c: usize = e.consumer;
        const lp = w.lanes[p];
        const lc = w.lanes[c];
        const xfer = try pipelineTimeUnits(try config.transfers.transferLatency(lp, lc, models[p].hw.out_bytes));
        const edge_delay = try addTime(xfer, e.extra_units);
        try cost_sum.addUnits(edge_delay);
        if (config.transfers.active() and lp != lc) sync_events += 1;
        if (e.distance > max_dist) max_dist = e.distance;

        const full_arrive = try addTime(w.ends[p], edge_delay);
        const d_ii = try mulTimeU64(w.ii_units, e.distance);
        const full_wait = try addTime(w.starts[c], d_ii);
        if (full_wait < full_arrive) return error.DependenceDistanceViolation;
        if (e.distance == 0 and full_wait == full_arrive and durs[p] == 0 and edge_delay == 0 and rank[p] >= rank[c]) {
            return error.DependenceDistanceViolation;
        }

        const needs_mb = edgeNeedsMBarrier(e, lp, lc, config);
        const R = w.ring_slots[p];
        const empty_arrive = try addTime(full_wait, durs[c]);
        const r_ii = try mulTimeU64(w.ii_units, R);
        const empty_wait = try addTime(w.starts[p], r_ii);
        if (edgeNeedsSlotCheck(models[p], needs_mb)) {
            if (empty_wait < empty_arrive) return error.StageBufferSlotAliasing;
        }

        if (needs_mb) {
            expected_mbarriers[exp_mb_len] = .{
                .producer = e.producer,
                .consumer = e.consumer,
                .distance = e.distance,
                .ring_slots = R,
                .initial_empty_tokens = R,
                .full_arrive_time = full_arrive,
                .full_wait_time = full_wait,
                .empty_arrive_time = empty_arrive,
                .empty_wait_time = empty_wait,
                .init_phase = 0,
                .next_wrap_phase = 1,
            };
            exp_mb_len += 1;
        }
    }

    if (config.transfers.max_sync_events) |cap| {
        if (sync_events > cap) return error.InfeasibleBudget;
    }

    if (w.mbarriers.len != exp_mb_len) return error.MBarrierTokenViolation;
    var mbarrier_slots: u32 = 0;
    for (w.mbarriers, expected_mbarriers[0..exp_mb_len]) |got, exp| {
        if (got.init_phase != exp.init_phase or got.next_wrap_phase != exp.next_wrap_phase) {
            return error.MBarrierPhaseMismatch;
        }
        if (got.initial_empty_tokens != exp.initial_empty_tokens or got.ring_slots != exp.ring_slots) {
            return error.MBarrierTokenViolation;
        }
        if (!std.meta.eql(got, exp)) return error.InvalidPipelineSchedule;
        mbarrier_slots += got.ring_slots;
    }
    if (config.max_mbarriers) |cap| {
        if (mbarrier_slots > cap) return error.InfeasibleBudget;
    }
    try simulateMBarrierConservation(w.mbarriers, w.ii_units, S, config.num_iterations, max_dist);

    const N = config.num_iterations;
    const prologue_iters: u64 = @min(@as(u64, S - 1), N - 1);
    const steady_iters: u64 = if (N >= S) N - S else 0;
    const prologue_units = try mulTimeU64(w.ii_units, prologue_iters);
    const steady_units = try mulTimeU64(w.ii_units, steady_iters);
    const epilogue_units = iter_latency_units;
    const total_units = try addTime(try addTime(prologue_units, steady_units), epilogue_units);
    const total_check = try addTime(try mulTimeU64(w.ii_units, N - 1), iter_latency_units);
    if (total_units != total_check) return error.InvalidPipelineSchedule;

    if (config.latency_budget) |lb| {
        if (total_units > try pipelineTimeUnits(lb)) return error.InfeasibleBudget;
    }

    const iter_lat_f64 = try pipelineTimeFloat(iter_latency_units);
    const prologue_f64 = try pipelineTimeFloat(prologue_units);
    const steady_f64 = try pipelineTimeFloat(steady_units);
    const epilogue_f64 = try pipelineTimeFloat(epilogue_units);
    const total_lat_f64 = try pipelineTimeFloat(total_units);
    const cost_f64 = try cost_sum.finish();

    const verified = PipelineScheduleMetrics{
        .ii = ii_f64,
        .iter_latency = iter_lat_f64,
        .prologue_latency = prologue_f64,
        .steady_state_latency = steady_f64,
        .epilogue_latency = epilogue_f64,
        .total_latency = total_lat_f64,
        .cost = cost_f64,
        .stage_buffer_bytes = stage_buffer_bytes,
        .lane_scratch_bytes = lane_scratch_bytes,
        .stage_memory_bytes = stage_memory_bytes,
        .peak_regs = peak_regs,
        .mbarrier_slots = mbarrier_slots,
        .sync_events = sync_events,
        .num_stages = S,
        .num_iterations = N,
    };

    if (!sameFloatBits(w.metrics.ii, verified.ii) or
        !sameFloatBits(w.metrics.iter_latency, verified.iter_latency) or
        !sameFloatBits(w.metrics.prologue_latency, verified.prologue_latency) or
        !sameFloatBits(w.metrics.steady_state_latency, verified.steady_state_latency) or
        !sameFloatBits(w.metrics.epilogue_latency, verified.epilogue_latency) or
        !sameFloatBits(w.metrics.total_latency, verified.total_latency) or
        !sameFloatBits(w.metrics.cost, verified.cost) or
        w.metrics.stage_buffer_bytes != verified.stage_buffer_bytes or
        w.metrics.lane_scratch_bytes != verified.lane_scratch_bytes or
        w.metrics.stage_memory_bytes != verified.stage_memory_bytes or
        w.metrics.peak_regs != verified.peak_regs or
        w.metrics.mbarrier_slots != verified.mbarrier_slots or
        w.metrics.sync_events != verified.sync_events or
        w.metrics.num_stages != verified.num_stages or
        w.metrics.num_iterations != verified.num_iterations)
    {
        return error.InvalidPipelineSchedule;
    }

    return verified;
}

const DiffEdge = struct {
    from: u8,
    to: u8,
    weight: SignedTime,
};

fn solveDifferenceConstraints(
    n: usize,
    ii: Time,
    diff_edges: []const DiffEdge,
    t_out: *[max_vertices]Time,
) bool {
    var dist: [max_vertices]SignedTime = @splat(0);
    const ii_s: SignedTime = @intCast(ii);

    var round: usize = 0;
    while (round < n) : (round += 1) {
        var changed = false;
        for (diff_edges) |de| {
            const cand = dist[de.from] + de.weight;
            if (cand > dist[de.to]) {
                dist[de.to] = cand;
                if (cand >= ii_s) return false;
                changed = true;
            }
        }
        if (!changed) break;
    }
    for (diff_edges) |de| {
        if (dist[de.from] + de.weight > dist[de.to]) return false;
    }
    for (0..n) |u| {
        if (dist[u] < 0 or dist[u] >= ii_s) return false;
        t_out[u] = @intCast(dist[u]);
    }
    return true;
}

fn computeCanonicalOrder(
    n: usize,
    starts: *const [max_vertices]Time,
    durs: *const [max_vertices]Time,
    edges: []const ConsolidatedEdge,
    topo: *const [max_vertices]u32,
    order_out: *[max_vertices]u32,
) bool {
    var topo_rank: [max_vertices]u32 = undefined;
    for (0..n) |pos| topo_rank[topo[pos]] = @intCast(pos);

    for (0..n) |u| order_out[u] = @intCast(u);
    const Ctx = struct {
        st: *const [max_vertices]Time,
        dr: *const [max_vertices]Time,
        tr: *const [max_vertices]u32,
    };
    const ctx = Ctx{ .st = starts, .dr = durs, .tr = &topo_rank };
    std.mem.sort(u32, order_out[0..n], ctx, struct {
        fn lt(c: Ctx, x: u32, y: u32) bool {
            if (c.st[x] != c.st[y]) return c.st[x] < c.st[y];
            const xz = c.dr[x] == 0;
            const yz = c.dr[y] == 0;
            if (xz != yz) return xz;
            return c.tr[x] < c.tr[y];
        }
    }.lt);

    var rank: [max_vertices]u32 = undefined;
    for (0..n) |pos| rank[order_out[pos]] = @intCast(pos);

    for (edges) |e| {
        if (e.distance == 0 and starts[e.producer] == starts[e.consumer] and durs[e.producer] == 0 and e.extra_units == 0) {
            if (rank[e.producer] >= rank[e.consumer]) return false;
        }
    }
    return true;
}

fn computeIterLatencyLowerBound(
    n: usize,
    m: u8,
    models: *const [max_vertices]PipelineNodeModel,
    edges: []const ConsolidatedEdge,
    topo: *const [max_vertices]u32,
) PipelineError!Time {
    var min_dur: [max_vertices]Time = undefined;
    for (0..n) |u| {
        min_dur[u] = try pipelineTimeUnits(models[u].hw.minimum(m));
    }
    var earliest_end: [max_vertices]Time = @splat(0);
    var lb: Time = 0;
    for (0..n) |pos| {
        const u: usize = topo[pos];
        var earliest_start: Time = 0;
        for (edges) |e| {
            if (e.distance == 0 and e.consumer == u) {
                const ready = try addTime(earliest_end[e.producer], e.extra_units);
                earliest_start = @max(earliest_start, ready);
            }
        }
        earliest_end[u] = try addTime(earliest_start, min_dur[u]);
        lb = @max(lb, earliest_end[u]);
    }
    return lb;
}

fn computeStageLowerBounds(
    n: usize,
    m: u8,
    S: u8,
    models: *const [max_vertices]PipelineNodeModel,
    edges: []const ConsolidatedEdge,
    config: PipelineScheduleConfig,
) PipelineError!struct {
    lb_mem: u64,
    lb_regs: u64,
    lb_mbar: u32,
    res_mii: Time,
} {
    var sbuf: u64 = 0;
    var sregs: u64 = 0;
    var max_scr: u64 = 0;
    var max_sreg: u32 = 0;
    var excl_scr: [8]u64 = @splat(0);
    var excl_sreg: [8]u32 = @splat(0);
    var excl_dur: [8]Time = @splat(0);
    var total_min_dur: Time = 0;
    var max_min_dur: Time = 0;
    const lane_bits: u8 = if (m == 8) 0xff else (@as(u8, 1) << @as(u3, @intCast(m))) - 1;

    for (0..n) |u| {
        const md = models[u];
        const R: u64 = nodeRingSlots(md, S);
        const bu = @mulWithOverflow(R, md.hw.out_bytes);
        if (bu[1] != 0) return error.InvalidMemoryModel;
        const sb_next = @addWithOverflow(sbuf, bu[0]);
        if (sb_next[1] != 0) return error.InvalidMemoryModel;
        sbuf = sb_next[0];
        sregs += R * @as(u64, md.hw.out_regs);
        max_scr = @max(max_scr, md.hw.scr_bytes);
        max_sreg = @max(max_sreg, md.hw.scr_regs);

        const dmin = try pipelineTimeUnits(md.hw.minimum(m));
        total_min_dur = try addTime(total_min_dur, dmin);
        max_min_dur = @max(max_min_dur, dmin);

        const active_mask = md.hw.lane_mask & lane_bits;
        if (@popCount(active_mask) == 1) {
            const l: usize = @ctz(active_mask);
            excl_scr[l] = @max(excl_scr[l], md.hw.scr_bytes);
            excl_sreg[l] = @max(excl_sreg[l], md.hw.scr_regs);
            excl_dur[l] = try addTime(excl_dur[l], dmin);
        }
    }

    var sum_excl_scr: u64 = 0;
    var sum_excl_sreg: u64 = 0;
    var res_mii: Time = max_min_dur;
    for (0..m) |l| {
        const nx = @addWithOverflow(sum_excl_scr, excl_scr[l]);
        if (nx[1] != 0) return error.InvalidMemoryModel;
        sum_excl_scr = nx[0];
        sum_excl_sreg += excl_sreg[l];
        res_mii = @max(res_mii, excl_dur[l]);
    }
    const avg_mii: Time = ceilDivTime(total_min_dur, m);
    res_mii = @max(res_mii, avg_mii);

    const scr_lb = @max(max_scr, sum_excl_scr);
    const mem_lb_res = @addWithOverflow(sbuf, scr_lb);
    if (mem_lb_res[1] != 0) return error.InvalidMemoryModel;

    var lb_mbar: u32 = 0;
    for (edges) |e| {
        const mp = models[e.producer].hw.lane_mask & lane_bits;
        const mc = models[e.consumer].hw.lane_mask & lane_bits;
        const forced_cross = config.require_cross_lane_mbarrier and ((mp & mc) == 0);
        if (e.requires_mbarrier or forced_cross) {
            lb_mbar += nodeRingSlots(models[e.producer], S);
        }
    }

    return .{
        .lb_mem = mem_lb_res[0],
        .lb_regs = sregs + @max(@as(u64, max_sreg), sum_excl_sreg),
        .lb_mbar = lb_mbar,
        .res_mii = res_mii,
    };
}

fn collectCandidateIIs(
    a: A,
    n: usize,
    m: u8,
    models: *const [max_vertices]PipelineNodeModel,
    edges: []const ConsolidatedEdge,
    config: PipelineScheduleConfig,
    global_res_mii: Time,
    extra_min_upper: Time,
) PipelineError![]Time {
    var list: std.ArrayList(Time) = .empty;
    errdefer list.deinit(a);

    const ii_budget_units: ?Time = if (config.ii_budget) |b| try pipelineTimeUnits(b) else null;
    const min_ii_units: Time = if (config.min_ii) |b| try pipelineTimeUnits(b) else 0;
    const lower: Time = @max(global_res_mii, min_ii_units);

    if (config.ii_candidates.len > 0) {
        for (config.ii_candidates) |c| {
            const u = try pipelineTimeUnits(c);
            if (u == 0 or u < lower) continue;
            if (config.max_ii) |mx| {
                if (u > try pipelineTimeUnits(mx)) continue;
            }
            if (ii_budget_units) |b| {
                if (u > b) continue;
            }
            try list.append(a, u);
        }
        std.mem.sort(Time, list.items, {}, std.sort.asc(Time));
        var w: usize = 0;
        for (list.items) |v| {
            if (w == 0 or list.items[w - 1] != v) {
                list.items[w] = v;
                w += 1;
            }
        }
        list.items.len = w;
        return list.toOwnedSlice(a);
    }

    const step = try pipelineTimeUnits(config.ii_step);
    if (step == 0) return error.InvalidCost;

    // No witness can report a finite `metrics.ii: f64` above `floatMax(f64)`.
    const max_f64_units = try pipelineTimeUnits(std.math.floatMax(f64));

    var upper: Time = if (config.max_ii) |mx| try pipelineTimeUnits(mx) else blk: {
        var serial: Time = 0;
        for (0..n) |u| {
            var worst: Time = 0;
            for (0..m) |l| {
                if ((models[u].hw.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l)))) != 0) {
                    worst = @max(worst, try pipelineTimeUnits(models[u].hw.onLane(@intCast(l))));
                }
            }
            const nx = @addWithOverflow(serial, worst);
            serial = if (nx[1] != 0 or nx[0] > max_f64_units) max_f64_units else nx[0];
        }
        for (edges) |e| {
            var max_x: Time = 0;
            for (0..m) |lp| for (0..m) |lc| {
                const x = try pipelineTimeUnits(try config.transfers.transferLatency(@intCast(lp), @intCast(lc), models[e.producer].hw.out_bytes));
                max_x = @max(max_x, x);
            };
            const dsum = @addWithOverflow(max_x, e.extra_units);
            const edge_d = if (dsum[1] != 0 or dsum[0] > max_f64_units) max_f64_units else dsum[0];
            const nx = @addWithOverflow(serial, edge_d);
            serial = if (nx[1] != 0 or nx[0] > max_f64_units) max_f64_units else nx[0];
        }
        const capped_extra = @min(extra_min_upper, max_f64_units);
        const base_upper = @min(@max(@max(serial, capped_extra), step), max_f64_units);
        const rounded = ceilMultipleTime(base_upper, step) orelse max_f64_units;
        break :blk @min(rounded, max_f64_units);
    };
    upper = @min(upper, max_f64_units);
    if (ii_budget_units) |b| upper = @min(upper, b);
    if (upper < step) return list.toOwnedSlice(a);

    const eff_lo = @max(lower, step);
    if (eff_lo > upper) return list.toOwnedSlice(a);
    var cur = ceilMultipleTime(eff_lo, step) orelse return list.toOwnedSlice(a);
    while (cur <= upper) {
        try list.append(a, cur);
        const next = @addWithOverflow(cur, step);
        if (next[1] != 0) break;
        cur = next[0];
    }
    return list.toOwnedSlice(a);
}

fn PipelineRunner(comptime L: type, comptime CF: type) type {
    return struct {
        const Self = @This();
        a: A,
        dag: *const lang.DagExpr(L),
        cf: *const CF,
        config: PipelineScheduleConfig,
        n: usize,
        m: u8,
        models: [max_vertices]PipelineNodeModel,
        edges: [max_edges]ConsolidatedEdge,
        edge_len: usize,
        topo: [max_vertices]u32,
        iter_lat_lb: Time,
        latency_budget_units: ?Time,
        dur_tbl: [max_vertices][8]Time,
        xfer_tbl: [max_edges][8][8]Time,

        points: std.ArrayList(PipelineScheduleWitness(L)) = .empty,
        expansions: usize = 0,
        states: usize = 0,
        bf_solves: usize = 0,
        pruned_budget: usize = 0,
        pruned_dominated: usize = 0,
        hit_limit: bool = false,
        any_plan_hit_limit: bool = false,
        global_hit_limit: bool = false,
        frontier_truncated: bool = false,
        precision: bool = false,

        plan_states: usize = 0,
        cur_plan_hit_limit: bool = false,
        cur_S: u8 = 1,
        cur_II: Time = 1,
        cur_II_f64: f64 = 1.0,
        cur_sbuf_bytes: u64 = 0,
        cur_sregs: u64 = 0,
        cur_ring_slots: [max_vertices]u8 = @splat(1),

        lanes: [max_vertices]u8 = @splat(0),
        stages: [max_vertices]u8 = @splat(0),
        assigned: [max_vertices]bool = @splat(false),
        lane_load: [8]Time = @splat(0),

        fn deinit(self: *Self) void {
            for (self.points.items) |*p| p.deinit(self.a);
            self.points.deinit(self.a);
        }

        fn isStrictlyDominated(self: *const Self, lb_ii: f64, lb_total_lat: f64, lb_mem: u64, lb_mbar: u32) bool {
            if (!self.config.enable_dominance_pruning) return false;
            for (self.points.items) |p| {
                if (strictlyDominatesLowerBound(self.config.objectives, p.metrics, lb_ii, lb_total_lat, lb_mem, lb_mbar)) {
                    return true;
                }
            }
            return false;
        }

        fn insertWitness(self: *Self, witness_: PipelineScheduleWitness(L)) PipelineError!void {
            var witness = witness_;
            errdefer witness.deinit(self.a);

            _ = try verifyPipelineScheduleStrict(L, CF, self.a, self.dag, self.cf, &witness, self.config);

            for (self.points.items) |q| {
                if (pipelineDominatesOrWinsTie(self.config.objectives, q.metrics, witness.metrics)) {
                    witness.deinit(self.a);
                    return;
                }
            }
            try self.points.ensureUnusedCapacity(self.a, 1);
            var keep: usize = 0;
            for (self.points.items) |*q| {
                if (pipelineDominatesOrWinsTie(self.config.objectives, witness.metrics, q.metrics)) {
                    q.deinit(self.a);
                } else {
                    self.points.items[keep] = q.*;
                    keep += 1;
                }
            }
            self.points.items.len = keep;
            self.points.appendAssumeCapacity(witness);

            if (self.config.max_frontier_points != 0 and self.points.items.len > self.config.max_frontier_points) {
                self.frontier_truncated = true;
                self.sort();
                for (self.points.items[self.config.max_frontier_points..]) |*q| q.deinit(self.a);
                self.points.items.len = self.config.max_frontier_points;
            }
        }

        fn sort(self: *Self) void {
            std.mem.sort(PipelineScheduleWitness(L), self.points.items, {}, struct {
                fn lt(_: void, x: PipelineScheduleWitness(L), y: PipelineScheduleWitness(L)) bool {
                    return pipelineBetterMetrics(x.metrics, y.metrics);
                }
            }.lt);
        }

        fn chargeState(self: *Self) bool {
            if (self.config.max_total_states != 0 and self.states >= self.config.max_total_states) {
                self.hit_limit = true;
                self.global_hit_limit = true;
                return false;
            }
            if (self.config.max_plan_states != 0 and self.plan_states >= self.config.max_plan_states) {
                self.hit_limit = true;
                self.any_plan_hit_limit = true;
                self.cur_plan_hit_limit = true;
                return false;
            }
            self.states += 1;
            self.plan_states += 1;
            return true;
        }

        fn buildWitnessAndInsert(
            self: *Self,
            offsets: *const [max_vertices]Time,
            cur_mem: u64,
            cur_scr: u64,
            cur_regs: u32,
            cur_mbar: u32,
            cur_sync: u32,
        ) PipelineError!void {
            const n = self.n;
            const S = self.cur_S;
            const ii = self.cur_II;
            const N = self.config.num_iterations;

            var durs: [max_vertices]Time = undefined;
            var starts: [max_vertices]Time = undefined;
            var ends: [max_vertices]Time = undefined;
            var iter_lat: Time = 0;
            var cost_sum = PipelineExactSum{};

            for (0..n) |u| {
                const l = self.lanes[u];
                const d = self.dur_tbl[u][l];
                durs[u] = d;
                starts[u] = try addTime(try mulTimeU64(ii, self.stages[u]), offsets[u]);
                ends[u] = try addTime(starts[u], d);
                iter_lat = @max(iter_lat, ends[u]);
                try cost_sum.addUnits(d);
            }

            for (0..n) |u| {
                for (u + 1..n) |v| {
                    if (self.lanes[u] == self.lanes[v] and moduloIntervalsOverlap(offsets[u], durs[u], offsets[v], durs[v], ii)) {
                        return;
                    }
                }
            }

            var order_arr: [max_vertices]u32 = undefined;
            if (!computeCanonicalOrder(n, &starts, &durs, self.edges[0..self.edge_len], &self.topo, &order_arr)) {
                return;
            }

            var mb_buf: [max_edges]MBarrierChannelWitness = undefined;
            var mb_len: usize = 0;
            for (self.edges[0..self.edge_len], 0..) |e, ei| {
                const p: usize = e.producer;
                const c: usize = e.consumer;
                const delay = try addTime(self.xfer_tbl[ei][self.lanes[p]][self.lanes[c]], e.extra_units);
                try cost_sum.addUnits(delay);
                const full_arrive = try addTime(ends[p], delay);
                const full_wait = try addTime(starts[c], try mulTimeU64(ii, e.distance));
                if (full_wait < full_arrive) return;
                const R = self.cur_ring_slots[p];
                const empty_arrive = try addTime(full_wait, durs[c]);
                const empty_wait = try addTime(starts[p], try mulTimeU64(ii, R));
                const needs_mb = edgeNeedsMBarrier(e, self.lanes[p], self.lanes[c], self.config);
                if (edgeNeedsSlotCheck(self.models[p], needs_mb)) {
                    if (empty_wait < empty_arrive) return;
                }
                if (needs_mb) {
                    mb_buf[mb_len] = .{
                        .producer = e.producer,
                        .consumer = e.consumer,
                        .distance = e.distance,
                        .ring_slots = R,
                        .initial_empty_tokens = R,
                        .full_arrive_time = full_arrive,
                        .full_wait_time = full_wait,
                        .empty_arrive_time = empty_arrive,
                        .empty_wait_time = empty_wait,
                        .init_phase = 0,
                        .next_wrap_phase = 1,
                    };
                    mb_len += 1;
                }
            }

            const prologue_iters: u64 = @min(@as(u64, S - 1), N - 1);
            const steady_iters: u64 = if (N >= S) N - S else 0;
            const prologue_units = mulTimeU64(ii, prologue_iters) catch {
                self.pruned_budget += 1;
                return;
            };
            const steady_units = mulTimeU64(ii, steady_iters) catch {
                self.pruned_budget += 1;
                return;
            };
            const ps_units = addTime(prologue_units, steady_units) catch {
                self.pruned_budget += 1;
                return;
            };
            const total_units = addTime(ps_units, iter_lat) catch {
                self.pruned_budget += 1;
                return;
            };

            if (self.latency_budget_units) |lb| {
                if (total_units > lb) {
                    self.pruned_budget += 1;
                    return;
                }
            }

            const iter_lat_f64 = pipelineTimeFloat(iter_lat) catch {
                self.pruned_budget += 1;
                return;
            };
            const prologue_f64 = pipelineTimeFloat(prologue_units) catch {
                self.pruned_budget += 1;
                return;
            };
            const steady_f64 = pipelineTimeFloat(steady_units) catch {
                self.pruned_budget += 1;
                return;
            };
            const total_f64 = pipelineTimeFloat(total_units) catch {
                self.pruned_budget += 1;
                return;
            };
            const cost_f64 = cost_sum.finish() catch {
                self.pruned_budget += 1;
                return;
            };

            const metrics = PipelineScheduleMetrics{
                .ii = self.cur_II_f64,
                .iter_latency = iter_lat_f64,
                .prologue_latency = prologue_f64,
                .steady_state_latency = steady_f64,
                .epilogue_latency = iter_lat_f64,
                .total_latency = total_f64,
                .cost = cost_f64,
                .stage_buffer_bytes = self.cur_sbuf_bytes,
                .lane_scratch_bytes = cur_scr,
                .stage_memory_bytes = cur_mem,
                .peak_regs = cur_regs,
                .mbarrier_slots = cur_mbar,
                .sync_events = cur_sync,
                .num_stages = S,
                .num_iterations = N,
            };

            for (self.points.items) |q| {
                if (pipelineDominatesOrWinsTie(self.config.objectives, q.metrics, metrics)) {
                    self.pruned_dominated += 1;
                    return;
                }
            }

            const witness = blk: {
                var src = try cloneDag(L, self.a, self.dag);
                errdefer src.deinit(self.a);
                const lanes_s = try self.a.dupe(u8, self.lanes[0..n]);
                errdefer self.a.free(lanes_s);
                const stages_s = try self.a.dupe(u8, self.stages[0..n]);
                errdefer self.a.free(stages_s);
                const offsets_s = try self.a.dupe(Time, offsets[0..n]);
                errdefer self.a.free(offsets_s);
                const starts_s = try self.a.dupe(Time, starts[0..n]);
                errdefer self.a.free(starts_s);
                const ends_s = try self.a.dupe(Time, ends[0..n]);
                errdefer self.a.free(ends_s);
                const order_s = try self.a.dupe(u32, order_arr[0..n]);
                errdefer self.a.free(order_s);
                const ring_s = try self.a.dupe(u8, self.cur_ring_slots[0..n]);
                errdefer self.a.free(ring_s);
                const mb_s = try self.a.dupe(MBarrierChannelWitness, mb_buf[0..mb_len]);
                errdefer self.a.free(mb_s);

                break :blk PipelineScheduleWitness(L){
                    .source = src,
                    .num_stages = S,
                    .ii_units = ii,
                    .lanes = lanes_s,
                    .stages = stages_s,
                    .offsets = offsets_s,
                    .starts = starts_s,
                    .ends = ends_s,
                    .order = order_s,
                    .ring_slots = ring_s,
                    .mbarriers = mb_s,
                    .metrics = metrics,
                    .witness_validated = true,
                };
            };
            try self.insertWitness(witness);
        }

        fn permuteLaneOrders(
            self: *Self,
            lane_idx: usize,
            lane_tasks: *[8][max_vertices]u8,
            lane_counts: *const [8]u8,
            cur_diff: *[2 * max_edges + 2 * max_vertices]DiffEdge,
            cur_diff_len: usize,
            cur_mem: u64,
            cur_scr: u64,
            cur_regs: u32,
            cur_mbar: u32,
            cur_sync: u32,
        ) PipelineError!void {
            if (self.global_hit_limit or self.cur_plan_hit_limit) return;

            var l = lane_idx;
            while (l < self.m and lane_counts[l] <= 1) : (l += 1) {}

            if (l >= self.m) {
                if (!self.chargeState()) return;
                self.bf_solves += 1;
                var offsets: [max_vertices]Time = undefined;
                if (!solveDifferenceConstraints(self.n, self.cur_II, cur_diff[0..cur_diff_len], &offsets)) {
                    return;
                }
                try self.buildWitnessAndInsert(&offsets, cur_mem, cur_scr, cur_regs, cur_mbar, cur_sync);
                return;
            }

            const k: usize = lane_counts[l];
            try self.permuteSingleLane(
                l,
                0,
                k,
                lane_tasks,
                lane_counts,
                cur_diff,
                cur_diff_len,
                cur_mem,
                cur_scr,
                cur_regs,
                cur_mbar,
                cur_sync,
            );
        }

        fn permuteSingleLane(
            self: *Self,
            l: usize,
            pos: usize,
            k: usize,
            lane_tasks: *[8][max_vertices]u8,
            lane_counts: *const [8]u8,
            cur_diff: *[2 * max_edges + 2 * max_vertices]DiffEdge,
            cur_diff_len: usize,
            cur_mem: u64,
            cur_scr: u64,
            cur_regs: u32,
            cur_mbar: u32,
            cur_sync: u32,
        ) PipelineError!void {
            if (self.global_hit_limit or self.cur_plan_hit_limit) return;
            if (pos == k) {
                const ii_s: SignedTime = @intCast(self.cur_II);
                var len = cur_diff_len;
                for (0..k - 1) |i| {
                    const u = lane_tasks[l][i];
                    const v = lane_tasks[l][i + 1];
                    const du: SignedTime = @intCast(self.dur_tbl[u][l]);
                    cur_diff[len] = .{ .from = u, .to = v, .weight = du };
                    len += 1;
                }
                const last = lane_tasks[l][k - 1];
                const first = lane_tasks[l][0];
                const dlast: SignedTime = @intCast(self.dur_tbl[last][l]);
                cur_diff[len] = .{ .from = last, .to = first, .weight = dlast - ii_s };
                len += 1;

                var next_l = l + 1;
                while (next_l < self.m and lane_counts[next_l] <= 1) : (next_l += 1) {}
                if (next_l < self.m) {
                    var check_t: [max_vertices]Time = undefined;
                    self.bf_solves += 1;
                    if (!solveDifferenceConstraints(self.n, self.cur_II, cur_diff[0..len], &check_t)) {
                        return;
                    }
                }

                try self.permuteLaneOrders(
                    l + 1,
                    lane_tasks,
                    lane_counts,
                    cur_diff,
                    len,
                    cur_mem,
                    cur_scr,
                    cur_regs,
                    cur_mbar,
                    cur_sync,
                );
                return;
            }

            var i: usize = pos;
            while (i < k) : (i += 1) {
                std.mem.swap(u8, &lane_tasks[l][pos], &lane_tasks[l][i]);
                try self.permuteSingleLane(
                    l,
                    pos + 1,
                    k,
                    lane_tasks,
                    lane_counts,
                    cur_diff,
                    cur_diff_len,
                    cur_mem,
                    cur_scr,
                    cur_regs,
                    cur_mbar,
                    cur_sync,
                );
                std.mem.swap(u8, &lane_tasks[l][pos], &lane_tasks[l][i]);
                if (self.global_hit_limit or self.cur_plan_hit_limit) return;
            }
        }

        fn evaluateCompleteAssignment(
            self: *Self,
            cur_mem: u64,
            cur_scr: u64,
            cur_regs: u32,
            cur_mbar: u32,
            cur_sync: u32,
        ) PipelineError!void {
            const n = self.n;
            const ii = self.cur_II;
            const ii_s: SignedTime = @intCast(ii);

            var min_st: u8 = self.cur_S;
            for (0..n) |u| min_st = @min(min_st, self.stages[u]);
            if (min_st > 0) return;

            var base_diff: [2 * max_edges + 2 * max_vertices]DiffEdge = undefined;
            var dlen: usize = 0;

            for (self.edges[0..self.edge_len], 0..) |e, ei| {
                const p: usize = e.producer;
                const c: usize = e.consumer;
                const lp = self.lanes[p];
                const lc = self.lanes[c];
                const lat_u = try addTime(self.dur_tbl[p][lp], try addTime(self.xfer_tbl[ei][lp][lc], e.extra_units));
                const stage_delta: SignedTime = @as(SignedTime, self.stages[c]) + @as(SignedTime, e.distance) - @as(SignedTime, self.stages[p]);
                const dep_w: SignedTime = @as(SignedTime, @intCast(lat_u)) - stage_delta * ii_s;
                base_diff[dlen] = .{ .from = @intCast(p), .to = @intCast(c), .weight = dep_w };
                dlen += 1;

                const needs_mb = edgeNeedsMBarrier(e, lp, lc, self.config);
                if (edgeNeedsSlotCheck(self.models[p], needs_mb)) {
                    const R: SignedTime = self.cur_ring_slots[p];
                    const dur_c: SignedTime = @intCast(self.dur_tbl[c][lc]);
                    const slot_delta: SignedTime = @as(SignedTime, self.stages[p]) + R - @as(SignedTime, self.stages[c]) - @as(SignedTime, e.distance);
                    const slot_w: SignedTime = dur_c - slot_delta * ii_s;
                    base_diff[dlen] = .{ .from = @intCast(c), .to = @intCast(p), .weight = slot_w };
                    dlen += 1;
                }
            }

            var relaxed_t: [max_vertices]Time = undefined;
            self.bf_solves += 1;
            if (!solveDifferenceConstraints(n, ii, base_diff[0..dlen], &relaxed_t)) {
                return;
            }

            var lb_iter: Time = 0;
            for (0..n) |u| {
                const end_u = try addTime(try addTime(try mulTimeU64(ii, self.stages[u]), relaxed_t[u]), self.dur_tbl[u][self.lanes[u]]);
                lb_iter = @max(lb_iter, end_u);
            }
            const lb_base = mulTimeU64(ii, self.config.num_iterations - 1) catch {
                self.pruned_budget += 1;
                return;
            };
            const lb_total_units = addTime(lb_base, lb_iter) catch {
                self.pruned_budget += 1;
                return;
            };
            if (self.latency_budget_units) |lb| {
                if (lb_total_units > lb) {
                    self.pruned_budget += 1;
                    return;
                }
            }
            const lb_total_f64 = pipelineTimeFloat(lb_total_units) catch {
                self.pruned_budget += 1;
                return;
            };
            if (self.isStrictlyDominated(self.cur_II_f64, lb_total_f64, cur_mem, cur_mbar)) {
                self.pruned_dominated += 1;
                return;
            }

            var lane_tasks: [8][max_vertices]u8 = undefined;
            var lane_counts: [8]u8 = @splat(0);
            var lane_has_pos: [8]bool = @splat(false);
            for (0..n) |u| {
                const l = self.lanes[u];
                if (self.dur_tbl[u][l] > 0) lane_has_pos[l] = true;
            }
            for (0..n) |u| {
                const l = self.lanes[u];
                if (lane_has_pos[l]) {
                    lane_tasks[l][lane_counts[l]] = @intCast(u);
                    lane_counts[l] += 1;
                }
            }

            var any_multi = false;
            for (0..self.m) |l| if (lane_counts[l] >= 2) {
                any_multi = true;
                break;
            };
            if (!any_multi) {
                try self.buildWitnessAndInsert(&relaxed_t, cur_mem, cur_scr, cur_regs, cur_mbar, cur_sync);
                return;
            }

            try self.permuteLaneOrders(
                0,
                &lane_tasks,
                &lane_counts,
                &base_diff,
                dlen,
                cur_mem,
                cur_scr,
                cur_regs,
                cur_mbar,
                cur_sync,
            );
        }

        fn dfsAssign(
            self: *Self,
            depth: usize,
            lane_scr: [8]u64,
            lane_sreg: [8]u32,
            cur_mbar: u32,
            cur_sync: u32,
        ) PipelineError!void {
            if (self.global_hit_limit or self.cur_plan_hit_limit) return;
            if (!self.chargeState()) return;

            if (depth == self.n) {
                var scr: u64 = 0;
                var sreg: u64 = 0;
                for (0..self.m) |l| {
                    const nx = @addWithOverflow(scr, lane_scr[l]);
                    if (nx[1] != 0) return error.InvalidMemoryModel;
                    scr = nx[0];
                    sreg += lane_sreg[l];
                }
                const mem_sum = @addWithOverflow(self.cur_sbuf_bytes, scr);
                if (mem_sum[1] != 0) return error.InvalidMemoryModel;
                const regs = self.cur_sregs + sreg;
                if (mem_sum[0] > self.config.memory_budget or regs > self.config.register_budget or regs > std.math.maxInt(u32)) {
                    self.pruned_budget += 1;
                    return;
                }
                try self.evaluateCompleteAssignment(mem_sum[0], scr, @intCast(regs), cur_mbar, cur_sync);
                return;
            }

            const u: usize = self.topo[depth];
            const md = self.models[u];
            const ii = self.cur_II;
            const S = self.cur_S;

            for (0..self.m) |l_idx| {
                const l: u8 = @intCast(l_idx);
                if ((md.hw.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l)))) == 0) continue;
                const d = self.dur_tbl[u][l];
                const new_load = try addTime(self.lane_load[l], d);
                if (new_load > ii) continue;

                var next_scr = lane_scr;
                var next_sreg = lane_sreg;
                next_scr[l] = @max(next_scr[l], md.hw.scr_bytes);
                next_sreg[l] = @max(next_sreg[l], md.hw.scr_regs);

                var scr_sum: u64 = 0;
                var sreg_sum: u64 = 0;
                var overflow_mem = false;
                for (0..self.m) |ll| {
                    const nx = @addWithOverflow(scr_sum, next_scr[ll]);
                    if (nx[1] != 0) {
                        overflow_mem = true;
                        break;
                    }
                    scr_sum = nx[0];
                    sreg_sum += next_sreg[ll];
                }
                if (overflow_mem) continue;
                const mem_lb_res = @addWithOverflow(self.cur_sbuf_bytes, scr_sum);
                if (mem_lb_res[1] != 0 or mem_lb_res[0] > self.config.memory_budget) {
                    self.pruned_budget += 1;
                    continue;
                }
                if (self.cur_sregs + sreg_sum > self.config.register_budget or self.cur_sregs + sreg_sum > std.math.maxInt(u32)) {
                    self.pruned_budget += 1;
                    continue;
                }

                var next_mbar = cur_mbar;
                var next_sync = cur_sync;
                var st_lo: i32 = 0;
                var st_hi: i32 = @as(i32, S) - 1;
                var feasible = true;

                for (self.edges[0..self.edge_len], 0..) |e, ei| {
                    if (e.producer == u and e.consumer == u) {
                        const lat_self = try addTime(d, e.extra_units);
                        if (lat_self > try mulTimeU64(ii, e.distance)) {
                            feasible = false;
                            break;
                        }
                        const needs_mb = edgeNeedsMBarrier(e, l, l, self.config);
                        if (needs_mb) next_mbar += self.cur_ring_slots[u];
                        if (edgeNeedsSlotCheck(md, needs_mb)) {
                            const R = self.cur_ring_slots[u];
                            if (try addTime(try mulTimeU64(ii, e.distance), d) > try mulTimeU64(ii, R)) {
                                feasible = false;
                                break;
                            }
                        }
                    } else if (e.consumer == u and self.assigned[e.producer]) {
                        const p: usize = e.producer;
                        const lp = self.lanes[p];
                        const needs_mb = edgeNeedsMBarrier(e, lp, l, self.config);
                        if (needs_mb) next_mbar += self.cur_ring_slots[p];
                        if (self.config.transfers.active() and lp != l) next_sync += 1;

                        const lat_p = try addTime(self.dur_tbl[p][lp], try addTime(self.xfer_tbl[ei][lp][l], e.extra_units));
                        const lo_s: SignedTime = @as(SignedTime, self.stages[p]) + @as(SignedTime, @intCast(lat_p / ii)) - @as(SignedTime, e.distance);
                        if (lo_s > @as(SignedTime, st_hi)) {
                            feasible = false;
                            break;
                        }
                        if (lo_s > @as(SignedTime, st_lo)) st_lo = @intCast(lo_s);
                        if (edgeNeedsSlotCheck(self.models[p], needs_mb)) {
                            const hi_s: SignedTime = @as(SignedTime, self.stages[p]) + @as(SignedTime, self.cur_ring_slots[p]) - @as(SignedTime, @intCast(d / ii)) - @as(SignedTime, e.distance);
                            if (hi_s < @as(SignedTime, st_lo)) {
                                feasible = false;
                                break;
                            }
                            if (hi_s < @as(SignedTime, st_hi)) st_hi = @intCast(hi_s);
                        }
                    } else if (e.producer == u and self.assigned[e.consumer]) {
                        const c: usize = e.consumer;
                        const lc = self.lanes[c];
                        const needs_mb = edgeNeedsMBarrier(e, l, lc, self.config);
                        if (needs_mb) next_mbar += self.cur_ring_slots[u];
                        if (self.config.transfers.active() and l != lc) next_sync += 1;

                        const lat_u = try addTime(d, try addTime(self.xfer_tbl[ei][l][lc], e.extra_units));
                        const hi_s: SignedTime = @as(SignedTime, self.stages[c]) + @as(SignedTime, e.distance) - @as(SignedTime, @intCast(lat_u / ii));
                        if (hi_s < @as(SignedTime, st_lo)) {
                            feasible = false;
                            break;
                        }
                        if (hi_s < @as(SignedTime, st_hi)) st_hi = @intCast(hi_s);
                        if (edgeNeedsSlotCheck(md, needs_mb)) {
                            const lo_s: SignedTime = @as(SignedTime, self.stages[c]) + @as(SignedTime, e.distance) + @as(SignedTime, @intCast(self.dur_tbl[c][lc] / ii)) - @as(SignedTime, self.cur_ring_slots[u]);
                            if (lo_s > @as(SignedTime, st_hi)) {
                                feasible = false;
                                break;
                            }
                            if (lo_s > @as(SignedTime, st_lo)) st_lo = @intCast(lo_s);
                        }
                    }
                }
                if (!feasible or st_lo > st_hi) continue;
                if (self.config.max_mbarriers) |cap| {
                    if (next_mbar > cap) {
                        self.pruned_budget += 1;
                        continue;
                    }
                }
                if (self.config.transfers.max_sync_events) |cap| {
                    if (next_sync > cap) {
                        self.pruned_budget += 1;
                        continue;
                    }
                }

                const lb_base = mulTimeU64(ii, self.config.num_iterations - 1) catch {
                    self.pruned_budget += 1;
                    continue;
                };
                const lb_total_units = addTime(lb_base, self.iter_lat_lb) catch {
                    self.pruned_budget += 1;
                    continue;
                };
                if (self.latency_budget_units) |lb| {
                    if (lb_total_units > lb) {
                        self.pruned_budget += 1;
                        continue;
                    }
                }
                const lb_total_f64 = pipelineTimeFloat(lb_total_units) catch {
                    self.pruned_budget += 1;
                    continue;
                };
                if (self.isStrictlyDominated(self.cur_II_f64, lb_total_f64, mem_lb_res[0], next_mbar)) {
                    self.pruned_dominated += 1;
                    continue;
                }

                self.lanes[u] = l;
                self.assigned[u] = true;
                self.lane_load[l] = new_load;

                var st: i32 = st_lo;
                while (st <= st_hi) : (st += 1) {
                    self.stages[u] = @intCast(st);
                    try self.dfsAssign(depth + 1, next_scr, next_sreg, next_mbar, next_sync);
                    if (self.global_hit_limit or self.cur_plan_hit_limit) break;
                }

                self.assigned[u] = false;
                self.lane_load[l] -= d;
                if (self.global_hit_limit or self.cur_plan_hit_limit) return;
            }
        }
    };
}

/// Exact bounded Pareto Branch-and-Bound for multi-stage asynchronous software-pipelined
/// producer-consumer schedules (`S = 1..8`, `M = 1..8`, exact `u2560` RNE superaccumulator,
/// double/triple-buffered stage memory, mbarrier token/phase conservation, `d >= 0` loop-carried deps).
pub fn extractPipelineParetoOptimal(
    comptime L: type,
    comptime CF: type,
    a: A,
    dag: *const lang.DagExpr(L),
    cf: *const CF,
    config: PipelineScheduleConfig,
) PipelineError!PipelineParetoResult(L) {
    try config.validate();
    const n = dag.nodes.items.len;
    if (n == 0 or n > config.max_vertices or n > max_vertices) return error.GraphTooLarge;

    var runner = PipelineRunner(L, CF){
        .a = a,
        .dag = dag,
        .cf = cf,
        .config = config,
        .n = n,
        .m = config.num_lanes,
        .models = undefined,
        .edges = undefined,
        .edge_len = 0,
        .topo = undefined,
        .iter_lat_lb = 0,
        .latency_budget_units = if (config.latency_budget) |lb| try pipelineTimeUnits(lb) else null,
        .dur_tbl = @splat(@splat(0)),
        .xfer_tbl = @splat(@splat(@splat(0))),
    };
    defer runner.deinit();

    runner.edge_len = try buildEdgesAndTopo(L, dag, config, &runner.edges, &runner.topo);
    try readPipelineNodeModels(L, CF, dag, cf, config, &runner.models);

    for (0..n) |u| {
        for (0..runner.m) |l| {
            if ((runner.models[u].hw.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l)))) != 0) {
                runner.dur_tbl[u][l] = try pipelineTimeUnits(runner.models[u].hw.onLane(@intCast(l)));
            }
        }
    }
    for (runner.edges[0..runner.edge_len], 0..) |e, ei| {
        for (0..runner.m) |lp| for (0..runner.m) |lc| {
            runner.xfer_tbl[ei][lp][lc] = try pipelineTimeUnits(try config.transfers.transferLatency(@intCast(lp), @intCast(lc), runner.models[e.producer].hw.out_bytes));
        };
    }

    runner.iter_lat_lb = try computeIterLatencyLowerBound(n, runner.m, &runner.models, runner.edges[0..runner.edge_len], &runner.topo);

    const base_lb = try computeStageLowerBounds(n, runner.m, config.min_stages, &runner.models, runner.edges[0..runner.edge_len], config);
    const candidate_iis = try collectCandidateIIs(a, n, runner.m, &runner.models, runner.edges[0..runner.edge_len], config, base_lb.res_mii, 0);
    defer a.free(candidate_iis);

    var S: u8 = config.min_stages;
    while (S <= config.max_stages) : (S += 1) {
        if (runner.global_hit_limit) break;

        const slb = try computeStageLowerBounds(n, runner.m, S, &runner.models, runner.edges[0..runner.edge_len], config);
        if (slb.lb_mem > config.memory_budget or slb.lb_regs > config.register_budget or slb.lb_regs > std.math.maxInt(u32)) {
            runner.pruned_budget += 1;
            continue;
        }
        if (config.max_mbarriers) |cap| {
            if (slb.lb_mbar > cap) {
                runner.pruned_budget += 1;
                continue;
            }
        }

        var sbuf: u64 = 0;
        var sregs: u64 = 0;
        for (0..n) |u| {
            const R = nodeRingSlots(runner.models[u], S);
            runner.cur_ring_slots[u] = R;
            sbuf += @as(u64, R) * runner.models[u].hw.out_bytes;
            sregs += @as(u64, R) * @as(u64, runner.models[u].hw.out_regs);
        }
        runner.cur_S = S;
        runner.cur_sbuf_bytes = sbuf;
        runner.cur_sregs = sregs;

        for (candidate_iis) |ii| {
            if (runner.global_hit_limit) break;
            if (ii < slb.res_mii) continue;

            const ii_f64 = pipelineTimeFloat(ii) catch {
                runner.pruned_budget += 1;
                continue;
            };
            const lb_base = mulTimeU64(ii, config.num_iterations - 1) catch {
                runner.pruned_budget += 1;
                if (config.num_iterations > 1) break;
                continue;
            };
            const lb_total_units = addTime(lb_base, runner.iter_lat_lb) catch {
                runner.pruned_budget += 1;
                if (config.num_iterations > 1) break;
                continue;
            };
            if (runner.latency_budget_units) |lb| {
                if (lb_total_units > lb) {
                    runner.pruned_budget += 1;
                    if (config.num_iterations > 1) break;
                    continue;
                }
            }
            const lb_total_f64 = pipelineTimeFloat(lb_total_units) catch {
                runner.pruned_budget += 1;
                if (config.num_iterations > 1) break;
                continue;
            };
            if (runner.isStrictlyDominated(ii_f64, lb_total_f64, slb.lb_mem, slb.lb_mbar)) {
                runner.pruned_dominated += 1;
                continue;
            }

            if (config.max_expansions != 0 and runner.expansions >= config.max_expansions) {
                runner.hit_limit = true;
                runner.global_hit_limit = true;
                break;
            }

            runner.expansions += 1;
            runner.plan_states = 0;
            runner.cur_plan_hit_limit = false;
            runner.cur_II = ii;
            runner.cur_II_f64 = ii_f64;
            runner.assigned = @splat(false);
            runner.lane_load = @splat(0);

            const zero_scr: [8]u64 = @splat(0);
            const zero_sreg: [8]u32 = @splat(0);
            try runner.dfsAssign(0, zero_scr, zero_sreg, 0, 0);
        }
    }

    runner.sort();

    // Verbatim conservative `is_exact` / `search_complete` contract (matching G34-G39):
    // ANY positive `max_plan_states` or `max_total_states` clears `is_exact` & `search_complete`
    // even if not hit!
    const exact = !runner.hit_limit and
        !runner.frontier_truncated and
        !runner.precision and
        config.max_plan_states == 0 and
        config.max_total_states == 0;

    return .{
        .points = try runner.points.toOwnedSlice(a),
        .is_exact = exact,
        .search_complete = exact,
        .hit_limit = runner.hit_limit,
        .plan_hit_limit = runner.any_plan_hit_limit,
        .global_hit_limit = runner.global_hit_limit,
        .frontier_truncated = runner.frontier_truncated,
        .precision_fallback = runner.precision,
        .expansions_evaluated = runner.expansions,
        .search_states = runner.states,
        .bf_solves = runner.bf_solves,
        .pruned_budget = runner.pruned_budget,
        .pruned_dominated = runner.pruned_dominated,
    };
}

/// Exact software-pipelined schedule synthesis for an ALREADY-SCHEDULED multi-lane DAG
/// `(starts, ends, lanes, order)` (`Time = u2560`; convert from G35-G39 `u2176` via `fromHwTime`).
/// Preserves the fixed single-iteration `(lanes, starts, ends)` timeline while searching all
/// feasible `(S, II)` stage counts and initiation intervals (`stage[u] = starts[u] / II`,
/// `offset[u] = starts[u] % II`), verifying every returned witness via `verifyPipelineScheduleStrict`.
pub fn extractPipelineForSchedule(
    comptime L: type,
    comptime CF: type,
    a: A,
    dag: *const lang.DagExpr(L),
    cf: *const CF,
    starts: []const Time,
    ends: []const Time,
    lanes: []const u8,
    order: []const u32,
    config: PipelineScheduleConfig,
) PipelineError!PipelineParetoResult(L) {
    try config.validate();
    const n = dag.nodes.items.len;
    if (n == 0 or n > config.max_vertices or n > max_vertices) return error.GraphTooLarge;
    if (starts.len != n or ends.len != n or lanes.len != n or order.len != n) return error.InvalidSchedule;

    var edges: [max_edges]ConsolidatedEdge = undefined;
    var topo: [max_vertices]u32 = undefined;
    const edge_len = try buildEdgesAndTopo(L, dag, config, &edges, &topo);

    var models: [max_vertices]PipelineNodeModel = undefined;
    try readPipelineNodeModels(L, CF, dag, cf, config, &models);

    var seen: [max_vertices]bool = @splat(false);
    var rank: [max_vertices]u32 = undefined;
    var prev_start: Time = 0;
    var positives = false;
    for (order, 0..) |u, pos| {
        if (u >= n or seen[u]) return error.InvalidSchedule;
        seen[u] = true;
        rank[u] = @intCast(pos);
        if (pos > 0 and starts[u] < prev_start) return error.InvalidSchedule;
        if (starts[u] != prev_start) positives = false;
        const zero = ends[u] == starts[u];
        if (zero and positives) return error.InvalidSchedule;
        if (!zero) positives = true;
        prev_start = starts[u];
    }

    var durs: [max_vertices]Time = undefined;
    var lane_max_scr: [8]u64 = @splat(0);
    var lane_max_sreg: [8]u32 = @splat(0);
    var lane_load: [8]Time = @splat(0);
    var iter_lat: Time = 0;
    var cost_sum = PipelineExactSum{};

    for (0..n) |u| {
        const md = models[u];
        const l = lanes[u];
        if (l >= config.num_lanes or (md.hw.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l)))) == 0) {
            return error.StreamMaskViolation;
        }
        const d = try pipelineTimeUnits(md.hw.onLane(l));
        if (ends[u] != try addTime(starts[u], d)) return error.InvalidSchedule;
        durs[u] = d;
        lane_load[l] = try addTime(lane_load[l], d);
        lane_max_scr[l] = @max(lane_max_scr[l], md.hw.scr_bytes);
        lane_max_sreg[l] = @max(lane_max_sreg[l], md.hw.scr_regs);
        iter_lat = @max(iter_lat, ends[u]);
        try cost_sum.addUnits(d);
    }

    for (0..n) |u| {
        for (u + 1..n) |v| {
            if (lanes[u] == lanes[v]) {
                if (durs[u] > 0 and durs[v] > 0 and starts[u] < ends[v] and starts[v] < ends[u]) {
                    return error.StreamOverlapViolation;
                }
                if (durs[u] == 0 and durs[v] > 0 and starts[u] > starts[v] and starts[u] < ends[v]) {
                    return error.StreamOverlapViolation;
                }
                if (durs[v] == 0 and durs[u] > 0 and starts[v] > starts[u] and starts[v] < ends[u]) {
                    return error.StreamOverlapViolation;
                }
            }
        }
    }

    var sync_events: u32 = 0;
    var edge_delays: [max_edges]Time = undefined;
    for (edges[0..edge_len], 0..) |e, ei| {
        const p: usize = e.producer;
        const c: usize = e.consumer;
        const xfer = try pipelineTimeUnits(try config.transfers.transferLatency(lanes[p], lanes[c], models[p].hw.out_bytes));
        const delay = try addTime(xfer, e.extra_units);
        edge_delays[ei] = delay;
        try cost_sum.addUnits(delay);
        if (config.transfers.active() and lanes[p] != lanes[c]) sync_events += 1;
        if (e.distance == 0) {
            const ready = try addTime(ends[p], delay);
            if (starts[c] < ready) return error.DependencyViolation;
            if (starts[c] == ready and durs[p] == 0 and delay == 0 and rank[p] >= rank[c]) {
                return error.DependencyViolation;
            }
        }
    }

    var res_mii: Time = 0;
    var lane_scr_total: u64 = 0;
    var lane_sreg_total: u64 = 0;
    for (0..config.num_lanes) |l| {
        res_mii = @max(res_mii, lane_load[l]);
        const nx = @addWithOverflow(lane_scr_total, lane_max_scr[l]);
        if (nx[1] != 0) return error.InvalidMemoryModel;
        lane_scr_total = nx[0];
        lane_sreg_total += lane_max_sreg[l];
    }

    // Validate finite `f64` representability of caller-supplied `iter_lat` (and `cost`) BEFORE
    // computing candidate II bounds so extreme `u2560` inputs fail cleanly with `error.InvalidCost`!
    const iter_lat_f64 = try pipelineTimeFloat(iter_lat);
    const cost_f64 = try cost_sum.finish();

    var max_start: Time = 0;
    for (0..n) |u| max_start = @max(max_start, starts[u]);
    // Exact safe upper bound when `max_ii == null`: guarantees `S = 1` covers `starts[u] / II == 0`,
    // modulo lane non-overlap (`II >= iter_lat`), and every `d >= 1` recurrence & slot-aliasing bound!
    var fixed_min_upper: Time = @max(iter_lat, try addTime(max_start, 1));
    for (edges[0..edge_len], 0..) |e, ei| {
        if (e.distance > 0) {
            const ready = try addTime(ends[e.producer], edge_delays[ei]);
            if (ready > starts[e.consumer]) {
                const gap = ready - starts[e.consumer];
                const need = ceilDivTime(gap, e.distance);
                fixed_min_upper = @max(fixed_min_upper, need);
            }
        }
    }
    const lat_budget_units: ?Time = if (config.latency_budget) |lb| try pipelineTimeUnits(lb) else null;

    const candidate_iis = try collectCandidateIIs(a, n, config.num_lanes, &models, edges[0..edge_len], config, res_mii, fixed_min_upper);
    defer a.free(candidate_iis);

    var points: std.ArrayList(PipelineScheduleWitness(L)) = .empty;
    errdefer {
        for (points.items) |*p| p.deinit(a);
        points.deinit(a);
    }

    var hit_limit = false;
    var global_hit_limit = false;
    var frontier_truncated = false;
    var expansions: usize = 0;
    var states: usize = 0;
    var pruned_budget: usize = 0;
    var pruned_dominated: usize = 0;

    if (config.transfers.max_sync_events) |cap| {
        if (sync_events > cap) {
            const exact = config.max_plan_states == 0 and config.max_total_states == 0;
            return .{
                .points = try points.toOwnedSlice(a),
                .is_exact = exact,
                .search_complete = exact,
                .pruned_budget = 1,
            };
        }
    }

    const N = config.num_iterations;

    var S: u8 = config.min_stages;
    while (S <= config.max_stages) : (S += 1) {
        if (global_hit_limit) break;

        var sbuf: u64 = 0;
        var sregs: u64 = 0;
        var rslots: [max_vertices]u8 = undefined;
        var mem_ovf = false;
        for (0..n) |u| {
            const R = nodeRingSlots(models[u], S);
            rslots[u] = R;
            const bu = @mulWithOverflow(@as(u64, R), models[u].hw.out_bytes);
            if (bu[1] != 0) {
                mem_ovf = true;
                break;
            }
            const sn = @addWithOverflow(sbuf, bu[0]);
            if (sn[1] != 0) {
                mem_ovf = true;
                break;
            }
            sbuf = sn[0];
            sregs += @as(u64, R) * @as(u64, models[u].hw.out_regs);
        }
        if (mem_ovf) continue;
        const mem_res = @addWithOverflow(sbuf, lane_scr_total);
        if (mem_res[1] != 0 or mem_res[0] > config.memory_budget) {
            pruned_budget += 1;
            continue;
        }
        const total_regs = sregs + lane_sreg_total;
        if (total_regs > config.register_budget or total_regs > std.math.maxInt(u32)) {
            pruned_budget += 1;
            continue;
        }

        var mbar_slots: u32 = 0;
        for (edges[0..edge_len]) |e| {
            if (edgeNeedsMBarrier(e, lanes[e.producer], lanes[e.consumer], config)) {
                mbar_slots += rslots[e.producer];
            }
        }
        if (config.max_mbarriers) |cap| {
            if (mbar_slots > cap) {
                pruned_budget += 1;
                continue;
            }
        }

        for (candidate_iis) |ii| {
            if (global_hit_limit) break;
            if (ii < res_mii) continue;

            if (config.max_expansions != 0 and expansions >= config.max_expansions) {
                hit_limit = true;
                global_hit_limit = true;
                break;
            }
            if (config.max_total_states != 0 and states >= config.max_total_states) {
                hit_limit = true;
                global_hit_limit = true;
                break;
            }
            expansions += 1;
            states += 1;

            var stages_arr: [max_vertices]u8 = undefined;
            var offsets_arr: [max_vertices]Time = undefined;
            var ok = true;
            for (0..n) |u| {
                const st_wide = starts[u] / ii;
                if (st_wide >= S or durs[u] > ii) {
                    ok = false;
                    break;
                }
                stages_arr[u] = @intCast(st_wide);
                offsets_arr[u] = starts[u] % ii;
            }
            if (!ok) continue;

            for (0..n) |u| {
                for (u + 1..n) |v| {
                    if (lanes[u] == lanes[v] and moduloIntervalsOverlap(offsets_arr[u], durs[u], offsets_arr[v], durs[v], ii)) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
            }
            if (!ok) continue;

            var mb_buf: [max_edges]MBarrierChannelWitness = undefined;
            var mb_len: usize = 0;
            for (edges[0..edge_len], 0..) |e, ei| {
                const p: usize = e.producer;
                const c: usize = e.consumer;
                const full_arrive = try addTime(ends[p], edge_delays[ei]);
                const full_wait = try addTime(starts[c], try mulTimeU64(ii, e.distance));
                if (full_wait < full_arrive) {
                    ok = false;
                    break;
                }
                const R = rslots[p];
                const empty_arrive = try addTime(full_wait, durs[c]);
                const empty_wait = try addTime(starts[p], try mulTimeU64(ii, R));
                const needs_mb = edgeNeedsMBarrier(e, lanes[p], lanes[c], config);
                if (edgeNeedsSlotCheck(models[p], needs_mb)) {
                    if (empty_wait < empty_arrive) {
                        ok = false;
                        break;
                    }
                }
                if (needs_mb) {
                    mb_buf[mb_len] = .{
                        .producer = e.producer,
                        .consumer = e.consumer,
                        .distance = e.distance,
                        .ring_slots = R,
                        .initial_empty_tokens = R,
                        .full_arrive_time = full_arrive,
                        .full_wait_time = full_wait,
                        .empty_arrive_time = empty_arrive,
                        .empty_wait_time = empty_wait,
                        .init_phase = 0,
                        .next_wrap_phase = 1,
                    };
                    mb_len += 1;
                }
            }
            if (!ok) continue;

            const prologue_units = mulTimeU64(ii, @min(@as(u64, S - 1), N - 1)) catch {
                pruned_budget += 1;
                if (N > 1) break;
                continue;
            };
            const steady_units = mulTimeU64(ii, if (N >= S) N - S else 0) catch {
                pruned_budget += 1;
                if (N > 1) break;
                continue;
            };
            const ps_units = addTime(prologue_units, steady_units) catch {
                pruned_budget += 1;
                if (N > 1) break;
                continue;
            };
            const total_units = addTime(ps_units, iter_lat) catch {
                pruned_budget += 1;
                if (N > 1) break;
                continue;
            };
            if (lat_budget_units) |lb| {
                if (total_units > lb) {
                    pruned_budget += 1;
                    if (N > 1) break;
                    continue;
                }
            }
            const ii_f64 = pipelineTimeFloat(ii) catch {
                pruned_budget += 1;
                continue;
            };
            const prologue_f64 = pipelineTimeFloat(prologue_units) catch {
                pruned_budget += 1;
                if (N > 1) break;
                continue;
            };
            const steady_f64 = pipelineTimeFloat(steady_units) catch {
                pruned_budget += 1;
                if (N > 1) break;
                continue;
            };
            const total_f64 = pipelineTimeFloat(total_units) catch {
                pruned_budget += 1;
                if (N > 1) break;
                continue;
            };

            const metrics = PipelineScheduleMetrics{
                .ii = ii_f64,
                .iter_latency = iter_lat_f64,
                .prologue_latency = prologue_f64,
                .steady_state_latency = steady_f64,
                .epilogue_latency = iter_lat_f64,
                .total_latency = total_f64,
                .cost = cost_f64,
                .stage_buffer_bytes = sbuf,
                .lane_scratch_bytes = lane_scr_total,
                .stage_memory_bytes = mem_res[0],
                .peak_regs = @intCast(total_regs),
                .mbarrier_slots = mbar_slots,
                .sync_events = sync_events,
                .num_stages = S,
                .num_iterations = N,
            };

            var dominated = false;
            for (points.items) |q| {
                if (pipelineDominatesOrWinsTie(config.objectives, q.metrics, metrics)) {
                    dominated = true;
                    break;
                }
            }
            if (dominated) {
                pruned_dominated += 1;
                continue;
            }

            var witness = blk: {
                var src = try cloneDag(L, a, dag);
                errdefer src.deinit(a);
                const lanes_s = try a.dupe(u8, lanes[0..n]);
                errdefer a.free(lanes_s);
                const stages_s = try a.dupe(u8, stages_arr[0..n]);
                errdefer a.free(stages_s);
                const offsets_s = try a.dupe(Time, offsets_arr[0..n]);
                errdefer a.free(offsets_s);
                const starts_s = try a.dupe(Time, starts[0..n]);
                errdefer a.free(starts_s);
                const ends_s = try a.dupe(Time, ends[0..n]);
                errdefer a.free(ends_s);
                const order_s = try a.dupe(u32, order[0..n]);
                errdefer a.free(order_s);
                const ring_s = try a.dupe(u8, rslots[0..n]);
                errdefer a.free(ring_s);
                const mb_s = try a.dupe(MBarrierChannelWitness, mb_buf[0..mb_len]);
                errdefer a.free(mb_s);

                break :blk PipelineScheduleWitness(L){
                    .source = src,
                    .num_stages = S,
                    .ii_units = ii,
                    .lanes = lanes_s,
                    .stages = stages_s,
                    .offsets = offsets_s,
                    .starts = starts_s,
                    .ends = ends_s,
                    .order = order_s,
                    .ring_slots = ring_s,
                    .mbarriers = mb_s,
                    .metrics = metrics,
                    .witness_validated = true,
                };
            };
            errdefer witness.deinit(a);

            _ = try verifyPipelineScheduleStrict(L, CF, a, dag, cf, &witness, config);

            try points.ensureUnusedCapacity(a, 1);
            var keep: usize = 0;
            for (points.items) |*q| {
                if (pipelineDominatesOrWinsTie(config.objectives, witness.metrics, q.metrics)) {
                    q.deinit(a);
                } else {
                    points.items[keep] = q.*;
                    keep += 1;
                }
            }
            points.items.len = keep;
            points.appendAssumeCapacity(witness);

            if (config.max_frontier_points != 0 and points.items.len > config.max_frontier_points) {
                frontier_truncated = true;
                std.mem.sort(PipelineScheduleWitness(L), points.items, {}, struct {
                    fn lt(_: void, x: PipelineScheduleWitness(L), y: PipelineScheduleWitness(L)) bool {
                        return pipelineBetterMetrics(x.metrics, y.metrics);
                    }
                }.lt);
                for (points.items[config.max_frontier_points..]) |*q| q.deinit(a);
                points.items.len = config.max_frontier_points;
            }
        }
    }

    std.mem.sort(PipelineScheduleWitness(L), points.items, {}, struct {
        fn lt(_: void, x: PipelineScheduleWitness(L), y: PipelineScheduleWitness(L)) bool {
            return pipelineBetterMetrics(x.metrics, y.metrics);
        }
    }.lt);

    const exact = !hit_limit and !frontier_truncated and config.max_plan_states == 0 and config.max_total_states == 0;
    return .{
        .points = try points.toOwnedSlice(a),
        .is_exact = exact,
        .search_complete = exact,
        .hit_limit = hit_limit,
        .plan_hit_limit = false,
        .global_hit_limit = global_hit_limit,
        .frontier_truncated = frontier_truncated,
        .expansions_evaluated = expansions,
        .search_states = states,
        .pruned_budget = pruned_budget,
        .pruned_dominated = pruned_dominated,
    };
}
