//! G39 exact contiguous aligned arena placement & zero-copy in-place buffer aliasing
//! Pareto B&B over scheduled and co-scheduled multi-lane DAGs (`M = 1..8`).
//!
//! Real GPU/NPU arenas allocate contiguous aligned byte ranges `[offset, offset + aligned_size)`
//! (power-of-two alignment: e.g. `16B` `LDG.E.128`, `128B` cacheline, `1024B`/`4096B` Blackwell
//! TMA swizzle), where 2D interval-graph fragmentation can strictly exceed scalar
//! `peak_live_bytes`, and elementwise/pointwise/residual ops with explicit `in_place_input_mask`
//! may zero-copy overwrite a dying input buffer (`offset_out == offset_in`) when it is not a root,
//! not a duplicate operand, and has compatible alignment (`align_in >= align_out`) and sufficient
//! aligned size (`aligned_size_in >= aligned_size_out > 0`).
//!
//! Exactness & placement theorem:
//! Every valid contiguous aligned placement of the 3-phase interference graph induces an acyclic
//! vertical orientation (each interfering pair `(u, v)` satisfies either `off_u + d(u->v) <= off_v`
//! or `off_v + d(v->u) <= off_u`), and conversely every acyclic orientation yields its unique
//! component-wise minimum valid aligned placement via aligned longest-path DP. Branch-and-bound
//! over acyclic orientations with reachability closure, unit propagation, and connected-component
//! decomposition finds the exact global minimum `arena_bytes` (strictly dominating greedy
//! first-fit packers), co-optimized with exact `u2176` multi-lane scheduling and in-place aliasing.

const std = @import("std");
const lang = @import("language.zig");
const hw = @import("extract_schedule.zig");
const Id = @import("id.zig").Id;
const A = std.mem.Allocator;

pub const Time = hw.ExactHardwareTime;
pub const max_vertices: usize = 16;
const max_objs: usize = 2 * max_vertices;
const invalid: u32 = std.math.maxInt(u32);

pub const ArenaError = hw.HwDagRefineError || error{
    InvalidAlignment,
    InvalidArenaSchedule,
    ArenaOverlapViolation,
    InvalidInPlaceReuse,
};

pub const ArenaParetoObjectives = enum {
    /// 2D: minimize `(makespan, arena_bytes)`.
    makespan_arena,
    /// 3D: minimize `(makespan, arena_bytes)` and maximize `inplace_reuses`.
    makespan_arena_inplace,
    /// 3D: minimize `(makespan, arena_bytes, peak_regs)`.
    makespan_arena_regs,
    /// 1D: minimize `arena_bytes` (tie-breaking on makespan, live bytes, fragmentation, in-place reuses).
    arena_only,
};

pub const ArenaScheduleConfig = struct {
    num_lanes: u8 = 2,
    /// Optional inter-lane transfer & synchronization constraints (G36 model).
    transfers: hw.MultiLaneSpec = .{},
    /// Hard ceiling on contiguous aligned arena size (`max(offset + aligned_size)`).
    arena_budget: u64 = std.math.maxInt(u64),
    /// Optional ceiling on simultaneous peak live aligned bytes.
    memory_budget: u64 = std.math.maxInt(u64),
    register_budget: u32 = std.math.maxInt(u32),
    max_live_values: u32 = std.math.maxInt(u32),
    /// Optional finite non-negative makespan ceiling (`null` = unbounded; `NaN`/`<0`/`±inf` rejected).
    makespan_budget: ?f64 = null,
    objectives: ArenaParetoObjectives = .makespan_arena,
    /// When `true`, eligible operations may zero-copy overwrite a dying input in `in_place_input_mask`.
    allow_in_place: bool = true,
    max_vertices: usize = 12,
    /// Per-expansion/per-plan state cap (`0` = unbounded). Hitting this sets `plan_hit_limit`
    /// and `hit_limit` while continuing to evaluate remaining expansions.
    max_plan_states: usize = 4096,
    /// Global cap on evaluated in-place plans (`0` = unbounded). Hitting this sets `global_hit_limit`
    /// and `hit_limit` and halts globally.
    max_expansions: usize = 256,
    /// Global cap on total search states across scheduling and placement (`0` = unbounded).
    /// Hitting this sets `global_hit_limit` and `hit_limit` and halts globally.
    max_total_states: usize = 65536,
    max_frontier_points: usize = 32,
    enable_dominance_pruning: bool = true,

    pub fn validate(self: @This()) ArenaError!void {
        if (self.num_lanes == 0 or self.num_lanes > 8) return error.InvalidStreams;
        try self.transfers.validate();
        if (self.makespan_budget) |mb| {
            if (!std.math.isFinite(mb) or mb < 0.0) return error.InvalidCost;
        }
        if (self.max_vertices == 0 or self.max_vertices > max_vertices) return error.GraphTooLarge;
    }
};

pub const ArenaNodeModel = struct {
    hw: hw.MultiLaneNodeHwModel,
    out_alignment: u64 = 1,
    scr_alignment: u64 = 1,
    aligned_out_bytes: u64 = 0,
    aligned_scr_bytes: u64 = 0,
    in_place_input_mask: u64 = 0,
};

pub const ArenaScheduleMetrics = struct {
    base: hw.HwScheduleMetrics,
    /// Exact contiguous arena high-water mark: `max(offset + aligned_size)` across all nonzero allocations.
    arena_bytes: u64 = 0,
    /// Exact peak simultaneous occupied aligned bytes (counting each active in-place pair once).
    /// Equals `base.peak_bytes`.
    peak_live_bytes: u64 = 0,
    /// Exact 2D interval-graph / alignment fragmentation overhead: `arena_bytes - peak_live_bytes`.
    fragmentation_bytes: u64 = 0,
    /// Number of operations performing verified zero-copy in-place buffer reuse.
    inplace_reuses: u32 = 0,
};

pub const timeUnits = hw.exactHardwareTimeUnits;
pub const timeFloat = hw.exactHardwareTimeFloat;

fn addTime(x: Time, y: Time) ArenaError!Time {
    const sum = @addWithOverflow(x, y);
    if (sum[1] != 0) return error.InvalidSchedule;
    return sum[0];
}

pub fn alignUpChecked(raw: u64, alignment: u64) ArenaError!u64 {
    if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) return error.InvalidAlignment;
    if (raw == 0) return 0;
    const a128: u128 = alignment;
    const up: u128 = (@as(u128, raw) + (a128 - 1)) & ~(a128 - 1);
    if (up > std.math.maxInt(u64)) return error.InvalidMemoryModel;
    return @intCast(up);
}

inline fn alignUpU128(raw: u128, alignment: u64) u128 {
    const a128: u128 = alignment;
    return (raw + (a128 - 1)) & ~(a128 - 1);
}

pub fn arenaBetterMetrics(a: ArenaScheduleMetrics, b: ArenaScheduleMetrics) bool {
    if (a.base.makespan != b.base.makespan) return a.base.makespan < b.base.makespan;
    if (a.arena_bytes != b.arena_bytes) return a.arena_bytes < b.arena_bytes;
    if (a.peak_live_bytes != b.peak_live_bytes) return a.peak_live_bytes < b.peak_live_bytes;
    if (a.fragmentation_bytes != b.fragmentation_bytes) return a.fragmentation_bytes < b.fragmentation_bytes;
    if (a.inplace_reuses != b.inplace_reuses) return a.inplace_reuses > b.inplace_reuses;
    if (a.base.cost != b.base.cost) return a.base.cost < b.base.cost;
    if (a.base.peak_regs != b.base.peak_regs) return a.base.peak_regs < b.base.peak_regs;
    if (a.base.peak_live_values != b.base.peak_live_values) return a.base.peak_live_values < b.base.peak_live_values;
    return a.base.sync_events < b.base.sync_events;
}

pub fn arenaPrimaryEqual(obj: ArenaParetoObjectives, a: ArenaScheduleMetrics, b: ArenaScheduleMetrics) bool {
    return switch (obj) {
        .makespan_arena => a.base.makespan == b.base.makespan and a.arena_bytes == b.arena_bytes,
        .makespan_arena_inplace => a.base.makespan == b.base.makespan and a.arena_bytes == b.arena_bytes and a.inplace_reuses == b.inplace_reuses,
        .makespan_arena_regs => a.base.makespan == b.base.makespan and a.arena_bytes == b.arena_bytes and a.base.peak_regs == b.base.peak_regs,
        .arena_only => a.arena_bytes == b.arena_bytes,
    };
}

pub fn arenaWeaklyDominates(obj: ArenaParetoObjectives, a: ArenaScheduleMetrics, b: ArenaScheduleMetrics) bool {
    return switch (obj) {
        .makespan_arena => a.base.makespan <= b.base.makespan and a.arena_bytes <= b.arena_bytes,
        .makespan_arena_inplace => a.base.makespan <= b.base.makespan and a.arena_bytes <= b.arena_bytes and a.inplace_reuses >= b.inplace_reuses,
        .makespan_arena_regs => a.base.makespan <= b.base.makespan and a.arena_bytes <= b.arena_bytes and a.base.peak_regs <= b.base.peak_regs,
        .arena_only => a.arena_bytes <= b.arena_bytes,
    };
}

pub fn arenaDominatesOrWinsTie(obj: ArenaParetoObjectives, a: ArenaScheduleMetrics, b: ArenaScheduleMetrics) bool {
    if (!arenaWeaklyDominates(obj, a, b)) return false;
    if (!arenaPrimaryEqual(obj, a, b)) return true;
    return !arenaBetterMetrics(b, a);
}

fn strictlyDominatesLowerBound(
    obj: ArenaParetoObjectives,
    p: ArenaScheduleMetrics,
    lb_mk: f64,
    lb_arena: u128,
    lb_regs: u64,
    ub_inplace: u32,
) bool {
    return switch (obj) {
        .makespan_arena => p.base.makespan <= lb_mk and p.arena_bytes <= lb_arena and
            (p.base.makespan < lb_mk or p.arena_bytes < lb_arena),
        .makespan_arena_inplace => p.base.makespan <= lb_mk and p.arena_bytes <= lb_arena and p.inplace_reuses >= ub_inplace and
            (p.base.makespan < lb_mk or p.arena_bytes < lb_arena or p.inplace_reuses > ub_inplace),
        .makespan_arena_regs => p.base.makespan <= lb_mk and p.arena_bytes <= lb_arena and p.base.peak_regs <= lb_regs and
            (p.base.makespan < lb_mk or p.arena_bytes < lb_arena or p.base.peak_regs < lb_regs),
        .arena_only => p.arena_bytes < lb_arena,
    };
}

pub fn ArenaScheduleWitness(comptime L: type) type {
    return struct {
        source: lang.DagExpr(L),
        starts: []Time,
        ends: []Time,
        lanes: []u8,
        order: []u32,
        /// Exact aligned byte offset for each node output `[offset, offset + aligned_size)`.
        offsets: []u64,
        /// Exact aligned byte size for each node output.
        aligned_sizes: []u64,
        /// Exact aligned byte offset for each node transient scratch `[scratch_offset, scratch_offset + scratch_aligned_size)`.
        scratch_offsets: []u64,
        /// Exact aligned byte size for each node transient scratch.
        scratch_aligned_sizes: []u64,
        /// Optional zero-copy in-place source vertex index `p` (`offsets[u] == offsets[p]`).
        in_place_source_idx: []?usize,
        metrics: ArenaScheduleMetrics,
        witness_validated: bool,

        pub fn deinit(self: *@This(), a: A) void {
            self.source.deinit(a);
            a.free(self.starts);
            a.free(self.ends);
            a.free(self.lanes);
            a.free(self.order);
            a.free(self.offsets);
            a.free(self.aligned_sizes);
            a.free(self.scratch_offsets);
            a.free(self.scratch_aligned_sizes);
            a.free(self.in_place_source_idx);
            self.* = undefined;
        }
    };
}

pub fn ArenaParetoResult(comptime L: type) type {
    return struct {
        points: []ArenaScheduleWitness(L),
        is_exact: bool,
        search_complete: bool,
        hit_limit: bool = false,
        plan_hit_limit: bool = false,
        global_hit_limit: bool = false,
        frontier_truncated: bool = false,
        precision_fallback: bool = false,
        expansions_evaluated: usize = 0,
        search_states: usize = 0,
        placement_states: usize = 0,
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

fn cloneDag(comptime L: type, a: A, dag: *const lang.DagExpr(L)) ArenaError!lang.DagExpr(L) {
    var out = lang.DagExpr(L){};
    errdefer out.deinit(a);
    try out.nodes.ensureTotalCapacity(a, dag.nodes.items.len);
    for (dag.nodes.items) |nd| out.nodes.appendAssumeCapacity(try lang.cloneNode(L, nd, a));
    try out.roots.appendSlice(a, dag.roots.items);
    return out;
}

fn readAlignment(comptime CF: type, cf: *const CF, nd: anytype) ArenaError!u64 {
    const T = @TypeOf(nd.*);
    const raw = if (@hasDecl(CF, "outputAlignment"))
        cf.outputAlignment(nd)
    else if (@hasDecl(CF, "alignment"))
        cf.alignment(nd)
    else if (@hasField(T, "alignment"))
        nd.alignment
    else
        @as(u64, 1);
    const val = std.math.cast(u64, raw) orelse return error.InvalidAlignment;
    if (val == 0 or !std.math.isPowerOfTwo(val)) return error.InvalidAlignment;
    return val;
}

fn readScratchAlignment(comptime CF: type, cf: *const CF, nd: anytype) ArenaError!u64 {
    const T = @TypeOf(nd.*);
    const raw = if (@hasDecl(CF, "scratchAlignment"))
        cf.scratchAlignment(nd)
    else if (@hasField(T, "scratch_alignment"))
        nd.scratch_alignment
    else
        @as(u64, 1);
    const val = std.math.cast(u64, raw) orelse return error.InvalidAlignment;
    if (val == 0 or !std.math.isPowerOfTwo(val)) return error.InvalidAlignment;
    return val;
}

fn readInPlaceMask(comptime CF: type, cf: *const CF, nd: anytype) u64 {
    const T = @TypeOf(nd.*);
    const raw = if (@hasDecl(CF, "inPlaceInputMask"))
        cf.inPlaceInputMask(nd)
    else if (@hasField(T, "in_place_input_mask"))
        nd.in_place_input_mask
    else
        @as(u64, 0);
    return @intCast(raw);
}

pub fn readArenaNodeModels(
    comptime L: type,
    comptime CF: type,
    dag: *const lang.DagExpr(L),
    cf: *const CF,
    config: ArenaScheduleConfig,
    out: *[max_vertices]ArenaNodeModel,
) ArenaError!void {
    const m = config.num_lanes;
    for (dag.nodes.items, 0..) |*nd, u| {
        const md = try hw.readMultiLaneNodeHwModel(CF, cf, nd, m);
        for (0..m) |x| for (0..m) |y| {
            _ = try config.transfers.transferLatency(@intCast(x), @intCast(y), md.out_bytes);
        };
        const out_align = try readAlignment(CF, cf, nd);
        const scr_align = try readScratchAlignment(CF, cf, nd);
        const aligned_out = try alignUpChecked(md.out_bytes, out_align);
        const aligned_scr = try alignUpChecked(md.scr_bytes, scr_align);
        if (@as(u128, aligned_out) + aligned_scr > std.math.maxInt(u64)) return error.InvalidMemoryModel;
        out[u] = .{
            .hw = md,
            .out_alignment = out_align,
            .scr_alignment = scr_align,
            .aligned_out_bytes = aligned_out,
            .aligned_scr_bytes = aligned_scr,
            .in_place_input_mask = readInPlaceMask(CF, cf, nd),
        };
    }
}

fn topology(comptime L: type, d: *const lang.DagExpr(L), topo: *[max_vertices]u32) ArenaError!void {
    const n = d.nodes.items.len;
    if (n == 0 or n > max_vertices or d.roots.items.len == 0 or d.roots.items.len > max_vertices) return error.InvalidGraph;
    var degree: [max_vertices]u32 = @splat(0);
    for (d.roots.items) |r| if (!r.isValid() or r.index() >= n) return error.InvalidGraph;
    for (d.nodes.items, 0..) |nd, u| {
        const kids = nd.children();
        if (kids.len > max_vertices) return error.GraphTooLarge;
        for (kids, 0..) |c, i| {
            if (!c.isValid() or c.index() >= n) return error.InvalidGraph;
            if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) degree[u] += 1;
        }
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

fn sameSource(comptime L: type, x: *const lang.DagExpr(L), y: *const lang.DagExpr(L)) ArenaError!void {
    if (x.nodes.items.len != y.nodes.items.len or !std.mem.eql(Id, x.roots.items, y.roots.items)) return error.InvalidArenaSchedule;
    for (x.nodes.items, y.nodes.items) |xn, yn| {
        if (!lang.eqlValue(L, xn, yn)) return error.InvalidArenaSchedule;
    }
}

inline fn rangesOverlap(off_a: u64, sz_a: u64, off_b: u64, sz_b: u64) bool {
    if (sz_a == 0 or sz_b == 0) return false;
    const end_a: u128 = @as(u128, off_a) + sz_a;
    const end_b: u128 = @as(u128, off_b) + sz_b;
    return @as(u128, off_a) < end_b and @as(u128, off_b) < end_a;
}

/// Checks static operand legality for node `u` reusing source vertex `p` in-place:
/// - `p` appears at EXACTLY ONE operand index `arg_idx` of `u` (no duplicate-operand corruption),
/// - `arg_idx < 64` and bit `arg_idx` is set in `models[u].in_place_input_mask`,
/// - `p` is NOT a pinned root,
/// - `aligned_out_bytes[u] > 0` and `aligned_out_bytes[p] >= aligned_out_bytes[u]`,
/// - `out_alignment[p] >= out_alignment[u]` (power-of-two compatible alignment).
fn staticInPlaceEligible(
    comptime L: type,
    dag: *const lang.DagExpr(L),
    models: []const ArenaNodeModel,
    pinned: *const [max_vertices]bool,
    u: usize,
    p: usize,
) bool {
    const n = dag.nodes.items.len;
    if (p >= n or p == u or pinned[p]) return false;
    if (models[u].aligned_out_bytes == 0) return false;
    if (models[p].aligned_out_bytes < models[u].aligned_out_bytes) return false;
    if (models[p].out_alignment < models[u].out_alignment) return false;
    const kids = dag.nodes.items[u].children();
    var count: usize = 0;
    var found_idx: usize = 0;
    for (kids, 0..) |c, ci| {
        if (c.index() == p) {
            count += 1;
            found_idx = ci;
        }
    }
    if (count != 1) return false;
    if (found_idx >= 64) return false;
    return (models[u].in_place_input_mask & (@as(u64, 1) << @as(u6, @intCast(found_idx)))) != 0;
}

/// Fail-closed zero-trust verifier for contiguous aligned arena schedules & in-place reuse.
/// Independently validates config budgets, alignments, `u64` offset+size arithmetic,
/// exact `u2176` multi-lane schedule & transfers, pairwise byte-range non-overlap across
/// all concurrently live outputs and scratches (3-phase timeline including zero-duration ops,
/// repeated operands, multi-roots), sound zero-copy in-place reuse, and exact bit-for-bit metrics.
/// Never trusts `witness_validated` or claimed metrics.
pub fn verifyArenaScheduleStrict(
    comptime L: type,
    comptime CF: type,
    a: A,
    original: *const lang.DagExpr(L),
    cf: *const CF,
    w: *const ArenaScheduleWitness(L),
    config: ArenaScheduleConfig,
) ArenaError!ArenaScheduleMetrics {
    _ = a;
    try config.validate();
    const m = config.num_lanes;
    const n = original.nodes.items.len;
    if (n == 0 or n > config.max_vertices or n > max_vertices) return error.GraphTooLarge;

    var topo: [max_vertices]u32 = undefined;
    try topology(L, original, &topo);
    try sameSource(L, original, &w.source);

    if (!w.witness_validated or
        w.starts.len != n or
        w.ends.len != n or
        w.lanes.len != n or
        w.order.len != n or
        w.offsets.len != n or
        w.aligned_sizes.len != n or
        w.scratch_offsets.len != n or
        w.scratch_aligned_sizes.len != n or
        w.in_place_source_idx.len != n)
    {
        return error.InvalidArenaSchedule;
    }

    var models: [max_vertices]ArenaNodeModel = undefined;
    try readArenaNodeModels(L, CF, original, cf, config, &models);

    // Offset alignment, u64 overflow, declared aligned size, and arena-bound checks.
    var computed_arena_bytes: u64 = 0;
    for (0..n) |u| {
        const md = models[u];
        if (w.aligned_sizes[u] != md.aligned_out_bytes) return error.InvalidArenaSchedule;
        if (w.scratch_aligned_sizes[u] != md.aligned_scr_bytes) return error.InvalidArenaSchedule;

        if (w.offsets[u] % md.out_alignment != 0) return error.InvalidAlignment;
        const out_end = @addWithOverflow(w.offsets[u], md.aligned_out_bytes);
        if (out_end[1] != 0) return error.InvalidArenaSchedule;
        if (out_end[0] > config.arena_budget) return error.InfeasibleBudget;
        if (out_end[0] > w.metrics.arena_bytes) return error.InvalidArenaSchedule;
        if (md.aligned_out_bytes > 0) computed_arena_bytes = @max(computed_arena_bytes, out_end[0]);

        if (w.scratch_offsets[u] % md.scr_alignment != 0) return error.InvalidAlignment;
        const scr_end = @addWithOverflow(w.scratch_offsets[u], md.aligned_scr_bytes);
        if (scr_end[1] != 0) return error.InvalidArenaSchedule;
        if (scr_end[0] > config.arena_budget) return error.InfeasibleBudget;
        if (scr_end[0] > w.metrics.arena_bytes) return error.InvalidArenaSchedule;
        if (md.aligned_scr_bytes > 0) computed_arena_bytes = @max(computed_arena_bytes, scr_end[0]);
    }

    // Order & 3-phase start monotonicity check.
    var seen: [max_vertices]bool = @splat(false);
    var rank: [max_vertices]u32 = undefined;
    var previous: Time = 0;
    var positives = false;
    for (w.order, 0..) |u, pos| {
        if (u >= n or seen[u]) return error.InvalidSchedule;
        seen[u] = true;
        rank[u] = @intCast(pos);
        if (pos > 0 and w.starts[u] < previous) return error.InvalidSchedule;
        if (w.starts[u] != previous) positives = false;
        const zero = w.ends[u] == w.starts[u];
        if (zero and positives) return error.InvalidSchedule;
        if (!zero) positives = true;
        previous = w.starts[u];
    }

    // Per-node duration, lane mask, dependency deadline, exact cost, and use counts.
    var uses: [max_vertices]u32 = @splat(0);
    var pinned: [max_vertices]bool = @splat(false);
    for (original.roots.items) |r| pinned[r.index()] = true;

    var cost: Time = 0;
    var events: u32 = 0;
    var makespan: Time = 0;

    for (0..n) |u| {
        const md = models[u];
        const lane = w.lanes[u];
        if (lane >= m or (md.hw.lane_mask & (@as(u8, 1) << @as(u3, @intCast(lane)))) == 0) return error.StreamMaskViolation;
        const d = try timeUnits(md.hw.onLane(lane));
        if (w.ends[u] != try addTime(w.starts[u], d)) return error.InvalidSchedule;
        cost = try addTime(cost, d);
        makespan = @max(makespan, w.ends[u]);
        const kids = original.nodes.items[u].children();
        for (kids, 0..) |c, i| {
            if (std.mem.indexOfScalar(Id, kids[0..i], c) != null) continue;
            const v = c.index();
            uses[v] += 1;
            const delay = try timeUnits(try config.transfers.transferLatency(w.lanes[v], lane, models[v].hw.out_bytes));
            const ready_at = try addTime(w.ends[v], delay);
            if (w.starts[u] < ready_at or (w.ends[v] == w.starts[u] and w.starts[v] == w.starts[u] and rank[v] >= rank[u])) {
                return error.DependencyViolation;
            }
            cost = try addTime(cost, delay);
            if (config.transfers.active() and w.lanes[v] != lane) events += 1;
        }
    }

    // Exact 3-phase timeline replay verifying:
    //  1. Lane non-overlap & dependency liveness
    //  2. Zero-copy in-place reuse soundness (`in_place_input_mask`, last-use, non-root, no duplicate operand, align, size, offset equality)
    //  3. Pairwise byte-range non-overlap across ALL concurrently live outputs and scratches
    //  4. Exact `peak_live_bytes`, `peak_regs`, `peak_live_values`, `inplace_reuses`
    var event_times: [2 * max_vertices]Time = undefined;
    for (0..n) |u| {
        event_times[2 * u] = w.starts[u];
        event_times[2 * u + 1] = w.ends[u];
    }
    std.mem.sort(Time, event_times[0 .. 2 * n], {}, std.sort.asc(Time));

    var status: [max_vertices]u8 = @splat(0);
    var live_out: [max_vertices]bool = @splat(false);
    var running: [max_vertices]bool = @splat(false);
    var occupied: [8]u32 = @splat(invalid);
    var live_bytes: u64 = 0;
    var live_regs: u32 = 0;
    var live_vals: u32 = 0;
    var peak_live_bytes: u64 = 0;
    var peak_regs: u32 = 0;
    var peak_vals: u32 = 0;
    var inplace_reuses: u32 = 0;

    const Finish = struct {
        fn run(
            u: usize,
            orig: *const lang.DagExpr(L),
            wit: *const ArenaScheduleWitness(L),
            ms: []const ArenaNodeModel,
            st: *[max_vertices]u8,
            lout: *[max_vertices]bool,
            run_arr: *[max_vertices]bool,
            us: *[max_vertices]u32,
            pin: *const [max_vertices]bool,
            lb: *u64,
            lr: *u32,
            lv: *u32,
        ) void {
            st[u] = 2;
            run_arr[u] = false;
            lb.* -= ms[u].aligned_scr_bytes;
            lr.* -= ms[u].hw.scr_regs;
            const kids = orig.nodes.items[u].children();
            for (kids, 0..) |c, i| {
                if (std.mem.indexOfScalar(Id, kids[0..i], c) != null) continue;
                const p = c.index();
                us[p] -= 1;
                if (us[p] == 0 and !pin[p]) {
                    lout[p] = false;
                    lr.* -= ms[p].hw.out_regs;
                    lv.* -= 1;
                    if (wit.in_place_source_idx[u] != null and wit.in_place_source_idx[u].? == p) {
                        lb.* -= (ms[p].aligned_out_bytes - ms[u].aligned_out_bytes);
                    } else {
                        lb.* -= ms[p].aligned_out_bytes;
                    }
                }
            }
            if (us[u] == 0 and !pin[u]) {
                lout[u] = false;
                lb.* -= ms[u].aligned_out_bytes;
                lr.* -= ms[u].hw.out_regs;
                lv.* -= 1;
            }
        }
    };

    for (event_times[0 .. 2 * n], 0..) |time, idx| {
        if (idx > 0 and time == event_times[idx - 1]) continue;
        // Phase 1: finish positive-duration ops completing at `time`.
        for (0..n) |u| if (status[u] == 1 and w.ends[u] == time) {
            occupied[w.lanes[u]] = invalid;
            Finish.run(u, original, w, models[0..n], &status, &live_out, &running, &uses, &pinned, &live_bytes, &live_regs, &live_vals);
        };
        // Phase 2 & 3: start ops scheduled at `time` in witness `order`.
        for (w.order) |u_| if (w.starts[u_] == time) {
            const u: usize = u_;
            if (status[u] != 0 or occupied[w.lanes[u]] != invalid) return error.StreamOverlapViolation;
            const kids = original.nodes.items[u].children();
            for (kids) |c| {
                const p = c.index();
                if (status[p] != 2 or !live_out[p]) return error.DependencyViolation;
            }

            // Verify zero-copy in-place reuse if requested.
            const alias_src = w.in_place_source_idx[u];
            if (alias_src) |p| {
                if (!config.allow_in_place) return error.InvalidInPlaceReuse;
                if (!staticInPlaceEligible(L, original, models[0..n], &pinned, u, p)) return error.InvalidInPlaceReuse;
                // Operand MUST die on `u` (no other running or future consumer!).
                if (uses[p] != 1) return error.InvalidInPlaceReuse;
                if (w.offsets[u] != w.offsets[p]) return error.InvalidInPlaceReuse;
                inplace_reuses += 1;
            }

            const md = models[u];
            // Pairwise byte-range non-overlap verification across ALL concurrently live buffers!
            if (md.aligned_out_bytes > 0) {
                for (0..n) |v| {
                    if (live_out[v]) {
                        if (alias_src != null and alias_src.? == v) continue;
                        if (rangesOverlap(w.offsets[u], md.aligned_out_bytes, w.offsets[v], models[v].aligned_out_bytes)) {
                            return error.ArenaOverlapViolation;
                        }
                    }
                    if (running[v]) {
                        if (rangesOverlap(w.offsets[u], md.aligned_out_bytes, w.scratch_offsets[v], models[v].aligned_scr_bytes)) {
                            return error.ArenaOverlapViolation;
                        }
                    }
                }
                if (rangesOverlap(w.offsets[u], md.aligned_out_bytes, w.scratch_offsets[u], md.aligned_scr_bytes)) {
                    return error.ArenaOverlapViolation;
                }
            }
            if (md.aligned_scr_bytes > 0) {
                for (0..n) |v| {
                    if (live_out[v]) {
                        if (rangesOverlap(w.scratch_offsets[u], md.aligned_scr_bytes, w.offsets[v], models[v].aligned_out_bytes)) {
                            return error.ArenaOverlapViolation;
                        }
                    }
                    if (running[v]) {
                        if (rangesOverlap(w.scratch_offsets[u], md.aligned_scr_bytes, w.scratch_offsets[v], models[v].aligned_scr_bytes)) {
                            return error.ArenaOverlapViolation;
                        }
                    }
                }
            }

            const added_out: u64 = if (alias_src != null) 0 else md.aligned_out_bytes;
            const nb: u128 = @as(u128, live_bytes) + added_out + md.aligned_scr_bytes;
            const nr: u64 = @as(u64, live_regs) + md.hw.out_regs + md.hw.scr_regs;
            const nv: u64 = @as(u64, live_vals) + 1;
            if (nb > config.memory_budget or nb > config.arena_budget or nr > config.register_budget or nv > config.max_live_values) {
                return error.InfeasibleBudget;
            }
            live_bytes = @intCast(nb);
            live_regs = @intCast(nr);
            live_vals = @intCast(nv);
            peak_live_bytes = @max(peak_live_bytes, live_bytes);
            peak_regs = @max(peak_regs, live_regs);
            peak_vals = @max(peak_vals, live_vals);

            status[u] = 1;
            live_out[u] = true;
            running[u] = true;
            occupied[w.lanes[u]] = u_;
            if (w.ends[u] == time) {
                occupied[w.lanes[u]] = invalid;
                Finish.run(u, original, w, models[0..n], &status, &live_out, &running, &uses, &pinned, &live_bytes, &live_regs, &live_vals);
            }
        };
    }

    for (status[0..n]) |st| if (st != 2) return error.InvalidSchedule;
    for (original.roots.items) |r| if (!live_out[r.index()]) return error.InvalidSchedule;
    if (computed_arena_bytes > config.arena_budget) return error.InfeasibleBudget;
    if (computed_arena_bytes < peak_live_bytes) return error.InvalidArenaSchedule;

    const metrics = ArenaScheduleMetrics{
        .base = .{
            .makespan = try timeFloat(makespan),
            .cost = try timeFloat(cost),
            .peak_bytes = peak_live_bytes,
            .peak_regs = peak_regs,
            .peak_live_values = peak_vals,
            .sync_events = events,
        },
        .arena_bytes = computed_arena_bytes,
        .peak_live_bytes = peak_live_bytes,
        .fragmentation_bytes = computed_arena_bytes - peak_live_bytes,
        .inplace_reuses = inplace_reuses,
    };
    if (config.transfers.max_sync_events) |cap| if (events > cap) return error.InfeasibleBudget;
    if (config.makespan_budget) |mb| if (metrics.base.makespan > mb) return error.InfeasibleBudget;
    if (!std.meta.eql(metrics, w.metrics) or
        @as(u64, @bitCast(metrics.base.cost)) != @as(u64, @bitCast(w.metrics.base.cost)) or
        @as(u64, @bitCast(metrics.base.makespan)) != @as(u64, @bitCast(w.metrics.base.makespan)))
    {
        return error.InvalidArenaSchedule;
    }
    return metrics;
}

const PlacementOutput = struct {
    arena_bytes: u64,
    offsets: [max_vertices]u64,
    scratch_offsets: [max_vertices]u64,
};

const PlacementBudget = struct {
    total_states: *usize,
    plan_states: *usize,
    placement_states: *usize,
    plan_hit_limit: *bool,
    global_hit_limit: *bool,
    hit_limit: *bool,
    max_total_states: usize,
    max_plan_states: usize,
    enable_pruning: bool,
};

/// Exact acyclic-orientation B&B arena placement solver for a fixed feasible schedule
/// and fixed verified in-place assignment. Finds the globally minimum contiguous aligned
/// `arena_bytes < strict_arena_limit` (using connected-component decomposition, reachability
/// closure, and unit propagation), returning `null` if no placement fits under `strict_arena_limit`.
fn placeArenaExact(
    comptime L: type,
    dag: *const lang.DagExpr(L),
    models: []const ArenaNodeModel,
    pinned: *const [max_vertices]bool,
    starts: []const Time,
    ends: []const Time,
    order: []const u32,
    in_place: []const ?usize,
    strict_arena_limit: u128,
    budget: PlacementBudget,
) ?PlacementOutput {
    const n = dag.nodes.items.len;
    if (strict_arena_limit == 0) return null;

    var out_obj: [max_vertices]u32 = @splat(invalid);
    var scr_obj: [max_vertices]u32 = @splat(invalid);
    var obj_align: [max_objs]u64 = @splat(1);
    var obj_max_size: [max_objs]u64 = @splat(0);
    var num_objs: usize = 0;

    // 1. Collapse maximal in-place chains into single shared arena objects; allocate scratch objects.
    for (order) |u_| {
        const u: usize = u_;
        if (models[u].aligned_out_bytes > 0) {
            if (in_place[u]) |p| {
                out_obj[u] = out_obj[p];
            } else {
                const id: u32 = @intCast(num_objs);
                out_obj[u] = id;
                obj_align[num_objs] = models[u].out_alignment;
                obj_max_size[num_objs] = models[u].aligned_out_bytes;
                num_objs += 1;
            }
        }
        if (models[u].aligned_scr_bytes > 0) {
            const id: u32 = @intCast(num_objs);
            scr_obj[u] = id;
            obj_align[num_objs] = models[u].scr_alignment;
            obj_max_size[num_objs] = models[u].aligned_scr_bytes;
            num_objs += 1;
        }
    }

    if (num_objs == 0) {
        return .{
            .arena_bytes = 0,
            .offsets = @splat(0),
            .scratch_offsets = @splat(0),
        };
    }

    // 2. Build exact pairwise conflict distance matrix by replaying the exact 3-phase timeline!
    var conflict_dist: [max_objs][max_objs]u64 = @splat(@splat(0));
    var adj: [max_objs]u32 = @splat(0);

    var uses: [max_vertices]u32 = @splat(0);
    for (0..n) |u| {
        const kids = dag.nodes.items[u].children();
        for (kids, 0..) |c, i| {
            if (std.mem.indexOfScalar(Id, kids[0..i], c) != null) continue;
            uses[c.index()] += 1;
        }
    }

    var event_times: [2 * max_vertices]Time = undefined;
    for (0..n) |u| {
        event_times[2 * u] = starts[u];
        event_times[2 * u + 1] = ends[u];
    }
    std.mem.sort(Time, event_times[0 .. 2 * n], {}, std.sort.asc(Time));

    var status: [max_vertices]u8 = @splat(0);
    var live_out: [max_vertices]bool = @splat(false);
    var running: [max_vertices]bool = @splat(false);

    const Helper = struct {
        fn addConflict(cd: *[max_objs][max_objs]u64, ad: *[max_objs]u32, a_id: u32, sz_a: u64, b_id: u32, sz_b: u64) void {
            if (a_id == invalid or b_id == invalid or a_id == b_id) return;
            cd[a_id][b_id] = @max(cd[a_id][b_id], sz_a);
            cd[b_id][a_id] = @max(cd[b_id][a_id], sz_b);
            ad[a_id] |= @as(u32, 1) << @as(u5, @intCast(b_id));
            ad[b_id] |= @as(u32, 1) << @as(u5, @intCast(a_id));
        }
        fn finish(
            u: usize,
            d: *const lang.DagExpr(L),
            st: *[max_vertices]u8,
            lout: *[max_vertices]bool,
            run_arr: *[max_vertices]bool,
            us: *[max_vertices]u32,
            pin: *const [max_vertices]bool,
        ) void {
            st[u] = 2;
            run_arr[u] = false;
            const kids = d.nodes.items[u].children();
            for (kids, 0..) |c, i| {
                if (std.mem.indexOfScalar(Id, kids[0..i], c) != null) continue;
                const p = c.index();
                us[p] -= 1;
                if (us[p] == 0 and !pin[p]) lout[p] = false;
            }
            if (us[u] == 0 and !pin[u]) lout[u] = false;
        }
    };

    for (event_times[0 .. 2 * n], 0..) |time, idx| {
        if (idx > 0 and time == event_times[idx - 1]) continue;
        for (0..n) |u| if (status[u] == 1 and ends[u] == time) {
            Helper.finish(u, dag, &status, &live_out, &running, &uses, pinned);
        };
        for (order) |u_| if (starts[u_] == time) {
            const u: usize = u_;
            const uo = out_obj[u];
            const us_obj = scr_obj[u];
            if (uo != invalid) {
                for (0..n) |v| {
                    if (live_out[v]) Helper.addConflict(&conflict_dist, &adj, uo, models[u].aligned_out_bytes, out_obj[v], models[v].aligned_out_bytes);
                    if (running[v]) Helper.addConflict(&conflict_dist, &adj, uo, models[u].aligned_out_bytes, scr_obj[v], models[v].aligned_scr_bytes);
                }
                if (us_obj != invalid) Helper.addConflict(&conflict_dist, &adj, uo, models[u].aligned_out_bytes, us_obj, models[u].aligned_scr_bytes);
            }
            if (us_obj != invalid) {
                for (0..n) |v| {
                    if (live_out[v]) Helper.addConflict(&conflict_dist, &adj, us_obj, models[u].aligned_scr_bytes, out_obj[v], models[v].aligned_out_bytes);
                    if (running[v]) Helper.addConflict(&conflict_dist, &adj, us_obj, models[u].aligned_scr_bytes, scr_obj[v], models[v].aligned_scr_bytes);
                }
            }
            status[u] = 1;
            live_out[u] = true;
            running[u] = true;
            if (ends[u] == time) Helper.finish(u, dag, &status, &live_out, &running, &uses, pinned);
        };
    }

    // 3. Connected-component decomposition of the conflict graph.
    var visited: u32 = 0;
    var comp_masks: [max_objs]u32 = @splat(0);
    var comp_weight: [max_objs]u128 = @splat(0);
    var num_comps: usize = 0;
    for (0..num_objs) |root| {
        const bit = @as(u32, 1) << @as(u5, @intCast(root));
        if ((visited & bit) != 0) continue;
        var mask: u32 = bit;
        var frontier: u32 = bit;
        while (frontier != 0) {
            const v: usize = @ctz(frontier);
            frontier &= frontier - 1;
            const nbrs = adj[v] & ~mask;
            mask |= nbrs;
            frontier |= nbrs;
        }
        visited |= mask;
        var w_sum: u128 = 0;
        var rem = mask;
        while (rem != 0) {
            const v: usize = @ctz(rem);
            rem &= rem - 1;
            w_sum += obj_max_size[v];
        }
        comp_masks[num_comps] = mask;
        comp_weight[num_comps] = w_sum;
        num_comps += 1;
    }

    // Order heavier components first so `floor_bound` rises quickly.
    var comp_order: [max_objs]usize = undefined;
    for (0..num_comps) |i| comp_order[i] = i;
    var ii: usize = 1;
    while (ii < num_comps) : (ii += 1) {
        const key = comp_order[ii];
        var jj: usize = ii;
        while (jj > 0 and comp_weight[comp_order[jj - 1]] < comp_weight[key]) : (jj -= 1) {
            comp_order[jj] = comp_order[jj - 1];
        }
        comp_order[jj] = key;
    }

    const OrientSolver = struct {
        comp_mask: u32,
        comp_nodes: [max_objs]u8,
        comp_len: usize,
        obj_align: *const [max_objs]u64,
        obj_max_size: *const [max_objs]u64,
        conflict_dist: *const [max_objs][max_objs]u64,
        budget: PlacementBudget,
        floor_bound: u128,
        best: u128,
        found: bool = false,
        best_offsets: [max_objs]u64 = @splat(0),

        fn dfs(
            self: *@This(),
            undecided_in: [max_objs]u32,
            out_in: [max_objs]u32,
            reach_in: [max_objs]u32,
            lb_in: [max_objs]u128,
        ) void {
            if (self.budget.global_hit_limit.* or self.budget.plan_hit_limit.*) return;
            if (self.budget.enable_pruning and self.found and self.best <= self.floor_bound) return;
            if (self.budget.max_total_states != 0 and self.budget.total_states.* >= self.budget.max_total_states) {
                self.budget.global_hit_limit.* = true;
                self.budget.hit_limit.* = true;
                return;
            }
            if (self.budget.max_plan_states != 0 and self.budget.plan_states.* >= self.budget.max_plan_states) {
                self.budget.plan_hit_limit.* = true;
                self.budget.hit_limit.* = true;
                return;
            }
            self.budget.total_states.* += 1;
            self.budget.plan_states.* += 1;
            self.budget.placement_states.* += 1;

            var undec = undecided_in;
            var out_e = out_in;
            var reach = reach_in;
            var lb = lb_in;
            const c_nodes = self.comp_nodes[0..self.comp_len];

            // Fixed-point propagation: longest-path lower bounds + reachability + unit propagation.
            var changed = true;
            while (changed) {
                changed = false;

                var iter: usize = 0;
                while (iter <= self.comp_len) : (iter += 1) {
                    var updated = false;
                    for (c_nodes) |u_| {
                        const u: usize = u_;
                        var rem = out_e[u];
                        while (rem != 0) {
                            const v: usize = @ctz(rem);
                            rem &= rem - 1;
                            const cand = alignUpU128(lb[u] + self.conflict_dist[u][v], self.obj_align[v]);
                            if (cand > lb[v]) {
                                lb[v] = cand;
                                if (lb[v] + self.obj_max_size[v] >= self.best or lb[v] + self.obj_max_size[v] > std.math.maxInt(u64)) return;
                                updated = true;
                            }
                        }
                    }
                    if (!updated) break;
                    if (iter == self.comp_len) return;
                }

                for (c_nodes) |v_| {
                    const v: usize = v_;
                    if (lb[v] + self.obj_max_size[v] >= self.best or lb[v] + self.obj_max_size[v] > std.math.maxInt(u64)) return;
                }

                for (c_nodes) |u_| {
                    const u: usize = u_;
                    const u_bit = @as(u32, 1) << @as(u5, @intCast(u));
                    var rem = undec[u];
                    while (rem != 0) {
                        const v: usize = @ctz(rem);
                        rem &= rem - 1;
                        if (v <= u) continue;
                        const v_bit = @as(u32, 1) << @as(u5, @intCast(v));
                        const reach_uv = (reach[u] & v_bit) != 0;
                        const reach_vu = (reach[v] & u_bit) != 0;
                        if (reach_uv and reach_vu) return;
                        const uv_end = alignUpU128(lb[u] + self.conflict_dist[u][v], self.obj_align[v]) + self.obj_max_size[v];
                        const vu_end = alignUpU128(lb[v] + self.conflict_dist[v][u], self.obj_align[u]) + self.obj_max_size[u];
                        const uv_ok = !reach_vu and uv_end < self.best and uv_end <= std.math.maxInt(u64);
                        const vu_ok = !reach_uv and vu_end < self.best and vu_end <= std.math.maxInt(u64);
                        if (!uv_ok and !vu_ok) return;
                        if (!vu_ok) {
                            undec[u] &= ~v_bit;
                            undec[v] &= ~u_bit;
                            out_e[u] |= v_bit;
                            for (c_nodes) |w_| if ((reach[w_] & u_bit) != 0) {
                                reach[w_] |= reach[v];
                            };
                            changed = true;
                        } else if (!uv_ok) {
                            undec[u] &= ~v_bit;
                            undec[v] &= ~u_bit;
                            out_e[v] |= u_bit;
                            for (c_nodes) |w_| if ((reach[w_] & v_bit) != 0) {
                                reach[w_] |= reach[u];
                            };
                            changed = true;
                        }
                    }
                }
            }

            var pick_u: usize = max_objs;
            var pick_v: usize = max_objs;
            var best_score: u128 = 0;
            for (c_nodes) |u_| {
                const u: usize = u_;
                var rem = undec[u];
                while (rem != 0) {
                    const v: usize = @ctz(rem);
                    rem &= rem - 1;
                    if (v <= u) continue;
                    const score: u128 = @as(u128, self.conflict_dist[u][v]) + self.conflict_dist[v][u] + @max(lb[u], lb[v]) + 1;
                    if (score > best_score) {
                        best_score = score;
                        pick_u = u;
                        pick_v = v;
                    }
                }
            }

            if (pick_u == max_objs) {
                var cur_max: u128 = 0;
                for (c_nodes) |v_| {
                    const end_v = lb[v_] + self.obj_max_size[v_];
                    if (end_v > std.math.maxInt(u64)) return;
                    cur_max = @max(cur_max, end_v);
                }
                if (cur_max < self.best) {
                    self.best = cur_max;
                    self.found = true;
                    for (c_nodes) |v_| self.best_offsets[v_] = @intCast(lb[v_]);
                }
                return;
            }

            const u_bit = @as(u32, 1) << @as(u5, @intCast(pick_u));
            const v_bit = @as(u32, 1) << @as(u5, @intCast(pick_v));
            undec[pick_u] &= ~v_bit;
            undec[pick_v] &= ~u_bit;

            const uv_est = alignUpU128(lb[pick_u] + self.conflict_dist[pick_u][pick_v], self.obj_align[pick_v]) + self.obj_max_size[pick_v];
            const vu_est = alignUpU128(lb[pick_v] + self.conflict_dist[pick_v][pick_u], self.obj_align[pick_u]) + self.obj_max_size[pick_u];

            const dirs = if (uv_est <= vu_est) [2]bool{ true, false } else [2]bool{ false, true };
            for (dirs) |go_uv| {
                if (self.budget.global_hit_limit.* or self.budget.plan_hit_limit.*) return;
                if (self.budget.enable_pruning and self.found and self.best <= self.floor_bound) return;
                var next_out = out_e;
                var next_reach = reach;
                if (go_uv) {
                    if ((reach[pick_v] & u_bit) != 0) continue;
                    next_out[pick_u] |= v_bit;
                    for (c_nodes) |w_| if ((next_reach[w_] & u_bit) != 0) {
                        next_reach[w_] |= next_reach[pick_v];
                    };
                } else {
                    if ((reach[pick_u] & v_bit) != 0) continue;
                    next_out[pick_v] |= u_bit;
                    for (c_nodes) |w_| if ((next_reach[w_] & v_bit) != 0) {
                        next_reach[w_] |= next_reach[pick_u];
                    };
                }
                self.dfs(undec, next_out, next_reach, lb);
            }
        }
    };

    var final_obj_offsets: [max_objs]u64 = @splat(0);
    var overall_arena: u128 = 0;

    for (comp_order[0..num_comps]) |ci| {
        const cmask = comp_masks[ci];
        var c_nodes: [max_objs]u8 = @splat(0);
        var c_len: usize = 0;
        var rem = cmask;
        while (rem != 0) {
            const v: usize = @ctz(rem);
            rem &= rem - 1;
            c_nodes[c_len] = @intCast(v);
            c_len += 1;
        }
        if (c_len == 1) {
            const v: usize = c_nodes[0];
            if (@as(u128, obj_max_size[v]) >= strict_arena_limit) return null;
            final_obj_offsets[v] = 0;
            overall_arena = @max(overall_arena, obj_max_size[v]);
            continue;
        }

        var undec: [max_objs]u32 = @splat(0);
        const out_e: [max_objs]u32 = @splat(0);
        var reach: [max_objs]u32 = @splat(0);
        var lb: [max_objs]u128 = @splat(0);
        for (c_nodes[0..c_len]) |v_| {
            undec[v_] = adj[v_] & cmask;
            reach[v_] = @as(u32, 1) << @as(u5, @intCast(v_));
            lb[v_] = 0;
        }

        var solver = OrientSolver{
            .comp_mask = cmask,
            .comp_nodes = c_nodes,
            .comp_len = c_len,
            .obj_align = &obj_align,
            .obj_max_size = &obj_max_size,
            .conflict_dist = &conflict_dist,
            .budget = budget,
            .floor_bound = overall_arena,
            .best = strict_arena_limit,
        };
        solver.dfs(undec, out_e, reach, lb);
        if (!solver.found) return null;
        overall_arena = @max(overall_arena, solver.best);
        for (c_nodes[0..c_len]) |v_| final_obj_offsets[v_] = solver.best_offsets[v_];
    }

    if (overall_arena >= strict_arena_limit or overall_arena > std.math.maxInt(u64)) return null;

    var res = PlacementOutput{
        .arena_bytes = @intCast(overall_arena),
        .offsets = @splat(0),
        .scratch_offsets = @splat(0),
    };
    for (0..n) |u| {
        if (out_obj[u] != invalid) res.offsets[u] = final_obj_offsets[out_obj[u]];
        if (scr_obj[u] != invalid) res.scratch_offsets[u] = final_obj_offsets[scr_obj[u]];
    }
    return res;
}

/// Checks whether adding anti-dependency edges (`v -> u` for every consumer `v != u` of `p`
/// whenever `in_place[u] == p`) preserves acyclicity of the augmented dependency graph.
fn augmentedPlanAcyclic(comptime L: type, dag: *const lang.DagExpr(L), in_place: []const ?usize) bool {
    const n = dag.nodes.items.len;
    var edges: [max_vertices]u16 = @splat(0);
    var in_deg: [max_vertices]u32 = @splat(0);

    // Original DAG edges: child c -> consumer u.
    for (0..n) |u| {
        const kids = dag.nodes.items[u].children();
        for (kids) |c| {
            const p = c.index();
            const bit = @as(u16, 1) << @as(u4, @intCast(u));
            if ((edges[p] & bit) == 0) {
                edges[p] |= bit;
                in_deg[u] += 1;
            }
        }
    }
    // Anti-dependency edges: if `u` overwrites `p`, every other consumer `v != u` of `p` must precede `u`.
    for (0..n) |u| {
        if (in_place[u]) |p| {
            const u_bit = @as(u16, 1) << @as(u4, @intCast(u));
            for (0..n) |v| {
                if (v == u) continue;
                var consumes_p = false;
                for (dag.nodes.items[v].children()) |c| if (c.index() == p) {
                    consumes_p = true;
                    break;
                };
                if (consumes_p and (edges[v] & u_bit) == 0) {
                    edges[v] |= u_bit;
                    in_deg[u] += 1;
                }
            }
        }
    }

    var done: [max_vertices]bool = @splat(false);
    for (0..n) |_| {
        var found: ?usize = null;
        for (0..n) |u| if (!done[u] and in_deg[u] == 0) {
            found = u;
            break;
        };
        const u = found orelse return false;
        done[u] = true;
        var rem = edges[u];
        while (rem != 0) {
            const v: usize = @ctz(rem);
            rem &= rem - 1;
            in_deg[v] -= 1;
        }
    }
    return true;
}

const ScheduleState = struct {
    status: [max_vertices]u8 = @splat(0),
    live_out: [max_vertices]bool = @splat(false),
    starts: [max_vertices]Time = @splat(0),
    ends: [max_vertices]Time = @splat(0),
    lanes: [max_vertices]u8 = @splat(0),
    uses: [max_vertices]u32 = @splat(0),
    order: [max_vertices]u32 = @splat(invalid),
    started: usize = 0,
    done: usize = 0,
    now: Time = 0,
    positive_phase: bool = false,
    live_bytes: u64 = 0,
    live_regs: u32 = 0,
    live_vals: u32 = 0,
    peak_live_bytes: u64 = 0,
    peak_regs: u32 = 0,
    peak_vals: u32 = 0,
    events: u32 = 0,
};

/// Computes the tightest strict upper bound `< strict_arena_limit` on `arena_bytes`
/// such that any placement with `arena_bytes >= strict_arena_limit` is guaranteed
/// infeasible or strictly dominated by an existing frontier point.
fn computeStrictArenaLimit(
    comptime L: type,
    points: []const ArenaScheduleWitness(L),
    cfg: ArenaScheduleConfig,
    mk: f64,
    pr: u32,
    inplace_reuses: u32,
) u128 {
    var limit: u128 = @as(u128, cfg.arena_budget) + 1;
    if (!cfg.enable_dominance_pruning) return limit;
    for (points) |p| {
        const strictly_worse_other = switch (cfg.objectives) {
            .makespan_arena => p.metrics.base.makespan < mk,
            .makespan_arena_inplace => (p.metrics.base.makespan <= mk and p.metrics.inplace_reuses >= inplace_reuses) and
                (p.metrics.base.makespan < mk or p.metrics.inplace_reuses > inplace_reuses),
            .makespan_arena_regs => (p.metrics.base.makespan <= mk and p.metrics.base.peak_regs <= pr) and
                (p.metrics.base.makespan < mk or p.metrics.base.peak_regs < pr),
            .arena_only => false,
        };
        if (strictly_worse_other) {
            limit = @min(limit, @as(u128, p.metrics.arena_bytes));
        } else {
            const weakly_matched_other = switch (cfg.objectives) {
                .makespan_arena => p.metrics.base.makespan <= mk,
                .makespan_arena_inplace => p.metrics.base.makespan <= mk and p.metrics.inplace_reuses >= inplace_reuses,
                .makespan_arena_regs => p.metrics.base.makespan <= mk and p.metrics.base.peak_regs <= pr,
                .arena_only => true,
            };
            if (weakly_matched_other) {
                limit = @min(limit, @as(u128, p.metrics.arena_bytes) + 1);
            }
        }
    }
    return limit;
}

/// Exact bounded Pareto B&B over multi-lane schedules (`M = 1..8`), zero-copy in-place
/// buffer aliasing (`in_place_input_mask`), and exact contiguous aligned arena placement.
pub fn extractArenaParetoOptimal(
    comptime L: type,
    comptime CF: type,
    a: A,
    dag: *const lang.DagExpr(L),
    cf: *const CF,
    config: ArenaScheduleConfig,
) ArenaError!ArenaParetoResult(L) {
    try config.validate();
    const n = dag.nodes.items.len;
    if (n == 0 or n > config.max_vertices or n > max_vertices) return error.GraphTooLarge;

    var topo: [max_vertices]u32 = undefined;
    try topology(L, dag, &topo);
    var models: [max_vertices]ArenaNodeModel = undefined;
    try readArenaNodeModels(L, CF, dag, cf, config, &models);

    var pinned: [max_vertices]bool = @splat(false);
    for (dag.roots.items) |r| pinned[r.index()] = true;

    const Runner = struct {
        a: A,
        dag: *const lang.DagExpr(L),
        cf: *const CF,
        cfg: ArenaScheduleConfig,
        models: []const ArenaNodeModel,
        pinned: *const [max_vertices]bool,
        points: std.ArrayList(ArenaScheduleWitness(L)) = .empty,
        expansions: usize = 0,
        states: usize = 0,
        placement_states: usize = 0,
        plan_states: usize = 0,
        plan_hit_limit: bool = false,
        any_plan_hit_limit: bool = false,
        global_hit_limit: bool = false,
        hit_limit: bool = false,
        frontier_truncated: bool = false,
        precision: bool = false,
        pruned_budget: usize = 0,
        pruned_dominated: usize = 0,

        fn sort(self: *@This()) void {
            std.mem.sort(ArenaScheduleWitness(L), self.points.items, {}, struct {
                fn lt(_: void, x: ArenaScheduleWitness(L), y: ArenaScheduleWitness(L)) bool {
                    return arenaBetterMetrics(x.metrics, y.metrics);
                }
            }.lt);
        }

        fn addPoint(
            self: *@This(),
            in_place: []const ?usize,
            inplace_reuses: u32,
            s: ScheduleState,
        ) ArenaError!void {
            const n_nodes = self.dag.nodes.items.len;
            var cost: Time = 0;
            for (0..n_nodes) |u| {
                cost = try addTime(cost, try timeUnits(self.models[u].hw.onLane(s.lanes[u])));
                const kids = self.dag.nodes.items[u].children();
                for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) {
                    const v = c.index();
                    const delay = try self.cfg.transfers.transferLatency(s.lanes[v], s.lanes[u], self.models[v].hw.out_bytes);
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
            if (self.cfg.makespan_budget) |mb| if (mk > mb) {
                self.pruned_budget += 1;
                return;
            };

            const strict_limit = computeStrictArenaLimit(L, self.points.items, self.cfg, mk, s.peak_regs, inplace_reuses);
            if (@as(u128, s.peak_live_bytes) >= strict_limit) {
                if (@as(u128, s.peak_live_bytes) > self.cfg.arena_budget) {
                    self.pruned_budget += 1;
                } else {
                    self.pruned_dominated += 1;
                }
                return;
            }

            const placed = placeArenaExact(
                L,
                self.dag,
                self.models,
                self.pinned,
                s.starts[0..n_nodes],
                s.ends[0..n_nodes],
                s.order[0..n_nodes],
                in_place,
                strict_limit,
                .{
                    .total_states = &self.states,
                    .plan_states = &self.plan_states,
                    .placement_states = &self.placement_states,
                    .plan_hit_limit = &self.plan_hit_limit,
                    .global_hit_limit = &self.global_hit_limit,
                    .hit_limit = &self.hit_limit,
                    .max_total_states = self.cfg.max_total_states,
                    .max_plan_states = self.cfg.max_plan_states,
                    .enable_pruning = self.cfg.enable_dominance_pruning,
                },
            ) orelse {
                if (self.plan_hit_limit) self.any_plan_hit_limit = true;
                return;
            };
            if (self.plan_hit_limit) self.any_plan_hit_limit = true;

            if (placed.arena_bytes > self.cfg.arena_budget) {
                self.pruned_budget += 1;
                return;
            }
            const metrics = ArenaScheduleMetrics{
                .base = .{
                    .makespan = mk,
                    .cost = total,
                    .peak_bytes = s.peak_live_bytes,
                    .peak_regs = s.peak_regs,
                    .peak_live_values = s.peak_vals,
                    .sync_events = s.events,
                },
                .arena_bytes = placed.arena_bytes,
                .peak_live_bytes = s.peak_live_bytes,
                .fragmentation_bytes = placed.arena_bytes - s.peak_live_bytes,
                .inplace_reuses = inplace_reuses,
            };
            for (self.points.items) |p| if (arenaDominatesOrWinsTie(self.cfg.objectives, p.metrics, metrics)) {
                self.pruned_dominated += 1;
                return;
            };

            var aligned_sizes: [max_vertices]u64 = undefined;
            var scr_aligned_sizes: [max_vertices]u64 = undefined;
            for (0..n_nodes) |u| {
                aligned_sizes[u] = self.models[u].aligned_out_bytes;
                scr_aligned_sizes[u] = self.models[u].aligned_scr_bytes;
            }

            const borrowed = ArenaScheduleWitness(L){
                .source = self.dag.*,
                .starts = @constCast(s.starts[0..n_nodes]),
                .ends = @constCast(s.ends[0..n_nodes]),
                .lanes = @constCast(s.lanes[0..n_nodes]),
                .order = @constCast(s.order[0..n_nodes]),
                .offsets = @constCast(placed.offsets[0..n_nodes]),
                .aligned_sizes = aligned_sizes[0..n_nodes],
                .scratch_offsets = @constCast(placed.scratch_offsets[0..n_nodes]),
                .scratch_aligned_sizes = scr_aligned_sizes[0..n_nodes],
                .in_place_source_idx = @constCast(in_place),
                .metrics = metrics,
                .witness_validated = true,
            };
            _ = try verifyArenaScheduleStrict(L, CF, self.a, self.dag, self.cf, &borrowed, self.cfg);

            var source = try cloneDag(L, self.a, self.dag);
            errdefer source.deinit(self.a);
            const starts = try self.a.dupe(Time, s.starts[0..n_nodes]);
            errdefer self.a.free(starts);
            const ends = try self.a.dupe(Time, s.ends[0..n_nodes]);
            errdefer self.a.free(ends);
            const lanes = try self.a.dupe(u8, s.lanes[0..n_nodes]);
            errdefer self.a.free(lanes);
            const order = try self.a.dupe(u32, s.order[0..n_nodes]);
            errdefer self.a.free(order);
            const offsets = try self.a.dupe(u64, placed.offsets[0..n_nodes]);
            errdefer self.a.free(offsets);
            const asizes = try self.a.dupe(u64, aligned_sizes[0..n_nodes]);
            errdefer self.a.free(asizes);
            const soffsets = try self.a.dupe(u64, placed.scratch_offsets[0..n_nodes]);
            errdefer self.a.free(soffsets);
            const sasizes = try self.a.dupe(u64, scr_aligned_sizes[0..n_nodes]);
            errdefer self.a.free(sasizes);
            const ip = try self.a.dupe(?usize, in_place);
            errdefer self.a.free(ip);

            try self.points.ensureUnusedCapacity(self.a, 1);
            var keep: usize = 0;
            for (self.points.items) |*p| {
                if (arenaDominatesOrWinsTie(self.cfg.objectives, metrics, p.metrics)) {
                    p.deinit(self.a);
                } else {
                    self.points.items[keep] = p.*;
                    keep += 1;
                }
            }
            self.points.items.len = keep;
            self.points.appendAssumeCapacity(.{
                .source = source,
                .starts = starts,
                .ends = ends,
                .lanes = lanes,
                .order = order,
                .offsets = offsets,
                .aligned_sizes = asizes,
                .scratch_offsets = soffsets,
                .scratch_aligned_sizes = sasizes,
                .in_place_source_idx = ip,
                .metrics = metrics,
                .witness_validated = true,
            });
            if (self.cfg.max_frontier_points != 0 and self.points.items.len > self.cfg.max_frontier_points) {
                self.frontier_truncated = true;
                self.sort();
                for (self.points.items[self.cfg.max_frontier_points..]) |*p| p.deinit(self.a);
                self.points.items.len = self.cfg.max_frontier_points;
            }
        }

        fn ready(self: *const @This(), in_place: []const ?usize, s: ScheduleState, u: usize) bool {
            if (s.status[u] != 0) return false;
            for (self.dag.nodes.items[u].children()) |c| if (s.status[c.index()] != 2) return false;
            if (in_place[u]) |p| if (s.uses[p] != 1) return false;
            return true;
        }

        fn arrival(self: *const @This(), s: ScheduleState, u: usize, l: u8) ArenaError!Time {
            var time: Time = 0;
            for (self.dag.nodes.items[u].children()) |c| {
                const v = c.index();
                const delay = try self.cfg.transfers.transferLatency(s.lanes[v], l, self.models[v].hw.out_bytes);
                time = @max(time, try addTime(s.ends[v], try timeUnits(delay)));
            }
            return time;
        }

        fn finish(self: *const @This(), in_place: []const ?usize, s: *ScheduleState, u: usize) void {
            s.status[u] = 2;
            s.done += 1;
            s.live_bytes -= self.models[u].aligned_scr_bytes;
            s.live_regs -= self.models[u].hw.scr_regs;
            const kids = self.dag.nodes.items[u].children();
            for (kids, 0..) |c, i| {
                if (std.mem.indexOfScalar(Id, kids[0..i], c) != null) continue;
                const p = c.index();
                s.uses[p] -= 1;
                if (s.uses[p] == 0 and !self.pinned[p]) {
                    s.live_out[p] = false;
                    s.live_regs -= self.models[p].hw.out_regs;
                    s.live_vals -= 1;
                    if (in_place[u] != null and in_place[u].? == p) {
                        s.live_bytes -= (self.models[p].aligned_out_bytes - self.models[u].aligned_out_bytes);
                    } else {
                        s.live_bytes -= self.models[p].aligned_out_bytes;
                    }
                }
            }
            if (s.uses[u] == 0 and !self.pinned[u]) {
                s.live_out[u] = false;
                s.live_bytes -= self.models[u].aligned_out_bytes;
                s.live_regs -= self.models[u].hw.out_regs;
                s.live_vals -= 1;
            }
        }

        fn scheduleDfs(
            self: *@This(),
            in_place: []const ?usize,
            inplace_reuses: u32,
            s: ScheduleState,
        ) ArenaError!void {
            if (self.global_hit_limit or self.plan_hit_limit) return;
            if (self.cfg.max_total_states != 0 and self.states >= self.cfg.max_total_states) {
                self.hit_limit = true;
                self.global_hit_limit = true;
                return;
            }
            if (self.cfg.max_plan_states != 0 and self.plan_states >= self.cfg.max_plan_states) {
                self.hit_limit = true;
                self.plan_hit_limit = true;
                self.any_plan_hit_limit = true;
                return;
            }
            self.states += 1;
            self.plan_states += 1;

            const n_nodes = self.dag.nodes.items.len;
            if (s.done == n_nodes) return self.addPoint(in_place, inplace_reuses, s);

            var lb = s.now;
            var lower_b: u128 = s.peak_live_bytes;
            var lower_r: u64 = s.peak_regs;
            for (0..n_nodes) |u| if (s.status[u] == 0) {
                const md = self.models[u];
                var dur_min: Time = std.math.maxInt(Time);
                for (0..self.cfg.num_lanes) |l| if (md.hw.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l))) != 0) {
                    dur_min = @min(dur_min, try timeUnits(md.hw.onLane(@intCast(l))));
                };
                lb = @max(lb, try addTime(s.now, dur_min));

                var req_b: u128 = @as(u128, md.aligned_scr_bytes) + (if (in_place[u] != null) @as(u64, 0) else md.aligned_out_bytes);
                var req_r: u64 = @as(u64, md.hw.out_regs) + md.hw.scr_regs;
                const kids = self.dag.nodes.items[u].children();
                for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) {
                    const v = c.index();
                    req_b += self.models[v].aligned_out_bytes;
                    req_r += self.models[v].hw.out_regs;
                };
                lower_b = @max(lower_b, req_b);
                lower_r = @max(lower_r, req_r);
            };
            for (0..n_nodes) |u| if (s.status[u] == 1) {
                lb = @max(lb, s.ends[u]);
            };
            const lb_float = timeFloat(lb) catch {
                self.precision = true;
                return;
            };
            if (lower_b > self.cfg.arena_budget or
                lower_b > self.cfg.memory_budget or
                lower_r > self.cfg.register_budget or
                (self.cfg.makespan_budget != null and lb_float > self.cfg.makespan_budget.?))
            {
                self.pruned_budget += 1;
                return;
            }
            if (self.cfg.enable_dominance_pruning) {
                for (self.points.items) |p| {
                    if (strictlyDominatesLowerBound(self.cfg.objectives, p.metrics, lb_float, lower_b, lower_r, inplace_reuses)) {
                        self.pruned_dominated += 1;
                        return;
                    }
                }
            }

            for (0..n_nodes) |u| {
                if (!self.ready(in_place, s, u)) continue;
                const md = self.models[u];
                for (0..self.cfg.num_lanes) |l_| {
                    const l: u8 = @intCast(l_);
                    if ((md.hw.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l)))) == 0) continue;
                    var occupied = false;
                    for (0..n_nodes) |v| if (s.status[v] == 1 and s.lanes[v] == l) {
                        occupied = true;
                        break;
                    };
                    if (occupied or try self.arrival(s, u, l) > s.now) continue;
                    const duration = try timeUnits(md.hw.onLane(l));
                    if (duration == 0 and s.positive_phase) continue;

                    const added_out: u64 = if (in_place[u] != null) 0 else md.aligned_out_bytes;
                    const nb: u128 = @as(u128, s.live_bytes) + added_out + md.aligned_scr_bytes;
                    const nr: u64 = @as(u64, s.live_regs) + md.hw.out_regs + md.hw.scr_regs;
                    const nv: u64 = @as(u64, s.live_vals) + 1;
                    if (nb > self.cfg.arena_budget or nb > self.cfg.memory_budget or nr > self.cfg.register_budget or nv > self.cfg.max_live_values) {
                        self.pruned_budget += 1;
                        continue;
                    }

                    var q = s;
                    const kids = self.dag.nodes.items[u].children();
                    if (self.cfg.transfers.active()) {
                        for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null and s.lanes[c.index()] != l) {
                            q.events += 1;
                        };
                    }
                    if (self.cfg.transfers.max_sync_events) |cap| if (q.events > cap) {
                        self.pruned_budget += 1;
                        continue;
                    };
                    q.status[u] = 1;
                    q.live_out[u] = true;
                    q.starts[u] = s.now;
                    q.ends[u] = try addTime(s.now, duration);
                    q.lanes[u] = l;
                    q.order[q.started] = @intCast(u);
                    q.started += 1;
                    q.live_bytes = @intCast(nb);
                    q.live_regs = @intCast(nr);
                    q.live_vals = @intCast(nv);
                    q.peak_live_bytes = @max(q.peak_live_bytes, q.live_bytes);
                    q.peak_regs = @max(q.peak_regs, q.live_regs);
                    q.peak_vals = @max(q.peak_vals, q.live_vals);
                    if (duration == 0) self.finish(in_place, &q, u) else q.positive_phase = true;
                    try self.scheduleDfs(in_place, inplace_reuses, q);
                    if (self.global_hit_limit or self.plan_hit_limit) return;
                }
            }

            var next: ?Time = null;
            for (0..n_nodes) |u| {
                if (s.status[u] == 1) next = if (next) |old| @min(old, s.ends[u]) else s.ends[u];
                if (self.ready(in_place, s, u)) {
                    const lmask = self.models[u].hw.lane_mask;
                    for (0..self.cfg.num_lanes) |l| {
                        if ((lmask & (@as(u8, 1) << @as(u3, @intCast(l)))) == 0) continue;
                        const arrival_time = try self.arrival(s, u, @intCast(l));
                        if (arrival_time > s.now) next = if (next) |old| @min(old, arrival_time) else arrival_time;
                    }
                }
            }
            if (next) |time| {
                if (time <= s.now) return error.InvalidSchedule;
                var q = s;
                q.now = time;
                q.positive_phase = false;
                for (0..n_nodes) |u| if (q.status[u] == 1 and q.ends[u] == time) self.finish(in_place, &q, u);
                try self.scheduleDfs(in_place, inplace_reuses, q);
            }
        }

        fn evaluatePlan(self: *@This(), in_place: []const ?usize, inplace_reuses: u32) ArenaError!void {
            if (self.global_hit_limit) return;
            if (!augmentedPlanAcyclic(L, self.dag, in_place)) return;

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

            const n_nodes = self.dag.nodes.items.len;
            var s = ScheduleState{};
            for (0..n_nodes) |u| {
                const kids = self.dag.nodes.items[u].children();
                for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) {
                    s.uses[c.index()] += 1;
                };
            }
            try self.scheduleDfs(in_place, inplace_reuses, s);
        }

        fn enumeratePlans(
            self: *@This(),
            u: usize,
            in_place: *[max_vertices]?usize,
            used_as_source: *[max_vertices]bool,
            inplace_reuses: u32,
        ) ArenaError!void {
            if (self.global_hit_limit) return;
            const n_nodes = self.dag.nodes.items.len;
            if (u == n_nodes) {
                return self.evaluatePlan(in_place[0..n_nodes], inplace_reuses);
            }

            if (self.cfg.allow_in_place and self.models[u].in_place_input_mask != 0 and self.models[u].aligned_out_bytes > 0) {
                const kids = self.dag.nodes.items[u].children();
                for (kids, 0..) |c, ci| {
                    if (ci >= 64) break;
                    if ((self.models[u].in_place_input_mask & (@as(u64, 1) << @as(u6, @intCast(ci)))) == 0) continue;
                    const p = c.index();
                    if (used_as_source[p]) continue;
                    if (!staticInPlaceEligible(L, self.dag, self.models, self.pinned, u, p)) continue;
                    in_place[u] = p;
                    used_as_source[p] = true;
                    try self.enumeratePlans(u + 1, in_place, used_as_source, inplace_reuses + 1);
                    used_as_source[p] = false;
                    in_place[u] = null;
                    if (self.global_hit_limit) return;
                }
            }

            in_place[u] = null;
            try self.enumeratePlans(u + 1, in_place, used_as_source, inplace_reuses);
        }
    };

    var runner = Runner{
        .a = a,
        .dag = dag,
        .cf = cf,
        .cfg = config,
        .models = models[0..n],
        .pinned = &pinned,
    };
    errdefer {
        for (runner.points.items) |*p| p.deinit(a);
        runner.points.deinit(a);
    }

    var ip: [max_vertices]?usize = @splat(null);
    var used_src: [max_vertices]bool = @splat(false);
    try runner.enumeratePlans(0, &ip, &used_src, 0);
    runner.sort();

    // Conservative `is_exact` / `search_complete`: ANY positive state cap clears `is_exact`
    // even if not hit, matching G34–G38 & docs/g39-arena-packing-tensor-layout.md verbatim.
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
        .placement_states = runner.placement_states,
        .pruned_budget = runner.pruned_budget,
        .pruned_dominated = runner.pruned_dominated,
    };
}

/// Exact contiguous aligned arena placement + zero-copy in-place aliasing optimization
/// for an ALREADY-SCHEDULED multi-lane DAG (`starts`, `ends`, `lanes`, `order`).
/// Validates schedule legality, enumerates all compatible in-place reuse plans, solves
/// exact aligned arena offsets, and verifies every witness via `verifyArenaScheduleStrict`.
pub fn extractArenaPlacementForSchedule(
    comptime L: type,
    comptime CF: type,
    a: A,
    dag: *const lang.DagExpr(L),
    cf: *const CF,
    starts: []const Time,
    ends: []const Time,
    lanes: []const u8,
    order: []const u32,
    config: ArenaScheduleConfig,
) ArenaError!ArenaParetoResult(L) {
    try config.validate();
    const n = dag.nodes.items.len;
    if (n == 0 or n > config.max_vertices or n > max_vertices) return error.GraphTooLarge;
    if (starts.len != n or ends.len != n or lanes.len != n or order.len != n) return error.InvalidSchedule;

    var topo: [max_vertices]u32 = undefined;
    try topology(L, dag, &topo);
    var models: [max_vertices]ArenaNodeModel = undefined;
    try readArenaNodeModels(L, CF, dag, cf, config, &models);

    var seen: [max_vertices]bool = @splat(false);
    var rank: [max_vertices]u32 = undefined;
    var previous: Time = 0;
    var positives = false;
    for (order, 0..) |u, pos| {
        if (u >= n or seen[u]) return error.InvalidSchedule;
        seen[u] = true;
        rank[u] = @intCast(pos);
        if (pos > 0 and starts[u] < previous) return error.InvalidSchedule;
        if (starts[u] != previous) positives = false;
        const zero = ends[u] == starts[u];
        if (zero and positives) return error.InvalidSchedule;
        if (!zero) positives = true;
        previous = starts[u];
    }

    var pinned: [max_vertices]bool = @splat(false);
    for (dag.roots.items) |r| pinned[r.index()] = true;

    var init_uses: [max_vertices]u32 = @splat(0);
    var cost: Time = 0;
    var events: u32 = 0;
    var makespan: Time = 0;
    for (0..n) |u| {
        const md = models[u];
        const l = lanes[u];
        if (l >= config.num_lanes or (md.hw.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l)))) == 0) return error.StreamMaskViolation;
        const d = try timeUnits(md.hw.onLane(l));
        if (ends[u] != try addTime(starts[u], d)) return error.InvalidSchedule;
        cost = try addTime(cost, d);
        makespan = @max(makespan, ends[u]);
        const kids = dag.nodes.items[u].children();
        for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) {
            const v = c.index();
            init_uses[v] += 1;
            const delay = try timeUnits(try config.transfers.transferLatency(lanes[v], l, models[v].hw.out_bytes));
            const ready_at = try addTime(ends[v], delay);
            if (starts[u] < ready_at or (ends[v] == starts[u] and starts[v] == starts[u] and rank[v] >= rank[u])) return error.DependencyViolation;
            cost = try addTime(cost, delay);
            if (config.transfers.active() and lanes[v] != l) events += 1;
        };
    }

    var event_times: [2 * max_vertices]Time = undefined;
    for (0..n) |u| {
        event_times[2 * u] = starts[u];
        event_times[2 * u + 1] = ends[u];
    }
    std.mem.sort(Time, event_times[0 .. 2 * n], {}, std.sort.asc(Time));

    var status: [max_vertices]u8 = @splat(0);
    var live_out: [max_vertices]bool = @splat(false);
    var occupied: [8]u32 = @splat(invalid);
    var uses = init_uses;
    var dying_mask: [max_vertices]u16 = @splat(0);
    var live_regs: u32 = 0;
    var live_vals: u32 = 0;
    var peak_regs: u32 = 0;
    var peak_vals: u32 = 0;

    const ReplayFinish = struct {
        fn run(u: usize, d: *const lang.DagExpr(L), ms: []const ArenaNodeModel, st: *[max_vertices]u8, lout: *[max_vertices]bool, us: *[max_vertices]u32, pin: *const [max_vertices]bool, lr: *u32, lv: *u32) void {
            st[u] = 2;
            lr.* -= ms[u].hw.scr_regs;
            const kids = d.nodes.items[u].children();
            for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) {
                const p = c.index();
                us[p] -= 1;
                if (us[p] == 0 and !pin[p]) {
                    lout[p] = false;
                    lr.* -= ms[p].hw.out_regs;
                    lv.* -= 1;
                }
            };
            if (us[u] == 0 and !pin[u]) {
                lout[u] = false;
                lr.* -= ms[u].hw.out_regs;
                lv.* -= 1;
            }
        }
    };

    for (event_times[0 .. 2 * n], 0..) |time, idx| {
        if (idx > 0 and time == event_times[idx - 1]) continue;
        for (0..n) |u| if (status[u] == 1 and ends[u] == time) {
            occupied[lanes[u]] = invalid;
            ReplayFinish.run(u, dag, models[0..n], &status, &live_out, &uses, &pinned, &live_regs, &live_vals);
        };
        for (order) |u_| if (starts[u_] == time) {
            const u: usize = u_;
            if (status[u] != 0 or occupied[lanes[u]] != invalid) return error.StreamOverlapViolation;
            const kids = dag.nodes.items[u].children();
            for (kids) |c| {
                const p = c.index();
                if (status[p] != 2 or !live_out[p]) return error.DependencyViolation;
                if (uses[p] == 1 and !pinned[p]) dying_mask[u] |= @as(u16, 1) << @as(u4, @intCast(p));
            }
            const nr: u64 = @as(u64, live_regs) + models[u].hw.out_regs + models[u].hw.scr_regs;
            const nv: u64 = @as(u64, live_vals) + 1;
            if (nr > config.register_budget or nv > config.max_live_values) return error.InfeasibleBudget;
            live_regs = @intCast(nr);
            live_vals = @intCast(nv);
            peak_regs = @max(peak_regs, live_regs);
            peak_vals = @max(peak_vals, live_vals);
            status[u] = 1;
            live_out[u] = true;
            occupied[lanes[u]] = u_;
            if (ends[u] == time) {
                occupied[lanes[u]] = invalid;
                ReplayFinish.run(u, dag, models[0..n], &status, &live_out, &uses, &pinned, &live_regs, &live_vals);
            }
        };
    }
    for (status[0..n]) |st| if (st != 2) return error.InvalidSchedule;

    const mk = try timeFloat(makespan);
    const total_cost = try timeFloat(cost);
    if (config.transfers.max_sync_events) |cap| if (events > cap) {
        return .{
            .points = try a.alloc(ArenaScheduleWitness(L), 0),
            .is_exact = config.max_plan_states == 0 and config.max_total_states == 0,
            .search_complete = config.max_plan_states == 0 and config.max_total_states == 0,
            .pruned_budget = 1,
        };
    };
    if (config.makespan_budget) |mb| if (mk > mb) {
        return .{
            .points = try a.alloc(ArenaScheduleWitness(L), 0),
            .is_exact = config.max_plan_states == 0 and config.max_total_states == 0,
            .search_complete = config.max_plan_states == 0 and config.max_total_states == 0,
            .pruned_budget = 1,
        };
    };

    const FixedRunner = struct {
        a: A,
        dag: *const lang.DagExpr(L),
        cf: *const CF,
        cfg: ArenaScheduleConfig,
        models: []const ArenaNodeModel,
        pinned: *const [max_vertices]bool,
        dying_mask: *const [max_vertices]u16,
        starts: []const Time,
        ends: []const Time,
        lanes: []const u8,
        order: []const u32,
        event_times: []const Time,
        init_uses: [max_vertices]u32,
        mk: f64,
        total_cost: f64,
        peak_regs: u32,
        peak_vals: u32,
        events: u32,
        points: std.ArrayList(ArenaScheduleWitness(L)) = .empty,
        expansions: usize = 0,
        states: usize = 0,
        placement_states: usize = 0,
        plan_states: usize = 0,
        plan_hit_limit: bool = false,
        any_plan_hit_limit: bool = false,
        global_hit_limit: bool = false,
        hit_limit: bool = false,
        frontier_truncated: bool = false,
        pruned_budget: usize = 0,
        pruned_dominated: usize = 0,

        fn sort(self: *@This()) void {
            std.mem.sort(ArenaScheduleWitness(L), self.points.items, {}, struct {
                fn lt(_: void, x: ArenaScheduleWitness(L), y: ArenaScheduleWitness(L)) bool {
                    return arenaBetterMetrics(x.metrics, y.metrics);
                }
            }.lt);
        }

        fn computePeakLive(self: *const @This(), in_place: []const ?usize) ?u64 {
            const n_nodes = self.dag.nodes.items.len;
            var st: [max_vertices]u8 = @splat(0);
            var us = self.init_uses;
            var lb: u64 = 0;
            var peak: u64 = 0;
            const Fin = struct {
                fn run(u: usize, d: *const lang.DagExpr(L), ms: []const ArenaNodeModel, ip: []const ?usize, st_a: *[max_vertices]u8, us_a: *[max_vertices]u32, pin: *const [max_vertices]bool, cur: *u64) void {
                    st_a[u] = 2;
                    cur.* -= ms[u].aligned_scr_bytes;
                    const kids = d.nodes.items[u].children();
                    for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) {
                        const p = c.index();
                        us_a[p] -= 1;
                        if (us_a[p] == 0 and !pin[p]) {
                            if (ip[u] != null and ip[u].? == p) {
                                cur.* -= (ms[p].aligned_out_bytes - ms[u].aligned_out_bytes);
                            } else {
                                cur.* -= ms[p].aligned_out_bytes;
                            }
                        }
                    };
                    if (us_a[u] == 0 and !pin[u]) cur.* -= ms[u].aligned_out_bytes;
                }
            };
            for (self.event_times, 0..) |time, idx| {
                if (idx > 0 and time == self.event_times[idx - 1]) continue;
                for (0..n_nodes) |u| if (st[u] == 1 and self.ends[u] == time) {
                    Fin.run(u, self.dag, self.models, in_place, &st, &us, self.pinned, &lb);
                };
                for (self.order) |u_| if (self.starts[u_] == time) {
                    const u: usize = u_;
                    const add_out: u64 = if (in_place[u] != null) 0 else self.models[u].aligned_out_bytes;
                    const nb: u128 = @as(u128, lb) + add_out + self.models[u].aligned_scr_bytes;
                    if (nb > self.cfg.memory_budget or nb > self.cfg.arena_budget) return null;
                    lb = @intCast(nb);
                    peak = @max(peak, lb);
                    st[u] = 1;
                    if (self.ends[u] == time) Fin.run(u, self.dag, self.models, in_place, &st, &us, self.pinned, &lb);
                };
            }
            return peak;
        }

        fn evalPlan(self: *@This(), in_place: []const ?usize, inplace_reuses: u32) ArenaError!void {
            if (self.global_hit_limit) return;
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

            const peak_live = self.computePeakLive(in_place) orelse {
                self.pruned_budget += 1;
                return;
            };
            const strict_limit = computeStrictArenaLimit(L, self.points.items, self.cfg, self.mk, self.peak_regs, inplace_reuses);
            if (@as(u128, peak_live) >= strict_limit) {
                self.pruned_dominated += 1;
                return;
            }
            const placed = placeArenaExact(
                L,
                self.dag,
                self.models,
                self.pinned,
                self.starts,
                self.ends,
                self.order,
                in_place,
                strict_limit,
                .{
                    .total_states = &self.states,
                    .plan_states = &self.plan_states,
                    .placement_states = &self.placement_states,
                    .plan_hit_limit = &self.plan_hit_limit,
                    .global_hit_limit = &self.global_hit_limit,
                    .hit_limit = &self.hit_limit,
                    .max_total_states = self.cfg.max_total_states,
                    .max_plan_states = self.cfg.max_plan_states,
                    .enable_pruning = self.cfg.enable_dominance_pruning,
                },
            ) orelse {
                if (self.plan_hit_limit) self.any_plan_hit_limit = true;
                return;
            };
            if (self.plan_hit_limit) self.any_plan_hit_limit = true;

            const metrics = ArenaScheduleMetrics{
                .base = .{
                    .makespan = self.mk,
                    .cost = self.total_cost,
                    .peak_bytes = peak_live,
                    .peak_regs = self.peak_regs,
                    .peak_live_values = self.peak_vals,
                    .sync_events = self.events,
                },
                .arena_bytes = placed.arena_bytes,
                .peak_live_bytes = peak_live,
                .fragmentation_bytes = placed.arena_bytes - peak_live,
                .inplace_reuses = inplace_reuses,
            };
            for (self.points.items) |p| if (arenaDominatesOrWinsTie(self.cfg.objectives, p.metrics, metrics)) {
                self.pruned_dominated += 1;
                return;
            };

            const n_nodes = self.dag.nodes.items.len;
            var aligned_sizes: [max_vertices]u64 = undefined;
            var scr_aligned_sizes: [max_vertices]u64 = undefined;
            for (0..n_nodes) |u| {
                aligned_sizes[u] = self.models[u].aligned_out_bytes;
                scr_aligned_sizes[u] = self.models[u].aligned_scr_bytes;
            }
            const borrowed = ArenaScheduleWitness(L){
                .source = self.dag.*,
                .starts = @constCast(self.starts),
                .ends = @constCast(self.ends),
                .lanes = @constCast(self.lanes),
                .order = @constCast(self.order),
                .offsets = @constCast(placed.offsets[0..n_nodes]),
                .aligned_sizes = aligned_sizes[0..n_nodes],
                .scratch_offsets = @constCast(placed.scratch_offsets[0..n_nodes]),
                .scratch_aligned_sizes = scr_aligned_sizes[0..n_nodes],
                .in_place_source_idx = @constCast(in_place),
                .metrics = metrics,
                .witness_validated = true,
            };
            _ = try verifyArenaScheduleStrict(L, CF, self.a, self.dag, self.cf, &borrowed, self.cfg);

            var source = try cloneDag(L, self.a, self.dag);
            errdefer source.deinit(self.a);
            const s_dup = try self.a.dupe(Time, self.starts);
            errdefer self.a.free(s_dup);
            const e_dup = try self.a.dupe(Time, self.ends);
            errdefer self.a.free(e_dup);
            const l_dup = try self.a.dupe(u8, self.lanes);
            errdefer self.a.free(l_dup);
            const o_dup = try self.a.dupe(u32, self.order);
            errdefer self.a.free(o_dup);
            const off_dup = try self.a.dupe(u64, placed.offsets[0..n_nodes]);
            errdefer self.a.free(off_dup);
            const as_dup = try self.a.dupe(u64, aligned_sizes[0..n_nodes]);
            errdefer self.a.free(as_dup);
            const soff_dup = try self.a.dupe(u64, placed.scratch_offsets[0..n_nodes]);
            errdefer self.a.free(soff_dup);
            const sas_dup = try self.a.dupe(u64, scr_aligned_sizes[0..n_nodes]);
            errdefer self.a.free(sas_dup);
            const ip_dup = try self.a.dupe(?usize, in_place);
            errdefer self.a.free(ip_dup);

            try self.points.ensureUnusedCapacity(self.a, 1);
            var keep: usize = 0;
            for (self.points.items) |*p| {
                if (arenaDominatesOrWinsTie(self.cfg.objectives, metrics, p.metrics)) {
                    p.deinit(self.a);
                } else {
                    self.points.items[keep] = p.*;
                    keep += 1;
                }
            }
            self.points.items.len = keep;
            self.points.appendAssumeCapacity(.{
                .source = source,
                .starts = s_dup,
                .ends = e_dup,
                .lanes = l_dup,
                .order = o_dup,
                .offsets = off_dup,
                .aligned_sizes = as_dup,
                .scratch_offsets = soff_dup,
                .scratch_aligned_sizes = sas_dup,
                .in_place_source_idx = ip_dup,
                .metrics = metrics,
                .witness_validated = true,
            });
            if (self.cfg.max_frontier_points != 0 and self.points.items.len > self.cfg.max_frontier_points) {
                self.frontier_truncated = true;
                self.sort();
                for (self.points.items[self.cfg.max_frontier_points..]) |*p| p.deinit(self.a);
                self.points.items.len = self.cfg.max_frontier_points;
            }
        }

        fn enumerate(self: *@This(), u: usize, in_place: *[max_vertices]?usize, inplace_reuses: u32) ArenaError!void {
            if (self.global_hit_limit) return;
            const n_nodes = self.dag.nodes.items.len;
            if (u == n_nodes) return self.evalPlan(in_place[0..n_nodes], inplace_reuses);
            if (self.cfg.allow_in_place and self.models[u].in_place_input_mask != 0 and self.models[u].aligned_out_bytes > 0) {
                const kids = self.dag.nodes.items[u].children();
                for (kids, 0..) |c, ci| {
                    if (ci >= 64) break;
                    if ((self.models[u].in_place_input_mask & (@as(u64, 1) << @as(u6, @intCast(ci)))) == 0) continue;
                    const p = c.index();
                    if ((self.dying_mask[u] & (@as(u16, 1) << @as(u4, @intCast(p)))) == 0) continue;
                    if (!staticInPlaceEligible(L, self.dag, self.models, self.pinned, u, p)) continue;
                    in_place[u] = p;
                    try self.enumerate(u + 1, in_place, inplace_reuses + 1);
                    in_place[u] = null;
                    if (self.global_hit_limit) return;
                }
            }
            in_place[u] = null;
            try self.enumerate(u + 1, in_place, inplace_reuses);
        }
    };

    var runner = FixedRunner{
        .a = a,
        .dag = dag,
        .cf = cf,
        .cfg = config,
        .models = models[0..n],
        .pinned = &pinned,
        .dying_mask = &dying_mask,
        .starts = starts,
        .ends = ends,
        .lanes = lanes,
        .order = order,
        .event_times = event_times[0 .. 2 * n],
        .init_uses = init_uses,
        .mk = mk,
        .total_cost = total_cost,
        .peak_regs = peak_regs,
        .peak_vals = peak_vals,
        .events = events,
    };
    errdefer {
        for (runner.points.items) |*p| p.deinit(a);
        runner.points.deinit(a);
    }

    var ip: [max_vertices]?usize = @splat(null);
    try runner.enumerate(0, &ip, 0);
    runner.sort();

    const exact = !runner.hit_limit and
        !runner.frontier_truncated and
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
        .precision_fallback = false,
        .expansions_evaluated = runner.expansions,
        .search_states = runner.states,
        .placement_states = runner.placement_states,
        .pruned_budget = runner.pruned_budget,
        .pruned_dominated = runner.pruned_dominated,
    };
}
