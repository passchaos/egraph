//! G41 Register-Pressure & Instruction-Selection Exact Pareto Extractor (`src/extract_isel.zig`).
//!
//! Co-selects low-level target instructions (FMA contraction, 2-op/3-op address modes,
//! vector pack/unpack, shared-memory vs register intermediates, optional local spilling)
//! under **hard multi-register-class peak budgets (`reg_caps[0..8]`, `total_reg_cap`)**,
//! **spill cost/stack budgets**, and **pipelined multi-issue latency (`M = 1..8`)**.
//!
//! Directly powers Axiom's target-independent pure-Zig `ssa_ir + ssa_opt + direct target/ptx`
//! compiler (and CPU/Metal/SPIR-V backends), enabling proven `0B` local-spill schedules by
//! construction or exact latency-vs-spill-vs-register-pressure Pareto frontiers.
//!
//! Mathematical & Exactness Guarantees:
//! - Exact `u2560` RNE superaccumulator (`IselTime = u2560`, units of `2^-1074`) for all
//!   timestamps, issue intervals, latencies, instruction costs, and spill costs: zero
//!   intermediate rounding, permutation-independent cost summation, overflow-checked
//!   arithmetic, and exact `u2560` budget pruning strictly PRIOR to binary64 rounding.
//! - Provably downward-safe multi-class **Sethi-Ullman / minimum-cut live-set lower bounds**
//!   (for every register class `c in 0..num_reg_classes` and simultaneous `total_peak_regs`)
//!   combined with exact `u2560` critical-path, exclusive-lane, and total-issue-work latency
//!   lower bounds.
//! - Fail-closed zero-trust verifier (`verifyIselScheduleStrict`) replaying every execution,
//!   pipelined issue slot, dependency edge, tied-input register reuse, spill store/reload
//!   coverage, 3-phase multi-class live-set sweep, hard budgets, bit-exact `f64`/`u2560`
//!   metrics, and structural/dataflow digest.

const std = @import("std");
const lang = @import("language.zig");
const hw = @import("extract_schedule.zig");
const Id = @import("id.zig").Id;
const A = std.mem.Allocator;

/// Exact unsigned time/cost in units of `2^-1074` (`u2560`, 462 bits headroom above `floatMax(f64)`).
pub const IselTime = u2560;

pub const MAX_REG_CLASSES: usize = 8;
pub const MAX_LANES: usize = 8;
pub const max_original_vertices: usize = 16;
pub const max_expanded_vertices: usize = 24;
pub const max_reloads_per_value_cap: u8 = 15;
const invalid_u32: u32 = std.math.maxInt(u32);
const invalid_u8: u8 = std.math.maxInt(u8);

/// Standard PTX / Blackwell GPU register classes for multi-class peak budgets.
pub const PtxRegClass = enum(u3) {
    /// Predicate registers (`%p`).
    pred = 0,
    /// 32-bit scalar integer / address registers (`%r`).
    u32_gpr = 1,
    /// 32-bit floating-point registers (`%f`).
    f32 = 2,
    /// 64-bit scalar registers (`%rd` / `%fd`).
    f64 = 3,
    /// Vector / fragment pack registers (`.v2` / `.v4` / MMA frag).
    vec = 4,
    /// Shared-memory / TMA descriptor registers.
    smem_desc = 5,
    /// Blackwell Tensor Memory (TMEM) columns / registers.
    tmem = 6,
    /// Special / mbarrier / uniform registers.
    mbarrier = 7,
};

/// Standard CPU (AArch64 NEON / x86-64 AVX) register classes.
pub const CpuRegClass = enum(u3) {
    /// General-purpose integer / pointer registers (GPR).
    gpr = 0,
    /// SIMD / FP vector registers (`v0..v31`, `ymm`/`zmm`).
    simd = 1,
    /// Flags / predicate / mask registers (`k0..k7`, `p0..p15`).
    flags = 2,
    aux3 = 3,
    aux4 = 4,
    aux5 = 5,
    aux6 = 6,
    aux7 = 7,
};

/// Convenient target register-class budget presets.
pub const RegClassBudgetPreset = enum {
    /// Blackwell/Hopper PTX kernel target (zero-spill safe defaults).
    ptx_gpu,
    /// AArch64 NEON CPU target (28 allocatable GPRs, 32 SIMD regs, 1 flags).
    cpu_aarch64,
    /// x86-64 AVX2 CPU target (14 allocatable GPRs, 16 YMM regs, 1 flags).
    cpu_x86_avx2,

    pub fn numClasses(self: @This()) u8 {
        return switch (self) {
            .ptx_gpu => 8,
            .cpu_aarch64, .cpu_x86_avx2 => 3,
        };
    }

    pub fn regCaps(self: @This()) [MAX_REG_CLASSES]u32 {
        return switch (self) {
            .ptx_gpu => .{ 8, 64, 64, 32, 32, 16, 64, 16 },
            .cpu_aarch64 => .{ 28, 32, 1, 0, 0, 0, 0, 0 },
            .cpu_x86_avx2 => .{ 14, 16, 1, 0, 0, 0, 0, 0 },
        };
    }

    pub fn bytesPerReg(self: @This()) [MAX_REG_CLASSES]u64 {
        return switch (self) {
            .ptx_gpu => .{ 1, 4, 4, 8, 16, 8, 16, 8 },
            .cpu_aarch64 => .{ 8, 16, 1, 0, 0, 0, 0, 0 },
            .cpu_x86_avx2 => .{ 8, 32, 1, 0, 0, 0, 0, 0 },
        };
    }
};

pub const IselError = hw.HwDagRefineError || error{
    InvalidRegClassCount,
    InvalidIselConfig,
    InvalidIselSchedule,
    RegisterCapExceeded,
    SpillBudgetExceeded,
    IssueSlotViolation,
    InvalidTiedInput,
    InvalidSpillAction,
};

/// Exact `u2560` positive-f64 RNE superaccumulator (units of `2^-1074`).
pub const IselExactSum = struct {
    units: IselTime = 0,

    pub fn add(self: *@This(), d: f64) IselError!void {
        const u = try iselTimeUnits(d);
        self.units = try addTime(self.units, u);
    }

    pub fn addUnits(self: *@This(), u: IselTime) IselError!void {
        self.units = try addTime(self.units, u);
    }

    pub fn addMulU64(self: *@This(), u: IselTime, k: u64) IselError!void {
        const prod = try mulTimeU64(u, k);
        self.units = try addTime(self.units, prod);
    }

    pub fn finish(self: @This()) IselError!f64 {
        return iselTimeFloat(self.units);
    }
};

pub fn iselTimeUnits(value: f64) IselError!IselTime {
    if (!std.math.isFinite(value) or value < 0.0) return error.InvalidCost;
    const bits: u64 = @bitCast(value);
    const e = (bits >> 52) & 0x7ff;
    const mant = bits & 0x000f_ffff_ffff_ffff;
    const sig: u64 = if (e == 0) mant else mant | (@as(u64, 1) << 52);
    const shift: u12 = if (e == 0) 0 else @intCast(e - 1);
    return @as(IselTime, sig) << shift;
}

/// Exact single round-to-nearest, ties-to-even (RNE) conversion from `u2560` quanta (`2^-1074`)
/// to IEEE-754 binary64.
pub fn iselTimeFloat(units: IselTime) IselError!f64 {
    if (units == 0) return 0.0;
    const bit_len: usize = 2560 - @as(usize, @intCast(@clz(units)));
    if (bit_len <= 52) return @bitCast(@as(u64, @intCast(units)));
    var shift: u12 = @intCast(bit_len - 53);
    var sig: u64 = @intCast(units >> shift);
    if (shift > 0) {
        const remainder = units - (@as(IselTime, sig) << shift);
        const half = @as(IselTime, 1) << (shift - 1);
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

pub fn addTime(x: IselTime, y: IselTime) IselError!IselTime {
    const res = @addWithOverflow(x, y);
    if (res[1] != 0) return error.InvalidCost;
    return res[0];
}

pub fn mulTimeU64(x: IselTime, k: u64) IselError!IselTime {
    const res = @mulWithOverflow(x, @as(IselTime, k));
    if (res[1] != 0) return error.InvalidCost;
    return res[0];
}

fn ceilDivTime(a_val: IselTime, b_val: IselTime) IselTime {
    std.debug.assert(b_val > 0);
    if (a_val == 0) return 0;
    return (a_val - 1) / b_val + 1;
}

inline fn sameFloatBits(a: f64, b: f64) bool {
    return @as(u64, @bitCast(a)) == @as(u64, @bitCast(b));
}

pub const IselParetoObjectives = enum {
    /// 2D: minimize `(makespan, total_peak_regs)`.
    latency_regs,
    /// 3D: minimize `(makespan, spill_cost, total_peak_regs)`.
    latency_spill_regs,
    /// 3D: minimize `(makespan, total_cost, total_peak_regs)`.
    latency_cost_regs,
    /// 3D: minimize `(makespan, spill_cost, peak_memory_bytes)`.
    latency_spill_memory,
    /// Multi-class: minimize `(makespan, spill_cost, peak_regs[0..num_reg_classes])`.
    multi_class_regs,
};

pub const IselExecKind = enum(u8) {
    compute,
    spill_store,
    spill_reload,
};

pub const IselNodeModel = struct {
    /// Result availability latency (cycles/ns, finite `>= 0.0`).
    latency: f64 = 1.0,
    /// Optional per-lane result availability latencies.
    lane_latencies: ?[MAX_LANES]f64 = null,
    /// Optional pipelined issue-slot occupancy (`null` = non-pipelined, equals selected lane latency).
    /// When non-null, must satisfy `0.0 <= issue_cycles <= latency` on every eligible lane.
    issue_cycles: ?f64 = null,
    /// Bitmask of eligible multi-issue execution lanes (`bit l` = lane `l`).
    issue_mask: u8 = 0xFF,
    /// Output registers allocated per register class (`0..num_reg_classes-1`).
    out_regs: [MAX_REG_CLASSES]u32 = @splat(0),
    /// Transient clobber/scratch registers held ONLY while executing (`[t_s, t_f)`).
    clobber_regs: [MAX_REG_CLASSES]u32 = @splat(0),
    /// Optional shared/scratchpad memory output bytes (for shared-vs-register co-selection).
    out_bytes: u64 = 0,
    /// Optional transient shared/scratchpad memory bytes while executing.
    scr_bytes: u64 = 0,
    /// Optional explicit instruction cost (`null` = selected lane latency).
    instr_cost: ?f64 = null,
    /// Optional spill eligibility (`null` = defer to `config.spill.allow_spill_all`, `true` = spillable, `false` = pinned/non-spillable).
    spillable: ?bool = null,
    /// Optional bitmask of input operand indices (`0..63`) whose register may be overwritten in-place
    /// when that input dies at this instruction (e.g., 2-op x86 `add` or PTX `fma %f0, %f0, %f1, %f2`).
    can_tie_input: u64 = 0,

    pub fn latencyOnLane(self: @This(), lane: u8) f64 {
        return if (self.lane_latencies) |ls| ls[lane] else self.latency;
    }

    pub fn issueOnLane(self: @This(), lane: u8) f64 {
        return if (self.issue_cycles) |ic| ic else self.latencyOnLane(lane);
    }

    pub fn totalOutRegs(self: @This(), num_classes: u8) u64 {
        var s: u64 = 0;
        for (0..num_classes) |c| s += self.out_regs[c];
        return s;
    }
};

pub const IselSpillConfig = struct {
    /// Master switch: `false` (default) enforces strict `0B` local spill by construction.
    allow_spill: bool = false,
    /// When `true`, nodes with `spillable == null` are eligible to spill; when `false`, only `spillable == true`.
    allow_spill_all: bool = false,
    /// Maximum distinct source vertices choosing `spill_to_local` per plan (`0` disables spilling).
    max_spilled_values: u8 = 4,
    /// Maximum reload executions per spilled value (`0` disables spilling).
    max_reloads_per_value: u8 = 1,
    /// Optional lane mask for `spill_store` executions (`null` = all active lanes).
    store_lane_mask: ?u8 = null,
    /// Optional lane mask for `spill_reload` executions (`null` = all active lanes).
    reload_lane_mask: ?u8 = null,
    /// Fixed store latency + per-register store latency (cycles/ns).
    store_latency: f64 = 4.0,
    store_per_reg_latency: f64 = 0.0,
    store_issue_cycles: ?f64 = null,
    /// Fixed reload latency + per-register reload latency (cycles/ns).
    reload_latency: f64 = 4.0,
    reload_per_reg_latency: f64 = 0.0,
    reload_issue_cycles: ?f64 = null,
    /// Transient clobber registers held during `spill_store` / `spill_reload`.
    store_clobber_regs: [MAX_REG_CLASSES]u32 = @splat(0),
    reload_clobber_regs: [MAX_REG_CLASSES]u32 = @splat(0),
    /// Explicit spill cost terms accumulated in exact `u2560`.
    spill_cost_per_store: f64 = 1.0,
    spill_cost_per_reload: f64 = 1.0,
    spill_cost_per_byte: f64 = 0.0,
    /// Local stack footprint in bytes per spilled register of class `c`.
    bytes_per_reg: [MAX_REG_CLASSES]u64 = .{ 1, 4, 4, 8, 16, 8, 16, 8 },
    /// Hard ceiling on simultaneous peak local spill stack bytes (`0` guarantees `0B` spill!).
    max_spill_bytes: u64 = std.math.maxInt(u64),
    /// Hard ceiling on cumulative local spill traffic bytes (stores + reloads).
    max_spill_traffic_bytes: u64 = std.math.maxInt(u64),
    /// Optional hard ceiling on exact `u2560` spill cost (`null` = unbounded; `NaN`/`<0`/`±inf` rejected).
    max_spill_cost: ?f64 = null,

    pub fn validate(self: @This(), num_lanes: u8, num_classes: u8) IselError!void {
        if (num_lanes == 0 or num_lanes > MAX_LANES) return error.InvalidStreams;
        if (num_classes == 0 or num_classes > MAX_REG_CLASSES) return error.InvalidRegClassCount;
        if (self.max_reloads_per_value > max_reloads_per_value_cap) return error.InvalidIselConfig;
        for ([_]f64{
            self.store_latency,
            self.store_per_reg_latency,
            self.reload_latency,
            self.reload_per_reg_latency,
            self.spill_cost_per_store,
            self.spill_cost_per_reload,
            self.spill_cost_per_byte,
        }) |v| {
            if (!std.math.isFinite(v) or v < 0.0) return error.InvalidCost;
        }
        if (self.store_issue_cycles) |ic| {
            if (!std.math.isFinite(ic) or ic < 0.0) return error.InvalidCost;
        }
        if (self.reload_issue_cycles) |ic| {
            if (!std.math.isFinite(ic) or ic < 0.0) return error.InvalidCost;
        }
        if (self.max_spill_cost) |sc| {
            if (!std.math.isFinite(sc) or sc < 0.0) return error.InvalidCost;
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
        for (num_classes..MAX_REG_CLASSES) |c| {
            if (self.store_clobber_regs[c] != 0 or self.reload_clobber_regs[c] != 0) {
                return error.InvalidRegisterModel;
            }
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

    pub fn spillingActive(self: @This()) bool {
        return self.allow_spill and self.max_spilled_values > 0 and self.max_reloads_per_value > 0 and
            self.max_spill_bytes > 0 and self.max_spill_traffic_bytes > 0;
    }
};

pub const IselScheduleConfig = struct {
    /// Number of parallel issue lanes / functional units (`1..8`).
    num_issue_lanes: u8 = 2,
    /// Number of active register classes (`1..8`).
    num_reg_classes: u8 = 1,
    /// Hard live-register peak budget per register class `c in 0..num_reg_classes-1`.
    reg_caps: [MAX_REG_CLASSES]u32 = @splat(std.math.maxInt(u32)),
    /// Hard ceiling on simultaneous total live registers summed across all active classes.
    total_reg_cap: u32 = std.math.maxInt(u32),
    /// Hard ceiling on simultaneous shared/scratchpad memory bytes.
    memory_budget: u64 = std.math.maxInt(u64),
    /// Optional hard ceiling on exact `u2560` makespan latency (`null` = unbounded; `NaN`/`<0`/`±inf` rejected).
    latency_budget: ?f64 = null,
    /// Optional hard ceiling on exact `u2560` total cost (`instr_cost + spill_cost`).
    cost_budget: ?f64 = null,
    /// Local-memory spilling model (default `allow_spill = false` -> `0B` local spill!).
    spill: IselSpillConfig = .{},
    /// Allow tied-input register reuse when a node sets `can_tie_input`.
    allow_tied_inputs: bool = true,
    objectives: IselParetoObjectives = .latency_regs,
    max_vertices: usize = 12,
    max_expanded_vertices: usize = 20,
    /// Per-spill-plan state cap (`0` = unbounded). Hitting this sets `plan_hit_limit` & `hit_limit`
    /// while continuing to evaluate remaining plans.
    max_plan_states: usize = 8192,
    /// Global cap on evaluated spill plans (`0` = unbounded).
    max_expansions: usize = 128,
    /// Global cap on total search states across all plans (`0` = unbounded).
    max_total_states: usize = 65536,
    max_frontier_points: usize = 32,
    /// Enables downward-safe Sethi-Ullman/min-cut + latency B&B pruning and dominance memoization.
    /// Setting `false` runs unpruned exact search (useful for clean-room oracle testing).
    enable_dominance_pruning: bool = true,

    pub fn fromPreset(preset: RegClassBudgetPreset) @This() {
        var cfg = @This(){};
        cfg.num_reg_classes = preset.numClasses();
        cfg.reg_caps = preset.regCaps();
        cfg.spill.bytes_per_reg = preset.bytesPerReg();
        return cfg;
    }

    pub fn validate(self: @This()) IselError!void {
        if (self.num_issue_lanes == 0 or self.num_issue_lanes > MAX_LANES) return error.InvalidStreams;
        if (self.num_reg_classes == 0 or self.num_reg_classes > MAX_REG_CLASSES) return error.InvalidRegClassCount;
        try self.spill.validate(self.num_issue_lanes, self.num_reg_classes);
        if (self.latency_budget) |lb| {
            if (!std.math.isFinite(lb) or lb < 0.0) return error.InvalidCost;
        }
        if (self.cost_budget) |cb| {
            if (!std.math.isFinite(cb) or cb < 0.0) return error.InvalidCost;
        }
        if (self.max_vertices == 0 or self.max_vertices > max_original_vertices) return error.GraphTooLarge;
        if (self.max_expanded_vertices < self.max_vertices or self.max_expanded_vertices > max_expanded_vertices) {
            return error.InvalidIselConfig;
        }
    }
};

pub const IselExecStep = struct {
    /// Execution vertex index in the expanded DAG (`0..num_execs-1`).
    exec_idx: u32,
    /// Source DAG node index (`0..source.nodes.len-1`).
    orig_node: u32,
    kind: IselExecKind,
    /// Reload group index (`0` for `compute` and `spill_store`, `1..R` for `spill_reload`).
    reload_group: u8 = 0,
    lane: u8,
    start_units: IselTime,
    issue_end_units: IselTime,
    finish_units: IselTime,
    /// Optional tied input operand index (for `compute` nodes overwriting a dying operand).
    tied_input: ?u8 = null,
};

pub const IselScheduleMetrics = struct {
    /// Exact makespan rounded once RNE to binary64.
    makespan: f64 = 0.0,
    /// Exact makespan in `u2560` quanta (`2^-1074`).
    makespan_units: IselTime = 0,
    /// Exact sum of selected instruction costs rounded once RNE.
    instr_cost: f64 = 0.0,
    instr_cost_units: IselTime = 0,
    /// Exact sum of spill store/reload/byte costs rounded once RNE.
    spill_cost: f64 = 0.0,
    spill_cost_units: IselTime = 0,
    /// Exact total cost (`instr_cost_units + spill_cost_units`) rounded once RNE.
    total_cost: f64 = 0.0,
    total_cost_units: IselTime = 0,
    /// Per-class live register peak across the entire timeline (`0..num_reg_classes-1`).
    peak_regs: [MAX_REG_CLASSES]u32 = @splat(0),
    /// True simultaneous peak across all active register classes (`max_t sum_c live_regs_t[c]`).
    total_peak_regs: u32 = 0,
    /// Peak simultaneous shared/scratchpad memory bytes.
    peak_memory_bytes: u64 = 0,
    /// Peak simultaneous local spill stack bytes (`0` guarantees zero local spill!).
    peak_spill_bytes: u64 = 0,
    /// Cumulative spill bytes transferred (stores + reloads).
    spill_traffic_bytes: u64 = 0,
    num_spills: u32 = 0,
    num_reloads: u32 = 0,
    tied_reuses: u32 = 0,
    issue_slots_used: u32 = 0,
    /// Deterministic structural & dataflow certificate digest.
    digest: u64 = 0,
};

pub fn IselScheduleWitness(comptime L: type) type {
    return struct {
        source: lang.DagExpr(L),
        /// Number of register classes active in this witness (`1..8`).
        num_reg_classes: u8,
        /// Expanded execution plan steps in launch order.
        steps: []IselExecStep,
        /// Per original consumer node (`0..source.nodes.len-1`) and operand position, maps
        /// each input of compute node `u` to the `exec_idx` supplying it (`compute` or `spill_reload`).
        /// Stored flattened by `orig_input_offsets[u]..orig_input_offsets[u+1]`.
        orig_input_offsets: []u32,
        orig_input_execs: []u32,
        metrics: IselScheduleMetrics,

        pub fn deinit(self: *@This(), a: A) void {
            self.source.deinit(a);
            a.free(self.steps);
            a.free(self.orig_input_offsets);
            a.free(self.orig_input_execs);
            self.* = undefined;
        }
    };
}

pub fn IselParetoResult(comptime L: type) type {
    return struct {
        points: []IselScheduleWitness(L),
        is_exact: bool = false,
        search_complete: bool = false,
        hit_limit: bool = false,
        plan_hit_limit: bool = false,
        global_hit_limit: bool = false,
        frontier_truncated: bool = false,
        precision_fallback: bool = false,
        expansions_evaluated: usize = 0,
        search_states: usize = 0,
        pruned_reg_bound: usize = 0,
        pruned_latency_bound: usize = 0,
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

pub fn iselBetterMetrics(a: IselScheduleMetrics, b: IselScheduleMetrics, num_classes: u8) bool {
    if (a.makespan_units != b.makespan_units) return a.makespan_units < b.makespan_units;
    if (a.spill_cost_units != b.spill_cost_units) return a.spill_cost_units < b.spill_cost_units;
    if (a.total_peak_regs != b.total_peak_regs) return a.total_peak_regs < b.total_peak_regs;
    if (a.total_cost_units != b.total_cost_units) return a.total_cost_units < b.total_cost_units;
    if (a.peak_memory_bytes != b.peak_memory_bytes) return a.peak_memory_bytes < b.peak_memory_bytes;
    if (a.peak_spill_bytes != b.peak_spill_bytes) return a.peak_spill_bytes < b.peak_spill_bytes;
    if (a.spill_traffic_bytes != b.spill_traffic_bytes) return a.spill_traffic_bytes < b.spill_traffic_bytes;
    for (0..num_classes) |c| {
        if (a.peak_regs[c] != b.peak_regs[c]) return a.peak_regs[c] < b.peak_regs[c];
    }
    if (a.num_spills != b.num_spills) return a.num_spills < b.num_spills;
    if (a.num_reloads != b.num_reloads) return a.num_reloads < b.num_reloads;
    if (a.tied_reuses != b.tied_reuses) return a.tied_reuses > b.tied_reuses;
    return a.issue_slots_used < b.issue_slots_used;
}

pub fn iselPrimaryEqual(obj: IselParetoObjectives, a: IselScheduleMetrics, b: IselScheduleMetrics, num_classes: u8) bool {
    return switch (obj) {
        .latency_regs => a.makespan_units == b.makespan_units and a.total_peak_regs == b.total_peak_regs,
        .latency_spill_regs => a.makespan_units == b.makespan_units and a.spill_cost_units == b.spill_cost_units and a.total_peak_regs == b.total_peak_regs,
        .latency_cost_regs => a.makespan_units == b.makespan_units and a.total_cost_units == b.total_cost_units and a.total_peak_regs == b.total_peak_regs,
        .latency_spill_memory => a.makespan_units == b.makespan_units and a.spill_cost_units == b.spill_cost_units and a.peak_memory_bytes == b.peak_memory_bytes,
        .multi_class_regs => blk: {
            if (a.makespan_units != b.makespan_units or a.spill_cost_units != b.spill_cost_units) break :blk false;
            for (0..num_classes) |c| if (a.peak_regs[c] != b.peak_regs[c]) break :blk false;
            break :blk true;
        },
    };
}

pub fn iselWeaklyDominates(obj: IselParetoObjectives, a: IselScheduleMetrics, b: IselScheduleMetrics, num_classes: u8) bool {
    return switch (obj) {
        .latency_regs => a.makespan_units <= b.makespan_units and a.total_peak_regs <= b.total_peak_regs,
        .latency_spill_regs => a.makespan_units <= b.makespan_units and a.spill_cost_units <= b.spill_cost_units and a.total_peak_regs <= b.total_peak_regs,
        .latency_cost_regs => a.makespan_units <= b.makespan_units and a.total_cost_units <= b.total_cost_units and a.total_peak_regs <= b.total_peak_regs,
        .latency_spill_memory => a.makespan_units <= b.makespan_units and a.spill_cost_units <= b.spill_cost_units and a.peak_memory_bytes <= b.peak_memory_bytes,
        .multi_class_regs => blk: {
            if (a.makespan_units > b.makespan_units or a.spill_cost_units > b.spill_cost_units) break :blk false;
            for (0..num_classes) |c| if (a.peak_regs[c] > b.peak_regs[c]) break :blk false;
            break :blk true;
        },
    };
}

pub fn iselDominatesOrWinsTie(obj: IselParetoObjectives, a: IselScheduleMetrics, b: IselScheduleMetrics, num_classes: u8) bool {
    if (!iselWeaklyDominates(obj, a, b, num_classes)) return false;
    if (!iselPrimaryEqual(obj, a, b, num_classes)) return true;
    return !iselBetterMetrics(b, a, num_classes);
}

fn strictlyDominatesLowerBound(
    obj: IselParetoObjectives,
    p: IselScheduleMetrics,
    lb_makespan: IselTime,
    lb_spill_cost: IselTime,
    lb_total_cost: IselTime,
    lb_total_regs: u32,
    lb_class_regs: [MAX_REG_CLASSES]u32,
    lb_mem_bytes: u64,
    num_classes: u8,
) bool {
    return switch (obj) {
        .latency_regs => p.makespan_units <= lb_makespan and p.total_peak_regs <= lb_total_regs and
            (p.makespan_units < lb_makespan or p.total_peak_regs < lb_total_regs),
        .latency_spill_regs => p.makespan_units <= lb_makespan and p.spill_cost_units <= lb_spill_cost and p.total_peak_regs <= lb_total_regs and
            (p.makespan_units < lb_makespan or p.spill_cost_units < lb_spill_cost or p.total_peak_regs < lb_total_regs),
        .latency_cost_regs => p.makespan_units <= lb_makespan and p.total_cost_units <= lb_total_cost and p.total_peak_regs <= lb_total_regs and
            (p.makespan_units < lb_makespan or p.total_cost_units < lb_total_cost or p.total_peak_regs < lb_total_regs),
        .latency_spill_memory => p.makespan_units <= lb_makespan and p.spill_cost_units <= lb_spill_cost and p.peak_memory_bytes <= lb_mem_bytes and
            (p.makespan_units < lb_makespan or p.spill_cost_units < lb_spill_cost or p.peak_memory_bytes < lb_mem_bytes),
        .multi_class_regs => blk: {
            if (p.makespan_units > lb_makespan or p.spill_cost_units > lb_spill_cost) break :blk false;
            var strict = p.makespan_units < lb_makespan or p.spill_cost_units < lb_spill_cost;
            for (0..num_classes) |c| {
                if (p.peak_regs[c] > lb_class_regs[c]) break :blk false;
                if (p.peak_regs[c] < lb_class_regs[c]) strict = true;
            }
            break :blk strict;
        },
    };
}

/// Reads and validates per-node `IselNodeModel` across `dag.nodes`.
/// Supports rich `CF.iselNodeModel(node)` or `L.iselNodeModel(node)` with seamless
/// fallback to `hw.readMultiLaneNodeHwModel`.
pub fn readIselNodeModels(
    comptime L: type,
    comptime CF: type,
    allocator: A,
    dag: *const lang.DagExpr(L),
    cf: *const CF,
    config: IselScheduleConfig,
) IselError![]IselNodeModel {
    try config.validate();
    const n = dag.nodes.items.len;
    if (n == 0 or dag.roots.items.len == 0) return error.InvalidGraph;
    if (n > config.max_vertices) return error.GraphTooLarge;
    for (dag.roots.items) |r| if (r.index() >= n) return error.InvalidGraph;
    var total_edges: usize = 0;
    for (dag.nodes.items, 0..) |*node, u| {
        const kids = node.children();
        if (kids.len > max_original_vertices) return error.GraphTooLarge;
        total_edges += kids.len;
        if (total_edges > max_original_vertices * max_original_vertices) return error.GraphTooLarge;
        for (kids) |ch| {
            if (ch.index() >= n or ch.index() == u) return error.InvalidGraph;
        }
    }
    // Verify DAG acyclicity via 3-color DFS.
    var color: [max_original_vertices]u8 = @splat(0);
    for (0..n) |start| {
        if (color[start] != 0) continue;
        var stk: [max_original_vertices]struct { u: usize, ci: usize } = undefined;
        var sp: usize = 0;
        color[start] = 1;
        stk[sp] = .{ .u = start, .ci = 0 };
        sp += 1;
        while (sp > 0) {
            const top = &stk[sp - 1];
            const kids = dag.nodes.items[top.u].children();
            if (top.ci < kids.len) {
                const v = kids[top.ci].index();
                top.ci += 1;
                if (color[v] == 1) return error.InvalidGraph;
                if (color[v] == 0) {
                    color[v] = 1;
                    stk[sp] = .{ .u = v, .ci = 0 };
                    sp += 1;
                }
            } else {
                color[top.u] = 2;
                sp -= 1;
            }
        }
    }

    const models = try allocator.alloc(IselNodeModel, n);
    errdefer allocator.free(models);

    const all_lanes: u8 = @intCast((@as(u16, 1) << @as(u4, @intCast(config.num_issue_lanes))) - 1);
    for (dag.nodes.items, 0..) |*node, i| {
        var m: IselNodeModel = undefined;
        if (comptime @hasDecl(CF, "iselNodeModel")) {
            const ret = cf.iselNodeModel(node);
            m = if (@typeInfo(@TypeOf(ret)) == .error_union) try ret else ret;
        } else if (comptime @hasDecl(L, "iselNodeModel")) {
            const ret = node.iselNodeModel();
            m = if (@typeInfo(@TypeOf(ret)) == .error_union) try ret else ret;
        } else {
            const ml = try hw.readMultiLaneNodeHwModel(CF, cf, node, config.num_issue_lanes);
            m = .{
                .latency = ml.duration,
                .lane_latencies = ml.lane_durations,
                .issue_cycles = null,
                .issue_mask = ml.lane_mask,
                .out_regs = @splat(0),
                .clobber_regs = @splat(0),
                .out_bytes = ml.out_bytes,
                .scr_bytes = ml.scr_bytes,
                .instr_cost = null,
                .spillable = null,
                .can_tie_input = 0,
            };
            m.out_regs[0] = ml.out_regs;
            m.clobber_regs[0] = ml.scr_regs;
            if (comptime @hasDecl(CF, "canSpill")) {
                m.spillable = cf.canSpill(node);
            } else if (comptime @hasField(L, "can_spill")) {
                m.spillable = node.can_spill;
            }
            if (comptime @hasDecl(CF, "canTieInput")) {
                m.can_tie_input = cf.canTieInput(node);
            } else if (comptime @hasField(L, "can_tie_input")) {
                m.can_tie_input = node.can_tie_input;
            }
        }

        // Strict validation of every field.
        if ((m.issue_mask & all_lanes) == 0) return error.StreamMaskViolation;
        if (!std.math.isFinite(m.latency) or m.latency < 0.0) return error.InvalidCost;
        if (m.instr_cost) |ic| {
            if (!std.math.isFinite(ic) or ic < 0.0) return error.InvalidCost;
        }
        if (m.issue_cycles) |iss| {
            if (!std.math.isFinite(iss) or iss < 0.0) return error.InvalidCost;
        }
        for (0..config.num_issue_lanes) |l_| {
            const l: u8 = @intCast(l_);
            if ((m.issue_mask & (@as(u8, 1) << @as(u3, @intCast(l)))) == 0) continue;
            const lat = m.latencyOnLane(l);
            if (!std.math.isFinite(lat) or lat < 0.0) return error.InvalidCost;
            const iss = m.issueOnLane(l);
            if (!std.math.isFinite(iss) or iss < 0.0 or iss > lat) return error.InvalidCost;
        }
        for (config.num_reg_classes..MAX_REG_CLASSES) |c| {
            if (m.out_regs[c] != 0 or m.clobber_regs[c] != 0) return error.InvalidRegisterModel;
        }
        var sum_out: u64 = 0;
        var sum_clob: u64 = 0;
        for (0..config.num_reg_classes) |c| {
            sum_out += m.out_regs[c];
            sum_clob += m.clobber_regs[c];
        }
        if (sum_out > std.math.maxInt(u32) or sum_clob > std.math.maxInt(u32)) return error.InvalidRegisterModel;
        m.issue_mask &= all_lanes;
        models[i] = m;
    }
    return models;
}

fn computeSpillBytes(model: IselNodeModel, config: IselScheduleConfig) IselError!u64 {
    var total: u128 = 0;
    for (0..config.num_reg_classes) |c| {
        total += @as(u128, model.out_regs[c]) * @as(u128, config.spill.bytes_per_reg[c]);
    }
    if (total > std.math.maxInt(u64)) return error.InvalidMemoryModel;
    return @intCast(total);
}

fn computeSpillOpLatency(
    fixed_lat: f64,
    per_reg_lat: f64,
    total_regs: u64,
    issue_opt: ?f64,
) IselError!struct { lat: IselTime, iss: IselTime } {
    var sum = IselExactSum{};
    try sum.add(fixed_lat);
    const pr = try iselTimeUnits(per_reg_lat);
    try sum.addMulU64(pr, total_regs);
    const lat = sum.units;
    const iss = if (issue_opt) |ic| blk: {
        const u = try iselTimeUnits(ic);
        if (u > lat) return error.InvalidCost;
        break :blk u;
    } else lat;
    return .{ .lat = lat, .iss = iss };
}

fn computeSpillOpCost(fixed_cost: f64, per_byte_cost: f64, bytes: u64) IselError!IselTime {
    var sum = IselExactSum{};
    try sum.add(fixed_cost);
    const pb = try iselTimeUnits(per_byte_cost);
    try sum.addMulU64(pb, bytes);
    return sum.units;
}

const ExpandedExec = struct {
    orig_node: u32,
    kind: IselExecKind,
    reload_group: u8 = 0,
    issue_mask: u8,
    lane_lat: [MAX_LANES]IselTime,
    lane_iss: [MAX_LANES]IselTime,
    lane_cost: [MAX_LANES]IselTime,
    min_lat: IselTime,
    min_iss: IselTime,
    min_cost: IselTime,
    out_regs: [MAX_REG_CLASSES]u32,
    clobber_regs: [MAX_REG_CLASSES]u32,
    total_out_regs: u32,
    total_clobber_regs: u32,
    out_bytes: u64,
    scr_bytes: u64,
    spill_bytes: u64,
    can_tie_input: u64,
    is_root: bool,
    raw_inputs: [max_original_vertices]u32 = @splat(invalid_u32),
    raw_input_len: u8 = 0,
    preds: [max_expanded_vertices]u32 = @splat(invalid_u32),
    pred_len: u8 = 0,
    pred_mask: u32 = 0,
    succs: [max_expanded_vertices]u32 = @splat(invalid_u32),
    succ_len: u8 = 0,
    succ_mask: u32 = 0,
};

const ExpandedPlan = struct {
    num_orig: usize,
    num_execs: usize,
    execs: [max_expanded_vertices]ExpandedExec = undefined,
    anc_mask: [max_expanded_vertices]u32 = @splat(0),
    desc_mask: [max_expanded_vertices]u32 = @splat(0),
    tail_lat: [max_expanded_vertices]IselTime = @splat(0),
    min_instr_cost: IselTime = 0,
    plan_spill_cost: IselTime = 0,
    plan_spill_traffic_bytes: u64 = 0,
    num_spills: u32 = 0,
    num_reloads: u32 = 0,
    root_mask: u32 = 0,
    any_tieable: bool = false,
    node_min_regs: [max_expanded_vertices][MAX_REG_CLASSES]u32 = @splat(@splat(0)),
    node_min_total_regs: [max_expanded_vertices]u32 = @splat(0),
    orig_input_offsets: [max_original_vertices + 1]u32 = @splat(0),
    orig_input_execs: [max_original_vertices * max_original_vertices]u32 = @splat(invalid_u32),
    orig_input_total: usize = 0,

    fn finalizeGraph(self: *@This(), num_classes: u8, allow_tied: bool) void {
        const k = self.num_execs;
        for (0..k) |u| {
            self.execs[u].succ_len = 0;
            self.execs[u].succ_mask = 0;
            self.execs[u].pred_len = 0;
            self.execs[u].pred_mask = 0;
        }
        self.root_mask = 0;
        self.any_tieable = false;
        self.min_instr_cost = 0;
        for (0..k) |u| {
            if (self.execs[u].is_root) self.root_mask |= (@as(u32, 1) << @as(u5, @intCast(u)));
            if (allow_tied and self.execs[u].kind == .compute and self.execs[u].can_tie_input != 0) {
                self.any_tieable = true;
            }
            self.min_instr_cost += self.execs[u].min_cost;
            for (0..self.execs[u].raw_input_len) |i| {
                const p = self.execs[u].raw_inputs[i];
                const bit = @as(u32, 1) << @as(u5, @intCast(p));
                if ((self.execs[u].pred_mask & bit) == 0) {
                    self.execs[u].pred_mask |= bit;
                    self.execs[u].preds[self.execs[u].pred_len] = p;
                    self.execs[u].pred_len += 1;
                    self.execs[p].succ_mask |= (@as(u32, 1) << @as(u5, @intCast(u)));
                    self.execs[p].succs[self.execs[p].succ_len] = @intCast(u);
                    self.execs[p].succ_len += 1;
                }
            }
        }

        // Topological sort via Kahn's algorithm.
        var indeg: [max_expanded_vertices]u8 = @splat(0);
        var topo: [max_expanded_vertices]u32 = undefined;
        var qh: usize = 0;
        var qt: usize = 0;
        for (0..k) |u| {
            indeg[u] = self.execs[u].pred_len;
            if (indeg[u] == 0) {
                topo[qt] = @intCast(u);
                qt += 1;
            }
        }
        while (qh < qt) : (qh += 1) {
            const u = topo[qh];
            for (self.execs[u].succs[0..self.execs[u].succ_len]) |v| {
                indeg[v] -= 1;
                if (indeg[v] == 0) {
                    topo[qt] = v;
                    qt += 1;
                }
            }
        }
        std.debug.assert(qt == k);

        for (0..k) |u| {
            self.anc_mask[u] = 0;
            self.desc_mask[u] = 0;
        }
        for (topo[0..k]) |u| {
            var am: u32 = 0;
            for (self.execs[u].preds[0..self.execs[u].pred_len]) |p| {
                am |= (@as(u32, 1) << @as(u5, @intCast(p))) | self.anc_mask[p];
            }
            self.anc_mask[u] = am;
        }
        var ri: usize = k;
        while (ri > 0) {
            ri -= 1;
            const u = topo[ri];
            var dm: u32 = 0;
            var max_succ_tail: IselTime = 0;
            for (self.execs[u].succs[0..self.execs[u].succ_len]) |v| {
                dm |= (@as(u32, 1) << @as(u5, @intCast(v))) | self.desc_mask[v];
                max_succ_tail = @max(max_succ_tail, self.tail_lat[v]);
            }
            self.desc_mask[u] = dm;
            self.tail_lat[u] = self.execs[u].min_lat + max_succ_tail;
        }

        // Precompute sound immediate register lower bound for each execution vertex `u`.
        for (0..k) |u| {
            const ex = &self.execs[u];
            var can_tie_any = false;
            if (allow_tied and ex.kind == .compute and ex.can_tie_input != 0) {
                for (0..ex.raw_input_len) |arg| {
                    if (arg >= 64) break;
                    if ((ex.can_tie_input & (@as(u64, 1) << @as(u6, @intCast(arg)))) == 0) continue;
                    const inp = ex.raw_inputs[arg];
                    if (self.execs[inp].is_root) continue;
                    var dup = false;
                    for (0..ex.raw_input_len) |other| {
                        if (other != arg and ex.raw_inputs[other] == inp) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;
                    var match = self.execs[inp].out_bytes == ex.out_bytes;
                    if (match) {
                        for (0..num_classes) |c| {
                            if (self.execs[inp].out_regs[c] != ex.out_regs[c]) {
                                match = false;
                                break;
                            }
                        }
                    }
                    if (match) {
                        can_tie_any = true;
                        break;
                    }
                }
            }
            var in_sum_total: u64 = 0;
            for (0..num_classes) |c| {
                var in_sum: u64 = 0;
                for (ex.preds[0..ex.pred_len]) |p| in_sum += self.execs[p].out_regs[c];
                in_sum_total += in_sum;
                const own: u64 = if (can_tie_any) 0 else ex.out_regs[c];
                const lb1 = in_sum + own + ex.clobber_regs[c];
                const lb2 = @as(u64, ex.out_regs[c]) + ex.clobber_regs[c];
                const lb = @max(lb1, lb2);
                self.node_min_regs[u][c] = @intCast(@min(lb, std.math.maxInt(u32)));
            }
            const own_tot: u64 = if (can_tie_any) 0 else ex.total_out_regs;
            const tot_lb = @max(in_sum_total + own_tot + ex.total_clobber_regs, @as(u64, ex.total_out_regs) + ex.total_clobber_regs);
            self.node_min_total_regs[u] = @intCast(@min(tot_lb, std.math.maxInt(u32)));
        }
    }
};

/// Computes provably downward-safe multi-class Sethi-Ullman / minimum-cut register-pressure
/// lower bounds for an arbitrary partial search state.
///
/// Handles tied-input register buffer aliasing cleanly via `reg_buf` & `rem_uses` with
/// zero double-counting across arbitrary tied chains.
pub fn computeSethiUllmanLowerBounds(
    plan: *const ExpandedPlan,
    num_classes: u8,
    completed_mask: u32,
    running_mask: u32,
    live_buf_mask: u32,
    reg_buf: *const [max_expanded_vertices]u32,
    rem_uses: *const [max_expanded_vertices]u32,
    cur_peak_regs: [MAX_REG_CLASSES]u32,
    cur_total_peak: u32,
) struct { class_lb: [MAX_REG_CLASSES]u32, total_lb: u32 } {
    const k = plan.num_execs;
    const all_mask: u32 = if (k == 32) std.math.maxInt(u32) else (@as(u32, 1) << @as(u5, @intCast(k))) - 1;
    const started_mask: u32 = completed_mask | running_mask;
    const unsched_mask: u32 = all_mask & ~started_mask;

    var class_lb = cur_peak_regs;
    var total_lb = cur_total_peak;
    if (unsched_mask == 0) return .{ .class_lb = class_lb, .total_lb = total_lb };

    var sub_mask: [max_expanded_vertices]u32 = @splat(0);
    var isolated: [max_expanded_vertices]bool = @splat(false);
    var min_cut_cls: [max_expanded_vertices][MAX_REG_CLASSES]u32 = @splat(@splat(0));
    var min_cut_tot: [max_expanded_vertices]u32 = @splat(0);

    for (0..k) |u| {
        const ubit = @as(u32, 1) << @as(u5, @intCast(u));
        if ((unsched_mask & ubit) == 0) continue;
        const sm = (plan.anc_mask[u] & unsched_mask) | ubit;
        sub_mask[u] = sm;

        if ((sm & plan.root_mask) == 0 and @popCount(plan.execs[u].succ_mask & unsched_mask) == 1) {
            var ok = true;
            var mc_cls: [MAX_REG_CLASSES]u32 = @splat(std.math.maxInt(u32));
            var mc_tot: u32 = std.math.maxInt(u32);
            var bits = sm;
            while (bits != 0) {
                const z: usize = @ctz(bits);
                bits &= bits - 1;
                if (z != u and (plan.execs[z].succ_mask & ~sm) != 0) {
                    ok = false;
                    break;
                }
                for (0..num_classes) |c| {
                    mc_cls[c] = @min(mc_cls[c], plan.execs[z].out_regs[c]);
                }
                mc_tot = @min(mc_tot, plan.execs[z].total_out_regs);
            }
            if (ok) {
                isolated[u] = true;
                min_cut_cls[u] = mc_cls;
                min_cut_tot[u] = mc_tot;
            }
        }
    }

    var order: [max_expanded_vertices]u8 = undefined;
    var olen: usize = 0;
    for (0..k) |u| {
        if ((unsched_mask & (@as(u32, 1) << @as(u5, @intCast(u)))) != 0) {
            order[olen] = @intCast(u);
            olen += 1;
        }
    }
    var i: usize = 1;
    while (i < olen) : (i += 1) {
        const key = order[i];
        const kp = @popCount(sub_mask[key]);
        var j = i;
        while (j > 0 and @popCount(sub_mask[order[j - 1]]) > kp) : (j -= 1) {
            order[j] = order[j - 1];
        }
        order[j] = key;
    }

    var su_cls: [max_expanded_vertices][MAX_REG_CLASSES]u32 = @splat(@splat(0));
    var su_tot: [max_expanded_vertices]u32 = @splat(0);

    for (order[0..olen]) |u_u8| {
        const u: usize = u_u8;
        su_cls[u] = plan.node_min_regs[u];
        su_tot[u] = plan.node_min_total_regs[u];

        var child_subs: [max_expanded_vertices]u8 = undefined;
        var n_subs: usize = 0;
        var union_sub: u32 = 0;
        for (plan.execs[u].preds[0..plan.execs[u].pred_len]) |p| {
            const pbit = @as(u32, 1) << @as(u5, @intCast(p));
            if ((unsched_mask & pbit) == 0) continue;
            if (!isolated[p]) continue;
            if ((union_sub & sub_mask[p]) != 0) continue;
            union_sub |= sub_mask[p];
            child_subs[n_subs] = @intCast(p);
            n_subs += 1;
        }

        if (n_subs >= 1) {
            for (0..num_classes) |c| {
                var items: [max_expanded_vertices]struct { su: u64, m: u64 } = undefined;
                for (0..n_subs) |idx| {
                    const p = child_subs[idx];
                    items[idx] = .{ .su = su_cls[p][c], .m = min_cut_cls[p][c] };
                }
                var a_i: usize = 1;
                while (a_i < n_subs) : (a_i += 1) {
                    const kv = items[a_i];
                    const kd: i128 = @as(i128, kv.su) - @as(i128, kv.m);
                    var b_i = a_i;
                    while (b_i > 0 and (@as(i128, items[b_i - 1].su) - @as(i128, items[b_i - 1].m)) < kd) : (b_i -= 1) {
                        items[b_i] = items[b_i - 1];
                    }
                    items[b_i] = kv;
                }
                var prefix_m: u64 = 0;
                var best: u64 = su_cls[u][c];
                for (0..n_subs) |idx| {
                    best = @max(best, prefix_m + items[idx].su);
                    prefix_m += items[idx].m;
                }
                su_cls[u][c] = @intCast(@min(best, std.math.maxInt(u32)));
            }
            {
                var items: [max_expanded_vertices]struct { su: u64, m: u64 } = undefined;
                for (0..n_subs) |idx| {
                    const p = child_subs[idx];
                    items[idx] = .{ .su = su_tot[p], .m = min_cut_tot[p] };
                }
                var a_i: usize = 1;
                while (a_i < n_subs) : (a_i += 1) {
                    const kv = items[a_i];
                    const kd: i128 = @as(i128, kv.su) - @as(i128, kv.m);
                    var b_i = a_i;
                    while (b_i > 0 and (@as(i128, items[b_i - 1].su) - @as(i128, items[b_i - 1].m)) < kd) : (b_i -= 1) {
                        items[b_i] = items[b_i - 1];
                    }
                    items[b_i] = kv;
                }
                var prefix_m: u64 = 0;
                var best: u64 = su_tot[u];
                for (0..n_subs) |idx| {
                    best = @max(best, prefix_m + items[idx].su);
                    prefix_m += items[idx].m;
                }
                su_tot[u] = @intCast(@min(best, std.math.maxInt(u32)));
            }
        }

        // Exact buffer-deduplicated forced-live mask across `sub_mask[u]`:
        // Inspect every already-started live logical value `e` whose buffer `b = reg_buf[e]` is live.
        const strict_after_u = plan.desc_mask[u] & unsched_mask;
        var forced_buf_mask: u32 = 0;
        var overlap_sub_buf_mask: u32 = 0;
        var sm_started = started_mask;
        while (sm_started != 0) {
            const e: usize = @ctz(sm_started);
            sm_started &= sm_started - 1;
            const rb = reg_buf[e];
            if (rb == invalid_u32) continue;
            const rbit = @as(u32, 1) << @as(u5, @intCast(rb));
            if ((live_buf_mask & rbit) == 0) continue;
            if (!plan.execs[e].is_root and rem_uses[e] == 0) continue;
            if (plan.execs[e].is_root or (plan.execs[e].succ_mask & strict_after_u) != 0) {
                forced_buf_mask |= rbit;
            }
            if ((plan.execs[e].succ_mask & sub_mask[u]) != 0) {
                overlap_sub_buf_mask |= rbit;
            }
        }

        // Bound A: `su[u]` + buffers forced live across ALL of `sub_mask[u]` that never feed `sub_mask[u]`.
        var non_ov_cls: [MAX_REG_CLASSES]u64 = @splat(0);
        var non_ov_tot: u64 = 0;
        var nov = forced_buf_mask & ~overlap_sub_buf_mask;
        while (nov != 0) {
            const b: usize = @ctz(nov);
            nov &= nov - 1;
            for (0..num_classes) |c| non_ov_cls[c] += plan.execs[b].out_regs[c];
            non_ov_tot += plan.execs[b].total_out_regs;
        }
        for (0..num_classes) |c| {
            const cand = @as(u64, su_cls[u][c]) + non_ov_cls[c];
            class_lb[c] = @max(class_lb[c], @as(u32, @intCast(@min(cand, std.math.maxInt(u32)))));
        }
        const cand_tot = @as(u64, su_tot[u]) + non_ov_tot;
        total_lb = @max(total_lb, @as(u32, @intCast(@min(cand_tot, std.math.maxInt(u32)))));

        // Bound B: Direct simultaneous live-set at `u`'s launch (`forced_buf_mask` + `preds[u]`, deduplicated by buffer).
        var at_u_bufs: u32 = forced_buf_mask;
        var unsched_pred_cls: [MAX_REG_CLASSES]u64 = @splat(0);
        var unsched_pred_tot: u64 = 0;
        for (plan.execs[u].preds[0..plan.execs[u].pred_len]) |p| {
            const pbit = @as(u32, 1) << @as(u5, @intCast(p));
            if ((started_mask & pbit) != 0) {
                const rb = reg_buf[p];
                if (rb != invalid_u32) at_u_bufs |= (@as(u32, 1) << @as(u5, @intCast(rb)));
            } else {
                for (0..num_classes) |c| unsched_pred_cls[c] += plan.execs[p].out_regs[c];
                unsched_pred_tot += plan.execs[p].total_out_regs;
            }
        }
        const can_tie_free = blk: {
            if (!plan.any_tieable or plan.execs[u].kind != .compute or plan.execs[u].can_tie_input == 0) break :blk false;
            for (0..plan.execs[u].raw_input_len) |arg| {
                if (arg >= 64) break;
                if ((plan.execs[u].can_tie_input & (@as(u64, 1) << @as(u6, @intCast(arg)))) == 0) continue;
                const inp = plan.execs[u].raw_inputs[arg];
                if (plan.execs[inp].is_root) continue;
                const inp_bit = @as(u32, 1) << @as(u5, @intCast(inp));
                if ((started_mask & inp_bit) != 0) {
                    const rb = reg_buf[inp];
                    if (rb != invalid_u32 and (forced_buf_mask & (@as(u32, 1) << @as(u5, @intCast(rb)))) != 0) continue;
                }
                var dup = false;
                for (0..plan.execs[u].raw_input_len) |other| {
                    if (other != arg and plan.execs[u].raw_inputs[other] == inp) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                var match = plan.execs[inp].out_bytes == plan.execs[u].out_bytes;
                if (match) {
                    for (0..num_classes) |c| {
                        if (plan.execs[inp].out_regs[c] != plan.execs[u].out_regs[c]) {
                            match = false;
                            break;
                        }
                    }
                }
                if (match) break :blk true;
            }
            break :blk false;
        };
        var at_u_tot: u64 = unsched_pred_tot + plan.execs[u].total_clobber_regs +
            (if (can_tie_free) @as(u64, 0) else plan.execs[u].total_out_regs);
        var at_u_cls: [MAX_REG_CLASSES]u64 = @splat(0);
        for (0..num_classes) |c| {
            at_u_cls[c] = unsched_pred_cls[c] + plan.execs[u].clobber_regs[c] +
                (if (can_tie_free) @as(u64, 0) else plan.execs[u].out_regs[c]);
        }
        var ab = at_u_bufs;
        while (ab != 0) {
            const b: usize = @ctz(ab);
            ab &= ab - 1;
            for (0..num_classes) |c| at_u_cls[c] += plan.execs[b].out_regs[c];
            at_u_tot += plan.execs[b].total_out_regs;
        }
        for (0..num_classes) |c| {
            class_lb[c] = @max(class_lb[c], @as(u32, @intCast(@min(at_u_cls[c], std.math.maxInt(u32)))));
        }
        total_lb = @max(total_lb, @as(u32, @intCast(@min(at_u_tot, std.math.maxInt(u32)))));
    }

    return .{ .class_lb = class_lb, .total_lb = total_lb };
}

/// Computes exact downward-safe `u2560` makespan lower bound for a partial search state.
fn computeLatencyLowerBound(
    plan: *const ExpandedPlan,
    num_lanes: u8,
    now: IselTime,
    completed_mask: u32,
    running_mask: u32,
    running_finish: *const [max_expanded_vertices]IselTime,
    lane_free: *const [MAX_LANES]IselTime,
) IselTime {
    const k = plan.num_execs;
    var lb: IselTime = now;

    var rm = running_mask;
    while (rm != 0) {
        const r: usize = @ctz(rm);
        rm &= rm - 1;
        var max_succ_tail: IselTime = 0;
        for (plan.execs[r].succs[0..plan.execs[r].succ_len]) |v| {
            max_succ_tail = @max(max_succ_tail, plan.tail_lat[v]);
        }
        lb = @max(lb, running_finish[r] + max_succ_tail);
    }

    var excl_work: [MAX_LANES]IselTime = @splat(0);
    var excl_tail_gap: [MAX_LANES]IselTime = @splat(std.math.maxInt(IselTime));
    var excl_any: [MAX_LANES]bool = @splat(false);
    var total_iss_work: IselTime = 0;
    var any_unsched = false;

    for (0..k) |u| {
        const bit = @as(u32, 1) << @as(u5, @intCast(u));
        if (((completed_mask | running_mask) & bit) != 0) continue;
        any_unsched = true;

        var min_lane_t: IselTime = std.math.maxInt(IselTime);
        const mask = plan.execs[u].issue_mask;
        for (0..num_lanes) |l| {
            if ((mask & (@as(u8, 1) << @as(u3, @intCast(l)))) != 0) {
                min_lane_t = @min(min_lane_t, @max(now, lane_free[l]));
            }
        }
        var pred_ready: IselTime = now;
        for (plan.execs[u].preds[0..plan.execs[u].pred_len]) |p| {
            const pbit = @as(u32, 1) << @as(u5, @intCast(p));
            if ((running_mask & pbit) != 0) {
                pred_ready = @max(pred_ready, running_finish[p]);
            }
        }
        const est = @max(min_lane_t, pred_ready);
        lb = @max(lb, est + plan.tail_lat[u]);

        total_iss_work += plan.execs[u].min_iss;

        if (@popCount(mask) == 1) {
            const l: usize = @ctz(mask);
            excl_work[l] += plan.execs[u].lane_iss[l];
            excl_tail_gap[l] = @min(excl_tail_gap[l], plan.execs[u].lane_lat[l] - plan.execs[u].lane_iss[l]);
            excl_any[l] = true;
        }
    }

    for (0..num_lanes) |l| {
        lb = @max(lb, lane_free[l]);
        if (excl_any[l]) {
            lb = @max(lb, @max(now, lane_free[l]) + excl_work[l] + excl_tail_gap[l]);
        }
    }

    if (any_unsched) {
        var rem_busy: IselTime = 0;
        for (0..num_lanes) |l| {
            if (lane_free[l] > now) rem_busy += lane_free[l] - now;
        }
        // Admissible multi-lane issue-throughput bound: do NOT add an unscheduled-only tail gap,
        // because the bottleneck lane may already hold a running op whose tail gap is smaller!
        const avg_span = ceilDivTime(rem_busy + total_iss_work, @as(IselTime, num_lanes));
        lb = @max(lb, now + avg_span);
    }

    return lb;
}

fn computeScheduleDigest(
    num_orig: usize,
    num_reg_classes: u8,
    steps: []const IselExecStep,
    orig_input_offsets: []const u32,
    orig_input_execs: []const u32,
) u64 {
    var h = std.hash.Wyhash.init(0x6734_315f_6973_656c); // "g41_isel"
    h.update(std.mem.asBytes(&@as(u64, num_orig)));
    h.update(&.{num_reg_classes});
    h.update(std.mem.asBytes(&@as(u64, steps.len)));
    for (steps) |st| {
        h.update(std.mem.asBytes(&st.exec_idx));
        h.update(std.mem.asBytes(&st.orig_node));
        h.update(&.{ @intFromEnum(st.kind), st.reload_group, st.lane, st.tied_input orelse invalid_u8 });
        h.update(std.mem.asBytes(&st.start_units));
        h.update(std.mem.asBytes(&st.issue_end_units));
        h.update(std.mem.asBytes(&st.finish_units));
    }
    for (orig_input_offsets) |o| h.update(std.mem.asBytes(&o));
    for (orig_input_execs) |e| h.update(std.mem.asBytes(&e));
    return h.final();
}

/// Fail-closed zero-trust verifier for `IselScheduleWitness(L)`.
/// Independently replays every execution, pipelined multi-issue slot, dependency edge,
/// tied-input register reuse, spill store/reload coverage, 3-phase multi-class live-set sweep,
/// hard budgets (strict `u2560` comparisons PRIOR to binary64 rounding), bit-exact `f64`/`u2560`
/// metrics, and structural/dataflow digest.
pub fn verifyIselScheduleStrict(
    comptime L: type,
    comptime CF: type,
    allocator: A,
    witness: *const IselScheduleWitness(L),
    cf: *const CF,
    config: IselScheduleConfig,
) IselError!IselScheduleMetrics {
    try config.validate();
    if (witness.num_reg_classes != config.num_reg_classes) return error.InvalidRegClassCount;

    const dag = &witness.source;
    const models = try readIselNodeModels(L, CF, allocator, dag, cf, config);
    defer allocator.free(models);

    const n = dag.nodes.items.len;
    const k = witness.steps.len;
    if (k < n or k > config.max_expanded_vertices) return error.InvalidIselSchedule;
    if (witness.orig_input_offsets.len != n + 1) return error.InvalidIselSchedule;

    var expected_off: u32 = 0;
    for (dag.nodes.items, 0..) |*node, u| {
        if (witness.orig_input_offsets[u] != expected_off) return error.InvalidIselSchedule;
        expected_off += @intCast(node.children().len);
    }
    if (witness.orig_input_offsets[n] != expected_off or witness.orig_input_execs.len != expected_off) {
        return error.InvalidIselSchedule;
    }

    var is_root: [max_original_vertices]bool = @splat(false);
    for (dag.roots.items) |r| is_root[r.index()] = true;

    var exec_to_step: [max_expanded_vertices]u32 = @splat(invalid_u32);
    var compute_exec_of: [max_original_vertices]u32 = @splat(invalid_u32);
    var store_exec_of: [max_original_vertices]u32 = @splat(invalid_u32);
    var reload_count_of: [max_original_vertices]u8 = @splat(0);
    var reload_group_mask: [max_original_vertices]u16 = @splat(0);
    var num_spills: u32 = 0;
    var num_reloads: u32 = 0;

    for (witness.steps, 0..) |st, si| {
        if (st.exec_idx >= k) return error.InvalidIselSchedule;
        if (exec_to_step[st.exec_idx] != invalid_u32) return error.InvalidIselSchedule;
        exec_to_step[st.exec_idx] = @intCast(si);
        if (st.orig_node >= n) return error.InvalidIselSchedule;
        if (st.lane >= config.num_issue_lanes) return error.InvalidStreams;
        switch (st.kind) {
            .compute => {
                if (st.reload_group != 0) return error.InvalidIselSchedule;
                if (compute_exec_of[st.orig_node] != invalid_u32) return error.InvalidIselSchedule;
                compute_exec_of[st.orig_node] = st.exec_idx;
            },
            .spill_store => {
                if (!config.spill.spillingActive()) return error.InvalidSpillAction;
                if (st.reload_group != 0 or st.tied_input != null) return error.InvalidSpillAction;
                if (is_root[st.orig_node]) return error.InvalidSpillAction;
                const sp_ok = models[st.orig_node].spillable orelse config.spill.allow_spill_all;
                if (!sp_ok) return error.InvalidSpillAction;
                if (store_exec_of[st.orig_node] != invalid_u32) return error.InvalidSpillAction;
                store_exec_of[st.orig_node] = st.exec_idx;
                num_spills += 1;
            },
            .spill_reload => {
                if (!config.spill.spillingActive()) return error.InvalidSpillAction;
                if (st.reload_group == 0 or st.reload_group > config.spill.max_reloads_per_value or st.tied_input != null) {
                    return error.InvalidSpillAction;
                }
                if (is_root[st.orig_node]) return error.InvalidSpillAction;
                if (st.reload_group > 15) return error.InvalidSpillAction;
                const gbit = @as(u16, 1) << @as(u4, @intCast(st.reload_group));
                if ((reload_group_mask[st.orig_node] & gbit) != 0) return error.InvalidSpillAction;
                reload_group_mask[st.orig_node] |= gbit;
                reload_count_of[st.orig_node] += 1;
                if (reload_count_of[st.orig_node] > config.spill.max_reloads_per_value) return error.InvalidSpillAction;
                num_reloads += 1;
            },
        }
    }
    if (num_spills > config.spill.max_spilled_values) return error.InvalidSpillAction;
    for (0..n) |u| {
        if (compute_exec_of[u] == invalid_u32) return error.InvalidIselSchedule;
        if (reload_count_of[u] > 0 and store_exec_of[u] == invalid_u32) return error.InvalidSpillAction;
        if (store_exec_of[u] != invalid_u32 and reload_count_of[u] == 0) return error.InvalidSpillAction;
    }

    var exec_out_regs: [max_expanded_vertices][MAX_REG_CLASSES]u32 = @splat(@splat(0));
    var exec_clob_regs: [max_expanded_vertices][MAX_REG_CLASSES]u32 = @splat(@splat(0));
    var exec_out_bytes: [max_expanded_vertices]u64 = @splat(0);
    var exec_scr_bytes: [max_expanded_vertices]u64 = @splat(0);
    var exec_spill_bytes: [max_expanded_vertices]u64 = @splat(0);
    var exec_is_root: [max_expanded_vertices]bool = @splat(false);
    var exec_raw_in: [max_expanded_vertices][max_original_vertices]u32 = @splat(@splat(invalid_u32));
    var exec_raw_in_len: [max_expanded_vertices]u8 = @splat(0);
    var exec_preds: [max_expanded_vertices][max_expanded_vertices]u32 = @splat(@splat(invalid_u32));
    var exec_pred_len: [max_expanded_vertices]u8 = @splat(0);
    var exec_rem_uses: [max_expanded_vertices]u32 = @splat(0);
    var exec_kind: [max_expanded_vertices]IselExecKind = @splat(.compute);

    var instr_cost_sum = IselExactSum{};
    var spill_cost_sum = IselExactSum{};
    var spill_traffic: u128 = 0;

    const store_mask = config.spill.effectiveStoreMask(config.num_issue_lanes);
    const reload_mask = config.spill.effectiveReloadMask(config.num_issue_lanes);

    for (witness.steps) |st| {
        const e = st.exec_idx;
        const orig = st.orig_node;
        const m = models[orig];
        exec_kind[e] = st.kind;

        switch (st.kind) {
            .compute => {
                if ((m.issue_mask & (@as(u8, 1) << @as(u3, @intCast(st.lane)))) == 0) return error.StreamMaskViolation;
                const lat = try iselTimeUnits(m.latencyOnLane(st.lane));
                const iss = try iselTimeUnits(m.issueOnLane(st.lane));
                const exp_iss_end = try addTime(st.start_units, iss);
                const exp_fin = try addTime(st.start_units, lat);
                if (st.issue_end_units != exp_iss_end or st.finish_units != exp_fin) return error.InvalidIselSchedule;
                const ic = try iselTimeUnits(m.instr_cost orelse m.latencyOnLane(st.lane));
                try instr_cost_sum.addUnits(ic);

                exec_out_regs[e] = m.out_regs;
                exec_clob_regs[e] = m.clobber_regs;
                exec_out_bytes[e] = m.out_bytes;
                exec_scr_bytes[e] = m.scr_bytes;
                exec_is_root[e] = is_root[orig];

                const kids = dag.nodes.items[orig].children();
                const off0 = witness.orig_input_offsets[orig];
                exec_raw_in_len[e] = @intCast(kids.len);
                for (kids, 0..) |ch, ci| {
                    const sup = witness.orig_input_execs[off0 + ci];
                    if (sup >= k) return error.InvalidIselSchedule;
                    const sup_st = witness.steps[exec_to_step[sup]];
                    if (sup_st.orig_node != ch.index()) return error.InvalidIselSchedule;
                    if (sup_st.kind != .compute and sup_st.kind != .spill_reload) return error.InvalidIselSchedule;
                    exec_raw_in[e][ci] = sup;
                }
            },
            .spill_store => {
                if ((store_mask & (@as(u8, 1) << @as(u3, @intCast(st.lane)))) == 0) return error.StreamMaskViolation;
                const sb = try computeSpillBytes(m, config);
                if (sb == 0 or sb > config.spill.max_spill_bytes) return error.SpillBudgetExceeded;
                const op_lat = try computeSpillOpLatency(
                    config.spill.store_latency,
                    config.spill.store_per_reg_latency,
                    m.totalOutRegs(config.num_reg_classes),
                    config.spill.store_issue_cycles,
                );
                if (st.issue_end_units != try addTime(st.start_units, op_lat.iss) or
                    st.finish_units != try addTime(st.start_units, op_lat.lat))
                {
                    return error.InvalidIselSchedule;
                }
                const sc = try computeSpillOpCost(config.spill.spill_cost_per_store, config.spill.spill_cost_per_byte, sb);
                try spill_cost_sum.addUnits(sc);
                spill_traffic += sb;

                exec_clob_regs[e] = config.spill.store_clobber_regs;
                exec_spill_bytes[e] = sb;
                exec_raw_in_len[e] = 1;
                exec_raw_in[e][0] = compute_exec_of[orig];
            },
            .spill_reload => {
                if ((reload_mask & (@as(u8, 1) << @as(u3, @intCast(st.lane)))) == 0) return error.StreamMaskViolation;
                const sb = try computeSpillBytes(m, config);
                if (sb == 0 or sb > config.spill.max_spill_bytes) return error.SpillBudgetExceeded;
                const op_lat = try computeSpillOpLatency(
                    config.spill.reload_latency,
                    config.spill.reload_per_reg_latency,
                    m.totalOutRegs(config.num_reg_classes),
                    config.spill.reload_issue_cycles,
                );
                if (st.issue_end_units != try addTime(st.start_units, op_lat.iss) or
                    st.finish_units != try addTime(st.start_units, op_lat.lat))
                {
                    return error.InvalidIselSchedule;
                }
                const sc = try computeSpillOpCost(config.spill.spill_cost_per_reload, config.spill.spill_cost_per_byte, sb);
                try spill_cost_sum.addUnits(sc);
                spill_traffic += sb;

                exec_out_regs[e] = m.out_regs;
                exec_clob_regs[e] = config.spill.reload_clobber_regs;
                exec_out_bytes[e] = m.out_bytes;
                exec_raw_in_len[e] = 1;
                exec_raw_in[e][0] = store_exec_of[orig];
            },
        }
    }

    if (spill_traffic > std.math.maxInt(u64) or spill_traffic > config.spill.max_spill_traffic_bytes) {
        return error.SpillBudgetExceeded;
    }

    for (0..k) |e| {
        var mask: u32 = 0;
        for (0..exec_raw_in_len[e]) |i| {
            const p = exec_raw_in[e][i];
            const bit = @as(u32, 1) << @as(u5, @intCast(p));
            if ((mask & bit) == 0) {
                mask |= bit;
                exec_preds[e][exec_pred_len[e]] = p;
                exec_pred_len[e] += 1;
                exec_rem_uses[p] += 1;
            }
        }
    }
    for (0..k) |e| {
        if (exec_kind[e] == .spill_reload and exec_rem_uses[e] == 0) return error.InvalidSpillAction;
    }

    for (1..k) |i| {
        if (witness.steps[i].start_units < witness.steps[i - 1].start_units) return error.InvalidIselSchedule;
    }

    var state: [max_expanded_vertices]u8 = @splat(0);
    var fin_time: [max_expanded_vertices]IselTime = @splat(0);
    var lane_free: [MAX_LANES]IselTime = @splat(0);
    var reg_buf: [max_expanded_vertices]u32 = @splat(invalid_u32);
    var buf_refs: [max_expanded_vertices]u32 = @splat(0);
    var peak_regs: [MAX_REG_CLASSES]u32 = @splat(0);
    var total_peak_regs: u32 = 0;
    var peak_mem_bytes: u64 = 0;
    var peak_spill_bytes: u64 = 0;
    var tied_reuses: u32 = 0;
    var makespan_units: IselTime = 0;

    const finishExec = struct {
        fn run(
            e: usize,
            st_arr: *[max_expanded_vertices]u8,
            preds: *const [max_expanded_vertices][max_expanded_vertices]u32,
            plen: *const [max_expanded_vertices]u8,
            rem: *[max_expanded_vertices]u32,
            roots: *const [max_expanded_vertices]bool,
            rbuf: *const [max_expanded_vertices]u32,
            refs: *[max_expanded_vertices]u32,
        ) void {
            st_arr[e] = 2;
            for (preds[e][0..plen[e]]) |p| {
                rem[p] -= 1;
                if (rem[p] == 0 and !roots[p]) {
                    if (rbuf[p] != invalid_u32 and refs[rbuf[p]] > 0) refs[rbuf[p]] -= 1;
                }
            }
            if (rem[e] == 0 and !roots[e]) {
                if (rbuf[e] != invalid_u32 and refs[rbuf[e]] > 0) refs[rbuf[e]] -= 1;
            }
        }
    }.run;

    for (witness.steps) |st| {
        const now = st.start_units;
        for (0..k) |r| {
            if (state[r] == 1 and fin_time[r] <= now) {
                finishExec(r, &state, &exec_preds, &exec_pred_len, &exec_rem_uses, &exec_is_root, &reg_buf, &buf_refs);
            }
        }

        if (lane_free[st.lane] > now) return error.IssueSlotViolation;
        const e = st.exec_idx;
        for (exec_preds[e][0..exec_pred_len[e]]) |p| {
            if (state[p] != 2 or fin_time[p] > now) return error.InvalidIselSchedule;
        }

        if (st.tied_input) |arg| {
            if (!config.allow_tied_inputs or st.kind != .compute) return error.InvalidTiedInput;
            const m = models[st.orig_node];
            if (arg >= exec_raw_in_len[e] or arg >= 64) return error.InvalidTiedInput;
            if ((m.can_tie_input & (@as(u64, 1) << @as(u6, @intCast(arg)))) == 0) return error.InvalidTiedInput;
            const inp = exec_raw_in[e][arg];
            if (exec_is_root[inp] or exec_rem_uses[inp] != 1) return error.InvalidTiedInput;
            for (0..exec_raw_in_len[e]) |other| {
                if (other != arg and exec_raw_in[e][other] == inp) return error.InvalidTiedInput;
            }
            if (exec_out_bytes[inp] != exec_out_bytes[e]) return error.InvalidTiedInput;
            for (0..config.num_reg_classes) |c| {
                if (exec_out_regs[inp][c] != exec_out_regs[e][c]) return error.InvalidTiedInput;
            }
            if (reg_buf[inp] == invalid_u32 or buf_refs[reg_buf[inp]] == 0) return error.InvalidTiedInput;
            reg_buf[e] = reg_buf[inp];
            buf_refs[reg_buf[e]] += 1;
            tied_reuses += 1;
        } else {
            reg_buf[e] = e;
            buf_refs[e] += 1;
        }

        state[e] = 1;
        fin_time[e] = st.finish_units;
        lane_free[st.lane] = st.issue_end_units;
        makespan_units = @max(makespan_units, st.finish_units);

        var live_cls: [MAX_REG_CLASSES]u64 = @splat(0);
        var live_tot: u64 = 0;
        var live_mem: u128 = 0;
        var live_sp: u128 = 0;
        for (0..k) |b| {
            if (buf_refs[b] != 0) {
                for (0..config.num_reg_classes) |c| {
                    live_cls[c] += exec_out_regs[b][c];
                    live_tot += exec_out_regs[b][c];
                }
                live_mem += exec_out_bytes[b];
                if (exec_kind[b] == .spill_store) live_sp += exec_spill_bytes[b];
            }
        }
        for (0..k) |r| {
            if (state[r] == 1) {
                for (0..config.num_reg_classes) |c| {
                    live_cls[c] += exec_clob_regs[r][c];
                    live_tot += exec_clob_regs[r][c];
                }
                live_mem += exec_scr_bytes[r];
            }
        }
        for (0..config.num_reg_classes) |c| {
            if (live_cls[c] > std.math.maxInt(u32)) return error.InvalidRegisterModel;
            peak_regs[c] = @max(peak_regs[c], @as(u32, @intCast(live_cls[c])));
            if (peak_regs[c] > config.reg_caps[c]) return error.RegisterCapExceeded;
        }
        if (live_tot > std.math.maxInt(u32)) return error.InvalidRegisterModel;
        total_peak_regs = @max(total_peak_regs, @as(u32, @intCast(live_tot)));
        if (total_peak_regs > config.total_reg_cap) return error.RegisterCapExceeded;
        if (live_mem > std.math.maxInt(u64)) return error.InvalidMemoryModel;
        peak_mem_bytes = @max(peak_mem_bytes, @as(u64, @intCast(live_mem)));
        if (peak_mem_bytes > config.memory_budget) return error.InfeasibleBudget;
        if (live_sp > std.math.maxInt(u64)) return error.InvalidMemoryModel;
        peak_spill_bytes = @max(peak_spill_bytes, @as(u64, @intCast(live_sp)));
        if (peak_spill_bytes > config.spill.max_spill_bytes) return error.SpillBudgetExceeded;

        if (st.finish_units == now) {
            finishExec(e, &state, &exec_preds, &exec_pred_len, &exec_rem_uses, &exec_is_root, &reg_buf, &buf_refs);
        }
    }

    for (0..k) |r| {
        if (state[r] == 1) {
            finishExec(r, &state, &exec_preds, &exec_pred_len, &exec_rem_uses, &exec_is_root, &reg_buf, &buf_refs);
        }
    }
    for (0..k) |e| {
        if (state[e] != 2) return error.InvalidIselSchedule;
    }

    if (config.latency_budget) |lb| {
        const lb_u = try iselTimeUnits(lb);
        if (makespan_units > lb_u) return error.InfeasibleBudget;
    }
    const total_cost_units = try addTime(instr_cost_sum.units, spill_cost_sum.units);
    if (config.cost_budget) |cb| {
        const cb_u = try iselTimeUnits(cb);
        if (total_cost_units > cb_u) return error.InfeasibleBudget;
    }
    if (config.spill.max_spill_cost) |sc| {
        const sc_u = try iselTimeUnits(sc);
        if (spill_cost_sum.units > sc_u) return error.SpillBudgetExceeded;
    }

    const expected = IselScheduleMetrics{
        .makespan = try iselTimeFloat(makespan_units),
        .makespan_units = makespan_units,
        .instr_cost = try instr_cost_sum.finish(),
        .instr_cost_units = instr_cost_sum.units,
        .spill_cost = try spill_cost_sum.finish(),
        .spill_cost_units = spill_cost_sum.units,
        .total_cost = try iselTimeFloat(total_cost_units),
        .total_cost_units = total_cost_units,
        .peak_regs = peak_regs,
        .total_peak_regs = total_peak_regs,
        .peak_memory_bytes = peak_mem_bytes,
        .peak_spill_bytes = peak_spill_bytes,
        .spill_traffic_bytes = @intCast(spill_traffic),
        .num_spills = num_spills,
        .num_reloads = num_reloads,
        .tied_reuses = tied_reuses,
        .issue_slots_used = @intCast(k),
        .digest = computeScheduleDigest(n, config.num_reg_classes, witness.steps, witness.orig_input_offsets, witness.orig_input_execs),
    };

    const got = witness.metrics;
    if (!sameFloatBits(got.makespan, expected.makespan) or got.makespan_units != expected.makespan_units) return error.InvalidIselSchedule;
    if (!sameFloatBits(got.instr_cost, expected.instr_cost) or got.instr_cost_units != expected.instr_cost_units) return error.InvalidIselSchedule;
    if (!sameFloatBits(got.spill_cost, expected.spill_cost) or got.spill_cost_units != expected.spill_cost_units) return error.InvalidIselSchedule;
    if (!sameFloatBits(got.total_cost, expected.total_cost) or got.total_cost_units != expected.total_cost_units) return error.InvalidIselSchedule;
    if (!std.mem.eql(u32, &got.peak_regs, &expected.peak_regs)) return error.InvalidIselSchedule;
    if (got.total_peak_regs != expected.total_peak_regs) return error.InvalidIselSchedule;
    if (got.peak_memory_bytes != expected.peak_memory_bytes) return error.InvalidIselSchedule;
    if (got.peak_spill_bytes != expected.peak_spill_bytes) return error.InvalidIselSchedule;
    if (got.spill_traffic_bytes != expected.spill_traffic_bytes) return error.InvalidIselSchedule;
    if (got.num_spills != expected.num_spills or got.num_reloads != expected.num_reloads) return error.InvalidIselSchedule;
    if (got.tied_reuses != expected.tied_reuses or got.issue_slots_used != expected.issue_slots_used) return error.InvalidIselSchedule;
    if (got.digest != expected.digest) return error.InvalidIselSchedule;

    return expected;
}

const CandidatePoint = struct {
    steps: [max_expanded_vertices]IselExecStep,
    num_steps: usize,
    orig_input_offsets: [max_original_vertices + 1]u32,
    orig_input_execs: [max_original_vertices * max_original_vertices]u32,
    orig_input_total: usize,
    metrics: IselScheduleMetrics,
};

const MemoKey = struct {
    completed_mask: u32,
    running_mask: u32,
    free_lane_mask: u8,
    live_sig: u64,
};

const MemoLabel = struct {
    now: IselTime,
    lane_free: [MAX_LANES]IselTime,
    running_mask: u32,
    running_fin: [max_expanded_vertices]IselTime,
    peak_regs: [MAX_REG_CLASSES]u32,
    total_peak_regs: u32,
    peak_mem_bytes: u64,
    peak_spill_bytes: u64,
    partial_cost: IselTime,
    tied_reuses: u32,

    fn dominates(a: *const @This(), b: *const @This(), num_lanes: u8, num_classes: u8) bool {
        if (a.now > b.now) return false;
        if (a.total_peak_regs > b.total_peak_regs) return false;
        if (a.peak_mem_bytes > b.peak_mem_bytes) return false;
        if (a.peak_spill_bytes > b.peak_spill_bytes) return false;
        if (a.partial_cost > b.partial_cost) return false;
        if (a.tied_reuses < b.tied_reuses) return false;
        for (0..num_classes) |c| {
            if (a.peak_regs[c] > b.peak_regs[c]) return false;
        }
        for (0..num_lanes) |l| {
            const af = @max(a.now, a.lane_free[l]);
            const bf = @max(b.now, b.lane_free[l]);
            if (af > bf) return false;
        }
        var rm = a.running_mask;
        while (rm != 0) {
            const r: usize = @ctz(rm);
            rm &= rm - 1;
            if (a.running_fin[r] > b.running_fin[r]) return false;
        }
        return true;
    }
};

const PlanSolver = struct {
    allocator: A,
    plan: *const ExpandedPlan,
    config: IselScheduleConfig,
    lat_budget_units: ?IselTime,
    cost_budget_units: ?IselTime,
    frontier: *std.ArrayList(CandidatePoint),
    frontier_truncated: *bool,
    plan_states: usize = 0,
    total_states: *usize,
    plan_hit_limit: bool = false,
    global_hit_limit: *bool,
    pruned_reg_bound: *usize,
    pruned_latency_bound: *usize,
    pruned_budget: *usize,
    pruned_dominated: *usize,
    memo: std.AutoHashMapUnmanaged(MemoKey, std.ArrayList(MemoLabel)) = .empty,
    steps_buf: [max_expanded_vertices]IselExecStep = undefined,

    const SearchState = struct {
        now: IselTime = 0,
        completed_mask: u32 = 0,
        running_mask: u32 = 0,
        running_fin: [max_expanded_vertices]IselTime = @splat(0),
        lane_free: [MAX_LANES]IselTime = @splat(0),
        rem_uses: [max_expanded_vertices]u32 = @splat(0),
        reg_buf: [max_expanded_vertices]u32 = @splat(invalid_u32),
        buf_refs: [max_expanded_vertices]u32 = @splat(0),
        live_buf_mask: u32 = 0,
        peak_regs: [MAX_REG_CLASSES]u32 = @splat(0),
        total_peak_regs: u32 = 0,
        peak_mem_bytes: u64 = 0,
        peak_spill_bytes: u64 = 0,
        partial_instr_cost: IselTime = 0,
        tied_reuses: u32 = 0,
        makespan_units: IselTime = 0,
        step_count: usize = 0,
    };

    fn deinitMemo(self: *@This()) void {
        var it = self.memo.valueIterator();
        while (it.next()) |list| list.deinit(self.allocator);
        self.memo.deinit(self.allocator);
    }

    fn finishRunning(self: *const @This(), st: *SearchState, e: usize) void {
        const bit = @as(u32, 1) << @as(u5, @intCast(e));
        st.running_mask &= ~bit;
        st.completed_mask |= bit;
        for (self.plan.execs[e].preds[0..self.plan.execs[e].pred_len]) |p| {
            st.rem_uses[p] -= 1;
            if (st.rem_uses[p] == 0 and !self.plan.execs[p].is_root) {
                const rb = st.reg_buf[p];
                if (rb != invalid_u32 and st.buf_refs[rb] > 0) {
                    st.buf_refs[rb] -= 1;
                    if (st.buf_refs[rb] == 0) st.live_buf_mask &= ~(@as(u32, 1) << @as(u5, @intCast(rb)));
                }
            }
        }
        if (st.rem_uses[e] == 0 and !self.plan.execs[e].is_root) {
            const rb = st.reg_buf[e];
            if (rb != invalid_u32 and st.buf_refs[rb] > 0) {
                st.buf_refs[rb] -= 1;
                if (st.buf_refs[rb] == 0) st.live_buf_mask &= ~(@as(u32, 1) << @as(u5, @intCast(rb)));
            }
        }
    }

    fn insertCandidate(self: *@This(), cand: CandidatePoint) IselError!void {
        const obj = self.config.objectives;
        const nc = self.config.num_reg_classes;
        for (self.frontier.items) |*q| {
            if (iselDominatesOrWinsTie(obj, q.metrics, cand.metrics, nc)) return;
        }
        var keep: usize = 0;
        for (self.frontier.items) |q| {
            if (!iselDominatesOrWinsTie(obj, cand.metrics, q.metrics, nc)) {
                self.frontier.items[keep] = q;
                keep += 1;
            }
        }
        self.frontier.items.len = keep;
        try self.frontier.append(self.allocator, cand);
        if (self.config.max_frontier_points != 0 and self.frontier.items.len > self.config.max_frontier_points) {
            self.frontier_truncated.* = true;
            const Ctx = struct {
                nc: u8,
                fn lt(ctx: @This(), x: CandidatePoint, y: CandidatePoint) bool {
                    return iselBetterMetrics(x.metrics, y.metrics, ctx.nc);
                }
            };
            std.sort.insertion(CandidatePoint, self.frontier.items, Ctx{ .nc = nc }, Ctx.lt);
            self.frontier.items.len = self.config.max_frontier_points;
        }
    }

    fn liveSig(self: *const @This(), st: *const SearchState) u64 {
        if (!self.plan.any_tieable) return 0;
        var h = std.hash.Wyhash.init(0x51a7_beef_1234_5678);
        h.update(std.mem.asBytes(&st.live_buf_mask));
        for (0..self.plan.num_execs) |e| {
            if (st.rem_uses[e] > 0 or self.plan.execs[e].is_root) {
                h.update(std.mem.asBytes(&st.reg_buf[e]));
                h.update(std.mem.asBytes(&st.buf_refs[e]));
            }
        }
        return h.final();
    }

    fn checkAndRecordMemo(self: *@This(), st: *const SearchState) IselError!bool {
        var free_mask: u8 = 0;
        for (0..self.config.num_issue_lanes) |l| {
            if (st.lane_free[l] <= st.now) free_mask |= (@as(u8, 1) << @as(u3, @intCast(l)));
        }
        const key = MemoKey{
            .completed_mask = st.completed_mask,
            .running_mask = st.running_mask,
            .free_lane_mask = free_mask,
            .live_sig = self.liveSig(st),
        };
        const label = MemoLabel{
            .now = st.now,
            .lane_free = st.lane_free,
            .running_mask = st.running_mask,
            .running_fin = st.running_fin,
            .peak_regs = st.peak_regs,
            .total_peak_regs = st.total_peak_regs,
            .peak_mem_bytes = st.peak_mem_bytes,
            .peak_spill_bytes = st.peak_spill_bytes,
            .partial_cost = st.partial_instr_cost,
            .tied_reuses = st.tied_reuses,
        };
        const gop = try self.memo.getOrPut(self.allocator, key);
        if (!gop.found_existing) {
            gop.value_ptr.* = .empty;
        } else {
            for (gop.value_ptr.items) |*prev| {
                if (prev.dominates(&label, self.config.num_issue_lanes, self.config.num_reg_classes)) {
                    self.pruned_dominated.* += 1;
                    return false;
                }
            }
            var keep: usize = 0;
            for (gop.value_ptr.items) |prev| {
                if (!label.dominates(&prev, self.config.num_issue_lanes, self.config.num_reg_classes)) {
                    gop.value_ptr.items[keep] = prev;
                    keep += 1;
                }
            }
            gop.value_ptr.items.len = keep;
        }
        if (gop.value_ptr.items.len < 32) {
            try gop.value_ptr.append(self.allocator, label);
        }
        return true;
    }

    fn dfs(self: *@This(), st_in: SearchState) IselError!void {
        if (self.global_hit_limit.* or self.plan_hit_limit) return;
        if (self.config.max_total_states != 0 and self.total_states.* >= self.config.max_total_states) {
            self.global_hit_limit.* = true;
            return;
        }
        if (self.config.max_plan_states != 0 and self.plan_states >= self.config.max_plan_states) {
            self.plan_hit_limit = true;
            return;
        }
        self.plan_states += 1;
        self.total_states.* += 1;

        var st = st_in;
        const k = self.plan.num_execs;
        const all_mask: u32 = if (k == 32) std.math.maxInt(u32) else (@as(u32, 1) << @as(u5, @intCast(k))) - 1;

        var rm = st.running_mask;
        while (rm != 0) {
            const r: usize = @ctz(rm);
            rm &= rm - 1;
            if (st.running_fin[r] <= st.now) {
                self.finishRunning(&st, r);
            }
        }

        if (st.step_count == k) {
            var fin_m = st.makespan_units;
            var rem_r = st.running_mask;
            while (rem_r != 0) {
                const r: usize = @ctz(rem_r);
                rem_r &= rem_r - 1;
                fin_m = @max(fin_m, st.running_fin[r]);
            }
            if (self.lat_budget_units) |lb| {
                if (fin_m > lb) {
                    self.pruned_budget.* += 1;
                    return;
                }
            }
            const tot_cost_u = try addTime(st.partial_instr_cost, self.plan.plan_spill_cost);
            if (self.cost_budget_units) |cb| {
                if (tot_cost_u > cb) {
                    self.pruned_budget.* += 1;
                    return;
                }
            }
            const metrics = IselScheduleMetrics{
                .makespan = try iselTimeFloat(fin_m),
                .makespan_units = fin_m,
                .instr_cost = try iselTimeFloat(st.partial_instr_cost),
                .instr_cost_units = st.partial_instr_cost,
                .spill_cost = try iselTimeFloat(self.plan.plan_spill_cost),
                .spill_cost_units = self.plan.plan_spill_cost,
                .total_cost = try iselTimeFloat(tot_cost_u),
                .total_cost_units = tot_cost_u,
                .peak_regs = st.peak_regs,
                .total_peak_regs = st.total_peak_regs,
                .peak_memory_bytes = st.peak_mem_bytes,
                .peak_spill_bytes = st.peak_spill_bytes,
                .spill_traffic_bytes = self.plan.plan_spill_traffic_bytes,
                .num_spills = self.plan.num_spills,
                .num_reloads = self.plan.num_reloads,
                .tied_reuses = st.tied_reuses,
                .issue_slots_used = @intCast(k),
                .digest = computeScheduleDigest(
                    self.plan.num_orig,
                    self.config.num_reg_classes,
                    self.steps_buf[0..k],
                    self.plan.orig_input_offsets[0 .. self.plan.num_orig + 1],
                    self.plan.orig_input_execs[0..self.plan.orig_input_total],
                ),
            };
            var cand = CandidatePoint{
                .steps = undefined,
                .num_steps = k,
                .orig_input_offsets = self.plan.orig_input_offsets,
                .orig_input_execs = self.plan.orig_input_execs,
                .orig_input_total = self.plan.orig_input_total,
                .metrics = metrics,
            };
            @memcpy(cand.steps[0..k], self.steps_buf[0..k]);
            try self.insertCandidate(cand);
            return;
        }

        if (self.config.enable_dominance_pruning) {
            const su = computeSethiUllmanLowerBounds(
                self.plan,
                self.config.num_reg_classes,
                st.completed_mask,
                st.running_mask,
                st.live_buf_mask,
                &st.reg_buf,
                &st.rem_uses,
                st.peak_regs,
                st.total_peak_regs,
            );
            for (0..self.config.num_reg_classes) |c| {
                if (su.class_lb[c] > self.config.reg_caps[c]) {
                    self.pruned_reg_bound.* += 1;
                    return;
                }
            }
            if (su.total_lb > self.config.total_reg_cap) {
                self.pruned_reg_bound.* += 1;
                return;
            }

            const lat_lb = @max(st.makespan_units, computeLatencyLowerBound(
                self.plan,
                self.config.num_issue_lanes,
                st.now,
                st.completed_mask,
                st.running_mask,
                &st.running_fin,
                &st.lane_free,
            ));
            if (self.lat_budget_units) |lb| {
                if (lat_lb > lb) {
                    self.pruned_latency_bound.* += 1;
                    return;
                }
            }

            var rem_min_cost: IselTime = 0;
            const unsched = all_mask & ~(st.completed_mask | st.running_mask);
            var um = unsched;
            while (um != 0) {
                const u: usize = @ctz(um);
                um &= um - 1;
                rem_min_cost += self.plan.execs[u].min_cost;
            }
            const cost_lb = st.partial_instr_cost + rem_min_cost + self.plan.plan_spill_cost;
            if (self.cost_budget_units) |cb| {
                if (cost_lb > cb) {
                    self.pruned_budget.* += 1;
                    return;
                }
            }

            if (!self.frontier_truncated.*) {
                for (self.frontier.items) |*inc| {
                    if (strictlyDominatesLowerBound(
                        self.config.objectives,
                        inc.metrics,
                        lat_lb,
                        self.plan.plan_spill_cost,
                        cost_lb,
                        su.total_lb,
                        su.class_lb,
                        st.peak_mem_bytes,
                        self.config.num_reg_classes,
                    )) {
                        self.pruned_dominated.* += 1;
                        return;
                    }
                }
            }

            if (!(try self.checkAndRecordMemo(&st))) return;
        }

        const unsched = all_mask & ~(st.completed_mask | st.running_mask);
        var um = unsched;
        while (um != 0) {
            const u: usize = @ctz(um);
            um &= um - 1;
            const ex = &self.plan.execs[u];
            if ((ex.pred_mask & st.completed_mask) != ex.pred_mask) continue;

            for (0..self.config.num_issue_lanes) |l_| {
                const l: u8 = @intCast(l_);
                if ((ex.issue_mask & (@as(u8, 1) << @as(u3, @intCast(l)))) == 0) continue;
                if (st.lane_free[l] > st.now) continue;

                var tie_opts: [max_original_vertices + 1]?u8 = undefined;
                var n_ties: usize = 0;
                if (self.config.allow_tied_inputs and ex.kind == .compute and ex.can_tie_input != 0) {
                    for (0..ex.raw_input_len) |arg| {
                        if (arg >= 64) break;
                        if ((ex.can_tie_input & (@as(u64, 1) << @as(u6, @intCast(arg)))) == 0) continue;
                        const inp = ex.raw_inputs[arg];
                        if (self.plan.execs[inp].is_root or st.rem_uses[inp] != 1) continue;
                        var dup = false;
                        for (0..ex.raw_input_len) |other| {
                            if (other != arg and ex.raw_inputs[other] == inp) {
                                dup = true;
                                break;
                            }
                        }
                        if (dup) continue;
                        if (self.plan.execs[inp].out_bytes != ex.out_bytes) continue;
                        var match = true;
                        for (0..self.config.num_reg_classes) |c| {
                            if (self.plan.execs[inp].out_regs[c] != ex.out_regs[c]) {
                                match = false;
                                break;
                            }
                        }
                        if (!match) continue;
                        const rb = st.reg_buf[inp];
                        if (rb == invalid_u32 or st.buf_refs[rb] == 0) continue;
                        tie_opts[n_ties] = @intCast(arg);
                        n_ties += 1;
                    }
                }
                tie_opts[n_ties] = null;
                n_ties += 1;

                for (tie_opts[0..n_ties]) |tie_opt| {
                    var next = st;
                    if (tie_opt) |arg| {
                        const inp = ex.raw_inputs[arg];
                        next.reg_buf[u] = next.reg_buf[inp];
                        next.buf_refs[next.reg_buf[u]] += 1;
                        next.tied_reuses += 1;
                    } else {
                        next.reg_buf[u] = @intCast(u);
                        next.buf_refs[u] += 1;
                        next.live_buf_mask |= (@as(u32, 1) << @as(u5, @intCast(u)));
                    }

                    const iss_end = try addTime(next.now, ex.lane_iss[l]);
                    const fin = try addTime(next.now, ex.lane_lat[l]);
                    next.running_mask |= (@as(u32, 1) << @as(u5, @intCast(u)));
                    next.running_fin[u] = fin;
                    next.lane_free[l] = iss_end;
                    next.makespan_units = @max(next.makespan_units, fin);
                    next.partial_instr_cost = try addTime(next.partial_instr_cost, ex.lane_cost[l]);

                    var live_cls: [MAX_REG_CLASSES]u64 = @splat(0);
                    var live_tot: u64 = 0;
                    var live_mem: u128 = 0;
                    var live_sp: u128 = 0;
                    var lb_m = next.live_buf_mask;
                    while (lb_m != 0) {
                        const b: usize = @ctz(lb_m);
                        lb_m &= lb_m - 1;
                        for (0..self.config.num_reg_classes) |c| {
                            live_cls[c] += self.plan.execs[b].out_regs[c];
                            live_tot += self.plan.execs[b].out_regs[c];
                        }
                        live_mem += self.plan.execs[b].out_bytes;
                        if (self.plan.execs[b].kind == .spill_store) live_sp += self.plan.execs[b].spill_bytes;
                    }
                    var r_m = next.running_mask;
                    while (r_m != 0) {
                        const r: usize = @ctz(r_m);
                        r_m &= r_m - 1;
                        for (0..self.config.num_reg_classes) |c| {
                            live_cls[c] += self.plan.execs[r].clobber_regs[c];
                            live_tot += self.plan.execs[r].clobber_regs[c];
                        }
                        live_mem += self.plan.execs[r].scr_bytes;
                    }

                    var budget_ok = true;
                    for (0..self.config.num_reg_classes) |c| {
                        if (live_cls[c] > std.math.maxInt(u32)) return error.InvalidRegisterModel;
                        const v: u32 = @intCast(live_cls[c]);
                        next.peak_regs[c] = @max(next.peak_regs[c], v);
                        if (next.peak_regs[c] > self.config.reg_caps[c]) {
                            budget_ok = false;
                            break;
                        }
                    }
                    if (!budget_ok) {
                        self.pruned_budget.* += 1;
                        continue;
                    }
                    if (live_tot > std.math.maxInt(u32)) return error.InvalidRegisterModel;
                    next.total_peak_regs = @max(next.total_peak_regs, @as(u32, @intCast(live_tot)));
                    if (next.total_peak_regs > self.config.total_reg_cap) {
                        self.pruned_budget.* += 1;
                        continue;
                    }
                    if (live_mem > std.math.maxInt(u64)) return error.InvalidMemoryModel;
                    next.peak_mem_bytes = @max(next.peak_mem_bytes, @as(u64, @intCast(live_mem)));
                    if (next.peak_mem_bytes > self.config.memory_budget) {
                        self.pruned_budget.* += 1;
                        continue;
                    }
                    if (live_sp > std.math.maxInt(u64)) return error.InvalidMemoryModel;
                    next.peak_spill_bytes = @max(next.peak_spill_bytes, @as(u64, @intCast(live_sp)));
                    if (next.peak_spill_bytes > self.config.spill.max_spill_bytes) {
                        self.pruned_budget.* += 1;
                        continue;
                    }
                    if (self.lat_budget_units) |lb| {
                        if (next.makespan_units > lb) {
                            self.pruned_budget.* += 1;
                            continue;
                        }
                    }

                    if (fin == next.now) {
                        self.finishRunning(&next, u);
                    }

                    self.steps_buf[next.step_count] = .{
                        .exec_idx = @intCast(u),
                        .orig_node = ex.orig_node,
                        .kind = ex.kind,
                        .reload_group = ex.reload_group,
                        .lane = l,
                        .start_units = next.now,
                        .issue_end_units = iss_end,
                        .finish_units = fin,
                        .tied_input = tie_opt,
                    };
                    next.step_count += 1;

                    try self.dfs(next);
                    if (self.global_hit_limit.* or self.plan_hit_limit) return;
                }
            }
        }

        var next_event: ?IselTime = null;
        var rr = st.running_mask;
        while (rr != 0) {
            const r: usize = @ctz(rr);
            rr &= rr - 1;
            if (st.running_fin[r] > st.now) {
                next_event = if (next_event) |cur| @min(cur, st.running_fin[r]) else st.running_fin[r];
            }
        }
        for (0..self.config.num_issue_lanes) |l| {
            if (st.lane_free[l] > st.now) {
                next_event = if (next_event) |cur| @min(cur, st.lane_free[l]) else st.lane_free[l];
            }
        }
        if (next_event) |t_next| {
            var adv = st;
            adv.now = t_next;
            try self.dfs(adv);
        }
    }
};

fn buildExpandedPlan(
    comptime L: type,
    dag: *const lang.DagExpr(L),
    models: []const IselNodeModel,
    config: IselScheduleConfig,
    is_root: *const [max_original_vertices]bool,
    is_spilled: *const [max_original_vertices]bool,
    consumer_list: *const [max_original_vertices][max_original_vertices]u32,
    consumer_len: *const [max_original_vertices]u8,
    consumer_group: *const [max_original_vertices][max_original_vertices]u8,
    reload_groups_of: *const [max_original_vertices]u8,
    out: *ExpandedPlan,
) IselError!bool {
    const n = dag.nodes.items.len;
    out.* = .{ .num_orig = n, .num_execs = 0 };

    var total_execs: usize = n;
    for (0..n) |u| {
        if (is_spilled[u]) {
            total_execs += 1 + @as(usize, reload_groups_of[u]);
        }
    }
    if (total_execs > config.max_expanded_vertices) return false;

    const store_mask = config.spill.effectiveStoreMask(config.num_issue_lanes);
    const reload_mask = config.spill.effectiveReloadMask(config.num_issue_lanes);

    var store_exec: [max_original_vertices]u32 = @splat(invalid_u32);
    var reload_exec: [max_original_vertices][max_reloads_per_value_cap]u32 = @splat(@splat(invalid_u32));

    var next_exec: usize = n;
    var spill_cost_sum = IselExactSum{};
    var spill_traffic: u128 = 0;
    var num_spills: u32 = 0;
    var num_reloads: u32 = 0;

    for (0..n) |u| {
        const m = models[u];
        var l_lat: [MAX_LANES]IselTime = @splat(0);
        var l_iss: [MAX_LANES]IselTime = @splat(0);
        var l_cost: [MAX_LANES]IselTime = @splat(0);
        var min_lat: IselTime = std.math.maxInt(IselTime);
        var min_iss: IselTime = std.math.maxInt(IselTime);
        var min_cost: IselTime = std.math.maxInt(IselTime);
        for (0..config.num_issue_lanes) |l_| {
            const l: u8 = @intCast(l_);
            if ((m.issue_mask & (@as(u8, 1) << @as(u3, @intCast(l)))) == 0) continue;
            const lat = try iselTimeUnits(m.latencyOnLane(l));
            const iss = try iselTimeUnits(m.issueOnLane(l));
            const cst = try iselTimeUnits(m.instr_cost orelse m.latencyOnLane(l));
            l_lat[l] = lat;
            l_iss[l] = iss;
            l_cost[l] = cst;
            min_lat = @min(min_lat, lat);
            min_iss = @min(min_iss, iss);
            min_cost = @min(min_cost, cst);
        }
        var tot_out: u32 = 0;
        var tot_clob: u32 = 0;
        for (0..config.num_reg_classes) |c| {
            tot_out += m.out_regs[c];
            tot_clob += m.clobber_regs[c];
        }
        out.execs[u] = .{
            .orig_node = @intCast(u),
            .kind = .compute,
            .reload_group = 0,
            .issue_mask = m.issue_mask,
            .lane_lat = l_lat,
            .lane_iss = l_iss,
            .lane_cost = l_cost,
            .min_lat = min_lat,
            .min_iss = min_iss,
            .min_cost = min_cost,
            .out_regs = m.out_regs,
            .clobber_regs = m.clobber_regs,
            .total_out_regs = tot_out,
            .total_clobber_regs = tot_clob,
            .out_bytes = m.out_bytes,
            .scr_bytes = m.scr_bytes,
            .spill_bytes = 0,
            .can_tie_input = m.can_tie_input,
            .is_root = is_root[u],
        };

        if (is_spilled[u]) {
            const sb = try computeSpillBytes(m, config);
            if (sb == 0 or sb > config.spill.max_spill_bytes) return false;
            const s_lat = try computeSpillOpLatency(
                config.spill.store_latency,
                config.spill.store_per_reg_latency,
                tot_out,
                config.spill.store_issue_cycles,
            );
            const r_lat = try computeSpillOpLatency(
                config.spill.reload_latency,
                config.spill.reload_per_reg_latency,
                tot_out,
                config.spill.reload_issue_cycles,
            );
            const s_cost = try computeSpillOpCost(config.spill.spill_cost_per_store, config.spill.spill_cost_per_byte, sb);
            const r_cost = try computeSpillOpCost(config.spill.spill_cost_per_reload, config.spill.spill_cost_per_byte, sb);

            try spill_cost_sum.addUnits(s_cost);
            spill_traffic += sb;
            num_spills += 1;

            var s_clob_tot: u32 = 0;
            var r_clob_tot: u32 = 0;
            for (0..config.num_reg_classes) |c| {
                s_clob_tot += config.spill.store_clobber_regs[c];
                r_clob_tot += config.spill.reload_clobber_regs[c];
            }

            const se = next_exec;
            next_exec += 1;
            store_exec[u] = @intCast(se);
            out.execs[se] = .{
                .orig_node = @intCast(u),
                .kind = .spill_store,
                .reload_group = 0,
                .issue_mask = store_mask,
                .lane_lat = @splat(s_lat.lat),
                .lane_iss = @splat(s_lat.iss),
                .lane_cost = @splat(0),
                .min_lat = s_lat.lat,
                .min_iss = s_lat.iss,
                .min_cost = 0,
                .out_regs = @splat(0),
                .clobber_regs = config.spill.store_clobber_regs,
                .total_out_regs = 0,
                .total_clobber_regs = s_clob_tot,
                .out_bytes = 0,
                .scr_bytes = 0,
                .spill_bytes = sb,
                .can_tie_input = 0,
                .is_root = false,
                .raw_input_len = 1,
            };
            out.execs[se].raw_inputs[0] = @intCast(u);

            const R = reload_groups_of[u];
            for (0..R) |g| {
                try spill_cost_sum.addUnits(r_cost);
                spill_traffic += sb;
                num_reloads += 1;
                const re = next_exec;
                next_exec += 1;
                reload_exec[u][g] = @intCast(re);
                out.execs[re] = .{
                    .orig_node = @intCast(u),
                    .kind = .spill_reload,
                    .reload_group = @intCast(g + 1),
                    .issue_mask = reload_mask,
                    .lane_lat = @splat(r_lat.lat),
                    .lane_iss = @splat(r_lat.iss),
                    .lane_cost = @splat(0),
                    .min_lat = r_lat.lat,
                    .min_iss = r_lat.iss,
                    .min_cost = 0,
                    .out_regs = m.out_regs,
                    .clobber_regs = config.spill.reload_clobber_regs,
                    .total_out_regs = tot_out,
                    .total_clobber_regs = r_clob_tot,
                    .out_bytes = m.out_bytes,
                    .scr_bytes = 0,
                    .spill_bytes = 0,
                    .can_tie_input = 0,
                    .is_root = false,
                    .raw_input_len = 1,
                };
                out.execs[re].raw_inputs[0] = @intCast(se);
            }
        }
    }

    if (spill_traffic > std.math.maxInt(u64) or spill_traffic > config.spill.max_spill_traffic_bytes) {
        return false;
    }
    if (config.spill.max_spill_cost) |sc| {
        const sc_u = try iselTimeUnits(sc);
        if (spill_cost_sum.units > sc_u) return false;
    }

    var flat_pos: usize = 0;
    for (dag.nodes.items, 0..) |*node, u| {
        out.orig_input_offsets[u] = @intCast(flat_pos);
        const kids = node.children();
        out.execs[u].raw_input_len = @intCast(kids.len);
        for (kids, 0..) |ch, ci| {
            const p = ch.index();
            var sup: u32 = @intCast(p);
            if (is_spilled[p]) {
                for (0..consumer_len[p]) |idx| {
                    if (consumer_list[p][idx] == u) {
                        const grp = consumer_group[p][idx];
                        if (grp > 0) sup = reload_exec[p][grp - 1];
                        break;
                    }
                }
            }
            out.execs[u].raw_inputs[ci] = sup;
            out.orig_input_execs[flat_pos] = sup;
            flat_pos += 1;
        }
    }
    out.orig_input_offsets[n] = @intCast(flat_pos);
    out.orig_input_total = flat_pos;
    out.num_execs = next_exec;
    out.plan_spill_cost = spill_cost_sum.units;
    out.plan_spill_traffic_bytes = @intCast(spill_traffic);
    out.num_spills = num_spills;
    out.num_reloads = num_reloads;
    out.finalizeGraph(config.num_reg_classes, config.allow_tied_inputs);
    return true;
}

/// Exact Register-Pressure & Instruction-Selection Pareto Branch-and-Bound Extractor.
pub fn extractIselParetoOptimal(
    comptime L: type,
    comptime CF: type,
    allocator: A,
    dag: *const lang.DagExpr(L),
    cf: *const CF,
    config: IselScheduleConfig,
) IselError!IselParetoResult(L) {
    try config.validate();
    const models = try readIselNodeModels(L, CF, allocator, dag, cf, config);
    defer allocator.free(models);

    const n = dag.nodes.items.len;
    const lat_budget_u: ?IselTime = if (config.latency_budget) |lb| try iselTimeUnits(lb) else null;
    const cost_budget_u: ?IselTime = if (config.cost_budget) |cb| try iselTimeUnits(cb) else null;

    var is_root: [max_original_vertices]bool = @splat(false);
    for (dag.roots.items) |r| is_root[r.index()] = true;

    var consumer_list: [max_original_vertices][max_original_vertices]u32 = @splat(@splat(invalid_u32));
    var consumer_len: [max_original_vertices]u8 = @splat(0);
    for (dag.nodes.items, 0..) |*node, u| {
        for (node.children(), 0..) |ch, ci| {
            if (std.mem.indexOfScalar(Id, node.children()[0..ci], ch) != null) continue;
            const p = ch.index();
            consumer_list[p][consumer_len[p]] = @intCast(u);
            consumer_len[p] += 1;
        }
    }

    var spill_cands: [max_original_vertices]u32 = undefined;
    var n_spill_cands: usize = 0;
    if (config.spill.spillingActive()) {
        for (0..n) |u| {
            if (is_root[u] or consumer_len[u] == 0) continue;
            const sp_ok = models[u].spillable orelse config.spill.allow_spill_all;
            if (!sp_ok) continue;
            if (models[u].totalOutRegs(config.num_reg_classes) == 0) continue;
            const sb = try computeSpillBytes(models[u], config);
            if (sb == 0 or sb > config.spill.max_spill_bytes) continue;
            spill_cands[n_spill_cands] = @intCast(u);
            n_spill_cands += 1;
        }
    }

    var frontier: std.ArrayList(CandidatePoint) = .empty;
    defer frontier.deinit(allocator);

    var frontier_truncated = false;
    var plan_hit_limit = false;
    var global_hit_limit = false;
    var expansions_evaluated: usize = 0;
    var total_states: usize = 0;
    var pruned_reg_bound: usize = 0;
    var pruned_latency_bound: usize = 0;
    var pruned_budget: usize = 0;
    var pruned_dominated: usize = 0;

    const EnumCtx = struct {
        allocator: A,
        dag: *const lang.DagExpr(L),
        models: []const IselNodeModel,
        config: IselScheduleConfig,
        lat_budget_u: ?IselTime,
        cost_budget_u: ?IselTime,
        is_root: *const [max_original_vertices]bool,
        consumer_list: *const [max_original_vertices][max_original_vertices]u32,
        consumer_len: *const [max_original_vertices]u8,
        spill_cands: []const u32,
        is_spilled: [max_original_vertices]bool = @splat(false),
        consumer_group: [max_original_vertices][max_original_vertices]u8 = @splat(@splat(0)),
        reload_groups_of: [max_original_vertices]u8 = @splat(0),
        frontier: *std.ArrayList(CandidatePoint),
        frontier_truncated: *bool,
        plan_hit_limit: *bool,
        global_hit_limit: *bool,
        expansions_evaluated: *usize,
        total_states: *usize,
        pruned_reg_bound: *usize,
        pruned_latency_bound: *usize,
        pruned_budget: *usize,
        pruned_dominated: *usize,
        skipped_by_exp_cap: bool = false,

        fn solveCurrentPlan(self: *@This()) IselError!void {
            if (self.global_hit_limit.*) return;
            if (self.config.max_expansions != 0 and self.expansions_evaluated.* >= self.config.max_expansions) {
                self.global_hit_limit.* = true;
                return;
            }
            var plan: ExpandedPlan = undefined;
            const built = try buildExpandedPlan(
                L,
                self.dag,
                self.models,
                self.config,
                self.is_root,
                &self.is_spilled,
                self.consumer_list,
                self.consumer_len,
                &self.consumer_group,
                &self.reload_groups_of,
                &plan,
            );
            if (!built) {
                var needed: usize = self.dag.nodes.items.len;
                for (0..self.dag.nodes.items.len) |u| {
                    if (self.is_spilled[u]) needed += 1 + @as(usize, self.reload_groups_of[u]);
                }
                if (needed > self.config.max_expanded_vertices) self.skipped_by_exp_cap = true;
                self.pruned_budget.* += 1;
                return;
            }
            self.expansions_evaluated.* += 1;

            if (self.cost_budget_u) |cb| {
                if (plan.min_instr_cost + plan.plan_spill_cost > cb) {
                    self.pruned_budget.* += 1;
                    return;
                }
            }

            var solver = PlanSolver{
                .allocator = self.allocator,
                .plan = &plan,
                .config = self.config,
                .lat_budget_units = self.lat_budget_u,
                .cost_budget_units = self.cost_budget_u,
                .frontier = self.frontier,
                .frontier_truncated = self.frontier_truncated,
                .total_states = self.total_states,
                .global_hit_limit = self.global_hit_limit,
                .pruned_reg_bound = self.pruned_reg_bound,
                .pruned_latency_bound = self.pruned_latency_bound,
                .pruned_budget = self.pruned_budget,
                .pruned_dominated = self.pruned_dominated,
            };
            defer solver.deinitMemo();

            var init_st = PlanSolver.SearchState{};
            for (0..plan.num_execs) |e| {
                init_st.rem_uses[e] = plan.execs[e].succ_len;
            }
            try solver.dfs(init_st);
            if (solver.plan_hit_limit) self.plan_hit_limit.* = true;
        }

        fn enumPartitions(
            self: *@This(),
            cand_idx: usize,
            u: u32,
            ci: usize,
            d: usize,
            used_groups: u8,
            spilled_so_far: u8,
            max_r: u8,
        ) IselError!void {
            if (self.global_hit_limit.*) return;
            if (ci == d) {
                if (used_groups == 0) return;
                self.is_spilled[u] = true;
                self.reload_groups_of[u] = used_groups;
                try self.enumCandidates(cand_idx + 1, spilled_so_far + 1);
                self.is_spilled[u] = false;
                self.reload_groups_of[u] = 0;
                return;
            }
            self.consumer_group[u][ci] = 0;
            try self.enumPartitions(cand_idx, u, ci + 1, d, used_groups, spilled_so_far, max_r);
            if (self.global_hit_limit.*) return;

            for (1..@as(usize, used_groups) + 1) |g| {
                self.consumer_group[u][ci] = @intCast(g);
                try self.enumPartitions(cand_idx, u, ci + 1, d, used_groups, spilled_so_far, max_r);
                if (self.global_hit_limit.*) return;
            }

            if (used_groups < max_r and self.dag.nodes.items.len + 1 + used_groups < self.config.max_expanded_vertices) {
                self.consumer_group[u][ci] = used_groups + 1;
                try self.enumPartitions(cand_idx, u, ci + 1, d, used_groups + 1, spilled_so_far, max_r);
            }
        }

        fn enumCandidates(self: *@This(), cand_idx: usize, spilled_so_far: u8) IselError!void {
            if (self.global_hit_limit.*) return;
            if (cand_idx == self.spill_cands.len) {
                try self.solveCurrentPlan();
                return;
            }
            const u = self.spill_cands[cand_idx];
            self.is_spilled[u] = false;
            self.reload_groups_of[u] = 0;
            try self.enumCandidates(cand_idx + 1, spilled_so_far);
            if (self.global_hit_limit.*) return;

            if (spilled_so_far < self.config.spill.max_spilled_values) {
                const max_r = self.config.spill.max_reloads_per_value;
                try self.enumPartitions(cand_idx, u, 0, self.consumer_len[u], 0, spilled_so_far, max_r);
            }
        }
    };

    var ectx = EnumCtx{
        .allocator = allocator,
        .dag = dag,
        .models = models,
        .config = config,
        .lat_budget_u = lat_budget_u,
        .cost_budget_u = cost_budget_u,
        .is_root = &is_root,
        .consumer_list = &consumer_list,
        .consumer_len = &consumer_len,
        .spill_cands = spill_cands[0..n_spill_cands],
        .frontier = &frontier,
        .frontier_truncated = &frontier_truncated,
        .plan_hit_limit = &plan_hit_limit,
        .global_hit_limit = &global_hit_limit,
        .expansions_evaluated = &expansions_evaluated,
        .total_states = &total_states,
        .pruned_reg_bound = &pruned_reg_bound,
        .pruned_latency_bound = &pruned_latency_bound,
        .pruned_budget = &pruned_budget,
        .pruned_dominated = &pruned_dominated,
    };
    try ectx.enumCandidates(0, 0);

    const SortCtx = struct {
        nc: u8,
        fn lt(ctx: @This(), x: CandidatePoint, y: CandidatePoint) bool {
            if (iselBetterMetrics(x.metrics, y.metrics, ctx.nc)) return true;
            if (iselBetterMetrics(y.metrics, x.metrics, ctx.nc)) return false;
            return x.metrics.digest < y.metrics.digest;
        }
    };
    std.sort.insertion(CandidatePoint, frontier.items, SortCtx{ .nc = config.num_reg_classes }, SortCtx.lt);

    var out_points: std.ArrayList(IselScheduleWitness(L)) = .empty;
    errdefer {
        for (out_points.items) |*p| p.deinit(allocator);
        out_points.deinit(allocator);
    }
    try out_points.ensureTotalCapacity(allocator, frontier.items.len);

    for (frontier.items) |*cand| {
        var w = blk: {
            var cloned = lang.DagExpr(L){};
            errdefer cloned.deinit(allocator);
            try cloned.nodes.ensureTotalCapacity(allocator, dag.nodes.items.len);
            for (dag.nodes.items) |node| {
                cloned.nodes.appendAssumeCapacity(try lang.cloneNode(L, node, allocator));
            }
            try cloned.roots.appendSlice(allocator, dag.roots.items);

            const steps = try allocator.alloc(IselExecStep, cand.num_steps);
            errdefer allocator.free(steps);
            @memcpy(steps, cand.steps[0..cand.num_steps]);

            const offs = try allocator.alloc(u32, n + 1);
            errdefer allocator.free(offs);
            @memcpy(offs, cand.orig_input_offsets[0 .. n + 1]);

            const in_execs = try allocator.alloc(u32, cand.orig_input_total);
            errdefer allocator.free(in_execs);
            @memcpy(in_execs, cand.orig_input_execs[0..cand.orig_input_total]);

            break :blk IselScheduleWitness(L){
                .source = cloned,
                .num_reg_classes = config.num_reg_classes,
                .steps = steps,
                .orig_input_offsets = offs,
                .orig_input_execs = in_execs,
                .metrics = cand.metrics,
            };
        };
        errdefer w.deinit(allocator);

        _ = try verifyIselScheduleStrict(L, CF, allocator, &w, cf, config);
        out_points.appendAssumeCapacity(w);
    }

    // Verbatim conservative `is_exact` / `search_complete` contract (matching G34-G40):
    // ANY positive `max_plan_states` or `max_total_states` clears `is_exact` & `search_complete`.
    const hit = plan_hit_limit or global_hit_limit or ectx.skipped_by_exp_cap;
    const exact = !hit and !frontier_truncated and
        config.max_plan_states == 0 and config.max_total_states == 0;

    return .{
        .points = try out_points.toOwnedSlice(allocator),
        .is_exact = exact,
        .search_complete = exact,
        .hit_limit = hit,
        .plan_hit_limit = plan_hit_limit,
        .global_hit_limit = global_hit_limit,
        .frontier_truncated = frontier_truncated,
        .precision_fallback = false,
        .expansions_evaluated = expansions_evaluated,
        .search_states = total_states,
        .pruned_reg_bound = pruned_reg_bound,
        .pruned_latency_bound = pruned_latency_bound,
        .pruned_budget = pruned_budget,
        .pruned_dominated = pruned_dominated,
        .candidates_evaluated = 1,
        .choice_space_complete = true,
    };
}
