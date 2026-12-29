//! Exact Multi-Objective Pareto Frontier DAG Extractor (`(latency, peak_memory)` & `(latency, resource)`).
//!
//! Compiler backends (Axiom/Forge/Elen) need the complete non-dominated Pareto
//! frontier across `(latency, peak_live_bytes)` — not just a single weighted-sum
//! scalarization (which misses non-convex interior Pareto points!).
//!
//! `extractParetoFrontier` runs exact discrete epsilon-constraint optimization over
//! `PeakMemoryDagExtractor` (min-fill treewidth frontier DP + mandatory-cut choice
//! branching + optional in-place buffer aliasing), stepping `budget = peak_bytes - 1`
//! and eliminating weakly dominated equal-latency points so every returned frontier
//! satisfies:
//!   1. `L_0 < L_1 < ... < L_{k-1}` (strictly increasing latency),
//!   2. `M_0 > M_1 > ... > M_{k-1}` (strictly decreasing peak live bytes),
//!   3. Every point carries an independently verified `DagExpr`, topological `schedule`,
//!      and `alias_inputs` witness (`verifyPeakScheduleWithAliases`),
//!   4. `is_complete == true` iff the entire frontier in `[min_memory_budget, max_memory_budget]`
//!      was provably enumerated without hitting `max_points` or search caps.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang = @import("language.zig");
const eg_mod = @import("egraph.zig");
const extract_mod = @import("extract.zig");
const opt_mod = @import("optimal_extract.zig");

pub const ParetoConfig = struct {
    /// Upper bound on peak live memory bytes (inclusive). Default: unlimited.
    max_memory_budget: u64 = std.math.maxInt(u64),
    /// Optional lower bound on peak live memory bytes (inclusive).
    min_memory_budget: u64 = 0,
    /// Maximum number of non-dominated Pareto points to collect (0 = unlimited).
    max_points: usize = 64,
    /// Per-epsilon-step schedule state cap forwarded to `PeakMemoryDagExtractor` (0 = unlimited).
    max_states_per_solve: usize = 100_000,
    /// Per-epsilon-step choice-branch cap forwarded to `PeakMemoryDagExtractor` (0 = unlimited).
    max_choice_branches_per_solve: usize = 100_000,
    max_vertices: usize = 4096,
    /// Honor optional `CF.aliasInput(node)` destructive in-place buffer reuse hints.
    allow_in_place: bool = true,
    /// Tolerance for treating two latencies as equal during weak-dominance pruning.
    cost_epsilon: f64 = 1e-9,
};

pub const ResourceParetoConfig = struct {
    /// Upper bound on cumulative secondary resource (inclusive).
    max_resource_budget: f64 = std.math.inf(f64),
    /// Minimum discrete decrement between successive resource budgets (e.g. `1.0` for integer bytes/regs).
    resource_step: f64 = 1.0,
    /// Maximum non-dominated Pareto points to collect (0 = unlimited).
    max_points: usize = 64,
    /// Per-step Branch-and-Bound state cap forwarded to `extractConstrainedOptimal`.
    max_states_per_solve: usize = 200_000,
    cost_epsilon: f64 = 1e-9,
};

pub fn ParetoFrontier(comptime Language: type) type {
    return struct {
        const Self = @This();

        pub const Point = struct {
            dag: lang.DagExpr(Language),
            schedule: []Id,
            alias_inputs: []?u32,
            latency: f64,
            peak_bytes: u64,
            search_states: usize,
            is_exact: bool,

            pub fn deinit(self: *Point, allocator: Allocator) void {
                self.dag.deinit(allocator);
                allocator.free(self.schedule);
                allocator.free(self.alias_inputs);
                self.* = undefined;
            }
        };

        points: []Point,
        solves: usize,
        total_search_states: usize,
        treewidth: usize,
        /// `true` iff every non-dominated Pareto point in `[min_memory_budget, max_memory_budget]`
        /// was found with `is_exact == true` and without truncating at `max_points`.
        is_complete: bool,

        pub fn deinit(self: *Self, allocator: Allocator) void {
            for (self.points) |*pt| pt.deinit(allocator);
            allocator.free(self.points);
            self.* = undefined;
        }

        /// Returns the minimum-latency Pareto point whose `peak_bytes <= budget`, or `null`.
        pub fn bestUnderBudget(self: *const Self, budget: u64) ?*const Point {
            for (self.points) |*pt| {
                if (pt.peak_bytes <= budget) return pt;
            }
            return null;
        }

        /// Returns the minimum-peak-memory Pareto point whose `latency <= max_latency`, or `null`.
        pub fn bestUnderLatency(self: *const Self, max_latency: f64) ?*const Point {
            var i = self.points.len;
            while (i > 0) {
                i -= 1;
                if (self.points[i].latency <= max_latency) return &self.points[i];
            }
            return null;
        }

        /// Verifies strict Pareto non-dominance: `latency` strictly ascending & `peak_bytes` strictly descending.
        pub fn verifyNonDominated(self: *const Self) bool {
            if (self.points.len <= 1) return true;
            for (0..self.points.len - 1) |i| {
                if (!(self.points[i].latency < self.points[i + 1].latency)) return false;
                if (!(self.points[i].peak_bytes > self.points[i + 1].peak_bytes)) return false;
            }
            return true;
        }
    };
}

/// Computes the exact non-dominated `(latency, peak_live_bytes)` Pareto frontier over `graph`
/// for `roots` using discrete epsilon-constraint tightening (`budget = peak_bytes - 1`) over
/// `PeakMemoryDagExtractor`.
///
/// Unlike weighted-sum scalarization, discrete epsilon-constraint guarantees finding ALL
/// non-convex interior Pareto points as well as extreme points.
pub fn extractParetoFrontier(
    comptime Language: type,
    comptime Analysis: type,
    comptime CF: type,
    allocator: Allocator,
    graph: *const eg_mod.EGraph(Language, Analysis),
    cost_fn: *const CF,
    roots: []const Id,
    config: ParetoConfig,
) opt_mod.PeakExtractError!ParetoFrontier(Language) {
    const Frontier = ParetoFrontier(Language);
    const Point = Frontier.Point;

    var points: std.ArrayList(Point) = .empty;
    errdefer {
        for (points.items) |*pt| pt.deinit(allocator);
        points.deinit(allocator);
    }

    var cur_budget: u64 = config.max_memory_budget;
    var solves: usize = 0;
    var total_states: usize = 0;
    var treewidth: usize = 0;
    var is_complete = true;

    while (cur_budget >= config.min_memory_budget) {
        const step_cfg = opt_mod.PeakMemoryConfig{
            .memory_budget = cur_budget,
            .max_states = config.max_states_per_solve,
            .max_choice_branches = config.max_choice_branches_per_solve,
            .max_vertices = config.max_vertices,
            .allow_in_place = config.allow_in_place,
        };
        solves += 1;
        const res = opt_mod.extractPeakMemoryOptimal(
            Language,
            Analysis,
            CF,
            allocator,
            graph,
            cost_fn,
            roots,
            step_cfg,
        ) catch |err| switch (err) {
            error.InfeasibleBudget => {
                if (points.items.len == 0) return error.InfeasibleBudget;
                break;
            },
            error.SearchLimitExceeded => {
                if (points.items.len == 0) return error.SearchLimitExceeded;
                is_complete = false;
                break;
            },
            else => return err,
        };

        total_states += res.search_states;
        if (res.treewidth > treewidth) treewidth = res.treewidth;
        if (!res.is_exact) is_complete = false;

        var pt = Point{
            .dag = res.dag,
            .schedule = res.schedule,
            .alias_inputs = res.alias_inputs,
            .latency = res.cost,
            .peak_bytes = res.peak_bytes,
            .search_states = res.search_states,
            .is_exact = res.is_exact,
        };
        // Ownership transferred to `pt`; guard with errdefer until stored in `points`.
        var pt_owned = true;
        errdefer if (pt_owned) pt.deinit(allocator);

        const next_peak = pt.peak_bytes;

        if (points.items.len > 0) {
            const last = &points.items[points.items.len - 1];
            if (pt.latency <= last.latency + config.cost_epsilon) {
                // Weakly dominated equal-latency point (same latency, strictly smaller peak memory!):
                // replace `last` with the tighter point without consuming an extra frontier slot.
                last.deinit(allocator);
                last.* = pt;
                pt_owned = false;
            } else {
                // Check `max_points` cap before appending a genuinely distinct Pareto point.
                if (config.max_points > 0 and points.items.len >= config.max_points) {
                    is_complete = false;
                    pt.deinit(allocator);
                    pt_owned = false;
                    break;
                }
                try points.append(allocator, pt);
                pt_owned = false;
            }
        } else {
            try points.append(allocator, pt);
            pt_owned = false;
        }

        if (next_peak <= config.min_memory_budget or next_peak == 0) break;
        const next_budget = next_peak - 1;
        if (next_budget >= cur_budget) break;
        cur_budget = next_budget;
    }

    const owned_points = try points.toOwnedSlice(allocator);
    return .{
        .points = owned_points,
        .solves = solves,
        .total_search_states = total_states,
        .treewidth = treewidth,
        .is_complete = is_complete,
    };
}

pub fn ResourceParetoFrontier(comptime Language: type) type {
    return struct {
        const Self = @This();

        pub const Point = struct {
            dag: lang.DagExpr(Language),
            latency: f64,
            resource: f64,
            search_states: usize,
            is_exact: bool,

            pub fn deinit(self: *Point, allocator: Allocator) void {
                self.dag.deinit(allocator);
                self.* = undefined;
            }
        };

        points: []Point,
        solves: usize,
        total_search_states: usize,
        is_complete: bool,

        pub fn deinit(self: *Self, allocator: Allocator) void {
            for (self.points) |*pt| pt.deinit(allocator);
            allocator.free(self.points);
            self.* = undefined;
        }

        pub fn verifyNonDominated(self: *const Self) bool {
            if (self.points.len <= 1) return true;
            for (0..self.points.len - 1) |i| {
                if (!(self.points[i].latency < self.points[i + 1].latency)) return false;
                if (!(self.points[i].resource > self.points[i + 1].resource)) return false;
            }
            return true;
        }
    };
}

/// Computes the exact non-dominated `(latency, cumulative_resource)` Pareto frontier
/// (e.g., `(latency, register_pressure)` or `(latency, total_flops)`) via exact
/// epsilon-constraint Branch-and-Bound over `extractConstrainedOptimal`.
pub fn extractResourceParetoFrontier(
    comptime Language: type,
    comptime Analysis: type,
    comptime CF: type,
    allocator: Allocator,
    graph: *const eg_mod.EGraph(Language, Analysis),
    cost_fn: *const CF,
    roots: []const Id,
    config: ResourceParetoConfig,
) extract_mod.ConstrainedExtractError!ResourceParetoFrontier(Language) {
    const Frontier = ResourceParetoFrontier(Language);
    const Point = Frontier.Point;
    const step = if (config.resource_step > 0.0) config.resource_step else 1e-6;

    var points: std.ArrayList(Point) = .empty;
    errdefer {
        for (points.items) |*pt| pt.deinit(allocator);
        points.deinit(allocator);
    }

    var cur_budget = config.max_resource_budget;
    var solves: usize = 0;
    var total_states: usize = 0;
    var is_complete = true;

    while (cur_budget >= 0.0) {
        solves += 1;
        const res = extract_mod.extractConstrainedOptimal(
            Language,
            Analysis,
            CF,
            allocator,
            graph,
            cost_fn,
            roots,
            .{
                .max_total = cur_budget,
                .state_budget = config.max_states_per_solve,
            },
        ) catch |err| switch (err) {
            error.InfeasibleBudget => {
                if (points.items.len == 0) return error.InfeasibleBudget;
                break;
            },
            else => return err,
        };

        total_states += res.states_explored;
        if (!res.is_exact) is_complete = false;

        var pt = Point{
            .dag = res.dag,
            .latency = res.cost,
            .resource = res.resource_used,
            .search_states = res.states_explored,
            .is_exact = res.is_exact,
        };
        var pt_owned = true;
        errdefer if (pt_owned) pt.deinit(allocator);

        const next_res = pt.resource;
        if (points.items.len > 0) {
            const last = &points.items[points.items.len - 1];
            if (pt.latency <= last.latency + config.cost_epsilon) {
                last.deinit(allocator);
                last.* = pt;
                pt_owned = false;
            } else {
                if (config.max_points > 0 and points.items.len >= config.max_points) {
                    is_complete = false;
                    pt.deinit(allocator);
                    pt_owned = false;
                    break;
                }
                try points.append(allocator, pt);
                pt_owned = false;
            }
        } else {
            try points.append(allocator, pt);
            pt_owned = false;
        }

        if (next_res < step) break;
        const next_budget = next_res - step;
        if (!(next_budget < cur_budget)) break;
        cur_budget = next_budget;
    }

    const owned_points = try points.toOwnedSlice(allocator);
    return .{
        .points = owned_points,
        .solves = solves,
        .total_search_states = total_states,
        .is_complete = is_complete,
    };
}
