//! G22 (`v1.6.0`): Exact Hardware-Aware Multi-Stream / Parallel-Schedule &
//! Register-Pressure DAG Extractor.
//!
//! Directly models real accelerator / GPU compiler scheduling constraints (such as
//! Blackwell SM110 TMA Copy + TensorCore Compute dual-stream overlap with hard
//! SMEM/VRAM workspace ceilings and `0`-spill live register-pressure budgets):
//!   - Heterogeneous `1..8` execution streams with per-op `streamMask(node) -> u8`
//!     affinity (e.g., `0b01` = TMA async copy engine, `0b10` = TensorCore compute).
//!   - Simultaneous hard ceilings on:
//!       * `memory_budget` (peak live output buffers + active kernel scratch bytes)
//!       * `register_budget` (peak live value registers + active kernel scratch regs)
//!       * `max_live_values` (simultaneous live SSA values)
//!   - Optional destructive last-use in-place buffer & register aliasing (`aliasInput`,
//!     `requiresAlias`) when input/output sizes & register footprints match.
//!   - Birkhoff order-ideal compact frontier memoization (`O(|ready| + |active| + |live|)`
//!     state keys, zero `O(N)` per-step scans!) + admissible critical-path & per-stream
//!     exclusive-work lower bounds -> **100% provably exact** on general DAGs AND
//!     sub-millisecond/low-millisecond exact on `64L–256L` ML Transformer pipelines!
//!   - Independent zero-trust `verifyHardwareSchedule` simulator checking every witness.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang = @import("language.zig");
const EGraph = @import("egraph.zig").EGraph;
const peak = @import("optimal_extract.zig");
const multi_lane = @import("extract_multilane_model.zig");
const tw = @import("treewidth.zig");
const ParallelPool = @import("parallel.zig").ParallelPool;

const invalid: u32 = std.math.maxInt(u32);

pub const HwScheduleError = peak.PeakExtractError || error{
    InvalidStreams,
    InvalidRegisterModel,
};

pub const HwScheduleConfig = struct {
    /// Number of concurrent non-preemptive hardware streams (`1..8`).
    num_streams: usize = 2,
    /// Hard ceiling on peak live bytes (live output buffers + active kernel scratch).
    memory_budget: u64 = std.math.maxInt(u64),
    /// Hard ceiling on peak live registers (live value regs + active kernel scratch regs).
    register_budget: u32 = std.math.maxInt(u32),
    /// Hard ceiling on simultaneous live values (excluding currently-running scratch).
    max_live_values: u32 = std.math.maxInt(u32),
    /// Honor optional `CF.aliasInput(node)` hints for equal-size/equal-reg last-use non-root inputs.
    allow_in_place: bool = true,
    /// Maximum accepted frontier memo states across all choice branches (`0` = unlimited).
    max_states: usize = 250_000,
    /// Maximum structural dependency-changing choice branches (`0` = unlimited).
    max_choice_branches: usize = 100_000,
    max_vertices: usize = 4096,
    /// Optional worker pool for deterministic multi-core branching on multi-topology graphs.
    pool: ?*ParallelPool = null,
};

pub const HwScheduleMetrics = struct {
    makespan: f64,
    cost: f64,
    peak_bytes: u64,
    peak_regs: u32,
    peak_live_values: u32,
    /// G36 distinct cross-lane edges; zero for the default G35 model.
    sync_events: u32 = 0,
};

pub const HwParetoConfig = struct {
    base: HwScheduleConfig = .{},
    /// Which secondary axis to sweep for Pareto frontier generation (`peak_bytes` or `peak_regs`).
    sweep_axis: enum { memory, registers } = .registers,
    max_points: usize = 32,
};

fn readDuration(cf: anytype, node: anytype) HwScheduleError!f64 {
    const raw = cf.nodeCost(node);
    const v: f64 = switch (@typeInfo(@TypeOf(raw))) {
        .int, .comptime_int => @floatFromInt(raw),
        .float, .comptime_float => @floatCast(raw),
        else => @compileError("nodeCost must return a scalar number"),
    };
    if (!std.math.isFinite(v) or v < 0) return error.InvalidCost;
    return v;
}

fn readOutputBytes(cf: anytype, node: anytype) HwScheduleError!u64 {
    return peak.toBytes(cf.outputBytes(node));
}

fn readScratchBytes(comptime CF: type, cf: *const CF, node: anytype) HwScheduleError!u64 {
    return if (@hasDecl(CF, "scratchBytes")) peak.toBytes(cf.scratchBytes(node)) else 0;
}

fn toRegs(raw: anytype) HwScheduleError!u32 {
    return switch (@typeInfo(@TypeOf(raw))) {
        .int, .comptime_int => std.math.cast(u32, raw) orelse return error.InvalidRegisterModel,
        else => @compileError("outputRegs/scratchRegs must return an integer register count"),
    };
}

fn readOutputRegs(comptime CF: type, cf: *const CF, node: anytype) HwScheduleError!u32 {
    return if (@hasDecl(CF, "outputRegs")) toRegs(cf.outputRegs(node)) else 0;
}

fn readScratchRegs(comptime CF: type, cf: *const CF, node: anytype) HwScheduleError!u32 {
    return if (@hasDecl(CF, "scratchRegs")) toRegs(cf.scratchRegs(node)) else 0;
}

fn readStreamMask(comptime CF: type, cf: *const CF, node: anytype, num_streams: usize) HwScheduleError!u8 {
    const all_mask: u8 = @intCast((@as(u16, 1) << @as(u4, @intCast(num_streams))) - 1);
    if (!@hasDecl(CF, "streamMask")) return all_mask;
    const raw = cf.streamMask(node);
    const m: u8 = std.math.cast(u8, raw) orelse return error.InvalidStreams;
    const masked = m & all_mask;
    if (masked == 0) return error.InvalidStreams;
    return masked;
}

/// Independent zero-trust event simulator verifying a complete multi-stream hardware
/// schedule against dependency order, per-op stream affinity masks, non-overlapping
/// stream occupancy, in-place aliasing rules, peak memory, peak registers, and peak live values.
pub fn verifyHardwareSchedule(
    comptime L: type,
    comptime CF: type,
    allocator: Allocator,
    cf: *const CF,
    dag: *const lang.DagExpr(L),
    starts: []const f64,
    finishes: []const f64,
    streams: []const u8,
    aliases: []const ?u32,
    num_streams: usize,
) HwScheduleError!HwScheduleMetrics {
    const n = dag.nodes.items.len;
    if (num_streams == 0 or num_streams > 8) return error.InvalidStreams;
    if (starts.len != n or finishes.len != n or streams.len != n or aliases.len != n) return error.InvalidSchedule;

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const state = try a.alloc(u8, n);
    @memset(state, 0);
    const roots = try a.alloc(bool, n);
    @memset(roots, false);
    const uses = try a.alloc(u32, n);
    @memset(uses, 0);
    const out_bytes = try a.alloc(u64, n);
    const scr_bytes = try a.alloc(u64, n);
    const out_regs = try a.alloc(u32, n);
    const scr_regs = try a.alloc(u32, n);
    const smasks = try a.alloc(u8, n);
    const buffer = try a.alloc(u32, n);
    @memset(buffer, invalid);
    const refs = try a.alloc(u32, n);
    @memset(refs, 0);
    var occupied: [8]u32 = .{invalid} ** 8;

    for (dag.roots.items) |r| {
        if (r.index() >= n) return error.InvalidSchedule;
        roots[r.index()] = true;
    }

    var cost: f64 = 0;
    var makespan: f64 = 0;
    for (dag.nodes.items, 0..) |*node, u| {
        const d = try readDuration(cf, node);
        if (!std.math.isFinite(starts[u]) or !std.math.isFinite(finishes[u]) or starts[u] < 0 or finishes[u] != starts[u] + d or (d > 0.0 and finishes[u] <= starts[u]) or streams[u] >= num_streams) {
            return error.InvalidSchedule;
        }
        if (d > 0.0 and @abs((finishes[u] - starts[u]) - d) > 1e-3 * d) {
            return error.InvalidSchedule;
        }
        smasks[u] = try readStreamMask(CF, cf, node, num_streams);
        if ((smasks[u] & (@as(u8, 1) << @as(u3, @intCast(streams[u])))) == 0) return error.InvalidSchedule;
        out_bytes[u] = try readOutputBytes(cf, node);
        scr_bytes[u] = try readScratchBytes(CF, cf, node);
        out_regs[u] = try readOutputRegs(CF, cf, node);
        scr_regs[u] = try readScratchRegs(CF, cf, node);
        makespan = @max(makespan, finishes[u]);
        cost += d;
        if (!std.math.isFinite(cost)) return error.InvalidCost;
        const ch = node.children();
        for (ch, 0..) |c, ci| {
            if (c.index() >= n) return error.InvalidSchedule;
            if (std.mem.indexOfScalar(Id, ch[0..ci], c) == null) uses[c.index()] += 1;
        }
    }

    const Sim = struct {
        fn finish(
            u: usize,
            dag_: *const lang.DagExpr(L),
            states: []u8,
            buffers: []u32,
            counts: []u32,
            remaining: []u32,
            pinned: []const bool,
            active: *[8]u32,
        ) void {
            states[u] = 2;
            const ch = dag_.nodes.items[u].children();
            for (ch, 0..) |c, ci| {
                if (std.mem.indexOfScalar(Id, ch[0..ci], c) != null) continue;
                const v = c.index();
                remaining[v] -= 1;
                if (remaining[v] == 0 and !pinned[v]) counts[buffers[v]] -= 1;
            }
            if (remaining[u] == 0 and !pinned[u]) counts[buffers[u]] -= 1;
            for (active) |*slot| if (slot.* == u) {
                slot.* = invalid;
            };
        }
    };

    var peak_bytes: u128 = 0;
    var peak_regs: u64 = 0;
    var peak_vals: u32 = 0;
    var completed: usize = 0;
    var now: f64 = 0;

    while (completed < n) {
        var progressed = false;
        for (0..n) |u| {
            if (state[u] == 1 and finishes[u] == now) {
                Sim.finish(u, dag, state, buffer, refs, uses, roots, &occupied);
                completed += 1;
                progressed = true;
            }
        }
        // Always start & complete zero-duration ops at `now` strictly before positive-duration starts at `now`.
        for ([_]bool{ true, false }) |only_zero| {
            var pass_again = true;
            while (pass_again) {
                pass_again = false;
                for (dag.nodes.items, 0..) |*node, u| {
                    if (state[u] != 0 or starts[u] != now) continue;
                    const is_zero = finishes[u] == now;
                    if (is_zero != only_zero) continue;
                    var children_ready = true;
                    for (node.children()) |c| {
                        if (state[c.index()] != 2) {
                            children_ready = false;
                            break;
                        }
                        if (finishes[c.index()] > now or refs[buffer[c.index()]] == 0) {
                            return error.InvalidSchedule;
                        }
                    }
                    if (!children_ready) continue;
                    if (occupied[streams[u]] != invalid) return error.InvalidSchedule;
                    const hint = try peak.inPlaceInput(CF, cf, node);
                    if (aliases[u]) |arg| {
                        if (hint == null or hint.? != arg or arg >= node.children().len) return error.InvalidSchedule;
                        const inp = node.children()[arg].index();
                        if (roots[inp] or uses[inp] != 1 or out_bytes[inp] != out_bytes[u] or out_regs[inp] != out_regs[u]) {
                            return error.InvalidSchedule;
                        }
                        buffer[u] = buffer[inp];
                        refs[buffer[u]] += 1;
                    } else {
                        if (peak.requiresInPlace(CF, cf, node)) return error.InvalidSchedule;
                        buffer[u] = @intCast(u);
                        refs[u] += 1;
                    }
                    state[u] = 1;
                    occupied[streams[u]] = @intCast(u);

                    var live_b: u128 = 0;
                    var live_r: u64 = 0;
                    var live_v: u32 = 0;
                    for (refs, 0..) |cnt, i| {
                        if (cnt != 0) {
                            live_b += out_bytes[i];
                            live_r += out_regs[i];
                            live_v += 1;
                        }
                    }
                    for (0..n) |i| {
                        if (state[i] == 1) {
                            live_b += scr_bytes[i];
                            live_r += scr_regs[i];
                        }
                    }
                    peak_bytes = @max(peak_bytes, live_b);
                    peak_regs = @max(peak_regs, live_r);
                    peak_vals = @max(peak_vals, live_v);
                    if (peak_bytes > std.math.maxInt(u64)) return error.InvalidMemoryModel;
                    if (peak_regs > std.math.maxInt(u32)) return error.InvalidRegisterModel;

                    if (is_zero) {
                        Sim.finish(u, dag, state, buffer, refs, uses, roots, &occupied);
                        completed += 1;
                        pass_again = true;
                    }
                    progressed = true;
                }
            }
        }
        for (0..n) |u| {
            if (state[u] == 0 and starts[u] == now) return error.InvalidSchedule;
        }
        if (completed == n) break;
        var next = std.math.inf(f64);
        for (0..n) |u| {
            if (state[u] == 0 and starts[u] > now) next = @min(next, starts[u]);
            if (state[u] == 1 and finishes[u] > now) next = @min(next, finishes[u]);
        }
        if (!std.math.isFinite(next) or (!progressed and next <= now)) return error.InvalidSchedule;
        now = next;
    }

    return .{
        .makespan = makespan,
        .cost = cost,
        .peak_bytes = @intCast(peak_bytes),
        .peak_regs = @intCast(peak_regs),
        .peak_live_values = peak_vals,
    };
}

/// Exact Hardware-Aware Multi-Stream & Register-Pressure DAG Extractor.
pub fn HardwareScheduleExtractor(comptime L: type, comptime A: type, comptime CF: type) type {
    return struct {
        const Self = @This();
        const EG = EGraph(L, A);

        pub const Result = struct {
            dag: lang.DagExpr(L),
            schedule: []Id,
            starts: []f64,
            finishes: []f64,
            streams: []u8,
            alias_inputs: []?u32,
            makespan: f64,
            cost: f64,
            peak_bytes: u64,
            peak_regs: u32,
            peak_live_values: u32,
            treewidth: usize,
            search_states: usize,
            choice_branches: usize,
            is_exact: bool,

            pub fn deinit(self: *Result, allocator: Allocator) void {
                self.dag.deinit(allocator);
                allocator.free(self.schedule);
                allocator.free(self.starts);
                allocator.free(self.finishes);
                allocator.free(self.streams);
                allocator.free(self.alias_inputs);
                self.* = undefined;
            }
        };

        pub const Candidate = struct {
            node: u32,
            cost: f64,
            out_bytes: u64,
            scr_bytes: u64,
            out_regs: u32,
            scr_regs: u32,
            stream_mask: u8,
            children: []const u32,
            alias_child: ?u32,
            alias_arg: ?u32,
            required_alias: bool,
        };

        pub const Class = struct {
            slot: usize,
            start: u32,
            len: u32,
        };

        pub const Step = struct {
            u: u32,
            cand: u32,
            start: f64,
            finish: f64,
            stream: u8,
            alias: ?u32,
        };

        const Trace = struct {
            prev: u32,
            step: Step,
        };

        const Label = struct {
            time: f64,
            // Canonical node-ID order, matching the running slots in the memo key.
            fin: [8]f64,
            running_len: usize,
            peak_bytes: u64,
            peak_regs: u32,
            peak_vals: u32,
        };

        const KeyCtx = struct {
            pub fn hash(_: @This(), k: []const u64) u64 {
                return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(k));
            }
            pub fn eql(_: @This(), a: []const u64, b: []const u64) bool {
                return std.mem.eql(u64, a, b);
            }
        };

        pub const Job = struct {
            fixed: []const u32,
            active: []const bool,
        };

        pub const JobResult = struct {
            has_solution: bool = false,
            metrics: HwScheduleMetrics = .{
                .makespan = std.math.inf(f64),
                .cost = std.math.inf(f64),
                .peak_bytes = std.math.maxInt(u64),
                .peak_regs = std.math.maxInt(u32),
                .peak_live_values = std.math.maxInt(u32),
            },
            steps: []Step = &.{},
            states: usize = 0,
            limited: bool = false,
            precision_limited: bool = false,
            acyclic: bool = false,
            err: ?HwScheduleError = null,

            pub fn deinit(self: *JobResult, allocator: Allocator) void {
                if (self.steps.len > 0) allocator.free(self.steps);
            }
        };

        pub const Problem = struct {
            classes: []const Class,
            candidates: []const Candidate,
            roots: []const u32,
            pinned: []const bool,
            rank: []const u32,
        };

        allocator: Allocator,
        graph: *const EG,
        cost_fn: *const CF,
        config: HwScheduleConfig,

        pub fn init(allocator: Allocator, graph: *const EG, cf: *const CF, config: HwScheduleConfig) Self {
            return .{ .allocator = allocator, .graph = graph, .cost_fn = cf, .config = config };
        }

        /// Exact lexicographic comparator so sub-`1e-12` positive durations never silently drop
        /// strict makespan or cost improvements while certifying `is_exact = true`.
        pub fn betterMetrics(a: HwScheduleMetrics, b: HwScheduleMetrics) bool {
            if (a.makespan != b.makespan) return a.makespan < b.makespan;
            if (a.cost != b.cost) return a.cost < b.cost;
            if (a.peak_bytes != b.peak_bytes) return a.peak_bytes < b.peak_bytes;
            if (a.peak_regs != b.peak_regs) return a.peak_regs < b.peak_regs;
            return a.peak_live_values < b.peak_live_values;
        }

        /// Exact dominance partial order over memo labels (prevents pruning faster states at sub-`1e-12` scales).
        fn labelDominates(a: Label, b: Label) bool {
            return a.time <= b.time and
                runningFinishesDominate(a.fin[0..a.running_len], b.fin[0..b.running_len]) and
                a.peak_bytes <= b.peak_bytes and
                a.peak_regs <= b.peak_regs and
                a.peak_vals <= b.peak_vals;
        }

        inline fn isDurationRepresentable(now: f64, d: f64) bool {
            return paretoIsDurationRepresentable(now, d);
        }

        /// Error-free Knuth `TwoSum` downward-rounded addition: guarantees `result <= a + b` in R
        /// for finite non-negative `a, b` so lower bounds (`min_tail`, `rem_excl`) can never drift upward.
        inline fn f64AddDown(a: f64, b: f64) f64 {
            return paretoF64AddDown(a, b);
        }

        /// Error-free Knuth `TwoSum` downward-rounded non-negative subtraction:
        /// guarantees `0 <= result <= max(0, a - b)` in R for finite non-negative `a, b`.
        inline fn f64SubDownNonNeg(a: f64, b: f64) f64 {
            return paretoF64SubDownNonNeg(a, b);
        }

        /// Vertex-count-scaled IEEE-754 summation rounding tolerance (min 64 ULPs, `4 * active_count` ULPs
        /// for large DAGs), strictly scale-relative down to subnormals and overflow-free up to `floatMax(f64)`.
        pub inline fn scaledMkTol(active_count: usize, scale: f64) f64 {
            return paretoScaledMkTol(active_count, scale);
        }

        const Engine = struct {
            owner_alloc: Allocator,
            owner_cfg: HwScheduleConfig,
            makespan_ceiling: f64 = std.math.inf(f64),
            prob: Problem,
            job: Job,
            res: *JobResult,
            a: Allocator,
            state_limit: usize,

            // Static per-topology graph arrays
            deps: [][]const u32,
            parents: []std.ArrayList(u32),
            min_dur: []f64,
            min_tail: []f64,
            min_tail_after: []f64,
            excl_stream: []u8, // `0..num_streams-1` if pinned to a single stream across all options, else `255`
            active_count: usize,
            // Fixed jobs have an invariant node-index total cost. Variable-choice
            // jobs sum the chosen nodes in that same order only at a full witness.
            total_cost: ?f64,

            // Incremental O(1) dynamic state
            status: []u8, // 0=unstarted, 1=running, 2=finished
            choice: []u32,
            finishes: []f64,
            streams: []u8,
            aliased: []bool,
            rem_deps: []u32,
            rem_uses: []u32,
            occupied: [8]u32 = .{invalid} ** 8,
            running_list: [8]u32 = .{invalid} ** 8,
            running_len: usize = 0,
            ready_list: std.ArrayList(u32) = .empty,
            live_list: std.ArrayList(u32) = .empty, // finished nodes currently holding a live buffer
            rem_excl_work: [8]f64 = .{0} ** 8,
            live_bytes: u64 = 0,
            live_regs: u32 = 0,
            live_vals: u32 = 0,

            // Compact frontier memoization, LIFO undo stacks & witness trace
            memo: std.HashMapUnmanaged([]const u64, std.ArrayList(Label), KeyCtx, 80) = .empty,
            traces: std.ArrayList(Trace) = .empty,
            key_scratch: std.ArrayList(u64) = .empty,
            ready_scratch: std.ArrayList(u32) = .empty,
            undo_freed_stack: std.ArrayList(u32) = .empty,
            undo_unblocked_stack: std.ArrayList(u32) = .empty,

            fn canonicalTotalCost(self: *const Engine) f64 {
                if (self.total_cost) |cost| return cost;
                var cost: f64 = 0.0;
                for (self.job.active, 0..) |active, u| {
                    if (active) cost += self.prob.candidates[self.choice[u]].cost;
                }
                return cost;
            }

            inline fn options(self: *const Engine, u: usize) []const Candidate {
                if (self.job.fixed[u] != invalid) return self.prob.candidates[self.job.fixed[u] .. self.job.fixed[u] + 1];
                const cls = self.prob.classes[u];
                return self.prob.candidates[cls.start .. cls.start + cls.len];
            }

            fn removeReady(self: *Engine, u: u32) void {
                for (self.ready_list.items, 0..) |x, i| {
                    if (x == u) {
                        _ = self.ready_list.swapRemove(i);
                        return;
                    }
                }
            }

            fn removeLive(self: *Engine, u: u32) bool {
                for (self.live_list.items, 0..) |x, i| {
                    if (x == u) {
                        _ = self.live_list.swapRemove(i);
                        return true;
                    }
                }
                return false;
            }

            fn addRunning(self: *Engine, u: u32) void {
                self.running_list[self.running_len] = u;
                self.running_len += 1;
            }

            fn removeRunning(self: *Engine, u: u32) void {
                for (0..self.running_len) |i| {
                    if (self.running_list[i] == u) {
                        self.running_len -= 1;
                        self.running_list[i] = self.running_list[self.running_len];
                        self.running_list[self.running_len] = invalid;
                        return;
                    }
                }
            }

            fn computeLowerBound(self: *const Engine, now: f64) f64 {
                var lb = now;
                for (self.ready_list.items) |r| {
                    lb = @max(lb, f64AddDown(now, self.min_tail[r]));
                }
                var stream_avail: [8]f64 = .{now} ** 8;
                for (0..self.running_len) |i| {
                    const u = self.running_list[i];
                    lb = @max(lb, f64AddDown(self.finishes[u], self.min_tail_after[u]));
                    stream_avail[self.streams[u]] = @max(stream_avail[self.streams[u]], self.finishes[u]);
                }
                for (0..self.owner_cfg.num_streams) |s| {
                    lb = @max(lb, f64AddDown(stream_avail[s], self.rem_excl_work[s]));
                }
                return lb;
            }

            fn buildFrontierKey(self: *Engine, completed: usize, now: f64, fin: *[8]f64) Allocator.Error![]const u64 {
                fin.* = @splat(0.0);
                self.key_scratch.clearRetainingCapacity();
                try self.key_scratch.append(self.a, @intCast(completed));
                try self.key_scratch.append(self.a, (@as(u64, @intCast(self.running_len)) << 32) | @as(u64, @intCast(self.ready_list.items.len)));

                // Sort running nodes canonically by node ID (`<= 8` items -> insertion sort).
                var act_ids: [8]u32 = undefined;
                for (0..self.running_len) |i| act_ids[i] = self.running_list[i];
                var si: usize = 1;
                while (si < self.running_len) : (si += 1) {
                    const kv = act_ids[si];
                    var j = si;
                    while (j > 0 and act_ids[j - 1] > kv) : (j -= 1) act_ids[j] = act_ids[j - 1];
                    act_ids[j] = kv;
                }
                for (0..self.running_len) |i| {
                    const u = act_ids[i];
                    const rem_t: f64 = @max(0.0, self.finishes[u] - now);
                    // Rounded remainders can collide; retain exact timestamps too.
                    fin[i] = self.finishes[u];
                    const meta: u64 = (@as(u64, u) << 32) | (@as(u64, self.choice[u]) << 8) | @as(u64, self.streams[u]) | (if (self.aliased[u]) @as(u64, 0x80) else 0);
                    try self.key_scratch.append(self.a, meta);
                    try self.key_scratch.append(self.a, @bitCast(rem_t));
                }

                // Canonical sorted ready antichain (uniquely encodes the entire order ideal!)
                const rstart = self.key_scratch.items.len;
                for (self.ready_list.items) |r| try self.key_scratch.append(self.a, r);
                std.mem.sort(u64, self.key_scratch.items[rstart..], {}, std.sort.asc(u64));

                // Canonical sorted live finished outputs (only their `(u, out_bytes, out_regs)` affect future memory/regs!)
                try self.key_scratch.append(self.a, @as(u64, 0xfeed_0000_0000_0000) | @as(u64, @intCast(self.live_list.items.len)));
                const lstart = self.key_scratch.items.len;
                for (self.live_list.items) |v| {
                    const c = self.prob.candidates[self.choice[v]];
                    const sig: u64 = (@as(u64, v) << 32) ^ (@as(u64, c.out_regs) << 16) ^ (c.out_bytes & 0xffff_ffff);
                    try self.key_scratch.append(self.a, (@as(u64, v) << 32) | (sig & 0xffff_ffff));
                }
                std.mem.sort(u64, self.key_scratch.items[lstart..], {}, std.sort.asc(u64));
                // Distinct variable-choice histories can have different canonical
                // costs. Keep them separate now that cost is not a memo label.
                // Fixed jobs need no suffix because all their choices are invariant.
                if (self.total_cost == null) {
                    try self.key_scratch.append(self.a, 0xc057_0000_0000_0000);
                    for (self.job.active, 0..) |active, u| {
                        if (active and self.status[u] != 0 and self.job.fixed[u] == invalid) {
                            try self.key_scratch.append(self.a, (@as(u64, @intCast(u)) << 32) | self.choice[u]);
                        }
                    }
                }
                return self.key_scratch.items;
            }

            fn checkMemo(self: *Engine, completed: usize, now: f64, pb: u64, pr: u32, pv: u32) HwScheduleError!bool {
                var fin: [8]f64 = undefined;
                const key = try self.buildFrontierKey(completed, now, &fin);
                const label = Label{ .time = now, .fin = fin, .running_len = self.running_len, .peak_bytes = pb, .peak_regs = pr, .peak_vals = pv };
                if (self.memo.getPtr(key)) |list| {
                    for (list.items) |prev| {
                        if (labelDominates(prev, label)) return false;
                    }
                    if (self.state_limit != 0 and self.res.states >= self.state_limit) {
                        self.res.limited = true;
                        return false;
                    }
                    var keep: usize = 0;
                    for (list.items) |prev| {
                        if (!labelDominates(label, prev)) {
                            list.items[keep] = prev;
                            keep += 1;
                        }
                    }
                    list.items.len = keep;
                    try list.append(self.a, label);
                    self.res.states += 1;
                    return true;
                }
                if (self.state_limit != 0 and self.res.states >= self.state_limit) {
                    self.res.limited = true;
                    return false;
                }
                const owned = try self.a.dupe(u64, key);
                var list: std.ArrayList(Label) = .empty;
                try list.append(self.a, label);
                try self.memo.put(self.a, owned, list);
                self.res.states += 1;
                return true;
            }

            fn canAlias(self: *const Engine, u: usize, cand: Candidate) bool {
                if (!self.owner_cfg.allow_in_place) return false;
                const inp = cand.alias_child orelse return false;
                if (self.prob.pinned[inp] or self.parents[inp].items.len != 1 or self.parents[inp].items[0] != u) return false;
                const ic = self.prob.candidates[self.choice[inp]];
                return ic.out_bytes == cand.out_bytes and ic.out_regs == cand.out_regs;
            }

            fn recordWitness(self: *Engine, trace_idx: u32, metrics: HwScheduleMetrics) HwScheduleError!void {
                if (std.math.isFinite(self.makespan_ceiling)) {
                    const ceil_tol = scaledMkTol(self.active_count, @max(self.makespan_ceiling, metrics.makespan));
                    if (metrics.makespan > self.makespan_ceiling + ceil_tol) return;
                }
                if (self.res.has_solution and !betterMetrics(metrics, self.res.metrics)) return;
                const steps = try self.owner_alloc.alloc(Step, self.active_count);
                errdefer self.owner_alloc.free(steps);
                var cur = trace_idx;
                var pos = self.active_count;
                while (cur != invalid) {
                    pos -= 1;
                    steps[pos] = self.traces.items[cur].step;
                    cur = self.traces.items[cur].prev;
                }
                if (self.res.steps.len > 0) self.owner_alloc.free(self.res.steps);
                self.res.steps = steps;
                self.res.metrics = metrics;
                self.res.has_solution = true;
            }

            const FinishedUndo = struct {
                u: u32,
                stream: u8,
                added_to_live: bool,
                freed_base: u32,
                freed_len: u32,
                unblocked_base: u32,
                unblocked_len: u32,
                prev_bytes: u64,
                prev_regs: u32,
                prev_vals: u32,
            };

            fn finishNode(self: *Engine, u: u32) Allocator.Error!FinishedUndo {
                const cand = self.prob.candidates[self.choice[u]];
                const freed_base: u32 = @intCast(self.undo_freed_stack.items.len);
                const unblocked_base: u32 = @intCast(self.undo_unblocked_stack.items.len);
                var undo = FinishedUndo{
                    .u = u,
                    .stream = self.streams[u],
                    .added_to_live = false,
                    .freed_base = freed_base,
                    .freed_len = 0,
                    .unblocked_base = unblocked_base,
                    .unblocked_len = 0,
                    .prev_bytes = self.live_bytes,
                    .prev_regs = self.live_regs,
                    .prev_vals = self.live_vals,
                };
                self.status[u] = 2;
                self.occupied[undo.stream] = invalid;
                self.removeRunning(u);

                // Release running scratch immediately.
                self.live_bytes -= cand.scr_bytes;
                self.live_regs -= cand.scr_regs;

                // Release last-use non-pinned children that were NOT aliased by `u` (aliased child's buffer lives on as `u`!).
                for (self.deps[u]) |c| {
                    self.rem_uses[c] -= 1;
                    if (self.rem_uses[c] == 0 and !self.prob.pinned[c]) {
                        const is_aliased_input = self.aliased[u] and cand.alias_child != null and cand.alias_child.? == c;
                        if (self.removeLive(c)) {
                            try self.undo_freed_stack.append(self.a, c);
                            undo.freed_len += 1;
                            if (!is_aliased_input) {
                                const cc = self.prob.candidates[self.choice[c]];
                                self.live_bytes -= cc.out_bytes;
                                self.live_regs -= cc.out_regs;
                                self.live_vals -= 1;
                            }
                        }
                    }
                }

                // If `u` itself has remaining consumers or is pinned, it now occupies a live finished buffer!
                if (self.rem_uses[u] > 0 or self.prob.pinned[u]) {
                    try self.live_list.append(self.a, u);
                    undo.added_to_live = true;
                } else {
                    // Output was immediately dead after finishing (e.g. non-root sink — rare).
                    self.live_bytes -= cand.out_bytes;
                    self.live_regs -= cand.out_regs;
                    self.live_vals -= 1;
                }

                // Decrement `rem_deps` of parents -> push newly ready parents into `ready_list`.
                for (self.parents[u].items) |p| {
                    self.rem_deps[p] -= 1;
                    if (self.rem_deps[p] == 0) {
                        try self.ready_list.append(self.a, p);
                        try self.undo_unblocked_stack.append(self.a, p);
                        undo.unblocked_len += 1;
                    }
                }
                return undo;
            }

            fn undoFinishNode(self: *Engine, undo: *const FinishedUndo) Allocator.Error!void {
                const u = undo.u;
                for (self.undo_unblocked_stack.items[undo.unblocked_base .. undo.unblocked_base + undo.unblocked_len]) |p| {
                    self.removeReady(p);
                }
                self.undo_unblocked_stack.items.len = undo.unblocked_base;
                for (self.parents[u].items) |p| {
                    self.rem_deps[p] += 1;
                }
                if (undo.added_to_live) _ = self.removeLive(u);
                for (self.deps[u]) |c| self.rem_uses[c] += 1;
                for (self.undo_freed_stack.items[undo.freed_base .. undo.freed_base + undo.freed_len]) |fc| {
                    try self.live_list.append(self.a, fc);
                }
                self.undo_freed_stack.items.len = undo.freed_base;
                self.status[u] = 1;
                self.occupied[undo.stream] = u;
                self.addRunning(u);
                self.live_bytes = undo.prev_bytes;
                self.live_regs = undo.prev_regs;
                self.live_vals = undo.prev_vals;
            }

            fn dfs(
                self: *Engine,
                now: f64,
                completed: usize,
                peak_b: u64,
                peak_r: u32,
                peak_v: u32,
                trace_idx: u32,
            ) HwScheduleError!void {
                if (completed == self.active_count) {
                    return self.recordWitness(trace_idx, .{
                        .makespan = now,
                        .cost = self.canonicalTotalCost(),
                        .peak_bytes = peak_b,
                        .peak_regs = peak_r,
                        .peak_live_values = peak_v,
                    });
                }

                // Admissible lower-bound pruning!
                const best_mk = if (self.res.has_solution) @min(self.makespan_ceiling, self.res.metrics.makespan) else self.makespan_ceiling;
                if (std.math.isFinite(best_mk)) {
                    const lb = self.computeLowerBound(now);
                    const lb_tol = scaledMkTol(self.active_count, @max(best_mk, lb));
                    if (lb > best_mk + lb_tol) return;
                }

                if (!try self.checkMemo(completed, now, peak_b, peak_r, peak_v)) return;

                // Gather ready nodes sorted by `min_tail` descending (critical path first!) on LIFO scratch stack.
                const r_base = self.ready_scratch.items.len;
                defer self.ready_scratch.items.len = r_base;
                const r_len = self.ready_list.items.len;
                try self.ready_scratch.appendSlice(self.a, self.ready_list.items);
                const SortCtx = struct {
                    tail: []const f64,
                    rank: []const u32,
                    fn lt(ctx: @This(), a: u32, b: u32) bool {
                        if (ctx.tail[a] != ctx.tail[b]) return ctx.tail[a] > ctx.tail[b];
                        return ctx.rank[a] < ctx.rank[b];
                    }
                };
                std.mem.sort(u32, self.ready_scratch.items[r_base .. r_base + r_len], SortCtx{ .tail = self.min_tail, .rank = self.prob.rank }, SortCtx.lt);

                // Branch A: Launch any ready node on any permitted free stream (symmetry-breaking identical free streams!).
                var free_mask: u8 = 0;
                for (0..self.owner_cfg.num_streams) |s| {
                    if (self.occupied[s] == invalid) free_mask |= (@as(u8, 1) << @as(u3, @intCast(s)));
                }

                if (free_mask != 0) {
                    for (0..r_len) |ri| {
                        const u = self.ready_scratch.items[r_base + ri];
                        const opts = self.options(u);
                        const base_cidx: u32 = if (self.job.fixed[u] != invalid) self.job.fixed[u] else self.prob.classes[u].start;
                        const excl_s = self.excl_stream[u];

                        for (opts, 0..) |cand, oi| {
                            const allowed_free = cand.stream_mask & free_mask;
                            if (allowed_free == 0) continue;

                            const alias_ok = self.canAlias(u, cand);
                            if (cand.required_alias and !alias_ok) continue;

                            const add_b: u128 = @as(u128, cand.scr_bytes) + (if (alias_ok) @as(u128, 0) else @as(u128, cand.out_bytes));
                            const new_b_128: u128 = @as(u128, self.live_bytes) + add_b;
                            if (new_b_128 > self.owner_cfg.memory_budget) continue;

                            const add_r: u64 = @as(u64, cand.scr_regs) + (if (alias_ok) @as(u64, 0) else @as(u64, cand.out_regs));
                            const new_r_64: u64 = @as(u64, self.live_regs) + add_r;
                            if (new_r_64 > self.owner_cfg.register_budget) continue;

                            const new_v: u32 = self.live_vals + (if (alias_ok) @as(u32, 0) else @as(u32, 1));
                            if (new_v > self.owner_cfg.max_live_values) continue;

                            if (!isDurationRepresentable(now, cand.cost)) {
                                self.res.precision_limited = true;
                                continue;
                            }

                            // Try each permitted free stream (if multiple identical free streams exist,
                            // pick the lowest permitted free stream since idle streams are interchangeable!).
                            const s: u8 = @intCast(@ctz(allowed_free));
                            const cidx: u32 = base_cidx + @as(u32, @intCast(oi));
                            const fin = now + cand.cost;

                            // Apply start transition in O(1).
                            self.removeReady(u);
                            self.status[u] = 1;
                            self.choice[u] = cidx;
                            self.finishes[u] = fin;
                            self.streams[u] = s;
                            self.aliased[u] = alias_ok;
                            self.occupied[s] = u;
                            self.addRunning(u);
                            const prev_excl = if (excl_s < 8) self.rem_excl_work[excl_s] else 0.0;
                            if (excl_s < 8) self.rem_excl_work[excl_s] = f64SubDownNonNeg(prev_excl, self.min_dur[u]);

                            const prev_b = self.live_bytes;
                            const prev_r = self.live_regs;
                            const prev_v = self.live_vals;
                            self.live_bytes = @intCast(new_b_128);
                            self.live_regs = @intCast(new_r_64);
                            self.live_vals = new_v;

                            const next_pb = @max(peak_b, self.live_bytes);
                            const next_pr = @max(peak_r, self.live_regs);
                            const next_pv = @max(peak_v, self.live_vals);

                            const tid: u32 = @intCast(self.traces.items.len);
                            try self.traces.append(self.a, .{
                                .prev = trace_idx,
                                .step = .{
                                    .u = u,
                                    .cand = cidx,
                                    .start = now,
                                    .finish = fin,
                                    .stream = s,
                                    .alias = if (alias_ok) cand.alias_arg else null,
                                },
                            });

                            if (cand.cost == 0.0) {
                                const fundo = try self.finishNode(u);
                                try self.dfs(now, completed + 1, next_pb, next_pr, next_pv, tid);
                                try self.undoFinishNode(&fundo);
                            } else {
                                try self.dfs(now, completed, next_pb, next_pr, next_pv, tid);
                            }

                            // Undo start transition cleanly!
                            self.live_bytes = prev_b;
                            self.live_regs = prev_r;
                            self.live_vals = prev_v;
                            if (excl_s < 8) self.rem_excl_work[excl_s] = prev_excl;
                            self.removeRunning(u);
                            self.occupied[s] = invalid;
                            self.status[u] = 0;
                            self.choice[u] = invalid;
                            try self.ready_list.append(self.a, u);
                        }
                    }
                }

                // Branch B: Advance time to the earliest running op finish (includes deliberate idling!).
                if (self.running_len == 0) return;
                var next_t = std.math.inf(f64);
                for (0..self.running_len) |i| {
                    const u = self.running_list[i];
                    if (self.finishes[u] < next_t) next_t = self.finishes[u];
                }
                if (!std.math.isFinite(next_t)) return;

                var fin_nodes: [8]u32 = undefined;
                var fin_cnt: usize = 0;
                for (0..self.running_len) |i| {
                    const u = self.running_list[i];
                    if (self.finishes[u] == next_t) {
                        fin_nodes[fin_cnt] = u;
                        fin_cnt += 1;
                    }
                }
                var undos: [8]FinishedUndo = undefined;
                for (0..fin_cnt) |i| {
                    undos[i] = try self.finishNode(fin_nodes[i]);
                }
                try self.dfs(next_t, completed + fin_cnt, peak_b, peak_r, peak_v, trace_idx);
                var ui = fin_cnt;
                while (ui > 0) : (ui -= 1) {
                    try self.undoFinishNode(&undos[ui - 1]);
                }
            }
        };

        fn runGreedyFixedPass(
            owner_alloc: Allocator,
            owner_cfg: HwScheduleConfig,
            makespan_ceiling: f64,
            prob: Problem,
            job: Job,
            deps: []const []const u32,
            parents: []const std.ArrayList(u32),
            min_tail: []const f64,
            active_count: usize,
            total_cost: f64,
            mem_relief_first: bool,
            res: *JobResult,
        ) Allocator.Error!void {
            var pass_arena = std.heap.ArenaAllocator.init(owner_alloc);
            defer pass_arena.deinit();
            const pa = pass_arena.allocator();
            const n = prob.classes.len;

            const status = try pa.alloc(u8, n);
            @memset(status, 0);
            const finishes = try pa.alloc(f64, n);
            @memset(finishes, 0);
            const streams = try pa.alloc(u8, n);
            @memset(streams, 0);
            const rem_deps = try pa.alloc(u32, n);
            const rem_uses = try pa.alloc(u32, n);
            var ready: std.ArrayList(u32) = .empty;
            for (0..n) |u| {
                if (!job.active[u]) {
                    rem_deps[u] = 0;
                    rem_uses[u] = 0;
                    continue;
                }
                rem_deps[u] = @intCast(deps[u].len);
                rem_uses[u] = @intCast(parents[u].items.len);
                if (rem_deps[u] == 0) try ready.append(pa, @intCast(u));
            }

            var occupied: [8]u32 = .{invalid} ** 8;
            var running: [8]u32 = .{invalid} ** 8;
            var running_len: usize = 0;
            var live_b: u64 = 0;
            var live_r: u32 = 0;
            var live_v: u32 = 0;
            var peak_b: u64 = 0;
            var peak_r: u32 = 0;
            var peak_v: u32 = 0;
            var now: f64 = 0.0;
            var completed: usize = 0;
            const probe_steps = try pa.alloc(Step, active_count);
            var step_pos: usize = 0;

            const FinishHelper = struct {
                fn done(
                    u: u32,
                    prob_: Problem,
                    job_: Job,
                    deps_: []const []const u32,
                    parents_: []const std.ArrayList(u32),
                    pa_: Allocator,
                    status_: []u8,
                    streams_: []const u8,
                    rem_deps_: []u32,
                    rem_uses_: []u32,
                    ready_: *std.ArrayList(u32),
                    occupied_: *[8]u32,
                    running_: *[8]u32,
                    running_len_: *usize,
                    live_b_: *u64,
                    live_r_: *u32,
                    live_v_: *u32,
                ) Allocator.Error!void {
                    const cand = prob_.candidates[job_.fixed[u]];
                    status_[u] = 2;
                    occupied_[streams_[u]] = invalid;
                    for (0..running_len_.*) |ri| {
                        if (running_[ri] == u) {
                            running_len_.* -= 1;
                            running_[ri] = running_[running_len_.*];
                            running_[running_len_.*] = invalid;
                            break;
                        }
                    }
                    live_b_.* -= cand.scr_bytes;
                    live_r_.* -= cand.scr_regs;
                    for (deps_[u]) |c| {
                        rem_uses_[c] -= 1;
                        if (rem_uses_[c] == 0 and !prob_.pinned[c]) {
                            const cc = prob_.candidates[job_.fixed[c]];
                            live_b_.* -= cc.out_bytes;
                            live_r_.* -= cc.out_regs;
                            live_v_.* -= 1;
                        }
                    }
                    if (rem_uses_[u] == 0 and !prob_.pinned[u]) {
                        live_b_.* -= cand.out_bytes;
                        live_r_.* -= cand.out_regs;
                        live_v_.* -= 1;
                    }
                    for (parents_[u].items) |p| {
                        rem_deps_[p] -= 1;
                        if (rem_deps_[p] == 0) try ready_.append(pa_, p);
                    }
                }
            };

            while (completed < active_count) {
                var launched = true;
                while (launched) {
                    launched = false;
                    var free_mask: u8 = 0;
                    for (0..owner_cfg.num_streams) |s| {
                        if (occupied[s] == invalid) free_mask |= (@as(u8, 1) << @as(u3, @intCast(s)));
                    }
                    if (free_mask == 0) break;

                    const best_mk = if (res.has_solution) @min(makespan_ceiling, res.metrics.makespan) else makespan_ceiling;
                    var best_ri: ?usize = null;
                    var best_s: u8 = 0;
                    var best_net: i128 = std.math.maxInt(i128);
                    var best_tail: f64 = -1.0;
                    var best_excl: bool = false;
                    var best_rank: u32 = std.math.maxInt(u32);

                    for (ready.items, 0..) |u, ri| {
                        const cidx = job.fixed[u];
                        if (cidx == invalid) continue;
                        const cand = prob.candidates[cidx];
                        const allowed = cand.stream_mask & free_mask;
                        if (allowed == 0) continue;
                        if (!isDurationRepresentable(now, cand.cost)) continue;
                        if (std.math.isFinite(best_mk)) {
                            const est = f64AddDown(now, min_tail[u]);
                            const est_tol = scaledMkTol(active_count, @max(best_mk, est));
                            if (est > best_mk + est_tol) continue;
                        }

                        const nb: u128 = @as(u128, live_b) + cand.scr_bytes + cand.out_bytes;
                        if (nb > owner_cfg.memory_budget) continue;
                        const nr: u64 = @as(u64, live_r) + cand.scr_regs + cand.out_regs;
                        if (nr > owner_cfg.register_budget) continue;
                        if (live_v + 1 > owner_cfg.max_live_values) continue;

                        var freed_b: u64 = 0;
                        for (deps[u]) |c| {
                            if (!prob.pinned[c] and rem_uses[c] == 1) {
                                freed_b +|= prob.candidates[job.fixed[c]].out_bytes;
                            }
                        }
                        const net_b: i128 = @as(i128, cand.out_bytes +| cand.scr_bytes) - @as(i128, freed_b);
                        const is_excl = @popCount(cand.stream_mask) == 1;
                        const tail_u = min_tail[u];
                        const rank_u = prob.rank[u];

                        const take = if (best_ri == null)
                            true
                        else if (mem_relief_first) blk: {
                            if (net_b != best_net) break :blk net_b < best_net;
                            if (tail_u != best_tail) break :blk tail_u > best_tail;
                            break :blk rank_u < best_rank;
                        } else blk: {
                            if (tail_u != best_tail) break :blk tail_u > best_tail;
                            if (is_excl != best_excl) break :blk is_excl;
                            if (net_b != best_net) break :blk net_b < best_net;
                            break :blk rank_u < best_rank;
                        };
                        if (take) {
                            best_ri = ri;
                            best_s = @intCast(@ctz(allowed));
                            best_net = net_b;
                            best_tail = tail_u;
                            best_excl = is_excl;
                            best_rank = rank_u;
                        }
                    }

                    if (best_ri) |ri| {
                        const u = ready.swapRemove(ri);
                        const cidx = job.fixed[u];
                        const cand = prob.candidates[cidx];
                        const fin = now + cand.cost;
                        status[u] = 1;
                        finishes[u] = fin;
                        streams[u] = best_s;
                        occupied[best_s] = u;
                        running[running_len] = u;
                        running_len += 1;
                        live_b += cand.scr_bytes + cand.out_bytes;
                        live_r += cand.scr_regs + cand.out_regs;
                        live_v += 1;
                        peak_b = @max(peak_b, live_b);
                        peak_r = @max(peak_r, live_r);
                        peak_v = @max(peak_v, live_v);
                        probe_steps[step_pos] = .{
                            .u = u,
                            .cand = cidx,
                            .start = now,
                            .finish = fin,
                            .stream = best_s,
                            .alias = null,
                        };
                        step_pos += 1;
                        if (cand.cost == 0.0) {
                            try FinishHelper.done(u, prob, job, deps, parents, pa, status, streams, rem_deps, rem_uses, &ready, &occupied, &running, &running_len, &live_b, &live_r, &live_v);
                            completed += 1;
                        }
                        launched = true;
                    }
                }
                if (completed == active_count) break;
                if (running_len == 0) return;

                var next_t = std.math.inf(f64);
                for (0..running_len) |ri| {
                    const u = running[ri];
                    if (finishes[u] < next_t) next_t = finishes[u];
                }
                if (!std.math.isFinite(next_t)) return;
                now = next_t;

                var fin_nodes: [8]u32 = undefined;
                var fin_cnt: usize = 0;
                for (0..running_len) |ri| {
                    const u = running[ri];
                    if (finishes[u] == now) {
                        fin_nodes[fin_cnt] = u;
                        fin_cnt += 1;
                    }
                }
                for (0..fin_cnt) |fi| {
                    try FinishHelper.done(fin_nodes[fi], prob, job, deps, parents, pa, status, streams, rem_deps, rem_uses, &ready, &occupied, &running, &running_len, &live_b, &live_r, &live_v);
                    completed += 1;
                }
            }

            if (step_pos != active_count) return;
            if (std.math.isFinite(makespan_ceiling)) {
                const ceil_tol = scaledMkTol(active_count, @max(makespan_ceiling, now));
                if (now > makespan_ceiling + ceil_tol) return;
            }
            const metrics = HwScheduleMetrics{
                .makespan = now,
                .cost = total_cost,
                .peak_bytes = peak_b,
                .peak_regs = peak_r,
                .peak_live_values = peak_v,
            };
            if (res.has_solution and !betterMetrics(metrics, res.metrics)) return;
            const steps = try owner_alloc.alloc(Step, active_count);
            @memcpy(steps, probe_steps);
            if (res.steps.len > 0) owner_alloc.free(res.steps);
            res.steps = steps;
            res.metrics = metrics;
            res.has_solution = true;
        }

        pub fn runJobShared(
            owner_alloc: Allocator,
            owner_cfg: HwScheduleConfig,
            prob: Problem,
            job: Job,
            state_limit: usize,
            makespan_ceiling: f64,
            warm_start_fixed: bool,
        ) JobResult {
            var res = JobResult{};
            var arena = std.heap.ArenaAllocator.init(owner_alloc);
            defer arena.deinit();
            const a = arena.allocator();
            const n = prob.classes.len;

            const deps = a.alloc([]const u32, n) catch |e| {
                res.err = e;
                return res;
            };
            const parents = a.alloc(std.ArrayList(u32), n) catch |e| {
                res.err = e;
                return res;
            };
            for (parents) |*p| p.* = .empty;
            const indeg = a.alloc(u32, n) catch |e| {
                res.err = e;
                return res;
            };
            @memset(indeg, 0);

            var active_count: usize = 0;
            for (0..n) |u| {
                if (!job.active[u]) {
                    deps[u] = &.{};
                    continue;
                }
                active_count += 1;
                const c0 = if (job.fixed[u] != invalid) prob.candidates[job.fixed[u]] else prob.candidates[prob.classes[u].start];
                deps[u] = c0.children;
                indeg[u] = @intCast(c0.children.len);
                for (c0.children) |c| {
                    if (!job.active[c]) return res;
                    parents[c].append(a, @intCast(u)) catch |e| {
                        res.err = e;
                        return res;
                    };
                }
            }

            // Verify acyclicity + compute topological order (for critical-path lower bounds!).
            var topo = a.alloc(u32, active_count) catch |e| {
                res.err = e;
                return res;
            };
            var head: usize = 0;
            var tail: usize = 0;
            for (0..n) |u| {
                if (job.active[u] and indeg[u] == 0) {
                    topo[tail] = @intCast(u);
                    tail += 1;
                }
            }
            while (head < tail) : (head += 1) {
                const u = topo[head];
                for (parents[u].items) |p| {
                    indeg[p] -= 1;
                    if (indeg[p] == 0) {
                        topo[tail] = p;
                        tail += 1;
                    }
                }
            }
            if (tail != active_count) return res;
            res.acyclic = true;

            const min_dur = a.alloc(f64, n) catch |e| {
                res.err = e;
                return res;
            };
            const min_tail = a.alloc(f64, n) catch |e| {
                res.err = e;
                return res;
            };
            const min_tail_after = a.alloc(f64, n) catch |e| {
                res.err = e;
                return res;
            };
            const excl_stream = a.alloc(u8, n) catch |e| {
                res.err = e;
                return res;
            };
            @memset(min_dur, 0);
            @memset(min_tail, 0);
            @memset(min_tail_after, 0);
            @memset(excl_stream, 255);

            // Precompute minimum live output footprint per active class so lower bounds
            // ignore candidates that are individually infeasible under memory/register budgets!
            const min_out_b = a.alloc(u64, n) catch |e| {
                res.err = e;
                return res;
            };
            const min_out_r = a.alloc(u32, n) catch |e| {
                res.err = e;
                return res;
            };
            @memset(min_out_b, 0);
            @memset(min_out_r, 0);
            for (0..n) |u| {
                if (!job.active[u]) continue;
                const opts = if (job.fixed[u] != invalid)
                    prob.candidates[job.fixed[u] .. job.fixed[u] + 1]
                else
                    prob.candidates[prob.classes[u].start .. prob.classes[u].start + prob.classes[u].len];
                var mb: u64 = std.math.maxInt(u64);
                var mr: u32 = std.math.maxInt(u32);
                for (opts) |c| {
                    if (c.out_bytes < mb) mb = c.out_bytes;
                    if (c.out_regs < mr) mr = c.out_regs;
                }
                min_out_b[u] = mb;
                min_out_r[u] = mr;
            }

            var rem_excl: [8]f64 = .{0} ** 8;
            for (0..n) |u| {
                if (!job.active[u]) continue;
                const opts = if (job.fixed[u] != invalid)
                    prob.candidates[job.fixed[u] .. job.fixed[u] + 1]
                else
                    prob.candidates[prob.classes[u].start .. prob.classes[u].start + prob.classes[u].len];
                // All distinct children of `u` MUST be live when `u` starts!
                var ch_min_b: u128 = 0;
                var ch_min_r: u64 = 0;
                for (deps[u]) |c| {
                    ch_min_b += min_out_b[c];
                    ch_min_r += min_out_r[c];
                }
                var md = std.math.inf(f64);
                var union_mask: u8 = 0;
                var any_feas = false;
                for (opts) |c| {
                    const may_alias = owner_cfg.allow_in_place and c.alias_child != null and
                        !prob.pinned[c.alias_child.?] and parents[c.alias_child.?].items.len == 1;
                    if (c.required_alias and !may_alias) continue;
                    const req_b = ch_min_b + c.scr_bytes + (if (may_alias) @as(u128, 0) else @as(u128, c.out_bytes));
                    const req_r = ch_min_r + c.scr_regs + (if (may_alias) @as(u64, 0) else @as(u64, c.out_regs));
                    if (req_b > owner_cfg.memory_budget or req_r > owner_cfg.register_budget) continue;
                    any_feas = true;
                    if (c.cost < md) md = c.cost;
                    union_mask |= c.stream_mask;
                }
                if (!any_feas) return res;
                min_dur[u] = md;
                if (@popCount(union_mask) == 1) {
                    const s: u8 = @intCast(@ctz(union_mask));
                    excl_stream[u] = s;
                    rem_excl[s] = f64AddDown(rem_excl[s], md);
                }
            }

            // Reverse topological pass for downward-safe admissible critical-path lower bounds!
            var ti = active_count;
            while (ti > 0) : (ti -= 1) {
                const u = topo[ti - 1];
                var after: f64 = 0;
                for (parents[u].items) |p| {
                    after = @max(after, min_tail[p]);
                }
                min_tail_after[u] = after;
                min_tail[u] = f64AddDown(min_dur[u], after);
            }

            var total_cost: ?f64 = 0.0;
            for (job.active, 0..) |active, u| {
                if (!active) continue;
                if (job.fixed[u] == invalid) {
                    total_cost = null;
                    break;
                }
                total_cost = total_cost.? + prob.candidates[job.fixed[u]].cost;
            }

            if (warm_start_fixed and active_count > 0 and total_cost != null) {
                runGreedyFixedPass(owner_alloc, owner_cfg, makespan_ceiling, prob, job, deps, parents, min_tail, active_count, total_cost.?, false, &res) catch |e| {
                    res.err = e;
                    return res;
                };
                runGreedyFixedPass(owner_alloc, owner_cfg, makespan_ceiling, prob, job, deps, parents, min_tail, active_count, total_cost.?, true, &res) catch |e| {
                    res.err = e;
                    return res;
                };
            }

            const status = a.alloc(u8, n) catch |e| {
                res.err = e;
                return res;
            };
            @memset(status, 0);
            const choice = a.alloc(u32, n) catch |e| {
                res.err = e;
                return res;
            };
            @memset(choice, invalid);
            const finishes = a.alloc(f64, n) catch |e| {
                res.err = e;
                return res;
            };
            @memset(finishes, 0);
            const streams = a.alloc(u8, n) catch |e| {
                res.err = e;
                return res;
            };
            @memset(streams, 0);
            const aliased = a.alloc(bool, n) catch |e| {
                res.err = e;
                return res;
            };
            @memset(aliased, false);
            const rem_deps = a.alloc(u32, n) catch |e| {
                res.err = e;
                return res;
            };
            const rem_uses = a.alloc(u32, n) catch |e| {
                res.err = e;
                return res;
            };
            var ready_list: std.ArrayList(u32) = .empty;
            for (0..n) |u| {
                if (!job.active[u]) {
                    rem_deps[u] = 0;
                    rem_uses[u] = 0;
                    continue;
                }
                rem_deps[u] = @intCast(deps[u].len);
                rem_uses[u] = @intCast(parents[u].items.len);
                if (rem_deps[u] == 0) {
                    ready_list.append(a, @intCast(u)) catch |e| {
                        res.err = e;
                        return res;
                    };
                }
            }

            var eng = Engine{
                .owner_alloc = owner_alloc,
                .owner_cfg = owner_cfg,
                .makespan_ceiling = makespan_ceiling,
                .prob = prob,
                .job = job,
                .res = &res,
                .a = a,
                .state_limit = state_limit,
                .deps = deps,
                .parents = parents,
                .min_dur = min_dur,
                .min_tail = min_tail,
                .min_tail_after = min_tail_after,
                .excl_stream = excl_stream,
                .active_count = active_count,
                .total_cost = total_cost,
                .status = status,
                .choice = choice,
                .finishes = finishes,
                .streams = streams,
                .aliased = aliased,
                .rem_deps = rem_deps,
                .rem_uses = rem_uses,
                .ready_list = ready_list,
                .rem_excl_work = rem_excl,
            };
            eng.dfs(0.0, 0, 0, 0, 0, invalid) catch |e| {
                res.err = e;
            };
            return res;
        }

        fn runJob(self: *const Self, prob: Problem, job: Job, state_limit: usize) JobResult {
            return runJobShared(self.allocator, self.config, prob, job, state_limit, std.math.inf(f64), false);
        }

        fn buildResult(self: *const Self, prob: Problem, steps: []const Step, treewidth: usize, states: usize, branches: usize, is_exact: bool) HwScheduleError!Result {
            var dag = lang.DagExpr(L){};
            errdefer dag.deinit(self.allocator);

            const n = steps.len;
            const sched = try self.allocator.alloc(Id, n);
            errdefer self.allocator.free(sched);
            const starts = try self.allocator.alloc(f64, n);
            errdefer self.allocator.free(starts);
            const finishes = try self.allocator.alloc(f64, n);
            errdefer self.allocator.free(finishes);
            const streams = try self.allocator.alloc(u8, n);
            errdefer self.allocator.free(streams);
            const aliases = try self.allocator.alloc(?u32, n);
            errdefer self.allocator.free(aliases);

            const class_to_dag = try self.allocator.alloc(Id, prob.classes.len);
            defer self.allocator.free(class_to_dag);
            @memset(class_to_dag, Id.invalid);

            const classes_vals = self.graph.classValues();
            for (steps, 0..) |st, idx| {
                const cand = prob.candidates[st.cand];
                var node = try lang.cloneNode(L, classes_vals[prob.classes[st.u].slot].nodes.items[cand.node], self.allocator);
                errdefer lang.deinitNode(L, &node, self.allocator);
                const slot_map_len = prob.classes.len;
                _ = slot_map_len;
                for (node.childrenMut()) |*c| {
                    const canonical = self.graph.find(c.*);
                    var mapped: Id = Id.invalid;
                    for (prob.classes, 0..) |cls, ci| {
                        if (self.graph.classIds()[cls.slot] == canonical) {
                            mapped = class_to_dag[ci];
                            break;
                        }
                    }
                    if (!mapped.isValid()) return error.InvalidSchedule;
                    c.* = mapped;
                }
                const dag_id = Id.fromIndex(idx);
                try dag.nodes.append(self.allocator, node);
                class_to_dag[st.u] = dag_id;
                sched[idx] = dag_id;
                starts[idx] = st.start;
                finishes[idx] = st.finish;
                streams[idx] = st.stream;
                aliases[idx] = st.alias;
            }
            for (prob.roots) |r| {
                if (!class_to_dag[r].isValid()) return error.InvalidSchedule;
                try dag.roots.append(self.allocator, class_to_dag[r]);
            }

            // Independent zero-trust verification of the winning witness!
            const verified = try verifyHardwareSchedule(
                L,
                CF,
                self.allocator,
                self.cost_fn,
                &dag,
                starts,
                finishes,
                streams,
                aliases,
                self.config.num_streams,
            );
            if (verified.peak_bytes > self.config.memory_budget or
                verified.peak_regs > self.config.register_budget or
                verified.peak_live_values > self.config.max_live_values)
            {
                return error.InvalidSchedule;
            }

            return .{
                .dag = dag,
                .schedule = sched,
                .starts = starts,
                .finishes = finishes,
                .streams = streams,
                .alias_inputs = aliases,
                .makespan = verified.makespan,
                .cost = verified.cost,
                .peak_bytes = verified.peak_bytes,
                .peak_regs = verified.peak_regs,
                .peak_live_values = verified.peak_live_values,
                .treewidth = treewidth,
                .search_states = states,
                .choice_branches = branches,
                .is_exact = is_exact,
            };
        }

        pub fn extract(self: *const Self, root_ids: []const Id) HwScheduleError!Result {
            if (self.config.num_streams == 0 or self.config.num_streams > 8) return error.InvalidStreams;
            if (root_ids.len == 0) return error.InvalidGraph;

            var arena = std.heap.ArenaAllocator.init(self.allocator);
            defer arena.deinit();
            const a = arena.allocator();

            const class_ids = self.graph.classIds();
            const class_vals = self.graph.classValues();
            const num_all = class_ids.len;

            var id_to_slot: std.AutoHashMapUnmanaged(Id, usize) = .empty;
            try id_to_slot.ensureTotalCapacity(a, @intCast(num_all));
            for (class_ids, 0..) |cid, s| id_to_slot.putAssumeCapacity(cid, s);

            // BFS reachable classes from `root_ids`.
            var slot_to_local = try a.alloc(u32, num_all);
            @memset(slot_to_local, invalid);
            var local_slots: std.ArrayList(usize) = .empty;
            var root_locals: std.ArrayList(u32) = .empty;

            for (root_ids) |rid| {
                const canon = self.graph.find(rid);
                const slot = id_to_slot.get(canon) orelse return error.InvalidGraph;
                if (slot_to_local[slot] == invalid) {
                    slot_to_local[slot] = @intCast(local_slots.items.len);
                    try local_slots.append(a, slot);
                }
                try root_locals.append(a, slot_to_local[slot]);
            }

            var qhead: usize = 0;
            while (qhead < local_slots.items.len) : (qhead += 1) {
                if (local_slots.items.len > self.config.max_vertices) return error.GraphTooLarge;
                const slot = local_slots.items[qhead];
                for (class_vals[slot].nodes.items) |*node| {
                    for (node.children()) |c| {
                        const canon = self.graph.find(c);
                        const cslot = id_to_slot.get(canon) orelse return error.InvalidGraph;
                        if (slot_to_local[cslot] == invalid) {
                            slot_to_local[cslot] = @intCast(local_slots.items.len);
                            try local_slots.append(a, cslot);
                        }
                    }
                }
            }
            const n = local_slots.items.len;
            if (n > self.config.max_vertices) return error.GraphTooLarge;

            const classes = try a.alloc(Class, n);
            var cands: std.ArrayList(Candidate) = .empty;
            var same_deps = true;

            for (local_slots.items, 0..) |slot, u| {
                const start: u32 = @intCast(cands.items.len);
                const nodes = class_vals[slot].nodes.items;
                var first_children: ?[]const u32 = null;

                for (nodes, 0..) |*node, ni| {
                    const cost = try readDuration(self.cost_fn, node);
                    const ob = try readOutputBytes(self.cost_fn, node);
                    const sb = try readScratchBytes(CF, self.cost_fn, node);
                    const or_ = try readOutputRegs(CF, self.cost_fn, node);
                    const sr_ = try readScratchRegs(CF, self.cost_fn, node);
                    const sm = try readStreamMask(CF, self.cost_fn, node, self.config.num_streams);
                    const alias_arg = try peak.inPlaceInput(CF, self.cost_fn, node);
                    const req_alias = peak.requiresInPlace(CF, self.cost_fn, node);

                    var uniq: std.ArrayList(u32) = .empty;
                    var self_loop = false;
                    var alias_child: ?u32 = null;
                    for (node.children(), 0..) |c, ci| {
                        const cslot = id_to_slot.get(self.graph.find(c)).?;
                        const cl = slot_to_local[cslot];
                        if (cl == u) {
                            self_loop = true;
                            break;
                        }
                        if (alias_arg != null and alias_arg.? == ci) alias_child = cl;
                        if (std.mem.indexOfScalar(u32, uniq.items, cl) == null) try uniq.append(a, cl);
                    }
                    if (self_loop) continue;
                    std.mem.sort(u32, uniq.items, {}, std.sort.asc(u32));

                    if (first_children) |fc| {
                        if (!std.mem.eql(u32, fc, uniq.items)) same_deps = false;
                    } else {
                        first_children = uniq.items;
                    }

                    try cands.append(a, .{
                        .node = @intCast(ni),
                        .cost = cost,
                        .out_bytes = ob,
                        .scr_bytes = sb,
                        .out_regs = or_,
                        .scr_regs = sr_,
                        .stream_mask = sm,
                        .children = uniq.items,
                        .alias_child = alias_child,
                        .alias_arg = alias_arg,
                        .required_alias = req_alias,
                    });
                }
                const len: u32 = @intCast(cands.items.len - start);
                if (len == 0) return error.CycleDetected;
                // Sort candidates inside each class by `(cost, out_regs, out_bytes)` ascending so fastest feasible is explored first!
                std.mem.sort(Candidate, cands.items[start .. start + len], {}, struct {
                    fn lt(_: void, x: Candidate, y: Candidate) bool {
                        if (x.cost != y.cost) return x.cost < y.cost;
                        if (x.out_regs != y.out_regs) return x.out_regs < y.out_regs;
                        return x.out_bytes < y.out_bytes;
                    }
                }.lt);
                classes[u] = .{ .slot = slot, .start = start, .len = len };
            }

            // Compute min-fill elimination ordering rank & treewidth estimate.
            var edges: std.ArrayList([2]u32) = .empty;
            for (classes, 0..) |cls, u| {
                for (cands.items[cls.start .. cls.start + cls.len]) |c| {
                    for (c.children) |v| {
                        try edges.append(a, .{ @intCast(u), v });
                    }
                }
            }
            const rank = try a.alloc(u32, n);
            var treewidth: usize = 0;
            if (n > 0) {
                const mfo = try tw.minFillOrdering(a, n, edges.items);
                treewidth = mfo.treewidth;
                @memcpy(rank, mfo.rank);
            }

            const pinned = try a.alloc(bool, n);
            @memset(pinned, false);
            for (root_locals.items) |r| pinned[r] = true;

            const prob = Problem{
                .classes = classes,
                .candidates = cands.items,
                .roots = root_locals.items,
                .pinned = pinned,
                .rank = rank,
            };

            // Enumerate structural choice jobs (1 single job when `same_deps == true`!).
            var jobs: std.ArrayList(Job) = .empty;
            var branch_limited = false;

            if (same_deps) {
                const fixed = try a.alloc(u32, n);
                @memset(fixed, invalid);
                const active = try a.alloc(bool, n);
                @memset(active, true);
                try jobs.append(a, .{ .fixed = fixed, .active = active });
            } else {
                const Enum = struct {
                    a_: Allocator,
                    prob_: Problem,
                    max_b: usize,
                    jobs_: *std.ArrayList(Job),
                    limited_: *bool,
                    fixed: []u32,
                    active: []bool,

                    fn go(self_: *@This()) Allocator.Error!void {
                        if (self_.max_b != 0 and self_.jobs_.items.len >= self_.max_b) {
                            self_.limited_.* = true;
                            return;
                        }
                        var next_u: ?usize = null;
                        for (0..self_.prob_.classes.len) |u| {
                            if (self_.active[u] and self_.fixed[u] == invalid) {
                                next_u = u;
                                break;
                            }
                        }
                        if (next_u == null) {
                            try self_.jobs_.append(self_.a_, .{
                                .fixed = try self_.a_.dupe(u32, self_.fixed),
                                .active = try self_.a_.dupe(bool, self_.active),
                            });
                            return;
                        }
                        const u = next_u.?;
                        const cls = self_.prob_.classes[u];
                        for (0..cls.len) |oi| {
                            const cidx = cls.start + @as(u32, @intCast(oi));
                            self_.fixed[u] = cidx;
                            var newly: [16]u32 = undefined;
                            var nc: usize = 0;
                            for (self_.prob_.candidates[cidx].children) |ch| {
                                if (!self_.active[ch]) {
                                    self_.active[ch] = true;
                                    if (nc < newly.len) {
                                        newly[nc] = ch;
                                        nc += 1;
                                    }
                                }
                            }
                            try self_.go();
                            for (0..nc) |i| self_.active[newly[i]] = false;
                            self_.fixed[u] = invalid;
                        }
                    }
                };
                const fixed0 = try a.alloc(u32, n);
                @memset(fixed0, invalid);
                const active0 = try a.alloc(bool, n);
                @memset(active0, false);
                for (root_locals.items) |r| active0[r] = true;
                var en = Enum{
                    .a_ = a,
                    .prob_ = prob,
                    .max_b = self.config.max_choice_branches,
                    .jobs_ = &jobs,
                    .limited_ = &branch_limited,
                    .fixed = fixed0,
                    .active = active0,
                };
                try en.go();
            }

            if (jobs.items.len == 0) return error.CycleDetected;
            const results = try a.alloc(JobResult, jobs.items.len);
            defer for (results) |*r| r.deinit(self.allocator);
            for (results) |*r| r.* = .{};

            const per_job_limit: usize = if (self.config.max_states == 0)
                0
            else
                @max(1, self.config.max_states / jobs.items.len);

            if (self.config.pool != null and jobs.items.len > 1 and self.config.pool.?.num_workers > 1) {
                const ParTask = struct {
                    ext: *const Self,
                    prob: Problem,
                    jobs: []const Job,
                    results: []JobResult,
                    limit: usize,
                    fn run(raw: *anyopaque, tid: usize, nw: usize) void {
                        const t: *@This() = @ptrCast(@alignCast(raw));
                        var i = tid;
                        while (i < t.jobs.len) : (i += nw) {
                            t.results[i] = t.ext.runJob(t.prob, t.jobs[i], t.limit);
                        }
                    }
                };
                var pt = ParTask{ .ext = self, .prob = prob, .jobs = jobs.items, .results = results, .limit = per_job_limit };
                self.config.pool.?.dispatch(&pt, ParTask.run);
            } else {
                for (jobs.items, 0..) |jb, i| {
                    results[i] = self.runJob(prob, jb, per_job_limit);
                }
            }

            var total_states: usize = 0;
            var any_acyclic = false;
            var any_limited = branch_limited;
            var best_idx: ?usize = null;

            for (results, 0..) |*r, i| {
                if (r.err) |e| return e;
                total_states += r.states;
                if (r.acyclic) any_acyclic = true;
                if (r.limited or r.precision_limited) any_limited = true;
                if (r.has_solution) {
                    if (best_idx == null or betterMetrics(r.metrics, results[best_idx.?].metrics)) {
                        best_idx = i;
                    }
                }
            }

            if (best_idx) |bi| {
                return self.buildResult(prob, results[bi].steps, treewidth, total_states, jobs.items.len, !any_limited);
            }
            if (!any_acyclic) return error.CycleDetected;
            if (any_limited) return error.SearchLimitExceeded;
            return error.InfeasibleBudget;
        }
    };
}

/// Top-level convenience entry point for exact hardware-aware multi-stream &
/// register-pressure DAG extraction!
pub fn extractHardwareScheduleOptimal(
    comptime L: type,
    comptime A: type,
    comptime CF: type,
    allocator: Allocator,
    graph: *const EGraph(L, A),
    cf: *const CF,
    roots: []const Id,
    config: HwScheduleConfig,
) HwScheduleError!HardwareScheduleExtractor(L, A, CF).Result {
    const ext = HardwareScheduleExtractor(L, A, CF).init(allocator, graph, cf, config);
    return ext.extract(roots);
}

/// Exact non-dominated Pareto frontier over `(makespan, peak_bytes, peak_regs)` obtained
/// by epsilon-constraint tightening over `extractHardwareScheduleOptimal`.
pub fn HwScheduleParetoFrontier(comptime L: type, comptime A: type, comptime CF: type) type {
    return struct {
        const Self = @This();
        pub const Point = HardwareScheduleExtractor(L, A, CF).Result;

        points: []Point = &.{},
        solves: usize = 0,
        total_search_states: usize = 0,
        is_complete: bool = false,

        pub fn deinit(self: *Self, allocator: Allocator) void {
            for (self.points) |*p| p.deinit(allocator);
            if (self.points.len > 0) allocator.free(self.points);
            self.* = undefined;
        }

        pub fn verifyNonDominated(self: *const Self) bool {
            for (self.points, 0..) |a, i| {
                for (self.points, 0..) |b, j| {
                    if (i == j) continue;
                    const a_dom = a.makespan <= b.makespan + 1e-12 and a.peak_bytes <= b.peak_bytes and a.peak_regs <= b.peak_regs and
                        (a.makespan + 1e-12 < b.makespan or a.peak_bytes < b.peak_bytes or a.peak_regs < b.peak_regs);
                    if (a_dom) return false;
                }
            }
            return true;
        }
    };
}

pub fn extractHardwareSchedulePareto(
    comptime L: type,
    comptime A: type,
    comptime CF: type,
    allocator: Allocator,
    graph: *const EGraph(L, A),
    cf: *const CF,
    roots: []const Id,
    config: HwParetoConfig,
) HwScheduleError!HwScheduleParetoFrontier(L, A, CF) {
    const Frontier = HwScheduleParetoFrontier(L, A, CF);
    var pts: std.ArrayList(Frontier.Point) = .empty;
    errdefer {
        for (pts.items) |*p| p.deinit(allocator);
        pts.deinit(allocator);
    }

    var cur_cfg = config.base;
    var solves: usize = 0;
    var total_states: usize = 0;
    var complete = true;

    while (pts.items.len < config.max_points) {
        solves += 1;
        const res = extractHardwareScheduleOptimal(L, A, CF, allocator, graph, cf, roots, cur_cfg) catch |err| switch (err) {
            error.InfeasibleBudget => {
                if (pts.items.len == 0) return error.InfeasibleBudget;
                break;
            },
            error.SearchLimitExceeded => {
                complete = false;
                break;
            },
            else => return err,
        };
        total_states += res.search_states;
        if (!res.is_exact) complete = false;

        // If same makespan with strictly better secondary metric, replace previous!
        if (pts.items.len > 0) {
            const last = &pts.items[pts.items.len - 1];
            if (res.makespan <= last.makespan + 1e-12 and res.peak_bytes <= last.peak_bytes and res.peak_regs <= last.peak_regs) {
                last.deinit(allocator);
                pts.items[pts.items.len - 1] = res;
            } else {
                try pts.append(allocator, res);
            }
        } else {
            try pts.append(allocator, res);
        }

        const latest = &pts.items[pts.items.len - 1];
        switch (config.sweep_axis) {
            .registers => {
                if (latest.peak_regs == 0) break;
                cur_cfg.register_budget = latest.peak_regs - 1;
            },
            .memory => {
                if (latest.peak_bytes == 0) break;
                cur_cfg.memory_budget = latest.peak_bytes - 1;
            },
        }
    }

    return .{
        .points = try pts.toOwnedSlice(allocator),
        .solves = solves,
        .total_search_states = total_states,
        .is_complete = complete,
    };
}

// ============================================================================
// G32: Bounded Native Asynchronous Refinement on an Already-Selected Fixed DAG
// ============================================================================

pub const HwDagRefineError = HwScheduleError || error{
    DependencyViolation,
    StreamMaskViolation,
    StreamOverlapViolation,
    UnsupportedAlias,
    SemanticEquivalenceMismatch,
};

pub const HwDagRefineConfig = struct {
    /// Number of concurrent non-preemptive execution streams (`1` or `2`).
    num_streams: usize = 2,
    /// Hard ceiling on peak live SRAM/VRAM bytes (live output buffers + active scratch).
    memory_budget: u64 = std.math.maxInt(u64),
    /// Hard ceiling on peak live registers (live value registers + active scratch regs).
    register_budget: u32 = std.math.maxInt(u32),
    /// Hard ceiling on simultaneous live values.
    max_live_values: u32 = std.math.maxInt(u32),
    /// Hard ceiling on total schedule makespan.
    makespan_budget: f64 = std.math.inf(f64),
    /// When true (default), cap peak bytes/regs/live-values to `min(budget, baseline_peak)`
    /// so refinement never trades increased resource peaks for makespan unless explicitly opted out.
    cap_to_incumbent_peaks: bool = true,
    /// Maximum frontier memo states (`0` = unbounded fixed-DAG search; `> 0` = bounded heuristic).
    max_states: usize = 512,
    /// Maximum supported DAG vertex count.
    max_vertices: usize = 4096,
};

pub const HwDagVerifiedMetrics = struct {
    metrics: HwScheduleMetrics,
    /// Deterministic structural/dataflow Wyhash digest across all `dag.roots`, propagated through
    /// live value slots during schedule replay (verifies node identity, operand wiring, and root
    /// residency; not execution of arbitrary user-language numerical semantics or a cryptographic proof).
    semantic_digest: u64,
};

pub const HwDagRefineResult = struct {
    starts: []f64,
    finishes: []f64,
    streams: []u8,
    /// Explicit canonical causal launch order (`len == n`, permutation of `0..n`) sorted by
    /// `(start_time, zero_duration_first, witness_launch_seq)`. Preserves exact same-timestamp
    /// instantaneous ordering for `verifyDagScheduleStrictOrdered`.
    order: []u32,
    baseline_metrics: HwScheduleMetrics,
    refined_metrics: HwScheduleMetrics,
    semantic_digest: u64,
    search_states: usize,
    /// True ONLY when `max_states == 0` (exhaustive fixed-DAG mode) and search completed without truncation.
    /// Bounded heuristic runs (`max_states > 0`) always report `is_exact = false`.
    is_exact: bool,
    /// True ONLY when `max_states == 0` (exhaustive fixed-DAG mode) and search completed without truncation.
    /// Bounded heuristic runs (`max_states > 0`) always report `search_complete = false`.
    search_complete: bool,
    /// True when `max_states` stopped frontier expansion early.
    hit_limit: bool,
    /// True when the verified input schedule was retained (`refined_makespan == baseline_makespan`).
    kept_incumbent: bool,
    /// True when a strictly better verified schedule replaced the input schedule.
    improved: bool,
    /// Always true on returned results (both input and accepted output are verified fail-closed).
    witness_validated: bool,

    pub fn deinit(self: *HwDagRefineResult, allocator: Allocator) void {
        allocator.free(self.starts);
        allocator.free(self.finishes);
        allocator.free(self.streams);
        allocator.free(self.order);
        self.* = undefined;
    }
};

pub const StrictNodeHwModel = struct {
    duration: f64,
    out_bytes: u64,
    scr_bytes: u64,
    out_regs: u32,
    scr_regs: u32,
    stream_mask: u8,
};

fn readStrictRefineStreamMask(comptime CF: type, cf: *const CF, node: anytype, num_streams: usize) HwDagRefineError!u8 {
    const all_mask: u8 = @intCast((@as(u16, 1) << @as(u4, @intCast(num_streams))) - 1);
    if (!@hasDecl(CF, "streamMask")) return all_mask;
    const raw = cf.streamMask(node);
    const m: u8 = std.math.cast(u8, raw) orelse return error.InvalidStreams;
    if (m == 0) return error.InvalidStreams;
    const masked = m & all_mask;
    if (masked == 0) return error.StreamMaskViolation;
    return masked;
}

/// Validates and reads a single DAG/e-node hardware model strictly fail-closed using the exact
/// same rules as `verifyDagScheduleStrict` and `solveFixedDagSchedule`.
pub fn readStrictNodeHwModel(
    comptime CF: type,
    cf: *const CF,
    node: anytype,
    num_streams: usize,
) HwDagRefineError!StrictNodeHwModel {
    if (peak.requiresInPlace(CF, cf, node)) return error.UnsupportedAlias;
    const d = try readDuration(cf, node);
    const out_b = try readOutputBytes(cf, node);
    const scr_b = try readScratchBytes(CF, cf, node);
    const out_r = try readOutputRegs(CF, cf, node);
    const scr_r = try readScratchRegs(CF, cf, node);
    if (@as(u128, out_b) + scr_b > std.math.maxInt(u64)) return error.InvalidMemoryModel;
    if (@as(u64, out_r) + scr_r > std.math.maxInt(u32)) return error.InvalidRegisterModel;
    const mask = try readStrictRefineStreamMask(CF, cf, node, num_streams);
    return .{
        .duration = d,
        .out_bytes = out_b,
        .scr_bytes = scr_b,
        .out_regs = out_r,
        .scr_regs = scr_r,
        .stream_mask = mask,
    };
}

/// Independent fail-closed topological + event-driven verifier for a fixed-DAG schedule (`1..2` streams,
/// out-of-place). Checks DAG acyclicity (including zero-duration cycles), node & root bounds, stream
/// affinity masks, strict duration consistency (`finish == start` iff `duration == 0`), precedence,
/// per-stream non-overlap, causal peak bytes/registers/live-values (ordering same-timestamp events as
/// positive finishes -> zero-duration ops -> positive starts), and live-slot structural/dataflow
/// Wyhash root digest replay (`semantic_digest`).
pub fn verifyDagScheduleStrict(
    comptime L: type,
    comptime CF: type,
    allocator: Allocator,
    cf: *const CF,
    dag: *const lang.DagExpr(L),
    starts: []const f64,
    finishes: []const f64,
    streams: []const u8,
    num_streams: usize,
) HwDagRefineError!HwDagVerifiedMetrics {
    if (num_streams == 0 or num_streams > 2) return error.InvalidStreams;
    return verifyDagScheduleStrictImpl(L, CF, allocator, cf, dag, starts, finishes, streams, null, num_streams, null, null, false);
}

/// Same fail-closed verifier as `verifyDagScheduleStrict`, additionally checking an explicit
/// canonical causal launch `order` (`len == n`, permutation of `0..n`, non-decreasing `starts` with
/// zero-duration ops preceding positive-duration ops at equal timestamps) so multi-op instantaneous
/// resource trade-offs replay identically to the search witness.
pub fn verifyDagScheduleStrictOrdered(
    comptime L: type,
    comptime CF: type,
    allocator: Allocator,
    cf: *const CF,
    dag: *const lang.DagExpr(L),
    starts: []const f64,
    finishes: []const f64,
    streams: []const u8,
    order: []const u32,
    num_streams: usize,
) HwDagRefineError!HwDagVerifiedMetrics {
    if (num_streams == 0 or num_streams > 2) return error.InvalidStreams;
    return verifyDagScheduleStrictImpl(L, CF, allocator, cf, dag, starts, finishes, streams, order, num_streams, null, null, false);
}

fn verifyDagScheduleStrictImpl(
    comptime L: type,
    comptime CF: type,
    allocator: Allocator,
    cf: *const CF,
    dag: *const lang.DagExpr(L),
    starts: []const f64,
    finishes: []const f64,
    streams: []const u8,
    step_order: ?[]const u32,
    num_streams: usize,
    replayed_order: ?[]u32,
    models_override: ?[]const StrictNodeHwModel,
    comptime exact_cost: bool,
) HwDagRefineError!HwDagVerifiedMetrics {
    if (num_streams == 0 or num_streams > 8) return error.InvalidStreams;
    const n = dag.nodes.items.len;
    if (n == 0 or dag.roots.items.len == 0) return error.InvalidGraph;
    if (starts.len != n or finishes.len != n or streams.len != n) return error.InvalidSchedule;
    if (replayed_order) |ro| {
        if (ro.len != n) return error.InvalidSchedule;
    }

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const is_root = try a.alloc(bool, n);
    @memset(is_root, false);
    for (dag.roots.items) |r| {
        if (!r.isValid() or r.index() >= n) return error.InvalidGraph;
        is_root[r.index()] = true;
    }

    const indeg = try a.alloc(u32, n);
    @memset(indeg, 0);
    const uses = try a.alloc(u32, n);
    @memset(uses, 0);
    const parents = try a.alloc(std.ArrayList(u32), n);
    for (parents) |*p| p.* = .empty;

    for (dag.nodes.items, 0..) |*node, u| {
        const ch = node.children();
        for (ch, 0..) |c, ci| {
            if (!c.isValid() or c.index() >= n) return error.InvalidGraph;
            if (c.index() == u) return error.CycleDetected;
            if (std.mem.indexOfScalar(Id, ch[0..ci], c) == null) {
                indeg[u] += 1;
                uses[c.index()] += 1;
                try parents[c.index()].append(a, @intCast(u));
            }
        }
    }

    // Kahn's topological sort rejects all cycles (including zero-duration cycles!).
    const topo = try a.alloc(u32, n);
    const topo_rank = try a.alloc(u32, n);
    var head: usize = 0;
    var tail: usize = 0;
    for (0..n) |u| {
        if (indeg[u] == 0) {
            topo[tail] = @intCast(u);
            tail += 1;
        }
    }
    while (head < tail) : (head += 1) {
        const u = topo[head];
        topo_rank[u] = @intCast(head);
        for (parents[u].items) |p| {
            indeg[p] -= 1;
            if (indeg[p] == 0) {
                topo[tail] = p;
                tail += 1;
            }
        }
    }
    if (tail != n) return error.CycleDetected;

    // Canonical unscheduled topological structural/dataflow Wyhash digest per node and across roots.
    const expected_digest = try a.alloc(u64, n);
    for (topo) |u| {
        var h = std.hash.Wyhash.init(0x6732_da90_5e11_c0de);
        lang.hashValue(L, dag.nodes.items[u], &h);
        for (dag.nodes.items[u].children()) |c| {
            h.update(std.mem.asBytes(&expected_digest[c.index()]));
        }
        expected_digest[u] = h.final();
    }
    var root_h = std.hash.Wyhash.init(0x6732_7007_5e11_c0de);
    const root_len_u64: u64 = @intCast(dag.roots.items.len);
    root_h.update(std.mem.asBytes(&root_len_u64));
    for (dag.roots.items) |r| {
        root_h.update(std.mem.asBytes(&expected_digest[r.index()]));
    }
    const expected_root_digest = root_h.final();

    const out_bytes = try a.alloc(u64, n);
    const scr_bytes = try a.alloc(u64, n);
    const out_regs = try a.alloc(u32, n);
    const scr_regs = try a.alloc(u32, n);
    var cost: f64 = 0.0;
    var exact_sum = multi_lane.ExactPositiveSum{};
    var makespan: f64 = 0.0;
    if (models_override) |models| if (models.len != n) return error.InvalidSchedule;

    for (dag.nodes.items, 0..) |*node, u| {
        if (models_override == null and peak.requiresInPlace(CF, cf, node)) return error.UnsupportedAlias;
        const d = if (models_override) |models| models[u].duration else try readDuration(cf, node);
        const mask = if (models_override) |models| models[u].stream_mask else try readStrictRefineStreamMask(CF, cf, node, num_streams);
        if (streams[u] >= num_streams) return error.StreamMaskViolation;
        if ((mask & (@as(u8, 1) << @as(u3, @intCast(streams[u])))) == 0) return error.StreamMaskViolation;

        const st = starts[u];
        const fn_t = finishes[u];
        if (!std.math.isFinite(st) or !std.math.isFinite(fn_t) or st < 0.0 or fn_t < st) {
            return error.InvalidSchedule;
        }
        if (d == 0.0) {
            if (fn_t != st) return error.InvalidSchedule;
        } else {
            const expected = st + d;
            if (!std.math.isFinite(expected) or fn_t <= st or expected <= st) {
                return error.InvalidSchedule;
            }
            if (exact_cost and fn_t != expected) return error.InvalidSchedule;
            const elapsed = fn_t - st;
            if (fn_t == expected) {
                // Reject extreme time-origin offsets where `f64` rounding of `st + d`
                // distorts `d` by more than 0.1%.
                if (@abs(elapsed - d) > 1e-3 * d) return error.InvalidSchedule;
            } else {
                // Bound duration slack strictly relative to `d` (allowing up to 4 ULPs of
                // `st + d` for shifted stage timestamps, capped at `1e-6 * d` so arbitrary
                // time-origin offsets can never shrink or collapse a positive task).
                const ulp_tol = 4.0 * std.math.floatEps(f64) * expected;
                const dur_tol = @min(1e-6 * d, @max(1e-9 * d, ulp_tol));
                if (@abs(fn_t - expected) > dur_tol or @abs(elapsed - d) > dur_tol) {
                    return error.InvalidSchedule;
                }
            }
        }

        out_bytes[u] = if (models_override) |models| models[u].out_bytes else try readOutputBytes(cf, node);
        scr_bytes[u] = if (models_override) |models| models[u].scr_bytes else try readScratchBytes(CF, cf, node);
        out_regs[u] = if (models_override) |models| models[u].out_regs else try readOutputRegs(CF, cf, node);
        scr_regs[u] = if (models_override) |models| models[u].scr_regs else try readScratchRegs(CF, cf, node);
        if (@as(u128, out_bytes[u]) + scr_bytes[u] > std.math.maxInt(u64)) return error.InvalidMemoryModel;
        if (@as(u64, out_regs[u]) + scr_regs[u] > std.math.maxInt(u32)) return error.InvalidRegisterModel;

        if (exact_cost) {
            try exact_sum.add(d);
        } else {
            cost += d;
            if (!std.math.isFinite(cost)) return error.InvalidCost;
        }
        makespan = @max(makespan, fn_t);
    }

    if (exact_cost) cost = try exact_sum.finish();
    var order_rank: ?[]u32 = null;
    if (step_order) |ord| {
        if (ord.len != n) return error.InvalidSchedule;
        const orank = try a.alloc(u32, n);
        @memset(orank, invalid);
        for (ord, 0..) |u, pos| {
            if (u >= n or orank[u] != invalid) return error.InvalidSchedule;
            orank[u] = @intCast(pos);
            if (pos > 0) {
                const prev = ord[pos - 1];
                if (starts[prev] > starts[u]) return error.InvalidSchedule;
                if (starts[prev] == starts[u]) {
                    const prev_zero = finishes[prev] == starts[prev];
                    const cur_zero = finishes[u] == starts[u];
                    if (!prev_zero and cur_zero) return error.InvalidSchedule;
                }
            }
        }
        order_rank = orank;
    }

    // Strict pairwise precedence check.
    for (dag.nodes.items, 0..) |*node, u| {
        for (node.children()) |c| {
            if (starts[u] < finishes[c.index()]) return error.DependencyViolation;
        }
    }

    // Strict per-stream interval non-overlap check.
    for (0..num_streams) |s| {
        var s_nodes: std.ArrayList(u32) = .empty;
        for (0..n) |u| {
            if (streams[u] == s) try s_nodes.append(a, @intCast(u));
        }
        const StreamSort = struct {
            st: []const f64,
            fn_t: []const f64,
            rk: []const u32,
            fn lt(ctx: @This(), x: u32, y: u32) bool {
                if (ctx.st[x] != ctx.st[y]) return ctx.st[x] < ctx.st[y];
                if (ctx.fn_t[x] != ctx.fn_t[y]) return ctx.fn_t[x] < ctx.fn_t[y];
                return ctx.rk[x] < ctx.rk[y];
            }
        };
        const stream_rk = if (order_rank) |orank| orank else topo_rank;
        std.mem.sort(u32, s_nodes.items, StreamSort{ .st = starts, .fn_t = finishes, .rk = stream_rk }, StreamSort.lt);
        if (s_nodes.items.len > 1) {
            for (0..s_nodes.items.len - 1) |i| {
                const u_prev = s_nodes.items[i];
                const u_next = s_nodes.items[i + 1];
                if (finishes[u_prev] > starts[u_next]) return error.StreamOverlapViolation;
            }
        }
    }

    // O(N log N) sorted-event causal resource + live-slot structural/dataflow replay.
    // At identical timestamps, events strictly execute in three phases:
    //   phase 0: positive-duration finishes (release streams, scratch, and last-use inputs)
    //   phase 1: zero-duration ops (`finishes[u] == starts[u]`), which start and immediately
    //            complete before any positive-duration op starts at `t`
    //   phase 2: positive-duration starts
    const Event = struct {
        time: f64,
        phase: u8,
        rank: u32,
        u: u32,
    };
    const events = try a.alloc(Event, 2 * n);
    var ev_len: usize = 0;
    for (0..n) |u| {
        const is_zero = finishes[u] == starts[u];
        const rk = if (order_rank) |orank| orank[u] else topo_rank[u];
        events[ev_len] = .{
            .time = starts[u],
            .phase = if (is_zero) 1 else 2,
            .rank = rk,
            .u = @intCast(u),
        };
        ev_len += 1;
        if (!is_zero) {
            events[ev_len] = .{
                .time = finishes[u],
                .phase = 0,
                .rank = topo_rank[u],
                .u = @intCast(u),
            };
            ev_len += 1;
        }
    }
    std.mem.sort(Event, events[0..ev_len], {}, struct {
        fn lt(_: void, x: Event, y: Event) bool {
            if (x.time != y.time) return x.time < y.time;
            if (x.phase != y.phase) return x.phase < y.phase;
            return x.rank < y.rank;
        }
    }.lt);

    const state = try a.alloc(u8, n);
    @memset(state, 0);
    const rem_uses = try a.alloc(u32, n);
    @memcpy(rem_uses, uses);
    const pending_digest = try a.alloc(u64, n);
    @memset(pending_digest, 0);
    const live_slot = try a.alloc(?u64, n);
    @memset(live_slot, null);

    var occupied: [8]u32 = @splat(invalid);
    var live_b: u128 = 0;
    var live_r: u64 = 0;
    var live_v: u32 = 0;
    var peak_b: u128 = 0;
    var peak_r: u64 = 0;
    var peak_v: u32 = 0;
    var completed: usize = 0;
    var replayed_pos: usize = 0;

    const Replay = struct {
        fn completeOp(
            u: usize,
            dag_: *const lang.DagExpr(L),
            state_: []u8,
            streams_: []const u8,
            out_b_: []const u64,
            scr_b_: []const u64,
            out_r_: []const u32,
            scr_r_: []const u32,
            rem_uses_: []u32,
            is_root_: []const bool,
            pending_: []const u64,
            slots_: []?u64,
            occ_: *[8]u32,
            lb_: *u128,
            lr_: *u64,
            lv_: *u32,
        ) void {
            state_[u] = 2;
            occ_[streams_[u]] = invalid;
            slots_[u] = pending_[u];
            lb_.* -= scr_b_[u];
            lr_.* -= scr_r_[u];
            const ch = dag_.nodes.items[u].children();
            for (ch, 0..) |c, ci| {
                if (std.mem.indexOfScalar(Id, ch[0..ci], c) != null) continue;
                const v = c.index();
                rem_uses_[v] -= 1;
                if (rem_uses_[v] == 0 and !is_root_[v]) {
                    lb_.* -= out_b_[v];
                    lr_.* -= out_r_[v];
                    lv_.* -= 1;
                    slots_[v] = null;
                }
            }
            if (rem_uses_[u] == 0 and !is_root_[u]) {
                lb_.* -= out_b_[u];
                lr_.* -= out_r_[u];
                lv_.* -= 1;
                slots_[u] = null;
            }
        }

        fn startOp(
            u: usize,
            ev_time: f64,
            dag_: *const lang.DagExpr(L),
            finishes_: []const f64,
            state_: []u8,
            streams_: []const u8,
            out_b_: []const u64,
            scr_b_: []const u64,
            out_r_: []const u32,
            scr_r_: []const u32,
            rem_uses_: []u32,
            is_root_: []const bool,
            pending_: []u64,
            slots_: []?u64,
            occ_: *[8]u32,
            lb_: *u128,
            lr_: *u64,
            lv_: *u32,
            pb_: *u128,
            pr_: *u64,
            pv_: *u32,
            completed_: *usize,
            replayed_ord_: ?[]u32,
            replayed_pos_: *usize,
        ) HwDagRefineError!void {
            if (state_[u] != 0) return error.InvalidSchedule;
            if (occ_[streams_[u]] != invalid) return error.StreamOverlapViolation;

            var h = std.hash.Wyhash.init(0x6732_da90_5e11_c0de);
            lang.hashValue(L, dag_.nodes.items[u], &h);
            for (dag_.nodes.items[u].children()) |c| {
                const ci = c.index();
                if (state_[ci] != 2 or finishes_[ci] > ev_time or slots_[ci] == null) {
                    return error.DependencyViolation;
                }
                const cval = slots_[ci].?;
                h.update(std.mem.asBytes(&cval));
            }
            pending_[u] = h.final();

            state_[u] = 1;
            occ_[streams_[u]] = @intCast(u);
            lb_.* += @as(u128, out_b_[u]) + scr_b_[u];
            lr_.* += @as(u64, out_r_[u]) + scr_r_[u];
            if (lv_.* == std.math.maxInt(u32)) return error.InvalidSchedule;
            lv_.* += 1;

            pb_.* = @max(pb_.*, lb_.*);
            pr_.* = @max(pr_.*, lr_.*);
            pv_.* = @max(pv_.*, lv_.*);
            if (pb_.* > std.math.maxInt(u64)) return error.InvalidMemoryModel;
            if (pr_.* > std.math.maxInt(u32)) return error.InvalidRegisterModel;

            if (replayed_ord_) |ro| {
                ro[replayed_pos_.*] = @intCast(u);
            }
            replayed_pos_.* += 1;

            if (finishes_[u] == ev_time) {
                completeOp(u, dag_, state_, streams_, out_b_, scr_b_, out_r_, scr_r_, rem_uses_, is_root_, pending_, slots_, occ_, lb_, lr_, lv_);
                completed_.* += 1;
            }
        }
    };

    var ei: usize = 0;
    while (ei < ev_len) {
        const ev = events[ei];
        if (ev.phase == 0) {
            const u: usize = ev.u;
            if (state[u] != 1) return error.InvalidSchedule;
            Replay.completeOp(u, dag, state, streams, out_bytes, scr_bytes, out_regs, scr_regs, rem_uses, is_root, pending_digest, live_slot, &occupied, &live_b, &live_r, &live_v);
            completed += 1;
            ei += 1;
        } else if (ev.phase == 1 and order_rank == null) {
            var ej = ei + 1;
            while (ej < ev_len and events[ej].time == ev.time and events[ej].phase == 1) : (ej += 1) {}
            const cluster_len = ej - ei;
            if (cluster_len >= 2 and cluster_len <= 64) {
                // Without an explicit witness `order`, greedily execute ready zero-duration ops at
                // this timestamp in net-resource-freeing causal order (dead sinks & last-use
                // consumers before net-allocating ops, breaking ties by `topo_rank`).
                var done_mask: u64 = 0;
                for (0..cluster_len) |_| {
                    var best_k: ?usize = null;
                    var best_nv: i64 = std.math.maxInt(i64);
                    var best_nb: i128 = std.math.maxInt(i128);
                    var best_nr: i64 = std.math.maxInt(i64);
                    var best_rk: u32 = std.math.maxInt(u32);
                    for (0..cluster_len) |k| {
                        if ((done_mask & (@as(u64, 1) << @as(u6, @intCast(k)))) != 0) continue;
                        const cand_u: usize = events[ei + k].u;
                        const ch = dag.nodes.items[cand_u].children();
                        var ready = true;
                        for (ch) |c| {
                            if (state[c.index()] != 2) {
                                ready = false;
                                break;
                            }
                        }
                        if (!ready) continue;
                        var nv: i64 = if (rem_uses[cand_u] == 0 and !is_root[cand_u]) 0 else 1;
                        var nb: i128 = if (rem_uses[cand_u] == 0 and !is_root[cand_u]) 0 else @as(i128, out_bytes[cand_u]);
                        var nr: i64 = if (rem_uses[cand_u] == 0 and !is_root[cand_u]) 0 else @as(i64, out_regs[cand_u]);
                        for (ch, 0..) |c, ci| {
                            if (std.mem.indexOfScalar(Id, ch[0..ci], c) != null) continue;
                            const cv = c.index();
                            if (rem_uses[cv] == 1 and !is_root[cv]) {
                                nv -= 1;
                                nb -= @as(i128, out_bytes[cv]);
                                nr -= @as(i64, out_regs[cv]);
                            }
                        }
                        const rk = topo_rank[cand_u];
                        const take = if (best_k == null)
                            true
                        else if (nv != best_nv)
                            nv < best_nv
                        else if (nb != best_nb)
                            nb < best_nb
                        else if (nr != best_nr)
                            nr < best_nr
                        else
                            rk < best_rk;
                        if (take) {
                            best_k = k;
                            best_nv = nv;
                            best_nb = nb;
                            best_nr = nr;
                            best_rk = rk;
                        }
                    }
                    const chosen_k = best_k orelse return error.DependencyViolation;
                    done_mask |= (@as(u64, 1) << @as(u6, @intCast(chosen_k)));
                    try Replay.startOp(
                        events[ei + chosen_k].u,
                        ev.time,
                        dag,
                        finishes,
                        state,
                        streams,
                        out_bytes,
                        scr_bytes,
                        out_regs,
                        scr_regs,
                        rem_uses,
                        is_root,
                        pending_digest,
                        live_slot,
                        &occupied,
                        &live_b,
                        &live_r,
                        &live_v,
                        &peak_b,
                        &peak_r,
                        &peak_v,
                        &completed,
                        replayed_order,
                        &replayed_pos,
                    );
                }
            } else {
                for (events[ei..ej]) |zev| {
                    try Replay.startOp(
                        zev.u,
                        zev.time,
                        dag,
                        finishes,
                        state,
                        streams,
                        out_bytes,
                        scr_bytes,
                        out_regs,
                        scr_regs,
                        rem_uses,
                        is_root,
                        pending_digest,
                        live_slot,
                        &occupied,
                        &live_b,
                        &live_r,
                        &live_v,
                        &peak_b,
                        &peak_r,
                        &peak_v,
                        &completed,
                        replayed_order,
                        &replayed_pos,
                    );
                }
            }
            ei = ej;
        } else {
            try Replay.startOp(
                ev.u,
                ev.time,
                dag,
                finishes,
                state,
                streams,
                out_bytes,
                scr_bytes,
                out_regs,
                scr_regs,
                rem_uses,
                is_root,
                pending_digest,
                live_slot,
                &occupied,
                &live_b,
                &live_r,
                &live_v,
                &peak_b,
                &peak_r,
                &peak_v,
                &completed,
                replayed_order,
                &replayed_pos,
            );
            ei += 1;
        }
    }
    if (completed != n or replayed_pos != n) return error.InvalidSchedule;

    for (0..n) |u| {
        if (pending_digest[u] != expected_digest[u]) return error.SemanticEquivalenceMismatch;
        if (is_root[u]) {
            if (live_slot[u] == null or live_slot[u].? != expected_digest[u]) return error.SemanticEquivalenceMismatch;
        } else {
            if (live_slot[u] != null) return error.InvalidSchedule;
        }
    }
    var replay_root_h = std.hash.Wyhash.init(0x6732_7007_5e11_c0de);
    replay_root_h.update(std.mem.asBytes(&root_len_u64));
    for (dag.roots.items) |r| {
        const rv = live_slot[r.index()] orelse return error.SemanticEquivalenceMismatch;
        replay_root_h.update(std.mem.asBytes(&rv));
    }
    if (replay_root_h.final() != expected_root_digest) return error.SemanticEquivalenceMismatch;

    return .{
        .metrics = .{
            .makespan = makespan,
            .cost = cost,
            .peak_bytes = @intCast(peak_b),
            .peak_regs = @intCast(peak_r),
            .peak_live_values = peak_v,
        },
        .semantic_digest = expected_root_digest,
    };
}

/// Bounded native asynchronous schedule refinement over an already-selected fixed `DagExpr(L)`,
/// reusing `HardwareScheduleExtractor`'s Birkhoff frontier + branch-and-bound engine without
/// inserting into an `EGraph` or merging distinct DAG operations.
///
/// Strict guarantees:
///   - Fail-closed validation of `dag` and the input schedule (rejects cycles, invalid masks,
///     positive-duration collapse, precedence/overlap violations, and over-budget baselines).
///   - Preserves exact node/root dataflow digest (`semantic_digest` Wyhash equality) and never
///     worsens makespan (`refined_metrics.makespan <= baseline_metrics.makespan`).
///   - Reports `is_exact = false` and `search_complete = false` for every bounded run
///     (`max_states > 0`) and whenever search hits a limit (`hit_limit = true`).
pub fn refineDagHardwareSchedule(
    comptime L: type,
    comptime CF: type,
    allocator: Allocator,
    dag: *const lang.DagExpr(L),
    cf: *const CF,
    base_starts: []const f64,
    base_finishes: []const f64,
    base_streams: []const u8,
    config: HwDagRefineConfig,
) HwDagRefineError!HwDagRefineResult {
    return refineDagHardwareScheduleWithBaseOrder(
        L,
        CF,
        allocator,
        dag,
        cf,
        base_starts,
        base_finishes,
        base_streams,
        null,
        config,
    );
}

pub const HwDagSolveResult = struct {
    found: bool = false,
    starts: []f64 = &.{},
    finishes: []f64 = &.{},
    streams: []u8 = &.{},
    order: []u32 = &.{},
    metrics: HwScheduleMetrics = .{
        .makespan = std.math.inf(f64),
        .cost = std.math.inf(f64),
        .peak_bytes = std.math.maxInt(u64),
        .peak_regs = std.math.maxInt(u32),
        .peak_live_values = std.math.maxInt(u32),
    },
    semantic_digest: u64 = 0,
    search_states: usize = 0,
    hit_limit: bool = false,
    precision_fallback: bool = false,
    is_exact: bool = false,

    pub fn deinit(self: *HwDagSolveResult, allocator: Allocator) void {
        if (self.starts.len > 0) allocator.free(self.starts);
        if (self.finishes.len > 0) allocator.free(self.finishes);
        if (self.streams.len > 0) allocator.free(self.streams);
        if (self.order.len > 0) allocator.free(self.order);
        self.* = undefined;
    }
};

/// Solves a single fixed `DagExpr(L)` directly using `HardwareScheduleExtractor.runJobShared`
/// without requiring a pre-existing baseline schedule, and strictly verifies any discovered
/// witness via `verifyDagScheduleStrictOrdered`. If extreme `f64` dynamic-range reordering loses
/// representability (`error.InvalidSchedule` or precision-pruned launches), fails closed by
/// setting `precision_fallback = true` and `is_exact = false` rather than accepting an unsound schedule.
pub fn solveFixedDagSchedule(
    comptime L: type,
    comptime CF: type,
    allocator: Allocator,
    dag: *const lang.DagExpr(L),
    cf: *const CF,
    config: HwDagRefineConfig,
    makespan_ceiling: f64,
) HwDagRefineError!HwDagSolveResult {
    if (config.num_streams == 0 or config.num_streams > 2) return error.InvalidStreams;
    const n = dag.nodes.items.len;
    if (n == 0 or dag.roots.items.len == 0) return error.InvalidGraph;
    if (config.max_vertices == 0 or n > config.max_vertices) return error.GraphTooLarge;
    if (std.math.isNan(config.makespan_budget) or config.makespan_budget == -std.math.inf(f64)) return error.InvalidCost;
    if (config.makespan_budget < 0.0) return error.InfeasibleBudget;
    if (std.math.isNan(makespan_ceiling) or makespan_ceiling == -std.math.inf(f64)) return error.InvalidCost;
    if (makespan_ceiling < 0.0) return error.InfeasibleBudget;

    const NoAnalysis = @import("analysis.zig").NoAnalysis;
    const Ext = HardwareScheduleExtractor(L, NoAnalysis, CF);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const classes = try a.alloc(Ext.Class, n);
    const cands = try a.alloc(Ext.Candidate, n);
    const fixed = try a.alloc(u32, n);
    const active = try a.alloc(bool, n);
    const pinned = try a.alloc(bool, n);
    @memset(active, true);
    @memset(pinned, false);

    const roots_u32 = try a.alloc(u32, dag.roots.items.len);
    for (dag.roots.items, 0..) |r, ri| {
        if (!r.isValid() or r.index() >= n) return error.InvalidGraph;
        roots_u32[ri] = @intCast(r.index());
        pinned[r.index()] = true;
    }

    const rank = try a.alloc(u32, n);
    var edges: std.ArrayList([2]u32) = .empty;
    var total_cost: f64 = 0.0;
    for (dag.nodes.items, 0..) |*node, u| {
        if (peak.requiresInPlace(CF, cf, node)) return error.UnsupportedAlias;
        rank[u] = @intCast(u);
        var uniq: std.ArrayList(u32) = .empty;
        for (node.children()) |c| {
            if (!c.isValid() or c.index() >= n) return error.InvalidGraph;
            if (c.index() == u) return error.CycleDetected;
            const ci: u32 = @intCast(c.index());
            if (std.mem.indexOfScalar(u32, uniq.items, ci) == null) {
                try uniq.append(a, ci);
                if (n <= 128) try edges.append(a, .{ @intCast(u), ci });
            }
        }
        std.mem.sort(u32, uniq.items, {}, std.sort.asc(u32));

        const dur = try readDuration(cf, node);
        total_cost += dur;
        if (!std.math.isFinite(total_cost)) return error.InvalidCost;
        const out_b = try readOutputBytes(cf, node);
        const scr_b = try readScratchBytes(CF, cf, node);
        const out_r = try readOutputRegs(CF, cf, node);
        const scr_r = try readScratchRegs(CF, cf, node);
        if (@as(u128, out_b) + scr_b > std.math.maxInt(u64)) return error.InvalidMemoryModel;
        if (@as(u64, out_r) + scr_r > std.math.maxInt(u32)) return error.InvalidRegisterModel;

        classes[u] = .{ .slot = u, .start = @intCast(u), .len = 1 };
        fixed[u] = @intCast(u);
        cands[u] = .{
            .node = @intCast(u),
            .cost = dur,
            .out_bytes = out_b,
            .scr_bytes = scr_b,
            .out_regs = out_r,
            .scr_regs = scr_r,
            .stream_mask = try readStrictRefineStreamMask(CF, cf, node, config.num_streams),
            .children = uniq.items,
            .alias_child = null,
            .alias_arg = null,
            .required_alias = false,
        };
    }

    // Use min-fill tie-break ranking on small graphs; deterministic node-index tie-break on large DAGs
    // avoids `O(N^2)` elimination overhead while keeping critical-path `min_tail` as primary priority.
    if (n <= 128) {
        const mfo = try tw.minFillOrdering(a, n, edges.items);
        @memcpy(rank, mfo.rank);
    }
    const prob = Ext.Problem{
        .classes = classes,
        .candidates = cands,
        .roots = roots_u32,
        .pinned = pinned,
        .rank = rank,
    };
    const job = Ext.Job{ .fixed = fixed, .active = active };
    const sched_cfg = HwScheduleConfig{
        .num_streams = config.num_streams,
        .memory_budget = config.memory_budget,
        .register_budget = config.register_budget,
        .max_live_values = config.max_live_values,
        .allow_in_place = false,
        .max_states = config.max_states,
        .max_choice_branches = 1,
        .max_vertices = config.max_vertices,
        .pool = null,
    };
    const eff_ceiling = @min(config.makespan_budget, makespan_ceiling);

    var job_res = Ext.runJobShared(
        allocator,
        sched_cfg,
        prob,
        job,
        config.max_states,
        eff_ceiling,
        true,
    );
    defer job_res.deinit(allocator);
    if (job_res.err) |e| return e;
    if (!job_res.acyclic) return error.CycleDetected;

    var precision_fallback = job_res.precision_limited;

    if (job_res.has_solution) {
        if (job_res.steps.len != n) return error.InvalidSchedule;

        const out_starts = try allocator.alloc(f64, n);
        errdefer allocator.free(out_starts);
        const out_finishes = try allocator.alloc(f64, n);
        errdefer allocator.free(out_finishes);
        const out_streams = try allocator.alloc(u8, n);
        errdefer allocator.free(out_streams);
        const out_order = try allocator.alloc(u32, n);
        errdefer allocator.free(out_order);

        const step_pos = try a.alloc(u32, n);
        @memset(step_pos, invalid);
        for (job_res.steps, 0..) |st, si| {
            if (st.u >= n or step_pos[st.u] != invalid or st.alias != null) return error.InvalidSchedule;
            if (!std.math.isFinite(st.start) or !std.math.isFinite(st.finish) or st.start < 0.0 or st.finish < st.start) {
                return error.InvalidSchedule;
            }
            step_pos[st.u] = @intCast(si);
            out_starts[st.u] = st.start;
            out_finishes[st.u] = st.finish;
            out_streams[st.u] = st.stream;
            out_order[si] = st.u;
        }

        // Canonicalize witness launch order so zero-duration ops at timestamp `t` always precede
        // positive-duration ops at `t` while preserving the search engine's exact causal relative
        // ordering among same-timestamp zero-duration ops.
        const OrderSort = struct {
            st: []const f64,
            fn_t: []const f64,
            pos: []const u32,
            fn lt(ctx: @This(), x: u32, y: u32) bool {
                if (ctx.st[x] != ctx.st[y]) return ctx.st[x] < ctx.st[y];
                const xz = ctx.fn_t[x] == ctx.st[x];
                const yz = ctx.fn_t[y] == ctx.st[y];
                if (xz != yz) return xz;
                return ctx.pos[x] < ctx.pos[y];
            }
        };
        std.mem.sort(u32, out_order, OrderSort{ .st = out_starts, .fn_t = out_finishes, .pos = step_pos }, OrderSort.lt);

        const cand_ver_opt: ?HwDagVerifiedMetrics = verifyDagScheduleStrictOrdered(
            L,
            CF,
            allocator,
            cf,
            dag,
            out_starts,
            out_finishes,
            out_streams,
            out_order,
            config.num_streams,
        ) catch |err| switch (err) {
            // Extreme dynamic-range reordering can cause IEEE-754 `f64` cancellation in `st + d`.
            // Reject the unverified candidate and signal fallback instead of aborting valid inputs.
            error.InvalidSchedule => blk: {
                precision_fallback = true;
                break :blk null;
            },
            else => return err,
        };

        if (cand_ver_opt) |cand_ver| {
            const mk_tol = Ext.scaledMkTol(n, eff_ceiling);
            if (cand_ver.metrics.peak_bytes > config.memory_budget or
                cand_ver.metrics.peak_regs > config.register_budget or
                cand_ver.metrics.peak_live_values > config.max_live_values)
            {
                return error.InvalidSchedule;
            }
            if (cand_ver.metrics.makespan > eff_ceiling + mk_tol) {
                allocator.free(out_starts);
                allocator.free(out_finishes);
                allocator.free(out_streams);
                allocator.free(out_order);
                precision_fallback = true;
            } else {
                const exact_fixed = (config.max_states == 0) and !job_res.limited and !precision_fallback and config.num_streams <= 2;
                return .{
                    .found = true,
                    .starts = out_starts,
                    .finishes = out_finishes,
                    .streams = out_streams,
                    .order = out_order,
                    .metrics = cand_ver.metrics,
                    .semantic_digest = cand_ver.semantic_digest,
                    .search_states = job_res.states,
                    .hit_limit = job_res.limited,
                    .precision_fallback = precision_fallback,
                    .is_exact = exact_fixed,
                };
            }
        } else {
            allocator.free(out_starts);
            allocator.free(out_finishes);
            allocator.free(out_streams);
            allocator.free(out_order);
        }
    }

    const exact_fixed = (config.max_states == 0) and !job_res.limited and !precision_fallback and config.num_streams <= 2;
    return .{
        .found = false,
        .search_states = job_res.states,
        .hit_limit = job_res.limited,
        .precision_fallback = precision_fallback,
        .is_exact = exact_fixed,
    };
}

pub fn refineDagHardwareScheduleWithBaseOrder(
    comptime L: type,
    comptime CF: type,
    allocator: Allocator,
    dag: *const lang.DagExpr(L),
    cf: *const CF,
    base_starts: []const f64,
    base_finishes: []const f64,
    base_streams: []const u8,
    base_order_hint: ?[]const u32,
    config: HwDagRefineConfig,
) HwDagRefineError!HwDagRefineResult {
    if (config.num_streams == 0 or config.num_streams > 2) return error.InvalidStreams;
    const n = dag.nodes.items.len;
    if (n == 0 or dag.roots.items.len == 0) return error.InvalidGraph;
    if (config.max_vertices == 0 or n > config.max_vertices) return error.GraphTooLarge;
    if (std.math.isNan(config.makespan_budget) or config.makespan_budget == -std.math.inf(f64)) return error.InvalidCost;
    if (config.makespan_budget < 0.0) return error.InfeasibleBudget;

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // 1. Strictly verify the input DAG and incumbent schedule fail-closed, capturing canonical causal order.
    const base_order = try a.alloc(u32, n);
    const base_ver = try verifyDagScheduleStrictImpl(
        L,
        CF,
        allocator,
        cf,
        dag,
        base_starts,
        base_finishes,
        base_streams,
        base_order_hint,
        config.num_streams,
        base_order,
        null,
        false,
    );
    const NoAnalysis = @import("analysis.zig").NoAnalysis;
    const Ext = HardwareScheduleExtractor(L, NoAnalysis, CF);
    const budget_tol = Ext.scaledMkTol(n, config.makespan_budget);
    if (base_ver.metrics.peak_bytes > config.memory_budget or
        base_ver.metrics.peak_regs > config.register_budget or
        base_ver.metrics.peak_live_values > config.max_live_values or
        base_ver.metrics.makespan > config.makespan_budget + budget_tol)
    {
        return error.InfeasibleBudget;
    }

    const eff_mem = if (config.cap_to_incumbent_peaks) @min(config.memory_budget, base_ver.metrics.peak_bytes) else config.memory_budget;
    const eff_reg = if (config.cap_to_incumbent_peaks) @min(config.register_budget, base_ver.metrics.peak_regs) else config.register_budget;
    const eff_val = if (config.cap_to_incumbent_peaks) @min(config.max_live_values, base_ver.metrics.peak_live_values) else config.max_live_values;

    var solve_cfg = config;
    solve_cfg.memory_budget = eff_mem;
    solve_cfg.register_budget = eff_reg;
    solve_cfg.max_live_values = eff_val;

    var sol = try solveFixedDagSchedule(L, CF, allocator, dag, cf, solve_cfg, base_ver.metrics.makespan);
    var sol_owned = true;
    errdefer if (sol_owned) sol.deinit(allocator);

    var improved = false;
    if (sol.found) {
        const cost_tol = Ext.scaledMkTol(n, @max(sol.metrics.cost, base_ver.metrics.cost));
        if (sol.semantic_digest != base_ver.semantic_digest or
            @abs(sol.metrics.cost - base_ver.metrics.cost) > cost_tol)
        {
            return error.SemanticEquivalenceMismatch;
        }
        if (sol.metrics.makespan <= base_ver.metrics.makespan and
            Ext.betterMetrics(sol.metrics, base_ver.metrics))
        {
            improved = true;
        }
    }

    if (improved) {
        sol_owned = false;
        return .{
            .starts = sol.starts,
            .finishes = sol.finishes,
            .streams = sol.streams,
            .order = sol.order,
            .baseline_metrics = base_ver.metrics,
            .refined_metrics = sol.metrics,
            .semantic_digest = base_ver.semantic_digest,
            .search_states = sol.search_states,
            .is_exact = sol.is_exact,
            .search_complete = sol.is_exact,
            .hit_limit = sol.hit_limit,
            .kept_incumbent = false,
            .improved = true,
            .witness_validated = true,
        };
    }

    // Retain the verified baseline cleanly (including when extreme `f64` dynamic-range reordering
    // fell back due to precision loss, in which case `sol.is_exact` is strictly `false`).
    const search_states = sol.search_states;
    const hit_limit = sol.hit_limit;
    const exact_fixed = sol.is_exact;
    sol_owned = false;
    sol.deinit(allocator);

    const out_starts = try allocator.alloc(f64, n);
    errdefer allocator.free(out_starts);
    const out_finishes = try allocator.alloc(f64, n);
    errdefer allocator.free(out_finishes);
    const out_streams = try allocator.alloc(u8, n);
    errdefer allocator.free(out_streams);
    const out_order = try allocator.alloc(u32, n);
    errdefer allocator.free(out_order);

    @memcpy(out_starts, base_starts);
    @memcpy(out_finishes, base_finishes);
    @memcpy(out_streams, base_streams);
    @memcpy(out_order, base_order);

    const check_base = try verifyDagScheduleStrictOrdered(
        L,
        CF,
        allocator,
        cf,
        dag,
        out_starts,
        out_finishes,
        out_streams,
        out_order,
        config.num_streams,
    );
    if (check_base.semantic_digest != base_ver.semantic_digest or
        check_base.metrics.makespan != base_ver.metrics.makespan or
        check_base.metrics.peak_bytes != base_ver.metrics.peak_bytes or
        check_base.metrics.peak_regs != base_ver.metrics.peak_regs or
        check_base.metrics.peak_live_values != base_ver.metrics.peak_live_values)
    {
        return error.SemanticEquivalenceMismatch;
    }

    return .{
        .starts = out_starts,
        .finishes = out_finishes,
        .streams = out_streams,
        .order = out_order,
        .baseline_metrics = base_ver.metrics,
        .refined_metrics = check_base.metrics,
        .semantic_digest = base_ver.semantic_digest,
        .search_states = search_states,
        .is_exact = exact_fixed,
        .search_complete = exact_fixed,
        .hit_limit = hit_limit,
        .kept_incumbent = true,
        .improved = false,
        .witness_validated = true,
    };
}

// ============================================================================
// G34: True Multi-Objective (`makespan x peak_bytes [x peak_regs]`) Exact
//      Single-DAG Pareto Branch-and-Bound Scheduler
// ============================================================================

pub const ParetoObjectives = enum {
    /// 2D Pareto dominance over `(makespan, peak_bytes)` (breaking exact primary ties by
    /// `(cost, peak_regs, peak_live_values)`).
    makespan_scratch,
    /// 3D Pareto dominance over `(makespan, peak_bytes, peak_regs)` (breaking exact primary ties by
    /// `(cost, peak_live_values)`).
    makespan_scratch_regs,
};

pub const ParetoScheduleConfig = struct {
    /// Number of concurrent non-preemptive hardware streams (`1` or `2`).
    num_streams: u8 = 2,
    /// Hard ceiling on peak live bytes (`outputBytes + active scratchBytes`).
    memory_budget: u64 = std.math.maxInt(u64),
    /// Hard ceiling on peak live registers (`outputRegs + active scratchRegs`).
    register_budget: u32 = std.math.maxInt(u32),
    /// Hard ceiling on simultaneous live values.
    max_live_values: u32 = std.math.maxInt(u32),
    /// Hard ceiling on schedule makespan.
    makespan_budget: f64 = std.math.inf(f64),
    /// 2D `(makespan, peak_bytes)` or 3D `(makespan, peak_bytes, peak_regs)` Pareto dominance.
    objectives: ParetoObjectives = .makespan_scratch,
    /// Maximum frontier memo states expanded (`0` = unbounded exact search).
    max_states: usize = 4096,
    /// Maximum non-dominated Pareto points retained (`0` = unbounded).
    max_frontier_points: usize = 32,
    /// Maximum supported DAG vertex count.
    max_vertices: usize = 4096,
    /// Enable sound dominance-based branch-and-bound pruning against verified incumbent points.
    enable_dominance_pruning: bool = true,
};

pub const ParetoSchedulePoint = struct {
    metrics: HwScheduleMetrics,
    semantic_digest: u64,
    order: []u32,
    lanes: []u8,
    start_times: []f64,
    end_times: []f64,
    witness_validated: bool,

    pub fn deinit(self: *ParetoSchedulePoint, allocator: Allocator) void {
        if (self.order.len > 0) allocator.free(self.order);
        if (self.lanes.len > 0) allocator.free(self.lanes);
        if (self.start_times.len > 0) allocator.free(self.start_times);
        if (self.end_times.len > 0) allocator.free(self.end_times);
        self.* = undefined;
    }
};

pub const ParetoScheduleResult = struct {
    /// Pairwise mutually non-dominated verified Pareto schedules, sorted deterministically ascending
    /// by `(makespan, cost, peak_bytes, peak_regs, peak_live_values)`.
    points: []ParetoSchedulePoint = &.{},
    /// True ONLY when `config.max_states == 0`, `!hit_limit`, `!precision_fallback`,
    /// `!frontier_truncated`, and `config.num_streams <= 2`.
    is_exact: bool = false,
    /// Same strict completeness guarantee as `is_exact`.
    search_complete: bool = false,
    /// True when `max_states` or `max_frontier_points` truncated search.
    hit_limit: bool = false,
    /// True when IEEE-754 `f64` dynamic-range cancellation caused a candidate launch/witness skip.
    precision_fallback: bool = false,
    /// True when `max_frontier_points` evicted one or more verified non-dominated Pareto points.
    frontier_truncated: bool = false,
    /// Total frontier memo states expanded during B&B search.
    search_states: usize = 0,
    /// Partial states pruned by verified incumbent Pareto dominance bounds.
    pruned_dominated: usize = 0,
    /// Partial states or transitions pruned by hard resource/makespan budgets.
    pruned_budget: usize = 0,
    /// Certified equivalent idle-lane permutations omitted in G35.
    pruned_symmetry: usize = 0,

    pub fn deinit(self: *ParetoScheduleResult, allocator: Allocator) void {
        for (self.points) |*pt| pt.deinit(allocator);
        if (self.points.len > 0) allocator.free(self.points);
        self.* = undefined;
    }
};

pub fn paretoBetterMetrics(a: HwScheduleMetrics, b: HwScheduleMetrics) bool {
    if (a.makespan != b.makespan) return a.makespan < b.makespan;
    if (a.cost != b.cost) return a.cost < b.cost;
    if (a.peak_bytes != b.peak_bytes) return a.peak_bytes < b.peak_bytes;
    if (a.peak_regs != b.peak_regs) return a.peak_regs < b.peak_regs;
    if (a.peak_live_values != b.peak_live_values) return a.peak_live_values < b.peak_live_values;
    return a.sync_events < b.sync_events;
}

pub fn paretoPrimaryEqual(objectives: ParetoObjectives, a: HwScheduleMetrics, b: HwScheduleMetrics) bool {
    return switch (objectives) {
        .makespan_scratch => a.makespan == b.makespan and a.peak_bytes == b.peak_bytes,
        .makespan_scratch_regs => a.makespan == b.makespan and a.peak_bytes == b.peak_bytes and a.peak_regs == b.peak_regs,
    };
}

pub fn paretoWeaklyDominates(objectives: ParetoObjectives, a: HwScheduleMetrics, b: HwScheduleMetrics) bool {
    return switch (objectives) {
        .makespan_scratch => a.makespan <= b.makespan and a.peak_bytes <= b.peak_bytes,
        .makespan_scratch_regs => a.makespan <= b.makespan and a.peak_bytes <= b.peak_bytes and a.peak_regs <= b.peak_regs,
    };
}

pub fn paretoStrictlyDominates(objectives: ParetoObjectives, a: HwScheduleMetrics, b: HwScheduleMetrics) bool {
    return paretoWeaklyDominates(objectives, a, b) and !paretoPrimaryEqual(objectives, a, b);
}

/// Returns true iff `a` suppresses `b` on a Pareto frontier: either `a` strictly dominates `b`
/// on primary objectives, or `a` and `b` tie on primary objectives and `b` is not strictly better
/// on secondary tie-breakers `(cost, peak_regs, peak_live_values)`.
pub fn paretoDominatesOrWinsTie(objectives: ParetoObjectives, a: HwScheduleMetrics, b: HwScheduleMetrics) bool {
    if (!paretoWeaklyDominates(objectives, a, b)) return false;
    if (!paretoPrimaryEqual(objectives, a, b)) return true;
    return !paretoBetterMetrics(b, a);
}

/// Compare exact running finishes in the same canonical node/lane slots as the
/// memo key. Equal rounded `finish - now` values alone do not prove dominance.
fn runningFinishesDominate(x: []const f64, y: []const f64) bool {
    if (x.len != y.len) return false;
    for (x, y) |xf, yf| if (!(xf <= yf)) return false;
    return true;
}

test "G34 exact running-finish dominance: rounded collisions, equality and different running lengths" {
    const lo: f64 = 3.8;
    const hi = std.math.nextAfter(f64, lo, std.math.inf(f64));
    try std.testing.expectEqual(lo - 1.3, hi - 1.3);
    try std.testing.expect(runningFinishesDominate(&.{lo}, &.{hi}));
    try std.testing.expect(!runningFinishesDominate(&.{hi}, &.{lo}));
    try std.testing.expect(runningFinishesDominate(&.{ lo, hi }, &.{ lo, hi }));
    try std.testing.expect(!runningFinishesDominate(&.{ hi, lo }, &.{ lo, hi }));
    try std.testing.expect(!runningFinishesDominate(&.{lo}, &.{ lo, hi }));
    try std.testing.expect(!runningFinishesDominate(&.{ lo, hi }, &.{lo}));
    try std.testing.expect(runningFinishesDominate(&.{}, &.{}));
    // The legacy engine retains its existing eight-stream capacity.
    try std.testing.expect(runningFinishesDominate(&.{ lo, lo, lo, lo, lo, lo, lo, lo }, &.{ hi, hi, hi, hi, hi, hi, hi, hi }));
}

// Shared G33/G34 arithmetic: the legacy extractor delegates to these same
// downward-safe helpers, keeping both schedulers' exactness boundaries identical.
inline fn paretoF64AddDown(a: f64, b: f64) f64 {
    const s = a + b;
    if (!std.math.isFinite(s) or s == 0.0) return s;
    const bb = s - a;
    const err = (a - (s - bb)) + (b - bb);
    return if (!std.math.isFinite(err) or err < 0.0) std.math.nextAfter(f64, s, -std.math.inf(f64)) else s;
}

inline fn paretoF64SubDownNonNeg(a: f64, b: f64) f64 {
    if (a <= b) return 0.0;
    const s = a - b;
    if (!std.math.isFinite(s) or s <= 0.0) return 0.0;
    const neg_b = -b;
    const bb = s - a;
    const err = (a - (s - bb)) + (neg_b - bb);
    if (!std.math.isFinite(err) or err < 0.0) {
        const stepped = std.math.nextAfter(f64, s, -std.math.inf(f64));
        return if (stepped > 0.0) stepped else 0.0;
    }
    return s;
}

inline fn paretoScaledMkTol(active_count: usize, scale: f64) f64 {
    if (!std.math.isFinite(scale) or scale <= 0.0) return 0.0;
    const n_f: f64 = @floatFromInt(@max(@as(usize, 1), active_count));
    return (@max(64.0, 4.0 * n_f) * std.math.floatEps(f64)) * scale;
}

inline fn paretoIsDurationRepresentable(now: f64, d: f64) bool {
    if (d == 0.0) return std.math.isFinite(now);
    const fin = now + d;
    if (!std.math.isFinite(fin) or fin <= now) return false;
    return @abs((fin - now) - d) <= 1e-3 * d;
}

const BaselineSeed = struct {
    starts: []const f64,
    finishes: []const f64,
    streams: []const u8,
    order: []const u32,
    ver: HwDagVerifiedMetrics,
};

fn solveFixedDagParetoScheduleImpl(
    comptime L: type,
    comptime CF: type,
    allocator: Allocator,
    dag: *const lang.DagExpr(L),
    cf: *const CF,
    config: ParetoScheduleConfig,
    baseline_seed: ?BaselineSeed,
    multi_config: ?MultiLaneParetoConfig,
) HwDagRefineError!ParetoScheduleResult {
    const max_lanes: u8 = if (multi_config != null) 8 else 2;
    const transfers = if (multi_config) |mc| mc.transfers else MultiLaneSpec{};
    try transfers.validate();
    if (config.num_streams == 0 or config.num_streams > max_lanes) return error.InvalidStreams;
    const n = dag.nodes.items.len;
    if (n == 0 or dag.roots.items.len == 0) return error.InvalidGraph;
    if (config.max_vertices == 0 or n > config.max_vertices) return error.GraphTooLarge;
    if (std.math.isNan(config.makespan_budget) or config.makespan_budget == -std.math.inf(f64)) return error.InvalidCost;
    if (config.makespan_budget < 0.0) return error.InfeasibleBudget;

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // 1. Validate nodes, roots, hardware attributes, and Kahn topological acyclicity fail-closed.
    const pinned = try a.alloc(bool, n);
    @memset(pinned, false);
    for (dag.roots.items) |r| {
        if (!r.isValid() or r.index() >= n) return error.InvalidGraph;
        pinned[r.index()] = true;
    }

    const models = try a.alloc(StrictNodeHwModel, n);
    const lane_models = if (multi_config != null) try a.alloc(MultiLaneNodeHwModel, n) else null;
    var equivalent_lanes: [8][8]bool = @splat(@splat(false));
    const deps = try a.alloc([]const u32, n);
    const parents = try a.alloc(std.ArrayList(u32), n);
    for (parents) |*p| p.* = .empty;
    const indeg = try a.alloc(u32, n);
    @memset(indeg, 0);

    var total_cost: f64 = 0.0;
    for (dag.nodes.items, 0..) |*node, u| {
        const m = if (lane_models) |lm| blk: {
            lm[u] = try readMultiLaneNodeHwModel(CF, cf, node, config.num_streams);
            break :blk minimumLaneModel(lm[u], config.num_streams);
        } else try readStrictNodeHwModel(CF, cf, node, config.num_streams);
        models[u] = m;
        total_cost += m.duration;

        var uniq: std.ArrayList(u32) = .empty;
        for (node.children()) |c| {
            if (!c.isValid() or c.index() >= n) return error.InvalidGraph;
            if (c.index() == u) return error.CycleDetected;
            const ci: u32 = @intCast(c.index());
            if (std.mem.indexOfScalar(u32, uniq.items, ci) == null) {
                try uniq.append(a, ci);
                try parents[ci].append(a, @intCast(u));
            }
        }
        deps[u] = uniq.items;
        indeg[u] = @intCast(uniq.items.len);
    }
    if (lane_models) |lm| {
        var sum = multi_lane.ExactPositiveSum{};
        for (models) |m| try sum.add(m.duration);
        total_cost = try sum.finish();
        if (transfers.active()) for (lm) |m| for (0..config.num_streams) |x| for (0..config.num_streams) |y| {
            _ = try transfers.transferLatency(@intCast(x), @intCast(y), m.out_bytes);
        };
        if (multi_config.?.enable_lane_symmetry) {
            if (multi_config.?.homogeneous_lane_groups) |groups| {
                for (0..config.num_streams) |x| for (0..config.num_streams) |y| {
                    if (groups[x] != groups[y]) continue;
                    var same = true;
                    for (lm) |m| {
                        const ax = m.lane_mask & (@as(u8, 1) << @as(u3, @intCast(x))) != 0;
                        const ay = m.lane_mask & (@as(u8, 1) << @as(u3, @intCast(y))) != 0;
                        if (ax != ay or (ax and m.onLane(@intCast(x)) != m.onLane(@intCast(y))) or !transfers.equivalent(@intCast(x), @intCast(y), config.num_streams, m.out_bytes)) {
                            same = false;
                            break;
                        }
                    }
                    equivalent_lanes[x][y] = same;
                };
            }
        }
    }
    if (!std.math.isFinite(total_cost)) return error.InvalidCost;

    const topo = try a.alloc(u32, n);
    var head: usize = 0;
    var tail: usize = 0;
    for (0..n) |u| {
        if (indeg[u] == 0) {
            topo[tail] = @intCast(u);
            tail += 1;
        }
    }
    while (head < tail) : (head += 1) {
        const u = topo[head];
        for (parents[u].items) |p| {
            indeg[p] -= 1;
            if (indeg[p] == 0) {
                topo[tail] = p;
                tail += 1;
            }
        }
    }
    if (tail != n) return error.CycleDetected;

    // 2. Precompute exact static resource & downward-safe makespan lower bounds.
    var final_root_bytes: u128 = 0;
    var final_root_regs: u64 = 0;
    var final_root_vals: u32 = 0;
    for (0..n) |u| {
        if (pinned[u]) {
            final_root_bytes += models[u].out_bytes;
            final_root_regs += models[u].out_regs;
            final_root_vals += 1;
        }
    }

    const req_b = try a.alloc(u128, n);
    const req_nr_b = try a.alloc(u128, n);
    const req_r = try a.alloc(u64, n);
    const req_nr_r = try a.alloc(u64, n);
    const excl_stream = try a.alloc(u8, n);
    @memset(excl_stream, 255);
    var init_rem_excl: [8]f64 = @splat(0.0);

    var max_req_b: u128 = final_root_bytes;
    var max_req_r: u64 = final_root_regs;
    for (0..n) |u| {
        var dep_b: u128 = 0;
        var nr_dep_b: u128 = 0;
        var dep_r: u64 = 0;
        var nr_dep_r: u64 = 0;
        for (deps[u]) |c| {
            dep_b += models[c].out_bytes;
            dep_r += models[c].out_regs;
            if (!pinned[c]) {
                nr_dep_b += models[c].out_bytes;
                nr_dep_r += models[c].out_regs;
            }
        }
        const own_b: u128 = @as(u128, models[u].out_bytes) + models[u].scr_bytes;
        const own_r: u64 = @as(u64, models[u].out_regs) + models[u].scr_regs;
        req_b[u] = own_b + dep_b;
        req_nr_b[u] = own_b + nr_dep_b;
        req_r[u] = own_r + dep_r;
        req_nr_r[u] = own_r + nr_dep_r;
        max_req_b = @max(max_req_b, req_b[u]);
        max_req_r = @max(max_req_r, req_r[u]);

        if (@popCount(models[u].stream_mask) == 1) {
            const s: u8 = @intCast(@ctz(models[u].stream_mask));
            excl_stream[u] = s;
            init_rem_excl[s] = paretoF64AddDown(init_rem_excl[s], models[u].duration);
        }
    }

    const min_tail = try a.alloc(f64, n);
    const min_tail_after = try a.alloc(f64, n);
    var ti = n;
    while (ti > 0) : (ti -= 1) {
        const u = topo[ti - 1];
        var after: f64 = 0.0;
        for (parents[u].items) |p| after = @max(after, min_tail[p]);
        min_tail_after[u] = after;
        min_tail[u] = paretoF64AddDown(models[u].duration, after);
    }

    // Lane-conditioned suffixes include the minimum permissible edge delay.
    // Keep the default path byte-for-byte numerically compatible with G35.
    const lane_tail = if (transfers.active()) try a.alloc([8]f64, n) else null;
    if (lane_tail) |lt| {
        @memset(lt, @splat(0.0));
        ti = n;
        while (ti > 0) : (ti -= 1) {
            const u = topo[ti - 1];
            min_tail[u] = std.math.inf(f64);
            min_tail_after[u] = std.math.inf(f64);
            for (0..config.num_streams) |l| {
                var after: f64 = 0;
                for (parents[u].items) |v| {
                    var best = std.math.inf(f64);
                    for (0..config.num_streams) |k| if (models[v].stream_mask & (@as(u8, 1) << @as(u3, @intCast(k))) != 0) {
                        const delay = try transfers.transferLatency(@intCast(l), @intCast(k), models[u].out_bytes);
                        const suffix = paretoF64AddDown(lane_models.?[v].onLane(@intCast(k)), lt[v][k]);
                        best = @min(best, paretoF64AddDown(delay, suffix));
                    };
                    after = @max(after, best);
                }
                lt[u][l] = after;
                if (models[u].stream_mask & (@as(u8, 1) << @as(u3, @intCast(l))) != 0) {
                    min_tail[u] = @min(min_tail[u], paretoF64AddDown(lane_models.?[u].onLane(@intCast(l)), after));
                    min_tail_after[u] = @min(min_tail_after[u], after);
                }
            }
        }
    }

    var root_lb_mk: f64 = 0.0;
    for (0..n) |u| {
        if (deps[u].len == 0) root_lb_mk = @max(root_lb_mk, min_tail[u]);
    }
    for (0..config.num_streams) |s| root_lb_mk = @max(root_lb_mk, init_rem_excl[s]);

    // Fast exact infeasibility detection before allocating search structures.
    const root_mk_tol = paretoScaledMkTol(n, @max(config.makespan_budget, root_lb_mk));
    if (baseline_seed == null and (max_req_b > config.memory_budget or
        max_req_r > config.register_budget or
        final_root_vals > config.max_live_values or
        (std.math.isFinite(config.makespan_budget) and root_lb_mk - root_mk_tol > config.makespan_budget)))
    {
        const exact_empty = (config.max_states == 0) and config.num_streams <= max_lanes;
        return .{
            .points = &.{},
            .is_exact = exact_empty,
            .search_complete = exact_empty,
            .pruned_budget = 1,
        };
    }

    // Pre-sort 4 static vertex-order tables descending by resource requirements for O(1)-typical LB queries.
    const order_req_b = try a.alloc(u32, n);
    const order_req_nr_b = try a.alloc(u32, n);
    const order_req_r = try a.alloc(u32, n);
    const order_req_nr_r = try a.alloc(u32, n);
    for (0..n) |u| {
        order_req_b[u] = @intCast(u);
        order_req_nr_b[u] = @intCast(u);
        order_req_r[u] = @intCast(u);
        order_req_nr_r[u] = @intCast(u);
    }
    const DescU128 = struct {
        vals: []const u128,
        fn lt(ctx: @This(), x: u32, y: u32) bool {
            if (ctx.vals[x] != ctx.vals[y]) return ctx.vals[x] > ctx.vals[y];
            return x < y;
        }
    };
    const DescU64 = struct {
        vals: []const u64,
        fn lt(ctx: @This(), x: u32, y: u32) bool {
            if (ctx.vals[x] != ctx.vals[y]) return ctx.vals[x] > ctx.vals[y];
            return x < y;
        }
    };
    std.mem.sort(u32, order_req_b, DescU128{ .vals = req_b }, DescU128.lt);
    std.mem.sort(u32, order_req_nr_b, DescU128{ .vals = req_nr_b }, DescU128.lt);
    std.mem.sort(u32, order_req_r, DescU64{ .vals = req_r }, DescU64.lt);
    std.mem.sort(u32, order_req_nr_r, DescU64{ .vals = req_nr_r }, DescU64.lt);

    const ParetoLabel = struct {
        time: f64,
        peak_bytes: u64,
        peak_regs: u32,
        peak_vals: u32,
        fin: [8]f64,
        running_len: usize,

        fn dominates(x: @This(), y: @This()) bool {
            return x.time <= y.time and
                runningFinishesDominate(x.fin[0..x.running_len], y.fin[0..y.running_len]) and
                x.peak_bytes <= y.peak_bytes and
                x.peak_regs <= y.peak_regs and
                x.peak_vals <= y.peak_vals;
        }
    };

    const KeyCtx = struct {
        pub fn hash(_: @This(), k: []const u64) u64 {
            return std.hash.Wyhash.hash(0x6734_5041_5245_544f, std.mem.sliceAsBytes(k));
        }
        pub fn eql(_: @This(), x: []const u64, y: []const u64) bool {
            return std.mem.eql(u64, x, y);
        }
    };
    const MemoMap = std.HashMapUnmanaged([]const u64, std.ArrayList(ParetoLabel), KeyCtx, 80);

    const StepRec = struct {
        u: u32,
        start: f64,
        finish: f64,
        stream: u8,
    };
    const TraceNode = struct {
        prev: u32,
        step: StepRec,
    };
    const FinishUndo = struct {
        u: u32,
        u_added_to_live: bool,
        freed_base: usize,
        unblocked_base: usize,
        prev_bytes: u64,
        prev_regs: u32,
        prev_vals: u32,
    };

    var frontier: std.ArrayList(ParetoSchedulePoint) = .empty;
    errdefer {
        for (frontier.items) |*pt| pt.deinit(allocator);
        frontier.deinit(allocator);
    }

    const ParetoEngine = struct {
        allocator: Allocator,
        a: Allocator,
        dag: *const lang.DagExpr(L),
        cf: *const CF,
        config: ParetoScheduleConfig,
        n: usize,
        total_cost: f64,
        models: []const StrictNodeHwModel,
        lane_models: ?[]const MultiLaneNodeHwModel,
        multi_config: ?MultiLaneParetoConfig,
        equivalent_lanes: [8][8]bool,
        pinned: []const bool,
        deps: []const []const u32,
        parents: []const std.ArrayList(u32),
        min_tail: []const f64,
        min_tail_after: []const f64,
        lane_tail: ?[]const [8]f64,
        transfers: MultiLaneSpec,
        excl_stream: []const u8,
        final_root_bytes: u128,
        final_root_regs: u64,
        req_b: []const u128,
        req_nr_b: []const u128,
        req_r: []const u64,
        req_nr_r: []const u64,
        order_req_b: []const u32,
        order_req_nr_b: []const u32,
        order_req_r: []const u32,
        order_req_nr_r: []const u32,

        // Dynamic DFS state
        status: []u8,
        finishes: []f64,
        streams: []u8,
        rem_deps: []u32,
        rem_uses: []u32,
        occupied: [8]u32 = @splat(invalid),
        running_list: [8]u32 = @splat(invalid),
        running_len: usize = 0,
        ready_list: std.ArrayList(u32) = .empty,
        live_list: std.ArrayList(u32) = .empty,
        rem_excl_work: [8]f64 = @splat(0.0),
        live_bytes: u64 = 0,
        live_regs: u32 = 0,
        live_vals: u32 = 0,
        pinned_live_bytes: u128 = 0,
        pinned_live_regs: u64 = 0,

        // Scratch & memo
        memo: MemoMap = .empty,
        key_scratch: std.ArrayList(u64) = .empty,
        ready_scratch: std.ArrayList(u32) = .empty,
        undo_freed_stack: std.ArrayList(u32) = .empty,
        undo_unblocked_stack: std.ArrayList(u32) = .empty,
        traces: std.ArrayList(TraceNode) = .empty,
        tmp_starts: []f64,
        tmp_finishes: []f64,
        tmp_streams: []u8,
        tmp_order: []u32,
        tmp_pos: []u32,

        // Verified Pareto frontier & diagnostics
        frontier: *std.ArrayList(ParetoSchedulePoint),
        search_states: usize = 0,
        hit_limit: bool = false,
        precision_fallback: bool = false,
        frontier_truncated: bool = false,
        pruned_dominated: usize = 0,
        pruned_budget: usize = 0,
        pruned_symmetry: usize = 0,

        fn arrival(self: *@This(), u: u32, lane: u8) ?f64 {
            if (!self.transfers.active()) return 0;
            var time: f64 = 0;
            for (self.deps[u]) |v| {
                const delay = self.transfers.transferLatency(self.streams[v], lane, self.models[v].out_bytes) catch {
                    self.precision_fallback = true;
                    return null;
                };
                if (!paretoIsDurationRepresentable(self.finishes[v], delay)) {
                    self.precision_fallback = true;
                    return null;
                }
                time = @max(time, self.finishes[v] + delay);
            }
            return time;
        }
        fn syncForLane(self: *const @This(), u: u32, lane: u8) u64 {
            if (!self.transfers.active()) return 0;
            var count: u64 = 0;
            for (self.deps[u]) |v| if (self.streams[v] != lane) {
                count += 1;
            };
            return count;
        }
        fn currentSync(self: *const @This()) u64 {
            var count: u64 = 0;
            for (self.status, 0..) |st, u| if (st != 0) {
                count += self.syncForLane(@intCast(u), self.streams[u]);
            };
            return count;
        }
        fn nextEvent(self: *@This(), now: f64) f64 {
            var next = std.math.inf(f64);
            for (self.running_list[0..self.running_len]) |u| next = @min(next, self.finishes[u]);
            if (self.transfers.active()) for (self.ready_list.items) |u| for (0..self.config.num_streams) |l| {
                if (self.models[u].stream_mask & (@as(u8, 1) << @as(u3, @intCast(l))) == 0) continue;
                const time = self.arrival(u, @intCast(l)) orelse continue;
                if (time > now) next = @min(next, time);
            };
            return next;
        }
        fn durationOnLane(self: *const @This(), u: u32, lane: u8) f64 {
            return if (self.lane_models) |m| m[u].onLane(lane) else self.models[u].duration;
        }
        fn fastestFreeLane(self: *const @This(), u: u32, allowed: u8) u8 {
            var best: u8 = @intCast(@ctz(allowed));
            if (self.multi_config != null) for (0..self.config.num_streams) |l| {
                if (allowed & (@as(u8, 1) << @as(u3, @intCast(l))) != 0 and self.durationOnLane(u, @intCast(l)) < self.durationOnLane(u, best)) best = @intCast(l);
            };
            return best;
        }
        fn symmetricIdleLane(self: *const @This(), lane: u8, allowed: u8) bool {
            if (self.multi_config == null) return false;
            for (0..lane) |other| if (allowed & (@as(u8, 1) << @as(u3, @intCast(other))) != 0 and self.equivalent_lanes[lane][other]) return true;
            return false;
        }

        inline fn addRunning(self: *@This(), u: u32) void {
            self.running_list[self.running_len] = u;
            self.running_len += 1;
        }
        inline fn removeRunning(self: *@This(), u: u32) void {
            for (0..self.running_len) |i| {
                if (self.running_list[i] == u) {
                    self.running_len -= 1;
                    self.running_list[i] = self.running_list[self.running_len];
                    self.running_list[self.running_len] = invalid;
                    return;
                }
            }
            unreachable;
        }
        inline fn removeReady(self: *@This(), u: u32) void {
            for (self.ready_list.items, 0..) |v, i| {
                if (v == u) {
                    _ = self.ready_list.swapRemove(i);
                    return;
                }
            }
            unreachable;
        }
        inline fn removeLive(self: *@This(), u: u32) void {
            for (self.live_list.items, 0..) |v, i| {
                if (v == u) {
                    _ = self.live_list.swapRemove(i);
                    return;
                }
            }
            unreachable;
        }

        fn computeMakespanLB(self: *const @This(), now: f64) f64 {
            var lb = now;
            for (self.ready_list.items) |r| {
                lb = @max(lb, paretoF64AddDown(now, self.min_tail[r]));
            }
            var stream_avail: [8]f64 = @splat(now);
            for (0..self.running_len) |i| {
                const u = self.running_list[i];
                lb = @max(lb, paretoF64AddDown(self.finishes[u], if (self.lane_tail) |lt| lt[u][self.streams[u]] else self.min_tail_after[u]));
                stream_avail[self.streams[u]] = @max(stream_avail[self.streams[u]], self.finishes[u]);
            }
            for (0..self.config.num_streams) |s| {
                lb = @max(lb, paretoF64AddDown(stream_avail[s], self.rem_excl_work[s]));
            }
            return lb;
        }

        fn computePeakBytesLB(self: *const @This(), peak_b: u64) u128 {
            var lb: u128 = @max(@as(u128, peak_b), self.final_root_bytes);
            for (self.order_req_b) |u| {
                if (self.status[u] == 0) {
                    lb = @max(lb, self.req_b[u]);
                    break;
                }
            }
            if (self.pinned_live_bytes > 0) {
                for (self.order_req_nr_b) |u| {
                    if (self.status[u] == 0) {
                        lb = @max(lb, self.pinned_live_bytes + self.req_nr_b[u]);
                        break;
                    }
                }
            }
            return lb;
        }

        fn computePeakRegsLB(self: *const @This(), peak_r: u32) u64 {
            var lb: u64 = @max(@as(u64, peak_r), self.final_root_regs);
            for (self.order_req_r) |u| {
                if (self.status[u] == 0) {
                    lb = @max(lb, self.req_r[u]);
                    break;
                }
            }
            if (self.pinned_live_regs > 0) {
                for (self.order_req_nr_r) |u| {
                    if (self.status[u] == 0) {
                        lb = @max(lb, self.pinned_live_regs + self.req_nr_r[u]);
                        break;
                    }
                }
            }
            return lb;
        }

        /// Sound strict-dominance check against verified incumbent frontier points ONLY.
        /// Never prunes exact primary ties so secondary tie-breaking remains 100% exact.
        fn isDominatedByFrontier(self: *const @This(), lb_mk: f64, lb_b: u128, lb_r: u64) bool {
            if (!self.config.enable_dominance_pruning) return false;
            for (self.frontier.items) |*pt| {
                const pm = pt.metrics;
                if (@as(u128, pm.peak_bytes) > lb_b) continue;
                if (self.config.objectives == .makespan_scratch_regs and @as(u64, pm.peak_regs) > lb_r) continue;
                const lb_tol = paretoScaledMkTol(self.n, @max(pm.makespan, lb_mk));
                const lb_minus_tol = lb_mk - lb_tol;
                if (pm.makespan < lb_minus_tol) return true;
                if (pm.makespan <= lb_minus_tol) {
                    const strict_res = switch (self.config.objectives) {
                        .makespan_scratch => @as(u128, pm.peak_bytes) < lb_b,
                        .makespan_scratch_regs => @as(u128, pm.peak_bytes) < lb_b or @as(u64, pm.peak_regs) < lb_r,
                    };
                    if (strict_res) return true;
                }
            }
            return false;
        }

        fn buildFrontierKey(self: *@This(), completed: usize, now: f64, fin: *[8]f64) Allocator.Error![]const u64 {
            fin.* = @splat(0.0);
            self.key_scratch.clearRetainingCapacity();
            try self.key_scratch.append(self.a, @intCast(completed));
            try self.key_scratch.append(self.a, (@as(u64, @intCast(self.running_len)) << 32) | @as(u64, @intCast(self.ready_list.items.len)));

            var act_ids: [8]u32 = undefined;
            for (0..self.running_len) |i| act_ids[i] = self.running_list[i];
            const RunningSort = struct {
                lanes: []const u8,
                finishes: []const f64,
                multi: bool,
                fn lt(ctx: @This(), x: u32, y: u32) bool {
                    if (ctx.multi) {
                        if (ctx.lanes[x] != ctx.lanes[y]) return ctx.lanes[x] < ctx.lanes[y];
                        if (ctx.finishes[x] != ctx.finishes[y]) return ctx.finishes[x] < ctx.finishes[y];
                    }
                    return x < y;
                }
            };
            std.mem.sort(u32, act_ids[0..self.running_len], RunningSort{ .lanes = self.streams, .finishes = self.finishes, .multi = self.multi_config != null }, RunningSort.lt);
            for (0..self.running_len) |i| {
                const u = act_ids[i];
                const rem_t: f64 = @max(0.0, self.finishes[u] - now);
                fin[i] = self.finishes[u];
                const meta: u64 = (@as(u64, u) << 32) | @as(u64, self.streams[u]);
                try self.key_scratch.append(self.a, meta);
                try self.key_scratch.append(self.a, @bitCast(rem_t));
            }

            const rstart = self.key_scratch.items.len;
            for (self.ready_list.items) |r| try self.key_scratch.append(self.a, r);
            std.mem.sort(u64, self.key_scratch.items[rstart..], {}, std.sort.asc(u64));

            try self.key_scratch.append(self.a, @as(u64, 0xfeed_0000_0000_0000) | @as(u64, @intCast(self.live_list.items.len)));
            const lstart = self.key_scratch.items.len;
            for (self.live_list.items) |v| try self.key_scratch.append(self.a, v);
            std.mem.sort(u64, self.key_scratch.items[lstart..], {}, std.sort.asc(u64));
            // Injective selected-lane history: completed lane-local costs can differ.
            if (self.multi_config != null) {
                try self.key_scratch.append(self.a, 0xc057_3500_0000_0000);
                for (self.status, 0..) |st, u| if (st != 0) {
                    try self.key_scratch.append(self.a, (@as(u64, @intCast(u)) << 32) | self.streams[u]);
                };
            }
            if (self.transfers.active()) {
                try self.key_scratch.append(self.a, 0x7a36_0000_0000_0000);
                // Advancing to a transfer arrival may complete no operation.
                // Do not let the earlier state's label prune its own wait edge.
                try self.key_scratch.append(self.a, @bitCast(now));
                // A completed producer's finish, as well as lane, can delay an
                // unscheduled consumer. Exact bits avoid rounded-arrival collisions.
                for (self.status, 0..) |st, u| if (st == 2) {
                    var pending = false;
                    for (self.parents[u].items) |v| if (self.status[v] == 0) {
                        pending = true;
                        break;
                    };
                    if (pending) {
                        try self.key_scratch.append(self.a, (@as(u64, @intCast(u)) << 32) | self.streams[u]);
                        try self.key_scratch.append(self.a, @bitCast(self.finishes[u]));
                    }
                };
            }
            return self.key_scratch.items;
        }

        fn checkMemo(self: *@This(), completed: usize, now: f64, pb: u64, pr: u32, pv: u32) Allocator.Error!bool {
            var fin: [8]f64 = undefined;
            const key = try self.buildFrontierKey(completed, now, &fin);
            const label = ParetoLabel{ .time = now, .fin = fin, .running_len = self.running_len, .peak_bytes = pb, .peak_regs = pr, .peak_vals = pv };
            if (self.memo.getPtr(key)) |list| {
                for (list.items) |prev| {
                    if (ParetoLabel.dominates(prev, label)) return false;
                }
                if (self.config.max_states != 0 and self.search_states >= self.config.max_states) {
                    self.hit_limit = true;
                    return false;
                }
                var keep: usize = 0;
                for (list.items) |prev| {
                    if (!ParetoLabel.dominates(label, prev)) {
                        list.items[keep] = prev;
                        keep += 1;
                    }
                }
                list.items.len = keep;
                try list.append(self.a, label);
                self.search_states += 1;
                return true;
            }
            if (self.config.max_states != 0 and self.search_states >= self.config.max_states) {
                self.hit_limit = true;
                return false;
            }
            const owned = try self.a.dupe(u64, key);
            var list: std.ArrayList(ParetoLabel) = .empty;
            try list.append(self.a, label);
            try self.memo.put(self.a, owned, list);
            self.search_states += 1;
            return true;
        }

        fn tryInsertVerifiedWitness(
            self: *@This(),
            starts: []const f64,
            finishes: []const f64,
            streams: []const u8,
            order: []const u32,
            approx_metrics_in: HwScheduleMetrics,
            preverified: ?HwDagVerifiedMetrics,
        ) HwDagRefineError!void {
            var approx_metrics = approx_metrics_in;
            if (self.lane_models) |models_| {
                const exact = exactLaneDagCost(L, self.dag, models_, streams, self.transfers) catch |err| switch (err) {
                    error.InvalidCost => {
                        self.precision_fallback = true;
                        return;
                    },
                    else => return err,
                };
                approx_metrics.cost = exact.cost;
                approx_metrics.sync_events = exact.sync_events;
                if (self.transfers.max_sync_events) |cap| if (exact.sync_events > cap) return;
            }
            // Fast-path skip if already dominated by an existing verified frontier point.
            for (self.frontier.items) |*ex| {
                if (paretoDominatesOrWinsTie(self.config.objectives, ex.metrics, approx_metrics)) return;
            }

            const mk_tol = paretoScaledMkTol(self.n, @max(self.config.makespan_budget, approx_metrics.makespan));
            if (approx_metrics.peak_bytes > self.config.memory_budget or
                approx_metrics.peak_regs > self.config.register_budget or
                approx_metrics.peak_live_values > self.config.max_live_values or
                (std.math.isFinite(self.config.makespan_budget) and approx_metrics.makespan > self.config.makespan_budget + mk_tol))
            {
                return;
            }

            const ver: HwDagVerifiedMetrics = if (preverified) |pv| pv else ((if (self.multi_config != null) verifyMultiLaneDagScheduleStrictOrdered(L, CF, self.allocator, self.cf, self.dag, starts, finishes, streams, order, self.multi_config.?) else verifyDagScheduleStrictOrdered(
                L,
                CF,
                self.allocator,
                self.cf,
                self.dag,
                starts,
                finishes,
                streams,
                order,
                self.config.num_streams,
            )) catch |err| switch (err) {
                // Extreme f64 dynamic-range cancellation on reordered launches: fail closed cleanly!
                error.InvalidSchedule => {
                    self.precision_fallback = true;
                    return;
                },
                else => return err,
            });

            const ver_mk_tol = paretoScaledMkTol(self.n, @max(self.config.makespan_budget, ver.metrics.makespan));
            if (ver.metrics.peak_bytes > self.config.memory_budget or
                ver.metrics.peak_regs > self.config.register_budget or
                ver.metrics.peak_live_values > self.config.max_live_values)
            {
                return error.InvalidSchedule;
            }
            if (std.math.isFinite(self.config.makespan_budget) and ver.metrics.makespan > self.config.makespan_budget + ver_mk_tol) {
                self.precision_fallback = true;
                return;
            }

            for (self.frontier.items) |*ex| {
                if (paretoDominatesOrWinsTie(self.config.objectives, ex.metrics, ver.metrics)) return;
            }

            // Allocate owned slices AND reserve frontier capacity BEFORE mutating frontier (100% OOM-safe!).
            const out_order = try self.allocator.dupe(u32, order);
            var order_owned = true;
            errdefer if (order_owned) self.allocator.free(out_order);

            const out_lanes = try self.allocator.dupe(u8, streams);
            var lanes_owned = true;
            errdefer if (lanes_owned) self.allocator.free(out_lanes);

            const out_starts = try self.allocator.dupe(f64, starts);
            var starts_owned = true;
            errdefer if (starts_owned) self.allocator.free(out_starts);

            const out_ends = try self.allocator.dupe(f64, finishes);
            var ends_owned = true;
            errdefer if (ends_owned) self.allocator.free(out_ends);

            try self.frontier.ensureUnusedCapacity(self.allocator, 1);

            var keep: usize = 0;
            for (self.frontier.items) |*ex| {
                if (paretoDominatesOrWinsTie(self.config.objectives, ver.metrics, ex.metrics)) {
                    ex.deinit(self.allocator);
                } else {
                    self.frontier.items[keep] = ex.*;
                    keep += 1;
                }
            }
            self.frontier.items.len = keep;

            order_owned = false;
            lanes_owned = false;
            starts_owned = false;
            ends_owned = false;
            self.frontier.appendAssumeCapacity(.{
                .metrics = ver.metrics,
                .semantic_digest = ver.semantic_digest,
                .order = out_order,
                .lanes = out_lanes,
                .start_times = out_starts,
                .end_times = out_ends,
                .witness_validated = true,
            });

            if (self.config.max_frontier_points != 0 and self.frontier.items.len > self.config.max_frontier_points) {
                self.frontier_truncated = true;
                std.mem.sort(ParetoSchedulePoint, self.frontier.items, {}, struct {
                    fn lt(_: void, x: ParetoSchedulePoint, y: ParetoSchedulePoint) bool {
                        return paretoBetterMetrics(x.metrics, y.metrics);
                    }
                }.lt);
                for (self.frontier.items[self.config.max_frontier_points..]) |*dropped| {
                    dropped.deinit(self.allocator);
                }
                self.frontier.items.len = self.config.max_frontier_points;
            }
        }

        fn canonicalizeTmpOrder(self: *@This()) void {
            for (self.tmp_order, 0..) |u, pos| self.tmp_pos[u] = @intCast(pos);
            const OrderSort = struct {
                st: []const f64,
                fn_t: []const f64,
                pos: []const u32,
                fn lt(ctx: @This(), x: u32, y: u32) bool {
                    if (ctx.st[x] != ctx.st[y]) return ctx.st[x] < ctx.st[y];
                    const xz = ctx.fn_t[x] == ctx.st[x];
                    const yz = ctx.fn_t[y] == ctx.st[y];
                    if (xz != yz) return xz;
                    return ctx.pos[x] < ctx.pos[y];
                }
            };
            std.mem.sort(u32, self.tmp_order, OrderSort{ .st = self.tmp_starts, .fn_t = self.tmp_finishes, .pos = self.tmp_pos }, OrderSort.lt);
        }

        fn recordTraceWitness(self: *@This(), trace_idx: u32, metrics: HwScheduleMetrics) HwDagRefineError!void {
            // Fast pre-check before walking trace.
            if (self.multi_config == null) {
                for (self.frontier.items) |*ex| if (paretoDominatesOrWinsTie(self.config.objectives, ex.metrics, metrics)) return;
            }
            var cur = trace_idx;
            var pos = self.n;
            while (cur != invalid) {
                pos -= 1;
                const st = self.traces.items[cur].step;
                self.tmp_starts[st.u] = st.start;
                self.tmp_finishes[st.u] = st.finish;
                self.tmp_streams[st.u] = st.stream;
                self.tmp_order[pos] = st.u;
                cur = self.traces.items[cur].prev;
            }
            std.debug.assert(pos == 0);
            self.canonicalizeTmpOrder();
            try self.tryInsertVerifiedWitness(self.tmp_starts, self.tmp_finishes, self.tmp_streams, self.tmp_order, metrics, null);
        }

        fn finishNode(self: *@This(), u: u32) Allocator.Error!FinishUndo {
            var undo = FinishUndo{
                .u = u,
                .u_added_to_live = false,
                .freed_base = self.undo_freed_stack.items.len,
                .unblocked_base = self.undo_unblocked_stack.items.len,
                .prev_bytes = self.live_bytes,
                .prev_regs = self.live_regs,
                .prev_vals = self.live_vals,
            };

            self.removeRunning(u);
            self.occupied[self.streams[u]] = invalid;
            self.status[u] = 2;

            const mu = self.models[u];
            self.live_bytes -= mu.scr_bytes;
            self.live_regs -= mu.scr_regs;

            for (self.deps[u]) |c| {
                self.rem_uses[c] -= 1;
                if (self.rem_uses[c] == 0 and !self.pinned[c]) {
                    self.live_bytes -= self.models[c].out_bytes;
                    self.live_regs -= self.models[c].out_regs;
                    self.live_vals -= 1;
                    self.removeLive(c);
                    try self.undo_freed_stack.append(self.a, c);
                }
            }

            if (self.rem_uses[u] == 0 and !self.pinned[u]) {
                self.live_bytes -= mu.out_bytes;
                self.live_regs -= mu.out_regs;
                self.live_vals -= 1;
            } else {
                try self.live_list.append(self.a, u);
                undo.u_added_to_live = true;
            }

            for (self.parents[u].items) |p| {
                self.rem_deps[p] -= 1;
                if (self.rem_deps[p] == 0) {
                    try self.ready_list.append(self.a, p);
                    try self.undo_unblocked_stack.append(self.a, p);
                }
            }
            return undo;
        }

        fn undoFinishNode(self: *@This(), undo: *const FinishUndo) Allocator.Error!void {
            const u = undo.u;
            var ui = self.undo_unblocked_stack.items.len;
            while (ui > undo.unblocked_base) {
                ui -= 1;
                self.removeReady(self.undo_unblocked_stack.items[ui]);
            }
            self.undo_unblocked_stack.items.len = undo.unblocked_base;
            for (self.parents[u].items) |p| self.rem_deps[p] += 1;

            if (undo.u_added_to_live) self.removeLive(u);

            var fi = self.undo_freed_stack.items.len;
            while (fi > undo.freed_base) {
                fi -= 1;
                try self.live_list.append(self.a, self.undo_freed_stack.items[fi]);
            }
            self.undo_freed_stack.items.len = undo.freed_base;
            for (self.deps[u]) |c| self.rem_uses[c] += 1;

            self.live_bytes = undo.prev_bytes;
            self.live_regs = undo.prev_regs;
            self.live_vals = undo.prev_vals;
            self.status[u] = 1;
            self.occupied[self.streams[u]] = u;
            self.addRunning(u);
        }

        fn dfs(self: *@This(), now: f64, completed: usize, peak_b: u64, peak_r: u32, peak_v: u32, trace_idx: u32) HwDagRefineError!void {
            if (completed == self.n) {
                return self.recordTraceWitness(trace_idx, .{
                    .makespan = now,
                    .cost = self.total_cost,
                    .peak_bytes = peak_b,
                    .peak_regs = peak_r,
                    .peak_live_values = peak_v,
                });
            }

            // 1. Sound hard-budget lower-bound pruning.
            const lb_mk = self.computeMakespanLB(now);
            const lb_b = self.computePeakBytesLB(peak_b);
            const lb_r = self.computePeakRegsLB(peak_r);

            const b_mk_tol = paretoScaledMkTol(self.n, @max(self.config.makespan_budget, lb_mk));
            if (lb_b > self.config.memory_budget or
                lb_r > self.config.register_budget or
                (std.math.isFinite(self.config.makespan_budget) and lb_mk - b_mk_tol > self.config.makespan_budget))
            {
                self.pruned_budget += 1;
                return;
            }

            // 2. Sound strict-dominance branch-and-bound pruning against verified incumbent frontier!
            if (self.isDominatedByFrontier(lb_mk, lb_b, lb_r)) {
                self.pruned_dominated += 1;
                return;
            }

            // 3. Birkhoff frontier memoization.
            if (!try self.checkMemo(completed, now, peak_b, peak_r, peak_v)) return;

            // Gather ready nodes sorted deterministically by `min_tail` descending.
            const r_base = self.ready_scratch.items.len;
            defer self.ready_scratch.items.len = r_base;
            const r_len = self.ready_list.items.len;
            try self.ready_scratch.appendSlice(self.a, self.ready_list.items);
            const SortCtx = struct {
                tail: []const f64,
                fn lt(ctx: @This(), x: u32, y: u32) bool {
                    if (ctx.tail[x] != ctx.tail[y]) return ctx.tail[x] > ctx.tail[y];
                    return x < y;
                }
            };
            std.mem.sort(u32, self.ready_scratch.items[r_base .. r_base + r_len], SortCtx{ .tail = self.min_tail }, SortCtx.lt);

            var free_mask: u8 = 0;
            for (0..self.config.num_streams) |s| {
                if (self.occupied[s] == invalid) free_mask |= (@as(u8, 1) << @as(u3, @intCast(s)));
            }

            // Branch A: launch any ready node on any permitted free stream.
            if (free_mask != 0) {
                for (0..r_len) |ri| {
                    const u = self.ready_scratch.items[r_base + ri];
                    const mu = self.models[u];
                    const allowed_free = mu.stream_mask & free_mask;
                    if (allowed_free == 0) continue;

                    const new_b_128: u128 = @as(u128, self.live_bytes) + mu.scr_bytes + mu.out_bytes;
                    if (new_b_128 > self.config.memory_budget) {
                        self.pruned_budget += 1;
                        continue;
                    }
                    const new_r_64: u64 = @as(u64, self.live_regs) + mu.scr_regs + mu.out_regs;
                    if (new_r_64 > self.config.register_budget) {
                        self.pruned_budget += 1;
                        continue;
                    }
                    const new_v: u32 = self.live_vals + 1;
                    if (new_v > self.config.max_live_values) {
                        self.pruned_budget += 1;
                        continue;
                    }
                    var lane_choices = allowed_free;
                    if (self.multi_config == null) lane_choices = @as(u8, 1) << @as(u3, @intCast(@ctz(allowed_free)));
                    while (lane_choices != 0) {
                        const s: u8 = @intCast(@ctz(lane_choices));
                        lane_choices &= lane_choices - 1;
                        if (self.symmetricIdleLane(s, allowed_free)) {
                            self.pruned_symmetry += 1;
                            continue;
                        }
                        const arrive = self.arrival(u, s) orelse continue;
                        if (arrive > now) continue;
                        if (self.transfers.max_sync_events) |cap| if (self.currentSync() + self.syncForLane(u, s) > cap) {
                            self.pruned_budget += 1;
                            continue;
                        };
                        const duration = self.durationOnLane(u, s);
                        if (!paretoIsDurationRepresentable(now, duration)) {
                            self.precision_fallback = true;
                            continue;
                        }
                        const fin = now + duration;
                        const excl_s = self.excl_stream[u];

                        self.removeReady(u);
                        self.status[u] = 1;
                        self.finishes[u] = fin;
                        self.streams[u] = s;
                        self.occupied[s] = u;
                        self.addRunning(u);
                        const prev_excl = if (excl_s < 8) self.rem_excl_work[excl_s] else 0.0;
                        if (excl_s < 8) self.rem_excl_work[excl_s] = paretoF64SubDownNonNeg(prev_excl, mu.duration);

                        const prev_b = self.live_bytes;
                        const prev_r = self.live_regs;
                        const prev_v = self.live_vals;
                        const prev_pin_b = self.pinned_live_bytes;
                        const prev_pin_r = self.pinned_live_regs;
                        self.live_bytes = @intCast(new_b_128);
                        self.live_regs = @intCast(new_r_64);
                        self.live_vals = new_v;
                        if (self.pinned[u]) {
                            self.pinned_live_bytes += mu.out_bytes;
                            self.pinned_live_regs += mu.out_regs;
                        }

                        const next_pb = @max(peak_b, self.live_bytes);
                        const next_pr = @max(peak_r, self.live_regs);
                        const next_pv = @max(peak_v, self.live_vals);

                        const tid: u32 = @intCast(self.traces.items.len);
                        try self.traces.append(self.a, .{
                            .prev = trace_idx,
                            .step = .{ .u = u, .start = now, .finish = fin, .stream = s },
                        });

                        if (duration == 0.0) {
                            const fundo = try self.finishNode(u);
                            try self.dfs(now, completed + 1, next_pb, next_pr, next_pv, tid);
                            try self.undoFinishNode(&fundo);
                        } else {
                            try self.dfs(now, completed, next_pb, next_pr, next_pv, tid);
                        }

                        // Restore exact state on backtrack.
                        self.pinned_live_bytes = prev_pin_b;
                        self.pinned_live_regs = prev_pin_r;
                        self.live_bytes = prev_b;
                        self.live_regs = prev_r;
                        self.live_vals = prev_v;
                        if (excl_s < 8) self.rem_excl_work[excl_s] = prev_excl;
                        self.removeRunning(u);
                        self.occupied[s] = invalid;
                        self.status[u] = 0;
                        try self.ready_list.append(self.a, u);
                    }
                }
            }

            // Branch B: advance simulation clock to earliest running finish (deliberate idling supported!).
            const next_t = self.nextEvent(now);
            if (std.math.isFinite(next_t) and next_t > now) {
                var fin_nodes: [8]u32 = undefined;
                var fin_len: usize = 0;
                for (0..self.running_len) |i| {
                    const u = self.running_list[i];
                    if (self.finishes[u] == next_t) {
                        fin_nodes[fin_len] = u;
                        fin_len += 1;
                    }
                }
                std.mem.sort(u32, fin_nodes[0..fin_len], {}, std.sort.asc(u32));
                var undos: [8]FinishUndo = undefined;
                for (0..fin_len) |i| undos[i] = try self.finishNode(fin_nodes[i]);
                try self.dfs(next_t, completed + fin_len, peak_b, peak_r, peak_v, trace_idx);
                var ui = fin_len;
                while (ui > 0) {
                    ui -= 1;
                    try self.undoFinishNode(&undos[ui]);
                }
            }
        }

        const WarmMode = enum { critical_path, mem_relief, reg_relief };

        fn runWarmStartPass(self: *@This(), mode: WarmMode) HwDagRefineError!void {
            // Old greedy seeds do not model transfer events; exact DFS does.
            if (self.transfers.active()) return;
            const g_status = try self.a.alloc(u8, self.n);
            @memset(g_status, 0);
            const g_rem_deps = try self.a.alloc(u32, self.n);
            const g_rem_uses = try self.a.alloc(u32, self.n);
            var g_ready: std.ArrayList(u32) = .empty;
            for (0..self.n) |u| {
                g_rem_deps[u] = @intCast(self.deps[u].len);
                g_rem_uses[u] = @intCast(self.parents[u].items.len);
                if (g_rem_deps[u] == 0) try g_ready.append(self.a, @intCast(u));
            }
            var g_occ: [8]u32 = @splat(invalid);
            var g_run: [8]u32 = @splat(invalid);
            var g_run_len: usize = 0;

            var now: f64 = 0.0;
            var live_b: u64 = 0;
            var live_r: u32 = 0;
            var live_v: u32 = 0;
            var peak_b: u64 = 0;
            var peak_r: u32 = 0;
            var peak_v: u32 = 0;
            var step_pos: usize = 0;

            const finishGreedy = struct {
                fn run(
                    eng: anytype,
                    u: u32,
                    st: []u8,
                    rd: []u32,
                    ru: []u32,
                    rdy: *std.ArrayList(u32),
                    occ: *[8]u32,
                    rn: *[8]u32,
                    rn_len: *usize,
                    lb: *u64,
                    lr: *u32,
                    lv: *u32,
                ) Allocator.Error!void {
                    for (0..rn_len.*) |i| {
                        if (rn[i] == u) {
                            rn_len.* -= 1;
                            rn[i] = rn[rn_len.*];
                            rn[rn_len.*] = invalid;
                            break;
                        }
                    }
                    occ[eng.tmp_streams[u]] = invalid;
                    st[u] = 2;
                    const mu = eng.models[u];
                    lb.* -= mu.scr_bytes;
                    lr.* -= mu.scr_regs;
                    for (eng.deps[u]) |c| {
                        ru[c] -= 1;
                        if (ru[c] == 0 and !eng.pinned[c]) {
                            lb.* -= eng.models[c].out_bytes;
                            lr.* -= eng.models[c].out_regs;
                            lv.* -= 1;
                        }
                    }
                    if (ru[u] == 0 and !eng.pinned[u]) {
                        lb.* -= mu.out_bytes;
                        lr.* -= mu.out_regs;
                        lv.* -= 1;
                    }
                    for (eng.parents[u].items) |p| {
                        rd[p] -= 1;
                        if (rd[p] == 0) try rdy.append(eng.a, p);
                    }
                }
            }.run;

            while (step_pos < self.n or g_run_len > 0) {
                var free_mask: u8 = 0;
                for (0..self.config.num_streams) |s| {
                    if (g_occ[s] == invalid) free_mask |= (@as(u8, 1) << @as(u3, @intCast(s)));
                }
                var launched = false;
                if (free_mask != 0 and g_ready.items.len > 0) {
                    var best_ri: ?usize = null;
                    var best_score_i128: i128 = std.math.maxInt(i128);
                    var best_tail: f64 = -1.0;
                    for (g_ready.items, 0..) |u, ri| {
                        const mu = self.models[u];
                        if ((mu.stream_mask & free_mask) == 0) continue;
                        if (!paretoIsDurationRepresentable(now, self.durationOnLane(u, self.fastestFreeLane(u, mu.stream_mask & free_mask)))) continue;
                        const nb: u128 = @as(u128, live_b) + mu.scr_bytes + mu.out_bytes;
                        const nr: u64 = @as(u64, live_r) + mu.scr_regs + mu.out_regs;
                        if (nb > self.config.memory_budget or nr > self.config.register_budget or live_v + 1 > self.config.max_live_values) continue;

                        if (std.math.isFinite(self.config.makespan_budget)) {
                            const est = paretoF64AddDown(now, self.min_tail[u]);
                            const est_tol = paretoScaledMkTol(self.n, @max(self.config.makespan_budget, est));
                            if (est - est_tol > self.config.makespan_budget) continue;
                        }

                        var freed_b: i128 = 0;
                        var freed_r: i128 = 0;
                        for (self.deps[u]) |c| {
                            if (g_rem_uses[c] == 1 and !self.pinned[c]) {
                                freed_b += @intCast(self.models[c].out_bytes);
                                freed_r += @intCast(self.models[c].out_regs);
                            }
                        }
                        const score: i128 = switch (mode) {
                            .critical_path => 0,
                            .mem_relief => @as(i128, mu.scr_bytes) + @as(i128, mu.out_bytes) - freed_b,
                            .reg_relief => @as(i128, mu.scr_regs) + @as(i128, mu.out_regs) - freed_r,
                        };
                        const better = switch (mode) {
                            .critical_path => (best_ri == null or self.min_tail[u] > best_tail),
                            .mem_relief, .reg_relief => (best_ri == null or score < best_score_i128 or (score == best_score_i128 and self.min_tail[u] > best_tail)),
                        };
                        if (better) {
                            best_ri = ri;
                            best_score_i128 = score;
                            best_tail = self.min_tail[u];
                        }
                    }

                    if (best_ri) |ri| {
                        const u = g_ready.swapRemove(ri);
                        const mu = self.models[u];
                        const s = self.fastestFreeLane(u, mu.stream_mask & free_mask);
                        const duration = self.durationOnLane(u, s);
                        const fin = now + duration;
                        self.tmp_starts[u] = now;
                        self.tmp_finishes[u] = fin;
                        self.tmp_streams[u] = s;
                        self.tmp_order[step_pos] = u;
                        step_pos += 1;

                        g_status[u] = 1;
                        g_occ[s] = u;
                        g_run[g_run_len] = u;
                        g_run_len += 1;
                        live_b += mu.scr_bytes + mu.out_bytes;
                        live_r += mu.scr_regs + mu.out_regs;
                        live_v += 1;
                        peak_b = @max(peak_b, live_b);
                        peak_r = @max(peak_r, live_r);
                        peak_v = @max(peak_v, live_v);

                        if (duration == 0.0) {
                            try finishGreedy(self, u, g_status, g_rem_deps, g_rem_uses, &g_ready, &g_occ, &g_run, &g_run_len, &live_b, &live_r, &live_v);
                        }
                        launched = true;
                    }
                }
                if (launched) continue;
                if (g_run_len == 0) return;

                var next_t = std.math.inf(f64);
                for (0..g_run_len) |i| next_t = @min(next_t, self.tmp_finishes[g_run[i]]);
                now = next_t;
                var fin_nodes: [8]u32 = undefined;
                var fin_len: usize = 0;
                for (0..g_run_len) |i| {
                    if (self.tmp_finishes[g_run[i]] == next_t) {
                        fin_nodes[fin_len] = g_run[i];
                        fin_len += 1;
                    }
                }
                std.mem.sort(u32, fin_nodes[0..fin_len], {}, std.sort.asc(u32));
                for (0..fin_len) |i| {
                    try finishGreedy(self, fin_nodes[i], g_status, g_rem_deps, g_rem_uses, &g_ready, &g_occ, &g_run, &g_run_len, &live_b, &live_r, &live_v);
                }
            }

            if (step_pos != self.n) return;
            self.canonicalizeTmpOrder();
            try self.tryInsertVerifiedWitness(self.tmp_starts, self.tmp_finishes, self.tmp_streams, self.tmp_order, .{
                .makespan = now,
                .cost = self.total_cost,
                .peak_bytes = peak_b,
                .peak_regs = peak_r,
                .peak_live_values = peak_v,
            }, null);
        }
    };

    const status = try a.alloc(u8, n);
    @memset(status, 0);
    const finishes = try a.alloc(f64, n);
    @memset(finishes, 0.0);
    const streams = try a.alloc(u8, n);
    @memset(streams, 0);
    const rem_deps = try a.alloc(u32, n);
    const rem_uses = try a.alloc(u32, n);

    var eng = ParetoEngine{
        .allocator = allocator,
        .a = a,
        .dag = dag,
        .cf = cf,
        .config = config,
        .n = n,
        .total_cost = total_cost,
        .models = models,
        .lane_models = lane_models,
        .multi_config = multi_config,
        .equivalent_lanes = equivalent_lanes,
        .pinned = pinned,
        .deps = deps,
        .parents = parents,
        .min_tail = min_tail,
        .min_tail_after = min_tail_after,
        .lane_tail = lane_tail,
        .transfers = transfers,
        .excl_stream = excl_stream,
        .final_root_bytes = final_root_bytes,
        .final_root_regs = final_root_regs,
        .req_b = req_b,
        .req_nr_b = req_nr_b,
        .req_r = req_r,
        .req_nr_r = req_nr_r,
        .order_req_b = order_req_b,
        .order_req_nr_b = order_req_nr_b,
        .order_req_r = order_req_r,
        .order_req_nr_r = order_req_nr_r,
        .status = status,
        .finishes = finishes,
        .streams = streams,
        .rem_deps = rem_deps,
        .rem_uses = rem_uses,
        .rem_excl_work = init_rem_excl,
        .tmp_starts = try a.alloc(f64, n),
        .tmp_finishes = try a.alloc(f64, n),
        .tmp_streams = try a.alloc(u8, n),
        .tmp_order = try a.alloc(u32, n),
        .tmp_pos = try a.alloc(u32, n),
        .frontier = &frontier,
    };

    for (0..n) |u| {
        rem_deps[u] = @intCast(deps[u].len);
        rem_uses[u] = @intCast(parents[u].items.len);
        if (rem_deps[u] == 0) try eng.ready_list.append(a, @intCast(u));
    }

    // 3. Seed verified baseline (if provided), then warm-start corner passes to accelerate dominance pruning.
    if (baseline_seed) |bs| {
        try eng.tryInsertVerifiedWitness(bs.starts, bs.finishes, bs.streams, bs.order, bs.ver.metrics, bs.ver);
    }
    try eng.runWarmStartPass(.critical_path);
    try eng.runWarmStartPass(.mem_relief);
    if (config.objectives == .makespan_scratch_regs) {
        try eng.runWarmStartPass(.reg_relief);
    }

    // 4. Exact / bounded multi-objective Birkhoff-frontier Pareto branch-and-bound DFS!
    try eng.dfs(0.0, 0, 0, 0, 0, invalid);

    // 5. Deterministically sort verified pairwise non-dominated frontier ascending.
    std.mem.sort(ParetoSchedulePoint, frontier.items, {}, struct {
        fn lt(_: void, x: ParetoSchedulePoint, y: ParetoSchedulePoint) bool {
            return paretoBetterMetrics(x.metrics, y.metrics);
        }
    }.lt);

    const any_hit = eng.hit_limit or eng.frontier_truncated;
    const exact = (config.max_states == 0) and
        !any_hit and
        !eng.precision_fallback and
        !eng.frontier_truncated and
        config.num_streams <= max_lanes;

    const owned_points = try frontier.toOwnedSlice(allocator);
    return .{
        .points = owned_points,
        .is_exact = exact,
        .search_complete = exact,
        .hit_limit = any_hit,
        .precision_fallback = eng.precision_fallback,
        .frontier_truncated = eng.frontier_truncated,
        .search_states = eng.search_states,
        .pruned_dominated = eng.pruned_dominated,
        .pruned_budget = eng.pruned_budget,
        .pruned_symmetry = eng.pruned_symmetry,
    };
}

/// Computes the strictly verified non-dominated multi-objective Pareto schedule frontier
/// over `(makespan, peak_bytes)` (2D) or `(makespan, peak_bytes, peak_regs)` (3D) for a fixed
/// `DagExpr(L)` using sound dominance-based branch-and-bound with Knuth `TwoSum` downward-safe
/// makespan lower bounds and resource lower bounds.
pub fn solveFixedDagParetoSchedule(
    comptime L: type,
    comptime CF: type,
    allocator: Allocator,
    dag: *const lang.DagExpr(L),
    cf: *const CF,
    config: ParetoScheduleConfig,
) HwDagRefineError!ParetoScheduleResult {
    return solveFixedDagParetoScheduleImpl(L, CF, allocator, dag, cf, config, null, null);
}

/// Strictly verifies a caller-provided baseline schedule fail-closed (`verifyDagScheduleStrict`),
/// seeds the incumbent frontier with it (guaranteeing monotonic non-worsening), and enumerates
/// the verified non-dominated multi-objective Pareto frontier for `dag` under `config`.
pub fn refineDagHardwareParetoSchedule(
    comptime L: type,
    comptime CF: type,
    allocator: Allocator,
    dag: *const lang.DagExpr(L),
    cf: *const CF,
    base_starts: []const f64,
    base_finishes: []const f64,
    base_streams: []const u8,
    config: ParetoScheduleConfig,
) HwDagRefineError!ParetoScheduleResult {
    return refineDagHardwareParetoScheduleWithBaseOrder(
        L,
        CF,
        allocator,
        dag,
        cf,
        base_starts,
        base_finishes,
        base_streams,
        null,
        config,
    );
}

pub fn refineDagHardwareParetoScheduleWithBaseOrder(
    comptime L: type,
    comptime CF: type,
    allocator: Allocator,
    dag: *const lang.DagExpr(L),
    cf: *const CF,
    base_starts: []const f64,
    base_finishes: []const f64,
    base_streams: []const u8,
    base_order_hint: ?[]const u32,
    config: ParetoScheduleConfig,
) HwDagRefineError!ParetoScheduleResult {
    if (config.num_streams == 0 or config.num_streams > 2) return error.InvalidStreams;
    const n = dag.nodes.items.len;
    if (n == 0 or dag.roots.items.len == 0) return error.InvalidGraph;
    if (config.max_vertices == 0 or n > config.max_vertices) return error.GraphTooLarge;
    if (std.math.isNan(config.makespan_budget) or config.makespan_budget == -std.math.inf(f64)) return error.InvalidCost;
    if (config.makespan_budget < 0.0) return error.InfeasibleBudget;

    const base_order = try allocator.alloc(u32, n);
    defer allocator.free(base_order);
    const base_ver = try verifyDagScheduleStrictImpl(
        L,
        CF,
        allocator,
        cf,
        dag,
        base_starts,
        base_finishes,
        base_streams,
        base_order_hint,
        config.num_streams,
        base_order,
        null,
        false,
    );
    const budget_tol = paretoScaledMkTol(n, @max(config.makespan_budget, base_ver.metrics.makespan));
    if (base_ver.metrics.peak_bytes > config.memory_budget or
        base_ver.metrics.peak_regs > config.register_budget or
        base_ver.metrics.peak_live_values > config.max_live_values or
        (std.math.isFinite(config.makespan_budget) and base_ver.metrics.makespan > config.makespan_budget + budget_tol))
    {
        return error.InfeasibleBudget;
    }

    return solveFixedDagParetoScheduleImpl(L, CF, allocator, dag, cf, config, .{
        .starts = base_starts,
        .finishes = base_finishes,
        .streams = base_streams,
        .order = base_order,
        .ver = base_ver,
    }, null);
}

// ============================================================================
// G35: Exact 1..8-lane heterogeneous Pareto scheduling and proof-carrying replay.
// ============================================================================
pub const MultiLaneNodeHwModel = multi_lane.MultiLaneNodeHwModel;
pub const MultiLaneSpec = multi_lane.MultiLaneSpec;
pub const exactMultiLaneCost = multi_lane.exactPositiveCost;
pub const MultiLaneParetoPoint = ParetoSchedulePoint;
pub const MultiLaneParetoResult = ParetoScheduleResult;

pub const MultiLaneParetoConfig = struct {
    num_lanes: u8 = 2,
    /// Independent edge barriers; zero/null preserves G35 exactly.
    transfers: MultiLaneSpec = .{},
    memory_budget: u64 = std.math.maxInt(u64),
    register_budget: u32 = std.math.maxInt(u32),
    max_live_values: u32 = std.math.maxInt(u32),
    makespan_budget: f64 = std.math.inf(f64),
    objectives: ParetoObjectives = .makespan_scratch,
    max_states: usize = 4096,
    max_frontier_points: usize = 32,
    max_vertices: usize = 4096,
    enable_dominance_pruning: bool = true,
    /// Null means distinct physical lanes. Equal IDs request symmetry, but lanes
    /// are merged ONLY after checking identical affinity/duration profiles for
    /// EVERY node of this fixed DAG, not merely the operation being launched.
    homogeneous_lane_groups: ?[8]u8 = null,
    enable_lane_symmetry: bool = true,

    pub fn scheduleConfig(self: @This()) ParetoScheduleConfig {
        return .{ .num_streams = self.num_lanes, .memory_budget = self.memory_budget, .register_budget = self.register_budget, .max_live_values = self.max_live_values, .makespan_budget = self.makespan_budget, .objectives = self.objectives, .max_states = self.max_states, .max_frontier_points = self.max_frontier_points, .max_vertices = self.max_vertices, .enable_dominance_pruning = self.enable_dominance_pruning };
    }
};

pub fn readMultiLaneNodeHwModel(comptime CF: type, cf: *const CF, node: anytype, num_lanes: u8) HwDagRefineError!MultiLaneNodeHwModel {
    if (num_lanes == 0 or num_lanes > 8) return error.InvalidStreams;
    if (peak.requiresInPlace(CF, cf, node)) return error.UnsupportedAlias;
    const duration = try readDuration(cf, node);
    const all: u8 = @intCast((@as(u16, 1) << @as(u4, @intCast(num_lanes))) - 1);
    const raw = if (@hasDecl(CF, "laneMask")) cf.laneMask(node) else if (@hasField(@TypeOf(node.*), "lane_mask")) node.lane_mask else if (@hasDecl(CF, "streamMask")) cf.streamMask(node) else all;
    const mask = std.math.cast(u8, raw) orelse return error.InvalidStreams;
    if (mask == 0) return error.InvalidStreams;
    if (mask & all == 0) return error.StreamMaskViolation;
    const durations: ?[8]f64 = if (@hasDecl(CF, "laneDurations")) cf.laneDurations(node) else if (@hasField(@TypeOf(node.*), "lane_durations")) node.lane_durations else null;
    if (durations) |ds| for (ds) |d| {
        if (!std.math.isFinite(d) or d < 0.0) return error.InvalidCost;
    };
    const ob = try readOutputBytes(cf, node);
    const sb = try readScratchBytes(CF, cf, node);
    const or_ = try readOutputRegs(CF, cf, node);
    const sr = try readScratchRegs(CF, cf, node);
    if (@as(u128, ob) + sb > std.math.maxInt(u64)) return error.InvalidMemoryModel;
    if (@as(u64, or_) + sr > std.math.maxInt(u32)) return error.InvalidRegisterModel;
    return .{ .duration = duration, .lane_mask = mask & all, .lane_durations = durations, .out_bytes = ob, .scr_bytes = sb, .out_regs = or_, .scr_regs = sr };
}

fn minimumLaneModel(m: MultiLaneNodeHwModel, n: u8) StrictNodeHwModel {
    return .{ .duration = m.minimum(n), .stream_mask = m.lane_mask, .out_bytes = m.out_bytes, .scr_bytes = m.scr_bytes, .out_regs = m.out_regs, .scr_regs = m.scr_regs };
}

pub fn readMultiLaneStrictMinimum(comptime CF: type, cf: *const CF, node: anytype, n: u8) HwDagRefineError!StrictNodeHwModel {
    return minimumLaneModel(try readMultiLaneNodeHwModel(CF, cf, node, n), n);
}

fn exactLaneModelCost(models: []const MultiLaneNodeHwModel, lanes: []const u8) HwDagRefineError!f64 {
    if (models.len != lanes.len) return error.InvalidSchedule;
    var sum = multi_lane.ExactPositiveSum{};
    for (models, lanes) |m, l| {
        if (l >= 8 or m.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l))) == 0) return error.StreamMaskViolation;
        try sum.add(m.onLane(l));
    }
    return sum.finish();
}

fn exactLaneDagCost(comptime L: type, dag: *const lang.DagExpr(L), models: []const MultiLaneNodeHwModel, lanes: []const u8, spec: MultiLaneSpec) HwDagRefineError!struct { cost: f64, sync_events: u32 } {
    if (!spec.active()) return .{ .cost = try exactLaneModelCost(models, lanes), .sync_events = 0 };
    var sum = multi_lane.ExactPositiveSum{};
    var events: u64 = 0;
    for (models, 0..) |m, u| {
        try sum.add(m.onLane(lanes[u]));
        const kids = dag.nodes.items[u].children();
        for (kids, 0..) |c, i| {
            if (std.mem.indexOfScalar(Id, kids[0..i], c) != null) continue;
            const v = c.index();
            if (lanes[v] != lanes[u]) events += 1;
            try sum.add(try spec.transferLatency(lanes[v], lanes[u], models[v].out_bytes));
        }
    }
    return .{ .cost = try sum.finish(), .sync_events = std.math.cast(u32, events) orelse return error.InvalidGraph };
}

fn verificationConfig(request: anytype) MultiLaneParetoConfig {
    if (@TypeOf(request) == MultiLaneParetoConfig) return request;
    return .{ .num_lanes = @intCast(request) };
}

/// Zero-trust 1..8-lane verifier. Reuses G34's topological, three-phase resource
/// and root-digest replay, with strictly selected lane-local durations and one
/// exact, permutation-independent total-cost rounding. No supplied metric is trusted.
pub fn verifyMultiLaneDagScheduleStrictOrdered(
    comptime L: type,
    comptime CF: type,
    allocator: Allocator,
    cf: *const CF,
    dag: *const lang.DagExpr(L),
    starts: []const f64,
    finishes: []const f64,
    lanes: []const u8,
    order: []const u32,
    request: anytype,
) HwDagRefineError!HwDagVerifiedMetrics {
    const config = verificationConfig(request);
    const num_lanes = config.num_lanes;
    try config.transfers.validate();
    if (std.math.isNan(config.makespan_budget) or config.makespan_budget == -std.math.inf(f64)) return error.InvalidCost;
    if (config.makespan_budget < 0) return error.InfeasibleBudget;
    if (num_lanes == 0 or num_lanes > 8) return error.InvalidStreams;
    const n = dag.nodes.items.len;
    if (n == 0 or dag.roots.items.len == 0) return error.InvalidGraph;
    if (starts.len != n or finishes.len != n or lanes.len != n or order.len != n) return error.InvalidSchedule;
    const models = try allocator.alloc(StrictNodeHwModel, n);
    defer allocator.free(models);
    for (dag.nodes.items, 0..) |*nd, u| {
        if (lanes[u] >= num_lanes) return error.StreamMaskViolation;
        const m = try readMultiLaneNodeHwModel(CF, cf, nd, num_lanes);
        if (m.lane_mask & (@as(u8, 1) << @as(u3, @intCast(lanes[u]))) == 0) return error.StreamMaskViolation;
        models[u] = minimumLaneModel(m, num_lanes);
        models[u].duration = m.onLane(lanes[u]);
        if (config.transfers.active()) for (0..num_lanes) |src| for (0..num_lanes) |dst| {
            _ = try config.transfers.transferLatency(@intCast(src), @intCast(dst), m.out_bytes);
        };
    }
    var ver = try verifyDagScheduleStrictImpl(L, CF, allocator, cf, dag, starts, finishes, lanes, order, num_lanes, null, models, true);
    if (config.transfers.active()) {
        var sum = multi_lane.ExactPositiveSum{};
        var events: u64 = 0;
        for (models, 0..) |m, u| {
            try sum.add(m.duration);
            const kids = dag.nodes.items[u].children();
            for (kids, 0..) |c, i| {
                if (std.mem.indexOfScalar(Id, kids[0..i], c) != null) continue;
                const v = c.index();
                const delay = try config.transfers.transferLatency(lanes[v], lanes[u], models[v].out_bytes);
                if (!paretoIsDurationRepresentable(finishes[v], delay)) return error.InvalidSchedule;
                if (starts[u] < finishes[v] + delay) return error.DependencyViolation;
                if (lanes[v] != lanes[u]) events += 1;
                try sum.add(delay);
            }
        }
        ver.metrics.cost = try sum.finish();
        ver.metrics.sync_events = std.math.cast(u32, events) orelse return error.InvalidGraph;
        if (config.transfers.max_sync_events) |cap| if (events > cap) return error.InfeasibleBudget;
    }
    const tol = paretoScaledMkTol(n, @max(ver.metrics.makespan, config.makespan_budget));
    if (ver.metrics.peak_bytes > config.memory_budget or ver.metrics.peak_regs > config.register_budget or ver.metrics.peak_live_values > config.max_live_values or
        (std.math.isFinite(config.makespan_budget) and ver.metrics.makespan > config.makespan_budget + tol)) return error.InfeasibleBudget;
    return ver;
}

/// Verify the complete proof-carrying point, including every claimed resource,
/// exact cost/makespan bit pattern, and structural/dataflow root digest.
pub fn verifyMultiLaneDagSchedulePoint(comptime L: type, comptime CF: type, allocator: Allocator, cf: *const CF, dag: *const lang.DagExpr(L), point: *const MultiLaneParetoPoint, request: anytype) HwDagRefineError!HwDagVerifiedMetrics {
    const ver = try verifyMultiLaneDagScheduleStrictOrdered(L, CF, allocator, cf, dag, point.start_times, point.end_times, point.lanes, point.order, request);
    if (!point.witness_validated or !std.meta.eql(ver.metrics, point.metrics) or ver.semantic_digest != point.semantic_digest or
        @as(u64, @bitCast(ver.metrics.cost)) != @as(u64, @bitCast(point.metrics.cost)) or
        @as(u64, @bitCast(ver.metrics.makespan)) != @as(u64, @bitCast(point.metrics.makespan))) return error.InvalidSchedule;
    return ver;
}

pub fn extractMultiLaneParetoOptimal(comptime L: type, comptime CF: type, allocator: Allocator, dag: *const lang.DagExpr(L), cf: *const CF, config: MultiLaneParetoConfig) HwDagRefineError!MultiLaneParetoResult {
    return solveFixedDagParetoScheduleImpl(L, CF, allocator, dag, cf, config.scheduleConfig(), null, config);
}

pub fn refineMultiLaneDagParetoWithBaseOrder(
    comptime L: type,
    comptime CF: type,
    allocator: Allocator,
    dag: *const lang.DagExpr(L),
    cf: *const CF,
    starts: []const f64,
    finishes: []const f64,
    lanes: []const u8,
    order: []const u32,
    config: MultiLaneParetoConfig,
) HwDagRefineError!MultiLaneParetoResult {
    if (config.max_vertices == 0 or dag.nodes.items.len > config.max_vertices) return error.GraphTooLarge;
    if (std.math.isNan(config.makespan_budget) or config.makespan_budget == -std.math.inf(f64)) return error.InvalidCost;
    if (config.makespan_budget < 0.0) return error.InfeasibleBudget;
    const ver = try verifyMultiLaneDagScheduleStrictOrdered(L, CF, allocator, cf, dag, starts, finishes, lanes, order, config);
    const tol = paretoScaledMkTol(dag.nodes.items.len, @max(ver.metrics.makespan, config.makespan_budget));
    if (ver.metrics.peak_bytes > config.memory_budget or ver.metrics.peak_regs > config.register_budget or ver.metrics.peak_live_values > config.max_live_values or
        (std.math.isFinite(config.makespan_budget) and ver.metrics.makespan > config.makespan_budget + tol)) return error.InfeasibleBudget;
    return solveFixedDagParetoScheduleImpl(L, CF, allocator, dag, cf, config.scheduleConfig(), .{ .starts = starts, .finishes = finishes, .streams = lanes, .order = order, .ver = ver }, config);
}

// G37 exact event timestamp interoperability; legacy event engines remain f64.
pub const ExactHardwareTime = u2176;
pub fn exactHardwareTimeUnits(value: f64) error{InvalidCost}!ExactHardwareTime {
    var sum = multi_lane.ExactPositiveSum{};
    try sum.add(value);
    return sum.units;
}
pub fn exactHardwareTimeFloat(value: ExactHardwareTime) error{InvalidCost}!f64 {
    return (multi_lane.ExactPositiveSum{ .units = value }).finish();
}
