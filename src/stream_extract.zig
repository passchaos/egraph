//! Exact event-frontier scheduling under a peak-live-buffer budget.
//! Streams model concurrent non-preemptive execution, not GPU commands. Optional
//! ParallelPool partitions independent prefix choices into deterministic CPU jobs.
//! Deliberate idling is searched; non-delay scheduling is not assumed optimal.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang = @import("language.zig");
const EGraph = @import("egraph.zig").EGraph;
const peak = @import("optimal_extract.zig");
const tw = @import("treewidth.zig");
const ParallelPool = @import("parallel.zig").ParallelPool;
const invalid = std.math.maxInt(u32);
pub const StreamConfig = struct {
    memory_budget: u64 = std.math.maxInt(u64),
    num_streams: usize = 2,
    max_vertices: usize = 4096,
    /// Global accepted memo-label budget, deterministically split across jobs.
    max_states: usize = 200_000,
    max_choice_branches: usize = 100_000,
    allow_in_place: bool = true,
    pool: ?*ParallelPool = null,
};
pub const StreamError = peak.PeakExtractError || error{InvalidStreams};
pub const StreamParetoPoint = struct { makespan: f64, peak_bytes: u64, cost: f64 };
pub const StreamVerification = StreamParetoPoint;
fn duration(cf: anytype, node: anytype) StreamError!f64 {
    const raw = cf.nodeCost(node);
    const value: f64 = switch (@typeInfo(@TypeOf(raw))) {
        .int, .comptime_int => @floatFromInt(raw),
        .float, .comptime_float => @floatCast(raw),
        else => @compileError("stream durations must be scalar"),
    };
    if (std.math.isNan(value) or value < 0) return error.InvalidCost;
    return value;
}
fn output(cf: anytype, node: anytype) StreamError!u64 {
    return peak.toBytes(cf.outputBytes(node));
}
fn scratch(comptime CF: type, cf: *const CF, node: anytype) StreamError!u64 {
    return if (@hasDecl(CF, "scratchBytes")) peak.toBytes(cf.scratchBytes(node)) else 0;
}

/// Independent buffer-identity/reference-count simulator. Starts/finishes/streams
/// and aliases are indexed by DAG node ID; zero-duration starts are ordered by ID.
pub fn verifyStreamSchedule(comptime L: type, comptime CF: type, allocator: Allocator, cf: *const CF, dag: *const lang.DagExpr(L), starts: []const f64, finishes: []const f64, streams: []const u8, aliases: []const ?u32, num_streams: usize) StreamError!StreamVerification {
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
    const bytes = try a.alloc(u64, n);
    const scratches = try a.alloc(u64, n);
    const buffer = try a.alloc(u32, n);
    @memset(buffer, invalid);
    const refs = try a.alloc(u32, n);
    @memset(refs, 0);
    var occupied: [8]u32 = .{invalid} ** 8;
    for (dag.roots.items) |root| {
        if (root.index() >= n) return error.InvalidSchedule;
        roots[root.index()] = true;
    }
    var cost: f64 = 0;
    var makespan: f64 = 0;
    for (dag.nodes.items, 0..) |*node, u| {
        const d = try duration(cf, node);
        if (!std.math.isFinite(d) or !std.math.isFinite(starts[u]) or starts[u] < 0 or finishes[u] != starts[u] + d or streams[u] >= num_streams) return error.InvalidSchedule;
        bytes[u] = try output(cf, node);
        scratches[u] = try scratch(CF, cf, node);
        makespan = @max(makespan, finishes[u]);
        cost += d;
        const children = node.children();
        for (children, 0..) |child, ci| {
            if (child.index() >= n) return error.InvalidSchedule;
            if (std.mem.indexOfScalar(Id, children[0..ci], child) == null) uses[child.index()] += 1;
        }
    }
    const Sim = struct {
        fn finish(u: usize, dag_: *const lang.DagExpr(L), states: []u8, buffers: []u32, counts: []u32, remaining: []u32, pinned: []const bool, active: *[8]u32) void {
            states[u] = 2;
            for (dag_.nodes.items[u].children(), 0..) |child, ci| {
                if (std.mem.indexOfScalar(Id, dag_.nodes.items[u].children()[0..ci], child) != null) continue;
                const v = child.index();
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
    var completed: usize = 0;
    var now: f64 = 0;
    while (completed < n) {
        var progressed = false;
        for (0..n) |u| if (state[u] == 1 and finishes[u] == now) {
            Sim.finish(u, dag, state, buffer, refs, uses, roots, &occupied);
            completed += 1;
            progressed = true;
        };
        for (dag.nodes.items, 0..) |*node, u| {
            if (state[u] != 0 or starts[u] != now) continue;
            if (occupied[streams[u]] != invalid) return error.InvalidSchedule;
            for (node.children()) |child| if (state[child.index()] != 2 or finishes[child.index()] > now or refs[buffer[child.index()]] == 0) return error.InvalidSchedule;
            const hint = try peak.inPlaceInput(CF, cf, node);
            if (aliases[u]) |arg| {
                if (hint == null or hint.? != arg or arg >= node.children().len) return error.InvalidSchedule;
                const input = node.children()[arg].index();
                if (roots[input] or uses[input] != 1 or bytes[input] != bytes[u]) return error.InvalidSchedule;
                buffer[u] = buffer[input];
                refs[buffer[u]] += 1;
            } else {
                if (peak.requiresInPlace(CF, cf, node)) return error.InvalidSchedule;
                buffer[u] = @intCast(u);
                refs[u] += 1;
            }
            state[u] = 1;
            occupied[streams[u]] = @intCast(u);
            var live: u128 = 0;
            for (refs, 0..) |count, i| if (count != 0) {
                live += bytes[i];
            };
            for (0..n) |i| if (state[i] == 1) {
                live += scratches[i];
            };
            peak_bytes = @max(peak_bytes, live);
            if (peak_bytes > std.math.maxInt(u64)) return error.InvalidMemoryModel;
            if (finishes[u] == now) {
                Sim.finish(u, dag, state, buffer, refs, uses, roots, &occupied);
                completed += 1;
            }
            progressed = true;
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
    return .{ .makespan = makespan, .peak_bytes = @intCast(peak_bytes), .cost = cost };
}

pub fn ConcurrentPeakMemoryDagExtractor(comptime L: type, comptime A: type, comptime CF: type) type {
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
            cost: f64,
            makespan: f64,
            peak_bytes: u64,
            treewidth: usize,
            search_states: usize,
            choice_branches: usize,
            is_exact: bool,
            /// Every point is independently verified against its retained witness.
            pareto: []StreamParetoPoint,
            pub fn deinit(self: *Result, allocator: Allocator) void {
                self.dag.deinit(allocator);
                allocator.free(self.schedule);
                allocator.free(self.starts);
                allocator.free(self.finishes);
                allocator.free(self.streams);
                allocator.free(self.alias_inputs);
                allocator.free(self.pareto);
                self.* = undefined;
            }
        };
        const Candidate = struct { node: u32, cost: f64, output: u64, scratch: u64, children: []const u32, alias: ?u32, alias_arg: ?u32, required: bool };
        const Class = struct { slot: usize, start: u32, len: u32 };
        const Step = struct { u: u32, cand: u32, start: f64, finish: f64, stream: u8, alias: ?u32 };
        const Trace = struct { previous: u32, step: Step };
        const Witness = struct { point: StreamParetoPoint, steps: []Step };
        const JobResult = struct {
            witnesses: std.ArrayList(Witness) = .empty,
            states: usize = 0,
            limited: bool = false,
            acyclic: bool = false,
            err: ?StreamError = null,
            fn deinit(self: *JobResult, allocator: Allocator) void {
                for (self.witnesses.items) |w| allocator.free(w.steps);
                self.witnesses.deinit(allocator);
            }
        };
        const Job = struct { fixed: []const u32, active: []const bool };
        const Label = struct { time: f64, peak: u64, cost: f64 };
        const KeyContext = struct {
            pub fn hash(_: @This(), key: []const u64) u64 {
                return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(key));
            }
            pub fn eql(_: @This(), a: []const u64, b: []const u64) bool {
                return std.mem.eql(u64, a, b);
            }
        };
        const Problem = struct { classes: []const Class, candidates: []const Candidate, roots: []const u32, pinned: []const bool, rank: []const u32 };
        allocator: Allocator,
        graph: *const EG,
        cost_fn: *const CF,
        config: StreamConfig,
        pub fn init(allocator: Allocator, graph: *const EG, cf: *const CF, config: StreamConfig) Self {
            return .{ .allocator = allocator, .graph = graph, .cost_fn = cf, .config = config };
        }
        fn dominates(a: StreamParetoPoint, b: StreamParetoPoint) bool {
            if (a.makespan > b.makespan or a.peak_bytes > b.peak_bytes) return false;
            return a.makespan < b.makespan or a.peak_bytes < b.peak_bytes or a.cost <= b.cost;
        }
        const Search = struct {
            owner: *const Self,
            problem: Problem,
            job: Job,
            result: *JobResult,
            a: Allocator,
            state_limit: usize,
            status: []u8,
            choice: []u32,
            starts: []f64,
            finishes: []f64,
            streams: []u8,
            aliases: []bool,
            parents: []std.ArrayList(u32),
            deps: [][]const u32,
            order: []u32,
            active_count: usize,
            memo: std.HashMapUnmanaged([]const u64, std.ArrayList(Label), KeyContext, 80) = .empty,
            traces: std.ArrayList(Trace) = .empty,
            fn options(self: *const Search, u: usize) []const Candidate {
                if (self.job.fixed[u] != invalid) return self.problem.candidates[self.job.fixed[u] .. self.job.fixed[u] + 1];
                const cls = self.problem.classes[u];
                return self.problem.candidates[cls.start .. cls.start + cls.len];
            }
            fn living(self: *const Search, u: usize) bool {
                if (self.status[u] != 2) return false;
                if (self.problem.pinned[u]) return true;
                for (self.parents[u].items) |p| if (self.status[p] != 2) return true;
                return false;
            }
            fn memory(self: *const Search) u128 {
                var bytes: u128 = 0;
                for (self.status, 0..) |status, u| {
                    if (status == 2 and self.living(u)) bytes += self.problem.candidates[self.choice[u]].output;
                    if (status == 1) {
                        const cand = self.problem.candidates[self.choice[u]];
                        bytes += cand.scratch;
                        if (!self.aliases[u]) bytes += cand.output;
                    }
                }
                return bytes;
            }
            fn freeStream(self: *const Search) ?u8 {
                for (0..self.owner.config.num_streams) |stream| {
                    var occupied = false;
                    for (self.status, 0..) |status, u| if (status == 1 and self.streams[u] == stream) {
                        occupied = true;
                    };
                    if (!occupied) return @intCast(stream);
                }
                return null;
            }
            fn complete(self: *const Search) bool {
                for (self.job.active, 0..) |yes, u| if (yes and self.status[u] != 2) return false;
                return true;
            }
            fn remember(self: *Search, now: f64, peak_: u64, cost: f64) StreamError!bool {
                const words = (self.status.len + 63) / 64;
                var key: std.ArrayList(u64) = .empty;
                try key.resize(self.a, words);
                @memset(key.items, 0);
                for (self.status, 0..) |status, u| if (status == 2) {
                    key.items[u >> 6] |= @as(u64, 1) << @as(u6, @intCast(u & 63));
                };
                for (self.status, 0..) |status, u| {
                    if (status == 2 and self.living(u) and self.problem.candidates[self.choice[u]].output > 0) try key.appendSlice(self.a, &.{ 0, u, self.problem.candidates[self.choice[u]].output });
                    if (status == 1) try key.appendSlice(self.a, &.{ 1, u, self.choice[u], @bitCast(self.finishes[u] - now), @intFromBool(self.aliases[u]) });
                }
                if (self.memo.getPtr(key.items)) |labels| {
                    for (labels.items) |label| if (label.time <= now and label.peak <= peak_ and (label.time < now or label.cost <= cost)) return false;
                    if (self.state_limit != 0 and self.result.states >= self.state_limit) {
                        self.result.limited = true;
                        return false;
                    }
                    try labels.append(self.a, .{ .time = now, .peak = peak_, .cost = cost });
                } else {
                    if (self.state_limit != 0 and self.result.states >= self.state_limit) {
                        self.result.limited = true;
                        return false;
                    }
                    var labels: std.ArrayList(Label) = .empty;
                    try labels.append(self.a, .{ .time = now, .peak = peak_, .cost = cost });
                    try self.memo.put(self.a, key.items, labels);
                }
                self.result.states += 1;
                return true;
            }
            fn goal(self: *Search, now: f64, peak_: u64, cost: f64, trace: u32) StreamError!void {
                const point = StreamParetoPoint{ .makespan = now, .peak_bytes = peak_, .cost = cost };
                for (self.result.witnesses.items) |w| if (dominates(w.point, point)) return;
                var reverse: std.ArrayList(Step) = .empty;
                var current = trace;
                while (current != invalid) {
                    const tr = self.traces.items[current];
                    try reverse.append(self.a, tr.step);
                    current = tr.previous;
                }
                std.mem.reverse(Step, reverse.items);
                const copy = try self.owner.allocator.dupe(Step, reverse.items);
                errdefer self.owner.allocator.free(copy);
                var i: usize = 0;
                while (i < self.result.witnesses.items.len) {
                    if (dominates(point, self.result.witnesses.items[i].point)) {
                        self.owner.allocator.free(self.result.witnesses.swapRemove(i).steps);
                    } else i += 1;
                }
                try self.result.witnesses.append(self.owner.allocator, .{ .point = point, .steps = copy });
            }
            fn visit(self: *Search, now: f64, peak_: u64, cost: f64, trace: u32) StreamError!void {
                if (self.complete()) return self.goal(now, peak_, cost, trace);
                for (self.result.witnesses.items) |w| if (w.point.makespan <= now and w.point.peak_bytes <= peak_ and w.point.cost <= cost) return;
                if (!try self.remember(now, peak_, cost)) return;
                try self.batch(now, peak_, cost, trace, 0);
            }
            fn advance(self: *Search, peak_: u64, cost: f64, trace: u32) StreamError!void {
                var next = std.math.inf(f64);
                var finished: [8]u32 = .{invalid} ** 8;
                var count: usize = 0;
                for (self.status, 0..) |status, u| if (status == 1) {
                    next = @min(next, self.finishes[u]);
                };
                if (!std.math.isFinite(next)) return;
                for (self.status, 0..) |status, u| if (status == 1 and self.finishes[u] == next) {
                    finished[count] = @intCast(u);
                    count += 1;
                    self.status[u] = 2;
                };
                defer for (finished[0..count]) |u| {
                    self.status[u] = 1;
                };
                try self.visit(next, peak_, cost, trace);
            }
            fn batch(self: *Search, now: f64, peak_: u64, cost: f64, trace: u32, lower: usize) StreamError!void {
                const stream = self.freeStream() orelse {
                    try self.advance(peak_, cost, trace);
                    return;
                };
                const live = self.memory();
                for (self.order[lower..], lower..) |u, pos| {
                    if (self.status[u] != 0) continue;
                    var ready_ = true;
                    for (self.deps[u]) |child| if (self.status[child] != 2) {
                        ready_ = false;
                    };
                    if (!ready_) continue;
                    for (self.options(u), 0..) |cand, ci| {
                        var reuse = false;
                        if (self.owner.config.allow_in_place) if (cand.alias) |input| {
                            reuse = !self.problem.pinned[input] and self.problem.candidates[self.choice[input]].output == cand.output;
                            for (self.parents[input].items) |parent| if (parent != u and self.status[parent] != 2) {
                                reuse = false;
                            };
                        };
                        if (cand.required and !reuse) continue;
                        const bytes = live + cand.scratch + (if (reuse) @as(u64, 0) else cand.output);
                        if (bytes > self.owner.config.memory_budget) continue;
                        const finish_ = now + cand.cost;
                        if (!std.math.isFinite(finish_) or !std.math.isFinite(cost + cand.cost)) return error.InvalidCost;
                        const index = if (self.job.fixed[u] != invalid) self.job.fixed[u] else self.problem.classes[u].start + @as(u32, @intCast(ci));
                        self.status[u] = if (cand.cost == 0) 2 else 1;
                        self.choice[u] = index;
                        self.starts[u] = now;
                        self.finishes[u] = finish_;
                        self.streams[u] = stream;
                        self.aliases[u] = reuse;
                        defer {
                            self.status[u] = 0;
                            self.choice[u] = invalid;
                        }
                        const tid: u32 = @intCast(self.traces.items.len);
                        try self.traces.append(self.a, .{ .previous = trace, .step = .{ .u = u, .cand = index, .start = now, .finish = finish_, .stream = stream, .alias = if (reuse) cand.alias_arg else null } });
                        const next_peak = @max(peak_, @as(u64, @intCast(bytes)));
                        if (cand.cost == 0) try self.visit(now, next_peak, cost, tid) else try self.batch(now, next_peak, cost + cand.cost, tid, pos + 1);
                    }
                }
                // Filling streams is only a priority. Deliberate idling remains
                // a searched alternative even with free streams and ready work.
                try self.advance(peak_, cost, trace);
            }
        };
        fn runJob(self: *const Self, problem: Problem, job: Job, result: *JobResult, limit: usize) StreamError!void {
            var arena = std.heap.ArenaAllocator.init(self.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            const n = problem.classes.len;
            const parents = try a.alloc(std.ArrayList(u32), n);
            for (parents) |*p| p.* = .empty;
            const deps = try a.alloc([]const u32, n);
            const degrees = try a.alloc(u32, n);
            @memset(degrees, 0);
            var active_count: usize = 0;
            for (job.active, 0..) |yes, u| {
                if (!yes) {
                    deps[u] = &.{};
                    continue;
                }
                active_count += 1;
                const ci = if (job.fixed[u] != invalid) job.fixed[u] else problem.classes[u].start;
                if (problem.classes[u].len == 0) return;
                deps[u] = problem.candidates[ci].children;
                degrees[u] = @intCast(deps[u].len);
                for (deps[u]) |child| {
                    if (!job.active[child]) return error.InvalidGraph;
                    try parents[child].append(a, @intCast(u));
                }
            }
            var topo: std.ArrayList(u32) = .empty;
            for (job.active, 0..) |yes, u| if (yes and degrees[u] == 0) {
                try topo.append(a, @intCast(u));
            };
            var ti: usize = 0;
            while (ti < topo.items.len) : (ti += 1) {
                for (parents[topo.items[ti]].items) |parent| {
                    degrees[parent] -= 1;
                    if (degrees[parent] == 0) try topo.append(a, parent);
                }
            }
            if (topo.items.len != active_count) return;
            result.acyclic = true;
            const status = try a.alloc(u8, n);
            @memset(status, 0);
            const choices = try a.alloc(u32, n);
            @memset(choices, invalid);
            const aliases = try a.alloc(bool, n);
            @memset(aliases, false);
            var search = Search{ .owner = self, .problem = problem, .job = job, .result = result, .a = a, .state_limit = limit, .status = status, .choice = choices, .starts = try a.alloc(f64, n), .finishes = try a.alloc(f64, n), .streams = try a.alloc(u8, n), .aliases = aliases, .parents = parents, .deps = deps, .order = topo.items, .active_count = active_count };
            var trace: u32 = invalid;
            // Harmless zero-storage leaf parameters are eagerly materialized.
            for (topo.items) |u| {
                if (deps[u].len != 0) continue;
                for (search.options(u), 0..) |cand, ci| {
                    if (cand.cost != 0 or cand.output != 0 or cand.scratch != 0 or cand.required) continue;
                    const index = if (job.fixed[u] != invalid) job.fixed[u] else problem.classes[u].start + @as(u32, @intCast(ci));
                    status[u] = 2;
                    choices[u] = index;
                    const next: u32 = @intCast(search.traces.items.len);
                    try search.traces.append(a, .{ .previous = trace, .step = .{ .u = u, .cand = index, .start = 0, .finish = 0, .stream = 0, .alias = null } });
                    trace = next;
                    break;
                }
            }
            try search.visit(0, 0, 0, trace);
        }
        fn generateGeneral(self: *const Self, problem: Problem, a: Allocator, fixed: []u32, active: []bool, jobs: *std.ArrayList(Job), branches: *usize, limited: *bool) StreamError!void {
            var next: ?usize = null;
            for (active, 0..) |yes, u| if (yes and fixed[u] == invalid) {
                if (next == null or problem.classes[u].len < problem.classes[next.?].len) next = u;
            };
            const u = next orelse {
                try jobs.append(a, .{ .fixed = try a.dupe(u32, fixed), .active = try a.dupe(bool, active) });
                return;
            };
            const cls = problem.classes[u];
            for (problem.candidates[cls.start .. cls.start + cls.len], 0..) |cand, ci| {
                if (self.config.max_choice_branches != 0 and branches.* >= self.config.max_choice_branches) {
                    limited.* = true;
                    return;
                }
                branches.* += 1;
                const previous = try a.dupe(bool, active);
                fixed[u] = cls.start + @as(u32, @intCast(ci));
                for (cand.children) |child| active[child] = true;
                try self.generateGeneral(problem, a, fixed, active, jobs, branches, limited);
                @memcpy(active, previous);
                fixed[u] = invalid;
            }
        }
        fn emit(self: *const Self, problem: Problem, witness: Witness, width: usize, states: usize, branches: usize, exact: bool, points: []const StreamParetoPoint) StreamError!Result {
            var dag = lang.DagExpr(L){};
            errdefer dag.deinit(self.allocator);
            const emitted = try self.allocator.alloc(Id, problem.classes.len);
            defer self.allocator.free(emitted);
            @memset(emitted, Id.invalid);
            const starts = try self.allocator.alloc(f64, witness.steps.len);
            errdefer self.allocator.free(starts);
            const finishes = try self.allocator.alloc(f64, witness.steps.len);
            errdefer self.allocator.free(finishes);
            const streams = try self.allocator.alloc(u8, witness.steps.len);
            errdefer self.allocator.free(streams);
            const aliases = try self.allocator.alloc(?u32, witness.steps.len);
            errdefer self.allocator.free(aliases);
            const schedule = try self.allocator.alloc(Id, witness.steps.len);
            errdefer self.allocator.free(schedule);
            for (witness.steps, 0..) |step, i| {
                try dag.nodes.ensureUnusedCapacity(self.allocator, 1);
                try dag.eclass_ids.ensureUnusedCapacity(self.allocator, 1);
                const slot = problem.classes[step.u].slot;
                var node = try lang.cloneNode(L, self.graph.classValues()[slot].nodes.items[problem.candidates[step.cand].node], self.allocator);
                errdefer lang.deinitNode(L, &node, self.allocator);
                for (node.childrenMut()) |*child| {
                    const cs = self.graph.classSlot(child.*) orelse return error.InvalidGraph;
                    var local: ?usize = null;
                    for (problem.classes, 0..) |cls, u| if (cls.slot == cs) {
                        local = u;
                        break;
                    };
                    if (local == null or !emitted[local.?].isValid()) return error.InvalidSchedule;
                    child.* = emitted[local.?];
                }
                const id = Id.fromIndex(i);
                emitted[step.u] = id;
                dag.nodes.appendAssumeCapacity(node);
                dag.eclass_ids.appendAssumeCapacity(self.graph.classIds()[slot]);
                starts[i] = step.start;
                finishes[i] = step.finish;
                streams[i] = step.stream;
                aliases[i] = step.alias;
                schedule[i] = id;
            }
            try dag.roots.ensureTotalCapacity(self.allocator, problem.roots.len);
            for (problem.roots) |root| dag.roots.appendAssumeCapacity(emitted[root]);
            const verified = try verifyStreamSchedule(L, CF, self.allocator, self.cost_fn, &dag, starts, finishes, streams, aliases, self.config.num_streams);
            if (verified.makespan != witness.point.makespan or verified.cost != witness.point.cost or verified.peak_bytes != witness.point.peak_bytes or verified.peak_bytes > self.config.memory_budget) return error.InvalidMemoryModel;
            const pareto = try self.allocator.dupe(StreamParetoPoint, points);
            return .{ .dag = dag, .schedule = schedule, .starts = starts, .finishes = finishes, .streams = streams, .alias_inputs = aliases, .cost = verified.cost, .makespan = verified.makespan, .peak_bytes = verified.peak_bytes, .treewidth = width, .search_states = states, .choice_branches = branches, .is_exact = exact, .pareto = pareto };
        }
        pub fn extract(self: *const Self, roots: []const Id) StreamError!Result {
            if (!self.graph.clean) return error.EGraphNotClean;
            if (roots.len == 0) return error.NoAcyclicExtraction;
            if (self.config.num_streams == 0 or self.config.num_streams > 8) return error.InvalidStreams;
            var arena = std.heap.ArenaAllocator.init(self.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            const values = self.graph.classValues();
            const mapping = try a.alloc(u32, values.len);
            @memset(mapping, invalid);
            var slots: std.ArrayList(usize) = .empty;
            const local_roots = try a.alloc(u32, roots.len);
            for (roots, 0..) |root, i| {
                const slot = self.graph.classSlot(root) orelse return error.InvalidGraph;
                if (mapping[slot] == invalid) {
                    mapping[slot] = @intCast(slots.items.len);
                    try slots.append(a, slot);
                }
                local_roots[i] = mapping[slot];
            }
            var cursor: usize = 0;
            while (cursor < slots.items.len) : (cursor += 1) {
                for (values[slots.items[cursor]].nodes.items) |node| for (node.children()) |child| {
                    const slot = self.graph.classSlot(child) orelse return error.InvalidGraph;
                    if (mapping[slot] == invalid) {
                        mapping[slot] = @intCast(slots.items.len);
                        try slots.append(a, slot);
                    }
                };
                if (slots.items.len > self.config.max_vertices) return error.GraphTooLarge;
            }
            const n = slots.items.len;
            const classes = try a.alloc(Class, n);
            var candidates: std.ArrayList(Candidate) = .empty;
            var edges: std.ArrayList([2]u32) = .empty;
            const pinned = try a.alloc(bool, n);
            @memset(pinned, false);
            for (local_roots) |root| pinned[root] = true;
            var same_deps = true;
            for (slots.items, 0..) |slot, u| {
                classes[u] = .{ .slot = slot, .start = @intCast(candidates.items.len), .len = 0 };
                for (values[slot].nodes.items, 0..) |*node, ni| {
                    const cost = try duration(self.cost_fn, node);
                    if (!std.math.isFinite(cost)) continue;
                    var children: std.ArrayList(u32) = .empty;
                    for (node.children()) |child| {
                        const id = mapping[self.graph.classSlot(child).?];
                        if (std.mem.indexOfScalar(u32, children.items, id) == null) try children.append(a, id);
                    }
                    std.mem.sort(u32, children.items, {}, std.sort.asc(u32));
                    const hint = try peak.inPlaceInput(CF, self.cost_fn, node);
                    const required = peak.requiresInPlace(CF, self.cost_fn, node);
                    if (required and hint == null) return error.InvalidMemoryModel;
                    if (classes[u].len > 0 and !std.mem.eql(u32, candidates.items[classes[u].start].children, children.items)) same_deps = false;
                    try candidates.append(a, .{ .node = @intCast(ni), .cost = cost, .output = try output(self.cost_fn, node), .scratch = try scratch(CF, self.cost_fn, node), .children = children.items, .alias_arg = hint, .alias = if (hint) |arg| mapping[self.graph.classSlot(node.children()[arg]).?] else null, .required = required });
                    classes[u].len += 1;
                    for (children.items, 0..) |child, ci| {
                        try edges.append(a, .{ @intCast(u), child });
                        for (children.items[ci + 1 ..]) |other| try edges.append(a, .{ child, other });
                    }
                }
                if (classes[u].len == 0) same_deps = false;
                // Search priority only: every feasible kernel remains available.
                std.mem.sort(Candidate, candidates.items[classes[u].start .. classes[u].start + classes[u].len], self.config.num_streams == 1, struct {
                    fn less(single: bool, l: Candidate, r: Candidate) bool {
                        if (single and l.cost != r.cost) return l.cost < r.cost;
                        if (l.output != r.output) return l.output < r.output;
                        if (l.cost != r.cost) return l.cost < r.cost;
                        if (l.scratch != r.scratch) return l.scratch < r.scratch;
                        return l.node < r.node;
                    }
                }.less);
            }
            var ordering = try tw.minFillOrdering(self.allocator, n, edges.items);
            defer ordering.deinit(self.allocator);
            const problem = Problem{ .classes = classes, .candidates = candidates.items, .roots = local_roots, .pinned = pinned, .rank = ordering.rank };
            var jobs: std.ArrayList(Job) = .empty;
            var limited = false;
            var branches: usize = 0;
            const fixed = try a.alloc(u32, n);
            @memset(fixed, invalid);
            const active = try a.alloc(bool, n);
            @memset(active, same_deps);
            if (same_deps) {
                try jobs.append(a, .{ .fixed = fixed, .active = active });
                // Deterministic independent prefix choices; each worker owns scratch.
                const workers = if (self.config.pool) |pool| pool.num_workers else 1;
                if (workers > 1) {
                    var split: usize = 0;
                    while (split < n and jobs.items.len < workers) : (split += 1) {
                        const u = n - split - 1;
                        const cls = classes[u];
                        if (cls.len <= 1 or jobs.items.len * cls.len > workers * 2) continue;
                        const old = try a.dupe(Job, jobs.items);
                        jobs.clearRetainingCapacity();
                        for (old) |job| for (0..cls.len) |ci| {
                            const choices = try a.dupe(u32, job.fixed);
                            choices[u] = cls.start + @as(u32, @intCast(ci));
                            try jobs.append(a, .{ .fixed = choices, .active = active });
                        };
                    }
                }
            } else {
                for (local_roots) |root| active[root] = true;
                try self.generateGeneral(problem, a, fixed, active, &jobs, &branches, &limited);
            }
            if (jobs.items.len == 0) return if (limited) error.SearchLimitExceeded else error.NoAcyclicExtraction;
            if (self.config.max_states != 0 and jobs.items.len > self.config.max_states) {
                jobs.shrinkRetainingCapacity(self.config.max_states);
                limited = true;
            }
            const results = try a.alloc(JobResult, jobs.items.len);
            for (results) |*result| result.* = .{};
            defer for (results) |*result| result.deinit(self.allocator);
            const Context = struct {
                owner: *const Self,
                problem: Problem,
                jobs: []const Job,
                results: []JobResult,
                fn work(ptr: *anyopaque, worker: usize, workers: usize) void {
                    const ctx: *@This() = @ptrCast(@alignCast(ptr));
                    var index = worker;
                    while (index < ctx.jobs.len) : (index += workers) {
                        const total = ctx.owner.config.max_states;
                        const limit = if (total == 0) 0 else @max(@as(usize, 1), total / ctx.jobs.len);
                        ctx.owner.runJob(ctx.problem, ctx.jobs[index], &ctx.results[index], limit) catch |err| {
                            ctx.results[index].err = err;
                        };
                    }
                }
            };
            var ctx = Context{ .owner = self, .problem = problem, .jobs = jobs.items, .results = results };
            if (self.config.pool) |pool| pool.dispatch(&ctx, Context.work) else Context.work(&ctx, 0, 1);
            var witnesses: std.ArrayList(Witness) = .empty;
            var states: usize = 0;
            var acyclic = false;
            for (results) |result| {
                if (result.err) |err| return err;
                states += result.states;
                limited = limited or result.limited;
                acyclic = acyclic or result.acyclic;
                for (result.witnesses.items) |w| {
                    var dominated = false;
                    for (witnesses.items) |old| if (dominates(old.point, w.point)) {
                        dominated = true;
                    };
                    if (dominated) continue;
                    var i: usize = 0;
                    while (i < witnesses.items.len) {
                        if (dominates(w.point, witnesses.items[i].point)) _ = witnesses.swapRemove(i) else i += 1;
                    }
                    try witnesses.append(a, w);
                }
            }
            if (witnesses.items.len == 0) return if (limited) error.SearchLimitExceeded else if (acyclic) error.InfeasibleBudget else error.NoAcyclicExtraction;
            std.mem.sort(Witness, witnesses.items, {}, struct {
                fn less(_: void, l: Witness, r: Witness) bool {
                    if (l.point.makespan != r.point.makespan) return l.point.makespan < r.point.makespan;
                    if (l.point.peak_bytes != r.point.peak_bytes) return l.point.peak_bytes < r.point.peak_bytes;
                    return l.point.cost < r.point.cost;
                }
            }.less);
            const points = try a.alloc(StreamParetoPoint, witnesses.items.len);
            for (witnesses.items, 0..) |w, i| points[i] = w.point;
            // Verify every reported point, not just the fastest witness.
            for (witnesses.items[1..]) |w| {
                var checked = try self.emit(problem, w, ordering.treewidth, states, branches, !limited, &.{});
                checked.deinit(self.allocator);
            }
            return self.emit(problem, witnesses.items[0], ordering.treewidth, states, branches, !limited, points);
        }
    };
}
pub fn extractConcurrentPeakMemoryOptimal(comptime L: type, comptime A: type, comptime CF: type, allocator: Allocator, graph: *const EGraph(L, A), cf: *const CF, roots: []const Id, config: StreamConfig) StreamError!ConcurrentPeakMemoryDagExtractor(L, A, CF).Result {
    return ConcurrentPeakMemoryDagExtractor(L, A, CF).init(allocator, graph, cf, config).extract(roots);
}
