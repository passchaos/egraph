//! Exact latency extraction under a peak-live-buffer budget.
//!
//! Each selected e-class executes once in a topological order. Its output and
//! scratch are allocated while all inputs are still live; last-use inputs are
//! released after the operation, and requested roots stay live to the end.
//! A min-fill-prioritized frontier DP jointly chooses kernels and schedules when
//! alternatives have identical dependencies. General dependency-changing choices
//! use exact cut/choice branching followed by the same schedule DP. Search caps
//! are honest: a feasible capped result has is_exact=false; no feasible witness
//! under a cap reports SearchLimitExceeded, never a false InfeasibleBudget.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang = @import("language.zig");
const eg_mod = @import("egraph.zig");
const extract = @import("extract.zig");
const tw = @import("treewidth.zig");

pub const PeakMemoryConfig = struct {
    memory_budget: u64 = std.math.maxInt(u64),
    /// Total distinct schedule states across all choice branches; 0 is unlimited.
    max_states: usize = 100_000,
    /// General dependency-changing choice branches; 0 is unlimited.
    max_choice_branches: usize = 100_000,
    max_vertices: usize = 4096,
    /// Honor optional CF.aliasInput(node) hints; only equal-sized, last-use,
    /// non-root inputs may be overwritten. Existing cost functions are unchanged.
    allow_in_place: bool = true,
};
pub const PeakExtractError = extract.ExtractError || error{
    InfeasibleBudget,
    SearchLimitExceeded,
    GraphTooLarge,
    InvalidGraph,
    InvalidCost,
    InvalidMemoryModel,
    InvalidSchedule,
};
const invalid = std.math.maxInt(u32);

pub fn toBytes(raw: anytype) PeakExtractError!u64 {
    return switch (@typeInfo(@TypeOf(raw))) {
        .int, .comptime_int => std.math.cast(u64, raw) orelse return error.InvalidMemoryModel,
        .float, .comptime_float => blk: {
            const v: f64 = @floatCast(raw);
            if (!std.math.isFinite(v) or v < 0 or v >= 18446744073709551616.0 or @floor(v) != v) return error.InvalidMemoryModel;
            break :blk @intFromFloat(v);
        },
        else => @compileError("outputBytes/scratchBytes must return an integer byte count"),
    };
}
fn outputBytes(comptime CF: type, cf: *const CF, node: anytype) PeakExtractError!u64 {
    return toBytes(cf.outputBytes(node));
}
fn scratchBytes(comptime CF: type, cf: *const CF, node: anytype) PeakExtractError!u64 {
    return if (@hasDecl(CF, "scratchBytes")) toBytes(cf.scratchBytes(node)) else 0;
}
fn costF64(cf: anytype, node: anytype) PeakExtractError!f64 {
    const raw = cf.nodeCost(node);
    const v: f64 = switch (@typeInfo(@TypeOf(raw))) {
        .int, .comptime_int => @floatFromInt(raw),
        .float, .comptime_float => @floatCast(raw),
        else => @compileError("peak-memory latency costs must be scalar numbers"),
    };
    if (std.math.isNan(v) or v < 0) return error.InvalidCost;
    return v;
}
inline fn hasBit(words: []const u64, u: usize) bool {
    return words[u >> 6] & (@as(u64, 1) << @as(u6, @intCast(u & 63))) != 0;
}
inline fn setBit(words: []u64, u: usize) void {
    words[u >> 6] |= @as(u64, 1) << @as(u6, @intCast(u & 63));
}

/// Optional destructive input reuse. A hint does not permit overwriting a root,
/// an input with another unfinished consumer, or a differently sized buffer.
pub fn inPlaceInput(comptime CF: type, cf: *const CF, node: anytype) PeakExtractError!?u32 {
    if (!@hasDecl(CF, "aliasInput")) return null;
    const raw = cf.aliasInput(node) orelse return null;
    const index = std.math.cast(u32, raw) orelse return error.InvalidMemoryModel;
    if (index >= node.children().len) return error.InvalidMemoryModel;
    return index;
}
pub fn requiresInPlace(comptime CF: type, cf: *const CF, node: anytype) bool {
    return if (@hasDecl(CF, "requiresAlias")) cf.requiresAlias(node) else false;
}

/// Independently checks a complete schedule, inferring safe optional aliases.
/// CF.outputBytes is required; CF.scratchBytes is optional (default zero).
pub fn verifyPeakSchedule(
    comptime Language: type,
    comptime CF: type,
    allocator: Allocator,
    cf: *const CF,
    dag: *const lang.DagExpr(Language),
    schedule: []const Id,
) PeakExtractError!u64 {
    return verifyPeakScheduleWithAliases(Language, CF, allocator, cf, dag, schedule, null);
}

/// An explicit alias list is indexed by DAG node ID (null means out-of-place).
/// Omitting the list infers safe hints. Required aliases must be valid in either case.
pub fn verifyPeakScheduleWithAliases(
    comptime Language: type,
    comptime CF: type,
    allocator: Allocator,
    cf: *const CF,
    dag: *const lang.DagExpr(Language),
    schedule: []const Id,
    aliases: ?[]const ?u32,
) PeakExtractError!u64 {
    const n = dag.nodes.items.len;
    if (schedule.len != n or (aliases != null and aliases.?.len != n)) return error.InvalidSchedule;
    const done = try allocator.alloc(bool, n);
    defer allocator.free(done);
    const live = try allocator.alloc(bool, n);
    defer allocator.free(live);
    const roots = try allocator.alloc(bool, n);
    defer allocator.free(roots);
    const uses = try allocator.alloc(u32, n);
    defer allocator.free(uses);
    const bytes = try allocator.alloc(u64, n);
    defer allocator.free(bytes);
    @memset(done, false);
    @memset(live, false);
    @memset(roots, false);
    @memset(uses, 0);
    for (dag.roots.items) |r| {
        if (r.index() >= n) return error.InvalidSchedule;
        roots[r.index()] = true;
    }
    for (dag.nodes.items, 0..) |*node, u| {
        bytes[u] = try outputBytes(CF, cf, node);
        const children = node.children();
        for (children, 0..) |ch, ci| {
            if (ch.index() >= n) return error.InvalidSchedule;
            if (std.mem.indexOfScalar(Id, children[0..ci], ch) == null) uses[ch.index()] += 1;
        }
    }
    var live_bytes: u128 = 0;
    var peak: u128 = 0;
    for (schedule) |id| {
        const u = id.index();
        if (u >= n or done[u]) return error.InvalidSchedule;
        const node = &dag.nodes.items[u];
        const children = node.children();
        for (children) |ch| {
            if (!done[ch.index()] or !live[ch.index()]) return error.InvalidSchedule;
        }
        const hint = try inPlaceInput(CF, cf, node);
        var reused = false;
        if (if (aliases) |list| list[u] else hint) |arg| {
            if (arg >= children.len or hint == null or hint.? != arg) return error.InvalidSchedule;
            const input = children[arg].index();
            const safe = !roots[input] and uses[input] == 1 and bytes[input] == bytes[u];
            if (safe) reused = true else if (aliases != null) return error.InvalidSchedule;
        }
        if (requiresInPlace(CF, cf, node) and !reused) return error.InvalidSchedule;
        const transient = live_bytes + (if (reused) @as(u64, 0) else bytes[u]) + try scratchBytes(CF, cf, node);
        peak = @max(peak, transient);
        if (peak > std.math.maxInt(u64)) return error.InvalidMemoryModel;
        done[u] = true;
        live[u] = true;
        live_bytes += bytes[u];
        for (children, 0..) |ch, ci| {
            if (std.mem.indexOfScalar(Id, children[0..ci], ch) != null) continue;
            const c = ch.index();
            uses[c] -= 1;
            if (uses[c] == 0 and !roots[c]) {
                live[c] = false;
                live_bytes -= bytes[c];
            }
        }
        if (uses[u] == 0 and !roots[u]) {
            live[u] = false;
            live_bytes -= bytes[u];
        }
    }
    return @intCast(peak);
}

pub fn PeakMemoryDagExtractor(comptime Language: type, comptime Analysis: type, comptime CF: type) type {
    return struct {
        const Self = @This();
        const EG = eg_mod.EGraph(Language, Analysis);
        pub const Result = struct {
            dag: lang.DagExpr(Language),
            schedule: []Id,
            /// Input argument reused by each emitted DAG node, or null.
            alias_inputs: []?u32,
            cost: f64,
            peak_bytes: u64,
            treewidth: usize,
            search_states: usize,
            choice_branches: usize,
            max_live_frontier: usize,
            is_exact: bool,
            pub fn deinit(self: *Result, allocator: Allocator) void {
                self.dag.deinit(allocator);
                allocator.free(self.schedule);
                allocator.free(self.alias_inputs);
                self.* = undefined;
            }
        };
        const Cand = struct { u: u32, node_idx: u32, cost: f64, output: u64, scratch: u64, children: []const u32, alias: ?u32 = null, alias_arg: ?u32 = null, requires_alias: bool = false };
        const Class = struct { slot: usize, start: u32, len: u32 };
        const Step = struct { u: u32, cand: u32, aliased: bool = false };
        const Trace = struct { prev: u32, step: Step };
        const State = struct { key: []const u64, cost: f64, peak: u64, trace: u32 };
        const KeyContext = struct {
            pub fn hash(_: @This(), key: []const u64) u64 {
                return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(key));
            }
            pub fn eql(_: @This(), a: []const u64, b: []const u64) bool {
                return std.mem.eql(u64, a, b);
            }
        };
        allocator: Allocator,
        egraph: *const EG,
        cost_fn: *const CF,
        config: PeakMemoryConfig,

        pub fn init(allocator: Allocator, egraph: *const EG, cf: *const CF, config: PeakMemoryConfig) Self {
            return .{ .allocator = allocator, .egraph = egraph, .cost_fn = cf, .config = config };
        }
        const Engine = struct {
            owner: *const Self,
            allocator: Allocator,
            classes: []const Class,
            cands: []const Cand,
            is_root: []const bool,
            rank: []const u32,
            states: usize = 0,
            branches: usize = 0,
            frontier: usize = 0,
            limited: bool = false,
            saw_acyclic: bool = false,
            best_cost: f64 = std.math.inf(f64),
            best_peak: u64 = 0,
            best_steps: []const Step = &.{},

            fn options(em: *const Engine, u: usize, chosen: ?[]const u32) []const Cand {
                if (chosen) |ch| return em.cands[ch[u] .. ch[u] + 1];
                const c = em.classes[u];
                return em.cands[c.start .. c.start + c.len];
            }
            fn allDone(parents: []const u32, key: []const u64) bool {
                for (parents) |p| if (!hasBit(key, p)) return false;
                return true;
            }
            fn runSchedule(em: *Engine, chosen: ?[]const u32, active: []const bool) PeakExtractError!void {
                var arena = std.heap.ArenaAllocator.init(em.owner.allocator);
                defer arena.deinit();
                const a = arena.allocator();
                const n = em.classes.len;
                const words = (n + 63) / 64;
                const parents = try a.alloc(std.ArrayList(u32), n);
                for (parents) |*p| p.* = .empty;
                const deps = try a.alloc([]const u32, n);
                const degree = try a.alloc(u32, n);
                @memset(degree, 0);
                var active_count: usize = 0;
                for (active, 0..) |yes, u| {
                    if (!yes) {
                        deps[u] = &.{};
                        continue;
                    }
                    active_count += 1;
                    deps[u] = em.options(u, chosen)[0].children;
                    degree[u] = @intCast(deps[u].len);
                    for (deps[u]) |ch| {
                        if (!active[ch]) return error.InvalidGraph;
                        try parents[ch].append(a, @intCast(u));
                    }
                }
                // No selected cyclic graph is ever handed to the schedule DP.
                var topo: std.ArrayList(u32) = .empty;
                for (active, 0..) |yes, u| if (yes and degree[u] == 0) try topo.append(a, @intCast(u));
                var ti: usize = 0;
                while (ti < topo.items.len) : (ti += 1) {
                    for (parents[topo.items[ti]].items) |p| {
                        degree[p] -= 1;
                        if (degree[p] == 0) try topo.append(a, p);
                    }
                }
                if (topo.items.len != active_count) return;
                em.saw_acyclic = true;
                if (em.owner.config.max_states != 0 and em.states >= em.owner.config.max_states) {
                    em.limited = true;
                    return;
                }
                const order = try a.alloc(u32, active_count);
                var oi: usize = 0;
                for (active, 0..) |yes, u| {
                    if (yes) {
                        order[oi] = @intCast(u);
                        oi += 1;
                    }
                }
                std.mem.sort(u32, order, em.rank, struct {
                    fn less(rank: []const u32, l: u32, r: u32) bool {
                        return rank[l] < rank[r];
                    }
                }.less);
                var traces: std.ArrayList(Trace) = .empty;
                const initial = try a.alloc(u64, words);
                @memset(initial, 0);
                var initial_count: usize = 0;
                var initial_trace: u32 = invalid;
                // Zero-storage, zero-latency leaf materialization is safe to perform
                // eagerly: it consumes no memory and cannot disable a future order.
                for (order) |u| {
                    if (deps[u].len != 0) continue;
                    for (em.options(u, chosen), 0..) |cand, ci| {
                        if (cand.cost != 0 or cand.output != 0 or cand.scratch != 0) continue;
                        setBit(initial, u);
                        initial_count += 1;
                        const idx: u32 = @intCast(traces.items.len);
                        const cidx = if (chosen) |ch| ch[u] else em.classes[u].start + @as(u32, @intCast(ci));
                        try traces.append(a, .{ .prev = initial_trace, .step = .{ .u = u, .cand = cidx } });
                        initial_trace = idx;
                        break;
                    }
                }
                const buckets = try a.alloc(std.ArrayList(u32), active_count + 1);
                for (buckets) |*b| b.* = .empty;
                var states: std.ArrayList(State) = .empty;
                var index: std.HashMapUnmanaged([]const u64, u32, KeyContext, 80) = .empty;
                try states.append(a, .{ .key = initial, .cost = 0, .peak = 0, .trace = initial_trace });
                try index.put(a, initial, 0);
                try buckets[initial_count].append(a, 0);
                em.states += 1;
                const tmp = try a.alloc(u64, words + n * 2);
                for (initial_count..active_count + 1) |count| {
                    for (buckets[count].items) |sid| {
                        const state = states.items[sid];
                        if (count == active_count) {
                            if (state.cost < em.best_cost or (state.cost == em.best_cost and state.peak < em.best_peak)) {
                                var reverse: std.ArrayList(Step) = .empty;
                                var tr = state.trace;
                                while (tr != invalid) {
                                    const node = traces.items[tr];
                                    try reverse.append(a, node.step);
                                    tr = node.prev;
                                }
                                std.mem.reverse(Step, reverse.items);
                                const saved = try em.allocator.dupe(Step, reverse.items);
                                em.best_cost = state.cost;
                                em.best_peak = state.peak;
                                em.best_steps = saved;
                            }
                            continue;
                        }
                        if (state.cost >= em.best_cost) continue;
                        var live_bytes: u128 = 0;
                        var li = words;
                        while (li < state.key.len) : (li += 2) live_bytes += state.key[li + 1];
                        for (order) |u| {
                            if (hasBit(state.key, u)) continue;
                            var ready = true;
                            for (deps[u]) |ch| {
                                if (!hasBit(state.key, ch)) {
                                    ready = false;
                                    break;
                                }
                            }
                            if (!ready) continue;
                            for (em.options(u, chosen), 0..) |cand, ci| {
                                var aliased = false;
                                if (em.owner.config.allow_in_place) {
                                    if (cand.alias) |input| {
                                        var last_use = !em.is_root[input];
                                        for (parents[input].items) |p| {
                                            if (p != u and !hasBit(state.key, p)) last_use = false;
                                        }
                                        var input_bytes: u64 = 0;
                                        var resident = words;
                                        while (resident < state.key.len) : (resident += 2) {
                                            if (state.key[resident] == input) {
                                                input_bytes = state.key[resident + 1];
                                                break;
                                            }
                                        }
                                        aliased = last_use and input_bytes == cand.output;
                                    }
                                }
                                if (cand.requires_alias and !aliased) continue;
                                const transient = live_bytes + (if (aliased) @as(u64, 0) else cand.output) + cand.scratch;
                                if (transient > em.owner.config.memory_budget) continue;
                                const next_cost = state.cost + cand.cost;
                                if (!std.math.isFinite(next_cost)) return error.InvalidCost;
                                if (next_cost >= em.best_cost) continue;
                                @memcpy(tmp[0..words], state.key[0..words]);
                                setBit(tmp[0..words], u);
                                const keep_output = cand.output > 0 and (em.is_root[u] or !allDone(parents[u].items, tmp));
                                var len = words;
                                var inserted = false;
                                li = words;
                                while (li < state.key.len) : (li += 2) {
                                    const v: usize = @intCast(state.key[li]);
                                    if (!inserted and keep_output and u < v) {
                                        tmp[len] = u;
                                        tmp[len + 1] = cand.output;
                                        len += 2;
                                        inserted = true;
                                    }
                                    if (em.is_root[v] or !allDone(parents[v].items, tmp)) {
                                        tmp[len] = v;
                                        tmp[len + 1] = state.key[li + 1];
                                        len += 2;
                                    }
                                }
                                if (keep_output and !inserted) {
                                    tmp[len] = u;
                                    tmp[len + 1] = cand.output;
                                    len += 2;
                                }
                                em.frontier = @max(em.frontier, (len - words) / 2);
                                const next_peak: u64 = @max(state.peak, @as(u64, @intCast(transient)));
                                const cidx = if (chosen) |ch| ch[u] else em.classes[u].start + @as(u32, @intCast(ci));
                                if (index.get(tmp[0..len])) |old| {
                                    const value = states.items[old];
                                    if (next_cost > value.cost or (next_cost == value.cost and next_peak >= value.peak)) continue;
                                    const tidx: u32 = @intCast(traces.items.len);
                                    try traces.append(a, .{ .prev = state.trace, .step = .{ .u = u, .cand = cidx, .aliased = aliased } });
                                    states.items[old].cost = next_cost;
                                    states.items[old].peak = next_peak;
                                    states.items[old].trace = tidx;
                                } else {
                                    if (em.owner.config.max_states != 0 and em.states >= em.owner.config.max_states) {
                                        em.limited = true;
                                        continue;
                                    }
                                    const key = try a.dupe(u64, tmp[0..len]);
                                    const new_id: u32 = @intCast(states.items.len);
                                    const tidx: u32 = @intCast(traces.items.len);
                                    try traces.append(a, .{ .prev = state.trace, .step = .{ .u = u, .cand = cidx, .aliased = aliased } });
                                    try states.append(a, .{ .key = key, .cost = next_cost, .peak = next_peak, .trace = tidx });
                                    try index.put(a, key, new_id);
                                    try buckets[count + 1].append(a, new_id);
                                    em.states += 1;
                                }
                            }
                        }
                    }
                }
            }
            fn branch(em: *Engine, chosen: []u32, required: []bool, cost: f64) PeakExtractError!void {
                if (cost >= em.best_cost) return;
                var next: ?usize = null;
                var lower = cost;
                for (required, 0..) |needed, u| {
                    if (!needed or chosen[u] != invalid) continue;
                    const options_ = em.options(u, null);
                    if (options_.len == 0) return;
                    var minimum = std.math.inf(f64);
                    for (options_) |cand| minimum = @min(minimum, cand.cost);
                    lower += minimum;
                    if (next == null or em.classes[u].len < em.classes[next.?].len or
                        (em.classes[u].len == em.classes[next.?].len and em.rank[u] < em.rank[next.?])) next = u;
                }
                if (lower >= em.best_cost) return;
                const u = next orelse {
                    try em.runSchedule(chosen, required);
                    return;
                };
                for (em.options(u, null), 0..) |cand, ci| {
                    if (em.owner.config.max_choice_branches != 0 and em.branches >= em.owner.config.max_choice_branches) {
                        em.limited = true;
                        return;
                    }
                    em.branches += 1;
                    const previous = try em.allocator.dupe(bool, required);
                    chosen[u] = em.classes[u].start + @as(u32, @intCast(ci));
                    for (cand.children) |ch| required[ch] = true;
                    try em.branch(chosen, required, cost + cand.cost);
                    @memcpy(required, previous);
                    chosen[u] = invalid;
                }
            }
        };

        pub fn extract(self: *const Self, roots: []const Id) PeakExtractError!Result {
            if (!self.egraph.clean) return error.EGraphNotClean;
            if (roots.len == 0) return error.NoAcyclicExtraction;
            var arena = std.heap.ArenaAllocator.init(self.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            const values = self.egraph.classValues();
            const ids = self.egraph.classIds();
            const slot_to_local = try a.alloc(u32, values.len);
            @memset(slot_to_local, invalid);
            var slots: std.ArrayList(usize) = .empty;
            const local_roots = try a.alloc(u32, roots.len);
            for (roots, 0..) |r, ri| {
                const slot = self.egraph.classSlot(r) orelse return error.NoAcyclicExtraction;
                if (slot_to_local[slot] == invalid) {
                    slot_to_local[slot] = @intCast(slots.items.len);
                    try slots.append(a, slot);
                }
                local_roots[ri] = slot_to_local[slot];
            }
            var cursor: usize = 0;
            while (cursor < slots.items.len) : (cursor += 1) {
                const slot = slots.items[cursor];
                for (values[slot].nodes.items) |*node| {
                    const cost = try costF64(self.cost_fn, node);
                    if (!std.math.isFinite(cost)) continue;
                    var valid = true;
                    for (node.children()) |ch| {
                        const cs = self.egraph.classSlot(ch) orelse {
                            valid = false;
                            break;
                        };
                        if (cs == slot) {
                            valid = false;
                            break;
                        }
                    }
                    if (!valid) continue;
                    for (node.children()) |ch| {
                        const cs = self.egraph.classSlot(ch).?;
                        if (slot_to_local[cs] == invalid) {
                            slot_to_local[cs] = @intCast(slots.items.len);
                            try slots.append(a, cs);
                        }
                    }
                }
                if (slots.items.len > self.config.max_vertices) return error.GraphTooLarge;
            }
            const n = slots.items.len;
            const classes = try a.alloc(Class, n);
            const is_root = try a.alloc(bool, n);
            @memset(is_root, false);
            for (local_roots) |r| is_root[r] = true;
            var cands: std.ArrayList(Cand) = .empty;
            var edges: std.ArrayList([2]u32) = .empty;
            var same_dependencies = true;
            for (slots.items, 0..) |slot, u| {
                classes[u] = .{ .slot = slot, .start = @intCast(cands.items.len), .len = 0 };
                for (values[slot].nodes.items, 0..) |*node, ni| {
                    const cost = try costF64(self.cost_fn, node);
                    if (!std.math.isFinite(cost)) continue;
                    var children: std.ArrayList(u32) = .empty;
                    var valid = true;
                    for (node.children()) |ch| {
                        const cs = self.egraph.classSlot(ch) orelse {
                            valid = false;
                            break;
                        };
                        if (cs == slot) {
                            valid = false;
                            break;
                        }
                        const v = slot_to_local[cs];
                        if (v == invalid) {
                            valid = false;
                            break;
                        }
                        if (std.mem.indexOfScalar(u32, children.items, v) == null) try children.append(a, v);
                    }
                    if (!valid) continue;
                    std.mem.sort(u32, children.items, {}, std.sort.asc(u32));
                    const out = try outputBytes(CF, self.cost_fn, node);
                    const scratch = try scratchBytes(CF, self.cost_fn, node);
                    if (classes[u].len > 0 and !std.mem.eql(u32, cands.items[classes[u].start].children, children.items)) same_dependencies = false;
                    const alias_arg = try inPlaceInput(CF, self.cost_fn, node);
                    const required_alias = requiresInPlace(CF, self.cost_fn, node);
                    if (required_alias and alias_arg == null) return error.InvalidMemoryModel;
                    const alias = if (alias_arg) |arg| slot_to_local[self.egraph.classSlot(node.children()[arg]).?] else null;
                    try cands.append(a, .{ .u = @intCast(u), .node_idx = @intCast(ni), .cost = cost, .output = out, .scratch = scratch, .children = children.items, .alias = alias, .alias_arg = alias_arg, .requires_alias = required_alias });
                    classes[u].len += 1;
                    for (children.items, 0..) |ch, ci| {
                        try edges.append(a, .{ @intCast(u), ch });
                        for (children.items[ci + 1 ..]) |other| try edges.append(a, .{ ch, other });
                    }
                }
                if (classes[u].len == 0) same_dependencies = false;
            }
            var ordering = try tw.minFillOrdering(self.allocator, n, edges.items);
            defer ordering.deinit(self.allocator);
            var engine = Engine{ .owner = self, .allocator = a, .classes = classes, .cands = cands.items, .is_root = is_root, .rank = ordering.rank };
            const active = try a.alloc(bool, n);
            if (same_dependencies) {
                @memset(active, true);
                try engine.runSchedule(null, active);
            } else {
                @memset(active, false);
                for (local_roots) |r| active[r] = true;
                const chosen = try a.alloc(u32, n);
                @memset(chosen, invalid);
                try engine.branch(chosen, active, 0);
            }
            if (!std.math.isFinite(engine.best_cost)) {
                if (engine.limited) return error.SearchLimitExceeded;
                if (!engine.saw_acyclic) return error.NoAcyclicExtraction;
                return error.InfeasibleBudget;
            }
            var dag = lang.DagExpr(Language){};
            errdefer dag.deinit(self.allocator);
            const emitted = try a.alloc(Id, n);
            @memset(emitted, Id.invalid);
            for (engine.best_steps) |step| {
                const info = classes[step.u];
                const cand = cands.items[step.cand];
                try dag.nodes.ensureUnusedCapacity(self.allocator, 1);
                try dag.eclass_ids.ensureUnusedCapacity(self.allocator, 1);
                var copy = try lang.cloneNode(Language, values[info.slot].nodes.items[cand.node_idx], self.allocator);
                errdefer lang.deinitNode(Language, &copy, self.allocator);
                for (copy.childrenMut()) |*ch| {
                    const cs = self.egraph.classSlot(ch.*) orelse return error.InvalidGraph;
                    const local = slot_to_local[cs];
                    if (local == invalid or !emitted[local].isValid()) return error.InvalidSchedule;
                    ch.* = emitted[local];
                }
                const did = Id.fromIndex(dag.nodes.items.len);
                dag.nodes.appendAssumeCapacity(copy);
                dag.eclass_ids.appendAssumeCapacity(ids[info.slot]);
                emitted[step.u] = did;
            }
            try dag.roots.ensureTotalCapacity(self.allocator, roots.len);
            for (local_roots) |r| dag.roots.appendAssumeCapacity(emitted[r]);
            const schedule = try self.allocator.alloc(Id, dag.nodes.items.len);
            errdefer self.allocator.free(schedule);
            for (schedule, 0..) |*s, i| s.* = Id.fromIndex(i);
            const aliases = try self.allocator.alloc(?u32, dag.nodes.items.len);
            errdefer self.allocator.free(aliases);
            for (engine.best_steps, 0..) |step, i| aliases[i] = if (step.aliased) cands.items[step.cand].alias_arg else null;
            const verified = try verifyPeakScheduleWithAliases(Language, CF, self.allocator, self.cost_fn, &dag, schedule, aliases);
            if (verified != engine.best_peak or verified > self.config.memory_budget) return error.InvalidMemoryModel;
            return .{ .dag = dag, .schedule = schedule, .alias_inputs = aliases, .cost = engine.best_cost, .peak_bytes = verified, .treewidth = ordering.treewidth, .search_states = engine.states, .choice_branches = engine.branches, .max_live_frontier = engine.frontier, .is_exact = !engine.limited };
        }
    };
}

pub fn extractPeakMemoryOptimal(
    comptime Language: type,
    comptime Analysis: type,
    comptime CF: type,
    allocator: Allocator,
    graph: *const eg_mod.EGraph(Language, Analysis),
    cost_fn: *const CF,
    roots: []const Id,
    config: PeakMemoryConfig,
) PeakExtractError!PeakMemoryDagExtractor(Language, Analysis, CF).Result {
    return PeakMemoryDagExtractor(Language, Analysis, CF).init(allocator, graph, cost_fn, config).extract(roots);
}
