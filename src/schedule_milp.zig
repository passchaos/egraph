//! Solver-neutral, bounded time-indexed MILP for a FIXED integer-duration DAG.
//! Two non-preemptive lanes, integer start times, zero transfer delay, no release times.
//! No enode choice, memory/register/liveness/aliasing model or MILP optimality proof.
//! Default egraph never imports a solver. A sink/callback is supplied by the consumer.
const std = @import("std");
const Allocator = std.mem.Allocator;
pub const max_tasks = 16;
pub const max_horizon = 64;
pub const tolerance: f64 = 1e-7;
pub const Task = struct {
    duration: u16,
    lane_mask: u8 = 3,
    output_bytes: u64 = 0,
    scratch_bytes: u64 = 0,
    output_regs: u32 = 0,
    scratch_regs: u32 = 0,
};
pub const Dependency = struct { before: u16, after: u16 };
pub const Requirements = struct {
    lanes: u8 = 2,
    memory_budget: ?u64 = null,
    register_budget: ?u32 = null,
    max_live_values: ?u32 = null,
    output_liveness: bool = false,
    in_place: bool = false,
    preemption: bool = false,
    shared_lane_resource: bool = false,
};
pub const Problem = struct { tasks: []const Task, dependencies: []const Dependency = &.{}, requirements: Requirements = .{} };
pub const Config = struct { horizon: ?u16 = null };
pub const Operation = struct { task: u16, lane: u8, start: u16 };
pub const Variable = struct { kind: enum { binary, integer }, lower: i64, upper: i64, cost: i64 };
pub const Term = struct { variable: u32, coefficient: i64 };
pub const Row = struct { terms: []Term, lower: i64, upper: i64 };
pub const Choice = struct { task: u16, lane: u8, start: u16, variable: u32 };
pub const Status = enum { numerical_optimal, infeasible, unbounded, node_limit, time_limit, unknown };
pub const Reply = struct {
    allocator: Allocator,
    status: Status,
    values: []f64,
    objective: f64,
    pub fn deinit(self: *Reply) void {
        self.allocator.free(self.values);
        self.* = undefined;
    }
};
pub const Schedule = struct {
    allocator: Allocator,
    operations: []Operation,
    makespan: u16,
    witness_validated: bool = true,
    numerical_optimal: bool = true,
    is_exact: bool = false,
    search_complete: bool = false,
    pub fn deinit(self: *Schedule) void {
        self.allocator.free(self.operations);
        self.* = undefined;
    }
};

pub fn validateProblem(p: Problem, config: Config) !u16 {
    if (p.tasks.len == 0 or p.tasks.len > max_tasks) return error.TaskLimit;
    const r = p.requirements;
    if (r.lanes != 2) return error.UnsupportedLanes;
    if (r.memory_budget != null or r.register_budget != null or r.max_live_values != null or
        r.output_liveness or r.in_place or r.shared_lane_resource) return error.UnsupportedResources;
    if (r.preemption) return error.UnsupportedPreemption;
    var sum: u32 = 0;
    for (p.tasks) |t| {
        if (t.duration == 0) return error.InvalidDuration;
        if (t.lane_mask == 0 or t.lane_mask > 3) return error.InvalidLaneMask;
        if (t.output_bytes != 0 or t.scratch_bytes != 0 or t.output_regs != 0 or t.scratch_regs != 0) return error.UnsupportedResources;
        sum += t.duration;
    }
    const horizon: u32 = config.horizon orelse sum;
    if (horizon == 0 or horizon > max_horizon) return error.HorizonLimit;
    var incoming: [max_tasks]u16 = @splat(0);
    for (p.dependencies, 0..) |d, i| {
        if (d.before >= p.tasks.len or d.after >= p.tasks.len or d.before == d.after) return error.InvalidDependency;
        for (p.dependencies[0..i]) |old| if (old.before == d.before and old.after == d.after) return error.DuplicateDependency;
        incoming[d.after] += 1;
    }
    var removed: [max_tasks]bool = @splat(false);
    for (0..p.tasks.len) |_| {
        var next: ?usize = null;
        for (0..p.tasks.len) |i| if (!removed[i] and incoming[i] == 0) {
            next = i;
            break;
        };
        const i = next orelse return error.CyclicDag;
        removed[i] = true;
        for (p.dependencies) |d| if (d.before == i) {
            incoming[d.after] -= 1;
        };
    }
    return @intCast(horizon);
}

/// Independent integer witness check; does not use exported MILP rows or solver feasibility.
pub fn validateWitness(p: Problem, horizon: u16, ops: []const Operation, claimed_makespan: u16) !void {
    _ = try validateProblem(p, .{ .horizon = horizon });
    if (ops.len != p.tasks.len) return error.InvalidWitness;
    var seen: [max_tasks]bool = @splat(false);
    var by_task: [max_tasks]Operation = undefined;
    var mk: u32 = 0;
    for (ops) |op| {
        if (op.task >= p.tasks.len or seen[op.task] or op.lane >= 2) return error.InvalidWitness;
        if (p.tasks[op.task].lane_mask & (@as(u8, 1) << @intCast(op.lane)) == 0) return error.InvalidWitness;
        const end = @as(u32, op.start) + p.tasks[op.task].duration;
        if (end > horizon) return error.InvalidWitness;
        mk = @max(mk, end);
        seen[op.task] = true;
        by_task[op.task] = op;
    }
    for (p.dependencies) |d| if (@as(u32, by_task[d.before].start) + p.tasks[d.before].duration > by_task[d.after].start) return error.DependencyViolation;
    for (ops, 0..) |a, i| for (ops[0..i]) |b| {
        if (a.lane == b.lane and a.start < @as(u32, b.start) + p.tasks[b.task].duration and
            b.start < @as(u32, a.start) + p.tasks[a.task].duration) return error.LaneOverlap;
    };
    if (mk != claimed_makespan) return error.ObjectiveMismatch;
}

pub const Export = struct {
    allocator: Allocator,
    tasks: []Task = &.{},
    dependencies: []Dependency = &.{},
    requirements: Requirements,
    horizon: u16,
    choices: std.ArrayList(Choice) = .empty,
    rows: std.ArrayList(Row) = .empty,
    pub fn deinit(self: *Export) void {
        for (self.rows.items) |r| self.allocator.free(r.terms);
        self.rows.deinit(self.allocator);
        self.choices.deinit(self.allocator);
        self.allocator.free(self.tasks);
        self.allocator.free(self.dependencies);
        self.* = undefined;
    }
    pub fn problem(self: *const Export) Problem {
        return .{ .tasks = self.tasks, .dependencies = self.dependencies, .requirements = self.requirements };
    }
    pub fn makespanVariable(self: *const Export) u32 {
        return @intCast(self.choices.items.len);
    }
    pub fn variableCount(self: *const Export) usize {
        return self.choices.items.len + 1;
    }
    fn row(self: *Export, terms: []const Term, lower: i64, upper: i64) !void {
        const owned = try self.allocator.dupe(Term, terms);
        errdefer self.allocator.free(owned);
        try self.rows.append(self.allocator, .{ .terms = owned, .lower = lower, .upper = upper });
    }
    /// Sink: addVariable(Variable)!usize, addRow([]const Term,i64,i64)!void.
    /// Requires an empty sink. On error the consumer must discard its partially built sink.
    pub fn exportTo(self: *const Export, sink: anytype) !void {
        for (0..self.choices.items.len) |i| if (try sink.addVariable(.{ .kind = .binary, .lower = 0, .upper = 1, .cost = 0 }) != i) return error.VariableIdMismatch;
        if (try sink.addVariable(.{ .kind = .integer, .lower = 0, .upper = self.horizon, .cost = 1 }) != self.makespanVariable()) return error.VariableIdMismatch;
        for (self.rows.items) |r| try sink.addRow(r.terms, r.lower, r.upper);
    }
    pub fn accept(self: *const Export, g: Allocator, reply: *const Reply) !Schedule {
        switch (reply.status) {
            .numerical_optimal => {},
            .infeasible => return error.SolverInfeasible,
            .unbounded => return error.SolverUnbounded,
            .node_limit, .time_limit => return error.SearchLimitExceeded,
            .unknown => return error.UntrustedStatus,
        }
        if (reply.values.len != self.variableCount()) return error.InvalidAssignment;
        const integers = try g.alloc(i64, reply.values.len);
        defer g.free(integers);
        for (reply.values, 0..) |value, i| {
            const upper: f64 = if (i == self.makespanVariable()) @floatFromInt(self.horizon) else 1;
            if (!std.math.isFinite(value) or value < -tolerance or value > upper + tolerance or @abs(value - @round(value)) > tolerance) return error.InvalidAssignment;
            integers[i] = @intFromFloat(@round(value));
        }
        for (self.rows.items) |r| {
            var sum: i128 = 0;
            for (r.terms) |t| {
                if (t.variable >= integers.len) return error.InvalidAssignment;
                sum += @as(i128, t.coefficient) * integers[t.variable];
            }
            if (sum < r.lower or sum > r.upper) return error.RowViolation;
        }
        const ops = try g.alloc(Operation, self.tasks.len);
        errdefer g.free(ops);
        var count: usize = 0;
        for (self.choices.items) |c| if (integers[c.variable] == 1) {
            if (count == ops.len) return error.InvalidAssignment;
            ops[count] = .{ .task = c.task, .lane = c.lane, .start = c.start };
            count += 1;
        };
        const mk: u16 = @intCast(integers[self.makespanVariable()]);
        if (!std.math.isFinite(reply.objective) or @abs(reply.objective - @as(f64, @floatFromInt(mk))) > tolerance) return error.ObjectiveMismatch;
        try validateWitness(self.problem(), self.horizon, ops[0..count], mk);
        return .{ .allocator = g, .operations = ops, .makespan = mk };
    }
    /// Callback: solve(Allocator,*const Export)!Reply; transfers owned values to this call.
    /// Numerical optimal status NEVER sets proof-backed exact/search-complete flags.
    pub fn solveWith(self: *const Export, g: Allocator, callback: anytype) !Schedule {
        var reply = try callback.solve(g, self);
        defer reply.deinit();
        return self.accept(g, &reply);
    }
};

pub fn encode(g: Allocator, p: Problem, config: Config) !Export {
    const horizon = try validateProblem(p, config);
    var e = Export{ .allocator = g, .requirements = p.requirements, .horizon = horizon };
    errdefer e.deinit();
    e.tasks = try g.dupe(Task, p.tasks);
    e.dependencies = try g.dupe(Dependency, p.dependencies);
    for (e.tasks, 0..) |t, i| {
        if (t.duration > horizon) continue; // Empty exactly-one row makes the bounded model infeasible.
        for (0..2) |lane| {
            if (t.lane_mask & (@as(u8, 1) << @intCast(lane)) == 0) continue;
            for (0..horizon - t.duration + 1) |start| try e.choices.append(g, .{ .task = @intCast(i), .lane = @intCast(lane), .start = @intCast(start), .variable = @intCast(e.choices.items.len) });
        }
    }
    var terms: std.ArrayList(Term) = .empty;
    defer terms.deinit(g);
    for (e.tasks, 0..) |_, i| {
        terms.clearRetainingCapacity();
        for (e.choices.items) |c| if (c.task == i) {
            try terms.append(g, .{ .variable = c.variable, .coefficient = 1 });
        };
        try e.row(terms.items, 1, 1);
    }
    for (e.dependencies) |d| {
        terms.clearRetainingCapacity();
        for (e.choices.items) |c| {
            if (c.task == d.after) try terms.append(g, .{ .variable = c.variable, .coefficient = c.start });
            if (c.task == d.before) try terms.append(g, .{ .variable = c.variable, .coefficient = -@as(i64, c.start) });
        }
        try e.row(terms.items, e.tasks[d.before].duration, horizon);
    }
    for (0..2) |lane| for (0..horizon) |tick| {
        terms.clearRetainingCapacity();
        for (e.choices.items) |c| if (c.lane == lane and c.start <= tick and tick < @as(u32, c.start) + e.tasks[c.task].duration) {
            try terms.append(g, .{ .variable = c.variable, .coefficient = 1 });
        };
        try e.row(terms.items, 0, 1);
    };
    for (e.tasks, 0..) |t, i| {
        terms.clearRetainingCapacity();
        try terms.append(g, .{ .variable = e.makespanVariable(), .coefficient = 1 });
        for (e.choices.items) |c| if (c.task == i) {
            try terms.append(g, .{ .variable = c.variable, .coefficient = -(@as(i64, c.start) + t.duration) });
        };
        try e.row(terms.items, 0, horizon);
    }
    return e;
}
