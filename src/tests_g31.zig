const std = @import("std");
const testing = std.testing;
const m = @import("schedule_milp.zig");
const tasks = [_]m.Task{ .{ .duration = 1, .lane_mask = 1 }, .{ .duration = 1, .lane_mask = 2 } };
const Callback = struct {
    status: m.Status = .numerical_optimal,
    pub fn solve(self: @This(), g: std.mem.Allocator, e: *const m.Export) !m.Reply {
        const values = try g.alloc(f64, e.variableCount());
        @memset(values, 0);
        for (e.choices.items) |c| if (c.start == 0) {
            values[c.variable] = 1;
        };
        values[e.makespanVariable()] = 1;
        return .{ .allocator = g, .status = self.status, .values = values, .objective = 1 };
    }
};
fn fixture(g: std.mem.Allocator) !void {
    var input = tasks;
    var e = try m.encode(g, .{ .tasks = &input }, .{});
    defer e.deinit();
    input[0].duration = 9; // Export owns its source snapshot.
    var result = try e.solveWith(g, Callback{});
    defer result.deinit();
    try testing.expectEqual(@as(u16, 1), result.makespan);
    try testing.expect(result.witness_validated and result.numerical_optimal);
    try testing.expect(!result.is_exact and !result.search_complete);
}
test "G31 native owned export, generic callback, honest flags and exhaustive OOM" {
    try fixture(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, fixture, .{});
}
test "G31 native rejects unsupported resources and invalid graph contracts" {
    const p = m.Problem{ .tasks = &tasks };
    try testing.expectError(error.UnsupportedResources, m.validateProblem(.{ .tasks = &tasks, .requirements = .{ .memory_budget = 0 } }, .{}));
    try testing.expectError(error.UnsupportedResources, m.validateProblem(.{ .tasks = &tasks, .requirements = .{ .register_budget = 1 } }, .{}));
    try testing.expectError(error.UnsupportedResources, m.validateProblem(.{ .tasks = &tasks, .requirements = .{ .max_live_values = 1 } }, .{}));
    try testing.expectError(error.UnsupportedResources, m.validateProblem(.{ .tasks = &tasks, .requirements = .{ .in_place = true } }, .{}));
    try testing.expectError(error.UnsupportedResources, m.validateProblem(.{ .tasks = &tasks, .requirements = .{ .output_liveness = true } }, .{}));
    try testing.expectError(error.UnsupportedResources, m.validateProblem(.{ .tasks = &tasks, .requirements = .{ .shared_lane_resource = true } }, .{}));
    try testing.expectError(error.UnsupportedPreemption, m.validateProblem(.{ .tasks = &tasks, .requirements = .{ .preemption = true } }, .{}));
    try testing.expectError(error.UnsupportedLanes, m.validateProblem(.{ .tasks = &tasks, .requirements = .{ .lanes = 3 } }, .{}));
    try testing.expectError(error.UnsupportedResources, m.validateProblem(.{ .tasks = &.{.{ .duration = 1, .output_bytes = 1 }} }, .{}));
    try testing.expectError(error.InvalidDuration, m.validateProblem(.{ .tasks = &.{.{ .duration = 0 }} }, .{}));
    try testing.expectError(error.InvalidLaneMask, m.validateProblem(.{ .tasks = &.{.{ .duration = 1, .lane_mask = 4 }} }, .{}));
    try testing.expectError(error.InvalidDependency, m.validateProblem(.{ .tasks = &tasks, .dependencies = &.{.{ .before = 0, .after = 2 }} }, .{}));
    try testing.expectError(error.DuplicateDependency, m.validateProblem(.{ .tasks = &tasks, .dependencies = &.{ .{ .before = 0, .after = 1 }, .{ .before = 0, .after = 1 } } }, .{}));
    try testing.expectError(error.CyclicDag, m.validateProblem(.{ .tasks = &tasks, .dependencies = &.{ .{ .before = 0, .after = 1 }, .{ .before = 1, .after = 0 } } }, .{}));
    try testing.expectError(error.HorizonLimit, m.validateProblem(p, .{ .horizon = 65 }));
    try testing.expectError(error.HorizonLimit, m.validateProblem(.{ .tasks = &.{.{ .duration = 65 }} }, .{}));
    const many = [_]m.Task{.{ .duration = 1 }} ** 17;
    try testing.expectError(error.TaskLimit, m.validateProblem(.{ .tasks = &many }, .{}));
    try testing.expectEqual(@as(u16, 2), try m.validateProblem(.{ .tasks = &tasks, .dependencies = &.{.{ .before = 1, .after = 0 }} }, .{}));
}
test "G31 native independent physical witness rejects overlap, dependencies and tampering" {
    const flexible = [_]m.Task{ .{ .duration = 1 }, .{ .duration = 1 } };
    const p = m.Problem{ .tasks = &flexible };
    const valid = [_]m.Operation{ .{ .task = 0, .lane = 0, .start = 0 }, .{ .task = 1, .lane = 1, .start = 0 } };
    try m.validateWitness(p, 2, &valid, 1);
    var bad = valid;
    bad[1].lane = 0;
    try testing.expectError(error.LaneOverlap, m.validateWitness(p, 2, &bad, 1));
    try testing.expectError(error.DependencyViolation, m.validateWitness(.{ .tasks = &flexible, .dependencies = &.{.{ .before = 0, .after = 1 }} }, 2, &valid, 1));
    bad = valid;
    bad[1].task = 0;
    try testing.expectError(error.InvalidWitness, m.validateWitness(p, 2, &bad, 1));
    bad = valid;
    bad[1].start = 2;
    try testing.expectError(error.InvalidWitness, m.validateWitness(p, 2, &bad, 1));
    try testing.expectError(error.ObjectiveMismatch, m.validateWitness(p, 2, &valid, 2));
    bad = valid;
    bad[0].lane = 1;
    try testing.expectError(error.InvalidWitness, m.validateWitness(.{ .tasks = &tasks }, 2, &bad, 1));
}
test "G31 native numerical replies reject fractional, nonfinite, infeasible and limit statuses" {
    var e = try m.encode(testing.allocator, .{ .tasks = &tasks }, .{});
    defer e.deinit();
    var reply = try (Callback{}).solve(testing.allocator, &e);
    defer reply.deinit();
    const old = reply.values[0];
    reply.values[0] = 0.25;
    try testing.expectError(error.InvalidAssignment, e.accept(testing.allocator, &reply));
    reply.values[0] = std.math.nan(f64);
    try testing.expectError(error.InvalidAssignment, e.accept(testing.allocator, &reply));
    reply.values[0] = old;
    reply.objective = 2;
    try testing.expectError(error.ObjectiveMismatch, e.accept(testing.allocator, &reply));
    reply.objective = 1;
    reply.values[0] = 0;
    try testing.expectError(error.RowViolation, e.accept(testing.allocator, &reply));
    for ([_]m.Status{ .infeasible, .unbounded, .node_limit, .time_limit, .unknown }) |status| {
        const expected = switch (status) {
            .infeasible => error.SolverInfeasible,
            .unbounded => error.SolverUnbounded,
            .node_limit, .time_limit => error.SearchLimitExceeded,
            else => error.UntrustedStatus,
        };
        try testing.expectError(expected, e.solveWith(testing.allocator, Callback{ .status = status }));
    }
}
test "G31 native sink IDs, integer model rows and infeasible bounded domains" {
    const Sink = struct {
        variables: usize = 0,
        rows: usize = 0,
        offset: usize = 0,
        pub fn addVariable(self: *@This(), v: m.Variable) !usize {
            try testing.expect(v.lower == 0 and v.upper >= 1);
            const id = self.variables + self.offset;
            self.variables += 1;
            return id;
        }
        pub fn addRow(self: *@This(), terms: []const m.Term, lo: i64, hi: i64) !void {
            try testing.expect(lo <= hi);
            for (terms) |t| try testing.expect(t.variable < self.variables);
            self.rows += 1;
        }
    };
    var e = try m.encode(testing.allocator, .{ .tasks = &tasks }, .{});
    defer e.deinit();
    var sink = Sink{};
    try e.exportTo(&sink);
    try testing.expectEqual(e.variableCount(), sink.variables);
    try testing.expectEqual(e.rows.items.len, sink.rows);
    var bad = Sink{ .offset = 1 };
    try testing.expectError(error.VariableIdMismatch, e.exportTo(&bad));
    var bounded = try m.encode(testing.allocator, .{ .tasks = &.{.{ .duration = 2 }} }, .{ .horizon = 1 });
    defer bounded.deinit();
    try testing.expectEqual(@as(usize, 1), bounded.variableCount());
    try testing.expectEqual(@as(usize, 0), bounded.rows.items[0].terms.len);
    try testing.expectEqual(@as(i64, 1), bounded.rows.items[0].lower);
}

test "G31 native exhaustive two-task integer domains agree with independent scheduling constraints" {
    const g = testing.allocator;
    for (1..3) |da| for (1..3) |db| for (1..4) |ma| for (1..4) |mb| for (0..3) |edge| {
        const ts = [_]m.Task{ .{ .duration = @intCast(da), .lane_mask = @intCast(ma) }, .{ .duration = @intCast(db), .lane_mask = @intCast(mb) } };
        const ds = [_]m.Dependency{.{ .before = if (edge == 2) 1 else 0, .after = if (edge == 2) 0 else 1 }};
        for (1..da + db + 1) |h| {
            var e = try m.encode(g, .{ .tasks = &ts, .dependencies = if (edge == 0) &.{} else &ds }, .{ .horizon = @intCast(h) });
            defer e.deinit();
            const values = try g.alloc(i64, e.variableCount());
            defer g.free(values);
            var feasible: usize = 0;
            for (e.choices.items) |a| {
                if (a.task != 0) continue;
                for (e.choices.items) |b| {
                    if (b.task != 1) continue;
                    const ae = @as(usize, a.start) + da;
                    const be = @as(usize, b.start) + db;
                    const physical = (a.lane != b.lane or ae <= b.start or be <= a.start) and
                        (edge == 0 or (edge == 1 and ae <= b.start) or (edge == 2 and be <= a.start));
                    @memset(values, 0);
                    values[a.variable] = 1;
                    values[b.variable] = 1;
                    values[e.makespanVariable()] = @intCast(@max(ae, be));
                    var model_feasible = true;
                    for (e.rows.items) |r| {
                        var lhs: i64 = 0;
                        for (r.terms) |t| lhs += t.coefficient * values[t.variable];
                        if (lhs < r.lower or lhs > r.upper) model_feasible = false;
                    }
                    try testing.expectEqual(physical, model_feasible);
                    if (physical) feasible += 1;
                }
            }
            if (h == da + db) try testing.expect(feasible > 0);
        }
    };
}
