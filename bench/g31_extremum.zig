//! OPTIONAL consumer. Compile only through run_g31.sh with a qualified immutable pin.
const std = @import("std");
const eg = @import("egraph");
const ex = @import("extremum");
const provenance = @import("g31_provenance");
const m = eg.schedule_milp;
const oracle = @import("g31_oracle.zig");
const Allocator = std.mem.Allocator;
const Backend = struct {
    options: ex.milp.Options = .{ .max_nodes = 10000, .strong_candidates = 0, .pump_iterations = 0, .cuts = true },
    nodes: usize = 0,
    cuts: usize = 0,
    const Sink = struct {
        model: *ex.Model,
        pub fn addVariable(self: *@This(), v: m.Variable) !usize {
            return switch (v.kind) {
                .binary => self.model.addBinary(@floatFromInt(v.cost)),
                .integer => self.model.addInteger(@floatFromInt(v.lower), @floatFromInt(v.upper), @floatFromInt(v.cost)),
            };
        }
        pub fn addRow(self: *@This(), terms: []const m.Term, lo: i64, hi: i64) !void {
            const converted = try self.model.allocator.alloc(ex.model.Term, terms.len);
            defer self.model.allocator.free(converted);
            for (terms, converted) |t, *dst| dst.* = .{ .variable = t.variable, .coefficient = @floatFromInt(t.coefficient) };
            _ = try self.model.addConstraint(converted, @floatFromInt(lo), @floatFromInt(hi));
        }
    };
    pub fn solve(self: *@This(), g: Allocator, exported: *const m.Export) !m.Reply {
        var model = ex.Model.init(g);
        defer model.deinit();
        var sink = Sink{ .model = &model };
        try exported.exportTo(&sink);
        const result = try model.solveMilp(self.options);
        self.nodes = result.nodes;
        self.cuts = result.cuts;
        // MILP Solution owns only x. Transfer it to Reply, freed by solveWith/caller.
        return .{ .allocator = g, .values = result.x, .objective = result.objective, .status = switch (result.status) {
            .optimal => .numerical_optimal,
            .infeasible => .infeasible,
            .unbounded => .unbounded,
            .node_limit => .node_limit,
        } };
    }
};
const trap_tasks = [_]m.Task{ .{ .duration = 2, .lane_mask = 1 }, .{ .duration = 1, .lane_mask = 1 }, .{ .duration = 3, .lane_mask = 2 } };
const trap_edges = [_]m.Dependency{.{ .before = 1, .after = 2 }};
const balanced_tasks = [_]m.Task{ .{ .duration = 2 }, .{ .duration = 2 }, .{ .duration = 2 } };
const fork_tasks = [_]m.Task{ .{ .duration = 1, .lane_mask = 1 }, .{ .duration = 2 }, .{ .duration = 1, .lane_mask = 2 } };
const fork_edges = [_]m.Dependency{ .{ .before = 0, .after = 1 }, .{ .before = 0, .after = 2 } };
const Case = struct { name: []const u8, problem: m.Problem };
const cases = [_]Case{
    .{ .name = "fifo-trap", .problem = .{ .tasks = &trap_tasks, .dependencies = &trap_edges } },
    .{ .name = "three-flexible", .problem = .{ .tasks = &balanced_tasks } },
    .{ .name = "fork-affinity", .problem = .{ .tasks = &fork_tasks, .dependencies = &fork_edges } },
};
fn checkProvenance() !void {
    if (!provenance.qualified or
        !std.mem.eql(u8, provenance.commit, "1e1b9931399d812130e1a7466856f3133f9fed8c") or
        !std.mem.eql(u8, provenance.archive_sha256, "ad833614f92c36bf9fdc665ecb659ceae9ed795c737f703c6587ed0c6ef62caf") or
        !std.mem.eql(u8, ex.version, "0.1.1") or
        !std.mem.eql(u8, ex.version, provenance.version)) return error.UnqualifiedSolver;
}
fn currentCandidate(g: Allocator, p: m.Problem) !f64 {
    const Node = eg.dsl.DynNode;
    const CF = struct {
        pub const Cost = f64;
        tasks: []const m.Task,
        pub fn nodeCost(self: *const @This(), node: *const Node) f64 {
            return if (node.op == 1) 0 else @floatFromInt(self.tasks[@intCast(node.payload)].duration);
        }
        pub fn outputBytes(_: *const @This(), _: *const Node) u64 {
            return 0;
        }
        pub fn streamMask(self: *const @This(), node: *const Node) u8 {
            return if (node.op == 1) 3 else self.tasks[@intCast(node.payload)].lane_mask;
        }
    };
    if (p.tasks.len > Node.max_arity) return error.ComparatorLimit;
    var graph = eg.EGraph(Node, eg.NoAnalysis).init(g);
    defer graph.deinit();
    var ids: [Node.max_arity]eg.Id = undefined;
    for (p.tasks, 0..) |_, i| {
        var node = Node{ .op = 0, .payload = @intCast(i) };
        for (p.dependencies) |d| if (d.after == i) {
            if (d.before >= i or node.arity == Node.max_arity) return error.ComparatorOrder;
            node.children_buf[node.arity] = ids[d.before];
            node.arity += 1;
        };
        ids[i] = try graph.add(node);
    }
    // Zero-duration completion root adds no work: C >= every task finish is identical.
    var completion = Node{ .op = 1, .arity = @intCast(p.tasks.len) };
    for (ids[0..p.tasks.len], 0..) |id, i| completion.children_buf[i] = id;
    const root = try graph.add(completion);
    _ = try graph.rebuild();
    const cf = CF{ .tasks = p.tasks };
    var result = try eg.extractHybridHwPareto(Node, eg.NoAnalysis, CF, g, &graph, &cf, &.{root}, .{});
    defer result.deinit(g);
    var best = std.math.inf(f64);
    for (result.points) |point| {
        _ = try eg.verifyHybridHwSchedule(Node, CF, g, &point.dag, point.schedule, &cf, 2);
        best = @min(best, point.makespan);
    }
    if (!std.math.isFinite(best)) return error.CandidateUnavailable;
    return best;
}
fn nowNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}
test "G31 extremum published provenance, actual makespan versus exhaustive oracle and current candidate" {
    try checkProvenance();
    for (cases) |case| {
        var exported = try m.encode(std.testing.allocator, case.problem, .{});
        defer exported.deinit();
        var backend = Backend{};
        var result = try exported.solveWith(std.testing.allocator, &backend);
        defer result.deinit();
        const exact = try oracle.enumerate(case.problem, exported.horizon);
        try std.testing.expectEqual(exact.makespan.?, result.makespan);
        const candidate = try currentCandidate(std.testing.allocator, case.problem);
        try std.testing.expect(candidate >= @as(f64, @floatFromInt(result.makespan)));
        try std.testing.expect(result.witness_validated and !result.is_exact and !result.search_complete);
    }
    try std.testing.expectEqual(@as(u16, 4), (try oracle.enumerate(cases[0].problem, 6)).makespan.?);
    try std.testing.expectEqual(@as(u16, 6), try oracle.fifo(cases[0].problem, 6));
}
test "G31 extremum rejects actual infeasible and limited solves and tampered actual assignments" {
    try checkProvenance();
    const g = std.testing.allocator;
    var exported = try m.encode(g, cases[0].problem, .{});
    defer exported.deinit();
    var backend = Backend{};
    var reply = try backend.solve(g, &exported);
    defer reply.deinit();
    try std.testing.expectEqual(m.Status.numerical_optimal, reply.status);
    const original = try g.dupe(f64, reply.values);
    defer g.free(original);
    reply.values[0] = std.math.nan(f64);
    try std.testing.expectError(error.InvalidAssignment, exported.accept(g, &reply));
    @memcpy(reply.values, original);
    reply.values[0] = 0.25;
    try std.testing.expectError(error.InvalidAssignment, exported.accept(g, &reply));
    @memcpy(reply.values, original);
    // Tamper actual returned binary selections to force a lane collision.
    for (exported.choices.items) |c| if (c.task < 2) {
        reply.values[c.variable] = if (c.start == 0) 1 else 0;
    };
    try std.testing.expectError(error.RowViolation, exported.accept(g, &reply));
    @memcpy(reply.values, original);
    // Then force the dependent C task to start before B has completed.
    for (exported.choices.items) |c| if (c.task == 2) {
        reply.values[c.variable] = if (c.start == 0) 1 else 0;
    };
    try std.testing.expectError(error.RowViolation, exported.accept(g, &reply));
    @memcpy(reply.values, original);
    var accepted = try exported.accept(g, &reply);
    defer accepted.deinit();
    const bad_ops = try g.dupe(m.Operation, accepted.operations);
    defer g.free(bad_ops);
    for (bad_ops) |*op| if (op.task < 2) {
        op.start = 0;
    };
    try std.testing.expectError(error.LaneOverlap, m.validateWitness(exported.problem(), exported.horizon, bad_ops, accepted.makespan));
    @memcpy(bad_ops, accepted.operations);
    for (bad_ops) |*op| if (op.task == 2) {
        op.start = 0;
    };
    try std.testing.expectError(error.DependencyViolation, m.validateWitness(exported.problem(), exported.horizon, bad_ops, accepted.makespan));
    reply.objective += 1;
    try std.testing.expectError(error.ObjectiveMismatch, exported.accept(g, &reply));
    var impossible = try m.encode(g, .{ .tasks = &balanced_tasks }, .{ .horizon = 2 });
    defer impossible.deinit();
    var bad_reply = try backend.solve(g, &impossible);
    defer bad_reply.deinit();
    try std.testing.expectEqual(m.Status.infeasible, bad_reply.status);
    try std.testing.expectEqual(@as(?u16, null), (try oracle.enumerate(impossible.problem(), impossible.horizon)).makespan);
    try std.testing.expectError(error.SolverInfeasible, impossible.accept(g, &bad_reply));
    var branching = try m.encode(g, .{ .tasks = &balanced_tasks }, .{});
    defer branching.deinit();
    var limited = Backend{ .options = .{ .max_nodes = 1, .cuts = false, .pump_iterations = 0, .strong_candidates = 0 } };
    var limited_reply = try limited.solve(g, &branching);
    defer limited_reply.deinit();
    try std.testing.expectEqual(m.Status.node_limit, limited_reply.status);
    try std.testing.expectError(error.SearchLimitExceeded, branching.accept(g, &limited_reply));
    std.debug.print("G31 actual contracts: infeasible={s} limit={s} limit_nodes={d}; nonfinite/fractional/overlap/dependency/objective tampering rejected\n", .{
        @tagName(bad_reply.status), @tagName(limited_reply.status), limited.nodes,
    });
}
pub fn main(init: std.process.Init) !void {
    try checkProvenance();
    std.debug.print("G31 OPTIONAL extremum commit={s} version={s} archive_sha256={s}\n", .{ provenance.commit, ex.version, provenance.archive_sha256 });
    for (1..4) |trial| for (cases) |case| {
        var candidate: f64 = undefined;
        var candidate_ns: u64 = 0;
        // Alternate the order of the actual solver/current-candidate pair.
        if (trial % 2 == 0) {
            const start = nowNs();
            candidate = try currentCandidate(init.gpa, case.problem);
            candidate_ns = nowNs() - start;
        }
        const before = nowNs();
        var exported = try m.encode(init.gpa, case.problem, .{});
        defer exported.deinit();
        const encoded = nowNs();
        var backend = Backend{};
        var result = try exported.solveWith(init.gpa, &backend);
        defer result.deinit();
        const solved = nowNs();
        if (trial % 2 != 0) {
            const start = nowNs();
            candidate = try currentCandidate(init.gpa, case.problem);
            candidate_ns = nowNs() - start;
        }
        const oracle_start = nowNs();
        const exact = try oracle.enumerate(case.problem, exported.horizon);
        const oracle_ns = nowNs() - oracle_start;
        const greedy = try oracle.fifo(case.problem, exported.horizon);
        if (result.makespan != exact.makespan.? or candidate < @as(f64, @floatFromInt(result.makespan))) return error.OracleMismatch;
        std.debug.print("trial={d} case={s} tasks={d} horizon={d} vars={d} rows={d} nodes={d} cuts={d} mk={d} oracle={d} fifo={d} current_candidate={d:.1} oracle_states={d} encode_us={d:.1} solve_audit_us={d:.1} candidate_us={d:.1} oracle_us={d:.1} witness_validated=true exact=false search_complete=false\n", .{
            trial,         case.name,                                        case.problem.tasks.len,                           exported.horizon,                             exported.variableCount(),                  exported.rows.items.len,
            backend.nodes, backend.cuts,                                     result.makespan,                                  exact.makespan.?,                             greedy,                                    candidate,
            exact.visited, @as(f64, @floatFromInt(encoded - before)) / 1000, @as(f64, @floatFromInt(solved - encoded)) / 1000, @as(f64, @floatFromInt(candidate_ns)) / 1000, @as(f64, @floatFromInt(oracle_ns)) / 1000,
        });
    };
}
