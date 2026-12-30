//! Independent tiny integer-start enumeration and FIFO baseline; no MILP rows or solver.
const m = @import("egraph").schedule_milp;
pub const Oracle = struct { makespan: ?u16, visited: usize };
pub fn enumerate(p: m.Problem, horizon: u16) !Oracle {
    _ = try m.validateProblem(p, .{ .horizon = horizon });
    if (p.tasks.len > 6) return error.OracleLimit;
    const Search = struct {
        p: m.Problem,
        horizon: u16,
        ops: [m.max_tasks]m.Operation = undefined,
        best: u16,
        visited: usize = 0,
        fn visit(self: *@This(), depth: usize, mk: u16) void {
            self.visited += 1;
            if (depth == self.p.tasks.len) {
                self.best = @min(self.best, mk);
                return;
            }
            const task = self.p.tasks[depth];
            if (task.duration > self.horizon) return;
            for (0..2) |lane| {
                if (task.lane_mask & (@as(u8, 1) << @intCast(lane)) == 0) continue;
                for (0..self.horizon - task.duration + 1) |start| {
                    const finish: u16 = @intCast(start + task.duration);
                    if (finish >= self.best) continue;
                    var legal = true;
                    for (self.ops[0..depth]) |op| {
                        const end = @as(usize, op.start) + self.p.tasks[op.task].duration;
                        if (op.lane == lane and start < end and op.start < finish) legal = false;
                    }
                    for (self.p.dependencies) |d| {
                        if (d.after == depth and d.before < depth and @as(u32, self.ops[d.before].start) + self.p.tasks[d.before].duration > start) legal = false;
                        if (d.before == depth and d.after < depth and finish > self.ops[d.after].start) legal = false;
                    }
                    if (!legal) continue;
                    self.ops[depth] = .{ .task = @intCast(depth), .lane = @intCast(lane), .start = @intCast(start) };
                    self.visit(depth + 1, @max(mk, finish));
                }
            }
        }
    };
    var search = Search{ .p = p, .horizon = horizon, .best = horizon + 1 };
    search.visit(0, 0);
    return .{ .makespan = if (search.best <= horizon) search.best else null, .visited = search.visited };
}
pub fn fifo(p: m.Problem, horizon: u16) !u16 {
    _ = try m.validateProblem(p, .{ .horizon = horizon });
    var started: [m.max_tasks]bool = @splat(false);
    var ends: [m.max_tasks]u16 = @splat(0);
    var ops: [m.max_tasks]m.Operation = undefined;
    var lane_end: [2]u16 = @splat(0);
    var count: usize = 0;
    var mk: u16 = 0;
    for (0..horizon + 1) |time| {
        for (p.tasks, 0..) |task, i| {
            if (started[i]) continue;
            var ready = true;
            for (p.dependencies) |d| if (d.after == i and (!started[d.before] or ends[d.before] > time)) {
                ready = false;
            };
            if (!ready) continue;
            for (0..2) |lane| {
                if (task.lane_mask & (@as(u8, 1) << @intCast(lane)) == 0 or lane_end[lane] > time) continue;
                started[i] = true;
                count += 1;
                ends[i] = @intCast(time + task.duration);
                lane_end[lane] = ends[i];
                mk = @max(mk, ends[i]);
                ops[i] = .{ .task = @intCast(i), .lane = @intCast(lane), .start = @intCast(time) };
                break;
            }
        }
        if (count == p.tasks.len) break;
    }
    if (count != p.tasks.len or mk > horizon) return error.FifoInfeasible;
    try m.validateWitness(p, horizon, ops[0..count], mk);
    return mk;
}

test "G31 oracle FIFO is suboptimal and exhaustive tiny affinity schedules" {
    const t = @import("std").testing;
    const trap = [_]m.Task{ .{ .duration = 2, .lane_mask = 1 }, .{ .duration = 1, .lane_mask = 1 }, .{ .duration = 3, .lane_mask = 2 } };
    const p = m.Problem{ .tasks = &trap, .dependencies = &.{.{ .before = 1, .after = 2 }} };
    try t.expectEqual(@as(?u16, 4), (try enumerate(p, 6)).makespan);
    try t.expectEqual(@as(u16, 6), try fifo(p, 6));
    const flex = [_]m.Task{.{ .duration = 2 }} ** 3;
    try t.expectEqual(@as(?u16, 4), (try enumerate(.{ .tasks = &flex }, 6)).makespan);
    try t.expectEqual(@as(?u16, null), (try enumerate(.{ .tasks = &flex }, 2)).makespan);
}
