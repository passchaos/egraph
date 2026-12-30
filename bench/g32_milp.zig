//! OPTIONAL G32 vs G31 MILP comparator on the eligible small zero-footprint 4-task DAG (`small-4`).
//! Compiles ONLY through `bench/run_g32.sh` against the immutable pinned `extremum v0.1.1` archive.
const std = @import("std");
const eg = @import("egraph");
const ex = @import("extremum");
const provenance = @import("g31_provenance");
const m = eg.schedule_milp;
const Allocator = std.mem.Allocator;

fn nowNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

const Backend = struct {
    options: ex.milp.Options = .{ .max_nodes = 10_000, .strong_candidates = 0, .pump_iterations = 0, .cuts = true },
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
        return .{ .allocator = g, .values = result.x, .objective = result.objective, .status = switch (result.status) {
            .optimal => .numerical_optimal,
            .infeasible => .infeasible,
            .unbounded => .unbounded,
            .node_limit => .node_limit,
        } };
    }
};

pub fn main(init: std.process.Init) !void {
    if (!provenance.qualified or
        !std.mem.eql(u8, provenance.commit, "1e1b9931399d812130e1a7466856f3133f9fed8c") or
        !std.mem.eql(u8, provenance.archive_sha256, "ad833614f92c36bf9fdc665ecb659ceae9ed795c737f703c6587ed0c6ef62caf") or
        !std.mem.eql(u8, ex.version, "0.1.1")) return error.UnqualifiedSolver;

    const gpa = init.gpa;
    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, gpa);
    defer it.deinit();
    _ = it.next();
    const case_name = it.next() orelse "small-4";
    // Exact same 4-task DAG as `small-4` and `small-crosscut-4`: A(S0,2), B(S1,4,dep A), C(S0,2,dep A), D(S1,4,dep B,C)
    const tasks = [_]m.Task{
        .{ .duration = 2, .lane_mask = 1 },
        .{ .duration = 4, .lane_mask = 2 },
        .{ .duration = 2, .lane_mask = 1 },
        .{ .duration = 4, .lane_mask = 2 },
    };
    const deps = [_]m.Dependency{
        .{ .before = 0, .after = 1 },
        .{ .before = 0, .after = 2 },
        .{ .before = 1, .after = 3 },
        .{ .before = 2, .after = 3 },
    };
    const problem = m.Problem{ .tasks = &tasks, .dependencies = &deps };

    const t0 = nowNs();
    var exported = try m.encode(gpa, problem, .{});
    defer exported.deinit();
    const t1 = nowNs();
    var backend = Backend{};
    var sched = try exported.solveWith(gpa, &backend);
    const t2 = nowNs();
    defer sched.deinit();

    var buf: [1024]u8 = undefined;
    var out = std.Io.File.stdout().writer(init.io, &buf);
    try out.interface.print(
        "mode=g31_milp_v011 case={s} nodes={d} vars={d} rows={d} bb_nodes={d} cuts={d} encode_us={d:.1} solve_audit_us={d:.1} total_us={d:.1} mk={d} exact={} complete={}\n",
        .{
            case_name,
            tasks.len,
            exported.variableCount(),
            exported.rows.items.len,
            backend.nodes,
            backend.cuts,
            @as(f64, @floatFromInt(t1 - t0)) / 1e3,
            @as(f64, @floatFromInt(t2 - t1)) / 1e3,
            @as(f64, @floatFromInt(t2 - t0)) / 1e3,
            sched.makespan,
            sched.is_exact,
            sched.search_complete,
        },
    );
    try out.interface.flush();
}
