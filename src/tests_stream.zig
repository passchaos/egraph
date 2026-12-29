const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const eg = @import("root.zig");
const Id = eg.Id;
const DN = eg.dsl.DynNode;
const Graph = eg.EGraph(DN, eg.NoAnalysis);
fn node(op: u16, payload: i64, children: []const Id) DN {
    var n = DN{ .op = op, .payload = payload, .arity = @intCast(children.len) };
    for (children, 0..) |ch, i| n.children_buf[i] = ch;
    return n;
}
const Cost = struct {
    pub const Cost = f64;
    pub fn nodeCost(_: *const @This(), n: *const DN) f64 {
        return if (n.op >= 10) @floatFromInt(n.payload) else switch (n.op) {
            0 => 0,
            1 => 3,
            2 => 4,
            3 => 2,
            5 => 1,
            else => 1,
        };
    }
    pub fn outputBytes(_: *const @This(), n: *const DN) u64 {
        return if (n.op >= 10 or (n.op == 0 and n.payload != 0)) 0 else if (n.op == 5) 128 else 64;
    }
    pub fn scratchBytes(_: *const @This(), n: *const DN) u64 {
        return switch (n.op) {
            2 => 32,
            5 => 64,
            10 => 128,
            else => 0,
        };
    }
    pub fn aliasInput(_: *const @This(), n: *const DN) ?u32 {
        return if (n.op >= 1 and n.op <= 3) 0 else null;
    }
};
const Oracle = struct {
    allocator: Allocator,
    cf: *const Cost,
    dag: *const eg.DagExpr(DN),
    count: usize,
    streams: usize,
    budget: u64,
    status: [8]u8 = .{0} ** 8,
    starts: [8]f64 = .{0} ** 8,
    finishes: [8]f64 = .{0} ** 8,
    stream: [8]u8 = .{0} ** 8,
    aliases: [8]?u32 = .{null} ** 8,
    best: f64 = std.math.inf(f64),
    peak: u64 = std.math.maxInt(u64),
    fn visit(self: *Oracle, now: f64) anyerror!void {
        var done = true;
        for (self.status[0..self.count]) |status| if (status != 2) {
            done = false;
        };
        if (done) {
            const verified = eg.verifyStreamSchedule(DN, Cost, self.allocator, self.cf, self.dag, self.starts[0..self.count], self.finishes[0..self.count], self.stream[0..self.count], self.aliases[0..self.count], self.streams) catch |err| switch (err) {
                error.InvalidSchedule => return,
                else => return err,
            };
            if (verified.peak_bytes <= self.budget and (verified.makespan < self.best or (verified.makespan == self.best and verified.peak_bytes < self.peak))) {
                self.best = verified.makespan;
                self.peak = verified.peak_bytes;
            }
            return;
        }
        try self.batch(now, 0);
    }
    fn batch(self: *Oracle, now: f64, lower: usize) anyerror!void {
        var next = std.math.inf(f64);
        for (self.status[0..self.count], 0..) |status, u| if (status == 1) {
            next = @min(next, self.finishes[u]);
        };
        if (std.math.isFinite(next)) {
            var finishing: [8]usize = undefined;
            var count: usize = 0;
            for (self.status[0..self.count], 0..) |status, u| if (status == 1 and self.finishes[u] == next) {
                finishing[count] = u;
                count += 1;
                self.status[u] = 2;
            };
            try self.visit(next);
            for (finishing[0..count]) |u| self.status[u] = 1;
        }
        var free: ?u8 = null;
        for (0..self.streams) |s| {
            var used = false;
            for (self.status[0..self.count], 0..) |status, u| if (status == 1 and self.stream[u] == s) {
                used = true;
            };
            if (!used) {
                free = @intCast(s);
                break;
            }
        }
        const stream_ = free orelse return;
        for (lower..self.count) |u| {
            if (self.status[u] != 0) continue;
            const n = &self.dag.nodes.items[u];
            var ready = true;
            for (n.children()) |child| if (self.status[child.index()] != 2) {
                ready = false;
            };
            if (!ready) continue;
            for ([_]bool{ false, true }) |alias| {
                const hint = self.cf.aliasInput(n);
                if (alias and hint == null) continue;
                const d = self.cf.nodeCost(n);
                self.status[u] = if (d == 0) 2 else 1;
                self.starts[u] = now;
                self.finishes[u] = now + d;
                self.stream[u] = stream_;
                self.aliases[u] = if (alias) hint else null;
                if (d == 0) try self.visit(now) else try self.batch(now, u + 1);
                self.status[u] = 0;
            }
        }
    }
};
fn brute(graph: *const Graph, cf: *const Cost, roots: []const Id, streams: usize, budget: u64) !struct { makespan: f64, peak: u64 } {
    const Context = struct {
        graph: *const Graph,
        cf: *const Cost,
        roots: []const Id,
        streams: usize,
        budget: u64,
        choices: [8]usize = .{0} ** 8,
        visiting: [8]u8 = .{0} ** 8,
        emitted: [8]Id = .{Id.invalid} ** 8,
        best: f64 = std.math.inf(f64),
        peak: u64 = std.math.maxInt(u64),
        fn emit(self: *@This(), slot: usize, dag: *eg.DagExpr(DN)) !Id {
            if (self.visiting[slot] == 2) return self.emitted[slot];
            if (self.visiting[slot] == 1) return error.NoAcyclicExtraction;
            self.visiting[slot] = 1;
            var n = self.graph.classValues()[slot].nodes.items[self.choices[slot]];
            for (n.childrenMut()) |*child| child.* = try self.emit(self.graph.classSlot(child.*).?, dag);
            const id = Id.fromIndex(dag.nodes.items.len);
            try dag.nodes.append(testing.allocator, n);
            try dag.eclass_ids.append(testing.allocator, self.graph.classIds()[slot]);
            self.emitted[slot] = id;
            self.visiting[slot] = 2;
            return id;
        }
        fn select(self: *@This(), slot: usize) !void {
            if (slot < self.graph.classValues().len) {
                for (0..self.graph.classValues()[slot].nodes.items.len) |choice| {
                    self.choices[slot] = choice;
                    try self.select(slot + 1);
                }
                return;
            }
            self.visiting = .{0} ** 8;
            self.emitted = .{Id.invalid} ** 8;
            var dag = eg.DagExpr(DN){};
            defer dag.deinit(testing.allocator);
            for (self.roots) |root| {
                const id = self.emit(self.graph.classSlot(root).?, &dag) catch |err| switch (err) {
                    error.NoAcyclicExtraction => return,
                    else => return err,
                };
                try dag.roots.append(testing.allocator, id);
            }
            var oracle = Oracle{ .allocator = testing.allocator, .cf = self.cf, .dag = &dag, .count = dag.nodes.items.len, .streams = self.streams, .budget = self.budget };
            try oracle.visit(0);
            if (oracle.best < self.best or (oracle.best == self.best and oracle.peak < self.peak)) {
                self.best = oracle.best;
                self.peak = oracle.peak;
            }
        }
    };
    try testing.expect(graph.classValues().len <= 8);
    var ctx = Context{ .graph = graph, .cf = cf, .roots = roots, .streams = streams, .budget = budget };
    try ctx.select(0);
    return .{ .makespan = ctx.best, .peak = ctx.peak };
}
fn forkGraph(graph: *Graph, alternatives: bool) !Id {
    const input = try graph.add(node(0, 0, &.{}));
    const a = try graph.add(node(1, 0, &.{input}));
    const b = try graph.add(node(2, 0, &.{input}));
    const root = try graph.add(node(3, 0, &.{ a, b }));
    if (alternatives) {
        const fast = try graph.add(node(5, 0, &.{input}));
        _ = try graph.union_(a, fast);
    }
    _ = try graph.rebuild();
    return root;
}
fn streamFixture(allocator: Allocator) !void {
    var graph = Graph.init(allocator);
    defer graph.deinit();
    const root = try forkGraph(&graph, false);
    const cf = Cost{};
    var result = try eg.extractConcurrentPeakMemoryOptimal(DN, eg.NoAnalysis, Cost, allocator, &graph, &cf, &.{root}, .{ .num_streams = 2, .memory_budget = 256, .max_states = 0 });
    defer result.deinit(allocator);
    try testing.expect(result.is_exact);
    try testing.expectEqual(@as(f64, 6), result.makespan);
    try testing.expectEqual(@as(u64, 224), result.peak_bytes);
    var low_peak = false;
    for (result.pareto) |point| if (point.makespan == 9 and point.peak_bytes == 160) {
        low_peak = true;
    };
    try testing.expect(low_peak);
    var serial = try eg.extractConcurrentPeakMemoryOptimal(DN, eg.NoAnalysis, Cost, allocator, &graph, &cf, &.{root}, .{ .num_streams = 1, .memory_budget = 256 });
    defer serial.deinit(allocator);
    var old = try eg.extractPeakMemoryOptimal(DN, eg.NoAnalysis, Cost, allocator, &graph, &cf, &.{root}, .{ .memory_budget = 256 });
    defer old.deinit(allocator);
    try testing.expectEqual(old.cost, serial.makespan);
    try testing.expectEqual(old.peak_bytes, serial.peak_bytes);
}
test "G15 concurrent fork/join scheduling has exact makespan/peak Pareto witnesses" {
    try streamFixture(testing.allocator);
}
test "G15 stream kernel choices and schedules match exhaustive small-DAG enumeration" {
    const cf = Cost{};
    var graph = Graph.init(testing.allocator);
    defer graph.deinit();
    const root = try forkGraph(&graph, true);
    for ([_]usize{ 1, 2, 3 }) |streams| for ([_]u64{ 160, 224, 256 }) |budget| {
        const expected = try brute(&graph, &cf, &.{root}, streams, budget);
        var result = try eg.extractConcurrentPeakMemoryOptimal(DN, eg.NoAnalysis, Cost, testing.allocator, &graph, &cf, &.{root}, .{ .num_streams = streams, .memory_budget = budget, .max_states = 0 });
        defer result.deinit(testing.allocator);
        try testing.expect(result.is_exact);
        try testing.expectEqual(expected.makespan, result.makespan);
        try testing.expectEqual(expected.peak, result.peak_bytes);
    };
    const a = graph.classValues()[graph.classSlot(root).?].nodes.items[0].children()[0];
    const shortcut = try graph.add(node(1, 0, &.{a}));
    _ = try graph.union_(root, shortcut);
    _ = try graph.rebuild();
    const expected = try brute(&graph, &cf, &.{root}, 2, 256);
    var result = try eg.extractConcurrentPeakMemoryOptimal(DN, eg.NoAnalysis, Cost, testing.allocator, &graph, &cf, &.{root}, .{ .num_streams = 2, .memory_budget = 256, .max_states = 0 });
    defer result.deinit(testing.allocator);
    try testing.expectEqual(expected.makespan, result.makespan);
    try testing.expectEqual(expected.peak, result.peak_bytes);
}
test "G15 optimal resource-constrained streams explicitly search deliberate idling" {
    var graph = Graph.init(testing.allocator);
    defer graph.deinit();
    const cf = Cost{};
    const input = try graph.add(node(0, 1, &.{}));
    const a = try graph.add(node(12, 1, &.{input}));
    const c = try graph.add(node(10, 10, &.{a}));
    const e = try graph.add(node(12, 30, &.{c}));
    const b = try graph.add(node(10, 5, &.{input}));
    const root = try graph.add(node(12, 1, &.{ e, b }));
    _ = try graph.rebuild();
    var result = try eg.extractConcurrentPeakMemoryOptimal(DN, eg.NoAnalysis, Cost, testing.allocator, &graph, &cf, &.{root}, .{ .num_streams = 2, .memory_budget = 128, .max_states = 0 });
    defer result.deinit(testing.allocator);
    try testing.expectEqual(@as(f64, 42), result.makespan);
    const expected = try brute(&graph, &cf, &.{root}, 2, 128);
    try testing.expectEqual(expected.makespan, result.makespan);
    try testing.expectEqual(expected.peak, result.peak_bytes);
}
test "G15 CPU-parallel stream search is deterministic and caps never imply infeasibility" {
    var graph = Graph.init(testing.allocator);
    defer graph.deinit();
    const root = try forkGraph(&graph, true);
    const cf = Cost{};
    for ([_]usize{ 1, 4, 8 }) |threads| {
        const pool = try eg.parallel.ParallelPool.init(testing.allocator, threads);
        defer pool.deinit();
        var result = try eg.extractConcurrentPeakMemoryOptimal(DN, eg.NoAnalysis, Cost, testing.allocator, &graph, &cf, &.{root}, .{ .num_streams = 2, .memory_budget = 256, .max_states = 0, .pool = pool });
        defer result.deinit(testing.allocator);
        try testing.expect(result.is_exact);
        try testing.expectEqual(@as(f64, 6), result.makespan);
        try testing.expectEqual(@as(u64, 224), result.peak_bytes);
    }
    try testing.expectError(error.SearchLimitExceeded, eg.extractConcurrentPeakMemoryOptimal(DN, eg.NoAnalysis, Cost, testing.allocator, &graph, &cf, &.{root}, .{ .num_streams = 2, .memory_budget = 256, .max_states = 1 }));
}
test "G15 concurrent verifier rejects destructive races and retains every root" {
    var graph = Graph.init(testing.allocator);
    defer graph.deinit();
    const root = try forkGraph(&graph, false);
    const cf = Cost{};
    var result = try eg.extractConcurrentPeakMemoryOptimal(DN, eg.NoAnalysis, Cost, testing.allocator, &graph, &cf, &.{root}, .{ .num_streams = 2, .memory_budget = 256 });
    defer result.deinit(testing.allocator);
    var a: usize = 0;
    var b: usize = 0;
    var input: Id = Id.invalid;
    for (result.dag.nodes.items, 0..) |n, i| {
        if (n.op == 1) a = i;
        if (n.op == 2) b = i;
        if (n.op == 0) input = result.dag.eclass_ids.items[i];
    }
    result.alias_inputs[a] = 0;
    try testing.expectError(error.InvalidSchedule, eg.verifyStreamSchedule(DN, Cost, testing.allocator, &cf, &result.dag, result.starts, result.finishes, result.streams, result.alias_inputs, 2));
    result.alias_inputs[a] = null;
    const stream = result.streams[b];
    result.streams[b] = result.streams[a];
    try testing.expectError(error.InvalidSchedule, eg.verifyStreamSchedule(DN, Cost, testing.allocator, &cf, &result.dag, result.starts, result.finishes, result.streams, result.alias_inputs, 2));
    result.streams[b] = stream;
    try testing.expectError(error.InfeasibleBudget, eg.extractConcurrentPeakMemoryOptimal(DN, eg.NoAnalysis, Cost, testing.allocator, &graph, &cf, &.{ input, root }, .{ .num_streams = 2, .memory_budget = 160, .max_states = 0 }));
}
fn oomStreamFixtures(allocator: Allocator) !void {
    try streamFixture(allocator);
    var graph = Graph.init(allocator);
    defer graph.deinit();
    const root = try forkGraph(&graph, true);
    const cf = Cost{};
    const a = graph.classValues()[graph.classSlot(root).?].nodes.items[0].children()[0];
    const shortcut = try graph.add(node(1, 0, &.{a}));
    _ = try graph.union_(root, shortcut);
    _ = try graph.rebuild();
    var result = try eg.extractConcurrentPeakMemoryOptimal(DN, eg.NoAnalysis, Cost, allocator, &graph, &cf, &.{root}, .{ .num_streams = 2, .memory_budget = 256, .max_states = 0 });
    defer result.deinit(allocator);
    try testing.expect(result.is_exact);
    try testing.expectEqual(@as(f64, 4), result.makespan);
}
test "OOM safety: G15 exact concurrent scheduling and independently verified ownership" {
    try testing.checkAllAllocationFailures(testing.allocator, oomStreamFixtures, .{});
}
