const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const eg = @import("root.zig");
const Id = eg.Id;
const DN = eg.dsl.DynNode;
fn node15(op: u16, payload: i64, children: []const Id) DN {
    var n = DN{ .op = op, .payload = payload, .arity = @intCast(children.len) };
    for (children, 0..) |ch, i| n.children_buf[i] = ch;
    return n;
}
const AliasCost15 = struct {
    pub const Cost = f64;
    required: bool = false,
    mismatch: bool = false,
    pub fn nodeCost(_: *const @This(), n: *const DN) f64 {
        return if (n.op == 0) 0 else 1;
    }
    pub fn outputBytes(self: *const @This(), n: *const DN) u64 {
        return if (self.mismatch and n.op == 2) 32 else 64;
    }
    pub fn scratchBytes(_: *const @This(), n: *const DN) u64 {
        return if (n.op == 2) 64 else 0;
    }
    pub fn aliasInput(_: *const @This(), n: *const DN) ?u32 {
        return if (n.op == 1 or n.op == 2) 0 else null;
    }
    pub fn requiresAlias(self: *const @This(), n: *const DN) bool {
        return self.required and n.op == 2;
    }
};
fn expectPeakError15(expected: anyerror, allocator: Allocator, result: anytype) !void {
    if (result) |value| {
        var owned = value;
        owned.deinit(allocator);
        return error.TestExpectedError;
    } else |err| {
        if (err == error.OutOfMemory) return err;
        try testing.expect(err == expected);
    }
}
fn aliasFixture15(allocator: Allocator) !void {
    var graph = eg.EGraph(DN, eg.NoAnalysis).init(allocator);
    defer graph.deinit();
    const input = try graph.add(node15(0, 0, &.{}));
    const root = try graph.add(node15(2, 0, &.{input}));
    _ = try graph.rebuild();
    const cf = AliasCost15{};
    var result = try eg.extractPeakMemoryOptimal(DN, eg.NoAnalysis, AliasCost15, allocator, &graph, &cf, &.{root}, .{ .memory_budget = 128 });
    defer result.deinit(allocator);
    try testing.expect(result.is_exact);
    try testing.expectEqual(@as(u64, 128), result.peak_bytes);
    try testing.expectEqual(@as(?u32, 0), result.alias_inputs[result.dag.roots.items[0].index()]);
    try testing.expectEqual(@as(u64, 128), try eg.verifyPeakScheduleWithAliases(DN, AliasCost15, allocator, &cf, &result.dag, result.schedule, result.alias_inputs));
    try expectPeakError15(error.InfeasibleBudget, allocator, eg.extractPeakMemoryOptimal(DN, eg.NoAnalysis, AliasCost15, allocator, &graph, &cf, &.{root}, .{ .memory_budget = 128, .allow_in_place = false }));
    var retained = try eg.extractPeakMemoryOptimal(DN, eg.NoAnalysis, AliasCost15, allocator, &graph, &cf, &.{ input, root }, .{ .memory_budget = 192 });
    defer retained.deinit(allocator);
    try testing.expectEqual(@as(u64, 192), retained.peak_bytes);
    for (retained.alias_inputs) |alias| try testing.expect(alias == null);
    const required = AliasCost15{ .required = true };
    try expectPeakError15(error.InfeasibleBudget, allocator, eg.extractPeakMemoryOptimal(DN, eg.NoAnalysis, AliasCost15, allocator, &graph, &required, &.{ input, root }, .{ .memory_budget = 1024 }));
    const mismatch = AliasCost15{ .required = true, .mismatch = true };
    try expectPeakError15(error.InfeasibleBudget, allocator, eg.extractPeakMemoryOptimal(DN, eg.NoAnalysis, AliasCost15, allocator, &graph, &mismatch, &.{root}, .{ .memory_budget = 1024 }));
}

test "G15 equal-sized destructive last-use reuse and retained-root safety" {
    try aliasFixture15(testing.allocator);
}
test "G15 alias schedule verification rejects live-consumer and size violations" {
    var graph = eg.EGraph(DN, eg.NoAnalysis).init(testing.allocator);
    defer graph.deinit();
    const input = try graph.add(node15(0, 0, &.{}));
    const a = try graph.add(node15(1, 0, &.{input}));
    const b = try graph.add(node15(2, 0, &.{input}));
    const root = try graph.add(node15(3, 0, &.{ a, b }));
    _ = try graph.rebuild();
    const cf = AliasCost15{};
    var result = try eg.extractPeakMemoryOptimal(DN, eg.NoAnalysis, AliasCost15, testing.allocator, &graph, &cf, &.{root}, .{ .memory_budget = 192 });
    defer result.deinit(testing.allocator);
    var aliases = try testing.allocator.dupe(?u32, result.alias_inputs);
    defer testing.allocator.free(aliases);
    var first_consumer: ?usize = null;
    for (result.dag.nodes.items, 0..) |n, i| {
        if (n.op == 1 or n.op == 2) {
            first_consumer = i;
            break;
        }
    }
    aliases[first_consumer.?] = 0;
    try testing.expectError(error.InvalidSchedule, eg.verifyPeakScheduleWithAliases(DN, AliasCost15, testing.allocator, &cf, &result.dag, result.schedule, aliases));
}

const ShapeLang15 = union(enum) {
    input: u32,
    safe: [1]Id,
    fast: [1]Id,
    pub fn children(self: *const @This()) []const Id {
        return switch (self.*) {
            .input => &.{},
            .safe => |*c| c,
            .fast => |*c| c,
        };
    }
    pub fn childrenMut(self: *@This()) []Id {
        return switch (self.*) {
            .input => &.{},
            .safe => |*c| c,
            .fast => |*c| c,
        };
    }
};
const ShapeAnalysis15 = struct {
    pub const Data = struct { upper: u32 = std.math.maxInt(u32) };
    pub fn make(_: *@This(), graph: anytype, n: *const ShapeLang15) Data {
        return switch (n.*) {
            .input => |upper| .{ .upper = upper },
            else => graph.classData(n.children()[0]).*,
        };
    }
    pub fn merge(_: *@This(), a: *Data, b: Data) eg.DidMerge {
        const old = a.upper;
        a.upper = @min(a.upper, b.upper);
        return .{ .a_changed = a.upper != old, .b_changed = a.upper != b.upper };
    }
};
const ShapeBaseCost15 = eg.AstSize(ShapeLang15);
const ShapeModel15 = eg.DomainCostModel(ShapeLang15, ShapeAnalysis15, ShapeBaseCost15);
const ShapeEG15 = eg.EGraph(ShapeLang15, ShapeAnalysis15);
fn shapeAllowed15(_: ?*const anyopaque, graph: *const ShapeEG15, _: usize, match: *const eg.Match) bool {
    const input = match.subst.get(@enumFromInt(0)) orelse return false;
    return graph.classData(input).upper <= 16;
}
fn shapeCost15(_: ?*const anyopaque, graph: *const ShapeEG15, class_id: Id, _: *const ShapeLang15) usize {
    return graph.classData(class_id).upper;
}
fn guidedShape15(allocator: Allocator) !void {
    var graph = ShapeEG15.init(allocator);
    defer graph.deinit();
    const input = try graph.add(.{ .input = 32 });
    const root = try graph.add(.{ .safe = .{input} });
    _ = try graph.rebuild();
    const lhs = [_]eg.PatternNode(ShapeLang15){ .{ .variable = @enumFromInt(0) }, .{ .enode = .{ .safe = .{Id.fromIndex(0)} } } };
    const rhs = [_]eg.PatternNode(ShapeLang15){ .{ .variable = @enumFromInt(0) }, .{ .enode = .{ .fast = .{Id.fromIndex(0)} } } };
    const rules = [_]eg.Rewrite(ShapeLang15, ShapeAnalysis15){eg.Rewrite(ShapeLang15, ShapeAnalysis15).init("shape-guarded-fast", .fromSlice(&lhs), .fromSlice(&rhs))};
    const base = ShapeBaseCost15{};
    const model = ShapeModel15.init(&base, .{ .allow = shapeAllowed15 });
    const runner = eg.GuidedRunner(ShapeLang15, ShapeAnalysis15, ShapeModel15).init(&model, .{ .iter_limit = 2, .beam_width = 0, .prune_cost_factor = 0, .preserve_roots = &.{root} });
    const blocked = try runner.run(&graph, &rules, &.{});
    try testing.expect(blocked.domain_pruned_matches > 0);
    try testing.expectEqual(@as(usize, 2), graph.nodeCount()); // No infeasible RHS instantiation.
    const narrower = try graph.add(.{ .input = 8 });
    _ = try graph.union_(input, narrower);
    _ = try graph.rebuild();
    const allowed = try runner.run(&graph, &rules, &.{});
    try testing.expect(allowed.total_merges > 0);
    try testing.expectEqual(@as(u32, 8), graph.classData(input).upper);
    const analyzed = ShapeModel15.init(&base, .{ .cost = shapeCost15 });
    const sample = ShapeLang15{ .safe = .{input} };
    try testing.expectEqual(@as(usize, 8), analyzed.analyzedNodeCost(&graph, graph.find(root), &sample));
}
test "G15 GuidedRunner live analysis feasibility and composable cost policy" {
    try guidedShape15(testing.allocator);
}
fn cAbiPeakFixture15(allocator: Allocator) !void {
    const c = eg.c_abi;
    const h = try c.createHandle(allocator);
    defer c.destroyHandle(h);
    const input = try h.egraph.add(node15(0, 0, &.{}));
    const a = try h.egraph.add(node15(1, 0, &.{input}));
    const b = try h.egraph.add(node15(2, 0, &.{input}));
    const root = try h.egraph.add(node15(3, 0, &.{ a, b }));
    _ = try h.egraph.rebuild();

    const costs = [_]f64{ 0, 3, 4, 2 };
    const outputs = [_]u64{ 64, 64, 64, 64 };
    const scratches = [_]u64{ 0, 0, 32, 0 };
    const aliases = [_]i32{ -1, 0, 0, 0 };

    // 1-stream in-place peak memory extraction
    var serial = try c.extractPeakMemoryWithAllocator(
        allocator,
        h,
        &.{@intFromEnum(root)},
        &costs,
        &outputs,
        &scratches,
        &aliases,
        .{ .memory_budget = 256, .num_streams = 1, .allow_in_place = 1 },
    );
    defer c.freePeakMemoryResultWithAllocator(allocator, &serial);
    try testing.expect(serial.is_exact == 1);
    try testing.expectEqual(@as(f64, 9.0), serial.makespan);
    try testing.expectEqual(@as(u64, 160), serial.peak_bytes);

    // 2-stream concurrent fork/join extraction
    var concurrent = try c.extractPeakMemoryWithAllocator(
        allocator,
        h,
        &.{@intFromEnum(root)},
        &costs,
        &outputs,
        &scratches,
        &aliases,
        .{ .memory_budget = 256, .num_streams = 2, .allow_in_place = 1 },
    );
    defer c.freePeakMemoryResultWithAllocator(allocator, &concurrent);
    try testing.expect(concurrent.is_exact == 1);
    try testing.expectEqual(@as(f64, 6.0), concurrent.makespan);
    try testing.expectEqual(@as(u64, 224), concurrent.peak_bytes);

    // Tight budget forces infeasible status (never misreported)
    if (c.extractPeakMemoryWithAllocator(
        allocator,
        h,
        &.{@intFromEnum(root)},
        &costs,
        &outputs,
        &scratches,
        &aliases,
        .{ .memory_budget = 64, .num_streams = 2, .allow_in_place = 1 },
    )) |unexpected| {
        var owned = unexpected;
        c.freePeakMemoryResultWithAllocator(allocator, &owned);
        return error.TestExpectedError;
    } else |err| {
        if (err == error.OutOfMemory) return err;
        try testing.expectEqual(error.InfeasibleBudget, err);
    }
}

test "G15 C99 ABI exposes exact in-place and concurrent peak-memory extraction" {
    try cAbiPeakFixture15(testing.allocator);
}

fn oomCore15(allocator: Allocator) !void {
    try aliasFixture15(allocator);
    try guidedShape15(allocator);
    try cAbiPeakFixture15(allocator);
}
test "OOM safety: G15 in-place extraction, live-domain guided plugins, and C99 peak ABI" {
    try testing.checkAllAllocationFailures(testing.allocator, oomCore15, .{});
}
