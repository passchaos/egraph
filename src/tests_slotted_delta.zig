const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const eg = @import("root.zig");
const sl = eg.slotted;
fn betaFixture(sg: *sl.SlottedEGraph, payload: i64) !struct { app: sl.AppliedId, argument: sl.AppliedId } {
    const x = sl.Slot.fromIndex(100);
    const y = sl.Slot.fromIndex(200);
    var bound = try sg.add(.{ .op = 1, .direct_slots = &.{x} });
    defer bound.deinit(sg.allocator);
    var lambda = try sg.add(.{ .op = 2, .binders = &.{x}, .children = &.{bound} });
    defer lambda.deinit(sg.allocator);
    var arg = try sg.add(.{ .op = 1, .payload = payload, .direct_slots = &.{y} });
    errdefer arg.deinit(sg.allocator);
    const app = try sg.add(.{ .op = 3, .children = &.{ lambda, arg } });
    return .{ .app = app, .argument = arg };
}
const beta_rules = [_]sl.SlottedRewrite{.{ .name = "beta", .kind = .{ .beta_reduce = .{ .op_var = 1, .op_lam = 2, .op_app = 3 } } }};
fn incremental(allocator: Allocator, count: usize) !void {
    var sg = sl.SlottedEGraph.init(allocator);
    defer sg.deinit();
    for (0..count) |i| {
        var leaf = try sg.add(.{ .op = 99, .payload = @intCast(i) });
        leaf.deinit(allocator);
    }
    var tracker = sl.SlottedDeltaTracker.init(allocator);
    defer tracker.deinit();
    try testing.expect((try tracker.sync(&sg)).full_scan);
    const runner = sl.SlottedRunner.init(.{ .iter_limit = 4, .node_limit = count + 100 });
    const empty = try runner.runIncrementalWithPool(&sg, &beta_rules, null, &tracker);
    try testing.expect(empty.saturated and empty.searched_classes == 0);
    const bytes = try eg.saveSlottedSnapshot(allocator, &sg);
    defer allocator.free(bytes);
    var naive = try eg.loadSlottedSnapshot(allocator, bytes);
    defer naive.deinit();
    var term = try betaFixture(&sg, 12);
    defer term.app.deinit(allocator);
    defer term.argument.deinit(allocator);
    var full_term = try betaFixture(&naive, 12);
    defer full_term.app.deinit(allocator);
    defer full_term.argument.deinit(allocator);
    const delta = try runner.runIncrementalWithPool(&sg, &beta_rules, null, &tracker);
    const full = try sl.SlottedRunner.init(.{ .iter_limit = 4, .node_limit = count + 100, .semi_naive = false }).run(&naive, &beta_rules);
    try testing.expect(delta.saturated and full.saturated and delta.searched_classes < 20);
    try testing.expect(try sg.areEquiv(term.app, term.argument));
    try testing.expect(try naive.areEquiv(full_term.app, full_term.argument));
    try testing.expectEqual(naive.stats().total_nodes, sg.stats().total_nodes);
    try testing.expectEqual(naive.stats().live_classes, sg.stats().live_classes);
    try testing.expectEqual(sg.stats().live_classes, sg.liveClassCount());
    try testing.expectEqual(sg.stats().total_symmetry_elements, sg.symmetryElementCount());
    const again = try runner.runIncrementalWithPool(&sg, &beta_rules, null, &tracker);
    try testing.expect(again.saturated and again.searched_classes == 0);
    // Reconstructing hashcons invalidates older cursors safely.
    try sg.rebuildHashconsFromClasses();
    try testing.expect((try tracker.sync(&sg)).full_scan);
}
test "G15 persistent slotted delta matching preserves full-search beta semantics" {
    try incremental(testing.allocator, 512);
}
test "G15 slotted delta matching is deterministic across worker counts" {
    for ([_]usize{ 1, 4, 8 }) |threads| {
        var sg = sl.SlottedEGraph.init(testing.allocator);
        defer sg.deinit();
        for (0..32) |i| {
            var term = try betaFixture(&sg, @intCast(i + 1));
            term.app.deinit(testing.allocator);
            term.argument.deinit(testing.allocator);
        }
        const report = try sl.SlottedRunner.init(.{ .iter_limit = 3, .num_threads = threads }).run(&sg, &beta_rules);
        try testing.expect(report.saturated);
        try testing.expectEqual(@as(usize, 32), report.total_merges);
        try testing.expectEqual(sg.stats().live_classes, sg.liveClassCount());
        try testing.expectEqual(sg.stats().total_symmetry_elements, sg.symmetryElementCount());
    }
}
fn bridge(allocator: Allocator) !void {
    var sg = sl.SlottedEGraph.init(allocator);
    defer sg.deinit();
    var a = try sg.add(.{ .op = 1, .payload = 1, .direct_slots = &.{sl.Slot.fromIndex(10)} });
    defer a.deinit(allocator);
    var b = try sg.add(.{ .op = 1, .payload = 2, .direct_slots = &.{sl.Slot.fromIndex(10)} });
    defer b.deinit(allocator);
    var db = eg.relational.Database.init(allocator);
    defer db.deinit();
    var view = try eg.SlottedRelationalView.init(&db);
    defer view.deinit();
    const seen = try db.addTable(.{ .name = "Seen", .arity = 1, .n_keys = 1 });
    const rs = [_]eg.relational.RelationalRule{.{ .name = "slotted-leaf", .query = .{ .atoms = &.{.{ .table = view.table(.nodes), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .constant = 1 }, .{ .variable = 2 }, .{ .variable = 3 }, .{ .variable = 4 } } }} }, .actions = &.{.{ .insert = .{ .table = seen, .args = &.{.{ .variable = 0 }} } }} }};
    var materializer = try db.beginDRedMaintenance(&rs, .{ .facts = .{ .fact_tables = &view.tables } });
    defer materializer.deinit();
    _ = try view.refreshWithDRed(&sg, &materializer);
    try testing.expect((try materializer.run(32)).saturated);
    try testing.expectEqual(@as(usize, 2), db.getTable(seen).rowCount());
    _ = try sg.unionApplied(a, b);
    const changed = try view.refreshWithDRed(&sg, &materializer);
    try testing.expect(changed.owners_retired == 1 and changed.owners_refreshed == 1);
    const report = try materializer.run(32);
    try testing.expect(report.saturated and report.reference.reset_tables == 0);
    try testing.expectEqual(@as(usize, 1), db.getTable(seen).rowCount());
    try testing.expectEqual(@as(usize, 1), db.getTable(view.table(.classes)).rowCount());
    try testing.expectEqual(@as(usize, 2), db.getTable(view.table(.nodes)).rowCount());
    const empty = try view.refreshWithDRed(&sg, &materializer);
    try testing.expect(empty.owners_refreshed == 0 and empty.rows_inserted == 0);
}
test "G15 composable slotted relational projection retracts retired owners through DRed" {
    try bridge(testing.allocator);
}
fn oomDeltaBridge(allocator: Allocator) !void {
    try incremental(allocator, 4);
    try bridge(allocator);
}
test "OOM safety: G15 slotted delta cursors and composable relational bridge" {
    try testing.checkAllAllocationFailures(testing.allocator, oomDeltaBridge, .{});
}
