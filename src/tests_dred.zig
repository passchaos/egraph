const std = @import("std");
const testing = std.testing;
const eg = @import("root.zig");
const R = eg.relational;
const Allocator = std.mem.Allocator;
const rules = [_]R.RelationalRule{
    .{ .name = "edge-path", .query = .{ .atoms = &.{.{ .table = @enumFromInt(0), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }} }, .actions = &.{.{ .insert = .{ .table = @enumFromInt(1), .args = &.{ .{ .variable = 0 }, .{ .variable = 1 } } } }} },
    .{ .name = "extend", .query = .{ .atoms = &.{ .{ .table = @enumFromInt(1), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }, .{ .table = @enumFromInt(0), .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } } } }, .actions = &.{.{ .insert = .{ .table = @enumFromInt(1), .args = &.{ .{ .variable = 0 }, .{ .variable = 2 } } } }} },
};
fn oracle(dred: *eg.DRedMaintenance) !void {
    var fresh = R.Database.init(dred.core.allocator);
    defer fresh.deinit();
    var row: [R.max_arity]R.Value = undefined;
    for (dred.core.base.items) |base| {
        const table = try fresh.addTable(base.spec);
        for (0..base.num_rows) |ri| {
            const id: R.RowId = @intCast(ri);
            if (!base.isAlive(id) or base.isSubsumed(id)) continue;
            base.getRow(id, &row);
            _ = try fresh.insert(table, row[0..base.spec.arity]);
        }
    }
    var reference = try fresh.beginMaintenance(dred.core.rules, &.{}, .{});
    defer reference.deinit();
    try testing.expect((try reference.run(128)).saturated);
    for (dred.core.db.tables.items, fresh.tables.items) |actual, expected| {
        try testing.expectEqual(expected.activeRowCount(), actual.activeRowCount());
        for (0..actual.num_rows) |ri| {
            const id: R.RowId = @intCast(ri);
            if (!actual.isAlive(id) or actual.isSubsumed(id)) continue;
            actual.getRow(id, &row);
            const other = expected.lookupKey(row[0..actual.spec.n_keys]) orelse return error.TestExpectedEqual;
            for (0..actual.spec.arity) |col| try testing.expectEqual(row[col], expected.getCell(other, col));
        }
    }
}
fn cyclicDred(allocator: Allocator) !void {
    var db = R.Database.init(allocator);
    defer db.deinit();
    const edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
    const path = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });
    const unrelated = try db.addTable(.{ .name = "Unrelated", .arity = 1, .n_keys = 1 });
    for ([_][2]R.Value{ .{ 0, 1 }, .{ 1, 2 }, .{ 2, 3 }, .{ 0, 2 }, .{ 2, 1 } }) |pair| _ = try db.insert(edge, &pair);
    _ = try db.insert(unrelated, &.{99});
    var dred = try eg.DRedMaintenance.init(&db, &rules, .{});
    defer dred.deinit();
    try testing.expect((try dred.run(128)).saturated);
    try oracle(&dred);
    const layout = db.getTable(path).layout_version;
    const pointer = db.getTable(unrelated).cols[0].items.ptr;
    const version = db.getTable(unrelated).version;
    _ = try dred.retractFact(edge, &.{ 0, 1 });
    const first = try dred.run(128);
    try testing.expect(first.overdeleted > 0 and first.rederived > 0 and first.reference.reset_tables == 0);
    try testing.expect(db.lookup(path, &.{ 0, 1 }) != null); // Alternative 0->2->1 proof.
    try oracle(&dred);
    _ = try dred.retractFact(edge, &.{ 0, 2 });
    try testing.expect((try dred.run(128)).saturated);
    try testing.expect(db.lookup(path, &.{ 0, 1 }) == null and db.lookup(path, &.{ 0, 2 }) == null and db.lookup(path, &.{ 0, 3 }) == null);
    try oracle(&dred); // A cyclic 1<->2 justification must not sustain paths from 0.
    try testing.expectEqual(layout, db.getTable(path).layout_version);
    try testing.expectEqual(pointer, db.getTable(unrelated).cols[0].items.ptr);
    try testing.expectEqual(version, db.getTable(unrelated).version);
    _ = try dred.insertFact(edge, &.{ 0, 1 });
    try testing.expect((try dred.run(128)).saturated);
    try oracle(&dred);
}
test "G15 per-tuple DRed preserves alternative proofs and deletes cyclic support" {
    try cyclicDred(testing.allocator);
}
fn negativeDred(allocator: Allocator) !void {
    var db = R.Database.init(allocator);
    defer db.deinit();
    const node = try db.addTable(.{ .name = "Node", .arity = 1, .n_keys = 1 });
    const blocked = try db.addTable(.{ .name = "Blocked", .arity = 1, .n_keys = 1 });
    const allowed = try db.addTable(.{ .name = "Allowed", .arity = 1, .n_keys = 1 });
    _ = try db.insert(node, &.{0});
    _ = try db.insert(node, &.{1});
    _ = try db.insert(blocked, &.{0});
    const rs = [_]R.RelationalRule{.{ .name = "not-blocked", .query = .{ .atoms = &.{.{ .table = node, .terms = &.{.{ .variable = 0 }} }}, .not_in = &.{.{ .table = blocked, .terms = &.{.{ .variable = 0 }} }} }, .actions = &.{.{ .insert = .{ .table = allowed, .args = &.{.{ .variable = 0 }} } }} }};
    var dred = try eg.DRedMaintenance.init(&db, &rs, .{});
    defer dred.deinit();
    try testing.expect((try dred.run(128)).saturated);
    try oracle(&dred);
    _ = try dred.retractFact(blocked, &.{0});
    try testing.expect((try dred.run(128)).saturated);
    try oracle(&dred);
    try testing.expect(db.lookup(allowed, &.{0}) != null);
    _ = try dred.insertFact(blocked, &.{1});
    try testing.expect((try dred.run(128)).saturated);
    try oracle(&dred);
    try testing.expect(db.lookup(allowed, &.{1}) == null);
}
test "G15 DRed stratified negative watchers activate and invalidate exact tuples" {
    try negativeDred(testing.allocator);
}
fn latticeDred(allocator: Allocator) !void {
    var db = R.Database.init(allocator);
    defer db.deinit();
    const seed = try db.addTable(.{ .name = "Seed", .arity = 3, .n_keys = 3 });
    const dist = try db.addTable(.{ .name = "Dist", .arity = 2, .n_keys = 1, .merge = .min });
    const seen = try db.addTable(.{ .name = "Seen", .arity = 2, .n_keys = 2 });
    _ = try db.insert(seed, &.{ 0, 1, 5 });
    _ = try db.insert(seed, &.{ 0, 2, 10 });
    const rs = [_]R.RelationalRule{
        .{ .name = "candidate", .query = .{ .atoms = &.{.{ .table = seed, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 } } }} }, .actions = &.{.{ .insert = .{ .table = dist, .args = &.{ .{ .variable = 0 }, .{ .variable = 2 } } } }} },
        .{ .name = "winner", .query = .{ .atoms = &.{.{ .table = dist, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }} }, .actions = &.{.{ .insert = .{ .table = seen, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 } } } }} },
    };
    var dred = try eg.DRedMaintenance.init(&db, &rs, .{});
    defer dred.deinit();
    try testing.expect((try dred.run(128)).saturated);
    try oracle(&dred);
    _ = try dred.retractFact(seed, &.{ 0, 1, 5 });
    try testing.expect((try dred.run(128)).saturated);
    try oracle(&dred);
    try testing.expect(db.lookup(seen, &.{ 0, 5 }) == null and db.lookup(seen, &.{ 0, 10 }) != null);
    _ = try dred.updateFact(seed, &.{ 0, 2, 10 }, &.{ 0, 2, 3 });
    try testing.expect((try dred.run(128)).saturated);
    try oracle(&dred);
}
test "G15 DRed promotes subsumed lattice candidates without resetting relations" {
    try latticeDred(testing.allocator);
}
test "G15 DRed retains historical recursive lattice grounding through subsumption" {
    var db = R.Database.init(testing.allocator);
    defer db.deinit();
    const dist = try db.addTable(.{ .name = "Dist", .arity = 2, .n_keys = 1, .merge = .min });
    _ = try db.insert(dist, &.{ 0, 10 });
    const rs = [_]R.RelationalRule{
        .{ .name = "ten-five", .query = .{ .atoms = &.{.{ .table = dist, .terms = &.{ .{ .variable = 0 }, .{ .constant = 10 } } }} }, .actions = &.{.{ .insert = .{ .table = dist, .args = &.{ .{ .variable = 0 }, .{ .constant = 5 } } } }} },
        .{ .name = "five-cycle", .query = .{ .atoms = &.{.{ .table = dist, .terms = &.{ .{ .variable = 0 }, .{ .constant = 5 } } }} }, .actions = &.{.{ .insert = .{ .table = dist, .args = &.{ .{ .variable = 0 }, .{ .constant = 5 } } } }} },
    };
    var dred = try eg.DRedMaintenance.init(&db, &rs, .{});
    defer dred.deinit();
    try testing.expect((try dred.run(128)).saturated);
    try oracle(&dred);
    _ = try dred.retractFact(dist, &.{0});
    try testing.expect((try dred.run(128)).saturated);
    try oracle(&dred);
    try testing.expectEqual(@as(usize, 0), db.getTable(dist).rowCount());
}
test "G15 batched cyclic DRed mutations match fresh closure after every epoch" {
    var db = R.Database.init(testing.allocator);
    defer db.deinit();
    const edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
    _ = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });
    for (0..12) |u| _ = try db.insert(edge, &.{ @intCast(u), @intCast((u + 1) % 12) });
    var owner = try eg.DRedMaintenance.init(&db, &rules, .{});
    defer owner.deinit();
    try testing.expect((try owner.run(256)).saturated);
    var random: u64 = 0x7719c35af214de31;
    for (0..96) |_| {
        for (0..3) |_| {
            random = random *% 6364136223846793005 +% 1442695040888963407;
            const a: R.Value = @intCast((random >> 16) % 12);
            const b: R.Value = @intCast((random >> 32) % 12);
            if (random & 1 == 0) _ = try owner.retractFact(edge, &.{ a, b }) else _ = try owner.insertFact(edge, &.{ a, b });
        }
        const report = try owner.run(256);
        try testing.expect(report.saturated and report.reference.reset_tables == 0);
        try oracle(&owner);
    }
}
test "G15 deep DRed overdeletes and locally rederives historical alternative paths" {
    var db = R.Database.init(testing.allocator);
    defer db.deinit();
    const edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
    const path = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });
    for (0..4) |component| {
        const base: R.Value = @intCast(component * 33);
        for (0..32) |step| _ = try db.insert(edge, &.{ base + @as(R.Value, @intCast(step)), base + @as(R.Value, @intCast(step + 1)) });
        _ = try db.insert(edge, &.{ base + 29, base + 31 });
    }
    var owner = try eg.DRedMaintenance.init(&db, &rules, .{});
    defer owner.deinit();
    try testing.expect((try owner.run(256)).saturated);
    const layout = db.getTable(path).layout_version;
    for (0..2) |component| {
        const base: R.Value = @intCast(component * 33);
        _ = try owner.retractFact(edge, &.{ base + 30, base + 31 });
    }
    const report = try owner.run(256);
    try testing.expect(report.saturated and report.overdeleted > 100 and report.rederived > 100 and report.reference.reset_tables == 0);
    try testing.expectEqual(@as(usize, 2108), db.getTable(path).activeRowCount());
    try testing.expectEqual(layout, db.getTable(path).layout_version);
    try oracle(&owner);
}
fn oomDred(allocator: Allocator) !void {
    try cyclicDred(allocator);
    try negativeDred(allocator);
    try latticeDred(allocator);
}
test "OOM safety: G15 per-tuple DRed, negative watches, and lattice provenance" {
    try testing.checkAllAllocationFailures(testing.allocator, oomDred, .{});
}
