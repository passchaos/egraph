const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const eg = @import("root.zig");
const R = eg.relational;

test "G16 compact DRed flat-slab provenance stays under 180 bytes/fact on 10k closure" {
    var db = R.Database.init(testing.allocator);
    defer db.deinit();
    const edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
    _ = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });
    for (0..18) |component| {
        const base: R.Value = @intCast(component * 33);
        for (0..32) |step| _ = try db.insert(edge, &.{ base + @as(R.Value, @intCast(step)), base + @as(R.Value, @intCast(step + 1)) });
        _ = try db.insert(edge, &.{ base + 29, base + 31 });
    }
    const rules = [_]R.RelationalRule{
        .{ .name = "ep", .query = .{ .atoms = &.{.{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }} }, .actions = &.{.{ .insert = .{ .table = @enumFromInt(1), .args = &.{ .{ .variable = 0 }, .{ .variable = 1 } } } }} },
        .{ .name = "ext", .query = .{ .atoms = &.{ .{ .table = @enumFromInt(1), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }, .{ .table = edge, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } } } }, .actions = &.{.{ .insert = .{ .table = @enumFromInt(1), .args = &.{ .{ .variable = 0 }, .{ .variable = 2 } } } }} },
    };
    var dred = try db.beginDRedMaintenance(&rules, .{});
    defer dred.deinit();
    const init_rep = try dred.run(256);
    try testing.expect(init_rep.saturated);
    try testing.expectEqual(@as(usize, 18 * 528), db.getTable(@enumFromInt(1)).activeRowCount());
    const bytes = dred.provenanceBytes();
    // 10,098 facts + ~10k derivations must stay under 1.8 MiB (~180 B/fact) in flat slabs.
    try testing.expect(bytes < 1_800_000);
    _ = try dred.retractFact(edge, &.{ 30, 31 });
    const rep = try dred.run(256);
    try testing.expect(rep.saturated and rep.reference.reset_tables == 0);
    try testing.expectEqual(@as(usize, 18 * 528 - 2), db.getTable(@enumFromInt(1)).activeRowCount());
}

fn cliG16Fixture(allocator: Allocator) !void {
    const script =
        \\(relation Edge (i64 i64))
        \\(relation Path (i64 i64))
        \\(Edge 0 1) (Edge 1 2) (Edge 2 3) (Edge 0 2) (Edge 2 1)
        \\(rule ((Edge a b)) ((Path a b)))
        \\(rule ((Path a b) (Edge b c)) ((Path a c)))
        \\(check-dred
        \\  (retract (Edge 0 1))
        \\  (expect (Path 0 1))
        \\  (retract (Edge 0 2))
        \\  (absent (Path 0 1))
        \\  (count Path 6))
        \\(datatype Op (Input) (BranchA Op) (BranchB Op) (Join Op Op))
        \\(set-cost Input 0) (set-memory Input 64 0 -1)
        \\(set-cost BranchA 3) (set-memory BranchA 64 0 0)
        \\(set-cost BranchB 4) (set-memory BranchB 64 32 0)
        \\(set-cost Join 2) (set-memory Join 64 0 0)
        \\(let root (Join (BranchA (Input)) (BranchB (Input))))
        \\(peak-extract root 256)
        \\(stream-extract root 256 2)
    ;
    var sess = eg.dsl.DslSession.init(allocator);
    defer sess.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    try sess.evalSource(script, &out);
    try testing.expect(std.mem.indexOf(u8, out.items, "(dred-ok ") != null);
    try testing.expect(std.mem.indexOf(u8, out.items, "(peak-result cost 9.000 peak 160 exact true)") != null);
    try testing.expect(std.mem.indexOf(u8, out.items, "(stream-result makespan 6.000 cost 9.000 peak 224 streams 2 ") != null);
    try testing.expectEqual(@as(usize, 1), sess.telemetry.dred_checks);
    try testing.expectEqual(@as(usize, 1), sess.telemetry.peak_extractions);
    try testing.expectEqual(@as(usize, 1), sess.telemetry.stream_extractions);
    try testing.expect(sess.telemetry.checks_passed >= 3);
}

test "G16 CLI DSL supports check-dred, peak-extract, stream-extract, and telemetry" {
    try cliG16Fixture(testing.allocator);
}

test "G16 CLI check-dred rejects stale facts and peak-extract respects :no-alias" {
    var sess = eg.dsl.DslSession.init(testing.allocator);
    defer sess.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(testing.allocator);
    const bad_dred =
        \\(relation Edge (i64 i64))
        \\(relation Path (i64 i64))
        \\(Edge 0 1)
        \\(rule ((Edge a b)) ((Path a b)))
        \\(check-dred (retract (Edge 0 1)) (expect (Path 0 1)))
    ;
    try testing.expectError(error.CheckFailed, sess.evalSource(bad_dred, &out));

    var sess2 = eg.dsl.DslSession.init(testing.allocator);
    defer sess2.deinit();
    const tight_alias =
        \\(datatype Op (Input) (Norm Op))
        \\(set-cost Input 0) (set-memory Input 64 0 -1)
        \\(set-cost Norm 1) (set-memory Norm 64 64 0)
        \\(let r (Norm (Input)))
        \\(peak-extract r 128)
        \\(peak-extract r 128 :no-alias)
    ;
    try testing.expectError(error.InfeasibleBudget, sess2.evalSource(tight_alias, &out));
}

test "OOM safety: G16 CLI check-dred, peak-extract, and stream-extract" {
    try testing.checkAllAllocationFailures(testing.allocator, cliG16Fixture, .{});
}
