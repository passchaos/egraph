//! G14 compiler, exact truth-maintenance, and native C ABI benchmarks.
//! Can run alone, and is also called by vs_egg_egglog.zig.
const std = @import("std");
const eg = @import("egraph");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Id = eg.Id;
const rel = eg.relational;

fn elapsed(start: Io.Timestamp, end: Io.Timestamp) u64 {
    return @intCast(start.durationTo(end).nanoseconds);
}
fn average(ns: u64, runs: usize, divisor: f64) f64 {
    return @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(runs)) / divisor;
}
pub const PeakCost = struct {
    pub const Cost = f64;
    pub fn nodeCost(_: *const @This(), node: *const eg.dsl.DynNode) f64 {
        return switch (node.op) {
            1 => 10,
            2 => 14,
            3 => 2,
            4 => 1,
            5 => 2,
            6 => 5,
            7 => 8,
            else => 0,
        };
    }
    pub fn outputBytes(_: *const @This(), node: *const eg.dsl.DynNode) u64 {
        return 1024 * switch (node.op) {
            0 => @as(u64, if (node.payload == 0) 64 else 0),
            1, 4 => @as(u64, 96),
            else => @as(u64, 64),
        };
    }
    pub fn scratchBytes(_: *const @This(), node: *const eg.dsl.DynNode) u64 {
        return 1024 * switch (node.op) {
            1 => @as(u64, 64),
            6 => @as(u64, 128),
            7 => @as(u64, 32),
            else => @as(u64, 0),
        };
    }
};
pub fn compilerNode(op: u16, payload: i64, children: []const Id) eg.dsl.DynNode {
    var node = eg.dsl.DynNode{ .op = op, .payload = payload, .arity = @intCast(children.len) };
    for (children, 0..) |child, i| node.children_buf[i] = child;
    return node;
}
fn compilerGraph(graph: *eg.EGraph(eg.dsl.DynNode, eg.NoAnalysis), layers: usize) !Id {
    var previous = try graph.add(compilerNode(0, 0, &.{}));
    for (0..layers) |layer| {
        const weight = try graph.add(compilerNode(0, @intCast(layer * 2 + 1), &.{}));
        const bias_param = try graph.add(compilerNode(0, @intCast(layer * 2 + 2), &.{}));
        const mm = try graph.add(compilerNode(1, 0, &.{ previous, weight }));
        const mm_compact = try graph.add(compilerNode(2, 0, &.{ previous, weight }));
        _ = try graph.union_(mm, mm_compact);
        const bias = try graph.add(compilerNode(3, 0, &.{ mm, bias_param }));
        const residual = try graph.add(compilerNode(4, 0, &.{ previous, bias }));
        const residual_compact = try graph.add(compilerNode(5, 0, &.{ previous, bias }));
        _ = try graph.union_(residual, residual_compact);
        const norm = try graph.add(compilerNode(6, 0, &.{residual}));
        const norm_compact = try graph.add(compilerNode(7, 0, &.{residual}));
        _ = try graph.union_(norm, norm_compact);
        previous = norm;
    }
    _ = try graph.rebuild();
    return previous;
}
fn peakBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    const cf = PeakCost{};
    const runs = 5;
    for ([_]usize{ 16, 32, 64 }) |layers| {
        var graph = eg.EGraph(eg.dsl.DynNode, eg.NoAnalysis).init(allocator);
        defer graph.deinit();
        const root = try compilerGraph(&graph, layers);
        for ([_]u64{ 192, 227, 256, 288 }) |kib| {
            var ns: u64 = 0;
            var states: usize = 0;
            var width: usize = 0;
            var peak: u64 = 0;
            const per_layer: f64 = switch (kib) {
                192 => 26,
                227 => 21,
                256 => 19,
                else => 18,
            };
            const expected = per_layer * @as(f64, @floatFromInt(layers));
            for (0..runs) |_| {
                const start = Io.Clock.awake.now(io);
                var result = try eg.extractPeakMemoryOptimal(eg.dsl.DynNode, eg.NoAnalysis, PeakCost, allocator, &graph, &cf, &.{root}, .{ .memory_budget = kib * 1024 });
                ns += elapsed(start, Io.Clock.awake.now(io));
                defer result.deinit(allocator);
                if (!result.is_exact or result.cost != expected or result.peak_bytes > kib * 1024 or result.dag.nodes.items.len != layers * 6 + 1) return error.G14PeakRegression;
                states = result.search_states;
                width = result.treewidth;
                peak = result.peak_bytes / 1024;
            }
            try out.print("G14a.Peak-live {}L @ {} KiB:              {d:7.3} ms  (cost={d:.0}, peak={} KiB, tw={}, states={}, exact=true)\n", .{ layers, kib, average(ns, runs, 1e6), expected, peak, width, states });
        }
    }
}

const closure_rules = [_]rel.RelationalRule{
    .{ .name = "edge-path", .query = .{ .atoms = &.{.{ .table = @enumFromInt(0), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }} }, .actions = &.{.{ .insert = .{ .table = @enumFromInt(1), .args = &.{ .{ .variable = 0 }, .{ .variable = 1 } } } }} },
    .{ .name = "extend-path", .query = .{ .atoms = &.{ .{ .table = @enumFromInt(1), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }, .{ .table = @enumFromInt(0), .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } } } }, .actions = &.{.{ .insert = .{ .table = @enumFromInt(1), .args = &.{ .{ .variable = 0 }, .{ .variable = 2 } } } }} },
};
fn closureGraph(db: *rel.Database, removed: bool) !void {
    const edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
    _ = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });
    const payload = try db.addTable(.{ .name = "Payload", .arity = 1, .n_keys = 1 });
    for (0..16) |component| {
        for (0..15) |step| {
            if (removed and component == 0 and step == 7) continue;
            const from: rel.Value = @intCast(component * 16 + step);
            _ = try db.insert(edge, &.{ from, from + 1 });
        }
    }
    for (0..5000) |key| _ = try db.insert(payload, &.{@intCast(key)});
}
fn closureBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    const runs = 5;
    var incremental_ns: u64 = 0;
    var fresh_ns: u64 = 0;
    for (0..runs) |_| {
        var db = rel.Database.init(allocator);
        defer db.deinit();
        try closureGraph(&db, false);
        var maintenance = try db.beginMaintenance(&closure_rules, &.{}, .{ .fact_tables = &.{ @enumFromInt(0), @enumFromInt(2) } });
        defer maintenance.deinit();
        if (!(try maintenance.run(32)).saturated or db.getTable(@enumFromInt(1)).rowCount() != 1920) return error.G14ClosureRegression;
        const untouched = db.getTable(@enumFromInt(2)).cols[0].items.ptr;
        const untouched_version = db.getTable(@enumFromInt(2)).version;
        const start = Io.Clock.awake.now(io);
        if (!try maintenance.retractFact(@enumFromInt(0), &.{ 7, 8 })) return error.G14ClosureRegression;
        const report = try maintenance.run(32);
        incremental_ns += elapsed(start, Io.Clock.awake.now(io));
        if (!report.saturated or report.reset_tables != 1 or db.getTable(@enumFromInt(1)).rowCount() != 1856 or untouched != db.getTable(@enumFromInt(2)).cols[0].items.ptr or untouched_version != db.getTable(@enumFromInt(2)).version) return error.G14ClosureRegression;
        const fresh_start = Io.Clock.awake.now(io);
        var fresh = rel.Database.init(allocator);
        defer fresh.deinit();
        try closureGraph(&fresh, true);
        const fresh_report = try fresh.runRules(&closure_rules, 32);
        fresh_ns += elapsed(fresh_start, Io.Clock.awake.now(io));
        if (!fresh_report.saturated or fresh.getTable(@enumFromInt(1)).rowCount() != 1856) return error.G14ClosureRegression;
    }
    const delta_us = average(incremental_ns, runs, 1e3);
    const full_us = average(fresh_ns, runs, 1e3);
    try out.print("G14b.Exact retraction vs fresh closure:    {d:7.1} vs {d:7.1} us  ({d:.1}x, paths=1856 both, 5k unrelated rows untouched)\n", .{ delta_us, full_us, full_us / @max(delta_us, 0.001) });
}
const aggregate_specs = [_]rel.AggregateSpec{
    .{ .source = @enumFromInt(0), .target = @enumFromInt(1), .group_cols = &.{0}, .value_col = 2, .op = .sum },
    .{ .source = @enumFromInt(0), .target = @enumFromInt(2), .group_cols = &.{0}, .op = .count },
    .{ .source = @enumFromInt(0), .target = @enumFromInt(3), .group_cols = &.{0}, .value_col = 2, .op = .min },
    .{ .source = @enumFromInt(0), .target = @enumFromInt(4), .group_cols = &.{0}, .value_col = 2, .op = .max },
};
fn aggregateGraph(db: *rel.Database, updated: bool) !void {
    const source = try db.addTable(.{ .name = "Metric", .arity = 3, .n_keys = 2, .merge = .overwrite });
    for ([_][]const u8{ "Sum", "Count", "Min", "Max" }) |name| _ = try db.addTable(.{ .name = name, .arity = 2, .n_keys = 1, .merge = .overwrite });
    for (0..1000) |group| {
        for (0..100) |item| {
            const value: rel.Value = @intCast(if (updated and group == 42 and item == 0) 101 else item + 1);
            _ = try db.insert(source, &.{ @intCast(group), @intCast(item), value });
        }
    }
}
fn verifyAggregates(db: *const rel.Database) !void {
    for ([_]rel.Value{ 5150, 100, 2, 101 }, 1..) |expected, ti| {
        const table = db.getTable(@enumFromInt(ti));
        const row = table.lookupKey(&.{42}) orelse return error.G14AggregateRegression;
        if (table.rowCount() != 1000 or table.getCell(row, 1) != expected) return error.G14AggregateRegression;
    }
}
fn aggregateBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    const runs = 5;
    var incremental_ns: u64 = 0;
    var fresh_ns: u64 = 0;
    for (0..runs) |_| {
        var db = rel.Database.init(allocator);
        defer db.deinit();
        try aggregateGraph(&db, false);
        var maintenance = try db.beginMaintenance(&.{}, &aggregate_specs, .{});
        defer maintenance.deinit();
        if (!(try maintenance.run(16)).saturated) return error.G14AggregateRegression;
        const start = Io.Clock.awake.now(io);
        if (!try maintenance.updateFact(@enumFromInt(0), &.{ 42, 0 }, &.{ 42, 0, 101 })) return error.G14AggregateRegression;
        const report = try maintenance.run(16);
        incremental_ns += elapsed(start, Io.Clock.awake.now(io));
        if (!report.saturated or report.aggregate_groups_touched != 4 or report.reset_tables != 0) return error.G14AggregateRegression;
        try verifyAggregates(&db);
        const fresh_start = Io.Clock.awake.now(io);
        var fresh = rel.Database.init(allocator);
        defer fresh.deinit();
        try aggregateGraph(&fresh, true);
        var fresh_maintenance = try fresh.beginMaintenance(&.{}, &aggregate_specs, .{});
        defer fresh_maintenance.deinit();
        const fresh_report = try fresh_maintenance.run(16);
        fresh_ns += elapsed(fresh_start, Io.Clock.awake.now(io));
        if (!fresh_report.saturated) return error.G14AggregateRegression;
        try verifyAggregates(&fresh);
    }
    const delta_us = average(incremental_ns, runs, 1e3);
    const full_us = average(fresh_ns, runs, 1e3);
    try out.print("G14b.100k-row sum/count/min/max update:    {d:7.1} vs {d:7.1} us  ({d:.1}x vs fresh, 4/4000 groups touched, exact values)\n", .{ delta_us, full_us, full_us / @max(delta_us, 0.001) });
}

fn nativeBench(io: Io, out: *Io.Writer) !void {
    const c = eg.c_abi;
    const lhs = [_]c.EGraphPatternNode{ .{ .kind = 0, .variable = 0 }, .{ .kind = 1, .op = 0 }, .{ .kind = 1, .op = 3, .arity = 2, .children = .{ 0, 1, 0, 0 } } };
    const rhs = [_]c.EGraphPatternNode{.{ .kind = 0, .variable = 0 }};
    const rules = [_]c.EGraphRewrite{.{ .lhs = &lhs, .num_lhs = lhs.len, .rhs = &rhs, .num_rhs = rhs.len, .priority = 10 }};
    const costs = [_]f64{ 1, 1, 1, 1 };
    const runs = 20;
    var guide_ns: u64 = 0;
    for (0..runs) |_| {
        const h = c.egraph_new() orelse return error.OutOfMemory;
        defer c.egraph_free(h);
        const symbol = c.egraph_add_node(h, 1, 42, null, 0);
        const zero = c.egraph_add_node(h, 0, 0, null, 0);
        const children = [_]u32{ symbol, zero };
        const root = c.egraph_add_node(h, 3, 0, &children, 2);
        if (root == c.EGRAPH_INVALID_ID) return error.G14NativeRegression;
        var config: c.EGraphGuidedConfig = .{};
        c.egraph_guided_config_default(&config);
        config.iter_limit = 4;
        config.keep_top_k_per_class = 1;
        config.prune_cost_factor = 1.5;
        var report: c.EGraphGuidedReport = .{};
        const roots = [_]u32{root};
        const start = Io.Clock.awake.now(io);
        const status = c.egraph_guided_saturate(h, &rules, 1, &costs, costs.len, &roots, 1, &config, &report);
        guide_ns += elapsed(start, Io.Clock.awake.now(io));
        if (status != c.EGRAPH_OK or report.total_merges == 0 or report.nodes_pruned == 0 or report.final_nodes != 2 or c.egraph_find(h, symbol) != c.egraph_find(h, root)) return error.G14NativeRegression;
    }
    const h = c.egraph_slotted_new() orelse return error.OutOfMemory;
    defer c.egraph_slotted_free(h);
    var last: c.EGraphSlottedApplied = .{};
    defer c.egraph_slotted_applied_free(h, &last);
    for (0..128) |k| {
        const slots = [_]u32{ @intCast(k * 2 + 100), @intCast(k * 2 + 101) };
        const binders = [_]u32{slots[0]};
        var leaf: c.EGraphSlottedApplied = .{};
        defer c.egraph_slotted_applied_free(h, &leaf);
        if (c.egraph_slotted_add(h, 1, @intCast(k), null, 0, &slots, 2, null, 0, &leaf) != c.EGRAPH_OK) return error.G14NativeRegression;
        var sum: c.EGraphSlottedApplied = .{};
        if (c.egraph_slotted_add(h, 3, 0, &binders, 1, null, 0, @ptrCast(&leaf), 1, &sum) != c.EGRAPH_OK) return error.G14NativeRegression;
        if (k == 127) last = sum else c.egraph_slotted_applied_free(h, &sum);
    }
    if (c.egraph_slotted_rebuild(h, null) != c.EGRAPH_OK or c.egraph_slotted_node_count(h) != 256) return error.G14NativeRegression;
    var save_ns: u64 = 0;
    var load_ns: u64 = 0;
    var size: usize = 0;
    for (0..5) |_| {
        var bytes: ?[*]u8 = null;
        var len: usize = 0;
        const start = Io.Clock.awake.now(io);
        if (c.egraph_slotted_save_snapshot(h, &bytes, &len) != c.EGRAPH_OK) return error.G14NativeRegression;
        const saved = Io.Clock.awake.now(io);
        defer c.egraph_bytes_free(bytes, len);
        var loaded: ?*c.EGraphSlottedHandle = null;
        if (c.egraph_slotted_load_snapshot(bytes, len, &loaded) != c.EGRAPH_OK) return error.G14NativeRegression;
        const restored = Io.Clock.awake.now(io);
        defer c.egraph_slotted_free(loaded);
        save_ns += elapsed(start, saved);
        load_ns += elapsed(saved, restored);
        size = len;
        var canonical: c.EGraphSlottedApplied = .{};
        defer c.egraph_slotted_applied_free(loaded, &canonical);
        var equivalent: c_int = 0;
        if (c.egraph_slotted_node_count(loaded) != 256 or c.egraph_verify_snapshot(bytes, len) != c.EGRAPH_OK or c.egraph_slotted_find(loaded, &last, &canonical) != c.EGRAPH_OK or c.egraph_slotted_equiv(loaded, &last, &canonical, &equivalent) != c.EGRAPH_OK or equivalent != 1) return error.G14NativeRegression;
    }
    try out.print("G14c.Native guided C ABI:                {d:7.1} us  (native patterns, merges+pruning verified)\n", .{average(guide_ns, runs, 1e3)});
    try out.print("G14c.Native EGRPH02 128-binder save/load: {d:7.1}/{d:7.1} us  ({} bytes, 256 nodes, verified roundtrip)\n", .{ average(save_ns, 5, 1e3), average(load_ns, 5, 1e3), size });
}

pub fn run(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    try out.print("\n--- G14 Peak-Live Compiler Extraction, Exact Maintenance & Native C ABI ---\n", .{});
    try peakBench(allocator, io, out);
    try closureBench(allocator, io, out);
    try aggregateBench(allocator, io, out);
    try nativeBench(io, out);
}
pub fn main(init: std.process.Init) !void {
    var buffer: [8192]u8 = undefined;
    var stdout_writer: Io.File.Writer = .init(.stdout(), init.io, &buffer);
    var args = try init.minimal.args.iterateAllocator(init.gpa);
    defer args.deinit();
    _ = args.next();
    if (args.next()) |arg| {
        if (!std.mem.eql(u8, arg, "--closure-only")) return error.InvalidArgument;
        try closureBench(init.gpa, init.io, &stdout_writer.interface);
    } else try run(init.gpa, init.io, &stdout_writer.interface);
    try stdout_writer.interface.flush();
}
