//! Reproducible G15 scale cases; all assertions are outside timed regions unless
//! noted. Stream times are compiler solve times, not simulated/GPU execution.
const std = @import("std");
const eg = @import("egraph");
const prior = @import("g14.zig");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Id = eg.Id;
const R = eg.relational;
const Graph = eg.EGraph(eg.dsl.DynNode, eg.NoAnalysis);
fn elapsed(start: Io.Timestamp, end: Io.Timestamp) u64 {
    return @intCast(start.durationTo(end).nanoseconds);
}
fn average(ns: u64, runs: usize, divisor: f64) f64 {
    return @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(runs)) / divisor;
}
const rules = [_]R.RelationalRule{
    .{ .name = "edge-path", .query = .{ .atoms = &.{.{ .table = @enumFromInt(0), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }} }, .actions = &.{.{ .insert = .{ .table = @enumFromInt(1), .args = &.{ .{ .variable = 0 }, .{ .variable = 1 } } } }} },
    .{ .name = "extend", .query = .{ .atoms = &.{ .{ .table = @enumFromInt(1), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }, .{ .table = @enumFromInt(0), .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } } } }, .actions = &.{.{ .insert = .{ .table = @enumFromInt(1), .args = &.{ .{ .variable = 0 }, .{ .variable = 2 } } } }} },
};
fn closure(db: *R.Database, components: usize, removed: bool) !void {
    const edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
    _ = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });
    for (0..components) |component| {
        const base: R.Value = @intCast(component * 33);
        for (0..32) |step| {
            if (removed and component < 2 and step == 30) continue;
            const from = base + @as(R.Value, @intCast(step));
            _ = try db.insert(edge, &.{ from, from + 1 });
        }
        _ = try db.insert(edge, &.{ base + 29, base + 31 });
    }
}
fn verifyClosure(db: *const R.Database, components: usize) !void {
    const path: R.TableId = @enumFromInt(1);
    if (db.getTable(path).activeRowCount() != components * 528 - 4) return error.G15DRedRegression;
    for (0..components) |component| {
        const base: R.Value = @intCast(component * 33);
        for (0..33) |u| for (u + 1..33) |v| {
            const expected = !(component < 2 and u == 30 and v >= 31);
            if ((db.lookup(path, &.{ base + @as(R.Value, @intCast(u)), base + @as(R.Value, @intCast(v)) }) != null) != expected) return error.G15DRedRegression;
        };
    }
}
fn dredBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    const runs: usize = 3;
    for ([_]usize{ 18, 179 }) |components| {
        var delta_ns: u64 = 0;
        var reference_ns: u64 = 0;
        var fresh_ns: u64 = 0;
        var deleted: usize = 0;
        var rederived: usize = 0;
        var checked: usize = 0;
        for (0..runs) |_| {
            var db = R.Database.init(allocator);
            defer db.deinit();
            try closure(&db, components, false);
            var owner = try db.beginDRedMaintenance(&rules, .{});
            defer owner.deinit();
            if (!(try owner.run(256)).saturated or db.getTable(@enumFromInt(1)).activeRowCount() != components * 528) return error.G15DRedRegression;
            const layout = db.getTable(@enumFromInt(1)).layout_version;
            const start = Io.Clock.awake.now(io);
            for (0..2) |component| {
                const from: R.Value = @intCast(component * 33 + 30);
                if (!try owner.retractFact(@enumFromInt(0), &.{ from, from + 1 })) return error.G15DRedRegression;
            }
            const report = try owner.run(256);
            delta_ns += elapsed(start, Io.Clock.awake.now(io));
            if (!report.saturated or report.reference.reset_tables != 0 or db.getTable(@enumFromInt(1)).layout_version != layout) return error.G15DRedRegression;
            verifyClosure(&db, components) catch return error.G15DRedRegression;
            deleted = report.overdeleted;
            rederived = report.rederived;
            checked = report.derivations_checked;
            var reference = R.Database.init(allocator);
            defer reference.deinit();
            try closure(&reference, components, false);
            var old = try reference.beginMaintenance(&rules, &.{}, .{ .fact_tables = &.{@enumFromInt(0)} });
            defer old.deinit();
            if (!(try old.run(256)).saturated) return error.G15DRedRegression;
            const ref_start = Io.Clock.awake.now(io);
            for (0..2) |component| {
                const from: R.Value = @intCast(component * 33 + 30);
                _ = try old.retractFact(@enumFromInt(0), &.{ from, from + 1 });
            }
            if (!(try old.run(256)).saturated) return error.G15DRedRegression;
            reference_ns += elapsed(ref_start, Io.Clock.awake.now(io));
            try verifyClosure(&reference, components);
            const full_start = Io.Clock.awake.now(io);
            var fresh = R.Database.init(allocator);
            defer fresh.deinit();
            try closure(&fresh, components, true);
            if (!(try fresh.runRules(&rules, 256)).saturated) return error.G15DRedRegression;
            fresh_ns += elapsed(full_start, Io.Clock.awake.now(io));
            try verifyClosure(&fresh, components);
        }
        try out.print("G15a.DRed {} facts / 32-deep chains: {d:.1} us vs G14 {d:.3} ms vs fresh {d:.3} ms ({d:.1}x G14; paths={}, overdelete={}, rederive={}, checks={}, exact=true)\n", .{ components * 561, average(delta_ns, runs, 1e3), average(reference_ns, runs, 1e6), average(fresh_ns, runs, 1e6), @as(f64, @floatFromInt(reference_ns)) / @as(f64, @floatFromInt(delta_ns)), components * 528 - 4, deleted, rederived, checked });
        try out.flush();
    }
}
const PeakCost = struct {
    pub const Cost = f64;
    pub fn nodeCost(_: *const @This(), n: *const eg.dsl.DynNode) f64 {
        return (prior.PeakCost{}).nodeCost(n);
    }
    pub fn outputBytes(_: *const @This(), n: *const eg.dsl.DynNode) u64 {
        return (prior.PeakCost{}).outputBytes(n);
    }
    pub fn scratchBytes(_: *const @This(), n: *const eg.dsl.DynNode) u64 {
        return (prior.PeakCost{}).scratchBytes(n);
    }
    pub fn aliasInput(_: *const @This(), n: *const eg.dsl.DynNode) ?u32 {
        return if (n.op == 3 or n.op == 6 or n.op == 7) 0 else null;
    }
};
fn forkCompiler(graph: *Graph, layers: usize) !Id {
    var previous = try graph.add(prior.compilerNode(0, 0, &.{}));
    for (0..layers) |layer| {
        var branches: [2]Id = undefined;
        for (0..2) |branch| {
            const weight = try graph.add(prior.compilerNode(0, @intCast(layer * 2 + branch + 1), &.{}));
            branches[branch] = try graph.add(prior.compilerNode(1, 0, &.{ previous, weight }));
            const compact = try graph.add(prior.compilerNode(2, 0, &.{ previous, weight }));
            _ = try graph.union_(branches[branch], compact);
        }
        const join = try graph.add(prior.compilerNode(3, 0, &branches));
        const norm = try graph.add(prior.compilerNode(6, 0, &.{join}));
        const compact = try graph.add(prior.compilerNode(7, 0, &.{join}));
        _ = try graph.union_(norm, compact);
        previous = norm;
    }
    _ = try graph.rebuild();
    return previous;
}
fn peakBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    const cf = PeakCost{};
    const runs: usize = 3;
    for ([_]usize{ 64, 128 }) |layers| {
        var graph = Graph.init(allocator);
        defer graph.deinit();
        const root = try forkCompiler(&graph, layers);
        for ([_]usize{ 1, 2, 4 }) |streams| {
            var ns: u64 = 0;
            var states: usize = 0;
            var peak_bytes: u64 = 0;
            for (0..runs) |_| {
                const start = Io.Clock.awake.now(io);
                var result = try eg.extractConcurrentPeakMemoryOptimal(eg.dsl.DynNode, eg.NoAnalysis, PeakCost, allocator, &graph, &cf, &.{root}, .{ .num_streams = streams, .memory_budget = 227 * 1024, .max_states = 0 });
                ns += elapsed(start, Io.Clock.awake.now(io));
                defer result.deinit(allocator);
                const expected = @as(f64, @floatFromInt(layers * @as(usize, if (streams == 1) 31 else 21)));
                if (!result.is_exact or result.makespan != expected or result.dag.nodes.items.len != layers * 6 + 1) return error.G15PeakRegression;
                states = result.search_states;
                peak_bytes = result.peak_bytes;
            }
            try out.print("G15b.Fork/join {}L {} streams / 1 CPU: {d:.3} ms (makespan={}, peak={} KiB, states={}, exact=true)\n", .{ layers, streams, average(ns, runs, 1e6), layers * @as(usize, if (streams == 1) 31 else 21), peak_bytes / 1024, states });
            try out.flush();
        }
        for ([_]usize{ 4, 8 }) |threads| {
            const pool = try eg.parallel.ParallelPool.init(allocator, threads);
            defer pool.deinit();
            var ns: u64 = 0;
            var states: usize = 0;
            for (0..runs) |_| {
                const start = Io.Clock.awake.now(io);
                var result = try eg.extractConcurrentPeakMemoryOptimal(eg.dsl.DynNode, eg.NoAnalysis, PeakCost, allocator, &graph, &cf, &.{root}, .{ .num_streams = 2, .memory_budget = 227 * 1024, .max_states = 0, .pool = pool });
                ns += elapsed(start, Io.Clock.awake.now(io));
                defer result.deinit(allocator);
                if (!result.is_exact or result.makespan != @as(f64, @floatFromInt(layers * 21))) return error.G15PeakRegression;
                states = result.search_states;
            }
            try out.print("G15b.Fork/join {}L 2 streams / {} CPUs: {d:.3} ms (makespan={}, states={}, exact=true)\n", .{ layers, threads, average(ns, runs, 1e6), layers * 21, states });
            try out.flush();
        }
        const start = Io.Clock.awake.now(io);
        var no_alias = try eg.extractConcurrentPeakMemoryOptimal(eg.dsl.DynNode, eg.NoAnalysis, PeakCost, allocator, &graph, &cf, &.{root}, .{ .num_streams = 2, .memory_budget = 227 * 1024, .max_states = 0, .allow_in_place = false });
        defer no_alias.deinit(allocator);
        const ns = elapsed(start, Io.Clock.awake.now(io));
        if (!no_alias.is_exact or no_alias.makespan != @as(f64, @floatFromInt(layers * 24))) return error.G15PeakRegression;
        try out.print("G15b.Fork/join {}L no in-place: {d:.3} ms (makespan={}, norm scratch+out cannot fit 227 KiB without alias)\n", .{ layers, @as(f64, @floatFromInt(ns)) / 1e6, layers * 24 });
        try out.flush();
    }
}
const beta_rules = [_]eg.SlottedRewrite{.{ .name = "beta", .kind = .{ .beta_reduce = .{ .op_var = 1, .op_lam = 2, .op_app = 3 } } }};
fn betaTerm(sg: *eg.SlottedEGraph, value: i64) !void {
    const x = eg.Slot.fromIndex(100);
    const y = eg.Slot.fromIndex(200);
    var bound = try sg.add(.{ .op = 1, .direct_slots = &.{x} });
    defer bound.deinit(sg.allocator);
    var lambda = try sg.add(.{ .op = 2, .binders = &.{x}, .children = &.{bound} });
    defer lambda.deinit(sg.allocator);
    var arg = try sg.add(.{ .op = 1, .payload = value, .direct_slots = &.{y} });
    defer arg.deinit(sg.allocator);
    var app = try sg.add(.{ .op = 3, .children = &.{ lambda, arg } });
    app.deinit(sg.allocator);
}
fn slottedBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    var sg = eg.SlottedEGraph.init(allocator);
    defer sg.deinit();
    var full = eg.SlottedEGraph.init(allocator);
    defer full.deinit();
    for (0..10_000) |i| {
        var a = try sg.add(.{ .op = 99, .payload = @intCast(i) });
        a.deinit(allocator);
        var b = try full.add(.{ .op = 99, .payload = @intCast(i) });
        b.deinit(allocator);
    }
    var tracker = eg.SlottedDeltaTracker.init(allocator);
    defer tracker.deinit();
    _ = try tracker.sync(&sg);
    const delta_runner = eg.SlottedRunner.init(.{ .iter_limit = 4, .node_limit = 20_000 });
    const full_runner = eg.SlottedRunner.init(.{ .iter_limit = 4, .node_limit = 20_000, .semi_naive = false });
    var delta_ns: u64 = 0;
    var full_ns: u64 = 0;
    var searched: usize = 0;
    const runs: usize = 10;
    for (0..runs) |i| {
        try betaTerm(&sg, @intCast(i + 1));
        try betaTerm(&full, @intCast(i + 1));
        const start = Io.Clock.awake.now(io);
        const report = try delta_runner.runIncrementalWithPool(&sg, &beta_rules, null, &tracker);
        const middle = Io.Clock.awake.now(io);
        const reference = try full_runner.run(&full, &beta_rules);
        const end = Io.Clock.awake.now(io);
        delta_ns += elapsed(start, middle);
        full_ns += elapsed(middle, end);
        searched += report.searched_classes;
        if (!report.saturated or !reference.saturated or sg.stats().total_nodes != full.stats().total_nodes or sg.stats().live_classes != full.stats().live_classes) return error.G15SlottedRegression;
    }
    try out.print("G15c.Persistent slotted delta / 10k unrelated: {d:.1} vs {d:.1} us ({d:.1}x, {} searched classes / {} batches, same nodes/classes)\n", .{ average(delta_ns, runs, 1e3), average(full_ns, runs, 1e3), @as(f64, @floatFromInt(full_ns)) / @as(f64, @floatFromInt(delta_ns)), searched, runs });
}
const ShapeLang = union(enum) {
    input: u64,
    safe: [1]Id,
    fast: [1]Id,
    join: [2]Id,
    pub fn children(self: *const @This()) []const Id {
        return switch (self.*) {
            .input => &.{},
            .safe => |*c| c,
            .fast => |*c| c,
            .join => |*c| c,
        };
    }
    pub fn childrenMut(self: *@This()) []Id {
        return switch (self.*) {
            .input => &.{},
            .safe => |*c| c,
            .fast => |*c| c,
            .join => |*c| c,
        };
    }
};
const ShapeAnalysis = struct {
    pub const Data = struct { upper: u32 = std.math.maxInt(u32) };
    pub fn make(_: *@This(), graph: anytype, n: *const ShapeLang) Data {
        return switch (n.*) {
            .input => |packed_val| .{ .upper = @truncate(packed_val & 0xFFFF) },
            .join => |c| .{ .upper = @max(graph.classData(c[0]).upper, graph.classData(c[1]).upper) },
            else => graph.classData(n.children()[0]).*,
        };
    }
    pub fn merge(_: *@This(), a: *Data, b: Data) eg.DidMerge {
        const old = a.upper;
        a.upper = @min(a.upper, b.upper);
        return .{ .a_changed = a.upper != old, .b_changed = a.upper != b.upper };
    }
};
const ShapeEG = eg.EGraph(ShapeLang, ShapeAnalysis);
const ShapeCost = struct {
    pub const Cost = usize;
    pub fn nodeCost(_: *const @This(), n: *const ShapeLang) usize {
        return switch (n.*) {
            .input => 1,
            .fast => 1,
            .safe => 4,
            .join => 2,
        };
    }
};
const ShapeModel = eg.DomainCostModel(ShapeLang, ShapeAnalysis, ShapeCost);
fn shapeAllowed(_: ?*const anyopaque, graph: *const ShapeEG, _: usize, match: *const eg.Match) bool {
    const x = match.subst.get(@enumFromInt(0)) orelse return false;
    return graph.classData(x).upper <= 16;
}
fn guidedDomainBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    const lhs = [_]eg.PatternNode(ShapeLang){ .{ .variable = @enumFromInt(0) }, .{ .enode = .{ .safe = .{Id.fromIndex(0)} } } };
    const rhs = [_]eg.PatternNode(ShapeLang){ .{ .variable = @enumFromInt(0) }, .{ .enode = .{ .fast = .{Id.fromIndex(0)} } } };
    const rw = [_]eg.Rewrite(ShapeLang, ShapeAnalysis){eg.Rewrite(ShapeLang, ShapeAnalysis).init("shape-fast", .fromSlice(&lhs), .fromSlice(&rhs))};
    const base = ShapeCost{};
    const guarded = ShapeModel.init(&base, .{ .allow = shapeAllowed });
    const unguarded = ShapeModel.init(&base, .{});
    const runs: usize = 20;
    var guarded_ns: u64 = 0;
    var unguarded_ns: u64 = 0;
    var pruned_matches: usize = 0;
    var guarded_nodes: usize = 0;
    var unguarded_nodes: usize = 0;
    for (0..runs) |_| {
        var g1 = ShapeEG.init(allocator);
        defer g1.deinit();
        var g2 = ShapeEG.init(allocator);
        defer g2.deinit();
        for (0..256) |i| {
            const bound: u64 = if (i % 8 == 0) 8 else 64;
            const key: u64 = (@as(u64, @intCast(i)) << 16) | bound;
            const in1 = try g1.add(.{ .input = key });
            _ = try g1.add(.{ .safe = .{in1} });
            const in2 = try g2.add(.{ .input = key });
            _ = try g2.add(.{ .safe = .{in2} });
        }
        _ = try g1.rebuild();
        _ = try g2.rebuild();
        const r1 = eg.GuidedRunner(ShapeLang, ShapeAnalysis, ShapeModel).init(&guarded, .{ .iter_limit = 2, .beam_width = 0, .prune_cost_factor = 0, .default_budget = .{ .max_matches_per_iter = 0 } });
        const r2 = eg.GuidedRunner(ShapeLang, ShapeAnalysis, ShapeModel).init(&unguarded, .{ .iter_limit = 2, .beam_width = 0, .prune_cost_factor = 0, .default_budget = .{ .max_matches_per_iter = 0 } });
        const t0 = Io.Clock.awake.now(io);
        const rep1 = try r1.run(&g1, &rw, &.{});
        const t1 = Io.Clock.awake.now(io);
        const rep2 = try r2.run(&g2, &rw, &.{});
        const t2 = Io.Clock.awake.now(io);
        guarded_ns += elapsed(t0, t1);
        unguarded_ns += elapsed(t1, t2);
        pruned_matches = rep1.domain_pruned_matches;
        guarded_nodes = g1.nodeCount();
        unguarded_nodes = g2.nodeCount();
        if (rep1.total_merges != 32 or rep1.domain_pruned_matches < 224 or rep2.total_merges != 256) return error.G15GuidedRegression;
    }
    try out.print("G15d.Guided live-analysis domain prune (256 terms): {d:.1} vs {d:.1} us ({d:.2}x, pruned={} infeasible before RHS, nodes={} vs {})\n", .{ average(guarded_ns, runs, 1e3), average(unguarded_ns, runs, 1e3), @as(f64, @floatFromInt(unguarded_ns)) / @as(f64, @floatFromInt(guarded_ns)), pruned_matches, guarded_nodes, unguarded_nodes });
}
fn topologyBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    // Structural fusion alternatives (same_deps == false) with 2^6 = 64 distinct
    // DAG topologies, measuring genuine ParallelPool multi-core solver speedup.
    var graph = Graph.init(allocator);
    defer graph.deinit();
    var prev = try graph.add(prior.compilerNode(0, 0, &.{}));
    for (0..6) |stage| {
        const w = try graph.add(prior.compilerNode(0, @intCast(stage + 1), &.{}));
        const a = try graph.add(prior.compilerNode(1, 0, &.{ prev, w }));
        const b = try graph.add(prior.compilerNode(2, 0, &.{ prev, w }));
        const join = try graph.add(prior.compilerNode(3, 0, &.{ a, b }));
        // Structural alternative: bypasses branch b (changes dependency topology!).
        const fused = try graph.add(prior.compilerNode(6, 0, &.{a}));
        _ = try graph.union_(join, fused);
        prev = join;
    }
    _ = try graph.rebuild();
    const cf = PeakCost{};
    const runs: usize = 3;
    var t1_ns: u64 = 0;
    for ([_]usize{ 1, 4, 8 }) |threads| {
        const pool: ?*eg.parallel.ParallelPool = if (threads > 1) try eg.parallel.ParallelPool.init(allocator, threads) else null;
        defer if (pool) |p| p.deinit();
        var ns: u64 = 0;
        var states: usize = 0;
        var makespan: f64 = 0;
        for (0..runs) |_| {
            const start = Io.Clock.awake.now(io);
            var res = try eg.extractConcurrentPeakMemoryOptimal(eg.dsl.DynNode, eg.NoAnalysis, PeakCost, allocator, &graph, &cf, &.{prev}, .{ .num_streams = 2, .memory_budget = 256 * 1024, .max_states = 0, .pool = pool });
            ns += elapsed(start, Io.Clock.awake.now(io));
            defer res.deinit(allocator);
            if (!res.is_exact) return error.G15PeakRegression;
            states = res.search_states;
            makespan = res.makespan;
        }
        if (threads == 1) t1_ns = ns;
        try out.print("G15b.Multi-topology 6-stage (64 DAGs, {}T CPU): {d:.3} ms ({d:.2}x vs 1T, makespan={d:.0}, states={}, exact=true)\n", .{ threads, average(ns, runs, 1e6), @as(f64, @floatFromInt(t1_ns)) / @as(f64, @floatFromInt(ns)), makespan, states });
        try out.flush();
    }
}
pub fn run(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    try out.print("\n--- G15 Support-Counted DRed, Exact In-Place/Concurrent Streams & Persistent Slotted Delta ---\n", .{});
    try dredBench(allocator, io, out);
    try peakBench(allocator, io, out);
    try topologyBench(allocator, io, out);
    try slottedBench(allocator, io, out);
    try guidedDomainBench(allocator, io, out);
}
pub fn main(init: std.process.Init) !void {
    var buffer: [8192]u8 = undefined;
    var stdout_writer: Io.File.Writer = .init(.stdout(), init.io, &buffer);
    var args = try init.minimal.args.iterateAllocator(init.gpa);
    defer args.deinit();
    _ = args.next();
    if (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--dred-only")) try dredBench(init.gpa, init.io, &stdout_writer.interface) else if (std.mem.eql(u8, arg, "--peak-only")) try peakBench(init.gpa, init.io, &stdout_writer.interface) else if (std.mem.eql(u8, arg, "--slotted-only")) try slottedBench(init.gpa, init.io, &stdout_writer.interface) else return error.InvalidArgument;
    } else try run(init.gpa, init.io, &stdout_writer.interface);
    try stdout_writer.interface.flush();
}
