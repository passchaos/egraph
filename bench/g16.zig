//! G16 benchmarks: compact flat-slab DRed memory/latency, AC canonical n-ary
//! flattening vs exponential binary AC saturation, and v1.0.0 CLI showcase.
const std = @import("std");
const eg = @import("egraph");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Id = eg.Id;
const R = eg.relational;

fn elapsed(start: Io.Timestamp, end: Io.Timestamp) u64 {
    return @intCast(start.durationTo(end).nanoseconds);
}
fn average(ns: u64, runs: usize, divisor: f64) f64 {
    return @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(runs)) / divisor;
}

const dred_rules = [_]R.RelationalRule{
    .{ .name = "edge-path", .query = .{ .atoms = &.{.{ .table = @enumFromInt(0), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }} }, .actions = &.{.{ .insert = .{ .table = @enumFromInt(1), .args = &.{ .{ .variable = 0 }, .{ .variable = 1 } } } }} },
    .{ .name = "extend", .query = .{ .atoms = &.{ .{ .table = @enumFromInt(1), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }, .{ .table = @enumFromInt(0), .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } } } }, .actions = &.{.{ .insert = .{ .table = @enumFromInt(1), .args = &.{ .{ .variable = 0 }, .{ .variable = 2 } } } }} },
};

fn buildClosure(db: *R.Database, components: usize) !void {
    const edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
    _ = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });
    for (0..components) |component| {
        const base: R.Value = @intCast(component * 33);
        for (0..32) |step| _ = try db.insert(edge, &.{ base + @as(R.Value, @intCast(step)), base + @as(R.Value, @intCast(step + 1)) });
        _ = try db.insert(edge, &.{ base + 29, base + 31 });
    }
}

fn dredCompactBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    const runs: usize = 3;
    for ([_]usize{ 18, 179 }) |components| {
        var delta_ns: u64 = 0;
        var prov_bytes: usize = 0;
        var tuples: usize = 0;
        var derivs: usize = 0;
        for (0..runs) |_| {
            var db = R.Database.init(allocator);
            defer db.deinit();
            try buildClosure(&db, components);
            var owner = try db.beginDRedMaintenance(&dred_rules, .{});
            defer owner.deinit();
            if (!(try owner.run(256)).saturated) return error.G16DRedRegression;
            prov_bytes = owner.provenanceBytes();
            const start = Io.Clock.awake.now(io);
            for (0..2) |c| {
                const from: R.Value = @intCast(c * 33 + 30);
                if (!try owner.retractFact(@enumFromInt(0), &.{ from, from + 1 })) return error.G16DRedRegression;
            }
            const rep = try owner.run(256);
            delta_ns += elapsed(start, Io.Clock.awake.now(io));
            if (!rep.saturated or rep.reference.reset_tables != 0 or db.getTable(@enumFromInt(1)).activeRowCount() != components * 528 - 4) return error.G16DRedRegression;
            tuples = rep.tuples;
            derivs = rep.derivations;
        }
        const facts = components * 561;
        const mib = @as(f64, @floatFromInt(prov_bytes)) / (1024.0 * 1024.0);
        const bpf = @as(f64, @floatFromInt(prov_bytes)) / @as(f64, @floatFromInt(facts));
        try out.print("G16a.Compact DRed {} facts: {d:6.1} us  (prov={d:.2} MiB = {d:.0} B/fact, tuples={}, derivs={}, exact=true)\n", .{
            facts,
            average(delta_ns, runs, 1e3),
            mib,
            bpf,
            tuples,
            derivs,
        });
        try out.flush();
    }
}

const OP_SYM: u16 = 0;
const OP_NUM: u16 = 1;
const OP_NEG: u16 = 2;
const OP_ADD: u16 = 3;
const OP_MUL: u16 = 4;

const BinMath = union(enum) {
    sym: u16,
    num: i64,
    neg: [1]Id,
    add: [2]Id,
    pub fn children(self: *const @This()) []const Id {
        return switch (self.*) {
            .sym, .num => &.{},
            .neg => |*c| c,
            .add => |*c| c,
        };
    }
    pub fn childrenMut(self: *@This()) []Id {
        return switch (self.*) {
            .sym, .num => &.{},
            .neg => |*c| c,
            .add => |*c| c,
        };
    }
};

fn runBinaryAcCancel(allocator: Allocator, n_terms: usize, node_limit: usize) !struct { nodes: usize, classes: usize, simplified: bool, saturated: bool } {
    var g = eg.EGraph(BinMath, eg.NoAnalysis).init(allocator);
    defer g.deinit();
    const zero = try g.add(.{ .num = 0 });
    _ = zero;
    var syms: [12]Id = undefined;
    for (0..n_terms - 1) |i| syms[i] = try g.add(.{ .sym = @intCast(i) });
    const neg_s0 = try g.add(.{ .neg = .{syms[0]} });
    // Build ((((s0 + s1) + s2) + ... + s_{N-2}) + neg(s0))
    var root = syms[0];
    for (1..n_terms - 1) |i| root = try g.add(.{ .add = .{ root, syms[i] } });
    root = try g.add(.{ .add = .{ root, neg_s0 } });
    _ = try g.rebuild();

    const v0: eg.Var = .fromIndex(0);
    const v1: eg.Var = .fromIndex(1);
    const v2: eg.Var = .fromIndex(2);
    const p0: Id = .fromIndex(0);
    const p1: Id = .fromIndex(1);
    const p2: Id = .fromIndex(2);
    const p3: Id = .fromIndex(3);

    const comm_l = [_]eg.PatternNode(BinMath){ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .add = .{ p0, p1 } } } };
    const comm_r = [_]eg.PatternNode(BinMath){ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .add = .{ p1, p0 } } } };

    const assoc_r_l = [_]eg.PatternNode(BinMath){ .{ .variable = v0 }, .{ .variable = v1 }, .{ .variable = v2 }, .{ .enode = .{ .add = .{ p0, p1 } } }, .{ .enode = .{ .add = .{ p3, p2 } } } };
    const assoc_r_r = [_]eg.PatternNode(BinMath){ .{ .variable = v0 }, .{ .variable = v1 }, .{ .variable = v2 }, .{ .enode = .{ .add = .{ p1, p2 } } }, .{ .enode = .{ .add = .{ p0, p3 } } } };

    const assoc_l_l = [_]eg.PatternNode(BinMath){ .{ .variable = v0 }, .{ .variable = v1 }, .{ .variable = v2 }, .{ .enode = .{ .add = .{ p1, p2 } } }, .{ .enode = .{ .add = .{ p0, p3 } } } };
    const assoc_l_r = [_]eg.PatternNode(BinMath){ .{ .variable = v0 }, .{ .variable = v1 }, .{ .variable = v2 }, .{ .enode = .{ .add = .{ p0, p1 } } }, .{ .enode = .{ .add = .{ p3, p2 } } } };

    const cancel_l = [_]eg.PatternNode(BinMath){ .{ .variable = v0 }, .{ .enode = .{ .neg = .{p0} } }, .{ .enode = .{ .add = .{ p0, p1 } } } };
    const cancel_r = [_]eg.PatternNode(BinMath){.{ .enode = .{ .num = 0 } }};

    const add0_l = [_]eg.PatternNode(BinMath){ .{ .variable = v0 }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .add = .{ p0, p1 } } } };
    const add0_r = [_]eg.PatternNode(BinMath){.{ .variable = v0 }};

    const rules = [_]eg.Rewrite(BinMath, eg.NoAnalysis){
        .init("comm", .fromSlice(&comm_l), .fromSlice(&comm_r)),
        .init("assoc-r", .fromSlice(&assoc_r_l), .fromSlice(&assoc_r_r)),
        .init("assoc-l", .fromSlice(&assoc_l_l), .fromSlice(&assoc_l_r)),
        .init("cancel", .fromSlice(&cancel_l), .fromSlice(&cancel_r)),
        .init("add-zero", .fromSlice(&add0_l), .fromSlice(&add0_r)),
    };
    var rep = try eg.Runner(BinMath, eg.NoAnalysis).init(.{
        .iter_limit = 30,
        .node_limit = node_limit,
        .scheduler = .simple,
    }).run(&g, &rules);
    defer rep.deinit(allocator);

    const cf = eg.AstSize(BinMath){};
    var te = try eg.TreeExtractor(BinMath, eg.NoAnalysis, eg.AstSize(BinMath)).init(allocator, &g, &cf);
    defer te.deinit();
    var ext = try te.extractBest(root);
    defer ext.deinit(allocator);
    const expected_ast_size = 2 * (n_terms - 2) - 1;
    return .{
        .nodes = g.nodeCount(),
        .classes = g.classCount(),
        .simplified = ext.cost == expected_ast_size,
        .saturated = rep.stop_reason == .saturated,
    };
}

fn acBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    const cancel_lhs = [_]eg.AcPatNode{
        .{ .variable = 0 },
        .{ .regular = .{ .op = OP_NEG, .children = &.{0} } },
        .{ .ac = .{ .op = OP_ADD, .args = &.{ 0, 1 }, .rest_var = 1 } },
    };
    const cancel_rhs = [_]eg.AcPatNode{.{ .variable = 1 }};
    const ac_rules = [_]eg.AcRewrite{
        .{ .name = "add-cancel", .lhs = .fromSlice(&cancel_lhs), .rhs = .fromSlice(&cancel_rhs) },
    };

    for ([_]usize{ 6, 8, 10 }) |n_terms| {
        const ac_runs: usize = 200;
        var ac_ns: u64 = 0;
        var ac_nodes: usize = 0;
        var ac_classes: usize = 0;
        for (0..ac_runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var g = eg.AcEGraph.init(allocator);
            defer g.deinit();
            const zero = try g.addLeaf(OP_NUM, 0);
            try g.registerAc(.{ .op = OP_ADD, .identity = zero });
            var syms: [12]Id = undefined;
            for (0..n_terms - 1) |i| syms[i] = try g.addLeaf(OP_SYM, @intCast(i));
            const neg_s0 = try g.add(OP_NEG, 0, &.{syms[0]});
            var root = syms[0];
            for (1..n_terms - 1) |i| root = try g.add(OP_ADD, 0, &.{ root, syms[i] });
            root = try g.add(OP_ADD, 0, &.{ root, neg_s0 });
            const rep = try eg.AcRunner.init(.{ .iter_limit = 8 }).run(&g, &ac_rules);
            ac_ns += elapsed(t0, Io.Clock.awake.now(io));
            var expected = syms[1];
            for (2..n_terms - 1) |i| expected = try g.add(OP_ADD, 0, &.{ expected, syms[i] });
            if (!rep.saturated or g.find(root) != g.find(expected)) return error.G16AcRegression;
            ac_nodes = rep.final_nodes;
            ac_classes = rep.final_classes;
        }

        const bin_runs: usize = if (n_terms <= 6) 3 else 1;
        var bin_ns: u64 = 0;
        var bin_nodes: usize = 0;
        var bin_classes: usize = 0;
        var bin_simp = false;
        var bin_sat = false;
        for (0..bin_runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            const r = try runBinaryAcCancel(allocator, n_terms, 50_000);
            bin_ns += elapsed(t0, Io.Clock.awake.now(io));
            bin_nodes = r.nodes;
            bin_classes = r.classes;
            bin_simp = r.simplified;
            bin_sat = r.saturated;
        }
        const ac_us = average(ac_ns, ac_runs, 1e3);
        const bin_ms = average(bin_ns, bin_runs, 1e6);
        const speedup = (bin_ms * 1000.0) / @max(ac_us, 0.001);
        const ratio = @as(f64, @floatFromInt(bin_nodes)) / @as(f64, @floatFromInt(ac_nodes));
        try out.print("G16b.AC {d:2}-term cancel: {d:5.1} us ({d:2} nodes/{d:2} cls) vs Binary {d:7.3} ms ({d} nodes/{d} cls, simp={}, sat={}) -> {d:.0}x faster, {d:.0}x fewer nodes\n", .{
            n_terms,
            ac_us,
            ac_nodes,
            ac_classes,
            bin_ms,
            bin_nodes,
            bin_classes,
            bin_simp,
            bin_sat,
            speedup,
            ratio,
        });
        try out.flush();
    }

    // Pure AC finite-saturation benchmark (comm + assoc ONLY, zero cycles):
    // Exact binary ground truth is 2^N - 1 classes and N + (3^N - 2^(N+1) + 1) e-nodes!
    for ([_]usize{ 6, 8, 10 }) |n_terms| {
        const ac_runs: usize = 500;
        var ac_ns: u64 = 0;
        var ac_nodes: usize = 0;
        var ac_classes: usize = 0;
        for (0..ac_runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var g = eg.AcEGraph.init(allocator);
            defer g.deinit();
            try g.registerAc(.{ .op = OP_ADD });
            var syms: [12]Id = undefined;
            for (0..n_terms) |i| syms[i] = try g.addLeaf(OP_SYM, @intCast(i));
            var left = syms[0];
            for (1..n_terms) |i| left = try g.add(OP_ADD, 0, &.{ left, syms[i] });
            var right = syms[n_terms - 1];
            var idx = n_terms - 1;
            while (idx > 0) {
                idx -= 1;
                right = try g.add(OP_ADD, 0, &.{ right, syms[idx] });
            }
            ac_ns += elapsed(t0, Io.Clock.awake.now(io));
            if (g.find(left) != g.find(right)) return error.G16AcRegression;
            ac_nodes = g.nodeCount();
            ac_classes = g.classCount();
        }
        // Also measure Zig binary EGraph finite saturation for N=6, 8 (N=10 has 57,012 nodes).
        var bin_g = eg.EGraph(BinMath, eg.NoAnalysis).init(allocator);
        defer bin_g.deinit();
        var syms: [12]Id = undefined;
        for (0..n_terms) |i| syms[i] = try bin_g.add(.{ .sym = @intCast(i) });
        var root = syms[0];
        for (1..n_terms) |i| root = try bin_g.add(.{ .add = .{ root, syms[i] } });
        _ = try bin_g.rebuild();
        const v0: eg.Var = .fromIndex(0);
        const v1: eg.Var = .fromIndex(1);
        const v2: eg.Var = .fromIndex(2);
        const p0: Id = .fromIndex(0);
        const p1: Id = .fromIndex(1);
        const p2: Id = .fromIndex(2);
        const p3: Id = .fromIndex(3);
        const comm_l = [_]eg.PatternNode(BinMath){ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .add = .{ p0, p1 } } } };
        const comm_r = [_]eg.PatternNode(BinMath){ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .add = .{ p1, p0 } } } };
        const ar_l = [_]eg.PatternNode(BinMath){ .{ .variable = v0 }, .{ .variable = v1 }, .{ .variable = v2 }, .{ .enode = .{ .add = .{ p0, p1 } } }, .{ .enode = .{ .add = .{ p3, p2 } } } };
        const ar_r = [_]eg.PatternNode(BinMath){ .{ .variable = v0 }, .{ .variable = v1 }, .{ .variable = v2 }, .{ .enode = .{ .add = .{ p1, p2 } } }, .{ .enode = .{ .add = .{ p0, p3 } } } };
        const al_l = [_]eg.PatternNode(BinMath){ .{ .variable = v0 }, .{ .variable = v1 }, .{ .variable = v2 }, .{ .enode = .{ .add = .{ p1, p2 } } }, .{ .enode = .{ .add = .{ p0, p3 } } } };
        const al_r = [_]eg.PatternNode(BinMath){ .{ .variable = v0 }, .{ .variable = v1 }, .{ .variable = v2 }, .{ .enode = .{ .add = .{ p0, p1 } } }, .{ .enode = .{ .add = .{ p3, p2 } } } };
        const pure_rules = [_]eg.Rewrite(BinMath, eg.NoAnalysis){
            .init("comm", .fromSlice(&comm_l), .fromSlice(&comm_r)),
            .init("assoc-r", .fromSlice(&ar_l), .fromSlice(&ar_r)),
            .init("assoc-l", .fromSlice(&al_l), .fromSlice(&al_r)),
        };
        const t_bin0 = Io.Clock.awake.now(io);
        var bin_rep = try eg.Runner(BinMath, eg.NoAnalysis).init(.{ .iter_limit = 30, .node_limit = 200_000, .scheduler = .simple }).run(&bin_g, &pure_rules);
        const bin_ms = @as(f64, @floatFromInt(elapsed(t_bin0, Io.Clock.awake.now(io)))) / 1e6;
        defer bin_rep.deinit(allocator);
        const ac_us = average(ac_ns, ac_runs, 1e3);
        try out.print("G16b.Pure AC {d:2}-term (exact finite): {d:4.1} us ({d:2} nodes/{d:2} cls) vs Binary {d:7.3} ms ({d} nodes/{d} cls, sat={}) -> {d:.0}x faster, {d:.0}x fewer nodes\n", .{
            n_terms,
            ac_us,
            ac_nodes,
            ac_classes,
            bin_ms,
            bin_g.nodeCount(),
            bin_g.classCount(),
            bin_rep.stop_reason == .saturated,
            (bin_ms * 1000.0) / @max(ac_us, 0.001),
            @as(f64, @floatFromInt(bin_g.nodeCount())) / @as(f64, @floatFromInt(ac_nodes)),
        });
        try out.flush();
    }

    // 8-term AC distributive factoring benchmark: a*b + x1..x6 + a*c -> a*(b+c) + x1..x6
    const fac_lhs = [_]eg.AcPatNode{
        .{ .variable = 0 },
        .{ .variable = 1 },
        .{ .variable = 2 },
        .{ .ac = .{ .op = OP_MUL, .args = &.{ 0, 1 } } },
        .{ .ac = .{ .op = OP_MUL, .args = &.{ 0, 2 } } },
        .{ .ac = .{ .op = OP_ADD, .args = &.{ 3, 4 }, .rest_var = 3 } },
    };
    const fac_rhs = [_]eg.AcPatNode{
        .{ .variable = 0 },
        .{ .variable = 1 },
        .{ .variable = 2 },
        .{ .ac = .{ .op = OP_ADD, .args = &.{ 1, 2 } } },
        .{ .ac = .{ .op = OP_MUL, .args = &.{ 0, 3 } } },
        .{ .ac = .{ .op = OP_ADD, .args = &.{4}, .rest_var = 3 } },
    };
    const fac_rules = [_]eg.AcRewrite{.{ .name = "factor", .lhs = .fromSlice(&fac_lhs), .rhs = .fromSlice(&fac_rhs) }};
    const runs: usize = 200;
    var fac_ns: u64 = 0;
    var fac_nodes: usize = 0;
    for (0..runs) |_| {
        const t0 = Io.Clock.awake.now(io);
        var g = eg.AcEGraph.init(allocator);
        defer g.deinit();
        const zero = try g.addLeaf(OP_NUM, 0);
        const one = try g.addLeaf(OP_NUM, 1);
        try g.registerAc(.{ .op = OP_ADD, .identity = zero });
        try g.registerAc(.{ .op = OP_MUL, .identity = one, .absorber = zero });
        const sa = try g.addLeaf(OP_SYM, 100);
        const sb = try g.addLeaf(OP_SYM, 101);
        const sc = try g.addLeaf(OP_SYM, 102);
        var terms: [8]Id = undefined;
        terms[0] = try g.addAc(OP_MUL, &.{ sa, sb });
        for (1..7) |i| terms[i] = try g.addLeaf(OP_SYM, @intCast(i));
        terms[7] = try g.addAc(OP_MUL, &.{ sa, sc });
        const root = try g.addAc(OP_ADD, &terms);
        const rep = try eg.AcRunner.init(.{ .iter_limit = 4 }).run(&g, &fac_rules);
        fac_ns += elapsed(t0, Io.Clock.awake.now(io));
        const factored = try g.addAc(OP_ADD, &.{
            try g.addAc(OP_MUL, &.{ sa, try g.addAc(OP_ADD, &.{ sb, sc }) }),
            terms[1],
            terms[2],
            terms[3],
            terms[4],
            terms[5],
            terms[6],
        });
        if (!rep.saturated or g.find(root) != g.find(factored)) return error.G16AcRegression;
        fac_nodes = rep.final_nodes;
    }
    try out.print("G16b.AC 8-term distributive factoring: {d:5.1} us  ({d} total e-nodes, exact saturated)\n", .{ average(fac_ns, runs, 1e3), fac_nodes });
    try out.flush();
}

fn cliShowcaseBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    const script = @embedFile("dsl/g16_v1_showcase.eg");
    const runs: usize = 30;
    var ns: u64 = 0;
    for (0..runs) |_| {
        const t0 = Io.Clock.awake.now(io);
        var sess = eg.dsl.DslSession.init(allocator);
        defer sess.deinit();
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(allocator);
        try sess.evalSource(script, &buf);
        ns += elapsed(t0, Io.Clock.awake.now(io));
        if (sess.telemetry.dred_checks != 1 or sess.telemetry.peak_extractions != 1 or sess.telemetry.stream_extractions != 1) return error.G16CliRegression;
    }
    try out.print("G16c.CLI v1.0.0 showcase (DRed+Peak+Stream): {d:6.1} us  (in-process)\n", .{average(ns, runs, 1e3)});
    try out.flush();
}

pub fn run(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    try out.print("\n--- G16 Low-RSS Compact DRed, Canonical AC Flattening & v1.0.0 CLI ---\n", .{});
    try dredCompactBench(allocator, io, out);
    try acBench(allocator, io, out);
    try cliShowcaseBench(allocator, io, out);
}

pub fn main(init: std.process.Init) !void {
    var buffer: [8192]u8 = undefined;
    var stdout_writer: Io.File.Writer = .init(.stdout(), init.io, &buffer);
    var args = try init.minimal.args.iterateAllocator(init.gpa);
    defer args.deinit();
    _ = args.next();
    if (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--dred-only")) {
            try dredCompactBench(init.gpa, init.io, &stdout_writer.interface);
        } else if (std.mem.eql(u8, arg, "--ac-only")) {
            try acBench(init.gpa, init.io, &stdout_writer.interface);
        } else if (std.mem.eql(u8, arg, "--cli-only")) {
            try cliShowcaseBench(init.gpa, init.io, &stdout_writer.interface);
        } else return error.InvalidArgument;
    } else try run(init.gpa, init.io, &stdout_writer.interface);
    try stdout_writer.interface.flush();
}
