//! G32 paired benchmark driver for current G32 native extraction + bounded asynchronous refinement.
const std = @import("std");
const eg = @import("egraph");
const Allocator = std.mem.Allocator;
const Id = eg.Id;
const DynNode = eg.dsl.DynNode;

fn nowNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn mkDyn(op: u16, payload: i64, ch: []const Id) DynNode {
    var nd = DynNode{ .op = op, .payload = payload, .arity = @intCast(ch.len) };
    for (ch, 0..) |c, i| nd.children_buf[i] = c;
    return nd;
}

const DynHwCost = struct {
    pub const Cost = f64;
    costs: []const f64,
    out_b: []const u64,
    scr_b: []const u64,
    smask: []const u8,
    pub fn nodeCost(self: *const @This(), node: *const DynNode) f64 {
        return if (node.op < self.costs.len) self.costs[node.op] else 1.0;
    }
    pub fn outputBytes(self: *const @This(), node: *const DynNode) u64 {
        return if (node.op < self.out_b.len) self.out_b[node.op] else 1024;
    }
    pub fn scratchBytes(self: *const @This(), node: *const DynNode) u64 {
        return if (node.op < self.scr_b.len) self.scr_b[node.op] else 0;
    }
    pub fn streamMask(self: *const @This(), node: *const DynNode) u8 {
        return if (node.op < self.smask.len) self.smask[node.op] else 0b11;
    }
};

fn build3HighwayHwGraph(allocator: Allocator, total_layers: usize, num_pockets: usize) !struct { eg: eg.EGraph(DynNode, eg.NoAnalysis), roots: [3]Id } {
    var g = eg.EGraph(DynNode, eg.NoAnalysis).init(allocator);
    errdefer g.deinit();

    const in0 = try g.add(mkDyn(0, 1, &.{}));
    const in1 = try g.add(mkDyn(0, 2, &.{}));
    const in2 = try g.add(mkDyn(0, 3, &.{}));
    var a = try g.add(mkDyn(2, 10, &.{ in0, in1 }));
    var b = try g.add(mkDyn(2, 11, &.{ in1, in2 }));
    var c = try g.add(mkDyn(2, 12, &.{ in2, in0 }));

    const seg_layers = @max(@as(usize, 2), total_layers / (num_pockets + 1));
    var salt: i64 = 100;
    var grad_w1: Id = a;

    for (0..num_pockets) |pk| {
        for (0..seg_layers) |li| {
            salt += 1;
            const na = try g.add(mkDyn(1, salt, &.{a}));
            if ((li % 12) == 0) {
                salt += 1;
                const na_fast = try g.add(mkDyn(4, salt, &.{a}));
                _ = try g.union_(na, na_fast);
            }
            salt += 1;
            const nb = try g.add(mkDyn(5, salt, &.{b}));
            salt += 1;
            const nc = try g.add(mkDyn(1, salt, &.{c}));
            a = na;
            b = nb;
            c = nc;
        }
        if (pk == 0) {
            salt += 1;
            grad_w1 = try g.add(mkDyn(6, salt, &.{a}));
        }

        var mesh: [24]Id = undefined;
        for (0..4) |col| {
            salt += 1;
            const ch: [2]Id = switch (col) {
                0 => .{ a, b },
                1 => .{ b, c },
                2 => .{ c, a },
                else => .{ a, c },
            };
            mesh[col] = try g.add(mkDyn(2, salt, &ch));
        }
        for (1..6) |row| {
            for (0..4) |col| {
                salt += 1;
                const p0 = mesh[(row - 1) * 4 + col];
                const p1 = mesh[(row - 1) * 4 + ((col + 1) % 4)];
                const base = try g.add(mkDyn(if ((col & 1) == 0) 2 else 5, salt, &.{ p0, p1 }));
                if (col == 0 and (row == 2 or row == 4)) {
                    salt += 1;
                    const alt = try g.add(mkDyn(4, salt, &.{ p0, p1 }));
                    _ = try g.union_(base, alt);
                }
                mesh[row * 4 + col] = base;
            }
        }
        for (0..3) |col| {
            salt += 1;
            const cyc = try g.add(mkDyn(3, salt, &.{ mesh[4 * 4 + col], mesh[5 * 4 + ((col + 1) % 4)] }));
            _ = try g.union_(mesh[col], cyc);
        }
        a = mesh[5 * 4 + 0];
        b = mesh[5 * 4 + 1];
        c = mesh[5 * 4 + 2];
    }

    for (0..seg_layers) |li| {
        salt += 1;
        const na = try g.add(mkDyn(1, salt, &.{a}));
        if ((li % 12) == 0) {
            salt += 1;
            const na_fast = try g.add(mkDyn(4, salt, &.{a}));
            _ = try g.union_(na, na_fast);
        }
        salt += 1;
        const nb = try g.add(mkDyn(5, salt, &.{b}));
        salt += 1;
        const nc = try g.add(mkDyn(1, salt, &.{c}));
        a = na;
        b = nb;
        c = nc;
    }

    salt += 1;
    const logits = try g.add(mkDyn(6, salt, &.{ a, b }));
    salt += 1;
    const kv_out = try g.add(mkDyn(6, salt, &.{ b, c }));
    _ = try g.rebuild();
    return .{ .eg = g, .roots = .{ logits, kv_out, grad_w1 } };
}

fn buildSmallCrossCut4(allocator: Allocator) !struct { eg: eg.EGraph(DynNode, eg.NoAnalysis), roots: [1]Id } {
    var g = eg.EGraph(DynNode, eg.NoAnalysis).init(allocator);
    errdefer g.deinit();
    const a = try g.add(mkDyn(0, 1, &.{}));
    const b = try g.add(mkDyn(1, 2, &.{a}));
    const c = try g.add(mkDyn(0, 3, &.{a}));
    const d = try g.add(mkDyn(1, 4, &.{ b, c }));
    _ = try g.rebuild();
    return .{ .eg = g, .roots = .{d} };
}

fn buildMed3HighwayBarrier(allocator: Allocator) !struct { eg: eg.EGraph(DynNode, eg.NoAnalysis), roots: [3]Id } {
    var g = eg.EGraph(DynNode, eg.NoAnalysis).init(allocator);
    errdefer g.deinit();
    const in0 = try g.add(mkDyn(0, 1, &.{}));
    const in1 = try g.add(mkDyn(0, 2, &.{}));
    const in2 = try g.add(mkDyn(0, 3, &.{}));
    var a = try g.add(mkDyn(2, 10, &.{ in0, in1 }));
    var b = try g.add(mkDyn(2, 11, &.{ in1, in2 }));
    var c = try g.add(mkDyn(2, 12, &.{ in2, in0 }));
    var salt: i64 = 100;
    for (0..3) |_| {
        salt += 1;
        const fa = try g.add(mkDyn(4, salt, &.{a}));
        salt += 1;
        const sa = try g.add(mkDyn(1, salt, &.{a}));
        _ = try g.union_(fa, sa);
        a = fa;
        salt += 1;
        b = try g.add(mkDyn(5, salt, &.{b}));
        salt += 1;
        c = try g.add(mkDyn(1, salt, &.{c}));
    }
    salt += 1;
    const aux = try g.add(mkDyn(6, salt, &.{a}));
    salt += 1;
    const p0 = try g.add(mkDyn(2, salt, &.{ a, b }));
    salt += 1;
    const p1 = try g.add(mkDyn(5, salt, &.{ b, c }));
    salt += 1;
    const p2 = try g.add(mkDyn(2, salt, &.{ c, a }));
    salt += 1;
    const p0_cyc = try g.add(mkDyn(3, salt, &.{ p1, p2 }));
    _ = try g.union_(p0, p0_cyc);
    a = p0;
    b = p1;
    c = p2;
    for (0..3) |_| {
        salt += 1;
        a = try g.add(mkDyn(1, salt, &.{a}));
        salt += 1;
        b = try g.add(mkDyn(5, salt, &.{b}));
        salt += 1;
        c = try g.add(mkDyn(1, salt, &.{c}));
    }
    salt += 1;
    const out0 = try g.add(mkDyn(5, salt, &.{ a, b }));
    salt += 1;
    const out1 = try g.add(mkDyn(2, salt, &.{ b, c }));
    _ = try g.rebuild();
    return .{ .eg = g, .roots = .{ out0, out1, aux } };
}

fn buildSerialChain(allocator: Allocator, depth: usize) !struct { eg: eg.EGraph(DynNode, eg.NoAnalysis), roots: [1]Id } {
    var g = eg.EGraph(DynNode, eg.NoAnalysis).init(allocator);
    errdefer g.deinit();
    var cur = try g.add(mkDyn(0, 1, &.{}));
    for (0..depth) |i| {
        cur = try g.add(mkDyn(1, @intCast(i + 2), &.{cur}));
    }
    _ = try g.rebuild();
    return .{ .eg = g, .roots = .{cur} };
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, gpa);
    defer it.deinit();
    _ = it.next();
    const case_name = it.next() orelse return error.MissingCase;
    const budget_str = it.next() orelse "512";
    const max_states = try std.fmt.parseInt(usize, budget_str, 10);

    var buf: [2048]u8 = undefined;
    var out = std.Io.File.stdout().writer(init.io, &buf);

    if (std.mem.eql(u8, case_name, "small-4")) {
        const costs = [_]f64{ 2.0, 4.0 };
        const out_b = [_]u64{ 0, 0 };
        const scr_b = [_]u64{ 0, 0 };
        const smask = [_]u8{ 0b01, 0b10 };
        const cf = DynHwCost{ .costs = &costs, .out_b = &out_b, .scr_b = &scr_b, .smask = &smask };
        var built = try buildSmallCrossCut4(gpa);
        defer built.eg.deinit();
        const t0 = nowNs();
        var res = try eg.extractHybridHwPareto(DynNode, eg.NoAnalysis, DynHwCost, gpa, &built.eg, &cf, &built.roots, .{ .num_streams = 2 });
        const t1 = nowNs();
        defer res.deinit(gpa);
        const pt = &res.points[res.points.len - 1];
        var ref = try eg.refineHybridHwSchedule(DynNode, DynHwCost, gpa, pt, &cf, .{
            .num_streams = 2,
            .max_states = max_states,
        });
        const t2 = nowNs();
        defer ref.deinit(gpa);
        try out.interface.print(
            "mode=g32_refine case={s} nodes={d} extract_us={d:.1} refine_us={d:.1} total_us={d:.1} base_mk={d:.1} mk={d:.1} base_peak={d} peak_bytes={d} states={d} improved={} kept={} hit_limit={} exact={} complete={}\n",
            .{ case_name, pt.dag.nodes.items.len, @as(f64, @floatFromInt(t1 - t0)) / 1e3, @as(f64, @floatFromInt(t2 - t1)) / 1e3, @as(f64, @floatFromInt(t2 - t0)) / 1e3, ref.baseline_metrics.makespan, ref.refined_metrics.makespan, ref.baseline_metrics.peak_bytes, ref.refined_metrics.peak_bytes, ref.search_states, ref.improved, ref.kept_incumbent, ref.hit_limit, ref.is_exact, ref.search_complete },
        );
    } else if (std.mem.eql(u8, case_name, "small-crosscut-4")) {
        // Explicit barrier-segmented 4-task input ([A,B] | [C,D], mk=12 -> 10) refined via `refineDagHardwareSchedule`.
        const costs = [_]f64{ 2.0, 4.0 };
        const out_b = [_]u64{ 0, 0 };
        const scr_b = [_]u64{ 0, 0 };
        const smask = [_]u8{ 0b01, 0b10 };
        const cf = DynHwCost{ .costs = &costs, .out_b = &out_b, .scr_b = &scr_b, .smask = &smask };
        var dag = eg.DagExpr(DynNode){};
        defer dag.deinit(gpa);
        try dag.nodes.append(gpa, mkDyn(0, 1, &.{}));
        try dag.nodes.append(gpa, mkDyn(1, 2, &.{Id.fromIndex(0)}));
        try dag.nodes.append(gpa, mkDyn(0, 3, &.{Id.fromIndex(0)}));
        try dag.nodes.append(gpa, mkDyn(1, 4, &.{ Id.fromIndex(1), Id.fromIndex(2) }));
        try dag.roots.append(gpa, Id.fromIndex(3));
        const b_starts = [_]f64{ 0.0, 2.0, 6.0, 8.0 };
        const b_finishes = [_]f64{ 2.0, 6.0, 8.0, 12.0 };
        const b_streams = [_]u8{ 0, 1, 0, 1 };
        const t0 = nowNs();
        var ref = try eg.refineDagHardwareSchedule(DynNode, DynHwCost, gpa, &dag, &cf, &b_starts, &b_finishes, &b_streams, .{
            .num_streams = 2,
            .max_states = max_states,
        });
        const t1 = nowNs();
        defer ref.deinit(gpa);
        try out.interface.print(
            "mode=g32_refine case={s} nodes={d} extract_us=0.0 refine_us={d:.1} total_us={d:.1} base_mk={d:.1} mk={d:.1} base_peak={d} peak_bytes={d} states={d} improved={} kept={} hit_limit={} exact={} complete={}\n",
            .{ case_name, dag.nodes.items.len, @as(f64, @floatFromInt(t1 - t0)) / 1e3, @as(f64, @floatFromInt(t1 - t0)) / 1e3, ref.baseline_metrics.makespan, ref.refined_metrics.makespan, ref.baseline_metrics.peak_bytes, ref.refined_metrics.peak_bytes, ref.search_states, ref.improved, ref.kept_incumbent, ref.hit_limit, ref.is_exact, ref.search_complete },
        );
    } else if (std.mem.eql(u8, case_name, "serial-64")) {
        const costs = [_]f64{ 2.0, 3.0 };
        const out_b = [_]u64{ 2048, 2048 };
        const scr_b = [_]u64{ 0, 1024 };
        const smask = [_]u8{ 0b01, 0b10 };
        const cf = DynHwCost{ .costs = &costs, .out_b = &out_b, .scr_b = &scr_b, .smask = &smask };
        var built = try buildSerialChain(gpa, 64);
        defer built.eg.deinit();
        const t0 = nowNs();
        var res = try eg.extractHybridHwPareto(DynNode, eg.NoAnalysis, DynHwCost, gpa, &built.eg, &cf, &built.roots, .{ .num_streams = 2 });
        const t1 = nowNs();
        defer res.deinit(gpa);
        const pt = &res.points[res.points.len - 1];
        var ref = try eg.refineHybridHwSchedule(DynNode, DynHwCost, gpa, pt, &cf, .{
            .num_streams = 2,
            .max_states = max_states,
        });
        const t2 = nowNs();
        defer ref.deinit(gpa);
        try out.interface.print(
            "mode=g32_refine case={s} nodes={d} extract_us={d:.1} refine_us={d:.1} total_us={d:.1} base_mk={d:.1} mk={d:.1} base_peak={d} peak_bytes={d} states={d} improved={} kept={} hit_limit={} exact={} complete={}\n",
            .{ case_name, pt.dag.nodes.items.len, @as(f64, @floatFromInt(t1 - t0)) / 1e3, @as(f64, @floatFromInt(t2 - t1)) / 1e3, @as(f64, @floatFromInt(t2 - t0)) / 1e3, ref.baseline_metrics.makespan, ref.refined_metrics.makespan, ref.baseline_metrics.peak_bytes, ref.refined_metrics.peak_bytes, ref.search_states, ref.improved, ref.kept_incumbent, ref.hit_limit, ref.is_exact, ref.search_complete },
        );
    } else if (std.mem.eql(u8, case_name, "med-k3")) {
        const costs = [_]f64{ 1.0, 6.0, 3.0, 14.0, 2.0, 5.0, 1.0 };
        const out_b = [_]u64{ 1024, 2048, 4096, 16384, 8192, 4096, 2048 };
        const scr_b = [_]u64{ 0, 0, 2048, 8192, 4096, 2048, 0 };
        const smask = [_]u8{ 0b11, 0b01, 0b11, 0b11, 0b01, 0b10, 0b11 };
        const cf = DynHwCost{ .costs = &costs, .out_b = &out_b, .scr_b = &scr_b, .smask = &smask };
        var built = try buildMed3HighwayBarrier(gpa);
        defer built.eg.deinit();
        const t0 = nowNs();
        var res = try eg.extractHybridHwPareto(DynNode, eg.NoAnalysis, DynHwCost, gpa, &built.eg, &cf, &built.roots, .{ .num_streams = 2 });
        const t1 = nowNs();
        defer res.deinit(gpa);
        const pt = &res.points[res.points.len - 1];
        var ref = try eg.refineHybridHwSchedule(DynNode, DynHwCost, gpa, pt, &cf, .{
            .num_streams = 2,
            .max_states = max_states,
        });
        const t2 = nowNs();
        defer ref.deinit(gpa);
        try out.interface.print(
            "mode=g32_refine case={s} nodes={d} extract_us={d:.1} refine_us={d:.1} total_us={d:.1} base_mk={d:.1} mk={d:.1} base_peak={d} peak_bytes={d} states={d} improved={} kept={} hit_limit={} exact={} complete={}\n",
            .{ case_name, pt.dag.nodes.items.len, @as(f64, @floatFromInt(t1 - t0)) / 1e3, @as(f64, @floatFromInt(t2 - t1)) / 1e3, @as(f64, @floatFromInt(t2 - t0)) / 1e3, ref.baseline_metrics.makespan, ref.refined_metrics.makespan, ref.baseline_metrics.peak_bytes, ref.refined_metrics.peak_bytes, ref.search_states, ref.improved, ref.kept_incumbent, ref.hit_limit, ref.is_exact, ref.search_complete },
        );
    } else if (std.mem.eql(u8, case_name, "med-64L") or std.mem.eql(u8, case_name, "large-256L")) {
        const layers: usize = if (std.mem.eql(u8, case_name, "med-64L")) 64 else 256;
        const pockets: usize = if (std.mem.eql(u8, case_name, "med-64L")) 1 else 4;
        const costs = [_]f64{ 1.0, 5.0, 3.0, 15.0, 1.5, 4.0, 1.0 };
        const out_b = [_]u64{ 1024, 2048, 4096, 16384, 8192, 4096, 2048 };
        const scr_b = [_]u64{ 0, 0, 2048, 8192, 8192, 4096, 0 };
        const smask = [_]u8{ 0b11, 0b01, 0b11, 0b11, 0b01, 0b10, 0b11 };
        const cf = DynHwCost{ .costs = &costs, .out_b = &out_b, .scr_b = &scr_b, .smask = &smask };
        var built = try build3HighwayHwGraph(gpa, layers, pockets);
        defer built.eg.deinit();
        const t0 = nowNs();
        var res = try eg.extractHybridHwPareto(DynNode, eg.NoAnalysis, DynHwCost, gpa, &built.eg, &cf, &built.roots, .{ .num_streams = 2 });
        const t1 = nowNs();
        defer res.deinit(gpa);
        const pt = &res.points[res.points.len - 1];
        var ref = try eg.refineHybridHwSchedule(DynNode, DynHwCost, gpa, pt, &cf, .{
            .num_streams = 2,
            .max_states = max_states,
        });
        const t2 = nowNs();
        defer ref.deinit(gpa);
        try out.interface.print(
            "mode=g32_refine case={s} nodes={d} extract_us={d:.1} refine_us={d:.1} total_us={d:.1} base_mk={d:.1} mk={d:.1} base_peak={d} peak_bytes={d} states={d} improved={} kept={} hit_limit={} exact={} complete={}\n",
            .{ case_name, pt.dag.nodes.items.len, @as(f64, @floatFromInt(t1 - t0)) / 1e3, @as(f64, @floatFromInt(t2 - t1)) / 1e3, @as(f64, @floatFromInt(t2 - t0)) / 1e3, ref.baseline_metrics.makespan, ref.refined_metrics.makespan, ref.baseline_metrics.peak_bytes, ref.refined_metrics.peak_bytes, ref.search_states, ref.improved, ref.kept_incumbent, ref.hit_limit, ref.is_exact, ref.search_complete },
        );
    } else {
        return error.UnknownCase;
    }
    try out.interface.flush();
}
