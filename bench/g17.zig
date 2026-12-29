//! G17 (v1.1.0) Benchmarks:
//! - G17a: Guarded AC saturation + exact extractAcOptimal (binary vs fused k-ary)
//! - G17b: Congruence-compressed EGPRF01 DAG proof certificates + zero-trust ProofVerifier
//! - G17c: ARM64 NEON @Vector(4, u32) SIMD sorted intersections + 3/4/5-way & batch multi-query FreeJoin
const std = @import("std");
const eg = @import("egraph");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Id = eg.Id;
const ac = eg.ac;
const pc = eg.proof_cert;
const pv = eg.proof_verifier;
const fj = eg.free_join;
const rel = eg.relational;

fn elapsedNs(start: Io.Timestamp, end: Io.Timestamp) u64 {
    return @intCast(start.durationTo(end).nanoseconds);
}

fn avgDiv(ns: u64, runs: usize, div: f64) f64 {
    return @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(runs)) / div;
}

const OpConst: u16 = 0;
const OpSym: u16 = 1;
const OpAdd: u16 = 2;
const OpDiv: u16 = 3;

fn acBenchDomainMake(_: ?*const anyopaque, g: *const ac.AcEGraph, op: u16, _: bool, payload: i64, children: []const Id) ac.AcDomainData {
    return switch (op) {
        OpConst => .{
            .sign = eg.KnownSign.fromI64(payload),
            .interval = eg.I64Interval.exact(payload),
            .constant = payload,
        },
        OpAdd => blk: {
            var iv = eg.I64Interval.exact(0);
            for (children) |ch| iv = iv.add(g.classDomain(ch).interval);
            break :blk .{
                .sign = if (iv.isPositive()) .positive else if (iv.isNonNegative()) .non_negative else .unknown,
                .interval = iv,
            };
        },
        else => .{},
    };
}

fn guardNonZero(_: ?*const anyopaque, g: *const ac.AcEGraph, m: *const ac.AcMatch) bool {
    const id = m.vars[0];
    return id.isValid() and g.classDomain(id).isNonZero();
}

fn acBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    const runs: usize = 50;
    var guard_ns: u64 = 0;
    var bin_ns: u64 = 0;
    var fused_ns: u64 = 0;
    var pruned: usize = 0;
    const op_costs = [_]f64{ 0.0, 0.0, 10.0, 25.0 };
    const fused_costs = [_]f64{ std.math.inf(f64), std.math.inf(f64), 16.0, std.math.inf(f64) };

    const lhs_nodes = [_]ac.AcPatNode{
        .{ .variable = 0 },
        .{ .regular = .{ .op = OpDiv, .children = &.{ 0, 0 } } },
    };
    const rhs_nodes = [_]ac.AcPatNode{
        .{ .regular = .{ .op = OpConst, .payload = 1 } },
    };
    const rules = [_]ac.AcRewrite{.{
        .name = "div-self",
        .lhs = .{ .nodes = &lhs_nodes },
        .rhs = .{ .nodes = &rhs_nodes },
        .condition = guardNonZero,
    }};

    for (0..runs) |_| {
        const t0 = Io.Clock.awake.now(io);
        var g = ac.AcEGraph.initWithDomain(allocator, .{ .make = acBenchDomainMake });
        defer g.deinit();
        const zero = try g.add(OpConst, 0, &.{});
        try g.registerAc(.{ .op = OpAdd, .identity = zero });
        var terms: [16]Id = undefined;
        for (0..16) |i| terms[i] = try g.add(OpConst, @intCast(i + 1), &.{});
        const sum16 = try g.addAc(OpAdd, &terms);
        _ = try g.add(OpDiv, 0, &.{ sum16, sum16 });
        _ = try g.add(OpDiv, 0, &.{ zero, zero });
        _ = try g.rebuild();
        const runner = ac.AcRunner{ .config = .{ .iter_limit = 4 } };
        const rep = try runner.run(&g, &rules);
        const t1 = Io.Clock.awake.now(io);
        pruned = rep.domain_pruned_matches;
        guard_ns += elapsedNs(t0, t1);

        var bres = try ac.extractAcOptimal(allocator, &g, &.{ .op_costs = &op_costs, .max_fused_arity = 1 }, &.{sum16}, .{});
        const t2 = Io.Clock.awake.now(io);
        defer bres.deinit(allocator);
        if (!bres.is_exact or bres.total_cost != 150.0 or bres.max_depth != 5) return error.G17AcRegression;
        bin_ns += elapsedNs(t1, t2);

        var fres = try ac.extractAcOptimal(allocator, &g, &.{
            .op_costs = &op_costs,
            .fused_op_costs = &fused_costs,
            .max_fused_arity = 8,
        }, &.{sum16}, .{});
        const t3 = Io.Clock.awake.now(io);
        defer fres.deinit(allocator);
        if (!fres.is_exact or fres.total_cost != 48.0 or fres.fused_ac_nodes != 3 or fres.max_depth != 3) return error.G17AcRegression;
        fused_ns += elapsedNs(t2, t3);
    }

    try out.print("G17a.Guarded AC 16-term sat (domain-pruned={d}):   {d:6.2} us\n", .{ pruned, avgDiv(guard_ns, runs, 1e3) });
    try out.print("G17a.extractAcOptimal 16-term Binary vs Fused-8:  {d:6.2} / {d:6.2} us  (cost 150/d5 -> 48/d3, exact=true)\n", .{
        avgDiv(bin_ns, runs, 1e3),
        avgDiv(fused_ns, runs, 1e3),
    });
}

const ProofLang = union(enum) {
    sym: u8,
    f: [1]Id,
    add: [2]Id,

    pub fn children(self: *const @This()) []const Id {
        return switch (self.*) {
            .sym => &.{},
            .f => |*ch| ch,
            .add => |*ch| ch,
        };
    }
    pub fn childrenMut(self: *@This()) []Id {
        return switch (self.*) {
            .sym => &.{},
            .f => |*ch| ch,
            .add => |*ch| ch,
        };
    }
};

fn proofBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    const runs: usize = 30;
    {
        var g = eg.EGraph(ProofLang, eg.NoAnalysis).init(allocator);
        defer g.deinit();
        try g.enableExplanations();
        var cur_a = try g.add(.{ .sym = 'a' });
        var cur_b = try g.add(.{ .sym = 'b' });
        const a0 = cur_a;
        const b0 = cur_b;
        for (0..32) |_| {
            cur_a = try g.add(.{ .f = .{cur_a} });
            cur_b = try g.add(.{ .f = .{cur_b} });
        }
        _ = try g.unionWithReason(a0, b0, "base-eq");
        _ = try g.rebuild();

        var gen_ns: u64 = 0;
        var ser_ns: u64 = 0;
        var ver_ns: u64 = 0;
        var n_steps: usize = 0;
        var n_bytes: usize = 0;
        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var cert = try g.buildDagProofCert(allocator, cur_a, cur_b);
            const t1 = Io.Clock.awake.now(io);
            defer cert.deinit(allocator);
            const bytes = try pc.saveProofCert(allocator, &cert);
            const t2 = Io.Clock.awake.now(io);
            defer allocator.free(bytes);
            const vr = try pv.verifyProofBytes(allocator, bytes, &.{});
            const t3 = Io.Clock.awake.now(io);
            if (vr.cong_steps_checked != 32) return error.G17ProofRegression;
            gen_ns += elapsedNs(t0, t1);
            ser_ns += elapsedNs(t1, t2);
            ver_ns += elapsedNs(t2, t3);
            n_steps = cert.steps.len;
            n_bytes = bytes.len;
        }
        try out.print("G17b.EGPRF01 Chain-32 gen/save/verify:            {d:6.2} / {d:5.2} / {d:5.2} us  (steps={}, bytes={}, cong=32)\n", .{
            avgDiv(gen_ns, runs, 1e3),
            avgDiv(ser_ns, runs, 1e3),
            avgDiv(ver_ns, runs, 1e3),
            n_steps,
            n_bytes,
        });
    }

    for ([_]usize{ 8, 12, 16 }) |depth| {
        var g = eg.EGraph(ProofLang, eg.NoAnalysis).init(allocator);
        defer g.deinit();
        try g.enableExplanations();
        var cur_a = try g.add(.{ .sym = 'a' });
        var cur_b = try g.add(.{ .sym = 'b' });
        const a0 = cur_a;
        const b0 = cur_b;
        for (0..depth) |_| {
            cur_a = try g.add(.{ .add = .{ cur_a, cur_a } });
            cur_b = try g.add(.{ .add = .{ cur_b, cur_b } });
        }
        _ = try g.unionWithReason(a0, b0, "base-eq");
        _ = try g.rebuild();

        var gen_ns: u64 = 0;
        var ver_ns: u64 = 0;
        var n_steps: usize = 0;
        var n_reused: usize = 0;
        var n_bytes: usize = 0;
        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var cert = try g.buildDagProofCert(allocator, cur_a, cur_b);
            const t1 = Io.Clock.awake.now(io);
            defer cert.deinit(allocator);
            const bytes = try pc.saveProofCert(allocator, &cert);
            defer allocator.free(bytes);
            const t2 = Io.Clock.awake.now(io);
            const vr = try pv.verifyProofBytes(allocator, bytes, &.{});
            const t3 = Io.Clock.awake.now(io);
            if (vr.cong_steps_checked != depth) return error.G17ProofRegression;
            gen_ns += elapsedNs(t0, t1);
            ver_ns += elapsedNs(t2, t3);
            n_steps = cert.steps.len;
            n_reused = cert.reused_subproofs;
            n_bytes = bytes.len;
        }
        try out.print("G17b.EGPRF01 Diamond-{d:2} (2^{d:2} leaves) gen/verify: {d:6.2} / {d:5.2} us  (DAG steps={}, reused={}, {} B)\n", .{
            depth,
            depth,
            avgDiv(gen_ns, runs, 1e3),
            avgDiv(ver_ns, runs, 1e3),
            n_steps,
            n_reused,
            n_bytes,
        });
    }
}

fn buildGraphDb(allocator: Allocator, n_v: u32, strides: []const u32) !rel.Database {
    var db = rel.Database.init(allocator);
    errdefer db.deinit();
    const edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
    for (0..n_v) |u| {
        for (strides) |d| {
            const v: u32 = @intCast((u + d) % n_v);
            _ = try db.insert(edge, &.{ @intCast(u), v });
        }
    }
    return db;
}

fn freeJoinBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    {
        const n_large: usize = 16_384;
        const n_small: usize = 128;
        const a = try allocator.alloc(u32, n_large);
        defer allocator.free(a);
        const b = try allocator.alloc(u32, n_large);
        defer allocator.free(b);
        const s = try allocator.alloc(u32, n_small);
        defer allocator.free(s);
        const out_buf = try allocator.alloc(u32, n_large);
        defer allocator.free(out_buf);
        for (0..n_large) |i| {
            a[i] = @intCast(i * 3);
            b[i] = @intCast(i * 5);
        }
        for (0..n_small) |i| s[i] = @intCast(i * 380);

        const iters: usize = 200;
        var simd_bal_ns: u64 = 0;
        var scal_bal_ns: u64 = 0;
        var simd_skew_ns: u64 = 0;
        var scal_skew_ns: u64 = 0;
        var c_bal: usize = 0;
        var c_skew: usize = 0;
        for (0..iters) |_| {
            const t0 = Io.Clock.awake.now(io);
            c_bal = fj.intersectSortedSimd(a, b, out_buf);
            const t1 = Io.Clock.awake.now(io);
            const c_ref = fj.intersectSortedScalar(a, b, out_buf);
            const t2 = Io.Clock.awake.now(io);
            if (c_bal != c_ref) return error.G17SimdRegression;
            simd_bal_ns += elapsedNs(t0, t1);
            scal_bal_ns += elapsedNs(t1, t2);

            const t3 = Io.Clock.awake.now(io);
            c_skew = fj.intersectSortedSimd(s, b, out_buf);
            const t4 = Io.Clock.awake.now(io);
            const c_sref = fj.intersectSortedScalar(s, b, out_buf);
            const t5 = Io.Clock.awake.now(io);
            if (c_skew != c_sref) return error.G17SimdRegression;
            simd_skew_ns += elapsedNs(t3, t4);
            scal_skew_ns += elapsedNs(t4, t5);
        }
        try out.print("G17c.NEON @Vector(4,u32) 16k x 16k balanced:      {d:6.2} us vs scalar {d:6.2} us ({d:.2}x, hits={})\n", .{
            avgDiv(simd_bal_ns, iters, 1e3),
            avgDiv(scal_bal_ns, iters, 1e3),
            @as(f64, @floatFromInt(scal_bal_ns)) / @as(f64, @floatFromInt(@max(simd_bal_ns, 1))),
            c_bal,
        });
        try out.print("G17c.NEON gallop 128 x 16k skewed:                {d:6.2} us vs scalar {d:6.2} us ({d:.2}x, hits={})\n", .{
            avgDiv(simd_skew_ns, iters, 1e3),
            avgDiv(scal_skew_ns, iters, 1e3),
            @as(f64, @floatFromInt(scal_skew_ns)) / @as(f64, @floatFromInt(@max(simd_skew_ns, 1))),
            c_skew,
        });
    }

    const strides = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 9, 11, 13 };
    const n_v: u32 = 400;
    const runs: usize = 5;

    // 2a. 3-Way Triangle Join (query-only + full materialized run(1))
    {
        var q_ns: u64 = 0;
        var mat_ns: u64 = 0;
        var rows: usize = 0;
        const edge: rel.TableId = @enumFromInt(0);
        const tri: rel.TableId = @enumFromInt(1);
        const rule = [_]rel.RelationalRule{.{
            .name = "tri",
            .query = .{ .atoms = &.{
                .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = edge, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 } } },
            } },
            .actions = &.{.{ .insert = .{ .table = tri, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 } } } }},
        }};
        const Ctx = struct {
            c: *usize,
            fn on(self: *@This(), _: []const rel.Value) Allocator.Error!void {
                self.c.* += 1;
            }
        };
        for (0..runs) |_| {
            var db = try buildGraphDb(allocator, n_v, &strides);
            defer db.deinit();
            _ = try db.addTable(.{ .name = "Tri", .arity = 3, .n_keys = 3 });
            var cnt: usize = 0;
            var ctx = Ctx{ .c = &cnt };
            const t0 = Io.Clock.awake.now(io);
            try db.queryFreeJoin(rule[0].query, &ctx, Ctx.on);
            q_ns += elapsedNs(t0, Io.Clock.awake.now(io));

            var db2 = try buildGraphDb(allocator, n_v, &strides);
            defer db2.deinit();
            _ = try db2.addTable(.{ .name = "Tri", .arity = 3, .n_keys = 3 });
            const t1 = Io.Clock.awake.now(io);
            _ = try db2.runRules(&rule, 1);
            mat_ns += elapsedNs(t1, Io.Clock.awake.now(io));
            rows = db2.getTable(tri).activeRowCount();
            if (rows != cnt) return error.G17JoinParityRegression;
        }
        try out.print("G17c.3-Way Triangle (400v/4k, query / mat run1):  {d:6.3} / {d:6.3} ms  (matches={})\n", .{
            avgDiv(q_ns, runs, 1e6),
            avgDiv(mat_ns, runs, 1e6),
            rows,
        });
    }

    // 2b. 4-Way 4-Clique Join
    {
        var q_ns: u64 = 0;
        var mat_ns: u64 = 0;
        var rows: usize = 0;
        const edge: rel.TableId = @enumFromInt(0);
        const clq: rel.TableId = @enumFromInt(1);
        const rule = [_]rel.RelationalRule{.{
            .name = "clq4",
            .query = .{ .atoms = &.{
                .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = edge, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 } } },
                .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 3 } } },
                .{ .table = edge, .terms = &.{ .{ .variable = 1 }, .{ .variable = 3 } } },
                .{ .table = edge, .terms = &.{ .{ .variable = 2 }, .{ .variable = 3 } } },
            } },
            .actions = &.{.{ .insert = .{ .table = clq, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 }, .{ .variable = 3 } } } }},
        }};
        const Ctx = struct {
            c: *usize,
            fn on(self: *@This(), _: []const rel.Value) Allocator.Error!void {
                self.c.* += 1;
            }
        };
        for (0..runs) |_| {
            var db = try buildGraphDb(allocator, n_v, &strides);
            defer db.deinit();
            _ = try db.addTable(.{ .name = "Clq4", .arity = 4, .n_keys = 4 });
            var cnt: usize = 0;
            var ctx = Ctx{ .c = &cnt };
            const t0 = Io.Clock.awake.now(io);
            try db.queryFreeJoin(rule[0].query, &ctx, Ctx.on);
            q_ns += elapsedNs(t0, Io.Clock.awake.now(io));

            var db2 = try buildGraphDb(allocator, n_v, &strides);
            defer db2.deinit();
            _ = try db2.addTable(.{ .name = "Clq4", .arity = 4, .n_keys = 4 });
            const t1 = Io.Clock.awake.now(io);
            _ = try db2.runRules(&rule, 1);
            mat_ns += elapsedNs(t1, Io.Clock.awake.now(io));
            rows = db2.getTable(clq).activeRowCount();
            if (rows != cnt) return error.G17JoinParityRegression;
        }
        try out.print("G17c.4-Way 4-Clique (400v/4k, query / mat run1):  {d:6.3} / {d:6.3} ms  (matches={})\n", .{
            avgDiv(q_ns, runs, 1e6),
            avgDiv(mat_ns, runs, 1e6),
            rows,
        });
    }

    // 2c. 5-Way Cyclic Tensor Contraction Ring
    {
        var q_ns: u64 = 0;
        var mat_ns: u64 = 0;
        var rows: usize = 0;
        const Ctx = struct {
            c: *usize,
            fn on(self: *@This(), _: []const rel.Value) Allocator.Error!void {
                self.c.* += 1;
            }
        };
        const buildRing = struct {
            fn init(alloc: Allocator) !rel.Database {
                var db = rel.Database.init(alloc);
                errdefer db.deinit();
                const ta = try db.addTable(.{ .name = "A", .arity = 2, .n_keys = 2 });
                const tb = try db.addTable(.{ .name = "B", .arity = 2, .n_keys = 2 });
                const tc = try db.addTable(.{ .name = "C", .arity = 2, .n_keys = 2 });
                const td = try db.addTable(.{ .name = "D", .arity = 2, .n_keys = 2 });
                const te = try db.addTable(.{ .name = "E", .arity = 2, .n_keys = 2 });
                _ = try db.addTable(.{ .name = "Out5", .arity = 5, .n_keys = 5 });
                const dim: u32 = 200;
                for (0..dim) |u| {
                    for ([_]u32{ 1, 2, 3, 4 }) |d| {
                        const v: u32 = @intCast((u + d) % dim);
                        _ = try db.insert(ta, &.{ @intCast(u), v });
                        _ = try db.insert(tb, &.{ @intCast(u), v });
                        _ = try db.insert(tc, &.{ @intCast(u), v });
                        _ = try db.insert(td, &.{ @intCast(u), v });
                    }
                    for ([_]u32{ 4, 6, 8, 10 }) |d| {
                        _ = try db.insert(te, &.{ @intCast(u), @intCast((u + d) % dim) });
                    }
                }
                return db;
            }
        }.init;

        const rule = [_]rel.RelationalRule{.{
            .name = "tensor5",
            .query = .{ .atoms = &.{
                .{ .table = @enumFromInt(0), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = @enumFromInt(1), .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                .{ .table = @enumFromInt(2), .terms = &.{ .{ .variable = 2 }, .{ .variable = 3 } } },
                .{ .table = @enumFromInt(3), .terms = &.{ .{ .variable = 3 }, .{ .variable = 4 } } },
                .{ .table = @enumFromInt(4), .terms = &.{ .{ .variable = 0 }, .{ .variable = 4 } } },
            } },
            .actions = &.{.{ .insert = .{ .table = @enumFromInt(5), .args = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 }, .{ .variable = 3 }, .{ .variable = 4 } } } }},
        }};

        for (0..runs) |_| {
            var db = try buildRing(allocator);
            defer db.deinit();
            var cnt: usize = 0;
            var ctx = Ctx{ .c = &cnt };
            const t0 = Io.Clock.awake.now(io);
            try db.queryFreeJoin(rule[0].query, &ctx, Ctx.on);
            q_ns += elapsedNs(t0, Io.Clock.awake.now(io));

            var db2 = try buildRing(allocator);
            defer db2.deinit();
            const t1 = Io.Clock.awake.now(io);
            _ = try db2.runRules(&rule, 1);
            mat_ns += elapsedNs(t1, Io.Clock.awake.now(io));
            rows = db2.getTable(@enumFromInt(5)).activeRowCount();
            if (rows != cnt) return error.G17JoinParityRegression;
        }
        try out.print("G17c.5-Way Tensor Ring (200d, query / mat run1):  {d:6.3} / {d:6.3} ms  (matches={})\n", .{
            avgDiv(q_ns, runs, 1e6),
            avgDiv(mat_ns, runs, 1e6),
            rows,
        });
    }

    // 2d. 4-Rule Shared-Prefix Multi-Query Batch (1T / 4T query-only + full materialized run1!)
    {
        const edge: rel.TableId = @enumFromInt(0);
        const tri_t: rel.TableId = @enumFromInt(1);
        const cyc_t: rel.TableId = @enumFromInt(2);
        const clq_t: rel.TableId = @enumFromInt(3);
        const wdg_t: rel.TableId = @enumFromInt(4);
        const rules = [_]rel.RelationalRule{
            .{
                .name = "tri-fwd",
                .query = .{ .atoms = &.{
                    .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                    .{ .table = edge, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                    .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 } } },
                } },
                .actions = &.{.{ .insert = .{ .table = tri_t, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 } } } }},
            },
            .{
                .name = "tri-cyc",
                .query = .{ .atoms = &.{
                    .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                    .{ .table = edge, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                    .{ .table = edge, .terms = &.{ .{ .variable = 2 }, .{ .variable = 0 } } },
                } },
                .actions = &.{.{ .insert = .{ .table = cyc_t, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 } } } }},
            },
            .{
                .name = "clique4",
                .query = .{ .atoms = &.{
                    .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                    .{ .table = edge, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                    .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 } } },
                    .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 3 } } },
                    .{ .table = edge, .terms = &.{ .{ .variable = 1 }, .{ .variable = 3 } } },
                    .{ .table = edge, .terms = &.{ .{ .variable = 2 }, .{ .variable = 3 } } },
                } },
                .actions = &.{.{ .insert = .{ .table = clq_t, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 }, .{ .variable = 3 } } } }},
            },
            .{
                .name = "wedge-2",
                .query = .{ .atoms = &.{
                    .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                    .{ .table = edge, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                } },
                .actions = &.{.{ .insert = .{ .table = wdg_t, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 } } } }},
            },
        };

        const Counter = struct {
            total: usize = 0,
            fn onBatch(raw: *anyopaque, _: usize, _: []const rel.Value) Allocator.Error!void {
                const self: *@This() = @ptrCast(@alignCast(raw));
                self.total += 1;
            }
            fn onSeq(self: *@This(), _: []const rel.Value) Allocator.Error!void {
                self.total += 1;
            }
        };

        var q_seq_ns: u64 = 0;
        var q_b1_ns: u64 = 0;
        var q_b4_ns: u64 = 0;
        var mat_b1_ns: u64 = 0;
        var mat_b4_ns: u64 = 0;
        var total_rows: usize = 0;
        var shared_reuses: usize = 0;
        var fused_rules: usize = 0;

        const pool4 = try eg.parallel.ParallelPool.init(allocator, 4);
        defer pool4.deinit();

        for (0..runs) |_| {
            var db = try buildGraphDb(allocator, n_v, &strides);
            defer db.deinit();
            _ = try db.addTable(.{ .name = "Tri", .arity = 3, .n_keys = 3 });
            _ = try db.addTable(.{ .name = "Cyc", .arity = 3, .n_keys = 3 });
            _ = try db.addTable(.{ .name = "Clq4", .arity = 4, .n_keys = 4 });
            _ = try db.addTable(.{ .name = "Wedge", .arity = 3, .n_keys = 3 });

            var c_seq = Counter{};
            const t0 = Io.Clock.awake.now(io);
            for (rules) |r| try db.queryFreeJoin(r.query, &c_seq, Counter.onSeq);
            q_seq_ns += elapsedNs(t0, Io.Clock.awake.now(io));

            var c_b1 = Counter{};
            const t1 = Io.Clock.awake.now(io);
            var b1 = try fj.compileBatch(allocator, &db, &rules);
            try fj.executeBatch(&b1, &c_b1, Counter.onBatch);
            shared_reuses = b1.stats.shared_trie_reuses;
            fused_rules = b1.stats.fused_prefix_rules;
            b1.deinit();
            q_b1_ns += elapsedNs(t1, Io.Clock.awake.now(io));

            var c_b4 = Counter{};
            const t2 = Io.Clock.awake.now(io);
            var b4 = try fj.compileBatch(allocator, &db, &rules);
            try fj.executeBatchParallel(allocator, &b4, pool4, &c_b4, Counter.onBatch);
            b4.deinit();
            q_b4_ns += elapsedNs(t2, Io.Clock.awake.now(io));
            if (c_seq.total != c_b1.total or c_b1.total != c_b4.total) return error.G17BatchParityRegression;

            var db_m1 = try buildGraphDb(allocator, n_v, &strides);
            defer db_m1.deinit();
            _ = try db_m1.addTable(.{ .name = "Tri", .arity = 3, .n_keys = 3 });
            _ = try db_m1.addTable(.{ .name = "Cyc", .arity = 3, .n_keys = 3 });
            _ = try db_m1.addTable(.{ .name = "Clq4", .arity = 4, .n_keys = 4 });
            _ = try db_m1.addTable(.{ .name = "Wedge", .arity = 3, .n_keys = 3 });
            const t3 = Io.Clock.awake.now(io);
            _ = try fj.runRulesBatchCompiled(&db_m1, &rules, 1, null);
            mat_b1_ns += elapsedNs(t3, Io.Clock.awake.now(io));

            var db_m4 = try buildGraphDb(allocator, n_v, &strides);
            defer db_m4.deinit();
            _ = try db_m4.addTable(.{ .name = "Tri", .arity = 3, .n_keys = 3 });
            _ = try db_m4.addTable(.{ .name = "Cyc", .arity = 3, .n_keys = 3 });
            _ = try db_m4.addTable(.{ .name = "Clq4", .arity = 4, .n_keys = 4 });
            _ = try db_m4.addTable(.{ .name = "Wedge", .arity = 3, .n_keys = 3 });
            const t4 = Io.Clock.awake.now(io);
            _ = try fj.runRulesBatchCompiled(&db_m4, &rules, 1, pool4);
            mat_b4_ns += elapsedNs(t4, Io.Clock.awake.now(io));

            total_rows = db_m1.getTable(tri_t).activeRowCount() +
                db_m1.getTable(cyc_t).activeRowCount() +
                db_m1.getTable(clq_t).activeRowCount() +
                db_m1.getTable(wdg_t).activeRowCount();
            const r4 = db_m4.getTable(tri_t).activeRowCount() +
                db_m4.getTable(cyc_t).activeRowCount() +
                db_m4.getTable(clq_t).activeRowCount() +
                db_m4.getTable(wdg_t).activeRowCount();
            if (total_rows != r4 or total_rows != c_seq.total) return error.G17BatchParityRegression;
        }

        try out.print("G17c.4-Rule Batch query (1T/4T vs seq):           {d:6.3} / {d:6.3} ms vs {d:6.3} ms  (rows={}, fused={}, trie_reuses={})\n", .{
            avgDiv(q_b1_ns, runs, 1e6),
            avgDiv(q_b4_ns, runs, 1e6),
            avgDiv(q_seq_ns, runs, 1e6),
            total_rows,
            fused_rules,
            shared_reuses,
        });
        try out.print("G17c.4-Rule Batch materialized run1 (1T / 4T):    {d:6.3} / {d:6.3} ms  (total_rows={})\n", .{
            avgDiv(mat_b1_ns, runs, 1e6),
            avgDiv(mat_b4_ns, runs, 1e6),
            total_rows,
        });
    }
}

pub fn run(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    try out.print("\n--- G17 (v1.1.0) Guarded AC, EGPRF01 Zero-Trust Proofs & NEON Multi-Query FreeJoin ---\n", .{});
    try acBench(allocator, io, out);
    try proofBench(allocator, io, out);
    try freeJoinBench(allocator, io, out);
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    var buffer: [8192]u8 = undefined;
    var stdout_writer: Io.File.Writer = .init(.stdout(), init.io, &buffer);
    var args = try init.minimal.args.iterateAllocator(init.gpa);
    defer args.deinit();
    _ = args.next();
    if (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--ac-only")) {
            try acBench(init.gpa, init.io, &stdout_writer.interface);
        } else if (std.mem.eql(u8, arg, "--proof-only")) {
            try proofBench(init.gpa, init.io, &stdout_writer.interface);
        } else if (std.mem.eql(u8, arg, "--freejoin-only")) {
            try freeJoinBench(init.gpa, init.io, &stdout_writer.interface);
        } else return error.InvalidArgument;
    } else {
        try run(init.gpa, init.io, &stdout_writer.interface);
    }
    try stdout_writer.interface.flush();
}
