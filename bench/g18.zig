//! G18 (v1.2.0) Benchmarks:
//! - G18a: Adaptive Cardinality-Guided FreeJoin Planner on skewed 5-way & 6-way schemas
//! - G18b: EGPRF02 AcEGraph (16/64-term AC) & SlottedEGraph (16/32-binder alpha) zero-trust proofs
//! - G18c: Lock-free work-stealing multi-core E-Graph saturation (60k+ nodes, 1T vs 4T vs 8T)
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

// ============================================================================
// G18a: Skewed 5-Way & 6-Way Compiler/Graph Joins (Adaptive Planner vs Rust egglog)
// ============================================================================

fn buildSkewedCompilerDb(allocator: Allocator) !rel.Database {
    var db = rel.Database.init(allocator);
    errdefer db.deinit();

    // Schema matching `bench/egglog_g18_skewed.rs` 1-to-1:
    // - Tensor(x, y): 20,000 rows (high cardinality)
    // - Layout(y, z): 20,000 rows (high cardinality)
    // - Dim(z, w): 10,000 rows
    // - FuncTarget(a -> w): 10,000 rows (functional key: a -> w)
    // - HotKernel(tag, a): 10,000 rows total, ONLY 8 rows have `tag == 999`!
    const t_tensor = try db.addTable(.{ .name = "Tensor", .arity = 2, .n_keys = 2 });
    const t_layout = try db.addTable(.{ .name = "Layout", .arity = 2, .n_keys = 2 });
    const t_dim = try db.addTable(.{ .name = "Dim", .arity = 2, .n_keys = 2 });
    const t_func = try db.addTable(.{ .name = "FuncTarget", .arity = 2, .n_keys = 1 });
    const t_hot = try db.addTable(.{ .name = "HotKernel", .arity = 2, .n_keys = 2 });
    _ = try db.addTable(.{ .name = "Out5", .arity = 5, .n_keys = 5 });

    for (0..20_000) |i| {
        const u: u32 = @intCast(i);
        _ = try db.insert(t_tensor, &.{ u, (u * 3) % 5000 });
        _ = try db.insert(t_layout, &.{ u % 5000, (u * 7) % 2500 });
    }
    for (0..10_000) |i| {
        const u: u32 = @intCast(i);
        _ = try db.insert(t_dim, &.{ u % 2500, u });
        _ = try db.insert(t_func, &.{ u + 100, u });
        _ = try db.insert(t_hot, &.{ if (i < 8) 999 else @as(u32, @intCast(1 + (i % 500))), u + 100 });
    }
    return db;
}

fn plannerBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    const runs: usize = 5;
    const t_tensor: rel.TableId = @enumFromInt(0);
    const t_layout: rel.TableId = @enumFromInt(1);
    const t_dim: rel.TableId = @enumFromInt(2);
    const t_func: rel.TableId = @enumFromInt(3);
    const t_hot: rel.TableId = @enumFromInt(4);
    const t_out5: rel.TableId = @enumFromInt(5);

    // Intentionally adversarial atom ordering: huge Tensor & Layout FIRST, selective HotKernel(999, ?a) LAST!
    const rule = [_]rel.RelationalRule{.{
        .name = "skew5",
        .query = .{ .atoms = &.{
            .{ .table = t_tensor, .terms = &.{ .{ .variable = 4 }, .{ .variable = 3 } } },
            .{ .table = t_layout, .terms = &.{ .{ .variable = 3 }, .{ .variable = 2 } } },
            .{ .table = t_dim, .terms = &.{ .{ .variable = 2 }, .{ .variable = 1 } } },
            .{ .table = t_func, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
            .{ .table = t_hot, .terms = &.{ .{ .constant = 999 }, .{ .variable = 0 } } },
        } },
        .actions = &.{.{ .insert = .{ .table = t_out5, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 }, .{ .variable = 3 }, .{ .variable = 4 } } } }},
    }};

    var plan_ns: u64 = 0;
    var q_ns: u64 = 0;
    var mat_ns: u64 = 0;
    var rows: usize = 0;
    var first_var: u8 = 255;
    var func_steps: u8 = 0;

    const Ctx = struct {
        c: *usize,
        fn on(s: *@This(), _: []const rel.Value) Allocator.Error!void {
            s.c.* += 1;
        }
    };

    for (0..runs) |_| {
        var db = try buildSkewedCompilerDb(allocator);
        defer db.deinit();

        const tp0 = Io.Clock.awake.now(io);
        const ps = fj.planQueryOrder(&db, rule[0].query);
        plan_ns += elapsedNs(tp0, Io.Clock.awake.now(io));
        first_var = ps.var_order[0];
        func_steps = ps.functional_steps;

        var cnt: usize = 0;
        var ctx = Ctx{ .c = &cnt };
        const t0 = Io.Clock.awake.now(io);
        try db.queryFreeJoin(rule[0].query, &ctx, Ctx.on);
        q_ns += elapsedNs(t0, Io.Clock.awake.now(io));

        var db2 = try buildSkewedCompilerDb(allocator);
        defer db2.deinit();
        const t1 = Io.Clock.awake.now(io);
        _ = try db2.runRules(&rule, 1);
        mat_ns += elapsedNs(t1, Io.Clock.awake.now(io));
        rows = db2.getTable(t_out5).activeRowCount();
        if (rows != cnt) return error.G18PlannerParityRegression;
    }

    try out.print("G18a.Adaptive Planner overhead (5-way 70k rows):  {d:6.2} us  (v0={}, func_steps={})\n", .{
        avgDiv(plan_ns, runs, 1e3),
        first_var,
        func_steps,
    });
    try out.print("G18a.Skewed 5-Way Compiler Join (query / mat):    {d:6.3} / {d:6.3} ms  (rows={})\n", .{
        avgDiv(q_ns, runs, 1e6),
        avgDiv(mat_ns, runs, 1e6),
        rows,
    });

    // 6-Way Star-Chain Skewed Graph Join (50k edges + 16 hot seeds -> exact matches)
    {
        var q6_ns: u64 = 0;
        var m6_ns: u64 = 0;
        var rows6: usize = 0;
        const build6 = struct {
            fn init(alloc: Allocator) !rel.Database {
                var db = rel.Database.init(alloc);
                errdefer db.deinit();
                const e1 = try db.addTable(.{ .name = "E1", .arity = 2, .n_keys = 2 });
                const e2 = try db.addTable(.{ .name = "E2", .arity = 2, .n_keys = 2 });
                const e3 = try db.addTable(.{ .name = "E3", .arity = 2, .n_keys = 2 });
                const e4 = try db.addTable(.{ .name = "E4", .arity = 2, .n_keys = 2 });
                const e5 = try db.addTable(.{ .name = "E5", .arity = 2, .n_keys = 2 });
                const h6 = try db.addTable(.{ .name = "Hot", .arity = 2, .n_keys = 2 });
                _ = try db.addTable(.{ .name = "Out6", .arity = 6, .n_keys = 6 });
                for (0..10_000) |i| {
                    const u: u32 = @intCast(i);
                    _ = try db.insert(e1, &.{ u, (u + 1) % 2000 });
                    _ = try db.insert(e2, &.{ u % 2000, (u + 3) % 2000 });
                    _ = try db.insert(e3, &.{ u % 2000, (u + 5) % 2000 });
                    _ = try db.insert(e4, &.{ u % 2000, (u + 7) % 2000 });
                    _ = try db.insert(e5, &.{ u % 2000, (u + 11) % 2000 });
                    _ = try db.insert(h6, &.{ if (i < 16) 777 else @as(u32, @intCast(1 + (i % 400))), u % 2000 });
                }
                return db;
            }
        }.init;

        const rule6 = [_]rel.RelationalRule{.{
            .name = "skew6",
            .query = .{ .atoms = &.{
                .{ .table = @enumFromInt(0), .terms = &.{ .{ .variable = 5 }, .{ .variable = 4 } } },
                .{ .table = @enumFromInt(1), .terms = &.{ .{ .variable = 4 }, .{ .variable = 3 } } },
                .{ .table = @enumFromInt(2), .terms = &.{ .{ .variable = 3 }, .{ .variable = 2 } } },
                .{ .table = @enumFromInt(3), .terms = &.{ .{ .variable = 2 }, .{ .variable = 1 } } },
                .{ .table = @enumFromInt(4), .terms = &.{ .{ .variable = 1 }, .{ .variable = 0 } } },
                .{ .table = @enumFromInt(5), .terms = &.{ .{ .constant = 777 }, .{ .variable = 0 } } },
            } },
            .actions = &.{.{ .insert = .{ .table = @enumFromInt(6), .args = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 }, .{ .variable = 3 }, .{ .variable = 4 }, .{ .variable = 5 } } } }},
        }};

        for (0..runs) |_| {
            var db = try build6(allocator);
            defer db.deinit();
            var cnt: usize = 0;
            var ctx = Ctx{ .c = &cnt };
            const t0 = Io.Clock.awake.now(io);
            try db.queryFreeJoin(rule6[0].query, &ctx, Ctx.on);
            q6_ns += elapsedNs(t0, Io.Clock.awake.now(io));

            var db2 = try build6(allocator);
            defer db2.deinit();
            const t1 = Io.Clock.awake.now(io);
            _ = try db2.runRules(&rule6, 1);
            m6_ns += elapsedNs(t1, Io.Clock.awake.now(io));
            rows6 = db2.getTable(@enumFromInt(6)).activeRowCount();
            if (rows6 != cnt) return error.G18PlannerParityRegression;
        }
        try out.print("G18a.Skewed 6-Way Chain Join (query / mat):       {d:6.3} / {d:6.3} ms  (rows={})\n", .{
            avgDiv(q6_ns, runs, 1e6),
            avgDiv(m6_ns, runs, 1e6),
            rows6,
        });
    }
}

// ============================================================================
// G18b: EGPRF02 AcEGraph & SlottedEGraph Zero-Trust Proof Certificates
// ============================================================================

fn proofV2Bench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    const runs: usize = 30;
    const OpConst: u16 = 0;
    const OpSym: u16 = 1;
    const OpAdd: u16 = 2;
    const OpLam: u16 = 10;
    const OpVar: u16 = 11;

    // 1. 64-term AC flattening + reversal + identity-strip EGPRF02 proof!
    {
        const n_terms: usize = 64;
        var lhs: std.ArrayList(pc.ExprTermNode) = .empty;
        defer lhs.deinit(allocator);
        var rhs: std.ArrayList(pc.ExprTermNode) = .empty;
        defer rhs.deinit(allocator);
        var l_children: [n_terms][2]u32 = undefined;
        var r_children: [n_terms][2]u32 = undefined;

        for (0..n_terms) |i| {
            try lhs.append(allocator, .{ .op = OpSym, .payload = @intCast(i + 1) });
            try rhs.append(allocator, .{ .op = OpSym, .payload = @intCast(n_terms - i) });
        }
        const zero_idx: u32 = @intCast(lhs.items.len);
        try lhs.append(allocator, .{ .op = OpConst, .payload = 0 });

        var l_acc: u32 = 0;
        for (1..n_terms) |i| {
            l_children[i] = .{ l_acc, @intCast(i) };
            l_acc = @intCast(lhs.items.len);
            try lhs.append(allocator, .{ .op = OpAdd, .children = &l_children[i] });
        }
        const l_id_pair = [2]u32{ l_acc, zero_idx };
        const l_root: u32 = @intCast(lhs.items.len);
        try lhs.append(allocator, .{ .op = OpAdd, .children = &l_id_pair });

        var r_acc: u32 = 0;
        for (1..n_terms) |i| {
            r_children[i] = .{ r_acc, @intCast(i) };
            r_acc = @intCast(rhs.items.len);
            try rhs.append(allocator, .{ .op = OpAdd, .children = &r_children[i] });
        }
        const r_root = r_acc;

        var ac_eg = ac.AcEGraph.init(allocator);
        defer ac_eg.deinit();
        const z = try ac_eg.add(OpConst, 0, &.{});
        try ac_eg.registerAc(.{ .op = OpAdd, .identity = z });

        var gen_ns: u64 = 0;
        var ver_ns: u64 = 0;
        var cert_bytes: usize = 0;
        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var cert = try ac_eg.exportAcProofCert(allocator, lhs.items, l_root, rhs.items, r_root, OpAdd);
            const t1 = Io.Clock.awake.now(io);
            defer cert.deinit(allocator);
            const bytes = try pc.saveProofCert(allocator, &cert);
            defer allocator.free(bytes);
            cert_bytes = bytes.len;
            const t2 = Io.Clock.awake.now(io);
            const vr = try pv.verifyProofBytes(allocator, bytes, &.{});
            const t3 = Io.Clock.awake.now(io);
            if (vr.ac_steps_checked != 1) return error.G18ProofRegression;
            gen_ns += elapsedNs(t0, t1);
            ver_ns += elapsedNs(t2, t3);
        }
        try out.print("G18b.EGPRF02 AC 64-term gen / zero-trust verify:  {d:6.2} / {d:5.2} us  ({} B, ac_steps=1)\n", .{
            avgDiv(gen_ns, runs, 1e3),
            avgDiv(ver_ns, runs, 1e3),
            cert_bytes,
        });
    }

    // 2. 32-binder nested lambda alpha-equivalence EGPRF02 proof!
    {
        const depth: usize = 32;
        var lhs: std.ArrayList(pc.ExprTermNode) = .empty;
        defer lhs.deinit(allocator);
        var rhs: std.ArrayList(pc.ExprTermNode) = .empty;
        defer rhs.deinit(allocator);
        var l_ch: [depth * 2][2]u32 = undefined;
        var r_ch: [depth * 2][2]u32 = undefined;
        var l_u: [depth][1]u32 = undefined;
        var r_u: [depth][1]u32 = undefined;

        for (0..depth) |i| {
            try lhs.append(allocator, .{ .op = OpVar, .payload = @intCast(i) });
            try rhs.append(allocator, .{ .op = OpVar, .payload = @intCast(i + 100) });
        }
        var l_body: u32 = 0;
        var r_body: u32 = 0;
        for (1..depth) |i| {
            l_ch[i] = .{ l_body, @intCast(i) };
            l_body = @intCast(lhs.items.len);
            try lhs.append(allocator, .{ .op = OpAdd, .children = &l_ch[i] });
            r_ch[i] = .{ r_body, @intCast(i) };
            r_body = @intCast(rhs.items.len);
            try rhs.append(allocator, .{ .op = OpAdd, .children = &r_ch[i] });
        }
        for (0..depth) |i| {
            const b_i = depth - 1 - i;
            l_u[i] = .{l_body};
            l_body = @intCast(lhs.items.len);
            try lhs.append(allocator, .{ .op = OpLam, .payload = @intCast(b_i), .children = &l_u[i] });
            r_u[i] = .{r_body};
            r_body = @intCast(rhs.items.len);
            try rhs.append(allocator, .{ .op = OpLam, .payload = @intCast(b_i + 100), .children = &r_u[i] });
        }

        var sg = eg.SlottedEGraph.init(allocator);
        defer sg.deinit();

        var gen_ns: u64 = 0;
        var ver_ns: u64 = 0;
        var cert_bytes: usize = 0;
        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var cert = try sg.exportAlphaProofCert(allocator, lhs.items, l_body, rhs.items, r_body, OpLam, OpVar);
            const t1 = Io.Clock.awake.now(io);
            defer cert.deinit(allocator);
            const bytes = try pc.saveProofCert(allocator, &cert);
            defer allocator.free(bytes);
            cert_bytes = bytes.len;
            const t2 = Io.Clock.awake.now(io);
            const vr = try pv.verifyProofBytes(allocator, bytes, &.{});
            const t3 = Io.Clock.awake.now(io);
            if (vr.alpha_steps_checked != 1) return error.G18ProofRegression;
            gen_ns += elapsedNs(t0, t1);
            ver_ns += elapsedNs(t2, t3);
        }
        try out.print("G18b.EGPRF02 Alpha 32-binder gen / verify:        {d:6.2} / {d:5.2} us  ({} B, alpha_steps=1)\n", .{
            avgDiv(gen_ns, runs, 1e3),
            avgDiv(ver_ns, runs, 1e3),
            cert_bytes,
        });
    }
}

// ============================================================================
// G18c: Large-Scale Multi-Core E-Graph Saturation (60k+ nodes, 1T vs 4T vs 8T)
// ============================================================================

const ScaleLang = union(enum) {
    num: i64,
    add: [2]Id,
    mul: [2]Id,
    sub: [2]Id,
    neg: [1]Id,

    pub fn children(self: *const @This()) []const Id {
        return switch (self.*) {
            .num => &.{},
            .add => |*ch| ch,
            .mul => |*ch| ch,
            .sub => |*ch| ch,
            .neg => |*ch| ch,
        };
    }
    pub fn childrenMut(self: *@This()) []Id {
        return switch (self.*) {
            .num => &.{},
            .add => |*ch| ch,
            .mul => |*ch| ch,
            .sub => |*ch| ch,
            .neg => |*ch| ch,
        };
    }
};

fn build60kScaleGraph(allocator: Allocator, n_blocks: usize) !eg.EGraph(ScaleLang, eg.NoAnalysis) {
    var g = eg.EGraph(ScaleLang, eg.NoAnalysis).init(allocator);
    errdefer g.deinit();
    const zero = try g.add(.{ .num = 0 });
    const one = try g.add(.{ .num = 1 });
    // Matches `bench/egg_g18_scale.rs` 1-to-1: `n_blocks` independent algebraic SSA blocks (~8 nodes/block -> 64k+ nodes!).
    for (0..n_blocks) |i| {
        const x = try g.add(.{ .num = @intCast(i + 2) });
        const y = try g.add(.{ .num = @intCast(i + 100_002) });
        const t1 = try g.add(.{ .add = .{ x, zero } });
        const t2 = try g.add(.{ .mul = .{ t1, one } });
        const t3 = try g.add(.{ .add = .{ t2, y } });
        const t4 = try g.add(.{ .mul = .{ t3, one } });
        const t5 = try g.add(.{ .sub = .{ t4, zero } });
        const t6 = try g.add(.{ .neg = .{t5} });
        _ = try g.add(.{ .neg = .{t6} });
    }
    return g;
}

fn parallelScaleBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    const PN = eg.PatternNode(ScaleLang);
    const RW = eg.Rewrite(ScaleLang, eg.NoAnalysis);
    const v0 = eg.Var.fromIndex(0);
    const v1 = eg.Var.fromIndex(1);
    const l_a0 = [_]PN{ .{ .variable = v0 }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .add = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const r_x = [_]PN{.{ .variable = v0 }};
    const l_m1 = [_]PN{ .{ .variable = v0 }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .mul = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const l_s0 = [_]PN{ .{ .variable = v0 }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .sub = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const l_nn = [_]PN{ .{ .variable = v0 }, .{ .enode = .{ .neg = .{Id.fromIndex(0)} } }, .{ .enode = .{ .neg = .{Id.fromIndex(1)} } } };
    const l_ac = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .add = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const r_ac = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .add = .{ Id.fromIndex(1), Id.fromIndex(0) } } } };
    const l_mc = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .mul = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const r_mc = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .mul = .{ Id.fromIndex(1), Id.fromIndex(0) } } } };
    const l_m0 = [_]PN{ .{ .variable = v0 }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .mul = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const r_0 = [_]PN{.{ .enode = .{ .num = 0 } }};
    const l_sx = [_]PN{ .{ .variable = v0 }, .{ .enode = .{ .sub = .{ Id.fromIndex(0), Id.fromIndex(0) } } } };

    const rules = [_]RW{
        RW.init("add-zero", .{ .nodes = &l_a0 }, .{ .nodes = &r_x }),
        RW.init("mul-one", .{ .nodes = &l_m1 }, .{ .nodes = &r_x }),
        RW.init("sub-zero", .{ .nodes = &l_s0 }, .{ .nodes = &r_x }),
        RW.init("neg-neg", .{ .nodes = &l_nn }, .{ .nodes = &r_x }),
        RW.init("add-comm", .{ .nodes = &l_ac }, .{ .nodes = &r_ac }),
        RW.init("mul-comm", .{ .nodes = &l_mc }, .{ .nodes = &r_mc }),
        RW.init("mul-zero", .{ .nodes = &l_m0 }, .{ .nodes = &r_0 }),
        RW.init("sub-self", .{ .nodes = &l_sx }, .{ .nodes = &r_0 }),
    };

    const n_blocks: usize = 8_000; // 72,002 initial nodes -> ~120k nodes during saturation!
    const runs: usize = 3;
    var ref_nodes: usize = 0;
    var ref_classes: usize = 0;
    var t1_ms: f64 = 0.0;

    for ([_]usize{ 1, 4, 8 }) |threads| {
        const pool = if (threads > 1) try eg.parallel.ParallelPool.init(allocator, threads) else null;
        defer if (pool) |p| p.deinit();

        var total_ns: u64 = 0;
        var final_nodes: usize = 0;
        var final_classes: usize = 0;
        for (0..runs) |_| {
            var g = try build60kScaleGraph(allocator, n_blocks);
            defer g.deinit();
            const runner = eg.Runner(ScaleLang, eg.NoAnalysis).init(.{
                .iter_limit = 4,
                .node_limit = 500_000,
                .scheduler = .simple,
                .num_threads = threads,
            });
            const t0 = Io.Clock.awake.now(io);
            var rep = try runner.runWithPool(&g, &rules, pool);
            total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            defer rep.deinit(allocator);
            final_nodes = g.nodeCount();
            final_classes = g.classCount();
        }
        if (threads == 1) {
            ref_nodes = final_nodes;
            ref_classes = final_classes;
            t1_ms = avgDiv(total_ns, runs, 1e6);
        } else if (final_nodes != ref_nodes or final_classes != ref_classes) {
            return error.G18ParallelDeterminismRegression;
        }
        const ms = avgDiv(total_ns, runs, 1e6);
        try out.print("G18c.Scale 72k->104k E-Graph Sat ({}T):             {d:6.3} ms  ({d:.2}x vs 1T, nodes={}, cls={})\n", .{
            threads,
            ms,
            t1_ms / @max(ms, 0.001),
            final_nodes,
            final_classes,
        });
    }

    // Sub-case 2: Search-heavy Deep 3-Level Compiler Pattern Saturation (64k nodes, 12 multi-level rules, 1T vs 4T vs 8T!)
    const v2 = eg.Var.fromIndex(2);
    const l_assoc_a = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .variable = v2 }, .{ .enode = .{ .add = .{ Id.fromIndex(0), Id.fromIndex(1) } } }, .{ .enode = .{ .add = .{ Id.fromIndex(3), Id.fromIndex(2) } } } };
    const r_assoc_a = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .variable = v2 }, .{ .enode = .{ .add = .{ Id.fromIndex(1), Id.fromIndex(2) } } }, .{ .enode = .{ .add = .{ Id.fromIndex(0), Id.fromIndex(3) } } } };
    const l_assoc_m = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .variable = v2 }, .{ .enode = .{ .mul = .{ Id.fromIndex(0), Id.fromIndex(1) } } }, .{ .enode = .{ .mul = .{ Id.fromIndex(3), Id.fromIndex(2) } } } };
    const r_assoc_m = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .variable = v2 }, .{ .enode = .{ .mul = .{ Id.fromIndex(1), Id.fromIndex(2) } } }, .{ .enode = .{ .mul = .{ Id.fromIndex(0), Id.fromIndex(3) } } } };
    const l_dist = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .variable = v2 }, .{ .enode = .{ .add = .{ Id.fromIndex(1), Id.fromIndex(2) } } }, .{ .enode = .{ .mul = .{ Id.fromIndex(0), Id.fromIndex(3) } } } };
    const r_dist = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .variable = v2 }, .{ .enode = .{ .mul = .{ Id.fromIndex(0), Id.fromIndex(1) } } }, .{ .enode = .{ .mul = .{ Id.fromIndex(0), Id.fromIndex(2) } } }, .{ .enode = .{ .add = .{ Id.fromIndex(3), Id.fromIndex(4) } } } };
    const l_fac = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .variable = v2 }, .{ .enode = .{ .mul = .{ Id.fromIndex(0), Id.fromIndex(1) } } }, .{ .enode = .{ .mul = .{ Id.fromIndex(0), Id.fromIndex(2) } } }, .{ .enode = .{ .add = .{ Id.fromIndex(3), Id.fromIndex(4) } } } };
    const r_fac = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .variable = v2 }, .{ .enode = .{ .add = .{ Id.fromIndex(1), Id.fromIndex(2) } } }, .{ .enode = .{ .mul = .{ Id.fromIndex(0), Id.fromIndex(3) } } } };
    const l_neg_add = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .add = .{ Id.fromIndex(0), Id.fromIndex(1) } } }, .{ .enode = .{ .neg = .{Id.fromIndex(2)} } } };
    const r_neg_add = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .neg = .{Id.fromIndex(0)} } }, .{ .enode = .{ .neg = .{Id.fromIndex(1)} } }, .{ .enode = .{ .add = .{ Id.fromIndex(2), Id.fromIndex(3) } } } };
    const l_sub_add = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .sub = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const r_sub_add = [_]PN{ .{ .variable = v0 }, .{ .variable = v1 }, .{ .enode = .{ .neg = .{Id.fromIndex(1)} } }, .{ .enode = .{ .add = .{ Id.fromIndex(0), Id.fromIndex(2) } } } };

    const deep_rules = [_]RW{
        RW.init("add-zero", .{ .nodes = &l_a0 }, .{ .nodes = &r_x }),
        RW.init("mul-one", .{ .nodes = &l_m1 }, .{ .nodes = &r_x }),
        RW.init("sub-zero", .{ .nodes = &l_s0 }, .{ .nodes = &r_x }),
        RW.init("neg-neg", .{ .nodes = &l_nn }, .{ .nodes = &r_x }),
        RW.init("add-comm", .{ .nodes = &l_ac }, .{ .nodes = &r_ac }),
        RW.init("mul-comm", .{ .nodes = &l_mc }, .{ .nodes = &r_mc }),
        RW.init("add-assoc", .{ .nodes = &l_assoc_a }, .{ .nodes = &r_assoc_a }),
        RW.init("mul-assoc", .{ .nodes = &l_assoc_m }, .{ .nodes = &r_assoc_m }),
        RW.init("dist", .{ .nodes = &l_dist }, .{ .nodes = &r_dist }),
        RW.init("factor", .{ .nodes = &l_fac }, .{ .nodes = &r_fac }),
        RW.init("neg-add", .{ .nodes = &l_neg_add }, .{ .nodes = &r_neg_add }),
        RW.init("sub-add", .{ .nodes = &l_sub_add }, .{ .nodes = &r_sub_add }),
    };

    var d_ref_nodes: usize = 0;
    var d_ref_classes: usize = 0;
    var d_t1_ms: f64 = 0.0;
    for ([_]usize{ 1, 4, 8 }) |threads| {
        const pool = if (threads > 1) try eg.parallel.ParallelPool.init(allocator, threads) else null;
        defer if (pool) |p| p.deinit();
        var total_ns: u64 = 0;
        var final_nodes: usize = 0;
        var final_classes: usize = 0;
        for (0..runs) |_| {
            var g = try build60kScaleGraph(allocator, 4_000);
            defer g.deinit();
            const runner = eg.Runner(ScaleLang, eg.NoAnalysis).init(.{
                .iter_limit = 3,
                .node_limit = 1_000_000,
                .scheduler = .simple,
                .num_threads = threads,
            });
            const t0 = Io.Clock.awake.now(io);
            var rep = try runner.runWithPool(&g, &deep_rules, pool);
            total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            defer rep.deinit(allocator);
            final_nodes = g.nodeCount();
            final_classes = g.classCount();
        }
        if (threads == 1) {
            d_ref_nodes = final_nodes;
            d_ref_classes = final_classes;
            d_t1_ms = avgDiv(total_ns, runs, 1e6);
        } else if (final_nodes != d_ref_nodes or final_classes != d_ref_classes) {
            return error.G18ParallelDeterminismRegression;
        }
        const ms = avgDiv(total_ns, runs, 1e6);
        try out.print("G18c.Deep 12-Rule 36k->588k E-Graph Sat ({}T):      {d:6.3} ms  ({d:.2}x vs 1T, nodes={}, cls={})\n", .{
            threads,
            ms,
            d_t1_ms / @max(ms, 0.001),
            final_nodes,
            final_classes,
        });
    }
}

pub fn run(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    try out.print("\n--- G18 (v1.2.0) Adaptive FreeJoin Planner, EGPRF02 Zero-Trust Proofs & Multi-Core 120k Sat ---\n", .{});
    try plannerBench(allocator, io, out);
    try proofV2Bench(allocator, io, out);
    try parallelScaleBench(allocator, io, out);
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    var buffer: [8192]u8 = undefined;
    var stdout_writer: Io.File.Writer = .init(.stdout(), init.io, &buffer);
    var args = try init.minimal.args.iterateAllocator(init.gpa);
    defer args.deinit();
    _ = args.next();
    if (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--planner-only")) {
            try plannerBench(init.gpa, init.io, &stdout_writer.interface);
        } else if (std.mem.eql(u8, arg, "--proof-only")) {
            try proofV2Bench(init.gpa, init.io, &stdout_writer.interface);
        } else if (std.mem.eql(u8, arg, "--parallel-only")) {
            try parallelScaleBench(init.gpa, init.io, &stdout_writer.interface);
        } else if (std.mem.eql(u8, arg, "--emit-cert")) {
            // Helper emitting a real EGPRF02 binary certificate for independent proof verification!
            const path = args.next() orelse return error.InvalidArgument;
            var ac_eg = ac.AcEGraph.init(init.gpa);
            defer ac_eg.deinit();
            const z = try ac_eg.add(0, 0, &.{});
            try ac_eg.registerAc(.{ .op = 2, .identity = z });
            const lhs = [_]pc.ExprTermNode{
                .{ .op = 1, .payload = 'a' },
                .{ .op = 0, .payload = 0 },
                .{ .op = 2, .children = &.{ 0, 1 } },
                .{ .op = 1, .payload = 'b' },
                .{ .op = 2, .children = &.{ 2, 3 } },
            };
            const rhs = [_]pc.ExprTermNode{
                .{ .op = 1, .payload = 'b' },
                .{ .op = 1, .payload = 'a' },
                .{ .op = 2, .children = &.{ 0, 1 } },
            };
            var cert = try ac_eg.exportAcProofCert(init.gpa, &lhs, 4, &rhs, 2, 2);
            defer cert.deinit(init.gpa);
            const bytes = try pc.saveProofCert(init.gpa, &cert);
            defer init.gpa.free(bytes);
            try Io.Dir.cwd().writeFile(init.io, .{ .sub_path = path, .data = bytes });
        } else return error.InvalidArgument;
    } else {
        try run(init.gpa, init.io, &stdout_writer.interface);
    }
    try stdout_writer.interface.flush();
}
