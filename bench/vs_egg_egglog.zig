const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const eg = @import("egraph");

const Id = eg.Id;
const SmallIds = eg.SmallIds;
const EGraph = eg.EGraph;
const NoAnalysis = eg.NoAnalysis;
const DidMerge = eg.DidMerge;
const Pattern = eg.Pattern;
const PatternBuilder = eg.PatternBuilder;
const Rewrite = eg.Rewrite;
const Runner = eg.Runner;
const AstSize = eg.AstSize;
const MeasuredCost = eg.MeasuredCost;
const TreeExtractor = eg.TreeExtractor;
const DagExtractor = eg.DagExtractor;
const rel = eg.relational;

const Math = union(enum) {
    num: i64,
    sym: u16,
    add: [2]Id,
    sub: [2]Id,
    mul: [2]Id,
    div: [2]Id,
    shl: [2]Id,

    pub fn children(self: *const Math) []const Id {
        return switch (self.*) {
            .num, .sym => &.{},
            .add => |*c| c,
            .sub => |*c| c,
            .mul => |*c| c,
            .div => |*c| c,
            .shl => |*c| c,
        };
    }

    pub fn childrenMut(self: *Math) []Id {
        return switch (self.*) {
            .num, .sym => &.{},
            .add => |*c| c,
            .sub => |*c| c,
            .mul => |*c| c,
            .div => |*c| c,
            .shl => |*c| c,
        };
    }
};

const ConstantFold = struct {
    pub const Data = ?i64;

    pub fn make(egraph: *const EGraph(Math, ConstantFold), enode: *const Math) Data {
        return switch (enode.*) {
            .num => |n| n,
            .sym => null,
            .add => |c| blk: {
                const a = egraph.classData(c[0]).* orelse break :blk null;
                const b = egraph.classData(c[1]).* orelse break :blk null;
                break :blk std.math.add(i64, a, b) catch null;
            },
            .sub => |c| blk: {
                const a = egraph.classData(c[0]).* orelse break :blk null;
                const b = egraph.classData(c[1]).* orelse break :blk null;
                break :blk std.math.sub(i64, a, b) catch null;
            },
            .mul => |c| blk: {
                const a = egraph.classData(c[0]).* orelse break :blk null;
                const b = egraph.classData(c[1]).* orelse break :blk null;
                break :blk std.math.mul(i64, a, b) catch null;
            },
            .div => |c| blk: {
                const a = egraph.classData(c[0]).* orelse break :blk null;
                const b = egraph.classData(c[1]).* orelse break :blk null;
                if (b == 0 or (a == std.math.minInt(i64) and b == -1) or @rem(a, b) != 0) break :blk null;
                break :blk @divTrunc(a, b);
            },
            .shl => |c| blk: {
                const a = egraph.classData(c[0]).* orelse break :blk null;
                const b = egraph.classData(c[1]).* orelse break :blk null;
                if (b < 0 or b >= 63) break :blk null;
                break :blk std.math.shl(i64, a, @as(u6, @intCast(b)));
            },
        };
    }

    pub fn merge(a: *Data, b: Data) DidMerge {
        if (a.* == null and b != null) {
            a.* = b;
            return .left;
        }
        if (a.* != null and b == null) return .right;
        return .none;
    }

    pub fn modify(egraph: *EGraph(Math, ConstantFold), id: Id) Allocator.Error!void {
        if (egraph.classData(id).*) |v| {
            const nid = try egraph.add(.{ .num = v });
            _ = try egraph.union_(id, nid);
        }
    }
};

const TensorOp = enum(u8) {
    input,
    rms_norm,
    linear,
    bias_add,
    silu,
    residual_add,
    matmul,
    transpose,
    softmax,
    mul,
    fused_rms_linear_bias_silu_res,
    fused_linear_bias_silu,
    fused_rms_linear,
    flash_attention,
};

const TensorNode = struct {
    op: TensorOp,
    tag: u16 = 0,
    args: SmallIds(6) = .{},

    pub fn leaf(tag: u16) TensorNode {
        return .{ .op = .input, .tag = tag };
    }

    pub fn make(op: TensorOp, ids: []const Id) TensorNode {
        return .{ .op = op, .args = SmallIds(6).init(ids) };
    }

    pub fn children(self: *const TensorNode) []const Id {
        return self.args.slice();
    }

    pub fn childrenMut(self: *TensorNode) []Id {
        return self.args.sliceMut();
    }
};

fn elapsedNs(start: Io.Timestamp, end: Io.Timestamp) u64 {
    const ns = start.durationTo(end).nanoseconds;
    return if (ns <= 0) 0 else @intCast(ns);
}

fn peakRssKb() usize {
    var ru: std.os.linux.rusage = std.mem.zeroes(std.os.linux.rusage);
    _ = std.os.linux.getrusage(std.os.linux.rusage.SELF, &ru);
    return @intCast(ru.maxrss);
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var stdout_buf: [8192]u8 = undefined;
    var stdout_writer: Io.File.Writer = .init(.stdout(), io, &stdout_buf);
    const out = &stdout_writer.interface;

    try out.print("=== Zig egraph (ReleaseFast) Head-to-Head Benchmark Suite ===\n", .{});

    // -------------------------------------------------------------------------
    // Workload 1: Symbolic Algebra Equality Saturation + Tree Extraction
    // -------------------------------------------------------------------------
    {
        const v0: Id = .fromIndex(0);
        const v1: Id = .fromIndex(1);
        const v2: Id = .fromIndex(2);

        const rules = [_]Rewrite(Math, ConstantFold){
            Rewrite(Math, ConstantFold).init("add-comm", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .add = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .add = .{ v1, v0 } } } })),
            Rewrite(Math, ConstantFold).init("mul-comm", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .mul = .{ v1, v0 } } } })),
            Rewrite(Math, ConstantFold).init("add-assoc", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v1, v2 } } }, .{ .enode = .{ .add = .{ v0, .fromIndex(3) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ .fromIndex(3), v2 } } } })),
            Rewrite(Math, ConstantFold).init("mul-assoc", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .mul = .{ v1, v2 } } }, .{ .enode = .{ .mul = .{ v0, .fromIndex(3) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .mul = .{ .fromIndex(3), v2 } } } })),
            Rewrite(Math, ConstantFold).init("dist-mul-add", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v1, v2 } } }, .{ .enode = .{ .mul = .{ v0, .fromIndex(3) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .mul = .{ v0, v2 } } }, .{ .enode = .{ .add = .{ .fromIndex(3), .fromIndex(4) } } } })),
            Rewrite(Math, ConstantFold).init("factor-mul-add", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .mul = .{ v0, v2 } } }, .{ .enode = .{ .add = .{ .fromIndex(3), .fromIndex(4) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v1, v2 } } }, .{ .enode = .{ .mul = .{ v0, .fromIndex(3) } } } })),
            Rewrite(Math, ConstantFold).init("mul-div-assoc", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .div = .{ .fromIndex(3), v2 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .div = .{ v1, v2 } } }, .{ .enode = .{ .mul = .{ v0, .fromIndex(3) } } } })),
            Rewrite(Math, ConstantFold).init("mul-two-shl", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 2 } }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .shl = .{ v0, v1 } } } })),
            Rewrite(Math, ConstantFold).init("mul-one", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})),
            Rewrite(Math, ConstantFold).init("add-zero", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .add = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})),
        };

        const runs: usize = 20;
        var total_ns: u64 = 0;
        var last_nodes: usize = 0;
        var last_classes: usize = 0;
        var last_cost: usize = 0;

        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var g = EGraph(Math, ConstantFold).init(gpa);
            defer g.deinit();

            const x = try g.add(.{ .sym = 1 });
            const y = try g.add(.{ .sym = 2 });
            const z = try g.add(.{ .sym = 3 });
            const a = try g.add(.{ .sym = 4 });
            const b = try g.add(.{ .sym = 5 });
            const c = try g.add(.{ .sym = 6 });
            const two = try g.add(.{ .num = 2 });

            const xd = try g.add(.{ .div = .{ try g.add(.{ .mul = .{ x, two } }), two } });
            const yd = try g.add(.{ .div = .{ try g.add(.{ .mul = .{ y, two } }), two } });
            const zd = try g.add(.{ .div = .{ try g.add(.{ .mul = .{ z, two } }), two } });
            const ab = try g.add(.{ .mul = .{ a, b } });
            const ac = try g.add(.{ .mul = .{ a, c } });
            const abc = try g.add(.{ .add = .{ ab, ac } });
            const root = try g.add(.{ .add = .{ try g.add(.{ .add = .{ xd, yd } }), try g.add(.{ .add = .{ zd, abc } }) } });

            const runner = Runner(Math, ConstantFold).init(.{
                .iter_limit = 8,
                .node_limit = 5_000,
                .scheduler = .{ .backoff = .{ .match_limit = 256, .ban_length = 2 } },
            });
            var rep = try runner.run(&g, &rules);
            defer rep.deinit(gpa);

            const ast = AstSize(Math){};
            var te = try TreeExtractor(Math, ConstantFold, AstSize(Math)).init(gpa, &g, &ast);
            defer te.deinit();
            var best = try te.extractBest(root);
            defer best.deinit(gpa);

            const t1 = Io.Clock.awake.now(io);
            total_ns += elapsedNs(t0, t1);
            last_nodes = rep.egraph_nodes;
            last_classes = rep.egraph_classes;
            last_cost = best.cost;
        }
        const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print("W1. Math Algebra Saturation + Extract:   {d:8.3} ms  (nodes={}, classes={}, cost={})\n", .{ avg_ms, last_nodes, last_classes, last_cost });

        // W1b: Identical SimpleScheduler (4 iters, no backoff variance) -> identical e-graph size!
        var total_ns_simple: u64 = 0;
        var s_nodes: usize = 0;
        var s_classes: usize = 0;
        var s_cost: usize = 0;
        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var g = EGraph(Math, ConstantFold).init(gpa);
            defer g.deinit();

            const x = try g.add(.{ .sym = 1 });
            const y = try g.add(.{ .sym = 2 });
            const z = try g.add(.{ .sym = 3 });
            const a = try g.add(.{ .sym = 4 });
            const b = try g.add(.{ .sym = 5 });
            const c = try g.add(.{ .sym = 6 });
            const two = try g.add(.{ .num = 2 });

            const xd = try g.add(.{ .div = .{ try g.add(.{ .mul = .{ x, two } }), two } });
            const yd = try g.add(.{ .div = .{ try g.add(.{ .mul = .{ y, two } }), two } });
            const zd = try g.add(.{ .div = .{ try g.add(.{ .mul = .{ z, two } }), two } });
            const ab = try g.add(.{ .mul = .{ a, b } });
            const ac = try g.add(.{ .mul = .{ a, c } });
            const abc = try g.add(.{ .add = .{ ab, ac } });
            const root = try g.add(.{ .add = .{ try g.add(.{ .add = .{ xd, yd } }), try g.add(.{ .add = .{ zd, abc } }) } });

            const runner = Runner(Math, ConstantFold).init(.{
                .iter_limit = 4,
                .node_limit = 50_000,
                .scheduler = .simple,
            });
            var rep = try runner.run(&g, &rules);
            defer rep.deinit(gpa);

            const ast = AstSize(Math){};
            var te = try TreeExtractor(Math, ConstantFold, AstSize(Math)).init(gpa, &g, &ast);
            defer te.deinit();
            var best = try te.extractBest(root);
            defer best.deinit(gpa);

            const t1 = Io.Clock.awake.now(io);
            total_ns_simple += elapsedNs(t0, t1);
            s_nodes = rep.egraph_nodes;
            s_classes = rep.egraph_classes;
            s_cost = best.cost;
        }
        const s_ms = @as(f64, @floatFromInt(total_ns_simple)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print("W1b.Math Algebra Simple (4 iters exact): {d:8.3} ms  (nodes={}, classes={}, cost={})\n", .{ s_ms, s_nodes, s_classes, s_cost });
    }

    // -------------------------------------------------------------------------
    // Workload 2: 12-Layer ML Transformer DAG Fusion + Tree & Shared DAG Extract
    // -------------------------------------------------------------------------
    {
        var pb_attn_l = PatternBuilder(TensorNode).init(gpa);
        defer pb_attn_l.deinit();
        const pq = try pb_attn_l.variable(0);
        const pk = try pb_attn_l.variable(1);
        const pv = try pb_attn_l.variable(2);
        const pkt = try pb_attn_l.node(TensorNode.make(.transpose, &.{pk}));
        const pqk = try pb_attn_l.node(TensorNode.make(.matmul, &.{ pq, pkt }));
        const psm = try pb_attn_l.node(TensorNode.make(.softmax, &.{pqk}));
        _ = try pb_attn_l.node(TensorNode.make(.matmul, &.{ psm, pv }));
        var attn_lhs = try pb_attn_l.buildOwned();
        defer attn_lhs.deinit(gpa);

        var pb_attn_r = PatternBuilder(TensorNode).init(gpa);
        defer pb_attn_r.deinit();
        const rq = try pb_attn_r.variable(0);
        const rk = try pb_attn_r.variable(1);
        const rv = try pb_attn_r.variable(2);
        _ = try pb_attn_r.node(TensorNode.make(.flash_attention, &.{ rq, rk, rv }));
        var attn_rhs = try pb_attn_r.buildOwned();
        defer attn_rhs.deinit(gpa);

        var pb_rl_l = PatternBuilder(TensorNode).init(gpa);
        defer pb_rl_l.deinit();
        const px = try pb_rl_l.variable(0);
        const pwn = try pb_rl_l.variable(1);
        const pwl = try pb_rl_l.variable(2);
        const pn = try pb_rl_l.node(TensorNode.make(.rms_norm, &.{ px, pwn }));
        _ = try pb_rl_l.node(TensorNode.make(.linear, &.{ pn, pwl }));
        var rl_lhs = try pb_rl_l.buildOwned();
        defer rl_lhs.deinit(gpa);

        var pb_rl_r = PatternBuilder(TensorNode).init(gpa);
        defer pb_rl_r.deinit();
        const rx = try pb_rl_r.variable(0);
        const rwn = try pb_rl_r.variable(1);
        const rwl = try pb_rl_r.variable(2);
        _ = try pb_rl_r.node(TensorNode.make(.fused_rms_linear, &.{ rx, rwn, rwl }));
        var rl_rhs = try pb_rl_r.buildOwned();
        defer rl_rhs.deinit(gpa);

        var pb_lbs_l = PatternBuilder(TensorNode).init(gpa);
        defer pb_lbs_l.deinit();
        const ph = try pb_lbs_l.variable(0);
        const pw2 = try pb_lbs_l.variable(1);
        const pb2 = try pb_lbs_l.variable(2);
        const pl2 = try pb_lbs_l.node(TensorNode.make(.linear, &.{ ph, pw2 }));
        const pba2 = try pb_lbs_l.node(TensorNode.make(.bias_add, &.{ pl2, pb2 }));
        _ = try pb_lbs_l.node(TensorNode.make(.silu, &.{pba2}));
        var lbs_lhs = try pb_lbs_l.buildOwned();
        defer lbs_lhs.deinit(gpa);

        var pb_lbs_r = PatternBuilder(TensorNode).init(gpa);
        defer pb_lbs_r.deinit();
        const rh = try pb_lbs_r.variable(0);
        const rw2 = try pb_lbs_r.variable(1);
        const rb2 = try pb_lbs_r.variable(2);
        _ = try pb_lbs_r.node(TensorNode.make(.fused_linear_bias_silu, &.{ rh, rw2, rb2 }));
        var lbs_rhs = try pb_lbs_r.buildOwned();
        defer lbs_rhs.deinit(gpa);

        const rules = [_]Rewrite(TensorNode, NoAnalysis){
            Rewrite(TensorNode, NoAnalysis).init("flash-attn", attn_lhs.asPattern(), attn_rhs.asPattern()),
            Rewrite(TensorNode, NoAnalysis).init("fused-rms-linear", rl_lhs.asPattern(), rl_rhs.asPattern()),
            Rewrite(TensorNode, NoAnalysis).init("fused-linear-bias-silu", lbs_lhs.asPattern(), lbs_rhs.asPattern()),
        };

        var measured = MeasuredCost(TensorNode).init(gpa, 100.0);
        defer measured.deinit();
        const cost_cb = struct {
            fn f(_: ?*anyopaque, node: *const TensorNode) f64 {
                return switch (node.op) {
                    .input => 0.0,
                    .rms_norm => 12.0,
                    .linear => 6.0,
                    .bias_add => 4.0,
                    .silu => 5.0,
                    .residual_add => 3.0,
                    .transpose => 4.0,
                    .matmul => 30.0,
                    .softmax => 14.0,
                    .mul => 2.0,
                    .fused_rms_linear => 15.0,
                    .fused_linear_bias_silu => 11.0,
                    .fused_rms_linear_bias_silu_res => 20.0,
                    .flash_attention => 35.0,
                };
            }
        };
        measured.setFallback(cost_cb.f, null);

        const runs: usize = 50;
        var tree_ns: u64 = 0;
        var dag_ns: u64 = 0;
        var opt_ns: u64 = 0;
        var last_nodes: usize = 0;
        var tree_cost: f64 = 0;
        var dag_cost: f64 = 0;
        var opt_cost: f64 = 0;
        var opt_exact: bool = false;
        var opt_pruned: usize = 0;

        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var g = EGraph(TensorNode, NoAnalysis).init(gpa);
            defer g.deinit();

            var h = try g.add(TensorNode.leaf(0));
            for (0..12) |layer| {
                const base: u16 = @intCast(layer * 10 + 1);
                const wn = try g.add(TensorNode.leaf(base + 0));
                const wg = try g.add(TensorNode.leaf(base + 1));
                const wu = try g.add(TensorNode.leaf(base + 2));
                const bg = try g.add(TensorNode.leaf(base + 3));
                const q = try g.add(TensorNode.leaf(base + 4));
                const k = try g.add(TensorNode.leaf(base + 5));
                const v = try g.add(TensorNode.leaf(base + 6));

                const norm = try g.add(TensorNode.make(.rms_norm, &.{ h, wn }));
                const gate_lin = try g.add(TensorNode.make(.linear, &.{ norm, wg }));
                const gate_bias = try g.add(TensorNode.make(.bias_add, &.{ gate_lin, bg }));
                const gate = try g.add(TensorNode.make(.silu, &.{gate_bias}));
                const up = try g.add(TensorNode.make(.linear, &.{ norm, wu }));
                const mlp = try g.add(TensorNode.make(.mul, &.{ gate, up }));

                const kt = try g.add(TensorNode.make(.transpose, &.{k}));
                const qk = try g.add(TensorNode.make(.matmul, &.{ q, kt }));
                const sm = try g.add(TensorNode.make(.softmax, &.{qk}));
                const attn = try g.add(TensorNode.make(.matmul, &.{ sm, v }));

                h = try g.add(TensorNode.make(.residual_add, &.{ attn, mlp }));
            }

            const runner = Runner(TensorNode, NoAnalysis).init(.{
                .iter_limit = 10,
                .node_limit = 5_000,
                .scheduler = .simple,
            });
            var rep = try runner.run(&g, &rules);
            defer rep.deinit(gpa);

            var te = try TreeExtractor(TensorNode, NoAnalysis, MeasuredCost(TensorNode)).init(gpa, &g, &measured);
            defer te.deinit();
            var tr = try te.extractBestCompact(h);
            defer tr.deinit(gpa);
            const t1 = Io.Clock.awake.now(io);

            const de = DagExtractor(TensorNode, NoAnalysis, MeasuredCost(TensorNode)).init(gpa, &g, &measured, .{
                .exact_state_budget = 0,
                .max_local_iters = 8,
            });
            var dr = try de.extract(h);
            defer dr.deinit(gpa);
            const t2 = Io.Clock.awake.now(io);

            const oe = eg.OptimalDagExtractor(TensorNode, NoAnalysis, MeasuredCost(TensorNode)).init(gpa, &g, &measured, .{});
            var or_res = try oe.extract(h);
            defer or_res.deinit(gpa);
            const t3 = Io.Clock.awake.now(io);

            tree_ns += elapsedNs(t0, t1);
            dag_ns += elapsedNs(t0, t1) + elapsedNs(t1, t2);
            opt_ns += elapsedNs(t0, t1) + elapsedNs(t2, t3);
            last_nodes = rep.egraph_nodes;
            tree_cost = tr.cost;
            dag_cost = dr.cost;
            opt_cost = or_res.cost;
            opt_exact = or_res.is_exact;
            opt_pruned = or_res.nodes_pruned;
        }
        const tree_ms = @as(f64, @floatFromInt(tree_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        const dag_ms = @as(f64, @floatFromInt(dag_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        const opt_ms = @as(f64, @floatFromInt(opt_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print("W2. 12-Layer ML Fusion + TreeExtract:    {d:8.3} ms  (nodes={}, tree_cost={d:.1})\n", .{ tree_ms, last_nodes, tree_cost });
        try out.print("W2b.12-Layer ML Fusion + DagExtract:     {d:8.3} ms  (nodes={}, dag_cost={d:.1})\n", .{ dag_ms, last_nodes, dag_cost });
        try out.print("W2c.12-Layer ML + OptimalDagExtractor:   {d:8.3} ms  (cost={d:.1}, exact={}, pruned={})\n", .{ opt_ms, opt_cost, opt_exact, opt_pruned });
    }

    // -------------------------------------------------------------------------
    // Workload 3: Large-Scale 20,000+ Node Physics SSA Saturation + Extraction
    // -------------------------------------------------------------------------
    {
        const v0: Id = .fromIndex(0);
        const v1: Id = .fromIndex(1);
        const rules = [_]Rewrite(Math, ConstantFold){
            Rewrite(Math, ConstantFold).init("add-zero", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .add = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})),
            Rewrite(Math, ConstantFold).init("mul-one", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})),
            Rewrite(Math, ConstantFold).init("sub-add-cancel", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .sub = .{ .fromIndex(2), v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})),
        };

        const runs: usize = 5;
        var total_ns: u64 = 0;
        var last_nodes: usize = 0;
        var last_classes: usize = 0;
        var last_cost: usize = 0;

        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var g = EGraph(Math, ConstantFold).init(gpa);
            defer g.deinit();

            const x = try g.add(.{ .sym = 1 });
            const zero = try g.add(.{ .num = 0 });
            const one = try g.add(.{ .num = 1 });
            var cur = x;
            for (0..5_000) |i| {
                const k = try g.add(.{ .num = @intCast((i & 15) + 1) });
                const t1 = try g.add(.{ .add = .{ cur, zero } });
                const t2 = try g.add(.{ .mul = .{ t1, one } });
                const t3 = try g.add(.{ .add = .{ t2, k } });
                cur = try g.add(.{ .sub = .{ t3, k } });
            }

            const runner = Runner(Math, ConstantFold).init(.{
                .iter_limit = 8,
                .node_limit = 100_000,
                .scheduler = .simple,
            });
            var rep = try runner.run(&g, &rules);
            defer rep.deinit(gpa);

            const ast = AstSize(Math){};
            var te = try TreeExtractor(Math, ConstantFold, AstSize(Math)).init(gpa, &g, &ast);
            defer te.deinit();
            var best = try te.extractBest(cur);
            defer best.deinit(gpa);

            const t1 = Io.Clock.awake.now(io);
            total_ns += elapsedNs(t0, t1);
            last_nodes = rep.egraph_nodes;
            last_classes = rep.egraph_classes;
            last_cost = best.cost;
        }
        const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print("W3. 20k-Node Physics SSA Saturate+Ext:   {d:8.3} ms  (nodes={}, classes={}, cost={})\n", .{ avg_ms, last_nodes, last_classes, last_cost });
    }

    // -------------------------------------------------------------------------
    // Workload 4a: Relational Cyclic Triangle Join (WCOJ Free-Join)
    // -------------------------------------------------------------------------
    {
        const runs: usize = 10;
        var total_ns: u64 = 0;
        var tri_count: usize = 0;

        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var db = rel.Database.init(gpa);
            defer db.deinit();

            const edge_tbl = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
            const n_verts: rel.Value = 250;
            for (0..n_verts) |u_us| {
                const u: rel.Value = @intCast(u_us);
                for (1..19) |k_us| {
                    const k: rel.Value = @intCast(k_us);
                    const v: rel.Value = (u + k * 7 + (u * 3) % 11) % n_verts;
                    if (v != u) {
                        _ = try db.insert(edge_tbl, &.{ u, v });
                    }
                }
            }

            const Counter = struct {
                cnt: usize = 0,
                fn cb(self: *@This(), _: []const rel.Value) Allocator.Error!void {
                    self.cnt += 1;
                }
            };
            var c = Counter{};
            try db.queryFreeJoin(.{
                .atoms = &.{
                    .{ .table = edge_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                    .{ .table = edge_tbl, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                    .{ .table = edge_tbl, .terms = &.{ .{ .variable = 2 }, .{ .variable = 0 } } },
                },
                .filters = &.{
                    .{ .op = .lt, .lhs_var = 0, .rhs_var = 1 },
                    .{ .op = .lt, .lhs_var = 1, .rhs_var = 2 },
                },
            }, &c, Counter.cb);
            const t1 = Io.Clock.awake.now(io);
            total_ns += elapsedNs(t0, t1);
            tri_count = c.cnt;
        }
        const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print("W4a.Relational Cyclic Triangle WCOJ:     {d:8.3} ms  (triangles={})\n", .{ avg_ms, tri_count });
    }

    // -------------------------------------------------------------------------
    // Workload 4b: Relational Semi-Naive Transitive Closure (100-node cyclic graph)
    // -------------------------------------------------------------------------
    {
        const runs: usize = 10;
        var total_ns: u64 = 0;
        var path_rows: usize = 0;
        var iters: usize = 0;

        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var db = rel.Database.init(gpa);
            defer db.deinit();

            const edge_tbl = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
            const path_tbl = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });

            const n_verts: rel.Value = 100;
            for (0..n_verts) |u_us| {
                const u: rel.Value = @intCast(u_us);
                const targets = [_]rel.Value{ (u + 1) % n_verts, (u + 7) % n_verts, (u + 19) % n_verts };
                for (targets) |v| {
                    _ = try db.insert(edge_tbl, &.{ u, v });
                    _ = try db.insert(path_tbl, &.{ u, v });
                }
            }

            const rules = [_]rel.RelationalRule{
                .{
                    .name = "tc-step",
                    .query = .{
                        .atoms = &.{
                            .{ .table = path_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                            .{ .table = edge_tbl, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                        },
                    },
                    .actions = &.{
                        .{ .insert = .{ .table = path_tbl, .args = &.{ .{ .variable = 0 }, .{ .variable = 2 } } } },
                    },
                },
            };

            const stats = try db.runRules(&rules, 50);
            const t1 = Io.Clock.awake.now(io);
            total_ns += elapsedNs(t0, t1);
            path_rows = db.getTable(path_tbl).rowCount();
            iters = stats.iterations;
        }
        const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print("W4b.Relational Semi-Naive TransClosure:  {d:8.3} ms  (paths={}, iters={})\n", .{ avg_ms, path_rows, iters });
    }

    // -------------------------------------------------------------------------
    // Workload 4c: Deep Relational Congruence Closure (5,000-deep cascade)
    // -------------------------------------------------------------------------
    {
        const runs: usize = 10;
        var total_ns: u64 = 0;
        var rem_rows: usize = 0;

        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var db = rel.Database.init(gpa);
            defer db.deinit();

            const add_tbl = try db.addTable(.{
                .name = "Add",
                .arity = 3,
                .n_keys = 2,
                .eq_sort_mask = 0b111,
                .merge = .union_val,
            });

            const a0 = try db.makeId();
            const b0 = try db.makeId();
            const c = try db.makeId();
            var cur_a = a0;
            var cur_b = b0;
            for (0..5_000) |_| {
                const na = try db.makeId();
                const nb = try db.makeId();
                _ = try db.insert(add_tbl, &.{ cur_a, c, na });
                _ = try db.insert(add_tbl, &.{ cur_b, c, nb });
                cur_a = na;
                cur_b = nb;
            }
            _ = try db.union_(a0, b0);
            _ = try db.rebuild();
            std.debug.assert(db.find(cur_a) == db.find(cur_b));
            const t1 = Io.Clock.awake.now(io);
            total_ns += elapsedNs(t0, t1);
            rem_rows = db.getTable(add_tbl).rowCount();
        }
        const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print("W4c.Relational Congruence (5k cascade):  {d:8.3} ms  (live_rows={})\n", .{ avg_ms, rem_rows });
    }

    // -------------------------------------------------------------------------
    // Microbench parity: M1 (10k add + hashcons) & M2 (2k congruence chain)
    // -------------------------------------------------------------------------
    {
        const iters: usize = 20;
        var total_ns: u64 = 0;
        for (0..iters) |_| {
            var g = EGraph(Math, NoAnalysis).init(gpa);
            defer g.deinit();
            const t0 = Io.Clock.awake.now(io);
            var prev = try g.add(.{ .num = 0 });
            for (1..10_000) |i| {
                const s = try g.add(.{ .num = @intCast(i & 0xFF) });
                prev = try g.add(.{ .add = .{ prev, s } });
            }
            total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            std.mem.doNotOptimizeAway(prev);
        }
        const avg_us = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(iters)) / 1e3;
        try out.print("M1. add + hashcons (10k nodes):          {d:8.2} us  ({d:6.1} ns/node)\n", .{ avg_us, avg_us * 1000.0 / 10_000.0 });
    }
    {
        const iters: usize = 50;
        var total_ns: u64 = 0;
        for (0..iters) |_| {
            var g = EGraph(Math, NoAnalysis).init(gpa);
            defer g.deinit();
            var a = try g.add(.{ .num = 1 });
            var b = try g.add(.{ .num = 2 });
            const c = try g.add(.{ .num = 3 });
            const a0 = a;
            const b0 = b;
            for (0..2_000) |_| {
                a = try g.add(.{ .add = .{ a, c } });
                b = try g.add(.{ .add = .{ b, c } });
            }
            const t0 = Io.Clock.awake.now(io);
            _ = try g.union_(a0, b0);
            _ = try g.rebuild();
            total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            std.mem.doNotOptimizeAway(g.find(a));
        }
        const avg_us = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(iters)) / 1e3;
        try out.print("M2. union + rebuild (2k chain):          {d:8.2} us  ({d:6.1} ns/merge)\n", .{ avg_us, avg_us * 1000.0 / 2_000.0 });
    }

    try out.print("Peak RSS (Serial Suite): {} KB\n", .{peakRssKb()});

    // -------------------------------------------------------------------------
    // G3 Multi-Threaded Scaling Suite (1T vs 4T vs 8T — 100% Deterministic!)
    // -------------------------------------------------------------------------
    try out.print("\n--- G3 Multi-Threaded Parallel Scaling (1T vs 4T vs 8T) ---\n", .{});

    // P1: W3 20k-Node Physics SSA Parallel Runner Search (1T vs 4T vs 8T)
    {
        const v0: Id = .fromIndex(0);
        const v1: Id = .fromIndex(1);
        const rules = [_]Rewrite(Math, ConstantFold){
            Rewrite(Math, ConstantFold).init(
                "add-zero",
                Pattern(Math).fromSlice(&.{
                    .{ .variable = .fromIndex(0) },
                    .{ .enode = .{ .num = 0 } },
                    .{ .enode = .{ .add = .{ v0, .fromIndex(1) } } },
                }),
                Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
            ),
            Rewrite(Math, ConstantFold).init(
                "mul-one",
                Pattern(Math).fromSlice(&.{
                    .{ .variable = .fromIndex(0) },
                    .{ .enode = .{ .num = 1 } },
                    .{ .enode = .{ .mul = .{ v0, .fromIndex(1) } } },
                }),
                Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
            ),
            Rewrite(Math, ConstantFold).init(
                "sub-add-cancel",
                Pattern(Math).fromSlice(&.{
                    .{ .variable = .fromIndex(0) },
                    .{ .variable = .fromIndex(1) },
                    .{ .enode = .{ .add = .{ v0, v1 } } },
                    .{ .enode = .{ .sub = .{ .fromIndex(2), v1 } } },
                }),
                Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
            ),
            Rewrite(Math, ConstantFold).init(
                "mul-zero",
                Pattern(Math).fromSlice(&.{
                    .{ .variable = .fromIndex(0) },
                    .{ .enode = .{ .num = 0 } },
                    .{ .enode = .{ .mul = .{ v0, .fromIndex(1) } } },
                }),
                Pattern(Math).fromSlice(&.{.{ .enode = .{ .num = 0 } }}),
            ),
        };

        for ([_]usize{ 1, 4, 8 }) |nt| {
            var pool: ?*eg.parallel.ParallelPool = null;
            if (nt > 1) pool = try eg.parallel.ParallelPool.init(gpa, nt);
            defer if (pool) |p| p.deinit();

            const runs: usize = 3;
            var total_ns: u64 = 0;
            var last_nodes: usize = 0;
            for (0..runs) |_| {
                var g = EGraph(Math, ConstantFold).init(gpa);
                defer g.deinit();
                const x = try g.add(.{ .sym = 'x' });
                const zero = try g.add(.{ .num = 0 });
                const one = try g.add(.{ .num = 1 });
                var cur = x;
                for (0..5_000) |i| {
                    const k = try g.add(.{ .num = @intCast((i & 15) + 1) });
                    const t1 = try g.add(.{ .add = .{ cur, zero } });
                    const t2 = try g.add(.{ .mul = .{ t1, one } });
                    const t3 = try g.add(.{ .add = .{ t2, k } });
                    cur = try g.add(.{ .sub = .{ t3, k } });
                }

                const t0 = Io.Clock.awake.now(io);
                const runner = Runner(Math, ConstantFold).init(.{
                    .iter_limit = 8,
                    .node_limit = 100_000,
                    .scheduler = .simple,
                    .num_threads = nt,
                });
                var rep = try runner.runWithPool(&g, &rules, pool);
                defer rep.deinit(gpa);
                total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
                last_nodes = rep.egraph_nodes;
            }
            const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
            try out.print("P1. W3 20k Physics SSA Saturate ({}T):    {d:8.3} ms  (nodes={})\n", .{ nt, avg_ms, last_nodes });
        }
    }

    // P1b: Deep Multi-Rule E-Machine Search + Saturation (10 rules on rich saturated e-graph, 1T vs 4T vs 8T)
    {
        const v0: Id = .fromIndex(0);
        const v1: Id = .fromIndex(1);
        const v2: Id = .fromIndex(2);
        const v3: Id = .fromIndex(3);
        const seed_rules = [_]Rewrite(Math, ConstantFold){
            Rewrite(Math, ConstantFold).init("add-comm", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .add = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .add = .{ v1, v0 } } } })),
            Rewrite(Math, ConstantFold).init("mul-comm", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .mul = .{ v1, v0 } } } })),
            Rewrite(Math, ConstantFold).init("add-assoc", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v1, v2 } } }, .{ .enode = .{ .add = .{ v0, .fromIndex(3) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ .fromIndex(3), v2 } } } })),
            Rewrite(Math, ConstantFold).init("mul-assoc", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .mul = .{ v1, v2 } } }, .{ .enode = .{ .mul = .{ v0, .fromIndex(3) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .mul = .{ .fromIndex(3), v2 } } } })),
        };
        // Deep 3-level & non-linear patterns (search-dominated, realistic compiler fusion/CSE ruleset!)
        const deep_rules = [_]Rewrite(Math, ConstantFold){
            // ((?a + ?b) * ?c) + ((?a + ?b) * ?d) -> (?a + ?b) * (?c + ?d)
            Rewrite(Math, ConstantFold).init("deep-factor-1", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .variable = .fromIndex(3) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .mul = .{ .fromIndex(4), v2 } } }, .{ .enode = .{ .mul = .{ .fromIndex(4), v3 } } }, .{ .enode = .{ .add = .{ .fromIndex(5), .fromIndex(6) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .variable = .fromIndex(3) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ v2, v3 } } }, .{ .enode = .{ .mul = .{ .fromIndex(4), .fromIndex(5) } } } })),
            // ((?a * ?b) + ?c) * ?d -> ((?a * ?b) * ?d) + (?c * ?d) (guarded by non-linear var ?a == ?d)
            Rewrite(Math, ConstantFold).init("deep-dist-nl", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ .fromIndex(3), v2 } } }, .{ .enode = .{ .mul = .{ .fromIndex(4), v0 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .mul = .{ .fromIndex(3), v0 } } }, .{ .enode = .{ .mul = .{ v2, v0 } } }, .{ .enode = .{ .add = .{ .fromIndex(4), .fromIndex(5) } } } })),
            // ((?a + ?b) + ?c) - ?c -> ?a + ?b
            Rewrite(Math, ConstantFold).init("deep-sub-cancel", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ .fromIndex(3), v2 } } }, .{ .enode = .{ .sub = .{ .fromIndex(4), v2 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .add = .{ v0, v1 } } } })),
            // ((?a * ?b) * ?c) / ?c -> ?a * ?b
            Rewrite(Math, ConstantFold).init("deep-div-cancel", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .mul = .{ .fromIndex(3), v2 } } }, .{ .enode = .{ .div = .{ .fromIndex(4), v2 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .mul = .{ v0, v1 } } } })),
            // (?a * ?b) + (?a * ?b) -> (?a * ?b) << 1
            Rewrite(Math, ConstantFold).init("deep-double-mul", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ .fromIndex(2), .fromIndex(2) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .shl = .{ .fromIndex(3), .fromIndex(2) } } } })),
            // (?a + ?b) * (?c + ?d) where ?a == ?c
            Rewrite(Math, ConstantFold).init("deep-poly-1", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ v0, v2 } } }, .{ .enode = .{ .mul = .{ .fromIndex(3), .fromIndex(4) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ v0, v2 } } }, .{ .enode = .{ .mul = .{ .fromIndex(4), .fromIndex(3) } } } })),
            // ((?a + ?b) + (?b + ?c)) -> (?a + ?c) + (?b << 1)
            Rewrite(Math, ConstantFold).init("deep-mid-dbl", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ v1, v2 } } }, .{ .enode = .{ .add = .{ .fromIndex(3), .fromIndex(4) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .add = .{ v0, v2 } } }, .{ .enode = .{ .shl = .{ v1, .fromIndex(3) } } }, .{ .enode = .{ .add = .{ .fromIndex(4), .fromIndex(5) } } } })),
            // ((?a * ?b) + (?c * ?d)) where ?b == ?d
            Rewrite(Math, ConstantFold).init("deep-factor-r", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .mul = .{ v2, v1 } } }, .{ .enode = .{ .add = .{ .fromIndex(3), .fromIndex(4) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v0, v2 } } }, .{ .enode = .{ .mul = .{ .fromIndex(3), v1 } } } })),
        };

        for ([_]usize{ 1, 4, 8 }) |nt| {
            var pool: ?*eg.parallel.ParallelPool = null;
            if (nt > 1) pool = try eg.parallel.ParallelPool.init(gpa, nt);
            defer if (pool) |p| p.deinit();

            const runs: usize = 3;
            var total_ns: u64 = 0;
            var last_nodes: usize = 0;
            var last_matches: usize = 0;
            for (0..runs) |_| {
                var g = EGraph(Math, ConstantFold).init(gpa);
                defer g.deinit();
                const x = try g.add(.{ .sym = 'x' });
                const y = try g.add(.{ .sym = 'y' });
                const z = try g.add(.{ .sym = 'z' });
                for (0..180) |i| {
                    const k = try g.add(.{ .num = @intCast(i + 3) });
                    const a = try g.add(.{ .add = .{ x, k } });
                    const b = try g.add(.{ .add = .{ a, y } });
                    const c = try g.add(.{ .mul = .{ b, z } });
                    const d = try g.add(.{ .mul = .{ c, x } });
                    _ = try g.add(.{ .add = .{ d, c } });
                }
                // Pre-saturate with AC rules to create a rich multi-node e-graph (realistic compiler state!)
                var seed_rep = try Runner(Math, ConstantFold).init(.{
                    .iter_limit = 3,
                    .node_limit = 40_000,
                    .scheduler = .simple,
                }).run(&g, &seed_rules);
                seed_rep.deinit(gpa);

                const t0 = Io.Clock.awake.now(io);
                const runner = Runner(Math, ConstantFold).init(.{
                    .iter_limit = 1,
                    .node_limit = 100_000,
                    .scheduler = .simple,
                    .num_threads = nt,
                });
                var rep = try runner.runWithPool(&g, &deep_rules, pool);
                defer rep.deinit(gpa);
                total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
                last_nodes = rep.egraph_nodes;
                last_matches = rep.total_matches;
            }
            const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
            try out.print("P1b.Deep 8-Rule E-Machine Sat ({}T):      {d:8.3} ms  (nodes={}, matches={})\n", .{ nt, avg_ms, last_nodes, last_matches });
        }
    }

    // P2: W4a Cyclic Triangle WCOJ Parallel FreeJoin (250-vertex + 800-vertex XL, 1T vs 4T vs 8T)
    {
        var db = rel.Database.init(gpa);
        defer db.deinit();
        const edge_tbl = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
        const n_verts: rel.Value = 800;
        for (0..n_verts) |u_us| {
            const u: rel.Value = @intCast(u_us);
            for (1..41) |k_us| {
                const k: rel.Value = @intCast(k_us);
                const v: rel.Value = (u + k * 13 + (u * 7) % 19) % n_verts;
                if (v != u) _ = try db.insert(edge_tbl, &.{ u, v });
            }
        }
        const tri_q = rel.Query{
            .atoms = &.{
                .{ .table = edge_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = edge_tbl, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                .{ .table = edge_tbl, .terms = &.{ .{ .variable = 2 }, .{ .variable = 0 } } },
            },
            .filters = &.{
                .{ .op = .lt, .lhs_var = 0, .rhs_var = 1 },
                .{ .op = .lt, .lhs_var = 1, .rhs_var = 2 },
            },
        };
        const Counter = struct {
            cnt: usize = 0,
            fn cb(self: *@This(), _: []const rel.Value) Allocator.Error!void {
                self.cnt += 1;
            }
        };

        for ([_]usize{ 1, 4, 8 }) |nt| {
            const runs: usize = 5;
            var total_ns: u64 = 0;
            var tri_count: usize = 0;
            for (0..runs) |_| {
                var c = Counter{};
                const t0 = Io.Clock.awake.now(io);
                try db.queryFreeJoinParallel(tri_q, nt, &c, Counter.cb);
                total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
                tri_count = c.cnt;
            }
            const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
            try out.print("P2. W4a-XL 800v Triangle FreeJoin ({}T):  {d:8.3} ms  (triangles={})\n", .{ nt, avg_ms, tri_count });
        }
    }

    // P3: W4b Semi-Naive Transitive Closure Parallel (150-node cyclic graph, 1T vs 4T vs 8T)
    {
        for ([_]usize{ 1, 4, 8 }) |nt| {
            const runs: usize = 3;
            var total_ns: u64 = 0;
            var path_rows: usize = 0;
            for (0..runs) |_| {
                const t0 = Io.Clock.awake.now(io);
                var db = rel.Database.init(gpa);
                defer db.deinit();
                const edge_tbl = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
                const path_tbl = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });
                const n_verts: rel.Value = 150;
                for (0..n_verts) |u_us| {
                    const u: rel.Value = @intCast(u_us);
                    for ([_]rel.Value{ (u + 1) % n_verts, (u + 7) % n_verts, (u + 19) % n_verts }) |v| {
                        _ = try db.insert(edge_tbl, &.{ u, v });
                        _ = try db.insert(path_tbl, &.{ u, v });
                    }
                }
                const rules = [_]rel.RelationalRule{
                    .{
                        .name = "tc-step",
                        .query = .{
                            .atoms = &.{
                                .{ .table = path_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                                .{ .table = edge_tbl, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                            },
                        },
                        .actions = &.{
                            .{ .insert = .{ .table = path_tbl, .args = &.{ .{ .variable = 0 }, .{ .variable = 2 } } } },
                        },
                    },
                };
                _ = try db.runRulesParallel(&rules, 50, nt);
                total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
                path_rows = db.getTable(path_tbl).rowCount();
            }
            const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
            try out.print("P3. W4b-XL 150v TransClosure ({}T):       {d:8.3} ms  (paths={})\n", .{ nt, avg_ms, path_rows });
        }
    }

    try out.print("Peak RSS (After XL Parallel): {} KB\n", .{peakRssKb()});

    // =========================================================================
    // G6 Benchmarks: Naive vs Semi-Naive, Colored E-Graphs & Multi-Root Exact DAG
    // =========================================================================
    try out.print("\n--- G6 Semi-Naive vs Naive, Colored E-Graphs & Multi-Root Exact DAG ---\n", .{});

    // G6a: Deep 10-Iteration Algebraic/SSA Cascade (3,000-node IR) — Naive vs Semi-Naive
    {
        const v0: Id = .fromIndex(0);
        const v1: Id = .fromIndex(1);
        const v2: Id = .fromIndex(2);
        const rules = [_]Rewrite(Math, ConstantFold){
            // Peeling cascade: ((?a + 0) * 1) -> ?a, (?a - ?a) -> 0, (?a + 10) -> (?a + 9) + 1 ...
            Rewrite(Math, ConstantFold).init("add-zero", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .add = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})),
            Rewrite(Math, ConstantFold).init("mul-one", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})),
            Rewrite(Math, ConstantFold).init("sub-self", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .sub = .{ v0, v0 } } } }), Pattern(Math).fromSlice(&.{.{ .enode = .{ .num = 0 } }})),
            Rewrite(Math, ConstantFold).init("div-self", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .div = .{ v0, v0 } } } }), Pattern(Math).fromSlice(&.{.{ .enode = .{ .num = 1 } }})),
            Rewrite(Math, ConstantFold).init("add-assoc", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v1, v2 } } }, .{ .enode = .{ .add = .{ v0, .fromIndex(3) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ .fromIndex(3), v2 } } } })),
            Rewrite(Math, ConstantFold).init("sub-add-cancel", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .sub = .{ .fromIndex(2), v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})),
            Rewrite(Math, ConstantFold).init("mul-two-shl", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 2 } }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .shl = .{ v0, v1 } } } })),
            Rewrite(Math, ConstantFold).init("mul-zero", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .enode = .{ .num = 0 } }})),
        };

        var naive_ms: f64 = 0;
        var semi_ms: f64 = 0;
        var naive_matches: usize = 0;
        var semi_matches: usize = 0;
        var last_iters: usize = 0;
        for ([_]bool{ false, true }) |semi| {
            const runs: usize = 5;
            var total_ns: u64 = 0;
            var last_matches: usize = 0;
            for (0..runs) |_| {
                var g = EGraph(Math, ConstantFold).init(gpa);
                defer g.deinit();
                const x = try g.add(.{ .sym = 'x' });
                const sy = try g.add(.{ .sym = 'y' });
                const sz = try g.add(.{ .sym = 'z' });
                // 3,000-node static background IR (e.g. unrelated basic blocks in a compiler module)
                for (0..1_500) |j| {
                    const k = try g.add(.{ .num = @intCast(j + 50) });
                    const a = try g.add(.{ .add = .{ sy, k } });
                    _ = try g.add(.{ .mul = .{ a, sz } });
                }
                // 10-iteration strictly sequential peeling cascade:
                // div(sub(cur, cur) + x, x) -> div(0 + x, x) -> div(x, x) -> 1 -> mul(next, 1) -> next!
                var cur = x;
                for (0..12) |i| {
                    const k = try g.add(.{ .num = @intCast(i + 3) });
                    const z_expr = try g.add(.{ .sub = .{ cur, cur } }); // -> 0 (iter k)
                    const add_z = try g.add(.{ .add = .{ x, z_expr } }); // -> x (iter k+1)
                    const one_e = try g.add(.{ .div = .{ add_z, x } }); // -> 1 (iter k+2)
                    const next_v = try g.add(.{ .add = .{ sy, k } });
                    cur = try g.add(.{ .mul = .{ next_v, one_e } }); // -> next_v (iter k+3)
                }

                const t0 = Io.Clock.awake.now(io);
                var rep = try Runner(Math, ConstantFold).init(.{
                    .iter_limit = 16,
                    .node_limit = 50_000,
                    .scheduler = .simple,
                    .semi_naive = semi,
                }).run(&g, &rules);
                defer rep.deinit(gpa);
                total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
                last_matches = rep.total_matches;
                last_iters = rep.iterations;
            }
            const ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
            if (semi) {
                semi_ms = ms;
                semi_matches = last_matches;
            } else {
                naive_ms = ms;
                naive_matches = last_matches;
            }
        }
        try out.print("G6a.Algebra E-Machine Naive vs SemiNaive: {d:8.3} ms vs {d:8.3} ms  ({d:.2}x, iters={}, matches {} -> {})\n", .{
            naive_ms, semi_ms, naive_ms / semi_ms, last_iters, naive_matches, semi_matches,
        });
    }

    // G6b: 16-Layer ML Transformer Fusion Saturation — Naive vs Semi-Naive
    {
        var pb_attn_l = PatternBuilder(TensorNode).init(gpa);
        defer pb_attn_l.deinit();
        const pq = try pb_attn_l.variable(0);
        const pk = try pb_attn_l.variable(1);
        const pv = try pb_attn_l.variable(2);
        const pkt = try pb_attn_l.node(TensorNode.make(.transpose, &.{pk}));
        const pqk = try pb_attn_l.node(TensorNode.make(.matmul, &.{ pq, pkt }));
        const psm = try pb_attn_l.node(TensorNode.make(.softmax, &.{pqk}));
        _ = try pb_attn_l.node(TensorNode.make(.matmul, &.{ psm, pv }));
        var attn_lhs = try pb_attn_l.buildOwned();
        defer attn_lhs.deinit(gpa);

        var pb_attn_r = PatternBuilder(TensorNode).init(gpa);
        defer pb_attn_r.deinit();
        const rq = try pb_attn_r.variable(0);
        const rk = try pb_attn_r.variable(1);
        const rv = try pb_attn_r.variable(2);
        _ = try pb_attn_r.node(TensorNode.make(.flash_attention, &.{ rq, rk, rv }));
        var attn_rhs = try pb_attn_r.buildOwned();
        defer attn_rhs.deinit(gpa);

        var pb_rl_l = PatternBuilder(TensorNode).init(gpa);
        defer pb_rl_l.deinit();
        const px = try pb_rl_l.variable(0);
        const pwn = try pb_rl_l.variable(1);
        const pwl = try pb_rl_l.variable(2);
        const pn = try pb_rl_l.node(TensorNode.make(.rms_norm, &.{ px, pwn }));
        _ = try pb_rl_l.node(TensorNode.make(.linear, &.{ pn, pwl }));
        var rl_lhs = try pb_rl_l.buildOwned();
        defer rl_lhs.deinit(gpa);

        var pb_rl_r = PatternBuilder(TensorNode).init(gpa);
        defer pb_rl_r.deinit();
        const rx = try pb_rl_r.variable(0);
        const rwn = try pb_rl_r.variable(1);
        const rwl = try pb_rl_r.variable(2);
        _ = try pb_rl_r.node(TensorNode.make(.fused_rms_linear, &.{ rx, rwn, rwl }));
        var rl_rhs = try pb_rl_r.buildOwned();
        defer rl_rhs.deinit(gpa);

        var pb_lbs_l = PatternBuilder(TensorNode).init(gpa);
        defer pb_lbs_l.deinit();
        const ph = try pb_lbs_l.variable(0);
        const pw2 = try pb_lbs_l.variable(1);
        const pb2 = try pb_lbs_l.variable(2);
        const pl2 = try pb_lbs_l.node(TensorNode.make(.linear, &.{ ph, pw2 }));
        const pba2 = try pb_lbs_l.node(TensorNode.make(.bias_add, &.{ pl2, pb2 }));
        _ = try pb_lbs_l.node(TensorNode.make(.silu, &.{pba2}));
        var lbs_lhs = try pb_lbs_l.buildOwned();
        defer lbs_lhs.deinit(gpa);

        var pb_lbs_r = PatternBuilder(TensorNode).init(gpa);
        defer pb_lbs_r.deinit();
        const rh = try pb_lbs_r.variable(0);
        const rw2 = try pb_lbs_r.variable(1);
        const rb2 = try pb_lbs_r.variable(2);
        _ = try pb_lbs_r.node(TensorNode.make(.fused_linear_bias_silu, &.{ rh, rw2, rb2 }));
        var lbs_rhs = try pb_lbs_r.buildOwned();
        defer lbs_rhs.deinit(gpa);

        const rules = [_]Rewrite(TensorNode, NoAnalysis){
            Rewrite(TensorNode, NoAnalysis).init("flash-attn", attn_lhs.asPattern(), attn_rhs.asPattern()),
            Rewrite(TensorNode, NoAnalysis).init("fused-rms-linear", rl_lhs.asPattern(), rl_rhs.asPattern()),
            Rewrite(TensorNode, NoAnalysis).init("fused-linear-bias-silu", lbs_lhs.asPattern(), lbs_rhs.asPattern()),
        };

        var naive_ms: f64 = 0;
        var semi_ms: f64 = 0;
        for ([_]bool{ false, true }) |semi| {
            const runs: usize = 30;
            var total_ns: u64 = 0;
            for (0..runs) |_| {
                var g = EGraph(TensorNode, NoAnalysis).init(gpa);
                defer g.deinit();
                var h = try g.add(TensorNode.leaf(0));
                for (0..16) |layer| {
                    const base: u16 = @intCast(layer * 10 + 1);
                    const wn = try g.add(TensorNode.leaf(base + 0));
                    const wg = try g.add(TensorNode.leaf(base + 1));
                    const wu = try g.add(TensorNode.leaf(base + 2));
                    const bg = try g.add(TensorNode.leaf(base + 3));
                    const q = try g.add(TensorNode.leaf(base + 4));
                    const k = try g.add(TensorNode.leaf(base + 5));
                    const v = try g.add(TensorNode.leaf(base + 6));
                    const norm = try g.add(TensorNode.make(.rms_norm, &.{ h, wn }));
                    const gate_lin = try g.add(TensorNode.make(.linear, &.{ norm, wg }));
                    const gate_bias = try g.add(TensorNode.make(.bias_add, &.{ gate_lin, bg }));
                    const gate = try g.add(TensorNode.make(.silu, &.{gate_bias}));
                    const up = try g.add(TensorNode.make(.linear, &.{ norm, wu }));
                    const mlp = try g.add(TensorNode.make(.mul, &.{ gate, up }));
                    const kt = try g.add(TensorNode.make(.transpose, &.{k}));
                    const qk = try g.add(TensorNode.make(.matmul, &.{ q, kt }));
                    const sm = try g.add(TensorNode.make(.softmax, &.{qk}));
                    const attn = try g.add(TensorNode.make(.matmul, &.{ sm, v }));
                    h = try g.add(TensorNode.make(.residual_add, &.{ attn, mlp }));
                }
                const t0 = Io.Clock.awake.now(io);
                var rep = try Runner(TensorNode, NoAnalysis).init(.{
                    .iter_limit = 10,
                    .node_limit = 10_000,
                    .scheduler = .simple,
                    .semi_naive = semi,
                }).run(&g, &rules);
                defer rep.deinit(gpa);
                total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            }
            const ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
            if (semi) semi_ms = ms else naive_ms = ms;
        }
        try out.print("G6b.16L ML Fusion Naive vs SemiNaive:     {d:8.3} ms vs {d:8.3} ms  ({d:.2}x)\n", .{
            naive_ms, semi_ms, naive_ms / semi_ms,
        });
    }

    // G6c: Relational W4b Transitive Closure (100v, 11 iters) — Naive vs Semi-Naive + TrieCache!
    {
        var naive_ms: f64 = 0;
        var semi_ms: f64 = 0;
        var naive_matches: usize = 0;
        var semi_matches: usize = 0;
        var cache_hits: usize = 0;

        for ([_]bool{ false, true }) |semi| {
            const runs: usize = 5;
            var total_ns: u64 = 0;
            var last_m: usize = 0;
            var last_hits: usize = 0;
            for (0..runs) |_| {
                const t0 = Io.Clock.awake.now(io);
                var db = rel.Database.init(gpa);
                defer db.deinit();
                const edge_tbl = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
                const path_tbl = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });
                const n_verts: rel.Value = 100;
                for (0..n_verts) |u_us| {
                    const u: rel.Value = @intCast(u_us);
                    for ([_]rel.Value{ (u + 1) % n_verts, (u + 7) % n_verts, (u + 13) % n_verts }) |v| {
                        _ = try db.insert(edge_tbl, &.{ u, v });
                        _ = try db.insert(path_tbl, &.{ u, v });
                    }
                }
                const rules = [_]rel.RelationalRule{.{
                    .name = "tc-step",
                    .query = .{ .atoms = &.{
                        .{ .table = path_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                        .{ .table = edge_tbl, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                    } },
                    .actions = &.{.{ .insert = .{ .table = path_tbl, .args = &.{ .{ .variable = 0 }, .{ .variable = 2 } } } }},
                }};
                const st = if (semi) try db.runRules(&rules, 50) else try db.runRulesNaive(&rules, 50);
                total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
                last_m = st.total_matches;
                last_hits = db.trie_cache.hits;
            }
            const ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
            if (semi) {
                semi_ms = ms;
                semi_matches = last_m;
                cache_hits = last_hits;
            } else {
                naive_ms = ms;
                naive_matches = last_m;
            }
        }
        try out.print("G6c.W4b Datalog TC Naive vs SemiNaive:    {d:8.3} ms vs {d:8.3} ms  ({d:.2}x, matches {} -> {}, cache_hits={})\n", .{
            naive_ms, semi_ms, naive_ms / semi_ms, naive_matches, semi_matches, cache_hits,
        });
    }

    // G6d: ColoredEGraph (4 Scoped Assumption Branches + Guarded Rewrites + Scoped Extraction)
    {
        const v0: Id = .fromIndex(0);
        const v1: Id = .fromIndex(1);
        const guarded_rules = [_]eg.ColoredEGraph(Math, NoAnalysis).GuardedRule{
            .{ .rule = Rewrite(Math, NoAnalysis).init("mul-zero", Pattern(Math).fromSlice(&.{ .{ .enode = .{ .num = 0 } }, .{ .variable = .fromIndex(0) }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .enode = .{ .num = 0 } }})) },
            .{ .rule = Rewrite(Math, NoAnalysis).init("mul-one", Pattern(Math).fromSlice(&.{ .{ .enode = .{ .num = 1 } }, .{ .variable = .fromIndex(0) }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})) },
            .{ .rule = Rewrite(Math, NoAnalysis).init("add-zero", Pattern(Math).fromSlice(&.{ .{ .enode = .{ .num = 0 } }, .{ .variable = .fromIndex(0) }, .{ .enode = .{ .add = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})) },
        };
        const runs: usize = 50;
        var total_ns: u64 = 0;
        const ast = AstSize(Math){};
        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var base = EGraph(Math, NoAnalysis).init(gpa);
            defer base.deinit();
            const x = try base.add(.{ .sym = 'x' });
            const y = try base.add(.{ .sym = 'y' });
            const z = try base.add(.{ .sym = 'z' });
            const zero = try base.add(.{ .num = 0 });
            const one = try base.add(.{ .num = 1 });
            const xy = try base.add(.{ .mul = .{ x, y } });
            const expr = try base.add(.{ .add = .{ xy, z } });
            _ = try base.rebuild();

            var cg = try eg.ColoredEGraph(Math, NoAnalysis).init(gpa, &base);
            defer cg.deinit();
            const ca = try cg.createColor(.base, .{ .label = "x==0", .eq_lhs = x, .eq_rhs = zero });
            const cb = try cg.createColor(.base, .{ .label = "x==1", .eq_lhs = x, .eq_rhs = one });
            const ca1 = try cg.createColor(ca, .{ .label = "z==0", .eq_lhs = z, .eq_rhs = zero });
            _ = try cg.saturateColor(ca, &guarded_rules, 4);
            _ = try cg.saturateColor(cb, &guarded_rules, 4);
            _ = try cg.saturateColor(ca1, &guarded_rules, 4);

            var ea = try cg.extractBestInColor(AstSize(Math), gpa, ca, expr, &ast);
            ea.expr.deinit(gpa);
            var eb = try cg.extractBestInColor(AstSize(Math), gpa, cb, expr, &ast);
            eb.expr.deinit(gpa);
            total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
        }
        const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print("G6d.ColoredEGraph (3 Scoped Colors+Ext):  {d:8.3} ms\n", .{avg_ms});
    }

    // G6e: 8-Layer Multi-Root ML Trunk (3 Output Roots) Exact `extractMultiRootOptimal`
    {
        var pb_rl_l = PatternBuilder(TensorNode).init(gpa);
        defer pb_rl_l.deinit();
        const px = try pb_rl_l.variable(0);
        const pwn = try pb_rl_l.variable(1);
        const pwl = try pb_rl_l.variable(2);
        const pn = try pb_rl_l.node(TensorNode.make(.rms_norm, &.{ px, pwn }));
        _ = try pb_rl_l.node(TensorNode.make(.linear, &.{ pn, pwl }));
        var rl_lhs = try pb_rl_l.buildOwned();
        defer rl_lhs.deinit(gpa);

        var pb_rl_r = PatternBuilder(TensorNode).init(gpa);
        defer pb_rl_r.deinit();
        const rx = try pb_rl_r.variable(0);
        const rwn = try pb_rl_r.variable(1);
        const rwl = try pb_rl_r.variable(2);
        _ = try pb_rl_r.node(TensorNode.make(.fused_rms_linear, &.{ rx, rwn, rwl }));
        var rl_rhs = try pb_rl_r.buildOwned();
        defer rl_rhs.deinit(gpa);

        const rules = [_]Rewrite(TensorNode, NoAnalysis){
            Rewrite(TensorNode, NoAnalysis).init("fused-rms-linear", rl_lhs.asPattern(), rl_rhs.asPattern()),
        };

        var measured = MeasuredCost(TensorNode).init(gpa, 100.0);
        defer measured.deinit();
        const cost_cb = struct {
            fn f(_: ?*anyopaque, node: *const TensorNode) f64 {
                return switch (node.op) {
                    .input => 0.0,
                    .rms_norm => 12.0,
                    .linear => 6.0,
                    .bias_add => 4.0,
                    .silu => 5.0,
                    .residual_add => 3.0,
                    .fused_rms_linear => 14.0,
                    else => 10.0,
                };
            }
        };
        measured.setFallback(cost_cb.f, null);

        const runs: usize = 20;
        var total_ns: u64 = 0;
        var last_cost: f64 = 0;
        var last_exact: bool = false;
        var last_cuts: usize = 0;
        var last_shared: usize = 0;
        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var g = EGraph(TensorNode, NoAnalysis).init(gpa);
            defer g.deinit();
            var h = try g.add(TensorNode.leaf(0));
            var skip_root: Id = h;
            for (0..8) |layer| {
                const b: u16 = @intCast(layer * 8 + 1);
                const wn = try g.add(TensorNode.leaf(b + 0));
                const wl = try g.add(TensorNode.leaf(b + 1));
                const bg = try g.add(TensorNode.leaf(b + 2));
                const nm = try g.add(TensorNode.make(.rms_norm, &.{ h, wn }));
                const ln = try g.add(TensorNode.make(.linear, &.{ nm, wl }));
                const ba = try g.add(TensorNode.make(.bias_add, &.{ ln, bg }));
                const ac = try g.add(TensorNode.make(.silu, &.{ba}));
                h = try g.add(TensorNode.make(.residual_add, &.{ ac, h }));
                if (layer == 3) skip_root = h;
            }
            const wh1 = try g.add(TensorNode.leaf(90));
            const wh2 = try g.add(TensorNode.leaf(91));
            const head1 = try g.add(TensorNode.make(.linear, &.{ h, wh1 }));
            const head2 = try g.add(TensorNode.make(.linear, &.{ h, wh2 }));
            var rep = try Runner(TensorNode, NoAnalysis).init(.{
                .iter_limit = 5,
                .node_limit = 5_000,
                .scheduler = .simple,
            }).run(&g, &rules);
            defer rep.deinit(gpa);

            const roots = [_]Id{ skip_root, head1, head2 };
            var res = try eg.extractMultiRootOptimal(TensorNode, NoAnalysis, MeasuredCost(TensorNode), gpa, &g, &measured, &roots, .{});
            defer res.deinit(gpa);
            total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            last_cost = res.cost;
            last_exact = res.is_exact;
            last_cuts = res.cuts_solved;
            last_shared = res.shared_classes;
        }
        const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print("G6e.8L 3-Root extractMultiRootOptimal:    {d:8.3} ms  (cost={d:.1}, exact={}, cuts={}, shared={})\n", .{
            avg_ms, last_cost, last_exact, last_cuts, last_shared,
        });
    }

    // =========================================================================
    // G7 Benchmarks: ParallelDeltaRunner (1T/4T/8T) & 16L/24L Multi-Root Exact DAG
    // =========================================================================
    try out.print("\n--- G7 ParallelDeltaRunner & 16L/24L Multi-Root Exact DAG Scaling ---\n", .{});

    // G7a: ParallelDeltaRunner (Pre-Warmed Pool + Semi-Naive Delta) on Deep 8-Rule Saturation
    {
        const v0: Id = .fromIndex(0);
        const v1: Id = .fromIndex(1);
        const v2: Id = .fromIndex(2);
        const v3: Id = .fromIndex(3);
        const seed_rules = [_]Rewrite(Math, ConstantFold){
            Rewrite(Math, ConstantFold).init("add-comm", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .add = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .add = .{ v1, v0 } } } })),
            Rewrite(Math, ConstantFold).init("mul-comm", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .mul = .{ v1, v0 } } } })),
            Rewrite(Math, ConstantFold).init("add-assoc", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v1, v2 } } }, .{ .enode = .{ .add = .{ v0, .fromIndex(3) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ .fromIndex(3), v2 } } } })),
            Rewrite(Math, ConstantFold).init("mul-assoc", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .mul = .{ v1, v2 } } }, .{ .enode = .{ .mul = .{ v0, .fromIndex(3) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .mul = .{ .fromIndex(3), v2 } } } })),
        };
        const deep_rules = [_]Rewrite(Math, ConstantFold){
            Rewrite(Math, ConstantFold).init("deep-factor-1", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .variable = .fromIndex(3) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .mul = .{ .fromIndex(4), v2 } } }, .{ .enode = .{ .mul = .{ .fromIndex(4), v3 } } }, .{ .enode = .{ .add = .{ .fromIndex(5), .fromIndex(6) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .variable = .fromIndex(3) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ v2, v3 } } }, .{ .enode = .{ .mul = .{ .fromIndex(4), .fromIndex(5) } } } })),
            Rewrite(Math, ConstantFold).init("deep-dist-nl", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ .fromIndex(3), v2 } } }, .{ .enode = .{ .mul = .{ .fromIndex(4), v0 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .mul = .{ .fromIndex(3), v0 } } }, .{ .enode = .{ .mul = .{ v2, v0 } } }, .{ .enode = .{ .add = .{ .fromIndex(4), .fromIndex(5) } } } })),
            Rewrite(Math, ConstantFold).init("deep-sub-cancel", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ .fromIndex(3), v2 } } }, .{ .enode = .{ .sub = .{ .fromIndex(4), v2 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .add = .{ v0, v1 } } } })),
            Rewrite(Math, ConstantFold).init("deep-div-cancel", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .mul = .{ .fromIndex(3), v2 } } }, .{ .enode = .{ .div = .{ .fromIndex(4), v2 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .mul = .{ v0, v1 } } } })),
            Rewrite(Math, ConstantFold).init("deep-double-mul", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ .fromIndex(2), .fromIndex(2) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .shl = .{ .fromIndex(3), .fromIndex(2) } } } })),
            Rewrite(Math, ConstantFold).init("deep-poly-1", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ v0, v2 } } }, .{ .enode = .{ .mul = .{ .fromIndex(3), .fromIndex(4) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ v0, v2 } } }, .{ .enode = .{ .mul = .{ .fromIndex(4), .fromIndex(3) } } } })),
            Rewrite(Math, ConstantFold).init("deep-mid-dbl", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ v1, v2 } } }, .{ .enode = .{ .add = .{ .fromIndex(3), .fromIndex(4) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .add = .{ v0, v2 } } }, .{ .enode = .{ .shl = .{ v1, .fromIndex(3) } } }, .{ .enode = .{ .add = .{ .fromIndex(4), .fromIndex(5) } } } })),
            Rewrite(Math, ConstantFold).init("deep-factor-r", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .mul = .{ v2, v1 } } }, .{ .enode = .{ .add = .{ .fromIndex(3), .fromIndex(4) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v0, v2 } } }, .{ .enode = .{ .mul = .{ .fromIndex(3), v1 } } } })),
        };
        for ([_]usize{ 1, 4, 8 }) |nt| {
            var pdr = try eg.ParallelDeltaRunner(Math, ConstantFold).init(gpa, .{
                .iter_limit = 2,
                .node_limit = 100_000,
                .scheduler = .simple,
                .num_threads = nt,
            });
            defer pdr.deinit();

            const runs: usize = 3;
            var total_ns: u64 = 0;
            var last_nodes: usize = 0;
            var last_matches: usize = 0;
            for (0..runs) |_| {
                var g = EGraph(Math, ConstantFold).init(gpa);
                defer g.deinit();
                const x = try g.add(.{ .sym = 'x' });
                const y = try g.add(.{ .sym = 'y' });
                const z = try g.add(.{ .sym = 'z' });
                for (0..180) |i| {
                    const k = try g.add(.{ .num = @intCast(i + 3) });
                    const a = try g.add(.{ .add = .{ x, k } });
                    const b = try g.add(.{ .add = .{ a, y } });
                    const c = try g.add(.{ .mul = .{ b, z } });
                    const d = try g.add(.{ .mul = .{ c, x } });
                    _ = try g.add(.{ .add = .{ d, c } });
                }
                var sr = try Runner(Math, ConstantFold).init(.{ .iter_limit = 3, .node_limit = 40_000, .scheduler = .simple }).run(&g, &seed_rules);
                sr.deinit(gpa);

                const t0 = Io.Clock.awake.now(io);
                var rep = try pdr.run(&g, &deep_rules);
                defer rep.deinit(gpa);
                total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
                last_nodes = rep.egraph_nodes;
                last_matches = rep.total_matches;
            }
            const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
            try out.print("G7a.ParallelDeltaRunner 2-Iter ({}T):     {d:8.3} ms  (nodes={}, matches={})\n", .{ nt, avg_ms, last_nodes, last_matches });
        }
    }

    // G7b & G7c: 16-Layer & 24-Layer 4-Root ML Transformer Exact `extractMultiRootOptimal`
    for ([_]usize{ 16, 24 }) |n_layers| {
        var pb_rl_l = PatternBuilder(TensorNode).init(gpa);
        defer pb_rl_l.deinit();
        const px = try pb_rl_l.variable(0);
        const pwn = try pb_rl_l.variable(1);
        const pwl = try pb_rl_l.variable(2);
        const pn = try pb_rl_l.node(TensorNode.make(.rms_norm, &.{ px, pwn }));
        _ = try pb_rl_l.node(TensorNode.make(.linear, &.{ pn, pwl }));
        var rl_lhs = try pb_rl_l.buildOwned();
        defer rl_lhs.deinit(gpa);

        var pb_rl_r = PatternBuilder(TensorNode).init(gpa);
        defer pb_rl_r.deinit();
        const rx = try pb_rl_r.variable(0);
        const rwn = try pb_rl_r.variable(1);
        const rwl = try pb_rl_r.variable(2);
        _ = try pb_rl_r.node(TensorNode.make(.fused_rms_linear, &.{ rx, rwn, rwl }));
        var rl_rhs = try pb_rl_r.buildOwned();
        defer rl_rhs.deinit(gpa);

        var pb_lbs_l = PatternBuilder(TensorNode).init(gpa);
        defer pb_lbs_l.deinit();
        const ph = try pb_lbs_l.variable(0);
        const pw2 = try pb_lbs_l.variable(1);
        const pb2 = try pb_lbs_l.variable(2);
        const pl2 = try pb_lbs_l.node(TensorNode.make(.linear, &.{ ph, pw2 }));
        const pba2 = try pb_lbs_l.node(TensorNode.make(.bias_add, &.{ pl2, pb2 }));
        _ = try pb_lbs_l.node(TensorNode.make(.silu, &.{pba2}));
        var lbs_lhs = try pb_lbs_l.buildOwned();
        defer lbs_lhs.deinit(gpa);

        var pb_lbs_r = PatternBuilder(TensorNode).init(gpa);
        defer pb_lbs_r.deinit();
        const rh = try pb_lbs_r.variable(0);
        const rw2 = try pb_lbs_r.variable(1);
        const rb2 = try pb_lbs_r.variable(2);
        _ = try pb_lbs_r.node(TensorNode.make(.fused_linear_bias_silu, &.{ rh, rw2, rb2 }));
        var lbs_rhs = try pb_lbs_r.buildOwned();
        defer lbs_rhs.deinit(gpa);

        const rules = [_]Rewrite(TensorNode, NoAnalysis){
            Rewrite(TensorNode, NoAnalysis).init("fused-rms-linear", rl_lhs.asPattern(), rl_rhs.asPattern()),
            Rewrite(TensorNode, NoAnalysis).init("fused-linear-bias-silu", lbs_lhs.asPattern(), lbs_rhs.asPattern()),
        };

        var measured = MeasuredCost(TensorNode).init(gpa, 100.0);
        defer measured.deinit();
        const cost_cb = struct {
            fn f(_: ?*anyopaque, node: *const TensorNode) f64 {
                return switch (node.op) {
                    .input => 0.0,
                    .rms_norm => 12.0,
                    .linear => 6.0,
                    .bias_add => 4.0,
                    .silu => 5.0,
                    .residual_add => 3.0,
                    .mul => 2.0,
                    .fused_rms_linear => 14.0,
                    .fused_linear_bias_silu => 11.0,
                    else => 10.0,
                };
            }
        };
        measured.setFallback(cost_cb.f, null);

        const runs: usize = 20;
        var total_ns: u64 = 0;
        var last_cost: f64 = 0;
        var last_exact: bool = false;
        var last_cuts: usize = 0;
        var last_shared: usize = 0;
        var last_nodes: usize = 0;
        for (0..runs) |_| {
            var g = EGraph(TensorNode, NoAnalysis).init(gpa);
            defer g.deinit();
            var h = try g.add(TensorNode.leaf(0));
            var tap_a: Id = h;
            var tap_b: Id = h;
            for (0..n_layers) |layer| {
                const b: u16 = @intCast(layer * 10 + 1);
                const wn = try g.add(TensorNode.leaf(b + 0));
                const wg = try g.add(TensorNode.leaf(b + 1));
                const wu = try g.add(TensorNode.leaf(b + 2));
                const bg = try g.add(TensorNode.leaf(b + 3));
                const norm = try g.add(TensorNode.make(.rms_norm, &.{ h, wn }));
                const gl = try g.add(TensorNode.make(.linear, &.{ norm, wg }));
                const gb = try g.add(TensorNode.make(.bias_add, &.{ gl, bg }));
                const gate = try g.add(TensorNode.make(.silu, &.{gb}));
                const up = try g.add(TensorNode.make(.linear, &.{ norm, wu }));
                const mlp = try g.add(TensorNode.make(.mul, &.{ gate, up }));
                h = try g.add(TensorNode.make(.residual_add, &.{ mlp, h }));
                if (layer == n_layers / 3) tap_a = h;
                if (layer == (2 * n_layers) / 3) tap_b = h;
            }
            const wh1 = try g.add(TensorNode.leaf(500));
            const wh2 = try g.add(TensorNode.leaf(501));
            const head1 = try g.add(TensorNode.make(.linear, &.{ h, wh1 }));
            const head2 = try g.add(TensorNode.make(.linear, &.{ h, wh2 }));
            var rep = try Runner(TensorNode, NoAnalysis).init(.{ .iter_limit = 6, .node_limit = 10_000, .scheduler = .simple }).run(&g, &rules);
            defer rep.deinit(gpa);

            const t0 = Io.Clock.awake.now(io);
            const roots = [_]Id{ tap_a, tap_b, head1, head2 };
            var res = try eg.extractMultiRootOptimal(TensorNode, NoAnalysis, MeasuredCost(TensorNode), gpa, &g, &measured, &roots, .{});
            defer res.deinit(gpa);
            total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            last_cost = res.cost;
            last_exact = res.is_exact;
            last_cuts = res.cuts_solved;
            last_shared = res.shared_classes;
            last_nodes = rep.egraph_nodes;
        }
        const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print("G7.{d:2}L 4-Root extractMultiRootOptimal:   {d:8.3} ms  (nodes={}, cost={d:.1}, exact={}, cuts={}, shared={})\n", .{
            n_layers, avg_ms, last_nodes, last_cost, last_exact, last_cuts, last_shared,
        });
    }

    try out.print("\n--- G8 Stratified Negation, EGRPH01 Binary Snapshots & Lagrangian 32L/48L OptimalDagExtractor ---\n", .{});

    // G8a: Stratified Weighted Shortest-Path (`min` merge) + `not_in` Unreachable Dead-Node Anti-Join
    {
        const runs: usize = 5;
        var total_ns: u64 = 0;
        var last_dist: usize = 0;
        var last_dead: usize = 0;
        var last_iters: usize = 0;
        for (0..runs) |_| {
            var db = rel.Database.init(gpa);
            defer db.deinit();

            const node_tbl = try db.addTable(.{ .name = "node", .arity = 1, .n_keys = 1 });
            const edge_tbl = try db.addTable(.{ .name = "edge", .arity = 3, .n_keys = 2, .merge = .min });
            const dist_tbl = try db.addTable(.{ .name = "dist", .arity = 2, .n_keys = 1, .merge = .min });
            const reach_tbl = try db.addTable(.{ .name = "reach", .arity = 1, .n_keys = 1 });
            const dead_tbl = try db.addTable(.{ .name = "dead", .arity = 1, .n_keys = 1 });

            // 500 vertices (0..399 connected weighted graph, 400..499 unreachable dead cluster)
            for (0..500) |v| _ = try db.insert(node_tbl, &.{@intCast(v)});
            for (0..400) |u| {
                const v1: rel.Value = @intCast((u + 1) % 400);
                const v2: rel.Value = @intCast((u + 7) % 400);
                const v3: rel.Value = @intCast((u + 29) % 400);
                _ = try db.insert(edge_tbl, &.{ @intCast(u), v1, @intCast(1 + (u % 5)) });
                _ = try db.insert(edge_tbl, &.{ @intCast(u), v2, @intCast(2 + (u % 7)) });
                _ = try db.insert(edge_tbl, &.{ @intCast(u), v3, @intCast(3 + (u % 11)) });
            }
            _ = try db.insert(dist_tbl, &.{ 0, 0 });
            _ = try db.rebuild();

            const rules = [_]rel.RelationalRule{
                .{
                    .name = "sp-relax",
                    .query = .{
                        .atoms = &.{
                            .{ .table = dist_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                            .{ .table = edge_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 }, .{ .variable = 3 } } },
                        },
                    },
                    .actions = &.{.{ .insert = .{ .table = dist_tbl, .args = &.{ .{ .variable = 2 }, .{ .add_vars = .{ 1, 3 } } } } }},
                },
                .{
                    .name = "mark-reach",
                    .query = .{ .atoms = &.{.{ .table = dist_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }} },
                    .actions = &.{.{ .insert = .{ .table = reach_tbl, .args = &.{.{ .variable = 0 }} } }},
                },
                .{
                    .name = "dead-nodes",
                    .query = .{
                        .atoms = &.{.{ .table = node_tbl, .terms = &.{.{ .variable = 0 }} }},
                        .not_in = &.{.{ .table = reach_tbl, .terms = &.{.{ .variable = 0 }} }},
                    },
                    .actions = &.{.{ .insert = .{ .table = dead_tbl, .args = &.{.{ .variable = 0 }} } }},
                },
            };

            const t0 = Io.Clock.awake.now(io);
            const st = try db.runStratified(&rules, 64);
            total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            last_dist = db.getTable(dist_tbl).rowCount();
            last_dead = db.getTable(dead_tbl).rowCount();
            last_iters = st.total_iterations;
        }
        const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print("G8a.Stratified SSSP(min)+not_in (500v):   {d:8.3} ms  (dist={}, dead={}, iters={})\n", .{
            avg_ms, last_dist, last_dead, last_iters,
        });
    }

    // G8b: Compiler Register-Interference Anti-Join (`live(b,x), live(b,y), x != y, not_in same_move(x,y)`)
    {
        const runs: usize = 5;
        var total_ns: u64 = 0;
        var last_interf: usize = 0;
        for (0..runs) |_| {
            var db = rel.Database.init(gpa);
            defer db.deinit();

            const live_tbl = try db.addTable(.{ .name = "live", .arity = 2, .n_keys = 2 });
            const move_tbl = try db.addTable(.{ .name = "move", .arity = 2, .n_keys = 2 });
            const interf_tbl = try db.addTable(.{ .name = "interf", .arity = 2, .n_keys = 2 });

            // 80 basic blocks x 16 live regs each, with 120 coalesced move pairs excluded via `not_in`
            for (0..80) |blk| {
                for (0..16) |r| {
                    _ = try db.insert(live_tbl, &.{ @intCast(blk), @intCast((blk * 3 + r) % 96) });
                }
            }
            for (0..120) |m| {
                const a: rel.Value = @intCast(m % 96);
                const b: rel.Value = @intCast((m + 1) % 96);
                _ = try db.insert(move_tbl, &.{ a, b });
                _ = try db.insert(move_tbl, &.{ b, a });
            }
            _ = try db.rebuild();

            const rules = [_]rel.RelationalRule{
                .{
                    .name = "interf-antijoin",
                    .query = .{
                        .atoms = &.{
                            .{ .table = live_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                            .{ .table = live_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 } } },
                        },
                        .filters = &.{.{ .op = .neq, .lhs_var = 1, .rhs_var = 2 }},
                        .not_in = &.{
                            .{ .table = move_tbl, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                        },
                    },
                    .actions = &.{.{ .insert = .{ .table = interf_tbl, .args = &.{ .{ .variable = 1 }, .{ .variable = 2 } } } }},
                },
            };

            const t0 = Io.Clock.awake.now(io);
            _ = try db.runStratified(&rules, 4);
            total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            last_interf = db.getTable(interf_tbl).rowCount();
        }
        const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print("G8b.Compiler Liveness Anti-Join (80 blk): {d:8.3} ms  (interference_edges={})\n", .{
            avg_ms, last_interf,
        });
    }

    // G8c: EGRPH01 SHA-256 Binary Snapshot Save / Verify / Zero-Churn Reload (5,000-node compiler e-graph)
    {
        var g = EGraph(Math, ConstantFold).init(gpa);
        defer g.deinit();
        const x = try g.add(.{ .sym = 'x' });
        const y = try g.add(.{ .sym = 'y' });
        var cur = x;
        for (0..2500) |i| {
            const k = try g.add(.{ .num = @intCast(i + 1) });
            cur = try g.add(.{ .add = .{ cur, k } });
            if (i % 5 == 0) {
                const alt = try g.add(.{ .add = .{ k, y } });
                _ = try g.union_(cur, alt);
            }
        }
        _ = try g.rebuild();

        const runs: usize = 30;
        var save_ns: u64 = 0;
        var verify_ns: u64 = 0;
        var load_ns: u64 = 0;
        var snap_len: usize = 0;
        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            const snap = try eg.saveSnapshot(Math, ConstantFold, gpa, &g);
            const t1 = Io.Clock.awake.now(io);
            _ = try eg.verifySnapshot(snap);
            const t2 = Io.Clock.awake.now(io);
            var reloaded = try eg.loadSnapshot(Math, ConstantFold, gpa, snap);
            const t3 = Io.Clock.awake.now(io);
            reloaded.deinit();
            snap_len = snap.len;
            gpa.free(snap);

            save_ns += elapsedNs(t0, t1);
            verify_ns += elapsedNs(t1, t2);
            load_ns += elapsedNs(t2, t3);
        }
        const save_ms = @as(f64, @floatFromInt(save_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        const verify_ms = @as(f64, @floatFromInt(verify_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        const load_ms = @as(f64, @floatFromInt(load_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print("G8c.EGRPH01 Snapshot (5k nodes, {d:.1} KB):  save={d:.3} ms  sha256={d:.3} ms  load={d:.3} ms\n", .{
            @as(f64, @floatFromInt(snap_len)) / 1024.0, save_ms, verify_ms, load_ms,
        });
    }

    // G8d: Lagrangian LP-Dual OptimalDagExtractor on 32L & 48L Coupled Dense Diamond Multi-Root DAGs
    {
        const DenseOp = union(enum) {
            inp: u16,
            shared_proj: [2]Id,
            alt_a: [2]Id,
            alt_b: [2]Id,
            branch_l: [1]Id,
            branch_r: [1]Id,
            join_step: [2]Id,
            pub fn children(self: *const @This()) []const Id {
                return switch (self.*) {
                    .inp => &.{},
                    .shared_proj, .alt_a, .alt_b, .join_step => |*c| c,
                    .branch_l, .branch_r => |*c| c,
                };
            }
            pub fn childrenMut(self: *@This()) []Id {
                return switch (self.*) {
                    .inp => &.{},
                    .shared_proj, .alt_a, .alt_b, .join_step => |*c| c,
                    .branch_l, .branch_r => |*c| c,
                };
            }
        };
        const DenseCost = struct {
            pub const Cost = f64;
            pub fn nodeCost(_: *const @This(), node: *const DenseOp) f64 {
                return switch (node.*) {
                    .inp => 0.0,
                    .shared_proj => 6.0,
                    .alt_a, .alt_b => 5.0,
                    .branch_l, .branch_r => 2.0,
                    .join_step => 3.0,
                };
            }
        };
        const cf = DenseCost{};

        for ([_]usize{ 32, 48 }) |n_layers| {
            var g = EGraph(DenseOp, NoAnalysis).init(gpa);
            defer g.deinit();
            var h = try g.add(.{ .inp = 0 });
            var tap1 = h;
            var tap2 = h;
            for (0..n_layers) |layer| {
                const w = try g.add(.{ .inp = @intCast(layer + 1) });
                const sp = try g.add(.{ .shared_proj = .{ h, w } });
                const aa = try g.add(.{ .alt_a = .{ h, w } });
                const ab = try g.add(.{ .alt_b = .{ h, w } });
                const bl_s = try g.add(.{ .branch_l = .{sp} });
                const bl_a = try g.add(.{ .branch_l = .{aa} });
                _ = try g.union_(bl_s, bl_a);
                const br_s = try g.add(.{ .branch_r = .{sp} });
                const br_b = try g.add(.{ .branch_r = .{ab} });
                _ = try g.union_(br_s, br_b);
                h = try g.add(.{ .join_step = .{ bl_s, br_s } });
                if (layer == n_layers / 3) tap1 = h;
                if (layer == (2 * n_layers) / 3) tap2 = h;
            }
            _ = try g.rebuild();
            const roots = [_]Id{ tap1, tap2, h };

            const runs: usize = 20;
            var total_ns: u64 = 0;
            var last_cost: f64 = 0;
            var last_exact = false;
            var last_states: usize = 0;
            var last_shared: usize = 0;
            for (0..runs) |_| {
                const t0 = Io.Clock.awake.now(io);
                var res = try eg.extractMultiRootOptimal(DenseOp, NoAnalysis, DenseCost, gpa, &g, &cf, &roots, .{});
                total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
                last_cost = res.cost;
                last_exact = res.is_exact;
                last_states = res.states_explored;
                last_shared = res.shared_classes;
                res.deinit(gpa);
            }
            const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
            try out.print("G8d.{d:2}L Dense Diamond 3-Root (LP-Dual):   {d:8.3} ms  (cost={d:.1}, exact={}, states={}, shared={})\n", .{
                n_layers, avg_ms, last_cost, last_exact, last_states, last_shared,
            });
        }
    }

    try out.print("\n--- G9 Slotted E-Graphs, Reactive addAndReSaturate & Standalone CLI DSL ---\n", .{});

    // G9a: Slotted E-Graph Tensor Einstein Contraction Alpha-Equivalence & Symmetry Orbits
    {
        const sl = eg.slotted;
        const runs: usize = 20;
        var total_ns: u64 = 0;
        var final_classes: usize = 0;
        var sym_orbits: usize = 0;
        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var sg = sl.SlottedEGraph.init(gpa);
            defer sg.deinit();

            const sk = sl.Slot.fromIndex(1);
            var first_id: Id = .invalid;
            // Insert 100 alpha-renamed variants of `sum_i sum_j A[i,j] * B[j,k]` -> ALL collapse to 1 class!
            for (0..100) |r| {
                const si = sl.Slot.fromIndex(10 + r * 2);
                const sj = sl.Slot.fromIndex(11 + r * 2);
                var a = try sg.add(.{ .op = 4, .payload = 1, .direct_slots = &.{ si, sj } });
                defer a.deinit(gpa);
                var b = try sg.add(.{ .op = 4, .payload = 2, .direct_slots = &.{ sj, sk } });
                defer b.deinit(gpa);
                var m = try sg.add(.{ .op = 5, .children = &.{ a, b } });
                defer m.deinit(gpa);
                var s1 = try sg.add(.{ .op = 6, .binders = &.{sj}, .children = &.{m} });
                defer s1.deinit(gpa);
                var s2 = try sg.add(.{ .op = 6, .binders = &.{si}, .children = &.{s1} });
                defer s2.deinit(gpa);
                if (r == 0) first_id = s2.id else std.debug.assert(s2.id == first_id);
            }
            _ = try sg.commuteBinaryOp(5);
            total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            const st = sg.stats();
            final_classes = st.live_classes;
            sym_orbits = st.non_trivial_symmetry_classes;
        }
        const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print("G9a.Slotted Einsum (100 renamed->1 cls):  {d:8.3} ms  (classes={}, sym_orbits={})\n", .{
            avg_ms, final_classes, sym_orbits,
        });
    }

    // G9b: Slotted E-Graph Lambda Calculus Capture-Avoiding Beta + Eta Saturation
    {
        const sl = eg.slotted;
        const runs: usize = 20;
        var total_ns: u64 = 0;
        var merges_total: usize = 0;
        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var sg = sl.SlottedEGraph.init(gpa);
            defer sg.deinit();

            var merges: usize = 0;
            for (0..50) |k| {
                const sx = sl.Slot.fromIndex(10 + k * 3);
                const sy = sl.Slot.fromIndex(11 + k * 3);
                var vx = try sg.add(.{ .op = 1, .direct_slots = &.{sx} });
                defer vx.deinit(gpa);
                var vy = try sg.add(.{ .op = 1, .direct_slots = &.{sy} });
                defer vy.deinit(gpa);
                var axy = try sg.add(.{ .op = 3, .children = &.{ vx, vy } });
                defer axy.deinit(gpa);
                var ly = try sg.add(.{ .op = 2, .binders = &.{sy}, .children = &.{axy} });
                defer ly.deinit(gpa);
                var lxy = try sg.add(.{ .op = 2, .binders = &.{sx}, .children = &.{ly} });
                defer lxy.deinit(gpa);
                var redex = try sg.add(.{ .op = 3, .children = &.{ lxy, vy } });
                defer redex.deinit(gpa);
            }
            merges += try sg.betaReduceStep(1, 2, 3);
            merges += try sg.etaReduceStep(1, 2, 3);
            total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            merges_total = merges;
        }
        const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print("G9b.Slotted Lambda Beta+Eta (50 redexes): {d:8.3} ms  (merges={})\n", .{
            avg_ms, merges_total,
        });
    }

    // G9c: Reactive Incremental `addAndReSaturate` vs Full Re-Saturation on 10,000-Node Saturated E-Graph
    {
        const v0: Id = .fromIndex(0);
        const v1: Id = .fromIndex(1);
        const v2: Id = .fromIndex(2);
        const rules = [_]Rewrite(Math, NoAnalysis){
            // Non-ground algebraic compiler rewrites (no constant anchor -> full search scans all add/sub/div classes!)
            Rewrite(Math, NoAnalysis).init("factor-left", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .mul = .{ v0, v2 } } }, .{ .enode = .{ .add = .{ .fromIndex(3), .fromIndex(4) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v1, v2 } } }, .{ .enode = .{ .mul = .{ v0, .fromIndex(3) } } } })),
            Rewrite(Math, NoAnalysis).init("sub-add-cancel", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .sub = .{ .fromIndex(2), v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})),
            Rewrite(Math, NoAnalysis).init("div-mul-cancel", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .mul = .{ v0, v1 } } }, .{ .enode = .{ .div = .{ .fromIndex(2), v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})),
            Rewrite(Math, NoAnalysis).init("add-self-shl", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .add = .{ v0, v0 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .shl = .{ v0, v1 } } } })),
        };

        var g_inc = EGraph(Math, NoAnalysis).init(gpa);
        defer g_inc.deinit();
        var g_full = EGraph(Math, NoAnalysis).init(gpa);
        defer g_full.deinit();

        const x_i = try g_inc.add(.{ .sym = 'x' });
        const x_f = try g_full.add(.{ .sym = 'x' });
        for (0..3400) |i| {
            const k_i = try g_inc.add(.{ .num = @intCast(i + 2) });
            const m_i = try g_inc.add(.{ .mul = .{ x_i, k_i } });
            _ = try g_inc.add(.{ .add = .{ m_i, k_i } });

            const k_f = try g_full.add(.{ .num = @intCast(i + 2) });
            const m_f = try g_full.add(.{ .mul = .{ x_f, k_f } });
            _ = try g_full.add(.{ .add = .{ m_f, k_f } });
        }
        const cfg = eg.RunnerConfig{ .iter_limit = 5, .node_limit = 100_000, .scheduler = .simple };
        var r_i = try Runner(Math, NoAnalysis).init(cfg).run(&g_inc, &rules);
        r_i.deinit(gpa);
        var r_f = try Runner(Math, NoAnalysis).init(cfg).run(&g_full, &rules);
        r_f.deinit(gpa);

        const runs: usize = 20;
        var inc_ns: u64 = 0;
        var full_ns: u64 = 0;
        for (0..runs) |r| {
            const a_i = try g_inc.add(.{ .num = @intCast(900_000 + r * 2) });
            const b_i = try g_inc.add(.{ .num = @intCast(900_001 + r * 2) });
            const ab_i = try g_inc.add(.{ .add = .{ a_i, b_i } });
            const t0 = Io.Clock.awake.now(io);
            var inc_res = try g_inc.addAndReSaturate(&.{
                .{ .sub = .{ ab_i, b_i } },
                .{ .add = .{ a_i, a_i } },
            }, &rules, cfg);
            inc_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            if (g_inc.find(inc_res.ids[0]) != g_inc.find(a_i)) return error.BenchmarkMismatch;
            inc_res.deinit(gpa);

            const a_f = try g_full.add(.{ .num = @intCast(900_000 + r * 2) });
            const b_f = try g_full.add(.{ .num = @intCast(900_001 + r * 2) });
            const ab_f = try g_full.add(.{ .add = .{ a_f, b_f } });
            const t1 = Io.Clock.awake.now(io);
            const sub_f = try g_full.add(.{ .sub = .{ ab_f, b_f } });
            _ = try g_full.add(.{ .add = .{ a_f, a_f } });
            var full_res = try Runner(Math, NoAnalysis).init(cfg).run(&g_full, &rules);
            full_ns += elapsedNs(t1, Io.Clock.awake.now(io));
            if (g_full.find(sub_f) != g_full.find(a_f)) return error.BenchmarkMismatch;
            full_res.deinit(gpa);
        }
        const inc_us = @as(f64, @floatFromInt(inc_ns)) / @as(f64, @floatFromInt(runs)) / 1e3;
        const full_us = @as(f64, @floatFromInt(full_ns)) / @as(f64, @floatFromInt(runs)) / 1e3;
        try out.print("G9c.Reactive addAndReSaturate (10k nodes): {d:7.1} us vs {d:7.1} us full ({d:.1}x speedup)\n", .{
            inc_us, full_us, full_us / @max(inc_us, 0.001),
        });
    }

    // G9d: Standalone CLI S-Expression DSL (`DslSession` end-to-end incl. stratified anti-join + EGRPH01 snapshot)
    {
        const dsl = eg.dsl;
        const script =
            \\(datatype Expr (Add Expr Expr) (Mul Expr Expr))
            \\(rewrite (Add x 0) x)
            \\(rewrite (Mul x 1) x)
            \\(let e (Mul (Add a 0) 1))
            \\(run 5)
            \\(check (= e a))
            \\(extract e)
            \\(save-snapshot "mem://b.egrph")
            \\(load-snapshot "mem://b.egrph")
            \\(relation Node (i64))
            \\(function Edge (i64 i64) i64 :merge min)
            \\(function Dist (i64) i64 :merge min)
            \\(relation Reach (i64))
            \\(relation Dead (i64))
            \\(Node 0) (Node 1) (Node 2) (Node 3)
            \\(set (Edge 0 1) 10) (set (Edge 0 2) 2) (set (Edge 2 1) 3)
            \\(set (Dist 0) 0)
            \\(rule ((Dist x d) (Edge x y w)) ((set (Dist y) (+ d w))))
            \\(rule ((Dist x d)) ((Reach x)))
            \\(rule ((Node x) (not (Reach x))) ((Dead x)))
            \\(run 10)
            \\(check (Dist 1 5))
            \\(query (Dead x))
        ;
        const runs: usize = 50;
        var total_ns: u64 = 0;
        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var sess = dsl.DslSession.init(gpa);
            defer sess.deinit();
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(gpa);
            try sess.evalSource(script, &buf);
            total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
        }
        const avg_us = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e3;
        try out.print("G9d.CLI S-Expr DSL End-to-End (+EGRPH01):  {d:7.1} us\n", .{avg_us});
    }

    try out.print("\n--- G10 Parallel SlottedRunner & Resource-Constrained extractConstrainedOptimal ---\n", .{});

    // G10a: Parallel SlottedRunner (1T vs 4T vs 8T) on 128-Contraction Einsum/Loop-Nest Forest
    {
        const sl = eg.slotted;
        const rules = [_]sl.SlottedRewrite{
            .{ .name = "loop-interchange", .kind = .{ .einsum_loop_interchange = .{ .op_sum = 3 } } },
            .{ .name = "dead-binder", .kind = .{ .dead_binder_elim = .{ .op_binder = 3 } } },
            .{ .name = "factor-hoist", .kind = .{ .einsum_factor_hoist = .{ .op_sum = 3, .op_mul = 2 } } },
            .{ .name = "contraction-assoc", .kind = .{ .contraction_assoc = .{ .op_mul = 2 } } },
            .{ .name = "mul-comm", .kind = .{ .commute_op = .{ .op = 2 } } },
        };
        for ([_]usize{ 1, 4, 8 }) |nt| {
            const pool = if (nt > 1) try eg.parallel.ParallelPool.init(gpa, nt) else null;
            defer if (pool) |p| p.deinit();
            const runs: usize = 5;
            var total_ns: u64 = 0;
            var last_cls: usize = 0;
            var last_nodes: usize = 0;
            for (0..runs) |_| {
                var sg = sl.SlottedEGraph.init(gpa);
                defer sg.deinit();
                for (0..128) |k| {
                    const s0 = sl.Slot.fromIndex(100 + k * 4);
                    const s1 = sl.Slot.fromIndex(101 + k * 4);
                    const s2 = sl.Slot.fromIndex(102 + k * 4);
                    var ta = try sg.add(.{ .op = 1, .payload = @intCast(k * 2 + 1), .direct_slots = &.{ s0, s1 } });
                    defer ta.deinit(gpa);
                    var tb = try sg.add(.{ .op = 1, .payload = @intCast(k * 2 + 2), .direct_slots = &.{ s1, s2 } });
                    defer tb.deinit(gpa);
                    var m = try sg.add(.{ .op = 2, .children = &.{ ta, tb } });
                    defer m.deinit(gpa);
                    var s_in = try sg.add(.{ .op = 3, .binders = &.{s1}, .children = &.{m} });
                    defer s_in.deinit(gpa);
                    var s_out = try sg.add(.{ .op = 3, .binders = &.{s0}, .children = &.{s_in} });
                    defer s_out.deinit(gpa);
                }
                const t0 = Io.Clock.awake.now(io);
                const rep = try sl.SlottedRunner.init(.{ .iter_limit = 3, .node_limit = 40_000, .num_threads = nt }).runWithPool(&sg, &rules, pool);
                total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
                last_cls = rep.live_classes;
                last_nodes = rep.total_nodes;
                if (last_cls != 896 or last_nodes != 1792 or
                    sg.stats().total_nodes != last_nodes) return error.G13DenseRegression;
            }
            const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
            try out.print("G10a.Parallel SlottedRunner 128-Einsum ({}T): {d:7.3} ms  (classes={}, nodes={})\n", .{
                nt, avg_ms, last_cls, last_nodes,
            });
        }
    }

    // G10b: Resource-Constrained `extractConstrainedOptimal` (Thor SM110 227 KiB SMEM Ceiling on 8L Pipeline)
    {
        const GpuOp = union(enum) {
            inp: u8,
            fast_huge: [1]Id,
            mid_tiled: [1]Id,
            lite_reg: [1]Id,
            pub fn children(self: *const @This()) []const Id {
                return switch (self.*) {
                    .inp => &.{},
                    .fast_huge, .mid_tiled, .lite_reg => |*c| c,
                };
            }
            pub fn childrenMut(self: *@This()) []Id {
                return switch (self.*) {
                    .inp => &.{},
                    .fast_huge, .mid_tiled, .lite_reg => |*c| c,
                };
            }
        };
        const GpuCost = struct {
            pub fn nodeCost(_: *const @This(), n: *const GpuOp) f64 {
                return switch (n.*) {
                    .inp => 0.0,
                    .fast_huge => 10.0,
                    .mid_tiled => 14.0,
                    .lite_reg => 22.0,
                };
            }
            pub fn nodeResource(_: *const @This(), n: *const GpuOp) f64 {
                return switch (n.*) {
                    .inp => 0.0,
                    .fast_huge => 48.0,
                    .mid_tiled => 28.0,
                    .lite_reg => 12.0,
                };
            }
        };
        var g = EGraph(GpuOp, NoAnalysis).init(gpa);
        defer g.deinit();
        var h = try g.add(.{ .inp = 0 });
        for (0..8) |_| {
            const f = try g.add(.{ .fast_huge = .{h} });
            const m = try g.add(.{ .mid_tiled = .{h} });
            const l = try g.add(.{ .lite_reg = .{h} });
            _ = try g.union_(f, m);
            _ = try g.union_(f, l);
            h = f;
        }
        _ = try g.rebuild();
        const cf = GpuCost{};

        const runs: usize = 30;
        var total_ns: u64 = 0;
        var last_lat: f64 = 0;
        var last_res: f64 = 0;
        var last_exact = false;
        var last_states: usize = 0;
        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var res = try eg.extractConstrainedOptimal(GpuOp, NoAnalysis, GpuCost, gpa, &g, &cf, &.{h}, .{
                .max_total = 227.0,
                .max_node = 48.0,
            });
            total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            last_lat = res.cost;
            last_res = res.resource_used;
            last_exact = res.is_exact;
            last_states = res.states_explored;
            res.deinit(gpa);
        }
        const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print("G10b.Constrained Optimal (8L, 227KiB SMEM):  {d:7.3} ms  (lat={d:.1}us, smem={d:.0}KiB, exact={}, states={})\n", .{
            avg_ms, last_lat, last_res, last_exact, last_states,
        });
    }

    try out.print("\n--- G11 Multi-Budget [SMEM, Regs, Scratch], Treewidth DP (64L/128L) & C-ABI ---\n", .{});

    // G11a: Multi-Dimensional 3D `[SMEM, Regs, Workspace]` exact extraction (8-layer GPU pipeline)
    {
        const KernelOp = union(enum) {
            inp: u8,
            fast_smem: [1]Id,
            fast_reg: [1]Id,
            balanced: [1]Id,
            lite: [1]Id,
            pub fn children(self: *const @This()) []const Id {
                return switch (self.*) {
                    .inp => &.{},
                    .fast_smem, .fast_reg, .balanced, .lite => |*c| c,
                };
            }
            pub fn childrenMut(self: *@This()) []Id {
                return switch (self.*) {
                    .inp => &.{},
                    .fast_smem, .fast_reg, .balanced, .lite => |*c| c,
                };
            }
        };
        const KernelCost3D = struct {
            pub fn nodeCost(_: *const @This(), n: *const KernelOp) f64 {
                return switch (n.*) {
                    .inp => 0.0,
                    .fast_smem => 10.0,
                    .fast_reg => 11.0,
                    .balanced => 16.0,
                    .lite => 24.0,
                };
            }
            pub fn nodeResources(_: *const @This(), n: *const KernelOp) [3]f64 {
                return switch (n.*) {
                    .inp => .{ 0.0, 0.0, 0.0 },
                    .fast_smem => .{ 48.0, 64.0, 64.0 },
                    .fast_reg => .{ 20.0, 120.0, 64.0 },
                    .balanced => .{ 28.0, 80.0, 40.0 },
                    .lite => .{ 12.0, 48.0, 16.0 },
                };
            }
        };
        var g = EGraph(KernelOp, NoAnalysis).init(gpa);
        defer g.deinit();
        var h = try g.add(.{ .inp = 0 });
        for (0..8) |_| {
            const a = try g.add(.{ .fast_smem = .{h} });
            const b = try g.add(.{ .fast_reg = .{h} });
            const c = try g.add(.{ .balanced = .{h} });
            const d = try g.add(.{ .lite = .{h} });
            _ = try g.union_(a, b);
            _ = try g.union_(a, c);
            _ = try g.union_(a, d);
            h = a;
        }
        _ = try g.rebuild();
        const cf = KernelCost3D{};

        const runs: usize = 20;
        var total_ns: u64 = 0;
        var last_lat: f64 = 0;
        var last_res: [3]f64 = .{ 0, 0, 0 };
        var last_exact = false;
        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var res = try eg.extractMultiBudgetOptimal(KernelOp, NoAnalysis, KernelCost3D, 3, gpa, &g, &cf, &.{h}, .{
                .max_total = .{ 227.0, 560.0, 384.0 },
                .max_node = .{ 48.0, 112.0, 64.0 },
            });
            total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            last_lat = res.cost;
            last_res = res.resources_used;
            last_exact = res.is_exact;
            res.deinit(gpa);
        }
        const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print("G11a.3D MultiBudget (8L [SMEM,Reg,Scr]):    {d:7.3} ms  (lat={d:.1}us, [{d:.0},{d:.0},{d:.0}], exact={})\n", .{
            avg_ms, last_lat, last_res[0], last_res[1], last_res[2], last_exact,
        });
    }

    // G11b: Treewidth DP Exact Multi-Root Extraction on 64L & 128L Coupled Shared Diamonds
    {
        const DiamOp = union(enum) {
            inp: u16,
            shared_proj: [2]Id,
            alt_a: [2]Id,
            alt_b: [2]Id,
            branch_l: [1]Id,
            branch_r: [1]Id,
            join_step: [2]Id,
            pub fn children(self: *const @This()) []const Id {
                return switch (self.*) {
                    .inp => &.{},
                    .shared_proj, .alt_a, .alt_b, .join_step => |*c| c,
                    .branch_l, .branch_r => |*c| c,
                };
            }
            pub fn childrenMut(self: *@This()) []Id {
                return switch (self.*) {
                    .inp => &.{},
                    .shared_proj, .alt_a, .alt_b, .join_step => |*c| c,
                    .branch_l, .branch_r => |*c| c,
                };
            }
        };
        const DiamCost = struct {
            pub const Cost = f64;
            pub fn nodeCost(_: *const @This(), n: *const DiamOp) f64 {
                return switch (n.*) {
                    .inp => 0.0,
                    .shared_proj => 6.0,
                    .alt_a, .alt_b => 5.0,
                    .branch_l, .branch_r => 2.0,
                    .join_step => 3.0,
                };
            }
        };
        const cf = DiamCost{};
        for ([_]usize{ 64, 128 }) |n_layers| {
            var g = EGraph(DiamOp, NoAnalysis).init(gpa);
            defer g.deinit();
            var h = try g.add(.{ .inp = 0 });
            var tap1 = h;
            var tap2 = h;
            for (0..n_layers) |layer| {
                const w = try g.add(.{ .inp = @intCast(layer + 1) });
                const sp = try g.add(.{ .shared_proj = .{ h, w } });
                const aa = try g.add(.{ .alt_a = .{ h, w } });
                const ab = try g.add(.{ .alt_b = .{ h, w } });
                const bl_s = try g.add(.{ .branch_l = .{sp} });
                const bl_a = try g.add(.{ .branch_l = .{aa} });
                _ = try g.union_(bl_s, bl_a);
                const br_s = try g.add(.{ .branch_r = .{sp} });
                const br_b = try g.add(.{ .branch_r = .{ab} });
                _ = try g.union_(br_s, br_b);
                h = try g.add(.{ .join_step = .{ bl_s, br_s } });
                if (layer == n_layers / 3) tap1 = h;
                if (layer == (2 * n_layers) / 3) tap2 = h;
            }
            _ = try g.rebuild();
            const roots = [_]Id{ tap1, tap2, h };

            const runs: usize = 10;
            var total_ns: u64 = 0;
            var last_cost: f64 = 0;
            var last_tw: usize = 0;
            var last_states: usize = 0;
            var last_shared: usize = 0;
            for (0..runs) |_| {
                const t0 = Io.Clock.awake.now(io);
                var res = try eg.extractTreewidthOptimal(DiamOp, NoAnalysis, DiamCost, gpa, &g, &cf, &roots, .{});
                total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
                last_cost = res.cost;
                last_tw = res.treewidth;
                last_states = res.max_bag_states;
                last_shared = res.shared_classes;
                res.deinit(gpa);
            }
            const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
            try out.print("G11b.{d:3}L Treewidth DP 3-Root Exact:        {d:7.3} ms  (cost={d:.1}, tw={}, max_st={}, shared={})\n", .{
                n_layers, avg_ms, last_cost, last_tw, last_states, last_shared,
            });
        }
    }

    // G11c: C-ABI End-to-End Round-Trip (`add` + `extract_dag` + `save/load_snapshot`)
    {
        const c_abi = eg.c_abi;
        const runs: usize = 50;
        var total_ns: u64 = 0;
        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            const h = c_abi.egraph_new().?;
            const a = c_abi.egraph_add_node(h, 0, 1, null, 0);
            const b = c_abi.egraph_add_node(h, 0, 2, null, 0);
            const chs = [_]u32{ a, b };
            const s1 = c_abi.egraph_add_node(h, 2, 0, &chs, 2);
            const s2 = c_abi.egraph_add_node(h, 3, 0, &chs, 2);
            _ = c_abi.egraph_union(h, s1, s2);
            _ = c_abi.egraph_rebuild(h);
            const rts = [_]u32{s1};
            const costs = [_]f64{ 0.0, 0.0, 10.0, 4.0 };
            var er: c_abi.EGraphExtractResult = .{};
            _ = c_abi.egraph_extract_dag(h, &rts, 1, &costs, costs.len, &er);
            c_abi.egraph_extract_result_free(&er);
            var sp: ?[*]u8 = null;
            var sl: usize = 0;
            _ = c_abi.egraph_save_snapshot(h, &sp, &sl);
            const h2 = c_abi.egraph_load_snapshot(sp, sl).?;
            c_abi.egraph_bytes_free(sp, sl);
            c_abi.egraph_free(h2);
            c_abi.egraph_free(h);
            total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
        }
        const avg_us = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e3;
        try out.print("G11c.C-ABI End-to-End (+Extract+Snapshot):  {d:7.1} us\n", .{avg_us});
    }

    try out.print("\n--- G12 EGRPH02 Slotted Snapshot, Parallel 256L/512L Treewidth DP & Extended C-ABI ---\n", .{});

    // G12a: `EGRPH02` Slotted E-Graph Binary Snapshot (`save`, `sha256 verify`, `load`)
    {
        var seg = eg.SlottedEGraph.init(gpa);
        defer seg.deinit();
        for (0..128) |idx| {
            const s_i = eg.Slot.fromIndex(@intCast(100 + idx * 3));
            const s_j = eg.Slot.fromIndex(@intCast(101 + idx * 3));
            const s_k = eg.Slot.fromIndex(@intCast(102 + idx * 3));
            var a = try seg.add(.{ .op = 1, .payload = @intCast(idx), .direct_slots = &.{ s_i, s_j } });
            defer a.deinit(gpa);
            var b = try seg.add(.{ .op = 2, .payload = @intCast(idx), .direct_slots = &.{ s_j, s_k } });
            defer b.deinit(gpa);
            var m = try seg.add(.{ .op = 3, .children = &.{ a, b } });
            defer m.deinit(gpa);
            var sum_ij = try seg.add(.{ .op = 4, .binders = &.{ s_i, s_j }, .children = &.{m} });
            defer sum_ij.deinit(gpa);
            var sym1 = try seg.add(.{ .op = 5, .payload = @intCast(idx), .direct_slots = &.{ s_i, s_k } });
            defer sym1.deinit(gpa);
            var sym2 = try seg.add(.{ .op = 5, .payload = @intCast(idx), .direct_slots = &.{ s_k, s_i } });
            defer sym2.deinit(gpa);
            _ = try seg.unionApplied(sym1, sym2);
        }
        _ = try seg.rebuild();

        const runs: usize = 20;
        var save_ns: u64 = 0;
        var verify_ns: u64 = 0;
        var load_ns: u64 = 0;
        var snap_kb: f64 = 0.0;
        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            const bytes = try eg.saveSlottedSnapshot(gpa, &seg);
            const t1 = Io.Clock.awake.now(io);
            _ = try eg.verifySlottedSnapshot(bytes);
            const t2 = Io.Clock.awake.now(io);
            var restored = try eg.loadSlottedSnapshot(gpa, bytes);
            const t3 = Io.Clock.awake.now(io);
            snap_kb = @as(f64, @floatFromInt(bytes.len)) / 1024.0;
            restored.deinit();
            gpa.free(bytes);
            save_ns += elapsedNs(t0, t1);
            verify_ns += elapsedNs(t1, t2);
            load_ns += elapsedNs(t2, t3);
        }
        const rf: f64 = @floatFromInt(runs);
        try out.print("G12a.EGRPH02 Slotted Snapshot ({d:.1} KB):   save={d:.3} ms  sha256={d:.3} ms  load={d:.3} ms\n", .{
            snap_kb,
            @as(f64, @floatFromInt(save_ns)) / rf / 1e6,
            @as(f64, @floatFromInt(verify_ns)) / rf / 1e6,
            @as(f64, @floatFromInt(load_ns)) / rf / 1e6,
        });
    }

    // G12b: Parallel Treewidth DP Exact Multi-Root Extraction (256L & 512L 4-Branch IR, 1T vs 4T vs 8T!)
    {
        const DiamOp = union(enum) {
            inp: u16,
            shared_proj: [2]Id,
            alt_a: [2]Id,
            alt_b: [2]Id,
            branch_l: [1]Id,
            branch_r: [1]Id,
            join_step: [2]Id,
            pub fn children(self: *const @This()) []const Id {
                return switch (self.*) {
                    .inp => &.{},
                    .shared_proj, .alt_a, .alt_b, .join_step => |*c| c,
                    .branch_l, .branch_r => |*c| c,
                };
            }
            pub fn childrenMut(self: *@This()) []Id {
                return switch (self.*) {
                    .inp => &.{},
                    .shared_proj, .alt_a, .alt_b, .join_step => |*c| c,
                    .branch_l, .branch_r => |*c| c,
                };
            }
        };
        const DiamCost = struct {
            pub const Cost = f64;
            pub fn nodeCost(_: *const @This(), n: *const DiamOp) f64 {
                return switch (n.*) {
                    .inp => 0.0,
                    .shared_proj => 6.0,
                    .alt_a, .alt_b => 5.0,
                    .branch_l, .branch_r => 2.0,
                    .join_step => 3.0,
                };
            }
        };
        const cf = DiamCost{};
        const pool4 = try eg.parallel.ParallelPool.init(gpa, 4);
        defer pool4.deinit();
        const pool8 = try eg.parallel.ParallelPool.init(gpa, 8);
        defer pool8.deinit();

        for ([_]usize{ 64, 128 }) |per_branch| {
            const n_branches: usize = 4;
            const total_layers = n_branches * per_branch;
            var g = EGraph(DiamOp, NoAnalysis).init(gpa);
            defer g.deinit();
            var roots: [n_branches]Id = undefined;
            for (0..n_branches) |br| {
                var h = try g.add(.{ .inp = @intCast(br * 1000) });
                for (0..per_branch) |layer| {
                    const w = try g.add(.{ .inp = @intCast(br * 1000 + layer + 1) });
                    const sp = try g.add(.{ .shared_proj = .{ h, w } });
                    const aa = try g.add(.{ .alt_a = .{ h, w } });
                    const ab = try g.add(.{ .alt_b = .{ h, w } });
                    const bl_s = try g.add(.{ .branch_l = .{sp} });
                    const bl_a = try g.add(.{ .branch_l = .{aa} });
                    _ = try g.union_(bl_s, bl_a);
                    const br_s = try g.add(.{ .branch_r = .{sp} });
                    const br_b = try g.add(.{ .branch_r = .{ab} });
                    _ = try g.union_(br_s, br_b);
                    h = try g.add(.{ .join_step = .{ bl_s, br_s } });
                }
                roots[br] = h;
            }
            _ = try g.rebuild();

            const runs: usize = 5;
            var ns1: u64 = 0;
            var ns4: u64 = 0;
            var ns8: u64 = 0;
            var last_cost: f64 = 0;
            var last_tw: usize = 0;
            var last_st: usize = 0;
            for (0..runs) |_| {
                const t0 = Io.Clock.awake.now(io);
                var r1 = try eg.extractTreewidthOptimal(DiamOp, NoAnalysis, DiamCost, gpa, &g, &cf, &roots, .{});
                const t1 = Io.Clock.awake.now(io);
                var r4 = try eg.extractTreewidthOptimalParallel(DiamOp, NoAnalysis, DiamCost, gpa, &g, &cf, &roots, pool4, .{});
                const t2 = Io.Clock.awake.now(io);
                var r8 = try eg.extractTreewidthOptimalParallel(DiamOp, NoAnalysis, DiamCost, gpa, &g, &cf, &roots, pool8, .{});
                const t3 = Io.Clock.awake.now(io);
                last_cost = r1.cost;
                last_tw = r1.treewidth;
                last_st = r1.max_bag_states;
                r1.deinit(gpa);
                r4.deinit(gpa);
                r8.deinit(gpa);
                ns1 += elapsedNs(t0, t1);
                ns4 += elapsedNs(t1, t2);
                ns8 += elapsedNs(t2, t3);
            }
            const rf: f64 = @floatFromInt(runs);
            try out.print("G12b.{d:3}L Treewidth DP (1T / 4T / 8T):      {d:6.3} / {d:6.3} / {d:6.3} ms  (cost={d:.1}, tw={}, max_st={})\n", .{
                total_layers,
                @as(f64, @floatFromInt(ns1)) / rf / 1e6,
                @as(f64, @floatFromInt(ns4)) / rf / 1e6,
                @as(f64, @floatFromInt(ns8)) / rf / 1e6,
                last_cost,
                last_tw,
                last_st,
            });
        }
    }

    // G12c: Extended C99 ABI (`extract_optimal` + 3D `extract_multi_budget` + `extract_treewidth` + `verify_snapshot`)
    {
        const c_abi = eg.c_abi;
        const h = c_abi.egraph_new().?;
        defer c_abi.egraph_free(h);
        var cur = c_abi.egraph_add_node(h, 0, 0, null, 0);
        for (0..8) |_| {
            const ch = [_]u32{cur};
            const a = c_abi.egraph_add_node(h, 1, 0, &ch, 1);
            const b = c_abi.egraph_add_node(h, 2, 0, &ch, 1);
            const c = c_abi.egraph_add_node(h, 3, 0, &ch, 1);
            const d = c_abi.egraph_add_node(h, 4, 0, &ch, 1);
            _ = c_abi.egraph_union(h, a, b);
            _ = c_abi.egraph_union(h, a, c);
            _ = c_abi.egraph_union(h, a, d);
            cur = a;
        }
        _ = c_abi.egraph_rebuild(h);
        const rts = [_]u32{cur};
        const costs = [_]f64{ 0.0, 10.0, 11.0, 16.0, 24.0 };
        const res3d = [_]f64{ 0, 0, 0, 48, 64, 64, 20, 120, 64, 28, 80, 40, 12, 48, 16 };
        const mt = [_]f64{ 227, 560, 384 };
        const mn = [_]f64{ 48, 112, 64 };

        var sp: ?[*]u8 = null;
        var sl: usize = 0;
        _ = c_abi.egraph_save_snapshot(h, &sp, &sl);
        defer c_abi.egraph_bytes_free(sp, sl);

        const runs: usize = 20;
        var total_ns: u64 = 0;
        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var opt: c_abi.EGraphExtractResult = .{};
            _ = c_abi.egraph_extract_optimal(h, &rts, 1, &costs, costs.len, 10, &opt);
            c_abi.egraph_extract_result_free(&opt);
            var mb: c_abi.EGraphMultiBudgetResult = .{};
            _ = c_abi.egraph_extract_multi_budget(h, &rts, 1, &costs, costs.len, &res3d, 3, &mt, &mn, &mb);
            c_abi.egraph_multi_budget_result_free(&mb);
            var tw: c_abi.EGraphTreewidthResult = .{};
            _ = c_abi.egraph_extract_treewidth(h, &rts, 1, &costs, costs.len, 10, &tw);
            c_abi.egraph_treewidth_result_free(&tw);
            _ = c_abi.egraph_verify_snapshot(sp, sl);
            total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
        }
        const avg_us = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e3;
        try out.print("G12c.Extended C-ABI (Opt+3DMB+TW+Verify):   {d:7.1} us\n", .{avg_us});
    }

    try out.print("\n--- G13 Cost-Guided GuidedRunner, Incremental 256-Binder Slotted & CLI Exact Extraction ---\n", .{});

    // G13a: Cost-Guided Beam-Pruned `GuidedRunner` vs Unguided `Runner` on AC/Distributive blowup
    {
        const AlgOp = union(enum) {
            num: i64,
            sym: u8,
            add: [2]Id,
            mul: [2]Id,
            pub fn children(self: *const @This()) []const Id {
                return switch (self.*) {
                    .num, .sym => &.{},
                    .add, .mul => |*c| c,
                };
            }
            pub fn childrenMut(self: *@This()) []Id {
                return switch (self.*) {
                    .num, .sym => &.{},
                    .add, .mul => |*c| c,
                };
            }
        };
        const PB = PatternBuilder(AlgOp);
        const RW = Rewrite(AlgOp, NoAnalysis);

        var pb_add0 = PB.init(gpa);
        defer pb_add0.deinit();
        _ = try pb_add0.node(.{ .add = .{ try pb_add0.variable(0), try pb_add0.node(.{ .num = 0 }) } });
        var p_add0 = try pb_add0.buildOwned();
        defer p_add0.deinit(gpa);

        var pb_x = PB.init(gpa);
        defer pb_x.deinit();
        _ = try pb_x.variable(0);
        var p_x = try pb_x.buildOwned();
        defer p_x.deinit(gpa);

        var pb_mul0 = PB.init(gpa);
        defer pb_mul0.deinit();
        _ = try pb_mul0.node(.{ .mul = .{ try pb_mul0.variable(0), try pb_mul0.node(.{ .num = 0 }) } });
        var p_mul0 = try pb_mul0.buildOwned();
        defer p_mul0.deinit(gpa);

        var pb_z = PB.init(gpa);
        defer pb_z.deinit();
        _ = try pb_z.node(.{ .num = 0 });
        var p_z = try pb_z.buildOwned();
        defer p_z.deinit(gpa);

        var pb_mul1 = PB.init(gpa);
        defer pb_mul1.deinit();
        _ = try pb_mul1.node(.{ .mul = .{ try pb_mul1.variable(0), try pb_mul1.node(.{ .num = 1 }) } });
        var p_mul1 = try pb_mul1.buildOwned();
        defer p_mul1.deinit(gpa);

        var pb_ca_l = PB.init(gpa);
        defer pb_ca_l.deinit();
        _ = try pb_ca_l.node(.{ .add = .{ try pb_ca_l.variable(0), try pb_ca_l.variable(1) } });
        var p_ca_l = try pb_ca_l.buildOwned();
        defer p_ca_l.deinit(gpa);

        var pb_ca_r = PB.init(gpa);
        defer pb_ca_r.deinit();
        _ = try pb_ca_r.node(.{ .add = .{ try pb_ca_r.variable(1), try pb_ca_r.variable(0) } });
        var p_ca_r = try pb_ca_r.buildOwned();
        defer p_ca_r.deinit(gpa);

        var pb_aa_l = PB.init(gpa);
        defer pb_aa_l.deinit();
        {
            const a = try pb_aa_l.variable(0);
            const b = try pb_aa_l.variable(1);
            const c = try pb_aa_l.variable(2);
            const ab = try pb_aa_l.node(.{ .add = .{ a, b } });
            _ = try pb_aa_l.node(.{ .add = .{ ab, c } });
        }
        var p_aa_l = try pb_aa_l.buildOwned();
        defer p_aa_l.deinit(gpa);

        var pb_aa_r = PB.init(gpa);
        defer pb_aa_r.deinit();
        {
            const a = try pb_aa_r.variable(0);
            const b = try pb_aa_r.variable(1);
            const c = try pb_aa_r.variable(2);
            const bc = try pb_aa_r.node(.{ .add = .{ b, c } });
            _ = try pb_aa_r.node(.{ .add = .{ a, bc } });
        }
        var p_aa_r = try pb_aa_r.buildOwned();
        defer p_aa_r.deinit(gpa);

        var pb_d_l = PB.init(gpa);
        defer pb_d_l.deinit();
        {
            const a = try pb_d_l.variable(0);
            const b = try pb_d_l.variable(1);
            const c = try pb_d_l.variable(2);
            const bc = try pb_d_l.node(.{ .add = .{ b, c } });
            _ = try pb_d_l.node(.{ .mul = .{ a, bc } });
        }
        var p_d_l = try pb_d_l.buildOwned();
        defer p_d_l.deinit(gpa);

        var pb_d_r = PB.init(gpa);
        defer pb_d_r.deinit();
        {
            const a = try pb_d_r.variable(0);
            const b = try pb_d_r.variable(1);
            const c = try pb_d_r.variable(2);
            const ab = try pb_d_r.node(.{ .mul = .{ a, b } });
            const ac = try pb_d_r.node(.{ .mul = .{ a, c } });
            _ = try pb_d_r.node(.{ .add = .{ ab, ac } });
        }
        var p_d_r = try pb_d_r.buildOwned();
        defer p_d_r.deinit(gpa);

        const rules = [_]RW{
            RW.init("add-zero", p_add0.asPattern(), p_x.asPattern()),
            RW.init("mul-zero", p_mul0.asPattern(), p_z.asPattern()),
            RW.init("mul-one", p_mul1.asPattern(), p_x.asPattern()),
            RW.init("comm-add", p_ca_l.asPattern(), p_ca_r.asPattern()),
            RW.init("assoc-add", p_aa_l.asPattern(), p_aa_r.asPattern()),
            RW.init("distrib", p_d_l.asPattern(), p_d_r.asPattern()),
        };
        const budgets = [_]eg.GuidedRuleBudget{
            .{ .priority = 10, .max_matches_per_iter = 0 },
            .{ .priority = 10, .max_matches_per_iter = 0 },
            .{ .priority = 10, .max_matches_per_iter = 0 },
            .{ .priority = -5, .max_matches_per_iter = 1 },
            .{ .priority = -5, .max_matches_per_iter = 1 },
            .{ .priority = -8, .max_matches_per_iter = 1 },
        };

        const buildFn = struct {
            fn f(g: *EGraph(AlgOp, NoAnalysis)) !Id {
                const z = try g.add(.{ .num = 0 });
                const one = try g.add(.{ .num = 1 });
                var terms: [6]Id = undefined;
                for (0..6) |i| {
                    const s = try g.add(.{ .sym = @intCast(i) });
                    const s1 = try g.add(.{ .mul = .{ s, one } });
                    terms[i] = try g.add(.{ .add = .{ s1, z } });
                }
                const s01 = try g.add(.{ .add = .{ terms[0], terms[1] } });
                const s23 = try g.add(.{ .add = .{ terms[2], terms[3] } });
                const s0123 = try g.add(.{ .add = .{ s01, s23 } });
                const prod = try g.add(.{ .mul = .{ s0123, s0123 } });
                const dead = try g.add(.{ .mul = .{ prod, z } });
                const keep = try g.add(.{ .add = .{ terms[4], terms[5] } });
                const root = try g.add(.{ .add = .{ keep, dead } });
                _ = try g.rebuild();
                return root;
            }
        }.f;

        const cf = AstSize(AlgOp){};
        const runs: usize = 10;
        var u_ns: u64 = 0;
        var g_ns: u64 = 0;
        var u_nodes: usize = 0;
        var g_nodes: usize = 0;
        var g_pruned: usize = 0;
        for (0..runs) |_| {
            var gu = EGraph(AlgOp, NoAnalysis).init(gpa);
            const ru_root = try buildFn(&gu);
            const t0 = Io.Clock.awake.now(io);
            var ru = try Runner(AlgOp, NoAnalysis).init(.{ .iter_limit = 6, .node_limit = 10_000, .scheduler = .simple }).run(&gu, &rules);
            u_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            u_nodes = ru.egraph_nodes;
            ru.deinit(gpa);
            var u_ext = try TreeExtractor(AlgOp, NoAnalysis, AstSize(AlgOp)).init(gpa, &gu, &cf);
            const u_cost = u_ext.bestCost(ru_root) orelse return error.G13MissingExtraction;
            u_ext.deinit();
            if (u_cost != 3) return error.G13UnexpectedCost;
            gu.deinit();

            var gg = EGraph(AlgOp, NoAnalysis).init(gpa);
            const rg_root = try buildFn(&gg);
            const t1 = Io.Clock.awake.now(io);
            const rg = try eg.GuidedRunner(AlgOp, NoAnalysis, AstSize(AlgOp)).init(&cf, .{
                .iter_limit = 6,
                .node_limit = 10_000,
                .beam_width = 12,
                .keep_top_k_per_class = 2,
                .prune_cost_factor = 1.5,
                .preserve_roots = &.{rg_root},
            }).run(&gg, &rules, &budgets);
            g_ns += elapsedNs(t1, Io.Clock.awake.now(io));
            g_nodes = rg.final_nodes;
            g_pruned = rg.nodes_pruned;
            var g_ext = try TreeExtractor(AlgOp, NoAnalysis, AstSize(AlgOp)).init(gpa, &gg, &cf);
            const g_cost = g_ext.bestCost(rg_root) orelse return error.G13MissingExtraction;
            g_ext.deinit();
            if (g_cost != u_cost or g_nodes * 5 > u_nodes) return error.G13GuidanceRegression;
            gg.deinit();
        }
        const rf: f64 = @floatFromInt(runs);
        const u_ms = @as(f64, @floatFromInt(u_ns)) / rf / 1e6;
        const g_ms = @as(f64, @floatFromInt(g_ns)) / rf / 1e6;
        try out.print("G13a.GuidedRunner vs Unguided (AC+Dist):   {d:6.3} ms vs {d:6.3} ms  ({d:.1}x faster, nodes {} vs {}, pruned={}, cost=3 both)\n", .{
            g_ms, u_ms, u_ms / @max(g_ms, 1e-6), g_nodes, u_nodes, g_pruned,
        });
    }

    // G13b: Incremental 256-Binder Slotted E-Graph Kronecker + Beta/Eta Saturation
    {
        const runs: usize = 5;
        var total_ns: u64 = 0;
        var total_merges: usize = 0;
        var total_touched: usize = 0;
        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var seg = eg.SlottedEGraph.init(gpa);
            for (0..256) |k| {
                const si = eg.Slot.fromIndex(@intCast(1000 + k * 3));
                const sj = eg.Slot.fromIndex(@intCast(1001 + k * 3));
                const sm = eg.Slot.fromIndex(@intCast(1002 + k * 3));
                var d = try seg.add(.{ .op = 11, .direct_slots = &.{ si, sj } });
                defer d.deinit(gpa);
                var a = try seg.add(.{ .op = 10, .payload = @intCast(k), .direct_slots = &.{ si, sm } });
                defer a.deinit(gpa);
                var m = try seg.add(.{ .op = 12, .children = &.{ d, a } });
                defer m.deinit(gpa);
                var s = try seg.add(.{ .op = 13, .binders = &.{si}, .children = &.{m} });
                s.deinit(gpa);
            }
            const mk = try seg.contractKroneckerStep(13, 12, 11);
            // 256 alpha-equivalent identity lambdas applied to distinct free variables.
            for (0..256) |k| {
                const x = eg.Slot.fromIndex(5000);
                const f = eg.Slot.fromIndex(6000 + k);
                var vx = try seg.add(.{ .op = 21, .direct_slots = &.{x} });
                defer vx.deinit(gpa);
                var vf = try seg.add(.{ .op = 21, .payload = @intCast(k + 1), .direct_slots = &.{f} });
                defer vf.deinit(gpa);
                var lam = try seg.add(.{ .op = 22, .binders = &.{x}, .children = &.{vx} });
                defer lam.deinit(gpa);
                var app = try seg.add(.{ .op = 23, .children = &.{ lam, vf } });
                app.deinit(gpa);
            }
            const ml = try seg.betaEtaSaturate(21, 22, 23, 4);
            if (mk < 256 or ml < 256) return error.G13IncompleteBinderReduction;
            total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            total_merges = mk + ml;
            total_touched = seg.rebuild_classes_touched;
            seg.deinit();
        }
        const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print("G13b.256-Einsum+256-Lambda (Inc):          {d:6.3} ms  (merges={}, classes_touched={})\n", .{
            avg_ms, total_merges, total_touched,
        });
    }

    // G13b delta locality: identical local mutation in a 4k-class graph, versus full repair.
    {
        const Pair = struct { a: eg.AppliedId, b: eg.AppliedId };
        const build = struct {
            fn f(seg: *eg.SlottedEGraph, allocator: Allocator) !Pair {
                const slot = eg.Slot.fromIndex(50);
                for (0..4096) |k| {
                    var app = try seg.add(.{ .op = 99, .payload = @intCast(k), .direct_slots = &.{slot} });
                    app.deinit(allocator);
                }
                var a = try seg.add(.{ .op = 99, .payload = 0, .direct_slots = &.{slot} });
                errdefer a.deinit(allocator);
                const b = try seg.add(.{ .op = 99, .payload = 4096, .direct_slots = &.{slot} });
                return .{ .a = a, .b = b };
            }
        }.f;
        const runs: usize = 5;
        var delta_ns: u64 = 0;
        var full_ns: u64 = 0;
        var delta_touched: usize = 0;
        var full_touched: usize = 0;
        for (0..runs) |_| {
            var delta = eg.SlottedEGraph.init(gpa);
            defer delta.deinit();
            var full = eg.SlottedEGraph.init(gpa);
            defer full.deinit();
            var dp = try build(&delta, gpa);
            defer dp.a.deinit(gpa);
            defer dp.b.deinit(gpa);
            var fp = try build(&full, gpa);
            defer fp.a.deinit(gpa);
            defer fp.b.deinit(gpa);
            const t0 = Io.Clock.awake.now(io);
            _ = try delta.unionApplied(dp.a, dp.b);
            _ = try delta.rebuild();
            const t1 = Io.Clock.awake.now(io);
            _ = try full.unionApplied(fp.a, fp.b);
            _ = try full.rebuildAll();
            const t2 = Io.Clock.awake.now(io);
            delta_ns += elapsedNs(t0, t1);
            full_ns += elapsedNs(t1, t2);
            delta_touched = delta.rebuild_classes_touched;
            full_touched = full.rebuild_classes_touched;
            if (delta_touched > 2 or full_touched < 4096 or
                !try delta.areEquiv(dp.a, dp.b) or !try full.areEquiv(fp.a, fp.b)) return error.G13DeltaRegression;
        }
        const rf: f64 = @floatFromInt(runs);
        try out.print("G13b.Local delta vs full rebuild (4k cls): {d:6.1} vs {d:6.1} us  (touched {} vs {})\n", .{
            @as(f64, @floatFromInt(delta_ns)) / rf / 1e3,
            @as(f64, @floatFromInt(full_ns)) / rf / 1e3,
            delta_touched,
            full_touched,
        });
    }

    // G13c: CLI DSL Multi-Pass Exact Extraction (`extract-treewidth` + 2D `extract-budget` + `EGRPH02`)
    {
        const script = @embedFile("dsl/compiler_multipass.eg");
        const runs: usize = 30;
        var total_ns: u64 = 0;
        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var sess = eg.dsl.DslSession.init(gpa);
            var buf: std.ArrayList(u8) = .empty;
            try sess.evalSource(script, &buf);
            buf.deinit(gpa);
            sess.deinit();
            total_ns += elapsedNs(t0, Io.Clock.awake.now(io));
        }
        const avg_us = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e3;
        try out.print("G13c.CLI DSL (TW + 2D Budget + EGRPH02):   {d:6.1} us\n", .{avg_us});
    }

    try @import("g14.zig").run(gpa, io, out);
    try @import("g15.zig").run(gpa, io, out);
    try @import("g16.zig").run(gpa, io, out);
    try @import("g17.zig").run(gpa, io, out);
    try @import("g18.zig").run(gpa, io, out);
    try @import("g19.zig").run(gpa, io, out);
    try @import("g20.zig").run(gpa, io, out);
    try @import("g21.zig").run(gpa, io, out);
    try @import("g22.zig").run(gpa, io, out);
    try @import("g23.zig").run(gpa, io, out);
    try @import("g24.zig").run(gpa, io, out);
    try @import("g25.zig").run(gpa, io, out);
    try @import("g26.zig").run(gpa, io, out);
    try @import("g27.zig").run(gpa, io, out);
    try @import("g28.zig").run(gpa, io, out);
    try @import("g29.zig").run(gpa, io, out);
    try out.flush();
}
