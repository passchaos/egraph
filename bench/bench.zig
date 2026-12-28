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
const Rewrite = eg.Rewrite;
const Runner = eg.Runner;
const AstSize = eg.AstSize;
const MeasuredCost = eg.MeasuredCost;
const TreeExtractor = eg.TreeExtractor;
const DagExtractor = eg.DagExtractor;

const Math = union(enum) {
    num: i64,
    sym: u16,
    add: [2]Id,
    mul: [2]Id,
    div: [2]Id,
    shl: [2]Id,

    pub fn children(self: *const Math) []const Id {
        return switch (self.*) {
            .num, .sym => &.{},
            .add => |*c| c,
            .mul => |*c| c,
            .div => |*c| c,
            .shl => |*c| c,
        };
    }

    pub fn childrenMut(self: *Math) []Id {
        return switch (self.*) {
            .num, .sym => &.{},
            .add => |*c| c,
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
            .mul => |c| blk: {
                const a = egraph.classData(c[0]).* orelse break :blk null;
                const b = egraph.classData(c[1]).* orelse break :blk null;
                break :blk std.math.mul(i64, a, b) catch null;
            },
            .div => |c| blk: {
                const a = egraph.classData(c[0]).* orelse break :blk null;
                const b = egraph.classData(c[1]).* orelse break :blk null;
                if (b == 0 or @rem(a, b) != 0) break :blk null;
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

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var stdout_buf: [4096]u8 = undefined;
    var stdout_writer_impl: Io.File.Writer = .init(.stdout(), io, &stdout_buf);
    const out = &stdout_writer_impl.interface;

    try out.print("=== egraph Zig 0.16.0 Microbenchmarks ===\n", .{});

    // Benchmark 1: Add + Hashcons (10,000 nodes)
    {
        const n_nodes: usize = 10_000;
        const iters: usize = 20;
        var total_ns: u64 = 0;

        for (0..iters) |_| {
            var g = EGraph(Math, NoAnalysis).init(gpa);
            defer g.deinit();

            const t0 = Io.Clock.awake.now(io);
            var prev = try g.add(.{ .sym = 0 });
            for (1..n_nodes) |i| {
                const s = try g.add(.{ .sym = @intCast(i & 0xFF) });
                prev = try g.add(.{ .add = .{ prev, s } });
            }
            const t1 = Io.Clock.awake.now(io);
            total_ns += elapsedNs(t0, t1);
            std.mem.doNotOptimizeAway(prev);
        }
        const avg_us = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(iters)) / 1e3;
        const ns_per_node = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(iters * n_nodes));
        try out.print("1. add + hashcons (10k nodes):            {d:8.2} us/run  ({d:6.1} ns/node)\n", .{ avg_us, ns_per_node });
    }

    // Benchmark 2: Deep Congruence Closure Chain (2,000-deep cascade)
    {
        const depth: usize = 2_000;
        const iters: usize = 50;
        var total_ns: u64 = 0;

        for (0..iters) |_| {
            var g = EGraph(Math, NoAnalysis).init(gpa);
            defer g.deinit();

            var a = try g.add(.{ .sym = 1 });
            var b = try g.add(.{ .sym = 2 });
            const c = try g.add(.{ .sym = 3 });
            const a0 = a;
            const b0 = b;
            for (0..depth) |_| {
                a = try g.add(.{ .add = .{ a, c } });
                b = try g.add(.{ .add = .{ b, c } });
            }

            const t0 = Io.Clock.awake.now(io);
            _ = try g.union_(a0, b0);
            const merges = try g.rebuild();
            const t1 = Io.Clock.awake.now(io);
            total_ns += elapsedNs(t0, t1);
            std.mem.doNotOptimizeAway(merges);
        }
        const avg_us = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(iters)) / 1e3;
        const ns_per_merge = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(iters * depth));
        try out.print("2. union + rebuild (2k congruence chain): {d:8.2} us/run  ({d:6.1} ns/merge)\n", .{ avg_us, ns_per_merge });
    }

    // Benchmark 3: Equality Saturation + Tree Extraction on ((x * 2) / 2) + ((y * 2) / 2)
    {
        const v0: Id = .fromIndex(0);
        const v1: Id = .fromIndex(1);
        const v2: Id = .fromIndex(2);

        const rules = [_]Rewrite(Math, ConstantFold){
            Rewrite(Math, ConstantFold).init(
                "mul-two-shl",
                Pattern(Math).fromSlice(&.{
                    .{ .variable = .fromIndex(0) },
                    .{ .enode = .{ .num = 2 } },
                    .{ .enode = .{ .mul = .{ v0, v1 } } },
                }),
                Pattern(Math).fromSlice(&.{
                    .{ .variable = .fromIndex(0) },
                    .{ .enode = .{ .num = 1 } },
                    .{ .enode = .{ .shl = .{ v0, v1 } } },
                }),
            ),
            Rewrite(Math, ConstantFold).init(
                "mul-div-assoc",
                Pattern(Math).fromSlice(&.{
                    .{ .variable = .fromIndex(0) },
                    .{ .variable = .fromIndex(1) },
                    .{ .variable = .fromIndex(2) },
                    .{ .enode = .{ .mul = .{ v0, v1 } } },
                    .{ .enode = .{ .div = .{ .fromIndex(3), v2 } } },
                }),
                Pattern(Math).fromSlice(&.{
                    .{ .variable = .fromIndex(0) },
                    .{ .variable = .fromIndex(1) },
                    .{ .variable = .fromIndex(2) },
                    .{ .enode = .{ .div = .{ v1, v2 } } },
                    .{ .enode = .{ .mul = .{ v0, .fromIndex(3) } } },
                }),
            ),
            Rewrite(Math, ConstantFold).init(
                "mul-one",
                Pattern(Math).fromSlice(&.{
                    .{ .variable = .fromIndex(0) },
                    .{ .enode = .{ .num = 1 } },
                    .{ .enode = .{ .mul = .{ v0, v1 } } },
                }),
                Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
            ),
            Rewrite(Math, ConstantFold).init(
                "mul-comm",
                Pattern(Math).fromSlice(&.{
                    .{ .variable = .fromIndex(0) },
                    .{ .variable = .fromIndex(1) },
                    .{ .enode = .{ .mul = .{ v0, v1 } } },
                }),
                Pattern(Math).fromSlice(&.{
                    .{ .variable = .fromIndex(0) },
                    .{ .variable = .fromIndex(1) },
                    .{ .enode = .{ .mul = .{ v1, v0 } } },
                }),
            ),
            Rewrite(Math, ConstantFold).init(
                "add-comm",
                Pattern(Math).fromSlice(&.{
                    .{ .variable = .fromIndex(0) },
                    .{ .variable = .fromIndex(1) },
                    .{ .enode = .{ .add = .{ v0, v1 } } },
                }),
                Pattern(Math).fromSlice(&.{
                    .{ .variable = .fromIndex(0) },
                    .{ .variable = .fromIndex(1) },
                    .{ .enode = .{ .add = .{ v1, v0 } } },
                }),
            ),
        };

        const iters: usize = 200;
        var total_ns: u64 = 0;

        for (0..iters) |_| {
            const t0 = Io.Clock.awake.now(io);
            var g = EGraph(Math, ConstantFold).init(gpa);
            defer g.deinit();

            const x = try g.add(.{ .sym = 1 });
            const y = try g.add(.{ .sym = 2 });
            const two = try g.add(.{ .num = 2 });
            const xm = try g.add(.{ .mul = .{ x, two } });
            const xd = try g.add(.{ .div = .{ xm, two } });
            const ym = try g.add(.{ .mul = .{ y, two } });
            const yd = try g.add(.{ .div = .{ ym, two } });
            const root = try g.add(.{ .add = .{ xd, yd } });

            const runner = Runner(Math, ConstantFold).init(.{
                .iter_limit = 15,
                .node_limit = 1_000,
                .scheduler = .{ .backoff = .{ .match_limit = 64, .ban_length = 2 } },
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
            std.mem.doNotOptimizeAway(best.cost);
        }
        const avg_us = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(iters)) / 1e3;
        try out.print("3. algebraic saturate + TreeExtract:      {d:8.2} us/run\n", .{avg_us});
    }

    // Benchmark 4: ML Transformer Block Fusion + Exact Measured-Latency DagExtractor
    {
        const iters: usize = 500;
        var total_ns: u64 = 0;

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
                    .fused_rms_linear_bias_silu_res => 20.0,
                    .flash_attention => 35.0,
                };
            }
        };
        measured.setFallback(cost_cb.f, null);

        for (0..iters) |_| {
            const t0 = Io.Clock.awake.now(io);
            var g = EGraph(TensorNode, NoAnalysis).init(gpa);
            defer g.deinit();

            const x = try g.add(TensorNode.leaf(0));
            const wn = try g.add(TensorNode.leaf(1));
            const wg = try g.add(TensorNode.leaf(2));
            const wu = try g.add(TensorNode.leaf(3));
            const q = try g.add(TensorNode.leaf(4));
            const k = try g.add(TensorNode.leaf(5));
            const v = try g.add(TensorNode.leaf(6));

            // Shared norm feeding gate + up projections
            const norm = try g.add(TensorNode.make(.rms_norm, &.{ x, wn }));
            const gate = try g.add(TensorNode.make(.linear, &.{ norm, wg }));
            const up = try g.add(TensorNode.make(.linear, &.{ norm, wu }));
            _ = try g.addEquivalent(gate, TensorNode.make(.fused_rms_linear, &.{ x, wn, wg }));
            _ = try g.addEquivalent(up, TensorNode.make(.fused_rms_linear, &.{ x, wn, wu }));
            const swiglu = try g.add(TensorNode.make(.mul, &.{ gate, up }));

            // Attention chain + FlashAttention macro candidate
            const kt = try g.add(TensorNode.make(.transpose, &.{k}));
            const qk = try g.add(TensorNode.make(.matmul, &.{ q, kt }));
            const sm = try g.add(TensorNode.make(.softmax, &.{qk}));
            const attn = try g.add(TensorNode.make(.matmul, &.{ sm, v }));
            _ = try g.addEquivalent(attn, TensorNode.make(.flash_attention, &.{ q, k, v }));

            const root = try g.add(TensorNode.make(.residual_add, &.{ attn, swiglu }));
            _ = try g.rebuild();

            const de = DagExtractor(TensorNode, NoAnalysis, MeasuredCost(TensorNode)).init(gpa, &g, &measured, .{});
            var res = try de.extract(root);
            defer res.deinit(gpa);

            const t1 = Io.Clock.awake.now(io);
            total_ns += elapsedNs(t0, t1);
            std.mem.doNotOptimizeAway(res.cost);
        }
        const avg_us = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(iters)) / 1e3;
        try out.print("4. ML Transformer build + Exact DagExtract:{d:7.2} us/run\n", .{avg_us});
    }

    try out.flush();
}
