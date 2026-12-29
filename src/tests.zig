const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;

const eg = @import("root.zig");
const Id = eg.Id;
const Var = eg.Var;
const UnionFind = eg.UnionFind;
const SmallIds = eg.SmallIds;
const DidMerge = eg.DidMerge;
const NoAnalysis = eg.NoAnalysis;
const EGraph = eg.EGraph;
const Pattern = eg.Pattern;
const PatternBuilder = eg.PatternBuilder;
const Rewrite = eg.Rewrite;
const Runner = eg.Runner;
const AstSize = eg.AstSize;
const AstDepth = eg.AstDepth;
const MeasuredCost = eg.MeasuredCost;
const TreeExtractor = eg.TreeExtractor;
const DagExtractor = eg.DagExtractor;

// ============================================================================
// 1. Symbolic Math Language + Constant Folding Analysis
// ============================================================================

const Math = union(enum) {
    num: i64,
    sym: u8,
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
                if (b == 0) break :blk null;
                if (a == std.math.minInt(i64) and b == -1) break :blk null;
                if (@rem(a, b) != 0) break :blk null;
                break :blk @divTrunc(a, b);
            },
            .shl => |c| blk: {
                const a = egraph.classData(c[0]).* orelse break :blk null;
                const b = egraph.classData(c[1]).* orelse break :blk null;
                if (b < 0 or b >= 63) break :blk null;
                const shift: u6 = @intCast(b);
                break :blk std.math.shl(i64, a, shift);
            },
        };
    }

    pub fn merge(a: *Data, b: Data) DidMerge {
        if (a.* == null and b != null) {
            a.* = b;
            return .left;
        }
        if (a.* != null and b == null) {
            return .right;
        }
        return .none;
    }

    pub fn modify(egraph: *EGraph(Math, ConstantFold), id: Id) Allocator.Error!void {
        if (egraph.classData(id).*) |val| {
            const num_id = try egraph.add(.{ .num = val });
            _ = try egraph.union_(id, num_id);
        }
    }
};

fn isVar0NonZero(egraph: *const EGraph(Math, ConstantFold), _: Id, subst: *const eg.Subst) bool {
    const id = subst.get(.fromIndex(0)) orelse return false;
    const val = egraph.classData(id).* orelse return false;
    return val != 0;
}

// ============================================================================
// Test 1: UnionFind basic + path compression + determinism
// ============================================================================

test "UnionFind: path compression and deterministic canonical roots" {
    var uf: UnionFind = .{};
    defer uf.deinit(testing.allocator);

    const a = try uf.makeSet(testing.allocator);
    const b = try uf.makeSet(testing.allocator);
    const c = try uf.makeSet(testing.allocator);
    const d = try uf.makeSet(testing.allocator);

    try testing.expectEqual(a, uf.unionRoots(b, a));
    try testing.expectEqual(c, uf.unionRoots(d, c));
    try testing.expectEqual(a, uf.unionRoots(c, a));

    try testing.expectEqual(a, uf.find(d));
    try testing.expectEqual(a, uf.findMut(d));
    try testing.expect(uf.isCanonical(a));
    try testing.expect(!uf.isCanonical(d));

    var copy = try uf.clone(testing.allocator);
    defer copy.deinit(testing.allocator);
    try testing.expectEqual(a, copy.find(d));
}

// ============================================================================
// Test 2: Hashconsing, deep congruence closure chains, determinism
// ============================================================================

test "EGraph: hashconsing and cascading congruence closure" {
    var g = EGraph(Math, NoAnalysis).init(testing.allocator);
    defer g.deinit();

    const a = try g.add(.{ .sym = 'a' });
    const b = try g.add(.{ .sym = 'b' });
    const c = try g.add(.{ .sym = 'c' });

    // O(1) hashcons deduplication
    const a_dup = try g.add(.{ .sym = 'a' });
    try testing.expectEqual(a, a_dup);

    // Build two deep isomorphic chains:
    //   f1 = (a + c), f2 = f1 * c, f3 = f2 + f1
    //   g1 = (b + c), g2 = g1 * c, g3 = g2 + g1
    const f1 = try g.add(.{ .add = .{ a, c } });
    const f2 = try g.add(.{ .mul = .{ f1, c } });
    const f3 = try g.add(.{ .add = .{ f2, f1 } });

    const g1 = try g.add(.{ .add = .{ b, c } });
    const g2 = try g.add(.{ .mul = .{ g1, c } });
    const g3 = try g.add(.{ .add = .{ g2, g1 } });

    try testing.expect(!g.areEquivalent(f3, g3));
    try testing.expect(try g.union_(a, b));
    try testing.expect(!g.clean);

    const merges = try g.rebuild();
    try testing.expect(merges >= 3);
    try testing.expect(g.clean);
    try g.checkInvariants();

    try testing.expect(g.areEquivalent(f1, g1));
    try testing.expect(g.areEquivalent(f2, g2));
    try testing.expect(g.areEquivalent(f3, g3));

    // Deterministic canonical root: smaller Id wins
    try testing.expectEqual(a, g.find(b));
    try testing.expectEqual(f3, g.find(g3));

    // Hashcons lookup finds canonicalized expression
    const found = try g.lookup(.{ .add = .{ b, c } });
    try testing.expectEqual(g.find(f1), found.?);
}

// ============================================================================
// Test 3: Cycles and zero-cost nodes in TreeExtractor & DagExtractor
// ============================================================================

test "Extractors: cycle-free extraction on cyclic e-graphs with zero-cost nodes" {
    const CycleLang = union(enum) {
        leaf: u32,
        wrap_zero: [1]Id,
        combine: [2]Id,

        pub fn children(self: *const @This()) []const Id {
            return switch (self.*) {
                .leaf => &.{},
                .wrap_zero => |*c| c,
                .combine => |*c| c,
            };
        }
        pub fn childrenMut(self: *@This()) []Id {
            return switch (self.*) {
                .leaf => &.{},
                .wrap_zero => |*c| c,
                .combine => |*c| c,
            };
        }
    };

    const ZeroWrapCost = struct {
        pub const Cost = usize;
        pub fn nodeCost(_: *const @This(), node: *const CycleLang) usize {
            return switch (node.*) {
                .leaf => 2,
                .wrap_zero => 0, // Zero-cost cycle hazard!
                .combine => 3,
            };
        }
    };

    var g = EGraph(CycleLang, NoAnalysis).init(testing.allocator);
    defer g.deinit();

    const x = try g.add(.{ .leaf = 1 });
    const wx = try g.add(.{ .wrap_zero = .{x} });
    const wwx = try g.add(.{ .wrap_zero = .{wx} });
    // Create self-cycle x == wrap_zero(x) and mutual cycle!
    _ = try g.union_(x, wx);
    _ = try g.union_(wx, wwx);

    const root = try g.add(.{ .combine = .{ x, x } });
    _ = try g.rebuild();
    try g.checkInvariants();

    const cost_fn = ZeroWrapCost{};

    // TreeExtractor must terminate cycle-free: combine(leaf, leaf) = 3 + 2 + 2 = 7
    var te = try TreeExtractor(CycleLang, NoAnalysis, ZeroWrapCost).init(testing.allocator, &g, &cost_fn);
    defer te.deinit();
    var tree_res = try te.extractBest(root);
    defer tree_res.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 7), tree_res.cost);
    try testing.expectEqual(@as(usize, 3), tree_res.expr.len());

    // DagExtractor must terminate cycle-free AND deduplicate shared `x`: 3 + 2 = 5!
    const de = DagExtractor(CycleLang, NoAnalysis, ZeroWrapCost).init(testing.allocator, &g, &cost_fn, .{});
    var dag_res = try de.extract(root);
    defer dag_res.deinit(testing.allocator);
    try testing.expect(dag_res.is_exact);
    try testing.expectEqual(@as(usize, 5), dag_res.cost);
    try testing.expectEqual(@as(usize, 2), dag_res.dag.len());
}

// ============================================================================
// Test 4: Algebraic Arithmetic + ConstantFold Analysis + BackoffScheduler
// ============================================================================

test "Equality Saturation: (x * 2) / 2 -> x with ConstantFold & BackoffScheduler" {
    var g = EGraph(Math, ConstantFold).init(testing.allocator);
    defer g.deinit();

    const x = try g.add(.{ .sym = 'x' });
    const two = try g.add(.{ .num = 2 });
    const mul = try g.add(.{ .mul = .{ x, two } });
    const root = try g.add(.{ .div = .{ mul, two } });

    // Also add a pure constant expression: (3 + 4) * 6 -> 42 via ConstantFold analysis!
    const three = try g.add(.{ .num = 3 });
    const four = try g.add(.{ .num = 4 });
    const six = try g.add(.{ .num = 6 });
    const sum34 = try g.add(.{ .add = .{ three, four } });
    const prod42 = try g.add(.{ .mul = .{ sum34, six } });

    // And a guarded conditional division: (3 + 4) / (3 + 4) -> 1 (guarded by non-zero analysis!)
    const self_div = try g.add(.{ .div = .{ sum34, sum34 } });

    _ = try g.rebuild();
    try testing.expectEqual(@as(?i64, 42), g.classData(prod42).*);

    // Comptime patterns (zero heap allocations!)
    const v0: Id = .fromIndex(0);
    const v1: Id = .fromIndex(1);
    const v2: Id = .fromIndex(2);

    const rules = [_]Rewrite(Math, ConstantFold){
        // ?a * 2 -> ?a << 1
        Rewrite(Math, ConstantFold).init(
            "mul-two-to-shl",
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
        // (?a * ?b) / ?c -> ?a * (?b / ?c)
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
        // ?a * 1 -> ?a
        Rewrite(Math, ConstantFold).init(
            "mul-one",
            Pattern(Math).fromSlice(&.{
                .{ .variable = .fromIndex(0) },
                .{ .enode = .{ .num = 1 } },
                .{ .enode = .{ .mul = .{ v0, v1 } } },
            }),
            Pattern(Math).fromSlice(&.{
                .{ .variable = .fromIndex(0) },
            }),
        ),
        // ?a * ?b -> ?b * ?a (commutativity — tests BackoffScheduler)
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
        // ?a + ?b -> ?b + ?a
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
        // Conditional guard: ?a / ?a -> 1 ONLY when Analysis proves ?a != 0!
        Rewrite(Math, ConstantFold).initConditional(
            "div-self-nonzero",
            Pattern(Math).fromSlice(&.{
                .{ .variable = .fromIndex(0) },
                .{ .enode = .{ .div = .{ v0, v0 } } },
            }),
            Pattern(Math).fromSlice(&.{
                .{ .enode = .{ .num = 1 } },
            }),
            isVar0NonZero,
        ),
    };

    const runner = Runner(Math, ConstantFold).init(.{
        .iter_limit = 20,
        .node_limit = 2_000,
        .io = testing.io,
        .scheduler = .{ .backoff = .{ .match_limit = 64, .ban_length = 2 } },
    });

    var report = try runner.run(&g, &rules);
    defer report.deinit(testing.allocator);

    try g.checkInvariants();
    try testing.expect(report.iterations >= 1);
    try testing.expect(g.areEquivalent(root, x));
    try testing.expectEqual(@as(?i64, 1), g.classData(self_div).*);

    const ast_size = AstSize(Math){};
    var extractor = try TreeExtractor(Math, ConstantFold, AstSize(Math)).init(testing.allocator, &g, &ast_size);
    defer extractor.deinit();

    var best_root = try extractor.extractBest(root);
    defer best_root.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), best_root.cost);
    try testing.expectEqual(Math{ .sym = 'x' }, best_root.expr.rootNode().*);

    var best_42 = try extractor.extractBest(prod42);
    defer best_42.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), best_42.cost);
    try testing.expectEqual(Math{ .num = 42 }, best_42.expr.rootNode().*);

    var best_div = try extractor.extractBest(self_div);
    defer best_div.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), best_div.cost);
    try testing.expectEqual(Math{ .num = 1 }, best_div.expr.rootNode().*);
}

// ============================================================================
// Test 5: ML Tensor-Graph Fusion + Measured-Latency DAG Extraction
//         (Transformer block: RMSNorm + Linear + Bias + SiLU + Residual &
//          FlashAttention + Shared Multi-Consumer Intermediates!)
// ============================================================================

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
    // Lowered / Fused Macro Kernel Candidates (coexisting in the same e-classes!)
    fused_rms_linear_bias_silu_res,
    fused_linear_bias_silu,
    fused_rms_linear,
    flash_attention,
};

const TensorNode = struct {
    op: TensorOp,
    tag: u16 = 0, // tensor ID or kernel variant ID
    args: SmallIds(6) = .{},

    pub fn leaf(tag: u16) TensorNode {
        return .{ .op = .input, .tag = tag, .args = .{} };
    }

    pub fn make(op: TensorOp, ids: []const Id) TensorNode {
        return .{ .op = op, .tag = 0, .args = SmallIds(6).init(ids) };
    }

    pub fn makeTagged(op: TensorOp, tag: u16, ids: []const Id) TensorNode {
        return .{ .op = op, .tag = tag, .args = SmallIds(6).init(ids) };
    }

    pub fn children(self: *const TensorNode) []const Id {
        return self.args.slice();
    }

    pub fn childrenMut(self: *TensorNode) []Id {
        return self.args.sliceMut();
    }
};

test "ML Tensor-Graph Fusion: Transformer block FlashAttention & Fused Epilogue racing" {
    var g = EGraph(TensorNode, NoAnalysis).init(testing.allocator);
    defer g.deinit();

    // Inputs
    const x = try g.add(TensorNode.leaf(0));
    const w_norm = try g.add(TensorNode.leaf(1));
    const w_lin = try g.add(TensorNode.leaf(2));
    const bias = try g.add(TensorNode.leaf(3));
    const q = try g.add(TensorNode.leaf(4));
    const k = try g.add(TensorNode.leaf(5));
    const v = try g.add(TensorNode.leaf(6));

    // Structural subgraph 1: residual + silu(linear(rms_norm(x, w_norm), w_lin) + bias)
    const norm = try g.add(TensorNode.make(.rms_norm, &.{ x, w_norm }));
    const lin = try g.add(TensorNode.make(.linear, &.{ norm, w_lin }));
    const biased = try g.add(TensorNode.make(.bias_add, &.{ lin, bias }));
    const act = try g.add(TensorNode.make(.silu, &.{biased}));
    const mlp_out = try g.add(TensorNode.make(.residual_add, &.{ act, x }));

    // Structural subgraph 2: softmax(Q @ K^T) @ V
    const kt = try g.add(TensorNode.make(.transpose, &.{k}));
    const qk = try g.add(TensorNode.make(.matmul, &.{ q, kt }));
    const probs = try g.add(TensorNode.make(.softmax, &.{qk}));
    const attn_out = try g.add(TensorNode.make(.matmul, &.{ probs, v }));

    // Combine attention + MLP output
    const block_out = try g.add(TensorNode.make(.residual_add, &.{ attn_out, mlp_out }));

    // Define fusion rewrite rules using PatternBuilder
    var pb_attn_lhs = PatternBuilder(TensorNode).init(testing.allocator);
    defer pb_attn_lhs.deinit();
    const pq = try pb_attn_lhs.variable(0);
    const pk = try pb_attn_lhs.variable(1);
    const pv = try pb_attn_lhs.variable(2);
    const pkt = try pb_attn_lhs.node(TensorNode.make(.transpose, &.{pk}));
    const pqk = try pb_attn_lhs.node(TensorNode.make(.matmul, &.{ pq, pkt }));
    const psm = try pb_attn_lhs.node(TensorNode.make(.softmax, &.{pqk}));
    _ = try pb_attn_lhs.node(TensorNode.make(.matmul, &.{ psm, pv }));
    var attn_lhs = try pb_attn_lhs.buildOwned();
    defer attn_lhs.deinit(testing.allocator);

    var pb_attn_rhs = PatternBuilder(TensorNode).init(testing.allocator);
    defer pb_attn_rhs.deinit();
    const rq = try pb_attn_rhs.variable(0);
    const rk = try pb_attn_rhs.variable(1);
    const rv = try pb_attn_rhs.variable(2);
    _ = try pb_attn_rhs.node(TensorNode.make(.flash_attention, &.{ rq, rk, rv }));
    var attn_rhs = try pb_attn_rhs.buildOwned();
    defer attn_rhs.deinit(testing.allocator);

    // Fusion rule: residual_add(silu(bias_add(linear(rms_norm(x, wn), wl), b)), r)
    //           -> fused_rms_linear_bias_silu_res(x, wn, wl, b, r)
    var pb_mlp_lhs = PatternBuilder(TensorNode).init(testing.allocator);
    defer pb_mlp_lhs.deinit();
    const px = try pb_mlp_lhs.variable(0);
    const pwn = try pb_mlp_lhs.variable(1);
    const pwl = try pb_mlp_lhs.variable(2);
    const pbias = try pb_mlp_lhs.variable(3);
    const pres = try pb_mlp_lhs.variable(4);
    const pnorm = try pb_mlp_lhs.node(TensorNode.make(.rms_norm, &.{ px, pwn }));
    const plin = try pb_mlp_lhs.node(TensorNode.make(.linear, &.{ pnorm, pwl }));
    const pba = try pb_mlp_lhs.node(TensorNode.make(.bias_add, &.{ plin, pbias }));
    const psilu = try pb_mlp_lhs.node(TensorNode.make(.silu, &.{pba}));
    _ = try pb_mlp_lhs.node(TensorNode.make(.residual_add, &.{ psilu, pres }));
    var mlp_lhs = try pb_mlp_lhs.buildOwned();
    defer mlp_lhs.deinit(testing.allocator);

    var pb_mlp_rhs = PatternBuilder(TensorNode).init(testing.allocator);
    defer pb_mlp_rhs.deinit();
    const rx = try pb_mlp_rhs.variable(0);
    const rwn = try pb_mlp_rhs.variable(1);
    const rwl = try pb_mlp_rhs.variable(2);
    const rbias = try pb_mlp_rhs.variable(3);
    const rres = try pb_mlp_rhs.variable(4);
    _ = try pb_mlp_rhs.node(TensorNode.make(.fused_rms_linear_bias_silu_res, &.{ rx, rwn, rwl, rbias, rres }));
    var mlp_rhs = try pb_mlp_rhs.buildOwned();
    defer mlp_rhs.deinit(testing.allocator);

    // Partial fusion alternative: silu(bias_add(linear(h, wl), b)) -> fused_linear_bias_silu(h, wl, b)
    var pb_part_lhs = PatternBuilder(TensorNode).init(testing.allocator);
    defer pb_part_lhs.deinit();
    const ph = try pb_part_lhs.variable(0);
    const pwl2 = try pb_part_lhs.variable(1);
    const pb2 = try pb_part_lhs.variable(2);
    const plin2 = try pb_part_lhs.node(TensorNode.make(.linear, &.{ ph, pwl2 }));
    const pba2 = try pb_part_lhs.node(TensorNode.make(.bias_add, &.{ plin2, pb2 }));
    _ = try pb_part_lhs.node(TensorNode.make(.silu, &.{pba2}));
    var part_lhs = try pb_part_lhs.buildOwned();
    defer part_lhs.deinit(testing.allocator);

    var pb_part_rhs = PatternBuilder(TensorNode).init(testing.allocator);
    defer pb_part_rhs.deinit();
    const rh = try pb_part_rhs.variable(0);
    const rwl2 = try pb_part_rhs.variable(1);
    const rb2 = try pb_part_rhs.variable(2);
    _ = try pb_part_rhs.node(TensorNode.make(.fused_linear_bias_silu, &.{ rh, rwl2, rb2 }));
    var part_rhs = try pb_part_rhs.buildOwned();
    defer part_rhs.deinit(testing.allocator);

    const rules = [_]Rewrite(TensorNode, NoAnalysis){
        Rewrite(TensorNode, NoAnalysis).init("flash-attn", attn_lhs.asPattern(), attn_rhs.asPattern()),
        Rewrite(TensorNode, NoAnalysis).init("fused-mlp-full", mlp_lhs.asPattern(), mlp_rhs.asPattern()),
        Rewrite(TensorNode, NoAnalysis).init("fused-linear-epilogue", part_lhs.asPattern(), part_rhs.asPattern()),
    };

    const runner = Runner(TensorNode, NoAnalysis).init(.{
        .iter_limit = 10,
        .node_limit = 1_000,
        .scheduler = .simple,
    });
    var report = try runner.run(&g, &rules);
    defer report.deinit(testing.allocator);
    try testing.expectEqual(eg.StopReason.saturated, report.stop_reason);
    try g.checkInvariants();

    // Attach measured GPU latencies (microseconds) using MeasuredCost!
    var measured = MeasuredCost(TensorNode).init(testing.allocator, 100.0);
    defer measured.deinit();

    const fallback = struct {
        fn opLatency(_: ?*anyopaque, node: *const TensorNode) f64 {
            return switch (node.op) {
                .input => 0.0,
                .rms_norm => 18.0,
                .linear => 42.0,
                .bias_add => 8.0,
                .silu => 9.0,
                .residual_add => 7.0,
                .transpose => 6.0,
                .matmul => 55.0,
                .softmax => 24.0,
                .mul => 6.0,
                .fused_linear_bias_silu => 46.0, // faster than 42+8+9=59
                .fused_rms_linear_bias_silu_res => 54.0, // faster than 18+46+7=71 and 18+42+8+9+7=84
                .fused_rms_linear => 52.0,
                .flash_attention => 62.0, // much faster than 6+55+24+55=140!
            };
        }
    };
    measured.setFallback(fallback.opLatency, null);

    // Override a specific measured kernel instance (e.g., benchmarked FlashAttention = 58.5 us)
    try measured.setCostCanonical(&g, TensorNode.make(.flash_attention, &.{ q, k, v }), 58.5);

    const dag_ext = DagExtractor(TensorNode, NoAnalysis, MeasuredCost(TensorNode)).init(
        testing.allocator,
        &g,
        &measured,
        .{},
    );
    var res = try dag_ext.extract(block_out);
    defer res.deinit(testing.allocator);

    try testing.expect(res.is_exact);
    // Expected optimal latency: flash_attention (58.5) + fused_rms_linear_bias_silu_res (54.0) + final residual_add (7.0) = 119.5 us
    try testing.expectApproxEqAbs(@as(f64, 119.5), res.cost, 1e-9);

    // Verify both macro kernels were chosen in the extracted DAG!
    var has_flash = false;
    var has_fused_mlp = false;
    for (res.dag.slice()) |n| {
        if (n.op == .flash_attention) has_flash = true;
        if (n.op == .fused_rms_linear_bias_silu_res) has_fused_mlp = true;
    }
    try testing.expect(has_flash);
    try testing.expect(has_fused_mlp);
}

test "ML DAG Extraction: shared multi-consumer intermediate (DagExtractor beats TreeExtractor)" {
    // Classic SwiGLU / Dual-Projection sharing trap:
    //   norm = rms_norm(x, w_norm)             [cost: 10.0 us]
    //   gate = linear(norm, w_gate)            [cost:  5.0 us]  vs  fused_rms_linear(x, w_norm, w_gate) [cost: 13.0 us]
    //   up   = linear(norm, w_up)              [cost:  5.0 us]  vs  fused_rms_linear(x, w_norm, w_up)   [cost: 13.0 us]
    //   out  = mul(gate, up)                   [cost:  2.0 us]
    //
    // Naive TreeExtractor evaluates gate & up independently:
    //   gate: fused (13) < unfused (5 + 10 = 15) -> picks fused (13)
    //   up:   fused (13) < unfused (5 + 10 = 15) -> picks fused (13)
    //   Total execution cost = 2 + 13 + 13 = 28.0 us!
    //
    // True DAG-aware DagExtractor shares `norm` across both projections:
    //   norm (10) + gate (5) + up (5) + mul (2) = 22.0 us!
    var g = EGraph(TensorNode, NoAnalysis).init(testing.allocator);
    defer g.deinit();

    const x = try g.add(TensorNode.leaf(0));
    const w_norm = try g.add(TensorNode.leaf(1));
    const w_gate = try g.add(TensorNode.leaf(2));
    const w_up = try g.add(TensorNode.leaf(3));

    const norm = try g.add(TensorNode.make(.rms_norm, &.{ x, w_norm }));
    const gate = try g.add(TensorNode.make(.linear, &.{ norm, w_gate }));
    const up = try g.add(TensorNode.make(.linear, &.{ norm, w_up }));

    // Add competing fused macro candidates directly via `addEquivalent`!
    _ = try g.addEquivalent(gate, TensorNode.make(.fused_rms_linear, &.{ x, w_norm, w_gate }));
    _ = try g.addEquivalent(up, TensorNode.make(.fused_rms_linear, &.{ x, w_norm, w_up }));

    const out = try g.add(TensorNode.make(.mul, &.{ gate, up }));
    _ = try g.rebuild();
    try g.checkInvariants();

    var measured = MeasuredCost(TensorNode).init(testing.allocator, 1.0);
    defer measured.deinit();
    const cost_cb = struct {
        fn f(_: ?*anyopaque, node: *const TensorNode) f64 {
            return switch (node.op) {
                .input => 0.0,
                .rms_norm => 10.0,
                .linear => 5.0,
                .fused_rms_linear => 13.0,
                .mul => 2.0,
                else => 100.0,
            };
        }
    };
    measured.setFallback(cost_cb.f, null);

    // 1. Naive TreeExtractor gets trapped at 28.0 us!
    var te = try TreeExtractor(TensorNode, NoAnalysis, MeasuredCost(TensorNode)).init(testing.allocator, &g, &measured);
    defer te.deinit();
    var tree_res = try te.extractBest(out);
    defer tree_res.deinit(testing.allocator);
    try testing.expectApproxEqAbs(@as(f64, 28.0), tree_res.cost, 1e-9);

    // 2. Exact Branch-and-Bound DagExtractor finds true global optimum 22.0 us!
    const exact_de = DagExtractor(TensorNode, NoAnalysis, MeasuredCost(TensorNode)).init(
        testing.allocator,
        &g,
        &measured,
        .{ .exact_state_budget = 10_000 },
    );
    var exact_res = try exact_de.extract(out);
    defer exact_res.deinit(testing.allocator);
    try testing.expect(exact_res.is_exact);
    try testing.expectApproxEqAbs(@as(f64, 22.0), exact_res.cost, 1e-9);

    // Verify `rms_norm` appears EXACTLY ONCE in the extracted DAG!
    var norm_count: usize = 0;
    var linear_count: usize = 0;
    var fused_count: usize = 0;
    for (exact_res.dag.slice()) |n| {
        if (n.op == .rms_norm) norm_count += 1;
        if (n.op == .linear) linear_count += 1;
        if (n.op == .fused_rms_linear) fused_count += 1;
    }
    try testing.expectEqual(@as(usize, 1), norm_count);
    try testing.expectEqual(@as(usize, 2), linear_count);
    try testing.expectEqual(@as(usize, 0), fused_count);

    // 3. Heuristic-only DagExtractor (exact_state_budget = 0 -> coordinated shared-subexpression swap!)
    //    MUST ALSO find the 22.0 us shared optimum!
    const heur_de = DagExtractor(TensorNode, NoAnalysis, MeasuredCost(TensorNode)).init(
        testing.allocator,
        &g,
        &measured,
        .{ .exact_state_budget = 0, .max_local_iters = 8 },
    );
    var heur_res = try heur_de.extract(out);
    defer heur_res.deinit(testing.allocator);
    try testing.expect(!heur_res.is_exact);
    try testing.expectApproxEqAbs(@as(f64, 22.0), heur_res.cost, 1e-9);

    // 4. Multi-root extraction (`gate` and `up` as separate outputs) shares `norm`: 10 + 5 + 5 = 20.0 us!
    var multi_res = try exact_de.extractMulti(&.{ gate, up });
    defer multi_res.deinit(testing.allocator);
    try testing.expect(multi_res.is_exact);
    try testing.expectApproxEqAbs(@as(f64, 20.0), multi_res.cost, 1e-9);
    try testing.expectEqual(@as(usize, 2), multi_res.dag.rootSlice().len);
}

// ============================================================================
// Test 6: Physics / Symbolic Expression Simplification (Elen-style!)
//         sin^2(q) + cos^2(q) -> 1, x * 0 -> 0, shared subexpression DAG!
// ============================================================================

const SymPhys = union(enum) {
    zero,
    one,
    var_id: u8,
    sin: [1]Id,
    cos: [1]Id,
    sq: [1]Id,
    add: [2]Id,
    mul: [2]Id,

    pub fn children(self: *const SymPhys) []const Id {
        return switch (self.*) {
            .zero, .one, .var_id => &.{},
            .sin => |*c| c,
            .cos => |*c| c,
            .sq => |*c| c,
            .add => |*c| c,
            .mul => |*c| c,
        };
    }

    pub fn childrenMut(self: *SymPhys) []Id {
        return switch (self.*) {
            .zero, .one, .var_id => &.{},
            .sin => |*c| c,
            .cos => |*c| c,
            .sq => |*c| c,
            .add => |*c| c,
            .mul => |*c| c,
        };
    }
};

const PhysCost = struct {
    pub const Cost = u64;
    pub fn nodeCost(_: *const @This(), node: *const SymPhys) u64 {
        return switch (node.*) {
            .zero, .one, .var_id => 1,
            .add => 2,
            .mul, .sq => 3,
            .sin, .cos => 20, // Expensive transcendental ops!
        };
    }
};

test "Physics/Symbolic Simplification: sin^2 + cos^2 -> 1, x * 0 -> 0, shared trig DAG" {
    var g = EGraph(SymPhys, NoAnalysis).init(testing.allocator);
    defer g.deinit();

    const q = try g.add(.{ .var_id = 'q' });
    const mass = try g.add(.{ .var_id = 'm' });
    const grav = try g.add(.{ .var_id = 'g' });
    const zero_id = try g.add(.zero);

    // Expression 1 (energy norm): m * (sin(q)^2 + cos(q)^2) + (g * 0)  ==> simplifies to `m`!
    const sq_val = try g.add(.{ .sin = .{q} });
    const cq_val = try g.add(.{ .cos = .{q} });
    const sin2 = try g.add(.{ .sq = .{sq_val} });
    const cos2 = try g.add(.{ .sq = .{cq_val} });
    const trig_sum = try g.add(.{ .add = .{ sin2, cos2 } });
    const m_times_one = try g.add(.{ .mul = .{ mass, trig_sum } });
    const g_times_zero = try g.add(.{ .mul = .{ grav, zero_id } });
    const expr_energy = try g.add(.{ .add = .{ m_times_one, g_times_zero } });

    // Expression 2 & 3 (shared trig torque outputs):
    //   tau_a = m * sin(q) + g * cos(q)
    //   tau_b = g * sin(q) + m * cos(q)
    // Sharing sin(q) and cos(q) across tau_a and tau_b saves paying 20 + 20 twice!
    const m_sin = try g.add(.{ .mul = .{ mass, sq_val } });
    const g_cos = try g.add(.{ .mul = .{ grav, cq_val } });
    const tau_a = try g.add(.{ .add = .{ m_sin, g_cos } });

    const g_sin = try g.add(.{ .mul = .{ grav, sq_val } });
    const m_cos = try g.add(.{ .mul = .{ mass, cq_val } });
    const tau_b = try g.add(.{ .add = .{ g_sin, m_cos } });

    const v0: Id = .fromIndex(0);
    const v1: Id = .fromIndex(1);

    const rules = [_]Rewrite(SymPhys, NoAnalysis){
        // sin(?x)^2 + cos(?x)^2 -> 1
        Rewrite(SymPhys, NoAnalysis).init(
            "pythagorean",
            Pattern(SymPhys).fromSlice(&.{
                .{ .variable = .fromIndex(0) }, // 0: ?x
                .{ .enode = .{ .sin = .{v0} } }, // 1: sin(?x)
                .{ .enode = .{ .cos = .{v0} } }, // 2: cos(?x)
                .{ .enode = .{ .sq = .{v1} } }, // 3: sin(?x)^2
                .{ .enode = .{ .sq = .{.fromIndex(2)} } }, // 4: cos(?x)^2
                .{ .enode = .{ .add = .{ .fromIndex(3), .fromIndex(4) } } }, // 5: sum
            }),
            Pattern(SymPhys).fromSlice(&.{
                .{ .enode = .one },
            }),
        ),
        // ?x * 1 -> ?x
        Rewrite(SymPhys, NoAnalysis).init(
            "mul-one",
            Pattern(SymPhys).fromSlice(&.{
                .{ .variable = .fromIndex(0) },
                .{ .enode = .one },
                .{ .enode = .{ .mul = .{ v0, v1 } } },
            }),
            Pattern(SymPhys).fromSlice(&.{
                .{ .variable = .fromIndex(0) },
            }),
        ),
        // ?x * 0 -> 0
        Rewrite(SymPhys, NoAnalysis).init(
            "mul-zero",
            Pattern(SymPhys).fromSlice(&.{
                .{ .variable = .fromIndex(0) },
                .{ .enode = .zero },
                .{ .enode = .{ .mul = .{ v0, v1 } } },
            }),
            Pattern(SymPhys).fromSlice(&.{
                .{ .enode = .zero },
            }),
        ),
        // ?x + 0 -> ?x
        Rewrite(SymPhys, NoAnalysis).init(
            "add-zero",
            Pattern(SymPhys).fromSlice(&.{
                .{ .variable = .fromIndex(0) },
                .{ .enode = .zero },
                .{ .enode = .{ .add = .{ v0, v1 } } },
            }),
            Pattern(SymPhys).fromSlice(&.{
                .{ .variable = .fromIndex(0) },
            }),
        ),
    };

    const runner = Runner(SymPhys, NoAnalysis).init(.{
        .iter_limit = 16,
        .node_limit = 2_000,
        .scheduler = .simple,
    });
    var report = try runner.run(&g, &rules);
    defer report.deinit(testing.allocator);

    try g.checkInvariants();
    try testing.expectEqual(eg.StopReason.saturated, report.stop_reason);
    try testing.expect(g.areEquivalent(expr_energy, mass));

    const pcost = PhysCost{};
    const dag_ext = DagExtractor(SymPhys, NoAnalysis, PhysCost).init(testing.allocator, &g, &pcost, .{});

    // Energy expression simplifies all the way to single leaf `m` (cost 1).
    var energy_res = try dag_ext.extract(expr_energy);
    defer energy_res.deinit(testing.allocator);
    try testing.expectEqual(@as(u64, 1), energy_res.cost);
    try testing.expectEqual(SymPhys{ .var_id = 'm' }, energy_res.dag.rootNode().*);

    // Multi-root extraction for (tau_a, tau_b):
    // Unique nodes: q(1) + m(1) + g(1) + sin(20) + cos(20) + 4*mul(12) + 2*add(4) = 59
    // Tree extraction separately would cost: (1+1+20+3 + 1+1+20+3 + 2)*2 = 104!
    var te = try TreeExtractor(SymPhys, NoAnalysis, PhysCost).init(testing.allocator, &g, &pcost);
    defer te.deinit();
    const tree_sum = te.bestCost(tau_a).? + te.bestCost(tau_b).?;

    var multi_res = try dag_ext.extractMulti(&.{ tau_a, tau_b });
    defer multi_res.deinit(testing.allocator);
    try testing.expect(multi_res.is_exact);
    try testing.expectEqual(@as(u64, 59), multi_res.cost);
    try testing.expect(multi_res.cost < tree_sum);

    // Confirm sin and cos each appear ONCE in the extracted shared DAG.
    var sin_count: usize = 0;
    var cos_count: usize = 0;
    for (multi_res.dag.slice()) |n| {
        if (n == .sin) sin_count += 1;
        if (n == .cos) cos_count += 1;
    }
    try testing.expectEqual(@as(usize, 1), sin_count);
    try testing.expectEqual(@as(usize, 1), cos_count);
}

// ============================================================================
// Test 7: Heap-Backed Variable-Arity Language (custom clone/deinit/matches)
// ============================================================================

const HeapLang = struct {
    op: u8,
    kids: []Id,

    pub fn children(self: *const HeapLang) []const Id {
        return self.kids;
    }

    pub fn childrenMut(self: *HeapLang) []Id {
        return self.kids;
    }

    pub fn clone(self: HeapLang, allocator: Allocator) Allocator.Error!HeapLang {
        const dup = try allocator.dupe(Id, self.kids);
        return .{ .op = self.op, .kids = dup };
    }

    pub fn deinit(self: *HeapLang, allocator: Allocator) void {
        allocator.free(self.kids);
        self.kids = &.{};
    }

    pub fn matches(a: HeapLang, b: HeapLang) bool {
        return a.op == b.op and a.kids.len == b.kids.len;
    }
};

test "Heap-backed Language: custom clone/deinit/matches with zero leaks" {
    var g = EGraph(HeapLang, NoAnalysis).init(testing.allocator);
    defer g.deinit();

    const a = try g.add(.{ .op = 'a', .kids = &.{} });
    const b = try g.add(.{ .op = 'b', .kids = &.{} });
    var k1 = [_]Id{ a, b };
    var k2 = [_]Id{ b, a };
    const f1 = try g.add(.{ .op = 'F', .kids = &k1 });
    const f2 = try g.add(.{ .op = 'F', .kids = &k2 });

    _ = try g.union_(a, b);
    _ = try g.rebuild();
    try g.checkInvariants();
    try testing.expect(g.areEquivalent(f1, f2));

    const ast = AstSize(HeapLang){};
    const de = DagExtractor(HeapLang, NoAnalysis, AstSize(HeapLang)).init(testing.allocator, &g, &ast, .{});
    var res = try de.extract(f1);
    defer res.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 2), res.cost);
}

// ============================================================================
// Test 8: OOM / Allocation Failure Safety & Zero-Leak Verification
// ============================================================================

fn oomScenarioCore(allocator: Allocator) !void {
    var g = EGraph(Math, ConstantFold).init(allocator);
    defer g.deinit();

    const x = try g.add(.{ .sym = 'x' });
    const two = try g.add(.{ .num = 2 });
    const three = try g.add(.{ .num = 3 });
    const m1 = try g.add(.{ .mul = .{ x, two } });
    const m2 = try g.add(.{ .mul = .{ x, three } });
    const sum = try g.add(.{ .add = .{ m1, m2 } });
    const d = try g.add(.{ .div = .{ m1, two } });

    _ = try g.union_(two, three);
    _ = try g.rebuild();

    const v0: Id = .fromIndex(0);
    const v1: Id = .fromIndex(1);
    const rules = [_]Rewrite(Math, ConstantFold){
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

    const runner = Runner(Math, ConstantFold).init(.{
        .iter_limit = 3,
        .node_limit = 100,
        .scheduler = .simple,
    });
    var report = try runner.run(&g, &rules);
    defer report.deinit(allocator);

    const ast = AstSize(Math){};
    var te = try TreeExtractor(Math, ConstantFold, AstSize(Math)).init(allocator, &g, &ast);
    defer te.deinit();
    var tr = try te.extractBest(sum);
    defer tr.deinit(allocator);

    const de = DagExtractor(Math, ConstantFold, AstSize(Math)).init(allocator, &g, &ast, .{});
    var dr = try de.extractMulti(&.{ sum, d });
    defer dr.deinit(allocator);
}

fn oomScenarioHeapLang(allocator: Allocator) !void {
    var g = EGraph(HeapLang, NoAnalysis).init(allocator);
    defer g.deinit();

    const a = try g.add(.{ .op = 'a', .kids = &.{} });
    const b = try g.add(.{ .op = 'b', .kids = &.{} });
    var k1 = [_]Id{ a, b };
    var k2 = [_]Id{ b, a };
    const f1 = try g.add(.{ .op = 'F', .kids = &k1 });
    _ = try g.add(.{ .op = 'F', .kids = &k2 });
    _ = try g.union_(a, b);
    _ = try g.rebuild();

    const ast = AstSize(HeapLang){};
    const de = DagExtractor(HeapLang, NoAnalysis, AstSize(HeapLang)).init(allocator, &g, &ast, .{});
    var res = try de.extract(f1);
    defer res.deinit(allocator);
}

test "OOM safety: zero leaks across all allocation failure points (value & heap languages)" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioCore, .{});
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioHeapLang, .{});
}

test "Runner: stop reasons (node_limit, iteration_limit) and RecExpr/DagExpr round-trip" {
    var g = EGraph(Math, NoAnalysis).init(testing.allocator);
    defer g.deinit();

    var expr: eg.RecExpr(Math) = .{};
    defer expr.deinit(testing.allocator);
    const rx = try expr.add(testing.allocator, .{ .sym = 'x' });
    const ry = try expr.add(testing.allocator, .{ .sym = 'y' });
    _ = try expr.add(testing.allocator, .{ .add = .{ rx, ry } });

    const root = try g.addRecExpr(&expr);

    const v0: Id = .fromIndex(0);
    const v1: Id = .fromIndex(1);
    // Expansive rule: ?a -> (?a + 1) - 1 (creates fresh (?a + 1) classes every iter!)
    const rules = [_]Rewrite(Math, NoAnalysis){
        Rewrite(Math, NoAnalysis).init(
            "expand",
            Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
            Pattern(Math).fromSlice(&.{
                .{ .variable = .fromIndex(0) },
                .{ .enode = .{ .num = 1 } },
                .{ .enode = .{ .add = .{ v0, v1 } } },
                .{ .enode = .{ .sub = .{ .fromIndex(2), v1 } } },
            }),
        ),
    };

    const runner_iter = Runner(Math, NoAnalysis).init(.{
        .iter_limit = 2,
        .node_limit = 10_000,
        .scheduler = .simple,
    });
    var rep_iter = try runner_iter.run(&g, &rules);
    defer rep_iter.deinit(testing.allocator);
    try testing.expectEqual(eg.StopReason.iteration_limit, rep_iter.stop_reason);
    try testing.expectEqual(@as(usize, 2), rep_iter.iterations);

    const runner_node = Runner(Math, NoAnalysis).init(.{
        .iter_limit = 100,
        .node_limit = 20,
        .scheduler = .simple,
    });
    var rep_node = try runner_node.run(&g, &rules);
    defer rep_node.deinit(testing.allocator);
    try testing.expectEqual(eg.StopReason.node_limit, rep_node.stop_reason);

    // Extract DagExpr and re-ingest into a fresh EGraph via addDagExpr.
    const ast = AstSize(Math){};
    const de = DagExtractor(Math, NoAnalysis, AstSize(Math)).init(testing.allocator, &g, &ast, .{});
    var dag_res = try de.extract(root);
    defer dag_res.deinit(testing.allocator);

    var g2 = EGraph(Math, NoAnalysis).init(testing.allocator);
    defer g2.deinit();
    var out_roots = [_]Id{.invalid};
    try g2.addDagExpr(&dag_res.dag, &out_roots);
    try testing.expect(out_roots[0].isValid());
    try g2.checkInvariants();

    // Check AstDepth extractor as well.
    const depth = AstDepth(Math){};
    var d_ext = try TreeExtractor(Math, NoAnalysis, AstDepth(Math)).init(testing.allocator, &g2, &depth);
    defer d_ext.deinit();
    var depth_res = try d_ext.extractBest(out_roots[0]);
    defer depth_res.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 2), depth_res.cost);
}

test "AC + Distributivity saturation with BackoffScheduler and determinism check" {
    const v0: Id = .fromIndex(0);
    const v1: Id = .fromIndex(1);
    const v2: Id = .fromIndex(2);

    const rules = [_]Rewrite(Math, NoAnalysis){
        // add-comm: ?a + ?b -> ?b + ?a
        Rewrite(Math, NoAnalysis).init(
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
        // add-assoc: (?a + ?b) + ?c -> ?a + (?b + ?c)
        Rewrite(Math, NoAnalysis).init(
            "add-assoc",
            Pattern(Math).fromSlice(&.{
                .{ .variable = .fromIndex(0) },
                .{ .variable = .fromIndex(1) },
                .{ .variable = .fromIndex(2) },
                .{ .enode = .{ .add = .{ v0, v1 } } },
                .{ .enode = .{ .add = .{ .fromIndex(3), v2 } } },
            }),
            Pattern(Math).fromSlice(&.{
                .{ .variable = .fromIndex(0) },
                .{ .variable = .fromIndex(1) },
                .{ .variable = .fromIndex(2) },
                .{ .enode = .{ .add = .{ v1, v2 } } },
                .{ .enode = .{ .add = .{ v0, .fromIndex(3) } } },
            }),
        ),
        // factor: (?a * ?b) + (?a * ?c) -> ?a * (?b + ?c)
        Rewrite(Math, NoAnalysis).init(
            "factor",
            Pattern(Math).fromSlice(&.{
                .{ .variable = .fromIndex(0) },
                .{ .variable = .fromIndex(1) },
                .{ .variable = .fromIndex(2) },
                .{ .enode = .{ .mul = .{ v0, v1 } } },
                .{ .enode = .{ .mul = .{ v0, v2 } } },
                .{ .enode = .{ .add = .{ .fromIndex(3), .fromIndex(4) } } },
            }),
            Pattern(Math).fromSlice(&.{
                .{ .variable = .fromIndex(0) },
                .{ .variable = .fromIndex(1) },
                .{ .variable = .fromIndex(2) },
                .{ .enode = .{ .add = .{ v1, v2 } } },
                .{ .enode = .{ .mul = .{ v0, .fromIndex(3) } } },
            }),
        ),
        // distribute: ?a * (?b + ?c) -> (?a * ?b) + (?a * ?c)
        Rewrite(Math, NoAnalysis).init(
            "distribute",
            Pattern(Math).fromSlice(&.{
                .{ .variable = .fromIndex(0) },
                .{ .variable = .fromIndex(1) },
                .{ .variable = .fromIndex(2) },
                .{ .enode = .{ .add = .{ v1, v2 } } },
                .{ .enode = .{ .mul = .{ v0, .fromIndex(3) } } },
            }),
            Pattern(Math).fromSlice(&.{
                .{ .variable = .fromIndex(0) },
                .{ .variable = .fromIndex(1) },
                .{ .variable = .fromIndex(2) },
                .{ .enode = .{ .mul = .{ v0, v1 } } },
                .{ .enode = .{ .mul = .{ v0, v2 } } },
                .{ .enode = .{ .add = .{ .fromIndex(3), .fromIndex(4) } } },
            }),
        ),
    };

    const runOnce = struct {
        fn go(allocator: Allocator, rw: []const Rewrite(Math, NoAnalysis)) !struct {
            root_id: Id,
            factored_id: Id,
            nodes: usize,
            classes: usize,
            best_cost: usize,
        } {
            var g = EGraph(Math, NoAnalysis).init(allocator);
            defer g.deinit();

            const a = try g.add(.{ .sym = 'a' });
            const b = try g.add(.{ .sym = 'b' });
            const c = try g.add(.{ .sym = 'c' });
            const ab = try g.add(.{ .mul = .{ a, b } });
            const ac = try g.add(.{ .mul = .{ a, c } });
            const expanded = try g.add(.{ .add = .{ ab, ac } });

            const bc = try g.add(.{ .add = .{ b, c } });
            const factored = try g.add(.{ .mul = .{ a, bc } });

            const runner = Runner(Math, NoAnalysis).init(.{
                .iter_limit = 10,
                .node_limit = 500,
                .scheduler = .{ .backoff = .{ .match_limit = 32, .ban_length = 2 } },
            });
            var rep = try runner.run(&g, rw);
            defer rep.deinit(allocator);
            try g.checkInvariants();

            try testing.expect(g.areEquivalent(expanded, factored));

            const ast = AstSize(Math){};
            const de = DagExtractor(Math, NoAnalysis, AstSize(Math)).init(allocator, &g, &ast, .{});
            var res = try de.extract(expanded);
            defer res.deinit(allocator);

            return .{
                .root_id = g.find(expanded),
                .factored_id = g.find(factored),
                .nodes = rep.egraph_nodes,
                .classes = rep.egraph_classes,
                .best_cost = res.cost,
            };
        }
    }.go;

    const r1 = try runOnce(testing.allocator, &rules);
    const r2 = try runOnce(testing.allocator, &rules);

    // Strictly deterministic across runs!
    try testing.expectEqual(r1.root_id, r2.root_id);
    try testing.expectEqual(r1.factored_id, r2.factored_id);
    try testing.expectEqual(r1.nodes, r2.nodes);
    try testing.expectEqual(r1.classes, r2.classes);
    // Factored form a * (b + c) has 5 unique nodes vs expanded a*b + a*c (6 nodes).
    try testing.expectEqual(@as(usize, 5), r1.best_cost);
}

test "Stateful Analysis + Custom Applier + Wall-clock time_limit_ns" {
    const StatefulAnalysis = struct {
        pub const Data = u32; // depth bound / tag counter
        bias: u32,

        pub fn make(self: *@This(), egraph: *const EGraph(TensorNode, @This()), enode: *const TensorNode) Data {
            var max_child: u32 = 0;
            for (enode.children()) |c| {
                const cd = egraph.classData(c).*;
                if (cd > max_child) max_child = cd;
            }
            return max_child + self.bias;
        }

        pub fn merge(_: *@This(), a: *Data, b: Data) DidMerge {
            if (b < a.*) {
                a.* = b;
                return .left;
            }
            if (a.* < b) return .right;
            return .none;
        }
    };

    var g = EGraph(TensorNode, StatefulAnalysis).initWithAnalysis(testing.allocator, .{ .bias = 10 });
    defer g.deinit();

    const x = try g.add(TensorNode.leaf(0));
    const wn = try g.add(TensorNode.leaf(1));
    const wl = try g.add(TensorNode.leaf(2));
    const norm = try g.add(TensorNode.make(.rms_norm, &.{ x, wn }));
    const lin = try g.add(TensorNode.make(.linear, &.{ norm, wl }));

    try testing.expectEqual(@as(u32, 10), g.classData(x).*);
    try testing.expectEqual(@as(u32, 20), g.classData(norm).*);
    try testing.expectEqual(@as(u32, 30), g.classData(lin).*);

    // Custom applier that dynamically attaches a tagged fused kernel variant!
    var variant_tag: u16 = 77;
    const customApply = struct {
        fn apply(
            ctx: ?*anyopaque,
            eg_ptr: *EGraph(TensorNode, StatefulAnalysis),
            root_id: Id,
            subst: *const eg.Subst,
        ) Allocator.Error!bool {
            const tag_ptr: *const u16 = @ptrCast(@alignCast(ctx.?));
            const sx = subst.get(.fromIndex(0)).?;
            const swn = subst.get(.fromIndex(1)).?;
            const swl = subst.get(.fromIndex(2)).?;
            const fused = try eg_ptr.add(TensorNode.makeTagged(.fused_rms_linear, tag_ptr.*, &.{ sx, swn, swl }));
            return eg_ptr.union_(root_id, fused);
        }
    }.apply;

    var pb = PatternBuilder(TensorNode).init(testing.allocator);
    defer pb.deinit();
    const px = try pb.variable(0);
    const pwn = try pb.variable(1);
    const pwl = try pb.variable(2);
    const pnorm = try pb.node(TensorNode.make(.rms_norm, &.{ px, pwn }));
    _ = try pb.node(TensorNode.make(.linear, &.{ pnorm, pwl }));
    var lhs = try pb.buildOwned();
    defer lhs.deinit(testing.allocator);

    const rules = [_]Rewrite(TensorNode, StatefulAnalysis){
        Rewrite(TensorNode, StatefulAnalysis).initCustomApplier(
            "emit-fused-tagged",
            lhs.asPattern(),
            @ptrCast(&variant_tag),
            customApply,
            null,
        ),
    };

    const runner = Runner(TensorNode, StatefulAnalysis).init(.{
        .iter_limit = 5,
        .node_limit = 100,
        .io = testing.io,
        .scheduler = .simple,
    });
    var report = try runner.run(&g, &rules);
    defer report.deinit(testing.allocator);
    try g.checkInvariants();

    // After fusion, fused_rms_linear takes leaves directly (depth = 20 < 30)!
    try testing.expectEqual(@as(u32, 20), g.classData(lin).*);

    // Verify wall-clock time_limit_ns triggers cleanly when budget is 1ns on an expansive run.
    var g_time = EGraph(Math, NoAnalysis).init(testing.allocator);
    defer g_time.deinit();
    _ = try g_time.add(.{ .sym = 't' });
    const v0: Id = .fromIndex(0);
    const v1: Id = .fromIndex(1);
    const exp_rules = [_]Rewrite(Math, NoAnalysis){
        Rewrite(Math, NoAnalysis).init(
            "expand",
            Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
            Pattern(Math).fromSlice(&.{
                .{ .variable = .fromIndex(0) },
                .{ .enode = .{ .num = 1 } },
                .{ .enode = .{ .add = .{ v0, v1 } } },
                .{ .enode = .{ .sub = .{ .fromIndex(2), v1 } } },
            }),
        ),
    };
    const time_runner = Runner(Math, NoAnalysis).init(.{
        .iter_limit = 100_000,
        .node_limit = 100_000,
        .time_limit_ns = 1,
        .io = testing.io,
        .scheduler = .simple,
    });
    var time_rep = try time_runner.run(&g_time, &exp_rules);
    defer time_rep.deinit(testing.allocator);
    try testing.expectEqual(eg.StopReason.time_limit, time_rep.stop_reason);
}

// ============================================================================
// Test 9: Optional Zero-Overhead Explanations (Nieuwenhuis-Oliveras LCA Forest)
// ============================================================================

test "Explanations: disabled by default, minimal LCA equational proof chain when enabled" {
    // 1. Disabled by default: returns error.ExplanationsDisabled.
    {
        var g = EGraph(Math, NoAnalysis).init(testing.allocator);
        defer g.deinit();
        const a = try g.add(.{ .sym = 'a' });
        const b = try g.add(.{ .sym = 'b' });
        _ = try g.union_(a, b);
        _ = try g.rebuild();
        try testing.expectError(error.ExplanationsDisabled, g.explainEquivalence(testing.allocator, a, b));
    }

    // 2. Enabled: records rewrite rule names and congruence merges, produces minimal LCA chain!
    {
        var g = EGraph(Math, NoAnalysis).init(testing.allocator);
        defer g.deinit();
        try g.enableExplanations();

        const x = try g.add(.{ .sym = 'x' });
        const zero = try g.add(.{ .num = 0 });
        const one = try g.add(.{ .num = 1 });
        const x_plus_0 = try g.add(.{ .add = .{ x, zero } });
        const x_times_1 = try g.add(.{ .mul = .{ x_plus_0, one } });
        const unrelated = try g.add(.{ .sym = 'z' });

        // Not yet equivalent:
        try testing.expectError(error.NotEquivalent, g.explainEquivalence(testing.allocator, x_times_1, x));

        const v0: Id = .fromIndex(0);
        const v1: Id = .fromIndex(1);
        const rules = [_]Rewrite(Math, NoAnalysis){
            Rewrite(Math, NoAnalysis).init(
                "add-zero",
                Pattern(Math).fromSlice(&.{
                    .{ .variable = .fromIndex(0) },
                    .{ .enode = .{ .num = 0 } },
                    .{ .enode = .{ .add = .{ v0, v1 } } },
                }),
                Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
            ),
            Rewrite(Math, NoAnalysis).init(
                "mul-one",
                Pattern(Math).fromSlice(&.{
                    .{ .variable = .fromIndex(0) },
                    .{ .enode = .{ .num = 1 } },
                    .{ .enode = .{ .mul = .{ v0, v1 } } },
                }),
                Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
            ),
        };

        const runner = Runner(Math, NoAnalysis).init(.{
            .iter_limit = 8,
            .node_limit = 200,
            .scheduler = .simple,
        });
        var rep = try runner.run(&g, &rules);
        defer rep.deinit(testing.allocator);
        try g.checkInvariants();

        try testing.expect(g.areEquivalent(x_times_1, x));
        try testing.expectError(error.NotEquivalent, g.explainEquivalence(testing.allocator, x_times_1, unrelated));

        var proof = try g.explainEquivalence(testing.allocator, x_times_1, x);
        defer proof.deinit(testing.allocator);
        try testing.expect(proof.len() >= 1);
        try testing.expectEqual(x_times_1, proof.steps.items[0].from);
        try testing.expectEqual(x, proof.steps.items[proof.len() - 1].to);
        // Verify contiguous step chain.
        for (1..proof.len()) |i| {
            try testing.expectEqual(proof.steps.items[i - 1].to, proof.steps.items[i].from);
        }

        // Trivial reflexive proof has 0 steps.
        var refl = try g.explainEquivalence(testing.allocator, x, x);
        defer refl.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 0), refl.len());
    }
}

// ============================================================================
// Test 10: Relational E-Graph & Worst-Case Optimal Free-Join (WCOJ)
//          (Triangles, Semi-Naive Transitive Closure, Congruence Closure,
//           Lattice Merge Policies, and EGraph Relational Bridge!)
// ============================================================================

test "Relational Free-Join: cyclic triangle join + filters + direct key probe" {
    const rel = eg.relational;
    var db = rel.Database.init(testing.allocator);
    defer db.deinit();

    const edge_tbl = try db.addTable(.{
        .name = "Edge",
        .arity = 2,
        .n_keys = 2,
    });

    // Build a K_5 complete directed graph (without self-loops):
    // Number of ordered triangles (x, y, z) with x < y < z is C(5, 3) = 10,
    // and total directed 3-cycles (x, y, z) is 5 * 4 * 3 = 60.
    for (0..5) |u| {
        for (0..5) |v| {
            if (u == v) continue;
            _ = try db.insert(edge_tbl, &.{ @intCast(u), @intCast(v) });
        }
    }

    const Counter = struct {
        count: usize = 0,
        fn cb(self: *@This(), _: []const rel.Value) Allocator.Error!void {
            self.count += 1;
        }
    };

    // Query 1: All directed triangles E(x,y) /\ E(y,z) /\ E(z,x)
    var c_all = Counter{};
    try db.queryFreeJoin(.{
        .atoms = &.{
            .{ .table = edge_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
            .{ .table = edge_tbl, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
            .{ .table = edge_tbl, .terms = &.{ .{ .variable = 2 }, .{ .variable = 0 } } },
        },
    }, &c_all, Counter.cb);
    try testing.expectEqual(@as(usize, 60), c_all.count);

    // Query 2: Canonical triangles with x < y < z (10 triangles)
    var c_canon = Counter{};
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
    }, &c_canon, Counter.cb);
    try testing.expectEqual(@as(usize, 10), c_canon.count);
}

test "Relational Semi-Naive Datalog: cyclic transitive closure & lattice min shortest paths" {
    const rel = eg.relational;
    var db = rel.Database.init(testing.allocator);
    defer db.deinit();

    const edge_tbl = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
    const path_tbl = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });

    // Directed cycle 0 -> 1 -> 2 -> 3 -> 4 -> 0 plus chord 1 -> 3:
    // Every vertex can reach every vertex (5 * 5 = 25 reachable pairs!).
    const edges = [_][2]rel.Value{
        .{ 0, 1 }, .{ 1, 2 }, .{ 2, 3 }, .{ 3, 4 }, .{ 4, 0 }, .{ 1, 3 },
    };
    for (edges) |e| {
        _ = try db.insert(edge_tbl, &e);
        _ = try db.insert(path_tbl, &e);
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

    const stats = try db.runRules(&rules, 20);
    try testing.expect(stats.saturated);
    try testing.expectEqual(@as(usize, 25), db.getTable(path_tbl).rowCount());

    // Verify lattice MergePolicy (.min) + deletion subsumption on a functional table.
    const dist_tbl = try db.addTable(.{
        .name = "Dist",
        .arity = 2,
        .n_keys = 1,
        .merge = .min,
    });
    _ = try db.insert(dist_tbl, &.{ 7, 100 });
    _ = try db.insert(dist_tbl, &.{ 7, 42 });
    _ = try db.insert(dist_tbl, &.{ 7, 88 });
    const row_id = db.lookup(dist_tbl, &.{7}).?;
    try testing.expectEqual(@as(rel.Value, 42), db.getTable(dist_tbl).getCell(row_id, 1));
    try testing.expect(db.getTableMut(dist_tbl).deleteKey(&.{7}));
    try testing.expectEqual(@as(?rel.RowId, null), db.lookup(dist_tbl, &.{7}));
}

test "Relational Congruence Closure: functional Add table cascades unions to fixpoint" {
    const rel = eg.relational;
    var db = rel.Database.init(testing.allocator);
    defer db.deinit();

    // Functional E-Graph table Add(a, b) -> out where all 3 columns are eq-sorts!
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
    for (0..100) |_| {
        const na = try db.makeId();
        const nb = try db.makeId();
        _ = try db.insert(add_tbl, &.{ cur_a, c, na });
        _ = try db.insert(add_tbl, &.{ cur_b, c, nb });
        cur_a = na;
        cur_b = nb;
    }

    try testing.expect(db.find(cur_a) != db.find(cur_b));
    _ = try db.union_(a0, b0);
    _ = try db.rebuild();
    try testing.expectEqual(db.find(cur_a), db.find(cur_b));
    try testing.expectEqual(@as(usize, 100), db.getTable(add_tbl).rowCount());
}

test "EGraphRelationalView Bridge: WCOJ Free-Join diamond pattern over live EGraph" {
    const rel = eg.relational;
    var g = EGraph(Math, NoAnalysis).init(testing.allocator);
    defer g.deinit();

    const a = try g.add(.{ .sym = 'a' });
    const b = try g.add(.{ .sym = 'b' });
    const c = try g.add(.{ .sym = 'c' });
    const ab = try g.add(.{ .mul = .{ a, b } });
    const ac = try g.add(.{ .mul = .{ a, c } });
    const sum = try g.add(.{ .add = .{ ab, ac } });
    _ = try g.rebuild();

    var view = rel.EGraphRelationalView(Math).init(testing.allocator);
    defer view.deinit();
    try view.populateFromEGraph(&g);

    const mul_tag = eg.language.opTag(Math, &Math{ .mul = .{ a, b } });
    const add_tag = eg.language.opTag(Math, &Math{ .add = .{ ab, ac } });
    const mul_tbl = view.tableForOp(mul_tag, 2).?;
    const add_tbl = view.tableForOp(add_tag, 2).?;

    // WCOJ query for distributivity factoring pattern:
    //   Mul(?a, ?b, ?m1) /\ Mul(?a, ?c, ?m2) /\ Add(?m1, ?m2, ?root)
    const Hit = struct {
        found_root: ?rel.Value = null,
        count: usize = 0,
        fn cb(self: *@This(), bindings: []const rel.Value) Allocator.Error!void {
            self.count += 1;
            self.found_root = bindings[5];
        }
    };
    var hit = Hit{};
    try view.search(.{
        .atoms = &.{
            .{ .table = mul_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 3 } } },
            .{ .table = mul_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 }, .{ .variable = 4 } } },
            .{ .table = add_tbl, .terms = &.{ .{ .variable = 3 }, .{ .variable = 4 }, .{ .variable = 5 } } },
        },
    }, &hit, Hit.cb);

    try testing.expectEqual(@as(usize, 1), hit.count);
    try testing.expectEqual(@as(rel.Value, g.find(sum).raw()), hit.found_root.?);
}

test "Scalable 20,000-node Elen-style SSA Saturation + Fast Incremental DagExtractor" {
    var g = EGraph(Math, ConstantFold).init(testing.allocator);
    defer g.deinit();

    // Build a 20,000+ node shared SSA DAG with constant folding & algebraic CSE opportunities.
    const x = try g.add(.{ .sym = 'x' });
    const zero = try g.add(.{ .num = 0 });
    const one = try g.add(.{ .num = 1 });
    var cur = x;
    const steps: usize = 5_000;
    for (0..steps) |i| {
        const k = try g.add(.{ .num = @intCast((i & 15) + 1) });
        const t1 = try g.add(.{ .add = .{ cur, zero } });
        const t2 = try g.add(.{ .mul = .{ t1, one } });
        const t3 = try g.add(.{ .add = .{ t2, k } });
        cur = try g.add(.{ .sub = .{ t3, k } });
    }
    try testing.expect(g.nodeCount() >= 20_000);

    const v0: Id = .fromIndex(0);
    const v1: Id = .fromIndex(1);
    const rules = [_]Rewrite(Math, ConstantFold){
        Rewrite(Math, ConstantFold).init(
            "add-zero",
            Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .add = .{ v0, v1 } } } }),
            Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
        ),
        Rewrite(Math, ConstantFold).init(
            "mul-one",
            Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .mul = .{ v0, v1 } } } }),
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
    };

    const runner = Runner(Math, ConstantFold).init(.{
        .iter_limit = 8,
        .node_limit = 100_000,
        .scheduler = .simple,
    });
    var rep = try runner.run(&g, &rules);
    defer rep.deinit(testing.allocator);
    try testing.expect(g.areEquivalent(cur, x));

    // Heuristic incremental DagExtractor handles 20k+ nodes effortlessly in milliseconds!
    const ast = AstSize(Math){};
    const de = DagExtractor(Math, ConstantFold, AstSize(Math)).init(testing.allocator, &g, &ast, .{
        .exact_state_budget = 0,
        .max_local_iters = 4,
    });
    var res = try de.extract(cur);
    defer res.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), res.cost);
    try testing.expectEqual(Math{ .sym = 'x' }, res.dag.rootNode().*);
}

fn oomScenarioRelationalAndExplain(allocator: Allocator) !void {
    const rel = eg.relational;
    var db = rel.Database.init(allocator);
    defer db.deinit();

    const edge_tbl = try db.addTable(.{ .name = "E", .arity = 2, .n_keys = 2 });
    const path_tbl = try db.addTable(.{ .name = "P", .arity = 2, .n_keys = 2 });
    const fn_tbl = try db.addTable(.{ .name = "F", .arity = 3, .n_keys = 2, .eq_sort_mask = 0b111, .merge = .union_val });

    _ = try db.insert(edge_tbl, &.{ 0, 1 });
    _ = try db.insert(edge_tbl, &.{ 1, 2 });
    _ = try db.insert(path_tbl, &.{ 0, 1 });
    _ = try db.insert(path_tbl, &.{ 1, 2 });

    const a = try db.makeId();
    const b = try db.makeId();
    const c = try db.makeId();
    const r1 = try db.makeId();
    const r2 = try db.makeId();
    _ = try db.insert(fn_tbl, &.{ a, c, r1 });
    _ = try db.insert(fn_tbl, &.{ b, c, r2 });
    _ = try db.union_(a, b);
    _ = try db.rebuild();

    const rules = [_]rel.RelationalRule{
        .{
            .name = "tc",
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
    _ = try db.runRules(&rules, 5);

    // Also test Explanations OOM safety!
    var g = EGraph(Math, NoAnalysis).init(allocator);
    defer g.deinit();
    try g.enableExplanations();
    const x = try g.add(.{ .sym = 'x' });
    const y = try g.add(.{ .sym = 'y' });
    _ = try g.unionWithReason(x, y, "test-rule");
    _ = try g.rebuild();
    var proof = try g.explainEquivalence(allocator, x, y);
    defer proof.deinit(allocator);
}

test "OOM safety: zero leaks in Relational Engine, Free-Join, Congruence Rebuild & Explanations" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioRelationalAndExplain, .{});
}

// ============================================================================
// Test 11: G3 Parallel Free-Join & Parallel Semi-Naive Determinism (1T/4T/8T)
// ============================================================================

test "Parallel Free-Join & Semi-Naive Transitive Closure: 1T vs 4T vs 8T bit-for-bit determinism" {
    const rel = eg.relational;
    const thread_counts = [_]usize{ 1, 4, 8 };

    // 1. Cyclic triangle query on 60-vertex graph: exact tuple sequence equality!
    var baseline_tuples: std.ArrayList(rel.Value) = .empty;
    defer baseline_tuples.deinit(testing.allocator);

    for (thread_counts) |nt| {
        var db = rel.Database.init(testing.allocator);
        defer db.deinit();

        const edge_tbl = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
        const n_verts: rel.Value = 60;
        for (0..n_verts) |u_us| {
            const u: rel.Value = @intCast(u_us);
            for (1..11) |k_us| {
                const k: rel.Value = @intCast(k_us);
                const v: rel.Value = (u + k * 5 + (u * 3) % 7) % n_verts;
                if (v != u) _ = try db.insert(edge_tbl, &.{ u, v });
            }
        }

        const Rec = struct {
            alloc: Allocator,
            out: *std.ArrayList(rel.Value),
            fn cb(self: *@This(), vals: []const rel.Value) Allocator.Error!void {
                try self.out.appendSlice(self.alloc, vals);
            }
        };

        var cur_tuples: std.ArrayList(rel.Value) = .empty;
        defer cur_tuples.deinit(testing.allocator);
        var rec = Rec{ .alloc = testing.allocator, .out = &cur_tuples };

        try db.queryFreeJoinParallel(.{
            .atoms = &.{
                .{ .table = edge_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = edge_tbl, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                .{ .table = edge_tbl, .terms = &.{ .{ .variable = 2 }, .{ .variable = 0 } } },
            },
            .filters = &.{
                .{ .op = .lt, .lhs_var = 0, .rhs_var = 1 },
                .{ .op = .lt, .lhs_var = 1, .rhs_var = 2 },
            },
        }, nt, &rec, Rec.cb);

        try testing.expect(cur_tuples.items.len > 0);
        if (nt == 1) {
            try baseline_tuples.appendSlice(testing.allocator, cur_tuples.items);
        } else {
            try testing.expectEqualSlices(rel.Value, baseline_tuples.items, cur_tuples.items);
        }
    }

    // 2. Parallel semi-naive transitive closure: 1T vs 4T vs 8T exact parity!
    var base_paths: usize = 0;
    var base_iters: usize = 0;
    for (thread_counts) |nt| {
        var db = rel.Database.init(testing.allocator);
        defer db.deinit();

        const edge_tbl = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
        const path_tbl = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });

        const n_verts: rel.Value = 30;
        for (0..n_verts) |u_us| {
            const u: rel.Value = @intCast(u_us);
            for ([_]rel.Value{ (u + 1) % n_verts, (u + 7) % n_verts }) |v| {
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

        const st = try db.runRulesParallel(&rules, 30, nt);
        try testing.expect(st.saturated);
        try testing.expectEqual(@as(usize, 900), db.getTable(path_tbl).rowCount());
        if (nt == 1) {
            base_paths = db.getTable(path_tbl).rowCount();
            base_iters = st.iterations;
        } else {
            try testing.expectEqual(base_paths, db.getTable(path_tbl).rowCount());
            try testing.expectEqual(base_iters, st.iterations);
        }
    }
}

// ============================================================================
// Test 12: G3 Parallel Runner Search Determinism (1T vs 4T vs 8T)
// ============================================================================

test "Parallel Runner search: 1T vs 4T vs 8T bit-for-bit identical saturation" {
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
    };

    const runWithThreads = struct {
        fn go(nt: usize, rw: []const Rewrite(Math, ConstantFold)) !struct {
            nodes: usize,
            classes: usize,
            matches: usize,
            apps: usize,
            cost: usize,
        } {
            var g = EGraph(Math, ConstantFold).init(testing.allocator);
            defer g.deinit();

            const x = try g.add(.{ .sym = 'x' });
            const zero = try g.add(.{ .num = 0 });
            const one = try g.add(.{ .num = 1 });
            var cur = x;
            for (0..300) |i| {
                const k = try g.add(.{ .num = @intCast((i & 7) + 1) });
                const t1 = try g.add(.{ .add = .{ cur, zero } });
                const t2 = try g.add(.{ .mul = .{ t1, one } });
                const t3 = try g.add(.{ .add = .{ t2, k } });
                cur = try g.add(.{ .sub = .{ t3, k } });
            }

            const runner = Runner(Math, ConstantFold).init(.{
                .iter_limit = 8,
                .node_limit = 20_000,
                .scheduler = .simple,
                .num_threads = nt,
            });
            var rep = try runner.run(&g, rw);
            defer rep.deinit(testing.allocator);
            try g.checkInvariants();
            try testing.expect(g.areEquivalent(cur, x));

            const ast = AstSize(Math){};
            var te = try TreeExtractor(Math, ConstantFold, AstSize(Math)).init(testing.allocator, &g, &ast);
            defer te.deinit();
            var best = try te.extractBest(cur);
            defer best.deinit(testing.allocator);

            return .{
                .nodes = rep.egraph_nodes,
                .classes = rep.egraph_classes,
                .matches = rep.total_matches,
                .apps = rep.total_applications,
                .cost = best.cost,
            };
        }
    }.go;

    const r1 = try runWithThreads(1, &rules);
    const r4 = try runWithThreads(4, &rules);
    const r8 = try runWithThreads(8, &rules);

    try testing.expectEqual(@as(usize, 1), r1.cost);
    try testing.expectEqual(r1.nodes, r4.nodes);
    try testing.expectEqual(r1.classes, r4.classes);
    try testing.expectEqual(r1.matches, r4.matches);
    try testing.expectEqual(r1.apps, r4.apps);
    try testing.expectEqual(r1.cost, r4.cost);

    try testing.expectEqual(r1.nodes, r8.nodes);
    try testing.expectEqual(r1.classes, r8.classes);
    try testing.expectEqual(r1.matches, r8.matches);
    try testing.expectEqual(r1.apps, r8.apps);
    try testing.expectEqual(r1.cost, r8.cost);
}

// ============================================================================
// Test 13: G3 MultiPattern & MultiRewrite (Multi-Output Shared-Input Fusion)
// ============================================================================

test "MultiPattern & MultiRewrite: shared-variable multi-output match + Runner integration" {
    var g = EGraph(Math, NoAnalysis).init(testing.allocator);
    defer g.deinit();

    const x = try g.add(.{ .sym = 'x' });
    const a = try g.add(.{ .sym = 'a' });
    const b = try g.add(.{ .sym = 'b' });
    const y1 = try g.add(.{ .mul = .{ x, a } });
    const y2 = try g.add(.{ .mul = .{ x, b } });
    const sum_ab = try g.add(.{ .add = .{ y1, y2 } });
    try g.ensureOpIndex();

    // MultiPattern: (?y1 = mul(?x, ?a), ?y2 = mul(?x, ?b), ?s = add(?y1, ?y2))
    // Note: ?y1 and ?y2 are bound as roots AND referenced inside ?s -> tests both
    // shared-variable unification and O(1) root_var direct probing!
    const v_x: eg.Var = .fromIndex(0);
    const v_a: eg.Var = .fromIndex(1);
    const v_b: eg.Var = .fromIndex(2);
    const v_y1: eg.Var = .fromIndex(3);
    const v_y2: eg.Var = .fromIndex(4);
    const v_s: eg.Var = .fromIndex(5);

    const p0: Id = .fromIndex(0);
    const p1: Id = .fromIndex(1);

    const pat_mul_xa = Pattern(Math).fromSlice(&.{
        .{ .variable = v_x },
        .{ .variable = v_a },
        .{ .enode = .{ .mul = .{ p0, p1 } } },
    });
    const pat_mul_xb = Pattern(Math).fromSlice(&.{
        .{ .variable = v_x },
        .{ .variable = v_b },
        .{ .enode = .{ .mul = .{ p0, p1 } } },
    });
    const pat_add_y1y2 = Pattern(Math).fromSlice(&.{
        .{ .variable = v_y1 },
        .{ .variable = v_y2 },
        .{ .enode = .{ .add = .{ p0, p1 } } },
    });

    const lhs_mp = eg.MultiPattern(Math).init(&.{
        .{ .root_var = v_y1, .pattern = pat_mul_xa },
        .{ .root_var = v_y2, .pattern = pat_mul_xb },
        .{ .root_var = v_s, .pattern = pat_add_y1y2 },
    });

    // RHS: (?ab = add(?a, ?b), ?s = mul(?x, ?ab)) -> creates intermediate ?ab then unions ?s!
    const v_ab: eg.Var = .fromIndex(6);
    const pat_add_ab = Pattern(Math).fromSlice(&.{
        .{ .variable = v_a },
        .{ .variable = v_b },
        .{ .enode = .{ .add = .{ p0, p1 } } },
    });
    const pat_mul_x_ab = Pattern(Math).fromSlice(&.{
        .{ .variable = v_x },
        .{ .variable = v_ab },
        .{ .enode = .{ .mul = .{ p0, p1 } } },
    });

    const rhs_mp = eg.MultiPattern(Math).init(&.{
        .{ .root_var = v_ab, .pattern = pat_add_ab },
        .{ .root_var = v_s, .pattern = pat_mul_x_ab },
    });

    // 1. Standalone search check
    var substs: std.ArrayList(eg.Subst) = .empty;
    defer {
        for (substs.items) |*s| s.deinit(testing.allocator);
        substs.deinit(testing.allocator);
    }
    try lhs_mp.search(testing.allocator, &g, &substs, null);
    try testing.expectEqual(@as(usize, 1), substs.items.len);
    try testing.expectEqual(x, substs.items[0].get(v_x).?);
    try testing.expectEqual(a, substs.items[0].get(v_a).?);
    try testing.expectEqual(b, substs.items[0].get(v_b).?);
    try testing.expectEqual(sum_ab, substs.items[0].get(v_s).?);

    // 2. Runner integration via MultiRewrite.asRewrite()
    const mrw = eg.MultiRewrite(Math, NoAnalysis).init("multi-factor", lhs_mp, rhs_mp);
    const rules = [_]Rewrite(Math, NoAnalysis){mrw.asRewrite()};

    const runner = Runner(Math, NoAnalysis).init(.{
        .iter_limit = 5,
        .node_limit = 500,
        .scheduler = .simple,
    });
    var rep = try runner.run(&g, &rules);
    defer rep.deinit(testing.allocator);
    try g.checkInvariants();

    const ab = try g.add(.{ .add = .{ a, b } });
    const factored = try g.add(.{ .mul = .{ x, ab } });
    try testing.expect(g.areEquivalent(sum_ab, factored));
}

// ============================================================================
// Test 14: G3 Graphviz .dot & egraph-serialize JSON Export + Exhaustive OOM
// ============================================================================

test "Serialization: Graphviz .dot and egraph-serialize JSON export + std.json validation" {
    var g = EGraph(Math, NoAnalysis).init(testing.allocator);
    defer g.deinit();

    const a = try g.add(.{ .sym = 'a' });
    const two = try g.add(.{ .num = 2 });
    const mul_node = try g.add(.{ .mul = .{ a, two } });
    const add_node = try g.add(.{ .add = .{ a, a } });
    _ = try g.union_(mul_node, add_node);
    _ = try g.rebuild();
    try g.checkInvariants();

    const root = g.find(mul_node);

    // 1. Validate Graphviz DOT export
    const dot = try eg.serialize.toDot(Math, NoAnalysis, testing.allocator, &g, .{
        .graph_name = "test_egraph",
    });
    defer testing.allocator.free(dot);
    try testing.expect(std.mem.indexOf(u8, dot, "digraph test_egraph") != null);
    try testing.expect(std.mem.indexOf(u8, dot, "subgraph cluster_eclass_") != null);
    try testing.expect(std.mem.indexOf(u8, dot, "lhead=cluster_eclass_") != null);
    try testing.expect(std.mem.indexOf(u8, dot, "num(2)") != null);

    // 2. Validate egraph-serialize JSON export with actual std.json parser!
    const json_bytes = try eg.serialize.toJson(Math, NoAnalysis, testing.allocator, &g, .{
        .root_eclasses = &.{root},
    });
    defer testing.allocator.free(json_bytes);

    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json_bytes, .{});
    defer parsed.deinit();

    const obj = parsed.value.object;
    const nodes_obj = obj.get("nodes").?.object;
    const roots_arr = obj.get("root_eclasses").?.array;
    const class_data_obj = obj.get("class_data").?.object;

    try testing.expectEqual(g.nodeCount(), nodes_obj.count());
    try testing.expectEqual(@as(usize, 1), roots_arr.items.len);
    try testing.expectEqual(g.classCount(), class_data_obj.count());
}

fn oomScenarioG3MultiPatternAndSerialize(allocator: Allocator) !void {
    var g = EGraph(Math, NoAnalysis).init(allocator);
    defer g.deinit();

    const x = try g.add(.{ .sym = 'x' });
    const a = try g.add(.{ .sym = 'a' });
    const b = try g.add(.{ .sym = 'b' });
    const y1 = try g.add(.{ .mul = .{ x, a } });
    const y2 = try g.add(.{ .mul = .{ x, b } });
    _ = try g.add(.{ .add = .{ y1, y2 } });
    try g.ensureOpIndex();

    const p0: Id = .fromIndex(0);
    const p1: Id = .fromIndex(1);
    const pat1 = Pattern(Math).fromSlice(&.{
        .{ .variable = .fromIndex(0) },
        .{ .variable = .fromIndex(1) },
        .{ .enode = .{ .mul = .{ p0, p1 } } },
    });
    const pat2 = Pattern(Math).fromSlice(&.{
        .{ .variable = .fromIndex(0) },
        .{ .variable = .fromIndex(2) },
        .{ .enode = .{ .mul = .{ p0, p1 } } },
    });
    const mp = eg.MultiPattern(Math).init(&.{
        .{ .root_var = .fromIndex(3), .pattern = pat1 },
        .{ .root_var = .fromIndex(4), .pattern = pat2 },
    });

    var substs: std.ArrayList(eg.Subst) = .empty;
    defer {
        for (substs.items) |*s| s.deinit(allocator);
        substs.deinit(allocator);
    }
    try mp.search(allocator, &g, &substs, 4);

    const dot = try eg.serialize.toDot(Math, NoAnalysis, allocator, &g, .{});
    defer allocator.free(dot);

    const json_bytes = try eg.serialize.toJson(Math, NoAnalysis, allocator, &g, .{
        .root_eclasses = &.{y1},
    });
    defer allocator.free(json_bytes);
}

test "OOM safety: zero leaks in MultiPattern and .dot/JSON Serialization" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG3MultiPatternAndSerialize, .{});
}

// ============================================================================
// Test 15: G4 Composable Schedule Combinators (Runner + Relational Database)
// ============================================================================

test "Schedule combinators: seq(saturate(alg), repeat(2, strength), saturate(cancel)) on Runner and Database" {
    // 1. Runner.runSchedule: 3 staged rulesets on EGraph
    {
        var g = EGraph(Math, ConstantFold).init(testing.allocator);
        defer g.deinit();

        const x = try g.add(.{ .sym = 'x' });
        const zero = try g.add(.{ .num = 0 });
        const one = try g.add(.{ .num = 1 });
        const two = try g.add(.{ .num = 2 });
        const t1 = try g.add(.{ .add = .{ x, zero } }); // -> x (rs0)
        const t2 = try g.add(.{ .mul = .{ t1, two } }); // -> x << 1 (rs1)
        const root = try g.add(.{ .mul = .{ t2, one } }); // -> t2 (rs2)

        const v0: Id = .fromIndex(0);
        const v1: Id = .fromIndex(1);

        const rs0_alg = [_]Rewrite(Math, ConstantFold){
            Rewrite(Math, ConstantFold).init(
                "add-zero",
                Pattern(Math).fromSlice(&.{
                    .{ .variable = .fromIndex(0) },
                    .{ .enode = .{ .num = 0 } },
                    .{ .enode = .{ .add = .{ v0, v1 } } },
                }),
                Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
            ),
        };
        const rs1_strength = [_]Rewrite(Math, ConstantFold){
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
        };
        const rs2_cleanup = [_]Rewrite(Math, ConstantFold){
            Rewrite(Math, ConstantFold).init(
                "mul-one",
                Pattern(Math).fromSlice(&.{
                    .{ .variable = .fromIndex(0) },
                    .{ .enode = .{ .num = 1 } },
                    .{ .enode = .{ .mul = .{ v0, v1 } } },
                }),
                Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
            ),
        };

        const rulesets = [_][]const Rewrite(Math, ConstantFold){ &rs0_alg, &rs1_strength, &rs2_cleanup };
        const s0 = eg.Schedule.run(.fromIndex(0));
        const s1 = eg.Schedule.run(.fromIndex(1));
        const s2 = eg.Schedule.run(.fromIndex(2));
        const plan = eg.Schedule.sequence(&.{
            eg.Schedule.saturateBody(&s0),
            eg.Schedule.repeatN(2, &s1),
            eg.Schedule.saturateBody(&s2),
        });

        const runner = Runner(Math, ConstantFold).init(.{
            .iter_limit = 30,
            .node_limit = 1000,
            .scheduler = .simple,
        });
        var rep = try runner.runSchedule(&g, &rulesets, plan);
        defer rep.deinit(testing.allocator);
        try g.checkInvariants();

        const x_shl_1 = try g.add(.{ .shl = .{ x, one } });
        try testing.expect(g.areEquivalent(root, x_shl_1));
        try testing.expect(rep.iterations >= 4);
    }

    // 2. relational.Database.runSchedule + runScheduleParallel: staged Datalog pipeline
    //    Stage 0 (saturate): compute Path transitive closure from Edge
    //    Stage 1 (repeat 1): promote reachable pairs (0, y) into ReachFromZero(y)
    for ([_]usize{ 1, 4 }) |nt| {
        const rel = eg.relational;
        var db = rel.Database.init(testing.allocator);
        defer db.deinit();

        const edge_tbl = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
        const path_tbl = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });
        const reach0_tbl = try db.addTable(.{ .name = "Reach0", .arity = 1, .n_keys = 1 });

        // Chain 0 -> 1 -> 2 -> 3 -> 4 plus disconnected 10 -> 11
        const edges = [_][2]rel.Value{ .{ 0, 1 }, .{ 1, 2 }, .{ 2, 3 }, .{ 3, 4 }, .{ 10, 11 } };
        for (edges) |e| {
            _ = try db.insert(edge_tbl, &e);
            _ = try db.insert(path_tbl, &e);
        }

        const rs0_tc = [_]rel.RelationalRule{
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
        const rs1_project = [_]rel.RelationalRule{
            .{
                .name = "reach-from-zero",
                .query = .{
                    .atoms = &.{
                        .{ .table = path_tbl, .terms = &.{ .{ .constant = 0 }, .{ .variable = 0 } } },
                    },
                },
                .actions = &.{
                    .{ .insert = .{ .table = reach0_tbl, .args = &.{.{ .variable = 0 }} } },
                },
            },
        };

        const rulesets = [_][]const rel.RelationalRule{ &rs0_tc, &rs1_project };
        const s_tc = eg.Schedule.run(.fromIndex(0));
        const s_proj = eg.Schedule.run(.fromIndex(1));
        const plan = eg.Schedule.sequence(&.{
            eg.Schedule.saturateBody(&s_tc),
            eg.Schedule.repeatN(1, &s_proj),
        });

        const st = try db.runScheduleParallel(&rulesets, plan, 50, nt);
        try testing.expect(st.saturated);
        // Reachable from 0: {1, 2, 3, 4} = 4 rows; 10 & 11 NOT reachable!
        try testing.expectEqual(@as(usize, 4), db.getTable(reach0_tbl).rowCount());
        try testing.expect(db.lookup(reach0_tbl, &.{4}) != null);
        try testing.expect(db.lookup(reach0_tbl, &.{11}) == null);
    }
}

// ============================================================================
// Test 16: G4 Relational Row Deletion, Subsumption & In-Place Compaction
// ============================================================================

test "Relational delete & subsume semantics + declarative RuleAction + auto-compaction" {
    const rel = eg.relational;
    var db = rel.Database.init(testing.allocator);
    defer db.deinit();

    const item_tbl = try db.addTable(.{ .name = "Item", .arity = 2, .n_keys = 1 });
    const out_tbl = try db.addTable(.{ .name = "Out", .arity = 1, .n_keys = 1 });

    // Insert items: (1, 10), (2, 20), (3, 30)
    _ = try db.insert(item_tbl, &.{ 1, 10 });
    _ = try db.insert(item_tbl, &.{ 2, 20 });
    _ = try db.insert(item_tbl, &.{ 3, 30 });

    // 1. Delete key 2 -> gone from both lookup AND FreeJoin!
    try testing.expect(db.deleteKey(item_tbl, &.{2}));
    try testing.expect(!db.deleteKey(item_tbl, &.{2}));
    try testing.expect(db.lookup(item_tbl, &.{2}) == null);
    try testing.expectEqual(@as(usize, 2), db.getTable(item_tbl).rowCount());

    // 2. Subsume key 1 -> STILL alive & extractable via lookupKey/getRow,
    //    but masked out of FreeJoin rule matching!
    try testing.expect(try db.subsumeKey(item_tbl, &.{1}));
    try testing.expect(!(try db.subsumeKey(item_tbl, &.{1})));
    const sub_row = db.lookup(item_tbl, &.{1}).?;
    try testing.expect(db.getTable(item_tbl).isAlive(sub_row));
    try testing.expect(db.getTable(item_tbl).isSubsumed(sub_row));
    try testing.expectEqual(@as(usize, 2), db.getTable(item_tbl).rowCount());
    try testing.expectEqual(@as(usize, 1), db.getTable(item_tbl).activeRowCount());
    try testing.expect(db.getTable(item_tbl).lookupActiveKey(&.{1}) == null);

    // 3. Declarative RuleAction.subsume: rule matches only active item (3, 30),
    //    writes Out(30) and subsumes Item(3) so it won't fire again!
    const rules = [_]rel.RelationalRule{
        .{
            .name = "consume-item",
            .query = .{
                .atoms = &.{
                    .{ .table = item_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                },
            },
            .actions = &.{
                .{ .insert = .{ .table = out_tbl, .args = &.{.{ .variable = 1 }} } },
                .{ .subsume = .{ .table = item_tbl, .keys = &.{.{ .variable = 0 }} } },
            },
        },
    };
    const st = try db.runRules(&rules, 10);
    try testing.expect(st.saturated);
    // Only Out(30) was emitted (Item(1) was subsumed, Item(2) was deleted)!
    try testing.expectEqual(@as(usize, 1), db.getTable(out_tbl).rowCount());
    try testing.expect(db.lookup(out_tbl, &.{30}) != null);
    try testing.expect(db.lookup(out_tbl, &.{10}) == null);
    // Item(3) is now subsumed (still extractable via lookup, 0 active rows left)!
    try testing.expect(db.lookup(item_tbl, &.{3}) != null);
    try testing.expectEqual(@as(usize, 2), db.getTable(item_tbl).rowCount());
    try testing.expectEqual(@as(usize, 0), db.getTable(item_tbl).activeRowCount());

    // 4. Bulk deletion + zero-allocation in-place compaction preserving lookup & subsumption!
    for (10..310) |k| {
        _ = try db.insert(item_tbl, &.{ @intCast(k), @intCast(k * 2) });
    }
    for (10..290) |k| {
        try testing.expect(db.deleteKey(item_tbl, &.{@intCast(k)}));
    }
    const slots_before = db.getTable(item_tbl).totalSlots();
    db.compactAll();
    const t = db.getTable(item_tbl);
    try testing.expect(t.totalSlots() < slots_before);
    try testing.expectEqual(t.rowCount(), t.totalSlots());
    try testing.expectEqual(@as(usize, 22), t.rowCount()); // keys 1, 3, and 290..310
    try testing.expectEqual(@as(usize, 20), t.activeRowCount()); // keys 1 and 3 remain subsumed!
    try testing.expect(t.isSubsumed(t.lookupKey(&.{1}).?));
    try testing.expect(t.isSubsumed(t.lookupKey(&.{3}).?));
    const r300 = t.lookupKey(&.{300}).?;
    try testing.expectEqual(@as(rel.Value, 600), t.getCell(r300, 1));
    try testing.expect(!t.isSubsumed(r300));
}

// ============================================================================
// Test 17: G4 Shortest-Proof Compression in ExplanationForest
// ============================================================================

test "Explanations: BFS shortest-proof compression exploits redundant shortcut unions" {
    var g = EGraph(Math, NoAnalysis).init(testing.allocator);
    defer g.deinit();
    try g.enableExplanations();

    // Build a 5-step transitive equivalence chain: t0 -r1-> t1 -r2-> t2 -r3-> t3 -r4-> t4 -r5-> t5
    const t0 = try g.add(.{ .sym = 'a' });
    const t1 = try g.add(.{ .sym = 'b' });
    const t2 = try g.add(.{ .sym = 'c' });
    const t3 = try g.add(.{ .sym = 'd' });
    const t4 = try g.add(.{ .sym = 'e' });
    const t5 = try g.add(.{ .sym = 'f' });
    const unrelated = try g.add(.{ .sym = 'z' });

    _ = try g.unionWithReason(t0, t1, "r1");
    _ = try g.unionWithReason(t1, t2, "r2");
    _ = try g.unionWithReason(t2, t3, "r3");
    _ = try g.unionWithReason(t3, t4, "r4");
    _ = try g.unionWithReason(t4, t5, "r5");

    // Now fire redundant shortcut rewrites between already-equivalent terms!
    _ = try g.unionWithReason(t1, t4, "mid-shortcut");
    _ = try g.unionWithReason(t0, t5, "direct-shortcut");
    _ = try g.rebuild();

    // LCA spanning-tree proof takes 5 steps; BFS shortest-proof compresses it to 1 step!
    var lca_proof = try g.explainEquivalence(testing.allocator, t0, t5);
    defer lca_proof.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 5), lca_proof.len());

    var short_proof = try g.explainShortestEquivalence(testing.allocator, t0, t5);
    defer short_proof.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), short_proof.len());
    try testing.expectEqual(t0, short_proof.steps.items[0].from);
    try testing.expectEqual(t5, short_proof.steps.items[0].to);
    try testing.expect(!short_proof.steps.items[0].reversed);
    try testing.expectEqualStrings("direct-shortcut", short_proof.steps.items[0].justification.rule);

    // Reverse direction (t5 -> t0) also compresses to 1 reversed step!
    var rev_proof = try g.explainShortestEquivalence(testing.allocator, t5, t0);
    defer rev_proof.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), rev_proof.len());
    try testing.expect(rev_proof.steps.items[0].reversed);
    try testing.expectEqual(t5, rev_proof.steps.items[0].from);
    try testing.expectEqual(t0, rev_proof.steps.items[0].to);

    // Mid shortcut t1 -> t4 compresses 3 steps to 1 step!
    var mid_proof = try g.explainShortestEquivalence(testing.allocator, t1, t4);
    defer mid_proof.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), mid_proof.len());
    try testing.expectEqualStrings("mid-shortcut", mid_proof.steps.items[0].justification.rule);

    // Unrelated term still returns NotEquivalent; reflexive returns 0 steps.
    try testing.expectError(error.NotEquivalent, g.explainShortestEquivalence(testing.allocator, t0, unrelated));
    var refl = try g.explainShortestEquivalence(testing.allocator, t2, t2);
    defer refl.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 0), refl.len());
}

fn oomScenarioG4SchedulesSubsumptionAndShortestProof(allocator: Allocator) !void {
    // 1. Relational runSchedule + delete + subsume + compact
    const rel = eg.relational;
    var db = rel.Database.init(allocator);
    defer db.deinit();

    const tbl = try db.addTable(.{ .name = "T", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b01 });
    const out = try db.addTable(.{ .name = "O", .arity = 1, .n_keys = 1 });
    _ = try db.insert(tbl, &.{ 0, 10 });
    _ = try db.insert(tbl, &.{ 1, 20 });
    _ = try db.subsumeKey(tbl, &.{0});

    const rs0 = [_]rel.RelationalRule{
        .{
            .name = "emit-and-subsume",
            .query = .{
                .atoms = &.{
                    .{ .table = tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                },
            },
            .actions = &.{
                .{ .insert = .{ .table = out, .args = &.{.{ .variable = 1 }} } },
                .{ .subsume = .{ .table = tbl, .keys = &.{.{ .variable = 0 }} } },
            },
        },
    };
    const rulesets = [_][]const rel.RelationalRule{&rs0};
    const s0 = eg.Schedule.run(.fromIndex(0));
    const plan = eg.Schedule.saturateBody(&s0);
    _ = try db.runSchedule(&rulesets, plan, 5);
    _ = db.deleteKey(tbl, &.{0});
    db.compactAll();

    // 2. Runner.runSchedule + Shortest-Proof Explanation compression
    var g = EGraph(Math, NoAnalysis).init(allocator);
    defer g.deinit();
    try g.enableExplanations();
    const a = try g.add(.{ .sym = 'a' });
    const b = try g.add(.{ .sym = 'b' });
    const c = try g.add(.{ .sym = 'c' });
    _ = try g.unionWithReason(a, b, "r1");
    _ = try g.unionWithReason(b, c, "r2");
    _ = try g.unionWithReason(a, c, "shortcut");
    _ = try g.rebuild();

    var sp = try g.explainShortestEquivalence(allocator, a, c);
    defer sp.deinit(allocator);

    const v0: Id = .fromIndex(0);
    const v1: Id = .fromIndex(1);
    const e_rs0 = [_]Rewrite(Math, NoAnalysis){
        Rewrite(Math, NoAnalysis).init(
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
    _ = try g.add(.{ .add = .{ a, b } });
    const e_rulesets = [_][]const Rewrite(Math, NoAnalysis){&e_rs0};
    const e_s0 = eg.Schedule.run(.fromIndex(0));
    const runner = Runner(Math, NoAnalysis).init(.{ .iter_limit = 3, .node_limit = 100, .scheduler = .simple });
    var rep = try runner.runSchedule(&g, &e_rulesets, eg.Schedule.repeatN(2, &e_s0));
    defer rep.deinit(allocator);
}

test "OOM safety: zero leaks in G4 Schedule combinators, Subsumption/Delete, and Shortest-Proof Compression" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG4SchedulesSubsumptionAndShortestProof, .{});
}

// ============================================================================
// Test 18: G5 SIMD @Vector(16, u8) Swiss-Tag FlatHashcons Wrap & Tombstone Stress
// ============================================================================

test "SIMD @Vector(16, u8) Swiss-Tag FlatHashcons: mirror-tail wrap, tombstones & rehash stress" {
    const HC = @import("hashcons.zig").FlatHashcons(Math);
    var hc: HC = .empty;
    defer hc.deinit(testing.allocator);

    // Insert 2,000 nodes across multiple rehashes (64 -> 256 -> 1024 -> 4096).
    for (0..2_000) |i| {
        const key = Math{ .num = @intCast(i) };
        const pr = hc.probe(key);
        try testing.expect(!pr.found);
        const grew = try hc.ensureSpace(testing.allocator);
        if (grew) {
            hc.putAssumeCapacity(key, Id.fromIndex(i));
        } else {
            hc.insertAtSlot(pr.slot, pr.fp, key, Id.fromIndex(i));
        }
    }
    try testing.expectEqual(@as(usize, 2_000), hc.count());

    // Delete 1,200 nodes (creating dense tombstones including slots 0..15 & wrap tail).
    for (0..1_200) |i| {
        const key = Math{ .num = @intCast(i) };
        const removed = hc.fetchRemove(key);
        try testing.expect(removed != null);
        try testing.expectEqual(Id.fromIndex(i), removed.?.value);
        try testing.expect(hc.get(key) == null);
    }
    try testing.expectEqual(@as(usize, 800), hc.count());

    // Verify all 800 survivors still hit via SIMD probing!
    for (1_200..2_000) |i| {
        const got = hc.get(.{ .num = @intCast(i) });
        try testing.expectEqual(Id.fromIndex(i), got.?);
    }

    // Re-insert 2,000 new keys triggering tombstone reclamation & mirror-tail sync!
    for (2_000..4_000) |i| {
        try hc.put(testing.allocator, .{ .num = @intCast(i) }, Id.fromIndex(i));
    }
    try testing.expectEqual(@as(usize, 2_800), hc.count());
    for (1_200..4_000) |i| {
        try testing.expectEqual(Id.fromIndex(i), hc.get(.{ .num = @intCast(i) }).?);
    }
}

// ============================================================================
// Test 19: G5 Parallel E-Machine Saturation with Pre-Warmed ParallelPool
// ============================================================================

test "Parallel E-Machine Saturation: runWithPool 1T vs 4T vs 8T exact determinism" {
    const v0: Id = .fromIndex(0);
    const v1: Id = .fromIndex(1);
    const v2: Id = .fromIndex(2);
    const rules = [_]Rewrite(Math, ConstantFold){
        Rewrite(Math, ConstantFold).init("add-comm", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .add = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .add = .{ v1, v0 } } } })),
        Rewrite(Math, ConstantFold).init("mul-comm", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .mul = .{ v1, v0 } } } })),
        Rewrite(Math, ConstantFold).init("add-assoc", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v1, v2 } } }, .{ .enode = .{ .add = .{ v0, .fromIndex(3) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ .fromIndex(3), v2 } } } })),
        Rewrite(Math, ConstantFold).init("mul-one", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})),
        Rewrite(Math, ConstantFold).init("add-zero", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .add = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})),
    };

    const runCase = struct {
        fn go(nt: usize, rw: []const Rewrite(Math, ConstantFold)) !struct {
            nodes: usize,
            classes: usize,
            matches: usize,
            apps: usize,
        } {
            var g = EGraph(Math, ConstantFold).init(testing.allocator);
            defer g.deinit();
            const x = try g.add(.{ .sym = 'x' });
            const zero = try g.add(.{ .num = 0 });
            const one = try g.add(.{ .num = 1 });
            for (0..180) |i| {
                const k = try g.add(.{ .num = @intCast(i + 2) });
                const a = try g.add(.{ .add = .{ x, k } });
                const b = try g.add(.{ .add = .{ a, zero } });
                _ = try g.add(.{ .mul = .{ b, one } });
            }

            var pool: ?*eg.parallel.ParallelPool = null;
            if (nt > 1) pool = try eg.parallel.ParallelPool.init(testing.allocator, nt);
            defer if (pool) |p| p.deinit();

            const runner = Runner(Math, ConstantFold).init(.{
                .iter_limit = 5,
                .node_limit = 10_000,
                .scheduler = .{ .backoff = .{ .match_limit = 500, .ban_length = 2 } },
                .num_threads = nt,
            });
            var rep = try runner.runWithPool(&g, rw, pool);
            defer rep.deinit(testing.allocator);
            try g.checkInvariants();

            return .{
                .nodes = rep.egraph_nodes,
                .classes = rep.egraph_classes,
                .matches = rep.total_matches,
                .apps = rep.total_applications,
            };
        }
    }.go;

    const r1 = try runCase(1, &rules);
    const r4 = try runCase(4, &rules);
    const r8 = try runCase(8, &rules);

    try testing.expectEqual(r1.nodes, r4.nodes);
    try testing.expectEqual(r1.classes, r4.classes);
    try testing.expectEqual(r1.matches, r4.matches);
    try testing.expectEqual(r1.apps, r4.apps);
    try testing.expectEqual(r1.nodes, r8.nodes);
    try testing.expectEqual(r1.classes, r8.classes);
    try testing.expectEqual(r1.matches, r8.matches);
    try testing.expectEqual(r1.apps, r8.apps);
}

// ============================================================================
// Test 20: G5 Exact Branch-and-Bound OptimalDagExtractor Beats Greedy on
//          Adversarial Multi-Root & Diamond Shared-Subexpression Fixtures
// ============================================================================

test "OptimalDagExtractor: provably beats greedy extraction on adversarial diamond & multi-root DAGs" {
    const DagLang = union(enum) {
        cheap_leaf: u8, // cost = 5 (locally cheaper than shared!)
        shared_heavy: void, // cost = 6 (expensive alone, optimal when shared!)
        use_shared_a: [1]Id, // cost = 1 (total local tree cost = 1 + 6 = 7 > 5!)
        use_shared_b: [1]Id, // cost = 1 (total local tree cost = 1 + 6 = 7 > 5!)
        use_shared_dom: [1]Id, // cost = 9 (strictly dominated by use_shared_a!)
        combine: [2]Id, // cost = 1

        pub fn children(self: *const @This()) []const Id {
            return switch (self.*) {
                .cheap_leaf, .shared_heavy => &.{},
                .use_shared_a => |*c| c,
                .use_shared_b => |*c| c,
                .use_shared_dom => |*c| c,
                .combine => |*c| c,
            };
        }

        pub fn childrenMut(self: *@This()) []Id {
            return switch (self.*) {
                .cheap_leaf, .shared_heavy => &.{},
                .use_shared_a => |*c| c,
                .use_shared_b => |*c| c,
                .use_shared_dom => |*c| c,
                .combine => |*c| c,
            };
        }
    };

    const AdvCost = struct {
        pub const Cost = usize;
        pub fn nodeCost(_: *const @This(), n: *const DagLang) usize {
            return switch (n.*) {
                .cheap_leaf => 5,
                .shared_heavy => 6,
                .use_shared_a, .use_shared_b, .combine => 1,
                .use_shared_dom => 9,
            };
        }
    };

    var g = EGraph(DagLang, NoAnalysis).init(testing.allocator);
    defer g.deinit();

    const s = try g.add(.{ .shared_heavy = {} });

    // Branch A: cheap_leaf(1) [cost 5] == use_shared_a(S) [local tree cost 7] == use_shared_dom(S) [dominated, cost 9]
    const a_local = try g.add(.{ .cheap_leaf = 1 });
    const a_shared = try g.add(.{ .use_shared_a = .{s} });
    const a_dom = try g.add(.{ .use_shared_dom = .{s} });
    _ = try g.union_(a_local, a_shared);
    _ = try g.union_(a_local, a_dom);

    // Branch B: cheap_leaf(2) [cost 5] == use_shared_b(S) [local tree cost 7]
    const b_local = try g.add(.{ .cheap_leaf = 2 });
    const b_shared = try g.add(.{ .use_shared_b = .{s} });
    _ = try g.union_(b_local, b_shared);

    // Diamond root combining A and B:
    // - Greedy TreeExtractor picks cheap_leaf(1) [5] + cheap_leaf(2) [5] + combine [1] = 11!
    // - True global optimal DAG shares S ONCE: S [6] + use_shared_a [1] + use_shared_b [1] + combine [1] = 9!
    const diamond_root = try g.add(.{ .combine = .{ a_local, b_local } });
    _ = try g.rebuild();
    try g.checkInvariants();

    const cost_fn = AdvCost{};

    // 1. Confirm greedy TreeExtractor is strictly suboptimal (cost = 11 > 9)!
    var tree_ext = try TreeExtractor(DagLang, NoAnalysis, AdvCost).init(testing.allocator, &g, &cost_fn);
    defer tree_ext.deinit();
    var tree_res = try tree_ext.extractBest(diamond_root);
    defer tree_res.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 11), tree_res.cost);

    // 2. Single-root diamond: OptimalDagExtractor provably finds true global minimum cost = 9 & prunes dominated node!
    const opt_ext = eg.OptimalDagExtractor(DagLang, NoAnalysis, AdvCost).init(testing.allocator, &g, &cost_fn, .{});
    var diamond_res = try opt_ext.extract(diamond_root);
    defer diamond_res.deinit(testing.allocator);
    try testing.expect(diamond_res.is_exact);
    try testing.expectEqual(@as(usize, 9), diamond_res.cost);
    try testing.expect(diamond_res.nodes_pruned >= 1); // `use_shared_dom` pruned by dominance!
    try testing.expectEqual(@as(usize, 4), diamond_res.dag.len()); // S, use_shared_a, use_shared_b, combine

    // 3. Multi-root shared extraction: {A, B} -> greedy = 5 + 5 = 10, OptimalDagExtractor = 6 + 1 + 1 = 8!
    const roots = [_]Id{ a_local, b_local };
    var multi_res = try opt_ext.extractMany(&roots);
    defer multi_res.deinit(testing.allocator);
    try testing.expect(multi_res.is_exact);
    try testing.expectEqual(@as(usize, 8), multi_res.cost);
    try testing.expectEqual(@as(usize, 2), multi_res.dag.rootSlice().len);

    // 4. Configurable state_budget = 0 graceful fallback still produces valid acyclic DAG!
    const budget_ext = eg.OptimalDagExtractor(DagLang, NoAnalysis, AdvCost).init(testing.allocator, &g, &cost_fn, .{
        .state_budget = 0,
    });
    var fb_res = try budget_ext.extract(diamond_root);
    defer fb_res.deinit(testing.allocator);
    try testing.expect(!fb_res.is_exact);
    try testing.expect(fb_res.cost <= 11);
}

fn oomScenarioG5OptimalDagAndSimdHashcons(allocator: Allocator) !void {
    var g = EGraph(Math, NoAnalysis).init(allocator);
    defer g.deinit();

    const a = try g.add(.{ .sym = 'a' });
    const b = try g.add(.{ .sym = 'b' });
    const ab = try g.add(.{ .mul = .{ a, b } });
    const ab2 = try g.add(.{ .mul = .{ b, a } });
    _ = try g.union_(ab, ab2);
    const r1 = try g.add(.{ .add = .{ ab, a } });
    const r2 = try g.add(.{ .add = .{ ab2, b } });
    _ = try g.rebuild();

    const ast = AstSize(Math){};
    const opt = eg.OptimalDagExtractor(Math, NoAnalysis, AstSize(Math)).init(allocator, &g, &ast, .{});
    const roots = [_]Id{ r1, r2 };
    var res = try opt.extractMany(&roots);
    defer res.deinit(allocator);
}

test "OOM safety: zero leaks in G5 SIMD FlatHashcons & Exact OptimalDagExtractor" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG5OptimalDagAndSimdHashcons, .{});
}

// ============================================================================
// Test 21: G6 True Semi-Naive Delta Free-Join & E-Machine Parity + TrieCache
// ============================================================================

test "Semi-Naive DeltaPlan, TrieCache & E-Machine: exact parity vs Naive with fewer matches" {
    // 1. Verify DeltaPlan compiles exact non-overlapping branches and skips empty deltas.
    const plan0 = eg.DeltaPlan.compile(3, 0, &.{ true, true, true });
    try testing.expectEqual(@as(usize, 1), plan0.len); // prev_ep == 0 => only branch 0 runs!
    try testing.expectEqual(@as(usize, 0), plan0.slice()[0].delta_atom_idx);

    const plan1 = eg.DeltaPlan.compile(3, 1, &.{ true, false, true });
    try testing.expectEqual(@as(usize, 2), plan1.len); // skips atom 1 (no delta)!
    try testing.expectEqual(eg.DeltaPartition.Mode.delta, plan1.slice()[0].modeOf(0));
    try testing.expectEqual(eg.DeltaPartition.Mode.all, plan1.slice()[0].modeOf(1));
    try testing.expectEqual(eg.DeltaPartition.Mode.old, plan1.slice()[1].modeOf(0));
    try testing.expectEqual(eg.DeltaPartition.Mode.old, plan1.slice()[1].modeOf(1));
    try testing.expectEqual(eg.DeltaPartition.Mode.delta, plan1.slice()[1].modeOf(2));

    // 2. Relational Transitive Closure: Naive vs Semi-Naive + TrieCache exact parity!
    const rel = eg.relational;
    const runTC = struct {
        fn go(semi: bool) !struct { rows: u32, matches: usize, cache_hits: usize } {
            var db = rel.Database.init(testing.allocator);
            defer db.deinit();
            const edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
            const path = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });
            const n: u32 = 40;
            for (0..n) |i| {
                const u: u32 = @intCast(i);
                const v: u32 = @intCast((i + 1) % n);
                _ = try db.insert(edge, &.{ u, v });
                _ = try db.insert(path, &.{ u, v });
                const v2: u32 = @intCast((i + 3) % n);
                _ = try db.insert(edge, &.{ u, v2 });
                _ = try db.insert(path, &.{ u, v2 });
            }
            const rules = [_]rel.RelationalRule{.{
                .name = "tc",
                .query = .{ .atoms = &.{
                    .{ .table = path, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                    .{ .table = edge, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                } },
                .actions = &.{
                    .{ .insert = .{ .table = path, .args = &.{ .{ .variable = 0 }, .{ .variable = 2 } } } },
                },
            }};
            const st = if (semi) try db.runRules(&rules, 30) else try db.runRulesNaive(&rules, 30);
            try testing.expect(st.saturated);
            return .{
                .rows = db.getTable(path).live_rows,
                .matches = st.total_matches,
                .cache_hits = db.trie_cache.hits,
            };
        }
    }.go;

    const r_naive = try runTC(false);
    const r_semi = try runTC(true);
    try testing.expectEqual(r_naive.rows, r_semi.rows);
    try testing.expectEqual(@as(u32, 40 * 40), r_semi.rows);
    try testing.expect(r_semi.matches < r_naive.matches);
    try testing.expect(r_semi.cache_hits > 0); // Immutable Edge trie reused across iterations!

    // 3. E-Machine Runner: Naive vs Semi-Naive exact parity on multi-iteration algebra!
    const v0: Id = .fromIndex(0);
    const v1: Id = .fromIndex(1);
    const rules = [_]Rewrite(Math, ConstantFold){
        Rewrite(Math, ConstantFold).init("add-zero", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .add = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})),
        Rewrite(Math, ConstantFold).init("mul-one", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})),
        Rewrite(Math, ConstantFold).init("add-comm", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .add = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .add = .{ v1, v0 } } } })),
        Rewrite(Math, ConstantFold).init("sub-self", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .sub = .{ v0, v0 } } } }), Pattern(Math).fromSlice(&.{.{ .enode = .{ .num = 0 } }})),
    };

    const runEg = struct {
        fn go(semi: bool, rws: []const Rewrite(Math, ConstantFold)) !struct { nodes: usize, classes: usize, matches: usize } {
            var g = EGraph(Math, ConstantFold).init(testing.allocator);
            defer g.deinit();
            const x = try g.add(.{ .sym = 'x' });
            const zero = try g.add(.{ .num = 0 });
            const one = try g.add(.{ .num = 1 });
            // Untouched static sub-forest (Naive rescans all 200+ nodes every iteration; Semi-Naive skips them on iter >= 2!)
            const sy = try g.add(.{ .sym = 'y' });
            for (0..120) |j| {
                const k = try g.add(.{ .num = @intCast(100 + j) });
                const ab = try g.add(.{ .add = .{ sy, k } });
                _ = try g.add(.{ .mul = .{ ab, k } });
            }
            // Multi-step cascade requiring >= 4 iterations to saturate:
            var cur = x;
            for (0..12) |i| {
                const k = try g.add(.{ .num = @intCast(20 + i) });
                const t1 = try g.add(.{ .add = .{ cur, zero } });
                const t2 = try g.add(.{ .mul = .{ t1, one } });
                const t3 = try g.add(.{ .sub = .{ t2, t1 } }); // after t1==cur & t2==t1, sub(cur, cur) -> 0!
                cur = try g.add(.{ .add = .{ k, t3 } });
            }
            var rep = try Runner(Math, ConstantFold).init(.{
                .iter_limit = 8,
                .node_limit = 20_000,
                .scheduler = .simple,
                .semi_naive = semi,
            }).run(&g, rws);
            defer rep.deinit(testing.allocator);
            try g.checkInvariants();
            return .{ .nodes = rep.egraph_nodes, .classes = rep.egraph_classes, .matches = rep.total_matches };
        }
    }.go;

    const eg_naive = try runEg(false, &rules);
    const eg_semi = try runEg(true, &rules);
    try testing.expectEqual(eg_naive.nodes, eg_semi.nodes);
    try testing.expectEqual(eg_naive.classes, eg_semi.classes);
    try testing.expect(eg_semi.matches < eg_naive.matches);
}

// ============================================================================
// Test 22: G6 ColoredEGraph — Sibling Isolation, Hierarchical Inheritance & Base Immutability
// ============================================================================

test "ColoredEGraph: sibling isolation (x == 0 vs x == 1), hierarchical inheritance (A -> A1) & base immutability" {
    var base = EGraph(Math, NoAnalysis).init(testing.allocator);
    defer base.deinit();

    const x = try base.add(.{ .sym = 'x' });
    const y = try base.add(.{ .sym = 'y' });
    const z = try base.add(.{ .sym = 'z' });
    const zero = try base.add(.{ .num = 0 });
    const one = try base.add(.{ .num = 1 });
    const xy = try base.add(.{ .mul = .{ x, y } });
    const expr = try base.add(.{ .add = .{ xy, z } });
    _ = try base.rebuild();
    const base_nodes_before = base.nodeCount();
    const base_classes_before = base.classCount();

    var cg = try eg.ColoredEGraph(Math, NoAnalysis).init(testing.allocator, &base);
    defer cg.deinit();

    // Create two sibling assumption branches: Color A (x == 0) vs Color B (x == 1)
    const color_a = try cg.createColor(.base, .{ .label = "x == 0", .eq_lhs = x, .eq_rhs = zero });
    const color_b = try cg.createColor(.base, .{ .label = "x == 1", .eq_lhs = x, .eq_rhs = one });

    const v0: Id = .fromIndex(0);
    const v1: Id = .fromIndex(1);
    const rules = [_]eg.ColoredEGraph(Math, NoAnalysis).GuardedRule{
        .{ .rule = Rewrite(Math, NoAnalysis).init("mul-zero", Pattern(Math).fromSlice(&.{ .{ .enode = .{ .num = 0 } }, .{ .variable = .fromIndex(0) }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .enode = .{ .num = 0 } }})) },
        .{ .rule = Rewrite(Math, NoAnalysis).init("mul-one", Pattern(Math).fromSlice(&.{ .{ .enode = .{ .num = 1 } }, .{ .variable = .fromIndex(0) }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})) },
        .{ .rule = Rewrite(Math, NoAnalysis).init("add-zero-l", Pattern(Math).fromSlice(&.{ .{ .enode = .{ .num = 0 } }, .{ .variable = .fromIndex(0) }, .{ .enode = .{ .add = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})) },
    };

    _ = try cg.saturateColor(color_a, &rules, 5);
    _ = try cg.saturateColor(color_b, &rules, 5);

    // 1. Sibling isolation: Color A proves `expr == z`, Color B proves `expr == y + z` (and NOT `z`!)
    try testing.expect(cg.areEquivalentInColor(color_a, x, zero));
    try testing.expect(!cg.areEquivalentInColor(color_a, x, one));
    try testing.expect(cg.areEquivalentInColor(color_a, expr, z));

    try testing.expect(cg.areEquivalentInColor(color_b, x, one));
    try testing.expect(!cg.areEquivalentInColor(color_b, x, zero));
    try testing.expect(!cg.areEquivalentInColor(color_b, expr, z));

    // 2. Hierarchical child Color A1 (under Color A) adds `z == 0`: inherits `expr == z`, derives `expr == 0`!
    const color_a1 = try cg.createColor(color_a, .{ .label = "z == 0", .eq_lhs = z, .eq_rhs = zero });
    try testing.expect(cg.areEquivalentInColor(color_a1, x, zero)); // inherited from A
    try testing.expect(cg.areEquivalentInColor(color_a1, expr, zero)); // transitive A + A1!
    // Parent Color A must NOT see child Color A1's extra assumption!
    try testing.expect(!cg.areEquivalentInColor(color_a, z, zero));
    try testing.expect(!cg.areEquivalentInColor(color_a, expr, zero));

    // 3. Base e-graph remained 100% immutable & unpolluted!
    try testing.expectEqual(base_nodes_before, base.nodeCount());
    try testing.expectEqual(base_classes_before, base.classCount());
    try testing.expect(!cg.areEquivalentInColor(.base, x, zero));
    try testing.expect(!cg.areEquivalentInColor(.base, x, one));
    try testing.expect(!cg.areEquivalentInColor(.base, expr, z));

    // 4. Scoped optimal extraction chooses distinct optimal expressions per color!
    const ast = AstSize(Math){};
    var ext_base = try cg.extractBestInColor(AstSize(Math), testing.allocator, .base, expr, &ast);
    defer ext_base.expr.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 5), ext_base.cost); // (x * y) + z

    var ext_a = try cg.extractBestInColor(AstSize(Math), testing.allocator, color_a, expr, &ast);
    defer ext_a.expr.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), ext_a.cost); // z

    var ext_b = try cg.extractBestInColor(AstSize(Math), testing.allocator, color_b, expr, &ast);
    defer ext_b.expr.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 3), ext_b.cost); // y + z
}

// ============================================================================
// Test 23: G6 ColoredEGraph — Domain-Guarded IEEE-754 & Shape-Specialized Rewrites
// ============================================================================

test "ColoredEGraph: domain-guarded rewrites (NON_NEGATIVE, ALIGNED_128) fire only in matching colors" {
    const GuardLang = union(enum) {
        sym: u8,
        mul: [2]Id,
        sqrt: [1]Id,
        gemm: [2]Id,
        gemm_aligned_128: [2]Id,

        pub fn children(self: *const @This()) []const Id {
            return switch (self.*) {
                .sym => &.{},
                .mul => |*c| c,
                .sqrt => |*c| c,
                .gemm => |*c| c,
                .gemm_aligned_128 => |*c| c,
            };
        }

        pub fn childrenMut(self: *@This()) []Id {
            return switch (self.*) {
                .sym => &.{},
                .mul => |*c| c,
                .sqrt => |*c| c,
                .gemm => |*c| c,
                .gemm_aligned_128 => |*c| c,
            };
        }
    };

    const NON_NEGATIVE: u32 = 1;
    const ALIGNED_128: u32 = 2;

    var base = EGraph(GuardLang, NoAnalysis).init(testing.allocator);
    defer base.deinit();
    const x = try base.add(.{ .sym = 'x' });
    const w = try base.add(.{ .sym = 'w' });
    const xx = try base.add(.{ .mul = .{ x, x } });
    const sq = try base.add(.{ .sqrt = .{xx} });
    const mm = try base.add(.{ .gemm = .{ sq, w } });
    _ = try base.rebuild();

    var cg = try eg.ColoredEGraph(GuardLang, NoAnalysis).init(testing.allocator, &base);
    defer cg.deinit();

    const c_pos = try cg.createColor(.base, .{ .label = "x >= +0.0", .tag = NON_NEGATIVE });
    const c_pos_aligned = try cg.createColor(c_pos, .{ .label = "M % 128 == 0", .tag = ALIGNED_128 });
    const c_unknown = try cg.createColor(.base, .{ .label = "unknown", .tag = 99 });

    try testing.expect(cg.hasAssumption(c_pos, NON_NEGATIVE));
    try testing.expect(!cg.hasAssumption(c_pos, ALIGNED_128));
    try testing.expect(cg.hasAssumption(c_pos_aligned, NON_NEGATIVE)); // inherited!
    try testing.expect(cg.hasAssumption(c_pos_aligned, ALIGNED_128));
    try testing.expect(!cg.hasAssumption(c_unknown, NON_NEGATIVE));

    const v0: Id = .fromIndex(0);
    const v1: Id = .fromIndex(1);
    const guarded = [_]eg.ColoredEGraph(GuardLang, NoAnalysis).GuardedRule{
        .{
            .required_tag = NON_NEGATIVE,
            .rule = Rewrite(GuardLang, NoAnalysis).init(
                "sqrt-sq-nonneg",
                Pattern(GuardLang).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .mul = .{ v0, v0 } } }, .{ .enode = .{ .sqrt = .{v1} } } }),
                Pattern(GuardLang).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
            ),
        },
        .{
            .required_tag = ALIGNED_128,
            .rule = Rewrite(GuardLang, NoAnalysis).init(
                "gemm-aligned",
                Pattern(GuardLang).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .gemm = .{ v0, v1 } } } }),
                Pattern(GuardLang).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .gemm_aligned_128 = .{ v0, v1 } } } }),
            ),
        },
    };

    // Unknown color: neither guarded rule fires!
    try testing.expectEqual(@as(usize, 0), try cg.saturateColor(c_unknown, &guarded, 4));
    try testing.expect(!cg.areEquivalentInColor(c_unknown, sq, x));

    // NON_NEGATIVE color: sqrt(x*x) -> x fires, but aligned GEMM does NOT!
    try testing.expect(try cg.saturateColor(c_pos, &guarded, 4) >= 1);
    try testing.expect(cg.areEquivalentInColor(c_pos, sq, x));

    // Child NON_NEGATIVE + ALIGNED_128: BOTH fire and compose into `gemm_aligned_128(x, w)`!
    try testing.expect(try cg.saturateColor(c_pos_aligned, &guarded, 4) >= 1);
    const fast_mm = try cg.addInColor(c_pos_aligned, .{ .gemm_aligned_128 = .{ x, w } });
    try testing.expect(cg.areEquivalentInColor(c_pos_aligned, mm, fast_mm));
    // Parent `c_pos` and `.base` remain isolated from `ALIGNED_128`!
    try testing.expect(!cg.areEquivalentInColor(.base, sq, x));
}

// ============================================================================
// Test 24: G6 Multi-Root & Cost-Parameterized Exact `extractMultiRootOptimal`
// ============================================================================

test "extractMultiRootOptimal: 8L multi-root trunk + tapped skip head & dual hardware cost profiles" {
    const MultiLang = union(enum) {
        input: u16,
        norm: [1]Id,
        lin: [2]Id,
        act: [1]Id,
        fused_norm_lin: [2]Id,
        head_a: [1]Id,
        head_b: [1]Id,
        res: [2]Id,

        pub fn children(self: *const @This()) []const Id {
            return switch (self.*) {
                .input => &.{},
                .norm => |*c| c,
                .lin => |*c| c,
                .act => |*c| c,
                .fused_norm_lin => |*c| c,
                .head_a => |*c| c,
                .head_b => |*c| c,
                .res => |*c| c,
            };
        }

        pub fn childrenMut(self: *@This()) []Id {
            return switch (self.*) {
                .input => &.{},
                .norm => |*c| c,
                .lin => |*c| c,
                .act => |*c| c,
                .fused_norm_lin => |*c| c,
                .head_a => |*c| c,
                .head_b => |*c| c,
                .res => |*c| c,
            };
        }
    };

    // Parameterized hardware cost model (can switch latency-fusion vs reg-pressure profile!).
    const ProfileCost = struct {
        pub const Cost = f64;
        fused_cost: f64,
        pub fn nodeCost(self: *const @This(), n: *const MultiLang) f64 {
            return switch (n.*) {
                .input => 0.0,
                .norm => 8.0,
                .lin => 10.0,
                .act => 4.0,
                .fused_norm_lin => self.fused_cost,
                .head_a, .head_b => 3.0,
                .res => 2.0,
            };
        }
    };

    var g = EGraph(MultiLang, NoAnalysis).init(testing.allocator);
    defer g.deinit();

    var h = try g.add(.{ .input = 0 });
    var skip_root: Id = h;
    for (0..8) |layer| {
        const w = try g.add(.{ .input = @intCast(layer + 1) });
        const nm = try g.add(.{ .norm = .{h} });
        const ln = try g.add(.{ .lin = .{ nm, w } });
        const fused = try g.add(.{ .fused_norm_lin = .{ h, w } });
        _ = try g.union_(ln, fused);
        const ac = try g.add(.{ .act = .{ln} });
        h = try g.add(.{ .res = .{ ac, h } });
        if (layer == 3) skip_root = h; // Intermediate skip-connection output tapped at layer 4!
    }
    const root_a = try g.add(.{ .head_a = .{h} });
    const root_b = try g.add(.{ .head_b = .{h} });
    _ = try g.rebuild();

    const roots = [_]Id{ skip_root, root_a, root_b };

    // Profile 1: Fusion-favorable hardware (fused_norm_lin = 12 < 8 + 10 = 18) -> saves 6/layer!
    // Expected exact cost: 8 * (12 + 4 + 2) + 3 + 3 = 144 + 6 = 150.0!
    const prof_fused = ProfileCost{ .fused_cost = 12.0 };
    var res_fused = try eg.extractMultiRootOptimal(MultiLang, NoAnalysis, ProfileCost, testing.allocator, &g, &prof_fused, &roots, .{});
    defer res_fused.deinit(testing.allocator);
    try testing.expect(res_fused.is_exact);
    try testing.expectApproxEqAbs(@as(f64, 150.0), res_fused.cost, 1e-6);
    try testing.expectEqual(@as(usize, 3), res_fused.dag.rootSlice().len);
    try testing.expect(res_fused.cuts_solved >= 8);
    try testing.expect(res_fused.shared_classes >= 1);

    // Profile 2: Register-pressure profile (fused_norm_lin = 25 > 18) -> unfused wins!
    // Expected exact cost: 8 * (8 + 10 + 4 + 2) + 3 + 3 = 192 + 6 = 198.0!
    const prof_unfused = ProfileCost{ .fused_cost = 25.0 };
    const ext = eg.OptimalDagExtractor(MultiLang, NoAnalysis, ProfileCost).init(testing.allocator, &g, &prof_fused, .{});
    var res_unfused = try ext.extractWithCost(ProfileCost, &prof_unfused, &roots);
    defer res_unfused.deinit(testing.allocator);
    try testing.expect(res_unfused.is_exact);
    try testing.expectApproxEqAbs(@as(f64, 198.0), res_unfused.cost, 1e-6);
    try testing.expect(res_fused.cost < res_unfused.cost);
}

fn oomScenarioG6AllPillars(allocator: Allocator) !void {
    // 1. ColoredEGraph OOM check
    var base = EGraph(Math, NoAnalysis).init(allocator);
    defer base.deinit();
    const x = try base.add(.{ .sym = 'x' });
    const y = try base.add(.{ .sym = 'y' });
    const zero = try base.add(.{ .num = 0 });
    const xy = try base.add(.{ .mul = .{ x, y } });
    _ = try base.rebuild();

    var cg = try eg.ColoredEGraph(Math, NoAnalysis).init(allocator, &base);
    defer cg.deinit();
    const ca = try cg.createColor(.base, .{ .label = "x==0", .tag = 1, .eq_lhs = x, .eq_rhs = zero });
    const v0: Id = .fromIndex(0);
    const v1: Id = .fromIndex(1);
    const gr = [_]eg.ColoredEGraph(Math, NoAnalysis).GuardedRule{
        .{ .required_tag = 1, .rule = Rewrite(Math, NoAnalysis).init("mz", Pattern(Math).fromSlice(&.{ .{ .enode = .{ .num = 0 } }, .{ .variable = .fromIndex(0) }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .enode = .{ .num = 0 } }})) },
    };
    _ = try cg.saturateColor(ca, &gr, 2);
    const ast = AstSize(Math){};
    var ce = try cg.extractBestInColor(AstSize(Math), allocator, ca, xy, &ast);
    defer ce.expr.deinit(allocator);

    // 2. Multi-root OptimalDagExtractor OOM check
    const r2 = try base.add(.{ .add = .{ xy, y } });
    _ = try base.rebuild();
    var mres = try eg.extractMultiRootOptimal(Math, NoAnalysis, AstSize(Math), allocator, &base, &ast, &.{ xy, r2 }, .{});
    defer mres.deinit(allocator);

    // 3. Semi-Naive TrieCache OOM check
    const rel = eg.relational;
    var db = rel.Database.init(allocator);
    defer db.deinit();
    const e_tbl = try db.addTable(.{ .name = "E", .arity = 2, .n_keys = 2 });
    const p_tbl = try db.addTable(.{ .name = "P", .arity = 2, .n_keys = 2 });
    _ = try db.insert(e_tbl, &.{ 0, 1 });
    _ = try db.insert(e_tbl, &.{ 1, 2 });
    _ = try db.insert(p_tbl, &.{ 0, 1 });
    const tc_rules = [_]rel.RelationalRule{.{
        .name = "tc",
        .query = .{ .atoms = &.{
            .{ .table = p_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
            .{ .table = e_tbl, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
        } },
        .actions = &.{.{ .insert = .{ .table = p_tbl, .args = &.{ .{ .variable = 0 }, .{ .variable = 2 } } } }},
    }};
    _ = try db.runRules(&tc_rules, 5);
}

test "OOM safety: zero leaks in G6 ColoredEGraph, Semi-Naive TrieCache & Multi-Root OptimalDagExtractor" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG6AllPillars, .{});
}

// ============================================================================
// Test 25: G7 Builtin Lattice Analyses (KnownSign, I64Interval, F64FiniteRange, ProductAnalysis)
// ============================================================================

test "Lattice Analyses: KnownSign, I64Interval, F64FiniteRange (IEEE-754) & ProductAnalysis" {
    // 1. KnownSign semilattice meet/join & arithmetic
    try testing.expectEqual(eg.KnownSign.positive, eg.KnownSign.non_negative.meet(.non_zero));
    try testing.expectEqual(eg.KnownSign.zero, eg.KnownSign.non_negative.meet(.non_positive));
    try testing.expectEqual(eg.KnownSign.bottom, eg.KnownSign.positive.meet(.negative));
    try testing.expectEqual(eg.KnownSign.positive, eg.KnownSign.negative.mul(.negative));
    try testing.expectEqual(eg.KnownSign.positive, eg.KnownSign.negative.abs());
    try testing.expectEqual(eg.KnownSign.non_negative, eg.KnownSign.unknown.abs());

    // 2. I64Interval meet tightening, overflow safety & ordering predicates
    var iv = eg.I64Interval.range(0, 100);
    const dm = iv.mergeInto(eg.I64Interval.range(10, 200));
    try testing.expect(dm.a_changed and dm.b_changed);
    try testing.expectEqual(@as(i64, 10), iv.lo);
    try testing.expectEqual(@as(i64, 100), iv.hi);
    try testing.expect(iv.isPositive());
    try testing.expect(iv.isNonZero());
    try testing.expect(iv.alwaysLe(eg.I64Interval.range(100, 500)));
    try testing.expect(!iv.alwaysLe(eg.I64Interval.range(50, 500)));
    // Overflow safety: maxInt + 1 widens soundly to top!
    try testing.expect(eg.I64Interval.exact(std.math.maxInt(i64)).add(eg.I64Interval.exact(1)).isTop());

    // 3. F64FiniteRange IEEE-754 NaN / Inf / -0.0 tracking
    const neg_zero = eg.F64FiniteRange.constant(-0.0);
    try testing.expect(neg_zero.isFinite());
    try testing.expect(neg_zero.isNonNegative());
    try testing.expect(!neg_zero.isStrictlyNonNegativeNoNegZero()); // -0.0 rejected for bit-exact sqrt/add!

    const pos_zero = eg.F64FiniteRange.constant(0.0);
    try testing.expect(pos_zero.isStrictlyNonNegativeNoNegZero());

    const nan_r = eg.F64FiniteRange.constant(std.math.nan(f64));
    try testing.expect(!nan_r.isNonNaN());
    try testing.expect(!nan_r.isFinite());

    const sq = eg.F64FiniteRange.finite(4.0, 9.0).sqrt();
    try testing.expect(sq.isFinite());
    try testing.expectApproxEqAbs(@as(f64, 2.0), sq.lo, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 3.0), sq.hi, 1e-12);

    // 4. ProductAnalysis(A, B) comptime composition over two generic analyses
    const SignA = struct {
        pub const Data = eg.KnownSign;
        pub fn make(egraph: anytype, enode: *const Math) Data {
            return switch (enode.*) {
                .num => |v| eg.KnownSign.fromI64(v),
                .mul => |c| egraph.classData(c[0]).first.mul(egraph.classData(c[1]).first),
                else => .unknown,
            };
        }
        pub fn merge(a: *Data, b: Data) DidMerge {
            return a.mergeInto(b);
        }
    };
    const LeafCountB = struct {
        pub const Data = usize;
        pub fn make(_: anytype, enode: *const Math) Data {
            return if (enode.children().len == 0) 1 else 0;
        }
        pub fn merge(a: *Data, b: Data) DidMerge {
            const m = @max(a.*, b);
            const res_dm = DidMerge{ .a_changed = m != a.*, .b_changed = m != b };
            a.* = m;
            return res_dm;
        }
    };
    const Prod = eg.ProductAnalysis(SignA, LeafCountB);
    var g = EGraph(Math, Prod).init(testing.allocator);
    defer g.deinit();
    const a = try g.add(.{ .num = -6 });
    const b = try g.add(.{ .num = -7 });
    const prod_ab = try g.add(.{ .mul = .{ a, b } });
    try testing.expectEqual(eg.KnownSign.positive, g.classData(prod_ab).first);
    try testing.expectEqual(@as(usize, 1), g.classData(a).second);
}

// ============================================================================
// Test 26: G7 IntervalAnalysis + ConditionalPredicates (x/x->1, sqrt(x*x)->x, min/max)
// ============================================================================

test "IntervalAnalysis + ConditionalPredicates: sound div-self, sqrt-sq & min/max folding" {
    const IvLang = union(enum) {
        num: i64,
        sym_pos: void, // [1, 100]
        sym_nonneg: void, // [0, 50]
        sym_high: void, // [200, 300]
        sym_unk: void, // top (could be 0 or negative!)
        sym_tight_a: void, // [0, 100]
        sym_tight_b: void, // [10, 200]
        mul: [2]Id,
        div: [2]Id,
        sqrt: [1]Id,
        min_op: [2]Id,
        max_op: [2]Id,

        pub fn children(self: *const @This()) []const Id {
            return switch (self.*) {
                .num, .sym_pos, .sym_nonneg, .sym_high, .sym_unk, .sym_tight_a, .sym_tight_b => &.{},
                .mul => |*c| c,
                .div => |*c| c,
                .sqrt => |*c| c,
                .min_op => |*c| c,
                .max_op => |*c| c,
            };
        }

        pub fn childrenMut(self: *@This()) []Id {
            return switch (self.*) {
                .num, .sym_pos, .sym_nonneg, .sym_high, .sym_unk, .sym_tight_a, .sym_tight_b => &.{},
                .mul => |*c| c,
                .div => |*c| c,
                .sqrt => |*c| c,
                .min_op => |*c| c,
                .max_op => |*c| c,
            };
        }
    };

    const IvAdapter = struct {
        pub fn eval(egraph: anytype, enode: IvLang) eg.IntervalData {
            return switch (enode) {
                .num => |v| eg.IntervalData.fromI64(v),
                .sym_pos => eg.IntervalData.fromI64Range(eg.I64Interval.range(1, 100)),
                .sym_nonneg => eg.IntervalData.fromI64Range(eg.I64Interval.range(0, 50)),
                .sym_high => eg.IntervalData.fromI64Range(eg.I64Interval.range(200, 300)),
                .sym_unk => eg.IntervalData.top,
                .sym_tight_a => eg.IntervalData.fromI64Range(eg.I64Interval.range(0, 100)),
                .sym_tight_b => eg.IntervalData.fromI64Range(eg.I64Interval.range(10, 200)),
                .mul => |c| eg.IntervalData.fromI64Range(egraph.classData(c[0]).i64_range.mul(egraph.classData(c[1]).i64_range)),
                .div => .top,
                .sqrt => |c| eg.IntervalData.fromF64Range(egraph.classData(c[0]).f64_range.sqrt()),
                .min_op => |c| eg.IntervalData.fromI64Range(egraph.classData(c[0]).i64_range.minOp(egraph.classData(c[1]).i64_range)),
                .max_op => |c| eg.IntervalData.fromI64Range(egraph.classData(c[0]).i64_range.maxOp(egraph.classData(c[1]).i64_range)),
            };
        }
    };

    const IvAnalysis = eg.IntervalAnalysis(IvLang, IvAdapter);
    const Cond = eg.ConditionalPredicates(IvLang, IvAnalysis);

    var g = EGraph(IvLang, IvAnalysis).init(testing.allocator);
    defer g.deinit();

    const one = try g.add(.{ .num = 1 });
    const pos = try g.add(.{ .sym_pos = {} });
    const nn = try g.add(.{ .sym_nonneg = {} });
    const hi = try g.add(.{ .sym_high = {} });
    const unk = try g.add(.{ .sym_unk = {} });

    const div_pos = try g.add(.{ .div = .{ pos, pos } });
    const div_unk = try g.add(.{ .div = .{ unk, unk } });
    const sq_nn = try g.add(.{ .sqrt = .{try g.add(.{ .mul = .{ nn, nn } })} });
    const sq_unk = try g.add(.{ .sqrt = .{try g.add(.{ .mul = .{ unk, unk } })} });
    const min_ph = try g.add(.{ .min_op = .{ pos, hi } });
    const max_ph = try g.add(.{ .max_op = .{ pos, hi } });
    const min_pn = try g.add(.{ .min_op = .{ pos, nn } }); // overlapping [1,100] & [0,50]!

    // Merge tightening test: [0,100] ⊓ [10,200] = [10,100] (provably Positive -> NonZero!)
    const ta = try g.add(.{ .sym_tight_a = {} });
    const tb = try g.add(.{ .sym_tight_b = {} });
    const div_tight = try g.add(.{ .div = .{ ta, ta } });
    _ = try g.union_(ta, tb);
    _ = try g.rebuild();
    try testing.expect(g.classData(ta).isPositive());

    const v0: Id = .fromIndex(0);
    const v1: Id = .fromIndex(1);
    const rules = [_]Rewrite(IvLang, IvAnalysis){
        Rewrite(IvLang, IvAnalysis).initConditional(
            "div-self-nonzero",
            Pattern(IvLang).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .div = .{ v0, v0 } } } }),
            Pattern(IvLang).fromSlice(&.{.{ .enode = .{ .num = 1 } }}),
            Cond.varNonZero(0),
        ),
        Rewrite(IvLang, IvAnalysis).initConditional(
            "sqrt-sq-nonneg",
            Pattern(IvLang).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .mul = .{ v0, v0 } } }, .{ .enode = .{ .sqrt = .{v1} } } }),
            Pattern(IvLang).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
            Cond.varNonNegative(0),
        ),
        Rewrite(IvLang, IvAnalysis).initConditional(
            "min-le",
            Pattern(IvLang).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .min_op = .{ v0, v1 } } } }),
            Pattern(IvLang).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
            Cond.varLeVar(0, 1),
        ),
        Rewrite(IvLang, IvAnalysis).initConditional(
            "max-le",
            Pattern(IvLang).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .max_op = .{ v0, v1 } } } }),
            Pattern(IvLang).fromSlice(&.{.{ .variable = .fromIndex(1) }}),
            Cond.varLeVar(0, 1),
        ),
    };

    var rep = try Runner(IvLang, IvAnalysis).init(.{ .iter_limit = 5, .scheduler = .simple }).run(&g, &rules);
    defer rep.deinit(testing.allocator);
    try g.checkInvariants();

    // Sound positive matches MUST fire:
    try testing.expect(g.areEquivalent(div_pos, one));
    try testing.expect(g.areEquivalent(div_tight, one)); // unlocked via lattice meet tightening!
    try testing.expect(g.areEquivalent(sq_nn, nn));
    try testing.expect(g.areEquivalent(min_ph, pos));
    try testing.expect(g.areEquivalent(max_ph, hi));

    // Unsound matches MUST NOT fire:
    try testing.expect(!g.areEquivalent(div_unk, one));
    try testing.expect(!g.areEquivalent(sq_unk, unk));
    try testing.expect(!g.areEquivalent(min_pn, pos));
    try testing.expect(!g.areEquivalent(min_pn, nn));
}

// ============================================================================
// Test 27: G7 ParallelDeltaRunner — Pre-Warmed Multi-Run & runSchedule Determinism
// ============================================================================

test "ParallelDeltaRunner: pre-warmed run & runSchedule 1T vs 4T vs 8T exact determinism" {
    const v0: Id = .fromIndex(0);
    const v1: Id = .fromIndex(1);
    const v2: Id = .fromIndex(2);
    const rs_alg = [_]Rewrite(Math, ConstantFold){
        Rewrite(Math, ConstantFold).init("add-comm", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .add = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .enode = .{ .add = .{ v1, v0 } } } })),
        Rewrite(Math, ConstantFold).init("add-assoc", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v1, v2 } } }, .{ .enode = .{ .add = .{ v0, .fromIndex(3) } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .variable = .fromIndex(1) }, .{ .variable = .fromIndex(2) }, .{ .enode = .{ .add = .{ v0, v1 } } }, .{ .enode = .{ .add = .{ .fromIndex(3), v2 } } } })),
        Rewrite(Math, ConstantFold).init("add-zero", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .add = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})),
    };
    const rs_lower = [_]Rewrite(Math, ConstantFold){
        Rewrite(Math, ConstantFold).init("mul-two-shl", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 2 } }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .shl = .{ v0, v1 } } } })),
        Rewrite(Math, ConstantFold).init("mul-one", Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .mul = .{ v0, v1 } } } }), Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }})),
    };
    const rulesets = [_][]const Rewrite(Math, ConstantFold){ &rs_alg, &rs_lower };
    const s0 = eg.Schedule.run(.fromIndex(0));
    const s1 = eg.Schedule.run(.fromIndex(1));
    const plan = eg.Schedule.sequence(&.{ eg.Schedule.repeatN(3, &s0), eg.Schedule.saturateBody(&s1) });

    const runCase = struct {
        fn go(nt: usize, rsets: []const []const Rewrite(Math, ConstantFold), sch: eg.Schedule) !struct { nodes: usize, classes: usize, matches: usize } {
            var pdr = try eg.ParallelDeltaRunner(Math, ConstantFold).init(testing.allocator, .{
                .iter_limit = 8,
                .node_limit = 15_000,
                .scheduler = .{ .backoff = .{ .match_limit = 400, .ban_length = 2 } },
                .num_threads = nt,
            });
            defer pdr.deinit();
            try testing.expectEqual(nt, pdr.threadCount());

            var g = EGraph(Math, ConstantFold).init(testing.allocator);
            defer g.deinit();
            const x = try g.add(.{ .sym = 'x' });
            const zero = try g.add(.{ .num = 0 });
            const one = try g.add(.{ .num = 1 });
            const two = try g.add(.{ .num = 2 });
            for (0..120) |i| {
                const k = try g.add(.{ .num = @intCast(i + 3) });
                const a = try g.add(.{ .add = .{ x, k } });
                const b = try g.add(.{ .add = .{ a, zero } });
                const c = try g.add(.{ .mul = .{ b, two } });
                _ = try g.add(.{ .mul = .{ c, one } });
            }

            var rep = try pdr.runSchedule(&g, rsets, sch);
            defer rep.deinit(testing.allocator);
            try g.checkInvariants();
            return .{ .nodes = rep.egraph_nodes, .classes = rep.egraph_classes, .matches = rep.total_matches };
        }
    }.go;

    const r1 = try runCase(1, &rulesets, plan);
    const r4 = try runCase(4, &rulesets, plan);
    const r8 = try runCase(8, &rulesets, plan);
    try testing.expectEqual(r1.nodes, r4.nodes);
    try testing.expectEqual(r1.classes, r4.classes);
    try testing.expectEqual(r1.matches, r4.matches);
    try testing.expectEqual(r1.nodes, r8.nodes);
    try testing.expectEqual(r1.classes, r8.classes);
    try testing.expectEqual(r1.matches, r8.matches);
}

// ============================================================================
// Test 28: G7 24-Layer 4-Root Exact OptimalDagExtractor (Bitset Dominators + Tarjan SCC)
// ============================================================================

test "extractMultiRootOptimal: 24-layer 4-root ML/physics DAG exact optimality via Bitset Dominators + Tarjan SCC" {
    const DeepLang = union(enum) {
        input: u16,
        norm: [1]Id,
        lin: [2]Id,
        act: [1]Id,
        fused_norm_lin: [2]Id,
        res: [2]Id,
        out_head: [1]Id,

        pub fn children(self: *const @This()) []const Id {
            return switch (self.*) {
                .input => &.{},
                .norm => |*c| c,
                .lin => |*c| c,
                .act => |*c| c,
                .fused_norm_lin => |*c| c,
                .res => |*c| c,
                .out_head => |*c| c,
            };
        }

        pub fn childrenMut(self: *@This()) []Id {
            return switch (self.*) {
                .input => &.{},
                .norm => |*c| c,
                .lin => |*c| c,
                .act => |*c| c,
                .fused_norm_lin => |*c| c,
                .res => |*c| c,
                .out_head => |*c| c,
            };
        }
    };

    const DeepCost = struct {
        pub const Cost = f64;
        pub fn nodeCost(_: *const @This(), n: *const DeepLang) f64 {
            return switch (n.*) {
                .input => 0.0,
                .norm => 9.0,
                .lin => 11.0,
                .act => 4.0,
                .fused_norm_lin => 14.0, // saves 6.0 per layer!
                .res => 2.0,
                .out_head => 3.0,
            };
        }
    };

    var g = EGraph(DeepLang, NoAnalysis).init(testing.allocator);
    defer g.deinit();

    var h = try g.add(.{ .input = 0 });
    var tap6: Id = h;
    var tap12: Id = h;
    var tap18: Id = h;
    for (0..24) |layer| {
        const w = try g.add(.{ .input = @intCast(layer + 1) });
        const nm = try g.add(.{ .norm = .{h} });
        const ln = try g.add(.{ .lin = .{ nm, w } });
        const fused = try g.add(.{ .fused_norm_lin = .{ h, w } });
        _ = try g.union_(ln, fused);
        const ac = try g.add(.{ .act = .{ln} });
        h = try g.add(.{ .res = .{ ac, h } });
        if (layer == 5) tap6 = h;
        if (layer == 11) tap12 = h;
        if (layer == 17) tap18 = h;
    }
    const final_head = try g.add(.{ .out_head = .{h} });
    _ = try g.rebuild();

    const roots = [_]Id{ tap6, tap12, tap18, final_head };
    const cf = DeepCost{};
    var res = try eg.extractMultiRootOptimal(DeepLang, NoAnalysis, DeepCost, testing.allocator, &g, &cf, &roots, .{});
    defer res.deinit(testing.allocator);

    // Exact global minimum = 24 * (14 + 4 + 2) + 3 = 483.0!
    try testing.expect(res.is_exact);
    try testing.expectApproxEqAbs(@as(f64, 483.0), res.cost, 1e-6);
    try testing.expectEqual(@as(usize, 4), res.dag.rootSlice().len);
    try testing.expect(res.cuts_solved >= 24);
    try testing.expect(res.shared_classes >= 3);
}

fn oomScenarioG7AllPillars(allocator: Allocator) !void {
    // 1. IntervalAnalysis + ConditionalPredicates OOM
    const MiniLang = union(enum) {
        num: i64,
        div: [2]Id,
        pub fn children(self: *const @This()) []const Id {
            return switch (self.*) {
                .num => &.{},
                .div => |*c| c,
            };
        }
        pub fn childrenMut(self: *@This()) []Id {
            return switch (self.*) {
                .num => &.{},
                .div => |*c| c,
            };
        }
    };
    const MiniAdp = struct {
        pub fn eval(_: anytype, n: MiniLang) eg.IntervalData {
            return switch (n) {
                .num => |v| eg.IntervalData.fromI64(v),
                .div => .top,
            };
        }
    };
    const MA = eg.IntervalAnalysis(MiniLang, MiniAdp);
    const MC = eg.ConditionalPredicates(MiniLang, MA);
    var g = EGraph(MiniLang, MA).init(allocator);
    defer g.deinit();
    const five = try g.add(.{ .num = 5 });
    const d = try g.add(.{ .div = .{ five, five } });
    const v0: Id = .fromIndex(0);
    const rws = [_]Rewrite(MiniLang, MA){
        Rewrite(MiniLang, MA).initConditional(
            "div-self",
            Pattern(MiniLang).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .div = .{ v0, v0 } } } }),
            Pattern(MiniLang).fromSlice(&.{.{ .enode = .{ .num = 1 } }}),
            MC.varNonZero(0),
        ),
    };
    var pdr = try eg.ParallelDeltaRunner(MiniLang, MA).init(allocator, .{ .iter_limit = 3, .scheduler = .simple, .num_threads = 1 });
    defer pdr.deinit();
    var rep = try pdr.run(&g, &rws);
    defer rep.deinit(allocator);

    // 2. Bitset-Dominator + Tarjan SCC OptimalDagExtractor OOM
    const ast = AstSize(MiniLang){};
    var opt = try eg.extractMultiRootOptimal(MiniLang, MA, AstSize(MiniLang), allocator, &g, &ast, &.{ five, d }, .{});
    defer opt.deinit(allocator);
}

test "OOM safety: zero leaks in G7 IntervalAnalysis, ParallelDeltaRunner & Tarjan-SCC OptimalDagExtractor" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG7AllPillars, .{});
}

// ============================================================================
// G8 Tests: Stratified Negation + Lattice Merges, EGRPH01 Snapshots,
//           and Lagrangian LP-Dual Anytime OptimalDagExtractor!
// ============================================================================

test "G8 Stratified Negation & Lattice Merges: shortest path, bitmask/sum_sat, anti-join, cycle rejection" {
    const rel = eg.relational;
    var db = rel.Database.init(testing.allocator);
    defer db.deinit();

    // 1. Monotone lattice merge policies: min (shortest path), max, sum_sat, bit_or, bit_and!
    const edge_tbl = try db.addTable(.{ .name = "edge", .arity = 3, .n_keys = 2, .merge = .min });
    const dist_tbl = try db.addTable(.{ .name = "dist", .arity = 2, .n_keys = 1, .merge = .min });
    const bits_or_tbl = try db.addTable(.{ .name = "bits_or", .arity = 2, .n_keys = 1, .merge = .bit_or });
    const bits_and_tbl = try db.addTable(.{ .name = "bits_and", .arity = 2, .n_keys = 1, .merge = .bit_and });
    const sum_tbl = try db.addTable(.{ .name = "sum_sat", .arity = 2, .n_keys = 1, .merge = .sum_sat });
    const max_tbl = try db.addTable(.{ .name = "max_val", .arity = 2, .n_keys = 1, .merge = .max });

    _ = try db.insert(bits_or_tbl, &.{ 1, 0b0101 });
    _ = try db.insert(bits_or_tbl, &.{ 1, 0b1010 });
    _ = try db.insert(bits_and_tbl, &.{ 1, 0b1110 });
    _ = try db.insert(bits_and_tbl, &.{ 1, 0b0111 });
    _ = try db.insert(sum_tbl, &.{ 1, 10 });
    _ = try db.insert(sum_tbl, &.{ 1, 25 });
    _ = try db.insert(sum_tbl, &.{ 2, std.math.maxInt(rel.Value) - 5 });
    _ = try db.insert(sum_tbl, &.{ 2, 100 });
    _ = try db.insert(max_tbl, &.{ 1, 7 });
    _ = try db.insert(max_tbl, &.{ 1, 42 });
    _ = try db.insert(max_tbl, &.{ 1, 19 });
    _ = try db.rebuild();

    try testing.expectEqual(@as(rel.Value, 0b1111), db.getTable(bits_or_tbl).getCell(db.lookup(bits_or_tbl, &.{1}).?, 1));
    try testing.expectEqual(@as(rel.Value, 0b0110), db.getTable(bits_and_tbl).getCell(db.lookup(bits_and_tbl, &.{1}).?, 1));
    try testing.expectEqual(@as(rel.Value, 35), db.getTable(sum_tbl).getCell(db.lookup(sum_tbl, &.{1}).?, 1));
    try testing.expectEqual(std.math.maxInt(rel.Value), db.getTable(sum_tbl).getCell(db.lookup(sum_tbl, &.{2}).?, 1));
    try testing.expectEqual(@as(rel.Value, 42), db.getTable(max_tbl).getCell(db.lookup(max_tbl, &.{1}).?, 1));

    // 2. Weighted graph shortest path (Stratum 0, min merge + add_vars) +
    //    Stratified Negation unreachable nodes (Stratum 1, `not_in` dist)!
    const node_tbl = try db.addTable(.{ .name = "node", .arity = 1, .n_keys = 1 });
    const reach_tbl = try db.addTable(.{ .name = "reach", .arity = 1, .n_keys = 1 });
    const dead_tbl = try db.addTable(.{ .name = "dead", .arity = 1, .n_keys = 1 });

    for (0..6) |v| _ = try db.insert(node_tbl, &.{@intCast(v)});
    // Edges: 0->1 (10), 0->2 (2), 2->1 (3), 1->3 (4), 4->5 (1) [nodes 4,5 unreachable from 0!]
    _ = try db.insert(edge_tbl, &.{ 0, 1, 10 });
    _ = try db.insert(edge_tbl, &.{ 0, 2, 2 });
    _ = try db.insert(edge_tbl, &.{ 2, 1, 3 });
    _ = try db.insert(edge_tbl, &.{ 1, 3, 4 });
    _ = try db.insert(edge_tbl, &.{ 4, 5, 1 });
    _ = try db.insert(dist_tbl, &.{ 0, 0 });
    _ = try db.rebuild();

    const strat_rules = [_]rel.RelationalRule{
        // Stratum 0: dist(y, d + w) :- dist(x, d), edge(x, y, w)  [with min merge!]
        .{
            .name = "relax-sp",
            .query = .{
                .atoms = &.{
                    .{ .table = dist_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                    .{ .table = edge_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 }, .{ .variable = 3 } } },
                },
            },
            .actions = &.{
                .{ .insert = .{ .table = dist_tbl, .args = &.{ .{ .variable = 2 }, .{ .add_vars = .{ 1, 3 } } } } },
            },
        },
        // Stratum 0: reach(x) :- dist(x, d)
        .{
            .name = "mark-reach",
            .query = .{
                .atoms = &.{
                    .{ .table = dist_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                },
            },
            .actions = &.{
                .{ .insert = .{ .table = reach_tbl, .args = &.{.{ .variable = 0 }} } },
            },
        },
        // Stratum 1: dead(x) :- node(x), not_in reach(x)
        .{
            .name = "dead-nodes",
            .query = .{
                .atoms = &.{
                    .{ .table = node_tbl, .terms = &.{.{ .variable = 0 }} },
                },
                .not_in = &.{
                    .{ .table = reach_tbl, .terms = &.{.{ .variable = 0 }} },
                },
            },
            .actions = &.{
                .{ .insert = .{ .table = dead_tbl, .args = &.{.{ .variable = 0 }} } },
            },
        },
    };

    const st = try db.runStratified(&strat_rules, 20);
    try testing.expect(st.saturated);
    try testing.expectEqual(@as(usize, 2), st.strata);
    // Shortest paths: dist(0)=0, dist(1)=5 (via 0->2->1), dist(2)=2, dist(3)=9!
    try testing.expectEqual(@as(rel.Value, 0), db.getTable(dist_tbl).getCell(db.lookup(dist_tbl, &.{0}).?, 1));
    try testing.expectEqual(@as(rel.Value, 5), db.getTable(dist_tbl).getCell(db.lookup(dist_tbl, &.{1}).?, 1));
    try testing.expectEqual(@as(rel.Value, 2), db.getTable(dist_tbl).getCell(db.lookup(dist_tbl, &.{2}).?, 1));
    try testing.expectEqual(@as(rel.Value, 9), db.getTable(dist_tbl).getCell(db.lookup(dist_tbl, &.{3}).?, 1));
    // Dead (unreachable) nodes are EXACTLY {4, 5}!
    try testing.expectEqual(@as(usize, 2), db.getTable(dead_tbl).rowCount());
    try testing.expect(db.lookup(dead_tbl, &.{4}) != null);
    try testing.expect(db.lookup(dead_tbl, &.{5}) != null);
    try testing.expect(db.lookup(dead_tbl, &.{1}) == null);

    // 3. Verify parallel stratified anti-join produces bit-identical results!
    const par_dead_tbl = try db.addTable(.{ .name = "par_dead", .arity = 1, .n_keys = 1 });
    const par_rules = [_]rel.RelationalRule{
        .{
            .name = "par-dead",
            .query = .{
                .atoms = &.{.{ .table = node_tbl, .terms = &.{.{ .variable = 0 }} }},
                .not_in = &.{.{ .table = reach_tbl, .terms = &.{.{ .variable = 0 }} }},
            },
            .actions = &.{.{ .insert = .{ .table = par_dead_tbl, .args = &.{.{ .variable = 0 }} } }},
        },
    };
    const pst = try db.runStratifiedParallel(&par_rules, 10, 4);
    try testing.expect(pst.saturated);
    try testing.expectEqual(@as(usize, 2), db.getTable(par_dead_tbl).rowCount());
    try testing.expect(db.lookup(par_dead_tbl, &.{4}) != null);
    try testing.expect(db.lookup(par_dead_tbl, &.{5}) != null);

    // 4. Negative cycle rejection (`error.NegativeCycle`) & unsafe negation rejection (`error.UnboundNegatedVar`)!
    const cyc_a = try db.addTable(.{ .name = "cyc_a", .arity = 1, .n_keys = 1 });
    const cyc_b = try db.addTable(.{ .name = "cyc_b", .arity = 1, .n_keys = 1 });
    const cyclic_rules = [_]rel.RelationalRule{
        .{
            .name = "a-not-b",
            .query = .{
                .atoms = &.{.{ .table = node_tbl, .terms = &.{.{ .variable = 0 }} }},
                .not_in = &.{.{ .table = cyc_b, .terms = &.{.{ .variable = 0 }} }},
            },
            .actions = &.{.{ .insert = .{ .table = cyc_a, .args = &.{.{ .variable = 0 }} } }},
        },
        .{
            .name = "b-not-a",
            .query = .{
                .atoms = &.{.{ .table = node_tbl, .terms = &.{.{ .variable = 0 }} }},
                .not_in = &.{.{ .table = cyc_a, .terms = &.{.{ .variable = 0 }} }},
            },
            .actions = &.{.{ .insert = .{ .table = cyc_b, .args = &.{.{ .variable = 0 }} } }},
        },
    };
    try testing.expectError(error.NegativeCycle, db.runStratified(&cyclic_rules, 5));

    const unsafe_rules = [_]rel.RelationalRule{
        .{
            .name = "unsafe-neg",
            .query = .{
                .atoms = &.{.{ .table = node_tbl, .terms = &.{.{ .variable = 0 }} }},
                .not_in = &.{.{ .table = dist_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }},
            },
            .actions = &.{.{ .insert = .{ .table = cyc_a, .args = &.{.{ .variable = 0 }} } }},
        },
    };
    try testing.expectError(error.UnboundNegatedVar, db.runStratified(&unsafe_rules, 5));
}

fn oomScenarioG8Stratified(allocator: Allocator) !void {
    const rel = eg.relational;
    var db = rel.Database.init(allocator);
    defer db.deinit();

    const n_tbl = try db.addTable(.{ .name = "n", .arity = 1, .n_keys = 1 });
    const e_tbl = try db.addTable(.{ .name = "e", .arity = 3, .n_keys = 2, .merge = .min });
    const d_tbl = try db.addTable(.{ .name = "d", .arity = 2, .n_keys = 1, .merge = .min });
    const r_tbl = try db.addTable(.{ .name = "r", .arity = 1, .n_keys = 1 });
    const dead_tbl = try db.addTable(.{ .name = "dead", .arity = 1, .n_keys = 1 });
    const mask_tbl = try db.addTable(.{ .name = "mask", .arity = 2, .n_keys = 1, .merge = .bit_or });

    for (0..4) |i| _ = try db.insert(n_tbl, &.{@intCast(i)});
    _ = try db.insert(e_tbl, &.{ 0, 1, 5 });
    _ = try db.insert(e_tbl, &.{ 1, 2, 3 });
    _ = try db.insert(d_tbl, &.{ 0, 0 });
    _ = try db.insert(mask_tbl, &.{ 0, 1 });
    _ = try db.insert(mask_tbl, &.{ 0, 4 });

    const rules = [_]rel.RelationalRule{
        .{
            .name = "sp",
            .query = .{
                .atoms = &.{
                    .{ .table = d_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                    .{ .table = e_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 }, .{ .variable = 3 } } },
                },
            },
            .actions = &.{.{ .insert = .{ .table = d_tbl, .args = &.{ .{ .variable = 2 }, .{ .add_vars = .{ 1, 3 } } } } }},
        },
        .{
            .name = "reach",
            .query = .{ .atoms = &.{.{ .table = d_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }} },
            .actions = &.{.{ .insert = .{ .table = r_tbl, .args = &.{.{ .variable = 0 }} } }},
        },
        .{
            .name = "unreach",
            .query = .{
                .atoms = &.{.{ .table = n_tbl, .terms = &.{.{ .variable = 0 }} }},
                .not_in = &.{.{ .table = r_tbl, .terms = &.{.{ .variable = 0 }} }},
            },
            .actions = &.{.{ .insert = .{ .table = dead_tbl, .args = &.{.{ .variable = 0 }} } }},
        },
    };
    const st = try db.runStratified(&rules, 10);
    try testing.expect(st.saturated);
}

test "OOM safety: zero leaks in G8 Stratified Negation & Lattice-Monotone Aggregations" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG8Stratified, .{});
}

test "G8 EGRPH01 Binary Snapshot: deterministic round-trip, Id/Analysis preservation & SHA-256 tamper rejection" {
    var g = EGraph(Math, ConstantFold).init(testing.allocator);
    defer g.deinit();

    const x = try g.add(.{ .sym = 'x' });
    const two = try g.add(.{ .num = 2 });
    const three = try g.add(.{ .num = 3 });
    const sum23 = try g.add(.{ .add = .{ two, three } });
    const mul_x = try g.add(.{ .mul = .{ x, sum23 } });
    const five = try g.add(.{ .num = 5 });
    const mul_x5 = try g.add(.{ .mul = .{ x, five } });
    _ = try g.union_(sum23, five);
    _ = try g.rebuild();
    try g.checkInvariants();

    // 1. Save twice and verify bit-for-bit deterministic output!
    const bytes1 = try eg.saveSnapshot(Math, ConstantFold, testing.allocator, &g);
    defer testing.allocator.free(bytes1);
    const bytes2 = try eg.saveSnapshot(Math, ConstantFold, testing.allocator, &g);
    defer testing.allocator.free(bytes2);
    try testing.expectEqualSlices(u8, bytes1, bytes2);

    // 2. Verify header metadata without allocating an EGraph!
    const hdr = try eg.verifySnapshot(bytes1);
    try testing.expectEqual(@as(u32, 1), hdr.version);
    try testing.expectEqual(@as(u32, @intCast(g.classCount())), hdr.num_classes);
    try testing.expectEqual(@as(u32, @intCast(g.nodeCount())), hdr.total_nodes);

    // 3. Reload snapshot and assert 100% Id, class, node, Analysis & extraction equivalence!
    var loaded = try eg.loadSnapshot(Math, ConstantFold, testing.allocator, bytes1);
    defer loaded.deinit();
    try loaded.checkInvariants();

    try testing.expectEqual(g.classCount(), loaded.classCount());
    try testing.expectEqual(g.nodeCount(), loaded.nodeCount());
    try testing.expectEqual(g.find(mul_x), loaded.find(mul_x));
    try testing.expectEqual(g.find(mul_x5), loaded.find(mul_x5));
    try testing.expectEqual(loaded.find(mul_x), loaded.find(mul_x5));
    try testing.expectEqual(@as(?i64, 5), loaded.classData(sum23).*);

    const ast_cf = AstSize(Math){};
    var te1 = try TreeExtractor(Math, ConstantFold, AstSize(Math)).init(testing.allocator, &g, &ast_cf);
    defer te1.deinit();
    var orig_ext = try te1.extractBest(mul_x);
    defer orig_ext.deinit(testing.allocator);
    var te2 = try TreeExtractor(Math, ConstantFold, AstSize(Math)).init(testing.allocator, &loaded, &ast_cf);
    defer te2.deinit();
    var load_ext = try te2.extractBest(mul_x);
    defer load_ext.deinit(testing.allocator);
    try testing.expectEqual(orig_ext.cost, load_ext.cost);
    try testing.expectEqual(orig_ext.expr.nodes.items.len, load_ext.expr.nodes.items.len);

    // 4. Cryptographic tamper & format corruption rejection!
    const bad = try testing.allocator.dupe(u8, bytes1);
    defer testing.allocator.free(bad);

    // 1-bit flip in payload -> ChecksumMismatch
    bad[eg.snapshot.header_size + 1] ^= 0x01;
    try testing.expectError(error.ChecksumMismatch, eg.loadSnapshot(Math, ConstantFold, testing.allocator, bad));
    bad[eg.snapshot.header_size + 1] ^= 0x01;

    // 1-bit flip in trailing SHA-256 -> ChecksumMismatch
    bad[bad.len - 1] ^= 0x80;
    try testing.expectError(error.ChecksumMismatch, eg.loadSnapshot(Math, ConstantFold, testing.allocator, bad));
    bad[bad.len - 1] ^= 0x80;

    // Magic mismatch -> InvalidMagic
    bad[0] = 'X';
    try testing.expectError(error.InvalidMagic, eg.verifySnapshot(bad));
    bad[0] = 'E';

    // Truncated buffer -> TruncatedSnapshot
    try testing.expectError(error.TruncatedSnapshot, eg.verifySnapshot(bytes1[0..20]));

    // Wrong target Language -> TypeMismatch
    const OtherLang = union(enum) {
        lit: i32,
        pub fn children(self: *const @This()) []const Id {
            _ = self;
            return &.{};
        }
        pub fn childrenMut(self: *@This()) []Id {
            _ = self;
            return &.{};
        }
    };
    try testing.expectError(error.TypeMismatch, eg.loadSnapshot(OtherLang, NoAnalysis, testing.allocator, bytes1));
}

fn oomScenarioG8Snapshot(allocator: Allocator) !void {
    var g = EGraph(Math, ConstantFold).init(allocator);
    defer g.deinit();

    const a = try g.add(.{ .sym = 'a' });
    const b = try g.add(.{ .num = 4 });
    const c = try g.add(.{ .num = 6 });
    const s = try g.add(.{ .add = .{ b, c } });
    const ten = try g.add(.{ .num = 10 });
    _ = try g.add(.{ .mul = .{ a, s } });
    _ = try g.union_(s, ten);
    _ = try g.rebuild();

    const bytes = try eg.saveSnapshot(Math, ConstantFold, allocator, &g);
    defer allocator.free(bytes);

    var reloaded = try eg.loadSnapshot(Math, ConstantFold, allocator, bytes);
    defer reloaded.deinit();
    try testing.expectEqual(g.classCount(), reloaded.classCount());
    try testing.expectEqual(reloaded.find(s), reloaded.find(ten));
}

test "OOM safety: zero leaks in G8 EGRPH01 Binary Snapshot save & load" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG8Snapshot, .{});
}

test "G8 OptimalDagExtractor: Lagrangian LP-Dual exact 48L multi-root & anytime optimality gap %" {
    // 1. Coupled 32L/48L multi-root dense diamond DAG with cross-layer sharing!
    const DenseOp = union(enum) {
        inp: u16,
        shared_proj: [2]Id, // cost 6.0 (expensive alone, optimal when shared across dual branches!)
        alt_a: [2]Id, // cost 5.0
        alt_b: [2]Id, // cost 5.0
        branch_l: [1]Id, // cost 2.0
        branch_r: [1]Id, // cost 2.0
        join_step: [2]Id, // cost 3.0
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

    var g = EGraph(DenseOp, NoAnalysis).init(testing.allocator);
    defer g.deinit();

    var h = try g.add(.{ .inp = 0 });
    var tap16 = h;
    var tap32 = h;
    for (0..48) |layer| {
        const w = try g.add(.{ .inp = @intCast(layer + 1) });
        const sp = try g.add(.{ .shared_proj = .{ h, w } });
        const aa = try g.add(.{ .alt_a = .{ h, w } });
        const ab = try g.add(.{ .alt_b = .{ h, w } });
        // Left branch can use `sp` (6+2=8) OR `aa` (5+2=7); right branch can use `sp` (6+2=8) OR `ab` (5+2=7).
        // Locally each branch prefers `aa`/`ab` (7+7 = 14), but globally sharing `sp` costs 6+2+2 = 10!
        const bl_s = try g.add(.{ .branch_l = .{sp} });
        const bl_a = try g.add(.{ .branch_l = .{aa} });
        _ = try g.union_(bl_s, bl_a);
        const br_s = try g.add(.{ .branch_r = .{sp} });
        const br_b = try g.add(.{ .branch_r = .{ab} });
        _ = try g.union_(br_s, br_b);
        h = try g.add(.{ .join_step = .{ bl_s, br_s } });
        if (layer == 15) tap16 = h;
        if (layer == 31) tap32 = h;
    }
    _ = try g.rebuild();

    const cf = DenseCost{};
    const roots = [_]Id{ tap16, tap32, h };
    var exact_res = try eg.extractMultiRootOptimal(DenseOp, NoAnalysis, DenseCost, testing.allocator, &g, &cf, &roots, .{});
    defer exact_res.deinit(testing.allocator);

    // Exact global minimum = 48 * (6 + 2 + 2 + 3) = 624.0 (vs greedy local 48 * (5+2+5+2+3) = 816.0!)
    try testing.expect(exact_res.is_exact);
    try testing.expectApproxEqAbs(@as(f64, 624.0), exact_res.cost, 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 624.0), exact_res.lower_bound, 1e-6);
    try testing.expectEqual(@as(f64, 0.0), exact_res.optimality_gap_pct);
    try testing.expect(exact_res.shared_classes >= 48);

    // 2. Anytime budget fallback on a non-cut coupled multi-root diamond returns valid DAG +
    //    proven Lagrangian LP-dual lower bound & optimality gap %!
    var g2 = EGraph(DenseOp, NoAnalysis).init(testing.allocator);
    defer g2.deinit();
    const x0 = try g2.add(.{ .inp = 0 });
    // Odd 7-cycle vertex-cover integrality gap: LP dual = 7*(2 + 6/2) = 35.0, exact IP = 7*2 + 4*6 = 38.0!
    var outs: [7]Id = undefined;
    var shared_pool: [7]Id = undefined;
    for (0..7) |k| {
        const wk = try g2.add(.{ .inp = @intCast(k + 1) });
        shared_pool[k] = try g2.add(.{ .shared_proj = .{ x0, wk } });
    }
    for (0..7) |k| {
        const wk = try g2.add(.{ .inp = @intCast(k + 10) });
        const a = try g2.add(.{ .alt_a = .{ x0, wk } });
        // Distinct root operators keep all 7 outputs in separate canonical e-classes!
        const b1 = try g2.add(.{ .branch_l = .{shared_pool[k]} });
        const b2 = try g2.add(.{ .branch_r = .{shared_pool[(k + 1) % 7]} });
        const b3 = try g2.add(.{ .join_step = .{ a, wk } });
        _ = try g2.union_(b1, b2);
        _ = try g2.union_(b1, b3);
        outs[k] = b1;
    }
    _ = try g2.rebuild();

    var exact2 = try eg.extractMultiRootOptimal(DenseOp, NoAnalysis, DenseCost, testing.allocator, &g2, &cf, &outs, .{});
    defer exact2.deinit(testing.allocator);
    try testing.expect(exact2.is_exact);

    var anytime = try eg.extractMultiRootOptimal(DenseOp, NoAnalysis, DenseCost, testing.allocator, &g2, &cf, &outs, .{ .state_budget = 1 });
    defer anytime.deinit(testing.allocator);
    try testing.expect(!anytime.is_exact);
    try testing.expect(anytime.cost >= exact2.cost - 1e-6);
    try testing.expect(anytime.lower_bound <= exact2.cost + 1e-6);
    try testing.expect(anytime.lower_bound > 0.0);
    try testing.expect(anytime.optimality_gap_pct >= 0.0 and anytime.optimality_gap_pct <= 100.0);
}

fn oomScenarioG8LagrangianExtract(allocator: Allocator) !void {
    const Op = union(enum) {
        inp: u8,
        sh: [2]Id,
        alt: [2]Id,
        use_l: [1]Id,
        use_r: [1]Id,
        join: [2]Id,
        pub fn children(self: *const @This()) []const Id {
            return switch (self.*) {
                .inp => &.{},
                .sh, .alt, .join => |*c| c,
                .use_l, .use_r => |*c| c,
            };
        }
        pub fn childrenMut(self: *@This()) []Id {
            return switch (self.*) {
                .inp => &.{},
                .sh, .alt, .join => |*c| c,
                .use_l, .use_r => |*c| c,
            };
        }
    };
    const CostF = struct {
        pub const Cost = usize;
        pub fn nodeCost(_: *const @This(), node: *const Op) usize {
            return switch (node.*) {
                .inp => 0,
                .sh => 6,
                .alt => 5,
                .use_l, .use_r => 2,
                .join => 3,
            };
        }
    };
    var g = EGraph(Op, NoAnalysis).init(allocator);
    defer g.deinit();
    const x = try g.add(.{ .inp = 0 });
    const w = try g.add(.{ .inp = 1 });
    const s = try g.add(.{ .sh = .{ x, w } });
    const a = try g.add(.{ .alt = .{ x, w } });
    const l1 = try g.add(.{ .use_l = .{s} });
    const l2 = try g.add(.{ .use_l = .{a} });
    _ = try g.union_(l1, l2);
    const r1 = try g.add(.{ .use_r = .{s} });
    const r2 = try g.add(.{ .use_r = .{a} });
    _ = try g.union_(r1, r2);
    const top = try g.add(.{ .join = .{ l1, r1 } });
    _ = try g.rebuild();

    const cf = CostF{};
    var res = try eg.extractMultiRootOptimal(Op, NoAnalysis, CostF, allocator, &g, &cf, &.{top}, .{});
    defer res.deinit(allocator);
    try testing.expect(res.is_exact);
    // Sharing `alt(x, w)` (cost 5) across both branches yields global optimum 5 + 2 + 2 + 3 = 12!
    try testing.expectEqual(@as(usize, 12), res.cost);
}

test "OOM safety: zero leaks in G8 Lagrangian LP-Dual OptimalDagExtractor" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG8LagrangianExtract, .{});
}

// ============================================================================
// G9 Tests: Slotted E-Graphs, Standalone CLI S-Expression DSL,
//           Reactive Incremental addAndReSaturate & Self-Checking ProofCertificate!
// ============================================================================

test "G9 Slotted E-Graphs: alpha-equivalence, einsum contraction renaming, symmetry orbits & beta/eta" {
    const sl = eg.slotted;
    const OP_VAR: u32 = 1;
    const OP_LAM: u32 = 2;
    const OP_APP: u32 = 3;
    const OP_TENSOR: u32 = 4;
    const OP_MUL: u32 = 5;
    const OP_SUM: u32 = 6;

    var sg = sl.SlottedEGraph.init(testing.allocator);
    defer sg.deinit();

    // 1. O(1) Lambda Alpha-Equivalence: `λx. λy. app(x, y) == λp. λq. app(p, q)`!
    const sx = sl.Slot.fromIndex(10);
    const sy = sl.Slot.fromIndex(11);
    const sp = sl.Slot.fromIndex(20);
    const sq = sl.Slot.fromIndex(21);

    var vx = try sg.add(.{ .op = OP_VAR, .direct_slots = &.{sx} });
    defer vx.deinit(testing.allocator);
    var vy = try sg.add(.{ .op = OP_VAR, .direct_slots = &.{sy} });
    defer vy.deinit(testing.allocator);
    var axy = try sg.add(.{ .op = OP_APP, .children = &.{ vx, vy } });
    defer axy.deinit(testing.allocator);
    var ly1 = try sg.add(.{ .op = OP_LAM, .binders = &.{sy}, .children = &.{axy} });
    defer ly1.deinit(testing.allocator);
    var lxy = try sg.add(.{ .op = OP_LAM, .binders = &.{sx}, .children = &.{ly1} });
    defer lxy.deinit(testing.allocator);

    var vp = try sg.add(.{ .op = OP_VAR, .direct_slots = &.{sp} });
    defer vp.deinit(testing.allocator);
    var vq = try sg.add(.{ .op = OP_VAR, .direct_slots = &.{sq} });
    defer vq.deinit(testing.allocator);
    var apq = try sg.add(.{ .op = OP_APP, .children = &.{ vp, vq } });
    defer apq.deinit(testing.allocator);
    var lq1 = try sg.add(.{ .op = OP_LAM, .binders = &.{sq}, .children = &.{apq} });
    defer lq1.deinit(testing.allocator);
    var lpq = try sg.add(.{ .op = OP_LAM, .binders = &.{sp}, .children = &.{lq1} });
    defer lpq.deinit(testing.allocator);

    try testing.expectEqual(lxy.id, lpq.id);
    try testing.expect(try sg.areEquiv(lxy, lpq));

    // 2. O(1) Einstein Tensor Contraction Alpha-Equivalence:
    //    `sum_i sum_j A[i,j] * B[j,k] == sum_p sum_q A[p,q] * B[q,k]`!
    const si = sl.Slot.fromIndex(30);
    const sj = sl.Slot.fromIndex(31);
    const sk = sl.Slot.fromIndex(32);
    const s_p = sl.Slot.fromIndex(40);
    const s_q = sl.Slot.fromIndex(41);

    var a_ij = try sg.add(.{ .op = OP_TENSOR, .payload = 1, .direct_slots = &.{ si, sj } });
    defer a_ij.deinit(testing.allocator);
    var b_jk = try sg.add(.{ .op = OP_TENSOR, .payload = 2, .direct_slots = &.{ sj, sk } });
    defer b_jk.deinit(testing.allocator);
    var mul1 = try sg.add(.{ .op = OP_MUL, .children = &.{ a_ij, b_jk } });
    defer mul1.deinit(testing.allocator);
    var sum_j = try sg.add(.{ .op = OP_SUM, .binders = &.{sj}, .children = &.{mul1} });
    defer sum_j.deinit(testing.allocator);
    var ein1 = try sg.add(.{ .op = OP_SUM, .binders = &.{si}, .children = &.{sum_j} });
    defer ein1.deinit(testing.allocator);

    var a_pq = try sg.add(.{ .op = OP_TENSOR, .payload = 1, .direct_slots = &.{ s_p, s_q } });
    defer a_pq.deinit(testing.allocator);
    var b_qk = try sg.add(.{ .op = OP_TENSOR, .payload = 2, .direct_slots = &.{ s_q, sk } });
    defer b_qk.deinit(testing.allocator);
    var mul2 = try sg.add(.{ .op = OP_MUL, .children = &.{ a_pq, b_qk } });
    defer mul2.deinit(testing.allocator);
    var sum_q = try sg.add(.{ .op = OP_SUM, .binders = &.{s_q}, .children = &.{mul2} });
    defer sum_q.deinit(testing.allocator);
    var ein2 = try sg.add(.{ .op = OP_SUM, .binders = &.{s_p}, .children = &.{sum_q} });
    defer ein2.deinit(testing.allocator);

    try testing.expectEqual(ein1.id, ein2.id);
    try testing.expect(try sg.areEquiv(ein1, ein2));
    try testing.expectEqual(@as(usize, 1), ein1.slots.len()); // free slot `{k}`!

    // 3. Group-Theoretic Symmetry Orbit Discovery & Redundancy Elimination:
    //    Symmetric tensor `S[i, j] == S[j, i]` adds transposition `($0 <-> $1)` to `SymmetryGroup`!
    var sym_ij = try sg.add(.{ .op = OP_TENSOR, .payload = 99, .direct_slots = &.{ si, sj } });
    defer sym_ij.deinit(testing.allocator);
    var sym_ji = try sg.add(.{ .op = OP_TENSOR, .payload = 99, .direct_slots = &.{ sj, si } });
    defer sym_ji.deinit(testing.allocator);
    try testing.expect(try sg.unionApplied(sym_ij, sym_ji));
    _ = try sg.rebuild();
    try testing.expect(try sg.areEquiv(sym_ij, sym_ji));
    try testing.expect(sg.stats().non_trivial_symmetry_classes >= 1);

    // 4. Capture-Avoiding Beta Reduction: `(λx. λy. app(x, y)) y  -->  λz. app(y, z)` (NOT `λy. app(y, y)`!)
    var redex = try sg.add(.{ .op = OP_APP, .children = &.{ lxy, vy } });
    defer redex.deinit(testing.allocator);
    const beta_merges = try sg.betaReduceStep(OP_VAR, OP_LAM, OP_APP);
    try testing.expect(beta_merges >= 1);

    const sz = sl.Slot.fromIndex(50);
    var vz = try sg.add(.{ .op = OP_VAR, .direct_slots = &.{sz} });
    defer vz.deinit(testing.allocator);
    var ayz = try sg.add(.{ .op = OP_APP, .children = &.{ vy, vz } });
    defer ayz.deinit(testing.allocator);
    var expected_capture_free = try sg.add(.{ .op = OP_LAM, .binders = &.{sz}, .children = &.{ayz} });
    defer expected_capture_free.deinit(testing.allocator);

    var ayy = try sg.add(.{ .op = OP_APP, .children = &.{ vy, vy } });
    defer ayy.deinit(testing.allocator);
    var captured_wrong = try sg.add(.{ .op = OP_LAM, .binders = &.{sy}, .children = &.{ayy} });
    defer captured_wrong.deinit(testing.allocator);

    try testing.expect(try sg.areEquiv(redex, expected_capture_free));
    try testing.expect(!try sg.areEquiv(redex, captured_wrong));

    // 5. Eta Reduction: `λz. app(y, z) --> y` (since `z` is not free in `y`)!
    const eta_merges = try sg.etaReduceStep(OP_VAR, OP_LAM, OP_APP);
    try testing.expect(eta_merges >= 1);
    try testing.expect(try sg.areEquiv(expected_capture_free, vy));
    try testing.expect(try sg.areEquiv(redex, vy));
}

fn oomScenarioG9Slotted(allocator: Allocator) !void {
    const sl = eg.slotted;
    var sg = sl.SlottedEGraph.init(allocator);
    defer sg.deinit();

    const s0 = sl.Slot.fromIndex(1);
    const s1 = sl.Slot.fromIndex(2);
    var v0 = try sg.add(.{ .op = 1, .direct_slots = &.{s0} });
    defer v0.deinit(allocator);
    var v1 = try sg.add(.{ .op = 1, .direct_slots = &.{s1} });
    defer v1.deinit(allocator);
    var app0 = try sg.add(.{ .op = 3, .children = &.{ v0, v1 } });
    defer app0.deinit(allocator);
    var lam0 = try sg.add(.{ .op = 2, .binders = &.{s0}, .children = &.{app0} });
    defer lam0.deinit(allocator);
    var redex = try sg.add(.{ .op = 3, .children = &.{ lam0, v1 } });
    defer redex.deinit(allocator);

    _ = try sg.commuteBinaryOp(3);
    _ = try sg.betaReduceStep(1, 2, 3);
    _ = try sg.etaReduceStep(1, 2, 3);
}

test "OOM safety: zero leaks in G9 SlottedEGraph alpha-equivalence, orbits & beta/eta" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG9Slotted, .{});
}

test "G9 CLI S-Expression DSL: datatypes, rewrites, stratified anti-join, queries, checks & EGRPH01 snapshots" {
    const dsl = eg.dsl;
    var sess = dsl.DslSession.init(testing.allocator);
    defer sess.deinit();

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(testing.allocator);

    const script =
        \\; Algebraic E-Graph saturation + EGRPH01 SHA-256 snapshot round-trip
        \\(datatype Expr (Add Expr Expr) (Mul Expr Expr))
        \\(rewrite (Add x 0) x)
        \\(rewrite (Mul x 1) x)
        \\(let e (Mul (Add x 0) 1))
        \\(run 5)
        \\(check (= e x))
        \\(extract e)
        \\(save-snapshot "mem://cache.egrph")
        \\(load-snapshot "mem://cache.egrph")
        \\(check (= e x))
        \\; Stratified Weighted SSSP (min merge) + `not` anti-join unreachable nodes
        \\(relation Node (i64))
        \\(function Edge (i64 i64) i64 :merge min)
        \\(function Dist (i64) i64 :merge min)
        \\(relation Reach (i64))
        \\(relation Dead (i64))
        \\(Node 0) (Node 1) (Node 2) (Node 3)
        \\(set (Edge 0 1) 10)
        \\(set (Edge 0 2) 2)
        \\(set (Edge 2 1) 3)
        \\(set (Dist 0) 0)
        \\(rule ((Dist x d) (Edge x y w)) ((set (Dist y) (+ d w))))
        \\(rule ((Dist x d)) ((Reach x)))
        \\(rule ((Node x) (not (Reach x))) ((Dead x)))
        \\(run 10)
        \\(check (Dist 1 5))
        \\(check (Dead 3))
        \\(query (Dead x))
    ;
    try sess.evalSource(script, &out);
    try testing.expectEqualStrings("x\n(Dead 3)\n", out.items);

    // Failing check returns `error.CheckFailed` cleanly!
    try testing.expectError(error.CheckFailed, sess.evalSource("(check (Dead 1))", &out));
}

fn oomScenarioG9CliDsl(allocator: Allocator) !void {
    const dsl = eg.dsl;
    var sess = dsl.DslSession.init(allocator);
    defer sess.deinit();

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);

    const script =
        \\(datatype Expr (Add Expr Expr))
        \\(rewrite (Add x 0) x)
        \\(let e (Add a 0))
        \\(run 3)
        \\(check (= e a))
        \\(extract e)
        \\(save-snapshot "mem://oom.egrph")
        \\(load-snapshot "mem://oom.egrph")
        \\(relation N (i64))
        \\(relation R (i64))
        \\(relation D (i64))
        \\(N 1) (N 2) (R 1)
        \\(rule ((N x) (not (R x))) ((D x)))
        \\(run 3)
        \\(query (D x))
    ;
    try sess.evalSource(script, &out);
    try testing.expectEqualStrings("a\n(D 2)\n", out.items);
}

test "OOM safety: zero leaks in G9 CLI S-Expression DSL parser, evaluator & EGRPH01 snapshots" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG9CliDsl, .{});
}

test "G9 Reactive Incremental addAndReSaturate & Self-Checking ProofCertificate" {
    const v0: Id = .fromIndex(0);
    const v1: Id = .fromIndex(1);
    const rules = [_]Rewrite(Math, NoAnalysis){
        Rewrite(Math, NoAnalysis).init(
            "add-zero",
            Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .add = .{ v0, v1 } } } }),
            Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
        ),
        Rewrite(Math, NoAnalysis).init(
            "mul-one",
            Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .mul = .{ v0, v1 } } } }),
            Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
        ),
        Rewrite(Math, NoAnalysis).init(
            "mul-zero",
            Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .mul = .{ v0, v1 } } } }),
            Pattern(Math).fromSlice(&.{.{ .enode = .{ .num = 0 } }}),
        ),
    };

    // 1. Saturate a 1,000+ node e-graph, then incrementally append 3 new terms via `addAndReSaturate`!
    var g = EGraph(Math, NoAnalysis).init(testing.allocator);
    defer g.deinit();
    try g.enableExplanations();

    const zero = try g.add(.{ .num = 0 });
    const one = try g.add(.{ .num = 1 });
    for (0..400) |i| {
        const k = try g.add(.{ .num = @intCast(i + 2) });
        const a = try g.add(.{ .add = .{ k, zero } });
        _ = try g.add(.{ .mul = .{ a, one } });
    }
    var init_rep = try Runner(Math, NoAnalysis).init(.{ .iter_limit = 5, .scheduler = .simple }).run(&g, &rules);
    defer init_rep.deinit(testing.allocator);

    const x = try g.add(.{ .sym = 'x' });
    const new_a = try g.add(.{ .add = .{ x, zero } });
    const new_m_node = Math{ .mul = .{ new_a, one } };
    var inc = try g.addAndReSaturate(&.{new_m_node}, &rules, .{ .iter_limit = 5, .scheduler = .simple });
    defer inc.deinit(testing.allocator);
    try testing.expectEqual(g.find(x), g.find(inc.ids[0]));

    // 2. Self-checking `ProofCertificate` audit + tamper rejection!
    var cert = try g.certifyEquivalence(testing.allocator, inc.ids[0], x);
    defer cert.deinit(testing.allocator);
    try testing.expect(cert.verified);
    try testing.expect(cert.len() >= 1);
    try g.verifyProofCertificate(testing.allocator, &cert);

    // Tamper with step justification rule -> `error.InvalidProofStep`!
    const orig_just = cert.explanation.steps.items[0].justification;
    cert.explanation.steps.items[0].justification = .{ .rule = "forged-rule" };
    try testing.expectError(error.InvalidProofStep, g.verifyProofCertificate(testing.allocator, &cert));
    cert.explanation.steps.items[0].justification = orig_just;

    // Tamper with step endpoint -> `error.BrokenChain`!
    const orig_from = cert.explanation.steps.items[0].from;
    cert.explanation.steps.items[0].from = zero;
    try testing.expectError(error.BrokenChain, g.verifyProofCertificate(testing.allocator, &cert));
    cert.explanation.steps.items[0].from = orig_from;

    // Tamper with start/end to inequivalent classes -> `error.EndpointsNotEquivalent`!
    var bad_cert = eg.ProofCertificate{
        .explanation = .{ .start = x, .end = zero },
        .verified = false,
    };
    try testing.expectError(error.EndpointsNotEquivalent, g.verifyProofCertificate(testing.allocator, &bad_cert));
}

fn oomScenarioG9IncrementalAndProof(allocator: Allocator) !void {
    const v0: Id = .fromIndex(0);
    const v1: Id = .fromIndex(1);
    const rules = [_]Rewrite(Math, NoAnalysis){
        Rewrite(Math, NoAnalysis).init(
            "add-zero",
            Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .add = .{ v0, v1 } } } }),
            Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
        ),
    };
    var g = EGraph(Math, NoAnalysis).init(allocator);
    defer g.deinit();
    try g.enableExplanations();
    const zero = try g.add(.{ .num = 0 });
    const a = try g.add(.{ .sym = 'a' });
    var r0 = try Runner(Math, NoAnalysis).init(.{ .iter_limit = 3, .scheduler = .simple }).run(&g, &rules);
    defer r0.deinit(allocator);

    var inc = try g.addAndReSaturate(&.{.{ .add = .{ a, zero } }}, &rules, .{ .iter_limit = 3, .scheduler = .simple });
    defer inc.deinit(allocator);
    try testing.expectEqual(g.find(a), g.find(inc.ids[0]));

    var cert = try g.certifyEquivalence(allocator, inc.ids[0], a);
    defer cert.deinit(allocator);
    try testing.expect(cert.verified);
}

test "OOM safety: zero leaks in G9 Reactive addAndReSaturate & ProofCertificate" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG9IncrementalAndProof, .{});
}

fn oomScenarioG9SnapshotIoError(allocator: Allocator) !void {
    const dsl = eg.dsl;
    const FailingHooks = struct {
        fn writeFail(_: ?*anyopaque, _: []const u8, _: []const u8) anyerror!void {
            return error.FileNotFound;
        }
        fn readFail(_: ?*anyopaque, _: Allocator, _: []const u8) anyerror![]u8 {
            return error.FileNotFound;
        }
    };

    var sess = dsl.DslSession.initWithFileHooks(allocator, .{
        .ctx = null,
        .writeFile = FailingHooks.writeFail,
        .readFile = FailingHooks.readFail,
    });
    defer sess.deinit();

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);

    try sess.evalSource(
        \\(datatype Expr (Add Expr Expr))
        \\(let e (Add x 1))
    , &out);

    // Trigger both save and load SnapshotIoError paths through FileHooks — must never double-free or leak!
    const save_res = sess.evalSource("(save-snapshot \"/nonexistent_dir_xyz/out.egsnap\")", &out);
    if (save_res) |_| {
        return error.TestUnexpectedResult;
    } else |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.SnapshotIoError => {},
        else => return error.TestUnexpectedResult,
    }

    const load_res = sess.evalSource("(load-snapshot \"/nonexistent/path/missing.egsnap\")", &out);
    if (load_res) |_| {
        return error.TestUnexpectedResult;
    } else |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.SnapshotIoError => {},
        else => return error.TestUnexpectedResult,
    }
}

test "OOM safety & zero double-free: G9 CLI SnapshotIoError save/load error-unwind paths" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG9SnapshotIoError, .{});
}

// ============================================================================
// G10 Tests: Parallel SlottedRunner & Resource-Constrained extractConstrainedOptimal
// ============================================================================

test "G10 Parallel SlottedRunner: einsum loop-interchange, factor-hoisting, dead-binder elim & 1T==4T==8T determinism" {
    const sl = eg.slotted;
    const OP_TENSOR: u32 = 1;
    const OP_MUL: u32 = 2;
    const OP_SUM: u32 = 3;

    const rules = [_]sl.SlottedRewrite{
        .{ .name = "loop-interchange", .kind = .{ .einsum_loop_interchange = .{ .op_sum = OP_SUM } } },
        .{ .name = "dead-binder", .kind = .{ .dead_binder_elim = .{ .op_binder = OP_SUM } } },
        .{ .name = "factor-hoist", .kind = .{ .einsum_factor_hoist = .{ .op_sum = OP_SUM, .op_mul = OP_MUL } } },
        .{ .name = "contraction-assoc", .kind = .{ .contraction_assoc = .{ .op_mul = OP_MUL } } },
        .{ .name = "mul-comm", .kind = .{ .commute_op = .{ .op = OP_MUL } } },
    };

    // 1. Functional soundness of loop-interchange, factor-hoisting & dead-binder elimination:
    {
        var sg = sl.SlottedEGraph.init(testing.allocator);
        defer sg.deinit();

        const si = sl.Slot.fromIndex(10);
        const sj = sl.Slot.fromIndex(11);
        const sk = sl.Slot.fromIndex(12);
        const sp = sl.Slot.fromIndex(13);

        // Build `sum_i (sum_j (A[i, j] * B[j, k]))` and swapped `sum_j (sum_i (A[i, j] * B[j, k]))`
        var a_ij = try sg.add(.{ .op = OP_TENSOR, .payload = 1, .direct_slots = &.{ si, sj } });
        defer a_ij.deinit(testing.allocator);
        var b_jk = try sg.add(.{ .op = OP_TENSOR, .payload = 2, .direct_slots = &.{ sj, sk } });
        defer b_jk.deinit(testing.allocator);
        var mul_ab = try sg.add(.{ .op = OP_MUL, .children = &.{ a_ij, b_jk } });
        defer mul_ab.deinit(testing.allocator);
        var sj_ab = try sg.add(.{ .op = OP_SUM, .binders = &.{sj}, .children = &.{mul_ab} });
        defer sj_ab.deinit(testing.allocator);
        var nest_ij = try sg.add(.{ .op = OP_SUM, .binders = &.{si}, .children = &.{sj_ab} });
        defer nest_ij.deinit(testing.allocator);

        var si_ab = try sg.add(.{ .op = OP_SUM, .binders = &.{si}, .children = &.{mul_ab} });
        defer si_ab.deinit(testing.allocator);
        var nest_ji = try sg.add(.{ .op = OP_SUM, .binders = &.{sj}, .children = &.{si_ab} });
        defer nest_ji.deinit(testing.allocator);

        // Build loop-invariant contraction `sum_j (C[i] * B[j, k])` vs hoisted `C[i] * (sum_j B[j, k])`
        var c_i = try sg.add(.{ .op = OP_TENSOR, .payload = 3, .direct_slots = &.{si} });
        defer c_i.deinit(testing.allocator);
        var mul_cb = try sg.add(.{ .op = OP_MUL, .children = &.{ c_i, b_jk } });
        defer mul_cb.deinit(testing.allocator);
        var unhoisted = try sg.add(.{ .op = OP_SUM, .binders = &.{sj}, .children = &.{mul_cb} });
        defer unhoisted.deinit(testing.allocator);

        var sum_b = try sg.add(.{ .op = OP_SUM, .binders = &.{sj}, .children = &.{b_jk} });
        defer sum_b.deinit(testing.allocator);
        var hoisted = try sg.add(.{ .op = OP_MUL, .children = &.{ c_i, sum_b } });
        defer hoisted.deinit(testing.allocator);

        // Build dead binder `sum_p (C[i])` vs `C[i]`
        var dead_b = try sg.add(.{ .op = OP_SUM, .binders = &.{sp}, .children = &.{c_i} });
        defer dead_b.deinit(testing.allocator);

        const rep = try sl.SlottedRunner.init(.{ .iter_limit = 4, .num_threads = 1 }).run(&sg, &rules);
        try testing.expect(rep.total_merges >= 3);
        try testing.expect(try sg.areEquiv(nest_ij, nest_ji));
        try testing.expect(try sg.areEquiv(unhoisted, hoisted));
        try testing.expect(try sg.areEquiv(dead_b, c_i));
    }

    // 2. Bit-exact determinism across `1T == 4T == 8T` on a 32-contraction slotted forest!
    var reports: [3]sl.SlottedRunReport = undefined;
    for ([_]usize{ 1, 4, 8 }, 0..) |nt, ti| {
        var sg = sl.SlottedEGraph.init(testing.allocator);
        defer sg.deinit();
        for (0..32) |k| {
            const s0 = sl.Slot.fromIndex(100 + k * 4);
            const s1 = sl.Slot.fromIndex(101 + k * 4);
            const s2 = sl.Slot.fromIndex(102 + k * 4);
            var t_a = try sg.add(.{ .op = OP_TENSOR, .payload = @intCast(k * 2 + 1), .direct_slots = &.{ s0, s1 } });
            defer t_a.deinit(testing.allocator);
            var t_b = try sg.add(.{ .op = OP_TENSOR, .payload = @intCast(k * 2 + 2), .direct_slots = &.{ s1, s2 } });
            defer t_b.deinit(testing.allocator);
            var m = try sg.add(.{ .op = OP_MUL, .children = &.{ t_a, t_b } });
            defer m.deinit(testing.allocator);
            var s_in = try sg.add(.{ .op = OP_SUM, .binders = &.{s1}, .children = &.{m} });
            defer s_in.deinit(testing.allocator);
            var s_out = try sg.add(.{ .op = OP_SUM, .binders = &.{s0}, .children = &.{s_in} });
            defer s_out.deinit(testing.allocator);
        }
        reports[ti] = try sl.SlottedRunner.init(.{ .iter_limit = 3, .node_limit = 20_000, .num_threads = nt }).run(&sg, &rules);
        const incremental_nodes = sg.nodeCount();
        // G12 golden: 14 nodes / 7 live classes / 18 allocated Ids per contraction.
        // An early merged-owner memo eviction used to grow this to 16 nodes each.
        try testing.expectEqual(@as(usize, 448), incremental_nodes);
        try testing.expectEqual(@as(usize, 224), sg.liveClassCount());
        try testing.expectEqual(@as(usize, 576), sg.uf.items.len);
        try testing.expectEqual(sg.stats().total_nodes, incremental_nodes);
        _ = try sg.rebuildAll();
        try testing.expectEqual(incremental_nodes, sg.nodeCount());
        try testing.expectEqual(sg.stats().total_nodes, sg.nodeCount());
    }
    // 1T == 4T == 8T exact determinism!
    try testing.expectEqual(reports[0].live_classes, reports[1].live_classes);
    try testing.expectEqual(reports[0].live_classes, reports[2].live_classes);
    try testing.expectEqual(reports[0].total_nodes, reports[1].total_nodes);
    try testing.expectEqual(reports[0].total_nodes, reports[2].total_nodes);
    try testing.expectEqual(reports[0].total_matches, reports[1].total_matches);
    try testing.expectEqual(reports[0].total_matches, reports[2].total_matches);
}

fn oomScenarioG10SlottedRunner(allocator: Allocator) !void {
    const sl = eg.slotted;
    var sg = sl.SlottedEGraph.init(allocator);
    defer sg.deinit();

    const s0 = sl.Slot.fromIndex(1);
    const s1 = sl.Slot.fromIndex(2);
    const s2 = sl.Slot.fromIndex(3);
    var a = try sg.add(.{ .op = 1, .payload = 1, .direct_slots = &.{s0} });
    defer a.deinit(allocator);
    var b = try sg.add(.{ .op = 1, .payload = 2, .direct_slots = &.{ s1, s2 } });
    defer b.deinit(allocator);
    var m = try sg.add(.{ .op = 2, .children = &.{ a, b } });
    defer m.deinit(allocator);
    var sm = try sg.add(.{ .op = 3, .binders = &.{s1}, .children = &.{m} });
    defer sm.deinit(allocator);
    var db = try sg.add(.{ .op = 3, .binders = &.{s2}, .children = &.{a} });
    defer db.deinit(allocator);

    const rules = [_]sl.SlottedRewrite{
        .{ .name = "dead", .kind = .{ .dead_binder_elim = .{ .op_binder = 3 } } },
        .{ .name = "hoist", .kind = .{ .einsum_factor_hoist = .{ .op_sum = 3, .op_mul = 2 } } },
        .{ .name = "comm", .kind = .{ .commute_op = .{ .op = 2 } } },
    };
    _ = try sl.SlottedRunner.init(.{ .iter_limit = 2, .num_threads = 1 }).run(&sg, &rules);
}

test "OOM safety: zero leaks in G10 SlottedRunner einsum/loop-nest saturation" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG10SlottedRunner, .{});
}

test "G10 extractConstrainedOptimal: Thor SM110 227 KiB SMEM / per-node ceiling, exact optimum & InfeasibleBudget" {
    const GpuOp = union(enum) {
        inp: u8,
        /// Fastest kernel: 10 us latency, 96 KiB SMEM!
        fast_huge_smem: [1]Id,
        /// Balanced tiled kernel: 14 us latency, 48 KiB SMEM!
        mid_tiled_smem: [1]Id,
        /// Memory-lite kernel: 22 us latency, 16 KiB SMEM!
        slow_reg_lite: [1]Id,

        pub fn children(self: *const @This()) []const Id {
            return switch (self.*) {
                .inp => &.{},
                .fast_huge_smem, .mid_tiled_smem, .slow_reg_lite => |*c| c,
            };
        }
        pub fn childrenMut(self: *@This()) []Id {
            return switch (self.*) {
                .inp => &.{},
                .fast_huge_smem, .mid_tiled_smem, .slow_reg_lite => |*c| c,
            };
        }
    };
    const GpuCost = struct {
        pub fn nodeCost(_: *const @This(), node: *const GpuOp) f64 {
            return switch (node.*) {
                .inp => 0.0,
                .fast_huge_smem => 10.0,
                .mid_tiled_smem => 14.0,
                .slow_reg_lite => 22.0,
            };
        }
        pub fn nodeResource(_: *const @This(), node: *const GpuOp) f64 {
            return switch (node.*) {
                .inp => 0.0,
                .fast_huge_smem => 96.0, // KiB SMEM
                .mid_tiled_smem => 48.0, // KiB SMEM
                .slow_reg_lite => 16.0, // KiB SMEM
            };
        }
    };

    // Build a 4-stage pipeline where each stage can pick fast(10us, 96KiB), mid(14us, 48KiB), or lite(22us, 16KiB).
    var g = EGraph(GpuOp, NoAnalysis).init(testing.allocator);
    defer g.deinit();
    var h = try g.add(.{ .inp = 0 });
    for (0..4) |_| {
        const f = try g.add(.{ .fast_huge_smem = .{h} });
        const m = try g.add(.{ .mid_tiled_smem = .{h} });
        const l = try g.add(.{ .slow_reg_lite = .{h} });
        _ = try g.union_(f, m);
        _ = try g.union_(f, l);
        h = f;
    }
    _ = try g.rebuild();
    const cf = GpuCost{};

    // 1. Unconstrained: 4 * fast = 40 us, 384 KiB SMEM!
    var uncon = try eg.extractConstrainedOptimal(GpuOp, NoAnalysis, GpuCost, testing.allocator, &g, &cf, &.{h}, .{});
    defer uncon.deinit(testing.allocator);
    try testing.expect(uncon.is_exact);
    try testing.expectApproxEqAbs(@as(f64, 40.0), uncon.cost, 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 384.0), uncon.resource_used, 1e-6);

    // 2. Hard Thor SM110 `227 KiB` SMEM ceiling!
    //    All combinations <= 227 KiB:
    //    - 1 fast (96) + 2 mid (96) + 1 lite (16) = 208 KiB -> 10+14+14+22 = 60 us
    //    - 4 mid (192 KiB) -> 4*14 = 56 us
    //    - 2 fast (192) + 2 lite (32) = 224 KiB <= 227 KiB -> 20+44 = 64 us
    //    Optimal feasible DAG is `4 * mid` = 56.0 us at 192.0 KiB <= 227.0 KiB!
    var sm110 = try eg.extractConstrainedOptimal(GpuOp, NoAnalysis, GpuCost, testing.allocator, &g, &cf, &.{h}, .{
        .max_total = 227.0,
    });
    defer sm110.deinit(testing.allocator);
    try testing.expect(sm110.is_exact);
    try testing.expectApproxEqAbs(@as(f64, 56.0), sm110.cost, 1e-6);
    try testing.expect(sm110.resource_used <= 227.0);
    try testing.expectEqual(@as(f64, 0.0), sm110.optimality_gap_pct);

    // 3. Budget of `240 KiB` unlocks `1 fast (96) + 3 mid (144) = 240 KiB` -> `10 + 42 = 52.0 us`!
    var b240 = try eg.extractConstrainedOptimal(GpuOp, NoAnalysis, GpuCost, testing.allocator, &g, &cf, &.{h}, .{
        .max_total = 240.0,
    });
    defer b240.deinit(testing.allocator);
    try testing.expect(b240.is_exact);
    try testing.expectApproxEqAbs(@as(f64, 52.0), b240.cost, 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 240.0), b240.resource_used, 1e-6);

    // 4. Hard per-node ceiling (`max_node = 50.0` prunes 96 KiB kernel) + total ceiling `160 KiB`:
    //    `3 mid (144) + 1 lite (16) = 160 KiB` -> `42 + 22 = 64.0 us`!
    var bnode = try eg.extractConstrainedOptimal(GpuOp, NoAnalysis, GpuCost, testing.allocator, &g, &cf, &.{h}, .{
        .max_total = 160.0,
        .max_node = 50.0,
    });
    defer bnode.deinit(testing.allocator);
    try testing.expect(bnode.is_exact);
    try testing.expectApproxEqAbs(@as(f64, 64.0), bnode.cost, 1e-6);
    try testing.expect(bnode.peak_node_resource <= 50.0);
    try testing.expect(bnode.resource_used <= 160.0);

    // 5. Infeasible budget (`max_total = 50.0` < minimum possible `4 * 16 = 64.0`) -> `error.InfeasibleBudget`!
    try testing.expectError(
        error.InfeasibleBudget,
        eg.extractConstrainedOptimal(GpuOp, NoAnalysis, GpuCost, testing.allocator, &g, &cf, &.{h}, .{ .max_total = 50.0 }),
    );
}

fn oomScenarioG10ConstrainedExtract(allocator: Allocator) !void {
    const Op = union(enum) {
        inp: u8,
        fast: [1]Id,
        lite: [1]Id,
        pub fn children(self: *const @This()) []const Id {
            return switch (self.*) {
                .inp => &.{},
                .fast, .lite => |*c| c,
            };
        }
        pub fn childrenMut(self: *@This()) []Id {
            return switch (self.*) {
                .inp => &.{},
                .fast, .lite => |*c| c,
            };
        }
    };
    const CF = struct {
        pub fn nodeCost(_: *const @This(), n: *const Op) f64 {
            return switch (n.*) {
                .inp => 0.0,
                .fast => 10.0,
                .lite => 20.0,
            };
        }
        pub fn nodeResource(_: *const @This(), n: *const Op) f64 {
            return switch (n.*) {
                .inp => 0.0,
                .fast => 100.0,
                .lite => 25.0,
            };
        }
    };
    var g = EGraph(Op, NoAnalysis).init(allocator);
    defer g.deinit();
    var h = try g.add(.{ .inp = 0 });
    for (0..3) |_| {
        const f = try g.add(.{ .fast = .{h} });
        const l = try g.add(.{ .lite = .{h} });
        _ = try g.union_(f, l);
        h = f;
    }
    _ = try g.rebuild();
    const cf = CF{};
    var res = try eg.extractConstrainedOptimal(Op, NoAnalysis, CF, allocator, &g, &cf, &.{h}, .{ .max_total = 150.0 });
    defer res.deinit(allocator);
    try testing.expect(res.is_exact);
    // Optimal within 150: 1 fast (100) + 2 lite (50) = 150 -> latency 10 + 40 = 50.0!
    try testing.expectApproxEqAbs(@as(f64, 50.0), res.cost, 1e-6);
}

test "OOM safety: zero leaks in G10 extractConstrainedOptimal" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG10ConstrainedExtract, .{});
}

test "G10 CLI .eg Benchmark Suite Parity: algebra, transitive closure, SSSP & stratified liveness" {
    const dsl = eg.dsl;
    var sess = dsl.DslSession.init(testing.allocator);
    defer sess.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(testing.allocator);

    const script =
        \\(datatype Expr (Add Expr Expr) (Mul Expr Expr) (Div Expr Expr) (Sub Expr Expr))
        \\(rewrite (Add a b) (Add b a))
        \\(rewrite (Add a 0) a)
        \\(rewrite (Mul a 1) a)
        \\(rewrite (Sub a a) 0)
        \\(rewrite (Div (Mul a b) b) a)
        \\(let e1 (Div (Mul (Add x 0) 2) 2))
        \\(let e2 (Mul (Add (Sub y y) x) 1))
        \\(run 6)
        \\(check (= e1 x))
        \\(check (= e2 x))
        \\(relation Edge (i64 i64))
        \\(relation Path (i64 i64))
        \\(Edge 0 1) (Edge 1 2) (Edge 2 3)
        \\(rule ((Edge x y)) ((Path x y)))
        \\(rule ((Path x y) (Edge y z)) ((Path x z)))
        \\(run 6)
        \\(check (Path 0 3))
    ;
    try sess.evalSource(script, &out);
}

// ============================================================================
// G11 Tests: Multi-Dimensional [SMEM, Regs, Scratch] Extraction,
//            Min-Fill Treewidth DP (64L/128L) & Zero-Dep C-ABI `libegraph`!
// ============================================================================

test "G11 Multi-Dimensional extractMultiBudgetOptimal: simultaneous [SMEM, Regs, Workspace] ceilings & InfeasibleBudget" {
    const KernelOp = union(enum) {
        inp: u8,
        /// Fast, SMEM-heavy: lat=10, [SMEM=96, Regs=64, Scratch=100]
        fast_smem: [1]Id,
        /// Fast, Reg-heavy: lat=11, [SMEM=32, Regs=120, Scratch=100]
        fast_reg: [1]Id,
        /// Balanced: lat=16, [SMEM=40, Regs=80, Scratch=50]
        balanced: [1]Id,
        /// Ultra-lite: lat=24, [SMEM=16, Regs=48, Scratch=20]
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
                .fast_smem => .{ 96.0, 64.0, 100.0 },
                .fast_reg => .{ 32.0, 120.0, 100.0 },
                .balanced => .{ 40.0, 80.0, 50.0 },
                .lite => .{ 16.0, 48.0, 20.0 },
            };
        }
    };

    var g = EGraph(KernelOp, NoAnalysis).init(testing.allocator);
    defer g.deinit();
    var h = try g.add(.{ .inp = 0 });
    for (0..4) |_| {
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

    // Enforce ALL 3 dimensions simultaneously:
    //   max_total = [SMEM <= 227, Regs <= 300, Scratch <= 260]
    //   max_node  = [SMEM <= 96,  Regs <= 112, Scratch <= 100]  (prunes fast_reg=120!)
    // Feasible combinations without fast_reg (SMEM<=227, Regs<=300, Scratch<=260):
    //   - 1 fast_smem + 3 balanced: SMEM=216<=227, Regs=304>300 (INFEASIBLE on Regs!)
    //   - 2 fast_smem + 2 lite:     SMEM=224<=227, Regs=224<=300, Scratch=240<=260 -> lat = 20+48 = 68
    //   - 1 fast_smem + 2 balanced + 1 lite: SMEM=192<=227, Regs=272<=300, Scratch=220<=260 -> lat = 10+32+24 = 66!
    //   - 3 balanced + 1 lite:      SMEM=136<=227, Regs=288<=300, Scratch=170<=260 -> lat = 48+24 = 72
    // Exact global minimum = 66.0!
    var res = try eg.extractMultiBudgetOptimal(KernelOp, NoAnalysis, KernelCost3D, 3, testing.allocator, &g, &cf, &.{h}, .{
        .max_total = .{ 227.0, 300.0, 260.0 },
        .max_node = .{ 96.0, 112.0, 100.0 },
    });
    defer res.deinit(testing.allocator);

    try testing.expect(res.is_exact);
    try testing.expectApproxEqAbs(@as(f64, 66.0), res.cost, 1e-6);
    try testing.expect(res.resources_used[0] <= 227.0);
    try testing.expect(res.resources_used[1] <= 300.0);
    try testing.expect(res.resources_used[2] <= 260.0);
    try testing.expect(res.peak_node_resources[1] <= 112.0);
    try testing.expectEqual(@as(f64, 0.0), res.optimality_gap_pct);

    // Tightening dimension 2 (Scratch <= 70, min possible = 4*20 = 80) -> `error.InfeasibleBudget`!
    try testing.expectError(
        error.InfeasibleBudget,
        eg.extractMultiBudgetOptimal(KernelOp, NoAnalysis, KernelCost3D, 3, testing.allocator, &g, &cf, &.{h}, .{
            .max_total = .{ 500.0, 500.0, 70.0 },
        }),
    );
}

fn oomScenarioG11MultiBudget(allocator: Allocator) !void {
    const Op = union(enum) {
        inp: u8,
        a: [1]Id,
        b: [1]Id,
        pub fn children(self: *const @This()) []const Id {
            return switch (self.*) {
                .inp => &.{},
                .a, .b => |*c| c,
            };
        }
        pub fn childrenMut(self: *@This()) []Id {
            return switch (self.*) {
                .inp => &.{},
                .a, .b => |*c| c,
            };
        }
    };
    const CF = struct {
        pub fn nodeCost(_: *const @This(), n: *const Op) f64 {
            return switch (n.*) {
                .inp => 0.0,
                .a => 10.0,
                .b => 18.0,
            };
        }
        pub fn nodeResources(_: *const @This(), n: *const Op) [3]f64 {
            return switch (n.*) {
                .inp => .{ 0.0, 0.0, 0.0 },
                .a => .{ 60.0, 80.0, 50.0 },
                .b => .{ 20.0, 30.0, 20.0 },
            };
        }
    };
    var g = EGraph(Op, NoAnalysis).init(allocator);
    defer g.deinit();
    var h = try g.add(.{ .inp = 0 });
    for (0..3) |_| {
        const x = try g.add(.{ .a = .{h} });
        const y = try g.add(.{ .b = .{h} });
        _ = try g.union_(x, y);
        h = x;
    }
    _ = try g.rebuild();
    const cf = CF{};
    var res = try eg.extractMultiBudgetOptimal(Op, NoAnalysis, CF, 3, allocator, &g, &cf, &.{h}, .{
        .max_total = .{ 100.0, 150.0, 100.0 },
    });
    defer res.deinit(allocator);
    try testing.expect(res.is_exact);
    try testing.expectApproxEqAbs(@as(f64, 46.0), res.cost, 1e-6);
}

test "OOM safety: zero leaks in G11 Multi-Dimensional extractMultiBudgetOptimal" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG11MultiBudget, .{});
}

test "G11 Treewidth DP Exact Solver: 64L/128L shared diamonds, BnB parity & extractOptimalAuto" {
    const DiamOp = union(enum) {
        inp: u16,
        shared_proj: [2]Id, // cost 6.0 (optimal when shared!)
        alt_a: [2]Id, // cost 5.0
        alt_b: [2]Id, // cost 5.0
        branch_l: [1]Id, // cost 2.0
        branch_r: [1]Id, // cost 2.0
        join_step: [2]Id, // cost 3.0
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

    // 1. Exact parity with BnB on a 12L multi-root shared diamond + 64L & 128L scaling!
    for ([_]usize{ 12, 64, 128 }) |n_layers| {
        var g = EGraph(DiamOp, NoAnalysis).init(testing.allocator);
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

        var tw_res = try eg.extractTreewidthOptimal(DiamOp, NoAnalysis, DiamCost, testing.allocator, &g, &cf, &roots, .{});
        defer tw_res.deinit(testing.allocator);

        const expected = @as(f64, @floatFromInt(n_layers)) * 13.0;
        try testing.expect(tw_res.is_exact);
        try testing.expectApproxEqAbs(expected, tw_res.cost, 1e-6);
        try testing.expect(tw_res.treewidth <= 6);
        try testing.expect(tw_res.shared_classes >= n_layers);

        if (n_layers == 12) {
            // Cross-verify bit-exact cost equality against OptimalDagExtractor (BnB)!
            var bnb_res = try eg.extractMultiRootOptimal(DiamOp, NoAnalysis, DiamCost, testing.allocator, &g, &cf, &roots, .{});
            defer bnb_res.deinit(testing.allocator);
            try testing.expectApproxEqAbs(bnb_res.cost, tw_res.cost, 1e-6);

            // Verify `extractOptimalAuto` works both via Treewidth DP and via forced BnB fallback (`max_treewidth = 1`)!
            var auto_tw = try eg.extractOptimalAuto(DiamOp, NoAnalysis, DiamCost, testing.allocator, &g, &cf, &roots, .{ .max_treewidth = 10 }, .{});
            defer auto_tw.deinit(testing.allocator);
            try testing.expectApproxEqAbs(expected, auto_tw.cost, 1e-6);

            var auto_fb = try eg.extractOptimalAuto(DiamOp, NoAnalysis, DiamCost, testing.allocator, &g, &cf, &roots, .{ .max_treewidth = 1 }, .{});
            defer auto_fb.deinit(testing.allocator);
            try testing.expectApproxEqAbs(expected, auto_fb.cost, 1e-6);
        }
    }
}

fn oomScenarioG11Treewidth(allocator: Allocator) !void {
    const Op = union(enum) {
        inp: u8,
        sh: [2]Id,
        alt_a: [2]Id,
        alt_b: [2]Id,
        l: [1]Id,
        r: [1]Id,
        j: [2]Id,
        pub fn children(self: *const @This()) []const Id {
            return switch (self.*) {
                .inp => &.{},
                .sh, .alt_a, .alt_b, .j => |*c| c,
                .l, .r => |*c| c,
            };
        }
        pub fn childrenMut(self: *@This()) []Id {
            return switch (self.*) {
                .inp => &.{},
                .sh, .alt_a, .alt_b, .j => |*c| c,
                .l, .r => |*c| c,
            };
        }
    };
    const CF = struct {
        pub const Cost = f64;
        pub fn nodeCost(_: *const @This(), n: *const Op) f64 {
            return switch (n.*) {
                .inp => 0.0,
                .sh => 6.0,
                .alt_a, .alt_b => 5.0,
                .l, .r => 2.0,
                .j => 3.0,
            };
        }
    };
    var g = EGraph(Op, NoAnalysis).init(allocator);
    defer g.deinit();
    const x = try g.add(.{ .inp = 0 });
    const w = try g.add(.{ .inp = 1 });
    const s = try g.add(.{ .sh = .{ x, w } });
    const a = try g.add(.{ .alt_a = .{ x, w } });
    const b = try g.add(.{ .alt_b = .{ x, w } });
    const l1 = try g.add(.{ .l = .{s} });
    const l2 = try g.add(.{ .l = .{a} });
    _ = try g.union_(l1, l2);
    const r1 = try g.add(.{ .r = .{s} });
    const r2 = try g.add(.{ .r = .{b} });
    _ = try g.union_(r1, r2);
    const top = try g.add(.{ .j = .{ l1, r1 } });
    _ = try g.rebuild();

    const cf = CF{};
    var res = try eg.extractTreewidthOptimal(Op, NoAnalysis, CF, allocator, &g, &cf, &.{top}, .{});
    defer res.deinit(allocator);
    try testing.expectApproxEqAbs(@as(f64, 13.0), res.cost, 1e-6);
}

test "OOM safety: zero leaks in G11 TreewidthDagExtractor Min-Fill Tree Decomposition & Bag DP" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG11Treewidth, .{});
}

test "G11 C-ABI libegraph round-trip: handle, nodes, union, rebuild, extract_dag, EGRPH01 snapshot & dsl_eval" {
    const c_abi = eg.c_abi;
    const h = c_abi.egraph_new() orelse return error.OutOfMemory;
    defer c_abi.egraph_free(h);

    const a = c_abi.egraph_add_node(h, 0, 10, null, 0);
    const b = c_abi.egraph_add_node(h, 0, 20, null, 0);
    const chs = [_]u32{ a, b };
    const add_ab = c_abi.egraph_add_node(h, 2, 0, &chs, 2);
    const fused = c_abi.egraph_add_node(h, 3, 0, &chs, 2);
    try testing.expectEqual(@as(c_int, 1), c_abi.egraph_union(h, add_ab, fused));
    _ = c_abi.egraph_rebuild(h);
    try testing.expectEqual(c_abi.egraph_find(h, add_ab), c_abi.egraph_find(h, fused));

    // Extract optimal DAG via C-ABI (op 0 = 0.0, op 2 = 10.0, op 3 = 4.0 -> picks fused op 3!)
    const roots = [_]u32{add_ab};
    const op_costs = [_]f64{ 0.0, 0.0, 10.0, 4.0 };
    var ext_res: c_abi.EGraphExtractResult = .{};
    try testing.expectEqual(@as(c_int, 0), c_abi.egraph_extract_dag(h, &roots, 1, &op_costs, op_costs.len, &ext_res));
    defer c_abi.egraph_extract_result_free(&ext_res);
    try testing.expectEqual(@as(c_int, 1), ext_res.is_exact);
    try testing.expectApproxEqAbs(@as(f64, 4.0), ext_res.total_cost, 1e-6);

    // Save & reload SHA-256 EGRPH01 binary snapshot via C-ABI!
    var snap_ptr: ?[*]u8 = null;
    var snap_len: usize = 0;
    try testing.expectEqual(@as(c_int, 0), c_abi.egraph_save_snapshot(h, &snap_ptr, &snap_len));
    defer c_abi.egraph_bytes_free(snap_ptr, snap_len);
    try testing.expect(snap_len > 64);

    const h2 = c_abi.egraph_load_snapshot(snap_ptr, snap_len) orelse return error.InvalidSnapshot;
    defer c_abi.egraph_free(h2);
    try testing.expectEqual(c_abi.egraph_class_count(h), c_abi.egraph_class_count(h2));
    try testing.expectEqual(c_abi.egraph_find(h, add_ab), c_abi.egraph_find(h2, fused));

    // Evaluate S-expression DSL script via C-ABI!
    const dsl_src = "(datatype E (Add E E)) (rewrite (Add x 0) x) (let e (Add k 0)) (run 3) (extract e)";
    var out_ptr: ?[*]u8 = null;
    var out_len: usize = 0;
    try testing.expectEqual(@as(c_int, 0), c_abi.egraph_dsl_eval(dsl_src.ptr, dsl_src.len, &out_ptr, &out_len));
    defer c_abi.egraph_bytes_free(out_ptr, out_len);
    try testing.expectEqualStrings("k\n", out_ptr.?[0..out_len]);
}

fn oomScenarioG11CAbi(allocator: Allocator) !void {
    const c_abi = eg.c_abi;
    const h = try c_abi.createHandle(allocator);
    defer c_abi.destroyHandle(h);

    const a = try h.egraph.add(eg.dsl.DynNode.makeInt(1));
    const b = try h.egraph.add(eg.dsl.DynNode.makeInt(2));
    const sum = try h.egraph.add(eg.dsl.DynNode.makeCtor(2, &.{ a, b }));
    const fast = try h.egraph.add(eg.dsl.DynNode.makeCtor(3, &.{ a, b }));
    _ = try h.egraph.union_(sum, fast);
    _ = try h.egraph.rebuild();

    var ext = try c_abi.extractDagWithAllocator(allocator, h, &.{@intFromEnum(sum)}, &.{ 0.0, 0.0, 10.0, 3.0 });
    defer c_abi.freeExtractResultWithAllocator(allocator, &ext);
    try testing.expectApproxEqAbs(@as(f64, 3.0), ext.total_cost, 1e-6);

    const bytes = try eg.saveSnapshot(eg.dsl.DynNode, NoAnalysis, allocator, &h.egraph);
    defer allocator.free(bytes);
    const h2 = try c_abi.loadSnapshotWithAllocator(allocator, bytes);
    defer c_abi.destroyHandle(h2);
    try testing.expectEqual(h.egraph.classCount(), h2.egraph.classCount());

    const dsl_out = try c_abi.dslEvalWithAllocator(allocator, "(datatype E (Add E E)) (rewrite (Add x 0) x) (let e (Add p 0)) (run 2) (extract e)");
    defer allocator.free(dsl_out);
    try testing.expectEqualStrings("p\n", dsl_out);
}

test "OOM safety: zero leaks in G11 C-ABI handle, extract_dag, snapshot & dsl_eval" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG11CAbi, .{});
}

// ============================================================================
// G12 Tests: EGRPH02 Slotted Binary Snapshot, Parallel Treewidth DP (256L/512L)
//            & Extended C99 ABI (`extract_optimal`, `multi_budget`, `treewidth`, `verify`)!
// ============================================================================

test "G12 Slotted E-Graph Binary Snapshot (EGRPH02): alpha-equiv, SymmetryGroup, tamper rejection & verifyAnySnapshot" {
    const SlottedEGraph = eg.SlottedEGraph;
    const Slot = eg.Slot;

    var seg = SlottedEGraph.init(testing.allocator);
    defer seg.deinit();

    const s_i = Slot.fromIndex(10);
    const s_j = Slot.fromIndex(11);
    const s_k = Slot.fromIndex(12);
    const s_p = Slot.fromIndex(20);
    const s_q = Slot.fromIndex(21);

    // 1. Alpha-equivalent Einstein contractions: sum_i sum_j (A[i,j] * B[j,k]) == sum_p sum_q (A[p,q] * B[q,k])
    var a1 = try seg.add(.{ .op = 1, .direct_slots = &.{ s_i, s_j } });
    defer a1.deinit(testing.allocator);
    var b1 = try seg.add(.{ .op = 2, .direct_slots = &.{ s_j, s_k } });
    defer b1.deinit(testing.allocator);
    var mul1 = try seg.add(.{ .op = 3, .children = &.{ a1, b1 } });
    defer mul1.deinit(testing.allocator);
    var sum1 = try seg.add(.{ .op = 4, .binders = &.{ s_i, s_j }, .children = &.{mul1} });
    defer sum1.deinit(testing.allocator);

    var a2 = try seg.add(.{ .op = 1, .direct_slots = &.{ s_p, s_q } });
    defer a2.deinit(testing.allocator);
    var b2 = try seg.add(.{ .op = 2, .direct_slots = &.{ s_q, s_k } });
    defer b2.deinit(testing.allocator);
    var mul2 = try seg.add(.{ .op = 3, .children = &.{ a2, b2 } });
    defer mul2.deinit(testing.allocator);
    var sum2 = try seg.add(.{ .op = 4, .binders = &.{ s_p, s_q }, .children = &.{mul2} });
    defer sum2.deinit(testing.allocator);

    // 2. Non-trivial SymmetryGroup via commutativity: sym(x, y) == sym(y, x)!
    const sx = Slot.fromIndex(30);
    const sy = Slot.fromIndex(31);
    var sym_xy = try seg.add(.{ .op = 9, .direct_slots = &.{ sx, sy } });
    defer sym_xy.deinit(testing.allocator);
    var sym_yx = try seg.add(.{ .op = 9, .direct_slots = &.{ sy, sx } });
    defer sym_yx.deinit(testing.allocator);
    _ = try seg.unionApplied(sym_xy, sym_yx);
    _ = try seg.rebuild();

    const orig_stats = seg.stats();
    try testing.expect(orig_stats.non_trivial_symmetry_classes >= 1);
    try testing.expect(orig_stats.total_symmetry_elements >= 2);
    try testing.expect(try seg.areEquiv(sum1, sum2));
    try testing.expect(try seg.areEquiv(sym_xy, sym_yx));

    // Save deterministic EGRPH02 snapshot!
    const bytes = try eg.saveSlottedSnapshot(testing.allocator, &seg);
    defer testing.allocator.free(bytes);

    const hdr = try eg.verifySlottedSnapshot(bytes);
    try testing.expectEqual(@as(u32, 2), hdr.version);
    try testing.expectEqual(@as(u32, @intCast(orig_stats.live_classes)), hdr.live_classes);
    try testing.expectEqual(@as(u32, @intCast(orig_stats.total_nodes)), hdr.total_nodes);

    const any_hdr = try eg.verifyAnySnapshot(bytes);
    try testing.expect(any_hdr == .slotted_v2);

    // Restore and verify bit-exact alpha-equivalence & SymmetryGroup automorphisms!
    var restored = try eg.loadSlottedSnapshot(testing.allocator, bytes);
    defer restored.deinit();

    const rest_stats = restored.stats();
    try testing.expectEqual(orig_stats.live_classes, rest_stats.live_classes);
    try testing.expectEqual(orig_stats.total_nodes, rest_stats.total_nodes);
    try testing.expectEqual(orig_stats.non_trivial_symmetry_classes, rest_stats.non_trivial_symmetry_classes);
    try testing.expectEqual(orig_stats.total_symmetry_elements, rest_stats.total_symmetry_elements);
    try testing.expect(try restored.areEquiv(sum1, sum2));
    try testing.expect(try restored.areEquiv(sym_xy, sym_yx));

    // Adding a freshly renamed contraction hits the restored hashcons in O(1) without creating a new class!
    const s_r = restored.freshSlot();
    const s_t = restored.freshSlot();
    var a3 = try restored.add(.{ .op = 1, .direct_slots = &.{ s_r, s_t } });
    defer a3.deinit(testing.allocator);
    var b3 = try restored.add(.{ .op = 2, .direct_slots = &.{ s_t, s_k } });
    defer b3.deinit(testing.allocator);
    var mul3 = try restored.add(.{ .op = 3, .children = &.{ a3, b3 } });
    defer mul3.deinit(testing.allocator);
    var sum3 = try restored.add(.{ .op = 4, .binders = &.{ s_r, s_t }, .children = &.{mul3} });
    defer sum3.deinit(testing.allocator);
    try testing.expect(try restored.areEquiv(sum1, sum3));
    try testing.expectEqual(orig_stats.live_classes, restored.liveClassCount());

    // Tamper rejection: 1-bit flip -> ChecksumMismatch, bad magic -> InvalidMagic, truncated -> TruncatedSnapshot!
    const tampered = try testing.allocator.dupe(u8, bytes);
    defer testing.allocator.free(tampered);
    tampered[tampered.len / 2] ^= 0x01;
    try testing.expectError(error.ChecksumMismatch, eg.verifySlottedSnapshot(tampered));
    try testing.expectError(error.ChecksumMismatch, eg.loadSlottedSnapshot(testing.allocator, tampered));

    tampered[0] = 'X';
    try testing.expectError(error.InvalidMagic, eg.verifySlottedSnapshot(tampered));
    try testing.expectError(error.InvalidMagic, eg.verifyAnySnapshot(tampered));
    try testing.expectError(error.TruncatedSnapshot, eg.verifySlottedSnapshot(bytes[0..16]));
}

fn oomScenarioG12SlottedSnapshot(allocator: Allocator) !void {
    var seg = eg.SlottedEGraph.init(allocator);
    defer seg.deinit();
    const s0 = eg.Slot.fromIndex(1);
    const s1 = eg.Slot.fromIndex(2);
    var x = try seg.add(.{ .op = 1, .direct_slots = &.{ s0, s1 } });
    defer x.deinit(allocator);
    var y = try seg.add(.{ .op = 1, .direct_slots = &.{ s1, s0 } });
    defer y.deinit(allocator);
    _ = try seg.unionApplied(x, y);
    _ = try seg.rebuild();

    const bytes = try eg.saveSlottedSnapshot(allocator, &seg);
    defer allocator.free(bytes);
    var restored = try eg.loadSlottedSnapshot(allocator, bytes);
    defer restored.deinit();
    try testing.expect(try restored.areEquiv(x, y));
}

test "OOM safety: zero leaks in G12 Slotted E-Graph Binary Snapshot (EGRPH02)" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG12SlottedSnapshot, .{});
}

test "G12 Parallel Treewidth Bag DP: 256L/512L deep multi-branch IR & bit-exact 1T == 4T == 8T determinism" {
    const BranchOp = union(enum) {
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
    const BranchCost = struct {
        pub const Cost = f64;
        pub fn nodeCost(_: *const @This(), n: *const BranchOp) f64 {
            return switch (n.*) {
                .inp => 0.0,
                .shared_proj => 6.0,
                .alt_a, .alt_b => 5.0,
                .branch_l, .branch_r => 2.0,
                .join_step => 3.0,
            };
        }
    };
    const cf = BranchCost{};

    const pool4 = try eg.parallel.ParallelPool.init(testing.allocator, 4);
    defer pool4.deinit();
    const pool8 = try eg.parallel.ParallelPool.init(testing.allocator, 8);
    defer pool8.deinit();

    // 4 parallel branches x 64L = 256L, and 4 parallel branches x 128L = 512L!
    for ([_]usize{ 64, 128 }) |per_branch| {
        const n_branches: usize = 4;
        const total_layers = n_branches * per_branch;
        var g = EGraph(BranchOp, NoAnalysis).init(testing.allocator);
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

        var r1 = try eg.extractTreewidthOptimal(BranchOp, NoAnalysis, BranchCost, testing.allocator, &g, &cf, &roots, .{});
        defer r1.deinit(testing.allocator);
        var r4 = try eg.extractTreewidthOptimalParallel(BranchOp, NoAnalysis, BranchCost, testing.allocator, &g, &cf, &roots, pool4, .{});
        defer r4.deinit(testing.allocator);
        var r8 = try eg.extractTreewidthOptimalParallel(BranchOp, NoAnalysis, BranchCost, testing.allocator, &g, &cf, &roots, pool8, .{});
        defer r8.deinit(testing.allocator);

        const expected = @as(f64, @floatFromInt(total_layers)) * 13.0;
        try testing.expect(r1.is_exact and r4.is_exact and r8.is_exact);
        try testing.expectApproxEqAbs(expected, r1.cost, 1e-6);
        // Bit-exact `1T == 4T == 8T` determinism!
        try testing.expectEqual(r1.cost, r4.cost);
        try testing.expectEqual(r1.cost, r8.cost);
        try testing.expectEqual(r1.treewidth, r4.treewidth);
        try testing.expectEqual(r1.treewidth, r8.treewidth);
        try testing.expectEqual(r1.bags_processed, r4.bags_processed);
        try testing.expectEqual(r1.bags_processed, r8.bags_processed);
        try testing.expectEqual(r1.max_bag_states, r4.max_bag_states);
        try testing.expectEqual(r1.max_bag_states, r8.max_bag_states);
        try testing.expectEqual(r1.shared_classes, r4.shared_classes);
        try testing.expectEqual(r1.shared_classes, r8.shared_classes);
        try testing.expectEqual(r1.dag.nodes.items.len, r4.dag.nodes.items.len);
        try testing.expectEqual(r1.dag.nodes.items.len, r8.dag.nodes.items.len);
    }
}

fn oomScenarioG12ParallelTreewidth(allocator: Allocator) !void {
    const Op = union(enum) {
        inp: u8,
        sh: [2]Id,
        alt_a: [2]Id,
        alt_b: [2]Id,
        l: [1]Id,
        r: [1]Id,
        j: [2]Id,
        pub fn children(self: *const @This()) []const Id {
            return switch (self.*) {
                .inp => &.{},
                .sh, .alt_a, .alt_b, .j => |*c| c,
                .l, .r => |*c| c,
            };
        }
        pub fn childrenMut(self: *@This()) []Id {
            return switch (self.*) {
                .inp => &.{},
                .sh, .alt_a, .alt_b, .j => |*c| c,
                .l, .r => |*c| c,
            };
        }
    };
    const CF = struct {
        pub const Cost = f64;
        pub fn nodeCost(_: *const @This(), n: *const Op) f64 {
            return switch (n.*) {
                .inp => 0.0,
                .sh => 6.0,
                .alt_a, .alt_b => 5.0,
                .l, .r => 2.0,
                .j => 3.0,
            };
        }
    };
    const pool = try eg.parallel.ParallelPool.init(allocator, 1);
    defer pool.deinit();

    var g = EGraph(Op, NoAnalysis).init(allocator);
    defer g.deinit();
    var rts: [4]Id = undefined;
    for (0..4) |b| {
        const x = try g.add(.{ .inp = @intCast(b * 2) });
        const w = try g.add(.{ .inp = @intCast(b * 2 + 1) });
        const s = try g.add(.{ .sh = .{ x, w } });
        const a = try g.add(.{ .alt_a = .{ x, w } });
        const c = try g.add(.{ .alt_b = .{ x, w } });
        const l1 = try g.add(.{ .l = .{s} });
        const l2 = try g.add(.{ .l = .{a} });
        _ = try g.union_(l1, l2);
        const r1 = try g.add(.{ .r = .{s} });
        const r2 = try g.add(.{ .r = .{c} });
        _ = try g.union_(r1, r2);
        rts[b] = try g.add(.{ .j = .{ l1, r1 } });
    }
    _ = try g.rebuild();
    const cf = CF{};
    var res = try eg.extractTreewidthOptimalParallel(Op, NoAnalysis, CF, allocator, &g, &cf, &rts, pool, .{});
    defer res.deinit(allocator);
    try testing.expectApproxEqAbs(@as(f64, 52.0), res.cost, 1e-6);
}

test "OOM safety: zero leaks in G12 Parallel Treewidth Bag DP" {
    // 1. Exhaustive deterministic OOM sweep over ParallelPool + extractTreewidthOptimalParallel
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG12ParallelTreewidth, .{});

    // 2. Multi-threaded (4T) OOM injection sweep verifying zero leaks when worker threads hit OOM!
    const pool4 = try eg.parallel.ParallelPool.init(testing.allocator, 4);
    defer pool4.deinit();
    const Op = union(enum) {
        inp: u8,
        sh: [2]Id,
        alt_a: [2]Id,
        alt_b: [2]Id,
        l: [1]Id,
        r: [1]Id,
        j: [2]Id,
        pub fn children(self: *const @This()) []const Id {
            return switch (self.*) {
                .inp => &.{},
                .sh, .alt_a, .alt_b, .j => |*c| c,
                .l, .r => |*c| c,
            };
        }
        pub fn childrenMut(self: *@This()) []Id {
            return switch (self.*) {
                .inp => &.{},
                .sh, .alt_a, .alt_b, .j => |*c| c,
                .l, .r => |*c| c,
            };
        }
    };
    const CF = struct {
        pub const Cost = f64;
        pub fn nodeCost(_: *const @This(), n: *const Op) f64 {
            return switch (n.*) {
                .inp => 0.0,
                .sh => 6.0,
                .alt_a, .alt_b => 5.0,
                .l, .r => 2.0,
                .j => 3.0,
            };
        }
    };
    var g = EGraph(Op, NoAnalysis).init(testing.allocator);
    defer g.deinit();
    var rts: [4]Id = undefined;
    for (0..4) |b| {
        const x = try g.add(.{ .inp = @intCast(b * 2) });
        const w = try g.add(.{ .inp = @intCast(b * 2 + 1) });
        const s = try g.add(.{ .sh = .{ x, w } });
        const a = try g.add(.{ .alt_a = .{ x, w } });
        const c = try g.add(.{ .alt_b = .{ x, w } });
        const l1 = try g.add(.{ .l = .{s} });
        const l2 = try g.add(.{ .l = .{a} });
        _ = try g.union_(l1, l2);
        const r1 = try g.add(.{ .r = .{s} });
        const r2 = try g.add(.{ .r = .{c} });
        _ = try g.union_(r1, r2);
        rts[b] = try g.add(.{ .j = .{ l1, r1 } });
    }
    _ = try g.rebuild();
    const cf = CF{};

    var fail_idx: usize = 0;
    while (fail_idx < 256) : (fail_idx += 1) {
        var fa = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_idx });
        if (eg.extractTreewidthOptimalParallel(Op, NoAnalysis, CF, fa.allocator(), &g, &cf, &rts, pool4, .{})) |res_val| {
            var r = res_val;
            defer r.deinit(fa.allocator());
            try testing.expectApproxEqAbs(@as(f64, 52.0), r.cost, 1e-6);
            break;
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
        }
    }
}

test "G12 Extended C99 ABI: extract_optimal, extract_multi_budget (3D), extract_treewidth & verify_snapshot" {
    const c_abi = eg.c_abi;
    const h = c_abi.egraph_new() orelse return error.OutOfMemory;
    defer c_abi.egraph_free(h);

    // 4-stage pipeline with ops: 0=inp, 1=fast_smem, 2=fast_reg, 3=balanced, 4=lite
    var cur = c_abi.egraph_add_node(h, 0, 0, null, 0);
    for (0..4) |_| {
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

    const roots = [_]u32{cur};
    const op_costs = [_]f64{ 0.0, 10.0, 11.0, 16.0, 24.0 };
    const op_resources_3d = [_]f64{
        0.0, 0.0, 0.0, // op 0
        96.0, 64.0, 100.0, // op 1
        32.0, 120.0, 100.0, // op 2
        40.0, 80.0, 50.0, // op 3
        16.0, 48.0, 20.0, // op 4
    };

    // 1. `egraph_extract_optimal` (auto Treewidth DP -> BnB)
    var opt_res: c_abi.EGraphExtractResult = .{};
    try testing.expectEqual(c_abi.EGRAPH_OK, c_abi.egraph_extract_optimal(h, &roots, 1, &op_costs, op_costs.len, 10, &opt_res));
    defer c_abi.egraph_extract_result_free(&opt_res);
    try testing.expectEqual(@as(c_int, 1), opt_res.is_exact);
    try testing.expectApproxEqAbs(@as(f64, 40.0), opt_res.total_cost, 1e-6);

    // 2. `egraph_extract_treewidth`
    var tw_res: c_abi.EGraphTreewidthResult = .{};
    try testing.expectEqual(c_abi.EGRAPH_OK, c_abi.egraph_extract_treewidth(h, &roots, 1, &op_costs, op_costs.len, 10, &tw_res));
    defer c_abi.egraph_treewidth_result_free(&tw_res);
    try testing.expectEqual(@as(c_int, 1), tw_res.is_exact);
    try testing.expectApproxEqAbs(@as(f64, 40.0), tw_res.total_cost, 1e-6);
    try testing.expect(tw_res.treewidth <= 2);

    // 3. `egraph_extract_multi_budget` (3D [SMEM, Regs, Scratch] + per-node cap!)
    const max_total = [_]f64{ 227.0, 300.0, 260.0 };
    const max_node = [_]f64{ 96.0, 112.0, 100.0 };
    var mb_res: c_abi.EGraphMultiBudgetResult = .{};
    try testing.expectEqual(
        c_abi.EGRAPH_OK,
        c_abi.egraph_extract_multi_budget(h, &roots, 1, &op_costs, op_costs.len, &op_resources_3d, 3, &max_total, &max_node, &mb_res),
    );
    defer c_abi.egraph_multi_budget_result_free(&mb_res);
    try testing.expectEqual(@as(c_int, 1), mb_res.is_exact);
    try testing.expectEqual(@as(u8, 3), mb_res.num_dims);
    try testing.expectApproxEqAbs(@as(f64, 66.0), mb_res.total_cost, 1e-6);
    try testing.expect(mb_res.resources_used[0] <= 227.0 and mb_res.resources_used[1] <= 300.0 and mb_res.resources_used[2] <= 260.0);

    // Infeasible budget returns `EGRAPH_ERR_INFEASIBLE_BUDGET` (-3)!
    const impossible = [_]f64{ 500.0, 500.0, 70.0 };
    var bad_mb: c_abi.EGraphMultiBudgetResult = .{};
    try testing.expectEqual(
        c_abi.EGRAPH_ERR_INFEASIBLE_BUDGET,
        c_abi.egraph_extract_multi_budget(h, &roots, 1, &op_costs, op_costs.len, &op_resources_3d, 3, &impossible, null, &bad_mb),
    );

    // 4. `egraph_verify_snapshot` (valid EGRPH01 + valid EGRPH02 + tampered rejection!)
    var snap_ptr: ?[*]u8 = null;
    var snap_len: usize = 0;
    try testing.expectEqual(c_abi.EGRAPH_OK, c_abi.egraph_save_snapshot(h, &snap_ptr, &snap_len));
    defer c_abi.egraph_bytes_free(snap_ptr, snap_len);
    try testing.expectEqual(c_abi.EGRAPH_OK, c_abi.egraph_verify_snapshot(snap_ptr, snap_len));

    // Tamper 1 byte -> `EGRAPH_ERR_INVALID_SNAPSHOT` (-5)!
    snap_ptr.?[snap_len / 2] ^= 0xFF;
    try testing.expectEqual(c_abi.EGRAPH_ERR_INVALID_SNAPSHOT, c_abi.egraph_verify_snapshot(snap_ptr, snap_len));

    // Also accepts valid `EGRPH02` Slotted snapshot!
    var seg = eg.SlottedEGraph.init(testing.allocator);
    defer seg.deinit();
    var sn = try seg.add(.{ .op = 1, .direct_slots = &.{eg.Slot.fromIndex(1)} });
    defer sn.deinit(testing.allocator);
    const sbytes = try eg.saveSlottedSnapshot(testing.allocator, &seg);
    defer testing.allocator.free(sbytes);
    try testing.expectEqual(c_abi.EGRAPH_OK, c_abi.egraph_verify_snapshot(sbytes.ptr, sbytes.len));
}

fn oomScenarioG12ExtendedCAbi(allocator: Allocator) !void {
    const c_abi = eg.c_abi;
    const h = try c_abi.createHandle(allocator);
    defer c_abi.destroyHandle(h);

    const x = try h.egraph.add(eg.dsl.DynNode.makeInt(0));
    const a = try h.egraph.add(eg.dsl.DynNode.makeCtor(1, &.{x}));
    const b = try h.egraph.add(eg.dsl.DynNode.makeCtor(2, &.{x}));
    _ = try h.egraph.union_(a, b);
    _ = try h.egraph.rebuild();

    const rts = [_]u32{@intFromEnum(a)};
    const costs = [_]f64{ 0.0, 10.0, 18.0 };
    const res2d = [_]f64{ 0.0, 0.0, 64.0, 96.0, 16.0, 32.0 };
    const cap = [_]f64{ 32.0, 64.0 };

    var opt = try c_abi.extractOptimalWithAllocator(allocator, h, &rts, &costs, 10);
    defer c_abi.freeExtractResultWithAllocator(allocator, &opt);
    try testing.expectApproxEqAbs(@as(f64, 10.0), opt.total_cost, 1e-6);

    var tw = try c_abi.extractTreewidthWithAllocator(allocator, h, &rts, &costs, 10);
    defer c_abi.freeTreewidthResultWithAllocator(allocator, &tw);
    try testing.expectApproxEqAbs(@as(f64, 10.0), tw.total_cost, 1e-6);

    var mb = try c_abi.extractMultiBudgetWithAllocator(allocator, h, &rts, &costs, &res2d, 2, &cap, null);
    defer c_abi.freeMultiBudgetResultWithAllocator(allocator, &mb);
    try testing.expectApproxEqAbs(@as(f64, 18.0), mb.total_cost, 1e-6);
}

test "OOM safety: zero leaks in G12 Extended C-ABI (extract_optimal, multi_budget, treewidth)" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG12ExtendedCAbi, .{});
}

// ============================================================================
// G13 Tests: Cost-Guided Beam-Pruned GuidedRunner, Incremental O(delta) Slotted
//            Rebuild + Beta/Eta/Kronecker, & CLI extract-treewidth/budget/EGRPH02!
// ============================================================================

test "G13 Cost-Guided GuidedRunner: 5x-20x smaller E-Graph on AC/Distributive blowup with exact optimal cost" {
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

    // Rules: simplifying (+10) vs AC/distributivity blowup (-5)!
    var pb_add0_l = PB.init(testing.allocator);
    defer pb_add0_l.deinit();
    {
        const x = try pb_add0_l.variable(0);
        const z = try pb_add0_l.node(.{ .num = 0 });
        _ = try pb_add0_l.node(.{ .add = .{ x, z } });
    }
    var p_add0_l = try pb_add0_l.buildOwned();
    defer p_add0_l.deinit(testing.allocator);

    var pb_x = PB.init(testing.allocator);
    defer pb_x.deinit();
    _ = try pb_x.variable(0);
    var p_x = try pb_x.buildOwned();
    defer p_x.deinit(testing.allocator);

    var pb_mul0_l = PB.init(testing.allocator);
    defer pb_mul0_l.deinit();
    {
        const x = try pb_mul0_l.variable(0);
        const z = try pb_mul0_l.node(.{ .num = 0 });
        _ = try pb_mul0_l.node(.{ .mul = .{ x, z } });
    }
    var p_mul0_l = try pb_mul0_l.buildOwned();
    defer p_mul0_l.deinit(testing.allocator);

    var pb_z = PB.init(testing.allocator);
    defer pb_z.deinit();
    _ = try pb_z.node(.{ .num = 0 });
    var p_z = try pb_z.buildOwned();
    defer p_z.deinit(testing.allocator);

    var pb_mul1_l = PB.init(testing.allocator);
    defer pb_mul1_l.deinit();
    {
        const x = try pb_mul1_l.variable(0);
        const o = try pb_mul1_l.node(.{ .num = 1 });
        _ = try pb_mul1_l.node(.{ .mul = .{ x, o } });
    }
    var p_mul1_l = try pb_mul1_l.buildOwned();
    defer p_mul1_l.deinit(testing.allocator);

    // Commutativity: add(a, b) -> add(b, a)
    var pb_ca_l = PB.init(testing.allocator);
    defer pb_ca_l.deinit();
    {
        const a = try pb_ca_l.variable(0);
        const b = try pb_ca_l.variable(1);
        _ = try pb_ca_l.node(.{ .add = .{ a, b } });
    }
    var p_ca_l = try pb_ca_l.buildOwned();
    defer p_ca_l.deinit(testing.allocator);

    var pb_ca_r = PB.init(testing.allocator);
    defer pb_ca_r.deinit();
    {
        const a = try pb_ca_r.variable(0);
        const b = try pb_ca_r.variable(1);
        _ = try pb_ca_r.node(.{ .add = .{ b, a } });
    }
    var p_ca_r = try pb_ca_r.buildOwned();
    defer p_ca_r.deinit(testing.allocator);

    // Associativity: add(add(a, b), c) -> add(a, add(b, c))
    var pb_aa_l = PB.init(testing.allocator);
    defer pb_aa_l.deinit();
    {
        const a = try pb_aa_l.variable(0);
        const b = try pb_aa_l.variable(1);
        const c = try pb_aa_l.variable(2);
        const ab = try pb_aa_l.node(.{ .add = .{ a, b } });
        _ = try pb_aa_l.node(.{ .add = .{ ab, c } });
    }
    var p_aa_l = try pb_aa_l.buildOwned();
    defer p_aa_l.deinit(testing.allocator);

    var pb_aa_r = PB.init(testing.allocator);
    defer pb_aa_r.deinit();
    {
        const a = try pb_aa_r.variable(0);
        const b = try pb_aa_r.variable(1);
        const c = try pb_aa_r.variable(2);
        const bc = try pb_aa_r.node(.{ .add = .{ b, c } });
        _ = try pb_aa_r.node(.{ .add = .{ a, bc } });
    }
    var p_aa_r = try pb_aa_r.buildOwned();
    defer p_aa_r.deinit(testing.allocator);

    // Distributivity: mul(a, add(b, c)) -> add(mul(a, b), mul(a, c))
    var pb_d_l = PB.init(testing.allocator);
    defer pb_d_l.deinit();
    {
        const a = try pb_d_l.variable(0);
        const b = try pb_d_l.variable(1);
        const c = try pb_d_l.variable(2);
        const bc = try pb_d_l.node(.{ .add = .{ b, c } });
        _ = try pb_d_l.node(.{ .mul = .{ a, bc } });
    }
    var p_d_l = try pb_d_l.buildOwned();
    defer p_d_l.deinit(testing.allocator);

    var pb_d_r = PB.init(testing.allocator);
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
    defer p_d_r.deinit(testing.allocator);

    const rules = [_]RW{
        RW.init("add-zero", p_add0_l.asPattern(), p_x.asPattern()),
        RW.init("mul-zero", p_mul0_l.asPattern(), p_z.asPattern()),
        RW.init("mul-one", p_mul1_l.asPattern(), p_x.asPattern()),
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

    const buildExpr = struct {
        fn f(g: *EGraph(AlgOp, NoAnalysis)) !Id {
            const z = try g.add(.{ .num = 0 });
            const one = try g.add(.{ .num = 1 });
            var terms: [6]Id = undefined;
            for (0..6) |i| {
                const s = try g.add(.{ .sym = @intCast(i) });
                const s_one = try g.add(.{ .mul = .{ s, one } });
                terms[i] = try g.add(.{ .add = .{ s_one, z } });
            }
            // Big dead zero-multiplied distributed product: ((t0 + t1) + (t2 + t3)) * 0 + (t4 + t5)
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

    // 1. Classic unguided Runner (blows up under AC + distributivity!)
    var g_unguided = EGraph(AlgOp, NoAnalysis).init(testing.allocator);
    defer g_unguided.deinit();
    const root_u = try buildExpr(&g_unguided);
    var rep_u = try Runner(AlgOp, NoAnalysis).init(.{
        .iter_limit = 6,
        .node_limit = 10_000,
        .scheduler = .simple,
    }).run(&g_unguided, &rules);
    defer rep_u.deinit(testing.allocator);

    var te_u = try TreeExtractor(AlgOp, NoAnalysis, AstSize(AlgOp)).init(testing.allocator, &g_unguided, &cf);
    defer te_u.deinit();
    var ex_u = try te_u.extractBest(root_u);
    defer ex_u.deinit(testing.allocator);

    // 2. Cost-Guided Beam-Pruned GuidedRunner!
    var g_guided = EGraph(AlgOp, NoAnalysis).init(testing.allocator);
    defer g_guided.deinit();
    const root_g = try buildExpr(&g_guided);
    const rep_g = try eg.GuidedRunner(AlgOp, NoAnalysis, AstSize(AlgOp)).init(&cf, .{
        .iter_limit = 6,
        .node_limit = 10_000,
        .beam_width = 12,
        .keep_top_k_per_class = 2,
        .prune_cost_factor = 1.5,
        .preserve_roots = &.{root_g},
    }).run(&g_guided, &rules, &budgets);

    var te_g = try TreeExtractor(AlgOp, NoAnalysis, AstSize(AlgOp)).init(testing.allocator, &g_guided, &cf);
    defer te_g.deinit();
    var ex_g = try te_g.extractBest(root_g);
    defer ex_g.deinit(testing.allocator);

    // Exact same optimal cost (`add(sym4, sym5)` = cost 3), with >= 5x fewer E-Graph nodes!
    try testing.expectEqual(@as(usize, 3), ex_u.cost);
    try testing.expectEqual(ex_u.cost, ex_g.cost);
    try testing.expect(rep_g.final_nodes * 5 <= rep_u.egraph_nodes);
    try testing.expect(rep_g.nodes_pruned > 0);
}

fn oomScenarioG13GuidedRunner(allocator: Allocator) !void {
    const Op = union(enum) {
        num: i64,
        sym: u8,
        add: [2]Id,
        pub fn children(self: *const @This()) []const Id {
            return switch (self.*) {
                .num, .sym => &.{},
                .add => |*c| c,
            };
        }
        pub fn childrenMut(self: *@This()) []Id {
            return switch (self.*) {
                .num, .sym => &.{},
                .add => |*c| c,
            };
        }
    };
    const PB = PatternBuilder(Op);
    const RW = Rewrite(Op, NoAnalysis);

    var pb_l = PB.init(allocator);
    defer pb_l.deinit();
    const x = try pb_l.variable(0);
    const z = try pb_l.node(.{ .num = 0 });
    _ = try pb_l.node(.{ .add = .{ x, z } });
    var pl = try pb_l.buildOwned();
    defer pl.deinit(allocator);

    var pb_r = PB.init(allocator);
    defer pb_r.deinit();
    _ = try pb_r.variable(0);
    var pr = try pb_r.buildOwned();
    defer pr.deinit(allocator);

    const rules = [_]RW{RW.init("add0", pl.asPattern(), pr.asPattern())};
    var g = EGraph(Op, NoAnalysis).init(allocator);
    defer g.deinit();
    const a = try g.add(.{ .sym = 1 });
    const zero = try g.add(.{ .num = 0 });
    const t1 = try g.add(.{ .add = .{ a, zero } });
    const root = try g.add(.{ .add = .{ t1, zero } });
    _ = try g.rebuild();

    const cf = AstSize(Op){};
    const rep = try eg.GuidedRunner(Op, NoAnalysis, AstSize(Op)).init(&cf, .{
        .iter_limit = 4,
        .beam_width = 8,
        .keep_top_k_per_class = 1,
        .prune_cost_factor = 1.25,
        .preserve_roots = &.{root},
    }).run(&g, &rules, &.{.{ .priority = 5, .max_matches_per_iter = 8 }});
    try testing.expect(rep.final_nodes > 0);
}

test "OOM safety: zero leaks in G13 GuidedRunner beam saturation & subsumeClassNodes" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG13GuidedRunner, .{});
}

test "G13 Incremental SlottedEGraph O(delta) rebuild & subst/betaReduce/etaReduce/contractKroneckerStep" {
    const SlottedEGraph = eg.SlottedEGraph;
    const Slot = eg.Slot;

    const op_var: u32 = 1;
    const op_lam: u32 = 2;
    const op_app: u32 = 3;
    const op_tensor: u32 = 10;
    const op_delta: u32 = 11;
    const op_mul: u32 = 12;
    const op_sum: u32 = 13;

    var seg = SlottedEGraph.init(testing.allocator);
    defer seg.deinit();

    // Populate 256 independent Kronecker-delta Einsum terms: `sum_i (delta(i, j) * A_k[i, m])`
    var last_sum: eg.AppliedId = undefined;
    var last_expected: eg.AppliedId = undefined;
    for (0..256) |k| {
        const si = Slot.fromIndex(@intCast(1000 + k * 3));
        const sj = Slot.fromIndex(@intCast(1001 + k * 3));
        const sm = Slot.fromIndex(@intCast(1002 + k * 3));
        var d_ij = try seg.add(.{ .op = op_delta, .direct_slots = &.{ si, sj } });
        defer d_ij.deinit(testing.allocator);
        var a_im = try seg.add(.{ .op = op_tensor, .payload = @intCast(k), .direct_slots = &.{ si, sm } });
        defer a_im.deinit(testing.allocator);
        var prod = try seg.add(.{ .op = op_mul, .children = &.{ d_ij, a_im } });
        defer prod.deinit(testing.allocator);
        var s_term = try seg.add(.{ .op = op_sum, .binders = &.{si}, .children = &.{prod} });
        if (k == 255) {
            last_sum = s_term;
            last_expected = try seg.add(.{ .op = op_tensor, .payload = @intCast(k), .direct_slots = &.{ sj, sm } });
        } else {
            s_term.deinit(testing.allocator);
        }
    }
    defer last_sum.deinit(testing.allocator);
    defer last_expected.deinit(testing.allocator);

    // Measure incremental O(delta) rebuild on a SINGLE local merge inside a 256-binder graph!
    const before_touched = seg.rebuild_classes_touched;
    const x_s = Slot.fromIndex(50);
    const y_s = Slot.fromIndex(51);
    var v1 = try seg.add(.{ .op = 99, .payload = 1, .direct_slots = &.{x_s} });
    defer v1.deinit(testing.allocator);
    var v2 = try seg.add(.{ .op = 99, .payload = 2, .direct_slots = &.{x_s} });
    defer v2.deinit(testing.allocator);
    _ = try seg.unionApplied(v1, v2);
    _ = try seg.rebuild();
    const touched_delta = seg.rebuild_classes_touched - before_touched;
    // O(delta): touches ONLY the 1 merged class instead of all ~1000 classes!
    try testing.expect(touched_delta <= 4);

    // Kronecker-delta contraction collapses all 256 `sum_i (delta(i, j) * A[i, m]) == A[j, m]`!
    const k_merges = try seg.contractKroneckerStep(op_sum, op_mul, op_delta);
    try testing.expect(k_merges >= 256);
    try testing.expect(try seg.areEquiv(last_sum, last_expected));

    // Higher-order beta + eta normalization: `app(lam(x, lam(y, app(var(x), var(y)))), f) == f`!
    const f_slot = Slot.fromIndex(70);
    var vf = try seg.add(.{ .op = op_var, .direct_slots = &.{f_slot} });
    defer vf.deinit(testing.allocator);
    var vx = try seg.add(.{ .op = op_var, .direct_slots = &.{x_s} });
    defer vx.deinit(testing.allocator);
    var vy = try seg.add(.{ .op = op_var, .direct_slots = &.{y_s} });
    defer vy.deinit(testing.allocator);
    var app_xy = try seg.add(.{ .op = op_app, .children = &.{ vx, vy } });
    defer app_xy.deinit(testing.allocator);
    var lam_y = try seg.add(.{ .op = op_lam, .binders = &.{y_s}, .children = &.{app_xy} });
    defer lam_y.deinit(testing.allocator);
    var lam_x = try seg.add(.{ .op = op_lam, .binders = &.{x_s}, .children = &.{lam_y} });
    defer lam_x.deinit(testing.allocator);
    var redex = try seg.add(.{ .op = op_app, .children = &.{ lam_x, vf } });
    defer redex.deinit(testing.allocator);

    const be_merges = try seg.betaEtaSaturate(op_var, op_lam, op_app, 8);
    try testing.expect(be_merges >= 2);
    try testing.expect(try seg.areEquiv(redex, vf));

    // Direct `subst` alias check!
    var sub_res = try seg.subst(vx, x_s, vf, op_var);
    defer sub_res.deinit(testing.allocator);
    try testing.expect(try seg.areEquiv(sub_res, vf));
}

fn oomScenarioG13SlottedHigherOrder(allocator: Allocator) !void {
    var seg = eg.SlottedEGraph.init(allocator);
    defer seg.deinit();
    const s_i = eg.Slot.fromIndex(10);
    const s_j = eg.Slot.fromIndex(11);
    const s_k = eg.Slot.fromIndex(12);

    var d = try seg.add(.{ .op = 11, .direct_slots = &.{ s_i, s_j } });
    defer d.deinit(allocator);
    var a = try seg.add(.{ .op = 10, .direct_slots = &.{ s_i, s_k } });
    defer a.deinit(allocator);
    var m = try seg.add(.{ .op = 12, .children = &.{ d, a } });
    defer m.deinit(allocator);
    var s = try seg.add(.{ .op = 13, .binders = &.{s_i}, .children = &.{m} });
    defer s.deinit(allocator);
    _ = try seg.contractKroneckerStep(13, 12, 11);

    var vx = try seg.add(.{ .op = 1, .direct_slots = &.{s_i} });
    defer vx.deinit(allocator);
    var vf = try seg.add(.{ .op = 1, .direct_slots = &.{s_j} });
    defer vf.deinit(allocator);
    var app_fx = try seg.add(.{ .op = 3, .children = &.{ vf, vx } });
    defer app_fx.deinit(allocator);
    var lam = try seg.add(.{ .op = 2, .binders = &.{s_i}, .children = &.{app_fx} });
    defer lam.deinit(allocator);
    _ = try seg.betaEtaSaturate(1, 2, 3, 4);
    var binders: [32]eg.Slot = undefined;
    for (&binders, 0..) |*binder, i| binder.* = eg.Slot.fromIndex(2000 + i);
    var tensor = try seg.add(.{ .op = 99, .direct_slots = &binders });
    defer tensor.deinit(allocator);
    var bound = try seg.add(.{ .op = 98, .binders = &binders, .children = &.{tensor} });
    defer bound.deinit(allocator);
    _ = try seg.rebuildAll();
}

test "OOM safety: zero leaks in G13 Incremental SlottedEGraph & betaEtaSaturate/contractKroneckerStep" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG13SlottedHigherOrder, .{});
}

test "G13 CLI DSL multi-pass extract-treewidth, extract-budget & EGRPH02 slotted snapshots" {
    var sess = eg.dsl.DslSession.init(testing.allocator);
    defer sess.deinit();

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(testing.allocator);

    const script =
        \\(datatype K (FastSmem K) (Balanced K) (Lite K))
        \\(set-cost FastSmem 10)
        \\(set-cost Balanced 16)
        \\(set-cost Lite 24)
        \\(set-resource FastSmem 0 96)
        \\(set-resource FastSmem 1 64)
        \\(set-resource Balanced 0 40)
        \\(set-resource Balanced 1 80)
        \\(set-resource Lite 0 16)
        \\(set-resource Lite 1 48)
        \\(let s1 (FastSmem x))
        \\(union s1 (Balanced x))
        \\(union s1 (Lite x))
        \\(let s2 (FastSmem s1))
        \\(union s2 (Balanced s1))
        \\(union s2 (Lite s1))
        \\(extract-treewidth s2 8)
        \\(extract-budget s2 (150 150))
        \\(slotted-add a1 1 () (i j) ())
        \\(slotted-add b1 2 () (j k) ())
        \\(slotted-add m1 3 () () (a1 b1))
        \\(slotted-add e1 4 (i j) () (m1))
        \\(slotted-add a2 1 () (p q) ())
        \\(slotted-add b2 2 () (q k) ())
        \\(slotted-add m2 3 () () (a2 b2))
        \\(slotted-add e2 4 (p q) () (m2))
        \\(slotted-check-equiv e1 e2)
        \\(save-snapshot "slotted.egsnap" :slotted)
        \\(verify-snapshot "slotted.egsnap")
        \\(load-snapshot "slotted.egsnap")
        \\(slotted-check-equiv e1 e2)
    ;
    try sess.evalSource(script, &out);

    // Line 1 (extract-treewidth): unconstrained min cost = `(FastSmem (FastSmem x))` (cost 20)
    // Line 2 (extract-budget [150 SMEM, 150 Regs]): 2x FastSmem=192>150, so 1 FastSmem + 1 Balanced = 136 SMEM, 144 Regs (cost 26)!
    // Line 3 (verify-snapshot): `ok EGRPH02`
    try testing.expect(std.mem.indexOf(u8, out.items, "(FastSmem (FastSmem x))\n") != null);
    try testing.expect(std.mem.indexOf(u8, out.items, "ok EGRPH02\n") != null);
    try testing.expect(std.mem.indexOf(u8, out.items, "(FastSmem (Balanced x))\n") != null or
        std.mem.indexOf(u8, out.items, "(Balanced (FastSmem x))\n") != null);

    // Infeasible budget returns `error.InfeasibleBudget` cleanly!
    try testing.expectError(error.InfeasibleBudget, sess.evalSource("(extract-budget s2 (10 10))", &out));
}

fn oomScenarioG13CliDsl(allocator: Allocator) !void {
    var sess = eg.dsl.DslSession.init(allocator);
    defer sess.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    const script =
        \\(datatype K (Fast K) (Lite K))
        \\(set-cost Fast 10)
        \\(set-cost Lite 20)
        \\(set-resource Fast 0 80)
        \\(set-resource Lite 0 20)
        \\(let r (Fast x))
        \\(union r (Lite x))
        \\(extract-treewidth (roots r r) 6)
        \\(extract-budget (roots r r) (40))
        \\(slotted-add a 1 () (i j) ())
        \\(slotted-add b 1 () (j i) ())
        \\(slotted-union a b)
        \\(save-snapshot "s.egsnap" :slotted)
        \\(verify-snapshot "s.egsnap")
        \\(load-snapshot "s.egsnap")
    ;
    try sess.evalSource(script, &out);
}

test "OOM safety: zero leaks in G13 CLI DSL extract-treewidth, extract-budget & EGRPH02 snapshots" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG13CliDsl, .{});
}

// G13 regressions: bounded scheduling must make progress and remain safe on deep,
// reordered classes, while incremental slotted repair agrees with a full audit.
test "G13 GuidedRunner budgets count productive matches and preserve deep tree incumbents" {
    const Op = union(enum) {
        leaf: u16,
        wrap: [1]Id,
        pub fn children(self: *const @This()) []const Id {
            return switch (self.*) {
                .leaf => &.{},
                .wrap => |*c| c,
            };
        }
        pub fn childrenMut(self: *@This()) []Id {
            return switch (self.*) {
                .leaf => &.{},
                .wrap => |*c| c,
            };
        }
    };
    var lhs_b = PatternBuilder(Op).init(testing.allocator);
    defer lhs_b.deinit();
    const x = try lhs_b.variable(0);
    _ = try lhs_b.node(.{ .wrap = .{x} });
    var lhs = try lhs_b.buildOwned();
    defer lhs.deinit(testing.allocator);
    var rhs_b = PatternBuilder(Op).init(testing.allocator);
    defer rhs_b.deinit();
    _ = try rhs_b.variable(0);
    var rhs = try rhs_b.buildOwned();
    defer rhs.deinit(testing.allocator);
    const rw = Rewrite(Op, NoAnalysis).init("unwrap", lhs.asPattern(), rhs.asPattern());

    var g = EGraph(Op, NoAnalysis).init(testing.allocator);
    defer g.deinit();
    const a = try g.add(.{ .leaf = 0 });
    const b = try g.add(.{ .leaf = 1 });
    const wa = try g.add(.{ .wrap = .{a} });
    const wb = try g.add(.{ .wrap = .{b} });
    _ = try g.union_(a, wa); // lowest-cost match is already a no-op
    _ = try g.rebuild();
    const cf = AstSize(Op){};
    _ = try eg.GuidedRunner(Op, NoAnalysis, AstSize(Op)).init(&cf, .{
        .iter_limit = 3,
        .beam_width = 0,
        .prune_cost_factor = 0,
    }).run(&g, &.{rw}, &.{.{ .max_matches_per_iter = 1 }});
    try testing.expectEqual(g.find(b), g.find(wb));

    // Dense slots are deliberately ordered root-before-child. A 64-sweep cap would
    // incorrectly discard the 97-cost chain in favor of the 98-cost leaf.
    const DeepCost = struct {
        pub const Cost = f64;
        pub fn nodeCost(_: *const @This(), node: *const Op) f64 {
            return switch (node.*) {
                .leaf => |v| if (v >= 1000) std.math.inf(f64) else @floatFromInt(v),
                .wrap => 1.0,
            };
        }
    };
    var deep = EGraph(Op, NoAnalysis).init(testing.allocator);
    defer deep.deinit();
    var placeholders: [96]Id = undefined;
    for (&placeholders, 0..) |*id, i| id.* = try deep.add(.{ .leaf = @intCast(1000 + i) });
    var child = try deep.add(.{ .leaf = 1 });
    var i: usize = placeholders.len;
    while (i > 0) {
        i -= 1;
        const wrapped = try deep.add(.{ .wrap = .{child} });
        _ = try deep.union_(placeholders[i], wrapped);
        child = placeholders[i];
    }
    const expensive = try deep.add(.{ .leaf = 98 });
    _ = try deep.union_(placeholders[0], expensive);
    _ = try deep.rebuild();
    const no_op = Rewrite(Op, NoAnalysis).init("identity", rhs.asPattern(), rhs.asPattern());
    const dc = DeepCost{};
    _ = try eg.GuidedRunner(Op, NoAnalysis, DeepCost).init(&dc, .{
        .iter_limit = 1,
        .beam_width = 1,
        .preserve_roots = &.{placeholders[0]},
        .keep_top_k_per_class = 1,
        .prune_cost_factor = 1.0,
    }).run(&deep, &.{no_op}, &.{});
    var te = try TreeExtractor(Op, NoAnalysis, DeepCost).init(testing.allocator, &deep, &dc);
    defer te.deinit();
    try testing.expectEqual(@as(f64, 97.0), te.bestCost(placeholders[0]).?);
}

test "G13 Slotted incremental parent cone agrees with full rebuild and preserves 32 binders" {
    var seg = eg.SlottedEGraph.init(testing.allocator);
    defer seg.deinit();
    const slot = eg.Slot.fromIndex(1000);
    var left = try seg.add(.{ .op = 1, .payload = 1, .direct_slots = &.{slot} });
    defer left.deinit(testing.allocator);
    var right = try seg.add(.{ .op = 1, .payload = 2, .direct_slots = &.{slot} });
    defer right.deinit(testing.allocator);
    try testing.expect(@intFromEnum(seg.freshSlot()) > @intFromEnum(slot));
    var lchain: [8]eg.AppliedId = undefined;
    var rchain: [8]eg.AppliedId = undefined;
    var done: usize = 0;
    defer {
        for (lchain[0..done]) |*app| app.deinit(testing.allocator);
        for (rchain[0..done]) |*app| app.deinit(testing.allocator);
    }
    for (0..lchain.len) |level| {
        lchain[level] = try seg.add(.{ .op = 2, .children = &.{if (level == 0) left else lchain[level - 1]} });
        rchain[level] = try seg.add(.{ .op = 2, .children = &.{if (level == 0) right else rchain[level - 1]} });
        done += 1;
    }
    _ = try seg.unionApplied(left, right);
    _ = try seg.rebuild();
    for (lchain, rchain) |a, b| try testing.expect(try seg.areEquiv(a, b));
    const before = seg.nodeCount();
    _ = try seg.rebuildAll();
    try testing.expectEqual(before, seg.nodeCount());
    try testing.expectEqual(seg.nodeCount(), seg.hashcons.count());

    var binders: [32]eg.Slot = undefined;
    for (&binders, 0..) |*binder, bi| binder.* = eg.Slot.fromIndex(2000 + bi);
    var tensor = try seg.add(.{ .op = 3, .direct_slots = &binders });
    defer tensor.deinit(testing.allocator);
    var bound = try seg.add(.{ .op = 4, .binders = &binders, .children = &.{tensor} });
    defer bound.deinit(testing.allocator);
    _ = try seg.rebuildAll();
    try testing.expectEqual(@as(u16, 32), seg.classes.items[bound.id.index()].nodes.items[0].num_binders);
}

test "G13 CLI multi-root exact extraction validates numeric input and stale slotted bindings" {
    var sess = eg.dsl.DslSession.init(testing.allocator);
    defer sess.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(testing.allocator);
    try sess.evalSource(
        \\(datatype K (Fast K) (Lite K))
        \\(set-cost Fast 10) (set-cost Lite 20)
        \\(set-resource Fast 0 80) (set-resource Lite 0 20)
        \\(let r (Fast x)) (union r (Lite x))
        \\(extract-treewidth (roots r r))
        \\(extract-multi-budget (roots r r) (25))
        \\(slotted-add a 1 () (1) ())
        \\(save-snapshot "old.egsnap" :slotted)
        \\(slotted-add later 2 () (2) ())
        \\(load-snapshot "old.egsnap")
    , &out);
    try testing.expectEqualStrings("(Fast x)\n(Fast x)\n(Lite x)\n(Lite x)\n", out.items);
    try testing.expectError(error.UnknownSymbol, sess.evalSource("(slotted-check-equiv a later)", &out));
    for ([_][]const u8{
        "(set-cost Fast nan)",
        "(set-resource Fast 0 -1)",
        "(extract-budget r (nan))",
        "(slotted-add bad 1 () (-1) ())",
        "(slotted-add bad 4294967296 () () ())",
    }) |source| try testing.expectError(error.SyntaxError, sess.evalSource(source, &out));
}

fn oomScenarioG13SnapshotIoError(allocator: Allocator) !void {
    const Hooks = struct {
        fn writeFail(_: ?*anyopaque, _: []const u8, _: []const u8) anyerror!void {
            return error.FileNotFound;
        }
        fn readFail(_: ?*anyopaque, _: Allocator, _: []const u8) anyerror![]u8 {
            return error.FileNotFound;
        }
        fn expectIoFailure(sess: *eg.dsl.DslSession, source: []const u8, out: *std.ArrayList(u8)) !void {
            sess.evalSource(source, out) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.SnapshotIoError => return,
                else => return error.TestUnexpectedResult,
            };
            return error.TestUnexpectedResult;
        }
    };
    var sess = eg.dsl.DslSession.initWithFileHooks(allocator, .{
        .writeFile = Hooks.writeFail,
        .readFile = Hooks.readFail,
    });
    defer sess.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    try sess.evalSource(
        \\(slotted-add a 1 () (i j) ())
        \\(slotted-add b 2 () (j k) ())
        \\(slotted-add m 3 () () (a b))
        \\(slotted-add e 4 (i j) () (m))
    , &out);
    try Hooks.expectIoFailure(&sess, "(save-snapshot \"/missing/out.egsnap\" :slotted)", &out);
    try Hooks.expectIoFailure(&sess, "(load-slotted-snapshot \"/missing/in.egsnap\")", &out);
}

test "OOM safety: G13 EGRPH02 CLI SnapshotIoError cleanup" {
    try testing.checkAllAllocationFailures(testing.allocator, oomScenarioG13SnapshotIoError, .{});
}

test "G13 Slotted union stages symmetry and UF updates atomically across OOM retries" {
    var failures: usize = 0;
    var completed = false;
    for (0..128) |fail_at| {
        var fa = testing.FailingAllocator.init(testing.allocator, .{});
        const allocator = fa.allocator();
        var seg = eg.SlottedEGraph.init(allocator);
        defer seg.deinit();
        const x = eg.Slot.fromIndex(10);
        const y = eg.Slot.fromIndex(11);
        var keep = try seg.add(.{ .op = 1, .payload = 1, .direct_slots = &.{ x, y } });
        defer keep.deinit(allocator);
        var drop = try seg.add(.{ .op = 1, .payload = 2, .direct_slots = &.{ x, y } });
        defer drop.deinit(allocator);
        var swapped = try seg.add(.{ .op = 1, .payload = 2, .direct_slots = &.{ y, x } });
        defer swapped.deinit(allocator);
        _ = try seg.unionApplied(drop, swapped);
        _ = try seg.rebuild();
        const before = seg.stats();
        try testing.expectEqual(@as(usize, 3), before.total_symmetry_elements);
        fa.fail_index = fa.alloc_index + fail_at;
        if (seg.unionApplied(keep, drop)) |_| {
            completed = true;
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            failures += 1;
            // Failed preparation must not publish a parent or a conjugated symmetry.
            try testing.expectEqual(before.live_classes, seg.liveClassCount());
            try testing.expectEqual(before.total_symmetry_elements, seg.stats().total_symmetry_elements);
            try testing.expectEqual(keep.id, seg.uf.items[keep.id.index()].parent);
            try testing.expectEqual(drop.id, seg.uf.items[drop.id.index()].parent);
            fa.fail_index = std.math.maxInt(usize);
            _ = try seg.rebuild();
            try testing.expectEqual(before.total_symmetry_elements, seg.stats().total_symmetry_elements);
            _ = try seg.unionApplied(keep, drop);
        }
        fa.fail_index = std.math.maxInt(usize);
        _ = try seg.rebuild();
        try testing.expect(try seg.areEquiv(keep, drop));
        try testing.expect(try seg.areEquiv(keep, swapped));
        if (completed) break;
    }
    try testing.expect(completed and failures > 0);

    // A merged class can contain duplicate canonical nodes before repair. Borrowed
    // memo aliases must all be removed before any detached key is freed.
    var alias_seg = eg.SlottedEGraph.init(testing.allocator);
    defer alias_seg.deinit();
    const slot = eg.Slot.fromIndex(10);
    const other_slot = eg.Slot.fromIndex(11);
    var alias_keep = try alias_seg.add(.{ .op = 1, .payload = 1, .direct_slots = &.{ slot, other_slot } });
    defer alias_keep.deinit(testing.allocator);
    var alias_drop = try alias_seg.add(.{ .op = 1, .payload = 2, .direct_slots = &.{ slot, other_slot } });
    defer alias_drop.deinit(testing.allocator);
    // Force a nonidentity frame; identity-frame keys are reparented in place.
    std.mem.swap(eg.Slot, &alias_drop.slots.pairs[0].val, &alias_drop.slots.pairs[1].val);
    var duplicate = try alias_seg.classes.items[alias_drop.id.index()].nodes.items[0].clone(testing.allocator);
    defer duplicate.deinit(testing.allocator);
    try alias_seg.classes.items[alias_drop.id.index()].nodes.append(testing.allocator, duplicate);
    duplicate = .{ .op = 0 };
    try alias_seg.rebuildHashconsFromClasses();
    try testing.expectEqual(@as(usize, 3), alias_seg.nodeCount());
    _ = try alias_seg.unionApplied(alias_keep, alias_drop);
    try testing.expectEqual(@as(usize, 2), alias_seg.memo_aliases.items.len + @intFromBool(alias_seg.memo_alias_inline != null));
    _ = try alias_seg.rebuild();
    try testing.expectEqual(@as(usize, 0), alias_seg.memo_aliases.items.len);
    try testing.expect(alias_seg.memo_alias_inline == null);
    try testing.expectEqual(@as(usize, 2), alias_seg.nodeCount());
    try testing.expectEqual(alias_seg.stats().total_nodes, alias_seg.nodeCount());
    try testing.expect(try alias_seg.areEquiv(alias_keep, alias_drop));
}

const PeakSmallCost = struct {
    pub const Cost = f64;
    pub fn nodeCost(_: *const @This(), node: *const Math) f64 {
        return switch (node.*) {
            .sym => 1,
            .add => 1,
            .mul => 2,
            else => 0,
        };
    }
    pub fn outputBytes(_: *const @This(), node: *const Math) u64 {
        return switch (node.*) {
            .sym => 80,
            .add => 64,
            .mul => 16,
            else => 0,
        };
    }
};

fn peakSmallGraph(allocator: Allocator) !struct { graph: EGraph(Math, NoAnalysis), root: Id } {
    var graph = EGraph(Math, NoAnalysis).init(allocator);
    errdefer graph.deinit();
    const a = try graph.add(.{ .sym = 1 });
    const b = try graph.add(.{ .sym = 2 });
    const root = try graph.add(.{ .add = .{ a, b } });
    const compact = try graph.add(.{ .mul = .{ a, b } });
    _ = try graph.union_(root, compact);
    _ = try graph.rebuild();
    return .{ .graph = graph, .root = root };
}

test "G14 peak-live-memory extraction chooses latency subject to actual liveness" {
    var fixture = try peakSmallGraph(testing.allocator);
    defer fixture.graph.deinit();
    const cost = PeakSmallCost{};
    var limited = try eg.extractPeakMemoryOptimal(Math, NoAnalysis, PeakSmallCost, testing.allocator, &fixture.graph, &cost, &.{fixture.root}, .{ .memory_budget = 200 });
    defer limited.deinit(testing.allocator);
    try testing.expect(limited.is_exact);
    try testing.expectEqual(@as(f64, 4), limited.cost);
    try testing.expectEqual(@as(u64, 176), limited.peak_bytes);
    try testing.expectEqual(limited.peak_bytes, try eg.verifyPeakSchedule(Math, PeakSmallCost, testing.allocator, &cost, &limited.dag, limited.schedule));
    var roomy = try eg.extractPeakMemoryOptimal(Math, NoAnalysis, PeakSmallCost, testing.allocator, &fixture.graph, &cost, &.{fixture.root}, .{ .memory_budget = 224 });
    defer roomy.deinit(testing.allocator);
    try testing.expect(roomy.is_exact);
    try testing.expectEqual(@as(f64, 3), roomy.cost);
    try testing.expectEqual(@as(u64, 224), roomy.peak_bytes);
    try testing.expectError(error.InfeasibleBudget, eg.extractPeakMemoryOptimal(Math, NoAnalysis, PeakSmallCost, testing.allocator, &fixture.graph, &cost, &.{fixture.root}, .{ .memory_budget = 175 }));
    try testing.expectError(error.SearchLimitExceeded, eg.extractPeakMemoryOptimal(Math, NoAnalysis, PeakSmallCost, testing.allocator, &fixture.graph, &cost, &.{fixture.root}, .{ .memory_budget = 224, .max_states = 1 }));
}

fn oomPeakSmall(allocator: Allocator) !void {
    var fixture = try peakSmallGraph(allocator);
    defer fixture.graph.deinit();
    const cost = PeakSmallCost{};
    var result = try eg.extractPeakMemoryOptimal(Math, NoAnalysis, PeakSmallCost, allocator, &fixture.graph, &cost, &.{fixture.root}, .{ .memory_budget = 200 });
    defer result.deinit(allocator);
    try testing.expectEqual(@as(u64, 176), result.peak_bytes);
    try testing.expect(result.is_exact);
}

test "OOM safety: G14 peak-live-memory frontier extraction" {
    try testing.checkAllAllocationFailures(testing.allocator, oomPeakSmall, .{});
}

const PeakOracleCost = struct {
    pub const Cost = f64;
    pub fn nodeCost(_: *const @This(), node: *const Math) f64 {
        return switch (node.*) {
            .add => 1,
            .sub => 2,
            .div => 3,
            .mul => 4,
            else => 0,
        };
    }
    pub fn outputBytes(_: *const @This(), node: *const Math) u64 {
        return switch (node.*) {
            .sym => |s| 15 + @as(u64, s % 5) * 7,
            .add => 23,
            .sub => 9,
            .div => 13,
            .mul => 5,
            else => 0,
        };
    }
    pub fn scratchBytes(_: *const @This(), node: *const Math) u64 {
        return switch (node.*) {
            .sub => 6,
            .div => 4,
            .num, .sym => 0,
            else => 2,
        };
    }
};

// Independent exhaustive oracle: choose every e-node assignment, determine its
// root cone, then enumerate every legal execution order. Liveness is recomputed
// from future consumers, rather than using the extractor's frontier state.
fn brutePeakOracle(comptime Language: type, comptime CF: type, graph: *const EGraph(Language, NoAnalysis), cf: *const CF, roots: []const Id, budget: u64) struct { cost: f64, peak: u64 } {
    const Context = struct {
        graph: *const EGraph(Language, NoAnalysis),
        cf: *const CF,
        count: usize,
        root_bits: u16 = 0,
        active: u16 = 0,
        choices: [8]usize = .{0} ** 8,
        budget: u64,
        current_cost: f64 = 0,
        best_cost: f64 = std.math.inf(f64),
        best_peak: u64 = std.math.maxInt(u64),
        fn bit(u: usize) u16 {
            return @as(u16, 1) << @as(u4, @intCast(u));
        }
        fn node(c: *@This(), u: usize) *const Language {
            return &c.graph.classValues()[u].nodes.items[c.choices[u]];
        }
        fn hasChild(c: *@This(), parent: usize, child: usize) bool {
            for (c.node(parent).children()) |id| if (c.graph.classSlot(id).? == child) return true;
            return false;
        }
        fn liveBytes(c: *@This(), executed: u16) u64 {
            var sum: u64 = 0;
            for (0..c.count) |u| {
                if (executed & bit(u) == 0) continue;
                var keep = c.root_bits & bit(u) != 0;
                for (0..c.count) |p| {
                    if (c.active & bit(p) != 0 and executed & bit(p) == 0 and c.hasChild(p, u)) keep = true;
                }
                if (keep) sum += c.cf.outputBytes(c.node(u));
            }
            return sum;
        }
        fn schedule(c: *@This(), executed: u16, peak: u64) void {
            if (executed == c.active) {
                if (c.current_cost < c.best_cost or (c.current_cost == c.best_cost and peak < c.best_peak)) {
                    c.best_cost = c.current_cost;
                    c.best_peak = peak;
                }
                return;
            }
            for (0..c.count) |u| {
                if (c.active & bit(u) == 0 or executed & bit(u) != 0) continue;
                var ready = true;
                for (c.node(u).children()) |ch| {
                    if (executed & bit(c.graph.classSlot(ch).?) == 0) ready = false;
                }
                if (!ready) continue;
                const scratch = if (@hasDecl(CF, "scratchBytes")) c.cf.scratchBytes(c.node(u)) else 0;
                const next_peak = @max(peak, c.liveBytes(executed) + c.cf.outputBytes(c.node(u)) + scratch);
                if (next_peak <= c.budget) c.schedule(executed | bit(u), next_peak);
            }
        }
        fn select(c: *@This(), u: usize) void {
            if (u < c.count) {
                for (0..c.graph.classValues()[u].nodes.items.len) |choice| {
                    c.choices[u] = choice;
                    c.select(u + 1);
                }
                return;
            }
            c.active = c.root_bits;
            var changed = true;
            while (changed) {
                changed = false;
                for (0..c.count) |v| {
                    if (c.active & bit(v) == 0) continue;
                    for (c.node(v).children()) |ch| {
                        const mask = bit(c.graph.classSlot(ch).?);
                        if (c.active & mask == 0) {
                            c.active |= mask;
                            changed = true;
                        }
                    }
                }
            }
            c.current_cost = 0;
            for (0..c.count) |v| {
                if (c.active & bit(v) != 0) c.current_cost += c.cf.nodeCost(c.node(v));
            }
            c.schedule(0, 0);
        }
    };
    std.debug.assert(graph.classValues().len <= 8);
    var context = Context{ .graph = graph, .cf = cf, .count = graph.classValues().len, .budget = budget };
    for (roots) |r| context.root_bits |= Context.bit(graph.classSlot(r).?);
    context.select(0);
    return .{ .cost = context.best_cost, .peak = context.best_peak };
}

test "G14 peak extractor matches exhaustive kernel-choice and topological-order oracles" {
    const cf = PeakOracleCost{};
    var graph = EGraph(Math, NoAnalysis).init(testing.allocator);
    defer graph.deinit();
    const a = try graph.add(.{ .sym = 1 });
    const b = try graph.add(.{ .sym = 2 });
    const left = try graph.add(.{ .sub = .{ a, b } });
    const right = try graph.add(.{ .div = .{ a, a } });
    const root = try graph.add(.{ .add = .{ left, right } });
    const compact = try graph.add(.{ .mul = .{ left, right } });
    _ = try graph.union_(root, compact);
    _ = try graph.rebuild();
    for ([_]u64{ 32, 40, 48, 64, 80, 96, 128 }) |budget| {
        for (0..2) |pinned| {
            const root_list: []const Id = if (pinned == 0) &.{root} else &.{ root, a };
            const oracle = brutePeakOracle(Math, PeakOracleCost, &graph, &cf, root_list, budget);
            if (!std.math.isFinite(oracle.cost)) {
                try testing.expectError(error.InfeasibleBudget, eg.extractPeakMemoryOptimal(Math, NoAnalysis, PeakOracleCost, testing.allocator, &graph, &cf, root_list, .{ .memory_budget = budget }));
            } else {
                var result = try eg.extractPeakMemoryOptimal(Math, NoAnalysis, PeakOracleCost, testing.allocator, &graph, &cf, root_list, .{ .memory_budget = budget });
                defer result.deinit(testing.allocator);
                try testing.expect(result.is_exact);
                try testing.expectEqual(oracle.cost, result.cost);
                try testing.expect(result.peak_bytes <= budget);
                try testing.expectEqual(result.peak_bytes, try eg.verifyPeakSchedule(Math, PeakOracleCost, testing.allocator, &cf, &result.dag, result.schedule));
            }
        }
    }
    // Dependency-changing shortcut: the unneeded B/left/right classes must not execute.
    const shortcut = try graph.add(.{ .sub = .{ a, a } });
    _ = try graph.union_(root, shortcut);
    _ = try graph.rebuild();
    for ([_]u64{ 32, 40, 48, 64, 96 }) |budget| {
        const oracle = brutePeakOracle(Math, PeakOracleCost, &graph, &cf, &.{root}, budget);
        if (!std.math.isFinite(oracle.cost)) {
            try testing.expectError(error.InfeasibleBudget, eg.extractPeakMemoryOptimal(Math, NoAnalysis, PeakOracleCost, testing.allocator, &graph, &cf, &.{root}, .{ .memory_budget = budget }));
        } else {
            var result = try eg.extractPeakMemoryOptimal(Math, NoAnalysis, PeakOracleCost, testing.allocator, &graph, &cf, &.{root}, .{ .memory_budget = budget });
            defer result.deinit(testing.allocator);
            try testing.expect(result.is_exact);
            try testing.expectEqual(oracle.cost, result.cost);
            try testing.expect(result.peak_bytes <= budget);
        }
    }
}

test "G14 peak extractor rejects cyclic assignments without misreporting memory infeasibility" {
    var graph = EGraph(Math, NoAnalysis).init(testing.allocator);
    defer graph.deinit();
    const a = try graph.add(.{ .sym = 1 });
    const b = try graph.add(.{ .sym = 2 });
    const a_loop = try graph.add(.{ .add = .{ b, b } });
    _ = try graph.union_(a, a_loop);
    const b_loop = try graph.add(.{ .mul = .{ a, a } });
    _ = try graph.union_(b, b_loop);
    _ = try graph.rebuild();
    const cf = PeakOracleCost{};
    var result = try eg.extractPeakMemoryOptimal(Math, NoAnalysis, PeakOracleCost, testing.allocator, &graph, &cf, &.{a}, .{ .memory_budget = 22 });
    defer result.deinit(testing.allocator);
    try testing.expectEqual(@as(f64, 0), result.cost);
    _ = graph.subsumeClassNodes(graph.classSlot(a).?, &.{ false, true });
    _ = graph.subsumeClassNodes(graph.classSlot(b).?, &.{ false, true });
    try testing.expectError(error.NoAcyclicExtraction, eg.extractPeakMemoryOptimal(Math, NoAnalysis, PeakOracleCost, testing.allocator, &graph, &cf, &.{a}, .{}));
}

const maintenanceSpecs14 = [_]eg.relational.AggregateSpec{
    .{ .source = @enumFromInt(0), .target = @enumFromInt(1), .group_cols = &.{0}, .value_col = 2, .op = .sum },
    .{ .source = @enumFromInt(0), .target = @enumFromInt(2), .group_cols = &.{0}, .op = .count },
    .{ .source = @enumFromInt(0), .target = @enumFromInt(3), .group_cols = &.{0}, .value_col = 2, .op = .min },
    .{ .source = @enumFromInt(0), .target = @enumFromInt(4), .group_cols = &.{0}, .value_col = 2, .op = .max },
};
const maintenanceRules14 = [_]eg.relational.RelationalRule{.{
    .name = "count-to-summary",
    .query = .{ .atoms = &.{.{ .table = @enumFromInt(2), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }} },
    .actions = &.{.{ .insert = .{ .table = @enumFromInt(5), .args = &.{ .{ .variable = 0 }, .{ .variable = 1 } } } }},
}};
fn setupMaintenance14(db: *eg.relational.Database) !void {
    _ = try db.addTable(.{ .name = "records", .arity = 3, .n_keys = 3 });
    for ([_][]const u8{ "sum", "count", "min", "max" }) |name| {
        _ = try db.addTable(.{ .name = name, .arity = 2, .n_keys = 1, .merge = .overwrite });
    }
    _ = try db.addTable(.{ .name = "summary", .arity = 2, .n_keys = 2 });
    const unrelated = try db.addTable(.{ .name = "unrelated", .arity = 1, .n_keys = 1 });
    _ = try db.insert(@enumFromInt(0), &.{ 0, 11, 5 });
    _ = try db.insert(@enumFromInt(0), &.{ 0, 12, 7 });
    _ = try db.insert(@enumFromInt(0), &.{ 1, 13, 9 });
    for (100..110) |k| _ = try db.insert(unrelated, &.{@intCast(k)});
}
fn aggregateValue14(db: *const eg.relational.Database, table: usize, key: u32) !u32 {
    const id = eg.relational.TableId.fromIndex(table);
    const row = db.lookup(id, &.{key}) orelse return error.TestExpectedEqual;
    return db.getTable(id).getCell(row, 1);
}

test "G14 relational maintenance retracts derived facts and updates stratified sum/min/max/count exactly" {
    const R = eg.relational;
    var db = R.Database.init(testing.allocator);
    defer db.deinit();
    try setupMaintenance14(&db);
    var maintenance = try db.beginMaintenance(&maintenanceRules14, &maintenanceSpecs14, .{});
    defer maintenance.deinit();
    const initial = try maintenance.run(16);
    try testing.expect(initial.saturated);
    try testing.expectEqual(@as(u32, 12), try aggregateValue14(&db, 1, 0));
    try testing.expectEqual(@as(u32, 2), try aggregateValue14(&db, 2, 0));
    try testing.expectEqual(@as(u32, 5), try aggregateValue14(&db, 3, 0));
    try testing.expectEqual(@as(u32, 7), try aggregateValue14(&db, 4, 0));
    try testing.expect(db.lookup(@enumFromInt(5), &.{ 0, 2 }) != null);
    const untouched = db.getTable(@enumFromInt(6)).cols[0].items.ptr;
    const untouched_version = db.getTable(@enumFromInt(6)).version;
    const noop = try maintenance.run(16);
    try testing.expectEqual(@as(usize, 0), noop.total_matches);
    try testing.expectEqual(@as(usize, 0), noop.aggregate_groups_touched);
    try testing.expect(try maintenance.retractFact(@enumFromInt(0), &.{ 0, 12, 7 }));
    const deleted = try maintenance.run(16);
    try testing.expect(deleted.saturated);
    try testing.expectEqual(@as(usize, 1), deleted.reset_tables);
    try testing.expectEqual(@as(usize, 4), deleted.aggregate_groups_touched);
    for (1..5) |table| try testing.expectEqual(@as(u32, if (table == 2) 1 else 5), try aggregateValue14(&db, table, 0));
    try testing.expect(db.lookup(@enumFromInt(5), &.{ 0, 2 }) == null);
    try testing.expect(db.lookup(@enumFromInt(5), &.{ 0, 1 }) != null);
    try testing.expectEqual(untouched, db.getTable(@enumFromInt(6)).cols[0].items.ptr);
    try testing.expectEqual(untouched_version, db.getTable(@enumFromInt(6)).version);
    try testing.expect(!try maintenance.insertFact(@enumFromInt(0), &.{ 0, 11, 5 }));
    _ = try maintenance.run(16);
    try testing.expectEqual(@as(u32, 5), try aggregateValue14(&db, 1, 0));
    try testing.expect(try maintenance.updateFact(@enumFromInt(0), &.{ 1, 13, 9 }, &.{ 1, 13, 4 }));
    _ = try maintenance.run(16);
    try testing.expectEqual(@as(u32, 4), try aggregateValue14(&db, 1, 1));
    // Saturation must be reversible: track the exact sum, not a lossy saturated accumulator.
    _ = try maintenance.insertFact(@enumFromInt(0), &.{ 2, 21, std.math.maxInt(u32) });
    _ = try maintenance.insertFact(@enumFromInt(0), &.{ 2, 22, 10 });
    _ = try maintenance.run(16);
    try testing.expectEqual(std.math.maxInt(u32), try aggregateValue14(&db, 1, 2));
    _ = try maintenance.retractFact(@enumFromInt(0), &.{ 2, 21, std.math.maxInt(u32) });
    _ = try maintenance.run(16);
    try testing.expectEqual(@as(u32, 10), try aggregateValue14(&db, 1, 2));
    maintenance.compact();
    try testing.expect((try maintenance.run(16)).saturated);
    try testing.expectEqual(@as(u32, 10), try aggregateValue14(&db, 1, 2));
    var attached = try db.beginMaintenance(&maintenanceRules14, &maintenanceSpecs14, .{ .fact_tables = &.{ @enumFromInt(0), @enumFromInt(6) } });
    defer attached.deinit();
    try testing.expect((try attached.run(16)).saturated);
    try testing.expectEqual(@as(u32, 10), try aggregateValue14(&db, 1, 2));
}

fn oomMaintenance14(allocator: Allocator) !void {
    var db = eg.relational.Database.init(allocator);
    defer db.deinit();
    try setupMaintenance14(&db);
    var maintenance = try db.beginMaintenance(&maintenanceRules14, &maintenanceSpecs14, .{});
    defer maintenance.deinit();
    try testing.expect((try maintenance.run(16)).saturated);
    _ = try maintenance.retractFact(@enumFromInt(0), &.{ 0, 12, 7 });
    try testing.expect((try maintenance.run(16)).saturated);
    try testing.expectEqual(@as(u32, 1), try aggregateValue14(&db, 2, 0));
    _ = try maintenance.updateFact(@enumFromInt(0), &.{ 1, 13, 9 }, &.{ 1, 13, 4 });
    _ = try maintenance.run(16);
    maintenance.compact();
    _ = try maintenance.run(16);
    try testing.expectEqual(@as(u32, 4), try aggregateValue14(&db, 1, 1));
}

test "OOM safety: G14 incremental relational retraction and stratified aggregation" {
    try testing.checkAllAllocationFailures(testing.allocator, oomMaintenance14, .{});
}

test "G14 maintenance uses positive deltas and rederives alternative proofs after retraction" {
    const R = eg.relational;
    var db = R.Database.init(testing.allocator);
    defer db.deinit();
    const edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
    const path = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });
    const rules = [_]R.RelationalRule{
        .{ .name = "seed", .query = .{ .atoms = &.{.{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }} }, .actions = &.{.{ .insert = .{ .table = path, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 } } } }} },
        .{ .name = "extend", .query = .{ .atoms = &.{ .{ .table = path, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }, .{ .table = edge, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } } } }, .actions = &.{.{ .insert = .{ .table = path, .args = &.{ .{ .variable = 0 }, .{ .variable = 2 } } } }} },
    };
    _ = try db.insert(edge, &.{ 0, 1 });
    _ = try db.insert(edge, &.{ 1, 2 });
    var maintenance = try db.beginMaintenance(&rules, &.{}, .{});
    defer maintenance.deinit();
    try testing.expect((try maintenance.run(16)).saturated);
    const layout = db.getTable(path).layout_version;
    _ = try maintenance.insertFact(edge, &.{ 2, 3 });
    const inserted = try maintenance.run(16);
    try testing.expect(inserted.saturated);
    try testing.expectEqual(@as(usize, 0), inserted.reset_tables);
    try testing.expectEqual(@as(usize, 3), inserted.total_matches);
    try testing.expectEqual(layout, db.getTable(path).layout_version);
    try testing.expectEqual(@as(usize, 6), db.getTable(path).rowCount());
    _ = try maintenance.insertFact(edge, &.{ 0, 2 });
    _ = try maintenance.run(16);
    _ = try maintenance.retractFact(edge, &.{ 1, 2 });
    const deleted = try maintenance.run(16);
    try testing.expect(deleted.saturated);
    try testing.expectEqual(@as(usize, 1), deleted.reset_tables);
    try testing.expect(db.lookup(path, &.{ 0, 3 }) != null); // direct 0->2 proof survives
    try testing.expect(db.lookup(path, &.{ 1, 3 }) == null);
    _ = try maintenance.retractFact(edge, &.{ 0, 2 });
    _ = try maintenance.run(16);
    try testing.expectEqual(@as(usize, 2), db.getTable(path).rowCount());
    try testing.expect(db.lookup(path, &.{ 0, 3 }) == null);
    try testing.expectError(error.KeyAlreadyExists, maintenance.updateFact(edge, &.{ 0, 1 }, &.{ 2, 3 }));
    _ = try db.insert(edge, &.{ 9, 10 });
    try testing.expectError(error.ExternalMutation, maintenance.run(16));
}

test "G14 maintenance stratifies negation and rejects unsafe or cyclic reductions" {
    const R = eg.relational;
    var db = R.Database.init(testing.allocator);
    defer db.deinit();
    const node = try db.addTable(.{ .name = "Node", .arity = 1, .n_keys = 1 });
    const blocked = try db.addTable(.{ .name = "Blocked", .arity = 1, .n_keys = 1 });
    const allowed = try db.addTable(.{ .name = "Allowed", .arity = 1, .n_keys = 1 });
    _ = try db.insert(node, &.{0});
    _ = try db.insert(node, &.{1});
    _ = try db.insert(blocked, &.{0});
    const rules = [_]R.RelationalRule{.{ .name = "not-blocked", .query = .{ .atoms = &.{.{ .table = node, .terms = &.{.{ .variable = 0 }} }}, .not_in = &.{.{ .table = blocked, .terms = &.{.{ .variable = 0 }} }} }, .actions = &.{.{ .insert = .{ .table = allowed, .args = &.{.{ .variable = 0 }} } }} }};
    var maintenance = try db.beginMaintenance(&rules, &.{}, .{});
    defer maintenance.deinit();
    _ = try maintenance.run(16);
    try testing.expect(db.lookup(allowed, &.{1}) != null);
    _ = try maintenance.insertFact(blocked, &.{1});
    _ = try maintenance.run(16);
    try testing.expectEqual(@as(usize, 0), db.getTable(allowed).rowCount());
    _ = try maintenance.retractFact(blocked, &.{0});
    _ = try maintenance.run(16);
    try testing.expect(db.lookup(allowed, &.{0}) != null);
    try testing.expect(db.lookup(allowed, &.{1}) == null);
    const cyclic = [_]R.RelationalRule{.{ .name = "cycle", .query = .{ .atoms = &.{.{ .table = node, .terms = &.{.{ .variable = 0 }} }}, .not_in = &.{.{ .table = allowed, .terms = &.{.{ .variable = 0 }} }} }, .actions = &.{.{ .insert = .{ .table = allowed, .args = &.{.{ .variable = 0 }} } }} }};
    try testing.expectError(error.NegativeCycle, db.beginMaintenance(&cyclic, &.{}, .{ .fact_tables = &.{ node, blocked } }));
    const unsafe = [_]R.RelationalRule{.{ .name = "unsafe", .query = .{ .atoms = &.{.{ .table = node, .terms = &.{.{ .variable = 0 }} }}, .not_in = &.{.{ .table = blocked, .terms = &.{.{ .variable = 1 }} }} }, .actions = &.{.{ .insert = .{ .table = allowed, .args = &.{.{ .variable = 0 }} } }} }};
    try testing.expectError(error.UnboundNegatedVar, db.beginMaintenance(&unsafe, &.{}, .{ .fact_tables = &.{ node, blocked } }));
}

test "G14 lattice-valued recursive strata finish before dependent facts are materialized" {
    const R = eg.relational;
    var db = R.Database.init(testing.allocator);
    defer db.deinit();
    const edge = try db.addTable(.{ .name = "Edge", .arity = 3, .n_keys = 3 });
    const dist = try db.addTable(.{ .name = "Dist", .arity = 2, .n_keys = 1, .merge = .min });
    const seen = try db.addTable(.{ .name = "Seen", .arity = 2, .n_keys = 2 });
    _ = try db.insert(dist, &.{ 0, 0 });
    _ = try db.insert(edge, &.{ 0, 1, 5 });
    _ = try db.insert(edge, &.{ 0, 1, 10 });
    _ = try db.insert(edge, &.{ 1, 2, 10 });
    _ = try db.insert(edge, &.{ 0, 2, 20 });
    const rules = [_]R.RelationalRule{
        .{ .name = "relax", .query = .{ .atoms = &.{ .{ .table = dist, .terms = &.{ .{ .variable = 0 }, .{ .variable = 3 } } }, .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 } } } } }, .actions = &.{.{ .insert = .{ .table = dist, .args = &.{ .{ .variable = 1 }, .{ .add_vars = .{ 3, 2 } } } } }} },
        .{ .name = "finish", .query = .{ .atoms = &.{.{ .table = dist, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }} }, .actions = &.{.{ .insert = .{ .table = seen, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 } } } }} },
    };
    var maintenance = try db.beginMaintenance(&rules, &.{}, .{});
    defer maintenance.deinit();
    try testing.expect((try maintenance.run(32)).saturated);
    try testing.expect(db.lookup(seen, &.{ 2, 15 }) != null);
    try testing.expect(db.lookup(seen, &.{ 2, 20 }) == null);
    _ = try maintenance.retractFact(edge, &.{ 0, 1, 5 });
    try testing.expect((try maintenance.run(32)).saturated);
    try testing.expect(db.lookup(seen, &.{ 2, 15 }) == null);
    try testing.expect(db.lookup(seen, &.{ 2, 20 }) != null);
    const dist_layout = db.getTable(dist).layout_version;
    _ = try maintenance.insertFact(edge, &.{ 0, 1, 2 });
    const updated = try maintenance.run(32);
    try testing.expect(updated.saturated);
    try testing.expectEqual(@as(usize, 1), updated.reset_tables); // only the dependent Seen table
    try testing.expectEqual(dist_layout, db.getTable(dist).layout_version);
    try testing.expect(db.lookup(seen, &.{ 2, 12 }) != null);
    try testing.expect(db.lookup(seen, &.{ 2, 20 }) == null);
}

const guidedLhs14 = [_]eg.c_abi.EGraphPatternNode{
    .{ .kind = 0, .variable = 0 },
    .{ .kind = 1, .op = 0, .payload = 0 },
    .{ .kind = 1, .op = 3, .arity = 2, .children = .{ 0, 1, 0, 0 } },
};
const guidedRhs14 = [_]eg.c_abi.EGraphPatternNode{.{ .kind = 0, .variable = 0 }};
const guidedRules14 = [_]eg.c_abi.EGraphRewrite{.{ .lhs = &guidedLhs14, .num_lhs = guidedLhs14.len, .rhs = &guidedRhs14, .num_rhs = guidedRhs14.len, .priority = 10 }};
fn guideHandle14(allocator: Allocator) !struct { h: *eg.c_abi.EGraphHandle, symbol: u32, root: u32 } {
    const c = eg.c_abi;
    const h = try c.createHandle(allocator);
    errdefer c.destroyHandle(h);
    const symbol = c.egraph_add_node(h, 1, 42, null, 0);
    if (symbol == c.EGRAPH_INVALID_ID) return error.OutOfMemory;
    const zero = c.egraph_add_node(h, 0, 0, null, 0);
    if (zero == c.EGRAPH_INVALID_ID) return error.OutOfMemory;
    const children = [_]u32{ symbol, zero };
    const root = c.egraph_add_node(h, 3, 0, &children, 2);
    if (root == c.EGRAPH_INVALID_ID) return error.OutOfMemory;
    return .{ .h = h, .symbol = symbol, .root = root };
}
fn slottedTerms14(h: *eg.c_abi.EGraphSlottedHandle, apps: *[8]eg.c_abi.EGraphSlottedApplied) !void {
    const c = eg.c_abi;
    apps[0] = try c.addSlottedWithAllocator(h, 1, 1, &.{}, &.{ 10, 11 }, &.{});
    apps[1] = try c.addSlottedWithAllocator(h, 1, 2, &.{}, &.{ 11, 12 }, &.{});
    apps[2] = try c.addSlottedWithAllocator(h, 2, 0, &.{}, &.{}, apps[0..2]);
    apps[3] = try c.addSlottedWithAllocator(h, 3, 0, &.{ 10, 11 }, &.{}, apps[2..3]);
    apps[4] = try c.addSlottedWithAllocator(h, 1, 1, &.{}, &.{ 20, 21 }, &.{});
    apps[5] = try c.addSlottedWithAllocator(h, 1, 2, &.{}, &.{ 21, 12 }, &.{});
    apps[6] = try c.addSlottedWithAllocator(h, 2, 0, &.{}, &.{}, apps[4..6]);
    apps[7] = try c.addSlottedWithAllocator(h, 3, 0, &.{ 20, 21 }, &.{}, apps[6..7]);
}

test "G14 C99 ABI supports native guided patterns and EGRPH02 slotted handles" {
    const c = eg.c_abi;
    const fixture = try guideHandle14(testing.allocator);
    defer c.destroyHandle(fixture.h);
    var config: c.EGraphGuidedConfig = .{};
    c.egraph_guided_config_default(&config);
    config.iter_limit = 4;
    config.keep_top_k_per_class = 1;
    config.prune_cost_factor = 1.5;
    const costs = [_]f64{ 1, 1, 1, 1 };
    var report: c.EGraphGuidedReport = .{};
    const roots = [_]u32{fixture.root};
    try testing.expectEqual(c.EGRAPH_OK, c.egraph_guided_saturate(fixture.h, &guidedRules14, 1, &costs, costs.len, &roots, 1, &config, &report));
    try testing.expect(report.total_merges > 0 and report.nodes_pruned > 0);
    try testing.expectEqual(c.egraph_find(fixture.h, fixture.symbol), c.egraph_find(fixture.h, fixture.root));
    try testing.expectEqual(@as(usize, 2), report.final_nodes);
    const bad_rhs = [_]c.EGraphPatternNode{.{ .kind = 0, .variable = 1 }};
    const bad_rules = [_]c.EGraphRewrite{.{ .lhs = &guidedLhs14, .num_lhs = 3, .rhs = &bad_rhs, .num_rhs = 1 }};
    try testing.expectEqual(c.EGRAPH_ERR_INVALID_ARGS, c.egraph_guided_saturate(fixture.h, &bad_rules, 1, &costs, costs.len, &roots, 1, &config, &report));
    const h = try c.createSlottedHandle(testing.allocator);
    defer c.destroySlottedHandle(h);
    var apps = [_]c.EGraphSlottedApplied{.{}} ** 8;
    defer for (&apps) |*app| c.freeSlottedAppliedWithAllocator(h, app);
    try slottedTerms14(h, &apps);
    var equivalent: c_int = 0;
    try testing.expectEqual(c.EGRAPH_OK, c.egraph_slotted_equiv(h, &apps[3], &apps[7], &equivalent));
    try testing.expectEqual(@as(c_int, 1), equivalent);
    var bytes: ?[*]u8 = null;
    var len: usize = 0;
    try testing.expectEqual(c.EGRAPH_OK, c.egraph_slotted_save_snapshot(h, &bytes, &len));
    defer testing.allocator.free(bytes.?[0..len]);
    try testing.expectEqual(c.EGRAPH_OK, c.egraph_verify_snapshot(bytes, len));
    var loaded: ?*c.EGraphSlottedHandle = null;
    try testing.expectEqual(c.EGRAPH_OK, c.egraph_slotted_load_snapshot(bytes, len, &loaded));
    defer c.egraph_slotted_free(loaded);
    try testing.expectEqual(c.EGRAPH_OK, c.egraph_slotted_equiv(loaded, &apps[3], &apps[7], &equivalent));
    try testing.expectEqual(@as(c_int, 1), equivalent);
    try testing.expectEqual(c.egraph_slotted_node_count(h), c.egraph_slotted_node_count(loaded));
    bytes.?[len - 1] ^= 1;
    var rejected: ?*c.EGraphSlottedHandle = null;
    try testing.expectEqual(c.EGRAPH_ERR_INVALID_SNAPSHOT, c.egraph_slotted_load_snapshot(bytes, len, &rejected));
    try testing.expect(rejected == null);
}

fn oomCAbi14(allocator: Allocator) !void {
    const c = eg.c_abi;
    const fixture = try guideHandle14(allocator);
    defer c.destroyHandle(fixture.h);
    const report = try c.guidedSaturateWithAllocator(fixture.h, &guidedRules14, &.{ 1, 1, 1, 1 }, &.{fixture.root}, .{ .iter_limit = 4, .keep_top_k_per_class = 1, .prune_cost_factor = 1.5 });
    try testing.expectEqual(@as(usize, 2), report.final_nodes);
    const h = try c.createSlottedHandle(allocator);
    defer c.destroySlottedHandle(h);
    var apps = [_]c.EGraphSlottedApplied{.{}} ** 8;
    defer for (&apps) |*app| c.freeSlottedAppliedWithAllocator(h, app);
    try slottedTerms14(h, &apps);
    const bytes = try eg.saveSlottedSnapshot(allocator, &h.egraph);
    defer allocator.free(bytes);
    const loaded = try c.loadSlottedWithAllocator(allocator, bytes);
    defer c.destroySlottedHandle(loaded);
    var equivalent: c_int = 0;
    const status = c.egraph_slotted_equiv(loaded, &apps[3], &apps[7], &equivalent);
    if (status == c.EGRAPH_ERR_OUT_OF_MEMORY) return error.OutOfMemory;
    try testing.expectEqual(c.EGRAPH_OK, status);
    try testing.expectEqual(@as(c_int, 1), equivalent);
}

test "OOM safety: G14 native guided C ABI and slotted snapshot handles" {
    try testing.checkAllAllocationFailures(testing.allocator, oomCAbi14, .{});
}

const PeakCompilerCost14 = struct {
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
fn compilerNode14(op: u16, payload: i64, children: []const Id) eg.dsl.DynNode {
    var node = eg.dsl.DynNode{ .op = op, .payload = payload, .arity = @intCast(children.len) };
    for (children, 0..) |c, i| node.children_buf[i] = c;
    return node;
}
fn buildPeakCompiler14(graph: *EGraph(eg.dsl.DynNode, NoAnalysis), layers: usize) !Id {
    var previous = try graph.add(compilerNode14(0, 0, &.{}));
    for (0..layers) |layer| {
        const weight = try graph.add(compilerNode14(0, @intCast(layer * 2 + 1), &.{}));
        const bias_param = try graph.add(compilerNode14(0, @intCast(layer * 2 + 2), &.{}));
        const mm = try graph.add(compilerNode14(1, 0, &.{ previous, weight }));
        const mm_compact = try graph.add(compilerNode14(2, 0, &.{ previous, weight }));
        _ = try graph.union_(mm, mm_compact);
        const bias = try graph.add(compilerNode14(3, 0, &.{ mm, bias_param }));
        const residual = try graph.add(compilerNode14(4, 0, &.{ previous, bias }));
        const residual_compact = try graph.add(compilerNode14(5, 0, &.{ previous, bias }));
        _ = try graph.union_(residual, residual_compact);
        const norm = try graph.add(compilerNode14(6, 0, &.{residual}));
        const norm_compact = try graph.add(compilerNode14(7, 0, &.{residual}));
        _ = try graph.union_(norm, norm_compact);
        previous = norm;
    }
    _ = try graph.rebuild();
    return previous;
}

test "G14 peak-live Transformer kernel extraction scales exactly to 16L-64L" {
    const CF = PeakCompilerCost14;
    const cf = CF{};
    for ([_]usize{ 1, 16, 32, 64 }) |layers| {
        var graph = EGraph(eg.dsl.DynNode, NoAnalysis).init(testing.allocator);
        defer graph.deinit();
        const root = try buildPeakCompiler14(&graph, layers);
        for ([_]u64{ 192, 227, 256, 288 }) |kib| {
            var result = try eg.extractPeakMemoryOptimal(eg.dsl.DynNode, NoAnalysis, CF, testing.allocator, &graph, &cf, &.{root}, .{ .memory_budget = kib * 1024 });
            defer result.deinit(testing.allocator);
            const per_layer: f64 = switch (kib) {
                192 => 26,
                227 => 21,
                256 => 19,
                else => 18,
            };
            try testing.expect(result.is_exact);
            try testing.expectEqual(per_layer * @as(f64, @floatFromInt(layers)), result.cost);
            try testing.expect(result.peak_bytes <= kib * 1024);
            try testing.expect(result.search_states <= layers * 10 + 4);
            try testing.expectEqual(@as(usize, layers * 6 + 1), result.dag.nodes.items.len);
            if (layers == 1) {
                const oracle = brutePeakOracle(eg.dsl.DynNode, CF, &graph, &cf, &.{root}, kib * 1024);
                try testing.expectEqual(oracle.cost, result.cost);
                try testing.expectEqual(oracle.peak, result.peak_bytes);
            }
        }
    }
}

// Associative cliques can make a coordinated ancestor swap deactivate a later
// parent. Keep the inactive-parent guard and sparse rollback prefix covered.
const CliqueSwapLang14 = union(enum) {
    input: u32,
    add: [2]Id,
    keep: [1]Id,
    pub fn children(self: *const @This()) []const Id {
        return switch (self.*) {
            .input => &.{},
            .add => |*c| c,
            .keep => |*c| c,
        };
    }
    pub fn childrenMut(self: *@This()) []Id {
        return switch (self.*) {
            .input => &.{},
            .add => |*c| c,
            .keep => |*c| c,
        };
    }
};
const CliqueSwapCost14 = struct {
    pub const Cost = usize;
    pub fn nodeCost(_: *const @This(), node: *const CliqueSwapLang14) usize {
        return switch (node.*) {
            .input => |key| if (key == 200) 7 else 1,
            else => 1,
        };
    }
};
fn verifySwapDag14(dag: *const eg.DagExpr(CliqueSwapLang14), expected: usize) !void {
    var cost: usize = 0;
    const cf = CliqueSwapCost14{};
    for (dag.nodes.items, 0..) |node, ni| {
        cost += cf.nodeCost(&node);
        for (node.children()) |ch| try testing.expect(ch.index() < ni);
        for (dag.eclass_ids.items[0..ni]) |previous| try testing.expect(previous != dag.eclass_ids.items[ni]);
    }
    for (dag.roots.items) |root| try testing.expect(root.index() < dag.nodes.items.len);
    try testing.expectEqual(expected, cost);
}
fn associativeClique14(allocator: Allocator, width: usize) !void {
    var graph = EGraph(CliqueSwapLang14, NoAnalysis).init(allocator);
    defer graph.deinit();
    const limit = @as(usize, 1) << @as(u6, @intCast(width));
    var subsets: [64]Id = undefined;
    for (1..limit) |mask| {
        if (@popCount(mask) == 1) {
            subsets[mask] = try graph.add(.{ .input = @intCast(@ctz(mask)) });
            continue;
        }
        var representative: ?Id = null;
        var left = (mask - 1) & mask;
        while (left > 0) : (left = (left - 1) & mask) {
            const node = try graph.add(.{ .add = .{ subsets[left], subsets[mask ^ left] } });
            if (representative) |first| {
                _ = try graph.union_(first, node);
            } else representative = node;
        }
        subsets[mask] = representative.?;
    }
    _ = try graph.rebuild();
    const cf = CliqueSwapCost14{};
    const root = subsets[limit - 1];
    const expected = width * 2 - 1;
    var heuristic = try DagExtractor(CliqueSwapLang14, NoAnalysis, CliqueSwapCost14).init(allocator, &graph, &cf, .{ .exact_state_budget = 0, .max_local_iters = 4 }).extract(root);
    defer heuristic.deinit(allocator);
    try testing.expectEqual(expected, heuristic.cost);
    try verifySwapDag14(&heuristic.dag, expected);
    // The dense dependency clique exceeds width one and seeds the BnB fallback
    // with the same coordinated-swap DagExtractor before its capped search.
    var automatic = try eg.extractOptimalAuto(CliqueSwapLang14, NoAnalysis, CliqueSwapCost14, allocator, &graph, &cf, &.{root}, .{ .max_treewidth = 1 }, .{ .state_budget = 1, .init_local_iters = 4 });
    defer automatic.deinit(allocator);
    try testing.expectEqual(expected, automatic.cost);
    try verifySwapDag14(&automatic.dag, expected);
}
fn coordinatedRollback14(allocator: Allocator) !void {
    var graph = EGraph(CliqueSwapLang14, NoAnalysis).init(allocator);
    defer graph.deinit();
    const shared = try graph.add(.{ .input = 200 });
    const y = try graph.add(.{ .input = 1 });
    const v = try graph.add(.{ .input = 2 });
    const w = try graph.add(.{ .input = 8 });
    const middle = try graph.add(.{ .add = .{ y, v } });
    const middle_shared = try graph.add(.{ .add = .{ shared, w } });
    _ = try graph.union_(middle, middle_shared);
    const x = try graph.add(.{ .input = 3 });
    const z = try graph.add(.{ .input = 9 });
    const ancestor = try graph.add(.{ .add = .{ middle, x } });
    const ancestor_shared = try graph.add(.{ .add = .{ shared, z } });
    _ = try graph.union_(ancestor, ancestor_shared);
    const f = try graph.add(.{ .input = 4 });
    const g = try graph.add(.{ .input = 5 });
    const h = try graph.add(.{ .input = 10 });
    const later = try graph.add(.{ .add = .{ f, g } });
    const later_shared = try graph.add(.{ .add = .{ shared, h } });
    _ = try graph.union_(later, later_shared);
    const retained_root = try graph.add(.{ .keep = .{later} });
    _ = try graph.rebuild();
    const cf = CliqueSwapCost14{};
    // Applied order is ancestor, [inactive middle skipped], later. The trial
    // costs twelve versus nine, forcing rollback of the non-contiguous entries.
    var result = try DagExtractor(CliqueSwapLang14, NoAnalysis, CliqueSwapCost14).init(allocator, &graph, &cf, .{ .exact_state_budget = 0, .max_local_iters = 4 }).extractMulti(&.{ ancestor, retained_root });
    defer result.deinit(allocator);
    try testing.expectEqual(@as(usize, 9), result.cost);
    try testing.expectEqual(@as(usize, 9), result.dag.nodes.items.len);
    try verifySwapDag14(&result.dag, 9);
}
fn oomCoordinatedSwap14(allocator: Allocator) !void {
    try associativeClique14(allocator, 5);
    try coordinatedRollback14(allocator);
}

test "G14 associative-clique coordinated swaps and automatic extraction fallback" {
    try associativeClique14(testing.allocator, 4);
    try associativeClique14(testing.allocator, 5);
}
test "G14 coordinated swaps skip inactive middle parents and rollback actual entries" {
    try coordinatedRollback14(testing.allocator);
}
test "OOM safety: G14 associative-clique and sparse coordinated rollback" {
    try testing.checkAllAllocationFailures(testing.allocator, oomCoordinatedSwap14, .{});
}
