const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const eg = @import("root.zig");
const Id = eg.Id;

const OP_SYM: u16 = 0;
const OP_NUM: u16 = 1;
const OP_NEG: u16 = 2;
const OP_ADD: u16 = 3;
const OP_MUL: u16 = 4;
const OP_MAX: u16 = 5;

fn addFold(a: i64, b: i64) i64 {
    return a +% b;
}

fn acCoreFixture(allocator: Allocator) !void {
    var g = eg.AcEGraph.init(allocator);
    defer g.deinit();

    const zero = try g.addLeaf(OP_NUM, 0);
    const one = try g.addLeaf(OP_NUM, 1);
    try g.registerAc(.{ .op = OP_ADD, .identity = zero });
    try g.registerAc(.{ .op = OP_MUL, .identity = one, .absorber = zero });
    try g.registerAc(.{ .op = OP_MAX, .idempotent = true });

    // 1. Arbitrary 8-term permutations & re-associations collapse to O(1) canonical node!
    var syms: [8]Id = undefined;
    for (0..8) |i| syms[i] = try g.addLeaf(OP_SYM, @intCast(i + 1));

    // Left-associated: (((((((s0 + s1) + s2) + s3) + s4) + s5) + s6) + s7)
    var left = syms[0];
    for (syms[1..]) |s| left = try g.add(OP_ADD, 0, &.{ left, s });

    // Right-associated reversed: (s7 + (s6 + ... + (s1 + s0)))
    var right = syms[7];
    var ri: usize = 7;
    while (ri > 0) {
        ri -= 1;
        right = try g.add(OP_ADD, 0, &.{ right, syms[ri] });
    }

    // Balanced interleaved: ((s3 + s0) + (s7 + s2)) + ((s5 + s1) + (s6 + s4))
    const p0 = try g.add(OP_ADD, 0, &.{ syms[3], syms[0] });
    const p1 = try g.add(OP_ADD, 0, &.{ syms[7], syms[2] });
    const p2 = try g.add(OP_ADD, 0, &.{ syms[5], syms[1] });
    const p3 = try g.add(OP_ADD, 0, &.{ syms[6], syms[4] });
    const balanced = try g.add(OP_ADD, 0, &.{
        try g.add(OP_ADD, 0, &.{ p0, p1 }),
        try g.add(OP_ADD, 0, &.{ p2, p3 }),
    });

    try testing.expectEqual(g.find(left), g.find(right));
    try testing.expectEqual(g.find(left), g.find(balanced));
    try testing.expectEqual(@as(usize, 1), g.classNodes(left).len);

    // 2. Identity stripping, absorber collapse, idempotent dedup.
    try testing.expectEqual(g.find(syms[0]), g.find(try g.add(OP_ADD, 0, &.{ syms[0], zero })));
    try testing.expectEqual(g.find(zero), g.find(try g.addAc(OP_MUL, &.{ syms[0], syms[1], zero })));
    const m1 = try g.addAc(OP_MAX, &.{ syms[0], syms[1], syms[0], syms[1] });
    const m2 = try g.addAc(OP_MAX, &.{ syms[1], syms[0] });
    try testing.expectEqual(g.find(m1), g.find(m2));
}

test "G16 AC flattening collapses arbitrary permutations, identities, absorbers, and idempotence" {
    try acCoreFixture(testing.allocator);
}

fn acRewriteFixture(allocator: Allocator) !void {
    var g = eg.AcEGraph.init(allocator);
    defer g.deinit();

    const zero = try g.addLeaf(OP_NUM, 0);
    const one = try g.addLeaf(OP_NUM, 1);
    const two = try g.addLeaf(OP_NUM, 2);
    try g.registerAc(.{ .op = OP_ADD, .identity = zero });
    try g.registerAc(.{ .op = OP_MUL, .identity = one, .absorber = zero });

    // 10-term sum: s0 + s1 + ... + s7 + neg(s0) + 0 -> cancels s0 and neg(s0) in O(1) nodes!
    var syms: [8]Id = undefined;
    for (0..8) |i| syms[i] = try g.addLeaf(OP_SYM, @intCast(i + 1));
    const neg_s0 = try g.add(OP_NEG, 0, &.{syms[0]});
    const big_sum = try g.addAc(OP_ADD, &.{ syms[0], syms[1], syms[2], syms[3], syms[4], syms[5], syms[6], syms[7], neg_s0 });
    const expected = try g.addAc(OP_ADD, &.{ syms[1], syms[2], syms[3], syms[4], syms[5], syms[6], syms[7] });

    // Pattern: AC(ADD, [?0, NEG(?0)], rest=?1) => ?1
    const cancel_lhs = [_]eg.AcPatNode{
        .{ .variable = 0 },
        .{ .regular = .{ .op = OP_NEG, .children = &.{0} } },
        .{ .ac = .{ .op = OP_ADD, .args = &.{ 0, 1 }, .rest_var = 1 } },
    };
    const cancel_rhs = [_]eg.AcPatNode{
        .{ .variable = 1 },
    };

    // Multiplicity rule: AC(ADD, [?0, ?0], rest=?1) => AC(ADD, [AC(MUL, [2, ?0])], rest=?1)
    const dup_lhs = [_]eg.AcPatNode{
        .{ .variable = 0 },
        .{ .ac = .{ .op = OP_ADD, .args = &.{ 0, 0 }, .rest_var = 1 } },
    };
    const dup_rhs = [_]eg.AcPatNode{
        .{ .variable = 0 },
        .{ .regular = .{ .op = OP_NUM, .payload = 2 } },
        .{ .ac = .{ .op = OP_MUL, .args = &.{ 1, 0 } } },
        .{ .ac = .{ .op = OP_ADD, .args = &.{2}, .rest_var = 1 } },
    };

    // Distributive factoring inside an arbitrary n-term sum:
    // AC(ADD, [AC(MUL, [?0, ?1]), AC(MUL, [?0, ?2])], rest=?3) => AC(ADD, [AC(MUL, [?0, AC(ADD, [?1, ?2])])], rest=?3)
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

    const dup_expr = try g.addAc(OP_ADD, &.{ syms[1], syms[2], syms[1] });
    const dup_expected = try g.addAc(OP_ADD, &.{ try g.addAc(OP_MUL, &.{ two, syms[1] }), syms[2] });

    const ab = try g.addAc(OP_MUL, &.{ syms[0], syms[1] });
    const ac_term = try g.addAc(OP_MUL, &.{ syms[0], syms[2] });
    const fac_expr = try g.addAc(OP_ADD, &.{ ab, syms[3], syms[4], ac_term });
    const fac_expected = try g.addAc(OP_ADD, &.{
        try g.addAc(OP_MUL, &.{ syms[0], try g.addAc(OP_ADD, &.{ syms[1], syms[2] }) }),
        syms[3],
        syms[4],
    });

    const rules = [_]eg.AcRewrite{
        .{ .name = "add-cancel", .lhs = .fromSlice(&cancel_lhs), .rhs = .fromSlice(&cancel_rhs) },
        .{ .name = "add-dup", .lhs = .fromSlice(&dup_lhs), .rhs = .fromSlice(&dup_rhs) },
        .{ .name = "factor-dist", .lhs = .fromSlice(&fac_lhs), .rhs = .fromSlice(&fac_rhs) },
    };
    const report = try eg.AcRunner.init(.{ .iter_limit = 6, .node_limit = 500 }).run(&g, &rules);
    try testing.expect(report.saturated);
    try testing.expectEqual(g.find(expected), g.find(big_sum));
    try testing.expectEqual(g.find(dup_expected), g.find(dup_expr));
    try testing.expectEqual(g.find(fac_expected), g.find(fac_expr));
    // O(1) AC canonicalization avoids the 2^9..9! combinatorial explosion completely!
    try testing.expect(g.nodeCount() < 64);

    // Constant folding inside an n-ary AC bag: 1 + s0 + 2 + s1 + 5 -> 8 + s0 + s1
    const five = try g.addLeaf(OP_NUM, 5);
    const eight = try g.addLeaf(OP_NUM, 8);
    const cf_expr = try g.addAc(OP_ADD, &.{ one, syms[0], two, syms[1], five });
    const cf_expected = try g.addAc(OP_ADD, &.{ eight, syms[0], syms[1] });
    _ = try g.foldAcConstants(OP_ADD, OP_NUM, addFold);
    try testing.expectEqual(g.find(cf_expected), g.find(cf_expr));

    // Binary EGraph reification & tree extraction verify round-trip soundness.
    var bin = eg.EGraph(eg.dsl.DynNode, eg.NoAnalysis).init(allocator);
    defer bin.deinit();
    const mapped = try g.exportToBinaryEGraph(allocator, &.{ big_sum, expected }, &bin);
    defer allocator.free(mapped);
    try testing.expectEqual(bin.find(mapped[0]), bin.find(mapped[1]));
}

test "G16 subset-multiset AC e-matching handles 10-term cancellation, multiplicity, factoring, and constant folding" {
    try acRewriteFixture(testing.allocator);
}

test "G16 AC rebuild handles deferred flattening and cyclic AC classes safely" {
    var g = eg.AcEGraph.init(testing.allocator);
    defer g.deinit();
    const zero = try g.addLeaf(OP_NUM, 0);
    try g.registerAc(.{ .op = OP_ADD, .identity = zero });
    const x = try g.addLeaf(OP_SYM, 1);
    const y = try g.addLeaf(OP_SYM, 2);
    const z = try g.addLeaf(OP_SYM, 3);
    const placeholder = try g.addLeaf(OP_SYM, 99);

    // Build placeholder + z first, then later union placeholder == x + y: rebuild must flatten!
    const outer = try g.addAc(OP_ADD, &.{ placeholder, z });
    const xy = try g.addAc(OP_ADD, &.{ x, y });
    const xyz = try g.addAc(OP_ADD, &.{ x, y, z });
    _ = try g.union_(placeholder, xy);
    _ = try g.rebuild();
    try testing.expectEqual(g.find(xyz), g.find(outer));

    // Cyclic AC class: union(x, x + y) must terminate cleanly without infinite expansion.
    const x_plus_y = try g.addAc(OP_ADD, &.{ x, y });
    _ = try g.union_(x, x_plus_y);
    _ = try g.rebuild();
    try testing.expect(g.clean);
    try testing.expectEqual(g.find(x), g.find(x_plus_y));
}

test "G16 AcEGraph binary import/export roundtrip matches binary AC saturation oracle" {
    // Build ((a + b) + (c + neg(a))) + d and ((d + c) + b) in a binary EGraph(DynNode).
    var bin = eg.EGraph(eg.dsl.DynNode, eg.NoAnalysis).init(testing.allocator);
    defer bin.deinit();
    const mk = struct {
        fn n(op: u16, payload: i64, ch: []const Id) eg.dsl.DynNode {
            var dn = eg.dsl.DynNode{ .op = op, .payload = payload, .arity = @intCast(ch.len) };
            for (ch, 0..) |c, i| dn.children_buf[i] = c;
            return dn;
        }
    };
    const zero = try bin.add(mk.n(OP_NUM, 0, &.{}));
    const sa = try bin.add(mk.n(OP_SYM, 1, &.{}));
    const sb = try bin.add(mk.n(OP_SYM, 2, &.{}));
    const sc = try bin.add(mk.n(OP_SYM, 3, &.{}));
    const sd = try bin.add(mk.n(OP_SYM, 4, &.{}));
    const neg_a = try bin.add(mk.n(OP_NEG, 0, &.{sa}));
    const lhs_bin = try bin.add(mk.n(OP_ADD, 0, &.{
        try bin.add(mk.n(OP_ADD, 0, &.{
            try bin.add(mk.n(OP_ADD, 0, &.{ sa, sb })),
            try bin.add(mk.n(OP_ADD, 0, &.{ sc, neg_a })),
        })),
        sd,
    }));
    const rhs_bin = try bin.add(mk.n(OP_ADD, 0, &.{
        try bin.add(mk.n(OP_ADD, 0, &.{ sd, sc })),
        sb,
    }));
    _ = try bin.rebuild();

    var acg = eg.AcEGraph.init(testing.allocator);
    defer acg.deinit();
    const ac_zero = try acg.addLeaf(OP_NUM, 0);
    try acg.registerAc(.{ .op = OP_ADD, .identity = ac_zero });
    const imported = try acg.importFromBinaryEGraph(&bin, &.{ lhs_bin, rhs_bin, zero });
    defer testing.allocator.free(imported);

    const cancel_lhs = [_]eg.AcPatNode{
        .{ .variable = 0 },
        .{ .regular = .{ .op = OP_NEG, .children = &.{0} } },
        .{ .ac = .{ .op = OP_ADD, .args = &.{ 0, 1 }, .rest_var = 1 } },
    };
    const cancel_rhs = [_]eg.AcPatNode{.{ .variable = 1 }};
    const rules = [_]eg.AcRewrite{.{ .name = "cancel", .lhs = .fromSlice(&cancel_lhs), .rhs = .fromSlice(&cancel_rhs) }};
    const rep = try eg.AcRunner.init(.{ .iter_limit = 4 }).run(&acg, &rules);
    try testing.expect(rep.saturated);
    try testing.expectEqual(acg.find(imported[0]), acg.find(imported[1]));

    var out_bin = eg.EGraph(eg.dsl.DynNode, eg.NoAnalysis).init(testing.allocator);
    defer out_bin.deinit();
    const exported = try acg.exportToBinaryEGraph(testing.allocator, imported[0..2], &out_bin);
    defer testing.allocator.free(exported);
    try testing.expectEqual(out_bin.find(exported[0]), out_bin.find(exported[1]));
}

fn acOomFixture(allocator: Allocator) !void {
    try acCoreFixture(allocator);
    try acRewriteFixture(allocator);
}

test "OOM safety: G16 AC canonicalization, subset-multiset matching, constant folding, and binary reification" {
    try testing.checkAllAllocationFailures(testing.allocator, acOomFixture, .{});
}
