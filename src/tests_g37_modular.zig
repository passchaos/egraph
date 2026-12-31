const std = @import("std");
const t = std.testing;
const eg = @import("root.zig");
const mod = @import("modular_stride_analysis.zig");
const S = mod.ModularStride64;
const D = mod.ModularStrideRange64;
fn facts(v: u64, m: u64) D {
    var d = D.top;
    d.facts.range.umin = v -| 7;
    d.facts.range.umax = v +| 7;
    d.stride = .{ .modulus = m, .residue = if (m == 0) v else v % m };
    return d.reduce();
}
fn evaluate(op: mod.Op, x: u64, y: u64, z: u64) u64 {
    return switch (op) {
        .add => x +% y,
        .sub => x -% y,
        .mul => x *% y,
        .bit_and => x & y,
        .bit_or => x | y,
        .bit_xor => x ^ y,
        .bit_not => ~x,
        .shl => if (y >= 64) 0 else x << @as(u6, @intCast(y)),
        .lshr => if (y >= 64) 0 else x >> @as(u6, @intCast(y)),
        .ashr => if (y >= 64) (if (@as(i64, @bitCast(x)) < 0) std.math.maxInt(u64) else 0) else @as(u64, @bitCast(@as(i64, @bitCast(x)) >> @as(u6, @intCast(y)))),
        .umin => @min(x, y),
        .umax => @max(x, y),
        .smin => @bitCast(@min(@as(i64, @bitCast(x)), @as(i64, @bitCast(y)))),
        .smax => @bitCast(@max(@as(i64, @bitCast(x)), @as(i64, @bitCast(y)))),
        .select => if (x != 0) y else z,
        else => unreachable,
    };
}
const ops = [_]mod.Op{ .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .bit_not, .shl, .lshr, .ashr, .umin, .umax, .smin, .smax, .select };
test "G37 modular exact GCD join / CRT meet exhaustive small concrete truth tables" {
    for (1..17) |a_| for (0..a_) |r_| for (1..17) |b_| for (0..b_) |s_| {
        const a = S{ .modulus = a_, .residue = r_ };
        const b = S{ .modulus = b_, .residue = s_ };
        const joined = a.join(b);
        const meet = a.meet(b);
        for (0..64) |v| {
            if (a.contains(v) or b.contains(v)) try t.expect(joined.contains(v));
            try t.expectEqual(a.contains(v) and b.contains(v), meet.contains(v));
        }
        try t.expectEqual(joined, b.join(a));
        try t.expectEqual(meet, b.meet(a));
        try t.expectEqual(a, a.join(a));
    };
    const huge = S{ .modulus = std.math.maxInt(u64), .residue = 7 };
    try t.expectEqual(S.constant(7), huge.meet(.{ .modulus = std.math.maxInt(u64) - 1, .residue = 7 }));
    try t.expect((S{ .modulus = 12, .residue = 1 }).meet(.{ .modulus = 3, .residue = 2 }).is_bottom);
    var chain = S.constant(0);
    var changes: usize = 0;
    var m: u64 = @as(u64, 1) << 63;
    while (true) {
        const next = chain.join(.{ .modulus = m, .residue = 0 });
        changes += @intFromBool(!std.meta.eql(chain, next));
        chain = next;
        if (m == 1) break;
        m >>= 1;
    }
    try t.expectEqual(@as(usize, 64), changes);
    try t.expectEqual(S.top, chain);
}
test "G37 modular wrapping semantics / nonwrap mod3 disjointness and tile12 alignment" {
    var x = D.top;
    x.facts.range.umin = 0;
    x.facts.range.umax = 100;
    x = x.reduce();
    const three = D.constant(3);
    const a = D.transfer(.add, D.transfer(.mul, x, three, D.top), D.constant(1), D.top);
    const b = D.transfer(.add, D.transfer(.mul, x, three, D.top), D.constant(2), D.top);
    try t.expectEqual(@as(u64, 3), a.effectiveStride().modulus);
    try t.expectEqual(@as(u64, 1), a.effectiveStride().residue);
    try t.expect(a.meet(b).isBottom());
    const unrestricted = D.transfer(.add, D.transfer(.mul, D.top, three, D.top), D.constant(1), D.top);
    const witness: u64 = 0xaaaa_aaaa_aaaa_aaab;
    try t.expectEqual(@as(u64, 2), witness *% 3 +% 1);
    try t.expect(unrestricted.contains(2));
    try t.expect(!unrestricted.meet(D.constant(2)).isBottom());
    var tile = D.top;
    tile.stride = .{ .modulus = 12, .residue = 4 };
    tile.facts.range.umin = 5;
    tile.facts.range.umax = 100;
    tile = tile.reduce();
    try t.expect(tile.isAligned(4));
    try t.expectEqual(@as(u64, 16), tile.facts.range.umin);
    try t.expectEqual(@as(u64, 100), tile.facts.range.umax);
    try t.expect(!tile.isAligned(12));
    for ([_]u64{ 3, 12, 16, 128, 1024 }) |m| {
        var aligned = D.top;
        aligned.stride = .{ .modulus = m, .residue = 0 };
        aligned = aligned.reduce();
        try t.expect(aligned.isAligned(m));
        try t.expect(D.constant(m).isAligned(m));
        try t.expect(!aligned.isAligned(0));
    }
    for ([_]u64{ 3, 12, 16, 128, 1024 }) |m| for (0..64) |v| {
        const d = facts(v, m);
        try t.expect(d.contains(v));
        const low = d.effectiveStride();
        try t.expect(low.contains(v));
    };
}
test "G37 modular product: exhaustive 4/6-bit inputs + 100000 random 64-bit soundness checks" {
    for (0..64) |x| for (0..64) |y| for (ops) |op| {
        const a = facts(x, 3);
        const b = facts(y, 12);
        const out = D.transfer(op, a, b, D.constant(2));
        const expected = evaluate(op, x, y, 2);
        if (!out.contains(expected)) {
            std.debug.print("G37 unsound op={s} x={x} y={x} out={any}\n", .{ @tagName(op), x, y, out });
            return error.UnsoundModular;
        }
    };
    var rng = std.Random.DefaultPrng.init(0x37_2026_100000);
    const random = rng.random();
    for (0..100000) |i| {
        const x = random.int(u64);
        const y = if (i % 3 == 0) random.uintLessThan(u64, 70) else random.int(u64);
        const z = random.int(u64);
        const op = ops[i % ops.len];
        const a = facts(x, 1 + i % 12);
        const b = facts(y, 1 + (i * 7) % 12);
        const out = D.transfer(op, a, b, D.constant(z));
        try t.expect(out.contains(evaluate(op, x, y, z)));
    }
}
const Node = struct {
    op: mod.Op,
    value: u64 = 0,
    tag: u32 = 0,
    lo: u64 = 0,
    hi: u64 = std.math.maxInt(u64),
    kids: eg.language.SmallIds(3) = .{},
    pub fn children(self: *const @This()) []const eg.Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []eg.Id {
        return self.kids.sliceMut();
    }
};
var calls: usize = 0;
const Adapter = struct {
    pub fn op(n: *const Node) mod.Op {
        calls += 1;
        return n.op;
    }
    pub fn constantValue(n: *const Node) u64 {
        return n.value;
    }
    pub fn inputFacts(n: *const Node) D {
        var d = D.top;
        d.facts.range.umin = n.lo;
        d.facts.range.umax = n.hi;
        return d;
    }
};
const Analysis = mod.ModularStrideAnalysis(Node, Adapter);
fn fixture(a: std.mem.Allocator) !void {
    var g = eg.EGraph(Node, Analysis).init(a);
    defer g.deinit();
    const x = try g.add(.{ .op = .unknown, .hi = 100 });
    const three = try g.add(.{ .op = .constant, .value = 3 });
    const one = try g.add(.{ .op = .constant, .value = 1 });
    const two = try g.add(.{ .op = .constant, .value = 2 });
    const mul = try g.add(.{ .op = .mul, .kids = .init(&.{ x, three }) });
    const r1 = try g.add(.{ .op = .add, .kids = .init(&.{ mul, one }) });
    const r2 = try g.add(.{ .op = .add, .kids = .init(&.{ mul, two }) });
    _ = try g.union_(r1, r2);
    _ = try g.rebuild();
    try t.expect(g.classData(r1).isBottom());
}
test "G37 modular E-Class product disjointness, cyclic bounded convergence and idempotence" {
    try fixture(t.allocator);
    for ([_]u64{ std.math.maxInt(u64) - 1, 0x7fff_ffff_ffff_ffff }) |cap| {
        calls = 0;
        var g = eg.EGraph(Node, Analysis).init(t.allocator);
        defer g.deinit();
        try g.beginEpochTracking();
        const x = try g.add(.{ .op = .unknown });
        const one = try g.add(.{ .op = .constant, .value = 1 });
        const c = try g.add(.{ .op = .constant, .value = cap });
        const add = try g.add(.{ .op = .add, .kids = .init(&.{ x, one }) });
        const minimum = try g.add(.{ .op = .umin, .kids = .init(&.{ add, c }) });
        _ = try g.union_(x, minimum);
        _ = try g.rebuild();
        try t.expect(calls < 649);
        try t.expect(g.classData(x).contains(cap));
        var value = g.classData(x).*;
        const dm = D.mergeInto(&value, value);
        try t.expect(!dm.a_changed);
    }
}
test "G37 modular analysis exhaustive OOM" {
    try t.checkAllAllocationFailures(t.allocator, fixture, .{});
}
