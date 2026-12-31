const std = @import("std");
const t = std.testing;
const eg = @import("root.zig");
const kb = @import("known_bits_analysis.zig");
const Op = kb.Op;
const ops = [_]Op{ .bit_and, .bit_or, .bit_xor, .bit_not, .add, .sub, .shl, .lshr, .ashr, .umin, .umax, .smin, .smax, .select };
fn eval(comptime n: u7, op: Op, x_: u64, y_: u64, z_: u64) u64 {
    const U = std.meta.Int(.unsigned, n);
    const I = std.meta.Int(.signed, n);
    const x: U = @intCast(x_);
    const y: U = @intCast(y_);
    const z: U = @intCast(z_);
    const sx: I = @bitCast(x);
    const sy: I = @bitCast(y);
    return switch (op) {
        .bit_and => x & y,
        .bit_or => x | y,
        .bit_xor => x ^ y,
        .bit_not => ~x,
        .add => x +% y,
        .sub => x -% y,
        .shl => if (y_ >= n) 0 else x << @as(std.math.Log2Int(U), @intCast(y)),
        .lshr => if (y_ >= n) 0 else x >> @as(std.math.Log2Int(U), @intCast(y)),
        .ashr => if (y_ >= n) (if (sx < 0) std.math.maxInt(U) else 0) else @as(U, @bitCast(sx >> @as(std.math.Log2Int(U), @intCast(y)))),
        .umin => @min(x, y),
        .umax => @max(x, y),
        .smin => @as(U, @bitCast(@min(sx, sy))),
        .smax => @as(U, @bitCast(@max(sx, sy))),
        .select => if (x != 0) y else z,
        else => unreachable,
    };
}
fn cube(comptime n: u7, index_: usize) kb.ReducedProduct(n) {
    const D = kb.ReducedProduct(n);
    var d = D.top;
    var index = index_;
    for (0..n) |bit| {
        const m = @as(u64, 1) << @as(u6, @intCast(bit));
        switch (index % 3) {
            1 => d.bits.zeros |= m,
            2 => d.bits.ones |= m,
            else => {},
        }
        index /= 3;
    }
    return d.reduce();
}
fn checkPair(comptime n: u7, a: kb.ReducedProduct(n), b: kb.ReducedProduct(n), z: u64) !void {
    const D = kb.ReducedProduct(n);
    for (ops) |op| {
        const out = D.transfer(op, a, b, D.constant(z));
        for (0..@as(usize, 1) << n) |x| if (a.contains(x)) {
            for (0..@as(usize, 1) << n) |y| if (b.contains(y)) {
                const v = eval(n, op, x, y, z);
                if (!out.contains(v)) {
                    std.debug.print("G36 unsound n={d} op={s} x={d} y={d} out={any}\n", .{ n, @tagName(op), x, y, out });
                    return error.UnsoundTransfer;
                }
            };
        };
    }
}

test "G36 KnownBits transfer truth tables: all 4-bit cubes and all 6-bit concrete pairs" {
    for (0..81) |a| for (0..81) |b| try checkPair(4, cube(4, a), cube(4, b), (a + b) % 16);
    for (0..64) |a| for (0..64) |b| try checkPair(6, kb.ReducedProduct(6).constant(a), kb.ReducedProduct(6).constant(b), (a + 3 * b) % 64);
    // Six-bit nonconstant reduced-product pairs: variable carries/shifts, masks,
    // signed/unsigned wrapping, and conditionals; every concretization checked.
    for (0..64) |i| for (0..64) |j| {
        var a = cube(6, (i * 37) % 729);
        var b = cube(6, (j * 53 + 17) % 729);
        a.range.umin = i % 32;
        a.range.umax = @min(63, i % 32 + 20);
        b.range.smin = -32 + @as(i64, @intCast(j % 24));
        b.range.smax = @as(i64, @intCast(j % 24));
        a = a.reduce();
        b = b.reduce();
        if (!a.is_bottom and !b.is_bottom) try checkPair(6, a, b, (i + j) % 64);
    };
}

test "G36 exact mutual reduction: exhaustive 4-bit bits x signed interval x unsigned interval" {
    const D = kb.ReducedProduct(4);
    for (0..81) |pat| for (0..16) |ul| for (ul..16) |uh| for (0..16) |sl_| for (sl_..16) |sh_| {
        var input = cube(4, pat);
        input.range = .{ .umin = ul, .umax = uh, .smin = @as(i64, @intCast(sl_)) - 8, .smax = @as(i64, @intCast(sh_)) - 8 };
        const out = input.reduce();
        var expected = D.top;
        expected.bits.zeros = std.math.maxInt(u64);
        expected.bits.ones = D.mask;
        expected.range = .{ .umin = D.mask, .umax = 0, .smin = 7, .smax = -8 };
        var count: usize = 0;
        for (0..16) |v| if (input.contains(v)) {
            count += 1;
            const c = D.constant(v);
            expected.bits.zeros &= ~v;
            expected.bits.ones &= v;
            expected.range.umin = @min(expected.range.umin, v);
            expected.range.umax = @max(expected.range.umax, v);
            expected.range.smin = @min(expected.range.smin, c.range.smin);
            expected.range.smax = @max(expected.range.smax, c.range.smax);
            try t.expect(out.contains(v));
        };
        if (count == 0) try t.expect(out.is_bottom) else try t.expectEqual(expected, out);
    };
}

test "G36 semilattice, bottom fail-closed, native 64-bit wrap and saturated shifts" {
    const D = kb.KnownBitsRange64;
    const vals = [_]u64{ 0, 1, 2, 3, 63, 64, 65, 127, 128, (@as(u64, 1) << 63) - 1, @as(u64, 1) << 63, std.math.maxInt(u64) - 1, std.math.maxInt(u64) };
    for (vals) |x| for (vals) |y| for (ops) |op| {
        const out = D.transfer(op, D.constant(x), D.constant(y), D.constant(7));
        try t.expectEqual(eval(64, op, x, y, 7), out.constantValue().?);
    };
    for (0..81) |i| for (0..81) |j| {
        const a = cube(4, i);
        const b = cube(4, j);
        const c = cube(4, (i * 13 + j * 7) % 81);
        try t.expectEqual(a.meet(b), b.meet(a));
        try t.expectEqual(a, a.meet(a));
        try t.expectEqual(a.meet(b).meet(c), a.meet(b.meet(c)));
    };
    const bot = D.constant(3).meet(D.constant(4));
    try t.expect(bot.is_bottom);
    try t.expect(!bot.isAligned(4) and !bot.knownNonZero());
    try t.expect(bot.constantValue() == null);
    var range = D.top;
    range.range.umin = 16;
    range.range.umax = 31;
    range.bits.zeros = 3;
    range = range.reduce();
    try t.expect(range.isAligned(4));
    try t.expectEqual(@as(u64, 16), range.range.umin);
    try t.expectEqual(@as(u64, 28), range.range.umax);
    var conflict = D.top;
    conflict.bits = .{ .zeros = 1, .ones = 1 };
    try t.expect(conflict.reduce().is_bottom);
    var signed_wrap = D.top;
    signed_wrap.range = .{ .smin = -4, .smax = -1, .umin = std.math.maxInt(u64) - 3, .umax = std.math.maxInt(u64) };
    signed_wrap = signed_wrap.reduce();
    var positive = D.top;
    positive.range = .{ .smin = 2, .smax = 7, .umin = 2, .umax = 7 };
    positive = positive.reduce();
    for (ops) |op| for (0..4) |i| for (2..8) |j| try t.expect(D.transfer(op, signed_wrap, positive, D.constant(0)).contains(eval(64, op, std.math.maxInt(u64) - 3 + i, j, 0)));
}

const Node = struct {
    op: Op,
    value: u64 = 0,
    kids: eg.language.SmallIds(3) = .{},
    pub fn children(self: *const @This()) []const eg.Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []eg.Id {
        return self.kids.sliceMut();
    }
};
const Adapter = struct {
    pub fn op(n: *const Node) Op {
        return n.op;
    }
    pub fn constantValue(n: *const Node) u64 {
        return n.value;
    }
};
const Analysis = kb.KnownBitsAnalysis(Node, Adapter);
fn graphFixture(a: std.mem.Allocator) !void {
    var g = eg.EGraph(Node, Analysis).init(a);
    defer g.deinit();
    const x = try g.add(.{ .op = .unknown });
    const four = try g.add(.{ .op = .constant, .value = 4 });
    const mask = try g.add(.{ .op = .constant, .value = 15 });
    const plus = try g.add(.{ .op = .add, .kids = .init(&.{ x, four }) });
    const root = try g.add(.{ .op = .bit_and, .kids = .init(&.{ plus, mask }) });
    _ = try g.rebuild();
    try t.expect(g.classData(root).constantValue() == null);
    try t.expectEqual(@as(u64, 15), g.classData(root).range.umax);
    const sixteen = try g.add(.{ .op = .constant, .value = 16 });
    _ = try g.union_(x, sixteen);
    _ = try g.rebuild();
    try t.expectEqual(@as(u64, 20), g.classData(plus).constantValue().?);
    try t.expectEqual(@as(u64, 4), g.classData(root).constantValue().?);
    try t.expect(g.classData(root).isAligned(4) and g.classData(root).knownNonZero());
    const one = try g.add(.{ .op = .constant, .value = 1 });
    const parent = try g.add(.{ .op = .add, .kids = .init(&.{ root, one }) });
    const five = try g.add(.{ .op = .constant, .value = 5 });
    _ = try g.union_(root, five);
    _ = try g.rebuild();
    try t.expect(g.classData(root).is_bottom and g.classData(parent).is_bottom);
    try t.expect(!g.classData(root).isAligned(4));
}
test "G36 incremental E-Class constant/mask analysis and bottom propagation" {
    try graphFixture(t.allocator);
}
test "G36 mega-egraph: 4096 aligned address nodes and incremental constant propagation" {
    const a = t.allocator;
    var g = eg.EGraph(Node, Analysis).init(a);
    defer g.deinit();
    try t.expect(@sizeOf(kb.KnownBitsRange64) <= 64);
    const variable = try g.add(.{ .op = .unknown });
    const alignment = try g.add(.{ .op = .constant, .value = ~@as(u64, 15) });
    const step = try g.add(.{ .op = .constant, .value = 16 });
    var root = try g.add(.{ .op = .bit_and, .kids = .init(&.{ variable, alignment }) });
    for (0..4096) |_| {
        root = try g.add(.{ .op = .add, .kids = .init(&.{ root, step }) });
        try t.expect(g.classData(root).isAligned(16));
    }
    _ = try g.rebuild();
    try t.expect(g.classData(root).constantValue() == null);
    const known = try g.add(.{ .op = .constant, .value = 32 });
    _ = try g.union_(variable, known);
    _ = try g.rebuild();
    try t.expectEqual(@as(u64, 65568), g.classData(root).constantValue().?);
    try t.expect(g.classData(root).isAligned(16));
}

test "G36 exhaustive OOM: inline zero-allocation analysis with incremental E-Graph rebuild" {
    try t.checkAllAllocationFailures(t.allocator, graphFixture, .{});
}

test "G36 v2 bounded interval refinement is sound, bit-monotone and finite" {
    const D = kb.ReducedProduct(4);
    for (0..81) |pattern| for (0..16) |lo| for (lo..16) |hi| {
        var a = cube(4, pattern);
        a.interval_refinements = D.max_interval_refinements - 1;
        var b = D.top;
        b.range.umin = lo;
        b.range.umax = hi;
        b = b.reduce();
        const before = a;
        _ = D.mergeBoundedInto(&a, b);
        for (0..16) |v| if (before.contains(v) and b.contains(v)) try t.expect(a.contains(v));
        if (!a.is_bottom) {
            try t.expect(a.bits.zeros & before.bits.zeros == before.bits.zeros);
            try t.expect(a.bits.ones & before.bits.ones == before.bits.ones);
        }
    };
    const W = kb.ReducedProduct(6);
    var a = W.top;
    var widened = false;
    for (1..61) |lo| {
        var b = W.top;
        b.range.umin = lo;
        b = b.reduce();
        const old = a;
        _ = W.mergeBoundedInto(&a, b);
        try t.expect(a.contains(60));
        try t.expect(a.bits.zeros & old.bits.zeros == old.bits.zeros and a.bits.ones & old.bits.ones == old.bits.ones);
        widened = widened or a.intervals_frozen;
    }
    try t.expect(widened);
    try t.expect(@sizeOf(kb.KnownBitsRange64) <= 64);
    var wide = kb.KnownBitsRange64.top;
    var changes: usize = 0;
    for (1..1001) |lo| {
        var b = kb.KnownBitsRange64.top;
        b.range.umin = lo;
        b = b.reduce();
        const dm = kb.KnownBitsRange64.mergeBoundedInto(&wide, b);
        changes += @intFromBool(dm.a_changed);
        try t.expect(wide.contains(std.math.maxInt(u64)));
    }
    try t.expect(changes <= kb.KnownBitsRange64.max_interval_refinements);
    try t.expect(wide.intervals_frozen);
    var g = eg.EGraph(Node, Analysis).init(t.allocator);
    defer g.deinit();
    const one = try g.add(.{ .op = .constant, .value = 1 });
    const malformed = try g.add(.{ .op = .constant, .value = 42, .kids = .init(&.{one}) });
    try t.expectEqual(kb.KnownBitsRange64.top, g.classData(malformed).*);
}
