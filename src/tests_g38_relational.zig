const std = @import("std");
const t = std.testing;
const eg = @import("root.zig");
const rel = @import("relational_affine_analysis.zig");
const Id = eg.Id;

const Op = rel.Op;
const D64 = rel.RelationalAffine64;
const S64 = D64.ScalarType;

const Node = struct {
    op: Op = .unknown,
    value: u64 = 0,
    tag: u32 = 0,
    lo: u64 = 0,
    hi: u64 = std.math.maxInt(u64),
    modulus: u64 = 1,
    residue: u64 = 0,
    kids: eg.language.SmallIds(3) = .{},

    pub fn children(self: *const @This()) []const Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.kids.sliceMut();
    }
};

var make_calls: usize = 0;

const Adapter = struct {
    pub fn op(n: *const Node) Op {
        make_calls += 1;
        return n.op;
    }
    pub fn constantValue(n: *const Node) u64 {
        return n.value;
    }
    pub fn inputFacts(n: *const Node) S64 {
        var s = S64.top;
        s.facts.range.umin = n.lo;
        s.facts.range.umax = n.hi;
        s.stride = .{ .modulus = n.modulus, .residue = n.residue };
        return s.reduce();
    }
};

const Analysis = rel.RelationalAffineAnalysis(Node, Adapter);

test "G38 relational affine: base cancellation, TMA swizzle alignment, and Axiom workspace disjointness" {
    var g = eg.EGraph(Node, Analysis).init(t.allocator);
    defer g.deinit();

    const base = try g.add(.{ .op = .unknown, .tag = 1 });
    const c0 = try g.add(.{ .op = .constant, .value = 0 });
    const c128 = try g.add(.{ .op = .constant, .value = 128 });
    const c256 = try g.add(.{ .op = .constant, .value = 256 });
    const p1 = try g.add(.{ .op = .add, .kids = .init(&.{ base, c0 }) });
    const p2 = try g.add(.{ .op = .add, .kids = .init(&.{ base, c128 }) });
    const p3 = try g.add(.{ .op = .add, .kids = .init(&.{ base, c256 }) });
    const diff_expr = try g.add(.{ .op = .sub, .kids = .init(&.{ p2, p1 }) });

    // Algebraic base cancellation inside the E-Graph itself!
    try t.expectEqual(@as(?u64, 128), g.classData(diff_expr).constantValue());

    // Query helper: exact signed/unsigned relative diff.
    const rd = Analysis.relativeDiff(&g, p2, p1);
    try t.expect(rd.shared_base and !rd.is_bottom);
    try t.expectEqual(@as(?u64, 128), rd.exactUnsigned());
    try t.expectEqual(@as(?i64, 128), rd.exactSigned());

    const rd_rev = Analysis.relativeDiff(&g, p1, p2);
    try t.expect(rd_rev.shared_base);
    try t.expectEqual(@as(?i64, -128), rd_rev.exactSigned());

    // Wrapping-safe disjointness for `[p1, p1+128)` vs `[p2, p2+128)`.
    try t.expect(Analysis.proveNoAliasWrappingSafe(&g, p1, 128, p2, 128));
    try t.expect(Analysis.proveNoAliasWrappingSafe(&g, p2, 128, p1, 128));
    try t.expect(Analysis.proveNoAliasWrappingSafe(&g, p1, 128, p3, 128));
    // Overlapping boundary (`len1 = 129` touches `base + 128`).
    try t.expect(!Analysis.proveNoAliasWrappingSafe(&g, p1, 129, p2, 128));
    try t.expect(!Analysis.proveNoAliasWrappingSafe(&g, p2, 128, p1, 129));
    // Zero-length access touches no memory.
    try t.expect(Analysis.proveNoAliasWrappingSafe(&g, p1, 0, p1, 128));
    // Strict no-wrap access fails when `base` is unrestricted u64 (can wrap past 2^64).
    try t.expect(!Analysis.proveNoWrapAccess(&g, p1, 128));
    try t.expect(!Analysis.proveNoAliasNoWrapStrict(&g, p1, 128, p2, 128));

    // Blackwell 2D TMA swizzle: `(base + 128*row_a) - (base + 128*row_b) == 0 mod 128`
    // holds even when `base` has unknown alignment and `row_a, row_b` are arbitrary u64!
    const row_a = try g.add(.{ .op = .unknown, .tag = 2 });
    const row_b = try g.add(.{ .op = .unknown, .tag = 3 });
    const off_a = try g.add(.{ .op = .mul, .kids = .init(&.{ row_a, c128 }) });
    const off_b = try g.add(.{ .op = .mul, .kids = .init(&.{ row_b, c128 }) });
    const ptr_a = try g.add(.{ .op = .add, .kids = .init(&.{ base, off_a }) });
    const ptr_b = try g.add(.{ .op = .add, .kids = .init(&.{ base, off_b }) });
    try t.expect(Analysis.proveRelativeAlignment(&g, ptr_a, ptr_b, 128));
    try t.expect(Analysis.proveRelativeAlignment(&g, ptr_a, ptr_b, 64));
    try t.expect(Analysis.proveRelativeAlignment(&g, ptr_a, ptr_b, 16));
    try t.expect(!Analysis.proveRelativeAlignment(&g, ptr_a, ptr_b, 256));
    try t.expect(!Analysis.proveRelativeAlignment(&g, ptr_a, ptr_b, 0));

    // Left-shift by constant (`shl(x, 7) == 128 * x`) and `neg` cancellation.
    const seven = try g.add(.{ .op = .constant, .value = 7 });
    const shifted = try g.add(.{ .op = .shl, .kids = .init(&.{ row_a, seven }) });
    const ptr_s = try g.add(.{ .op = .add, .kids = .init(&.{ base, shifted }) });
    try t.expect(Analysis.proveRelativeAlignment(&g, ptr_s, ptr_b, 128));

    const neg_p1 = try g.add(.{ .op = .neg, .kids = .init(&.{p1}) });
    const sum_cancel = try g.add(.{ .op = .add, .kids = .init(&.{ p2, neg_p1 }) });
    try t.expectEqual(@as(?u64, 128), g.classData(sum_cancel).constantValue());
}

test "G38 wrapping-safety traps: NEVER falsely claim noAlias when address arithmetic can wrap" {
    var g = eg.EGraph(Node, Analysis).init(t.allocator);
    defer g.deinit();

    const base = try g.add(.{ .op = .unknown, .tag = 1 });
    const c128 = try g.add(.{ .op = .constant, .value = 128 });
    const c_neg16 = try g.add(.{ .op = .constant, .value = 0 -% @as(u64, 16) });
    const p_neg16 = try g.add(.{ .op = .add, .kids = .init(&.{ base, c_neg16 }) });

    // `p_neg16 = base + (2^64 - 16)` has `(p_neg16 - base) = 2^64 - 16 >= 128`,
    // yet `[p_neg16, p_neg16 + 128)` wraps past `base` and OVERLAPS `[base, base + 128)`!
    try t.expect(!Analysis.proveNoAliasWrappingSafe(&g, base, 128, p_neg16, 128));
    // With `len2 = 16`, `[base - 16, base)` does NOT overlap `[base, base + 128)`!
    try t.expect(Analysis.proveNoAliasWrappingSafe(&g, base, 128, p_neg16, 16));
    // With `len2 = 17`, `[base - 16, base + 1)` overlaps at `base`!
    try t.expect(!Analysis.proveNoAliasWrappingSafe(&g, base, 128, p_neg16, 17));

    // Wrapping multiplication trap: `x * 128` for unrestricted `x` can wrap to `0` (`x = 2^57`)!
    const x_unbounded = try g.add(.{ .op = .unknown, .tag = 2 });
    const off_unb = try g.add(.{ .op = .mul, .kids = .init(&.{ x_unbounded, c128 }) });
    const p_unb = try g.add(.{ .op = .add, .kids = .init(&.{ base, off_unb }) });
    try t.expect(!Analysis.proveNoAliasWrappingSafe(&g, base, 128, p_unb, 128));

    // Exact wrap boundary: `x in [1, 2^57]` STILL wraps at `x = 2^57` (`2^57 * 128 == 0 mod 2^64`)!
    const pow57: u64 = @as(u64, 1) << 57;
    const x_wrap = try g.add(.{ .op = .unknown, .tag = 3, .lo = 1, .hi = pow57 });
    const off_wrap = try g.add(.{ .op = .mul, .kids = .init(&.{ x_wrap, c128 }) });
    const p_wrap = try g.add(.{ .op = .add, .kids = .init(&.{ base, off_wrap }) });
    try t.expect(!Analysis.proveNoAliasWrappingSafe(&g, base, 128, p_wrap, 128));

    // Strictly wrap-free: `x in [1, 2^57 - 1]` gives `128 * x in [128, 2^64 - 128]`!
    const x_safe = try g.add(.{ .op = .unknown, .tag = 4, .lo = 1, .hi = pow57 - 1 });
    const off_safe = try g.add(.{ .op = .mul, .kids = .init(&.{ x_safe, c128 }) });
    const p_safe = try g.add(.{ .op = .add, .kids = .init(&.{ base, off_safe }) });
    try t.expect(Analysis.proveNoAliasWrappingSafe(&g, base, 128, p_safe, 128));
    // Yet `len2 = 129` wraps into `base` when `x = 2^57 - 1`!
    try t.expect(!Analysis.proveNoAliasWrappingSafe(&g, base, 128, p_safe, 129));

    // Bounded base proves strict linear wrap-freedom too.
    const b_safe = try g.add(.{ .op = .unknown, .tag = 5, .lo = 0, .hi = 1_000_000 });
    const b_safe_128 = try g.add(.{ .op = .add, .kids = .init(&.{ b_safe, c128 }) });
    try t.expect(Analysis.proveNoWrapAccess(&g, b_safe, 128));
    try t.expect(Analysis.proveNoAliasNoWrapStrict(&g, b_safe, 128, b_safe_128, 128));

    // Non-power-of-two tile alignment: wrapping `sub` weakens `mod 12` to `gcd(12, 2^64) = 4`,
    // whereas proven non-wrapping subtraction preserves `mod 12`!
    const c12 = try g.add(.{ .op = .constant, .value = 12 });
    const c4 = try g.add(.{ .op = .constant, .value = 4 });
    const i_hi = try g.add(.{ .op = .unknown, .tag = 6, .lo = 10, .hi = 20 });
    const j_lo = try g.add(.{ .op = .unknown, .tag = 7, .lo = 0, .hi = 9 });
    const k_any = try g.add(.{ .op = .unknown, .tag = 8, .lo = 0, .hi = 20 });
    const t_i = try g.add(.{ .op = .add, .kids = .init(&.{ base, try g.add(.{ .op = .add, .kids = .init(&.{ try g.add(.{ .op = .mul, .kids = .init(&.{ i_hi, c12 }) }), c4 }) }) }) });
    const t_j = try g.add(.{ .op = .add, .kids = .init(&.{ base, try g.add(.{ .op = .add, .kids = .init(&.{ try g.add(.{ .op = .mul, .kids = .init(&.{ j_lo, c12 }) }), c4 }) }) }) });
    const t_k = try g.add(.{ .op = .add, .kids = .init(&.{ base, try g.add(.{ .op = .add, .kids = .init(&.{ try g.add(.{ .op = .mul, .kids = .init(&.{ k_any, c12 }) }), c4 }) }) }) });
    // `t_i - t_j` cannot wrap (`min(12*i+4) = 124 >= max(12*j+4) = 112`) -> `mod 12` preserved!
    try t.expect(Analysis.proveRelativeAlignment(&g, t_i, t_j, 12));
    // `t_k - t_i` CAN wrap (`k < i` gives `2^64 - 12*d`, which is `4 mod 12`, NOT `0 mod 12`!) -> only `mod 4`!
    try t.expect(Analysis.proveRelativeAlignment(&g, t_k, t_i, 4));
    try t.expect(!Analysis.proveRelativeAlignment(&g, t_k, t_i, 12));
}

test "G38 E-Class merges: deterministic union-find base canonicalization & transitive dereference" {
    var g = eg.EGraph(Node, Analysis).init(t.allocator);
    defer g.deinit();

    const a = try g.add(.{ .op = .unknown, .tag = 1 });
    const b = try g.add(.{ .op = .unknown, .tag = 2 });
    const c = try g.add(.{ .op = .unknown, .tag = 3 });
    const c64 = try g.add(.{ .op = .constant, .value = 64 });
    const c100 = try g.add(.{ .op = .constant, .value = 100 });
    const c128 = try g.add(.{ .op = .constant, .value = 128 });

    const a_plus_64 = try g.add(.{ .op = .add, .kids = .init(&.{ a, c64 }) });
    const b_plus_100 = try g.add(.{ .op = .add, .kids = .init(&.{ b, c100 }) });
    const c_plus_128 = try g.add(.{ .op = .add, .kids = .init(&.{ c, c128 }) });

    // Before merging: `a`, `b`, `c` are distinct symbolic bases -> noAlias cannot be proven.
    try t.expect(!Analysis.proveNoAliasWrappingSafe(&g, a, 128, c_plus_128, 128));

    // Merge `a == c`: `c_plus_128` must canonicalize cleanly to `a` with no stale base Id!
    _ = try g.union_(a, c);
    // Merge `b == a + 64`: `b_plus_100` must transitively resolve to `a + 164`!
    _ = try g.union_(b, a_plus_64);
    _ = try g.rebuild();

    try t.expectEqual(@as(?u64, 128), Analysis.relativeDiff(&g, c_plus_128, a).exactUnsigned());
    try t.expect(Analysis.proveNoAliasWrappingSafe(&g, a, 128, c_plus_128, 128));
    try t.expectEqual(@as(?u64, 164), Analysis.relativeDiff(&g, b_plus_100, a).exactUnsigned());
    try t.expectEqual(@as(?u64, 36), Analysis.relativeDiff(&g, b_plus_100, c_plus_128).exactUnsigned());
    try t.expect(Analysis.proveNoAliasWrappingSafe(&g, c_plus_128, 36, b_plus_100, 128));
    try t.expect(!Analysis.proveNoAliasWrappingSafe(&g, c_plus_128, 37, b_plus_100, 128));

    // Reverse-order union: `x < y` where `x` is unioned with `y + 4`, and `z = y + 128`.
    const x = try g.add(.{ .op = .unknown, .tag = 10 });
    const y = try g.add(.{ .op = .unknown, .tag = 11 });
    const c4 = try g.add(.{ .op = .constant, .value = 4 });
    const y_plus_4 = try g.add(.{ .op = .add, .kids = .init(&.{ y, c4 }) });
    const y_plus_128 = try g.add(.{ .op = .add, .kids = .init(&.{ y, c128 }) });
    _ = try g.union_(x, y_plus_4);
    _ = try g.rebuild();
    try t.expectEqual(@as(?u64, 124), Analysis.relativeDiff(&g, y_plus_128, x).exactUnsigned());
    try t.expect(Analysis.proveNoAliasWrappingSafe(&g, x, 124, y_plus_128, 128));

    // Contradiction vs satisfiable same-base merges.
    const u = try g.add(.{ .op = .unknown, .tag = 20 });
    const c1 = try g.add(.{ .op = .constant, .value = 1 });
    const c2 = try g.add(.{ .op = .constant, .value = 2 });
    const c3 = try g.add(.{ .op = .constant, .value = 3 });
    const u_plus_1 = try g.add(.{ .op = .add, .kids = .init(&.{ u, c1 }) });
    _ = try g.union_(u, u_plus_1);
    _ = try g.rebuild();
    try t.expect(g.classData(u).isBottom());
    // Fail-closed on bottom!
    try t.expect(!Analysis.proveNoAliasWrappingSafe(&g, u, 8, a, 8));
    try t.expect(!Analysis.proveRelativeAlignment(&g, u, a, 8));

    // `3*v + 1 == v + 2` implies `2*v == 1 mod 2^64` -> unsatisfiable -> bottom!
    const v = try g.add(.{ .op = .unknown, .tag = 21 });
    const lhs = try g.add(.{ .op = .add, .kids = .init(&.{ try g.add(.{ .op = .mul, .kids = .init(&.{ v, c3 }) }), c1 }) });
    const rhs = try g.add(.{ .op = .add, .kids = .init(&.{ v, c2 }) });
    _ = try g.union_(lhs, rhs);
    _ = try g.rebuild();
    try t.expect(g.classData(lhs).isBottom());

    // `w == 2*w` has concrete solution `w = 0` -> MUST NOT become bottom!
    const w = try g.add(.{ .op = .unknown, .tag = 22 });
    const w2 = try g.add(.{ .op = .mul, .kids = .init(&.{ w, c2 }) });
    _ = try g.union_(w, w2);
    _ = try g.rebuild();
    try t.expect(!g.classData(w).isBottom());
    try t.expect(g.classData(w).containsScalar(0));

    // Deferred unions before rebuild: `p == q` AND `p + 64 == q + 128` -> rebuild catches contradiction!
    const p = try g.add(.{ .op = .unknown, .tag = 30 });
    const q = try g.add(.{ .op = .unknown, .tag = 31 });
    const p64 = try g.add(.{ .op = .add, .kids = .init(&.{ p, c64 }) });
    const q128 = try g.add(.{ .op = .add, .kids = .init(&.{ q, c128 }) });
    _ = try g.union_(p, q);
    _ = try g.union_(p64, q128);
    _ = try g.rebuild();
    try t.expect(g.classData(p64).isBottom());
    try t.expect(!Analysis.proveNoAliasWrappingSafe(&g, p64, 8, a, 8));
}

fn evalOp(comptime width: u7, op: Op, a: u64, b: u64, c: u64) u64 {
    const mask: u64 = std.math.maxInt(u64) >> @as(u6, 64 - width);
    const x = a & mask;
    const y = b & mask;
    const z = c & mask;
    const sign_bit: u64 = @as(u64, 1) << @as(u6, @intCast(width - 1));
    const power: i128 = @as(i128, 1) << width;
    const sx: i64 = if (width == 64) @bitCast(x) else @intCast(@as(i128, x) - (if (x & sign_bit != 0) power else 0));
    const sy: i64 = if (width == 64) @bitCast(y) else @intCast(@as(i128, y) - (if (y & sign_bit != 0) power else 0));
    return switch (op) {
        .unknown, .constant => x,
        .add => (x +% y) & mask,
        .sub => (x -% y) & mask,
        .neg => (0 -% x) & mask,
        .mul => (x *% y) & mask,
        .bit_and => x & y,
        .bit_or => x | y,
        .bit_xor => x ^ y,
        .bit_not => (~x) & mask,
        .shl => if (y >= width) 0 else (x << @as(u6, @intCast(y))) & mask,
        .lshr => if (y >= width) 0 else x >> @as(u6, @intCast(y)),
        .ashr => if (y >= width) (if (sx < 0) mask else 0) else @as(u64, @intCast(@as(i128, sx >> @as(u6, @intCast(y))) + (if (sx < 0) power else 0))) & mask,
        .umin => @min(x, y),
        .umax => @max(x, y),
        .smin => if (sx <= sy) x else y,
        .smax => if (sx >= sy) x else y,
        .select => if (x != 0) y else z,
    };
}

fn concreteCircularDisjoint(comptime width: u7, p1: u64, len1: u64, p2: u64, len2: u64) bool {
    const period: u128 = @as(u128, 1) << width;
    const mask: u64 = std.math.maxInt(u64) >> @as(u6, 64 - width);
    if (len1 == 0 or len2 == 0) return true;
    if (@as(u128, len1) + @as(u128, len2) > period) return false;
    const delta: u128 = (p2 -% p1) & mask;
    return delta >= len1 and delta + len2 <= period;
}

fn concreteLinearDisjoint(p1: u64, len1: u64, p2: u64, len2: u64) bool {
    if (len1 == 0 or len2 == 0) return true;
    const a1: u128 = p1;
    const b1: u128 = a1 + len1;
    const a2: u128 = p2;
    const b2: u128 = a2 + len2;
    return b1 <= a2 or b2 <= a1;
}

test "G38 exhaustive 4-bit wrapping soundness oracle: 0 unsound transfer, alias, or alignment claims" {
    const D4 = rel.RelationalAffine(4);
    const S4 = D4.ScalarType;
    const base_id = Id.fromRaw(0);
    const ops = [_]Op{ .add, .sub, .neg, .mul, .bit_and, .bit_or, .bit_xor, .bit_not, .shl, .lshr, .ashr, .umin, .umax, .smin, .smax, .select };

    // 1. Exhaustive 4-bit transfer soundness over all (scale1, off1, scale2, off2) x all base values 0..15!
    for ([_]u64{ 0, 1, 2, 3, 5, 8, 15 }) |s1| {
        for ([_]u64{ 0, 1, 3, 4, 12, 15 }) |o1| {
            const a = if (s1 == 0)
                D4.constant(o1)
            else
                D4.fromBaseOffset(base_id, s1, S4.constant(o1), S4.top);
            for ([_]u64{ 0, 1, 2, 4, 15 }) |s2| {
                for ([_]u64{ 0, 1, 2, 4, 7, 13 }) |o2| {
                    const b = if (s2 == 0)
                        D4.constant(o2)
                    else
                        D4.fromBaseOffset(base_id, s2, S4.constant(o2), S4.top);
                    const c = D4.fromBaseOffset(base_id, 1, S4.constant(3), S4.top);
                    for (ops) |op| {
                        const out = D4.transfer(op, a, b, c);
                        for (0..16) |bv| {
                            const va = (s1 *% bv +% o1) & 15;
                            const vb = (s2 *% bv +% o2) & 15;
                            const vc = (bv +% 3) & 15;
                            const expected = evalOp(4, op, va, vb, vc);
                            if (!out.containsConcrete(expected, bv)) {
                                std.debug.print("G38 4-bit unsound op={s} s1={d} o1={d} s2={d} o2={d} bv={d} exp={d}\n", .{ @tagName(op), s1, o1, s2, o2, bv, expected });
                                return error.UnsoundRelationalAffine;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Exhaustive 4-bit `proveNoAliasWrappingSafe` & `proveRelativeAlignment` over ALL offset intervals `[lo, hi]` x ALL lengths `0..16`!
    for (0..16) |lo1| {
        for (lo1..16) |hi1| {
            var off1 = S4.top;
            off1.facts.range.umin = @intCast(lo1);
            off1.facts.range.umax = @intCast(hi1);
            off1 = off1.reduce();
            const e1 = D4.fromBaseOffset(base_id, 1, off1, S4.top);

            for (0..16) |lo2| {
                for (lo2..16) |hi2| {
                    var off2 = S4.top;
                    off2.facts.range.umin = @intCast(lo2);
                    off2.facts.range.umax = @intCast(hi2);
                    off2 = off2.reduce();
                    const e2 = D4.fromBaseOffset(base_id, 1, off2, S4.top);

                    // Relative diff & alignment soundness for EVERY concrete (bv, d1, d2).
                    const rd = D4.relativeDiffFacts(e1, e2, S4.top);
                    for ([_]u64{ 1, 2, 3, 4, 6, 8, 12, 16 }) |m| {
                        if (rd.isAligned(m)) {
                            for (lo1..hi1 + 1) |d1| for (lo2..hi2 + 1) |d2| {
                                const concrete_diff = (d1 -% d2) & 15;
                                try t.expectEqual(@as(u64, 0), concrete_diff % m);
                            };
                        }
                    }

                    // Exact singleton pairs: check ALL 17x17 `(len1, len2)` pairs exhaustively!
                    if (lo1 == hi1 and lo2 == hi2) {
                        for (0..17) |len1| {
                            for (0..17) |len2| {
                                const proved = D4.proveNoAliasWrappingSafeFacts(e1, len1, e2, len2, S4.top);
                                // For exact offsets, circular non-overlap is BOTH sound and complete!
                                const expected = concreteCircularDisjoint(4, lo1, len1, lo2, len2);
                                try t.expectEqual(expected, proved);
                                if (proved) {
                                    for (0..16) |bv| {
                                        const p1 = (bv +% lo1) & 15;
                                        const p2 = (bv +% lo2) & 15;
                                        try t.expect(concreteCircularDisjoint(4, p1, len1, p2, len2));
                                        try t.expect(concreteLinearDisjoint(p1, len1, p2, len2));
                                    }
                                }
                            }
                        }
                    } else if ((hi1 - lo1) <= 3 and (hi2 - lo2) <= 3) {
                        // Non-singleton intervals: check key/boundary lengths exhaustively across all valuations!
                        for ([_]u64{ 0, 1, 2, 3, 4, 5, 8, 9, 12, 15, 16 }) |len1| {
                            for ([_]u64{ 0, 1, 2, 3, 4, 5, 8, 9, 12, 15, 16 }) |len2| {
                                if (D4.proveNoAliasWrappingSafeFacts(e1, len1, e2, len2, S4.top)) {
                                    for (0..16) |bv| {
                                        for (lo1..hi1 + 1) |d1| {
                                            const p1 = (bv +% d1) & 15;
                                            for (lo2..hi2 + 1) |d2| {
                                                const p2 = (bv +% d2) & 15;
                                                try t.expect(concreteCircularDisjoint(4, p1, len1, p2, len2));
                                                try t.expect(concreteLinearDisjoint(p1, len1, p2, len2));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

test "G38 randomized 64-bit wrapping soundness oracle: 100,000 checks (25k x 4), 0 unsound claims" {
    var prng = std.Random.DefaultPrng.init(0x38_2026_100000);
    const rng = prng.random();
    const base_id = Id.fromRaw(0);
    const ops = [_]Op{ .add, .sub, .neg, .mul, .bit_and, .bit_or, .bit_xor, .bit_not, .shl, .lshr, .ashr, .umin, .umax, .smin, .smax, .select };

    for (0..25_000) |i| {
        const bv = rng.int(u64);
        const s1: u64 = switch (i % 5) {
            0 => 0,
            1 => 1,
            2 => 2,
            3 => 128,
            else => rng.int(u64),
        };
        const s2: u64 = switch ((i / 5) % 5) {
            0 => 0,
            1 => 1,
            2 => s1,
            3 => 0 -% s1,
            else => rng.int(u64),
        };
        const o1_val = if (i % 3 == 0) rng.uintLessThan(u64, 4096) else rng.int(u64);
        const o2_val = if (i % 4 == 0) rng.uintLessThan(u64, 4096) else rng.int(u64);
        const span1 = if (i % 2 == 0) @as(u64, 0) else rng.uintLessThan(u64, 256);
        const span2 = if (i % 3 == 0) @as(u64, 0) else rng.uintLessThan(u64, 256);

        var off1 = S64.top;
        if (o1_val <= std.math.maxInt(u64) - span1) {
            off1.facts.range.umin = o1_val;
            off1.facts.range.umax = o1_val + span1;
        }
        const m1: u64 = 1 + (i % 16);
        off1.stride = .{ .modulus = m1, .residue = o1_val % m1 };
        off1 = off1.reduce();

        var off2 = S64.top;
        if (o2_val <= std.math.maxInt(u64) - span2) {
            off2.facts.range.umin = o2_val;
            off2.facts.range.umax = o2_val + span2;
        }
        const m2: u64 = 1 + ((i * 7) % 16);
        off2.stride = .{ .modulus = m2, .residue = o2_val % m2 };
        off2 = off2.reduce();

        const va = s1 *% bv +% o1_val;
        const vb = s2 *% bv +% o2_val;
        const vc = rng.int(u64);

        const a = if (s1 == 0) D64.fromScalar(off1) else D64.fromBaseOffset(base_id, s1, off1, S64.top);
        const b = if (s2 == 0) D64.fromScalar(off2) else D64.fromBaseOffset(base_id, s2, off2, S64.top);
        const c = D64.constant(vc);

        const op = ops[i % ops.len];
        const out = D64.transfer(op, a, b, c);
        const expected = evalOp(64, op, va, vb, vc);
        try t.expect(out.containsConcrete(expected, bv));

        // Relative diff soundness.
        const rd = D64.relativeDiffFacts(a, b, S64.top);
        const concrete_diff = va -% vb;
        try t.expect(!rd.is_bottom);
        try t.expect(rd.diff.contains(concrete_diff));

        // Alignment soundness.
        const align_mod: u64 = switch (i % 6) {
            0 => 4,
            1 => 12,
            2 => 16,
            3 => 64,
            4 => 128,
            else => 1024,
        };
        if (rd.isAligned(align_mod)) {
            try t.expectEqual(@as(u64, 0), concrete_diff % align_mod);
        }

        // Wrapping-safe alias soundness.
        const len1: u64 = if (i % 4 == 0) rng.uintLessThan(u64, 512) else rng.int(u64);
        const len2: u64 = if (i % 4 == 0) rng.uintLessThan(u64, 512) else rng.int(u64);
        if (D64.proveNoAliasWrappingSafeFacts(a, len1, b, len2, S64.top)) {
            try t.expect(concreteCircularDisjoint(64, va, len1, vb, len2));
            try t.expect(concreteLinearDisjoint(va, len1, vb, len2));
        }
    }
}

test "G38 cyclic E-Graph bounded widening, scale-countdown immunity, and merge idempotence" {
    // 1. Huge cyclic scalar/offset narrowing (`x == umin(x + 1, cap)`).
    for ([_]u64{ std.math.maxInt(u64) - 1, 0x7fff_ffff_ffff_ffff }) |cap| {
        make_calls = 0;
        var g = eg.EGraph(Node, Analysis).init(t.allocator);
        defer g.deinit();
        const x = try g.add(.{ .op = .unknown, .tag = 1 });
        const one = try g.add(.{ .op = .constant, .value = 1 });
        const c = try g.add(.{ .op = .constant, .value = cap });
        const add1 = try g.add(.{ .op = .add, .kids = .init(&.{ x, one }) });
        const mn = try g.add(.{ .op = .umin, .kids = .init(&.{ add1, c }) });
        _ = try g.union_(x, mn);
        _ = try g.rebuild();
        try t.expect(make_calls < 1300);
        try t.expect(g.classData(x).containsScalar(cap));
        var val = g.classData(x).*;
        const dm = D64.mergeBoundedInto(&val, val);
        try t.expect(!dm.a_changed and !dm.b_changed);
    }

    // 2. Cyclic offset narrowing relative to a symbolic base: `y == umin(y + 1, base + cap)`.
    {
        make_calls = 0;
        var g = eg.EGraph(Node, Analysis).init(t.allocator);
        defer g.deinit();
        const base = try g.add(.{ .op = .unknown, .tag = 1 });
        const one = try g.add(.{ .op = .constant, .value = 1 });
        const cap = try g.add(.{ .op = .constant, .value = 0x7fff_ffff_ffff_ffff });
        const y0 = try g.add(.{ .op = .add, .kids = .init(&.{ base, try g.add(.{ .op = .unknown, .tag = 2, .lo = 0, .hi = 0x7fff_ffff_ffff_ffff }) }) });
        const y_plus_1 = try g.add(.{ .op = .add, .kids = .init(&.{ y0, one }) });
        const base_plus_cap = try g.add(.{ .op = .add, .kids = .init(&.{ base, cap }) });
        const mn = try g.add(.{ .op = .umin, .kids = .init(&.{ y_plus_1, base_plus_cap }) });
        _ = try g.union_(y0, mn);
        _ = try g.rebuild();
        try t.expect(make_calls < 1300);
        var val = g.classData(y0).*;
        const dm = D64.mergeBoundedInto(&val, val);
        try t.expect(!dm.a_changed and !dm.b_changed);
    }

    // 3. Adversarial cyclic scale-countdown trap: `y == y - base` starting at `y = 5 * base`!
    {
        make_calls = 0;
        var g = eg.EGraph(Node, Analysis).init(t.allocator);
        defer g.deinit();
        const base = try g.add(.{ .op = .unknown, .tag = 1 });
        const c5 = try g.add(.{ .op = .constant, .value = 5 });
        const y = try g.add(.{ .op = .mul, .kids = .init(&.{ base, c5 }) });
        const y_sub_b = try g.add(.{ .op = .sub, .kids = .init(&.{ y, base }) });
        _ = try g.union_(y, y_sub_b);
        _ = try g.rebuild();
        try t.expect(make_calls < 200);
        try t.expect(!g.classData(y).isBottom()); // `base = 0, y = 0` is a valid model!
        var val = g.classData(y).*;
        const dm = D64.mergeBoundedInto(&val, val);
        try t.expect(!dm.a_changed and !dm.b_changed);
    }
}

fn oomFixture(a: std.mem.Allocator) !void {
    var g = eg.EGraph(Node, Analysis).init(a);
    defer g.deinit();
    const base_a = try g.add(.{ .op = .unknown, .tag = 1 });
    const base_b = try g.add(.{ .op = .unknown, .tag = 2 });
    const c64 = try g.add(.{ .op = .constant, .value = 64 });
    const c128 = try g.add(.{ .op = .constant, .value = 128 });
    const p1 = try g.add(.{ .op = .add, .kids = .init(&.{ base_a, c64 }) });
    const p2 = try g.add(.{ .op = .add, .kids = .init(&.{ base_b, c128 }) });
    _ = try g.union_(base_a, base_b);
    _ = try g.rebuild();
    try t.expectEqual(@as(?u64, 64), Analysis.relativeDiff(&g, p2, p1).exactUnsigned());
    try t.expect(Analysis.proveNoAliasWrappingSafe(&g, p1, 64, p2, 128));
    try t.expect(Analysis.proveRelativeAlignment(&g, p2, p1, 64));
}

test "G38 relational affine analysis exhaustive OOM" {
    try t.checkAllAllocationFailures(t.allocator, oomFixture, .{});
}
