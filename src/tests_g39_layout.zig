const std = @import("std");
const eg = @import("root.zig");
const t = std.testing;
const Id = eg.Id;
const A = std.mem.Allocator;
const Scalar64 = eg.relational_affine_analysis.ModularStrideRange64;
const Layout64 = eg.TensorLayout64;
const Layout4 = eg.TensorLayout(4);
const Scalar4 = eg.relational_affine_analysis.ModularStrideRange(4);
const DimBound = eg.TensorDimBound;
const LaneAxis = eg.TensorLaneAxis;
const SmemBankConfig = eg.SmemBankConfig;

const Tag = enum(u8) {
    sym,
    const_,
    add,
    sub,
    neg,
    mul,
    shl,
    bit_and,
    bit_or,
    bit_xor,
    bit_not,
    select,
};

const Expr = struct {
    tag: Tag,
    val: u64 = 0,
    /// Optional modular alignment fact on `.sym` leaves (0 = unbounded/unknown).
    align_mod: u64 = 0,
    /// Optional upper bound on `.sym` leaves (`umax = max_val` when `bounded = true`).
    bounded: bool = false,
    min_val: u64 = 0,
    max_val: u64 = 0,
    kids: eg.SmallIds(3) = .{},

    pub fn children(self: *const @This()) []const Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.kids.sliceMut();
    }
    pub fn mapChildren(self: @This(), f: anytype) @This() {
        var out = self;
        for (out.kids.sliceMut()) |*c| c.* = f(c.*);
        return out;
    }
};

const Adapter64 = struct {
    pub fn op(n: *const Expr) eg.TensorLayoutOp {
        return switch (n.tag) {
            .sym => .unknown,
            .const_ => .constant,
            .add => .add,
            .sub => .sub,
            .neg => .neg,
            .mul => .mul,
            .shl => .shl,
            .bit_and => .bit_and,
            .bit_or => .bit_or,
            .bit_xor => .bit_xor,
            .bit_not => .bit_not,
            .select => .select,
        };
    }
    pub fn constantValue(n: *const Expr) u64 {
        return n.val;
    }
    pub fn inputFacts(n: *const Expr) Scalar64 {
        var sc = Scalar64.top;
        if (n.align_mod > 1) {
            sc.stride = .{ .modulus = n.align_mod, .residue = 0 };
        }
        if (n.bounded) {
            sc.facts.range.umin = n.min_val;
            sc.facts.range.umax = n.max_val;
        }
        return sc.reduce();
    }
};

const Analysis64 = eg.TensorLayoutAnalysis(Expr, Adapter64);
const Graph64 = eg.EGraph(Expr, Analysis64);

fn sym(g: *Graph64, id: u64) !Id {
    return g.add(.{ .tag = .sym, .val = id });
}
fn symAligned(g: *Graph64, id: u64, align_mod: u64) !Id {
    return g.add(.{ .tag = .sym, .val = id, .align_mod = align_mod });
}
fn symBounded(g: *Graph64, id: u64, lo: u64, hi: u64, align_mod: u64) !Id {
    return g.add(.{ .tag = .sym, .val = id, .align_mod = align_mod, .bounded = true, .min_val = lo, .max_val = hi });
}
fn lit(g: *Graph64, v: u64) !Id {
    return g.add(.{ .tag = .const_, .val = v });
}
fn bin(g: *Graph64, tag: Tag, a: Id, b: Id) !Id {
    return g.add(.{ .tag = tag, .kids = .init(&.{ a, b }) });
}
fn un(g: *Graph64, tag: Tag, a: Id) !Id {
    return g.add(.{ .tag = tag, .kids = .init(&.{a}) });
}

test "G39 multi-dimensional 4D affine indexing, algebraic cancellation, even-stride transfer, and union-find canonicalization" {
    const a = t.allocator;
    var g = Graph64.init(a);
    defer g.deinit();

    // 4D tensor: base + 4096*b + 512*h + 128*r + 4*c + 16 (5 canonical sorted terms!)
    const base = try symAligned(&g, 0, 128);
    const b = try sym(&g, 1);
    const h = try sym(&g, 2);
    const r = try sym(&g, 3);
    const c = try sym(&g, 4);

    const t_b = try bin(&g, .mul, try lit(&g, 4096), b);
    const t_h = try bin(&g, .mul, try lit(&g, 512), h);
    const t_r = try bin(&g, .mul, try lit(&g, 128), r);
    const t_c = try bin(&g, .mul, try lit(&g, 4), c);

    const s0 = try bin(&g, .add, base, t_b);
    const s1 = try bin(&g, .add, s0, t_h);
    const s2 = try bin(&g, .add, s1, t_r);
    const s3 = try bin(&g, .add, s2, t_c);
    const addr1 = try bin(&g, .add, s3, try lit(&g, 16));
    const addr2 = try bin(&g, .add, s3, try lit(&g, 32));
    const diff_node = try bin(&g, .sub, addr2, addr1);
    _ = try g.rebuild();

    // Check 5 canonical sorted terms and exact algebraic cancellation inside the E-Graph!
    const d1 = Analysis64.canonicalize(&g, addr1);
    try t.expectEqual(@as(u8, 5), d1.num_terms);
    try t.expectEqual(@as(?u64, 16), d1.offset.constantValue());
    try t.expectEqual(@as(?u64, 16), Analysis64.canonicalize(&g, diff_node).constantValue());

    // Even-stride low-bit transfer: `128*r + 16*c` automatically proves `addr % 16 == 0`!
    const even_expr = try bin(&g, .add, try bin(&g, .mul, try lit(&g, 128), r), try bin(&g, .mul, try lit(&g, 16), c));
    _ = try g.rebuild();
    try t.expect(Analysis64.canonicalize(&g, even_expr).scalar.isAligned(16));

    // Union-find transitive canonicalization: `b2 == base + 64`, `r2 == r + 1` -> `b2 + 128*r2 == base + 128*r + 192`!
    const b2 = try sym(&g, 10);
    const r2 = try sym(&g, 11);
    const rhs_b = try bin(&g, .add, base, try lit(&g, 64));
    const rhs_r = try bin(&g, .add, r, try lit(&g, 1));
    _ = try g.union_(b2, rhs_b);
    _ = try g.union_(r2, rhs_r);
    const derived = try bin(&g, .add, b2, try bin(&g, .mul, try lit(&g, 128), r2));
    const direct = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), r));
    _ = try g.rebuild();

    const rd = Analysis64.relativeDiff(&g, derived, direct, &.{}) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(?u64, 192), rd.constantValue());

    // Reverse-order union (`union_(x, y + 64)` where `x < y`): 1-level scan resolves `(y + 128) - x == 64`!
    const x = try sym(&g, 20);
    const y = try sym(&g, 21);
    const y_plus_64 = try bin(&g, .add, y, try lit(&g, 64));
    const y_plus_128 = try bin(&g, .add, y, try lit(&g, 128));
    _ = try g.union_(x, y_plus_64);
    _ = try g.rebuild();
    const rd_rev = Analysis64.relativeDiff(&g, y_plus_128, x, &.{}) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(?u64, 64), rd_rev.constantValue());
}

test "G39 wrapping-safe ND slice no-alias queries and wrap-around traps" {
    const a = t.allocator;
    var g = Graph64.init(a);
    defer g.deinit();

    const base = try sym(&g, 0);
    const r1 = try sym(&g, 1);
    const c1 = try sym(&g, 2);
    const r2 = try sym(&g, 3);
    const c2 = try sym(&g, 4);

    // Tile 1: base + 128*r1 + 4*c1 (r1 in [0, 8), c1 in [0, 16) -> offsets [0, 956], len=4 -> [0, 960))
    // Tile 2: base + 1024 + 128*r2 + 4*c2 (r2 in [0, 8), c2 in [0, 16) -> offsets [1024, 1980], len=4 -> [1024, 1984))
    const tile1 = try bin(&g, .add, base, try bin(&g, .add, try bin(&g, .mul, try lit(&g, 128), r1), try bin(&g, .mul, try lit(&g, 4), c1)));
    const tile2 = try bin(&g, .add, try bin(&g, .add, base, try lit(&g, 1024)), try bin(&g, .add, try bin(&g, .mul, try lit(&g, 128), r2), try bin(&g, .mul, try lit(&g, 4), c2)));
    _ = try g.rebuild();

    const good_bounds = [_]DimBound{
        .{ .dim_id = r1, .min = 0, .extent = 8 },
        .{ .dim_id = c1, .min = 0, .extent = 16 },
        .{ .dim_id = r2, .min = 0, .extent = 8 },
        .{ .dim_id = c2, .min = 0, .extent = 16 },
    };
    try t.expect(Analysis64.proveSliceNoAliasWrappingSafe(&g, tile1, 4, tile2, 4, &good_bounds));
    try t.expect(Analysis64.proveSliceNoAliasWrappingSafe(&g, tile2, 4, tile1, 4, &good_bounds));

    // Off-by-one extent trap: r1 in [0, 9) reaches 128*8 = 1024 -> aliases tile2 at r2=0, c2=0!
    const bad_bounds = [_]DimBound{
        .{ .dim_id = r1, .min = 0, .extent = 9 },
        .{ .dim_id = c1, .min = 0, .extent = 16 },
        .{ .dim_id = r2, .min = 0, .extent = 8 },
        .{ .dim_id = c2, .min = 0, .extent = 16 },
    };
    try t.expect(!Analysis64.proveSliceNoAliasWrappingSafe(&g, tile1, 4, tile2, 4, &bad_bounds));

    // Wrap-around trap at 2^64: base vs base + 128*x!
    // At x = 2^57, 128 * 2^57 == 2^64 == 0 (mod 2^64) -> WRAPS AND ALIASES!
    const x = try sym(&g, 5);
    const wrapped = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), x));
    _ = try g.rebuild();
    try t.expect(!Analysis64.proveSliceNoAliasWrappingSafe(&g, base, 128, wrapped, 128, &.{}));
    try t.expect(!Analysis64.proveSliceNoAliasWrappingSafe(&g, base, 128, wrapped, 128, &.{.{ .dim_id = x, .min = 1, .extent = (@as(u64, 1) << 57) }}));
    // x in [1, 2^57 - 1] (min=1, extent = 2^57 - 1): max is (2^57 - 1)*128 = 2^64 - 128 -> safe for len2=128, UNSAFE for len2=129!
    try t.expect(Analysis64.proveSliceNoAliasWrappingSafe(&g, base, 128, wrapped, 128, &.{.{ .dim_id = x, .min = 1, .extent = (@as(u64, 1) << 57) - 1 }}));
    try t.expect(!Analysis64.proveSliceNoAliasWrappingSafe(&g, base, 128, wrapped, 129, &.{.{ .dim_id = x, .min = 1, .extent = (@as(u64, 1) << 57) - 1 }}));

    // Interleaved AoS/SoA power-of-two stride separation (even for UNBOUNDED i, j!):
    // base + 8*i vs base + 8*j + 4 (len1=4, len2=4 -> disjoint! len1=5 -> aliases!)
    const s_even = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 8), r1));
    const s_odd = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 8), r2)), try lit(&g, 4));
    // Non-power-of-two stride trap: base + 6*i vs base + 6*j + 3 wraps mod 2^64 (gcd(6, 2^64) = 2 < 3)!
    const s6_a = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 6), r1));
    const s6_b = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 6), r2)), try lit(&g, 3));
    _ = try g.rebuild();
    try t.expect(Analysis64.proveSliceNoAliasWrappingSafe(&g, s_even, 4, s_odd, 4, &.{}));
    try t.expect(!Analysis64.proveSliceNoAliasWrappingSafe(&g, s_even, 5, s_odd, 4, &.{}));
    try t.expect(!Analysis64.proveSliceNoAliasWrappingSafe(&g, s6_a, 3, s6_b, 3, &.{}));

    // Negative offset separation: base + 4*c1 vs base - 64 - 4*c2 (c1, c2 in [0, 8), len=4)
    const pos_a = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), c1));
    const neg_b = try bin(&g, .sub, try bin(&g, .sub, base, try lit(&g, 64)), try bin(&g, .mul, try lit(&g, 4), c2));
    _ = try g.rebuild();
    const nb = [_]DimBound{ .{ .dim_id = c1, .min = 0, .extent = 8 }, .{ .dim_id = c2, .min = 0, .extent = 8 } };
    try t.expect(Analysis64.proveSliceNoAliasWrappingSafe(&g, pos_a, 4, neg_b, 4, &nb));
    // Wrapping back past `base` with huge `len2 = 65` -> fails!
    try t.expect(!Analysis64.proveSliceNoAliasWrappingSafe(&g, pos_a, 4, neg_b, 65, &nb));

    // Non-wrapping distinct bounded buffers + invalid extent == 0 fail-closed!
    const buf_a = try symBounded(&g, 30, 0, 511, 0);
    const buf_b = try symBounded(&g, 31, 1024, 1535, 0);
    _ = try g.rebuild();
    try t.expect(Analysis64.proveSliceNoAliasWrappingSafe(&g, buf_a, 16, buf_b, 16, &.{}));
    try t.expect(!Analysis64.proveSliceNoAliasWrappingSafe(&g, buf_a, 16, buf_b, 16, &.{.{ .dim_id = r1, .min = 0, .extent = 0 }}));
}

test "G39 proveVectorContiguous for 16B LDG.E.128 and 128B TMA with zero-wrap & negative controls" {
    const a = t.allocator;
    var g = Graph64.init(a);
    defer g.deinit();

    const base16 = try symAligned(&g, 0, 16);
    const base128 = try symAligned(&g, 1, 128);
    const base_unaligned = try sym(&g, 2);
    const base_bounded = try symBounded(&g, 3, 0, std.math.maxInt(u64) - 64, 16);
    const tile = try sym(&g, 4);
    const row = try sym(&g, 5);
    const col_vec = try sym(&g, 6);
    const lane = try sym(&g, 7);

    // 1. 16B LDG.E.128 (`4 x f32`): base16 + 128*row + 16*col_vec + 4*lane
    const ldg128 = try bin(&g, .add, base16, try bin(&g, .add, try bin(&g, .mul, try lit(&g, 128), row), try bin(&g, .add, try bin(&g, .mul, try lit(&g, 16), col_vec), try bin(&g, .mul, try lit(&g, 4), lane))));

    // 2. 128B TMA (`32 x f32`): base128 + 1024*tile + 128*row + 4*lane
    const tma128 = try bin(&g, .add, base128, try bin(&g, .add, try bin(&g, .mul, try lit(&g, 1024), tile), try bin(&g, .add, try bin(&g, .mul, try lit(&g, 128), row), try bin(&g, .mul, try lit(&g, 4), lane))));

    // 3. Negative controls:
    const bad_stride = try bin(&g, .add, base16, try bin(&g, .mul, try lit(&g, 8), lane));
    const bad_off = try bin(&g, .add, ldg128, try lit(&g, 4));
    const bad_base = try bin(&g, .add, base_unaligned, try bin(&g, .mul, try lit(&g, 4), lane));
    const no_lane = try bin(&g, .add, base16, try bin(&g, .mul, try lit(&g, 128), row));
    const bounded_wide = try bin(&g, .add, base_bounded, try bin(&g, .mul, try lit(&g, 4), lane));
    _ = try g.rebuild();

    // Positive proofs (alignment-implied zero-wrap even for unknown symbolic aligned base!):
    try t.expect(Analysis64.proveVectorContiguous(&g, ldg128, lane, 4, 4, 16, &.{}));
    try t.expect(Analysis64.proveVectorContiguous(&g, tma128, lane, 4, 32, 128, &.{}));

    // Negative controls:
    try t.expect(!Analysis64.proveVectorContiguous(&g, ldg128, lane, 4, 5, 16, &.{})); // span 20 > align 16 -> wrap risk at 2^64-16!
    try t.expect(Analysis64.proveVectorContiguous(&g, bounded_wide, lane, 4, 5, 16, &.{})); // bounded base <= 2^64-64 -> zero wrap!
    try t.expect(!Analysis64.proveVectorContiguous(&g, ldg128, lane, 4, 4, 32, &.{})); // base only 16B aligned, not 32B!
    try t.expect(!Analysis64.proveVectorContiguous(&g, bad_stride, lane, 4, 4, 16, &.{})); // stride 8 != 4
    try t.expect(!Analysis64.proveVectorContiguous(&g, bad_off, lane, 4, 4, 16, &.{})); // +4 breaks 16B alignment
    try t.expect(!Analysis64.proveVectorContiguous(&g, bad_base, lane, 4, 4, 16, &.{})); // unaligned base
    try t.expect(!Analysis64.proveVectorContiguous(&g, no_lane, lane, 4, 4, 16, &.{})); // missing lane dim
    try t.expect(!Analysis64.proveVectorContiguous(&g, ldg128, lane, 0, 4, 16, &.{})); // invalid zero elem_bytes
    try t.expect(!Analysis64.proveVectorContiguous(&g, ldg128, lane, 4, 0, 16, &.{})); // invalid zero vec_lanes
    try t.expect(!Analysis64.proveVectorContiguous(&g, ldg128, lane, 4, 4, 0, &.{})); // invalid zero vec_bytes
}

test "G39 SMEM 32-bank conflict analysis (4B & 8B banks, linear vs Blackwell SWIZZLE_128B/64B/32B)" {
    const a = t.allocator;
    var g = Graph64.init(a);
    defer g.deinit();

    const base = try symAligned(&g, 0, 128);
    const base_any = try sym(&g, 1);
    const row = try sym(&g, 2);
    const col = try sym(&g, 3);
    const lane = try sym(&g, 4);

    // 1D row vs 1D column (32 lanes):
    const row32 = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), lane));
    const col32 = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), lane));
    // 2D 8x4 tiles (row = lane % 8, col = lane / 8) for 4B and 8B banks:
    const tile128_4b = try bin(&g, .add, base, try bin(&g, .add, try bin(&g, .mul, try lit(&g, 128), row), try bin(&g, .mul, try lit(&g, 4), col)));
    const tile64_4b = try bin(&g, .add, base, try bin(&g, .add, try bin(&g, .mul, try lit(&g, 64), row), try bin(&g, .mul, try lit(&g, 4), col)));
    const tile32_4b = try bin(&g, .add, base, try bin(&g, .add, try bin(&g, .mul, try lit(&g, 32), row), try bin(&g, .mul, try lit(&g, 4), col)));
    const tile128_8b = try bin(&g, .add, base, try bin(&g, .add, try bin(&g, .mul, try lit(&g, 128), row), try bin(&g, .mul, try lit(&g, 8), col)));
    const tile64_8b = try bin(&g, .add, base, try bin(&g, .add, try bin(&g, .mul, try lit(&g, 64), row), try bin(&g, .mul, try lit(&g, 8), col)));
    // Unaligned stride 5*lane -> 2-way conflict for unknown base!
    const stride5 = try bin(&g, .add, base_any, try bin(&g, .mul, try lit(&g, 5), lane));
    _ = try g.rebuild();

    const ax1d = [_]LaneAxis{.{ .dim_id = lane, .divisor = 1, .extent = 32 }};
    const ax8x4 = [_]LaneAxis{
        .{ .dim_id = row, .divisor = 1, .extent = 8 },
        .{ .dim_id = col, .divisor = 8, .extent = 4 },
    };

    const lin4 = SmemBankConfig.fromPreset(.none, 4);
    const sw128_4 = SmemBankConfig.fromPreset(.swizzle_128b, 4);
    const sw64_4 = SmemBankConfig.fromPreset(.swizzle_64b, 4);
    const sw32_4 = SmemBankConfig.fromPreset(.swizzle_32b, 4);
    const lin8 = SmemBankConfig.fromPreset(.none, 8);
    const sw128_8 = SmemBankConfig.fromPreset(.swizzle_128b, 8);
    const sw64_8 = SmemBankConfig.fromPreset(.swizzle_64b, 8);

    // 1D row is conflict-free; 1D column has 32-way linear conflict -> resolved to 1-way by full XOR swizzle!
    try t.expect(Analysis64.proveSmemBankConflictFree(&g, row32, &ax1d, &.{}, lin4));
    const col_lin = Analysis64.analyzeSmemBankConflicts(&g, col32, &ax1d, &.{}, lin4);
    try t.expect(!col_lin.is_conflict_free and col_lin.max_conflict_bound == 32);
    const full_xor = SmemBankConfig{ .lanes = 32, .num_banks = 32, .bank_width = 4, .swizzle_shift = 7, .swizzle_mask = 31 };
    try t.expect(Analysis64.proveSmemBankConflictFree(&g, col32, &ax1d, &.{}, full_xor));

    // Blackwell SWIZZLE_128B (4B banks): 8-way linear conflict -> 1-way conflict-free!
    const r128_lin = Analysis64.analyzeSmemBankConflicts(&g, tile128_4b, &ax8x4, &.{}, lin4);
    try t.expect(!r128_lin.is_conflict_free and r128_lin.max_conflict_bound == 8);
    try t.expect(Analysis64.proveSmemBankConflictFree(&g, tile128_4b, &ax8x4, &.{}, sw128_4));

    // Blackwell SWIZZLE_64B (4B banks): 4-way linear conflict -> 1-way conflict-free!
    const r64_lin = Analysis64.analyzeSmemBankConflicts(&g, tile64_4b, &ax8x4, &.{}, lin4);
    try t.expect(!r64_lin.is_conflict_free and r64_lin.max_conflict_bound == 4);
    try t.expect(Analysis64.proveSmemBankConflictFree(&g, tile64_4b, &ax8x4, &.{}, sw64_4));

    // Blackwell SWIZZLE_32B (4B banks): 2-way linear conflict -> 1-way conflict-free!
    const r32_lin = Analysis64.analyzeSmemBankConflicts(&g, tile32_4b, &ax8x4, &.{}, lin4);
    try t.expect(!r32_lin.is_conflict_free and r32_lin.max_conflict_bound == 2);
    try t.expect(Analysis64.proveSmemBankConflictFree(&g, tile32_4b, &ax8x4, &.{}, sw32_4));

    // 8B bank mode (`bank_width = 8`): SWIZZLE_128B (4-way -> 1-way) and SWIZZLE_64B (2-way -> 1-way)!
    const r128_8_lin = Analysis64.analyzeSmemBankConflicts(&g, tile128_8b, &ax8x4, &.{}, lin8);
    try t.expect(!r128_8_lin.is_conflict_free and r128_8_lin.max_conflict_bound == 4);
    try t.expect(Analysis64.proveSmemBankConflictFree(&g, tile128_8b, &ax8x4, &.{}, sw128_8));

    const r64_8_lin = Analysis64.analyzeSmemBankConflicts(&g, tile64_8b, &ax8x4, &.{}, lin8);
    try t.expect(!r64_8_lin.is_conflict_free and r64_8_lin.max_conflict_bound == 2);
    try t.expect(Analysis64.proveSmemBankConflictFree(&g, tile64_8b, &ax8x4, &.{}, sw64_8));

    // Unaligned stride 5*lane -> 2-way conflict detected!
    const r5 = Analysis64.analyzeSmemBankConflicts(&g, stride5, &ax1d, &.{}, lin4);
    try t.expect(!r5.is_conflict_free and r5.max_conflict_bound == 2);

    // Invalid configs fail closed!
    try t.expect(!Analysis64.proveSmemBankConflictFree(&g, row32, &ax1d, &.{}, .{ .lanes = 0, .num_banks = 32, .bank_width = 4 }));
    try t.expect(!Analysis64.proveSmemBankConflictFree(&g, row32, &ax1d, &.{}, .{ .lanes = 32, .num_banks = 30, .bank_width = 4 }));
    try t.expect(!Analysis64.proveSmemBankConflictFree(&g, row32, &ax1d, &.{}, .{ .lanes = 32, .num_banks = 32, .bank_width = 3 }));
    try t.expect(!Analysis64.proveSmemBankConflictFree(&g, row32, &.{ .{ .dim_id = lane, .divisor = 1, .extent = 32 }, .{ .dim_id = lane, .divisor = 1, .extent = 32 } }, &.{}, lin4));
}

fn concreteOverlapMod(comptime width: u7, p1: u64, len1: u64, p2: u64, len2: u64) bool {
    if (len1 == 0 or len2 == 0) return false;
    const period: u128 = @as(u128, 1) << width;
    if (@as(u128, len1) + @as(u128, len2) > period) return true;
    const mask: u64 = std.math.maxInt(u64) >> @as(u6, 64 - width);
    const delta: u128 = (p2 -% p1) & mask;
    // Two circular byte sets `[p1, p1 + len1)` and `[p2, p2 + len2)` mod `2^W` are disjoint
    // iff `len1 <= (p2 - p1) mod 2^W <= 2^W - len2`.
    return !(delta >= len1 and delta + len2 <= period);
}

fn concreteSmemConflicts(comptime width: u7, base_val: u64, strides: []const u64, axes: []const LaneAxis, cfg: SmemBankConfig) u32 {
    const mask: u64 = std.math.maxInt(u64) >> @as(u6, 64 - width);
    var counts: [256]u32 = @splat(0);
    var max_c: u32 = 0;
    for (0..cfg.lanes) |t_| {
        var addr: u64 = base_val & mask;
        for (axes, 0..) |ax, ai| {
            const v: u64 = (@as(u64, @intCast(t_)) / ax.divisor) % ax.extent;
            addr = (addr +% (strides[ai] *% v)) & mask;
        }
        const b = cfg.bankOf(addr);
        counts[b] += 1;
        if (counts[b] > max_c) max_c = counts[b];
    }
    return max_c;
}

test "G39 exhaustive 4-bit concrete wrapping oracle (transfers, ND slice no-alias, vector contiguity, XOR-swizzled SMEM banks)" {
    const id_b = Id.fromIndex(0);
    const id_i = Id.fromIndex(1);
    const id_j = Id.fromIndex(2);
    const id_k = Id.fromIndex(3);

    // 1. Exhaustive 4-bit ND transfer soundness over 3 symbolic dims (base, i, j) across add/sub/neg/bit_not/mul/shl!
    const Env4 = struct {
        vals: [4]u64,
        fn get(self: @This(), id: Id) u64 {
            return self.vals[id.index()];
        }
    };
    var transfer_checks: usize = 0;
    const sample_strides = [_]u64{ 1, 2, 3, 4, 7, 8, 15 };
    for (sample_strides) |si| {
        for (sample_strides) |sj| {
            for ([_]u64{ 0, 1, 4, 12, 15 }) |off1| {
                const f1 = Layout4.fromTermsOffset(&.{
                    .{ .dim_id = id_b, .stride = 1 },
                    .{ .dim_id = id_i, .stride = si },
                }, Scalar4.constant(off1), Scalar4.top);
                const f2 = Layout4.fromTermsOffset(&.{
                    .{ .dim_id = id_b, .stride = 1 },
                    .{ .dim_id = id_j, .stride = sj },
                }, Scalar4.constant(3), Scalar4.top);
                const f_add = Layout4.transfer(.add, f1, f2, Layout4.top);
                const f_sub = Layout4.transfer(.sub, f1, f2, Layout4.top);
                const f_neg = Layout4.transfer(.neg, f1, Layout4.top, Layout4.top);
                const f_not = Layout4.transfer(.bit_not, f1, Layout4.top, Layout4.top);
                const f_mul = Layout4.transfer(.mul, f1, Layout4.constant(3), Layout4.top);
                const f_shl = Layout4.transfer(.shl, f1, Layout4.constant(2), Layout4.top);

                // Check over ALL 16 x 16 = 256 pairs (b, i) with j = (b + i) & 15!
                for (0..16) |bv| {
                    for (0..16) |iv| {
                        const jv: u64 = (bv ^ iv) & 15;
                        const env = Env4{ .vals = .{ bv, iv, jv, 0 } };
                        const v1: u64 = (bv +% si *% iv +% off1) & 15;
                        const v2: u64 = (bv +% sj *% jv +% 3) & 15;
                        try t.expect(f_add.containsConcrete((v1 +% v2) & 15, env, Env4.get));
                        try t.expect(f_sub.containsConcrete((v1 -% v2) & 15, env, Env4.get));
                        try t.expect(f_neg.containsConcrete((0 -% v1) & 15, env, Env4.get));
                        try t.expect(f_not.containsConcrete((~v1) & 15, env, Env4.get));
                        try t.expect(f_mul.containsConcrete((v1 *% 3) & 15, env, Env4.get));
                        try t.expect(f_shl.containsConcrete((v1 << 2) & 15, env, Env4.get));
                        transfer_checks += 6;
                    }
                }
            }
        }
    }
    try t.expect(transfer_checks > 300_000);

    // 2. Exhaustive 4-bit ND `proveSliceNoAliasWrappingSafeFacts` oracle!
    //    Checks `(base + s1*i)` vs `(base + off + s2*j)` across strides, offsets, extents, and widths!
    var slice_checks: usize = 0;
    var slice_proved: usize = 0;
    for ([_]u64{ 1, 2, 3, 4, 6, 8 }) |s1| {
        for ([_]u64{ 1, 2, 3, 4, 6, 8 }) |s2| {
            for (0..16) |off| {
                const a_fact = Layout4.fromTermsOffset(&.{
                    .{ .dim_id = id_b, .stride = 1 },
                    .{ .dim_id = id_i, .stride = s1 },
                }, Scalar4.constant(0), Scalar4.top);
                const b_fact = Layout4.fromTermsOffset(&.{
                    .{ .dim_id = id_b, .stride = 1 },
                    .{ .dim_id = id_j, .stride = s2 },
                }, Scalar4.constant(off), Scalar4.top);

                for ([_]u64{ 1, 2, 3, 4 }) |ext1| {
                    for ([_]u64{ 1, 2, 3, 4 }) |ext2| {
                        const bounds = [_]DimBound{
                            .{ .dim_id = id_i, .min = 0, .extent = ext1 },
                            .{ .dim_id = id_j, .min = 0, .extent = ext2 },
                        };
                        for ([_]u64{ 1, 2, 4 }) |l1| {
                            for ([_]u64{ 1, 2, 4 }) |l2| {
                                slice_checks += 1;
                                const claimed = Layout4.proveSliceNoAliasWrappingSafeFacts(a_fact, l1, b_fact, l2, &bounds, &.{});
                                if (claimed) {
                                    slice_proved += 1;
                                    // Exhaustively verify EVERY concrete `(b, i, j)` mod 16 has ZERO overlap!
                                    for (0..16) |bv| {
                                        for (0..ext1) |iv| {
                                            for (0..ext2) |jv| {
                                                const p1 = (bv +% s1 *% iv) & 15;
                                                const p2 = (bv +% off +% s2 *% jv) & 15;
                                                try t.expect(!concreteOverlapMod(4, p1, l1, p2, l2));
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
    try t.expect(slice_checks == 82_944);
    try t.expect(slice_proved > 5_000);

    // 3. Exhaustive 4-bit `proveVectorContiguousFacts` oracle!
    var vec_checks: usize = 0;
    var vec_proved: usize = 0;
    for ([_]u64{ 1, 2, 4, 8 }) |base_mod| {
        const b_sc = (Scalar4{ .stride = .{ .modulus = base_mod, .residue = 0 } }).reduce();
        const dss = [_]Layout4.DimScalar{.{ .dim_id = id_b, .scalar = b_sc }};
        for ([_]u64{ 1, 2, 3, 4, 8 }) |sr| {
            for ([_]u64{ 1, 2, 3, 4 }) |sl| {
                for ([_]u64{ 0, 1, 2, 4 }) |off| {
                    const acc = Layout4.fromTermsOffset(&.{
                        .{ .dim_id = id_b, .stride = 1 },
                        .{ .dim_id = id_i, .stride = sr },
                        .{ .dim_id = id_k, .stride = sl },
                    }, Scalar4.constant(off), Scalar4.top);
                    for ([_]u64{ 1, 2, 4 }) |eb| {
                        for ([_]u64{ 1, 2, 4 }) |vl| {
                            for ([_]u64{ 1, 2, 4, 8 }) |vb| {
                                vec_checks += 1;
                                if (Layout4.proveVectorContiguousFacts(acc, id_k, eb, vl, vb, &.{}, &dss)) {
                                    vec_proved += 1;
                                    // Verify ALL concrete `(b, row)` matching `b_sc`!
                                    for (0..16) |bv| {
                                        if (!b_sc.contains(bv)) continue;
                                        for (0..16) |rv| {
                                            const addr0 = (bv +% sr *% rv +% off) & 15;
                                            try t.expectEqual(@as(u64, 0), addr0 % vb);
                                            try t.expect(addr0 + eb * vl <= 16);
                                            for (0..vl) |ln| {
                                                const addr_ln = (bv +% sr *% rv +% sl *% ln +% off) & 15;
                                                try t.expectEqual(addr0 + eb * ln, addr_ln);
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
    try t.expect(vec_checks == 11_520);
    try t.expect(vec_proved > 150);

    // 4. Exhaustive 4-bit SMEM bank-conflict oracle (4 banks x 1B/2B, linear & XOR swizzle)!
    var smem_checks: usize = 0;
    const cfgs4 = [_]SmemBankConfig{
        .{ .lanes = 4, .num_banks = 4, .bank_width = 1, .swizzle_shift = 0, .swizzle_mask = 0 },
        .{ .lanes = 4, .num_banks = 4, .bank_width = 2, .swizzle_shift = 0, .swizzle_mask = 0 },
        .{ .lanes = 4, .num_banks = 4, .bank_width = 1, .swizzle_shift = 2, .swizzle_mask = 3 },
        .{ .lanes = 4, .num_banks = 4, .bank_width = 2, .swizzle_shift = 2, .swizzle_mask = 3 },
    };
    const axes4 = [_]LaneAxis{
        .{ .dim_id = id_i, .divisor = 1, .extent = 2 },
        .{ .dim_id = id_j, .divisor = 2, .extent = 2 },
    };
    for (cfgs4) |scfg| {
        for ([_]u64{ 1, 2, 4, 8 }) |bmod| {
            const b_sc = (Scalar4{ .stride = .{ .modulus = bmod, .residue = 0 } }).reduce();
            const dss = [_]Layout4.DimScalar{.{ .dim_id = id_b, .scalar = b_sc }};
            for (0..16) |si| {
                for (0..16) |sj| {
                    const acc = Layout4.fromTermsOffset(&.{
                        .{ .dim_id = id_b, .stride = 1 },
                        .{ .dim_id = id_i, .stride = si },
                        .{ .dim_id = id_j, .stride = sj },
                    }, Scalar4.constant(0), Scalar4.top);
                    const res = Layout4.analyzeSmemBankConflictsFacts(acc, &axes4, &.{}, &dss, scfg);
                    try t.expect(!res.is_bottom);
                    var concrete_worst: u32 = 0;
                    for (0..16) |bv| {
                        if (!b_sc.contains(bv)) continue;
                        const deg = concreteSmemConflicts(4, bv, &.{ si, sj }, &axes4, scfg);
                        if (deg > concrete_worst) concrete_worst = deg;
                        try t.expect(deg <= res.max_conflict_bound);
                        if (res.is_conflict_free) try t.expectEqual(@as(u32, 1), deg);
                    }
                    // Also exact tightness check when `res.exact == true`!
                    if (res.exact) try t.expectEqual(concrete_worst, res.max_conflict_bound);
                    smem_checks += 1;
                }
            }
        }
    }
    try t.expectEqual(@as(usize, 4_096), smem_checks);
}

test "G39 100,000 randomized 64-bit concrete wrapping oracle checks" {
    var prng = std.Random.DefaultPrng.init(0x39_64_CAFE_BABE);
    const rng = prng.random();
    const id_b = Id.fromIndex(0);
    const id_i = Id.fromIndex(1);
    const id_j = Id.fromIndex(2);
    const id_k = Id.fromIndex(3);

    const Env64 = struct {
        vals: [4]u64,
        fn get(self: @This(), id: Id) u64 {
            return self.vals[id.index()];
        }
    };

    // 1. 25,000 randomized 64-bit ND transfer soundness checks
    const ops = [_]eg.TensorLayoutOp{ .add, .sub, .neg, .bit_not, .mul, .shl };
    for (0..25_000) |_| {
        const si = rng.int(u64);
        const sj = rng.int(u64);
        const off1 = rng.int(u64);
        const off2 = rng.int(u64);
        const f1 = Layout64.fromTermsOffset(&.{
            .{ .dim_id = id_b, .stride = 1 },
            .{ .dim_id = id_i, .stride = si },
        }, Scalar64.constant(off1), Scalar64.top);
        const f2 = Layout64.fromTermsOffset(&.{
            .{ .dim_id = id_b, .stride = 1 },
            .{ .dim_id = id_j, .stride = sj },
        }, Scalar64.constant(off2), Scalar64.top);

        const op = ops[rng.uintLessThan(usize, ops.len)];
        const shift_val: u64 = rng.uintLessThan(u64, 68);
        const res = switch (op) {
            .mul => Layout64.transfer(.mul, f1, Layout64.constant(off2), Layout64.top),
            .shl => Layout64.transfer(.shl, f1, Layout64.constant(shift_val), Layout64.top),
            else => Layout64.transfer(op, f1, f2, Layout64.top),
        };

        const env = Env64{ .vals = .{ rng.int(u64), rng.int(u64), rng.int(u64), 0 } };
        const v1 = env.vals[0] +% (si *% env.vals[1]) +% off1;
        const v2 = env.vals[0] +% (sj *% env.vals[2]) +% off2;
        const out_v: u64 = switch (op) {
            .add => v1 +% v2,
            .sub => v1 -% v2,
            .neg => 0 -% v1,
            .bit_not => ~v1,
            .mul => v1 *% off2,
            .shl => if (shift_val >= 64) 0 else v1 << @as(u6, @intCast(shift_val)),
            else => unreachable,
        };
        try t.expect(res.containsConcrete(out_v, env, Env64.get));
    }

    // 2. 25,000 randomized 64-bit ND slice no-alias soundness checks (including edge/wrap values!)
    const strides64 = [_]u64{ 1, 4, 8, 16, 64, 128, 0xFFFF_FFFF_FFFF_FFFC, 0xFFFF_FFFF_FFFF_FF80 };
    var alias_proved: usize = 0;
    for (0..25_000) |_| {
        const s1 = strides64[rng.uintLessThan(usize, strides64.len)];
        const s2 = strides64[rng.uintLessThan(usize, strides64.len)];
        const off: u64 = if (rng.boolean()) rng.uintLessThan(u64, 4096) else (0 -% rng.uintLessThan(u64, 4096));
        const ext1: u64 = 1 + rng.uintLessThan(u64, 32);
        const ext2: u64 = 1 + rng.uintLessThan(u64, 32);
        const l1: u64 = 1 + rng.uintLessThan(u64, 64);
        const l2: u64 = 1 + rng.uintLessThan(u64, 64);

        const a_f = Layout64.fromTermsOffset(&.{ .{ .dim_id = id_b, .stride = 1 }, .{ .dim_id = id_i, .stride = s1 } }, Scalar64.constant(0), Scalar64.top);
        const b_f = Layout64.fromTermsOffset(&.{ .{ .dim_id = id_b, .stride = 1 }, .{ .dim_id = id_j, .stride = s2 } }, Scalar64.constant(off), Scalar64.top);
        const bounds = [_]DimBound{ .{ .dim_id = id_i, .min = 0, .extent = ext1 }, .{ .dim_id = id_j, .min = 0, .extent = ext2 } };

        if (Layout64.proveSliceNoAliasWrappingSafeFacts(a_f, l1, b_f, l2, &bounds, &.{})) {
            alias_proved += 1;
            const bv = if (rng.uintLessThan(u32, 4) == 0) std.math.maxInt(u64) - rng.uintLessThan(u64, 256) else rng.int(u64);
            const iv = rng.uintLessThan(u64, ext1);
            const jv = rng.uintLessThan(u64, ext2);
            const p1 = bv +% (s1 *% iv);
            const p2 = bv +% off +% (s2 *% jv);
            try t.expect(!concreteOverlapMod(64, p1, l1, p2, l2));
        }
    }
    try t.expect(alias_proved > 1_000);

    // 3. 25,000 randomized 64-bit `proveVectorContiguousFacts` soundness checks
    const pow2s = [_]u64{ 1, 2, 4, 8, 16, 32, 64, 128 };
    var vec_proved: usize = 0;
    for (0..25_000) |_| {
        const b_align = pow2s[rng.uintLessThan(usize, pow2s.len)];
        const b_sc = (Scalar64{ .stride = .{ .modulus = b_align, .residue = 0 } }).reduce();
        const dss = [_]Layout64.DimScalar{.{ .dim_id = id_b, .scalar = b_sc }};
        const sr = pow2s[rng.uintLessThan(usize, pow2s.len)];
        const eb = pow2s[rng.uintLessThan(usize, 5)]; // 1..16
        const sl = if (rng.boolean()) eb else pow2s[rng.uintLessThan(usize, 6)];
        const vl = pow2s[rng.uintLessThan(usize, 6)]; // 1..32
        const vb = pow2s[rng.uintLessThan(usize, pow2s.len)];
        const off: u64 = if (rng.boolean()) 0 else rng.uintLessThan(u64, 128);

        const acc = Layout64.fromTermsOffset(&.{
            .{ .dim_id = id_b, .stride = 1 },
            .{ .dim_id = id_i, .stride = sr },
            .{ .dim_id = id_k, .stride = sl },
        }, Scalar64.constant(off), Scalar64.top);
        if (Layout64.proveVectorContiguousFacts(acc, id_k, eb, vl, vb, &.{}, &dss)) {
            vec_proved += 1;
            const raw_b = if (rng.uintLessThan(u32, 4) == 0) std.math.maxInt(u64) else rng.int(u64);
            const bv = raw_b & ~(b_align - 1);
            const rv = rng.int(u64);
            const addr0 = bv +% (sr *% rv) +% off;
            try t.expectEqual(@as(u64, 0), addr0 % vb);
            try t.expect(@as(u128, addr0) + @as(u128, eb) * @as(u128, vl) <= (@as(u128, 1) << 64));
            for (0..vl) |ln| {
                const aln = bv +% (sr *% rv) +% (sl *% ln) +% off;
                try t.expectEqual(addr0 + eb * ln, aln);
            }
        }
    }
    try t.expect(vec_proved > 1_000);

    // 4. 25,000 randomized 64-bit 32-bank (4B & 8B, linear & Blackwell XOR-swizzled) SMEM conflict checks!
    const bank_cfgs = [_]SmemBankConfig{
        SmemBankConfig.fromPreset(.none, 4),
        SmemBankConfig.fromPreset(.swizzle_32b, 4),
        SmemBankConfig.fromPreset(.swizzle_64b, 4),
        SmemBankConfig.fromPreset(.swizzle_128b, 4),
        SmemBankConfig.fromPreset(.none, 8),
        SmemBankConfig.fromPreset(.swizzle_64b, 8),
        SmemBankConfig.fromPreset(.swizzle_128b, 8),
    };
    const axes64 = [_]LaneAxis{
        .{ .dim_id = id_i, .divisor = 1, .extent = 8 },
        .{ .dim_id = id_j, .divisor = 8, .extent = 4 },
    };
    const tile_strides = [_]u64{ 4, 8, 12, 16, 32, 64, 128, 256 };
    const smem_aligns = [_]u64{ 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024 };
    var cf_proved: usize = 0;
    var smem_concrete_checks: usize = 0;
    for (0..5_000) |_| {
        const scfg = bank_cfgs[rng.uintLessThan(usize, bank_cfgs.len)];
        const b_align = smem_aligns[rng.uintLessThan(usize, smem_aligns.len)];
        const b_sc = (Scalar64{ .stride = .{ .modulus = b_align, .residue = 0 } }).reduce();
        const dss = [_]Layout64.DimScalar{.{ .dim_id = id_b, .scalar = b_sc }};
        const si = tile_strides[rng.uintLessThan(usize, tile_strides.len)];
        const sj = tile_strides[rng.uintLessThan(usize, tile_strides.len)];
        const off: u64 = if (rng.boolean()) 0 else rng.uintLessThan(u64, 64);

        const acc = Layout64.fromTermsOffset(&.{
            .{ .dim_id = id_b, .stride = 1 },
            .{ .dim_id = id_i, .stride = si },
            .{ .dim_id = id_j, .stride = sj },
        }, Scalar64.constant(off), Scalar64.top);
        const res = Layout64.analyzeSmemBankConflictsFacts(acc, &axes64, &.{}, &dss, scfg);
        try t.expect(!res.is_bottom);
        if (res.is_conflict_free) cf_proved += 1;

        for (0..5) |_| {
            const bv = (rng.int(u64) & ~(b_align - 1)) +% off;
            const actual = concreteSmemConflicts(64, bv, &.{ si, sj }, &axes64, scfg);
            try t.expect(actual <= res.max_conflict_bound);
            if (res.is_conflict_free) try t.expectEqual(@as(u32, 1), actual);
            smem_concrete_checks += 1;
        }
    }
    try t.expectEqual(@as(usize, 25_000), smem_concrete_checks);
    try t.expect(cf_proved > 200);
}

test "G39 cyclic E-Graph termination, scale-countdown immunity, and DidMerge.none idempotence" {
    const a = t.allocator;
    var g = Graph64.init(a);
    defer g.deinit();

    const base = try sym(&g, 0);
    const row = try sym(&g, 1);
    const col = try sym(&g, 2);

    // 1. Cycle `y == y + base` and `y == y + row + 1` (cyclic self-addition):
    const y = try sym(&g, 3);
    const y_plus_base = try bin(&g, .add, y, base);
    const y_plus_row_1 = try bin(&g, .add, try bin(&g, .add, y, row), try lit(&g, 1));
    _ = try g.union_(y, y_plus_base);
    _ = try g.union_(y, y_plus_row_1);

    // 2. Scale-countdown cycle `w == 2 * w + 1` and `z == 2 * z`:
    const w = try sym(&g, 4);
    const w2p1 = try bin(&g, .add, try bin(&g, .mul, try lit(&g, 2), w), try lit(&g, 1));
    _ = try g.union_(w, w2p1);
    const z = try sym(&g, 5);
    const z2 = try bin(&g, .mul, try lit(&g, 2), z);
    _ = try g.union_(z, z2);

    // 3. Mutual cycle `p == q + row`, `q == p + col`:
    const p = try sym(&g, 6);
    const q = try sym(&g, 7);
    const q_r = try bin(&g, .add, q, row);
    const p_c = try bin(&g, .add, p, col);
    _ = try g.union_(p, q_r);
    _ = try g.union_(q, p_c);

    // 4. Unsatisfiable linear congruence cycle `u == 3 * u + 1` (`2*u + 1 == 0 mod 2^64` impossible!):
    const u = try sym(&g, 8);
    const u3p1 = try bin(&g, .add, try bin(&g, .mul, try lit(&g, 3), u), try lit(&g, 1));
    _ = try g.union_(u, u3p1);

    _ = try g.rebuild();

    // All cycles converged cleanly! `u` detected bottom contradiction, while satisfiable cycles stayed non-bottom!
    try t.expect(Analysis64.canonicalize(&g, u).isBottom());
    try t.expect(!Analysis64.canonicalize(&g, z).isBottom());
    try t.expect(!Analysis64.canonicalize(&g, p).isBottom());

    // Strict `DidMerge.none` idempotence on equal merges!
    var d_eq = Analysis64.canonicalize(&g, q);
    const dm = Analysis64.merge(&d_eq, d_eq);
    try t.expectEqual(eg.DidMerge.none, dm);
    try t.expect(!dm.a_changed and !dm.b_changed);
}

fn oomLayoutFixture(a: A) !void {
    var g = Graph64.init(a);
    defer g.deinit();

    const base = try symAligned(&g, 0, 128);
    const row = try sym(&g, 1);
    const col = try sym(&g, 2);
    const row2 = try sym(&g, 3);
    const col2 = try sym(&g, 4);

    const tile1 = try bin(&g, .add, base, try bin(&g, .add, try bin(&g, .mul, try lit(&g, 128), row), try bin(&g, .mul, try lit(&g, 4), col)));
    const tile2 = try bin(&g, .add, try bin(&g, .add, base, try lit(&g, 1024)), try bin(&g, .add, try bin(&g, .mul, try lit(&g, 128), row2), try bin(&g, .mul, try lit(&g, 4), col2)));
    const alias_row = try bin(&g, .add, row, try lit(&g, 0));
    _ = try g.union_(row, alias_row);
    _ = try g.rebuild();

    const bounds = [_]DimBound{
        .{ .dim_id = row, .min = 0, .extent = 8 },
        .{ .dim_id = col, .min = 0, .extent = 16 },
        .{ .dim_id = row2, .min = 0, .extent = 8 },
        .{ .dim_id = col2, .min = 0, .extent = 16 },
    };
    try t.expect(Analysis64.proveSliceNoAliasWrappingSafe(&g, tile1, 4, tile2, 4, &bounds));
    try t.expect(Analysis64.proveVectorContiguous(&g, tile1, col, 4, 4, 16, &.{}));
    const ax8x4 = [_]LaneAxis{
        .{ .dim_id = row, .divisor = 1, .extent = 8 },
        .{ .dim_id = col, .divisor = 8, .extent = 4 },
    };
    try t.expect(Analysis64.proveSmemBankConflictFree(&g, tile1, &ax8x4, &.{}, SmemBankConfig.fromPreset(.swizzle_128b, 4)));
}

test "G39 exhaustive OOM for TensorLayoutAnalysis E-Graph build, union, rebuild, and layout queries" {
    try t.checkAllAllocationFailures(t.allocator, oomLayoutFixture, .{});
}
