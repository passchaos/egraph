//! G39 wrapping-sound multi-dimensional affine tensor layout, contiguity & SMEM bank-conflict analysis.
//!
//! Extends G38's 1D `RelationalAffine(width)` (`src/relational_affine_analysis.zig`) to
//! multi-dimensional affine tensor indexing:
//!   `value == sum_{k=0}^{num_terms-1} stride_k * dim_k + offset (mod 2^W)`
//! with stack-friendly canonical sorted `(dim_id, stride)` terms (`MAX_DIMS = 4` index
//! dimensions + 1 symbolic base => `MAX_TERMS = 5`), integrated with G37/G38's non-relational
//! `ModularStride x KnownBits x IntRange` reduced product and E-Graph union-find canonicalization.
//!
//! Strictly wrapping-sound queries modulo `2^W`:
//! - `proveSliceNoAliasWrappingSafe`: proves two ND affine accesses with bounded index ranges
//!   `[min_k, min_k + extent_k)` and element widths `(len1, len2)` are pairwise disjoint modulo `2^W`
//!   (handling circular modular separation via exact `i256` interval arithmetic, power-of-two
//!   interleaved stride separation, and non-wrapping bounding-interval disjointness while rejecting
//!   all wrap-around traps).
//! - `proveVectorContiguous`: proves an ND affine access along a target warp/thread index `dim_id`
//!   has exact stride `elem_bytes`, alignment `vec_bytes` (`16B` `LDG.E.128`, `128B` TMA) at
//!   `lane == 0`, and zero wrap across `lane in [0, vec_lanes)`.
//! - `analyzeSmemBankConflicts` / `proveSmemBankConflictFree`: proves a 2D/ND shared-memory tile
//!   access across `lanes` (`32`, `num_banks = 32`, `bank_width = 4B` or `8B`, optional XOR swizzle
//!   `bank(addr) = ((addr / bank_width) ^ ((addr >> swizzle_shift) & swizzle_mask)) mod num_banks`,
//!   including Blackwell `SWIZZLE_128B` / `SWIZZLE_64B` / `SWIZZLE_32B`) has `conflict_degree == 1`
//!   or returns a sound upper bound on maximum bank conflicts over all feasible base residues.
//!
//! Finite lattice height & cyclic termination:
//! - Non-relational `scalar` uses G37's bounded merge (`<= 649` transitions for 64-bit).
//! - `has_affine` transitions `false -> true` at most once.
//! - Distinct `dim_id` tuples are ordered by the strictly well-founded largest-ID-first ordinal
//!   `omega^MAX_TERMS` (`(d_{m-1}, ..., d_0)` padded with `-1`), so derived multi-dim forms
//!   `[base, row, col]` beat self-roots `[addr]` while cyclic self-additions (`y == y + x`)
//!   are blocked immediately.
//! - Same `dim_id` tuples with different strides detect power-of-two linear congruence
//!   contradictions (`bottom`) and allow at most one transition to all-unit strides, blocking
//!   cyclic scale-countdown loops.
//! - Equal inputs short-circuit immediately with `DidMerge.none` (`a_changed == false`).

const std = @import("std");
const kb = @import("known_bits_analysis.zig");
const mod64 = @import("modular_stride_analysis.zig");
const rel = @import("relational_affine_analysis.zig");
const DidMerge = @import("analysis.zig").DidMerge;
const Id = @import("id.zig").Id;

pub const Op = rel.Op;
pub const MAX_DIMS: usize = 4;
/// Up to `MAX_DIMS = 4` index dimensions plus 1 symbolic tensor base pointer.
pub const MAX_TERMS: usize = MAX_DIMS + 1;

pub const AffineTerm = struct {
    dim_id: Id = Id.invalid,
    stride: u64 = 0,
};

/// Bounded index range `idx in [min, min + extent)` (non-empty: `extent >= 1`, `min + extent <= 2^W`).
pub const DimBound = struct {
    dim_id: Id,
    min: u64 = 0,
    extent: u64,
};

/// Maps a warp/thread `lane in 0..lanes` to a tensor dimension: `axis(lane) = (lane / divisor) % extent`.
pub const LaneAxis = struct {
    dim_id: Id,
    divisor: u32 = 1,
    extent: u32 = 32,
};

pub const SmemSwizzlePreset = enum {
    none,
    /// Blackwell TMA 32B XOR swizzle (`16B` atoms across 2 rows).
    swizzle_32b,
    /// Blackwell TMA 64B XOR swizzle (`16B` atoms across 4 rows).
    swizzle_64b,
    /// Blackwell TMA 128B XOR swizzle (`16B` atoms across 8 rows).
    swizzle_128b,
};

pub const SmemBankConfig = struct {
    lanes: u32 = 32,
    num_banks: u32 = 32,
    /// Bank width in bytes (power of two: typically `4` or `8`).
    bank_width: u64 = 4,
    /// Optional XOR swizzle shift & mask in the hardware formula:
    /// `bank(addr) = ((addr / bank_width) ^ ((addr >> swizzle_shift) & swizzle_mask)) mod num_banks`.
    swizzle_shift: u6 = 0,
    swizzle_mask: u64 = 0,

    pub fn fromPreset(preset: SmemSwizzlePreset, bank_width: u64) @This() {
        return switch (preset) {
            .none => .{ .bank_width = bank_width, .swizzle_shift = 0, .swizzle_mask = 0 },
            // Exact Blackwell TMA / CuTe Swizzle<B, M=4, S=3> (`swz(a) = a ^ (((a >> 7) & ((1<<B)-1)) << 4)`):
            // In 4B bank coords (`>> 2`): `shift = 5`, masks `0x04` (32B), `0x0c` (64B), `0x1c` (128B).
            // In 8B bank coords (`>> 3`): `shift = 6`, masks `0x02` (32B), `0x06` (64B), `0x0e` (128B).
            .swizzle_32b => if (bank_width == 8)
                .{ .bank_width = 8, .swizzle_shift = 6, .swizzle_mask = 0x02 }
            else
                .{ .bank_width = bank_width, .swizzle_shift = 5, .swizzle_mask = 0x04 },
            .swizzle_64b => if (bank_width == 8)
                .{ .bank_width = 8, .swizzle_shift = 6, .swizzle_mask = 0x06 }
            else
                .{ .bank_width = bank_width, .swizzle_shift = 5, .swizzle_mask = 0x0c },
            .swizzle_128b => if (bank_width == 8)
                .{ .bank_width = 8, .swizzle_shift = 6, .swizzle_mask = 0x0e }
            else
                .{ .bank_width = bank_width, .swizzle_shift = 5, .swizzle_mask = 0x1c },
        };
    }

    /// Concrete bank function matching the hardware definition verbatim.
    pub fn bankOf(self: @This(), addr: u64) u32 {
        const word = addr / self.bank_width;
        const xor_part = if (self.swizzle_mask == 0) @as(u64, 0) else ((addr >> self.swizzle_shift) & self.swizzle_mask);
        return @intCast((word ^ xor_part) % self.num_banks);
    }
};

pub const SmemBankResult = struct {
    /// True ONLY when `max_conflict_bound == 1` is proven for EVERY concrete valuation.
    is_conflict_free: bool = false,
    /// Sound upper bound on maximum number of warp lanes hitting the same bank (`1..lanes`).
    max_conflict_bound: u32 = 32,
    /// True when the upper bound was computed by exact exhaustion over all feasible base residues.
    exact: bool = false,
    /// True when the input fact or constraint system is provably contradictory (`bottom`).
    is_bottom: bool = false,
};

fn gcdU128(a_: u128, b_: u128) u128 {
    var a = a_;
    var b = b_;
    while (b != 0) {
        const r = a % b;
        a = b;
        b = r;
    }
    return a;
}

/// Width-generic wrapping-sound multi-dimensional affine tensor layout fact:
/// `value == sum_{k=0}^{num_terms-1} terms[k].stride * dim(terms[k].dim_id) + offset (mod 2^width)`
/// AND `value in scalar`.
pub fn TensorLayout(comptime width: u7) type {
    if (width == 0 or width > 64) @compileError("word width must be 1..64");
    const Scalar = rel.ModularStrideRange(width);
    const BitsRange = kb.ReducedProduct(width);
    const Stride = rel.ModularStride(width);
    return struct {
        const Self = @This();
        pub const ScalarType = Scalar;
        pub const mask: u64 = BitsRange.mask;
        pub const period: u128 = @as(u128, 1) << width;
        pub const period_i256: i256 = @as(i256, 1) << width;
        pub const sign_bit: u64 = @as(u64, 1) << @as(u6, @intCast(width - 1));

        pub const DimScalar = struct {
            dim_id: Id,
            scalar: Scalar,
        };

        scalar: Scalar = Scalar.top,
        has_affine: bool = false,
        num_terms: u8 = 0,
        terms: [MAX_TERMS]AffineTerm = @splat(.{}),
        offset: Scalar = Scalar.top,
        is_bottom: bool = false,

        pub const top: Self = .{};
        pub const bottom: Self = .{
            .scalar = Scalar.bottom,
            .has_affine = false,
            .num_terms = 0,
            .terms = @splat(.{}),
            .offset = Scalar.bottom,
            .is_bottom = true,
        };

        pub fn constant(v: u64) Self {
            return .{
                .scalar = Scalar.constant(v),
                .has_affine = false,
                .num_terms = 0,
                .terms = @splat(.{}),
                .offset = Scalar.top,
                .is_bottom = false,
            };
        }

        pub fn fromScalar(s: Scalar) Self {
            const red = s.reduce();
            if (red.isBottom()) return bottom;
            return .{
                .scalar = red,
                .has_affine = false,
                .num_terms = 0,
                .terms = @splat(.{}),
                .offset = Scalar.top,
                .is_bottom = false,
            };
        }

        pub fn selfRoot(id: Id, scalar_: Scalar) Self {
            const red = scalar_.reduce();
            if (red.isBottom()) return bottom;
            var out = Self{
                .scalar = red,
                .has_affine = true,
                .num_terms = 1,
                .terms = @splat(.{}),
                .offset = Scalar.constant(0),
                .is_bottom = false,
            };
            out.terms[0] = .{ .dim_id = id, .stride = 1 & mask };
            return out.reduce();
        }

        pub fn fromTermsOffset(raw_terms: []const AffineTerm, offset_: Scalar, scalar_: Scalar) Self {
            var out = Self{
                .scalar = scalar_,
                .has_affine = true,
                .num_terms = 0,
                .terms = @splat(.{}),
                .offset = offset_,
                .is_bottom = false,
            };
            var buf: [MAX_TERMS]AffineTerm = @splat(.{});
            var len: usize = 0;
            for (raw_terms) |t| {
                const s = t.stride & mask;
                if (t.dim_id == Id.invalid or s == 0) continue;
                var merged = false;
                for (buf[0..len]) |*e| {
                    if (e.dim_id == t.dim_id) {
                        e.stride = (e.stride +% s) & mask;
                        merged = true;
                        break;
                    }
                }
                if (!merged) {
                    if (len >= MAX_TERMS) return fromScalar(scalar_);
                    buf[len] = .{ .dim_id = t.dim_id, .stride = s };
                    len += 1;
                }
            }
            var write: usize = 0;
            for (buf[0..len]) |e| {
                if (e.stride != 0) {
                    out.terms[write] = e;
                    write += 1;
                }
            }
            out.num_terms = @intCast(write);
            return out.reduce();
        }

        pub fn isBottom(self: Self) bool {
            return self.is_bottom or self.scalar.isBottom();
        }

        pub fn hasAffine(self: Self) bool {
            return !self.isBottom() and self.has_affine and self.num_terms > 0;
        }

        pub fn constantValue(self: Self) ?u64 {
            if (self.isBottom()) return null;
            return self.scalar.constantValue();
        }

        pub fn activeTerms(self: *const Self) []const AffineTerm {
            return self.terms[0..self.num_terms];
        }

        pub fn findStride(self: *const Self, dim_id: Id) ?u64 {
            if (!self.hasAffine()) return null;
            for (self.terms[0..self.num_terms]) |t| {
                if (t.dim_id == dim_id) return t.stride;
            }
            return null;
        }

        /// Evaluates concrete soundness against a valuation assigning each symbolic `dim_id`
        /// a concrete `width`-bit value via `env_fn(ctx, dim_id) -> u64`.
        pub fn containsConcrete(self: Self, val: u64, ctx: anytype, comptime env_fn: fn (@TypeOf(ctx), Id) u64) bool {
            if (self.isBottom() or (val & ~mask) != 0) return false;
            if (!self.scalar.contains(val)) return false;
            if (self.hasAffine()) {
                var sum: u64 = 0;
                for (self.terms[0..self.num_terms]) |t| {
                    const dv = env_fn(ctx, t.dim_id) & mask;
                    sum = (sum +% (t.stride *% dv)) & mask;
                }
                const delta = (val -% sum) & mask;
                if (!self.offset.contains(delta)) return false;
            }
            return true;
        }

        fn sortAndCompactTerms(terms: *[MAX_TERMS]AffineTerm, count: *u8) void {
            var n: usize = @min(@as(usize, count.*), MAX_TERMS);
            // Filter invalid / zero-stride entries.
            var w: usize = 0;
            for (terms[0..n]) |t| {
                const s = t.stride & mask;
                if (t.dim_id != Id.invalid and s != 0) {
                    terms[w] = .{ .dim_id = t.dim_id, .stride = s };
                    w += 1;
                }
            }
            n = w;
            // Insertion sort by `dim_id.raw()` ascending (n <= 5).
            var i: usize = 1;
            while (i < n) : (i += 1) {
                const key = terms[i];
                var j: usize = i;
                while (j > 0 and terms[j - 1].dim_id.raw() > key.dim_id.raw()) : (j -= 1) {
                    terms[j] = terms[j - 1];
                }
                terms[j] = key;
            }
            // Combine duplicate `dim_id`s and drop zero sums.
            var out_len: usize = 0;
            var k: usize = 0;
            while (k < n) {
                const id = terms[k].dim_id;
                var stride = terms[k].stride;
                k += 1;
                while (k < n and terms[k].dim_id == id) : (k += 1) {
                    stride = (stride +% terms[k].stride) & mask;
                }
                if (stride != 0) {
                    terms[out_len] = .{ .dim_id = id, .stride = stride };
                    out_len += 1;
                }
            }
            for (out_len..MAX_TERMS) |z| terms[z] = .{};
            count.* = @intCast(out_len);
        }

        pub fn reduce(input: Self) Self {
            if (input.is_bottom) return bottom;
            var out = input;
            out.scalar = out.scalar.reduce();
            if (out.scalar.isBottom()) return bottom;
            if (!out.has_affine) {
                out.num_terms = 0;
                out.terms = @splat(.{});
                out.offset = Scalar.top;
                return out;
            }
            out.offset = out.offset.reduce();
            if (out.offset.isBottom()) return bottom;
            sortAndCompactTerms(&out.terms, &out.num_terms);
            if (out.num_terms == 0) {
                // Exact algebraic cancellation of all symbolic terms!
                out.scalar = out.scalar.meet(out.offset);
                if (out.scalar.isBottom()) return bottom;
                out.has_affine = false;
                out.offset = Scalar.top;
                return out;
            }
            // Even-stride low-bit transfer into `scalar`:
            // if every stride is divisible by `2^min_tz`, transfer `gcd(2^min_tz, offset_modulus)`.
            var min_tz: u7 = width;
            for (out.terms[0..out.num_terms]) |t| {
                const tz: u7 = @intCast(@ctz(t.stride));
                if (tz < min_tz) min_tz = tz;
            }
            if (min_tz > 0 and min_tz < width) {
                const pow2: u64 = @as(u64, 1) << @as(u6, @intCast(min_tz));
                const o_eff = out.offset.effectiveStride();
                const g: u64 = @intCast(gcdU128(pow2, o_eff.modulus));
                if (g > 1) {
                    const implied = Scalar{
                        .facts = BitsRange.top,
                        .stride = .{ .modulus = g, .residue = o_eff.residue % g },
                    };
                    out.scalar = out.scalar.meet(implied);
                    if (out.scalar.isBottom()) return bottom;
                }
            }
            return out;
        }

        fn offsetScore(off: Scalar) u8 {
            if (off.isBottom()) return 0;
            if (off.constantValue() != null) return 4;
            if (off.facts.range.umin > 0 or off.facts.range.umax < mask) return 3;
            const es = off.effectiveStride();
            if (es.modulus == 0 or es.modulus > 1) return 2;
            const known = (off.facts.bits.zeros | off.facts.bits.ones) & mask;
            if (known != 0) return 1;
            return 0;
        }

        /// Strictly well-founded largest-ID-first total order on sorted `dim_id` tuples
        /// (`(d_{m-1}, ..., d_0)` padded on the right with `-1`, ordinal `omega^MAX_TERMS`).
        /// Returns `.lt` if `a` strictly precedes `b`, `.gt` if `b` precedes `a`, `.eq` if identical `dim_id` sets.
        pub fn compareDimIds(a_terms: []const AffineTerm, b_terms: []const AffineTerm) std.math.Order {
            var ia: usize = a_terms.len;
            var ib: usize = b_terms.len;
            while (ia > 0 and ib > 0) {
                ia -= 1;
                ib -= 1;
                const da = a_terms[ia].dim_id.raw();
                const db = b_terms[ib].dim_id.raw();
                if (da < db) return .lt;
                if (da > db) return .gt;
            }
            if (ia == 0 and ib == 0) return .eq;
            return if (ia == 0) .lt else .gt;
        }

        fn sameTermsExact(a: Self, b: Self) bool {
            if (a.num_terms != b.num_terms) return false;
            for (0..a.num_terms) |i| {
                if (a.terms[i].dim_id != b.terms[i].dim_id or a.terms[i].stride != b.terms[i].stride) return false;
            }
            return true;
        }

        fn isAllUnitStrides(a: Self) bool {
            if (!a.hasAffine()) return false;
            for (a.terms[0..a.num_terms]) |t| if (t.stride != (1 & mask)) return false;
            return true;
        }

        fn combineAffineTerms(
            a_terms: []const AffineTerm,
            b_terms: []const AffineTerm,
            negate_b: bool,
            out_buf: *[2 * MAX_TERMS]AffineTerm,
        ) usize {
            var ia: usize = 0;
            var ib: usize = 0;
            var out_len: usize = 0;
            while (ia < a_terms.len or ib < b_terms.len) {
                if (ib >= b_terms.len or (ia < a_terms.len and a_terms[ia].dim_id.raw() < b_terms[ib].dim_id.raw())) {
                    out_buf[out_len] = a_terms[ia];
                    out_len += 1;
                    ia += 1;
                } else if (ia >= a_terms.len or b_terms[ib].dim_id.raw() < a_terms[ia].dim_id.raw()) {
                    const s = if (negate_b) (0 -% b_terms[ib].stride) & mask else b_terms[ib].stride;
                    if (s != 0) {
                        out_buf[out_len] = .{ .dim_id = b_terms[ib].dim_id, .stride = s };
                        out_len += 1;
                    }
                    ib += 1;
                } else {
                    const sb = if (negate_b) (0 -% b_terms[ib].stride) & mask else b_terms[ib].stride;
                    const s = (a_terms[ia].stride +% sb) & mask;
                    if (s != 0) {
                        out_buf[out_len] = .{ .dim_id = a_terms[ia].dim_id, .stride = s };
                        out_len += 1;
                    }
                    ia += 1;
                    ib += 1;
                }
            }
            return out_len;
        }

        fn pickFallback(c1: Self, c2: Self) Self {
            const s1 = if (c1.hasAffine()) offsetScore(c1.offset) else 0;
            const s2 = if (c2.hasAffine()) offsetScore(c2.offset) else 0;
            if (s1 == 0 and s2 == 0) return fromScalar(c1.scalar);
            if (s1 > s2) return c1;
            if (s2 > s1) return c2;
            const span1: u128 = @as(u128, c1.offset.facts.range.umax) - c1.offset.facts.range.umin;
            const span2: u128 = @as(u128, c2.offset.facts.range.umax) - c2.offset.facts.range.umin;
            if (span1 < span2) return c1;
            if (span2 < span1) return c2;
            if (compareDimIds(c1.activeTerms(), c2.activeTerms()) != .gt) return c1;
            return c2;
        }

        /// Wrapping-sound multi-dimensional affine transfer over already-canonicalized operands.
        pub fn transfer(op: Op, a_: Self, b_: Self, c_: Self) Self {
            if (op == .unknown) return top;
            const a = a_.reduce();
            if (op == .constant) return a;
            if (a.isBottom()) return bottom;
            if (op == .neg) {
                const sc = Scalar.transfer(.neg, a.scalar, Scalar.top, Scalar.top);
                if (a.hasAffine()) {
                    var neg_terms: [MAX_TERMS]AffineTerm = @splat(.{});
                    for (a.terms[0..a.num_terms], 0..) |t, i| {
                        neg_terms[i] = .{ .dim_id = t.dim_id, .stride = (0 -% t.stride) & mask };
                    }
                    const noff = Scalar.transfer(.neg, a.offset, Scalar.top, Scalar.top);
                    return fromTermsOffset(neg_terms[0..a.num_terms], noff, sc);
                }
                return fromScalar(sc);
            }
            if (op == .bit_not) {
                const sc = Scalar.transfer(.bit_not, a.scalar, Scalar.top, Scalar.top);
                if (a.hasAffine()) {
                    // Two's complement identity: `~x == (-x - 1) mod 2^W`.
                    var neg_terms: [MAX_TERMS]AffineTerm = @splat(.{});
                    for (a.terms[0..a.num_terms], 0..) |t, i| {
                        neg_terms[i] = .{ .dim_id = t.dim_id, .stride = (0 -% t.stride) & mask };
                    }
                    const noff = Scalar.transfer(.bit_not, a.offset, Scalar.top, Scalar.top);
                    return fromTermsOffset(neg_terms[0..a.num_terms], noff, sc);
                }
                return fromScalar(sc);
            }

            const b = b_.reduce();
            if (b.isBottom()) return bottom;
            const c = if (op == .select) c_.reduce() else top;
            if (op == .select and c.isBottom()) return bottom;

            if (op == .select) {
                if (a.scalar.facts.knownNonZero()) return b;
                if (a.scalar.constantValue() == 0) return c;
                const sc = b.scalar.join(c.scalar);
                if (b.hasAffine() and c.hasAffine() and sameTermsExact(b, c)) {
                    return fromTermsOffset(b.terms[0..b.num_terms], b.offset.join(c.offset), sc);
                }
                return fromScalar(sc);
            }

            const sc = Scalar.transfer(op, a.scalar, b.scalar, c.scalar);
            if (sc.isBottom()) return bottom;

            switch (op) {
                .add, .sub => {
                    const is_sub = (op == .sub);
                    if (a.hasAffine() and b.hasAffine()) {
                        var combined: [2 * MAX_TERMS]AffineTerm = undefined;
                        const len = combineAffineTerms(a.activeTerms(), b.activeTerms(), is_sub, &combined);
                        if (len <= MAX_TERMS) {
                            const noff = Scalar.transfer(op, a.offset, b.offset, Scalar.top);
                            return fromTermsOffset(combined[0..len], noff, sc);
                        }
                        // Exceeds `MAX_TERMS`: sound single-side projections folding the other's scalar into offset.
                        const c1 = fromTermsOffset(a.activeTerms(), Scalar.transfer(op, a.offset, b.scalar, Scalar.top), sc);
                        var b_neg: [MAX_TERMS]AffineTerm = @splat(.{});
                        for (b.activeTerms(), 0..) |t, i| {
                            b_neg[i] = .{ .dim_id = t.dim_id, .stride = if (is_sub) (0 -% t.stride) & mask else t.stride };
                        }
                        const o2 = if (is_sub)
                            Scalar.transfer(.sub, a.scalar, b.offset, Scalar.top)
                        else
                            Scalar.transfer(.add, b.offset, a.scalar, Scalar.top);
                        const c2 = fromTermsOffset(b_neg[0..b.num_terms], o2, sc);
                        return pickFallback(c1, c2);
                    }
                    if (a.hasAffine()) {
                        return fromTermsOffset(a.activeTerms(), Scalar.transfer(op, a.offset, b.scalar, Scalar.top), sc);
                    }
                    if (b.hasAffine()) {
                        var b_terms: [MAX_TERMS]AffineTerm = @splat(.{});
                        for (b.activeTerms(), 0..) |t, i| {
                            b_terms[i] = .{ .dim_id = t.dim_id, .stride = if (is_sub) (0 -% t.stride) & mask else t.stride };
                        }
                        const noff = if (is_sub)
                            Scalar.transfer(.sub, a.scalar, b.offset, Scalar.top)
                        else
                            Scalar.transfer(.add, b.offset, a.scalar, Scalar.top);
                        return fromTermsOffset(b_terms[0..b.num_terms], noff, sc);
                    }
                    return fromScalar(sc);
                },
                .mul => {
                    if (b.scalar.constantValue()) |k| {
                        if (a.hasAffine()) {
                            var scaled: [MAX_TERMS]AffineTerm = @splat(.{});
                            for (a.activeTerms(), 0..) |t, i| {
                                scaled[i] = .{ .dim_id = t.dim_id, .stride = (t.stride *% k) & mask };
                            }
                            const noff = Scalar.transfer(.mul, a.offset, Scalar.constant(k), Scalar.top);
                            return fromTermsOffset(scaled[0..a.num_terms], noff, sc);
                        }
                    }
                    if (a.scalar.constantValue()) |k| {
                        if (b.hasAffine()) {
                            var scaled: [MAX_TERMS]AffineTerm = @splat(.{});
                            for (b.activeTerms(), 0..) |t, i| {
                                scaled[i] = .{ .dim_id = t.dim_id, .stride = (t.stride *% k) & mask };
                            }
                            const noff = Scalar.transfer(.mul, b.offset, Scalar.constant(k), Scalar.top);
                            return fromTermsOffset(scaled[0..b.num_terms], noff, sc);
                        }
                    }
                    return fromScalar(sc);
                },
                .shl => {
                    if (b.scalar.constantValue()) |shift| {
                        if (shift >= width) return constant(0);
                        const factor: u64 = @as(u64, 1) << @as(u6, @intCast(shift));
                        if (a.hasAffine()) {
                            var scaled: [MAX_TERMS]AffineTerm = @splat(.{});
                            for (a.activeTerms(), 0..) |t, i| {
                                scaled[i] = .{ .dim_id = t.dim_id, .stride = (t.stride *% factor) & mask };
                            }
                            const noff = Scalar.transfer(.mul, a.offset, Scalar.constant(factor), Scalar.top);
                            return fromTermsOffset(scaled[0..a.num_terms], noff, sc);
                        }
                    }
                    return fromScalar(sc);
                },
                .umin, .umax, .smin, .smax => {
                    if (a.hasAffine() and b.hasAffine() and sameTermsExact(a, b)) {
                        return fromTermsOffset(a.activeTerms(), a.offset.join(b.offset), sc);
                    }
                    return fromScalar(sc);
                },
                else => return fromScalar(sc),
            }
        }

        /// Checks whether `sum_k (s1_k - s2_k) * dim_k == (o2 - o1) (mod 2^W)` is provably
        /// unsatisfiable via power-of-two linear congruence `gcd(2^W, gcd_k |s1_k - s2_k|) | (o2 - o1)`.
        fn sameDimsStrideContradiction(a_terms: []const AffineTerm, o1: Scalar, b_terms: []const AffineTerm, o2: Scalar) bool {
            var min_tz: u7 = width;
            for (a_terms, b_terms) |ta, tb| {
                const ds = (ta.stride -% tb.stride) & mask;
                if (ds == 0) continue;
                const tz: u7 = @intCast(@ctz(ds));
                if (tz < min_tz) min_tz = tz;
            }
            if (min_tz == 0) return false;
            const diff = Scalar.transfer(.sub, o2, o1, Scalar.top);
            if (diff.isBottom()) return true;
            if (min_tz >= width) return !diff.contains(0);
            const g: u64 = @as(u64, 1) << @as(u6, @intCast(min_tz));
            const target = Stride{ .modulus = g, .residue = 0 };
            return diff.effectiveStride().meet(target).is_bottom;
        }

        /// Bounded monotone E-Class merge with strict `DidMerge.none` idempotence and
        /// finite lattice height under arbitrary cyclic E-Graphs.
        pub fn mergeBoundedInto(a: *Self, b: Self) DidMerge {
            if (std.meta.eql(a.*, b)) return .none;
            const old = a.*;
            if (old.isBottom() or b.isBottom()) {
                a.* = bottom;
                return .{ .a_changed = !old.isBottom(), .b_changed = !b.isBottom() };
            }

            var new_scalar = old.scalar;
            _ = Scalar.mergeInto(&new_scalar, b.scalar);
            if (new_scalar.isBottom()) {
                a.* = bottom;
                return .{ .a_changed = true, .b_changed = true };
            }

            const a_has = old.hasAffine();
            const b_has = b.hasAffine();

            var result = Self{
                .scalar = new_scalar,
                .has_affine = false,
                .num_terms = 0,
                .terms = @splat(.{}),
                .offset = Scalar.top,
                .is_bottom = false,
            };

            if (!a_has and !b_has) {
                // Purely non-relational.
            } else if (!a_has and b_has) {
                result.has_affine = true;
                result.num_terms = b.num_terms;
                result.terms = b.terms;
                result.offset = b.offset;
            } else if (a_has and !b_has) {
                result.has_affine = true;
                result.num_terms = old.num_terms;
                result.terms = old.terms;
                result.offset = old.offset;
            } else {
                const ord = compareDimIds(old.activeTerms(), b.activeTerms());
                switch (ord) {
                    .eq => {
                        if (sameTermsExact(old, b)) {
                            if (old.offset.meet(b.offset).isBottom()) {
                                a.* = bottom;
                                return .{ .a_changed = true, .b_changed = true };
                            }
                            var new_off = old.offset;
                            _ = Scalar.mergeInto(&new_off, b.offset);
                            if (new_off.isBottom()) {
                                a.* = bottom;
                                return .{ .a_changed = true, .b_changed = true };
                            }
                            result.has_affine = true;
                            result.num_terms = old.num_terms;
                            result.terms = old.terms;
                            result.offset = new_off;
                        } else {
                            if (sameDimsStrideContradiction(old.activeTerms(), old.offset, b.activeTerms(), b.offset)) {
                                a.* = bottom;
                                return .{ .a_changed = true, .b_changed = true };
                            }
                            // Allow at most one transition to all-unit strides; blocks cyclic scale countdown.
                            if (isAllUnitStrides(b) and !isAllUnitStrides(old)) {
                                result.has_affine = true;
                                result.num_terms = b.num_terms;
                                result.terms = b.terms;
                                result.offset = b.offset;
                            } else {
                                result.has_affine = true;
                                result.num_terms = old.num_terms;
                                result.terms = old.terms;
                                result.offset = old.offset;
                            }
                        }
                    },
                    .gt => {
                        // `b`'s dim_id tuple strictly precedes `old` in well-founded `omega^MAX_TERMS` order!
                        result.has_affine = true;
                        result.num_terms = b.num_terms;
                        result.terms = b.terms;
                        result.offset = b.offset;
                    },
                    .lt => {
                        result.has_affine = true;
                        result.num_terms = old.num_terms;
                        result.terms = old.terms;
                        result.offset = old.offset;
                    },
                }
            }

            a.* = result;
            return .{
                .a_changed = !std.meta.eql(old, result),
                .b_changed = !std.meta.eql(b, result),
            };
        }

        fn signedRepI256(v_: u64) i256 {
            const v = v_ & mask;
            if (v >= sign_bit) {
                return @as(i256, v) - period_i256;
            }
            return @as(i256, v);
        }

        fn scalarFromBound(b: DimBound) ?Scalar {
            if (b.extent == 0) return null;
            const end_wide: u128 = @as(u128, b.min) + @as(u128, b.extent);
            if (end_wide > period) return null;
            const lo: u64 = b.min;
            const hi: u64 = @intCast(end_wide - 1);
            if (lo == hi) return Scalar.constant(lo);
            // Exact O(1) reduced product for contiguous unsigned interval `[lo, hi]`:
            // bits strictly above `msb(lo ^ hi)` are constant across `[lo, hi]`.
            const diff = lo ^ hi;
            const vary_bits: u7 = @intCast(64 - @clz(diff));
            const vary_mask: u64 = if (vary_bits >= 64) std.math.maxInt(u64) else (@as(u64, 1) << @as(u6, @intCast(vary_bits))) - 1;
            const known_mask: u64 = (~vary_mask) & mask;
            const smin: i64 = if ((lo < sign_bit) == (hi < sign_bit)) BitsRange.signed(lo) else BitsRange.signed_min;
            const smax: i64 = if ((lo < sign_bit) == (hi < sign_bit)) BitsRange.signed(hi) else BitsRange.signed_max;
            return .{
                .facts = .{
                    .bits = .{ .zeros = (~lo) & known_mask, .ones = lo & known_mask },
                    .range = .{ .umin = lo, .umax = hi, .smin = smin, .smax = smax },
                    .is_bottom = false,
                },
                .stride = Stride.top,
            };
        }

        /// Validates all caller-provided bounds and returns the tightest sound `Scalar`
        /// for `dim_id` by intersecting `dim_scalars` and all matching `bounds`.
        /// Returns `null` on invalid bounds (`extent == 0`, overflow past `2^W`) or bottom contradiction.
        fn resolveDimScalar(dim_id: Id, bounds: []const DimBound, dim_scalars: []const DimScalar) ?Scalar {
            var acc = Scalar.top;
            for (dim_scalars) |ds| {
                if (ds.dim_id == dim_id) {
                    acc = acc.meet(ds.scalar);
                    if (acc.isBottom()) return null;
                }
            }
            for (bounds) |b| {
                const bs = scalarFromBound(b) orelse return null;
                if (b.dim_id == dim_id) {
                    acc = acc.meet(bs);
                    if (acc.isBottom()) return null;
                }
            }
            return acc.reduce();
        }

        fn validateAllBounds(bounds: []const DimBound, dim_scalars: []const DimScalar) bool {
            for (bounds) |b| {
                if (scalarFromBound(b) == null) return false;
            }
            // Check pairwise consistency for duplicate dim_ids across bounds and dim_scalars.
            for (bounds, 0..) |b, i| {
                var acc = scalarFromBound(b) orelse return false;
                for (bounds[i + 1 ..]) |b2| {
                    if (b2.dim_id == b.dim_id) {
                        const bs2 = scalarFromBound(b2) orelse return false;
                        acc = acc.meet(bs2);
                        if (acc.isBottom()) return false;
                    }
                }
                for (dim_scalars) |ds| {
                    if (ds.dim_id == b.dim_id) {
                        acc = acc.meet(ds.scalar);
                        if (acc.isBottom()) return false;
                    }
                }
            }
            for (dim_scalars) |ds| {
                if (ds.scalar.isBottom()) return false;
            }
            return true;
        }

        fn evalAffineScalar(self: Self, bounds: []const DimBound, dim_scalars: []const DimScalar) ?Scalar {
            if (self.isBottom()) return null;
            var sc = self.scalar;
            if (self.hasAffine()) {
                var acc = self.offset;
                for (self.activeTerms()) |t| {
                    const ds = resolveDimScalar(t.dim_id, bounds, dim_scalars) orelse return null;
                    const term_sc = Scalar.transfer(.mul, Scalar.constant(t.stride), ds, Scalar.top);
                    acc = Scalar.transfer(.add, acc, term_sc, Scalar.top);
                    if (acc.isBottom()) return null;
                }
                sc = sc.meet(acc);
            }
            if (sc.isBottom()) return null;
            return sc;
        }

        fn checkCircularInterval(total_lo: i256, total_hi: i256, len_a: u64, len_b: u64) bool {
            if (total_hi < total_lo) return false;
            if (total_hi - total_lo >= period_i256) return false;
            const q = @divFloor(total_lo, period_i256);
            const r_lo = total_lo - q * period_i256;
            const r_hi = total_hi - q * period_i256;
            return r_lo >= @as(i256, len_a) and r_hi + @as(i256, len_b) <= period_i256;
        }

        const ResolvedDimTable = struct {
            items: [32]DimScalar = undefined,
            len: usize = 0,

            fn lookup(self: *const @This(), dim_id: Id) Scalar {
                for (self.items[0..self.len]) |it| {
                    if (it.dim_id == dim_id) return it.scalar;
                }
                return Scalar.top;
            }

            fn build(bounds: []const DimBound, dim_scalars: []const DimScalar) ?@This() {
                var tbl = @This(){};
                for (dim_scalars) |ds| {
                    if (ds.scalar.isBottom()) return null;
                    var found = false;
                    for (tbl.items[0..tbl.len]) |*it| {
                        if (it.dim_id == ds.dim_id) {
                            it.scalar = it.scalar.meet(ds.scalar);
                            if (it.scalar.isBottom()) return null;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        if (tbl.len >= tbl.items.len) return null;
                        tbl.items[tbl.len] = .{ .dim_id = ds.dim_id, .scalar = ds.scalar.reduce() };
                        if (tbl.items[tbl.len].scalar.isBottom()) return null;
                        tbl.len += 1;
                    }
                }
                for (bounds) |b| {
                    const bs = scalarFromBound(b) orelse return null;
                    var found = false;
                    for (tbl.items[0..tbl.len]) |*it| {
                        if (it.dim_id == b.dim_id) {
                            it.scalar = it.scalar.meet(bs);
                            if (it.scalar.isBottom()) return null;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        if (tbl.len >= tbl.items.len) return null;
                        tbl.items[tbl.len] = .{ .dim_id = b.dim_id, .scalar = bs };
                        tbl.len += 1;
                    }
                }
                return tbl;
            }
        };

        fn evalAffineScalarCached(self: Self, tbl: *const ResolvedDimTable) ?Scalar {
            if (self.isBottom()) return null;
            var sc = self.scalar;
            if (self.hasAffine()) {
                // Fast short-circuit: if any term has an unbounded `Scalar.top` with odd stride,
                // the affine sum covers all `Z / 2^W Z` (`Scalar.top`), so `sc.meet(top) == sc`.
                for (self.activeTerms()) |t| {
                    if ((t.stride & 1) != 0 and std.meta.eql(tbl.lookup(t.dim_id), Scalar.top)) {
                        return sc;
                    }
                }
                var acc = self.offset;
                for (self.activeTerms()) |t| {
                    const ds = tbl.lookup(t.dim_id);
                    const term_sc = Scalar.transfer(.mul, Scalar.constant(t.stride), ds, Scalar.top);
                    acc = Scalar.transfer(.add, acc, term_sc, Scalar.top);
                    if (acc.isBottom()) return null;
                }
                sc = sc.meet(acc);
            }
            if (sc.isBottom()) return null;
            return sc;
        }

        fn checkDirectedSliceDisjointCached(
            a: Self,
            len_a: u64,
            b: Self,
            len_b: u64,
            tbl: *const ResolvedDimTable,
        ) bool {
            if (!a.hasAffine() or !b.hasAffine()) return false;
            var diff_terms: [2 * MAX_TERMS]AffineTerm = undefined;
            const dlen = combineAffineTerms(b.activeTerms(), a.activeTerms(), true, &diff_terms);
            const diff_off = Scalar.transfer(.sub, b.offset, a.offset, Scalar.top);
            if (diff_off.isBottom()) return false;

            var sum_lo: i256 = 0;
            var sum_hi: i256 = 0;
            const off_es = diff_off.effectiveStride();
            var pow2_mod: u128 = if (off_es.is_bottom) 1 else if (off_es.modulus == 0) period else gcdU128(off_es.modulus, period);
            var mod_res: u128 = if (off_es.is_bottom) 0 else @as(u128, off_es.residue) % pow2_mod;

            for (diff_terms[0..dlen]) |t| {
                const ds = tbl.lookup(t.dim_id);
                const sv = signedRepI256(t.stride);
                const lo_k: i256 = ds.facts.range.umin;
                const hi_k: i256 = ds.facts.range.umax;
                if (sv >= 0) {
                    sum_lo += sv * lo_k;
                    sum_hi += sv * hi_k;
                } else {
                    sum_lo += sv * hi_k;
                    sum_hi += sv * lo_k;
                }
                if (pow2_mod > 1) {
                    const des = ds.effectiveStride();
                    if (des.is_bottom) {
                        pow2_mod = 1;
                    } else {
                        const term_m: u128 = if (des.modulus == 0) period else gcdU128(@as(u128, t.stride) * @as(u128, des.modulus), period);
                        pow2_mod = gcdU128(pow2_mod, term_m);
                        const tr: u128 = (@as(u128, t.stride) * @as(u128, des.residue)) % period;
                        mod_res = (mod_res + tr) % pow2_mod;
                    }
                }
            }

            if (checkCircularInterval(
                @as(i256, diff_off.facts.range.umin) + sum_lo,
                @as(i256, diff_off.facts.range.umax) + sum_hi,
                len_a,
                len_b,
            )) return true;

            if (checkCircularInterval(
                @as(i256, diff_off.facts.range.smin) + sum_lo,
                @as(i256, diff_off.facts.range.smax) + sum_hi,
                len_a,
                len_b,
            )) return true;

            if (pow2_mod > 1) {
                const r_pow2 = mod_res % pow2_mod;
                if (r_pow2 >= len_a and r_pow2 + len_b <= pow2_mod) return true;
            }
            return false;
        }

        /// Proves two ND affine accesses with bounded index ranges `[min_k, min_k + extent_k)`
        /// and element widths `(len1, len2)` are pairwise disjoint modulo `2^width`.
        /// Handles circular wrapping separation, interleaved power-of-two stride separation,
        /// and non-wrapping bounding-interval disjointness while failing closed on bottom,
        /// invalid bounds, or any wrap-around overlap risk.
        pub fn proveSliceNoAliasWrappingSafeFacts(
            a_: Self,
            len1: u64,
            b_: Self,
            len2: u64,
            bounds: []const DimBound,
            dim_scalars: []const DimScalar,
        ) bool {
            const a = a_.reduce();
            const b = b_.reduce();
            if (a.isBottom() or b.isBottom()) return false;
            const tbl = ResolvedDimTable.build(bounds, dim_scalars) orelse return false;
            if (len1 == 0 or len2 == 0) return true;
            if (@as(u128, len1) + @as(u128, len2) > period) return false;

            var sc1_opt: ?Scalar = null;
            var sc2_opt: ?Scalar = null;
            if (!std.meta.eql(a.scalar, Scalar.top)) {
                sc1_opt = evalAffineScalarCached(a, &tbl) orelse return false;
            }
            if (!std.meta.eql(b.scalar, Scalar.top)) {
                sc2_opt = evalAffineScalarCached(b, &tbl) orelse return false;
            }

            if (checkDirectedSliceDisjointCached(a, len1, b, len2, &tbl)) return true;
            if (checkDirectedSliceDisjointCached(b, len2, a, len1, &tbl)) return true;

            // Non-wrapping bounding-interval disjointness (handles distinct bases / static partitions).
            const sc1 = sc1_opt orelse (evalAffineScalarCached(a, &tbl) orelse return false);
            const sc2 = sc2_opt orelse (evalAffineScalarCached(b, &tbl) orelse return false);
            const u1_min: u128 = sc1.facts.range.umin;
            const u1_max: u128 = sc1.facts.range.umax;
            const u2_min: u128 = sc2.facts.range.umin;
            const u2_max: u128 = sc2.facts.range.umax;
            if (u1_max + len1 <= u2_min and u2_max + len2 <= period + u1_min) return true;
            if (u2_max + len2 <= u1_min and u1_max + len1 <= period + u2_min) return true;

            // Non-relational modular interleaved check on `sc2 - sc1`.
            const d_nr = Scalar.transfer(.sub, sc2, sc1, Scalar.top);
            if (!d_nr.isBottom()) {
                const es = d_nr.effectiveStride();
                if (!es.is_bottom) {
                    const m_pow2: u128 = if (es.modulus == 0) period else gcdU128(es.modulus, period);
                    const r_pow2: u128 = @as(u128, es.residue) % m_pow2;
                    if (r_pow2 >= len1 and r_pow2 + len2 <= m_pow2) return true;
                }
            }
            return false;
        }

        /// Proves an ND affine access along target warp/thread index `lane_dim_id` has:
        /// 1. Exact stride `elem_bytes` along `lane_dim_id`,
        /// 2. Alignment `vec_bytes` at `lane == 0` (`addr_0 == 0 (mod vec_bytes)`),
        /// 3. Zero wrap across `lane in [0, vec_lanes)` (`addr_0 + elem_bytes * vec_lanes <= 2^width`).
        pub fn proveVectorContiguousFacts(
            a_: Self,
            lane_dim_id: Id,
            elem_bytes: u64,
            vec_lanes: u64,
            vec_bytes: u64,
            bounds: []const DimBound,
            dim_scalars: []const DimScalar,
        ) bool {
            const a = a_.reduce();
            if (a.isBottom() or !a.hasAffine()) return false;
            if (lane_dim_id == Id.invalid) return false;
            if (elem_bytes == 0 or vec_lanes == 0 or vec_bytes == 0) return false;
            if (elem_bytes > mask) return false;
            const span: u128 = @as(u128, elem_bytes) * @as(u128, vec_lanes);
            if (span > period) return false;
            if ((a.findStride(lane_dim_id) orelse return false) != (elem_bytes & mask)) return false;
            const tbl = ResolvedDimTable.build(bounds, dim_scalars) orelse return false;

            // Compute `addr_0` (at `lane == 0`).
            var addr0 = a.offset;
            for (a.activeTerms()) |t| {
                if (t.dim_id == lane_dim_id) continue;
                const ds = tbl.lookup(t.dim_id);
                const term_sc = Scalar.transfer(.mul, Scalar.constant(t.stride), ds, Scalar.top);
                addr0 = Scalar.transfer(.add, addr0, term_sc, Scalar.top);
                if (addr0.isBottom()) return false;
            }

            // Check alignment at `lane == 0` and zero wrap across `[addr_0, addr_0 + span)`.
            if (!addr0.isAligned(vec_bytes)) return false;
            return @as(u128, addr0.facts.range.umax) + span <= period;
        }

        /// Computes a strictly wrapping-sound upper bound on maximum SMEM bank conflicts
        /// across `lane in [0, cfg.lanes)` under optional XOR swizzle:
        /// `bank(addr) = ((addr / bank_width) ^ ((addr >> swizzle_shift) & swizzle_mask)) mod num_banks`.
        pub fn analyzeSmemBankConflictsFacts(
            a_: Self,
            lane_axes: []const LaneAxis,
            bounds: []const DimBound,
            dim_scalars: []const DimScalar,
            cfg: SmemBankConfig,
        ) SmemBankResult {
            const fail_closed = SmemBankResult{
                .is_conflict_free = false,
                .max_conflict_bound = cfg.lanes,
                .exact = false,
                .is_bottom = false,
            };
            if (cfg.lanes == 0 or cfg.lanes > 256) return fail_closed;
            if (cfg.num_banks == 0 or cfg.num_banks > 256 or !std.math.isPowerOfTwo(cfg.num_banks)) return fail_closed;
            if (cfg.bank_width == 0 or !std.math.isPowerOfTwo(cfg.bank_width)) return fail_closed;

            const a = a_.reduce();
            if (a.isBottom()) {
                return .{ .is_conflict_free = false, .max_conflict_bound = cfg.lanes, .exact = false, .is_bottom = true };
            }
            if (!validateAllBounds(bounds, dim_scalars)) return fail_closed;

            // Validate `lane_axes` (non-zero divisor/extent, unique `dim_id`s, consistent with `dim_scalars`).
            for (lane_axes, 0..) |ax, i| {
                if (ax.dim_id == Id.invalid or ax.divisor == 0 or ax.extent == 0) return fail_closed;
                for (lane_axes[i + 1 ..]) |ax2| {
                    if (ax2.dim_id == ax.dim_id) return fail_closed;
                }
                for (dim_scalars) |ds| {
                    if (ds.dim_id == ax.dim_id) {
                        if (ds.scalar.isBottom()) {
                            return .{ .is_conflict_free = false, .max_conflict_bound = cfg.lanes, .exact = false, .is_bottom = true };
                        }
                        for (0..cfg.lanes) |t| {
                            const v: u64 = (@as(u64, @intCast(t)) / ax.divisor) % ax.extent;
                            if (!ds.scalar.contains(v)) {
                                return .{ .is_conflict_free = false, .max_conflict_bound = cfg.lanes, .exact = false, .is_bottom = true };
                            }
                        }
                    }
                }
            }

            // Purely non-relational access: all lanes may collide on the same bank unless `lanes == 1`.
            if (!a.hasAffine()) {
                return .{
                    .is_conflict_free = cfg.lanes == 1,
                    .max_conflict_bound = cfg.lanes,
                    .exact = a.scalar.constantValue() != null or cfg.lanes == 1,
                    .is_bottom = false,
                };
            }

            // Partition terms into warp-uniform `base_scalar` and lane-dependent `lane_delta[t]`.
            var base_sc = a.offset;
            for (a.activeTerms()) |t| {
                var is_lane_axis = false;
                for (lane_axes) |ax| if (ax.dim_id == t.dim_id) {
                    is_lane_axis = true;
                    break;
                };
                if (!is_lane_axis) {
                    const ds = resolveDimScalar(t.dim_id, bounds, dim_scalars) orelse {
                        return .{ .is_conflict_free = false, .max_conflict_bound = cfg.lanes, .exact = false, .is_bottom = true };
                    };
                    const term_sc = Scalar.transfer(.mul, Scalar.constant(t.stride), ds, Scalar.top);
                    base_sc = Scalar.transfer(.add, base_sc, term_sc, Scalar.top);
                    if (base_sc.isBottom()) {
                        return .{ .is_conflict_free = false, .max_conflict_bound = cfg.lanes, .exact = false, .is_bottom = true };
                    }
                }
            }

            var lane_delta: [256]u64 = @splat(0);
            for (0..cfg.lanes) |t| {
                var delta: u64 = 0;
                for (lane_axes) |ax| {
                    if (a.findStride(ax.dim_id)) |stride| {
                        const v: u64 = (@as(u64, @intCast(t)) / ax.divisor) % ax.extent;
                        delta = (delta +% (stride *% v)) & mask;
                    }
                }
                lane_delta[t] = delta;
            }

            // Determine exact periodicity `B_eff = 2^bank_bits` dividing `2^width`.
            const bw_bits: u6 = @intCast(@ctz(cfg.bank_width));
            const nb_bits: u6 = @intCast(@ctz(cfg.num_banks));
            const linear_bits: u16 = @as(u16, bw_bits) + @as(u16, nb_bits);
            const eff_mask: u64 = cfg.swizzle_mask & (cfg.num_banks - 1);
            const mask_bits: u16 = if (eff_mask == 0) 0 else @as(u16, 64) - @clz(eff_mask);
            const swizzle_top_bits: u16 = if (eff_mask == 0) 0 else @as(u16, cfg.swizzle_shift) + mask_bits;
            const bank_bits: u16 = @min(@max(linear_bits, swizzle_top_bits), @as(u16, width));
            const b_eff: u128 = @as(u128, 1) << @as(u7, @intCast(bank_bits));
            const b_mask: u64 = @intCast(b_eff - 1);

            const es = base_sc.effectiveStride();
            if (es.is_bottom) {
                return .{ .is_conflict_free = false, .max_conflict_bound = cfg.lanes, .exact = false, .is_bottom = true };
            }
            // Exact word-coarsening: when every lane delta is a multiple of `bank_width` and
            // swizzle bits are >= `bw_bits`, low `bw_bits` of `base_addr` cannot produce a carry
            // into bank/swizzle bits, so stepping by `max(step, bank_width)` is mathematically identical
            // whenever `base_sc` allows unconstrained low bits (i.e., `step < bank_width` and no low-bit clash).
            var all_bw_aligned = (eff_mask == 0 or cfg.swizzle_shift >= bw_bits) and bank_bits < width;
            if (all_bw_aligned) {
                for (0..cfg.lanes) |t| if ((lane_delta[t] & (cfg.bank_width - 1)) != 0) {
                    all_bw_aligned = false;
                    break;
                };
            }
            const raw_step: u128 = if (es.modulus == 0) b_eff else gcdU128(es.modulus, b_eff);
            const coarsen = all_bw_aligned and raw_step < cfg.bank_width and @as(u128, cfg.bank_width) <= b_eff;
            const step: u128 = if (coarsen) cfg.bank_width else raw_step;
            const raw_start: u128 = if (es.modulus == 0) (@as(u128, es.residue) % b_eff) else (@as(u128, es.residue) % raw_step);
            const start_r: u128 = if (coarsen) (raw_start & ~@as(u128, cfg.bank_width - 1)) else raw_start;
            const num_candidates: u128 = b_eff / step;

            // Sound fail-closed fallback if the swizzle bit-window is abnormally huge.
            if (num_candidates > 4096) {
                return .{
                    .is_conflict_free = cfg.lanes == 1,
                    .max_conflict_bound = cfg.lanes,
                    .exact = false,
                    .is_bottom = false,
                };
            }

            var max_deg: u32 = 0;
            var any_feasible = false;
            var counts: [256]u32 = undefined;
            const coarsen_mask: u64 = if (coarsen) (b_mask & ~@as(u64, cfg.bank_width - 1)) else b_mask;
            const ones_m = base_sc.facts.bits.ones & coarsen_mask;
            const zeros_m = base_sc.facts.bits.zeros & coarsen_mask;

            var j: u128 = 0;
            while (j < num_candidates) : (j += 1) {
                const r: u64 = @intCast(start_r + j * step);
                if ((r & ones_m) != ones_m or (r & zeros_m) != 0) continue;
                if (bank_bits == width and !base_sc.contains(r)) continue;
                any_feasible = true;

                @memset(counts[0..cfg.num_banks], 0);
                var deg: u32 = 0;
                for (0..cfg.lanes) |t| {
                    const a_mod: u64 = @intCast((@as(u128, r) + @as(u128, lane_delta[t])) & b_mask);
                    const word = a_mod >> bw_bits;
                    const xor_part = if (eff_mask == 0) @as(u64, 0) else ((a_mod >> cfg.swizzle_shift) & eff_mask);
                    const bank: usize = @intCast((word ^ xor_part) & (cfg.num_banks - 1));
                    counts[bank] += 1;
                    if (counts[bank] > deg) deg = counts[bank];
                }
                if (deg > max_deg) max_deg = deg;
                if (max_deg == cfg.lanes) break;
            }

            if (!any_feasible) {
                return .{ .is_conflict_free = false, .max_conflict_bound = cfg.lanes, .exact = false, .is_bottom = true };
            }
            return .{
                .is_conflict_free = max_deg == 1,
                .max_conflict_bound = max_deg,
                .exact = true,
                .is_bottom = false,
            };
        }

        pub fn proveSmemBankConflictFreeFacts(
            a_: Self,
            lane_axes: []const LaneAxis,
            bounds: []const DimBound,
            dim_scalars: []const DimScalar,
            cfg: SmemBankConfig,
        ) bool {
            return analyzeSmemBankConflictsFacts(a_, lane_axes, bounds, dim_scalars, cfg).is_conflict_free;
        }
    };
}

pub const TensorLayout64 = TensorLayout(64);

/// Generic E-Graph multi-dimensional affine tensor layout analysis (`width` defaults to 64
/// via `TensorLayoutAnalysis`).
///
/// Adapter interface (identical to G38 `RelationalAffineAnalysis`):
/// - `pub fn op(node: *const Language) Op`
/// - `pub fn constantValue(node: *const Language) u64`
/// - optional `pub fn inputFacts(node: *const Language) ModularStrideRange(width)`
///   (or `mod64.ModularStrideRange64` when `width == 64` via `inputModularFacts`)
pub fn TensorLayoutAnalysisWidth(comptime width: u7, comptime Language: type, comptime Adapter: type) type {
    const Domain = TensorLayout(width);
    const Scalar = Domain.ScalarType;
    return struct {
        pub const Data = Domain;
        pub const ScalarType = Scalar;

        /// Resolves `id`'s multi-dimensional affine fact through live union-find roots and
        /// strictly decreasing canonical term chains (`max(next_terms) < dim_id`),
        /// guaranteeing zero stale IDs and finite termination on cyclic E-Graphs.
        pub fn canonicalize(graph: anytype, id: Id) Data {
            const canon = graph.find(id);
            const raw = graph.classData(canon).*;
            if (raw.isBottom()) return Data.bottom;

            var cur = raw.reduce();
            if (cur.isBottom()) return Data.bottom;

            if (!cur.hasAffine()) {
                if (cur.scalar.constantValue() == null) {
                    return Data.selfRoot(canon, cur.scalar);
                }
                return cur;
            }

            // Re-canonicalize existing term `dim_id`s through live union-find.
            var terms_buf: [MAX_TERMS]AffineTerm = @splat(.{});
            for (cur.activeTerms(), 0..) |t, i| {
                terms_buf[i] = .{ .dim_id = graph.find(t.dim_id), .stride = t.stride };
            }
            cur = Data.fromTermsOffset(terms_buf[0..cur.num_terms], cur.offset, cur.scalar);
            if (cur.isBottom() or !cur.hasAffine()) {
                if (!cur.isBottom() and cur.scalar.constantValue() == null) return Data.selfRoot(canon, cur.scalar);
                return cur;
            }

            // Transitive substitution along strictly smaller `dim_id`s (Dershowitz-Manna well-founded!).
            var steps: usize = 0;
            while (steps < 64 and cur.hasAffine()) : (steps += 1) {
                var substituted = false;
                var idx: usize = 0;
                while (idx < cur.num_terms) : (idx += 1) {
                    const t = cur.terms[idx];
                    if (t.dim_id == canon) continue;
                    const bd = graph.classData(t.dim_id).*;
                    if (bd.isBottom()) return Data.bottom;

                    // Case 1: Term resolved to a concrete constant -> fold directly into `offset`!
                    if (bd.scalar.constantValue()) |cv| {
                        var next_terms: [MAX_TERMS]AffineTerm = @splat(.{});
                        var w: usize = 0;
                        for (cur.activeTerms(), 0..) |ot, oi| {
                            if (oi == idx) continue;
                            next_terms[w] = ot;
                            w += 1;
                        }
                        const delta = Scalar.constant((t.stride *% cv) & Domain.mask);
                        const noff = Scalar.transfer(.add, cur.offset, delta, Scalar.top);
                        cur = Data.fromTermsOffset(next_terms[0..w], noff, cur.scalar);
                        substituted = true;
                        break;
                    }

                    // Case 2: Term resolves to affine terms ALL strictly smaller than `t.dim_id`!
                    if (bd.hasAffine()) {
                        var all_smaller = true;
                        var sub_terms: [MAX_TERMS]AffineTerm = @splat(.{});
                        for (bd.activeTerms(), 0..) |bt, bi| {
                            const fb = graph.find(bt.dim_id);
                            if (fb.raw() >= t.dim_id.raw()) {
                                all_smaller = false;
                                break;
                            }
                            sub_terms[bi] = .{ .dim_id = fb, .stride = (t.stride *% bt.stride) & Domain.mask };
                        }
                        if (!all_smaller) continue;

                        // Merge remaining terms of `cur` with `sub_terms`.
                        var rem_terms: [MAX_TERMS]AffineTerm = @splat(.{});
                        var rlen: usize = 0;
                        for (cur.activeTerms(), 0..) |ot, oi| {
                            if (oi == idx) continue;
                            rem_terms[rlen] = ot;
                            rlen += 1;
                        }
                        var combined: [2 * MAX_TERMS]AffineTerm = undefined;
                        // Sort `sub_terms` via temporary `fromTermsOffset` reduction first.
                        var sub_count: u8 = bd.num_terms;
                        var sub_copy = sub_terms;
                        Data.sortAndCompactTerms(&sub_copy, &sub_count);
                        const clen = Data.combineAffineTerms(rem_terms[0..rlen], sub_copy[0..sub_count], false, &combined);
                        if (clen <= MAX_TERMS) {
                            const shifted = Scalar.transfer(.mul, Scalar.constant(t.stride), bd.offset, Scalar.top);
                            const noff = Scalar.transfer(.add, cur.offset, shifted, Scalar.top);
                            cur = Data.fromTermsOffset(combined[0..clen], noff, cur.scalar);
                            substituted = true;
                            break;
                        }
                    }
                }
                if (!substituted) break;
            }

            if (cur.isBottom()) return Data.bottom;
            if (!cur.hasAffine() and cur.scalar.constantValue() == null) {
                return Data.selfRoot(canon, cur.scalar);
            }
            return cur;
        }

        fn readInputFacts(n: *const Language) Scalar {
            if (comptime @hasDecl(Adapter, "inputFacts")) {
                const raw = Adapter.inputFacts(n);
                if (comptime @TypeOf(raw) == Scalar) return raw.reduce();
                if (comptime width == 64 and @TypeOf(raw) == mod64.ModularStrideRange64) {
                    return Scalar.fromModularStrideRange64(raw);
                }
            }
            if (comptime width == 64 and @hasDecl(Adapter, "inputModularFacts")) {
                return Scalar.fromModularStrideRange64(Adapter.inputModularFacts(n));
            }
            return Scalar.top;
        }

        fn evalNode(graph: anytype, n: *const Language) Data {
            const op = Adapter.op(n);
            const kids = n.children();
            if (op == .unknown) return Data.fromScalar(readInputFacts(n));
            const arity: usize = switch (op) {
                .constant => 0,
                .neg, .bit_not => 1,
                .select => 3,
                else => 2,
            };
            if (kids.len != arity) return Data.top;
            if (op == .constant) return Data.constant(Adapter.constantValue(n));
            const a = canonicalize(graph, kids[0]);
            const b = if (arity >= 2) canonicalize(graph, kids[1]) else Data.top;
            const c = if (arity == 3) canonicalize(graph, kids[2]) else Data.top;
            return Data.transfer(op, a, b, c);
        }

        pub fn make(graph: anytype, n: *const Language) Data {
            return evalNode(graph, n);
        }

        pub fn merge(a: *Data, b: Data) DidMerge {
            return Data.mergeBoundedInto(a, b);
        }

        /// Assigns canonical self-root `[(canon, 1)] + 0` to non-constant base-free classes
        /// and canonicalizes term `dim_id`s downward through live union-find roots while
        /// detecting self-referential contradictions.
        pub fn modify(graph: anytype, id: Id) void {
            const canon = graph.find(id);
            const d = graph.classDataMut(canon);
            if (d.isBottom()) return;

            if (!d.hasAffine()) {
                if (d.scalar.constantValue() == null) {
                    d.* = Data.selfRoot(canon, d.scalar);
                }
                return;
            }

            // Re-canonicalize term IDs through union-find.
            var terms_buf: [MAX_TERMS]AffineTerm = @splat(.{});
            var has_self = false;
            var self_stride: u64 = 0;
            for (d.activeTerms(), 0..) |t, i| {
                const f = graph.find(t.dim_id);
                terms_buf[i] = .{ .dim_id = f, .stride = t.stride };
                if (f == canon) {
                    has_self = true;
                    self_stride = (self_stride +% t.stride) & Domain.mask;
                }
            }
            const next = Data.fromTermsOffset(terms_buf[0..d.num_terms], d.offset, d.scalar);
            if (next.isBottom()) {
                d.* = Data.bottom;
                return;
            }
            if (!next.hasAffine()) {
                d.* = if (next.scalar.constantValue() == null) Data.selfRoot(canon, next.scalar) else next;
                return;
            }
            if (has_self) {
                if (next.num_terms == 1 and next.terms[0].dim_id == canon) {
                    // Self-referential equation `v == s * v + offset (mod 2^W)`.
                    const unit = [1]AffineTerm{.{ .dim_id = canon, .stride = 1 & Domain.mask }};
                    if (Data.sameDimsStrideContradiction(&unit, Scalar.constant(0), next.activeTerms(), next.offset)) {
                        d.* = Data.bottom;
                        return;
                    }
                }
                d.* = Data.selfRoot(canon, next.scalar);
                return;
            }
            d.* = next;
        }

        fn canonicalizeBounds(graph: anytype, bounds: []const DimBound, out: []DimBound) usize {
            var len: usize = 0;
            for (bounds) |b| {
                if (len >= out.len) break;
                out[len] = .{ .dim_id = graph.find(b.dim_id), .min = b.min, .extent = b.extent };
                len += 1;
            }
            return len;
        }

        fn collectDimScalars(
            graph: anytype,
            d1: Data,
            d2: Data,
            bounds: []const DimBound,
            axes: []const LaneAxis,
            out: *[32]Domain.DimScalar,
        ) usize {
            var len: usize = 0;
            const addDim = struct {
                fn push(g: anytype, arr: *[32]Domain.DimScalar, cur_len: *usize, raw_id: Id) void {
                    if (raw_id == Id.invalid or cur_len.* >= arr.len) return;
                    const cid = g.find(raw_id);
                    for (arr[0..cur_len.*]) |e| if (e.dim_id == cid) return;
                    arr[cur_len.*] = .{ .dim_id = cid, .scalar = g.classData(cid).scalar };
                    cur_len.* += 1;
                }
            }.push;
            if (d1.hasAffine()) for (d1.activeTerms()) |t| addDim(graph, out, &len, t.dim_id);
            if (d2.hasAffine()) for (d2.activeTerms()) |t| addDim(graph, out, &len, t.dim_id);
            for (bounds) |b| addDim(graph, out, &len, b.dim_id);
            for (axes) |ax| addDim(graph, out, &len, ax.dim_id);
            return len;
        }

        /// Queries wrapping-sound ND relative difference `(e1 - e2) mod 2^width` in `graph`
        /// (with multi-term algebraic cancellation and 1-level e-class node scan).
        pub fn relativeDiff(graph: anytype, e1: Id, e2: Id, bounds: []const DimBound) ?Scalar {
            const c1 = graph.find(e1);
            const c2 = graph.find(e2);
            const d1 = canonicalize(graph, c1);
            const d2 = canonicalize(graph, c2);
            if (d1.isBottom() or d2.isBottom()) return null;

            var b_buf: [16]DimBound = undefined;
            if (bounds.len > b_buf.len) return null;
            const blen = canonicalizeBounds(graph, bounds, &b_buf);
            var ds_buf: [32]Domain.DimScalar = undefined;
            const dslen = collectDimScalars(graph, d1, d2, b_buf[0..blen], &.{}, &ds_buf);
            if (!Domain.validateAllBounds(b_buf[0..blen], ds_buf[0..dslen])) return null;

            if (c1 == c2) return Scalar.constant(0);

            const evalDiff = struct {
                fn run(a: Data, b: Data, bs: []const DimBound, dss: []const Domain.DimScalar) ?Scalar {
                    const sa = Domain.evalAffineScalar(a, bs, dss) orelse return null;
                    const sb = Domain.evalAffineScalar(b, bs, dss) orelse return null;
                    var best = Scalar.transfer(.sub, sa, sb, Scalar.top);
                    if (a.hasAffine() and b.hasAffine()) {
                        var diff_terms: [2 * MAX_TERMS]AffineTerm = undefined;
                        const dl = Data.combineAffineTerms(a.activeTerms(), b.activeTerms(), true, &diff_terms);
                        var acc = Scalar.transfer(.sub, a.offset, b.offset, Scalar.top);
                        for (diff_terms[0..dl]) |t| {
                            const ds = Domain.resolveDimScalar(t.dim_id, bs, dss) orelse return null;
                            acc = Scalar.transfer(.add, acc, Scalar.transfer(.mul, Scalar.constant(t.stride), ds, Scalar.top), Scalar.top);
                        }
                        best = best.meet(acc);
                    }
                    if (best.isBottom()) return null;
                    return best;
                }
            }.run;

            var best = evalDiff(d1, d2, b_buf[0..blen], ds_buf[0..dslen]) orelse return null;

            // 1-level e-class scan to resolve reverse-order unions (`union_(a, b + 64)`).
            const cls1 = graph.getClass(c1);
            for (cls1.nodes.items) |*node| {
                const nd = evalNode(graph, node);
                if (nd.isBottom()) return null;
                var nds_buf: [32]Domain.DimScalar = undefined;
                const ndslen = collectDimScalars(graph, nd, d2, b_buf[0..blen], &.{}, &nds_buf);
                const alt = evalDiff(nd, d2, b_buf[0..blen], nds_buf[0..ndslen]) orelse return null;
                best = best.meet(alt);
                if (best.isBottom()) return null;
            }
            const cls2 = graph.getClass(c2);
            for (cls2.nodes.items) |*node| {
                const nd = evalNode(graph, node);
                if (nd.isBottom()) return null;
                var nds_buf: [32]Domain.DimScalar = undefined;
                const ndslen = collectDimScalars(graph, d1, nd, b_buf[0..blen], &.{}, &nds_buf);
                const alt = evalDiff(d1, nd, b_buf[0..blen], nds_buf[0..ndslen]) orelse return null;
                best = best.meet(alt);
                if (best.isBottom()) return null;
            }
            return best;
        }

        /// Proves two ND affine tensor accesses with bounded index ranges `[min_k, min_k + extent_k)`
        /// and element widths `(len1, len2)` are pairwise disjoint modulo `2^width`.
        pub fn proveSliceNoAliasWrappingSafe(
            graph: anytype,
            e1: Id,
            len1: u64,
            e2: Id,
            len2: u64,
            bounds: []const DimBound,
        ) bool {
            var b_buf: [16]DimBound = undefined;
            if (bounds.len > b_buf.len) return false;
            const blen = canonicalizeBounds(graph, bounds, &b_buf);

            const c1 = graph.find(e1);
            const c2 = graph.find(e2);
            const d1 = canonicalize(graph, c1);
            const d2 = canonicalize(graph, c2);
            if (d1.isBottom() or d2.isBottom()) return false;

            var ds_buf: [32]Domain.DimScalar = undefined;
            const dslen = collectDimScalars(graph, d1, d2, b_buf[0..blen], &.{}, &ds_buf);
            if (Domain.proveSliceNoAliasWrappingSafeFacts(d1, len1, d2, len2, b_buf[0..blen], ds_buf[0..dslen])) {
                return true;
            }

            // 1-level e-class scan for reverse-order unions (must verify no node is bottom first).
            const cls1 = graph.getClass(c1);
            for (cls1.nodes.items) |*node| {
                const nd = evalNode(graph, node);
                if (nd.isBottom()) return false;
                var nds_buf: [32]Domain.DimScalar = undefined;
                const ndslen = collectDimScalars(graph, nd, d2, b_buf[0..blen], &.{}, &nds_buf);
                if (Domain.proveSliceNoAliasWrappingSafeFacts(nd, len1, d2, len2, b_buf[0..blen], nds_buf[0..ndslen])) {
                    return true;
                }
            }
            const cls2 = graph.getClass(c2);
            for (cls2.nodes.items) |*node| {
                const nd = evalNode(graph, node);
                if (nd.isBottom()) return false;
                var nds_buf: [32]Domain.DimScalar = undefined;
                const ndslen = collectDimScalars(graph, d1, nd, b_buf[0..blen], &.{}, &nds_buf);
                if (Domain.proveSliceNoAliasWrappingSafeFacts(d1, len1, nd, len2, b_buf[0..blen], nds_buf[0..ndslen])) {
                    return true;
                }
            }
            return false;
        }

        /// Proves an ND affine access along `lane_dim_id` has exact stride `elem_bytes`,
        /// alignment `vec_bytes` (`16B` `LDG.E.128`, `128B` TMA) at `lane == 0`, and zero
        /// wrap across `lane in [0, vec_lanes)`.
        pub fn proveVectorContiguous(
            graph: anytype,
            access_id: Id,
            lane_dim_id: Id,
            elem_bytes: u64,
            vec_lanes: u64,
            vec_bytes: u64,
            bounds: []const DimBound,
        ) bool {
            var b_buf: [16]DimBound = undefined;
            if (bounds.len > b_buf.len) return false;
            const blen = canonicalizeBounds(graph, bounds, &b_buf);

            const d = canonicalize(graph, access_id);
            if (d.isBottom()) return false;
            const target_dim = graph.find(lane_dim_id);
            if (graph.classData(target_dim).isBottom()) return false;

            var ds_buf: [32]Domain.DimScalar = undefined;
            const dslen = collectDimScalars(graph, d, Data.top, b_buf[0..blen], &.{}, &ds_buf);
            return Domain.proveVectorContiguousFacts(d, target_dim, elem_bytes, vec_lanes, vec_bytes, b_buf[0..blen], ds_buf[0..dslen]);
        }

        /// Computes a strictly wrapping-sound upper bound on maximum SMEM bank conflicts across
        /// `lane in [0, cfg.lanes)` under linear or XOR-swizzled bank mapping (e.g. Blackwell
        /// `SWIZZLE_128B` / `SWIZZLE_64B` / `SWIZZLE_32B`).
        pub fn analyzeSmemBankConflicts(
            graph: anytype,
            access_id: Id,
            lane_axes: []const LaneAxis,
            bounds: []const DimBound,
            cfg: SmemBankConfig,
        ) SmemBankResult {
            const fail_closed = SmemBankResult{
                .is_conflict_free = false,
                .max_conflict_bound = cfg.lanes,
                .exact = false,
                .is_bottom = false,
            };
            var b_buf: [16]DimBound = undefined;
            if (bounds.len > b_buf.len) return fail_closed;
            const blen = canonicalizeBounds(graph, bounds, &b_buf);

            var ax_buf: [MAX_DIMS]LaneAxis = undefined;
            if (lane_axes.len > ax_buf.len) return fail_closed;
            for (lane_axes, 0..) |ax, i| {
                ax_buf[i] = .{ .dim_id = graph.find(ax.dim_id), .divisor = ax.divisor, .extent = ax.extent };
            }

            const d = canonicalize(graph, access_id);
            var ds_buf: [32]Domain.DimScalar = undefined;
            const dslen = collectDimScalars(graph, d, Data.top, b_buf[0..blen], ax_buf[0..lane_axes.len], &ds_buf);
            return Domain.analyzeSmemBankConflictsFacts(d, ax_buf[0..lane_axes.len], b_buf[0..blen], ds_buf[0..dslen], cfg);
        }

        /// Proves the 2D/ND shared-memory tile access is strictly bank-conflict-free (`conflict_degree == 1`).
        pub fn proveSmemBankConflictFree(
            graph: anytype,
            access_id: Id,
            lane_axes: []const LaneAxis,
            bounds: []const DimBound,
            cfg: SmemBankConfig,
        ) bool {
            return analyzeSmemBankConflicts(graph, access_id, lane_axes, bounds, cfg).is_conflict_free;
        }
    };
}

/// Public 64-bit multi-dimensional affine tensor layout E-Graph analysis.
pub fn TensorLayoutAnalysis(comptime Language: type, comptime Adapter: type) type {
    return TensorLayoutAnalysisWidth(64, Language, Adapter);
}
