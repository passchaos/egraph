//! G40 wrapping-sound 64-bit loop-carried dependence & producer-consumer ring-buffer
//! disjointness analysis for E-Graphs.
//!
//! Extends G38's `RelationalAffineAnalysis` (`src/relational_affine_analysis.zig`) and
//! G39's `TensorLayoutAnalysis` (`src/tensor_layout_analysis.zig`) with a zero-allocation,
//! finite-height E-Class analysis over multi-dimensional modular affine forms:
//!   `value == sum_{k=0}^{num_terms-1} stride_k * dim_k + offset (mod 2^W)`
//! (`MAX_DIMS = 4` loop/tensor dimensions + 1 symbolic base => `MAX_TERMS = 5`) coupled
//! with `ModularStride x KnownBits x IntRange` and union-find canonicalization.
//!
//! Strictly wrapping-sound modulo `2^W` queries (never assuming signed/unsigned no-wrap):
//! - `analyzeLoopCarriedDependence` / `proveLoopCarriedIndependent`: proves RAW/WAR/WAW
//!   loop-carried independence across iteration distances `d in [min_dist, max_dist]`
//!   (handling exact `i256` circular separation with zero-crossing interval splitting,
//!   power-of-two modular stride separation, wrapping induction variables, and
//!   non-wrapping bounding-interval disjointness while rejecting wrap-around traps).
//! - `analyzeRingBufferDisjointness` / `proveRingBufferDisjoint`: proves circular
//!   stage ring-buffer `(iter mod S)` producer-write vs consumer-read byte disjointness
//!   across active pipeline lags `lag in [min_lag, max_lag]` with independent producer/
//!   consumer inner-tile coordinates (catching off-by-one slot overflow, wrap-around,
//!   and `lag % S == 0` same-slot collisions).
//! - `proveUnrollByULegal`: certifies legal loop unroll-by-`U` without cross-unroll
//!   RAW/WAR/WAW hazards or wrap-around false aliasing.
//! - `proveLoopInterchangeLegal`: certifies legal 2D loop interchange `(outer, inner) -> (inner, outer)`
//!   by proving the absence of `(<, >)` interchange-preventing dependences modulo `2^W`.
//! - `proveLoopTilingLegal`: certifies legal 2D loop tiling by `(tile_outer, tile_inner)`
//!   by proving the absence of tile-reversing `(<, >)` dependences (`1 <= d_outer < tile_outer`,
//!   `d_inner >= 1`) modulo `2^W`.
//!
//! Finite lattice height & cyclic E-Graph convergence:
//! Delegates canonical representation, bounded widening (`<= MAX_TERMS`), union-find
//! canonicalization, and `mergeBoundedInto` directly to G39's proven well-founded
//! `TensorLayout(width)` lattice (`DidMerge.none` idempotence and guaranteed termination
//! on arbitrary cyclic E-Graphs).

const std = @import("std");
const kb = @import("known_bits_analysis.zig");
const mod64 = @import("modular_stride_analysis.zig");
const rel = @import("relational_affine_analysis.zig");
const tlay = @import("tensor_layout_analysis.zig");
const DidMerge = @import("analysis.zig").DidMerge;
const Id = @import("id.zig").Id;

pub const Op = tlay.Op;
pub const MAX_DIMS: usize = tlay.MAX_DIMS;
pub const MAX_TERMS: usize = tlay.MAX_TERMS;
pub const AffineTerm = tlay.AffineTerm;
pub const DimBound = tlay.DimBound;

pub const AccessKind = enum(u8) {
    read,
    write,
};

pub const DepKind = enum(u8) {
    /// Write in iteration `k` -> Read in iteration `k + d`.
    raw,
    /// Read in iteration `k` -> Write in iteration `k + d`.
    war,
    /// Write in iteration `k` -> Write in iteration `k + d`.
    waw,
    /// Read in iteration `k` -> Read in iteration `k + d` (always independent when valid).
    rar,

    pub fn fromKinds(first: AccessKind, second: AccessKind) DepKind {
        return switch (first) {
            .write => switch (second) {
                .read => .raw,
                .write => .waw,
            },
            .read => switch (second) {
                .write => .war,
                .read => .rar,
            },
        };
    }
};

/// Single loop induction variable specification:
/// Iteration `k in [0, trip_count)` evaluates `iter_dim` to `(min_iter +% k *% step) mod 2^W`.
pub const LoopSpec = struct {
    iter_dim: Id,
    min_iter: u64 = 0,
    trip_count: u64,
    step: u64 = 1,
};

/// Query for loop-carried dependence across iteration distances `d in [min_dist, max_dist]`.
pub const LoopDepQuery = struct {
    loop: LoopSpec,
    min_dist: u64 = 1,
    max_dist: u64,
};

/// Result of a loop-carried dependence check.
pub const LoopDepVerdict = struct {
    /// True ONLY when provably byte-disjoint modulo `2^W` for EVERY concrete valuation and
    /// EVERY valid pair `(k, k + d)` with `d in [min_dist, max_dist]` and `k + d < trip_count`.
    independent: bool = false,
    dep_kind: DepKind = .raw,
    /// Maximum distance `D` in `[0, min(max_dist, trip_count - 1)]` proven safe starting from `min_dist`
    /// (equals `min(max_dist, trip_count - 1)` when `independent == true` and `trip_count > 1`).
    proven_safe_up_to: u64 = 0,
    /// True when input facts or bounds are contradictory (`bottom`) or malformed (fails closed).
    is_bottom: bool = false,
};

/// Circular stage ring-buffer `(iter mod S)` producer-write vs consumer-read specification.
pub const RingBufferSpec = struct {
    /// Canonical E-Class ID of the slot variable `slot = iter mod num_stages` (`0 <= slot < num_stages`).
    slot_dim: Id,
    /// Number of circular ring-buffer stages `S >= 1` (e.g. `2` double-buffered, `3` triple-buffered).
    num_stages: u64,
    /// Active pipeline lag range `lag in [min_lag, max_lag]` (`min_lag <= max_lag`):
    /// producer writes `slot_p = k mod S`, consumer concurrently reads `slot_c = (k - lag) mod S`.
    min_lag: u64 = 1,
    max_lag: u64 = 1,
};

pub const RingBufferVerdict = struct {
    /// True ONLY when producer-write and consumer-read byte ranges are provably disjoint
    /// modulo `2^W` for EVERY `slot_p in 0..S-1`, EVERY `lag in [min_lag, max_lag]`,
    /// EVERY invariant valuation, and EVERY independent producer/consumer inner-tile coordinate.
    disjoint: bool = false,
    /// True if any tested `lag` collides onto the same circular slot (`lag % num_stages == 0`).
    has_same_slot_lag: bool = false,
    /// True when inputs/bounds are `bottom` or invalid (fails closed: `disjoint = false`).
    is_bottom: bool = false,
};

pub const LoopAccess = struct {
    addr: Id,
    kind: AccessKind,
    len: u64,
};

pub const LoopTransformVerdict = struct {
    /// True ONLY when the requested loop transformation is proven dependence-preserving modulo `2^W`.
    legal: bool = false,
    /// True when inputs/bounds/specs are `bottom` or invalid (fails closed: `legal = false`).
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

/// Width-generic wrapping-sound loop-carried dependence & circular ring-buffer analysis domain.
pub fn LoopDependence(comptime width: u7) type {
    if (width == 0 or width > 64) @compileError("word width must be 1..64");
    const Layout = tlay.TensorLayout(width);
    const Scalar = Layout.ScalarType;
    const BitsRange = kb.ReducedProduct(width);
    const Stride = rel.ModularStride(width);
    return struct {
        const Self = @This();
        pub const LayoutType = Layout;
        pub const ScalarType = Scalar;
        pub const DimScalar = Layout.DimScalar;
        pub const mask: u64 = Layout.mask;
        pub const period: u128 = Layout.period;
        pub const period_i256: i256 = Layout.period_i256;
        pub const sign_bit: u64 = Layout.sign_bit;

        pub const AccessFact = struct {
            fact: Self,
            kind: AccessKind,
            len: u64,
        };

        layout: Layout = Layout.top,

        pub const top: Self = .{ .layout = Layout.top };
        pub const bottom: Self = .{ .layout = Layout.bottom };

        pub fn constant(v: u64) Self {
            return .{ .layout = Layout.constant(v) };
        }

        pub fn fromScalar(s: Scalar) Self {
            return .{ .layout = Layout.fromScalar(s) };
        }

        pub fn selfRoot(id: Id, scalar_: Scalar) Self {
            return .{ .layout = Layout.selfRoot(id, scalar_) };
        }

        pub fn fromTermsOffset(raw_terms: []const AffineTerm, offset_: Scalar, scalar_: Scalar) Self {
            return .{ .layout = Layout.fromTermsOffset(raw_terms, offset_, scalar_) };
        }

        pub fn fromLayout(l: Layout) Self {
            return .{ .layout = l.reduce() };
        }

        pub fn isBottom(self: Self) bool {
            return self.layout.isBottom();
        }

        pub fn hasAffine(self: Self) bool {
            return self.layout.hasAffine();
        }

        pub fn activeTerms(self: *const Self) []const AffineTerm {
            return self.layout.activeTerms();
        }

        pub fn findStride(self: Self, dim_id: Id) ?u64 {
            return self.layout.findStride(dim_id);
        }

        pub fn reduce(self: Self) Self {
            return .{ .layout = self.layout.reduce() };
        }

        pub fn transfer(op: Op, a: Self, b: Self, c: Self) Self {
            return .{ .layout = Layout.transfer(op, a.layout, b.layout, c.layout) };
        }

        pub fn mergeBoundedInto(a: *Self, b: Self) DidMerge {
            return Layout.mergeBoundedInto(&a.layout, b.layout);
        }

        fn signedRepI256(v_: u64) i256 {
            const v = v_ & mask;
            if (v >= sign_bit) return @as(i256, v) - period_i256;
            return @as(i256, v);
        }

        fn scalarFromInterval(lo: u64, hi: u64) Scalar {
            if (lo == hi) return Scalar.constant(lo);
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

        fn scalarFromBound(b: DimBound) ?Scalar {
            if (b.dim_id == Id.invalid or b.extent == 0) return null;
            const end_wide: u128 = @as(u128, b.min) + @as(u128, b.extent);
            if (end_wide > period) return null;
            return scalarFromInterval(b.min, @intCast(end_wide - 1));
        }

        /// Exact sound `Scalar` for `iter_k = (min_iter + k * step) mod 2^W` over `k in [0, count - 1]`.
        /// Returns `null` if the loop spec is malformed (`iter_dim == invalid`, `trip_count == 0`,
        /// `step == 0`, `min_iter >= 2^W`, `step >= 2^W`, or `trip_count > 2^W`).
        fn validateLoopSpec(loop: LoopSpec) bool {
            if (loop.iter_dim == Id.invalid) return false;
            if (loop.trip_count == 0 or @as(u128, loop.trip_count) > period) return false;
            if (loop.step == 0 or @as(u128, loop.step) >= period) return false;
            if (@as(u128, loop.min_iter) >= period) return false;
            return true;
        }

        fn scalarForLoopIter(loop: LoopSpec, k_lo: u64, k_hi: u64) Scalar {
            const count_minus_1: u128 = @as(u128, k_hi - k_lo);
            const start_wide: u128 = (@as(u128, loop.min_iter) + @as(u128, k_lo) * @as(u128, loop.step)) % period;
            const start_u64: u64 = @intCast(start_wide);
            if (count_minus_1 == 0) return Scalar.constant(start_u64);

            const span_wide: u128 = count_minus_1 * @as(u128, loop.step);
            const end_wide: u128 = start_wide + span_wide;
            const step_g: u128 = gcdU128(loop.step, period);
            const st: Stride = if (step_g > 1 and step_g < period)
                .{ .modulus = @intCast(step_g), .residue = @intCast(start_wide % step_g) }
            else
                Stride.top;

            if (end_wide < period) {
                var sc = scalarFromInterval(start_u64, @intCast(end_wide));
                if (loop.step > 1 and @as(u128, loop.step) < period) {
                    sc.stride = .{ .modulus = loop.step, .residue = start_u64 % loop.step };
                } else {
                    sc.stride = st;
                }
                return sc.reduce();
            }
            // Induction variable wraps modulo `2^W`: range is full `[0, 2^W - 1]`, preserving power-of-two stride!
            var sc = Scalar.top;
            sc.stride = st;
            return sc.reduce();
        }

        /// Strict superset check verifying `Q ⊆ γ(s)` across ALL 3 abstract components
        /// (`IntRange`, `KnownBits`, and `ModularStride`) for the universally quantified modular
        /// domain `Q = { (q_min + k * q_step) mod 2^W | 0 <= k < q_count }`.
        /// Fails closed (`false`) if `s` is `bottom`, `Q` is malformed, or ANY component of `s`
        /// excludes any concrete point in `Q`.
        pub fn scalarContainsQuantifiedDomain(s: Scalar, q_min: u64, q_step: u64, q_count: u64) bool {
            if (q_count == 0 or @as(u128, q_count) > period) return false;
            if (@as(u128, q_min) >= period or @as(u128, q_step) >= period) return false;
            const red = s.reduce();
            if (red.isBottom()) return false;

            if (q_count == 1 or q_step == 0) {
                return red.contains(q_min);
            }
            if (q_count == 2) {
                const v1: u64 = @intCast((@as(u128, q_min) + @as(u128, q_step)) % period);
                return red.contains(q_min) and red.contains(v1);
            }

            const st = red.effectiveStride();
            if (st.is_bottom or st.modulus == 0) return false;

            const span_wide: u128 = @as(u128, q_count - 1) * @as(u128, q_step);
            const end_wide: u128 = @as(u128, q_min) + span_wide;

            if (end_wide < period) {
                // Non-wrapping progression `Q ⊆ [q_min, q_max]`.
                const q_max: u64 = @intCast(end_wide);
                // 1. IntRange (unsigned + signed).
                if (red.facts.range.umin > q_min or red.facts.range.umax < q_max) return false;
                const q_smin: i64 = if ((q_min < sign_bit) == (q_max < sign_bit))
                    BitsRange.signed(q_min)
                else blk: {
                    const k_neg: u128 = (@as(u128, sign_bit) - @as(u128, q_min) + @as(u128, q_step) - 1) / @as(u128, q_step);
                    const neg_lo: u64 = @intCast(@as(u128, q_min) + k_neg * @as(u128, q_step));
                    break :blk BitsRange.signed(neg_lo);
                };
                const q_smax: i64 = if ((q_min < sign_bit) == (q_max < sign_bit))
                    BitsRange.signed(q_max)
                else blk: {
                    const k_pos: u128 = (@as(u128, sign_bit - 1) - @as(u128, q_min)) / @as(u128, q_step);
                    const pos_hi: u64 = @intCast(@as(u128, q_min) + k_pos * @as(u128, q_step));
                    break :blk BitsRange.signed(pos_hi);
                };
                if (red.facts.range.smin > q_smin or red.facts.range.smax < q_smax) return false;

                // 2. KnownBits: only bits strictly above `msb(q_min ^ q_max)` or strictly below
                //    `ctz(q_step)` are invariant across `Q`; no other bit may be forced.
                const diff: u64 = q_min ^ q_max;
                const vary_bits: u7 = @intCast(64 - @clz(diff));
                const vary_mask: u64 = if (vary_bits >= 64) std.math.maxInt(u64) else (@as(u64, 1) << @as(u6, @intCast(vary_bits))) - 1;
                const high_fixed_mask: u64 = (~vary_mask) & mask;
                const tz: u7 = @intCast(@ctz(q_step));
                const low_fixed_mask: u64 = if (tz >= 64) std.math.maxInt(u64) else ((@as(u64, 1) << @as(u6, @intCast(tz))) - 1) & mask;
                const fixed_mask: u64 = high_fixed_mask | low_fixed_mask;
                const q_ones: u64 = q_min & fixed_mask;
                const q_zeros: u64 = (~q_min) & fixed_mask;
                if (((red.facts.bits.ones & mask) & ~q_ones) != 0) return false;
                if (((red.facts.bits.zeros & mask) & ~q_zeros) != 0) return false;

                // 3. ModularStride: must be trivial (`modulus == 1`) or divide `q_step` with `q_min % m == residue`.
                if (st.modulus > 1) {
                    if ((q_step % st.modulus) != 0 or (q_min % st.modulus) != st.residue) return false;
                }
                return true;
            }

            // Wrapping progression (`end_wide >= period`): covers congruence class
            // `G = { v in [0, 2^W) | v === q_min (mod 2^ctz(q_step)) }`.
            const tz: u7 = @intCast(@ctz(q_step));
            const g: u128 = @as(u128, 1) << @as(u7, tz);
            const r: u128 = @as(u128, q_min) % g;
            // 1. IntRange covering `G` (unsigned + signed).
            const g_umin: u64 = @intCast(r);
            const g_umax: u64 = @intCast(period - g + r);
            const g_smin: i64 = BitsRange.signed(@intCast(@as(u128, sign_bit) + r));
            const g_smax: i64 = BitsRange.signed(@intCast(@as(u128, sign_bit) - g + r));
            if (red.facts.range.umin > g_umin or red.facts.range.umax < g_umax) return false;
            if (red.facts.range.smin > g_smin or red.facts.range.smax < g_smax) return false;

            // 2. KnownBits: only low bits `< tz` remain fixed across wrapping mod `2^W`.
            const low_fixed_mask: u64 = if (tz >= 64) std.math.maxInt(u64) else ((@as(u64, 1) << @as(u6, @intCast(tz))) - 1) & mask;
            const q_ones: u64 = q_min & low_fixed_mask;
            const q_zeros: u64 = (~q_min) & low_fixed_mask;
            if (((red.facts.bits.ones & mask) & ~q_ones) != 0) return false;
            if (((red.facts.bits.zeros & mask) & ~q_zeros) != 0) return false;

            // 3. ModularStride: wrapping subtracts `2^W`, so `modulus` must divide BOTH `2^W` and `q_step`.
            if (st.modulus > 1) {
                if ((period % st.modulus) != 0 or (q_step % st.modulus) != 0 or (q_min % st.modulus) != st.residue) return false;
            }
            return true;
        }

        fn checkSingleSeedAffineLayout(l: Layout, seed_id: Id, q_min: u64, q_step: u64, q_count: u64) bool {
            if (l.isBottom()) return false;
            if (!l.hasAffine() or l.num_terms != 1) return true;
            const term = l.terms[0];
            if (term.dim_id != seed_id) return true;
            const off_c = l.offset.constantValue() orelse return true;
            const qm: u64 = @intCast((@as(u128, term.stride) * @as(u128, q_min) + @as(u128, off_c)) % period);
            const qst: u64 = @intCast((@as(u128, term.stride) * @as(u128, q_step)) % period);
            return scalarContainsQuantifiedDomain(l.scalar, qm, qst, q_count);
        }

        fn layoutHasAnyDim(l: Layout, dims: []const Id) bool {
            if (!l.hasAffine()) return false;
            for (l.activeTerms()) |t| {
                if (std.mem.indexOfScalar(Id, dims, t.dim_id) != null) return true;
            }
            return false;
        }

        const DimTable = struct {
            items: [32]DimScalar = undefined,
            len: usize = 0,

            fn lookup(self: *const @This(), dim_id: Id) Scalar {
                for (self.items[0..self.len]) |it| {
                    if (it.dim_id == dim_id) return it.scalar;
                }
                return Scalar.top;
            }

            fn set(self: *@This(), dim_id: Id, s: Scalar) bool {
                const red = s.reduce();
                if (red.isBottom()) return false;
                for (self.items[0..self.len]) |*it| {
                    if (it.dim_id == dim_id) {
                        it.scalar = red;
                        return true;
                    }
                }
                if (self.len >= self.items.len) return false;
                self.items[self.len] = .{ .dim_id = dim_id, .scalar = red };
                self.len += 1;
                return true;
            }

            fn insertOrMeet(self: *@This(), dim_id: Id, s: Scalar) bool {
                const red = s.reduce();
                if (red.isBottom()) return false;
                for (self.items[0..self.len]) |*it| {
                    if (it.dim_id == dim_id) {
                        it.scalar = it.scalar.meet(red);
                        return !it.scalar.isBottom();
                    }
                }
                if (self.len >= self.items.len) return false;
                self.items[self.len] = .{ .dim_id = dim_id, .scalar = red };
                self.len += 1;
                return true;
            }

            fn build(bounds: []const DimBound, dim_scalars: []const DimScalar) ?@This() {
                var tbl = @This(){};
                for (dim_scalars) |ds| {
                    if (ds.dim_id == Id.invalid) return null;
                    if (!tbl.insertOrMeet(ds.dim_id, ds.scalar)) return null;
                }
                for (bounds) |b| {
                    const bs = scalarFromBound(b) orelse return null;
                    if (!tbl.insertOrMeet(b.dim_id, bs)) return null;
                }
                return tbl;
            }
        };

        fn evalLayoutScalar(l: Layout, tbl: *const DimTable, trust_layout_scalar: bool) ?Scalar {
            if (l.isBottom()) return null;
            if (!l.hasAffine()) return l.scalar;
            for (l.activeTerms()) |t| {
                if ((t.stride & 1) != 0 and std.meta.eql(tbl.lookup(t.dim_id), Scalar.top)) {
                    return if (trust_layout_scalar) l.scalar else Scalar.top;
                }
            }
            var acc = l.offset;
            for (l.activeTerms()) |t| {
                const ds = tbl.lookup(t.dim_id);
                const term_sc = Scalar.transfer(.mul, Scalar.constant(t.stride), ds, Scalar.top);
                acc = Scalar.transfer(.add, acc, term_sc, Scalar.top);
                if (acc.isBottom()) return null;
            }
            if (trust_layout_scalar) {
                const sc = l.scalar.meet(acc);
                return if (sc.isBottom()) null else sc;
            }
            return acc;
        }

        fn checkCircularInterval(total_lo: i256, total_hi: i256, len_a: u64, len_b: u64) bool {
            if (total_hi < total_lo) return false;
            if (total_hi - total_lo >= period_i256) return false;
            const q = @divFloor(total_lo, period_i256);
            const r_lo = total_lo - q * period_i256;
            const r_hi = total_hi - q * period_i256;
            return r_lo >= @as(i256, len_a) and r_hi + @as(i256, len_b) <= period_i256;
        }

        fn checkPow2Mod(pow2_mod: u128, mod_res: u128, len_a: u64, len_b: u64) bool {
            if (pow2_mod <= 1) return false;
            const r = mod_res % pow2_mod;
            return r >= @as(u128, len_a) and r + @as(u128, len_b) <= pow2_mod;
        }

        pub fn sortAndCompactTerms(terms: *[MAX_TERMS]AffineTerm, count: *u8) void {
            const len: usize = count.*;
            var i: usize = 1;
            while (i < len) : (i += 1) {
                const key = terms[i];
                var j: usize = i;
                while (j > 0 and terms[j - 1].dim_id.raw() > key.dim_id.raw()) : (j -= 1) {
                    terms[j] = terms[j - 1];
                }
                terms[j] = key;
            }
            var write: usize = 0;
            for (0..len) |k| {
                const cur = terms[k];
                const s = cur.stride & mask;
                if (cur.dim_id == Id.invalid or s == 0) continue;
                if (write > 0 and terms[write - 1].dim_id == cur.dim_id) {
                    terms[write - 1].stride = (terms[write - 1].stride +% s) & mask;
                    if (terms[write - 1].stride == 0) write -= 1;
                } else {
                    terms[write] = .{ .dim_id = cur.dim_id, .stride = s };
                    write += 1;
                }
            }
            for (write..MAX_TERMS) |k| terms[k] = .{};
            count.* = @intCast(write);
        }

        pub fn sameDimsStrideContradiction(a_terms: []const AffineTerm, o1: Scalar, b_terms: []const AffineTerm, o2: Scalar) bool {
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

        pub fn combineAffineTerms(
            a_terms: []const AffineTerm,
            b_terms: []const AffineTerm,
            negate_b: bool,
            out: *[2 * MAX_TERMS]AffineTerm,
        ) usize {
            var len: usize = 0;
            for (a_terms) |t| {
                out[len] = t;
                len += 1;
            }
            for (b_terms) |tb| {
                const sb: u64 = if (negate_b) (0 -% tb.stride) & mask else tb.stride;
                if (sb == 0) continue;
                var found = false;
                for (out[0..len]) |*e| {
                    if (e.dim_id == tb.dim_id) {
                        e.stride = (e.stride +% sb) & mask;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    out[len] = .{ .dim_id = tb.dim_id, .stride = sb };
                    len += 1;
                }
            }
            var write: usize = 0;
            for (out[0..len]) |e| {
                if (e.stride != 0) {
                    out[write] = e;
                    write += 1;
                }
            }
            return write;
        }

        fn boundingIntervalsDisjoint(sc1: Scalar, len1: u64, sc2: Scalar, len2: u64) bool {
            const u1_min: u128 = sc1.facts.range.umin;
            const u1_max: u128 = sc1.facts.range.umax;
            const u2_min: u128 = sc2.facts.range.umin;
            const u2_max: u128 = sc2.facts.range.umax;
            if (u1_max + len1 <= u2_min and u2_max + len2 <= period + u1_min) return true;
            if (u2_max + len2 <= u1_min and u1_max + len1 <= period + u2_min) return true;
            const d_nr = Scalar.transfer(.sub, sc2, sc1, Scalar.top);
            if (!d_nr.isBottom()) {
                const es = d_nr.effectiveStride();
                if (!es.is_bottom) {
                    const m_pow2: u128 = if (es.modulus == 0) period else gcdU128(es.modulus, period);
                    if (checkPow2Mod(m_pow2, es.residue, len1, len2)) return true;
                }
            }
            return false;
        }

        inline fn accumulateTermBoundsAndMod(
            stride: u64,
            ds: Scalar,
            other_lo: *i256,
            other_hi: *i256,
            pow2_mod: *u128,
            mod_res: *u128,
        ) void {
            const sv = signedRepI256(stride);
            const lo_k: i256 = ds.facts.range.umin;
            const hi_k: i256 = ds.facts.range.umax;
            if (sv >= 0) {
                other_lo.* += sv * lo_k;
                other_hi.* += sv * hi_k;
            } else {
                other_lo.* += sv * hi_k;
                other_hi.* += sv * lo_k;
            }
            if (pow2_mod.* > 1) {
                const des = ds.effectiveStride();
                if (des.is_bottom) {
                    pow2_mod.* = 1;
                } else {
                    const term_m: u128 = if (des.modulus == 0) period else gcdU128(@as(u128, stride) * @as(u128, des.modulus), period);
                    pow2_mod.* = gcdU128(pow2_mod.*, term_m);
                    const tr: u128 = (@as(u128, stride) * @as(u128, des.residue)) % period;
                    mod_res.* = (mod_res.* + tr) % pow2_mod.*;
                }
            }
        }

        /// Checks whether `B(k + d)` (len `len_b`) and `A(k)` (len `len_a`) are provably byte-disjoint
        /// modulo `2^W` for EVERY `d in [d_lo, d_hi]` and `k in [0, trip_count - 1 - d]`!
        /// Any dimension listed in `varying_dims` (e.g., non-affine E-Classes that transitively depend
        /// on `loop.iter_dim`) is NEVER cancelled across iterations and is bounded independently for A and B.
        fn proveLoopRangeDisjointCore(
            a: Layout,
            len_a: u64,
            b: Layout,
            len_b: u64,
            loop: LoopSpec,
            d_lo: u64,
            d_hi: u64,
            varying_dims: []const Id,
            base_tbl: *const DimTable,
        ) bool {
            if (d_lo > d_hi) return true;
            // Tightest sound iter scalar for `k` when `k + d < trip_count` (so `k <= trip_count - 1 - d_lo`).
            const k_max_a: u64 = loop.trip_count - 1 - d_lo;
            const sc_iter_a = scalarForLoopIter(loop, 0, k_max_a);
            const sc_iter_b = scalarForLoopIter(loop, d_lo, loop.trip_count - 1);

            var tbl_a = base_tbl.*;
            if (!tbl_a.set(loop.iter_dim, sc_iter_a)) return false;
            var tbl_b = base_tbl.*;
            if (!tbl_b.set(loop.iter_dim, sc_iter_b)) return false;

            const trust_a = !a.hasAffine() or (a.findStride(loop.iter_dim) == null and !layoutHasAnyDim(a, varying_dims));
            const trust_b = !b.hasAffine() or (b.findStride(loop.iter_dim) == null and !layoutHasAnyDim(b, varying_dims));

            var sc_a_opt: ?Scalar = null;
            var sc_b_opt: ?Scalar = null;
            if (!std.meta.eql(a.scalar, Scalar.top)) {
                sc_a_opt = evalLayoutScalar(a, &tbl_a, trust_a) orelse return false;
            }
            if (!std.meta.eql(b.scalar, Scalar.top)) {
                sc_b_opt = evalLayoutScalar(b, &tbl_b, trust_b) orelse return false;
            }
            if (sc_a_opt != null and sc_b_opt != null) {
                if (boundingIntervalsDisjoint(sc_a_opt.?, len_a, sc_b_opt.?, len_b)) return true;
            }
            if (!a.hasAffine() or !b.hasAffine()) {
                const sa = sc_a_opt orelse (evalLayoutScalar(a, &tbl_a, trust_a) orelse return false);
                const sb = sc_b_opt orelse (evalLayoutScalar(b, &tbl_b, trust_b) orelse return false);
                return boundingIntervalsDisjoint(sa, len_a, sb, len_b);
            }

            // 2. Relational modular difference:
            //    B(iter_k + d*step) - A(iter_k)
            //    == (s_B - s_A) * iter_k + (s_B * step) * d
            //       + sum_{inv} (s_{B,m} - s_{A,m}) * dim_m
            //       + sum_{var} (s_{B,v} * dim_{v,B} - s_{A,v} * dim_{v,A})
            //       + (off_B - off_A) (mod 2^W)
            var diff_terms: [2 * MAX_TERMS]AffineTerm = undefined;
            const dlen = combineAffineTerms(b.activeTerms(), a.activeTerms(), true, &diff_terms);
            const diff_off = Scalar.transfer(.sub, b.offset, a.offset, Scalar.top);
            if (diff_off.isBottom()) return false;

            const s_b_iter: u64 = b.findStride(loop.iter_dim) orelse 0;
            const d_coeff_u64: u64 = (s_b_iter *% loop.step) & mask;
            const d_coeff_signed: i256 = signedRepI256(d_coeff_u64);
            const d_coeff_unsigned: i256 = @as(i256, d_coeff_u64);

            // Accumulate all terms OTHER than the `d` shift term.
            var other_lo: i256 = 0;
            var other_hi: i256 = 0;
            const off_es = diff_off.effectiveStride();
            var pow2_mod: u128 = if (off_es.is_bottom) 1 else if (off_es.modulus == 0) period else gcdU128(off_es.modulus, period);
            var mod_res: u128 = if (off_es.is_bottom) 0 else @as(u128, off_es.residue) % pow2_mod;

            // 2a. Loop-invariant terms (and `iter_dim` residual `(s_B - s_A) * iter_k`).
            for (diff_terms[0..dlen]) |t| {
                if (t.dim_id != loop.iter_dim and std.mem.indexOfScalar(Id, varying_dims, t.dim_id) != null) continue;
                accumulateTermBoundsAndMod(t.stride, tbl_a.lookup(t.dim_id), &other_lo, &other_hi, &pow2_mod, &mod_res);
            }
            // 2b. Loop-varying opaque/non-affine terms: NEVER cancel between A(k) and B(k + d)!
            for (b.activeTerms()) |t| {
                if (t.dim_id == loop.iter_dim or std.mem.indexOfScalar(Id, varying_dims, t.dim_id) == null) continue;
                accumulateTermBoundsAndMod(t.stride, tbl_b.lookup(t.dim_id), &other_lo, &other_hi, &pow2_mod, &mod_res);
            }
            for (a.activeTerms()) |t| {
                if (t.dim_id == loop.iter_dim or std.mem.indexOfScalar(Id, varying_dims, t.dim_id) == null) continue;
                const neg_s: u64 = (0 -% t.stride) & mask;
                accumulateTermBoundsAndMod(neg_s, tbl_a.lookup(t.dim_id), &other_lo, &other_hi, &pow2_mod, &mod_res);
            }

            // Test circular interval with BOTH signed and unsigned representatives for `d_coeff`
            // and BOTH unsigned and signed ranges for `diff_off`!
            const d_reps = [2]i256{ d_coeff_signed, d_coeff_unsigned };
            const off_lo_reps = [2]i256{ @as(i256, diff_off.facts.range.umin), @as(i256, diff_off.facts.range.smin) };
            const off_hi_reps = [2]i256{ @as(i256, diff_off.facts.range.umax), @as(i256, diff_off.facts.range.smax) };

            for (d_reps) |dc| {
                const dl: i256 = if (dc >= 0) dc * @as(i256, d_lo) else dc * @as(i256, d_hi);
                const dh: i256 = if (dc >= 0) dc * @as(i256, d_hi) else dc * @as(i256, d_lo);
                for (0..2) |oi| {
                    if (checkCircularInterval(off_lo_reps[oi] + other_lo + dl, off_hi_reps[oi] + other_hi + dh, len_a, len_b)) {
                        return true;
                    }
                }
            }

            // Power-of-two modular separation across `d in [d_lo, d_hi]`.
            if (pow2_mod > 1) {
                var pm = pow2_mod;
                var mr = mod_res;
                if (d_lo == d_hi) {
                    const tr: u128 = (@as(u128, d_coeff_u64) * @as(u128, d_lo)) % period;
                    mr = (mr + tr) % pm;
                } else {
                    const dm: u128 = gcdU128(d_coeff_u64, period);
                    pm = gcdU128(pm, dm);
                    mr = mr % pm;
                }
                if (checkPow2Mod(pm, mr, len_a, len_b)) return true;
            }

            // Fallback non-wrapping bounding-interval disjointness when scalar was top (distinct bounded bases).
            if (sc_a_opt == null or sc_b_opt == null) {
                const sa = sc_a_opt orelse (evalLayoutScalar(a, &tbl_a, trust_a) orelse return false);
                const sb = sc_b_opt orelse (evalLayoutScalar(b, &tbl_b, trust_b) orelse return false);
                if (boundingIntervalsDisjoint(sa, len_a, sb, len_b)) return true;
            }
            return false;
        }

        /// Soundly proves disjointness over `d in [d_lo, d_hi]` with exact O(1) zero-crossing
        /// partition (handling stencils like `Write(4*i + 8)` vs `Read(4*i)` where `d=1` gives `-4`
        /// and `d >= 3` gives `>= +4`, and small ranges `<= 8` per-distance!).
        fn proveLoopRangeDisjoint(
            a: Layout,
            len_a: u64,
            b: Layout,
            len_b: u64,
            loop: LoopSpec,
            d_lo: u64,
            d_hi: u64,
            varying_dims: []const Id,
            base_tbl: *const DimTable,
        ) bool {
            if (d_lo > d_hi) return true;
            if (proveLoopRangeDisjointCore(a, len_a, b, len_b, loop, d_lo, d_hi, varying_dims, base_tbl)) return true;
            if (d_lo == d_hi) return false;

            // Small distance range: exact per-distance verification.
            if (d_hi - d_lo <= 8) {
                var d: u64 = d_lo;
                while (true) : (d += 1) {
                    if (!proveLoopRangeDisjointCore(a, len_a, b, len_b, loop, d, d, varying_dims, base_tbl)) return false;
                    if (d == d_hi) break;
                }
                return true;
            }

            // Large distance range: compute exact zero-crossing split point of `dc * d + off_mid == 0`.
            if (a.hasAffine() and b.hasAffine()) {
                const s_b_iter: u64 = b.findStride(loop.iter_dim) orelse 0;
                const d_coeff_u64: u64 = (s_b_iter *% loop.step) & mask;
                const dc: i256 = signedRepI256(d_coeff_u64);
                const diff_off = Scalar.transfer(.sub, b.offset, a.offset, Scalar.top);
                if (dc != 0 and !diff_off.isBottom()) {
                    const off_s: i256 = @divTrunc(@as(i256, diff_off.facts.range.smin) + @as(i256, diff_off.facts.range.smax), 2);
                    const cut_i: i256 = @divFloor(-off_s, dc);
                    if (cut_i >= @as(i256, d_lo) and cut_i < @as(i256, d_hi)) {
                        const cut: u64 = @intCast(cut_i);
                        const ok_lo = proveLoopRangeDisjointCore(a, len_a, b, len_b, loop, d_lo, cut, varying_dims, base_tbl);
                        const ok_hi = ok_lo and proveLoopRangeDisjointCore(a, len_a, b, len_b, loop, cut + 1, d_hi, varying_dims, base_tbl);
                        if (ok_hi) return true;
                        // Also try splitting out `cut` and `cut + 1` individually.
                        if (cut > d_lo and cut + 1 < d_hi) {
                            if (proveLoopRangeDisjointCore(a, len_a, b, len_b, loop, d_lo, cut - 1, varying_dims, base_tbl) and
                                proveLoopRangeDisjointCore(a, len_a, b, len_b, loop, cut, cut, varying_dims, base_tbl) and
                                proveLoopRangeDisjointCore(a, len_a, b, len_b, loop, cut + 1, d_hi, varying_dims, base_tbl))
                            {
                                return true;
                            }
                        }
                    }
                }
            }
            return false;
        }

        /// Wrapping-sound loop-carried dependence analysis between `first` (at iteration `k`)
        /// and `second` (at iteration `k + d`) for all `d in [query.min_dist, query.max_dist]`.
        /// Standalone `*Facts` wrapper: assumes all dims other than `query.loop.iter_dim` are
        /// loop-invariant symbolic coordinates unless explicitly passed via
        /// `analyzeLoopCarriedDependenceFactsWithVarying`.
        pub fn analyzeLoopCarriedDependenceFacts(
            first_: Self,
            first_kind: AccessKind,
            len_first: u64,
            second_: Self,
            second_kind: AccessKind,
            len_second: u64,
            query: LoopDepQuery,
            bounds: []const DimBound,
            dim_scalars: []const DimScalar,
        ) LoopDepVerdict {
            return analyzeLoopCarriedDependenceFactsWithVarying(
                first_,
                first_kind,
                len_first,
                second_,
                second_kind,
                len_second,
                query,
                bounds,
                dim_scalars,
                &.{},
            );
        }

        /// Wrapping-sound loop-carried dependence analysis with explicit `varying_dims`
        /// (opaque/non-affine terms that may vary with `query.loop.iter_dim` and must NEVER cancel).
        pub fn analyzeLoopCarriedDependenceFactsWithVarying(
            first_: Self,
            first_kind: AccessKind,
            len_first: u64,
            second_: Self,
            second_kind: AccessKind,
            len_second: u64,
            query: LoopDepQuery,
            bounds: []const DimBound,
            dim_scalars: []const DimScalar,
            varying_dims: []const Id,
        ) LoopDepVerdict {
            const dk = DepKind.fromKinds(first_kind, second_kind);
            const a = first_.layout.reduce();
            const b = second_.layout.reduce();
            if (a.isBottom() or b.isBottom()) {
                return .{ .independent = false, .dep_kind = dk, .proven_safe_up_to = 0, .is_bottom = true };
            }
            if (!validateLoopSpec(query.loop)) {
                return .{ .independent = false, .dep_kind = dk, .proven_safe_up_to = 0, .is_bottom = true };
            }
            if (query.min_dist == 0 or query.max_dist < query.min_dist) {
                return .{ .independent = false, .dep_kind = dk, .proven_safe_up_to = 0, .is_bottom = true };
            }
            const base_tbl = DimTable.build(bounds, dim_scalars) orelse {
                return .{ .independent = false, .dep_kind = dk, .proven_safe_up_to = 0, .is_bottom = true };
            };
            // Universally quantified `iter_dim` must NEVER be narrowed by caller `bounds` or `dim_scalars`!
            if (!scalarContainsQuantifiedDomain(base_tbl.lookup(query.loop.iter_dim), query.loop.min_iter, query.loop.step, query.loop.trip_count)) {
                return .{ .independent = false, .dep_kind = dk, .proven_safe_up_to = 0, .is_bottom = true };
            }
            if (!checkSingleSeedAffineLayout(a, query.loop.iter_dim, query.loop.min_iter, query.loop.step, query.loop.trip_count) or
                !checkSingleSeedAffineLayout(b, query.loop.iter_dim, query.loop.min_iter, query.loop.step, query.loop.trip_count))
            {
                return .{ .independent = false, .dep_kind = dk, .proven_safe_up_to = 0, .is_bottom = true };
            }
            // Verify full loop iteration domain is consistent with `a`/`b` (detect contradictions without narrowing).
            var full_tbl = base_tbl;
            if (!full_tbl.set(query.loop.iter_dim, scalarForLoopIter(query.loop, 0, query.loop.trip_count - 1))) {
                return .{ .independent = false, .dep_kind = dk, .proven_safe_up_to = 0, .is_bottom = true };
            }
            if ((!std.meta.eql(a.scalar, Scalar.top) and evalLayoutScalar(a, &full_tbl, true) == null) or
                (!std.meta.eql(b.scalar, Scalar.top) and evalLayoutScalar(b, &full_tbl, true) == null))
            {
                return .{ .independent = false, .dep_kind = dk, .proven_safe_up_to = 0, .is_bottom = true };
            }

            // Read-after-read is always independent once all facts and bounds are validated non-bottom.
            if (dk == .rar) {
                const eff = @min(query.max_dist, query.loop.trip_count - 1);
                return .{ .independent = true, .dep_kind = .rar, .proven_safe_up_to = eff, .is_bottom = false };
            }

            // No valid `(k, k + d)` pair exists within `[0, trip_count)` when `min_dist >= trip_count`.
            if (query.min_dist >= query.loop.trip_count) {
                return .{ .independent = true, .dep_kind = dk, .proven_safe_up_to = query.loop.trip_count - 1, .is_bottom = false };
            }

            const eff_max: u64 = @min(query.max_dist, query.loop.trip_count - 1);

            if (len_first == 0 or len_second == 0) {
                return .{ .independent = true, .dep_kind = dk, .proven_safe_up_to = eff_max, .is_bottom = false };
            }
            if (@as(u128, len_first) + @as(u128, len_second) > period) {
                return .{ .independent = false, .dep_kind = dk, .proven_safe_up_to = 0, .is_bottom = false };
            }

            if (proveLoopRangeDisjoint(a, len_first, b, len_second, query.loop, query.min_dist, eff_max, varying_dims, &base_tbl)) {
                return .{
                    .independent = true,
                    .dep_kind = dk,
                    .proven_safe_up_to = eff_max,
                    .is_bottom = false,
                };
            }

            // Partial safe prefix probe (binary search up to `eff_max` when `min_dist == 1`).
            var safe_up_to: u64 = 0;
            if (query.min_dist == 1 and proveLoopRangeDisjoint(a, len_first, b, len_second, query.loop, 1, 1, varying_dims, &base_tbl)) {
                var lo: u64 = 1;
                var hi: u64 = eff_max;
                while (lo < hi) {
                    const mid: u64 = lo + (hi - lo + 1) / 2;
                    if (proveLoopRangeDisjoint(a, len_first, b, len_second, query.loop, 1, mid, varying_dims, &base_tbl)) {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                safe_up_to = lo;
            }
            return .{
                .independent = false,
                .dep_kind = dk,
                .proven_safe_up_to = safe_up_to,
                .is_bottom = false,
            };
        }

        pub fn proveLoopCarriedIndependentFacts(
            first: Self,
            first_kind: AccessKind,
            len_first: u64,
            second: Self,
            second_kind: AccessKind,
            len_second: u64,
            query: LoopDepQuery,
            bounds: []const DimBound,
            dim_scalars: []const DimScalar,
        ) bool {
            return analyzeLoopCarriedDependenceFacts(
                first,
                first_kind,
                len_first,
                second,
                second_kind,
                len_second,
                query,
                bounds,
                dim_scalars,
            ).independent;
        }

        /// Checks circular ring-buffer disjointness for a single `(slot_p, slot_c)` pair or
        /// constant `delta_slot = slot_c - slot_p`, where `tile_bounds` dims vary INDEPENDENTLY
        /// between producer and consumer while all other dims are shared loop invariants!
        fn proveRingBufferDeltaDisjoint(
            prod: Layout,
            len_prod: u64,
            cons: Layout,
            len_cons: u64,
            slot_dim: Id,
            slot_p_lo: u64,
            slot_p_hi: u64,
            delta_slot: i256,
            indep_ids: []const Id,
            base_tbl: *const DimTable,
        ) bool {
            if (slot_p_lo > slot_p_hi) return true;
            const slot_c_lo: u64 = @intCast(@as(i256, slot_p_lo) + delta_slot);
            const slot_c_hi: u64 = @intCast(@as(i256, slot_p_hi) + delta_slot);

            var tbl_p = base_tbl.*;
            if (!tbl_p.set(slot_dim, scalarFromInterval(slot_p_lo, slot_p_hi))) return false;
            var tbl_c = base_tbl.*;
            if (!tbl_c.set(slot_dim, scalarFromInterval(slot_c_lo, slot_c_hi))) return false;

            const trust_p = !prod.hasAffine() or (prod.findStride(slot_dim) == null and !layoutHasAnyDim(prod, indep_ids));
            const trust_c = !cons.hasAffine() or (cons.findStride(slot_dim) == null and !layoutHasAnyDim(cons, indep_ids));

            var sc_p_opt: ?Scalar = null;
            var sc_c_opt: ?Scalar = null;
            if (!std.meta.eql(prod.scalar, Scalar.top)) {
                sc_p_opt = evalLayoutScalar(prod, &tbl_p, trust_p) orelse return false;
            }
            if (!std.meta.eql(cons.scalar, Scalar.top)) {
                sc_c_opt = evalLayoutScalar(cons, &tbl_c, trust_c) orelse return false;
            }
            if (sc_p_opt != null and sc_c_opt != null) {
                if (boundingIntervalsDisjoint(sc_p_opt.?, len_prod, sc_c_opt.?, len_cons)) return true;
            }
            if (!prod.hasAffine() or !cons.hasAffine()) {
                const sp = sc_p_opt orelse (evalLayoutScalar(prod, &tbl_p, trust_p) orelse return false);
                const sc = sc_c_opt orelse (evalLayoutScalar(cons, &tbl_c, trust_c) orelse return false);
                return boundingIntervalsDisjoint(sp, len_prod, sc, len_cons);
            }

            const diff_off = Scalar.transfer(.sub, cons.offset, prod.offset, Scalar.top);
            if (diff_off.isBottom()) return false;

            const s_p_slot: u64 = prod.findStride(slot_dim) orelse 0;
            const s_c_slot: u64 = cons.findStride(slot_dim) orelse 0;
            const ds_slot_u64: u64 = (s_c_slot -% s_p_slot) & mask;

            // Accumulate shared invariant terms (cancel matching strides) and independent tile terms (NEVER cancel!).
            var sum_lo: i256 = 0;
            var sum_hi: i256 = 0;
            const off_es = diff_off.effectiveStride();
            var pow2_mod: u128 = if (off_es.is_bottom) 1 else if (off_es.modulus == 0) period else gcdU128(off_es.modulus, period);
            var mod_res: u128 = if (off_es.is_bottom) 0 else @as(u128, off_es.residue) % pow2_mod;

            // 1. `(s_c_slot - s_p_slot) * slot_p`
            if (ds_slot_u64 != 0) {
                const sv = signedRepI256(ds_slot_u64);
                const lo_s: i256 = slot_p_lo;
                const hi_s: i256 = slot_p_hi;
                if (sv >= 0) {
                    sum_lo += sv * lo_s;
                    sum_hi += sv * hi_s;
                } else {
                    sum_lo += sv * hi_s;
                    sum_hi += sv * lo_s;
                }
                if (pow2_mod > 1) {
                    const des = scalarFromInterval(slot_p_lo, slot_p_hi).effectiveStride();
                    const tm: u128 = if (des.modulus == 0) period else gcdU128(@as(u128, ds_slot_u64) * @as(u128, des.modulus), period);
                    pow2_mod = gcdU128(pow2_mod, tm);
                    const tr: u128 = (@as(u128, ds_slot_u64) * @as(u128, des.residue)) % period;
                    mod_res = (mod_res + tr) % pow2_mod;
                }
            }

            // 2. Shared non-slot, non-independent terms: `(s_c - s_p) * dim`
            var shared_diff: [2 * MAX_TERMS]AffineTerm = undefined;
            const sdlen = combineAffineTerms(cons.activeTerms(), prod.activeTerms(), true, &shared_diff);
            for (shared_diff[0..sdlen]) |t| {
                if (t.dim_id == slot_dim) continue;
                if (std.mem.indexOfScalar(Id, indep_ids, t.dim_id) != null) continue;
                const ds = base_tbl.lookup(t.dim_id);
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
                        const tm: u128 = if (des.modulus == 0) period else gcdU128(@as(u128, t.stride) * @as(u128, des.modulus), period);
                        pow2_mod = gcdU128(pow2_mod, tm);
                        const tr: u128 = (@as(u128, t.stride) * @as(u128, des.residue)) % period;
                        mod_res = (mod_res + tr) % pow2_mod;
                    }
                }
            }

            // 3. Independent inner-tile terms: `s_c * dim_c - s_p * dim_p` (NEVER cancel!)
            for (cons.activeTerms()) |t| {
                if (t.dim_id == slot_dim) continue;
                if (std.mem.indexOfScalar(Id, indep_ids, t.dim_id) == null) continue;
                const ds = base_tbl.lookup(t.dim_id);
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
                        const tm: u128 = if (des.modulus == 0) period else gcdU128(@as(u128, t.stride) * @as(u128, des.modulus), period);
                        pow2_mod = gcdU128(pow2_mod, tm);
                        const tr: u128 = (@as(u128, t.stride) * @as(u128, des.residue)) % period;
                        mod_res = (mod_res + tr) % pow2_mod;
                    }
                }
            }
            for (prod.activeTerms()) |t| {
                if (t.dim_id == slot_dim) continue;
                if (std.mem.indexOfScalar(Id, indep_ids, t.dim_id) == null) continue;
                const neg_s: u64 = (0 -% t.stride) & mask;
                const ds = base_tbl.lookup(t.dim_id);
                const sv = signedRepI256(neg_s);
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
                        const tm: u128 = if (des.modulus == 0) period else gcdU128(@as(u128, neg_s) * @as(u128, des.modulus), period);
                        pow2_mod = gcdU128(pow2_mod, tm);
                        const tr: u128 = (@as(u128, neg_s) * @as(u128, des.residue)) % period;
                        mod_res = (mod_res + tr) % pow2_mod;
                    }
                }
            }

            // 4. Add constant slot shift `s_c_slot * delta_slot` (testing both signed and unsigned reps of `s_c_slot`).
            const sc_reps = [2]i256{ signedRepI256(s_c_slot), @as(i256, s_c_slot) };
            const off_lo_reps = [2]i256{ @as(i256, diff_off.facts.range.umin), @as(i256, diff_off.facts.range.smin) };
            const off_hi_reps = [2]i256{ @as(i256, diff_off.facts.range.umax), @as(i256, diff_off.facts.range.smax) };
            for (sc_reps) |sc_rep| {
                const shift_val = sc_rep * delta_slot;
                for (0..2) |oi| {
                    if (checkCircularInterval(off_lo_reps[oi] + sum_lo + shift_val, off_hi_reps[oi] + sum_hi + shift_val, len_prod, len_cons)) {
                        return true;
                    }
                }
            }

            if (pow2_mod > 1) {
                const shift_mod_i: i256 = @mod(@as(i256, s_c_slot) * delta_slot, period_i256);
                const shift_mod_u: u128 = @intCast(shift_mod_i);
                const mr = (mod_res + shift_mod_u) % pow2_mod;
                if (checkPow2Mod(pow2_mod, mr, len_prod, len_cons)) return true;
            }
            if (sc_p_opt == null or sc_c_opt == null) {
                const sp = sc_p_opt orelse (evalLayoutScalar(prod, &tbl_p, trust_p) orelse return false);
                const sc = sc_c_opt orelse (evalLayoutScalar(cons, &tbl_c, trust_c) orelse return false);
                if (boundingIntervalsDisjoint(sp, len_prod, sc, len_cons)) return true;
            }
            return false;
        }

        /// Wrapping-sound circular ring-buffer `(iter mod S)` producer-write vs consumer-read
        /// byte-disjointness analysis (standalone `*Facts` wrapper; assumes non-`tile_bounds` dims
        /// other than `slot_dim` are loop/slot-invariant unless listed in `extra_varying`).
        pub fn analyzeRingBufferDisjointnessFacts(
            prod_: Self,
            len_prod: u64,
            cons_: Self,
            len_cons: u64,
            spec: RingBufferSpec,
            tile_bounds: []const DimBound,
            invariant_bounds: []const DimBound,
            dim_scalars: []const DimScalar,
        ) RingBufferVerdict {
            return analyzeRingBufferDisjointnessFactsWithVarying(
                prod_,
                len_prod,
                cons_,
                len_cons,
                spec,
                tile_bounds,
                invariant_bounds,
                dim_scalars,
                &.{},
            );
        }

        /// Wrapping-sound circular ring-buffer `(iter mod S)` producer-write vs consumer-read
        /// byte-disjointness analysis with explicit `extra_varying` non-affine/tainted dimensions
        /// that must NEVER be cancelled between producer and consumer.
        pub fn analyzeRingBufferDisjointnessFactsWithVarying(
            prod_: Self,
            len_prod: u64,
            cons_: Self,
            len_cons: u64,
            spec: RingBufferSpec,
            tile_bounds: []const DimBound,
            invariant_bounds: []const DimBound,
            dim_scalars: []const DimScalar,
            extra_varying: []const Id,
        ) RingBufferVerdict {
            const prod = prod_.layout.reduce();
            const cons = cons_.layout.reduce();
            if (prod.isBottom() or cons.isBottom()) {
                return .{ .disjoint = false, .is_bottom = true };
            }
            if (spec.slot_dim == Id.invalid or spec.num_stages == 0 or @as(u128, spec.num_stages) > period) {
                return .{ .disjoint = false, .is_bottom = true };
            }
            if (spec.max_lag < spec.min_lag) {
                return .{ .disjoint = false, .is_bottom = true };
            }

            // Build combined DimTable and collect independent tile + tainted varying dim IDs.
            var all_bounds: [32]DimBound = undefined;
            if (tile_bounds.len + invariant_bounds.len > all_bounds.len) {
                return .{ .disjoint = false, .is_bottom = true };
            }
            var blen: usize = 0;
            var indep_ids: [64]Id = undefined;
            var indep_len: usize = 0;
            for (tile_bounds) |tb| {
                if (tb.dim_id == spec.slot_dim) return .{ .disjoint = false, .is_bottom = true };
                // Reject duplicate `tile_bounds` on the same `dim_id`!
                if (std.mem.indexOfScalar(Id, indep_ids[0..indep_len], tb.dim_id) != null) {
                    return .{ .disjoint = false, .is_bottom = true };
                }
                if (indep_len >= indep_ids.len) return .{ .disjoint = false, .is_bottom = true };
                indep_ids[indep_len] = tb.dim_id;
                indep_len += 1;
                all_bounds[blen] = tb;
                blen += 1;
            }
            for (extra_varying) |vid| {
                if (vid == Id.invalid or vid == spec.slot_dim) continue;
                if (std.mem.indexOfScalar(Id, indep_ids[0..indep_len], vid) == null) {
                    if (indep_len >= indep_ids.len) return .{ .disjoint = false, .is_bottom = true };
                    indep_ids[indep_len] = vid;
                    indep_len += 1;
                }
            }
            for (invariant_bounds) |ib| {
                all_bounds[blen] = ib;
                blen += 1;
            }

            var base_tbl = DimTable.build(all_bounds[0..blen], dim_scalars) orelse {
                return .{ .disjoint = false, .is_bottom = true };
            };
            // Universally quantified `slot_dim` and every `tile_bounds` dim must NEVER be narrowed!
            if (!scalarContainsQuantifiedDomain(base_tbl.lookup(spec.slot_dim), 0, 1, spec.num_stages)) {
                return .{ .disjoint = false, .is_bottom = true };
            }
            if (!checkSingleSeedAffineLayout(prod, spec.slot_dim, 0, 1, spec.num_stages) or
                !checkSingleSeedAffineLayout(cons, spec.slot_dim, 0, 1, spec.num_stages))
            {
                return .{ .disjoint = false, .is_bottom = true };
            }
            for (tile_bounds) |tb| {
                if (!scalarContainsQuantifiedDomain(base_tbl.lookup(tb.dim_id), tb.min, 1, tb.extent)) {
                    return .{ .disjoint = false, .is_bottom = true };
                }
                if (!checkSingleSeedAffineLayout(prod, tb.dim_id, tb.min, 1, tb.extent) or
                    !checkSingleSeedAffineLayout(cons, tb.dim_id, tb.min, 1, tb.extent))
                {
                    return .{ .disjoint = false, .is_bottom = true };
                }
                const tbs = scalarFromBound(tb) orelse return .{ .disjoint = false, .is_bottom = true };
                if (!base_tbl.set(tb.dim_id, tbs)) return .{ .disjoint = false, .is_bottom = true };
            }
            // Verify full slot domain `[0, S-1]` is consistent with `prod`/`cons` (without narrowing).
            var slot_tbl = base_tbl;
            if (!slot_tbl.set(spec.slot_dim, scalarFromInterval(0, spec.num_stages - 1))) {
                return .{ .disjoint = false, .is_bottom = true };
            }
            if ((!std.meta.eql(prod.scalar, Scalar.top) and evalLayoutScalar(prod, &slot_tbl, true) == null) or
                (!std.meta.eql(cons.scalar, Scalar.top) and evalLayoutScalar(cons, &slot_tbl, true) == null))
            {
                return .{ .disjoint = false, .is_bottom = true };
            }

            // Determine if any `lag in [min_lag, max_lag]` hits `lag % S == 0`.
            const s = spec.num_stages;
            const same_slot = blk: {
                if (spec.min_lag == 0) break :blk true;
                const rem = spec.min_lag % s;
                if (rem == 0) break :blk true;
                const dist_to_mult: u64 = s - rem;
                break :blk (spec.max_lag - spec.min_lag) >= dist_to_mult;
            };

            if (len_prod == 0 or len_cons == 0) {
                return .{ .disjoint = true, .has_same_slot_lag = same_slot, .is_bottom = false };
            }
            if (@as(u128, len_prod) + @as(u128, len_cons) > period) {
                return .{ .disjoint = false, .has_same_slot_lag = same_slot, .is_bottom = false };
            }

            // Distinct residues `r = lag % S` spanned by `[min_lag, max_lag]`:
            // At most `min(S, max_lag - min_lag + 1)` distinct residues!
            const lag_span: u128 = @as(u128, spec.max_lag) - @as(u128, spec.min_lag) + 1;
            const distinct_r: u128 = @min(@as(u128, s), lag_span);
            if (distinct_r > 64) {
                // For very large `S` with wide lag range, check all nonzero `delta_slot` in `[-(S-1), -1]` and `[1, S-1]`
                // (plus `0` if `same_slot`).
                if (same_slot) {
                    if (!proveRingBufferDeltaDisjoint(prod, len_prod, cons, len_cons, spec.slot_dim, 0, s - 1, 0, indep_ids[0..indep_len], &base_tbl)) {
                        return .{ .disjoint = false, .has_same_slot_lag = true, .is_bottom = false };
                    }
                }
                // Check every non-zero residue would require `r in [1, S-1]`; check conservatively using range bounds:
                return .{ .disjoint = false, .has_same_slot_lag = same_slot, .is_bottom = false };
            }

            // Exact residue-by-residue proof:
            // For each residue `r = lag % S`:
            // - If `r == 0`: `slot_p in [0, S-1]`, `delta_slot = 0` (`slot_c == slot_p`).
            // - If `r > 0`:
            //   * Case 1: `slot_p in [r, S - 1]` -> `slot_c = slot_p - r` (`delta_slot = -r`)
            //   * Case 2: `slot_p in [0, r - 1]` -> `slot_c = slot_p + (S - r)` (`delta_slot = +(S - r)`)
            var idx: u128 = 0;
            while (idx < distinct_r) : (idx += 1) {
                const r: u64 = @intCast((@as(u128, spec.min_lag) + idx) % @as(u128, s));
                if (r == 0) {
                    if (!proveRingBufferDeltaDisjoint(prod, len_prod, cons, len_cons, spec.slot_dim, 0, s - 1, 0, indep_ids[0..indep_len], &base_tbl)) {
                        return .{ .disjoint = false, .has_same_slot_lag = same_slot, .is_bottom = false };
                    }
                } else {
                    const ok1 = proveRingBufferDeltaDisjoint(prod, len_prod, cons, len_cons, spec.slot_dim, r, s - 1, -@as(i256, r), indep_ids[0..indep_len], &base_tbl);
                    const ok2 = ok1 and proveRingBufferDeltaDisjoint(prod, len_prod, cons, len_cons, spec.slot_dim, 0, r - 1, @as(i256, s - r), indep_ids[0..indep_len], &base_tbl);
                    if (!ok2) {
                        return .{ .disjoint = false, .has_same_slot_lag = same_slot, .is_bottom = false };
                    }
                }
            }

            return .{ .disjoint = true, .has_same_slot_lag = same_slot, .is_bottom = false };
        }

        pub fn proveRingBufferDisjointFacts(
            prod: Self,
            len_prod: u64,
            cons: Self,
            len_cons: u64,
            spec: RingBufferSpec,
            tile_bounds: []const DimBound,
            invariant_bounds: []const DimBound,
            dim_scalars: []const DimScalar,
        ) bool {
            return analyzeRingBufferDisjointnessFacts(prod, len_prod, cons, len_cons, spec, tile_bounds, invariant_bounds, dim_scalars).disjoint;
        }

        /// Proves that unrolling `loop` by factor `unroll_factor >= 1` (parallelizing / reordering
        /// `U` consecutive iterations `{k, k+1, ..., k+U-1}`) introduces zero RAW/WAR/WAW
        /// cross-unroll hazards or wrap-around false aliasing modulo `2^W`.
        pub fn proveUnrollByULegalFacts(
            accesses: []const AccessFact,
            loop: LoopSpec,
            unroll_factor: u64,
            bounds: []const DimBound,
            dim_scalars: []const DimScalar,
        ) LoopTransformVerdict {
            return proveUnrollByULegalFactsWithVarying(accesses, loop, unroll_factor, bounds, dim_scalars, &.{});
        }

        pub fn proveUnrollByULegalFactsWithVarying(
            accesses: []const AccessFact,
            loop: LoopSpec,
            unroll_factor: u64,
            bounds: []const DimBound,
            dim_scalars: []const DimScalar,
            varying_dims: []const Id,
        ) LoopTransformVerdict {
            if (!validateLoopSpec(loop) or unroll_factor == 0 or @as(u128, unroll_factor) > period) {
                return .{ .legal = false, .is_bottom = true };
            }
            const base_tbl = DimTable.build(bounds, dim_scalars) orelse {
                return .{ .legal = false, .is_bottom = true };
            };
            if (!scalarContainsQuantifiedDomain(base_tbl.lookup(loop.iter_dim), loop.min_iter, loop.step, loop.trip_count)) {
                return .{ .legal = false, .is_bottom = true };
            }
            var full_tbl = base_tbl;
            if (!full_tbl.set(loop.iter_dim, scalarForLoopIter(loop, 0, loop.trip_count - 1))) {
                return .{ .legal = false, .is_bottom = true };
            }
            for (accesses) |acc| {
                const l = acc.fact.layout.reduce();
                if (l.isBottom() or
                    !checkSingleSeedAffineLayout(l, loop.iter_dim, loop.min_iter, loop.step, loop.trip_count) or
                    (!std.meta.eql(l.scalar, Scalar.top) and evalLayoutScalar(l, &full_tbl, true) == null))
                {
                    return .{ .legal = false, .is_bottom = true };
                }
            }
            if (unroll_factor == 1 or loop.trip_count <= 1) {
                return .{ .legal = true, .is_bottom = false };
            }
            const max_d: u64 = @min(unroll_factor - 1, loop.trip_count - 1);
            const q = LoopDepQuery{ .loop = loop, .min_dist = 1, .max_dist = max_d };
            for (accesses) |a| {
                for (accesses) |b| {
                    if (a.kind == .read and b.kind == .read) continue;
                    const v = analyzeLoopCarriedDependenceFactsWithVarying(
                        a.fact,
                        a.kind,
                        a.len,
                        b.fact,
                        b.kind,
                        b.len,
                        q,
                        bounds,
                        dim_scalars,
                        varying_dims,
                    );
                    if (v.is_bottom or !v.independent) {
                        return .{ .legal = false, .is_bottom = v.is_bottom };
                    }
                }
            }
            return .{ .legal = true, .is_bottom = false };
        }

        /// Checks absence of `(<, >)` dependence `A(i1, j1)` vs `B(i1 + d_i*step_i, j1 - d_j*step_j)`
        /// for all `d_i in [di_lo, di_hi]` and `d_j in [dj_lo, dj_hi]`.
        /// Any dim in `varying_dims` is NEVER cancelled between `A` and `B`.
        fn proveNoLtGtBoxCore(
            a: Layout,
            len_a: u64,
            b: Layout,
            len_b: u64,
            outer: LoopSpec,
            inner: LoopSpec,
            di_lo: u64,
            di_hi: u64,
            dj_lo: u64,
            dj_hi: u64,
            varying_dims: []const Id,
            base_tbl: *const DimTable,
        ) bool {
            if (di_lo > di_hi or dj_lo > dj_hi) return true;
            const sc_i1 = scalarForLoopIter(outer, 0, outer.trip_count - 1 - di_lo);
            const sc_i2 = scalarForLoopIter(outer, di_lo, outer.trip_count - 1);
            const sc_j1 = scalarForLoopIter(inner, dj_lo, inner.trip_count - 1);
            const sc_j2 = scalarForLoopIter(inner, 0, inner.trip_count - 1 - dj_lo);

            var tbl_a = base_tbl.*;
            if (!tbl_a.set(outer.iter_dim, sc_i1)) return false;
            if (!tbl_a.set(inner.iter_dim, sc_j1)) return false;
            var tbl_b = base_tbl.*;
            if (!tbl_b.set(outer.iter_dim, sc_i2)) return false;
            if (!tbl_b.set(inner.iter_dim, sc_j2)) return false;

            const trust_a = !a.hasAffine() or (a.findStride(outer.iter_dim) == null and a.findStride(inner.iter_dim) == null and !layoutHasAnyDim(a, varying_dims));
            const trust_b = !b.hasAffine() or (b.findStride(outer.iter_dim) == null and b.findStride(inner.iter_dim) == null and !layoutHasAnyDim(b, varying_dims));

            var sc_a_opt: ?Scalar = null;
            var sc_b_opt: ?Scalar = null;
            if (!std.meta.eql(a.scalar, Scalar.top)) {
                sc_a_opt = evalLayoutScalar(a, &tbl_a, trust_a) orelse return false;
            }
            if (!std.meta.eql(b.scalar, Scalar.top)) {
                sc_b_opt = evalLayoutScalar(b, &tbl_b, trust_b) orelse return false;
            }
            if (sc_a_opt != null and sc_b_opt != null) {
                if (boundingIntervalsDisjoint(sc_a_opt.?, len_a, sc_b_opt.?, len_b)) return true;
            }
            if (!a.hasAffine() or !b.hasAffine()) {
                const sa = sc_a_opt orelse (evalLayoutScalar(a, &tbl_a, trust_a) orelse return false);
                const sb = sc_b_opt orelse (evalLayoutScalar(b, &tbl_b, trust_b) orelse return false);
                return boundingIntervalsDisjoint(sa, len_a, sb, len_b);
            }

            // B(i1 + d_i*step_i, j1 - d_j*step_j) - A(i1, j1) (mod 2^W)
            var diff_terms: [2 * MAX_TERMS]AffineTerm = undefined;
            const dlen = combineAffineTerms(b.activeTerms(), a.activeTerms(), true, &diff_terms);
            const diff_off = Scalar.transfer(.sub, b.offset, a.offset, Scalar.top);
            if (diff_off.isBottom()) return false;

            const s_bi: u64 = b.findStride(outer.iter_dim) orelse 0;
            const s_bj: u64 = b.findStride(inner.iter_dim) orelse 0;
            const ci_u64: u64 = (s_bi *% outer.step) & mask;
            const cj_u64: u64 = (0 -% ((s_bj *% inner.step) & mask)) & mask;

            var other_lo: i256 = 0;
            var other_hi: i256 = 0;
            const off_es = diff_off.effectiveStride();
            var pow2_mod: u128 = if (off_es.is_bottom) 1 else if (off_es.modulus == 0) period else gcdU128(off_es.modulus, period);
            var mod_res: u128 = if (off_es.is_bottom) 0 else @as(u128, off_es.residue) % pow2_mod;

            // Invariant terms + `outer`/`inner` residuals `(s_B - s_A) * iter`.
            for (diff_terms[0..dlen]) |t| {
                if (t.dim_id != outer.iter_dim and t.dim_id != inner.iter_dim and
                    std.mem.indexOfScalar(Id, varying_dims, t.dim_id) != null)
                {
                    continue;
                }
                accumulateTermBoundsAndMod(t.stride, tbl_a.lookup(t.dim_id), &other_lo, &other_hi, &pow2_mod, &mod_res);
            }
            // Loop-varying opaque/non-affine terms: NEVER cancel between A and B!
            for (b.activeTerms()) |t| {
                if (t.dim_id == outer.iter_dim or t.dim_id == inner.iter_dim or
                    std.mem.indexOfScalar(Id, varying_dims, t.dim_id) == null)
                {
                    continue;
                }
                accumulateTermBoundsAndMod(t.stride, tbl_b.lookup(t.dim_id), &other_lo, &other_hi, &pow2_mod, &mod_res);
            }
            for (a.activeTerms()) |t| {
                if (t.dim_id == outer.iter_dim or t.dim_id == inner.iter_dim or
                    std.mem.indexOfScalar(Id, varying_dims, t.dim_id) == null)
                {
                    continue;
                }
                const neg_s: u64 = (0 -% t.stride) & mask;
                accumulateTermBoundsAndMod(neg_s, tbl_a.lookup(t.dim_id), &other_lo, &other_hi, &pow2_mod, &mod_res);
            }

            const ci_reps = [2]i256{ signedRepI256(ci_u64), @as(i256, ci_u64) };
            const cj_reps = [2]i256{ signedRepI256(cj_u64), @as(i256, cj_u64) };
            const off_lo_reps = [2]i256{ @as(i256, diff_off.facts.range.umin), @as(i256, diff_off.facts.range.smin) };
            const off_hi_reps = [2]i256{ @as(i256, diff_off.facts.range.umax), @as(i256, diff_off.facts.range.smax) };

            for (ci_reps) |ci| {
                const il: i256 = if (ci >= 0) ci * @as(i256, di_lo) else ci * @as(i256, di_hi);
                const ih: i256 = if (ci >= 0) ci * @as(i256, di_hi) else ci * @as(i256, di_lo);
                for (cj_reps) |cj| {
                    const jl: i256 = if (cj >= 0) cj * @as(i256, dj_lo) else cj * @as(i256, dj_hi);
                    const jh: i256 = if (cj >= 0) cj * @as(i256, dj_hi) else cj * @as(i256, dj_lo);
                    for (0..2) |oi| {
                        if (checkCircularInterval(off_lo_reps[oi] + other_lo + il + jl, off_hi_reps[oi] + other_hi + ih + jh, len_a, len_b)) {
                            return true;
                        }
                    }
                }
            }

            if (pow2_mod > 1) {
                var pm = pow2_mod;
                var mr = mod_res;
                if (di_lo == di_hi) {
                    mr = (mr + (@as(u128, ci_u64) * @as(u128, di_lo)) % period) % pm;
                } else {
                    pm = gcdU128(pm, gcdU128(ci_u64, period));
                    mr = mr % pm;
                }
                if (dj_lo == dj_hi) {
                    mr = (mr + (@as(u128, cj_u64) * @as(u128, dj_lo)) % period) % pm;
                } else {
                    pm = gcdU128(pm, gcdU128(cj_u64, period));
                    mr = mr % pm;
                }
                if (checkPow2Mod(pm, mr, len_a, len_b)) return true;
            }
            if (sc_a_opt == null or sc_b_opt == null) {
                const sa = sc_a_opt orelse (evalLayoutScalar(a, &tbl_a, trust_a) orelse return false);
                const sb = sc_b_opt orelse (evalLayoutScalar(b, &tbl_b, trust_b) orelse return false);
                if (boundingIntervalsDisjoint(sa, len_a, sb, len_b)) return true;
            }
            return false;
        }

        /// Proves absence of `(<, >)` dependence over `d_i in [1, max_di], d_j in [1, max_dj]`
        /// with exact O(1) zero-crossing splitting on `d_i` (essential for wavefront stencils like
        /// `A[i][j] = A[i-1][j] + A[i][j-1]`, where `d_i == 1` is negative and `d_i >= 2` is positive!).
        fn proveNoLtGtDependence(
            a: Layout,
            len_a: u64,
            b: Layout,
            len_b: u64,
            outer: LoopSpec,
            inner: LoopSpec,
            max_di: u64,
            max_dj: u64,
            varying_dims: []const Id,
            base_tbl: *const DimTable,
        ) bool {
            if (max_di == 0 or max_dj == 0) return true;
            if (len_a == 0 or len_b == 0) return true;
            if (@as(u128, len_a) + @as(u128, len_b) > period) return false;

            if (proveNoLtGtBoxCore(a, len_a, b, len_b, outer, inner, 1, max_di, 1, max_dj, varying_dims, base_tbl)) return true;

            // Split `d_i = 1` vs `d_i in [2, max_di]` (immediately resolves `A[i-1][j]` wavefronts!).
            if (max_di >= 2) {
                if (proveNoLtGtBoxCore(a, len_a, b, len_b, outer, inner, 1, 1, 1, max_dj, varying_dims, base_tbl) and
                    proveNoLtGtBoxCore(a, len_a, b, len_b, outer, inner, 2, max_di, 1, max_dj, varying_dims, base_tbl))
                {
                    return true;
                }
            }

            // General zero-crossing split on `d_i` for arbitrary constant stencil offset `A[i - k][j]`.
            if (a.hasAffine() and b.hasAffine() and max_di >= 2) {
                const s_bi: u64 = b.findStride(outer.iter_dim) orelse 0;
                const ci_u64: u64 = (s_bi *% outer.step) & mask;
                const ci: i256 = signedRepI256(ci_u64);
                const diff_off = Scalar.transfer(.sub, b.offset, a.offset, Scalar.top);
                if (ci != 0 and !diff_off.isBottom()) {
                    const off_s: i256 = @divTrunc(@as(i256, diff_off.facts.range.smin) + @as(i256, diff_off.facts.range.smax), 2);
                    const cut_i: i256 = @divFloor(-off_s, ci);
                    if (cut_i >= 1 and cut_i < @as(i256, max_di)) {
                        const cut: u64 = @intCast(cut_i);
                        if (proveNoLtGtBoxCore(a, len_a, b, len_b, outer, inner, 1, cut, 1, max_dj, varying_dims, base_tbl) and
                            proveNoLtGtBoxCore(a, len_a, b, len_b, outer, inner, cut + 1, max_di, 1, max_dj, varying_dims, base_tbl))
                        {
                            return true;
                        }
                        if (cut > 1 and cut + 1 < max_di) {
                            if (proveNoLtGtBoxCore(a, len_a, b, len_b, outer, inner, 1, cut - 1, 1, max_dj, varying_dims, base_tbl) and
                                proveNoLtGtBoxCore(a, len_a, b, len_b, outer, inner, cut, cut, 1, max_dj, varying_dims, base_tbl) and
                                proveNoLtGtBoxCore(a, len_a, b, len_b, outer, inner, cut + 1, max_di, 1, max_dj, varying_dims, base_tbl))
                            {
                                return true;
                            }
                        }
                    }
                }
            }

            // Small-grid exact split fallback (`max_di <= 8 and max_dj <= 8`).
            if (max_di <= 8 and max_dj <= 8) {
                var di: u64 = 1;
                while (di <= max_di) : (di += 1) {
                    var dj: u64 = 1;
                    while (dj <= max_dj) : (dj += 1) {
                        if (!proveNoLtGtBoxCore(a, len_a, b, len_b, outer, inner, di, di, dj, dj, varying_dims, base_tbl)) return false;
                    }
                }
                return true;
            }
            return false;
        }

        fn prove2DNestTransformLegal(
            accesses: []const AccessFact,
            outer: LoopSpec,
            inner: LoopSpec,
            max_di: u64,
            max_dj: u64,
            bounds: []const DimBound,
            dim_scalars: []const DimScalar,
            varying_dims: []const Id,
        ) LoopTransformVerdict {
            if (!validateLoopSpec(outer) or !validateLoopSpec(inner) or outer.iter_dim == inner.iter_dim) {
                return .{ .legal = false, .is_bottom = true };
            }
            const base_tbl = DimTable.build(bounds, dim_scalars) orelse {
                return .{ .legal = false, .is_bottom = true };
            };
            if (!scalarContainsQuantifiedDomain(base_tbl.lookup(outer.iter_dim), outer.min_iter, outer.step, outer.trip_count) or
                !scalarContainsQuantifiedDomain(base_tbl.lookup(inner.iter_dim), inner.min_iter, inner.step, inner.trip_count))
            {
                return .{ .legal = false, .is_bottom = true };
            }
            var full_tbl = base_tbl;
            if (!full_tbl.set(outer.iter_dim, scalarForLoopIter(outer, 0, outer.trip_count - 1))) {
                return .{ .legal = false, .is_bottom = true };
            }
            if (!full_tbl.set(inner.iter_dim, scalarForLoopIter(inner, 0, inner.trip_count - 1))) {
                return .{ .legal = false, .is_bottom = true };
            }
            for (accesses) |acc| {
                const l = acc.fact.layout.reduce();
                if (l.isBottom() or
                    !checkSingleSeedAffineLayout(l, outer.iter_dim, outer.min_iter, outer.step, outer.trip_count) or
                    !checkSingleSeedAffineLayout(l, inner.iter_dim, inner.min_iter, inner.step, inner.trip_count) or
                    (!std.meta.eql(l.scalar, Scalar.top) and evalLayoutScalar(l, &full_tbl, true) == null))
                {
                    return .{ .legal = false, .is_bottom = true };
                }
            }
            if (max_di == 0 or max_dj == 0) {
                return .{ .legal = true, .is_bottom = false };
            }
            for (accesses) |a| {
                for (accesses) |b| {
                    if (a.kind == .read and b.kind == .read) continue;
                    if (!proveNoLtGtDependence(a.fact.layout.reduce(), a.len, b.fact.layout.reduce(), b.len, outer, inner, max_di, max_dj, varying_dims, &base_tbl)) {
                        return .{ .legal = false, .is_bottom = false };
                    }
                }
            }
            return .{ .legal = true, .is_bottom = false };
        }

        /// Proves 2D loop interchange `(outer, inner) -> (inner, outer)` is dependence-preserving
        /// modulo `2^W` (zero `(<, >)` interchange-preventing RAW/WAR/WAW dependences).
        pub fn proveLoopInterchangeLegalFacts(
            accesses: []const AccessFact,
            outer: LoopSpec,
            inner: LoopSpec,
            bounds: []const DimBound,
            dim_scalars: []const DimScalar,
        ) LoopTransformVerdict {
            return proveLoopInterchangeLegalFactsWithVarying(accesses, outer, inner, bounds, dim_scalars, &.{});
        }

        pub fn proveLoopInterchangeLegalFactsWithVarying(
            accesses: []const AccessFact,
            outer: LoopSpec,
            inner: LoopSpec,
            bounds: []const DimBound,
            dim_scalars: []const DimScalar,
            varying_dims: []const Id,
        ) LoopTransformVerdict {
            const max_di: u64 = if (outer.trip_count > 1) outer.trip_count - 1 else 0;
            const max_dj: u64 = if (inner.trip_count > 1) inner.trip_count - 1 else 0;
            return prove2DNestTransformLegal(accesses, outer, inner, max_di, max_dj, bounds, dim_scalars, varying_dims);
        }

        /// Proves 2D loop tiling of `(outer, inner)` by `(tile_outer, tile_inner)` is
        /// dependence-preserving modulo `2^W` (zero tile-reversing `(<, >)` dependences with
        /// `1 <= d_outer <= tile_outer - 1` and `1 <= d_inner <= inner.trip_count - 1`).
        pub fn proveLoopTilingLegalFacts(
            accesses: []const AccessFact,
            outer: LoopSpec,
            inner: LoopSpec,
            tile_outer: u64,
            tile_inner: u64,
            bounds: []const DimBound,
            dim_scalars: []const DimScalar,
        ) LoopTransformVerdict {
            return proveLoopTilingLegalFactsWithVarying(accesses, outer, inner, tile_outer, tile_inner, bounds, dim_scalars, &.{});
        }

        pub fn proveLoopTilingLegalFactsWithVarying(
            accesses: []const AccessFact,
            outer: LoopSpec,
            inner: LoopSpec,
            tile_outer: u64,
            tile_inner: u64,
            bounds: []const DimBound,
            dim_scalars: []const DimScalar,
            varying_dims: []const Id,
        ) LoopTransformVerdict {
            if (tile_outer == 0 or tile_inner == 0) {
                return .{ .legal = false, .is_bottom = true };
            }
            if (!validateLoopSpec(outer) or !validateLoopSpec(inner) or outer.iter_dim == inner.iter_dim) {
                return .{ .legal = false, .is_bottom = true };
            }
            // When `tile_outer == 1` or `tile_inner >= inner.trip_count`, tiling preserves exact
            // lexicographical `(i, j)` iteration order (no pairs reversed); still validate non-bottom!
            const max_di: u64 = if (tile_outer <= 1 or tile_inner >= inner.trip_count or outer.trip_count <= 1)
                0
            else
                @min(tile_outer - 1, outer.trip_count - 1);
            const max_dj: u64 = if (max_di == 0 or inner.trip_count <= 1) 0 else inner.trip_count - 1;
            return prove2DNestTransformLegal(accesses, outer, inner, max_di, max_dj, bounds, dim_scalars, varying_dims);
        }
    };
}

pub const LoopDependence64 = LoopDependence(64);

/// Generic E-Graph loop-carried dependence & circular ring-buffer disjointness analysis
/// (`width` defaults to 64 via `LoopDependenceAnalysis`).
///
/// Adapter interface (identical to G38/G39):
/// - `pub fn op(node: *const Language) Op`
/// - `pub fn constantValue(node: *const Language) u64`
/// - optional `pub fn inputFacts(node: *const Language) ModularStrideRange(width)`
///   (or `mod64.ModularStrideRange64` when `width == 64` via `inputModularFacts`)
pub fn LoopDependenceAnalysisWidth(comptime width: u7, comptime Language: type, comptime Adapter: type) type {
    const Domain = LoopDependence(width);
    const Scalar = Domain.ScalarType;
    return struct {
        pub const Data = Domain;
        pub const ScalarType = Scalar;

        inline fn validId(graph: anytype, id: Id) bool {
            if (!id.isValid()) return false;
            const limit: usize = if (graph.has_unions) graph.unionfind.parents.items.len else graph.class_values.items.len;
            return id.index() < limit;
        }

        inline fn validFind(graph: anytype, id: Id) ?Id {
            if (!validId(graph, id)) return null;
            const canon = graph.find(id);
            if (!validId(graph, canon)) return null;
            return canon;
        }

        inline fn isNonConstClass(graph: anytype, canon_id: Id) bool {
            return graph.classData(canon_id).layout.scalar.constantValue() == null;
        }

        const ExactPoly = struct {
            terms: [MAX_TERMS]AffineTerm = @splat(.{}),
            num_terms: u8 = 0,
            offset: u64 = 0,
        };

        /// Strictly bottom-up (3-color DFS, cycle-rejecting) exact modular affine polynomial
        /// evaluator (`sum_k stride_k * var_k + offset mod 2^W`):
        /// - Never reads `graph.classData(cid).layout` (`TensorLayout.mergeBoundedInto` state), so
        ///   an unverified union can NEVER leak its adopted affine form into a parent class!
        /// - Any multi-node E-Class `cid` succeeds ONLY if ALL of its E-Nodes evaluate to the
        ///   exact same canonical polynomial (or `>= 1` unconstrained `.unknown` symbol aliases +
        ///   identical affine E-Nodes).
        /// - Single-node non-affine E-Classes (`bit_and`, `bit_xor`, etc.) are treated as atomic
        ///   variables (`1 * cid + 0`) ONLY after all of their descendant E-Classes are verified!
        fn evalVerifiedNodePoly(
            graph: anytype,
            node: *const Language,
            memo_ids: *[256]Id,
            memo_colors: *[256]u8,
            memo_polys: *[256]ExactPoly,
            memo_len: *usize,
            depth: usize,
        ) ?ExactPoly {
            if (depth > 64) return null;
            const m = Domain.mask;
            const op = Adapter.op(node);
            const kids = node.children();
            switch (op) {
                .constant => {
                    if (kids.len != 0) return null;
                    return ExactPoly{ .offset = Adapter.constantValue(node) & m };
                },
                .neg, .bit_not => {
                    if (kids.len != 1) return null;
                    var p = evalVerifiedClassPoly(graph, kids[0], memo_ids, memo_colors, memo_polys, memo_len, depth + 1) orelse return null;
                    for (0..p.num_terms) |i| {
                        p.terms[i].stride = (0 -% p.terms[i].stride) & m;
                    }
                    Domain.sortAndCompactTerms(&p.terms, &p.num_terms);
                    p.offset = if (op == .neg) (0 -% p.offset) & m else (0 -% p.offset -% 1) & m;
                    return p;
                },
                .add, .sub => {
                    if (kids.len != 2) return null;
                    const p0 = evalVerifiedClassPoly(graph, kids[0], memo_ids, memo_colors, memo_polys, memo_len, depth + 1) orelse return null;
                    const p1 = evalVerifiedClassPoly(graph, kids[1], memo_ids, memo_colors, memo_polys, memo_len, depth + 1) orelse return null;
                    var combined: [2 * MAX_TERMS]AffineTerm = undefined;
                    const clen = Domain.combineAffineTerms(p0.terms[0..p0.num_terms], p1.terms[0..p1.num_terms], op == .sub, &combined);
                    if (clen > MAX_TERMS) return null;
                    var out = ExactPoly{
                        .num_terms = @intCast(clen),
                        .offset = if (op == .add) (p0.offset +% p1.offset) & m else (p0.offset -% p1.offset) & m,
                    };
                    for (0..clen) |i| out.terms[i] = combined[i];
                    Domain.sortAndCompactTerms(&out.terms, &out.num_terms);
                    return out;
                },
                .mul => {
                    if (kids.len != 2) return null;
                    const p0 = evalVerifiedClassPoly(graph, kids[0], memo_ids, memo_colors, memo_polys, memo_len, depth + 1) orelse return null;
                    const p1 = evalVerifiedClassPoly(graph, kids[1], memo_ids, memo_colors, memo_polys, memo_len, depth + 1) orelse return null;
                    if (p0.num_terms == 0) {
                        var out = p1;
                        for (0..out.num_terms) |i| out.terms[i].stride = (out.terms[i].stride *% p0.offset) & m;
                        Domain.sortAndCompactTerms(&out.terms, &out.num_terms);
                        out.offset = (out.offset *% p0.offset) & m;
                        return out;
                    }
                    if (p1.num_terms == 0) {
                        var out = p0;
                        for (0..out.num_terms) |i| out.terms[i].stride = (out.terms[i].stride *% p1.offset) & m;
                        Domain.sortAndCompactTerms(&out.terms, &out.num_terms);
                        out.offset = (out.offset *% p1.offset) & m;
                        return out;
                    }
                    return null;
                },
                .shl => {
                    if (kids.len != 2) return null;
                    const p0 = evalVerifiedClassPoly(graph, kids[0], memo_ids, memo_colors, memo_polys, memo_len, depth + 1) orelse return null;
                    const p1 = evalVerifiedClassPoly(graph, kids[1], memo_ids, memo_colors, memo_polys, memo_len, depth + 1) orelse return null;
                    if (p1.num_terms != 0) return null;
                    const mult: u64 = if (p1.offset >= width) 0 else (@as(u64, 1) << @as(u6, @intCast(p1.offset))) & m;
                    var out = p0;
                    for (0..out.num_terms) |i| out.terms[i].stride = (out.terms[i].stride *% mult) & m;
                    Domain.sortAndCompactTerms(&out.terms, &out.num_terms);
                    out.offset = (out.offset *% mult) & m;
                    return out;
                },
                else => return null,
            }
        }

        fn evalVerifiedClassPoly(
            graph: anytype,
            raw_id: Id,
            memo_ids: *[256]Id,
            memo_colors: *[256]u8,
            memo_polys: *[256]ExactPoly,
            memo_len: *usize,
            depth: usize,
        ) ?ExactPoly {
            if (depth > 64) return null;
            const cid = validFind(graph, raw_id) orelse return null;
            for (memo_ids[0..memo_len.*], 0..) |mid, idx| {
                if (mid == cid) {
                    if (memo_colors[idx] == 2) return memo_polys[idx];
                    return null; // cycle (`color == 1`) or failed (`color == 3`)
                }
            }
            if (memo_len.* >= memo_ids.len) return null;
            const slot = memo_len.*;
            memo_ids[slot] = cid;
            memo_colors[slot] = 1; // visiting (gray)
            memo_len.* += 1;

            const cls = graph.getClass(cid);
            if (cls.nodes.items.len == 0) {
                memo_colors[slot] = 3;
                return null;
            }

            const m = Domain.mask;
            var self_poly = ExactPoly{ .num_terms = 1, .offset = 0 };
            self_poly.terms[0] = .{ .dim_id = cid, .stride = 1 & m };

            if (cls.nodes.items.len == 1) {
                const node = &cls.nodes.items[0];
                const op = Adapter.op(node);
                const kids = node.children();
                if (op == .unknown and kids.len == 0) {
                    memo_polys[slot] = self_poly;
                    memo_colors[slot] = 2;
                    return self_poly;
                }
                if (evalVerifiedNodePoly(graph, node, memo_ids, memo_colors, memo_polys, memo_len, depth + 1)) |p| {
                    memo_polys[slot] = p;
                    memo_colors[slot] = 2;
                    return p;
                }
                // Non-affine single-node expression (`bit_and`, `bit_xor`, `lshr`, etc.) or `MAX_TERMS`
                // overflow: verify all descendant classes are valid & acyclic, then treat `cid` as an
                // atomic variable `1 * cid`!
                if (op == .add or op == .sub or op == .neg or op == .bit_not or op == .mul or op == .shl or op == .constant) {
                    // Only allow atomic fallback on affine ops when `add`/`sub` overflowed `MAX_TERMS`;
                    // nonlinear `mul(x, y)` or `shl(x, non_const)` is NOT affine!
                    if (op != .add and op != .sub) {
                        memo_colors[slot] = 3;
                        return null;
                    }
                }
                for (kids) |ch| {
                    _ = evalVerifiedClassPoly(graph, ch, memo_ids, memo_colors, memo_polys, memo_len, depth + 1) orelse {
                        memo_colors[slot] = 3;
                        return null;
                    };
                }
                memo_polys[slot] = self_poly;
                memo_colors[slot] = 2;
                return self_poly;
            }

            // Multi-node class (`cls.nodes.items.len >= 2`):
            // Allow either pure symbol aliasing (`non_sym_count == 0`, `>= 1` unconstrained `.unknown`
            // symbol + `<= 1` constrained `.unknown` symbol) or `>= 0` unconstrained (`Scalar.top`)
            // `.unknown` symbol aliases plus non-symbol E-Nodes that all evaluate to the exact same
            // canonical polynomial (with zero order-dependent node drops, closing `[V6-B2]`).
            var unconstrained_sym_count: usize = 0;
            var constrained_sym_count: usize = 0;
            var non_sym_count: usize = 0;
            var failed_non_sym = false;
            var first_poly: ?ExactPoly = null;
            var single_non_sym_idx: usize = 0;
            for (cls.nodes.items, 0..) |*node, ni| {
                const op = Adapter.op(node);
                const kids = node.children();
                if (op == .unknown and kids.len == 0) {
                    if (std.meta.eql(readInputFacts(node), Scalar.top)) {
                        unconstrained_sym_count += 1;
                    } else {
                        constrained_sym_count += 1;
                    }
                    continue;
                }
                non_sym_count += 1;
                single_non_sym_idx = ni;
                if (evalVerifiedNodePoly(graph, node, memo_ids, memo_colors, memo_polys, memo_len, depth + 1)) |p| {
                    if (failed_non_sym) {
                        memo_colors[slot] = 3;
                        return null;
                    }
                    if (first_poly) |fp| {
                        if (p.offset != fp.offset or p.num_terms != fp.num_terms) {
                            memo_colors[slot] = 3;
                            return null;
                        }
                        for (0..p.num_terms) |i| {
                            if (p.terms[i].dim_id != fp.terms[i].dim_id or p.terms[i].stride != fp.terms[i].stride) {
                                memo_colors[slot] = 3;
                                return null;
                            }
                        }
                    } else {
                        first_poly = p;
                    }
                } else {
                    if (failed_non_sym or first_poly != null or non_sym_count > 1) {
                        memo_colors[slot] = 3;
                        return null;
                    }
                    failed_non_sym = true;
                }
            }

            if (non_sym_count == 0) {
                if (unconstrained_sym_count == 0 or constrained_sym_count > 1) {
                    memo_colors[slot] = 3;
                    return null;
                }
                memo_polys[slot] = self_poly;
                memo_colors[slot] = 2;
                return self_poly;
            }
            if (constrained_sym_count > 0) {
                memo_colors[slot] = 3;
                return null;
            }
            if (first_poly) |res| {
                if (failed_non_sym or res.num_terms == 0) {
                    memo_colors[slot] = 3;
                    return null;
                }
                memo_polys[slot] = res;
                memo_colors[slot] = 2;
                return res;
            }
            // `non_sym_count == 1` and `first_poly == null`: single non-affine E-Node with `>= 1`
            // unconstrained `.unknown` symbol alias (`k_alias == (iter & 7)`). Verify all children
            // of the non-affine E-Node are bottom-up verified & acyclic!
            if (unconstrained_sym_count == 0 or non_sym_count != 1) {
                memo_colors[slot] = 3;
                return null;
            }
            const sn_node = &cls.nodes.items[single_non_sym_idx];
            const sn_op = Adapter.op(sn_node);
            if (sn_op == .add or sn_op == .sub or sn_op == .neg or sn_op == .bit_not or sn_op == .mul or sn_op == .shl or sn_op == .constant) {
                if (sn_op != .add and sn_op != .sub) {
                    memo_colors[slot] = 3;
                    return null;
                }
            }
            for (sn_node.children()) |ch| {
                _ = evalVerifiedClassPoly(graph, ch, memo_ids, memo_colors, memo_polys, memo_len, depth + 1) orelse {
                    memo_colors[slot] = 3;
                    return null;
                };
            }
            memo_polys[slot] = self_poly;
            memo_colors[slot] = 2;
            return self_poly;
        }

        /// Returns `true` iff every E-Node in multi-node E-Class `cls` evaluates to the EXACT
        /// same canonical non-constant affine polynomial via strictly bottom-up `evalVerifiedNodePoly`
        /// (never reading `TensorLayout.mergeBoundedInto`'s adopted affine form on unverified child classes).
        fn isPureIdenticalAffineClass(graph: anytype, cls: anytype) bool {
            if (cls.nodes.items.len <= 1) return true;
            var memo_ids: [256]Id = undefined;
            var memo_colors: [256]u8 = undefined;
            var memo_polys: [256]ExactPoly = undefined;
            var memo_len: usize = 0;

            const first = evalVerifiedNodePoly(graph, &cls.nodes.items[0], &memo_ids, &memo_colors, &memo_polys, &memo_len, 0) orelse return false;
            if (first.num_terms == 0) return false;
            for (cls.nodes.items[1..]) |*node| {
                const ev = evalVerifiedNodePoly(graph, node, &memo_ids, &memo_colors, &memo_polys, &memo_len, 0) orelse return false;
                if (ev.offset != first.offset or ev.num_terms != first.num_terms) return false;
                for (0..first.num_terms) |i| {
                    if (ev.terms[i].dim_id != first.terms[i].dim_id or ev.terms[i].stride != first.terms[i].stride) return false;
                }
            }
            return true;
        }

        /// Sound bidirectional equational E-Graph taint closure from `seeds` (e.g., `iter_dim`,
        /// `slot_dim`, `tile_bounds`, `outer`/`inner` loop vars):
        /// 1. Backward decomposition: any constrained class (`seeds` + equational constraints)
        ///    propagates taint to all non-constant children of all its E-Nodes (handling derived
        ///    or unioned seeds `iter = add(k, 1)`, `union_(slot, add(prev, 1))`, `union_(tx, add(ty, 1))`).
        /// 2. Forward dataflow: any non-constant class with a tainted child becomes tainted
        ///    (handling `bit_and`, `bit_xor`, `lshr`, `select`, `MAX_TERMS` overflow, unioned aliases).
        /// 3. Multi-node equational coupling: any multi-node class (`nodes.len >= 2`) that is NOT
        ///    a pure identical-affine rewrite and touches a tainted class/child propagates backward
        ///    and forward taint across ALL non-constant children of ALL its E-Nodes (handling third-
        ///    class constraints like `union_(mul(2, iter), add(k, 1))` and `union_(sub(iter, k), 0)`).
        /// FAILS CLOSED (marks every non-seed term in `facts` as varying) if graph is dirty,
        /// malformed, exceeds scan/taint budgets, or contains an empty class.
        const QuantifiedSeed = struct {
            dim_id: Id,
            q_min: u64,
            q_step: u64,
            q_count: u64,
        };

        /// Verifies that every universally quantified seed E-Class's `layout.scalar` is a
        /// strict superset of the seed's entire concrete quantified domain `Q`, and that no
        /// two quantified seeds share the same canonical E-Class ID.
        fn validateQuantifiedSeeds(graph: anytype, qseeds: []const QuantifiedSeed) bool {
            for (qseeds, 0..) |qs, i| {
                const cid = validFind(graph, qs.dim_id) orelse return false;
                for (qseeds[0..i]) |prev| {
                    const pcid = validFind(graph, prev.dim_id) orelse return false;
                    if (pcid == cid) return false;
                }
                if (!Domain.scalarContainsQuantifiedDomain(graph.classData(cid).layout.scalar, qs.q_min, qs.q_step, qs.q_count)) {
                    return false;
                }
            }
            return true;
        }

        /// Returns `true` iff `sym_cid` is a single-node unconstrained (`Scalar.top`) `.unknown`
        /// symbol E-Class that is NOT a quantified seed and appears as a child in AT MOST ONE
        /// multi-node E-Class across the entire E-Graph (specifically `owner_cid`, at most once
        /// inside `owner_cid`). If `allow_single_node_uses` is `false`, `sym_cid` must have ZERO
        /// uses in single-node E-Classes as well (`[V5-B2]` protection for `mul(c, raw)`).
        fn isExclusiveFreshSym(
            graph: anytype,
            qseeds: []const QuantifiedSeed,
            sym_cid: Id,
            owner_cid: Id,
            allow_single_node_uses: bool,
        ) bool {
            if (sym_cid == owner_cid) return false;
            for (qseeds) |qs| {
                if (qs.dim_id == sym_cid) return false;
            }
            const sc = graph.getClass(sym_cid);
            if (sc.nodes.items.len != 1) return false;
            const sn = &sc.nodes.items[0];
            if (Adapter.op(sn) != .unknown or sn.children().len != 0) return false;
            if (!std.meta.eql(readInputFacts(sn), Scalar.top)) return false;
            if (!std.meta.eql(graph.classData(sym_cid).layout.scalar, Scalar.top)) return false;

            var owner_uses: usize = 0;
            for (graph.class_ids.items, graph.class_values.items) |raw_cid, *cls| {
                const cid = validFind(graph, raw_cid) orelse return false;
                for (cls.nodes.items) |*node| {
                    var mentions = false;
                    for (node.children()) |ch| {
                        const fch = validFind(graph, ch) orelse return false;
                        if (fch == sym_cid) mentions = true;
                    }
                    if (mentions) {
                        if (cid == owner_cid) {
                            owner_uses += 1;
                            if (owner_uses > 1) return false;
                        } else if (cls.nodes.items.len >= 2) {
                            return false;
                        } else if (!allow_single_node_uses) {
                            return false;
                        }
                    }
                }
            }
            return owner_uses == 1;
        }

        /// Bounded reachability check: returns `true` if `target_cid` is reachable along any
        /// non-empty directed E-Node child path starting from `start_kids` (or if the traversal
        /// stack/visited budget is exceeded, failing closed).
        fn canReachClassFromKids(graph: anytype, start_kids: []const Id, target_cid: Id) bool {
            var visited: [256]Id = undefined;
            var vlen: usize = 0;
            var stack: [256]Id = undefined;
            var slen: usize = 0;

            for (start_kids) |ch| {
                const fch = validFind(graph, ch) orelse return true;
                if (fch == target_cid) return true;
                if (std.mem.indexOfScalar(Id, visited[0..vlen], fch) == null) {
                    if (vlen >= visited.len or slen >= stack.len) return true;
                    visited[vlen] = fch;
                    vlen += 1;
                    stack[slen] = fch;
                    slen += 1;
                }
            }

            while (slen > 0) {
                slen -= 1;
                const cur = stack[slen];
                const cls = graph.getClass(cur);
                if (cls.nodes.items.len == 0) return true;
                for (cls.nodes.items) |*node| {
                    for (node.children()) |ch| {
                        const fch = validFind(graph, ch) orelse return true;
                        if (fch == target_cid) return true;
                        if (std.mem.indexOfScalar(Id, visited[0..vlen], fch) == null) {
                            if (vlen >= visited.len or slen >= stack.len) return true;
                            visited[vlen] = fch;
                            vlen += 1;
                            stack[slen] = fch;
                            slen += 1;
                        }
                    }
                }
            }
            return false;
        }

        /// Returns the unconstrained symbol ID `k` iff `node` is `add(const, k)` or `sub(k, const)`
        /// where `k` is an unconstrained `.unknown` symbol owned by `owner_cid` in multi-node classes.
        fn matchShiftedFreshSymNode(
            graph: anytype,
            qseeds: []const QuantifiedSeed,
            node: *const Language,
            owner_cid: Id,
        ) ?Id {
            const op = Adapter.op(node);
            const kids = node.children();
            if (kids.len != 2) return null;
            const k0 = validFind(graph, kids[0]) orelse return null;
            const k1 = validFind(graph, kids[1]) orelse return null;
            const v0 = graph.classData(k0).layout.scalar.constantValue();
            const v1 = graph.classData(k1).layout.scalar.constantValue();
            switch (op) {
                .add, .sub => {
                    if (v0 != null and isExclusiveFreshSym(graph, qseeds, k1, owner_cid, true)) return k1;
                    if (v1 != null and isExclusiveFreshSym(graph, qseeds, k0, owner_cid, true)) return k0;
                    return null;
                },
                else => return null,
            }
        }

        const SeedAffineImg = struct {
            qs_idx: u8,
            stride: u64,
            off: u64,
        };

        /// Global equational soundness check across ALL E-Classes in `graph`:
        /// 1. Computes exact 1-seed constant-offset modular affine images (`s * seed + off mod 2^W`)
        ///    via **strictly forward** propagation from `qseeds` (never propagating backward into
        ///    unaudited child classes!).
        /// 2. Every multi-node E-Class `cls` (`cls.nodes.items.len >= 2`) must be one of:
        ///    - **Case 1 — Universal Algebraic Identity (`isPureIdenticalAffineClass`)**:
        ///      Every E-Node in `cls` reduces to the exact same canonical multi-variable 64-bit
        ///      affine polynomial `c_0 + sum_k c_k * var_k (mod 2^W)`.
        ///    - **Case 2 — Acyclic Fresh Unconstrained Symbol Alias (`k_alias := expr`)**:
        ///      `cls` is NOT a quantified seed, consists of `>= 1` unconstrained (`Scalar.top`)
        ///      `.unknown` symbol nodes (or 1 exclusively owned shifted fresh symbol `k + c`) plus
        ///      at most 1 non-symbol E-Node `expr` (or universally identical affine E-Nodes), with
        ///      `cid` NOT reachable from `expr`'s children (`!canReachClassFromKids`).
        ///    - **Case 3 — Verified 1-Seed Image Superset Witness (`union_(seed, mul(c, raw))`)**:
        ///      `cid` has a forward-derived 1-seed affine image `ci` and consists of 1 forward-derived
        ///      1-seed affine/seed node plus 1 `mul(c, raw)` / `shl(raw, s)` node with an exclusively
        ///      owned fresh symbol `raw` (`isExclusiveFreshSym`, parent-use count `== 1`) whose
        ///      `Scalar` covers `ci`'s full quantified domain `Q`.
        /// Any other multi-node E-Class ANYWHERE in `graph` (`[V6-B1]` closed: no `t_fwd` skip)
        /// or any bottom E-Class anywhere in `graph` FAILS CLOSED (`return false` -> `is_bottom = true`)!
        fn checkGlobalEquationalSoundness(
            graph: anytype,
            qseeds: []const QuantifiedSeed,
            inv_bounds: []const DimBound,
            all_varying: bool,
            t_fwd: []const Id,
        ) bool {
            const m = Domain.mask;
            var aff_ids: [256]Id = undefined;
            var aff_vals: [256]SeedAffineImg = undefined;
            var aff_len: usize = 0;

            const hasInvBound = struct {
                fn run(g: anytype, ibs: []const DimBound, target_cid: Id) bool {
                    for (ibs) |ib| {
                        const bcid = validFind(g, ib.dim_id) orelse return true;
                        if (bcid == target_cid) return true;
                    }
                    return false;
                }
            }.run;

            const lookupAff = struct {
                fn run(ids: []const Id, vals: []const SeedAffineImg, id: Id) ?SeedAffineImg {
                    for (ids, vals) |eid, ev| {
                        if (eid == id) return ev;
                    }
                    return null;
                }
            }.run;

            const assignFwdAff = struct {
                fn run(
                    g: anytype,
                    qs_slice: []const QuantifiedSeed,
                    ids: *[256]Id,
                    vals: *[256]SeedAffineImg,
                    len: *usize,
                    cid: Id,
                    img: SeedAffineImg,
                    changed: *bool,
                ) bool {
                    const cls_sc = g.classData(cid).layout.scalar;
                    const qs = qs_slice[img.qs_idx];
                    const qm: u64 = @intCast((@as(u128, img.stride) * @as(u128, qs.q_min) + @as(u128, img.off)) % Domain.period);
                    const qst: u64 = @intCast((@as(u128, img.stride) * @as(u128, qs.q_step)) % Domain.period);
                    if (!Domain.scalarContainsQuantifiedDomain(cls_sc, qm, qst, qs.q_count)) {
                        return false;
                    }
                    if (!isNonConstClass(g, cid)) return true;

                    for (ids[0..len.*], vals[0..len.*]) |eid, existing| {
                        if (eid != cid) continue;
                        if (existing.qs_idx != img.qs_idx) return false;
                        const ds = (existing.stride -% img.stride) & m;
                        const doff = (existing.off -% img.off) & m;
                        if (((ds *% qs.q_min +% doff) & m) != 0) return false;
                        if (qs.q_count >= 2 and ((ds *% qs.q_step) & m) != 0) return false;
                        return true;
                    }
                    if (len.* >= ids.len) return false;
                    ids[len.*] = cid;
                    vals[len.*] = img;
                    len.* += 1;
                    changed.* = true;
                    return true;
                }
            }.run;

            var init_changed = false;
            for (qseeds, 0..) |qs, qi| {
                const cid = validFind(graph, qs.dim_id) orelse return false;
                if (!assignFwdAff(graph, qseeds, &aff_ids, &aff_vals, &aff_len, cid, .{
                    .qs_idx = @intCast(qi),
                    .stride = 1 & m,
                    .off = 0,
                }, &init_changed)) return false;
            }

            // Strictly forward 1-seed affine propagation (`[V5-B1]` closed: ZERO backward propagation!).
            if (!all_varying) {
                var pass: usize = 0;
                while (pass < 64) : (pass += 1) {
                    var changed = false;
                    for (graph.class_ids.items, graph.class_values.items) |raw_cid, *cls| {
                        const cid = validFind(graph, raw_cid) orelse return false;
                        for (cls.nodes.items) |*node| {
                            const op = Adapter.op(node);
                            const kids = node.children();
                            switch (op) {
                                .neg => if (kids.len == 1) {
                                    const k0 = validFind(graph, kids[0]) orelse return false;
                                    if (lookupAff(aff_ids[0..aff_len], aff_vals[0..aff_len], k0)) |a0| {
                                        if (!assignFwdAff(graph, qseeds, &aff_ids, &aff_vals, &aff_len, cid, .{
                                            .qs_idx = a0.qs_idx,
                                            .stride = (0 -% a0.stride) & m,
                                            .off = (0 -% a0.off) & m,
                                        }, &changed)) return false;
                                    }
                                },
                                .bit_not => if (kids.len == 1) {
                                    const k0 = validFind(graph, kids[0]) orelse return false;
                                    if (lookupAff(aff_ids[0..aff_len], aff_vals[0..aff_len], k0)) |a0| {
                                        if (!assignFwdAff(graph, qseeds, &aff_ids, &aff_vals, &aff_len, cid, .{
                                            .qs_idx = a0.qs_idx,
                                            .stride = (0 -% a0.stride) & m,
                                            .off = (0 -% a0.off -% 1) & m,
                                        }, &changed)) return false;
                                    }
                                },
                                .add => if (kids.len == 2) {
                                    const k0 = validFind(graph, kids[0]) orelse return false;
                                    const k1 = validFind(graph, kids[1]) orelse return false;
                                    const a0 = lookupAff(aff_ids[0..aff_len], aff_vals[0..aff_len], k0);
                                    const a1 = lookupAff(aff_ids[0..aff_len], aff_vals[0..aff_len], k1);
                                    const v0 = graph.classData(k0).layout.scalar.constantValue();
                                    const v1 = graph.classData(k1).layout.scalar.constantValue();
                                    if (a0 != null and v1 != null) {
                                        if (!assignFwdAff(graph, qseeds, &aff_ids, &aff_vals, &aff_len, cid, .{
                                            .qs_idx = a0.?.qs_idx,
                                            .stride = a0.?.stride,
                                            .off = (a0.?.off +% v1.?) & m,
                                        }, &changed)) return false;
                                    }
                                    if (v0 != null and a1 != null) {
                                        if (!assignFwdAff(graph, qseeds, &aff_ids, &aff_vals, &aff_len, cid, .{
                                            .qs_idx = a1.?.qs_idx,
                                            .stride = a1.?.stride,
                                            .off = (a1.?.off +% v0.?) & m,
                                        }, &changed)) return false;
                                    }
                                    if (a0 != null and a1 != null and a0.?.qs_idx == a1.?.qs_idx) {
                                        if (!assignFwdAff(graph, qseeds, &aff_ids, &aff_vals, &aff_len, cid, .{
                                            .qs_idx = a0.?.qs_idx,
                                            .stride = (a0.?.stride +% a1.?.stride) & m,
                                            .off = (a0.?.off +% a1.?.off) & m,
                                        }, &changed)) return false;
                                    }
                                },
                                .sub => if (kids.len == 2) {
                                    const k0 = validFind(graph, kids[0]) orelse return false;
                                    const k1 = validFind(graph, kids[1]) orelse return false;
                                    const a0 = lookupAff(aff_ids[0..aff_len], aff_vals[0..aff_len], k0);
                                    const a1 = lookupAff(aff_ids[0..aff_len], aff_vals[0..aff_len], k1);
                                    const v0 = graph.classData(k0).layout.scalar.constantValue();
                                    const v1 = graph.classData(k1).layout.scalar.constantValue();
                                    if (a0 != null and v1 != null) {
                                        if (!assignFwdAff(graph, qseeds, &aff_ids, &aff_vals, &aff_len, cid, .{
                                            .qs_idx = a0.?.qs_idx,
                                            .stride = a0.?.stride,
                                            .off = (a0.?.off -% v1.?) & m,
                                        }, &changed)) return false;
                                    }
                                    if (v0 != null and a1 != null) {
                                        if (!assignFwdAff(graph, qseeds, &aff_ids, &aff_vals, &aff_len, cid, .{
                                            .qs_idx = a1.?.qs_idx,
                                            .stride = (0 -% a1.?.stride) & m,
                                            .off = (v0.? -% a1.?.off) & m,
                                        }, &changed)) return false;
                                    }
                                    if (a0 != null and a1 != null and a0.?.qs_idx == a1.?.qs_idx) {
                                        if (!assignFwdAff(graph, qseeds, &aff_ids, &aff_vals, &aff_len, cid, .{
                                            .qs_idx = a0.?.qs_idx,
                                            .stride = (a0.?.stride -% a1.?.stride) & m,
                                            .off = (a0.?.off -% a1.?.off) & m,
                                        }, &changed)) return false;
                                    }
                                },
                                .mul => if (kids.len == 2) {
                                    const k0 = validFind(graph, kids[0]) orelse return false;
                                    const k1 = validFind(graph, kids[1]) orelse return false;
                                    const a0 = lookupAff(aff_ids[0..aff_len], aff_vals[0..aff_len], k0);
                                    const a1 = lookupAff(aff_ids[0..aff_len], aff_vals[0..aff_len], k1);
                                    const v0 = graph.classData(k0).layout.scalar.constantValue();
                                    const v1 = graph.classData(k1).layout.scalar.constantValue();
                                    if (a0 != null and v1 != null) {
                                        if (!assignFwdAff(graph, qseeds, &aff_ids, &aff_vals, &aff_len, cid, .{
                                            .qs_idx = a0.?.qs_idx,
                                            .stride = (a0.?.stride *% v1.?) & m,
                                            .off = (a0.?.off *% v1.?) & m,
                                        }, &changed)) return false;
                                    }
                                    if (v0 != null and a1 != null) {
                                        if (!assignFwdAff(graph, qseeds, &aff_ids, &aff_vals, &aff_len, cid, .{
                                            .qs_idx = a1.?.qs_idx,
                                            .stride = (a1.?.stride *% v0.?) & m,
                                            .off = (a1.?.off *% v0.?) & m,
                                        }, &changed)) return false;
                                    }
                                },
                                .shl => if (kids.len == 2) {
                                    const k0 = validFind(graph, kids[0]) orelse return false;
                                    const k1 = validFind(graph, kids[1]) orelse return false;
                                    const a0 = lookupAff(aff_ids[0..aff_len], aff_vals[0..aff_len], k0);
                                    const v1 = graph.classData(k1).layout.scalar.constantValue();
                                    if (a0 != null and v1 != null) {
                                        const mult: u64 = if (v1.? >= width) 0 else (@as(u64, 1) << @as(u6, @intCast(v1.?))) & m;
                                        if (!assignFwdAff(graph, qseeds, &aff_ids, &aff_vals, &aff_len, cid, .{
                                            .qs_idx = a0.?.qs_idx,
                                            .stride = (a0.?.stride *% mult) & m,
                                            .off = (a0.?.off *% mult) & m,
                                        }, &changed)) return false;
                                    }
                                },
                                else => {},
                            }
                        }
                    }
                    if (!changed) break;
                }
                if (pass >= 64) return false;
            }

            for (graph.class_ids.items, graph.class_values.items) |raw_cid, *cls| {
                const cid = validFind(graph, raw_cid) orelse return false;
                if (cls.nodes.items.len == 0) return false;

                // [V6-B1] Audit `isBottom()` across ALL live E-Classes in the entire E-Graph!
                const c_data = canonicalizeInner(graph, cid);
                if (c_data.isBottom()) return false;
                if (all_varying or std.mem.indexOfScalar(Id, t_fwd, cid) != null) {
                    for (qseeds) |qs| {
                        if (!Domain.checkSingleSeedAffineLayout(c_data.layout, qs.dim_id, qs.q_min, qs.q_step, qs.q_count)) {
                            return false;
                        }
                    }
                }

                if (cls.nodes.items.len <= 1) continue;

                // Case 1: Universal algebraic identity (`add(a, b) == add(b, a)`, etc.).
                if (isPureIdenticalAffineClass(graph, cls)) continue;

                // [V4-B2] When `all_varying == true`, ANY non-identical multi-node class fails closed!
                if (all_varying) return false;

                // [V6-B1] Every multi-node E-Class in `graph` is audited globally (zero `t_fwd` skip!).
                // Check if `cid` is a quantified seed.
                var seed_qs: ?QuantifiedSeed = null;
                for (qseeds) |qs| {
                    if (qs.dim_id == cid) {
                        seed_qs = qs;
                        break;
                    }
                }

                if (seed_qs) |qs| {
                    // Case 3: Quantified seed class `cid`:
                    // Domain-covering `.unknown` seed symbol(s) + at most 1 exclusively owned
                    // `mul(const, raw)` / `shl(raw, const)` superset witness (`[V5-B2]` closed:
                    // `allow_single_node_uses == false` guarantees `raw` has total parent-use count 1!).
                    var sym_count: usize = 0;
                    var ext_count: usize = 0;
                    var seed_ok = true;
                    for (cls.nodes.items) |*node| {
                        const op = Adapter.op(node);
                        const kids = node.children();
                        if (op == .unknown and kids.len == 0) {
                            const nf = readInputFacts(node);
                            if (!Domain.scalarContainsQuantifiedDomain(nf, qs.q_min, qs.q_step, qs.q_count)) {
                                seed_ok = false;
                                break;
                            }
                            sym_count += 1;
                        } else if (op == .mul and kids.len == 2) {
                            const k0 = validFind(graph, kids[0]) orelse return false;
                            const k1 = validFind(graph, kids[1]) orelse return false;
                            const v0 = graph.classData(k0).layout.scalar.constantValue();
                            const v1 = graph.classData(k1).layout.scalar.constantValue();
                            if (v0 != null and !hasInvBound(graph, inv_bounds, k1) and isExclusiveFreshSym(graph, qseeds, k1, cid, false)) {
                                const m_sc = Scalar.transfer(.mul, Scalar.constant(v0.?), Scalar.top, Scalar.top);
                                if (!Domain.scalarContainsQuantifiedDomain(m_sc, qs.q_min, qs.q_step, qs.q_count)) {
                                    seed_ok = false;
                                    break;
                                }
                                ext_count += 1;
                            } else if (v1 != null and !hasInvBound(graph, inv_bounds, k0) and isExclusiveFreshSym(graph, qseeds, k0, cid, false)) {
                                const m_sc = Scalar.transfer(.mul, Scalar.constant(v1.?), Scalar.top, Scalar.top);
                                if (!Domain.scalarContainsQuantifiedDomain(m_sc, qs.q_min, qs.q_step, qs.q_count)) {
                                    seed_ok = false;
                                    break;
                                }
                                ext_count += 1;
                            } else {
                                seed_ok = false;
                                break;
                            }
                        } else if (op == .shl and kids.len == 2) {
                            const k0 = validFind(graph, kids[0]) orelse return false;
                            const k1 = validFind(graph, kids[1]) orelse return false;
                            const v1 = graph.classData(k1).layout.scalar.constantValue();
                            if (v1 != null and !hasInvBound(graph, inv_bounds, k0) and isExclusiveFreshSym(graph, qseeds, k0, cid, false)) {
                                const s_sc = Scalar.transfer(.shl, Scalar.top, Scalar.constant(v1.?), Scalar.top);
                                if (!Domain.scalarContainsQuantifiedDomain(s_sc, qs.q_min, qs.q_step, qs.q_count)) {
                                    seed_ok = false;
                                    break;
                                }
                                ext_count += 1;
                            } else {
                                seed_ok = false;
                                break;
                            }
                        } else {
                            seed_ok = false;
                            break;
                        }
                    }
                    if (!seed_ok or sym_count == 0 or ext_count > 1) return false;
                    continue;
                }

                // Case 2: Non-seed class `cid` must be either:
                // - pure symbol aliasing (`non_sym_count == 0`, `>= 1` unconstrained `.unknown` symbol +
                //   `<= 1` constrained `.unknown` symbol, e.g. `union_(smem_base, smem_alias)`), OR
                // - an acyclic fresh unconstrained symbol alias (`k_alias := expr`, or `add(k, c) := expr`
                //   when `cid` has a verified forward 1-seed affine image), where neither `cid` nor `k`
                //   is in `inv_bounds` or reachable from `expr`'s children (`!canReachClassFromKids`)!
                var unconstrained_sym_count: usize = 0;
                var constrained_sym_count: usize = 0;
                var shifted_sym: ?Id = null;
                var non_sym_count: usize = 0;
                var first_poly: ?ExactPoly = null;
                var alias_ok = true;
                for (cls.nodes.items) |*node| {
                    const op = Adapter.op(node);
                    const kids = node.children();
                    if (op == .unknown and kids.len == 0) {
                        if (std.meta.eql(readInputFacts(node), Scalar.top)) {
                            unconstrained_sym_count += 1;
                        } else {
                            constrained_sym_count += 1;
                        }
                    } else if (matchShiftedFreshSymNode(graph, qseeds, node, cid)) |sk| {
                        // A shifted symbol `k + c` in a non-seed class is ONLY valid when `cid` itself
                        // has a verified forward 1-seed affine image (e.g. `2*iter == k + 1`), never
                        // when `cid` is a 2-seed, `s_al + ij`, or non-affine `lshr(iter, 1) + 1`!
                        if (lookupAff(aff_ids[0..aff_len], aff_vals[0..aff_len], cid) == null or shifted_sym != null) {
                            alias_ok = false;
                            break;
                        }
                        shifted_sym = sk;
                    } else {
                        if (canReachClassFromKids(graph, kids, cid)) {
                            alias_ok = false;
                            break;
                        }
                        if (shifted_sym) |sk| {
                            if (canReachClassFromKids(graph, kids, sk)) {
                                alias_ok = false;
                                break;
                            }
                        }
                        var memo_ids: [256]Id = undefined;
                        var memo_colors: [256]u8 = undefined;
                        var memo_polys: [256]ExactPoly = undefined;
                        var memo_len: usize = 0;
                        non_sym_count += 1;
                        if (non_sym_count == 1) {
                            // Verify every child E-Class is bottom-up verified & acyclic!
                            for (kids) |ch| {
                                _ = evalVerifiedClassPoly(graph, ch, &memo_ids, &memo_colors, &memo_polys, &memo_len, 0) orelse {
                                    alias_ok = false;
                                    break;
                                };
                            }
                            if (!alias_ok) break;
                            if (op == .add or op == .sub or op == .neg or op == .bit_not or op == .mul or op == .shl or op == .constant) {
                                var m2_ids: [256]Id = undefined;
                                var m2_colors: [256]u8 = undefined;
                                var m2_polys: [256]ExactPoly = undefined;
                                var m2_len: usize = 0;
                                if (evalVerifiedNodePoly(graph, node, &m2_ids, &m2_colors, &m2_polys, &m2_len, 0)) |p| {
                                    if (p.num_terms > 0) first_poly = p;
                                } else if (op != .add and op != .sub) {
                                    // Reject nonlinear `mul(x, y)` or `shl(x, non_const)` in multi-node class!
                                    alias_ok = false;
                                    break;
                                }
                            }
                        } else {
                            const fp = first_poly orelse {
                                alias_ok = false;
                                break;
                            };
                            const ev = evalVerifiedNodePoly(graph, node, &memo_ids, &memo_colors, &memo_polys, &memo_len, 0) orelse {
                                alias_ok = false;
                                break;
                            };
                            if (ev.offset != fp.offset or ev.num_terms != fp.num_terms) {
                                alias_ok = false;
                                break;
                            }
                            for (0..fp.num_terms) |i| {
                                if (ev.terms[i].dim_id != fp.terms[i].dim_id or ev.terms[i].stride != fp.terms[i].stride) {
                                    alias_ok = false;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (!alias_ok) return false;
                if (shifted_sym) |sk| {
                    if (unconstrained_sym_count != 0 or constrained_sym_count != 0 or non_sym_count == 0 or
                        hasInvBound(graph, inv_bounds, cid) or hasInvBound(graph, inv_bounds, sk))
                    {
                        return false;
                    }
                    for (cls.nodes.items) |*node| {
                        const op = Adapter.op(node);
                        const kids = node.children();
                        if (op == .unknown and kids.len == 0) continue;
                        if (matchShiftedFreshSymNode(graph, qseeds, node, cid) != null) continue;
                        if (canReachClassFromKids(graph, kids, sk)) {
                            return false;
                        }
                    }
                } else if (non_sym_count == 0) {
                    if (unconstrained_sym_count == 0 or constrained_sym_count > 1) return false;
                } else {
                    if (unconstrained_sym_count == 0 or constrained_sym_count != 0 or hasInvBound(graph, inv_bounds, cid)) {
                        return false;
                    }
                }
            }
            return true;
        }

        fn collectVaryingDims(
            graph: anytype,
            facts: []const Data,
            qseeds: []const QuantifiedSeed,
            inv_bounds: []const DimBound,
            out: *[64]Id,
        ) ?usize {
            if (!graph.clean) return null;
            if (qseeds.len > 32) return null;

            var seeds: [32]Id = undefined;
            var slen: usize = 0;

            var t_fwd: [256]Id = undefined;
            var fwd_len: usize = 0;
            var t_bwd: [256]Id = undefined;
            var bwd_len: usize = 0;
            var all_varying = false;

            const pushUnique = struct {
                fn run(buf: *[256]Id, len: *usize, id: Id) bool {
                    if (std.mem.indexOfScalar(Id, buf[0..len.*], id) != null) return true;
                    if (len.* >= buf.len) return false;
                    buf[len.*] = id;
                    len.* += 1;
                    return true;
                }
            }.run;

            for (qseeds) |qs| {
                const cs = validFind(graph, qs.dim_id) orelse return null;
                seeds[slen] = cs;
                slen += 1;
                if (!pushUnique(&t_fwd, &fwd_len, cs) or !pushUnique(&t_bwd, &bwd_len, cs)) {
                    all_varying = true;
                    break;
                }
            }

            const num_classes = graph.class_ids.items.len;
            if (num_classes > 2048) all_varying = true;

            var bwd_cursor: usize = 0;
            var iter_count: usize = 0;
            while (!all_varying and iter_count < 256) : (iter_count += 1) {
                var changed = false;

                // 1. Backward decomposition from constrained classes (`t_bwd`).
                while (!all_varying and bwd_cursor < bwd_len) {
                    const cur = t_bwd[bwd_cursor];
                    bwd_cursor += 1;
                    const cls = graph.getClass(cur);
                    if (cls.nodes.items.len == 0) {
                        all_varying = true;
                        break;
                    }
                    for (cls.nodes.items) |*node| {
                        for (node.children()) |ch| {
                            const fch = validFind(graph, ch) orelse {
                                all_varying = true;
                                break;
                            };
                            if (!isNonConstClass(graph, fch)) continue;
                            const old_b = bwd_len;
                            const old_f = fwd_len;
                            if (!pushUnique(&t_bwd, &bwd_len, fch) or !pushUnique(&t_fwd, &fwd_len, fch)) {
                                all_varying = true;
                                break;
                            }
                            if (bwd_len != old_b or fwd_len != old_f) changed = true;
                        }
                        if (all_varying) break;
                    }
                }
                if (all_varying) break;

                // 2. Forward dataflow + 3. Multi-node equational coupling across live E-Classes.
                for (graph.class_ids.items, graph.class_values.items) |raw_cid, *cls| {
                    const cid = validFind(graph, raw_cid) orelse {
                        all_varying = true;
                        break;
                    };
                    if (cls.nodes.items.len == 0) {
                        all_varying = true;
                        break;
                    }
                    const cls_in_fwd = std.mem.indexOfScalar(Id, t_fwd[0..fwd_len], cid) != null;
                    var any_child_in_fwd = false;
                    for (cls.nodes.items) |*node| {
                        for (node.children()) |ch| {
                            const fch = validFind(graph, ch) orelse {
                                all_varying = true;
                                break;
                            };
                            if (std.mem.indexOfScalar(Id, t_fwd[0..fwd_len], fch) != null) {
                                any_child_in_fwd = true;
                            }
                        }
                        if (all_varying) break;
                    }
                    if (all_varying) break;

                    const non_const_cid = isNonConstClass(graph, cid);
                    if (any_child_in_fwd and non_const_cid and !cls_in_fwd) {
                        if (!pushUnique(&t_fwd, &fwd_len, cid)) {
                            all_varying = true;
                            break;
                        }
                        changed = true;
                    }

                    if (cls.nodes.items.len >= 2 and (cls_in_fwd or any_child_in_fwd)) {
                        if (!isPureIdenticalAffineClass(graph, cls)) {
                            if (non_const_cid) {
                                const old_b = bwd_len;
                                const old_f = fwd_len;
                                if (!pushUnique(&t_bwd, &bwd_len, cid) or !pushUnique(&t_fwd, &fwd_len, cid)) {
                                    all_varying = true;
                                    break;
                                }
                                if (bwd_len != old_b or fwd_len != old_f) changed = true;
                            }
                            for (cls.nodes.items) |*node| {
                                for (node.children()) |ch| {
                                    const fch = validFind(graph, ch) orelse {
                                        all_varying = true;
                                        break;
                                    };
                                    if (!isNonConstClass(graph, fch)) continue;
                                    const old_b = bwd_len;
                                    const old_f = fwd_len;
                                    if (!pushUnique(&t_bwd, &bwd_len, fch) or !pushUnique(&t_fwd, &fwd_len, fch)) {
                                        all_varying = true;
                                        break;
                                    }
                                    if (bwd_len != old_b or fwd_len != old_f) changed = true;
                                }
                                if (all_varying) break;
                            }
                        }
                    }
                    if (all_varying) break;
                }
                if (!changed and bwd_cursor >= bwd_len) break;
            }
            if (iter_count >= 256) all_varying = true;

            // Reject ANY caller `bounds` / `invariant_bounds` entry whose canonical ID equals a
            // quantified seed OR is equationally coupled to `seeds` (e.g., `union_(iter, k)` or
            // `iter = k + 1` with a bound on `k`).
            for (inv_bounds) |ib| {
                const cid = validFind(graph, ib.dim_id) orelse return null;
                if (std.mem.indexOfScalar(Id, seeds[0..slen], cid) != null) return null;
                if (all_varying or std.mem.indexOfScalar(Id, t_fwd[0..fwd_len], cid) != null) {
                    return null;
                }
            }

            // Propagate exact 1-seed modular affine images `s * seed + off (mod 2^W)` forward
            // from `qseeds`, and audit EVERY E-Class in `graph` globally (`[V6-B1]` & `[V6-B2]`).
            if (!checkGlobalEquationalSoundness(graph, qseeds, inv_bounds, all_varying, t_fwd[0..fwd_len])) {
                return null;
            }

            var len: usize = 0;
            for (facts) |f| {
                if (!f.hasAffine()) continue;
                for (f.activeTerms()) |t| {
                    const cid = validFind(graph, t.dim_id) orelse return null;
                    if (std.mem.indexOfScalar(Id, seeds[0..slen], cid) != null) continue;
                    if (std.mem.indexOfScalar(Id, out[0..len], cid) != null) continue;
                    if (all_varying or std.mem.indexOfScalar(Id, t_fwd[0..fwd_len], cid) != null) {
                        if (len >= out.len) return null;
                        out[len] = cid;
                        len += 1;
                    }
                }
            }
            return len;
        }

        pub fn canonicalize(graph: anytype, id: Id) Data {
            if (!graph.clean) return Data.bottom;
            return canonicalizeInner(graph, id);
        }

        fn canonicalizeInner(graph: anytype, id: Id) Data {
            const canon = validFind(graph, id) orelse return Data.bottom;
            const raw = graph.classData(canon).layout;
            if (raw.isBottom()) return Data.bottom;

            var cur = raw.reduce();
            if (cur.isBottom()) return Data.bottom;

            if (!cur.hasAffine()) {
                if (cur.scalar.constantValue() == null) {
                    return Data.selfRoot(canon, cur.scalar);
                }
                return .{ .layout = cur };
            }

            var terms_buf: [MAX_TERMS]AffineTerm = @splat(.{});
            for (cur.activeTerms(), 0..) |t, i| {
                const f = validFind(graph, t.dim_id) orelse return Data.bottom;
                terms_buf[i] = .{ .dim_id = f, .stride = t.stride };
            }
            cur = Domain.LayoutType.fromTermsOffset(terms_buf[0..cur.num_terms], cur.offset, cur.scalar);
            if (cur.isBottom() or !cur.hasAffine()) {
                if (!cur.isBottom() and cur.scalar.constantValue() == null) return Data.selfRoot(canon, cur.scalar);
                return .{ .layout = cur };
            }

            var steps: usize = 0;
            while (steps < 64 and cur.hasAffine()) : (steps += 1) {
                var substituted = false;
                var idx: usize = 0;
                while (idx < cur.num_terms) : (idx += 1) {
                    const t = cur.terms[idx];
                    if (t.dim_id == canon) continue;
                    const bd = graph.classData(t.dim_id).layout;
                    if (bd.isBottom()) return Data.bottom;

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
                        cur = Domain.LayoutType.fromTermsOffset(next_terms[0..w], noff, cur.scalar);
                        substituted = true;
                        break;
                    }

                    if (bd.hasAffine()) {
                        var all_smaller = true;
                        var sub_terms: [MAX_TERMS]AffineTerm = @splat(.{});
                        for (bd.activeTerms(), 0..) |bt, bi| {
                            const fb = validFind(graph, bt.dim_id) orelse return Data.bottom;
                            if (fb.raw() >= t.dim_id.raw()) {
                                all_smaller = false;
                                break;
                            }
                            sub_terms[bi] = .{ .dim_id = fb, .stride = (t.stride *% bt.stride) & Domain.mask };
                        }
                        if (!all_smaller) continue;

                        var rem_terms: [MAX_TERMS]AffineTerm = @splat(.{});
                        var rlen: usize = 0;
                        for (cur.activeTerms(), 0..) |ot, oi| {
                            if (oi == idx) continue;
                            rem_terms[rlen] = ot;
                            rlen += 1;
                        }
                        var sub_count: u8 = bd.num_terms;
                        var sub_copy = sub_terms;
                        Domain.sortAndCompactTerms(&sub_copy, &sub_count);
                        var combined: [2 * MAX_TERMS]AffineTerm = undefined;
                        const clen = Domain.combineAffineTerms(rem_terms[0..rlen], sub_copy[0..sub_count], false, &combined);
                        if (clen <= MAX_TERMS) {
                            const shifted = Scalar.transfer(.mul, Scalar.constant(t.stride), bd.offset, Scalar.top);
                            const noff = Scalar.transfer(.add, cur.offset, shifted, Scalar.top);
                            cur = Domain.LayoutType.fromTermsOffset(combined[0..clen], noff, cur.scalar);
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
            return .{ .layout = cur };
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
            const a = canonicalizeInner(graph, kids[0]);
            const b = if (arity >= 2) canonicalizeInner(graph, kids[1]) else Data.top;
            const c = if (arity == 3) canonicalizeInner(graph, kids[2]) else Data.top;
            return Data.transfer(op, a, b, c);
        }

        pub fn make(graph: anytype, n: *const Language) Data {
            return evalNode(graph, n);
        }

        pub fn merge(a: *Data, b: Data) DidMerge {
            return Data.mergeBoundedInto(a, b);
        }

        fn setUnitSelfRootInPlace(d: *Domain.LayoutType, canon: Id) void {
            d.has_affine = true;
            d.num_terms = 1;
            d.terms = @splat(.{});
            d.terms[0] = .{ .dim_id = canon, .stride = 1 & Domain.mask };
            d.offset = Scalar.constant(0);
        }

        fn clearAffineInPlace(d: *Domain.LayoutType) void {
            d.has_affine = false;
            d.num_terms = 0;
            d.terms = @splat(.{});
            d.offset = Scalar.top;
        }

        fn compactLocalTerms(terms: *[MAX_TERMS]AffineTerm, count: *u8) void {
            var n: usize = @min(@as(usize, count.*), MAX_TERMS);
            var w: usize = 0;
            for (terms[0..n]) |t| {
                const s = t.stride & Domain.mask;
                if (t.dim_id != Id.invalid and s != 0) {
                    terms[w] = .{ .dim_id = t.dim_id, .stride = s };
                    w += 1;
                }
            }
            n = w;
            var i: usize = 1;
            while (i < n) : (i += 1) {
                const key = terms[i];
                var j = i;
                while (j > 0 and terms[j - 1].dim_id.raw() > key.dim_id.raw()) : (j -= 1) {
                    terms[j] = terms[j - 1];
                }
                terms[j] = key;
            }
            var out_len: usize = 0;
            var k: usize = 0;
            while (k < n) {
                const dim = terms[k].dim_id;
                var sum_s: u64 = terms[k].stride & Domain.mask;
                k += 1;
                while (k < n and terms[k].dim_id == dim) : (k += 1) {
                    sum_s = (sum_s +% terms[k].stride) & Domain.mask;
                }
                if (sum_s != 0) {
                    terms[out_len] = .{ .dim_id = dim, .stride = sum_s };
                    out_len += 1;
                }
            }
            var z = out_len;
            while (z < MAX_TERMS) : (z += 1) terms[z] = .{};
            count.* = @intCast(out_len);
        }

        pub fn modify(graph: anytype, id: Id) void {
            const canon = validFind(graph, id) orelse return;
            const d_wrap = graph.classDataMut(canon);
            const d = &d_wrap.layout;
            if (d.isBottom()) return;

            if (!d.hasAffine()) {
                if (d.scalar.constantValue() == null) {
                    setUnitSelfRootInPlace(d, canon);
                }
                return;
            }

            var terms_buf: [MAX_TERMS]AffineTerm = @splat(.{});
            var has_self = false;
            var terms_changed = false;
            for (d.activeTerms(), 0..) |t, i| {
                const f = validFind(graph, t.dim_id) orelse {
                    d.* = Domain.LayoutType.bottom;
                    return;
                };
                if (f != t.dim_id) terms_changed = true;
                terms_buf[i] = .{ .dim_id = f, .stride = t.stride };
                if (f == canon) has_self = true;
            }
            const already_unit_self = !terms_changed and d.num_terms == 1 and
                d.terms[0].dim_id == canon and d.terms[0].stride == (1 & Domain.mask);
            if (!terms_changed and (!has_self or already_unit_self)) {
                if (already_unit_self and !d.offset.contains(0)) {
                    d.* = Domain.LayoutType.bottom;
                }
                return;
            }

            // Probe for contradiction only — never overwrite monotonic `d.scalar` / `d.offset` merge history.
            const probe = Domain.LayoutType.fromTermsOffset(terms_buf[0..d.num_terms], d.offset, d.scalar);
            if (probe.isBottom()) {
                d.* = Domain.LayoutType.bottom;
                return;
            }

            var count: u8 = d.num_terms;
            compactLocalTerms(&terms_buf, &count);
            if (count == 0) {
                _ = Scalar.mergeInto(&d.scalar, d.offset);
                if (d.scalar.isBottom()) {
                    d.* = Domain.LayoutType.bottom;
                    return;
                }
                if (d.scalar.constantValue() == null) {
                    setUnitSelfRootInPlace(d, canon);
                } else {
                    clearAffineInPlace(d);
                }
                return;
            }
            if (has_self) {
                if (count == 1 and terms_buf[0].dim_id == canon) {
                    const unit = [1]AffineTerm{.{ .dim_id = canon, .stride = 1 & Domain.mask }};
                    if (Domain.sameDimsStrideContradiction(&unit, Scalar.constant(0), terms_buf[0..1], d.offset)) {
                        d.* = Domain.LayoutType.bottom;
                        return;
                    }
                }
                if (d.scalar.constantValue() == null) {
                    setUnitSelfRootInPlace(d, canon);
                } else {
                    clearAffineInPlace(d);
                }
                return;
            }
            d.terms = terms_buf;
            d.num_terms = count;
        }

        fn canonicalizeBounds(graph: anytype, bounds: []const DimBound, out: []DimBound) ?usize {
            if (bounds.len > out.len) return null;
            for (bounds, 0..) |b, i| {
                const cid = validFind(graph, b.dim_id) orelse return null;
                out[i] = .{ .dim_id = cid, .min = b.min, .extent = b.extent };
            }
            return bounds.len;
        }

        fn collectDimScalars(
            graph: anytype,
            facts: []const Data,
            bounds1: []const DimBound,
            bounds2: []const DimBound,
            extra_dims: []const Id,
            out: *[32]Domain.DimScalar,
        ) ?usize {
            var len: usize = 0;
            const push = struct {
                fn run(g: anytype, arr: *[32]Domain.DimScalar, cur_len: *usize, raw_id: Id) bool {
                    const cid = validFind(g, raw_id) orelse return false;
                    for (arr[0..cur_len.*]) |e| if (e.dim_id == cid) return true;
                    if (cur_len.* >= arr.len) return false;
                    arr[cur_len.*] = .{ .dim_id = cid, .scalar = g.classData(cid).layout.scalar };
                    cur_len.* += 1;
                    return true;
                }
            }.run;
            for (facts) |f| {
                if (f.hasAffine()) {
                    for (f.activeTerms()) |t| if (!push(graph, out, &len, t.dim_id)) return null;
                }
            }
            for (bounds1) |b| if (!push(graph, out, &len, b.dim_id)) return null;
            for (bounds2) |b| if (!push(graph, out, &len, b.dim_id)) return null;
            for (extra_dims) |ed| if (!push(graph, out, &len, ed)) return null;
            return len;
        }

        /// Queries wrapping-sound loop-carried dependence between `first_addr` (at iter `k`) and
        /// `second_addr` (at iter `k + d`) across `d in [query.min_dist, query.max_dist]`.
        pub fn analyzeLoopCarriedDependence(
            graph: anytype,
            first_addr: Id,
            first_kind: AccessKind,
            len_first: u64,
            second_addr: Id,
            second_kind: AccessKind,
            len_second: u64,
            query: LoopDepQuery,
            bounds: []const DimBound,
        ) LoopDepVerdict {
            const dk = DepKind.fromKinds(first_kind, second_kind);
            if (!graph.clean) {
                return .{ .independent = false, .dep_kind = dk, .proven_safe_up_to = 0, .is_bottom = true };
            }
            var b_buf: [16]DimBound = undefined;
            const blen = canonicalizeBounds(graph, bounds, &b_buf) orelse {
                return .{ .independent = false, .dep_kind = dk, .proven_safe_up_to = 0, .is_bottom = true };
            };
            var q = query;
            q.loop.iter_dim = validFind(graph, q.loop.iter_dim) orelse {
                return .{ .independent = false, .dep_kind = dk, .proven_safe_up_to = 0, .is_bottom = true };
            };
            if (!Domain.validateLoopSpec(q.loop)) {
                return .{ .independent = false, .dep_kind = dk, .proven_safe_up_to = 0, .is_bottom = true };
            }
            const qseeds = [_]QuantifiedSeed{
                .{ .dim_id = q.loop.iter_dim, .q_min = q.loop.min_iter, .q_step = q.loop.step, .q_count = q.loop.trip_count },
            };
            if (!validateQuantifiedSeeds(graph, &qseeds)) {
                return .{ .independent = false, .dep_kind = dk, .proven_safe_up_to = 0, .is_bottom = true };
            }

            const d1 = canonicalize(graph, first_addr);
            const d2 = canonicalize(graph, second_addr);
            if (d1.isBottom() or d2.isBottom()) {
                return .{ .independent = false, .dep_kind = dk, .proven_safe_up_to = 0, .is_bottom = true };
            }
            var ds_buf: [32]Domain.DimScalar = undefined;
            const dslen = collectDimScalars(graph, &.{ d1, d2 }, b_buf[0..blen], &.{}, &.{q.loop.iter_dim}, &ds_buf) orelse {
                return .{ .independent = false, .dep_kind = dk, .proven_safe_up_to = 0, .is_bottom = true };
            };
            var var_buf: [64]Id = undefined;
            const vlen = collectVaryingDims(graph, &.{ d1, d2 }, &qseeds, b_buf[0..blen], &var_buf) orelse {
                return .{ .independent = false, .dep_kind = dk, .proven_safe_up_to = 0, .is_bottom = true };
            };
            return Domain.analyzeLoopCarriedDependenceFactsWithVarying(
                d1,
                first_kind,
                len_first,
                d2,
                second_kind,
                len_second,
                q,
                b_buf[0..blen],
                ds_buf[0..dslen],
                var_buf[0..vlen],
            );
        }

        pub fn proveLoopCarriedIndependent(
            graph: anytype,
            first_addr: Id,
            first_kind: AccessKind,
            len_first: u64,
            second_addr: Id,
            second_kind: AccessKind,
            len_second: u64,
            query: LoopDepQuery,
            bounds: []const DimBound,
        ) bool {
            return analyzeLoopCarriedDependence(
                graph,
                first_addr,
                first_kind,
                len_first,
                second_addr,
                second_kind,
                len_second,
                query,
                bounds,
            ).independent;
        }

        /// Queries circular ring-buffer `(iter mod S)` producer-write vs consumer-read disjointness.
        pub fn analyzeRingBufferDisjointness(
            graph: anytype,
            prod_addr: Id,
            len_prod: u64,
            cons_addr: Id,
            len_cons: u64,
            spec: RingBufferSpec,
            tile_bounds: []const DimBound,
            invariant_bounds: []const DimBound,
        ) RingBufferVerdict {
            if (!graph.clean) return .{ .disjoint = false, .is_bottom = true };
            var tb_buf: [16]DimBound = undefined;
            var ib_buf: [16]DimBound = undefined;
            const tblen = canonicalizeBounds(graph, tile_bounds, &tb_buf) orelse return .{ .disjoint = false, .is_bottom = true };
            const iblen = canonicalizeBounds(graph, invariant_bounds, &ib_buf) orelse return .{ .disjoint = false, .is_bottom = true };
            var sp = spec;
            sp.slot_dim = validFind(graph, sp.slot_dim) orelse return .{ .disjoint = false, .is_bottom = true };
            if (sp.num_stages == 0 or @as(u128, sp.num_stages) > Domain.period or sp.max_lag < sp.min_lag) {
                return .{ .disjoint = false, .is_bottom = true };
            }

            var qseeds: [17]QuantifiedSeed = undefined;
            qseeds[0] = .{ .dim_id = sp.slot_dim, .q_min = 0, .q_step = 1, .q_count = sp.num_stages };
            var slen: usize = 1;
            for (tb_buf[0..tblen]) |tb| {
                if (tb.dim_id == sp.slot_dim) return .{ .disjoint = false, .is_bottom = true };
                if (Domain.scalarFromBound(tb) == null) return .{ .disjoint = false, .is_bottom = true };
                // [V5-B4] Reject ANY duplicate canonical `dim_id` in `tile_bounds` (e.g. `union_(tx, ty)`)!
                for (qseeds[1..slen]) |existing| {
                    if (existing.dim_id == tb.dim_id) {
                        return .{ .disjoint = false, .is_bottom = true };
                    }
                }
                qseeds[slen] = .{ .dim_id = tb.dim_id, .q_min = tb.min, .q_step = 1, .q_count = tb.extent };
                slen += 1;
            }
            if (!validateQuantifiedSeeds(graph, qseeds[0..slen])) {
                return .{ .disjoint = false, .is_bottom = true };
            }

            const dp = canonicalize(graph, prod_addr);
            const dc = canonicalize(graph, cons_addr);
            if (dp.isBottom() or dc.isBottom()) return .{ .disjoint = false, .is_bottom = true };

            var ds_buf: [32]Domain.DimScalar = undefined;
            const dslen = collectDimScalars(graph, &.{ dp, dc }, tb_buf[0..tblen], ib_buf[0..iblen], &.{sp.slot_dim}, &ds_buf) orelse {
                return .{ .disjoint = false, .is_bottom = true };
            };
            var var_buf: [64]Id = undefined;
            const vlen = collectVaryingDims(graph, &.{ dp, dc }, qseeds[0..slen], ib_buf[0..iblen], &var_buf) orelse {
                return .{ .disjoint = false, .is_bottom = true };
            };
            return Domain.analyzeRingBufferDisjointnessFactsWithVarying(
                dp,
                len_prod,
                dc,
                len_cons,
                sp,
                tb_buf[0..tblen],
                ib_buf[0..iblen],
                ds_buf[0..dslen],
                var_buf[0..vlen],
            );
        }

        pub fn proveRingBufferDisjoint(
            graph: anytype,
            prod_addr: Id,
            len_prod: u64,
            cons_addr: Id,
            len_cons: u64,
            spec: RingBufferSpec,
            tile_bounds: []const DimBound,
            invariant_bounds: []const DimBound,
        ) bool {
            return analyzeRingBufferDisjointness(
                graph,
                prod_addr,
                len_prod,
                cons_addr,
                len_cons,
                spec,
                tile_bounds,
                invariant_bounds,
            ).disjoint;
        }

        fn resolveAccesses(
            graph: anytype,
            accesses: []const LoopAccess,
            out_facts: *[16]Domain.AccessFact,
            out_datas: *[16]Data,
        ) ?usize {
            if (!graph.clean) return null;
            if (accesses.len > out_facts.len) return null;
            for (accesses, 0..) |acc, i| {
                const d = canonicalize(graph, acc.addr);
                if (d.isBottom()) return null;
                out_datas[i] = d;
                out_facts[i] = .{ .fact = d, .kind = acc.kind, .len = acc.len };
            }
            return accesses.len;
        }

        pub fn proveUnrollByULegal(
            graph: anytype,
            accesses: []const LoopAccess,
            loop: LoopSpec,
            unroll_factor: u64,
            bounds: []const DimBound,
        ) LoopTransformVerdict {
            if (!graph.clean) return .{ .legal = false, .is_bottom = true };
            var af_buf: [16]Domain.AccessFact = undefined;
            var d_buf: [16]Data = undefined;
            const alen = resolveAccesses(graph, accesses, &af_buf, &d_buf) orelse return .{ .legal = false, .is_bottom = true };
            var b_buf: [16]DimBound = undefined;
            const blen = canonicalizeBounds(graph, bounds, &b_buf) orelse return .{ .legal = false, .is_bottom = true };
            var lp = loop;
            lp.iter_dim = validFind(graph, lp.iter_dim) orelse return .{ .legal = false, .is_bottom = true };
            if (!Domain.validateLoopSpec(lp) or unroll_factor == 0 or @as(u128, unroll_factor) > Domain.period) {
                return .{ .legal = false, .is_bottom = true };
            }
            const qseeds = [_]QuantifiedSeed{
                .{ .dim_id = lp.iter_dim, .q_min = lp.min_iter, .q_step = lp.step, .q_count = lp.trip_count },
            };
            if (!validateQuantifiedSeeds(graph, &qseeds)) {
                return .{ .legal = false, .is_bottom = true };
            }
            var ds_buf: [32]Domain.DimScalar = undefined;
            const dslen = collectDimScalars(graph, d_buf[0..alen], b_buf[0..blen], &.{}, &.{lp.iter_dim}, &ds_buf) orelse {
                return .{ .legal = false, .is_bottom = true };
            };
            var var_buf: [64]Id = undefined;
            const vlen = collectVaryingDims(graph, d_buf[0..alen], &qseeds, b_buf[0..blen], &var_buf) orelse {
                return .{ .legal = false, .is_bottom = true };
            };
            return Domain.proveUnrollByULegalFactsWithVarying(af_buf[0..alen], lp, unroll_factor, b_buf[0..blen], ds_buf[0..dslen], var_buf[0..vlen]);
        }

        pub fn proveLoopInterchangeLegal(
            graph: anytype,
            accesses: []const LoopAccess,
            outer: LoopSpec,
            inner: LoopSpec,
            bounds: []const DimBound,
        ) LoopTransformVerdict {
            if (!graph.clean) return .{ .legal = false, .is_bottom = true };
            var af_buf: [16]Domain.AccessFact = undefined;
            var d_buf: [16]Data = undefined;
            const alen = resolveAccesses(graph, accesses, &af_buf, &d_buf) orelse return .{ .legal = false, .is_bottom = true };
            var b_buf: [16]DimBound = undefined;
            const blen = canonicalizeBounds(graph, bounds, &b_buf) orelse return .{ .legal = false, .is_bottom = true };
            var o = outer;
            var i = inner;
            o.iter_dim = validFind(graph, o.iter_dim) orelse return .{ .legal = false, .is_bottom = true };
            i.iter_dim = validFind(graph, i.iter_dim) orelse return .{ .legal = false, .is_bottom = true };
            if (!Domain.validateLoopSpec(o) or !Domain.validateLoopSpec(i) or o.iter_dim == i.iter_dim) {
                return .{ .legal = false, .is_bottom = true };
            }
            const qseeds = [_]QuantifiedSeed{
                .{ .dim_id = o.iter_dim, .q_min = o.min_iter, .q_step = o.step, .q_count = o.trip_count },
                .{ .dim_id = i.iter_dim, .q_min = i.min_iter, .q_step = i.step, .q_count = i.trip_count },
            };
            if (!validateQuantifiedSeeds(graph, &qseeds)) {
                return .{ .legal = false, .is_bottom = true };
            }
            var ds_buf: [32]Domain.DimScalar = undefined;
            const dslen = collectDimScalars(graph, d_buf[0..alen], b_buf[0..blen], &.{}, &.{ o.iter_dim, i.iter_dim }, &ds_buf) orelse {
                return .{ .legal = false, .is_bottom = true };
            };
            var var_buf: [64]Id = undefined;
            const vlen = collectVaryingDims(graph, d_buf[0..alen], &qseeds, b_buf[0..blen], &var_buf) orelse {
                return .{ .legal = false, .is_bottom = true };
            };
            return Domain.proveLoopInterchangeLegalFactsWithVarying(af_buf[0..alen], o, i, b_buf[0..blen], ds_buf[0..dslen], var_buf[0..vlen]);
        }

        pub fn proveLoopTilingLegal(
            graph: anytype,
            accesses: []const LoopAccess,
            outer: LoopSpec,
            inner: LoopSpec,
            tile_outer: u64,
            tile_inner: u64,
            bounds: []const DimBound,
        ) LoopTransformVerdict {
            if (!graph.clean) return .{ .legal = false, .is_bottom = true };
            var af_buf: [16]Domain.AccessFact = undefined;
            var d_buf: [16]Data = undefined;
            const alen = resolveAccesses(graph, accesses, &af_buf, &d_buf) orelse return .{ .legal = false, .is_bottom = true };
            var b_buf: [16]DimBound = undefined;
            const blen = canonicalizeBounds(graph, bounds, &b_buf) orelse return .{ .legal = false, .is_bottom = true };
            var o = outer;
            var i = inner;
            o.iter_dim = validFind(graph, o.iter_dim) orelse return .{ .legal = false, .is_bottom = true };
            i.iter_dim = validFind(graph, i.iter_dim) orelse return .{ .legal = false, .is_bottom = true };
            if (tile_outer == 0 or tile_inner == 0 or !Domain.validateLoopSpec(o) or !Domain.validateLoopSpec(i) or o.iter_dim == i.iter_dim) {
                return .{ .legal = false, .is_bottom = true };
            }
            const qseeds = [_]QuantifiedSeed{
                .{ .dim_id = o.iter_dim, .q_min = o.min_iter, .q_step = o.step, .q_count = o.trip_count },
                .{ .dim_id = i.iter_dim, .q_min = i.min_iter, .q_step = i.step, .q_count = i.trip_count },
            };
            if (!validateQuantifiedSeeds(graph, &qseeds)) {
                return .{ .legal = false, .is_bottom = true };
            }
            var ds_buf: [32]Domain.DimScalar = undefined;
            const dslen = collectDimScalars(graph, d_buf[0..alen], b_buf[0..blen], &.{}, &.{ o.iter_dim, i.iter_dim }, &ds_buf) orelse {
                return .{ .legal = false, .is_bottom = true };
            };
            var var_buf: [64]Id = undefined;
            const vlen = collectVaryingDims(graph, d_buf[0..alen], &qseeds, b_buf[0..blen], &var_buf) orelse {
                return .{ .legal = false, .is_bottom = true };
            };
            return Domain.proveLoopTilingLegalFactsWithVarying(af_buf[0..alen], o, i, tile_outer, tile_inner, b_buf[0..blen], ds_buf[0..dslen], var_buf[0..vlen]);
        }
    };
}

pub fn LoopDependenceAnalysis(comptime Language: type, comptime Adapter: type) type {
    return LoopDependenceAnalysisWidth(64, Language, Adapter);
}
