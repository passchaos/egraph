//! G38 wrapping-sound 64-bit relational affine (`scale * base + offset mod 2^W`)
//! and pointer-disjointness analysis for E-Graphs.
//!
//! Tracks canonical `(base_id, scale, offset_facts)` relative to canonical E-Class
//! representatives alongside full non-relational `ModularStride x KnownBits x IntRange`
//! facts. All arithmetic is strictly wrapping-sound modulo `2^W`, supporting
//! algebraic base cancellation (`(base + c1) - (base + c2)`), circular/linear
//! wrapping-safe alias disjointness (`proveNoAliasWrappingSafe`), and relative
//! modular alignment (`proveRelativeAlignment`).
//!
//! Lattice height is strictly finite under cyclic E-Graphs:
//! - Non-relational `scalar` uses G37's bounded merge (<= 649 transitions for 64-bit).
//! - Relational `base` only moves from `invalid -> valid` or strictly decreases in
//!   canonical `Id` (`base' < base`; non-constant self-roots have `base == self_id`,
//!   while merging a constant class with a higher-ID symbolic class can transiently carry `base > canon` before canonicalization).
//! - For a fixed `base`, `scale` transitions at most once (non-1 -> 1), preventing
//!   cyclic scale countdown, and `offset` uses G37's bounded merge (<= 649 steps).
//! - Identical merges short-circuit with `DidMerge.none` (`a_changed == false`).

const std = @import("std");
const kb = @import("known_bits_analysis.zig");
const mod64 = @import("modular_stride_analysis.zig");
const DidMerge = @import("analysis.zig").DidMerge;
const Id = @import("id.zig").Id;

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

fn residueSigned(value: i128, m: u128) u128 {
    if (m == 0) return @intCast(value);
    const mm: i128 = @intCast(m);
    const r = @mod(value, mm);
    return @intCast(r);
}

fn modInverse(a_: u64, m: u64) u64 {
    if (m == 1) return 0;
    var a: i128 = a_;
    var b: i128 = m;
    var x: i128 = 1;
    var y: i128 = 0;
    while (b != 0) {
        const q = @divTrunc(a, b);
        const r = a - q * b;
        a = b;
        b = r;
        const z = x - q * y;
        x = y;
        y = z;
    }
    return @intCast(@mod(x, @as(i128, m)));
}

pub const Op = enum {
    unknown,
    constant,
    add,
    sub,
    neg,
    mul,
    bit_and,
    bit_or,
    bit_xor,
    bit_not,
    shl,
    lshr,
    ashr,
    umin,
    umax,
    smin,
    smax,
    select,
};

fn toKbOp(op: Op) kb.Op {
    return switch (op) {
        .mul, .neg => .unknown,
        inline else => |tag| @field(kb.Op, @tagName(tag)),
    };
}

/// Width-generic modular congruence lattice over `0..2^width - 1`.
pub fn ModularStride(comptime width: u7) type {
    if (width == 0 or width > 64) @compileError("word width must be 1..64");
    return struct {
        const Self = @This();
        pub const mask: u64 = std.math.maxInt(u64) >> @as(u6, 64 - width);
        pub const period: u128 = @as(u128, 1) << width;

        modulus: u64 = 1,
        residue: u64 = 0,
        is_bottom: bool = false,

        pub const top: Self = .{};
        pub const bottom: Self = .{ .is_bottom = true };

        pub fn constant(v_: u64) Self {
            return .{ .modulus = 0, .residue = v_ & mask };
        }

        pub fn canonical(self: Self) Self {
            if (self.is_bottom) return bottom;
            if (self.modulus == 0) return .{ .modulus = 0, .residue = self.residue & mask };
            const r = self.residue % self.modulus;
            if (r > mask) return bottom;
            if (@as(u128, self.modulus) > mask) return constant(r);
            return .{ .modulus = self.modulus, .residue = r };
        }

        pub fn contains(self: Self, v: u64) bool {
            if (self.is_bottom or (v & ~mask) != 0) return false;
            return if (self.modulus == 0) v == (self.residue & mask) else (v % self.modulus) == (self.residue % self.modulus);
        }

        pub fn join(a_: Self, b_: Self) Self {
            const a = a_.canonical();
            const b = b_.canonical();
            if (a.is_bottom) return b;
            if (b.is_bottom) return a;
            const diff = if (a.residue >= b.residue) a.residue - b.residue else b.residue - a.residue;
            const m: u64 = @intCast(gcdU128(gcdU128(a.modulus, b.modulus), diff));
            return (Self{ .modulus = m, .residue = if (m == 0) a.residue else a.residue % m }).canonical();
        }

        pub fn meet(a_: Self, b_: Self) Self {
            const a = a_.canonical();
            const b = b_.canonical();
            if (a.is_bottom or b.is_bottom) return bottom;
            if (a.modulus == 0) return if (b.contains(a.residue)) a else bottom;
            if (b.modulus == 0) return if (a.contains(b.residue)) b else bottom;
            const g: u64 = @intCast(gcdU128(a.modulus, b.modulus));
            const diff: i128 = @as(i128, b.residue) - a.residue;
            if (@mod(diff, @as(i128, g)) != 0) return bottom;
            const bm = b.modulus / g;
            const am = a.modulus / g;
            const normalized = residueSigned(@divExact(diff, @as(i128, g)), bm);
            const k: u128 = if (bm == 1) 0 else (normalized * modInverse(am % bm, bm)) % bm;
            const lcm: u128 = @as(u128, a.modulus) * bm;
            const r = (@as(u128, a.residue) + @as(u128, a.modulus) * k) % lcm;
            if (r > mask) return bottom;
            if (lcm > mask) return constant(@intCast(r));
            return .{ .modulus = @intCast(lcm), .residue = @intCast(r) };
        }

        pub fn fromWide(m: u128, r: u128) Self {
            if (m == 0) return constant(@truncate(r));
            const rr = r % m;
            if (rr > mask) return bottom;
            if (m > mask) return constant(@intCast(rr));
            return .{ .modulus = @intCast(m), .residue = @intCast(rr) };
        }
    };
}

/// Width-generic reduced product of `ModularStride(width)` and `KnownBitsRange(width)`.
/// Mirrors G37's `ModularStrideRange64` identically for `width == 64` while enabling
/// exhaustive 4-bit verification of the exact same transfer and reduction logic.
pub fn ModularStrideRange(comptime width: u7) type {
    if (width == 0 or width > 64) @compileError("word width must be 1..64");
    const BitsRange = kb.ReducedProduct(width);
    const Stride = ModularStride(width);
    return struct {
        const Self = @This();
        pub const mask: u64 = BitsRange.mask;
        pub const period: u128 = @as(u128, 1) << width;

        facts: BitsRange = BitsRange.top,
        stride: Stride = Stride.top,

        pub const top: Self = .{};
        pub const bottom: Self = .{ .facts = BitsRange.bottom, .stride = Stride.bottom };

        pub fn constant(v: u64) Self {
            return .{ .facts = BitsRange.constant(v), .stride = Stride.constant(v) };
        }

        pub fn isBottom(self: Self) bool {
            return self.facts.is_bottom or self.stride.is_bottom;
        }

        pub fn contains(self: Self, v: u64) bool {
            return !self.isBottom() and self.facts.contains(v) and self.stride.contains(v);
        }

        pub fn constantValue(self: Self) ?u64 {
            if (self.isBottom()) return null;
            return self.facts.constantValue();
        }

        pub fn effectiveStride(self: Self) Stride {
            if (self.isBottom()) return Stride.bottom;
            if (self.facts.constantValue()) |v| return self.stride.meet(Stride.constant(v));
            const low = self.facts.fixedLowBits();
            const extra = if (low.count >= width)
                Stride.constant(low.residue)
            else
                Stride{ .modulus = @as(u64, 1) << @as(u6, @intCast(low.count)), .residue = low.residue };
            return self.stride.meet(extra);
        }

        fn endpoints(s: Stride, lo: u64, hi: u64) ?struct { lo: u64, hi: u64 } {
            if (s.is_bottom or lo > hi) return null;
            if (s.modulus == 0) return if (s.residue >= lo and s.residue <= hi) .{ .lo = s.residue, .hi = s.residue } else null;
            const m: u128 = s.modulus;
            const r: u128 = s.residue;
            const first = r + (if (lo > r) (@as(u128, lo) - r + m - 1) / m else 0) * m;
            if (first > hi) return null;
            const last = r + ((@as(u128, hi) - r) / m) * m;
            return .{ .lo = @intCast(first), .hi = @intCast(last) };
        }

        fn unsignedFromSigned(v: i64) u64 {
            return @intCast(@as(i128, v) + (if (v < 0) @as(i128, @intCast(period)) else 0));
        }

        pub fn reduce(input: Self) Self {
            if (input.isBottom()) return bottom;
            if (std.meta.eql(input, top)) return top;
            var out = input;
            out.stride = out.stride.canonical();
            if (out.stride.is_bottom) return bottom;
            if (out.facts.constantValue()) |v| {
                const fc = out.facts.reduce();
                if (fc.is_bottom or !out.stride.contains(v)) return bottom;
                return .{ .facts = fc, .stride = out.stride };
            }
            if (!std.meta.eql(out.facts, BitsRange.top)) {
                out.facts = out.facts.reduce();
                if (out.isBottom()) return bottom;
            }
            for (0..3) |_| {
                const s = out.effectiveStride();
                if (s.is_bottom) return bottom;
                if (s.modulus == 1) break;
                if (s.modulus == 0) {
                    out.facts = out.facts.meet(BitsRange.constant(s.residue));
                    if (out.isBottom()) return bottom;
                    return out;
                }
                const zeros: u7 = @intCast(@ctz(s.modulus));
                const low_mask: u64 = if (zeros == 0) 0 else if (zeros >= width) mask else (@as(u64, 1) << @as(u6, @intCast(zeros))) - 1;
                var tightened = out.facts;
                tightened.bits.ones |= s.residue & low_mask;
                tightened.bits.zeros |= (~s.residue) & low_mask;
                tightened = tightened.reduce();
                if (tightened.is_bottom) return bottom;
                const end = endpoints(s, tightened.range.umin, tightened.range.umax) orelse return bottom;
                tightened.range.umin = end.lo;
                tightened.range.umax = end.hi;

                const sign_bit = @as(u64, 1) << @as(u6, @intCast(width - 1));
                var smin: i64 = BitsRange.signed_max;
                var smax: i64 = BitsRange.signed_min;
                var found = false;
                if (tightened.range.smax >= 0) {
                    const lo = @max(end.lo, @as(u64, @intCast(@max(0, tightened.range.smin))));
                    const hi = @min(end.hi, @as(u64, @intCast(tightened.range.smax)));
                    if (endpoints(s, lo, hi)) |e| {
                        smin = @min(smin, BitsRange.signed(e.lo));
                        smax = @max(smax, BitsRange.signed(e.hi));
                        found = true;
                    }
                }
                if (tightened.range.smin < 0) {
                    const lo = @max(end.lo, unsignedFromSigned(tightened.range.smin));
                    const hi = @min(end.hi, unsignedFromSigned(@min(-1, tightened.range.smax)));
                    if (lo >= sign_bit) {
                        if (endpoints(s, lo, hi)) |e| {
                            smin = @min(smin, BitsRange.signed(e.lo));
                            smax = @max(smax, BitsRange.signed(e.hi));
                            found = true;
                        }
                    }
                }
                if (!found) return bottom;
                tightened.range.smin = smin;
                tightened.range.smax = smax;
                const old = out.facts;
                out.facts = tightened.reduce();
                if (out.isBottom()) return bottom;
                if (std.meta.eql(old, out.facts)) break;
            }
            return out;
        }

        pub fn meet(a: Self, b: Self) Self {
            if (a.isBottom() or b.isBottom()) return bottom;
            return (Self{
                .facts = a.facts.meet(b.facts),
                .stride = a.effectiveStride().meet(b.effectiveStride()),
            }).reduce();
        }

        pub fn join(a: Self, b: Self) Self {
            if (a.isBottom()) return b.reduce();
            if (b.isBottom()) return a.reduce();
            return (Self{
                .facts = a.facts.join(b.facts),
                .stride = a.effectiveStride().join(b.effectiveStride()),
            }).reduce();
        }

        pub fn isAligned(self: Self, alignment: u64) bool {
            if (self.isBottom() or alignment == 0) return false;
            const s = self.effectiveStride();
            if (s.is_bottom) return false;
            return (s.residue % alignment) == 0 and
                (s.modulus == 0 or (s.modulus % alignment) == 0);
        }

        pub fn transfer(op: Op, a_: Self, b_: Self, c_: Self) Self {
            if (op == .unknown) return top;
            const a = a_.reduce();
            if (op == .constant) return a;
            if (a.isBottom()) return bottom;
            if (op == .neg) return transfer(.sub, constant(0), a, top);
            const b = if (op != .bit_not) b_.reduce() else top;
            if (op != .bit_not and b.isBottom()) return bottom;
            const c = if (op == .select) c_.reduce() else top;
            if (op == .select and c.isBottom()) return bottom;
            if (op == .select) {
                return if (a.facts.knownNonZero()) b else if (a.facts.constantValue() == 0) c else b.join(c);
            }
            if (op != .bit_not and std.meta.eql(a, top) and std.meta.eql(b, top)) {
                return top;
            }
            if ((op == .shl or op == .lshr or op == .ashr) and std.meta.eql(a, top) and b.contains(0)) {
                return top;
            }
            var out = Self{ .facts = BitsRange.transfer(toKbOp(op), a.facts, b.facts, c.facts) };
            const sa = a.effectiveStride();
            const sb = b.effectiveStride();
            switch (op) {
                .add, .sub => {
                    const nowrap = if (op == .add)
                        @as(u128, a.facts.range.umax) + b.facts.range.umax <= mask
                    else
                        a.facts.range.umin >= b.facts.range.umax;
                    var m = gcdU128(sa.modulus, sb.modulus);
                    if (!nowrap) m = gcdU128(m, period);
                    const val: i128 = if (op == .add)
                        @as(i128, sa.residue) + sb.residue
                    else
                        @as(i128, sa.residue) - sb.residue;
                    out.stride = Stride.fromWide(m, if (m == 0) residueSigned(val, period) else residueSigned(val, m));
                },
                .mul => {
                    const lo = @as(u128, a.facts.range.umin) * b.facts.range.umin;
                    const hi = @as(u128, a.facts.range.umax) * b.facts.range.umax;
                    const nowrap = hi <= mask;
                    var m = gcdU128(
                        @as(u128, sa.modulus) * sb.modulus,
                        gcdU128(@as(u128, sa.modulus) * sb.residue, @as(u128, sb.modulus) * sa.residue),
                    );
                    if (!nowrap) m = gcdU128(m, period);
                    out.stride = Stride.fromWide(m, (@as(u128, sa.residue) * sb.residue) % period);
                    out.facts = BitsRange.top;
                    if (nowrap) {
                        out.facts.range.umin = @intCast(lo);
                        out.facts.range.umax = @intCast(hi);
                    }
                },
                .shl => {
                    if (b.facts.constantValue()) |s| {
                        if (s >= width) return constant(0);
                        return transfer(.mul, a, constant(@as(u64, 1) << @as(u6, @intCast(s))), top);
                    }
                },
                .lshr => {
                    if (b.facts.constantValue()) |s| {
                        if (s >= width) return constant(0);
                        const shift: u6 = @intCast(s);
                        const divisor = @as(u64, 1) << shift;
                        if (sa.modulus == 0) {
                            out.stride = Stride.constant(sa.residue >> shift);
                        } else if (sa.modulus % divisor == 0) {
                            out.stride = .{ .modulus = sa.modulus / divisor, .residue = sa.residue >> shift };
                        }
                    }
                },
                .umin, .umax, .smin, .smax => out.stride = sa.join(sb),
                else => {},
            }
            return out.reduce();
        }

        pub fn mergeInto(a: *Self, b: Self) DidMerge {
            if (std.meta.eql(a.*, b)) return .none;
            const old = a.*;
            var result = bottom;
            if (!old.isBottom() and !b.isBottom() and !old.effectiveStride().meet(b.effectiveStride()).is_bottom) {
                const s = old.stride.join(b.stride);
                const candidate = (Self{ .facts = old.facts.meet(b.facts), .stride = s }).reduce();
                if (!candidate.isBottom()) {
                    var facts = old.facts;
                    _ = BitsRange.mergeBoundedInto(&facts, candidate.facts);
                    result = .{ .facts = facts, .stride = s };
                }
            }
            a.* = result;
            return .{ .a_changed = !std.meta.eql(old, result), .b_changed = !std.meta.eql(b, result) };
        }

        /// Zero-cost interoperability with G37's `ModularStrideRange64` when `width == 64`.
        pub fn fromModularStrideRange64(src: mod64.ModularStrideRange64) Self {
            comptime std.debug.assert(width == 64);
            if (src.isBottom()) return bottom;
            return (Self{
                .facts = src.facts,
                .stride = .{ .modulus = src.stride.modulus, .residue = src.stride.residue, .is_bottom = src.stride.is_bottom },
            }).reduce();
        }

        pub fn toModularStrideRange64(self: Self) mod64.ModularStrideRange64 {
            comptime std.debug.assert(width == 64);
            if (self.isBottom()) return mod64.ModularStrideRange64.bottom;
            return .{
                .facts = self.facts,
                .stride = .{ .modulus = self.stride.modulus, .residue = self.stride.residue, .is_bottom = self.stride.is_bottom },
            };
        }
    };
}

/// Width-generic wrapping-sound relational affine fact:
/// `value == (scale * base + offset) mod 2^width` AND `value in scalar`.
pub fn RelationalAffine(comptime width: u7) type {
    if (width == 0 or width > 64) @compileError("word width must be 1..64");
    const Scalar = ModularStrideRange(width);
    const BitsRange = kb.ReducedProduct(width);
    return struct {
        const Self = @This();
        pub const ScalarType = Scalar;
        pub const mask: u64 = BitsRange.mask;
        pub const period: u128 = @as(u128, 1) << width;

        /// Non-relational sound facts (`ModularStride x KnownBits x IntRange`).
        scalar: Scalar = Scalar.top,
        /// Canonical base E-Class Id (`Id.invalid` when purely non-relational).
        base: Id = Id.invalid,
        /// Non-zero multiplier mod `2^width` when `base != Id.invalid`; `0` otherwise.
        scale: u64 = 0,
        /// Wrapping offset `delta in Z / 2^width Z` when `base != Id.invalid`.
        offset: Scalar = Scalar.top,
        is_bottom: bool = false,

        pub const top: Self = .{};
        pub const bottom: Self = .{
            .scalar = Scalar.bottom,
            .base = Id.invalid,
            .scale = 0,
            .offset = Scalar.bottom,
            .is_bottom = true,
        };

        pub fn constant(v: u64) Self {
            return .{
                .scalar = Scalar.constant(v),
                .base = Id.invalid,
                .scale = 0,
                .offset = Scalar.top,
                .is_bottom = false,
            };
        }

        pub fn fromScalar(s: Scalar) Self {
            const red = s.reduce();
            if (red.isBottom()) return bottom;
            return .{
                .scalar = red,
                .base = Id.invalid,
                .scale = 0,
                .offset = Scalar.top,
                .is_bottom = false,
            };
        }

        pub fn fromBaseOffset(base: Id, scale_: u64, offset_: Scalar, scalar_: Scalar) Self {
            return (Self{
                .scalar = scalar_,
                .base = base,
                .scale = scale_,
                .offset = offset_,
                .is_bottom = false,
            }).reduce();
        }

        pub fn selfRoot(id: Id, scalar_: Scalar) Self {
            const red = scalar_.reduce();
            if (red.isBottom()) return bottom;
            return .{
                .scalar = red,
                .base = id,
                .scale = 1,
                .offset = Scalar.constant(0),
                .is_bottom = false,
            };
        }

        pub fn isBottom(self: Self) bool {
            return self.is_bottom or self.scalar.isBottom();
        }

        pub fn hasBase(self: Self) bool {
            return !self.isBottom() and self.base != Id.invalid and (self.scale & mask) != 0;
        }

        pub fn constantValue(self: Self) ?u64 {
            if (self.isBottom()) return null;
            return self.scalar.constantValue();
        }

        pub fn containsScalar(self: Self, v: u64) bool {
            return !self.isBottom() and self.scalar.contains(v);
        }

        /// Checks concrete soundness against a valuation where `val` is this class's
        /// value and `base_val` is the value of `self.base` (ignored if `!hasBase()`).
        pub fn containsConcrete(self: Self, val: u64, base_val: u64) bool {
            if (self.isBottom() or (val & ~mask) != 0 or (base_val & ~mask) != 0) return false;
            if (!self.scalar.contains(val)) return false;
            if (self.hasBase()) {
                const base_part = (self.scale *% base_val) & mask;
                const delta = (val -% base_part) & mask;
                if (!self.offset.contains(delta)) return false;
            }
            return true;
        }

        pub fn reduce(input: Self) Self {
            if (input.is_bottom) return bottom;
            var out = input;
            out.scalar = out.scalar.reduce();
            if (out.scalar.isBottom()) return bottom;
            if (out.base == Id.invalid) {
                out.scale = 0;
                out.offset = Scalar.top;
                return out;
            }
            out.scale &= mask;
            out.offset = out.offset.reduce();
            if (out.offset.isBottom()) return bottom;
            if (out.scale == 0) {
                out.scalar = out.scalar.meet(out.offset);
                if (out.scalar.isBottom()) return bottom;
                out.base = Id.invalid;
                out.offset = Scalar.top;
                return out;
            }
            // If `scale` is even, `scale * base` is always divisible by `2^ctz(scale)`.
            // That transfers low-bit / power-of-two modulus knowledge directly into `scalar`!
            const s_tz: u7 = @intCast(@ctz(out.scale));
            if (s_tz > 0 and s_tz < width) {
                const pow2: u64 = @as(u64, 1) << @as(u6, @intCast(s_tz));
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

        fn pickCandidate(
            base1: Id,
            scale1: u64,
            off1: Scalar,
            base2: Id,
            scale2: u64,
            off2: Scalar,
        ) struct { base: Id, scale: u64, offset: Scalar } {
            const s1 = if (base1 != Id.invalid and (scale1 & mask) != 0) offsetScore(off1) else 0;
            const s2 = if (base2 != Id.invalid and (scale2 & mask) != 0) offsetScore(off2) else 0;
            if (s1 == 0 and s2 == 0) return .{ .base = Id.invalid, .scale = 0, .offset = Scalar.top };
            if (s1 > s2) return .{ .base = base1, .scale = scale1 & mask, .offset = off1 };
            if (s2 > s1) return .{ .base = base2, .scale = scale2 & mask, .offset = off2 };
            // Equal informativeness tier: prefer narrower unsigned offset span, then smaller base Id.
            const span1: u128 = @as(u128, off1.facts.range.umax) - off1.facts.range.umin;
            const span2: u128 = @as(u128, off2.facts.range.umax) - off2.facts.range.umin;
            if (span1 < span2) return .{ .base = base1, .scale = scale1 & mask, .offset = off1 };
            if (span2 < span1) return .{ .base = base2, .scale = scale2 & mask, .offset = off2 };
            if (base1.raw() <= base2.raw()) {
                return .{ .base = base1, .scale = scale1 & mask, .offset = off1 };
            }
            return .{ .base = base2, .scale = scale2 & mask, .offset = off2 };
        }

        /// Wrapping-sound abstract transfer over already-canonicalized operands.
        /// Callers in an E-Graph must canonicalize `a.base` and `b.base` via `find()`
        /// (and transitive dereference) before invoking `transfer`.
        pub fn transfer(op: Op, a_: Self, b_: Self, c_: Self) Self {
            if (op == .unknown) return top;
            const a = a_.reduce();
            if (op == .constant) return a;
            if (a.isBottom()) return bottom;
            if (op == .neg) {
                const sc = Scalar.transfer(.neg, a.scalar, Scalar.top, Scalar.top);
                if (a.hasBase()) {
                    const ns = (0 -% a.scale) & mask;
                    const noff = Scalar.transfer(.neg, a.offset, Scalar.top, Scalar.top);
                    return fromBaseOffset(a.base, ns, noff, sc);
                }
                return fromScalar(sc);
            }
            if (op == .bit_not) {
                const sc = Scalar.transfer(.bit_not, a.scalar, Scalar.top, Scalar.top);
                if (a.hasBase()) {
                    // Two's complement identity: `~x == (-x - 1) mod 2^W`.
                    const ns = (0 -% a.scale) & mask;
                    const noff = Scalar.transfer(.bit_not, a.offset, Scalar.top, Scalar.top);
                    return fromBaseOffset(a.base, ns, noff, sc);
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
                if (b.hasBase() and c.hasBase() and b.base == c.base and b.scale == c.scale) {
                    return fromBaseOffset(b.base, b.scale, b.offset.join(c.offset), sc);
                }
                return fromScalar(sc);
            }

            const sc = Scalar.transfer(op, a.scalar, b.scalar, c.scalar);
            if (sc.isBottom()) return bottom;

            switch (op) {
                .add, .sub => {
                    const is_add = (op == .add);
                    if (a.hasBase() and b.hasBase() and a.base == b.base) {
                        const ns = (if (is_add) (a.scale +% b.scale) else (a.scale -% b.scale)) & mask;
                        const noff = Scalar.transfer(op, a.offset, b.offset, Scalar.top);
                        if (ns == 0) {
                            // Exact algebraic base cancellation!
                            return fromScalar(sc.meet(noff));
                        }
                        return fromBaseOffset(a.base, ns, noff, sc);
                    }
                    // Either one operand has no base, or they have distinct bases:
                    // evaluate both single-base projections and keep the most informative one.
                    var b1: Id = Id.invalid;
                    var s1: u64 = 0;
                    var o1: Scalar = Scalar.top;
                    if (a.hasBase()) {
                        b1 = a.base;
                        s1 = a.scale;
                        o1 = Scalar.transfer(op, a.offset, b.scalar, Scalar.top);
                    }
                    var b2: Id = Id.invalid;
                    var s2: u64 = 0;
                    var o2: Scalar = Scalar.top;
                    if (b.hasBase()) {
                        b2 = b.base;
                        s2 = if (is_add) b.scale else (0 -% b.scale) & mask;
                        o2 = if (is_add)
                            Scalar.transfer(.add, b.offset, a.scalar, Scalar.top)
                        else
                            Scalar.transfer(.sub, a.scalar, b.offset, Scalar.top);
                    }
                    const chosen = pickCandidate(b1, s1, o1, b2, s2, o2);
                    if (chosen.base != Id.invalid) {
                        return fromBaseOffset(chosen.base, chosen.scale, chosen.offset, sc);
                    }
                    return fromScalar(sc);
                },
                .mul => {
                    if (b.scalar.constantValue()) |k| {
                        if (a.hasBase()) {
                            const ns = (a.scale *% k) & mask;
                            const noff = Scalar.transfer(.mul, a.offset, Scalar.constant(k), Scalar.top);
                            if (ns == 0) return fromScalar(sc.meet(noff));
                            return fromBaseOffset(a.base, ns, noff, sc);
                        }
                    }
                    if (a.scalar.constantValue()) |k| {
                        if (b.hasBase()) {
                            const ns = (b.scale *% k) & mask;
                            const noff = Scalar.transfer(.mul, b.offset, Scalar.constant(k), Scalar.top);
                            if (ns == 0) return fromScalar(sc.meet(noff));
                            return fromBaseOffset(b.base, ns, noff, sc);
                        }
                    }
                    return fromScalar(sc);
                },
                .shl => {
                    if (b.scalar.constantValue()) |shift| {
                        if (shift >= width) return constant(0);
                        const factor: u64 = @as(u64, 1) << @as(u6, @intCast(shift));
                        if (a.hasBase()) {
                            const ns = (a.scale *% factor) & mask;
                            const noff = Scalar.transfer(.mul, a.offset, Scalar.constant(factor), Scalar.top);
                            if (ns == 0) return fromScalar(sc.meet(noff));
                            return fromBaseOffset(a.base, ns, noff, sc);
                        }
                    }
                    return fromScalar(sc);
                },
                .umin, .umax, .smin, .smax => {
                    if (a.hasBase() and b.hasBase() and a.base == b.base and a.scale == b.scale) {
                        return fromBaseOffset(a.base, a.scale, a.offset.join(b.offset), sc);
                    }
                    return fromScalar(sc);
                },
                else => return fromScalar(sc),
            }
        }

        /// Checks whether `(s1 * base + o1) == (s2 * base + o2) (mod 2^W)` is provably
        /// unsatisfiable via power-of-two congruence (`gcd(|s1 - s2|, 2^W)` must divide `o2 - o1`).
        fn sameBaseScaleContradiction(s1: u64, o1: Scalar, s2: u64, o2: Scalar) bool {
            const ds = (s1 -% s2) & mask;
            if (ds == 0) return o1.meet(o2).isBottom();
            const tz: u7 = @intCast(@ctz(ds));
            if (tz == 0) return false;
            const g: u64 = if (tz >= width) 0 else @as(u64, 1) << @as(u6, @intCast(tz));
            const diff = Scalar.transfer(.sub, o2, o1, Scalar.top);
            if (diff.isBottom()) return true;
            if (g == 0) return !diff.contains(0);
            const target = ModularStride(width){ .modulus = g, .residue = 0 };
            return diff.effectiveStride().meet(target).is_bottom;
        }

        /// Bounded monotone E-Class merge (intersection / `meet`) with strict
        /// idempotence (`DidMerge.none` on equal inputs) and finite lattice height.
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

            const a_has = old.hasBase();
            const b_has = b.hasBase();

            var new_base: Id = Id.invalid;
            var new_scale: u64 = 0;
            var new_offset: Scalar = Scalar.top;

            if (!a_has and !b_has) {
                // Purely non-relational.
            } else if (!a_has and b_has) {
                new_base = b.base;
                new_scale = b.scale;
                new_offset = b.offset;
            } else if (a_has and !b_has) {
                new_base = old.base;
                new_scale = old.scale;
                new_offset = old.offset;
            } else if (old.base == b.base) {
                if (old.scale == b.scale) {
                    if (old.offset.meet(b.offset).isBottom()) {
                        a.* = bottom;
                        return .{ .a_changed = true, .b_changed = true };
                    }
                    new_base = old.base;
                    new_scale = old.scale;
                    new_offset = old.offset;
                    _ = Scalar.mergeInto(&new_offset, b.offset);
                    if (new_offset.isBottom()) {
                        a.* = bottom;
                        return .{ .a_changed = true, .b_changed = true };
                    }
                } else {
                    if (sameBaseScaleContradiction(old.scale, old.offset, b.scale, b.offset)) {
                        a.* = bottom;
                        return .{ .a_changed = true, .b_changed = true };
                    }
                    // Prevent cyclic scale countdown: allow at most one transition
                    // to unit scale (`scale == 1`); otherwise retain `old`'s scale.
                    if (b.scale == 1 and old.scale != 1) {
                        new_base = b.base;
                        new_scale = 1;
                        new_offset = b.offset;
                    } else {
                        new_base = old.base;
                        new_scale = old.scale;
                        new_offset = old.offset;
                    }
                }
            } else if (b.base.raw() < old.base.raw()) {
                // Strictly smaller canonical base Id always wins (well-founded in `u32`).
                new_base = b.base;
                new_scale = b.scale;
                new_offset = b.offset;
            } else {
                new_base = old.base;
                new_scale = old.scale;
                new_offset = old.offset;
            }

            const result = Self{
                .scalar = new_scalar,
                .base = new_base,
                .scale = new_scale,
                .offset = new_offset,
                .is_bottom = false,
            };
            a.* = result;
            return .{
                .a_changed = !std.meta.eql(old, result),
                .b_changed = !std.meta.eql(b, result),
            };
        }

        pub const RelativeDiff = struct {
            diff: Scalar = Scalar.top,
            shared_base: bool = false,
            is_bottom: bool = false,

            pub const bottom_diff: @This() = .{
                .diff = Scalar.bottom,
                .shared_base = false,
                .is_bottom = true,
            };

            pub fn exactUnsigned(self: @This()) ?u64 {
                if (self.is_bottom) return null;
                return self.diff.constantValue();
            }

            pub fn exactSigned(self: @This()) ?i64 {
                const u = self.exactUnsigned() orelse return null;
                return BitsRange.signed(u);
            }

            pub fn unsignedBounds(self: @This()) struct { min: u64, max: u64 } {
                return .{ .min = self.diff.facts.range.umin, .max = self.diff.facts.range.umax };
            }

            pub fn signedBounds(self: @This()) struct { min: i64, max: i64 } {
                return .{ .min = self.diff.facts.range.smin, .max = self.diff.facts.range.smax };
            }

            pub fn isAligned(self: @This(), modulus: u64) bool {
                if (self.is_bottom) return false;
                return self.diff.isAligned(modulus);
            }
        };

        fn relativeDiffReduced(a: Self, b: Self, base_scalar_opt: ?Scalar) RelativeDiff {
            if (a.isBottom() or b.isBottom()) return RelativeDiff.bottom_diff;
            var d = Scalar.transfer(.sub, a.scalar, b.scalar, Scalar.top);
            var shared = false;
            if (a.hasBase() and b.hasBase() and a.base == b.base) {
                const ds = (a.scale -% b.scale) & mask;
                const off_diff = Scalar.transfer(.sub, a.offset, b.offset, Scalar.top);
                if (ds == 0) {
                    d = d.meet(off_diff);
                    shared = true;
                } else {
                    const bs = base_scalar_opt orelse Scalar.top;
                    const base_term = Scalar.transfer(.mul, Scalar.constant(ds), bs, Scalar.top);
                    const combined = Scalar.transfer(.add, base_term, off_diff, Scalar.top);
                    d = d.meet(combined);
                }
            }
            if (d.isBottom()) return RelativeDiff.bottom_diff;
            return .{ .diff = d, .shared_base = shared, .is_bottom = false };
        }

        /// Pure standalone relative difference `(a - b) mod 2^W` on canonicalized facts.
        pub fn relativeDiffFacts(a_: Self, b_: Self, base_scalar_opt: ?Scalar) RelativeDiff {
            return relativeDiffReduced(a_.reduce(), b_.reduce(), base_scalar_opt);
        }

        /// Strictly wrapping-safe disjointness check for `[e1, e1 + len1)` and
        /// `[e2, e2 + len2)` over `Z / 2^W Z` (which strictly implies BOTH circular
        /// wrap-around byte-set disjointness AND linear interval disjointness!).
        /// Fails closed (`false`) on bottom facts or whenever wrap-around can alias.
        pub fn proveNoAliasWrappingSafeFacts(
            a_: Self,
            len1: u64,
            b_: Self,
            len2: u64,
            base_scalar_opt: ?Scalar,
        ) bool {
            const a = a_.reduce();
            const b = b_.reduce();
            if (a.isBottom() or b.isBottom()) return false;
            if (len1 == 0 or len2 == 0) return true;
            if (@as(u128, len1) + @as(u128, len2) > period) return false;

            // `delta = (b - a) mod 2^W` is disjoint iff `len1 <= delta <= 2^W - len2`
            // for every concrete valuation!
            const rd_ba = relativeDiffReduced(b, a, base_scalar_opt);
            if (rd_ba.is_bottom) return false;
            if (@as(u128, rd_ba.diff.facts.range.umin) >= len1 and
                @as(u128, rd_ba.diff.facts.range.umax) + len2 <= period)
            {
                return true;
            }
            // If `delta = (b - a) mod 2^W` is an exact constant, the check above is
            // both necessary and sufficient over `Z / 2^W Z`.
            if (rd_ba.diff.constantValue() != null) return false;

            // Symmetric check on `delta' = (a - b) mod 2^W`.
            const rd_ab = relativeDiffReduced(a, b, base_scalar_opt);
            if (rd_ab.is_bottom) return false;
            if (@as(u128, rd_ab.diff.facts.range.umin) >= len2 and
                @as(u128, rd_ab.diff.facts.range.umax) + len1 <= period)
            {
                return true;
            }

            // Direct non-relational unsigned interval check (also strictly circular-safe).
            const u1_min: u128 = a.scalar.facts.range.umin;
            const u1_max: u128 = a.scalar.facts.range.umax;
            const u2_min: u128 = b.scalar.facts.range.umin;
            const u2_max: u128 = b.scalar.facts.range.umax;
            if (u1_max + len1 <= u2_min and u2_max + len2 <= period + u1_min) return true;
            if (u2_max + len2 <= u1_min and u1_max + len1 <= period + u2_min) return true;

            return false;
        }

        pub fn proveNoWrapAccessFacts(a_: Self, len: u64) bool {
            const a = a_.reduce();
            if (a.isBottom()) return false;
            if (len == 0) return true;
            return @as(u128, a.scalar.facts.range.umax) + len <= period;
        }

        pub fn proveNoAliasNoWrapStrictFacts(
            a_: Self,
            len1: u64,
            b_: Self,
            len2: u64,
            base_scalar_opt: ?Scalar,
        ) bool {
            return proveNoWrapAccessFacts(a_, len1) and
                proveNoWrapAccessFacts(b_, len2) and
                proveNoAliasWrappingSafeFacts(a_, len1, b_, len2, base_scalar_opt);
        }
    };
}

pub const ModularStrideRange64 = ModularStrideRange(64);
pub const RelationalAffine64 = RelationalAffine(64);

/// Generic E-Graph relational affine analysis (`width` defaults to 64 via
/// `RelationalAffineAnalysis`).
///
/// Adapter interface:
/// - `pub fn op(node: *const Language) Op`
/// - `pub fn constantValue(node: *const Language) u64`
/// - optional `pub fn inputFacts(node: *const Language) ModularStrideRange(width)`
///   (or `mod64.ModularStrideRange64` when `width == 64` via `inputModularFacts`)
pub fn RelationalAffineAnalysisWidth(comptime width: u7, comptime Language: type, comptime Adapter: type) type {
    const Domain = RelationalAffine(width);
    const Scalar = Domain.ScalarType;
    return struct {
        pub const Data = Domain;
        pub const RelativeDiff = Domain.RelativeDiff;

        /// Resolves `id`'s relational fact through the live union-find and any strictly
        /// decreasing canonical base chain (`next_base < base`), guaranteeing zero
        /// stale IDs and guaranteed termination.
        pub fn canonicalize(graph: anytype, id: Id) Data {
            const canon = graph.find(id);
            const raw = graph.classData(canon).*;
            if (raw.isBottom()) return Data.bottom;

            var cur = raw.reduce();
            if (cur.isBottom()) return Data.bottom;

            if (!cur.hasBase()) {
                if (cur.scalar.constantValue() == null) {
                    cur.base = canon;
                    cur.scale = 1;
                    cur.offset = Scalar.constant(0);
                }
                return cur;
            }

            var b = graph.find(cur.base);
            var scale = cur.scale;
            var offset = cur.offset;

            // Chase strictly decreasing base chain (`next_b < b`) for canonical resolution.
            var steps: usize = 0;
            while (steps < 64) : (steps += 1) {
                const bd = graph.classData(b).*;
                if (bd.isBottom()) return Data.bottom;
                if (bd.scalar.constantValue()) |bv| {
                    // Base resolved to a concrete constant!
                    const folded = Scalar.transfer(
                        .add,
                        Scalar.constant((scale *% bv) & Domain.mask),
                        offset,
                        Scalar.top,
                    );
                    return Data.fromScalar(cur.scalar.meet(folded));
                }
                if (!bd.hasBase()) break;
                const next_b = graph.find(bd.base);
                if (next_b.raw() >= b.raw()) break;
                const new_scale = (scale *% bd.scale) & Domain.mask;
                const shifted = Scalar.transfer(.mul, Scalar.constant(scale), bd.offset, Scalar.top);
                offset = Scalar.transfer(.add, shifted, offset, Scalar.top);
                scale = new_scale;
                b = next_b;
                if (scale == 0) {
                    return Data.fromScalar(cur.scalar.meet(offset));
                }
            }

            return Data.fromBaseOffset(b, scale, offset, cur.scalar);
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
            if (op == .unknown) {
                return Data.fromScalar(readInputFacts(n));
            }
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

        /// Assigns canonical self-root `(base = canon, scale = 1, offset = 0)` to any
        /// non-constant base-free class and canonicalizes existing `base` IDs downward
        /// after E-Class merges monotonically downward (non-constant self-roots have `base == canon`;
        /// a constant class merged with a higher-ID symbolic class can carry `base > canon` while decreasing monotonically).
        pub fn modify(graph: anytype, id: Id) void {
            const canon = graph.find(id);
            const d = graph.classDataMut(canon);
            if (d.isBottom()) return;

            if (!d.hasBase()) {
                if (d.scalar.constantValue() == null) {
                    d.base = canon;
                    d.scale = 1;
                    d.offset = Scalar.constant(0);
                }
                return;
            }

            const fb = graph.find(d.base);
            if (fb == canon) {
                // Self-referential affine equation: `v == scale * v + offset (mod 2^W)`.
                if (Data.sameBaseScaleContradiction(1, Scalar.constant(0), d.scale, d.offset)) {
                    d.* = Data.bottom;
                    return;
                }
                d.base = canon;
                d.scale = 1;
                d.offset = Scalar.constant(0);
                return;
            }

            if (fb.raw() < d.base.raw()) {
                d.base = fb;
            }
            // If `fb` itself resolves to a strictly smaller base `b' < fb`, chase once
            // monotonically (strictly decreasing `Id`).
            const bd = graph.classData(fb).*;
            if (bd.isBottom()) {
                d.* = Data.bottom;
                return;
            }
            if (bd.hasBase()) {
                const next_b = graph.find(bd.base);
                if (next_b.raw() < fb.raw()) {
                    const ns = (d.scale *% bd.scale) & Domain.mask;
                    const shifted = Scalar.transfer(.mul, Scalar.constant(d.scale), bd.offset, Scalar.top);
                    const noff = Scalar.transfer(.add, shifted, d.offset, Scalar.top);
                    if (ns == 0) {
                        const folded = d.scalar.meet(noff);
                        if (folded.isBottom()) {
                            d.* = Data.bottom;
                        } else {
                            d.scalar = folded;
                            d.base = if (folded.constantValue() == null) canon else Id.invalid;
                            d.scale = if (folded.constantValue() == null) 1 else 0;
                            d.offset = if (folded.constantValue() == null) Scalar.constant(0) else Scalar.top;
                        }
                    } else {
                        d.base = next_b;
                        d.scale = ns;
                        d.offset = noff;
                    }
                }
            }
        }

        /// Queries sound relative difference `(e1 - e2) mod 2^width` in `graph`.
        /// Combines canonicalized affine facts, union-find equivalence, and 1-level
        /// e-class node inspection (so unions like `a == b + 4` are also resolved!).
        pub fn relativeDiff(graph: anytype, e1: Id, e2: Id) RelativeDiff {
            const c1 = graph.find(e1);
            const c2 = graph.find(e2);
            const d1 = canonicalize(graph, c1);
            const d2 = canonicalize(graph, c2);
            if (d1.isBottom() or d2.isBottom()) return RelativeDiff.bottom_diff;

            if (c1 == c2) {
                return .{ .diff = Scalar.constant(0), .shared_base = true, .is_bottom = false };
            }

            const base_scalar: ?Scalar = if (d1.hasBase() and d2.hasBase() and d1.base == d2.base)
                graph.classData(d1.base).scalar
            else
                null;
            var best = Data.relativeDiffFacts(d1, d2, base_scalar);
            if (best.is_bottom or best.shared_base) return best;

            // 1-level e-class scan: if class `c1` contains an e-node expressing `e1`
            // relative to `d2.base` (or vice versa, e.g. after `union_(a, b + 4)`),
            // safely meet that exact difference in!
            const cls1 = graph.getClass(c1);
            for (cls1.nodes.items) |*node| {
                const nd = evalNode(graph, node);
                if (nd.isBottom()) return RelativeDiff.bottom_diff;
                if (nd.hasBase() and d2.hasBase() and nd.base == d2.base) {
                    const alt = Data.relativeDiffFacts(nd, d2, graph.classData(nd.base).scalar);
                    if (alt.is_bottom) return RelativeDiff.bottom_diff;
                    best.diff = best.diff.meet(alt.diff);
                    if (best.diff.isBottom()) return RelativeDiff.bottom_diff;
                    best.shared_base = best.shared_base or alt.shared_base;
                }
            }
            const cls2 = graph.getClass(c2);
            for (cls2.nodes.items) |*node| {
                const nd = evalNode(graph, node);
                if (nd.isBottom()) return RelativeDiff.bottom_diff;
                if (d1.hasBase() and nd.hasBase() and d1.base == nd.base) {
                    const alt = Data.relativeDiffFacts(d1, nd, graph.classData(nd.base).scalar);
                    if (alt.is_bottom) return RelativeDiff.bottom_diff;
                    best.diff = best.diff.meet(alt.diff);
                    if (best.diff.isBottom()) return RelativeDiff.bottom_diff;
                    best.shared_base = best.shared_base or alt.shared_base;
                }
            }
            return best;
        }

        /// Proves wrapping-safe non-overlap between byte ranges `[e1, e1 + len1)` and
        /// `[e2, e2 + len2)` modulo `2^width` (strictly implying BOTH circular and
        /// linear non-overlap). Fails closed on bottom or possible wrap-around overlap.
        pub fn proveNoAliasWrappingSafe(graph: anytype, e1: Id, len1: u64, e2: Id, len2: u64) bool {
            const d1 = canonicalize(graph, e1);
            const d2 = canonicalize(graph, e2);
            if (d1.isBottom() or d2.isBottom()) return false;
            if (len1 == 0 or len2 == 0) return true;
            if (@as(u128, len1) + @as(u128, len2) > Domain.period) return false;

            const rd_21 = relativeDiff(graph, e2, e1);
            if (rd_21.is_bottom) return false;
            if (@as(u128, rd_21.diff.facts.range.umin) >= len1 and
                @as(u128, rd_21.diff.facts.range.umax) + len2 <= Domain.period)
            {
                return true;
            }

            const rd_12 = relativeDiff(graph, e1, e2);
            if (rd_12.is_bottom) return false;
            if (@as(u128, rd_12.diff.facts.range.umin) >= len2 and
                @as(u128, rd_12.diff.facts.range.umax) + len1 <= Domain.period)
            {
                return true;
            }

            const u1_min: u128 = d1.scalar.facts.range.umin;
            const u1_max: u128 = d1.scalar.facts.range.umax;
            const u2_min: u128 = d2.scalar.facts.range.umin;
            const u2_max: u128 = d2.scalar.facts.range.umax;
            if (u1_max + len1 <= u2_min and u2_max + len2 <= Domain.period + u1_min) return true;
            if (u2_max + len2 <= u1_min and u1_max + len1 <= Domain.period + u2_min) return true;

            return false;
        }

        /// Proves that the access `[e, e + len)` cannot wrap around `2^width`.
        pub fn proveNoWrapAccess(graph: anytype, e: Id, len: u64) bool {
            return Data.proveNoWrapAccessFacts(canonicalize(graph, e), len);
        }

        /// Stronger alias check requiring BOTH individual accesses to be proven
        /// wrap-free (`e + len <= 2^width`) AND non-overlapping.
        pub fn proveNoAliasNoWrapStrict(graph: anytype, e1: Id, len1: u64, e2: Id, len2: u64) bool {
            return proveNoWrapAccess(graph, e1, len1) and
                proveNoWrapAccess(graph, e2, len2) and
                proveNoAliasWrappingSafe(graph, e1, len1, e2, len2);
        }

        /// Proves `(e1 - e2) mod 2^width == 0 (mod modulus)` (combining relational
        /// base cancellation with `ModularStrideAnalysis`). Fails closed on `modulus == 0`
        /// or bottom.
        pub fn proveRelativeAlignment(graph: anytype, e1: Id, e2: Id, modulus: u64) bool {
            if (modulus == 0) return false;
            const rd = relativeDiff(graph, e1, e2);
            if (rd.is_bottom) return false;
            return rd.isAligned(modulus);
        }
    };
}

/// Public 64-bit relational affine E-Graph analysis.
pub fn RelationalAffineAnalysis(comptime Language: type, comptime Adapter: type) type {
    return RelationalAffineAnalysisWidth(64, Language, Adapter);
}
