//! G36 zero-allocation known-bits x signed/unsigned interval reduced product.
//! Integer arithmetic wraps at the word width. Shifts saturate at that width
//! (logical/left -> zero, arithmetic -> sign fill), as in total bitvector/PTX semantics.
const std = @import("std");
const DidMerge = @import("analysis.zig").DidMerge;

pub const KnownBits64 = struct {
    zeros: u64 = 0,
    ones: u64 = 0,
    pub fn valid(self: @This()) bool {
        return self.zeros & self.ones == 0;
    }
};
pub const IntRange64 = struct {
    smin: i64 = std.math.minInt(i64),
    smax: i64 = std.math.maxInt(i64),
    umin: u64 = 0,
    umax: u64 = std.math.maxInt(u64),
};
pub const Op = enum { unknown, constant, bit_and, bit_or, bit_xor, bit_not, add, sub, shl, lshr, ashr, umin, umax, smin, smax, select };
pub const KnownBitsRange64 = ReducedProduct(64);

/// Width-generic implementation permits exhaustive 4/6-bit oracle qualification
/// of the same operations/reduction used by the public 64-bit analysis.
pub fn ReducedProduct(comptime width: u7) type {
    if (width == 0 or width > 64) @compileError("word width must be 1..64");
    return struct {
        const Self = @This();
        pub const mask: u64 = std.math.maxInt(u64) >> @as(u6, 64 - width);
        const power: i128 = @as(i128, 1) << width;
        pub const signed_min: i64 = if (width == 64) std.math.minInt(i64) else -(@as(i64, 1) << (width - 1));
        pub const signed_max: i64 = if (width == 64) std.math.maxInt(i64) else (@as(i64, 1) << (width - 1)) - 1;
        bits: KnownBits64 = .{},
        range: IntRange64 = .{},
        is_bottom: bool = false,
        /// Analysis-only history. Pure reduce/meet/join/transfer reset it.
        interval_refinements: u8 = 0,
        intervals_frozen: bool = false,
        pub const max_interval_refinements: u8 = 8;
        pub const top: Self = .{ .bits = .{ .zeros = ~mask }, .range = .{ .smin = signed_min, .smax = signed_max, .umin = 0, .umax = mask } };
        pub const bottom: Self = .{ .is_bottom = true };

        pub fn signed(v: u64) i64 {
            if (width == 64) return @bitCast(v);
            return @intCast(@as(i128, v) - (if (v & (@as(u64, 1) << (width - 1)) != 0) power else 0));
        }
        fn unsigned(v: i64) u64 {
            return @intCast(@as(i128, v) + (if (v < 0) power else 0));
        }
        pub fn constant(v_: u64) Self {
            const v = v_ & mask;
            return .{ .bits = .{ .zeros = ~v, .ones = v }, .range = .{ .umin = v, .umax = v, .smin = signed(v), .smax = signed(v) } };
        }
        pub fn contains(self: Self, v: u64) bool {
            return !self.is_bottom and v & ~mask == 0 and v & self.bits.zeros == 0 and v & self.bits.ones == self.bits.ones and
                v >= self.range.umin and v <= self.range.umax and signed(v) >= self.range.smin and signed(v) <= self.range.smax;
        }
        pub fn constantValue(self: Self) ?u64 {
            if (self.is_bottom) return null;
            if (self.range.umin == self.range.umax) return self.range.umin;
            return null;
        }
        pub fn knownNonZero(self: Self) bool {
            return !self.is_bottom and !self.contains(0);
        }
        /// Canonical low-bit prefix for congruence/alignment reduced products.
        pub fn fixedLowBits(self: Self) struct { count: u7, residue: u64 } {
            if (self.is_bottom) return .{ .count = 0, .residue = 0 };
            const known = self.bits.zeros | self.bits.ones;
            var count: u7 = 0;
            while (count < width and known & (@as(u64, 1) << @as(u6, @intCast(count))) != 0) : (count += 1) {}
            const low: u64 = if (count == 64) std.math.maxInt(u64) else (@as(u64, 1) << @as(u6, @intCast(count))) - 1;
            return .{ .count = count, .residue = self.bits.ones & low };
        }
        pub fn isAligned(self: Self, alignment: u64) bool {
            return !self.is_bottom and alignment != 0 and std.math.isPowerOfTwo(alignment) and self.bits.zeros & (alignment - 1) == alignment - 1;
        }

        const Segment = struct { lo: u64, hi: u64 };
        const Summary = struct { lo: u64, hi: u64, zeros: u64, ones: u64 };
        fn step(state: u2, bit: u1, lb: u1, ub: u1) ?u2 {
            if (state & 1 != 0 and bit < lb) return null;
            if (state & 2 != 0 and bit > ub) return null;
            return @as(u2, if (state & 1 != 0 and bit == lb) 1 else 0) | @as(u2, if (state & 2 != 0 and bit == ub) 2 else 0);
        }
        fn allowed(bits: KnownBits64, pos: u6, bit: u1) bool {
            const m = @as(u64, 1) << pos;
            return if (bit == 0) bits.ones & m == 0 else bits.zeros & m == 0;
        }
        /// Digit DP over four lower/upper-prefix tightness states. Forward
        /// reachable prefixes + feasible suffixes recover *all* possible bits,
        /// not just the extrema (which would be unsound for non-contiguous sets).
        fn summarize(bits: KnownBits64, seg: Segment) ?Summary {
            if (seg.lo > seg.hi) return null;
            var can: [width + 1][4]bool = @splat(@splat(false));
            can[0] = @splat(true);
            for (1..width + 1) |n| {
                const p: u6 = @intCast(n - 1);
                const lb: u1 = @truncate(seg.lo >> p);
                const ub: u1 = @truncate(seg.hi >> p);
                for (0..4) |st| for (0..2) |b| {
                    const bit: u1 = @intCast(b);
                    if (!allowed(bits, p, bit)) continue;
                    const ns = step(@intCast(st), bit, lb, ub) orelse continue;
                    can[n][st] = can[n][st] or can[n - 1][ns];
                };
            }
            if (!can[width][3]) return null;
            var result = Summary{ .lo = 0, .hi = 0, .zeros = 0, .ones = 0 };
            var reachable: u4 = 8;
            var possible_zero: u64 = 0;
            var possible_one: u64 = 0;
            var min_state: u2 = 3;
            var max_state: u2 = 3;
            var n: usize = width;
            while (n > 0) {
                n -= 1;
                const p: u6 = @intCast(n);
                const m = @as(u64, 1) << p;
                const lb: u1 = @truncate(seg.lo >> p);
                const ub: u1 = @truncate(seg.hi >> p);
                var next: u4 = 0;
                for (0..4) |st| if (reachable & (@as(u4, 1) << @as(u2, @intCast(st))) != 0) {
                    for (0..2) |b| {
                        const bit: u1 = @intCast(b);
                        if (!allowed(bits, p, bit)) continue;
                        const ns = step(@intCast(st), bit, lb, ub) orelse continue;
                        if (!can[n][ns]) continue;
                        next |= @as(u4, 1) << ns;
                        if (bit == 0) possible_zero |= m else possible_one |= m;
                    }
                };
                reachable = next;
                for (0..2) |b| {
                    const bit: u1 = @intCast(b);
                    if (!allowed(bits, p, bit)) continue;
                    const ns = step(min_state, bit, lb, ub) orelse continue;
                    if (!can[n][ns]) continue;
                    if (bit == 1) result.lo |= m;
                    min_state = ns;
                    break;
                }
                for (0..2) |b| {
                    const bit: u1 = @intCast(1 - b);
                    if (!allowed(bits, p, bit)) continue;
                    const ns = step(max_state, bit, lb, ub) orelse continue;
                    if (!can[n][ns]) continue;
                    if (bit == 1) result.hi |= m;
                    max_state = ns;
                    break;
                }
            }
            result.zeros = ~possible_one & mask;
            result.ones = ~possible_zero & mask;
            return result;
        }
        /// Exact alpha(gamma(x)): the intersection is at most two unsigned
        /// segments because signed bounds can straddle the sign bit. No heap,
        /// widening, guessed extrema or enumeration of 64-bit values is used.
        pub fn reduce(input: Self) Self {
            var x = input;
            if (x.is_bottom or !x.bits.valid() or x.bits.ones & ~mask != 0) return bottom;
            x.bits.zeros |= ~mask;
            x.range.umin = @max(x.range.umin, 0);
            x.range.umax = @min(x.range.umax, mask);
            x.range.smin = @max(x.range.smin, signed_min);
            x.range.smax = @min(x.range.smax, signed_max);
            if (x.range.umin > x.range.umax or x.range.smin > x.range.smax) return bottom;
            if (x.bits.zeros | x.bits.ones == std.math.maxInt(u64)) return if (x.contains(x.bits.ones)) constant(x.bits.ones) else bottom;
            var segments: [2]Segment = undefined;
            var count: usize = 0;
            if (x.range.smax >= 0) {
                segments[count] = .{ .lo = unsigned(@max(0, x.range.smin)), .hi = unsigned(x.range.smax) };
                count += 1;
            }
            if (x.range.smin < 0) {
                segments[count] = .{ .lo = unsigned(x.range.smin), .hi = unsigned(@min(-1, x.range.smax)) };
                count += 1;
            }
            var out = top;
            out.bits.zeros = std.math.maxInt(u64);
            out.bits.ones = mask;
            out.range = .{ .umin = mask, .umax = 0, .smin = signed_max, .smax = signed_min };
            var found = false;
            for (segments[0..count]) |seg| {
                const sum = summarize(x.bits, .{ .lo = @max(seg.lo, x.range.umin), .hi = @min(seg.hi, x.range.umax) }) orelse continue;
                found = true;
                out.bits.zeros &= sum.zeros | ~mask;
                out.bits.ones &= sum.ones;
                out.range.umin = @min(out.range.umin, sum.lo);
                out.range.umax = @max(out.range.umax, sum.hi);
                out.range.smin = @min(out.range.smin, signed(sum.lo));
                out.range.smax = @max(out.range.smax, signed(sum.hi));
            }
            return if (found) out else bottom;
        }
        pub fn meet(a: Self, b: Self) Self {
            if (a.is_bottom or b.is_bottom) return bottom;
            return (Self{ .bits = .{ .zeros = a.bits.zeros | b.bits.zeros, .ones = a.bits.ones | b.bits.ones }, .range = .{ .umin = @max(a.range.umin, b.range.umin), .umax = @min(a.range.umax, b.range.umax), .smin = @max(a.range.smin, b.range.smin), .smax = @min(a.range.smax, b.range.smax) } }).reduce();
        }
        pub fn join(a: Self, b: Self) Self {
            if (a.is_bottom) return b.reduce();
            if (b.is_bottom) return a.reduce();
            return (Self{ .bits = .{ .zeros = a.bits.zeros & b.bits.zeros, .ones = a.bits.ones & b.bits.ones }, .range = .{ .umin = @min(a.range.umin, b.range.umin), .umax = @max(a.range.umax, b.range.umax), .smin = @min(a.range.smin, b.range.smin), .smax = @max(a.range.smax, b.range.smax) } }).reduce();
        }
        pub fn mergeInto(a: *Self, b: Self) DidMerge {
            const result = a.meet(b);
            const dm = DidMerge{ .a_changed = !std.meta.eql(a.*, result), .b_changed = !std.meta.eql(b, result) };
            a.* = result;
            return dm;
        }
        /// Bounded E-Class refinement, separate from exact domain meet. Known
        /// masks only strengthen. At most K pure interval tightenings per bit
        /// phase are accepted; then widen to the retained-mask envelope and
        /// freeze interval-only changes until a genuinely new bit is learned.
        /// This bounds changes by (width+1)*(K+1), including metadata changes.
        pub fn mergeBoundedInto(a: *Self, b: Self) DidMerge {
            const previous = a.*;
            var result = previous.meet(b);
            if (!result.is_bottom) {
                const new_bits = result.bits.zeros != previous.bits.zeros or result.bits.ones != previous.bits.ones;
                if (!new_bits) {
                    result.interval_refinements = @min(max_interval_refinements, @max(previous.interval_refinements, b.interval_refinements));
                    result.intervals_frozen = previous.intervals_frozen or b.intervals_frozen;
                    if (!result.intervals_frozen and !std.meta.eql(result.range, previous.range)) {
                        result.interval_refinements += @intFromBool(result.interval_refinements < max_interval_refinements);
                    }
                    if (result.intervals_frozen or result.interval_refinements >= max_interval_refinements) {
                        const steps = result.interval_refinements;
                        result = (Self{ .bits = result.bits, .range = top.range }).reduce();
                        result.interval_refinements = steps;
                        result.intervals_frozen = true;
                    }
                }
            }
            a.* = result;
            return .{ .a_changed = !std.meta.eql(previous, result), .b_changed = !std.meta.eql(b, result) };
        }

        fn addBits(a: KnownBits64, b_: KnownBits64, subtract: bool) KnownBits64 {
            const b = if (subtract) KnownBits64{ .zeros = b_.ones, .ones = b_.zeros } else b_;
            var out = KnownBits64{ .zeros = ~mask };
            var carry: u2 = if (subtract) 2 else 1;
            for (0..width) |p_| {
                const p: u6 = @intCast(p_);
                const m = @as(u64, 1) << p;
                var zero = false;
                var one = false;
                var nc: u2 = 0;
                for (0..2) |x| for (0..2) |y| for (0..2) |c| {
                    if (!allowed(a, p, @intCast(x)) or !allowed(b, p, @intCast(y)) or carry & (@as(u2, 1) << @as(u1, @intCast(c))) == 0) continue;
                    const sum = x + y + c;
                    if (sum & 1 == 0) zero = true else one = true;
                    nc |= @as(u2, 1) << @as(u1, @intCast(sum >> 1));
                };
                if (!one) out.zeros |= m;
                if (!zero) out.ones |= m;
                carry = nc;
            }
            return out;
        }
        fn signedBounds(out: *Self, lo_: i128, hi_: i128) void {
            var lo = lo_;
            var hi = hi_;
            if (lo > signed_max) {
                lo -= power;
                hi -= power;
            } else if (hi < signed_min) {
                lo += power;
                hi += power;
            }
            if (lo >= signed_min and hi <= signed_max) {
                out.range.smin = @intCast(lo);
                out.range.smax = @intCast(hi);
            }
        }
        fn shiftFixed(a: Self, amount: usize, op: Op) Self {
            if (amount >= width) {
                if (op != .ashr or a.range.smin >= 0) return constant(0);
                if (a.range.smax < 0) return constant(mask);
                return constant(0).join(constant(mask));
            }
            const s: u6 = @intCast(amount);
            var out = top;
            switch (op) {
                .shl => {
                    out.bits = .{ .zeros = ((a.bits.zeros << s) | ((@as(u64, 1) << s) - 1)) | ~mask, .ones = (a.bits.ones << s) & mask };
                    if (a.range.umax <= mask >> s) {
                        out.range.umin = a.range.umin << s;
                        out.range.umax = a.range.umax << s;
                    }
                    const multiplier = @as(i128, 1) << s;
                    const lo = @as(i128, a.range.smin) * multiplier;
                    const hi = @as(i128, a.range.smax) * multiplier;
                    if (lo >= signed_min and hi <= signed_max) {
                        out.range.smin = @intCast(lo);
                        out.range.smax = @intCast(hi);
                    }
                },
                .lshr, .ashr => {
                    const fill = mask & ~(mask >> s);
                    out.bits = .{ .zeros = ((a.bits.zeros & mask) >> s) | ~mask, .ones = (a.bits.ones & mask) >> s };
                    if (op == .lshr) {
                        out.bits.zeros |= fill;
                        out.range.umin = a.range.umin >> s;
                        out.range.umax = a.range.umax >> s;
                    } else {
                        const sign = @as(u64, 1) << (width - 1);
                        if (a.bits.zeros & sign != 0) out.bits.zeros |= fill;
                        if (a.bits.ones & sign != 0) out.bits.ones |= fill;
                        out.range.smin = a.range.smin >> s;
                        out.range.smax = a.range.smax >> s;
                    }
                },
                else => unreachable,
            }
            return out.reduce();
        }
        pub fn transfer(op: Op, a_: Self, b_: Self, c_: Self) Self {
            const a = a_.reduce();
            const b = b_.reduce();
            const c = c_.reduce();
            if (op == .unknown) return top;
            // The constant payload is supplied in a; unused operands cannot
            // poison a zero-/one-arity operation.
            if (op == .constant) return a;
            if (a.is_bottom or (op != .bit_not and b.is_bottom) or (op == .select and c.is_bottom)) return bottom;
            var out = top;
            switch (op) {
                .bit_and => {
                    out.bits = .{ .zeros = a.bits.zeros | b.bits.zeros, .ones = a.bits.ones & b.bits.ones };
                    out.range.umax = @min(a.range.umax, b.range.umax);
                },
                .bit_or => {
                    out.bits = .{ .zeros = a.bits.zeros & b.bits.zeros, .ones = a.bits.ones | b.bits.ones };
                    out.range.umin = @max(a.range.umin, b.range.umin);
                },
                .bit_xor => out.bits = .{ .zeros = (a.bits.zeros & b.bits.zeros) | (a.bits.ones & b.bits.ones), .ones = (a.bits.zeros & b.bits.ones) | (a.bits.ones & b.bits.zeros) },
                .bit_not => {
                    out.bits = .{ .zeros = a.bits.ones | ~mask, .ones = a.bits.zeros & mask };
                    out.range = .{ .umin = mask - a.range.umax, .umax = mask - a.range.umin, .smin = @intCast(-@as(i128, a.range.smax) - 1), .smax = @intCast(-@as(i128, a.range.smin) - 1) };
                },
                .add, .sub => {
                    out.bits = addBits(a.bits, b.bits, op == .sub);
                    if (op == .add) {
                        const lo: u128 = @as(u128, a.range.umin) + b.range.umin;
                        const hi: u128 = @as(u128, a.range.umax) + b.range.umax;
                        if (hi <= mask) {
                            out.range.umin = @intCast(lo);
                            out.range.umax = @intCast(hi);
                        } else if (lo > mask) {
                            out.range.umin = @intCast(lo - @as(u128, @intCast(power)));
                            out.range.umax = @intCast(hi - @as(u128, @intCast(power)));
                        }
                        signedBounds(&out, @as(i128, a.range.smin) + b.range.smin, @as(i128, a.range.smax) + b.range.smax);
                    } else {
                        if (a.range.umin >= b.range.umax) {
                            out.range.umin = a.range.umin - b.range.umax;
                            out.range.umax = a.range.umax - b.range.umin;
                        } else if (a.range.umax < b.range.umin) {
                            out.range.umin = @intCast(power + a.range.umin - b.range.umax);
                            out.range.umax = @intCast(power + a.range.umax - b.range.umin);
                        }
                        signedBounds(&out, @as(i128, a.range.smin) - b.range.smax, @as(i128, a.range.smax) - b.range.smin);
                    }
                },
                .shl, .lshr, .ashr => {
                    out = bottom;
                    for (0..width) |s| if (b.contains(s)) {
                        out = out.join(shiftFixed(a, s, op));
                    };
                    var big = b;
                    big.range.umin = @max(big.range.umin, width);
                    if (!big.reduce().is_bottom) out = out.join(shiftFixed(a, width, op));
                },
                .umin, .umax, .smin, .smax => {
                    out = a.join(b);
                    switch (op) {
                        .umin => {
                            out.range.umin = @min(a.range.umin, b.range.umin);
                            out.range.umax = @min(a.range.umax, b.range.umax);
                        },
                        .umax => {
                            out.range.umin = @max(a.range.umin, b.range.umin);
                            out.range.umax = @max(a.range.umax, b.range.umax);
                        },
                        .smin => {
                            out.range.smin = @min(a.range.smin, b.range.smin);
                            out.range.smax = @min(a.range.smax, b.range.smax);
                        },
                        .smax => {
                            out.range.smin = @max(a.range.smin, b.range.smin);
                            out.range.smax = @max(a.range.smax, b.range.smax);
                        },
                        else => unreachable,
                    }
                },
                .select => return if (!a.contains(0)) b else if (a.constantValue() == 0) c else b.join(c),
                .constant => return a,
                .unknown => unreachable,
            }
            return out.reduce();
        }
    };
}

/// Adapter maps a language to Op and extracts constant payloads:
/// `op(*const Language) Op`, `constantValue(*const Language) u64`.
/// make/merge do not allocate; EGraph's existing dirty-parent rebuild propagates
/// refinements incrementally. Call constantValue/isAligned/knownNonZero only on
/// non-bottom facts; the helpers themselves also fail closed on bottom.
pub fn KnownBitsAnalysis(comptime Language: type, comptime Adapter: type) type {
    return struct {
        pub const Data = KnownBitsRange64;
        pub fn make(graph: anytype, node: *const Language) Data {
            const op = Adapter.op(node);
            if (op == .unknown) return Data.top;
            const kids = node.children();
            const arity: usize = if (op == .constant) 0 else if (op == .bit_not) 1 else if (op == .select) 3 else 2;
            if (kids.len != arity) return Data.top;
            if (op == .constant) return Data.constant(Adapter.constantValue(node));
            return Data.transfer(op, graph.classData(kids[0]).*, if (arity >= 2) graph.classData(kids[1]).* else Data.top, if (arity == 3) graph.classData(kids[2]).* else Data.top);
        }
        pub fn merge(a: *Data, b: Data) DidMerge {
            return Data.mergeBoundedInto(a, b);
        }
    };
}
