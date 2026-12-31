//! G37 sound modular stride x KnownBitsRange64. Non-power strides survive
//! arithmetic only with a proven unsigned no-wrap bound; modular joins weaken
//! along a finite divisor chain. No allocation or modular widening is used.
const std = @import("std");
const kb = @import("known_bits_analysis.zig");
const DidMerge = @import("analysis.zig").DidMerge;
const P: u128 = @as(u128, 1) << 64;
fn gcd(a_: u128, b_: u128) u128 {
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
fn inverse(a_: u64, m: u64) u64 {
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

pub const ModularStride64 = struct {
    modulus: u64 = 1,
    residue: u64 = 0,
    is_bottom: bool = false,
    pub const top: @This() = .{};
    pub const bottom: @This() = .{ .is_bottom = true };
    pub fn constant(v: u64) @This() {
        return .{ .modulus = 0, .residue = v };
    }
    pub fn canonical(self: @This()) @This() {
        if (self.is_bottom) return bottom;
        return .{ .modulus = self.modulus, .residue = if (self.modulus == 0) self.residue else self.residue % self.modulus };
    }
    pub fn contains(self: @This(), v: u64) bool {
        return !self.is_bottom and (if (self.modulus == 0) v == self.residue else v % self.modulus == self.residue % self.modulus);
    }
    pub fn join(a_: @This(), b_: @This()) @This() {
        const a = a_.canonical();
        const b = b_.canonical();
        if (a.is_bottom) return b;
        if (b.is_bottom) return a;
        const diff = if (a.residue >= b.residue) a.residue - b.residue else b.residue - a.residue;
        const m: u64 = @intCast(gcd(gcd(a.modulus, b.modulus), diff));
        return .{ .modulus = m, .residue = if (m == 0) a.residue else a.residue % m };
    }
    /// Exact CRT intersection over the finite unsigned word universe. If the
    /// LCM exceeds u64, at most one representative fits, represented as m=0.
    pub fn meet(a_: @This(), b_: @This()) @This() {
        const a = a_.canonical();
        const b = b_.canonical();
        if (a.is_bottom or b.is_bottom) return bottom;
        if (a.modulus == 0) return if (b.contains(a.residue)) a else bottom;
        if (b.modulus == 0) return if (a.contains(b.residue)) b else bottom;
        const g: u64 = @intCast(gcd(a.modulus, b.modulus));
        const diff: i128 = @as(i128, b.residue) - a.residue;
        if (@mod(diff, @as(i128, g)) != 0) return bottom;
        const bm = b.modulus / g;
        const am = a.modulus / g;
        const normalized = residueSigned(@divExact(diff, @as(i128, g)), bm);
        const k: u128 = if (bm == 1) 0 else (normalized * inverse(am % bm, bm)) % bm;
        const lcm: u128 = @as(u128, a.modulus) * bm;
        const r = (@as(u128, a.residue) + @as(u128, a.modulus) * k) % lcm;
        if (r > std.math.maxInt(u64)) return bottom;
        if (lcm > std.math.maxInt(u64)) return constant(@intCast(r));
        return .{ .modulus = @intCast(lcm), .residue = @intCast(r) };
    }
    pub fn fromWide(m: u128, r: u128) @This() {
        if (m == 0) return constant(@truncate(r));
        const rr = r % m;
        if (rr > std.math.maxInt(u64)) return bottom;
        if (m > std.math.maxInt(u64)) return constant(@intCast(rr));
        return .{ .modulus = @intCast(m), .residue = @intCast(rr) };
    }
};
pub const Op = enum { unknown, constant, add, sub, mul, bit_and, bit_or, bit_xor, bit_not, shl, lshr, ashr, umin, umax, smin, smax, select };
fn bitOp(op: Op) kb.Op {
    return switch (op) {
        .mul => .unknown,
        inline else => |tag| @field(kb.Op, @tagName(tag)),
    };
}

pub const ModularStrideRange64 = struct {
    facts: kb.KnownBitsRange64 = kb.KnownBitsRange64.top,
    /// Base stride is monotonically GCD-joined by E-Class merge. Reduction does
    /// not strengthen this stored history; effectiveStride adds known low bits.
    stride: ModularStride64 = ModularStride64.top,
    pub const top: @This() = .{};
    pub const bottom: @This() = .{ .facts = kb.KnownBitsRange64.bottom, .stride = ModularStride64.bottom };
    pub fn constant(v: u64) @This() {
        return .{ .facts = kb.KnownBitsRange64.constant(v), .stride = ModularStride64.constant(v) };
    }
    pub fn isBottom(self: @This()) bool {
        return self.facts.is_bottom or self.stride.is_bottom;
    }
    pub fn contains(self: @This(), v: u64) bool {
        return !self.isBottom() and self.facts.contains(v) and self.stride.contains(v);
    }
    pub fn effectiveStride(self: @This()) ModularStride64 {
        if (self.isBottom()) return ModularStride64.bottom;
        if (self.facts.constantValue()) |v| return self.stride.meet(ModularStride64.constant(v));
        const low = self.facts.fixedLowBits();
        const extra = if (low.count == 64) ModularStride64.constant(low.residue) else ModularStride64{ .modulus = @as(u64, 1) << @as(u6, @intCast(low.count)), .residue = low.residue };
        return self.stride.meet(extra);
    }
    fn endpoints(s: ModularStride64, lo: u64, hi: u64) ?struct { lo: u64, hi: u64 } {
        if (s.is_bottom or lo > hi) return null;
        if (s.modulus == 0) return if (s.residue >= lo and s.residue <= hi) .{ .lo = s.residue, .hi = s.residue } else null;
        const m: u128 = s.modulus;
        const r: u128 = s.residue;
        const first = r + (if (lo > r) (@as(u128, lo) - r + m - 1) / m else 0) * m;
        if (first > hi) return null;
        const last = r + ((@as(u128, hi) - r) / m) * m;
        return .{ .lo = @intCast(first), .hi = @intCast(last) };
    }
    /// Sound mutual reduction, with exact CRT low-prefix and residue endpoint
    /// rounding. Bounded passes avoid arbitrary bit/modulus interval creep.
    /// Non-contiguous unknown high-bit correlations remain conservative.
    pub fn reduce(input: @This()) @This() {
        var out = input;
        out.stride = out.stride.canonical();
        out.facts = out.facts.reduce();
        if (out.isBottom()) return bottom;
        for (0..3) |_| {
            const s = out.effectiveStride();
            if (s.is_bottom) return bottom;
            if (s.modulus == 0) {
                out.facts = out.facts.meet(kb.KnownBitsRange64.constant(s.residue));
                if (out.isBottom()) return bottom;
                return out;
            }
            const zeros: u7 = @intCast(@ctz(s.modulus));
            const mask: u64 = if (zeros == 0) 0 else (@as(u64, 1) << @as(u6, @intCast(zeros))) - 1;
            var tightened = out.facts;
            tightened.bits.ones |= s.residue & mask;
            tightened.bits.zeros |= (~s.residue) & mask;
            tightened = tightened.reduce();
            if (tightened.is_bottom) return bottom;
            const end = endpoints(s, tightened.range.umin, tightened.range.umax) orelse return bottom;
            tightened.range.umin = end.lo;
            tightened.range.umax = end.hi;
            // Signed endpoints: split into positive and negative unsigned halves.
            const sign = @as(u64, 1) << 63;
            var smin: i64 = std.math.maxInt(i64);
            var smax: i64 = std.math.minInt(i64);
            var found = false;
            if (tightened.range.smax >= 0) {
                const lo = @max(end.lo, @as(u64, @intCast(@max(0, tightened.range.smin))));
                const hi = @min(end.hi, @as(u64, @intCast(tightened.range.smax)));
                if (endpoints(s, lo, hi)) |e| {
                    smin = @min(smin, @as(i64, @intCast(e.lo)));
                    smax = @max(smax, @as(i64, @intCast(e.hi)));
                    found = true;
                }
            }
            if (tightened.range.smin < 0) {
                const lo = @max(end.lo, @as(u64, @bitCast(tightened.range.smin)));
                const hi = @min(end.hi, @as(u64, @bitCast(@min(-1, tightened.range.smax))));
                if (lo >= sign) if (endpoints(s, lo, hi)) |e| {
                    smin = @min(smin, @as(i64, @bitCast(e.lo)));
                    smax = @max(smax, @as(i64, @bitCast(e.hi)));
                    found = true;
                };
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
    pub fn meet(a: @This(), b: @This()) @This() {
        return (@This(){ .facts = a.facts.meet(b.facts), .stride = a.effectiveStride().meet(b.effectiveStride()) }).reduce();
    }
    pub fn join(a: @This(), b: @This()) @This() {
        if (a.isBottom()) return b.reduce();
        if (b.isBottom()) return a.reduce();
        return (@This(){ .facts = a.facts.join(b.facts), .stride = a.effectiveStride().join(b.effectiveStride()) }).reduce();
    }
    pub fn isAligned(self: @This(), alignment: u64) bool {
        if (self.isBottom() or alignment == 0) return false;
        const stride = self.effectiveStride();
        if (stride.is_bottom) return false;
        // Congruences also certify non-power-of-two tile alignments.
        return stride.residue % alignment == 0 and
            (stride.modulus == 0 or stride.modulus % alignment == 0);
    }
    pub fn transfer(op: Op, a_: @This(), b_: @This(), c_: @This()) @This() {
        const a = a_.reduce();
        const b = b_.reduce();
        const c = c_.reduce();
        if (op == .unknown) return top;
        if (op == .constant) return a;
        if (a.isBottom() or (op != .bit_not and b.isBottom()) or (op == .select and c.isBottom())) return bottom;
        if (op == .select) return if (a.facts.knownNonZero()) b else if (a.facts.constantValue() == 0) c else b.join(c);
        var out = @This(){ .facts = kb.KnownBitsRange64.transfer(bitOp(op), a.facts, b.facts, c.facts) };
        const sa = a.effectiveStride();
        const sb = b.effectiveStride();
        switch (op) {
            .add, .sub => {
                const nowrap = if (op == .add) @as(u128, a.facts.range.umax) + b.facts.range.umax <= std.math.maxInt(u64) else a.facts.range.umin >= b.facts.range.umax;
                var m = gcd(sa.modulus, sb.modulus);
                if (!nowrap) m = gcd(m, P);
                const value: i128 = if (op == .add) @as(i128, sa.residue) + sb.residue else @as(i128, sa.residue) - sb.residue;
                out.stride = ModularStride64.fromWide(m, if (m == 0) residueSigned(value, P) else residueSigned(value, m));
            },
            .mul => {
                const lo = @as(u128, a.facts.range.umin) * b.facts.range.umin;
                const hi = @as(u128, a.facts.range.umax) * b.facts.range.umax;
                const nowrap = hi <= std.math.maxInt(u64);
                var m = gcd(@as(u128, sa.modulus) * sb.modulus, gcd(@as(u128, sa.modulus) * sb.residue, @as(u128, sb.modulus) * sa.residue));
                if (!nowrap) m = gcd(m, P);
                out.stride = ModularStride64.fromWide(m, (@as(u128, sa.residue) * sb.residue) % P);
                out.facts = kb.KnownBitsRange64.top;
                if (nowrap) {
                    out.facts.range.umin = @intCast(lo);
                    out.facts.range.umax = @intCast(hi);
                }
            },
            .shl => {
                if (b.facts.constantValue()) |s| {
                    if (s >= 64) return constant(0);
                    return transfer(.mul, a, constant(@as(u64, 1) << @as(u6, @intCast(s))), top);
                }
            },
            .lshr => {
                if (b.facts.constantValue()) |s| {
                    if (s >= 64) return constant(0);
                    const shift: u6 = @intCast(s);
                    const divisor = @as(u64, 1) << shift;
                    if (sa.modulus == 0) out.stride = ModularStride64.constant(sa.residue >> shift) else if (sa.modulus % divisor == 0) out.stride = .{ .modulus = sa.modulus / divisor, .residue = sa.residue >> shift };
                }
            },
            .umin, .umax, .smin, .smax => out.stride = sa.join(sb),
            else => {},
        }
        return out.reduce();
    }
    /// GCD base-stride weakening <=64 transitions, plus bounded KnownBits
    /// refinement <=585. Never feed effective CRT strengthening back to base.
    pub fn mergeInto(a: *@This(), b: @This()) DidMerge {
        // Identical already-reduced knowledge adds no information; in
        // particular do not restart a bounded mutual-reduction pass.
        if (std.meta.eql(a.*, b)) return .none;
        const old = a.*;
        var result = bottom;
        if (!old.isBottom() and !b.isBottom() and !old.effectiveStride().meet(b.effectiveStride()).is_bottom) {
            const stride = old.stride.join(b.stride);
            const candidate = (@This(){ .facts = old.facts.meet(b.facts), .stride = stride }).reduce();
            if (!candidate.isBottom()) {
                var facts = old.facts;
                _ = kb.KnownBitsRange64.mergeBoundedInto(&facts, candidate.facts);
                result = .{ .facts = facts, .stride = stride };
            }
        }
        a.* = result;
        return .{ .a_changed = !std.meta.eql(old, result), .b_changed = !std.meta.eql(b, result) };
    }
};

pub fn ModularStrideAnalysis(comptime Language: type, comptime Adapter: type) type {
    return struct {
        pub const Data = ModularStrideRange64;
        pub fn make(graph: anytype, n: *const Language) Data {
            const op = Adapter.op(n);
            const kids = n.children();
            if (op == .unknown) {
                if (comptime @hasDecl(Adapter, "inputFacts")) return Adapter.inputFacts(n).reduce();
                return Data.top;
            }
            const arity: usize = if (op == .constant) 0 else if (op == .bit_not) 1 else if (op == .select) 3 else 2;
            if (kids.len != arity) return Data.top;
            if (op == .constant) return Data.constant(Adapter.constantValue(n));
            return Data.transfer(op, graph.classData(kids[0]).*, if (arity >= 2) graph.classData(kids[1]).* else Data.top, if (arity == 3) graph.classData(kids[2]).* else Data.top);
        }
        pub fn merge(a: *Data, b: Data) DidMerge {
            return Data.mergeInto(a, b);
        }
    };
}
