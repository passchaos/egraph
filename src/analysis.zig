const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;

/// Result of merging two `Analysis.Data` semilattice values `a` and `b` into `a`.
pub const DidMerge = struct {
    /// True if `a` changed (became strictly greater in the semilattice).
    a_changed: bool,
    /// True if the merged result differs from `b` (meaning `b`'s parents may gain info).
    b_changed: bool,

    pub const none: DidMerge = .{ .a_changed = false, .b_changed = false };
    pub const left: DidMerge = .{ .a_changed = true, .b_changed = false };
    pub const right: DidMerge = .{ .a_changed = false, .b_changed = true };
    pub const both: DidMerge = .{ .a_changed = true, .b_changed = true };
};

/// Default no-op `Analysis` for e-graphs that do not attach per-class metadata.
pub const NoAnalysis = struct {
    pub const Data = void;

    pub fn make(_: anytype, _: anytype) Data {}

    pub fn merge(_: *Data, _: Data) DidMerge {
        return .none;
    }
};

pub fn validateAnalysis(comptime Analysis: type) void {
    comptime {
        if (!@hasDecl(Analysis, "Data")) {
            @compileError(@typeName(Analysis) ++ " must declare `pub const Data: type`");
        }
        if (!@hasDecl(Analysis, "make")) {
            @compileError(@typeName(Analysis) ++ " must declare `pub fn make(...) Data`");
        }
        if (!@hasDecl(Analysis, "merge")) {
            @compileError(@typeName(Analysis) ++ " must declare `pub fn merge(...) DidMerge`");
        }
    }
}

pub fn callMake(
    comptime Analysis: type,
    analysis: *Analysis,
    egraph: anytype,
    enode: anytype,
) Allocator.Error!Analysis.Data {
    const fn_info = @typeInfo(@TypeOf(Analysis.make)).@"fn";
    const result = switch (fn_info.params.len) {
        2 => Analysis.make(egraph, enode),
        3 => Analysis.make(analysis, egraph, enode),
        else => @compileError(@typeName(Analysis) ++ ".make must accept 2 params (egraph, enode) or 3 params (self, egraph, enode)"),
    };
    return switch (@typeInfo(@TypeOf(result))) {
        .error_union => result,
        else => result,
    };
}

pub fn callMerge(
    comptime Analysis: type,
    analysis: *Analysis,
    a: *Analysis.Data,
    b: Analysis.Data,
) Allocator.Error!DidMerge {
    const fn_info = @typeInfo(@TypeOf(Analysis.merge)).@"fn";
    const result = switch (fn_info.params.len) {
        2 => Analysis.merge(a, b),
        3 => Analysis.merge(analysis, a, b),
        else => @compileError(@typeName(Analysis) ++ ".merge must accept 2 params (a, b) or 3 params (self, a, b)"),
    };
    return switch (@typeInfo(@TypeOf(result))) {
        .error_union => result,
        else => result,
    };
}

pub fn callModify(
    comptime Analysis: type,
    analysis: *Analysis,
    egraph: anytype,
    id: Id,
) Allocator.Error!void {
    if (!@hasDecl(Analysis, "modify")) return;
    const fn_info = @typeInfo(@TypeOf(Analysis.modify)).@"fn";
    const result = switch (fn_info.params.len) {
        2 => Analysis.modify(egraph, id),
        3 => Analysis.modify(analysis, egraph, id),
        else => @compileError(@typeName(Analysis) ++ ".modify must accept 2 params (egraph, id) or 3 params (self, egraph, id)"),
    };
    return switch (@typeInfo(@TypeOf(result))) {
        .error_union => result,
        else => {},
    };
}

pub fn callDeinitData(
    comptime Analysis: type,
    analysis: *Analysis,
    data: *Analysis.Data,
    allocator: Allocator,
) void {
    if (!@hasDecl(Analysis, "deinitData")) return;
    const fn_info = @typeInfo(@TypeOf(Analysis.deinitData)).@"fn";
    switch (fn_info.params.len) {
        2 => Analysis.deinitData(data, allocator),
        3 => Analysis.deinitData(analysis, data, allocator),
        else => @compileError(@typeName(Analysis) ++ ".deinitData must accept 2 params (data, allocator) or 3 params (self, data, allocator)"),
    }
}

// ============================================================================
// G7 Builtin Zero-Allocation Lattice Analyses & Conditional Rewrite Predicates
// ============================================================================

/// 3-bit bitmask sign lattice (`neg=1, zero=2, pos=4`).
/// Merging two equal e-classes computes their **intersection (`meet`)**,
/// monotonically tightening known sign facts (e.g. `non_negative ⊓ non_zero = positive`)!
pub const KnownSign = enum(u8) {
    /// Empty / contradictory set (unreachable).
    bottom = 0,
    /// Strictly `< 0`.
    negative = 0b001,
    /// Strictly `== 0`.
    zero = 0b010,
    /// `<= 0`.
    non_positive = 0b011,
    /// Strictly `> 0`.
    positive = 0b100,
    /// Strictly `!= 0`.
    non_zero = 0b101,
    /// `>= 0`.
    non_negative = 0b110,
    /// Unconstrained (`top`).
    unknown = 0b111,

    pub inline fn fromI64(v: i64) KnownSign {
        if (v < 0) return .negative;
        if (v > 0) return .positive;
        return .zero;
    }

    pub inline fn fromF64(v: f64) KnownSign {
        if (std.math.isNan(v)) return .unknown;
        if (v < 0.0) return .negative;
        if (v > 0.0) return .positive;
        return .zero;
    }

    /// Semilattice intersection (tightening when two equivalent e-nodes merge).
    pub inline fn meet(a: KnownSign, b: KnownSign) KnownSign {
        return @enumFromInt(@intFromEnum(a) & @intFromEnum(b));
    }

    /// Semilattice union (hull across branches).
    pub inline fn join(a: KnownSign, b: KnownSign) KnownSign {
        return @enumFromInt(@intFromEnum(a) | @intFromEnum(b));
    }

    pub inline fn mergeInto(a: *KnownSign, b: KnownSign) DidMerge {
        const res = a.meet(b);
        const a_chg = (res != a.*);
        const b_chg = (res != b);
        a.* = res;
        return .{ .a_changed = a_chg, .b_changed = b_chg };
    }

    pub inline fn isZero(self: KnownSign) bool {
        return self == .zero;
    }

    pub inline fn isNonZero(self: KnownSign) bool {
        return self == .positive or self == .negative or self == .non_zero;
    }

    pub inline fn isPositive(self: KnownSign) bool {
        return self == .positive;
    }

    pub inline fn isNonNegative(self: KnownSign) bool {
        return self == .zero or self == .positive or self == .non_negative;
    }

    pub inline fn isNegative(self: KnownSign) bool {
        return self == .negative;
    }

    pub inline fn isNonPositive(self: KnownSign) bool {
        return self == .zero or self == .negative or self == .non_positive;
    }

    pub fn neg(self: KnownSign) KnownSign {
        const bits = @intFromEnum(self);
        const has_neg = (bits & 0b001) != 0;
        const has_zero = (bits & 0b010) != 0;
        const has_pos = (bits & 0b100) != 0;
        const out: u8 = (@as(u8, @intFromBool(has_pos)) << 0) |
            (@as(u8, @intFromBool(has_zero)) << 1) |
            (@as(u8, @intFromBool(has_neg)) << 2);
        return @enumFromInt(out);
    }

    pub fn abs(self: KnownSign) KnownSign {
        if (self == .bottom) return .bottom;
        const bits = @intFromEnum(self);
        const has_zero = (bits & 0b010) != 0;
        const has_nonzero = (bits & 0b101) != 0;
        const out: u8 = (@as(u8, @intFromBool(has_zero)) << 1) |
            (@as(u8, @intFromBool(has_nonzero)) << 2);
        return @enumFromInt(out);
    }

    pub fn add(a: KnownSign, b: KnownSign) KnownSign {
        if (a == .bottom or b == .bottom) return .bottom;
        if (a == .zero) return b;
        if (b == .zero) return a;
        if (a == .positive and b.isNonNegative()) return .positive;
        if (b == .positive and a.isNonNegative()) return .positive;
        if (a.isNonNegative() and b.isNonNegative()) return .non_negative;
        if (a == .negative and b.isNonPositive()) return .negative;
        if (b == .negative and a.isNonPositive()) return .negative;
        if (a.isNonPositive() and b.isNonPositive()) return .non_positive;
        return .unknown;
    }

    pub fn mul(a: KnownSign, b: KnownSign) KnownSign {
        if (a == .bottom or b == .bottom) return .bottom;
        if (a == .zero or b == .zero) return .zero;
        const ab = @intFromEnum(a);
        const bb = @intFromEnum(b);
        var out: u8 = 0;
        if (((ab & 0b010) != 0) or ((bb & 0b010) != 0)) out |= 0b010;
        if (((ab & 0b100) != 0 and (bb & 0b100) != 0) or ((ab & 0b001) != 0 and (bb & 0b001) != 0)) out |= 0b100;
        if (((ab & 0b100) != 0 and (bb & 0b001) != 0) or ((ab & 0b001) != 0 and (bb & 0b100) != 0)) out |= 0b001;
        return @enumFromInt(out);
    }
};

/// Closed 64-bit signed integer interval `[lo, hi]` (`lo > hi` represents `bottom`).
/// Zero heap allocations; `meet` intersects bounds when e-classes merge!
pub const I64Interval = struct {
    lo: i64 = std.math.minInt(i64),
    hi: i64 = std.math.maxInt(i64),

    pub const top: I64Interval = .{ .lo = std.math.minInt(i64), .hi = std.math.maxInt(i64) };
    pub const bottom: I64Interval = .{ .lo = 1, .hi = 0 };
    pub const non_negative: I64Interval = .{ .lo = 0, .hi = std.math.maxInt(i64) };
    pub const positive: I64Interval = .{ .lo = 1, .hi = std.math.maxInt(i64) };

    pub inline fn exact(v: i64) I64Interval {
        return .{ .lo = v, .hi = v };
    }

    pub inline fn range(lo: i64, hi: i64) I64Interval {
        return if (lo <= hi) .{ .lo = lo, .hi = hi } else bottom;
    }

    pub inline fn isBottom(self: I64Interval) bool {
        return self.lo > self.hi;
    }

    pub inline fn isTop(self: I64Interval) bool {
        return self.lo == std.math.minInt(i64) and self.hi == std.math.maxInt(i64);
    }

    pub inline fn isExact(self: I64Interval) ?i64 {
        return if (!self.isBottom() and self.lo == self.hi) self.lo else null;
    }

    pub inline fn contains(self: I64Interval, v: i64) bool {
        return !self.isBottom() and v >= self.lo and v <= self.hi;
    }

    pub inline fn isPositive(self: I64Interval) bool {
        return !self.isBottom() and self.lo > 0;
    }

    pub inline fn isNonNegative(self: I64Interval) bool {
        return !self.isBottom() and self.lo >= 0;
    }

    pub inline fn isNegative(self: I64Interval) bool {
        return !self.isBottom() and self.hi < 0;
    }

    pub inline fn isNonPositive(self: I64Interval) bool {
        return !self.isBottom() and self.hi <= 0;
    }

    pub inline fn isNonZero(self: I64Interval) bool {
        return self.isPositive() or self.isNegative();
    }

    pub inline fn alwaysLe(self: I64Interval, other: I64Interval) bool {
        return !self.isBottom() and !other.isBottom() and self.hi <= other.lo;
    }

    pub inline fn alwaysGe(self: I64Interval, other: I64Interval) bool {
        return !self.isBottom() and !other.isBottom() and self.lo >= other.hi;
    }

    pub inline fn toSign(self: I64Interval) KnownSign {
        if (self.isBottom()) return .bottom;
        if (self.lo == 0 and self.hi == 0) return .zero;
        if (self.lo > 0) return .positive;
        if (self.hi < 0) return .negative;
        if (self.lo >= 0) return .non_negative;
        if (self.hi <= 0) return .non_positive;
        return .unknown;
    }

    /// Tightening intersection on e-class equivalence merge.
    pub inline fn meet(a: I64Interval, b: I64Interval) I64Interval {
        if (a.isBottom() or b.isBottom()) return bottom;
        return range(@max(a.lo, b.lo), @min(a.hi, b.hi));
    }

    /// Sound hull across union branches.
    pub inline fn join(a: I64Interval, b: I64Interval) I64Interval {
        if (a.isBottom()) return b;
        if (b.isBottom()) return a;
        return .{ .lo = @min(a.lo, b.lo), .hi = @max(a.hi, b.hi) };
    }

    pub inline fn mergeInto(a: *I64Interval, b: I64Interval) DidMerge {
        const res = a.meet(b);
        const a_chg = (res.lo != a.lo or res.hi != a.hi);
        const b_chg = (res.lo != b.lo or res.hi != b.hi);
        a.* = res;
        return .{ .a_changed = a_chg, .b_changed = b_chg };
    }

    pub fn add(a: I64Interval, b: I64Interval) I64Interval {
        if (a.isBottom() or b.isBottom()) return bottom;
        const lo_ov = @addWithOverflow(a.lo, b.lo);
        const hi_ov = @addWithOverflow(a.hi, b.hi);
        if (lo_ov[1] != 0 or hi_ov[1] != 0) return top;
        return .{ .lo = lo_ov[0], .hi = hi_ov[0] };
    }

    pub fn sub(a: I64Interval, b: I64Interval) I64Interval {
        if (a.isBottom() or b.isBottom()) return bottom;
        const lo_ov = @subWithOverflow(a.lo, b.hi);
        const hi_ov = @subWithOverflow(a.hi, b.lo);
        if (lo_ov[1] != 0 or hi_ov[1] != 0) return top;
        return .{ .lo = lo_ov[0], .hi = hi_ov[0] };
    }

    pub fn neg(a: I64Interval) I64Interval {
        if (a.isBottom()) return bottom;
        if (a.lo == std.math.minInt(i64)) return top;
        return .{ .lo = -a.hi, .hi = -a.lo };
    }

    pub fn abs(a: I64Interval) I64Interval {
        if (a.isBottom()) return bottom;
        if (a.lo >= 0) return a;
        if (a.lo == std.math.minInt(i64)) return non_negative;
        if (a.hi <= 0) return .{ .lo = -a.hi, .hi = -a.lo };
        return .{ .lo = 0, .hi = @max(-a.lo, a.hi) };
    }

    pub fn mul(a: I64Interval, b: I64Interval) I64Interval {
        if (a.isBottom() or b.isBottom()) return bottom;
        const p1 = @mulWithOverflow(a.lo, b.lo);
        const p2 = @mulWithOverflow(a.lo, b.hi);
        const p3 = @mulWithOverflow(a.hi, b.lo);
        const p4 = @mulWithOverflow(a.hi, b.hi);
        if ((p1[1] | p2[1] | p3[1] | p4[1]) != 0) return top;
        const lo = @min(@min(p1[0], p2[0]), @min(p3[0], p4[0]));
        const hi = @max(@max(p1[0], p2[0]), @max(p3[0], p4[0]));
        return .{ .lo = lo, .hi = hi };
    }

    pub fn minOp(a: I64Interval, b: I64Interval) I64Interval {
        if (a.isBottom() or b.isBottom()) return bottom;
        return .{ .lo = @min(a.lo, b.lo), .hi = @min(a.hi, b.hi) };
    }

    pub fn maxOp(a: I64Interval, b: I64Interval) I64Interval {
        if (a.isBottom() or b.isBottom()) return bottom;
        return .{ .lo = @max(a.lo, b.lo), .hi = @max(a.hi, b.hi) };
    }
};

/// IEEE-754 aware floating-point interval `[lo, hi]` tracking `NaN`, `±Inf`, and `-0.0`
/// explicitly for bit-exact (`0-ULP`) sound ML & physics rewrites (Axiom/Forge/Elen).
pub const F64FiniteRange = struct {
    lo: f64 = -std.math.inf(f64),
    hi: f64 = std.math.inf(f64),
    may_be_nan: bool = true,
    may_be_inf: bool = true,
    may_be_neg_zero: bool = true,
    is_bottom: bool = false,

    pub const top: F64FiniteRange = .{};
    pub const bottom: F64FiniteRange = .{
        .lo = 1.0,
        .hi = 0.0,
        .may_be_nan = false,
        .may_be_inf = false,
        .may_be_neg_zero = false,
        .is_bottom = true,
    };

    pub fn constant(v: f64) F64FiniteRange {
        if (std.math.isNan(v)) {
            return .{
                .lo = 1.0,
                .hi = 0.0,
                .may_be_nan = true,
                .may_be_inf = false,
                .may_be_neg_zero = false,
                .is_bottom = false,
            };
        }
        const neg_z = (v == 0.0 and std.math.signbit(v));
        return .{
            .lo = v,
            .hi = v,
            .may_be_nan = false,
            .may_be_inf = std.math.isInf(v),
            .may_be_neg_zero = neg_z,
            .is_bottom = false,
        };
    }

    pub fn finite(lo: f64, hi: f64) F64FiniteRange {
        if (std.math.isNan(lo) or std.math.isNan(hi) or lo > hi) return bottom;
        return .{
            .lo = lo,
            .hi = hi,
            .may_be_nan = false,
            .may_be_inf = std.math.isInf(lo) or std.math.isInf(hi),
            .may_be_neg_zero = (lo <= 0.0 and hi >= 0.0),
            .is_bottom = false,
        };
    }

    pub fn nonNegativeFinite() F64FiniteRange {
        return .{
            .lo = 0.0,
            .hi = std.math.floatMax(f64),
            .may_be_nan = false,
            .may_be_inf = false,
            .may_be_neg_zero = false,
            .is_bottom = false,
        };
    }

    pub fn positiveFinite() F64FiniteRange {
        return .{
            .lo = std.math.floatMin(f64),
            .hi = std.math.floatMax(f64),
            .may_be_nan = false,
            .may_be_inf = false,
            .may_be_neg_zero = false,
            .is_bottom = false,
        };
    }

    pub inline fn isNonNaN(self: F64FiniteRange) bool {
        return !self.is_bottom and !self.may_be_nan;
    }

    pub inline fn isFinite(self: F64FiniteRange) bool {
        return !self.is_bottom and !self.may_be_nan and !self.may_be_inf and
            self.lo <= self.hi and !std.math.isInf(self.lo) and !std.math.isInf(self.hi);
    }

    pub inline fn isPositive(self: F64FiniteRange) bool {
        return self.isNonNaN() and self.lo <= self.hi and self.lo > 0.0;
    }

    pub inline fn isNegative(self: F64FiniteRange) bool {
        return self.isNonNaN() and self.lo <= self.hi and self.hi < 0.0;
    }

    pub inline fn isNonNegative(self: F64FiniteRange) bool {
        return self.isNonNaN() and self.lo <= self.hi and self.lo >= 0.0;
    }

    /// True iff `x >= +0.0` (finite or +Inf, non-NaN, and provably NOT `-0.0`!).
    /// Exact IEEE-754 guard for bit-exact `sqrt(x * x) -> x` and `x + 0.0 -> x`.
    pub inline fn isStrictlyNonNegativeNoNegZero(self: F64FiniteRange) bool {
        return self.isNonNegative() and !self.may_be_neg_zero;
    }

    pub inline fn isNonZero(self: F64FiniteRange) bool {
        return self.isPositive() or self.isNegative();
    }

    pub inline fn isExactFinite(self: F64FiniteRange) ?f64 {
        if (!self.isFinite() or self.lo != self.hi) return null;
        if (self.lo == 0.0 and self.may_be_neg_zero) return -0.0;
        return self.lo;
    }

    pub inline fn alwaysLe(self: F64FiniteRange, other: F64FiniteRange) bool {
        return self.isNonNaN() and other.isNonNaN() and self.lo <= self.hi and other.lo <= other.hi and self.hi <= other.lo;
    }

    pub fn eql(a: F64FiniteRange, b: F64FiniteRange) bool {
        return a.is_bottom == b.is_bottom and
            a.may_be_nan == b.may_be_nan and
            a.may_be_inf == b.may_be_inf and
            a.may_be_neg_zero == b.may_be_neg_zero and
            @as(u64, @bitCast(a.lo)) == @as(u64, @bitCast(b.lo)) and
            @as(u64, @bitCast(a.hi)) == @as(u64, @bitCast(b.hi));
    }

    pub fn meet(a: F64FiniteRange, b: F64FiniteRange) F64FiniteRange {
        if (a.is_bottom or b.is_bottom) return bottom;
        const n_nan = a.may_be_nan and b.may_be_nan;
        const n_inf = a.may_be_inf and b.may_be_inf;
        const n_lo = @max(a.lo, b.lo);
        const n_hi = @min(a.hi, b.hi);
        const range_empty = n_lo > n_hi;
        if (range_empty and !n_nan) return bottom;
        const n_neg_z = a.may_be_neg_zero and b.may_be_neg_zero and (!range_empty and n_lo <= 0.0 and n_hi >= 0.0);
        return .{
            .lo = if (range_empty) 1.0 else n_lo,
            .hi = if (range_empty) 0.0 else n_hi,
            .may_be_nan = n_nan,
            .may_be_inf = n_inf and !range_empty and (std.math.isInf(n_lo) or std.math.isInf(n_hi)),
            .may_be_neg_zero = n_neg_z,
            .is_bottom = false,
        };
    }

    pub fn mergeInto(a: *F64FiniteRange, b: F64FiniteRange) DidMerge {
        const res = a.meet(b);
        const a_chg = !eql(res, a.*);
        const b_chg = !eql(res, b);
        a.* = res;
        return .{ .a_changed = a_chg, .b_changed = b_chg };
    }

    pub fn add(a: F64FiniteRange, b: F64FiniteRange) F64FiniteRange {
        if (a.is_bottom or b.is_bottom) return bottom;
        if (!a.isFinite() or !b.isFinite()) return top;
        const lo = a.lo + b.lo;
        const hi = a.hi + b.hi;
        return .{
            .lo = lo,
            .hi = hi,
            .may_be_nan = false,
            .may_be_inf = std.math.isInf(lo) or std.math.isInf(hi),
            .may_be_neg_zero = a.may_be_neg_zero and b.may_be_neg_zero,
            .is_bottom = false,
        };
    }

    pub fn sub(a: F64FiniteRange, b: F64FiniteRange) F64FiniteRange {
        if (a.is_bottom or b.is_bottom) return bottom;
        if (!a.isFinite() or !b.isFinite()) return top;
        const lo = a.lo - b.hi;
        const hi = a.hi - b.lo;
        return .{
            .lo = lo,
            .hi = hi,
            .may_be_nan = false,
            .may_be_inf = std.math.isInf(lo) or std.math.isInf(hi),
            .may_be_neg_zero = (lo <= 0.0 and hi >= 0.0) and a.may_be_neg_zero,
            .is_bottom = false,
        };
    }

    pub fn mul(a: F64FiniteRange, b: F64FiniteRange) F64FiniteRange {
        if (a.is_bottom or b.is_bottom) return bottom;
        if (!a.isFinite() or !b.isFinite()) return top;
        const p1 = a.lo * b.lo;
        const p2 = a.lo * b.hi;
        const p3 = a.hi * b.lo;
        const p4 = a.hi * b.hi;
        const lo = @min(@min(p1, p2), @min(p3, p4));
        const hi = @max(@max(p1, p2), @max(p3, p4));
        const can_neg_z = (lo <= 0.0 and hi >= 0.0) and (a.lo < 0.0 or b.lo < 0.0 or a.may_be_neg_zero or b.may_be_neg_zero);
        return .{
            .lo = lo,
            .hi = hi,
            .may_be_nan = false,
            .may_be_inf = std.math.isInf(lo) or std.math.isInf(hi),
            .may_be_neg_zero = can_neg_z,
            .is_bottom = false,
        };
    }

    pub fn sqrt(a: F64FiniteRange) F64FiniteRange {
        if (a.is_bottom) return bottom;
        if (!a.isNonNegative()) return top;
        const lo = @sqrt(a.lo);
        const hi = @sqrt(a.hi);
        return .{
            .lo = lo,
            .hi = hi,
            .may_be_nan = false,
            .may_be_inf = a.may_be_inf or std.math.isInf(hi),
            .may_be_neg_zero = a.may_be_neg_zero,
            .is_bottom = false,
        };
    }

    pub fn minOp(a: F64FiniteRange, b: F64FiniteRange) F64FiniteRange {
        if (a.is_bottom or b.is_bottom) return bottom;
        if (!a.isNonNaN() or !b.isNonNaN()) return top;
        return .{
            .lo = @min(a.lo, b.lo),
            .hi = @min(a.hi, b.hi),
            .may_be_nan = false,
            .may_be_inf = a.may_be_inf or b.may_be_inf,
            .may_be_neg_zero = a.may_be_neg_zero or b.may_be_neg_zero,
            .is_bottom = false,
        };
    }

    pub fn maxOp(a: F64FiniteRange, b: F64FiniteRange) F64FiniteRange {
        if (a.is_bottom or b.is_bottom) return bottom;
        if (!a.isNonNaN() or !b.isNonNaN()) return top;
        return .{
            .lo = @max(a.lo, b.lo),
            .hi = @max(a.hi, b.hi),
            .may_be_nan = false,
            .may_be_inf = a.may_be_inf or b.may_be_inf,
            .may_be_neg_zero = a.may_be_neg_zero and b.may_be_neg_zero,
            .is_bottom = false,
        };
    }
};

/// Unified zero-allocation interval & sign lattice payload (`KnownSign` + `I64Interval` + `F64FiniteRange`).
pub const IntervalData = struct {
    sign: KnownSign = .unknown,
    i64_range: I64Interval = .top,
    f64_range: F64FiniteRange = .top,

    pub const top: IntervalData = .{};

    pub fn fromI64(v: i64) IntervalData {
        return .{
            .sign = KnownSign.fromI64(v),
            .i64_range = I64Interval.exact(v),
            .f64_range = F64FiniteRange.constant(@floatFromInt(v)),
        };
    }

    pub fn fromI64Range(r: I64Interval) IntervalData {
        return .{
            .sign = r.toSign(),
            .i64_range = r,
            .f64_range = if (r.isBottom()) .bottom else F64FiniteRange.finite(@floatFromInt(r.lo), @floatFromInt(r.hi)),
        };
    }

    pub fn fromF64(v: f64) IntervalData {
        return .{
            .sign = KnownSign.fromF64(v),
            .i64_range = .top,
            .f64_range = F64FiniteRange.constant(v),
        };
    }

    pub fn fromF64Range(r: F64FiniteRange) IntervalData {
        const s: KnownSign = if (r.is_bottom)
            .bottom
        else if (r.isPositive())
            .positive
        else if (r.isNegative())
            .negative
        else if (r.isNonNegative())
            .non_negative
        else
            .unknown;
        return .{
            .sign = s,
            .i64_range = .top,
            .f64_range = r,
        };
    }

    pub fn mergeInto(a: *IntervalData, b: IntervalData) DidMerge {
        const dm_s = a.sign.mergeInto(b.sign);
        const dm_i = a.i64_range.mergeInto(b.i64_range);
        const dm_f = a.f64_range.mergeInto(b.f64_range);
        // Cross-tighten `sign` from narrowed `i64_range` / `f64_range`!
        const tightened_s = a.sign.meet(a.i64_range.toSign());
        const extra_chg = (tightened_s != a.sign);
        a.sign = tightened_s;
        return .{
            .a_changed = dm_s.a_changed or dm_i.a_changed or dm_f.a_changed or extra_chg,
            .b_changed = dm_s.b_changed or dm_i.b_changed or dm_f.b_changed or (tightened_s != b.sign),
        };
    }

    pub inline fn isNonZero(self: IntervalData) bool {
        return self.sign.isNonZero() or self.i64_range.isNonZero() or self.f64_range.isNonZero();
    }

    pub inline fn isPositive(self: IntervalData) bool {
        return self.sign.isPositive() or self.i64_range.isPositive() or self.f64_range.isPositive();
    }

    pub inline fn isNonNegative(self: IntervalData) bool {
        return self.sign.isNonNegative() or self.i64_range.isNonNegative() or self.f64_range.isNonNegative();
    }

    pub inline fn isFiniteNonNaN(self: IntervalData) bool {
        return self.f64_range.isFinite();
    }
};

/// Zero-overhead comptime combinator pairing ANY two `Analysis` types into a single
/// product analysis (`Data = struct { first: A.Data, second: B.Data }`).
pub fn ProductAnalysis(comptime A: type, comptime B: type) type {
    validateAnalysis(A);
    validateAnalysis(B);

    return struct {
        const Self = @This();
        pub const Data = struct {
            first: A.Data,
            second: B.Data,
        };

        first: A = .{},
        second: B = .{},

        pub fn make(self: *Self, egraph: anytype, enode: anytype) Allocator.Error!Data {
            return .{
                .first = try callMake(A, &self.first, egraph, enode),
                .second = try callMake(B, &self.second, egraph, enode),
            };
        }

        pub fn merge(self: *Self, a: *Data, b: Data) Allocator.Error!DidMerge {
            const dm1 = try callMerge(A, &self.first, &a.first, b.first);
            const dm2 = try callMerge(B, &self.second, &a.second, b.second);
            return .{
                .a_changed = dm1.a_changed or dm2.a_changed,
                .b_changed = dm1.b_changed or dm2.b_changed,
            };
        }

        pub fn modify(self: *Self, egraph: anytype, id: Id) Allocator.Error!void {
            try callModify(A, &self.first, egraph, id);
            try callModify(B, &self.second, egraph, id);
        }

        pub fn deinitData(self: *Self, data: *Data, allocator: Allocator) void {
            callDeinitData(A, &self.first, &data.first, allocator);
            callDeinitData(B, &self.second, &data.second, allocator);
        }
    };
}

/// Composable zero-allocation `IntervalAnalysis(Language, Adapter)` turning any language
/// + comptime `Adapter` (`pub fn eval(egraph, enode) IntervalData`) into a full e-graph
/// lattice analysis with automatic tightening `meet` on e-class merge!
pub fn IntervalAnalysis(comptime Language: type, comptime Adapter: type) type {
    comptime {
        if (!@hasDecl(Adapter, "eval")) {
            @compileError(@typeName(Adapter) ++ " must declare `pub fn eval(egraph, enode) IntervalData`");
        }
    }

    return struct {
        const Self = @This();
        pub const Data = IntervalData;

        adapter: Adapter = .{},

        pub fn make(self: *Self, egraph: anytype, enode: *const Language) Data {
            const fn_info = @typeInfo(@TypeOf(Adapter.eval)).@"fn";
            return switch (fn_info.params.len) {
                2 => Adapter.eval(egraph, enode.*),
                3 => Adapter.eval(&self.adapter, egraph, enode.*),
                else => @compileError(@typeName(Adapter) ++ ".eval must accept 2 or 3 params"),
            };
        }

        pub fn merge(a: *Data, b: Data) DidMerge {
            return a.mergeInto(b);
        }

        pub fn modify(self: *Self, egraph: anytype, id: Id) Allocator.Error!void {
            if (@hasDecl(Adapter, "modify")) {
                const fn_info = @typeInfo(@TypeOf(Adapter.modify)).@"fn";
                switch (fn_info.params.len) {
                    2 => try Adapter.modify(egraph, id),
                    3 => try Adapter.modify(&self.adapter, egraph, id),
                    else => @compileError(@typeName(Adapter) ++ ".modify must accept 2 or 3 params"),
                }
            }
        }
    };
}

/// Comptime conditional-rewrite predicate builders operating on `IntervalData` (or any
/// `Analysis` whose `Data` exposes `isNonZero`/`isPositive`/`isNonNegative`/`isFiniteNonNaN`
/// or `i64_range`/`f64_range`). Directly compatible with `Rewrite.withCondition(...)`!
pub fn ConditionalPredicates(comptime Language: type, comptime Analysis: type) type {
    const EG = @import("egraph.zig").EGraph(Language, Analysis);
    const Subst = @import("pattern.zig").Subst;
    const Var = @import("pattern.zig").Var;

    return struct {
        /// Sound guard for `x / x -> 1`, `0 / x -> 0`, etc.: requires `var_idx` provably non-zero.
        pub fn varNonZero(comptime var_idx: u16) *const fn (*const EG, Id, *const Subst) bool {
            return struct {
                fn cond(eg: *const EG, _: Id, subst: *const Subst) bool {
                    const id = subst.get(Var.fromIndex(var_idx)) orelse return false;
                    const d = eg.classData(id);
                    return d.isNonZero();
                }
            }.cond;
        }

        /// Sound guard for `abs(x) -> x`, `log(exp(x)) -> x`: requires `var_idx` provably `> 0`.
        pub fn varPositive(comptime var_idx: u16) *const fn (*const EG, Id, *const Subst) bool {
            return struct {
                fn cond(eg: *const EG, _: Id, subst: *const Subst) bool {
                    const id = subst.get(Var.fromIndex(var_idx)) orelse return false;
                    const d = eg.classData(id);
                    return d.isPositive();
                }
            }.cond;
        }

        /// Sound guard for `sqrt(x * x) -> x`, `abs(x) -> x`: requires `var_idx` provably `>= 0`.
        pub fn varNonNegative(comptime var_idx: u16) *const fn (*const EG, Id, *const Subst) bool {
            return struct {
                fn cond(eg: *const EG, _: Id, subst: *const Subst) bool {
                    const id = subst.get(Var.fromIndex(var_idx)) orelse return false;
                    const d = eg.classData(id);
                    return d.isNonNegative();
                }
            }.cond;
        }

        /// Sound IEEE-754 guard for `x - x -> 0`, `x * 0 -> 0`: requires `var_idx` provably finite & non-NaN.
        pub fn varFiniteNonNaN(comptime var_idx: u16) *const fn (*const EG, Id, *const Subst) bool {
            return struct {
                fn cond(eg: *const EG, _: Id, subst: *const Subst) bool {
                    const id = subst.get(Var.fromIndex(var_idx)) orelse return false;
                    const d = eg.classData(id);
                    return d.isFiniteNonNaN();
                }
            }.cond;
        }

        /// Sound guard for `min(?a, ?b) -> ?a` / `max(?a, ?b) -> ?b`: requires `?a <= ?b` over all values!
        pub fn varLeVar(comptime lhs_var: u16, comptime rhs_var: u16) *const fn (*const EG, Id, *const Subst) bool {
            return struct {
                fn cond(eg: *const EG, _: Id, subst: *const Subst) bool {
                    const lid = subst.get(Var.fromIndex(lhs_var)) orelse return false;
                    const rid = subst.get(Var.fromIndex(rhs_var)) orelse return false;
                    const ld = eg.classData(lid);
                    const rd = eg.classData(rid);
                    return ld.i64_range.alwaysLe(rd.i64_range) or ld.f64_range.alwaysLe(rd.f64_range);
                }
            }.cond;
        }

        /// Conjunction combinator composing two comptime rewrite conditions.
        pub fn andCond(
            comptime cond_a: *const fn (*const EG, Id, *const Subst) bool,
            comptime cond_b: *const fn (*const EG, Id, *const Subst) bool,
        ) *const fn (*const EG, Id, *const Subst) bool {
            return struct {
                fn cond(eg: *const EG, root: Id, subst: *const Subst) bool {
                    return cond_a(eg, root, subst) and cond_b(eg, root, subst);
                }
            }.cond;
        }
    };
}
