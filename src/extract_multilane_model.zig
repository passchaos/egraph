//! G35 lane-local latency model and exact, permutation-independent positive-f64 cost sum.
const std = @import("std");

pub const MultiLaneNodeHwModel = struct {
    duration: f64,
    lane_mask: u8,
    lane_durations: ?[8]f64 = null,
    out_bytes: u64,
    scr_bytes: u64,
    out_regs: u32,
    scr_regs: u32,

    pub fn onLane(self: @This(), lane: u8) f64 {
        return if (self.lane_durations) |d| d[lane] else self.duration;
    }

    pub fn minimum(self: @This(), num_lanes: u8) f64 {
        var d = std.math.inf(f64);
        for (0..num_lanes) |l| {
            if (self.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l))) != 0) d = @min(d, self.onLane(@intCast(l)));
        }
        return d;
    }
};

/// Exact sum in units of 2^-1074. Every finite positive binary64 is an integer
/// multiple of that quantum. 2176 bits cover 4096 * floatMax(f64), with headroom;
/// overflow is checked even if a caller raises the vertex cap further.
pub const ExactPositiveSum = struct {
    units: u2176 = 0,

    pub fn add(self: *@This(), d: f64) error{InvalidCost}!void {
        if (!std.math.isFinite(d) or d < 0.0) return error.InvalidCost;
        const bits: u64 = @bitCast(d);
        const e = (bits >> 52) & 0x7ff;
        const mant = bits & 0x000f_ffff_ffff_ffff;
        const sig: u64 = if (e == 0) mant else mant | (@as(u64, 1) << 52);
        const shift: u12 = if (e == 0) 0 else @intCast(e - 1);
        const next = @addWithOverflow(self.units, @as(u2176, sig) << shift);
        if (next[1] != 0) return error.InvalidCost;
        self.units = next[0];
    }

    /// One final round-to-nearest, ties-to-even; no intermediate rounding or
    /// dependence on node numbering, launch order, or lane enumeration order.
    pub fn finish(self: @This()) error{InvalidCost}!f64 {
        if (self.units == 0) return 0.0;
        const bit_len: usize = 2176 - @as(usize, @intCast(@clz(self.units)));
        if (bit_len <= 52) return @bitCast(@as(u64, @intCast(self.units)));
        var shift: u12 = @intCast(bit_len - 53);
        var sig: u64 = @intCast(self.units >> shift);
        if (shift > 0) {
            const remainder = self.units - (@as(u2176, sig) << shift);
            const half = @as(u2176, 1) << (shift - 1);
            if (remainder > half or (remainder == half and sig & 1 != 0)) sig += 1;
        }
        if (sig == @as(u64, 1) << 53) {
            sig >>= 1;
            shift += 1;
        }
        const e: u64 = @as(u64, shift) + 1;
        if (e >= 0x7ff) return error.InvalidCost;
        return @bitCast((e << 52) | (sig & 0x000f_ffff_ffff_ffff));
    }
};

pub fn exactPositiveCost(durations: []const f64) error{InvalidCost}!f64 {
    var sum = ExactPositiveSum{};
    for (durations) |d| try sum.add(d);
    return sum.finish();
}
