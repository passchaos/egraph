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

/// G36: independent edge barriers (no lane occupation or shared-link contention).
/// Each distinct cross-lane producer/consumer edge records one event when active.
/// The all-zero/null default is exactly the G35 model, including zero event counts.
pub const MultiLaneSpec = struct {
    inter_lane_latency: [8][8]f64 = @splat(@splat(0.0)),
    bytes_per_byte: f64 = 0.0,
    max_sync_events: ?u32 = null,

    pub fn validate(self: @This()) error{InvalidCost}!void {
        if (!std.math.isFinite(self.bytes_per_byte) or self.bytes_per_byte < 0) return error.InvalidCost;
        for (self.inter_lane_latency, 0..) |row, i| for (row, 0..) |v, j| {
            if (!std.math.isFinite(v) or v < 0 or (i == j and v != 0)) return error.InvalidCost;
        };
    }
    pub fn active(self: @This()) bool {
        if (self.max_sync_events != null or self.bytes_per_byte != 0) return true;
        for (self.inter_lane_latency) |row| for (row) |v| if (v != 0) return true;
        return false;
    }
    pub fn transferLatency(self: @This(), src: u8, dst: u8, bytes: u64) error{InvalidCost}!f64 {
        if (src >= 8 or dst >= 8) return error.InvalidCost;
        if (src == dst) return 0;
        const variable = self.bytes_per_byte * @as(f64, @floatFromInt(bytes));
        const value = self.inter_lane_latency[src][dst] + variable;
        if (!std.math.isFinite(value) or value < 0) return error.InvalidCost;
        return value;
    }
    /// Strong pointwise equivalence, also fixing all past producer lane labels.
    /// Every active spec tracks sync events, even without a cap. Local idle
    /// permutations cannot rename fixed completed origins, so disable them.
    pub fn equivalent(self: @This(), a: u8, b: u8, num_lanes: u8, bytes: u64) bool {
        if (self.active()) return false;
        for (0..num_lanes) |k_| {
            const k: u8 = @intCast(k_);
            if (self.inter_lane_latency[a][k] != self.inter_lane_latency[b][k] or self.inter_lane_latency[k][a] != self.inter_lane_latency[k][b]) return false;
            if ((self.transferLatency(a, k, bytes) catch return false) != (self.transferLatency(b, k, bytes) catch return false) or
                (self.transferLatency(k, a, bytes) catch return false) != (self.transferLatency(k, b, bytes) catch return false)) return false;
        }
        return self.inter_lane_latency[a][b] == self.inter_lane_latency[b][a] and self.inter_lane_latency[a][a] == 0 and self.inter_lane_latency[b][b] == 0;
    }
};

pub fn exactPositiveCost(durations: []const f64) error{InvalidCost}!f64 {
    var sum = ExactPositiveSum{};
    for (durations) |d| try sum.add(d);
    return sum.finish();
}
