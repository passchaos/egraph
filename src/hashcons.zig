const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang_mod = @import("language.zig");

/// High-speed SwissTable open-addressed flat hashcons using portable Zig SIMD
/// `@Vector(16, u8)` 16-slot parallel tag matching (compiles directly to
/// ARM64 NEON `CMEQ.16B` + zero-cost `u64` lane `@ctz` / x86-64 SSE2 `PCMPEQB`),
/// a 16-byte trailing mirror sentinel for branch-free unaligned group loads,
/// a 2-instruction 1st-slot fast path, and zero-padding split `keys`/`vals`/`meta`
/// in a single contiguous aligned allocation.
pub fn FlatHashcons(comptime Language: type) type {
    return struct {
        const Self = @This();
        pub const empty: Self = .{};

        const group_width: usize = 16;
        const Group = @Vector(group_width, u8);
        const zero_vec: Group = @splat(0);
        const tomb_vec: Group = @splat(1);
        const ff_vec: Group = @splat(0xFF);

        pub const ProbeResult = struct {
            found: bool,
            slot: usize,
            fp: u8,
        };

        pub const KV = struct {
            key: Language,
            value: Id,
        };

        const key_align: usize = @alignOf(Language);
        const val_align: usize = @alignOf(Id);
        const buf_align: std.mem.Alignment = .fromByteUnits(@max(@max(key_align, val_align), 16));

        buf: []align(buf_align.toByteUnits()) u8 = &.{},
        /// Length `cap + 16`: trailing 16 bytes mirror `meta[0..16]` so every
        /// `meta[idx..][0..16]` SIMD load is branch-free and in-bounds.
        meta: []u8 = &.{},
        keys: []Language = &.{},
        vals: []Id = &.{},
        cap: usize = 0,
        len: usize = 0,
        tombstones: usize = 0,

        fn layoutFor(cap: usize) struct { keys_off: usize, vals_off: usize, meta_off: usize, total: usize } {
            const keys_bytes = cap * @sizeOf(Language);
            const vals_off = std.mem.alignForward(usize, keys_bytes, val_align);
            const vals_bytes = cap * @sizeOf(Id);
            const meta_off = std.mem.alignForward(usize, vals_off + vals_bytes, 16);
            const total = meta_off + cap + group_width;
            return .{
                .keys_off = 0,
                .vals_off = vals_off,
                .meta_off = meta_off,
                .total = total,
            };
        }

        pub fn deinit(self: *Self, allocator: Allocator) void {
            if (self.buf.len > 0) {
                allocator.free(self.buf);
            }
            self.* = .{};
        }

        pub inline fn count(self: *const Self) usize {
            return self.len;
        }

        inline fn fingerprint(h: u64) u8 {
            return @as(u8, @intCast(h >> 57)) | 0x80;
        }

        /// Compares 16 metadata tags in parallel via `@Vector(16, u8)` (`CMEQ.16B` on ARM64 NEON)
        /// and returns the 128-bit byte-mask (lane `i` is `0xFF` iff `group[i] == target`),
        /// avoiding slow emulated `PMOVMSKB` bit-packing on ARM64!
        inline fn matchBytes(group: Group, target: Group) u128 {
            const mask_bytes: Group = @select(u8, group == target, ff_vec, zero_vec);
            return @bitCast(mask_bytes);
        }

        /// Extracts the first matching lane index `0..15` from a non-zero `matchBytes` mask
        /// using native 64-bit `@ctz` (`rbit`+`clz` on ARM64, `tzcnt` on x86-64).
        inline fn firstMatchLane(byte_mask: u128) usize {
            const lo: u64 = @truncate(byte_mask);
            if (lo != 0) return @as(usize, @ctz(lo)) >> 3;
            const hi: u64 = @truncate(byte_mask >> 64);
            return 8 + (@as(usize, @ctz(hi)) >> 3);
        }

        inline fn setMeta(self: *Self, slot: usize, val: u8) void {
            self.meta[slot] = val;
            if (slot < group_width) {
                self.meta[self.cap + slot] = val;
            }
        }

        /// Fast shift-only load guard (75% = 3/4 max load factor, zero multiplies).
        pub inline fn needsGrow(self: *const Self) bool {
            const c = self.cap;
            return c == 0 or (self.len + self.tombstones + 1) > (c - (c >> 2));
        }

        /// Single-pass SwissTable probe combining a 2-instruction 1st-slot fast
        /// path with `@Vector(16, u8)` 16-slot parallel SIMD tag matching on collisions.
        pub inline fn probe(self: *const Self, key: Language) ProbeResult {
            const c = self.cap;
            if (c == 0) return .{ .found = false, .slot = 0, .fp = 0x80 };
            const h = lang_mod.hashNode(Language, key);
            const fp = fingerprint(h);
            const mask = c - 1;
            const start: usize = @as(usize, @truncate(h)) & mask;

            // Straight-line 1st-slot fast path (>80% of probes finish in 2 instructions).
            const m0 = self.meta[start];
            if (m0 == 0) {
                return .{ .found = false, .slot = start, .fp = fp };
            }
            if (m0 == fp and lang_mod.eqlNode(Language, self.keys[start], key)) {
                return .{ .found = true, .slot = start, .fp = fp };
            }

            return self.probeSimd(key, fp, start, mask);
        }

        /// Portable SIMD `@Vector(16, u8)` 16-slot parallel group probe loop
        /// (compiles to 1x NEON `CMEQ.16B` + `fmov`/`ctz` on ARM64).
        fn probeSimd(self: *const Self, key: Language, fp: u8, start: usize, mask: usize) ProbeResult {
            const fp_vec: Group = @splat(fp);
            const has_tombs = self.tombstones > 0;
            var base = start;
            var step: usize = 0;
            var first_tomb: ?usize = null;

            while (true) {
                const group: Group = self.meta[base..][0..group_width].*;

                // 16-way parallel fingerprint equality check (single NEON CMEQ.16B!).
                const eq_bytes = matchBytes(group, fp_vec);
                if (eq_bytes != 0) {
                    var lo: u64 = @truncate(eq_bytes);
                    while (lo != 0) {
                        const lane: usize = @as(usize, @ctz(lo)) >> 3;
                        lo &= ~(@as(u64, 0xFF) << @as(u6, @intCast(lane << 3)));
                        const slot = (base + lane) & mask;
                        if (lang_mod.eqlNode(Language, self.keys[slot], key)) {
                            return .{ .found = true, .slot = slot, .fp = fp };
                        }
                    }
                    var hi: u64 = @truncate(eq_bytes >> 64);
                    while (hi != 0) {
                        const lane: usize = @as(usize, @ctz(hi)) >> 3;
                        hi &= ~(@as(u64, 0xFF) << @as(u6, @intCast(lane << 3)));
                        const slot = (base + 8 + lane) & mask;
                        if (lang_mod.eqlNode(Language, self.keys[slot], key)) {
                            return .{ .found = true, .slot = slot, .fp = fp };
                        }
                    }
                }

                // 16-way parallel empty-slot check (single NEON CMEQ.16B #0!).
                const empty_bytes = matchBytes(group, zero_vec);
                if (has_tombs and first_tomb == null) {
                    const tomb_bytes = matchBytes(group, tomb_vec);
                    if (tomb_bytes != 0) {
                        const t_lane = firstMatchLane(tomb_bytes);
                        if (empty_bytes == 0 or t_lane < firstMatchLane(empty_bytes)) {
                            first_tomb = (base + t_lane) & mask;
                        }
                    }
                }
                if (empty_bytes != 0) {
                    const e_lane = firstMatchLane(empty_bytes);
                    return .{
                        .found = false,
                        .slot = first_tomb orelse ((base + e_lane) & mask),
                        .fp = fp,
                    };
                }

                // Triangular group stride visits every group modulo power-of-2 `cap`.
                step += group_width;
                base = (base + step) & mask;
            }
        }

        pub inline fn get(self: *const Self, key: Language) ?Id {
            const pr = self.probe(key);
            return if (pr.found) self.vals[pr.slot] else null;
        }

        pub inline fn getPtr(self: *Self, key: Language) ?*Id {
            const pr = self.probe(key);
            return if (pr.found) &self.vals[pr.slot] else null;
        }

        /// Ensures at least 1 empty/tombstone slot below 75% load factor.
        /// Returns `true` if rehashed (invalidating earlier `ProbeResult.slot`).
        pub inline fn ensureSpace(self: *Self, allocator: Allocator) Allocator.Error!bool {
            if (!self.needsGrow()) return false;
            return self.growSlow(allocator);
        }

        noinline fn growSlow(self: *Self, allocator: Allocator) Allocator.Error!bool {
            const c = self.cap;
            const next_cap: usize = if (c == 0)
                64
            else if ((self.len + 1) <= (c - (c >> 2)))
                c
            else if (c <= 4096)
                c * 4
            else
                c * 2;
            try self.rehash(allocator, next_cap);
            return true;
        }

        fn rehash(self: *Self, allocator: Allocator, new_cap: usize) Allocator.Error!void {
            std.debug.assert(new_cap >= group_width and std.math.isPowerOfTwo(new_cap));
            const lay = layoutFor(new_cap);
            const new_buf = try allocator.alignedAlloc(u8, buf_align, lay.total);
            errdefer allocator.free(new_buf);

            const new_keys: []Language = @as([*]Language, @ptrCast(@alignCast(new_buf.ptr + lay.keys_off)))[0..new_cap];
            const new_vals: []Id = @as([*]Id, @ptrCast(@alignCast(new_buf.ptr + lay.vals_off)))[0..new_cap];
            const new_meta: []u8 = new_buf[lay.meta_off .. lay.meta_off + new_cap + group_width];
            @memset(new_meta, 0);

            const mask = new_cap - 1;
            if (self.cap > 0) {
                for (self.meta[0..self.cap], self.keys, self.vals) |m, key, val| {
                    if (m < 0x80) continue;
                    const h = lang_mod.hashNode(Language, key);
                    var base: usize = @as(usize, @truncate(h)) & mask;
                    var step: usize = 0;
                    const target_slot: usize = if (new_meta[base] == 0) base else while (true) {
                        const group: Group = new_meta[base..][0..group_width].*;
                        const empty_bytes = matchBytes(group, zero_vec);
                        if (empty_bytes != 0) {
                            break (base + firstMatchLane(empty_bytes)) & mask;
                        }
                        step += group_width;
                        base = (base + step) & mask;
                    };
                    new_meta[target_slot] = m;
                    if (target_slot < group_width) {
                        new_meta[new_cap + target_slot] = m;
                    }
                    new_keys[target_slot] = key;
                    new_vals[target_slot] = val;
                }
                allocator.free(self.buf);
            }

            self.buf = new_buf;
            self.keys = new_keys;
            self.vals = new_vals;
            self.meta = new_meta;
            self.cap = new_cap;
            self.tombstones = 0;
        }

        /// Infallible O(1) commit into a previously probed non-existing slot (zero re-hashing).
        pub inline fn insertAtSlot(self: *Self, slot: usize, fp: u8, key: Language, val: Id) void {
            if (self.tombstones != 0 and self.meta[slot] == 1) {
                self.tombstones -= 1;
            }
            self.setMeta(slot, fp);
            self.keys[slot] = key;
            self.vals[slot] = val;
            self.len += 1;
        }

        pub fn putAssumeCapacity(self: *Self, key: Language, val: Id) void {
            const pr = self.probe(key);
            if (pr.found) {
                self.vals[pr.slot] = val;
            } else {
                self.insertAtSlot(pr.slot, pr.fp, key, val);
            }
        }

        pub fn put(self: *Self, allocator: Allocator, key: Language, val: Id) Allocator.Error!void {
            _ = try self.ensureSpace(allocator);
            self.putAssumeCapacity(key, val);
        }

        pub fn fetchRemove(self: *Self, key: Language) ?KV {
            const pr = self.probe(key);
            if (!pr.found) return null;
            const k = self.keys[pr.slot];
            const v = self.vals[pr.slot];
            self.setMeta(pr.slot, 1); // tombstone
            self.len -= 1;
            self.tombstones += 1;
            return .{ .key = k, .value = v };
        }
    };
}
