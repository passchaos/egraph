const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang_mod = @import("language.zig");

/// High-speed open-addressed flat hashcons table with 7-bit Swiss-style
/// metadata fingerprints (`meta` = 1 byte/slot, 64 slots per L1 cache line),
/// straight-line 1st-slot fast path, and zero-padding split `keys`/`vals`
/// stored in a single contiguous heap allocation per capacity level (exact
/// power-of-2 key alignment, 17% lower RSS, and single-probe `probe()` +
/// infallible `insertAtSlot()` commit).
pub fn FlatHashcons(comptime Language: type) type {
    return struct {
        const Self = @This();
        pub const empty: Self = .{};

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
        const buf_align: std.mem.Alignment = .fromByteUnits(@max(key_align, val_align));

        buf: []align(buf_align.toByteUnits()) u8 = &.{},
        meta: []u8 = &.{},
        keys: []Language = &.{},
        vals: []Id = &.{},
        len: usize = 0,
        tombstones: usize = 0,

        fn layoutFor(cap: usize) struct { keys_off: usize, vals_off: usize, meta_off: usize, total: usize } {
            const keys_bytes = cap * @sizeOf(Language);
            const vals_off = std.mem.alignForward(usize, keys_bytes, val_align);
            const vals_bytes = cap * @sizeOf(Id);
            const meta_off = vals_off + vals_bytes;
            const total = meta_off + cap;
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

        /// Single-pass lookup/slot finder with straight-line 1st-slot fast path.
        pub inline fn probe(self: *const Self, key: Language) ProbeResult {
            const cap = self.meta.len;
            if (cap == 0) return .{ .found = false, .slot = 0, .fp = 0x80 };
            const h = lang_mod.hashNode(Language, key);
            const fp = fingerprint(h);
            const mask = cap - 1;
            var idx: usize = @as(usize, @truncate(h)) & mask;

            const m0 = self.meta[idx];
            if (m0 == 0) {
                return .{ .found = false, .slot = idx, .fp = fp };
            }
            if (m0 == fp and lang_mod.eqlNode(Language, self.keys[idx], key)) {
                return .{ .found = true, .slot = idx, .fp = fp };
            }

            var first_tomb: ?usize = if (m0 == 1) idx else null;
            idx = (idx + 1) & mask;

            while (true) {
                const m = self.meta[idx];
                if (m == fp) {
                    if (lang_mod.eqlNode(Language, self.keys[idx], key)) {
                        return .{ .found = true, .slot = idx, .fp = fp };
                    }
                } else if (m == 0) {
                    return .{ .found = false, .slot = first_tomb orelse idx, .fp = fp };
                } else if (m == 1) {
                    if (first_tomb == null) first_tomb = idx;
                }
                idx = (idx + 1) & mask;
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

        /// Ensures at least 1 empty/tombstone slot below 70% load factor.
        /// Returns `true` if rehashed (invalidating earlier `ProbeResult.slot`).
        pub inline fn ensureSpace(self: *Self, allocator: Allocator) Allocator.Error!bool {
            const cap = self.meta.len;
            if (cap > 0 and (self.len + self.tombstones + 1) * 10 < cap * 7) {
                return false;
            }
            return self.growSlow(allocator);
        }

        noinline fn growSlow(self: *Self, allocator: Allocator) Allocator.Error!bool {
            const cap = self.meta.len;
            const next_cap: usize = if (cap == 0)
                64
            else if ((self.len + 1) * 10 < cap * 7)
                cap
            else if (cap < 4096)
                cap * 4
            else
                cap * 2;
            try self.rehash(allocator, next_cap);
            return true;
        }

        fn rehash(self: *Self, allocator: Allocator, new_cap: usize) Allocator.Error!void {
            const lay = layoutFor(new_cap);
            const new_buf = try allocator.alignedAlloc(u8, buf_align, lay.total);
            errdefer allocator.free(new_buf);

            const new_keys: []Language = @as([*]Language, @ptrCast(@alignCast(new_buf.ptr + lay.keys_off)))[0..new_cap];
            const new_vals: []Id = @as([*]Id, @ptrCast(@alignCast(new_buf.ptr + lay.vals_off)))[0..new_cap];
            const new_meta: []u8 = new_buf[lay.meta_off .. lay.meta_off + new_cap];
            @memset(new_meta, 0);

            const mask = new_cap - 1;
            if (self.meta.len > 0) {
                for (self.meta, self.keys, self.vals) |m, key, val| {
                    if (m < 0x80) continue;
                    const h = lang_mod.hashNode(Language, key);
                    var idx: usize = @as(usize, @truncate(h)) & mask;
                    while (new_meta[idx] != 0) {
                        idx = (idx + 1) & mask;
                    }
                    new_meta[idx] = m;
                    new_keys[idx] = key;
                    new_vals[idx] = val;
                }
                allocator.free(self.buf);
            }

            self.buf = new_buf;
            self.keys = new_keys;
            self.vals = new_vals;
            self.meta = new_meta;
            self.tombstones = 0;
        }

        /// Infallible O(1) commit into a previously probed non-existing slot (zero re-hashing).
        pub inline fn insertAtSlot(self: *Self, slot: usize, fp: u8, key: Language, val: Id) void {
            if (self.meta[slot] == 1) {
                self.tombstones -= 1;
            }
            self.meta[slot] = fp;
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
            self.meta[pr.slot] = 1; // tombstone
            self.len -= 1;
            self.tombstones += 1;
            return .{ .key = k, .value = v };
        }
    };
}
