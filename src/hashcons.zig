const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang_mod = @import("language.zig");

/// High-speed open-addressed flat hashcons table with 7-bit Swiss-style
/// metadata fingerprints (`meta` = 1 byte/slot, 64 slots per L1 cache line)
/// and packed `entries` (`key` + `val` in the same cache line), supporting
/// single-probe `probe()` + infallible `insertAtSlot()` commit.
pub fn FlatHashcons(comptime Language: type) type {
    return struct {
        const Self = @This();
        pub const empty: Self = .{};

        pub const Entry = struct {
            key: Language,
            val: Id,
        };

        pub const ProbeResult = struct {
            found: bool,
            slot: usize,
            fp: u8,
        };

        pub const KV = struct {
            key: Language,
            value: Id,
        };

        meta: []u8 = &.{},
        entries: []Entry = &.{},
        len: usize = 0,
        tombstones: usize = 0,

        pub fn deinit(self: *Self, allocator: Allocator) void {
            if (self.meta.len > 0) {
                allocator.free(self.meta);
                allocator.free(self.entries);
            }
            self.* = .{};
        }

        pub inline fn count(self: *const Self) usize {
            return self.len;
        }

        inline fn fingerprint(h: u64) u8 {
            return @as(u8, @intCast(h >> 57)) | 0x80;
        }

        /// Single-pass lookup/slot finder (computes hash & probes ONCE).
        pub inline fn probe(self: *const Self, key: Language) ProbeResult {
            const cap = self.meta.len;
            if (cap == 0) return .{ .found = false, .slot = 0, .fp = 0x80 };
            const h = lang_mod.hashNode(Language, key);
            const fp = fingerprint(h);
            const mask = cap - 1;
            var idx: usize = @as(usize, @truncate(h)) & mask;
            var first_tomb: ?usize = null;

            while (true) {
                const m = self.meta[idx];
                if (m == fp) {
                    if (lang_mod.eqlNode(Language, self.entries[idx].key, key)) {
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
            return if (pr.found) self.entries[pr.slot].val else null;
        }

        pub inline fn getPtr(self: *Self, key: Language) ?*Id {
            const pr = self.probe(key);
            return if (pr.found) &self.entries[pr.slot].val else null;
        }

        /// Ensures at least 1 empty/tombstone slot below 75% load factor.
        /// Returns `true` if rehashed (invalidating earlier `ProbeResult.slot`).
        pub fn ensureSpace(self: *Self, allocator: Allocator) Allocator.Error!bool {
            const cap = self.meta.len;
            if (cap > 0 and (self.len + self.tombstones + 1) * 4 < cap * 3) {
                return false;
            }
            const next_cap: usize = if (cap == 0)
                32
            else if ((self.len + 1) * 4 < cap * 3)
                cap
            else
                cap * 2;
            try self.rehash(allocator, next_cap);
            return true;
        }

        fn rehash(self: *Self, allocator: Allocator, new_cap: usize) Allocator.Error!void {
            const new_meta = try allocator.alloc(u8, new_cap);
            errdefer allocator.free(new_meta);
            @memset(new_meta, 0);

            const new_entries = try allocator.alloc(Entry, new_cap);
            errdefer allocator.free(new_entries);

            const mask = new_cap - 1;
            if (self.meta.len > 0) {
                for (self.meta, self.entries) |m, entry| {
                    if (m < 0x80) continue;
                    const h = lang_mod.hashNode(Language, entry.key);
                    var idx: usize = @as(usize, @truncate(h)) & mask;
                    while (new_meta[idx] != 0) {
                        idx = (idx + 1) & mask;
                    }
                    new_meta[idx] = m;
                    new_entries[idx] = entry;
                }
                allocator.free(self.meta);
                allocator.free(self.entries);
            }

            self.meta = new_meta;
            self.entries = new_entries;
            self.tombstones = 0;
        }

        /// Infallible O(1) commit into a previously probed non-existing slot (zero re-hashing).
        pub inline fn insertAtSlot(self: *Self, slot: usize, fp: u8, key: Language, val: Id) void {
            if (self.meta[slot] == 1) {
                self.tombstones -= 1;
            }
            self.meta[slot] = fp;
            self.entries[slot] = .{ .key = key, .val = val };
            self.len += 1;
        }

        pub fn putAssumeCapacity(self: *Self, key: Language, val: Id) void {
            const pr = self.probe(key);
            if (pr.found) {
                self.entries[pr.slot].val = val;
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
            const entry = self.entries[pr.slot];
            self.meta[pr.slot] = 1; // tombstone
            self.len -= 1;
            self.tombstones += 1;
            return .{ .key = entry.key, .value = entry.val };
        }
    };
}
