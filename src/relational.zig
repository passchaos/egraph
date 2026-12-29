//! Zero-dependency Columnar SoA Relational E-Graph & Worst-Case Optimal
//! Free-Join (WCOJ) Engine.
//!
//! Surpasses `egglog`'s `core-relations` + `free_join` by eliminating lock/Arc/
//! dynamic-dispatch overhead in favor of flat contiguous SoA column buffers,
//! open-addressed key tables, monotonic epoch-sliced semi-naive delta tracking,
//! arena-backed radix-sorted packed tries with per-iteration caching, direct
//! functional-key probes, and adaptive congruence closure.

const std = @import("std");
const Allocator = std.mem.Allocator;
const id_mod = @import("id.zig");
const lang_mod = @import("language.zig");
const ParallelPool = @import("parallel.zig").ParallelPool;
const schedule_mod = @import("schedule.zig");
const semi_naive = @import("semi_naive.zig");
const fj = @import("free_join.zig");
pub const rel_proof = @import("relational_proof.zig");
pub const ProofTermTableSpec = rel_proof.ProofTermTableSpec;
pub const RelProofForest = rel_proof.RelProofForest;
pub const RulesetId = schedule_mod.RulesetId;
pub const Schedule = schedule_mod.Schedule;
pub const AggregateOp = @import("relational_maintenance.zig").AggregateOp;
pub const AggregateSpec = @import("relational_maintenance.zig").AggregateSpec;
pub const MaintenanceConfig = @import("relational_maintenance.zig").MaintenanceConfig;
pub const MaintenanceError = @import("relational_maintenance.zig").MaintenanceError;
pub const MaintenanceStats = @import("relational_maintenance.zig").MaintenanceStats;
pub const Maintenance = @import("relational_maintenance.zig").Maintenance;

pub const Value = u32;
pub const RowId = u32;
pub const max_arity: usize = 16;
pub const max_vars: usize = 32;

pub const TableId = enum(u32) {
    _,

    pub inline fn fromIndex(idx: usize) TableId {
        return @enumFromInt(@as(u32, @intCast(idx)));
    }

    pub inline fn index(self: TableId) usize {
        return @intCast(@intFromEnum(self));
    }
};

/// Disjoint-set Union-Find for equivalence-sort values with single-pass path
/// halving, deterministic `@min` root selection, and an append-only `displaced`
/// log enabling incremental congruence closure across relational tables.
pub const RelUnionFind = struct {
    parents: std.ArrayList(Value) = .empty,
    /// Append-only log of IDs that ceased to be canonical roots.
    displaced: std.ArrayList(Value) = .empty,
    /// When true (checkpoint active), `findMut` avoids path compression so `displaced`
    /// provides exact O(delta) union-find rollback!
    no_compress: bool = false,

    pub fn deinit(self: *RelUnionFind, allocator: Allocator) void {
        self.parents.deinit(allocator);
        self.displaced.deinit(allocator);
        self.* = .{};
    }

    pub inline fn len(self: *const RelUnionFind) usize {
        return self.parents.items.len;
    }

    /// Allocates a fresh equivalence-class ID.
    pub fn makeSet(self: *RelUnionFind, allocator: Allocator) Allocator.Error!Value {
        const id: Value = @intCast(self.parents.items.len);
        try self.parents.append(allocator, id);
        return id;
    }

    /// Ensures IDs `0..=val` exist in the union-find (for user-supplied integer IDs).
    pub fn ensureId(self: *RelUnionFind, allocator: Allocator, val: Value) Allocator.Error!void {
        const needed: usize = @as(usize, val) + 1;
        if (needed <= self.parents.items.len) return;
        const old_len = self.parents.items.len;
        try self.parents.resize(allocator, needed);
        for (old_len..needed) |i| {
            self.parents.items[i] = @intCast(i);
        }
    }

    pub inline fn find(self: *const RelUnionFind, v: Value) Value {
        if (v >= self.parents.items.len) return v;
        var cur = v;
        const p = self.parents.items;
        while (p[cur] != cur) {
            cur = p[cur];
        }
        return cur;
    }

    pub inline fn findMut(self: *RelUnionFind, v: Value) Value {
        if (self.no_compress) return self.find(v);
        if (v >= self.parents.items.len) return v;
        var cur = v;
        const p = self.parents.items;
        while (true) {
            const par = p[cur];
            if (par == cur) return cur;
            const gp = p[par];
            p[cur] = gp;
            cur = gp;
        }
    }

    /// Merges `a` and `b`, deterministically picking `@min(ra, rb)` as winner.
    /// Returns `true` if the two classes were distinct.
    pub fn union_(self: *RelUnionFind, allocator: Allocator, a: Value, b: Value) Allocator.Error!bool {
        try self.ensureId(allocator, @max(a, b));
        const ra = self.findMut(a);
        const rb = self.findMut(b);
        if (ra == rb) return false;
        const winner = @min(ra, rb);
        const loser = @max(ra, rb);
        try self.displaced.append(allocator, loser);
        self.parents.items[loser] = winner;
        return true;
    }
};

/// Packed signed 16-bit closed interval `[lo, hi]` encoded inside a single unboxed `Value` (`u32`).
/// Any encoding with `lo > hi` represents the empty bottom interval (`interval_empty`).
pub const PackedInterval = struct {
    lo: i16,
    hi: i16,
};

pub inline fn packInterval(lo: i16, hi: i16) Value {
    return (@as(Value, @as(u16, @bitCast(lo))) << 16) | @as(Value, @as(u16, @bitCast(hi)));
}

pub inline fn unpackInterval(v: Value) PackedInterval {
    return .{
        .lo = @bitCast(@as(u16, @truncate(v >> 16))),
        .hi = @bitCast(@as(u16, @truncate(v))),
    };
}

pub const interval_empty: Value = packInterval(1, 0);

/// Interval intersection (meet): `[l1, h1] ∩ [l2, h2] = [@max(l1, l2), @min(h1, h2)]`.
pub inline fn intervalMeet(a: Value, b: Value) Value {
    const ia = unpackInterval(a);
    const ib = unpackInterval(b);
    if (ia.lo > ia.hi or ib.lo > ib.hi) return interval_empty;
    const lo = @max(ia.lo, ib.lo);
    const hi = @min(ia.hi, ib.hi);
    return if (lo > hi) interval_empty else packInterval(lo, hi);
}

/// Interval hull (join): `[l1, h1] ⊔ [l2, h2] = [@min(l1, l2), @max(h1, h2)]`.
pub inline fn intervalJoin(a: Value, b: Value) Value {
    const ia = unpackInterval(a);
    const ib = unpackInterval(b);
    if (ia.lo > ia.hi) return b;
    if (ib.lo > ib.hi) return a;
    return packInterval(@min(ia.lo, ib.lo), @max(ia.hi, ib.hi));
}

/// Saturating interval addition: `[l1, h1] + [l2, h2] = [l1 +| l2, h1 +| h2]`.
pub inline fn intervalAdd(a: Value, b: Value) Value {
    const ia = unpackInterval(a);
    const ib = unpackInterval(b);
    if (ia.lo > ia.hi or ib.lo > ib.hi) return interval_empty;
    return packInterval(ia.lo +| ib.lo, ia.hi +| ib.hi);
}

/// Conflict-resolution / lattice merge policy for functional tables (`n_keys < arity`).
pub const MergePolicy = union(enum) {
    /// Last write overwrites existing value.
    overwrite,
    /// First write wins; subsequent conflicting inserts keep old value.
    keep_old,
    /// Semilattice minimum (`@min(old, new)`).
    min,
    /// Semilattice maximum (`@max(old, new)`).
    max,
    /// Saturating addition lattice (`old +| new`).
    sum_sat,
    /// Bitwise-OR monotone bitset join (`old | new`).
    bit_or,
    /// Bitwise-AND monotone bitset meet (`old & new`).
    bit_and,
    /// Packed i16 interval intersection meet (`[@max(l1, l2), @min(h1, h2)]`).
    interval_meet,
    /// Packed i16 interval hull join (`[@min(l1, l2), @max(h1, h2)]`).
    interval_join,
    /// Congruence closure: unions `old` and `new` in `RelUnionFind` and keeps canonical root.
    union_val,
    /// Arbitrary user-defined lattice merge function. Set `is_semilattice = true` for
    /// associative/commutative/idempotent operators so `DRedMaintenance` can incrementally refold groups.
    custom: struct {
        ctx: ?*anyopaque = null,
        func: *const fn (ctx: ?*anyopaque, old: Value, new: Value, uf: *RelUnionFind) Value,
        is_semilattice: bool = false,
    },
};

/// Evaluates any non-UF semilattice merge policy deterministically on two values.
pub inline fn applySemilatticeMerge(policy: MergePolicy, old_v: Value, new_v: Value, uf: *RelUnionFind) Value {
    return switch (policy) {
        .overwrite => new_v,
        .keep_old => old_v,
        .min => @min(old_v, new_v),
        .max => @max(old_v, new_v),
        .sum_sat => old_v +| new_v,
        .bit_or => old_v | new_v,
        .bit_and => old_v & new_v,
        .interval_meet => intervalMeet(old_v, new_v),
        .interval_join => intervalJoin(old_v, new_v),
        .union_val => unreachable,
        .custom => |cb| cb.func(cb.ctx, old_v, new_v, uf),
    };
}

pub const RelationSpec = struct {
    name: []const u8,
    /// Total number of columns (`1..=16`).
    arity: u8,
    /// Number of leading primary-key columns (`1..=arity`).
    /// When `n_keys == arity`, the table is a set relation (no duplicate rows).
    /// When `n_keys < arity`, the table is a functional map `key_cols -> val_cols`.
    n_keys: u8,
    /// Bitmask of columns storing equivalence-class IDs (bit `c` set => column `c` participates
    /// in congruence closure and canonicalization during `rebuild()`).
    eq_sort_mask: u16 = 0,
    /// Merge policy applied to non-key value columns (`n_keys .. arity`) on key collision.
    merge: MergePolicy = .union_val,
};

const empty_slot: RowId = std.math.maxInt(RowId);
const tombstone_slot: RowId = std.math.maxInt(RowId) - 1;

inline fn mixKey(acc: u64, v: Value) u64 {
    return (std.math.rotl(u64, acc, 5) ^ @as(u64, v)) *% 0x517cc1b727220a95;
}

inline fn hashTuple(vals: []const Value) u64 {
    var h: u64 = 0x9e3779b97f4a7c15;
    for (vals) |v| {
        h = mixKey(h, v);
    }
    h ^= h >> 33;
    h *%= 0xff51afd7ed558ccd;
    h ^= h >> 33;
    return h;
}

/// Columnar Structure-of-Arrays (SoA) Relation with open-addressed primary-key
/// hash index, compact liveness bitset, and O(1) monotonic epoch delta slicing.
const OccNode = struct {
    row: RowId,
    next: u32,
};

pub const Relation = struct {
    spec: RelationSpec,
    cols: [max_arity]std.ArrayList(Value) = [_]std.ArrayList(Value){.empty} ** max_arity,
    alive_bits: std.ArrayList(u64) = .empty,
    /// Lazily allocated subsumption bitset (0 bytes / 0 ns overhead when unused).
    /// Subsumed rows remain alive & extractable (isAlive == true, lookupKey succeeds)
    /// while being masked out of PackedTrie / FreeJoin rule matching.
    subsumed_bits: std.ArrayList(u64) = .empty,
    num_rows: u32 = 0,
    live_rows: u32 = 0,
    subsumed_rows: u32 = 0,
    /// Monotonic mutation counter invalidating cached PackedTrie snapshots on any change.
    version: u64 = 0,
    /// Changes whenever row IDs are renumbered; incremental reducers use it to
    /// invalidate membership snapshots without taxing ordinary insertion paths.
    layout_version: u64 = 0,

    /// Monotonic row counts at epoch boundaries: rows inserted during epoch `e`
    /// lie in `epoch_offsets[e] .. epoch_offsets[e + 1]`.
    epoch_offsets: std.ArrayList(u32) = .empty,

    // Open-addressed flat hash index over key columns `0..spec.n_keys`.
    key_slots: []RowId = &.{},
    key_hashes: []u32 = &.{},
    key_count: u32 = 0,
    key_tombstones: u32 = 0,

    /// Cursor into `uf.displaced` up to which this table has been rebuilt.
    rebuild_cursor: usize = 0,

    // Dense flat inverted occurrence index for O(delta) incremental congruence closure:
    // `occ_head[eq_val]` -> linked list head into `occ_pool` of rows mentioning `eq_val`.
    occ_head: std.ArrayList(u32) = .empty,
    occ_pool: std.ArrayList(OccNode) = .empty,
    occ_indexed_rows: u32 = 0,
    occ_row_stamp: std.ArrayList(u32) = .empty,
    occ_stamp_gen: u32 = 0,

    pub fn init(allocator: Allocator, spec: RelationSpec) Allocator.Error!Relation {
        std.debug.assert(spec.arity >= 1 and spec.arity <= max_arity);
        std.debug.assert(spec.n_keys >= 1 and spec.n_keys <= spec.arity);
        var rel = Relation{ .spec = spec };
        try rel.epoch_offsets.append(allocator, 0);
        return rel;
    }

    pub fn deinit(self: *Relation, allocator: Allocator) void {
        for (0..self.spec.arity) |c| {
            self.cols[c].deinit(allocator);
        }
        self.alive_bits.deinit(allocator);
        self.subsumed_bits.deinit(allocator);
        self.epoch_offsets.deinit(allocator);
        if (self.key_slots.len > 0) allocator.free(self.key_slots);
        if (self.key_hashes.len > 0) allocator.free(self.key_hashes);
        self.occ_head.deinit(allocator);
        self.occ_pool.deinit(allocator);
        self.occ_row_stamp.deinit(allocator);
        self.* = undefined;
    }

    pub inline fn isAlive(self: *const Relation, row: RowId) bool {
        return (self.alive_bits.items[row >> 6] & (@as(u64, 1) << @as(u6, @intCast(row & 63)))) != 0;
    }

    inline fn setAlive(self: *Relation, row: RowId) void {
        self.alive_bits.items[row >> 6] |= (@as(u64, 1) << @as(u6, @intCast(row & 63)));
    }

    inline fn clearAlive(self: *Relation, row: RowId) void {
        self.alive_bits.items[row >> 6] &= ~(@as(u64, 1) << @as(u6, @intCast(row & 63)));
    }

    pub inline fn isSubsumed(self: *const Relation, row: RowId) bool {
        if (self.subsumed_rows == 0) return false;
        const word = row >> 6;
        if (word >= self.subsumed_bits.items.len) return false;
        return (self.subsumed_bits.items[word] & (@as(u64, 1) << @as(u6, @intCast(row & 63)))) != 0;
    }

    inline fn clearSubsumed(self: *Relation, row: RowId) void {
        if (self.subsumed_rows == 0) return;
        const word = row >> 6;
        if (word >= self.subsumed_bits.items.len) return;
        const mask = @as(u64, 1) << @as(u6, @intCast(row & 63));
        if ((self.subsumed_bits.items[word] & mask) != 0) {
            self.subsumed_bits.items[word] &= ~mask;
            self.subsumed_rows -= 1;
        }
    }

    /// Total live rows (including subsumed rows that remain extractable).
    pub inline fn rowCount(self: *const Relation) usize {
        return self.live_rows;
    }

    /// Live non-subsumed rows eligible to match rules in FreeJoin.
    pub inline fn activeRowCount(self: *const Relation) usize {
        return self.live_rows - self.subsumed_rows;
    }

    /// O(1) key probe returning a live, non-subsumed RowId, or null.
    pub inline fn lookupActiveKey(self: *const Relation, keys: []const Value) ?RowId {
        const row = self.lookupKey(keys) orelse return null;
        return if (self.isSubsumed(row)) null else row;
    }

    pub inline fn totalSlots(self: *const Relation) usize {
        return self.num_rows;
    }

    pub inline fn getCell(self: *const Relation, row: RowId, col: usize) Value {
        return self.cols[col].items[row];
    }

    pub fn getRow(self: *const Relation, row: RowId, out: []Value) void {
        for (0..self.spec.arity) |c| {
            out[c] = self.cols[c].items[row];
        }
    }

    /// Returns the `[start, end)` row-ID range corresponding to `filter`.
    pub inline fn resolveEpochRange(self: *const Relation, filter: EpochFilter) struct { start: u32, end: u32 } {
        return switch (filter) {
            .all => .{ .start = 0, .end = self.num_rows },
            .range => |r| blk: {
                const n_ep = self.epoch_offsets.items.len;
                const s: u32 = if (r.start_epoch < n_ep) self.epoch_offsets.items[r.start_epoch] else self.num_rows;
                const e: u32 = if (r.end_epoch < n_ep) self.epoch_offsets.items[r.end_epoch] else self.num_rows;
                break :blk .{ .start = s, .end = @max(s, e) };
            },
        };
    }

    pub fn recordEpochBoundary(self: *Relation, allocator: Allocator) Allocator.Error!void {
        try self.epoch_offsets.append(allocator, self.num_rows);
    }

    inline fn keysMatchRow(self: *const Relation, row: RowId, keys: []const Value) bool {
        for (0..self.spec.n_keys) |c| {
            if (self.cols[c].items[row] != keys[c]) return false;
        }
        return true;
    }

    fn growKeyIndex(self: *Relation, allocator: Allocator, min_cap: usize) Allocator.Error!void {
        var new_cap: usize = if (self.key_slots.len == 0) 64 else self.key_slots.len * 2;
        while (new_cap < min_cap) new_cap *= 2;

        const new_slots = try allocator.alloc(RowId, new_cap);
        errdefer allocator.free(new_slots);
        @memset(new_slots, empty_slot);

        const new_hashes = try allocator.alloc(u32, new_cap);
        errdefer allocator.free(new_hashes);

        const mask: usize = new_cap - 1;
        var key_buf: [max_arity]Value = undefined;
        const n_keys = self.spec.n_keys;

        if (self.key_slots.len > 0) {
            for (self.key_slots, self.key_hashes) |slot, h32| {
                if (slot == empty_slot or slot == tombstone_slot) continue;
                var idx: usize = @as(usize, h32) & mask;
                while (new_slots[idx] != empty_slot) {
                    idx = (idx + 1) & mask;
                }
                new_slots[idx] = slot;
                new_hashes[idx] = h32;
            }
            allocator.free(self.key_slots);
            allocator.free(self.key_hashes);
        } else {
            _ = &key_buf;
            _ = n_keys;
        }

        self.key_slots = new_slots;
        self.key_hashes = new_hashes;
        self.key_tombstones = 0;
    }

    /// Rebuilds the flat open-addressed primary-key index in a single pre-sized pass
    /// over all live rows (used by zero-copy streaming `EGRPH03` snapshot loading).
    pub fn rebuildKeyIndex(self: *Relation, allocator: Allocator) Allocator.Error!void {
        if (self.key_slots.len > 0) {
            allocator.free(self.key_slots);
            self.key_slots = &.{};
        }
        if (self.key_hashes.len > 0) {
            allocator.free(self.key_hashes);
            self.key_hashes = &.{};
        }
        self.key_count = 0;
        self.key_tombstones = 0;
        if (self.live_rows == 0) return;

        var cap: usize = 64;
        const needed: usize = (@as(usize, self.live_rows) * 10) / 6 + 4;
        while (cap < needed) cap *= 2;

        const new_slots = try allocator.alloc(RowId, cap);
        errdefer allocator.free(new_slots);
        @memset(new_slots, empty_slot);
        const new_hashes = try allocator.alloc(u32, cap);
        errdefer allocator.free(new_hashes);

        const mask: usize = cap - 1;
        const n_keys = self.spec.n_keys;
        var key_buf: [max_arity]Value = undefined;
        var inserted: u32 = 0;
        for (0..self.num_rows) |ri| {
            const r: RowId = @intCast(ri);
            if (!self.isAlive(r)) continue;
            for (0..n_keys) |c| key_buf[c] = self.cols[c].items[r];
            const h32: u32 = @truncate(hashTuple(key_buf[0..n_keys]));
            var idx: usize = @as(usize, h32) & mask;
            while (new_slots[idx] != empty_slot) {
                idx = (idx + 1) & mask;
            }
            new_slots[idx] = r;
            new_hashes[idx] = h32;
            inserted += 1;
        }
        self.key_slots = new_slots;
        self.key_hashes = new_hashes;
        self.key_count = inserted;
        self.key_tombstones = 0;
    }

    /// O(1) primary-key probe returning the live `RowId` matching `keys[0..n_keys]`, or `null`.
    pub fn lookupKey(self: *const Relation, keys: []const Value) ?RowId {
        if (self.key_slots.len == 0) return null;
        std.debug.assert(keys.len == self.spec.n_keys);
        const h64 = hashTuple(keys);
        const h32: u32 = @truncate(h64);
        const mask = self.key_slots.len - 1;
        var idx: usize = @as(usize, h32) & mask;
        while (true) {
            const slot = self.key_slots[idx];
            if (slot == empty_slot) return null;
            if (slot != tombstone_slot and self.key_hashes[idx] == h32) {
                if (self.keysMatchRow(slot, keys)) return slot;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn removeKeySlot(self: *Relation, row: RowId) void {
        if (self.key_slots.len == 0) return;
        var key_buf: [max_arity]Value = undefined;
        for (0..self.spec.n_keys) |c| key_buf[c] = self.cols[c].items[row];
        const h32: u32 = @truncate(hashTuple(key_buf[0..self.spec.n_keys]));
        const mask = self.key_slots.len - 1;
        var idx: usize = @as(usize, h32) & mask;
        while (true) {
            const slot = self.key_slots[idx];
            if (slot == empty_slot) return;
            if (slot == row) {
                self.key_slots[idx] = tombstone_slot;
                self.key_count -= 1;
                self.key_tombstones += 1;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    pub const MutHooks = struct {
        table_id: TableId,
        undo: ?*Database.DbUndoState = null,
        proof: ?*RelProofForest = null,
        /// Optional pre-canonicalization origin ID override used during `rebuild` re-insertion.
        origin_override: ?Value = null,
    };

    /// Inserts an already-stored alive row `row_id` into `key_slots` (used by O(delta) rollback).
    fn insertExistingRowKey(self: *Relation, allocator: Allocator, row_id: RowId) Allocator.Error!void {
        if ((self.key_count + self.key_tombstones + 1) * 10 >= self.key_slots.len * 7) {
            const target = @max(@as(usize, self.key_count) * 2 + 16, 64);
            try self.growKeyIndex(allocator, target);
        }
        const n_keys = self.spec.n_keys;
        var key_buf: [max_arity]Value = undefined;
        for (0..n_keys) |c| key_buf[c] = self.cols[c].items[row_id];
        const h32: u32 = @truncate(hashTuple(key_buf[0..n_keys]));
        const mask = self.key_slots.len - 1;
        var idx: usize = @as(usize, h32) & mask;
        var first_tombstone: ?usize = null;
        while (true) {
            const slot = self.key_slots[idx];
            if (slot == empty_slot) {
                const ins = first_tombstone orelse idx;
                if (first_tombstone != null) self.key_tombstones -= 1;
                self.key_slots[ins] = row_id;
                self.key_hashes[ins] = h32;
                self.key_count += 1;
                return;
            }
            if (slot == tombstone_slot) {
                if (first_tombstone == null) first_tombstone = idx;
            } else if (slot == row_id) {
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Inserts a row (canonicalizing `eq_sort_mask` columns via `uf`).
    /// Returns `true` if a new row was inserted or an existing functional row changed/merged.
    pub fn insert(
        self: *Relation,
        allocator: Allocator,
        raw_row: []const Value,
        uf: *RelUnionFind,
    ) Allocator.Error!bool {
        return self.insertWithHooks(allocator, raw_row, uf, null);
    }

    pub fn insertWithHooks(
        self: *Relation,
        allocator: Allocator,
        raw_row: []const Value,
        uf: *RelUnionFind,
        hooks: ?MutHooks,
    ) Allocator.Error!bool {
        std.debug.assert(raw_row.len == self.spec.arity);
        var row: [max_arity]Value = undefined;
        const eq_mask = self.spec.eq_sort_mask;
        for (0..self.spec.arity) |c| {
            var v = raw_row[c];
            if (((eq_mask >> @as(u4, @intCast(c))) & 1) != 0) {
                v = uf.findMut(v);
            }
            row[c] = v;
        }

        // Grow key table if load (live + tombstones) > 70%.
        if ((self.key_count + self.key_tombstones + 1) * 10 >= self.key_slots.len * 7) {
            const target = @max(@as(usize, self.key_count) * 2 + 16, 64);
            try self.growKeyIndex(allocator, target);
        }

        const n_keys = self.spec.n_keys;
        const h32: u32 = @truncate(hashTuple(row[0..n_keys]));
        const mask = self.key_slots.len - 1;
        var idx: usize = @as(usize, h32) & mask;
        var first_tombstone: ?usize = null;

        while (true) {
            const slot = self.key_slots[idx];
            if (slot == empty_slot) {
                // Insert brand new row!
                const row_id = self.num_rows;
                for (0..self.spec.arity) |c| {
                    try self.cols[c].ensureUnusedCapacity(allocator, 1);
                }
                const needed_words = (@as(usize, row_id) >> 6) + 1;
                if (self.alive_bits.items.len < needed_words) {
                    try self.alive_bits.append(allocator, 0);
                }

                if (hooks) |hk| {
                    if (hk.proof) |pf| {
                        var origin_row: [max_arity]Value = undefined;
                        @memcpy(origin_row[0..self.spec.arity], raw_row);
                        if (hk.origin_override) |ov| {
                            if (pf.getRegistered(hk.table_id)) |rt| origin_row[rt.output_col] = ov;
                        }
                        try pf.recordRowInserted(hk.table_id, row_id, origin_row[0..self.spec.arity]);
                    }
                }

                // Infallible commit:
                for (0..self.spec.arity) |c| {
                    self.cols[c].appendAssumeCapacity(row[c]);
                }
                self.setAlive(row_id);
                self.num_rows += 1;
                self.live_rows += 1;

                const insert_idx = first_tombstone orelse idx;
                if (first_tombstone != null) self.key_tombstones -= 1;
                self.key_slots[insert_idx] = row_id;
                self.key_hashes[insert_idx] = h32;
                self.key_count += 1;
                self.version +|= 1;
                return true;
            }
            if (slot == tombstone_slot) {
                if (first_tombstone == null) first_tombstone = idx;
            } else if (self.key_hashes[idx] == h32 and self.keysMatchRow(slot, row[0..n_keys])) {
                // Key already exists: apply MergePolicy on value columns (`n_keys..arity`).
                if (n_keys == self.spec.arity) return false;

                var any_changed = false;
                var new_vals: [max_arity]Value = undefined;
                for (0..n_keys) |c| new_vals[c] = row[c];

                // Record proof origin & congruence edge for colliding `.union_val` term rows!
                var preserved_origin: ?Value = null;
                if (hooks) |hk| {
                    if (hk.proof) |pf| {
                        if (self.spec.merge == .union_val) {
                            if (pf.getRegistered(hk.table_id)) |rt| {
                                const old_orig = pf.rowOrigin(hk.table_id, slot, self.cols[rt.output_col].items[slot]);
                                const new_orig = hk.origin_override orelse raw_row[rt.output_col];
                                preserved_origin = old_orig;
                                if (hk.origin_override == null) {
                                    // Ensure `new_orig` has its pre-canonicalization constructor term recorded.
                                    try pf.recordRowInserted(hk.table_id, slot, raw_row);
                                    // Restore `slot`'s origin mapping to `old_orig`.
                                    rt.row_origins.items[slot] = old_orig;
                                }
                                if (old_orig != new_orig) {
                                    try pf.recordCongruenceEdge(old_orig, new_orig);
                                }
                            }
                        }
                    }
                }

                for (n_keys..self.spec.arity) |c| {
                    const old_v = self.cols[c].items[slot];
                    const new_v = row[c];
                    const merged_v: Value = switch (self.spec.merge) {
                        .union_val => blk: {
                            _ = try uf.union_(allocator, old_v, new_v);
                            break :blk uf.findMut(old_v);
                        },
                        else => applySemilatticeMerge(self.spec.merge, old_v, new_v, uf),
                    };
                    new_vals[c] = merged_v;
                    if (merged_v != old_v) any_changed = true;
                }

                if (!any_changed) return false;

                // Subsumption: supersede old row and append updated row in the current epoch
                // so semi-naive rules observe the updated value as a fresh delta!
                const row_id = self.num_rows;
                for (0..self.spec.arity) |c| {
                    try self.cols[c].ensureUnusedCapacity(allocator, 1);
                }
                const needed_words = (@as(usize, row_id) >> 6) + 1;
                if (self.alive_bits.items.len < needed_words) {
                    try self.alive_bits.append(allocator, 0);
                }

                const was_subsumed = self.isSubsumed(slot);
                if (was_subsumed) {
                    const needed_sub = (@as(usize, row_id) >> 6) + 1;
                    while (self.subsumed_bits.items.len < needed_sub) {
                        try self.subsumed_bits.append(allocator, 0);
                    }
                }

                if (hooks) |hk| {
                    if (hk.undo) |u| {
                        try u.recordRowBit(allocator, hk.table_id, slot, true, was_subsumed);
                    }
                    if (hk.proof) |pf| {
                        if (preserved_origin) |po| {
                            if (pf.getRegistered(hk.table_id)) |rt| {
                                const need_r = @as(usize, row_id) + 1;
                                if (rt.row_origins.items.len < need_r) {
                                    const old_l = rt.row_origins.items.len;
                                    try rt.row_origins.resize(allocator, need_r);
                                    @memset(rt.row_origins.items[old_l..need_r], std.math.maxInt(Value));
                                }
                                rt.row_origins.items[row_id] = po;
                            }
                        }
                    }
                }

                self.clearAlive(slot);
                if (was_subsumed) self.clearSubsumed(slot);
                for (0..self.spec.arity) |c| {
                    self.cols[c].appendAssumeCapacity(new_vals[c]);
                }
                self.setAlive(row_id);
                if (was_subsumed) {
                    self.subsumed_bits.items[row_id >> 6] |= (@as(u64, 1) << @as(u6, @intCast(row_id & 63)));
                    self.subsumed_rows += 1;
                }
                self.num_rows += 1;
                self.key_slots[idx] = row_id;
                self.version +|= 1;
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Deletes a specific live `row` in O(1), removing it from the key index,
    /// clearing its liveness & subsumption bits, and decrementing `live_rows`.
    /// Returns `true` if `row` was alive and is now deleted.
    pub fn deleteRow(self: *Relation, row: RowId) bool {
        if (row >= self.num_rows or !self.isAlive(row)) return false;
        self.removeKeySlot(row);
        self.clearAlive(row);
        self.clearSubsumed(row);
        self.live_rows -= 1;
        self.version +|= 1;
        return true;
    }

    pub fn deleteRowWithUndo(self: *Relation, allocator: Allocator, row: RowId, table_id: TableId, undo: ?*Database.DbUndoState) Allocator.Error!bool {
        if (row >= self.num_rows or !self.isAlive(row)) return false;
        if (undo) |u| {
            try u.recordRowBit(allocator, table_id, row, true, self.isSubsumed(row));
        }
        return self.deleteRow(row);
    }

    /// Deletes the row matching primary `keys[0..n_keys]` (`(delete ...)`).
    /// Returns `true` if a matching live row was deleted.
    pub fn deleteKey(self: *Relation, keys: []const Value) bool {
        const row = self.lookupKey(keys) orelse return false;
        return self.deleteRow(row);
    }

    /// Subsumes a specific live `row` (`(subsume ...)`): the row remains alive
    /// and queryable/extractable via `lookupKey`/`getRow`, but is masked out of
    /// `PackedTrie`/`FreeJoin` rule matching so it stops firing rules.
    /// Returns `true` if `row` transitioned from active to subsumed.
    pub fn subsumeRow(self: *Relation, allocator: Allocator, row: RowId) Allocator.Error!bool {
        return self.subsumeRowWithUndo(allocator, row, TableId.fromIndex(0), null);
    }

    pub fn subsumeRowWithUndo(self: *Relation, allocator: Allocator, row: RowId, table_id: TableId, undo: ?*Database.DbUndoState) Allocator.Error!bool {
        if (row >= self.num_rows or !self.isAlive(row)) return false;
        if (self.isSubsumed(row)) return false;
        const word: usize = row >> 6;
        if (self.subsumed_bits.items.len <= word) {
            const old_len = self.subsumed_bits.items.len;
            try self.subsumed_bits.resize(allocator, word + 1);
            @memset(self.subsumed_bits.items[old_len .. word + 1], 0);
        }
        if (undo) |u| {
            try u.recordRowBit(allocator, table_id, row, true, false);
        }
        self.subsumed_bits.items[word] |= (@as(u64, 1) << @as(u6, @intCast(row & 63)));
        self.subsumed_rows += 1;
        self.version +|= 1;
        return true;
    }

    /// Subsumes the live row matching primary `keys[0..n_keys]`.
    /// Returns `true` if a live non-subsumed row was newly subsumed.
    pub fn subsumeKey(self: *Relation, allocator: Allocator, keys: []const Value) Allocator.Error!bool {
        const row = self.lookupKey(keys) orelse return false;
        return self.subsumeRow(allocator, row);
    }

    /// Zero-allocation in-place compaction reclaiming deleted tombstone row slots
    /// while preserving exact monotonic `epoch_offsets`, `subsumed_bits`, and `key_slots`.
    pub fn compact(self: *Relation) void {
        if (self.live_rows == self.num_rows) return;
        self.version +|= 1;
        self.layout_version +|= 1;

        const arity = self.spec.arity;
        const old_num = self.num_rows;
        const has_sub = self.subsumed_rows > 0;
        var write_r: u32 = 0;
        var ep_idx: usize = 0;
        const n_ep = self.epoch_offsets.items.len;

        var r: u32 = 0;
        while (r < old_num) : (r += 1) {
            while (ep_idx < n_ep and self.epoch_offsets.items[ep_idx] == r) : (ep_idx += 1) {
                self.epoch_offsets.items[ep_idx] = write_r;
            }
            if (!self.isAlive(r)) continue;

            if (write_r != r) {
                for (0..arity) |c| {
                    self.cols[c].items[write_r] = self.cols[c].items[r];
                }
            }
            if (has_sub) {
                const src_sub = self.isSubsumed(r);
                const w_word = write_r >> 6;
                const w_mask = @as(u64, 1) << @as(u6, @intCast(write_r & 63));
                if (src_sub) {
                    self.subsumed_bits.items[w_word] |= w_mask;
                } else if (w_word < self.subsumed_bits.items.len) {
                    self.subsumed_bits.items[w_word] &= ~w_mask;
                }
            }
            write_r += 1;
        }
        while (ep_idx < n_ep) : (ep_idx += 1) {
            self.epoch_offsets.items[ep_idx] = write_r;
        }

        // Shrink column slices and refresh bitsets in-place (zero allocations!).
        for (0..arity) |c| {
            self.cols[c].items.len = write_r;
        }
        self.num_rows = write_r;
        std.debug.assert(write_r == self.live_rows);

        const needed_words: usize = if (write_r == 0) 0 else ((@as(usize, write_r) - 1) >> 6) + 1;
        self.alive_bits.items.len = needed_words;
        if (needed_words > 0) {
            @memset(self.alive_bits.items[0 .. needed_words - 1], ~@as(u64, 0));
            const rem_bits: u32 = write_r & 63;
            self.alive_bits.items[needed_words - 1] = if (rem_bits == 0)
                ~@as(u64, 0)
            else
                (@as(u64, 1) << @as(u6, @intCast(rem_bits))) - 1;
        }
        if (has_sub and self.subsumed_bits.items.len > needed_words) {
            @memset(self.subsumed_bits.items[needed_words..], 0);
            self.subsumed_bits.items.len = needed_words;
        } else if (has_sub and needed_words > 0) {
            const rem_bits: u32 = write_r & 63;
            if (rem_bits != 0) {
                self.subsumed_bits.items[needed_words - 1] &= (@as(u64, 1) << @as(u6, @intCast(rem_bits))) - 1;
            }
        }

        // Rebuild primary-key hash index in-place (zero allocations, eliminates tombstones!).
        if (self.key_slots.len > 0) {
            @memset(self.key_slots, empty_slot);
            self.key_count = 0;
            self.key_tombstones = 0;
            const mask = self.key_slots.len - 1;
            const n_keys = self.spec.n_keys;
            var key_buf: [max_arity]Value = undefined;
            for (0..write_r) |nr_us| {
                const nr: RowId = @intCast(nr_us);
                for (0..n_keys) |c| key_buf[c] = self.cols[c].items[nr];
                const h32: u32 = @truncate(hashTuple(key_buf[0..n_keys]));
                var slot_i: usize = @as(usize, h32) & mask;
                while (self.key_slots[slot_i] != empty_slot) {
                    slot_i = (slot_i + 1) & mask;
                }
                self.key_slots[slot_i] = nr;
                self.key_hashes[slot_i] = h32;
                self.key_count += 1;
            }
        }

        // Reset occurrence index so next incremental rebuild re-indexes compacted IDs cleanly.
        @memset(self.occ_head.items, empty_slot);
        self.occ_pool.clearRetainingCapacity();
        self.occ_indexed_rows = 0;
    }

    fn refreshOccurrenceIndex(self: *Relation, allocator: Allocator, table_id: TableId, undo: ?*Database.DbUndoState) Allocator.Error!void {
        const eq_mask = self.spec.eq_sort_mask;
        const arity = self.spec.arity;
        const start_row = self.occ_indexed_rows;
        const end_row = self.num_rows;
        if (start_row >= end_row) return;

        // Find max eq value in new rows to size `occ_head` once cleanly.
        var max_v: Value = 0;
        for (0..arity) |c| {
            if (((eq_mask >> @as(u4, @intCast(c))) & 1) == 0) continue;
            for (self.cols[c].items[start_row..end_row]) |v| {
                if (v > max_v) max_v = v;
            }
        }
        const needed = @as(usize, max_v) + 1;
        if (self.occ_head.items.len < needed) {
            const old_len = self.occ_head.items.len;
            try self.occ_head.resize(allocator, needed);
            @memset(self.occ_head.items[old_len..needed], empty_slot);
        }

        for (start_row..end_row) |r_us| {
            const r: RowId = @intCast(r_us);
            if (!self.isAlive(r)) continue;
            for (0..arity) |c| {
                if (((eq_mask >> @as(u4, @intCast(c))) & 1) == 0) continue;
                const v = self.cols[c].items[r];
                const old_head = self.occ_head.items[v];
                if (undo) |u| {
                    try u.recordOccHead(allocator, table_id, v, old_head);
                }
                const idx: u32 = @intCast(self.occ_pool.items.len);
                try self.occ_pool.append(allocator, .{ .row = r, .next = old_head });
                self.occ_head.items[v] = idx;
            }
        }
        self.occ_indexed_rows = end_row;
    }

    /// Canonicalizes all rows affected by recent union-find merges, performing
    /// adaptive incremental (via dense flat occurrence index) or columnar-sweep
    /// relational congruence closure (`MergePolicy`) on colliding canonical keys.
    /// Returns `true` if any row changed or triggered new merges.
    pub fn rebuild(
        self: *Relation,
        allocator: Allocator,
        uf: *RelUnionFind,
        scratch_dirty_rows: *std.ArrayList(RowId),
    ) Allocator.Error!bool {
        return self.rebuildWithHooks(allocator, uf, scratch_dirty_rows, null);
    }

    pub fn rebuildWithHooks(
        self: *Relation,
        allocator: Allocator,
        uf: *RelUnionFind,
        scratch_dirty_rows: *std.ArrayList(RowId),
        hooks: ?MutHooks,
    ) Allocator.Error!bool {
        const eq_mask = self.spec.eq_sort_mask;
        if (eq_mask == 0 or self.rebuild_cursor == uf.displaced.items.len) {
            return false;
        }
        const disp_start = self.rebuild_cursor;
        const disp_end = uf.displaced.items.len;
        const new_disp = uf.displaced.items[disp_start..disp_end];
        self.rebuild_cursor = disp_end;

        scratch_dirty_rows.clearRetainingCapacity();
        const arity = self.spec.arity;
        const undo_ptr = if (hooks) |hk| hk.undo else null;
        const tbl_id = if (hooks) |hk| hk.table_id else TableId.fromIndex(0);

        // Adaptive strategy: use O(delta) dense occurrence index when displaced count is
        // small relative to table size (e.g., deep congruence chains), else flat bitset sweep!
        if (self.live_rows >= 64 and new_disp.len * 8 < self.live_rows) {
            try self.refreshOccurrenceIndex(allocator, tbl_id, undo_ptr);

            if (self.occ_row_stamp.items.len < self.num_rows) {
                const old_len = self.occ_row_stamp.items.len;
                try self.occ_row_stamp.resize(allocator, self.num_rows);
                @memset(self.occ_row_stamp.items[old_len..self.num_rows], 0);
            }
            if (self.occ_stamp_gen == std.math.maxInt(u32)) {
                @memset(self.occ_row_stamp.items, 0);
                self.occ_stamp_gen = 1;
            } else {
                self.occ_stamp_gen += 1;
            }
            const stamp = self.occ_stamp_gen;

            for (new_disp) |v| {
                if (v >= self.occ_head.items.len) continue;
                var cur = self.occ_head.items[v];
                while (cur != empty_slot) {
                    const node = self.occ_pool.items[cur];
                    cur = node.next;
                    const r = node.row;
                    if (self.isAlive(r) and self.occ_row_stamp.items[r] != stamp) {
                        self.occ_row_stamp.items[r] = stamp;
                        try scratch_dirty_rows.append(allocator, r);
                    }
                }
            }
        } else {
            const n_words = self.alive_bits.items.len;
            for (0..n_words) |w| {
                var bits = self.alive_bits.items[w];
                while (bits != 0) {
                    const tz: u32 = @ctz(bits);
                    bits &= bits - 1;
                    const r: RowId = @as(RowId, @intCast(w << 6)) + tz;
                    var dirty = false;
                    for (0..arity) |c| {
                        if (((eq_mask >> @as(u4, @intCast(c))) & 1) == 0) continue;
                        const v = self.cols[c].items[r];
                        if (uf.findMut(v) != v) {
                            dirty = true;
                            break;
                        }
                    }
                    if (dirty) {
                        try scratch_dirty_rows.append(allocator, r);
                    }
                }
            }
        }

        if (scratch_dirty_rows.items.len == 0) return false;

        // Remove all dirty rows from KeyIndex & mark dead first, then re-insert
        // canonicalized versions (preserving subsumption & triggering congruence merges!).
        var row_buf: [max_arity]Value = undefined;
        var was_sub_flags: std.ArrayList(bool) = .empty;
        defer was_sub_flags.deinit(allocator);
        if (self.subsumed_rows > 0) {
            try was_sub_flags.ensureTotalCapacity(allocator, scratch_dirty_rows.items.len);
        }

        for (scratch_dirty_rows.items) |r| {
            const sub = self.isSubsumed(r);
            if (undo_ptr) |u| {
                try u.recordRowBit(allocator, tbl_id, r, true, sub);
            }
            if (self.subsumed_rows > 0) {
                was_sub_flags.appendAssumeCapacity(sub);
            }
            self.removeKeySlot(r);
            self.clearAlive(r);
            if (sub) self.clearSubsumed(r);
            self.live_rows -= 1;
        }
        self.version +|= 1;

        var changed = false;
        for (scratch_dirty_rows.items, 0..) |r, idx| {
            for (0..arity) |c| {
                row_buf[c] = self.cols[c].items[r];
            }
            var row_hooks = hooks;
            if (row_hooks) |*rhk| {
                if (rhk.proof) |pf| {
                    if (pf.getRegistered(rhk.table_id)) |rt| {
                        rhk.origin_override = pf.rowOrigin(rhk.table_id, r, row_buf[rt.output_col]);
                    }
                }
            }
            if (try self.insertWithHooks(allocator, row_buf[0..arity], uf, row_hooks)) {
                changed = true;
            }
            if (idx < was_sub_flags.items.len and was_sub_flags.items[idx]) {
                // Canonicalize key columns to re-apply subsumption to the surviving canonical row.
                var canon_keys: [max_arity]Value = undefined;
                for (0..self.spec.n_keys) |c| {
                    var v = row_buf[c];
                    if (((eq_mask >> @as(u4, @intCast(c))) & 1) != 0) v = uf.findMut(v);
                    canon_keys[c] = v;
                }
                if (self.lookupKey(canon_keys[0..self.spec.n_keys])) |surv| {
                    _ = try self.subsumeRowWithUndo(allocator, surv, tbl_id, undo_ptr);
                }
            }
        }

        // Automatically compact dead tombstone rows in-place when fragmentation > 50%
        // (skipped while a checkpoint scope is active so pre-checkpoint RowIds stay immutable!).
        if (undo_ptr == null and self.num_rows >= 256 and self.live_rows * 2 < self.num_rows) {
            self.compact();
        }

        return changed or scratch_dirty_rows.items.len > 0;
    }
};

// ============================================================================
// Query & Worst-Case Optimal Free-Join (WCOJ) Engine
// ============================================================================

pub const EpochFilter = union(enum) {
    all,
    range: struct {
        start_epoch: usize,
        end_epoch: usize,
    },
};

pub const QueryTerm = union(enum) {
    variable: u8,
    constant: Value,
};

pub const Atom = struct {
    table: TableId,
    terms: []const QueryTerm,
    epoch_filter: EpochFilter = .all,
};

pub const FilterOp = enum { eq, neq, lt, le };

pub const Filter = struct {
    op: FilterOp,
    lhs_var: u8,
    rhs_var: u8,
};

/// Negated anti-join atom (`not_in`): rejects any match whose bound tuple exists in `table`.
/// All variables appearing in `terms` must be bound by positive `Query.atoms`.
pub const NegatedAtom = struct {
    table: TableId,
    terms: []const QueryTerm,
};

pub const Query = struct {
    atoms: []const Atom,
    filters: []const Filter = &.{},
    /// Optional stratified anti-join negated atoms (`not_in`). Zero cost when empty.
    not_in: []const NegatedAtom = &.{},
};

/// Arena-allocated CSR-packed multi-level sorted trie for an atom projected onto
/// a specific join column order. Zero per-node heap allocations!
pub const PackedTrie = struct {
    depth: u8,
    /// For each level `d in 0..depth`:
    /// - `keys[d]` holds distinct sorted values within each parent bucket.
    /// - `offsets[d]` has length `parent_buckets + 1`: parent bucket `p` spans
    ///   `offsets[d][p] .. offsets[d][p + 1]` in `keys[d]`.
    /// Level 0 has 1 root bucket: `keys[0][0..keys[0].len]`.
    keys: [max_arity][]Value = [_][]Value{&.{}} ** max_arity,
    offsets: [max_arity][]u32 = [_][]u32{&.{}} ** max_arity,
    is_empty: bool = true,
};

/// Fast radix-assisted tuple sort + CSR trie builder allocated purely inside `arena`.
pub fn buildPackedTrie(
    arena: Allocator,
    rel: *const Relation,
    proj_cols: []const u8,
    const_cols: []const u8,
    const_vals: []const Value,
    same_var_pairs: []const [2]u8,
    epoch_filter: EpochFilter,
) Allocator.Error!PackedTrie {
    const depth: usize = proj_cols.len;
    const range = rel.resolveEpochRange(epoch_filter);
    if (range.start >= range.end) return .{ .depth = @intCast(depth), .is_empty = true };

    // Collect matching row IDs in `[range.start, range.end)` using bitset scanning!
    var rows: std.ArrayList(RowId) = .empty;
    const start_word = range.start >> 6;
    const end_word = (range.end + 63) >> 6;
    const has_subsumed = rel.subsumed_rows > 0;
    for (start_word..@min(end_word, rel.alive_bits.items.len)) |w| {
        var bits = rel.alive_bits.items[w];
        if (has_subsumed and w < rel.subsumed_bits.items.len) {
            bits &= ~rel.subsumed_bits.items[w];
        }
        const base: u32 = @intCast(w << 6);
        if (base < range.start) {
            bits &= (~@as(u64, 0)) << @as(u6, @intCast(range.start - base));
        }
        if (base + 64 > range.end) {
            const keep: u6 = @intCast(range.end - base);
            bits &= (@as(u64, 1) << keep) - 1;
        }
        while (bits != 0) {
            const tz: u32 = @ctz(bits);
            bits &= bits - 1;
            const r: RowId = base + tz;

            var ok = true;
            for (const_cols, const_vals) |cc, cv| {
                if (rel.cols[cc].items[r] != cv) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            for (same_var_pairs) |pair| {
                if (rel.cols[pair[0]].items[r] != rel.cols[pair[1]].items[r]) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;

            try rows.append(arena, r);
        }
    }

    return buildPackedTrieFromRows(arena, rel, proj_cols, rows.items);
}

/// Semi-join filtered trie builder: keeps only rows whose leading projection column
/// (`proj_cols[0]`) appears in `lead_domain` (sorted distinct `Value`s).
/// Uses O(1) primary-key hash probes when `proj_cols[0] == 0` on a single-key functional
/// table, otherwise a 256-bit stack bloom + range check to skip 99%+ of non-matching rows!
fn buildPackedTrieSemiJoin(
    arena: Allocator,
    rel: *const Relation,
    proj_cols: []const u8,
    const_cols: []const u8,
    const_vals: []const Value,
    same_var_pairs: []const [2]u8,
    epoch_filter: EpochFilter,
    lead_domain: []const Value,
) Allocator.Error!PackedTrie {
    const depth: usize = proj_cols.len;
    if (depth == 0 or lead_domain.len == 0) return .{ .depth = @intCast(depth), .is_empty = true };
    const range = rel.resolveEpochRange(epoch_filter);
    if (range.start >= range.end) return .{ .depth = @intCast(depth), .is_empty = true };

    var rows: std.ArrayList(RowId) = .empty;
    const has_subsumed = rel.subsumed_rows > 0;

    // Fast Path A: O(1) primary-key hash probe when leading column is the sole key (n_keys == 1)!
    if (rel.spec.n_keys == 1 and proj_cols[0] == 0) {
        for (lead_domain) |k| {
            const r = rel.lookupKey(&.{k}) orelse continue;
            if (r < range.start or r >= range.end) continue;
            if (!rel.isAlive(r)) continue;
            if (has_subsumed and rel.isSubsumed(r)) continue;
            var ok = true;
            for (const_cols, const_vals) |cc, cv| {
                if (rel.cols[cc].items[r] != cv) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            for (same_var_pairs) |pair| {
                if (rel.cols[pair[0]].items[r] != rel.cols[pair[1]].items[r]) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            try rows.append(arena, r);
        }
        return buildPackedTrieFromRows(arena, rel, proj_cols, rows.items);
    }

    // Fast Path B: 256-bit stack bloom + min/max bounding box over lead_domain!
    const min_v = lead_domain[0];
    const max_v = lead_domain[lead_domain.len - 1];
    var bloom: [4]u64 = .{ 0, 0, 0, 0 };
    for (lead_domain) |v| {
        const h: u8 = @truncate((v *% 0x9e3779b1) >> 24);
        bloom[h >> 6] |= @as(u64, 1) << @as(u6, @truncate(h));
    }

    const lead_col = rel.cols[proj_cols[0]].items;
    const start_word = range.start >> 6;
    const end_word = (range.end + 63) >> 6;
    for (start_word..@min(end_word, rel.alive_bits.items.len)) |w| {
        var bits = rel.alive_bits.items[w];
        if (has_subsumed and w < rel.subsumed_bits.items.len) {
            bits &= ~rel.subsumed_bits.items[w];
        }
        const base: u32 = @intCast(w << 6);
        if (base < range.start) {
            bits &= (~@as(u64, 0)) << @as(u6, @intCast(range.start - base));
        }
        if (base + 64 > range.end) {
            const keep: u6 = @intCast(range.end - base);
            bits &= (@as(u64, 1) << keep) - 1;
        }
        while (bits != 0) {
            const tz: u32 = @ctz(bits);
            bits &= bits - 1;
            const r: RowId = base + tz;
            const lv = lead_col[r];
            if (lv < min_v or lv > max_v) continue;
            const h: u8 = @truncate((lv *% 0x9e3779b1) >> 24);
            if ((bloom[h >> 6] & (@as(u64, 1) << @as(u6, @truncate(h)))) == 0) continue;
            if (sortedFind(lead_domain, lv) == null) continue;

            var ok = true;
            for (const_cols, const_vals) |cc, cv| {
                if (rel.cols[cc].items[r] != cv) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            for (same_var_pairs) |pair| {
                if (rel.cols[pair[0]].items[r] != rel.cols[pair[1]].items[r]) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            try rows.append(arena, r);
        }
    }
    return buildPackedTrieFromRows(arena, rel, proj_cols, rows.items);
}

fn buildPackedTrieFromRows(
    arena: Allocator,
    rel: *const Relation,
    proj_cols: []const u8,
    rows_slice: []RowId,
) Allocator.Error!PackedTrie {
    const depth: usize = proj_cols.len;
    const n = rows_slice.len;
    if (n == 0) return .{ .depth = @intCast(depth), .is_empty = true };
    if (depth == 0) return .{ .depth = 0, .is_empty = false };
    var rows_items = rows_slice;

    // Sort `rows_items` lexicographically by `proj_cols[0..depth]`.
    // Use 8-bit LSD radix sort when `n >= 256` (O(depth * n) linear time!),
    // or pdq/std.mem.sort when `n < 256` (super fast in L1 cache).
    if (n >= 256) {
        const tmp = try arena.alloc(RowId, n);
        var src = rows_items;
        var dst = tmp;
        var counts: [256]u32 = undefined;

        var d: usize = depth;
        while (d > 0) {
            d -= 1;
            const col_data = rel.cols[proj_cols[d]].items;

            // Check maximum value in this column to skip zero upper bytes (huge win for dense IDs < 65536!).
            var max_v: Value = 0;
            for (src) |r| {
                const v = col_data[r];
                if (v > max_v) max_v = v;
            }
            const passes: u5 = if (max_v <= 0xFF) 1 else if (max_v <= 0xFFFF) 2 else if (max_v <= 0xFFFFFF) 3 else 4;

            var pass: u5 = 0;
            while (pass < passes) : (pass += 1) {
                const shift: u5 = pass * 8;
                @memset(&counts, 0);
                for (src) |r| {
                    counts[(col_data[r] >> shift) & 0xFF] += 1;
                }
                var sum: u32 = 0;
                for (&counts) |*c| {
                    const cnt = c.*;
                    c.* = sum;
                    sum += cnt;
                }
                for (src) |r| {
                    const b = (col_data[r] >> shift) & 0xFF;
                    dst[counts[b]] = r;
                    counts[b] += 1;
                }
                const swap = src;
                src = dst;
                dst = swap;
            }
        }
        rows_items = src;
    } else {
        const SortCtx = struct {
            rel: *const Relation,
            proj: []const u8,
            fn lessThan(ctx: @This(), a: RowId, b: RowId) bool {
                for (ctx.proj) |c| {
                    const va = ctx.rel.cols[c].items[a];
                    const vb = ctx.rel.cols[c].items[b];
                    if (va != vb) return va < vb;
                }
                return false;
            }
        };
        std.mem.sort(RowId, rows_items, SortCtx{ .rel = rel, .proj = proj_cols }, SortCtx.lessThan);
    }

    // Build compact CSR levels bottom-up/top-down from sorted `rows`.
    var trie = PackedTrie{ .depth = @intCast(depth), .is_empty = false };

    // Track row-ranges `[start, end)` for each node in the previous level.
    var prev_starts: std.ArrayList(u32) = .empty;
    var prev_ends: std.ArrayList(u32) = .empty;
    try prev_starts.append(arena, 0);
    try prev_ends.append(arena, @intCast(n));

    var next_starts: std.ArrayList(u32) = .empty;
    var next_ends: std.ArrayList(u32) = .empty;

    for (0..depth) |d| {
        const col_data = rel.cols[proj_cols[d]].items;
        const parent_cnt = prev_starts.items.len;
        const offsets = try arena.alloc(u32, parent_cnt + 1);
        var level_keys: std.ArrayList(Value) = .empty;
        next_starts.clearRetainingCapacity();
        next_ends.clearRetainingCapacity();

        for (0..parent_cnt) |p| {
            offsets[p] = @intCast(level_keys.items.len);
            const r_start = prev_starts.items[p];
            const r_end = prev_ends.items[p];
            var cur = r_start;
            while (cur < r_end) {
                const k = col_data[rows_items[cur]];
                const group_start = cur;
                cur += 1;
                while (cur < r_end and col_data[rows_items[cur]] == k) : (cur += 1) {}
                try level_keys.append(arena, k);
                if (d + 1 < depth) {
                    try next_starts.append(arena, group_start);
                    try next_ends.append(arena, cur);
                }
            }
        }
        offsets[parent_cnt] = @intCast(level_keys.items.len);
        trie.keys[d] = level_keys.items;
        trie.offsets[d] = offsets;

        std.mem.swap(std.ArrayList(u32), &prev_starts, &next_starts);
        std.mem.swap(std.ArrayList(u32), &prev_ends, &next_ends);
    }

    return trie;
}

/// Branchless / linear-hybrid sorted lookup returning index of `target` in `slice`, or `null`.
inline fn sortedFind(slice: []const Value, target: Value) ?usize {
    return fj.sortedFindSimd(slice, target);
}

/// Declarative rule action executed for each tuple matched by a relational rule.
pub const ActionTerm = union(enum) {
    variable: u8,
    constant: Value,
    fresh_id,
    /// Saturating sum of two bound variables (`bindings[v0] +| bindings[v1]`, e.g. shortest path!).
    add_vars: [2]u8,
    /// Saturating sum of a bound variable and constant (`bindings[v] +| delta`).
    add_var_const: struct { variable: u8, delta: Value },
    /// Minimum of two bound variables (`@min(bindings[v0], bindings[v1])`).
    min_vars: [2]u8,
    /// Maximum of two bound variables (`@max(bindings[v0], bindings[v1])`).
    max_vars: [2]u8,
    /// Bitwise OR of two bound variables (`bindings[v0] | bindings[v1]`).
    bit_or_vars: [2]u8,
    /// Bitwise AND of two bound variables (`bindings[v0] & bindings[v1]`).
    bit_and_vars: [2]u8,
    /// Packed interval hull join (`intervalJoin(bindings[v0], bindings[v1])`).
    interval_join_vars: [2]u8,
    /// Packed interval intersection meet (`intervalMeet(bindings[v0], bindings[v1])`).
    interval_meet_vars: [2]u8,
    /// Packed interval saturating addition (`intervalAdd(bindings[v0], bindings[v1])`).
    interval_add_vars: [2]u8,
};

pub const RuleAction = union(enum) {
    insert: struct {
        table: TableId,
        args: []const ActionTerm,
    },
    /// Declarative row deletion (`(delete (table k0 ...))`) matching `egglog`.
    delete: struct {
        table: TableId,
        keys: []const ActionTerm,
    },
    /// Declarative row subsumption (`(subsume (table k0 ...))`) matching `egglog`:
    /// row stays alive/extractable while stopping further rule matches.
    subsume: struct {
        table: TableId,
        keys: []const ActionTerm,
    },
    union_vars: [2]u8,
    custom: struct {
        ctx: ?*anyopaque = null,
        func: *const fn (ctx: ?*anyopaque, db: *Database, bindings: []const Value) Allocator.Error!void,
    },
};

pub const RelationalRule = struct {
    name: []const u8,
    query: Query,
    actions: []const RuleAction,
};

pub const RunStats = struct {
    iterations: usize = 0,
    saturated: bool = false,
    total_matches: usize = 0,
};

pub const StratificationError = Allocator.Error || error{
    /// Rule set contains a negative dependency cycle (not stratifiable).
    NegativeCycle,
    /// A negated `not_in` atom references a variable not bound by any positive atom.
    UnboundNegatedVar,
};

pub const StratifiedStats = struct {
    strata: usize = 0,
    total_iterations: usize = 0,
    total_matches: usize = 0,
    saturated: bool = false,
};

/// Multi-relation Relational E-Graph & Semi-Naive Free-Join (WCOJ) Database.
const StagedInsert = struct {
    table: TableId,
    arity: u8,
    row: [max_arity]Value,
};

const StagedKeyOp = struct {
    table: TableId,
    n_keys: u8,
    keys: [max_arity]Value,
};

const StagedUnion = struct {
    a: Value,
    b: Value,
    rule_name: []const u8,
};

pub const Database = struct {
    pub const CheckpointToken = struct {
        depth: usize,
    };

    const TableCheckpoint = struct {
        num_rows: u32,
        live_rows: u32,
        subsumed_rows: u32,
        epoch_offsets_len: usize,
        rebuild_cursor: usize,
        occ_pool_len: usize,
        occ_indexed_rows: u32,
        version: u64,
    };

    const RowBitUndo = struct {
        table_idx: u32,
        row: RowId,
        old_alive: bool,
        old_subsumed: bool,
    };

    const OccHeadUndo = struct {
        table_idx: u32,
        val: Value,
        old_head: u32,
    };

    const DbCheckpointFrame = struct {
        epoch: usize,
        num_tables: usize,
        uf_parents_len: usize,
        uf_displaced_len: usize,
        proof_cp: ?rel_proof.ProofCheckpoint = null,
        table_hdrs: []TableCheckpoint,
        row_edits: std.ArrayList(RowBitUndo) = .empty,
        occ_edits: std.ArrayList(OccHeadUndo) = .empty,

        fn deinit(self: *DbCheckpointFrame, allocator: Allocator) void {
            if (self.table_hdrs.len > 0) allocator.free(self.table_hdrs);
            self.row_edits.deinit(allocator);
            self.occ_edits.deinit(allocator);
        }
    };

    pub const DbUndoState = struct {
        stack: std.ArrayList(DbCheckpointFrame) = .empty,

        pub fn deinit(self: *DbUndoState, allocator: Allocator) void {
            for (self.stack.items) |*fr| fr.deinit(allocator);
            self.stack.deinit(allocator);
        }

        pub noinline fn recordRowBit(
            self: *DbUndoState,
            allocator: Allocator,
            table_id: TableId,
            row: RowId,
            old_alive: bool,
            old_subsumed: bool,
        ) Allocator.Error!void {
            const top = &self.stack.items[self.stack.items.len - 1];
            const tid = table_id.index();
            if (tid >= top.table_hdrs.len) return;
            if (row >= top.table_hdrs[tid].num_rows) return;
            try top.row_edits.append(allocator, .{
                .table_idx = @intCast(tid),
                .row = row,
                .old_alive = old_alive,
                .old_subsumed = old_subsumed,
            });
        }

        pub noinline fn recordOccHead(
            self: *DbUndoState,
            allocator: Allocator,
            table_id: TableId,
            val: Value,
            old_head: u32,
        ) Allocator.Error!void {
            const top = &self.stack.items[self.stack.items.len - 1];
            const tid = table_id.index();
            if (tid >= top.table_hdrs.len) return;
            try top.occ_edits.append(allocator, .{
                .table_idx = @intCast(tid),
                .val = val,
                .old_head = old_head,
            });
        }
    };

    allocator: Allocator,
    uf: RelUnionFind = .{},
    tables: std.ArrayList(Relation) = .empty,
    epoch: usize = 0,

    // Reusable arena for ephemeral delta tries built during a single query (zero steady-state mallocs!).
    query_arena: std.heap.ArenaAllocator,
    /// Persistent version-validated PackedTrie cache eliminating repeated sorting of unchanged
    /// relations (e.g. static lookup/Edge tables) across semi-naive saturation iterations!
    trie_cache: semi_naive.TrieCache(PackedTrie),
    scratch_dirty_rows: std.ArrayList(RowId) = .empty,

    // Staged mutation buffers for batched semi-naive rule application.
    staged_inserts: std.ArrayList(StagedInsert) = .empty,
    staged_deletes: std.ArrayList(StagedKeyOp) = .empty,
    staged_subsumes: std.ArrayList(StagedKeyOp) = .empty,
    staged_unions: std.ArrayList(StagedUnion) = .empty,
    /// Optional heap-owned table names allocated when deserializing `EGRPH03` snapshots.
    owned_table_names: std.ArrayList([]u8) = .empty,
    /// Optional zero-overhead O(delta) checkpoint undo stack (`null` when inactive).
    undo_state: ?*DbUndoState = null,
    /// Optional zero-overhead rule-indexed congruence & `EGPRF02` proof forest (`null` by default).
    proof_forest: ?*RelProofForest = null,

    pub fn init(allocator: Allocator) Database {
        return .{
            .allocator = allocator,
            .query_arena = std.heap.ArenaAllocator.init(allocator),
            .trie_cache = semi_naive.TrieCache(PackedTrie).init(allocator),
        };
    }

    pub fn deinit(self: *Database) void {
        for (self.tables.items) |*t| {
            t.deinit(self.allocator);
        }
        self.tables.deinit(self.allocator);
        self.uf.deinit(self.allocator);
        self.query_arena.deinit();
        self.trie_cache.deinit(self.allocator);
        self.scratch_dirty_rows.deinit(self.allocator);
        self.staged_inserts.deinit(self.allocator);
        self.staged_deletes.deinit(self.allocator);
        self.staged_subsumes.deinit(self.allocator);
        self.staged_unions.deinit(self.allocator);
        for (self.owned_table_names.items) |name| self.allocator.free(name);
        self.owned_table_names.deinit(self.allocator);
        if (self.undo_state) |u| {
            u.deinit(self.allocator);
            self.allocator.destroy(u);
        }
        if (self.proof_forest) |pf| {
            pf.deinit();
            self.allocator.destroy(pf);
        }
        self.* = undefined;
    }

    // ------------------------------------------------------------------------
    // G21: Incremental O(delta) Push/Pop Checkpoints on Relational `Database`
    // ------------------------------------------------------------------------

    /// Pushes an O(delta) undo checkpoint onto this `Database`. Supports nested
    /// checkpoints across inserts, semilattice merges, unions, deletes, subsumptions,
    /// rebuilds, and proof forest edges without cloning any table!
    pub noinline fn checkpoint(self: *Database) Allocator.Error!CheckpointToken {
        const hdrs: []TableCheckpoint = if (self.tables.items.len > 0)
            try self.allocator.alloc(TableCheckpoint, self.tables.items.len)
        else
            &.{};
        errdefer if (hdrs.len > 0) self.allocator.free(hdrs);

        for (self.tables.items, 0..) |*t, i| {
            hdrs[i] = .{
                .num_rows = t.num_rows,
                .live_rows = t.live_rows,
                .subsumed_rows = t.subsumed_rows,
                .epoch_offsets_len = t.epoch_offsets.items.len,
                .rebuild_cursor = t.rebuild_cursor,
                .occ_pool_len = t.occ_pool.items.len,
                .occ_indexed_rows = t.occ_indexed_rows,
                .version = t.version,
            };
        }

        var created_state = false;
        const st: *DbUndoState = self.undo_state orelse blk: {
            const ptr = try self.allocator.create(DbUndoState);
            ptr.* = .{};
            created_state = true;
            break :blk ptr;
        };
        errdefer if (created_state) self.allocator.destroy(st);

        try st.stack.append(self.allocator, .{
            .epoch = self.epoch,
            .num_tables = self.tables.items.len,
            .uf_parents_len = self.uf.parents.items.len,
            .uf_displaced_len = self.uf.displaced.items.len,
            .proof_cp = if (self.proof_forest) |pf| pf.checkpoint() else null,
            .table_hdrs = hdrs,
        });
        self.undo_state = st;
        self.uf.no_compress = true;
        return .{ .depth = st.stack.items.len };
    }

    pub inline fn checkpointDepth(self: *const Database) usize {
        return if (self.undo_state) |u| u.stack.items.len else 0;
    }

    /// Commits (keeps) all mutations since `token`, merging undo logs into any outer checkpoint.
    pub noinline fn commitCheckpoint(self: *Database, token: CheckpointToken) Allocator.Error!void {
        const st = self.undo_state.?;
        std.debug.assert(token.depth >= 1 and token.depth <= st.stack.items.len);
        while (st.stack.items.len >= token.depth) {
            var top = st.stack.pop().?;
            if (st.stack.items.len == 0) {
                top.deinit(self.allocator);
                st.deinit(self.allocator);
                self.allocator.destroy(st);
                self.undo_state = null;
                self.uf.no_compress = false;
                break;
            }
            const parent = &st.stack.items[st.stack.items.len - 1];
            errdefer st.stack.appendAssumeCapacity(top);
            try parent.row_edits.ensureUnusedCapacity(self.allocator, top.row_edits.items.len);
            try parent.occ_edits.ensureUnusedCapacity(self.allocator, top.occ_edits.items.len);
            for (top.row_edits.items) |ed| {
                if (ed.table_idx < parent.table_hdrs.len and ed.row < parent.table_hdrs[ed.table_idx].num_rows) {
                    parent.row_edits.appendAssumeCapacity(ed);
                }
            }
            for (top.occ_edits.items) |ed| {
                if (ed.table_idx < parent.table_hdrs.len) {
                    parent.occ_edits.appendAssumeCapacity(ed);
                }
            }
            top.deinit(self.allocator);
        }
    }

    /// Rolls back all mutations since `token` in strict O(delta) time (including
    /// tuple inserts, semilattice merges, deletes, subsumptions, union-find merges,
    /// rebuilds, newly added tables, and proof edges!).
    pub noinline fn rollback(self: *Database, token: CheckpointToken) Allocator.Error!void {
        const st = self.undo_state.?;
        std.debug.assert(token.depth >= 1 and token.depth <= st.stack.items.len);

        // Pre-size key indices before mutating so rollback is atomic under OOM!
        var fi: usize = st.stack.items.len;
        while (fi >= token.depth) : (fi -= 1) {
            const cp = &st.stack.items[fi - 1];
            for (cp.table_hdrs, 0..) |th, tid| {
                if (tid >= self.tables.items.len) continue;
                const rel = &self.tables.items[tid];
                const extra_tombs = if (rel.num_rows > th.num_rows) rel.num_rows - th.num_rows else 0;
                const worst = @as(usize, rel.key_count) + rel.key_tombstones + extra_tombs + cp.row_edits.items.len + 1;
                if (worst * 10 >= rel.key_slots.len * 7) {
                    const target = @max((@as(usize, rel.key_count) + cp.row_edits.items.len) * 2 + 16, 64);
                    try rel.growKeyIndex(self.allocator, target);
                }
            }
        }

        while (st.stack.items.len >= token.depth) {
            var cp = st.stack.pop().?;
            defer cp.deinit(self.allocator);

            // 1. Unwind RelUnionFind merges in reverse chronological order.
            var di = self.uf.displaced.items.len;
            while (di > cp.uf_displaced_len) {
                di -= 1;
                const loser = self.uf.displaced.items[di];
                self.uf.parents.items[loser] = loser;
            }
            self.uf.displaced.shrinkRetainingCapacity(cp.uf_displaced_len);
            self.uf.parents.shrinkRetainingCapacity(cp.uf_parents_len);

            // 2. Drop any tables added after `cp.num_tables`.
            while (self.tables.items.len > cp.num_tables) {
                var added = self.tables.pop().?;
                added.deinit(self.allocator);
            }

            // 3. Remove post-checkpoint rows `th.num_rows .. rel.num_rows` in O(delta).
            for (cp.table_hdrs, 0..) |th, tid| {
                const rel = &self.tables.items[tid];
                if (rel.num_rows > th.num_rows) {
                    var r: RowId = rel.num_rows;
                    while (r > th.num_rows) {
                        r -= 1;
                        if (rel.isAlive(r)) {
                            rel.removeKeySlot(r);
                            rel.clearAlive(r);
                            rel.clearSubsumed(r);
                        }
                    }
                    for (0..rel.spec.arity) |c| {
                        rel.cols[c].shrinkRetainingCapacity(th.num_rows);
                    }
                    const keep_words: usize = if (th.num_rows == 0) 0 else ((@as(usize, th.num_rows) - 1) >> 6) + 1;
                    if (rel.alive_bits.items.len > keep_words) {
                        rel.alive_bits.shrinkRetainingCapacity(keep_words);
                    }
                    if (rel.subsumed_bits.items.len > keep_words) {
                        rel.subsumed_bits.shrinkRetainingCapacity(keep_words);
                    }
                    rel.num_rows = th.num_rows;
                }
            }

            // 4. Replay pre-checkpoint row bit edits in reverse order.
            var ri = cp.row_edits.items.len;
            while (ri > 0) {
                ri -= 1;
                const ed = cp.row_edits.items[ri];
                const rel = &self.tables.items[ed.table_idx];
                const cur_alive = rel.isAlive(ed.row);
                if (ed.old_alive and !cur_alive) {
                    rel.setAlive(ed.row);
                    try rel.insertExistingRowKey(self.allocator, ed.row);
                } else if (!ed.old_alive and cur_alive) {
                    rel.removeKeySlot(ed.row);
                    rel.clearAlive(ed.row);
                }
                const cur_sub = rel.isSubsumed(ed.row);
                if (ed.old_subsumed and !cur_sub) {
                    const w = ed.row >> 6;
                    if (w < rel.subsumed_bits.items.len) {
                        rel.subsumed_bits.items[w] |= (@as(u64, 1) << @as(u6, @intCast(ed.row & 63)));
                    }
                } else if (!ed.old_subsumed and cur_sub) {
                    const w = ed.row >> 6;
                    if (w < rel.subsumed_bits.items.len) {
                        rel.subsumed_bits.items[w] &= ~(@as(u64, 1) << @as(u6, @intCast(ed.row & 63)));
                    }
                }
            }

            // 5. Unwind occurrence index head updates in strict O(delta).
            var oi = cp.occ_edits.items.len;
            while (oi > 0) {
                oi -= 1;
                const oed = cp.occ_edits.items[oi];
                const rel = &self.tables.items[oed.table_idx];
                if (oed.val < rel.occ_head.items.len) {
                    rel.occ_head.items[oed.val] = oed.old_head;
                }
            }

            // 6. Restore exact table counters, cursors, epochs, and invalidate trie_cache.
            for (cp.table_hdrs, 0..) |th, tid| {
                const rel = &self.tables.items[tid];
                rel.live_rows = th.live_rows;
                rel.subsumed_rows = th.subsumed_rows;
                rel.rebuild_cursor = th.rebuild_cursor;
                if (th.epoch_offsets_len <= rel.epoch_offsets.items.len) {
                    rel.epoch_offsets.shrinkRetainingCapacity(th.epoch_offsets_len);
                }
                if (th.occ_pool_len <= rel.occ_pool.items.len) {
                    rel.occ_pool.shrinkRetainingCapacity(th.occ_pool_len);
                }
                rel.occ_indexed_rows = th.occ_indexed_rows;
                // Only bump version (invalidating cached tries) if this table was actually mutated!
                if (rel.version != th.version or rel.num_rows != th.num_rows) {
                    rel.version +|= 1;
                }
            }
            self.epoch = cp.epoch;

            // 7. Unwind proof forest edges & row origin arrays if proofs are active.
            if (self.proof_forest) |pf| {
                if (cp.proof_cp) |pcp| pf.rollback(pcp);
                for (cp.table_hdrs, 0..) |th, tid| {
                    if (pf.getRegistered(TableId.fromIndex(tid))) |rt| {
                        if (th.num_rows < rt.row_origins.items.len) {
                            rt.row_origins.shrinkRetainingCapacity(th.num_rows);
                        }
                    }
                }
            }

            if (st.stack.items.len == 0) {
                st.deinit(self.allocator);
                self.allocator.destroy(st);
                self.undo_state = null;
                self.uf.no_compress = false;
                break;
            }
        }
    }

    // ------------------------------------------------------------------------
    // G21: Opt-In Rule-Indexed Relational Congruence & EGPRF02 Proof Export
    // ------------------------------------------------------------------------

    /// Enables opt-in rule-indexed congruence & `EGPRF02` proof tracking on this `Database`.
    pub inline fn proofsEnabled(self: *const Database) bool {
        return self.proof_forest != null;
    }

    pub fn enableProofs(self: *Database) Allocator.Error!void {
        if (self.proof_forest != null) return;
        const pf = try self.allocator.create(RelProofForest);
        pf.* = RelProofForest.init(self.allocator);
        self.proof_forest = pf;
    }

    /// Registers a constructor term table so its rows record pre-canonicalization origin
    /// terms and emit verifiable congruence steps into `EGPRF02` certificates.
    pub fn registerProofTermTable(self: *Database, spec: ProofTermTableSpec) Allocator.Error!void {
        try self.enableProofs();
        try self.proof_forest.?.registerTermTable(self, spec);
    }

    /// Unions `a` and `b` with an explicit rule justification label for proof export.
    pub fn unionWithRule(self: *Database, a: Value, b: Value, rule_name: []const u8) Allocator.Error!bool {
        if (self.proof_forest) |pf| {
            if (self.uf.find(a) != self.uf.find(b)) {
                try pf.recordRuleEdge(a, b, rule_name);
            }
        }
        return self.uf.union_(self.allocator, a, b);
    }

    /// Unions `a` and `b` justified by an `EGPRF02` AC flattening/permutation step.
    pub fn unionAcCanon(self: *Database, a: Value, b: Value, ac_op: u16, identity_val: ?Value) Allocator.Error!bool {
        if (self.proof_forest) |pf| {
            if (self.uf.find(a) != self.uf.find(b)) {
                try pf.recordAcCanonEdge(a, b, ac_op, identity_val);
            }
        }
        return self.uf.union_(self.allocator, a, b);
    }

    /// Exports a congruence-compressed `EGPRF02` proof certificate proving `lhs == rhs`,
    /// independently verifiable by the < 250-line zero-trust `proof_verifier.verifyCert`!
    pub fn exportProofCert(
        self: *const Database,
        allocator: Allocator,
        lhs: Value,
        rhs: Value,
    ) @import("proof_cert.zig").CertError!@import("proof_cert.zig").DagProofCert {
        const pf = self.proof_forest orelse return error.ExplanationsDisabled;
        if (self.find(lhs) != self.find(rhs)) return error.NotEquivalent;
        return pf.exportProofCert(allocator, lhs, rhs);
    }

    pub fn deleteRowChecked(self: *Database, table: TableId, row: RowId) Allocator.Error!bool {
        return self.tables.items[table.index()].deleteRowWithUndo(self.allocator, row, table, self.undo_state);
    }

    pub fn deleteKeyChecked(self: *Database, table: TableId, raw_keys: []const Value) Allocator.Error!bool {
        const rel = &self.tables.items[table.index()];
        var keys: [max_arity]Value = undefined;
        const eq_mask = rel.spec.eq_sort_mask;
        for (0..rel.spec.n_keys) |c| {
            var v = raw_keys[c];
            if (((eq_mask >> @as(u4, @intCast(c))) & 1) != 0) v = self.uf.findMut(v);
            keys[c] = v;
        }
        const row = rel.lookupKey(keys[0..rel.spec.n_keys]) orelse return false;
        return rel.deleteRowWithUndo(self.allocator, row, table, self.undo_state);
    }

    pub fn deleteRow(self: *Database, table: TableId, row: RowId) bool {
        return self.deleteRowChecked(table, row) catch false;
    }

    pub fn deleteKey(self: *Database, table: TableId, raw_keys: []const Value) bool {
        return self.deleteKeyChecked(table, raw_keys) catch false;
    }

    pub fn subsumeRow(self: *Database, table: TableId, row: RowId) Allocator.Error!bool {
        return self.tables.items[table.index()].subsumeRowWithUndo(self.allocator, row, table, self.undo_state);
    }

    pub fn subsumeKey(self: *Database, table: TableId, raw_keys: []const Value) Allocator.Error!bool {
        const rel = &self.tables.items[table.index()];
        var keys: [max_arity]Value = undefined;
        const eq_mask = rel.spec.eq_sort_mask;
        for (0..rel.spec.n_keys) |c| {
            var v = raw_keys[c];
            if (((eq_mask >> @as(u4, @intCast(c))) & 1) != 0) v = self.uf.findMut(v);
            keys[c] = v;
        }
        const row = rel.lookupKey(keys[0..rel.spec.n_keys]) orelse return false;
        return rel.subsumeRowWithUndo(self.allocator, row, table, self.undo_state);
    }

    /// Compacts deleted tombstone rows in-place across all tables in the database
    /// (skipped while a checkpoint scope is active so pre-checkpoint RowIds stay immutable).
    pub fn compactAll(self: *Database) void {
        if (self.undo_state != null) return;
        for (self.tables.items) |*t| {
            t.compact();
        }
    }

    pub fn addTable(self: *Database, spec: RelationSpec) Allocator.Error!TableId {
        const id = TableId.fromIndex(self.tables.items.len);
        var rel = try Relation.init(self.allocator, spec);
        errdefer rel.deinit(self.allocator);
        // Align new table's epoch_offsets with current db.epoch.
        while (rel.epoch_offsets.items.len <= self.epoch) {
            try rel.epoch_offsets.append(self.allocator, 0);
        }
        try self.tables.append(self.allocator, rel);
        return id;
    }

    pub inline fn getTable(self: *const Database, id: TableId) *const Relation {
        return &self.tables.items[id.index()];
    }

    pub inline fn getTableMut(self: *Database, id: TableId) *Relation {
        return &self.tables.items[id.index()];
    }

    pub fn makeId(self: *Database) Allocator.Error!Value {
        return self.uf.makeSet(self.allocator);
    }

    pub inline fn find(self: *const Database, v: Value) Value {
        return self.uf.find(v);
    }

    pub inline fn findMut(self: *Database, v: Value) Value {
        return self.uf.findMut(v);
    }

    pub fn union_(self: *Database, a: Value, b: Value) Allocator.Error!bool {
        if (self.proof_forest) |pf| {
            if (self.uf.find(a) != self.uf.find(b)) {
                try pf.recordExternalEdge(a, b);
            }
        }
        return self.uf.union_(self.allocator, a, b);
    }

    pub fn insert(self: *Database, table: TableId, row: []const Value) Allocator.Error!bool {
        const hooks: ?Relation.MutHooks = if (self.undo_state != null or self.proof_forest != null) .{
            .table_id = table,
            .undo = self.undo_state,
            .proof = self.proof_forest,
        } else null;
        return self.tables.items[table.index()].insertWithHooks(self.allocator, row, &self.uf, hooks);
    }

    pub fn lookup(self: *const Database, table: TableId, keys: []const Value) ?RowId {
        return self.tables.items[table.index()].lookupKey(keys);
    }

    /// Runs fixpoint congruence closure across all tables until no more merges
    /// or canonicalizations occur. Returns `true` if any table changed.
    pub fn rebuild(self: *Database) Allocator.Error!bool {
        var any_changed = false;
        while (true) {
            var round_changed = false;
            for (self.tables.items, 0..) |*t, ti| {
                const hooks: ?Relation.MutHooks = if (self.undo_state != null or self.proof_forest != null) .{
                    .table_id = TableId.fromIndex(ti),
                    .undo = self.undo_state,
                    .proof = self.proof_forest,
                } else null;
                if (try t.rebuildWithHooks(self.allocator, &self.uf, &self.scratch_dirty_rows, hooks)) {
                    round_changed = true;
                    any_changed = true;
                }
            }
            if (!round_changed) break;
        }
        return any_changed;
    }

    pub fn advanceEpoch(self: *Database) Allocator.Error!void {
        self.epoch += 1;
        for (self.tables.items) |*t| {
            try t.recordEpochBoundary(self.allocator);
        }
    }

    /// Executes a conjunctive `Query` via Worst-Case Optimal Free-Join (WCOJ),
    /// invoking `callback(ctx, bindings)` for every satisfying variable assignment.
    ///
    /// Automatically computes an AGM-guided variable ordering, builds compact
    /// radix-sorted `PackedTrie`s inside the reusable `query_arena`, uses direct
    /// O(1) functional key probes where applicable, and intersects sorted slices
    /// from the smallest active bucket at every variable depth!
    pub fn queryFreeJoin(
        self: *Database,
        q: Query,
        ctx: anytype,
        comptime callback: fn (@TypeOf(ctx), []const Value) Allocator.Error!void,
    ) Allocator.Error!void {
        _ = self.query_arena.reset(.retain_capacity);
        try self.queryFreeJoinWithArena(self.query_arena.allocator(), q, ctx, callback, null);
    }

    /// Executes a conjunctive `Query` via multi-threaded partitioned Worst-Case
    /// Optimal Free-Join across `num_threads` workers (spawning zero threads when
    /// `num_threads <= 1`). Emits results in **exact deterministic ascending order**
    /// identical to single-threaded `queryFreeJoin`.
    pub fn queryFreeJoinParallel(
        self: *Database,
        q: Query,
        num_threads: usize,
        ctx: anytype,
        comptime callback: fn (@TypeOf(ctx), []const Value) Allocator.Error!void,
    ) !void {
        _ = self.query_arena.reset(.retain_capacity);
        if (num_threads <= 1) {
            try self.queryFreeJoinWithArena(self.query_arena.allocator(), q, ctx, callback, null);
            return;
        }
        const pool = try ParallelPool.init(self.allocator, num_threads);
        defer pool.deinit();
        try self.queryFreeJoinWithArena(self.query_arena.allocator(), q, ctx, callback, pool);
    }

    const AtomPlan = struct {
        trie: PackedTrie = .{ .depth = 0, .is_empty = true },
        level_var_rank: [max_arity]u8 = [_]u8{255} ** max_arity,
        depth_to_level: [max_vars]u8 = [_]u8{255} ** max_vars,
        use_key_probe: bool = false,
        probe_trigger_depth: u8 = 255,
        atom_idx: usize = 0,
    };

    const PreparedFreeJoin = struct {
        plans: []const AtomPlan,
        var_order: [max_vars]u8,
        num_vars: usize,
        max_var_idx: usize,
        atoms_at_depth: [max_vars]std.ArrayList(u16),
        probes_at_depth: [max_vars]std.ArrayList(u16),
        filters_at_depth: [max_vars]std.ArrayList(Filter),
        neg_at_depth: [max_vars]std.ArrayList(u16),
    };

    fn prepareFreeJoin(self: *Database, arena: Allocator, q: Query) Allocator.Error!?PreparedFreeJoin {
        const n_atoms = q.atoms.len;
        if (n_atoms == 0) return null;

        // 1-2. Sub-microsecond Adaptive Cardinality & Selectivity-Guided WCOJ Variable Ordering (G18)!
        const plan_summary = fj.planQueryOrder(self, q);
        if (plan_summary.short_circuited) return null;
        const num_vars = plan_summary.num_vars;
        const max_var_idx = plan_summary.max_var_idx;
        const var_order = plan_summary.var_order;
        const var_rank = plan_summary.var_rank;

        const AtomMeta = struct {
            ai: usize,
            const_cols: [max_arity]u8 = undefined,
            const_vals: [max_arity]Value = undefined,
            n_const: usize = 0,
            same_pairs: [max_arity][2]u8 = undefined,
            n_same: usize = 0,
            atom_vars: [max_arity]struct { col: u8, v: u8, rank: u8 } = undefined,
            n_av: usize = 0,
            first_rank: u8 = 255,
            live_rows: usize = 0,
        };
        const metas = try arena.alloc(AtomMeta, n_atoms);
        for (q.atoms, 0..) |atom, ai| {
            const rel = self.getTable(atom.table);
            var m = AtomMeta{ .ai = ai, .live_rows = rel.live_rows };
            var first_col_for_var: [max_vars]u8 = [_]u8{255} ** max_vars;
            for (atom.terms, 0..) |t, col_idx| {
                const c: u8 = @intCast(col_idx);
                switch (t) {
                    .constant => |cv| {
                        m.const_cols[m.n_const] = c;
                        m.const_vals[m.n_const] = cv;
                        m.n_const += 1;
                    },
                    .variable => |v| {
                        if (first_col_for_var[v] != 255) {
                            m.same_pairs[m.n_same] = .{ first_col_for_var[v], c };
                            m.n_same += 1;
                        } else {
                            first_col_for_var[v] = c;
                            m.atom_vars[m.n_av] = .{ .col = c, .v = v, .rank = var_rank[v] };
                            m.n_av += 1;
                        }
                    },
                }
            }
            for (1..m.n_av) |i| {
                const key = m.atom_vars[i];
                var j = i;
                while (j > 0 and m.atom_vars[j - 1].rank > key.rank) : (j -= 1) {
                    m.atom_vars[j] = m.atom_vars[j - 1];
                }
                m.atom_vars[j] = key;
            }
            if (m.n_av > 0) m.first_rank = m.atom_vars[0].rank;
            metas[ai] = m;
        }

        // Order atom trie construction by ascending leading variable rank (with constant-filtered
        // & smaller tables first) so selective driver atoms propagate Yannakakis semi-join
        // domain filters to downstream large tables before sorting them!
        const build_order = try arena.alloc(usize, n_atoms);
        for (0..n_atoms) |i| build_order[i] = i;
        for (1..n_atoms) |i| {
            const cur = build_order[i];
            var j = i;
            while (j > 0) : (j -= 1) {
                const prev = build_order[j - 1];
                const a = metas[cur];
                const b = metas[prev];
                const cur_better = if (a.first_rank != b.first_rank)
                    a.first_rank < b.first_rank
                else if ((a.n_const > 0) != (b.n_const > 0))
                    a.n_const > 0
                else
                    a.live_rows < b.live_rows;
                if (!cur_better) break;
                build_order[j] = prev;
            }
            build_order[j] = cur;
        }

        // Exact small semi-join domains (<= 256 sorted distinct Values) propagated across atoms.
        var var_domains: [max_vars]?[]const Value = .{null} ** max_vars;
        const semi_join_max_domain: usize = 256;

        var bound_by_tries: [max_vars]bool = .{false} ** max_vars;
        var has_key_probe = false;
        const plans = try arena.alloc(AtomPlan, n_atoms);
        for (build_order, 0..) |ai, build_pos| {
            const atom = q.atoms[ai];
            const m = metas[ai];
            const rel = self.getTable(atom.table);
            var plan = AtomPlan{ .atom_idx = ai };

            const resolved_range = rel.resolveEpochRange(atom.epoch_filter);
            const is_full_table = (resolved_range.start == 0 and resolved_range.end == rel.num_rows);
            // Keep WCOJ intermediate cyclic trie intersections intact; only use O(1) key-probe
            // on at most one un-filtered set-relation atom at the final join depth.
            const can_probe = blk: {
                if (has_key_probe or build_pos == 0 or m.n_const > 0) break :blk false;
                if (!is_full_table) break :blk false;
                if (rel.spec.n_keys != rel.spec.arity) break :blk false;
                if (m.n_av == 0 or n_atoms < 2) break :blk false;
                if (m.atom_vars[m.n_av - 1].rank + 1 < num_vars) break :blk false;
                for (0..m.n_av) |k| {
                    if (!bound_by_tries[m.atom_vars[k].v]) break :blk false;
                }
                break :blk true;
            };

            if (can_probe) {
                has_key_probe = true;
                plan.use_key_probe = true;
                plan.probe_trigger_depth = m.atom_vars[m.n_av - 1].rank;
                plans[ai] = plan;
                continue;
            }

            var proj_cols: [max_arity]u8 = undefined;
            for (0..m.n_av) |k| {
                proj_cols[k] = m.atom_vars[k].col;
                plan.level_var_rank[k] = m.atom_vars[k].rank;
                plan.depth_to_level[m.atom_vars[k].rank] = @intCast(k);
            }

            // Yannakakis Semi-Join Reduction: if the leading variable already has a small
            // exact domain (<= 256) and this table is significantly larger, build a tiny
            // semi-join filtered trie directly (or O(1) key-probe functional tables) instead
            // of sorting tens of thousands of irrelevant rows!
            const lead_dom: ?[]const Value = if (m.n_av > 0) var_domains[m.atom_vars[0].v] else null;
            const span_len = if (resolved_range.end > resolved_range.start) resolved_range.end - resolved_range.start else 0;
            const use_semi_join = if (lead_dom) |ld| (ld.len <= semi_join_max_domain and span_len >= @max(ld.len * 4, 256)) else false;

            if (use_semi_join) {
                plan.trie = try buildPackedTrieSemiJoin(
                    arena,
                    rel,
                    proj_cols[0..m.n_av],
                    m.const_cols[0..m.n_const],
                    m.const_vals[0..m.n_const],
                    m.same_pairs[0..m.n_same],
                    atom.epoch_filter,
                    lead_dom.?,
                );
            } else {
                const cache_eligible = (resolved_range.start == 0 and span_len >= 64);
                const maybe_key = if (cache_eligible)
                    semi_naive.TrieCacheKey.make(
                        @intFromEnum(atom.table),
                        rel.version,
                        resolved_range.start,
                        resolved_range.end,
                        proj_cols[0..m.n_av],
                        m.const_cols[0..m.n_const],
                        m.const_vals[0..m.n_const],
                        m.same_pairs[0..m.n_same],
                    )
                else
                    null;

                if (maybe_key) |ck| {
                    if (self.trie_cache.get(ck)) |cached_trie| {
                        plan.trie = cached_trie;
                    } else {
                        const built = try buildPackedTrie(
                            self.trie_cache.allocator(),
                            rel,
                            proj_cols[0..m.n_av],
                            m.const_cols[0..m.n_const],
                            m.const_vals[0..m.n_const],
                            m.same_pairs[0..m.n_same],
                            atom.epoch_filter,
                        );
                        try self.trie_cache.put(self.allocator, ck, built);
                        plan.trie = built;
                    }
                } else {
                    plan.trie = try buildPackedTrie(
                        arena,
                        rel,
                        proj_cols[0..m.n_av],
                        m.const_cols[0..m.n_const],
                        m.const_vals[0..m.n_const],
                        m.same_pairs[0..m.n_same],
                        atom.epoch_filter,
                    );
                }
            }

            if (plan.trie.is_empty) return null;
            plans[ai] = plan;
            for (0..m.n_av) |k| bound_by_tries[m.atom_vars[k].v] = true;

            // Propagate exact small domains (<= 256 distinct values) to downstream atoms!
            if (m.n_av > 0 and plan.trie.keys[0].len <= semi_join_max_domain) {
                for (0..m.n_av) |lvl| {
                    const raw_keys = plan.trie.keys[lvl];
                    if (raw_keys.len == 0 or raw_keys.len > semi_join_max_domain) continue;
                    const v = m.atom_vars[lvl].v;
                    // Build sorted deduplicated projection for level lvl.
                    const dom_slice: []const Value = if (lvl == 0) raw_keys else blk: {
                        const tmp = try arena.dupe(Value, raw_keys);
                        std.mem.sort(Value, tmp, {}, std.sort.asc(Value));
                        var w_idx: usize = 0;
                        for (tmp) |val| {
                            if (w_idx == 0 or tmp[w_idx - 1] != val) {
                                tmp[w_idx] = val;
                                w_idx += 1;
                            }
                        }
                        break :blk tmp[0..w_idx];
                    };
                    if (var_domains[v]) |prev_dom| {
                        var inter: std.ArrayList(Value) = .empty;
                        var pi: usize = 0;
                        var di: usize = 0;
                        while (pi < prev_dom.len and di < dom_slice.len) {
                            if (prev_dom[pi] == dom_slice[di]) {
                                try inter.append(arena, prev_dom[pi]);
                                pi += 1;
                                di += 1;
                            } else if (prev_dom[pi] < dom_slice[di]) {
                                pi += 1;
                            } else {
                                di += 1;
                            }
                        }
                        if (inter.items.len == 0) return null;
                        var_domains[v] = inter.items;
                    } else {
                        var_domains[v] = dom_slice;
                    }
                }
            }
        }

        // Precompute which filters activate at each join depth `d` (as soon as both vars are bound!).
        var filters_at_depth: [max_vars]std.ArrayList(Filter) = [_]std.ArrayList(Filter){.empty} ** max_vars;
        for (q.filters) |f| {
            const d = @max(var_rank[f.lhs_var], var_rank[f.rhs_var]);
            if (d < num_vars) {
                try filters_at_depth[d].append(arena, f);
            }
        }

        // Precompute which negated anti-join atoms (`not_in`) activate at each join depth `d`!
        // Ground-only negated atoms (0 variables) are checked immediately up front in O(1).
        var neg_at_depth: [max_vars]std.ArrayList(u16) = [_]std.ArrayList(u16){.empty} ** max_vars;
        for (q.not_in, 0..) |neg, ni| {
            var max_d: usize = 0;
            var has_var = false;
            for (neg.terms) |t| {
                switch (t) {
                    .variable => |v| {
                        has_var = true;
                        const rk = var_rank[v];
                        if (rk > max_d) max_d = rk;
                    },
                    .constant => {},
                }
            }
            if (!has_var) {
                var ground_b: [max_vars]Value = [_]Value{0} ** max_vars;
                if (negatedAtomMatched(self, neg, &ground_b)) return null;
            } else if (max_d < num_vars) {
                try neg_at_depth[max_d].append(arena, @intCast(ni));
            }
        }

        // Precompute which trie atoms participate at each join depth `d`.
        var atoms_at_depth: [max_vars]std.ArrayList(u16) = [_]std.ArrayList(u16){.empty} ** max_vars;
        var probes_at_depth: [max_vars]std.ArrayList(u16) = [_]std.ArrayList(u16){.empty} ** max_vars;
        for (plans, 0..) |plan, ai| {
            if (plan.use_key_probe) {
                try probes_at_depth[plan.probe_trigger_depth].append(arena, @intCast(ai));
            } else {
                for (0..plan.trie.depth) |lv| {
                    try atoms_at_depth[plan.level_var_rank[lv]].append(arena, @intCast(ai));
                }
            }
        }

        return .{
            .plans = plans,
            .var_order = var_order,
            .num_vars = num_vars,
            .max_var_idx = max_var_idx,
            .atoms_at_depth = atoms_at_depth,
            .probes_at_depth = probes_at_depth,
            .filters_at_depth = filters_at_depth,
            .neg_at_depth = neg_at_depth,
        };
    }

    fn queryFreeJoinWithArena(
        self: *Database,
        arena: Allocator,
        q: Query,
        ctx: anytype,
        comptime callback: fn (@TypeOf(ctx), []const Value) Allocator.Error!void,
        pool: ?*ParallelPool,
    ) Allocator.Error!void {
        const prep = (try self.prepareFreeJoin(arena, q)) orelse return;
        const plans = prep.plans;
        const var_order = prep.var_order;
        const num_vars = prep.num_vars;
        const max_var_idx = prep.max_var_idx;
        const atoms_at_depth = prep.atoms_at_depth;
        const probes_at_depth = prep.probes_at_depth;
        const filters_at_depth = prep.filters_at_depth;
        const neg_at_depth = prep.neg_at_depth;
        const n_atoms = q.atoms.len;

        // 4. Execute Worst-Case Optimal Free-Join recursion with stack-resident cursors!
        var bindings: [max_vars]Value = [_]Value{0} ** max_vars;
        const cursors = try arena.alloc(u32, n_atoms);
        @memset(cursors, 0);

        const Executor = struct {
            db: *const Database,
            q: Query,
            plans: []const AtomPlan,
            var_order: *const [max_vars]u8,
            num_vars: usize,
            max_var_idx: usize,
            atoms_at_depth: *const [max_vars]std.ArrayList(u16),
            probes_at_depth: *const [max_vars]std.ArrayList(u16),
            filters_at_depth: *const [max_vars]std.ArrayList(Filter),
            neg_at_depth: *const [max_vars]std.ArrayList(u16),
            bindings: *[max_vars]Value,
            cursors: []u32,
            ctx: @TypeOf(ctx),

            inline fn checkFiltersAndProbes(ex: *const @This(), depth: usize) bool {
                for (ex.filters_at_depth[depth].items) |f| {
                    const a = ex.bindings[f.lhs_var];
                    const b = ex.bindings[f.rhs_var];
                    const pass = switch (f.op) {
                        .eq => a == b,
                        .neq => a != b,
                        .lt => a < b,
                        .le => a <= b,
                    };
                    if (!pass) return false;
                }
                for (ex.probes_at_depth[depth].items) |ai| {
                    const atom = ex.q.atoms[ai];
                    const rel = ex.db.getTable(atom.table);
                    var key_buf: [max_arity]Value = undefined;
                    for (atom.terms, 0..) |t, ci| {
                        key_buf[ci] = switch (t) {
                            .variable => |v| ex.bindings[v],
                            .constant => |cv| cv,
                        };
                    }
                    if (rel.lookupActiveKey(key_buf[0..rel.spec.n_keys]) == null) return false;
                }
                for (ex.neg_at_depth[depth].items) |ni| {
                    if (negatedAtomMatched(ex.db, ex.q.not_in[ni], ex.bindings)) return false;
                }
                return true;
            }

            fn run(ex: *@This(), depth: usize) Allocator.Error!void {
                if (depth == ex.num_vars) {
                    try callback(ex.ctx, ex.bindings[0..ex.max_var_idx]);
                    return;
                }

                const v = ex.var_order[depth];
                const part = ex.atoms_at_depth[depth].items;
                std.debug.assert(part.len > 0);

                // Single-atom fast path (zero intersection overhead!).
                if (part.len == 1) {
                    const ai = part[0];
                    const plan = &ex.plans[ai];
                    const lv = plan.depth_to_level[depth];
                    const parent_bucket = ex.cursors[ai];
                    const lo = plan.trie.offsets[lv][parent_bucket];
                    const hi = plan.trie.offsets[lv][parent_bucket + 1];
                    const keys = plan.trie.keys[lv][lo..hi];

                    for (keys, lo..) |k, child_bucket| {
                        ex.bindings[v] = k;
                        if (!ex.checkFiltersAndProbes(depth)) continue;
                        ex.cursors[ai] = @intCast(child_bucket);
                        try ex.run(depth + 1);
                    }
                    ex.cursors[ai] = parent_bucket;
                    return;
                }

                // 2-way merge fast path when two sorted slices have comparable lengths!
                if (part.len == 2) {
                    const a0 = part[0];
                    const a1 = part[1];
                    const p0 = &ex.plans[a0];
                    const p1 = &ex.plans[a1];
                    const lv0 = p0.depth_to_level[depth];
                    const lv1 = p1.depth_to_level[depth];
                    const pb0 = ex.cursors[a0];
                    const pb1 = ex.cursors[a1];
                    const lo0 = p0.trie.offsets[lv0][pb0];
                    const hi0 = p0.trie.offsets[lv0][pb0 + 1];
                    const lo1 = p1.trie.offsets[lv1][pb1];
                    const hi1 = p1.trie.offsets[lv1][pb1 + 1];
                    const k0 = p0.trie.keys[lv0][lo0..hi0];
                    const k1 = p1.trie.keys[lv1][lo1..hi1];

                    if (k0.len == 0 or k1.len == 0) return;

                    // ARM64 NEON @Vector(4, u32) SIMD 4x4 block merge / galloping intersection!
                    var hits: [128]fj.PairMatch = undefined;
                    var p0_pos: usize = 0;
                    var p1_pos: usize = 0;
                    while (true) {
                        const n_hits = fj.intersectPairSimd(k0, k1, &hits, &p0_pos, &p1_pos);
                        if (n_hits == 0) break;
                        for (hits[0..n_hits]) |hm| {
                            ex.bindings[v] = hm.val;
                            if (ex.checkFiltersAndProbes(depth)) {
                                ex.cursors[a0] = @intCast(lo0 + hm.idx0);
                                ex.cursors[a1] = @intCast(lo1 + hm.idx1);
                                try ex.run(depth + 1);
                            }
                        }
                    }
                    ex.cursors[a0] = pb0;
                    ex.cursors[a1] = pb1;
                    return;
                }

                // General WCOJ k-way intersection: pick atom with SMALLEST active key bucket!
                var saved_cursors: [max_arity]u32 = undefined;
                var lo_arr: [max_arity]u32 = undefined;
                var hi_arr: [max_arity]u32 = undefined;
                var driver_idx: usize = 0;
                var min_len: u32 = std.math.maxInt(u32);

                for (part, 0..) |ai, idx| {
                    const plan = &ex.plans[ai];
                    const lv = plan.depth_to_level[depth];
                    const pb = ex.cursors[ai];
                    saved_cursors[idx] = pb;
                    const lo = plan.trie.offsets[lv][pb];
                    const hi = plan.trie.offsets[lv][pb + 1];
                    lo_arr[idx] = lo;
                    hi_arr[idx] = hi;
                    const span = hi - lo;
                    if (span == 0) return;
                    if (span < min_len) {
                        min_len = span;
                        driver_idx = idx;
                    }
                }

                // Find second-smallest bucket for SIMD 2-way seed intersection, then gallop-probe remaining atoms!
                var second_idx: usize = if (driver_idx == 0) 1 else 0;
                var second_len: u32 = std.math.maxInt(u32);
                for (0..part.len) |idx| {
                    if (idx == driver_idx) continue;
                    const sp = hi_arr[idx] - lo_arr[idx];
                    if (sp < second_len) {
                        second_len = sp;
                        second_idx = idx;
                    }
                }
                const a0 = part[driver_idx];
                const a1 = part[second_idx];
                const k0 = ex.plans[a0].trie.keys[ex.plans[a0].depth_to_level[depth]][lo_arr[driver_idx]..hi_arr[driver_idx]];
                const k1 = ex.plans[a1].trie.keys[ex.plans[a1].depth_to_level[depth]][lo_arr[second_idx]..hi_arr[second_idx]];

                var hits: [128]fj.PairMatch = undefined;
                var pos0: usize = 0;
                var pos1: usize = 0;
                var probe_pos: [max_arity]usize = .{0} ** max_arity;
                while (true) {
                    const n_hits = fj.intersectPairSimd(k0, k1, &hits, &pos0, &pos1);
                    if (n_hits == 0) break;
                    for (hits[0..n_hits]) |hm| {
                        var matched_all = true;
                        ex.cursors[a0] = @intCast(lo_arr[driver_idx] + hm.idx0);
                        ex.cursors[a1] = @intCast(lo_arr[second_idx] + hm.idx1);
                        for (part, 0..) |ai, idx| {
                            if (idx == driver_idx or idx == second_idx) continue;
                            const plan = &ex.plans[ai];
                            const lv = plan.depth_to_level[depth];
                            const slice = plan.trie.keys[lv][lo_arr[idx]..hi_arr[idx]];
                            if (fj.gallopFindFromSimd(slice, hm.val, &probe_pos[idx])) |pos| {
                                ex.cursors[ai] = @intCast(lo_arr[idx] + pos);
                            } else {
                                matched_all = false;
                                break;
                            }
                        }
                        if (matched_all) {
                            ex.bindings[v] = hm.val;
                            if (ex.checkFiltersAndProbes(depth)) {
                                try ex.run(depth + 1);
                            }
                        }
                    }
                }

                for (part, 0..) |ai, idx| {
                    ex.cursors[ai] = saved_cursors[idx];
                }
            }
        };

        // Parallel partitioned depth-0 FreeJoin when pool is active and root keys warrant parallelism.
        if (pool) |p| {
            if (p.num_workers > 1 and num_vars > 0) {
                const part0 = atoms_at_depth[0].items;
                var drv_idx: usize = 0;
                var min_span: u32 = std.math.maxInt(u32);
                var lo0_arr: [max_arity]u32 = undefined;
                var hi0_arr: [max_arity]u32 = undefined;

                for (part0, 0..) |ai, idx| {
                    const pl = &plans[ai];
                    const lv = pl.depth_to_level[0];
                    const lo = pl.trie.offsets[lv][0];
                    const hi = pl.trie.offsets[lv][1];
                    lo0_arr[idx] = lo;
                    hi0_arr[idx] = hi;
                    const sp = hi - lo;
                    if (sp == 0) return;
                    if (sp < min_span) {
                        min_span = sp;
                        drv_idx = idx;
                    }
                }

                var total_leaf_est: usize = 0;
                for (plans) |pl| {
                    if (!pl.use_key_probe and pl.trie.depth > 0) {
                        total_leaf_est += pl.trie.keys[pl.trie.depth - 1].len;
                    }
                }
                const min_work: usize = if (n_atoms >= 3) 4096 else 24_576;
                if (min_span >= 32 and total_leaf_est >= min_work) {
                    const drv_ai = part0[drv_idx];
                    const drv_plan = &plans[drv_ai];
                    const drv_lv = drv_plan.depth_to_level[0];
                    const drv_lo = lo0_arr[drv_idx];
                    const drv_keys = drv_plan.trie.keys[drv_lv][drv_lo..hi0_arr[drv_idx]];

                    const num_chunks: usize = @min(drv_keys.len, p.num_workers * 2);
                    const ChunkOut = struct {
                        rows: std.ArrayList(Value) = .empty,
                        err: ?Allocator.Error = null,
                    };
                    const chunk_outs = try self.allocator.alloc(ChunkOut, num_chunks);
                    for (chunk_outs) |*co| co.* = .{};
                    defer {
                        for (chunk_outs) |*co| co.rows.deinit(self.allocator);
                        self.allocator.free(chunk_outs);
                    }

                    const CollectCtx = struct {
                        alloc: Allocator,
                        out: *std.ArrayList(Value),
                    };
                    const collectCb = struct {
                        fn cb(cc: *CollectCtx, b: []const Value) Allocator.Error!void {
                            try cc.out.appendSlice(cc.alloc, b);
                        }
                    }.cb;

                    const ParExec = struct {
                        db: *const Database,
                        q: Query,
                        plans: []const AtomPlan,
                        var_order: *const [max_vars]u8,
                        num_vars: usize,
                        max_var_idx: usize,
                        atoms_at_depth: *const [max_vars]std.ArrayList(u16),
                        probes_at_depth: *const [max_vars]std.ArrayList(u16),
                        filters_at_depth: *const [max_vars]std.ArrayList(Filter),
                        neg_at_depth: *const [max_vars]std.ArrayList(u16),
                        part0: []const u16,
                        drv_idx: usize,
                        drv_ai: u16,
                        drv_lo: u32,
                        drv_keys: []const Value,
                        lo0_arr: [max_arity]u32,
                        hi0_arr: [max_arity]u32,
                        n_atoms: usize,
                        num_chunks: usize,
                        chunk_outs: []ChunkOut,
                        next_chunk: std.atomic.Value(usize),

                        fn worker(raw_ctx: *anyopaque, _: usize, _: usize) void {
                            const pe: *@This() = @ptrCast(@alignCast(raw_ctx));
                            var local_bindings: [max_vars]Value = [_]Value{0} ** max_vars;
                            var local_cursors_buf: [max_arity]u32 = [_]u32{0} ** max_arity;
                            const local_cursors = local_cursors_buf[0..pe.n_atoms];
                            const v0 = pe.var_order[0];

                            const LocalSubExec = struct {
                                db: *const Database,
                                q: Query,
                                plans: []const AtomPlan,
                                var_order: *const [max_vars]u8,
                                num_vars: usize,
                                max_var_idx: usize,
                                atoms_at_depth: *const [max_vars]std.ArrayList(u16),
                                probes_at_depth: *const [max_vars]std.ArrayList(u16),
                                filters_at_depth: *const [max_vars]std.ArrayList(Filter),
                                neg_at_depth: *const [max_vars]std.ArrayList(u16),
                                bindings: *[max_vars]Value,
                                cursors: []u32,
                                ctx: *CollectCtx,

                                inline fn checkFiltersAndProbes(ex: *const @This(), depth: usize) bool {
                                    for (ex.filters_at_depth[depth].items) |f| {
                                        const a = ex.bindings[f.lhs_var];
                                        const b = ex.bindings[f.rhs_var];
                                        const pass = switch (f.op) {
                                            .eq => a == b,
                                            .neq => a != b,
                                            .lt => a < b,
                                            .le => a <= b,
                                        };
                                        if (!pass) return false;
                                    }
                                    for (ex.probes_at_depth[depth].items) |ai| {
                                        const atom = ex.q.atoms[ai];
                                        const rel = ex.db.getTable(atom.table);
                                        var key_buf: [max_arity]Value = undefined;
                                        for (atom.terms, 0..) |t, ci| {
                                            key_buf[ci] = switch (t) {
                                                .variable => |v| ex.bindings[v],
                                                .constant => |cv| cv,
                                            };
                                        }
                                        if (rel.lookupActiveKey(key_buf[0..rel.spec.n_keys]) == null) return false;
                                    }
                                    for (ex.neg_at_depth[depth].items) |ni| {
                                        if (negatedAtomMatched(ex.db, ex.q.not_in[ni], ex.bindings)) return false;
                                    }
                                    return true;
                                }

                                fn run(ex: *@This(), depth: usize) Allocator.Error!void {
                                    if (depth == ex.num_vars) {
                                        try collectCb(ex.ctx, ex.bindings[0..ex.max_var_idx]);
                                        return;
                                    }
                                    const v = ex.var_order[depth];
                                    const part = ex.atoms_at_depth[depth].items;
                                    if (part.len == 1) {
                                        const ai = part[0];
                                        const plan = &ex.plans[ai];
                                        const lv = plan.depth_to_level[depth];
                                        const pb = ex.cursors[ai];
                                        const lo = plan.trie.offsets[lv][pb];
                                        const hi = plan.trie.offsets[lv][pb + 1];
                                        const ks = plan.trie.keys[lv][lo..hi];
                                        for (ks, lo..) |k, cb_idx| {
                                            ex.bindings[v] = k;
                                            if (!ex.checkFiltersAndProbes(depth)) continue;
                                            ex.cursors[ai] = @intCast(cb_idx);
                                            try ex.run(depth + 1);
                                        }
                                        ex.cursors[ai] = pb;
                                        return;
                                    }
                                    if (part.len == 2) {
                                        const a0 = part[0];
                                        const a1 = part[1];
                                        const p0 = &ex.plans[a0];
                                        const p1 = &ex.plans[a1];
                                        const lv0 = p0.depth_to_level[depth];
                                        const lv1 = p1.depth_to_level[depth];
                                        const pb0 = ex.cursors[a0];
                                        const pb1 = ex.cursors[a1];
                                        const lo0 = p0.trie.offsets[lv0][pb0];
                                        const hi0 = p0.trie.offsets[lv0][pb0 + 1];
                                        const lo1 = p1.trie.offsets[lv1][pb1];
                                        const hi1 = p1.trie.offsets[lv1][pb1 + 1];
                                        const k0 = p0.trie.keys[lv0][lo0..hi0];
                                        const k1 = p1.trie.keys[lv1][lo1..hi1];
                                        if (k0.len == 0 or k1.len == 0) return;
                                        if (k0.len * 4 >= k1.len and k1.len * 4 >= k0.len) {
                                            var idx0: usize = 0;
                                            var idx1: usize = 0;
                                            while (idx0 < k0.len and idx1 < k1.len) {
                                                const v0_val = k0[idx0];
                                                const v1_val = k1[idx1];
                                                if (v0_val == v1_val) {
                                                    ex.bindings[v] = v0_val;
                                                    if (ex.checkFiltersAndProbes(depth)) {
                                                        ex.cursors[a0] = @intCast(lo0 + idx0);
                                                        ex.cursors[a1] = @intCast(lo1 + idx1);
                                                        try ex.run(depth + 1);
                                                    }
                                                    idx0 += 1;
                                                    idx1 += 1;
                                                } else if (v0_val < v1_val) {
                                                    idx0 += 1;
                                                } else {
                                                    idx1 += 1;
                                                }
                                            }
                                            ex.cursors[a0] = pb0;
                                            ex.cursors[a1] = pb1;
                                            return;
                                        }
                                    }

                                    var saved_c: [max_arity]u32 = undefined;
                                    var lo_a: [max_arity]u32 = undefined;
                                    var hi_a: [max_arity]u32 = undefined;
                                    var d_idx: usize = 0;
                                    var m_len: u32 = std.math.maxInt(u32);
                                    for (part, 0..) |ai, idx| {
                                        const plan = &ex.plans[ai];
                                        const lv = plan.depth_to_level[depth];
                                        const pb = ex.cursors[ai];
                                        saved_c[idx] = pb;
                                        const lo = plan.trie.offsets[lv][pb];
                                        const hi = plan.trie.offsets[lv][pb + 1];
                                        lo_a[idx] = lo;
                                        hi_a[idx] = hi;
                                        const sp = hi - lo;
                                        if (sp == 0) return;
                                        if (sp < m_len) {
                                            m_len = sp;
                                            d_idx = idx;
                                        }
                                    }
                                    const da = part[d_idx];
                                    const dp = &ex.plans[da];
                                    const dlv = dp.depth_to_level[depth];
                                    const dlo = lo_a[d_idx];
                                    const dks = dp.trie.keys[dlv][dlo..hi_a[d_idx]];
                                    for (dks, dlo..) |k, d_child| {
                                        var ok = true;
                                        ex.cursors[da] = @intCast(d_child);
                                        for (part, 0..) |ai, idx| {
                                            if (idx == d_idx) continue;
                                            const plan = &ex.plans[ai];
                                            const lv = plan.depth_to_level[depth];
                                            const sl = plan.trie.keys[lv][lo_a[idx]..hi_a[idx]];
                                            if (sortedFind(sl, k)) |pos| {
                                                ex.cursors[ai] = @intCast(lo_a[idx] + pos);
                                            } else {
                                                ok = false;
                                                break;
                                            }
                                        }
                                        if (ok) {
                                            ex.bindings[v] = k;
                                            if (ex.checkFiltersAndProbes(depth)) {
                                                try ex.run(depth + 1);
                                            }
                                        }
                                    }
                                    for (part, 0..) |ai, idx| ex.cursors[ai] = saved_c[idx];
                                }
                            };

                            while (true) {
                                const cid = pe.next_chunk.fetchAdd(1, .monotonic);
                                if (cid >= pe.num_chunks) break;

                                const start = (cid * pe.drv_keys.len) / pe.num_chunks;
                                const end = ((cid + 1) * pe.drv_keys.len) / pe.num_chunks;
                                if (start >= end) continue;

                                var cctx = CollectCtx{
                                    .alloc = pe.db.allocator,
                                    .out = &pe.chunk_outs[cid].rows,
                                };
                                var sub = LocalSubExec{
                                    .db = pe.db,
                                    .q = pe.q,
                                    .plans = pe.plans,
                                    .var_order = pe.var_order,
                                    .num_vars = pe.num_vars,
                                    .max_var_idx = pe.max_var_idx,
                                    .atoms_at_depth = pe.atoms_at_depth,
                                    .probes_at_depth = pe.probes_at_depth,
                                    .filters_at_depth = pe.filters_at_depth,
                                    .neg_at_depth = pe.neg_at_depth,
                                    .bindings = &local_bindings,
                                    .cursors = local_cursors,
                                    .ctx = &cctx,
                                };

                                for (start..end) |ki| {
                                    const k = pe.drv_keys[ki];
                                    @memset(local_cursors, 0);
                                    local_cursors[pe.drv_ai] = @intCast(pe.drv_lo + ki);
                                    var matched_all = true;
                                    for (pe.part0, 0..) |ai, idx| {
                                        if (idx == pe.drv_idx) continue;
                                        const pl = &pe.plans[ai];
                                        const lv = pl.depth_to_level[0];
                                        const sl = pl.trie.keys[lv][pe.lo0_arr[idx]..pe.hi0_arr[idx]];
                                        if (sortedFind(sl, k)) |pos| {
                                            local_cursors[ai] = @intCast(pe.lo0_arr[idx] + pos);
                                        } else {
                                            matched_all = false;
                                            break;
                                        }
                                    }
                                    if (!matched_all) continue;
                                    local_bindings[v0] = k;
                                    if (!sub.checkFiltersAndProbes(0)) continue;
                                    sub.run(1) catch |e| {
                                        pe.chunk_outs[cid].err = e;
                                        return;
                                    };
                                }
                            }
                        }
                    };

                    var par = ParExec{
                        .db = self,
                        .q = q,
                        .plans = plans,
                        .var_order = &var_order,
                        .num_vars = num_vars,
                        .max_var_idx = max_var_idx,
                        .atoms_at_depth = &atoms_at_depth,
                        .probes_at_depth = &probes_at_depth,
                        .filters_at_depth = &filters_at_depth,
                        .neg_at_depth = &neg_at_depth,
                        .part0 = part0,
                        .drv_idx = drv_idx,
                        .drv_ai = drv_ai,
                        .drv_lo = drv_lo,
                        .drv_keys = drv_keys,
                        .lo0_arr = lo0_arr,
                        .hi0_arr = hi0_arr,
                        .n_atoms = n_atoms,
                        .num_chunks = num_chunks,
                        .chunk_outs = chunk_outs,
                        .next_chunk = std.atomic.Value(usize).init(0),
                    };

                    p.dispatch(&par, ParExec.worker);

                    for (chunk_outs) |*co| {
                        if (co.err) |e| return e;
                    }
                    // Deterministic ascending merge across chunks 0..num_chunks!
                    for (chunk_outs) |*co| {
                        var off: usize = 0;
                        while (off < co.rows.items.len) : (off += max_var_idx) {
                            try callback(ctx, co.rows.items[off .. off + max_var_idx]);
                        }
                    }
                    return;
                }
            }
        }

        var executor = Executor{
            .db = self,
            .q = q,
            .plans = plans,
            .var_order = &var_order,
            .num_vars = num_vars,
            .max_var_idx = max_var_idx,
            .atoms_at_depth = &atoms_at_depth,
            .probes_at_depth = &probes_at_depth,
            .filters_at_depth = &filters_at_depth,
            .neg_at_depth = &neg_at_depth,
            .bindings = &bindings,
            .cursors = cursors,
            .ctx = ctx,
        };
        try executor.run(0);
    }

    inline fn negatedAtomMatched(db: *const Database, neg: NegatedAtom, bindings: *const [max_vars]Value) bool {
        const rel = db.getTable(neg.table);
        var vals: [max_arity]Value = undefined;
        for (neg.terms, 0..) |t, ci| {
            vals[ci] = switch (t) {
                .variable => |v| bindings[v],
                .constant => |cv| cv,
            };
        }
        const row = rel.lookupKey(vals[0..rel.spec.n_keys]) orelse return false;
        if (rel.spec.n_keys == rel.spec.arity) return true;
        for (rel.spec.n_keys..rel.spec.arity) |c| {
            if (rel.cols[c].items[row] != vals[c]) return false;
        }
        return true;
    }

    inline fn evalActionTerm(db: *Database, arg: ActionTerm, bindings: []const Value) Allocator.Error!Value {
        return switch (arg) {
            .variable => |v| bindings[v],
            .constant => |cv| cv,
            .fresh_id => try db.makeId(),
            .add_vars => |pair| bindings[pair[0]] +| bindings[pair[1]],
            .add_var_const => |ac| bindings[ac.variable] +| ac.delta,
            .min_vars => |pair| @min(bindings[pair[0]], bindings[pair[1]]),
            .max_vars => |pair| @max(bindings[pair[0]], bindings[pair[1]]),
            .bit_or_vars => |pair| bindings[pair[0]] | bindings[pair[1]],
            .bit_and_vars => |pair| bindings[pair[0]] & bindings[pair[1]],
            .interval_join_vars => |pair| intervalJoin(bindings[pair[0]], bindings[pair[1]]),
            .interval_meet_vars => |pair| intervalMeet(bindings[pair[0]], bindings[pair[1]]),
            .interval_add_vars => |pair| intervalAdd(bindings[pair[0]], bindings[pair[1]]),
        };
    }

    /// Runs a set of relational rules to fixpoint using automatic **semi-naive
    /// delta decomposition**, persistent `TrieCache`, batched action staging,
    /// and congruence closure rebuild.
    pub fn runRules(
        self: *Database,
        rules: []const RelationalRule,
        max_iters: usize,
    ) Allocator.Error!RunStats {
        return self.runRulesWithPool(rules, max_iters, null);
    }

    /// G22: Adaptive multi-query Free-Join batch runner sharing version-validated tries,
    /// SIMD probe filters, and NEON pre-filtered inverted prefix dispatch across rule batches.
    pub fn runRulesBatchAdaptive(
        self: *Database,
        rules: []const RelationalRule,
        config: @import("free_join.zig").AdaptiveBatchConfig,
    ) Allocator.Error!@import("free_join.zig").AdaptiveBatchStats {
        return @import("free_join.zig").runRulesBatchAdaptive(self, rules, config);
    }

    /// Begins authoritative-base-fact maintenance. Initialize before saturation,
    /// or explicitly identify fact tables in an already materialized database.
    pub fn beginMaintenance(self: *Database, rules: []const RelationalRule, aggregates: []const AggregateSpec, config: MaintenanceConfig) MaintenanceError!Maintenance {
        return Maintenance.init(self, rules, aggregates, config);
    }

    /// Opt-in per-tuple support-counted Delete-and-Rederive. The relation-level
    /// reference API above is retained with no provenance allocation overhead.
    pub fn beginDRedMaintenance(self: *Database, rules: []const RelationalRule, config: @import("relational_dred.zig").DRedConfig) @import("relational_dred.zig").DRedError!@import("relational_dred.zig").DRedMaintenance {
        return @import("relational_dred.zig").DRedMaintenance.init(self, rules, config);
    }

    /// Optimal bottom-up tree extraction directly over relational term tables.
    pub fn extractTree(
        self: *const Database,
        allocator: Allocator,
        specs: []const @import("relational_extract.zig").TermTableSpec,
        roots: []const Value,
        config: @import("relational_extract.zig").RelExtractConfig,
    ) @import("relational_extract.zig").RelExtractError!@import("relational_extract.zig").RelDagExpr {
        return @import("relational_extract.zig").extractRelationalTree(allocator, self, specs, roots, config);
    }

    /// Globally optimal multi-root shared-subexpression DAG extraction directly
    /// over relational term tables (Treewidth DP + Mandatory-Cut Branch-and-Bound).
    pub fn extractDagOptimal(
        self: *const Database,
        allocator: Allocator,
        specs: []const @import("relational_extract.zig").TermTableSpec,
        roots: []const Value,
        config: @import("relational_extract.zig").RelExtractConfig,
    ) @import("relational_extract.zig").RelExtractError!@import("relational_extract.zig").RelDagExpr {
        return @import("relational_extract.zig").extractRelationalDagOptimal(allocator, self, specs, roots, config);
    }

    /// Exact multi-objective `(latency, peak_live_bytes)` Pareto frontier extraction
    /// directly over relational term tables.
    pub fn extractParetoFrontier(
        self: *const Database,
        allocator: Allocator,
        specs: []const @import("relational_extract.zig").TermTableSpec,
        roots: []const Value,
        config: @import("relational_extract.zig").RelExtractConfig,
        pareto_cfg: @import("extract_pareto.zig").ParetoConfig,
    ) @import("relational_extract.zig").RelParetoError!@import("relational_extract.zig").RelParetoFrontier {
        return @import("relational_extract.zig").extractRelationalParetoFrontier(allocator, self, specs, roots, config, pareto_cfg);
    }

    pub fn runStratifiedAggregated(self: *Database, rules: []const RelationalRule, aggregates: []const AggregateSpec, max_iters: usize) MaintenanceError!MaintenanceStats {
        var maintenance = try self.beginMaintenance(rules, aggregates, .{});
        defer maintenance.deinit();
        return maintenance.run(max_iters);
    }

    /// Semi-naive evaluation from an explicit completed checkpoint. Closing the
    /// new epoch first makes post-fixpoint inserts visible on the first iteration.
    pub fn runRulesFromEpoch(self: *Database, rules: []const RelationalRule, max_iters: usize, start_epoch: usize) (Allocator.Error || error{InvalidEpoch})!RunStats {
        if (start_epoch > self.epoch) return error.InvalidEpoch;
        var stats = RunStats{};
        if (rules.len == 0) {
            stats.saturated = true;
            return stats;
        }
        _ = try self.rebuild();
        try self.advanceEpoch();
        var previous = start_epoch;
        for (0..max_iters) |iter| {
            const current = self.epoch;
            const mutated = try self.stepRulesetOnce(rules, previous, &stats.total_matches, null);
            stats.iterations = iter + 1;
            previous = current;
            if (!mutated) {
                stats.saturated = true;
                break;
            }
        }
        return stats;
    }

    /// Evaluates a Datalog / Relational E-Graph rule set containing stratified negation
    /// (`Query.not_in`) and monotone lattice merges (`min`, `max`, `sum_sat`, `bit_or`,
    /// `bit_and`, `union_val`, `custom`):
    /// 1. Statically verifies safety (every variable in `not_in` is bound by a positive atom,
    ///    otherwise returns `error.UnboundNegatedVar`).
    /// 2. Computes exact dependency strata via Bellman-Ford and rejects any negative
    ///    dependency cycle with `error.NegativeCycle`.
    /// 3. Runs each stratum `0..max_stratum` to semi-naive fixpoint in topological order so
    ///    every negated relation is 100% finalized before any higher stratum queries it!
    pub fn runStratified(
        self: *Database,
        rules: []const RelationalRule,
        max_iters_per_stratum: usize,
    ) StratificationError!StratifiedStats {
        return self.runStratifiedWithPool(rules, max_iters_per_stratum, null);
    }

    /// Multi-threaded stratified semi-naive fixpoint evaluation across `num_threads` workers.
    pub fn runStratifiedParallel(
        self: *Database,
        rules: []const RelationalRule,
        max_iters_per_stratum: usize,
        num_threads: usize,
    ) !StratifiedStats {
        if (num_threads <= 1) {
            return self.runStratifiedWithPool(rules, max_iters_per_stratum, null);
        }
        const pool = try ParallelPool.init(self.allocator, num_threads);
        defer pool.deinit();
        return self.runStratifiedWithPool(rules, max_iters_per_stratum, pool);
    }

    fn runStratifiedWithPool(
        self: *Database,
        rules: []const RelationalRule,
        max_iters_per_stratum: usize,
        pool: ?*ParallelPool,
    ) StratificationError!StratifiedStats {
        const n_tables = self.tables.items.len;
        if (rules.len == 0 or n_tables == 0) {
            return .{ .strata = 0, .total_iterations = 0, .total_matches = 0, .saturated = true };
        }

        // 1. Safety check: every variable in every `not_in` atom must be bound by a positive atom!
        for (rules) |rule| {
            if (rule.query.not_in.len == 0) continue;
            var bound: [max_vars]bool = [_]bool{false} ** max_vars;
            for (rule.query.atoms) |atom| {
                for (atom.terms) |t| {
                    if (t == .variable) bound[t.variable] = true;
                }
            }
            for (rule.query.not_in) |neg| {
                for (neg.terms) |t| {
                    if (t == .variable and !bound[t.variable]) return error.UnboundNegatedVar;
                }
            }
        }

        // 2. Bellman-Ford stratification over table dependency graph:
        //    positive dep (body -> head): stratum[head] >= stratum[body]
        //    negative dep (not_in -> head): stratum[head] >= stratum[not_in] + 1
        //    If any stratum exceeds `n_tables - 1`, a negative cycle exists!
        const table_stratum = try self.allocator.alloc(usize, n_tables);
        defer self.allocator.free(table_stratum);
        @memset(table_stratum, 0);

        var max_stratum: usize = 0;
        var changed = true;
        while (changed) {
            changed = false;
            for (rules) |rule| {
                // Collect head tables written by this rule's actions.
                for (rule.actions) |act| {
                    const head_tbl: ?TableId = switch (act) {
                        .insert => |ins| ins.table,
                        .delete => |del| del.table,
                        .subsume => |sub| sub.table,
                        .union_vars, .custom => null,
                    };
                    const h = (head_tbl orelse continue).index();
                    for (rule.query.atoms) |atom| {
                        const b = atom.table.index();
                        if (table_stratum[b] > table_stratum[h]) {
                            table_stratum[h] = table_stratum[b];
                            if (table_stratum[h] > max_stratum) max_stratum = table_stratum[h];
                            changed = true;
                        }
                    }
                    for (rule.query.not_in) |neg| {
                        const nb = neg.table.index();
                        const req = table_stratum[nb] + 1;
                        if (req >= n_tables) return error.NegativeCycle;
                        if (req > table_stratum[h]) {
                            table_stratum[h] = req;
                            if (req > max_stratum) max_stratum = req;
                            changed = true;
                        }
                    }
                }
            }
        }

        // Assign each rule to the maximum stratum of its head tables (or max body/neg stratum for custom rules).
        const rule_stratum = try self.allocator.alloc(usize, rules.len);
        defer self.allocator.free(rule_stratum);
        for (rules, 0..) |rule, ri| {
            var s: usize = 0;
            for (rule.actions) |act| {
                const ht: ?TableId = switch (act) {
                    .insert => |ins| ins.table,
                    .delete => |del| del.table,
                    .subsume => |sub| sub.table,
                    .union_vars, .custom => null,
                };
                if (ht) |t| s = @max(s, table_stratum[t.index()]);
            }
            for (rule.query.not_in) |neg| {
                s = @max(s, table_stratum[neg.table.index()] + 1);
            }
            rule_stratum[ri] = s;
            if (s > max_stratum) max_stratum = s;
        }

        // 3. Execute each stratum `0 ..= max_stratum` to exact semi-naive fixpoint!
        var stratum_rules: std.ArrayList(RelationalRule) = .empty;
        defer stratum_rules.deinit(self.allocator);

        _ = try self.rebuild();
        var has_unsealed = (self.epoch == 0);
        if (!has_unsealed) {
            for (self.tables.items) |*t| {
                const sealed = if (self.epoch > 0 and self.epoch <= t.epoch_offsets.items.len)
                    t.epoch_offsets.items[self.epoch - 1]
                else
                    0;
                if (t.num_rows > sealed) {
                    has_unsealed = true;
                    break;
                }
            }
        }
        if (has_unsealed) try self.advanceEpoch();

        var total = StratifiedStats{
            .strata = max_stratum + 1,
            .saturated = true,
        };

        for (0..max_stratum + 1) |s| {
            stratum_rules.clearRetainingCapacity();
            for (rules, 0..) |rule, ri| {
                if (rule_stratum[ri] == s) {
                    try stratum_rules.append(self.allocator, rule);
                }
            }
            if (stratum_rules.items.len == 0) continue;

            // First iteration of a new stratum sees ALL tuples from earlier strata (`prev_ep = 0`)!
            var prev_ep: usize = 0;
            var iter: usize = 0;
            var stratum_sat = false;
            while (iter < max_iters_per_stratum) : (iter += 1) {
                const cur_ep_before = self.epoch;
                const mutated = try self.stepRulesetOnce(stratum_rules.items, prev_ep, &total.total_matches, pool);
                total.total_iterations += 1;
                prev_ep = cur_ep_before;
                if (!mutated) {
                    stratum_sat = true;
                    break;
                }
            }
            if (!stratum_sat) total.saturated = false;
        }

        return total;
    }

    /// Naive (full-relation every iteration, no delta partitioning) fixpoint evaluator.
    /// Useful as a correctness oracle and for apples-to-apples Naive vs Semi-Naive benchmarking.
    pub fn runRulesNaive(
        self: *Database,
        rules: []const RelationalRule,
        max_iters: usize,
    ) Allocator.Error!RunStats {
        var stats = RunStats{};
        _ = try self.rebuild();
        if (self.epoch == 0) try self.advanceEpoch();

        var iter: usize = 0;
        while (iter < max_iters) : (iter += 1) {
            self.staged_inserts.clearRetainingCapacity();
            self.staged_deletes.clearRetainingCapacity();
            self.staged_subsumes.clearRetainingCapacity();
            self.staged_unions.clearRetainingCapacity();

            for (rules) |rule| {
                if (rule.query.atoms.len == 0) continue;
                var stage_ctx = StageCtx{
                    .db = self,
                    .rule_name = rule.name,
                    .actions = rule.actions,
                    .matches = &stats.total_matches,
                };
                _ = self.query_arena.reset(.retain_capacity);
                try self.queryFreeJoinWithArena(self.query_arena.allocator(), rule.query, &stage_ctx, stageRuleActions, null);
            }

            var any_mutated = false;
            for (self.staged_unions.items) |u| {
                if (try self.unionWithRule(u.a, u.b, u.rule_name)) any_mutated = true;
            }
            for (self.staged_inserts.items) |ins| {
                if (try self.insert(ins.table, ins.row[0..ins.arity])) any_mutated = true;
            }
            for (self.staged_deletes.items) |del| {
                if (try self.deleteKeyChecked(del.table, del.keys[0..del.n_keys])) any_mutated = true;
            }
            for (self.staged_subsumes.items) |sub| {
                if (try self.subsumeKey(sub.table, sub.keys[0..sub.n_keys])) any_mutated = true;
            }
            if (try self.rebuild()) any_mutated = true;
            if (any_mutated) try self.advanceEpoch();

            stats.iterations = iter + 1;
            if (!any_mutated) {
                stats.saturated = true;
                break;
            }
        }
        return stats;
    }

    /// Multi-threaded semi-naive fixpoint evaluation across `num_threads` workers.
    /// Spawns ONE reusable `ParallelPool` for all iterations and merges staged
    /// results deterministically (bit-for-bit identical to single-threaded `runRules`).
    pub fn runRulesParallel(
        self: *Database,
        rules: []const RelationalRule,
        max_iters: usize,
        num_threads: usize,
    ) !RunStats {
        if (num_threads <= 1) {
            return self.runRulesWithPool(rules, max_iters, null);
        }
        const pool = try ParallelPool.init(self.allocator, num_threads);
        defer pool.deinit();
        return self.runRulesWithPool(rules, max_iters, pool);
    }

    const StageCtx = struct {
        db: *Database,
        rule_name: []const u8,
        actions: []const RuleAction,
        matches: *usize,
    };

    fn stageRuleActions(c: *StageCtx, bindings: []const Value) Allocator.Error!void {
        c.matches.* += 1;
        for (c.actions) |act| {
            switch (act) {
                .insert => |ins| {
                    var row: [max_arity]Value = undefined;
                    for (ins.args, 0..) |arg, idx| {
                        row[idx] = try evalActionTerm(c.db, arg, bindings);
                    }
                    try c.db.staged_inserts.append(c.db.allocator, .{
                        .table = ins.table,
                        .arity = @intCast(ins.args.len),
                        .row = row,
                    });
                },
                .delete => |del| {
                    var keys: [max_arity]Value = undefined;
                    for (del.keys, 0..) |arg, idx| {
                        keys[idx] = try evalActionTerm(c.db, arg, bindings);
                    }
                    try c.db.staged_deletes.append(c.db.allocator, .{
                        .table = del.table,
                        .n_keys = @intCast(del.keys.len),
                        .keys = keys,
                    });
                },
                .subsume => |sub| {
                    var keys: [max_arity]Value = undefined;
                    for (sub.keys, 0..) |arg, idx| {
                        keys[idx] = try evalActionTerm(c.db, arg, bindings);
                    }
                    try c.db.staged_subsumes.append(c.db.allocator, .{
                        .table = sub.table,
                        .n_keys = @intCast(sub.keys.len),
                        .keys = keys,
                    });
                },
                .union_vars => |uv| {
                    try c.db.staged_unions.append(c.db.allocator, .{
                        .a = bindings[uv[0]],
                        .b = bindings[uv[1]],
                        .rule_name = c.rule_name,
                    });
                },
                .custom => |cust| {
                    try cust.func(cust.ctx, c.db, bindings);
                },
            }
        }
    }

    fn runRulesWithPool(
        self: *Database,
        rules: []const RelationalRule,
        max_iters: usize,
        pool: ?*ParallelPool,
    ) Allocator.Error!RunStats {
        var stats = RunStats{};
        _ = try self.rebuild();

        // Record epoch boundary for initial seed facts so iteration 0 treats them as delta!
        if (self.epoch == 0) {
            try self.advanceEpoch();
        }

        var iter: usize = 0;
        while (iter < max_iters) : (iter += 1) {
            const mutated = try self.stepRulesetOnce(rules, self.epoch - 1, &stats.total_matches, pool);
            stats.iterations = iter + 1;
            if (!mutated) {
                stats.saturated = true;
                break;
            }
        }

        return stats;
    }

    fn stepRulesetOnce(
        self: *Database,
        rules: []const RelationalRule,
        prev_ep: usize,
        total_matches: *usize,
        pool: ?*ParallelPool,
    ) Allocator.Error!bool {
        self.staged_inserts.clearRetainingCapacity();
        self.staged_deletes.clearRetainingCapacity();
        self.staged_subsumes.clearRetainingCapacity();
        self.staged_unions.clearRetainingCapacity();

        const cur_ep = self.epoch;

        // Phase 1: Semi-naive delta evaluation across all rules in this ruleset.
        for (rules) |rule| {
            const m = rule.query.atoms.len;
            if (m == 0) continue;

            var atom_buf: [max_arity]Atom = undefined;
            std.debug.assert(m <= atom_buf.len);

            var stage_ctx = StageCtx{
                .db = self,
                .rule_name = rule.name,
                .actions = rule.actions,
                .matches = total_matches,
            };

            var atom_has_delta: [max_arity]bool = undefined;
            for (0..m) |d| {
                const delta_rel = self.getTable(rule.query.atoms[d].table);
                const delta_range = delta_rel.resolveEpochRange(.{
                    .range = .{ .start_epoch = prev_ep, .end_epoch = cur_ep },
                });
                atom_has_delta[d] = (delta_range.start < delta_range.end);
            }

            const delta_plan = semi_naive.DeltaPlan.compile(m, prev_ep, atom_has_delta[0..m]);
            for (delta_plan.slice()) |part| {
                for (0..m) |j| {
                    atom_buf[j] = rule.query.atoms[j];
                    atom_buf[j].epoch_filter = switch (part.modeOf(j)) {
                        .delta => .{ .range = .{ .start_epoch = prev_ep, .end_epoch = cur_ep } },
                        .old => .{ .range = .{ .start_epoch = 0, .end_epoch = prev_ep } },
                        .all => .{ .range = .{ .start_epoch = 0, .end_epoch = cur_ep } },
                    };
                }

                const subq = Query{
                    .atoms = atom_buf[0..m],
                    .filters = rule.query.filters,
                    .not_in = rule.query.not_in,
                };
                _ = self.query_arena.reset(.retain_capacity);
                try self.queryFreeJoinWithArena(self.query_arena.allocator(), subq, &stage_ctx, stageRuleActions, pool);
            }
        }

        // Phase 2: Commit staged unions, inserts, deletes, and subsumptions.
        var any_mutated = false;
        for (self.staged_unions.items) |u| {
            if (try self.unionWithRule(u.a, u.b, u.rule_name)) {
                any_mutated = true;
            }
        }
        for (self.staged_inserts.items) |ins| {
            if (try self.insert(ins.table, ins.row[0..ins.arity])) {
                any_mutated = true;
            }
        }
        for (self.staged_deletes.items) |del| {
            if (try self.deleteKeyChecked(del.table, del.keys[0..del.n_keys])) {
                any_mutated = true;
            }
        }
        for (self.staged_subsumes.items) |sub| {
            if (try self.subsumeKey(sub.table, sub.keys[0..sub.n_keys])) {
                any_mutated = true;
            }
        }

        // Phase 3: Congruence closure rebuild across all tables.
        if (try self.rebuild()) {
            any_mutated = true;
        }

        if (any_mutated) {
            try self.advanceEpoch();
        }
        return any_mutated;
    }

    /// Executes a composable declarative `Schedule` (`run_ruleset`, `seq`, `repeat`,
    /// `saturate`) across multiple `rulesets` with per-ruleset semi-naive delta tracking
    /// (`last_seen_epoch[ruleset_id]`), matching `egglog`'s `run-schedule`.
    pub fn runSchedule(
        self: *Database,
        rulesets: []const []const RelationalRule,
        schedule: Schedule,
        max_steps: usize,
    ) Allocator.Error!RunStats {
        return self.runScheduleWithPool(rulesets, schedule, max_steps, null);
    }

    /// Multi-threaded composable `Schedule` execution across `num_threads` workers.
    pub fn runScheduleParallel(
        self: *Database,
        rulesets: []const []const RelationalRule,
        schedule: Schedule,
        max_steps: usize,
        num_threads: usize,
    ) !RunStats {
        if (num_threads <= 1) {
            return self.runScheduleWithPool(rulesets, schedule, max_steps, null);
        }
        const pool = try ParallelPool.init(self.allocator, num_threads);
        defer pool.deinit();
        return self.runScheduleWithPool(rulesets, schedule, max_steps, pool);
    }

    fn runScheduleWithPool(
        self: *Database,
        rulesets: []const []const RelationalRule,
        schedule: Schedule,
        max_steps: usize,
        pool: ?*ParallelPool,
    ) Allocator.Error!RunStats {
        var stats = RunStats{};
        _ = try self.rebuild();
        if (self.epoch == 0) {
            try self.advanceEpoch();
        }

        const last_seen = try self.allocator.alloc(usize, rulesets.len);
        defer self.allocator.free(last_seen);
        @memset(last_seen, 0);

        const Exec = struct {
            db: *Database,
            rulesets: []const []const RelationalRule,
            last_seen: []usize,
            stats: *RunStats,
            max_steps: usize,
            pool: ?*ParallelPool,

            fn eval(ex: *@This(), sched: Schedule) Allocator.Error!bool {
                if (ex.stats.iterations >= ex.max_steps) return false;
                switch (sched) {
                    .run_ruleset => |rs_id| {
                        const idx = rs_id.index();
                        std.debug.assert(idx < ex.rulesets.len);
                        const prev_ep = ex.last_seen[idx];
                        const cur_ep = ex.db.epoch;
                        const mutated = try ex.db.stepRulesetOnce(
                            ex.rulesets[idx],
                            prev_ep,
                            &ex.stats.total_matches,
                            ex.pool,
                        );
                        ex.last_seen[idx] = cur_ep;
                        ex.stats.iterations += 1;
                        return mutated;
                    },
                    .seq => |steps| {
                        var any_changed = false;
                        for (steps) |st| {
                            if (ex.stats.iterations >= ex.max_steps) break;
                            if (try ex.eval(st)) any_changed = true;
                        }
                        return any_changed;
                    },
                    .repeat => |rep| {
                        var any_changed = false;
                        for (0..rep.count) |_| {
                            if (ex.stats.iterations >= ex.max_steps) break;
                            if (try ex.eval(rep.body.*)) any_changed = true;
                        }
                        return any_changed;
                    },
                    .saturate => |body| {
                        var any_changed = false;
                        while (ex.stats.iterations < ex.max_steps) {
                            const changed = try ex.eval(body.*);
                            if (changed) {
                                any_changed = true;
                            } else {
                                break;
                            }
                        }
                        return any_changed;
                    },
                }
            }
        };

        var ex = Exec{
            .db = self,
            .rulesets = rulesets,
            .last_seen = last_seen,
            .stats = &stats,
            .max_steps = max_steps,
            .pool = pool,
        };
        const changed_final = try ex.eval(schedule);
        stats.saturated = !changed_final or stats.iterations < max_steps;
        return stats;
    }
};

// ============================================================================
// Relational E-Matching Bridge for `EGraph(Language, Analysis)`
// ============================================================================

/// Projects an `EGraph`'s e-nodes by `opTag` into a columnar `Database` so complex
/// multi-pattern & cyclic compiler rewrites execute via Worst-Case Optimal Free-Join
/// instead of exponential tree-walking backtracking!
pub fn EGraphRelationalView(comptime Language: type) type {
    return struct {
        const Self = @This();

        db: Database,
        /// Maps `(op_tag, arity)` -> `TableId` with schema `(child_0, ..., child_{arity-1}, class_id)`.
        op_tables: std.AutoHashMapUnmanaged(u64, TableId) = .empty,

        pub fn init(allocator: Allocator) Self {
            return .{
                .db = Database.init(allocator),
            };
        }

        pub fn deinit(self: *Self) void {
            self.op_tables.deinit(self.db.allocator);
            self.db.deinit();
            self.* = undefined;
        }

        inline fn makeKey(op_tag: u32, arity: u8) u64 {
            return (@as(u64, op_tag) << 8) | @as(u64, arity);
        }

        pub fn tableForOp(self: *const Self, op_tag: u32, arity: u8) ?TableId {
            return self.op_tables.get(makeKey(op_tag, arity));
        }

        /// Populates relational tables from all live canonical e-nodes in `egraph`.
        pub fn populateFromEGraph(self: *Self, egraph: anytype) Allocator.Error!void {
            var row_buf: [max_arity]Value = undefined;
            for (egraph.classIds(), egraph.classValues()) |cid, eclass| {
                const cid_val: Value = cid.raw();
                for (eclass.nodes.items) |*node| {
                    const tag = lang_mod.opTag(Language, node);
                    const ch = node.children();
                    const arity: u8 = @intCast(ch.len);
                    std.debug.assert(arity + 1 <= max_arity);

                    const key = makeKey(tag, arity);
                    const tid: TableId = if (self.op_tables.get(key)) |existing|
                        existing
                    else blk: {
                        const t = try self.db.addTable(.{
                            .name = "enode",
                            .arity = arity + 1,
                            .n_keys = arity + 1,
                            .eq_sort_mask = 0, // already canonicalized in clean EGraph
                        });
                        try self.op_tables.put(self.db.allocator, key, t);
                        break :blk t;
                    };

                    for (ch, 0..) |c, ci| {
                        row_buf[ci] = egraph.find(c).raw();
                    }
                    row_buf[arity] = cid_val;
                    _ = try self.db.insert(tid, row_buf[0 .. arity + 1]);
                }
            }
        }

        /// Runs a WCOJ `FreeJoin` query over the projected E-Graph relations.
        pub fn search(
            self: *Self,
            q: Query,
            ctx: anytype,
            comptime callback: fn (@TypeOf(ctx), []const Value) Allocator.Error!void,
        ) Allocator.Error!void {
            try self.db.queryFreeJoin(q, ctx, callback);
        }
    };
}
