//! True Semi-Naive Delta-Driven Evaluation for both:
//! 1. **Relational Free-Join (`DeltaPlan`, `TrieCache`)**: compiles multi-atom conjunctive
//!    queries into exact delta-partitioned plans (`ΔR_0 ⋈ R_1^{all} ...`, `R_0^{old} ⋈ ΔR_1 ⋈ R_2^{all} ...`),
//!    eliminates empty-delta branches before allocation, promotes full-table ranges to `.all`
//!    so O(1) functional key probes stay active, and caches compiled `PackedTrie`s across
//!    saturation iterations so unchanged relations (e.g. `Edge` in Transitive Closure) are
//!    sorted ONCE instead of re-built every iteration!
//! 2. **E-Graph / E-Machine (`DeltaNodeTracker`)**: tracks exact per-epoch `(op_tag, class_id)`
//!    deltas of newly added or re-canonicalized e-nodes, allowing depth-1 rules to iterate
//!    exclusively over touched `(op_tag, class_id)` pairs without rescanning unchanged e-classes
//!    or unchanged op-tags!

const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;

/// Exact per-epoch delta log of `(op_tag, class_id)` entries for the E-Machine.
/// Recording is O(1) amortized (zero steady-state heap allocations after warmup).
/// When disabled on `EGraph` (`epoch_tracking == false`), consumes zero CPU on `add()`.
pub const DeltaNodeTracker = struct {
    pub const Entry = struct {
        op_tag: u16,
        class_id: Id,
    };

    entries: std.ArrayList(Entry) = .empty,
    /// `epoch_offsets[e]` = index in `entries` where epoch `e` begins.
    epoch_offsets: std.ArrayList(usize) = .empty,

    pub const empty: DeltaNodeTracker = .{};

    pub fn deinit(self: *DeltaNodeTracker, allocator: Allocator) void {
        self.entries.deinit(allocator);
        self.epoch_offsets.deinit(allocator);
        self.* = .{};
    }

    pub fn reset(self: *DeltaNodeTracker) void {
        self.entries.clearRetainingCapacity();
        self.epoch_offsets.clearRetainingCapacity();
    }

    pub fn ensureUnusedCapacity(self: *DeltaNodeTracker, allocator: Allocator, n: usize) Allocator.Error!void {
        try self.entries.ensureUnusedCapacity(allocator, n);
    }

    pub inline fn recordAssumeCapacity(self: *DeltaNodeTracker, op_tag: u16, class_id: Id) void {
        self.entries.appendAssumeCapacity(.{ .op_tag = op_tag, .class_id = class_id });
    }

    pub fn record(self: *DeltaNodeTracker, allocator: Allocator, op_tag: u16, class_id: Id) Allocator.Error!void {
        try self.entries.append(allocator, .{ .op_tag = op_tag, .class_id = class_id });
    }

    /// Seals the current epoch boundary (called alongside `EGraph.advanceEpoch`).
    pub fn sealEpoch(self: *DeltaNodeTracker, allocator: Allocator) Allocator.Error!void {
        if (self.epoch_offsets.items.len == 0) {
            try self.epoch_offsets.append(allocator, 0);
        }
        try self.epoch_offsets.append(allocator, self.entries.items.len);
    }

    /// Returns all raw `(op_tag, class_id)` delta records written strictly after `since_epoch`.
    pub fn entriesSince(self: *const DeltaNodeTracker, since_epoch: usize) []const Entry {
        const off: usize = if (since_epoch < self.epoch_offsets.items.len)
            self.epoch_offsets.items[since_epoch]
        else
            self.entries.items.len;
        if (off >= self.entries.items.len) return &.{};
        return self.entries.items[off..];
    }

    /// Collects deduplicated canonical `Id`s whose e-nodes with `target_op_tag` were
    /// added or re-canonicalized since `since_epoch`. Returns `true` if delta collection
    /// succeeded cleanly and stayed below `max_candidates` (otherwise caller falls back to full scan).
    pub fn collectDeltaClassesForOp(
        self: *const DeltaNodeTracker,
        allocator: Allocator,
        since_epoch: usize,
        target_op_tag: u16,
        max_candidates: usize,
        findFn: anytype,
        out: *std.ArrayList(Id),
        stamp_buf: *std.ArrayList(u32),
        stamp_gen: *u32,
    ) Allocator.Error!bool {
        out.clearRetainingCapacity();
        const raw = self.entriesSince(since_epoch);
        if (raw.len == 0) return true;

        if (stamp_gen.* == std.math.maxInt(u32)) {
            @memset(stamp_buf.items, 0);
            stamp_gen.* = 1;
        } else {
            stamp_gen.* += 1;
        }
        const gen = stamp_gen.*;

        for (raw) |ent| {
            if (ent.op_tag != target_op_tag) continue;
            const cid = findFn.find(ent.class_id);
            const idx = cid.index();
            if (idx >= stamp_buf.items.len) {
                const old_len = stamp_buf.items.len;
                try stamp_buf.resize(allocator, idx + 1);
                @memset(stamp_buf.items[old_len..], 0);
            }
            if (stamp_buf.items[idx] == gen) continue;
            stamp_buf.items[idx] = gen;
            try out.append(allocator, cid);
            if (out.items.len > max_candidates) return false;
        }
        return true;
    }
};

/// Partition descriptor for a single semi-naive delta branch of an `m`-atom relational query:
///   Branch `d`: `R_0^{old} ⋈ ... ⋈ R_{d-1}^{old} ⋈ ΔR_d ⋈ R_{d+1}^{all} ⋈ ... ⋈ R_{m-1}^{all}`
/// Guarantee: every derivation involving at least one new tuple from `[prev_ep, cur_ep)`
/// is produced by **exactly one** branch `d` (zero duplicate work across branches!), and
/// any branch whose `ΔR_d` is empty is skipped in O(1) before trie compilation.
pub const DeltaPartition = struct {
    pub const Mode = enum(u8) {
        /// Tuples strictly older than `prev_ep`: `[0, prev_ep)`.
        old,
        /// Delta tuples added/canonicalized in `[prev_ep, cur_ep)`.
        delta,
        /// All live tuples up to `cur_ep`: `[0, cur_ep)` (promoted to `.all` when covering full table).
        all,
    };

    delta_atom_idx: usize,
    modes: [16]Mode = [_]Mode{.all} ** 16,
    atom_count: usize,

    pub fn modeOf(self: *const DeltaPartition, atom_idx: usize) Mode {
        return self.modes[atom_idx];
    }
};

/// Compiled semi-naive delta plan for an `m`-atom relational query.
pub const DeltaPlan = struct {
    branches: [16]DeltaPartition = undefined,
    len: usize = 0,

    /// Compiles exact non-overlapping delta partitions for an `m`-atom query given
    /// whether each atom `j` has non-empty delta rows in `[prev_ep, cur_ep)` and
    /// whether `prev_ep > 0` (on iteration 0 when `prev_ep == 0`, `R^{old}` is empty
    /// so only branch `d = 0` runs against full initial facts!).
    pub fn compile(
        atom_count: usize,
        prev_ep: usize,
        atom_has_delta: []const bool,
    ) DeltaPlan {
        std.debug.assert(atom_count <= 16 and atom_has_delta.len >= atom_count);
        var plan = DeltaPlan{};
        if (atom_count == 0) return plan;

        for (0..atom_count) |d| {
            if (!atom_has_delta[d]) continue;
            if (d > 0 and prev_ep == 0) continue; // R_0^{old} is empty when prev_ep == 0!

            var part = DeltaPartition{
                .delta_atom_idx = d,
                .atom_count = atom_count,
            };
            for (0..atom_count) |j| {
                if (j == d) {
                    part.modes[j] = .delta;
                } else if (j < d) {
                    part.modes[j] = .old;
                } else {
                    part.modes[j] = .all;
                }
            }
            plan.branches[plan.len] = part;
            plan.len += 1;
        }
        return plan;
    }

    pub fn slice(self: *const DeltaPlan) []const DeltaPartition {
        return self.branches[0..self.len];
    }
};

/// Cache key identifying an immutable compiled `PackedTrie` over a specific
/// `(table, version, row_range, proj_cols, filters)` snapshot.
pub const TrieCacheKey = struct {
    table_id: u32,
    table_version: u64,
    start_row: u32,
    end_row: u32,
    n_proj: u8,
    n_const: u8,
    n_same: u8,
    proj_cols: [8]u8 = [_]u8{255} ** 8,
    const_cols: [8]u8 = [_]u8{255} ** 8,
    const_vals: [8]u32 = [_]u32{0} ** 8,
    same_pairs: [8][2]u8 = [_][2]u8{.{ 255, 255 }} ** 8,

    pub fn make(
        table_id: u32,
        table_version: u64,
        start_row: u32,
        end_row: u32,
        proj_cols: []const u8,
        const_cols: []const u8,
        const_vals: []const u32,
        same_pairs: []const [2]u8,
    ) ?TrieCacheKey {
        if (proj_cols.len > 8 or const_cols.len > 8 or same_pairs.len > 8) return null;
        var k = TrieCacheKey{
            .table_id = table_id,
            .table_version = table_version,
            .start_row = start_row,
            .end_row = end_row,
            .n_proj = @intCast(proj_cols.len),
            .n_const = @intCast(const_cols.len),
            .n_same = @intCast(same_pairs.len),
        };
        for (proj_cols, 0..) |c, idx| k.proj_cols[idx] = c;
        for (const_cols, 0..) |c, idx| k.const_cols[idx] = c;
        for (const_vals, 0..) |v, idx| k.const_vals[idx] = v;
        for (same_pairs, 0..) |sp, idx| k.same_pairs[idx] = sp;
        return k;
    }
};

/// Generic version-validated persistent `PackedTrie` cache backed by a dedicated
/// `ArenaAllocator`. Automatically evicted on bounded entry cap (`max_entries`)
/// so steady-state memory stays tiny while immutable relations (`Edge`, lookup tables,
/// older epoch prefixes) are built ONCE across all semi-naive fixpoint iterations!
pub fn TrieCache(comptime TrieType: type) type {
    return struct {
        const Self = @This();
        const max_entries: usize = 64;

        arena: std.heap.ArenaAllocator,
        map: std.AutoHashMapUnmanaged(TrieCacheKey, TrieType) = .empty,
        hits: usize = 0,
        misses: usize = 0,

        pub fn init(backing: Allocator) Self {
            return .{
                .arena = std.heap.ArenaAllocator.init(backing),
            };
        }

        pub fn deinit(self: *Self, backing: Allocator) void {
            self.map.deinit(backing);
            self.arena.deinit();
        }

        pub fn clear(self: *Self) void {
            self.map.clearRetainingCapacity();
            _ = self.arena.reset(.retain_capacity);
        }

        pub fn get(self: *Self, key: TrieCacheKey) ?TrieType {
            if (self.map.get(key)) |t| {
                self.hits += 1;
                return t;
            }
            self.misses += 1;
            return null;
        }

        pub fn allocator(self: *Self) Allocator {
            return self.arena.allocator();
        }

        pub fn put(self: *Self, backing: Allocator, key: TrieCacheKey, trie: TrieType) Allocator.Error!void {
            if (self.map.count() >= max_entries) {
                // Bounded eviction: clear stale snapshots from older versions/epochs.
                self.map.clearRetainingCapacity();
            }
            try self.map.put(backing, key, trie);
        }
    };
}
