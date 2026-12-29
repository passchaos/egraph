//! Compact flat-slab per-tuple support-counted Delete-and-Rederive (`DRed`).
//! Positive/stratified-negative set rules and min/max functional candidates retain
//! all ground derivations, including currently subsumed lattice alternatives.
//! Cyclic supports are overdeleted before rederivation; counts alone never prove
//! recursive grounding. All tuple payloads, derivation premises/blockers, edge
//! adjacency lists, column buckets, and open-addressed ID indices live in flat
//! index-packed slabs (`u32` IDs + bitset active flags) with zero per-tuple or
//! per-derivation heap allocations.
const std = @import("std");
const Allocator = std.mem.Allocator;
const rel = @import("relational.zig");
const maintenance = @import("relational_maintenance.zig");
const Value = rel.Value;
const TableId = rel.TableId;
const max_arity = rel.max_arity;
const invalid = std.math.maxInt(u32);

pub const DRedConfig = struct {
    facts: maintenance.MaintenanceConfig = .{},
    /// Hard provenance caps; zero is unlimited. Failures never claim a fixpoint.
    max_tuples: usize = 1_000_000,
    max_derivations: usize = 2_000_000,
    max_events: usize = 4_000_000,
};
pub const DRedError = maintenance.MaintenanceError || error{ProvenanceLimitExceeded};
pub const DRedStats = struct {
    saturated: bool = true,
    initialized: bool = false,
    facts_applied: usize = 0,
    overdeleted: usize = 0,
    rederived: usize = 0,
    selected_changes: usize = 0,
    joins: usize = 0,
    derivations_checked: usize = 0,
    tuples: usize = 0,
    derivations: usize = 0,
    /// Reference initializer/fallback work, not partial DRed work.
    reference: maintenance.MaintenanceStats = .{},
};

const FLAG_BASE: u8 = 1 << 0;
const FLAG_AVAILABLE: u8 = 1 << 1;
const FLAG_ACTIVE: u8 = 1 << 2;
const FLAG_SYNTH: u8 = 1 << 3;

/// 28-byte compact tuple header; values live in flat `value_pool` and adjacency
/// edges live in flat `edge_pool` (with `incoming` linked intrusively via `Derivation`).
const Tuple = struct {
    table: u16,
    arity: u8,
    flags: u8 = 0,
    val_start: u32,
    supports: u32 = 0,
    depth: u32 = invalid,
    incoming_head: u32 = invalid,
    outgoing_head: u32 = invalid,
    negative_head: u32 = invalid,

    inline fn isBase(self: Tuple) bool {
        return (self.flags & FLAG_BASE) != 0;
    }
    inline fn isAvailable(self: Tuple) bool {
        return (self.flags & FLAG_AVAILABLE) != 0;
    }
    inline fn isActive(self: Tuple) bool {
        return (self.flags & FLAG_ACTIVE) != 0;
    }
    inline fn setBase(self: *Tuple, v: bool) void {
        if (v) self.flags |= FLAG_BASE else self.flags &= ~FLAG_BASE;
    }
    inline fn setAvailable(self: *Tuple, v: bool) void {
        if (v) self.flags |= FLAG_AVAILABLE else self.flags &= ~FLAG_AVAILABLE;
    }
    inline fn isSynth(self: Tuple) bool {
        return (self.flags & FLAG_SYNTH) != 0;
    }
    inline fn setActiveFlag(self: *Tuple, v: bool) void {
        if (v) self.flags |= FLAG_ACTIVE else self.flags &= ~FLAG_ACTIVE;
    }
    inline fn setSynth(self: *Tuple, v: bool) void {
        if (v) self.flags |= FLAG_SYNTH else self.flags &= ~FLAG_SYNTH;
    }
};

/// 20-byte compact derivation header; active bits live in `derivation_active` bitset
/// and premises/blockers live in flat `premise_pool`/`blocker_pool`.
const Derivation = struct {
    rule: u16,
    premise_len: u8,
    blocker_len: u8,
    head: u32,
    premise_start: u32,
    blocker_start: u32,
    next_incoming: u32 = invalid,
};

/// 8-byte flat intrusive pool node used for `edge_pool` and `col_pool`.
const PoolNode = struct {
    item: u32,
    next: u32,
};

/// 24-byte open-addressed linear-probed column-index bucket (`head == invalid` means empty).
const ColBucket = struct {
    table: u16 = 0,
    column: u8 = 0,
    _pad: u8 = 0,
    head: u32 = invalid,
    len: u32 = 0,
    value: Value = 0,
};

const FlatIdTable = struct {
    slots: []u32 = &.{},
    len: usize = 0,

    fn deinit(self: *FlatIdTable, a: Allocator) void {
        if (self.slots.len != 0) a.free(self.slots);
        self.* = .{};
    }

    fn clearRetainingCapacity(self: *FlatIdTable) void {
        if (self.slots.len != 0) @memset(self.slots, invalid);
        self.len = 0;
    }

    fn capacityBytes(self: *const FlatIdTable) usize {
        return self.slots.len * @sizeOf(u32);
    }
};

const ColIndex = struct {
    buckets: []ColBucket = &.{},
    len: usize = 0,

    fn deinit(self: *ColIndex, a: Allocator) void {
        if (self.buckets.len != 0) a.free(self.buckets);
        self.* = .{};
    }

    fn clearRetainingCapacity(self: *ColIndex) void {
        for (self.buckets) |*b| b.head = invalid;
        self.len = 0;
    }

    inline fn hashKey(table: u16, col: u8, val: Value) u64 {
        var h: u64 = (@as(u64, table) << 8) | @as(u64, col);
        h = (h ^ val) *% 0x9e3779b97f4a7c15;
        h ^= h >> 30;
        h *%= 0xbf58476d1ce4e5b9;
        return h ^ (h >> 27);
    }

    fn grow(self: *ColIndex, a: Allocator, min_cap: usize) Allocator.Error!void {
        var cap: usize = if (self.buckets.len == 0) 64 else self.buckets.len * 2;
        while (cap < min_cap) cap *= 2;
        const fresh = try a.alloc(ColBucket, cap);
        for (fresh) |*b| b.* = .{};
        const mask = cap - 1;
        for (self.buckets) |b| {
            if (b.head == invalid) continue;
            var pos = @as(usize, @truncate(hashKey(b.table, b.column, b.value))) & mask;
            while (fresh[pos].head != invalid) pos = (pos + 1) & mask;
            fresh[pos] = b;
        }
        if (self.buckets.len != 0) a.free(self.buckets);
        self.buckets = fresh;
    }

    fn ensureForInsert(self: *ColIndex, a: Allocator) Allocator.Error!void {
        if (self.buckets.len == 0 or (self.len + 1) * 3 > self.buckets.len * 2) {
            try self.grow(a, if (self.buckets.len == 0) 64 else self.buckets.len * 2);
        }
    }

    fn get(self: *const ColIndex, table: u16, col: u8, val: Value) ?ColBucket {
        if (self.buckets.len == 0) return null;
        const mask = self.buckets.len - 1;
        var pos = @as(usize, @truncate(hashKey(table, col, val))) & mask;
        while (true) {
            const b = self.buckets[pos];
            if (b.head == invalid) return null;
            if (b.table == table and b.column == col and b.value == val) return b;
            pos = (pos + 1) & mask;
        }
    }

    fn insertAssumeCapacity(self: *ColIndex, table: u16, col: u8, val: Value, pool_idx: u32, pool: []PoolNode) void {
        const mask = self.buckets.len - 1;
        var pos = @as(usize, @truncate(hashKey(table, col, val))) & mask;
        while (true) {
            const b = &self.buckets[pos];
            if (b.head == invalid) {
                b.* = .{ .table = table, .column = col, .head = pool_idx, .len = 1, .value = val };
                pool[pool_idx].next = invalid;
                self.len += 1;
                return;
            }
            if (b.table == table and b.column == col and b.value == val) {
                pool[pool_idx].next = b.head;
                b.head = pool_idx;
                b.len += 1;
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn capacityBytes(self: *const ColIndex) usize {
        return self.buckets.len * @sizeOf(ColBucket);
    }
};

inline fn mixHash(seed: u64, x: u64) u64 {
    var h = (seed ^ x) *% 0x9e3779b97f4a7c15;
    h ^= h >> 30;
    return h *% 0xbf58476d1ce4e5b9;
}

inline fn hashTupleValues(table: u16, values: []const Value) u64 {
    var h: u64 = mixHash(0x517cc1b727220a95, (@as(u64, table) << 8) | @as(u64, @intCast(values.len)));
    for (values) |v| h = mixHash(h, v);
    return h ^ (h >> 27);
}

inline fn hashDerivationKey(rule: u16, head: u32, premises: []const u32) u64 {
    var h: u64 = mixHash(0x2545f4914f6cdd1d, (@as(u64, rule) << 32) | @as(u64, head));
    for (premises) |p| h = mixHash(h, p);
    return h ^ (h >> 27);
}

const TupleKey = struct {
    table: u16,
    arity: u8,
    values: [max_arity]Value = .{0} ** max_arity,
};

pub const DRedMaintenance = struct {
    core: maintenance.Maintenance,
    config: DRedConfig,
    /// Per-table bitmask of columns actually queried by constants or join variables.
    indexed_cols: []u16 = &.{},
    has_functional_tables: bool = false,
    /// Flat tuple storage (`tuples` + contiguous `value_pool` + optional `group_next`).
    tuples: std.ArrayList(Tuple) = .empty,
    value_pool: std.ArrayList(Value) = .empty,
    tuple_index: FlatIdTable = .{},
    /// Functional-table (`n_keys < arity`) group chains; empty when all tables are sets.
    group_index: FlatIdTable = .{},
    group_next: std.ArrayList(u32) = .empty,
    /// Per-table row lists + flat open-addressed column index (`col_index` + `col_pool`).
    table_rows: []std.ArrayList(u32) = &.{},
    col_index: ColIndex = .{},
    col_pool: std.ArrayList(PoolNode) = .empty,
    /// Flat derivation storage + compact active bitset + flat edge/premise/blocker pools.
    derivations: std.ArrayList(Derivation) = .empty,
    derivation_active: std.ArrayList(u64) = .empty,
    premise_pool: std.ArrayList(u32) = .empty,
    blocker_pool: std.ArrayList(u32) = .empty,
    edge_pool: std.ArrayList(PoolNode) = .empty,
    derivation_index: FlatIdTable = .{},
    /// Work queues.
    deletions: std.ArrayList(u32) = .empty,
    refresh: std.ArrayList(u32) = .empty,
    activations: std.ArrayList(u32) = .empty,
    valid: bool = false,
    max_depth: u32 = invalid,

    pub fn init(db: *rel.Database, rules: []const rel.RelationalRule, config: DRedConfig) DRedError!DRedMaintenance {
        if (db.tables.items.len > std.math.maxInt(u16) or rules.len > std.math.maxInt(u16)) {
            return error.UnsupportedMaintenance;
        }
        var has_functional = false;
        // Set truth and algebraic semilattice policies (min/max/bit_or/bit_and/interval_meet/
        // interval_join/semilattice custom) have exact incremental DRed provenance & group folding.
        for (db.tables.items) |table| {
            if (table.spec.eq_sort_mask != 0) return error.UnsupportedMaintenance;
            if (table.spec.n_keys < table.spec.arity) {
                if (table.spec.arity != table.spec.n_keys + 1) return error.UnsupportedMaintenance;
                switch (table.spec.merge) {
                    .min, .max, .bit_or, .bit_and, .interval_meet, .interval_join => has_functional = true,
                    .custom => |cb| if (cb.is_semilattice) {
                        has_functional = true;
                    } else return error.UnsupportedMaintenance,
                    else => return error.UnsupportedMaintenance,
                }
            }
        }
        var core = try maintenance.Maintenance.init(db, rules, &.{}, config.facts);
        errdefer core.deinit();
        const n_tables = db.tables.items.len;
        const rows = try db.allocator.alloc(std.ArrayList(u32), n_tables);
        for (rows) |*row| row.* = .empty;
        errdefer db.allocator.free(rows);
        const col_masks = try db.allocator.alloc(u16, n_tables);
        @memset(col_masks, 0);
        // Only index columns that can actually be bound in Join.visit (constants or
        // variables occurring >= 2 times across a rule's positive query atoms).
        for (rules) |rule| {
            var var_occ: [rel.max_vars]u16 = .{0} ** rel.max_vars;
            for (rule.query.atoms) |atom| {
                for (atom.terms) |term| switch (term) {
                    .variable => |v| var_occ[v] +|= 1,
                    .constant => {},
                };
            }
            for (rule.query.atoms) |atom| {
                const ti = atom.table.index();
                for (atom.terms, 0..) |term, ci| switch (term) {
                    .constant => col_masks[ti] |= @as(u16, 1) << @as(u4, @intCast(ci)),
                    .variable => |v| if (var_occ[v] >= 2) {
                        col_masks[ti] |= @as(u16, 1) << @as(u4, @intCast(ci));
                    },
                };
            }
        }
        return .{
            .core = core,
            .config = config,
            .indexed_cols = col_masks,
            .has_functional_tables = has_functional,
            .table_rows = rows,
        };
    }

    inline fn allocator(self: *const DRedMaintenance) Allocator {
        return self.core.allocator;
    }

    /// Total heap bytes currently reserved by DRed's flat provenance structures.
    pub fn provenanceBytes(self: *const DRedMaintenance) usize {
        var total: usize = 0;
        total += self.indexed_cols.len * @sizeOf(u16);
        total += self.tuples.capacity * @sizeOf(Tuple);
        total += self.value_pool.capacity * @sizeOf(Value);
        total += self.tuple_index.capacityBytes();
        total += self.group_index.capacityBytes();
        total += self.group_next.capacity * @sizeOf(u32);
        total += self.table_rows.len * @sizeOf(std.ArrayList(u32));
        for (self.table_rows) |r| total += r.capacity * @sizeOf(u32);
        total += self.col_index.capacityBytes();
        total += self.col_pool.capacity * @sizeOf(PoolNode);
        total += self.derivations.capacity * @sizeOf(Derivation);
        total += self.derivation_active.capacity * @sizeOf(u64);
        total += self.premise_pool.capacity * @sizeOf(u32);
        total += self.blocker_pool.capacity * @sizeOf(u32);
        total += self.edge_pool.capacity * @sizeOf(PoolNode);
        total += self.derivation_index.capacityBytes();
        total += self.deletions.capacity * @sizeOf(u32);
        total += self.refresh.capacity * @sizeOf(u32);
        total += self.activations.capacity * @sizeOf(u32);
        return total;
    }

    fn clear(self: *DRedMaintenance) void {
        self.tuples.clearRetainingCapacity();
        self.value_pool.clearRetainingCapacity();
        self.tuple_index.clearRetainingCapacity();
        self.group_index.clearRetainingCapacity();
        self.group_next.clearRetainingCapacity();
        for (self.table_rows) |*row| row.clearRetainingCapacity();
        self.col_index.clearRetainingCapacity();
        self.col_pool.clearRetainingCapacity();
        self.derivations.clearRetainingCapacity();
        self.derivation_active.clearRetainingCapacity();
        self.premise_pool.clearRetainingCapacity();
        self.blocker_pool.clearRetainingCapacity();
        self.edge_pool.clearRetainingCapacity();
        self.derivation_index.clearRetainingCapacity();
        self.deletions.clearRetainingCapacity();
        self.refresh.clearRetainingCapacity();
        self.activations.clearRetainingCapacity();
        self.valid = false;
    }

    pub fn deinit(self: *DRedMaintenance) void {
        const a = self.allocator();
        self.tuples.deinit(a);
        self.value_pool.deinit(a);
        self.tuple_index.deinit(a);
        self.group_index.deinit(a);
        self.group_next.deinit(a);
        for (self.table_rows) |*row| row.deinit(a);
        a.free(self.table_rows);
        a.free(self.indexed_cols);
        self.col_index.deinit(a);
        self.col_pool.deinit(a);
        self.derivations.deinit(a);
        self.derivation_active.deinit(a);
        self.premise_pool.deinit(a);
        self.blocker_pool.deinit(a);
        self.edge_pool.deinit(a);
        self.derivation_index.deinit(a);
        self.deletions.deinit(a);
        self.refresh.deinit(a);
        self.activations.deinit(a);
        self.core.deinit();
        self.* = undefined;
    }

    pub fn insertFact(self: *DRedMaintenance, table: TableId, row: []const Value) DRedError!bool {
        return self.core.insertFact(table, row);
    }
    pub fn retractFact(self: *DRedMaintenance, table: TableId, keys: []const Value) DRedError!bool {
        return self.core.retractFact(table, keys);
    }
    pub fn updateFact(self: *DRedMaintenance, table: TableId, keys: []const Value, row: []const Value) DRedError!bool {
        return self.core.updateFact(table, keys, row);
    }
    pub fn compact(self: *DRedMaintenance) void {
        self.core.compact();
        self.valid = false;
    }

    inline fn tupleValues(self: *const DRedMaintenance, id: u32) []const Value {
        const t = self.tuples.items[id];
        return self.value_pool.items[t.val_start .. t.val_start + t.arity];
    }

    inline fn tupleKeySlice(self: *const DRedMaintenance, id: u32) []const Value {
        const t = self.tuples.items[id];
        const n_keys = self.core.db.tables.items[t.table].spec.n_keys;
        return self.value_pool.items[t.val_start .. t.val_start + n_keys];
    }

    inline fn derivationPremises(self: *const DRedMaintenance, sid: u32) []const u32 {
        const d = self.derivations.items[sid];
        return self.premise_pool.items[d.premise_start .. d.premise_start + d.premise_len];
    }

    inline fn derivationBlockers(self: *const DRedMaintenance, sid: u32) []const u32 {
        const d = self.derivations.items[sid];
        return self.blocker_pool.items[d.blocker_start .. d.blocker_start + d.blocker_len];
    }

    inline fn isDerivationActive(self: *const DRedMaintenance, sid: u32) bool {
        return (self.derivation_active.items[sid >> 6] & (@as(u64, 1) << @as(u6, @truncate(sid)))) != 0;
    }

    inline fn setDerivationActive(self: *DRedMaintenance, sid: u32, active: bool) void {
        const word = &self.derivation_active.items[sid >> 6];
        const bit = @as(u64, 1) << @as(u6, @truncate(sid));
        if (active) word.* |= bit else word.* &= ~bit;
    }

    fn lookupTuple(self: *const DRedMaintenance, table: u16, values: []const Value) ?u32 {
        if (self.tuple_index.slots.len == 0) return null;
        const mask = self.tuple_index.slots.len - 1;
        var pos = @as(usize, @truncate(hashTupleValues(table, values))) & mask;
        while (true) {
            const id = self.tuple_index.slots[pos];
            if (id == invalid) return null;
            const t = self.tuples.items[id];
            if (t.table == table and t.arity == values.len and std.mem.eql(Value, self.value_pool.items[t.val_start .. t.val_start + t.arity], values)) {
                return id;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn growTupleIndex(self: *DRedMaintenance) Allocator.Error!void {
        const a = self.allocator();
        const cap: usize = if (self.tuple_index.slots.len == 0) 64 else self.tuple_index.slots.len * 2;
        const fresh = try a.alloc(u32, cap);
        @memset(fresh, invalid);
        const mask = cap - 1;
        for (self.tuple_index.slots) |id| {
            if (id == invalid) continue;
            const t = self.tuples.items[id];
            var pos = @as(usize, @truncate(hashTupleValues(t.table, self.value_pool.items[t.val_start .. t.val_start + t.arity]))) & mask;
            while (fresh[pos] != invalid) pos = (pos + 1) & mask;
            fresh[pos] = id;
        }
        if (self.tuple_index.slots.len != 0) a.free(self.tuple_index.slots);
        self.tuple_index.slots = fresh;
    }

    fn insertTupleIndexAssumeCapacity(self: *DRedMaintenance, id: u32) void {
        const t = self.tuples.items[id];
        const mask = self.tuple_index.slots.len - 1;
        var pos = @as(usize, @truncate(hashTupleValues(t.table, self.value_pool.items[t.val_start .. t.val_start + t.arity]))) & mask;
        while (self.tuple_index.slots[pos] != invalid) pos = (pos + 1) & mask;
        self.tuple_index.slots[pos] = id;
        self.tuple_index.len += 1;
    }

    fn lookupGroup(self: *const DRedMaintenance, table: u16, keys: []const Value) ?u32 {
        if (self.group_index.slots.len == 0) return null;
        const mask = self.group_index.slots.len - 1;
        var pos = @as(usize, @truncate(hashTupleValues(table, keys))) & mask;
        while (true) {
            const head = self.group_index.slots[pos];
            if (head == invalid) return null;
            const t = self.tuples.items[head];
            if (t.table == table and std.mem.eql(Value, self.value_pool.items[t.val_start .. t.val_start + keys.len], keys)) {
                return head;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn growGroupIndex(self: *DRedMaintenance) Allocator.Error!void {
        const a = self.allocator();
        const cap: usize = if (self.group_index.slots.len == 0) 64 else self.group_index.slots.len * 2;
        const fresh = try a.alloc(u32, cap);
        @memset(fresh, invalid);
        const mask = cap - 1;
        for (self.group_index.slots) |head| {
            if (head == invalid) continue;
            const t = self.tuples.items[head];
            const n_keys = self.core.db.tables.items[t.table].spec.n_keys;
            var pos = @as(usize, @truncate(hashTupleValues(t.table, self.value_pool.items[t.val_start .. t.val_start + n_keys]))) & mask;
            while (fresh[pos] != invalid) pos = (pos + 1) & mask;
            fresh[pos] = head;
        }
        if (self.group_index.slots.len != 0) a.free(self.group_index.slots);
        self.group_index.slots = fresh;
    }

    fn insertGroupAssumeCapacity(self: *DRedMaintenance, id: u32, table: u16, keys: []const Value) void {
        const mask = self.group_index.slots.len - 1;
        var pos = @as(usize, @truncate(hashTupleValues(table, keys))) & mask;
        while (true) {
            const head = self.group_index.slots[pos];
            if (head == invalid) {
                self.group_index.slots[pos] = id;
                self.group_next.items[id] = invalid;
                self.group_index.len += 1;
                return;
            }
            const t = self.tuples.items[head];
            if (t.table == table and std.mem.eql(Value, self.value_pool.items[t.val_start .. t.val_start + keys.len], keys)) {
                self.group_next.items[id] = head;
                self.group_index.slots[pos] = id;
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn lookupDerivation(self: *const DRedMaintenance, rule: u16, head: u32, premises: []const u32) ?u32 {
        if (self.derivation_index.slots.len == 0) return null;
        const mask = self.derivation_index.slots.len - 1;
        var pos = @as(usize, @truncate(hashDerivationKey(rule, head, premises))) & mask;
        while (true) {
            const sid = self.derivation_index.slots[pos];
            if (sid == invalid) return null;
            const d = self.derivations.items[sid];
            if (d.rule == rule and d.head == head and d.premise_len == premises.len and std.mem.eql(u32, self.premise_pool.items[d.premise_start .. d.premise_start + d.premise_len], premises)) {
                return sid;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn growDerivationIndex(self: *DRedMaintenance) Allocator.Error!void {
        const a = self.allocator();
        const cap: usize = if (self.derivation_index.slots.len == 0) 64 else self.derivation_index.slots.len * 2;
        const fresh = try a.alloc(u32, cap);
        @memset(fresh, invalid);
        const mask = cap - 1;
        for (self.derivation_index.slots) |sid| {
            if (sid == invalid) continue;
            const d = self.derivations.items[sid];
            var pos = @as(usize, @truncate(hashDerivationKey(d.rule, d.head, self.premise_pool.items[d.premise_start .. d.premise_start + d.premise_len]))) & mask;
            while (fresh[pos] != invalid) pos = (pos + 1) & mask;
            fresh[pos] = sid;
        }
        if (self.derivation_index.slots.len != 0) a.free(self.derivation_index.slots);
        self.derivation_index.slots = fresh;
    }

    fn insertDerivationIndexAssumeCapacity(self: *DRedMaintenance, sid: u32) void {
        const d = self.derivations.items[sid];
        const mask = self.derivation_index.slots.len - 1;
        var pos = @as(usize, @truncate(hashDerivationKey(d.rule, d.head, self.premise_pool.items[d.premise_start .. d.premise_start + d.premise_len]))) & mask;
        while (self.derivation_index.slots[pos] != invalid) pos = (pos + 1) & mask;
        self.derivation_index.slots[pos] = sid;
        self.derivation_index.len += 1;
    }

    fn getTuple(self: *DRedMaintenance, table: u16, values: []const Value) DRedError!u32 {
        if (self.lookupTuple(table, values)) |id| return id;
        if ((self.config.max_tuples != 0 and self.tuples.items.len >= self.config.max_tuples) or self.tuples.items.len >= invalid) {
            return error.ProvenanceLimitExceeded;
        }
        const a = self.allocator();
        const spec = self.core.db.tables.items[table].spec;
        const is_func = spec.n_keys < spec.arity;
        const mask = self.indexed_cols[table];
        const indexed_count: usize = @popCount(mask);

        if (self.tuple_index.slots.len == 0 or (self.tuple_index.len + 1) * 3 > self.tuple_index.slots.len * 2) {
            try self.growTupleIndex();
        }
        if (is_func and (self.group_index.slots.len == 0 or (self.group_index.len + 1) * 3 > self.group_index.slots.len * 2)) {
            try self.growGroupIndex();
        }
        try self.tuples.ensureUnusedCapacity(a, 1);
        try self.value_pool.ensureUnusedCapacity(a, values.len);
        if (self.has_functional_tables) try self.group_next.ensureUnusedCapacity(a, 1);
        try self.table_rows[table].ensureUnusedCapacity(a, 1);
        if (indexed_count != 0) {
            try self.col_pool.ensureUnusedCapacity(a, indexed_count);
            while (self.col_index.buckets.len == 0 or (self.col_index.len + indexed_count) * 3 > self.col_index.buckets.len * 2) {
                try self.col_index.grow(a, @max(@as(usize, 64), (self.col_index.len + indexed_count) * 2));
            }
        }

        const id: u32 = @intCast(self.tuples.items.len);
        const val_start: u32 = @intCast(self.value_pool.items.len);
        self.value_pool.appendSliceAssumeCapacity(values);
        self.tuples.appendAssumeCapacity(.{ .table = table, .arity = @intCast(values.len), .val_start = val_start });
        if (self.has_functional_tables) self.group_next.appendAssumeCapacity(invalid);
        self.insertTupleIndexAssumeCapacity(id);
        self.table_rows[table].appendAssumeCapacity(id);
        if (is_func) self.insertGroupAssumeCapacity(id, table, self.value_pool.items[val_start .. val_start + spec.n_keys]);
        if (mask != 0) {
            for (values, 0..) |value, col| {
                if ((mask & (@as(u16, 1) << @as(u4, @intCast(col)))) == 0) continue;
                const p_idx: u32 = @intCast(self.col_pool.items.len);
                self.col_pool.appendAssumeCapacity(.{ .item = id, .next = invalid });
                self.col_index.insertAssumeCapacity(table, @intCast(col), value, p_idx, self.col_pool.items);
            }
        }
        return id;
    }

    fn ready(self: *const DRedMaintenance, sid: u32) bool {
        const d = self.derivations.items[sid];
        const head_table = self.tuples.items[d.head].table;
        const premises = self.premise_pool.items[d.premise_start .. d.premise_start + d.premise_len];
        for (premises, 0..) |premise, ai| {
            const tuple = self.tuples.items[premise];
            const table = self.core.db.tables.items[tuple.table];
            const self_lattice = table.spec.n_keys < table.spec.arity and tuple.table == head_table and self.core.rules[d.rule].query.atoms[ai].table.index() == tuple.table;
            const is_selective_order = (table.spec.merge == .min or table.spec.merge == .max);
            // Same-table recursive lattice proofs retain subsumed monotone intermediate
            // values (either raw available candidates or monotonically subsumed folded
            // aggregates), while cross-table joins fire strictly on the active winner.
            const premise_ok = if (self_lattice)
                (if (is_selective_order) tuple.isAvailable() else (tuple.isActive() or tuple.isAvailable() or tuple.isSynth()))
            else
                tuple.isActive();
            if (!premise_ok) return false;
        }
        const blockers = self.blocker_pool.items[d.blocker_start .. d.blocker_start + d.blocker_len];
        for (blockers) |blocker| if (self.tuples.items[blocker].isActive()) return false;
        return true;
    }

    fn enqueueRefresh(self: *DRedMaintenance, id: u32) Allocator.Error!void {
        const a = self.allocator();
        var cur = self.tuples.items[id].outgoing_head;
        while (cur != invalid) {
            const node = self.edge_pool.items[cur];
            try self.refresh.append(a, node.item);
            cur = node.next;
        }
        cur = self.tuples.items[id].negative_head;
        while (cur != invalid) {
            const node = self.edge_pool.items[cur];
            try self.refresh.append(a, node.item);
            cur = node.next;
        }
    }

    fn setActive(self: *DRedMaintenance, id: u32, active: bool, keep_self_recursive: bool, stats: *DRedStats) DRedError!void {
        if (self.tuples.items[id].isActive() == active) return;
        const a = self.allocator();
        try self.enqueueRefresh(id);
        if (active) {
            try self.activations.append(a, id);
        } else {
            const t_table = self.tuples.items[id].table;
            const spec = self.core.db.tables.items[t_table].spec;
            var cur = self.tuples.items[id].outgoing_head;
            while (cur != invalid) {
                const node = self.edge_pool.items[cur];
                const head = self.derivations.items[node.item].head;
                cur = node.next;
                if (keep_self_recursive and spec.n_keys < spec.arity and self.tuples.items[head].table == t_table) continue;
                try self.deletions.append(a, head);
            }
        }
        self.tuples.items[id].setActiveFlag(active);
        stats.selected_changes += 1;
    }

    /// Fast O(1) selection for set tables (no group lookup) and intrusive chain
    /// selection for functional `min`/`max` tables.
    fn selectForTuple(self: *DRedMaintenance, id: u32, stats: *DRedStats) DRedError!void {
        const t = self.tuples.items[id];
        const spec = self.core.db.tables.items[t.table].spec;
        if (spec.n_keys == spec.arity) {
            const avail = t.isAvailable();
            const act = t.isActive();
            if (avail == act) return;
            const vals = self.value_pool.items[t.val_start .. t.val_start + t.arity];
            if (avail) {
                const table = self.core.db.getTableMut(@enumFromInt(t.table));
                const policy = table.spec.merge;
                table.spec.merge = .overwrite;
                defer table.spec.merge = policy;
                _ = try self.core.db.insert(@enumFromInt(t.table), vals);
                try self.setActive(id, true, false, stats);
            } else {
                try self.setActive(id, false, false, stats);
                _ = self.core.db.deleteKey(@enumFromInt(t.table), vals);
            }
            return;
        }
        var kbuf: [max_arity]Value = undefined;
        @memcpy(kbuf[0..spec.n_keys], self.value_pool.items[t.val_start .. t.val_start + spec.n_keys]);
        try self.selectGroup(t.table, kbuf[0..spec.n_keys], stats);
    }

    fn selectGroup(self: *DRedMaintenance, table_idx: u16, keys: []const Value, stats: *DRedStats) DRedError!void {
        const head = self.lookupGroup(table_idx, keys) orelse return;
        const spec = self.core.db.tables.items[table_idx].spec;
        const is_selective_order = (spec.merge == .min or spec.merge == .max);
        var previous: ?u32 = null;
        var winner: ?u32 = null;
        var folded_val: Value = 0;
        var folded_depth: u32 = 0;
        var has_cand = false;
        var cur = head;
        while (cur != invalid) : (cur = self.group_next.items[cur]) {
            const tuple = self.tuples.items[cur];
            if (tuple.isActive()) previous = cur;
            if (!tuple.isAvailable()) continue;
            const value = self.value_pool.items[tuple.val_start + spec.n_keys];
            if (is_selective_order) {
                if (winner == null) {
                    winner = cur;
                } else {
                    const old = self.value_pool.items[self.tuples.items[winner.?].val_start + spec.n_keys];
                    const better = if (spec.merge == .min) value < old else value > old;
                    if (better) winner = cur;
                }
            } else {
                if (!has_cand) {
                    folded_val = value;
                    folded_depth = tuple.depth;
                    has_cand = true;
                    winner = cur;
                } else {
                    folded_val = rel.applySemilatticeMerge(spec.merge, folded_val, value, &self.core.db.uf);
                    if (tuple.depth != invalid) folded_depth = @max(folded_depth, tuple.depth);
                }
            }
        }
        if (!is_selective_order and has_cand) {
            const cur_w_val = self.value_pool.items[self.tuples.items[winner.?].val_start + spec.n_keys];
            if (cur_w_val != folded_val) {
                var fvals: [max_arity]Value = undefined;
                @memcpy(fvals[0..spec.n_keys], keys[0..spec.n_keys]);
                fvals[spec.n_keys] = folded_val;
                const synth = try self.getTuple(table_idx, fvals[0..spec.arity]);
                if (!self.tuples.items[synth].isAvailable()) {
                    self.tuples.items[synth].setSynth(true);
                    self.tuples.items[synth].depth = folded_depth;
                }
                winner = synth;
            }
        }
        if (previous == winner) return;
        if (previous) |pid| {
            const monotone_upgrade = blk: {
                if (is_selective_order) break :blk true;
                const wid = winner orelse break :blk false;
                const pv = self.value_pool.items[self.tuples.items[pid].val_start + spec.n_keys];
                const wv = self.value_pool.items[self.tuples.items[wid].val_start + spec.n_keys];
                break :blk rel.applySemilatticeMerge(spec.merge, pv, wv, &self.core.db.uf) == wv;
            };
            if (!monotone_upgrade) self.tuples.items[pid].setSynth(false);
            try self.setActive(pid, false, monotone_upgrade, stats);
        }
        if (winner) |wid| {
            const wt = self.tuples.items[wid];
            const vals = self.value_pool.items[wt.val_start .. wt.val_start + wt.arity];
            // Exact selected/folded replacement, not another irreversible lattice join.
            const table = self.core.db.getTableMut(@enumFromInt(wt.table));
            const policy = table.spec.merge;
            table.spec.merge = .overwrite;
            defer table.spec.merge = policy;
            _ = try self.core.db.insert(@enumFromInt(wt.table), vals);
            try self.setActive(wid, true, false, stats);
        } else {
            _ = self.core.db.deleteKey(@enumFromInt(table_idx), keys);
        }
    }

    fn record(
        self: *DRedMaintenance,
        rule: u16,
        head_table: u16,
        head_vals: []const Value,
        premises: []const u32,
        blocker_keys: []const TupleKey,
    ) DRedError!void {
        const head = try self.getTuple(head_table, head_vals);
        if (self.lookupDerivation(rule, head, premises)) |sid| {
            try self.refresh.append(self.allocator(), sid);
            return;
        }
        if ((self.config.max_derivations != 0 and self.derivations.items.len >= self.config.max_derivations) or self.derivations.items.len >= invalid) {
            return error.ProvenanceLimitExceeded;
        }
        const a = self.allocator();
        var stack_blockers: [8]u32 = undefined;
        var heap_blockers: ?[]u32 = null;
        defer if (heap_blockers) |hb| a.free(hb);
        const blocker_ids: []u32 = if (blocker_keys.len <= stack_blockers.len)
            stack_blockers[0..blocker_keys.len]
        else blk: {
            const hb = try a.alloc(u32, blocker_keys.len);
            heap_blockers = hb;
            break :blk hb;
        };
        for (blocker_keys, 0..) |bk, i| {
            blocker_ids[i] = try self.getTuple(bk.table, bk.values[0..bk.arity]);
        }

        const sid: u32 = @intCast(self.derivations.items.len);
        const words_needed = (@as(usize, sid) + 64) >> 6;
        if (self.derivation_active.items.len < words_needed) {
            try self.derivation_active.ensureTotalCapacity(a, words_needed);
        }
        if (self.derivation_index.slots.len == 0 or (self.derivation_index.len + 1) * 3 > self.derivation_index.slots.len * 2) {
            try self.growDerivationIndex();
        }

        var uniq_edges: usize = 0;
        for (premises, 0..) |pid, i| {
            if (std.mem.indexOfScalar(u32, premises[0..i], pid) == null) uniq_edges += 1;
        }
        for (blocker_ids, 0..) |pid, i| {
            if (std.mem.indexOfScalar(u32, blocker_ids[0..i], pid) == null) uniq_edges += 1;
        }

        try self.derivations.ensureUnusedCapacity(a, 1);
        try self.premise_pool.ensureUnusedCapacity(a, premises.len);
        try self.blocker_pool.ensureUnusedCapacity(a, blocker_ids.len);
        try self.edge_pool.ensureUnusedCapacity(a, uniq_edges);
        try self.refresh.ensureUnusedCapacity(a, 1);

        while (self.derivation_active.items.len < words_needed) {
            self.derivation_active.appendAssumeCapacity(0);
        }
        const p_start: u32 = @intCast(self.premise_pool.items.len);
        self.premise_pool.appendSliceAssumeCapacity(premises);
        const b_start: u32 = @intCast(self.blocker_pool.items.len);
        self.blocker_pool.appendSliceAssumeCapacity(blocker_ids);

        const prev_inc = self.tuples.items[head].incoming_head;
        self.derivations.appendAssumeCapacity(.{
            .rule = rule,
            .premise_len = @intCast(premises.len),
            .blocker_len = @intCast(blocker_ids.len),
            .head = head,
            .premise_start = p_start,
            .blocker_start = b_start,
            .next_incoming = prev_inc,
        });
        self.tuples.items[head].incoming_head = sid;
        self.insertDerivationIndexAssumeCapacity(sid);

        for (premises, 0..) |pid, i| {
            if (std.mem.indexOfScalar(u32, premises[0..i], pid) == null) {
                const e_idx: u32 = @intCast(self.edge_pool.items.len);
                self.edge_pool.appendAssumeCapacity(.{ .item = sid, .next = self.tuples.items[pid].outgoing_head });
                self.tuples.items[pid].outgoing_head = e_idx;
            }
        }
        for (blocker_ids, 0..) |pid, i| {
            if (std.mem.indexOfScalar(u32, blocker_ids[0..i], pid) == null) {
                const e_idx: u32 = @intCast(self.edge_pool.items.len);
                self.edge_pool.appendAssumeCapacity(.{ .item = sid, .next = self.tuples.items[pid].negative_head });
                self.tuples.items[pid].negative_head = e_idx;
            }
        }
        self.refresh.appendAssumeCapacity(sid);
    }

    fn actionValue(term: rel.ActionTerm, bindings: []const Value) Value {
        return switch (term) {
            .variable => |v| bindings[v],
            .constant => |v| v,
            .add_vars => |vs| bindings[vs[0]] +| bindings[vs[1]],
            .add_var_const => |v| bindings[v.variable] +| v.delta,
            .min_vars => |vs| @min(bindings[vs[0]], bindings[vs[1]]),
            .max_vars => |vs| @max(bindings[vs[0]], bindings[vs[1]]),
            .bit_or_vars => |vs| bindings[vs[0]] | bindings[vs[1]],
            .bit_and_vars => |vs| bindings[vs[0]] & bindings[vs[1]],
            .interval_join_vars => |vs| rel.intervalJoin(bindings[vs[0]], bindings[vs[1]]),
            .interval_meet_vars => |vs| rel.intervalMeet(bindings[vs[0]], bindings[vs[1]]),
            .interval_add_vars => |vs| rel.intervalAdd(bindings[vs[0]], bindings[vs[1]]),
            .fresh_id => unreachable,
        };
    }

    const IterSource = union(enum) {
        single: u32,
        table: struct { table: u16, limit: usize },
        col_chain: u32,
        empty,
    };

    const Join = struct {
        owner: *DRedMaintenance,
        rule: *const rel.RelationalRule,
        rule_index: u16,
        stats: *DRedStats,
        fixed_atom: ?usize = null,
        fixed_tuple: u32 = invalid,

        fn visit(self: *Join, selected: u16, bindings: [rel.max_vars]Value, bound: [rel.max_vars]bool, premises: [max_arity]u32) DRedError!void {
            if (@popCount(selected) == self.rule.query.atoms.len) {
                for (self.rule.query.filters) |filter| {
                    const l = bindings[filter.lhs_var];
                    const r = bindings[filter.rhs_var];
                    if (!switch (filter.op) {
                        .eq => l == r,
                        .neq => l != r,
                        .lt => l < r,
                        .le => l <= r,
                    }) return;
                }
                const n_not = self.rule.query.not_in.len;
                var stack_bk: [8]TupleKey = undefined;
                var heap_bk: ?[]TupleKey = null;
                defer if (heap_bk) |hb| self.owner.allocator().free(hb);
                const blockers: []TupleKey = if (n_not <= stack_bk.len)
                    stack_bk[0..n_not]
                else blk: {
                    const hb = try self.owner.allocator().alloc(TupleKey, n_not);
                    heap_bk = hb;
                    break :blk hb;
                };
                for (self.rule.query.not_in, 0..) |atom, i| {
                    blockers[i] = .{ .table = @intCast(atom.table.index()), .arity = @intCast(atom.terms.len) };
                    for (atom.terms, 0..) |term, col| blockers[i].values[col] = switch (term) {
                        .constant => |v| v,
                        .variable => |v| bindings[v],
                    };
                }
                var head_vals: [max_arity]Value = undefined;
                for (self.rule.actions) |action| {
                    const ins = action.insert;
                    for (ins.args, 0..) |arg, col| head_vals[col] = actionValue(arg, &bindings);
                    self.stats.joins += 1;
                    try self.owner.record(
                        self.rule_index,
                        @intCast(ins.table.index()),
                        head_vals[0..ins.args.len],
                        premises[0..self.rule.query.atoms.len],
                        blockers,
                    );
                }
                return;
            }
            var atom_index: usize = 0;
            var best_source: IterSource = .empty;
            var best_len: usize = std.math.maxInt(usize);
            var have = false;
            for (self.rule.query.atoms, 0..) |atom, ai| {
                if (selected & (@as(u16, 1) << @as(u4, @intCast(ai))) != 0) continue;
                const ti: u16 = @intCast(atom.table.index());
                var source: IterSource = .{ .table = .{ .table = ti, .limit = self.owner.table_rows[ti].items.len } };
                var len: usize = self.owner.table_rows[ti].items.len;
                if (self.fixed_atom != null and self.fixed_atom.? == ai) {
                    source = .{ .single = self.fixed_tuple };
                    len = 1;
                } else {
                    for (atom.terms, 0..) |term, ci| {
                        const value: ?Value = switch (term) {
                            .constant => |v| v,
                            .variable => |v| if (bound[v]) bindings[v] else null,
                        };
                        if (value) |v| {
                            if (self.owner.col_index.get(ti, @intCast(ci), v)) |bucket| {
                                if (bucket.len < len) {
                                    source = .{ .col_chain = bucket.head };
                                    len = bucket.len;
                                }
                            } else {
                                source = .empty;
                                len = 0;
                                break;
                            }
                        }
                    }
                }
                if (!have or len < best_len) {
                    atom_index = ai;
                    best_source = source;
                    best_len = len;
                    have = true;
                    if (best_len == 0) break;
                }
            }
            if (best_len == 0) return;

            switch (best_source) {
                .empty => return,
                .single => |id| try self.stepCandidate(atom_index, id, selected, bindings, bound, premises),
                .table => |tr| {
                    var idx: usize = 0;
                    while (idx < tr.limit) : (idx += 1) {
                        const id = self.owner.table_rows[tr.table].items[idx];
                        try self.stepCandidate(atom_index, id, selected, bindings, bound, premises);
                    }
                },
                .col_chain => |head| {
                    var cur = head;
                    while (cur != invalid) {
                        const node = self.owner.col_pool.items[cur];
                        cur = node.next;
                        try self.stepCandidate(atom_index, node.item, selected, bindings, bound, premises);
                    }
                },
            }
        }

        fn stepCandidate(
            self: *Join,
            atom_index: usize,
            id: u32,
            selected: u16,
            bindings: [rel.max_vars]Value,
            bound: [rel.max_vars]bool,
            premises: [max_arity]u32,
        ) DRedError!void {
            const tuple = self.owner.tuples.items[id];
            if (!tuple.isActive()) return;
            const vals = self.owner.value_pool.items[tuple.val_start .. tuple.val_start + tuple.arity];
            const atom = self.rule.query.atoms[atom_index];
            var next_bindings = bindings;
            var next_bound = bound;
            for (atom.terms, 0..) |term, ci| switch (term) {
                .constant => |v| {
                    if (v != vals[ci]) return;
                },
                .variable => |v| {
                    if (next_bound[v] and next_bindings[v] != vals[ci]) return;
                    next_bound[v] = true;
                    next_bindings[v] = vals[ci];
                },
            };
            var next_premises = premises;
            next_premises[atom_index] = id;
            try self.visit(selected | (@as(u16, 1) << @as(u4, @intCast(atom_index))), next_bindings, next_bound, next_premises);
        }
    };

    fn matches(self: *DRedMaintenance, activated: ?u32, stats: *DRedStats) DRedError!void {
        if (activated) |id| {
            const tid = self.tuples.items[id].table;
            var relevant = false;
            for (self.core.rules) |rule| {
                for (rule.query.atoms) |atom| {
                    if (atom.table.index() == tid) relevant = true;
                }
            }
            if (!relevant) return;
        }
        for (self.core.rules, 0..) |*rule, ri| {
            var join = Join{
                .owner = self,
                .rule = rule,
                .rule_index = @intCast(ri),
                .stats = stats,
            };
            if (activated) |id| {
                const tid = self.tuples.items[id].table;
                for (rule.query.atoms, 0..) |atom, ai| {
                    if (atom.table.index() != tid) continue;
                    join.fixed_atom = ai;
                    join.fixed_tuple = id;
                    try join.visit(0, .{0} ** rel.max_vars, .{false} ** rel.max_vars, .{invalid} ** max_arity);
                }
            } else {
                try join.visit(0, .{0} ** rel.max_vars, .{false} ** rel.max_vars, .{invalid} ** max_arity);
            }
        }
    }

    fn overdelete(self: *DRedMaintenance, id: u32, stats: *DRedStats) DRedError!void {
        if (self.tuples.items[id].isBase() or !self.tuples.items[id].isAvailable()) return;
        self.tuples.items[id].depth = invalid;
        self.tuples.items[id].setAvailable(false);
        const a = self.allocator();
        stats.overdeleted += 1;
        // Disable ALL incoming supports, not merely those already known dead.
        // Grounded alternatives are rechecked only after the delete frontier drains.
        var inc = self.tuples.items[id].incoming_head;
        while (inc != invalid) {
            if (self.isDerivationActive(inc)) {
                self.setDerivationActive(inc, false);
                self.tuples.items[id].supports -= 1;
            }
            try self.refresh.append(a, inc);
            inc = self.derivations.items[inc].next_incoming;
        }
        var out = self.tuples.items[id].outgoing_head;
        while (out != invalid) {
            const node = self.edge_pool.items[out];
            out = node.next;
            try self.refresh.append(a, node.item);
            try self.deletions.append(a, self.derivations.items[node.item].head);
        }
        // For folded semilattice tables (bit_or, interval_join, custom), losing any
        // candidate in a key group invalidates all synthesized folded aggregates in
        // that group so cyclic self-supporting ghosts are completely wiped before rederivation.
        const t = self.tuples.items[id];
        const spec = self.core.db.tables.items[t.table].spec;
        if (spec.n_keys < spec.arity and spec.merge != .min and spec.merge != .max) {
            var kbuf: [max_arity]Value = undefined;
            @memcpy(kbuf[0..spec.n_keys], self.value_pool.items[t.val_start .. t.val_start + spec.n_keys]);
            if (self.lookupGroup(t.table, kbuf[0..spec.n_keys])) |ghead| {
                var cur = ghead;
                while (cur != invalid) : (cur = self.group_next.items[cur]) {
                    if (!self.tuples.items[cur].isSynth()) continue;
                    self.tuples.items[cur].setSynth(false);
                    self.tuples.items[cur].depth = invalid;
                    var sout = self.tuples.items[cur].outgoing_head;
                    while (sout != invalid) {
                        const snode = self.edge_pool.items[sout];
                        sout = snode.next;
                        try self.refresh.append(a, snode.item);
                        try self.deletions.append(a, self.derivations.items[snode.item].head);
                    }
                }
            }
        }
        try self.selectForTuple(id, stats);
    }

    fn checkSupport(self: *DRedMaintenance, sid: u32, stats: *DRedStats) DRedError!void {
        stats.derivations_checked += 1;
        const was_active = self.isDerivationActive(sid);
        const is_ready = self.ready(sid);
        if (is_ready == was_active) return;
        const d = self.derivations.items[sid];
        var depth: u32 = 0;
        if (is_ready) {
            for (self.premise_pool.items[d.premise_start .. d.premise_start + d.premise_len]) |premise| {
                depth = @max(depth, self.tuples.items[premise].depth);
            }
            depth +|= 1;
            if (!self.tuples.items[d.head].isAvailable() and depth > self.max_depth) {
                stats.saturated = false;
                return;
            }
        }
        self.setDerivationActive(sid, is_ready);
        if (is_ready) {
            self.tuples.items[d.head].supports += 1;
            self.tuples.items[d.head].depth = @min(self.tuples.items[d.head].depth, depth);
            if (!self.tuples.items[d.head].isAvailable()) {
                self.tuples.items[d.head].setAvailable(true);
                stats.rederived += 1;
                try self.enqueueRefresh(d.head);
                try self.selectForTuple(d.head, stats);
            }
        } else {
            self.tuples.items[d.head].supports -= 1;
            if (!self.tuples.items[d.head].isBase() and self.tuples.items[d.head].isAvailable()) {
                try self.deletions.append(self.allocator(), d.head);
            }
        }
    }

    fn settle(self: *DRedMaintenance, stats: *DRedStats) DRedError!void {
        var activation_index: usize = 0;
        var events: usize = 0;
        while (self.deletions.items.len != 0 or self.refresh.items.len != 0 or activation_index < self.activations.items.len) {
            events += 1;
            if (self.config.max_events != 0 and events > self.config.max_events) return error.ProvenanceLimitExceeded;
            if (self.deletions.pop()) |id| {
                try self.overdelete(id, stats);
                continue;
            }
            if (self.refresh.pop()) |sid| {
                try self.checkSupport(sid, stats);
                continue;
            }
            const id = self.activations.items[activation_index];
            activation_index += 1;
            if (self.tuples.items[id].isActive()) try self.matches(id, stats);
        }
        self.activations.clearRetainingCapacity();
    }

    fn initialize(self: *DRedMaintenance, max_iters: usize, stats: *DRedStats) DRedError!void {
        self.clear();
        const reset = try self.allocator().alloc(bool, self.core.base.items.len);
        defer self.allocator().free(reset);
        @memset(reset, true);
        try self.core.resetTables(reset, &stats.reference);
        var row: [max_arity]Value = undefined;
        for (self.core.base.items, 0..) |base, ti| {
            for (0..base.num_rows) |ri| {
                const rid: rel.RowId = @intCast(ri);
                if (!base.isAlive(rid)) continue;
                base.getRow(rid, &row);
                const id = try self.getTuple(@intCast(ti), row[0..base.spec.arity]);
                self.tuples.items[id].setBase(true);
                self.tuples.items[id].setAvailable(true);
                self.tuples.items[id].depth = 0;
                try self.selectForTuple(id, stats);
            }
        }
        self.activations.clearRetainingCapacity();
        if (max_iters == 0 and self.core.rules.len != 0) {
            stats.saturated = false;
            return;
        }
        // Capture every intermediate grounding, not just the final lattice winner.
        // This is essential to retain proofs through recursive value subsumption.
        try self.matches(null, stats);
        try self.settle(stats);
        self.core.changes.clearRetainingCapacity();
        self.core.destructive = false;
        try self.core.db.advanceEpoch();
        self.core.last_epoch = self.core.db.epoch;
        self.valid = stats.saturated;
        self.core.force_rebuild = !stats.saturated;
        stats.initialized = true;
    }

    pub fn run(self: *DRedMaintenance, max_iters: usize) DRedError!DRedStats {
        try self.core.check();
        self.max_depth = @intCast(@min(max_iters, std.math.maxInt(u32)));
        var stats = DRedStats{ .facts_applied = self.core.changes.items.len };
        errdefer {
            self.valid = false;
            self.core.force_rebuild = true;
        }
        if (!self.valid or self.core.force_rebuild) {
            try self.initialize(max_iters, &stats);
        } else if (self.core.changes.items.len != 0) {
            for (self.core.changes.items) |change| {
                const ti: u16 = @intCast(change.table.index());
                const spec = self.core.db.tables.items[ti].spec;
                if (spec.n_keys == spec.arity) {
                    if (self.lookupTuple(ti, change.row[0..spec.arity])) |id| {
                        if (self.tuples.items[id].isBase()) {
                            self.tuples.items[id].setBase(false);
                            try self.deletions.append(self.allocator(), id);
                        }
                    }
                } else {
                    if (self.lookupGroup(ti, change.row[0..spec.n_keys])) |head| {
                        var cur = head;
                        while (cur != invalid) : (cur = self.group_next.items[cur]) {
                            if (!self.tuples.items[cur].isBase()) continue;
                            self.tuples.items[cur].setBase(false);
                            try self.deletions.append(self.allocator(), cur);
                        }
                    }
                }
                const base = &self.core.base.items[ti];
                if (base.lookupKey(change.row[0..spec.n_keys])) |rid| {
                    var row: [max_arity]Value = undefined;
                    base.getRow(rid, &row);
                    const id = try self.getTuple(ti, row[0..spec.arity]);
                    self.tuples.items[id].setBase(true);
                    self.tuples.items[id].setAvailable(true);
                    self.tuples.items[id].depth = 0;
                    try self.enqueueRefresh(id);
                    try self.selectForTuple(id, &stats);
                }
            }
            try self.settle(&stats);
            // A removed base-only tuple may not have a derivation to trigger selection.
            // All delete roots are settled before newly enabled groundings are searched.
            self.core.changes.clearRetainingCapacity();
            self.core.destructive = false;
            try self.core.db.advanceEpoch();
            self.core.last_epoch = self.core.db.epoch;
        }
        for (self.core.db.tables.items, self.core.versions.items) |table, *version| version.* = table.version;
        if (!stats.saturated) {
            self.valid = false;
            self.core.force_rebuild = true;
        }
        stats.tuples = self.tuples.items.len;
        stats.derivations = self.derivations.items.len;
        return stats;
    }
};
