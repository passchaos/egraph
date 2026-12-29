//! Incremental, stratified materialization with authoritative base facts.
//!
//! Positive set insertions use existing semi-naive FreeJoin deltas. Retractions,
//! replacements, negation, and changed aggregate values conservatively invalidate
//! affected derived relations and rederive them from base facts, preserving all
//! unrelated tables. This is relation-granularity truth maintenance, not per-proof
//! DRed. Group reductions consume distinct active rows exactly once; sum/count
//! are grouped reductions, not idempotent lattice joins. Mutable UF/fresh-ID/custom
//! rule actions are rejected rather than pretending their effects can be undone.
const std = @import("std");
const Allocator = std.mem.Allocator;
const rel = @import("relational.zig");
const Value = rel.Value;
const TableId = rel.TableId;
const RowId = rel.RowId;
const max_arity = rel.max_arity;
const invalid = std.math.maxInt(u32);

pub const AggregateOp = enum { min, max, sum, count };
pub const AggregateSpec = struct {
    source: TableId,
    target: TableId,
    group_cols: []const u8,
    value_col: u8 = 0,
    op: AggregateOp,
};
pub const MaintenanceConfig = struct {
    /// Empty means all current active rows are base facts, and requires epoch=0.
    /// For an already materialized database, explicitly identify authoritative
    /// fact tables (including any seed facts in derived tables).
    fact_tables: []const TableId = &.{},
};
pub const MaintenanceError = rel.StratificationError || error{
    InvalidArguments,
    InvalidRule,
    InvalidAggregate,
    BaseFactsRequired,
    UnsupportedMaintenance,
    ExternalMutation,
    KeyAlreadyExists,
    InvalidEpoch,
};
pub const MaintenanceStats = struct {
    strata: usize = 0,
    total_iterations: usize = 0,
    total_matches: usize = 0,
    facts_applied: usize = 0,
    reset_tables: usize = 0,
    aggregate_groups_touched: usize = 0,
    aggregate_rows_changed: usize = 0,
    saturated: bool = true,
};
const Edge = struct { source: u32, target: u32, strict: bool };
const Change = struct { table: TableId, kind: enum { insert, replace, delete }, row: [max_arity]Value };
const GroupKey = struct {
    values: [max_arity]Value = .{0} ** max_arity,
    len: u8,
};
const GroupContext = struct {
    pub fn hash(_: @This(), key: GroupKey) u64 {
        return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(key.values[0..key.len]));
    }
    pub fn eql(_: @This(), a: GroupKey, b: GroupKey) bool {
        return a.len == b.len and std.mem.eql(Value, a.values[0..a.len], b.values[0..b.len]);
    }
};
const Group = struct {
    key: GroupKey,
    count: u32 = 0,
    sum: u128 = 0,
    minimum: Value = 0,
    maximum: Value = 0,
    members: std.ArrayList(RowId) = .empty,
    dirty: bool = false,
};
const AggregateState = struct {
    spec: AggregateSpec,
    index: std.HashMapUnmanaged(GroupKey, u32, GroupContext, 80) = .empty,
    groups: std.ArrayList(Group) = .empty,
    row_group: std.ArrayList(u32) = .empty,
    row_value: std.ArrayList(Value) = .empty,
    active_words: std.ArrayList(u64) = .empty,
    layout: u64 = 0,
    last_rows: u32 = 0,
    force: bool = true,

    fn deinit(self: *AggregateState, allocator: Allocator) void {
        for (self.groups.items) |*g| g.members.deinit(allocator);
        self.groups.deinit(allocator);
        self.index.deinit(allocator);
        self.row_group.deinit(allocator);
        self.row_value.deinit(allocator);
        self.active_words.deinit(allocator);
    }
    fn sync(self: *AggregateState, allocator: Allocator, source: *const rel.Relation) MaintenanceError!void {
        const rebuild = self.force or self.layout != source.layout_version or source.num_rows < self.last_rows;
        const words = (@as(usize, source.num_rows) + 63) / 64;
        const old_words = self.active_words.items.len;
        try self.active_words.resize(allocator, words);
        if (words > old_words) @memset(self.active_words.items[old_words..], 0);
        const old_rows = self.row_group.items.len;
        try self.row_group.resize(allocator, source.num_rows);
        try self.row_value.resize(allocator, source.num_rows);
        if (source.num_rows > old_rows) @memset(self.row_group.items[old_rows..], invalid);
        if (rebuild) {
            @memset(self.active_words.items, 0);
            @memset(self.row_group.items, invalid);
            for (self.groups.items) |*g| {
                g.count = 0;
                g.sum = 0;
                g.minimum = 0;
                g.maximum = 0;
                g.members.clearRetainingCapacity();
                g.dirty = true;
            }
        }
        for (0..words) |wi| {
            var current = source.alive_bits.items[wi];
            if (wi < source.subsumed_bits.items.len) current &= ~source.subsumed_bits.items[wi];
            var changed = current ^ self.active_words.items[wi];
            while (changed != 0) {
                const bit: u6 = @intCast(@ctz(changed));
                changed &= changed - 1;
                const row: RowId = @intCast(wi * 64 + bit);
                if (row >= source.num_rows) continue;
                if (current & (@as(u64, 1) << bit) != 0) {
                    var key = GroupKey{ .len = @intCast(self.spec.group_cols.len) };
                    for (self.spec.group_cols, 0..) |col, ki| key.values[ki] = source.getCell(row, col);
                    var gid: u32 = undefined;
                    if (self.index.get(key)) |existing| {
                        gid = existing;
                    } else {
                        gid = @intCast(self.groups.items.len);
                        try self.groups.ensureUnusedCapacity(allocator, 1);
                        try self.index.put(allocator, key, gid);
                        self.groups.appendAssumeCapacity(.{ .key = key });
                    }
                    const g = &self.groups.items[gid];
                    try g.members.ensureUnusedCapacity(allocator, 1);
                    const value: Value = if (self.spec.op == .count) 0 else source.getCell(row, self.spec.value_col);
                    if (g.count == 0) {
                        g.minimum = value;
                        g.maximum = value;
                    } else {
                        g.minimum = @min(g.minimum, value);
                        g.maximum = @max(g.maximum, value);
                    }
                    g.members.appendAssumeCapacity(row);
                    g.count += 1;
                    g.sum += value;
                    g.dirty = true;
                    self.row_group.items[row] = gid;
                    self.row_value.items[row] = value;
                } else {
                    const gid = self.row_group.items[row];
                    if (gid == invalid) return error.ExternalMutation;
                    const g = &self.groups.items[gid];
                    const value = self.row_value.items[row];
                    const member = std.mem.indexOfScalar(RowId, g.members.items, row) orelse return error.ExternalMutation;
                    _ = g.members.swapRemove(member);
                    g.count -= 1;
                    g.sum -= value;
                    g.dirty = true;
                    self.row_group.items[row] = invalid;
                    if (g.count != 0 and (self.spec.op == .min or self.spec.op == .max) and
                        (value == g.minimum or value == g.maximum))
                    {
                        g.minimum = std.math.maxInt(Value);
                        g.maximum = 0;
                        for (g.members.items) |remaining| {
                            const v = self.row_value.items[remaining];
                            g.minimum = @min(g.minimum, v);
                            g.maximum = @max(g.maximum, v);
                        }
                    }
                }
            }
            self.active_words.items[wi] = current;
        }
        self.layout = source.layout_version;
        self.last_rows = source.num_rows;
        self.force = false;
    }
    fn materialize(self: *AggregateState, db: *rel.Database, stats: *MaintenanceStats) MaintenanceError!void {
        for (self.groups.items) |*g| {
            if (!g.dirty) continue;
            stats.aggregate_groups_touched += 1;
            if (g.count == 0) {
                if (db.deleteKey(self.spec.target, g.key.values[0..g.key.len])) stats.aggregate_rows_changed += 1;
            } else {
                var row = g.key.values;
                row[g.key.len] = switch (self.spec.op) {
                    .count => g.count,
                    .sum => @intCast(@min(g.sum, std.math.maxInt(Value))),
                    .min => g.minimum,
                    .max => g.maximum,
                };
                const target = db.getTableMut(self.spec.target);
                const policy = target.spec.merge;
                target.spec.merge = .overwrite;
                defer target.spec.merge = policy;
                if (try db.insert(self.spec.target, row[0 .. g.key.len + 1])) stats.aggregate_rows_changed += 1;
            }
            g.dirty = false;
        }
    }
};

pub const Maintenance = struct {
    db: *rel.Database,
    allocator: Allocator,
    rules: []const rel.RelationalRule,
    specs: []const AggregateSpec,
    base: std.ArrayList(rel.Relation) = .empty,
    aggregates: std.ArrayList(AggregateState) = .empty,
    edges: std.ArrayList(Edge) = .empty,
    strata: std.ArrayList(usize) = .empty,
    rule_strata: std.ArrayList(usize) = .empty,
    versions: std.ArrayList(u64) = .empty,
    producers: std.ArrayList(bool) = .empty,
    aggregate_targets: std.ArrayList(bool) = .empty,
    changes: std.ArrayList(Change) = .empty,
    last_epoch: usize = 0,
    uf_displaced: usize = 0,
    force_rebuild: bool = true,
    destructive: bool = false,

    pub fn init(db: *rel.Database, rules: []const rel.RelationalRule, specs: []const AggregateSpec, config: MaintenanceConfig) MaintenanceError!Maintenance {
        if (db.epoch != 0 and config.fact_tables.len == 0) return error.BaseFactsRequired;
        const allocator = db.allocator;
        var self = Maintenance{ .db = db, .allocator = allocator, .rules = rules, .specs = specs, .last_epoch = db.epoch, .uf_displaced = db.uf.displaced.items.len };
        errdefer self.deinit();
        const n = db.tables.items.len;
        try self.strata.resize(allocator, n);
        try self.versions.resize(allocator, n);
        try self.producers.resize(allocator, n);
        try self.aggregate_targets.resize(allocator, n);
        @memset(self.strata.items, 0);
        @memset(self.producers.items, false);
        @memset(self.aggregate_targets.items, false);
        for (config.fact_tables) |t| if (t.index() >= n) return error.InvalidArguments;
        for (specs) |spec| {
            if (spec.source.index() >= n or spec.target.index() >= n or spec.group_cols.len == 0 or spec.group_cols.len >= max_arity) return error.InvalidAggregate;
            const source = db.getTable(spec.source);
            const target = db.getTable(spec.target);
            if (self.aggregate_targets.items[spec.target.index()] or target.spec.arity != spec.group_cols.len + 1 or
                target.spec.n_keys != spec.group_cols.len or target.spec.eq_sort_mask != 0 or
                (target.activeRowCount() != 0 and (config.fact_tables.len == 0 or std.mem.indexOfScalar(TableId, config.fact_tables, spec.target) != null))) return error.InvalidAggregate;
            for (spec.group_cols, 0..) |col, i| {
                if (col >= source.spec.arity or std.mem.indexOfScalar(u8, spec.group_cols[0..i], col) != null) return error.InvalidAggregate;
            }
            if (spec.op != .count and spec.value_col >= source.spec.arity) return error.InvalidAggregate;
            self.aggregate_targets.items[spec.target.index()] = true;
            try self.aggregates.append(allocator, .{ .spec = spec });
            try self.edges.append(allocator, .{ .source = @intCast(spec.source.index()), .target = @intCast(spec.target.index()), .strict = true });
        }
        for (rules) |rule| {
            if (rule.query.atoms.len == 0 or rule.query.atoms.len > max_arity) return error.InvalidRule;
            var bound: [rel.max_vars]bool = .{false} ** rel.max_vars;
            for (rule.query.atoms) |atom| {
                if (atom.table.index() >= n or atom.terms.len != db.getTable(atom.table).spec.arity) return error.InvalidRule;
                for (atom.terms) |term| {
                    if (term == .variable) {
                        if (term.variable >= rel.max_vars) return error.InvalidRule;
                        bound[term.variable] = true;
                    }
                }
            }
            for (rule.query.not_in) |atom| {
                if (atom.table.index() >= n or atom.terms.len != db.getTable(atom.table).spec.arity) return error.InvalidRule;
                for (atom.terms) |term| {
                    if (term == .variable and (term.variable >= rel.max_vars or !bound[term.variable])) return error.UnboundNegatedVar;
                }
            }
            for (rule.query.filters) |filter| {
                if (filter.lhs_var >= rel.max_vars or filter.rhs_var >= rel.max_vars or !bound[filter.lhs_var] or !bound[filter.rhs_var]) return error.InvalidRule;
            }
            for (rule.actions) |action| {
                if (action != .insert) return error.UnsupportedMaintenance;
                const target = action.insert.table;
                if (target.index() >= n or self.aggregate_targets.items[target.index()] or action.insert.args.len != db.getTable(target).spec.arity) return error.InvalidRule;
                self.producers.items[target.index()] = true;
                for (action.insert.args) |arg| {
                    const Check = struct {
                        fn boundVar(v: u8, bindings: []const bool) bool {
                            return v < bindings.len and bindings[v];
                        }
                    };
                    switch (arg) {
                        .constant => {},
                        .fresh_id => return error.UnsupportedMaintenance,
                        .variable => |v| if (!Check.boundVar(v, &bound)) return error.InvalidRule,
                        .add_var_const => |x| if (!Check.boundVar(x.variable, &bound)) return error.InvalidRule,
                        .add_vars, .min_vars, .max_vars, .bit_or_vars, .bit_and_vars, .interval_join_vars, .interval_meet_vars, .interval_add_vars => |vs| {
                            if (!Check.boundVar(vs[0], &bound) or !Check.boundVar(vs[1], &bound)) return error.InvalidRule;
                        },
                    }
                }
                for (rule.query.atoms) |atom| {
                    const functional = db.getTable(atom.table).spec.n_keys < db.getTable(atom.table).spec.arity;
                    try self.edges.append(allocator, .{ .source = @intCast(atom.table.index()), .target = @intCast(target.index()), .strict = functional and atom.table != target });
                }
                for (rule.query.not_in) |atom| try self.edges.append(allocator, .{ .source = @intCast(atom.table.index()), .target = @intCast(target.index()), .strict = true });
                // Multi-head rules run atomically in one common stratum.
                for (rule.actions) |other| {
                    if (other != .insert) return error.UnsupportedMaintenance;
                    try self.edges.append(allocator, .{ .source = @intCast(target.index()), .target = @intCast(other.insert.table.index()), .strict = false });
                }
            }
        }
        for (db.tables.items, 0..) |*table, ti| {
            if (table.spec.n_keys < table.spec.arity and !self.aggregate_targets.items[ti]) {
                switch (table.spec.merge) {
                    .union_val => return error.UnsupportedMaintenance,
                    .custom => |cb| if (!cb.is_semilattice) return error.UnsupportedMaintenance,
                    .sum_sat, .overwrite => if (self.producers.items[ti]) return error.UnsupportedMaintenance,
                    else => {},
                }
            }
            self.versions.items[ti] = table.version;
            var facts = try rel.Relation.init(allocator, table.spec);
            errdefer facts.deinit(allocator);
            const authoritative = config.fact_tables.len == 0 or std.mem.indexOfScalar(TableId, config.fact_tables, TableId.fromIndex(ti)) != null;
            if (authoritative and !self.aggregate_targets.items[ti]) {
                var row: [max_arity]Value = undefined;
                for (0..table.num_rows) |ri| {
                    const r: RowId = @intCast(ri);
                    if (!table.isAlive(r) or table.isSubsumed(r)) continue;
                    table.getRow(r, &row);
                    _ = try facts.insert(allocator, row[0..table.spec.arity], &db.uf);
                }
            }
            try self.base.append(allocator, facts);
        }
        var changed = true;
        while (changed) {
            changed = false;
            for (self.edges.items) |edge| {
                const needed = self.strata.items[edge.source] + @intFromBool(edge.strict);
                if (needed >= n) return error.NegativeCycle;
                if (needed > self.strata.items[edge.target]) {
                    self.strata.items[edge.target] = needed;
                    changed = true;
                }
            }
        }
        try self.rule_strata.resize(allocator, rules.len);
        for (rules, 0..) |rule, ri| {
            var rank: usize = 0;
            for (rule.actions) |action| rank = @max(rank, self.strata.items[action.insert.table.index()]);
            self.rule_strata.items[ri] = rank;
        }
        return self;
    }
    pub fn deinit(self: *Maintenance) void {
        for (self.base.items) |*b| b.deinit(self.allocator);
        for (self.aggregates.items) |*a| a.deinit(self.allocator);
        self.base.deinit(self.allocator);
        self.aggregates.deinit(self.allocator);
        self.edges.deinit(self.allocator);
        self.strata.deinit(self.allocator);
        self.rule_strata.deinit(self.allocator);
        self.versions.deinit(self.allocator);
        self.producers.deinit(self.allocator);
        self.aggregate_targets.deinit(self.allocator);
        self.changes.deinit(self.allocator);
    }
    /// Validates a maintenance-owned database (also used by support-counted DRed).
    pub fn check(self: *const Maintenance) MaintenanceError!void {
        if (self.db.tables.items.len != self.base.items.len or self.db.uf.displaced.items.len != self.uf_displaced) return error.ExternalMutation;
        if (!self.force_rebuild) {
            for (self.db.tables.items, self.versions.items) |table, version| {
                if (table.version != version) return error.ExternalMutation;
            }
        }
    }
    pub fn insertFact(self: *Maintenance, table: TableId, row: []const Value) MaintenanceError!bool {
        try self.check();
        if (table.index() >= self.base.items.len or self.aggregate_targets.items[table.index()] or row.len != self.base.items[table.index()].spec.arity) return error.InvalidArguments;
        const base = &self.base.items[table.index()];
        var canonical: [max_arity]Value = undefined;
        for (row, 0..) |v, c| canonical[c] = if (base.spec.eq_sort_mask & (@as(u16, 1) << @as(u4, @intCast(c))) != 0) self.db.find(v) else v;
        const old = base.lookupKey(canonical[0..base.spec.n_keys]);
        try self.changes.ensureUnusedCapacity(self.allocator, 1);
        if (!try base.insert(self.allocator, row, &self.db.uf)) return false;
        const current = base.lookupKey(canonical[0..base.spec.n_keys]).?;
        base.getRow(current, &canonical);
        const replacement = old != null and base.spec.n_keys < base.spec.arity;
        self.changes.appendAssumeCapacity(.{ .table = table, .kind = if (replacement) .replace else .insert, .row = canonical });
        self.destructive = self.destructive or replacement;
        return true;
    }
    pub fn retractFact(self: *Maintenance, table: TableId, raw_keys: []const Value) MaintenanceError!bool {
        try self.check();
        if (table.index() >= self.base.items.len or self.aggregate_targets.items[table.index()] or raw_keys.len != self.base.items[table.index()].spec.n_keys) return error.InvalidArguments;
        const base = &self.base.items[table.index()];
        var keys: [max_arity]Value = .{0} ** max_arity;
        for (raw_keys, 0..) |v, c| keys[c] = if (base.spec.eq_sort_mask & (@as(u16, 1) << @as(u4, @intCast(c))) != 0) self.db.find(v) else v;
        if (base.lookupKey(keys[0..raw_keys.len]) == null) return false;
        try self.changes.ensureUnusedCapacity(self.allocator, 1);
        _ = base.deleteKey(keys[0..raw_keys.len]);
        self.changes.appendAssumeCapacity(.{ .table = table, .kind = .delete, .row = keys });
        self.destructive = true;
        return true;
    }
    pub fn updateFact(self: *Maintenance, table: TableId, old_keys: []const Value, new_row: []const Value) MaintenanceError!bool {
        try self.check();
        if (table.index() >= self.base.items.len or self.aggregate_targets.items[table.index()]) return error.InvalidArguments;
        const base = &self.base.items[table.index()];
        if (old_keys.len != base.spec.n_keys or new_row.len != base.spec.arity) return error.InvalidArguments;
        var old: [max_arity]Value = .{0} ** max_arity;
        for (old_keys, 0..) |v, c| old[c] = if (base.spec.eq_sort_mask & (@as(u16, 1) << @as(u4, @intCast(c))) != 0) self.db.find(v) else v;
        if (base.lookupKey(old[0..old_keys.len]) == null) return false;
        var new: [max_arity]Value = .{0} ** max_arity;
        for (new_row, 0..) |v, c| new[c] = if (base.spec.eq_sort_mask & (@as(u16, 1) << @as(u4, @intCast(c))) != 0) self.db.find(v) else v;
        const same_key = std.mem.eql(Value, old[0..old_keys.len], new[0..old_keys.len]);
        if (!same_key and base.lookupKey(new[0..old_keys.len]) != null) return error.KeyAlreadyExists;
        try self.changes.ensureUnusedCapacity(self.allocator, if (same_key) 1 else 2);
        const policy = base.spec.merge;
        base.spec.merge = .overwrite;
        defer base.spec.merge = policy;
        const changed = try base.insert(self.allocator, new_row, &self.db.uf);
        if (!changed) return false;
        if (!same_key) {
            _ = base.deleteKey(old[0..old_keys.len]);
            self.changes.appendAssumeCapacity(.{ .table = table, .kind = .delete, .row = old });
        }
        self.changes.appendAssumeCapacity(.{ .table = table, .kind = .replace, .row = new });
        self.destructive = true;
        return true;
    }
    /// Atomic reference reset shared by the opt-in DRed initializer/OOM retry.
    pub fn resetTables(self: *Maintenance, reset: []const bool, stats: *MaintenanceStats) MaintenanceError!void {
        const Staged = struct { id: usize, table: rel.Relation };
        var staged: std.ArrayList(Staged) = .empty;
        var committed = false;
        defer {
            if (!committed) for (staged.items) |*s| s.table.deinit(self.allocator);
            staged.deinit(self.allocator);
        }
        for (reset, 0..) |yes, ti| {
            if (!yes) continue;
            const old = &self.db.tables.items[ti];
            var table = try rel.Relation.init(self.allocator, old.spec);
            errdefer table.deinit(self.allocator);
            while (table.epoch_offsets.items.len <= self.db.epoch) try table.epoch_offsets.append(self.allocator, 0);
            table.version = old.version +| 1;
            table.layout_version = old.layout_version +| 1;
            const facts = &self.base.items[ti];
            var row: [max_arity]Value = undefined;
            for (0..facts.num_rows) |ri| {
                const rid: RowId = @intCast(ri);
                if (!facts.isAlive(rid)) continue;
                facts.getRow(rid, &row);
                _ = try table.insert(self.allocator, row[0..facts.spec.arity], &self.db.uf);
            }
            try staged.append(self.allocator, .{ .id = ti, .table = table });
        }
        for (staged.items) |s| {
            self.db.tables.items[s.id].deinit(self.allocator);
            self.db.tables.items[s.id] = s.table;
            stats.reset_tables += 1;
        }
        committed = true;
    }
    pub fn run(self: *Maintenance, max_iters_per_stratum: usize) MaintenanceError!MaintenanceStats {
        try self.check();
        var stats = MaintenanceStats{ .facts_applied = self.changes.items.len };
        if (!self.force_rebuild and self.changes.items.len == 0) return stats;
        errdefer self.force_rebuild = true;
        const n = self.base.items.len;
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const affected = try a.alloc(bool, n);
        @memset(affected, self.force_rebuild);
        for (self.changes.items) |change| affected[change.table.index()] = true;
        var changed = true;
        while (changed) {
            changed = false;
            for (self.edges.items) |edge| {
                if (affected[edge.source] and !affected[edge.target]) {
                    affected[edge.target] = true;
                    changed = true;
                }
            }
        }
        const invalidated = try a.alloc(bool, n);
        for (invalidated, 0..) |*yes, ti| yes.* = self.force_rebuild or (self.destructive and affected[ti]);
        for (self.edges.items) |edge| {
            if (edge.strict and affected[edge.source]) invalidated[edge.target] = true;
        }
        changed = true;
        while (changed) {
            changed = false;
            for (self.edges.items) |edge| {
                if (invalidated[edge.source] and !invalidated[edge.target]) {
                    invalidated[edge.target] = true;
                    changed = true;
                }
            }
        }
        const reset = try a.alloc(bool, n);
        for (reset, 0..) |*yes, ti| yes.* = self.force_rebuild or (invalidated[ti] and self.producers.items[ti]);
        if (!self.force_rebuild) {
            for (self.changes.items) |change| {
                const table = self.db.getTableMut(change.table);
                switch (change.kind) {
                    .delete => _ = self.db.deleteKey(change.table, change.row[0..table.spec.n_keys]),
                    .insert => _ = try self.db.insert(change.table, change.row[0..table.spec.arity]),
                    .replace => {
                        const policy = table.spec.merge;
                        table.spec.merge = .overwrite;
                        defer table.spec.merge = policy;
                        _ = try self.db.insert(change.table, change.row[0..table.spec.arity]);
                    },
                }
            }
        }
        try self.resetTables(reset, &stats);
        if (self.force_rebuild) {
            for (self.aggregates.items) |*agg| agg.force = true;
        }
        try self.db.advanceEpoch(); // closes facts inserted after the previous fixpoint
        var max_stratum: usize = 0;
        for (self.strata.items) |s| max_stratum = @max(max_stratum, s);
        stats.strata = if (n == 0) 0 else max_stratum + 1;
        var stratum_rules: std.ArrayList(rel.RelationalRule) = .empty;
        for (0..stats.strata) |s| {
            for (self.aggregates.items) |*agg| {
                if (!affected[agg.spec.target.index()] or self.strata.items[agg.spec.target.index()] != s) continue;
                try agg.sync(self.allocator, self.db.getTable(agg.spec.source));
                try agg.materialize(self.db, &stats);
            }
            stratum_rules.clearRetainingCapacity();
            var full = self.force_rebuild or self.destructive;
            for (self.rules, 0..) |rule, ri| {
                if (self.rule_strata.items[ri] != s) continue;
                var relevant = false;
                for (rule.actions) |action| {
                    if (affected[action.insert.table.index()]) relevant = true;
                    if (reset[action.insert.table.index()]) full = true;
                }
                if (relevant) try stratum_rules.append(a, rule);
            }
            if (stratum_rules.items.len == 0) continue;
            const result = try self.db.runRulesFromEpoch(stratum_rules.items, max_iters_per_stratum, if (full) 0 else self.last_epoch);
            stats.total_iterations += result.iterations;
            stats.total_matches += result.total_matches;
            stats.saturated = stats.saturated and result.saturated;
        }
        for (self.db.tables.items, self.versions.items) |table, *version| version.* = table.version;
        self.last_epoch = self.db.epoch;
        self.changes.clearRetainingCapacity();
        self.destructive = false;
        self.force_rebuild = !stats.saturated;
        return stats;
    }
    /// Compaction invalidates row IDs; the next run safely rebuilds memberships
    /// and materialized relations from authoritative facts.
    pub fn compact(self: *Maintenance) void {
        for (self.base.items) |*base| base.compact();
        self.db.compactAll();
        self.force_rebuild = true;
    }
};
