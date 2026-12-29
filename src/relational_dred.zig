//! Per-tuple support-counted Delete-and-Rederive with indexed positive joins.
//! Positive/stratified-negative set rules and min/max functional candidates retain
//! all ground derivations, including currently subsumed lattice alternatives.
//! Cyclic supports are overdeleted before rederivation; counts alone never prove
//! recursive grounding. The G14 materializer remains an explicit reference path.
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
const TupleKey = struct {
    table: u32,
    arity: u8,
    values: [max_arity]Value = .{0} ** max_arity,
};
const TupleContext = struct {
    pub fn hash(_: @This(), key: TupleKey) u64 {
        var h = std.hash.Wyhash.init(key.table);
        h.update(&.{key.arity});
        h.update(std.mem.sliceAsBytes(key.values[0..key.arity]));
        return h.final();
    }
    pub fn eql(_: @This(), a: TupleKey, b: TupleKey) bool {
        return a.table == b.table and a.arity == b.arity and std.mem.eql(Value, a.values[0..a.arity], b.values[0..b.arity]);
    }
};
const ColumnKey = struct { table: u32, column: u8, value: Value };
const Tuple = struct {
    key: TupleKey,
    base: bool = false,
    available: bool = false,
    active: bool = false,
    supports: usize = 0,
    depth: u32 = invalid,
    outgoing: std.ArrayList(u32) = .empty,
    incoming: std.ArrayList(u32) = .empty,
    negative: std.ArrayList(u32) = .empty,
    deletion_generation: u64 = 0,
};
const Derivation = struct {
    rule: u32,
    head: u32,
    premises: []u32,
    blockers: []u32,
    active: bool = false,
};
const DerivationKey = struct { rule: u32, head: u32, premises: []const u32 };
const DerivationContext = struct {
    derivations: []const Derivation,
    fn key(self: @This(), id: u32) DerivationKey {
        const d = self.derivations[id];
        return .{ .rule = d.rule, .head = d.head, .premises = d.premises };
    }
    fn hashKey(key_: DerivationKey) u64 {
        var h = std.hash.Wyhash.init(key_.rule);
        h.update(std.mem.asBytes(&key_.head));
        h.update(std.mem.sliceAsBytes(key_.premises));
        return h.final();
    }
    pub fn hash(self: @This(), id: u32) u64 {
        return hashKey(self.key(id));
    }
    pub fn eql(self: @This(), a: u32, b: u32) bool {
        return self.eqlKey(self.key(a), self.key(b));
    }
    fn eqlKey(_: @This(), a: DerivationKey, b: DerivationKey) bool {
        return a.rule == b.rule and a.head == b.head and std.mem.eql(u32, a.premises, b.premises);
    }
};
const DerivationAdapter = struct {
    derivations: []const Derivation,
    pub fn hash(_: @This(), key_: DerivationKey) u64 {
        return DerivationContext.hashKey(key_);
    }
    pub fn eql(self: @This(), key_: DerivationKey, id: u32) bool {
        return (DerivationContext{ .derivations = self.derivations }).eqlKey(key_, (DerivationContext{ .derivations = self.derivations }).key(id));
    }
};
const Pending = struct { rule: u32, head: TupleKey, premises: []const u32, blockers: []const TupleKey };

pub const DRedMaintenance = struct {
    core: maintenance.Maintenance,
    config: DRedConfig,
    tuples: std.ArrayList(Tuple) = .empty,
    tuple_index: std.HashMapUnmanaged(TupleKey, u32, TupleContext, 80) = .empty,
    columns: std.AutoHashMapUnmanaged(ColumnKey, std.ArrayList(u32)) = .empty,
    groups: std.HashMapUnmanaged(TupleKey, std.ArrayList(u32), TupleContext, 80) = .empty,
    table_rows: []std.ArrayList(u32) = &.{},
    derivations: std.ArrayList(Derivation) = .empty,
    derivation_index: std.HashMapUnmanaged(u32, void, DerivationContext, 80) = .empty,
    deletions: std.ArrayList(u32) = .empty,
    refresh: std.ArrayList(u32) = .empty,
    activations: std.ArrayList(u32) = .empty,
    valid: bool = false,
    generation: u64 = 0,
    max_depth: u32 = invalid,

    pub fn init(db: *rel.Database, rules: []const rel.RelationalRule, config: DRedConfig) DRedError!DRedMaintenance {
        // Set truth and min/max candidates have unambiguous ground provenance.
        // Non-idempotent/custom/UF merges require the explicit reference path.
        for (db.tables.items) |table| {
            if (table.spec.eq_sort_mask != 0) return error.UnsupportedMaintenance;
            if (table.spec.n_keys < table.spec.arity) {
                if (table.spec.arity != table.spec.n_keys + 1) return error.UnsupportedMaintenance;
                switch (table.spec.merge) {
                    .min, .max => {},
                    else => return error.UnsupportedMaintenance,
                }
            }
        }
        var core = try maintenance.Maintenance.init(db, rules, &.{}, config.facts);
        errdefer core.deinit();
        const rows = try db.allocator.alloc(std.ArrayList(u32), db.tables.items.len);
        for (rows) |*row| row.* = .empty;
        return .{ .core = core, .config = config, .table_rows = rows };
    }
    fn allocator(self: *const DRedMaintenance) Allocator {
        return self.core.allocator;
    }
    fn clear(self: *DRedMaintenance) void {
        const a = self.allocator();
        for (self.tuples.items) |*tuple| {
            tuple.outgoing.deinit(a);
            tuple.incoming.deinit(a);
            tuple.negative.deinit(a);
        }
        self.tuples.clearRetainingCapacity();
        self.tuple_index.clearRetainingCapacity();
        var columns = self.columns.valueIterator();
        while (columns.next()) |list| list.deinit(a);
        self.columns.clearRetainingCapacity();
        var groups = self.groups.valueIterator();
        while (groups.next()) |list| list.deinit(a);
        self.groups.clearRetainingCapacity();
        for (self.table_rows) |*row| row.clearRetainingCapacity();
        for (self.derivations.items) |d| {
            a.free(d.premises);
            a.free(d.blockers);
        }
        self.derivations.clearRetainingCapacity();
        self.derivation_index.clearRetainingCapacity();
        self.deletions.clearRetainingCapacity();
        self.refresh.clearRetainingCapacity();
        self.activations.clearRetainingCapacity();
        self.valid = false;
    }
    pub fn deinit(self: *DRedMaintenance) void {
        const a = self.allocator();
        self.clear();
        self.tuples.deinit(a);
        self.tuple_index.deinit(a);
        self.columns.deinit(a);
        self.groups.deinit(a);
        for (self.table_rows) |*row| row.deinit(a);
        a.free(self.table_rows);
        self.derivations.deinit(a);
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
    fn key(table: TableId, values: []const Value) TupleKey {
        var result = TupleKey{ .table = @intCast(table.index()), .arity = @intCast(values.len) };
        @memcpy(result.values[0..values.len], values);
        return result;
    }
    fn groupKey(self: *const DRedMaintenance, tuple: TupleKey) TupleKey {
        return key(@enumFromInt(tuple.table), tuple.values[0..self.core.db.tables.items[tuple.table].spec.n_keys]);
    }
    fn getTuple(self: *DRedMaintenance, tuple: TupleKey) DRedError!u32 {
        if (self.tuple_index.get(tuple)) |id| return id;
        if ((self.config.max_tuples != 0 and self.tuples.items.len >= self.config.max_tuples) or self.tuples.items.len >= invalid) return error.ProvenanceLimitExceeded;
        const a = self.allocator();
        const id: u32 = @intCast(self.tuples.items.len);
        try self.tuples.append(a, .{ .key = tuple });
        try self.tuple_index.put(a, tuple, id);
        try self.table_rows[tuple.table].append(a, id);
        const group = try self.groups.getOrPut(a, self.groupKey(tuple));
        if (!group.found_existing) group.value_ptr.* = .empty;
        try group.value_ptr.append(a, id);
        for (tuple.values[0..tuple.arity], 0..) |value, col| {
            const column = try self.columns.getOrPut(a, .{ .table = tuple.table, .column = @intCast(col), .value = value });
            if (!column.found_existing) column.value_ptr.* = .empty;
            try column.value_ptr.append(a, id);
        }
        return id;
    }
    fn ready(self: *const DRedMaintenance, d: Derivation) bool {
        for (d.premises, 0..) |premise, ai| {
            const tuple = self.tuples.items[premise];
            const table = self.core.db.tables.items[tuple.key.table];
            const self_lattice = table.spec.n_keys < table.spec.arity and tuple.key.table == self.tuples.items[d.head].key.table and self.core.rules[d.rule].query.atoms[ai].table.index() == tuple.key.table;
            // A recursive lattice derivation can depend on an earlier subsumed
            // value. Its retained proof remains valid until its raw support dies.
            if (!(if (self_lattice) tuple.available else tuple.active)) return false;
        }
        for (d.blockers) |blocker| if (self.tuples.items[blocker].active) return false;
        return true;
    }
    fn enqueueRefresh(self: *DRedMaintenance, id: u32) Allocator.Error!void {
        const a = self.allocator();
        try self.refresh.appendSlice(a, self.tuples.items[id].outgoing.items);
        try self.refresh.appendSlice(a, self.tuples.items[id].negative.items);
    }
    fn setActive(self: *DRedMaintenance, id: u32, active: bool, stats: *DRedStats) DRedError!void {
        if (self.tuples.items[id].active == active) return;
        const a = self.allocator();
        try self.enqueueRefresh(id);
        if (active) try self.activations.append(a, id) else {
            const tuple = self.tuples.items[id];
            const spec = self.core.db.tables.items[tuple.key.table].spec;
            for (tuple.outgoing.items) |sid| {
                const head = self.derivations.items[sid].head;
                // Same-table recursive min/max proofs retain a subsumed raw value.
                if (spec.n_keys < spec.arity and self.tuples.items[head].key.table == tuple.key.table) continue;
                try self.deletions.append(a, head);
            }
        }
        self.tuples.items[id].active = active;
        stats.selected_changes += 1;
    }
    fn select(self: *DRedMaintenance, group_key: TupleKey, stats: *DRedStats) DRedError!void {
        const group = self.groups.get(group_key) orelse return;
        const spec = self.core.db.tables.items[group_key.table].spec;
        var previous: ?u32 = null;
        var winner: ?u32 = null;
        for (group.items) |id| {
            const tuple = self.tuples.items[id];
            if (tuple.active) previous = id;
            if (!tuple.available) continue;
            if (winner == null) winner = id else if (spec.n_keys < spec.arity) {
                const old = self.tuples.items[winner.?].key.values[spec.n_keys];
                const value = tuple.key.values[spec.n_keys];
                const better = switch (spec.merge) {
                    .min => value < old,
                    .max => value > old,
                    else => unreachable,
                };
                if (better) winner = id;
            }
        }
        if (previous == winner) return;
        if (previous) |id| try self.setActive(id, false, stats);
        if (winner) |id| {
            const tuple = self.tuples.items[id].key;
            // Exact selected replacement, not another irreversible lattice join.
            const table = self.core.db.getTableMut(@enumFromInt(tuple.table));
            const policy = table.spec.merge;
            table.spec.merge = .overwrite;
            defer table.spec.merge = policy;
            _ = try self.core.db.insert(@enumFromInt(tuple.table), tuple.values[0..tuple.arity]);
            try self.setActive(id, true, stats);
        } else _ = self.core.db.deleteKey(@enumFromInt(group_key.table), group_key.values[0..group_key.arity]);
    }
    fn record(self: *DRedMaintenance, pending: Pending) DRedError!void {
        const head = try self.getTuple(pending.head);
        const dk = DerivationKey{ .rule = pending.rule, .head = head, .premises = pending.premises };
        if (self.derivation_index.getKeyAdapted(dk, DerivationAdapter{ .derivations = self.derivations.items })) |id| {
            try self.refresh.append(self.allocator(), id);
            return;
        }
        if ((self.config.max_derivations != 0 and self.derivations.items.len >= self.config.max_derivations) or self.derivations.items.len >= invalid) return error.ProvenanceLimitExceeded;
        const a = self.allocator();
        const premises = try a.dupe(u32, pending.premises);
        errdefer a.free(premises);
        const blockers = try a.alloc(u32, pending.blockers.len);
        errdefer a.free(blockers);
        for (pending.blockers, 0..) |blocker, i| blockers[i] = try self.getTuple(blocker);
        const id: u32 = @intCast(self.derivations.items.len);
        try self.derivations.ensureUnusedCapacity(a, 1);
        try self.derivation_index.ensureUnusedCapacityContext(a, 1, .{ .derivations = self.derivations.items });
        try self.tuples.items[head].incoming.ensureUnusedCapacity(a, 1);
        for (premises, 0..) |pid, i| if (std.mem.indexOfScalar(u32, premises[0..i], pid) == null) try self.tuples.items[pid].outgoing.ensureUnusedCapacity(a, 1);
        for (blockers, 0..) |pid, i| if (std.mem.indexOfScalar(u32, blockers[0..i], pid) == null) try self.tuples.items[pid].negative.ensureUnusedCapacity(a, 1);
        try self.refresh.ensureUnusedCapacity(a, 1);
        self.derivations.appendAssumeCapacity(.{ .rule = pending.rule, .head = head, .premises = premises, .blockers = blockers });
        self.derivation_index.putAssumeCapacityContext(id, {}, .{ .derivations = self.derivations.items });
        self.tuples.items[head].incoming.appendAssumeCapacity(id);
        for (premises, 0..) |pid, i| if (std.mem.indexOfScalar(u32, premises[0..i], pid) == null) self.tuples.items[pid].outgoing.appendAssumeCapacity(id);
        for (blockers, 0..) |pid, i| if (std.mem.indexOfScalar(u32, blockers[0..i], pid) == null) self.tuples.items[pid].negative.appendAssumeCapacity(id);
        self.refresh.appendAssumeCapacity(id);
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
            .fresh_id => unreachable,
        };
    }
    const Join = struct {
        owner: *DRedMaintenance,
        rule: *const rel.RelationalRule,
        rule_index: u32,
        allocator_: Allocator,
        pending: *std.ArrayList(Pending),
        fixed_atom: ?usize = null,
        fixed_tuple: u32 = invalid,
        fn visit(self: *Join, selected: u16, bindings: [rel.max_vars]Value, bound: [rel.max_vars]bool, premises: [max_arity]u32) Allocator.Error!void {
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
                const blockers = try self.allocator_.alloc(TupleKey, self.rule.query.not_in.len);
                for (self.rule.query.not_in, 0..) |atom, i| {
                    blockers[i] = .{ .table = @intCast(atom.table.index()), .arity = @intCast(atom.terms.len) };
                    for (atom.terms, 0..) |term, col| blockers[i].values[col] = switch (term) {
                        .constant => |v| v,
                        .variable => |v| bindings[v],
                    };
                }
                for (self.rule.actions) |action| {
                    const ins = action.insert;
                    var head = TupleKey{ .table = @intCast(ins.table.index()), .arity = @intCast(ins.args.len) };
                    for (ins.args, 0..) |arg, col| head.values[col] = actionValue(arg, &bindings);
                    try self.pending.append(self.allocator_, .{ .rule = self.rule_index, .head = head, .premises = try self.allocator_.dupe(u32, premises[0..self.rule.query.atoms.len]), .blockers = blockers });
                }
                return;
            }
            var atom_index: usize = 0;
            var best: []const u32 = &.{};
            var have = false;
            var fixed: [1]u32 = .{self.fixed_tuple};
            for (self.rule.query.atoms, 0..) |atom, ai| {
                if (selected & (@as(u16, 1) << @as(u4, @intCast(ai))) != 0) continue;
                var rows: []const u32 = self.owner.table_rows[atom.table.index()].items;
                if (self.fixed_atom != null and self.fixed_atom.? == ai) rows = &fixed else {
                    for (atom.terms, 0..) |term, ci| {
                        const value: ?Value = switch (term) {
                            .constant => |v| v,
                            .variable => |v| if (bound[v]) bindings[v] else null,
                        };
                        if (value) |v| {
                            const list = self.owner.columns.get(.{ .table = @intCast(atom.table.index()), .column = @intCast(ci), .value = v });
                            const indexed: []const u32 = if (list) |l| l.items else &.{};
                            if (indexed.len < rows.len) rows = indexed;
                        }
                    }
                }
                if (!have or rows.len < best.len) {
                    atom_index = ai;
                    best = rows;
                    have = true;
                }
            }
            const atom = self.rule.query.atoms[atom_index];
            for (best) |id| {
                const tuple = self.owner.tuples.items[id];
                if (!tuple.active) continue;
                var next_bindings = bindings;
                var next_bound = bound;
                var good = true;
                for (atom.terms, 0..) |term, ci| switch (term) {
                    .constant => |v| {
                        if (v != tuple.key.values[ci]) {
                            good = false;
                            break;
                        }
                    },
                    .variable => |v| {
                        if (next_bound[v] and next_bindings[v] != tuple.key.values[ci]) {
                            good = false;
                            break;
                        }
                        next_bound[v] = true;
                        next_bindings[v] = tuple.key.values[ci];
                    },
                };
                if (!good) continue;
                var next_premises = premises;
                next_premises[atom_index] = id;
                try self.visit(selected | (@as(u16, 1) << @as(u4, @intCast(atom_index))), next_bindings, next_bound, next_premises);
            }
        }
    };
    fn matches(self: *DRedMaintenance, activated: ?u32, stats: *DRedStats) DRedError!void {
        if (activated) |id| {
            var relevant = false;
            for (self.core.rules) |rule| {
                for (rule.query.atoms) |atom| {
                    if (atom.table.index() == self.tuples.items[id].key.table) relevant = true;
                }
            }
            if (!relevant) return;
        }
        var arena = std.heap.ArenaAllocator.init(self.allocator());
        defer arena.deinit();
        var pending: std.ArrayList(Pending) = .empty;
        for (self.core.rules, 0..) |*rule, ri| {
            var join = Join{ .owner = self, .rule = rule, .rule_index = @intCast(ri), .allocator_ = arena.allocator(), .pending = &pending };
            if (activated) |id| {
                for (rule.query.atoms, 0..) |atom, ai| {
                    if (atom.table.index() != self.tuples.items[id].key.table) continue;
                    join.fixed_atom = ai;
                    join.fixed_tuple = id;
                    try join.visit(0, .{0} ** rel.max_vars, .{false} ** rel.max_vars, .{invalid} ** max_arity);
                }
            } else try join.visit(0, .{0} ** rel.max_vars, .{false} ** rel.max_vars, .{invalid} ** max_arity);
        }
        stats.joins += pending.items.len;
        for (pending.items) |p| try self.record(p);
    }
    fn overdelete(self: *DRedMaintenance, id: u32, stats: *DRedStats) DRedError!void {
        if (self.tuples.items[id].base or !self.tuples.items[id].available) return;
        self.tuples.items[id].deletion_generation = self.generation;
        self.tuples.items[id].depth = invalid;
        const a = self.allocator();
        self.tuples.items[id].available = false;
        stats.overdeleted += 1;
        // Disable ALL incoming supports, not merely those already known dead.
        // Grounded alternatives are rechecked only after the delete frontier drains.
        for (self.tuples.items[id].incoming.items) |sid| {
            if (self.derivations.items[sid].active) {
                self.derivations.items[sid].active = false;
                self.tuples.items[id].supports -= 1;
            }
            try self.refresh.append(a, sid);
        }
        for (self.tuples.items[id].outgoing.items) |sid| {
            try self.refresh.append(a, sid);
            try self.deletions.append(a, self.derivations.items[sid].head);
        }
        try self.select(self.groupKey(self.tuples.items[id].key), stats);
    }
    fn checkSupport(self: *DRedMaintenance, sid: u32, stats: *DRedStats) DRedError!void {
        stats.derivations_checked += 1;
        const d = self.derivations.items[sid];
        const is_ready = self.ready(d);
        if (is_ready == d.active) return;
        var depth: u32 = 0;
        if (is_ready) {
            for (d.premises) |premise| depth = @max(depth, self.tuples.items[premise].depth);
            depth +|= 1;
            if (!self.tuples.items[d.head].available and depth > self.max_depth) {
                stats.saturated = false;
                return;
            }
        }
        self.derivations.items[sid].active = is_ready;
        if (is_ready) {
            self.tuples.items[d.head].supports += 1;
            self.tuples.items[d.head].depth = @min(self.tuples.items[d.head].depth, depth);
            if (!self.tuples.items[d.head].available) {
                self.tuples.items[d.head].available = true;
                stats.rederived += 1;
                try self.enqueueRefresh(d.head);
                try self.select(self.groupKey(self.tuples.items[d.head].key), stats);
            }
        } else {
            self.tuples.items[d.head].supports -= 1;
            if (!self.tuples.items[d.head].base and self.tuples.items[d.head].available) try self.deletions.append(self.allocator(), d.head);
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
            if (self.tuples.items[id].active) try self.matches(id, stats);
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
                const id = try self.getTuple(key(@enumFromInt(ti), row[0..base.spec.arity]));
                self.tuples.items[id].base = true;
                self.tuples.items[id].available = true;
                self.tuples.items[id].depth = 0;
                try self.select(self.groupKey(self.tuples.items[id].key), stats);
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
            self.generation +|= 1;
            if (self.generation == std.math.maxInt(u64)) {
                for (self.tuples.items) |*tuple| tuple.deletion_generation = 0;
                self.generation = 1;
            }
            for (self.core.changes.items) |change| {
                const ti = change.table.index();
                const spec = self.core.db.tables.items[ti].spec;
                const group_key = key(change.table, change.row[0..spec.n_keys]);
                if (self.groups.get(group_key)) |group| {
                    for (group.items) |id| {
                        if (!self.tuples.items[id].base) continue;
                        self.tuples.items[id].base = false;
                        try self.deletions.append(self.allocator(), id);
                    }
                }
                const base = &self.core.base.items[ti];
                if (base.lookupKey(group_key.values[0..group_key.arity])) |rid| {
                    var row: [max_arity]Value = undefined;
                    base.getRow(rid, &row);
                    const id = try self.getTuple(key(change.table, row[0..spec.arity]));
                    self.tuples.items[id].base = true;
                    self.tuples.items[id].available = true;
                    self.tuples.items[id].depth = 0;
                    try self.enqueueRefresh(id);
                    try self.select(group_key, &stats);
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
