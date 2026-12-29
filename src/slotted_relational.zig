//! Incremental canonical slotted-to-columnar relational projection.
//! Owner-local replacement consumes SlottedDeltaTracker events, including retired
//! union owners. It can stage base-fact updates through Maintenance or DRed.
const std = @import("std");
const Allocator = std.mem.Allocator;
const sl = @import("slotted.zig");
const rel = @import("relational.zig");
const maint = @import("relational_maintenance.zig");
const dred = @import("relational_dred.zig");
const Id = @import("id.zig").Id;
pub const BridgeError = maint.MaintenanceError || error{InvalidProjection};
pub const ProjectionKind = enum(u8) { classes, nodes, children, slot_maps, direct_slots, binders };
pub const ProjectionStats = struct { owners_refreshed: usize = 0, owners_retired: usize = 0, rows_inserted: usize = 0, rows_deleted: usize = 0, full_scan: bool = false };
const Row = struct { table: u8, values: [6]rel.Value = .{0} ** 6 };
const Owner = struct { rows: std.ArrayList(Row) = .empty };
const specs = [_]rel.RelationSpec{
    .{ .name = "SlottedClass", .arity = 3, .n_keys = 3 },
    .{ .name = "SlottedNode", .arity = 6, .n_keys = 6 },
    .{ .name = "SlottedChild", .arity = 4, .n_keys = 4 },
    .{ .name = "SlottedSlotMap", .arity = 5, .n_keys = 5 },
    .{ .name = "SlottedDirectSlot", .arity = 4, .n_keys = 4 },
    .{ .name = "SlottedBinder", .arity = 4, .n_keys = 4 },
};
pub const SlottedRelationalView = struct {
    allocator: Allocator,
    db: *rel.Database,
    tables: [6]rel.TableId,
    tracker: sl.SlottedDeltaTracker,
    owners: std.ArrayList(Owner) = .empty,
    valid: bool = false,
    pub fn init(db: *rel.Database) Allocator.Error!SlottedRelationalView {
        var staged: [6]rel.Relation = undefined;
        var count: usize = 0;
        errdefer for (staged[0..count]) |*table_| table_.deinit(db.allocator);
        for (specs, 0..) |spec, i| {
            staged[i] = try rel.Relation.init(db.allocator, spec);
            count += 1;
            while (staged[i].epoch_offsets.items.len <= db.epoch) try staged[i].epoch_offsets.append(db.allocator, 0);
        }
        try db.tables.ensureUnusedCapacity(db.allocator, 6);
        var ids: [6]rel.TableId = undefined;
        for (staged, 0..) |table_, i| {
            ids[i] = rel.TableId.fromIndex(db.tables.items.len);
            db.tables.appendAssumeCapacity(table_);
        }
        return .{ .allocator = db.allocator, .db = db, .tables = ids, .tracker = sl.SlottedDeltaTracker.init(db.allocator) };
    }
    pub fn deinit(self: *SlottedRelationalView) void {
        for (self.owners.items) |*owner| owner.rows.deinit(self.allocator);
        self.owners.deinit(self.allocator);
        self.tracker.deinit();
        self.* = undefined;
    }
    pub fn table(self: *const SlottedRelationalView, kind: ProjectionKind) rel.TableId {
        return self.tables[@intFromEnum(kind)];
    }
    fn erase(self: *SlottedRelationalView, owner: usize, maintenance_: ?*maint.Maintenance, stats: *ProjectionStats) BridgeError!void {
        if (owner >= self.owners.items.len) return;
        for (self.owners.items[owner].rows.items) |row| {
            const id = self.tables[row.table];
            const values = row.values[0..specs[row.table].arity];
            const changed = if (maintenance_) |m| try m.retractFact(id, values) else self.db.deleteKey(id, values);
            if (changed) stats.rows_deleted += 1;
        }
        self.owners.items[owner].rows.clearRetainingCapacity();
    }
    fn insert(self: *SlottedRelationalView, owner: usize, kind: ProjectionKind, values: []const rel.Value, maintenance_: ?*maint.Maintenance, stats: *ProjectionStats) BridgeError!void {
        try self.owners.items[owner].rows.ensureUnusedCapacity(self.allocator, 1);
        var row = Row{ .table = @intFromEnum(kind) };
        @memcpy(row.values[0..values.len], values);
        const changed = if (maintenance_) |m| try m.insertFact(self.table(kind), values) else try self.db.insert(self.table(kind), values);
        self.owners.items[owner].rows.appendAssumeCapacity(row);
        if (changed) stats.rows_inserted += 1;
    }
    fn project(self: *SlottedRelationalView, sg: *const sl.SlottedEGraph, owner: usize, maintenance_: ?*maint.Maintenance, stats: *ProjectionStats) BridgeError!void {
        try self.erase(owner, maintenance_, stats);
        const cls = &sg.classes.items[owner];
        if (!cls.alive) {
            stats.owners_retired += 1;
            return;
        }
        stats.owners_refreshed += 1;
        const cid: rel.Value = @intCast(owner);
        try self.insert(owner, .classes, &.{ cid, @intCast(cls.public_slots.len), @intCast(cls.group.elements.items.len) }, maintenance_, stats);
        for (cls.nodes.items, 0..) |node, ni| {
            const index: rel.Value = @intCast(ni);
            const payload: u64 = @bitCast(node.payload);
            try self.insert(owner, .nodes, &.{ cid, index, node.op, @truncate(payload), @intCast(payload >> 32), node.num_binders }, maintenance_, stats);
            for (node.children, 0..) |child, ci| {
                const pos: rel.Value = @intCast(ci);
                const canonical = sg.canonicalClassId(child.id);
                if (!canonical.isValid()) return error.InvalidProjection;
                try self.insert(owner, .children, &.{ cid, index, pos, @intFromEnum(canonical) }, maintenance_, stats);
                for (child.slots.pairs) |pair| try self.insert(owner, .slot_maps, &.{ cid, index, pos, @intFromEnum(pair.key), @intFromEnum(pair.val) }, maintenance_, stats);
            }
            for (node.direct_slots, 0..) |slot, si| try self.insert(owner, .direct_slots, &.{ cid, index, @intCast(si), @intFromEnum(slot) }, maintenance_, stats);
            for (0..node.num_binders) |bi| try self.insert(owner, .binders, &.{ cid, index, @intCast(bi), @intFromEnum(sl.Slot.binder(bi)) }, maintenance_, stats);
        }
    }
    pub fn refresh(self: *SlottedRelationalView, sg: *sl.SlottedEGraph) BridgeError!ProjectionStats {
        return self.refreshWithMaintenance(sg, null);
    }
    /// Stages fact changes; callers must run their materializer before querying.
    pub fn refreshWithDRed(self: *SlottedRelationalView, sg: *sl.SlottedEGraph, owner: *dred.DRedMaintenance) BridgeError!ProjectionStats {
        return self.refreshWithMaintenance(sg, &owner.core);
    }
    pub fn refreshWithMaintenance(self: *SlottedRelationalView, sg: *sl.SlottedEGraph, owner: ?*maint.Maintenance) BridgeError!ProjectionStats {
        if (owner) |m| if (m.db != self.db) return error.InvalidProjection;
        errdefer {
            self.valid = false;
            self.tracker.reset();
        }
        _ = try sg.rebuild();
        const cursor = self.tracker.cursor;
        const plan = try self.tracker.sync(sg);
        const old = self.owners.items.len;
        if (old < sg.classes.items.len) {
            try self.owners.resize(self.allocator, sg.classes.items.len);
            for (self.owners.items[old..]) |*entry| entry.* = .{};
        }
        var stats = ProjectionStats{ .full_scan = plan.full_scan };
        if (plan.full_scan) {
            for (0..self.owners.items.len) |id| {
                if (id < sg.classes.items.len) try self.project(sg, id, owner, &stats) else try self.erase(id, owner, &stats);
            }
        } else {
            // Retired IDs must be erased independently of their canonical survivor.
            const offset: usize = @intCast(cursor - sg.change_start);
            for (sg.change_events.items[offset..]) |raw| {
                if (raw.index() < sg.classes.items.len and !sg.classes.items[raw.index()].alive and self.owners.items[raw.index()].rows.items.len != 0) {
                    try self.erase(raw.index(), owner, &stats);
                    stats.owners_retired += 1;
                }
            }
            for (plan.classes) |id| try self.project(sg, id.index(), owner, &stats);
        }
        self.valid = true;
        return stats;
    }
};
