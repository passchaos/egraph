//! Slotted E-Graphs (`src/slotted.zig`) — First-Class Slot-Mapped Alpha-Equivalence,
//! Group-Theoretic Symmetry Orbit Redundancy Elimination & Capture-Avoiding Substitution.
//!
//! Inspired by Rudi Schneider's *Slotted E-Graphs* (PLDI 2024):
//! - Every e-class owns a canonical set of public free slots `{$0, $1, ...}` and a
//!   finite **Symmetry Group** of slot permutations discovered via equivalence merges
//!   (e.g. `add($0, $1) == add($1, $0)` or symmetric tensor `A[i, j] == A[j, i]`).
//! - Every reference to an e-class is an `AppliedId = (id, SlotMap)` mapping the class's
//!   public slots into the parent's slot scope.
//! - E-nodes with binders (`λx. body`, `sum_i expr`, `for i ...`) normalize free slots
//!   to canonical `$0, $1, ...` and bound slots to canonical `#0, #1, ...`, giving
//!   **O(1) hashcons alpha-equivalence** and **Einstein contraction index-renaming
//!   equivalence** (`sum_i sum_j A[i,j]*B[j,k] == sum_p sum_q A[p,q]*B[q,k]`) with
//!   zero de Bruijn index shifting!
//! - Group-theoretic orbit minimization collapses symmetric e-nodes into a single
//!   lexicographically minimal canonical representative, eliminating symmetry blowup!

const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const ParallelPool = @import("parallel.zig").ParallelPool;
const proof_cert_mod = @import("proof_cert.zig");

/// Named binder / tensor-axis slot identifier.
/// Values `< binder_base` are free/public slots; values `>= binder_base` are
/// canonical internal binder slots (`#0, #1, ...`) used inside normalized shapes.
pub const Slot = enum(u32) {
    _,

    pub const binder_base: u32 = 0x8000_0000;
    pub const invalid: Slot = @enumFromInt(std.math.maxInt(u32));

    pub inline fn fromIndex(idx: usize) Slot {
        return @enumFromInt(@as(u32, @intCast(idx)));
    }

    pub inline fn binder(idx: usize) Slot {
        return @enumFromInt(binder_base + @as(u32, @intCast(idx)));
    }

    pub inline fn index(self: Slot) usize {
        return @intFromEnum(self);
    }

    pub inline fn isBinder(self: Slot) bool {
        return @intFromEnum(self) >= binder_base and self != invalid;
    }
};

pub const SlotPair = struct {
    key: Slot,
    val: Slot,
};

/// Compact deterministic slot renaming map (keys strictly sorted ascending).
/// Maps a class's public slots (domain) to concrete slots in the parent scope (codomain).
pub const SlotMap = struct {
    pairs: []SlotPair = &.{},

    pub const empty: SlotMap = .{};

    pub fn deinit(self: *SlotMap, allocator: Allocator) void {
        if (self.pairs.len > 0) allocator.free(self.pairs);
        self.pairs = &.{};
    }

    pub fn clone(self: SlotMap, allocator: Allocator) Allocator.Error!SlotMap {
        if (self.pairs.len == 0) return .empty;
        const copy = try allocator.dupe(SlotPair, self.pairs);
        return .{ .pairs = copy };
    }

    /// Creates a sorted `SlotMap` from an arbitrary slice of `(key, val)` pairs.
    pub fn fromPairs(allocator: Allocator, raw: []const SlotPair) Allocator.Error!SlotMap {
        if (raw.len == 0) return .empty;
        const copy = try allocator.dupe(SlotPair, raw);
        std.mem.sort(SlotPair, copy, {}, struct {
            fn lt(_: void, a: SlotPair, b: SlotPair) bool {
                return @intFromEnum(a.key) < @intFromEnum(b.key);
            }
        }.lt);
        return .{ .pairs = copy };
    }

    /// Identity map on `slots` (`s -> s`).
    pub fn identity(allocator: Allocator, slots: []const Slot) Allocator.Error!SlotMap {
        if (slots.len == 0) return .empty;
        const out = try allocator.alloc(SlotPair, slots.len);
        for (slots, 0..) |s, i| out[i] = .{ .key = s, .val = s };
        std.mem.sort(SlotPair, out, {}, struct {
            fn lt(_: void, a: SlotPair, b: SlotPair) bool {
                return @intFromEnum(a.key) < @intFromEnum(b.key);
            }
        }.lt);
        return .{ .pairs = out };
    }

    pub inline fn len(self: SlotMap) usize {
        return self.pairs.len;
    }

    pub inline fn get(self: SlotMap, key: Slot) ?Slot {
        for (self.pairs) |p| {
            if (p.key == key) return p.val;
        }
        return null;
    }

    pub inline fn applyOrSelf(self: SlotMap, key: Slot) Slot {
        return self.get(key) orelse key;
    }

    pub inline fn isIdentity(self: SlotMap) bool {
        for (self.pairs) |p| {
            if (p.key != p.val) return false;
        }
        return true;
    }

    /// Returns inverse bijection `m^{-1}` (`val -> key`), sorted by new key.
    pub fn invert(self: SlotMap, allocator: Allocator) Allocator.Error!SlotMap {
        if (self.pairs.len == 0) return .empty;
        const out = try allocator.alloc(SlotPair, self.pairs.len);
        for (self.pairs, 0..) |p, i| out[i] = .{ .key = p.val, .val = p.key };
        std.mem.sort(SlotPair, out, {}, struct {
            fn lt(_: void, a: SlotPair, b: SlotPair) bool {
                return @intFromEnum(a.key) < @intFromEnum(b.key);
            }
        }.lt);
        return .{ .pairs = out };
    }

    /// Composes `outer(inner(k))` for every `k` in `inner.domain` whose `inner(k)` is in `outer.domain`
    /// (falling back to `inner(k)` if `outer` doesn't remap it).
    pub fn compose(outer: SlotMap, inner: SlotMap, allocator: Allocator) Allocator.Error!SlotMap {
        if (inner.pairs.len == 0) return .empty;
        const out = try allocator.alloc(SlotPair, inner.pairs.len);
        for (inner.pairs, 0..) |p, i| {
            out[i] = .{ .key = p.key, .val = outer.applyOrSelf(p.val) };
        }
        return .{ .pairs = out };
    }

    /// Composes strictly over keys present in `inner` where `outer.get(inner(k))` exists
    /// (used when dropping redundant slots during union).
    pub fn composeRestrict(outer: SlotMap, inner: SlotMap, allocator: Allocator) Allocator.Error!SlotMap {
        var count: usize = 0;
        for (inner.pairs) |p| {
            if (outer.get(p.val) != null) count += 1;
        }
        if (count == 0) return .empty;
        const out = try allocator.alloc(SlotPair, count);
        var w: usize = 0;
        for (inner.pairs) |p| {
            if (outer.get(p.val)) |v| {
                out[w] = .{ .key = p.key, .val = v };
                w += 1;
            }
        }
        return .{ .pairs = out };
    }

    /// Restricts `self` to keys present in `allowed`.
    pub fn restrict(self: SlotMap, allocator: Allocator, allowed: []const Slot) Allocator.Error!SlotMap {
        var count: usize = 0;
        for (self.pairs) |p| {
            if (std.mem.indexOfScalar(Slot, allowed, p.key) != null) count += 1;
        }
        if (count == 0) return .empty;
        const out = try allocator.alloc(SlotPair, count);
        var w: usize = 0;
        for (self.pairs) |p| {
            if (std.mem.indexOfScalar(Slot, allowed, p.key) != null) {
                out[w] = p;
                w += 1;
            }
        }
        return .{ .pairs = out };
    }

    pub fn eql(a: SlotMap, b: SlotMap) bool {
        if (a.pairs.len != b.pairs.len) return false;
        for (a.pairs, b.pairs) |pa, pb| {
            if (pa.key != pb.key or pa.val != pb.val) return false;
        }
        return true;
    }

    pub fn lexLessThan(a: SlotMap, b: SlotMap) bool {
        const n = @min(a.pairs.len, b.pairs.len);
        for (0..n) |i| {
            if (a.pairs[i].key != b.pairs[i].key) {
                return @intFromEnum(a.pairs[i].key) < @intFromEnum(b.pairs[i].key);
            }
            if (a.pairs[i].val != b.pairs[i].val) {
                return @intFromEnum(a.pairs[i].val) < @intFromEnum(b.pairs[i].val);
            }
        }
        return a.pairs.len < b.pairs.len;
    }

    pub fn hash(self: SlotMap, h_in: u64) u64 {
        var h = h_in ^ (@as(u64, self.pairs.len) *% 0x9e3779b97f4a7c15);
        for (self.pairs) |p| {
            const packed_pair: u64 = (@as(u64, @intFromEnum(p.key)) << 32) | @as(u64, @intFromEnum(p.val));
            h = (h ^ packed_pair) *% 0x517cc1b727220a95;
        }
        return h;
    }
};

/// A reference to e-class `id` with its public slots mapped via `slots`.
pub const AppliedId = struct {
    id: Id,
    slots: SlotMap = .empty,

    pub fn deinit(self: *AppliedId, allocator: Allocator) void {
        self.slots.deinit(allocator);
        self.id = .invalid;
    }

    pub fn clone(self: AppliedId, allocator: Allocator) Allocator.Error!AppliedId {
        return .{
            .id = self.id,
            .slots = try self.slots.clone(allocator),
        };
    }

    pub fn eql(a: AppliedId, b: AppliedId) bool {
        return a.id == b.id and a.slots.eql(b.slots);
    }

    pub fn hash(self: AppliedId, h_in: u64) u64 {
        const h = (h_in ^ @as(u64, @intFromEnum(self.id))) *% 0x9e3779b97f4a7c15;
        return self.slots.hash(h);
    }
};

/// Borrowed input descriptor for inserting a slotted e-node into `SlottedEGraph`.
/// - `binders`: slots bound by this operator (e.g. `λx.` or `sum_i` or `for i`).
/// - `direct_slots`: free slot occurrences attached directly to this operator (e.g. `var(x)`, `A[i, j]`).
/// - `children`: child `AppliedId`s whose slot codomains live in this node's scope.
pub const SlottedNode = struct {
    op: u32,
    payload: i64 = 0,
    binders: []const Slot = &.{},
    direct_slots: []const Slot = &.{},
    children: []const AppliedId = &.{},
};

/// Owned canonical shape stored inside `SlottedEGraph` classes & hashcons.
pub const CanonNode = struct {
    op: u32,
    payload: i64 = 0,
    num_binders: u16 = 0,
    direct_slots: []Slot = &.{},
    children: []AppliedId = &.{},

    pub fn deinit(self: *CanonNode, allocator: Allocator) void {
        if (self.direct_slots.len > 0) allocator.free(self.direct_slots);
        for (self.children) |*c| c.deinit(allocator);
        if (self.children.len > 0) allocator.free(self.children);
        self.* = .{ .op = 0 };
    }

    pub fn clone(self: CanonNode, allocator: Allocator) Allocator.Error!CanonNode {
        const ds: []Slot = if (self.direct_slots.len > 0) try allocator.dupe(Slot, self.direct_slots) else &.{};
        errdefer if (ds.len > 0) allocator.free(ds);

        const chs: []AppliedId = if (self.children.len > 0) try allocator.alloc(AppliedId, self.children.len) else &.{};
        var init_cnt: usize = 0;
        errdefer {
            for (chs[0..init_cnt]) |*c| c.deinit(allocator);
            if (chs.len > 0) allocator.free(chs);
        }
        for (self.children, 0..) |c, i| {
            chs[i] = try c.clone(allocator);
            init_cnt += 1;
        }
        return .{
            .op = self.op,
            .payload = self.payload,
            .num_binders = self.num_binders,
            .direct_slots = ds,
            .children = chs,
        };
    }

    pub fn eql(a: CanonNode, b: CanonNode) bool {
        if (a.op != b.op or a.payload != b.payload or a.num_binders != b.num_binders) return false;
        if (!std.mem.eql(Slot, a.direct_slots, b.direct_slots)) return false;
        if (a.children.len != b.children.len) return false;
        for (a.children, b.children) |ca, cb| {
            if (!ca.eql(cb)) return false;
        }
        return true;
    }

    pub fn hash(self: CanonNode) u64 {
        var h: u64 = (@as(u64, self.op) *% 0x9e3779b97f4a7c15) ^ @as(u64, @bitCast(self.payload));
        h = (h ^ @as(u64, self.num_binders)) *% 0x517cc1b727220a95;
        for (self.direct_slots) |s| {
            h = (h ^ @as(u64, @intFromEnum(s))) *% 0x9e3779b97f4a7c15;
        }
        for (self.children) |c| {
            h = c.hash(h);
        }
        return h;
    }
};

const CanonNodeContext = struct {
    pub fn hash(_: @This(), k: CanonNode) u64 {
        return k.hash();
    }
    pub fn eql(_: @This(), a: CanonNode, b: CanonNode) bool {
        return a.eql(b);
    }
};

/// Finite permutation subgroup over an e-class's canonical public slots `{$0, ..., $(k-1)}`.
pub const SymmetryGroup = struct {
    /// Closed list of automorphisms (always includes the identity when initialized).
    elements: std.ArrayList(SlotMap) = .empty,

    pub const max_elements: usize = 64;

    pub fn deinit(self: *SymmetryGroup, allocator: Allocator) void {
        for (self.elements.items) |*m| m.deinit(allocator);
        self.elements.deinit(allocator);
    }

    pub fn initIdentity(allocator: Allocator, public_slots: []const Slot) Allocator.Error!SymmetryGroup {
        var g = SymmetryGroup{};
        errdefer g.deinit(allocator);
        var id_map = try SlotMap.identity(allocator, public_slots);
        errdefer id_map.deinit(allocator);
        try g.elements.append(allocator, id_map);
        return g;
    }

    pub fn clone(self: *const SymmetryGroup, allocator: Allocator) Allocator.Error!SymmetryGroup {
        var copy = SymmetryGroup{};
        errdefer copy.deinit(allocator);
        try copy.elements.ensureTotalCapacity(allocator, self.elements.items.len);
        for (self.elements.items) |elem| {
            copy.elements.appendAssumeCapacity(try elem.clone(allocator));
        }
        return copy;
    }

    pub fn contains(self: *const SymmetryGroup, perm: SlotMap) bool {
        for (self.elements.items) |m| {
            if (m.eql(perm)) return true;
        }
        return false;
    }

    /// Inserts generator `perm` and closes the finite subgroup under composition (capped at `max_elements`).
    /// Returns `true` if the symmetry group strictly grew!
    pub fn addGenerator(self: *SymmetryGroup, allocator: Allocator, perm: SlotMap) Allocator.Error!bool {
        if (perm.isIdentity() or self.contains(perm)) return false;
        if (self.elements.items.len >= max_elements) return false;

        try self.elements.ensureUnusedCapacity(allocator, 1);
        const copy = try perm.clone(allocator);
        self.elements.appendAssumeCapacity(copy);

        // BFS closure under right & left composition until fixpoint or `max_elements`.
        var idx: usize = 0;
        while (idx < self.elements.items.len and self.elements.items.len < max_elements) : (idx += 1) {
            const cur_len = self.elements.items.len;
            for (0..cur_len) |j| {
                if (self.elements.items.len >= max_elements) break;
                var prod = try self.elements.items[idx].compose(self.elements.items[j], allocator);
                if (!self.contains(prod)) {
                    self.elements.append(allocator, prod) catch |e| {
                        prod.deinit(allocator);
                        return e;
                    };
                } else {
                    prod.deinit(allocator);
                }
            }
        }
        return true;
    }

    /// Returns the lexicographically minimal equivalent `m ∘ g` across `g ∈ self.elements`,
    /// collapsing symmetric references into ONE unique canonical representative!
    pub fn minimizeSlotMap(self: *const SymmetryGroup, allocator: Allocator, m: SlotMap) Allocator.Error!SlotMap {
        var best = try m.clone(allocator);
        errdefer best.deinit(allocator);
        if (self.elements.items.len <= 1) return best;

        for (self.elements.items) |g| {
            var cand = try m.compose(g, allocator);
            if (cand.lexLessThan(best)) {
                best.deinit(allocator);
                best = cand;
            } else {
                cand.deinit(allocator);
            }
        }
        return best;
    }
};

pub const SlottedStats = struct {
    live_classes: usize,
    total_nodes: usize,
    non_trivial_symmetry_classes: usize,
    total_symmetry_elements: usize,
    redundant_eliminated: usize,
};

/// Slotted E-Graph with automatic alpha-equivalence, group-theoretic symmetry
/// orbit redundancy elimination, congruence closure, and capture-avoiding substitution.
pub const SlottedEGraph = struct {
    pub const UfEntry = struct {
        parent: Id,
        /// Maps `self.public_slots` -> `parent.public_slots` (for surviving shared slots).
        perm: SlotMap = .empty,
    };

    pub const SlottedClass = struct {
        id: Id,
        alive: bool = true,
        /// Canonical public slots `[$0, $1, ..., $(k-1)]`.
        public_slots: []Slot = &.{},
        nodes: std.ArrayList(CanonNode) = .empty,
        group: SymmetryGroup = .{},
        /// Parent classes whose canonical e-nodes reference this e-class (for O(delta) rebuild).
        parents: std.ArrayList(Id) = .empty,

        pub fn addParent(self: *SlottedClass, allocator: Allocator, pid: Id) Allocator.Error!void {
            if (std.mem.indexOfScalar(Id, self.parents.items, pid) == null) {
                try self.parents.append(allocator, pid);
            }
        }

        pub fn deinit(self: *SlottedClass, allocator: Allocator) void {
            if (self.public_slots.len > 0) allocator.free(self.public_slots);
            self.public_slots = &.{};
            for (self.nodes.items) |*n| n.deinit(allocator);
            self.nodes.deinit(allocator);
            self.nodes = .empty;
            self.group.deinit(allocator);
            self.group = .{};
            self.parents.deinit(allocator);
            self.parents = .empty;
            self.alive = false;
        }
    };

    allocator: Allocator,
    uf: std.ArrayList(UfEntry) = .empty,
    classes: std.ArrayList(SlottedClass) = .empty,
    hashcons: std.HashMapUnmanaged(CanonNode, Id, CanonNodeContext, 80) = .empty,
    /// Borrowed hashcons keys of merged classes. Keep their old AppliedId aliases
    /// visible throughout a batch of rewrites, then evict them at the repair boundary.
    memo_aliases: std.ArrayList(CanonNode) = .empty,
    /// The common one-node local merge needs no alias-buffer heap allocation.
    memo_alias_inline: ?CanonNode = null,
    dirty_worklist: std.ArrayList(Id) = .empty,
    dirty_mark: std.ArrayList(u8) = .empty,
    dirty: bool = false,
    hashcons_rebuild_required: bool = false,
    next_slot_id: u32 = 1000,
    redundant_eliminated: usize = 0,
    /// Live-node count, maintained at mutation commits and snapshot restore.
    /// Node-limit checks in saturation must not scan every class for every match.
    total_nodes: usize = 0,
    total_classes: usize = 0,
    total_symmetry_elements: usize = 0,
    rebuild_classes_touched: usize = 0,
    /// Bounded mutation/repair event log for persistent semi-naive match trackers.
    /// Entries are canonicalized when consumed; lagging trackers safely fall back.
    change_events: std.ArrayList(Id) = .empty,
    change_start: u64 = 0,
    change_overflow: bool = false,
    /// Optional zero-overhead O(delta) checkpoint undo stack (`null` when inactive).
    undo_state: ?*SlottedUndoState = null,

    pub const CheckpointToken = struct {
        depth: usize,
    };

    const SavedSlottedClass = struct {
        alive: bool,
        public_slots: []Slot = &.{},
        nodes: std.ArrayList(CanonNode) = .empty,
        group: SymmetryGroup = .{},
        parents: std.ArrayList(Id) = .empty,

        fn deinit(self: *SavedSlottedClass, allocator: Allocator) void {
            if (self.public_slots.len > 0) allocator.free(self.public_slots);
            for (self.nodes.items) |*n| n.deinit(allocator);
            self.nodes.deinit(allocator);
            self.group.deinit(allocator);
            self.parents.deinit(allocator);
        }
    };

    const SlottedCheckpointFrame = struct {
        classes_len: usize,
        dirty: bool,
        next_slot_id: u32,
        redundant_eliminated: usize,
        total_nodes: usize,
        total_classes: usize,
        total_symmetry_elements: usize,
        saved_dirty_worklist: []Id = &.{},
        saved_uf: std.AutoHashMapUnmanaged(u32, UfEntry) = .empty,
        saved_classes: std.AutoHashMapUnmanaged(u32, SavedSlottedClass) = .empty,

        fn deinit(self: *SlottedCheckpointFrame, allocator: Allocator) void {
            if (self.saved_dirty_worklist.len > 0) allocator.free(self.saved_dirty_worklist);
            var uit = self.saved_uf.valueIterator();
            while (uit.next()) |ue| ue.perm.deinit(allocator);
            self.saved_uf.deinit(allocator);
            var cit = self.saved_classes.valueIterator();
            while (cit.next()) |sc| sc.deinit(allocator);
            self.saved_classes.deinit(allocator);
        }
    };

    const SlottedUndoState = struct {
        stack: std.ArrayList(SlottedCheckpointFrame) = .empty,

        fn deinit(self: *SlottedUndoState, allocator: Allocator) void {
            for (self.stack.items) |*fr| fr.deinit(allocator);
            self.stack.deinit(allocator);
        }
    };

    fn reserveChange(self: *SlottedEGraph) Allocator.Error!void {
        try self.change_events.ensureUnusedCapacity(self.allocator, 1);
    }
    fn noteChanged(self: *SlottedEGraph, id: Id) void {
        const limit = @max(@as(usize, 1024), self.classes.items.len *| 4);
        if (self.change_events.items.len >= limit) {
            const drop = self.change_events.items.len / 2;
            std.mem.copyForwards(Id, self.change_events.items, self.change_events.items[drop..]);
            self.change_events.shrinkRetainingCapacity(self.change_events.items.len - drop);
            self.change_start +|= @intCast(drop);
        }
        if (self.change_start == std.math.maxInt(u64) or self.change_events.items.len >= std.math.maxInt(u64) - self.change_start) self.change_overflow = true;
        self.change_events.appendAssumeCapacity(id);
    }
    pub fn canonicalClassId(self: *const SlottedEGraph, id: Id) Id {
        return if (id.index() < self.uf.items.len) self.findRootId(id) else Id.invalid;
    }

    pub fn init(allocator: Allocator) SlottedEGraph {
        return .{ .allocator = allocator };
    }

    /// Rebuilds the internal `hashcons` map directly from all live classes' canonical
    /// e-nodes (used during zero-realloc `EGRPH02` binary snapshot restore).
    pub fn rebuildHashconsFromClasses(self: *SlottedEGraph) Allocator.Error!void {
        self.memo_aliases.clearRetainingCapacity();
        self.memo_alias_inline = null;
        var it = self.hashcons.keyIterator();
        while (it.next()) |k| k.deinit(self.allocator);
        self.hashcons.clearRetainingCapacity();

        var total: usize = 0;
        self.total_classes = 0;
        self.total_symmetry_elements = 0;
        for (self.classes.items) |c| {
            if (c.alive) {
                total += c.nodes.items.len;
                self.total_classes += 1;
                self.total_symmetry_elements += c.group.elements.items.len;
            }
        }
        self.total_nodes = total;
        if (total > 0) {
            try self.hashcons.ensureTotalCapacity(self.allocator, @intCast(total));
        }
        for (self.classes.items) |*c| c.parents.clearRetainingCapacity();
        for (self.classes.items) |c| {
            if (!c.alive) continue;
            for (c.nodes.items) |n| {
                for (n.children) |ch| {
                    try self.classes.items[self.findRootId(ch.id).index()].addParent(self.allocator, c.id);
                }
                const gop = try self.hashcons.getOrPut(self.allocator, n);
                if (!gop.found_existing) {
                    const cloned = n.clone(self.allocator) catch |e| {
                        self.hashcons.removeByPtr(gop.key_ptr);
                        return e;
                    };
                    gop.key_ptr.* = cloned;
                    gop.value_ptr.* = c.id;
                }
            }
        }
        self.dirty_worklist.clearRetainingCapacity();
        self.dirty_mark.clearRetainingCapacity();
        self.change_start +|= @as(u64, @intCast(self.change_events.items.len)) +| 1;
        self.change_events.clearRetainingCapacity();
        if (self.change_start == std.math.maxInt(u64)) self.change_overflow = true;
    }

    fn markDirty(self: *SlottedEGraph, cid: Id) Allocator.Error!void {
        const idx = cid.index();
        if (idx >= self.classes.items.len) return;
        if (self.dirty_mark.items.len < self.classes.items.len) {
            const old_len = self.dirty_mark.items.len;
            try self.dirty_mark.resize(self.allocator, self.classes.items.len);
            @memset(self.dirty_mark.items[old_len..], 0);
        }
        if (self.dirty_mark.items[idx] == 0) {
            try self.dirty_worklist.append(self.allocator, cid);
            self.dirty_mark.items[idx] = 1;
        }
    }

    fn evictMemoAliases(self: *SlottedEGraph) void {
        // Multiple merged nodes can borrow the same key. Remove every alias before
        // freeing any key, compacting detached ownership into this same buffer;
        // later duplicate lookups must never hash already-freed child/slot arrays.
        var inline_owned: ?CanonNode = null;
        if (self.memo_alias_inline) |key| {
            if (self.hashcons.fetchRemove(key)) |kv| inline_owned = kv.key;
            self.memo_alias_inline = null;
        }
        var removed: usize = 0;
        for (self.memo_aliases.items) |key| {
            if (self.hashcons.fetchRemove(key)) |kv| {
                self.memo_aliases.items[removed] = kv.key;
                removed += 1;
            }
        }
        if (inline_owned) |*key| key.deinit(self.allocator);
        for (self.memo_aliases.items[0..removed]) |*key| key.deinit(self.allocator);
        self.memo_aliases.clearRetainingCapacity();
    }

    fn growSymmetry(self: *SlottedEGraph, cid: Id, perm: SlotMap) Allocator.Error!bool {
        const cls = &self.classes.items[cid.index()];
        if (perm.isIdentity() or cls.group.contains(perm) or
            cls.group.elements.items.len >= SymmetryGroup.max_elements) return false;
        // Publish a closed new group only after its allocations and dirty marks succeed.
        var group = try cls.group.clone(self.allocator);
        defer group.deinit(self.allocator);
        if (!try group.addGenerator(self.allocator, perm)) return false;
        try self.recordClassUndo(cid);
        try self.markDirty(cid);
        for (cls.parents.items) |pid| try self.markDirty(self.findRootId(pid));
        try self.reserveChange();
        self.total_symmetry_elements = self.total_symmetry_elements - cls.group.elements.items.len + group.elements.items.len;
        cls.group.deinit(self.allocator);
        cls.group = group;
        group = .{};
        self.noteChanged(cid);
        self.dirty = true;
        return true;
    }

    fn invalidateRebuild(self: *SlottedEGraph) void {
        // A failed mutation/rebuild remains deinitializable and can be retried using
        // a full canonical pass rather than losing an unfinished dirty wave.
        self.dirty = true;
        self.hashcons_rebuild_required = true;
        self.dirty_worklist.clearRetainingCapacity();
        @memset(self.dirty_mark.items, 0);
    }

    /// Reference/full rebuild for callers that explicitly need a whole-graph audit.
    pub fn rebuildAll(self: *SlottedEGraph) Allocator.Error!usize {
        self.invalidateRebuild();
        return self.rebuild();
    }

    fn findRootId(self: *const SlottedEGraph, id: Id) Id {
        var cur = id;
        while (self.uf.items[cur.index()].parent != cur) {
            cur = self.uf.items[cur.index()].parent;
        }
        return cur;
    }

    pub fn deinit(self: *SlottedEGraph) void {
        for (self.uf.items) |*e| e.perm.deinit(self.allocator);
        self.uf.deinit(self.allocator);

        for (self.classes.items) |*c| c.deinit(self.allocator);
        self.classes.deinit(self.allocator);

        var it = self.hashcons.keyIterator();
        while (it.next()) |k| k.deinit(self.allocator);
        self.hashcons.deinit(self.allocator);
        self.memo_aliases.deinit(self.allocator);

        self.dirty_worklist.deinit(self.allocator);
        self.dirty_mark.deinit(self.allocator);
        self.change_events.deinit(self.allocator);
        if (self.undo_state) |u| {
            u.deinit(self.allocator);
            self.allocator.destroy(u);
        }
    }

    // ------------------------------------------------------------------------
    // G21: Incremental O(delta) Push/Pop Checkpoints on `SlottedEGraph`
    // ------------------------------------------------------------------------

    inline fn recordClassUndo(self: *SlottedEGraph, cid: Id) Allocator.Error!void {
        if (self.undo_state) |u| return self.recordClassUndoSlow(u, cid);
    }

    noinline fn recordClassUndoSlow(self: *SlottedEGraph, u: *SlottedUndoState, cid: Id) Allocator.Error!void {
        const cp = &u.stack.items[u.stack.items.len - 1];
        const idx: u32 = @intCast(cid.index());
        if (idx >= cp.classes_len) return;
        const gop = try cp.saved_classes.getOrPut(self.allocator, idx);
        if (gop.found_existing) return;
        errdefer _ = cp.saved_classes.remove(idx);

        const cls = &self.classes.items[idx];
        var saved = SavedSlottedClass{ .alive = cls.alive };
        errdefer saved.deinit(self.allocator);
        if (cls.alive) {
            if (cls.public_slots.len > 0) saved.public_slots = try self.allocator.dupe(Slot, cls.public_slots);
            try saved.nodes.ensureTotalCapacity(self.allocator, cls.nodes.items.len);
            for (cls.nodes.items) |*n| saved.nodes.appendAssumeCapacity(try n.clone(self.allocator));
            saved.group = try cls.group.clone(self.allocator);
            try saved.parents.appendSlice(self.allocator, cls.parents.items);
        }
        gop.value_ptr.* = saved;
    }

    inline fn recordUfUndo(self: *SlottedEGraph, cid: Id) Allocator.Error!void {
        if (self.undo_state) |u| return self.recordUfUndoSlow(u, cid);
    }

    noinline fn recordUfUndoSlow(self: *SlottedEGraph, u: *SlottedUndoState, cid: Id) Allocator.Error!void {
        const cp = &u.stack.items[u.stack.items.len - 1];
        const idx: u32 = @intCast(cid.index());
        if (idx >= cp.classes_len) return;
        const gop = try cp.saved_uf.getOrPut(self.allocator, idx);
        if (gop.found_existing) return;
        errdefer _ = cp.saved_uf.remove(idx);
        const cur = &self.uf.items[idx];
        gop.value_ptr.* = .{
            .parent = cur.parent,
            .perm = try cur.perm.clone(self.allocator),
        };
    }

    /// Pushes an O(delta) undo checkpoint onto this `SlottedEGraph` (supports nesting).
    pub noinline fn checkpoint(self: *SlottedEGraph) Allocator.Error!CheckpointToken {
        const a = self.allocator;
        const saved_dw: []Id = if (self.dirty_worklist.items.len > 0) try a.dupe(Id, self.dirty_worklist.items) else &.{};
        errdefer if (saved_dw.len > 0) a.free(saved_dw);

        var created = false;
        const st: *SlottedUndoState = self.undo_state orelse blk: {
            const ptr = try a.create(SlottedUndoState);
            ptr.* = .{};
            created = true;
            break :blk ptr;
        };
        errdefer if (created) a.destroy(st);

        try st.stack.append(a, .{
            .classes_len = self.classes.items.len,
            .dirty = self.dirty,
            .next_slot_id = self.next_slot_id,
            .redundant_eliminated = self.redundant_eliminated,
            .total_nodes = self.total_nodes,
            .total_classes = self.total_classes,
            .total_symmetry_elements = self.total_symmetry_elements,
            .saved_dirty_worklist = saved_dw,
        });
        self.undo_state = st;
        return .{ .depth = st.stack.items.len };
    }

    pub inline fn checkpointDepth(self: *const SlottedEGraph) usize {
        return if (self.undo_state) |u| u.stack.items.len else 0;
    }

    /// Commits (keeps) all mutations since `token`, merging undo logs into any outer scope.
    pub noinline fn commitCheckpoint(self: *SlottedEGraph, token: CheckpointToken) Allocator.Error!void {
        const a = self.allocator;
        const st = self.undo_state.?;
        std.debug.assert(token.depth >= 1 and token.depth <= st.stack.items.len);
        while (st.stack.items.len >= token.depth) {
            var top = st.stack.pop().?;
            if (st.stack.items.len == 0) {
                top.deinit(a);
                st.deinit(a);
                a.destroy(st);
                self.undo_state = null;
                break;
            }
            const parent = &st.stack.items[st.stack.items.len - 1];
            errdefer st.stack.appendAssumeCapacity(top);
            try parent.saved_uf.ensureUnusedCapacity(a, top.saved_uf.count());
            try parent.saved_classes.ensureUnusedCapacity(a, top.saved_classes.count());

            var uit = top.saved_uf.iterator();
            while (uit.next()) |e| {
                if (e.key_ptr.* < parent.classes_len and !parent.saved_uf.contains(e.key_ptr.*)) {
                    parent.saved_uf.putAssumeCapacity(e.key_ptr.*, e.value_ptr.*);
                    e.value_ptr.* = .{ .parent = Id.invalid, .perm = .empty };
                }
            }
            var cit = top.saved_classes.iterator();
            while (cit.next()) |e| {
                if (e.key_ptr.* < parent.classes_len and !parent.saved_classes.contains(e.key_ptr.*)) {
                    parent.saved_classes.putAssumeCapacity(e.key_ptr.*, e.value_ptr.*);
                    e.value_ptr.* = .{ .alive = false };
                }
            }
            top.deinit(a);
        }
    }

    /// Rolls back all mutations since `token` in O(delta) time (restoring UF slot maps,
    /// symmetry groups, alpha-equivalent hashcons entries, and touched classes without cloning!).
    pub noinline fn rollback(self: *SlottedEGraph, token: CheckpointToken) Allocator.Error!void {
        const a = self.allocator;
        const st = self.undo_state.?;
        std.debug.assert(token.depth >= 1 and token.depth <= st.stack.items.len);

        // Pre-clone restored hashcons keys & reserve dirty buffers before mutating so rollback is OOM-atomic!
        var total_restored_nodes: usize = 0;
        var max_dw: usize = 0;
        var fi = st.stack.items.len;
        while (fi >= token.depth) : (fi -= 1) {
            const cp = &st.stack.items[fi - 1];
            max_dw = @max(max_dw, cp.saved_dirty_worklist.len);
            var cit = cp.saved_classes.valueIterator();
            while (cit.next()) |sc| {
                if (sc.alive) total_restored_nodes += sc.nodes.items.len;
            }
        }
        try self.dirty_worklist.ensureTotalCapacity(a, max_dw);
        try self.hashcons.ensureUnusedCapacity(a, @intCast(total_restored_nodes));

        const cloned_keys: []CanonNode = if (total_restored_nodes > 0) try a.alloc(CanonNode, total_restored_nodes) else &.{};
        var ck_built: usize = 0;
        errdefer {
            for (cloned_keys[0..ck_built]) |*k| k.deinit(a);
            if (total_restored_nodes > 0) a.free(cloned_keys);
        }
        fi = st.stack.items.len;
        while (fi >= token.depth) : (fi -= 1) {
            const cp = &st.stack.items[fi - 1];
            var cit = cp.saved_classes.valueIterator();
            while (cit.next()) |sc| {
                if (sc.alive) {
                    for (sc.nodes.items) |*n| {
                        cloned_keys[ck_built] = try n.clone(a);
                        ck_built += 1;
                    }
                }
            }
        }
        defer if (total_restored_nodes > 0) a.free(cloned_keys);

        var ck_cursor: usize = 0;
        while (st.stack.items.len >= token.depth) {
            var cp = st.stack.pop().?;
            defer cp.deinit(a);

            self.evictMemoAliases();

            // 1. Evict hashcons entries for post-checkpoint classes and touched pre-checkpoint classes.
            for (cp.classes_len..self.classes.items.len) |ci| {
                const cls = &self.classes.items[ci];
                if (!cls.alive) continue;
                for (cls.nodes.items) |cn| {
                    if (self.hashcons.fetchRemove(cn)) |kv| {
                        var k = kv.key;
                        k.deinit(a);
                    }
                }
            }
            var cit1 = cp.saved_classes.keyIterator();
            while (cit1.next()) |kp| {
                const cls = &self.classes.items[kp.*];
                if (!cls.alive) continue;
                for (cls.nodes.items) |cn| {
                    if (self.hashcons.fetchRemove(cn)) |kv| {
                        var k = kv.key;
                        k.deinit(a);
                    }
                }
            }

            // 2. Restore UF entries & truncate newly added UF/class slots.
            var uit = cp.saved_uf.iterator();
            while (uit.next()) |e| {
                const idx = e.key_ptr.*;
                self.uf.items[idx].perm.deinit(a);
                self.uf.items[idx] = e.value_ptr.*;
                e.value_ptr.* = .{ .parent = Id.invalid, .perm = .empty };
            }
            while (self.uf.items.len > cp.classes_len) {
                var ue = self.uf.pop().?;
                ue.perm.deinit(a);
            }
            while (self.classes.items.len > cp.classes_len) {
                var dropped = self.classes.pop().?;
                dropped.deinit(a);
            }

            // 3. Restore touched pre-checkpoint classes & re-insert their hashcons keys.
            var cit2 = cp.saved_classes.iterator();
            while (cit2.next()) |e| {
                const ci = e.key_ptr.*;
                const sc = e.value_ptr;
                const dst = &self.classes.items[ci];
                dst.deinit(a);
                dst.* = .{
                    .id = Id.fromIndex(ci),
                    .alive = sc.alive,
                    .public_slots = sc.public_slots,
                    .nodes = sc.nodes,
                    .group = sc.group,
                    .parents = sc.parents,
                };
                sc.* = .{ .alive = false };
                if (dst.alive) {
                    for (dst.nodes.items) |_| {
                        var k = cloned_keys[ck_cursor];
                        ck_cursor += 1;
                        const gop = self.hashcons.getOrPutAssumeCapacity(k);
                        if (gop.found_existing) {
                            k.deinit(a);
                        } else {
                            gop.key_ptr.* = k;
                        }
                        gop.value_ptr.* = Id.fromIndex(ci);
                    }
                }
            }

            // 4. Restore scalars, dirty worklist & invalidate lagging delta trackers.
            self.dirty = cp.dirty;
            self.hashcons_rebuild_required = false;
            self.next_slot_id = cp.next_slot_id;
            self.redundant_eliminated = cp.redundant_eliminated;
            self.total_nodes = cp.total_nodes;
            self.total_classes = cp.total_classes;
            self.total_symmetry_elements = cp.total_symmetry_elements;
            self.dirty_worklist.clearRetainingCapacity();
            self.dirty_worklist.appendSliceAssumeCapacity(cp.saved_dirty_worklist);
            if (self.dirty_mark.items.len > cp.classes_len) {
                self.dirty_mark.shrinkRetainingCapacity(cp.classes_len);
            }
            @memset(self.dirty_mark.items, 0);
            for (self.dirty_worklist.items) |dw| {
                if (dw.index() < self.dirty_mark.items.len) self.dirty_mark.items[dw.index()] = 1;
            }
            self.change_start +|= @as(u64, @intCast(self.change_events.items.len)) +| 1;
            self.change_events.clearRetainingCapacity();

            if (st.stack.items.len == 0) {
                st.deinit(a);
                a.destroy(st);
                self.undo_state = null;
                break;
            }
        }
    }

    fn reserveSlot(self: *SlottedEGraph, slot: Slot) void {
        const raw = @intFromEnum(slot);
        if (raw < Slot.binder_base and raw >= self.next_slot_id) self.next_slot_id = raw + 1;
    }

    /// Allocates a fresh `Slot` distinct from canonical slots and all supplied free names.
    /// The free-slot namespace must not be exhausted (`next_slot_id < binder_base`).
    pub fn freshSlot(self: *SlottedEGraph) Slot {
        const s: Slot = @enumFromInt(self.next_slot_id);
        self.next_slot_id += 1;
        return s;
    }

    pub fn liveClassCount(self: *const SlottedEGraph) usize {
        return self.total_classes;
    }

    pub fn symmetryElementCount(self: *const SlottedEGraph) usize {
        return self.total_symmetry_elements;
    }

    pub fn nodeCount(self: *const SlottedEGraph) usize {
        return self.total_nodes;
    }

    pub fn stats(self: *const SlottedEGraph) SlottedStats {
        var live: usize = 0;
        var nodes: usize = 0;
        var sym_classes: usize = 0;
        var sym_elems: usize = 0;
        for (self.classes.items) |c| {
            if (!c.alive) continue;
            live += 1;
            nodes += c.nodes.items.len;
            sym_elems += c.group.elements.items.len;
            if (c.group.elements.items.len > 1) sym_classes += 1;
        }
        return .{
            .live_classes = live,
            .total_nodes = nodes,
            .non_trivial_symmetry_classes = sym_classes,
            .total_symmetry_elements = sym_elems,
            .redundant_eliminated = self.redundant_eliminated,
        };
    }

    /// Canonicalizes an `AppliedId` through Union-Find slot-renaming chains AND minimizes
    /// its `SlotMap` across the canonical e-class's symmetry orbit!
    pub fn findApplied(self: *const SlottedEGraph, app: AppliedId) Allocator.Error!AppliedId {
        var cur_id = app.id;
        var cur_map = try app.slots.clone(self.allocator);
        errdefer cur_map.deinit(self.allocator);

        while (self.uf.items[cur_id.index()].parent != cur_id) {
            const entry = self.uf.items[cur_id.index()];
            // `entry.perm` maps `parent.public_slots -> cur.public_slots`!
            // So `new_map(p_slot) = cur_map(entry.perm(p_slot))`.
            const next_map = try cur_map.composeRestrict(entry.perm, self.allocator);
            cur_map.deinit(self.allocator);
            cur_map = next_map;
            cur_id = entry.parent;
        }

        // Minimize `cur_map` over `classes[cur_id].group` symmetry orbit!
        const min_map = try self.classes.items[cur_id.index()].group.minimizeSlotMap(self.allocator, cur_map);
        cur_map.deinit(self.allocator);
        return .{ .id = cur_id, .slots = min_map };
    }

    /// Returns `true` iff `a` and `b` represent the EXACT same slotted term modulo
    /// alpha-equivalence, congruence closure, and discovered symmetry orbits!
    pub fn areEquiv(self: *const SlottedEGraph, a: AppliedId, b: AppliedId) Allocator.Error!bool {
        var ca = try self.findApplied(a);
        defer ca.deinit(self.allocator);
        var cb = try self.findApplied(b);
        defer cb.deinit(self.allocator);
        return ca.eql(cb);
    }

    const NormalizedResult = struct {
        shape: CanonNode,
        /// Maps canonical public slots `[$0, ...]` -> caller's original free slots.
        public_map: SlotMap,

        fn deinit(self: *NormalizedResult, allocator: Allocator) void {
            self.shape.deinit(allocator);
            self.public_map.deinit(allocator);
        }
    };

    /// Normalizes a `SlottedNode` into `(CanonNode shape, SlotMap public_map)`:
    /// - Canonicalizes all child `AppliedId`s (Union-Find + symmetry orbit minimization).
    /// - Assigns canonical binder slots `#0, #1, ...` to `node.binders`.
    /// - Assigns canonical public free slots `$0, $1, ...` in deterministic first-appearance order.
    fn normalizeNode(self: *const SlottedEGraph, node: SlottedNode) Allocator.Error!NormalizedResult {
        // 1. Canonicalize all children first.
        const canon_chs: []AppliedId = if (node.children.len > 0)
            try self.allocator.alloc(AppliedId, node.children.len)
        else
            &.{};
        var ch_init: usize = 0;
        errdefer {
            for (canon_chs[0..ch_init]) |*c| c.deinit(self.allocator);
            if (canon_chs.len > 0) self.allocator.free(canon_chs);
        }
        for (node.children, 0..) |ch, i| {
            canon_chs[i] = try self.findApplied(ch);
            ch_init += 1;
        }

        // 2. Discover free slots in deterministic first-appearance order, excluding `binders`.
        var free_list: std.ArrayList(Slot) = .empty;
        defer free_list.deinit(self.allocator);

        for (node.direct_slots) |s| {
            if (std.mem.indexOfScalar(Slot, node.binders, s) == null and
                std.mem.indexOfScalar(Slot, free_list.items, s) == null)
            {
                try free_list.append(self.allocator, s);
            }
        }
        for (canon_chs) |ch| {
            for (ch.slots.pairs) |p| {
                const s = p.val;
                if (std.mem.indexOfScalar(Slot, node.binders, s) == null and
                    std.mem.indexOfScalar(Slot, free_list.items, s) == null)
                {
                    try free_list.append(self.allocator, s);
                }
            }
        }

        // Helper mapping an arbitrary slot `s` -> `#b` (if binder) or `$k` (if free).
        const mapSlot = struct {
            fn f(s: Slot, binders: []const Slot, frees: []const Slot) Slot {
                if (std.mem.indexOfScalar(Slot, binders, s)) |bi| return Slot.binder(bi);
                if (std.mem.indexOfScalar(Slot, frees, s)) |fi| return Slot.fromIndex(fi);
                return s;
            }
        }.f;

        // 3. Rewrite direct_slots and child AppliedId codomains into canonical `$k` / `#b` space,
        //    and re-minimize every child across its symmetry orbit in canonical slot space!
        const ds: []Slot = if (node.direct_slots.len > 0)
            try self.allocator.alloc(Slot, node.direct_slots.len)
        else
            &.{};
        errdefer if (ds.len > 0) self.allocator.free(ds);
        for (node.direct_slots, 0..) |s, i| {
            ds[i] = mapSlot(s, node.binders, free_list.items);
        }

        for (canon_chs) |*ch| {
            for (ch.slots.pairs) |*p| {
                p.val = mapSlot(p.val, node.binders, free_list.items);
            }
            const min_m = try self.classes.items[ch.id.index()].group.minimizeSlotMap(self.allocator, ch.slots);
            ch.slots.deinit(self.allocator);
            ch.slots = min_m;
        }

        // 4. Build `public_map`: `$k -> free_list[k]`.
        const pub_pairs: []SlotPair = if (free_list.items.len > 0)
            try self.allocator.alloc(SlotPair, free_list.items.len)
        else
            &.{};
        errdefer if (pub_pairs.len > 0) self.allocator.free(pub_pairs);
        for (free_list.items, 0..) |orig_s, i| {
            pub_pairs[i] = .{ .key = Slot.fromIndex(i), .val = orig_s };
        }

        return .{
            .shape = .{
                .op = node.op,
                .payload = node.payload,
                .num_binders = @intCast(node.binders.len),
                .direct_slots = ds,
                .children = canon_chs,
            },
            .public_map = .{ .pairs = pub_pairs },
        };
    }

    /// Inserts a slotted e-node with O(1) alpha-equivalence & symmetry-orbit hashconsing!
    /// Caller owns the returned `AppliedId` (call `deinit(allocator)`).
    pub fn add(self: *SlottedEGraph, node: SlottedNode) Allocator.Error!AppliedId {
        // Caller-provided names may overlap the initial fresh-slot range. Reserve them
        // before any capture-avoiding beta/substitution helper allocates fresh binders.
        for (node.binders) |slot| self.reserveSlot(slot);
        for (node.direct_slots) |slot| self.reserveSlot(slot);
        for (node.children) |child| {
            for (child.slots.pairs) |pair| self.reserveSlot(pair.val);
        }
        var norm = try self.normalizeNode(node);
        errdefer norm.deinit(self.allocator);

        if (self.hashcons.get(norm.shape)) |existing_id| {
            norm.shape.deinit(self.allocator);
            const raw_app = AppliedId{ .id = existing_id, .slots = norm.public_map };
            const canon_app = try self.findApplied(raw_app);
            norm.public_map.deinit(self.allocator);
            return canon_app;
        }

        // Allocate a fresh canonical e-class with `public_slots = [$0, ..., $(k-1)]`.
        const new_id = Id.fromIndex(self.classes.items.len);
        const k = norm.public_map.len();

        var cls = SlottedClass{
            .id = new_id,
            .alive = true,
        };
        errdefer cls.deinit(self.allocator);

        cls.public_slots = if (k > 0) try self.allocator.alloc(Slot, k) else &.{};
        for (0..k) |i| cls.public_slots[i] = Slot.fromIndex(i);
        cls.group = try SymmetryGroup.initIdentity(self.allocator, cls.public_slots);

        var shape_for_hc = try norm.shape.clone(self.allocator);
        errdefer shape_for_hc.deinit(self.allocator);

        try cls.nodes.append(self.allocator, norm.shape);
        norm.shape = .{ .op = 0 }; // moved into `cls.nodes`

        // Reserve edges first, but do not publish a not-yet-existing parent Id on OOM.
        for (cls.nodes.items[0].children) |ch| {
            const root_ch = self.findRootId(ch.id);
            try self.recordClassUndo(root_ch);
            try self.classes.items[root_ch.index()].parents.ensureUnusedCapacity(self.allocator, 1);
        }
        try self.uf.ensureUnusedCapacity(self.allocator, 1);
        try self.classes.ensureUnusedCapacity(self.allocator, 1);
        try self.reserveChange();
        try self.hashcons.put(self.allocator, shape_for_hc, new_id);
        shape_for_hc = .{ .op = 0 };

        // Infallible commit: graph nodes, UF, hashcons, and adjacency become visible together.
        self.uf.appendAssumeCapacity(.{ .parent = new_id });
        self.classes.appendAssumeCapacity(cls);
        self.total_nodes += 1;
        self.total_classes += 1;
        self.total_symmetry_elements += cls.group.elements.items.len;
        self.noteChanged(new_id);
        cls = .{ .id = new_id, .alive = false };
        for (self.classes.items[new_id.index()].nodes.items[0].children) |ch| {
            const parent_list = &self.classes.items[self.findRootId(ch.id).index()].parents;
            if (std.mem.indexOfScalar(Id, parent_list.items, new_id) == null) {
                parent_list.appendAssumeCapacity(new_id);
            }
        }

        const out = AppliedId{ .id = new_id, .slots = norm.public_map };
        norm.public_map = .empty;
        return out;
    }

    /// Unifies two `AppliedId`s (`a == b`):
    /// - If `a` and `b` share the same canonical class, extracts their slot automorphism
    ///   and adds it to the class's `SymmetryGroup` (enabling orbit redundancy elimination!).
    /// - If `a` and `b` lie in distinct classes, merges them along their shared free slots
    ///   (dropping redundant/unused slots cleanly, e.g. `mul(x, 0) == 0`)!
    /// Returns `true` if any class or symmetry group changed.
    pub fn unionApplied(self: *SlottedEGraph, a: AppliedId, b: AppliedId) Allocator.Error!bool {
        errdefer self.invalidateRebuild();
        var ca = try self.findApplied(a);
        defer ca.deinit(self.allocator);
        var cb = try self.findApplied(b);
        defer cb.deinit(self.allocator);

        // Case 1: Self-union -> discover symmetry automorphism `g = ca.slots^{-1} ∘ cb.slots`!
        if (ca.id == cb.id) {
            var inv_a = try ca.slots.invert(self.allocator);
            defer inv_a.deinit(self.allocator);
            var auto_perm = try inv_a.compose(cb.slots, self.allocator);
            defer auto_perm.deinit(self.allocator);

            return self.growSymmetry(ca.id, auto_perm);
        }

        // Case 2: Merge distinct canonical classes!
        // Choose survivor deterministically: prefer fewer public slots (redundant slot elimination!),
        // tie-breaking by smaller canonical Id.
        var keep = ca;
        var drop = cb;
        const a_n = self.classes.items[ca.id.index()].public_slots.len;
        const b_n = self.classes.items[cb.id.index()].public_slots.len;
        if (b_n < a_n or (b_n == a_n and cb.id.index() < ca.id.index())) {
            keep = cb;
            drop = ca;
        }

        // Compute `keep_to_drop`: maps `keep`'s public slot `k_slot` -> `drop`'s public slot `d_slot`
        // wherever `keep.slots(k_slot) == drop.slots(d_slot)`.
        var inv_drop = try drop.slots.invert(self.allocator);
        defer inv_drop.deinit(self.allocator);

        var keep_to_drop_list: std.ArrayList(SlotPair) = .empty;
        defer keep_to_drop_list.deinit(self.allocator);
        for (keep.slots.pairs) |kp| {
            if (inv_drop.get(kp.val)) |d_slot| {
                try keep_to_drop_list.append(self.allocator, .{ .key = kp.key, .val = d_slot });
            }
        }
        var keep_to_drop = try SlotMap.fromPairs(self.allocator, keep_to_drop_list.items);
        defer keep_to_drop.deinit(self.allocator);

        // Prepare all allocations before publishing a new UF parent.
        var migrated: std.ArrayList(CanonNode) = .empty;
        defer {
            for (migrated.items) |*node| node.deinit(self.allocator);
            migrated.deinit(self.allocator);
        }

        // Migrate `drop`'s symmetry generators (conjugated onto `keep`) and `drop`'s nodes!
        const drop_cls = &self.classes.items[drop.id.index()];
        const keep_cls = &self.classes.items[keep.id.index()];

        var merged_group: ?SymmetryGroup = null;
        defer if (merged_group) |*group| group.deinit(self.allocator);
        // The identity contributes nothing; skip its conjugation on the common hot path.
        if (drop_cls.group.elements.items.len > 1 and keep_to_drop.len() == keep_cls.public_slots.len and
            keep_to_drop.len() == drop_cls.public_slots.len)
        {
            merged_group = try keep_cls.group.clone(self.allocator);
            var drop_to_keep = try keep_to_drop.invert(self.allocator);
            defer drop_to_keep.deinit(self.allocator);
            for (drop_cls.group.elements.items) |g| {
                if (g.isIdentity()) continue;
                var tmp = try g.compose(keep_to_drop, self.allocator);
                defer tmp.deinit(self.allocator);
                var conj = try drop_to_keep.compose(tmp, self.allocator);
                defer conj.deinit(self.allocator);
                _ = try merged_group.?.addGenerator(self.allocator, conj);
            }
        }

        // Move `drop`'s e-nodes into `keep` (re-mapped from `drop`'s slots to `keep`'s slots)!
        var d2k = try keep_to_drop.invert(self.allocator);
        defer d2k.deinit(self.allocator);
        for (drop_cls.nodes.items) |*dn| {
            var remapped = try dn.clone(self.allocator);
            errdefer remapped.deinit(self.allocator);
            for (remapped.direct_slots) |*s| {
                if (!s.isBinder()) s.* = d2k.applyOrSelf(s.*);
            }
            for (remapped.children) |*ch| {
                for (ch.slots.pairs) |*p| {
                    if (!p.val.isBinder()) p.val = d2k.applyOrSelf(p.val);
                }
            }
            try migrated.append(self.allocator, remapped);
        }
        try keep_cls.nodes.ensureUnusedCapacity(self.allocator, migrated.items.len);
        try keep_cls.parents.ensureUnusedCapacity(self.allocator, drop_cls.parents.items.len);
        const same_frame = d2k.len() == keep_cls.public_slots.len and
            d2k.len() == drop_cls.public_slots.len and d2k.isIdentity();
        if (!same_frame) {
            const inline_room: usize = @intFromBool(self.memo_alias_inline == null and drop_cls.nodes.items.len > 0);
            try self.memo_aliases.ensureUnusedCapacity(self.allocator, drop_cls.nodes.items.len - inline_room);
        }
        if (self.undo_state != null) {
            try self.recordClassUndo(keep.id);
            try self.recordClassUndo(drop.id);
            try self.recordUfUndo(drop.id);
        }
        try self.markDirty(keep.id);
        for (keep_cls.parents.items) |pid| try self.markDirty(self.findRootId(pid));
        for (drop_cls.parents.items) |pid| try self.markDirty(self.findRootId(pid));
        try self.change_events.ensureUnusedCapacity(self.allocator, 2);

        // Infallible commit. Evicting these keys now would make later matches in
        // the same batch recreate equivalent nodes in a different slot frame,
        // changing symmetry discovery and growing the graph before repair.
        for (drop_cls.nodes.items) |dn| {
            if (self.hashcons.getEntry(dn)) |entry| {
                // Older aliases of already-merged owners were queued at their merge.
                if (entry.value_ptr.* != drop.id) continue;
                if (same_frame) {
                    // An unchanged slot frame needs no alias: the migrated node
                    // has this exact key, so ordinary dirty-class repair evicts it.
                    entry.value_ptr.* = keep.id;
                } else if (self.memo_alias_inline == null) {
                    self.memo_alias_inline = entry.key_ptr.*;
                } else {
                    self.memo_aliases.appendAssumeCapacity(entry.key_ptr.*);
                }
            }
        }
        for (drop_cls.parents.items) |pid| {
            if (std.mem.indexOfScalar(Id, keep_cls.parents.items, pid) == null) {
                keep_cls.parents.appendAssumeCapacity(pid);
            }
        }
        keep_cls.nodes.appendSliceAssumeCapacity(migrated.items);
        migrated.clearRetainingCapacity();
        self.total_classes -= 1;
        self.total_symmetry_elements -= drop_cls.group.elements.items.len;
        if (merged_group) |group| {
            self.total_symmetry_elements = self.total_symmetry_elements - keep_cls.group.elements.items.len + group.elements.items.len;
            keep_cls.group.deinit(self.allocator);
            keep_cls.group = group;
            merged_group = null;
        }
        self.uf.items[drop.id.index()].perm.deinit(self.allocator);
        self.uf.items[drop.id.index()] = .{ .parent = keep.id, .perm = keep_to_drop };
        keep_to_drop = .empty;
        drop_cls.deinit(self.allocator);
        self.noteChanged(keep.id);
        self.noteChanged(drop.id);
        self.dirty = true;
        return true;
    }

    /// Incremental O(delta) dirty-class worklist congruence closure!
    /// Re-normalizes ONLY e-classes affected by merges or symmetry-group growth (plus
    /// their upward parent cone), updating `hashcons` in place until fixpoint!
    pub fn rebuild(self: *SlottedEGraph) Allocator.Error!usize {
        errdefer self.invalidateRebuild();
        if (self.hashcons_rebuild_required) {
            self.memo_aliases.clearRetainingCapacity();
            self.memo_alias_inline = null;
            var it = self.hashcons.keyIterator();
            while (it.next()) |key| key.deinit(self.allocator);
            self.hashcons.clearRetainingCapacity();
            self.hashcons_rebuild_required = false;
        }
        var total_merges: usize = 0;
        var wave: std.ArrayList(Id) = .empty;
        defer wave.deinit(self.allocator);

        while (self.dirty or self.dirty_worklist.items.len > 0) {
            if (self.dirty_worklist.items.len == 0) {
                for (self.classes.items, 0..) |c, idx| {
                    if (c.alive) try self.markDirty(Id.fromIndex(idx));
                }
            }
            self.dirty = false;

            // Drain current dirty wave and clear marks so new merges can re-enqueue cleanly!
            wave.clearRetainingCapacity();
            try wave.appendSlice(self.allocator, self.dirty_worklist.items);
            self.dirty_worklist.clearRetainingCapacity();
            for (wave.items) |*cid| {
                if (cid.index() < self.dirty_mark.items.len) self.dirty_mark.items[cid.index()] = 0;
                cid.* = self.findRootId(cid.*);
            }
            // Merges can map several queued Ids to one survivor. Process it once only.
            std.mem.sort(Id, wave.items, {}, struct {
                fn less(_: void, a: Id, b: Id) bool {
                    return a.index() < b.index();
                }
            }.less);
            var wave_len: usize = 0;
            for (wave.items) |cid| {
                if (wave_len == 0 or wave.items[wave_len - 1] != cid) {
                    wave.items[wave_len] = cid;
                    wave_len += 1;
                }
            }
            wave.shrinkRetainingCapacity(wave_len);

            const PendingMerge = struct { a: AppliedId, b: AppliedId };
            var pending: std.ArrayList(PendingMerge) = .empty;
            defer {
                for (pending.items) |*pm| {
                    pm.a.deinit(self.allocator);
                    pm.b.deinit(self.allocator);
                }
                pending.deinit(self.allocator);
            }

            // The batch is over: discard merged-owner aliases before canonical
            // deduplication. This is O(merged nodes), including duplicate aliases.
            self.evictMemoAliases();

            // Phase A: Evict stale hashcons entries ONLY for live classes in this dirty wave!
            for (wave.items) |raw_cid| {
                const cid = self.findRootId(raw_cid);
                const cls = &self.classes.items[cid.index()];
                if (!cls.alive) continue;
                for (cls.nodes.items) |cn| {
                    if (self.hashcons.get(cn)) |owner| {
                        if (self.findRootId(owner) != cid) continue;
                        if (self.hashcons.fetchRemove(cn)) |kv| {
                            var k = kv.key;
                            k.deinit(self.allocator);
                        }
                    }
                }
            }

            // Phase B: Re-normalize ONLY dirty classes and re-insert into hashcons!
            for (wave.items) |raw_cid| {
                const cid = self.findRootId(raw_cid);
                const cls = &self.classes.items[cid.index()];
                if (!cls.alive) continue;
                try self.recordClassUndo(cid);
                self.rebuild_classes_touched += 1;
                try self.reserveChange();

                var new_nodes: std.ArrayList(CanonNode) = .empty;
                errdefer {
                    for (new_nodes.items) |*n| n.deinit(self.allocator);
                    new_nodes.deinit(self.allocator);
                }

                var class_changed = false;
                for (cls.nodes.items) |*cn| {
                    var binder_buf: [16]Slot = undefined;
                    const nb: usize = cn.num_binders;
                    const binders = if (nb <= binder_buf.len) binder_buf[0..nb] else try self.allocator.alloc(Slot, nb);
                    defer if (nb > binder_buf.len) self.allocator.free(binders);
                    for (binders, 0..) |*binder, bi| binder.* = Slot.binder(bi);

                    var norm = try self.normalizeNode(.{
                        .op = cn.op,
                        .payload = cn.payload,
                        .binders = binders,
                        .direct_slots = cn.direct_slots,
                        .children = cn.children,
                    });
                    errdefer norm.deinit(self.allocator);
                    if (!cn.eql(norm.shape)) class_changed = true;

                    if (self.hashcons.get(norm.shape)) |raw_other| {
                        const other_id = self.findRootId(raw_other);
                        if (other_id == cid) {
                            self.redundant_eliminated += 1;
                            if (!norm.public_map.isIdentity() and norm.public_map.len() == cls.public_slots.len) {
                                _ = try self.growSymmetry(cid, norm.public_map);
                            }
                            norm.deinit(self.allocator);
                        } else {
                            try new_nodes.ensureUnusedCapacity(self.allocator, 1);
                            var id_a = try SlotMap.identity(self.allocator, cls.public_slots);
                            errdefer id_a.deinit(self.allocator);
                            var app_b = AppliedId{ .id = other_id, .slots = norm.public_map };
                            norm.public_map = .empty;
                            errdefer app_b.deinit(self.allocator);
                            try pending.append(self.allocator, .{
                                .a = .{ .id = cid, .slots = id_a },
                                .b = app_b,
                            });
                            // Keep a representative until the scheduled union commits, so
                            // an allocation failure cannot leave a live class empty.
                            new_nodes.appendAssumeCapacity(norm.shape);
                            norm.shape = .{ .op = 0 };
                        }
                        continue;
                    }

                    try new_nodes.ensureUnusedCapacity(self.allocator, 1);
                    var hc_key = try norm.shape.clone(self.allocator);
                    self.hashcons.put(self.allocator, hc_key, cid) catch |e| {
                        hc_key.deinit(self.allocator);
                        return e;
                    };
                    for (norm.shape.children) |ch| {
                        const ch_root = self.findRootId(ch.id);
                        try self.recordClassUndo(ch_root);
                        try self.classes.items[ch_root.index()].addParent(self.allocator, cid);
                    }
                    new_nodes.appendAssumeCapacity(norm.shape);
                    norm.shape = .{ .op = 0 };
                    norm.public_map.deinit(self.allocator);
                }

                if (new_nodes.items.len != cls.nodes.items.len) class_changed = true;
                // Symmetry discovery can consume the earlier reserved event slot.
                try self.reserveChange();
                self.total_nodes = self.total_nodes - cls.nodes.items.len + new_nodes.items.len;
                for (cls.nodes.items) |*n| n.deinit(self.allocator);
                cls.nodes.deinit(self.allocator);
                cls.nodes = new_nodes;
                new_nodes = .empty;
                self.noteChanged(cid);
                // A changed canonical child shape/slot map can affect grandparents even
                // when this class did not itself merge. Propagate through the parent cone.
                if (class_changed) {
                    for (cls.parents.items) |pid| try self.markDirty(self.findRootId(pid));
                }
            }

            // Phase C: Apply newly discovered congruence merges (which mark ONLY affected parents dirty!).
            for (pending.items) |pm| {
                if (try self.unionApplied(pm.a, pm.b)) {
                    total_merges += 1;
                }
            }
        }
        return total_merges;
    }

    /// Capture-avoiding substitution `root[target_slot := replacement]`!
    /// Automatically allocates fresh binder slots whenever a binder would capture a free
    /// slot in `replacement`, picking an acyclic representative in each visited e-class.
    /// Clean alias for capture-avoiding substitution `root[target_slot := replacement]`.
    pub fn subst(
        self: *SlottedEGraph,
        root: AppliedId,
        target_slot: Slot,
        replacement: AppliedId,
        op_var: u32,
    ) Allocator.Error!AppliedId {
        return self.substitute(root, target_slot, replacement, op_var);
    }

    pub fn substitute(
        self: *SlottedEGraph,
        root: AppliedId,
        target_slot: Slot,
        replacement: AppliedId,
        op_var: u32,
    ) Allocator.Error!AppliedId {
        var visited = std.AutoHashMapUnmanaged(Id, void){};
        defer visited.deinit(self.allocator);
        return self.substituteRec(root, target_slot, replacement, op_var, &visited);
    }

    fn substituteRec(
        self: *SlottedEGraph,
        app: AppliedId,
        target_slot: Slot,
        replacement: AppliedId,
        op_var: u32,
        visited: *std.AutoHashMapUnmanaged(Id, void),
    ) Allocator.Error!AppliedId {
        var canon = try self.findApplied(app);
        errdefer canon.deinit(self.allocator);

        // Fast path: if `target_slot` does NOT occur free in `canon`, return `canon` untouched!
        var target_present = false;
        for (canon.slots.pairs) |p| {
            if (p.val == target_slot) {
                target_present = true;
                break;
            }
        }
        if (!target_present) return canon;

        const cls = &self.classes.items[canon.id.index()];

        // Direct variable match: `var(target_slot)[target_slot := replacement] = replacement`!
        for (cls.nodes.items) |cn| {
            if (cn.op == op_var and cn.direct_slots.len == 1 and cn.children.len == 0) {
                const mapped = canon.slots.applyOrSelf(cn.direct_slots[0]);
                if (mapped == target_slot) {
                    canon.deinit(self.allocator);
                    return self.findApplied(replacement);
                }
            }
        }

        // Cycle guard for recursive substitution inside cyclic e-graphs.
        if (visited.contains(canon.id)) return canon;
        try visited.put(self.allocator, canon.id, {});
        defer _ = visited.remove(canon.id);

        // Pick first non-self-looping node in `cls` to substitute through.
        var chosen_idx: ?usize = null;
        for (cls.nodes.items, 0..) |cn, ni| {
            var self_loop = false;
            for (cn.children) |ch| {
                if (ch.id == canon.id) {
                    self_loop = true;
                    break;
                }
            }
            if (!self_loop) {
                chosen_idx = ni;
                break;
            }
        }
        const ni = chosen_idx orelse return canon;
        const cn = try cls.nodes.items[ni].clone(self.allocator);
        var cn_owned = cn;
        defer cn_owned.deinit(self.allocator);

        // Allocate fresh non-capturing binder slots for `#0..#(nb-1)`!
        const nb: usize = cn_owned.num_binders;
        const fresh_binders: []Slot = if (nb > 0) try self.allocator.alloc(Slot, nb) else &.{};
        defer if (fresh_binders.len > 0) self.allocator.free(fresh_binders);
        for (0..nb) |bi| fresh_binders[bi] = self.freshSlot();

        // Map canonical node slots (`$k` -> `canon.slots($k)`, `#b` -> `fresh_binders[b]`).
        const mapLocal = struct {
            fn f(s: Slot, sm: SlotMap, fb: []const Slot) Slot {
                if (s.isBinder()) {
                    const bi = @intFromEnum(s) - Slot.binder_base;
                    return if (bi < fb.len) fb[bi] else s;
                }
                return sm.applyOrSelf(s);
            }
        }.f;

        const ds: []Slot = if (cn_owned.direct_slots.len > 0)
            try self.allocator.alloc(Slot, cn_owned.direct_slots.len)
        else
            &.{};
        defer if (ds.len > 0) self.allocator.free(ds);
        for (cn_owned.direct_slots, 0..) |s, i| {
            ds[i] = mapLocal(s, canon.slots, fresh_binders);
        }

        const sub_chs: []AppliedId = if (cn_owned.children.len > 0)
            try self.allocator.alloc(AppliedId, cn_owned.children.len)
        else
            &.{};
        var ch_cnt: usize = 0;
        defer {
            for (sub_chs[0..ch_cnt]) |*c| c.deinit(self.allocator);
            if (sub_chs.len > 0) self.allocator.free(sub_chs);
        }

        for (cn_owned.children, 0..) |ch, i| {
            var inst = try ch.clone(self.allocator);
            defer inst.deinit(self.allocator);
            for (inst.slots.pairs) |*p| {
                p.val = mapLocal(p.val, canon.slots, fresh_binders);
            }
            sub_chs[i] = try self.substituteRec(inst, target_slot, replacement, op_var, visited);
            ch_cnt += 1;
        }

        canon.deinit(self.allocator);
        return self.add(.{
            .op = cn_owned.op,
            .payload = cn_owned.payload,
            .binders = fresh_binders,
            .direct_slots = ds,
            .children = sub_chs,
        });
    }

    /// Runs one pass of capture-avoiding lambda beta-reduction:
    /// `app(lam(x, body), arg) -> body[x := arg]`.
    pub fn betaReduceStep(self: *SlottedEGraph, op_var: u32, op_lam: u32, op_app: u32) Allocator.Error!usize {
        const Redex = struct {
            app_class: Id,
            lam_body: AppliedId,
            binder_slot: Slot,
            arg: AppliedId,
            app_slots: SlotMap,
        };
        var redexes: std.ArrayList(Redex) = .empty;
        defer {
            for (redexes.items) |*r| {
                r.lam_body.deinit(self.allocator);
                r.arg.deinit(self.allocator);
                r.app_slots.deinit(self.allocator);
            }
            redexes.deinit(self.allocator);
        }

        const n_classes = self.classes.items.len;
        for (0..n_classes) |cid_idx| {
            const cls = &self.classes.items[cid_idx];
            if (!cls.alive) continue;
            for (cls.nodes.items) |cn| {
                if (cn.op != op_app or cn.children.len != 2) continue;
                const fn_app = cn.children[0];
                const arg_app = cn.children[1];
                const fn_cls = &self.classes.items[fn_app.id.index()];
                if (!fn_cls.alive) continue;

                for (fn_cls.nodes.items) |lam_cn| {
                    if (lam_cn.op != op_lam or lam_cn.num_binders != 1 or lam_cn.children.len != 1) continue;
                    // Instantiate `lam_cn`'s binder with a fresh slot `bx` and map its free slots via `fn_app.slots`.
                    const bx = self.freshSlot();
                    var body = try lam_cn.children[0].clone(self.allocator);
                    errdefer body.deinit(self.allocator);
                    for (body.slots.pairs) |*p| {
                        if (p.val == Slot.binder(0)) {
                            p.val = bx;
                        } else {
                            p.val = fn_app.slots.applyOrSelf(p.val);
                        }
                    }
                    var arg_copy = try arg_app.clone(self.allocator);
                    errdefer arg_copy.deinit(self.allocator);
                    var app_id_map = try SlotMap.identity(self.allocator, cls.public_slots);
                    errdefer app_id_map.deinit(self.allocator);

                    try redexes.append(self.allocator, .{
                        .app_class = Id.fromIndex(cid_idx),
                        .lam_body = body,
                        .binder_slot = bx,
                        .arg = arg_copy,
                        .app_slots = app_id_map,
                    });
                }
            }
        }

        var merges: usize = 0;
        for (redexes.items) |r| {
            var reduced = try self.substitute(r.lam_body, r.binder_slot, r.arg, op_var);
            defer reduced.deinit(self.allocator);
            const lhs = AppliedId{ .id = r.app_class, .slots = r.app_slots };
            if (try self.unionApplied(lhs, reduced)) merges += 1;
        }
        merges += try self.rebuild();
        return merges;
    }

    /// Runs one pass of lambda eta-reduction:
    /// `lam(x, app(f, var(x))) -> f` whenever `x` is NOT free in `f`!
    pub fn etaReduceStep(self: *SlottedEGraph, op_var: u32, op_lam: u32, op_app: u32) Allocator.Error!usize {
        const EtaMatch = struct {
            lam_id: Id,
            lam_slots: SlotMap,
            f_app: AppliedId,
        };
        var matches: std.ArrayList(EtaMatch) = .empty;
        defer {
            for (matches.items) |*m| {
                m.lam_slots.deinit(self.allocator);
                m.f_app.deinit(self.allocator);
            }
            matches.deinit(self.allocator);
        }

        const n_classes = self.classes.items.len;
        for (0..n_classes) |cid_idx| {
            const cls = &self.classes.items[cid_idx];
            if (!cls.alive) continue;
            for (cls.nodes.items) |cn| {
                if (cn.op != op_lam or cn.num_binders != 1 or cn.children.len != 1) continue;
                const body_app = cn.children[0];
                const body_cls = &self.classes.items[body_app.id.index()];
                if (!body_cls.alive) continue;

                for (body_cls.nodes.items) |bcn| {
                    if (bcn.op != op_app or bcn.children.len != 2) continue;
                    const f_child = bcn.children[0];
                    const x_child = bcn.children[1];
                    const x_cls = &self.classes.items[x_child.id.index()];
                    if (!x_cls.alive) continue;

                    // Check `x_child` is `var(#0)` in `cls`'s binder scope!
                    var is_bound_var = false;
                    for (x_cls.nodes.items) |xcn| {
                        if (xcn.op == op_var and xcn.direct_slots.len == 1 and xcn.children.len == 0) {
                            const s_in_body = x_child.slots.applyOrSelf(xcn.direct_slots[0]);
                            const s_in_lam = body_app.slots.applyOrSelf(s_in_body);
                            if (s_in_lam == Slot.binder(0)) {
                                is_bound_var = true;
                                break;
                            }
                        }
                    }
                    if (!is_bound_var) continue;

                    // Check `#0` is NOT free in `f_child`!
                    var f_mapped = try f_child.clone(self.allocator);
                    errdefer f_mapped.deinit(self.allocator);
                    var captures_binder = false;
                    for (f_mapped.slots.pairs) |*p| {
                        p.val = body_app.slots.applyOrSelf(p.val);
                        if (p.val == Slot.binder(0)) {
                            captures_binder = true;
                            break;
                        }
                    }
                    if (captures_binder) {
                        f_mapped.deinit(self.allocator);
                        continue;
                    }

                    var lam_slots = try SlotMap.identity(self.allocator, cls.public_slots);
                    errdefer lam_slots.deinit(self.allocator);
                    try matches.append(self.allocator, .{
                        .lam_id = Id.fromIndex(cid_idx),
                        .lam_slots = lam_slots,
                        .f_app = f_mapped,
                    });
                }
            }
        }

        var merges: usize = 0;
        for (matches.items) |m| {
            const lhs = AppliedId{ .id = m.lam_id, .slots = m.lam_slots };
            if (try self.unionApplied(lhs, m.f_app)) merges += 1;
        }
        merges += try self.rebuild();
        return merges;
    }

    /// Drives capture-avoiding lambda beta-reduction to fixpoint (up to `max_iters`),
    /// returning total merges performed.
    pub fn betaReduce(self: *SlottedEGraph, op_var: u32, op_lam: u32, op_app: u32, max_iters: usize) Allocator.Error!usize {
        var total: usize = 0;
        for (0..max_iters) |_| {
            const m = try self.betaReduceStep(op_var, op_lam, op_app);
            total += m;
            if (m == 0) break;
        }
        return total;
    }

    /// Drives lambda eta-reduction to fixpoint (up to `max_iters`), returning total merges.
    pub fn etaReduce(self: *SlottedEGraph, op_var: u32, op_lam: u32, op_app: u32, max_iters: usize) Allocator.Error!usize {
        var total: usize = 0;
        for (0..max_iters) |_| {
            const m = try self.etaReduceStep(op_var, op_lam, op_app);
            total += m;
            if (m == 0) break;
        }
        return total;
    }

    /// Evaluates two slotted expression trees inside `self`, verifies they are
    /// alpha-equivalent via `areEquiv`, and exports an independently verifiable
    /// `EGPRF02` DAG proof certificate (`proof_verifier.verifyCert`).
    pub fn exportAlphaProofCert(
        self: *SlottedEGraph,
        allocator: Allocator,
        lhs_nodes: []const proof_cert_mod.ExprTermNode,
        lhs_root: u32,
        rhs_nodes: []const proof_cert_mod.ExprTermNode,
        rhs_root: u32,
        binder_op: u16,
        var_op: u16,
    ) proof_cert_mod.CertError!proof_cert_mod.DagProofCert {
        const evalSlotted = struct {
            fn go(
                g: *SlottedEGraph,
                alloc: Allocator,
                nodes: []const proof_cert_mod.ExprTermNode,
                idx: u32,
                b_op: u16,
                v_op: u16,
                memo: []?AppliedId,
            ) proof_cert_mod.CertError!AppliedId {
                if (idx >= nodes.len) return error.MalformedCertificate;
                if (memo[idx]) |a| return a.clone(g.allocator);
                const n = nodes[idx];
                var children = try alloc.alloc(AppliedId, n.children.len);
                var filled: usize = 0;
                defer {
                    for (children[0..filled]) |*c| c.deinit(g.allocator);
                    alloc.free(children);
                }
                for (n.children, 0..) |ci, i| {
                    if (ci >= idx) return error.MalformedCertificate;
                    children[i] = try go(g, alloc, nodes, ci, b_op, v_op, memo);
                    filled += 1;
                }
                var bind_buf: [1]Slot = undefined;
                var dir_buf: [1]Slot = undefined;
                const binders: []const Slot = if (n.op == b_op) blk: {
                    bind_buf[0] = Slot.fromIndex(@intCast(n.payload));
                    break :blk bind_buf[0..1];
                } else &.{};
                const direct: []const Slot = if (n.op == v_op and n.children.len == 0) blk: {
                    dir_buf[0] = Slot.fromIndex(@intCast(n.payload));
                    break :blk dir_buf[0..1];
                } else &.{};
                const payload: i64 = if (n.op == b_op or (n.op == v_op and n.children.len == 0)) 0 else n.payload;
                var res = try g.add(.{
                    .op = n.op,
                    .payload = payload,
                    .binders = binders,
                    .direct_slots = direct,
                    .children = children,
                });
                errdefer res.deinit(g.allocator);
                memo[idx] = try res.clone(g.allocator);
                return res;
            }
        }.go;

        const ml = try allocator.alloc(?AppliedId, lhs_nodes.len);
        defer {
            for (ml) |*m| if (m.*) |*a| a.deinit(self.allocator);
            allocator.free(ml);
        }
        @memset(ml, null);
        const mr = try allocator.alloc(?AppliedId, rhs_nodes.len);
        defer {
            for (mr) |*m| if (m.*) |*a| a.deinit(self.allocator);
            allocator.free(mr);
        }
        @memset(mr, null);

        var la = try evalSlotted(self, allocator, lhs_nodes, lhs_root, binder_op, var_op, ml);
        defer la.deinit(self.allocator);
        var ra = try evalSlotted(self, allocator, rhs_nodes, rhs_root, binder_op, var_op, mr);
        defer ra.deinit(self.allocator);
        if (self.dirty or self.dirty_worklist.items.len > 0) _ = try self.rebuild();
        if (!try self.areEquiv(la, ra)) return error.NotEquivalent;

        return proof_cert_mod.buildAlphaEquivProofCert(allocator, lhs_nodes, lhs_root, rhs_nodes, rhs_root, binder_op, var_op);
    }

    /// Joint capture-avoiding Beta + Eta normalization saturating until fixpoint (`max_iters`).
    pub fn betaEtaSaturate(self: *SlottedEGraph, op_var: u32, op_lam: u32, op_app: u32, max_iters: usize) Allocator.Error!usize {
        var total: usize = 0;
        for (0..max_iters) |_| {
            const mb = try self.betaReduceStep(op_var, op_lam, op_app);
            const me = try self.etaReduceStep(op_var, op_lam, op_app);
            total += mb + me;
            if (mb + me == 0) break;
        }
        return total;
    }

    /// Einsum Kronecker-delta contraction elimination step:
    /// `sum_i (mul(delta(i, j), expr(i))) -> expr(j)` (and symmetric `mul(expr(i), delta(j, i))`)
    /// via capture-avoiding slot renaming! Returns number of merges performed.
    pub fn contractKroneckerStep(self: *SlottedEGraph, op_sum: u32, op_mul: u32, op_delta: u32) Allocator.Error!usize {
        const MatchItem = struct {
            sum_id: Id,
            sum_slots: SlotMap,
            rhs: AppliedId,
        };
        var items: std.ArrayList(MatchItem) = .empty;
        defer {
            for (items.items) |*it| {
                it.sum_slots.deinit(self.allocator);
                it.rhs.deinit(self.allocator);
            }
            items.deinit(self.allocator);
        }

        for (self.classes.items, 0..) |*cls, cid_idx| {
            if (!cls.alive) continue;
            for (cls.nodes.items) |cn| {
                if (cn.op != op_sum or cn.num_binders != 1 or cn.children.len != 1) continue;
                const body_app = cn.children[0];
                const body_cls = &self.classes.items[body_app.id.index()];
                if (!body_cls.alive) continue;

                for (body_cls.nodes.items) |bcn| {
                    if (bcn.op != op_mul or bcn.children.len != 2) continue;
                    for ([_][2]usize{ .{ 0, 1 }, .{ 1, 0 } }) |pair| {
                        const d_ch = bcn.children[pair[0]];
                        const e_ch = bcn.children[pair[1]];
                        const d_cls = &self.classes.items[d_ch.id.index()];
                        if (!d_cls.alive) continue;
                        for (d_cls.nodes.items) |dcn| {
                            if (dcn.op != op_delta or dcn.direct_slots.len != 2 or dcn.children.len != 0) continue;
                            const s0 = body_app.slots.applyOrSelf(d_ch.slots.applyOrSelf(dcn.direct_slots[0]));
                            const s1 = body_app.slots.applyOrSelf(d_ch.slots.applyOrSelf(dcn.direct_slots[1]));
                            const repl_slot: ?Slot = if (s0 == Slot.binder(0) and s1 != Slot.binder(0))
                                s1
                            else if (s1 == Slot.binder(0) and s0 != Slot.binder(0))
                                s0
                            else
                                null;
                            if (repl_slot) |target| {
                                var renamed = try e_ch.clone(self.allocator);
                                errdefer renamed.deinit(self.allocator);
                                for (renamed.slots.pairs) |*p| {
                                    const in_sum = body_app.slots.applyOrSelf(p.val);
                                    p.val = if (in_sum == Slot.binder(0)) target else in_sum;
                                }
                                var s_map = try SlotMap.identity(self.allocator, cls.public_slots);
                                errdefer s_map.deinit(self.allocator);
                                try items.append(self.allocator, .{
                                    .sum_id = Id.fromIndex(cid_idx),
                                    .sum_slots = s_map,
                                    .rhs = renamed,
                                });
                            }
                        }
                    }
                }
            }
        }

        var merges: usize = 0;
        for (items.items) |it| {
            const lhs = AppliedId{ .id = it.sum_id, .slots = it.sum_slots };
            if (try self.unionApplied(lhs, it.rhs)) merges += 1;
        }
        merges += try self.rebuild();
        return merges;
    }

    /// Discovers binary operator commutativity (`op(a, b) == op(b, a)`), populating
    /// symmetry groups and collapsing symmetric e-nodes via orbit minimization!
    pub fn commuteBinaryOp(self: *SlottedEGraph, op: u32) Allocator.Error!usize {
        const Pair = struct { lhs: AppliedId, rhs: AppliedId };
        var pairs: std.ArrayList(Pair) = .empty;
        defer {
            for (pairs.items) |*p| {
                p.lhs.deinit(self.allocator);
                p.rhs.deinit(self.allocator);
            }
            pairs.deinit(self.allocator);
        }

        const n_classes = self.classes.items.len;
        for (0..n_classes) |cid_idx| {
            const cls = &self.classes.items[cid_idx];
            if (!cls.alive) continue;
            const n_nodes = cls.nodes.items.len;
            for (0..n_nodes) |ni| {
                const cn = cls.nodes.items[ni];
                if (cn.op != op or cn.children.len != 2 or cn.num_binders != 0) continue;

                var c0 = try cn.children[0].clone(self.allocator);
                defer c0.deinit(self.allocator);
                var c1 = try cn.children[1].clone(self.allocator);
                defer c1.deinit(self.allocator);

                var swapped = try self.add(.{
                    .op = op,
                    .payload = cn.payload,
                    .direct_slots = cn.direct_slots,
                    .children = &.{ c1, c0 },
                });
                errdefer swapped.deinit(self.allocator);

                var orig_slots = try SlotMap.identity(self.allocator, self.classes.items[cid_idx].public_slots);
                errdefer orig_slots.deinit(self.allocator);

                try pairs.append(self.allocator, .{
                    .lhs = .{ .id = Id.fromIndex(cid_idx), .slots = orig_slots },
                    .rhs = swapped,
                });
            }
        }

        var merges: usize = 0;
        for (pairs.items) |p| {
            if (try self.unionApplied(p.lhs, p.rhs)) merges += 1;
        }
        merges += try self.rebuild();
        return merges;
    }
};

// ============================================================================
// Parallel Slotted E-Graph Saturation (`SlottedRunner` + `SlottedRewrite`)
// ============================================================================

/// Declarative slotted rewrite rule supporting alpha-equivalent binder / einsum /
/// loop-nest / lambda transformations with deterministic parallel search.
pub const SlottedRewrite = struct {
    name: []const u8,
    kind: Kind,

    pub const Kind = union(enum) {
        /// Loop-nest / Einstein contraction interchange: `sum_i (sum_j body) -> sum_j (sum_i body)`.
        einsum_loop_interchange: struct { op_sum: u32 },
        /// Dead binder elimination: `sum_i body -> body` when binder `i` is not free in `body`.
        dead_binder_elim: struct { op_binder: u32 },
        /// Loop-invariant code motion / `let`-floating / einsum factoring:
        /// `sum_i (mul(A, B)) -> mul(A, sum_i B)` when `i ∉ free(A)` (and symmetrically for `B`).
        einsum_factor_hoist: struct { op_sum: u32, op_mul: u32 },
        /// Associativity across arbitrary slot maps: `mul(mul(A, B), C) -> mul(A, mul(B, C))`.
        contraction_assoc: struct { op_mul: u32 },
        /// Binary commutativity populating `SymmetryGroup`: `op(A, B) -> op(B, A)`.
        commute_op: struct { op: u32 },
        /// Capture-avoiding beta reduction: `app(lam(x, body), arg) -> body[x := arg]`.
        beta_reduce: struct { op_var: u32, op_lam: u32, op_app: u32 },
        /// Eta reduction: `lam(x, app(f, var(x))) -> f` when `x ∉ free(f)`.
        eta_reduce: struct { op_var: u32, op_lam: u32, op_app: u32 },
    };
};

/// Borrowed, deterministic changed-class plan. An uninitialized/lagging tracker
/// requests a full search; otherwise only changed classes and their parent cone.
pub const SlottedDeltaPlan = struct {
    classes: []const Id = &.{},
    full_scan: bool = false,
    events_read: usize = 0,
};
pub const SlottedDeltaTracker = struct {
    allocator: Allocator,
    cursor: u64 = 0,
    initialized: bool = false,
    graph: ?*const SlottedEGraph = null,
    marks: std.ArrayList(u32) = .empty,
    generation: u32 = 0,
    classes: std.ArrayList(Id) = .empty,
    pub fn init(allocator: Allocator) SlottedDeltaTracker {
        return .{ .allocator = allocator };
    }
    pub fn deinit(self: *SlottedDeltaTracker) void {
        self.marks.deinit(self.allocator);
        self.classes.deinit(self.allocator);
    }
    pub fn reset(self: *SlottedDeltaTracker) void {
        self.initialized = false;
        self.graph = null;
    }
    fn include(self: *SlottedDeltaTracker, sg: *const SlottedEGraph, raw: Id) Allocator.Error!void {
        if (raw.index() >= sg.uf.items.len) return;
        const id = sg.findRootId(raw);
        if (!sg.classes.items[id.index()].alive or self.marks.items[id.index()] == self.generation) return;
        try self.classes.append(self.allocator, id);
        self.marks.items[id.index()] = self.generation;
    }
    pub fn sync(self: *SlottedDeltaTracker, sg: *const SlottedEGraph) Allocator.Error!SlottedDeltaPlan {
        const end = sg.change_start +| @as(u64, @intCast(sg.change_events.items.len));
        self.classes.clearRetainingCapacity();
        if (!self.initialized or self.graph != sg or self.cursor < sg.change_start or self.cursor > end or sg.change_overflow) {
            self.initialized = true;
            self.graph = sg;
            self.cursor = end;
            return .{ .full_scan = true };
        }
        const offset: usize = @intCast(self.cursor - sg.change_start);
        const events = sg.change_events.items[offset..];
        if (events.len == 0) return .{};
        const old = self.marks.items.len;
        if (old < sg.classes.items.len) {
            try self.marks.resize(self.allocator, sg.classes.items.len);
            @memset(self.marks.items[old..], 0);
        }
        if (self.generation == std.math.maxInt(u32)) {
            @memset(self.marks.items, 0);
            self.generation = 0;
        }
        self.generation += 1;
        for (events) |id| try self.include(sg, id);
        var index: usize = 0;
        // Matchers can inspect nested class nodes without changing an outer node's
        // canonical shape. Include the whole upward semantic cone, not just repair.
        while (index < self.classes.items.len) : (index += 1) {
            const id = self.classes.items[index];
            for (sg.classes.items[id.index()].parents.items) |parent| try self.include(sg, parent);
        }
        std.mem.sort(Id, self.classes.items, {}, struct {
            fn less(_: void, a: Id, b: Id) bool {
                return a.index() < b.index();
            }
        }.less);
        self.cursor = end;
        return .{ .classes = self.classes.items, .events_read = events.len };
    }
};

pub const SlottedRunnerConfig = struct {
    iter_limit: usize = 30,
    node_limit: usize = 50_000,
    /// Number of worker threads for read-only parallel match search (`1` = serial, `0` = auto).
    num_threads: usize = 1,
    /// Search only changed alpha-equivalent classes and their upward cone.
    semi_naive: bool = true,
};

pub const SlottedRunReport = struct {
    iterations: usize = 0,
    total_matches: usize = 0,
    total_merges: usize = 0,
    live_classes: usize = 0,
    total_nodes: usize = 0,
    saturated: bool = false,
    searched_classes: usize = 0,
    delta_events: usize = 0,
};

const SlottedMatch = struct {
    rule_idx: u16,
    class_id: Id,
    outer_node_idx: u32,
    inner_node_idx: u32 = 0,
    /// Used by `einsum_factor_hoist`: `0` = hoist LHS, `1` = hoist RHS.
    side: u8 = 0,
};

/// Deterministic parallel equality saturation engine for `SlottedEGraph`.
///
/// Phase 1 (Read-Only Parallel Search): partitions live e-classes into disjoint contiguous
/// shards across `ParallelPool` workers, collecting POD `SlottedMatch` records with zero lock
/// contention.
/// Phase 2 (Deterministic Canonical Apply): commits all matches in strict ascending
/// `(class_id, rule_idx, outer_node_idx, inner_node_idx, side)` order and drives slotted
/// congruence closure (`rebuild()`), guaranteeing **100% bit-exact 1T == 4T == 8T output**!
pub const SlottedRunner = struct {
    config: SlottedRunnerConfig = .{},

    pub fn init(config: SlottedRunnerConfig) SlottedRunner {
        return .{ .config = config };
    }

    pub fn run(
        self: SlottedRunner,
        sg: *SlottedEGraph,
        rules: []const SlottedRewrite,
    ) Allocator.Error!SlottedRunReport {
        return self.runWithPool(sg, rules, null);
    }

    pub fn runWithPool(
        self: SlottedRunner,
        sg: *SlottedEGraph,
        rules: []const SlottedRewrite,
        external_pool: ?*ParallelPool,
    ) Allocator.Error!SlottedRunReport {
        var tracker = SlottedDeltaTracker.init(sg.allocator);
        defer tracker.deinit();
        return self.runIncrementalWithPool(sg, rules, external_pool, &tracker);
    }

    /// Reuses a caller-owned semi-naive cursor across saturation calls. Any error
    /// resets it so a retry cannot silently skip unapplied matches.
    pub fn runIncrementalWithPool(
        self: SlottedRunner,
        sg: *SlottedEGraph,
        rules: []const SlottedRewrite,
        external_pool: ?*ParallelPool,
        tracker: *SlottedDeltaTracker,
    ) Allocator.Error!SlottedRunReport {
        errdefer tracker.reset();
        const allocator = sg.allocator;
        _ = try sg.rebuild();

        var owned_pool: ?*ParallelPool = null;
        if (external_pool == null and self.config.num_threads != 1) {
            owned_pool = ParallelPool.init(allocator, self.config.num_threads) catch null;
        }
        defer if (owned_pool) |p| p.deinit();
        const pool: ?*ParallelPool = external_pool orelse owned_pool;

        var report = SlottedRunReport{};

        var shard_lists: []std.ArrayList(SlottedMatch) = &.{};
        const max_shards: usize = if (pool) |p| @max(p.num_workers, 1) else 1;
        shard_lists = try allocator.alloc(std.ArrayList(SlottedMatch), max_shards);
        for (shard_lists) |*sl| sl.* = .empty;
        defer {
            for (shard_lists) |*sl| sl.deinit(allocator);
            allocator.free(shard_lists);
        }

        const shard_errs = try allocator.alloc(?Allocator.Error, max_shards);
        defer allocator.free(shard_errs);

        var iter: usize = 0;
        while (iter < self.config.iter_limit) : (iter += 1) {
            if (sg.nodeCount() >= self.config.node_limit) break;

            const plan = if (self.config.semi_naive) try tracker.sync(sg) else SlottedDeltaPlan{ .full_scan = true };
            const selected: ?[]const Id = if (plan.full_scan) null else plan.classes;
            const n_classes = if (selected) |ids| ids.len else sg.classes.items.len;
            report.searched_classes += n_classes;
            report.delta_events += plan.events_read;
            for (shard_lists) |*sl| sl.clearRetainingCapacity();
            @memset(shard_errs, null);

            // Phase 1: Read-only match search (parallel across disjoint class shards when `n_classes >= 16`).
            if (pool != null and pool.?.num_workers > 1 and n_classes >= 16 and rules.len > 0) {
                const p = pool.?;
                const active_shards = @min(p.num_workers, (n_classes + 3) / 4);
                const chunk = (n_classes + active_shards - 1) / active_shards;

                const ParCtx = struct {
                    allocator: Allocator,
                    sg: *const SlottedEGraph,
                    rules: []const SlottedRewrite,
                    selected: ?[]const Id,
                    n_classes: usize,
                    chunk: usize,
                    shard_lists: []std.ArrayList(SlottedMatch),
                    shard_errs: []?Allocator.Error,

                    fn work(ctx_ptr: *anyopaque, shard_idx: usize, _: usize) void {
                        const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
                        const start = shard_idx * ctx.chunk;
                        if (start >= ctx.n_classes) return;
                        const end = @min(start + ctx.chunk, ctx.n_classes);
                        searchClassRange(
                            ctx.allocator,
                            ctx.sg,
                            ctx.rules,
                            start,
                            end,
                            ctx.selected,
                            &ctx.shard_lists[shard_idx],
                        ) catch |e| {
                            ctx.shard_errs[shard_idx] = e;
                        };
                    }
                };
                var pctx = ParCtx{
                    .allocator = allocator,
                    .sg = sg,
                    .rules = rules,
                    .selected = selected,
                    .n_classes = n_classes,
                    .chunk = chunk,
                    .shard_lists = shard_lists,
                    .shard_errs = shard_errs,
                };
                p.dispatch(&pctx, ParCtx.work);
                for (shard_errs[0..active_shards]) |opt_e| {
                    if (opt_e) |e| return e;
                }
            } else {
                try searchClassRange(allocator, sg, rules, 0, n_classes, selected, &shard_lists[0]);
            }

            // Phase 2: Deterministic canonical apply across shards in ascending class order!
            var iter_matches: usize = 0;
            var iter_merges: usize = 0;
            const classes_before = sg.liveClassCount();
            const nodes_before = sg.nodeCount();
            const sym_before = sg.symmetryElementCount();

            for (shard_lists) |*sl| {
                for (sl.items) |m| {
                    if (sg.nodeCount() >= self.config.node_limit) break;
                    iter_matches += 1;
                    if (try applySlottedMatch(sg, rules[m.rule_idx], m)) {
                        iter_merges += 1;
                    }
                }
            }
            iter_merges += try sg.rebuild();

            report.iterations += 1;
            report.total_matches += iter_matches;
            report.total_merges += iter_merges;

            const classes_after = sg.liveClassCount();
            const nodes_after = sg.nodeCount();
            const sym_after = sg.symmetryElementCount();
            if (iter_merges == 0 and classes_after == classes_before and nodes_after == nodes_before and sym_after == sym_before) {
                report.saturated = true;
                break;
            }
        }

        report.live_classes = sg.liveClassCount();
        report.total_nodes = sg.nodeCount();
        return report;
    }

    fn searchClassRange(
        allocator: Allocator,
        sg: *const SlottedEGraph,
        rules: []const SlottedRewrite,
        start_c: usize,
        end_c: usize,
        selected: ?[]const Id,
        out: *std.ArrayList(SlottedMatch),
    ) Allocator.Error!void {
        for (start_c..end_c) |position| {
            const cid_idx = if (selected) |ids| ids[position].index() else position;
            const cls = &sg.classes.items[cid_idx];
            if (!cls.alive) continue;
            const cid = Id.fromIndex(cid_idx);

            for (rules, 0..) |rule, ri| {
                const r_u16: u16 = @intCast(ri);
                switch (rule.kind) {
                    .einsum_loop_interchange => |cfg| {
                        for (cls.nodes.items, 0..) |cn, ni| {
                            if (cn.op != cfg.op_sum or cn.num_binders != 1 or cn.children.len != 1) continue;
                            const inner_cls = &sg.classes.items[cn.children[0].id.index()];
                            if (!inner_cls.alive) continue;
                            for (inner_cls.nodes.items, 0..) |icn, ini| {
                                if (icn.op != cfg.op_sum or icn.num_binders != 1 or icn.children.len != 1) continue;
                                try out.append(allocator, .{
                                    .rule_idx = r_u16,
                                    .class_id = cid,
                                    .outer_node_idx = @intCast(ni),
                                    .inner_node_idx = @intCast(ini),
                                });
                            }
                        }
                    },
                    .dead_binder_elim => |cfg| {
                        for (cls.nodes.items, 0..) |cn, ni| {
                            if (cn.op != cfg.op_binder or cn.num_binders != 1 or cn.children.len != 1) continue;
                            var uses_binder = false;
                            for (cn.children[0].slots.pairs) |p| {
                                if (p.val == Slot.binder(0)) {
                                    uses_binder = true;
                                    break;
                                }
                            }
                            if (!uses_binder) {
                                try out.append(allocator, .{
                                    .rule_idx = r_u16,
                                    .class_id = cid,
                                    .outer_node_idx = @intCast(ni),
                                });
                            }
                        }
                    },
                    .einsum_factor_hoist => |cfg| {
                        for (cls.nodes.items, 0..) |cn, ni| {
                            if (cn.op != cfg.op_sum or cn.num_binders != 1 or cn.children.len != 1) continue;
                            const body_app = cn.children[0];
                            const body_cls = &sg.classes.items[body_app.id.index()];
                            if (!body_cls.alive) continue;
                            for (body_cls.nodes.items, 0..) |mcn, ini| {
                                if (mcn.op != cfg.op_mul or mcn.num_binders != 0 or mcn.children.len != 2) continue;
                                // Check if LHS or RHS is free of `#0` (loop-invariant)!
                                for ([_]u8{ 0, 1 }) |side| {
                                    const inv_ch = mcn.children[side];
                                    var captures = false;
                                    for (inv_ch.slots.pairs) |p| {
                                        if (body_app.slots.applyOrSelf(p.val) == Slot.binder(0)) {
                                            captures = true;
                                            break;
                                        }
                                    }
                                    if (!captures) {
                                        try out.append(allocator, .{
                                            .rule_idx = r_u16,
                                            .class_id = cid,
                                            .outer_node_idx = @intCast(ni),
                                            .inner_node_idx = @intCast(ini),
                                            .side = side,
                                        });
                                    }
                                }
                            }
                        }
                    },
                    .contraction_assoc => |cfg| {
                        for (cls.nodes.items, 0..) |cn, ni| {
                            if (cn.op != cfg.op_mul or cn.num_binders != 0 or cn.children.len != 2) continue;
                            const left_cls = &sg.classes.items[cn.children[0].id.index()];
                            if (!left_cls.alive) continue;
                            for (left_cls.nodes.items, 0..) |lcn, ini| {
                                if (lcn.op != cfg.op_mul or lcn.num_binders != 0 or lcn.children.len != 2) continue;
                                try out.append(allocator, .{
                                    .rule_idx = r_u16,
                                    .class_id = cid,
                                    .outer_node_idx = @intCast(ni),
                                    .inner_node_idx = @intCast(ini),
                                });
                            }
                        }
                    },
                    .commute_op => |cfg| {
                        for (cls.nodes.items, 0..) |cn, ni| {
                            if (cn.op != cfg.op or cn.num_binders != 0 or cn.children.len != 2) continue;
                            try out.append(allocator, .{
                                .rule_idx = r_u16,
                                .class_id = cid,
                                .outer_node_idx = @intCast(ni),
                            });
                        }
                    },
                    .beta_reduce => |cfg| {
                        for (cls.nodes.items, 0..) |cn, ni| {
                            if (cn.op != cfg.op_app or cn.children.len != 2) continue;
                            const fn_cls = &sg.classes.items[cn.children[0].id.index()];
                            if (!fn_cls.alive) continue;
                            for (fn_cls.nodes.items, 0..) |lcn, ini| {
                                if (lcn.op != cfg.op_lam or lcn.num_binders != 1 or lcn.children.len != 1) continue;
                                try out.append(allocator, .{
                                    .rule_idx = r_u16,
                                    .class_id = cid,
                                    .outer_node_idx = @intCast(ni),
                                    .inner_node_idx = @intCast(ini),
                                });
                            }
                        }
                    },
                    .eta_reduce => |cfg| {
                        for (cls.nodes.items, 0..) |cn, ni| {
                            if (cn.op != cfg.op_lam or cn.num_binders != 1 or cn.children.len != 1) continue;
                            const body_app = cn.children[0];
                            const body_cls = &sg.classes.items[body_app.id.index()];
                            if (!body_cls.alive) continue;
                            for (body_cls.nodes.items, 0..) |bcn, ini| {
                                if (bcn.op != cfg.op_app or bcn.children.len != 2) continue;
                                const x_child = bcn.children[1];
                                const x_cls = &sg.classes.items[x_child.id.index()];
                                if (!x_cls.alive) continue;
                                var is_bv = false;
                                for (x_cls.nodes.items) |xcn| {
                                    if (xcn.op == cfg.op_var and xcn.direct_slots.len == 1 and xcn.children.len == 0) {
                                        if (body_app.slots.applyOrSelf(x_child.slots.applyOrSelf(xcn.direct_slots[0])) == Slot.binder(0)) {
                                            is_bv = true;
                                            break;
                                        }
                                    }
                                }
                                if (!is_bv) continue;
                                var captures = false;
                                for (bcn.children[0].slots.pairs) |p| {
                                    if (body_app.slots.applyOrSelf(p.val) == Slot.binder(0)) {
                                        captures = true;
                                        break;
                                    }
                                }
                                if (!captures) {
                                    try out.append(allocator, .{
                                        .rule_idx = r_u16,
                                        .class_id = cid,
                                        .outer_node_idx = @intCast(ni),
                                        .inner_node_idx = @intCast(ini),
                                    });
                                }
                            }
                        }
                    },
                }
            }
        }
    }

    fn applySlottedMatch(
        sg: *SlottedEGraph,
        rule: SlottedRewrite,
        m: SlottedMatch,
    ) Allocator.Error!bool {
        const allocator = sg.allocator;
        const cls = &sg.classes.items[m.class_id.index()];
        if (!cls.alive or m.outer_node_idx >= cls.nodes.items.len) return false;

        var lhs_slots = try SlotMap.identity(allocator, cls.public_slots);
        defer lhs_slots.deinit(allocator);
        const lhs_app = AppliedId{ .id = m.class_id, .slots = lhs_slots };

        switch (rule.kind) {
            .einsum_loop_interchange => |cfg| {
                const outer_cn = cls.nodes.items[m.outer_node_idx];
                const outer_ch = outer_cn.children[0];
                const inner_cls = &sg.classes.items[outer_ch.id.index()];
                if (!inner_cls.alive or m.inner_node_idx >= inner_cls.nodes.items.len) return false;
                const inner_cn = inner_cls.nodes.items[m.inner_node_idx];

                const si = sg.freshSlot();
                const sj = sg.freshSlot();
                var body = try inner_cn.children[0].clone(allocator);
                defer body.deinit(allocator);
                for (body.slots.pairs) |*p| {
                    if (p.val == Slot.binder(0)) {
                        p.val = sj;
                    } else {
                        const s_outer = outer_ch.slots.applyOrSelf(p.val);
                        p.val = if (s_outer == Slot.binder(0)) si else s_outer;
                    }
                }
                var new_inner = try sg.add(.{ .op = cfg.op_sum, .binders = &.{si}, .children = &.{body} });
                defer new_inner.deinit(allocator);
                var new_outer = try sg.add(.{ .op = cfg.op_sum, .binders = &.{sj}, .children = &.{new_inner} });
                defer new_outer.deinit(allocator);
                return sg.unionApplied(lhs_app, new_outer);
            },
            .dead_binder_elim => {
                const outer_cn = cls.nodes.items[m.outer_node_idx];
                var body = try outer_cn.children[0].clone(allocator);
                defer body.deinit(allocator);
                return sg.unionApplied(lhs_app, body);
            },
            .einsum_factor_hoist => |cfg| {
                const outer_cn = cls.nodes.items[m.outer_node_idx];
                const body_app = outer_cn.children[0];
                const body_cls = &sg.classes.items[body_app.id.index()];
                if (!body_cls.alive or m.inner_node_idx >= body_cls.nodes.items.len) return false;
                const mcn = body_cls.nodes.items[m.inner_node_idx];

                const si = sg.freshSlot();
                var inv = try mcn.children[m.side].clone(allocator);
                defer inv.deinit(allocator);
                for (inv.slots.pairs) |*p| {
                    p.val = body_app.slots.applyOrSelf(p.val);
                }

                var dep = try mcn.children[1 - m.side].clone(allocator);
                defer dep.deinit(allocator);
                for (dep.slots.pairs) |*p| {
                    const s_out = body_app.slots.applyOrSelf(p.val);
                    p.val = if (s_out == Slot.binder(0)) si else s_out;
                }

                var summed = try sg.add(.{ .op = cfg.op_sum, .binders = &.{si}, .children = &.{dep} });
                defer summed.deinit(allocator);
                const mul_chs = if (m.side == 0) [2]AppliedId{ inv, summed } else [2]AppliedId{ summed, inv };
                var hoisted = try sg.add(.{ .op = cfg.op_mul, .children = &mul_chs });
                defer hoisted.deinit(allocator);
                return sg.unionApplied(lhs_app, hoisted);
            },
            .contraction_assoc => |cfg| {
                const outer_cn = cls.nodes.items[m.outer_node_idx];
                const left_app = outer_cn.children[0];
                const left_cls = &sg.classes.items[left_app.id.index()];
                if (!left_cls.alive or m.inner_node_idx >= left_cls.nodes.items.len) return false;
                const lcn = left_cls.nodes.items[m.inner_node_idx];

                var a_inst = try lcn.children[0].clone(allocator);
                defer a_inst.deinit(allocator);
                for (a_inst.slots.pairs) |*p| p.val = left_app.slots.applyOrSelf(p.val);

                var b_inst = try lcn.children[1].clone(allocator);
                defer b_inst.deinit(allocator);
                for (b_inst.slots.pairs) |*p| p.val = left_app.slots.applyOrSelf(p.val);

                var c_inst = try outer_cn.children[1].clone(allocator);
                defer c_inst.deinit(allocator);

                var bc = try sg.add(.{ .op = cfg.op_mul, .children = &.{ b_inst, c_inst } });
                defer bc.deinit(allocator);
                var abc = try sg.add(.{ .op = cfg.op_mul, .children = &.{ a_inst, bc } });
                defer abc.deinit(allocator);
                return sg.unionApplied(lhs_app, abc);
            },
            .commute_op => |cfg| {
                const cn = cls.nodes.items[m.outer_node_idx];
                var c0 = try cn.children[0].clone(allocator);
                defer c0.deinit(allocator);
                var c1 = try cn.children[1].clone(allocator);
                defer c1.deinit(allocator);
                var swapped = try sg.add(.{
                    .op = cfg.op,
                    .payload = cn.payload,
                    .direct_slots = cn.direct_slots,
                    .children = &.{ c1, c0 },
                });
                defer swapped.deinit(allocator);
                return sg.unionApplied(lhs_app, swapped);
            },
            .beta_reduce => |cfg| {
                const cn = cls.nodes.items[m.outer_node_idx];
                const fn_app = cn.children[0];
                const fn_cls = &sg.classes.items[fn_app.id.index()];
                if (!fn_cls.alive or m.inner_node_idx >= fn_cls.nodes.items.len) return false;
                const lcn = fn_cls.nodes.items[m.inner_node_idx];

                const bx = sg.freshSlot();
                var body = try lcn.children[0].clone(allocator);
                defer body.deinit(allocator);
                for (body.slots.pairs) |*p| {
                    p.val = if (p.val == Slot.binder(0)) bx else fn_app.slots.applyOrSelf(p.val);
                }
                var arg = try cn.children[1].clone(allocator);
                defer arg.deinit(allocator);

                var reduced = try sg.substitute(body, bx, arg, cfg.op_var);
                defer reduced.deinit(allocator);
                return sg.unionApplied(lhs_app, reduced);
            },
            .eta_reduce => {
                const cn = cls.nodes.items[m.outer_node_idx];
                const body_app = cn.children[0];
                const body_cls = &sg.classes.items[body_app.id.index()];
                if (!body_cls.alive or m.inner_node_idx >= body_cls.nodes.items.len) return false;
                const bcn = body_cls.nodes.items[m.inner_node_idx];

                var f_app = try bcn.children[0].clone(allocator);
                defer f_app.deinit(allocator);
                for (f_app.slots.pairs) |*p| p.val = body_app.slots.applyOrSelf(p.val);
                return sg.unionApplied(lhs_app, f_app);
            },
        }
    }
};
