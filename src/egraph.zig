const std = @import("std");
const Allocator = std.mem.Allocator;
const id_mod = @import("id.zig");
const lang_mod = @import("language.zig");
const analysis_mod = @import("analysis.zig");
const explain_mod = @import("explain.zig");
const hashcons_mod = @import("hashcons.zig");

pub const Id = id_mod.Id;
pub const UnionFind = id_mod.UnionFind;
pub const DidMerge = analysis_mod.DidMerge;
pub const NoAnalysis = analysis_mod.NoAnalysis;
pub const Justification = explain_mod.Justification;
pub const Explanation = explain_mod.Explanation;
pub const ExplanationForest = explain_mod.ExplanationForest;

const invalid_slot: u32 = std.math.maxInt(u32);
const invalid_edge: u32 = std.math.maxInt(u32);

/// Generic E-Graph supporting fast hashconsing, dense O(1) class indexing,
/// zero-malloc singleton node slab + flat pooled parent lists, deferred
/// congruence closure (`union_` + `rebuild`) with persistent scratch buffers,
/// comptime-specialized op-tag inverted indexing, semi-naive delta epoch
/// tracking, semilattice `Analysis`, and optional zero-overhead explanations.
pub fn EGraph(comptime Language: type, comptime Analysis: type) type {
    lang_mod.validateLanguage(Language);
    analysis_mod.validateAnalysis(Analysis);

    const HashconsMap = hashcons_mod.FlatHashcons(Language);
    const NodeDedupMap = std.ArrayHashMapUnmanaged(Language, void, lang_mod.LanguageArrayContext(Language), true);
    const ParentDedupMap = std.ArrayHashMapUnmanaged(Language, Id, lang_mod.LanguageArrayContext(Language), true);

    const dense_op_count = comptime lang_mod.opTagCount(Language);
    const OpIndexStorage = if (dense_op_count) |N| struct {
        buckets: [N]std.ArrayList(Id) = [_]std.ArrayList(Id){.empty} ** N,

        pub fn deinit(self: *@This(), allocator: Allocator) void {
            for (&self.buckets) |*b| b.deinit(allocator);
        }

        pub fn clearRetainingCapacity(self: *@This()) void {
            for (&self.buckets) |*b| b.clearRetainingCapacity();
        }

        pub fn append(self: *@This(), allocator: Allocator, tag: u32, cid: Id) Allocator.Error!void {
            std.debug.assert(tag < N);
            try self.buckets[tag].append(allocator, cid);
        }

        pub inline fn get(self: *const @This(), tag: u32) []const Id {
            if (tag >= N) return &.{};
            return self.buckets[tag].items;
        }
    } else struct {
        buckets: std.AutoHashMapUnmanaged(u32, std.ArrayList(Id)) = .empty,

        pub fn deinit(self: *@This(), allocator: Allocator) void {
            var it = self.buckets.valueIterator();
            while (it.next()) |b| b.deinit(allocator);
            self.buckets.deinit(allocator);
        }

        pub fn clearRetainingCapacity(self: *@This()) void {
            var it = self.buckets.valueIterator();
            while (it.next()) |b| b.clearRetainingCapacity();
        }

        pub fn append(self: *@This(), allocator: Allocator, tag: u32, cid: Id) Allocator.Error!void {
            const gop = try self.buckets.getOrPut(allocator, tag);
            if (!gop.found_existing) {
                gop.value_ptr.* = .empty;
            }
            try gop.value_ptr.append(allocator, cid);
        }

        pub inline fn get(self: *const @This(), tag: u32) []const Id {
            if (self.buckets.getPtr(tag)) |b| return b.items;
            return &.{};
        }
    };

    const slab_chunk_len: usize = 512;

    return struct {
        const Self = @This();

        pub const Lang = Language;
        pub const AnalysisType = Analysis;
        pub const Data = Analysis.Data;

        pub const ParentEdge = struct {
            node: Language,
            class_id: Id,
        };

        const ParentPoolNode = struct {
            edge: ParentEdge,
            next: u32,
        };

        /// Hybrid slab/heap node list exposing `.items: []Language` identically to
        /// `std.ArrayList(Language)`. Singleton e-classes point into `EGraph`'s
        /// bump-allocated slab (`capacity == 0`, zero heap allocations per class)
        /// and seamlessly promote to heap backing upon `union_`.
        pub const NodeList = struct {
            items: []Language = &.{},
            capacity: usize = 0,

            pub inline fn isHeap(self: NodeList) bool {
                return self.capacity > 0;
            }

            pub fn ensureTotalCapacity(self: *NodeList, allocator: Allocator, new_cap: usize) Allocator.Error!void {
                if (self.capacity >= new_cap) return;
                const grown = @max(new_cap, @max(self.capacity * 2, 4));
                if (self.capacity > 0) {
                    const old_slice = self.items.ptr[0..self.capacity];
                    const new_mem = try allocator.realloc(old_slice, grown);
                    self.items = new_mem[0..self.items.len];
                    self.capacity = grown;
                } else {
                    const new_mem = try allocator.alloc(Language, grown);
                    if (self.items.len > 0) {
                        @memcpy(new_mem[0..self.items.len], self.items);
                    }
                    self.items = new_mem[0..self.items.len];
                    self.capacity = grown;
                }
            }

            pub inline fn appendSliceAssumeCapacity(self: *NodeList, src: []const Language) void {
                std.debug.assert(self.capacity >= self.items.len + src.len);
                const old_len = self.items.len;
                const dst = self.items.ptr[old_len .. old_len + src.len];
                @memcpy(dst, src);
                self.items = self.items.ptr[0 .. old_len + src.len];
            }

            pub inline fn shrinkRetainingCapacity(self: *NodeList, new_len: usize) void {
                std.debug.assert(new_len <= self.items.len);
                self.items = self.items.ptr[0..new_len];
            }

            pub fn deinitHeapOnly(self: *NodeList, allocator: Allocator) void {
                if (self.capacity > 0) {
                    allocator.free(self.items.ptr[0..self.capacity]);
                }
                self.* = .{};
            }
        };

        pub const EClass = struct {
            id: Id,
            nodes: NodeList = .{},
            parent_head: u32 = invalid_edge,
            parent_tail: u32 = invalid_edge,
            data: Analysis.Data,

            pub fn deinit(self: *EClass, allocator: Allocator, analysis: *Analysis) void {
                if (comptime lang_mod.hasCustomDeinit(Language)) {
                    for (self.nodes.items) |*n| {
                        lang_mod.deinitNode(Language, n, allocator);
                    }
                }
                self.nodes.deinitHeapOnly(allocator);
                analysis_mod.callDeinitData(Analysis, analysis, &self.data, allocator);
            }
        };

        allocator: Allocator,
        unionfind: UnionFind = .{},

        // Dense O(1) e-class table: `class_slots[id.index()]` -> slot in `class_ids`/`class_values`.
        class_ids: std.ArrayList(Id) = .empty,
        class_values: std.ArrayList(EClass) = .empty,
        class_slots: std.ArrayList(u32) = .empty,
        total_nodes: usize = 0,

        // Bump-allocated slab chunks for zero-malloc singleton e-class nodes.
        node_slabs: std.ArrayList([]Language) = .empty,
        slab_cursor: usize = slab_chunk_len,

        // Flat pooled linked list of parent edges (O(1) append, O(1) union splice, zero per-class malloc).
        parent_pool: std.ArrayList(ParentPoolNode) = .empty,
        parent_free_head: u32 = invalid_edge,

        hashcons: HashconsMap = .empty,
        pending: std.ArrayList(Id) = .empty,
        analysis_pending: std.ArrayList(Id) = .empty,
        dirty_classes: std.ArrayList(Id) = .empty,
        clean: bool = true,
        memo_version: u64 = 0,
        analysis: Analysis = undefined,

        // Persistent scratch buffers reused across rebuild()/repair() calls (zero allocs after warmup).
        scratch_worklist: std.ArrayList(Id) = .empty,
        scratch_repaired: std.ArrayList(Id) = .empty,
        scratch_node_dedup: NodeDedupMap = .empty,
        scratch_parent_dedup: ParentDedupMap = .empty,
        scratch_analysis_parents: std.ArrayList(ParentEdge) = .empty,
        scratch_stamp: std.ArrayList(u32) = .empty,
        stamp_gen: u32 = 0,

        // Comptime-specialized inverted operator index (`op_tag -> canonical class Ids`).
        op_index: OpIndexStorage = .{},
        op_index_enabled: bool = false,
        op_index_built: bool = false,
        op_index_dirty: bool = false,

        // Semi-naive delta epoch tracking for incremental E-matching.
        epoch_tracking: bool = false,
        current_epoch: u64 = 0,
        modified_log: std.ArrayList(Id) = .empty,
        epoch_starts: std.ArrayList(usize) = .empty,

        // Optional zero-overhead explanation forest (`null` by default = 0 allocations, 0 ns).
        explanations: ?*ExplanationForest(Language) = null,

        pub fn init(allocator: Allocator) Self {
            return initWithAnalysis(allocator, .{});
        }

        pub fn initWithAnalysis(allocator: Allocator, analysis_state: Analysis) Self {
            return .{
                .allocator = allocator,
                .analysis = analysis_state,
            };
        }

        pub fn deinit(self: *Self) void {
            if (comptime lang_mod.hasCustomDeinit(Language)) {
                for (self.hashcons.meta, 0..) |m, idx| {
                    if (m >= 0x80) {
                        lang_mod.deinitNode(Language, &self.hashcons.entries[idx].key, self.allocator);
                    }
                }
                for (self.class_values.items) |*eclass| {
                    var cur = eclass.parent_head;
                    while (cur != invalid_edge) {
                        const next = self.parent_pool.items[cur].next;
                        lang_mod.deinitNode(Language, &self.parent_pool.items[cur].edge.node, self.allocator);
                        cur = next;
                    }
                }
            }
            self.hashcons.deinit(self.allocator);
            self.parent_pool.deinit(self.allocator);

            for (self.class_values.items) |*eclass| {
                eclass.deinit(self.allocator, &self.analysis);
            }
            self.class_ids.deinit(self.allocator);
            self.class_values.deinit(self.allocator);
            self.class_slots.deinit(self.allocator);

            for (self.node_slabs.items) |chunk| {
                self.allocator.free(chunk);
            }
            self.node_slabs.deinit(self.allocator);

            self.unionfind.deinit(self.allocator);
            self.pending.deinit(self.allocator);
            self.analysis_pending.deinit(self.allocator);
            self.dirty_classes.deinit(self.allocator);

            self.scratch_worklist.deinit(self.allocator);
            self.scratch_repaired.deinit(self.allocator);
            self.scratch_node_dedup.deinit(self.allocator);
            self.scratch_parent_dedup.deinit(self.allocator);
            self.scratch_analysis_parents.deinit(self.allocator);
            self.scratch_stamp.deinit(self.allocator);

            self.op_index.deinit(self.allocator);
            self.modified_log.deinit(self.allocator);
            self.epoch_starts.deinit(self.allocator);

            if (self.explanations) |ex| {
                ex.deinit(self.allocator);
                self.allocator.destroy(ex);
            }

            self.* = undefined;
        }

        fn allocSlabSlot(self: *Self) Allocator.Error!*Language {
            if (self.slab_cursor >= slab_chunk_len) {
                try self.node_slabs.ensureUnusedCapacity(self.allocator, 1);
                const chunk = try self.allocator.alloc(Language, slab_chunk_len);
                self.node_slabs.appendAssumeCapacity(chunk);
                self.slab_cursor = 0;
            }
            const chunk = self.node_slabs.items[self.node_slabs.items.len - 1];
            const ptr = &chunk[self.slab_cursor];
            self.slab_cursor += 1;
            return ptr;
        }

        fn allocParentPoolSlot(self: *Self, edge: ParentEdge) Allocator.Error!u32 {
            if (self.parent_free_head != invalid_edge) {
                const idx = self.parent_free_head;
                self.parent_free_head = self.parent_pool.items[idx].next;
                self.parent_pool.items[idx] = .{ .edge = edge, .next = invalid_edge };
                return idx;
            }
            const idx: u32 = @intCast(self.parent_pool.items.len);
            try self.parent_pool.append(self.allocator, .{ .edge = edge, .next = invalid_edge });
            return idx;
        }

        inline fn freeParentPoolSlot(self: *Self, idx: u32) void {
            self.parent_pool.items[idx].next = self.parent_free_head;
            self.parent_free_head = idx;
        }

        fn pushParentEdge(self: *Self, child_class: *EClass, edge: ParentEdge) Allocator.Error!u32 {
            const idx = try self.allocParentPoolSlot(edge);
            if (child_class.parent_head == invalid_edge) {
                child_class.parent_head = idx;
                child_class.parent_tail = idx;
            } else {
                self.parent_pool.items[child_class.parent_tail].next = idx;
                child_class.parent_tail = idx;
            }
            return idx;
        }

        /// Iterates all parent class IDs referencing `eclass` (for extractors & semi-naive delta).
        pub inline fn parentHead(self: *const Self, eclass: *const EClass) u32 {
            _ = self;
            return eclass.parent_head;
        }

        pub inline fn parentEdgeAt(self: *const Self, idx: u32) ParentEdge {
            return self.parent_pool.items[idx].edge;
        }

        pub inline fn parentNext(self: *const Self, idx: u32) u32 {
            return self.parent_pool.items[idx].next;
        }

        pub inline fn isParentEnd(idx: u32) bool {
            return idx == invalid_edge;
        }

        /// Enables optional Nieuwenhuis-Oliveras equational proof tracking.
        /// Call immediately after `init()` before adding nodes.
        pub fn enableExplanations(self: *Self) Allocator.Error!void {
            if (self.explanations != null) return;
            const ex = try self.allocator.create(ExplanationForest(Language));
            ex.* = ExplanationForest(Language).init();
            self.explanations = ex;
        }

        /// Produces a minimal equational proof chain explaining why `a == b`.
        pub fn explainEquivalence(
            self: *const Self,
            allocator: Allocator,
            a: Id,
            b: Id,
        ) (Allocator.Error || error{ ExplanationsDisabled, NotEquivalent })!Explanation {
            const ex = self.explanations orelse return error.ExplanationsDisabled;
            return ex.explain(allocator, a, b);
        }

        /// Returns the canonical representative `Id` for `id` (non-mutating).
        pub inline fn find(self: *const Self, id: Id) Id {
            return self.unionfind.find(id);
        }

        /// Returns the canonical representative `Id` for `id` with single-pass path halving.
        pub inline fn findMut(self: *Self, id: Id) Id {
            return self.unionfind.findMut(id);
        }

        /// Number of currently live canonical e-classes.
        pub inline fn classCount(self: *const Self) usize {
            return self.class_ids.items.len;
        }

        /// Total number of e-nodes across all live e-classes in O(1).
        pub inline fn nodeCount(self: *const Self) usize {
            return self.total_nodes;
        }

        /// Returns whether `a` and `b` currently belong to the same e-class.
        pub inline fn areEquivalent(self: *const Self, a: Id, b: Id) bool {
            return self.find(a) == self.find(b);
        }

        inline fn getClassPtrCanonical(self: *Self, canon: Id) ?*EClass {
            const idx = canon.index();
            if (idx >= self.class_slots.items.len) return null;
            const slot = self.class_slots.items[idx];
            if (slot == invalid_slot) return null;
            return &self.class_values.items[slot];
        }

        inline fn getClassConstPtrCanonical(self: *const Self, canon: Id) ?*const EClass {
            const idx = canon.index();
            if (idx >= self.class_slots.items.len) return null;
            const slot = self.class_slots.items[idx];
            if (slot == invalid_slot) return null;
            return &self.class_values.items[slot];
        }

        /// Returns the dense slot index `0..classCount()` for a canonical class `Id`, or `null`.
        pub inline fn classSlot(self: *const Self, id: Id) ?usize {
            const canon = self.find(id);
            const idx = canon.index();
            if (idx >= self.class_slots.items.len) return null;
            const slot = self.class_slots.items[idx];
            return if (slot == invalid_slot) null else @as(usize, slot);
        }

        /// Returns a const pointer to the canonical `EClass` containing `id` in O(1) (no hashing).
        pub inline fn getClass(self: *const Self, id: Id) *const EClass {
            const canon = self.find(id);
            const slot = self.class_slots.items[canon.index()];
            std.debug.assert(slot != invalid_slot);
            return &self.class_values.items[slot];
        }

        /// Returns a mutable pointer to the canonical `EClass` containing `id` in O(1) (no hashing).
        pub inline fn getClassMut(self: *Self, id: Id) *EClass {
            const canon = self.findMut(id);
            const slot = self.class_slots.items[canon.index()];
            std.debug.assert(slot != invalid_slot);
            return &self.class_values.items[slot];
        }

        /// Returns a const pointer to the `Analysis.Data` for `id`'s e-class.
        pub inline fn classData(self: *const Self, id: Id) *const Analysis.Data {
            return &self.getClass(id).data;
        }

        /// Returns a mutable pointer to the `Analysis.Data` for `id`'s e-class.
        pub inline fn classDataMut(self: *Self, id: Id) *Analysis.Data {
            return &self.getClassMut(id).data;
        }

        /// Returns slice of all canonical e-class `Id`s (deterministic order).
        pub inline fn classIds(self: *const Self) []const Id {
            return self.class_ids.items;
        }

        /// Returns slice of all live `EClass` structs (aligned with `classIds()`).
        pub inline fn classValues(self: *const Self) []const EClass {
            return self.class_values.items;
        }

        /// Enables and refreshes the op-tag inverted index so E-matching only scans
        /// e-classes containing a pattern's root operator.
        pub fn ensureOpIndex(self: *Self) Allocator.Error!void {
            self.op_index_enabled = true;
            if (self.op_index_built and !self.op_index_dirty) return;

            self.op_index.clearRetainingCapacity();

            if (dense_op_count) |N| {
                var seen_words = [_]u64{0} ** ((N + 63) / 64);
                for (self.class_ids.items, self.class_values.items) |cid, eclass| {
                    @memset(&seen_words, 0);
                    for (eclass.nodes.items) |*node| {
                        const tag = lang_mod.opTag(Language, node);
                        const word = tag >> 6;
                        const bit: u64 = @as(u64, 1) << @as(u6, @intCast(tag & 63));
                        if ((seen_words[word] & bit) == 0) {
                            seen_words[word] |= bit;
                            try self.op_index.append(self.allocator, tag, cid);
                        }
                    }
                }
            } else {
                var seen_tags: std.AutoHashMapUnmanaged(u32, void) = .empty;
                defer seen_tags.deinit(self.allocator);
                for (self.class_ids.items, self.class_values.items) |cid, eclass| {
                    seen_tags.clearRetainingCapacity();
                    for (eclass.nodes.items) |*node| {
                        const tag = lang_mod.opTag(Language, node);
                        const gop = try seen_tags.getOrPut(self.allocator, tag);
                        if (!gop.found_existing) {
                            try self.op_index.append(self.allocator, tag, cid);
                        }
                    }
                }
            }

            self.op_index_built = true;
            self.op_index_dirty = false;
        }

        /// Returns the dense slice of canonical e-class `Id`s containing at least one
        /// e-node with operator discriminant `tag`, or `null` if the index is not ready.
        pub inline fn classesForOp(self: *const Self, tag: u32) ?[]const Id {
            if (!self.op_index_built or self.op_index_dirty) return null;
            return self.op_index.get(tag);
        }

        /// Enables semi-naive delta epoch tracking (automatically used by `Runner`).
        pub fn beginEpochTracking(self: *Self) Allocator.Error!void {
            self.epoch_tracking = true;
            self.current_epoch = 0;
            self.modified_log.clearRetainingCapacity();
            self.epoch_starts.clearRetainingCapacity();
            try self.epoch_starts.append(self.allocator, 0);
        }

        /// Advances the semi-naive delta epoch boundary (called between Runner iterations).
        pub fn advanceEpoch(self: *Self) Allocator.Error!void {
            if (!self.epoch_tracking) return;
            self.current_epoch += 1;
            try self.epoch_starts.append(self.allocator, self.modified_log.items.len);
        }

        /// Returns all class IDs modified at or after `since_epoch`.
        pub inline fn modifiedSinceEpoch(self: *const Self, since_epoch: u64) []const Id {
            if (!self.epoch_tracking or since_epoch >= self.epoch_starts.items.len) return &.{};
            const start = self.epoch_starts.items[@intCast(since_epoch)];
            return self.modified_log.items[start..];
        }

        inline fn hasNonCanonicalChild(self: *Self, node: *const Language) bool {
            for (node.children()) |c| {
                if (self.findMut(c) != c) return true;
            }
            return false;
        }

        /// Canonicalizes all child `Id`s of `node` in-place.
        pub inline fn canonicalizeNode(self: *Self, node: *Language) void {
            for (node.childrenMut()) |*c| {
                c.* = self.findMut(c.*);
            }
        }

        /// Looks up an e-node in the hashcons without mutating the e-graph.
        /// Returns its canonical e-class `Id` if present.
        pub fn lookup(self: *const Self, enode: Language) Allocator.Error!?Id {
            if (comptime !lang_mod.hasCustomDeinit(Language)) {
                var copy = enode;
                for (copy.childrenMut()) |*c| {
                    c.* = self.find(c.*);
                }
                if (self.hashcons.get(copy)) |existing| {
                    return self.find(existing);
                }
                return null;
            } else {
                var copy = try lang_mod.cloneNode(Language, enode, self.allocator);
                defer lang_mod.deinitNode(Language, &copy, self.allocator);
                for (copy.childrenMut()) |*c| {
                    c.* = self.find(c.*);
                }
                if (self.hashcons.get(copy)) |existing| {
                    return self.find(existing);
                }
                return null;
            }
        }

        /// Zero-allocation hashcons probe for already-canonicalized POD nodes.
        pub inline fn lookupCanonical(self: *const Self, canonical_node: Language) ?Id {
            if (self.hashcons.get(canonical_node)) |existing| {
                return self.find(existing);
            }
            return null;
        }

        /// Adds `enode` to the e-graph with automatic canonicalization and hashconsing.
        /// If an equivalent canonical node already exists, returns its existing e-class `Id`.
        /// OOM-safe: rolls back partial allocations before committing the new e-class.
        pub fn add(self: *Self, enode: Language) Allocator.Error!Id {
            // Fast single-probe path for plain-old-data languages (zero clone/deinit overhead!).
            if (comptime !lang_mod.hasCustomDeinit(Language)) {
                var node = enode;
                const ch_mut = node.childrenMut();
                for (ch_mut) |*c| {
                    std.debug.assert(c.index() < self.unionfind.len());
                    c.* = self.findMut(c.*);
                }

                // Single-probe flat Swiss-tag hashcons lookup (1 hash, 1 probe, 0 rollback on OOM!).
                const pr = self.hashcons.probe(node);
                if (pr.found) {
                    return self.findMut(self.hashcons.entries[pr.slot].val);
                }

                var committed = false;

                var data = try analysis_mod.callMake(Analysis, &self.analysis, self, &node);
                errdefer if (!committed) analysis_mod.callDeinitData(Analysis, &self.analysis, &data, self.allocator);

                const raw_children = node.children();
                const unique_children_count: usize = switch (raw_children.len) {
                    0 => 0,
                    1 => 1,
                    2 => if (raw_children[0] == raw_children[1]) @as(usize, 1) else @as(usize, 2),
                    else => blk: {
                        var cnt: usize = 0;
                        for (raw_children, 0..) |child_id, idx| {
                            if (!isDuplicateChild(raw_children[0..idx], child_id)) cnt += 1;
                        }
                        break :blk cnt;
                    },
                };

                try self.class_ids.ensureUnusedCapacity(self.allocator, 1);
                try self.class_values.ensureUnusedCapacity(self.allocator, 1);
                try self.class_slots.ensureUnusedCapacity(self.allocator, 1);
                const grew_hc = try self.hashcons.ensureSpace(self.allocator);
                if (unique_children_count > 0) {
                    try self.parent_pool.ensureUnusedCapacity(self.allocator, unique_children_count);
                }
                if (self.epoch_tracking) {
                    try self.modified_log.ensureUnusedCapacity(self.allocator, 1);
                }

                const slab_slot = try self.allocSlabSlot();
                const id = try self.unionfind.makeSet(self.allocator);
                errdefer if (!committed) self.unionfind.popLast();

                if (self.explanations) |ex| {
                    try ex.recordNode(self.allocator, id, enode);
                }
                errdefer if (!committed) {
                    if (self.explanations) |ex| ex.popLast(self.allocator);
                };

                if (self.op_index_enabled and self.op_index_built and !self.op_index_dirty) {
                    const tag = lang_mod.opTag(Language, &node);
                    try self.op_index.append(self.allocator, tag, id);
                }

                // === INFALLIBLE COMMIT PHASE ===
                if (grew_hc) {
                    self.hashcons.putAssumeCapacity(node, id);
                } else {
                    self.hashcons.insertAtSlot(pr.slot, pr.fp, node, id);
                }
                slab_slot.* = node;

                const slot: u32 = @intCast(self.class_ids.items.len);
                self.class_ids.appendAssumeCapacity(id);
                self.class_values.appendAssumeCapacity(.{
                    .id = id,
                    .nodes = .{
                        .items = @as([*]Language, @ptrCast(slab_slot))[0..1],
                        .capacity = 0,
                    },
                    .data = data,
                });
                self.class_slots.appendAssumeCapacity(slot);

                const children = slab_slot.children();
                for (children, 0..) |child_id, idx| {
                    if (idx > 0 and isDuplicateChild(children[0..idx], child_id)) continue;
                    const edge = ParentEdge{ .node = node, .class_id = id };
                    const pool_idx: u32 = if (self.parent_free_head != invalid_edge) blk: {
                        const p_idx = self.parent_free_head;
                        self.parent_free_head = self.parent_pool.items[p_idx].next;
                        self.parent_pool.items[p_idx] = .{ .edge = edge, .next = invalid_edge };
                        break :blk p_idx;
                    } else blk: {
                        const p_idx: u32 = @intCast(self.parent_pool.items.len);
                        self.parent_pool.appendAssumeCapacity(.{ .edge = edge, .next = invalid_edge });
                        break :blk p_idx;
                    };

                    const child_slot = self.class_slots.items[child_id.index()];
                    const child_class = &self.class_values.items[child_slot];
                    if (child_class.parent_head == invalid_edge) {
                        child_class.parent_head = pool_idx;
                        child_class.parent_tail = pool_idx;
                    } else {
                        self.parent_pool.items[child_class.parent_tail].next = pool_idx;
                        child_class.parent_tail = pool_idx;
                    }
                }

                committed = true;
                self.total_nodes += 1;
                self.memo_version += 1;
                if (self.epoch_tracking) {
                    self.modified_log.appendAssumeCapacity(id);
                }

                try analysis_mod.callModify(Analysis, &self.analysis, self, id);
                return self.findMut(id);
            }

            // General OOM-safe path for heap-backed custom-deinit languages:
            var node = try lang_mod.cloneNode(Language, enode, self.allocator);
            var node_owned = true;
            errdefer if (node_owned) lang_mod.deinitNode(Language, &node, self.allocator);

            for (node.childrenMut()) |*c| {
                std.debug.assert(c.index() < self.unionfind.len());
                c.* = self.findMut(c.*);
            }

            if (self.hashcons.get(node)) |existing| {
                lang_mod.deinitNode(Language, &node, self.allocator);
                node_owned = false;
                return self.findMut(existing);
            }

            var committed = false;

            var data = try analysis_mod.callMake(Analysis, &self.analysis, self, &node);
            errdefer if (!committed) analysis_mod.callDeinitData(Analysis, &self.analysis, &data, self.allocator);

            const raw_children = node.children();
            var unique_children_count: usize = 0;
            for (raw_children, 0..) |child_id, idx| {
                if (!isDuplicateChild(raw_children[0..idx], child_id)) {
                    unique_children_count += 1;
                }
            }

            try self.class_ids.ensureUnusedCapacity(self.allocator, 1);
            try self.class_values.ensureUnusedCapacity(self.allocator, 1);
            try self.class_slots.ensureUnusedCapacity(self.allocator, 1);
            _ = try self.hashcons.ensureSpace(self.allocator);
            if (unique_children_count > 0) {
                try self.parent_pool.ensureUnusedCapacity(self.allocator, unique_children_count);
            }
            if (self.epoch_tracking) {
                try self.modified_log.ensureUnusedCapacity(self.allocator, 1);
            }

            const slab_slot = try self.allocSlabSlot();
            const id = try self.unionfind.makeSet(self.allocator);
            errdefer if (!committed) self.unionfind.popLast();

            if (self.explanations) |ex| {
                try ex.recordNode(self.allocator, id, enode);
            }
            errdefer if (!committed) {
                if (self.explanations) |ex| ex.popLast(self.allocator);
            };

            var hc_key = try lang_mod.cloneNode(Language, node, self.allocator);
            errdefer if (!committed) lang_mod.deinitNode(Language, &hc_key, self.allocator);

            var parent_clones_stack: [16]Language = undefined;
            var parent_clones_heap: ?[]Language = null;
            var parent_clones_len: usize = 0;
            defer if (parent_clones_heap) |buf| self.allocator.free(buf);
            errdefer if (!committed) {
                const slice = if (parent_clones_heap) |buf| buf[0..parent_clones_len] else parent_clones_stack[0..parent_clones_len];
                for (slice) |*p| lang_mod.deinitNode(Language, p, self.allocator);
            };

            if (unique_children_count > parent_clones_stack.len) {
                parent_clones_heap = try self.allocator.alloc(Language, unique_children_count);
            }
            const target = if (parent_clones_heap) |buf| buf else parent_clones_stack[0..];
            for (0..unique_children_count) |k| {
                target[k] = try lang_mod.cloneNode(Language, node, self.allocator);
                parent_clones_len = k + 1;
            }

            if (self.op_index_enabled and self.op_index_built and !self.op_index_dirty) {
                const tag = lang_mod.opTag(Language, &node);
                try self.op_index.append(self.allocator, tag, id);
            }

            slab_slot.* = node;
            node_owned = false;

            const slot: u32 = @intCast(self.class_ids.items.len);
            self.class_ids.appendAssumeCapacity(id);
            self.class_values.appendAssumeCapacity(.{
                .id = id,
                .nodes = .{
                    .items = @as([*]Language, @ptrCast(slab_slot))[0..1],
                    .capacity = 0,
                },
                .data = data,
            });
            self.class_slots.appendAssumeCapacity(slot);
            self.hashcons.putAssumeCapacity(hc_key, id);

            const children = slab_slot.children();
            var clone_idx: usize = 0;
            for (children, 0..) |child_id, idx| {
                if (isDuplicateChild(children[0..idx], child_id)) continue;
                const src = if (parent_clones_heap) |buf| buf else parent_clones_stack[0..];
                const p_node = src[clone_idx];
                clone_idx += 1;

                const edge = ParentEdge{ .node = p_node, .class_id = id };
                const pool_idx: u32 = if (self.parent_free_head != invalid_edge) blk: {
                    const p_idx = self.parent_free_head;
                    self.parent_free_head = self.parent_pool.items[p_idx].next;
                    self.parent_pool.items[p_idx] = .{ .edge = edge, .next = invalid_edge };
                    break :blk p_idx;
                } else blk: {
                    const p_idx: u32 = @intCast(self.parent_pool.items.len);
                    self.parent_pool.appendAssumeCapacity(.{ .edge = edge, .next = invalid_edge });
                    break :blk p_idx;
                };

                const child_class = self.getClassPtrCanonical(child_id).?;
                if (child_class.parent_head == invalid_edge) {
                    child_class.parent_head = pool_idx;
                    child_class.parent_tail = pool_idx;
                } else {
                    self.parent_pool.items[child_class.parent_tail].next = pool_idx;
                    child_class.parent_tail = pool_idx;
                }
            }

            committed = true;
            self.total_nodes += 1;
            self.memo_version += 1;
            if (self.epoch_tracking) {
                self.modified_log.appendAssumeCapacity(id);
            }

            try analysis_mod.callModify(Analysis, &self.analysis, self, id);
            return self.findMut(id);
        }

        /// Adds `enode` and immediately unions it into `existing_id`'s e-class.
        pub fn addEquivalent(self: *Self, existing_id: Id, enode: Language) Allocator.Error!Id {
            const new_id = try self.add(enode);
            _ = try self.union_(existing_id, new_id);
            return self.findMut(existing_id);
        }

        /// Inserts an entire `RecExpr` into the e-graph and returns its root e-class `Id`.
        pub fn addRecExpr(self: *Self, expr: *const lang_mod.RecExpr(Language)) Allocator.Error!Id {
            std.debug.assert(expr.len() > 0);
            var id_map = try self.allocator.alloc(Id, expr.len());
            defer self.allocator.free(id_map);

            for (expr.slice(), 0..) |raw_node, i| {
                var node = try lang_mod.cloneNode(Language, raw_node, self.allocator);
                defer lang_mod.deinitNode(Language, &node, self.allocator);
                for (node.childrenMut()) |*c| {
                    c.* = id_map[c.index()];
                }
                id_map[i] = try self.add(node);
            }
            return id_map[expr.len() - 1];
        }

        /// Inserts an entire `DagExpr` into the e-graph.
        pub fn addDagExpr(
            self: *Self,
            dag: *const lang_mod.DagExpr(Language),
            out_root_ids: ?[]Id,
        ) Allocator.Error!void {
            var id_map = try self.allocator.alloc(Id, dag.len());
            defer self.allocator.free(id_map);

            for (dag.slice(), 0..) |raw_node, i| {
                var node = try lang_mod.cloneNode(Language, raw_node, self.allocator);
                defer lang_mod.deinitNode(Language, &node, self.allocator);
                for (node.childrenMut()) |*c| {
                    c.* = id_map[c.index()];
                }
                id_map[i] = try self.add(node);
            }
            if (out_root_ids) |out| {
                std.debug.assert(out.len == dag.rootSlice().len);
                for (dag.rootSlice(), 0..) |r, i| {
                    out[i] = self.findMut(id_map[r.index()]);
                }
            }
        }

        /// Merges the e-classes containing `id1` and `id2`.
        /// Returns `true` if the two classes were distinct and are now unified.
        /// Congruence closure is deferred until `rebuild()`.
        /// Canonical root selection is strictly deterministic (`@min(r1, r2)`).
        pub fn union_(self: *Self, id1: Id, id2: Id) Allocator.Error!bool {
            return self.unionWithJustification(id1, id2, .external);
        }

        /// Merges `id1` and `id2` while tagging the proof edge with a named rewrite rule
        /// when explanations are enabled.
        pub fn unionWithReason(self: *Self, id1: Id, id2: Id, rule_name: []const u8) Allocator.Error!bool {
            return self.unionWithJustification(id1, id2, .{ .rule = rule_name });
        }

        fn unionWithJustification(
            self: *Self,
            id1: Id,
            id2: Id,
            justification: Justification,
        ) Allocator.Error!bool {
            const r1 = self.findMut(id1);
            const r2 = self.findMut(id2);
            if (r1 == r2) return false;

            const winner: Id = if (r1.raw() < r2.raw()) r1 else r2;
            const loser: Id = if (r1.raw() < r2.raw()) r2 else r1;

            const winner_slot = self.class_slots.items[winner.index()];
            const loser_slot = self.class_slots.items[loser.index()];
            std.debug.assert(winner_slot != invalid_slot and loser_slot != invalid_slot);

            const winner_class = &self.class_values.items[winner_slot];
            const loser_class = &self.class_values.items[loser_slot];

            // Pre-reserve capacities before mutating unionfind/classes for OOM safety.
            const merged_nodes = winner_class.nodes.items.len + loser_class.nodes.items.len;
            const swap_nodes = winner_class.nodes.capacity < loser_class.nodes.capacity or
                (winner_class.nodes.capacity == loser_class.nodes.capacity and winner_class.nodes.items.len < loser_class.nodes.items.len);
            if (swap_nodes) {
                try loser_class.nodes.ensureTotalCapacity(self.allocator, merged_nodes);
            } else {
                try winner_class.nodes.ensureTotalCapacity(self.allocator, merged_nodes);
            }

            try self.pending.ensureUnusedCapacity(self.allocator, 1);
            try self.analysis_pending.ensureUnusedCapacity(self.allocator, 1);
            try self.dirty_classes.ensureUnusedCapacity(self.allocator, 1);
            if (self.epoch_tracking) {
                try self.modified_log.ensureUnusedCapacity(self.allocator, 1);
            }

            const did_merge = try analysis_mod.callMerge(Analysis, &self.analysis, &winner_class.data, loser_class.data);

            // Infallible commit phase:
            self.unionfind.unionTo(loser, winner);
            if (self.explanations) |ex| {
                ex.recordUnion(id1, id2, justification);
            }

            if (swap_nodes) {
                std.mem.swap(NodeList, &winner_class.nodes, &loser_class.nodes);
            }
            winner_class.nodes.appendSliceAssumeCapacity(loser_class.nodes.items);
            loser_class.nodes.deinitHeapOnly(self.allocator);

            // O(1) linked-list splice of parent edges (zero copies, zero allocations!).
            if (loser_class.parent_head != invalid_edge) {
                if (winner_class.parent_head == invalid_edge) {
                    winner_class.parent_head = loser_class.parent_head;
                    winner_class.parent_tail = loser_class.parent_tail;
                } else {
                    self.parent_pool.items[winner_class.parent_tail].next = loser_class.parent_head;
                    winner_class.parent_tail = loser_class.parent_tail;
                }
                loser_class.parent_head = invalid_edge;
                loser_class.parent_tail = invalid_edge;
            }

            winner_class.id = winner;

            // O(1) swap-remove of `loser` from dense class arrays.
            const last_slot: u32 = @intCast(self.class_ids.items.len - 1);
            if (loser_slot != last_slot) {
                const moved_id = self.class_ids.items[last_slot];
                self.class_ids.items[loser_slot] = moved_id;
                self.class_values.items[loser_slot] = self.class_values.items[last_slot];
                self.class_slots.items[moved_id.index()] = loser_slot;
            }
            _ = self.class_ids.pop();
            _ = self.class_values.pop();
            self.class_slots.items[loser.index()] = invalid_slot;

            self.pending.appendAssumeCapacity(winner);
            self.dirty_classes.appendAssumeCapacity(winner);
            if (did_merge.a_changed or did_merge.b_changed) {
                self.analysis_pending.appendAssumeCapacity(winner);
            }
            if (self.epoch_tracking) {
                self.modified_log.appendAssumeCapacity(winner);
            }
            if (self.op_index_enabled) {
                self.op_index_dirty = true;
            }

            self.clean = false;
            self.memo_version += 1;
            return true;
        }

        fn nextStamp(self: *Self) Allocator.Error!u32 {
            const needed = self.unionfind.len();
            if (self.scratch_stamp.items.len < needed) {
                const old_len = self.scratch_stamp.items.len;
                try self.scratch_stamp.resize(self.allocator, needed);
                @memset(self.scratch_stamp.items[old_len..needed], 0);
            }
            if (self.stamp_gen == std.math.maxInt(u32)) {
                @memset(self.scratch_stamp.items, 0);
                self.stamp_gen = 1;
            } else {
                self.stamp_gen += 1;
            }
            return self.stamp_gen;
        }

        /// Restores e-graph invariants via batched deferred congruence closure,
        /// upward `Analysis` fixpoint propagation, and e-class deduplication.
        /// Uses persistent scratch buffers for zero steady-state heap allocations.
        /// Returns the number of congruence merges performed.
        pub fn rebuild(self: *Self) Allocator.Error!usize {
            var total_merges: usize = 0;
            self.scratch_repaired.clearRetainingCapacity();

            while (self.pending.items.len > 0 or self.analysis_pending.items.len > 0) {
                // Phase 1: Batched congruence closure over pending merged classes.
                if (self.pending.items.len > 0) {
                    const stamp = try self.nextStamp();
                    self.scratch_worklist.clearRetainingCapacity();
                    try self.scratch_worklist.ensureTotalCapacity(self.allocator, self.pending.items.len);

                    for (self.pending.items) |id| {
                        const canon = self.findMut(id);
                        if (self.scratch_stamp.items[canon.index()] != stamp) {
                            self.scratch_stamp.items[canon.index()] = stamp;
                            self.scratch_worklist.appendAssumeCapacity(canon);
                        }
                    }
                    self.pending.clearRetainingCapacity();

                    var wi: usize = 0;
                    const wlen = self.scratch_worklist.items.len;
                    while (wi < wlen) : (wi += 1) {
                        const canon = self.findMut(self.scratch_worklist.items[wi]);
                        try self.scratch_repaired.append(self.allocator, canon);
                        total_merges += try self.repair(canon);
                    }
                    continue;
                }

                // Phase 2: Analysis upward propagation + `Analysis.modify` hooks.
                if (self.analysis_pending.items.len > 0) {
                    const stamp = try self.nextStamp();
                    self.scratch_worklist.clearRetainingCapacity();
                    try self.scratch_worklist.ensureTotalCapacity(self.allocator, self.analysis_pending.items.len);

                    for (self.analysis_pending.items) |id| {
                        const canon = self.findMut(id);
                        if (self.scratch_stamp.items[canon.index()] != stamp) {
                            self.scratch_stamp.items[canon.index()] = stamp;
                            self.scratch_worklist.appendAssumeCapacity(canon);
                        }
                    }
                    self.analysis_pending.clearRetainingCapacity();

                    var wi: usize = 0;
                    const wlen = self.scratch_worklist.items.len;
                    while (wi < wlen) : (wi += 1) {
                        const canon = self.findMut(self.scratch_worklist.items[wi]);
                        try self.repairAnalysis(canon);
                    }
                }
            }

            // Phase 3a: Remove any intermediate hashcons keys inserted during multi-wave
            // repairs whose children merged in a subsequent wave of the same rebuild.
            if (self.scratch_repaired.items.len > 0) {
                const stamp = try self.nextStamp();
                for (self.scratch_repaired.items) |raw_id| {
                    const cid = self.findMut(raw_id);
                    if (self.scratch_stamp.items[cid.index()] == stamp) continue;
                    self.scratch_stamp.items[cid.index()] = stamp;

                    const eclass = self.getClassPtrCanonical(cid) orelse continue;
                    var cur = eclass.parent_head;
                    while (cur != invalid_edge) {
                        const edge = &self.parent_pool.items[cur].edge;
                        if (self.hasNonCanonicalChild(&edge.node)) {
                            if (self.hashcons.fetchRemove(edge.node)) |removed| {
                                var old_key = removed.key;
                                lang_mod.deinitNode(Language, &old_key, self.allocator);
                            }
                            self.canonicalizeNode(&edge.node);
                        }
                        edge.class_id = self.findMut(edge.class_id);
                        cur = self.parent_pool.items[cur].next;
                    }
                }
            }

            // Phase 3b: Canonicalize & deduplicate node lists and refresh hashcons values
            // for every class touched during merges/repairs.
            if (self.dirty_classes.items.len > 0) {
                const stamp = try self.nextStamp();
                self.scratch_worklist.clearRetainingCapacity();
                try self.scratch_worklist.ensureTotalCapacity(self.allocator, self.dirty_classes.items.len);

                for (self.dirty_classes.items) |id| {
                    const canon = self.findMut(id);
                    if (self.scratch_stamp.items[canon.index()] != stamp) {
                        self.scratch_stamp.items[canon.index()] = stamp;
                        self.scratch_worklist.appendAssumeCapacity(canon);
                    }
                }

                for (self.scratch_worklist.items) |cid| {
                    const eclass = self.getClassPtrCanonical(cid) orelse continue;
                    self.scratch_node_dedup.clearRetainingCapacity();
                    try self.scratch_node_dedup.ensureTotalCapacity(self.allocator, eclass.nodes.items.len);

                    const old_len = eclass.nodes.items.len;
                    var write_idx: usize = 0;
                    for (eclass.nodes.items) |*node| {
                        if (self.hasNonCanonicalChild(node)) {
                            if (self.hashcons.fetchRemove(node.*)) |removed| {
                                var old_key = removed.key;
                                lang_mod.deinitNode(Language, &old_key, self.allocator);
                            }
                            self.canonicalizeNode(node);
                        }
                        const gop = self.scratch_node_dedup.getOrPutAssumeCapacity(node.*);
                        if (!gop.found_existing) {
                            eclass.nodes.items[write_idx] = node.*;
                            write_idx += 1;
                            if (self.hashcons.getPtr(node.*)) |hc_val| {
                                hc_val.* = cid;
                            } else {
                                var hc_key = try lang_mod.cloneNode(Language, node.*, self.allocator);
                                errdefer lang_mod.deinitNode(Language, &hc_key, self.allocator);
                                try self.hashcons.put(self.allocator, hc_key, cid);
                            }
                        } else {
                            lang_mod.deinitNode(Language, node, self.allocator);
                        }
                    }
                    eclass.nodes.shrinkRetainingCapacity(write_idx);
                    self.total_nodes -= (old_len - write_idx);
                    if (self.epoch_tracking) {
                        try self.modified_log.append(self.allocator, cid);
                    }
                }
                self.dirty_classes.clearRetainingCapacity();
            }

            self.clean = true;
            return total_merges;
        }

        fn repair(self: *Self, eclass_id: Id) Allocator.Error!usize {
            var merges: usize = 0;

            const class_ptr = self.getClassPtrCanonical(eclass_id) orelse return 0;
            const old_head = class_ptr.parent_head;
            if (old_head == invalid_edge) return 0;

            class_ptr.parent_head = invalid_edge;
            class_ptr.parent_tail = invalid_edge;

            var cur = old_head;
            errdefer {
                var rem = cur;
                while (rem != invalid_edge) {
                    const nxt = self.parent_pool.items[rem].next;
                    if (comptime lang_mod.hasCustomDeinit(Language)) {
                        lang_mod.deinitNode(Language, &self.parent_pool.items[rem].edge.node, self.allocator);
                    }
                    self.freeParentPoolSlot(rem);
                    rem = nxt;
                }
            }

            self.scratch_parent_dedup.clearRetainingCapacity();
            errdefer {
                if (comptime lang_mod.hasCustomDeinit(Language)) {
                    for (self.scratch_parent_dedup.keys()) |*k| {
                        lang_mod.deinitNode(Language, k, self.allocator);
                    }
                }
                self.scratch_parent_dedup.clearRetainingCapacity();
            }

            while (cur != invalid_edge) {
                const slot_idx = cur;
                const next = self.parent_pool.items[slot_idx].next;
                const edge = self.parent_pool.items[slot_idx].edge;
                cur = next;
                self.freeParentPoolSlot(slot_idx);

                var p_node = edge.node;
                var p_node_owned = true;
                errdefer if (p_node_owned) lang_mod.deinitNode(Language, &p_node, self.allocator);

                const children_changed = self.hasNonCanonicalChild(&p_node);
                if (children_changed) {
                    if (self.hashcons.fetchRemove(p_node)) |removed| {
                        var old_key = removed.key;
                        lang_mod.deinitNode(Language, &old_key, self.allocator);
                    }
                    self.canonicalizeNode(&p_node);
                }

                var p_class = self.findMut(edge.class_id);
                if (children_changed) {
                    try self.dirty_classes.append(self.allocator, p_class);
                }

                const gop = try self.scratch_parent_dedup.getOrPut(self.allocator, p_node);
                if (gop.found_existing) {
                    const prev_class = self.findMut(gop.value_ptr.*);
                    if (try self.unionWithJustification(p_class, prev_class, .congruence)) {
                        merges += 1;
                    }
                    p_class = self.findMut(p_class);
                    gop.value_ptr.* = p_class;

                    if (self.hashcons.getPtr(gop.key_ptr.*)) |hc_val| {
                        hc_val.* = p_class;
                    } else {
                        var hc_key = try lang_mod.cloneNode(Language, gop.key_ptr.*, self.allocator);
                        errdefer lang_mod.deinitNode(Language, &hc_key, self.allocator);
                        try self.hashcons.put(self.allocator, hc_key, p_class);
                    }

                    lang_mod.deinitNode(Language, &p_node, self.allocator);
                    p_node_owned = false;
                } else {
                    p_node_owned = false; // owned by `scratch_parent_dedup` key
                    gop.value_ptr.* = p_class;

                    if (self.hashcons.getPtr(p_node)) |hc_val| {
                        const hc_canon = self.findMut(hc_val.*);
                        if (hc_canon != p_class) {
                            if (try self.unionWithJustification(p_class, hc_canon, .congruence)) {
                                merges += 1;
                            }
                            p_class = self.findMut(p_class);
                            gop.value_ptr.* = p_class;
                            if (self.hashcons.getPtr(p_node)) |hc_val2| {
                                hc_val2.* = p_class;
                            }
                        } else {
                            hc_val.* = p_class;
                        }
                    } else {
                        var hc_key = try lang_mod.cloneNode(Language, p_node, self.allocator);
                        errdefer lang_mod.deinitNode(Language, &hc_key, self.allocator);
                        try self.hashcons.put(self.allocator, hc_key, p_class);
                    }
                }
            }

            // Re-attach surviving unique parent edges (recycling freed pool slots -> zero allocs!).
            const final_canon = self.findMut(eclass_id);
            const target_class = self.getClassPtrCanonical(final_canon).?;
            const np_keys = self.scratch_parent_dedup.keys();
            const np_vals = self.scratch_parent_dedup.values();
            // Ensure pool has enough slots before moving ownership (guaranteed since we freed >= count slots).
            for (np_keys, np_vals) |k, v| {
                _ = try self.pushParentEdge(target_class, .{
                    .node = k,
                    .class_id = self.findMut(v),
                });
            }
            self.scratch_parent_dedup.clearRetainingCapacity();

            return merges;
        }

        fn repairAnalysis(self: *Self, eclass_id: Id) Allocator.Error!void {
            try analysis_mod.callModify(Analysis, &self.analysis, self, eclass_id);

            const canon = self.findMut(eclass_id);
            const eclass = self.getClassPtrCanonical(canon) orelse return;

            // Snapshot parent edges into reusable scratch buffer (zero allocs after warmup).
            const base_idx = self.scratch_analysis_parents.items.len;
            defer self.scratch_analysis_parents.shrinkRetainingCapacity(base_idx);
            var cur = eclass.parent_head;
            while (cur != invalid_edge) {
                try self.scratch_analysis_parents.append(self.allocator, self.parent_pool.items[cur].edge);
                cur = self.parent_pool.items[cur].next;
            }

            var si: usize = base_idx;
            const end_idx = self.scratch_analysis_parents.items.len;
            while (si < end_idx) : (si += 1) {
                const edge = self.scratch_analysis_parents.items[si];
                const p_id = self.findMut(edge.class_id);

                var tmp_node = try lang_mod.cloneNode(Language, edge.node, self.allocator);
                defer lang_mod.deinitNode(Language, &tmp_node, self.allocator);
                self.canonicalizeNode(&tmp_node);

                const new_data = try analysis_mod.callMake(Analysis, &self.analysis, self, &tmp_node);
                const p_class = self.getClassPtrCanonical(p_id) orelse continue;
                const did_merge = try analysis_mod.callMerge(Analysis, &self.analysis, &p_class.data, new_data);
                if (did_merge.a_changed) {
                    try self.analysis_pending.append(self.allocator, p_id);
                    if (self.epoch_tracking) {
                        try self.modified_log.append(self.allocator, p_id);
                    }
                }
            }
        }

        /// Verifies all e-graph invariants on a clean (`rebuild()`-ed) e-graph.
        pub fn checkInvariants(self: *const Self) !void {
            if (!self.clean) return error.EGraphNotClean;
            if (self.pending.items.len != 0) return error.PendingNotEmpty;
            if (self.analysis_pending.items.len != 0) return error.AnalysisPendingNotEmpty;

            var counted_nodes: usize = 0;
            var seen: NodeDedupMap = .empty;
            defer seen.deinit(self.allocator);

            for (self.class_ids.items, self.class_values.items, 0..) |cid, eclass, slot| {
                if (self.find(cid) != cid) return error.NonCanonicalClassKey;
                if (eclass.id != cid) return error.MismatchedClassId;
                if (self.class_slots.items[cid.index()] != slot) return error.MismatchedClassSlot;

                seen.clearRetainingCapacity();
                for (eclass.nodes.items) |node| {
                    for (node.children()) |c| {
                        if (self.find(c) != c) return error.NonCanonicalChild;
                        if (self.getClassConstPtrCanonical(c) == null) return error.DanglingChildClass;
                    }
                    const gop = try seen.getOrPut(self.allocator, node);
                    if (gop.found_existing) return error.DuplicateNodeInClass;

                    const hc_id = self.hashcons.get(node) orelse return error.MissingHashconsEntry;
                    if (self.find(hc_id) != cid) return error.MismatchedHashconsClass;
                    counted_nodes += 1;
                }

                var cur = eclass.parent_head;
                while (cur != invalid_edge) {
                    const edge = self.parent_pool.items[cur].edge;
                    var copy = try lang_mod.cloneNode(Language, edge.node, self.allocator);
                    defer lang_mod.deinitNode(Language, &copy, self.allocator);
                    for (copy.childrenMut()) |*c| {
                        c.* = self.find(c.*);
                    }
                    const hc_id = self.hashcons.get(copy) orelse return error.DanglingParentEdge;
                    if (self.find(hc_id) != self.find(edge.class_id)) return error.MismatchedParentEdge;
                    cur = self.parent_pool.items[cur].next;
                }
            }

            if (counted_nodes != self.total_nodes) return error.NodeCountMismatch;
            if (self.hashcons.count() != counted_nodes) return error.HashconsCountMismatch;
        }
    };
}

fn isDuplicateChild(prev: []const Id, id: Id) bool {
    for (prev) |p| {
        if (p == id) return true;
    }
    return false;
}
