const std = @import("std");
const Allocator = std.mem.Allocator;
const id_mod = @import("id.zig");
const lang_mod = @import("language.zig");
const analysis_mod = @import("analysis.zig");

pub const Id = id_mod.Id;
pub const UnionFind = id_mod.UnionFind;
pub const DidMerge = analysis_mod.DidMerge;
pub const NoAnalysis = analysis_mod.NoAnalysis;

/// Generic E-Graph supporting hashconsing, deferred congruence closure (`union_` +
/// `rebuild`), semilattice `Analysis`, and first-class multi-implementation / macro
/// nodes inside the same e-class.
pub fn EGraph(comptime Language: type, comptime Analysis: type) type {
    lang_mod.validateLanguage(Language);
    analysis_mod.validateAnalysis(Analysis);

    const HashconsMap = std.HashMapUnmanaged(Language, Id, lang_mod.LanguageContext(Language), 80);
    const NodeDedupMap = std.ArrayHashMapUnmanaged(Language, void, lang_mod.LanguageArrayContext(Language), true);
    const ParentDedupMap = std.ArrayHashMapUnmanaged(Language, Id, lang_mod.LanguageArrayContext(Language), true);

    return struct {
        const Self = @This();

        pub const Lang = Language;
        pub const AnalysisType = Analysis;
        pub const Data = Analysis.Data;

        pub const ParentEdge = struct {
            node: Language,
            class_id: Id,
        };

        pub const EClass = struct {
            id: Id,
            nodes: std.ArrayList(Language) = .empty,
            parents: std.ArrayList(ParentEdge) = .empty,
            data: Analysis.Data,

            pub fn deinit(self: *EClass, allocator: Allocator, analysis: *Analysis) void {
                if (comptime lang_mod.hasCustomDeinit(Language)) {
                    for (self.nodes.items) |*n| {
                        lang_mod.deinitNode(Language, n, allocator);
                    }
                    for (self.parents.items) |*p| {
                        lang_mod.deinitNode(Language, &p.node, allocator);
                    }
                }
                self.nodes.deinit(allocator);
                self.parents.deinit(allocator);
                analysis_mod.callDeinitData(Analysis, analysis, &self.data, allocator);
            }
        };

        allocator: Allocator,
        unionfind: UnionFind = .{},
        classes: std.AutoArrayHashMapUnmanaged(Id, EClass) = .empty,
        hashcons: HashconsMap = .empty,
        pending: std.ArrayList(Id) = .empty,
        analysis_pending: std.ArrayList(Id) = .empty,
        dirty_classes: std.ArrayList(Id) = .empty,
        clean: bool = true,
        memo_version: u64 = 0,
        analysis: Analysis = undefined,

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
                var hc_it = self.hashcons.keyIterator();
                while (hc_it.next()) |key_ptr| {
                    lang_mod.deinitNode(Language, key_ptr, self.allocator);
                }
            }
            self.hashcons.deinit(self.allocator);

            for (self.classes.values()) |*eclass| {
                eclass.deinit(self.allocator, &self.analysis);
            }
            self.classes.deinit(self.allocator);
            self.unionfind.deinit(self.allocator);
            self.pending.deinit(self.allocator);
            self.analysis_pending.deinit(self.allocator);
            self.dirty_classes.deinit(self.allocator);
            self.* = undefined;
        }

        /// Returns the canonical representative `Id` for `id` (non-mutating).
        pub inline fn find(self: *const Self, id: Id) Id {
            return self.unionfind.find(id);
        }

        /// Returns the canonical representative `Id` for `id` with path compression.
        pub inline fn findMut(self: *Self, id: Id) Id {
            return self.unionfind.findMut(id);
        }

        /// Number of currently live canonical e-classes.
        pub inline fn classCount(self: *const Self) usize {
            return self.classes.count();
        }

        /// Total number of e-nodes across all live e-classes.
        pub fn nodeCount(self: *const Self) usize {
            var total: usize = 0;
            for (self.classes.values()) |eclass| {
                total += eclass.nodes.items.len;
            }
            return total;
        }

        /// Returns whether `a` and `b` currently belong to the same e-class.
        pub inline fn areEquivalent(self: *const Self, a: Id, b: Id) bool {
            return self.find(a) == self.find(b);
        }

        /// Returns a const pointer to the canonical `EClass` containing `id`.
        pub inline fn getClass(self: *const Self, id: Id) *const EClass {
            return self.classes.getPtr(self.find(id)).?;
        }

        /// Returns a mutable pointer to the canonical `EClass` containing `id`.
        pub inline fn getClassMut(self: *Self, id: Id) *EClass {
            return self.classes.getPtr(self.findMut(id)).?;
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
            return self.classes.keys();
        }

        /// Returns slice of all live `EClass` structs (aligned with `classIds()`).
        pub inline fn classValues(self: *const Self) []const EClass {
            return self.classes.values();
        }

        /// Canonicalizes all child `Id`s of `node` in-place.
        fn hasNonCanonicalChild(self: *Self, node: *const Language) bool {
            for (node.children()) |c| {
                if (self.findMut(c) != c) return true;
            }
            return false;
        }

        pub fn canonicalizeNode(self: *Self, node: *Language) void {
            for (node.childrenMut()) |*c| {
                c.* = self.findMut(c.*);
            }
        }

        /// Looks up an e-node in the hashcons without mutating the e-graph.
        /// Returns its canonical e-class `Id` if present.
        pub fn lookup(self: *const Self, enode: Language) Allocator.Error!?Id {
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

        /// Adds `enode` to the e-graph with automatic canonicalization and hashconsing.
        /// If an equivalent canonical node already exists, returns its existing e-class `Id`.
        /// OOM-safe: rolls back partial allocations before committing the new e-class.
        pub fn add(self: *Self, enode: Language) Allocator.Error!Id {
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

            const id = try self.unionfind.makeSet(self.allocator);
            errdefer if (!committed) self.unionfind.popLast();

            var eclass = EClass{
                .id = id,
                .data = data,
            };
            // Transfer data ownership to eclass during setup; rollback handles eclass.deinit.
            try eclass.nodes.append(self.allocator, node);
            node_owned = false;

            var eclass_in_map = false;
            errdefer if (!committed and !eclass_in_map) {
                if (comptime lang_mod.hasCustomDeinit(Language)) {
                    for (eclass.nodes.items) |*n| {
                        lang_mod.deinitNode(Language, n, self.allocator);
                    }
                }
                eclass.nodes.deinit(self.allocator);
                // `data` is freed by its own errdefer above.
            };

            try self.classes.put(self.allocator, id, eclass);
            eclass_in_map = true;
            errdefer if (!committed) {
                if (self.classes.fetchSwapRemove(id)) |kv| {
                    var removed = kv.value;
                    if (comptime lang_mod.hasCustomDeinit(Language)) {
                        for (removed.nodes.items) |*n| {
                            lang_mod.deinitNode(Language, n, self.allocator);
                        }
                    }
                    removed.nodes.deinit(self.allocator);
                    removed.parents.deinit(self.allocator);
                    // `data` is freed by its own errdefer above.
                }
            };

            var hc_key = try lang_mod.cloneNode(Language, node, self.allocator);
            var hc_inserted = false;
            errdefer if (!committed) {
                if (hc_inserted) {
                    if (self.hashcons.fetchRemove(hc_key)) |removed| {
                        var k = removed.key;
                        lang_mod.deinitNode(Language, &k, self.allocator);
                    }
                } else {
                    lang_mod.deinitNode(Language, &hc_key, self.allocator);
                }
            };
            try self.hashcons.put(self.allocator, hc_key, id);
            hc_inserted = true;

            // Attach upward parent edges to each unique child e-class.
            const children = self.classes.getPtr(id).?.nodes.items[0].children();
            var pushed_unique: usize = 0;
            errdefer if (!committed) {
                var rolled: usize = 0;
                for (children, 0..) |child_id, idx| {
                    if (isDuplicateChild(children[0..idx], child_id)) continue;
                    if (rolled >= pushed_unique) break;
                    if (self.classes.getPtr(child_id)) |child_class| {
                        if (child_class.parents.pop()) |popped| {
                            var p = popped.node;
                            lang_mod.deinitNode(Language, &p, self.allocator);
                        }
                    }
                    rolled += 1;
                }
            };

            for (children, 0..) |child_id, idx| {
                if (isDuplicateChild(children[0..idx], child_id)) continue;
                var parent_node_copy = try lang_mod.cloneNode(Language, self.classes.getPtr(id).?.nodes.items[0], self.allocator);
                errdefer lang_mod.deinitNode(Language, &parent_node_copy, self.allocator);

                const child_class = self.classes.getPtr(child_id).?;
                try child_class.parents.append(self.allocator, .{
                    .node = parent_node_copy,
                    .class_id = id,
                });
                pushed_unique += 1;
            }

            committed = true;
            self.memo_version += 1;

            try analysis_mod.callModify(Analysis, &self.analysis, self, id);
            return self.findMut(id);
        }

        /// Adds `enode` and immediately unions it into `existing_id`'s e-class.
        /// Ideal for attaching competing lowered macro/kernel implementations
        /// (e.g., `FlashAttention`, `FusedEpilogue`, `CuBLASLt`) alongside an
        /// existing structural subgraph in the same e-class.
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

        /// Inserts an entire `DagExpr` into the e-graph. If `out_root_ids` is non-null,
        /// writes the canonical e-class `Id` for each root in `dag.roots`.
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
            const r1 = self.findMut(id1);
            const r2 = self.findMut(id2);
            if (r1 == r2) return false;

            const winner: Id = if (r1.raw() < r2.raw()) r1 else r2;
            const loser: Id = if (r1.raw() < r2.raw()) r2 else r1;

            const winner_class = self.classes.getPtr(winner).?;
            const loser_class = self.classes.getPtr(loser).?;

            // Pre-reserve all capacities before mutating unionfind/classes for OOM safety.
            const total_nodes = winner_class.nodes.items.len + loser_class.nodes.items.len;
            const swap_nodes = winner_class.nodes.items.len < loser_class.nodes.items.len;
            if (swap_nodes) {
                try loser_class.nodes.ensureTotalCapacity(self.allocator, total_nodes);
            } else {
                try winner_class.nodes.ensureTotalCapacity(self.allocator, total_nodes);
            }

            const total_parents = winner_class.parents.items.len + loser_class.parents.items.len;
            const swap_parents = winner_class.parents.items.len < loser_class.parents.items.len;
            if (swap_parents) {
                try loser_class.parents.ensureTotalCapacity(self.allocator, total_parents);
            } else {
                try winner_class.parents.ensureTotalCapacity(self.allocator, total_parents);
            }

            try self.pending.ensureUnusedCapacity(self.allocator, 1);
            try self.analysis_pending.ensureUnusedCapacity(self.allocator, 1);
            try self.dirty_classes.ensureUnusedCapacity(self.allocator, 1);

            const did_merge = try analysis_mod.callMerge(Analysis, &self.analysis, &winner_class.data, loser_class.data);

            // Infallible commit phase:
            self.unionfind.unionTo(loser, winner);

            if (swap_nodes) {
                std.mem.swap(std.ArrayList(Language), &winner_class.nodes, &loser_class.nodes);
            }
            winner_class.nodes.appendSliceAssumeCapacity(loser_class.nodes.items);
            loser_class.nodes.deinit(self.allocator);

            if (swap_parents) {
                std.mem.swap(std.ArrayList(ParentEdge), &winner_class.parents, &loser_class.parents);
            }
            winner_class.parents.appendSliceAssumeCapacity(loser_class.parents.items);
            loser_class.parents.deinit(self.allocator);

            winner_class.id = winner;
            const removed = self.classes.swapRemove(loser);
            std.debug.assert(removed);

            self.pending.appendAssumeCapacity(winner);
            self.dirty_classes.appendAssumeCapacity(winner);
            if (did_merge.a_changed or did_merge.b_changed) {
                self.analysis_pending.appendAssumeCapacity(winner);
            }

            self.clean = false;
            self.memo_version += 1;
            return true;
        }

        /// Restores e-graph invariants via batched deferred congruence closure,
        /// upward `Analysis` fixpoint propagation, and e-class deduplication.
        /// Returns the number of congruence merges performed.
        pub fn rebuild(self: *Self) Allocator.Error!usize {
            var total_merges: usize = 0;

            var worklist: std.ArrayList(Id) = .empty;
            defer worklist.deinit(self.allocator);

            var repaired_classes: std.ArrayList(Id) = .empty;
            defer repaired_classes.deinit(self.allocator);

            while (self.pending.items.len > 0 or self.analysis_pending.items.len > 0) {
                // Phase 1: Batched congruence closure over pending merged classes.
                if (self.pending.items.len > 0) {
                    worklist.clearRetainingCapacity();
                    try worklist.ensureTotalCapacity(self.allocator, self.pending.items.len);
                    for (self.pending.items) |id| {
                        worklist.appendAssumeCapacity(self.findMut(id));
                    }
                    self.pending.clearRetainingCapacity();

                    std.mem.sort(Id, worklist.items, {}, Id.lessThan);
                    const unique_len = deduplicateSortedIds(worklist.items);

                    for (worklist.items[0..unique_len]) |id| {
                        const canon = self.findMut(id);
                        try repaired_classes.append(self.allocator, canon);
                        total_merges += try self.repair(canon);
                    }
                    continue;
                }

                // Phase 2: Analysis upward propagation + `Analysis.modify` hooks.
                if (self.analysis_pending.items.len > 0) {
                    worklist.clearRetainingCapacity();
                    try worklist.ensureTotalCapacity(self.allocator, self.analysis_pending.items.len);
                    for (self.analysis_pending.items) |id| {
                        worklist.appendAssumeCapacity(self.findMut(id));
                    }
                    self.analysis_pending.clearRetainingCapacity();

                    std.mem.sort(Id, worklist.items, {}, Id.lessThan);
                    const unique_len = deduplicateSortedIds(worklist.items);

                    for (worklist.items[0..unique_len]) |id| {
                        const canon = self.findMut(id);
                        try self.repairAnalysis(canon);
                    }
                }
            }

            // Phase 3a: Remove any intermediate hashcons keys inserted during multi-wave
            // repairs whose children merged in a subsequent wave of the same rebuild.
            if (repaired_classes.items.len > 0) {
                for (repaired_classes.items) |*id| {
                    id.* = self.findMut(id.*);
                }
                std.mem.sort(Id, repaired_classes.items, {}, Id.lessThan);
                const rep_unique = deduplicateSortedIds(repaired_classes.items);

                for (repaired_classes.items[0..rep_unique]) |cid| {
                    const eclass = self.classes.getPtr(cid) orelse continue;
                    for (eclass.parents.items) |*edge| {
                        if (self.hasNonCanonicalChild(&edge.node)) {
                            if (self.hashcons.fetchRemove(edge.node)) |removed| {
                                var old_key = removed.key;
                                lang_mod.deinitNode(Language, &old_key, self.allocator);
                            }
                            self.canonicalizeNode(&edge.node);
                        }
                        edge.class_id = self.findMut(edge.class_id);
                    }
                }
            }

            // Phase 3b: Canonicalize & deduplicate node lists and refresh hashcons values
            // for every class touched during merges/repairs.
            if (self.dirty_classes.items.len > 0) {
                worklist.clearRetainingCapacity();
                try worklist.ensureTotalCapacity(self.allocator, self.dirty_classes.items.len);
                for (self.dirty_classes.items) |id| {
                    worklist.appendAssumeCapacity(self.findMut(id));
                }
                std.mem.sort(Id, worklist.items, {}, Id.lessThan);
                const unique_len = deduplicateSortedIds(worklist.items);

                var dedup: NodeDedupMap = .empty;
                defer dedup.deinit(self.allocator);

                for (worklist.items[0..unique_len]) |cid| {
                    const eclass = self.classes.getPtr(cid) orelse continue;
                    dedup.clearRetainingCapacity();
                    try dedup.ensureTotalCapacity(self.allocator, eclass.nodes.items.len);

                    var write_idx: usize = 0;
                    for (eclass.nodes.items) |*node| {
                        if (self.hasNonCanonicalChild(node)) {
                            if (self.hashcons.fetchRemove(node.*)) |removed| {
                                var old_key = removed.key;
                                lang_mod.deinitNode(Language, &old_key, self.allocator);
                            }
                            self.canonicalizeNode(node);
                        }
                        const gop = dedup.getOrPutAssumeCapacity(node.*);
                        if (!gop.found_existing) {
                            eclass.nodes.items[write_idx] = node.*;
                            write_idx += 1;
                            // Refresh hashcons mapping to the final canonical class ID.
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
                }
                self.dirty_classes.clearRetainingCapacity();
            }

            self.clean = true;
            return total_merges;
        }

        fn repair(self: *Self, eclass_id: Id) Allocator.Error!usize {
            var merges: usize = 0;

            const class_ptr = self.classes.getPtr(eclass_id) orelse return 0;
            var old_parents = class_ptr.parents;
            class_ptr.parents = .empty;

            var consumed: usize = 0;
            errdefer {
                if (comptime lang_mod.hasCustomDeinit(Language)) {
                    for (old_parents.items[consumed..]) |*edge| {
                        lang_mod.deinitNode(Language, &edge.node, self.allocator);
                    }
                }
                old_parents.deinit(self.allocator);
            }

            var new_parents: ParentDedupMap = .empty;
            errdefer {
                if (comptime lang_mod.hasCustomDeinit(Language)) {
                    for (new_parents.keys()) |*k| {
                        lang_mod.deinitNode(Language, k, self.allocator);
                    }
                }
                new_parents.deinit(self.allocator);
            }

            for (old_parents.items) |*edge| {
                consumed += 1;
                var p_node = edge.node;
                var p_node_owned = true;
                errdefer if (p_node_owned) lang_mod.deinitNode(Language, &p_node, self.allocator);

                if (self.hashcons.fetchRemove(p_node)) |removed| {
                    var old_key = removed.key;
                    lang_mod.deinitNode(Language, &old_key, self.allocator);
                }

                self.canonicalizeNode(&p_node);
                var p_class = self.findMut(edge.class_id);
                try self.dirty_classes.append(self.allocator, p_class);

                const gop = try new_parents.getOrPut(self.allocator, p_node);
                if (gop.found_existing) {
                    const prev_class = self.findMut(gop.value_ptr.*);
                    if (try self.union_(p_class, prev_class)) {
                        merges += 1;
                    }
                    p_class = self.findMut(p_class);
                    gop.value_ptr.* = p_class;

                    // Update hashcons entry to the merged canonical class.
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
                    p_node_owned = false; // owned by `new_parents` key
                    gop.value_ptr.* = p_class;

                    if (self.hashcons.get(p_node)) |hc_existing| {
                        const hc_canon = self.findMut(hc_existing);
                        if (try self.union_(p_class, hc_canon)) {
                            merges += 1;
                        }
                        p_class = self.findMut(p_class);
                        gop.value_ptr.* = p_class;
                        if (self.hashcons.getPtr(p_node)) |hc_val| {
                            hc_val.* = p_class;
                        }
                    } else {
                        var hc_key = try lang_mod.cloneNode(Language, p_node, self.allocator);
                        errdefer lang_mod.deinitNode(Language, &hc_key, self.allocator);
                        try self.hashcons.put(self.allocator, hc_key, p_class);
                    }
                }
            }

            old_parents.deinit(self.allocator);
            old_parents = .empty;
            consumed = 0;

            const final_canon = self.findMut(eclass_id);
            const target_class = self.classes.getPtr(final_canon).?;
            try target_class.parents.ensureUnusedCapacity(self.allocator, new_parents.count());

            const np_keys = new_parents.keys();
            const np_vals = new_parents.values();
            for (np_keys, np_vals) |k, v| {
                target_class.parents.appendAssumeCapacity(.{
                    .node = k,
                    .class_id = self.findMut(v),
                });
            }
            // Ownership of all keys moved into `target_class.parents`; free map storage only.
            new_parents.deinit(self.allocator);

            return merges;
        }

        fn repairAnalysis(self: *Self, eclass_id: Id) Allocator.Error!void {
            try analysis_mod.callModify(Analysis, &self.analysis, self, eclass_id);

            const canon = self.findMut(eclass_id);
            const eclass = self.classes.getPtr(canon) orelse return;
            const parent_count = eclass.parents.items.len;

            var i: usize = 0;
            while (i < parent_count) : (i += 1) {
                const cur_class = self.classes.getPtr(self.findMut(canon)) orelse break;
                if (i >= cur_class.parents.items.len) break;
                const edge = cur_class.parents.items[i];
                const p_id = self.findMut(edge.class_id);

                var tmp_node = try lang_mod.cloneNode(Language, edge.node, self.allocator);
                defer lang_mod.deinitNode(Language, &tmp_node, self.allocator);
                self.canonicalizeNode(&tmp_node);

                const new_data = try analysis_mod.callMake(Analysis, &self.analysis, self, &tmp_node);
                const p_class = self.classes.getPtr(p_id) orelse continue;
                const did_merge = try analysis_mod.callMerge(Analysis, &self.analysis, &p_class.data, new_data);
                if (did_merge.a_changed) {
                    try self.analysis_pending.append(self.allocator, p_id);
                }
            }
        }

        /// Verifies all e-graph invariants on a clean (`rebuild()`-ed) e-graph.
        /// Intended for tests and debug validation.
        pub fn checkInvariants(self: *const Self) !void {
            if (!self.clean) return error.EGraphNotClean;
            if (self.pending.items.len != 0) return error.PendingNotEmpty;
            if (self.analysis_pending.items.len != 0) return error.AnalysisPendingNotEmpty;

            var total_nodes: usize = 0;
            var seen: NodeDedupMap = .empty;
            defer seen.deinit(self.allocator);

            for (self.classes.keys(), self.classes.values()) |cid, eclass| {
                if (self.find(cid) != cid) return error.NonCanonicalClassKey;
                if (eclass.id != cid) return error.MismatchedClassId;

                seen.clearRetainingCapacity();
                for (eclass.nodes.items) |node| {
                    for (node.children()) |c| {
                        if (self.find(c) != c) return error.NonCanonicalChild;
                        if (!self.classes.contains(c)) return error.DanglingChildClass;
                    }
                    const gop = try seen.getOrPut(self.allocator, node);
                    if (gop.found_existing) return error.DuplicateNodeInClass;

                    const hc_id = self.hashcons.get(node) orelse return error.MissingHashconsEntry;
                    if (self.find(hc_id) != cid) return error.MismatchedHashconsClass;
                    total_nodes += 1;
                }

                for (eclass.parents.items) |edge| {
                    var copy = try lang_mod.cloneNode(Language, edge.node, self.allocator);
                    defer lang_mod.deinitNode(Language, &copy, self.allocator);
                    for (copy.childrenMut()) |*c| {
                        c.* = self.find(c.*);
                    }
                    const hc_id = self.hashcons.get(copy) orelse return error.DanglingParentEdge;
                    if (self.find(hc_id) != self.find(edge.class_id)) return error.MismatchedParentEdge;
                }
            }

            if (self.hashcons.count() != total_nodes) return error.HashconsCountMismatch;
        }
    };
}

fn isDuplicateChild(prev: []const Id, id: Id) bool {
    for (prev) |p| {
        if (p == id) return true;
    }
    return false;
}

fn deduplicateSortedIds(ids: []Id) usize {
    if (ids.len == 0) return 0;
    var write: usize = 1;
    for (ids[1..]) |id| {
        if (id != ids[write - 1]) {
            ids[write] = id;
            write += 1;
        }
    }
    return write;
}
