const std = @import("std");
const Allocator = std.mem.Allocator;
const id_mod = @import("id.zig");
const lang_mod = @import("language.zig");
const analysis_mod = @import("analysis.zig");
const explain_mod = @import("explain.zig");
const proof_cert_mod = @import("proof_cert.zig");
const parallel_mod = @import("parallel.zig");
const hashcons_mod = @import("hashcons.zig");
const DeltaNodeTracker = @import("semi_naive.zig").DeltaNodeTracker;

pub const Id = id_mod.Id;
pub const UnionFind = id_mod.UnionFind;
pub const DidMerge = analysis_mod.DidMerge;
pub const NoAnalysis = analysis_mod.NoAnalysis;
pub const Justification = explain_mod.Justification;
pub const Explanation = explain_mod.Explanation;
pub const ExplanationForest = explain_mod.ExplanationForest;

const invalid_slot: u32 = std.math.maxInt(u32);
const invalid_edge: u32 = std.math.maxInt(u32);

/// Generic E-Graph supporting single-probe flat Swiss-tag hashconsing, dense O(1)
/// class indexing, zero-malloc singleton node slab, ultra-compact 8-byte pooled
/// parent handles (HEAD-inserted for zero random writes on `add()`), deferred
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

    const slab_shift: u6 = 9;
    const slab_chunk_len: usize = @as(usize, 1) << slab_shift; // 512
    const slab_mask: usize = slab_chunk_len - 1;

    return struct {
        const Self = @This();

        pub const Lang = Language;
        pub const AnalysisType = Analysis;
        pub const Data = Analysis.Data;

        pub const ParentEdge = struct {
            node: Language,
            class_id: Id,
        };

        /// Ultra-compact 8-byte parent pool entry storing only the originating
        /// node/class `Id` (indexed directly into `node_slabs` in O(1)!) instead
        /// of duplicating the entire `Language` struct inline.
        const ParentPoolNode = struct {
            parent_id: Id,
            next: u32,
        };

        /// Hybrid slab/heap node list exposing `.items: []Language` identically to
        /// `std.ArrayList(Language)`. Singleton e-classes point directly into
        /// `EGraph`'s bump-allocated slab (`capacity == 0`, zero heap allocations
        /// per class) and seamlessly promote to heap backing upon `union_`.
        pub const NodeList = struct {
            items: []Language = &.{},
            capacity: u32 = 0,

            pub inline fn isHeap(self: NodeList) bool {
                return self.capacity > 0;
            }

            pub fn ensureTotalCapacity(self: *NodeList, allocator: Allocator, new_cap: usize) Allocator.Error!void {
                if (@as(usize, self.capacity) >= new_cap) return;
                const grown = @max(new_cap, @max(@as(usize, self.capacity) * 2, 4));
                if (self.capacity > 0) {
                    const old_slice = self.items.ptr[0..self.capacity];
                    const new_mem = try allocator.realloc(old_slice, grown);
                    self.items = new_mem[0..self.items.len];
                    self.capacity = @intCast(grown);
                } else {
                    const new_mem = try allocator.alloc(Language, grown);
                    if (self.items.len > 0) {
                        @memcpy(new_mem[0..self.items.len], self.items);
                    }
                    self.items = new_mem[0..self.items.len];
                    self.capacity = @intCast(grown);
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
            nodes: NodeList = .{},
            id: Id,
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
        has_unions: bool = false,

        // Dense O(1) e-class table: `class_slots[id.index()]` -> slot in `class_ids`/`class_values`.
        class_ids: std.ArrayList(Id) = .empty,
        class_values: std.ArrayList(EClass) = .empty,
        class_slots: std.ArrayList(u32) = .empty,
        total_nodes: usize = 0,

        // Dense chunked slab indexed 1-to-1 by `id.index()` (`node_slabs[idx >> 9][idx & 511]`):
        // holds the canonicalized origin e-node for every created `Id` with zero pointer invalidation!
        // For POD languages, singleton `EClass.nodes` points directly into this slab (0 extra copies!).
        node_slabs: std.ArrayList([]Language) = .empty,
        slab_len: usize = 0,

        // Ultra-compact 8-byte pooled linked list of parent `Id`s (HEAD-inserted on `add()`, O(1) spliced on `union_`).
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
        scratch_analysis_parents: std.ArrayList(Id) = .empty,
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
        delta_nodes: DeltaNodeTracker = .empty,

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
                for (self.hashcons.meta[0..self.hashcons.cap], 0..) |m, idx| {
                    if (m >= 0x80) {
                        lang_mod.deinitNode(Language, &self.hashcons.keys[idx], self.allocator);
                    }
                }
                for (0..self.slab_len) |idx| {
                    lang_mod.deinitNode(Language, &self.node_slabs.items[idx >> slab_shift][idx & slab_mask], self.allocator);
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
            self.delta_nodes.deinit(self.allocator);

            if (self.explanations) |ex| {
                ex.deinit(self.allocator);
                self.allocator.destroy(ex);
            }

            self.* = undefined;
        }

        inline fn originNodePtr(self: *Self, id: Id) *Language {
            const idx = id.index();
            return &self.node_slabs.items[idx >> slab_shift][idx & slab_mask];
        }

        /// Returns a const pointer to the canonicalized origin e-node for `id`.
        pub inline fn originNodeConstPtr(self: *const Self, id: Id) *const Language {
            const idx = id.index();
            return &self.node_slabs.items[idx >> slab_shift][idx & slab_mask];
        }

        inline fn ensureSlabSlot(self: *Self) Allocator.Error!*Language {
            const idx = self.slab_len;
            const chunk_idx = idx >> slab_shift;
            if (chunk_idx >= self.node_slabs.items.len) {
                try self.allocNewSlabChunk();
            }
            return &self.node_slabs.items[chunk_idx][idx & slab_mask];
        }

        noinline fn allocNewSlabChunk(self: *Self) Allocator.Error!void {
            try self.node_slabs.ensureUnusedCapacity(self.allocator, 1);
            const chunk = try self.allocator.alloc(Language, slab_chunk_len);
            self.node_slabs.appendAssumeCapacity(chunk);
        }

        inline fn allocParentPoolSlot(self: *Self, parent_id: Id, next: u32) Allocator.Error!u32 {
            if (self.parent_free_head != invalid_edge) {
                const idx = self.parent_free_head;
                self.parent_free_head = self.parent_pool.items[idx].next;
                self.parent_pool.items[idx] = .{ .parent_id = parent_id, .next = next };
                return idx;
            }
            const idx: u32 = @intCast(self.parent_pool.items.len);
            try self.parent_pool.append(self.allocator, .{ .parent_id = parent_id, .next = next });
            return idx;
        }

        inline fn freeParentPoolSlot(self: *Self, idx: u32) void {
            self.parent_pool.items[idx].next = self.parent_free_head;
            self.parent_free_head = idx;
        }

        fn pushParentId(self: *Self, child_class: *EClass, parent_id: Id) Allocator.Error!void {
            const old_head = child_class.parent_head;
            const idx = try self.allocParentPoolSlot(parent_id, old_head);
            child_class.parent_head = idx;
            if (old_head == invalid_edge) {
                child_class.parent_tail = idx;
            }
        }

        /// Iterates parent edge handles referencing `eclass` (for extractors & semi-naive delta).
        pub inline fn parentHead(self: *const Self, eclass: *const EClass) u32 {
            _ = self;
            return eclass.parent_head;
        }

        /// Fast 4-byte read of parent class `Id` at pool index `idx` (avoids loading `Language`).
        pub inline fn parentClassIdAt(self: *const Self, idx: u32) Id {
            return self.parent_pool.items[idx].parent_id;
        }

        pub inline fn parentEdgeAt(self: *const Self, idx: u32) ParentEdge {
            const pid = self.parent_pool.items[idx].parent_id;
            return .{
                .node = self.originNodeConstPtr(pid).*,
                .class_id = pid,
            };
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

        /// Produces an equational proof chain explaining why `a == b` via LCA in the proof forest.
        pub fn explainEquivalence(
            self: *const Self,
            allocator: Allocator,
            a: Id,
            b: Id,
        ) (Allocator.Error || error{ ExplanationsDisabled, NotEquivalent })!Explanation {
            const ex = self.explanations orelse return error.ExplanationsDisabled;
            return ex.explain(allocator, a, b);
        }

        /// Produces a provably shortest (minimum-step) equational proof chain
        /// explaining why `a == b` using BFS shortcut compression across all
        /// recorded rewrite and congruence justifications.
        pub fn explainShortestEquivalence(
            self: *const Self,
            allocator: Allocator,
            a: Id,
            b: Id,
        ) (Allocator.Error || error{ ExplanationsDisabled, NotEquivalent })!Explanation {
            const ex = self.explanations orelse return error.ExplanationsDisabled;
            return ex.explainShortest(allocator, a, b);
        }

        /// Builds a congruence-compressed DAG proof certificate (`EGPRF01`) proving
        /// `a == b` that can be independently audited by `proof_verifier.verifyCert`.
        pub fn buildDagProofCert(
            self: *const Self,
            allocator: Allocator,
            a: Id,
            b: Id,
        ) proof_cert_mod.CertError!proof_cert_mod.DagProofCert {
            const ex = self.explanations orelse return error.ExplanationsDisabled;
            return proof_cert_mod.buildDagProofCert(
                Language,
                proof_cert_mod.encodeGenericLanguage(Language),
                allocator,
                ex,
                a,
                b,
            );
        }

        /// Produces a compressed shortest-proof `ProofCertificate` connecting `a == b`
        /// and self-audits every step against the `ExplanationForest`!
        pub fn certifyEquivalence(
            self: *const Self,
            allocator: Allocator,
            a: Id,
            b: Id,
        ) (Allocator.Error || explain_mod.ProofError || error{NotEquivalent})!explain_mod.ProofCertificate {
            var expl = try self.explainShortestEquivalence(allocator, a, b);
            errdefer expl.deinit(allocator);
            var cert = explain_mod.ProofCertificate{
                .explanation = expl,
                .verified = false,
            };
            try self.verifyProofCertificate(allocator, &cert);
            cert.verified = true;
            return cert;
        }

        /// Independently audits a `ProofCertificate` against both `self`'s union-find
        /// equivalence classes and recorded `ExplanationForest` justification edges!
        pub fn verifyProofCertificate(
            self: *const Self,
            allocator: Allocator,
            cert: *const explain_mod.ProofCertificate,
        ) (Allocator.Error || explain_mod.ProofError)!void {
            const ex = self.explanations orelse return error.ExplanationsDisabled;
            if (cert.explanation.start.index() >= self.slab_len or cert.explanation.end.index() >= self.slab_len) {
                return error.InvalidProofStep;
            }
            if (self.find(cert.explanation.start) != self.find(cert.explanation.end)) {
                return error.EndpointsNotEquivalent;
            }
            try ex.verifyExplanation(allocator, &cert.explanation);
        }

        /// Reactive Incremental Re-Saturation (`addAndReSaturate`):
        /// Appends `new_nodes` into an already-saturated `EGraph`, records ONLY the newly
        /// created/modified e-classes in G6's `DeltaNodeTracker` at a fresh delta epoch, and
        /// runs semi-naive delta re-saturation touching ONLY the O(delta) neighborhood!
        pub fn addAndReSaturate(
            self: *Self,
            new_nodes: []const Language,
            rules: []const @import("pattern.zig").Rewrite(Language, Analysis),
            config: @import("runner.zig").RunnerConfig,
        ) Allocator.Error!struct {
            ids: []Id,
            report: @import("runner.zig").RunReport,

            pub fn deinit(r: *@This(), allocator: Allocator) void {
                allocator.free(r.ids);
                r.report.deinit(allocator);
            }
        } {
            const RunnerT = @import("runner.zig").Runner(Language, Analysis);
            if (!self.clean) _ = try self.rebuild();
            try self.ensureOpIndex();
            if (!self.epoch_tracking) {
                try self.beginEpochTracking();
            }
            try self.advanceEpoch();
            const delta_ep = self.current_epoch;

            const ids = try self.allocator.alloc(Id, new_nodes.len);
            errdefer self.allocator.free(ids);
            for (new_nodes, 0..) |node, i| {
                ids[i] = try self.add(node);
            }

            var cfg = config;
            cfg.semi_naive = true;
            const runner = RunnerT.init(cfg);
            const report = try runner.runIncremental(self, rules, delta_ep);
            return .{ .ids = ids, .report = report };
        }

        /// Reactive Incremental Re-Saturation for a `RecExpr` tree!
        /// Inserts `expr` into an already-saturated `EGraph` and runs O(delta) re-saturation.
        pub fn addExprAndReSaturate(
            self: *Self,
            expr: *const lang_mod.RecExpr(Language),
            rules: []const @import("pattern.zig").Rewrite(Language, Analysis),
            config: @import("runner.zig").RunnerConfig,
        ) Allocator.Error!struct {
            root: Id,
            report: @import("runner.zig").RunReport,

            pub fn deinit(r: *@This(), allocator: Allocator) void {
                r.report.deinit(allocator);
            }
        } {
            const RunnerT = @import("runner.zig").Runner(Language, Analysis);
            if (!self.clean) _ = try self.rebuild();
            try self.ensureOpIndex();
            if (!self.epoch_tracking) {
                try self.beginEpochTracking();
            }
            try self.advanceEpoch();
            const delta_ep = self.current_epoch;

            const root = try self.addExpr(expr);

            var cfg = config;
            cfg.semi_naive = true;
            const runner = RunnerT.init(cfg);
            const report = try runner.runIncremental(self, rules, delta_ep);
            return .{ .root = root, .report = report };
        }

        /// Returns the canonical representative `Id` for `id` (non-mutating).
        pub inline fn find(self: *const Self, id: Id) Id {
            if (!self.has_unions) return id;
            return self.unionfind.find(id);
        }

        /// Returns the canonical representative `Id` for `id` with single-pass path halving.
        pub inline fn findMut(self: *Self, id: Id) Id {
            if (!self.has_unions) return id;
            return self.unionfind.findMut(id);
        }

        /// Number of currently live canonical e-classes.
        pub inline fn classCount(self: *const Self) usize {
            return self.class_ids.items.len;
        }

        /// Subsumes e-nodes selected by the caller's keep mask from `class_values[slot]`.
        /// Retains memo/origin entries for Id stability and deduplication; matched live
        /// node lists no longer include the removed alternatives. The caller is responsible
        /// for preserving extraction witnesses. At least one node must remain in the class.
        pub fn subsumeClassNodes(self: *Self, slot: usize, keep_mask: []const bool) usize {
            var cls = &self.class_values.items[slot];
            if (!cls.nodes.isHeap() or cls.nodes.items.len <= 1) return 0;
            std.debug.assert(keep_mask.len == cls.nodes.items.len);

            var kept_count: usize = 0;
            for (keep_mask) |k| {
                if (k) kept_count += 1;
            }
            if (kept_count == 0 or kept_count == cls.nodes.items.len) return 0;

            var write_idx: usize = 0;
            var dropped: usize = 0;
            for (cls.nodes.items, 0..) |*node, i| {
                if (keep_mask[i]) {
                    if (write_idx != i) cls.nodes.items[write_idx] = node.*;
                    write_idx += 1;
                } else {
                    lang_mod.deinitNode(Language, node, self.allocator);
                    dropped += 1;
                }
            }
            cls.nodes.shrinkRetainingCapacity(write_idx);
            self.total_nodes -= dropped;
            if (dropped > 0) {
                self.op_index_dirty = true;
                self.memo_version += 1;
            }
            return dropped;
        }

        /// Shrinks a live class's heap node buffer in place when supported by the
        /// allocator. Does not renumber Ids or discard memo/origin records.
        /// Returns the number of bytes reclaimed (zero when resize is unsupported).
        pub fn compactClassNodes(self: *Self, slot: usize) usize {
            const nodes = &self.class_values.items[slot].nodes;
            if (!nodes.isHeap() or nodes.capacity <= nodes.items.len) return 0;
            const old_cap = nodes.capacity;
            if (!self.allocator.resize(nodes.items.ptr[0..old_cap], nodes.items.len)) return 0;
            nodes.capacity = @intCast(nodes.items.len);
            return (old_cap - nodes.items.len) * @sizeOf(Language);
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
            if (!self.has_unions) {
                if (idx >= self.class_values.items.len) return null;
                return &self.class_values.items[idx];
            }
            if (idx >= self.class_slots.items.len) return null;
            const slot = self.class_slots.items[idx];
            if (slot == invalid_slot) return null;
            return &self.class_values.items[slot];
        }

        inline fn getClassConstPtrCanonical(self: *const Self, canon: Id) ?*const EClass {
            const idx = canon.index();
            if (!self.has_unions) {
                if (idx >= self.class_values.items.len) return null;
                return &self.class_values.items[idx];
            }
            if (idx >= self.class_slots.items.len) return null;
            const slot = self.class_slots.items[idx];
            if (slot == invalid_slot) return null;
            return &self.class_values.items[slot];
        }

        /// Returns the dense slot index `0..classCount()` for a canonical class `Id`, or `null`.
        pub inline fn classSlot(self: *const Self, id: Id) ?usize {
            if (!self.has_unions) {
                const idx = id.index();
                return if (idx < self.class_values.items.len) idx else null;
            }
            const canon = self.find(id);
            const idx = canon.index();
            if (idx >= self.class_slots.items.len) return null;
            const slot = self.class_slots.items[idx];
            return if (slot == invalid_slot) null else @as(usize, slot);
        }

        /// Returns a const pointer to the canonical `EClass` containing `id` in O(1) (no hashing).
        pub inline fn getClass(self: *const Self, id: Id) *const EClass {
            if (!self.has_unions) {
                return &self.class_values.items[id.index()];
            }
            const canon = self.find(id);
            const slot = self.class_slots.items[canon.index()];
            std.debug.assert(slot != invalid_slot);
            return &self.class_values.items[slot];
        }

        /// Returns a mutable pointer to the canonical `EClass` containing `id` in O(1) (no hashing).
        pub inline fn getClassMut(self: *Self, id: Id) *EClass {
            if (!self.has_unions) {
                return &self.class_values.items[id.index()];
            }
            const canon = self.findMut(id);
            const slot = self.class_slots.items[canon.index()];
            std.debug.assert(slot != invalid_slot);
            return &self.class_values.items[slot];
        }

        /// Materializes `unionfind.parents` and `class_slots` lazily on the first `union_()`.
        noinline fn materializeUnionArrays(self: *Self) Allocator.Error!void {
            const n = self.slab_len;
            try self.unionfind.parents.ensureTotalCapacity(self.allocator, n);
            try self.class_slots.ensureTotalCapacity(self.allocator, n);
            self.unionfind.parents.items.len = n;
            self.class_slots.items.len = n;
            for (0..n) |i| {
                self.unionfind.parents.items[i] = Id.fromIndex(i);
                self.class_slots.items[i] = @intCast(i);
            }
            self.has_unions = true;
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

        /// Direct zero-realloc-churn bulk restore used by `snapshot.loadSnapshot`.
        /// Preserves every `Id` (`0..canon_roots.len`), exact `UnionFind` canonical roots,
        /// `FlatHashcons`, `parent_pool`, and `Analysis` fixpoint with 100% OOM safety.
        pub fn restoreFromSnapshot(
            self: *Self,
            canon_roots: []const Id,
            origin_nodes: []const Language,
            num_classes: usize,
            has_unions: bool,
        ) Allocator.Error!void {
            const num_ids = canon_roots.len;
            std.debug.assert(num_ids == origin_nodes.len and num_ids > 0);

            // 1. Pre-allocate exact number of slab chunks and copy origin nodes (OOM-safe slab_len).
            const chunk_len: usize = @as(usize, 1) << slab_shift;
            const n_chunks = (num_ids + chunk_len - 1) >> slab_shift;
            try self.node_slabs.ensureTotalCapacity(self.allocator, n_chunks);
            for (0..n_chunks) |_| {
                const chunk = try self.allocator.alloc(Language, chunk_len);
                self.node_slabs.appendAssumeCapacity(chunk);
            }
            for (0..num_ids) |i| {
                const cloned = try lang_mod.cloneNode(Language, origin_nodes[i], self.allocator);
                self.node_slabs.items[i >> slab_shift][i & slab_mask] = cloned;
                self.slab_len = i + 1;
            }

            // 2. Pre-size UnionFind & class_slots (zero reallocs!).
            if (has_unions) {
                try self.unionfind.parents.ensureTotalCapacity(self.allocator, num_ids);
                try self.class_slots.ensureTotalCapacity(self.allocator, num_ids);
                self.unionfind.parents.items.len = num_ids;
                self.class_slots.items.len = num_ids;
                @memcpy(self.unionfind.parents.items, canon_roots);
                @memset(self.class_slots.items, invalid_slot);
                self.has_unions = true;
            }

            // 3. Pre-size dense class arrays & create each canonical EClass in ascending root order.
            //    Because `r` is the minimum Id in its class, `origin_nodes[r]` has all canonical
            //    children strictly `< r`, so `Analysis.make` is always well-defined in 1 pass!
            try self.class_ids.ensureTotalCapacity(self.allocator, num_classes);
            try self.class_values.ensureTotalCapacity(self.allocator, num_classes);

            for (0..num_ids) |i| {
                if (canon_roots[i].index() != i) continue;
                const rid = Id.fromIndex(i);
                const slot: u32 = @intCast(self.class_ids.items.len);
                const slab_ptr = self.originNodePtr(rid);

                var data = try analysis_mod.callMake(Analysis, &self.analysis, self, slab_ptr);
                errdefer analysis_mod.callDeinitData(Analysis, &self.analysis, &data, self.allocator);

                var nl: NodeList = undefined;
                if (comptime lang_mod.hasCustomDeinit(Language)) {
                    var ncopy = try lang_mod.cloneNode(Language, slab_ptr.*, self.allocator);
                    errdefer lang_mod.deinitNode(Language, &ncopy, self.allocator);
                    nl = .{};
                    try nl.ensureTotalCapacity(self.allocator, 1);
                    nl.appendSliceAssumeCapacity(&.{ncopy});
                } else {
                    nl = .{
                        .items = @as([*]Language, @ptrCast(slab_ptr))[0..1],
                        .capacity = 0,
                    };
                }

                self.class_ids.appendAssumeCapacity(rid);
                self.class_values.appendAssumeCapacity(.{
                    .id = rid,
                    .nodes = nl,
                    .data = data,
                });
                if (has_unions) self.class_slots.items[i] = slot;
                self.total_nodes += 1;
            }

            // 4. Populate hashcons for root origin nodes, then attach non-root deduplicated nodes!
            for (0..num_ids) |i| {
                const pid = Id.fromIndex(i);
                const cid = canon_roots[i];
                const slab_ptr = self.originNodePtr(pid);
                const slot: usize = if (has_unions) self.class_slots.items[cid.index()] else cid.index();
                const eclass = &self.class_values.items[slot];

                if (cid.index() == i) {
                    if (self.hashcons.getPtr(slab_ptr.*)) |hv| {
                        hv.* = cid;
                    } else {
                        var hk = try lang_mod.cloneNode(Language, slab_ptr.*, self.allocator);
                        errdefer lang_mod.deinitNode(Language, &hk, self.allocator);
                        try self.hashcons.put(self.allocator, hk, cid);
                    }
                    try self.linkParentEdgesForRestore(pid, slab_ptr);
                    continue;
                }

                // Non-root origin node: deduplicate against existing nodes in `eclass` via hashcons!
                if (self.hashcons.get(slab_ptr.*)) |existing_cid| {
                    if (existing_cid == cid) continue;
                }

                var dup = false;
                for (eclass.nodes.items) |existing| {
                    if (lang_mod.eqlNode(Language, existing, slab_ptr.*)) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;

                var ncopy = try lang_mod.cloneNode(Language, slab_ptr.*, self.allocator);
                errdefer lang_mod.deinitNode(Language, &ncopy, self.allocator);
                try eclass.nodes.ensureTotalCapacity(self.allocator, eclass.nodes.items.len + 1);
                eclass.nodes.appendSliceAssumeCapacity(&.{ncopy});
                self.total_nodes += 1;

                if (self.hashcons.getPtr(slab_ptr.*)) |hv| {
                    hv.* = cid;
                } else {
                    var hk = try lang_mod.cloneNode(Language, slab_ptr.*, self.allocator);
                    errdefer lang_mod.deinitNode(Language, &hk, self.allocator);
                    try self.hashcons.put(self.allocator, hk, cid);
                }
                try self.linkParentEdgesForRestore(pid, slab_ptr);

                if (Analysis.Data != void) {
                    const ndata = try analysis_mod.callMake(Analysis, &self.analysis, self, slab_ptr);
                    const dm = try analysis_mod.callMerge(Analysis, &self.analysis, &eclass.data, ndata);
                    if (dm.a_changed or dm.b_changed) {
                        try self.analysis_pending.append(self.allocator, cid);
                    }
                }
            }

            // 5. Propagate any pending Analysis fixpoint updates and confirm clean state.
            if (self.analysis_pending.items.len > 0) {
                _ = try self.rebuild();
            }
            self.clean = true;
        }

        fn linkParentEdgesForRestore(self: *Self, pid: Id, node_ptr: *const Language) Allocator.Error!void {
            const chs = node_ptr.children();
            for (chs, 0..) |ch, idx| {
                var dup_ch = false;
                for (chs[0..idx]) |prev| {
                    if (prev == ch) {
                        dup_ch = true;
                        break;
                    }
                }
                if (dup_ch) continue;
                const ch_slot: usize = if (self.has_unions) self.class_slots.items[ch.index()] else ch.index();
                const child_class = &self.class_values.items[ch_slot];
                const old_head = child_class.parent_head;
                const p_idx: u32 = @intCast(self.parent_pool.items.len);
                try self.parent_pool.append(self.allocator, .{ .parent_id = pid, .next = old_head });
                child_class.parent_head = p_idx;
                if (old_head == invalid_edge) child_class.parent_tail = p_idx;
            }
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
            self.delta_nodes.reset();
            try self.epoch_starts.append(self.allocator, 0);
        }

        /// Advances the semi-naive delta epoch boundary (called between Runner iterations).
        pub fn advanceEpoch(self: *Self) Allocator.Error!void {
            if (!self.epoch_tracking) return;
            self.current_epoch += 1;
            try self.epoch_starts.append(self.allocator, self.modified_log.items.len);
            try self.delta_nodes.sealEpoch(self.allocator);
        }

        /// Returns all class IDs modified at or after `since_epoch`.
        pub inline fn modifiedSinceEpoch(self: *const Self, since_epoch: u64) []const Id {
            if (!self.epoch_tracking or since_epoch >= self.epoch_starts.items.len) return &.{};
            const start = self.epoch_starts.items[@intCast(since_epoch)];
            return self.modified_log.items[start..];
        }

        inline fn hasNonCanonicalChild(self: *Self, node: *const Language) bool {
            if (!self.has_unions) return false;
            for (node.children()) |c| {
                if (self.unionfind.findMut(c) != c) return true;
            }
            return false;
        }

        /// Canonicalizes all child `Id`s of `node` in-place.
        pub inline fn canonicalizeNode(self: *Self, node: *Language) void {
            if (!self.has_unions) return;
            for (node.childrenMut()) |*c| {
                c.* = self.unionfind.findMut(c.*);
            }
        }

        /// Looks up an e-node in the hashcons without mutating the e-graph.
        /// Returns its canonical e-class `Id` if present.
        pub fn lookup(self: *const Self, enode: Language) Allocator.Error!?Id {
            if (comptime !lang_mod.hasCustomDeinit(Language)) {
                var copy = enode;
                if (self.has_unions) {
                    for (copy.childrenMut()) |*c| {
                        c.* = self.unionfind.find(c.*);
                    }
                }
                if (self.hashcons.get(copy)) |existing| {
                    return self.find(existing);
                }
                return null;
            } else {
                var copy = try lang_mod.cloneNode(Language, enode, self.allocator);
                defer lang_mod.deinitNode(Language, &copy, self.allocator);
                if (self.has_unions) {
                    for (copy.childrenMut()) |*c| {
                        c.* = self.unionfind.find(c.*);
                    }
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
        /// Cold capacity-reservation helper called only when one of the flat buffers needs growth.
        noinline fn reserveAddBuffers(self: *Self, unique_children_count: usize) Allocator.Error!bool {
            try self.class_ids.ensureUnusedCapacity(self.allocator, 1);
            try self.class_values.ensureUnusedCapacity(self.allocator, 1);
            if (self.has_unions) {
                try self.class_slots.ensureUnusedCapacity(self.allocator, 1);
                try self.unionfind.parents.ensureUnusedCapacity(self.allocator, 1);
            }
            if (unique_children_count > 0) {
                try self.parent_pool.ensureUnusedCapacity(self.allocator, unique_children_count);
            }
            if ((self.slab_len >> slab_shift) >= self.node_slabs.items.len) {
                try self.allocNewSlabChunk();
            }
            return self.hashcons.ensureSpace(self.allocator);
        }

        noinline fn addMissPod(
            self: *Self,
            enode: Language,
            node: Language,
            pr: HashconsMap.ProbeResult,
        ) Allocator.Error!Id {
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

            const need_grow = self.class_ids.items.len == self.class_ids.capacity or
                self.class_values.items.len == self.class_values.capacity or
                (self.has_unions and (self.class_slots.items.len == self.class_slots.capacity or
                    self.unionfind.parents.items.len == self.unionfind.parents.capacity)) or
                self.parent_pool.items.len + unique_children_count > self.parent_pool.capacity or
                (self.slab_len >> slab_shift) >= self.node_slabs.items.len or
                self.hashcons.needsGrow();

            const grew_hc: bool = if (need_grow)
                try self.reserveAddBuffers(unique_children_count)
            else
                false;

            if (self.epoch_tracking) {
                try self.modified_log.ensureUnusedCapacity(self.allocator, 1);
                try self.delta_nodes.ensureUnusedCapacity(self.allocator, 1);
            }

            const slab_idx = self.slab_len;
            const id = Id.fromIndex(slab_idx);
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
            const slab_slot = &self.node_slabs.items[slab_idx >> slab_shift][slab_idx & slab_mask];
            slab_slot.* = node;
            self.slab_len = slab_idx + 1;

            if (grew_hc) {
                self.hashcons.putAssumeCapacity(node, id);
            } else {
                self.hashcons.insertAtSlot(pr.slot, pr.fp, node, id);
            }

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
            if (self.has_unions) {
                self.unionfind.parents.appendAssumeCapacity(id);
                self.class_slots.appendAssumeCapacity(slot);
            }

            // HEAD-insert ultra-compact 8-byte parent handles (sequential L1 write, 0 random tail misses!).
            const children = slab_slot.children();
            if (self.parent_free_head == invalid_edge) {
                if (children.len == 2) {
                    const c0 = children[0];
                    const c1 = children[1];
                    const s0: usize = if (!self.has_unions) c0.index() else self.class_slots.items[c0.index()];
                    const cc0 = &self.class_values.items[s0];
                    const h0 = cc0.parent_head;
                    const p0: u32 = @intCast(self.parent_pool.items.len);
                    self.parent_pool.appendAssumeCapacity(.{ .parent_id = id, .next = h0 });
                    cc0.parent_head = p0;
                    if (h0 == invalid_edge) cc0.parent_tail = p0;

                    if (c1 != c0) {
                        const s1: usize = if (!self.has_unions) c1.index() else self.class_slots.items[c1.index()];
                        const cc1 = &self.class_values.items[s1];
                        const h1 = cc1.parent_head;
                        const p1: u32 = @intCast(self.parent_pool.items.len);
                        self.parent_pool.appendAssumeCapacity(.{ .parent_id = id, .next = h1 });
                        cc1.parent_head = p1;
                        if (h1 == invalid_edge) cc1.parent_tail = p1;
                    }
                } else if (children.len == 1) {
                    const c0 = children[0];
                    const s0: usize = if (!self.has_unions) c0.index() else self.class_slots.items[c0.index()];
                    const cc0 = &self.class_values.items[s0];
                    const h0 = cc0.parent_head;
                    const p0: u32 = @intCast(self.parent_pool.items.len);
                    self.parent_pool.appendAssumeCapacity(.{ .parent_id = id, .next = h0 });
                    cc0.parent_head = p0;
                    if (h0 == invalid_edge) cc0.parent_tail = p0;
                } else if (children.len > 2) {
                    for (children, 0..) |child_id, idx| {
                        if (idx > 0 and isDuplicateChild(children[0..idx], child_id)) continue;
                        const child_slot: usize = if (!self.has_unions) child_id.index() else self.class_slots.items[child_id.index()];
                        const child_class = &self.class_values.items[child_slot];
                        const old_head = child_class.parent_head;
                        const p_idx: u32 = @intCast(self.parent_pool.items.len);
                        self.parent_pool.appendAssumeCapacity(.{ .parent_id = id, .next = old_head });
                        child_class.parent_head = p_idx;
                        if (old_head == invalid_edge) child_class.parent_tail = p_idx;
                    }
                }
            } else {
                for (children, 0..) |child_id, idx| {
                    if (idx > 0 and isDuplicateChild(children[0..idx], child_id)) continue;
                    const child_slot = self.class_slots.items[child_id.index()];
                    const child_class = &self.class_values.items[child_slot];
                    const old_head = child_class.parent_head;
                    const pool_idx: u32 = if (self.parent_free_head != invalid_edge) blk: {
                        const p_idx = self.parent_free_head;
                        self.parent_free_head = self.parent_pool.items[p_idx].next;
                        self.parent_pool.items[p_idx] = .{ .parent_id = id, .next = old_head };
                        break :blk p_idx;
                    } else blk: {
                        const p_idx: u32 = @intCast(self.parent_pool.items.len);
                        self.parent_pool.appendAssumeCapacity(.{ .parent_id = id, .next = old_head });
                        break :blk p_idx;
                    };
                    child_class.parent_head = pool_idx;
                    if (old_head == invalid_edge) child_class.parent_tail = pool_idx;
                }
            }

            committed = true;
            self.total_nodes += 1;
            self.memo_version += 1;
            if (self.epoch_tracking) {
                self.modified_log.appendAssumeCapacity(id);
                self.delta_nodes.recordAssumeCapacity(@intCast(lang_mod.opTag(Language, slab_slot)), id);
            }

            if (comptime @hasDecl(Analysis, "modify")) {
                try analysis_mod.callModify(Analysis, &self.analysis, self, id);
                return self.findMut(id);
            }
            return id;
        }

        pub inline fn add(self: *Self, enode: Language) Allocator.Error!Id {
            // Tiny inline fast path for plain-old-data languages: zero callee-saved spills on cache hits!
            if (comptime !lang_mod.hasCustomDeinit(Language)) {
                var node = enode;
                if (self.has_unions) {
                    for (node.childrenMut()) |*c| {
                        std.debug.assert(c.index() < self.slab_len);
                        c.* = self.unionfind.findMut(c.*);
                    }
                } else {
                    for (node.children()) |c| {
                        std.debug.assert(c.index() < self.slab_len);
                    }
                }

                const pr = self.hashcons.probe(node);
                if (pr.found) {
                    return self.findMut(self.hashcons.vals[pr.slot]);
                }
                return self.addMissPod(enode, node, pr);
            }
            return self.addCustomDeinit(enode);
        }

        noinline fn addCustomDeinit(self: *Self, enode: Language) Allocator.Error!Id {
            // General OOM-safe path for heap-backed custom-deinit languages:
            // `node_slabs[id]` owns its own cloned origin copy for parent lookups,
            // while `eclass.nodes` owns its heap `NodeList` copy (zero aliasing/double-free!).
            var node = try lang_mod.cloneNode(Language, enode, self.allocator);
            var node_owned = true;
            errdefer if (node_owned) lang_mod.deinitNode(Language, &node, self.allocator);

            for (node.childrenMut()) |*c| {
                std.debug.assert(c.index() < self.slab_len);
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
            if (self.has_unions) {
                try self.class_slots.ensureUnusedCapacity(self.allocator, 1);
                try self.unionfind.parents.ensureUnusedCapacity(self.allocator, 1);
            }
            _ = try self.hashcons.ensureSpace(self.allocator);
            if (unique_children_count > 0) {
                try self.parent_pool.ensureUnusedCapacity(self.allocator, unique_children_count);
            }
            if (self.epoch_tracking) {
                try self.modified_log.ensureUnusedCapacity(self.allocator, 1);
            }

            const slab_slot = try self.ensureSlabSlot();
            const id = Id.fromIndex(self.slab_len);

            if (self.explanations) |ex| {
                try ex.recordNode(self.allocator, id, enode);
            }
            errdefer if (!committed) {
                if (self.explanations) |ex| ex.popLast(self.allocator);
            };

            var hc_key = try lang_mod.cloneNode(Language, node, self.allocator);
            errdefer if (!committed) lang_mod.deinitNode(Language, &hc_key, self.allocator);

            var origin_copy = try lang_mod.cloneNode(Language, node, self.allocator);
            errdefer if (!committed) lang_mod.deinitNode(Language, &origin_copy, self.allocator);

            var nl: NodeList = .{};
            try nl.ensureTotalCapacity(self.allocator, 1);
            errdefer if (!committed) nl.deinitHeapOnly(self.allocator);

            if (self.op_index_enabled and self.op_index_built and !self.op_index_dirty) {
                const tag = lang_mod.opTag(Language, &node);
                try self.op_index.append(self.allocator, tag, id);
            }

            // === INFALLIBLE COMMIT PHASE ===
            slab_slot.* = origin_copy;
            self.slab_len += 1;

            nl.items = nl.items.ptr[0..1];
            nl.items[0] = node;
            node_owned = false;

            const slot: u32 = @intCast(self.class_ids.items.len);
            self.class_ids.appendAssumeCapacity(id);
            self.class_values.appendAssumeCapacity(.{
                .id = id,
                .nodes = nl,
                .data = data,
            });
            if (self.has_unions) {
                self.unionfind.parents.appendAssumeCapacity(id);
                self.class_slots.appendAssumeCapacity(slot);
            }
            self.hashcons.putAssumeCapacity(hc_key, id);

            const children = slab_slot.children();
            for (children, 0..) |child_id, idx| {
                if (isDuplicateChild(children[0..idx], child_id)) continue;
                const child_class = self.getClassPtrCanonical(child_id).?;
                const old_head = child_class.parent_head;
                const pool_idx: u32 = if (self.parent_free_head != invalid_edge) blk: {
                    const p_idx = self.parent_free_head;
                    self.parent_free_head = self.parent_pool.items[p_idx].next;
                    self.parent_pool.items[p_idx] = .{ .parent_id = id, .next = old_head };
                    break :blk p_idx;
                } else blk: {
                    const p_idx: u32 = @intCast(self.parent_pool.items.len);
                    self.parent_pool.appendAssumeCapacity(.{ .parent_id = id, .next = old_head });
                    break :blk p_idx;
                };
                child_class.parent_head = pool_idx;
                if (old_head == invalid_edge) {
                    child_class.parent_tail = pool_idx;
                }
            }

            committed = true;
            self.total_nodes += 1;
            self.memo_version += 1;
            if (self.epoch_tracking) {
                self.modified_log.appendAssumeCapacity(id);
                self.delta_nodes.recordAssumeCapacity(@intCast(lang_mod.opTag(Language, slab_slot)), id);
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
            if (r1 == r2) {
                if (self.explanations) |ex| {
                    if (id1 != id2) {
                        try ex.recordEdge(self.allocator, id1, id2, justification);
                    }
                }
                return false;
            }

            if (!self.has_unions) {
                try self.materializeUnionArrays();
            }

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
            if (self.explanations) |ex| {
                try ex.ensureEdgeCapacity(self.allocator);
            }

            const did_merge = try analysis_mod.callMerge(Analysis, &self.analysis, &winner_class.data, loser_class.data);

            // Infallible commit phase:
            self.has_unions = true;
            self.unionfind.unionTo(loser, winner);
            if (self.explanations) |ex| {
                ex.recordUnionAssumeCapacity(id1, id2, justification);
            }

            if (swap_nodes) {
                std.mem.swap(NodeList, &winner_class.nodes, &loser_class.nodes);
            }
            winner_class.nodes.appendSliceAssumeCapacity(loser_class.nodes.items);
            loser_class.nodes.deinitHeapOnly(self.allocator);

            // O(1) linked-list splice of 8-byte parent handles (zero copies, zero allocations!).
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
            const needed = self.slab_len;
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
            return self.rebuildWithPool(null);
        }

        /// Partitioned lock-free work-stealing parallel `rebuild` over `ParallelPool`.
        /// Parallelizes Phase 3b class canonicalization & node-list deduplication across
        /// disjoint e-classes with 100% deterministic `1T == 4T == 8T` hashcons & delta commit!
        pub fn rebuildWithPool(self: *Self, pool: ?*parallel_mod.ParallelPool) Allocator.Error!usize {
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
                        const pid = self.parent_pool.items[cur].parent_id;
                        const p_node = self.originNodePtr(pid);
                        if (self.hasNonCanonicalChild(p_node)) {
                            if (self.hashcons.fetchRemove(p_node.*)) |removed| {
                                var old_key = removed.key;
                                lang_mod.deinitNode(Language, &old_key, self.allocator);
                            }
                            self.canonicalizeNode(p_node);
                        }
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

                // G18 Parallel Work-Stealing Phase 3b: disjoint e-class canonicalization & dedup!
                const use_par_p3b = comptime !lang_mod.hasCustomDeinit(Language);
                if (use_par_p3b and pool != null and pool.?.num_workers > 1 and self.scratch_worklist.items.len >= 256) {
                    try self.parallelCanonicalizeDirtyClasses(pool.?, self.scratch_worklist.items);
                } else for (self.scratch_worklist.items) |cid| {
                    const eclass = self.getClassPtrCanonical(cid) orelse continue;
                    const old_len = eclass.nodes.items.len;

                    // Fast path for singleton e-classes: zero NodeDedupMap hashing/probing!
                    if (old_len == 1) {
                        const node = &eclass.nodes.items[0];
                        if (self.hasNonCanonicalChild(node)) {
                            if (self.hashcons.fetchRemove(node.*)) |removed| {
                                var old_key = removed.key;
                                lang_mod.deinitNode(Language, &old_key, self.allocator);
                            }
                            self.canonicalizeNode(node);
                        }
                        if (self.hashcons.getPtr(node.*)) |hc_val| {
                            hc_val.* = cid;
                        } else {
                            var hc_key = try lang_mod.cloneNode(Language, node.*, self.allocator);
                            errdefer lang_mod.deinitNode(Language, &hc_key, self.allocator);
                            try self.hashcons.put(self.allocator, hc_key, cid);
                        }
                        if (self.epoch_tracking) {
                            try self.modified_log.append(self.allocator, cid);
                            try self.delta_nodes.record(self.allocator, @intCast(lang_mod.opTag(Language, node)), cid);
                        }
                        continue;
                    }

                    if (self.scratch_node_dedup.capacity() > 512 and old_len <= 128) {
                        self.scratch_node_dedup.clearAndFree(self.allocator);
                    } else {
                        self.scratch_node_dedup.clearRetainingCapacity();
                    }
                    try self.scratch_node_dedup.ensureTotalCapacity(self.allocator, old_len);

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
                        var seen_tags: u64 = 0;
                        for (eclass.nodes.items) |*dn| {
                            const tag: u16 = @intCast(lang_mod.opTag(Language, dn));
                            if (tag < 64) {
                                const bit = @as(u64, 1) << @as(u6, @intCast(tag));
                                if ((seen_tags & bit) != 0) continue;
                                seen_tags |= bit;
                            }
                            try self.delta_nodes.record(self.allocator, tag, cid);
                        }
                    }
                }
                if (self.dirty_classes.capacity > 32768) {
                    self.dirty_classes.clearAndFree(self.allocator);
                } else {
                    self.dirty_classes.clearRetainingCapacity();
                }
            }
            if (self.scratch_worklist.capacity > 32768) {
                self.scratch_worklist.clearAndFree(self.allocator);
            }
            if (self.scratch_repaired.capacity > 32768) {
                self.scratch_repaired.clearAndFree(self.allocator);
            }

            self.clean = true;
            return total_merges;
        }

        fn parallelCanonicalizeDirtyClasses(
            self: *Self,
            pool: *parallel_mod.ParallelPool,
            worklist: []const Id,
        ) Allocator.Error!void {
            const Upsert = struct { node: Language, cid: Id };
            const WorkerState = struct {
                arena: std.heap.ArenaAllocator,
                removed: std.ArrayList(Language) = .empty,
                upserts: std.ArrayList(Upsert) = .empty,
                dups_removed: usize = 0,
                err: ?Allocator.Error = null,
            };

            const nw = pool.num_workers;
            const states = try self.allocator.alloc(WorkerState, nw);
            var init_cnt: usize = 0;
            defer {
                for (states[0..init_cnt]) |*st| st.arena.deinit();
                self.allocator.free(states);
            }
            for (0..nw) |w| {
                states[w] = .{ .arena = std.heap.ArenaAllocator.init(self.allocator) };
                init_cnt += 1;
            }

            const Task = struct {
                eg: *Self,
                worklist: []const Id,
                states: []WorkerState,
                next_idx: std.atomic.Value(usize),

                fn run(raw: *anyopaque, tid: usize, _: usize) void {
                    const t: *@This() = @ptrCast(@alignCast(raw));
                    const st = &t.states[tid];
                    const aa = st.arena.allocator();
                    var dedup: NodeDedupMap = .empty;
                    const chunk_size: usize = 32;

                    while (true) {
                        const start = t.next_idx.fetchAdd(chunk_size, .monotonic);
                        if (start >= t.worklist.len) break;
                        const end = @min(t.worklist.len, start + chunk_size);
                        for (t.worklist[start..end]) |cid| {
                            const eclass = t.eg.getClassPtrCanonical(cid) orelse continue;
                            const old_len = eclass.nodes.items.len;
                            if (old_len == 1) {
                                const node = &eclass.nodes.items[0];
                                const mod = t.eg.hasNonCanonicalChild(node);
                                if (mod) {
                                    st.removed.append(aa, node.*) catch |e| {
                                        st.err = e;
                                        return;
                                    };
                                    t.eg.canonicalizeNodeConst(node);
                                }
                                if (mod or (t.eg.hashcons.get(node.*) orelse Id.invalid) != cid) {
                                    st.upserts.append(aa, .{ .node = node.*, .cid = cid }) catch |e| {
                                        st.err = e;
                                        return;
                                    };
                                }
                                continue;
                            }
                            if (dedup.capacity() > 512 and old_len <= 128) {
                                dedup = .empty;
                            } else {
                                dedup.clearRetainingCapacity();
                            }
                            dedup.ensureTotalCapacity(aa, old_len) catch |e| {
                                st.err = e;
                                return;
                            };
                            var write_idx: usize = 0;
                            for (eclass.nodes.items) |*node| {
                                const mod = t.eg.hasNonCanonicalChild(node);
                                if (mod) {
                                    st.removed.append(aa, node.*) catch |e| {
                                        st.err = e;
                                        return;
                                    };
                                    t.eg.canonicalizeNodeConst(node);
                                }
                                const gop = dedup.getOrPutAssumeCapacity(node.*);
                                if (!gop.found_existing) {
                                    eclass.nodes.items[write_idx] = node.*;
                                    write_idx += 1;
                                    if (mod or (t.eg.hashcons.get(node.*) orelse Id.invalid) != cid) {
                                        st.upserts.append(aa, .{ .node = node.*, .cid = cid }) catch |e| {
                                            st.err = e;
                                            return;
                                        };
                                    }
                                }
                            }
                            eclass.nodes.shrinkRetainingCapacity(write_idx);
                            st.dups_removed += (old_len - write_idx);
                        }
                    }
                }
            };

            var task = Task{
                .eg = self,
                .worklist = worklist,
                .states = states,
                .next_idx = std.atomic.Value(usize).init(0),
            };
            pool.dispatch(&task, Task.run);

            for (states) |*st| {
                if (st.err) |e| return e;
            }
            for (states) |*st| {
                self.total_nodes -= st.dups_removed;
            }
            // Deterministic two-sweep hashcons commit: remove all stale keys, then upsert all canonical keys!
            for (states) |*st| {
                for (st.removed.items) |old_node| {
                    _ = self.hashcons.fetchRemove(old_node);
                }
            }
            for (states) |*st| {
                for (st.upserts.items) |up| {
                    if (self.hashcons.getPtr(up.node)) |hc_val| {
                        hc_val.* = up.cid;
                    } else {
                        try self.hashcons.put(self.allocator, up.node, up.cid);
                    }
                }
            }
            // Deterministic exact-order delta & op-index bookkeeping!
            if (self.epoch_tracking) {
                for (worklist) |cid| {
                    const eclass = self.getClassPtrCanonical(cid) orelse continue;
                    try self.modified_log.append(self.allocator, cid);
                    var seen_tags: u64 = 0;
                    for (eclass.nodes.items) |*dn| {
                        const tag: u16 = @intCast(lang_mod.opTag(Language, dn));
                        if (tag < 64) {
                            const bit = @as(u64, 1) << @as(u6, @intCast(tag));
                            if ((seen_tags & bit) != 0) continue;
                            seen_tags |= bit;
                        }
                        try self.delta_nodes.record(self.allocator, tag, cid);
                    }
                }
            }
        }

        fn canonicalizeNodeConst(self: *const Self, node: *Language) void {
            for (node.childrenMut()) |*child| {
                child.* = self.find(child.*);
            }
        }

        fn findCongruentOrigin(self: *const Self, hint: Id, canon: Id, target_canon_node: *const Language) Id {
            const ex = self.explanations orelse return canon;
            if (hint.index() < ex.nodes.items.len) {
                if (self.matchesCanonNode(&ex.nodes.items[hint.index()].enode, target_canon_node)) return hint;
            }
            for (ex.nodes.items, 0..) |*pn, idx| {
                const cid = Id.fromIndex(idx);
                if (self.find(cid) != canon) continue;
                if (self.matchesCanonNode(&pn.enode, target_canon_node)) return cid;
            }
            return canon;
        }

        fn matchesCanonNode(self: *const Self, raw: *const Language, target_canon: *const Language) bool {
            if (lang_mod.opTag(Language, raw) != lang_mod.opTag(Language, target_canon)) return false;
            const rc = raw.children();
            const tc = target_canon.children();
            if (rc.len != tc.len) return false;
            for (rc, tc) |a, b| {
                if (self.find(a) != self.find(b)) return false;
            }
            if (comptime !lang_mod.hasCustomDeinit(Language)) {
                var copy = raw.*;
                for (copy.childrenMut()) |*c| c.* = self.find(c.*);
                return lang_mod.eqlNode(Language, copy, target_canon.*);
            }
            if (rc.len == 0) {
                return lang_mod.eqlNode(Language, raw.*, target_canon.*);
            }
            return true;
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
                    self.freeParentPoolSlot(rem);
                    rem = nxt;
                }
            }

            if (self.scratch_parent_dedup.count() > 0) {
                self.scratch_parent_dedup.clearRetainingCapacity();
            }
            defer {
                if (self.scratch_parent_dedup.capacity() > 512) {
                    self.scratch_parent_dedup.clearAndFree(self.allocator);
                } else if (self.scratch_parent_dedup.count() > 0) {
                    self.scratch_parent_dedup.clearRetainingCapacity();
                }
            }

            while (cur != invalid_edge) {
                const slot_idx = cur;
                const next = self.parent_pool.items[slot_idx].next;
                const pid = self.parent_pool.items[slot_idx].parent_id;
                cur = next;
                self.freeParentPoolSlot(slot_idx);

                const p_node_ptr = self.originNodePtr(pid);
                const children_changed = self.hasNonCanonicalChild(p_node_ptr);
                if (children_changed) {
                    if (self.hashcons.fetchRemove(p_node_ptr.*)) |removed| {
                        var old_key = removed.key;
                        lang_mod.deinitNode(Language, &old_key, self.allocator);
                    }
                    self.canonicalizeNode(p_node_ptr);
                }

                const p_node = p_node_ptr.*;
                var p_class = self.findMut(pid);
                if (children_changed) {
                    try self.dirty_classes.append(self.allocator, p_class);
                }

                // Store originating `pid` (NOT canonical class) in `scratch_parent_dedup` value
                // so surviving unique parents keep their exact `originNodePtr(pid)` handle!
                const gop = try self.scratch_parent_dedup.getOrPut(self.allocator, p_node);
                if (gop.found_existing) {
                    const prev_pid = gop.value_ptr.*;
                    const prev_class = self.findMut(prev_pid);
                    const lhs_id = if (self.explanations != null) pid else p_class;
                    const rhs_id = if (self.explanations != null) prev_pid else prev_class;
                    if (try self.unionWithJustification(lhs_id, rhs_id, .congruence)) {
                        merges += 1;
                    }
                    p_class = self.findMut(p_class);

                    if (self.hashcons.getPtr(p_node)) |hc_val| {
                        hc_val.* = p_class;
                    } else {
                        var hc_key = try lang_mod.cloneNode(Language, p_node, self.allocator);
                        errdefer lang_mod.deinitNode(Language, &hc_key, self.allocator);
                        try self.hashcons.put(self.allocator, hc_key, p_class);
                    }
                } else {
                    gop.value_ptr.* = pid;

                    if (self.hashcons.getPtr(p_node)) |hc_val| {
                        const hc_raw = hc_val.*;
                        const hc_canon = self.findMut(hc_raw);
                        if (hc_canon != p_class) {
                            const lhs_id = if (self.explanations != null) pid else p_class;
                            const rhs_id = if (self.explanations != null) self.findCongruentOrigin(hc_raw, hc_canon, &p_node) else hc_canon;
                            if (try self.unionWithJustification(lhs_id, rhs_id, .congruence)) {
                                merges += 1;
                            }
                            p_class = self.findMut(p_class);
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

            // Re-attach surviving unique parent handles (recycling freed pool slots -> zero allocs!).
            const final_canon = self.findMut(eclass_id);
            const target_class = self.getClassPtrCanonical(final_canon).?;
            for (self.scratch_parent_dedup.values()) |surviving_pid| {
                try self.pushParentId(target_class, surviving_pid);
            }

            return merges;
        }

        fn repairAnalysis(self: *Self, eclass_id: Id) Allocator.Error!void {
            try analysis_mod.callModify(Analysis, &self.analysis, self, eclass_id);

            const canon = self.findMut(eclass_id);
            const eclass = self.getClassPtrCanonical(canon) orelse return;

            const base_idx = self.scratch_analysis_parents.items.len;
            defer self.scratch_analysis_parents.shrinkRetainingCapacity(base_idx);
            var cur = eclass.parent_head;
            while (cur != invalid_edge) {
                try self.scratch_analysis_parents.append(self.allocator, self.parent_pool.items[cur].parent_id);
                cur = self.parent_pool.items[cur].next;
            }

            var si: usize = base_idx;
            const end_idx = self.scratch_analysis_parents.items.len;
            while (si < end_idx) : (si += 1) {
                const pid = self.scratch_analysis_parents.items[si];
                const p_id = self.findMut(pid);

                var tmp_node = try lang_mod.cloneNode(Language, self.originNodeConstPtr(pid).*, self.allocator);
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
                const expected_slot: usize = if (self.has_unions) self.class_slots.items[cid.index()] else cid.index();
                if (expected_slot != slot) return error.MismatchedClassSlot;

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
                    const pid = self.parent_pool.items[cur].parent_id;
                    var copy = try lang_mod.cloneNode(Language, self.originNodeConstPtr(pid).*, self.allocator);
                    defer lang_mod.deinitNode(Language, &copy, self.allocator);
                    for (copy.childrenMut()) |*c| {
                        c.* = self.find(c.*);
                    }
                    const hc_id = self.hashcons.get(copy) orelse return error.DanglingParentEdge;
                    if (self.find(hc_id) != self.find(pid)) return error.MismatchedParentEdge;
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
