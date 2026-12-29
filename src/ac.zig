//! Associative-Commutative (AC) Flattening, Canonical N-Ary E-Graph Normalization,
//! and Polynomial-Time Subset-Multiset AC E-Matching.
//!
//! Standard binary E-Graphs explode to O(2^n) classes and O(C_n * n!) binary e-nodes
//! under associativity + commutativity rules. `AcEGraph` canonicalizes registered AC
//! operators into flat sorted n-ary multisets stored in contiguous `u32` child pools:
//!   - Nested AC terms of the same operator automatically flatten on insert & rebuild.
//!   - Optional `identity` elements strip automatically (`add(x, 0) -> x`).
//!   - Optional `absorber` elements collapse immediately (`mul(x, 0) -> 0`).
//!   - Optional `idempotent` operators deduplicate (`max(x, x) -> x`).
//!   - Cyclic AC classes (`x == x + y`) are detected and never infinitely expanded.
//!   - Subset-multiset matching (`AcPattern` with optional `rest_var`) matches sub-bags
//!     of arbitrary n-ary AC nodes without generating permutations or re-associations.
const std = @import("std");
const Allocator = std.mem.Allocator;
const id_mod = @import("id.zig");
const Id = id_mod.Id;
const UnionFind = id_mod.UnionFind;
const EGraph = @import("egraph.zig").EGraph;
const analysis_mod = @import("analysis.zig");
const NoAnalysis = analysis_mod.NoAnalysis;
const DidMerge = analysis_mod.DidMerge;
const KnownSign = analysis_mod.KnownSign;
const I64Interval = analysis_mod.I64Interval;
const F64FiniteRange = analysis_mod.F64FiniteRange;
const DynNode = @import("cli_dsl.zig").DynNode;
const proof_cert_mod = @import("proof_cert.zig");

const invalid_u32 = std.math.maxInt(u32);

pub const AcError = Allocator.Error || error{
    InvalidPattern,
    InvalidArity,
    InvalidClass,
    MissingIdentity,
};

/// Live semilattice domain bounds attached optionally to every `AcEGraph` e-class.
/// Zero memory overhead when `domain_hooks == null`.
pub const AcDomainData = struct {
    sign: KnownSign = .unknown,
    interval: I64Interval = .top,
    f64_range: F64FiniteRange = .top,
    constant: ?i64 = null,
    /// Optional compiler domain bound (e.g., max tensor dimension / alignment).
    upper_bound: u64 = std.math.maxInt(u64),

    pub fn isNonZero(self: AcDomainData) bool {
        return self.sign == .positive or self.sign == .negative or self.interval.isNonZero();
    }
    pub fn isNonNegative(self: AcDomainData) bool {
        return self.sign == .positive or self.sign == .non_negative or self.sign == .zero or self.interval.isNonNegative();
    }
    pub fn isPositive(self: AcDomainData) bool {
        return self.sign == .positive or self.interval.isPositive();
    }
    pub fn isFiniteNonNaN(self: AcDomainData) bool {
        return self.f64_range.isFiniteNonNaN();
    }
    pub fn meet(a: *AcDomainData, b: AcDomainData) DidMerge {
        const old_sign = a.sign;
        const old_int = a.interval;
        const old_f64 = a.f64_range;
        const old_const = a.constant;
        const old_ub = a.upper_bound;

        a.sign = a.sign.meet(b.sign);
        a.interval = a.interval.meet(b.interval);
        a.f64_range = a.f64_range.meet(b.f64_range);
        if (a.constant == null) a.constant = b.constant;
        a.upper_bound = @min(a.upper_bound, b.upper_bound);

        const a_changed = a.sign != old_sign or !std.meta.eql(a.interval, old_int) or !std.meta.eql(a.f64_range, old_f64) or a.constant != old_const or a.upper_bound != old_ub;
        const b_changed = a.sign != b.sign or !std.meta.eql(a.interval, b.interval) or !std.meta.eql(a.f64_range, b.f64_range) or a.constant != b.constant or a.upper_bound != b.upper_bound;
        return .{ .a_changed = a_changed, .b_changed = b_changed };
    }
};

pub const AcDomainHooks = struct {
    ctx: ?*const anyopaque = null,
    make: *const fn (ctx: ?*const anyopaque, eg: *const AcEGraph, op: u16, is_ac: bool, payload: i64, children: []const Id) AcDomainData,
    merge: *const fn (ctx: ?*const anyopaque, a: *AcDomainData, b: AcDomainData) DidMerge = defaultDomainMerge,

    pub fn defaultDomainMerge(_: ?*const anyopaque, a: *AcDomainData, b: AcDomainData) DidMerge {
        return a.meet(b);
    }
};

pub const AcOpSpec = struct {
    op: u16,
    /// Optional identity e-class (stripped from AC multisets; returned for empty bags).
    identity: ?Id = null,
    /// Optional absorbing e-class (collapses any AC multiset containing it).
    absorber: ?Id = null,
    /// If true, duplicate canonical elements are collapsed (`op(x, x) == x`).
    idempotent: bool = false,
};

pub const AcRegistry = struct {
    specs: std.ArrayList(AcOpSpec) = .empty,

    pub fn init() AcRegistry {
        return .{};
    }

    pub fn deinit(self: *AcRegistry, allocator: Allocator) void {
        self.specs.deinit(allocator);
        self.* = .{};
    }

    pub fn register(self: *AcRegistry, allocator: Allocator, spec: AcOpSpec) Allocator.Error!void {
        for (self.specs.items) |*existing| {
            if (existing.op == spec.op) {
                existing.* = spec;
                return;
            }
        }
        try self.specs.append(allocator, spec);
    }

    pub fn get(self: *const AcRegistry, op: u16) ?AcOpSpec {
        for (self.specs.items) |spec| {
            if (spec.op == op) return spec;
        }
        return null;
    }

    pub inline fn isAc(self: *const AcRegistry, op: u16) bool {
        return self.get(op) != null;
    }
};

/// Compact e-node descriptor whose child slice lives inside `AcEGraph.child_pool`.
pub const AcNode = struct {
    op: u16,
    is_ac: bool = false,
    _pad: u8 = 0,
    child_start: u32 = 0,
    child_len: u32 = 0,
    payload: i64 = 0,
};

const StoredNode = struct {
    node: AcNode,
    class_id: Id,
    alive: bool = true,
};

const AcClass = struct {
    id: Id,
    nodes: std.ArrayList(u32) = .empty,
    parents: std.ArrayList(u32) = .empty,
    alive: bool = true,
};

inline fn mixHash(seed: u64, x: u64) u64 {
    var h = (seed ^ x) *% 0x9e3779b97f4a7c15;
    h ^= h >> 30;
    return h *% 0xbf58476d1ce4e5b9;
}

inline fn hashNodeKey(op: u16, is_ac: bool, payload: i64, children: []const Id) u64 {
    var h: u64 = mixHash(0x9e3779b97f4a7c15, (@as(u64, op) << 1) | @as(u64, @intFromBool(is_ac)));
    h = mixHash(h, @bitCast(payload));
    h = mixHash(h, children.len);
    for (children) |ch| h = mixHash(h, @intFromEnum(ch));
    return h ^ (h >> 27);
}

const tombstone_u32: u32 = std.math.maxInt(u32) - 1;

const MemoTable = struct {
    slots: []u32 = &.{},
    len: usize = 0,
    tombstones: usize = 0,

    fn deinit(self: *MemoTable, a: Allocator) void {
        if (self.slots.len != 0) a.free(self.slots);
        self.* = .{};
    }

    fn clearRetainingCapacity(self: *MemoTable) void {
        if (self.slots.len != 0) @memset(self.slots, invalid_u32);
        self.len = 0;
        self.tombstones = 0;
    }
};

pub const AcEGraph = struct {
    allocator: Allocator,
    registry: AcRegistry = .{},
    uf: UnionFind = .{},
    classes: std.ArrayList(AcClass) = .empty,
    nodes: std.ArrayList(StoredNode) = .empty,
    child_pool: std.ArrayList(Id) = .empty,
    memo: MemoTable = .{},
    worklist: std.ArrayList(Id) = .empty,
    scratch: std.ArrayList(Id) = .empty,
    domain_hooks: ?AcDomainHooks = null,
    domains: std.ArrayList(AcDomainData) = .empty,
    clean: bool = true,
    live_nodes: usize = 0,
    live_classes: usize = 0,
    /// Optional zero-overhead O(delta) checkpoint undo stack (`null` when inactive).
    undo_state: ?*AcUndoState = null,

    pub const CheckpointToken = struct {
        depth: usize,
    };

    const SavedAcClass = struct {
        alive: bool,
        nodes: []u32,
        parents: []u32,
        domain: AcDomainData,

        fn deinit(self: *SavedAcClass, a: Allocator) void {
            if (self.nodes.len > 0) a.free(self.nodes);
            if (self.parents.len > 0) a.free(self.parents);
        }
    };

    const AcCheckpointFrame = struct {
        classes_len: usize,
        nodes_len: usize,
        child_pool_len: usize,
        domains_len: usize,
        live_nodes: usize,
        live_classes: usize,
        clean: bool,
        saved_worklist: []Id = &.{},
        uf_merges: std.ArrayList(Id) = .empty,
        saved_nodes: std.AutoHashMapUnmanaged(u32, StoredNode) = .empty,
        saved_classes: std.AutoHashMapUnmanaged(u32, SavedAcClass) = .empty,

        fn deinit(self: *AcCheckpointFrame, a: Allocator) void {
            if (self.saved_worklist.len > 0) a.free(self.saved_worklist);
            self.uf_merges.deinit(a);
            self.saved_nodes.deinit(a);
            var it = self.saved_classes.valueIterator();
            while (it.next()) |sc| sc.deinit(a);
            self.saved_classes.deinit(a);
        }
    };

    const AcUndoState = struct {
        stack: std.ArrayList(AcCheckpointFrame) = .empty,

        fn deinit(self: *AcUndoState, a: Allocator) void {
            for (self.stack.items) |*fr| fr.deinit(a);
            self.stack.deinit(a);
        }
    };

    pub fn init(allocator: Allocator) AcEGraph {
        return .{ .allocator = allocator };
    }

    pub fn initWithDomain(allocator: Allocator, hooks: AcDomainHooks) AcEGraph {
        return .{ .allocator = allocator, .domain_hooks = hooks };
    }

    /// Evaluates two expression trees in `self`, verifies they inhabit the same
    /// canonical AC equivalence class, and exports a self-contained `EGPRF02` DAG
    /// proof certificate (verifiable by `proof_verifier.verifyCert`).
    pub fn exportAcProofCert(
        self: *AcEGraph,
        allocator: Allocator,
        lhs_nodes: []const proof_cert_mod.ExprTermNode,
        lhs_root: u32,
        rhs_nodes: []const proof_cert_mod.ExprTermNode,
        rhs_root: u32,
        ac_op: u16,
    ) (AcError || proof_cert_mod.CertError)!proof_cert_mod.DagProofCert {
        const evalTree = struct {
            fn go(g: *AcEGraph, alloc: Allocator, nodes: []const proof_cert_mod.ExprTermNode, idx: u32, memo: []?Id) (AcError || proof_cert_mod.CertError)!Id {
                if (idx >= nodes.len) return error.MalformedCertificate;
                if (memo[idx]) |id| return id;
                const n = nodes[idx];
                var stack_c: [32]Id = undefined;
                var heap_c: ?[]Id = null;
                defer if (heap_c) |hc| alloc.free(hc);
                const c_buf: []Id = if (n.children.len <= stack_c.len)
                    stack_c[0..n.children.len]
                else blk: {
                    const hc = try alloc.alloc(Id, n.children.len);
                    heap_c = hc;
                    break :blk hc;
                };
                for (n.children, 0..) |ci, i| {
                    if (ci >= idx) return error.MalformedCertificate;
                    c_buf[i] = try go(g, alloc, nodes, ci, memo);
                }
                const id = if (g.registry.isAc(n.op) and n.payload == 0 and c_buf.len > 0)
                    try g.addAc(n.op, c_buf)
                else
                    try g.add(n.op, n.payload, c_buf);
                memo[idx] = id;
                return id;
            }
        }.go;

        const ml = try allocator.alloc(?Id, lhs_nodes.len);
        defer allocator.free(ml);
        @memset(ml, null);
        const mr = try allocator.alloc(?Id, rhs_nodes.len);
        defer allocator.free(mr);
        @memset(mr, null);

        const lid = try evalTree(self, allocator, lhs_nodes, lhs_root, ml);
        const rid = try evalTree(self, allocator, rhs_nodes, rhs_root, mr);
        if (!self.clean) _ = try self.rebuild();
        if (self.find(lid) != self.find(rid)) return error.NotEquivalent;

        var id_leaf: ?proof_cert_mod.IdentityLeaf = null;
        if (self.registry.get(ac_op)) |spec| {
            if (spec.identity) |ident_id| {
                const fc = self.find(ident_id);
                for (self.classes.items[fc.index()].nodes.items) |ni| {
                    const sn = self.nodes.items[ni];
                    if (sn.alive and sn.node.child_len == 0) {
                        id_leaf = .{ .op = sn.node.op, .payload = sn.node.payload };
                        break;
                    }
                }
            }
        }
        return proof_cert_mod.buildAcCanonProofCert(allocator, lhs_nodes, lhs_root, rhs_nodes, rhs_root, ac_op, id_leaf);
    }

    pub fn classDomain(self: *const AcEGraph, id: Id) AcDomainData {
        if (self.domain_hooks == null) return .{};
        const root = self.find(id);
        return if (root.index() < self.domains.items.len) self.domains.items[root.index()] else .{};
    }

    pub fn deinit(self: *AcEGraph) void {
        const a = self.allocator;
        self.registry.deinit(a);
        self.uf.deinit(a);
        for (self.classes.items) |*cls| {
            cls.nodes.deinit(a);
            cls.parents.deinit(a);
        }
        self.classes.deinit(a);
        self.nodes.deinit(a);
        self.child_pool.deinit(a);
        self.memo.deinit(a);
        self.worklist.deinit(a);
        self.scratch.deinit(a);
        self.domains.deinit(a);
        if (self.undo_state) |u| {
            u.deinit(a);
            a.destroy(u);
        }
        self.* = undefined;
    }

    pub fn registerAc(self: *AcEGraph, spec: AcOpSpec) Allocator.Error!void {
        try self.registry.register(self.allocator, spec);
    }

    pub inline fn find(self: *const AcEGraph, id: Id) Id {
        return self.uf.find(id);
    }

    pub inline fn nodeChildren(self: *const AcEGraph, node_idx: u32) []const Id {
        const n = self.nodes.items[node_idx].node;
        return self.child_pool.items[n.child_start .. n.child_start + n.child_len];
    }

    pub fn nodeCount(self: *const AcEGraph) usize {
        return self.live_nodes;
    }

    pub fn classCount(self: *const AcEGraph) usize {
        return self.live_classes;
    }

    pub fn classNodes(self: *const AcEGraph, id: Id) []const u32 {
        const root = self.find(id);
        return self.classes.items[root.index()].nodes.items;
    }

    fn nodeEqlKey(self: *const AcEGraph, node_idx: u32, op: u16, is_ac: bool, payload: i64, children: []const Id) bool {
        const n = self.nodes.items[node_idx].node;
        if (n.op != op or n.is_ac != is_ac or n.payload != payload or n.child_len != children.len) return false;
        return std.mem.eql(Id, self.child_pool.items[n.child_start .. n.child_start + n.child_len], children);
    }

    fn memoLookup(self: *const AcEGraph, op: u16, is_ac: bool, payload: i64, children: []const Id) ?u32 {
        if (self.memo.slots.len == 0) return null;
        const mask = self.memo.slots.len - 1;
        var pos = @as(usize, @truncate(hashNodeKey(op, is_ac, payload, children))) & mask;
        while (true) {
            const idx = self.memo.slots[pos];
            if (idx == invalid_u32) return null;
            if (idx != tombstone_u32 and self.nodeEqlKey(idx, op, is_ac, payload, children)) return idx;
            pos = (pos + 1) & mask;
        }
    }

    fn growMemo(self: *AcEGraph) Allocator.Error!void {
        const cap: usize = if (self.memo.slots.len == 0) 64 else @max(self.memo.slots.len * 2, self.memo.len * 2 + 16);
        const target = std.math.ceilPowerOfTwo(usize, cap) catch return error.OutOfMemory;
        const fresh = try self.allocator.alloc(u32, target);
        @memset(fresh, invalid_u32);
        const mask = target - 1;
        for (self.memo.slots) |idx| {
            if (idx == invalid_u32 or idx == tombstone_u32) continue;
            const n = self.nodes.items[idx].node;
            const ch = self.child_pool.items[n.child_start .. n.child_start + n.child_len];
            var pos = @as(usize, @truncate(hashNodeKey(n.op, n.is_ac, n.payload, ch))) & mask;
            while (fresh[pos] != invalid_u32) pos = (pos + 1) & mask;
            fresh[pos] = idx;
        }
        if (self.memo.slots.len != 0) self.allocator.free(self.memo.slots);
        self.memo.slots = fresh;
        self.memo.tombstones = 0;
    }

    fn memoInsertAssumeCapacity(self: *AcEGraph, node_idx: u32) void {
        const n = self.nodes.items[node_idx].node;
        const ch = self.child_pool.items[n.child_start .. n.child_start + n.child_len];
        const mask = self.memo.slots.len - 1;
        var pos = @as(usize, @truncate(hashNodeKey(n.op, n.is_ac, n.payload, ch))) & mask;
        var first_tomb: ?usize = null;
        while (true) {
            const cur = self.memo.slots[pos];
            if (cur == invalid_u32) {
                const dst = first_tomb orelse pos;
                if (first_tomb != null) self.memo.tombstones -= 1;
                self.memo.slots[dst] = node_idx;
                self.memo.len += 1;
                return;
            }
            if (cur == tombstone_u32) {
                if (first_tomb == null) first_tomb = pos;
            } else if (self.nodeEqlKey(cur, n.op, n.is_ac, n.payload, ch)) {
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn memoRemoveNode(self: *AcEGraph, node_idx: u32) void {
        if (self.memo.slots.len == 0) return;
        const n = self.nodes.items[node_idx].node;
        const ch = self.child_pool.items[n.child_start .. n.child_start + n.child_len];
        const mask = self.memo.slots.len - 1;
        var pos = @as(usize, @truncate(hashNodeKey(n.op, n.is_ac, n.payload, ch))) & mask;
        while (true) {
            const cur = self.memo.slots[pos];
            if (cur == invalid_u32) return;
            if (cur == node_idx) {
                self.memo.slots[pos] = tombstone_u32;
                self.memo.len -= 1;
                self.memo.tombstones += 1;
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    // ------------------------------------------------------------------------
    // G21: Incremental O(delta) Push/Pop Checkpoints on `AcEGraph`
    // ------------------------------------------------------------------------

    inline fn recordNodeUndo(self: *AcEGraph, ni: u32) Allocator.Error!void {
        if (self.undo_state) |u| return self.recordNodeUndoSlow(u, ni);
    }

    noinline fn recordNodeUndoSlow(self: *AcEGraph, u: *AcUndoState, ni: u32) Allocator.Error!void {
        const cp = &u.stack.items[u.stack.items.len - 1];
        if (ni >= cp.nodes_len) return;
        const gop = try cp.saved_nodes.getOrPut(self.allocator, ni);
        if (!gop.found_existing) gop.value_ptr.* = self.nodes.items[ni];
    }

    inline fn recordClassUndo(self: *AcEGraph, ci: u32) Allocator.Error!void {
        if (self.undo_state) |u| return self.recordClassUndoSlow(u, ci);
    }

    noinline fn recordClassUndoSlow(self: *AcEGraph, u: *AcUndoState, ci: u32) Allocator.Error!void {
        const cp = &u.stack.items[u.stack.items.len - 1];
        if (ci >= cp.classes_len) return;
        const gop = try cp.saved_classes.getOrPut(self.allocator, ci);
        if (gop.found_existing) return;
        errdefer _ = cp.saved_classes.remove(ci);
        const cls = &self.classes.items[ci];
        const nodes_copy: []u32 = if (cls.nodes.items.len > 0) try self.allocator.dupe(u32, cls.nodes.items) else &.{};
        errdefer if (nodes_copy.len > 0) self.allocator.free(nodes_copy);
        const parents_copy: []u32 = if (cls.parents.items.len > 0) try self.allocator.dupe(u32, cls.parents.items) else &.{};
        gop.value_ptr.* = .{
            .alive = cls.alive,
            .nodes = nodes_copy,
            .parents = parents_copy,
            .domain = if (ci < self.domains.items.len) self.domains.items[ci] else .{},
        };
    }

    inline fn recordUfMergeUndo(self: *AcEGraph, drop: Id) Allocator.Error!void {
        if (self.undo_state) |u| return self.recordUfMergeUndoSlow(u, drop);
    }

    noinline fn recordUfMergeUndoSlow(self: *AcEGraph, u: *AcUndoState, drop: Id) Allocator.Error!void {
        const cp = &u.stack.items[u.stack.items.len - 1];
        if (drop.index() >= cp.classes_len) return;
        try cp.uf_merges.append(self.allocator, drop);
    }

    /// Pushes an incremental O(delta) undo checkpoint onto this `AcEGraph`.
    pub noinline fn checkpoint(self: *AcEGraph) Allocator.Error!CheckpointToken {
        const a = self.allocator;
        const saved_wl: []Id = if (self.worklist.items.len > 0) try a.dupe(Id, self.worklist.items) else &.{};
        errdefer if (saved_wl.len > 0) a.free(saved_wl);

        var created = false;
        const st: *AcUndoState = self.undo_state orelse blk: {
            const ptr = try a.create(AcUndoState);
            ptr.* = .{};
            created = true;
            break :blk ptr;
        };
        errdefer if (created) a.destroy(st);

        try st.stack.append(a, .{
            .classes_len = self.classes.items.len,
            .nodes_len = self.nodes.items.len,
            .child_pool_len = self.child_pool.items.len,
            .domains_len = self.domains.items.len,
            .live_nodes = self.live_nodes,
            .live_classes = self.live_classes,
            .clean = self.clean,
            .saved_worklist = saved_wl,
        });
        self.undo_state = st;
        return .{ .depth = st.stack.items.len };
    }

    pub inline fn checkpointDepth(self: *const AcEGraph) usize {
        return if (self.undo_state) |u| u.stack.items.len else 0;
    }

    /// Commits (accepts) all mutations since `token`, merging undo logs into any outer scope.
    pub noinline fn commitCheckpoint(self: *AcEGraph, token: CheckpointToken) Allocator.Error!void {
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
            try parent.uf_merges.ensureUnusedCapacity(a, top.uf_merges.items.len);
            try parent.saved_nodes.ensureUnusedCapacity(a, top.saved_nodes.count());
            try parent.saved_classes.ensureUnusedCapacity(a, top.saved_classes.count());

            for (top.uf_merges.items) |drop| {
                if (drop.index() < parent.classes_len) parent.uf_merges.appendAssumeCapacity(drop);
            }
            var nit = top.saved_nodes.iterator();
            while (nit.next()) |e| {
                if (e.key_ptr.* < parent.nodes_len and !parent.saved_nodes.contains(e.key_ptr.*)) {
                    parent.saved_nodes.putAssumeCapacity(e.key_ptr.*, e.value_ptr.*);
                }
            }
            var cit = top.saved_classes.iterator();
            while (cit.next()) |e| {
                if (e.key_ptr.* < parent.classes_len and !parent.saved_classes.contains(e.key_ptr.*)) {
                    parent.saved_classes.putAssumeCapacity(e.key_ptr.*, e.value_ptr.*);
                    e.value_ptr.* = .{ .alive = false, .nodes = &.{}, .parents = &.{}, .domain = .{} };
                }
            }
            top.deinit(a);
        }
    }

    /// Rolls back all mutations since `token` in O(delta) time (including AC flattening,
    /// identity/absorber collapses, unions, memo deduplication, and domain tightenings).
    pub noinline fn rollback(self: *AcEGraph, token: CheckpointToken) Allocator.Error!void {
        const a = self.allocator;
        const st = self.undo_state.?;
        std.debug.assert(token.depth >= 1 and token.depth <= st.stack.items.len);

        // Pre-reserve memo + class buffers + worklist before mutating so rollback is OOM-atomic!
        var max_wl: usize = 0;
        var extra_memo: usize = 0;
        var fi = st.stack.items.len;
        while (fi >= token.depth) : (fi -= 1) {
            const cp = &st.stack.items[fi - 1];
            max_wl = @max(max_wl, cp.saved_worklist.len);
            extra_memo += cp.saved_nodes.count() + (self.nodes.items.len -| cp.nodes_len);
            var cit = cp.saved_classes.iterator();
            while (cit.next()) |e| {
                const ci = e.key_ptr.*;
                if (ci < self.classes.items.len) {
                    try self.classes.items[ci].nodes.ensureTotalCapacity(a, e.value_ptr.nodes.len);
                    try self.classes.items[ci].parents.ensureTotalCapacity(a, e.value_ptr.parents.len);
                }
            }
        }
        try self.worklist.ensureTotalCapacity(a, max_wl);
        if (self.memo.slots.len == 0 or (self.memo.len + self.memo.tombstones + extra_memo + 1) * 3 > self.memo.slots.len * 2) {
            while (self.memo.slots.len == 0 or (self.memo.len + self.memo.tombstones + extra_memo + 1) * 3 > self.memo.slots.len * 2) {
                try self.growMemo();
            }
        }

        while (st.stack.items.len >= token.depth) {
            var cp = st.stack.pop().?;
            defer cp.deinit(a);

            // 1. Remove post-checkpoint alive nodes & mutated pre-checkpoint alive nodes from memo.
            for (cp.nodes_len..self.nodes.items.len) |ni_us| {
                const ni: u32 = @intCast(ni_us);
                if (self.nodes.items[ni].alive) self.memoRemoveNode(ni);
            }
            var nit1 = cp.saved_nodes.iterator();
            while (nit1.next()) |e| {
                const ni = e.key_ptr.*;
                if (self.nodes.items[ni].alive) self.memoRemoveNode(ni);
            }

            // 2. Restore UF parent pointers in reverse order & truncate newly created classes.
            var ui = cp.uf_merges.items.len;
            while (ui > 0) {
                ui -= 1;
                const drop = cp.uf_merges.items[ui];
                self.uf.parents.items[drop.index()] = drop;
            }
            self.uf.parents.shrinkRetainingCapacity(cp.classes_len);

            while (self.classes.items.len > cp.classes_len) {
                var dropped = self.classes.pop().?;
                dropped.nodes.deinit(a);
                dropped.parents.deinit(a);
            }
            self.nodes.shrinkRetainingCapacity(cp.nodes_len);
            self.child_pool.shrinkRetainingCapacity(cp.child_pool_len);
            self.domains.shrinkRetainingCapacity(cp.domains_len);

            // 3. Restore mutated pre-checkpoint StoredNodes and re-insert alive ones into memo.
            var nit2 = cp.saved_nodes.iterator();
            while (nit2.next()) |e| {
                const ni = e.key_ptr.*;
                self.nodes.items[ni] = e.value_ptr.*;
                if (e.value_ptr.alive) self.memoInsertAssumeCapacity(ni);
            }

            // 4. Restore mutated pre-checkpoint AcClasses & domains.
            var cit2 = cp.saved_classes.iterator();
            while (cit2.next()) |e| {
                const ci = e.key_ptr.*;
                const sc = e.value_ptr;
                const cls = &self.classes.items[ci];
                cls.alive = sc.alive;
                cls.nodes.clearRetainingCapacity();
                cls.nodes.appendSliceAssumeCapacity(sc.nodes);
                cls.parents.clearRetainingCapacity();
                cls.parents.appendSliceAssumeCapacity(sc.parents);
                if (ci < self.domains.items.len) self.domains.items[ci] = sc.domain;
            }

            // 5. Restore scalars & worklist.
            self.live_nodes = cp.live_nodes;
            self.live_classes = cp.live_classes;
            self.clean = cp.clean;
            self.worklist.clearRetainingCapacity();
            self.worklist.appendSliceAssumeCapacity(cp.saved_worklist);

            if (st.stack.items.len == 0) {
                st.deinit(a);
                a.destroy(st);
                self.undo_state = null;
                break;
            }
        }
    }

    /// Find a non-cyclic canonical AC node for `op` inside `class_id`, if any.
    /// Cyclic AC nodes (`child == class_id`) are skipped to guarantee termination.
    fn findFlattenableAcNode(self: *const AcEGraph, class_id: Id, op: u16, forbid_class: Id) ?u32 {
        const root = self.find(class_id);
        const cls = &self.classes.items[root.index()];
        for (cls.nodes.items) |ni| {
            const sn = self.nodes.items[ni];
            if (!sn.alive or !sn.node.is_ac or sn.node.op != op) continue;
            const ch = self.nodeChildren(ni);
            var cyclic = false;
            for (ch) |c| {
                const fc = self.find(c);
                if (fc == root or (forbid_class.isValid() and fc == forbid_class)) {
                    cyclic = true;
                    break;
                }
            }
            if (!cyclic) return ni;
        }
        return null;
    }

    /// Normalize raw arguments for a registered AC operator into `self.scratch`.
    /// Returns a direct collapsed `Id` if absorber/identity/singleton collapses the term,
    /// or `null` if `self.scratch` holds a canonical sorted slice of length >= 2.
    fn normalizeAcArgs(self: *AcEGraph, spec: AcOpSpec, raw_args: []const Id, forbid_class: Id) AcError!?Id {
        self.scratch.clearRetainingCapacity();
        const id_canon: ?Id = if (spec.identity) |id_val| self.find(id_val) else null;
        const abs_canon: ?Id = if (spec.absorber) |abs_val| self.find(abs_val) else null;

        // Flatten nested AC arguments via an explicit stack (zero recursion overflow).
        var pending: std.ArrayList(Id) = .empty;
        defer pending.deinit(self.allocator);
        try pending.ensureTotalCapacity(self.allocator, raw_args.len);
        for (raw_args) |arg| {
            if (arg.index() >= self.classes.items.len) return error.InvalidClass;
            pending.appendAssumeCapacity(self.find(arg));
        }

        // Guard total expansion against pathological cyclic graphs.
        var expansions: usize = 0;
        const max_expansions: usize = 4096;
        while (pending.pop()) |cur| {
            const c = self.find(cur);
            if (abs_canon) |abs| if (c == abs) return abs;
            if (id_canon) |idv| if (c == idv) continue;
            if (expansions < max_expansions) {
                if (self.findFlattenableAcNode(c, spec.op, forbid_class)) |ac_ni| {
                    const inner = self.nodeChildren(ac_ni);
                    try pending.ensureUnusedCapacity(self.allocator, inner.len);
                    for (inner) |ic| pending.appendAssumeCapacity(self.find(ic));
                    expansions += 1;
                    continue;
                }
            }
            try self.scratch.append(self.allocator, c);
        }

        if (self.scratch.items.len == 0) {
            return id_canon orelse error.MissingIdentity;
        }
        std.mem.sort(Id, self.scratch.items, {}, struct {
            fn less(_: void, a: Id, b: Id) bool {
                return @intFromEnum(a) < @intFromEnum(b);
            }
        }.less);
        if (spec.idempotent and self.scratch.items.len > 1) {
            var write: usize = 1;
            for (self.scratch.items[1..]) |item| {
                if (item != self.scratch.items[write - 1]) {
                    self.scratch.items[write] = item;
                    write += 1;
                }
            }
            self.scratch.shrinkRetainingCapacity(write);
        }
        if (self.scratch.items.len == 1) return self.scratch.items[0];
        return null;
    }

    fn insertCanonicalNode(self: *AcEGraph, op: u16, is_ac: bool, payload: i64, children: []const Id) Allocator.Error!Id {
        if (self.memoLookup(op, is_ac, payload, children)) |existing| {
            return self.find(self.nodes.items[existing].class_id);
        }
        const a = self.allocator;
        if (self.memo.slots.len == 0 or (self.memo.len + self.memo.tombstones + 1) * 3 > self.memo.slots.len * 2) {
            try self.growMemo();
        }
        try self.classes.ensureUnusedCapacity(a, 1);
        try self.nodes.ensureUnusedCapacity(a, 1);
        try self.child_pool.ensureUnusedCapacity(a, children.len);
        if (self.domain_hooks != null) try self.domains.ensureUnusedCapacity(a, 1);
        // Reserve parent slots on distinct child classes before mutating anything.
        for (children, 0..) |ch, ci| {
            if (std.mem.indexOfScalar(Id, children[0..ci], ch) == null) {
                try self.recordClassUndo(@intCast(ch.index()));
                try self.classes.items[ch.index()].parents.ensureUnusedCapacity(a, 1);
            }
        }
        var cls = AcClass{ .id = Id.fromIndex(self.uf.len()) };
        const node_idx: u32 = @intCast(self.nodes.items.len);
        try cls.nodes.append(a, node_idx);
        errdefer cls.nodes.deinit(a);
        const domain_val: AcDomainData = if (self.domain_hooks) |hooks|
            hooks.make(hooks.ctx, self, op, is_ac, payload, children)
        else
            .{};
        const new_id = try self.uf.makeSet(a);

        const c_start: u32 = @intCast(self.child_pool.items.len);
        self.child_pool.appendSliceAssumeCapacity(children);
        self.nodes.appendAssumeCapacity(.{
            .node = .{
                .op = op,
                .is_ac = is_ac,
                .child_start = c_start,
                .child_len = @intCast(children.len),
                .payload = payload,
            },
            .class_id = new_id,
            .alive = true,
        });
        self.classes.appendAssumeCapacity(cls);
        if (self.domain_hooks != null) self.domains.appendAssumeCapacity(domain_val);
        self.memoInsertAssumeCapacity(node_idx);
        for (children, 0..) |ch, ci| {
            if (std.mem.indexOfScalar(Id, children[0..ci], ch) == null) {
                self.classes.items[ch.index()].parents.appendAssumeCapacity(node_idx);
            }
        }
        self.live_nodes += 1;
        self.live_classes += 1;
        return new_id;
    }

    /// Add a regular (or AC, if `op` is registered in `registry`) e-node.
    pub fn add(self: *AcEGraph, op: u16, payload: i64, children: []const Id) AcError!Id {
        if (self.registry.get(op)) |spec| {
            if (payload == 0) {
                if (try self.normalizeAcArgs(spec, children, Id.invalid)) |collapsed| return collapsed;
                return try self.insertCanonicalNode(op, true, 0, self.scratch.items);
            }
        }
        self.scratch.clearRetainingCapacity();
        try self.scratch.ensureTotalCapacity(self.allocator, children.len);
        for (children) |ch| {
            if (ch.index() >= self.classes.items.len) return error.InvalidClass;
            self.scratch.appendAssumeCapacity(self.find(ch));
        }
        return try self.insertCanonicalNode(op, false, payload, self.scratch.items);
    }

    pub fn addLeaf(self: *AcEGraph, op: u16, payload: i64) AcError!Id {
        return self.add(op, payload, &.{});
    }

    pub fn addAc(self: *AcEGraph, op: u16, args: []const Id) AcError!Id {
        const spec = self.registry.get(op) orelse return self.add(op, 0, args);
        if (try self.normalizeAcArgs(spec, args, Id.invalid)) |collapsed| return collapsed;
        return try self.insertCanonicalNode(op, true, 0, self.scratch.items);
    }

    pub fn union_(self: *AcEGraph, a_id: Id, b_id: Id) AcError!bool {
        if (a_id.index() >= self.classes.items.len or b_id.index() >= self.classes.items.len) return error.InvalidClass;
        const ra = self.find(a_id);
        const rb = self.find(b_id);
        if (ra == rb) return false;
        const keep = if (@intFromEnum(ra) < @intFromEnum(rb)) ra else rb;
        const drop = if (keep == ra) rb else ra;

        const a = self.allocator;
        if (self.undo_state != null) {
            try self.recordClassUndo(@intCast(keep.index()));
            try self.recordClassUndo(@intCast(drop.index()));
            try self.recordUfMergeUndo(drop);
            for (self.classes.items[drop.index()].nodes.items) |ni| {
                try self.recordNodeUndo(ni);
            }
        }
        const drop_cls = &self.classes.items[drop.index()];
        const keep_cls = &self.classes.items[keep.index()];
        try keep_cls.nodes.ensureUnusedCapacity(a, drop_cls.nodes.items.len);
        try keep_cls.parents.ensureUnusedCapacity(a, drop_cls.parents.items.len);
        try self.worklist.ensureUnusedCapacity(a, 1);

        _ = self.uf.unionRoots(keep, drop);
        for (drop_cls.nodes.items) |ni| {
            self.nodes.items[ni].class_id = keep;
            keep_cls.nodes.appendAssumeCapacity(ni);
        }
        drop_cls.nodes.clearRetainingCapacity();
        for (drop_cls.parents.items) |pni| {
            keep_cls.parents.appendAssumeCapacity(pni);
        }
        drop_cls.parents.clearRetainingCapacity();
        drop_cls.alive = false;
        self.live_classes -= 1;
        if (self.domain_hooks) |hooks| {
            _ = hooks.merge(hooks.ctx, &self.domains.items[keep.index()], self.domains.items[drop.index()]);
        }
        self.worklist.appendAssumeCapacity(keep);
        self.clean = false;
        return true;
    }

    /// Restore full congruence + AC canonicalization (flattening, identity/absorber
    /// collapse, idempotent dedup, sorted canonicalization, and memo deduplication).
    pub fn rebuild(self: *AcEGraph) AcError!usize {
        if (self.clean and self.worklist.items.len == 0) return 0;
        const a = self.allocator;
        var merges: usize = 0;

        // Iteratively re-normalize parents of merged classes until fixpoint.
        var affected_parents: std.ArrayList(u32) = .empty;
        defer affected_parents.deinit(a);
        var pending_unions: std.ArrayList([2]Id) = .empty;
        defer pending_unions.deinit(a);
        var temp_children: std.ArrayList(Id) = .empty;
        defer temp_children.deinit(a);

        while (self.worklist.items.len != 0) {
            affected_parents.clearRetainingCapacity();
            for (self.worklist.items) |raw_id| {
                const cid = self.find(raw_id);
                const cls = &self.classes.items[cid.index()];
                try affected_parents.appendSlice(a, cls.parents.items);
                // Also re-check AC nodes inside `cid` itself in case their children merged.
                try affected_parents.appendSlice(a, cls.nodes.items);
            }
            self.worklist.clearRetainingCapacity();

            // Sort & deduplicate affected parent node indices for deterministic repair.
            std.mem.sort(u32, affected_parents.items, {}, std.sort.asc(u32));
            var unique_len: usize = 0;
            for (affected_parents.items) |ni| {
                if (unique_len == 0 or affected_parents.items[unique_len - 1] != ni) {
                    affected_parents.items[unique_len] = ni;
                    unique_len += 1;
                }
            }
            affected_parents.shrinkRetainingCapacity(unique_len);

            pending_unions.clearRetainingCapacity();
            for (affected_parents.items) |ni| {
                const sn = self.nodes.items[ni];
                if (!sn.alive) continue;
                const owner = self.find(sn.class_id);
                const old_ch = self.nodeChildren(ni);
                temp_children.clearRetainingCapacity();
                try temp_children.appendSlice(a, old_ch);

                if (sn.node.is_ac) {
                    const spec = self.registry.get(sn.node.op).?;
                    if (try self.normalizeAcArgs(spec, temp_children.items, owner)) |collapsed| {
                        // Absorber / identity / singleton collapse!
                        if (self.find(collapsed) != owner) {
                            try pending_unions.append(a, .{ owner, self.find(collapsed) });
                        }
                        try self.recordNodeUndo(ni);
                        self.nodes.items[ni].alive = false;
                        self.live_nodes -= 1;
                        continue;
                    }
                    const norm = self.scratch.items;
                    if (!std.mem.eql(Id, old_ch, norm)) {
                        try self.recordNodeUndo(ni);
                        const c_start: u32 = @intCast(self.child_pool.items.len);
                        try self.child_pool.appendSlice(a, norm);
                        self.nodes.items[ni].node.child_start = c_start;
                        self.nodes.items[ni].node.child_len = @intCast(norm.len);
                        for (norm, 0..) |ch, ci| {
                            if (std.mem.indexOfScalar(Id, norm[0..ci], ch) == null) {
                                try self.recordClassUndo(@intCast(ch.index()));
                                try self.classes.items[ch.index()].parents.append(a, ni);
                            }
                        }
                    }
                } else {
                    var changed = false;
                    for (temp_children.items) |*ch| {
                        const fc = self.find(ch.*);
                        if (fc != ch.*) {
                            ch.* = fc;
                            changed = true;
                        }
                    }
                    if (changed) {
                        try self.recordNodeUndo(ni);
                        const c_start: u32 = @intCast(self.child_pool.items.len);
                        try self.child_pool.appendSlice(a, temp_children.items);
                        self.nodes.items[ni].node.child_start = c_start;
                        self.nodes.items[ni].node.child_len = @intCast(temp_children.items.len);
                        for (temp_children.items, 0..) |ch, ci| {
                            if (std.mem.indexOfScalar(Id, temp_children.items[0..ci], ch) == null) {
                                try self.recordClassUndo(@intCast(ch.index()));
                                try self.classes.items[ch.index()].parents.append(a, ni);
                            }
                        }
                    }
                }
            }

            // Rebuild canonical memo & merge congruent / duplicate nodes across live classes.
            self.memo.clearRetainingCapacity();
            while (self.memo.slots.len == 0 or (self.live_nodes + 1) * 3 > self.memo.slots.len * 2) {
                try self.growMemo();
            }
            for (self.classes.items, 0..) |*cls, ci| {
                if (!cls.alive) continue;
                var w: usize = 0;
                for (cls.nodes.items) |ni| {
                    if (!self.nodes.items[ni].alive) continue;
                    const n = self.nodes.items[ni].node;
                    const ch = self.child_pool.items[n.child_start .. n.child_start + n.child_len];
                    if (self.memoLookup(n.op, n.is_ac, n.payload, ch)) |other| {
                        const other_cls = self.find(self.nodes.items[other].class_id);
                        const my_cls = self.find(cls.id);
                        if (other_cls != my_cls) {
                            try pending_unions.append(a, .{ my_cls, other_cls });
                        }
                        // Deduplicate identical node inside the same class (or after merge).
                        try self.recordNodeUndo(ni);
                        self.nodes.items[ni].alive = false;
                        self.live_nodes -= 1;
                    } else {
                        self.memoInsertAssumeCapacity(ni);
                        if (w != cls.nodes.items.len) {
                            if (cls.nodes.items[w] != ni) try self.recordClassUndo(@intCast(ci));
                        }
                        cls.nodes.items[w] = ni;
                        w += 1;
                    }
                }
                if (w != cls.nodes.items.len) {
                    try self.recordClassUndo(@intCast(ci));
                    cls.nodes.shrinkRetainingCapacity(w);
                }
            }

            for (pending_unions.items) |pair| {
                if (try self.union_(pair[0], pair[1])) merges += 1;
            }
        }

        // Compact dead parent references on live classes to keep memory bounded.
        for (self.classes.items, 0..) |*cls, ci| {
            if (!cls.alive) continue;
            var any_dead = false;
            for (cls.parents.items) |pni| {
                if (!self.nodes.items[pni].alive) {
                    any_dead = true;
                    break;
                }
            }
            if (!any_dead) continue;
            try self.recordClassUndo(@intCast(ci));
            var w: usize = 0;
            for (cls.parents.items) |pni| {
                if (self.nodes.items[pni].alive) {
                    cls.parents.items[w] = pni;
                    w += 1;
                }
            }
            cls.parents.shrinkRetainingCapacity(w);
        }
        // Propagate live semilattice domain tightening upwards to fixpoint.
        if (self.domain_hooks) |hooks| {
            var d_changed = true;
            var d_iters: usize = 0;
            while (d_changed and d_iters < 64) : (d_iters += 1) {
                d_changed = false;
                for (self.classes.items, 0..) |cls, ci| {
                    if (!cls.alive) continue;
                    for (cls.nodes.items) |ni| {
                        const sn = self.nodes.items[ni];
                        if (!sn.alive) continue;
                        const ch = self.nodeChildren(ni);
                        const cand = hooks.make(hooks.ctx, self, sn.node.op, sn.node.is_ac, sn.node.payload, ch);
                        var trial = self.domains.items[ci];
                        const dm = hooks.merge(hooks.ctx, &trial, cand);
                        if (dm.a_changed) {
                            try self.recordClassUndo(@intCast(ci));
                            self.domains.items[ci] = trial;
                            d_changed = true;
                        }
                    }
                }
            }
        }
        self.clean = true;
        return merges;
    }

    /// Fold constant leaves (identified by `const_op`) inside every canonical AC node
    /// for `ac_op` in a single O(total_ac_children) pass, using `fold_fn(a, b) -> i64`.
    pub fn foldAcConstants(
        self: *AcEGraph,
        ac_op: u16,
        const_op: u16,
        fold_fn: *const fn (i64, i64) i64,
    ) AcError!usize {
        if (!self.clean) _ = try self.rebuild();
        const a = self.allocator;
        const n_classes = self.classes.items.len;
        const class_const = try a.alloc(?i64, n_classes);
        defer a.free(class_const);
        @memset(class_const, null);
        for (self.classes.items, 0..) |cls, ci| {
            if (!cls.alive) continue;
            for (cls.nodes.items) |ni| {
                const n = self.nodes.items[ni].node;
                if (!n.is_ac and n.op == const_op and n.child_len == 0) {
                    class_const[ci] = n.payload;
                    break;
                }
            }
        }

        var merges: usize = 0;
        var rest_args: std.ArrayList(Id) = .empty;
        defer rest_args.deinit(a);
        const snap_nodes = self.nodes.items.len;
        for (0..snap_nodes) |ni_usize| {
            const ni: u32 = @intCast(ni_usize);
            const sn = self.nodes.items[ni];
            if (!sn.alive or !sn.node.is_ac or sn.node.op != ac_op) continue;
            const ch = self.nodeChildren(ni);
            var const_count: usize = 0;
            var acc: i64 = 0;
            rest_args.clearRetainingCapacity();
            for (ch) |c| {
                const fc = self.find(c);
                if (class_const[fc.index()]) |val| {
                    acc = if (const_count == 0) val else fold_fn(acc, val);
                    const_count += 1;
                } else {
                    try rest_args.append(a, fc);
                }
            }
            if (const_count < 2) continue;
            const folded_leaf = try self.addLeaf(const_op, acc);
            try rest_args.append(a, folded_leaf);
            const replacement = try self.addAc(ac_op, rest_args.items);
            if (try self.union_(sn.class_id, replacement)) merges += 1;
        }
        if (merges > 0) merges += try self.rebuild();
        return merges;
    }

    /// Import canonical classes from a standard binary `EGraph(DynNode, NoAnalysis)`,
    /// automatically flattening binary trees of registered AC operators into O(1) n-ary multisets.
    pub fn importFromBinaryEGraph(
        self: *AcEGraph,
        src: *const EGraph(DynNode, NoAnalysis),
        roots: []const Id,
    ) AcError![]Id {
        if (!src.clean) return error.InvalidClass;
        const a = self.allocator;
        const values = src.classValues();
        const mapped_slot = try a.alloc(?Id, values.len);
        defer a.free(mapped_slot);
        @memset(mapped_slot, null);

        var child_buf: [4]Id = undefined;
        var progress = true;
        while (progress) {
            progress = false;
            for (values, 0..) |cls, slot| {
                for (cls.nodes.items) |dn| {
                    var ready = true;
                    const ch = dn.children();
                    for (ch, 0..) |c, ci| {
                        const cs = src.classSlot(c) orelse return error.InvalidClass;
                        if (mapped_slot[cs]) |ac_id| {
                            child_buf[ci] = ac_id;
                        } else {
                            ready = false;
                            break;
                        }
                    }
                    if (!ready) continue;
                    const added = try self.add(dn.op, dn.payload, child_buf[0..ch.len]);
                    if (mapped_slot[slot]) |prev| {
                        _ = try self.union_(prev, added);
                    } else {
                        mapped_slot[slot] = added;
                        progress = true;
                    }
                }
            }
        }
        _ = try self.rebuild();

        const out_roots = try a.alloc(Id, roots.len);
        errdefer a.free(out_roots);
        for (roots, 0..) |r, i| {
            const cs = src.classSlot(r) orelse return error.InvalidClass;
            out_roots[i] = self.find(mapped_slot[cs] orelse return error.InvalidClass);
        }
        return out_roots;
    }

    /// Reify an `AcEGraph` into a standard binary `EGraph(DynNode, NoAnalysis)` (each
    /// n-ary AC node becomes a left-associated binary chain) and return mapped root IDs.
    pub fn exportToBinaryEGraph(
        self: *const AcEGraph,
        allocator: Allocator,
        roots: []const Id,
        out_eg: *EGraph(DynNode, NoAnalysis),
    ) AcError![]Id {
        if (!self.clean) return error.InvalidClass;
        const n_classes = self.classes.items.len;
        const class_rep = try allocator.alloc(?Id, n_classes);
        defer allocator.free(class_rep);
        @memset(class_rep, null);

        // Iteratively emit all acyclic nodes bottom-up until every reachable class has a rep.
        var progress = true;
        while (progress) {
            progress = false;
            for (self.classes.items, 0..) |cls, ci| {
                if (!cls.alive) continue;
                for (cls.nodes.items) |ni| {
                    const sn = self.nodes.items[ni];
                    if (!sn.alive) continue;
                    const ch = self.nodeChildren(ni);
                    var ready = true;
                    for (ch) |c| {
                        if (class_rep[self.find(c).index()] == null) {
                            ready = false;
                            break;
                        }
                    }
                    if (!ready) continue;
                    var emitted: Id = undefined;
                    if (sn.node.is_ac) {
                        var acc = class_rep[self.find(ch[0]).index()].?;
                        for (ch[1..]) |c| {
                            var dn = DynNode{ .op = sn.node.op, .payload = 0, .arity = 2 };
                            dn.children_buf[0] = acc;
                            dn.children_buf[1] = class_rep[self.find(c).index()].?;
                            acc = try out_eg.add(dn);
                        }
                        emitted = acc;
                    } else {
                        if (ch.len > 4) return error.InvalidArity;
                        var dn = DynNode{ .op = sn.node.op, .payload = sn.node.payload, .arity = @intCast(ch.len) };
                        for (ch, 0..) |c, idx| dn.children_buf[idx] = class_rep[self.find(c).index()].?;
                        emitted = try out_eg.add(dn);
                    }
                    if (class_rep[ci]) |prev| {
                        if (out_eg.find(prev) != out_eg.find(emitted)) {
                            _ = try out_eg.union_(prev, emitted);
                        }
                    } else {
                        class_rep[ci] = emitted;
                        progress = true;
                    }
                }
            }
        }
        _ = try out_eg.rebuild();

        const mapped = try allocator.alloc(Id, roots.len);
        errdefer allocator.free(mapped);
        for (roots, 0..) |r, i| {
            if (r.index() >= n_classes) return error.InvalidClass;
            mapped[i] = out_eg.find(class_rep[self.find(r).index()] orelse return error.InvalidClass);
        }
        return mapped;
    }
};

// ============================================================================
// Subset-Multiset AC Pattern Matching & Rewriting
// ============================================================================

pub const max_ac_vars: usize = 16;

pub const AcPatNode = union(enum) {
    /// Variable binding a single e-class `Id` (or an AC remainder slice when referenced
    /// as `rest_var` in an `.ac` pattern node).
    variable: u16,
    /// Ordered regular node; `payload == null` matches any payload.
    regular: struct {
        op: u16,
        payload: ?i64 = null,
        children: []const u32 = &.{},
    },
    /// Associative-commutative multiset node matching `args` as a sub-multiset.
    /// If `rest_var` is non-null, unmatched elements bind to `rest_var`.
    ac: struct {
        op: u16,
        args: []const u32,
        rest_var: ?u16 = null,
    },
};

pub const AcPattern = struct {
    /// Topological node array; the last element is the pattern root.
    nodes: []const AcPatNode,

    pub fn fromSlice(nodes: []const AcPatNode) AcPattern {
        return .{ .nodes = nodes };
    }
};

pub const AcMatch = struct {
    root_id: Id,
    /// Single-class variable bindings (`Id.invalid` if unbound).
    vars: [max_ac_vars]Id = .{Id.invalid} ** max_ac_vars,
    /// Optional AC remainder binding (`rest_var` -> slice of remaining canonical Ids).
    rest_var: ?u16 = null,
    rest_op: u16 = 0,
    rest_items: []Id = &.{},

    pub fn deinit(self: *AcMatch, allocator: Allocator) void {
        if (self.rest_items.len != 0) allocator.free(self.rest_items);
        self.* = undefined;
    }
};

pub const AcRewrite = struct {
    name: []const u8,
    lhs: AcPattern,
    rhs: AcPattern,
    /// Optional condition evaluated before RHS instantiation.
    condition: ?*const fn (ctx: ?*const anyopaque, eg: *const AcEGraph, m: *const AcMatch) bool = null,
    ctx: ?*const anyopaque = null,
};

pub const AcRunnerConfig = struct {
    iter_limit: usize = 30,
    node_limit: usize = 50_000,
    /// Per-AC-node match cap to prevent combinatorial blowup on unconstrained k-way patterns.
    max_matches_per_node: usize = 256,
};

pub const AcRunReport = struct {
    saturated: bool = false,
    iterations: usize = 0,
    total_matches: usize = 0,
    total_merges: usize = 0,
    domain_pruned_matches: usize = 0,
    final_nodes: usize = 0,
    final_classes: usize = 0,
};

fn patternSpecificity(pat: AcPattern, node_idx: u32) u32 {
    return switch (pat.nodes[node_idx]) {
        .variable => 1,
        .regular => |r| 10 + @as(u32, @intCast(r.children.len)) + (if (r.payload != null) @as(u32, 5) else 0),
        .ac => |a| 8 + @as(u32, @intCast(a.args.len)),
    };
}

const Cont = struct {
    ptr: *const anyopaque,
    call: *const fn (ptr: *const anyopaque, m: *Matcher, vars: *[max_ac_vars]Id, rv: ?u16, rop: u16, ritems: []const Id) AcError!void,
};

const Matcher = struct {
    eg: *const AcEGraph,
    pat: AcPattern,
    allocator: Allocator,
    out: *std.ArrayList(AcMatch),
    max_per_node: usize,
    node_matches: usize = 0,

    fn matchClass(
        self: *Matcher,
        pat_idx: u32,
        class_id: Id,
        vars: *[max_ac_vars]Id,
        rest_var: ?u16,
        rest_op: u16,
        rest_items: []const Id,
        cont: Cont,
    ) AcError!void {
        const root = self.eg.find(class_id);
        switch (self.pat.nodes[pat_idx]) {
            .variable => |v| {
                if (v >= max_ac_vars) return error.InvalidPattern;
                if (vars[v].isValid()) {
                    if (self.eg.find(vars[v]) != root) return;
                    try cont.call(cont.ptr, self, vars, rest_var, rest_op, rest_items);
                } else {
                    vars[v] = root;
                    defer vars[v] = Id.invalid;
                    try cont.call(cont.ptr, self, vars, rest_var, rest_op, rest_items);
                }
            },
            .regular => |reg| {
                const cls = &self.eg.classes.items[root.index()];
                for (cls.nodes.items) |ni| {
                    if (self.max_per_node != 0 and self.node_matches >= self.max_per_node) return;
                    const sn = self.eg.nodes.items[ni];
                    if (!sn.alive or sn.node.is_ac or sn.node.op != reg.op or sn.node.child_len != reg.children.len) continue;
                    if (reg.payload) |p| if (sn.node.payload != p) continue;
                    const ch = self.eg.nodeChildren(ni);
                    try self.matchRegularChildren(reg.children, ch, 0, vars, rest_var, rest_op, rest_items, cont);
                }
            },
            .ac => |ac_pat| {
                const cls = &self.eg.classes.items[root.index()];
                for (cls.nodes.items) |ni| {
                    if (self.max_per_node != 0 and self.node_matches >= self.max_per_node) return;
                    const sn = self.eg.nodes.items[ni];
                    if (!sn.alive or !sn.node.is_ac or sn.node.op != ac_pat.op) continue;
                    const multiset = self.eg.nodeChildren(ni);
                    if (ac_pat.rest_var == null) {
                        if (multiset.len != ac_pat.args.len) continue;
                    } else {
                        if (multiset.len < ac_pat.args.len) continue;
                        if (multiset.len == ac_pat.args.len) {
                            const spec = self.eg.registry.get(ac_pat.op);
                            if (spec == null or spec.?.identity == null) continue;
                        }
                    }
                    // Order pattern args most-constrained first (non-variables before variables)
                    // so bound variables probe the sorted multiset in O(log m) binary search!
                    var order_buf: [16]u32 = undefined;
                    if (ac_pat.args.len > order_buf.len) return error.InvalidPattern;
                    const order = order_buf[0..ac_pat.args.len];
                    for (ac_pat.args, 0..) |pa, i| order[i] = pa;
                    std.mem.sort(u32, order, self.pat, struct {
                        fn greater(p: AcPattern, a_idx: u32, b_idx: u32) bool {
                            return patternSpecificity(p, a_idx) > patternSpecificity(p, b_idx);
                        }
                    }.greater);

                    const used = try self.allocator.alloc(bool, multiset.len);
                    defer self.allocator.free(used);
                    @memset(used, false);
                    try self.matchAcSubset(ac_pat.op, ac_pat.rest_var, order, 0, multiset, used, vars, cont);
                }
            },
        }
    }

    fn matchRegularChildren(
        self: *Matcher,
        pat_children: []const u32,
        node_children: []const Id,
        pos: usize,
        vars: *[max_ac_vars]Id,
        rest_var: ?u16,
        rest_op: u16,
        rest_items: []const Id,
        cont: Cont,
    ) AcError!void {
        if (pos == pat_children.len) {
            try cont.call(cont.ptr, self, vars, rest_var, rest_op, rest_items);
            return;
        }
        const RegFrame = struct {
            pat_children: []const u32,
            node_children: []const Id,
            pos: usize,
            outer: Cont,
            fn next(ptr: *const anyopaque, m: *Matcher, v: *[max_ac_vars]Id, rv: ?u16, rop: u16, ritems: []const Id) AcError!void {
                const f: *const @This() = @ptrCast(@alignCast(ptr));
                try m.matchRegularChildren(f.pat_children, f.node_children, f.pos + 1, v, rv, rop, ritems, f.outer);
            }
        };
        const frame = RegFrame{
            .pat_children = pat_children,
            .node_children = node_children,
            .pos = pos,
            .outer = cont,
        };
        try self.matchClass(
            pat_children[pos],
            node_children[pos],
            vars,
            rest_var,
            rest_op,
            rest_items,
            .{ .ptr = &frame, .call = RegFrame.next },
        );
    }

    fn matchAcSubset(
        self: *Matcher,
        ac_op: u16,
        ac_rest_var: ?u16,
        ordered_args: []const u32,
        arg_pos: usize,
        multiset: []const Id,
        used: []bool,
        vars: *[max_ac_vars]Id,
        cont: Cont,
    ) AcError!void {
        if (self.max_per_node != 0 and self.node_matches >= self.max_per_node) return;
        if (arg_pos == ordered_args.len) {
            if (ac_rest_var) |rv| {
                if (rv >= max_ac_vars) return error.InvalidPattern;
                var rem_count: usize = 0;
                for (used) |u| if (!u) {
                    rem_count += 1;
                };
                if (rem_count == 0) {
                    const spec = self.eg.registry.get(ac_op).?;
                    const id_elem = self.eg.find(spec.identity.?);
                    const single = [_]Id{id_elem};
                    try cont.call(cont.ptr, self, vars, rv, ac_op, &single);
                } else {
                    const rem = try self.allocator.alloc(Id, rem_count);
                    defer self.allocator.free(rem);
                    var w: usize = 0;
                    for (multiset, 0..) |elem, i| {
                        if (!used[i]) {
                            rem[w] = elem;
                            w += 1;
                        }
                    }
                    try cont.call(cont.ptr, self, vars, rv, ac_op, rem);
                }
            } else {
                try cont.call(cont.ptr, self, vars, null, 0, &.{});
            }
            return;
        }

        const p_idx = ordered_args[arg_pos];
        // Fast O(log m) binary search when matching an ALREADY-BOUND variable!
        if (self.pat.nodes[p_idx] == .variable) {
            const v = self.pat.nodes[p_idx].variable;
            if (v >= max_ac_vars) return error.InvalidPattern;
            if (vars[v].isValid()) {
                const target = self.eg.find(vars[v]);
                var lo: usize = 0;
                var hi: usize = multiset.len;
                while (lo < hi) {
                    const mid = lo + (hi - lo) / 2;
                    if (@intFromEnum(multiset[mid]) < @intFromEnum(target)) lo = mid + 1 else hi = mid;
                }
                while (lo < multiset.len and multiset[lo] == target) : (lo += 1) {
                    if (!used[lo]) {
                        used[lo] = true;
                        defer used[lo] = false;
                        try self.matchAcSubset(ac_op, ac_rest_var, ordered_args, arg_pos + 1, multiset, used, vars, cont);
                        // All remaining unused copies of `target` are interchangeable.
                        return;
                    }
                }
                return;
            }
        }

        const AcFrame = struct {
            ac_op: u16,
            ac_rest_var: ?u16,
            ordered_args: []const u32,
            arg_pos: usize,
            multiset: []const Id,
            used: []bool,
            outer: Cont,
            fn next(ptr: *const anyopaque, m: *Matcher, v: *[max_ac_vars]Id, _: ?u16, _: u16, _: []const Id) AcError!void {
                const f: *const @This() = @ptrCast(@alignCast(ptr));
                try m.matchAcSubset(f.ac_op, f.ac_rest_var, f.ordered_args, f.arg_pos + 1, f.multiset, f.used, v, f.outer);
            }
        };
        const frame = AcFrame{
            .ac_op = ac_op,
            .ac_rest_var = ac_rest_var,
            .ordered_args = ordered_args,
            .arg_pos = arg_pos,
            .multiset = multiset,
            .used = used,
            .outer = cont,
        };

        for (multiset, 0..) |elem, i| {
            if (self.max_per_node != 0 and self.node_matches >= self.max_per_node) return;
            if (used[i]) continue;
            // Deduplicate identical adjacent elements in sorted multiset at this recursion level.
            if (i > 0 and multiset[i] == multiset[i - 1] and !used[i - 1]) continue;
            used[i] = true;
            defer used[i] = false;
            try self.matchClass(
                p_idx,
                elem,
                vars,
                null,
                0,
                &.{},
                .{ .ptr = &frame, .call = AcFrame.next },
            );
        }
    }
};

pub fn searchAcPattern(
    allocator: Allocator,
    eg: *const AcEGraph,
    pat: AcPattern,
    max_matches_per_node: usize,
    out: *std.ArrayList(AcMatch),
) AcError!void {
    if (pat.nodes.len == 0) return error.InvalidPattern;
    const root_pat: u32 = @intCast(pat.nodes.len - 1);
    var matcher = Matcher{
        .eg = eg,
        .pat = pat,
        .allocator = allocator,
        .out = out,
        .max_per_node = max_matches_per_node,
    };

    const EmitFrame = struct {
        root_id: Id,
        fn next(ptr: *const anyopaque, m: *Matcher, v: *[max_ac_vars]Id, rv: ?u16, rop: u16, ritems: []const Id) AcError!void {
            const f: *const @This() = @ptrCast(@alignCast(ptr));
            const copy: []Id = if (ritems.len != 0) try m.allocator.dupe(Id, ritems) else &.{};
            errdefer if (copy.len != 0) m.allocator.free(copy);
            try m.out.append(m.allocator, .{
                .root_id = f.root_id,
                .vars = v.*,
                .rest_var = rv,
                .rest_op = rop,
                .rest_items = copy,
            });
            m.node_matches += 1;
        }
    };

    for (eg.classes.items) |cls| {
        if (!cls.alive) continue;
        matcher.node_matches = 0;
        var vars: [max_ac_vars]Id = .{Id.invalid} ** max_ac_vars;
        const emit = EmitFrame{ .root_id = cls.id };
        try matcher.matchClass(root_pat, cls.id, &vars, null, 0, &.{}, .{ .ptr = &emit, .call = EmitFrame.next });
    }
}

pub fn instantiateAcPattern(eg: *AcEGraph, pat: AcPattern, m: *const AcMatch) AcError!Id {
    if (pat.nodes.len == 0) return error.InvalidPattern;
    const a = eg.allocator;
    const built = try a.alloc(Id, pat.nodes.len);
    defer a.free(built);
    var args_buf: std.ArrayList(Id) = .empty;
    defer args_buf.deinit(a);

    for (pat.nodes, 0..) |pn, idx| {
        built[idx] = switch (pn) {
            .variable => |v| blk: {
                if (v >= max_ac_vars) return error.InvalidPattern;
                if (m.rest_var != null and m.rest_var.? == v) {
                    if (m.rest_items.len == 0) return error.InvalidPattern;
                    if (m.rest_items.len == 1) break :blk eg.find(m.rest_items[0]);
                    break :blk try eg.addAc(m.rest_op, m.rest_items);
                }
                if (!m.vars[v].isValid()) return error.InvalidPattern;
                break :blk eg.find(m.vars[v]);
            },
            .regular => |reg| blk: {
                args_buf.clearRetainingCapacity();
                try args_buf.ensureTotalCapacity(a, reg.children.len);
                for (reg.children) |ci| {
                    if (ci >= idx) return error.InvalidPattern;
                    args_buf.appendAssumeCapacity(built[ci]);
                }
                break :blk try eg.add(reg.op, reg.payload orelse 0, args_buf.items);
            },
            .ac => |ac_pat| blk: {
                args_buf.clearRetainingCapacity();
                for (ac_pat.args) |ci| {
                    if (ci >= idx) return error.InvalidPattern;
                    try args_buf.append(a, built[ci]);
                }
                if (ac_pat.rest_var) |rv| {
                    if (m.rest_var != null and m.rest_var.? == rv) {
                        try args_buf.appendSlice(a, m.rest_items);
                    } else if (rv < max_ac_vars and m.vars[rv].isValid()) {
                        try args_buf.append(a, eg.find(m.vars[rv]));
                    } else return error.InvalidPattern;
                }
                break :blk try eg.addAc(ac_pat.op, args_buf.items);
            },
        };
    }
    return built[pat.nodes.len - 1];
}

pub const AcRunner = struct {
    config: AcRunnerConfig = .{},

    pub fn init(config: AcRunnerConfig) AcRunner {
        return .{ .config = config };
    }

    pub fn run(self: AcRunner, eg: *AcEGraph, rules: []const AcRewrite) AcError!AcRunReport {
        if (!eg.clean) _ = try eg.rebuild();
        const a = eg.allocator;
        var report = AcRunReport{};

        const rule_matches = try a.alloc(std.ArrayList(AcMatch), rules.len);
        for (rule_matches) |*list| list.* = .empty;
        defer {
            for (rule_matches) |*list| {
                for (list.items) |*m| m.deinit(a);
                list.deinit(a);
            }
            a.free(rule_matches);
        }

        for (0..self.config.iter_limit) |_| {
            report.iterations += 1;
            for (rule_matches, 0..) |*list, ri| {
                for (list.items) |*m| m.deinit(a);
                list.clearRetainingCapacity();
                try searchAcPattern(a, eg, rules[ri].lhs, self.config.max_matches_per_node, list);
                report.total_matches += list.items.len;
            }

            var iter_merges: usize = 0;
            var hit_limit = false;
            for (rule_matches, 0..) |list, ri| {
                const rule = rules[ri];
                for (list.items) |*m| {
                    if (self.config.node_limit != 0 and eg.nodeCount() >= self.config.node_limit) {
                        hit_limit = true;
                        break;
                    }
                    if (rule.condition) |cond| {
                        if (!cond(rule.ctx, eg, m)) {
                            report.domain_pruned_matches += 1;
                            continue;
                        }
                    }
                    const rhs_id = try instantiateAcPattern(eg, rule.rhs, m);
                    if (try eg.union_(m.root_id, rhs_id)) iter_merges += 1;
                }
                if (hit_limit) break;
            }
            iter_merges += try eg.rebuild();
            report.total_merges += iter_merges;
            if (iter_merges == 0 and !hit_limit) {
                report.saturated = true;
                break;
            }
            if (hit_limit) break;
        }
        report.final_nodes = eg.nodeCount();
        report.final_classes = eg.classCount();
        return report;
    }
};

// ============================================================================
// Exact DAG Extraction over AcEGraph (Balanced Binary vs Fused N-Ary AC Trees)
// ============================================================================

pub const AcExtractConfig = struct {
    /// Maximum exact BnB states over shared e-classes (0 = unlimited).
    state_budget: usize = 100_000,
};

pub const AcTableCost = struct {
    op_costs: []const f64 = &.{},
    /// Optional per-op cost for a fused n-ary AC kernel (when `max_fused_arity >= 2`).
    /// Cost of a fused k-ary op is `fused_base_cost` (cheaper than `(k-1) * binary_cost`
    /// when hardware supports fused reductions/concats).
    fused_op_costs: []const f64 = &.{},
    max_fused_arity: u32 = 1,
    default_cost: f64 = 1.0,

    pub fn nodeCost(self: *const @This(), op: u16) f64 {
        const idx: usize = op;
        return if (idx < self.op_costs.len) self.op_costs[idx] else self.default_cost;
    }

    pub fn fusedCost(self: *const @This(), op: u16, arity: usize) f64 {
        const idx: usize = op;
        if (self.max_fused_arity < 2 or arity < 2) return std.math.inf(f64);
        if (idx < self.fused_op_costs.len and std.math.isFinite(self.fused_op_costs[idx])) {
            // Exact level-by-level balanced `max_fused_arity`-way tree node count.
            const k: usize = @max(@as(usize, 2), @as(usize, self.max_fused_arity));
            var cur = arity;
            var chunks: usize = 0;
            while (cur > 1) {
                var pos: usize = 0;
                var next: usize = 0;
                while (pos < cur) {
                    const rem = cur - pos;
                    if (rem == 1) {
                        next += 1;
                        break;
                    }
                    const take = @min(rem, k);
                    chunks += 1;
                    next += 1;
                    pos += take;
                }
                cur = next;
            }
            return self.fused_op_costs[idx] * @as(f64, @floatFromInt(chunks));
        }
        return std.math.inf(f64);
    }
};

pub const AcExtractedNode = struct {
    op: u16,
    payload: i64 = 0,
    is_fused_ac: bool = false,
    child_start: u32 = 0,
    child_len: u32 = 0,
};

pub const AcExtractResult = struct {
    nodes: []AcExtractedNode,
    child_pool: []Id,
    roots: []Id,
    total_cost: f64,
    max_depth: u32,
    fused_ac_nodes: usize,
    binary_ac_nodes: usize,
    is_exact: bool,

    pub fn childrenOf(self: *const AcExtractResult, idx: usize) []const Id {
        const n = self.nodes[idx];
        return self.child_pool[n.child_start .. n.child_start + n.child_len];
    }

    pub fn deinit(self: *AcExtractResult, allocator: Allocator) void {
        allocator.free(self.nodes);
        allocator.free(self.child_pool);
        allocator.free(self.roots);
        self.* = undefined;
    }
};

const AcDecompChoice = struct {
    node_idx: u32,
    local_cost: f64,
    use_fused: bool,
};

fn nodeDecompCost(eg: *const AcEGraph, cf: *const AcTableCost, ni: u32) AcDecompChoice {
    const sn = eg.nodes.items[ni];
    if (!sn.node.is_ac) {
        return .{ .node_idx = ni, .local_cost = cf.nodeCost(sn.node.op), .use_fused = false };
    }
    const m: usize = sn.node.child_len;
    const bin_cost = cf.nodeCost(sn.node.op) * @as(f64, @floatFromInt(if (m > 1) m - 1 else 1));
    const fused_c = cf.fusedCost(sn.node.op, m);
    if (fused_c < bin_cost) {
        return .{ .node_idx = ni, .local_cost = fused_c, .use_fused = true };
    }
    return .{ .node_idx = ni, .local_cost = bin_cost, .use_fused = false };
}

/// Exact multi-root DAG extraction over `AcEGraph`, jointly choosing between regular
/// nodes, balanced binary AC decompositions, and fused k-ary AC kernels while accounting
/// for shared e-classes across the DAG.
pub fn extractAcOptimal(
    allocator: Allocator,
    eg: *const AcEGraph,
    cf: *const AcTableCost,
    roots: []const Id,
    config: AcExtractConfig,
) AcError!AcExtractResult {
    if (!eg.clean or roots.len == 0) return error.InvalidClass;
    const n_classes = eg.classes.items.len;
    for (roots) |r| if (r.index() >= n_classes) return error.InvalidClass;

    // Step 1: Collect reachable canonical classes from `roots`.
    const reachable = try allocator.alloc(bool, n_classes);
    defer allocator.free(reachable);
    @memset(reachable, false);
    var queue: std.ArrayList(u32) = .empty;
    defer queue.deinit(allocator);
    for (roots) |r| {
        const cr: u32 = @intCast(eg.find(r).index());
        if (!reachable[cr]) {
            reachable[cr] = true;
            try queue.append(allocator, cr);
        }
    }
    var qpos: usize = 0;
    while (qpos < queue.items.len) : (qpos += 1) {
        const ci = queue.items[qpos];
        for (eg.classes.items[ci].nodes.items) |ni| {
            if (!eg.nodes.items[ni].alive) continue;
            for (eg.nodeChildren(ni)) |ch| {
                const fc: u32 = @intCast(eg.find(ch).index());
                if (!reachable[fc]) {
                    reachable[fc] = true;
                    try queue.append(allocator, fc);
                }
            }
        }
    }

    // Step 2: Bottom-up cycle-free tree cost & baseline feasible acyclic choice per class.
    const tree_cost = try allocator.alloc(f64, n_classes);
    defer allocator.free(tree_cost);
    @memset(tree_cost, std.math.inf(f64));
    const best_choice = try allocator.alloc(?AcDecompChoice, n_classes);
    defer allocator.free(best_choice);
    @memset(best_choice, null);

    var changed = true;
    while (changed) {
        changed = false;
        for (queue.items) |ci| {
            for (eg.classes.items[ci].nodes.items) |ni| {
                if (!eg.nodes.items[ni].alive) continue;
                const dc = nodeDecompCost(eg, cf, ni);
                if (!std.math.isFinite(dc.local_cost)) continue;
                var total = dc.local_cost;
                var ok = true;
                for (eg.nodeChildren(ni)) |ch| {
                    const fc = eg.find(ch).index();
                    if (!std.math.isFinite(tree_cost[fc])) {
                        ok = false;
                        break;
                    }
                    total += tree_cost[fc];
                }
                if (ok and total < tree_cost[ci]) {
                    tree_cost[ci] = total;
                    best_choice[ci] = dc;
                    changed = true;
                }
            }
        }
    }
    for (roots) |r| {
        if (best_choice[eg.find(r).index()] == null) return error.InvalidClass;
    }

    // Step 3: Exact DAG Branch-and-Bound over active classes with >= 2 choices.
    // Initialize incumbent from the cycle-free bottom-up tree selection.
    const sel = try allocator.alloc(?AcDecompChoice, n_classes);
    defer allocator.free(sel);
    const best_sel = try allocator.alloc(?AcDecompChoice, n_classes);
    defer allocator.free(best_sel);
    @memset(sel, null);
    @memset(best_sel, null);

    // Evaluate baseline DAG cost of `best_choice` (guaranteed acyclic via tree_cost ordering!).
    const EvalHelper = struct {
        fn markActive(
            eg_: *const AcEGraph,
            choice_map: []const ?AcDecompChoice,
            ci: usize,
            seen: []u8,
            cost_acc: *f64,
        ) bool {
            if (seen[ci] == 2) return true;
            if (seen[ci] == 1) return false; // cycle!
            seen[ci] = 1;
            const ch_opt = choice_map[ci] orelse return false;
            cost_acc.* += ch_opt.local_cost;
            for (eg_.nodeChildren(ch_opt.node_idx)) |c| {
                if (!markActive(eg_, choice_map, eg_.find(c).index(), seen, cost_acc)) return false;
            }
            seen[ci] = 2;
            return true;
        }
    };

    const seen = try allocator.alloc(u8, n_classes);
    defer allocator.free(seen);
    @memset(seen, 0);
    var best_dag_cost: f64 = 0.0;
    for (roots) |r| {
        if (!EvalHelper.markActive(eg, best_choice, eg.find(r).index(), seen, &best_dag_cost)) {
            return error.InvalidClass;
        }
    }
    for (0..n_classes) |ci| {
        if (seen[ci] == 2) best_sel[ci] = best_choice[ci];
    }

    // Collect classes with > 1 live candidate for exact BnB exploration.
    var branch_classes: std.ArrayList(u32) = .empty;
    defer branch_classes.deinit(allocator);
    for (queue.items) |ci| {
        var live_c: usize = 0;
        for (eg.classes.items[ci].nodes.items) |ni| {
            if (eg.nodes.items[ni].alive) live_c += 1;
        }
        if (live_c > 1) try branch_classes.append(allocator, ci);
    }

    var is_exact = true;
    if (branch_classes.items.len > 0) {
        const Bnb = struct {
            eg: *const AcEGraph,
            cf: *const AcTableCost,
            roots: []const Id,
            sel: []?AcDecompChoice,
            best_sel: []?AcDecompChoice,
            best_cost: *f64,
            seen: []u8,
            states: usize = 0,
            budget: usize,
            exact: *bool,
            order: []const u32,

            fn dfs(self: *@This(), idx: usize, lower_bound: f64) void {
                if (lower_bound >= self.best_cost.*) return;
                if (self.budget != 0 and self.states >= self.budget) {
                    self.exact.* = false;
                    return;
                }
                self.states += 1;
                // Find next active-needed unassigned class from roots.
                var next_ci: ?usize = null;
                @memset(self.seen, 0);
                var acc: f64 = 0.0;
                const Probe = struct {
                    fn walk(b: *@This(), s: *const @TypeOf(self.*), ci: usize, found: *?usize, cost_sum: *f64) bool {
                        _ = b;
                        if (s.seen[ci] == 2) return true;
                        if (s.seen[ci] == 1) return false;
                        s.seen[ci] = 1;
                        if (s.sel[ci]) |dc| {
                            cost_sum.* += dc.local_cost;
                            for (s.eg.nodeChildren(dc.node_idx)) |c| {
                                if (!walk(undefined, s, s.eg.find(c).index(), found, cost_sum)) return false;
                            }
                            s.seen[ci] = 2;
                            return true;
                        } else {
                            if (found.* == null) found.* = ci;
                            s.seen[ci] = 0;
                            return true;
                        }
                    }
                };
                for (self.roots) |r| {
                    if (!Probe.walk(undefined, self, self.eg.find(r).index(), &next_ci, &acc)) return;
                }
                if (acc >= self.best_cost.*) return;
                const ci = next_ci orelse {
                    // Complete acyclic DAG found strictly better than incumbent!
                    self.best_cost.* = acc;
                    @memset(self.best_sel, null);
                    for (0..self.seen.len) |k| {
                        if (self.seen[k] == 2) self.best_sel[k] = self.sel[k];
                    }
                    return;
                };
                for (self.eg.classes.items[ci].nodes.items) |ni| {
                    if (!self.eg.nodes.items[ni].alive) continue;
                    const dc = nodeDecompCost(self.eg, self.cf, ni);
                    if (!std.math.isFinite(dc.local_cost)) continue;
                    if (acc + dc.local_cost >= self.best_cost.*) continue;
                    self.sel[ci] = dc;
                    self.dfs(idx + 1, acc + dc.local_cost);
                    self.sel[ci] = null;
                }
            }
        };
        var bnb = Bnb{
            .eg = eg,
            .cf = cf,
            .roots = roots,
            .sel = sel,
            .best_sel = best_sel,
            .best_cost = &best_dag_cost,
            .seen = seen,
            .budget = config.state_budget,
            .exact = &is_exact,
            .order = branch_classes.items,
        };
        bnb.dfs(0, 0.0);
    }

    // Step 4: Emit topological `AcExtractResult` (decomposing AC nodes into balanced
    // binary trees or balanced k-ary fused trees!).
    var out_nodes: std.ArrayList(AcExtractedNode) = .empty;
    errdefer out_nodes.deinit(allocator);
    var out_pool: std.ArrayList(Id) = .empty;
    errdefer out_pool.deinit(allocator);

    const emitted = try allocator.alloc(?Id, n_classes);
    defer allocator.free(emitted);
    @memset(emitted, null);
    const depths = try allocator.alloc(u32, n_classes);
    defer allocator.free(depths);
    @memset(depths, 0);

    var fused_count: usize = 0;
    var binary_count: usize = 0;

    const Emitter = struct {
        allocator: Allocator,
        eg: *const AcEGraph,
        cf: *const AcTableCost,
        best_sel: []const ?AcDecompChoice,
        emitted: []?Id,
        depths: []u32,
        out_nodes: *std.ArrayList(AcExtractedNode),
        out_pool: *std.ArrayList(Id),
        fused_count: *usize,
        binary_count: *usize,

        fn emitClass(self: *@This(), ci: usize) AcError!Id {
            if (self.emitted[ci]) |id| return id;
            const dc = self.best_sel[ci] orelse return error.InvalidClass;
            const sn = self.eg.nodes.items[dc.node_idx];
            const raw_ch = self.eg.nodeChildren(dc.node_idx);

            var child_ids = try self.allocator.alloc(Id, raw_ch.len);
            defer self.allocator.free(child_ids);
            var child_depths = try self.allocator.alloc(u32, raw_ch.len);
            defer self.allocator.free(child_depths);
            for (raw_ch, 0..) |c, i| {
                const fc = self.eg.find(c).index();
                child_ids[i] = try self.emitClass(fc);
                child_depths[i] = self.depths[fc];
            }

            if (!sn.node.is_ac) {
                const start: u32 = @intCast(self.out_pool.items.len);
                try self.out_pool.appendSlice(self.allocator, child_ids);
                const nid = Id.fromIndex(self.out_nodes.items.len);
                try self.out_nodes.append(self.allocator, .{
                    .op = sn.node.op,
                    .payload = sn.node.payload,
                    .is_fused_ac = false,
                    .child_start = start,
                    .child_len = @intCast(child_ids.len),
                });
                var max_d: u32 = 0;
                for (child_depths) |d| max_d = @max(max_d, d);
                self.emitted[ci] = nid;
                self.depths[ci] = max_d + 1;
                return nid;
            }

            // Balanced k-ary reduction tree (`k = 2` for binary, `k = max_fused_arity` for fused).
            const k: usize = if (dc.use_fused) @max(@as(usize, 2), @as(usize, self.cf.max_fused_arity)) else 2;
            var cur_ids: std.ArrayList(Id) = .empty;
            defer cur_ids.deinit(self.allocator);
            var cur_depths: std.ArrayList(u32) = .empty;
            defer cur_depths.deinit(self.allocator);
            var next_ids: std.ArrayList(Id) = .empty;
            defer next_ids.deinit(self.allocator);
            var next_depths: std.ArrayList(u32) = .empty;
            defer next_depths.deinit(self.allocator);
            try cur_ids.appendSlice(self.allocator, child_ids);
            try cur_depths.appendSlice(self.allocator, child_depths);

            while (cur_ids.items.len > 1) {
                next_ids.clearRetainingCapacity();
                next_depths.clearRetainingCapacity();
                var pos: usize = 0;
                while (pos < cur_ids.items.len) {
                    const rem = cur_ids.items.len - pos;
                    if (rem == 1) {
                        try next_ids.append(self.allocator, cur_ids.items[pos]);
                        try next_depths.append(self.allocator, cur_depths.items[pos]);
                        break;
                    }
                    const take = @min(rem, k);
                    const start: u32 = @intCast(self.out_pool.items.len);
                    try self.out_pool.appendSlice(self.allocator, cur_ids.items[pos .. pos + take]);
                    const nid = Id.fromIndex(self.out_nodes.items.len);
                    try self.out_nodes.append(self.allocator, .{
                        .op = sn.node.op,
                        .payload = 0,
                        .is_fused_ac = dc.use_fused,
                        .child_start = start,
                        .child_len = @intCast(take),
                    });
                    if (dc.use_fused) self.fused_count.* += 1 else self.binary_count.* += 1;
                    var max_d: u32 = 0;
                    for (cur_depths.items[pos .. pos + take]) |d| max_d = @max(max_d, d);
                    try next_ids.append(self.allocator, nid);
                    try next_depths.append(self.allocator, max_d + 1);
                    pos += take;
                }
                std.mem.swap(std.ArrayList(Id), &cur_ids, &next_ids);
                std.mem.swap(std.ArrayList(u32), &cur_depths, &next_depths);
            }
            self.emitted[ci] = cur_ids.items[0];
            self.depths[ci] = cur_depths.items[0];
            return cur_ids.items[0];
        }
    };

    var emitter = Emitter{
        .allocator = allocator,
        .eg = eg,
        .cf = cf,
        .best_sel = best_sel,
        .emitted = emitted,
        .depths = depths,
        .out_nodes = &out_nodes,
        .out_pool = &out_pool,
        .fused_count = &fused_count,
        .binary_count = &binary_count,
    };

    const out_roots = try allocator.alloc(Id, roots.len);
    errdefer allocator.free(out_roots);
    var max_depth: u32 = 0;
    for (roots, 0..) |r, i| {
        const fc = eg.find(r).index();
        out_roots[i] = try emitter.emitClass(fc);
        max_depth = @max(max_depth, depths[fc]);
    }

    const owned_nodes = try out_nodes.toOwnedSlice(allocator);
    errdefer allocator.free(owned_nodes);
    const owned_pool = try out_pool.toOwnedSlice(allocator);
    return .{
        .nodes = owned_nodes,
        .child_pool = owned_pool,
        .roots = out_roots,
        .total_cost = best_dag_cost,
        .max_depth = max_depth,
        .fused_ac_nodes = fused_count,
        .binary_ac_nodes = binary_count,
        .is_exact = is_exact,
    };
}
