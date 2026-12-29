const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang_mod = @import("language.zig");

const invalid_edge: u32 = std.math.maxInt(u32);

/// Why two e-graph terms were unified in the explanation forest.
pub const Justification = union(enum) {
    /// Unified by applying a named rewrite rule.
    rule: []const u8,
    /// Unified by congruence closure (identical operator with equivalent children).
    congruence,
    /// Unified directly via `EGraph.union_` without a named rewrite rule.
    external,
};

/// A single equational step in a proof chain between two terms.
pub const ProofStep = struct {
    from: Id,
    to: Id,
    justification: Justification,
    /// True if the rewrite rule was traversed right-to-left (symmetric direction).
    reversed: bool = false,
};

/// A minimal flat equational proof chain showing `start == end`.
pub const Explanation = struct {
    start: Id,
    end: Id,
    steps: std.ArrayList(ProofStep) = .empty,

    pub fn deinit(self: *Explanation, allocator: Allocator) void {
        self.steps.deinit(allocator);
        self.* = undefined;
    }

    pub inline fn len(self: *const Explanation) usize {
        return self.steps.items.len;
    }
};

pub const ProofError = error{
    /// Proof chain is empty despite distinct start and end endpoints.
    EmptyChain,
    /// Consecutive steps do not connect (`step[i].to != step[i+1].from`) or endpoints mismatch.
    BrokenChain,
    /// Step does not correspond to any recorded justification edge in `ExplanationForest`.
    InvalidProofStep,
    /// Proof chain revisits an already-seen node (non-simple / cyclic proof).
    CyclicProof,
    /// Claimed endpoints are not currently equivalent in the e-graph.
    EndpointsNotEquivalent,
    /// Explanations were not enabled on the e-graph.
    ExplanationsDisabled,
};

pub fn justificationEql(a: Justification, b: Justification) bool {
    return switch (a) {
        .rule => |ra| switch (b) {
            .rule => |rb| std.mem.eql(u8, ra, rb),
            else => false,
        },
        .congruence => b == .congruence,
        .external => b == .external,
    };
}

/// Self-checking equational proof certificate produced from shortest-proof BFS compression.
/// Can be independently audited against the `EGraph`'s `ExplanationForest` via
/// `EGraph.verifyProofCertificate`.
pub const ProofCertificate = struct {
    explanation: Explanation,
    verified: bool = false,

    pub fn deinit(self: *ProofCertificate, allocator: Allocator) void {
        self.explanation.deinit(allocator);
        self.verified = false;
    }

    pub inline fn len(self: *const ProofCertificate) usize {
        return self.explanation.len();
    }
};

/// Optional Nieuwenhuis-Oliveras proof forest + flat justification shortcut graph
/// for equational proof generation (`explain` and BFS shortest-proof `explainShortest`).
///
/// Zero overhead when disabled (`EGraph.explanations == null`).
/// When enabled:
/// - `explain()` produces an O(log N)-time LCA proof chain from the union-by-size forest.
/// - `explainShortest()` runs BFS over ALL recorded rewrite & congruence edges
///   (including redundant shortcut unions between already-equivalent terms) to
///   produce a provably minimum-step compressed proof chain!
pub fn ExplanationForest(comptime Language: type) type {
    return struct {
        const Self = @This();

        const ProofNode = struct {
            enode: Language,
            parent: Id = .invalid,
            size: u32 = 1,
            justification: Justification = .external,
            /// If true, the edge from `self` to `parent` corresponds to applying
            /// `justification` in reverse (RHS -> LHS).
            reversed: bool = false,
            /// Linked-list head into `adj_edges` for shortest-proof BFS compression.
            adj_head: u32 = invalid_edge,
        };

        const AdjEdge = struct {
            to: Id,
            justification: Justification,
            reversed: bool,
            next: u32,
        };

        const TreeUndoEntry = struct {
            id: Id,
            parent: Id,
            size: u32,
            justification: Justification,
            reversed: bool,
        };

        const UndoFrame = struct {
            node_len: usize,
            adj_len: usize,
            tree_undo_len: usize,
        };

        nodes: std.ArrayList(ProofNode) = .empty,
        adj_edges: std.ArrayList(AdjEdge) = .empty,
        undo_frames: std.ArrayList(UndoFrame) = .empty,
        undo_tree_edits: std.ArrayList(TreeUndoEntry) = .empty,

        pub fn init() Self {
            return .{};
        }

        pub fn deinit(self: *Self, allocator: Allocator) void {
            if (comptime lang_mod.hasCustomDeinit(Language)) {
                for (self.nodes.items) |*n| {
                    lang_mod.deinitNode(Language, &n.enode, allocator);
                }
            }
            self.nodes.deinit(allocator);
            self.adj_edges.deinit(allocator);
            self.undo_frames.deinit(allocator);
            self.undo_tree_edits.deinit(allocator);
            self.* = .{};
        }

        /// Pushes an O(delta) undo checkpoint frame on the explanation forest (0 overhead when unused).
        pub fn pushCheckpoint(self: *Self, allocator: Allocator) Allocator.Error!void {
            try self.undo_frames.append(allocator, .{
                .node_len = self.nodes.items.len,
                .adj_len = self.adj_edges.items.len,
                .tree_undo_len = self.undo_tree_edits.items.len,
            });
        }

        /// Commits (keeps) the top explanation checkpoint frame.
        pub fn commitCheckpoint(self: *Self) void {
            if (self.undo_frames.items.len == 0) return;
            _ = self.undo_frames.pop();
            if (self.undo_frames.items.len == 0) {
                self.undo_tree_edits.clearRetainingCapacity();
            }
        }

        /// Rolls back all nodes, shortcut adjacency edges, and proof-forest links recorded since
        /// the top `pushCheckpoint` in O(delta) time (100% infallible — zero allocations).
        pub fn rollbackCheckpoint(self: *Self, allocator: Allocator) void {
            const frame = self.undo_frames.pop() orelse return;
            // 1. Unwind paired adjacency edges in strict reverse order, restoring exact `adj_head`!
            while (self.adj_edges.items.len > frame.adj_len) {
                const e_ba = self.adj_edges.pop().?;
                const e_ab = self.adj_edges.pop().?;
                const a = e_ba.to;
                const b = e_ab.to;
                if (a.index() < self.nodes.items.len) self.nodes.items[a.index()].adj_head = e_ab.next;
                if (b.index() < self.nodes.items.len) self.nodes.items[b.index()].adj_head = e_ba.next;
            }
            // 2. Restore proof spanning-forest pointers in strict reverse order!
            while (self.undo_tree_edits.items.len > frame.tree_undo_len) {
                const ed = self.undo_tree_edits.pop().?;
                if (ed.id.index() < self.nodes.items.len) {
                    const n = &self.nodes.items[ed.id.index()];
                    n.parent = ed.parent;
                    n.size = ed.size;
                    n.justification = ed.justification;
                    n.reversed = ed.reversed;
                }
            }
            // 3. Pop added proof nodes back to `frame.node_len`.
            while (self.nodes.items.len > frame.node_len) {
                self.popLast(allocator);
            }
        }

        inline fn saveTreeNodeAssumeCapacity(self: *Self, id: Id) void {
            if (self.undo_frames.items.len == 0) return;
            const n = self.nodes.items[id.index()];
            self.undo_tree_edits.appendAssumeCapacity(.{
                .id = id,
                .parent = n.parent,
                .size = n.size,
                .justification = n.justification,
                .reversed = n.reversed,
            });
        }

        pub fn recordNode(self: *Self, allocator: Allocator, id: Id, enode: Language) Allocator.Error!void {
            const idx = id.index();
            if (idx < self.nodes.items.len) return;
            var copy = try lang_mod.cloneNode(Language, enode, allocator);
            errdefer lang_mod.deinitNode(Language, &copy, allocator);
            std.debug.assert(idx == self.nodes.items.len);
            try self.nodes.append(allocator, .{ .enode = copy });
        }

        pub fn popLast(self: *Self, allocator: Allocator) void {
            if (self.nodes.pop()) |popped| {
                var n = popped.enode;
                lang_mod.deinitNode(Language, &n, allocator);
            }
        }

        /// Reserves space for two directed adjacency entries (and spanning-tree undo records
        /// when a checkpoint is active) so `recordUnionAssumeCapacity` is infallible during commit.
        pub fn ensureEdgeCapacity(self: *Self, allocator: Allocator) Allocator.Error!void {
            try self.adj_edges.ensureUnusedCapacity(allocator, 2);
            if (self.undo_frames.items.len > 0) {
                try self.undo_tree_edits.ensureUnusedCapacity(allocator, 64);
            }
        }

        /// Exact-depth capacity reservation for `recordUnionAssumeCapacity(a, b, ...)`
        /// (guarantees OOM-safety even after arbitrary `reroot` chains!).
        pub fn ensureEdgeCapacityFor(self: *Self, allocator: Allocator, a: Id, b: Id) Allocator.Error!void {
            try self.adj_edges.ensureUnusedCapacity(allocator, 2);
            if (self.undo_frames.items.len > 0 and
                a.index() < self.nodes.items.len and
                b.index() < self.nodes.items.len)
            {
                const need = self.depthOf(a) + self.depthOf(b) + 6;
                try self.undo_tree_edits.ensureUnusedCapacity(allocator, need);
            }
        }

        fn appendAdjAssumeCapacity(self: *Self, a: Id, b: Id, justification: Justification) void {
            if (a.index() >= self.nodes.items.len or b.index() >= self.nodes.items.len) return;
            if (a == b) return;

            const idx_ab: u32 = @intCast(self.adj_edges.items.len);
            const head_a = self.nodes.items[a.index()].adj_head;
            self.adj_edges.appendAssumeCapacity(.{
                .to = b,
                .justification = justification,
                .reversed = false,
                .next = head_a,
            });
            self.nodes.items[a.index()].adj_head = idx_ab;

            const idx_ba: u32 = @intCast(self.adj_edges.items.len);
            const head_b = self.nodes.items[b.index()].adj_head;
            self.adj_edges.appendAssumeCapacity(.{
                .to = a,
                .justification = justification,
                .reversed = true,
                .next = head_b,
            });
            self.nodes.items[b.index()].adj_head = idx_ba;
        }

        /// Records an equational shortcut edge `a == b` (used when a rewrite fires
        /// between two already-equivalent terms so `explainShortest` can exploit it).
        pub fn recordEdge(
            self: *Self,
            allocator: Allocator,
            a: Id,
            b: Id,
            justification: Justification,
        ) Allocator.Error!void {
            if (a.index() >= self.nodes.items.len or b.index() >= self.nodes.items.len) return;
            if (a == b) return;
            try self.adj_edges.ensureUnusedCapacity(allocator, 2);
            self.appendAdjAssumeCapacity(a, b, justification);
        }

        fn findProofRoot(self: *const Self, id: Id) Id {
            var cur = id;
            while (self.nodes.items[cur.index()].parent.isValid()) {
                cur = self.nodes.items[cur.index()].parent;
            }
            return cur;
        }

        /// Reverses parent edges along the path `node -> root` so that `node`
        /// becomes the new root of its proof tree, preserving all edge labels.
        fn reroot(self: *Self, node: Id) void {
            var cur = node;
            var prev: Id = .invalid;
            var prev_just: Justification = .external;
            var prev_rev: bool = false;

            const old_root = self.findProofRoot(node);
            const total_size = self.nodes.items[old_root.index()].size;

            while (cur.isValid()) {
                self.saveTreeNodeAssumeCapacity(cur);
                const n = &self.nodes.items[cur.index()];
                const next = n.parent;
                const next_just = n.justification;
                const next_rev = n.reversed;

                n.parent = prev;
                n.justification = prev_just;
                n.reversed = prev_rev;

                prev = cur;
                prev_just = next_just;
                prev_rev = !next_rev;
                cur = next;
            }

            self.nodes.items[node.index()].size = total_size;
        }

        /// Records a directed equational justification `a == b` in both the spanning
        /// forest and the flat shortcut adjacency graph (caller must have called
        /// `ensureEdgeCapacity`).
        pub fn recordUnionAssumeCapacity(self: *Self, a: Id, b: Id, justification: Justification) void {
            if (a.index() >= self.nodes.items.len or b.index() >= self.nodes.items.len) return;
            if (a == b) return;

            self.appendAdjAssumeCapacity(a, b, justification);
            self.recordForestEdge(a, b, justification);
        }

        /// Records a directed equational justification `a == b` in the spanning forest.
        pub fn recordUnion(self: *Self, a: Id, b: Id, justification: Justification) void {
            if (a.index() >= self.nodes.items.len or b.index() >= self.nodes.items.len) return;
            if (a == b) return;
            self.recordForestEdge(a, b, justification);
        }

        fn recordForestEdge(self: *Self, a: Id, b: Id, justification: Justification) void {
            const ra = self.findProofRoot(a);
            const rb = self.findProofRoot(b);
            if (ra == rb) return;

            const size_a = self.nodes.items[ra.index()].size;
            const size_b = self.nodes.items[rb.index()].size;

            if (size_a <= size_b) {
                self.reroot(a);
                self.saveTreeNodeAssumeCapacity(a);
                self.saveTreeNodeAssumeCapacity(rb);
                const na = &self.nodes.items[a.index()];
                na.parent = b;
                na.justification = justification;
                na.reversed = false;
                self.nodes.items[rb.index()].size = size_a + size_b;
            } else {
                self.reroot(b);
                self.saveTreeNodeAssumeCapacity(b);
                self.saveTreeNodeAssumeCapacity(ra);
                const nb = &self.nodes.items[b.index()];
                nb.parent = a;
                nb.justification = justification;
                nb.reversed = true;
                self.nodes.items[ra.index()].size = size_a + size_b;
            }
        }

        fn depthOf(self: *const Self, id: Id) usize {
            var d: usize = 0;
            var cur = id;
            while (self.nodes.items[cur.index()].parent.isValid()) {
                cur = self.nodes.items[cur.index()].parent;
                d += 1;
            }
            return d;
        }

        /// Produces an equational proof chain connecting `start` to `end` via the
        /// lowest common ancestor (LCA) in the proof forest in O(log N) time.
        pub fn explain(
            self: *const Self,
            allocator: Allocator,
            start: Id,
            end: Id,
        ) (Allocator.Error || error{NotEquivalent})!Explanation {
            if (start.index() >= self.nodes.items.len or end.index() >= self.nodes.items.len) {
                return error.NotEquivalent;
            }

            var result = Explanation{
                .start = start,
                .end = end,
            };
            errdefer result.deinit(allocator);

            if (start == end) return result;
            if (self.findProofRoot(start) != self.findProofRoot(end)) {
                return error.NotEquivalent;
            }

            var da = self.depthOf(start);
            var db = self.depthOf(end);
            var pa = start;
            var pb = end;
            while (da > db) : (da -= 1) {
                pa = self.nodes.items[pa.index()].parent;
            }
            while (db > da) : (db -= 1) {
                pb = self.nodes.items[pb.index()].parent;
            }
            while (pa != pb) {
                pa = self.nodes.items[pa.index()].parent;
                pb = self.nodes.items[pb.index()].parent;
            }
            const lca = pa;

            var cur = start;
            while (cur != lca) {
                const n = self.nodes.items[cur.index()];
                try result.steps.append(allocator, .{
                    .from = cur,
                    .to = n.parent,
                    .justification = n.justification,
                    .reversed = n.reversed,
                });
                cur = n.parent;
            }

            var rev_steps: std.ArrayList(ProofStep) = .empty;
            defer rev_steps.deinit(allocator);

            cur = end;
            while (cur != lca) {
                const n = self.nodes.items[cur.index()];
                try rev_steps.append(allocator, .{
                    .from = n.parent,
                    .to = cur,
                    .justification = n.justification,
                    .reversed = !n.reversed,
                });
                cur = n.parent;
            }

            try result.steps.ensureUnusedCapacity(allocator, rev_steps.items.len);
            var i: usize = rev_steps.items.len;
            while (i > 0) {
                i -= 1;
                result.steps.appendAssumeCapacity(rev_steps.items[i]);
            }

            return result;
        }

        /// Produces a **provably shortest (minimum-step)** equational proof chain
        /// connecting `start` to `end` via BFS over all recorded rewrite & congruence
        /// justifications (including redundant shortcut unions!), compressing deep
        /// transitive proof chains into minimal proofs.
        pub fn explainShortest(
            self: *const Self,
            allocator: Allocator,
            start: Id,
            end: Id,
        ) (Allocator.Error || error{NotEquivalent})!Explanation {
            if (start.index() >= self.nodes.items.len or end.index() >= self.nodes.items.len) {
                return error.NotEquivalent;
            }

            var result = Explanation{
                .start = start,
                .end = end,
            };
            errdefer result.deinit(allocator);

            if (start == end) return result;
            if (self.findProofRoot(start) != self.findProofRoot(end)) {
                return error.NotEquivalent;
            }

            // If no adjacency shortcut edges exist (e.g. only `recordUnion` was called),
            // fall back cleanly to LCA `explain`.
            if (self.adj_edges.items.len == 0) {
                result.deinit(allocator);
                return self.explain(allocator, start, end);
            }

            const n_nodes = self.nodes.items.len;
            const PrevRec = struct {
                prev_node: Id = .invalid,
                edge_idx: u32 = invalid_edge,
                visited: bool = false,
            };
            const prev = try allocator.alloc(PrevRec, n_nodes);
            defer allocator.free(prev);
            @memset(prev, .{});

            var queue: std.ArrayList(Id) = .empty;
            defer queue.deinit(allocator);

            prev[start.index()].visited = true;
            try queue.append(allocator, start);

            var found = false;
            var q_head: usize = 0;
            while (q_head < queue.items.len) : (q_head += 1) {
                const u = queue.items[q_head];
                if (u == end) {
                    found = true;
                    break;
                }
                var e_idx = self.nodes.items[u.index()].adj_head;
                while (e_idx != invalid_edge) {
                    const edge = self.adj_edges.items[e_idx];
                    const v_idx = edge.to.index();
                    if (!prev[v_idx].visited) {
                        prev[v_idx] = .{
                            .prev_node = u,
                            .edge_idx = e_idx,
                            .visited = true,
                        };
                        if (edge.to == end) {
                            found = true;
                            break;
                        }
                        try queue.append(allocator, edge.to);
                    }
                    e_idx = edge.next;
                }
                if (found) break;
            }

            if (!found) {
                result.deinit(allocator);
                return self.explain(allocator, start, end);
            }

            // Reconstruct shortest path backwards from `end` to `start`, then reverse.
            var rev: std.ArrayList(ProofStep) = .empty;
            defer rev.deinit(allocator);

            var cur = end;
            while (cur != start) {
                const pr = prev[cur.index()];
                const edge = self.adj_edges.items[pr.edge_idx];
                try rev.append(allocator, .{
                    .from = pr.prev_node,
                    .to = cur,
                    .justification = edge.justification,
                    .reversed = edge.reversed,
                });
                cur = pr.prev_node;
            }

            try result.steps.ensureUnusedCapacity(allocator, rev.items.len);
            var ri = rev.items.len;
            while (ri > 0) {
                ri -= 1;
                result.steps.appendAssumeCapacity(rev.items[ri]);
            }

            return result;
        }

        /// Independently audits an `Explanation` against the forest's recorded
        /// justification edges (`adj_edges`), rejecting broken chains, non-simple cycles,
        /// or tampered steps (`ProofError`).
        pub fn verifyExplanation(
            self: *const Self,
            allocator: Allocator,
            expl: *const Explanation,
        ) (Allocator.Error || ProofError)!void {
            if (expl.start.index() >= self.nodes.items.len or expl.end.index() >= self.nodes.items.len) {
                return error.InvalidProofStep;
            }
            if (expl.start == expl.end) {
                if (expl.steps.items.len != 0) return error.CyclicProof;
                return;
            }
            if (expl.steps.items.len == 0) return error.EmptyChain;

            var visited = std.AutoHashMapUnmanaged(Id, void){};
            defer visited.deinit(allocator);
            try visited.put(allocator, expl.start, {});

            var expected_from = expl.start;
            for (expl.steps.items) |step| {
                if (step.from != expected_from) return error.BrokenChain;
                if (step.from.index() >= self.nodes.items.len or step.to.index() >= self.nodes.items.len) {
                    return error.InvalidProofStep;
                }
                if (visited.contains(step.to)) return error.CyclicProof;

                // Confirm an exact recorded justification edge exists in `adj_edges`!
                var edge_ok = false;
                var ei = self.nodes.items[step.from.index()].adj_head;
                while (ei != invalid_edge) {
                    const edge = self.adj_edges.items[ei];
                    if (edge.to == step.to and
                        edge.reversed == step.reversed and
                        justificationEql(edge.justification, step.justification))
                    {
                        edge_ok = true;
                        break;
                    }
                    ei = edge.next;
                }
                if (!edge_ok) return error.InvalidProofStep;

                try visited.put(allocator, step.to, {});
                expected_from = step.to;
            }

            if (expected_from != expl.end) return error.BrokenChain;
        }
    };
}
