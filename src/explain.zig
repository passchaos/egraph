const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang_mod = @import("language.zig");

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

/// Optional Nieuwenhuis-Oliveras non-compressing proof forest for minimal
/// equational proof generation (`explainEquivalence`).
///
/// Zero overhead when disabled (`EGraph.explanations == null`).
/// When enabled, maintains an O(log N)-depth union-by-size rerooted forest so
/// any equivalence `a == b` produces a shortest forest-path proof via LCA.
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
        };

        nodes: std.ArrayList(ProofNode) = .empty,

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
            self.* = .{};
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
            var total_size: u32 = 0;

            // Find total tree size at current root first.
            const old_root = self.findProofRoot(node);
            total_size = self.nodes.items[old_root.index()].size;

            while (cur.isValid()) {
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

        /// Records a directed equational justification `a == b` (with `a -> b` as
        /// forward direction) if `a` and `b` are not already connected in the forest.
        pub fn recordUnion(self: *Self, a: Id, b: Id, justification: Justification) void {
            if (a.index() >= self.nodes.items.len or b.index() >= self.nodes.items.len) return;
            if (a == b) return;

            const ra = self.findProofRoot(a);
            const rb = self.findProofRoot(b);
            if (ra == rb) return;

            const size_a = self.nodes.items[ra.index()].size;
            const size_b = self.nodes.items[rb.index()].size;

            if (size_a <= size_b) {
                // Reroot A's tree at `a`, attach `a -> b` (forward direction: not reversed).
                self.reroot(a);
                const na = &self.nodes.items[a.index()];
                na.parent = b;
                na.justification = justification;
                na.reversed = false;
                self.nodes.items[rb.index()].size = size_a + size_b;
            } else {
                // Reroot B's tree at `b`, attach `b -> a` (reversed direction: b -> a is reverse of a -> b).
                self.reroot(b);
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

        /// Produces a minimal equational proof chain connecting `start` to `end`
        /// via the lowest common ancestor (LCA) in the proof forest.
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

            // Compute depths and find LCA in O(log N) with zero allocations.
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

            // Collect forward path: start -> lca.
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

            // Collect backward path: end -> lca, then reverse so it runs lca -> end.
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
    };
}
