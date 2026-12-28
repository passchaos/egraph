//! Colored / Contextual E-Graphs (`ColoredEGraph`) — Lightweight Scoped
//! Assumptions for Guarded Rewrites!
//!
//! Enables compilers (`Axiom`, `Forge`, `Elen`) to apply domain-guarded
//! IEEE-754, algebraic, and shape-specialized rewrites (e.g. `x >= +0.0`,
//! `non_nan(x)`, `M % 128 == 0`, branch assumptions `x == 0` vs `x == 1`)
//! inside scoped assumption layers WITHOUT cloning or polluting the base
//! unconditional `EGraph` or sibling colors!
//!
//! Architecture:
//! - Shares the base `EGraph`'s immutable hashcons & union-find (zero base copy).
//! - Each derived `ColorId` stores a sparse Copy-on-Write union-find overlay
//!   (`O(|color_merges|)`) + local synthesized nodes (`O(|color_nodes|)`).
//! - Hierarchical inheritance: `Color A1` (child of `Color A`) automatically
//!   inherits all `.base` + `Color A` equivalences, nodes, and domain assumptions,
//!   while `Color A` and sibling `Color B` remain 100% isolated!

const std = @import("std");
const Allocator = std.mem.Allocator;
const id_mod = @import("id.zig");
const lang_mod = @import("language.zig");
const egraph_mod = @import("egraph.zig");
const pattern_mod = @import("pattern.zig");
const extract_mod = @import("extract.zig");

pub const Id = id_mod.Id;

/// Handle identifying an assumption context (`ColorId.base` = unconditional base e-graph).
pub const ColorId = enum(u32) {
    base = 0,
    _,

    pub inline fn index(self: ColorId) usize {
        return @intFromEnum(self);
    }

    pub inline fn fromIndex(idx: usize) ColorId {
        return @enumFromInt(@as(u32, @intCast(idx)));
    }
};

/// Domain or equality assumption attached to a derived color layer.
pub const Assumption = struct {
    /// Human-readable label for debugging/proofs (e.g. `"x >= +0.0"`, `"M % 128 == 0"`).
    label: []const u8 = "",
    /// User-defined domain predicate bit/tag (0 = none; e.g. `1 = NON_NEGATIVE`, `2 = NON_NAN`, `3 = ALIGNED_128`).
    tag: u32 = 0,
    /// Optional equality assumption (`eq_lhs == eq_rhs`) automatically asserted on creation.
    eq_lhs: ?Id = null,
    eq_rhs: ?Id = null,
};

/// Top bit marks color-local synthetic e-class IDs (never colliding with base `EGraph` IDs).
const local_id_bit: u32 = 0x8000_0000;

inline fn isLocalId(id: Id) bool {
    return (@intFromEnum(id) & local_id_bit) != 0;
}

/// Lightweight Copy-on-Write Colored / Contextual E-Graph layered over a shared base `EGraph`.
pub fn ColoredEGraph(comptime Language: type, comptime Analysis: type) type {
    lang_mod.validateLanguage(Language);

    return struct {
        const Self = @This();
        pub const BaseEGraph = egraph_mod.EGraph(Language, Analysis);
        pub const RW = pattern_mod.Rewrite(Language, Analysis);
        pub const Pat = pattern_mod.Pattern(Language);
        pub const Subst = pattern_mod.Subst;
        const NodeMap = std.HashMapUnmanaged(Language, Id, lang_mod.LanguageContext(Language), 80);

        pub const GuardedRule = struct {
            /// Required domain assumption `tag` (`0` = unconditional rule active in any color).
            required_tag: u32 = 0,
            rule: RW,
        };

        pub const LocalNode = struct {
            id: Id,
            node: Language,
        };

        const ColorLayer = struct {
            parent: ColorId = .base,
            assumption: Assumption = .{},
            /// Sparse CoW union-find overlay: maps canonical-in-parent `loser` -> `winner` (`winner < loser`).
            uf_parent: std.AutoHashMapUnmanaged(Id, Id) = .empty,
            /// E-nodes synthesized strictly inside this color (never touching `base` or sibling colors).
            local_nodes: std.ArrayList(LocalNode) = .empty,
            /// Fast lookup of canonicalized local nodes inserted into this color.
            local_hashcons: NodeMap = .empty,

            fn deinit(layer: *ColorLayer, allocator: Allocator) void {
                layer.uf_parent.deinit(allocator);
                for (layer.local_nodes.items) |*ln| {
                    lang_mod.deinitNode(Language, &ln.node, allocator);
                }
                layer.local_nodes.deinit(allocator);
                var it = layer.local_hashcons.keyIterator();
                while (it.next()) |k| {
                    lang_mod.deinitNode(Language, k, allocator);
                }
                layer.local_hashcons.deinit(allocator);
                layer.* = .{};
            }
        };

        pub const ColorExtractResult = struct {
            expr: lang_mod.RecExpr(Language),
            cost: usize,
        };

        allocator: Allocator,
        base: *BaseEGraph,
        /// `layers[0]` is a sentinel representing `.base`; derived colors start at index `1`.
        layers: std.ArrayList(ColorLayer) = .empty,
        next_local_id: u32 = local_id_bit,

        /// Initializes a `ColoredEGraph` sharing an existing base `EGraph`.
        /// Caller retains ownership of `base` (must outlive `ColoredEGraph`).
        pub fn init(allocator: Allocator, base: *BaseEGraph) Allocator.Error!Self {
            var self = Self{
                .allocator = allocator,
                .base = base,
            };
            // Index 0 = `.base` sentinel layer.
            try self.layers.append(allocator, .{});
            return self;
        }

        pub fn deinit(self: *Self) void {
            for (self.layers.items) |*layer| {
                layer.deinit(self.allocator);
            }
            self.layers.deinit(self.allocator);
            self.* = undefined;
        }

        pub fn colorCount(self: *const Self) usize {
            return self.layers.items.len;
        }

        pub fn parentColor(self: *const Self, color: ColorId) ColorId {
            return self.layers.items[color.index()].parent;
        }

        /// Returns `true` if `color` or any of its ancestor colors carries `assumption.tag == tag`.
        pub fn hasAssumption(self: *const Self, color: ColorId, tag: u32) bool {
            if (tag == 0) return true;
            var cur = color;
            while (cur != .base) {
                const layer = &self.layers.items[cur.index()];
                if (layer.assumption.tag == tag) return true;
                cur = layer.parent;
            }
            return false;
        }

        /// Creates a new scoped color inheriting all equivalences, nodes, and assumptions
        /// from `parent` (and transitively `.base`). If `assumption.eq_lhs` and `eq_rhs`
        /// are both non-null, immediately asserts their equality and runs scoped congruence closure.
        pub fn createColor(self: *Self, parent: ColorId, assumption: Assumption) Allocator.Error!ColorId {
            std.debug.assert(parent.index() < self.layers.items.len);
            const new_id = ColorId.fromIndex(self.layers.items.len);
            try self.layers.append(self.allocator, .{
                .parent = parent,
                .assumption = assumption,
            });
            errdefer {
                var popped = self.layers.pop().?;
                popped.deinit(self.allocator);
            }

            if (assumption.eq_lhs) |lhs| {
                if (assumption.eq_rhs) |rhs| {
                    _ = try self.assumeEqual(new_id, lhs, rhs);
                }
            }
            return new_id;
        }

        /// Finds the canonical e-class representative of `id` inside `color`,
        /// consulting `color`'s CoW overlay, all ancestor overlays, and `.base`
        /// without ever mutating `.base` or reading sibling colors.
        pub fn findInColor(self: *const Self, color: ColorId, id: Id) Id {
            var cur = id;
            while (true) {
                var advanced = false;

                if (!isLocalId(cur)) {
                    const b = self.base.find(cur);
                    if (b != cur) {
                        cur = b;
                        advanced = true;
                    }
                }

                var c = color;
                while (c != .base) {
                    const layer = &self.layers.items[c.index()];
                    if (layer.uf_parent.get(cur)) |p| {
                        if (p != cur) {
                            cur = p;
                            advanced = true;
                            break;
                        }
                    }
                    c = layer.parent;
                }

                if (!advanced) return cur;
            }
        }

        /// Returns `true` iff `a` and `b` are equivalent under `color`'s assumptions.
        pub fn areEquivalentInColor(self: *const Self, color: ColorId, a: Id, b: Id) bool {
            return self.findInColor(color, a) == self.findInColor(color, b);
        }

        /// Merges `a` and `b` strictly inside `color` (does NOT touch `.base` if `color != .base`,
        /// nor any sibling or parent color!). If `color == .base`, delegates to `base.union_`.
        pub fn unionInColor(self: *Self, color: ColorId, a: Id, b: Id) Allocator.Error!bool {
            if (color == .base) {
                std.debug.assert(!isLocalId(a) and !isLocalId(b));
                return self.base.union_(a, b);
            }
            const ra = self.findInColor(color, a);
            const rb = self.findInColor(color, b);
            if (ra == rb) return false;

            // Deterministic smaller-ID canonical root guarantees strictly decreasing chains (acyclic!).
            const winner = if (@intFromEnum(ra) < @intFromEnum(rb)) ra else rb;
            const loser = if (@intFromEnum(ra) < @intFromEnum(rb)) rb else ra;
            try self.layers.items[color.index()].uf_parent.put(self.allocator, loser, winner);
            return true;
        }

        /// Asserts `a == b` inside `color` and runs scoped congruence closure (`rebuildColor`).
        pub fn assumeEqual(self: *Self, color: ColorId, a: Id, b: Id) Allocator.Error!bool {
            const merged = try self.unionInColor(color, a, b);
            if (merged) {
                if (color == .base) {
                    _ = try self.base.rebuild();
                } else {
                    _ = try self.rebuildColor(color);
                }
            }
            return merged;
        }

        /// Adds an e-node strictly inside `color`. Canonicalizes children via `findInColor`:
        /// if the canonicalized node already exists in `.base` or any ancestor color, returns
        /// its existing canonical `Id`; otherwise inserts into `color`'s local CoW overlay!
        pub fn addInColor(self: *Self, color: ColorId, enode: Language) Allocator.Error!Id {
            if (color == .base) {
                return self.base.add(enode);
            }

            var node = try lang_mod.cloneNode(Language, enode, self.allocator);
            errdefer lang_mod.deinitNode(Language, &node, self.allocator);

            var has_local_child = false;
            for (node.childrenMut()) |*c| {
                c.* = self.findInColor(color, c.*);
                if (isLocalId(c.*)) has_local_child = true;
            }

            // 1. Check base hashcons if all children are base IDs.
            if (!has_local_child) {
                if (try self.base.lookup(node)) |base_id| {
                    lang_mod.deinitNode(Language, &node, self.allocator);
                    return self.findInColor(color, base_id);
                }
            }

            // 2. Check color -> parent -> ... local hashcons overlays!
            var walk = color;
            while (walk != .base) {
                const layer = &self.layers.items[walk.index()];
                if (layer.local_hashcons.get(node)) |existing_id| {
                    lang_mod.deinitNode(Language, &node, self.allocator);
                    return self.findInColor(color, existing_id);
                }
                walk = layer.parent;
            }

            // 3. Allocate fresh synthetic local ID strictly inside `color`.
            const new_id: Id = @enumFromInt(self.next_local_id);
            const layer = &self.layers.items[color.index()];

            var hc_key = try lang_mod.cloneNode(Language, node, self.allocator);
            errdefer lang_mod.deinitNode(Language, &hc_key, self.allocator);

            try layer.local_nodes.ensureUnusedCapacity(self.allocator, 1);
            try layer.local_hashcons.put(self.allocator, hc_key, new_id);
            // Infallible commit:
            self.next_local_id += 1;
            layer.local_nodes.appendAssumeCapacity(.{ .id = new_id, .node = node });
            return new_id;
        }

        /// Runs scoped congruence closure inside `color`: any two e-nodes (from `.base`,
        /// ancestor colors, or `color`'s local overlay) whose canonicalized children become
        /// equal under `color`'s assumptions are merged strictly inside `color`!
        /// Returns total number of new congruence merges discovered in `color`.
        pub fn rebuildColor(self: *Self, color: ColorId) Allocator.Error!usize {
            if (color == .base) {
                return self.base.rebuild();
            }

            // Collect ancestor chain `[color, parent, ..., top_derived]` once.
            var chain: std.ArrayList(ColorId) = .empty;
            defer chain.deinit(self.allocator);
            var walk = color;
            while (walk != .base) {
                try chain.append(self.allocator, walk);
                walk = self.layers.items[walk.index()].parent;
            }

            var seen = NodeMap{};
            defer {
                var kit = seen.keyIterator();
                while (kit.next()) |k| lang_mod.deinitNode(Language, k, self.allocator);
                seen.deinit(self.allocator);
            }

            var total_merges: usize = 0;
            while (true) {
                // Clear temporary canonicalization table for this wave.
                {
                    var kit = seen.keyIterator();
                    while (kit.next()) |k| lang_mod.deinitNode(Language, k, self.allocator);
                    seen.clearRetainingCapacity();
                }

                var wave_merges: usize = 0;

                // 1. Canonicalize all base e-nodes under `color`.
                for (self.base.classIds(), self.base.classValues()) |base_cid, *eclass| {
                    const canon_cls = self.findInColor(color, base_cid);
                    for (eclass.nodes.items) |*src| {
                        var copy = try lang_mod.cloneNode(Language, src.*, self.allocator);
                        var copy_owned = true;
                        errdefer if (copy_owned) lang_mod.deinitNode(Language, &copy, self.allocator);
                        for (copy.childrenMut()) |*c| c.* = self.findInColor(color, c.*);

                        const gop = try seen.getOrPut(self.allocator, copy);
                        if (gop.found_existing) {
                            lang_mod.deinitNode(Language, &copy, self.allocator);
                            copy_owned = false;
                            if (try self.unionInColor(color, gop.value_ptr.*, canon_cls)) {
                                wave_merges += 1;
                            }
                        } else {
                            copy_owned = false;
                            gop.value_ptr.* = canon_cls;
                        }
                    }
                }

                // 2. Canonicalize all local e-nodes across `color`'s ancestor chain.
                for (chain.items) |anc| {
                    const layer = &self.layers.items[anc.index()];
                    for (layer.local_nodes.items) |*ln| {
                        const canon_cls = self.findInColor(color, ln.id);
                        var copy = try lang_mod.cloneNode(Language, ln.node, self.allocator);
                        var copy_owned = true;
                        errdefer if (copy_owned) lang_mod.deinitNode(Language, &copy, self.allocator);
                        for (copy.childrenMut()) |*c| c.* = self.findInColor(color, c.*);

                        const gop = try seen.getOrPut(self.allocator, copy);
                        if (gop.found_existing) {
                            lang_mod.deinitNode(Language, &copy, self.allocator);
                            copy_owned = false;
                            if (try self.unionInColor(color, gop.value_ptr.*, canon_cls)) {
                                wave_merges += 1;
                            }
                        } else {
                            copy_owned = false;
                            gop.value_ptr.* = canon_cls;
                        }
                    }
                }

                total_merges += wave_merges;
                if (wave_merges == 0) break;
            }

            return total_merges;
        }

        const ScopedClassView = struct {
            classes: std.AutoHashMapUnmanaged(Id, std.ArrayList(Language)) = .empty,

            fn deinit(v: *ScopedClassView, allocator: Allocator) void {
                var it = v.classes.valueIterator();
                while (it.next()) |list| {
                    for (list.items) |*n| lang_mod.deinitNode(Language, n, allocator);
                    list.deinit(allocator);
                }
                v.classes.deinit(allocator);
            }
        };

        /// Builds a read-only color-scoped e-class map combining `.base` + all ancestor overlays.
        fn buildScopedView(self: *const Self, color: ColorId) Allocator.Error!ScopedClassView {
            var view = ScopedClassView{};
            errdefer view.deinit(self.allocator);

            // Base nodes
            for (self.base.classIds(), self.base.classValues()) |base_cid, *eclass| {
                const canon = self.findInColor(color, base_cid);
                const gop = try view.classes.getOrPut(self.allocator, canon);
                if (!gop.found_existing) gop.value_ptr.* = .empty;
                for (eclass.nodes.items) |*src| {
                    var copy = try lang_mod.cloneNode(Language, src.*, self.allocator);
                    errdefer lang_mod.deinitNode(Language, &copy, self.allocator);
                    for (copy.childrenMut()) |*c| c.* = self.findInColor(color, c.*);
                    try gop.value_ptr.append(self.allocator, copy);
                }
            }

            // Ancestor + local nodes
            var walk = color;
            while (walk != .base) {
                const layer = &self.layers.items[walk.index()];
                for (layer.local_nodes.items) |*ln| {
                    const canon = self.findInColor(color, ln.id);
                    const gop = try view.classes.getOrPut(self.allocator, canon);
                    if (!gop.found_existing) gop.value_ptr.* = .empty;
                    var copy = try lang_mod.cloneNode(Language, ln.node, self.allocator);
                    errdefer lang_mod.deinitNode(Language, &copy, self.allocator);
                    for (copy.childrenMut()) |*c| c.* = self.findInColor(color, c.*);
                    try gop.value_ptr.append(self.allocator, copy);
                }
                walk = layer.parent;
            }

            return view;
        }

        fn clearSubstVar(subst: *Subst, v: pattern_mod.Var) void {
            const idx = v.index();
            if (idx < Subst.inline_cap) {
                subst.inline_bindings[idx] = .invalid;
                return;
            }
            for (subst.overflow.items, 0..) |entry, i| {
                if (entry.variable == v) {
                    _ = subst.overflow.swapRemove(i);
                    return;
                }
            }
        }

        fn matchPatternInView(
            self: *const Self,
            view: *const ScopedClassView,
            pat: Pat,
            pat_idx: usize,
            eclass_id: Id,
            subst: *Subst,
            out_matches: *std.ArrayList(pattern_mod.Match),
            root_id: Id,
        ) Allocator.Error!void {
            switch (pat.nodes[pat_idx]) {
                .variable => |v| {
                    if (subst.get(v)) |bound| {
                        if (bound == eclass_id) {
                            const cloned = try subst.clone(self.allocator);
                            errdefer {
                                var tmp = cloned;
                                tmp.deinit(self.allocator);
                            }
                            try out_matches.append(self.allocator, .{ .root_id = root_id, .subst = cloned });
                        }
                        return;
                    }
                    try subst.put(self.allocator, v, eclass_id);
                    defer clearSubstVar(subst, v);
                    const cloned = try subst.clone(self.allocator);
                    errdefer {
                        var tmp = cloned;
                        tmp.deinit(self.allocator);
                    }
                    try out_matches.append(self.allocator, .{ .root_id = root_id, .subst = cloned });
                },
                .enode => |pnode| {
                    const list = view.classes.get(eclass_id) orelse return;
                    const p_children = pnode.children();
                    for (list.items) |*en| {
                        if (!lang_mod.matchesNode(Language, pnode, en.*)) continue;
                        const e_children = en.children();
                        if (p_children.len != e_children.len) continue;
                        try self.matchChildrenInView(view, pat, p_children, e_children, 0, subst, out_matches, root_id);
                    }
                },
            }
        }

        fn matchChildrenInView(
            self: *const Self,
            view: *const ScopedClassView,
            pat: Pat,
            p_children: []const Id,
            e_children: []const Id,
            idx: usize,
            subst: *Subst,
            out_matches: *std.ArrayList(pattern_mod.Match),
            root_id: Id,
        ) Allocator.Error!void {
            if (idx == p_children.len) {
                const cloned = try subst.clone(self.allocator);
                errdefer {
                    var tmp = cloned;
                    tmp.deinit(self.allocator);
                }
                try out_matches.append(self.allocator, .{ .root_id = root_id, .subst = cloned });
                return;
            }
            const pat_child = p_children[idx].index();
            const e_child = e_children[idx];

            switch (pat.nodes[pat_child]) {
                .variable => |v| {
                    if (subst.get(v)) |bound| {
                        if (bound != e_child) return;
                        try self.matchChildrenInView(view, pat, p_children, e_children, idx + 1, subst, out_matches, root_id);
                    } else {
                        try subst.put(self.allocator, v, e_child);
                        defer clearSubstVar(subst, v);
                        try self.matchChildrenInView(view, pat, p_children, e_children, idx + 1, subst, out_matches, root_id);
                    }
                },
                .enode => |pnode| {
                    const list = view.classes.get(e_child) orelse return;
                    const sub_p = pnode.children();
                    // Collect sub-substitutions for this child, then continue to `idx + 1`.
                    var sub_matches: std.ArrayList(pattern_mod.Match) = .empty;
                    defer {
                        for (sub_matches.items) |*sm| sm.deinit(self.allocator);
                        sub_matches.deinit(self.allocator);
                    }
                    for (list.items) |*en| {
                        if (!lang_mod.matchesNode(Language, pnode, en.*)) continue;
                        const sub_e = en.children();
                        if (sub_p.len != sub_e.len) continue;
                        try self.matchChildrenInView(view, pat, sub_p, sub_e, 0, subst, &sub_matches, root_id);
                    }
                    for (sub_matches.items) |*sm| {
                        try self.matchChildrenInView(view, pat, p_children, e_children, idx + 1, &sm.subst, out_matches, root_id);
                    }
                },
            }
        }

        fn instantiatePatternInColor(self: *Self, color: ColorId, pat: Pat, subst: *const Subst) Allocator.Error!Id {
            const ids = try self.allocator.alloc(Id, pat.nodes.len);
            defer self.allocator.free(ids);

            for (pat.nodes, 0..) |pnode, idx| {
                switch (pnode) {
                    .variable => |v| {
                        ids[idx] = self.findInColor(color, subst.get(v).?);
                    },
                    .enode => |en| {
                        var copy = try lang_mod.cloneNode(Language, en, self.allocator);
                        defer lang_mod.deinitNode(Language, &copy, self.allocator);
                        for (copy.childrenMut()) |*c| {
                            c.* = ids[c.index()];
                        }
                        ids[idx] = try self.addInColor(color, copy);
                    },
                }
            }
            return ids[pat.rootIndex()];
        }

        /// Applies a single domain-guarded pattern rewrite strictly inside `color`.
        /// If `required_tag != 0` and `!hasAssumption(color, required_tag)`, returns `0` immediately!
        /// Returns the number of new equivalences merged inside `color`.
        pub fn applyGuardedRewrite(
            self: *Self,
            color: ColorId,
            required_tag: u32,
            rule: *const RW,
        ) Allocator.Error!usize {
            if (!self.hasAssumption(color, required_tag)) return 0;
            const lhs = switch (rule.searcher) {
                .pattern => |p| p,
                .custom => return 0,
            };
            const rhs = switch (rule.applier) {
                .pattern => |p| p,
                .custom => return 0,
            };

            var view = try self.buildScopedView(color);
            defer view.deinit(self.allocator);

            var matches: std.ArrayList(pattern_mod.Match) = .empty;
            defer {
                for (matches.items) |*m| m.deinit(self.allocator);
                matches.deinit(self.allocator);
            }

            var subst = Subst{};
            defer subst.deinit(self.allocator);

            var kit = view.classes.keyIterator();
            while (kit.next()) |cid_ptr| {
                const cid = cid_ptr.*;
                try self.matchPatternInView(&view, lhs, lhs.rootIndex(), cid, &subst, &matches, cid);
            }

            var merges: usize = 0;
            for (matches.items) |*m| {
                const rhs_id = try self.instantiatePatternInColor(color, rhs, &m.subst);
                if (try self.unionInColor(color, m.root_id, rhs_id)) {
                    merges += 1;
                }
            }

            if (merges > 0) {
                merges += try self.rebuildColor(color);
            }
            return merges;
        }

        /// Runs bounded equality saturation of `guarded_rules` strictly inside `color`,
        /// firing unconditional rules (`required_tag == 0`) and every guarded rule whose
        /// assumption tag holds in `color` (or any ancestor color).
        /// Returns total number of scoped merges applied.
        pub fn saturateColor(
            self: *Self,
            color: ColorId,
            guarded_rules: []const GuardedRule,
            max_iters: usize,
        ) Allocator.Error!usize {
            var total_merges: usize = 0;
            var iter: usize = 0;
            while (iter < max_iters) : (iter += 1) {
                var iter_merges: usize = 0;
                for (guarded_rules) |*gr| {
                    iter_merges += try self.applyGuardedRewrite(color, gr.required_tag, &gr.rule);
                }
                total_merges += iter_merges;
                if (iter_merges == 0) break;
            }
            return total_merges;
        }

        /// Extracts the minimum-cost acyclic `RecExpr(Language)` for `root` strictly under
        /// `color`'s scoped equivalences (inheriting `.base` + ancestors, isolated from siblings).
        pub fn extractBestInColor(
            self: *const Self,
            comptime CostFn: type,
            allocator: Allocator,
            color: ColorId,
            root: Id,
            cost_fn: *const CostFn,
        ) !struct { expr: lang_mod.RecExpr(Language), cost: CostFn.Cost } {
            const Cost = CostFn.Cost;
            const Ops = extract_mod.CostOps(Cost);

            var view = try self.buildScopedView(color);
            defer view.deinit(self.allocator);

            const n_classes = view.classes.count();
            var class_list: std.ArrayList(Id) = .empty;
            defer class_list.deinit(allocator);
            try class_list.ensureTotalCapacity(allocator, n_classes);

            var id_to_idx = std.AutoHashMapUnmanaged(Id, usize){};
            defer id_to_idx.deinit(allocator);
            try id_to_idx.ensureTotalCapacity(allocator, @intCast(n_classes));

            var kit = view.classes.keyIterator();
            while (kit.next()) |cid_ptr| {
                const idx = class_list.items.len;
                class_list.appendAssumeCapacity(cid_ptr.*);
                id_to_idx.putAssumeCapacity(cid_ptr.*, idx);
            }

            const best_cost = try allocator.alloc(Cost, n_classes);
            defer allocator.free(best_cost);
            @memset(best_cost, Ops.infinity());

            const best_node_idx = try allocator.alloc(?usize, n_classes);
            defer allocator.free(best_node_idx);
            @memset(best_node_idx, null);

            // Bottom-up cycle-free Bellman-Ford fixed point over color-scoped classes.
            var changed = true;
            while (changed) {
                changed = false;
                for (class_list.items, 0..) |cid, ci| {
                    const nodes = view.classes.get(cid).?.items;
                    for (nodes, 0..) |*en, ni| {
                        var total = cost_fn.nodeCost(en);
                        var ok = true;
                        for (en.children()) |ch| {
                            const ch_idx = id_to_idx.get(ch) orelse {
                                ok = false;
                                break;
                            };
                            if (!Ops.isFinite(best_cost[ch_idx])) {
                                ok = false;
                                break;
                            }
                            total = Ops.add(total, best_cost[ch_idx]);
                        }
                        if (ok and Ops.lessThan(total, best_cost[ci])) {
                            best_cost[ci] = total;
                            best_node_idx[ci] = ni;
                            changed = true;
                        }
                    }
                }
            }

            const canon_root = self.findInColor(color, root);
            const root_idx = id_to_idx.get(canon_root) orelse return error.NoAcyclicExtraction;
            if (best_node_idx[root_idx] == null) return error.NoAcyclicExtraction;

            var expr = lang_mod.RecExpr(Language){};
            errdefer expr.deinit(allocator);

            const Emitter = struct {
                alloc: Allocator,
                view: *const ScopedClassView,
                class_list: []const Id,
                id_to_idx: *const std.AutoHashMapUnmanaged(Id, usize),
                best_node_idx: []const ?usize,
                expr: *lang_mod.RecExpr(Language),

                fn emit(em: *@This(), ci: usize) Allocator.Error!Id {
                    const cid = em.class_list[ci];
                    const ni = em.best_node_idx[ci].?;
                    const src = em.view.classes.get(cid).?.items[ni];
                    var copy = try lang_mod.cloneNode(Language, src, em.alloc);
                    errdefer lang_mod.deinitNode(Language, &copy, em.alloc);
                    for (copy.childrenMut()) |*c| {
                        const ch_ci = em.id_to_idx.get(c.*).?;
                        c.* = try em.emit(ch_ci);
                    }
                    const out_id = Id.fromIndex(em.expr.nodes.items.len);
                    try em.expr.nodes.append(em.alloc, copy);
                    return out_id;
                }
            };

            var emitter = Emitter{
                .alloc = allocator,
                .view = &view,
                .class_list = class_list.items,
                .id_to_idx = &id_to_idx,
                .best_node_idx = best_node_idx,
                .expr = &expr,
            };
            _ = try emitter.emit(root_idx);
            return .{ .expr = expr, .cost = best_cost[root_idx] };
        }
    };
}
