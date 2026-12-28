const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang_mod = @import("language.zig");
const egraph_mod = @import("egraph.zig");

/// Pattern variable handle (`?0`, `?1`, ...).
pub const Var = enum(u16) {
    _,

    pub inline fn fromIndex(idx: usize) Var {
        std.debug.assert(idx <= std.math.maxInt(u16));
        return @enumFromInt(@as(u16, @intCast(idx)));
    }

    pub inline fn index(self: Var) usize {
        return @intCast(@intFromEnum(self));
    }
};

/// Variable-to-e-class substitution produced by e-matching.
/// Stores up to 16 variables inline with zero heap allocation, spilling to a
/// dynamic list only for patterns referencing variable indices >= 16.
pub const Subst = struct {
    pub const inline_cap = 16;

    pub const OverflowEntry = struct {
        variable: Var,
        id: Id,
    };

    inline_bindings: [inline_cap]Id = [_]Id{.invalid} ** inline_cap,
    overflow: std.ArrayList(OverflowEntry) = .empty,

    pub fn deinit(self: *Subst, allocator: Allocator) void {
        self.overflow.deinit(allocator);
        self.* = .{};
    }

    pub fn clone(self: *const Subst, allocator: Allocator) Allocator.Error!Subst {
        var out: Subst = .{
            .inline_bindings = self.inline_bindings,
        };
        if (self.overflow.items.len > 0) {
            try out.overflow.appendSlice(allocator, self.overflow.items);
        }
        return out;
    }

    pub fn get(self: *const Subst, variable: Var) ?Id {
        const idx = variable.index();
        if (idx < inline_cap) {
            const id = self.inline_bindings[idx];
            return if (id.isValid()) id else null;
        }
        for (self.overflow.items) |entry| {
            if (entry.variable == variable) return entry.id;
        }
        return null;
    }

    pub fn put(self: *Subst, allocator: Allocator, variable: Var, id: Id) Allocator.Error!void {
        const idx = variable.index();
        if (idx < inline_cap) {
            self.inline_bindings[idx] = id;
            return;
        }
        for (self.overflow.items) |*entry| {
            if (entry.variable == variable) {
                entry.id = id;
                return;
            }
        }
        try self.overflow.append(allocator, .{ .variable = variable, .id = id });
    }
};

/// A single match of a pattern against an e-class root.
pub const Match = struct {
    root_id: Id,
    subst: Subst,

    pub fn deinit(self: *Match, allocator: Allocator) void {
        self.subst.deinit(allocator);
    }
};

/// Node inside a `Pattern(Language)`: either a pattern variable or an e-node
/// whose child `Id`s are topological indices into `Pattern.nodes`.
pub fn PatternNode(comptime Language: type) type {
    lang_mod.validateLanguage(Language);
    return union(enum) {
        variable: Var,
        enode: Language,
    };
}

/// Borrowed/comptime pattern view over a topological slice of `PatternNode(Language)`.
/// The last element (`nodes[nodes.len - 1]`) is the pattern root.
pub fn Pattern(comptime Language: type) type {
    lang_mod.validateLanguage(Language);
    const PNode = PatternNode(Language);

    return struct {
        const Self = @This();

        nodes: []const PNode,

        pub fn fromSlice(nodes: []const PNode) Self {
            std.debug.assert(nodes.len > 0);
            return .{ .nodes = nodes };
        }

        pub inline fn rootIndex(self: Self) usize {
            return self.nodes.len - 1;
        }

        /// Searches the entire e-graph for all matches of this pattern.
        /// If `limit` is non-null, stops once `out_matches.items.len >= limit`.
        pub fn search(
            self: Self,
            allocator: Allocator,
            egraph: anytype,
            out_matches: *std.ArrayList(Match),
            limit: ?usize,
        ) Allocator.Error!void {
            for (egraph.classIds()) |cid| {
                if (limit) |lim| {
                    if (out_matches.items.len >= lim) return;
                }
                try self.searchClass(allocator, egraph, cid, out_matches, limit);
            }
        }

        /// Searches a single canonical e-class `class_id` for matches of this pattern.
        pub fn searchClass(
            self: Self,
            allocator: Allocator,
            egraph: anytype,
            class_id: Id,
            out_matches: *std.ArrayList(Match),
            limit: ?usize,
        ) Allocator.Error!void {
            const canon = egraph.find(class_id);
            var substs: std.ArrayList(Subst) = .empty;
            defer {
                for (substs.items) |*s| s.deinit(allocator);
                substs.deinit(allocator);
            }

            const remaining_limit: ?usize = if (limit) |lim|
                if (out_matches.items.len >= lim) return else lim - out_matches.items.len
            else
                null;

            var initial: Subst = .{};
            try self.matchNode(allocator, egraph, self.rootIndex(), canon, &initial, &substs, remaining_limit);

            try out_matches.ensureUnusedCapacity(allocator, substs.items.len);
            for (substs.items) |*s| {
                out_matches.appendAssumeCapacity(.{
                    .root_id = canon,
                    .subst = s.*,
                });
                s.* = .{};
            }
            substs.clearRetainingCapacity();
        }

        fn matchNode(
            self: Self,
            allocator: Allocator,
            egraph: anytype,
            pat_idx: usize,
            class_id: Id,
            base_subst: *const Subst,
            out_substs: *std.ArrayList(Subst),
            limit: ?usize,
        ) Allocator.Error!void {
            if (limit) |lim| {
                if (out_substs.items.len >= lim) return;
            }
            const canon = egraph.find(class_id);
            switch (self.nodes[pat_idx]) {
                .variable => |v| {
                    if (base_subst.get(v)) |bound| {
                        if (egraph.find(bound) == canon) {
                            var copy = try base_subst.clone(allocator);
                            errdefer copy.deinit(allocator);
                            try out_substs.append(allocator, copy);
                        }
                    } else {
                        var copy = try base_subst.clone(allocator);
                        errdefer copy.deinit(allocator);
                        try copy.put(allocator, v, canon);
                        try out_substs.append(allocator, copy);
                    }
                },
                .enode => |p_node| {
                    const eclass = egraph.getClass(canon);
                    const p_children = p_node.children();

                    var current: std.ArrayList(Subst) = .empty;
                    defer {
                        for (current.items) |*s| s.deinit(allocator);
                        current.deinit(allocator);
                    }
                    var next: std.ArrayList(Subst) = .empty;
                    defer {
                        for (next.items) |*s| s.deinit(allocator);
                        next.deinit(allocator);
                    }

                    for (eclass.nodes.items) |enode| {
                        if (limit) |lim| {
                            if (out_substs.items.len >= lim) return;
                        }
                        if (!lang_mod.matchesNode(Language, p_node, enode)) continue;

                        const e_children = enode.children();
                        if (p_children.len == 0) {
                            var copy = try base_subst.clone(allocator);
                            errdefer copy.deinit(allocator);
                            try out_substs.append(allocator, copy);
                            continue;
                        }

                        for (current.items) |*s| s.deinit(allocator);
                        current.clearRetainingCapacity();

                        var seed = try base_subst.clone(allocator);
                        errdefer seed.deinit(allocator);
                        try current.append(allocator, seed);

                        for (p_children, e_children) |p_child, e_child| {
                            for (next.items) |*s| s.deinit(allocator);
                            next.clearRetainingCapacity();

                            for (current.items) |*s| {
                                try self.matchNode(
                                    allocator,
                                    egraph,
                                    p_child.index(),
                                    e_child,
                                    s,
                                    &next,
                                    limit,
                                );
                                if (limit) |lim| {
                                    if (next.items.len >= lim) break;
                                }
                            }

                            std.mem.swap(std.ArrayList(Subst), &current, &next);
                            if (current.items.len == 0) break;
                        }

                        for (current.items) |*s| {
                            if (limit) |lim| {
                                if (out_substs.items.len >= lim) break;
                            }
                            try out_substs.append(allocator, s.*);
                            s.* = .{};
                        }
                    }
                },
            }
        }

        /// Instantiates this pattern into `egraph` using `subst` and returns
        /// the canonical `Id` of the instantiated root.
        pub fn apply(
            self: Self,
            egraph: anytype,
            subst: *const Subst,
        ) Allocator.Error!Id {
            var ids = try egraph.allocator.alloc(Id, self.nodes.len);
            defer egraph.allocator.free(ids);

            for (self.nodes, 0..) |pnode, i| {
                switch (pnode) {
                    .variable => |v| {
                        const bound = subst.get(v) orelse unreachable;
                        ids[i] = egraph.findMut(bound);
                    },
                    .enode => |raw| {
                        var copy = try lang_mod.cloneNode(Language, raw, egraph.allocator);
                        defer lang_mod.deinitNode(Language, &copy, egraph.allocator);
                        for (copy.childrenMut()) |*c| {
                            c.* = ids[c.index()];
                        }
                        ids[i] = try egraph.add(copy);
                    },
                }
            }
            return ids[self.nodes.len - 1];
        }
    };
}

/// Heap-owned pattern constructed dynamically via `PatternBuilder`.
pub fn OwnedPattern(comptime Language: type) type {
    const PNode = PatternNode(Language);
    return struct {
        const Self = @This();

        nodes: []PNode,

        pub fn asPattern(self: *const Self) Pattern(Language) {
            return Pattern(Language).fromSlice(self.nodes);
        }

        pub fn deinit(self: *Self, allocator: Allocator) void {
            if (comptime lang_mod.hasCustomDeinit(Language)) {
                for (self.nodes) |*pnode| {
                    switch (pnode.*) {
                        .enode => |*n| lang_mod.deinitNode(Language, n, allocator),
                        .variable => {},
                    }
                }
            }
            allocator.free(self.nodes);
            self.* = .{ .nodes = &.{} };
        }
    };
}

/// Ergonomic builder for constructing `OwnedPattern(Language)` programmatically.
pub fn PatternBuilder(comptime Language: type) type {
    const PNode = PatternNode(Language);
    return struct {
        const Self = @This();

        allocator: Allocator,
        nodes: std.ArrayList(PNode) = .empty,

        pub fn init(allocator: Allocator) Self {
            return .{ .allocator = allocator };
        }

        pub fn deinit(self: *Self) void {
            if (comptime lang_mod.hasCustomDeinit(Language)) {
                for (self.nodes.items) |*pnode| {
                    switch (pnode.*) {
                        .enode => |*n| lang_mod.deinitNode(Language, n, self.allocator),
                        .variable => {},
                    }
                }
            }
            self.nodes.deinit(self.allocator);
            self.* = undefined;
        }

        pub fn variable(self: *Self, var_index: usize) Allocator.Error!Id {
            const id = Id.fromIndex(self.nodes.items.len);
            try self.nodes.append(self.allocator, .{ .variable = Var.fromIndex(var_index) });
            return id;
        }

        pub fn node(self: *Self, enode: Language) Allocator.Error!Id {
            const id = Id.fromIndex(self.nodes.items.len);
            var copy = try lang_mod.cloneNode(Language, enode, self.allocator);
            errdefer lang_mod.deinitNode(Language, &copy, self.allocator);
            try self.nodes.append(self.allocator, .{ .enode = copy });
            return id;
        }

        pub fn buildOwned(self: *Self) Allocator.Error!OwnedPattern(Language) {
            const owned = try self.nodes.toOwnedSlice(self.allocator);
            return .{ .nodes = owned };
        }
    };
}

/// Rewrite rule combining a `Searcher`, optional `Analysis`-aware guard `condition`,
/// and an `Applier` (declarative `Pattern` or arbitrary Zig callback).
pub fn Rewrite(comptime Language: type, comptime Analysis: type) type {
    const EG = egraph_mod.EGraph(Language, Analysis);
    const Pat = Pattern(Language);

    return struct {
        const Self = @This();

        pub const ConditionFn = *const fn (egraph: *const EG, root_id: Id, subst: *const Subst) bool;

        pub const CustomSearchFn = *const fn (
            ctx: ?*anyopaque,
            allocator: Allocator,
            egraph: *const EG,
            out_matches: *std.ArrayList(Match),
            limit: ?usize,
        ) Allocator.Error!void;

        pub const CustomApplyFn = *const fn (
            ctx: ?*anyopaque,
            egraph: *EG,
            root_id: Id,
            subst: *const Subst,
        ) Allocator.Error!bool;

        pub const Searcher = union(enum) {
            pattern: Pat,
            custom: struct {
                ctx: ?*anyopaque = null,
                search_fn: CustomSearchFn,
            },
        };

        pub const Applier = union(enum) {
            pattern: Pat,
            custom: struct {
                ctx: ?*anyopaque = null,
                apply_fn: CustomApplyFn,
            },
        };

        name: []const u8,
        searcher: Searcher,
        applier: Applier,
        condition: ?ConditionFn = null,

        pub fn init(name: []const u8, lhs: Pat, rhs: Pat) Self {
            return .{
                .name = name,
                .searcher = .{ .pattern = lhs },
                .applier = .{ .pattern = rhs },
                .condition = null,
            };
        }

        pub fn initConditional(name: []const u8, lhs: Pat, rhs: Pat, condition: ConditionFn) Self {
            return .{
                .name = name,
                .searcher = .{ .pattern = lhs },
                .applier = .{ .pattern = rhs },
                .condition = condition,
            };
        }

        pub fn initCustomApplier(
            name: []const u8,
            lhs: Pat,
            ctx: ?*anyopaque,
            apply_fn: CustomApplyFn,
            condition: ?ConditionFn,
        ) Self {
            return .{
                .name = name,
                .searcher = .{ .pattern = lhs },
                .applier = .{ .custom = .{ .ctx = ctx, .apply_fn = apply_fn } },
                .condition = condition,
            };
        }

        pub fn search(
            self: *const Self,
            allocator: Allocator,
            egraph: *const EG,
            out_matches: *std.ArrayList(Match),
            limit: ?usize,
        ) Allocator.Error!void {
            switch (self.searcher) {
                .pattern => |pat| try pat.search(allocator, egraph, out_matches, limit),
                .custom => |c| try c.search_fn(c.ctx, allocator, egraph, out_matches, limit),
            }
        }

        /// Applies a single match if its optional condition holds.
        /// Returns `true` if the application mutated/merged classes in `egraph`.
        pub fn applyMatch(
            self: *const Self,
            egraph: *EG,
            m: *const Match,
        ) Allocator.Error!bool {
            const root = egraph.findMut(m.root_id);
            if (self.condition) |cond| {
                if (!cond(egraph, root, &m.subst)) return false;
            }
            switch (self.applier) {
                .pattern => |rhs| {
                    const rhs_id = try rhs.apply(egraph, &m.subst);
                    return egraph.union_(root, rhs_id);
                },
                .custom => |c| return c.apply_fn(c.ctx, egraph, root, &m.subst),
            }
        }
    };
}
