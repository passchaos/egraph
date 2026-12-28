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

        /// Searches the entire e-graph for all matches of this pattern using
        /// the compiled bytecode E-Machine and op-tag inverted index when ready.
        /// If `limit` is non-null, stops once `out_matches.items.len >= limit`.
        pub fn search(
            self: Self,
            allocator: Allocator,
            egraph: anytype,
            out_matches: *std.ArrayList(Match),
            limit: ?usize,
        ) Allocator.Error!void {
            const machine_mod = @import("machine.zig");
            var prog = try machine_mod.CompiledProgram(Language).compile(allocator, self);
            defer prog.deinit(allocator);
            try prog.runAll(allocator, egraph, out_matches, limit);
        }

        /// Searches a single canonical e-class `class_id` for matches of this pattern
        /// using the compiled bytecode E-Machine.
        pub fn searchClass(
            self: Self,
            allocator: Allocator,
            egraph: anytype,
            class_id: Id,
            out_matches: *std.ArrayList(Match),
            limit: ?usize,
        ) Allocator.Error!void {
            const machine_mod = @import("machine.zig");
            var prog = try machine_mod.CompiledProgram(Language).compile(allocator, self);
            defer prog.deinit(allocator);
            try prog.runClass(allocator, egraph, class_id, out_matches, limit);
        }

        /// Instantiates this pattern into `egraph` using `subst` and returns
        /// the canonical `Id` of the instantiated root (stack-allocated fast path).
        pub fn apply(
            self: Self,
            egraph: anytype,
            subst: *const Subst,
        ) Allocator.Error!Id {
            var stack_ids: [32]Id = undefined;
            var heap_ids: ?[]Id = null;
            defer if (heap_ids) |h| egraph.allocator.free(h);
            const ids: []Id = if (self.nodes.len <= stack_ids.len)
                stack_ids[0..self.nodes.len]
            else blk: {
                const h = try egraph.allocator.alloc(Id, self.nodes.len);
                heap_ids = h;
                break :blk h;
            };

            for (self.nodes, 0..) |pnode, i| {
                switch (pnode) {
                    .variable => |v| {
                        const bound = subst.get(v) orelse unreachable;
                        ids[i] = egraph.findMut(bound);
                    },
                    .enode => |raw| {
                        if (comptime !lang_mod.hasCustomDeinit(Language)) {
                            var copy = raw;
                            for (copy.childrenMut()) |*c| {
                                c.* = ids[c.index()];
                            }
                            ids[i] = try egraph.add(copy);
                        } else {
                            var copy = try lang_mod.cloneNode(Language, raw, egraph.allocator);
                            defer lang_mod.deinitNode(Language, &copy, egraph.allocator);
                            for (copy.childrenMut()) |*c| {
                                c.* = ids[c.index()];
                            }
                            ids[i] = try egraph.add(copy);
                        }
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
                    if (egraph.explanations != null) {
                        return egraph.unionWithReason(m.root_id, rhs_id, self.name);
                    }
                    return egraph.union_(root, rhs_id);
                },
                .custom => |c| return c.apply_fn(c.ctx, egraph, root, &m.subst),
            }
        }
    };
}

/// Simultaneous multi-pattern matcher & applier (analogous to `egg`'s
/// `MultiPattern` in `multipattern.rs`), matching `k` patterns `(?v_i = pat_i)`
/// with automatic shared-variable unification, cardinality-guided join ordering,
/// and O(1) direct class probes whenever `root_var` is already bound!
///
/// Ideal for multi-output ML graph fusion (`axiom`/`forge`) and cross-stage
/// `physics -> obs -> reward` CSE (`elen`).
pub fn MultiPattern(comptime Language: type) type {
    const Pat = Pattern(Language);
    const machine_mod = @import("machine.zig");
    const Program = machine_mod.CompiledProgram(Language);

    return struct {
        const Self = @This();

        pub const Entry = struct {
            root_var: Var,
            pattern: Pat,
        };

        entries: []const Entry,

        pub fn init(entries: []const Entry) Self {
            return .{ .entries = entries };
        }

        fn mergeCompatible(
            allocator: Allocator,
            egraph: anytype,
            base: *const Subst,
            root_var: Var,
            root_id: Id,
            cand: *const Subst,
        ) Allocator.Error!?Subst {
            const canon_root = egraph.find(root_id);
            if (base.get(root_var)) |existing_root| {
                if (egraph.find(existing_root) != canon_root) return null;
            }
            // Verify every inline variable binding in `cand` agrees with `base`.
            for (cand.inline_bindings, 0..) |cid, vi| {
                if (!cid.isValid()) continue;
                const v = Var.fromIndex(vi);
                const c_canon = egraph.find(cid);
                if (v == root_var and c_canon != canon_root) return null;
                if (base.get(v)) |b_id| {
                    if (egraph.find(b_id) != c_canon) return null;
                }
            }
            for (cand.overflow.items) |entry| {
                const c_canon = egraph.find(entry.id);
                if (entry.variable == root_var and c_canon != canon_root) return null;
                if (base.get(entry.variable)) |b_id| {
                    if (egraph.find(b_id) != c_canon) return null;
                }
            }

            // Compatible! Clone `base` and insert newly bound variables.
            var merged = try base.clone(allocator);
            errdefer merged.deinit(allocator);
            try merged.put(allocator, root_var, canon_root);
            for (cand.inline_bindings, 0..) |cid, vi| {
                if (!cid.isValid()) continue;
                try merged.put(allocator, Var.fromIndex(vi), egraph.find(cid));
            }
            for (cand.overflow.items) |entry| {
                try merged.put(allocator, entry.variable, egraph.find(entry.id));
            }
            return merged;
        }

        /// Searches `egraph` for all simultaneous assignments satisfying every
        /// entry `(?root_var_i = pattern_i)`, appending each unified `Subst` to
        /// `out_substs`.
        pub fn search(
            self: Self,
            allocator: Allocator,
            egraph: anytype,
            out_substs: *std.ArrayList(Subst),
            limit: ?usize,
        ) Allocator.Error!void {
            const k = self.entries.len;
            if (k == 0) return;

            // Pre-compile all entry patterns once.
            var progs = try allocator.alloc(Program, k);
            var compiled_count: usize = 0;
            defer {
                for (progs[0..compiled_count]) |*p| p.deinit(allocator);
                allocator.free(progs);
            }
            for (self.entries, 0..) |ent, idx| {
                progs[idx] = try Program.compile(allocator, ent.pattern);
                compiled_count += 1;
            }

            // Cardinality-guided join order: pick smallest candidate root-op first,
            // then prefer entries whose root_var is already bound or smallest cardinality.
            var order = try allocator.alloc(usize, k);
            defer allocator.free(order);
            var picked = try allocator.alloc(bool, k);
            defer allocator.free(picked);
            @memset(picked, false);

            var bound_mask: u64 = 0;
            for (0..k) |step| {
                var best_idx: usize = 0;
                var best_score: usize = std.math.maxInt(usize);
                var found = false;

                for (0..k) |idx| {
                    if (picked[idx]) continue;
                    const ent = self.entries[idx];
                    const rv = ent.root_var.index();
                    const root_already_bound = rv < 64 and ((bound_mask & (@as(u64, 1) << @as(u6, @intCast(rv)))) != 0);
                    const est_card: usize = if (root_already_bound)
                        0
                    else if (progs[idx].root_op_tag) |tag|
                        (if (egraph.classesForOp(tag)) |sl| sl.len else egraph.classCount()) + 1
                    else
                        egraph.classCount() + 1;

                    if (!found or est_card < best_score) {
                        found = true;
                        best_idx = idx;
                        best_score = est_card;
                    }
                }
                picked[best_idx] = true;
                order[step] = best_idx;

                const rv = self.entries[best_idx].root_var.index();
                if (rv < 64) bound_mask |= @as(u64, 1) << @as(u6, @intCast(rv));
                for (progs[best_idx].var_regs) |vr| {
                    const vi = vr.variable.index();
                    if (vi < 64) bound_mask |= @as(u64, 1) << @as(u6, @intCast(vi));
                }
            }

            const Rec = struct {
                entries: []const Entry,
                progs: []const Program,
                order: []const usize,

                fn exec(
                    r: *const @This(),
                    alloc: Allocator,
                    eg: @TypeOf(egraph),
                    step: usize,
                    cur_subst: *const Subst,
                    out: *std.ArrayList(Subst),
                    lim: ?usize,
                ) Allocator.Error!void {
                    if (lim) |l| {
                        if (out.items.len >= l) return;
                    }
                    if (step == r.order.len) {
                        var cloned = try cur_subst.clone(alloc);
                        errdefer cloned.deinit(alloc);
                        try out.append(alloc, cloned);
                        return;
                    }

                    const idx = r.order[step];
                    const ent = r.entries[idx];
                    const prog = &r.progs[idx];

                    var local: std.ArrayList(Match) = .empty;
                    defer {
                        for (local.items) |*m| m.deinit(alloc);
                        local.deinit(alloc);
                    }

                    if (cur_subst.get(ent.root_var)) |bound_root| {
                        try prog.runClass(alloc, eg, bound_root, &local, null);
                    } else {
                        try prog.runAll(alloc, eg, &local, null);
                    }

                    for (local.items) |*m| {
                        if (lim) |l| {
                            if (out.items.len >= l) return;
                        }
                        if (try mergeCompatible(alloc, eg, cur_subst, ent.root_var, m.root_id, &m.subst)) |next_s| {
                            var owned = next_s;
                            defer owned.deinit(alloc);
                            try r.exec(alloc, eg, step + 1, &owned, out, lim);
                        }
                    }
                }
            };

            const rec = Rec{ .entries = self.entries, .progs = progs, .order = order };
            var empty_subst: Subst = .{};
            defer empty_subst.deinit(allocator);
            try rec.exec(allocator, egraph, 0, &empty_subst, out_substs, limit);
        }

        /// Instantiates every entry `(?root_var_i = pattern_i)` in order into `egraph`,
        /// unioning with `subst.get(root_var_i)` when already bound (or binding fresh
        /// intermediate variables in a working substitution for subsequent entries).
        /// Returns `true` if any union merged distinct e-classes or added new nodes.
        pub fn apply(
            self: Self,
            egraph: anytype,
            subst: *const Subst,
            rule_name: ?[]const u8,
        ) Allocator.Error!bool {
            var work = try subst.clone(egraph.allocator);
            defer work.deinit(egraph.allocator);

            var mutated = false;
            const nodes_before = egraph.nodeCount();
            for (self.entries) |ent| {
                const rhs_id = try ent.pattern.apply(egraph, &work);
                if (work.get(ent.root_var)) |existing| {
                    const merged = if (egraph.explanations != null and rule_name != null)
                        try egraph.unionWithReason(existing, rhs_id, rule_name.?)
                    else
                        try egraph.union_(existing, rhs_id);
                    if (merged) mutated = true;
                    try work.put(egraph.allocator, ent.root_var, egraph.findMut(existing));
                } else {
                    try work.put(egraph.allocator, ent.root_var, rhs_id);
                }
            }
            if (egraph.nodeCount() != nodes_before) mutated = true;
            return mutated;
        }
    };
}

/// Multi-pattern rewrite rule `lhs_multi => rhs_multi` that can run standalone
/// or convert directly into a standard `Rewrite(Language, Analysis)` via `.asRewrite()`
/// for use inside `Runner` (including BackoffScheduler and Parallel Search!).
pub fn MultiRewrite(comptime Language: type, comptime Analysis: type) type {
    const EG = egraph_mod.EGraph(Language, Analysis);
    const MP = MultiPattern(Language);
    const RW = Rewrite(Language, Analysis);

    return struct {
        const Self = @This();

        pub const ConditionFn = *const fn (egraph: *const EG, subst: *const Subst) bool;

        name: []const u8,
        lhs: MP,
        rhs: MP,
        condition: ?ConditionFn = null,

        pub fn init(name: []const u8, lhs: MP, rhs: MP) Self {
            return .{ .name = name, .lhs = lhs, .rhs = rhs };
        }

        pub fn initConditional(name: []const u8, lhs: MP, rhs: MP, condition: ConditionFn) Self {
            return .{ .name = name, .lhs = lhs, .rhs = rhs, .condition = condition };
        }

        /// Adapts this `MultiRewrite` into a standard `Rewrite` compatible with `Runner`.
        /// Note: `self` must outlive the returned `Rewrite`.
        pub fn asRewrite(self: *const Self) RW {
            const first_var: ?Var = if (self.lhs.entries.len > 0) self.lhs.entries[0].root_var else null;
            _ = first_var;
            return .{
                .name = self.name,
                .searcher = .{
                    .custom = .{
                        .ctx = @ptrCast(@constCast(self)),
                        .search_fn = searchAdapter,
                    },
                },
                .applier = .{
                    .custom = .{
                        .ctx = @ptrCast(@constCast(self)),
                        .apply_fn = applyAdapter,
                    },
                },
                .condition = null,
            };
        }

        fn searchAdapter(
            ctx: ?*anyopaque,
            allocator: Allocator,
            egraph: *const EG,
            out_matches: *std.ArrayList(Match),
            limit: ?usize,
        ) Allocator.Error!void {
            const self: *const Self = @ptrCast(@alignCast(ctx.?));
            var substs: std.ArrayList(Subst) = .empty;
            defer {
                for (substs.items) |*s| s.deinit(allocator);
                substs.deinit(allocator);
            }
            try self.lhs.search(allocator, egraph, &substs, limit);
            const anchor_var: ?Var = if (self.lhs.entries.len > 0) self.lhs.entries[0].root_var else null;
            for (substs.items) |*s| {
                const root_id: Id = if (anchor_var) |av| (s.get(av) orelse .invalid) else .invalid;
                const moved = s.*;
                s.* = .{};
                errdefer {
                    var tmp = moved;
                    tmp.deinit(allocator);
                }
                try out_matches.append(allocator, .{ .root_id = root_id, .subst = moved });
            }
        }

        fn applyAdapter(
            ctx: ?*anyopaque,
            egraph: *EG,
            _: Id,
            subst: *const Subst,
        ) Allocator.Error!bool {
            const self: *const Self = @ptrCast(@alignCast(ctx.?));
            if (self.condition) |cond| {
                if (!cond(egraph, subst)) return false;
            }
            return self.rhs.apply(egraph, subst, self.name);
        }
    };
}
