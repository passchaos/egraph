const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang_mod = @import("language.zig");
const pattern_mod = @import("pattern.zig");

pub const Var = pattern_mod.Var;
pub const Subst = pattern_mod.Subst;
pub const Match = pattern_mod.Match;

/// Compact flat match stream storing [root_id, var_0, ..., var_{k-1}] per match
/// (8-16 bytes/match vs 96 bytes for full Match/Subst, slashing peak RSS and
/// L3 cache bandwidth by 6x-12x during large-scale multi-core saturation!).
pub const CompactMatchBuf = struct {
    ids: std.ArrayList(Id) = .empty,
    stride: u16 = 1,
    /// Exact total raw matches discovered (including monotone no-op matches elided
    /// during parallel read-only search) so BackoffScheduler & reports stay exact.
    raw_matches: usize = 0,

    pub inline fn storedCount(self: *const CompactMatchBuf) usize {
        return if (self.stride == 0) 0 else self.ids.items.len / self.stride;
    }

    pub fn clearRetainingCapacity(self: *CompactMatchBuf) void {
        self.ids.clearRetainingCapacity();
        self.raw_matches = 0;
    }

    pub fn clearAndFree(self: *CompactMatchBuf, allocator: Allocator) void {
        self.ids.clearAndFree(allocator);
        self.raw_matches = 0;
    }

    pub fn deinit(self: *CompactMatchBuf, allocator: Allocator) void {
        self.ids.deinit(allocator);
        self.* = .{};
    }
};

/// Compiled flat-bytecode E-Machine program for fast, zero-allocation e-matching
/// (inspired by `egg`'s `machine.rs`, upgraded with comptime `opTag` filtering,
/// stack-resident registers, single-bind fast paths, and semi-naive metadata).
pub fn CompiledProgram(comptime Language: type) type {
    const Pat = pattern_mod.Pattern(Language);

    return struct {
        const Self = @This();

        pub const VarReg = struct {
            variable: Var,
            reg: u16,
        };

        pub const LookupItem = union(enum) {
            enode: Language,
            reg: u16,
        };

        pub const Inst = union(enum) {
            bind: struct {
                node: Language,
                op_tag: u32,
                src_reg: u16,
                out_reg: u16,
                arity: u8,
            },
            compare: struct {
                reg_a: u16,
                reg_b: u16,
            },
            lookup: struct {
                term_start: u16,
                term_len: u16,
                target_reg: u16,
                is_const: bool = false,
            },
            scan: struct {
                out_reg: u16,
                op_tag: ?u32,
            },
        };

        instructions: []Inst = &.{},
        lookup_terms: []LookupItem = &.{},
        var_regs: []VarReg = &.{},
        root_op_tag: ?u32 = null,
        non_var_depth: u16 = 0,
        total_depth: u16 = 0,
        num_regs: u16 = 1,

        pub fn deinit(self: *Self, allocator: Allocator) void {
            if (comptime lang_mod.hasCustomDeinit(Language)) {
                for (self.instructions) |*inst| {
                    switch (inst.*) {
                        .bind => |*b| lang_mod.deinitNode(Language, &b.node, allocator),
                        else => {},
                    }
                }
                for (self.lookup_terms) |*item| {
                    switch (item.*) {
                        .enode => |*n| lang_mod.deinitNode(Language, n, allocator),
                        .reg => {},
                    }
                }
            }
            if (self.instructions.len > 0) allocator.free(self.instructions);
            if (self.lookup_terms.len > 0) allocator.free(self.lookup_terms);
            if (self.var_regs.len > 0) allocator.free(self.var_regs);
            self.* = .{};
        }

        /// Compiles a `Pattern(Language)` into an optimized flat bytecode program.
        pub fn compile(allocator: Allocator, pat: Pat) Allocator.Error!Self {
            const n = pat.nodes.len;
            std.debug.assert(n > 0);

            // Stack-allocated compiler scratch buffers for patterns <= 32 nodes (zero temp heap allocs!).
            var stack_depths: [32]u16 = undefined;
            var heap_depths: ?[]u16 = null;
            defer if (heap_depths) |h| allocator.free(h);
            const depths: []u16 = if (n <= 32) stack_depths[0..n] else blk: {
                const h = try allocator.alloc(u16, n);
                heap_depths = h;
                break :blk h;
            };
            @memset(depths, 0);

            var non_var_depth: u16 = 0;
            var total_depth: u16 = 0;
            var i: usize = n;
            while (i > 0) {
                i -= 1;
                const d = depths[i];
                if (d > total_depth) total_depth = d;
                switch (pat.nodes[i]) {
                    .variable => {},
                    .enode => |node| {
                        if (d > non_var_depth) non_var_depth = d;
                        for (node.children()) |ch| {
                            const ci = ch.index();
                            if (d + 1 > depths[ci]) depths[ci] = d + 1;
                        }
                    },
                }
            }

            var stack_masks: [32]u64 = undefined;
            var heap_masks: ?[]u64 = null;
            defer if (heap_masks) |h| allocator.free(h);
            const var_masks: []u64 = if (n <= 32) stack_masks[0..n] else blk: {
                const h = try allocator.alloc(u64, n);
                heap_masks = h;
                break :blk h;
            };

            var stack_high: [32]bool = undefined;
            var heap_high: ?[]bool = null;
            defer if (heap_high) |h| allocator.free(h);
            const has_high_var: []bool = if (n <= 32) stack_high[0..n] else blk: {
                const h = try allocator.alloc(bool, n);
                heap_high = h;
                break :blk h;
            };

            var stack_sizes: [32]u32 = undefined;
            var heap_sizes: ?[]u32 = null;
            defer if (heap_sizes) |h| allocator.free(h);
            const subtree_size: []u32 = if (n <= 32) stack_sizes[0..n] else blk: {
                const h = try allocator.alloc(u32, n);
                heap_sizes = h;
                break :blk h;
            };

            for (pat.nodes, 0..) |pnode, idx| {
                switch (pnode) {
                    .variable => |v| {
                        const vi = v.index();
                        if (vi < 64) {
                            var_masks[idx] = @as(u64, 1) << @as(u6, @intCast(vi));
                            has_high_var[idx] = false;
                        } else {
                            var_masks[idx] = 0;
                            has_high_var[idx] = true;
                        }
                        subtree_size[idx] = 1;
                    },
                    .enode => |node| {
                        var mask: u64 = 0;
                        var high = false;
                        var sz: u32 = 1;
                        for (node.children()) |ch| {
                            const ci = ch.index();
                            mask |= var_masks[ci];
                            high = high or has_high_var[ci];
                            sz += subtree_size[ci];
                        }
                        var_masks[idx] = mask;
                        has_high_var[idx] = high;
                        subtree_size[idx] = sz;
                    },
                }
            }

            var insts: std.ArrayList(Inst) = .empty;
            errdefer {
                if (comptime lang_mod.hasCustomDeinit(Language)) {
                    for (insts.items) |*inst| {
                        switch (inst.*) {
                            .bind => |*b| lang_mod.deinitNode(Language, &b.node, allocator),
                            else => {},
                        }
                    }
                }
                insts.deinit(allocator);
            }

            var lookup_terms: std.ArrayList(LookupItem) = .empty;
            errdefer {
                if (comptime lang_mod.hasCustomDeinit(Language)) {
                    for (lookup_terms.items) |*item| {
                        switch (item.*) {
                            .enode => |*en| lang_mod.deinitNode(Language, en, allocator),
                            .reg => {},
                        }
                    }
                }
                lookup_terms.deinit(allocator);
            }

            var var_regs: std.ArrayList(VarReg) = .empty;
            errdefer var_regs.deinit(allocator);

            var bound_mask: u64 = 0;

            const TodoItem = struct {
                pat_idx: usize,
                reg: u16,
            };
            var todo: std.ArrayList(TodoItem) = .empty;
            defer todo.deinit(allocator);

            var next_reg: u16 = 1; // reg 0 holds root e-class ID
            const root_idx = pat.rootIndex();
            const root_op_tag: ?u32 = switch (pat.nodes[root_idx]) {
                .variable => null,
                .enode => |*en| lang_mod.opTag(Language, en),
            };

            // Add root to todo / var_regs.
            try addTodo(allocator, pat, root_idx, 0, &var_regs, &bound_mask, &insts, &todo);

            // Greedy compiler scheduling: grounded Lookup first, then fewest free vars, then smallest subtree.
            while (todo.items.len > 0) {
                var best_pos: usize = 0;
                var best_ground = false;
                var best_free: u32 = std.math.maxInt(u32);
                var best_size: u32 = std.math.maxInt(u32);

                for (todo.items, 0..) |item, pos| {
                    const pi = item.pat_idx;
                    const is_ground = !has_high_var[pi] and ((var_masks[pi] & ~bound_mask) == 0);
                    const free_cnt: u32 = if (has_high_var[pi]) 100 else @popCount(var_masks[pi] & ~bound_mask);
                    const sz = subtree_size[pi];

                    const better = if (pos == 0) true else blk: {
                        if (is_ground != best_ground) break :blk is_ground;
                        if (free_cnt != best_free) break :blk free_cnt < best_free;
                        break :blk sz < best_size;
                    };
                    if (better) {
                        best_pos = pos;
                        best_ground = is_ground;
                        best_free = free_cnt;
                        best_size = sz;
                    }
                }

                const chosen = todo.orderedRemove(best_pos);
                const pnode = pat.nodes[chosen.pat_idx].enode;
                const ch = pnode.children();

                // Emit O(1) hashcons `lookup` when subterm is completely grounded and non-leaf
                // (or leaf when not at root — note: leaf bind is also fast, lookup avoids scanning class nodes!).
                if (best_ground and chosen.pat_idx != root_idx and (comptime !lang_mod.hasCustomDeinit(Language))) {
                    const start: u16 = @intCast(lookup_terms.items.len);
                    try emitLookupSubterm(allocator, pat, chosen.pat_idx, var_regs.items, &lookup_terms);
                    const term_len: u16 = @intCast(lookup_terms.items.len - start);
                    const is_const = !has_high_var[chosen.pat_idx] and var_masks[chosen.pat_idx] == 0;
                    try insts.append(allocator, .{
                        .lookup = .{
                            .term_start = start,
                            .term_len = term_len,
                            .target_reg = chosen.reg,
                            .is_const = is_const,
                        },
                    });
                } else {
                    const out_reg = next_reg;
                    next_reg += @intCast(ch.len);

                    var node_copy = try lang_mod.cloneNode(Language, pnode, allocator);
                    errdefer lang_mod.deinitNode(Language, &node_copy, allocator);

                    const tag = lang_mod.opTag(Language, &node_copy);
                    try insts.append(allocator, .{
                        .bind = .{
                            .node = node_copy,
                            .op_tag = tag,
                            .src_reg = chosen.reg,
                            .out_reg = out_reg,
                            .arity = @intCast(ch.len),
                        },
                    });

                    for (ch, 0..) |child_id, ci| {
                        try addTodo(
                            allocator,
                            pat,
                            child_id.index(),
                            out_reg + @as(u16, @intCast(ci)),
                            &var_regs,
                            &bound_mask,
                            &insts,
                            &todo,
                        );
                    }
                }
            }

            const owned_insts = try insts.toOwnedSlice(allocator);
            errdefer {
                if (comptime lang_mod.hasCustomDeinit(Language)) {
                    for (owned_insts) |*inst| {
                        switch (inst.*) {
                            .bind => |*b| lang_mod.deinitNode(Language, &b.node, allocator),
                            else => {},
                        }
                    }
                }
                allocator.free(owned_insts);
            }
            const owned_lookup = try lookup_terms.toOwnedSlice(allocator);
            errdefer {
                if (comptime lang_mod.hasCustomDeinit(Language)) {
                    for (owned_lookup) |*item| {
                        switch (item.*) {
                            .enode => |*en| lang_mod.deinitNode(Language, en, allocator),
                            .reg => {},
                        }
                    }
                }
                allocator.free(owned_lookup);
            }
            const owned_vars = try var_regs.toOwnedSlice(allocator);

            // Non-linear patterns (containing a `.compare` instruction, e.g. `sub(?a, ?a)`)
            // can newly match when two child variable classes merge, requiring `total_depth` hops!
            var effective_hops = non_var_depth;
            for (owned_insts) |inst| {
                if (inst == .compare) {
                    effective_hops = total_depth;
                    break;
                }
            }

            return .{
                .instructions = owned_insts,
                .lookup_terms = owned_lookup,
                .var_regs = owned_vars,
                .root_op_tag = root_op_tag,
                .non_var_depth = effective_hops,
                .total_depth = total_depth,
                .num_regs = next_reg,
            };
        }

        fn findVarReg(var_regs: []const VarReg, v: Var) ?u16 {
            for (var_regs) |vr| {
                if (vr.variable == v) return vr.reg;
            }
            return null;
        }

        fn addTodo(
            allocator: Allocator,
            pat: Pat,
            pat_idx: usize,
            reg: u16,
            var_regs: *std.ArrayList(VarReg),
            bound_mask: *u64,
            insts: *std.ArrayList(Inst),
            todo: anytype,
        ) Allocator.Error!void {
            switch (pat.nodes[pat_idx]) {
                .variable => |v| {
                    if (findVarReg(var_regs.items, v)) |existing_reg| {
                        try insts.append(allocator, .{ .compare = .{ .reg_a = reg, .reg_b = existing_reg } });
                    } else {
                        try var_regs.append(allocator, .{ .variable = v, .reg = reg });
                        const vi = v.index();
                        if (vi < 64) {
                            bound_mask.* |= @as(u64, 1) << @as(u6, @intCast(vi));
                        }
                    }
                },
                .enode => {
                    try todo.append(allocator, .{ .pat_idx = pat_idx, .reg = reg });
                },
            }
        }

        fn emitLookupSubterm(
            allocator: Allocator,
            pat: Pat,
            pat_idx: usize,
            var_regs: []const VarReg,
            out_terms: *std.ArrayList(LookupItem),
        ) Allocator.Error!void {
            const base = out_terms.items.len;
            _ = try emitLookupRec(allocator, pat, pat_idx, base, var_regs, out_terms);
        }

        fn emitLookupRec(
            allocator: Allocator,
            pat: Pat,
            pat_idx: usize,
            base: usize,
            var_regs: []const VarReg,
            out_terms: *std.ArrayList(LookupItem),
        ) Allocator.Error!u32 {
            switch (pat.nodes[pat_idx]) {
                .variable => |v| {
                    const reg = findVarReg(var_regs, v).?;
                    const local_idx: u32 = @intCast(out_terms.items.len - base);
                    try out_terms.append(allocator, .{ .reg = reg });
                    return local_idx;
                },
                .enode => |raw| {
                    var copy = try lang_mod.cloneNode(Language, raw, allocator);
                    errdefer lang_mod.deinitNode(Language, &copy, allocator);
                    for (copy.childrenMut()) |*c| {
                        const child_local = try emitLookupRec(allocator, pat, c.index(), base, var_regs, out_terms);
                        c.* = Id.fromRaw(child_local);
                    }
                    const local_idx: u32 = @intCast(out_terms.items.len - base);
                    try out_terms.append(allocator, .{ .enode = copy });
                    return local_idx;
                },
            }
        }

        /// Materializes a `Subst` from the current register file.
        pub inline fn materializeSubst(self: *const Self, allocator: Allocator, regs: []const Id) Allocator.Error!Subst {
            var subst: Subst = .{};
            errdefer subst.deinit(allocator);
            for (self.var_regs) |vr| {
                const idx = vr.variable.index();
                if (idx < Subst.inline_cap) {
                    subst.inline_bindings[idx] = regs[vr.reg];
                } else {
                    try subst.overflow.append(allocator, .{ .variable = vr.variable, .id = regs[vr.reg] });
                }
            }
            return subst;
        }

        /// Runs the compiled program on a single e-class `class_id` (zero allocations during backtracking).
        pub fn runClass(
            self: *const Self,
            allocator: Allocator,
            egraph: anytype,
            class_id: Id,
            out_matches: *std.ArrayList(Match),
            limit: ?usize,
        ) Allocator.Error!void {
            const single = [_]Id{class_id};
            try self.runOnClasses(allocator, egraph, &single, out_matches, limit);
        }

        /// Pre-resolves all variable-free ground `lookup` instructions ONCE before
        /// scanning classes. Returns `false` if any required ground constant term
        /// does not exist in `egraph` (proving zero matches in O(1)!).
        fn resolveGroundLookups(
            self: *const Self,
            egraph: anytype,
            const_cache: []Id,
        ) bool {
            var lbuf: [32]Id = undefined;
            for (self.instructions, 0..) |inst, pc| {
                if (pc >= const_cache.len) break;
                switch (inst) {
                    .lookup => |lk| {
                        if (!lk.is_const) {
                            const_cache[pc] = .invalid;
                            continue;
                        }
                        const slice = self.lookup_terms[lk.term_start .. lk.term_start + lk.term_len];
                        if (slice.len > lbuf.len) {
                            const_cache[pc] = .invalid;
                            continue;
                        }
                        for (slice, 0..) |item, idx| {
                            switch (item) {
                                .reg => {
                                    const_cache[pc] = .invalid;
                                    break;
                                },
                                .enode => |raw| {
                                    var node = raw;
                                    for (node.childrenMut()) |*c| {
                                        c.* = lbuf[c.raw()];
                                    }
                                    const found = egraph.lookupCanonical(node) orelse return false;
                                    lbuf[idx] = found;
                                },
                            }
                        }
                        const_cache[pc] = lbuf[slice.len - 1];
                    },
                    else => const_cache[pc] = .invalid,
                }
            }
            return true;
        }

        fn execInst(
            self: *const Self,
            allocator: Allocator,
            egraph: anytype,
            pc: usize,
            root_id: Id,
            regs: []Id,
            const_cache: []const Id,
            lookup_buf: *[32]Id,
            out_matches: *std.ArrayList(Match),
            limit: ?usize,
        ) Allocator.Error!void {
            var cur_pc = pc;
            while (cur_pc < self.instructions.len) : (cur_pc += 1) {
                switch (self.instructions[cur_pc]) {
                    .compare => |cmp| {
                        if (egraph.find(regs[cmp.reg_a]) != egraph.find(regs[cmp.reg_b])) {
                            return;
                        }
                    },
                    .lookup => |lk| {
                        if (cur_pc < const_cache.len and const_cache[cur_pc].isValid()) {
                            if (const_cache[cur_pc] != egraph.find(regs[lk.target_reg])) {
                                return;
                            }
                            continue;
                        }
                        const slice = self.lookup_terms[lk.term_start .. lk.term_start + lk.term_len];
                        var heap_lk: ?[]Id = null;
                        defer if (heap_lk) |hl| allocator.free(hl);
                        const lbuf: []Id = if (slice.len <= lookup_buf.len)
                            lookup_buf[0..slice.len]
                        else blk: {
                            const hl = try allocator.alloc(Id, slice.len);
                            heap_lk = hl;
                            break :blk hl;
                        };

                        for (slice, 0..) |item, idx| {
                            switch (item) {
                                .reg => |r| {
                                    lbuf[idx] = egraph.find(regs[r]);
                                },
                                .enode => |raw| {
                                    var node = raw;
                                    for (node.childrenMut()) |*c| {
                                        c.* = lbuf[c.raw()];
                                    }
                                    const found = egraph.lookupCanonical(node) orelse return;
                                    lbuf[idx] = found;
                                },
                            }
                        }
                        if (lbuf[slice.len - 1] != egraph.find(regs[lk.target_reg])) {
                            return;
                        }
                    },
                    .bind => |*b| {
                        const eclass = egraph.getClass(regs[b.src_reg]);
                        const next_pc = cur_pc + 1;
                        for (eclass.nodes.items) |*enode| {
                            if (limit) |lim| {
                                if (out_matches.items.len >= lim) return;
                            }
                            if (lang_mod.opTag(Language, enode) != b.op_tag) continue;
                            if (!lang_mod.matchesNode(Language, b.node, enode.*)) continue;
                            const ch = enode.children();
                            for (ch, 0..) |c, ci| {
                                regs[b.out_reg + ci] = egraph.find(c);
                            }
                            try self.execInst(allocator, egraph, next_pc, root_id, regs, const_cache, lookup_buf, out_matches, limit);
                        }
                        return;
                    },
                    .scan => |sc| {
                        const candidates: []const Id = if (sc.op_tag) |tag|
                            egraph.classesForOp(tag) orelse egraph.classIds()
                        else
                            egraph.classIds();
                        const next_pc = cur_pc + 1;
                        for (candidates) |cid| {
                            if (limit) |lim| {
                                if (out_matches.items.len >= lim) return;
                            }
                            regs[sc.out_reg] = cid;
                            try self.execInst(allocator, egraph, next_pc, root_id, regs, const_cache, lookup_buf, out_matches, limit);
                        }
                        return;
                    },
                }
            }

            // Reached end of bytecode stream: yield match!
            if (limit) |lim| {
                if (out_matches.items.len >= lim) return;
            }
            var subst = try self.materializeSubst(allocator, regs);
            errdefer subst.deinit(allocator);
            try out_matches.append(allocator, .{
                .root_id = root_id,
                .subst = subst,
            });
        }

        fn runClassWithCache(
            self: *const Self,
            allocator: Allocator,
            egraph: anytype,
            class_id: Id,
            const_cache: []const Id,
            regs: []Id,
            lookup_buf: *[32]Id,
            out_matches: *std.ArrayList(Match),
            limit: ?usize,
        ) Allocator.Error!void {
            const canon = egraph.find(class_id);
            regs[0] = canon;

            if (self.instructions.len == 0) {
                var subst = try self.materializeSubst(allocator, regs);
                errdefer subst.deinit(allocator);
                try out_matches.append(allocator, .{ .root_id = canon, .subst = subst });
                return;
            }

            const is_clean = egraph.clean;

            // Fast path 1: Single `bind` (e.g., `(+ ?a ?b)`, `(* ?a ?b)`).
            if (self.instructions.len == 1 and self.instructions[0] == .bind) {
                const b = &self.instructions[0].bind;
                const eclass = egraph.getClass(canon);
                for (eclass.nodes.items) |*enode| {
                    if (limit) |lim| {
                        if (out_matches.items.len >= lim) return;
                    }
                    if (lang_mod.opTag(Language, enode) != b.op_tag) continue;
                    if (!lang_mod.matchesNode(Language, b.node, enode.*)) continue;
                    const ch = enode.children();
                    if (is_clean) {
                        for (ch, 0..) |c, ci| regs[b.out_reg + ci] = c;
                    } else {
                        for (ch, 0..) |c, ci| regs[b.out_reg + ci] = egraph.find(c);
                    }
                    var subst = try self.materializeSubst(allocator, regs);
                    errdefer subst.deinit(allocator);
                    try out_matches.append(allocator, .{ .root_id = canon, .subst = subst });
                }
                return;
            }

            // Fast path 2: `bind` + hoisted ground-constant `lookup` (e.g., `(* ?a 1)`, `(+ ?a 0)`, `(* ?a 2)`).
            if (self.instructions.len == 2 and
                self.instructions[0] == .bind and
                self.instructions[1] == .lookup and
                const_cache.len > 1 and
                const_cache[1].isValid())
            {
                const b = &self.instructions[0].bind;
                const lk = self.instructions[1].lookup;
                const expected_id = const_cache[1];
                const eclass = egraph.getClass(canon);
                const check_idx = lk.target_reg - b.out_reg;
                for (eclass.nodes.items) |*enode| {
                    if (limit) |lim| {
                        if (out_matches.items.len >= lim) return;
                    }
                    if (lang_mod.opTag(Language, enode) != b.op_tag) continue;
                    if (!lang_mod.matchesNode(Language, b.node, enode.*)) continue;
                    const ch = enode.children();
                    const check_val = if (is_clean) ch[check_idx] else egraph.find(ch[check_idx]);
                    if (check_val != expected_id) continue;
                    if (is_clean) {
                        for (ch, 0..) |c, ci| regs[b.out_reg + ci] = c;
                    } else {
                        for (ch, 0..) |c, ci| regs[b.out_reg + ci] = egraph.find(c);
                    }
                    var subst = try self.materializeSubst(allocator, regs);
                    errdefer subst.deinit(allocator);
                    try out_matches.append(allocator, .{ .root_id = canon, .subst = subst });
                }
                return;
            }

            // Fast path 3: 2-level nested `bind` + `bind` (e.g., associativity, distributivity, mul-div-assoc).
            if (self.instructions.len == 2 and
                self.instructions[0] == .bind and
                self.instructions[1] == .bind)
            {
                const b0 = &self.instructions[0].bind;
                const b1 = &self.instructions[1].bind;
                const eclass0 = egraph.getClass(canon);
                for (eclass0.nodes.items) |*en0| {
                    if (limit) |lim| {
                        if (out_matches.items.len >= lim) return;
                    }
                    if (lang_mod.opTag(Language, en0) != b0.op_tag) continue;
                    if (!lang_mod.matchesNode(Language, b0.node, en0.*)) continue;
                    const ch0 = en0.children();
                    if (is_clean) {
                        for (ch0, 0..) |c, ci| regs[b0.out_reg + ci] = c;
                    } else {
                        for (ch0, 0..) |c, ci| regs[b0.out_reg + ci] = egraph.find(c);
                    }
                    const eclass1 = egraph.getClass(regs[b1.src_reg]);
                    for (eclass1.nodes.items) |*en1| {
                        if (limit) |lim| {
                            if (out_matches.items.len >= lim) return;
                        }
                        if (lang_mod.opTag(Language, en1) != b1.op_tag) continue;
                        if (!lang_mod.matchesNode(Language, b1.node, en1.*)) continue;
                        const ch1 = en1.children();
                        if (is_clean) {
                            for (ch1, 0..) |c, ci| regs[b1.out_reg + ci] = c;
                        } else {
                            for (ch1, 0..) |c, ci| regs[b1.out_reg + ci] = egraph.find(c);
                        }
                        var subst = try self.materializeSubst(allocator, regs);
                        errdefer subst.deinit(allocator);
                        try out_matches.append(allocator, .{ .root_id = canon, .subst = subst });
                    }
                }
                return;
            }

            try self.execInst(allocator, egraph, 0, canon, regs, const_cache, lookup_buf, out_matches, limit);
        }

        /// Searches all candidate e-classes using the op-tag inverted index when ready.
        pub fn runAll(
            self: *const Self,
            allocator: Allocator,
            egraph: anytype,
            out_matches: *std.ArrayList(Match),
            limit: ?usize,
        ) Allocator.Error!void {
            const candidates: []const Id = if (self.root_op_tag) |tag|
                egraph.classesForOp(tag) orelse egraph.classIds()
            else
                egraph.classIds();
            try self.runOnClasses(allocator, egraph, candidates, out_matches, limit);
        }

        /// Searches only the specified slice of candidate canonical e-classes (semi-naive delta).
        pub fn runOnClasses(
            self: *const Self,
            allocator: Allocator,
            egraph: anytype,
            candidates: []const Id,
            out_matches: *std.ArrayList(Match),
            limit: ?usize,
        ) Allocator.Error!void {
            if (candidates.len == 0) return;

            var const_cache: [32]Id = [_]Id{.invalid} ** 32;
            const cache_slice = const_cache[0..@min(self.instructions.len, const_cache.len)];
            if (!self.resolveGroundLookups(egraph, cache_slice)) {
                return;
            }

            var stack_regs: [64]Id = undefined;
            var heap_regs: ?[]Id = null;
            defer if (heap_regs) |hr| allocator.free(hr);
            const regs: []Id = if (self.num_regs <= stack_regs.len)
                stack_regs[0..self.num_regs]
            else blk: {
                const hr = try allocator.alloc(Id, self.num_regs);
                heap_regs = hr;
                break :blk hr;
            };

            var lookup_stack: [32]Id = undefined;
            for (candidates) |cid| {
                if (limit) |lim| {
                    if (out_matches.items.len >= lim) return;
                }
                try self.runClassWithCache(allocator, egraph, cid, cache_slice, regs, &lookup_stack, out_matches, limit);
            }
        }

        /// Read-only monotone no-op check: returns true iff every node of rhs_pat
        /// already exists in egraph.hashcons AND resolves to the same canonical class
        /// as root_id. Because e-graph merges are monotone, such matches are provably
        /// zero-effect no-ops and can be safely elided in parallel during Phase 1 search!
        inline fn isRhsAlreadyMerged(
            egraph: anytype,
            root_id: Id,
            regs: []const Id,
            var_to_reg: *const [16]u16,
            rhs_pat: Pat,
        ) bool {
            if (comptime lang_mod.hasCustomDeinit(Language)) return false;
            const n = rhs_pat.nodes.len;
            if (n == 0 or n > 16) return false;
            const canon_root = egraph.find(root_id);

            // Ultra-fast 1-node variable RHS ((+ ?x 0) => ?x, (* ?x 1) => ?x, etc.)
            if (n == 1) {
                switch (rhs_pat.nodes[0]) {
                    .variable => |v| {
                        const vi = v.index();
                        if (vi >= 16) return false;
                        const r = var_to_reg[vi];
                        if (r == std.math.maxInt(u16)) return false;
                        return egraph.find(regs[r]) == canon_root;
                    },
                    .enode => |raw| {
                        const found = egraph.lookupCanonical(raw) orelse return false;
                        return found == canon_root;
                    },
                }
            }

            var ids: [16]Id = undefined;
            for (rhs_pat.nodes, 0..) |pnode, i| {
                switch (pnode) {
                    .variable => |v| {
                        const vi = v.index();
                        if (vi >= 16) return false;
                        const r = var_to_reg[vi];
                        if (r == std.math.maxInt(u16)) return false;
                        ids[i] = egraph.find(regs[r]);
                    },
                    .enode => |raw| {
                        var copy = raw;
                        for (copy.childrenMut()) |*c| {
                            c.* = ids[c.index()];
                        }
                        ids[i] = egraph.lookupCanonical(copy) orelse return false;
                    },
                }
            }
            return ids[n - 1] == canon_root;
        }

        inline fn yieldCompact(
            self: *const Self,
            allocator: Allocator,
            egraph: anytype,
            root_id: Id,
            regs: []const Id,
            out_buf: *CompactMatchBuf,
            opt_rhs_pat: ?Pat,
            var_to_reg: *const [16]u16,
        ) Allocator.Error!void {
            out_buf.raw_matches += 1;
            if (opt_rhs_pat) |rhs| {
                if (isRhsAlreadyMerged(egraph, root_id, regs, var_to_reg, rhs)) return;
            }
            const stride: usize = 1 + self.var_regs.len;
            try out_buf.ids.ensureUnusedCapacity(allocator, stride);
            out_buf.ids.appendAssumeCapacity(root_id);
            for (self.var_regs) |vr| {
                out_buf.ids.appendAssumeCapacity(regs[vr.reg]);
            }
        }

        fn execInstCompact(
            self: *const Self,
            allocator: Allocator,
            egraph: anytype,
            pc: usize,
            root_id: Id,
            regs: []Id,
            const_cache: []const Id,
            lookup_buf: *[32]Id,
            out_buf: *CompactMatchBuf,
            limit: ?usize,
            opt_rhs_pat: ?Pat,
            var_to_reg: *const [16]u16,
        ) Allocator.Error!void {
            var cur_pc = pc;
            while (cur_pc < self.instructions.len) : (cur_pc += 1) {
                switch (self.instructions[cur_pc]) {
                    .compare => |cmp| {
                        if (egraph.find(regs[cmp.reg_a]) != egraph.find(regs[cmp.reg_b])) return;
                    },
                    .lookup => |lk| {
                        if (cur_pc < const_cache.len and const_cache[cur_pc].isValid()) {
                            if (const_cache[cur_pc] != egraph.find(regs[lk.target_reg])) return;
                            continue;
                        }
                        const slice = self.lookup_terms[lk.term_start .. lk.term_start + lk.term_len];
                        var heap_lk: ?[]Id = null;
                        defer if (heap_lk) |hl| allocator.free(hl);
                        const lbuf: []Id = if (slice.len <= lookup_buf.len)
                            lookup_buf[0..slice.len]
                        else blk: {
                            const hl = try allocator.alloc(Id, slice.len);
                            heap_lk = hl;
                            break :blk hl;
                        };
                        for (slice, 0..) |item, idx| {
                            switch (item) {
                                .reg => |r| lbuf[idx] = egraph.find(regs[r]),
                                .enode => |raw| {
                                    var node = raw;
                                    for (node.childrenMut()) |*c| c.* = lbuf[c.raw()];
                                    lbuf[idx] = egraph.lookupCanonical(node) orelse return;
                                },
                            }
                        }
                        if (lbuf[slice.len - 1] != egraph.find(regs[lk.target_reg])) return;
                    },
                    .bind => |*b| {
                        const eclass = egraph.getClass(regs[b.src_reg]);
                        const next_pc = cur_pc + 1;
                        for (eclass.nodes.items) |*enode| {
                            if (limit) |lim| if (out_buf.raw_matches >= lim) return;
                            if (lang_mod.opTag(Language, enode) != b.op_tag) continue;
                            if (!lang_mod.matchesNode(Language, b.node, enode.*)) continue;
                            const ch = enode.children();
                            for (ch, 0..) |c, ci| regs[b.out_reg + ci] = egraph.find(c);
                            try self.execInstCompact(allocator, egraph, next_pc, root_id, regs, const_cache, lookup_buf, out_buf, limit, opt_rhs_pat, var_to_reg);
                        }
                        return;
                    },
                    .scan => |sc| {
                        const candidates: []const Id = if (sc.op_tag) |tag|
                            egraph.classesForOp(tag) orelse egraph.classIds()
                        else
                            egraph.classIds();
                        const next_pc = cur_pc + 1;
                        for (candidates) |cid| {
                            if (limit) |lim| if (out_buf.raw_matches >= lim) return;
                            regs[sc.out_reg] = cid;
                            try self.execInstCompact(allocator, egraph, next_pc, root_id, regs, const_cache, lookup_buf, out_buf, limit, opt_rhs_pat, var_to_reg);
                        }
                        return;
                    },
                }
            }
            if (limit) |lim| if (out_buf.raw_matches >= lim) return;
            try self.yieldCompact(allocator, egraph, root_id, regs, out_buf, opt_rhs_pat, var_to_reg);
        }

        /// Low-RSS compact E-Machine search writing (1 + var_regs.len) Ids per match
        /// into out_buf (8-16 bytes/match vs 96 bytes for Match), with optional
        /// parallel read-only monotone no-op elision when opt_rhs_pat is provided.
        pub fn runOnClassesCompact(
            self: *const Self,
            allocator: Allocator,
            egraph: anytype,
            candidates: []const Id,
            out_buf: *CompactMatchBuf,
            limit: ?usize,
            opt_rhs_pat: ?Pat,
        ) Allocator.Error!void {
            out_buf.stride = @intCast(1 + self.var_regs.len);
            if (candidates.len == 0) return;

            var const_cache: [32]Id = [_]Id{.invalid} ** 32;
            const cache_slice = const_cache[0..@min(self.instructions.len, const_cache.len)];
            if (!self.resolveGroundLookups(egraph, cache_slice)) return;

            var var_to_reg: [16]u16 = [_]u16{std.math.maxInt(u16)} ** 16;
            for (self.var_regs) |vr| {
                if (vr.variable.index() < 16) var_to_reg[vr.variable.index()] = vr.reg;
            }

            var stack_regs: [64]Id = undefined;
            var heap_regs: ?[]Id = null;
            defer if (heap_regs) |hr| allocator.free(hr);
            const regs: []Id = if (self.num_regs <= stack_regs.len)
                stack_regs[0..self.num_regs]
            else blk: {
                const hr = try allocator.alloc(Id, self.num_regs);
                heap_regs = hr;
                break :blk hr;
            };

            const is_clean = egraph.clean;
            var lookup_stack: [32]Id = undefined;

            // Specialized tight loops over candidate classes for the 3 hottest instruction shapes!
            if (self.instructions.len == 0) {
                for (candidates) |cid| {
                    if (limit) |lim| if (out_buf.raw_matches >= lim) return;
                    const canon = egraph.find(cid);
                    regs[0] = canon;
                    try self.yieldCompact(allocator, egraph, canon, regs, out_buf, opt_rhs_pat, &var_to_reg);
                }
                return;
            }

            if (self.instructions.len == 1 and self.instructions[0] == .bind) {
                const b = &self.instructions[0].bind;
                for (candidates) |cid| {
                    if (limit) |lim| if (out_buf.raw_matches >= lim) return;
                    const canon = egraph.find(cid);
                    regs[0] = canon;
                    const eclass = egraph.getClass(canon);
                    for (eclass.nodes.items) |*enode| {
                        if (limit) |lim| if (out_buf.raw_matches >= lim) return;
                        if (lang_mod.opTag(Language, enode) != b.op_tag) continue;
                        if (!lang_mod.matchesNode(Language, b.node, enode.*)) continue;
                        const ch = enode.children();
                        if (is_clean) {
                            for (ch, 0..) |c, ci| regs[b.out_reg + ci] = c;
                        } else {
                            for (ch, 0..) |c, ci| regs[b.out_reg + ci] = egraph.find(c);
                        }
                        try self.yieldCompact(allocator, egraph, canon, regs, out_buf, opt_rhs_pat, &var_to_reg);
                    }
                }
                return;
            }

            if (self.instructions.len == 2 and
                self.instructions[0] == .bind and
                self.instructions[1] == .lookup and
                cache_slice.len > 1 and
                cache_slice[1].isValid())
            {
                const b = &self.instructions[0].bind;
                const lk = self.instructions[1].lookup;
                const expected_id = cache_slice[1];
                const check_idx = lk.target_reg - b.out_reg;
                for (candidates) |cid| {
                    if (limit) |lim| if (out_buf.raw_matches >= lim) return;
                    const canon = egraph.find(cid);
                    regs[0] = canon;
                    const eclass = egraph.getClass(canon);
                    for (eclass.nodes.items) |*enode| {
                        if (limit) |lim| if (out_buf.raw_matches >= lim) return;
                        if (lang_mod.opTag(Language, enode) != b.op_tag) continue;
                        if (!lang_mod.matchesNode(Language, b.node, enode.*)) continue;
                        const ch = enode.children();
                        const check_val = if (is_clean) ch[check_idx] else egraph.find(ch[check_idx]);
                        if (check_val != expected_id) continue;
                        if (is_clean) {
                            for (ch, 0..) |c, ci| regs[b.out_reg + ci] = c;
                        } else {
                            for (ch, 0..) |c, ci| regs[b.out_reg + ci] = egraph.find(c);
                        }
                        try self.yieldCompact(allocator, egraph, canon, regs, out_buf, opt_rhs_pat, &var_to_reg);
                    }
                }
                return;
            }

            if (self.instructions.len == 2 and
                self.instructions[0] == .bind and
                self.instructions[1] == .bind)
            {
                const b0 = &self.instructions[0].bind;
                const b1 = &self.instructions[1].bind;
                for (candidates) |cid| {
                    if (limit) |lim| if (out_buf.raw_matches >= lim) return;
                    const canon = egraph.find(cid);
                    regs[0] = canon;
                    const eclass0 = egraph.getClass(canon);
                    for (eclass0.nodes.items) |*en0| {
                        if (limit) |lim| if (out_buf.raw_matches >= lim) return;
                        if (lang_mod.opTag(Language, en0) != b0.op_tag) continue;
                        if (!lang_mod.matchesNode(Language, b0.node, en0.*)) continue;
                        const ch0 = en0.children();
                        if (is_clean) {
                            for (ch0, 0..) |c, ci| regs[b0.out_reg + ci] = c;
                        } else {
                            for (ch0, 0..) |c, ci| regs[b0.out_reg + ci] = egraph.find(c);
                        }
                        const eclass1 = egraph.getClass(regs[b1.src_reg]);
                        for (eclass1.nodes.items) |*en1| {
                            if (limit) |lim| if (out_buf.raw_matches >= lim) return;
                            if (lang_mod.opTag(Language, en1) != b1.op_tag) continue;
                            if (!lang_mod.matchesNode(Language, b1.node, en1.*)) continue;
                            const ch1 = en1.children();
                            if (is_clean) {
                                for (ch1, 0..) |c, ci| regs[b1.out_reg + ci] = c;
                            } else {
                                for (ch1, 0..) |c, ci| regs[b1.out_reg + ci] = egraph.find(c);
                            }
                            try self.yieldCompact(allocator, egraph, canon, regs, out_buf, opt_rhs_pat, &var_to_reg);
                        }
                    }
                }
                return;
            }

            for (candidates) |cid| {
                if (limit) |lim| if (out_buf.raw_matches >= lim) return;
                const canon = egraph.find(cid);
                regs[0] = canon;
                try self.execInstCompact(allocator, egraph, 0, canon, regs, cache_slice, &lookup_stack, out_buf, limit, opt_rhs_pat, &var_to_reg);
            }
        }
    };
}
