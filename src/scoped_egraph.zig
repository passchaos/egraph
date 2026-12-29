//! G25 (`v1.9.0`): CFG Dominator-Tree Scoped / Context-Sensitive E-Graph (`src/scoped_egraph.zig`).
//!
//! Combines `EGraph`'s `O(delta)` `checkpoint()`/`rollback()` (including proof-safe
//! `ExplanationForest` rollback) with a dominator-tree stack of typed branch assumptions
//! (`x == 0`, `stride % 128 == 0`, `M >= 4096`, custom predicates):
//!   - Push basic-block branch guards down dominated children in `O(delta)` time WITHOUT
//!     copying parent e-classes.
//!   - Run context-sensitive saturation (`ScopedRule`s querying active dominating equality,
//!     interval, alignment, and predicate facts through canonical `find(id)`!).
//!   - Export independently verifiable `EGPRF02` proof certificates per basic block (audited
//!     by the untouched 248-line zero-trust `src/proof_verifier.zig`)!
//!   - Pop back to the dominator parent in `O(delta)` microseconds with 100% sibling isolation.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang_mod = @import("language.zig");
const egraph_mod = @import("egraph.zig");
const pat_mod = @import("pattern.zig");
const machine_mod = @import("machine.zig");
const runner_mod = @import("runner.zig");
const proof_cert_mod = @import("proof_cert.zig");
const extract_auto_mod = @import("extract_auto.zig");

pub const BlockId = u32;

pub const ScopeError = Allocator.Error || error{
    EmptyScopeStack,
    InvalidDominatorTree,
};

pub const ScopeInterval = struct {
    lo: i64 = std.math.minInt(i64),
    hi: i64 = std.math.maxInt(i64),

    pub inline fn meet(a: ScopeInterval, b: ScopeInterval) ScopeInterval {
        return .{
            .lo = @max(a.lo, b.lo),
            .hi = @min(a.hi, b.hi),
        };
    }

    pub inline fn isEmpty(self: ScopeInterval) bool {
        return self.lo > self.hi;
    }

    pub inline fn isNonZero(self: ScopeInterval) bool {
        return !self.isEmpty() and (self.lo > 0 or self.hi < 0);
    }

    pub inline fn isPositive(self: ScopeInterval) bool {
        return !self.isEmpty() and self.lo > 0;
    }

    pub inline fn isNonNegative(self: ScopeInterval) bool {
        return !self.isEmpty() and self.lo >= 0;
    }

    pub inline fn isAtLeast(self: ScopeInterval, bound: i64) bool {
        return !self.isEmpty() and self.lo >= bound;
    }

    pub inline fn exactValue(self: ScopeInterval) ?i64 {
        return if (self.lo == self.hi) self.lo else null;
    }
};

/// Typed CFG branch assumption active within a basic block and all dominated children.
pub const ScopeAssumption = union(enum) {
    /// Equality branch guard (e.g. `if (x == 0)`): unions `lhs` and `rhs` with `label`.
    eq_classes: struct {
        lhs: Id,
        rhs: Id,
        label: []const u8 = "scope_eq",
    },
    /// Signed integer range guard (e.g. `if (M >= 4096)` or `if (x > 0)`).
    interval_tighten: struct {
        class_id: Id,
        lo: i64,
        hi: i64,
    },
    /// Modular alignment guard (e.g. `if (stride % 128 == 0)`).
    alignment_mod: struct {
        class_id: Id,
        modulus: u64,
        remainder: u64 = 0,
    },
    /// Extensible tagged symbolic predicate (e.g. `non_aliasing`, `finite_f64`, `power_of_two`).
    predicate: struct {
        tag: u32,
        class_id: Id,
        value: i64 = 1,
    },
};

pub const ScopeSaturationConfig = struct {
    iter_limit: usize = 8,
    node_limit: usize = 50_000,
    match_limit_per_rule: usize = 4_000,
};

pub const ScopeSaturationReport = struct {
    iterations: usize = 0,
    merges: usize = 0,
    scoped_rule_fires: usize = 0,
    final_nodes: usize = 0,
    final_classes: usize = 0,
};

/// Basic-block node in a CFG Dominator Tree for automated single-pass DFS optimization.
pub const DomTreeBlock = struct {
    block_id: BlockId,
    /// `null` for the CFG entry root block; otherwise the immediate dominator's `block_id`.
    idom: ?BlockId = null,
    /// Branch assumptions introduced upon entering this basic block.
    assumptions: []const ScopeAssumption = &.{},
    /// Expression roots to extract optimally inside this basic block's context.
    roots: []const Id = &.{},
};

/// Dominator-Tree Scoped / Context-Sensitive E-Graph.
///
/// Wraps `EGraph(Language, Analysis)` with a push/pop dominator scope stack backed directly
/// by `EGraph.checkpoint()` / `rollback()` (`O(delta)`, zero parent e-graph cloning!).
pub fn ScopedEGraph(comptime Language: type, comptime Analysis: type) type {
    const EG = egraph_mod.EGraph(Language, Analysis);
    const RW = pat_mod.Rewrite(Language, Analysis);
    const Prog = machine_mod.CompiledProgram(Language);

    return struct {
        const Self = @This();

        /// Scope-aware rewrite rule whose predicate can query all dominating CFG facts
        /// (`isAligned`, `queryInterval`, `isNonZero`, `hasPredicate`, canonical `find`).
        pub const ScopedRule = struct {
            rewrite: RW,
            scope_cond: ?*const fn (ctx: *const Self, root: Id, subst: *const pat_mod.Subst) bool = null,
        };

        pub const BlockOptResult = struct {
            block_id: BlockId,
            cost: f64,
            dag: lang_mod.DagExpr(Language),
            chosen_solver: extract_auto_mod.SolverKind,
            merges_applied: usize,
            nodes_in_scope: usize,
            classes_in_scope: usize,

            pub fn deinit(self: *BlockOptResult, allocator: Allocator) void {
                self.dag.deinit(allocator);
                self.* = undefined;
            }
        };

        const ScopeFrame = struct {
            block_id: BlockId,
            token: EG.CheckpointToken,
            assumption_start: usize,
        };

        allocator: Allocator,
        egraph: EG,
        frames: std.ArrayList(ScopeFrame) = .empty,
        assumptions: std.ArrayList(ScopeAssumption) = .empty,

        pub fn init(allocator: Allocator) Self {
            return .{
                .allocator = allocator,
                .egraph = EG.init(allocator),
            };
        }

        pub fn initWithAnalysis(allocator: Allocator, analysis: Analysis) Self {
            return .{
                .allocator = allocator,
                .egraph = EG.initWithAnalysis(allocator, analysis),
            };
        }

        pub fn deinit(self: *Self) void {
            self.assumptions.deinit(self.allocator);
            self.frames.deinit(self.allocator);
            self.egraph.deinit();
            self.* = undefined;
        }

        pub fn enableExplanations(self: *Self) Allocator.Error!void {
            try self.egraph.enableExplanations();
        }

        pub inline fn scopeDepth(self: *const Self) usize {
            return self.frames.items.len;
        }

        pub inline fn currentBlock(self: *const Self) ?BlockId {
            return if (self.frames.items.len > 0) self.frames.items[self.frames.items.len - 1].block_id else null;
        }

        pub inline fn add(self: *Self, node: Language) Allocator.Error!Id {
            return self.egraph.add(node);
        }

        pub inline fn find(self: *const Self, id: Id) Id {
            return self.egraph.find(id);
        }

        pub inline fn areEqual(self: *const Self, a: Id, b: Id) bool {
            return self.egraph.find(a) == self.egraph.find(b);
        }

        pub inline fn rebuild(self: *Self) Allocator.Error!usize {
            return self.egraph.rebuild();
        }

        /// Enters a dominated CFG basic block in `O(delta)` without copying the parent E-Graph!
        /// Applies all `block_assumptions` and runs incremental congruence rebuild.
        /// 100% OOM-safe: on any allocation failure, rolls back cleanly to the exact prior state.
        pub noinline fn pushBlock(
            self: *Self,
            block_id: BlockId,
            block_assumptions: []const ScopeAssumption,
        ) Allocator.Error!void {
            if (!self.egraph.clean) _ = try self.egraph.rebuild();

            try self.frames.ensureUnusedCapacity(self.allocator, 1);
            try self.assumptions.ensureUnusedCapacity(self.allocator, block_assumptions.len);

            const start_len = self.assumptions.items.len;
            const tok = try self.egraph.checkpoint();
            var committed_frame = false;
            errdefer if (!committed_frame) {
                self.assumptions.shrinkRetainingCapacity(start_len);
                self.egraph.rollback(tok) catch {};
            };

            var did_union = false;
            for (block_assumptions) |assump| {
                switch (assump) {
                    .eq_classes => |eq| {
                        const merged = try self.egraph.unionWithReason(eq.lhs, eq.rhs, eq.label);
                        if (merged) did_union = true;
                    },
                    .interval_tighten, .alignment_mod, .predicate => {},
                }
                self.assumptions.appendAssumeCapacity(assump);
            }
            if (did_union) {
                _ = try self.egraph.rebuild();
            }

            self.frames.appendAssumeCapacity(.{
                .block_id = block_id,
                .token = tok,
                .assumption_start = start_len,
            });
            committed_frame = true;
        }

        /// Adds an additional assumption inside the currently active basic block (or root scope).
        pub fn addAssumption(self: *Self, assump: ScopeAssumption) Allocator.Error!void {
            try self.assumptions.ensureUnusedCapacity(self.allocator, 1);
            switch (assump) {
                .eq_classes => |eq| {
                    if (try self.egraph.unionWithReason(eq.lhs, eq.rhs, eq.label)) {
                        _ = try self.egraph.rebuild();
                    }
                },
                .interval_tighten, .alignment_mod, .predicate => {},
            }
            self.assumptions.appendAssumeCapacity(assump);
        }

        /// Exits the current basic block and reverts all scoped unions, nodes, proof edges,
        /// and assumptions in `O(delta)` — leaving sibling branches 100% isolated!
        pub noinline fn popBlock(self: *Self) ScopeError!void {
            const frame = self.frames.pop() orelse return error.EmptyScopeStack;
            self.assumptions.shrinkRetainingCapacity(frame.assumption_start);
            try self.egraph.rollback(frame.token);
        }

        /// Commits (promotes) the current basic block's facts into its immediate dominator.
        pub noinline fn commitBlock(self: *Self) ScopeError!void {
            const frame = self.frames.pop() orelse return error.EmptyScopeStack;
            try self.egraph.commitCheckpoint(frame.token);
        }

        /// Queries the tightest active signed interval for `id` across all dominating blocks
        /// (automatically propagating through canonical e-class merges via `find()`!).
        pub fn queryInterval(self: *const Self, id: Id) ?ScopeInterval {
            const canon = self.egraph.find(id);
            var acc: ?ScopeInterval = null;
            for (self.assumptions.items) |assump| {
                switch (assump) {
                    .interval_tighten => |iv| {
                        if (self.egraph.find(iv.class_id) == canon) {
                            const cur = ScopeInterval{ .lo = iv.lo, .hi = iv.hi };
                            acc = if (acc) |prev| prev.meet(cur) else cur;
                        }
                    },
                    else => {},
                }
            }
            return acc;
        }

        pub fn isNonZero(self: *const Self, id: Id) bool {
            return if (self.queryInterval(id)) |iv| iv.isNonZero() else false;
        }

        pub fn isPositive(self: *const Self, id: Id) bool {
            return if (self.queryInterval(id)) |iv| iv.isPositive() else false;
        }

        /// Queries whether any dominating block proves `id % modulus == remainder`.
        /// Handles divisor implication automatically: if `id % 256 == 0`, then `id % 128 == 0`!
        pub fn queryAlignment(self: *const Self, id: Id, modulus: u64) ?u64 {
            if (modulus == 0) return null;
            const canon = self.egraph.find(id);
            var i = self.assumptions.items.len;
            while (i > 0) {
                i -= 1;
                switch (self.assumptions.items[i]) {
                    .alignment_mod => |al| {
                        if (al.modulus > 0 and (al.modulus % modulus == 0) and
                            self.egraph.find(al.class_id) == canon)
                        {
                            return al.remainder % modulus;
                        }
                    },
                    else => {},
                }
            }
            return null;
        }

        pub fn isAligned(self: *const Self, id: Id, modulus: u64) bool {
            return if (self.queryAlignment(id, modulus)) |rem| rem == 0 else false;
        }

        pub fn queryPredicate(self: *const Self, tag: u32, id: Id) ?i64 {
            const canon = self.egraph.find(id);
            var i = self.assumptions.items.len;
            while (i > 0) {
                i -= 1;
                switch (self.assumptions.items[i]) {
                    .predicate => |p| {
                        if (p.tag == tag and self.egraph.find(p.class_id) == canon) {
                            return p.value;
                        }
                    },
                    else => {},
                }
            }
            return null;
        }

        pub fn hasPredicate(self: *const Self, tag: u32, id: Id) bool {
            return self.queryPredicate(tag, id) != null;
        }

        /// Runs context-sensitive equality saturation inside the active dominator scope,
        /// firing both unconditional `plain_rules` and context-guarded `scoped_rules`!
        pub noinline fn saturateBlock(
            self: *Self,
            plain_rules: []const RW,
            scoped_rules: []const ScopedRule,
            config: ScopeSaturationConfig,
        ) Allocator.Error!ScopeSaturationReport {
            const p_progs = try self.allocator.alloc(?Prog, plain_rules.len);
            @memset(p_progs, null);
            defer {
                for (p_progs) |*opt_p| if (opt_p.*) |*p| p.deinit(self.allocator);
                self.allocator.free(p_progs);
            }
            for (plain_rules, 0..) |pr, i| {
                switch (pr.searcher) {
                    .pattern => |lp| p_progs[i] = try Prog.compile(self.allocator, lp),
                    .custom => {},
                }
            }

            const s_progs = try self.allocator.alloc(?Prog, scoped_rules.len);
            @memset(s_progs, null);
            defer {
                for (s_progs) |*opt_p| if (opt_p.*) |*p| p.deinit(self.allocator);
                self.allocator.free(s_progs);
            }
            for (scoped_rules, 0..) |sr, i| {
                switch (sr.rewrite.searcher) {
                    .pattern => |lp| s_progs[i] = try Prog.compile(self.allocator, lp),
                    .custom => {},
                }
            }

            var match_buf = machine_mod.CompactMatchBuf{};
            defer match_buf.deinit(self.allocator);
            return self.saturateBlockPrepared(plain_rules, p_progs, scoped_rules, s_progs, &match_buf, config, null);
        }

        /// Fast internal saturation over pre-compiled programs, optionally restricted to the
        /// upward parent cone of `delta_seeds` (the classes touched by a child block's assumptions)
        /// for O(delta) dominator-tree saturation without scanning the entire 5k-100k node parent IR!
        fn saturateBlockPrepared(
            self: *Self,
            plain_rules: []const RW,
            p_progs: []?Prog,
            scoped_rules: []const ScopedRule,
            s_progs: []?Prog,
            match_buf: *machine_mod.CompactMatchBuf,
            config: ScopeSaturationConfig,
            delta_seeds: ?[]const Id,
        ) Allocator.Error!ScopeSaturationReport {
            if (!self.egraph.clean) _ = try self.egraph.rebuild();
            var report = ScopeSaturationReport{};

            var local_cands: std.ArrayList(Id) = .empty;
            defer local_cands.deinit(self.allocator);
            var frontier_a: std.ArrayList(Id) = .empty;
            defer frontier_a.deinit(self.allocator);
            var frontier_b: std.ArrayList(Id) = .empty;
            defer frontier_b.deinit(self.allocator);
            var visited: std.AutoHashMapUnmanaged(Id, void) = .empty;
            defer visited.deinit(self.allocator);

            // Only build the full op-index when performing a full-graph scan!
            const use_delta = (delta_seeds != null and scoped_rules.len == 0);
            if (!use_delta) {
                try self.egraph.ensureOpIndex();
            }

            // Compute max pattern depth so upward parent-cone expansion is 100% sound for all rules!
            var max_hops: u16 = 1;
            for (p_progs) |opt_p| if (opt_p) |p| {
                const h = p.total_depth + 1;
                if (h > max_hops) max_hops = h;
            };

            var iter_epoch: u64 = self.egraph.current_epoch;
            for (0..config.iter_limit) |iter| {
                if (self.egraph.nodeCount() >= config.node_limit) break;

                var restricted: ?[]const Id = null;
                if (use_delta) {
                    local_cands.clearRetainingCapacity();
                    frontier_a.clearRetainingCapacity();
                    visited.clearRetainingCapacity();

                    const seed_slice: []const Id = if (iter == 0)
                        delta_seeds.?
                    else
                        self.egraph.modifiedSinceEpoch(iter_epoch);

                    for (seed_slice) |raw| {
                        const cid = self.egraph.find(raw);
                        if (!visited.contains(cid)) {
                            try visited.put(self.allocator, cid, {});
                            try local_cands.append(self.allocator, cid);
                            try frontier_a.append(self.allocator, cid);
                        }
                    }
                    var h: u16 = 0;
                    while (h < max_hops and frontier_a.items.len > 0) : (h += 1) {
                        frontier_b.clearRetainingCapacity();
                        for (frontier_a.items) |cid| {
                            const cls = self.egraph.getClass(cid);
                            var cur = self.egraph.parentHead(cls);
                            while (!EG.isParentEnd(cur)) {
                                const edge = self.egraph.parentEdgeAt(cur);
                                cur = self.egraph.parentNext(cur);
                                const pid = self.egraph.find(edge.class_id);
                                if (!visited.contains(pid)) {
                                    try visited.put(self.allocator, pid, {});
                                    try local_cands.append(self.allocator, pid);
                                    if (h + 1 < max_hops) try frontier_b.append(self.allocator, pid);
                                }
                            }
                        }
                        std.mem.swap(std.ArrayList(Id), &frontier_a, &frontier_b);
                    }
                    if (local_cands.items.len == 0) break;
                    restricted = local_cands.items;
                } else if (iter > 0) {
                    try self.egraph.ensureOpIndex();
                }

                iter_epoch = self.egraph.current_epoch;
                var iter_merges: usize = 0;

                // 1. Plain rules
                for (plain_rules, 0..) |rule, ri| {
                    if (self.egraph.nodeCount() >= config.node_limit) break;
                    iter_merges += try self.applyRuleInScope(&rule, if (p_progs[ri]) |*p| p else null, null, match_buf, config, restricted);
                }

                // 2. Scope-guarded rules (evaluating `scope_cond` against active dominator stack!)
                for (scoped_rules, 0..) |sr, si| {
                    if (self.egraph.nodeCount() >= config.node_limit) break;
                    const fired = try self.applyRuleInScope(&sr.rewrite, if (s_progs[si]) |*p| p else null, sr.scope_cond, match_buf, config, null);
                    iter_merges += fired;
                    report.scoped_rule_fires += fired;
                }

                const rb_merges = try self.egraph.rebuild();
                report.iterations = iter + 1;
                report.merges += iter_merges + rb_merges;
                if (iter_merges == 0 and rb_merges == 0) break;
            }

            report.final_nodes = self.egraph.nodeCount();
            report.final_classes = self.egraph.classCount();
            return report;
        }

        fn applyRuleInScope(
            self: *Self,
            rule: *const RW,
            opt_prog: ?*Prog,
            scope_cond: ?*const fn (ctx: *const Self, root: Id, subst: *const pat_mod.Subst) bool,
            match_buf: *machine_mod.CompactMatchBuf,
            config: ScopeSaturationConfig,
            restricted_cands: ?[]const Id,
        ) Allocator.Error!usize {
            var merges: usize = 0;
            if (opt_prog) |prog| {
                match_buf.clearRetainingCapacity();
                const cands: []const Id = if (restricted_cands) |rc|
                    rc
                else if (prog.root_op_tag) |tag|
                    self.egraph.classesForOp(tag) orelse &[_]Id{}
                else
                    self.egraph.classIds();
                if (cands.len == 0) return 0;

                const opt_rhs: ?pat_mod.Pattern(Language) = if (rule.condition == null and scope_cond == null) switch (rule.applier) {
                    .pattern => |rp| rp,
                    .custom => null,
                } else null;

                try prog.runOnClassesCompact(self.allocator, &self.egraph, cands, match_buf, config.match_limit_per_rule, opt_rhs);
                const stored = match_buf.storedCount();
                const stride = match_buf.stride;

                for (0..stored) |mi| {
                    if (self.egraph.nodeCount() >= config.node_limit) break;
                    const base = mi * stride;
                    const m_root = match_buf.ids.items[base];
                    var subst = pat_mod.Subst{};
                    defer subst.deinit(self.allocator);
                    for (prog.var_regs, 0..) |vr, vi| {
                        const bid = match_buf.ids.items[base + 1 + vi];
                        if (bid.isValid()) {
                            const vidx = vr.variable.index();
                            if (vidx < pat_mod.Subst.inline_cap) {
                                subst.inline_bindings[vidx] = bid;
                            } else {
                                try subst.put(self.allocator, vr.variable, bid);
                            }
                        }
                    }
                    if (rule.condition) |cond| if (!cond(&self.egraph, m_root, &subst)) continue;
                    if (scope_cond) |sc| if (!sc(self, m_root, &subst)) continue;

                    const merged: bool = switch (rule.applier) {
                        .pattern => |rhs| blk: {
                            const rhs_id = try rhs.apply(&self.egraph, &subst);
                            break :blk try self.egraph.unionWithReason(m_root, rhs_id, rule.name);
                        },
                        .custom => |ca| try ca.apply_fn(ca.ctx, &self.egraph, m_root, &subst),
                    };
                    if (merged) merges += 1;
                }
            } else {
                var c_matches: std.ArrayList(pat_mod.Match) = .empty;
                defer {
                    for (c_matches.items) |*cm| cm.deinit(self.allocator);
                    c_matches.deinit(self.allocator);
                }
                try rule.search(self.allocator, &self.egraph, &c_matches, config.match_limit_per_rule);
                for (c_matches.items) |*cm| {
                    if (self.egraph.nodeCount() >= config.node_limit) break;
                    if (rule.condition) |cond| if (!cond(&self.egraph, cm.root_id, &cm.subst)) continue;
                    if (scope_cond) |sc| if (!sc(self, cm.root_id, &cm.subst)) continue;
                    const merged: bool = switch (rule.applier) {
                        .pattern => |rhs| blk: {
                            const rhs_id = try rhs.apply(&self.egraph, &cm.subst);
                            break :blk try self.egraph.unionWithReason(cm.root_id, rhs_id, rule.name);
                        },
                        .custom => |ca| try ca.apply_fn(ca.ctx, &self.egraph, cm.root_id, &cm.subst),
                    };
                    if (merged) merges += 1;
                }
            }
            return merges;
        }

        /// Exports an independently verifiable `EGPRF02` DAG proof certificate proving `lhs == rhs`
        /// under the currently active dominator block's assumptions (audited by the untouched
        /// 248-line zero-trust `proof_verifier.verifyProofCert`!).
        pub fn exportBlockProofCert(
            self: *Self,
            allocator: Allocator,
            lhs: Id,
            rhs: Id,
            comptime encode_fn: fn (*const Language) proof_cert_mod.EncodedOp,
        ) (proof_cert_mod.CertError || error{ExplanationsDisabled})!proof_cert_mod.DagProofCert {
            const ef = self.egraph.explanations orelse return error.ExplanationsDisabled;
            return proof_cert_mod.buildDagProofCert(Language, encode_fn, allocator, ef, lhs, rhs);
        }

        /// Single-pass `O(delta)` Pre-Order DFS optimization over an entire CFG Dominator Tree!
        ///
        /// For every basic block: `pushBlock` -> `saturateBlock` -> `extractExactAuto` ->
        /// recurse on dominated children -> `popBlock`. Returns one `BlockOptResult` per block
        /// (in input `blocks` index order) with ZERO parent e-graph cloning and 100% sibling isolation!
        pub noinline fn optimizeDominatorTree(
            self: *Self,
            comptime CostFn: type,
            allocator: Allocator,
            blocks: []const DomTreeBlock,
            plain_rules: []const RW,
            scoped_rules: []const ScopedRule,
            cost_fn: *const CostFn,
            sat_cfg: ScopeSaturationConfig,
            extract_cfg: extract_auto_mod.AutoExtractConfig,
        ) (ScopeError || extract_auto_mod.AutoExtractError)![]BlockOptResult {
            const n = blocks.len;
            if (n == 0) return &.{};

            var id_to_idx: std.AutoHashMapUnmanaged(BlockId, usize) = .empty;
            defer id_to_idx.deinit(allocator);
            for (blocks, 0..) |b, i| {
                if (id_to_idx.contains(b.block_id)) return error.InvalidDominatorTree;
                try id_to_idx.put(allocator, b.block_id, i);
            }

            // Build children lists for the dominator tree and locate root block(s).
            const children = try allocator.alloc(std.ArrayList(usize), n);
            for (children) |*c| c.* = .empty;
            defer {
                for (children) |*c| c.deinit(allocator);
                allocator.free(children);
            }
            var root_indices: std.ArrayList(usize) = .empty;
            defer root_indices.deinit(allocator);

            for (blocks, 0..) |b, i| {
                if (b.idom) |pid| {
                    const p_idx = id_to_idx.get(pid) orelse return error.InvalidDominatorTree;
                    if (p_idx == i) return error.InvalidDominatorTree;
                    try children[p_idx].append(allocator, i);
                } else {
                    try root_indices.append(allocator, i);
                }
            }
            if (root_indices.items.len == 0) return error.InvalidDominatorTree;

            const results = try allocator.alloc(BlockOptResult, n);
            const filled = try allocator.alloc(bool, n);
            @memset(filled, false);
            defer allocator.free(filled);
            errdefer {
                for (0..n) |i| if (filled[i]) results[i].deinit(allocator);
                allocator.free(results);
            }

            // Pre-compile all plain & scoped rule programs ONCE for the entire Dominator Tree!
            const p_progs = try self.allocator.alloc(?Prog, plain_rules.len);
            @memset(p_progs, null);
            defer {
                for (p_progs) |*opt_p| if (opt_p.*) |*p| p.deinit(self.allocator);
                self.allocator.free(p_progs);
            }
            for (plain_rules, 0..) |pr, i| {
                switch (pr.searcher) {
                    .pattern => |lp| p_progs[i] = try Prog.compile(self.allocator, lp),
                    .custom => {},
                }
            }
            const s_progs = try self.allocator.alloc(?Prog, scoped_rules.len);
            @memset(s_progs, null);
            defer {
                for (s_progs) |*opt_p| if (opt_p.*) |*p| p.deinit(self.allocator);
                self.allocator.free(s_progs);
            }
            for (scoped_rules, 0..) |sr, i| {
                switch (sr.rewrite.searcher) {
                    .pattern => |lp| s_progs[i] = try Prog.compile(self.allocator, lp),
                    .custom => {},
                }
            }
            var match_buf = machine_mod.CompactMatchBuf{};
            defer match_buf.deinit(self.allocator);
            var seeds: std.ArrayList(Id) = .empty;
            defer seeds.deinit(allocator);

            // Explicit iterative pre-order DFS stack (stack-safe for deep CFGs + clean OOM unwind!).
            const DfsFrame = struct { idx: usize, child_cursor: usize, pushed: bool };
            var stack: std.ArrayList(DfsFrame) = .empty;
            defer {
                // On error unwind, pop any still-pushed scopes cleanly!
                while (stack.pop()) |fr| {
                    if (fr.pushed) self.popBlock() catch {};
                }
                stack.deinit(allocator);
            }

            var visited: usize = 0;
            for (root_indices.items) |r_idx| {
                try stack.append(allocator, .{ .idx = r_idx, .child_cursor = 0, .pushed = false });

                while (stack.items.len > 0) {
                    const top = &stack.items[stack.items.len - 1];
                    const b_idx = top.idx;
                    if (!top.pushed) {
                        const blk = blocks[b_idx];
                        try self.pushBlock(blk.block_id, blk.assumptions);
                        top.pushed = true;
                        visited += 1;

                        // Root block saturates the full graph; dominated child blocks only need
                        // O(delta) upward-parent-cone saturation from their newly assumed classes!
                        var delta_opt: ?[]const Id = null;
                        if (blk.idom != null and scoped_rules.len == 0) {
                            seeds.clearRetainingCapacity();
                            for (blk.assumptions) |a| {
                                switch (a) {
                                    .eq_classes => |eq| {
                                        try seeds.append(allocator, eq.lhs);
                                        try seeds.append(allocator, eq.rhs);
                                    },
                                    .interval_tighten => |iv| try seeds.append(allocator, iv.class_id),
                                    .alignment_mod => |al| try seeds.append(allocator, al.class_id),
                                    .predicate => |pr| try seeds.append(allocator, pr.class_id),
                                }
                            }
                            delta_opt = seeds.items;
                        }

                        const rep = try self.saturateBlockPrepared(plain_rules, p_progs, scoped_rules, s_progs, &match_buf, sat_cfg, delta_opt);
                        if (blk.roots.len > 0) {
                            var ext = try extract_auto_mod.extractExactAuto(
                                Language,
                                Analysis,
                                CostFn,
                                allocator,
                                &self.egraph,
                                cost_fn,
                                blk.roots,
                                extract_cfg,
                            );
                            results[b_idx] = .{
                                .block_id = blk.block_id,
                                .cost = ext.cost,
                                .dag = ext.dag,
                                .chosen_solver = ext.chosen_solver,
                                .merges_applied = rep.merges,
                                .nodes_in_scope = rep.final_nodes,
                                .classes_in_scope = rep.final_classes,
                            };
                            ext.dag = .{}; // ownership moved to `results[b_idx]`
                        } else {
                            results[b_idx] = .{
                                .block_id = blk.block_id,
                                .cost = 0.0,
                                .dag = .{},
                                .chosen_solver = .branch_and_bound,
                                .merges_applied = rep.merges,
                                .nodes_in_scope = rep.final_nodes,
                                .classes_in_scope = rep.final_classes,
                            };
                        }
                        filled[b_idx] = true;
                    }

                    if (top.child_cursor < children[b_idx].items.len) {
                        const next_child = children[b_idx].items[top.child_cursor];
                        top.child_cursor += 1;
                        try stack.append(allocator, .{ .idx = next_child, .child_cursor = 0, .pushed = false });
                    } else {
                        const done = stack.pop().?;
                        if (done.pushed) try self.popBlock();
                    }
                }
            }

            if (visited != n) return error.InvalidDominatorTree;
            return results;
        }
    };
}
