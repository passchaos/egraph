//! G27 (`v2.1.0`): Unified `ScopedHybridEngine` — Synchronized CFG Dominator-Tree
//! Scoping across BOTH `EGraph(Language, Analysis)` AND `relational.Database`!
//!
//! Composes `HybridEngine` (`src/hybrid.zig`), `O(delta)` `EGraph` + `ExplanationForest`
//! checkpoints, and `O(delta)` `Database` + `RelProofForest` checkpoints under a SINGLE
//! atomic `pushBlock` / `popBlock` CFG dominator-tree API:
//!   - Push algebraic equalities (`x == 0`), alignment/interval guards (`stride % 128 == 0`),
//!     AND relational facts / semilattice bounds / equality unions / deletions atomically!
//!   - Bidirectional equality mirroring: `eg_eq` assumptions propagate into `Database`
//!     equivalence sorts, and relational unions derived by Free-Join rules sync right back
//!     into the `EGraph` inside the active CFG block!
//!   - Zero-clone O(delta) `popBlock()` restores BOTH engines AND the bidirectional ID bridge
//!     atomically so sibling CFG branches never contaminate each other!
//!   - Per-block zero-trust `EGPRF02` proof export (for both algebraic+cross-boundary e-graph
//!     equivalences AND relational derivations), verified by the untouched <250-line
//!     `src/proof_verifier.zig`!

const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const egraph_mod = @import("egraph.zig");
const pattern_mod = @import("pattern.zig");
const emachine_mod = @import("machine.zig");
const runner_mod = @import("runner.zig");
const rel = @import("relational.zig");
const free_join = @import("free_join.zig");
const hybrid_mod = @import("hybrid.zig");
const pc = @import("proof_cert.zig");
pub const BlockId = u32;
pub const no_parent: u32 = std.math.maxInt(u32);

pub const IntervalBound = struct {
    lo: i64,
    hi: i64,
};
pub const AlignmentEntry = struct {
    class_id: Id,
    modulus: u64,
    remainder: u64,
};
pub const IntervalEntry = struct {
    class_id: Id,
    bound: IntervalBound,
};

/// Unified branch-local assumption spanning BOTH `EGraph` and `relational.Database`.
pub const HybridScopeAssumption = union(enum) {
    /// Equate two E-Graph classes (`lhs == rhs`) inside this CFG block (and mirror into `Database`!).
    eg_eq: struct {
        lhs: Id,
        rhs: Id,
        reason: []const u8 = "branch_eq",
    },
    /// Assert `class_id % modulus == remainder` on the active dominator stack.
    eg_alignment: struct {
        class_id: Id,
        modulus: u64,
        remainder: u64 = 0,
    },
    /// Assert `lo <= class_id <= hi` on the active dominator stack (tightened via intersection).
    eg_interval: struct {
        class_id: Id,
        lo: i64,
        hi: i64,
    },
    /// Insert a branch-local fact (or semilattice update) directly into a `Database` relation.
    db_fact: struct {
        table: rel.TableId,
        row: [rel.max_arity]rel.Value = [_]rel.Value{0} ** rel.max_arity,
        arity: u8 = 0,
    },
    /// Insert a branch-local relational fact keyed by an `EGraph` class `eg_id`
    /// (automatically mapped via `engine.ensureRelId(eg_id)` into column 0, followed by `extra_vals`).
    db_fact_eg: struct {
        table: rel.TableId,
        eg_id: Id,
        extra_vals: [rel.max_arity]rel.Value = [_]rel.Value{0} ** rel.max_arity,
        extra_len: u8 = 0,
    },
    /// Assert a branch-local equivalence `a == b` in `Database` equivalence-sort space.
    db_union: struct {
        a: rel.Value,
        b: rel.Value,
        rule_name: []const u8 = "branch_rel_eq",
    },
    /// Delete a key from a `Database` relation inside this block (rolled back atomically on pop).
    db_delete_key: struct {
        table: rel.TableId,
        keys: [rel.max_arity]rel.Value = [_]rel.Value{0} ** rel.max_arity,
        key_len: u8 = 0,
    },
    /// Subsume a key in a `Database` relation inside this block (rolled back atomically on pop).
    db_subsume_key: struct {
        table: rel.TableId,
        keys: [rel.max_arity]rel.Value = [_]rel.Value{0} ** rel.max_arity,
        key_len: u8 = 0,
    },

    pub fn egEq(lhs: Id, rhs: Id, reason: []const u8) HybridScopeAssumption {
        return .{ .eg_eq = .{ .lhs = lhs, .rhs = rhs, .reason = reason } };
    }

    pub fn egAlignment(class_id: Id, modulus: u64, remainder: u64) HybridScopeAssumption {
        return .{ .eg_alignment = .{ .class_id = class_id, .modulus = modulus, .remainder = remainder } };
    }

    pub fn egInterval(class_id: Id, lo: i64, hi: i64) HybridScopeAssumption {
        return .{ .eg_interval = .{ .class_id = class_id, .lo = lo, .hi = hi } };
    }

    pub fn dbFact(table: rel.TableId, row_vals: []const rel.Value) HybridScopeAssumption {
        std.debug.assert(row_vals.len <= rel.max_arity);
        var buf = [_]rel.Value{0} ** rel.max_arity;
        for (row_vals, 0..) |v, i| buf[i] = v;
        return .{ .db_fact = .{ .table = table, .row = buf, .arity = @intCast(row_vals.len) } };
    }

    pub fn dbFactForEg(table: rel.TableId, eg_id: Id, extra: []const rel.Value) HybridScopeAssumption {
        std.debug.assert(extra.len + 1 <= rel.max_arity);
        var buf = [_]rel.Value{0} ** rel.max_arity;
        for (extra, 0..) |v, i| buf[i] = v;
        return .{ .db_fact_eg = .{ .table = table, .eg_id = eg_id, .extra_vals = buf, .extra_len = @intCast(extra.len) } };
    }

    pub fn dbUnion(a: rel.Value, b: rel.Value, rule_name: []const u8) HybridScopeAssumption {
        return .{ .db_union = .{ .a = a, .b = b, .rule_name = rule_name } };
    }

    pub fn dbDeleteKey(table: rel.TableId, keys: []const rel.Value) HybridScopeAssumption {
        std.debug.assert(keys.len <= rel.max_arity);
        var buf = [_]rel.Value{0} ** rel.max_arity;
        for (keys, 0..) |v, i| buf[i] = v;
        return .{ .db_delete_key = .{ .table = table, .keys = buf, .key_len = @intCast(keys.len) } };
    }

    pub fn dbSubsumeKey(table: rel.TableId, keys: []const rel.Value) HybridScopeAssumption {
        std.debug.assert(keys.len <= rel.max_arity);
        var buf = [_]rel.Value{0} ** rel.max_arity;
        for (keys, 0..) |v, i| buf[i] = v;
        return .{ .db_subsume_key = .{ .table = table, .keys = buf, .key_len = @intCast(keys.len) } };
    }
};

pub const HybridDomBlockSpec = struct {
    block_id: BlockId,
    parent_idx: u32 = no_parent,
    assumptions: []const HybridScopeAssumption = &.{},
};

pub const HybridBlockStats = struct {
    block_id: BlockId = 0,
    depth: usize = 0,
    rounds: usize = 0,
    saturated: bool = false,
    egraph_applied: usize = 0,
    rel_matches: usize = 0,
    unions_forwarded: usize = 0,
    unions_imported: usize = 0,
};

pub const HybridDomTreeReport = struct {
    blocks_visited: usize = 0,
    max_depth: usize = 0,
    total_egraph_applied: usize = 0,
    total_rel_matches: usize = 0,
    total_unions_forwarded: usize = 0,
    total_unions_imported: usize = 0,
};

pub const ScopedHybridError = Allocator.Error || error{
    NoActiveBlock,
    ProofsNotEnabled,
    NotEquivalent,
    InvalidDominatorTree,
};

/// Unified CFG Dominator-Tree Scoped Hybrid Engine coupling `EGraph(Language, Analysis)`
/// and `relational.Database` under atomic O(delta) `pushBlock` / `popBlock` scoping.
pub fn ScopedHybridEngine(comptime Language: type, comptime Analysis: type) type {
    return struct {
        const Self = @This();
        pub const Engine = hybrid_mod.HybridEngine(Language, Analysis);
        pub const EG = egraph_mod.EGraph(Language, Analysis);
        pub const RewriteT = pattern_mod.Rewrite(Language, Analysis);
        pub const ProgT = emachine_mod.CompiledProgram(Language);

        const Frame = struct {
            block_id: BlockId,
            cp_token: Engine.CheckpointToken,
            align_len: usize,
            interval_len: usize,
            db_epoch: usize,
            touched_eg_start: usize,
            db_disp_cursor: usize,
        };

        allocator: Allocator,
        engine: *Engine,
        frames: std.ArrayList(Frame) = .empty,
        alignments: std.ArrayList(AlignmentEntry) = .empty,
        intervals: std.ArrayList(IntervalEntry) = .empty,
        /// E-Graph classes explicitly touched by `eg_eq` assumptions in each scope frame (for fast delta matching!).
        touched_eg_classes: std.ArrayList(Id) = .empty,

        /// Cached compiled E-Machine programs for zero-overhead repeated CFG block saturation!
        cached_rw_ptr: usize = 0,
        cached_rw_len: usize = 0,
        cached_progs: std.ArrayList(?ProgT) = .empty,
        scratch_match: emachine_mod.CompactMatchBuf = .{},
        scratch_dirty: std.ArrayList(Id) = .empty,

        pub fn init(allocator: Allocator, engine: *Engine) Self {
            return .{
                .allocator = allocator,
                .engine = engine,
            };
        }

        pub fn deinit(self: *Self) void {
            self.clearCachedPrograms();
            self.cached_progs.deinit(self.allocator);
            self.scratch_match.deinit(self.allocator);
            self.scratch_dirty.deinit(self.allocator);
            self.frames.deinit(self.allocator);
            self.alignments.deinit(self.allocator);
            self.intervals.deinit(self.allocator);
            self.touched_eg_classes.deinit(self.allocator);
        }

        fn clearCachedPrograms(self: *Self) void {
            for (self.cached_progs.items) |*slot| {
                if (slot.*) |*p| p.deinit(self.allocator);
            }
            self.cached_progs.clearRetainingCapacity();
            self.cached_rw_ptr = 0;
            self.cached_rw_len = 0;
        }

        fn ensureCompiledPrograms(self: *Self, rewrites: []const RewriteT) Allocator.Error!void {
            const ptr_val = @intFromPtr(rewrites.ptr);
            if (self.cached_rw_ptr == ptr_val and self.cached_rw_len == rewrites.len) return;
            self.clearCachedPrograms();
            try self.cached_progs.ensureTotalCapacity(self.allocator, rewrites.len);
            for (rewrites) |*rw| {
                switch (rw.searcher) {
                    .pattern => |pat| {
                        const prog = try ProgT.compile(self.allocator, pat);
                        self.cached_progs.appendAssumeCapacity(prog);
                    },
                    .custom => self.cached_progs.appendAssumeCapacity(null),
                }
            }
            self.cached_rw_ptr = ptr_val;
            self.cached_rw_len = rewrites.len;
        }

        /// Enable proof tracking on BOTH `engine.egraph` AND `engine.db` so any CFG block
        /// can export verified zero-trust `EGPRF02` proof certificates!
        pub fn enableProofs(self: *Self) Allocator.Error!void {
            try self.engine.enableProofs();
        }

        pub fn depth(self: *const Self) usize {
            return self.frames.items.len;
        }

        pub fn currentBlock(self: *const Self) ?BlockId {
            if (self.frames.items.len == 0) return null;
            return self.frames.items[self.frames.items.len - 1].block_id;
        }

        /// Atomically push a new CFG dominator-tree scope across BOTH `EGraph` AND `Database`
        /// in `O(delta)` without cloning either graph!
        pub noinline fn pushBlock(
            self: *Self,
            block_id: BlockId,
            assumptions: []const HybridScopeAssumption,
        ) Allocator.Error!void {
            // Ensure clean state before checkpointing so undo frames are exact.
            if (!self.engine.egraph.clean) _ = try self.engine.egraph.rebuild();
            _ = try self.engine.db.rebuild();

            const align_len = self.alignments.items.len;
            const interval_len = self.intervals.items.len;
            const touched_start = self.touched_eg_classes.items.len;
            const start_epoch = self.engine.db.epoch;
            const start_disp = self.engine.db.uf.displaced.items.len;

            const cp_token = try self.engine.checkpoint();
            errdefer {
                self.alignments.shrinkRetainingCapacity(align_len);
                self.intervals.shrinkRetainingCapacity(interval_len);
                self.touched_eg_classes.shrinkRetainingCapacity(touched_start);
                self.engine.rollback(cp_token) catch {};
            }

            try self.frames.ensureUnusedCapacity(self.allocator, 1);

            var eg_dirty = false;
            var db_dirty = false;
            for (assumptions) |a| {
                switch (a) {
                    .eg_eq => |eq| {
                        const ca = self.engine.egraph.find(eq.lhs);
                        const cb = self.engine.egraph.find(eq.rhs);
                        if (ca != cb) {
                            _ = try self.engine.egraph.unionWithReason(ca, cb, eq.reason);
                            try self.touched_eg_classes.append(self.allocator, ca);
                            try self.touched_eg_classes.append(self.allocator, cb);
                            eg_dirty = true;
                        }
                        // Mirror branch equality immediately into `Database` equivalence-sort space!
                        const ra = try self.engine.ensureRelId(ca);
                        const rb = try self.engine.ensureRelId(cb);
                        if (self.engine.db.find(ra) != self.engine.db.find(rb)) {
                            _ = try self.engine.db.unionWithRule(ra, rb, eq.reason);
                            db_dirty = true;
                        }
                    },
                    .eg_alignment => |al| {
                        try self.alignments.append(self.allocator, .{
                            .class_id = self.engine.egraph.find(al.class_id),
                            .modulus = al.modulus,
                            .remainder = al.remainder,
                        });
                    },
                    .eg_interval => |iv| {
                        try self.intervals.append(self.allocator, .{
                            .class_id = self.engine.egraph.find(iv.class_id),
                            .bound = .{ .lo = iv.lo, .hi = iv.hi },
                        });
                    },
                    .db_fact => |f| {
                        _ = try self.engine.db.insert(f.table, f.row[0..f.arity]);
                        db_dirty = true;
                    },
                    .db_fact_eg => |fe| {
                        const rid = try self.engine.ensureRelId(fe.eg_id);
                        var full_row = [_]rel.Value{0} ** rel.max_arity;
                        full_row[0] = rid;
                        for (0..fe.extra_len) |i| full_row[i + 1] = fe.extra_vals[i];
                        _ = try self.engine.db.insert(fe.table, full_row[0 .. fe.extra_len + 1]);
                        try self.touched_eg_classes.append(self.allocator, self.engine.egraph.find(fe.eg_id));
                        db_dirty = true;
                    },
                    .db_union => |u| {
                        _ = try self.engine.db.unionWithRule(u.a, u.b, u.rule_name);
                        db_dirty = true;
                    },
                    .db_delete_key => |dk| {
                        _ = try self.engine.db.deleteKeyChecked(dk.table, dk.keys[0..dk.key_len]);
                        db_dirty = true;
                    },
                    .db_subsume_key => |sk| {
                        _ = try self.engine.db.subsumeKey(sk.table, sk.keys[0..sk.key_len]);
                        db_dirty = true;
                    },
                }
            }

            if (eg_dirty) _ = try self.engine.egraph.rebuild();
            if (db_dirty) _ = try self.engine.db.rebuild();

            self.frames.appendAssumeCapacity(.{
                .block_id = block_id,
                .cp_token = cp_token,
                .align_len = align_len,
                .interval_len = interval_len,
                .db_epoch = start_epoch,
                .touched_eg_start = touched_start,
                .db_disp_cursor = start_disp,
            });
        }

        /// Atomically pop the innermost CFG dominator block in `O(delta)` across BOTH
        /// `EGraph` AND `Database` AND the ID bridge!
        pub noinline fn popBlock(self: *Self) ScopedHybridError!void {
            if (self.frames.items.len == 0) return error.NoActiveBlock;
            const frame = self.frames.items[self.frames.items.len - 1];
            try self.engine.rollback(frame.cp_token);
            self.frames.items.len -= 1;
            self.alignments.shrinkRetainingCapacity(frame.align_len);
            self.intervals.shrinkRetainingCapacity(frame.interval_len);
            self.touched_eg_classes.shrinkRetainingCapacity(frame.touched_eg_start);
        }

        /// Query whether `id` is known to satisfy `id % modulus == 0` under active dominator assumptions
        /// (with exact divisibility implication: `x % 128 == 0 => x % 64 == 0`).
        pub fn isAligned(self: *const Self, id: Id, modulus: u64) bool {
            if (modulus <= 1) return true;
            const canon = self.engine.egraph.find(id);
            for (self.alignments.items) |al| {
                if (self.engine.egraph.find(al.class_id) == canon) {
                    if (al.remainder == 0 and al.modulus >= modulus and (al.modulus % modulus) == 0) {
                        return true;
                    }
                }
            }
            return false;
        }

        /// Return the tightest intersected interval `[lo, hi]` for `id` across all active dominator blocks.
        pub fn intervalOf(self: *const Self, id: Id) ?IntervalBound {
            const canon = self.engine.egraph.find(id);
            var acc: ?IntervalBound = null;
            for (self.intervals.items) |iv| {
                if (self.engine.egraph.find(iv.class_id) == canon) {
                    if (acc) |prev| {
                        acc = .{
                            .lo = @max(prev.lo, iv.bound.lo),
                            .hi = @min(prev.hi, iv.bound.hi),
                        };
                    } else {
                        acc = iv.bound;
                    }
                }
            }
            return acc;
        }

        /// Run synchronized cross-boundary hybrid saturation (`EGraph <-> Database`) inside
        /// the currently active CFG dominator scope!
        ///
        /// Uses pre-compiled E-Machine programs (`ensureCompiledPrograms`) + dirty-class delta
        /// narrowing + epoch-based `runRulesFromEpoch` / `runRulesBatchAdaptive` so repeated
        /// CFG block pushes stay strictly `O(delta)`!
        pub noinline fn saturateBlock(
            self: *Self,
            eg_rewrites: []const RewriteT,
            rel_rules: []const rel.RelationalRule,
            config: hybrid_mod.HybridSatConfig,
        ) Allocator.Error!HybridBlockStats {
            var stats = HybridBlockStats{
                .block_id = self.currentBlock() orelse 0,
                .depth = self.frames.items.len,
            };

            const max_rounds = @max(@as(usize, 1), config.max_rounds);
            const use_fast_delta = self.frames.items.len > 0 and eg_rewrites.len > 0;
            if (use_fast_delta) {
                try self.ensureCompiledPrograms(eg_rewrites);
            }

            const scope_epoch: usize = if (self.frames.items.len > 0)
                self.frames.items[self.frames.items.len - 1].db_epoch
            else
                0;

            for (0..max_rounds) |r| {
                stats.rounds = r + 1;
                var round_progress = false;

                // 1. E-Graph rewriting step (dirty-class focused inside CFG scope, full Runner at root!)
                if (eg_rewrites.len > 0) {
                    if (use_fast_delta and self.touched_eg_classes.items.len > 0) {
                        const eg_applied = try self.runScopedEgDelta(eg_rewrites, config.egraph_config.iter_limit);
                        stats.egraph_applied += eg_applied;
                        if (eg_applied > 0) round_progress = true;
                    } else {
                        var runner = runner_mod.Runner(Language, Analysis).init(config.egraph_config);
                        var rep = try runner.run(&self.engine.egraph, eg_rewrites);
                        defer rep.deinit(self.allocator);
                        stats.egraph_applied += rep.total_applications;
                        if (rep.total_applications > 0) round_progress = true;
                    }
                }

                // 2. Forward sync: EGraph -> Database (strict O(delta) inside active CFG block!)
                if (self.frames.items.len > 0 and self.engine.synced_once) {
                    const uf_fwd = try self.syncTouchedEGraphToDb();
                    stats.unions_forwarded += uf_fwd;
                    if (uf_fwd > 0) round_progress = true;
                } else {
                    const fwd = try self.engine.syncEGraphToDb();
                    stats.unions_forwarded += fwd.unions_forwarded;
                    if (fwd.nodes_projected > 0 or fwd.unions_forwarded > 0) round_progress = true;
                }

                // 3. Relational Free-Join / Semilattice Datalog rules inside active scope!
                if (rel_rules.len > 0) {
                    if (self.frames.items.len > 0 and rel_rules.len <= 8) {
                        const rm: usize = if (self.engine.db.runRulesFromEpoch(rel_rules, config.batch_config.max_iters, scope_epoch)) |rs|
                            rs.total_matches
                        else |err| switch (err) {
                            error.OutOfMemory => return error.OutOfMemory,
                            error.InvalidEpoch => (try free_join.runRulesBatchAdaptive(&self.engine.db, rel_rules, config.batch_config)).total_matches,
                        };
                        stats.rel_matches += rm;
                        if (rm > 0) round_progress = true;
                    } else {
                        const bstat = try free_join.runRulesBatchAdaptive(&self.engine.db, rel_rules, config.batch_config);
                        stats.rel_matches += bstat.total_matches;
                        if (bstat.total_matches > 0) round_progress = true;
                    }
                }

                // 4. Reverse sync: strict O(delta) Database displaced-IDs -> EGraph!
                if (self.frames.items.len > 0) {
                    const imported = try self.syncDeltaDbToEGraph();
                    stats.unions_imported += imported;
                    if (imported > 0) round_progress = true;
                } else {
                    const rev = try self.engine.syncDbToEGraph();
                    stats.unions_imported += rev.unions_imported;
                    if (rev.unions_imported > 0) round_progress = true;
                }

                if (!round_progress) {
                    stats.saturated = true;
                    break;
                }
            }

            return stats;
        }

        /// Strict O(delta) reverse sync: inspects ONLY newly displaced relational UF IDs
        /// (db.uf.displaced[cursor..]) instead of scanning all mapped IDs!
        fn syncDeltaDbToEGraph(self: *Self) Allocator.Error!usize {
            const top = &self.frames.items[self.frames.items.len - 1];
            const disp = self.engine.db.uf.displaced.items;
            if (top.db_disp_cursor >= disp.len) return 0;

            var imported: usize = 0;
            for (disp[top.db_disp_cursor..]) |d_rid| {
                const root_rid = self.engine.db.find(d_rid);
                const eg_a = self.engine.rel_to_eg.get(d_rid) orelse continue;
                const eg_b = self.engine.rel_to_eg.get(root_rid) orelse continue;
                const ca = self.engine.egraph.find(eg_a);
                const cb = self.engine.egraph.find(eg_b);
                if (ca != cb) {
                    if (try self.engine.egraph.unionWithReason(ca, cb, "hybrid-rel")) {
                        imported += 1;
                        try self.touched_eg_classes.append(self.allocator, ca);
                        try self.touched_eg_classes.append(self.allocator, cb);
                    }
                }
            }
            top.db_disp_cursor = disp.len;
            if (imported > 0) _ = try self.engine.egraph.rebuild();
            return imported;
        }

        /// Strict O(delta) forward sync of ONLY e-classes touched in the active CFG block
        /// (avoiding O(N) full-EGraph rescanning across every dominator-tree basic block!).
        fn syncTouchedEGraphToDb(self: *Self) Allocator.Error!usize {
            const eg = &self.engine.egraph;
            const frame = self.frames.items[self.frames.items.len - 1];
            const touched = self.touched_eg_classes.items[frame.touched_eg_start..];
            if (touched.len == 0) return 0;

            var unions_fwd: usize = 0;
            for (touched) |raw_id| {
                const root_id = eg.find(raw_id);
                const r_raw = try self.engine.ensureRelId(raw_id);
                const r_root = try self.engine.ensureRelId(root_id);
                if (self.engine.db.find(r_raw) != self.engine.db.find(r_root)) {
                    const merged = if (self.engine.db.proofsEnabled())
                        try self.engine.db.unionWithRule(r_raw, r_root, "egraph-sync")
                    else
                        try self.engine.db.union_(r_raw, r_root);
                    if (merged) unions_fwd += 1;
                }
            }
            if (unions_fwd > 0) _ = try self.engine.db.rebuild();
            return unions_fwd;
        }

        /// Fast O(delta) E-Graph rewriting inside a CFG block using cached compiled E-Machine
        /// programs restricted to the ancestor cone of classes touched by branch assumptions!
        fn runScopedEgDelta(self: *Self, rewrites: []const RewriteT, max_iters: usize) Allocator.Error!usize {
            const eg = &self.engine.egraph;
            const frame = self.frames.items[self.frames.items.len - 1];
            const lim = @max(@as(usize, 1), max_iters);
            var total_applied: usize = 0;

            for (0..lim) |_| {
                self.scratch_dirty.clearRetainingCapacity();
                const cur_epoch = eg.memo_version;
                // Collect classes explicitly touched in this block + their direct parent classes
                // (2-hop ancestor cone so algebraic rewrites like `add(x, 0) -> x` & `mul(add(x, 0), y)` fire!).
                var seen: std.AutoHashMapUnmanaged(Id, void) = .empty;
                defer seen.deinit(self.allocator);

                for (self.touched_eg_classes.items[frame.touched_eg_start..]) |tid| {
                    const c = eg.find(tid);
                    if (!seen.contains(c)) {
                        try seen.put(self.allocator, c, {});
                        try self.scratch_dirty.append(self.allocator, c);
                    }
                }
                // Also pick up any class dirtied by the last rebuild in this block.
                var expand_end = self.scratch_dirty.items.len;
                var hop: usize = 0;
                while (hop < 2) : (hop += 1) {
                    const hop_start = if (hop == 0) 0 else expand_end;
                    const hop_end = self.scratch_dirty.items.len;
                    expand_end = hop_end;
                    for (self.scratch_dirty.items[hop_start..hop_end]) |cid| {
                        const cls = eg.getClass(cid);
                        var pe_idx = cls.parent_head;
                        while (pe_idx != std.math.maxInt(u32)) {
                            const pe = eg.parent_pool.items[pe_idx];
                            const p_canon = eg.find(pe.parent_id);
                            if (!seen.contains(p_canon)) {
                                try seen.put(self.allocator, p_canon, {});
                                try self.scratch_dirty.append(self.allocator, p_canon);
                            }
                            pe_idx = pe.next;
                        }
                    }
                }

                var iter_applied: usize = 0;
                for (rewrites, 0..) |*rw, ri| {
                    self.scratch_match.clearRetainingCapacity();
                    if (self.cached_progs.items[ri]) |*prog| {
                        try prog.runOnClassesCompact(self.allocator, eg, self.scratch_dirty.items, &self.scratch_match, std.math.maxInt(usize), null);
                        const stored = self.scratch_match.storedCount();
                        const stride = self.scratch_match.stride;
                        for (0..stored) |mi| {
                            const base = mi * stride;
                            const root_id = self.scratch_match.ids.items[base];
                            var sub = pattern_mod.Subst{};
                            defer sub.deinit(self.allocator);
                            for (prog.var_regs, 0..) |vr, vi| {
                                const bid = self.scratch_match.ids.items[base + 1 + vi];
                                if (bid.isValid()) {
                                    const vidx = vr.variable.index();
                                    if (vidx < pattern_mod.Subst.inline_cap) {
                                        sub.inline_bindings[vidx] = bid;
                                    } else {
                                        try sub.put(self.allocator, vr.variable, bid);
                                    }
                                }
                            }
                            if (rw.condition) |cond| if (!cond(eg, root_id, &sub)) continue;
                            const changed: bool = switch (rw.applier) {
                                .pattern => |rhs| blk: {
                                    const new_id = try rhs.apply(eg, &sub);
                                    break :blk try eg.unionWithReason(root_id, new_id, rw.name);
                                },
                                .custom => |ca| try ca.apply_fn(ca.ctx, eg, root_id, &sub),
                            };
                            if (changed) {
                                iter_applied += 1;
                                try self.touched_eg_classes.append(self.allocator, eg.find(root_id));
                            }
                        }
                    }
                }

                if (iter_applied == 0) break;
                total_applied += iter_applied;
                _ = try eg.rebuild();
                _ = cur_epoch;
            }
            return total_applied;
        }

        /// Export a zero-trust `EGPRF02` binary proof certificate for `lhs == rhs` inside the
        /// currently active CFG block (covering algebraic rewrites, relational derivations synced
        /// from `Database`, AND active branch assumptions!). Verified by `src/proof_verifier.zig`.
        pub noinline fn exportBlockProofBytes(
            self: *Self,
            allocator: Allocator,
            lhs: Id,
            rhs: Id,
        ) ScopedHybridError![]u8 {
            if (!self.engine.proofs_active) return error.ProofsNotEnabled;
            if (self.engine.egraph.find(lhs) != self.engine.egraph.find(rhs)) return error.NotEquivalent;
            var cert = self.engine.exportProofCert(allocator, lhs, rhs) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.NotEquivalent,
            };
            defer cert.deinit(allocator);
            return pc.saveProofCert(allocator, &cert);
        }

        /// Export a zero-trust `EGPRF02` binary proof certificate for a relational equivalence
        /// `a == b` derived in `engine.db` inside the currently active CFG block!
        pub noinline fn exportRelProofBytes(
            self: *Self,
            allocator: Allocator,
            a: rel.Value,
            b: rel.Value,
        ) ScopedHybridError![]u8 {
            if (!self.engine.proofs_active) return error.ProofsNotEnabled;
            if (self.engine.db.find(a) != self.engine.db.find(b)) return error.NotEquivalent;
            var cert = self.engine.db.exportProofCert(allocator, a, b) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.NotEquivalent,
            };
            defer cert.deinit(allocator);
            return pc.saveProofCert(allocator, &cert);
        }

        /// Automated iterative pre-order DFS traversal over a CFG Dominator Tree:
        /// atomically pushes each block across BOTH `EGraph` + `Database`, runs synchronized
        /// hybrid saturation, invokes `visit_fn(ctx, self, block_idx, stats)`, recurses into
        /// dominated children, and pops cleanly in `O(delta)` (stack-safe with guaranteed OOM unwind!).
        pub noinline fn optimizeDominatorTree(
            self: *Self,
            blocks: []const HybridDomBlockSpec,
            eg_rewrites: []const RewriteT,
            rel_rules: []const rel.RelationalRule,
            config: hybrid_mod.HybridSatConfig,
            visitor_ctx: anytype,
            comptime visit_fn: fn (@TypeOf(visitor_ctx), *Self, usize, HybridBlockStats) anyerror!void,
        ) anyerror!HybridDomTreeReport {
            var report = HybridDomTreeReport{};
            if (blocks.len == 0) return report;

            const child_head = try self.allocator.alloc(u32, blocks.len);
            defer self.allocator.free(child_head);
            const child_next = try self.allocator.alloc(u32, blocks.len);
            defer self.allocator.free(child_next);
            @memset(child_head, no_parent);
            @memset(child_next, no_parent);

            var roots: std.ArrayList(u32) = .empty;
            defer roots.deinit(self.allocator);

            var i: usize = blocks.len;
            while (i > 0) {
                i -= 1;
                const p = blocks[i].parent_idx;
                if (p == no_parent) {
                    try roots.append(self.allocator, @intCast(i));
                } else {
                    if (p >= blocks.len or p == i) return error.InvalidDominatorTree;
                    child_next[i] = child_head[p];
                    child_head[p] = @intCast(i);
                }
            }
            if (roots.items.len == 0) return error.InvalidDominatorTree;

            const DfsFrame = struct {
                idx: u32,
                next_child: u32,
            };
            var stack: std.ArrayList(DfsFrame) = .empty;
            defer {
                while (stack.items.len > 0) {
                    stack.items.len -= 1;
                    self.popBlock() catch {};
                }
                stack.deinit(self.allocator);
            }

            var ri: usize = roots.items.len;
            while (ri > 0) {
                ri -= 1;
                const root_idx = roots.items[ri];
                try self.pushBlock(blocks[root_idx].block_id, blocks[root_idx].assumptions);
                {
                    errdefer self.popBlock() catch {};
                    try stack.append(self.allocator, .{ .idx = root_idx, .next_child = child_head[root_idx] });
                }

                const rstats = try self.saturateBlock(eg_rewrites, rel_rules, config);
                report.blocks_visited += 1;
                if (self.depth() > report.max_depth) report.max_depth = self.depth();
                report.total_egraph_applied += rstats.egraph_applied;
                report.total_rel_matches += rstats.rel_matches;
                report.total_unions_forwarded += rstats.unions_forwarded;
                report.total_unions_imported += rstats.unions_imported;
                try visit_fn(visitor_ctx, self, root_idx, rstats);

                while (stack.items.len > 0) {
                    const top = &stack.items[stack.items.len - 1];
                    const ch = top.next_child;
                    if (ch == no_parent) {
                        stack.items.len -= 1;
                        try self.popBlock();
                    } else {
                        top.next_child = child_next[ch];
                        try self.pushBlock(blocks[ch].block_id, blocks[ch].assumptions);
                        {
                            errdefer self.popBlock() catch {};
                            try stack.append(self.allocator, .{ .idx = ch, .next_child = child_head[ch] });
                        }
                        const cstats = try self.saturateBlock(eg_rewrites, rel_rules, config);
                        report.blocks_visited += 1;
                        if (self.depth() > report.max_depth) report.max_depth = self.depth();
                        report.total_egraph_applied += cstats.egraph_applied;
                        report.total_rel_matches += cstats.rel_matches;
                        report.total_unions_forwarded += cstats.unions_forwarded;
                        report.total_unions_imported += cstats.unions_imported;
                        try visit_fn(visitor_ctx, self, ch, cstats);
                    }
                }
            }

            return report;
        }
    };
}
