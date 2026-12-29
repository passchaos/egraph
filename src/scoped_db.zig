//! G26 (`v2.0.0`): CFG Dominator-Tree Scoped / Context-Sensitive Relational Database (`src/scoped_db.zig`).
//!
//! Brings G25's `ScopedEGraph` CFG dominator-tree scoping to `relational.Database`:
//!   - **O(delta) Dominator-Tree Push/Pop (`ScopedDatabase`)**:
//!     Uses G21's `Database.checkpoint()` / `rollback()` to push branch-local facts
//!     (types, alignments, shape bounds, predicates), equality unions, deletes, and
//!     subsumptions down CFG dominator-tree basic blocks with **zero table cloning**!
//!     Rolling back restores ALL tables, semilattice merge cells (`min`/`max`/`bit_or`/
//!     `bit_and`/`interval_meet`/`interval_join`), union-find roots, subsumptions,
//!     epochs, and `RelProofForest` edges cleanly to the exact parent block state.
//!   - **Adaptive Multi-Query Free-Join & Semi-Naive Delta Saturation**:
//!     Runs either G22's `runRulesBatchAdaptive` (shared tries + NEON SIMD prefix dispatch)
//!     or strict `O(delta)` `runRulesFromEpoch` inside each active CFG block.
//!   - **Per-Block Zero-Trust `EGPRF02` Proof Export**:
//!     When proofs are enabled (`enableProofs` / `registerProofTermTable`), exports
//!     independently verifiable `EGPRF02` proof certificates for equivalences derived under
//!     active dominator-path assumptions, audited by the untouched < 250-line `ProofVerifier`!
//!   - **Symmetric Support-Counted `DRed` Dominator Scoping (`ScopedDRedSession`)**:
//!     Maintains live per-tuple support-counted `DRedMaintenance` across CFG dominator
//!     push/pop (applying exact inverse base-fact insertions/retractions on `popBlock`)
//!     so negated branches retract facts and rederive alternative supports incrementally!

const std = @import("std");
const Allocator = std.mem.Allocator;
const rel = @import("relational.zig");
const fj = @import("free_join.zig");
const dred_mod = @import("relational_dred.zig");
const rel_proof = @import("relational_proof.zig");
const pc = @import("proof_cert.zig");

pub const BlockId = u32;
pub const Value = rel.Value;
pub const TableId = rel.TableId;
pub const Database = rel.Database;
pub const RelationalRule = rel.RelationalRule;
pub const DRedMaintenance = dred_mod.DRedMaintenance;

pub const ScopedDbError = Allocator.Error || error{
    EmptyScopeStack,
    InvalidDominatorTree,
    InvalidEpoch,
};

/// Context-sensitive branch assumption pushed when entering a CFG basic block.
pub const DbScopeAssumption = union(enum) {
    /// Insert a branch-local relational fact (supports semilattice tables too!).
    insert_fact: struct {
        table: TableId,
        row: [rel.max_arity]Value = .{0} ** rel.max_arity,
        arity: u8,
    },
    /// Equate two relational e-class IDs under a rule label (proof-tracked when proofs enabled).
    union_vals: struct {
        a: Value,
        b: Value,
        rule_name: []const u8 = "branch_assume",
    },
    /// Delete an existing row by key within this branch scope (restored on `popBlock`!).
    delete_key: struct {
        table: TableId,
        key: [rel.max_arity]Value = .{0} ** rel.max_arity,
        n_keys: u8,
    },
    /// Mark an existing row subsumed by key within this branch scope (restored on `popBlock`!).
    subsume_key: struct {
        table: TableId,
        key: [rel.max_arity]Value = .{0} ** rel.max_arity,
        n_keys: u8,
    },

    pub fn fact(table: TableId, row_slice: []const Value) DbScopeAssumption {
        var buf: [rel.max_arity]Value = .{0} ** rel.max_arity;
        std.debug.assert(row_slice.len <= rel.max_arity);
        @memcpy(buf[0..row_slice.len], row_slice);
        return .{ .insert_fact = .{
            .table = table,
            .row = buf,
            .arity = @intCast(row_slice.len),
        } };
    }

    pub fn unionEq(a: Value, b: Value, rule_name: []const u8) DbScopeAssumption {
        return .{ .union_vals = .{ .a = a, .b = b, .rule_name = rule_name } };
    }

    pub fn deleteByKey(table: TableId, key_slice: []const Value) DbScopeAssumption {
        var buf: [rel.max_arity]Value = .{0} ** rel.max_arity;
        std.debug.assert(key_slice.len <= rel.max_arity);
        @memcpy(buf[0..key_slice.len], key_slice);
        return .{ .delete_key = .{
            .table = table,
            .key = buf,
            .n_keys = @intCast(key_slice.len),
        } };
    }

    pub fn subsumeByKey(table: TableId, key_slice: []const Value) DbScopeAssumption {
        var buf: [rel.max_arity]Value = .{0} ** rel.max_arity;
        std.debug.assert(key_slice.len <= rel.max_arity);
        @memcpy(buf[0..key_slice.len], key_slice);
        return .{ .subsume_key = .{
            .table = table,
            .key = buf,
            .n_keys = @intCast(key_slice.len),
        } };
    }
};

pub const ScopeSatMode = enum(u8) {
    /// G22 adaptive multi-query shared-index batch Free-Join (`runRulesBatchAdaptive`).
    adaptive_batch = 0,
    /// Strict `O(delta)` semi-naive evaluation from the block's pre-assumption epoch (`runRulesFromEpoch`).
    semi_naive_delta = 1,
    /// Standard full semi-naive `runRules`.
    full_rules = 2,
};

pub const ScopedDbConfig = struct {
    mode: ScopeSatMode = .adaptive_batch,
    max_iters: usize = 32,
    batch_config: fj.AdaptiveBatchConfig = .{},
    rebuild_on_push: bool = true,
};

pub const ScopedDbBlockReport = struct {
    block_id: BlockId = 0,
    depth: usize = 0,
    assumptions_applied: usize = 0,
    iterations: usize = 0,
    total_matches: usize = 0,
    saturated: bool = false,
    live_rows_after: usize = 0,
};

pub const DbDominatorBlockSpec = struct {
    block_id: BlockId,
    /// Immediate dominator in the CFG (`null` for CFG entry root).
    idom: ?BlockId = null,
    /// Branch-local facts / equalities / deletions active in this block and its dominated subtree.
    assumptions: []const DbScopeAssumption = &.{},
    /// Optional equivalence `(lhs, rhs)` to export as an `EGPRF02` certificate inside this block.
    proof_query: ?struct { lhs: Value, rhs: Value } = null,
};

const ScopeFrame = struct {
    block_id: BlockId,
    cp_token: Database.CheckpointToken,
    start_epoch: usize,
    assumptions_applied: usize,
    label: ?[]u8 = null,
};

/// Dominator-Tree Scoped / Context-Sensitive Relational `Database`.
///
/// Wraps any `relational.Database` (with optional semilattice tables and `RelProofForest`)
/// and provides `O(delta)` CFG basic-block `pushBlock` / `saturateBlock` / `exportBlockProofBytes` /
/// `popBlock` with zero table cloning!
pub const ScopedDatabase = struct {
    allocator: Allocator,
    db: *Database,
    frames: std.ArrayList(ScopeFrame) = .empty,

    pub fn init(allocator: Allocator, db: *Database) ScopedDatabase {
        return .{
            .allocator = allocator,
            .db = db,
        };
    }

    pub fn deinit(self: *ScopedDatabase) void {
        // Cleanly unwind any still-open scopes on teardown.
        while (self.frames.items.len > 0) {
            self.popBlock() catch {
                const top = self.frames.pop().?;
                if (top.label) |lbl| self.allocator.free(lbl);
            };
        }
        self.frames.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn depth(self: *const ScopedDatabase) usize {
        return self.frames.items.len;
    }

    pub fn activeBlock(self: *const ScopedDatabase) ?BlockId {
        if (self.frames.items.len == 0) return null;
        return self.frames.items[self.frames.items.len - 1].block_id;
    }

    pub fn enableProofs(self: *ScopedDatabase) Allocator.Error!void {
        return self.db.enableProofs();
    }

    pub fn registerProofTermTable(self: *ScopedDatabase, spec: rel_proof.ProofTermTableSpec) Allocator.Error!void {
        return self.db.registerProofTermTable(spec);
    }

    /// Pushes a new dominator-tree basic block scope in `O(delta)` via `Database.checkpoint()`
    /// and applies `assumptions`. On OOM, rolls back atomically leaving `db` untouched!
    pub noinline fn pushBlock(
        self: *ScopedDatabase,
        block_id: BlockId,
        assumptions: []const DbScopeAssumption,
    ) Allocator.Error!void {
        return self.pushBlockLabeled(block_id, null, assumptions, true);
    }

    pub noinline fn pushBlockLabeled(
        self: *ScopedDatabase,
        block_id: BlockId,
        label: ?[]const u8,
        assumptions: []const DbScopeAssumption,
        rebuild_on_push: bool,
    ) Allocator.Error!void {
        const lbl_copy: ?[]u8 = if (label) |l| try self.allocator.dupe(u8, l) else null;
        errdefer if (lbl_copy) |lc| self.allocator.free(lc);

        // Pre-reserve frame slot before checkpointing so OOM never leaves an untracked checkpoint.
        try self.frames.ensureUnusedCapacity(self.allocator, 1);

        const start_epoch = self.db.epoch;
        const cp = try self.db.checkpoint();
        errdefer self.db.rollback(cp) catch {};

        var applied: usize = 0;
        for (assumptions) |a| {
            switch (a) {
                .insert_fact => |f| {
                    if (try self.db.insert(f.table, f.row[0..f.arity])) applied += 1;
                },
                .union_vals => |u| {
                    if (try self.db.unionWithRule(u.a, u.b, u.rule_name)) applied += 1;
                },
                .delete_key => |d| {
                    if (try self.db.deleteKeyChecked(d.table, d.key[0..d.n_keys])) applied += 1;
                },
                .subsume_key => |s| {
                    if (try self.db.subsumeKey(s.table, s.key[0..s.n_keys])) applied += 1;
                },
            }
        }
        if (rebuild_on_push and assumptions.len > 0) {
            _ = try self.db.rebuild();
        }

        self.frames.appendAssumeCapacity(.{
            .block_id = block_id,
            .cp_token = cp,
            .start_epoch = start_epoch,
            .assumptions_applied = applied,
            .label = lbl_copy,
        });
    }

    /// Pops the top basic block scope, restoring ALL tables, semilattice merges, union-find
    /// roots, subsumptions, epochs, and `RelProofForest` edges in strict `O(delta)` time!
    pub noinline fn popBlock(self: *ScopedDatabase) ScopedDbError!void {
        if (self.frames.items.len == 0) return error.EmptyScopeStack;
        const top = self.frames.items[self.frames.items.len - 1];
        try self.db.rollback(top.cp_token);
        _ = self.frames.pop();
        if (top.label) |lbl| self.allocator.free(lbl);
    }

    /// Runs context-sensitive relational saturation inside the currently active CFG block.
    pub noinline fn saturateBlock(
        self: *ScopedDatabase,
        rules: []const RelationalRule,
        config: ScopedDbConfig,
    ) ScopedDbError!ScopedDbBlockReport {
        const cur_depth = self.frames.items.len;
        const blk_id: BlockId = if (cur_depth > 0) self.frames.items[cur_depth - 1].block_id else 0;
        const start_ep: usize = if (cur_depth > 0) self.frames.items[cur_depth - 1].start_epoch else 0;
        const applied: usize = if (cur_depth > 0) self.frames.items[cur_depth - 1].assumptions_applied else 0;

        var report = ScopedDbBlockReport{
            .block_id = blk_id,
            .depth = cur_depth,
            .assumptions_applied = applied,
        };

        if (rules.len == 0) {
            report.saturated = true;
            report.live_rows_after = countLiveRows(self.db);
            return report;
        }

        switch (config.mode) {
            .adaptive_batch => {
                var bcfg = config.batch_config;
                if (config.max_iters > 0) bcfg.max_iters = config.max_iters;
                const st = try self.db.runRulesBatchAdaptive(rules, bcfg);
                report.iterations = st.iterations;
                report.total_matches = st.total_matches;
                report.saturated = st.saturated;
            },
            .semi_naive_delta => {
                const st = try self.db.runRulesFromEpoch(rules, config.max_iters, start_ep);
                report.iterations = st.iterations;
                report.total_matches = st.total_matches;
                report.saturated = st.saturated;
            },
            .full_rules => {
                const st = try self.db.runRules(rules, config.max_iters);
                report.iterations = st.iterations;
                report.total_matches = st.total_matches;
                report.saturated = st.saturated;
            },
        }

        report.live_rows_after = countLiveRows(self.db);
        return report;
    }

    /// Exports an independently verifiable `EGPRF02` proof certificate for `lhs == rhs`
    /// under the active dominator-path assumptions, audited by `< 250`-line `ProofVerifier`!
    pub noinline fn exportBlockProofBytes(
        self: *const ScopedDatabase,
        allocator: Allocator,
        lhs: Value,
        rhs: Value,
    ) pc.CertError![]u8 {
        var cert = try self.db.exportProofCert(allocator, lhs, rhs);
        defer cert.deinit(allocator);
        return pc.saveProofCert(allocator, &cert);
    }

    /// Automated single-pass iterative pre-order DFS over a CFG Dominator Tree!
    /// Pushes each block's assumptions in `O(delta)`, saturates context-sensitively,
    /// invokes `visitor_fn(visitor_ctx, self, report, proof_bytes_opt)` while the block is live,
    /// and pops cleanly before visiting sibling branches (stack-safe + OOM-safe unwind!).
    pub noinline fn optimizeDominatorTree(
        self: *ScopedDatabase,
        allocator: Allocator,
        blocks: []const DbDominatorBlockSpec,
        rules: []const RelationalRule,
        config: ScopedDbConfig,
        visitor_ctx: anytype,
        comptime visitor_fn: fn (
            ctx: @TypeOf(visitor_ctx),
            scoped: *ScopedDatabase,
            report: ScopedDbBlockReport,
            proof_bytes: ?[]const u8,
        ) anyerror!void,
    ) anyerror!usize {
        if (blocks.len == 0) return 0;

        var id_to_idx: std.AutoHashMapUnmanaged(BlockId, usize) = .empty;
        defer id_to_idx.deinit(allocator);
        try id_to_idx.ensureTotalCapacity(allocator, @intCast(blocks.len));
        for (blocks, 0..) |b, i| {
            if (id_to_idx.contains(b.block_id)) return error.InvalidDominatorTree;
            id_to_idx.putAssumeCapacity(b.block_id, i);
        }

        const children = try allocator.alloc(std.ArrayList(usize), blocks.len);
        for (children) |*ch| ch.* = .empty;
        defer {
            for (children) |*ch| ch.deinit(allocator);
            allocator.free(children);
        }

        var roots: std.ArrayList(usize) = .empty;
        defer roots.deinit(allocator);

        for (blocks, 0..) |b, i| {
            if (b.idom) |p_id| {
                const p_idx = id_to_idx.get(p_id) orelse return error.InvalidDominatorTree;
                if (p_idx == i) return error.InvalidDominatorTree;
                try children[p_idx].append(allocator, i);
            } else {
                try roots.append(allocator, i);
            }
        }
        if (roots.items.len == 0) return error.InvalidDominatorTree;

        const DfsFrame = struct { idx: usize, cursor: usize, pushed: bool };
        var stack: std.ArrayList(DfsFrame) = .empty;
        defer {
            while (stack.pop()) |fr| {
                if (fr.pushed) self.popBlock() catch {};
            }
            stack.deinit(allocator);
        }

        var visited: usize = 0;
        for (roots.items) |r_idx| {
            try stack.append(allocator, .{ .idx = r_idx, .cursor = 0, .pushed = false });
            while (stack.items.len > 0) {
                const top = &stack.items[stack.items.len - 1];
                const b_idx = top.idx;
                if (!top.pushed) {
                    const blk = blocks[b_idx];
                    try self.pushBlockLabeled(blk.block_id, null, blk.assumptions, config.rebuild_on_push);
                    top.pushed = true;
                    visited += 1;

                    // Root block uses configured mode; when `mode == .semi_naive_delta`,
                    // root saturates from epoch 0 while dominated child blocks evaluate O(delta)!
                    var eff_cfg = config;
                    if (blk.idom == null and config.mode == .semi_naive_delta) {
                        eff_cfg.mode = .full_rules;
                    }
                    const rep = try self.saturateBlock(rules, eff_cfg);

                    var proof_buf: ?[]u8 = null;
                    defer if (proof_buf) |pb| allocator.free(pb);
                    if (blk.proof_query) |pq| {
                        if (self.db.proof_forest != null and self.db.find(pq.lhs) == self.db.find(pq.rhs)) {
                            proof_buf = try self.exportBlockProofBytes(allocator, pq.lhs, pq.rhs);
                        }
                    }

                    try visitor_fn(visitor_ctx, self, rep, proof_buf);
                }

                const ch_list = children[b_idx].items;
                if (top.cursor < ch_list.len) {
                    const next_idx = ch_list[top.cursor];
                    top.cursor += 1;
                    try stack.append(allocator, .{ .idx = next_idx, .cursor = 0, .pushed = false });
                } else {
                    _ = stack.pop();
                    try self.popBlock();
                }
            }
        }

        if (visited != blocks.len) return error.InvalidDominatorTree;
        return visited;
    }
};

fn countLiveRows(db: *const Database) usize {
    var total: usize = 0;
    for (db.tables.items) |*tbl| total += tbl.live_rows;
    return total;
}

// ============================================================================
// Symmetric Support-Counted `DRed` Dominator-Tree Scoping (`ScopedDRedSession`)
// ============================================================================

/// Incremental base-fact delta applied inside a `ScopedDRedSession` CFG block.
pub const DRedBranchDelta = union(enum) {
    insert_base: struct {
        table: TableId,
        row: [rel.max_arity]Value = .{0} ** rel.max_arity,
        arity: u8,
    },
    retract_base: struct {
        table: TableId,
        key: [rel.max_arity]Value = .{0} ** rel.max_arity,
        n_keys: u8,
    },

    pub fn insertFact(table: TableId, row_slice: []const Value) DRedBranchDelta {
        var buf: [rel.max_arity]Value = .{0} ** rel.max_arity;
        std.debug.assert(row_slice.len <= rel.max_arity);
        @memcpy(buf[0..row_slice.len], row_slice);
        return .{ .insert_base = .{ .table = table, .row = buf, .arity = @intCast(row_slice.len) } };
    }

    pub fn retractFact(table: TableId, key_slice: []const Value) DRedBranchDelta {
        var buf: [rel.max_arity]Value = .{0} ** rel.max_arity;
        std.debug.assert(key_slice.len <= rel.max_arity);
        @memcpy(buf[0..key_slice.len], key_slice);
        return .{ .retract_base = .{ .table = table, .key = buf, .n_keys = @intCast(key_slice.len) } };
    }
};

const DRedUndoOp = union(enum) {
    /// Undo an inserted new base fact by retracting its key.
    retract_inserted: struct {
        table: TableId,
        key: [rel.max_arity]Value,
        n_keys: u8,
    },
    /// Undo a retracted (or overwritten) base fact by re-inserting its exact previous row!
    restore_row: struct {
        table: TableId,
        row: [rel.max_arity]Value,
        arity: u8,
    },
};

const DRedScopeFrame = struct {
    block_id: BlockId,
    undo_start: usize,
};

/// Live per-tuple support-counted `DRed` dominator-tree scoping over an already-saturated
/// `DRedMaintenance` session!
///
/// Pushing a CFG block applies incremental base-fact insertions/retractions and runs
/// `dred.run(max_iters)` in microseconds; popping the block applies the exact inverse base
/// deltas and runs `dred.run(max_iters)` to restore the exact parent closure & provenance
/// support counts without ever rebuilding the 100k-fact provenance table!
pub const ScopedDRedSession = struct {
    allocator: Allocator,
    dred: *DRedMaintenance,
    max_iters: usize = 64,
    frames: std.ArrayList(DRedScopeFrame) = .empty,
    undo_ops: std.ArrayList(DRedUndoOp) = .empty,

    pub fn init(allocator: Allocator, dred: *DRedMaintenance, max_iters: usize) ScopedDRedSession {
        return .{
            .allocator = allocator,
            .dred = dred,
            .max_iters = max_iters,
        };
    }

    pub fn deinit(self: *ScopedDRedSession) void {
        while (self.frames.items.len > 0) {
            _ = self.popBlock() catch {
                _ = self.frames.pop();
            };
        }
        self.frames.deinit(self.allocator);
        self.undo_ops.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn depth(self: *const ScopedDRedSession) usize {
        return self.frames.items.len;
    }

    pub noinline fn pushBlock(
        self: *ScopedDRedSession,
        block_id: BlockId,
        deltas: []const DRedBranchDelta,
    ) dred_mod.DRedError!dred_mod.DRedStats {
        const undo_start = self.undo_ops.items.len;
        try self.frames.ensureUnusedCapacity(self.allocator, 1);
        errdefer {
            // Roll back any recorded undo ops if an error occurred mid-push!
            _ = self.applyUndoDownTo(undo_start) catch {};
            self.undo_ops.shrinkRetainingCapacity(undo_start);
        }

        for (deltas) |d| {
            switch (d) {
                .insert_base => |ins| {
                    const base_tbl = &self.dred.core.base.items[ins.table.index()];
                    const nk = base_tbl.spec.n_keys;
                    // Check authoritative base table so base vs derived tuples in the same relation are tracked exactly!
                    if (base_tbl.lookupKey(ins.row[0..nk])) |existing_rid| {
                        var prev_row: [rel.max_arity]Value = .{0} ** rel.max_arity;
                        base_tbl.getRow(existing_rid, prev_row[0..ins.arity]);
                        const changed = try self.dred.updateFact(ins.table, ins.row[0..nk], ins.row[0..ins.arity]);
                        if (changed) {
                            try self.undo_ops.append(self.allocator, .{ .restore_row = .{
                                .table = ins.table,
                                .row = prev_row,
                                .arity = ins.arity,
                            } });
                        }
                    } else {
                        const changed = try self.dred.insertFact(ins.table, ins.row[0..ins.arity]);
                        if (changed) {
                            var key_buf: [rel.max_arity]Value = .{0} ** rel.max_arity;
                            @memcpy(key_buf[0..nk], ins.row[0..nk]);
                            try self.undo_ops.append(self.allocator, .{ .retract_inserted = .{
                                .table = ins.table,
                                .key = key_buf,
                                .n_keys = nk,
                            } });
                        }
                    }
                },
                .retract_base => |ret| {
                    const base_tbl = &self.dred.core.base.items[ret.table.index()];
                    const arity = base_tbl.spec.arity;
                    if (base_tbl.lookupKey(ret.key[0..ret.n_keys])) |existing_rid| {
                        var prev_row: [rel.max_arity]Value = .{0} ** rel.max_arity;
                        base_tbl.getRow(existing_rid, prev_row[0..arity]);
                        const changed = try self.dred.retractFact(ret.table, ret.key[0..ret.n_keys]);
                        if (changed) {
                            try self.undo_ops.append(self.allocator, .{ .restore_row = .{
                                .table = ret.table,
                                .row = prev_row,
                                .arity = arity,
                            } });
                        }
                    }
                },
            }
        }

        const stats = try self.dred.run(self.max_iters);
        self.frames.appendAssumeCapacity(.{ .block_id = block_id, .undo_start = undo_start });
        return stats;
    }

    pub noinline fn popBlock(self: *ScopedDRedSession) (dred_mod.DRedError || error{EmptyScopeStack})!dred_mod.DRedStats {
        if (self.frames.items.len == 0) return error.EmptyScopeStack;
        const top = self.frames.items[self.frames.items.len - 1];
        const stats = try self.applyUndoDownTo(top.undo_start);
        self.undo_ops.shrinkRetainingCapacity(top.undo_start);
        _ = self.frames.pop();
        return stats;
    }

    fn applyUndoDownTo(self: *ScopedDRedSession, target_len: usize) dred_mod.DRedError!dred_mod.DRedStats {
        var i = self.undo_ops.items.len;
        while (i > target_len) {
            i -= 1;
            switch (self.undo_ops.items[i]) {
                .retract_inserted => |ri| {
                    _ = try self.dred.retractFact(ri.table, ri.key[0..ri.n_keys]);
                },
                .restore_row => |rr| {
                    const base_tbl = &self.dred.core.base.items[rr.table.index()];
                    const nk = base_tbl.spec.n_keys;
                    if (base_tbl.lookupKey(rr.row[0..nk]) != null) {
                        _ = try self.dred.updateFact(rr.table, rr.row[0..nk], rr.row[0..rr.arity]);
                    } else {
                        _ = try self.dred.insertFact(rr.table, rr.row[0..rr.arity]);
                    }
                },
            }
        }
        return self.dred.run(self.max_iters);
    }
};
