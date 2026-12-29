//! G22 (`v1.6.0`): Cross-Boundary Bidirectional Term-Graph <-> Relational `Database`
//! Bridge & Transactional Hybrid Saturation Engine.
//!
//! Enables compiler backends (`Axiom`, `Forge`, `Elen`, `lemma`) to run fast native
//! E-Machine / AC / Slotted rewriting AND Worst-Case Optimal Free-Join Datalog +
//! semilattice / `DRed` analyses in one coherent transactional loop — with:
//!   - Incremental forward sync (`EGraph` -> `Database` term tables + `Analysis` tables)
//!   - Bidirectional reverse sync (`Database` derived unions & semilattice facts -> `EGraph`)
//!   - Cross-boundary congruence-compressed `EGPRF02` proof export verified by the
//!     standalone zero-trust `ProofVerifier` (`src/proof_verifier.zig`)
//!   - Atomic O(delta) `checkpoint()` / `commitCheckpoint()` / `rollback()` spanning
//!     BOTH engines simultaneously without cloning either graph!
//!   - First-class `AcHybridBridge` (`AcEGraph` <-> `Database`) and
//!     `SlottedHybridBridge` (`SlottedEGraph` <-> `Database`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang_mod = @import("language.zig");
const analysis_mod = @import("analysis.zig");
const egraph_mod = @import("egraph.zig");
const pattern_mod = @import("pattern.zig");
const runner_mod = @import("runner.zig");
const rel = @import("relational.zig");
const free_join = @import("free_join.zig");
const dred_mod = @import("relational_dred.zig");
const proof_cert = @import("proof_cert.zig");
const ac_mod = @import("ac.zig");
const slotted_mod = @import("slotted.zig");
const slotted_rel = @import("slotted_relational.zig");
const parallel_mod = @import("parallel.zig");

const unmapped_rel: u32 = std.math.maxInt(u32);

pub const ForwardSyncStats = struct {
    classes_synced: usize = 0,
    nodes_projected: usize = 0,
    analysis_rows: usize = 0,
    unions_forwarded: usize = 0,
    full_scan: bool = false,
};

pub const ReverseSyncStats = struct {
    unions_imported: usize = 0,
    rebuild_merges: usize = 0,
    analysis_updates: usize = 0,
};

pub const HybridSatConfig = struct {
    max_rounds: usize = 8,
    egraph_config: runner_mod.RunnerConfig = .{ .iter_limit = 8, .semi_naive = true },
    batch_config: free_join.AdaptiveBatchConfig = .{ .max_iters = 8 },
    pool: ?*parallel_mod.ParallelPool = null,
};

pub const HybridSatReport = struct {
    rounds: usize = 0,
    saturated: bool = false,
    egraph_applied: usize = 0,
    rel_matches: usize = 0,
    nodes_projected: usize = 0,
    unions_forwarded: usize = 0,
    unions_imported: usize = 0,
};

/// Bidirectional transactional bridge coupling a generic `EGraph(Language, Analysis)`
/// with a columnar `relational.Database` (supporting semilattice merges, adaptive
/// multi-query Free-Join batches, `DRedMaintenance`, `EGPRF02` proofs, and atomic
/// O(delta) `checkpoint()` / `rollback()`).
pub fn HybridEngine(comptime Language: type, comptime Analysis: type) type {
    return struct {
        const Self = @This();
        pub const EG = egraph_mod.EGraph(Language, Analysis);

        pub const CheckpointToken = struct {
            depth: usize,
        };

        const CheckpointFrame = struct {
            eg_tok: EG.CheckpointToken,
            db_tok: rel.Database.CheckpointToken,
            eg_to_rel_len: usize,
            added_rel_len: usize,
            added_op_keys_len: usize,
            last_eg_version: u64,
        };

        const OpTableMeta = struct {
            table: rel.TableId,
            op: u16,
            arity: u8,
            has_payload: bool,
        };

        allocator: Allocator,
        egraph: EG,
        db: rel.Database,
        /// Maps `(op_tag, arity)` -> projected relational `TableId` + metadata.
        op_tables: std.AutoHashMapUnmanaged(u64, OpTableMeta) = .empty,
        added_op_keys: std.ArrayList(u64) = .empty,
        /// Maps `EGraph` `Id.index()` -> `Database` equivalence-sort `Value` (`unmapped_rel` if absent).
        eg_to_rel: std.ArrayList(u32) = .empty,
        /// Maps `Database` equivalence-sort `Value` -> originating `EGraph` `Id`.
        rel_to_eg: std.AutoHashMapUnmanaged(u32, Id) = .empty,
        /// Ordered log of added `rel_id`s for O(delta) checkpoint rollback.
        added_rel_ids: std.ArrayList(u32) = .empty,
        /// Undo stack for coordinated atomic checkpoints.
        cp_stack: std.ArrayList(CheckpointFrame) = .empty,
        /// Cached E-Graph class-node count / rebuild epoch to avoid redundant full scans.
        synced_once: bool = false,
        last_eg_version: u64 = 0,
        proofs_active: bool = false,

        pub fn init(allocator: Allocator) Self {
            return initWithAnalysis(allocator, .{});
        }

        pub fn initWithAnalysis(allocator: Allocator, analysis_state: Analysis) Self {
            return .{
                .allocator = allocator,
                .egraph = EG.initWithAnalysis(allocator, analysis_state),
                .db = rel.Database.init(allocator),
            };
        }

        pub fn deinit(self: *Self) void {
            self.cp_stack.deinit(self.allocator);
            self.added_rel_ids.deinit(self.allocator);
            self.rel_to_eg.deinit(self.allocator);
            self.eg_to_rel.deinit(self.allocator);
            self.added_op_keys.deinit(self.allocator);
            self.op_tables.deinit(self.allocator);
            self.db.deinit();
            self.egraph.deinit();
            self.* = undefined;
        }

        inline fn makeOpKey(op_tag: u32, arity: u8) u64 {
            return (@as(u64, op_tag) << 8) | @as(u64, arity);
        }

        /// Enables proof tracking across BOTH the `EGraph` explanation forest AND the
        /// `Database` `RelProofForest`, registering all existing & future projected term tables.
        pub fn enableProofs(self: *Self) Allocator.Error!void {
            try self.egraph.enableExplanations();
            try self.db.enableProofs();
            var it = self.op_tables.valueIterator();
            while (it.next()) |meta| {
                try self.registerMetaWithProofs(meta.*);
            }
            self.proofs_active = true;
        }

        fn registerMetaWithProofs(self: *Self, meta: OpTableMeta) Allocator.Error!void {
            if (!self.db.proofsEnabled()) return;
            if (meta.has_payload) {
                // Schema: (payload, class_rel_id)
                try self.db.registerProofTermTable(.{
                    .table = meta.table,
                    .op = meta.op,
                    .output_col = 1,
                    .payload_col = 0,
                    .child_col_mask = 0,
                });
            } else {
                // Schema: (child_0, ..., child_{arity-1}, class_rel_id)
                const child_mask: u16 = if (meta.arity == 0) 0 else (@as(u16, 1) << @as(u4, @intCast(meta.arity))) - 1;
                try self.db.registerProofTermTable(.{
                    .table = meta.table,
                    .op = meta.op,
                    .output_col = meta.arity,
                    .payload_col = null,
                    .child_col_mask = child_mask,
                });
            }
        }

        /// Returns the projected relational `TableId` for `(op_tag, arity)`, if created.
        pub fn tableForOp(self: *const Self, op_tag: u32, arity: u8) ?rel.TableId {
            if (self.op_tables.get(makeOpKey(op_tag, arity))) |m| return m.table;
            return null;
        }

        /// Ensures a projected relational table exists for `(op_tag, arity)`.
        /// For 0-arity leaves, schema is `(payload, class_rel_id)` (`n_keys = 1`, `eq_sort_mask = 0b10`).
        /// For `arity >= 1`, schema is `(c_0, ..., c_{arity-1}, class_rel_id)` (`n_keys = arity`, all eq-sorts).
        pub fn ensureOpTable(self: *Self, op_tag: u32, arity: u8) Allocator.Error!rel.TableId {
            const key = makeOpKey(op_tag, arity);
            if (self.op_tables.get(key)) |existing| return existing.table;

            const has_payload = (arity == 0);
            const total_arity: u8 = if (has_payload) 2 else arity + 1;
            const n_keys: u8 = if (has_payload) 1 else arity;
            const eq_mask: u16 = if (has_payload)
                0b10
            else
                (@as(u16, 1) << @as(u4, @intCast(total_arity))) - 1;

            const tid = try self.db.addTable(.{
                .name = "hybrid_enode",
                .arity = total_arity,
                .n_keys = n_keys,
                .eq_sort_mask = eq_mask,
                .merge = .union_val,
            });
            const meta = OpTableMeta{
                .table = tid,
                .op = @intCast(op_tag),
                .arity = arity,
                .has_payload = has_payload,
            };
            try self.op_tables.put(self.allocator, key, meta);
            errdefer _ = self.op_tables.remove(key);
            try self.added_op_keys.append(self.allocator, key);
            errdefer _ = self.added_op_keys.pop();
            if (self.proofs_active or self.db.proofsEnabled()) {
                try self.registerMetaWithProofs(meta);
            }
            return tid;
        }

        /// Returns the `Database` equivalence-sort `Value` mapped to `eg_id`, creating one if needed.
        pub fn ensureRelId(self: *Self, eg_id: Id) Allocator.Error!rel.Value {
            const idx = eg_id.index();
            if (idx < self.eg_to_rel.items.len) {
                const existing = self.eg_to_rel.items[idx];
                if (existing != unmapped_rel) return existing;
            } else {
                const old_len = self.eg_to_rel.items.len;
                try self.eg_to_rel.resize(self.allocator, idx + 1);
                @memset(self.eg_to_rel.items[old_len..], unmapped_rel);
            }
            const rid = try self.db.makeId();
            try self.rel_to_eg.put(self.allocator, rid, eg_id);
            errdefer _ = self.rel_to_eg.remove(rid);
            try self.added_rel_ids.append(self.allocator, rid);
            self.eg_to_rel.items[idx] = rid;
            return rid;
        }

        /// Looks up the current canonical `Database` equivalence ID for an `EGraph` `Id`, if synced.
        pub fn relIdFor(self: *const Self, eg_id: Id) ?rel.Value {
            const root = self.egraph.find(eg_id);
            if (root.index() < self.eg_to_rel.items.len) {
                const r = self.eg_to_rel.items[root.index()];
                if (r != unmapped_rel) return self.db.find(r);
            }
            if (eg_id.index() < self.eg_to_rel.items.len) {
                const r = self.eg_to_rel.items[eg_id.index()];
                if (r != unmapped_rel) return self.db.find(r);
            }
            return null;
        }

        /// Projects live canonical e-nodes & E-Graph merges from `self.egraph` into `self.db`,
        /// running `self.db.rebuild()` so relational congruence is immediately up to date.
        pub fn syncEGraphToDb(self: *Self) Allocator.Error!ForwardSyncStats {
            return self.syncEGraphToDbWithAnalysis(null, {}, struct {
                fn noop(_: void, _: rel.Value, _: *const Analysis.Data, _: *rel.Database, _: rel.TableId) Allocator.Error!bool {
                    return false;
                }
            }.noop);
        }

        /// Projects live canonical e-nodes, E-Graph merges, AND optional `Analysis.Data`
        /// lattice rows (via `projectAnalysis`) into `self.db`.
        pub fn syncEGraphToDbWithAnalysis(
            self: *Self,
            analysis_table: ?rel.TableId,
            ctx: anytype,
            comptime projectAnalysis: fn (@TypeOf(ctx), rel.Value, *const Analysis.Data, *rel.Database, rel.TableId) Allocator.Error!bool,
        ) Allocator.Error!ForwardSyncStats {
            _ = try self.egraph.rebuild();
            var stats = ForwardSyncStats{ .full_scan = !self.synced_once };
            const encode = proof_cert.encodeGenericLanguage(Language);

            // 1. Forward any E-Graph class merges among previously mapped IDs into `self.db`!
            for (self.eg_to_rel.items, 0..) |rid, raw_idx| {
                if (rid == unmapped_rel) continue;
                const orig_id = Id.fromIndex(raw_idx);
                const root_id = self.egraph.find(orig_id);
                if (root_id != orig_id) {
                    const root_rid = try self.ensureRelId(root_id);
                    if (self.db.find(rid) != self.db.find(root_rid)) {
                        const merged = if (self.db.proofsEnabled())
                            try self.db.unionWithRule(rid, root_rid, "egraph-sync")
                        else
                            try self.db.union_(rid, root_rid);
                        if (merged) stats.unions_forwarded += 1;
                    }
                }
            }

            // 2. Project live canonical e-nodes & optional Analysis rows into `self.db`.
            var row_buf: [rel.max_arity]rel.Value = undefined;
            for (self.egraph.classIds(), self.egraph.classValues()) |cid, eclass| {
                const cid_rel = try self.ensureRelId(cid);
                stats.classes_synced += 1;

                if (analysis_table) |atbl| {
                    const data = self.egraph.classData(cid);
                    if (try projectAnalysis(ctx, self.db.find(cid_rel), data, &self.db, atbl)) {
                        stats.analysis_rows += 1;
                    }
                }

                for (eclass.nodes.items) |*node| {
                    const enc = encode(node);
                    const ch = node.children();
                    const arity: u8 = @intCast(ch.len);
                    std.debug.assert(arity + 1 <= rel.max_arity);

                    const tid = try self.ensureOpTable(enc.op, arity);
                    if (arity == 0) {
                        const pay: u32 = @truncate(@as(u64, @bitCast(enc.payload)));
                        row_buf[0] = pay;
                        row_buf[1] = cid_rel;
                        if (try self.db.insert(tid, row_buf[0..2])) {
                            stats.nodes_projected += 1;
                        }
                    } else {
                        for (ch, 0..) |c, ci| {
                            row_buf[ci] = try self.ensureRelId(self.egraph.find(c));
                        }
                        row_buf[arity] = cid_rel;
                        if (try self.db.insert(tid, row_buf[0 .. arity + 1])) {
                            stats.nodes_projected += 1;
                        }
                    }
                }
            }

            _ = try self.db.rebuild();
            self.synced_once = true;
            self.last_eg_version +|= 1;
            return stats;
        }

        /// Imports derived relational equivalences from `self.db` back into `self.egraph`
        /// (with proof justifications if enabled) and runs `self.egraph.rebuild()`.
        pub fn syncDbToEGraph(self: *Self) Allocator.Error!ReverseSyncStats {
            return self.syncDbToEGraphWithAnalysis(null, {}, struct {
                fn noop(_: void, _: *const rel.Database, _: rel.TableId, _: rel.Value, _: *Analysis.Data) Allocator.Error!bool {
                    return false;
                }
            }.noop);
        }

        /// Imports derived relational equivalences AND optional derived relational semilattice
        /// facts (via `applyAnalysis`) back into `self.egraph`.
        pub fn syncDbToEGraphWithAnalysis(
            self: *Self,
            analysis_table: ?rel.TableId,
            ctx: anytype,
            comptime applyAnalysis: fn (@TypeOf(ctx), *const rel.Database, rel.TableId, rel.Value, *Analysis.Data) Allocator.Error!bool,
        ) Allocator.Error!ReverseSyncStats {
            _ = try self.db.rebuild();
            var stats = ReverseSyncStats{};

            var rep_by_rel_root: std.AutoHashMapUnmanaged(u32, Id) = .empty;
            defer rep_by_rel_root.deinit(self.allocator);

            for (self.added_rel_ids.items) |rid| {
                const orig_eg = self.rel_to_eg.get(rid) orelse continue;
                const rel_root = self.db.find(rid);
                const eg_root = self.egraph.find(orig_eg);

                const gop = try rep_by_rel_root.getOrPut(self.allocator, rel_root);
                if (!gop.found_existing) {
                    gop.value_ptr.* = eg_root;
                } else {
                    const target_eg = self.egraph.find(gop.value_ptr.*);
                    if (target_eg != eg_root) {
                        const merged = try self.egraph.unionWithReason(target_eg, eg_root, "hybrid-rel");
                        if (merged) stats.unions_imported += 1;
                    }
                }
            }

            if (stats.unions_imported > 0) {
                stats.rebuild_merges = try self.egraph.rebuild();
            }

            if (analysis_table) |atbl| {
                for (self.egraph.classIds()) |cid| {
                    const rid = self.relIdFor(cid) orelse continue;
                    const data_mut = self.egraph.classDataMut(cid);
                    if (try applyAnalysis(ctx, &self.db, atbl, rid, data_mut)) {
                        stats.analysis_updates += 1;
                    }
                }
            }
            return stats;
        }

        /// Deterministic multi-threaded variant of `runHybridSaturation` executing
        /// work-stealing E-Machine search, parallel `rebuildWithPool`, and parallel
        /// adaptive multi-query Free-Join batches across `pool` (`1T == 4T == 8T`).
        pub fn runHybridSaturationParallel(
            self: *Self,
            eg_rewrites: []const pattern_mod.Rewrite(Language, Analysis),
            rel_rules: []const rel.RelationalRule,
            config: HybridSatConfig,
            pool: ?*parallel_mod.ParallelPool,
        ) Allocator.Error!HybridSatReport {
            var cfg = config;
            cfg.pool = pool;
            cfg.batch_config.pool = pool;
            const rep = try self.runHybridSaturation(eg_rewrites, rel_rules, cfg);
            _ = try self.egraph.rebuildWithPool(pool);
            return rep;
        }

        /// Runs an alternating hybrid saturation loop:
        ///   E-Machine `Runner` -> forward sync -> Adaptive Shared-Index Free-Join batch ->
        ///   reverse union sync -> repeat until both engines reach simultaneous fixpoint!
        pub fn runHybridSaturation(
            self: *Self,
            eg_rewrites: []const pattern_mod.Rewrite(Language, Analysis),
            rel_rules: []const rel.RelationalRule,
            config: HybridSatConfig,
        ) Allocator.Error!HybridSatReport {
            var report = HybridSatReport{};
            for (0..config.max_rounds) |round| {
                var round_changed = false;

                if (eg_rewrites.len > 0) {
                    var runner = runner_mod.Runner(Language, Analysis).init(config.egraph_config);
                    var run_rep = if (config.pool) |p|
                        try runner.runWithPool(&self.egraph, eg_rewrites, p)
                    else
                        try runner.run(&self.egraph, eg_rewrites);
                    defer run_rep.deinit(self.allocator);
                    report.egraph_applied += run_rep.total_applications;
                    if (run_rep.total_applications > 0) round_changed = true;
                }

                const fwd = try self.syncEGraphToDb();
                report.nodes_projected += fwd.nodes_projected;
                report.unions_forwarded += fwd.unions_forwarded;
                if (fwd.nodes_projected > 0 or fwd.unions_forwarded > 0) round_changed = true;

                if (rel_rules.len > 0) {
                    var bcfg = config.batch_config;
                    if (bcfg.pool == null) bcfg.pool = config.pool;
                    const prev_db_merges = self.db.uf.displaced.items.len;
                    var prev_rows: usize = 0;
                    for (self.db.tables.items) |*t| prev_rows += t.rowCount();

                    const bstats = try free_join.runRulesBatchAdaptive(&self.db, rel_rules, bcfg);
                    report.rel_matches += bstats.total_matches;

                    var after_rows: usize = 0;
                    for (self.db.tables.items) |*t| after_rows += t.rowCount();
                    if (after_rows != prev_rows or self.db.uf.displaced.items.len != prev_db_merges) round_changed = true;
                }

                const rev = try self.syncDbToEGraph();
                report.unions_imported += rev.unions_imported;
                if (rev.unions_imported > 0) round_changed = true;

                report.rounds = round + 1;
                if (!round_changed) {
                    report.saturated = true;
                    break;
                }
            }
            return report;
        }

        /// Exports a congruence-compressed `EGPRF02` proof certificate for two equivalent
        /// `EGraph` `Id`s from the synced relational proof forest, independently verifiable
        /// by `src/proof_verifier.zig`.
        pub fn exportProofCert(
            self: *const Self,
            allocator: Allocator,
            lhs: Id,
            rhs: Id,
        ) proof_cert.CertError!proof_cert.DagProofCert {
            const rl = self.relIdFor(lhs) orelse return error.NotEquivalent;
            const rr = self.relIdFor(rhs) orelse return error.NotEquivalent;
            // Use the un-canonicalized registered origin IDs so proof terms match the original expressions!
            const raw_l = if (lhs.index() < self.eg_to_rel.items.len and self.eg_to_rel.items[lhs.index()] != unmapped_rel)
                self.eg_to_rel.items[lhs.index()]
            else
                rl;
            const raw_r = if (rhs.index() < self.eg_to_rel.items.len and self.eg_to_rel.items[rhs.index()] != unmapped_rel)
                self.eg_to_rel.items[rhs.index()]
            else
                rr;
            return self.db.exportProofCert(allocator, raw_l, raw_r);
        }

        /// Pushes an atomic O(delta) checkpoint spanning BOTH `self.egraph` AND `self.db`!
        pub noinline fn checkpoint(self: *Self) Allocator.Error!CheckpointToken {
            const eg_tok = try self.egraph.checkpoint();
            errdefer self.egraph.rollback(eg_tok) catch {};
            const db_tok = try self.db.checkpoint();
            errdefer self.db.rollback(db_tok) catch {};

            try self.cp_stack.append(self.allocator, .{
                .eg_tok = eg_tok,
                .db_tok = db_tok,
                .eg_to_rel_len = self.eg_to_rel.items.len,
                .added_rel_len = self.added_rel_ids.items.len,
                .added_op_keys_len = self.added_op_keys.items.len,
                .last_eg_version = self.last_eg_version,
            });
            return .{ .depth = self.cp_stack.items.len };
        }

        pub inline fn checkpointDepth(self: *const Self) usize {
            return self.cp_stack.items.len;
        }

        /// Commits (keeps) all hybrid mutations since `token` across both engines.
        pub noinline fn commitCheckpoint(self: *Self, token: CheckpointToken) Allocator.Error!void {
            std.debug.assert(token.depth >= 1 and token.depth <= self.cp_stack.items.len);
            const target = self.cp_stack.items[token.depth - 1];
            try self.egraph.commitCheckpoint(target.eg_tok);
            try self.db.commitCheckpoint(target.db_tok);
            self.cp_stack.shrinkRetainingCapacity(token.depth - 1);
        }

        /// Atomically rolls back BOTH `self.egraph` AND `self.db` (plus bridge ID maps)
        /// in O(delta) time without cloning either graph!
        pub noinline fn rollback(self: *Self, token: CheckpointToken) Allocator.Error!void {
            std.debug.assert(token.depth >= 1 and token.depth <= self.cp_stack.items.len);
            const frame = self.cp_stack.items[token.depth - 1];

            try self.egraph.rollback(frame.eg_tok);
            try self.db.rollback(frame.db_tok);

            while (self.added_rel_ids.items.len > frame.added_rel_len) {
                const rid = self.added_rel_ids.pop().?;
                if (self.rel_to_eg.fetchRemove(rid)) |kv| {
                    const idx = kv.value.index();
                    if (idx < self.eg_to_rel.items.len) {
                        self.eg_to_rel.items[idx] = unmapped_rel;
                    }
                }
            }
            if (self.eg_to_rel.items.len > frame.eg_to_rel_len) {
                self.eg_to_rel.shrinkRetainingCapacity(frame.eg_to_rel_len);
            }
            while (self.added_op_keys.items.len > frame.added_op_keys_len) {
                const k = self.added_op_keys.pop().?;
                _ = self.op_tables.remove(k);
            }
            self.last_eg_version = frame.last_eg_version;
            self.cp_stack.shrinkRetainingCapacity(token.depth - 1);
        }
    };
}

/// Bidirectional transactional bridge coupling an `AcEGraph` (canonical flat n-ary AC
/// equivalence classes) with a columnar `relational.Database`, supporting forward sync,
/// reverse union import, and atomic O(delta) `checkpoint()` / `rollback()`.
pub const AcHybridBridge = struct {
    pub const CheckpointToken = struct { depth: usize };

    const Frame = struct {
        ac_tok: ac_mod.AcEGraph.CheckpointToken,
        db_tok: rel.Database.CheckpointToken,
        ac_to_rel_len: usize,
        added_rel_len: usize,
    };

    allocator: Allocator,
    ac: ac_mod.AcEGraph,
    db: rel.Database,
    /// `(class_rel_id, op, payload_lo, arity)` — n-ary AC nodes projected into `db`.
    t_ac_node: rel.TableId,
    /// `(parent_rel_id, child_pos, child_rel_id)` — children of each projected AC node.
    t_ac_child: rel.TableId,
    ac_to_rel: std.ArrayList(u32) = .empty,
    rel_to_ac: std.AutoHashMapUnmanaged(u32, Id) = .empty,
    added_rel_ids: std.ArrayList(u32) = .empty,
    cp_stack: std.ArrayList(Frame) = .empty,

    pub fn init(allocator: Allocator) Allocator.Error!AcHybridBridge {
        var db = rel.Database.init(allocator);
        errdefer db.deinit();
        const t_node = try db.addTable(.{
            .name = "AcNode",
            .arity = 4,
            .n_keys = 4,
            .eq_sort_mask = 0b0001,
        });
        const t_child = try db.addTable(.{
            .name = "AcChild",
            .arity = 3,
            .n_keys = 3,
            .eq_sort_mask = 0b101,
        });
        return .{
            .allocator = allocator,
            .ac = ac_mod.AcEGraph.init(allocator),
            .db = db,
            .t_ac_node = t_node,
            .t_ac_child = t_child,
        };
    }

    pub fn deinit(self: *AcHybridBridge) void {
        self.cp_stack.deinit(self.allocator);
        self.added_rel_ids.deinit(self.allocator);
        self.rel_to_ac.deinit(self.allocator);
        self.ac_to_rel.deinit(self.allocator);
        self.db.deinit();
        self.ac.deinit();
        self.* = undefined;
    }

    pub fn ensureRelId(self: *AcHybridBridge, ac_id: Id) Allocator.Error!rel.Value {
        const idx = ac_id.index();
        if (idx < self.ac_to_rel.items.len) {
            const ex = self.ac_to_rel.items[idx];
            if (ex != unmapped_rel) return ex;
        } else {
            const old = self.ac_to_rel.items.len;
            try self.ac_to_rel.resize(self.allocator, idx + 1);
            @memset(self.ac_to_rel.items[old..], unmapped_rel);
        }
        const rid = try self.db.makeId();
        try self.rel_to_ac.put(self.allocator, rid, ac_id);
        errdefer _ = self.rel_to_ac.remove(rid);
        try self.added_rel_ids.append(self.allocator, rid);
        self.ac_to_rel.items[idx] = rid;
        return rid;
    }

    pub fn syncAcToDb(self: *AcHybridBridge) ac_mod.AcError!ForwardSyncStats {
        _ = try self.ac.rebuild();
        var stats = ForwardSyncStats{ .full_scan = true };

        for (self.ac_to_rel.items, 0..) |rid, raw_idx| {
            if (rid == unmapped_rel) continue;
            const orig = Id.fromIndex(raw_idx);
            const root = self.ac.find(orig);
            if (root != orig) {
                const root_rid = try self.ensureRelId(root);
                if (try self.db.union_(rid, root_rid)) stats.unions_forwarded += 1;
            }
        }

        for (self.ac.classes.items, 0..) |*cls, ci| {
            if (!cls.alive) continue;
            const cid = Id.fromIndex(ci);
            const cid_rel = try self.ensureRelId(cid);
            stats.classes_synced += 1;
            for (cls.nodes.items) |nidx| {
                const sn = self.ac.nodes.items[nidx];
                if (!sn.alive) continue;
                const pay_lo: u32 = @truncate(@as(u64, @bitCast(sn.node.payload)));
                if (try self.db.insert(self.t_ac_node, &.{ cid_rel, sn.node.op, pay_lo, sn.node.child_len })) {
                    stats.nodes_projected += 1;
                }
                const ch = self.ac.child_pool.items[sn.node.child_start .. sn.node.child_start + sn.node.child_len];
                for (ch, 0..) |c, pos| {
                    const ch_rel = try self.ensureRelId(self.ac.find(c));
                    _ = try self.db.insert(self.t_ac_child, &.{ cid_rel, @intCast(pos), ch_rel });
                }
            }
        }
        _ = try self.db.rebuild();
        return stats;
    }

    pub fn syncDbToAc(self: *AcHybridBridge) ac_mod.AcError!ReverseSyncStats {
        _ = try self.db.rebuild();
        var stats = ReverseSyncStats{};
        var rep_map: std.AutoHashMapUnmanaged(u32, Id) = .empty;
        defer rep_map.deinit(self.allocator);

        for (self.added_rel_ids.items) |rid| {
            const orig = self.rel_to_ac.get(rid) orelse continue;
            const rroot = self.db.find(rid);
            const aroot = self.ac.find(orig);
            const gop = try rep_map.getOrPut(self.allocator, rroot);
            if (!gop.found_existing) {
                gop.value_ptr.* = aroot;
            } else {
                const tgt = self.ac.find(gop.value_ptr.*);
                if (tgt != aroot) {
                    if (try self.ac.union_(tgt, aroot)) stats.unions_imported += 1;
                }
            }
        }
        if (stats.unions_imported > 0) {
            stats.rebuild_merges = try self.ac.rebuild();
        }
        return stats;
    }

    pub noinline fn checkpoint(self: *AcHybridBridge) Allocator.Error!CheckpointToken {
        const ac_tok = try self.ac.checkpoint();
        errdefer self.ac.rollback(ac_tok) catch {};
        const db_tok = try self.db.checkpoint();
        errdefer self.db.rollback(db_tok) catch {};
        try self.cp_stack.append(self.allocator, .{
            .ac_tok = ac_tok,
            .db_tok = db_tok,
            .ac_to_rel_len = self.ac_to_rel.items.len,
            .added_rel_len = self.added_rel_ids.items.len,
        });
        return .{ .depth = self.cp_stack.items.len };
    }

    pub noinline fn commitCheckpoint(self: *AcHybridBridge, token: CheckpointToken) Allocator.Error!void {
        const f = self.cp_stack.items[token.depth - 1];
        try self.ac.commitCheckpoint(f.ac_tok);
        try self.db.commitCheckpoint(f.db_tok);
        self.cp_stack.shrinkRetainingCapacity(token.depth - 1);
    }

    pub noinline fn rollback(self: *AcHybridBridge, token: CheckpointToken) Allocator.Error!void {
        const f = self.cp_stack.items[token.depth - 1];
        try self.ac.rollback(f.ac_tok);
        try self.db.rollback(f.db_tok);
        while (self.added_rel_ids.items.len > f.added_rel_len) {
            const rid = self.added_rel_ids.pop().?;
            if (self.rel_to_ac.fetchRemove(rid)) |kv| {
                const idx = kv.value.index();
                if (idx < self.ac_to_rel.items.len) self.ac_to_rel.items[idx] = unmapped_rel;
            }
        }
        if (self.ac_to_rel.items.len > f.ac_to_rel_len) {
            self.ac_to_rel.shrinkRetainingCapacity(f.ac_to_rel_len);
        }
        self.cp_stack.shrinkRetainingCapacity(token.depth - 1);
    }
};

/// Bidirectional transactional bridge coupling a `SlottedEGraph` with a `relational.Database`,
/// combining incremental `SlottedRelationalView` projection, reverse equivalence import via a
/// `SlottedEquiv(cid_a, cid_b)` relation (merging classes with matching public slot arity),
/// and atomic O(delta) `checkpoint()` / `rollback()` spanning both engines!
pub const SlottedHybridBridge = struct {
    pub const CheckpointToken = struct { depth: usize };

    const Frame = struct {
        sl_tok: slotted_mod.SlottedEGraph.CheckpointToken,
        db_tok: rel.Database.CheckpointToken,
    };

    allocator: Allocator,
    slotted: slotted_mod.SlottedEGraph,
    db: rel.Database,
    view: slotted_rel.SlottedRelationalView,
    /// Relational equivalence table `(cid_a, cid_b)` populated by Datalog rules to drive reverse merges!
    t_equiv: rel.TableId,
    cp_stack: std.ArrayList(Frame) = .empty,

    /// Heap-allocates internal `Database` pointer stability? No — caller calls `initInPlace`
    /// or `init` returning `*SlottedHybridBridge` so `view.db` always points stably to `&self.db`!
    pub fn create(allocator: Allocator) Allocator.Error!*SlottedHybridBridge {
        const ptr = try allocator.create(SlottedHybridBridge);
        errdefer allocator.destroy(ptr);
        ptr.* = .{
            .allocator = allocator,
            .slotted = slotted_mod.SlottedEGraph.init(allocator),
            .db = rel.Database.init(allocator),
            .view = undefined,
            .t_equiv = undefined,
        };
        errdefer ptr.slotted.deinit();
        errdefer ptr.db.deinit();
        ptr.view = try slotted_rel.SlottedRelationalView.init(&ptr.db);
        errdefer ptr.view.deinit();
        ptr.t_equiv = try ptr.db.addTable(.{
            .name = "SlottedEquiv",
            .arity = 2,
            .n_keys = 2,
        });
        return ptr;
    }

    pub fn destroy(self: *SlottedHybridBridge) void {
        const a = self.allocator;
        self.cp_stack.deinit(a);
        self.view.deinit();
        self.db.deinit();
        self.slotted.deinit();
        a.destroy(self);
    }

    pub fn syncSlottedToDb(self: *SlottedHybridBridge) slotted_rel.BridgeError!slotted_rel.ProjectionStats {
        return self.view.refresh(&self.slotted);
    }

    pub fn syncSlottedToDbWithDRed(self: *SlottedHybridBridge, dred: *dred_mod.DRedMaintenance) slotted_rel.BridgeError!slotted_rel.ProjectionStats {
        return self.view.refreshWithDRed(&self.slotted, dred);
    }

    /// Imports every `(cid_a, cid_b)` pair derived in `self.t_equiv` back into `self.slotted`
    /// using identity slot alignment on matching public slots, then calls `self.slotted.rebuild()`.
    pub fn syncDbToSlotted(self: *SlottedHybridBridge) Allocator.Error!ReverseSyncStats {
        var stats = ReverseSyncStats{};
        const tbl = self.db.getTable(self.t_equiv);
        var ri: u32 = 0;
        while (ri < tbl.num_rows) : (ri += 1) {
            if (!tbl.isAlive(ri)) continue;
            const ca: usize = tbl.cols[0].items[ri];
            const cb: usize = tbl.cols[1].items[ri];
            if (ca >= self.slotted.classes.items.len or cb >= self.slotted.classes.items.len) continue;
            const ra = self.slotted.canonicalClassId(Id.fromIndex(ca));
            const rb = self.slotted.canonicalClassId(Id.fromIndex(cb));
            if (!ra.isValid() or !rb.isValid() or ra == rb) continue;
            const cls_a = &self.slotted.classes.items[ra.index()];
            const cls_b = &self.slotted.classes.items[rb.index()];
            if (!cls_a.alive or !cls_b.alive) continue;
            if (cls_a.public_slots.len != cls_b.public_slots.len) continue;

            var sm_a = try slotted_mod.SlotMap.identity(self.allocator, cls_a.public_slots);
            defer sm_a.deinit(self.allocator);
            const app_a = slotted_mod.AppliedId{ .id = ra, .slots = sm_a };
            // Align `cls_b`'s public slots positionally onto `cls_a`'s public slots.
            var pairs = try self.allocator.alloc(slotted_mod.SlotPair, cls_b.public_slots.len);
            defer self.allocator.free(pairs);
            for (cls_b.public_slots, cls_a.public_slots, 0..) |sb, sa, pi| {
                pairs[pi] = .{ .key = sb, .val = sa };
            }
            var sm = try slotted_mod.SlotMap.fromPairs(self.allocator, pairs);
            defer sm.deinit(self.allocator);
            const app_b = slotted_mod.AppliedId{ .id = rb, .slots = sm };
            if (try self.slotted.unionApplied(app_a, app_b)) {
                stats.unions_imported += 1;
            }
        }
        if (stats.unions_imported > 0) {
            stats.rebuild_merges = try self.slotted.rebuild();
        }
        return stats;
    }

    pub noinline fn checkpoint(self: *SlottedHybridBridge) Allocator.Error!CheckpointToken {
        const sl_tok = try self.slotted.checkpoint();
        errdefer self.slotted.rollback(sl_tok) catch {};
        const db_tok = try self.db.checkpoint();
        errdefer self.db.rollback(db_tok) catch {};
        try self.cp_stack.append(self.allocator, .{ .sl_tok = sl_tok, .db_tok = db_tok });
        return .{ .depth = self.cp_stack.items.len };
    }

    pub noinline fn commitCheckpoint(self: *SlottedHybridBridge, token: CheckpointToken) Allocator.Error!void {
        const f = self.cp_stack.items[token.depth - 1];
        try self.slotted.commitCheckpoint(f.sl_tok);
        try self.db.commitCheckpoint(f.db_tok);
        self.cp_stack.shrinkRetainingCapacity(token.depth - 1);
    }

    pub noinline fn rollback(self: *SlottedHybridBridge, token: CheckpointToken) Allocator.Error!void {
        const f = self.cp_stack.items[token.depth - 1];
        try self.slotted.rollback(f.sl_tok);
        try self.db.rollback(f.db_tok);
        // Force view to re-sync cleanly from the rolled-back slotted state.
        self.view.valid = false;
        self.view.tracker.reset();
        self.cp_stack.shrinkRetainingCapacity(token.depth - 1);
    }
};
