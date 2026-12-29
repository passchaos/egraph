//! G26 (`v2.0.0`) Verification Suite:
//!   - Pillar 1: Hybrid Treewidth-Decomposition + Local ILP Branch-and-Cut Exact Extractor
//!     (`src/extract_hybrid.zig`, wired into `extractExactAuto`) + brute-force oracle & exhaustive OOM
//!   - Pillar 2: CFG Dominator-Tree Scoped Relational `ScopedDatabase` + `ScopedDRedSession` +
//!     `EGPRF02` Zero-Trust Proof Export (`src/scoped_db.zig`) + exhaustive OOM
//!   - Pillar 3: Parallel Merkle-Chunked SHA-256 `EGRPH03` Persistence + `ReadOnlyView` +
//!     tamper detection + `1T == 4T == 8T` bit-exact determinism + exhaustive OOM

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const root = @import("root.zig");
const Id = root.Id;
const NoAnalysis = root.NoAnalysis;
const EGraph = root.EGraph;
const DynNode = root.dsl.DynNode;
const ParallelPool = root.parallel.ParallelPool;
const hybrid_ext = root.extract_hybrid;
const auto_mod = root.extract_auto;
const branch_cut = root.extract_branch_cut;
const extract_mod = root.extract;
const rel = root.relational;
const scoped_db_mod = root.scoped_db;
const snap = root.snapshot;
const ro_mod = root.readonly_view;
const pv = root.proof_verifier;

const TableCostFn = struct {
    pub const Cost = f64;
    costs: []const f64,
    pub fn nodeCost(self: *const TableCostFn, node: *const DynNode) f64 {
        return if (node.op < self.costs.len) self.costs[node.op] else 1.0;
    }
};

fn addDyn(eg: *EGraph(DynNode, NoAnalysis), op: u16, payload: i64, ch: []const Id) !Id {
    var n = DynNode{ .op = op, .payload = payload, .arity = @intCast(ch.len) };
    for (ch, 0..) |c, i| n.children_buf[i] = c;
    return eg.add(n);
}

/// Independent brute-force acyclic DAG enumerator oracle over a small E-Graph!
fn bruteForceOptimalDagCost(
    allocator: Allocator,
    eg: *const EGraph(DynNode, NoAnalysis),
    cf: *const TableCostFn,
    roots: []const Id,
) !f64 {
    var id_to_idx: std.AutoHashMapUnmanaged(Id, usize) = .empty;
    defer id_to_idx.deinit(allocator);
    var classes: std.ArrayList(Id) = .empty;
    defer classes.deinit(allocator);

    for (roots) |r| {
        const cr = eg.find(r);
        if (!id_to_idx.contains(cr)) {
            try id_to_idx.put(allocator, cr, classes.items.len);
            try classes.append(allocator, cr);
        }
    }
    var h: usize = 0;
    while (h < classes.items.len) : (h += 1) {
        const cls = eg.getClass(classes.items[h]);
        for (cls.nodes.items) |*nd| {
            for (nd.children()) |ch| {
                const cc = eg.find(ch);
                if (!id_to_idx.contains(cc)) {
                    try id_to_idx.put(allocator, cc, classes.items.len);
                    try classes.append(allocator, cc);
                }
            }
        }
    }
    const n = classes.items.len;
    const choice = try allocator.alloc(?usize, n);
    defer allocator.free(choice);
    @memset(choice, null);
    const state = try allocator.alloc(u8, n);
    defer allocator.free(state);

    var best: f64 = std.math.inf(f64);

    const Solver = struct {
        eg: *const EGraph(DynNode, NoAnalysis),
        cf: *const TableCostFn,
        classes: []const Id,
        id_to_idx: *const std.AutoHashMapUnmanaged(Id, usize),
        choice: []?usize,
        state: []u8,
        best: *f64,

        fn hasCycle(self: *@This(), u: usize) bool {
            self.state[u] = 1;
            const ni = self.choice[u].?;
            const nd = &self.eg.getClass(self.classes[u]).nodes.items[ni];
            for (nd.children()) |ch| {
                const v = self.id_to_idx.get(self.eg.find(ch)).?;
                if (self.state[v] == 1) return true;
                if (self.state[v] == 0 and self.choice[v] != null) {
                    if (self.hasCycle(v)) return true;
                }
            }
            self.state[u] = 2;
            return false;
        }

        fn dfs(self: *@This(), cur_cost: f64, pending: []const usize, allocator_: Allocator) anyerror!void {
            if (cur_cost >= self.best.*) return;
            // Find first undecided class in pending
            var next_u: ?usize = null;
            for (pending) |u| {
                if (self.choice[u] == null) {
                    next_u = u;
                    break;
                }
            }
            if (next_u == null) {
                @memset(self.state, 0);
                for (0..self.classes.len) |u| {
                    if (self.choice[u] != null and self.state[u] == 0) {
                        if (self.hasCycle(u)) return;
                    }
                }
                if (cur_cost < self.best.*) self.best.* = cur_cost;
                return;
            }
            const u = next_u.?;
            const cls = self.eg.getClass(self.classes[u]);
            for (cls.nodes.items, 0..) |*nd, ni| {
                const nc = self.cf.nodeCost(nd);
                if (cur_cost + nc >= self.best.*) continue;
                self.choice[u] = ni;
                var extra: std.ArrayList(usize) = .empty;
                defer extra.deinit(allocator_);
                try extra.appendSlice(allocator_, pending);
                for (nd.children()) |ch| {
                    const v = self.id_to_idx.get(self.eg.find(ch)).?;
                    if (self.choice[v] == null) try extra.append(allocator_, v);
                }
                try self.dfs(cur_cost + nc, extra.items, allocator_);
                self.choice[u] = null;
            }
        }
    };

    var init_pending: std.ArrayList(usize) = .empty;
    defer init_pending.deinit(allocator);
    for (roots) |r| try init_pending.append(allocator, id_to_idx.get(eg.find(r)).?);

    var s = Solver{
        .eg = eg,
        .cf = cf,
        .classes = classes.items,
        .id_to_idx = &id_to_idx,
        .choice = choice,
        .state = state,
        .best = &best,
    };
    try s.dfs(0.0, init_pending.items, allocator);
    return best;
}

/// Builds a multi-pocket pipeline: Corridor_0 -> art_in_1 -> [Cyclic Pocket 1] -> art_out_1 ->
/// Corridor_1 -> art_in_2 -> [Cyclic Pocket 2] -> art_out_2 -> Corridor_2 -> root!
fn buildTwoPocketCyclicPipeline(eg: *EGraph(DynNode, NoAnalysis), corridor_layers: usize) !Id {
    // Ops: 0=Leaf(1.0), 1=Fast(2.0), 2=Slow(5.0), 3=Shared(1.5), 4=Cyc(0.5), 5=Fused(3.5)
    var cur = try addDyn(eg, 0, 1, &.{});
    const leaf_b = try addDyn(eg, 0, 2, &.{});

    // Corridor 0 (acyclic diamond chain)
    for (0..corridor_layers) |l| {
        const p1 = try addDyn(eg, 1, @intCast(10 + l), &.{ cur, leaf_b });
        const p2 = try addDyn(eg, 2, @intCast(20 + l), &.{ cur, leaf_b });
        _ = try eg.union_(p1, p2);
        cur = p1;
    }

    // Two embedded dense cyclic pockets separated by a middle corridor!
    for (0..2) |pk| {
        const base_p: i64 = @intCast(1000 + pk * 100);
        const art_in = cur;

        // Dense 4-node cyclic sharing pocket strictly between `art_in` and `art_out`
        const a = try addDyn(eg, 3, base_p + 1, &.{ art_in, art_in });
        const b = try addDyn(eg, 1, base_p + 2, &.{ a, art_in });
        const c = try addDyn(eg, 2, base_p + 3, &.{ a, b });
        const c_alt = try addDyn(eg, 5, base_p + 4, &.{ b, art_in });
        _ = try eg.union_(c, c_alt);
        const d = try addDyn(eg, 1, base_p + 5, &.{ b, c });
        const art_out = try addDyn(eg, 3, base_p + 6, &.{ c, d });

        // Internal cycles inside the pocket (never crossing art_in or art_out!)
        const cyc_a = try addDyn(eg, 4, base_p + 7, &.{c});
        _ = try eg.union_(a, cyc_a);
        const cyc_b = try addDyn(eg, 4, base_p + 8, &.{d});
        _ = try eg.union_(b, cyc_b);

        cur = art_out;

        // Corridor after pocket
        for (0..corridor_layers) |l| {
            const k1 = try addDyn(eg, 1, base_p + 50 + @as(i64, @intCast(l)), &.{cur});
            const k2 = try addDyn(eg, 2, base_p + 70 + @as(i64, @intCast(l)), &.{cur});
            _ = try eg.union_(k1, k2);
            cur = k1;
        }
    }

    _ = try eg.rebuild();
    return cur;
}

test "G26 Pillar 1: Hybrid Treewidth+ILP exact decomposition, brute-force oracle, parallel 1T==4T & extractExactAuto" {
    const alloc = testing.allocator;
    const costs = [_]f64{ 1.0, 2.0, 5.0, 1.5, 0.5, 3.5 };
    const cf = TableCostFn{ .costs = &costs };

    // 1. Small 2-pocket cyclic pipeline: verify bit-exact parity against brute-force oracle + global BC + global BnB!
    {
        var eg = EGraph(DynNode, NoAnalysis).init(alloc);
        defer eg.deinit();
        const root_id = try buildTwoPocketCyclicPipeline(&eg, 2);

        const oracle_cost = try bruteForceOptimalDagCost(alloc, &eg, &cf, &.{root_id});

        var h1 = try hybrid_ext.extractHybridTreewidthIlp(DynNode, NoAnalysis, TableCostFn, alloc, &eg, &cf, &.{root_id}, .{});
        defer h1.deinit(alloc);

        try testing.expect(h1.is_exact);
        try testing.expect(h1.stats.active_separators >= 4);
        try testing.expect(h1.stats.num_regions >= 5);
        try testing.expect(h1.stats.corridor_regions_tw >= 3);
        try testing.expect(h1.stats.pocket_regions_bc >= 2);
        try testing.expectApproxEqAbs(oracle_cost, h1.cost, 1e-6);

        // Parallel 4T execution must produce exact identical cost!
        const pool4 = try ParallelPool.init(alloc, 4);
        defer pool4.deinit();
        var h4 = try hybrid_ext.extractHybridTreewidthIlp(DynNode, NoAnalysis, TableCostFn, alloc, &eg, &cf, &.{root_id}, .{ .pool = pool4 });
        defer h4.deinit(alloc);
        try testing.expect(h4.is_exact);
        try testing.expectApproxEqAbs(oracle_cost, h4.cost, 1e-6);

        // Global Branch-and-Cut & Global OptimalDagExtractor must agree bit-exact!
        var bc = try branch_cut.extractBranchCutOptimal(DynNode, NoAnalysis, TableCostFn, alloc, &eg, &cf, &.{root_id}, .{});
        defer bc.deinit(alloc);
        try testing.expect(bc.is_exact);
        try testing.expectApproxEqAbs(oracle_cost, bc.cost, 1e-6);

        var bnb = try extract_mod.extractMultiRootOptimal(DynNode, NoAnalysis, TableCostFn, alloc, &eg, &cf, &.{root_id}, .{});
        defer bnb.deinit(alloc);
        try testing.expect(bnb.is_exact);
        try testing.expectApproxEqAbs(oracle_cost, bnb.cost, 1e-6);
    }

    // 2. Deeper 64+ class pipeline with localized cyclic pockets: `extractExactAuto` must auto-select `.hybrid`!
    {
        var eg = EGraph(DynNode, NoAnalysis).init(alloc);
        defer eg.deinit();
        const root_id = try buildTwoPocketCyclicPipeline(&eg, 16);

        var auto_res = try auto_mod.extractExactAuto(DynNode, NoAnalysis, TableCostFn, alloc, &eg, &cf, &.{root_id}, .{});
        defer auto_res.deinit(alloc);
        try testing.expectEqual(auto_mod.SolverKind.hybrid, auto_res.chosen_solver);
        try testing.expect(auto_res.is_exact);

        var bnb = try extract_mod.extractMultiRootOptimal(DynNode, NoAnalysis, TableCostFn, alloc, &eg, &cf, &.{root_id}, .{});
        defer bnb.deinit(alloc);
        try testing.expect(bnb.is_exact);
        try testing.expectApproxEqAbs(bnb.cost, auto_res.cost, 1e-6);
    }
}

test "G26 Pillar 1: Hybrid Treewidth+ILP exhaustive OOM safety" {
    const costs = [_]f64{ 1.0, 2.0, 5.0, 1.5, 0.5, 3.5 };
    const cf = TableCostFn{ .costs = &costs };

    var eg = EGraph(DynNode, NoAnalysis).init(testing.allocator);
    defer eg.deinit();
    const root_id = try buildTwoPocketCyclicPipeline(&eg, 1);

    const Runner = struct {
        eg: *const EGraph(DynNode, NoAnalysis),
        cf: *const TableCostFn,
        r: Id,
        fn run(alloc: Allocator, self: @This()) !void {
            var res = try hybrid_ext.extractHybridTreewidthIlp(DynNode, NoAnalysis, TableCostFn, alloc, self.eg, self.cf, &.{self.r}, .{});
            defer res.deinit(alloc);
            if (!res.is_exact) return error.TestUnexpectedResult;
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Runner.run, .{Runner{ .eg = &eg, .cf = &cf, .r = root_id }});
}

test "G26 Pillar 2: ScopedDatabase dominator-tree scoping, semilattice rollback, EGPRF02 proofs & ScopedDRedSession" {
    const alloc = testing.allocator;

    // 1. CFG Dominator Tree over Relational Database + Semilattice + EGPRF02 Proofs!
    {
        var db = rel.Database.init(alloc);
        defer db.deinit();
        try db.enableProofs();

        // Term tables for EGPRF02 proof export: Var(sym, out) & Add(x, y, out)
        const t_var = try db.addTable(.{ .name = "Var", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b10 });
        const t_add = try db.addTable(.{ .name = "Add", .arity = 3, .n_keys = 2, .eq_sort_mask = 0b111 });
        // Semilattice table: Cost(key, min_cost)
        const t_cost = try db.addTable(.{ .name = "Cost", .arity = 2, .n_keys = 1, .merge = .min });
        // Context-sensitive predicate table: Aligned128(id) -> Vectorized(id)
        const t_align = try db.addTable(.{ .name = "Aligned128", .arity = 1, .n_keys = 1 });
        const t_vec = try db.addTable(.{ .name = "Vectorized", .arity = 1, .n_keys = 1 });

        try db.registerProofTermTable(.{ .table = t_var, .op = 1, .output_col = 1, .child_col_mask = 0, .payload_col = 0 });
        try db.registerProofTermTable(.{ .table = t_add, .op = 2, .output_col = 2, .child_col_mask = 0b011 });

        const id_x = try db.makeId();
        const id_y = try db.makeId();
        const id_z = try db.makeId();
        const id_xy = try db.makeId();
        const id_zy = try db.makeId();
        _ = try db.insert(t_var, &.{ 10, id_x });
        _ = try db.insert(t_var, &.{ 20, id_y });
        _ = try db.insert(t_var, &.{ 30, id_z });
        _ = try db.insert(t_add, &.{ id_x, id_y, id_xy });
        _ = try db.insert(t_add, &.{ id_z, id_y, id_zy });
        _ = try db.insert(t_cost, &.{ 1, 100 });
        _ = try db.rebuild();

        // Rule: Aligned128(?x) => Vectorized(?x)
        const rules = [_]rel.RelationalRule{
            .{
                .name = "vec_if_aligned",
                .query = .{ .atoms = &.{.{ .table = t_align, .terms = &.{.{ .variable = 0 }} }} },
                .actions = &.{.{ .insert = .{ .table = t_vec, .args = &.{.{ .variable = 0 }} } }},
            },
        };

        var sdb = scoped_db_mod.ScopedDatabase.init(alloc, &db);
        defer sdb.deinit();

        const b1_assumps = [_]scoped_db_mod.DbScopeAssumption{
            scoped_db_mod.DbScopeAssumption.unionEq(id_x, id_z, "branch_x_eq_z"),
            scoped_db_mod.DbScopeAssumption.fact(t_align, &.{id_xy}),
            scoped_db_mod.DbScopeAssumption.fact(t_cost, &.{ 1, 25 }), // semilattice min: 100 -> 25!
        };
        const b2_assumps = [_]scoped_db_mod.DbScopeAssumption{
            scoped_db_mod.DbScopeAssumption.fact(t_cost, &.{ 1, 60 }), // semilattice min: 100 -> 60!
        };

        const blocks = [_]scoped_db_mod.DbDominatorBlockSpec{
            .{ .block_id = 0, .idom = null, .assumptions = &.{} },
            .{ .block_id = 1, .idom = 0, .assumptions = &b1_assumps, .proof_query = .{ .lhs = id_xy, .rhs = id_zy } },
            .{ .block_id = 2, .idom = 0, .assumptions = &b2_assumps },
        };

        const VisitCtx = struct {
            t_cost: rel.TableId,
            t_vec: rel.TableId,
            id_xy: rel.Value,
            id_zy: rel.Value,
            saw_b1_proof: bool = false,
            b1_cost: rel.Value = 0,
            b2_cost: rel.Value = 0,
            b1_vec_rows: usize = 0,
            b2_vec_rows: usize = 0,
            b2_equiv: bool = true,
        };
        var vctx = VisitCtx{
            .t_cost = t_cost,
            .t_vec = t_vec,
            .id_xy = id_xy,
            .id_zy = id_zy,
        };

        const visit = struct {
            fn go(ctx: *VisitCtx, sc: *scoped_db_mod.ScopedDatabase, rep: scoped_db_mod.ScopedDbBlockReport, proof_bytes: ?[]const u8) anyerror!void {
                const ct = &sc.db.tables.items[ctx.t_cost.index()];
                const rid = ct.lookupKey(&.{1}).?;
                var row: [2]rel.Value = undefined;
                ct.getRow(rid, &row);

                if (rep.block_id == 1) {
                    ctx.b1_cost = row[1];
                    ctx.b1_vec_rows = sc.db.tables.items[ctx.t_vec.index()].live_rows;
                    // Independently verify EGPRF02 proof certificate via untouched 248L zero-trust ProofVerifier!
                    if (proof_bytes) |pb| {
                        const vr = try pv.verifyProofBytes(testing.allocator, pb, &.{});
                        try testing.expect(vr.cong_steps_checked >= 1);
                        try testing.expect(vr.rule_steps_checked >= 1);
                        ctx.saw_b1_proof = true;
                    }
                } else if (rep.block_id == 2) {
                    ctx.b2_cost = row[1];
                    ctx.b2_vec_rows = sc.db.tables.items[ctx.t_vec.index()].live_rows;
                    ctx.b2_equiv = (sc.db.find(ctx.id_xy) == sc.db.find(ctx.id_zy));
                }
            }
        }.go;

        const visited = try sdb.optimizeDominatorTree(alloc, &blocks, &rules, .{ .mode = .adaptive_batch }, &vctx, visit);
        try testing.expectEqual(@as(usize, 3), visited);
        try testing.expectEqual(@as(usize, 0), sdb.depth());
        try testing.expect(vctx.saw_b1_proof);
        try testing.expectEqual(@as(rel.Value, 25), vctx.b1_cost);
        try testing.expectEqual(@as(rel.Value, 60), vctx.b2_cost);
        try testing.expectEqual(@as(usize, 1), vctx.b1_vec_rows);
        try testing.expectEqual(@as(usize, 0), vctx.b2_vec_rows);
        try testing.expect(!vctx.b2_equiv);

        // Verify base state is 100% restored!
        const ct = &db.tables.items[t_cost.index()];
        var row: [2]rel.Value = undefined;
        ct.getRow(ct.lookupKey(&.{1}).?, &row);
        try testing.expectEqual(@as(rel.Value, 100), row[1]);
        try testing.expect(db.find(id_xy) != db.find(id_zy));
        try testing.expectEqual(@as(usize, 0), db.tables.items[t_vec.index()].live_rows);
    }

    // 2. ScopedDRedSession: symmetric live support-counted DRed push/pop across CFG branches!
    {
        var db = rel.Database.init(alloc);
        defer db.deinit();
        const t_edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
        const t_path = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });

        // Diamond with alternative support: 1->2->4 and 1->3->4 plus 4->5
        _ = try db.insert(t_edge, &.{ 1, 2 });
        _ = try db.insert(t_edge, &.{ 2, 4 });
        _ = try db.insert(t_edge, &.{ 1, 3 });
        _ = try db.insert(t_edge, &.{ 3, 4 });
        _ = try db.insert(t_edge, &.{ 4, 5 });

        const rules = [_]rel.RelationalRule{
            .{
                .name = "base",
                .query = .{ .atoms = &.{.{ .table = t_edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }} },
                .actions = &.{.{ .insert = .{ .table = t_path, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 } } } }},
            },
            .{
                .name = "trans",
                .query = .{ .atoms = &.{
                    .{ .table = t_path, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                    .{ .table = t_edge, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                } },
                .actions = &.{.{ .insert = .{ .table = t_path, .args = &.{ .{ .variable = 0 }, .{ .variable = 2 } } } }},
            },
        };

        var dred = try db.beginDRedMaintenance(&rules, .{});
        defer dred.deinit();
        _ = try dred.run(16);
        const base_paths = db.tables.items[t_path.index()].live_rows;

        var sdred = scoped_db_mod.ScopedDRedSession.init(alloc, &dred, 16);
        defer sdred.deinit();

        // Branch 1: retract Edge(1, 2) -> Path(1,4) & Path(1,5) MUST stay via alternative support 1->3->4->5,
        // while Path(1,2) disappears!
        _ = try sdred.pushBlock(1, &.{scoped_db_mod.DRedBranchDelta.retractFact(t_edge, &.{ 1, 2 })});
        try testing.expect(db.tables.items[t_path.index()].lookupKey(&.{ 1, 2 }) == null);
        try testing.expect(db.tables.items[t_path.index()].lookupKey(&.{ 1, 5 }) != null);

        // Nested Branch 2: also retract Edge(1, 3) -> now Path(1,4) & Path(1,5) MUST disappear,
        // AND insert Edge(5, 6) -> Path(4,6) appears!
        _ = try sdred.pushBlock(2, &.{
            scoped_db_mod.DRedBranchDelta.retractFact(t_edge, &.{ 1, 3 }),
            scoped_db_mod.DRedBranchDelta.insertFact(t_edge, &.{ 5, 6 }),
        });
        try testing.expect(db.tables.items[t_path.index()].lookupKey(&.{ 1, 5 }) == null);
        try testing.expect(db.tables.items[t_path.index()].lookupKey(&.{ 4, 6 }) != null);

        // Pop Branch 2 -> 1->3->4->5 restored, 4->6 gone!
        _ = try sdred.popBlock();
        try testing.expect(db.tables.items[t_path.index()].lookupKey(&.{ 1, 5 }) != null);
        try testing.expect(db.tables.items[t_path.index()].lookupKey(&.{ 4, 6 }) == null);

        // Pop Branch 1 -> exact base state restored!
        _ = try sdred.popBlock();
        try testing.expectEqual(base_paths, db.tables.items[t_path.index()].live_rows);
        try testing.expect(db.tables.items[t_path.index()].lookupKey(&.{ 1, 2 }) != null);
    }
}

test "G26 Pillar 2: ScopedDatabase & ScopedDRedSession exhaustive OOM safety" {
    const Runner = struct {
        fn run(alloc: Allocator) !void {
            var db = rel.Database.init(alloc);
            defer db.deinit();
            const t_edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
            const t_path = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });
            _ = try db.insert(t_edge, &.{ 1, 2 });
            _ = try db.insert(t_edge, &.{ 2, 3 });

            const rules = [_]rel.RelationalRule{
                .{
                    .name = "base",
                    .query = .{ .atoms = &.{.{ .table = t_edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }} },
                    .actions = &.{.{ .insert = .{ .table = t_path, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 } } } }},
                },
                .{
                    .name = "trans",
                    .query = .{ .atoms = &.{
                        .{ .table = t_path, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                        .{ .table = t_edge, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                    } },
                    .actions = &.{.{ .insert = .{ .table = t_path, .args = &.{ .{ .variable = 0 }, .{ .variable = 2 } } } }},
                },
            };

            var sdb = scoped_db_mod.ScopedDatabase.init(alloc, &db);
            defer sdb.deinit();
            try sdb.pushBlock(1, &.{scoped_db_mod.DbScopeAssumption.fact(t_edge, &.{ 3, 4 })});
            _ = try sdb.saturateBlock(&rules, .{ .mode = .adaptive_batch });
            try sdb.popBlock();

            var dred = try db.beginDRedMaintenance(&rules, .{});
            defer dred.deinit();
            _ = try dred.run(8);
            var sdred = scoped_db_mod.ScopedDRedSession.init(alloc, &dred, 8);
            defer sdred.deinit();
            _ = try sdred.pushBlock(1, &.{scoped_db_mod.DRedBranchDelta.retractFact(t_edge, &.{ 1, 2 })});
            _ = try sdred.popBlock();
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Runner.run, .{});
}

test "G26 Pillar 3: Parallel Merkle-SHA-256 EGRPH03 1T==4T==8T determinism, tamper rejection, ReadOnlyView & CLI v2.0.0" {
    const alloc = testing.allocator;

    // 1. Multi-chunk (> 768 KiB = >= 4 Merkle chunks) Database snapshot!
    var db = rel.Database.init(alloc);
    defer db.deinit();
    const t0 = try db.addTable(.{ .name = "BigA", .arity = 2, .n_keys = 2 });
    const t1 = try db.addTable(.{ .name = "BigB", .arity = 2, .n_keys = 1, .merge = .min });
    for (0..60_000) |i| {
        const v: rel.Value = @intCast(i);
        _ = try db.insert(t0, &.{ v, v +% 7 });
        _ = try db.insert(t1, &.{ v, (v *% 13) % 997 });
    }

    const pool4 = try ParallelPool.init(alloc, 4);
    defer pool4.deinit();
    const pool8 = try ParallelPool.init(alloc, 8);
    defer pool8.deinit();

    // Standard non-Merkle EGRPH03 stays 100% backward compatible!
    const std_bytes = try snap.saveDatabaseSnapshot(alloc, &db);
    defer alloc.free(std_bytes);
    const std_hdr = try snap.verifyDatabaseSnapshotParallel(std_bytes, pool4);
    try testing.expect((std_hdr.flags & snap.flag_unified_merkle_sha256) == 0);

    // Parallel Merkle-SHA-256 across 1T, 4T, 8T + pre-allocated Into must be 100% bit-for-bit identical!
    const m1 = try snap.saveDatabaseSnapshotParallelMerkle(alloc, &db, null);
    defer alloc.free(m1);
    const m4 = try snap.saveDatabaseSnapshotParallelMerkle(alloc, &db, pool4);
    defer alloc.free(m4);
    const m8 = try snap.saveDatabaseSnapshotParallelMerkle(alloc, &db, pool8);
    defer alloc.free(m8);

    try testing.expectEqualSlices(u8, m1, m4);
    try testing.expectEqualSlices(u8, m1, m8);
    try testing.expectEqual(std_bytes.len, m1.len); // Exact same byte size as standard EGRPH03!
    try testing.expect(m1.len > snap.merkle_chunk_bytes * 3); // Spans >= 4 Merkle chunks!

    const into_buf = try alloc.alloc(u8, try snap.databaseSnapshotByteSize(&db));
    defer alloc.free(into_buf);
    const written = try snap.saveDatabaseSnapshotParallelMerkleInto(alloc, &db, into_buf, pool4);
    try testing.expectEqual(m1.len, written);
    try testing.expectEqualSlices(u8, m1, into_buf);

    // Verify with BOTH serial verifyDatabaseSnapshot AND parallel verifyDatabaseSnapshotParallel!
    const vh_ser = try snap.verifyDatabaseSnapshot(m8);
    const vh_par = try snap.verifyDatabaseSnapshotParallel(m8, pool8);
    try testing.expect((vh_par.flags & snap.flag_unified_merkle_sha256) != 0);
    try testing.expectEqualSlices(u8, &vh_ser.sha256, &vh_par.sha256);

    // Load roundtrip + ReadOnlyView (serial & parallel pool verify)
    var restored = try snap.loadDatabaseSnapshot(alloc, m8);
    defer restored.deinit();
    try testing.expectEqual(@as(u32, 60_000), restored.tables.items[0].live_rows);
    try testing.expectEqual(@as(u32, 60_000), restored.tables.items[1].live_rows);

    var ro = try ro_mod.ReadOnlyView.open(m8, .{ .verify_sha256 = true, .pool = pool4 });
    defer ro.deinit();
    const tv0 = ro.table(0).?;
    try testing.expectEqual(@as(u32, 60_000), tv0.num_rows);
    try testing.expectEqual(@as(u32, 1234 + 7), tv0.getCell(1, 1234).?);

    // Tamper 1 bit in header, first chunk, middle chunk, last chunk, and trailing digest -> ALL MUST FAIL!
    const tamper_offsets = [_]usize{ 16, 100, snap.merkle_chunk_bytes + 77, m8.len - snap.checksum_size - 5, m8.len - 1 };
    for (tamper_offsets) |off| {
        const bad = try alloc.dupe(u8, m8);
        defer alloc.free(bad);
        bad[off] ^= 0x04;
        try testing.expectError(error.ChecksumMismatch, snap.verifyDatabaseSnapshot(bad));
        try testing.expectError(error.ChecksumMismatch, snap.verifyDatabaseSnapshotParallel(bad, pool4));
        try testing.expectError(error.ChecksumMismatch, ro_mod.ReadOnlyView.open(bad, .{ .verify_sha256 = true, .pool = pool4 }));
    }

    // 2. Unified (EGraph + Database) Merkle-SHA-256 roundtrip!
    var eg = EGraph(DynNode, NoAnalysis).init(alloc);
    defer eg.deinit();
    const n1 = try addDyn(&eg, 1, 42, &.{});
    _ = try addDyn(&eg, 2, 0, &.{ n1, n1 });
    _ = try eg.rebuild();
    const u_merkle = try snap.saveUnifiedSnapshotParallelMerkle(DynNode, NoAnalysis, alloc, &eg, &db, pool4);
    defer alloc.free(u_merkle);
    const uh = try snap.verifyDatabaseSnapshotParallel(u_merkle, pool4);
    try testing.expect((uh.flags & snap.flag_unified_merkle_sha256) != 0);
    try testing.expect((uh.flags & snap.flag_unified_has_egraph) != 0);

    // 3. In-process CLI v2.0.0 DSL smoke test (`extract-hybrid`, `db-scope-push/pop`, `save-db-merkle`, `ro-join`)!
    var sess = root.dsl.DslSession.init(alloc);
    defer sess.deinit();
    const script =
        \\(datatype Expr (Var i64) (Add Expr Expr) (Loop Expr))
        \\(set-cost Var 1)
        \\(set-cost Add 2)
        \\(set-cost Loop 1)
        \\(let a (Add (Var 1) (Var 2)))
        \\(let b (Add a (Var 3)))
        \\(let c (Loop b))
        \\(union b c)
        \\(let top (Add b (Var 4)))
        \\(extract-hybrid top)
        \\(relation E (i64 i64))
        \\(E 1 2)
        \\(db-scope-push "B1")
        \\(E 2 3)
        \\(db-scope-pop)
        \\(save-db-merkle "mem_merkle")
        \\(ro-inspect "mem_merkle")
    ;
    var out_buf: std.ArrayList(u8) = .empty;
    defer out_buf.deinit(alloc);
    try sess.evalSource(script, &out_buf);
    const out = out_buf.items;
    try testing.expect(std.mem.indexOf(u8, out, "hybrid cost=") != null);
    try testing.expect(std.mem.indexOf(u8, out, "ok db-scope-push label=B1 depth=1") != null);
    try testing.expect(std.mem.indexOf(u8, out, "ok db-scope-pop depth=0") != null);
    try testing.expect(std.mem.indexOf(u8, out, "ok save-db-merkle bytes=") != null);
}

test "G26 Pillar 3: Parallel Merkle-SHA-256 EGRPH03 exhaustive OOM safety" {
    var db = rel.Database.init(testing.allocator);
    defer db.deinit();
    const t0 = try db.addTable(.{ .name = "T", .arity = 2, .n_keys = 2 });
    for (0..64) |i| _ = try db.insert(t0, &.{ @intCast(i), @intCast(i + 1) });

    var eg = EGraph(DynNode, NoAnalysis).init(testing.allocator);
    defer eg.deinit();
    _ = try addDyn(&eg, 1, 7, &.{});
    _ = try eg.rebuild();

    const Runner = struct {
        db: *const rel.Database,
        eg: *const EGraph(DynNode, NoAnalysis),
        fn run(alloc: Allocator, self: @This()) !void {
            const bytes = try snap.saveDatabaseSnapshotParallelMerkle(alloc, self.db, null);
            defer alloc.free(bytes);
            _ = try snap.verifyDatabaseSnapshotParallel(bytes, null);
            var loaded = try snap.loadDatabaseSnapshot(alloc, bytes);
            defer loaded.deinit();

            const ubytes = try snap.saveUnifiedSnapshotParallelMerkle(DynNode, NoAnalysis, alloc, self.eg, self.db, null);
            defer alloc.free(ubytes);
            _ = try snap.verifyDatabaseSnapshotParallel(ubytes, null);
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Runner.run, .{Runner{ .db = &db, .eg = &eg }});
}
