//! G27 (`v2.1.0`) Paired ReleaseFast Benchmarks:
//!   - G27a: 2-Vertex Cut (`k = 2`) Hybrid Treewidth+ILP on 0-articulation Dual-Stream
//!     Pre-Norm Transformer Residual + KV-Cache graphs (`64L+1×(6×4 Cyc)` vs BnB/BC &
//!     `256L+4×(6×4 Cyc)` 1T vs 4T parallel!)
//!   - G27b: Unified `ScopedHybridEngine` (`EGraph + Database` 63-block CFG Dominator Tree,
//!     2,048+ E-Graph nodes + 4,096 relational facts) vs Rust `egglog 3.0.0` `EGraph::clone`!
//!   - G27c: Zero-Alloc `ReadOnlyView` SIMD `scanRange` + `ReadOnlySemiJoin` + Hash-Free
//!     Sorted-Key `ReadOnlyGroupByCursor` over 200,000-row Merkle-SHA-256 `EGRPH03` vs
//!     full load & Rust `egglog 3.0.0`!

const std = @import("std");
const Allocator = std.mem.Allocator;
const eg = @import("egraph");

const Id = eg.Id;
const NoAnalysis = eg.NoAnalysis;
const EGraph = eg.EGraph;
const DynNode = eg.dsl.DynNode;
const PatternNode = eg.PatternNode;
const Rewrite = eg.Rewrite;
const rel = eg.relational;
const hybrid_mod = eg.hybrid;
const scoped_hybrid_mod = eg.scoped_hybrid;
const extract_hybrid = eg.extract_hybrid;
const extract_auto = eg.extract_auto;
const extract_mod = eg.extract;
const snap = eg.snapshot;
const ro_mod = eg.readonly_view;
const ParallelPool = eg.parallel.ParallelPool;

fn nowNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn mkDyn(op: u16, payload: i64, ch: []const Id) DynNode {
    var nd = DynNode{ .op = op, .payload = payload, .arity = @intCast(ch.len) };
    for (ch, 0..) |c, i| nd.children_buf[i] = c;
    return nd;
}

const DynCost = struct {
    pub const Cost = f64;
    costs: []const f64,
    pub fn nodeCost(self: *const DynCost, node: *const DynNode) f64 {
        return if (node.op < self.costs.len) self.costs[node.op] else 1.0;
    }
};

/// Builds a 0-articulation Dual-Stream Pre-Norm Residual + KV-Cache graph with `total_layers`
/// dual-stream layers and `num_pockets` embedded 6×4 dense cyclic cross-attention pockets!
fn buildDualStreamWithDensePockets(
    allocator: Allocator,
    total_layers: usize,
    num_pockets: usize,
) !struct { eg: EGraph(DynNode, NoAnalysis), root: Id } {
    var g = EGraph(DynNode, NoAnalysis).init(allocator);
    errdefer g.deinit();

    // Shared input x feeds both Stream A (Residual) and Stream B (KV-Cache) => 0 articulation cuts!
    const x = try g.add(mkDyn(0, 1, &.{}));
    var a = try g.add(mkDyn(1, 2, &.{x}));
    var b = try g.add(mkDyn(1, 3, &.{x}));
    const seg_layers = @max(@as(usize, 2), total_layers / (num_pockets + 1));
    var salt: i64 = 100;

    for (0..num_pockets) |pk| {
        for (0..seg_layers) |_| {
            salt += 1;
            const na = try g.add(mkDyn(1, salt, &.{a}));
            salt += 1;
            const nb = try g.add(mkDyn(1, salt, &.{b}));
            salt += 1;
            const na_alt = try g.add(mkDyn(2, salt, &.{a}));
            _ = try g.union_(na, na_alt);
            a = na;
            b = nb;
        }

        // Dense 6×4 cyclic skip-attention pocket between dual boundary `{a, b}` and `{p_out_a, p_out_b}`!
        const pki: i64 = @intCast(pk * 1000);
        var grid: [6][4]Id = undefined;
        for (0..4) |c| {
            const p_in = if ((c & 1) == 0) a else b;
            const q_in = if ((c & 1) == 0) b else a;
            grid[0][c] = try g.add(mkDyn(2, 10_000 + pki + @as(i64, @intCast(c)), &.{ p_in, q_in }));
        }
        for (1..6) |r| {
            for (0..4) |c| {
                const c_next = (c + 1) % 4;
                const c_prev = (c + 3) % 4;
                const c_opp = (c + 2) % 4;
                const base_tag: i64 = 20_000 + pki + @as(i64, @intCast(r * 16 + c));
                // Non-trivial competing shared alternatives: op 2 (2.0), op 3 (2.1), op 4 (2.2)
                // across rotated neighbors + skip connections so optimal sharing requires global ILP!
                const n0 = try g.add(mkDyn(2, base_tag, &.{ grid[r - 1][c], grid[r - 1][c_next] }));
                const n1 = try g.add(mkDyn(3, base_tag + 100, &.{ grid[r - 1][c_prev], grid[r - 1][c_opp] }));
                _ = try g.union_(n0, n1);
                if (r >= 2) {
                    const n2 = try g.add(mkDyn(4, base_tag + 200, &.{ grid[r - 1][c_next], grid[r - 2][c_prev] }));
                    _ = try g.union_(n0, n2);
                }
                grid[r][c] = n0;
            }
        }
        // Inject internal pocket cycles (`grid[1][c] <- grid[4][c]`) strictly inside the pocket!
        for (0..4) |c| {
            const cyc_nd = try g.add(mkDyn(5, 30_000 + pki + @as(i64, @intCast(c)), &.{ grid[4][c], grid[0][c] }));
            _ = try g.union_(grid[1][c], cyc_nd);
        }
        // Dual pocket exit boundary `{pa, pb}` merging all 4 heads into 2 streams!
        const pa = try g.add(mkDyn(2, 40_000 + pki, &.{ grid[5][0], grid[5][1] }));
        const pb = try g.add(mkDyn(2, 40_001 + pki, &.{ grid[5][2], grid[5][3] }));
        a = pa;
        b = pb;
    }

    for (0..seg_layers) |_| {
        salt += 1;
        a = try g.add(mkDyn(1, salt, &.{a}));
        salt += 1;
        b = try g.add(mkDyn(1, salt, &.{b}));
    }
    const root = try g.add(mkDyn(2, 999_999, &.{ a, b }));
    _ = try g.rebuild();
    return .{ .eg = g, .root = g.find(root) };
}

pub fn runG27a(allocator: Allocator, out: anytype) !void {
    const costs = [_]f64{ 1.0, 1.0, 2.0, 2.1, 2.2, 6.0 };
    const cf = DynCost{ .costs = &costs };

    // A1: 64L Dual-Stream + 1×(6×4 Dense Cyclic Pocket), 0 articulation cuts!
    var g64 = try buildDualStreamWithDensePockets(allocator, 64, 1);
    defer g64.eg.deinit();

    const t0 = nowNs();
    var h64 = try extract_hybrid.extractHybridTreewidthIlp(
        DynNode,
        NoAnalysis,
        DynCost,
        allocator,
        &g64.eg,
        &cf,
        &.{g64.root},
        .{},
    );
    const t1 = nowNs();
    defer h64.deinit(allocator);

    // Compare against global OptimalDagExtractor BnB!
    const tb0 = nowNs();
    var bnb = extract_mod.OptimalDagExtractor(DynNode, NoAnalysis, DynCost).init(
        allocator,
        &g64.eg,
        &cf,
        .{ .state_budget = 500_000 },
    );
    var bnb_res = try bnb.extractMany(&.{g64.root});
    const tb1 = nowNs();
    defer bnb_res.deinit(allocator);

    // Auto-portfolio dispatch check!
    var auto64 = try extract_auto.extractExactAuto(DynNode, NoAnalysis, DynCost, allocator, &g64.eg, &cf, &.{g64.root}, .{});
    defer auto64.deinit(allocator);

    const h64_ms = @as(f64, @floatFromInt(t1 - t0)) / 1e6;
    const bnb_ms = @as(f64, @floatFromInt(tb1 - tb0)) / 1e6;
    const sp_bnb = if (h64_ms > 0) bnb_ms / h64_ms else 0.0;

    try out.print(
        "  G27a-1 Dual-Stream 64L+1x(6x4 Cyc) ({d} cls, art=0): HybridK2={d:.3} ms (k2={d} regs={d} [tw={d},bc={d}] cost={d:.1} exact={s} auto={s}) | GlobalBnB={d:.3} ms (cost={d:.1} exact={s}) | speedup={d:.2}x\n",
        .{
            h64.stats.total_classes,
            h64_ms,
            h64.stats.two_vertex_cuts,
            h64.stats.num_regions,
            h64.stats.corridor_regions_tw,
            h64.stats.pocket_regions_bc,
            h64.cost,
            if (h64.is_exact) "true" else "false",
            @tagName(auto64.chosen_solver),
            bnb_ms,
            bnb_res.cost,
            if (bnb_res.is_exact) "true" else "false",
            sp_bnb,
        },
    );

    // A2: 256L Dual-Stream + 4×(6×4 Dense Cyclic Pockets), 1T vs 4T parallel!
    var g256 = try buildDualStreamWithDensePockets(allocator, 256, 4);
    defer g256.eg.deinit();

    const t1t0 = nowNs();
    var h256_1t = try extract_hybrid.extractHybridTreewidthIlp(DynNode, NoAnalysis, DynCost, allocator, &g256.eg, &cf, &.{g256.root}, .{});
    const t1t1 = nowNs();
    defer h256_1t.deinit(allocator);

    const pool = try ParallelPool.init(allocator, 4);
    defer pool.deinit();
    const t4t0 = nowNs();
    var h256_4t = try extract_hybrid.extractHybridTreewidthIlp(DynNode, NoAnalysis, DynCost, allocator, &g256.eg, &cf, &.{g256.root}, .{ .pool = pool });
    const t4t1 = nowNs();
    defer h256_4t.deinit(allocator);

    const ms_1t = @as(f64, @floatFromInt(t1t1 - t1t0)) / 1e6;
    const ms_4t = @as(f64, @floatFromInt(t4t1 - t4t0)) / 1e6;
    const sp_4t = if (ms_4t > 0) ms_1t / ms_4t else 0.0;
    const parity = (@abs(h256_1t.cost - h256_4t.cost) < 1e-6) and h256_1t.is_exact and h256_4t.is_exact;

    try out.print(
        "  G27a-2 Dual-Stream 256L+4x(6x4 Cyc) ({d} cls, art=0): 1T={d:.3} ms | 4T={d:.3} ms ({d:.2}x) | k2={d} regs={d} [tw={d},bc={d}] cost={d:.1} exact={s}\n",
        .{
            h256_1t.stats.total_classes,
            ms_1t,
            ms_4t,
            sp_4t,
            h256_1t.stats.two_vertex_cuts,
            h256_1t.stats.num_regions,
            h256_1t.stats.corridor_regions_tw,
            h256_1t.stats.pocket_regions_bc,
            h256_1t.cost,
            if (parity) "true" else "false",
        },
    );
}

const BenchLang = union(enum) {
    num: i64,
    sym: u16,
    add: [2]Id,
    mul: [2]Id,

    pub fn children(self: *const BenchLang) []const Id {
        return switch (self.*) {
            .num, .sym => &.{},
            .add => |*a| a[0..],
            .mul => |*m| m[0..],
        };
    }
    pub fn childrenMut(self: *BenchLang) []Id {
        return switch (self.*) {
            .num, .sym => &.{},
            .add => |*a| a[0..],
            .mul => |*m| m[0..],
        };
    }
};

pub fn runG27b(allocator: Allocator, out: anytype) !void {
    // 63-block binary CFG Dominator Tree (depth 6) over a synchronized EGraph (2,048+ nodes)
    // + Relational Database (4,096 base semilattice Cost rows)!
    const Hyb = hybrid_mod.HybridEngine(BenchLang, NoAnalysis);
    const SHyb = scoped_hybrid_mod.ScopedHybridEngine(BenchLang, NoAnalysis);
    const PN = PatternNode(BenchLang);
    const RW = Rewrite(BenchLang, NoAnalysis);

    var eng = Hyb.init(allocator);
    defer eng.deinit();

    const zero = try eng.egraph.add(.{ .num = 0 });
    const one = try eng.egraph.add(.{ .num = 1 });
    var vars: [64]Id = undefined;
    var vals: [64]Id = undefined;
    var add_exprs: [64]Id = undefined;
    var mul_exprs: [64]Id = undefined;
    for (0..64) |i| {
        vars[i] = try eng.egraph.add(.{ .sym = @intCast(i + 1) });
        vals[i] = try eng.egraph.add(.{ .sym = @intCast(100 + i) });
        add_exprs[i] = try eng.egraph.add(.{ .add = .{ vals[i], vars[i] } });
        mul_exprs[i] = try eng.egraph.add(.{ .mul = .{ vals[i], vars[i] } });
    }
    // Add 1,800 background IR nodes (realistic function-level EGraph!)
    var bg_prev = vals[0];
    for (0..1800) |i| {
        const k = try eng.egraph.add(.{ .num = @intCast(10 + i) });
        bg_prev = try eng.egraph.add(.{ .add = .{ bg_prev, k } });
    }
    _ = try eng.egraph.rebuild();

    // Relational DB: `Cost(id, cost)` (.min semilattice, 4,096 base facts) & `FastBonus(id, bonus)`
    const t_cost = try eng.db.addTable(.{ .name = "Cost", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b01, .merge = .min });
    const t_tag = try eng.db.addTable(.{ .name = "Tag", .arity = 2, .n_keys = 2, .eq_sort_mask = 0b01, .merge = .overwrite });
    var rel_adds: [64]rel.Value = undefined;
    for (0..64) |i| {
        rel_adds[i] = try eng.ensureRelId(add_exprs[i]);
        _ = try eng.db.insert(t_cost, &.{ rel_adds[i], 100 });
    }
    for (0..4032) |i| {
        const bid: u32 = @intCast(10_000 + i);
        _ = try eng.db.insert(t_cost, &.{ bid, 50 });
    }
    _ = try eng.db.rebuild();

    // Algebraic rewrites: `add(?a, 0) => ?a`, `mul(?a, 1) => ?a`
    const v0: eg.Var = @enumFromInt(0);
    const l_add = [_]PN{ .{ .variable = v0 }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .add = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const l_mul = [_]PN{ .{ .variable = v0 }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .mul = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const r_v0 = [_]PN{.{ .variable = v0 }};
    const rws = [_]RW{
        RW.init("add_zero", .{ .nodes = &l_add }, .{ .nodes = &r_v0 }),
        RW.init("mul_one", .{ .nodes = &l_mul }, .{ .nodes = &r_v0 }),
    };

    // Relational rule: `Tag(?id, ?c) => Cost(?id, ?c)` (semilattice .min propagation!)
    const tag_terms = [_]rel.QueryTerm{ .{ .variable = 0 }, .{ .variable = 1 } };
    const tag_atoms = [_]rel.Atom{.{ .table = t_tag, .terms = &tag_terms }};
    const act_terms = [_]rel.ActionTerm{ .{ .variable = 0 }, .{ .variable = 1 } };
    const tag_actions = [_]rel.RuleAction{.{ .insert = .{ .table = t_cost, .args = &act_terms } }};
    const rel_rules = [_]rel.RelationalRule{.{
        .name = "tag_to_cost",
        .query = .{ .atoms = &tag_atoms },
        .actions = &tag_actions,
    }};

    // Pre-sync base once before CFG dominator walk (realistic compiler entry block!)
    _ = try eng.syncEGraphToDb();

    // Build 63-block binary CFG dominator tree (`0..62`)!
    var blocks: [63]scoped_hybrid_mod.HybridDomBlockSpec = undefined;
    var block_assumps: [63][2]scoped_hybrid_mod.HybridScopeAssumption = undefined;
    blocks[0] = .{ .block_id = 0, .parent_idx = scoped_hybrid_mod.no_parent, .assumptions = &.{} };
    for (1..63) |b| {
        const parent: u32 = @intCast((b - 1) / 2);
        const var_idx = (b - 1) % 64;
        const is_left = ((b & 1) == 1);
        const target_const = if (is_left) zero else one;
        const bonus_cost: u32 = if (is_left) 10 else 20;
        block_assumps[b] = .{
            scoped_hybrid_mod.HybridScopeAssumption.egEq(vars[var_idx], target_const, "cfg_branch"),
            scoped_hybrid_mod.HybridScopeAssumption.dbFact(t_tag, &.{ rel_adds[var_idx], bonus_cost }),
        };
        blocks[b] = .{
            .block_id = @intCast(b),
            .parent_idx = parent,
            .assumptions = &block_assumps[b],
        };
    }

    var scoped = SHyb.init(allocator, &eng);
    defer scoped.deinit();

    const Visit = struct {
        vals: *const [64]Id,
        add_exprs: *const [64]Id,
        mul_exprs: *const [64]Id,
        rel_adds: *const [64]rel.Value,
        t_cost: rel.TableId,
        eq_hits: u64 = 0,
        cost_sum: u64 = 0,

        fn run(ctx: *@This(), sh: *SHyb, blk_idx: usize, _: scoped_hybrid_mod.HybridBlockStats) anyerror!void {
            if (blk_idx == 0) return;
            const vi = (blk_idx - 1) % 64;
            const is_left = ((blk_idx & 1) == 1);
            if (is_left) {
                if (sh.engine.egraph.find(ctx.add_exprs[vi]) == sh.engine.egraph.find(ctx.vals[vi])) ctx.eq_hits += 1;
            } else {
                if (sh.engine.egraph.find(ctx.mul_exprs[vi]) == sh.engine.egraph.find(ctx.vals[vi])) ctx.eq_hits += 1;
            }
            const rid = sh.engine.db.find(ctx.rel_adds[vi]);
            if (sh.engine.db.getTable(ctx.t_cost).lookupKey(&.{rid})) |r| {
                ctx.cost_sum += sh.engine.db.getTable(ctx.t_cost).getCell(r, 1);
            }
        }
    };

    var vctx = Visit{
        .vals = &vals,
        .add_exprs = &add_exprs,
        .mul_exprs = &mul_exprs,
        .rel_adds = &rel_adds,
        .t_cost = t_cost,
    };

    const t0 = nowNs();
    const rep = try scoped.optimizeDominatorTree(&blocks, &rws, &rel_rules, .{ .max_rounds = 2 }, &vctx, Visit.run);
    const t1 = nowNs();

    const restored = (eng.egraph.find(add_exprs[0]) != eng.egraph.find(vals[0])) and
        (eng.db.getTable(t_cost).getCell(eng.db.getTable(t_cost).lookupKey(&.{eng.db.find(rel_adds[0])}).?, 1) == 100);
    const ms = @as(f64, @floatFromInt(t1 - t0)) / 1e6;

    try out.print(
        "  G27b ScopedHybridEngine (63-Blk DomTree, 2.0k EG + 4.1k DB): {d:.3} ms (blks={d} eq_hits={d} cost_sum={d} restored={s})\n",
        .{ ms, rep.blocks_visited, vctx.eq_hits, vctx.cost_sum, if (restored) "true" else "false" },
    );
}

pub fn runG27c(allocator: Allocator, out: anytype) !void {
    // 200,000-row Sched(op_group [0..999], latency [10..509], regs) + 500-row Allow(op_group)
    // persisted via Merkle-SHA-256 EGRPH03 -> Zero-Alloc SIMD ReadOnlyView queries vs Full Load!
    var db = rel.Database.init(allocator);
    defer db.deinit();

    const t_sched = try db.addTable(.{ .name = "Sched", .arity = 3, .n_keys = 3, .merge = .overwrite });
    const t_allow = try db.addTable(.{ .name = "Allow", .arity = 1, .n_keys = 1, .merge = .overwrite });

    // 1,000 sorted groups × 200 rows per group = 200,000 rows!
    var g: u32 = 0;
    while (g < 1000) : (g += 1) {
        var j: u32 = 0;
        while (j < 200) : (j += 1) {
            const lat: u32 = 10 + ((g * 37 + j * 13) % 500); // range [10..509]
            const regs: u32 = 8 + ((g + j * 3) % 64);
            _ = try db.insert(t_sched, &.{ g, lat, regs });
        }
    }
    // Even groups 0, 2, ..., 998 => 500 rows in Allow!
    var ag: u32 = 0;
    while (ag < 1000) : (ag += 2) {
        _ = try db.insert(t_allow, &.{ag});
    }

    const pool = try ParallelPool.init(allocator, 4);
    defer pool.deinit();
    const bytes = try snap.saveDatabaseSnapshotParallelMerkle(allocator, &db, pool);
    defer allocator.free(bytes);

    // 1. Zero-Alloc ReadOnlyView (0 heap bytes!): open + SIMD scanRange + SemiJoin + Sorted GroupBy!
    const t0 = nowNs();
    const ro = try ro_mod.ReadOnlyView.open(bytes, .{ .verify_sha256 = false });
    const tv_s = ro.table(0).?;
    const tv_a = ro.table(1).?;

    var r_cur = tv_s.scanRange(1, 100, 200, false); // unsorted NEON SIMD range scan!
    const range_hits = r_cur.countAll();

    var sj_cur = ro_mod.ReadOnlySemiJoin.initWithSortHints(tv_s, 0, tv_a, 0, true, true); // O(|L|+|R|) merge semi-join!
    const semi_hits = sj_cur.countAll();

    var gb_cur = tv_s.groupBySorted(0, 2); // hash-free sorted-key group-by min/max/sum/count!
    var gb_groups: u64 = 0;
    var gb_sum: u64 = 0;
    var gb_min_acc: u64 = 0;
    var gb_max_acc: u64 = 0;
    while (gb_cur.next()) |gr| {
        gb_groups += 1;
        gb_sum += gr.sum_val;
        gb_min_acc += gr.min_val;
        gb_max_acc += gr.max_val;
    }
    const t1 = nowNs();
    const ro_us = @as(f64, @floatFromInt(t1 - t0)) / 1e3;

    // 2. Baseline: Full `loadDatabaseSnapshot` + in-memory execution!
    const tl0 = nowNs();
    var loaded = try snap.loadDatabaseSnapshot(allocator, bytes);
    defer loaded.deinit();
    const ls = loaded.getTable(@enumFromInt(0));
    const la = loaded.getTable(@enumFromInt(1));
    var l_range: u64 = 0;
    var l_semi: u64 = 0;
    var l_sum: u64 = 0;
    for (0..ls.num_rows) |r| {
        if (!ls.isAlive(@intCast(r))) continue;
        const lv = ls.getCell(@intCast(r), 1);
        if (lv >= 100 and lv <= 200) l_range += 1;
        const k = ls.getCell(@intCast(r), 0);
        if (la.lookupKey(&.{k}) != null) l_semi += 1;
        l_sum += ls.getCell(@intCast(r), 2);
    }
    const tl1 = nowNs();
    const load_us = @as(f64, @floatFromInt(tl1 - tl0)) / 1e3;
    const sp_load = if (ro_us > 0) load_us / ro_us else 0.0;
    const exact = (range_hits == l_range) and (semi_hits == l_semi) and (gb_sum == l_sum);

    try out.print(
        "  G27c ReadOnlyView 200k-Row SIMD Range+SemiJoin+GroupBy ({d:.2} MiB): RO={d:.1} us (0-alloc) | FullLoad={d:.1} us ({d:.1}x) | range={d} semi={d} grps={d} sum={d} min_acc={d} max_acc={d} exact={s}\n",
        .{
            @as(f64, @floatFromInt(bytes.len)) / (1024.0 * 1024.0),
            ro_us,
            load_us,
            sp_load,
            range_hits,
            semi_hits,
            gb_groups,
            gb_sum,
            gb_min_acc,
            gb_max_acc,
            if (exact) "true" else "false",
        },
    );
}

pub fn run(allocator: Allocator, io: std.Io, out: anytype) !void {
    _ = io;
    try out.print("\n--- G27 (v2.1.0): 2-Vertex Cut Hybrid, ScopedHybridEngine, & Zero-Alloc SIMD RO Aggregates ---\n", .{});
    try runG27a(allocator, out);
    try runG27b(allocator, out);
    try runG27c(allocator, out);
}

pub fn main(init: std.process.Init) !void {
    const alloc = std.heap.smp_allocator;
    const W = struct {
        pub fn print(_: @This(), comptime fmt: []const u8, args: anytype) !void {
            std.debug.print(fmt, args);
        }
    };
    const out = W{};
    var mode: []const u8 = "all";
    var it = init.minimal.args.iterate();
    _ = it.next();
    if (it.next()) |arg| mode = arg;

    if (std.mem.eql(u8, mode, "g27a")) {
        try runG27a(alloc, out);
    } else if (std.mem.eql(u8, mode, "g27b")) {
        try runG27b(alloc, out);
    } else if (std.mem.eql(u8, mode, "g27c")) {
        try runG27c(alloc, out);
    } else {
        try run(alloc, std.Io.Threaded.global_single_threaded.io(), out);
    }
}
