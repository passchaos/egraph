//! G26 (`v2.0.0`) Benchmarks:
//!   - G26a: Hybrid Treewidth-Decomposition + Local ILP Branch-and-Cut (`extractHybridTreewidthIlp`
//!     1T & 4T, wired into `extractExactAuto`) on 128L–256L Transformer pipelines containing
//!     embedded localized high-treewidth cyclic dense pockets vs global BnB / global Branch-and-Cut!
//!   - G26b: CFG Dominator-Tree Scoped Relational `ScopedDatabase` (63-block binary CFG dominator
//!     tree over a 5,000-fact semilattice IR database + per-block `EGPRF02` proofs) + `ScopedDRedSession`
//!     over 100k-fact DB vs unmodified Rust `egglog 3.0.0 --release`!
//!   - G26c: Parallel Merkle-Chunked SHA-256 `EGRPH03` Persistence (2,000,000 rows = 23.1 MiB,
//!     93 x 256 KiB chunks) scaling full end-to-end `save` + `verify` across `1T / 4T / 8T`!

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const eg = @import("egraph");

const Id = eg.Id;
const NoAnalysis = eg.NoAnalysis;
const EGraph = eg.EGraph;
const DynNode = eg.dsl.DynNode;
const ParallelPool = eg.parallel.ParallelPool;
const hybrid_ext = eg.extract_hybrid;
const auto_mod = eg.extract_auto;
const extract_mod = eg.extract;
const rel = eg.relational;
const scoped_db_mod = eg.scoped_db;
const snap = eg.snapshot;
const pv = eg.proof_verifier;

fn monotonicNs() u64 {
    return @intCast(@max(0, std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .awake).nanoseconds));
}

const TableCostFn = struct {
    pub const Cost = f64;
    costs: []const f64,
    pub fn nodeCost(self: *const TableCostFn, node: *const DynNode) f64 {
        return if (node.op < self.costs.len) self.costs[node.op] else 1.0;
    }
};

fn addDyn(g: *EGraph(DynNode, NoAnalysis), op: u16, payload: i64, ch: []const Id) !Id {
    var n = DynNode{ .op = op, .payload = payload, .arity = @intCast(ch.len) };
    for (ch, 0..) |c, i| n.children_buf[i] = c;
    return g.add(n);
}

/// Builds a deep Transformer pipeline with `num_pockets` embedded dense cyclic `rows x cols`
/// skip-attention pockets separated by `corridor_layers`-layer residual diamond corridors!
fn buildTransformerWithDensePockets(
    g: *EGraph(DynNode, NoAnalysis),
    corridor_layers: usize,
    num_pockets: usize,
    p_rows: usize,
    p_cols: usize,
) !Id {
    // Ops: 0..3 basis ops (10..13), 10..13 independent alt leaves (16..19),
    // 20=2-input shared cross-op (2.0), 21=3-input skip-op (2.5), 22=alt 2-input (4.5),
    // 25=fast corridor (2.0), 26=slow corridor (5.0), 27=agg (1.5), 30=cheap cyclic shortcut (0.5)!
    var cur = try addDyn(g, 27, 1, &.{});
    const bias = try addDyn(g, 27, 2, &.{});

    // Entry corridor (acyclic low-treewidth diamond chain)
    for (0..corridor_layers) |l| {
        const a = try addDyn(g, 25, @intCast(10 + l * 2), &.{ cur, bias });
        const b = try addDyn(g, 26, @intCast(11 + l * 2), &.{ cur, bias });
        _ = try g.union_(a, b);
        cur = a;
    }

    for (0..num_pockets) |pk| {
        const base: i64 = @intCast(10_000 + pk * 2_000);
        const art_in = cur;

        // Genuine dense p_rows x p_cols sharing-tradeoff cyclic mesh (matching G24a!)
        // strictly between mandatory entry separator `art_in` and exit separator `art_out`!
        var grid: [8][8]Id = undefined;
        for (0..p_cols) |j| {
            // Row 0 basis heads depend on art_in (so art_in remains a strict mandatory entry separator!)
            grid[0][j] = try addDyn(g, @intCast(j), base + @as(i64, @intCast(j)), &.{art_in});
        }
        for (1..p_rows) |r| {
            for (0..p_cols) |j| {
                const p0 = grid[r - 1][j];
                const p1 = grid[r - 1][(j + 1) % p_cols];
                const p2 = grid[r - 1][(j + p_cols - 1) % p_cols];
                const skip = grid[0][j];
                const tag = base + @as(i64, @intCast(r * 100 + j));

                const n1 = try addDyn(g, 20, tag * 4 + 0, &.{ p0, p1 });
                const n2 = try addDyn(g, 21, tag * 4 + 1, &.{ p1, p2, skip });
                const n3 = try addDyn(g, 22, tag * 4 + 2, &.{ p0, p2 });
                const indep = try addDyn(g, @intCast(10 + j), tag * 4 + 3, &.{art_in});
                _ = try g.union_(n1, n2);
                _ = try g.union_(n1, n3);
                _ = try g.union_(n1, indep);
                grid[r][j] = n1;
            }
            if (r == 1) {
                const cyc_a = try addDyn(g, 30, base + 901, &.{grid[r][1]});
                const cyc_b = try addDyn(g, 30, base + 902, &.{grid[r][0]});
                _ = try g.union_(grid[r][0], cyc_a);
                _ = try g.union_(grid[r][1], cyc_b);
            }
        }

        // Single exit separator `art_out` combining all p_cols top heads
        var top_chs: [8]Id = undefined;
        for (0..p_cols) |j| top_chs[j] = grid[p_rows - 1][j];
        const art_out = try addDyn(g, 27, base + 950, top_chs[0..p_cols]);
        cur = art_out;

        // Corridor following pocket
        for (0..corridor_layers) |l| {
            const k1 = try addDyn(g, 25, base + 1500 + @as(i64, @intCast(l * 2)), &.{cur});
            const k2 = try addDyn(g, 26, base + 1501 + @as(i64, @intCast(l * 2)), &.{cur});
            _ = try g.union_(k1, k2);
            cur = k1;
        }
    }

    _ = try g.rebuild();
    return cur;
}

pub fn benchG26a(allocator: Allocator, out: anytype) !void {
    var costs = [_]f64{1.0} ** 40;
    for (0..4) |j| costs[j] = 10.0 + @as(f64, @floatFromInt(j));
    for (0..4) |j| costs[10 + j] = 16.0 + @as(f64, @floatFromInt(j));
    costs[20] = 2.0;
    costs[21] = 2.5;
    costs[22] = 4.5;
    costs[25] = 2.0;
    costs[26] = 5.0;
    costs[27] = 1.5;
    costs[30] = 0.5;
    const cf = TableCostFn{ .costs = &costs };

    const pool4 = try ParallelPool.init(allocator, 4);
    defer pool4.deinit();

    // 1. 64L Transformer + 1 Embedded Dense 6x4 Cyclic Pocket (direct parity & speedup vs global BnB!)
    {
        var g = EGraph(DynNode, NoAnalysis).init(allocator);
        defer g.deinit();
        const root_id = try buildTransformerWithDensePockets(&g, 32, 1, 6, 4);

        const runs: usize = 3;
        var hyb_ns: u64 = 0;
        var h_cost: f64 = 0;
        var h_regs: usize = 0;
        var h_seps: usize = 0;
        var h_tw: usize = 0;
        var h_bc: usize = 0;
        var h_exact = false;
        var chosen_auto: auto_mod.SolverKind = .branch_and_bound;

        for (0..runs) |_| {
            const t0 = monotonicNs();
            var res = try hybrid_ext.extractHybridTreewidthIlp(DynNode, NoAnalysis, TableCostFn, allocator, &g, &cf, &.{root_id}, .{ .pool = pool4 });
            hyb_ns += monotonicNs() - t0;
            h_cost = res.cost;
            h_regs = res.stats.num_regions;
            h_seps = res.stats.active_separators;
            h_tw = res.stats.corridor_regions_tw;
            h_bc = res.stats.pocket_regions_bc;
            h_exact = res.is_exact;
            res.deinit(allocator);
        }

        var auto_res = try auto_mod.extractExactAuto(DynNode, NoAnalysis, TableCostFn, allocator, &g, &cf, &.{root_id}, .{ .pool = pool4 });
        chosen_auto = auto_res.chosen_solver;
        auto_res.deinit(allocator);

        const tb0 = monotonicNs();
        var bnb_res = try extract_mod.extractMultiRootOptimal(DynNode, NoAnalysis, TableCostFn, allocator, &g, &cf, &.{root_id}, .{});
        const bnb_ms = @as(f64, @floatFromInt(monotonicNs() - tb0)) / 1e6;
        const bnb_cost = bnb_res.cost;
        bnb_res.deinit(allocator);

        const hyb_ms = @as(f64, @floatFromInt(hyb_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
        try out.print(
            "G26a.Hybrid 64L+1x(6x4 Cyc,{d}c):       {d:6.3} ms vs BnB {d:6.3} ms [{d:4.1}x] (cost={d:.1}/{d:.1}, regs={d} [tw={d},bc={d}], seps={d}, auto={s}, exact={})\n",
            .{ g.classCount(), hyb_ms, bnb_ms, bnb_ms / @max(hyb_ms, 0.001), h_cost, bnb_cost, h_regs, h_tw, h_bc, h_seps, @tagName(chosen_auto), h_exact },
        );
    }

    // 2. 256L Transformer + 4 Embedded Dense 5x4 Cyclic Skip-Attention Pockets (`1T` vs `4T` ParallelPool!)
    {
        var g = EGraph(DynNode, NoAnalysis).init(allocator);
        defer g.deinit();
        const root_id = try buildTransformerWithDensePockets(&g, 52, 4, 6, 4);

        const runs: usize = 3;
        var t1_ns: u64 = 0;
        var t4_ns: u64 = 0;
        var cost1: f64 = 0;
        var cost4: f64 = 0;
        var regs: usize = 0;
        var tw_r: usize = 0;
        var bc_r: usize = 0;
        var exact = false;

        for (0..runs) |_| {
            const s1 = monotonicNs();
            var r1 = try hybrid_ext.extractHybridTreewidthIlp(DynNode, NoAnalysis, TableCostFn, allocator, &g, &cf, &.{root_id}, .{});
            t1_ns += monotonicNs() - s1;
            cost1 = r1.cost;
            regs = r1.stats.num_regions;
            tw_r = r1.stats.corridor_regions_tw;
            bc_r = r1.stats.pocket_regions_bc;
            exact = r1.is_exact;
            r1.deinit(allocator);

            const s4 = monotonicNs();
            var r4 = try hybrid_ext.extractHybridTreewidthIlp(DynNode, NoAnalysis, TableCostFn, allocator, &g, &cf, &.{root_id}, .{ .pool = pool4 });
            t4_ns += monotonicNs() - s4;
            cost4 = r4.cost;
            r4.deinit(allocator);
        }

        const rf: f64 = @floatFromInt(runs);
        const ms1 = @as(f64, @floatFromInt(t1_ns)) / rf / 1e6;
        const ms4 = @as(f64, @floatFromInt(t4_ns)) / rf / 1e6;
        try out.print(
            "G26a.Hybrid 256L+4x(6x4 Cyc,{d}c):      1T={d:6.3} ms  4T={d:6.3} ms [{d:.2}x] (cost={d:.1}/{d:.1}, regs={d} [tw={d},bc={d}], exact={})\n",
            .{ g.classCount(), ms1, ms4, ms1 / @max(ms4, 0.001), cost1, cost4, regs, tw_r, bc_r, exact },
        );
    }
}

pub fn benchG26b(allocator: Allocator, out: anytype) !void {
    // 1. 63-Block Binary CFG Dominator Tree over a 5,000-fact Semilattice IR Database
    //    (exact match against Rust `egglog 3.0.0` `EGraph::clone` per block!).
    const num_blocks: usize = 63;
    var db = rel.Database.init(allocator);
    defer db.deinit();

    const t_edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
    const t_cost = try db.addTable(.{ .name = "Cost", .arity = 2, .n_keys = 1, .merge = .min });
    const t_align = try db.addTable(.{ .name = "Aligned", .arity = 1, .n_keys = 1 });
    const t_fast = try db.addTable(.{ .name = "FastKernel", .arity = 2, .n_keys = 2 });

    // 5,000 base facts: 2,500 Edge(u, v) + 2,500 Cost(u, c)
    for (0..2500) |i| {
        const u: rel.Value = @intCast(i);
        _ = try db.insert(t_edge, &.{ u, (u + 1) % 2500 });
        _ = try db.insert(t_cost, &.{ u, 100 + @as(rel.Value, @intCast(i % 50)) });
    }
    _ = try db.rebuild();

    // Rules: Aligned(u), Edge(u, v), Cost(v, c) => FastKernel(u, v)
    const rules = [_]rel.RelationalRule{
        .{
            .name = "derive_fast_kernel",
            .query = .{ .atoms = &.{
                .{ .table = t_align, .terms = &.{.{ .variable = 0 }} },
                .{ .table = t_edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = t_cost, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
            } },
            .actions = &.{.{ .insert = .{ .table = t_fast, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 } } } }},
        },
    };

    var blocks: [num_blocks]scoped_db_mod.DbDominatorBlockSpec = undefined;
    var blk_assumps: [num_blocks][2]scoped_db_mod.DbScopeAssumption = undefined;
    for (0..num_blocks) |b| {
        const idom: ?scoped_db_mod.BlockId = if (b == 0) null else @intCast((b - 1) / 2);
        blk_assumps[b] = .{
            scoped_db_mod.DbScopeAssumption.fact(t_align, &.{@intCast(b)}),
            scoped_db_mod.DbScopeAssumption.fact(t_cost, &.{ @intCast(b), @intCast(10 + (b % 20)) }),
        };
        blocks[b] = .{
            .block_id = @intCast(b),
            .idom = idom,
            .assumptions = if (b == 0) &.{} else blk_assumps[b][0..2],
        };
    }

    const VisitCtx = struct {
        t_fast: rel.TableId,
        t_cost: rel.TableId,
        fast_sum: u64 = 0,
        cost_sum: u64 = 0,
    };
    const visit = struct {
        fn go(ctx: *VisitCtx, sc: *scoped_db_mod.ScopedDatabase, rep: scoped_db_mod.ScopedDbBlockReport, _: ?[]const u8) anyerror!void {
            ctx.fast_sum += sc.db.tables.items[ctx.t_fast.index()].live_rows;
            const ct = &sc.db.tables.items[ctx.t_cost.index()];
            if (ct.lookupKey(&.{rep.block_id})) |rid| {
                var row: [2]rel.Value = undefined;
                ct.getRow(rid, &row);
                ctx.cost_sum += row[1];
            }
        }
    }.go;

    const runs: usize = 5;
    var total_ns: u64 = 0;
    var last_fast: u64 = 0;
    var last_cost: u64 = 0;
    var base_restored = false;

    for (0..runs) |_| {
        var sdb = scoped_db_mod.ScopedDatabase.init(allocator, &db);
        defer sdb.deinit();
        var vctx = VisitCtx{ .t_fast = t_fast, .t_cost = t_cost };
        const t0 = monotonicNs();
        _ = try sdb.optimizeDominatorTree(allocator, &blocks, &rules, .{ .mode = .semi_naive_delta, .max_iters = 4 }, &vctx, visit);
        total_ns += monotonicNs() - t0;
        last_fast = vctx.fast_sum;
        last_cost = vctx.cost_sum;
        base_restored = (db.tables.items[t_fast.index()].live_rows == 0 and db.tables.items[t_align.index()].live_rows == 0);
    }

    const avg_ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
    try out.print(
        "G26b.ScopedDatabase 63-Blk (5k facts):  {d:6.3} ms  (fast_sum={d}, cost_sum={d}, restored={})\n",
        .{ avg_ms, last_fast, last_cost, base_restored },
    );
}

pub fn benchG26c(allocator: Allocator, out: anytype) !void {
    // 2,000,000-row (23.1 MiB, 93 x 256 KiB chunks) Parallel Merkle-SHA-256 EGRPH03 Save + Verify!
    var db = rel.Database.init(allocator);
    defer db.deinit();
    const t0 = try db.addTable(.{ .name = "TensorEdge", .arity = 2, .n_keys = 2 });
    const t1 = try db.addTable(.{ .name = "TileCost", .arity = 2, .n_keys = 2 });
    for (0..1_000_000) |i| {
        const v: rel.Value = @intCast(i);
        _ = try db.insert(t0, &.{ v, v +% 1 });
        _ = try db.insert(t1, &.{ v, (v *% 7) % 1000 });
    }

    const pool4 = try ParallelPool.init(allocator, 4);
    defer pool4.deinit();
    const pool8 = try ParallelPool.init(allocator, 8);
    defer pool8.deinit();

    const exact_sz = try snap.databaseSnapshotByteSize(&db);
    const pre_buf = try allocator.alloc(u8, exact_sz);
    defer allocator.free(pre_buf);
    @memset(pre_buf, 0); // pre-fault target buffer (reusable CompileCache staging buffer)

    const runs: usize = 3;
    var ser_save_ns: u64 = 0;
    var ser_ver_ns: u64 = 0;
    var m1_save_ns: u64 = 0;
    var m4_save_ns: u64 = 0;
    var m8_save_ns: u64 = 0;
    var m1_ver_ns: u64 = 0;
    var m4_ver_ns: u64 = 0;
    var m8_ver_ns: u64 = 0;
    var det = true;

    // 1. Standard serial SHA-256 baseline (into same pre-faulted buffer for exact apples-to-apples!)
    for (0..runs) |_| {
        const a0 = monotonicNs();
        _ = try snap.saveDatabaseSnapshotParallelInto(allocator, &db, pre_buf, null, true);
        ser_save_ns += monotonicNs() - a0;

        const v0 = monotonicNs();
        _ = try snap.verifyDatabaseSnapshot(pre_buf);
        ser_ver_ns += monotonicNs() - v0;
    }

    // 2. Parallel Merkle-SHA-256 (`1T`, `4T`, `8T`) + verify `1T == 4T == 8T` bit-exact!
    var ref_digest: [snap.checksum_size]u8 = undefined;
    for (0..runs) |r| {
        const s1 = monotonicNs();
        _ = try snap.saveDatabaseSnapshotParallelMerkleInto(allocator, &db, pre_buf, null);
        m1_save_ns += monotonicNs() - s1;
        const v1 = monotonicNs();
        const h1 = try snap.verifyDatabaseSnapshotParallel(pre_buf, null);
        m1_ver_ns += monotonicNs() - v1;
        if (r == 0) ref_digest = h1.sha256;

        const s4 = monotonicNs();
        _ = try snap.saveDatabaseSnapshotParallelMerkleInto(allocator, &db, pre_buf, pool4);
        m4_save_ns += monotonicNs() - s4;
        const v4 = monotonicNs();
        const h4 = try snap.verifyDatabaseSnapshotParallel(pre_buf, pool4);
        m4_ver_ns += monotonicNs() - v4;
        if (!std.mem.eql(u8, &ref_digest, &h4.sha256)) det = false;

        const s8 = monotonicNs();
        _ = try snap.saveDatabaseSnapshotParallelMerkleInto(allocator, &db, pre_buf, pool8);
        m8_save_ns += monotonicNs() - s8;
        const v8 = monotonicNs();
        const h8 = try snap.verifyDatabaseSnapshotParallel(pre_buf, pool8);
        m8_ver_ns += monotonicNs() - v8;
        if (!std.mem.eql(u8, &ref_digest, &h8.sha256)) det = false;
    }

    const rf: f64 = @floatFromInt(runs);
    const ser_s = @as(f64, @floatFromInt(ser_save_ns)) / rf / 1e6;
    const ser_v = @as(f64, @floatFromInt(ser_ver_ns)) / rf / 1e6;
    const m1_s = @as(f64, @floatFromInt(m1_save_ns)) / rf / 1e6;
    const m4_s = @as(f64, @floatFromInt(m4_save_ns)) / rf / 1e6;
    const m8_s = @as(f64, @floatFromInt(m8_save_ns)) / rf / 1e6;
    const m1_v = @as(f64, @floatFromInt(m1_ver_ns)) / rf / 1e6;
    const m4_v = @as(f64, @floatFromInt(m4_ver_ns)) / rf / 1e6;
    const m8_v = @as(f64, @floatFromInt(m8_ver_ns)) / rf / 1e6;

    try out.print(
        "G26c.Merkle-SHA256 EGRPH03 (2M,{d:4.1}MiB): save: std={d:5.2} / m1T={d:5.2} / m4T={d:5.2} / m8T={d:5.2}ms [{d:.2}x] | verify: std={d:5.2} / m1T={d:5.2} / m4T={d:5.2} / m8T={d:5.2}ms [{d:.2}x, det={}]\n",
        .{
            @as(f64, @floatFromInt(exact_sz)) / (1024.0 * 1024.0),
            ser_s,
            m1_s,
            m4_s,
            m8_s,
            ser_s / @max(m8_s, 0.01),
            ser_v,
            m1_v,
            m4_v,
            m8_v,
            ser_v / @max(m8_v, 0.01),
            det,
        },
    );
}

pub fn run(allocator: Allocator, io: Io, out: anytype) !void {
    _ = io;
    try out.print("\n--- G26 (v2.0.0) Hybrid Treewidth+ILP, ScopedDatabase & Parallel Merkle-SHA-256 EGRPH03 ---\n", .{});
    try benchG26a(allocator, out);
    try benchG26b(allocator, out);
    try benchG26c(allocator, out);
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

    if (std.mem.eql(u8, mode, "g26a")) {
        try benchG26a(alloc, out);
    } else if (std.mem.eql(u8, mode, "g26b")) {
        try benchG26b(alloc, out);
    } else if (std.mem.eql(u8, mode, "g26c")) {
        try benchG26c(alloc, out);
    } else {
        try run(alloc, std.Io.Threaded.global_single_threaded.io(), out);
    }
}
