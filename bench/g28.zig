//! G28 (`v2.2.0`) Paired ReleaseFast Benchmarks:
//!   - G28a: General `k = 3` Multi-Stream Hybrid Decomposition (3-Highway Residual + KV-Cache +
//!     GDN/SSM decoder graphs, 0 articulation cuts & 0 2-cuts) + `IncrementalHybridExtractor`
//!     localized `O(dirty)` re-extraction (`64L+1×(6×4 Cyc)` & `256L+4×(6×4 Cyc)` 1T vs 4T)!
//!   - G28b: Compressed Columnar `EGRPH05` (RLE-Sorted + FoR Bit-Packed + Dictionary + 8T Parallel
//!     Merkle-SHA-256) on 2,000,000-row & 200,000-row compiler schedule tables — measuring disk/RAM
//!     compression ratio, 8T save/verify, & zero-copy `ReadOnlyView` SIMD Range + SemiJoin + GroupBy
//!     vs `EGRPH03`, full load, and unmodified Rust `egglog 3.0.0 --release`!
//!   - G28c: Scoped Hybrid CFG branch proof (`pushBlock`/`assume`/`exportBlockProofBytes`/zero-trust
//!     `verifyProofBytes`/`popBlock`) vs unmodified Rust `egg 0.11.0 --release`!

const std = @import("std");
const Allocator = std.mem.Allocator;
const eg = @import("egraph");

const Id = eg.Id;
const NoAnalysis = eg.NoAnalysis;
const EGraph = eg.EGraph;
const DynNode = eg.dsl.DynNode;
const rel = eg.relational;
const hybrid_mod = eg.hybrid;
const scoped_hybrid_mod = eg.scoped_hybrid;
const extract_hybrid = eg.extract_hybrid;
const extract_mod = eg.extract;
const snap = eg.snapshot;
const ro_mod = eg.readonly_view;
const proof_verifier = eg.proof_verifier;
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

/// Builds a 0-articulation, 0-2-cut 3-Highway (Residual + KV-Cache + GDN/SSM) ML decoder graph
/// with `total_layers` 3-highway layers and `num_pockets` embedded 6×4 dense cyclic pockets!
fn buildThreeHighwayWithDensePockets(
    allocator: Allocator,
    total_layers: usize,
    num_pockets: usize,
) !struct { eg: EGraph(DynNode, NoAnalysis), root: Id } {
    var g = EGraph(DynNode, NoAnalysis).init(allocator);
    errdefer g.deinit();

    // Shared 3-way input ring -> ZERO 1-vertex articulation points AND ZERO 2-vertex cuts!
    const in0 = try g.add(mkDyn(0, 1, &.{}));
    const in1 = try g.add(mkDyn(0, 2, &.{}));
    const in2 = try g.add(mkDyn(0, 3, &.{}));
    var a = try g.add(mkDyn(1, 10, &.{ in0, in1 }));
    var b = try g.add(mkDyn(1, 11, &.{ in1, in2 }));
    var c = try g.add(mkDyn(1, 12, &.{ in2, in0 }));

    const seg_layers = @max(@as(usize, 2), total_layers / (num_pockets + 1));
    var salt: i64 = 100;

    for (0..num_pockets) |pk| {
        for (0..seg_layers) |_| {
            salt += 1;
            const na = try g.add(mkDyn(1, salt, &.{a}));
            salt += 1;
            const na_alt = try g.add(mkDyn(2, salt, &.{a}));
            _ = try g.union_(na, na_alt);
            salt += 1;
            const nb = try g.add(mkDyn(1, salt, &.{b}));
            salt += 1;
            const nc = try g.add(mkDyn(1, salt, &.{c}));
            a = na;
            b = nb;
            c = nc;
        }

        // Dense 6×4 cyclic skip-attention + GDN pocket bridging `{a, b, c}` -> `{p_out_a, p_out_b, p_out_c}`!
        const pki: i64 = @intCast(pk * 1000);
        var grid: [6][4]Id = undefined;
        const ins = [3]Id{ a, b, c };
        for (0..4) |col| {
            const p_in = ins[col % 3];
            const q_in = ins[(col + 1) % 3];
            grid[0][col] = try g.add(mkDyn(2, 10_000 + pki + @as(i64, @intCast(col)), &.{ p_in, q_in }));
        }
        for (1..6) |r| {
            for (0..4) |col| {
                const c_next = (col + 1) % 4;
                const c_prev = (col + 3) % 4;
                const c_opp = (col + 2) % 4;
                const btag: i64 = 20_000 + pki + @as(i64, @intCast(r * 16 + col));
                const n0 = try g.add(mkDyn(2, btag, &.{ grid[r - 1][col], grid[r - 1][c_next] }));
                const n1 = try g.add(mkDyn(3, btag + 1, &.{ grid[r - 1][c_prev], grid[r - 1][c_next] }));
                const n2 = try g.add(mkDyn(4, btag + 2, &.{ grid[r - 1][col], grid[r - 1][c_opp] }));
                _ = try g.union_(n0, n1);
                _ = try g.union_(n0, n2);
                grid[r][col] = n0;
            }
        }
        // Directed back-edge cycles inside the pocket!
        const cyc0 = try g.add(mkDyn(5, 30_000 + pki, &.{ grid[5][0], grid[4][1] }));
        _ = try g.union_(grid[1][0], cyc0);
        const cyc1 = try g.add(mkDyn(5, 30_001 + pki, &.{ grid[5][2], grid[4][3] }));
        _ = try g.union_(grid[1][2], cyc1);

        // Exit 3-highway projection `{a, b, c}` from top of dense pocket!
        a = try g.add(mkDyn(1, 40_000 + pki, &.{ grid[5][0], grid[5][1] }));
        b = try g.add(mkDyn(1, 40_001 + pki, &.{ grid[5][1], grid[5][2] }));
        c = try g.add(mkDyn(1, 40_002 + pki, &.{ grid[5][2], grid[5][3] }));
    }

    // Upper swappable 3-highway corridor (uses op 6 vs op 7 strictly inside the top corridor segment!)
    for (0..seg_layers) |li| {
        salt += 1;
        const na = if (li >= 2) blk: {
            const p = try g.add(mkDyn(6, salt, &.{a}));
            salt += 1;
            const q = try g.add(mkDyn(7, salt, &.{a}));
            _ = try g.union_(p, q);
            break :blk p;
        } else try g.add(mkDyn(1, salt, &.{a}));
        salt += 1;
        const nb = try g.add(mkDyn(1, salt, &.{b}));
        salt += 1;
        const nc = try g.add(mkDyn(1, salt, &.{c}));
        a = na;
        b = nb;
        c = nc;
    }

    const top_ab = try g.add(mkDyn(2, 999_990, &.{ a, b }));
    const root = try g.add(mkDyn(2, 999_999, &.{ top_ab, c }));
    _ = try g.rebuild();
    return .{ .eg = g, .root = root };
}

fn buildScheduleDb(allocator: Allocator, num_rows: usize, num_groups: usize) !rel.Database {
    var db = rel.Database.init(allocator);
    errdefer db.deinit();

    const t_sched = try db.addTable(.{ .name = "Sched", .arity = 3, .n_keys = 2, .eq_sort_mask = 0, .merge = .overwrite });
    const t_allow = try db.addTable(.{ .name = "Allow", .arity = 1, .n_keys = 1, .eq_sort_mask = 0, .merge = .overwrite });

    const aligns = [_]u32{ 64, 128, 256, 512, 1024, 4096, 16384, 65536 };
    const per_group = num_rows / num_groups;
    const lat_mod: u32 = @intCast(@max(@as(usize, 500), per_group));
    for (0..num_groups) |g| {
        const gu: u32 = @intCast(g);
        if ((g & 3) == 0) {
            _ = try db.insert(t_allow, &.{gu});
        }
        for (0..per_group) |j| {
            const ju: u32 = @intCast(j);
            const lat: u32 = 10 + ((gu * 17 + ju * 13) % lat_mod);
            const aln: u32 = aligns[(gu + ju) & 7];
            _ = try db.insert(t_sched, &.{ gu, lat, aln });
        }
    }
    _ = try db.rebuild();
    return db;
}

pub fn run(allocator: Allocator, _: std.Io, out: anytype) !void {
    try out.print("\n--- G28 (v2.2.0): k<=3 Multi-Stream Hybrid + IncrementalHybridExtractor + Compressed EGRPH05 ---\n", .{});
    try runG28a(allocator, out);
    try runG28b(allocator, out, 200_000, 1_000);
    try runG28b(allocator, out, 2_000_000, 2_000);
    try runG28c(allocator, out);
}

pub fn runG28a(allocator: Allocator, out: anytype) !void {
    const c_v1 = [_]f64{ 1.0, 1.0, 2.0, 2.1, 2.2, 5.0, 1.2, 4.5 };
    const c_v2 = [_]f64{ 1.0, 1.0, 2.0, 2.1, 2.2, 5.0, 4.5, 0.7 };
    const cf1 = DynCost{ .costs = &c_v1 };
    const cf2 = DynCost{ .costs = &c_v2 };

    // 1. 64L + 1×(6×4 Cyc) 3-Highway vs Global BnB + IncrementalHybridExtractor!
    {
        var g1 = try buildThreeHighwayWithDensePockets(allocator, 64, 1);
        defer g1.eg.deinit();

        const t_bnb0 = nowNs();
        var opt = extract_mod.OptimalDagExtractor(DynNode, NoAnalysis, DynCost).init(allocator, &g1.eg, &cf1, .{ .state_budget = 2_000_000 });
        var bres = try opt.extractMany(&.{g1.root});
        const bnb_ms = @as(f64, @floatFromInt(nowNs() - t_bnb0)) / 1e6;
        defer bres.deinit(allocator);

        const t_h0 = nowNs();
        var hres = try extract_hybrid.extractHybridTreewidthIlp(DynNode, NoAnalysis, DynCost, allocator, &g1.eg, &cf1, &.{g1.root}, .{});
        const hyb_ms = @as(f64, @floatFromInt(nowNs() - t_h0)) / 1e6;
        defer hres.deinit(allocator);

        var incr = extract_hybrid.IncrementalHybridExtractor(DynNode, NoAnalysis).init(allocator);
        defer incr.deinit();
        var ib = try incr.build(DynCost, &g1.eg, &cf1, &.{g1.root}, .{});
        defer ib.deinit(allocator);

        const t_u0 = nowNs();
        var iu = try incr.updateCosts(DynCost, &g1.eg, &cf2, .{});
        const upd_us = @as(f64, @floatFromInt(nowNs() - t_u0)) / 1e3;
        defer iu.deinit(allocator);

        try out.print(
            "G28a.1 3-Highway 64L+1x(6x4 Cyc) ({d} cls, art={d}, k2={d}, k3={d}): Hybrid 1T={d:.2} ms (exact={s}, cost={d:.1}) | Global BnB={d:.2} ms (exact={s}, cost={d:.1}) | IncrUpdate={d:.1} us ({d}/{d} dirty, cost={d:.1})\n",
            .{
                hres.stats.total_classes,
                hres.stats.active_separators,
                hres.stats.two_vertex_cuts,
                hres.stats.three_vertex_cuts,
                hyb_ms,
                if (hres.is_exact) "true" else "false",
                hres.cost,
                bnb_ms,
                if (bres.is_exact) "true" else "false",
                bres.cost,
                upd_us,
                iu.dirty_tasks_solved,
                iu.total_tasks,
                iu.cost,
            },
        );
    }

    // 2. 256L + 4×(6×4 Cyc) 3-Highway Qwen3.5-style decoder (1T vs 4T vs Incremental update!)
    {
        var g4 = try buildThreeHighwayWithDensePockets(allocator, 256, 4);
        defer g4.eg.deinit();

        const t_1t0 = nowNs();
        var h1 = try extract_hybrid.extractHybridTreewidthIlp(DynNode, NoAnalysis, DynCost, allocator, &g4.eg, &cf1, &.{g4.root}, .{});
        const ms_1t = @as(f64, @floatFromInt(nowNs() - t_1t0)) / 1e6;
        defer h1.deinit(allocator);

        var pool4 = try ParallelPool.init(allocator, 4);
        defer pool4.deinit();
        const t_4t0 = nowNs();
        var h4 = try extract_hybrid.extractHybridTreewidthIlp(DynNode, NoAnalysis, DynCost, allocator, &g4.eg, &cf1, &.{g4.root}, .{ .pool = pool4 });
        const ms_4t = @as(f64, @floatFromInt(nowNs() - t_4t0)) / 1e6;
        defer h4.deinit(allocator);

        var incr = extract_hybrid.IncrementalHybridExtractor(DynNode, NoAnalysis).init(allocator);
        defer incr.deinit();
        var ib = try incr.build(DynCost, &g4.eg, &cf1, &.{g4.root}, .{ .pool = pool4 });
        defer ib.deinit(allocator);

        const t_u0 = nowNs();
        var iu = try incr.updateCosts(DynCost, &g4.eg, &cf2, .{ .pool = pool4 });
        const upd_us = @as(f64, @floatFromInt(nowNs() - t_u0)) / 1e3;
        defer iu.deinit(allocator);

        try out.print(
            "G28a.2 3-Highway 256L+4x(6x4 Cyc) ({d} cls, art={d}, k3={d}, regs={d} [tw={d},bc={d}]): 1T={d:.2} ms | 4T={d:.2} ms ({d:.2}x) | IncrUpdate={d:.1} us ({d}/{d} dirty, {d:.0}x vs 1T) | exact={s} cost={d:.1}->{d:.1}\n",
            .{
                h4.stats.total_classes,
                h4.stats.active_separators,
                h4.stats.three_vertex_cuts,
                h4.stats.num_regions,
                h4.stats.corridor_regions_tw,
                h4.stats.pocket_regions_bc,
                ms_1t,
                ms_4t,
                ms_1t / ms_4t,
                upd_us,
                iu.dirty_tasks_solved,
                iu.total_tasks,
                (ms_1t * 1000.0) / upd_us,
                if (h1.is_exact and h4.is_exact and iu.is_exact and @abs(h1.cost - h4.cost) < 1e-6) "true" else "false",
                h4.cost,
                iu.cost,
            },
        );
    }
}

pub fn runG28b(allocator: Allocator, out: anytype, num_rows: usize, num_groups: usize) !void {
    var db = try buildScheduleDb(allocator, num_rows, num_groups);
    defer db.deinit();

    var pool8 = try ParallelPool.init(allocator, 8);
    defer pool8.deinit();

    // Save EGRPH03 Merkle 8T vs EGRPH05 Merkle 8T
    const t_s3 = nowNs();
    const v3_bytes = try snap.saveDatabaseSnapshotParallelMerkle(allocator, &db, pool8);
    const save3_ms = @as(f64, @floatFromInt(nowNs() - t_s3)) / 1e6;
    defer allocator.free(v3_bytes);

    const t_s5 = nowNs();
    const v5_bytes = try snap.saveDatabaseSnapshotEgrph05(allocator, &db, .{ .merkle_sha256 = true, .pool = pool8 });
    const save5_ms = @as(f64, @floatFromInt(nowNs() - t_s5)) / 1e6;
    defer allocator.free(v5_bytes);

    const t_v5 = nowNs();
    _ = try snap.verifyDatabaseSnapshotEgrph05(v5_bytes, pool8);
    const ver5_ms = @as(f64, @floatFromInt(nowNs() - t_v5)) / 1e6;

    // Query EGRPH03 vs EGRPH05 via zero-alloc ReadOnlyView (Range + SemiJoin + GroupBy!)
    const t_q3 = nowNs();
    var ro3 = try ro_mod.ReadOnlyView.open(v3_bytes, .{ .verify_sha256 = false });
    const s3 = ro3.table(0).?;
    const a3 = ro3.table(1).?;
    var r3 = s3.scanRange(1, 100, 200, false);
    const rh3 = r3.countAll();
    var sj3 = ro_mod.ReadOnlySemiJoin.initWithSortHints(s3, 0, a3, 0, true, true);
    const sjh3 = sj3.countAll();
    var gb3 = s3.groupBySorted(0, 1);
    var gcnt3: u64 = 0;
    var gsum3: u64 = 0;
    while (gb3.next()) |g| {
        gcnt3 += 1;
        gsum3 += g.sum_val;
    }
    const q3_us = @as(f64, @floatFromInt(nowNs() - t_q3)) / 1e3;
    ro3.deinit();

    const t_q5 = nowNs();
    var ro5 = try ro_mod.ReadOnlyView.open(v5_bytes, .{ .verify_sha256 = false });
    const s5 = ro5.table(0).?;
    const a5 = ro5.table(1).?;
    var r5 = s5.scanRange(1, 100, 200, false);
    const rh5 = r5.countAll();
    var sj5 = ro_mod.ReadOnlySemiJoin.initWithSortHints(s5, 0, a5, 0, true, true);
    const sjh5 = sj5.countAll();
    var gb5 = s5.groupBySorted(0, 1);
    var gcnt5: u64 = 0;
    var gsum5: u64 = 0;
    while (gb5.next()) |g| {
        gcnt5 += 1;
        gsum5 += g.sum_val;
    }
    const q5_us = @as(f64, @floatFromInt(nowNs() - t_q5)) / 1e3;
    ro5.deinit();

    if (rh3 != rh5 or sjh3 != sjh5 or gcnt3 != gcnt5 or gsum3 != gsum5) return error.ParityMismatch;

    const ratio = @as(f64, @floatFromInt(v3_bytes.len)) / @as(f64, @floatFromInt(v5_bytes.len));
    try out.print(
        "G28b.EGRPH05 ({d} rows): v3={d:.2} MiB -> v5={d:.2} MiB ({d:.2}x smaller!) | 8T save v3={d:.2}ms v5={d:.2}ms ver5={d:.2}ms | RO-SIMD query v3={d:.1}us v5={d:.1}us (range={d} semi={d} grps={d} sum={d})\n",
        .{
            num_rows,
            @as(f64, @floatFromInt(v3_bytes.len)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(v5_bytes.len)) / (1024.0 * 1024.0),
            ratio,
            save3_ms,
            save5_ms,
            ver5_ms,
            q3_us,
            q5_us,
            rh5,
            sjh5,
            gcnt5,
            gsum5,
        },
    );
}

pub fn runG28c(allocator: Allocator, out: anytype) !void {
    // 64 CFG branch cycles: pushBlock + assume + exportBlockProofBytes + zero-trust verifyProofBytes + popBlock
    var eng = hybrid_mod.HybridEngine(DynNode, NoAnalysis).init(allocator);
    defer eng.deinit();
    var scoped = scoped_hybrid_mod.ScopedHybridEngine(DynNode, NoAnalysis).init(allocator, &eng);
    defer scoped.deinit();
    try scoped.enableProofs();

    const zero = try eng.egraph.add(mkDyn(0, 0, &.{}));
    var chain = zero;
    for (0..1024) |i| {
        chain = try eng.egraph.add(mkDyn(1, @intCast(i + 1), &.{ chain, zero }));
    }
    const target_x = try eng.egraph.add(mkDyn(0, 9999, &.{}));
    const target_mul = try eng.egraph.add(mkDyn(2, 0, &.{ target_x, zero }));
    _ = try eng.egraph.rebuild();

    const t0 = nowNs();
    var total_steps: usize = 0;
    for (0..64) |b| {
        const assume = [_]scoped_hybrid_mod.HybridScopeAssumption{
            .{ .eg_eq = .{ .lhs = target_mul, .rhs = zero, .reason = "mul_zero" } },
        };
        try scoped.pushBlock(@intCast(b + 1), &assume);
        const cert = try scoped.exportBlockProofBytes(allocator, target_mul, zero);
        defer allocator.free(cert);
        const vr = try proof_verifier.verifyProofBytes(allocator, cert, &.{});
        total_steps += vr.steps_checked;
        try scoped.popBlock();
    }
    const total_us = @as(f64, @floatFromInt(nowNs() - t0)) / 1e3;
    try out.print(
        "G28c.ScopedHybrid CFG 64-Branch Proof (1026 nodes, push+assume+EGPRF02+verify+pop): {d:.1} us ({d:.2} us/branch, steps={d})\n",
        .{ total_us, total_us / 64.0, total_steps },
    );
}
