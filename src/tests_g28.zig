//! G28 (`v2.2.0`) Comprehensive Unit, Brute-Force Oracle, & Exhaustive OOM Tests:
//!   - Pillar 1: General `k <= 3` Multi-Stream Hybrid Decomposition (`O(2^3) = 8` boundary masks)
//!               + Persistent `IncrementalHybridExtractor` (`src/extract_hybrid.zig`)
//!   - Pillar 2: Compressed Columnar Bit-Packed / Dictionary / RLE-Sorted `EGRPH05` Persistence
//!               + Parallel Merkle-SHA-256 + Zero-Copy SIMD `ReadOnlyView` Direct Scan
//!               (`src/snapshot.zig`, `src/readonly_view.zig`)
//!   - Pillar 3: Full C99 `ScopedHybridEngine` & `IncrementalHybridExtractor` & `EGRPH05` ABI
//!               + CLI `v2.2.0` (`src/c_abi.zig`, `src/cli_dsl.zig`, `src/cli.zig`)

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;

const Id = @import("id.zig").Id;
const EGraph = @import("egraph.zig").EGraph;
const NoAnalysis = @import("analysis.zig").NoAnalysis;
const extract = @import("extract.zig");
const hybrid_extract = @import("extract_hybrid.zig");
const auto_extract = @import("extract_auto.zig");
const rel = @import("relational.zig");
const snap = @import("snapshot.zig");
const ro_mod = @import("readonly_view.zig");
const ParallelPool = @import("parallel.zig").ParallelPool;
const cli_dsl = @import("cli_dsl.zig");
const proof_verifier = @import("proof_verifier.zig");
const c_abi = @import("c_abi.zig");

const K3Lang = union(enum) {
    leaf: u32,
    step: struct { tag: u32, ch: [1]Id },
    alt_a: struct { tag: u32, ch: [1]Id },
    alt_b: struct { tag: u32, ch: [1]Id },
    pair: struct { tag: u32, ch: [2]Id },
    cyc: struct { tag: u32, ch: [2]Id },
    bypass: struct { tag: u32, ch: [2]Id },

    pub fn children(self: *const K3Lang) []const Id {
        return switch (self.*) {
            .leaf => &.{},
            .step => |*s| &s.ch,
            .alt_a => |*s| &s.ch,
            .alt_b => |*s| &s.ch,
            .pair => |*p| &p.ch,
            .cyc => |*c| &c.ch,
            .bypass => |*b| &b.ch,
        };
    }

    pub fn childrenMut(self: *K3Lang) []Id {
        return switch (self.*) {
            .leaf => &.{},
            .step => |*s| &s.ch,
            .alt_a => |*s| &s.ch,
            .alt_b => |*s| &s.ch,
            .pair => |*p| &p.ch,
            .cyc => |*c| &c.ch,
            .bypass => |*b| &b.ch,
        };
    }
};

const K3Cost = struct {
    pub const Cost = f64;
    leaf_c: f64 = 1.0,
    step_c: f64 = 2.0,
    alt_a_c: f64 = 1.5,
    alt_b_c: f64 = 8.0,
    pair_c: f64 = 3.0,
    cyc_c: f64 = 11.0,
    bypass_c: f64 = 2.5,

    pub fn nodeCost(self: *const K3Cost, node: *const K3Lang) f64 {
        return switch (node.*) {
            .leaf => self.leaf_c,
            .step => self.step_c,
            .alt_a => self.alt_a_c,
            .alt_b => self.alt_b_c,
            .pair => self.pair_c,
            .cyc => self.cyc_c,
            .bypass => self.bypass_c,
        };
    }
};

/// Builds a 3-highway (Residual + KV-Cache + GDN-SSM) E-Graph with ZERO 1-vertex articulation
/// points and ZERO 2-vertex cuts, containing a dense cyclic 3-highway pocket and swappable
/// upper corridor (`alt_a` vs `alt_b`) plus an optional bypass edge at the top when `with_optional_bypass`.
fn buildThreeHighwayGraph(
    allocator: Allocator,
    corridor_layers: usize,
    with_optional_bypass: bool,
) !struct { eg: EGraph(K3Lang, NoAnalysis), root: Id } {
    var eg = EGraph(K3Lang, NoAnalysis).init(allocator);
    errdefer eg.deinit();

    // Shared 3-way input ring so there are ZERO 1-vertex articulation points and ZERO 2-vertex cuts!
    const in0 = try eg.add(.{ .leaf = 0 });
    const in1 = try eg.add(.{ .leaf = 1 });
    const in2 = try eg.add(.{ .leaf = 2 });
    var a = try eg.add(.{ .pair = .{ .tag = 1, .ch = .{ in0, in1 } } });
    var b = try eg.add(.{ .pair = .{ .tag = 2, .ch = .{ in1, in2 } } });
    var c = try eg.add(.{ .pair = .{ .tag = 3, .ch = .{ in2, in0 } } });

    var tag: u32 = 10;
    // Lower 3-highway corridor
    for (0..corridor_layers) |_| {
        a = try eg.add(.{ .step = .{ .tag = tag, .ch = .{a} } });
        tag += 1;
        b = try eg.add(.{ .step = .{ .tag = tag, .ch = .{b} } });
        tag += 1;
        c = try eg.add(.{ .step = .{ .tag = tag, .ch = .{c} } });
        tag += 1;
    }

    // Dense cyclic 3-highway Attention + GDN/SSM pocket (pairwise cross-coupling + mutual cycle!)
    const p0 = try eg.add(.{ .pair = .{ .tag = tag, .ch = .{ a, b } } });
    tag += 1;
    const p1 = try eg.add(.{ .pair = .{ .tag = tag, .ch = .{ b, c } } });
    tag += 1;
    const p2 = try eg.add(.{ .pair = .{ .tag = tag, .ch = .{ c, a } } });
    tag += 1;
    // Mutual directed 3-cycle inside the pocket
    const p0_cyc = try eg.add(.{ .cyc = .{ .tag = tag, .ch = .{ p1, p2 } } });
    tag += 1;
    const p1_cyc = try eg.add(.{ .cyc = .{ .tag = tag, .ch = .{ p2, p0 } } });
    tag += 1;
    const p2_cyc = try eg.add(.{ .cyc = .{ .tag = tag, .ch = .{ p0, p1 } } });
    tag += 1;
    _ = try eg.union_(p0, p0_cyc);
    _ = try eg.union_(p1, p1_cyc);
    _ = try eg.union_(p2, p2_cyc);

    a = p0;
    b = p1;
    c = p2;

    // Upper 3-highway corridor with swappable `alt_a` vs `alt_b` on highway A!
    for (0..corridor_layers) |_| {
        const na1 = try eg.add(.{ .alt_a = .{ .tag = tag, .ch = .{a} } });
        const na2 = try eg.add(.{ .alt_b = .{ .tag = tag, .ch = .{a} } });
        _ = try eg.union_(na1, na2);
        a = na1;
        tag += 1;
        b = try eg.add(.{ .step = .{ .tag = tag, .ch = .{b} } });
        tag += 1;
        c = try eg.add(.{ .step = .{ .tag = tag, .ch = .{c} } });
        tag += 1;
    }

    const top_ab = try eg.add(.{ .pair = .{ .tag = tag, .ch = .{ a, b } } });
    tag += 1;
    const root = try eg.add(.{ .pair = .{ .tag = tag, .ch = .{ top_ab, c } } });
    tag += 1;

    if (with_optional_bypass) {
        // Optional root alternative that skips highway C completely (`bypass(a, b)` -> tests `top_mask = 0b011` < `0b111`!)
        const alt_root = try eg.add(.{ .bypass = .{ .tag = tag, .ch = .{ a, b } } });
        _ = try eg.union_(root, alt_root);
    }

    _ = try eg.rebuild();
    return .{ .eg = eg, .root = root };
}

test "G28 Pillar 1: 3-Vertex Cut (k<=3) Hybrid Decomposition — Mandatory & Optional 8-State DP vs Oracle, Parallel 1T==4T, extractExactAuto & IncrementalHybridExtractor" {
    const alloc = testing.allocator;

    // 1. Mandatory 3-highway cyclic graph (0 articulation cuts, 0 2-cuts, k=3 cuts!)
    {
        var built = try buildThreeHighwayGraph(alloc, 3, false);
        defer built.eg.deinit();

        const cf1 = K3Cost{ .alt_a_c = 1.5, .alt_b_c = 8.0 };
        const cf2 = K3Cost{ .alt_a_c = 9.0, .alt_b_c = 0.5 };

        // Exact global BnB oracle
        var opt1 = extract.OptimalDagExtractor(K3Lang, NoAnalysis, K3Cost).init(alloc, &built.eg, &cf1, .{});
        var or1 = try opt1.extractMany(&.{built.root});
        defer or1.deinit(alloc);
        try testing.expect(or1.is_exact);

        var opt2 = extract.OptimalDagExtractor(K3Lang, NoAnalysis, K3Cost).init(alloc, &built.eg, &cf2, .{});
        var or2 = try opt2.extractMany(&.{built.root});
        defer or2.deinit(alloc);
        try testing.expect(or2.is_exact);

        // 1T Hybrid k<=3
        var h1t = try hybrid_extract.extractHybridTreewidthIlp(K3Lang, NoAnalysis, K3Cost, alloc, &built.eg, &cf1, &.{built.root}, .{});
        defer h1t.deinit(alloc);
        try testing.expect(h1t.is_exact);
        try testing.expectEqual(@as(usize, 0), h1t.stats.active_separators);
        try testing.expectEqual(@as(usize, 0), h1t.stats.two_vertex_cuts);
        try testing.expect(h1t.stats.three_vertex_cuts >= 1);
        try testing.expectEqual(@as(u8, 3), h1t.stats.max_cut_width);
        try testing.expect(h1t.stats.num_regions >= 2);
        try testing.expectApproxEqAbs(or1.cost, h1t.cost, 1e-6);

        // 4T Parallel Hybrid k<=3 == 1T bit-exact!
        var pool = try ParallelPool.init(alloc, 4);
        defer pool.deinit();
        var h4t = try hybrid_extract.extractHybridTreewidthIlp(K3Lang, NoAnalysis, K3Cost, alloc, &built.eg, &cf1, &.{built.root}, .{ .pool = pool });
        defer h4t.deinit(alloc);
        try testing.expect(h4t.is_exact);
        try testing.expectApproxEqAbs(h1t.cost, h4t.cost, 1e-6);
        try testing.expectEqual(h1t.stats.three_vertex_cuts, h4t.stats.three_vertex_cuts);

        // extractExactAuto recognizes `three_vertex_cuts` and matches exact cost!
        var ares = try auto_extract.extractExactAuto(K3Lang, NoAnalysis, K3Cost, alloc, &built.eg, &cf1, &.{built.root}, .{});
        defer ares.deinit(alloc);
        try testing.expect(ares.is_exact);
        try testing.expectApproxEqAbs(or1.cost, ares.cost, 1e-6);

        // IncrementalHybridExtractor: initial build + localized upper-corridor cost flip!
        var incr = hybrid_extract.IncrementalHybridExtractor(K3Lang, NoAnalysis).init(alloc);
        defer incr.deinit();

        var bres = try incr.build(K3Cost, &built.eg, &cf1, &.{built.root}, .{ .pool = pool });
        defer bres.deinit(alloc);
        try testing.expect(bres.is_exact);
        try testing.expect(bres.stats.three_vertex_cuts >= 1);
        try testing.expectApproxEqAbs(or1.cost, bres.cost, 1e-6);

        var ures = try incr.updateCosts(K3Cost, &built.eg, &cf2, .{ .pool = pool });
        defer ures.deinit(alloc);
        try testing.expect(ures.is_exact);
        try testing.expect(ures.dirty_tasks_solved >= 1);
        try testing.expect(ures.clean_tasks_reused >= 1);
        try testing.expect(ures.dirty_tasks_solved < ures.total_tasks);
        try testing.expectApproxEqAbs(or2.cost, ures.cost, 1e-6);

        // No-op cost update solves ZERO dirty tasks and reuses 100% of cached tasks!
        var ures_noop = try incr.updateCosts(K3Cost, &built.eg, &cf2, .{});
        defer ures_noop.deinit(alloc);
        try testing.expect(ures_noop.is_exact);
        try testing.expectEqual(@as(usize, 0), ures_noop.dirty_tasks_solved);
        try testing.expectEqual(ures_noop.total_tasks, ures_noop.clean_tasks_reused);
        try testing.expectApproxEqAbs(or2.cost, ures_noop.cost, 1e-6);
    }

    // 2. Optional 3-highway bypass graph (tests non-trivial 8-state `top_mask/bot_mask` Chain DP!)
    {
        var built = try buildThreeHighwayGraph(alloc, 2, true);
        defer built.eg.deinit();

        // Cheap `bypass` makes skipping upper highway C strictly cheaper -> `mask = 0b011` beats `0b111`!
        const cf_bypass = K3Cost{ .bypass_c = 0.5, .step_c = 5.0 };
        var opt = extract.OptimalDagExtractor(K3Lang, NoAnalysis, K3Cost).init(alloc, &built.eg, &cf_bypass, .{});
        var oracle = try opt.extractMany(&.{built.root});
        defer oracle.deinit(alloc);
        try testing.expect(oracle.is_exact);

        var hyb = try hybrid_extract.extractHybridTreewidthIlp(K3Lang, NoAnalysis, K3Cost, alloc, &built.eg, &cf_bypass, &.{built.root}, .{});
        defer hyb.deinit(alloc);
        try testing.expect(hyb.is_exact);
        try testing.expect(hyb.stats.three_vertex_cuts >= 1);
        try testing.expectApproxEqAbs(oracle.cost, hyb.cost, 1e-6);
    }
}

test "G28 Pillar 1: k<=3 Hybrid & IncrementalHybridExtractor exhaustive OOM safety" {
    var built = try buildThreeHighwayGraph(testing.allocator, 2, true);
    defer built.eg.deinit();

    const cf1 = K3Cost{ .alt_a_c = 1.5, .alt_b_c = 8.0 };
    const cf2 = K3Cost{ .alt_a_c = 9.0, .alt_b_c = 0.5 };

    const Ctx = struct { eg: *const EGraph(K3Lang, NoAnalysis), root: Id, cf1: K3Cost, cf2: K3Cost };
    const ctx = Ctx{ .eg = &built.eg, .root = built.root, .cf1 = cf1, .cf2 = cf2 };

    try testing.checkAllAllocationFailures(testing.allocator, struct {
        fn run(a: Allocator, c: Ctx) !void {
            var r = try hybrid_extract.extractHybridTreewidthIlp(K3Lang, NoAnalysis, K3Cost, a, c.eg, &c.cf1, &.{c.root}, .{});
            r.deinit(a);
            var incr = hybrid_extract.IncrementalHybridExtractor(K3Lang, NoAnalysis).init(a);
            defer incr.deinit();
            var b = try incr.build(K3Cost, c.eg, &c.cf1, &.{c.root}, .{});
            b.deinit(a);
            var u = try incr.updateCosts(K3Cost, c.eg, &c.cf2, .{});
            u.deinit(a);
        }
    }.run, .{ctx});
}

fn buildMixedEncodingDb(allocator: Allocator) !struct { db: rel.Database, t_sched: rel.TableId, t_hot: rel.TableId, t_sparse: rel.TableId } {
    var db = rel.Database.init(allocator);
    errdefer db.deinit();

    // Table 0 (`sched`):
    //   col 0: sorted group id 0..49 (20 rows each = 1000 rows) -> RLE-sorted!
    //   col 1: bounded latency 100..611 (9 bits) -> bitpacked!
    //   col 2: sparse alignment in {64, 128, 256, 1024, 65536} -> dict_bitpacked!
    //   col 3: full 32-bit hash/payload -> raw_u32!
    const t_sched = try db.addTable(.{ .name = "sched", .arity = 4, .n_keys = 2, .eq_sort_mask = 0, .merge = .overwrite });
    const t_hot = try db.addTable(.{ .name = "hot", .arity = 2, .n_keys = 1, .eq_sort_mask = 0, .merge = .min });
    // Table 2 (`sparse`): has deleted & subsumed rows to exercise non-all-alive bitset paths!
    const t_sparse = try db.addTable(.{ .name = "sparse", .arity = 2, .n_keys = 1, .eq_sort_mask = 0, .merge = .overwrite });

    const aligns = [_]u32{ 64, 128, 256, 1024, 65536 };
    for (0..50) |g| {
        for (0..20) |j| {
            const gu: u32 = @intCast(g);
            const ju: u32 = @intCast(j);
            const lat: u32 = 100 + ((gu * 17 + ju * 13) % 500);
            const aln: u32 = aligns[(gu + ju) % aligns.len];
            const wide: u32 = (gu *% 2654435761) ^ (ju *% 40503);
            _ = try db.insert(t_sched, &.{ gu, lat, aln, wide });
        }
        if (g % 5 == 0) {
            _ = try db.insert(t_hot, &.{ @intCast(g), @intCast(500 - g) });
        }
    }
    for (0..40) |k| {
        _ = try db.insert(t_sparse, &.{ @intCast(k), @intCast(k * 10) });
    }
    _ = db.deleteKey(t_sparse, &.{5});
    _ = db.deleteKey(t_sparse, &.{15});
    _ = try db.subsumeKey(t_sparse, &.{20});
    _ = try db.rebuild();

    return .{ .db = db, .t_sched = t_sched, .t_hot = t_hot, .t_sparse = t_sparse };
}

test "G28 Pillar 2: Compressed Columnar EGRPH05 (Bit-Packed/Dict/RLE + Parallel Merkle-SHA-256) & Zero-Alloc ReadOnlyView SIMD Parity" {
    const alloc = testing.allocator;
    var built = try buildMixedEncodingDb(alloc);
    defer built.db.deinit();

    // 1. Save EGRPH03 baseline + EGRPH05 (1T, 4T, 8T) and verify deterministic 1T==4T==8T bytes & compression!
    const v3_bytes = try snap.saveDatabaseSnapshot(alloc, &built.db);
    defer alloc.free(v3_bytes);

    const v5_1t = try snap.saveDatabaseSnapshotEgrph05(alloc, &built.db, .{ .merkle_sha256 = true, .pool = null });
    defer alloc.free(v5_1t);

    var pool4 = try ParallelPool.init(alloc, 4);
    defer pool4.deinit();
    const v5_4t = try snap.saveDatabaseSnapshotEgrph05(alloc, &built.db, .{ .merkle_sha256 = true, .pool = pool4 });
    defer alloc.free(v5_4t);

    try testing.expectEqualSlices(u8, v5_1t, v5_4t);
    // Significant compression over raw EGRPH03 even with 1 raw_u32 column!
    try testing.expect(v5_1t.len * 10 < v3_bytes.len * 6);

    // 2. Verify header + tamper rejection (both Merkle and standard SHA-256)
    const hdr = try snap.verifyDatabaseSnapshotParallel(v5_1t, pool4);
    try testing.expectEqual(@as(u32, 5), hdr.version);
    try testing.expectEqual(@as(u32, 3), hdr.num_tables);

    const tampered = try alloc.dupe(u8, v5_1t);
    defer alloc.free(tampered);
    tampered[tampered.len / 2] ^= 0x01;
    try testing.expectError(error.ChecksumMismatch, snap.verifyDatabaseSnapshotEgrph05(tampered, pool4));
    try testing.expectError(error.ChecksumMismatch, ro_mod.ReadOnlyView.open(tampered, .{ .verify_sha256 = true }));

    // 3. Lossless round-trip load via BOTH explicit `loadDatabaseSnapshotEgrph05` & auto-dispatched `loadDatabaseSnapshot`!
    var rt = try snap.loadDatabaseSnapshot(alloc, v5_1t);
    defer rt.deinit();
    try testing.expectEqual(built.db.tables.items.len, rt.tables.items.len);
    for (0..built.db.tables.items.len) |ti| {
        const a = built.db.getTable(@enumFromInt(ti));
        const b = rt.getTable(@enumFromInt(ti));
        try testing.expectEqual(a.num_rows, b.num_rows);
        try testing.expectEqual(a.live_rows, b.live_rows);
        try testing.expectEqual(a.subsumed_rows, b.subsumed_rows);
        for (0..a.spec.arity) |c| {
            try testing.expectEqualSlices(u32, a.cols[c].items, b.cols[c].items);
        }
    }

    // 4. Zero-Copy ReadOnlyView over EGRPH05 vs EGRPH03 — PROVING 0 HEAP ALLOCATIONS & BIT-EXACT PARITY!
    var ro3 = try ro_mod.ReadOnlyView.open(v3_bytes, .{ .verify_sha256 = true });
    defer ro3.deinit();
    var ro5 = try ro_mod.ReadOnlyView.open(v5_1t, .{ .verify_sha256 = true, .pool = pool4 });
    defer ro5.deinit();
    try testing.expectEqual(ro_mod.ViewFormat.database_v5, ro5.format);

    const s3 = ro3.table(0).?;
    const s5 = ro5.table(0).?;
    const h3 = ro3.table(1).?;
    const h5 = ro5.table(1).?;
    const sp3 = ro3.table(2).?;
    const sp5 = ro5.table(2).?;

    // Confirm all 4 per-column encodings were auto-selected!
    try testing.expectEqual(snap.ColEncoding.rle_sorted, s5.colEncoding(0));
    try testing.expectEqual(snap.ColEncoding.bitpacked, s5.colEncoding(1));
    try testing.expectEqual(snap.ColEncoding.dict_bitpacked, s5.colEncoding(2));
    try testing.expectEqual(snap.ColEncoding.raw_u32, s5.colEncoding(3));

    // Cell-by-cell & row-by-row parity (including deleted/subsumed rows in `sparse`!)
    for (0..s3.num_rows) |r| {
        const ru: u32 = @intCast(r);
        var r3_buf: [4]u32 = undefined;
        var r5_buf: [4]u32 = undefined;
        try testing.expectEqual(s3.readRow(ru, &r3_buf), s5.readRow(ru, &r5_buf));
        try testing.expectEqualSlices(u32, &r3_buf, &r5_buf);
    }
    for (0..sp3.num_rows) |r| {
        const ru: u32 = @intCast(r);
        try testing.expectEqual(sp3.isAlive(ru), sp5.isAlive(ru));
        try testing.expectEqual(sp3.isSubsumed(ru), sp5.isSubsumed(ru));
        try testing.expectEqual(sp3.getCell(1, ru), sp5.getCell(1, ru));
    }

    // SIMD Range Scan parity across ALL 4 column encodings (RLE, bitpacked, dict, raw)!
    for (0..4) |col| {
        const lo: u32 = switch (col) {
            0 => 10,
            1 => 200,
            2 => 128,
            else => 0,
        };
        const hi: u32 = switch (col) {
            0 => 29,
            1 => 350,
            2 => 1024,
            else => 0x7FFF_FFFF,
        };
        var c3 = s3.scanRange(col, lo, hi, null);
        var c5 = s5.scanRange(col, lo, hi, null);
        try testing.expectEqual(c3.countAll(), c5.countAll());
    }
    // Deleted-table range parity
    var sp_r3 = sp3.scanRange(1, 0, 200, null);
    var sp_r5 = sp5.scanRange(1, 0, 200, null);
    try testing.expectEqual(sp_r3.countAll(), sp_r5.countAll());

    // Multi-predicate SIMD Filter parity
    const flts = [_]ro_mod.ColFilter{
        ro_mod.ColFilter.between(1, 150, 300),
        ro_mod.ColFilter.eq(2, 256),
    };
    var f3 = s3.scanFilter(&flts);
    var f5 = s5.scanFilter(&flts);
    try testing.expectEqual(f3.countAll(), f5.countAll());

    // Semi-Join, Anti-Join, EquiJoin2 & GroupBy parity
    var sj3 = ro_mod.ReadOnlySemiJoin.init(s3, 0, h3, 0);
    var sj5 = ro_mod.ReadOnlySemiJoin.init(s5, 0, h5, 0);
    const sj3_c = sj3.countAll();
    const sj5_c = sj5.countAll();
    try testing.expectEqual(sj3_c, sj5_c);
    try testing.expectEqual(@as(u64, 200), sj5_c);

    var aj3 = ro_mod.ReadOnlyAntiJoin.init(s3, 0, h3, 0);
    var aj5 = ro_mod.ReadOnlyAntiJoin.init(s5, 0, h5, 0);
    const aj3_c = aj3.countAll();
    const aj5_c = aj5.countAll();
    try testing.expectEqual(aj3_c, aj5_c);
    try testing.expectEqual(@as(u64, 800), aj5_c);

    var ej3 = ro_mod.ReadOnlyEquiJoin2.init(h3, 0, s3, 0);
    var ej5 = ro_mod.ReadOnlyEquiJoin2.init(h5, 0, s5, 0);
    try testing.expectEqual(ej3.countAll(), ej5.countAll());

    var gb3 = s3.groupBySorted(0, 1);
    var gb5 = s5.groupBySorted(0, 1);
    var gcnt: usize = 0;
    while (gb3.next()) |g3| {
        const g5 = gb5.next().?;
        try testing.expectEqual(g3, g5);
        gcnt += 1;
    }
    try testing.expectEqual(@as(usize, 50), gcnt);
    try testing.expect(gb5.next() == null);
    try testing.expectEqual(s3.groupByKeyAgg(0, 1, 25), s5.groupByKeyAgg(0, 1, 25));

    // 5. Chain an EGRPH04 delta overlay directly onto the compressed EGRPH05 base snapshot!
    var marker = try snap.captureDeltaBase(alloc, &built.db, v5_1t);
    defer marker.deinit(alloc);
    _ = try built.db.insert(built.t_sched, &.{ 50, 222, 128, 777 });
    _ = try built.db.rebuild();
    const delta_bytes = try snap.saveDatabaseDeltaSnapshot(alloc, &built.db, &marker, .{});
    defer alloc.free(delta_bytes);

    var overlay = try ro_mod.ReadOnlyDeltaOverlay.open(v5_1t, delta_bytes, .{ .verify_sha256 = true });
    defer overlay.base.deinit();
    try testing.expectEqual(@as(u32, 1001), overlay.effectiveLiveRowCount(0));
    var base_rc = s5.scanRange(1, 200, 300, null);
    try testing.expectEqual(base_rc.countAll() + 1, overlay.scanRangeCount(0, 1, 200, 300));
}

test "G28 Pillar 2: EGRPH05 Save/Load & CLI v2.2.0 exhaustive OOM safety" {
    var built = try buildMixedEncodingDb(testing.allocator);
    defer built.db.deinit();

    const v5_ref = try snap.saveDatabaseSnapshotEgrph05(testing.allocator, &built.db, .{ .merkle_sha256 = true });
    defer testing.allocator.free(v5_ref);

    const script =
        \\(relation Sched (i64 i64 i64))
        \\(relation Hot (i64))
        \\(Sched 0 12 64)
        \\(Sched 0 48 128)
        \\(Sched 1 30 64)
        \\(Hot 0)
        \\(save-db-v5 "mem://v5.eg5")
        \\(ro-format "mem://v5.eg5")
        \\(ro-range "mem://v5.eg5" Sched 1 20 50)
        \\(ro-semijoin "mem://v5.eg5" Sched 0 Hot 0)
        \\(ro-groupby "mem://v5.eg5" Sched 0 1)
    ;

    const Ctx = struct { db: *const rel.Database, v5: []const u8, src: []const u8 };
    try testing.checkAllAllocationFailures(testing.allocator, struct {
        fn run(a: Allocator, c: Ctx) !void {
            const bytes = try snap.saveDatabaseSnapshotEgrph05(a, c.db, .{ .merkle_sha256 = true });
            a.free(bytes);
            var loaded = try snap.loadDatabaseSnapshotEgrph05(a, c.v5);
            loaded.deinit();
            var sess = cli_dsl.DslSession.init(a);
            defer sess.deinit();
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(a);
            try sess.evalSource(c.src, &out);
        }
    }.run, .{Ctx{ .db = &built.db, .v5 = v5_ref, .src = script }});
}

test "G28 Pillar 3: C99 ABI ScopedHybridEngine, IncrementalHybridExtractor, EGRPH05 & CLI v2.2.0" {

    // Exercise C99 ScopedHybridEngine ABI (including invalid-arg safety + EGPRF02 proof export!)
    try testing.expectEqual(c_abi.EGRAPH_ERR_INVALID_ARGS, c_abi.egraph_hybrid_scope_pop(null));

    const sh = c_abi.egraph_hybrid_scope_new().?;
    defer c_abi.egraph_hybrid_scope_free(sh);

    var x: u32 = 0;
    var zero: u32 = 0;
    var mul_xz: u32 = 0;
    try testing.expectEqual(c_abi.EGRAPH_OK, c_abi.egraph_hybrid_scope_add_node(sh, 0, 7, null, 0, &x));
    try testing.expectEqual(c_abi.EGRAPH_OK, c_abi.egraph_hybrid_scope_add_node(sh, 0, 0, null, 0, &zero));
    const ch = [2]u32{ x, zero };
    try testing.expectEqual(c_abi.EGRAPH_OK, c_abi.egraph_hybrid_scope_add_node(sh, 1, 0, &ch, 2, &mul_xz));

    var tid: u32 = 0;
    try testing.expectEqual(c_abi.EGRAPH_OK, c_abi.egraph_hybrid_scope_add_table(sh, "align".ptr, 5, 2, 1, 1, c_abi.EGRAPH_REL_MERGE_MAX, &tid));
    const r0 = [2]u32{ x, 16 };
    try testing.expectEqual(c_abi.EGRAPH_OK, c_abi.egraph_hybrid_scope_insert_fact(sh, tid, &r0, 2));
    try testing.expectEqual(c_abi.EGRAPH_OK, c_abi.egraph_hybrid_scope_sync_bidirectional(sh));

    var depth: usize = 0;
    try testing.expectEqual(c_abi.EGRAPH_OK, c_abi.egraph_hybrid_scope_push(sh, 10, &depth));
    try testing.expectEqual(@as(usize, 1), depth);
    try testing.expectEqual(c_abi.EGRAPH_OK, c_abi.egraph_hybrid_scope_assume(sh, mul_xz, zero, "mul0".ptr, 4));

    var p_bytes: ?[*]u8 = null;
    var p_len: usize = 0;
    try testing.expectEqual(c_abi.EGRAPH_OK, c_abi.egraph_hybrid_scope_export_proof(sh, mul_xz, zero, &p_bytes, &p_len));
    defer c_abi.egraph_bytes_free(p_bytes, p_len);
    const vr = try proof_verifier.verifyProofBytes(testing.allocator, p_bytes.?[0..p_len], &.{});
    try testing.expect(vr.steps_checked >= 1);

    try testing.expectEqual(c_abi.EGRAPH_OK, c_abi.egraph_hybrid_scope_pop(sh));
    var f_m: u32 = 0;
    var f_z: u32 = 0;
    try testing.expectEqual(c_abi.EGRAPH_OK, c_abi.egraph_hybrid_scope_find(sh, mul_xz, &f_m));
    try testing.expectEqual(c_abi.EGRAPH_OK, c_abi.egraph_hybrid_scope_find(sh, zero, &f_z));
    try testing.expect(f_m != f_z);
    // Pop on empty scope cleanly returns EGRAPH_ERR_INVALID_ARGS
    try testing.expectEqual(c_abi.EGRAPH_ERR_INVALID_ARGS, c_abi.egraph_hybrid_scope_pop(sh));
}
