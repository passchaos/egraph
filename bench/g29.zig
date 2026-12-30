//! G29 (`v2.3.0`) Paired ReleaseFast Benchmarks:
//!   - G29a: Multi-Root + Pareto `(cost, resource)` Hybrid `k = 3` Exact Extractor (`64L+1×(6×4 Cyc)`
//!     & `256L+4×(6×4 Cyc)`, 3 roots: dual top heads `(logits, kv_out)` + intermediate backprop
//!     `grad_W1`, `1T` vs `4T` parallel determinism & tight-budget `extractHybridBudgeted`)!
//!   - G29b: Parallel `ParallelPool` `ReadOnlyView` `EGRPH05` Compressed-Space Queries (`1T` vs `4T`
//!     vs `8T` zero-alloc `scanRangeParallel` + `semiJoinParallel` + `groupBySortedSummaryParallel`
//!     on 2,000,000-row & 200,000-row `Sched` + `Allow` tables)!
//!   - G29c: Zero-Copy 16-Delta `ReadOnlyDeltaChain` (200k-row `EGRPH05` base + `16` SHA-256-chained
//!     `EGRPH04` deltas) — cryptographic chain verify + parallel SIMD range + Group-By + 1-call
//!     `compactDeltaChainToV5` vs full load+apply!

const std = @import("std");
const Allocator = std.mem.Allocator;
const eg = @import("egraph");

const Id = eg.Id;
const NoAnalysis = eg.NoAnalysis;
const EGraph = eg.EGraph;
const DynNode = eg.dsl.DynNode;
const rel = eg.relational;
const extract_hybrid = eg.extract_hybrid;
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

const DynResCost = struct {
    pub const Cost = f64;
    costs: []const f64,
    res: []const u64,
    pub fn nodeCost(self: *const DynResCost, node: *const DynNode) f64 {
        return if (node.op < self.costs.len) self.costs[node.op] else 1.0;
    }
    pub fn nodeResource(self: *const DynResCost, node: *const DynNode) u64 {
        return if (node.op < self.res.len) self.res[node.op] else 1;
    }
};

/// Builds a 0-articulation, 0-2-cut 3-Highway multi-root ML training graph (`logits`, `kv_out`,
/// and intermediate backprop `grad_W1`) with `num_pockets` embedded 6×4 dense cyclic pockets
/// AND Pareto `(fast/heavy vs slow/light)` kernel choices along every corridor segment!
fn build3HighwayMultiRootTrainingGraph(
    allocator: Allocator,
    total_layers: usize,
    num_pockets: usize,
) !struct { eg: EGraph(DynNode, NoAnalysis), roots: [3]Id } {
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
    var grad_w1: Id = a;

    for (0..num_pockets) |pk| {
        for (0..seg_layers) |li| {
            salt += 1;
            const na = try g.add(mkDyn(1, salt, &.{a})); // slow/light
            if ((li % 8) == 0) {
                salt += 1;
                const na_fast = try g.add(mkDyn(4, salt, &.{a})); // fast/heavy Pareto trade-off!
                _ = try g.union_(na, na_fast);
            }
            salt += 1;
            const nb = try g.add(mkDyn(1, salt, &.{b}));
            salt += 1;
            const nc = try g.add(mkDyn(1, salt, &.{c}));
            a = na;
            b = nb;
            c = nc;
        }
        if (pk == 0) {
            salt += 1;
            grad_w1 = try g.add(mkDyn(5, salt, &.{a}));
        }

        // Dense cyclic 3-highway pocket (6x4 = 24 classes, mutual cycles!)
        var mesh: [24]Id = undefined;
        for (0..4) |col| {
            salt += 1;
            const ch: [2]Id = switch (col) {
                0 => .{ a, b },
                1 => .{ b, c },
                2 => .{ c, a },
                else => .{ a, c },
            };
            mesh[col] = try g.add(mkDyn(2, salt, &ch));
        }
        for (1..6) |row| {
            for (0..4) |col| {
                salt += 1;
                const p0 = mesh[(row - 1) * 4 + col];
                const p1 = mesh[(row - 1) * 4 + ((col + 1) % 4)];
                const base = try g.add(mkDyn(2, salt, &.{ p0, p1 }));
                if (col == 0 or col == 2) {
                    salt += 1;
                    const alt = try g.add(mkDyn(4, salt, &.{ p0, p1 }));
                    _ = try g.union_(base, alt);
                }
                mesh[row * 4 + col] = base;
            }
        }
        // Directed back-edge cycles inside the pocket
        for (0..3) |col| {
            salt += 1;
            const cyc = try g.add(mkDyn(3, salt, &.{ mesh[4 * 4 + col], mesh[5 * 4 + ((col + 1) % 4)] }));
            _ = try g.union_(mesh[col], cyc);
        }
        a = mesh[5 * 4 + 0];
        b = mesh[5 * 4 + 1];
        c = mesh[5 * 4 + 2];
    }

    for (0..seg_layers) |li| {
        salt += 1;
        const na = try g.add(mkDyn(1, salt, &.{a}));
        if ((li % 8) == 0) {
            salt += 1;
            const na_fast = try g.add(mkDyn(4, salt, &.{a}));
            _ = try g.union_(na, na_fast);
        }
        salt += 1;
        const nb = try g.add(mkDyn(1, salt, &.{b}));
        salt += 1;
        const nc = try g.add(mkDyn(1, salt, &.{c}));
        a = na;
        b = nb;
        c = nc;
    }

    salt += 1;
    const logits = try g.add(mkDyn(5, salt, &.{ a, b }));
    salt += 1;
    const kv_out = try g.add(mkDyn(5, salt, &.{ b, c }));
    _ = try g.rebuild();
    return .{ .eg = g, .roots = .{ logits, kv_out, grad_w1 } };
}

fn buildBenchDb(allocator: Allocator, num_rows: usize, num_groups: u32) !struct { db: rel.Database, t_sched: usize, t_allow: usize } {
    var db = rel.Database.init(allocator);
    errdefer db.deinit();
    const t_sched = try db.addTable(.{ .name = "Sched", .arity = 3, .n_keys = 2, .merge = .min });
    const t_allow = try db.addTable(.{ .name = "Allow", .arity = 1, .n_keys = 1, .merge = .keep_old });

    const per_group: u32 = @intCast(num_rows / num_groups);
    const aligns = [_]u32{ 64, 128, 256, 512, 1024, 4096, 16384, 65536 };

    for (0..num_groups) |g| {
        const gu: u32 = @intCast(g);
        if ((gu & 3) == 0) _ = try db.insert(t_allow, &.{gu});
        for (0..per_group) |j| {
            const ju: u32 = @intCast(j);
            const lat: u32 = 10 + ((gu * 17 + ju * 13) % 500);
            const aln: u32 = aligns[(gu + ju) & 7];
            _ = try db.insert(t_sched, &.{ gu, lat, aln });
        }
    }
    _ = try db.rebuild();
    return .{ .db = db, .t_sched = @intFromEnum(t_sched), .t_allow = @intFromEnum(t_allow) };
}

pub fn run(gpa: Allocator, _: std.Io, out: anytype) !void {
    try out.print("\n--- G29 (v2.3.0): Multi-Root Pareto Hybrid k<=3 + Parallel ReadOnlyView EGRPH05 + 16-Delta Chain ---\n", .{});

    // =========================================================================
    // G29a: Multi-Root + Pareto (cost, resource) Hybrid k = 3 (1T vs 4T)
    // =========================================================================
    {
        // op 0=leaf, 1=slow/light (cost=4.0, res=2), 2=pocket_base (cost=3.0, res=4),
        // 3=cycle_alt (cost=15.0, res=20), 4=fast/heavy (cost=1.2, res=10), 5=head (cost=1.0, res=1)
        const pool4 = try ParallelPool.init(gpa, 4);
        defer pool4.deinit();
        const costs = [_]f64{ 1.0, 4.0, 3.0, 15.0, 1.2, 1.0 };
        const res_w = [_]u64{ 1, 2, 4, 20, 10, 1 };
        const cf = DynResCost{ .costs = &costs, .res = &res_w };

        // 1) 64L + 1x(6x4 Cyc) 3-root training graph
        {
            var g = try build3HighwayMultiRootTrainingGraph(gpa, 64, 1);
            defer g.eg.deinit();
            const t0 = nowNs();
            var p1 = try extract_hybrid.extractHybridPareto(DynNode, NoAnalysis, DynResCost, gpa, &g.eg, &cf, &g.roots, .{});
            const t1 = nowNs();
            var p4 = try extract_hybrid.extractHybridPareto(DynNode, NoAnalysis, DynResCost, gpa, &g.eg, &cf, &g.roots, .{ .pool = pool4 });
            const t2 = nowNs();
            defer p1.deinit(gpa);
            defer p4.deinit(gpa);
            if (!p1.is_exact or !p4.is_exact or p1.points.len != p4.points.len) return error.G29ParetoMismatch;
            const mid = p1.points[p1.points.len / 2];
            const t3 = nowNs();
            var bud = try extract_hybrid.extractHybridBudgeted(DynNode, NoAnalysis, DynResCost, gpa, &g.eg, &cf, &g.roots, .{
                .max_resource_budget = mid.resource,
                .pool = pool4,
            });
            const t4 = nowNs();
            defer bud.dag.deinit(gpa);
            try out.print(
                "G29a.Multi-Root Pareto Hybrid 64L (3R, {d} cls, k3={d}):  1T {d:6.2} ms | 4T {d:6.2} ms | budgeted {d:5.2} ms (pts={d}, exact={}, cost={d:.1}..{d:.1})\n",
                .{
                    g.eg.classCount(),
                    p1.stats.three_vertex_cuts,
                    @as(f64, @floatFromInt(t1 - t0)) / 1e6,
                    @as(f64, @floatFromInt(t2 - t1)) / 1e6,
                    @as(f64, @floatFromInt(t4 - t3)) / 1e6,
                    p1.points.len,
                    p1.is_exact,
                    p1.points[p1.points.len - 1].cost,
                    p1.points[0].cost,
                },
            );
        }

        // 2) 256L + 4x(6x4 Cyc) 3-root deep training graph
        {
            var g = try build3HighwayMultiRootTrainingGraph(gpa, 256, 4);
            defer g.eg.deinit();
            const t0 = nowNs();
            var p1 = try extract_hybrid.extractHybridPareto(DynNode, NoAnalysis, DynResCost, gpa, &g.eg, &cf, &g.roots, .{});
            const t1 = nowNs();
            var p4 = try extract_hybrid.extractHybridPareto(DynNode, NoAnalysis, DynResCost, gpa, &g.eg, &cf, &g.roots, .{ .pool = pool4 });
            const t2 = nowNs();
            defer p1.deinit(gpa);
            defer p4.deinit(gpa);
            if (!p1.is_exact or !p4.is_exact or p1.points.len != p4.points.len) return error.G29ParetoMismatch;
            const ms1 = @as(f64, @floatFromInt(t1 - t0)) / 1e6;
            const ms4 = @as(f64, @floatFromInt(t2 - t1)) / 1e6;
            try out.print(
                "G29a.Multi-Root Pareto Hybrid 256L (3R, {d} cls, k3={d}): 1T {d:6.2} ms | 4T {d:6.2} ms ({d:.2}x) (pts={d}, exact={}, cost={d:.1}..{d:.1})\n",
                .{
                    g.eg.classCount(),
                    p1.stats.three_vertex_cuts,
                    ms1,
                    ms4,
                    ms1 / @max(ms4, 1e-6),
                    p1.points.len,
                    p1.is_exact,
                    p1.points[p1.points.len - 1].cost,
                    p1.points[0].cost,
                },
            );
        }
    }

    // =========================================================================
    // G29b: Parallel ReadOnlyView EGRPH05 Queries (200k & 2M rows, 1T vs 4T vs 8T)
    // =========================================================================
    for ([_]struct { label: []const u8, rows: usize, groups: u32, iters: usize }{
        .{ .label = "200k", .rows = 200_000, .groups = 1_000, .iters = 10 },
        .{ .label = "2M  ", .rows = 2_000_000, .groups = 10_000, .iters = 5 },
    }) |cfg| {
        var b = try buildBenchDb(gpa, cfg.rows, cfg.groups);
        defer b.db.deinit();

        const v5 = blk: {
            const p_save = try ParallelPool.init(gpa, 8);
            defer p_save.deinit();
            break :blk try snap.saveDatabaseSnapshotEgrph05(gpa, &b.db, .{ .merkle_sha256 = true, .pool = p_save });
        };
        defer gpa.free(v5);
        const view = try ro_mod.ReadOnlyView.open(v5, .{ .verify_sha256 = false });
        const ts = view.table(b.t_sched).?;
        const ta = view.table(b.t_allow).?;

        const runQueries = struct {
            fn go(t_s: *const ro_mod.TableView, t_a: *const ro_mod.TableView, p: ?*ParallelPool, iters: usize) struct { ms: f64, rc: u64, sj: u64, sum: u64 } {
                // 1 fair warmup pass for every thread count (1T / 4T / 8T)
                _ = t_s.scanRangeParallel(1, 100, 200, p);
                var rc: u64 = 0;
                var sj: u64 = 0;
                var gsum: u64 = 0;
                const t0 = nowNs();
                for (0..iters) |_| {
                    rc = t_s.scanRangeParallel(1, 100, 200, p);
                    sj = ro_mod.ReadOnlySemiJoin.countAllParallel(t_s, 0, t_a, 0, p);
                    const gs = t_s.groupBySortedSummaryParallel(0, 1, p);
                    gsum = gs.total_sum;
                }
                const dt = nowNs() - t0;
                return .{ .ms = @as(f64, @floatFromInt(dt)) / @as(f64, @floatFromInt(iters)) / 1e6, .rc = rc, .sj = sj, .sum = gsum };
            }
        }.go;

        const r1 = runQueries(ts, ta, null, cfg.iters);
        const r4 = blk: {
            const p4 = try ParallelPool.init(gpa, 4);
            defer p4.deinit();
            break :blk runQueries(ts, ta, p4, cfg.iters);
        };
        const r8 = blk: {
            const p8 = try ParallelPool.init(gpa, 8);
            defer p8.deinit();
            break :blk runQueries(ts, ta, p8, cfg.iters);
        };
        if (r1.rc != r4.rc or r1.rc != r8.rc or r1.sj != r8.sj or r1.sum != r8.sum) return error.G29ParallelRoMismatch;

        try out.print(
            "G29b.Parallel RO EGRPH05 ({s} rows, {d:4.2} MiB):          1T {d:6.3} ms | 4T {d:6.3} ms | 8T {d:6.3} ms ({d:.2}x 8T; rc={d}, sj={d})\n",
            .{
                cfg.label,
                @as(f64, @floatFromInt(v5.len)) / (1024.0 * 1024.0),
                r1.ms,
                r4.ms,
                r8.ms,
                r1.ms / @max(r8.ms, 1e-6),
                r8.rc,
                r8.sj,
            },
        );
    }

    // =========================================================================
    // G29c: Zero-Copy 16-Delta ReadOnlyDeltaChain (200k EGRPH05 + 16 EGRPH04) + Compact
    // =========================================================================
    {
        const pool8 = try ParallelPool.init(gpa, 8);
        defer pool8.deinit();
        var b = try buildBenchDb(gpa, 200_000, 1_000);
        defer b.db.deinit();
        const base_v5 = try snap.saveDatabaseSnapshotEgrph05(gpa, &b.db, .{ .merkle_sha256 = true, .pool = pool8 });
        defer gpa.free(base_v5);

        var deltas: [16][]u8 = undefined;
        var built_d: usize = 0;
        defer for (deltas[0..built_d]) |d| gpa.free(d);
        var prev: []const u8 = base_v5;
        var total_delta_bytes: usize = 0;

        for (0..16) |d| {
            var marker = try snap.captureDeltaBase(gpa, &b.db, prev);
            defer marker.deinit(gpa);
            const du: u32 = @intCast(d);
            // Each session appends 32 rows, updates 8 existing rows, and deletes 4 rows!
            for (0..32) |j| {
                const ju: u32 = @intCast(j);
                _ = try b.db.insert(@enumFromInt(b.t_sched), &.{ du * 10 + (ju % 10), 120 + (ju * 3) % 70, 256 });
            }
            for (0..8) |j| {
                const ju: u32 = @intCast(j);
                _ = try b.db.insert(@enumFromInt(b.t_sched), &.{ du, 10 + ((du * 17 + ju * 13) % 500), 64 });
            }
            for (0..4) |j| {
                const ju: u32 = @intCast(j);
                _ = b.db.deleteKey(@enumFromInt(b.t_sched), &.{ 500 + du * 4 + ju, 10 + (((500 + du * 4 + ju) * 17) % 500) });
            }
            _ = try b.db.rebuild();
            deltas[d] = try snap.saveDatabaseDeltaSnapshot(gpa, &b.db, &marker, .{});
            built_d += 1;
            total_delta_bytes += deltas[d].len;
            prev = deltas[d];
        }

        var dslices: [16][]const u8 = undefined;
        for (0..16) |i| dslices[i] = deltas[i];

        // Measure zero-copy open (verifying all 16 SHA-256 links!) + 8T range + group-by
        const t0 = nowNs();
        const chain = try ro_mod.ReadOnlyDeltaChain.open(base_v5, &dslices, .{ .verify_sha256 = true, .pool = pool8 });
        const t1 = nowNs();
        const rc = chain.scanRangeCountParallel(b.t_sched, 1, 100, 200, pool8);
        const g0 = chain.groupByKeyAgg(b.t_sched, 0, 1, 0).?;
        const t2 = nowNs();

        // Measure 1-call `compactDeltaChainToV5`
        const t3 = nowNs();
        const compacted = try snap.compactDeltaChainToV5(gpa, base_v5, &dslices, .{ .merkle_sha256 = true, .pool = pool8 });
        const t4 = nowNs();
        defer gpa.free(compacted);

        // Verify parity against compacted snapshot
        const ro_c = try ro_mod.ReadOnlyView.open(compacted, .{ .verify_sha256 = true, .pool = pool8 });
        if (ro_c.table(b.t_sched).?.scanRangeParallel(1, 100, 200, pool8) != rc) return error.G29ChainCompactMismatch;

        try out.print(
            "G29c.16-Delta Chain (200k v5 + {d:.1} KiB log):           open+verify {d:5.3} ms | 8T query {d:5.3} ms | compactV5 {d:5.3} ms (rc={d}, g0_cnt={d})\n",
            .{
                @as(f64, @floatFromInt(total_delta_bytes)) / 1024.0,
                @as(f64, @floatFromInt(t1 - t0)) / 1e6,
                @as(f64, @floatFromInt(t2 - t1)) / 1e6,
                @as(f64, @floatFromInt(t4 - t3)) / 1e6,
                rc,
                g0.count,
            },
        );
    }
}
