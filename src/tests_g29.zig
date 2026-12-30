const std = @import("std");
const Allocator = std.mem.Allocator;
const testing = std.testing;

const Id = @import("id.zig").Id;
const EGraph = @import("egraph.zig").EGraph;
const NoAnalysis = @import("analysis.zig").NoAnalysis;
const ParallelPool = @import("parallel.zig").ParallelPool;
const hybrid = @import("extract_hybrid.zig");
const rel = @import("relational.zig");
const snap = @import("snapshot.zig");
const ro = @import("readonly_view.zig");
const dsl = @import("cli_dsl.zig");

const G29Lang = union(enum) {
    leaf: u16,
    fast1: struct { tag: u16, a: Id }, // low cost, high resource
    slow1: struct { tag: u16, a: Id }, // high cost, low resource
    mid2: struct { tag: u16, a: Id, b: Id },
    cyc2: struct { tag: u16, a: Id, b: Id },
    head: struct { tag: u16, a: Id },

    pub fn children(self: *const G29Lang) []const Id {
        return switch (self.*) {
            .leaf => &.{},
            .fast1 => |*s| @as(*const [1]Id, &s.a)[0..1],
            .slow1 => |*s| @as(*const [1]Id, &s.a)[0..1],
            .mid2 => |*s| @as(*const [2]Id, @ptrCast(&s.a))[0..2],
            .cyc2 => |*s| @as(*const [2]Id, @ptrCast(&s.a))[0..2],
            .head => |*s| @as(*const [1]Id, &s.a)[0..1],
        };
    }

    pub fn childrenMut(self: *G29Lang) []Id {
        return switch (self.*) {
            .leaf => &.{},
            .fast1 => |*s| @as(*[1]Id, &s.a)[0..1],
            .slow1 => |*s| @as(*[1]Id, &s.a)[0..1],
            .mid2 => |*s| @as(*[2]Id, @ptrCast(&s.a))[0..2],
            .cyc2 => |*s| @as(*[2]Id, @ptrCast(&s.a))[0..2],
            .head => |*s| @as(*[1]Id, &s.a)[0..1],
        };
    }
};

const G29ResCost = struct {
    pub const Cost = f64;
    fast_cost: f64 = 1.5,
    slow_cost: f64 = 7.0,
    fast_res: u64 = 10,
    slow_res: u64 = 2,

    pub fn nodeCost(self: *const @This(), node: *const G29Lang) f64 {
        return switch (node.*) {
            .leaf => 1.0,
            .fast1 => self.fast_cost,
            .slow1 => self.slow_cost,
            .mid2 => 3.0,
            .cyc2 => 12.0,
            .head => 1.0,
        };
    }

    pub fn nodeResource(self: *const @This(), node: *const G29Lang) u64 {
        return switch (node.*) {
            .leaf => 1,
            .fast1 => self.fast_res,
            .slow1 => self.slow_res,
            .mid2 => 4,
            .cyc2 => 15,
            .head => 1,
        };
    }
};

const OraclePt = struct { res: u64, cost: f64 };

/// Exhaustive brute-force multi-root acyclic DAG Pareto oracle (completely independent of Hybrid!).
fn bruteForceMultiRootParetoOracle(
    allocator: Allocator,
    eg: *const EGraph(G29Lang, NoAnalysis),
    cf: *const G29ResCost,
    roots: []const Id,
    max_budget: u64,
) ![]OraclePt {
    var classes: std.ArrayList(Id) = .empty;
    defer classes.deinit(allocator);
    var map: std.AutoHashMapUnmanaged(Id, u32) = .empty;
    defer map.deinit(allocator);
    var ridxs: std.ArrayList(u32) = .empty;
    defer ridxs.deinit(allocator);

    for (roots) |r| {
        const cr = eg.find(r);
        const idx: u32 = if (map.get(cr)) |ex| ex else blk: {
            const ni: u32 = @intCast(classes.items.len);
            try map.put(allocator, cr, ni);
            try classes.append(allocator, cr);
            break :blk ni;
        };
        try ridxs.append(allocator, idx);
    }
    var h: usize = 0;
    while (h < classes.items.len) : (h += 1) {
        const cls = eg.getClass(classes.items[h]);
        for (cls.nodes.items) |*nd| {
            for (nd.children()) |ch| {
                const cc = eg.find(ch);
                if (!map.contains(cc)) {
                    const ni: u32 = @intCast(classes.items.len);
                    try map.put(allocator, cc, ni);
                    try classes.append(allocator, cc);
                }
            }
        }
    }

    const n = classes.items.len;
    const chosen = try allocator.alloc(i32, n);
    defer allocator.free(chosen);
    @memset(chosen, -1);
    const needed = try allocator.alloc(u32, n);
    defer allocator.free(needed);
    @memset(needed, 0);
    for (ridxs.items) |ri| needed[ri] += 1;
    const vis = try allocator.alloc(u8, n);
    defer allocator.free(vis);

    const Ctx = struct {
        alloc: Allocator,
        eg: *const EGraph(G29Lang, NoAnalysis),
        cf: *const G29ResCost,
        classes: []const Id,
        map: *const std.AutoHashMapUnmanaged(Id, u32),
        chosen: []i32,
        needed: []u32,
        vis: []u8,
        max_budget: u64,
        pts: std.ArrayList(OraclePt) = .empty,

        fn hasCycle(self: *@This(), start: u32, chs: []const Id) bool {
            @memset(self.vis, 0);
            var stk: [256]u32 = undefined;
            var sp: usize = 0;
            for (chs) |ch| {
                const ci = self.map.get(self.eg.find(ch)).?;
                if (ci == start) return true;
                if (self.chosen[ci] >= 0 and self.vis[ci] == 0) {
                    self.vis[ci] = 1;
                    stk[sp] = ci;
                    sp += 1;
                }
            }
            while (sp > 0) {
                sp -= 1;
                const u = stk[sp];
                const ni: usize = @intCast(self.chosen[u]);
                for (self.eg.getClass(self.classes[u]).nodes.items[ni].children()) |ch| {
                    const ci = self.map.get(self.eg.find(ch)).?;
                    if (ci == start) return true;
                    if (self.chosen[ci] >= 0 and self.vis[ci] == 0) {
                        self.vis[ci] = 1;
                        stk[sp] = ci;
                        sp += 1;
                    }
                }
            }
            return false;
        }

        fn dfs(self: *@This(), cur_res: u64, cur_cost: f64) Allocator.Error!void {
            if (cur_res > self.max_budget) return;
            var pick: ?u32 = null;
            for (0..self.classes.len) |i| {
                if (self.needed[i] > 0 and self.chosen[i] < 0) {
                    pick = @intCast(i);
                    break;
                }
            }
            if (pick == null) {
                try self.pts.append(self.alloc, .{ .res = cur_res, .cost = cur_cost });
                return;
            }
            const u = pick.?;
            const cls = self.eg.getClass(self.classes[u]);
            for (cls.nodes.items, 0..) |*nd, ni| {
                const nr = cur_res +| self.cf.nodeResource(nd);
                if (nr > self.max_budget) continue;
                if (self.hasCycle(u, nd.children())) continue;
                self.chosen[u] = @intCast(ni);
                for (nd.children()) |ch| self.needed[self.map.get(self.eg.find(ch)).?] += 1;
                try self.dfs(nr, cur_cost + self.cf.nodeCost(nd));
                for (nd.children()) |ch| self.needed[self.map.get(self.eg.find(ch)).?] -= 1;
                self.chosen[u] = -1;
            }
        }
    };

    var ctx = Ctx{
        .alloc = allocator,
        .eg = eg,
        .cf = cf,
        .classes = classes.items,
        .map = &map,
        .chosen = chosen,
        .needed = needed,
        .vis = vis,
        .max_budget = max_budget,
    };
    defer ctx.pts.deinit(allocator);
    try ctx.dfs(0, 0.0);

    std.mem.sort(OraclePt, ctx.pts.items, {}, struct {
        fn lt(_: void, a: OraclePt, b: OraclePt) bool {
            if (a.res != b.res) return a.res < b.res;
            return a.cost < b.cost;
        }
    }.lt);

    var front: std.ArrayList(OraclePt) = .empty;
    errdefer front.deinit(allocator);
    var best_c = std.math.inf(f64);
    for (ctx.pts.items) |p| {
        if (p.cost + 1e-12 < best_c) {
            best_c = p.cost;
            try front.append(allocator, p);
        }
    }
    return front.toOwnedSlice(allocator);
}

/// Builds a 3-highway (`k = 3`, 0 articulation points, 0 2-cuts!) multi-root graph with:
/// - 3 shared leaf inputs connected in a 3-ring (`art=0, k2=0`),
/// - Lower corridor with `(fast1 | slow1)` Pareto choices + an intermediate backprop root `grad_w1`,
/// - Dense cyclic 3-highway pocket (`p0 <-> p1 <-> p2`),
/// - Upper corridor with `(fast1 | slow1)` Pareto choices,
/// - Dual top heads `logits` + `kv_out`!
fn build3HighwayMultiRootGraph(allocator: Allocator) !struct { eg: EGraph(G29Lang, NoAnalysis), roots: [3]Id } {
    var eg = EGraph(G29Lang, NoAnalysis).init(allocator);
    errdefer eg.deinit();

    const in0 = try eg.add(.{ .leaf = 0 });
    const in1 = try eg.add(.{ .leaf = 1 });
    const in2 = try eg.add(.{ .leaf = 2 });
    var a = try eg.add(.{ .mid2 = .{ .tag = 1, .a = in0, .b = in1 } });
    var b = try eg.add(.{ .mid2 = .{ .tag = 2, .a = in1, .b = in2 } });
    var c = try eg.add(.{ .mid2 = .{ .tag = 3, .a = in2, .b = in0 } });

    // Lower 3-highway corridor (2 layers, with Pareto alternatives on highway A)
    var tag: u16 = 10;
    for (0..2) |_| {
        const fa = try eg.add(.{ .fast1 = .{ .tag = tag, .a = a } });
        const sa = try eg.add(.{ .slow1 = .{ .tag = tag, .a = a } });
        _ = try eg.union_(fa, sa);
        a = fa;
        b = try eg.add(.{ .slow1 = .{ .tag = tag + 1, .a = b } });
        c = try eg.add(.{ .slow1 = .{ .tag = tag + 2, .a = c } });
        tag += 3;
    }
    // Intermediate backprop root tapped BEFORE the cyclic pocket!
    const grad_w1 = try eg.add(.{ .head = .{ .tag = 900, .a = a } });

    // Dense cyclic 3-highway pocket (mutual cycles p0 <-> p1 <-> p2)
    const p0 = try eg.add(.{ .mid2 = .{ .tag = 100, .a = a, .b = b } });
    const p1 = try eg.add(.{ .mid2 = .{ .tag = 101, .a = b, .b = c } });
    const p2 = try eg.add(.{ .mid2 = .{ .tag = 102, .a = c, .b = a } });
    const p0_cyc = try eg.add(.{ .cyc2 = .{ .tag = 103, .a = p1, .b = p2 } });
    _ = try eg.union_(p0, p0_cyc);
    const p1_cyc = try eg.add(.{ .cyc2 = .{ .tag = 104, .a = p0, .b = p2 } });
    _ = try eg.union_(p1, p1_cyc);
    a = p0;
    b = p1;
    c = p2;

    // Upper 3-highway corridor (2 layers with Pareto alternatives on A and B)
    for (0..2) |_| {
        const fa = try eg.add(.{ .fast1 = .{ .tag = tag, .a = a } });
        const sa = try eg.add(.{ .slow1 = .{ .tag = tag, .a = a } });
        _ = try eg.union_(fa, sa);
        a = fa;
        const fb = try eg.add(.{ .fast1 = .{ .tag = tag + 1, .a = b } });
        const sb = try eg.add(.{ .slow1 = .{ .tag = tag + 1, .a = b } });
        _ = try eg.union_(fb, sb);
        b = fb;
        c = try eg.add(.{ .slow1 = .{ .tag = tag + 2, .a = c } });
        tag += 3;
    }

    // Dual top heads: logits(a, b) and kv_out(b, c)
    const logits = try eg.add(.{ .mid2 = .{ .tag = 901, .a = a, .b = b } });
    const kv_out = try eg.add(.{ .mid2 = .{ .tag = 902, .a = b, .b = c } });
    _ = try eg.rebuild();

    return .{ .eg = eg, .roots = .{ logits, kv_out, grad_w1 } };
}

test "G29 Pillar 1: Multi-Root + Pareto (cost, resource) Hybrid k<=3 — Brute-Force Oracle Parity, Budgeted & Parallel 1T==4T" {
    const alloc = testing.allocator;
    var built = try build3HighwayMultiRootGraph(alloc);
    defer built.eg.deinit();

    const cf = G29ResCost{};
    const oracle = try bruteForceMultiRootParetoOracle(alloc, &built.eg, &cf, &built.roots, std.math.maxInt(u64));
    defer alloc.free(oracle);
    try testing.expect(oracle.len >= 5);

    // 1. 1T exact Pareto Hybrid over 3 roots (dual top heads + intermediate backprop grad root)
    var p1 = try hybrid.extractHybridPareto(G29Lang, NoAnalysis, G29ResCost, alloc, &built.eg, &cf, &built.roots, .{});
    defer p1.deinit(alloc);
    try testing.expect(p1.is_exact);
    try testing.expectEqual(@as(u8, 3), p1.stats.max_cut_width);
    try testing.expect(p1.stats.three_vertex_cuts >= 1);
    try testing.expectEqual(oracle.len, p1.points.len);
    for (oracle, p1.points) |op, hp| {
        try testing.expectEqual(op.res, hp.resource);
        try testing.expectApproxEqAbs(op.cost, hp.cost, 1e-9);
        try testing.expectEqual(@as(usize, 3), hp.dag.roots.items.len);
    }

    // 2. 4T parallel determinism (`1T == 4T` bit-exact Pareto frontier!)
    const pool = try ParallelPool.init(alloc, 4);
    defer pool.deinit();
    var p4 = try hybrid.extractHybridPareto(G29Lang, NoAnalysis, G29ResCost, alloc, &built.eg, &cf, &built.roots, .{ .pool = pool });
    defer p4.deinit(alloc);
    try testing.expect(p4.is_exact);
    try testing.expectEqual(p1.points.len, p4.points.len);
    for (p1.points, p4.points) |a, b| {
        try testing.expectEqual(a.resource, b.resource);
        try testing.expectApproxEqAbs(a.cost, b.cost, 1e-9);
    }

    // 3. Budgeted single-point extraction at mid-frontier budget & infeasible budget rejection!
    const mid_pt = oracle[oracle.len / 2];
    var bud = try hybrid.extractHybridBudgeted(G29Lang, NoAnalysis, G29ResCost, alloc, &built.eg, &cf, &built.roots, .{
        .max_resource_budget = mid_pt.res,
        .pool = pool,
    });
    defer bud.dag.deinit(alloc);
    try testing.expect(bud.is_exact);
    try testing.expectEqual(mid_pt.res, bud.resource);
    try testing.expectApproxEqAbs(mid_pt.cost, bud.cost, 1e-9);

    try testing.expectError(
        error.InfeasibleBudget,
        hybrid.extractHybridBudgeted(G29Lang, NoAnalysis, G29ResCost, alloc, &built.eg, &cf, &built.roots, .{
            .max_resource_budget = oracle[0].res - 1,
        }),
    );

    // 4. Multi-root scalar Hybrid (`extractHybridTreewidthIlp` + `IncrementalHybridExtractor`) 1T == 4T!
    var h1 = try hybrid.extractHybridTreewidthIlp(G29Lang, NoAnalysis, G29ResCost, alloc, &built.eg, &cf, &built.roots, .{});
    defer h1.deinit(alloc);
    var h4 = try hybrid.extractHybridTreewidthIlp(G29Lang, NoAnalysis, G29ResCost, alloc, &built.eg, &cf, &built.roots, .{ .pool = pool });
    defer h4.deinit(alloc);
    try testing.expect(h1.is_exact and h4.is_exact);
    // Minimum-cost Pareto point must match scalar multi-root optimal cost!
    const min_cost_pt = oracle[oracle.len - 1];
    try testing.expectApproxEqAbs(min_cost_pt.cost, h1.cost, 1e-9);
    try testing.expectApproxEqAbs(h1.cost, h4.cost, 1e-9);

    var incr = hybrid.IncrementalHybridExtractor(G29Lang, NoAnalysis).init(alloc);
    defer incr.deinit();
    var build_res = try incr.build(G29ResCost, &built.eg, &cf, &built.roots, .{});
    build_res.deinit(alloc);
    const cf2 = G29ResCost{ .fast_cost = 9.0, .slow_cost = 1.0 };
    const upd = try incr.updateCosts(G29ResCost, &built.eg, &cf2, .{ .pool = pool });
    var upd_dag = upd.dag;
    defer upd_dag.deinit(alloc);
    const oracle2 = try bruteForceMultiRootParetoOracle(alloc, &built.eg, &cf2, &built.roots, std.math.maxInt(u64));
    defer alloc.free(oracle2);
    try testing.expectApproxEqAbs(oracle2[oracle2.len - 1].cost, upd.cost, 1e-9);
}

test "G29 Pillar 1: Multi-Root & Pareto Hybrid k<=3 exhaustive OOM safety" {
    const alloc = testing.allocator;
    var built = try build3HighwayMultiRootGraph(alloc);
    defer built.eg.deinit();

    const cf = G29ResCost{};
    const ctx = struct {
        eg: *const EGraph(G29Lang, NoAnalysis),
        cf: *const G29ResCost,
        roots: []const Id,
    }{ .eg = &built.eg, .cf = &cf, .roots = &built.roots };

    try testing.checkAllAllocationFailures(alloc, struct {
        fn run(a: Allocator, c: @TypeOf(ctx)) !void {
            var res = try hybrid.extractHybridPareto(G29Lang, NoAnalysis, G29ResCost, a, c.eg, c.cf, c.roots, .{
                .max_resource_budget = 80,
            });
            defer res.deinit(a);
            try testing.expect(res.points.len >= 1);
        }
    }.run, .{ctx});
}

test "G29 Pillar 2: Parallel ReadOnlyView EGRPH05 Queries (scanRange/semiJoin/groupBy) — 1T==4T==8T Exact Parity & OOM" {
    const alloc = testing.allocator;
    var db = rel.Database.init(alloc);
    defer db.deinit();

    // 4 columns exercising ALL 4 EGRPH05 encodings:
    //   col 0: sorted group key (.rle_sorted)
    //   col 1: narrow value 100..600 (.bitpacked, bw <= 24 sliding 128-bit window!)
    //   col 2: 8 distinct tile sizes (.dict_bitpacked)
    //   col 3: wide 28-bit payload (.bitpacked bw=28 / .raw_u32 fallback!)
    const t_main = try db.addTable(.{ .name = "main", .arity = 4, .n_keys = 2, .merge = .min });
    const t_hot = try db.addTable(.{ .name = "hot", .arity = 1, .n_keys = 1, .merge = .keep_old });

    const n_groups: u32 = 400;
    const per_g: u32 = 30;
    for (0..n_groups) |g| {
        const gu: u32 = @intCast(g);
        for (0..per_g) |j| {
            const ju: u32 = @intCast(j);
            const v1: u32 = 100 + ((gu * 17 + ju * 31) % 500);
            const v2: u32 = ((gu + ju) % 8) * 1024 + 64;
            const v3: u32 = ((gu *% 2654435761) ^ (ju *% 40503)) & 0x0FFF_FFFF;
            _ = try db.insert(t_main, &.{ gu, v1, v2, v3 });
        }
        if ((gu % 5) == 0) _ = try db.insert(t_hot, &.{gu});
    }
    _ = try db.rebuild();

    // Test BOTH all-alive AND deletion-aware (`live < num_rows`) EGRPH05 snapshots!
    for ([_]bool{ false, true }) |with_deletes| {
        if (with_deletes) {
            for (0..n_groups) |g| {
                if ((g % 3) == 0) {
                    const gu: u32 = @intCast(g);
                    const v1: u32 = 100 + ((gu * 17) % 500);
                    _ = db.deleteKey(t_main, &.{ gu, v1 });
                }
            }
            _ = try db.rebuild();
        }

        const pool4 = try ParallelPool.init(alloc, 4);
        defer pool4.deinit();
        const pool8 = try ParallelPool.init(alloc, 8);
        defer pool8.deinit();

        const v5 = try snap.saveDatabaseSnapshotEgrph05(alloc, &db, .{ .merkle_sha256 = true, .pool = pool4 });
        defer alloc.free(v5);
        const v3 = try snap.saveDatabaseSnapshotParallelMerkle(alloc, &db, pool4);
        defer alloc.free(v3);

        const ti_main: usize = @intFromEnum(t_main);
        const ti_hot: usize = @intFromEnum(t_hot);
        for ([_][]const u8{ v5, v3 }) |bytes| {
            const view = try ro.ReadOnlyView.open(bytes, .{ .verify_sha256 = true, .pool = pool4 });
            const tm = view.table(ti_main).?;
            const th = view.table(ti_hot).?;

            // Range scans across ALL 4 column encodings: 1T == 4T == 8T!
            for ([_]struct { col: usize, lo: u32, hi: u32 }{
                .{ .col = 0, .lo = 50, .hi = 250 },
                .{ .col = 1, .lo = 200, .hi = 450 },
                .{ .col = 2, .lo = 1088, .hi = 5184 },
                .{ .col = 3, .lo = 0x0200_0000, .hi = 0x0A00_0000 },
            }) |q| {
                const c1 = tm.scanRangeParallel(q.col, q.lo, q.hi, null);
                const c4 = tm.scanRangeParallel(q.col, q.lo, q.hi, pool4);
                const c8 = tm.scanRangeParallel(q.col, q.lo, q.hi, pool8);
                try testing.expectEqual(c1, c4);
                try testing.expectEqual(c1, c8);
                try testing.expect(c1 > 0);
            }

            // Semi-Join 1T == 4T == 8T
            const s1 = ro.ReadOnlySemiJoin.countAllParallel(tm, 0, th, 0, null);
            const s4 = ro.ReadOnlySemiJoin.countAllParallel(tm, 0, th, 0, pool4);
            const s8 = ro.ReadOnlySemiJoin.countAllParallel(tm, 0, th, 0, pool8);
            try testing.expectEqual(s1, s4);
            try testing.expectEqual(s1, s8);
            try testing.expect(s1 > 0);

            // Group-By Summary (0-alloc!) & Materialized Group-By 1T == 4T == 8T
            const gs1 = tm.groupBySortedSummaryParallel(0, 1, null);
            const gs4 = tm.groupBySortedSummaryParallel(0, 1, pool4);
            const gs8 = tm.groupBySortedSummaryParallel(0, 1, pool8);
            try testing.expectEqual(gs1, gs4);
            try testing.expectEqual(gs1, gs8);
            try testing.expectEqual(@as(u64, n_groups), gs1.num_groups);

            const gm1 = try tm.groupBySortedParallel(alloc, 0, 1, null);
            defer alloc.free(gm1);
            const gm4 = try tm.groupBySortedParallel(alloc, 0, 1, pool4);
            defer alloc.free(gm4);
            try testing.expectEqual(gm1.len, gm4.len);
            for (gm1, gm4) |a, b| try testing.expectEqual(a, b);
        }
    }

    // Exhaustive OOM check on `groupBySortedParallel`
    const v5_oom = try snap.saveDatabaseSnapshotEgrph05(alloc, &db, .{});
    defer alloc.free(v5_oom);
    const v_oom = try ro.ReadOnlyView.open(v5_oom, .{ .verify_sha256 = true });
    try testing.checkAllAllocationFailures(alloc, struct {
        fn run(a: Allocator, tv: *const ro.TableView) !void {
            const g = try tv.groupBySortedParallel(a, 0, 1, null);
            defer a.free(g);
            try testing.expect(g.len == n_groups);
        }
    }.run, .{v_oom.table(@intFromEnum(t_main)).?});
}

test "G29 Pillar 3: Zero-Copy ReadOnlyDeltaChain (16 Chained Deltas Over EGRPH05), Tamper Rejection, compactDeltaChainToV5 & CLI v2.3.0" {
    const alloc = testing.allocator;
    var db = rel.Database.init(alloc);
    defer db.deinit();

    const t_cost = try db.addTable(.{ .name = "cost", .arity = 3, .n_keys = 2, .merge = .min });
    const t_hot = try db.addTable(.{ .name = "hot", .arity = 1, .n_keys = 1, .merge = .keep_old });

    for (0..40) |g| {
        const gu: u32 = @intCast(g);
        for (0..10) |j| {
            const ju: u32 = @intCast(j);
            _ = try db.insert(t_cost, &.{ gu, ju, 500 + gu * 5 + ju * 10 });
        }
        if ((gu % 4) == 0) _ = try db.insert(t_hot, &.{gu});
    }
    _ = try db.rebuild();

    const base_v5 = try snap.saveDatabaseSnapshotEgrph05(alloc, &db, .{ .merkle_sha256 = true });
    defer alloc.free(base_v5);

    // Stack ALL 16 SHA-256-chained EGRPH04 deltas with appends, deletes of base rows,
    // deletes of earlier-delta rows, and repeated semilattice value updates on the SAME base row!
    var deltas: [ro.max_chain_deltas][]u8 = undefined;
    var built_deltas: usize = 0;
    defer for (deltas[0..built_deltas]) |d| alloc.free(d);

    var prev_bytes: []const u8 = base_v5;
    for (0..ro.max_chain_deltas) |d| {
        var marker = try snap.captureDeltaBase(alloc, &db, prev_bytes);
        defer marker.deinit(alloc);

        const du: u32 = @intCast(d);
        // Append new row in group `d`
        _ = try db.insert(t_cost, &.{ du, 100 + du, 200 + du * 15 });
        // Repeatedly update the SAME base row (0, 0) downward via `.min` across deltas 0, 4, 8, 12!
        if ((d % 4) == 0) {
            _ = try db.insert(t_cost, &.{ 0, 0, 400 - du * 10 });
        }
        // Update base row (1, 1) at delta 2, then DELETE it at delta 6!
        if (d == 2) _ = try db.insert(t_cost, &.{ 1, 1, 250 });
        if (d == 6) _ = db.deleteKey(t_cost, &.{ 1, 1 });
        // Delete a base row in group `20 + d`
        _ = db.deleteKey(t_cost, &.{ 20 + du, 0 });
        // Delete a row that was ADDED in delta 1 when we reach delta 9!
        if (d == 9) _ = db.deleteKey(t_cost, &.{ 1, 101 });
        // Also append to `hot` table at delta 5
        if (d == 5) _ = try db.insert(t_hot, &.{3});
        _ = try db.rebuild();

        deltas[d] = try snap.saveDatabaseDeltaSnapshot(alloc, &db, &marker, .{});
        built_deltas += 1;
        prev_bytes = deltas[d];
    }

    var delta_slices: [ro.max_chain_deltas][]const u8 = undefined;
    for (0..ro.max_chain_deltas) |i| delta_slices[i] = deltas[i];

    // 1. Open zero-copy 16-delta ReadOnlyDeltaChain (0 heap allocs!)
    const chain = try ro.ReadOnlyDeltaChain.open(base_v5, &delta_slices, .{ .verify_sha256 = true });
    try testing.expectEqual(@as(usize, 16), chain.chainLen());

    // Compute ground-truth expectations directly from live `db`!
    const ti_cost: usize = @intFromEnum(t_cost);
    const ti_hot: usize = @intFromEnum(t_hot);
    const tbl_cost = &db.tables.items[ti_cost];
    const tbl_hot = &db.tables.items[ti_hot];
    try testing.expectEqual(@as(u32, @intCast(tbl_cost.live_rows)), chain.effectiveLiveRowCount(ti_cost));
    try testing.expectEqual(@as(u32, @intCast(tbl_hot.live_rows)), chain.effectiveLiveRowCount(ti_hot));

    var gt_range: u64 = 0;
    var gt_semi: u64 = 0;
    var gt_g0_cnt: u64 = 0;
    var gt_g0_min: u32 = std.math.maxInt(u32);
    var gt_g0_max: u32 = 0;
    var gt_g0_sum: u64 = 0;
    for (0..tbl_cost.num_rows) |r| {
        if (!tbl_cost.isAlive(@intCast(r))) continue;
        const k0 = tbl_cost.cols[0].items[r];
        const v2 = tbl_cost.cols[2].items[r];
        if (v2 >= 200 and v2 <= 600) gt_range += 1;
        // check hot membership
        for (0..tbl_hot.num_rows) |hr| {
            if (tbl_hot.isAlive(@intCast(hr)) and tbl_hot.cols[0].items[hr] == k0) {
                gt_semi += 1;
                break;
            }
        }
        if (k0 == 0) {
            gt_g0_cnt += 1;
            if (v2 < gt_g0_min) gt_g0_min = v2;
            if (v2 > gt_g0_max) gt_g0_max = v2;
            gt_g0_sum += v2;
        }
    }

    const pool = try ParallelPool.init(alloc, 4);
    defer pool.deinit();
    try testing.expectEqual(gt_range, chain.scanRangeCount(ti_cost, 2, 200, 600));
    try testing.expectEqual(gt_range, chain.scanRangeCountParallel(ti_cost, 2, 200, 600, pool));
    try testing.expectEqual(gt_semi, chain.semiJoinCount(ti_cost, 0, ti_hot, 0));

    const g0 = chain.groupByKeyAgg(ti_cost, 0, 2, 0).?;
    try testing.expectEqual(gt_g0_cnt, g0.count);
    try testing.expectEqual(gt_g0_min, g0.min_val);
    try testing.expectEqual(gt_g0_max, g0.max_val);
    try testing.expectEqual(gt_g0_sum, g0.sum_val);

    // 2. Cryptographic rejection tests: tamper, swap order, skip link, exceed max_chain_deltas!
    var tampered = try alloc.dupe(u8, deltas[5]);
    defer alloc.free(tampered);
    tampered[tampered.len - 1] ^= 0xFF;
    var bad_slices = delta_slices;
    bad_slices[5] = tampered;
    try testing.expectError(error.ChecksumMismatch, ro.ReadOnlyDeltaChain.open(base_v5, &bad_slices, .{ .verify_sha256 = true }));

    var swapped = delta_slices;
    swapped[1] = deltas[2];
    swapped[2] = deltas[1];
    try testing.expectError(error.BaseChecksumMismatch, ro.ReadOnlyDeltaChain.open(base_v5, &swapped, .{ .verify_sha256 = true }));
    try testing.expectError(error.BaseChecksumMismatch, ro.ReadOnlyDeltaChain.open(base_v5, delta_slices[1..3], .{ .verify_sha256 = true }));

    var too_many: [17][]const u8 = undefined;
    for (0..16) |i| too_many[i] = deltas[i];
    too_many[16] = deltas[15];
    try testing.expectError(error.UnsupportedVersion, ro.ReadOnlyDeltaChain.open(base_v5, &too_many, .{ .verify_sha256 = true }));

    // 3. 1-call `compactDeltaChainToV5` produces a fresh verified EGRPH05 with bit-exact parity!
    const compacted = try snap.compactDeltaChainToV5(alloc, base_v5, &delta_slices, .{ .merkle_sha256 = true, .pool = pool });
    defer alloc.free(compacted);
    const ro_comp = try ro.ReadOnlyView.open(compacted, .{ .verify_sha256 = true, .pool = pool });
    const c_tbl = ro_comp.table(ti_cost).?;
    try testing.expectEqual(@as(u32, @intCast(tbl_cost.live_rows)), c_tbl.live_rows);
    try testing.expectEqual(gt_range, c_tbl.scanRangeParallel(2, 200, 600, pool));
    try testing.expectEqual(gt_semi, ro.ReadOnlySemiJoin.countAllParallel(c_tbl, 0, ro_comp.table(ti_hot).?, 0, pool));

    // 4. Verify G29 CLI DSL commands via in-memory FileHooks!
    const MemFs = struct {
        map: std.StringHashMapUnmanaged([]u8) = .empty,
        alloc: Allocator,
        fn deinit(self: *@This()) void {
            var it = self.map.iterator();
            while (it.next()) |e| {
                self.alloc.free(e.key_ptr.*);
                self.alloc.free(e.value_ptr.*);
            }
            self.map.deinit(self.alloc);
        }
        fn writeHook(raw: ?*anyopaque, path: []const u8, bytes: []const u8) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            const copy = try self.alloc.dupe(u8, bytes);
            errdefer self.alloc.free(copy);
            if (self.map.getPtr(path)) |vp| {
                self.alloc.free(vp.*);
                vp.* = copy;
            } else {
                const k = try self.alloc.dupe(u8, path);
                errdefer self.alloc.free(k);
                try self.map.put(self.alloc, k, copy);
            }
        }
        fn readHook(raw: ?*anyopaque, a: Allocator, path: []const u8) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            const val = self.map.get(path) orelse return error.SnapshotIoError;
            return a.dupe(u8, val);
        }
    };
    var fs = MemFs{ .alloc = alloc };
    defer fs.deinit();
    var sess = dsl.DslSession.initWithFileHooks(alloc, .{
        .ctx = @ptrCast(&fs),
        .writeFile = MemFs.writeHook,
        .readFile = MemFs.readHook,
    });
    defer sess.deinit();
    var out_buf: std.ArrayList(u8) = .empty;
    defer out_buf.deinit(alloc);
    try sess.evalSource(
        \\(datatype Expr (Num i64) (Add Expr Expr) (Mul Expr Expr))
        \\(let x (Num 1))
        \\(let a (Add x x))
        \\(let b (Mul x (Num 2)))
        \\(union a b)
        \\(extract-hybrid-pareto 64 a b)
        \\(relation Cost (i64 i64 i64))
        \\(Cost 0 1 150)
        \\(Cost 0 2 220)
        \\(save-db-v5 "base.v5")
        \\(ro-range-par "base.v5" Cost 2 100 200 2)
        \\(ro-groupby-par "base.v5" Cost 0 2 2)
        \\(Cost 1 1 180)
        \\(save-db-delta-chain "base.v5" "d1.v4")
        \\(Cost 1 2 190)
        \\(save-db-delta-chain "base.v5" "d2.v4" "d1.v4")
        \\(ro-chain-range "base.v5" Cost 2 100 200 "d1.v4" "d2.v4")
        \\(compact-delta-chain "base.v5" "comp.v5" "d1.v4" "d2.v4")
    , &out_buf);
    try testing.expect(std.mem.indexOf(u8, out_buf.items, "ok ro-chain-range deltas=2 live=4 count=3") != null);
    try testing.expect(std.mem.indexOf(u8, out_buf.items, "ok compact-delta-chain deltas=2") != null);
}

test "G29 Pillar 3: compactDeltaChainToV5 & chained delta capture exhaustive OOM safety" {
    const alloc = testing.allocator;
    var db = rel.Database.init(alloc);
    defer db.deinit();
    const t = try db.addTable(.{ .name = "t", .arity = 2, .n_keys = 1, .merge = .min });
    _ = try db.insert(t, &.{ 1, 100 });
    _ = try db.insert(t, &.{ 2, 200 });
    _ = try db.rebuild();
    const base_v5 = try snap.saveDatabaseSnapshotEgrph05(alloc, &db, .{});
    defer alloc.free(base_v5);

    var m1 = try snap.captureDeltaBase(alloc, &db, base_v5);
    defer m1.deinit(alloc);
    _ = try db.insert(t, &.{ 3, 150 });
    _ = try db.rebuild();
    const d1 = try snap.saveDatabaseDeltaSnapshot(alloc, &db, &m1, .{});
    defer alloc.free(d1);

    var m2 = try snap.captureDeltaBase(alloc, &db, d1);
    defer m2.deinit(alloc);
    _ = try db.insert(t, &.{ 1, 50 });
    _ = try db.rebuild();
    const d2 = try snap.saveDatabaseDeltaSnapshot(alloc, &db, &m2, .{});
    defer alloc.free(d2);

    const ds = [_][]const u8{ d1, d2 };
    const ctx = struct { base: []const u8, ds: []const []const u8 }{ .base = base_v5, .ds = &ds };
    try testing.checkAllAllocationFailures(alloc, struct {
        fn run(a: Allocator, c: @TypeOf(ctx)) !void {
            const v5 = try snap.compactDeltaChainToV5(a, c.base, c.ds, .{ .merkle_sha256 = true });
            defer a.free(v5);
            const v = try ro.ReadOnlyView.open(v5, .{ .verify_sha256 = true });
            try testing.expectEqual(@as(u32, 3), v.table(0).?.live_rows);
        }
    }.run, .{ctx});
}
