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

fn writeTmpFile(path: []const u8, data: []const u8) !void {
    const linux = std.os.linux;
    var path_z: [512]u8 = undefined;
    @memcpy(path_z[0..path.len], path);
    path_z[path.len] = 0;
    const fd_rc = linux.openat(
        linux.AT.FDCWD,
        @ptrCast(&path_z),
        .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true },
        0o644,
    );
    if (linux.errno(fd_rc) != .SUCCESS) return error.WriteFailed;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);
    var off: usize = 0;
    while (off < data.len) {
        const w_rc = linux.write(fd, data.ptr + off, data.len - off);
        if (linux.errno(w_rc) != .SUCCESS) return error.WriteFailed;
        off += w_rc;
    }
}

const HwLang = union(enum) {
    leaf: u16,
    fast_s0: struct { tag: u16, a: Id }, // fast, high SRAM+scratch, Stream 0 (TMA)
    slow_s0: struct { tag: u16, a: Id }, // slow, low SRAM, 0 scratch, Stream 0
    comp_s1: struct { tag: u16, a: Id }, // Stream 1 (TensorCore)
    join2: struct { tag: u16, a: Id, b: Id },
    cyc2: struct { tag: u16, a: Id, b: Id },
    head: struct { tag: u16, a: Id },

    pub fn children(self: *const HwLang) []const Id {
        return switch (self.*) {
            .leaf => &.{},
            .fast_s0 => |*s| @as(*const [1]Id, &s.a)[0..1],
            .slow_s0 => |*s| @as(*const [1]Id, &s.a)[0..1],
            .comp_s1 => |*s| @as(*const [1]Id, &s.a)[0..1],
            .join2 => |*s| @as(*const [2]Id, @ptrCast(&s.a))[0..2],
            .cyc2 => |*s| @as(*const [2]Id, @ptrCast(&s.a))[0..2],
            .head => |*s| @as(*const [1]Id, &s.a)[0..1],
        };
    }

    pub fn childrenMut(self: *HwLang) []Id {
        return switch (self.*) {
            .leaf => &.{},
            .fast_s0 => |*s| @as(*[1]Id, &s.a)[0..1],
            .slow_s0 => |*s| @as(*[1]Id, &s.a)[0..1],
            .comp_s1 => |*s| @as(*[1]Id, &s.a)[0..1],
            .join2 => |*s| @as(*[2]Id, @ptrCast(&s.a))[0..2],
            .cyc2 => |*s| @as(*[2]Id, @ptrCast(&s.a))[0..2],
            .head => |*s| @as(*[1]Id, &s.a)[0..1],
        };
    }
};

const HwCostModel = struct {
    pub const Cost = f64;
    pub fn nodeCost(_: *const @This(), node: *const HwLang) f64 {
        return switch (node.*) {
            .leaf => 1.0,
            .fast_s0 => 2.0,
            .slow_s0 => 6.0,
            .comp_s1 => 4.0,
            .join2 => 3.0,
            .cyc2 => 15.0,
            .head => 1.0,
        };
    }
    pub fn outputBytes(_: *const @This(), node: *const HwLang) u64 {
        return switch (node.*) {
            .leaf => 1024,
            .fast_s0 => 8192,
            .slow_s0 => 2048,
            .comp_s1 => 4096,
            .join2 => 4096,
            .cyc2 => 16384,
            .head => 2048,
        };
    }
    pub fn scratchBytes(_: *const @This(), node: *const HwLang) u64 {
        return switch (node.*) {
            .leaf => 0,
            .fast_s0 => 8192,
            .slow_s0 => 0,
            .comp_s1 => 4096,
            .join2 => 2048,
            .cyc2 => 8192,
            .head => 0,
        };
    }
    pub fn streamMask(_: *const @This(), node: *const HwLang) u8 {
        return switch (node.*) {
            .leaf => 0b11,
            .fast_s0, .slow_s0 => 0b01, // Stream 0 (TMA/Copy)
            .comp_s1 => 0b10, // Stream 1 (TensorCore)
            .join2, .cyc2, .head => 0b11,
        };
    }
};

const Oracle3Pt = struct { peak: u64, mk: f64, cost: f64 };

/// Independent exhaustive brute-force 3D `(peak_bytes, makespan, cost)` dual-stream Pareto oracle
/// over ALL acyclic DAG choices AND ALL valid non-preemptive 2-stream schedules!
fn bruteForce3DHwOracle(
    allocator: Allocator,
    eg: *const EGraph(HwLang, NoAnalysis),
    cf: *const HwCostModel,
    roots: []const Id,
) ![]Oracle3Pt {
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
        for (eg.getClass(classes.items[h]).nodes.items) |*nd| {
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
    const is_root = try allocator.alloc(bool, n);
    defer allocator.free(is_root);
    @memset(is_root, false);
    for (ridxs.items) |ri| is_root[ri] = true;

    const chosen = try allocator.alloc(i32, n);
    defer allocator.free(chosen);
    @memset(chosen, -1);
    const needed = try allocator.alloc(u32, n);
    defer allocator.free(needed);
    @memset(needed, 0);
    for (ridxs.items) |ri| needed[ri] += 1;

    var all_pts: std.ArrayList(Oracle3Pt) = .empty;
    defer all_pts.deinit(allocator);

    const Ctx = struct {
        alloc: Allocator,
        eg: *const EGraph(HwLang, NoAnalysis),
        cf: *const HwCostModel,
        classes: []const Id,
        map: *const std.AutoHashMapUnmanaged(Id, u32),
        is_root: []const bool,
        chosen: []i32,
        needed: []u32,
        out: *std.ArrayList(Oracle3Pt),

        fn evalAllSchedules(self: *@This()) Allocator.Error!void {
            // Collect active classes
            var act: [12]u32 = undefined;
            var loc_of: [12]u32 = .{99} ** 12;
            var m: usize = 0;
            for (0..self.classes.len) |i| if (self.needed[i] > 0 and self.chosen[i] >= 0) {
                loc_of[i] = @intCast(m);
                act[m] = @intCast(i);
                m += 1;
            };
            var tot_c: f64 = 0.0;
            var cs: [12]f64 = undefined;
            var ob: [12]u64 = undefined;
            var sb: [12]u64 = undefined;
            var sm: [12]u8 = undefined;
            var kid_mask: [12]u16 = .{0} ** 12;
            var rf: [12]bool = .{false} ** 12;

            for (0..m) |li| {
                const orig = act[li];
                const nd = &self.eg.getClass(self.classes[orig]).nodes.items[@intCast(self.chosen[orig])];
                cs[li] = self.cf.nodeCost(nd);
                tot_c += cs[li];
                ob[li] = self.cf.outputBytes(nd);
                sb[li] = self.cf.scratchBytes(nd);
                sm[li] = self.cf.streamMask(nd);
                rf[li] = self.is_root[orig];
                for (nd.children()) |ch| {
                    const ci = loc_of[self.map.get(self.eg.find(ch)).?];
                    kid_mask[li] |= (@as(u16, 1) << @as(u4, @intCast(ci)));
                }
            }

            const SRec = struct {
                alloc: Allocator,
                m: usize,
                tot_c: f64,
                cs: []const f64,
                ob: []const u64,
                sb: []const u64,
                sm: []const u8,
                km: []const u16,
                rf: []const bool,
                out: *std.ArrayList(Oracle3Pt),

                fn go(
                    sr: *@This(),
                    done: u16,
                    sched: u16,
                    busy: [2]bool,
                    node: [2]u32,
                    end_t: [2]f64,
                    cur_t: f64,
                    live: u64,
                    peak: u64,
                ) Allocator.Error!void {
                    if (done == (@as(u16, 1) << @as(u4, @intCast(sr.m))) - 1) {
                        try sr.out.append(sr.alloc, .{ .peak = peak, .mk = cur_t, .cost = sr.tot_c });
                        return;
                    }
                    for (0..sr.m) |u| {
                        const bit = @as(u16, 1) << @as(u4, @intCast(u));
                        if ((sched & bit) != 0) continue;
                        if ((sr.km[u] & done) != sr.km[u]) continue;
                        for (0..2) |si| {
                            if (busy[si] or (sr.sm[u] & (@as(u8, 1) << @as(u3, @intCast(si)))) == 0) continue;
                            if (si == 1 and !busy[0] and sr.sm[u] == 0b11) continue;
                            var nb = busy;
                            var nn = node;
                            var ne = end_t;
                            nb[si] = true;
                            nn[si] = @intCast(u);
                            ne[si] = cur_t + sr.cs[u];
                            const nl = live +| sr.ob[u] +| sr.sb[u];
                            try sr.go(done, sched | bit, nb, nn, ne, cur_t, nl, @max(peak, nl));
                        }
                    }
                    var nt = std.math.inf(f64);
                    for (0..2) |si| if (busy[si] and end_t[si] < nt) {
                        nt = end_t[si];
                    };
                    if (std.math.isFinite(nt)) {
                        var nb = busy;
                        var nn = node;
                        var ndone = done;
                        var nlive = live;
                        for (0..2) |si| if (nb[si] and end_t[si] <= nt + 1e-12) {
                            const u = nn[si];
                            nb[si] = false;
                            nn[si] = 99;
                            ndone |= (@as(u16, 1) << @as(u4, @intCast(u)));
                            nlive -|= sr.sb[u];
                        };
                        for (0..sr.m) |v| {
                            if (sr.rf[v]) continue;
                            const vb = @as(u16, 1) << @as(u4, @intCast(v));
                            if ((ndone & vb) == 0) continue;
                            var was = false;
                            var still = false;
                            for (0..sr.m) |p| if ((sr.km[p] & vb) != 0) {
                                const pb = @as(u16, 1) << @as(u4, @intCast(p));
                                if ((done & pb) == 0) was = true;
                                if ((ndone & pb) == 0) still = true;
                            };
                            if (was and !still) nlive -|= sr.ob[v];
                            if (!was and (done & vb) == 0) nlive -|= sr.ob[v];
                        }
                        try sr.go(ndone, sched, nb, nn, end_t, nt, nlive, peak);
                    }
                }
            };
            var sr = SRec{
                .alloc = self.alloc,
                .m = m,
                .tot_c = tot_c,
                .cs = cs[0..m],
                .ob = ob[0..m],
                .sb = sb[0..m],
                .sm = sm[0..m],
                .km = kid_mask[0..m],
                .rf = rf[0..m],
                .out = self.out,
            };
            try sr.go(0, 0, .{ false, false }, .{ 99, 99 }, .{ 0.0, 0.0 }, 0.0, 0, 0);
        }

        fn dfs(self: *@This()) Allocator.Error!void {
            var pick: ?u32 = null;
            for (0..self.classes.len) |i| if (self.needed[i] > 0 and self.chosen[i] < 0) {
                pick = @intCast(i);
                break;
            };
            if (pick == null) {
                try self.evalAllSchedules();
                return;
            }
            const u = pick.?;
            for (self.eg.getClass(self.classes[u]).nodes.items, 0..) |*nd, ni| {
                self.chosen[u] = @intCast(ni);
                for (nd.children()) |ch| self.needed[self.map.get(self.eg.find(ch)).?] += 1;
                try self.dfs();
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
        .is_root = is_root,
        .chosen = chosen,
        .needed = needed,
        .out = &all_pts,
    };
    try ctx.dfs();

    std.mem.sort(Oracle3Pt, all_pts.items, {}, struct {
        fn lt(_: void, a: Oracle3Pt, b: Oracle3Pt) bool {
            if (a.peak != b.peak) return a.peak < b.peak;
            if (a.mk != b.mk) return a.mk < b.mk;
            return a.cost < b.cost;
        }
    }.lt);

    var front: std.ArrayList(Oracle3Pt) = .empty;
    errdefer front.deinit(allocator);
    for (all_pts.items, 0..) |a, ai| {
        var dom = false;
        for (all_pts.items, 0..) |b, bi| {
            if (ai == bi) continue;
            if (b.peak <= a.peak and b.mk <= a.mk + 1e-12 and b.cost <= a.cost + 1e-12) {
                const strict = (b.peak < a.peak) or (b.mk + 1e-12 < a.mk) or (b.cost + 1e-12 < a.cost);
                if (strict or bi < ai) {
                    dom = true;
                    break;
                }
            }
        }
        if (!dom) try front.append(allocator, a);
    }
    return front.toOwnedSlice(allocator);
}

test "G30 Pillar 1: POSIX mmap ReadOnlyView & ReadOnlyDeltaChain + EGRPH05 Zone-Map Pruning + SymbolDict Secondary Lookup" {
    const alloc = testing.allocator;
    var db = rel.Database.init(alloc);
    defer db.deinit();

    const t_kern = try db.addTable(.{ .name = "kern", .arity = 3, .n_keys = 2, .merge = .min });
    const syms = [_][]const u8{ "flash_attn_v3", "gemm_bf16_tma", "rmsnorm_fused", "swiglu_fp8" };

    // 200,000 rows -> 4 zones of 65,536 rows with disjoint per-zone latency ranges!
    for (0..200_000) |i| {
        const iu: u32 = @intCast(i);
        const z = iu / @as(u32, @intCast(snap.v5_zone_rows));
        const base_lat: u32 = switch (z) {
            0 => 100,
            1 => 1000,
            2 => 2000,
            else => 5000,
        };
        const lat: u32 = base_lat + (iu % 200);
        const sym_id: u32 = if (iu == 135_000 or iu == 135_001 or iu == 135_002) 3 else (iu % 3);
        _ = try db.insert(t_kern, &.{ iu, lat, sym_id });
    }
    _ = try db.rebuild();

    const pool4 = try ParallelPool.init(alloc, 4);
    defer pool4.deinit();
    const pool8 = try ParallelPool.init(alloc, 8);
    defer pool8.deinit();

    // Save EGRPH05 with Zone-Maps + UTF-8 Symbol Dictionary + Merkle-SHA-256!
    const v5 = try snap.saveDatabaseSnapshotEgrph05(alloc, &db, .{
        .merkle_sha256 = true,
        .pool = pool4,
        .zonemaps = true,
        .symbols = &syms,
    });
    defer alloc.free(v5);

    // Verify full Database reload preserves exact row count & values (backward-compatible loader!)
    var reloaded = try snap.loadDatabaseSnapshot(alloc, v5);
    defer reloaded.deinit();
    try testing.expectEqual(@as(usize, 200_000), reloaded.tables.items[0].live_rows);

    // Persist to disk and open via TRUE zero-copy POSIX `mmap` (`0` heap allocs!)
    const base_path = "/tmp/egraph_test_g30_base.egrph05";
    try writeTmpFile(base_path, v5);

    var mview = try ro.ReadOnlyView.openFileMmap(base_path, .{ .verify_sha256 = true, .pool = pool4 });
    defer mview.deinit();
    try testing.expect(mview.isMmapBacked());
    try testing.expectEqual(@as(usize, 4), mview.symbolCount());
    try testing.expectEqualStrings("swiglu_fp8", mview.symbolSlice(3).?);
    try testing.expectEqual(@as(?u32, 3), mview.findSymbolId("swiglu_fp8"));
    try testing.expectEqual(@as(?u32, null), mview.findSymbolId("nonexistent_op"));

    const tv = mview.table(0).?;
    try testing.expect(tv.hasZoneMaps());
    try testing.expectEqual(@as(u32, 4), tv.num_zones);
    // Selective query [5000, 5050]: skips 3 out of 4 zones!
    try testing.expectEqual(@as(u32, 3), tv.zonesSkippedForRange(1, 5000, 5050));
    // Empty query [7000, 8000]: skips ALL 4 zones!
    try testing.expectEqual(@as(u32, 4), tv.zonesSkippedForRange(1, 7000, 8000));
    try testing.expectEqual(@as(u64, 0), tv.scanRangeParallel(1, 7000, 8000, pool4));

    // O(1) full-zone short-circuit for [1000, 1199] (exact zone 1 = 65,536 rows!)
    try testing.expectEqual(@as(u64, 65_536), tv.scanRangeParallel(1, 1000, 1199, null));
    try testing.expectEqual(@as(u64, 65_536), tv.scanRangeParallel(1, 1000, 1199, pool8));

    // Selective partial-zone parity across 1T == 4T == 8T == non-zonemap v5!
    const v5_nozm = try snap.saveDatabaseSnapshotEgrph05(alloc, &db, .{ .zonemaps = false, .pool = pool4 });
    defer alloc.free(v5_nozm);
    const view_nozm = try ro.ReadOnlyView.open(v5_nozm, .{ .verify_sha256 = true, .pool = pool4 });
    try testing.expect(!view_nozm.table(0).?.hasZoneMaps());

    const c_ref = view_nozm.table(0).?.scanRangeParallel(1, 5000, 5050, null);
    const c1 = tv.scanRangeParallel(1, 5000, 5050, null);
    const c4 = tv.scanRangeParallel(1, 5000, 5050, pool4);
    const c8 = tv.scanRangeParallel(1, 5000, 5050, pool8);
    try testing.expectEqual(c_ref, c1);
    try testing.expectEqual(c_ref, c4);
    try testing.expectEqual(c_ref, c8);
    try testing.expect(c1 > 0);

    // Zone-Map-pruned UTF-8 symbol secondary lookup on unsorted column 2!
    var hits: [8]u32 = undefined;
    const found = tv.lookupBySymbol(&mview, 2, "swiglu_fp8", &hits);
    try testing.expectEqual(@as(usize, 3), found);
    try testing.expectEqual(@as(u32, 135_000), hits[0]);
    try testing.expectEqual(@as(u32, 135_001), hits[1]);
    try testing.expectEqual(@as(u32, 135_002), hits[2]);

    // Stack 3 SHA-256-chained EGRPH04 delta files on disk and open via `ReadOnlyDeltaChain.openFilesMmap`!
    const dpaths = [_][]const u8{
        "/tmp/egraph_test_g30_d0.egrph04",
        "/tmp/egraph_test_g30_d1.egrph04",
        "/tmp/egraph_test_g30_d2.egrph04",
    };
    var prev: []u8 = try alloc.dupe(u8, v5);
    defer alloc.free(prev);
    for (0..3) |d| {
        var marker = try snap.captureDeltaBase(alloc, &db, prev);
        defer marker.deinit(alloc);
        const du: u32 = @intCast(d);
        _ = try db.insert(t_kern, &.{ 300_000 + du, 5010 + du, 3 });
        _ = try db.rebuild();
        const dbytes = try snap.saveDatabaseDeltaSnapshot(alloc, &db, &marker, .{});
        try writeTmpFile(dpaths[d], dbytes);
        alloc.free(prev);
        prev = dbytes;
    }

    var mchain = try ro.ReadOnlyDeltaChain.openFilesMmap(base_path, &dpaths, .{ .verify_sha256 = true, .pool = pool4 });
    defer mchain.deinit();
    try testing.expectEqual(@as(usize, 3), mchain.chainLen());
    try testing.expectEqual(@as(u32, 200_003), mchain.effectiveLiveRowCount(0));
    try testing.expectEqual(c_ref + 3, mchain.scanRangeCountParallel(0, 1, 5000, 5050, pool4));

    // Missing file returns `error.MmapOpenFailed` cleanly!
    try testing.expectError(error.MmapOpenFailed, ro.ReadOnlyView.openFileMmap("/tmp/egraph_nonexistent_g30_404.v5", .{}));
}

test "G30 Pillar 1: EGRPH05 Zone-Maps + SymbolDict save/load exhaustive OOM safety" {
    const alloc = testing.allocator;
    var db = rel.Database.init(alloc);
    defer db.deinit();
    const t = try db.addTable(.{ .name = "t", .arity = 2, .n_keys = 1, .merge = .min });
    for (0..64) |i| _ = try db.insert(t, &.{ @intCast(i), @intCast(i % 4) });
    _ = try db.rebuild();

    const syms = [_][]const u8{ "alpha", "beta", "gamma", "delta" };
    const ctx = struct { db: *const rel.Database, syms: []const []const u8 }{ .db = &db, .syms = &syms };
    try testing.checkAllAllocationFailures(alloc, struct {
        fn run(a: Allocator, c: @TypeOf(ctx)) !void {
            const bytes = try snap.saveDatabaseSnapshotEgrph05(a, c.db, .{
                .merkle_sha256 = true,
                .zonemaps = true,
                .symbols = c.syms,
            });
            defer a.free(bytes);
            var ld = try snap.loadDatabaseSnapshot(a, bytes);
            defer ld.deinit();
            try testing.expectEqual(@as(usize, 64), ld.tables.items[0].live_rows);
        }
    }.run, .{ctx});
}

test "G30 Pillar 2: 3-Objective Hardware-Schedule Exact Hybrid k<=3 Pareto — 3D Brute-Force Oracle, Multi-Root Cyclic & Parallel 1T==4T" {
    const alloc = testing.allocator;
    const cf = HwCostModel{};

    // ---- Part A: Independent Exhaustive 3D Brute-Force Oracle Parity on a dual-stream diamond! ----
    {
        var eg = EGraph(HwLang, NoAnalysis).init(alloc);
        defer eg.deinit();
        const x0 = try eg.add(.{ .leaf = 0 });
        const x1 = try eg.add(.{ .leaf = 1 });
        // Branch A (Stream 0): fast/high-SRAM vs slow/low-SRAM
        const fa = try eg.add(.{ .fast_s0 = .{ .tag = 1, .a = x0 } });
        const sa = try eg.add(.{ .slow_s0 = .{ .tag = 1, .a = x0 } });
        _ = try eg.union_(fa, sa);
        // Branch B (Stream 1): can overlap concurrently with Branch A (lower makespan, higher peak memory!)
        const cb = try eg.add(.{ .comp_s1 = .{ .tag = 2, .a = x1 } });
        const root = try eg.add(.{ .join2 = .{ .tag = 3, .a = fa, .b = cb } });
        _ = try eg.rebuild();

        const oracle = try bruteForce3DHwOracle(alloc, &eg, &cf, &.{root});
        defer alloc.free(oracle);
        try testing.expect(oracle.len >= 3); // Must exhibit real 3D trade-off (serial low-peak vs overlap low-makespan vs fast/slow)!

        var res = try hybrid.extractHybridHwPareto(HwLang, NoAnalysis, HwCostModel, alloc, &eg, &cf, &.{root}, .{ .num_streams = 2 });
        defer res.deinit(alloc);
        try testing.expect(res.is_exact);
        try testing.expectEqual(oracle.len, res.points.len);
        for (oracle, res.points) |op, hp| {
            try testing.expectEqual(op.peak, hp.peak_bytes);
            try testing.expectApproxEqAbs(op.mk, hp.makespan, 1e-9);
            try testing.expectApproxEqAbs(op.cost, hp.cost, 1e-9);
            // Independent zero-trust schedule witness audit!
            const vm = try hybrid.verifyHybridHwSchedule(HwLang, HwCostModel, alloc, &hp.dag, hp.schedule, &cf, 2);
            try testing.expectEqual(hp.peak_bytes, vm.peak_bytes);
            try testing.expectApproxEqAbs(hp.makespan, vm.makespan, 1e-9);
            try testing.expectApproxEqAbs(hp.cost, vm.cost, 1e-9);
        }
    }

    // ---- Part B: 3-Highway (`k = 3`, 0-art 0-2-cut) Multi-Root Cyclic Graph (3 roots, 1T == 4T) ----
    {
        var eg = EGraph(HwLang, NoAnalysis).init(alloc);
        defer eg.deinit();
        const in0 = try eg.add(.{ .leaf = 0 });
        const in1 = try eg.add(.{ .leaf = 1 });
        const in2 = try eg.add(.{ .leaf = 2 });
        var a = try eg.add(.{ .join2 = .{ .tag = 1, .a = in0, .b = in1 } });
        var b = try eg.add(.{ .join2 = .{ .tag = 2, .a = in1, .b = in2 } });
        var c = try eg.add(.{ .join2 = .{ .tag = 3, .a = in2, .b = in0 } });

        var tag: u16 = 10;
        for (0..2) |_| {
            const fa = try eg.add(.{ .fast_s0 = .{ .tag = tag, .a = a } });
            const sa = try eg.add(.{ .slow_s0 = .{ .tag = tag, .a = a } });
            _ = try eg.union_(fa, sa);
            a = fa;
            b = try eg.add(.{ .comp_s1 = .{ .tag = tag + 1, .a = b } });
            c = try eg.add(.{ .slow_s0 = .{ .tag = tag + 2, .a = c } });
            tag += 3;
        }
        const grad_w1 = try eg.add(.{ .head = .{ .tag = 900, .a = a } });

        // Dense cyclic 3-highway pocket
        const p0 = try eg.add(.{ .join2 = .{ .tag = 100, .a = a, .b = b } });
        const p1 = try eg.add(.{ .join2 = .{ .tag = 101, .a = b, .b = c } });
        const p2 = try eg.add(.{ .join2 = .{ .tag = 102, .a = c, .b = a } });
        const p0_cyc = try eg.add(.{ .cyc2 = .{ .tag = 103, .a = p1, .b = p2 } });
        _ = try eg.union_(p0, p0_cyc);
        a = p0;
        b = p1;
        c = p2;

        for (0..2) |_| {
            const fa = try eg.add(.{ .fast_s0 = .{ .tag = tag, .a = a } });
            const sa = try eg.add(.{ .slow_s0 = .{ .tag = tag, .a = a } });
            _ = try eg.union_(fa, sa);
            a = fa;
            b = try eg.add(.{ .comp_s1 = .{ .tag = tag + 1, .a = b } });
            c = try eg.add(.{ .slow_s0 = .{ .tag = tag + 2, .a = c } });
            tag += 3;
        }
        const logits = try eg.add(.{ .join2 = .{ .tag = 901, .a = a, .b = b } });
        const kv_out = try eg.add(.{ .join2 = .{ .tag = 902, .a = b, .b = c } });
        _ = try eg.rebuild();

        const roots = [_]Id{ logits, kv_out, grad_w1 };
        const pool4 = try ParallelPool.init(alloc, 4);
        defer pool4.deinit();

        var r1 = try hybrid.extractHybridHwPareto(HwLang, NoAnalysis, HwCostModel, alloc, &eg, &cf, &roots, .{ .num_streams = 2 });
        defer r1.deinit(alloc);
        var r4 = try hybrid.extractHybridHwPareto(HwLang, NoAnalysis, HwCostModel, alloc, &eg, &cf, &roots, .{ .num_streams = 2, .pool = pool4 });
        defer r4.deinit(alloc);

        // Barrier-cut stitching is deterministic, but is not an unrestricted async optimum.
        try testing.expect(!r1.is_exact and !r4.is_exact);
        try testing.expect(r1.barrier_segmented and r4.barrier_segmented);
        try testing.expectEqual(r1.local_exact, r4.local_exact);
        try testing.expectEqual(@as(u8, 3), r1.stats.max_cut_width);
        try testing.expect(r1.stats.three_vertex_cuts >= 1);
        try testing.expect(r1.points.len >= 3);
        try testing.expectEqual(r1.points.len, r4.points.len);

        for (r1.points, r4.points) |pt1, pt4| {
            try testing.expectEqual(pt1.peak_bytes, pt4.peak_bytes);
            try testing.expectEqual(@as(u64, @bitCast(pt1.makespan)), @as(u64, @bitCast(pt4.makespan)));
            try testing.expectEqual(@as(u64, @bitCast(pt1.cost)), @as(u64, @bitCast(pt4.cost)));
            // Independent zero-trust verification of EVERY emitted 3D Pareto schedule!
            const vm = try hybrid.verifyHybridHwSchedule(HwLang, HwCostModel, alloc, &pt1.dag, pt1.schedule, &cf, 2);
            try testing.expectEqual(pt1.peak_bytes, vm.peak_bytes);
            try testing.expectApproxEqAbs(pt1.makespan, vm.makespan, 1e-9);
            try testing.expectApproxEqAbs(pt1.cost, vm.cost, 1e-9);
            // Dual-stream overlap must strictly beat total additive work on parallel segments!
            try testing.expect(pt1.makespan < pt1.cost);
        }

        // Tight budget filter + infeasible budget rejection!
        const min_peak = r1.points[0].peak_bytes;
        var tight = try hybrid.extractHybridHwPareto(HwLang, NoAnalysis, HwCostModel, alloc, &eg, &cf, &roots, .{
            .num_streams = 2,
            .max_memory_budget = min_peak,
        });
        defer tight.deinit(alloc);
        for (tight.points) |tp| try testing.expect(tp.peak_bytes <= min_peak);

        try testing.expectError(
            error.InfeasibleBudget,
            hybrid.extractHybridHwPareto(HwLang, NoAnalysis, HwCostModel, alloc, &eg, &cf, &roots, .{
                .num_streams = 2,
                .max_memory_budget = 1024,
            }),
        );
    }
}

test "G30 Pillar 2: 3-Objective Hardware-Schedule Hybrid k<=3 Pareto exhaustive OOM safety" {
    const alloc = testing.allocator;
    var eg = EGraph(HwLang, NoAnalysis).init(alloc);
    defer eg.deinit();
    const x0 = try eg.add(.{ .leaf = 0 });
    const x1 = try eg.add(.{ .leaf = 1 });
    const fa = try eg.add(.{ .fast_s0 = .{ .tag = 1, .a = x0 } });
    const sa = try eg.add(.{ .slow_s0 = .{ .tag = 1, .a = x0 } });
    _ = try eg.union_(fa, sa);
    const cb = try eg.add(.{ .comp_s1 = .{ .tag = 2, .a = x1 } });
    const r = try eg.add(.{ .join2 = .{ .tag = 3, .a = fa, .b = cb } });
    _ = try eg.rebuild();

    const cf = HwCostModel{};
    const ctx = struct { eg: *const EGraph(HwLang, NoAnalysis), cf: *const HwCostModel, r: Id }{ .eg = &eg, .cf = &cf, .r = r };
    try testing.checkAllAllocationFailures(alloc, struct {
        fn run(a: Allocator, c: @TypeOf(ctx)) !void {
            var res = try hybrid.extractHybridHwPareto(HwLang, NoAnalysis, HwCostModel, a, c.eg, c.cf, &.{c.r}, .{ .num_streams = 2 });
            defer res.deinit(a);
            try testing.expect(res.points.len >= 1);
        }
    }.run, .{ctx});
}

test "G30 Pillar 3: CLI v2.4.0 DSL commands (extract-hybrid-hw-pareto + save-db-v5-syms + mmap) & OOM safety" {
    const alloc = testing.allocator;
    const src =
        \\(datatype Expr (Num i64) (Copy Expr) (Gemm Expr Expr) (Fuse Expr Expr))
        \\(let x (Num 1))
        \\(let y (Num 2))
        \\(let a (Copy x))
        \\(let b (Gemm x y))
        \\(let c (Fuse x y))
        \\(union b c)
        \\(extract-hybrid-hw-pareto 65536 (Gemm a b) (Copy b))
    ;
    try testing.checkAllAllocationFailures(alloc, struct {
        fn run(a: Allocator, s: []const u8) !void {
            var sess = dsl.DslSession.init(a);
            defer sess.deinit();
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(a);
            try sess.evalSource(s, &out);
            try testing.expect(std.mem.indexOf(u8, out.items, "ok extract-hybrid-hw-pareto roots=2") != null);
        }
    }.run, .{src});
}

test "G30 exactness: large-region list schedules and exhausted search never claim exactness" {
    const alloc = testing.allocator;
    const DynNode = dsl.DynNode;
    var g = EGraph(DynNode, NoAnalysis).init(alloc);
    defer g.deinit();
    // The fourth power of an 11-vertex path has no separator of width <=3.
    var nodes: [11]Id = undefined;
    for (0..nodes.len) |i| {
        var node = DynNode{ .op = 0, .payload = @intCast(i), .arity = @intCast(@min(i, 4)) };
        for (0..node.arity) |j| node.children_buf[j] = nodes[i - 1 - j];
        nodes[i] = try g.add(node);
    }
    _ = try g.rebuild();
    const Model = struct {
        pub const Cost = f64;
        pub fn nodeCost(_: *const @This(), _: *const DynNode) f64 {
            return 1;
        }
        pub fn outputBytes(_: *const @This(), _: *const DynNode) u64 {
            return 64;
        }
    };
    const cf = Model{};
    var result = try hybrid.extractHybridHwPareto(DynNode, NoAnalysis, Model, alloc, &g, &cf, &.{nodes[10]}, .{});
    defer result.deinit(alloc);
    try testing.expectEqual(@as(usize, 1), result.stats.num_regions);
    try testing.expect(!result.is_exact and !result.local_exact);
    try testing.expect(!result.barrier_segmented);
    for (result.points) |point| _ = try hybrid.verifyHybridHwSchedule(DynNode, Model, alloc, &point.dag, point.schedule, &cf, 2);
    try testing.expectError(error.SearchLimitExceeded, hybrid.extractHybridHwPareto(DynNode, NoAnalysis, Model, alloc, &g, &cf, &.{nodes[10]}, .{ .pocket_state_budget = 0 }));
}

test "G30 raw sorted semi-join counts duplicate runs, dead rows and partially consumed cursors" {
    const alloc = testing.allocator;
    var db = rel.Database.init(alloc);
    defer db.deinit();
    const left = try db.addTable(.{ .name = "left", .arity = 2, .n_keys = 2 });
    const right = try db.addTable(.{ .name = "right", .arity = 2, .n_keys = 2 });
    const keys = [_]u32{ 0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 4, 4, 5 };
    for (keys, 0..) |key, i| _ = try db.insert(left, &.{ key, @intCast(i) });
    for ([_][2]u32{ .{ 0, 0 }, .{ 0, 1 }, .{ 1, 0 }, .{ 2, 0 }, .{ 2, 1 }, .{ 4, 0 }, .{ 6, 0 } }) |row|
        _ = try db.insert(right, &row);
    const alive_bytes = try snap.saveDatabaseSnapshot(alloc, &db);
    defer alloc.free(alive_bytes);
    const alive_view = try ro.ReadOnlyView.open(alive_bytes, .{});
    var alive_join = ro.ReadOnlySemiJoin.initWithSortHints(alive_view.table(0).?, 0, alive_view.table(1).?, 0, true, true);
    try testing.expectEqual(@as(u64, 13), alive_join.countAll());
    try testing.expectEqual(@as(u64, 0), alive_join.countAll());

    try testing.expect(db.deleteKey(left, &.{ 2, 8 }));
    try testing.expect(db.deleteKey(right, &.{ 1, 0 }));
    try testing.expect(db.deleteKey(right, &.{ 2, 0 }));
    const dead_bytes = try snap.saveDatabaseSnapshot(alloc, &db);
    defer alloc.free(dead_bytes);
    const dead_view = try ro.ReadOnlyView.open(dead_bytes, .{});
    const lt = dead_view.table(0).?;
    const rt = dead_view.table(1).?;
    var joined = ro.ReadOnlySemiJoin.initWithSortHints(lt, 0, rt, 0, true, true);
    var reference = ro.ReadOnlySemiJoin.initWithSortHints(lt, 0, rt, 0, false, false);
    try testing.expectEqual(@as(u64, 10), joined.countAll());
    try testing.expectEqual(@as(u64, 10), reference.countAll());
    var partial = ro.ReadOnlySemiJoin.initWithSortHints(lt, 0, rt, 0, true, true);
    try testing.expectEqual(@as(?u32, 0), partial.next());
    try testing.expectEqual(@as(u64, 9), partial.countAll());
    try testing.expectEqual(@as(u64, 0), partial.countAll());
}

test "G30 zone counter handles more than 256 partial zones without recursion or double counting" {
    // Constant-width-zero data represents 258*64K zeroes without allocating 67 MiB.
    // Bounds are conservative: first zone is fully contained, the other 257 overlap partially.
    const zone_count = 258;
    const rows: u32 = zone_count * snap.v5_zone_rows;
    var bytes: [zone_count * 8]u8 = @splat(0);
    for (1..zone_count) |z| std.mem.writeInt(u32, bytes[z * 8 + 4 ..][0..4], 1, .little);
    var table = ro.TableView{
        .bytes = &bytes,
        .name_off = 0,
        .name_len = 0,
        .arity = 1,
        .n_keys = 1,
        .eq_sort_mask = 0,
        .merge_tag = 0,
        .num_rows = rows,
        .live_rows = rows,
        .subsumed_rows = 0,
        .alive_words = 0,
        .subsumed_words = 0,
        .alive_off = 0,
        .subsumed_off = 0,
        .col_offs = @splat(0),
        .num_zones = zone_count,
    };
    table.col_meta[0] = .{ .enc = .bitpacked, .bw = 0, .meta_u32 = 0 };
    var cursor = table.scanRange(0, 0, 0, false);
    try testing.expectEqual(@as(u64, rows), cursor.countAll());
    try testing.expectEqual(@as(u64, 0), cursor.countAll());
    try testing.expectEqual(@as(u64, rows), table.scanRangeParallel(0, 0, 0, null));
    try testing.expectEqual(@as(u64, rows), table.scanRangeParallel(0, 0, 1, null));
    try testing.expectEqual(@as(u64, 0), table.scanRangeParallel(0, 2, 3, null));
    const pool = try ParallelPool.init(testing.allocator, 4);
    defer pool.deinit();
    try testing.expectEqual(@as(u64, rows), table.scanRangeParallel(0, 0, 0, pool));
}
