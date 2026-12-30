//! G30 (`v2.4.0`) Paired ReleaseFast Benchmarks:
//!   - G30a: True POSIX `mmap` Zero-Copy `ReadOnlyView.openFileMmap` + `EGRPH05` Per-64K-Row Min/Max
//!     Zone-Map Pruning + Persistent UTF-8 Symbol Dictionary Secondary Lookup on 2,000,000-row
//!     (31 zones) & 200,000-row (4 zones) persistent compiler schedule tables!
//!   - G30b: True POSIX `mmap` 16-Delta `ReadOnlyDeltaChain.openFilesMmap` (200k `EGRPH05` base +
//!     16 SHA-256-chained `EGRPH04` delta files, `0` heap read buffers!)
//!   - G30c: 3-Objective Hardware-Schedule Hybrid `k = 3` Pareto (`Cost × PeakMem × DualStreamMakespan`)
//!     on `64L+1×(6×4 Cyc)` & `256L+4×(6×4 Cyc)` 3-Highway Multi-Root Training Graphs (3 roots, `1T` vs `4T`)!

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

pub fn writeFilePosix(path: []const u8, data: []const u8) !void {
    const linux = std.os.linux;
    var pz: [512]u8 = undefined;
    @memcpy(pz[0..path.len], path);
    pz[path.len] = 0;
    const fd_rc = linux.openat(linux.AT.FDCWD, @ptrCast(&pz), .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
    if (linux.errno(fd_rc) != .SUCCESS) return error.WriteFailed;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);
    var off: usize = 0;
    while (off < data.len) {
        const w = linux.write(fd, data.ptr + off, data.len - off);
        if (linux.errno(w) != .SUCCESS) return error.WriteFailed;
        off += w;
    }
}

fn mkDyn(op: u16, payload: i64, ch: []const Id) DynNode {
    var nd = DynNode{ .op = op, .payload = payload, .arity = @intCast(ch.len) };
    for (ch, 0..) |c, i| nd.children_buf[i] = c;
    return nd;
}

pub const DynHwCost = struct {
    pub const Cost = f64;
    costs: []const f64,
    out_b: []const u64,
    scr_b: []const u64,
    smask: []const u8,
    pub fn nodeCost(self: *const @This(), node: *const DynNode) f64 {
        return if (node.op < self.costs.len) self.costs[node.op] else 1.0;
    }
    pub fn outputBytes(self: *const @This(), node: *const DynNode) u64 {
        return if (node.op < self.out_b.len) self.out_b[node.op] else 1024;
    }
    pub fn scratchBytes(self: *const @This(), node: *const DynNode) u64 {
        return if (node.op < self.scr_b.len) self.scr_b[node.op] else 0;
    }
    pub fn streamMask(self: *const @This(), node: *const DynNode) u8 {
        return if (node.op < self.smask.len) self.smask[node.op] else 0b11;
    }
};

pub fn build3HighwayHwGraph(
    allocator: Allocator,
    total_layers: usize,
    num_pockets: usize,
) !struct { eg: EGraph(DynNode, NoAnalysis), roots: [3]Id } {
    var g = EGraph(DynNode, NoAnalysis).init(allocator);
    errdefer g.deinit();

    // Shared 3-way input ring -> ZERO 1-vertex articulation cuts AND ZERO 2-vertex cuts!
    const in0 = try g.add(mkDyn(0, 1, &.{}));
    const in1 = try g.add(mkDyn(0, 2, &.{}));
    const in2 = try g.add(mkDyn(0, 3, &.{}));
    var a = try g.add(mkDyn(2, 10, &.{ in0, in1 }));
    var b = try g.add(mkDyn(2, 11, &.{ in1, in2 }));
    var c = try g.add(mkDyn(2, 12, &.{ in2, in0 }));

    const seg_layers = @max(@as(usize, 2), total_layers / (num_pockets + 1));
    var salt: i64 = 100;
    var grad_w1: Id = a;

    for (0..num_pockets) |pk| {
        for (0..seg_layers) |li| {
            salt += 1;
            const na = try g.add(mkDyn(1, salt, &.{a})); // slow/light Stream 0 (TMA)
            if ((li % 12) == 0) {
                salt += 1;
                const na_fast = try g.add(mkDyn(4, salt, &.{a})); // fast/heavy Stream 0 (TMA fused)
                _ = try g.union_(na, na_fast);
            }
            salt += 1;
            const nb = try g.add(mkDyn(5, salt, &.{b})); // Stream 1 (TensorCore compute)
            salt += 1;
            const nc = try g.add(mkDyn(1, salt, &.{c})); // Stream 0
            a = na;
            b = nb;
            c = nc;
        }
        if (pk == 0) {
            salt += 1;
            grad_w1 = try g.add(mkDyn(6, salt, &.{a}));
        }

        // Dense cyclic 6x4 pocket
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
                const base = try g.add(mkDyn(if ((col & 1) == 0) 2 else 5, salt, &.{ p0, p1 }));
                if (col == 0 and (row == 2 or row == 4)) {
                    salt += 1;
                    const alt = try g.add(mkDyn(4, salt, &.{ p0, p1 }));
                    _ = try g.union_(base, alt);
                }
                mesh[row * 4 + col] = base;
            }
        }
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
        if ((li % 12) == 0) {
            salt += 1;
            const na_fast = try g.add(mkDyn(4, salt, &.{a}));
            _ = try g.union_(na, na_fast);
        }
        salt += 1;
        const nb = try g.add(mkDyn(5, salt, &.{b}));
        salt += 1;
        const nc = try g.add(mkDyn(1, salt, &.{c}));
        a = na;
        b = nb;
        c = nc;
    }

    salt += 1;
    const logits = try g.add(mkDyn(6, salt, &.{ a, b }));
    salt += 1;
    const kv_out = try g.add(mkDyn(6, salt, &.{ b, c }));
    _ = try g.rebuild();
    return .{ .eg = g, .roots = .{ logits, kv_out, grad_w1 } };
}

pub fn buildZonedDb(allocator: Allocator, num_rows: usize) !struct { db: rel.Database, t_kern: usize } {
    var db = rel.Database.init(allocator);
    errdefer db.deinit();
    const t_kern = try db.addTable(.{ .name = "Kern", .arity = 3, .n_keys = 2, .merge = .min });
    const target_z: u32 = @intCast((num_rows - 1) / snap.v5_zone_rows);
    const rare_start: u32 = target_z * @as(u32, @intCast(snap.v5_zone_rows)) + 1000;

    for (0..num_rows) |i| {
        const iu: u32 = @intCast(i);
        const z: u32 = iu / @as(u32, @intCast(snap.v5_zone_rows));
        // Each 64K-row epoch/partition zone has a cleanly clustered latency band `[z*1000 + 10 .. z*1000 + 509]`!
        const lat: u32 = z * 1000 + 10 + ((iu *% 17) % 500);
        const sym_id: u32 = if (iu >= rare_start and iu < rare_start + 16) 7 else (iu % 7);
        _ = try db.insert(t_kern, &.{ iu, lat, sym_id });
    }
    _ = try db.rebuild();
    return .{ .db = db, .t_kern = @intFromEnum(t_kern) };
}

pub fn run(gpa: Allocator, _: std.Io, out: anytype) !void {
    try out.print("\n--- G30 (v2.4.0): POSIX mmap + EGRPH05 Zone-Maps/SymDict + 3D HW-Schedule Pareto Hybrid k<=3 ---\n", .{});

    const syms = [_][]const u8{
        "conv2d_implicit_gemm",
        "flash_attn_v3",
        "gemm_bf16_tma",
        "layernorm_vec4",
        "rmsnorm_fused",
        "rope_inplace",
        "softmax_online",
        "swiglu_fp8_rare",
    };

    // =========================================================================
    // G30a: True POSIX mmap + EGRPH05 64K-Row Min/Max Zone-Map Pruning (2M rows!)
    // =========================================================================
    {
        var b = try buildZonedDb(gpa, 2_000_000);
        defer b.db.deinit();

        const v5_zm = blk: {
            const p8 = try ParallelPool.init(gpa, 8);
            defer p8.deinit();
            break :blk try snap.saveDatabaseSnapshotEgrph05(gpa, &b.db, .{
                .merkle_sha256 = true,
                .pool = p8,
                .zonemaps = true,
                .symbols = &syms,
            });
        };
        defer gpa.free(v5_zm);
        const v5_nozm = blk: {
            const p8 = try ParallelPool.init(gpa, 8);
            defer p8.deinit();
            break :blk try snap.saveDatabaseSnapshotEgrph05(gpa, &b.db, .{
                .merkle_sha256 = true,
                .pool = p8,
                .zonemaps = false,
            });
        };
        defer gpa.free(v5_nozm);

        const path_2m = "/tmp/egraph_g30_bench_2m.egrph05";
        try writeFilePosix(path_2m, v5_zm);

        // Open via TRUE zero-copy POSIX mmap (`verify_sha256 = false` measures hot build-cache open!)
        const t_open0 = nowNs();
        var mview = try ro_mod.ReadOnlyView.openFileMmap(path_2m, .{ .verify_sha256 = false });
        const t_open1 = nowNs();
        defer mview.deinit();

        const tv = mview.table(0).?;
        const tv_nozm = (try ro_mod.ReadOnlyView.open(v5_nozm, .{ .verify_sha256 = false })).table(0).?;

        // Selective query hitting ONLY the last zone (zone 30 out of 31 -> 30/31 zones skipped = 96.8%!)
        const lo: u32 = 30_100;
        const hi: u32 = 30_250;
        const zskip = tv.zonesSkippedForRange(1, lo, hi);

        const iters: usize = 20;
        var rc_zm: u64 = 0;
        const t0 = nowNs();
        for (0..iters) |_| rc_zm = tv.scanRangeParallel(1, lo, hi, null);
        const t1 = nowNs();

        var rc_nozm: u64 = 0;
        const t2 = nowNs();
        for (0..iters) |_| rc_nozm = tv_nozm.scanRangeParallel(1, lo, hi, null);
        const t3 = nowNs();
        if (rc_zm != rc_nozm) return error.G30ZoneMapMismatch;

        // O(1) full-zone short-circuit query covering 4 full zones (262,144 rows!)
        var rc_full: u64 = 0;
        const t4 = nowNs();
        for (0..1000) |_| rc_full = tv.scanRangeParallel(1, 10_000, 13_999, null);
        const t5 = nowNs();

        // Zone-Map-pruned UTF-8 symbol secondary lookup on unsorted col 2!
        var sym_hits: [32]u32 = undefined;
        var n_sym: usize = 0;
        const t6 = nowNs();
        for (0..iters) |_| n_sym = tv.lookupBySymbol(&mview, 2, "swiglu_fp8_rare", &sym_hits);
        const t7 = nowNs();
        if (n_sym != 16) return error.G30SymLookupMismatch;

        const us_zm = @as(f64, @floatFromInt(t1 - t0)) / @as(f64, @floatFromInt(iters)) / 1e3;
        const us_nozm = @as(f64, @floatFromInt(t3 - t2)) / @as(f64, @floatFromInt(iters)) / 1e3;
        const us_full = @as(f64, @floatFromInt(t5 - t4)) / 1000.0 / 1e3;
        const us_sym = @as(f64, @floatFromInt(t7 - t6)) / @as(f64, @floatFromInt(iters)) / 1e3;

        try out.print(
            "G30a.POSIX mmap + ZoneMaps (2M rows, {d:.2} MiB, skip {d}/{d}): open {d:4.1} us | sel-range {d:5.1} us vs {d:6.1} us no-ZM ({d:.1}x) | 4-zone O(1) {d:4.2} us | sym-lookup {d:5.1} us (rc={d}, syms={d})\n",
            .{
                @as(f64, @floatFromInt(v5_zm.len)) / (1024.0 * 1024.0),
                zskip,
                tv.num_zones,
                @as(f64, @floatFromInt(t_open1 - t_open0)) / 1e3,
                us_zm,
                us_nozm,
                us_nozm / @max(us_zm, 1e-6),
                us_full,
                us_sym,
                rc_zm,
                n_sym,
            },
        );
    }

    // =========================================================================
    // G30b: True POSIX mmap 16-Delta ReadOnlyDeltaChain (200k base + 16 deltas)
    // =========================================================================
    {
        const p4 = try ParallelPool.init(gpa, 4);
        defer p4.deinit();
        var b = try buildZonedDb(gpa, 200_000);
        defer b.db.deinit();

        const base_v5 = try snap.saveDatabaseSnapshotEgrph05(gpa, &b.db, .{
            .merkle_sha256 = true,
            .pool = p4,
            .zonemaps = true,
            .symbols = &syms,
        });
        defer gpa.free(base_v5);
        const bp = "/tmp/egraph_g30_chain_base.egrph05";
        try writeFilePosix(bp, base_v5);

        var dpath_bufs: [16][64]u8 = undefined;
        var dpaths: [16][]const u8 = undefined;
        var prev: []u8 = try gpa.dupe(u8, base_v5);
        defer gpa.free(prev);

        for (0..16) |d| {
            var marker = try snap.captureDeltaBase(gpa, &b.db, prev);
            defer marker.deinit(gpa);
            const du: u32 = @intCast(d);
            for (0..16) |j| {
                const ju: u32 = @intCast(j);
                _ = try b.db.insert(@enumFromInt(b.t_kern), &.{ 500_000 + du * 16 + ju, 3100 + ju * 5, 7 });
            }
            _ = try b.db.rebuild();
            const dbytes = try snap.saveDatabaseDeltaSnapshot(gpa, &b.db, &marker, .{});
            dpaths[d] = std.fmt.bufPrint(&dpath_bufs[d], "/tmp/egraph_g30_chain_d{d}.egrph04", .{d}) catch unreachable;
            try writeFilePosix(dpaths[d], dbytes);
            gpa.free(prev);
            prev = dbytes;
        }

        const t0 = nowNs();
        var mchain = try ro_mod.ReadOnlyDeltaChain.openFilesMmap(bp, &dpaths, .{ .verify_sha256 = true, .pool = p4 });
        const t1 = nowNs();
        const rc = mchain.scanRangeCountParallel(0, 1, 3100, 3250, p4);
        const t2 = nowNs();
        mchain.deinit();

        try out.print(
            "G30b.POSIX mmap 16-Delta Chain (200k v5 + 16 files):            open+16xSHA {d:5.3} ms | sel-range {d:5.1} us (rc={d}, 0 heap read bufs)\n",
            .{
                @as(f64, @floatFromInt(t1 - t0)) / 1e6,
                @as(f64, @floatFromInt(t2 - t1)) / 1e3,
                rc,
            },
        );
    }

    // =========================================================================
    // G30c: 3-Objective Hardware-Schedule Pareto Hybrid k=3 (64L & 256L, 3 roots!)
    // =========================================================================
    {
        const p4 = try ParallelPool.init(gpa, 4);
        defer p4.deinit();
        // op 0=leaf, 1=slow_light_s0, 2=join_any, 3=cyc, 4=fast_heavy_s0, 5=comp_s1, 6=head
        const costs = [_]f64{ 1.0, 5.0, 3.0, 15.0, 1.5, 4.0, 1.0 };
        const out_b = [_]u64{ 1024, 2048, 4096, 16384, 8192, 4096, 2048 };
        const scr_b = [_]u64{ 0, 0, 2048, 8192, 8192, 4096, 0 };
        const smask = [_]u8{ 0b11, 0b01, 0b11, 0b11, 0b01, 0b10, 0b11 };
        const cf = DynHwCost{ .costs = &costs, .out_b = &out_b, .scr_b = &scr_b, .smask = &smask };

        for ([_]struct { lbl: []const u8, layers: usize, pockets: usize }{
            .{ .lbl = "64L ", .layers = 64, .pockets = 1 },
            .{ .lbl = "256L", .layers = 256, .pockets = 4 },
        }) |cfg| {
            var g = try build3HighwayHwGraph(gpa, cfg.layers, cfg.pockets);
            defer g.eg.deinit();
            const t0 = nowNs();
            var r1 = try extract_hybrid.extractHybridHwPareto(DynNode, NoAnalysis, DynHwCost, gpa, &g.eg, &cf, &g.roots, .{ .num_streams = 2 });
            const t1 = nowNs();
            var r4 = try extract_hybrid.extractHybridHwPareto(DynNode, NoAnalysis, DynHwCost, gpa, &g.eg, &cf, &g.roots, .{ .num_streams = 2, .pool = p4 });
            const t2 = nowNs();
            defer r1.deinit(gpa);
            defer r4.deinit(gpa);

            if (r1.is_exact or r4.is_exact or r1.local_exact != r4.local_exact or
                !r1.barrier_segmented or !r4.barrier_segmented or r1.points.len != r4.points.len) return error.G30HwParetoMismatch;
            for (r1.points, r4.points) |pt1, pt4| {
                if (pt1.peak_bytes != pt4.peak_bytes or
                    @as(u64, @bitCast(pt1.cost)) != @as(u64, @bitCast(pt4.cost)) or
                    @as(u64, @bitCast(pt1.makespan)) != @as(u64, @bitCast(pt4.makespan)))
                    return error.G30HwParetoMismatch;
                _ = try extract_hybrid.verifyHybridHwSchedule(DynNode, DynHwCost, gpa, &pt1.dag, pt1.schedule, &cf, 2);
                _ = try extract_hybrid.verifyHybridHwSchedule(DynNode, DynHwCost, gpa, &pt4.dag, pt4.schedule, &cf, 2);
            }
            var min_mk = std.math.inf(f64);
            var min_cost = std.math.inf(f64);
            for (r1.points) |pt| {
                if (pt.makespan < min_mk) min_mk = pt.makespan;
                if (pt.cost < min_cost) min_cost = pt.cost;
            }
            const ms1 = @as(f64, @floatFromInt(t1 - t0)) / 1e6;
            const ms4 = @as(f64, @floatFromInt(t2 - t1)) / 1e6;
            try out.print(
                "G30c.3D HW Pareto Hybrid {s} (3R, {d} cls, k3={d}):          1T {d:6.2} ms | 4T {d:6.2} ms ({d:.2}x) | exact={} local_exact={} barrier={} pts={d}, peak={d}..{d} KiB, mk={d:.1} vs cost={d:.1} ({d:.2}x overlap)\n",
                .{
                    cfg.lbl,
                    g.eg.classCount(),
                    r1.stats.three_vertex_cuts,
                    ms1,
                    ms4,
                    ms1 / @max(ms4, 1e-6),
                    r1.is_exact,
                    r1.local_exact,
                    r1.barrier_segmented,
                    r1.points.len,
                    r1.points[0].peak_bytes / 1024,
                    r1.points[r1.points.len - 1].peak_bytes / 1024,
                    min_mk,
                    min_cost,
                    min_cost / @max(min_mk, 1e-6),
                },
            );
        }
    }
}
