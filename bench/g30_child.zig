//! Isolated ReleaseFast G30 child for benchmark wall/RSS measurements.
//! Run `prep` once, then `g30a_2m`, `g30a_200k`, `g30b`, or `g30c`.
const std = @import("std");
const eg = @import("egraph");
const bench = @import("g30.zig");
const snap = eg.snapshot;
const ro = eg.readonly_view;

fn nowNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}
fn ms(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e6;
}
const symbols = [_][]const u8{
    "conv2d_implicit_gemm", "flash_attn_v3", "gemm_bf16_tma",  "layernorm_vec4",
    "rmsnorm_fused",        "rope_inplace",  "softmax_online", "swiglu_fp8_rare",
};

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, alloc);
    defer it.deinit();
    _ = it.next();
    const mode = it.next() orelse return error.MissingMode;
    var buf: [2048]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    const out = &writer.interface;
    if (std.mem.eql(u8, mode, "prep")) {
        const pool = try eg.parallel.ParallelPool.init(alloc, 8);
        defer pool.deinit();
        for ([_]usize{ 2_000_000, 200_000 }) |rows| {
            var built = try bench.buildZonedDb(alloc, rows);
            defer built.db.deinit();
            const base = try snap.saveDatabaseSnapshotEgrph05(alloc, &built.db, .{
                .merkle_sha256 = true,
                .pool = pool,
                .zonemaps = true,
                .symbols = &symbols,
            });
            defer alloc.free(base);
            try bench.writeFilePosix(if (rows == 200_000) "/tmp/g30_wait4_200k.egrph05" else "/tmp/g30_wait4_2m.egrph05", base);
            if (rows == 200_000) {
                var prev = try alloc.dupe(u8, base);
                defer alloc.free(prev);
                for (0..16) |d| {
                    var marker = try snap.captureDeltaBase(alloc, &built.db, prev);
                    defer marker.deinit(alloc);
                    for (0..16) |j| _ = try built.db.insert(@enumFromInt(built.t_kern), &.{
                        @intCast(500_000 + d * 16 + j), @intCast(3100 + j * 5), 7,
                    });
                    _ = try built.db.rebuild();
                    const bytes = try snap.saveDatabaseDeltaSnapshot(alloc, &built.db, &marker, .{});
                    var path_buf: [64]u8 = undefined;
                    const path = try std.fmt.bufPrint(&path_buf, "/tmp/g30_wait4_d{d}.egrph04", .{d});
                    try bench.writeFilePosix(path, bytes);
                    alloc.free(prev);
                    prev = bytes;
                }
            }
            try out.print("prep rows={d} bytes={d}\n", .{ rows, base.len });
        }
    } else if (std.mem.eql(u8, mode, "g30a_2m") or std.mem.eql(u8, mode, "g30a_200k")) {
        const large = std.mem.eql(u8, mode, "g30a_2m");
        const start = nowNs();
        var view = try ro.ReadOnlyView.openFileMmap(if (large) "/tmp/g30_wait4_2m.egrph05" else "/tmp/g30_wait4_200k.egrph05", .{ .verify_sha256 = false });
        defer view.deinit();
        const opened = nowNs();
        const table = view.table(0).?;
        const lo: u32 = if (large) 30_100 else 3100;
        const hi: u32 = if (large) 30_250 else 3250;
        const count = table.scanRangeParallel(1, lo, hi, null);
        const scanned = nowNs();
        var hits: [32]u32 = undefined;
        const found = table.lookupBySymbol(&view, 2, "swiglu_fp8_rare", &hits);
        const end = nowNs();
        if (count != (if (large) @as(u64, 10242) else 1022) or found != 16) return error.QueryMismatch;
        try out.print("open={d:.3}ms range={d:.3}ms sym={d:.3}ms total={d:.3}ms skip={d}/{d} rc={d} syms={d}\n", .{
            ms(opened - start),                    ms(scanned - opened), ms(end - scanned), ms(end - start),
            table.zonesSkippedForRange(1, lo, hi), table.num_zones,      count,             found,
        });
    } else if (std.mem.eql(u8, mode, "g30b")) {
        var bufs: [16][64]u8 = undefined;
        var paths: [16][]const u8 = undefined;
        for (0..16) |d| paths[d] = try std.fmt.bufPrint(&bufs[d], "/tmp/g30_wait4_d{d}.egrph04", .{d});
        const start = nowNs();
        var chain = try ro.ReadOnlyDeltaChain.openFilesMmap("/tmp/g30_wait4_200k.egrph05", &paths, .{ .verify_sha256 = true });
        defer chain.deinit();
        const opened = nowNs();
        const count = chain.scanRangeCountParallel(0, 1, 3100, 3250, null);
        const end = nowNs();
        if (count != 1278) return error.QueryMismatch;
        try out.print("open+16xSHA={d:.3}ms sel-range={d:.3}ms total={d:.3}ms rc={d}\n", .{ ms(opened - start), ms(end - opened), ms(end - start), count });
    } else if (std.mem.eql(u8, mode, "g30c")) {
        const pool = try eg.parallel.ParallelPool.init(alloc, 4);
        defer pool.deinit();
        var built = try bench.build3HighwayHwGraph(alloc, 256, 4);
        defer built.eg.deinit();
        const cf = bench.DynHwCost{
            .costs = &.{ 1.0, 5.0, 3.0, 15.0, 1.5, 4.0, 1.0 },
            .out_b = &.{ 1024, 2048, 4096, 16384, 8192, 4096, 2048 },
            .scr_b = &.{ 0, 0, 2048, 8192, 8192, 4096, 0 },
            .smask = &.{ 0b11, 0b01, 0b11, 0b11, 0b01, 0b10, 0b11 },
        };
        const start = nowNs();
        var result = try eg.extract_hybrid.extractHybridHwPareto(eg.dsl.DynNode, eg.NoAnalysis, bench.DynHwCost, alloc, &built.eg, &cf, &built.roots, .{ .num_streams = 2, .pool = pool });
        const end = nowNs();
        defer result.deinit(alloc);
        if (result.is_exact or result.local_exact or !result.barrier_segmented or result.points.len != 3) return error.ExtractionMismatch;
        try out.print("256L_4T={d:.3}ms exact={} local_exact={} barrier={} pts={d} k3={d}\n", .{ ms(end - start), result.is_exact, result.local_exact, result.barrier_segmented, result.points.len, result.stats.three_vertex_cuts });
    } else return error.InvalidMode;
    try out.flush();
}
