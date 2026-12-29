//! G20 (v1.4.0) Benchmarks:
//! - G20a: Relational Term-Table Tree & Exact Shared-DAG Extraction (16L/32L/64L ML DAGs vs Rust egglog)
//! - G20b: Zero-Copy Streaming EGRPH03 Database Snapshot Save/Verify/Load (100k rows vs Rust egglog re-materialize)
//! - G20c: Incremental O(delta) EGraph checkpoint()/rollback() on 50k-node graph vs full clone
const std = @import("std");
const eg = @import("egraph");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Id = eg.Id;
const rel = eg.relational;

fn elapsedNs(start: Io.Timestamp, end: Io.Timestamp) u64 {
    return @intCast(start.durationTo(end).nanoseconds);
}

fn avgDiv(ns: u64, runs: usize, div: f64) f64 {
    return @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(runs)) / div;
}

// ============================================================================
// G20a: Relational Term-Table Extraction (16L / 32L / 64L Shared ML Transformer DAGs)
// ============================================================================

fn buildMlRelGraph(allocator: Allocator, layers: usize) !struct {
    db: rel.Database,
    specs: [6]eg.TermTableSpec,
    root: rel.Value,
} {
    var db = rel.Database.init(allocator);
    errdefer db.deinit();

    // Constructor tables identical to bench/egglog_g20_extract_snap.rs!
    const t_in = try db.addTable(.{ .name = "Input", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b10 });
    const t_mm = try db.addTable(.{ .name = "MatMul", .arity = 3, .n_keys = 2, .eq_sort_mask = 0b111 });
    const t_bias = try db.addTable(.{ .name = "AddBias", .arity = 3, .n_keys = 2, .eq_sort_mask = 0b111 });
    const t_act = try db.addTable(.{ .name = "Act", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b11 });
    const t_fused = try db.addTable(.{ .name = "FusedMMBA", .arity = 4, .n_keys = 3, .eq_sort_mask = 0b1111 });
    const t_res = try db.addTable(.{ .name = "Residual", .arity = 3, .n_keys = 2, .eq_sort_mask = 0b111 });

    var prev = try db.makeId();
    _ = try db.insert(t_in, &.{ 0, prev });

    for (0..layers) |l| {
        const w = try db.makeId();
        _ = try db.insert(t_in, &.{ @intCast(l * 2 + 1), w });
        const b = try db.makeId();
        _ = try db.insert(t_in, &.{ @intCast(l * 2 + 2), b });

        // Unfused chain: Act(AddBias(MatMul(prev, w), b)) -> cost 10 + 3 + 2 = 15
        const mm = try db.makeId();
        _ = try db.insert(t_mm, &.{ prev, w, mm });
        const ab = try db.makeId();
        _ = try db.insert(t_bias, &.{ mm, b, ab });
        const act = try db.makeId();
        _ = try db.insert(t_act, &.{ ab, act });

        // Fused kernel: FusedMMBA(prev, w, b) -> cost 9, unioned into `act`!
        const fused = try db.makeId();
        _ = try db.insert(t_fused, &.{ prev, w, b, fused });
        _ = try db.union_(act, fused);

        // Residual skip connection: Residual(prev, act) -> creates exponential 2^L shared DAG!
        const res = try db.makeId();
        _ = try db.insert(t_res, &.{ prev, act, res });
        prev = res;
    }
    _ = try db.rebuild();

    return .{
        .db = db,
        .specs = .{
            .{ .table = t_in, .base_cost = 1.0 },
            .{ .table = t_mm, .base_cost = 10.0 },
            .{ .table = t_bias, .base_cost = 3.0 },
            .{ .table = t_act, .base_cost = 2.0 },
            .{ .table = t_fused, .base_cost = 9.0 },
            .{ .table = t_res, .base_cost = 2.0 },
        },
        .root = db.find(prev),
    };
}

fn extractBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    const runs: usize = 5;
    for ([_]usize{ 16, 32, 64 }) |layers| {
        var fx = try buildMlRelGraph(allocator, layers);
        defer fx.db.deinit();

        // Exact expected DAG cost: 1 base input + L * (w(1) + b(1) + FusedMMBA(9) + Residual(2)) = 1 + 13*L
        const expected_dag_cost: f64 = @floatFromInt(1 + 13 * layers);
        var tree_ns: u64 = 0;
        var dag_ns: u64 = 0;
        var opt_dag_cost: f64 = 0;
        var opt_nodes: usize = 0;

        for (0..runs) |_| {
            const t0 = Io.Clock.awake.now(io);
            var tr = try fx.db.extractTree(allocator, &fx.specs, &.{fx.root}, .{});
            tree_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            if (tr.dagCost() != expected_dag_cost) return error.G20ExtractRegression;
            tr.deinit(allocator);

            const t1 = Io.Clock.awake.now(io);
            var dg = try fx.db.extractDagOptimal(allocator, &fx.specs, &.{fx.root}, .{});
            dag_ns += elapsedNs(t1, Io.Clock.awake.now(io));
            if (!dg.is_exact or dg.total_cost != expected_dag_cost) return error.G20ExtractRegression;
            opt_dag_cost = dg.total_cost;
            opt_nodes = dg.nodeCount();
            dg.deinit(allocator);
        }

        try out.print("G20a.RelExtract {:2}L ML DAG (Tree / Exact-DAG):     {d:6.3} / {d:6.3} ms  (dag_cost={d:.0}, nodes={}, exact=true)\n", .{
            layers,
            avgDiv(tree_ns, runs, 1e6),
            avgDiv(dag_ns, runs, 1e6),
            opt_dag_cost,
            opt_nodes,
        });
    }
}

// ============================================================================
// G20b: Zero-Copy Streaming EGRPH03 Snapshot Save/Verify/Load (100k Rows)
// ============================================================================

const tc_rules = [_]rel.RelationalRule{
    .{ .name = "e-p", .query = .{ .atoms = &.{.{ .table = @enumFromInt(0), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }} }, .actions = &.{.{ .insert = .{ .table = @enumFromInt(1), .args = &.{ .{ .variable = 0 }, .{ .variable = 1 } } } }} },
    .{ .name = "ext", .query = .{ .atoms = &.{ .{ .table = @enumFromInt(1), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } }, .{ .table = @enumFromInt(0), .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } } } }, .actions = &.{.{ .insert = .{ .table = @enumFromInt(1), .args = &.{ .{ .variable = 0 }, .{ .variable = 2 } } } }} },
};

fn build100kDb(allocator: Allocator) !rel.Database {
    var db = rel.Database.init(allocator);
    errdefer db.deinit();
    const edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
    _ = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });
    for (0..179) |comp| {
        const base: rel.Value = @intCast(comp * 33);
        for (0..32) |step| {
            _ = try db.insert(edge, &.{ base + @as(rel.Value, @intCast(step)), base + @as(rel.Value, @intCast(step + 1)) });
        }
        _ = try db.insert(edge, &.{ base + 29, base + 31 });
    }
    if (!(try db.runRules(&tc_rules, 64)).saturated) return error.G20SnapRegression;
    return db;
}

fn snapshotBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    const runs: usize = 5;
    var db = try build100kDb(allocator);
    defer db.deinit();
    const total_rows = db.getTable(@enumFromInt(0)).rowCount() + db.getTable(@enumFromInt(1)).rowCount();

    var save_ns: u64 = 0;
    var ver_ns: u64 = 0;
    var load_ns: u64 = 0;
    var remat_ns: u64 = 0;
    var snap_bytes_len: usize = 0;

    for (0..runs) |_| {
        const t0 = Io.Clock.awake.now(io);
        const bytes = try eg.saveDatabaseSnapshot(allocator, &db);
        const t1 = Io.Clock.awake.now(io);
        const hdr = try eg.verifyDatabaseSnapshot(bytes);
        const t2 = Io.Clock.awake.now(io);
        var loaded = try eg.loadDatabaseSnapshot(allocator, bytes);
        const t3 = Io.Clock.awake.now(io);

        save_ns += elapsedNs(t0, t1);
        ver_ns += elapsedNs(t1, t2);
        load_ns += elapsedNs(t2, t3);
        snap_bytes_len = bytes.len;
        if (hdr.total_rows != total_rows or loaded.getTable(@enumFromInt(1)).rowCount() != 179 * 528) {
            loaded.deinit();
            allocator.free(bytes);
            return error.G20SnapRegression;
        }
        loaded.deinit();
        allocator.free(bytes);

        const r0 = Io.Clock.awake.now(io);
        var fresh = try build100kDb(allocator);
        remat_ns += elapsedNs(r0, Io.Clock.awake.now(io));
        fresh.deinit();
    }

    try out.print("G20b.EGRPH03 {} rows (save / sha256 / load):   {d:6.3} / {d:6.3} / {d:6.3} ms vs Zig remat {d:6.3} ms ({d:.1} KiB)\n", .{
        total_rows,
        avgDiv(save_ns, runs, 1e6),
        avgDiv(ver_ns, runs, 1e6),
        avgDiv(load_ns, runs, 1e6),
        avgDiv(remat_ns, runs, 1e6),
        @as(f64, @floatFromInt(snap_bytes_len)) / 1024.0,
    });
}

// ============================================================================
// G20c: O(delta) checkpoint() / rollback() on 50,000-Node E-Graph vs Full Clone
// ============================================================================

const CpLang = union(enum) {
    num: i64,
    add: [2]Id,
    mul: [2]Id,
    pub fn children(self: *const @This()) []const Id {
        return switch (self.*) {
            .num => &.{},
            .add => |*ch| ch,
            .mul => |*ch| ch,
        };
    }
    pub fn childrenMut(self: *@This()) []Id {
        return switch (self.*) {
            .num => &.{},
            .add => |*ch| ch,
            .mul => |*ch| ch,
        };
    }
};

fn checkpointBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    var g = eg.EGraph(CpLang, eg.NoAnalysis).init(allocator);
    defer g.deinit();
    const n_blocks: usize = 10_000; // 50,000 initial e-nodes!
    var roots: [64]Id = undefined;
    var leaves_a: [64]Id = undefined;
    var leaves_b: [64]Id = undefined;
    for (0..n_blocks) |i| {
        const a = try g.add(.{ .num = @intCast(i * 2) });
        const b = try g.add(.{ .num = @intCast(i * 2 + 1) });
        const s = try g.add(.{ .add = .{ a, b } });
        const m = try g.add(.{ .mul = .{ s, a } });
        const r = try g.add(.{ .add = .{ m, b } });
        if (i < 64) {
            roots[i] = r;
            leaves_a[i] = a;
            leaves_b[i] = b;
        }
    }
    _ = try g.rebuild();
    const base_nodes = g.nodeCount();
    const base_classes = g.classCount();

    const runs: usize = 20;
    var cp_ns: u64 = 0;
    for (0..runs) |_| {
        const t0 = Io.Clock.awake.now(io);
        const cp = try g.checkpoint();
        for (0..64) |i| {
            const alt = try g.add(.{ .add = .{ leaves_b[i], leaves_a[i] } });
            _ = try g.union_(roots[i], alt);
        }
        _ = try g.rebuild();
        try g.rollback(cp);
        cp_ns += elapsedNs(t0, Io.Clock.awake.now(io));
        if (g.nodeCount() != base_nodes or g.classCount() != base_classes) return error.G20CheckpointRegression;
    }
    try g.checkInvariants();

    // Baseline: full EGRPH01 snapshot clone + reload of the 50k-node e-graph
    const clone_runs: usize = 5;
    var clone_ns: u64 = 0;
    for (0..clone_runs) |_| {
        const t0 = Io.Clock.awake.now(io);
        const snap_b = try eg.saveSnapshot(CpLang, eg.NoAnalysis, allocator, &g);
        var cloned = try eg.loadSnapshot(CpLang, eg.NoAnalysis, allocator, snap_b);
        allocator.free(snap_b);
        for (0..64) |i| {
            const alt = try cloned.add(.{ .add = .{ leaves_b[i], leaves_a[i] } });
            _ = try cloned.union_(roots[i], alt);
        }
        _ = try cloned.rebuild();
        cloned.deinit();
        clone_ns += elapsedNs(t0, Io.Clock.awake.now(io));
    }

    const cp_us = avgDiv(cp_ns, runs, 1e3);
    const clone_us = avgDiv(clone_ns, clone_runs, 1e3);
    try out.print("G20c.Checkpoint+64-rewrite+Rollback (50k nodes):  {d:6.1} us vs full clone {d:7.1} us ({d:.1}x faster, exact=true)\n", .{
        cp_us,
        clone_us,
        clone_us / @max(cp_us, 0.001),
    });
}

pub fn run(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    try out.print("\n--- G20 (v1.4.0) Relational Exact DAG Extraction, Streaming EGRPH03 & O(delta) Checkpoints ---\n", .{});
    try extractBench(allocator, io, out);
    try snapshotBench(allocator, io, out);
    try checkpointBench(allocator, io, out);
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    var buffer: [8192]u8 = undefined;
    var stdout_writer: Io.File.Writer = .init(.stdout(), init.io, &buffer);
    var args = try init.minimal.args.iterateAllocator(init.gpa);
    defer args.deinit();
    _ = args.next();
    if (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--extract-only")) {
            try extractBench(init.gpa, init.io, &stdout_writer.interface);
        } else if (std.mem.eql(u8, arg, "--snapshot-only")) {
            try snapshotBench(init.gpa, init.io, &stdout_writer.interface);
        } else if (std.mem.eql(u8, arg, "--checkpoint-only")) {
            try checkpointBench(init.gpa, init.io, &stdout_writer.interface);
        } else return error.InvalidArgument;
    } else {
        try run(init.gpa, init.io, &stdout_writer.interface);
    }
    try stdout_writer.interface.flush();
}
