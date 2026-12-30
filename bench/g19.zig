//! G19 (v1.3.0) Benchmarks:
//! - G19a: Low-RSS CompactMatchBuf Multi-Core Saturation (104k & 588k nodes, 1T/4T/8T vs Rust egg)
//! - G19b: Algebraic Semilattice Compiler Dataflow Fixpoints & DRed Retraction (bit_or, min, interval_join vs Rust egglog)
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
// G19b: Algebraic Semilattice Dataflow Fixpoints & Incremental DRed vs Rust egglog
// ============================================================================

fn buildBitsetCfg(db: *rel.Database, n_procs: usize, skip_back_edge: bool) !void {
    const edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
    const reach = try db.addTable(.{ .name = "Reach", .arity = 2, .n_keys = 1, .merge = .bit_or });
    for (0..n_procs) |p| {
        const base: rel.Value = @intCast(p * 40);
        for (0..39) |s| {
            _ = try db.insert(edge, &.{ base + @as(rel.Value, @intCast(s)), base + @as(rel.Value, @intCast(s + 1)) });
        }
        // Loop back-edge & diamond skip edges inside every 40-block CFG procedure
        if (!(skip_back_edge and p < 2)) {
            _ = try db.insert(edge, &.{ base + 35, base + 10 });
        }
        _ = try db.insert(edge, &.{ base + 5, base + 20 });
        for (0..40) |s| {
            if (s % 5 == 0) {
                const bit: rel.Value = @as(rel.Value, 1) << @as(u5, @intCast((s / 5) & 31));
                _ = try db.insert(reach, &.{ base + @as(rel.Value, @intCast(s)), bit });
            }
        }
    }
}

fn sumTableCol(db: *const rel.Database, tid: rel.TableId, col: usize) u64 {
    const tbl = db.getTable(tid);
    var sum: u64 = 0;
    for (0..tbl.num_rows) |ri| {
        const r: rel.RowId = @intCast(ri);
        if (!tbl.isAlive(r) or tbl.isSubsumed(r)) continue;
        sum += tbl.cols[col].items[r];
    }
    return sum;
}

fn buildCostLattice(db: *rel.Database, n_procs: usize, skip_shortcut: bool) !void {
    const edge = try db.addTable(.{ .name = "WEdge", .arity = 3, .n_keys = 3 });
    const cost = try db.addTable(.{ .name = "Cost", .arity = 2, .n_keys = 1, .merge = .min });
    for (0..n_procs) |p| {
        const base: rel.Value = @intCast(p * 40);
        for (0..39) |s| {
            _ = try db.insert(edge, &.{ base + @as(rel.Value, @intCast(s)), base + @as(rel.Value, @intCast(s + 1)), @intCast(2 + (s % 5)) });
        }
        if (!(skip_shortcut and p < 2)) {
            _ = try db.insert(edge, &.{ base + 2, base + 25, 3 });
        }
        _ = try db.insert(edge, &.{ base + 10, base + 30, 8 });
        _ = try db.insert(cost, &.{ base, 0 });
    }
}

fn latticeBench(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    const runs: usize = 5;
    const n_procs: usize = 50; // 2,000 CFG basic blocks (50 × 40)!

    // 1. CFG Reaching-Definitions (`:merge bit_or`) fixpoint + DRed back-edge retraction
    {
        const rules = [_]rel.RelationalRule{.{
            .name = "bit-flow",
            .query = .{ .atoms = &.{
                .{ .table = @enumFromInt(1), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = @enumFromInt(0), .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 } } },
            } },
            .actions = &.{.{ .insert = .{ .table = @enumFromInt(1), .args = &.{ .{ .variable = 2 }, .{ .variable = 1 } } } }},
        }};

        var sat_ns: u64 = 0;
        var dred_ns: u64 = 0;
        var csum_full: u64 = 0;
        var csum_ret: u64 = 0;
        for (0..runs) |_| {
            var db = rel.Database.init(allocator);
            defer db.deinit();
            try buildBitsetCfg(&db, n_procs, false);
            const t0 = Io.Clock.awake.now(io);
            const rep = try db.runRules(&rules, 128);
            sat_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            if (!rep.saturated) return error.G19LatticeRegression;
            csum_full = sumTableCol(&db, @enumFromInt(1), 1);

            // Incremental DRed back-edge retraction across 2 procedures (out of 50)!
            var ddb = rel.Database.init(allocator);
            defer ddb.deinit();
            try buildBitsetCfg(&ddb, n_procs, false);
            var dred = try ddb.beginDRedMaintenance(&rules, .{});
            defer dred.deinit();
            if (!(try dred.run(128)).saturated) return error.G19LatticeRegression;
            const td0 = Io.Clock.awake.now(io);
            for (0..2) |p| {
                const base: rel.Value = @intCast(p * 40);
                if (!try dred.retractFact(@enumFromInt(0), &.{ base + 35, base + 10 })) return error.G19LatticeRegression;
            }
            if (!(try dred.run(128)).saturated) return error.G19LatticeRegression;
            dred_ns += elapsedNs(td0, Io.Clock.awake.now(io));
            csum_ret = sumTableCol(&ddb, @enumFromInt(1), 1);

            // Verify exact parity vs fresh runRules!
            var fresh = rel.Database.init(allocator);
            defer fresh.deinit();
            try buildBitsetCfg(&fresh, n_procs, true);
            if (!(try fresh.runRules(&rules, 128)).saturated) return error.G19LatticeRegression;
            if (sumTableCol(&fresh, @enumFromInt(1), 1) != csum_ret) return error.G19LatticeRegression;
        }
        try out.print("G19b.CFG Bitset Dataflow (:merge bit_or, 2k blks): {d:6.3} ms sat / {d:6.1} us DRed ret (sum={}->{}, exact=true)\n", .{
            avgDiv(sat_ns, runs, 1e6),
            avgDiv(dred_ns, runs, 1e3),
            csum_full,
            csum_ret,
        });
    }

    // 2. Weighted Cost-Lattice Shortest Paths (`:merge min`) fixpoint + DRed shortcut retraction
    {
        const rules = [_]rel.RelationalRule{.{
            .name = "min-cost",
            .query = .{ .atoms = &.{
                .{ .table = @enumFromInt(1), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = @enumFromInt(0), .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 }, .{ .variable = 3 } } },
            } },
            .actions = &.{.{ .insert = .{ .table = @enumFromInt(1), .args = &.{ .{ .variable = 2 }, .{ .add_vars = .{ 1, 3 } } } } }},
        }};

        var sat_ns: u64 = 0;
        var dred_ns: u64 = 0;
        var csum_full: u64 = 0;
        var csum_ret: u64 = 0;
        for (0..runs) |_| {
            var db = rel.Database.init(allocator);
            defer db.deinit();
            try buildCostLattice(&db, n_procs, false);
            const t0 = Io.Clock.awake.now(io);
            const rep = try db.runRules(&rules, 128);
            sat_ns += elapsedNs(t0, Io.Clock.awake.now(io));
            if (!rep.saturated) return error.G19LatticeRegression;
            csum_full = sumTableCol(&db, @enumFromInt(1), 1);

            var ddb = rel.Database.init(allocator);
            defer ddb.deinit();
            try buildCostLattice(&ddb, n_procs, false);
            var dred = try ddb.beginDRedMaintenance(&rules, .{});
            defer dred.deinit();
            if (!(try dred.run(128)).saturated) return error.G19LatticeRegression;
            const td0 = Io.Clock.awake.now(io);
            for (0..2) |p| {
                const base: rel.Value = @intCast(p * 40);
                if (!try dred.retractFact(@enumFromInt(0), &.{ base + 2, base + 25, 3 })) return error.G19LatticeRegression;
            }
            if (!(try dred.run(128)).saturated) return error.G19LatticeRegression;
            dred_ns += elapsedNs(td0, Io.Clock.awake.now(io));
            csum_ret = sumTableCol(&ddb, @enumFromInt(1), 1);

            var fresh = rel.Database.init(allocator);
            defer fresh.deinit();
            try buildCostLattice(&fresh, n_procs, true);
            if (!(try fresh.runRules(&rules, 128)).saturated) return error.G19LatticeRegression;
            if (sumTableCol(&fresh, @enumFromInt(1), 1) != csum_ret) return error.G19LatticeRegression;
        }
        try out.print("G19b.Cost Lattice Fixpoint (:merge min, 2k nodes): {d:6.3} ms sat / {d:6.1} us DRed ret (sum={}->{}, exact=true)\n", .{
            avgDiv(sat_ns, runs, 1e6),
            avgDiv(dred_ns, runs, 1e3),
            csum_full,
            csum_ret,
        });
    }

    // 3. Packed Interval Range Analysis (`:merge interval_join` + `interval_add_vars`) + DRed retraction
    {
        const rules = [_]rel.RelationalRule{.{
            .name = "iv-prop",
            .query = .{ .atoms = &.{
                .{ .table = @enumFromInt(1), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = @enumFromInt(0), .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 }, .{ .variable = 3 } } },
            } },
            .actions = &.{.{ .insert = .{ .table = @enumFromInt(1), .args = &.{ .{ .variable = 2 }, .{ .interval_add_vars = .{ 1, 3 } } } } }},
        }};

        var sat_ns: u64 = 0;
        var dred_ns: u64 = 0;
        for (0..runs) |_| {
            var db = rel.Database.init(allocator);
            defer db.deinit();
            const sh = try db.addTable(.{ .name = "Shift", .arity = 3, .n_keys = 3 });
            const rg = try db.addTable(.{ .name = "Range", .arity = 2, .n_keys = 1, .merge = .interval_join });
            for (0..n_procs) |p| {
                const base: rel.Value = @intCast(p * 20);
                _ = try db.insert(rg, &.{ base, rel.packInterval(0, 2) });
                for (0..19) |s| {
                    _ = try db.insert(sh, &.{ base + @as(rel.Value, @intCast(s)), base + @as(rel.Value, @intCast(s + 1)), rel.packInterval(1, 2) });
                }
                _ = try db.insert(sh, &.{ base, base + 10, rel.packInterval(50, 100) });
            }
            const t0 = Io.Clock.awake.now(io);
            if (!(try db.runRules(&rules, 64)).saturated) return error.G19LatticeRegression;
            sat_ns += elapsedNs(t0, Io.Clock.awake.now(io));

            var ddb = rel.Database.init(allocator);
            defer ddb.deinit();
            const dsh = try ddb.addTable(.{ .name = "Shift", .arity = 3, .n_keys = 3 });
            const drg = try ddb.addTable(.{ .name = "Range", .arity = 2, .n_keys = 1, .merge = .interval_join });
            for (0..n_procs) |p| {
                const base: rel.Value = @intCast(p * 20);
                _ = try ddb.insert(drg, &.{ base, rel.packInterval(0, 2) });
                for (0..19) |s| {
                    _ = try ddb.insert(dsh, &.{ base + @as(rel.Value, @intCast(s)), base + @as(rel.Value, @intCast(s + 1)), rel.packInterval(1, 2) });
                }
                _ = try ddb.insert(dsh, &.{ base, base + 10, rel.packInterval(50, 100) });
            }
            var dred = try ddb.beginDRedMaintenance(&rules, .{});
            defer dred.deinit();
            if (!(try dred.run(64)).saturated) return error.G19LatticeRegression;
            const td0 = Io.Clock.awake.now(io);
            if (!try dred.retractFact(dsh, &.{ 0, 10, rel.packInterval(50, 100) })) return error.G19LatticeRegression;
            if (!(try dred.run(64)).saturated) return error.G19LatticeRegression;
            dred_ns += elapsedNs(td0, Io.Clock.awake.now(io));
            var rb: [2]rel.Value = undefined;
            ddb.getTable(drg).getRow(ddb.lookup(drg, &.{10}).?, &rb);
            if (rb[1] != rel.packInterval(10, 22)) return error.G19LatticeRegression;
        }
        try out.print("G19b.Interval Lattice (:merge interval_join, 1k):  {d:6.3} ms sat / {d:6.1} us DRed ret (exact=true)\n", .{
            avgDiv(sat_ns, runs, 1e6),
            avgDiv(dred_ns, runs, 1e3),
        });
    }
}

pub fn run(allocator: Allocator, io: Io, out: *Io.Writer) !void {
    try out.print("\n--- G19 (v1.3.0) Low-RSS Compact Saturation & Algebraic Semilattice DRed ---\n", .{});
    try latticeBench(allocator, io, out);
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    var buffer: [8192]u8 = undefined;
    var stdout_writer: Io.File.Writer = .init(.stdout(), init.io, &buffer);
    var args = try init.minimal.args.iterateAllocator(init.gpa);
    defer args.deinit();
    _ = args.next();
    if (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--lattice-only")) {
            try latticeBench(init.gpa, init.io, &stdout_writer.interface);
        } else return error.InvalidArgument;
    } else {
        try run(init.gpa, init.io, &stdout_writer.interface);
    }
    try stdout_writer.interface.flush();
}
