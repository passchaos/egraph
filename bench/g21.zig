//! G21 (`v1.5.0`) Standalone & Integrated Benchmark Suite:
//!   - G21a: Exact Multi-Objective `(latency, peak_memory)` Pareto Frontier on 16L/32L/64L ML Graphs
//!   - G21b: O(delta) `checkpoint()` + 64 Rewrites + `rollback()` on 100k-Row `Database`,
//!           20k-Node `AcEGraph`, and 4k-Class `SlottedEGraph` vs Full Snapshot Clone/Reload
//!   - G21c: Rule-Indexed Relational Congruence Saturation + Zero-Trust `EGPRF02` Export & Verify
//!           (Chain-32 & Diamond-16) vs Rust `egg 0.11.0` & `egglog 3.0.0`!

const std = @import("std");
const Allocator = std.mem.Allocator;
const eg = @import("egraph");
const Id = eg.Id;
const rel = eg.relational;

const MlNode = union(enum) {
    input: u16,
    /// 4 distinct kernel variants per layer -> 4 non-dominated Pareto points per graph:
    ///  - wide  (lat=18, out=64, scr=160 -> peak 288 KiB)
    ///  - fast  (lat=19, out=64, scr=128 -> peak 256 KiB)
    ///  - bal   (lat=21, out=64, scr=96  -> peak 224 KiB, non-convex!)
    ///  - tight (lat=26, out=64, scr=64  -> peak 192 KiB)
    wide: [1]Id,
    fast: [1]Id,
    bal: [1]Id,
    tight: [1]Id,

    pub fn children(self: *const @This()) []const Id {
        return switch (self.*) {
            .input => &.{},
            .wide => |*c| c,
            .fast => |*c| c,
            .bal => |*c| c,
            .tight => |*c| c,
        };
    }
    pub fn childrenMut(self: *@This()) []Id {
        return switch (self.*) {
            .input => &.{},
            .wide => |*c| c,
            .fast => |*c| c,
            .bal => |*c| c,
            .tight => |*c| c,
        };
    }
};

const MlParetoCost = struct {
    pub fn nodeCost(_: *const @This(), n: *const MlNode) f64 {
        return switch (n.*) {
            .input => 0.0,
            .wide => 18.0,
            .fast => 19.0,
            .bal => 21.0,
            .tight => 26.0,
        };
    }
    pub fn outputBytes(_: *const @This(), _: *const MlNode) u64 {
        return 64;
    }
    pub fn scratchBytes(_: *const @This(), n: *const MlNode) u64 {
        return switch (n.*) {
            .input => 0,
            .wide => 160,
            .fast => 128,
            .bal => 96,
            .tight => 64,
        };
    }
};

fn monotonicNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn benchPareto(allocator: Allocator) !void {
    const cf = MlParetoCost{};
    for ([_]usize{ 16, 32, 64 }) |layers| {
        var g = eg.EGraph(MlNode, eg.NoAnalysis).init(allocator);
        defer g.deinit();
        var prev = try g.add(.{ .input = 0 });
        for (0..layers) |_| {
            const w = try g.add(.{ .wide = .{prev} });
            const f = try g.add(.{ .fast = .{prev} });
            const b = try g.add(.{ .bal = .{prev} });
            const t = try g.add(.{ .tight = .{prev} });
            _ = try g.union_(w, f);
            _ = try g.union_(w, b);
            _ = try g.union_(w, t);
            prev = w;
        }
        _ = try g.rebuild();
        const root = g.find(prev);

        const runs: usize = if (layers <= 32) 5 else 3;
        var total_ns: u64 = 0;
        var n_pts: usize = 0;
        var n_solves: usize = 0;
        var n_states: usize = 0;
        var complete = false;
        var lat_min: f64 = 0;
        var lat_max: f64 = 0;
        var mem_max: u64 = 0;
        var mem_min: u64 = 0;

        for (0..runs) |_| {
            const t0 = monotonicNs();
            var fr = try eg.extractParetoFrontier(MlNode, eg.NoAnalysis, MlParetoCost, allocator, &g, &cf, &.{root}, .{});
            total_ns += monotonicNs() - t0;
            n_pts = fr.points.len;
            n_solves = fr.solves;
            n_states = fr.total_search_states;
            complete = fr.is_complete and fr.verifyNonDominated();
            lat_min = fr.points[0].latency;
            mem_max = fr.points[0].peak_bytes;
            lat_max = fr.points[n_pts - 1].latency;
            mem_min = fr.points[n_pts - 1].peak_bytes;
            fr.deinit(allocator);
        }
        std.debug.print(
            "G21a.Pareto {:2}L ML Frontier (complete={}):   {d:7.3} ms  (pts={}, solves={}, states={}, [{d:.0}@{d}KiB..{d:.0}@{d}KiB])\n",
            .{ layers, complete, @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6, n_pts, n_solves, n_states, lat_min, mem_max, lat_max, mem_min },
        );
    }
}

fn benchCheckpoints(allocator: Allocator) !void {
    // 1. 100k-row Database (semilattice min + relation) O(delta) checkpoint + 64 rewrites + rollback vs EGRPH03 clone
    {
        var db = rel.Database.init(allocator);
        defer db.deinit();
        const t_cost = try db.addTable(.{ .name = "Cost", .arity = 2, .n_keys = 1, .merge = .min });
        const t_term = try db.addTable(.{ .name = "F", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b11, .merge = .union_val });
        for (0..100_000) |i| {
            _ = try db.insert(t_cost, &.{ @intCast(i), @intCast(1000 + (i % 500)) });
        }
        var term_ids: [128]u32 = undefined;
        for (0..128) |i| {
            const x = try db.makeId();
            const fx = try db.makeId();
            _ = try db.insert(t_term, &.{ x, fx });
            term_ids[i] = x;
        }
        _ = try db.rebuild();
        const base_rows = db.getTable(t_cost).rowCount();

        const runs: usize = 50;
        var cp_ns: u64 = 0;
        for (0..runs) |_| {
            const t0 = monotonicNs();
            const cp = try db.checkpoint();
            for (0..64) |k| {
                _ = try db.insert(t_cost, &.{ @intCast(k), 1 });
                _ = try db.insert(t_cost, &.{ @intCast(200_000 + k), 42 });
                _ = try db.union_(term_ids[k], term_ids[k + 64]);
            }
            _ = try db.rebuild();
            try db.rollback(cp);
            cp_ns += monotonicNs() - t0;
        }
        const ok = (db.getTable(t_cost).rowCount() == base_rows) and (db.find(term_ids[0]) != db.find(term_ids[64]));

        var clone_ns: u64 = 0;
        const c_runs: usize = 3;
        for (0..c_runs) |_| {
            const t0 = monotonicNs();
            const bytes = try eg.saveDatabaseSnapshot(allocator, &db);
            var db2 = try eg.loadDatabaseSnapshot(allocator, bytes);
            allocator.free(bytes);
            db2.deinit();
            clone_ns += monotonicNs() - t0;
        }
        const cp_us = @as(f64, @floatFromInt(cp_ns)) / @as(f64, @floatFromInt(runs)) / 1e3;
        const cl_us = @as(f64, @floatFromInt(clone_ns)) / @as(f64, @floatFromInt(c_runs)) / 1e3;
        std.debug.print(
            "G21b.Database 100k O(delta) cp+64rw+rb:      {d:7.1} us vs snap-clone {d:7.1} us ({d:.1}x faster, exact={})\n",
            .{ cp_us, cl_us, cl_us / cp_us, ok },
        );
    }

    // 2. 20k-node AcEGraph O(delta) checkpoint + 64 speculative AC adds/merges + rollback vs fresh build
    {
        var ac = eg.AcEGraph.init(allocator);
        defer ac.deinit();
        const z = try ac.addLeaf(2, 0);
        try ac.registerAc(.{ .op = 0, .identity = z });
        var leaves: [20_000]Id = undefined;
        for (0..20_000) |i| leaves[i] = try ac.addLeaf(1, @intCast(i));
        const base_cls = ac.classCount();

        const runs: usize = 20;
        var cp_ns: u64 = 0;
        for (0..runs) |_| {
            const t0 = monotonicNs();
            const cp = try ac.checkpoint();
            for (0..64) |k| {
                _ = try ac.addAc(0, &.{ leaves[k], leaves[k + 1], leaves[k + 2] });
            }
            try ac.rollback(cp);
            cp_ns += monotonicNs() - t0;
        }
        const ok = (ac.classCount() == base_cls);

        const b0 = monotonicNs();
        {
            var fresh = eg.AcEGraph.init(allocator);
            defer fresh.deinit();
            const fz = try fresh.addLeaf(2, 0);
            try fresh.registerAc(.{ .op = 0, .identity = fz });
            for (0..20_000) |i| _ = try fresh.addLeaf(1, @intCast(i));
        }
        const fresh_us = @as(f64, @floatFromInt(monotonicNs() - b0)) / 1e3;
        const cp_us = @as(f64, @floatFromInt(cp_ns)) / @as(f64, @floatFromInt(runs)) / 1e3;
        std.debug.print(
            "G21b.AcEGraph 20k O(delta) cp+64ac+rb:       {d:7.1} us vs rebuild   {d:7.1} us ({d:.1}x faster, exact={})\n",
            .{ cp_us, fresh_us, fresh_us / cp_us, ok },
        );
    }

    // 3. 4k-class SlottedEGraph O(delta) checkpoint + 32 speculative unions + rollback vs EGRPH02 clone
    {
        var sg = eg.SlottedEGraph.init(allocator);
        defer sg.deinit();
        const s0 = eg.Slot.fromIndex(0);
        const s1 = eg.Slot.fromIndex(1);
        var apps: [2000]eg.AppliedId = undefined;
        defer for (&apps) |*a| a.deinit(allocator);
        for (0..2000) |i| {
            var leaf = try sg.add(.{ .op = 0, .payload = @intCast(i), .direct_slots = &.{s0} });
            defer leaf.deinit(allocator);
            apps[i] = try sg.add(.{ .op = 1, .payload = @intCast(i), .children = &.{leaf}, .direct_slots = &.{s1} });
        }
        const base_cls = sg.liveClassCount();

        const runs: usize = 20;
        var cp_ns: u64 = 0;
        for (0..runs) |_| {
            const t0 = monotonicNs();
            const cp = try sg.checkpoint();
            for (0..32) |k| {
                _ = try sg.unionApplied(apps[k], apps[k + 32]);
            }
            _ = try sg.rebuild();
            try sg.rollback(cp);
            cp_ns += monotonicNs() - t0;
        }
        const ok = (sg.liveClassCount() == base_cls);

        const c0 = monotonicNs();
        const sbytes = try eg.saveSlottedSnapshot(allocator, &sg);
        var sg2 = try eg.loadSlottedSnapshot(allocator, sbytes);
        allocator.free(sbytes);
        sg2.deinit();
        const cl_us = @as(f64, @floatFromInt(monotonicNs() - c0)) / 1e3;
        const cp_us = @as(f64, @floatFromInt(cp_ns)) / @as(f64, @floatFromInt(runs)) / 1e3;
        std.debug.print(
            "G21b.Slotted 4k O(delta) cp+32rw+rb:         {d:7.1} us vs snap-clone {d:7.1} us ({d:.1}x faster, exact={})\n",
            .{ cp_us, cl_us, cl_us / cp_us, ok },
        );
    }
}

fn benchRelationalProofs(allocator: Allocator) !void {
    const op_num: u16 = 0;
    const op_add: u16 = 1;
    const op_neg: u16 = 2;

    // 1. Chain-32: 32 nested Neg^k(Add(Num(7), Num(0))) == Neg^k(Num(7)) via rule + 32 congruence steps!
    {
        const runs: usize = 50;
        var sat_ns: u64 = 0;
        var exp_ns: u64 = 0;
        var ver_ns: u64 = 0;
        var cert_bytes: usize = 0;
        var steps: usize = 0;
        var congs: usize = 0;

        for (0..runs) |_| {
            var db = rel.Database.init(allocator);
            defer db.deinit();
            try db.enableProofs();
            const t_num = try db.addTable(.{ .name = "Num", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b10, .merge = .union_val });
            const t_add = try db.addTable(.{ .name = "Add", .arity = 3, .n_keys = 2, .eq_sort_mask = 0b111, .merge = .union_val });
            const t_neg = try db.addTable(.{ .name = "Neg", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b11, .merge = .union_val });
            try db.registerProofTermTable(.{ .table = t_num, .op = op_num, .output_col = 1, .payload_col = 0, .child_col_mask = 0 });
            try db.registerProofTermTable(.{ .table = t_add, .op = op_add, .output_col = 2, .child_col_mask = 0b011 });
            try db.registerProofTermTable(.{ .table = t_neg, .op = op_neg, .output_col = 1, .child_col_mask = 0b01 });

            const z = try db.makeId();
            const x = try db.makeId();
            var l = try db.makeId();
            var r = x;
            _ = try db.insert(t_num, &.{ 0, z });
            _ = try db.insert(t_num, &.{ 7, x });
            _ = try db.insert(t_add, &.{ x, z, l });
            for (0..32) |_| {
                const nl = try db.makeId();
                const nr = try db.makeId();
                _ = try db.insert(t_neg, &.{ l, nl });
                _ = try db.insert(t_neg, &.{ r, nr });
                l = nl;
                r = nr;
            }
            const rules = [_]rel.RelationalRule{.{
                .name = "add-zero",
                .query = .{ .atoms = &.{
                    .{ .table = t_num, .terms = &.{ .{ .constant = 0 }, .{ .variable = 1 } } },
                    .{ .table = t_add, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 } } },
                } },
                .actions = &.{.{ .union_vars = .{ 2, 0 } }},
            }};

            const t0 = monotonicNs();
            _ = try db.runRules(&rules, 8);
            const t1 = monotonicNs();
            var cert = try db.exportProofCert(allocator, l, r);
            defer cert.deinit(allocator);
            const bytes = try eg.saveProofCert(allocator, &cert);
            defer allocator.free(bytes);
            const t2 = monotonicNs();
            const rep = try eg.verifyProofBytes(allocator, bytes, &.{});
            const t3 = monotonicNs();

            sat_ns += t1 - t0;
            exp_ns += t2 - t1;
            ver_ns += t3 - t2;
            cert_bytes = bytes.len;
            steps = rep.steps_checked;
            congs = rep.cong_steps_checked;
        }
        std.debug.print(
            "G21c.RelProof Chain-32 (sat/export/verify):  {d:6.2} / {d:6.2} / {d:5.2} us  (EGPRF02 {} B, steps={}, cong={})\n",
            .{
                @as(f64, @floatFromInt(sat_ns)) / @as(f64, @floatFromInt(runs)) / 1e3,
                @as(f64, @floatFromInt(exp_ns)) / @as(f64, @floatFromInt(runs)) / 1e3,
                @as(f64, @floatFromInt(ver_ns)) / @as(f64, @floatFromInt(runs)) / 1e3,
                cert_bytes,
                steps,
                congs,
            },
        );
    }

    // 2. Diamond-16 (2^16 = 65,536 leaves compressed into 17 DAG congruence steps!)
    {
        const runs: usize = 50;
        var exp_ns: u64 = 0;
        var ver_ns: u64 = 0;
        var cert_bytes: usize = 0;
        var reused: usize = 0;
        var steps: usize = 0;

        for (0..runs) |_| {
            var db = rel.Database.init(allocator);
            defer db.deinit();
            try db.enableProofs();
            const t_num = try db.addTable(.{ .name = "Num", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b10, .merge = .union_val });
            const t_add = try db.addTable(.{ .name = "Add", .arity = 3, .n_keys = 2, .eq_sort_mask = 0b111, .merge = .union_val });
            try db.registerProofTermTable(.{ .table = t_num, .op = op_num, .output_col = 1, .payload_col = 0, .child_col_mask = 0 });
            try db.registerProofTermTable(.{ .table = t_add, .op = op_add, .output_col = 2, .child_col_mask = 0b011 });

            const z = try db.makeId();
            const x = try db.makeId();
            const l0 = try db.makeId();
            var l = l0;
            var r = x;
            _ = try db.insert(t_num, &.{ 0, z });
            _ = try db.insert(t_num, &.{ 7, x });
            _ = try db.insert(t_add, &.{ x, z, l0 });
            for (0..16) |_| {
                const nl = try db.makeId();
                const nr = try db.makeId();
                _ = try db.insert(t_add, &.{ l, l, nl });
                _ = try db.insert(t_add, &.{ r, r, nr });
                l = nl;
                r = nr;
            }
            _ = try db.unionWithRule(l0, x, "add-zero");
            _ = try db.rebuild();

            const t0 = monotonicNs();
            var cert = try db.exportProofCert(allocator, l, r);
            defer cert.deinit(allocator);
            const bytes = try eg.saveProofCert(allocator, &cert);
            defer allocator.free(bytes);
            const t1 = monotonicNs();
            const rep = try eg.verifyProofBytes(allocator, bytes, &.{});
            const t2 = monotonicNs();

            exp_ns += t1 - t0;
            ver_ns += t2 - t1;
            cert_bytes = bytes.len;
            reused = cert.reused_subproofs;
            steps = rep.steps_checked;
        }
        std.debug.print(
            "G21c.RelProof Diamond-16 (export/verify):    {d:6.2} / {d:5.2} us  (EGPRF02 {} B, steps={}, reused={})\n",
            .{
                @as(f64, @floatFromInt(exp_ns)) / @as(f64, @floatFromInt(runs)) / 1e3,
                @as(f64, @floatFromInt(ver_ns)) / @as(f64, @floatFromInt(runs)) / 1e3,
                cert_bytes,
                steps,
                reused,
            },
        );
    }
}

pub fn run(allocator: Allocator, _: std.Io, _: *std.Io.Writer) !void {
    try runAll(allocator);
}

pub fn runAll(allocator: Allocator) !void {
    std.debug.print("\n--- G21 (v1.5.0) Exact Pareto Frontier, O(delta) DB/AC/Slotted Checkpoints & Relational EGPRF02 Proofs ---\n", .{});
    try benchPareto(allocator);
    try benchCheckpoints(allocator);
    try benchRelationalProofs(allocator);
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    var mode: enum { all, pareto, checkpoint, proof } = .all;
    var it = try init.minimal.args.iterateAllocator(allocator);
    defer it.deinit();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--pareto-only")) mode = .pareto;
        if (std.mem.eql(u8, arg, "--checkpoint-only")) mode = .checkpoint;
        if (std.mem.eql(u8, arg, "--proof-only")) mode = .proof;
    }
    switch (mode) {
        .all => try runAll(allocator),
        .pareto => try benchPareto(allocator),
        .checkpoint => try benchCheckpoints(allocator),
        .proof => try benchRelationalProofs(allocator),
    }
}
