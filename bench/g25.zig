const std = @import("std");
const Allocator = std.mem.Allocator;
const eg = @import("egraph");
const Id = eg.Id;
const DynNode = eg.dsl.DynNode;
const auto_mod = eg.extract_auto;
const scoped_mod = eg.scoped_egraph;
const ro = eg.readonly_view;
const rel = eg.relational;
const snap = eg.snapshot;
const ParallelPool = eg.parallel.ParallelPool;

fn monotonicNs() u64 {
    return @intCast(@max(0, std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .awake).nanoseconds));
}

fn leaf(op: u16, payload: i64) DynNode {
    return .{ .op = op, .payload = payload, .arity = 0 };
}

fn ctor(op: u16, ch: []const Id) DynNode {
    return DynNode.makeCtor(op, ch);
}

const DynCost = struct {
    pub const Cost = f64;
    costs: []const f64,
    pub fn nodeCost(self: *const @This(), node: *const DynNode) f64 {
        return if (node.op < self.costs.len) self.costs[node.op] else 1.0;
    }
};

// ============================================================================
// G25a: Unified Exact Extractor Auto-Portfolio across Distinct Topologies
// ============================================================================

fn benchAutoPortfolio(allocator: Allocator, out: anytype) !void {
    var costs = [_]f64{1.0} ** 32;
    costs[1] = 10.0;
    costs[2] = 2.0;
    costs[3] = 3.0;
    costs[4] = 8.0;
    costs[5] = 0.5;
    for (10..18) |k| costs[k] = @as(f64, @floatFromInt(k)) + 6.0;
    costs[20] = 2.0;
    costs[21] = 3.5;
    costs[22] = 4.0;
    const cf = DynCost{ .costs = &costs };

    // 1. 64-Layer Low-Treewidth ML Transformer Diamond -> auto-picks `.treewidth`!
    {
        var egraph = eg.EGraph(DynNode, eg.NoAnalysis).init(allocator);
        defer egraph.deinit();
        var prev = try egraph.add(leaf(1, 0));
        for (0..64) |layer| {
            const left = try egraph.add(ctor(2, &.{prev}));
            const right = try egraph.add(ctor(3, &.{prev}));
            const fused = try egraph.add(ctor(2, &.{ left, right }));
            const aux = try egraph.add(leaf(1, @intCast(layer + 1)));
            const alt = try egraph.add(ctor(4, &.{ prev, aux }));
            _ = try egraph.union_(fused, alt);
            prev = fused;
        }
        _ = try egraph.rebuild();

        const runs: usize = 5;
        var prof_ns: u64 = 0;
        var solve_ns: u64 = 0;
        var solver: auto_mod.SolverKind = .branch_and_bound;
        var cost: f64 = 0;
        var tw: usize = 0;
        var exact = false;
        for (0..runs) |_| {
            var res = try auto_mod.extractExactAuto(DynNode, eg.NoAnalysis, DynCost, allocator, &egraph, &cf, &.{prev}, .{});
            prof_ns += res.profile.profile_ns;
            solve_ns += res.solve_ns;
            solver = res.chosen_solver;
            cost = res.cost;
            tw = res.profile.treewidth_bound;
            exact = res.is_exact;
            res.deinit(allocator);
        }
        const rf: f64 = @floatFromInt(runs);
        try out.print(
            "G25a.AutoPortfolio 64L ML Diamond:      prof={d:5.1} us  solve={d:6.3} ms  (solver={s}, tw={}, cost={d:.1}, exact={})\n",
            .{ @as(f64, @floatFromInt(prof_ns)) / rf / 1e3, @as(f64, @floatFromInt(solve_ns)) / rf / 1e6, @tagName(solver), tw, cost, exact },
        );
    }

    // 2. Dense 6x4 Cyclic Cross-Attention Mesh (24 cls, 4R + cycle) -> auto-picks `.branch_cut`!
    {
        const rows: usize = 6;
        const cols: usize = 4;
        var egraph = eg.EGraph(DynNode, eg.NoAnalysis).init(allocator);
        defer egraph.deinit();
        var grid: [rows * cols]Id = undefined;
        for (0..cols) |j| grid[j] = try egraph.add(leaf(@intCast(10 + j), @intCast(j)));
        for (1..rows) |r| {
            for (0..cols) |j| {
                const p0 = grid[(r - 1) * cols + j];
                const p1 = grid[(r - 1) * cols + ((j + 1) % cols)];
                const p2 = grid[(r - 1) * cols + ((j + 2) % cols)];
                const skip = if (r >= 2) grid[(r - 2) * cols + ((j + 3) % cols)] else p0;
                const n1 = try egraph.add(ctor(20, &.{ p0, p1 }));
                const n2 = try egraph.add(ctor(21, &.{ p1, p2, skip }));
                const n3 = try egraph.add(ctor(22, &.{ p0, p2 }));
                const ind = try egraph.add(leaf(@intCast(10 + j), @intCast(r * 100 + j)));
                _ = try egraph.union_(n1, n2);
                _ = try egraph.union_(n1, n3);
                _ = try egraph.union_(n1, ind);
                grid[r * cols + j] = n1;
            }
        }
        const cyc_a = try egraph.add(ctor(5, &.{grid[cols + 1]}));
        const cyc_b = try egraph.add(ctor(5, &.{grid[cols + 0]}));
        _ = try egraph.union_(grid[cols + 0], cyc_a);
        _ = try egraph.union_(grid[cols + 1], cyc_b);
        _ = try egraph.rebuild();

        const roots = grid[(rows - 1) * cols .. rows * cols];
        const runs: usize = 3;
        var prof_ns: u64 = 0;
        var solve_ns: u64 = 0;
        var solver: auto_mod.SolverKind = .branch_and_bound;
        var cost: f64 = 0;
        var tw: usize = 0;
        var exact = false;
        for (0..runs) |_| {
            var res = try auto_mod.extractExactAuto(DynNode, eg.NoAnalysis, DynCost, allocator, &egraph, &cf, roots, .{});
            prof_ns += res.profile.profile_ns;
            solve_ns += res.solve_ns;
            solver = res.chosen_solver;
            cost = res.cost;
            tw = res.profile.treewidth_bound;
            exact = res.is_exact;
            res.deinit(allocator);
        }
        const rf: f64 = @floatFromInt(runs);
        try out.print(
            "G25a.AutoPortfolio Dense 6x4 Cyclic:    prof={d:5.1} us  solve={d:6.3} ms  (solver={s}, tw={}, cost={d:.1}, exact={})\n",
            .{ @as(f64, @floatFromInt(prof_ns)) / rf / 1e3, @as(f64, @floatFromInt(solve_ns)) / rf / 1e6, @tagName(solver), tw, cost, exact },
        );
    }
}

// ============================================================================
// G25b: ScopedEGraph CFG Dominator-Tree Optimization (5,000-Node Base IR x 64 Blocks)
// ============================================================================

fn benchScopedDomTree(allocator: Allocator, out: anytype) !void {
    const Seg = scoped_mod.ScopedEGraph(DynNode, eg.NoAnalysis);

    // Build a 5,000-node shared base IR E-Graph + 63 branch-guarded variables & expressions!
    const num_blocks: usize = 63; // complete depth-6 binary dominator tree: 1 root + 62 dominated blocks!
    var seg = Seg.init(allocator);
    defer seg.deinit();

    const zero = try seg.add(leaf(4, 0));
    const one = try seg.add(leaf(5, 1));

    var branch_vars: [num_blocks]Id = undefined;
    var branch_exprs: [num_blocks]Id = undefined;
    for (0..num_blocks) |b| {
        const vx = try seg.add(leaf(1, @intCast(b + 1)));
        const vy = try seg.add(leaf(1, @intCast(1000 + b)));
        const vz = try seg.add(leaf(1, @intCast(2000 + b)));
        const prod = try seg.add(ctor(3, &.{ vx, vy })); // vx * vy
        const sum = try seg.add(ctor(2, &.{ prod, vz })); // (vx * vy) + vz
        branch_vars[b] = vx;
        branch_exprs[b] = sum;
    }

    // Add 4,680 shared function-wide IR nodes so cloning the whole E-Graph per block is realistic (~5,000 nodes)!
    var chain = one;
    for (0..1560) |i| {
        const v = try seg.add(leaf(1, @intCast(10_000 + i)));
        const a = try seg.add(ctor(2, &.{ chain, v }));
        chain = try seg.add(ctor(3, &.{ a, one }));
    }
    _ = try seg.rebuild();
    const base_nodes = seg.egraph.nodeCount();

    const l_m0l = [_]eg.PatternNode(DynNode){ .{ .enode = leaf(4, 0) }, .{ .variable = @enumFromInt(0) }, .{ .enode = ctor(3, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
    const l_m0r = [_]eg.PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .enode = leaf(4, 0) }, .{ .enode = ctor(3, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
    const l_a0l = [_]eg.PatternNode(DynNode){ .{ .enode = leaf(4, 0) }, .{ .variable = @enumFromInt(0) }, .{ .enode = ctor(2, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
    const l_a0r = [_]eg.PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .enode = leaf(4, 0) }, .{ .enode = ctor(2, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
    const r_z = [_]eg.PatternNode(DynNode){.{ .enode = leaf(4, 0) }};
    const r_v0 = [_]eg.PatternNode(DynNode){.{ .variable = @enumFromInt(0) }};

    const rules = [_]eg.Rewrite(DynNode, eg.NoAnalysis){
        eg.Rewrite(DynNode, eg.NoAnalysis).init("mul-0-l", .{ .nodes = &l_m0l }, .{ .nodes = &r_z }),
        eg.Rewrite(DynNode, eg.NoAnalysis).init("mul-0-r", .{ .nodes = &l_m0r }, .{ .nodes = &r_z }),
        eg.Rewrite(DynNode, eg.NoAnalysis).init("add-0-l", .{ .nodes = &l_a0l }, .{ .nodes = &r_v0 }),
        eg.Rewrite(DynNode, eg.NoAnalysis).init("add-0-r", .{ .nodes = &l_a0r }, .{ .nodes = &r_v0 }),
    };

    var assump_storage: [num_blocks][1]scoped_mod.ScopeAssumption = undefined;
    var root_storage: [num_blocks][1]Id = undefined;
    var dom_blocks: [num_blocks]scoped_mod.DomTreeBlock = undefined;

    for (0..num_blocks) |b| {
        assump_storage[b] = .{.{ .eq_classes = .{ .lhs = branch_vars[b], .rhs = zero, .label = "blk_eq" } }};
        root_storage[b] = .{branch_exprs[b]};
        dom_blocks[b] = .{
            .block_id = @intCast(b),
            .idom = if (b == 0) null else @intCast((b - 1) / 2),
            .assumptions = if (b == 0) &.{} else &assump_storage[b],
            .roots = &root_storage[b],
        };
    }

    var costs = [_]f64{1.0} ** 16;
    costs[1] = 1.0;
    costs[2] = 2.0;
    costs[3] = 3.0;
    costs[4] = 1.0;
    const cf = DynCost{ .costs = &costs };

    const runs: usize = 3;
    var total_ns: u64 = 0;
    var simplified_sum: f64 = 0;
    for (0..runs) |_| {
        const t0 = monotonicNs();
        const res = try seg.optimizeDominatorTree(DynCost, allocator, &dom_blocks, &rules, &.{}, &cf, .{ .iter_limit = 3 }, .{});
        total_ns += monotonicNs() - t0;
        var s: f64 = 0;
        for (res) |*r| {
            s += r.cost;
            r.deinit(allocator);
        }
        allocator.free(res);
        simplified_sum = s;
    }

    const ms = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
    // Block 0 (no assumption): cost = 1+1+3+1+2 = 8.0; Blocks 1..62 (vx==0 -> sum==vz): cost = 1.0 each => total = 8 + 62 = 70.0!
    try out.print(
        "G25b.ScopedEGraph 63-Blk DomTree ({}n):  {d:6.3} ms  (cost_sum={d:.1}, base_restored={})\n",
        .{ base_nodes, ms, simplified_sum, seg.egraph.nodeCount() == base_nodes },
    );
}

// ============================================================================
// G25c: Zero-Copy ReadOnlyView 2/3-Way Equi-Join & Multi-Threaded 2M-Row EGRPH03
// ============================================================================

fn benchReadOnlyJoins(allocator: Allocator, out: anytype) !void {
    // 100k-row frozen build cache: Hot(k, payload) 1k rows JOIN Edge(k, mid) 50k sorted rows JOIN Cost(mid, w) 50k sorted rows!
    var db = rel.Database.init(allocator);
    defer db.deinit();
    const t_hot = try db.addTable(.{ .name = "Hot", .arity = 2, .n_keys = 2 });
    const t_edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
    const t_cost = try db.addTable(.{ .name = "Cost", .arity = 2, .n_keys = 1, .merge = .min });

    for (0..1_000) |i| {
        _ = try db.insert(t_hot, &.{ @intCast(i * 40), @intCast(i) });
    }
    for (0..50_000) |i| {
        _ = try db.insert(t_edge, &.{ @intCast(i), @intCast((i * 3) % 50_000) });
    }
    for (0..50_000) |i| {
        _ = try db.insert(t_cost, &.{ @intCast(i), @intCast((i * 7) % 10_000) });
    }

    const bytes = try snap.saveDatabaseSnapshot(allocator, &db);
    defer allocator.free(bytes);

    // 1. Zero-allocation ReadOnlyView open + 2-way & 3-way equi-join directly over immutable bytes!
    const runs: usize = 5;
    var ro_ns: u64 = 0;
    var j2_hits: u64 = 0;
    var j3_hits: u64 = 0;
    for (0..runs) |_| {
        const t0 = monotonicNs();
        const view = try ro.ReadOnlyView.open(bytes, .{ .verify_sha256 = false });
        const vh = view.table(0).?;
        const ve = view.table(1).?;
        const vc = view.table(2).?;
        var j2 = ro.ReadOnlyEquiJoin2.initWithSortHint(vh, 0, ve, 0, true);
        j2_hits = j2.countAll();
        var j3 = ro.ReadOnlyEquiJoin3{
            .j01 = ro.ReadOnlyEquiJoin2.initWithSortHint(vh, 0, ve, 0, true),
            .t1 = ve,
            .c1_right = 1,
            .t2 = vc,
            .c2 = 0,
            .t2_sorted = true,
        };
        j3_hits = j3.countAll();
        ro_ns += monotonicNs() - t0;
    }

    // 2. Full heap loadDatabaseSnapshot + FreeJoin baseline
    var full_ns: u64 = 0;
    for (0..runs) |_| {
        const t0 = monotonicNs();
        var loaded = try snap.loadDatabaseSnapshot(allocator, bytes);
        defer loaded.deinit();
        const Ctx = struct {
            cnt: u64 = 0,
            fn on(self: *@This(), _: []const rel.Value) Allocator.Error!void {
                self.cnt += 1;
            }
        };
        var c2 = Ctx{};
        try loaded.queryFreeJoin(.{
            .atoms = &.{
                .{ .table = @enumFromInt(0), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = @enumFromInt(1), .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 } } },
            },
        }, &c2, Ctx.on);
        var c3 = Ctx{};
        try loaded.queryFreeJoin(.{
            .atoms = &.{
                .{ .table = @enumFromInt(0), .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = @enumFromInt(1), .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 } } },
                .{ .table = @enumFromInt(2), .terms = &.{ .{ .variable = 2 }, .{ .variable = 3 } } },
            },
        }, &c3, Ctx.on);
        full_ns += monotonicNs() - t0;
        std.debug.assert(c2.cnt == j2_hits and c3.cnt == j3_hits);
    }

    const rf: f64 = @floatFromInt(runs);
    const ro_us = @as(f64, @floatFromInt(ro_ns)) / rf / 1e3;
    const full_us = @as(f64, @floatFromInt(full_ns)) / rf / 1e3;
    try out.print(
        "G25c.ReadOnlyView 2/3-Way Join (101k):   ro={d:6.1} us (0-alloc) vs full_load+FJ={d:7.1} us [{d:5.1}x] (j2={}, j3={})\n",
        .{ ro_us, full_us, full_us / @max(ro_us, 0.1), j2_hits, j3_hits },
    );
}

fn benchParallelEgrph03(allocator: Allocator, out: anytype) !void {
    // 2,000,000 rows across 8 3-column tables (~24.25 MiB EGRPH03 binary snapshot!)
    var db = rel.Database.init(allocator);
    defer db.deinit();
    const n_tables: usize = 8;
    const rows_per_table: usize = 250_000;
    const names = [_][]const u8{ "T0", "T1", "T2", "T3", "T4", "T5", "T6", "T7" };
    for (0..n_tables) |ti| {
        const tid = try db.addTable(.{ .name = names[ti], .arity = 3, .n_keys = 2 });
        const tbl = db.getTableMut(tid);
        // Bulk-populate cleanly via insert for first few, or fast direct SoA append to avoid 2M hash-insert setup time
        const w_cnt = (rows_per_table + 63) >> 6;
        try tbl.alive_bits.resize(allocator, w_cnt);
        @memset(tbl.alive_bits.items, std.math.maxInt(u64));
        const rem = rows_per_table & 63;
        if (rem != 0) tbl.alive_bits.items[w_cnt - 1] = (@as(u64, 1) << @intCast(rem)) - 1;
        for (0..3) |c| {
            try tbl.cols[c].resize(allocator, rows_per_table);
            for (0..rows_per_table) |r| {
                tbl.cols[c].items[r] = @intCast((ti * 1_000_000 + r) ^ (c * 0x9e37));
            }
        }
        tbl.num_rows = @intCast(rows_per_table);
        tbl.live_rows = @intCast(rows_per_table);
    }

    const pool4 = try ParallelPool.init(allocator, 4);
    defer pool4.deinit();
    const pool8 = try ParallelPool.init(allocator, 8);
    defer pool8.deinit();

    const runs: usize = 3;
    var ser_ns: u64 = 0;
    var p1_ns: u64 = 0;
    var p4_ns: u64 = 0;
    var p8_ns: u64 = 0;
    var snap_len: usize = 0;
    var det = true;

    for (0..runs) |_| {
        const ts0 = monotonicNs();
        const b_ser = try snap.saveDatabaseSnapshot(allocator, &db);
        ser_ns += monotonicNs() - ts0;
        defer allocator.free(b_ser);
        snap_len = b_ser.len;

        const t1 = monotonicNs();
        const b1 = try snap.saveDatabaseSnapshotParallel(allocator, &db, null);
        p1_ns += monotonicNs() - t1;
        defer allocator.free(b1);

        const t4 = monotonicNs();
        const b4 = try snap.saveDatabaseSnapshotParallel(allocator, &db, pool4);
        p4_ns += monotonicNs() - t4;
        defer allocator.free(b4);

        const t8 = monotonicNs();
        const b8 = try snap.saveDatabaseSnapshotParallel(allocator, &db, pool8);
        p8_ns += monotonicNs() - t8;
        defer allocator.free(b8);

        if (!std.mem.eql(u8, b_ser, b1) or !std.mem.eql(u8, b_ser, b4) or !std.mem.eql(u8, b_ser, b8)) {
            det = false;
        }
    }

    // Also benchmark pre-mapped / pre-faulted buffer parallel SoA encoding (isolating multi-core
    // DRAM encode scaling from serial SHA-256 & Linux mmap page faults)!
    const exact_sz = try snap.databaseSnapshotByteSize(&db);
    const pre_buf = try allocator.alloc(u8, exact_sz);
    defer allocator.free(pre_buf);
    @memset(pre_buf, 0); // pre-fault pages (matching reusable CompileCache mmap staging buffer)

    var e1_ns: u64 = 0;
    var e4_ns: u64 = 0;
    var e8_ns: u64 = 0;
    for (0..runs) |_| {
        const t1 = monotonicNs();
        _ = try snap.saveDatabaseSnapshotParallelInto(allocator, &db, pre_buf, null, false);
        e1_ns += monotonicNs() - t1;
        const t4 = monotonicNs();
        _ = try snap.saveDatabaseSnapshotParallelInto(allocator, &db, pre_buf, pool4, false);
        e4_ns += monotonicNs() - t4;
        const t8 = monotonicNs();
        _ = try snap.saveDatabaseSnapshotParallelInto(allocator, &db, pre_buf, pool8, false);
        e8_ns += monotonicNs() - t8;
    }

    const rf: f64 = @floatFromInt(runs);
    const ser_ms = @as(f64, @floatFromInt(ser_ns)) / rf / 1e6;
    const p1_ms = @as(f64, @floatFromInt(p1_ns)) / rf / 1e6;
    const p4_ms = @as(f64, @floatFromInt(p4_ns)) / rf / 1e6;
    const p8_ms = @as(f64, @floatFromInt(p8_ns)) / rf / 1e6;
    const e1_ms = @as(f64, @floatFromInt(e1_ns)) / rf / 1e6;
    const e4_ms = @as(f64, @floatFromInt(e4_ns)) / rf / 1e6;
    const e8_ms = @as(f64, @floatFromInt(e8_ns)) / rf / 1e6;
    try out.print(
        "G25c.Parallel EGRPH03 (2M,{d:4.1}MiB):      sha256: ser={d:5.2}/1T={d:5.2}/4T={d:5.2}/8T={d:5.2}ms | mmap-enc: 1T={d:5.2}/4T={d:5.2}/8T={d:5.2}ms [{d:.2}x, det={}]\n",
        .{ @as(f64, @floatFromInt(snap_len)) / (1024.0 * 1024.0), ser_ms, p1_ms, p4_ms, p8_ms, e1_ms, e4_ms, e8_ms, e1_ms / @max(e8_ms, 0.01), det },
    );
}

pub fn run(allocator: Allocator, _: std.Io, out: anytype) !void {
    try runAll(allocator, out);
}

pub fn runAll(allocator: Allocator, out: anytype) !void {
    try out.print("\n--- G25 (v1.9.0) Auto-Portfolio Extractor, Dominator-Scoped E-Graph & Zero-Copy RO Equi-Join / Parallel EGRPH03 ---\n", .{});
    try benchAutoPortfolio(allocator, out);
    try benchScopedDomTree(allocator, out);
    try benchReadOnlyJoins(allocator, out);
    try benchParallelEgrph03(allocator, out);
}

pub fn main(init: std.process.Init) !void {
    const allocator = std.heap.smp_allocator;
    const W = struct {
        pub fn print(_: @This(), comptime fmt: []const u8, args: anytype) !void {
            std.debug.print(fmt, args);
        }
    };
    const w = W{};
    var mode: []const u8 = "all";
    var it = init.minimal.args.iterate();
    _ = it.next();
    if (it.next()) |arg| mode = arg;

    if (std.mem.eql(u8, mode, "g25a")) {
        try benchAutoPortfolio(allocator, w);
    } else if (std.mem.eql(u8, mode, "g25b")) {
        try benchScopedDomTree(allocator, w);
    } else if (std.mem.eql(u8, mode, "g25c_join")) {
        try benchReadOnlyJoins(allocator, w);
    } else if (std.mem.eql(u8, mode, "g25c_par")) {
        try benchParallelEgrph03(allocator, w);
    } else {
        try runAll(allocator, w);
    }
}
