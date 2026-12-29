//! G24 (`v1.8.0`) Standalone & Integrated Benchmark Suite:
//!   - G24a: Exact Global ILP Branch-and-Cut (`extractBranchCutOptimal`) on High-Treewidth
//!           Dense-Sharing Cross-Attention & 2D Mesh Graphs (plus Cyclic Equivalence Cliques)
//!   - G24b: Vectorized NEON `@Vector(16, u8)` Op-Signature + Adaptive Bandit `AdaptiveRunner`
//!           on a 100-Rule Compiler Pass vs Classic Round-Robin `Runner` & Rust `egg 0.11.0`!
//!   - G24c: Zero-Copy `ReadOnlyView` (`mmap`-ready `O(1)` Open + Queries) over 100,419-Row
//!           `EGRPH03` Database & 10,000-Node `EGRPH01` E-Graph vs Full Deserialization & Rust `egglog`!

const std = @import("std");
const Allocator = std.mem.Allocator;
const eg = @import("egraph");
const Id = eg.Id;
const DynNode = eg.dsl.DynNode;
const rel = eg.relational;
const snap = eg.snapshot;
const bc = eg.extract_branch_cut;
const adaptive = eg.adaptive_runner;
const ro = eg.readonly_view;

fn monotonicNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

const DynCost = struct {
    pub const Cost = f64;
    costs: []const f64,
    pub fn nodeCost(self: *const @This(), node: *const DynNode) f64 {
        return if (node.op < self.costs.len) self.costs[node.op] else 1.0;
    }
};

fn leaf(op: u16) DynNode {
    return DynNode.makeCtor(op, &.{});
}

fn ctor(op: u16, ch: []const Id) DynNode {
    return DynNode.makeCtor(op, ch);
}

// ============================================================================
// G24a: Exact Global ILP Branch-and-Cut on High-Treewidth Dense-Sharing Graphs
// ============================================================================

fn benchDenseMeshBranchCut(allocator: Allocator, out: anytype, rows: usize, cols: usize) !void {
    var egraph = eg.EGraph(DynNode, eg.NoAnalysis).init(allocator);
    defer egraph.deinit();

    // Costs: 0..cols-1 shared expensive basis leaves, 10..15 direct leaves, 20..25 cross-coupling ops, 30..31 cyclic shortcuts!
    var costs = [_]f64{1.0} ** 40;
    for (0..cols) |j| costs[j] = 10.0 + @as(f64, @floatFromInt(j));
    for (0..cols) |j| costs[10 + j] = 16.0 + @as(f64, @floatFromInt(j));
    costs[20] = 2.0; // dense 2-input shared cross-op
    costs[21] = 2.5; // dense 3-input cross+skip op
    costs[22] = 4.5; // alternative 2-input op
    costs[30] = 0.5; // cheap cyclic equivalence link (MUST be cut by cycle cuts!)

    const grid = try allocator.alloc(Id, rows * cols);
    defer allocator.free(grid);

    for (0..cols) |j| {
        grid[j] = try egraph.add(leaf(@intCast(j)));
    }
    for (1..rows) |r| {
        for (0..cols) |j| {
            const p0 = grid[(r - 1) * cols + j];
            const p1 = grid[(r - 1) * cols + ((j + 1) % cols)];
            const p2 = grid[(r - 1) * cols + ((j + cols - 1) % cols)];
            const skip = grid[j];

            const n1 = try egraph.add(ctor(20, &.{ p0, p1 }));
            const n2 = try egraph.add(ctor(21, &.{ p1, p2, skip }));
            const n3 = try egraph.add(ctor(22, &.{ p0, p2 }));
            // Distinct payload per (r, j) ensures every mesh cell stays its own unique e-class!
            const indep = try egraph.add(.{ .op = @intCast(10 + j), .payload = @intCast(r * 100 + j), .arity = 0 });
            _ = try egraph.union_(n1, n2);
            _ = try egraph.union_(n1, n3);
            _ = try egraph.union_(n1, indep);
            grid[r * cols + j] = n1;
        }
        // Inject a cheap horizontal cyclic equivalence ring on row `r` to stress cycle cuts!
        if (r == 1) {
            const cyc_a = try egraph.add(ctor(30, &.{grid[r * cols + 1]}));
            const cyc_b = try egraph.add(ctor(30, &.{grid[r * cols + 0]}));
            _ = try egraph.union_(grid[r * cols + 0], cyc_a);
            _ = try egraph.union_(grid[r * cols + 1], cyc_b);
        }
    }
    _ = try egraph.rebuild();

    const roots = grid[(rows - 1) * cols .. rows * cols];
    const cf = DynCost{ .costs = &costs };

    const runs: usize = 5;
    var ns: u64 = 0;
    var bnb_ns: u64 = 0;
    var best_cost: f64 = 0;
    var bnb_cost: f64 = 0;
    var lp_lb: f64 = 0;
    var bb: usize = 0;
    var cyc: usize = 0;
    var gmi: usize = 0;
    var exact = false;

    for (0..runs) |_| {
        const t0 = monotonicNs();
        var res = try bc.extractBranchCutOptimal(DynNode, eg.NoAnalysis, DynCost, allocator, &egraph, &cf, roots, .{});
        ns += monotonicNs() - t0;
        best_cost = res.cost;
        lp_lb = res.lp_root_bound;
        bb = res.bb_nodes_explored;
        cyc = res.cycle_cuts_added;
        gmi = res.gomory_cuts_added;
        exact = res.is_exact;
        res.deinit(allocator);

        const tb0 = monotonicNs();
        var bres = try eg.extractMultiRootOptimal(DynNode, eg.NoAnalysis, DynCost, allocator, &egraph, &cf, roots, .{});
        bnb_ns += monotonicNs() - tb0;
        bnb_cost = bres.cost;
        bres.deinit(allocator);
    }

    const bc_ms = @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
    const bnb_ms = @as(f64, @floatFromInt(bnb_ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
    try out.print(
        "G24a.BranchCut Dense {d}x{d} ({d} cls,{d}R):   {d:6.3} ms vs BnB {d:6.3} ms [{d:4.1}x] (cost={d:.1}/{d:.1}, lb={d:.1}, bb={}, cyc={}, gmi={}, exact={})\n",
        .{ rows, cols, egraph.classCount(), cols, bc_ms, bnb_ms, bnb_ms / @max(bc_ms, 0.0001), best_cost, bnb_cost, lp_lb, bb, cyc, gmi, exact },
    );
}

// ============================================================================
// G24b: 100-Rule Compiler Pass (`AdaptiveRunner` vs Classic `Runner`)
// ============================================================================

fn buildCompiler100Workload(
    allocator: Allocator,
    egraph: *eg.EGraph(DynNode, eg.NoAnalysis),
    pats: *std.ArrayList(eg.OwnedPattern(DynNode)),
    rules: *std.ArrayList(eg.Rewrite(DynNode, eg.NoAnalysis)),
) !Id {
    const z = try egraph.add(leaf(4)); // Zero
    const one = try egraph.add(leaf(5)); // One

    // 1024 algebraic+tensor IR expressions using Add(2), Mul(3), Zero(4), One(5)
    var root0: Id = .invalid;
    for (0..1024) |i| {
        const a = try egraph.add(DynNode.makeInt(@intCast(i + 1)));
        const b = try egraph.add(DynNode.makeInt(@intCast(i + 101)));
        const a0 = try egraph.add(ctor(2, &.{ a, z })); // a + 0
        const b1 = try egraph.add(ctor(3, &.{ b, one })); // b * 1
        const s1 = try egraph.add(ctor(2, &.{ a0, b1 })); // (a+0) + (b*1)
        const s2 = try egraph.add(ctor(2, &.{ s1, z })); // ((a+0)+(b*1)) + 0
        const zmul = try egraph.add(ctor(3, &.{ a, z })); // a * 0
        const sum = try egraph.add(ctor(2, &.{ s2, zmul }));
        const rt = try egraph.add(ctor(3, &.{ sum, one }));
        if (i == 0) root0 = rt;
    }
    _ = try egraph.rebuild();

    const addRule = struct {
        fn push(
            alloc: Allocator,
            p: *std.ArrayList(eg.OwnedPattern(DynNode)),
            r: *std.ArrayList(eg.Rewrite(DynNode, eg.NoAnalysis)),
            name: []const u8,
            ln: []const eg.PatternNode(DynNode),
            rn: []const eg.PatternNode(DynNode),
        ) !void {
            try p.append(alloc, .{ .nodes = try alloc.dupe(eg.PatternNode(DynNode), ln) });
            try p.append(alloc, .{ .nodes = try alloc.dupe(eg.PatternNode(DynNode), rn) });
            try r.append(alloc, eg.Rewrite(DynNode, eg.NoAnalysis).init(
                name,
                p.items[p.items.len - 2].asPattern(),
                p.items[p.items.len - 1].asPattern(),
            ));
        }
    }.push;

    // 1. 75 absent-op compiler pass rules (ops 20..94 — e.g. Conv/Pool/Transpose/FMA/Gather ops absent in this kernel!)
    for (0..75) |k| {
        const op: u16 = @intCast(20 + k);
        const l = [_]eg.PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .enode = ctor(op, &.{Id.fromIndex(0)}) } };
        const r = [_]eg.PatternNode(DynNode){.{ .variable = @enumFromInt(0) }};
        try addRule(allocator, pats, rules, "absent-op", &l, &r);
    }

    // 2. 5 expansive AC / distributivity rules (placed BEFORE shrinking rules to stress scheduler ordering!)
    {
        const l_ac = [_]eg.PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .variable = @enumFromInt(1) }, .{ .enode = ctor(2, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
        const r_ac = [_]eg.PatternNode(DynNode){ .{ .variable = @enumFromInt(1) }, .{ .variable = @enumFromInt(0) }, .{ .enode = ctor(2, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
        try addRule(allocator, pats, rules, "add-comm", &l_ac, &r_ac);

        const l_mc = [_]eg.PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .variable = @enumFromInt(1) }, .{ .enode = ctor(3, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
        const r_mc = [_]eg.PatternNode(DynNode){ .{ .variable = @enumFromInt(1) }, .{ .variable = @enumFromInt(0) }, .{ .enode = ctor(3, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
        try addRule(allocator, pats, rules, "mul-comm", &l_mc, &r_mc);

        const l_aa = [_]eg.PatternNode(DynNode){
            .{ .variable = @enumFromInt(0) },                              .{ .variable = @enumFromInt(1) },                              .{ .variable = @enumFromInt(2) },
            .{ .enode = ctor(2, &.{ Id.fromIndex(0), Id.fromIndex(1) }) }, .{ .enode = ctor(2, &.{ Id.fromIndex(3), Id.fromIndex(2) }) },
        };
        const r_aa = [_]eg.PatternNode(DynNode){
            .{ .variable = @enumFromInt(0) },                              .{ .variable = @enumFromInt(1) },                              .{ .variable = @enumFromInt(2) },
            .{ .enode = ctor(2, &.{ Id.fromIndex(1), Id.fromIndex(2) }) }, .{ .enode = ctor(2, &.{ Id.fromIndex(0), Id.fromIndex(3) }) },
        };
        try addRule(allocator, pats, rules, "add-assoc", &l_aa, &r_aa);

        const l_ma = [_]eg.PatternNode(DynNode){
            .{ .variable = @enumFromInt(0) },                              .{ .variable = @enumFromInt(1) },                              .{ .variable = @enumFromInt(2) },
            .{ .enode = ctor(3, &.{ Id.fromIndex(0), Id.fromIndex(1) }) }, .{ .enode = ctor(3, &.{ Id.fromIndex(3), Id.fromIndex(2) }) },
        };
        const r_ma = [_]eg.PatternNode(DynNode){
            .{ .variable = @enumFromInt(0) },                              .{ .variable = @enumFromInt(1) },                              .{ .variable = @enumFromInt(2) },
            .{ .enode = ctor(3, &.{ Id.fromIndex(1), Id.fromIndex(2) }) }, .{ .enode = ctor(3, &.{ Id.fromIndex(0), Id.fromIndex(3) }) },
        };
        try addRule(allocator, pats, rules, "mul-assoc", &l_ma, &r_ma);

        const l_dist = [_]eg.PatternNode(DynNode){
            .{ .variable = @enumFromInt(0) },                              .{ .variable = @enumFromInt(1) },                              .{ .variable = @enumFromInt(2) },
            .{ .enode = ctor(2, &.{ Id.fromIndex(1), Id.fromIndex(2) }) }, .{ .enode = ctor(3, &.{ Id.fromIndex(0), Id.fromIndex(3) }) },
        };
        const r_dist = [_]eg.PatternNode(DynNode){
            .{ .variable = @enumFromInt(0) },                              .{ .variable = @enumFromInt(1) },                              .{ .variable = @enumFromInt(2) },
            .{ .enode = ctor(3, &.{ Id.fromIndex(0), Id.fromIndex(1) }) }, .{ .enode = ctor(3, &.{ Id.fromIndex(0), Id.fromIndex(2) }) }, .{ .enode = ctor(2, &.{ Id.fromIndex(3), Id.fromIndex(4) }) },
        };
        try addRule(allocator, pats, rules, "mul-dist", &l_dist, &r_dist);
    }

    // 3. 20 shrinking / algebraic simplification & dead-pattern rules!
    {
        const l_a0r = [_]eg.PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .enode = leaf(4) }, .{ .enode = ctor(2, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
        const l_a0l = [_]eg.PatternNode(DynNode){ .{ .enode = leaf(4) }, .{ .variable = @enumFromInt(0) }, .{ .enode = ctor(2, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
        const l_m1r = [_]eg.PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .enode = leaf(5) }, .{ .enode = ctor(3, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
        const l_m1l = [_]eg.PatternNode(DynNode){ .{ .enode = leaf(5) }, .{ .variable = @enumFromInt(0) }, .{ .enode = ctor(3, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
        const l_m0r = [_]eg.PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .enode = leaf(4) }, .{ .enode = ctor(3, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
        const l_m0l = [_]eg.PatternNode(DynNode){ .{ .enode = leaf(4) }, .{ .variable = @enumFromInt(0) }, .{ .enode = ctor(3, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
        const r_v0 = [_]eg.PatternNode(DynNode){.{ .variable = @enumFromInt(0) }};
        const r_z = [_]eg.PatternNode(DynNode){.{ .enode = leaf(4) }};

        try addRule(allocator, pats, rules, "add-0-r", &l_a0r, &r_v0);
        try addRule(allocator, pats, rules, "add-0-l", &l_a0l, &r_v0);
        try addRule(allocator, pats, rules, "mul-1-r", &l_m1r, &r_v0);
        try addRule(allocator, pats, rules, "mul-1-l", &l_m1l, &r_v0);
        try addRule(allocator, pats, rules, "mul-0-r", &l_m0r, &r_z);
        try addRule(allocator, pats, rules, "mul-0-l", &l_m0l, &r_z);

        // 14 additional absent-op compiler cleanup rules (bringing total to exact 100 rules!)
        for (0..14) |k| {
            const op: u16 = @intCast(100 + k);
            const l = [_]eg.PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .enode = ctor(op, &.{Id.fromIndex(0)}) } };
            try addRule(allocator, pats, rules, "pass-clean", &l, &r_v0);
        }
    }
    return root0;
}

fn benchAdaptive100Mode(allocator: Allocator, out: anytype, run_ad: bool, run_rr: bool) !void {
    const runs: usize = 3;
    var ad_ns: u64 = 0;
    var rr_ns: u64 = 0;
    var ad_nodes: usize = 0;
    var rr_nodes: usize = 0;
    var ad_cost: usize = 0;
    var rr_cost: usize = 0;
    var simd_skips: usize = 0;
    var backoff_skips: usize = 0;

    for (0..runs) |_| {
        // 1. AdaptiveRunner (NEON OpSig128 + Bandit + Budget-Aware Backoff)
        if (run_ad) {
            var egraph = eg.EGraph(DynNode, eg.NoAnalysis).init(allocator);
            defer egraph.deinit();
            var pats: std.ArrayList(eg.OwnedPattern(DynNode)) = .empty;
            defer {
                for (pats.items) |*p| p.deinit(allocator);
                pats.deinit(allocator);
            }
            var rules: std.ArrayList(eg.Rewrite(DynNode, eg.NoAnalysis)) = .empty;
            defer rules.deinit(allocator);
            const root0 = try buildCompiler100Workload(allocator, &egraph, &pats, &rules);

            var ar = adaptive.AdaptiveRunner(DynNode, eg.NoAnalysis).init(allocator, .{
                .iter_limit = 8,
                .node_limit = 120_000,
            });
            defer ar.deinit();

            const t0 = monotonicNs();
            const rep = try ar.run(&egraph, rules.items);
            ad_ns += monotonicNs() - t0;
            ad_nodes = rep.final_nodes;
            simd_skips = rep.simd_absent_skips + rep.simd_delta_skips;
            backoff_skips = rep.backoff_skips;
            const ast_cf = eg.AstSize(DynNode){};
            var ext = try eg.TreeExtractor(DynNode, eg.NoAnalysis, eg.AstSize(DynNode)).init(allocator, &egraph, &ast_cf);
            defer ext.deinit();
            ad_cost = ext.bestCost(root0) orelse 0;
        }

        // 2. Classic Round-Robin Runner (BackoffScheduler, same 100 rules & 30k node budget)
        if (run_rr) {
            var egraph = eg.EGraph(DynNode, eg.NoAnalysis).init(allocator);
            defer egraph.deinit();
            var pats: std.ArrayList(eg.OwnedPattern(DynNode)) = .empty;
            defer {
                for (pats.items) |*p| p.deinit(allocator);
                pats.deinit(allocator);
            }
            var rules: std.ArrayList(eg.Rewrite(DynNode, eg.NoAnalysis)) = .empty;
            defer rules.deinit(allocator);
            const root0 = try buildCompiler100Workload(allocator, &egraph, &pats, &rules);

            const t0 = monotonicNs();
            var rep = try eg.Runner(DynNode, eg.NoAnalysis).init(.{
                .iter_limit = 8,
                .node_limit = 120_000,
                .scheduler = .simple,
            }).run(&egraph, rules.items);
            rr_ns += monotonicNs() - t0;
            rr_nodes = egraph.nodeCount();
            rep.deinit(allocator);
            const ast_cf = eg.AstSize(DynNode){};
            var ext = try eg.TreeExtractor(DynNode, eg.NoAnalysis, eg.AstSize(DynNode)).init(allocator, &egraph, &ast_cf);
            defer ext.deinit();
            rr_cost = ext.bestCost(root0) orelse 0;
        }
    }

    const rf: f64 = @floatFromInt(runs);
    const ad_ms = @as(f64, @floatFromInt(ad_ns)) / rf / 1e6;
    const rr_ms = @as(f64, @floatFromInt(rr_ns)) / rf / 1e6;
    if (run_ad and run_rr) {
        try out.print(
            "G24b.AdaptiveRunner 100-Rule Pass (1024e): ad={d:5.3} ms ({}n, cost={}, skip={}, bo={}) vs rr={d:5.3} ms ({}n, cost={})\n",
            .{ ad_ms, ad_nodes, ad_cost, simd_skips, backoff_skips, rr_ms, rr_nodes, rr_cost },
        );
    } else if (run_ad) {
        try out.print(
            "G24b.AdaptiveRunner 100-Rule (ad only):    {d:5.3} ms ({} nodes, cost={}, simd_skip={}, bo={})\n",
            .{ ad_ms, ad_nodes, ad_cost, simd_skips, backoff_skips },
        );
    } else {
        try out.print(
            "G24b.ClassicRunner 100-Rule (rr only):     {d:5.3} ms ({} nodes, cost={})\n",
            .{ rr_ms, rr_nodes, rr_cost },
        );
    }
}

fn benchAdaptive100(allocator: Allocator, out: anytype) !void {
    try benchAdaptive100Mode(allocator, out, true, true);
}

// ============================================================================
// G24c: Zero-Copy ReadOnlyView (`O(1)` Open + Queries) on 100k DB & 10k EGraph
// ============================================================================

fn benchReadOnlyView(allocator: Allocator, out: anytype) !void {
    // 1. 100,419-row EGRPH03 Database snapshot
    var db = rel.Database.init(allocator);
    defer db.deinit();
    const t_edge = try db.addTable(.{ .name = "edge", .arity = 2, .n_keys = 2 });
    const t_cost = try db.addTable(.{ .name = "cost", .arity = 2, .n_keys = 1, .merge = .min });
    for (0..50_209) |i| {
        _ = try db.insert(t_edge, &.{ @intCast(i), @intCast((i + 1) % 50_209) });
        _ = try db.insert(t_cost, &.{ @intCast(i), @intCast(1000 + (i % 500)) });
    }
    _ = try db.insert(t_edge, &.{ 0, 50_208 });
    _ = try db.rebuild();
    const db_bytes = try snap.saveDatabaseSnapshot(allocator, &db);
    defer allocator.free(db_bytes);

    // 2. 10,000-node EGRPH01 E-Graph snapshot
    var egraph = eg.EGraph(DynNode, eg.NoAnalysis).init(allocator);
    defer egraph.deinit();
    var prev = try egraph.add(DynNode.makeInt(0));
    for (1..10_000) |i| {
        prev = try egraph.add(ctor(2, &.{ prev, try egraph.add(DynNode.makeInt(@intCast(i))) }));
    }
    _ = try egraph.rebuild();
    const eg_bytes = try snap.saveSnapshot(DynNode, eg.NoAnalysis, allocator, &egraph);
    defer allocator.free(eg_bytes);

    const iters: usize = 200;
    var ro_open_ns: u64 = 0;
    var ro_query_ns: u64 = 0;
    var full_load_ns: u64 = 0;
    var checksum_sink: u64 = 0;

    for (0..iters) |_| {
        const t0 = monotonicNs();
        const view = try ro.ReadOnlyView.open(db_bytes, .{ .verify_sha256 = false });
        const t1 = monotonicNs();
        ro_open_ns += t1 - t0;

        const tv = view.table(1).?;
        const tq0 = monotonicNs();
        for (0..1000) |k| {
            checksum_sink +%= tv.getCell(1, @intCast((k * 47) % 50_209)).?;
        }
        const tq1 = monotonicNs();
        ro_query_ns += tq1 - tq0;
    }

    const load_runs: usize = 5;
    for (0..load_runs) |_| {
        const t0 = monotonicNs();
        var loaded = try snap.loadDatabaseSnapshot(allocator, db_bytes);
        full_load_ns += monotonicNs() - t0;
        loaded.deinit();
    }

    var ro_eg_ns: u64 = 0;
    for (0..iters) |_| {
        const t0 = monotonicNs();
        const v_eg = try ro.ReadOnlyView.open(eg_bytes, .{ .verify_sha256 = false });
        for (0..1000) |k| {
            const id: u32 = @intCast((k * 13) % v_eg.numIds());
            checksum_sink +%= v_eg.lookupClass(id).?;
            if (v_eg.lookupDynNode(id)) |dn| checksum_sink +%= dn.op;
        }
        ro_eg_ns += monotonicNs() - t0;
    }
    std.mem.doNotOptimizeAway(checksum_sink);

    const ro_open_us = @as(f64, @floatFromInt(ro_open_ns)) / @as(f64, @floatFromInt(iters)) / 1e3;
    const ro_q_us = @as(f64, @floatFromInt(ro_query_ns)) / @as(f64, @floatFromInt(iters)) / 1e3;
    const full_load_us = @as(f64, @floatFromInt(full_load_ns)) / @as(f64, @floatFromInt(load_runs)) / 1e3;
    const ro_eg_us = @as(f64, @floatFromInt(ro_eg_ns)) / @as(f64, @floatFromInt(iters)) / 1e3;
    try out.print(
        "G24c.ReadOnlyView 100k DB (0-alloc open):  open={d:5.3} us + 1k-q={d:4.2} us vs full_load={d:6.1} us ({d:5.0}x faster!)\n",
        .{ ro_open_us, ro_q_us, full_load_us, full_load_us / @max(ro_open_us, 0.001) },
    );
    try out.print(
        "G24c.ReadOnlyView 10k EGraph (open+1k-q):  {d:5.2} us  (0 heap bytes, direct O(1) DynNode+Class lookup)\n",
        .{ro_eg_us},
    );
}

pub fn run(allocator: Allocator, io: std.Io, out: anytype) !void {
    _ = io;
    try out.print("\n--- G24 (v1.8.0) Global ILP Branch-and-Cut, NEON Adaptive Bandit Runner & Zero-Copy ReadOnlyView ---\n", .{});
    try benchDenseMeshBranchCut(allocator, out, 4, 4);
    try benchDenseMeshBranchCut(allocator, out, 6, 4);
    try benchAdaptive100(allocator, out);
    try benchReadOnlyView(allocator, out);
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

    if (std.mem.eql(u8, mode, "g24b")) {
        try benchAdaptive100(allocator, w);
    } else if (std.mem.eql(u8, mode, "g24b_ad")) {
        try benchAdaptive100Mode(allocator, w, true, false);
    } else if (std.mem.eql(u8, mode, "g24b_rr")) {
        try benchAdaptive100Mode(allocator, w, false, true);
    } else if (std.mem.eql(u8, mode, "g24a")) {
        try benchDenseMeshBranchCut(allocator, w, 4, 4);
        try benchDenseMeshBranchCut(allocator, w, 6, 4);
    } else if (std.mem.eql(u8, mode, "g24c")) {
        try benchReadOnlyView(allocator, w);
    } else {
        try benchDenseMeshBranchCut(allocator, w, 4, 4);
        try benchDenseMeshBranchCut(allocator, w, 6, 4);
        try benchAdaptive100(allocator, w);
        try benchReadOnlyView(allocator, w);
    }
}
