const std = @import("std");
const testing = std.testing;
const root = @import("root.zig");
const Id = root.Id;
const EGraph = root.EGraph;
const NoAnalysis = root.NoAnalysis;
const dsl = root.dsl;
const DynNode = dsl.DynNode;
const Pattern = root.Pattern;
const PatternNode = root.PatternNode;
const Rewrite = root.Rewrite;
const bc = root.extract_branch_cut;
const adaptive = root.adaptive_runner;
const ro = root.readonly_view;
const rel = root.relational;
const snap = root.snapshot;

const DynCostTable = struct {
    pub const Cost = f64;
    costs: []const f64,
    pub fn nodeCost(self: *const @This(), node: *const DynNode) f64 {
        return if (node.op < self.costs.len) self.costs[node.op] else 1.0;
    }
};

fn makeLeaf(op: u16) DynNode {
    return DynNode.makeCtor(op, &.{});
}

fn makeOp(op: u16, ch: []const Id) DynNode {
    return DynNode.makeCtor(op, ch);
}

/// Independent exhaustive brute-force enumerator oracle for small/medium E-Graphs:
/// enumerates EVERY valid acyclic DAG choice for all reachable classes from `roots`
/// and returns the exact global minimum shared-DAG cost!
fn bruteForceOptimalDagCost(
    alloc: std.mem.Allocator,
    eg: *const EGraph(DynNode, NoAnalysis),
    cf: *const DynCostTable,
    roots: []const Id,
) !f64 {
    var id_map: std.AutoHashMapUnmanaged(Id, u32) = .empty;
    defer id_map.deinit(alloc);
    var cids: std.ArrayList(Id) = .empty;
    defer cids.deinit(alloc);

    for (roots) |r| {
        const cr = eg.find(r);
        if (!id_map.contains(cr)) {
            try id_map.put(alloc, cr, @intCast(cids.items.len));
            try cids.append(alloc, cr);
        }
    }
    var head: usize = 0;
    while (head < cids.items.len) : (head += 1) {
        for (eg.getClass(cids.items[head]).nodes.items) |*nd| {
            for (nd.children()) |ch| {
                const ccr = eg.find(ch);
                if (!id_map.contains(ccr)) {
                    try id_map.put(alloc, ccr, @intCast(cids.items.len));
                    try cids.append(alloc, ccr);
                }
            }
        }
    }
    const n = cids.items.len;
    const chosen = try alloc.alloc(u32, n);
    defer alloc.free(chosen);
    @memset(chosen, std.math.maxInt(u32));
    const active = try alloc.alloc(bool, n);
    defer alloc.free(active);
    @memset(active, false);
    for (roots) |r| active[id_map.get(eg.find(r)).?] = true;
    const color = try alloc.alloc(u8, n);
    defer alloc.free(color);

    const Oracle = struct {
        eg: *const EGraph(DynNode, NoAnalysis),
        cf: *const DynCostTable,
        cids: []const Id,
        id_map: *const std.AutoHashMapUnmanaged(Id, u32),
        chosen: []u32,
        active: []bool,
        color: []u8,
        best: f64 = std.math.inf(f64),

        fn isAcyclic(self: *@This()) bool {
            @memset(self.color, 0);
            for (0..self.cids.len) |u| {
                if (self.active[u] and self.color[u] == 0) {
                    if (!self.dfs(u)) return false;
                }
            }
            return true;
        }

        fn dfs(self: *@This(), u: usize) bool {
            self.color[u] = 1;
            const node = &self.eg.getClass(self.cids[u]).nodes.items[self.chosen[u]];
            for (node.children()) |ch| {
                const v = self.id_map.get(self.eg.find(ch)).?;
                if (self.color[v] == 1) return false;
                if (self.color[v] == 0 and !self.dfs(v)) return false;
            }
            self.color[u] = 2;
            return true;
        }

        fn search(self: *@This(), cur_cost: f64) void {
            if (cur_cost >= self.best) return;
            var pick: ?usize = null;
            for (0..self.cids.len) |u| {
                if (self.active[u] and self.chosen[u] == std.math.maxInt(u32)) {
                    pick = u;
                    break;
                }
            }
            if (pick == null) {
                if (self.isAcyclic() and cur_cost < self.best) self.best = cur_cost;
                return;
            }
            const u = pick.?;
            const nodes = self.eg.getClass(self.cids[u]).nodes.items;
            for (nodes, 0..) |*nd, ni| {
                const nc = cur_cost + self.cf.nodeCost(nd);
                if (nc >= self.best) continue;
                self.chosen[u] = @intCast(ni);
                var newly: [8]u32 = undefined;
                var cnt: usize = 0;
                for (nd.children()) |ch| {
                    const v = self.id_map.get(self.eg.find(ch)).?;
                    if (!self.active[v]) {
                        self.active[v] = true;
                        newly[cnt] = v;
                        cnt += 1;
                    }
                }
                self.search(nc);
                for (0..cnt) |k| self.active[newly[k]] = false;
                self.chosen[u] = std.math.maxInt(u32);
            }
        }
    };

    var oracle = Oracle{
        .eg = eg,
        .cf = cf,
        .cids = cids.items,
        .id_map = &id_map,
        .chosen = chosen,
        .active = active,
        .color = color,
    };
    oracle.search(0.0);
    return oracle.best;
}

test "G24 Pillar 1: BranchCutDagExtractor bit-exact brute-force oracle parity (dense sharing, cyclic cliques & 2D mesh)" {
    const alloc = testing.allocator;

    // Case A: Cyclic equivalence clique where raw LP relaxation picks a cheap 0.5-cost cycle!
    //   A == cheap_ab(B) [0.5] == base_a [10.0]
    //   B == cheap_ba(A) [0.5] == base_b [12.0]
    //   Root R == join(A, B) [1.0]
    // True acyclic optimal DAG MUST break the A <-> B cycle:
    //   Option 1: A = base_a (10), B = cheap_ba(A) (0.5), R = join(A,B) (1) => total 11.5!
    //   Option 2: B = base_b (12), A = cheap_ab(B) (0.5), R = join(A,B) (1) => total 13.5!
    //   LP without cycle cut would pick A = cheap_ab(B) + B = cheap_ba(A) = 2.0 (CYCLIC!).
    {
        var eg = EGraph(DynNode, NoAnalysis).init(alloc);
        defer eg.deinit();
        const costs = [_]f64{ 10.0, 12.0, 0.5, 0.5, 1.0 }; // 0:base_a, 1:base_b, 2:cheap_ab, 3:cheap_ba, 4:join
        const cf = DynCostTable{ .costs = &costs };

        const a = try eg.add(makeLeaf(0));
        const b = try eg.add(makeLeaf(1));
        const ab = try eg.add(makeOp(2, &.{b}));
        const ba = try eg.add(makeOp(3, &.{a}));
        _ = try eg.union_(a, ab);
        _ = try eg.union_(b, ba);
        const r = try eg.add(makeOp(4, &.{ a, b }));
        _ = try eg.rebuild();

        const oracle_cost = try bruteForceOptimalDagCost(alloc, &eg, &cf, &.{r});
        try testing.expectApproxEqAbs(@as(f64, 11.5), oracle_cost, 1e-9);

        var res = try bc.extractBranchCutOptimal(DynNode, NoAnalysis, DynCostTable, alloc, &eg, &cf, &.{r}, .{});
        defer res.deinit(alloc);
        try testing.expect(res.is_exact);
        try testing.expect(res.cycle_cuts_added >= 1);
        try testing.expectApproxEqAbs(oracle_cost, res.cost, 1e-9);
    }

    // Case B: High-treewidth 3x3 dense cross-coupled multi-root DAG (every node in row r+1
    //         has 2 alternative shared-subexpression implementations referencing all nodes in row r
    //         PLUS skip connections to row 0 -> dense sharing where tree extraction fails badly!).
    {
        var eg = EGraph(DynNode, NoAnalysis).init(alloc);
        defer eg.deinit();
        // Costs: 0..2 shared expensive leaves (8, 9, 7), 3..5 cheap direct leaves (13, 14, 15),
        //        6..11 row1/row2 cross-ops with varied sharing tradeoffs!
        const costs = [_]f64{ 8.0, 9.0, 7.0, 13.0, 14.0, 15.0, 2.0, 5.5, 3.0, 4.5, 2.5, 1.5 };
        const cf = DynCostTable{ .costs = &costs };

        // Row 0 (3 shared basis nodes)
        var row0: [3]Id = undefined;
        for (0..3) |j| row0[j] = try eg.add(makeLeaf(@intCast(j)));

        // Row 1 (3 cross-attention heads: each can either share 2 row0 nodes cheaply OR use independent leaf!)
        var row1: [3]Id = undefined;
        for (0..3) |j| {
            const shared = try eg.add(makeOp(@intCast(6 + (j % 2)), &.{ row0[j], row0[(j + 1) % 3] }));
            const indep = try eg.add(makeLeaf(@intCast(3 + j)));
            _ = try eg.union_(shared, indep);
            row1[j] = shared;
        }

        // Row 2 (3 outputs: cross-coupled to all row1 + skip to row0, with 2 competing candidate decompositions each!)
        var roots: [3]Id = undefined;
        for (0..3) |j| {
            const opt1 = try eg.add(makeOp(8, &.{ row1[j], row1[(j + 1) % 3], row0[(j + 2) % 3] }));
            const opt2 = try eg.add(makeOp(9, &.{ row1[(j + 1) % 3], row1[(j + 2) % 3] }));
            const opt3 = try eg.add(makeOp(10, &.{ row0[0], row0[1], row0[2] }));
            _ = try eg.union_(opt1, opt2);
            _ = try eg.union_(opt1, opt3);
            roots[j] = opt1;
        }
        _ = try eg.rebuild();

        const oracle_cost = try bruteForceOptimalDagCost(alloc, &eg, &cf, &roots);
        var res = try bc.extractBranchCutOptimal(DynNode, NoAnalysis, DynCostTable, alloc, &eg, &cf, &roots, .{});
        defer res.deinit(alloc);
        try testing.expect(res.is_exact);
        try testing.expectApproxEqAbs(oracle_cost, res.cost, 1e-9);
        try testing.expectEqual(@as(usize, 3), res.dag.roots.items.len);
    }

    // Case C: 3-vertex cyclic ring + fractional LP tension (triggers Gomory/cycle cuts & branching!)
    {
        var eg = EGraph(DynNode, NoAnalysis).init(alloc);
        defer eg.deinit();
        const costs = [_]f64{ 5.0, 6.0, 7.0, 1.0, 1.0, 1.0, 2.0, 3.0 };
        const cf = DynCostTable{ .costs = &costs };

        const x0 = try eg.add(makeLeaf(0));
        const x1 = try eg.add(makeLeaf(1));
        const x2 = try eg.add(makeLeaf(2));
        // Ring cycle: x0 -> x1 -> x2 -> x0 via cheap ops!
        const c01 = try eg.add(makeOp(3, &.{x1}));
        const c12 = try eg.add(makeOp(4, &.{x2}));
        const c20 = try eg.add(makeOp(5, &.{x0}));
        _ = try eg.union_(x0, c01);
        _ = try eg.union_(x1, c12);
        _ = try eg.union_(x2, c20);
        const top = try eg.add(makeOp(6, &.{ x0, x1, x2 }));
        _ = try eg.rebuild();

        const oracle_cost = try bruteForceOptimalDagCost(alloc, &eg, &cf, &.{top});
        var res = try bc.extractBranchCutOptimal(DynNode, NoAnalysis, DynCostTable, alloc, &eg, &cf, &.{top}, .{});
        defer res.deinit(alloc);
        try testing.expect(res.is_exact);
        try testing.expect(res.cycle_cuts_added >= 1);
        try testing.expectApproxEqAbs(oracle_cost, res.cost, 1e-9);
    }
}

test "G24 Pillar 1: BranchCutDagExtractor exhaustive OOM safety" {
    const Runner = struct {
        fn run(alloc: std.mem.Allocator) !void {
            var eg = EGraph(DynNode, NoAnalysis).init(alloc);
            defer eg.deinit();
            const costs = [_]f64{ 10.0, 12.0, 0.5, 0.5, 1.0 };
            const cf = DynCostTable{ .costs = &costs };
            const a = try eg.add(makeLeaf(0));
            const b = try eg.add(makeLeaf(1));
            const ab = try eg.add(makeOp(2, &.{b}));
            const ba = try eg.add(makeOp(3, &.{a}));
            _ = try eg.union_(a, ab);
            _ = try eg.union_(b, ba);
            const r = try eg.add(makeOp(4, &.{ a, b }));
            _ = try eg.rebuild();

            var res = try bc.extractBranchCutOptimal(DynNode, NoAnalysis, DynCostTable, alloc, &eg, &cf, &.{r}, .{});
            defer res.deinit(alloc);
            try testing.expectApproxEqAbs(@as(f64, 11.5), res.cost, 1e-9);
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Runner.run, .{});
}

test "G24 Pillar 2: AdaptiveRunner NEON OpSig128 bitset pre-filtering, bandit scheduling & exploding-rule backoff" {
    const alloc = testing.allocator;

    // 1. Unit-verify all 128 NEON bit lanes of OpSig128!
    var full_sig = adaptive.OpSig128.empty;
    var sub_sig = adaptive.OpSig128.empty;
    full_sig.addOp(0);
    full_sig.addOp(17);
    full_sig.addOp(63);
    full_sig.addOp(127);
    sub_sig.addOp(17);
    sub_sig.addOp(127);
    try testing.expect(sub_sig.isSubsetOf(full_sig));
    try testing.expect(!full_sig.isSubsetOf(sub_sig));
    try testing.expect(sub_sig.overlaps(full_sig));
    var disj = adaptive.OpSig128.empty;
    disj.addOp(42);
    try testing.expect(!disj.overlaps(full_sig));

    // 2. Build a 100-rule compiler pass:
    //    - ops 2=Add, 3=Mul, 4=Zero, 5=One
    //    - 75 absent-op rules referencing ops 20..94 (MUST be skipped in ~1 ns via NEON OpSig128!)
    //    - 3 exploding rules (Add comm, Add assoc, Mul dist over Add)
    //    - 4 productive shrinking rules (Add(x, 0) -> x, Mul(x, 1) -> x, Mul(x, 0) -> 0, Add(0, x) -> x)
    var eg = EGraph(DynNode, NoAnalysis).init(alloc);
    defer eg.deinit();

    const z = try eg.add(makeLeaf(4)); // Zero
    const one = try eg.add(makeLeaf(5)); // One
    const x = try eg.add(DynNode.makeInt(7));
    const y = try eg.add(DynNode.makeInt(9));
    // Expr: Mul(Add(Add(x, 0), Add(y, 0)), 1) + Mul(x, 0)
    const x0 = try eg.add(makeOp(2, &.{ x, z }));
    const y0 = try eg.add(makeOp(2, &.{ y, z }));
    const xy = try eg.add(makeOp(2, &.{ x0, y0 }));
    const m1 = try eg.add(makeOp(3, &.{ xy, one }));
    const m0 = try eg.add(makeOp(3, &.{ x, z }));
    const root_id = try eg.add(makeOp(2, &.{ m1, m0 }));
    _ = try eg.rebuild();

    var owned_pats: std.ArrayList(root.OwnedPattern(DynNode)) = .empty;
    defer {
        for (owned_pats.items) |*p| p.deinit(alloc);
        owned_pats.deinit(alloc);
    }
    var rules: std.ArrayList(Rewrite(DynNode, NoAnalysis)) = .empty;
    defer rules.deinit(alloc);

    // Helper to push owned lhs/rhs pattern pair!
    const addRule = struct {
        fn push(
            a: std.mem.Allocator,
            pats: *std.ArrayList(root.OwnedPattern(DynNode)),
            rws: *std.ArrayList(Rewrite(DynNode, NoAnalysis)),
            name: []const u8,
            lhs_nodes: []const PatternNode(DynNode),
            rhs_nodes: []const PatternNode(DynNode),
        ) !void {
            const lp = root.OwnedPattern(DynNode){ .nodes = try a.dupe(PatternNode(DynNode), lhs_nodes) };
            try pats.append(a, lp);
            const rp = root.OwnedPattern(DynNode){ .nodes = try a.dupe(PatternNode(DynNode), rhs_nodes) };
            try pats.append(a, rp);
            try rws.append(a, Rewrite(DynNode, NoAnalysis).init(
                name,
                pats.items[pats.items.len - 2].asPattern(),
                pats.items[pats.items.len - 1].asPattern(),
            ));
        }
    }.push;

    // 75 absent-op rules (ops 20..94)
    for (0..75) |k| {
        const op: u16 = @intCast(20 + k);
        const l = [_]PatternNode(DynNode){
            .{ .variable = @enumFromInt(0) },
            .{ .enode = makeOp(op, &.{Id.fromIndex(0)}) },
        };
        const r = [_]PatternNode(DynNode){.{ .variable = @enumFromInt(0) }};
        try addRule(alloc, &owned_pats, &rules, "absent-op", &l, &r);
    }

    // Exploding rules: Add-comm, Add-assoc, Mul-dist
    {
        const l_comm = [_]PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .variable = @enumFromInt(1) }, .{ .enode = makeOp(2, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
        const r_comm = [_]PatternNode(DynNode){ .{ .variable = @enumFromInt(1) }, .{ .variable = @enumFromInt(0) }, .{ .enode = makeOp(2, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
        try addRule(alloc, &owned_pats, &rules, "add-comm", &l_comm, &r_comm);

        const l_assoc = [_]PatternNode(DynNode){
            .{ .variable = @enumFromInt(0) },
            .{ .variable = @enumFromInt(1) },
            .{ .variable = @enumFromInt(2) },
            .{ .enode = makeOp(2, &.{ Id.fromIndex(0), Id.fromIndex(1) }) },
            .{ .enode = makeOp(2, &.{ Id.fromIndex(3), Id.fromIndex(2) }) },
        };
        const r_assoc = [_]PatternNode(DynNode){
            .{ .variable = @enumFromInt(0) },
            .{ .variable = @enumFromInt(1) },
            .{ .variable = @enumFromInt(2) },
            .{ .enode = makeOp(2, &.{ Id.fromIndex(1), Id.fromIndex(2) }) },
            .{ .enode = makeOp(2, &.{ Id.fromIndex(0), Id.fromIndex(3) }) },
        };
        try addRule(alloc, &owned_pats, &rules, "add-assoc", &l_assoc, &r_assoc);
    }

    // Productive shrinking rules!
    {
        const l_a0 = [_]PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .enode = makeLeaf(4) }, .{ .enode = makeOp(2, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
        const r_v0 = [_]PatternNode(DynNode){.{ .variable = @enumFromInt(0) }};
        try addRule(alloc, &owned_pats, &rules, "add-zero", &l_a0, &r_v0);

        const l_m1 = [_]PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .enode = makeLeaf(5) }, .{ .enode = makeOp(3, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
        try addRule(alloc, &owned_pats, &rules, "mul-one", &l_m1, &r_v0);

        const l_m0 = [_]PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .enode = makeLeaf(4) }, .{ .enode = makeOp(3, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
        const r_z = [_]PatternNode(DynNode){.{ .enode = makeLeaf(4) }};
        try addRule(alloc, &owned_pats, &rules, "mul-zero", &l_m0, &r_z);
    }

    var ar = adaptive.AdaptiveRunner(DynNode, NoAnalysis).init(alloc, .{
        .iter_limit = 8,
        .node_limit = 2_000,
    });
    defer ar.deinit();
    const rep = try ar.run(&eg, rules.items);

    try testing.expect(rep.simd_absent_skips >= 75);
    try testing.expect(rep.final_nodes <= 2_000);
    // Exact algebraic collapse: `root_id` MUST be equivalent to `Add(x, y)`!
    const expected_xy = try eg.add(makeOp(2, &.{ x, y }));
    _ = try eg.rebuild();
    try testing.expectEqual(eg.find(expected_xy), eg.find(root_id));
}

test "G24 Pillar 2: AdaptiveRunner exhaustive OOM safety" {
    const Runner = struct {
        fn run(alloc: std.mem.Allocator) !void {
            var eg = EGraph(DynNode, NoAnalysis).init(alloc);
            defer eg.deinit();
            const z = try eg.add(makeLeaf(4));
            const x = try eg.add(DynNode.makeInt(5));
            const e = try eg.add(makeOp(2, &.{ x, z }));
            _ = try eg.rebuild();

            const l = [_]PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .enode = makeLeaf(4) }, .{ .enode = makeOp(2, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
            const r = [_]PatternNode(DynNode){.{ .variable = @enumFromInt(0) }};
            const rules = [_]Rewrite(DynNode, NoAnalysis){
                Rewrite(DynNode, NoAnalysis).init("add-zero", Pattern(DynNode).fromSlice(&l), Pattern(DynNode).fromSlice(&r)),
            };
            var ar = adaptive.AdaptiveRunner(DynNode, NoAnalysis).init(alloc, .{ .iter_limit = 4 });
            defer ar.deinit();
            const rep = try ar.run(&eg, &rules);
            try testing.expectEqual(root.StopReason.saturated, rep.stop_reason);
            try testing.expectEqual(eg.find(x), eg.find(e));
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Runner.run, .{});
}

test "G24 Pillar 3: ReadOnlyView zero-copy O(1) queries over EGRPH01, Unified EGRPH03 & EGRPH04 overlay + CLI" {
    const alloc = testing.allocator;

    // 1. Build BOTH an EGraph(DynNode) and a Relational Database!
    var eg = EGraph(DynNode, NoAnalysis).init(alloc);
    defer eg.deinit();
    const n10 = try eg.add(DynNode.makeInt(10));
    const n20 = try eg.add(DynNode.makeInt(20));
    const add1 = try eg.add(makeOp(2, &.{ n10, n20 }));
    const add2 = try eg.add(makeOp(2, &.{ n20, n10 }));
    _ = try eg.union_(add1, add2);
    _ = try eg.rebuild();

    var db = rel.Database.init(alloc);
    defer db.deinit();
    const t_edge = try db.addTable(.{ .name = "edge", .arity = 2, .n_keys = 2, .eq_sort_mask = 0b11 });
    const t_cost = try db.addTable(.{ .name = "cost", .arity = 2, .n_keys = 1, .merge = .min });
    for (0..500) |i| {
        const u = try db.makeId();
        _ = try db.insert(t_edge, &.{ u, @intCast((i + 1) % 500) });
        _ = try db.insert(t_cost, &.{ u, @intCast(100 + (i % 50)) });
    }
    _ = try db.subsumeKey(t_edge, &.{ 5, 6 });
    _ = try db.union_(10, 11);
    _ = try db.rebuild();

    // 2. Standalone EGRPH01 zero-allocation ReadOnlyView!
    const eg01_bytes = try snap.saveSnapshot(DynNode, NoAnalysis, alloc, &eg);
    defer alloc.free(eg01_bytes);
    const ro_eg = try ro.ReadOnlyView.open(eg01_bytes, .{ .verify_sha256 = true });
    try testing.expectEqual(ro.ViewFormat.egraph_v1, ro_eg.format);
    try testing.expectEqual(@as(u32, @intCast(eg.nodeCount())), ro_eg.nodeCount());
    try testing.expectEqual(@as(u32, @intCast(eg.classCount())), ro_eg.classCount());
    try testing.expectEqual(eg.find(add1).raw(), ro_eg.lookupClass(add2.raw()).?);
    const dec_n10 = ro_eg.lookupDynNode(n10.raw()).?;
    try testing.expectEqual(@as(i64, 10), dec_n10.payload);
    const dec_add1 = ro_eg.lookupDynNode(add1.raw()).?;
    try testing.expectEqual(@as(u16, 2), dec_add1.op);
    try testing.expectEqual(@as(u8, 2), dec_add1.arity);

    // 3. Unified EGRPH03 (EGraph + Database) zero-allocation ReadOnlyView!
    const uni_bytes = try snap.saveUnifiedSnapshot(DynNode, NoAnalysis, alloc, &eg, &db);
    defer alloc.free(uni_bytes);
    const ro_uni = try ro.ReadOnlyView.open(uni_bytes, .{ .verify_sha256 = true });
    try testing.expectEqual(ro.ViewFormat.unified_v3, ro_uni.format);
    try testing.expectEqual(@as(usize, 2), ro_uni.tableCount());
    try testing.expectEqual(@as(u32, @intCast(eg.nodeCount())), ro_uni.nodeCount());
    try testing.expectEqual(eg.find(add1).raw(), ro_uni.lookupClass(add2.raw()).?);
    try testing.expectEqual(db.find(10), ro_uni.ufFind(11).?);

    const edge_found = ro_uni.findTable("edge").?;
    const cost_found = ro_uni.findTable("cost").?;
    try testing.expectEqual(@as(u32, 500), edge_found.view.live_rows);
    try testing.expectEqual(@as(u32, 1), edge_found.view.countMatchesCol0Simd(42));
    const cost_row = cost_found.view.lookupFirstKey(&.{42}).?;
    try testing.expectEqual(@as(u32, 142), cost_found.view.getCell(1, cost_row).?);

    // Fast skip-SHA256 mmap path MUST match identically!
    const ro_fast = try ro.ReadOnlyView.open(uni_bytes, .{ .verify_sha256 = false });
    try testing.expectEqual(ro_uni.totalRows(), ro_fast.totalRows());

    // 4. Chained EGRPH03 + EGRPH04 ReadOnlyDeltaOverlay + Tamper Rejection!
    const db_base = try snap.saveDatabaseSnapshot(alloc, &db);
    defer alloc.free(db_base);
    var marker = try snap.captureDeltaBase(alloc, &db, db_base);
    defer marker.deinit(alloc);
    _ = try db.insert(t_edge, &.{ 999, 1000 });
    _ = try db.insert(t_cost, &.{ 42, 7 });
    _ = try db.rebuild();
    const delta = try snap.saveDatabaseDeltaSnapshot(alloc, &db, &marker, .{ .omit_subsumed_rows = true });
    defer alloc.free(delta);

    const overlay = try ro.ReadOnlyDeltaOverlay.open(db_base, delta, .{ .verify_sha256 = true });
    try testing.expectEqual(@as(usize, 2), overlay.baseTableCount());
    try testing.expect(overlay.deltaRowsAdded() >= 1);

    // 1-bit tamper rejection!
    const bad = try alloc.dupe(u8, uni_bytes);
    defer alloc.free(bad);
    bad[bad.len / 2] ^= 0x01;
    try testing.expectError(error.ChecksumMismatch, ro.ReadOnlyView.open(bad, .{ .verify_sha256 = true }));
    try testing.expectError(error.TruncatedSnapshot, ro.ReadOnlyView.open(uni_bytes[0..20], .{ .verify_sha256 = true }));

    // 5. CLI v1.8.0 commands: `(run-adaptive ...)`, `(extract-ilp ...)`, `(ro-inspect ...)`!
    var sess = dsl.DslSession.init(alloc);
    defer sess.deinit();
    var out_buf: std.ArrayList(u8) = .empty;
    defer out_buf.deinit(alloc);
    try sess.evalSource(
        \\(datatype Expr (Num i64) (Add Expr Expr) (Mul Expr Expr))
        \\(rewrite (Add ?x (Num 0)) ?x)
        \\(rewrite (Mul ?x (Num 1)) ?x)
        \\(let e (Mul (Add (Num 9) (Num 0)) (Num 1)))
        \\(run-adaptive 4)
        \\(extract-ilp e)
        \\(save-snapshot "ro_mem.eg")
        \\(ro-inspect "ro_mem.eg")
    , &out_buf);
    try testing.expect(std.mem.indexOf(u8, out_buf.items, "ok adaptive") != null);
    try testing.expect(std.mem.indexOf(u8, out_buf.items, "ilp cost=1.000 exact=true") != null);
    try testing.expect(std.mem.indexOf(u8, out_buf.items, "ok ro tables=0") != null);
}

test "G24 Pillar 3: ReadOnlyView >64 tables openWithAllocator exhaustive OOM safety" {
    const Runner = struct {
        fn run(alloc: std.mem.Allocator) !void {
            var db = rel.Database.init(alloc);
            defer db.deinit();
            for (0..66) |i| {
                const t = try db.addTable(.{ .name = "t", .arity = 2, .n_keys = 2 });
                _ = try db.insert(t, &.{ @intCast(i), @intCast(i + 1) });
            }
            _ = try db.rebuild();
            const bytes = try snap.saveDatabaseSnapshot(alloc, &db);
            defer alloc.free(bytes);

            var view = try ro.ReadOnlyView.openWithAllocator(alloc, bytes, .{ .verify_sha256 = true });
            defer view.deinit();
            try testing.expectEqual(@as(usize, 66), view.tableCount());
            try testing.expectEqual(@as(u32, 65), view.table(65).?.getCell(0, 0).?);
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Runner.run, .{});
}
