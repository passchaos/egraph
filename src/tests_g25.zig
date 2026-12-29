const std = @import("std");
const testing = std.testing;
const root = @import("root.zig");
const Id = root.Id;
const EGraph = root.EGraph;
const NoAnalysis = root.NoAnalysis;
const dsl = root.dsl;
const DynNode = dsl.DynNode;
const PatternNode = root.PatternNode;
const OwnedPattern = root.OwnedPattern;
const Rewrite = root.Rewrite;
const auto_mod = root.extract_auto;
const scoped_mod = root.scoped_egraph;
const ro = root.readonly_view;
const rel = root.relational;
const snap = root.snapshot;
const proof_cert = root.proof_cert;
const proof_verifier = root.proof_verifier;
const ParallelPool = root.parallel.ParallelPool;

const DynCost = struct {
    pub const Cost = f64;
    costs: []const f64,
    pub fn nodeCost(self: *const @This(), node: *const DynNode) f64 {
        return if (node.op < self.costs.len) self.costs[node.op] else 1.0;
    }
};

const HwDynCost = struct {
    pub const Cost = f64;
    pub fn nodeCost(_: *const @This(), node: *const DynNode) f64 {
        return switch (node.op) {
            1 => 2.0, // TMA load
            2 => 4.0, // TC compute
            3 => 1.0, // leaf
            else => 3.0,
        };
    }
    pub fn outputBytes(_: *const @This(), node: *const DynNode) u64 {
        return if (node.op == 3) 32 else 64;
    }
    pub fn scratchBytes(_: *const @This(), _: *const DynNode) u64 {
        return 0;
    }
    pub fn outputRegs(_: *const @This(), node: *const DynNode) u32 {
        return if (node.op == 3) 16 else 32;
    }
    pub fn scratchRegs(_: *const @This(), _: *const DynNode) u32 {
        return 0;
    }
    pub fn streamMask(_: *const @This(), node: *const DynNode) u8 {
        return switch (node.op) {
            1 => 0b01, // Stream 0: TMA
            2 => 0b10, // Stream 1: TensorCore
            else => 0b11,
        };
    }
};

fn leaf(op: u16, payload: i64) DynNode {
    return .{ .op = op, .payload = payload, .arity = 0 };
}

fn ctor(op: u16, ch: []const Id) DynNode {
    return DynNode.makeCtor(op, ch);
}

fn bruteForceOptimalDagCost(
    alloc: std.mem.Allocator,
    eg: *const EGraph(DynNode, NoAnalysis),
    cf: *const DynCost,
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
                const cc = eg.find(ch);
                if (!id_map.contains(cc)) {
                    try id_map.put(alloc, cc, @intCast(cids.items.len));
                    try cids.append(alloc, cc);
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
        cf: *const DynCost,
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
                    if (!self.dfs(@intCast(u))) return false;
                }
            }
            return true;
        }
        fn dfs(self: *@This(), u: u32) bool {
            self.color[u] = 1;
            const ni = self.chosen[u];
            if (ni != std.math.maxInt(u32)) {
                const nd = &self.eg.getClass(self.cids[u]).nodes.items[ni];
                for (nd.children()) |ch| {
                    const v = self.id_map.get(self.eg.find(ch)).?;
                    if (self.color[v] == 1) return false;
                    if (self.color[v] == 0 and !self.dfs(v)) return false;
                }
            }
            self.color[u] = 2;
            return true;
        }
        fn search(self: *@This(), cur_cost: f64) void {
            if (cur_cost >= self.best) return;
            var next_u: ?u32 = null;
            for (0..self.cids.len) |u| {
                if (self.active[u] and self.chosen[u] == std.math.maxInt(u32)) {
                    next_u = @intCast(u);
                    break;
                }
            }
            const u = next_u orelse {
                if (self.isAcyclic() and cur_cost < self.best) self.best = cur_cost;
                return;
            };
            const nodes = self.eg.getClass(self.cids[u]).nodes.items;
            for (nodes, 0..) |*nd, ni| {
                const nc = self.cf.nodeCost(nd);
                if (cur_cost + nc >= self.best) continue;
                self.chosen[u] = @intCast(ni);
                var newly: [4]u32 = undefined;
                var n_new: usize = 0;
                for (nd.children()) |ch| {
                    const v = self.id_map.get(self.eg.find(ch)).?;
                    if (!self.active[v]) {
                        self.active[v] = true;
                        newly[n_new] = v;
                        n_new += 1;
                    }
                }
                self.search(cur_cost + nc);
                for (newly[0..n_new]) |v| self.active[v] = false;
                self.chosen[u] = std.math.maxInt(u32);
            }
        }
    };
    var o = Oracle{
        .eg = eg,
        .cf = cf,
        .cids = cids.items,
        .id_map = &id_map,
        .chosen = chosen,
        .active = active,
        .color = color,
    };
    o.search(0.0);
    return o.best;
}

test "G25 Pillar 1: Unified extractExactAuto portfolio dispatch, cross-solver parity & brute-force oracle" {
    const alloc = testing.allocator;
    var costs = [_]f64{1.0} ** 32;
    costs[1] = 10.0; // expensive leaf
    costs[2] = 2.0; // cheap shared op
    costs[3] = 3.0; // alt op
    costs[4] = 8.0; // independent fallback
    costs[5] = 0.5; // cheap cyclic edge
    const cf = DynCost{ .costs = &costs };

    // Topology A: Acyclic low-treewidth 12L ML residual diamond -> MUST pick `.treewidth`!
    {
        var eg = EGraph(DynNode, NoAnalysis).init(alloc);
        defer eg.deinit();
        var prev = try eg.add(leaf(1, 0));
        for (0..12) |layer| {
            const left = try eg.add(ctor(2, &.{prev}));
            const right = try eg.add(ctor(3, &.{prev}));
            const fused = try eg.add(ctor(2, &.{ left, right }));
            const alt = try eg.add(ctor(4, &.{ prev, leaf_id: {
                break :leaf_id try eg.add(leaf(1, @intCast(layer + 1)));
            } }));
            _ = try eg.union_(fused, alt);
            prev = fused;
        }
        _ = try eg.rebuild();

        var auto_res = try auto_mod.extractExactAuto(DynNode, NoAnalysis, DynCost, alloc, &eg, &cf, &.{prev}, .{});
        defer auto_res.deinit(alloc);
        try testing.expectEqual(auto_mod.SolverKind.treewidth, auto_res.chosen_solver);
        try testing.expect(!auto_res.profile.has_cycles);
        try testing.expect(auto_res.is_exact);

        // Cross-check bit-exact parity against forced `.branch_and_bound` and `.branch_cut`!
        var bnb_res = try auto_mod.extractExactAuto(DynNode, NoAnalysis, DynCost, alloc, &eg, &cf, &.{prev}, .{ .force_solver = .branch_and_bound });
        defer bnb_res.deinit(alloc);
        var bc_res = try auto_mod.extractExactAuto(DynNode, NoAnalysis, DynCost, alloc, &eg, &cf, &.{prev}, .{ .force_solver = .branch_cut });
        defer bc_res.deinit(alloc);
        try testing.expectApproxEqAbs(bnb_res.cost, auto_res.cost, 1e-6);
        try testing.expectApproxEqAbs(bc_res.cost, auto_res.cost, 1e-6);

        // Also verify `extractExactAutoIncremental` wrapper parity!
        var incr = root.IncrementalDagExtractor(DynNode, NoAnalysis, DynCost).init(alloc);
        defer incr.deinit();
        _ = try incr.build(&eg, &cf, &.{prev});
        costs[2] = 2.5;
        defer costs[2] = 2.0;
        const inc_r = try auto_mod.extractExactAutoIncremental(DynNode, NoAnalysis, DynCost, &incr, &eg, &cf, &.{2});
        try testing.expectEqual(auto_mod.SolverKind.incremental, inc_r.chosen_solver);
        var full_after = try auto_mod.extractExactAuto(DynNode, NoAnalysis, DynCost, alloc, &eg, &cf, &.{prev}, .{});
        defer full_after.deinit(alloc);
        try testing.expectApproxEqAbs(full_after.cost, inc_r.stats.total_cost, 1e-6);
    }

    // Topology B: Dense cyclic 2D mesh (3x3 = 9 cls, 3 roots + cyclic ring) -> MUST pick `.branch_cut`
    // and match exhaustive brute-force enumerator oracle bit-exact!
    {
        var eg = EGraph(DynNode, NoAnalysis).init(alloc);
        defer eg.deinit();
        var grid: [9]Id = undefined;
        for (0..3) |j| grid[j] = try eg.add(leaf(1, @intCast(j)));
        for (1..3) |r| {
            for (0..3) |j| {
                const p0 = grid[(r - 1) * 3 + j];
                const p1 = grid[(r - 1) * 3 + ((j + 1) % 3)];
                const n1 = try eg.add(ctor(2, &.{ p0, p1 }));
                const n2 = try eg.add(ctor(3, &.{ p1, p0 }));
                const ind = try eg.add(leaf(4, @intCast(r * 10 + j)));
                _ = try eg.union_(n1, n2);
                _ = try eg.union_(n1, ind);
                grid[r * 3 + j] = n1;
            }
        }
        // Inject a cheap cycle on row 1 (cost 0.5) so cyclic path beats acyclic if cycles aren't broken!
        const c01 = try eg.add(ctor(5, &.{grid[4]}));
        const c12 = try eg.add(ctor(5, &.{grid[5]}));
        const c20 = try eg.add(ctor(5, &.{grid[3]}));
        _ = try eg.union_(grid[3], c01);
        _ = try eg.union_(grid[4], c12);
        _ = try eg.union_(grid[5], c20);
        _ = try eg.rebuild();

        const roots = grid[6..9];
        var auto_res = try auto_mod.extractExactAuto(DynNode, NoAnalysis, DynCost, alloc, &eg, &cf, roots, .{});
        defer auto_res.deinit(alloc);
        try testing.expectEqual(auto_mod.SolverKind.branch_cut, auto_res.chosen_solver);
        try testing.expect(auto_res.profile.has_cycles);
        try testing.expect(auto_res.profile.cyclic_classes >= 3);
        try testing.expect(auto_res.is_exact);

        const oracle = try bruteForceOptimalDagCost(alloc, &eg, &cf, roots);
        try testing.expectApproxEqAbs(oracle, auto_res.cost, 1e-6);

        var bnb_res = try auto_mod.extractExactAuto(DynNode, NoAnalysis, DynCost, alloc, &eg, &cf, roots, .{ .force_solver = .branch_and_bound });
        defer bnb_res.deinit(alloc);
        try testing.expectApproxEqAbs(oracle, bnb_res.cost, 1e-6);
    }

    // Topology C: Hardware-constrained dual-stream 0-spill extraction via `extractExactAutoHardware`!
    {
        var eg = EGraph(DynNode, NoAnalysis).init(alloc);
        defer eg.deinit();
        const x = try eg.add(leaf(3, 0));
        const a1 = try eg.add(ctor(1, &.{x}));
        const b1 = try eg.add(ctor(2, &.{x}));
        const join = try eg.add(ctor(2, &.{ a1, b1 }));
        _ = try eg.rebuild();

        const hw_cf = HwDynCost{};
        var hw_res = try auto_mod.extractExactAutoHardware(DynNode, NoAnalysis, HwDynCost, alloc, &eg, &hw_cf, &.{join}, .{
            .num_streams = 2,
            .memory_budget = 512,
            .register_budget = 128,
        });
        defer hw_res.deinit(alloc);
        try testing.expectEqual(auto_mod.SolverKind.hardware_schedule, hw_res.chosen_solver);
        try testing.expect(hw_res.result.is_exact);
        // x(1.0) -> parallel a1(2.0 on S0) & b1(4.0 on S1) -> join(4.0 on S1) => makespan = 1 + 4 + 4 = 9.0 (vs serial 11.0)!
        try testing.expectApproxEqAbs(@as(f64, 9.0), hw_res.result.makespan, 1e-6);
    }
}

test "G25 Pillar 1: extractExactAuto exhaustive OOM safety" {
    const Runner = struct {
        fn run(a: std.mem.Allocator) anyerror!void {
            var costs = [_]f64{1.0} ** 16;
            costs[1] = 6.0;
            costs[2] = 2.0;
            costs[5] = 0.5;
            const cf = DynCost{ .costs = &costs };

            var eg = EGraph(DynNode, NoAnalysis).init(a);
            defer eg.deinit();
            const l0 = try eg.add(leaf(1, 0));
            const l1 = try eg.add(leaf(1, 1));
            const s0 = try eg.add(ctor(2, &.{ l0, l1 }));
            const s1 = try eg.add(ctor(2, &.{ l1, l0 }));
            _ = try eg.union_(s0, s1);
            const cyc = try eg.add(ctor(5, &.{s0}));
            _ = try eg.union_(s0, cyc);
            const top = try eg.add(ctor(2, &.{ s0, l0 }));
            _ = try eg.rebuild();

            var res = try auto_mod.extractExactAuto(DynNode, NoAnalysis, DynCost, a, &eg, &cf, &.{top}, .{});
            defer res.deinit(a);
            try testing.expect(res.is_exact);
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Runner.run, .{});
}

test "G25 Pillar 2: ScopedEGraph dominator-tree scoping, sibling isolation, scoped rules & EGPRF02 proofs" {
    const alloc = testing.allocator;
    const Seg = scoped_mod.ScopedEGraph(DynNode, NoAnalysis);

    // Ops: 1=Var, 2=Add, 3=Mul, 4=Zero, 5=Load, 6=AlignedLoad128, 7=TileMatMul, 8=FastTmaMatMul
    var seg = Seg.init(alloc);
    defer seg.deinit();
    try seg.enableExplanations();

    const zero = try seg.add(leaf(4, 0));
    const vx = try seg.add(leaf(1, 10));
    const vy = try seg.add(leaf(1, 20));
    const vz = try seg.add(leaf(1, 30));
    const ptr = try seg.add(leaf(1, 40));
    const stride = try seg.add(leaf(1, 50));
    const m_dim = try seg.add(leaf(1, 60));

    // Shared IR expressions in entry block B0:
    const mul_yz = try seg.add(ctor(3, &.{ vy, vz }));
    const expr_sum = try seg.add(ctor(2, &.{ vx, mul_yz })); // x + (y * z)
    const expr_load = try seg.add(ctor(5, &.{ ptr, stride })); // Load(ptr, stride)
    const expr_mm = try seg.add(ctor(7, &.{ m_dim, vx })); // TileMatMul(M, x)
    _ = try seg.rebuild();

    const base_nodes = seg.egraph.nodeCount();
    const base_classes = seg.egraph.classCount();

    // Plain algebraic rules: 0 + ?a -> ?a, 0 * ?a -> 0, ?a + 0 -> ?a
    const l_a0l = [_]PatternNode(DynNode){ .{ .enode = leaf(4, 0) }, .{ .variable = @enumFromInt(0) }, .{ .enode = ctor(2, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
    const r_v0 = [_]PatternNode(DynNode){.{ .variable = @enumFromInt(0) }};
    const l_a0r = [_]PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .enode = leaf(4, 0) }, .{ .enode = ctor(2, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
    const l_m0l = [_]PatternNode(DynNode){ .{ .enode = leaf(4, 0) }, .{ .variable = @enumFromInt(0) }, .{ .enode = ctor(3, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
    const r_z = [_]PatternNode(DynNode){.{ .enode = leaf(4, 0) }};

    const plain_rules = [_]Rewrite(DynNode, NoAnalysis){
        Rewrite(DynNode, NoAnalysis).init("add-zero-l", .{ .nodes = &l_a0l }, .{ .nodes = &r_v0 }),
        Rewrite(DynNode, NoAnalysis).init("add-zero-r", .{ .nodes = &l_a0r }, .{ .nodes = &r_v0 }),
        Rewrite(DynNode, NoAnalysis).init("mul-zero-l", .{ .nodes = &l_m0l }, .{ .nodes = &r_z }),
    };

    // Context-sensitive scoped rules:
    //   1) Load(?p, ?s) -> AlignedLoad128(?p, ?s)  IF dominating block proves `stride % 128 == 0`!
    //   2) TileMatMul(?m, ?x) -> FastTmaMatMul(?m, ?x) IF dominating block proves `M >= 4096`!
    const l_ld = [_]PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .variable = @enumFromInt(1) }, .{ .enode = ctor(5, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
    const r_ald = [_]PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .variable = @enumFromInt(1) }, .{ .enode = ctor(6, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
    const l_mm = [_]PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .variable = @enumFromInt(1) }, .{ .enode = ctor(7, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
    const r_fmm = [_]PatternNode(DynNode){ .{ .variable = @enumFromInt(0) }, .{ .variable = @enumFromInt(1) }, .{ .enode = ctor(8, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };

    const checkAligned = struct {
        fn ok(ctx: *const Seg, _: Id, subst: *const root.Subst) bool {
            const s_id = subst.get(@enumFromInt(1)) orelse return false;
            return ctx.isAligned(s_id, 128);
        }
    }.ok;
    const checkLargeM = struct {
        fn ok(ctx: *const Seg, _: Id, subst: *const root.Subst) bool {
            const m_id = subst.get(@enumFromInt(0)) orelse return false;
            const iv = ctx.queryInterval(m_id) orelse return false;
            return iv.isAtLeast(4096);
        }
    }.ok;

    const scoped_rules = [_]Seg.ScopedRule{
        .{ .rewrite = Rewrite(DynNode, NoAnalysis).init("align-load-128", .{ .nodes = &l_ld }, .{ .nodes = &r_ald }), .scope_cond = &checkAligned },
        .{ .rewrite = Rewrite(DynNode, NoAnalysis).init("tma-matmul-4096", .{ .nodes = &l_mm }, .{ .nodes = &r_fmm }), .scope_cond = &checkLargeM },
    };

    // 1. Enter Branch B1: `if (x == 0 && stride % 256 == 0)` (note 256 % 128 == 0 -> divisor implication!)
    try seg.pushBlock(1, &.{
        .{ .eq_classes = .{ .lhs = vx, .rhs = zero, .label = "B1:x==0" } },
        .{ .alignment_mod = .{ .class_id = stride, .modulus = 256, .remainder = 0 } },
    });
    try testing.expectEqual(@as(usize, 1), seg.scopeDepth());
    try testing.expect(seg.isAligned(stride, 128));
    _ = try seg.saturateBlock(&plain_rules, &scoped_rules, .{});
    // Inside B1: `x + (y*z) == y*z` AND `Load -> AlignedLoad128` fired, while `TileMatMul` did NOT fire!
    try testing.expect(seg.areEqual(expr_sum, mul_yz));
    try testing.expect(!seg.areEqual(expr_sum, vx));
    const aligned_node = try seg.add(ctor(6, &.{ ptr, stride }));
    try testing.expect(seg.areEqual(expr_load, aligned_node));

    // Export independently verifiable EGPRF02 proof cert for `expr_sum == mul_yz` inside B1!
    var cert_b1 = try seg.exportBlockProofCert(alloc, expr_sum, mul_yz, proof_cert.encodeDynNode);
    defer cert_b1.deinit(alloc);
    const bytes_b1 = try proof_cert.saveProofCert(alloc, &cert_b1);
    defer alloc.free(bytes_b1);
    const vrep_b1 = try proof_verifier.verifyProofBytes(alloc, bytes_b1, &.{});
    try testing.expect(vrep_b1.steps_checked >= 1);

    // 2. Push nested child B1a: `if (M >= 4096)` (inherits B1's `x == 0` and `stride % 128 == 0`!)
    try seg.pushBlock(2, &.{
        .{ .interval_tighten = .{ .class_id = m_dim, .lo = 4096, .hi = 65536 } },
    });
    try testing.expectEqual(@as(usize, 2), seg.scopeDepth());
    try testing.expect(seg.isAligned(stride, 128));
    try testing.expect(seg.isPositive(m_dim));
    _ = try seg.saturateBlock(&plain_rules, &scoped_rules, .{});
    const fast_mm = try seg.add(ctor(8, &.{ m_dim, vx }));
    try testing.expect(seg.areEqual(expr_mm, fast_mm));

    // Pop B1a and B1 cleanly back to B0!
    try seg.popBlock();
    try testing.expectEqual(@as(usize, 1), seg.scopeDepth());
    try testing.expect(seg.queryInterval(m_dim) == null);
    try seg.popBlock();
    try testing.expectEqual(@as(usize, 0), seg.scopeDepth());
    try testing.expectEqual(base_nodes, seg.egraph.nodeCount());
    try testing.expectEqual(base_classes, seg.egraph.classCount());
    try testing.expect(!seg.areEqual(expr_sum, mul_yz));
    try testing.expect(!seg.isAligned(stride, 128));

    // 3. Enter Sibling Branch B2: `if (y == 0)` -> MUST see zero leakage from B1/B1a!
    try seg.pushBlock(3, &.{
        .{ .eq_classes = .{ .lhs = vy, .rhs = zero, .label = "B2:y==0" } },
    });
    _ = try seg.saturateBlock(&plain_rules, &scoped_rules, .{});
    try testing.expect(seg.areEqual(expr_sum, vx));
    try testing.expect(!seg.areEqual(expr_sum, mul_yz));
    try testing.expect(!seg.isAligned(stride, 128));

    // Export & verify sibling B2's independent EGPRF02 proof (`expr_sum == vx`)!
    var cert_b2 = try seg.exportBlockProofCert(alloc, expr_sum, vx, proof_cert.encodeDynNode);
    defer cert_b2.deinit(alloc);
    const bytes_b2 = try proof_cert.saveProofCert(alloc, &cert_b2);
    defer alloc.free(bytes_b2);
    const vrep_b2 = try proof_verifier.verifyProofBytes(alloc, bytes_b2, &.{});
    try testing.expect(vrep_b2.steps_checked >= 1);

    try seg.popBlock();
    try testing.expectEqual(base_nodes, seg.egraph.nodeCount());
    try testing.expectEqual(base_classes, seg.egraph.classCount());

    // 4. Automated single-pass `optimizeDominatorTree` over 4-block CFG (B0 -> B1 -> B1a, B0 -> B2)!
    var costs = [_]f64{1.0} ** 16;
    costs[1] = 1.0;
    costs[2] = 2.0;
    costs[3] = 3.0;
    costs[4] = 1.0;
    costs[5] = 10.0; // unaligned Load
    costs[6] = 2.0; // AlignedLoad128 (5x cheaper!)
    costs[7] = 20.0; // TileMatMul
    costs[8] = 4.0; // FastTmaMatMul (5x cheaper!)
    const cf = DynCost{ .costs = &costs };

    const a_b1 = [_]scoped_mod.ScopeAssumption{
        .{ .eq_classes = .{ .lhs = vx, .rhs = zero, .label = "B1:x==0" } },
        .{ .alignment_mod = .{ .class_id = stride, .modulus = 128, .remainder = 0 } },
    };
    const a_b1a = [_]scoped_mod.ScopeAssumption{
        .{ .interval_tighten = .{ .class_id = m_dim, .lo = 4096, .hi = 65536 } },
    };
    const a_b2 = [_]scoped_mod.ScopeAssumption{
        .{ .eq_classes = .{ .lhs = vy, .rhs = zero, .label = "B2:y==0" } },
    };
    const dom_blocks = [_]scoped_mod.DomTreeBlock{
        .{ .block_id = 0, .idom = null, .assumptions = &.{}, .roots = &.{ expr_sum, expr_load, expr_mm } },
        .{ .block_id = 1, .idom = 0, .assumptions = &a_b1, .roots = &.{ expr_sum, expr_load, expr_mm } },
        .{ .block_id = 2, .idom = 1, .assumptions = &a_b1a, .roots = &.{ expr_sum, expr_load, expr_mm } },
        .{ .block_id = 3, .idom = 0, .assumptions = &a_b2, .roots = &.{ expr_sum, expr_load, expr_mm } },
    };

    const opt_res = try seg.optimizeDominatorTree(DynCost, alloc, &dom_blocks, &plain_rules, &scoped_rules, &cf, .{}, .{});
    defer {
        for (opt_res) |*r| r.deinit(alloc);
        alloc.free(opt_res);
    }
    try testing.expectEqual(@as(usize, 4), opt_res.len);
    // B1 strictly cheaper than B0 (AlignedLoad128 + x==0); B1a strictly cheaper than B1 (FastTmaMatMul);
    // B2 cheaper than B0 (y==0) but did NOT get B1's AlignedLoad128 or B1a's FastTmaMatMul!
    try testing.expect(opt_res[1].cost < opt_res[0].cost);
    try testing.expect(opt_res[2].cost < opt_res[1].cost);
    try testing.expect(opt_res[3].cost < opt_res[0].cost);
    try testing.expect(opt_res[2].cost < opt_res[3].cost);
    try testing.expectEqual(@as(usize, 0), seg.scopeDepth());
    try testing.expectEqual(base_nodes, seg.egraph.nodeCount());
}

test "G25 Pillar 2: ScopedEGraph + ExplanationForest rollback exhaustive OOM safety" {
    const Runner = struct {
        fn run(a: std.mem.Allocator) anyerror!void {
            const Seg = scoped_mod.ScopedEGraph(DynNode, NoAnalysis);
            var seg = Seg.init(a);
            defer seg.deinit();
            try seg.enableExplanations();

            const z = try seg.add(leaf(4, 0));
            const x = try seg.add(leaf(1, 1));
            const y = try seg.add(leaf(1, 2));
            const sum = try seg.add(ctor(2, &.{ x, y }));
            _ = try seg.rebuild();

            const l_a0l = [_]PatternNode(DynNode){ .{ .enode = leaf(4, 0) }, .{ .variable = @enumFromInt(0) }, .{ .enode = ctor(2, &.{ Id.fromIndex(0), Id.fromIndex(1) }) } };
            const r_v0 = [_]PatternNode(DynNode){.{ .variable = @enumFromInt(0) }};
            const rules = [_]Rewrite(DynNode, NoAnalysis){
                Rewrite(DynNode, NoAnalysis).init("add-zero-l", .{ .nodes = &l_a0l }, .{ .nodes = &r_v0 }),
            };

            try seg.pushBlock(1, &.{.{ .eq_classes = .{ .lhs = x, .rhs = z, .label = "x==0" } }});
            _ = try seg.saturateBlock(&rules, &.{}, .{ .iter_limit = 4 });
            try testing.expect(seg.areEqual(sum, y));
            try seg.popBlock();
            try testing.expect(!seg.areEqual(sum, y));
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Runner.run, .{});
}

test "G25 Pillar 3: Zero-Copy ReadOnlyView pattern matcher, 2/3-way equi-join, EGRPH04 overlay & 1T==4T==8T parallel EGRPH03" {
    const alloc = testing.allocator;

    // 1. EGraphSubView zero-alloc pattern matcher (`scanByOp` & `matchPattern`)!
    {
        var eg = EGraph(DynNode, NoAnalysis).init(alloc);
        defer eg.deinit();
        const a = try eg.add(leaf(1, 10));
        const b = try eg.add(leaf(1, 20));
        const c = try eg.add(leaf(1, 30));
        const mul1 = try eg.add(ctor(3, &.{ a, b }));
        const mul2 = try eg.add(ctor(3, &.{ b, c }));
        _ = try eg.add(ctor(2, &.{ mul1, c })); // Add(Mul, Leaf)
        _ = try eg.add(ctor(2, &.{ mul2, a })); // Add(Mul, Leaf)
        _ = try eg.add(ctor(2, &.{ a, b })); // Add(Leaf, Leaf) - should NOT match Add(Mul, ?z)
        _ = try eg.rebuild();

        const eg_bytes = try snap.saveSnapshot(DynNode, NoAnalysis, alloc, &eg);
        defer alloc.free(eg_bytes);

        // Open & match with ZERO heap allocations!
        const view = try ro.ReadOnlyView.open(eg_bytes, .{ .verify_sha256 = true });
        const egv = view.egraph.?;
        var op_cur = egv.scanByOp(2);
        try testing.expectEqual(@as(u64, 3), op_cur.countAll());

        const pat_ops = [_]?u16{ 3, null };
        var pat_cur = egv.matchPattern(.{ .op = 2, .expected_arity = 2, .child_ops = &pat_ops });
        try testing.expectEqual(@as(u64, 2), pat_cur.countAll());
    }

    // 2. Relational Database -> Parallel EGRPH03 bit-exact 1T == 4T == 8T + Zero-Alloc 2-Way & 3-Way Equi-Join + EGRPH04 Overlay!
    {
        var db = rel.Database.init(alloc);
        defer db.deinit();
        const t_edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
        const t_mid = try db.addTable(.{ .name = "Mid", .arity = 2, .n_keys = 2 });
        const t_cost = try db.addTable(.{ .name = "Cost", .arity = 2, .n_keys = 1, .merge = .min });

        // Edge(u, v): (0..50) -> (1..51) sorted on col 0 & col 1!
        for (0..50) |i| {
            _ = try db.insert(t_edge, &.{ @intCast(i), @intCast(i + 1) });
        }
        // Mid(v, w): unsorted insertion order on col 0 so we test BOTH sorted & NEON unsorted probes!
        var k: usize = 30;
        while (k > 0) {
            k -= 1;
            _ = try db.insert(t_mid, &.{ @intCast(k + 10), @intCast(k + 100) });
        }
        // Cost(w, c): sorted on col 0 for w in 100..120 -> 20 hits for 3-way join!
        for (0..20) |i| {
            _ = try db.insert(t_cost, &.{ @intCast(100 + i), @intCast(500 - i) });
        }

        const serial_bytes = try snap.saveDatabaseSnapshot(alloc, &db);
        defer alloc.free(serial_bytes);

        const par_1t = try snap.saveDatabaseSnapshotParallel(alloc, &db, null);
        defer alloc.free(par_1t);
        try testing.expectEqualSlices(u8, serial_bytes, par_1t);

        const pool4 = try ParallelPool.init(alloc, 4);
        defer pool4.deinit();
        const par_4t = try snap.saveDatabaseSnapshotParallel(alloc, &db, pool4);
        defer alloc.free(par_4t);
        try testing.expectEqualSlices(u8, serial_bytes, par_4t);

        const pool8 = try ParallelPool.init(alloc, 8);
        defer pool8.deinit();
        const par_8t = try snap.saveDatabaseSnapshotParallel(alloc, &db, pool8);
        defer alloc.free(par_8t);
        try testing.expectEqualSlices(u8, serial_bytes, par_8t);

        // Open ZERO-ALLOC ReadOnlyView and verify 2-way & 3-way equi-join exact counts!
        const view = try ro.ReadOnlyView.open(par_4t, .{ .verify_sha256 = true });
        const tv_edge = view.findTable("Edge").?.view;
        const tv_mid = view.findTable("Mid").?.view;
        const tv_cost = view.findTable("Cost").?.view;

        try testing.expect(tv_edge.isColMonotonic(0));
        try testing.expect(!tv_mid.isColMonotonic(0));
        try testing.expect(tv_cost.isColMonotonic(0));

        // Edge[1] (1..50) == Mid[0] (10..39) => exact 30 hits!
        var j2 = ro.ReadOnlyEquiJoin2.init(tv_edge, 1, tv_mid, 0);
        try testing.expectEqual(@as(u64, 30), j2.countAll());

        // Edge[1] == Mid[0] AND Mid[1] (100..129) == Cost[0] (100..119) => exact 20 hits!
        var j3 = ro.ReadOnlyEquiJoin3.init(tv_edge, 1, tv_mid, 0, 1, tv_cost, 0);
        try testing.expectEqual(@as(u64, 20), j3.countAll());

        // Capture base marker, mutate DB (delete 2 rows, update 1 cost via min, add 3 new Edge rows), emit EGRPH04!
        var marker = try snap.captureDeltaBase(alloc, &db, par_4t);
        defer marker.deinit(alloc);
        try testing.expect(db.deleteKey(t_edge, &.{ 10, 11 })); // removes v=11 -> -1 join hit
        try testing.expect(db.deleteKey(t_edge, &.{ 11, 12 })); // removes v=12 -> -1 join hit
        _ = try db.insert(t_cost, &.{ 100, 42 }); // min merge: 500 -> 42
        _ = try db.insert(t_edge, &.{ 999, 11 }); // re-introduces v=11 via new delta row -> +1 join hit!
        const delta_bytes = try snap.saveDatabaseDeltaSnapshot(alloc, &db, &marker, .{});
        defer alloc.free(delta_bytes);

        // Open ZERO-ALLOC `ReadOnlyDeltaOverlay` and verify live overlaid reads & join count (30 - 2 + 1 = 29)!
        const ov = try ro.ReadOnlyDeltaOverlay.open(par_4t, delta_bytes, .{ .verify_sha256 = true });
        try testing.expectEqual(@as(u32, 49), ov.effectiveLiveRowCount(0)); // 50 - 2 + 1 = 49
        // Functional `.min` supersedes old base row 0 and appends (100, 42) in EGRPH04 delta!
        try testing.expect(!ov.isBaseRowLive(2, 0));
        var merged_row: [2]u32 = undefined;
        try testing.expect(ov.lookupFirstKey(2, &.{100}, &merged_row));
        try testing.expectEqual(@as(u32, 42), merged_row[1]);
        try testing.expectEqual(@as(u64, 29), ov.join2Count(0, 1, 1, 0));
    }

    // 3. CLI `(extract-auto)`, `(scope-push/assume/pop)`, and `(ro-join)` end-to-end!
    {
        var sess = dsl.DslSession.init(alloc);
        defer sess.deinit();
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(alloc);
        try sess.evalSource(
            \\(datatype E (N i64) (Add E E) (Zero))
            \\(set-cost Add 2)
            \\(set-cost Zero 1)
            \\(rewrite (Add (Zero) ?x) ?x)
            \\(let x (N 7))
            \\(let y (N 9))
            \\(let s (Add x y))
            \\(extract-auto s)
            \\(scope-push "B1")
            \\(scope-assume x (Zero))
            \\(run 2)
            \\(check (= s y))
            \\(scope-pop)
            \\(relation L (i64 i64))
            \\(relation R (i64 i64))
            \\(L 1 10) (L 2 20) (L 3 30)
            \\(R 10 100) (R 20 200) (R 40 400)
            \\(save-db "mem_g25.egdb")
            \\(ro-join "mem_g25.egdb" L 1 R 0)
        , &out);
        try testing.expect(std.mem.indexOf(u8, out.items, "auto solver=treewidth") != null);
        try testing.expect(std.mem.indexOf(u8, out.items, "ok scope-push label=B1 depth=1") != null);
        try testing.expect(std.mem.indexOf(u8, out.items, "ok scope-pop depth=0") != null);
        try testing.expect(std.mem.indexOf(u8, out.items, "ok ro-join hits=2") != null);
    }
}

test "G25 Pillar 3: Parallel EGRPH03 snapshot writer exhaustive OOM safety" {
    const Runner = struct {
        fn run(a: std.mem.Allocator) anyerror!void {
            var db = rel.Database.init(a);
            defer db.deinit();
            const t = try db.addTable(.{ .name = "T", .arity = 2, .n_keys = 2 });
            for (0..32) |i| {
                _ = try db.insert(t, &.{ @intCast(i), @intCast(i * 3) });
            }
            const bytes = try snap.saveDatabaseSnapshotParallel(a, &db, null);
            defer a.free(bytes);
            const hdr = try snap.verifyDatabaseSnapshot(bytes);
            try testing.expectEqual(@as(u32, 32), hdr.total_rows);
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Runner.run, .{});
}
