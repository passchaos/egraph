//! G27 (`v2.1.0`) Comprehensive Unit, Brute-Force Oracle, & Exhaustive OOM Tests:
//!   - Pillar 1: 2-Vertex Separator (`k <= 2`) Hybrid Treewidth+ILP Decomposition &
//!     Exact `2x2` Boundary Coupling Chain DP (mandatory dual-stream + optional/coupled
//!     stream-skipping bonus vs brute-force enumerator oracle + parallel 1T==4T + auto dispatch)
//!   - Pillar 2: Unified `ScopedHybridEngine` (`EGraph + Database` atomic CFG dominator scoping,
//!     sibling isolation, cross-boundary saturation & zero-trust `EGPRF02` proofs)
//!   - Pillar 3: Zero-Alloc `ReadOnlyView` SIMD `scanRange`, `scanFilter`, `ReadOnlySemiJoin`,
//!     `ReadOnlyAntiJoin`, sorted-key `ReadOnlyGroupByCursor`, `ReadOnlyDeltaOverlay` & CLI `v2.1.0`

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;

const Id = @import("id.zig").Id;
const NoAnalysis = @import("analysis.zig").NoAnalysis;
const EGraph = @import("egraph.zig").EGraph;
const DynNode = @import("cli_dsl.zig").DynNode;
const pattern_mod = @import("pattern.zig");
const rel = @import("relational.zig");
const hybrid_mod = @import("hybrid.zig");
const scoped_hybrid_mod = @import("scoped_hybrid.zig");
const extract_hybrid = @import("extract_hybrid.zig");
const extract_bc = @import("extract_branch_cut.zig");
const extract_auto = @import("extract_auto.zig");
const snap = @import("snapshot.zig");
const ro_mod = @import("readonly_view.zig");
const proof_verifier = @import("proof_verifier.zig");
const parallel_mod = @import("parallel.zig");
const cli_dsl = @import("cli_dsl.zig");

const DynEG = EGraph(DynNode, NoAnalysis);

fn mkDyn(op: u16, payload: i64, ch: []const Id) DynNode {
    var nd = DynNode{ .op = op, .payload = payload, .arity = @intCast(ch.len) };
    for (ch, 0..) |c, i| nd.children_buf[i] = c;
    return nd;
}

const OpTableCost = struct {
    pub const Cost = f64;
    costs: []const f64,
    pub fn nodeCost(self: *const OpTableCost, node: *const DynNode) f64 {
        return if (node.op < self.costs.len) self.costs[node.op] else 1.0;
    }
};

/// Ground-truth brute-force acyclic enumerator oracle for small E-Graphs (<= 24 classes):
/// exhaustively enumerates EVERY valid acyclic e-node choice subset covering `roots` and
/// returns the exact global minimum shared DAG cost!
fn bruteForceExactCost(
    allocator: Allocator,
    eg: *const DynEG,
    cf: *const OpTableCost,
    roots: []const Id,
) !f64 {
    var id_to_idx: std.AutoHashMapUnmanaged(Id, u32) = .empty;
    defer id_to_idx.deinit(allocator);
    var classes: std.ArrayList(Id) = .empty;
    defer classes.deinit(allocator);
    var r_idxs: std.ArrayList(u32) = .empty;
    defer r_idxs.deinit(allocator);

    for (roots) |r| {
        const cr = eg.find(r);
        const idx = id_to_idx.get(cr) orelse blk: {
            const ni: u32 = @intCast(classes.items.len);
            try id_to_idx.put(allocator, cr, ni);
            try classes.append(allocator, cr);
            break :blk ni;
        };
        try r_idxs.append(allocator, idx);
    }
    var h: usize = 0;
    while (h < classes.items.len) : (h += 1) {
        for (eg.getClass(classes.items[h]).nodes.items) |*nd| {
            for (nd.children()) |ch| {
                const cc = eg.find(ch);
                if (!id_to_idx.contains(cc)) {
                    const ni: u32 = @intCast(classes.items.len);
                    try id_to_idx.put(allocator, cc, ni);
                    try classes.append(allocator, cc);
                }
            }
        }
    }

    const n = classes.items.len;
    const chosen = try allocator.alloc(i32, n);
    defer allocator.free(chosen);
    @memset(chosen, -1);

    const State = struct {
        eg: *const DynEG,
        cf: *const OpTableCost,
        classes: []const Id,
        id_to_idx: *const std.AutoHashMapUnmanaged(Id, u32),
        chosen: []i32,
        best: f64 = std.math.inf(f64),
        vis: []u8,

        fn hasCycle(st: *@This()) bool {
            @memset(st.vis, 0);
            for (0..st.classes.len) |u| {
                if (st.chosen[u] >= 0 and st.vis[u] == 0) {
                    if (st.dfsCycle(u)) return true;
                }
            }
            return false;
        }

        fn dfsCycle(st: *@This(), u: usize) bool {
            st.vis[u] = 1;
            const ni: usize = @intCast(st.chosen[u]);
            const nd = &st.eg.getClass(st.classes[u]).nodes.items[ni];
            for (nd.children()) |ch| {
                const v = st.id_to_idx.get(st.eg.find(ch)).?;
                if (st.vis[v] == 1) return true;
                if (st.vis[v] == 0 and st.chosen[v] >= 0) {
                    if (st.dfsCycle(v)) return true;
                }
            }
            st.vis[u] = 2;
            return false;
        }

        fn search(st: *@This(), need_list: []const u32, cur_cost: f64) void {
            if (cur_cost >= st.best) return;
            // Find first needed class not yet chosen!
            var pick: ?u32 = null;
            for (need_list) |u| {
                if (st.chosen[u] < 0) {
                    pick = u;
                    break;
                }
            }
            if (pick == null) {
                if (!st.hasCycle() and cur_cost < st.best) {
                    st.best = cur_cost;
                }
                return;
            }
            const u = pick.?;
            const cls = st.eg.getClass(st.classes[u]);
            var next_buf: [64]u32 = undefined;
            for (cls.nodes.items, 0..) |*nd, ni| {
                const c = st.cf.nodeCost(nd);
                if (cur_cost + c >= st.best) continue;
                st.chosen[u] = @intCast(ni);
                var len: usize = 0;
                for (need_list) |x| {
                    if (st.chosen[x] < 0) {
                        next_buf[len] = x;
                        len += 1;
                    }
                }
                for (nd.children()) |ch| {
                    const v = st.id_to_idx.get(st.eg.find(ch)).?;
                    if (st.chosen[v] < 0) {
                        var dup = false;
                        for (next_buf[0..len]) |x| if (x == v) {
                            dup = true;
                            break;
                        };
                        if (!dup) {
                            next_buf[len] = v;
                            len += 1;
                        }
                    }
                }
                st.search(next_buf[0..len], cur_cost + c);
                st.chosen[u] = -1;
            }
        }
    };

    const vis = try allocator.alloc(u8, n);
    defer allocator.free(vis);
    var st = State{
        .eg = eg,
        .cf = cf,
        .classes = classes.items,
        .id_to_idx = &id_to_idx,
        .chosen = chosen,
        .vis = vis,
    };
    st.search(r_idxs.items, 0.0);
    return st.best;
}

/// Builds a true 0-articulation Dual-Stream Pre-Norm Residual + KV-Cache graph with an
/// OPTIONAL / COUPLED 2-vertex cut `{a_cut, b_cut}` above a cyclic shared lower pocket!
/// The upper root can choose:
///   - `StreamAOnly(a_top)` (op 4), OR
///   - `StreamBOnly(b_top)` (op 5), OR
///   - `DualFuse(a_top, b_top)` (op 6) — sharing the expensive lower cyclic pocket!
fn buildOptionalDualStreamGraph(allocator: Allocator) !struct { eg: DynEG, root: Id } {
    var eg = DynEG.init(allocator);
    errdefer eg.deinit();

    // Shared input x => ZERO single-vertex articulation points!
    const x = try eg.add(mkDyn(0, 1, &.{}));
    // Lower cyclic shared core (op 7 = expensive shared core, op 3 = cycle decoy)
    const core0 = try eg.add(mkDyn(7, 10, &.{x}));
    const core1 = try eg.add(mkDyn(7, 11, &.{core0}));
    const core0_cyc = try eg.add(mkDyn(3, 12, &.{core1}));
    _ = try eg.union_(core0, core0_cyc);

    // Lower dual boundary `{a_cut, b_cut}` BOTH depend on the shared cyclic `core1`!
    const a_cut = try eg.add(mkDyn(1, 20, &.{core1}));
    const b_cut = try eg.add(mkDyn(1, 21, &.{core1}));

    // Upper dual streams (2 layers each) -> NO edge between Stream A and Stream B!
    var a_cur = a_cut;
    var b_cur = b_cut;
    for (0..2) |i| {
        a_cur = try eg.add(mkDyn(2, @intCast(30 + i), &.{a_cur}));
        b_cur = try eg.add(mkDyn(2, @intCast(40 + i), &.{b_cur}));
    }

    // Root has 3 fusion alternatives: A-only (op 4), B-only (op 5), or DualFuse(A, B) (op 6)!
    const r_dual = try eg.add(mkDyn(6, 100, &.{ a_cur, b_cur }));
    const r_a_only = try eg.add(mkDyn(4, 101, &.{a_cur}));
    const r_b_only = try eg.add(mkDyn(5, 102, &.{b_cur}));
    _ = try eg.union_(r_dual, r_a_only);
    _ = try eg.union_(r_dual, r_b_only);
    _ = try eg.rebuild();
    return .{ .eg = eg, .root = eg.find(r_dual) };
}

/// Builds a deep `num_layers` Dual-Stream Pre-Norm Residual + KV-Cache graph (0 articulation cuts!)
/// with `num_pockets` embedded dense cyclic skip-attention pockets separated by 2-vertex cut pairs!
fn buildDeepDualStreamWithPockets(allocator: Allocator, seg_layers: usize, num_pockets: usize) !struct { eg: DynEG, root: Id } {
    var eg = DynEG.init(allocator);
    errdefer eg.deinit();

    const x = try eg.add(mkDyn(0, 1, &.{}));
    var a = try eg.add(mkDyn(1, 2, &.{x}));
    var b = try eg.add(mkDyn(1, 3, &.{x}));
    var salt: i64 = 100;

    for (0..num_pockets) |pk| {
        // Sparse dual corridor segment
        for (0..seg_layers) |_| {
            salt += 1;
            const na = try eg.add(mkDyn(1, salt, &.{a}));
            salt += 1;
            const nb = try eg.add(mkDyn(1, salt, &.{b}));
            // Local rewrite alternative on Stream A
            salt += 1;
            const na_alt = try eg.add(mkDyn(2, salt, &.{a}));
            _ = try eg.union_(na, na_alt);
            a = na;
            b = nb;
        }

        // Embedded dense cyclic 4-node skip-attention pocket between `{a, b}` and `{pa_out, pb_out}`!
        const pki: i64 = @intCast(pk);
        const p0 = try eg.add(mkDyn(2, 1000 + pki * 20, &.{ a, b }));
        const p1 = try eg.add(mkDyn(2, 1001 + pki * 20, &.{ b, a }));
        const p2 = try eg.add(mkDyn(2, 1002 + pki * 20, &.{ p0, p1 }));
        const p3 = try eg.add(mkDyn(2, 1003 + pki * 20, &.{ p1, p0 }));
        // Cross-alternatives + internal cycle `p0 <-> p2`, `p1 <-> p3`
        const p0_cyc = try eg.add(mkDyn(3, 1004 + pki * 20, &.{ p2, a }));
        const p1_cyc = try eg.add(mkDyn(3, 1005 + pki * 20, &.{ p3, b }));
        const p2_alt = try eg.add(mkDyn(1, 1006 + pki * 20, &.{ p0, b }));
        const p3_alt = try eg.add(mkDyn(1, 1007 + pki * 20, &.{ p1, a }));
        _ = try eg.union_(p0, p0_cyc);
        _ = try eg.union_(p1, p1_cyc);
        _ = try eg.union_(p2, p2_alt);
        _ = try eg.union_(p3, p3_alt);
        a = p2;
        b = p3;
    }

    // Final upper dual corridor
    for (0..seg_layers) |_| {
        salt += 1;
        a = try eg.add(mkDyn(1, salt, &.{a}));
        salt += 1;
        b = try eg.add(mkDyn(1, salt, &.{b}));
    }
    const root = try eg.add(mkDyn(2, 999999, &.{ a, b }));
    _ = try eg.rebuild();
    return .{ .eg = eg, .root = eg.find(root) };
}

test "G27 Pillar 1: 2-Vertex Cut (k<=2) Hybrid Decomposition — Mandatory & Optional 2x2 DP vs Brute-Force Oracle, Parallel 1T==4T & extractExactAuto" {
    const alloc = testing.allocator;

    // 1A + 1B: Optional / Coupled Dual-Stream graph with ZERO 1-vertex articulation points!
    var opt_g = try buildOptionalDualStreamGraph(alloc);
    defer opt_g.eg.deinit();

    // Regime 1: DualFuse (op 6, cost 1.0) wins because lower cyclic core (op 7, cost 10.0) is SHARED!
    //   DualFuse cost = x(1) + core0(10) + core1(10) + a_cut(1) + b_cut(1) + 4*op2(4) + op6(1) = 28.0
    //   A-only   cost = x(1) + core0(10) + core1(10) + a_cut(1) + 2*op2(2) + op4(8) = 32.0
    const costs_dual_wins = [_]f64{ 1.0, 1.0, 1.0, 50.0, 8.0, 9.0, 1.0, 10.0 };
    const cf1 = OpTableCost{ .costs = &costs_dual_wins };
    const oracle1 = try bruteForceExactCost(alloc, &opt_g.eg, &cf1, &.{opt_g.root});
    var h1 = try extract_hybrid.extractHybridTreewidthIlp(DynNode, NoAnalysis, OpTableCost, alloc, &opt_g.eg, &cf1, &.{opt_g.root}, .{});
    defer h1.deinit(alloc);

    try testing.expect(h1.is_exact);
    try testing.expectEqual(@as(usize, 0), h1.stats.active_separators);
    try testing.expect(h1.stats.two_vertex_cuts >= 1);
    try testing.expect(h1.stats.two_cut_dp_states >= 4); // evaluated optional 2x2 boundary masks!
    try testing.expectApproxEqAbs(oracle1, h1.cost, 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 28.0), h1.cost, 1e-6);

    // Regime 2: Flip costs so A-only (op 4, cost 0.5) BEATS DualFuse (op 6, cost 9.0), skipping Stream B completely!
    //   A-only   cost = x(1) + core0(10) + core1(10) + a_cut(1) + 2*op2(2) + op4(0.5) = 24.5
    //   DualFuse cost = x(1) + core0(10) + core1(10) + a_cut(1) + b_cut(1) + 4*op2(4) + op6(9.0) = 36.0
    const costs_a_wins = [_]f64{ 1.0, 1.0, 1.0, 50.0, 0.5, 9.0, 9.0, 10.0 };
    const cf2 = OpTableCost{ .costs = &costs_a_wins };
    const oracle2 = try bruteForceExactCost(alloc, &opt_g.eg, &cf2, &.{opt_g.root});
    var h2 = try extract_hybrid.extractHybridTreewidthIlp(DynNode, NoAnalysis, OpTableCost, alloc, &opt_g.eg, &cf2, &.{opt_g.root}, .{});
    defer h2.deinit(alloc);

    try testing.expect(h2.is_exact);
    try testing.expectEqual(@as(usize, 0), h2.stats.active_separators);
    try testing.expect(h2.stats.two_vertex_cuts >= 1);
    try testing.expectApproxEqAbs(oracle2, h2.cost, 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 24.5), h2.cost, 1e-6);

    // 1C: Deep Dual-Stream Pre-Norm Residual + KV-Cache (0 articulation points, 2 cyclic pockets):
    //     Verify 1T == 4T parallel determinism, global BC parity, AND `extractExactAuto` auto-dispatch!
    var deep = try buildDeepDualStreamWithPockets(alloc, 6, 2);
    defer deep.eg.deinit();
    const deep_costs = [_]f64{ 1.0, 1.5, 2.0, 6.0 };
    const cf_deep = OpTableCost{ .costs = &deep_costs };

    var res_1t = try extract_hybrid.extractHybridTreewidthIlp(DynNode, NoAnalysis, OpTableCost, alloc, &deep.eg, &cf_deep, &.{deep.root}, .{});
    defer res_1t.deinit(alloc);

    const pool = try parallel_mod.ParallelPool.init(alloc, 4);
    defer pool.deinit();
    var res_4t = try extract_hybrid.extractHybridTreewidthIlp(DynNode, NoAnalysis, OpTableCost, alloc, &deep.eg, &cf_deep, &.{deep.root}, .{ .pool = pool });
    defer res_4t.deinit(alloc);

    var bc_global = try extract_bc.extractBranchCutOptimal(DynNode, NoAnalysis, OpTableCost, alloc, &deep.eg, &cf_deep, &.{deep.root}, .{ .max_bb_nodes = 16_384 });
    defer bc_global.deinit(alloc);

    try testing.expect(res_1t.is_exact);
    try testing.expect(res_4t.is_exact);
    try testing.expect(bc_global.is_exact);
    try testing.expectEqual(@as(usize, 0), res_1t.stats.active_separators);
    try testing.expect(res_1t.stats.two_vertex_cuts >= 4);
    try testing.expect(res_1t.stats.num_regions >= 5);
    try testing.expectApproxEqAbs(bc_global.cost, res_1t.cost, 1e-6);
    try testing.expectApproxEqAbs(res_1t.cost, res_4t.cost, 1e-6);

    // Verify `extractExactAuto` automatically profiles `two_vertex_cuts > 0` and dispatches to `.hybrid`!
    var auto_res = try extract_auto.extractExactAuto(DynNode, NoAnalysis, OpTableCost, alloc, &deep.eg, &cf_deep, &.{deep.root}, .{ .pool = pool });
    defer auto_res.deinit(alloc);
    try testing.expect(auto_res.profile.two_vertex_cuts > 0);
    try testing.expectEqual(extract_auto.SolverKind.hybrid, auto_res.chosen_solver);
    try testing.expect(auto_res.is_exact);
    try testing.expectApproxEqAbs(res_1t.cost, auto_res.cost, 1e-6);
}

test "G27 Pillar 1: 2-Vertex Cut Hybrid Decomposition exhaustive OOM safety" {
    const alloc = testing.allocator;
    var opt_g = try buildOptionalDualStreamGraph(alloc);
    defer opt_g.eg.deinit();

    const costs = [_]f64{ 1.0, 1.0, 1.0, 50.0, 0.5, 9.0, 9.0, 10.0 };
    const cf = OpTableCost{ .costs = &costs };

    const Context = struct {
        eg: *const DynEG,
        cf: *const OpTableCost,
        root: Id,
        fn run(a: Allocator, ctx: @This()) !void {
            var res = try extract_hybrid.extractHybridTreewidthIlp(
                DynNode,
                NoAnalysis,
                OpTableCost,
                a,
                ctx.eg,
                ctx.cf,
                &.{ctx.root},
                .{},
            );
            defer res.deinit(a);
            try testing.expect(res.is_exact);
            try testing.expectApproxEqAbs(@as(f64, 24.5), res.cost, 1e-6);
        }
    };
    try testing.checkAllAllocationFailures(alloc, Context.run, .{Context{ .eg = &opt_g.eg, .cf = &cf, .root = opt_g.root }});
}

// ============================================================================
// Pillar 2 Tests: Unified `ScopedHybridEngine` (EGraph + Database CFG Scoping)
// ============================================================================

const ScopedLang = union(enum) {
    num: i64,
    sym: u16,
    add: [2]Id,
    mul: [2]Id,
    fast_op: [1]Id,

    pub fn children(self: *const ScopedLang) []const Id {
        return switch (self.*) {
            .num, .sym => &.{},
            .add => |*a| a[0..],
            .mul => |*m| m[0..],
            .fast_op => |*f| f[0..],
        };
    }
    pub fn childrenMut(self: *ScopedLang) []Id {
        return switch (self.*) {
            .num, .sym => &.{},
            .add => |*a| a[0..],
            .mul => |*m| m[0..],
            .fast_op => |*f| f[0..],
        };
    }
};

test "G27 Pillar 2: Unified ScopedHybridEngine synchronized CFG dominator scoping, sibling isolation & cross-boundary EGPRF02 proofs" {
    const alloc = testing.allocator;
    const Hyb = hybrid_mod.HybridEngine(ScopedLang, NoAnalysis);
    const SHyb = scoped_hybrid_mod.ScopedHybridEngine(ScopedLang, NoAnalysis);
    const PN = pattern_mod.PatternNode(ScopedLang);
    const RW = pattern_mod.Rewrite(ScopedLang, NoAnalysis);

    var eng = Hyb.init(alloc);
    defer eng.deinit();
    try eng.enableProofs();

    // Base E-Graph terms: `x`, `y`, `0`, `add(y, x)`, `fast_op(y)`
    const zero = try eng.egraph.add(.{ .num = 0 });
    const one = try eng.egraph.add(.{ .num = 1 });
    const x = try eng.egraph.add(.{ .sym = 1 });
    const y = try eng.egraph.add(.{ .sym = 2 });
    const stride = try eng.egraph.add(.{ .sym = 3 });
    const add_yx = try eng.egraph.add(.{ .add = .{ y, x } });
    const mul_yx = try eng.egraph.add(.{ .mul = .{ y, x } });
    const fast_y = try eng.egraph.add(.{ .fast_op = .{y} });
    _ = try eng.egraph.rebuild();

    // Base Relational tables: `Cost(id, cost)` with `.min` semilattice & `FastTag(id, target_id)` (eq-sort!)
    const t_cost = try eng.db.addTable(.{ .name = "Cost", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b01, .merge = .min });
    const t_fast = try eng.db.addTable(.{ .name = "FastTag", .arity = 2, .n_keys = 2, .eq_sort_mask = 0b11, .merge = .overwrite });
    const r_add = try eng.ensureRelId(add_yx);
    const r_y = try eng.ensureRelId(y);
    const r_fast = try eng.ensureRelId(fast_y);
    _ = try eng.db.insert(t_cost, &.{ r_add, 100 });
    _ = try eng.db.rebuild();

    // E-Graph rewrite: `add(?a, 0) => ?a`, `mul(?a, 1) => ?a`
    const v0: pattern_mod.Var = @enumFromInt(0);
    const lhs_add = [_]PN{ .{ .variable = v0 }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .add = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const lhs_mul = [_]PN{ .{ .variable = v0 }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .mul = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
    const rhs_a = [_]PN{.{ .variable = v0 }};
    const rw_list = [_]RW{
        RW.init("add_zero", .{ .nodes = &lhs_add }, .{ .nodes = &rhs_a }),
        RW.init("mul_one", .{ .nodes = &lhs_mul }, .{ .nodes = &rhs_a }),
    };

    // Relational rule: `FastTag(a, b) => union(a, b)` (propagates relational equivalence BACK into EGraph!)
    const fast_terms = [_]rel.QueryTerm{ .{ .variable = 0 }, .{ .variable = 1 } };
    const fast_atoms = [_]rel.Atom{.{ .table = t_fast, .terms = &fast_terms }};
    const fast_actions = [_]rel.RuleAction{.{ .union_vars = .{ 0, 1 } }};
    const rel_rules = [_]rel.RelationalRule{.{
        .name = "fast_tag_union",
        .query = .{ .atoms = &fast_atoms },
        .actions = &fast_actions,
    }};

    const base_classes = eng.egraph.classCount();
    const base_cost_rows = eng.db.getTable(t_cost).live_rows;

    var scoped = SHyb.init(alloc, &eng);
    defer scoped.deinit();

    // --- Branch 1 (`ThenBranch`): assume `x == 0`, `stride % 128 == 0`, `Cost(add_yx, 10)`, `FastTag(y, fast_y)`! ---
    const then_assumps = [_]scoped_hybrid_mod.HybridScopeAssumption{
        scoped_hybrid_mod.HybridScopeAssumption.egEq(x, zero, "branch_x_eq_0"),
        scoped_hybrid_mod.HybridScopeAssumption.egAlignment(stride, 128, 0),
        scoped_hybrid_mod.HybridScopeAssumption.egInterval(stride, 0, 8192),
        scoped_hybrid_mod.HybridScopeAssumption.dbFactForEg(t_cost, add_yx, &.{10}),
        scoped_hybrid_mod.HybridScopeAssumption.dbFact(t_fast, &.{ r_y, r_fast }),
    };
    try scoped.pushBlock(1, &then_assumps);
    try testing.expectEqual(@as(usize, 1), scoped.depth());
    try testing.expect(scoped.isAligned(stride, 64)); // 128 divides 64!
    try testing.expect(!scoped.isAligned(stride, 256));

    const st1 = try scoped.saturateBlock(&rw_list, &rel_rules, .{});
    try testing.expect(st1.egraph_applied >= 1);
    try testing.expect(st1.unions_imported >= 1);
    // Cross-boundary equivalence: `add(y, x) == y` (algebraic) AND `y == fast_op(y)` (relational -> EGraph) => `add(y, x) == fast_op(y)`!
    try testing.expectEqual(eng.egraph.find(y), eng.egraph.find(add_yx));
    try testing.expectEqual(eng.egraph.find(fast_y), eng.egraph.find(add_yx));
    // Semilattice `.min` updated Cost(add_yx) to 10!
    const cost_row_then = eng.db.getTable(t_cost).lookupKey(&.{eng.db.find(r_add)}).?;
    try testing.expectEqual(@as(u32, 10), eng.db.getTable(t_cost).getCell(cost_row_then, 1));

    // Export & zero-trust verify BOTH EGraph cross-boundary proof AND Database relational proof!
    const eg_cert = try scoped.exportBlockProofBytes(alloc, add_yx, fast_y);
    defer alloc.free(eg_cert);
    const v_eg = try proof_verifier.verifyProofBytes(alloc, eg_cert, &.{});
    try testing.expect(v_eg.steps_checked >= 1);

    const rel_cert = try scoped.exportRelProofBytes(alloc, r_y, r_fast);
    defer alloc.free(rel_cert);
    const v_rel = try proof_verifier.verifyProofBytes(alloc, rel_cert, &.{});
    try testing.expect(v_rel.steps_checked >= 1);

    // Nested child block (`ThenInner`): tighten interval `[0, 8192] ∩ [256, 4096] = [256, 4096]`!
    const inner_assumps = [_]scoped_hybrid_mod.HybridScopeAssumption{
        scoped_hybrid_mod.HybridScopeAssumption.egInterval(stride, 256, 4096),
    };
    try scoped.pushBlock(2, &inner_assumps);
    const iv = scoped.intervalOf(stride).?;
    try testing.expectEqual(@as(i64, 256), iv.lo);
    try testing.expectEqual(@as(i64, 4096), iv.hi);
    try scoped.popBlock();
    try testing.expectEqual(@as(i64, 0), scoped.intervalOf(stride).?.lo);

    // Pop `ThenBranch` -> verify 100% atomic restoration of BOTH engines!
    try scoped.popBlock();
    try testing.expectEqual(@as(usize, 0), scoped.depth());
    try testing.expect(eng.egraph.find(x) != eng.egraph.find(zero));
    try testing.expect(eng.egraph.find(add_yx) != eng.egraph.find(y));
    try testing.expect(eng.egraph.find(add_yx) != eng.egraph.find(fast_y));
    try testing.expect(!scoped.isAligned(stride, 64));
    try testing.expect(scoped.intervalOf(stride) == null);
    const cost_row_base = eng.db.getTable(t_cost).lookupKey(&.{eng.db.find(r_add)}).?;
    try testing.expectEqual(@as(u32, 100), eng.db.getTable(t_cost).getCell(cost_row_base, 1));
    try testing.expectEqual(base_classes, eng.egraph.classCount());
    try testing.expectEqual(base_cost_rows, eng.db.getTable(t_cost).live_rows);

    // --- Automated CFG Dominator-Tree DFS (`optimizeDominatorTree`): Entry -> {Then, Else} ---
    const else_assumps = [_]scoped_hybrid_mod.HybridScopeAssumption{
        scoped_hybrid_mod.HybridScopeAssumption.egEq(x, one, "branch_x_eq_1"),
    };
    const dom_blocks = [_]scoped_hybrid_mod.HybridDomBlockSpec{
        .{ .block_id = 10, .parent_idx = scoped_hybrid_mod.no_parent, .assumptions = &.{} },
        .{ .block_id = 11, .parent_idx = 0, .assumptions = &then_assumps },
        .{ .block_id = 12, .parent_idx = 0, .assumptions = &else_assumps },
    };

    const VisitCtx = struct {
        add_yx: Id,
        mul_yx: Id,
        y: Id,
        fast_y: Id,
        seen_then: bool = false,
        seen_else: bool = false,
        fn visit(ctx: *@This(), sh: *SHyb, blk_idx: usize, _: scoped_hybrid_mod.HybridBlockStats) anyerror!void {
            if (blk_idx == 1) {
                try testing.expectEqual(sh.engine.egraph.find(ctx.fast_y), sh.engine.egraph.find(ctx.add_yx));
                try testing.expect(sh.engine.egraph.find(ctx.mul_yx) != sh.engine.egraph.find(ctx.y));
                ctx.seen_then = true;
            } else if (blk_idx == 2) {
                // Sibling isolation: `x == 1` holds here, `x == 0` does NOT!
                try testing.expectEqual(sh.engine.egraph.find(ctx.y), sh.engine.egraph.find(ctx.mul_yx));
                try testing.expect(sh.engine.egraph.find(ctx.add_yx) != sh.engine.egraph.find(ctx.y));
                ctx.seen_else = true;
            }
        }
    };
    var vctx = VisitCtx{ .add_yx = add_yx, .mul_yx = mul_yx, .y = y, .fast_y = fast_y };
    const drep = try scoped.optimizeDominatorTree(&dom_blocks, &rw_list, &rel_rules, .{}, &vctx, VisitCtx.visit);
    try testing.expectEqual(@as(usize, 3), drep.blocks_visited);
    try testing.expectEqual(@as(usize, 2), drep.max_depth);
    try testing.expect(vctx.seen_then and vctx.seen_else);
    try testing.expectEqual(@as(usize, 0), scoped.depth());
    try testing.expect(eng.egraph.find(mul_yx) != eng.egraph.find(y));
}

test "G27 Pillar 2: ScopedHybridEngine exhaustive OOM safety" {
    const alloc = testing.allocator;
    const Hyb = hybrid_mod.HybridEngine(ScopedLang, NoAnalysis);
    const SHyb = scoped_hybrid_mod.ScopedHybridEngine(ScopedLang, NoAnalysis);
    const PN = pattern_mod.PatternNode(ScopedLang);
    const RW = pattern_mod.Rewrite(ScopedLang, NoAnalysis);

    const runOom = struct {
        fn go(a: Allocator) !void {
            var eng = Hyb.init(a);
            defer eng.deinit();
            try eng.enableProofs();

            const zero = try eng.egraph.add(.{ .num = 0 });
            const x = try eng.egraph.add(.{ .sym = 1 });
            const y = try eng.egraph.add(.{ .sym = 2 });
            const add_yx = try eng.egraph.add(.{ .add = .{ y, x } });
            _ = try eng.egraph.rebuild();

            const t_cost = try eng.db.addTable(.{ .name = "Cost", .arity = 2, .n_keys = 1, .merge = .min });
            const r_add = try eng.ensureRelId(add_yx);
            _ = try eng.db.insert(t_cost, &.{ r_add, 50 });

            const v0: pattern_mod.Var = @enumFromInt(0);
            const lhs = [_]PN{ .{ .variable = v0 }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .add = .{ Id.fromIndex(0), Id.fromIndex(1) } } } };
            const rhs = [_]PN{.{ .variable = v0 }};
            const rws = [_]RW{RW.init("add0", .{ .nodes = &lhs }, .{ .nodes = &rhs })};

            var sh = SHyb.init(a, &eng);
            defer sh.deinit();

            const assumps = [_]scoped_hybrid_mod.HybridScopeAssumption{
                scoped_hybrid_mod.HybridScopeAssumption.egEq(x, zero, "eq0"),
                scoped_hybrid_mod.HybridScopeAssumption.egAlignment(y, 64, 0),
                scoped_hybrid_mod.HybridScopeAssumption.dbFactForEg(t_cost, add_yx, &.{5}),
            };
            const blocks = [_]scoped_hybrid_mod.HybridDomBlockSpec{
                .{ .block_id = 1, .parent_idx = scoped_hybrid_mod.no_parent, .assumptions = &assumps },
            };
            const V = struct {
                lhs_id: Id,
                rhs_id: Id,
                al: Allocator,
                fn visit(ctx: @This(), s: *SHyb, _: usize, _: scoped_hybrid_mod.HybridBlockStats) anyerror!void {
                    const cert = try s.exportBlockProofBytes(ctx.al, ctx.lhs_id, ctx.rhs_id);
                    defer ctx.al.free(cert);
                    _ = try proof_verifier.verifyProofBytes(ctx.al, cert, &.{});
                }
            };
            _ = try sh.optimizeDominatorTree(&blocks, &rws, &.{}, .{}, V{ .lhs_id = add_yx, .rhs_id = y, .al = a }, V.visit);
            try testing.expectEqual(@as(usize, 0), sh.depth());
        }
    }.go;

    try testing.checkAllAllocationFailures(alloc, runOom, .{});
}

// ============================================================================
// Pillar 3 Tests: Zero-Alloc ReadOnlyView SIMD Range, Filter, SemiJoin, GroupBy & Overlay
// ============================================================================

test "G27 Pillar 3: Zero-Alloc ReadOnlyView SIMD scanRange, scanFilter, SemiJoin, AntiJoin, GroupBy & EGRPH04 Overlay + CLI v2.1.0" {
    const alloc = testing.allocator;

    var db = rel.Database.init(alloc);
    defer db.deinit();
    const t_sched = try db.addTable(.{ .name = "Sched", .arity = 3, .n_keys = 3, .merge = .overwrite });
    const t_allow = try db.addTable(.{ .name = "Allow", .arity = 2, .n_keys = 2, .merge = .overwrite });

    // Sorted col 0 (`op_group` in 0..19, 5 rows per group = 100 rows), unsorted col 1 (`latency`), col 2 (`regs`)
    for (0..20) |g| {
        for (0..5) |j| {
            const lat: u32 = @intCast(((g * 7 + j * 13) % 40) + 10); // range 10..49
            const regs: u32 = @intCast((j + 1) * 8); // 8, 16, 24, 32, 40
            _ = try db.insert(t_sched, &.{ @intCast(g), lat, regs });
        }
    }
    // Delete 1 row inside group 3 to test mixed alive/dead bitmask paths!
    _ = try db.deleteKeyChecked(t_sched, &.{ 3, @intCast(((3 * 7 + 2 * 13) % 40) + 10), 24 });

    // Allow table: duplicate entries for even groups 0, 2, ..., 18 (2 rows per even group => tests SemiJoin deduplication!)
    for (0..20) |g| {
        if ((g & 1) == 0) {
            _ = try db.insert(t_allow, &.{ @intCast(g), 1 });
            _ = try db.insert(t_allow, &.{ @intCast(g), 2 });
        }
    }

    // Persist with Parallel Merkle-SHA-256 EGRPH03!
    const base_bytes = try snap.saveDatabaseSnapshotParallelMerkle(alloc, &db, null);
    defer alloc.free(base_bytes);

    // Zero-allocation ReadOnlyView open (NOTE: NO allocator passed at all!)
    const ro = try ro_mod.ReadOnlyView.open(base_bytes, .{ .verify_sha256 = true });
    const tv_s = ro.table(0).?;
    const tv_a = ro.table(1).?;

    // 1. Sorted `scanRange` (col 0 in [2..5]): groups 2(5), 3(4 alive!), 4(5), 5(5) => 19 rows!
    var rc_sorted = tv_s.scanRange(0, 2, 5, true);
    var iter_cnt: u64 = 0;
    while (rc_sorted.next() != null) iter_cnt += 1;
    try testing.expectEqual(@as(u64, 19), iter_cnt);
    var rc_sorted2 = tv_s.scanRange(0, 2, 5, true);
    try testing.expectEqual(@as(u64, 19), rc_sorted2.countAll());

    // 2. Unsorted NEON SIMD `scanRange` (col 1 latency in [20..30]): compare `next()` == `countAll()` == ground truth!
    var gt_lat: u64 = 0;
    for (0..tv_s.num_rows) |r| {
        if (!tv_s.isAlive(@intCast(r))) continue;
        const lv = tv_s.getCell(1, @intCast(r)).?;
        if (lv >= 20 and lv <= 30) gt_lat += 1;
    }
    var rc_simd = tv_s.scanRange(1, 20, 30, false);
    var simd_iter: u64 = 0;
    while (rc_simd.next() != null) simd_iter += 1;
    try testing.expectEqual(gt_lat, simd_iter);
    var rc_simd2 = tv_s.scanRange(1, 20, 30, false);
    try testing.expectEqual(gt_lat, rc_simd2.countAll());

    // 3. Multi-predicate NEON SIMD `scanFilter`: col 1 in [15..35] AND col 2 >= 24!
    var gt_flt: u64 = 0;
    for (0..tv_s.num_rows) |r| {
        if (!tv_s.isAlive(@intCast(r))) continue;
        const lv = tv_s.getCell(1, @intCast(r)).?;
        const rv = tv_s.getCell(2, @intCast(r)).?;
        if (lv >= 15 and lv <= 35 and rv >= 24) gt_flt += 1;
    }
    const flts = [_]ro_mod.ColFilter{
        ro_mod.ColFilter.between(1, 15, 35),
        ro_mod.ColFilter.ge(2, 24),
    };
    var fcur = tv_s.scanFilter(&flts);
    try testing.expectEqual(gt_flt, fcur.countAll());

    // 4. `ReadOnlySemiJoin` & `ReadOnlyAntiJoin` (both sorted merge fast-path AND forced unsorted NEON path!)
    //    Even groups = 10 groups x 5 rows = 50 rows (even though `Allow` has 2 duplicate rows per even group!).
    //    Odd groups = 9*5 + 4 (group 3 had 1 deleted!) = 49 rows => 50 + 49 = 99 live rows!
    var sj_merge = ro_mod.ReadOnlySemiJoin.init(tv_s, 0, tv_a, 0);
    try testing.expectEqual(@as(u64, 50), sj_merge.countAll());
    var sj_unsorted = ro_mod.ReadOnlySemiJoin.initWithSortHints(tv_s, 0, tv_a, 0, false, false);
    try testing.expectEqual(@as(u64, 50), sj_unsorted.countAll());
    var aj_merge = ro_mod.ReadOnlyAntiJoin.init(tv_s, 0, tv_a, 0);
    try testing.expectEqual(@as(u64, 49), aj_merge.countAll());

    // 5. Hash-free sorted-key `ReadOnlyGroupByCursor` & `O(log N + K)` `groupByKeyAgg`!
    var gb = tv_s.groupBySorted(0, 2); // group by op_group, agg regs
    var num_groups: u64 = 0;
    var total_rows: u64 = 0;
    while (gb.next()) |g| {
        num_groups += 1;
        total_rows += g.count;
        if (g.key == 3) {
            try testing.expectEqual(@as(u64, 4), g.count); // 24 was deleted => {8,16,32,40} sum=96
            try testing.expectEqual(@as(u64, 96), g.sum_val);
            try testing.expectEqual(@as(u32, 8), g.min_val);
            try testing.expectEqual(@as(u32, 40), g.max_val);
        } else {
            try testing.expectEqual(@as(u64, 5), g.count); // {8,16,24,32,40} sum=120
            try testing.expectEqual(@as(u64, 120), g.sum_val);
        }
    }
    try testing.expectEqual(@as(u64, 20), num_groups);
    try testing.expectEqual(@as(u64, 99), total_rows);

    const g3 = tv_s.groupByKeyAgg(0, 2, 3).?;
    try testing.expectEqual(@as(u64, 4), g3.count);
    try testing.expectEqual(@as(u64, 96), g3.sum_val);

    // 6. Live `EGRPH04` `ReadOnlyDeltaOverlay` queries (`scanRangeCount`, `semiJoinCount`, `groupByKeyAgg`)!
    var base_marker = try snap.captureDeltaBase(alloc, &db, base_bytes);
    defer base_marker.deinit(alloc);
    _ = try db.insert(t_sched, &.{ 3, 25, 100 }); // append new row in group 3!
    _ = try db.insert(t_allow, &.{ 3, 1 }); // now group 3 is ALSO allowed!
    const delta_bytes = try snap.saveDatabaseDeltaSnapshot(alloc, &db, &base_marker, .{});
    defer alloc.free(delta_bytes);

    const ov = try ro_mod.ReadOnlyDeltaOverlay.open(base_bytes, delta_bytes, .{ .verify_sha256 = true });
    try testing.expectEqual(@as(u64, 20), ov.scanRangeCount(0, 0, 2, 5)); // 19 + 1 added in group 3!
    try testing.expectEqual(@as(u64, 55), ov.semiJoinCount(0, 0, 1, 0)); // 50 even + 5 rows in group 3!
    const g3_ov = ov.groupByKeyAgg(0, 0, 2, 3).?;
    try testing.expectEqual(@as(u64, 5), g3_ov.count);
    try testing.expectEqual(@as(u32, 100), g3_ov.max_val);
    try testing.expectEqual(@as(u64, 196), g3_ov.sum_val);

    // 7. CLI v2.1.0 DSL commands (`hybrid-scope-push/pop`, `ro-range`, `ro-semijoin`, `ro-groupby`)!
    var sess = cli_dsl.DslSession.init(alloc);
    defer sess.deinit();

    const script =
        \\(relation Cost (i64 i64))
        \\(relation Allow (i64))
        \\(Cost 1 10) (Cost 1 20) (Cost 2 30) (Cost 3 40)
        \\(Allow 1) (Allow 3)
        \\(hybrid-scope-push "b1")
        \\(Cost 9 999)
        \\(check (Cost 9 999))
        \\(hybrid-scope-pop)
        \\(save-db-merkle "mem.egrph03")
        \\(ro-range "mem.egrph03" Cost 0 1 2)
        \\(ro-semijoin "mem.egrph03" Cost 0 Allow 0)
        \\(ro-groupby "mem.egrph03" Cost 0 1)
    ;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(alloc);
    try sess.evalSource(script, &out);
    try testing.expect(std.mem.indexOf(u8, out.items, "ok hybrid-scope-pop eg_depth=0 db_depth=0") != null);
    try testing.expect(std.mem.indexOf(u8, out.items, "ok ro-range hits=3") != null);
    try testing.expect(std.mem.indexOf(u8, out.items, "ok ro-semijoin hits=3") != null);
    try testing.expect(std.mem.indexOf(u8, out.items, "ok ro-groupby groups=3 rows=4 sum=100") != null);
}

test "G27 Pillar 3: ReadOnlyView SIMD/GroupBy + CLI v2.1.0 exhaustive OOM safety" {
    const alloc = testing.allocator;
    const runOom = struct {
        fn go(a: Allocator) !void {
            var sess = cli_dsl.DslSession.init(a);
            defer sess.deinit();

            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(a);
            try sess.evalSource(
                \\(relation Cost (i64 i64))
                \\(relation Allow (i64))
                \\(Cost 1 10) (Cost 2 20)
                \\(Allow 1)
                \\(hybrid-scope-push "t")
                \\(Cost 5 50)
                \\(hybrid-scope-pop)
                \\(save-db-merkle "m.bin")
                \\(ro-range "m.bin" Cost 0 1 2)
                \\(ro-semijoin "m.bin" Cost 0 Allow 0)
                \\(ro-groupby "m.bin" Cost 0 1)
            , &out);
            try testing.expect(std.mem.indexOf(u8, out.items, "ok ro-groupby groups=2 rows=2 sum=30") != null);
        }
    }.go;

    try testing.checkAllAllocationFailures(alloc, runOom, .{});
}
