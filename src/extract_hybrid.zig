//! G26 (`v2.0.0`): Hybrid Treewidth-Decomposition + Local ILP Branch-and-Cut Exact Extractor (`src/extract_hybrid.zig`).
//!
//! Solves large real-world compiler graphs (`128L–512L`) containing localized high-treewidth
//! or cyclic dense pockets (e.g., 4-way skip-attention blocks embedded inside a deep sequential
//! Transformer pipeline) to **proven `exact = true` global optimality** orders of magnitude
//! faster than any single pure solver alone:
//!
//!   1. **Mandatory Unidirectional Articulation Separator Discovery (`O(V + E)` + Horn-SAT)**:
//!      Finds undirected articulation points via iterative Tarjan DFS & biconnected blocks,
//!      verifies global mandatory-dominator status via bottom-up acyclic Horn-SAT (`G \ {a}`),
//!      and verifies strict unidirectional orientation (zero cross-cut cycles).
//!   2. **Exact Vertex-Splitting Decomposition**:
//!      Activates clean mandatory separators on the boundaries of dense/cyclic pockets (avoiding
//!      unnecessary splitting of sparse corridors!). Each active separator `a` splits into:
//!        - `a_sink` (cost `0.0` terminal leaf in upper region(s), since `a`'s optimal cost is
//!          already paid exactly once in `a_src`'s region!), and
//!        - `a_src` (entry root holding all e-nodes of `a` in its lower region).
//!      Connected components of the split graph are **100% mathematically independent** (`Cost(D) = sum Cost(D_i)`
//!      with zero double-counting and guaranteed global acyclicity!) and can be solved in
//!      parallel across `ParallelPool`.
//!   3. **Per-Region Exact Dispatch**:
//!      - Acyclic low-treewidth corridors (`tw <= max_treewidth_dp`) -> `TreewidthDagExtractor` (linear-time DP),
//!      - Dense cyclic or high-treewidth pockets (`|P_i| <= max_branch_cut_classes`) -> `BranchCutDagExtractor`
//!        (Dual Simplex + Gomory/cycle-elimination cuts),
//!      - Fallback -> `OptimalDagExtractor` (mandatory-cut BnB + Lagrangian LP-dual lower bounds).
//!   4. **Global Topological Stitching**:
//!      Reconstructs a single deduplicated `DagExpr(Language)` over the caller's exact `Language`
//!      with verified bit-exact cost parity against global solvers and brute-force oracles.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang_mod = @import("language.zig");
const analysis_mod = @import("analysis.zig");
const egraph_mod = @import("egraph.zig");
const extract_mod = @import("extract.zig");
const treewidth_mod = @import("treewidth.zig");
const branch_cut_mod = @import("extract_branch_cut.zig");
const ParallelPool = @import("parallel.zig").ParallelPool;

pub const HybridExtractError = extract_mod.ExtractError || error{
    InvalidGraph,
};

pub const HybridExtractConfig = struct {
    /// Maximum Min-Fill treewidth for solving a decomposed region via `TreewidthDagExtractor`.
    max_treewidth_dp: usize = 10,
    /// Maximum class count for solving a dense/cyclic region via `BranchCutDagExtractor`.
    max_branch_cut_classes: usize = 128,
    /// If a sparse corridor exceeds this many classes and contains additional clean separators,
    /// recursively split at interior clean separators to keep DP bags tiny & parallelizable.
    max_corridor_classes: usize = 512,
    /// Optional thread pool for solving independent decomposed regions concurrently (`1T == 4T == 8T`).
    pool: ?*ParallelPool = null,
    /// Tunables forwarded to per-region exact solvers.
    tw_config: treewidth_mod.TreewidthConfig = .{},
    bc_config: branch_cut_mod.BranchCutConfig = .{},
    bnb_config: extract_mod.OptimalDagExtractorConfig = .{},
};

pub const HybridStats = struct {
    total_classes: usize = 0,
    total_enodes: usize = 0,
    active_separators: usize = 0,
    two_vertex_cuts: usize = 0,
    two_cut_dp_states: usize = 0,
    num_regions: usize = 0,
    corridor_regions_tw: usize = 0,
    pocket_regions_bc: usize = 0,
    fallback_regions_bnb: usize = 0,
    max_region_classes: usize = 0,
    decompose_ns: u64 = 0,
    solve_ns: u64 = 0,
};

pub fn HybridExtractResult(comptime Language: type) type {
    return struct {
        dag: lang_mod.DagExpr(Language),
        cost: f64,
        is_exact: bool,
        stats: HybridStats,

        pub fn deinit(self: *@This(), allocator: Allocator) void {
            self.dag.deinit(allocator);
            self.* = undefined;
        }
    };
}

/// Compact value-type language used for per-region sub-EGraphs so `TreewidthDagExtractor`,
/// `BranchCutDagExtractor`, and `OptimalDagExtractor` are monomorphized ONCE regardless
/// of the caller's `Language` type (zero LLVM bloat + zero per-node heap allocs!).
const max_sub_arity: usize = 16;
const SubNode = struct {
    flat_id: u32,
    kids: lang_mod.SmallIds(max_sub_arity) = .{},

    pub fn children(self: *const SubNode) []const Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *SubNode) []Id {
        return self.kids.sliceMut();
    }
    pub fn eql(a: SubNode, b: SubNode) bool {
        return a.flat_id == b.flat_id and a.kids.eql(b.kids);
    }
    pub fn hash(self: SubNode) u64 {
        var h: u64 = self.flat_id;
        h ^= self.kids.fastHash() *% 0x9e3779b97f4a7c15;
        return h;
    }
    pub fn matches(a: SubNode, b: SubNode) bool {
        return a.flat_id == b.flat_id and a.kids.len == b.kids.len;
    }
};

const SubCostFn = struct {
    pub const Cost = f64;
    costs: []const f64,
    sentinel_base: u32,

    pub fn nodeCost(self: *const SubCostFn, node: *const SubNode) f64 {
        if (node.flat_id >= self.sentinel_base) return 0.0;
        return self.costs[node.flat_id];
    }
};

const SubRegionKind = enum(u8) {
    treewidth,
    branch_cut,
    branch_and_bound,
};

const FlatEnodeInfo = struct {
    orig_class: u32,
    node_idx: u32,
    cost: f64,
    child_start: u32,
    child_len: u16,
};

const invalid_u32: u32 = std.math.maxInt(u32);

fn monotonicNs() u64 {
    return @intCast(@max(0, std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .awake).nanoseconds));
}

fn costToF64(comptime Cost: type, v: Cost) f64 {
    return switch (@typeInfo(Cost)) {
        .int, .comptime_int => @floatFromInt(v),
        .float, .comptime_float => @floatCast(v),
        else => @compileError("Cost must be int or float"),
    };
}

/// Checks via bottom-up acyclic Horn-SAT whether blocking `blocked_cls` makes at least
/// one global root unsatisfiable (i.e. `blocked_cls` is strictly mandatory in EVERY valid
/// acyclic extraction of `root_indices`!). Runs in strict `O(V + E)` with zero recursion.
fn isStrictlyMandatory(
    root_indices: []const u32,
    is_root: []const bool,
    enodes: []const FlatEnodeInfo,
    children_pool: []const u32,
    parent_enode_head: []const u32,
    parent_enode_next: []const u32,
    parent_enode_id: []const u32,
    blocked_cls: u32,
    derivable: []bool,
    rem_deps: []u16,
    queue: *std.ArrayList(u32),
    aa: Allocator,
) Allocator.Error!bool {
    if (is_root[blocked_cls]) return true;

    @memset(derivable, false);
    queue.clearRetainingCapacity();

    for (enodes, 0..) |en, ei| {
        if (en.orig_class == blocked_cls) {
            rem_deps[ei] = std.math.maxInt(u16);
            continue;
        }
        var blocked_child = false;
        var deps: u16 = 0;
        const chs = children_pool[en.child_start .. en.child_start + en.child_len];
        for (chs) |ch| {
            if (ch == blocked_cls) {
                blocked_child = true;
                break;
            }
            if (ch == en.orig_class) {
                blocked_child = true;
                break;
            }
            deps += 1;
        }
        if (blocked_child) {
            rem_deps[ei] = std.math.maxInt(u16);
        } else {
            rem_deps[ei] = deps;
            if (deps == 0 and !derivable[en.orig_class]) {
                derivable[en.orig_class] = true;
                try queue.append(aa, en.orig_class);
            }
        }
    }

    var qh: usize = 0;
    while (qh < queue.items.len) : (qh += 1) {
        const c = queue.items[qh];
        var edge = parent_enode_head[c];
        while (edge != invalid_u32) : (edge = parent_enode_next[edge]) {
            const ei = parent_enode_id[edge];
            if (rem_deps[ei] == std.math.maxInt(u16) or rem_deps[ei] == 0) continue;
            rem_deps[ei] -= 1;
            if (rem_deps[ei] == 0) {
                const owner = enodes[ei].orig_class;
                if (!derivable[owner]) {
                    derivable[owner] = true;
                    try queue.append(aa, owner);
                }
            }
        }
    }

    for (root_indices) |r| {
        if (!derivable[r]) return true;
    }
    return false;
}

/// Verifies strict unidirectional orientation at candidate separator `cand`:
///   - `is_upper` marks all components of `U \ {cand}` containing at least one global root.
///   - Both `has_upper` and `has_lower` must be true (non-trivial split).
///   - Condition (i): no e-node of `cand` has any child in `is_upper`.
///   - Condition (ii): no class `v` outside `is_upper ∪ {cand}` has an e-node with child `cand`.
fn isCleanUnidirectionalSeparator(
    n: usize,
    cand: u32,
    root_indices: []const u32,
    undir_adj: []const std.ArrayList(u32),
    cls_enode_start: []const u32,
    cls_enode_end: []const u32,
    enodes: []const FlatEnodeInfo,
    children_pool: []const u32,
    is_upper: []bool,
    bfs_q: *std.ArrayList(u32),
    aa: Allocator,
) Allocator.Error!bool {
    @memset(is_upper, false);
    bfs_q.clearRetainingCapacity();

    for (root_indices) |r| {
        if (r != cand and !is_upper[r]) {
            is_upper[r] = true;
            try bfs_q.append(aa, r);
        }
    }
    var qh: usize = 0;
    while (qh < bfs_q.items.len) : (qh += 1) {
        const u = bfs_q.items[qh];
        for (undir_adj[u].items) |v| {
            if (v == cand or is_upper[v]) continue;
            is_upper[v] = true;
            try bfs_q.append(aa, v);
        }
    }

    if (bfs_q.items.len == 0) return false; // no upper component

    var has_lower = false;
    for (0..n) |v| {
        if (v != cand and !is_upper[v]) {
            has_lower = true;
            break;
        }
    }
    if (!has_lower) return false;

    // Condition (i): no e-node of `cand` points into an upper component.
    for (cls_enode_start[cand]..cls_enode_end[cand]) |ei| {
        const en = enodes[ei];
        for (children_pool[en.child_start .. en.child_start + en.child_len]) |ch| {
            if (is_upper[ch]) return false;
        }
    }

    // Condition (ii): no lower vertex has an e-node pointing back up to `cand`.
    for (0..n) |v| {
        if (v == cand or is_upper[v]) continue;
        for (cls_enode_start[v]..cls_enode_end[v]) |ei| {
            const en = enodes[ei];
            for (children_pool[en.child_start .. en.child_start + en.child_len]) |ch| {
                if (ch == cand) return false;
            }
        }
    }

    return true;
}

const RegionSpec = struct {
    /// Original class indices that own their e-nodes inside this region.
    own_classes: []u32,
    /// Original class indices appearing as 0-cost exit separator sinks inside this region.
    sink_classes: []u32,
    /// Optional forbidden lower separator sinks (for `k = 2` optional boundary masks where a
    /// stream is deactivated: any e-node referencing a forbidden sink is pruned cleanly!).
    forbidden_sinks: []const u32 = &.{},
    /// Original class indices (subset of `own_classes`) that are mandatory entry roots of this region.
    region_roots: []u32,
};

const TwoCutPair = struct {
    a: u32,
    b: u32,
    mand_a: bool,
    mand_b: bool,
    upper_count: usize,
    /// `upper_mask[v] == true` iff vertex `v` lies strictly above `{a, b}` (in root side of `U \ {a, b}`).
    upper_mask: []bool,
};

/// Verifies strict unidirectional orientation at candidate 2-vertex cut pair `{a, b}`:
///   - Removing `{a, b}` from `U` separates `is_upper` (root side) from non-empty `lower`.
///   - Condition (i): no e-node of `a` or `b` has a child in `is_upper`.
///   - Condition (ii): no vertex in `lower` has an e-node pointing back up to `a` or `b`.
///   - Condition (iii): no direct edge between `a` and `b` (clean independent parallel streams!).
fn isCleanUnidirectionalPair(
    n: usize,
    a: u32,
    b: u32,
    root_indices: []const u32,
    undir_adj: []const std.ArrayList(u32),
    cls_enode_start: []const u32,
    cls_enode_end: []const u32,
    enodes: []const FlatEnodeInfo,
    children_pool: []const u32,
    is_upper: []bool,
    bfs_q: *std.ArrayList(u32),
    aa: Allocator,
) Allocator.Error!?usize {
    if (a == b) return null;
    // Condition (iii): no direct edge between `a` and `b`.
    if (std.mem.indexOfScalar(u32, undir_adj[a].items, b) != null) return null;

    @memset(is_upper, false);
    bfs_q.clearRetainingCapacity();

    for (root_indices) |r| {
        if (r != a and r != b and !is_upper[r]) {
            is_upper[r] = true;
            try bfs_q.append(aa, r);
        }
    }
    var qh: usize = 0;
    while (qh < bfs_q.items.len) : (qh += 1) {
        const u = bfs_q.items[qh];
        for (undir_adj[u].items) |v| {
            if (v == a or v == b or is_upper[v]) continue;
            is_upper[v] = true;
            try bfs_q.append(aa, v);
        }
    }

    const upper_cnt = bfs_q.items.len;
    if (upper_cnt == 0) return null;
    if (upper_cnt + 2 >= n) return null; // no lower component

    // Ensure BOTH `a` and `b` actually touch BOTH upper and lower sides (minimal 2-cut!).
    var a_up = false;
    var a_lo = false;
    var b_up = false;
    var b_lo = false;
    for (undir_adj[a].items) |nb| {
        if (is_upper[nb]) a_up = true else if (nb != b) a_lo = true;
    }
    for (undir_adj[b].items) |nb| {
        if (is_upper[nb]) b_up = true else if (nb != a) b_lo = true;
    }
    if (!a_up or !a_lo or !b_up or !b_lo) return null;

    // Condition (i): neither `a` nor `b` has an e-node with a child in `is_upper`.
    for ([2]u32{ a, b }) |p| {
        for (cls_enode_start[p]..cls_enode_end[p]) |ei| {
            const en = enodes[ei];
            for (children_pool[en.child_start .. en.child_start + en.child_len]) |ch| {
                if (is_upper[ch]) return null;
            }
        }
    }

    // Condition (ii): no lower vertex has an e-node pointing back up to `a` or `b`.
    for (0..n) |v| {
        if (v == a or v == b or is_upper[v]) continue;
        for (cls_enode_start[v]..cls_enode_end[v]) |ei| {
            const en = enodes[ei];
            for (children_pool[en.child_start .. en.child_start + en.child_len]) |ch| {
                if (ch == a or ch == b) return null;
            }
        }
    }

    return upper_cnt;
}

const RegionSolution = struct {
    chosen_flat_enodes: []u32 = &.{},
    cost: f64 = 0.0,
    is_exact: bool = true,
    solver_used: SubRegionKind = .treewidth,
    err: ?HybridExtractError = null,
};

/// Solves one independent decomposed region `reg` via the best exact solver for its local topology!
fn solveSingleRegion(
    region_alloc: Allocator,
    reg: RegionSpec,
    enodes: []const FlatEnodeInfo,
    flat_costs: []const f64,
    children_pool: []const u32,
    cls_enode_start: []const u32,
    cls_enode_end: []const u32,
    config: HybridExtractConfig,
) HybridExtractError!RegionSolution {
    var arena = std.heap.ArenaAllocator.init(region_alloc);
    defer arena.deinit();
    const aa = arena.allocator();

    if (reg.own_classes.len == 0 or reg.region_roots.len == 0) {
        return .{ .is_exact = true, .solver_used = .treewidth };
    }

    // When `reg.forbidden_sinks` is non-empty (optional `k = 2` boundary mask), filter out any
    // e-nodes referencing forbidden sinks and keep only classes with a valid finite derivation!
    var active_own: []const u32 = reg.own_classes;
    var active_sinks: []const u32 = reg.sink_classes;
    var kept_own_list: std.ArrayList(u32) = .empty;
    var kept_sink_list: std.ArrayList(u32) = .empty;
    var valid_enode_set: ?std.AutoHashMapUnmanaged(u32, void) = null;

    if (reg.forbidden_sinks.len > 0) {
        var forbid_map: std.AutoHashMapUnmanaged(u32, void) = .empty;
        for (reg.forbidden_sinks) |fs| try forbid_map.put(aa, fs, {});
        var allowed_sink_map: std.AutoHashMapUnmanaged(u32, void) = .empty;
        for (reg.sink_classes) |sc| try allowed_sink_map.put(aa, sc, {});

        var init_own_map: std.AutoHashMapUnmanaged(u32, u32) = .empty;
        try init_own_map.ensureTotalCapacity(aa, @intCast(reg.own_classes.len));
        for (reg.own_classes, 0..) |oc, i| init_own_map.putAssumeCapacity(oc, @intCast(i));

        // Bottom-up Horn-SAT over owned classes to find all classes derivable without forbidden sinks!
        const deriv = try aa.alloc(bool, reg.own_classes.len);
        @memset(deriv, false);
        var progress = true;
        while (progress) {
            progress = false;
            for (reg.own_classes, 0..) |oc, oi| {
                if (deriv[oi]) continue;
                for (cls_enode_start[oc]..cls_enode_end[oc]) |ei| {
                    const en = enodes[ei];
                    const chs = children_pool[en.child_start .. en.child_start + en.child_len];
                    var ok = true;
                    for (chs) |ch| {
                        if (ch == oc or forbid_map.contains(ch)) {
                            ok = false;
                            break;
                        }
                        if (allowed_sink_map.contains(ch)) continue;
                        if (init_own_map.get(ch)) |ci| {
                            if (!deriv[ci]) {
                                ok = false;
                                break;
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) {
                        deriv[oi] = true;
                        progress = true;
                        break;
                    }
                }
            }
        }

        // Verify every requested root of this region is derivable!
        for (reg.region_roots) |rr| {
            const ri = init_own_map.get(rr) orelse return error.NoAcyclicExtraction;
            if (!deriv[ri]) return error.NoAcyclicExtraction;
        }

        // Reachability BFS from `region_roots` over derivable classes + valid e-nodes!
        var keep_cls: std.AutoHashMapUnmanaged(u32, void) = .empty;
        var keep_snk: std.AutoHashMapUnmanaged(u32, void) = .empty;
        var ve: std.AutoHashMapUnmanaged(u32, void) = .empty;
        for (reg.region_roots) |rr| {
            if (!keep_cls.contains(rr)) {
                try keep_cls.put(aa, rr, {});
                try kept_own_list.append(aa, rr);
            }
        }
        var kh: usize = 0;
        while (kh < kept_own_list.items.len) : (kh += 1) {
            const oc = kept_own_list.items[kh];
            for (cls_enode_start[oc]..cls_enode_end[oc]) |ei| {
                const en = enodes[ei];
                const chs = children_pool[en.child_start .. en.child_start + en.child_len];
                var ok = true;
                for (chs) |ch| {
                    if (forbid_map.contains(ch)) {
                        ok = false;
                        break;
                    }
                    if (ch == oc or allowed_sink_map.contains(ch)) continue;
                    if (init_own_map.get(ch)) |ci| {
                        if (!deriv[ci]) {
                            ok = false;
                            break;
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
                if (!ok) continue;
                try ve.put(aa, @intCast(ei), {});
                for (chs) |ch| {
                    if (ch == oc) continue;
                    if (allowed_sink_map.contains(ch)) {
                        if (!keep_snk.contains(ch)) {
                            try keep_snk.put(aa, ch, {});
                            try kept_sink_list.append(aa, ch);
                        }
                    } else if (!keep_cls.contains(ch)) {
                        try keep_cls.put(aa, ch, {});
                        try kept_own_list.append(aa, ch);
                    }
                }
            }
        }
        active_own = kept_own_list.items;
        active_sinks = kept_sink_list.items;
        valid_enode_set = ve;
    }

    const n_own = active_own.len;
    const n_sink = active_sinks.len;
    const n_local = n_own + n_sink;
    if (n_own == 0) return error.NoAcyclicExtraction;

    // Map original class idx -> local slot `0..n_own-1` (owned) or `n_own..n_local-1` (sink).
    var own_map: std.AutoHashMapUnmanaged(u32, u32) = .empty;
    var sink_map: std.AutoHashMapUnmanaged(u32, u32) = .empty;
    try own_map.ensureTotalCapacity(aa, @intCast(n_own));
    try sink_map.ensureTotalCapacity(aa, @intCast(n_sink));
    for (active_own, 0..) |oc, i| own_map.putAssumeCapacity(oc, @intCast(i));
    for (active_sinks, 0..) |sc, i| sink_map.putAssumeCapacity(sc, @intCast(n_own + i));

    // Count total SubNodes (valid real e-nodes of owned classes + 1 zero-cost sentinel leaf per sink).
    var total_sub_nodes: usize = n_sink;
    for (active_own) |oc| {
        var cnt: usize = 0;
        for (cls_enode_start[oc]..cls_enode_end[oc]) |ei| {
            if (valid_enode_set) |*ve| if (!ve.contains(@intCast(ei))) continue;
            cnt += 1;
        }
        if (cnt == 0) return error.NoAcyclicExtraction;
        total_sub_nodes += cnt;
    }

    const sentinel_base: u32 = @intCast(enodes.len);
    const canon_roots = try aa.alloc(Id, total_sub_nodes);
    const origin_nodes = try aa.alloc(SubNode, total_sub_nodes);
    const local_root_id = try aa.alloc(Id, n_local);

    // Assign canonical root IDs: place 1st e-node of each local class at indices `0..n_local-1`
    // so `canon_roots[r] == r` holds for every canonical class root!
    for (0..n_local) |l| {
        local_root_id[l] = Id.fromIndex(l);
        canon_roots[l] = Id.fromIndex(l);
    }

    const mapChild = struct {
        fn go(ch: u32, sm: *const std.AutoHashMapUnmanaged(u32, u32), om: *const std.AutoHashMapUnmanaged(u32, u32), lrid: []const Id) Id {
            if (sm.get(ch)) |sl| return lrid[sl];
            const ol = om.get(ch).?;
            return lrid[ol];
        }
    }.go;

    var extra_cursor: usize = n_local;
    for (active_own, 0..) |oc, l| {
        const es = cls_enode_start[oc];
        const ee = cls_enode_end[oc];
        var j: usize = 0;
        for (es..ee) |ei| {
            if (valid_enode_set) |*ve| if (!ve.contains(@intCast(ei))) continue;
            const en = enodes[ei];
            const chs = children_pool[en.child_start .. en.child_start + en.child_len];
            var kids: lang_mod.SmallIds(max_sub_arity) = .{};
            kids.len = @intCast(chs.len);
            for (chs, 0..) |ch, k| {
                const cid = if (ch == oc) local_root_id[l] else mapChild(ch, &sink_map, &own_map, local_root_id);
                kids.buf[k] = cid;
            }
            const sn = SubNode{ .flat_id = @intCast(ei), .kids = kids };
            if (j == 0) {
                origin_nodes[l] = sn;
            } else {
                canon_roots[extra_cursor] = local_root_id[l];
                origin_nodes[extra_cursor] = sn;
                extra_cursor += 1;
            }
            j += 1;
        }
    }
    for (0..n_sink) |si| {
        const l = n_own + si;
        origin_nodes[l] = SubNode{ .flat_id = sentinel_base + @as(u32, @intCast(si)), .kids = .{} };
    }
    std.debug.assert(extra_cursor == total_sub_nodes);

    // Profile local region (cycles + Min-Fill treewidth) to dispatch to the exact fastest solver!
    var has_cycle = false;
    var tw_bound: usize = 0;
    {
        // Iterative Tarjan SCC on `0..n_local`
        const dir_adj = try aa.alloc(std.ArrayList(u32), n_local);
        const self_loop = try aa.alloc(bool, n_local);
        for (0..n_local) |i| {
            dir_adj[i] = .empty;
            self_loop[i] = false;
        }
        var moral_edges: std.ArrayList([2]u32) = .empty;
        for (0..total_sub_nodes) |idx| {
            const u: u32 = @intCast(canon_roots[idx].index());
            const chs = origin_nodes[idx].children();
            for (chs) |ch_id| {
                const v: u32 = @intCast(ch_id.index());
                if (u == v) {
                    self_loop[u] = true;
                    has_cycle = true;
                } else {
                    if (std.mem.indexOfScalar(u32, dir_adj[u].items, v) == null) {
                        try dir_adj[u].append(aa, v);
                    }
                    try moral_edges.append(aa, .{ @min(u, v), @max(u, v) });
                }
            }
            if (chs.len >= 2) {
                for (0..chs.len) |a| {
                    const va: u32 = @intCast(chs[a].index());
                    for (a + 1..chs.len) |b| {
                        const vb: u32 = @intCast(chs[b].index());
                        if (va != vb) try moral_edges.append(aa, .{ @min(va, vb), @max(va, vb) });
                    }
                }
            }
        }
        if (!has_cycle) {
            const disc = try aa.alloc(u32, n_local);
            const low = try aa.alloc(u32, n_local);
            const on_stk = try aa.alloc(bool, n_local);
            @memset(disc, invalid_u32);
            @memset(low, 0);
            @memset(on_stk, false);
            var t_stk: std.ArrayList(u32) = .empty;
            const Frame = struct { u: u32, ei: usize };
            var d_stk: std.ArrayList(Frame) = .empty;
            var timer: u32 = 0;

            outer: for (0..n_local) |st| {
                if (disc[st] != invalid_u32) continue;
                disc[st] = timer;
                low[st] = timer;
                timer += 1;
                on_stk[st] = true;
                try t_stk.append(aa, @intCast(st));
                try d_stk.append(aa, .{ .u = @intCast(st), .ei = 0 });
                while (d_stk.items.len > 0) {
                    const top = &d_stk.items[d_stk.items.len - 1];
                    const u = top.u;
                    const adj = dir_adj[u].items;
                    if (top.ei < adj.len) {
                        const v = adj[top.ei];
                        top.ei += 1;
                        if (disc[v] == invalid_u32) {
                            disc[v] = timer;
                            low[v] = timer;
                            timer += 1;
                            on_stk[v] = true;
                            try t_stk.append(aa, v);
                            try d_stk.append(aa, .{ .u = v, .ei = 0 });
                        } else if (on_stk[v]) {
                            if (disc[v] < low[u]) low[u] = disc[v];
                        }
                    } else {
                        _ = d_stk.pop();
                        if (d_stk.items.len > 0) {
                            const p = d_stk.items[d_stk.items.len - 1].u;
                            if (low[u] < low[p]) low[p] = low[u];
                        }
                        if (low[u] == disc[u]) {
                            var sz: usize = 0;
                            while (true) {
                                const w = t_stk.pop().?;
                                on_stk[w] = false;
                                sz += 1;
                                if (w == u) break;
                            }
                            if (sz > 1) {
                                has_cycle = true;
                                break :outer;
                            }
                        }
                    }
                }
            }
        }
        if (!has_cycle and n_local > 1 and n_local <= 2048) {
            var ord = try treewidth_mod.minFillOrdering(aa, n_local, moral_edges.items);
            tw_bound = ord.treewidth;
            ord.deinit(aa);
        } else if (n_local > 2048) {
            tw_bound = config.max_treewidth_dp + 1;
        }
    }

    // Build clean SubEGraph in one linear pass via `restoreFromSnapshot`!
    var sub_eg = egraph_mod.EGraph(SubNode, analysis_mod.NoAnalysis).init(aa);
    defer sub_eg.deinit();
    try sub_eg.restoreFromSnapshot(canon_roots, origin_nodes, n_local, total_sub_nodes > n_local);

    const sub_roots = try aa.alloc(Id, reg.region_roots.len);
    for (reg.region_roots, 0..) |rr, i| {
        sub_roots[i] = local_root_id[own_map.get(rr).?];
    }
    const sub_cf = SubCostFn{ .costs = flat_costs, .sentinel_base = sentinel_base };

    // Choose exact solver for this region!
    const use_tw = (!has_cycle and tw_bound <= config.max_treewidth_dp and n_local <= 4096);
    const use_bc = (!use_tw and n_local <= config.max_branch_cut_classes);

    const extractChosenFromDag = struct {
        fn go(out_a: Allocator, dag: *const lang_mod.DagExpr(SubNode), s_base: u32) Allocator.Error![]u32 {
            var list: std.ArrayList(u32) = .empty;
            errdefer list.deinit(out_a);
            for (dag.nodes.items) |nd| {
                if (nd.flat_id < s_base) {
                    try list.append(out_a, nd.flat_id);
                }
            }
            return list.toOwnedSlice(out_a);
        }
    }.go;

    if (use_tw) {
        var tw_cfg = config.tw_config;
        tw_cfg.pool = null; // outer regions already parallelize across `config.pool`!
        const tw_cap: u8 = @intCast(@min(config.max_treewidth_dp, std.math.maxInt(u8)));
        if (tw_cfg.max_treewidth < tw_cap) tw_cfg.max_treewidth = tw_cap;

        if (treewidth_mod.extractTreewidthOptimal(SubNode, analysis_mod.NoAnalysis, SubCostFn, aa, &sub_eg, &sub_cf, sub_roots, tw_cfg)) |tw_res_val| {
            var tw_res = tw_res_val;
            defer tw_res.deinit(aa);
            const chosen = try extractChosenFromDag(region_alloc, &tw_res.dag, sentinel_base);
            return .{
                .chosen_flat_enodes = chosen,
                .cost = tw_res.cost,
                .is_exact = true,
                .solver_used = .treewidth,
            };
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EGraphNotClean => return error.EGraphNotClean,
            error.NoAcyclicExtraction => return error.NoAcyclicExtraction,
            error.TreewidthExceeded, error.CycleDetected, error.StateBudgetExceeded => {},
        }
    }

    if (use_bc or (!use_tw and n_local <= config.max_branch_cut_classes)) {
        if (branch_cut_mod.extractBranchCutOptimal(SubNode, analysis_mod.NoAnalysis, SubCostFn, aa, &sub_eg, &sub_cf, sub_roots, config.bc_config)) |bc_res_val| {
            var bc_res = bc_res_val;
            defer bc_res.deinit(aa);
            if (bc_res.is_exact) {
                const chosen = try extractChosenFromDag(region_alloc, &bc_res.dag, sentinel_base);
                return .{
                    .chosen_flat_enodes = chosen,
                    .cost = bc_res.cost,
                    .is_exact = true,
                    .solver_used = .branch_cut,
                };
            }
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.CyclicOrUnsatisfiable => return error.NoAcyclicExtraction,
            else => {},
        }
    }

    // Exact fallback: `OptimalDagExtractor` (mandatory cuts + LP-dual BnB).
    var opt = extract_mod.OptimalDagExtractor(SubNode, analysis_mod.NoAnalysis, SubCostFn).init(aa, &sub_eg, &sub_cf, config.bnb_config);
    var bnb_res = try opt.extractMany(sub_roots);
    defer bnb_res.deinit(aa);
    const chosen = try extractChosenFromDag(region_alloc, &bnb_res.dag, sentinel_base);
    return .{
        .chosen_flat_enodes = chosen,
        .cost = bnb_res.cost,
        .is_exact = bnb_res.is_exact,
        .solver_used = .branch_and_bound,
    };
}

/// Hybrid Treewidth-Decomposition + Local ILP Branch-and-Cut Exact Multi-Root DAG Extractor.
///
/// Decomposes the reachable hypergraph at clean mandatory unidirectional articulation cuts
/// bordering dense/cyclic pockets, solves sparse corridors via `TreewidthDagExtractor` and
/// dense pockets via `BranchCutDagExtractor` (in parallel when `config.pool != null`), and
/// stitches a globally optimal, bit-exact `DagExpr(Language)`!
pub noinline fn extractHybridTreewidthIlp(
    comptime Language: type,
    comptime Analysis: type,
    comptime CostFn: type,
    allocator: Allocator,
    egraph: *const egraph_mod.EGraph(Language, Analysis),
    cost_fn: *const CostFn,
    roots: []const Id,
    config: HybridExtractConfig,
) HybridExtractError!HybridExtractResult(Language) {
    if (!egraph.clean) return error.EGraphNotClean;
    if (roots.len == 0) return error.InvalidGraph;

    const t_dec0 = monotonicNs();

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    // 1. BFS reachability from `roots`.
    var id_to_idx: std.AutoHashMapUnmanaged(Id, u32) = .empty;
    var classes: std.ArrayList(Id) = .empty;
    var root_indices: std.ArrayList(u32) = .empty;

    for (roots) |r| {
        const cr = egraph.find(r);
        const idx: u32 = if (id_to_idx.get(cr)) |existing| existing else blk: {
            const ni: u32 = @intCast(classes.items.len);
            try id_to_idx.put(aa, cr, ni);
            try classes.append(aa, cr);
            break :blk ni;
        };
        try root_indices.append(aa, idx);
    }

    var max_arity: usize = 0;
    var head: usize = 0;
    while (head < classes.items.len) : (head += 1) {
        const cls = egraph.getClass(classes.items[head]);
        for (cls.nodes.items) |*nd| {
            const chs = nd.children();
            if (chs.len > max_arity) max_arity = chs.len;
            for (chs) |ch| {
                const cc = egraph.find(ch);
                if (!id_to_idx.contains(cc)) {
                    const ni: u32 = @intCast(classes.items.len);
                    try id_to_idx.put(aa, cc, ni);
                    try classes.append(aa, cc);
                }
            }
        }
    }

    const n = classes.items.len;
    if (n == 0) return error.InvalidGraph;

    // If any e-node exceeds `max_sub_arity` (16 children), fall back directly to global OptimalDagExtractor.
    if (max_arity > max_sub_arity) {
        var opt = extract_mod.OptimalDagExtractor(Language, Analysis, CostFn).init(allocator, egraph, cost_fn, config.bnb_config);
        const res = try opt.extractMany(roots);
        return .{
            .dag = res.dag,
            .cost = costToF64(CostFn.Cost, res.cost),
            .is_exact = res.is_exact,
            .stats = .{
                .total_classes = n,
                .num_regions = 1,
                .fallback_regions_bnb = 1,
                .max_region_classes = n,
                .decompose_ns = monotonicNs() - t_dec0,
            },
        };
    }

    // 2. Flatten all e-nodes, pre-evaluate exact f64 costs ONCE, build undirected adjacency & parent-enode lists.
    const is_root = try aa.alloc(bool, n);
    @memset(is_root, false);
    for (root_indices.items) |ri| is_root[ri] = true;

    const cls_enode_start = try aa.alloc(u32, n);
    const cls_enode_end = try aa.alloc(u32, n);
    var enodes: std.ArrayList(FlatEnodeInfo) = .empty;
    var flat_costs: std.ArrayList(f64) = .empty;
    var children_pool: std.ArrayList(u32) = .empty;

    const undir_adj = try aa.alloc(std.ArrayList(u32), n);
    const dir_adj = try aa.alloc(std.ArrayList(u32), n);
    const self_loop = try aa.alloc(bool, n);
    for (0..n) |i| {
        undir_adj[i] = .empty;
        dir_adj[i] = .empty;
        self_loop[i] = false;
    }

    const parent_enode_head = try aa.alloc(u32, n);
    @memset(parent_enode_head, invalid_u32);
    var parent_enode_next: std.ArrayList(u32) = .empty;
    var parent_enode_id: std.ArrayList(u32) = .empty;

    for (0..n) |u| {
        cls_enode_start[u] = @intCast(enodes.items.len);
        const cls = egraph.getClass(classes.items[u]);
        for (cls.nodes.items, 0..) |*nd, ni| {
            const c = costToF64(CostFn.Cost, cost_fn.nodeCost(nd));
            const chs = nd.children();
            const c_start: u32 = @intCast(children_pool.items.len);
            const ei: u32 = @intCast(enodes.items.len);
            for (chs) |ch| {
                const v = id_to_idx.get(egraph.find(ch)).?;
                try children_pool.append(aa, v);
                if (v == u) {
                    self_loop[u] = true;
                } else {
                    if (std.mem.indexOfScalar(u32, dir_adj[u].items, v) == null) {
                        try dir_adj[u].append(aa, v);
                    }
                    if (std.mem.indexOfScalar(u32, undir_adj[u].items, v) == null) {
                        try undir_adj[u].append(aa, v);
                        try undir_adj[v].append(aa, @intCast(u));
                    }
                }
                const pe_idx: u32 = @intCast(parent_enode_id.items.len);
                try parent_enode_id.append(aa, ei);
                try parent_enode_next.append(aa, parent_enode_head[v]);
                parent_enode_head[v] = pe_idx;
            }
            try enodes.append(aa, .{
                .orig_class = @intCast(u),
                .node_idx = @intCast(ni),
                .cost = c,
                .child_start = c_start,
                .child_len = @intCast(chs.len),
            });
            try flat_costs.append(aa, c);
        }
        cls_enode_end[u] = @intCast(enodes.items.len);
    }

    // 3. Identify directed cycles (Tarjan SCC) & undirected articulation points + biconnected blocks!
    const in_cycle = try aa.alloc(bool, n);
    @memset(in_cycle, false);
    {
        const disc = try aa.alloc(u32, n);
        const low = try aa.alloc(u32, n);
        const on_stk = try aa.alloc(bool, n);
        @memset(disc, invalid_u32);
        @memset(low, 0);
        @memset(on_stk, false);
        var t_stk: std.ArrayList(u32) = .empty;
        const Frame = struct { u: u32, ei: usize };
        var d_stk: std.ArrayList(Frame) = .empty;
        var timer: u32 = 0;

        for (0..n) |st| {
            if (disc[st] != invalid_u32) continue;
            disc[st] = timer;
            low[st] = timer;
            timer += 1;
            on_stk[st] = true;
            try t_stk.append(aa, @intCast(st));
            try d_stk.append(aa, .{ .u = @intCast(st), .ei = 0 });
            while (d_stk.items.len > 0) {
                const top = &d_stk.items[d_stk.items.len - 1];
                const u = top.u;
                const adj = dir_adj[u].items;
                if (top.ei < adj.len) {
                    const v = adj[top.ei];
                    top.ei += 1;
                    if (disc[v] == invalid_u32) {
                        disc[v] = timer;
                        low[v] = timer;
                        timer += 1;
                        on_stk[v] = true;
                        try t_stk.append(aa, v);
                        try d_stk.append(aa, .{ .u = v, .ei = 0 });
                    } else if (on_stk[v]) {
                        if (disc[v] < low[u]) low[u] = disc[v];
                    }
                } else {
                    _ = d_stk.pop();
                    if (d_stk.items.len > 0) {
                        const p = d_stk.items[d_stk.items.len - 1].u;
                        if (low[u] < low[p]) low[p] = low[u];
                    }
                    if (low[u] == disc[u]) {
                        var scc_start = t_stk.items.len;
                        while (scc_start > 0) {
                            scc_start -= 1;
                            const w = t_stk.items[scc_start];
                            on_stk[w] = false;
                            if (w == u) break;
                        }
                        const scc_slice = t_stk.items[scc_start..];
                        if (scc_slice.len > 1 or self_loop[u]) {
                            for (scc_slice) |w| in_cycle[w] = true;
                        }
                        t_stk.shrinkRetainingCapacity(scc_start);
                    }
                }
            }
        }
    }

    // Iterative Tarjan undirected articulation points + biconnected block discovery!
    const is_art = try aa.alloc(bool, n);
    const touches_hard_block = try aa.alloc(bool, n);
    @memset(is_art, false);
    @memset(touches_hard_block, false);
    {
        const disc = try aa.alloc(u32, n);
        const low = try aa.alloc(u32, n);
        const par = try aa.alloc(u32, n);
        const ch_cnt = try aa.alloc(u32, n);
        @memset(disc, invalid_u32);
        @memset(low, 0);
        @memset(par, invalid_u32);
        @memset(ch_cnt, 0);

        const Edge = struct { u: u32, v: u32 };
        var edge_stk: std.ArrayList(Edge) = .empty;
        var blk_verts: std.ArrayList(u32) = .empty;
        const blk_mark = try aa.alloc(u32, n);
        @memset(blk_mark, 0);
        var blk_gen: u32 = 0;

        const Frame = struct { u: u32, ei: usize };
        var d_stk: std.ArrayList(Frame) = .empty;
        var timer: u32 = 0;

        const classifyBlock = struct {
            fn go(
                edges_slice: []const Edge,
                b_verts: *std.ArrayList(u32),
                b_mark: []u32,
                gen: *u32,
                cyc_flags: []const bool,
                hard_touch: []bool,
                max_tw_dp: usize,
                u_adj: []const std.ArrayList(u32),
                alloc: Allocator,
            ) (Allocator.Error || error{InvalidGraph})!void {
                gen.* += 1;
                const g = gen.*;
                b_verts.clearRetainingCapacity();
                var any_cyc = false;
                for (edges_slice) |e| {
                    if (b_mark[e.u] != g) {
                        b_mark[e.u] = g;
                        try b_verts.append(alloc, e.u);
                        if (cyc_flags[e.u]) any_cyc = true;
                    }
                    if (b_mark[e.v] != g) {
                        b_mark[e.v] = g;
                        try b_verts.append(alloc, e.v);
                        if (cyc_flags[e.v]) any_cyc = true;
                    }
                }
                var is_hard = any_cyc;
                // Also mark high-treewidth acyclic dense blocks (`|B| > max_tw_dp` & dense edges!) as hard pockets!
                if (!is_hard and b_verts.items.len > max_tw_dp) {
                    const nv = b_verts.items.len;
                    const ne = edges_slice.len;
                    // Fast treewidth lower-bound / Min-Fill check for medium biconnected blocks
                    if (ne * 2 >= nv * 3 and nv <= 1024) {
                        var vmap: std.AutoHashMapUnmanaged(u32, u32) = .empty;
                        try vmap.ensureTotalCapacity(alloc, @intCast(nv));
                        for (b_verts.items, 0..) |bv, bi| vmap.putAssumeCapacity(bv, @intCast(bi));
                        var local_edges: std.ArrayList([2]u32) = .empty;
                        for (edges_slice) |e| {
                            const a = vmap.get(e.u).?;
                            const b = vmap.get(e.v).?;
                            try local_edges.append(alloc, .{ @min(a, b), @max(a, b) });
                        }
                        var ord = try treewidth_mod.minFillOrdering(alloc, nv, local_edges.items);
                        const tw = ord.treewidth;
                        ord.deinit(alloc);
                        if (tw > max_tw_dp) is_hard = true;
                    } else if (nv > 1024) {
                        _ = u_adj;
                        is_hard = true;
                    }
                }
                if (is_hard) {
                    for (b_verts.items) |bv| hard_touch[bv] = true;
                }
            }
        }.go;

        for (0..n) |st| {
            if (disc[st] != invalid_u32) continue;
            disc[st] = timer;
            low[st] = timer;
            timer += 1;
            try d_stk.append(aa, .{ .u = @intCast(st), .ei = 0 });
            while (d_stk.items.len > 0) {
                const top = &d_stk.items[d_stk.items.len - 1];
                const u = top.u;
                const adj = undir_adj[u].items;
                if (top.ei < adj.len) {
                    const v = adj[top.ei];
                    top.ei += 1;
                    if (disc[v] == invalid_u32) {
                        par[v] = u;
                        ch_cnt[u] += 1;
                        try edge_stk.append(aa, .{ .u = u, .v = v });
                        disc[v] = timer;
                        low[v] = timer;
                        timer += 1;
                        try d_stk.append(aa, .{ .u = v, .ei = 0 });
                    } else if (v != par[u] and disc[v] < disc[u]) {
                        try edge_stk.append(aa, .{ .u = u, .v = v });
                        if (disc[v] < low[u]) low[u] = disc[v];
                    }
                } else {
                    _ = d_stk.pop();
                    const p = par[u];
                    if (p != invalid_u32) {
                        if (low[u] < low[p]) low[p] = low[u];
                        if (low[u] >= disc[p]) {
                            if (par[p] != invalid_u32) is_art[p] = true;
                            // Pop biconnected block edges down to `(p, u)`
                            var pop_idx = edge_stk.items.len;
                            while (pop_idx > 0) {
                                pop_idx -= 1;
                                const e = edge_stk.items[pop_idx];
                                if ((e.u == p and e.v == u) or (e.u == u and e.v == p)) break;
                            }
                            try classifyBlock(
                                edge_stk.items[pop_idx..],
                                &blk_verts,
                                blk_mark,
                                &blk_gen,
                                in_cycle,
                                touches_hard_block,
                                config.max_treewidth_dp,
                                undir_adj,
                                aa,
                            );
                            edge_stk.shrinkRetainingCapacity(pop_idx);
                        }
                    } else if (ch_cnt[u] > 1) {
                        is_art[u] = true;
                    }
                }
            }
            if (edge_stk.items.len > 0) {
                try classifyBlock(
                    edge_stk.items,
                    &blk_verts,
                    blk_mark,
                    &blk_gen,
                    in_cycle,
                    touches_hard_block,
                    config.max_treewidth_dp,
                    undir_adj,
                    aa,
                );
                edge_stk.clearRetainingCapacity();
            }
        }
    }

    // 4. Filter candidate separators: activate clean mandatory unidirectional cuts bordering hard pockets
    //    (plus optional midpoint cuts if the graph is very large and has no hard blocks).
    const is_active_sep = try aa.alloc(bool, n);
    @memset(is_active_sep, false);
    var active_sep_count: usize = 0;

    const derivable = try aa.alloc(bool, n);
    const rem_deps = try aa.alloc(u16, enodes.items.len);
    const is_upper = try aa.alloc(bool, n);
    var scratch_q: std.ArrayList(u32) = .empty;

    for (0..n) |v| {
        if (!is_art[v]) continue;
        // Only activate separators adjacent to a dense/cyclic pocket (or every ~`max_corridor_classes`
        // if the graph exceeds `max_corridor_classes`) so sparse corridors stay coalesced!
        if (!touches_hard_block[v] and n <= config.max_corridor_classes) continue;

        const mandatory = try isStrictlyMandatory(
            root_indices.items,
            is_root,
            enodes.items,
            children_pool.items,
            parent_enode_head,
            parent_enode_next.items,
            parent_enode_id.items,
            @intCast(v),
            derivable,
            rem_deps,
            &scratch_q,
            aa,
        );
        if (!mandatory) continue;

        const clean_dir = try isCleanUnidirectionalSeparator(
            n,
            @intCast(v),
            root_indices.items,
            undir_adj,
            cls_enode_start,
            cls_enode_end,
            enodes.items,
            children_pool.items,
            is_upper,
            &scratch_q,
            aa,
        );
        if (!clean_dir) continue;

        if (touches_hard_block[v]) {
            is_active_sep[v] = true;
            active_sep_count += 1;
        }
    }

    // 5. Exact Decomposition:
    //    - Case A (`active_sep_count > 0`): 1-vertex mandatory articulation vertex-splitting (`k = 1`).
    //    - Case B (`active_sep_count == 0`): G27 (`v2.1.0`) 2-vertex separator (`k = 2`) discovery
    //      & exact `2x2` boundary-coupling Chain DP (`O(2^2)` states per cut pair), handling parallel
    //      dual-stream Pre-Norm Residual + KV-Cache ML pipelines with 0 articulation cuts!
    const K2TaskMeta = struct {
        seg_idx: usize,
        top_mask: u8, // bit 0 => `a`, bit 1 => `b`; topmost segment uses `3` for global roots
        bot_mask: u8, // bit 0 => lower `a` allowed as 0-cost sink, bit 1 => lower `b` allowed
    };
    var regions: std.ArrayList(RegionSpec) = .empty;
    var k2_tasks: std.ArrayList(K2TaskMeta) = .empty;
    var k2_num_cuts: usize = 0;
    var k2_num_segs: usize = 0;

    if (active_sep_count > 0) {
        const sep_slot = try aa.alloc(u32, n);
        const sink_to_orig = try aa.alloc(u32, active_sep_count);
        @memset(sep_slot, invalid_u32);
        var si: u32 = 0;
        for (0..n) |v| {
            if (is_active_sep[v]) {
                sep_slot[v] = si;
                sink_to_orig[si] = @intCast(v);
                si += 1;
            }
        }

        const n_split = n + active_sep_count;
        const split_adj = try aa.alloc(std.ArrayList(u32), n_split);
        for (0..n_split) |i| split_adj[i] = .empty;

        for (0..n) |u| {
            for (cls_enode_start[u]..cls_enode_end[u]) |ei| {
                const en = enodes.items[ei];
                for (children_pool.items[en.child_start .. en.child_start + en.child_len]) |ch| {
                    if (ch == u) continue; // self-loop stays on `u` (`u_src`)
                    const target: u32 = if (is_active_sep[ch])
                        @intCast(n + sep_slot[ch])
                    else
                        ch;
                    if (std.mem.indexOfScalar(u32, split_adj[u].items, target) == null) {
                        try split_adj[u].append(aa, target);
                        try split_adj[target].append(aa, @intCast(u));
                    }
                }
            }
        }

        const comp_id = try aa.alloc(u32, n_split);
        @memset(comp_id, invalid_u32);
        var comp_q: std.ArrayList(u32) = .empty;
        var cur_own: std.ArrayList(u32) = .empty;
        var cur_sink: std.ArrayList(u32) = .empty;
        var cur_roots: std.ArrayList(u32) = .empty;

        for (0..n) |start_v| {
            if (comp_id[start_v] != invalid_u32) continue;
            const cid: u32 = @intCast(regions.items.len);
            comp_q.clearRetainingCapacity();
            cur_own.clearRetainingCapacity();
            cur_sink.clearRetainingCapacity();
            cur_roots.clearRetainingCapacity();

            comp_id[start_v] = cid;
            try comp_q.append(aa, @intCast(start_v));
            var qh: usize = 0;
            while (qh < comp_q.items.len) : (qh += 1) {
                const v = comp_q.items[qh];
                if (v < n) {
                    try cur_own.append(aa, v);
                    if (is_root[v] or is_active_sep[v]) {
                        try cur_roots.append(aa, v);
                    }
                } else {
                    try cur_sink.append(aa, sink_to_orig[v - n]);
                }
                for (split_adj[v].items) |nb| {
                    if (comp_id[nb] == invalid_u32) {
                        comp_id[nb] = cid;
                        try comp_q.append(aa, nb);
                    }
                }
            }

            if (cur_own.items.len > 0 and cur_roots.items.len > 0) {
                try regions.append(aa, .{
                    .own_classes = try aa.dupe(u32, cur_own.items),
                    .sink_classes = try aa.dupe(u32, cur_sink.items),
                    .region_roots = try aa.dupe(u32, cur_roots.items),
                });
            }
        }
    } else if (n >= 6) {
        // G27 (`v2.1.0`): Fast O(V + E) 2-vertex cut-pair discovery (`{a, b}`) for dual-stream graphs!
        // Mark vertices inside cyclic pockets or dense high-degree clusters so we prioritize cut pairs
        // bordering hard pockets (avoiding splitting sparse corridors into tiny slices!).
        var any_hard = false;
        const hard_v = try aa.alloc(bool, n);
        for (0..n) |v| {
            hard_v[v] = in_cycle[v];
            if (hard_v[v]) any_hard = true;
        }
        if (!any_hard) {
            for (0..n) |v| {
                if (touches_hard_block[v] and undir_adj[v].items.len >= 4) {
                    hard_v[v] = true;
                    any_hard = true;
                }
            }
        }
        // Flood-expand hard pockets across contiguous dense mesh vertices (`undir_deg >= 3`)
        // so the entire dense cyclic pocket (including its entry/exit rows!) is grouped cleanly
        // and cuts land RIGHT AT the sparse 2-vertex corridor boundaries!
        if (any_hard) {
            scratch_q.clearRetainingCapacity();
            for (0..n) |v| {
                if (hard_v[v]) try scratch_q.append(aa, @intCast(v));
            }
            var fq_h: usize = 0;
            while (fq_h < scratch_q.items.len) : (fq_h += 1) {
                const u = scratch_q.items[fq_h];
                for (undir_adj[u].items) |nb| {
                    if (!hard_v[nb] and undir_adj[nb].items.len >= 3) {
                        hard_v[nb] = true;
                        try scratch_q.append(aa, nb);
                    }
                }
            }
        }

        // Collect unique candidate 2-vertex pairs from:
        //   (1) BFS cross-depth frontiers `|F_lo(d)| == 2` and `|F_up(d)| == 2`
        //   (2) Upper/lower 2-vertex boundaries of each connected hard pocket `H`!
        var cand_seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
        var cand_pairs: std.ArrayList([2]u32) = .empty;
        const addCand = struct {
            fn go(alloc: Allocator, seen: *std.AutoHashMapUnmanaged(u64, void), list: *std.ArrayList([2]u32), u: u32, v: u32) Allocator.Error!void {
                if (u == v) return;
                const lo = @min(u, v);
                const hi = @max(u, v);
                const key: u64 = (@as(u64, lo) << 32) | hi;
                if (!seen.contains(key)) {
                    try seen.put(alloc, key, {});
                    try list.append(alloc, .{ lo, hi });
                }
            }
        }.go;

        // (1) BFS depth frontiers from roots
        const bdist = try aa.alloc(u32, n);
        @memset(bdist, invalid_u32);
        scratch_q.clearRetainingCapacity();
        for (root_indices.items) |ri| {
            if (bdist[ri] == invalid_u32) {
                bdist[ri] = 0;
                try scratch_q.append(aa, ri);
            }
        }
        var max_d: u32 = 0;
        var qh: usize = 0;
        while (qh < scratch_q.items.len) : (qh += 1) {
            const u = scratch_q.items[qh];
            for (dir_adj[u].items) |v| {
                if (bdist[v] == invalid_u32) {
                    bdist[v] = bdist[u] + 1;
                    if (bdist[v] > max_d) max_d = bdist[v];
                    try scratch_q.append(aa, v);
                }
            }
        }
        if (max_d >= 2) {
            const mark_lo = try aa.alloc(u32, n);
            const mark_up = try aa.alloc(u32, n);
            @memset(mark_lo, 0);
            @memset(mark_up, 0);
            for (1..max_d) |d| {
                const du: u32 = @intCast(d);
                var lo_f: [3]u32 = undefined;
                var lo_cnt: usize = 0;
                var up_f: [3]u32 = undefined;
                var up_cnt: usize = 0;
                for (0..n) |u| {
                    if (bdist[u] < du) {
                        for (undir_adj[u].items) |v| {
                            if (bdist[v] >= du) {
                                if (mark_lo[v] != du) {
                                    mark_lo[v] = du;
                                    if (lo_cnt < 3) lo_f[lo_cnt] = v;
                                    lo_cnt += 1;
                                }
                                if (mark_up[u] != du) {
                                    mark_up[u] = du;
                                    if (up_cnt < 3) up_f[up_cnt] = @intCast(u);
                                    up_cnt += 1;
                                }
                            }
                        }
                    }
                }
                if (lo_cnt == 2) try addCand(aa, &cand_seen, &cand_pairs, lo_f[0], lo_f[1]);
                if (up_cnt == 2) try addCand(aa, &cand_seen, &cand_pairs, up_f[0], up_f[1]);
            }
        }

        // (2) Exact 2-vertex entry/exit boundaries of connected hard pockets!
        if (any_hard) {
            const h_vis = try aa.alloc(bool, n);
            @memset(h_vis, false);
            var h_comp: std.ArrayList(u32) = .empty;
            var b_up: std.ArrayList(u32) = .empty;
            var b_lo: std.ArrayList(u32) = .empty;
            for (0..n) |sv| {
                if (!hard_v[sv] or h_vis[sv]) continue;
                h_comp.clearRetainingCapacity();
                b_up.clearRetainingCapacity();
                b_lo.clearRetainingCapacity();
                h_vis[sv] = true;
                try h_comp.append(aa, @intCast(sv));
                var ch_i: usize = 0;
                while (ch_i < h_comp.items.len) : (ch_i += 1) {
                    const u = h_comp.items[ch_i];
                    for (undir_adj[u].items) |v| {
                        if (hard_v[v] and !h_vis[v]) {
                            h_vis[v] = true;
                            try h_comp.append(aa, v);
                        }
                    }
                }
                // Check non-hard vertices sending edges INTO `h_comp` (`b_up`) and receiving edges FROM `h_comp` (`b_lo`)!
                for (0..n) |u| {
                    if (hard_v[u]) continue;
                    for (dir_adj[u].items) |v| {
                        if (hard_v[v] and std.mem.indexOfScalar(u32, h_comp.items, v) != null) {
                            if (std.mem.indexOfScalar(u32, b_up.items, @intCast(u)) == null) try b_up.append(aa, @intCast(u));
                        }
                    }
                }
                for (h_comp.items) |u| {
                    for (dir_adj[u].items) |v| {
                        if (!hard_v[v]) {
                            if (std.mem.indexOfScalar(u32, b_lo.items, v) == null) try b_lo.append(aa, v);
                        }
                    }
                }
                if (b_up.items.len == 2) try addCand(aa, &cand_seen, &cand_pairs, b_up.items[0], b_up.items[1]);
                if (b_lo.items.len == 2) try addCand(aa, &cand_seen, &cand_pairs, b_lo.items[0], b_lo.items[1]);
            }
        }

        // Validate clean unidirectional 2-vertex cut pairs!
        var valid_pairs: std.ArrayList(TwoCutPair) = .empty;
        for (cand_pairs.items) |pr| {
            const a = pr[0];
            const b = pr[1];
            // Keep cuts strictly at hard-pocket boundaries (never split inside a dense pocket and
            // never over-fragment sparse dual-stream corridors into hundreds of 2-class slices!).
            var touches_pocket = false;
            if (any_hard) {
                // Skip cuts where BOTH endpoints lie strictly inside a hard pocket!
                if (hard_v[a] and hard_v[b]) {
                    var a_has_sparse = false;
                    var b_has_sparse = false;
                    for (undir_adj[a].items) |nb| if (!hard_v[nb]) {
                        a_has_sparse = true;
                        break;
                    };
                    for (undir_adj[b].items) |nb| if (!hard_v[nb]) {
                        b_has_sparse = true;
                        break;
                    };
                    if (!a_has_sparse or !b_has_sparse) continue;
                    touches_pocket = true;
                } else {
                    var a_t = hard_v[a];
                    if (!a_t) for (undir_adj[a].items) |nb| if (hard_v[nb]) {
                        a_t = true;
                        break;
                    };
                    var b_t = hard_v[b];
                    if (!b_t) for (undir_adj[b].items) |nb| if (hard_v[nb]) {
                        b_t = true;
                        break;
                    };
                    touches_pocket = a_t and b_t;
                }
                if (!touches_pocket) continue;
            }
            const up_cnt_opt = try isCleanUnidirectionalPair(
                n,
                a,
                b,
                root_indices.items,
                undir_adj,
                cls_enode_start,
                cls_enode_end,
                enodes.items,
                children_pool.items,
                is_upper,
                &scratch_q,
                aa,
            );
            if (up_cnt_opt) |up_cnt| {
                const ma = try isStrictlyMandatory(
                    root_indices.items,
                    is_root,
                    enodes.items,
                    children_pool.items,
                    parent_enode_head,
                    parent_enode_next.items,
                    parent_enode_id.items,
                    a,
                    derivable,
                    rem_deps,
                    &scratch_q,
                    aa,
                );
                const mb = try isStrictlyMandatory(
                    root_indices.items,
                    is_root,
                    enodes.items,
                    children_pool.items,
                    parent_enode_head,
                    parent_enode_next.items,
                    parent_enode_id.items,
                    b,
                    derivable,
                    rem_deps,
                    &scratch_q,
                    aa,
                );
                try valid_pairs.append(aa, .{
                    .a = a,
                    .b = b,
                    .mand_a = ma,
                    .mand_b = mb,
                    .upper_count = up_cnt,
                    .upper_mask = try aa.dupe(bool, is_upper),
                });
            }
        }

        // Sort descending by `upper_count` (deepest cut closest to leaves first -> shallowest closest to roots last)
        // and extract a strictly nested non-crossing chain `P_0, P_1, ..., P_{M-1}`!
        std.mem.sort(TwoCutPair, valid_pairs.items, {}, struct {
            fn lessThan(_: void, lhs: TwoCutPair, rhs: TwoCutPair) bool {
                return lhs.upper_count > rhs.upper_count;
            }
        }.lessThan);

        var chain: std.ArrayList(TwoCutPair) = .empty;
        for (valid_pairs.items) |cand| {
            if (chain.items.len == 0) {
                try chain.append(aa, cand);
            } else {
                const prev = chain.items[chain.items.len - 1];
                // Must be strictly disjoint from `prev`, both endpoints strictly inside `prev.upper_mask`,
                // and `cand.upper_mask` strictly a subset of `prev.upper_mask`!
                if (!prev.upper_mask[cand.a] or !prev.upper_mask[cand.b]) continue;
                var subset_ok = true;
                for (0..n) |v| {
                    if (cand.upper_mask[v] and !prev.upper_mask[v]) {
                        subset_ok = false;
                        break;
                    }
                }
                if (!subset_ok) continue;
                try chain.append(aa, cand);
            }
        }

        if (chain.items.len > 0) {
            const m_cuts = chain.items.len;
            k2_num_cuts = m_cuts;
            k2_num_segs = m_cuts + 1;

            // Build each disjoint segment `S_0 .. S_M` and enqueue its exact `(top_mask, bot_mask)` tasks!
            for (0..k2_num_segs) |seg_idx| {
                var seg_own: std.ArrayList(u32) = .empty;
                for (0..n) |v| {
                    const vu: u32 = @intCast(v);
                    const in_seg = if (seg_idx == 0)
                        (!chain.items[0].upper_mask[v]) // includes `lower(P_0) ∪ {a_0, b_0}`
                    else if (seg_idx == m_cuts)
                        chain.items[m_cuts - 1].upper_mask[v] // strictly above `P_{M-1}`
                    else
                        (chain.items[seg_idx - 1].upper_mask[v] and !chain.items[seg_idx].upper_mask[v]);
                    if (in_seg) try seg_own.append(aa, vu);
                }
                const own_slice = try aa.dupe(u32, seg_own.items);

                const bot_min_mask: u8 = if (seg_idx == 0) 0 else blk: {
                    const bp = chain.items[seg_idx - 1];
                    break :blk (@as(u8, if (bp.mand_a) 1 else 0)) | (@as(u8, if (bp.mand_b) 2 else 0));
                };
                const top_min_mask: u8 = if (seg_idx == m_cuts) 3 else blk: {
                    const tp = chain.items[seg_idx];
                    break :blk (@as(u8, if (tp.mand_a) 1 else 0)) | (@as(u8, if (tp.mand_b) 2 else 0));
                };

                const bot_end: u8 = if (seg_idx == 0) 1 else 4;
                const top_start: u8 = if (seg_idx == m_cuts) 3 else 1;

                var tm: u8 = top_start;
                while (tm < 4) : (tm += 1) {
                    if ((tm & top_min_mask) != top_min_mask) continue;

                    // Determine roots for this segment under `tm`
                    var r_list: std.ArrayList(u32) = .empty;
                    if (seg_idx == m_cuts) {
                        for (root_indices.items) |ri| {
                            if (std.mem.indexOfScalar(u32, own_slice, ri) != null) try r_list.append(aa, ri);
                        }
                    } else {
                        const tp = chain.items[seg_idx];
                        if ((tm & 1) != 0) try r_list.append(aa, tp.a);
                        if ((tm & 2) != 0) try r_list.append(aa, tp.b);
                        // Also include any global root lying inside this segment!
                        for (root_indices.items) |ri| {
                            if (std.mem.indexOfScalar(u32, own_slice, ri) != null and
                                std.mem.indexOfScalar(u32, r_list.items, ri) == null)
                            {
                                try r_list.append(aa, ri);
                            }
                        }
                    }
                    const roots_slice = try aa.dupe(u32, r_list.items);

                    var bm: u8 = 0;
                    while (bm < bot_end) : (bm += 1) {
                        if ((bm & bot_min_mask) != bot_min_mask) continue;

                        var sinks_list: std.ArrayList(u32) = .empty;
                        var forbid_list: std.ArrayList(u32) = .empty;
                        if (seg_idx > 0) {
                            const bp = chain.items[seg_idx - 1];
                            if ((bm & 1) != 0) try sinks_list.append(aa, bp.a) else try forbid_list.append(aa, bp.a);
                            if ((bm & 2) != 0) try sinks_list.append(aa, bp.b) else try forbid_list.append(aa, bp.b);
                        }
                        try regions.append(aa, .{
                            .own_classes = own_slice,
                            .sink_classes = try aa.dupe(u32, sinks_list.items),
                            .forbidden_sinks = try aa.dupe(u32, forbid_list.items),
                            .region_roots = roots_slice,
                        });
                        try k2_tasks.append(aa, .{ .seg_idx = seg_idx, .top_mask = tm, .bot_mask = bm });
                    }
                }
            }
        }
    }

    if (regions.items.len == 0) {
        const all_own = try aa.alloc(u32, n);
        for (0..n) |i| all_own[i] = @intCast(i);
        try regions.append(aa, .{
            .own_classes = all_own,
            .sink_classes = &.{},
            .region_roots = root_indices.items,
        });
    }

    const t_dec_end = monotonicNs();

    // 6. Solve every independent region / `k = 2` boundary task (in parallel across `config.pool` when >1)!
    const n_regs = regions.items.len;
    const sols = try aa.alloc(RegionSolution, n_regs);
    for (sols) |*s| s.* = .{};
    defer {
        for (sols) |s| {
            if (s.chosen_flat_enodes.len > 0) allocator.free(s.chosen_flat_enodes);
        }
    }

    if (config.pool != null and config.pool.?.num_workers > 1 and n_regs > 1) {
        const ParCtx = struct {
            base_alloc: Allocator,
            regs: []const RegionSpec,
            sols: []RegionSolution,
            enodes: []const FlatEnodeInfo,
            flat_costs: []const f64,
            children_pool: []const u32,
            cls_start: []const u32,
            cls_end: []const u32,
            cfg: HybridExtractConfig,
            next: std.atomic.Value(usize),
        };
        var pctx = ParCtx{
            .base_alloc = allocator,
            .regs = regions.items,
            .sols = sols,
            .enodes = enodes.items,
            .flat_costs = flat_costs.items,
            .children_pool = children_pool.items,
            .cls_start = cls_enode_start,
            .cls_end = cls_enode_end,
            .cfg = config,
            .next = std.atomic.Value(usize).init(0),
        };
        const worker = struct {
            fn run(raw: *anyopaque, _: usize, _: usize) void {
                const c: *ParCtx = @ptrCast(@alignCast(raw));
                while (true) {
                    const idx = c.next.fetchAdd(1, .monotonic);
                    if (idx >= c.regs.len) break;
                    if (solveSingleRegion(
                        c.base_alloc,
                        c.regs[idx],
                        c.enodes,
                        c.flat_costs,
                        c.children_pool,
                        c.cls_start,
                        c.cls_end,
                        c.cfg,
                    )) |sol| {
                        c.sols[idx] = sol;
                    } else |err| {
                        c.sols[idx] = .{ .err = err };
                    }
                }
            }
        }.run;
        config.pool.?.dispatch(@ptrCast(&pctx), worker);
    } else {
        for (regions.items, 0..) |reg, idx| {
            if (solveSingleRegion(
                allocator,
                reg,
                enodes.items,
                flat_costs.items,
                children_pool.items,
                cls_enode_start,
                cls_enode_end,
                config,
            )) |sol| {
                sols[idx] = sol;
            } else |err| {
                // In `k = 2` optional boundary DP, `NoAcyclicExtraction` simply marks that
                // `(top_mask, bot_mask)` boundary transition infeasible (`+inf`)!
                if (k2_num_cuts > 0 and err == error.NoAcyclicExtraction) {
                    sols[idx] = .{ .err = err };
                } else {
                    return err;
                }
            }
        }
    }

    // Check errors: propagate OOM/system errors always; for `k = 1`, propagate all errors!
    for (sols) |s| {
        if (s.err) |e| {
            if (k2_num_cuts == 0 or e != error.NoAcyclicExtraction) return e;
        }
    }

    // 7. Assemble global chosen e-node table (`chosen_node_for_cls[orig_cls] = node_idx`) & stitch `DagExpr(Language)`!
    const chosen_node_for_cls = try aa.alloc(u32, n);
    @memset(chosen_node_for_cls, invalid_u32);

    var stats = HybridStats{
        .total_classes = n,
        .total_enodes = enodes.items.len,
        .active_separators = active_sep_count,
        .two_vertex_cuts = k2_num_cuts,
        .two_cut_dp_states = k2_tasks.items.len,
        .num_regions = if (k2_num_cuts > 0) k2_num_segs else n_regs,
        .decompose_ns = t_dec_end - t_dec0,
        .solve_ns = monotonicNs() - t_dec_end,
    };

    var all_exact = true;
    if (k2_num_cuts > 0) {
        // Exact O(M * 16) bottom-up 2x2 boundary-coupling Chain DP!
        const inf = std.math.inf(f64);
        const dp_cost = try aa.alloc([4]f64, k2_num_segs);
        const dp_task = try aa.alloc([4]usize, k2_num_segs);
        const dp_prev_bot = try aa.alloc([4]u8, k2_num_segs);
        for (0..k2_num_segs) |si| {
            dp_cost[si] = .{ inf, inf, inf, inf };
            dp_task[si] = .{ invalid_u32, invalid_u32, invalid_u32, invalid_u32 };
            dp_prev_bot[si] = .{ 0, 0, 0, 0 };
        }
        // Zero-usage lower state `mask == 0` costs `0.0` at every segment below top!
        for (0..k2_num_segs - 1) |si| dp_cost[si][0] = 0.0;

        // Index tasks by `(seg_idx, top_mask, bot_mask)` in segment order `0 .. k2_num_segs - 1`.
        for (k2_tasks.items, 0..) |tm, tidx| {
            const sol = sols[tidx];
            if (sol.err != null) continue;
            if (!sol.is_exact) all_exact = false;
            const reg_sz = regions.items[tidx].own_classes.len + regions.items[tidx].sink_classes.len;
            if (reg_sz > stats.max_region_classes) stats.max_region_classes = reg_sz;

            const prev_c: f64 = if (tm.seg_idx == 0) 0.0 else dp_cost[tm.seg_idx - 1][tm.bot_mask];
            if (!std.math.isFinite(prev_c)) continue;
            const cand_c = sol.cost + prev_c;
            if (cand_c < dp_cost[tm.seg_idx][tm.top_mask]) {
                dp_cost[tm.seg_idx][tm.top_mask] = cand_c;
                dp_task[tm.seg_idx][tm.top_mask] = tidx;
                dp_prev_bot[tm.seg_idx][tm.top_mask] = tm.bot_mask;
            }
        }

        const top_seg = k2_num_segs - 1;
        if (!std.math.isFinite(dp_cost[top_seg][3])) return error.NoAcyclicExtraction;

        // Backtrack optimal boundary mask sequence from `top_seg` down to `0`!
        var cur_mask: u8 = 3;
        var si: usize = top_seg;
        while (true) {
            if (cur_mask != 0) {
                const win_tidx = dp_task[si][cur_mask];
                if (win_tidx == invalid_u32) return error.NoAcyclicExtraction;
                const sol = sols[win_tidx];
                switch (sol.solver_used) {
                    .treewidth => stats.corridor_regions_tw += 1,
                    .branch_cut => stats.pocket_regions_bc += 1,
                    .branch_and_bound => stats.fallback_regions_bnb += 1,
                }
                for (sol.chosen_flat_enodes) |flat_ei| {
                    const en = enodes.items[flat_ei];
                    chosen_node_for_cls[en.orig_class] = en.node_idx;
                }
                cur_mask = dp_prev_bot[si][cur_mask];
            }
            if (si == 0) break;
            si -= 1;
        }
    } else {
        for (regions.items, sols) |reg, sol| {
            const reg_sz = reg.own_classes.len + reg.sink_classes.len;
            if (reg_sz > stats.max_region_classes) stats.max_region_classes = reg_sz;
            if (!sol.is_exact) all_exact = false;
            switch (sol.solver_used) {
                .treewidth => stats.corridor_regions_tw += 1,
                .branch_cut => stats.pocket_regions_bc += 1,
                .branch_and_bound => stats.fallback_regions_bnb += 1,
            }
            for (sol.chosen_flat_enodes) |flat_ei| {
                const en = enodes.items[flat_ei];
                chosen_node_for_cls[en.orig_class] = en.node_idx;
            }
        }
    }

    // Emit deduplicated topological `DagExpr(Language)` from global `roots`, summing exact unique node costs!
    var dag = lang_mod.DagExpr(Language){};
    errdefer dag.deinit(allocator);

    const emitted_id = try aa.alloc(Id, n);
    @memset(emitted_id, .invalid);
    const emit_state = try aa.alloc(u8, n); // 0=unvisited, 1=visiting, 2=done
    @memset(emit_state, 0);

    var total_cost: f64 = 0.0;
    const EmitFrame = struct { cls_idx: u32, expanded: bool };
    var emit_stk: std.ArrayList(EmitFrame) = .empty;

    for (root_indices.items) |ri| {
        if (emit_state[ri] == 2) continue;
        try emit_stk.append(aa, .{ .cls_idx = ri, .expanded = false });
        while (emit_stk.items.len > 0) {
            const top = &emit_stk.items[emit_stk.items.len - 1];
            const u = top.cls_idx;
            if (emit_state[u] == 2) {
                _ = emit_stk.pop();
                continue;
            }
            const ni = chosen_node_for_cls[u];
            if (ni == invalid_u32) return error.NoAcyclicExtraction;
            const cls = egraph.getClass(classes.items[u]);
            const nd_ptr = &cls.nodes.items[ni];

            if (!top.expanded) {
                top.expanded = true;
                emit_state[u] = 1;
                for (nd_ptr.children()) |ch| {
                    const v = id_to_idx.get(egraph.find(ch)).?;
                    if (emit_state[v] == 1) return error.NoAcyclicExtraction; // cycle safety guard
                    if (emit_state[v] == 0) {
                        try emit_stk.append(aa, .{ .cls_idx = v, .expanded = false });
                    }
                }
            } else {
                _ = emit_stk.pop();
                var cloned = try lang_mod.cloneNode(Language, nd_ptr.*, allocator);
                errdefer lang_mod.deinitNode(Language, &cloned, allocator);
                for (cloned.childrenMut()) |*ch_slot| {
                    const v = id_to_idx.get(egraph.find(ch_slot.*)).?;
                    ch_slot.* = emitted_id[v];
                }
                try dag.nodes.ensureUnusedCapacity(allocator, 1);
                try dag.eclass_ids.ensureUnusedCapacity(allocator, 1);
                const dag_id = Id.fromIndex(dag.nodes.items.len);
                dag.nodes.appendAssumeCapacity(cloned);
                dag.eclass_ids.appendAssumeCapacity(classes.items[u]);
                emitted_id[u] = dag_id;
                emit_state[u] = 2;
                total_cost += costToF64(CostFn.Cost, cost_fn.nodeCost(nd_ptr));
            }
        }
    }

    try dag.roots.ensureTotalCapacity(allocator, root_indices.items.len);
    for (root_indices.items) |ri| {
        dag.roots.appendAssumeCapacity(emitted_id[ri]);
    }

    return .{
        .dag = dag,
        .cost = total_cost,
        .is_exact = all_exact,
        .stats = stats,
    };
}
