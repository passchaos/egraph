//! Unified Relational `Database` Exact Tree & Shared-DAG Extractor.
//!
//! Extracts provably minimum-cost trees (`extractRelationalTree`) and globally
//! optimal shared-subexpression DAGs (`extractRelationalDagOptimal`) directly
//! over `relational.Database` term tables — supporting functional constructor
//! relations, scalar payloads, subsumed rows, custom per-row cost callbacks,
//! and external semilattice cost tables (`:merge min` / `:merge max` / custom).
//!
//! - `extractRelationalTree` runs a zero-boxing dirty-worklist bottom-up
//!   fixed-point pass over CSR parent adjacency (guaranteed acyclic even on
//!   cyclic relational e-graphs!).
//! - `extractRelationalDagOptimal` projects the reachable canonical term cone
//!   into a compact POD e-graph and dispatches to `treewidth.extractOptimalAuto`
//!   (Min-Fill Treewidth DP for `tw <= max_treewidth`, falling back seamlessly
//!   to Mandatory-Cut + Lagrangian Branch-and-Bound `OptimalDagExtractor`),
//!   computing the exact multi-root shared-subexpression minimum DAG cost!

const std = @import("std");
const Allocator = std.mem.Allocator;
const id_mod = @import("id.zig");
const Id = id_mod.Id;
const rel = @import("relational.zig");
const Database = rel.Database;
const TableId = rel.TableId;
const RowId = rel.RowId;
const Value = rel.Value;
const EGraph = @import("egraph.zig").EGraph;
const NoAnalysis = @import("analysis.zig").NoAnalysis;
const treewidth_mod = @import("treewidth.zig");
const pareto_mod = @import("extract_pareto.zig");
const opt_mod = @import("optimal_extract.zig");

pub const max_extract_children: usize = 8;

/// Declares how a `Database` relation encodes constructor e-nodes for extraction.
pub const TermTableSpec = struct {
    table: TableId,
    /// Column holding the produced e-class `Value`. Defaults to `arity - 1`
    /// (matching `egglog` constructor functions `(f arg0 arg1) -> class_id`).
    output_col: ?u8 = null,
    /// Bitmask of columns holding child e-class `Value`s.
    /// Defaults to `spec.eq_sort_mask & ~(@as(u16, 1) << output_col)` when `null`.
    child_col_mask: ?u16 = null,
    /// Base additive cost for selecting a row from this constructor table.
    base_cost: f64 = 1.0,
    /// Optional column holding an integer additive cost payload on the row itself.
    cost_col: ?u8 = null,
    /// Optional output buffer size in bytes for peak-memory Pareto extraction.
    output_bytes: u64 = 0,
    /// Optional temporary scratch workspace bytes for peak-memory Pareto extraction.
    scratch_bytes: u64 = 0,
    /// Optional destructively aliased child index (in-place reuse) for Pareto extraction.
    alias_input: ?u32 = null,
};

pub const RelCostFn = *const fn (
    ctx: ?*anyopaque,
    db: *const Database,
    table: TableId,
    row: RowId,
    values: []const Value,
) f64;

pub const RelExtractConfig = struct {
    /// Optional custom per-row cost callback. When non-null, its return value
    /// overrides `TermTableSpec.base_cost` + `cost_col`.
    cost_fn: ?RelCostFn = null,
    cost_ctx: ?*anyopaque = null,
    /// Optional external lattice cost table (`n_keys == 1`, `arity >= 2`, key =
    /// canonical `class_id`, value = `col[1]`) such as a `:merge min` Cost table.
    lattice_cost_table: ?TableId = null,
    /// If `true`, a matching `lattice_cost_table` entry replaces the row's base cost;
    /// if `false`, it is added to the row's base cost.
    lattice_replaces_base: bool = false,
    /// Whether subsumed rows remain extractable (default `true`, matching `egglog`).
    include_subsumed: bool = true,
    /// Search-state cap for Mandatory-Cut BnB fallback in `extractRelationalDagOptimal`.
    state_budget: usize = 500_000,
    /// Max treewidth handled directly by polynomial-time Min-Fill Treewidth DP.
    max_treewidth: u8 = 12,
};

pub const RelExtractNode = struct {
    table: TableId,
    row_id: RowId,
    class_id: Value,
    values: [rel.max_arity]Value = [_]Value{0} ** rel.max_arity,
    arity: u8 = 0,
    /// Indices into `RelDagExpr.nodes` for each child e-class (ascending column order).
    children: [max_extract_children]u32 = [_]u32{0} ** max_extract_children,
    num_children: u8 = 0,
    node_cost: f64 = 0.0,

    pub inline fn childSlice(self: *const RelExtractNode) []const u32 {
        return self.children[0..self.num_children];
    }

    pub inline fn valueSlice(self: *const RelExtractNode) []const Value {
        return self.values[0..self.arity];
    }
};

pub const RelDagExpr = struct {
    nodes: std.ArrayList(RelExtractNode) = .empty,
    roots: std.ArrayList(u32) = .empty,
    /// For `extractRelationalTree`: exact sum of optimal tree costs of `roots`.
    /// For `extractRelationalDagOptimal`: exact shared-subexpression DAG cost across `roots`.
    total_cost: f64 = 0.0,
    is_exact: bool = true,
    search_states: usize = 0,

    pub fn deinit(self: *RelDagExpr, allocator: Allocator) void {
        self.nodes.deinit(allocator);
        self.roots.deinit(allocator);
        self.* = .{};
    }

    /// Computes the shared-subexpression DAG cost (sum of `node_cost` over all
    /// distinct extracted nodes in `self.nodes`, charging shared subtrees once).
    pub fn dagCost(self: *const RelDagExpr) f64 {
        var sum: f64 = 0.0;
        for (self.nodes.items) |n| sum += n.node_cost;
        return sum;
    }

    pub inline fn nodeCount(self: *const RelDagExpr) usize {
        return self.nodes.items.len;
    }
};

pub const RelExtractError = Allocator.Error || error{
    InvalidTableSpec,
    EmptyRoots,
    UnreachableRoot,
    CyclicOrUnsatisfiable,
};

const ResolvedSpec = struct {
    table: TableId,
    arity: u8,
    output_col: u8,
    child_cols: [max_extract_children]u8 = [_]u8{0} ** max_extract_children,
    num_children: u8 = 0,
    base_cost: f64,
    cost_col: ?u8,
};

fn resolveSpecs(
    allocator: Allocator,
    db: *const Database,
    specs: []const TermTableSpec,
) RelExtractError![]ResolvedSpec {
    if (specs.len == 0) return error.InvalidTableSpec;
    const out = try allocator.alloc(ResolvedSpec, specs.len);
    errdefer allocator.free(out);

    for (specs, 0..) |sp, i| {
        if (sp.table.index() >= db.tables.items.len) return error.InvalidTableSpec;
        const tbl = db.getTable(sp.table);
        const arity = tbl.spec.arity;
        const out_col: u8 = sp.output_col orelse (arity - 1);
        if (out_col >= arity) return error.InvalidTableSpec;
        if (sp.cost_col) |cc| {
            if (cc >= arity) return error.InvalidTableSpec;
        }
        const out_bit: u16 = @as(u16, 1) << @as(u4, @intCast(out_col));
        const raw_mask: u16 = sp.child_col_mask orelse (tbl.spec.eq_sort_mask & ~out_bit);
        const child_mask: u16 = raw_mask & ~out_bit;

        var rs = ResolvedSpec{
            .table = sp.table,
            .arity = arity,
            .output_col = out_col,
            .base_cost = sp.base_cost,
            .cost_col = sp.cost_col,
        };
        for (0..arity) |c| {
            if ((child_mask & (@as(u16, 1) << @as(u4, @intCast(c)))) != 0) {
                if (rs.num_children >= max_extract_children) return error.InvalidTableSpec;
                rs.child_cols[rs.num_children] = @intCast(c);
                rs.num_children += 1;
            }
        }
        out[i] = rs;
    }
    return out;
}

fn evalRowCost(
    db: *const Database,
    rs: *const ResolvedSpec,
    row_id: RowId,
    values: []const Value,
    canon_class: Value,
    config: RelExtractConfig,
) f64 {
    var cost: f64 = if (config.cost_fn) |cfn|
        cfn(config.cost_ctx, db, rs.table, row_id, values)
    else blk: {
        var c = rs.base_cost;
        if (rs.cost_col) |cc| c += @floatFromInt(values[cc]);
        break :blk c;
    };

    if (config.lattice_cost_table) |lt_id| {
        if (lt_id.index() < db.tables.items.len) {
            const lt = db.getTable(lt_id);
            if (lt.spec.n_keys == 1 and lt.spec.arity >= 2) {
                const key = [_]Value{canon_class};
                if (lt.lookupKey(&key)) |lrow| {
                    const lv: f64 = @floatFromInt(lt.cols[1].items[lrow]);
                    if (config.lattice_replaces_base) {
                        cost = lv;
                    } else {
                        cost += lv;
                    }
                }
            }
        }
    }
    return if (std.math.isFinite(cost) and cost >= 0.0) cost else 0.0;
}

const FlatCandidate = struct {
    spec_idx: u16,
    row_id: RowId,
    class_idx: u32,
    node_cost: f64,
    num_children: u8,
    children: [max_extract_children]u32 = [_]u32{0} ** max_extract_children,
};

const ClassIndexer = struct {
    direct: []u32 = &.{},
    map: std.AutoHashMapUnmanaged(Value, u32) = .empty,
    canon_ids: std.ArrayList(Value) = .empty,
    use_direct: bool = false,

    const invalid_idx: u32 = std.math.maxInt(u32);

    fn init(allocator: Allocator, max_id: Value, hint_rows: usize) Allocator.Error!ClassIndexer {
        var self = ClassIndexer{};
        const limit: usize = @max(@as(usize, 65_536), hint_rows * 4);
        if (@as(usize, max_id) + 1 <= limit) {
            self.direct = try allocator.alloc(u32, @as(usize, max_id) + 1);
            @memset(self.direct, invalid_idx);
            self.use_direct = true;
        }
        return self;
    }

    fn deinit(self: *ClassIndexer, allocator: Allocator) void {
        if (self.direct.len > 0) allocator.free(self.direct);
        self.map.deinit(allocator);
        self.canon_ids.deinit(allocator);
    }

    fn getOrPut(self: *ClassIndexer, allocator: Allocator, canon: Value) Allocator.Error!u32 {
        if (self.use_direct) {
            const cur = self.direct[canon];
            if (cur != invalid_idx) return cur;
            const idx: u32 = @intCast(self.canon_ids.items.len);
            try self.canon_ids.append(allocator, canon);
            self.direct[canon] = idx;
            return idx;
        }
        const gop = try self.map.getOrPut(allocator, canon);
        if (!gop.found_existing) {
            const idx: u32 = @intCast(self.canon_ids.items.len);
            errdefer _ = self.map.remove(canon);
            try self.canon_ids.append(allocator, canon);
            gop.value_ptr.* = idx;
            return idx;
        }
        return gop.value_ptr.*;
    }

    fn get(self: *const ClassIndexer, canon: Value) ?u32 {
        if (self.use_direct) {
            if (canon >= self.direct.len) return null;
            const cur = self.direct[canon];
            return if (cur == invalid_idx) null else cur;
        }
        return self.map.get(canon);
    }
};

/// Fast dirty-worklist bottom-up optimal tree extractor over relational `Database`
/// term tables (guaranteed acyclic even on cyclic relational e-graphs!).
///
/// Emits the deduplicated bottom-up `RelDagExpr` for the chosen per-class best
/// nodes. `result.total_cost` is the exact sum of optimal tree costs of `roots`,
/// while `result.dagCost()` gives the shared-subexpression cost of the chosen nodes.
pub fn extractRelationalTree(
    allocator: Allocator,
    db: *const Database,
    specs: []const TermTableSpec,
    roots: []const Value,
    config: RelExtractConfig,
) RelExtractError!RelDagExpr {
    if (roots.len == 0) return error.EmptyRoots;
    if (config.lattice_cost_table) |lt| {
        if (lt.index() >= db.tables.items.len) return error.InvalidTableSpec;
    }

    const rspecs = try resolveSpecs(allocator, db, specs);
    defer allocator.free(rspecs);

    // 1. Scan max canonical class ID & total live candidate rows across term tables.
    var max_id: Value = 0;
    var total_rows: usize = 0;
    for (roots) |r| {
        const cr = db.uf.find(r);
        if (cr > max_id) max_id = cr;
    }
    for (rspecs) |*rs| {
        const tbl = db.getTable(rs.table);
        total_rows += tbl.rowCount();
        for (0..tbl.num_rows) |ri| {
            const r: RowId = @intCast(ri);
            if (!tbl.isAlive(r)) continue;
            if (!config.include_subsumed and tbl.isSubsumed(r)) continue;
            const oc = db.uf.find(tbl.cols[rs.output_col].items[r]);
            if (oc > max_id) max_id = oc;
            for (rs.child_cols[0..rs.num_children]) |cc| {
                const cv = db.uf.find(tbl.cols[cc].items[r]);
                if (cv > max_id) max_id = cv;
            }
        }
    }

    var indexer = try ClassIndexer.init(allocator, max_id, total_rows + roots.len);
    defer indexer.deinit(allocator);

    var cands: std.ArrayList(FlatCandidate) = .empty;
    defer cands.deinit(allocator);
    try cands.ensureTotalCapacity(allocator, total_rows);

    var row_vals: [rel.max_arity]Value = undefined;
    for (rspecs, 0..) |*rs, si| {
        const tbl = db.getTable(rs.table);
        for (0..tbl.num_rows) |ri| {
            const r: RowId = @intCast(ri);
            if (!tbl.isAlive(r)) continue;
            if (!config.include_subsumed and tbl.isSubsumed(r)) continue;
            tbl.getRow(r, row_vals[0..rs.arity]);
            const oc = db.uf.find(row_vals[rs.output_col]);
            const c_idx = try indexer.getOrPut(allocator, oc);
            var fc = FlatCandidate{
                .spec_idx = @intCast(si),
                .row_id = r,
                .class_idx = c_idx,
                .node_cost = evalRowCost(db, rs, r, row_vals[0..rs.arity], oc, config),
                .num_children = rs.num_children,
            };
            for (rs.child_cols[0..rs.num_children], 0..) |cc, ci| {
                fc.children[ci] = try indexer.getOrPut(allocator, db.uf.find(row_vals[cc]));
            }
            try cands.append(allocator, fc);
        }
    }

    const num_classes = indexer.canon_ids.items.len;
    const num_cands = cands.items.len;
    const invalid_cand: u32 = std.math.maxInt(u32);

    // 2. Build CSR parent-candidate adjacency (`class_idx -> candidates using it as child`).
    const p_counts = try allocator.alloc(u32, num_classes + 1);
    defer allocator.free(p_counts);
    @memset(p_counts, 0);
    for (cands.items) |*fc| {
        for (fc.children[0..fc.num_children]) |ch| {
            p_counts[ch + 1] += 1;
        }
    }
    for (1..num_classes + 1) |i| p_counts[i] += p_counts[i - 1];
    const p_edges = try allocator.alloc(u32, p_counts[num_classes]);
    defer allocator.free(p_edges);
    const p_write = try allocator.alloc(u32, num_classes);
    defer allocator.free(p_write);
    @memcpy(p_write, p_counts[0..num_classes]);
    for (cands.items, 0..) |*fc, ci| {
        for (fc.children[0..fc.num_children]) |ch| {
            p_edges[p_write[ch]] = @intCast(ci);
            p_write[ch] += 1;
        }
    }

    // 3. Bottom-up dirty-worklist fixed-point propagation (acyclic by strict relaxation!).
    const best_cost = try allocator.alloc(f64, num_classes);
    defer allocator.free(best_cost);
    @memset(best_cost, std.math.inf(f64));
    const best_cand = try allocator.alloc(u32, num_classes);
    defer allocator.free(best_cand);
    @memset(best_cand, invalid_cand);
    const in_queue = try allocator.alloc(bool, num_classes);
    defer allocator.free(in_queue);
    @memset(in_queue, false);

    // Ring queue of dirty classes with improved costs.
    const queue = try allocator.alloc(u32, @max(@as(usize, 1), num_classes));
    defer allocator.free(queue);
    var q_head: usize = 0;
    var q_tail: usize = 0;
    var q_len: usize = 0;

    // Seed leaves (0-child candidates).
    for (cands.items, 0..) |*fc, ci| {
        if (fc.num_children != 0) continue;
        const c = fc.class_idx;
        if (fc.node_cost < best_cost[c]) {
            best_cost[c] = fc.node_cost;
            best_cand[c] = @intCast(ci);
            if (!in_queue[c]) {
                in_queue[c] = true;
                queue[q_tail] = c;
                q_tail = (q_tail + 1) % queue.len;
                q_len += 1;
            }
        }
    }

    // Also track how many children of each candidate are currently finite so we only
    // evaluate ready candidates on zero-cost cycles!
    const pending_children = try allocator.alloc(u8, num_cands);
    defer allocator.free(pending_children);
    for (cands.items, 0..) |*fc, ci| pending_children[ci] = fc.num_children;
    const seen_finite = try allocator.alloc(bool, num_classes);
    defer allocator.free(seen_finite);
    @memset(seen_finite, false);

    while (q_len > 0) {
        const u = queue[q_head];
        q_head = (q_head + 1) % queue.len;
        q_len -= 1;
        in_queue[u] = false;

        const first_finite = !seen_finite[u];
        if (first_finite) seen_finite[u] = true;

        const start = p_counts[u];
        const end = p_counts[u + 1];
        for (p_edges[start..end]) |cand_idx| {
            if (first_finite and pending_children[cand_idx] > 0) {
                pending_children[cand_idx] -= 1;
            }
            if (pending_children[cand_idx] != 0) continue;
            const fc = &cands.items[cand_idx];
            var total = fc.node_cost;
            var all_ok = true;
            for (fc.children[0..fc.num_children]) |ch| {
                const cc = best_cost[ch];
                if (!std.math.isFinite(cc)) {
                    all_ok = false;
                    break;
                }
                total += cc;
            }
            if (!all_ok) continue;
            const dst = fc.class_idx;
            if (total < best_cost[dst]) {
                best_cost[dst] = total;
                best_cand[dst] = cand_idx;
                if (!in_queue[dst]) {
                    in_queue[dst] = true;
                    queue[q_tail] = dst;
                    q_tail = (q_tail + 1) % queue.len;
                    q_len += 1;
                }
            }
        }
    }

    // 4. Emit bottom-up deduplicated RelDagExpr for requested roots.
    var out = RelDagExpr{ .is_exact = true, .search_states = 0 };
    errdefer out.deinit(allocator);

    const emitted = try allocator.alloc(u32, num_classes);
    defer allocator.free(emitted);
    @memset(emitted, invalid_cand);
    const visiting = try allocator.alloc(u8, num_classes);
    defer allocator.free(visiting);
    @memset(visiting, 0);

    const Emitter = struct {
        alloc: Allocator,
        db: *const Database,
        rspecs: []const ResolvedSpec,
        cands: []const FlatCandidate,
        best_cand: []const u32,
        canon_ids: []const Value,
        emitted: []u32,
        visiting: []u8,
        out: *RelDagExpr,

        fn emit(self: *@This(), cls: u32) RelExtractError!u32 {
            if (self.emitted[cls] != invalid_cand) return self.emitted[cls];
            const ci = self.best_cand[cls];
            if (ci == invalid_cand) return error.CyclicOrUnsatisfiable;
            if (self.visiting[cls] != 0) return error.CyclicOrUnsatisfiable;
            self.visiting[cls] = 1;
            const fc = &self.cands[ci];
            const rs = &self.rspecs[fc.spec_idx];
            const tbl = self.db.getTable(rs.table);

            var node = RelExtractNode{
                .table = rs.table,
                .row_id = fc.row_id,
                .class_id = self.canon_ids[cls],
                .arity = rs.arity,
                .num_children = fc.num_children,
                .node_cost = fc.node_cost,
            };
            tbl.getRow(fc.row_id, node.values[0..rs.arity]);
            for (fc.children[0..fc.num_children], 0..) |ch_cls, idx| {
                node.children[idx] = try self.emit(ch_cls);
            }
            const out_idx: u32 = @intCast(self.out.nodes.items.len);
            try self.out.nodes.append(self.alloc, node);
            self.visiting[cls] = 2;
            self.emitted[cls] = out_idx;
            return out_idx;
        }
    };

    var em = Emitter{
        .alloc = allocator,
        .db = db,
        .rspecs = rspecs,
        .cands = cands.items,
        .best_cand = best_cand,
        .canon_ids = indexer.canon_ids.items,
        .emitted = emitted,
        .visiting = visiting,
        .out = &out,
    };

    var root_sum: f64 = 0.0;
    try out.roots.ensureTotalCapacity(allocator, roots.len);
    for (roots) |r| {
        const cr = db.uf.find(r);
        const cls = indexer.get(cr) orelse return error.UnreachableRoot;
        if (best_cand[cls] == invalid_cand) return error.CyclicOrUnsatisfiable;
        const nid = try em.emit(cls);
        out.roots.appendAssumeCapacity(nid);
        root_sum += best_cost[cls];
    }
    out.total_cost = root_sum;
    return out;
}

/// Compact POD e-node representing one relational constructor row for exact DAG
/// extraction via `treewidth.extractOptimalAuto` (Min-Fill Treewidth DP +
/// Mandatory-Cut Branch-and-Bound).
const RelTermNode = struct {
    cand_idx: u32,
    arity: u8,
    child_buf: [max_extract_children]Id = [_]Id{Id.invalid} ** max_extract_children,

    pub inline fn children(self: *const RelTermNode) []const Id {
        return self.child_buf[0..self.arity];
    }
    pub inline fn childrenMut(self: *RelTermNode) []Id {
        return self.child_buf[0..self.arity];
    }
    pub inline fn eql(a: RelTermNode, b: RelTermNode) bool {
        return a.cand_idx == b.cand_idx and a.arity == b.arity and std.mem.eql(Id, a.child_buf[0..a.arity], b.child_buf[0..b.arity]);
    }
    pub inline fn hash(self: RelTermNode) u64 {
        var acc: u64 = (@as(u64, self.cand_idx) << 8) | self.arity;
        for (self.child_buf[0..self.arity]) |c| {
            acc = (acc ^ c.raw()) *% 0x9e3779b97f4a7c15;
        }
        return acc;
    }
};

const RelCandCost = struct {
    pub const Cost = f64;
    costs: []const f64,
    pub inline fn nodeCost(self: *const @This(), node: *const RelTermNode) f64 {
        return if (node.cand_idx < self.costs.len) self.costs[node.cand_idx] else std.math.inf(f64);
    }
};

/// Globally optimal multi-root shared-subexpression DAG extractor over
/// `relational.Database` term tables.
///
/// Projects the canonical reachable relational term cone into a compact POD
/// `EGraph` and runs `treewidth.extractOptimalAuto` (polynomial-time Min-Fill
/// Treewidth DP for `tw <= config.max_treewidth`, automatically falling back
/// to Bitset-Dominator/Tarjan-SCC Mandatory-Cut + Lagrangian Branch-and-Bound
/// on higher-treewidth or cyclic graphs).
///
/// Guarantees shared subexpressions across one or multiple roots are charged
/// ONCE, beating `egglog`'s tree-cost extractor on shared ML/compiler DAGs.
pub fn extractRelationalDagOptimal(
    allocator: Allocator,
    db: *const Database,
    specs: []const TermTableSpec,
    roots: []const Value,
    config: RelExtractConfig,
) RelExtractError!RelDagExpr {
    if (roots.len == 0) return error.EmptyRoots;
    if (config.lattice_cost_table) |lt| {
        if (lt.index() >= db.tables.items.len) return error.InvalidTableSpec;
    }

    const rspecs = try resolveSpecs(allocator, db, specs);
    defer allocator.free(rspecs);

    // 1. Index canonical classes and collect all live relational candidates.
    var max_id: Value = 0;
    var total_rows: usize = 0;
    for (roots) |r| {
        const cr = db.uf.find(r);
        if (cr > max_id) max_id = cr;
    }
    for (rspecs) |*rs| {
        const tbl = db.getTable(rs.table);
        total_rows += tbl.rowCount();
        for (0..tbl.num_rows) |ri| {
            const r: RowId = @intCast(ri);
            if (!tbl.isAlive(r)) continue;
            if (!config.include_subsumed and tbl.isSubsumed(r)) continue;
            const oc = db.uf.find(tbl.cols[rs.output_col].items[r]);
            if (oc > max_id) max_id = oc;
            for (rs.child_cols[0..rs.num_children]) |cc| {
                const cv = db.uf.find(tbl.cols[cc].items[r]);
                if (cv > max_id) max_id = cv;
            }
        }
    }

    var indexer = try ClassIndexer.init(allocator, max_id, total_rows + roots.len);
    defer indexer.deinit(allocator);

    var cands: std.ArrayList(FlatCandidate) = .empty;
    defer cands.deinit(allocator);
    try cands.ensureTotalCapacity(allocator, total_rows);

    var row_vals: [rel.max_arity]Value = undefined;
    for (rspecs, 0..) |*rs, si| {
        const tbl = db.getTable(rs.table);
        for (0..tbl.num_rows) |ri| {
            const r: RowId = @intCast(ri);
            if (!tbl.isAlive(r)) continue;
            if (!config.include_subsumed and tbl.isSubsumed(r)) continue;
            tbl.getRow(r, row_vals[0..rs.arity]);
            const oc = db.uf.find(row_vals[rs.output_col]);
            const c_idx = try indexer.getOrPut(allocator, oc);
            var fc = FlatCandidate{
                .spec_idx = @intCast(si),
                .row_id = r,
                .class_idx = c_idx,
                .node_cost = evalRowCost(db, rs, r, row_vals[0..rs.arity], oc, config),
                .num_children = rs.num_children,
            };
            for (rs.child_cols[0..rs.num_children], 0..) |cc, ci| {
                fc.children[ci] = try indexer.getOrPut(allocator, db.uf.find(row_vals[cc]));
            }
            try cands.append(allocator, fc);
        }
    }

    const num_classes = indexer.canon_ids.items.len;

    // 2. Build class -> candidate CSR & find reachable classes from `roots` (BFS).
    const c_counts = try allocator.alloc(u32, num_classes + 1);
    defer allocator.free(c_counts);
    @memset(c_counts, 0);
    for (cands.items) |*fc| c_counts[fc.class_idx + 1] += 1;
    for (1..num_classes + 1) |i| c_counts[i] += c_counts[i - 1];
    const c_edges = try allocator.alloc(u32, c_counts[num_classes]);
    defer allocator.free(c_edges);
    const c_write = try allocator.alloc(u32, num_classes);
    defer allocator.free(c_write);
    @memcpy(c_write, c_counts[0..num_classes]);
    for (cands.items, 0..) |*fc, ci| {
        c_edges[c_write[fc.class_idx]] = @intCast(ci);
        c_write[fc.class_idx] += 1;
    }

    const reachable = try allocator.alloc(bool, num_classes);
    defer allocator.free(reachable);
    @memset(reachable, false);
    var bfs: std.ArrayList(u32) = .empty;
    defer bfs.deinit(allocator);

    const root_cls = try allocator.alloc(u32, roots.len);
    defer allocator.free(root_cls);
    for (roots, 0..) |r, ri| {
        const cls = indexer.get(db.uf.find(r)) orelse return error.UnreachableRoot;
        if (c_counts[cls] == c_counts[cls + 1]) return error.UnreachableRoot;
        root_cls[ri] = cls;
        if (!reachable[cls]) {
            reachable[cls] = true;
            try bfs.append(allocator, cls);
        }
    }

    var bi: usize = 0;
    while (bi < bfs.items.len) : (bi += 1) {
        const u = bfs.items[bi];
        for (c_edges[c_counts[u]..c_counts[u + 1]]) |ci| {
            const fc = &cands.items[ci];
            for (fc.children[0..fc.num_children]) |ch| {
                if (!reachable[ch]) {
                    reachable[ch] = true;
                    try bfs.append(allocator, ch);
                }
            }
        }
    }

    // 3. Project ONLY reachable classes & candidates into a compact POD EGraph.
    // Every reachable class gets a base sentinel Id (placeholder with high cost so
    // it is NEVER extracted, replaced by unioning real candidates — wait: even
    // cleaner, create class Ids with one real candidate first, or handle cycles
    // cleanly by pre-creating dummy placeholder nodes for every reachable class,
    // unioning all real candidates into their class, then subsuming the placeholder!).
    var eg = EGraph(RelTermNode, NoAnalysis).init(allocator);
    defer eg.deinit();

    const class_eg_id = try allocator.alloc(Id, num_classes);
    defer allocator.free(class_eg_id);
    @memset(class_eg_id, Id.invalid);

    const costs = try allocator.alloc(f64, cands.items.len);
    defer allocator.free(costs);
    for (cands.items, 0..) |*fc, ci| costs[ci] = fc.node_cost;
    const sentinel_base: u32 = @intCast(cands.items.len);

    // First create one unique sentinel class Id per reachable class (so cyclic child refs
    // already have valid Ids!), then add all real candidates and union them into
    // their class, and finally subsume every sentinel placeholder!
    for (bfs.items, 0..) |cls, k| {
        const placeholder = RelTermNode{
            .cand_idx = sentinel_base + @as(u32, @intCast(k)),
            .arity = 0,
        };
        class_eg_id[cls] = try eg.add(placeholder);
    }

    for (bfs.items) |cls| {
        const target = class_eg_id[cls];
        for (c_edges[c_counts[cls]..c_counts[cls + 1]]) |ci| {
            const fc = &cands.items[ci];
            var node = RelTermNode{
                .cand_idx = ci,
                .arity = fc.num_children,
            };
            for (fc.children[0..fc.num_children], 0..) |ch, k| {
                node.child_buf[k] = class_eg_id[ch];
            }
            const nid = try eg.add(node);
            _ = try eg.union_(target, nid);
        }
    }
    _ = try eg.rebuild();

    // Remove sentinel placeholders from every class that received real candidates.
    var keep_buf: std.ArrayList(bool) = .empty;
    defer keep_buf.deinit(allocator);
    for (eg.classValues(), 0..) |*ecls, slot| {
        if (ecls.nodes.items.len <= 1) continue;
        keep_buf.clearRetainingCapacity();
        var any_drop = false;
        var any_keep = false;
        for (ecls.nodes.items) |n| {
            const keep = (n.cand_idx < sentinel_base);
            try keep_buf.append(allocator, keep);
            if (keep) any_keep = true else any_drop = true;
        }
        if (any_drop and any_keep) {
            _ = eg.subsumeClassNodes(slot, keep_buf.items);
        }
    }

    const eg_roots = try allocator.alloc(Id, roots.len);
    defer allocator.free(eg_roots);
    for (root_cls, 0..) |cls, ri| eg_roots[ri] = eg.find(class_eg_id[cls]);

    const cf = RelCandCost{ .costs = costs };
    var res = treewidth_mod.extractOptimalAuto(
        RelTermNode,
        NoAnalysis,
        RelCandCost,
        allocator,
        &eg,
        &cf,
        eg_roots,
        .{ .max_treewidth = config.max_treewidth },
        .{ .state_budget = config.state_budget },
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.CyclicOrUnsatisfiable,
    };
    defer res.deinit(allocator);

    if (!std.math.isFinite(res.cost)) return error.CyclicOrUnsatisfiable;

    // 4. Unpack optimal DagExpr(RelTermNode) -> RelDagExpr.
    var out = RelDagExpr{
        .total_cost = res.cost,
        .is_exact = res.is_exact,
        .search_states = res.states_explored,
    };
    errdefer out.deinit(allocator);
    try out.nodes.ensureTotalCapacity(allocator, res.dag.nodes.items.len);
    try out.roots.ensureTotalCapacity(allocator, res.dag.roots.items.len);

    for (res.dag.nodes.items) |dn| {
        if (dn.cand_idx >= cands.items.len) return error.CyclicOrUnsatisfiable;
        const fc = &cands.items[dn.cand_idx];
        const rs = &rspecs[fc.spec_idx];
        const tbl = db.getTable(rs.table);
        var rn = RelExtractNode{
            .table = rs.table,
            .row_id = fc.row_id,
            .class_id = indexer.canon_ids.items[fc.class_idx],
            .arity = rs.arity,
            .num_children = dn.arity,
            .node_cost = fc.node_cost,
        };
        tbl.getRow(fc.row_id, rn.values[0..rs.arity]);
        for (0..dn.arity) |k| rn.children[k] = @intCast(dn.child_buf[k].index());
        out.nodes.appendAssumeCapacity(rn);
    }
    for (res.dag.roots.items) |rid| {
        out.roots.appendAssumeCapacity(@intCast(rid.index()));
    }
    return out;
}

pub const RelParetoPoint = struct {
    dag: RelDagExpr,
    schedule: []u32,
    latency: f64,
    peak_bytes: u64,
    search_states: usize,
    is_exact: bool,

    pub fn deinit(self: *RelParetoPoint, allocator: Allocator) void {
        self.dag.deinit(allocator);
        allocator.free(self.schedule);
        self.* = undefined;
    }
};

pub const RelParetoFrontier = struct {
    points: []RelParetoPoint,
    solves: usize,
    total_search_states: usize,
    treewidth: usize,
    is_complete: bool,

    pub fn deinit(self: *RelParetoFrontier, allocator: Allocator) void {
        for (self.points) |*pt| pt.deinit(allocator);
        allocator.free(self.points);
        self.* = undefined;
    }

    pub fn verifyNonDominated(self: *const RelParetoFrontier) bool {
        if (self.points.len <= 1) return true;
        for (0..self.points.len - 1) |i| {
            if (!(self.points[i].latency < self.points[i + 1].latency)) return false;
            if (!(self.points[i].peak_bytes > self.points[i + 1].peak_bytes)) return false;
        }
        return true;
    }
};

const RelCandPeakCost = struct {
    costs: []const f64,
    out_bytes: []const u64,
    scratch_bytes: []const u64,
    alias_inputs: []const ?u32,

    pub fn nodeCost(self: *const RelCandPeakCost, node: *const RelTermNode) f64 {
        if (node.cand_idx >= self.costs.len) return std.math.inf(f64);
        return self.costs[node.cand_idx];
    }

    pub fn outputBytes(self: *const RelCandPeakCost, node: *const RelTermNode) u64 {
        if (node.cand_idx >= self.out_bytes.len) return 0;
        return self.out_bytes[node.cand_idx];
    }

    pub fn scratchBytes(self: *const RelCandPeakCost, node: *const RelTermNode) u64 {
        if (node.cand_idx >= self.scratch_bytes.len) return 0;
        return self.scratch_bytes[node.cand_idx];
    }

    pub fn aliasInput(self: *const RelCandPeakCost, node: *const RelTermNode) ?u32 {
        if (node.cand_idx >= self.alias_inputs.len) return null;
        return self.alias_inputs[node.cand_idx];
    }
};

pub const RelParetoError = RelExtractError || opt_mod.PeakExtractError;

/// Computes the exact non-dominated `(latency, peak_live_bytes)` Pareto frontier directly
/// over relational `Database` term tables (honoring `base_cost`, `cost_col`, custom
/// `cost_fn`, external `:merge min` `lattice_cost_table`, `output_bytes`, `scratch_bytes`,
/// and `alias_input`!).
pub fn extractRelationalParetoFrontier(
    allocator: Allocator,
    db: *const Database,
    specs: []const TermTableSpec,
    roots: []const Value,
    config: RelExtractConfig,
    pareto_cfg: pareto_mod.ParetoConfig,
) RelParetoError!RelParetoFrontier {
    if (roots.len == 0) return error.EmptyRoots;
    if (specs.len == 0) return error.InvalidTableSpec;
    if (config.lattice_cost_table) |lt| {
        if (lt.index() >= db.tables.items.len) return error.InvalidTableSpec;
    }

    const rspecs = try resolveSpecs(allocator, db, specs);
    defer allocator.free(rspecs);

    var max_id: Value = 0;
    var total_rows: usize = 0;
    for (roots) |r| {
        const cr = db.uf.find(r);
        if (cr > max_id) max_id = cr;
    }
    for (rspecs) |*rs| {
        const tbl = db.getTable(rs.table);
        total_rows += tbl.rowCount();
        for (0..tbl.num_rows) |ri| {
            const r: RowId = @intCast(ri);
            if (!tbl.isAlive(r)) continue;
            if (!config.include_subsumed and tbl.isSubsumed(r)) continue;
            const oc = db.uf.find(tbl.cols[rs.output_col].items[r]);
            if (oc > max_id) max_id = oc;
            for (rs.child_cols[0..rs.num_children]) |cc| {
                const cv = db.uf.find(tbl.cols[cc].items[r]);
                if (cv > max_id) max_id = cv;
            }
        }
    }

    var indexer = try ClassIndexer.init(allocator, max_id, total_rows + roots.len);
    defer indexer.deinit(allocator);

    const root_cls = try allocator.alloc(u32, roots.len);
    defer allocator.free(root_cls);
    for (roots, 0..) |r, ri| {
        root_cls[ri] = try indexer.getOrPut(allocator, db.uf.find(r));
    }

    var cands: std.ArrayList(FlatCandidate) = .empty;
    defer cands.deinit(allocator);
    try cands.ensureTotalCapacity(allocator, total_rows);

    var row_vals: [rel.max_arity]Value = undefined;
    for (rspecs, 0..) |*rs, si| {
        const tbl = db.getTable(rs.table);
        for (0..tbl.num_rows) |ri| {
            const r: RowId = @intCast(ri);
            if (!tbl.isAlive(r)) continue;
            if (!config.include_subsumed and tbl.isSubsumed(r)) continue;
            tbl.getRow(r, row_vals[0..rs.arity]);
            const oc = db.uf.find(row_vals[rs.output_col]);
            const c_idx = try indexer.getOrPut(allocator, oc);
            var fc = FlatCandidate{
                .spec_idx = @intCast(si),
                .row_id = r,
                .class_idx = c_idx,
                .node_cost = evalRowCost(db, rs, r, row_vals[0..rs.arity], oc, config),
                .num_children = rs.num_children,
            };
            for (rs.child_cols[0..rs.num_children], 0..) |cc, ci| {
                fc.children[ci] = try indexer.getOrPut(allocator, db.uf.find(row_vals[cc]));
            }
            try cands.append(allocator, fc);
        }
    }

    const n_classes = indexer.canon_ids.items.len;
    const c_counts = try allocator.alloc(u32, n_classes + 1);
    defer allocator.free(c_counts);
    @memset(c_counts, 0);
    for (cands.items) |*fc| c_counts[fc.class_idx + 1] += 1;
    for (0..n_classes) |i| c_counts[i + 1] += c_counts[i];
    const c_edges = try allocator.alloc(u32, cands.items.len);
    defer allocator.free(c_edges);
    const c_fill = try allocator.alloc(u32, n_classes);
    defer allocator.free(c_fill);
    @memcpy(c_fill, c_counts[0..n_classes]);
    for (cands.items, 0..) |*fc, ci| {
        c_edges[c_fill[fc.class_idx]] = @intCast(ci);
        c_fill[fc.class_idx] += 1;
    }

    const reachable = try allocator.alloc(bool, n_classes);
    defer allocator.free(reachable);
    @memset(reachable, false);
    var bfs: std.ArrayList(u32) = .empty;
    defer bfs.deinit(allocator);
    for (root_cls) |rc| {
        if (!reachable[rc]) {
            reachable[rc] = true;
            try bfs.append(allocator, rc);
        }
    }
    var head: usize = 0;
    while (head < bfs.items.len) : (head += 1) {
        const cls = bfs.items[head];
        for (c_edges[c_counts[cls]..c_counts[cls + 1]]) |ci| {
            const fc = &cands.items[ci];
            for (fc.children[0..fc.num_children]) |ch| {
                if (!reachable[ch]) {
                    reachable[ch] = true;
                    try bfs.append(allocator, ch);
                }
            }
        }
    }

    var eg = EGraph(RelTermNode, NoAnalysis).init(allocator);
    defer eg.deinit();

    const class_eg_id = try allocator.alloc(Id, n_classes);
    defer allocator.free(class_eg_id);
    @memset(class_eg_id, Id.invalid);

    const costs = try allocator.alloc(f64, cands.items.len);
    defer allocator.free(costs);
    const out_bytes = try allocator.alloc(u64, cands.items.len);
    defer allocator.free(out_bytes);
    const scr_bytes = try allocator.alloc(u64, cands.items.len);
    defer allocator.free(scr_bytes);
    const aliases = try allocator.alloc(?u32, cands.items.len);
    defer allocator.free(aliases);
    for (cands.items, 0..) |*fc, ci| {
        costs[ci] = fc.node_cost;
        const sp = &specs[fc.spec_idx];
        out_bytes[ci] = sp.output_bytes;
        scr_bytes[ci] = sp.scratch_bytes;
        aliases[ci] = sp.alias_input;
    }
    const sentinel_base: u32 = @intCast(cands.items.len);

    for (bfs.items, 0..) |cls, k| {
        class_eg_id[cls] = try eg.add(.{
            .cand_idx = sentinel_base + @as(u32, @intCast(k)),
            .arity = 0,
        });
    }
    for (bfs.items) |cls| {
        const target = class_eg_id[cls];
        for (c_edges[c_counts[cls]..c_counts[cls + 1]]) |ci| {
            const fc = &cands.items[ci];
            var node = RelTermNode{ .cand_idx = ci, .arity = fc.num_children };
            for (fc.children[0..fc.num_children], 0..) |ch, k| node.child_buf[k] = class_eg_id[ch];
            const nid = try eg.add(node);
            _ = try eg.union_(target, nid);
        }
    }
    _ = try eg.rebuild();

    var keep_buf: std.ArrayList(bool) = .empty;
    defer keep_buf.deinit(allocator);
    for (eg.classValues(), 0..) |*ecls, slot| {
        if (ecls.nodes.items.len <= 1) continue;
        keep_buf.clearRetainingCapacity();
        var any_drop = false;
        var any_keep = false;
        for (ecls.nodes.items) |n| {
            const keep = (n.cand_idx < sentinel_base);
            try keep_buf.append(allocator, keep);
            if (keep) any_keep = true else any_drop = true;
        }
        if (any_drop and any_keep) _ = eg.subsumeClassNodes(slot, keep_buf.items);
    }

    const eg_roots = try allocator.alloc(Id, roots.len);
    defer allocator.free(eg_roots);
    for (root_cls, 0..) |cls, ri| eg_roots[ri] = eg.find(class_eg_id[cls]);

    const cf = RelCandPeakCost{
        .costs = costs,
        .out_bytes = out_bytes,
        .scratch_bytes = scr_bytes,
        .alias_inputs = aliases,
    };
    var frontier = try pareto_mod.extractParetoFrontier(
        RelTermNode,
        NoAnalysis,
        RelCandPeakCost,
        allocator,
        &eg,
        &cf,
        eg_roots,
        pareto_cfg,
    );
    defer frontier.deinit(allocator);

    const out_pts = try allocator.alloc(RelParetoPoint, frontier.points.len);
    var built: usize = 0;
    errdefer {
        for (out_pts[0..built]) |*pt| pt.deinit(allocator);
        allocator.free(out_pts);
    }

    for (frontier.points, 0..) |*src, pi| {
        var rdag = RelDagExpr{
            .total_cost = src.latency,
            .is_exact = src.is_exact,
            .search_states = src.search_states,
        };
        errdefer rdag.deinit(allocator);
        try rdag.nodes.ensureTotalCapacity(allocator, src.dag.nodes.items.len);
        try rdag.roots.ensureTotalCapacity(allocator, src.dag.roots.items.len);
        for (src.dag.nodes.items) |dn| {
            if (dn.cand_idx >= cands.items.len) return error.CyclicOrUnsatisfiable;
            const fc = &cands.items[dn.cand_idx];
            const rs = &rspecs[fc.spec_idx];
            const tbl = db.getTable(rs.table);
            var rn = RelExtractNode{
                .table = rs.table,
                .row_id = fc.row_id,
                .class_id = indexer.canon_ids.items[fc.class_idx],
                .arity = rs.arity,
                .num_children = dn.arity,
                .node_cost = fc.node_cost,
            };
            tbl.getRow(fc.row_id, rn.values[0..rs.arity]);
            for (0..dn.arity) |k| rn.children[k] = @intCast(dn.child_buf[k].index());
            rdag.nodes.appendAssumeCapacity(rn);
        }
        for (src.dag.roots.items) |rid| rdag.roots.appendAssumeCapacity(@intCast(rid.index()));

        const sched = try allocator.alloc(u32, src.schedule.len);
        for (src.schedule, 0..) |sid, si| sched[si] = @intCast(sid.index());

        out_pts[pi] = .{
            .dag = rdag,
            .schedule = sched,
            .latency = src.latency,
            .peak_bytes = src.peak_bytes,
            .search_states = src.search_states,
            .is_exact = src.is_exact,
        };
        built += 1;
    }

    return .{
        .points = out_pts,
        .solves = frontier.solves,
        .total_search_states = frontier.total_search_states,
        .treewidth = frontier.treewidth,
        .is_complete = frontier.is_complete,
    };
}
