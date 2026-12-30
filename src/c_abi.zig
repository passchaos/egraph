//! Zero-Overhead C99 ABI (`libegraph.a` / `libegraph.so`, `include/egraph.h`).
//!
//! Exposes opaque-handle `EGraphHandle` operations (`egraph_new`, `egraph_free`,
//! `egraph_add_node`, `egraph_union`, `egraph_find`, `egraph_rebuild`,
//! `egraph_extract_dag`, `egraph_extract_optimal`, `egraph_extract_multi_budget`,
//! `egraph_extract_treewidth`, `egraph_save_snapshot`, `egraph_load_snapshot`,
//! `egraph_verify_snapshot`, `egraph_dsl_eval`) with zero runtime dependencies
//! (backed by Zig 0.16's thread-safe `std.heap.smp_allocator`, plus
//! allocator-parameterized helpers for exhaustive OOM verification in `src/tests.zig`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const EGraph = @import("egraph.zig").EGraph;
const NoAnalysis = @import("analysis.zig").NoAnalysis;
const dsl = @import("cli_dsl.zig");
const DynNode = dsl.DynNode;
const snap = @import("snapshot.zig");
const extract_mod = @import("extract.zig");
const treewidth_mod = @import("treewidth.zig");
const lang_mod = @import("language.zig");
const pattern_mod = @import("pattern.zig");
const runner_mod = @import("runner.zig");
const schedule_mod = @import("schedule.zig");
const slotted_mod = @import("slotted.zig");
const ac_mod = @import("ac.zig");
const proof_cert_mod = @import("proof_cert.zig");
const proof_verifier_mod = @import("proof_verifier.zig");
const rel_mod = @import("relational.zig");
const rel_ext_mod = @import("relational_extract.zig");
const pareto_mod = @import("extract_pareto.zig");
const hw_sched_mod = @import("extract_schedule.zig");
const incr_mod = @import("extract_incremental.zig");
const branch_cut_mod = @import("extract_branch_cut.zig");
const ro_mod = @import("readonly_view.zig");
const hybrid_mod = @import("hybrid.zig");
const scoped_hybrid_mod = @import("scoped_hybrid.zig");
const auto_mod = @import("extract_auto.zig");
const hybrid_extract_mod = @import("extract_hybrid.zig");
const free_join_mod = @import("free_join.zig");
const optimal_mod = @import("optimal_extract.zig");
const stream_mod = @import("stream_extract.zig");
const parallel_mod = @import("parallel.zig");

pub const EGRAPH_INVALID_ID: u32 = std.math.maxInt(u32);
pub const EGRAPH_OK: c_int = 0;
pub const EGRAPH_ERR_INVALID_ARGS: c_int = -1;
pub const EGRAPH_ERR_INTERNAL: c_int = -2;
pub const EGRAPH_ERR_INFEASIBLE_BUDGET: c_int = -3;
pub const EGRAPH_ERR_TREEWIDTH_EXCEEDED: c_int = -4;
pub const EGRAPH_ERR_INVALID_SNAPSHOT: c_int = -5;
pub const EGRAPH_ERR_OUT_OF_MEMORY: c_int = -6;
pub const EGRAPH_ERR_INVALID_PROOF: c_int = -8;
pub const EGRAPH_ERR_SEARCH_LIMIT: c_int = -7;

pub const EGraphNode = extern struct {
    op: u16,
    arity: u8,
    _pad: u8 = 0,
    payload: i64,
    children: [4]u32,
};

pub const EGraphExtractResult = extern struct {
    nodes: ?[*]EGraphNode = null,
    num_nodes: usize = 0,
    roots: ?[*]u32 = null,
    num_roots: usize = 0,
    total_cost: f64 = 0.0,
    is_exact: c_int = 0,
};

pub const EGraphMultiBudgetResult = extern struct {
    nodes: ?[*]EGraphNode = null,
    num_nodes: usize = 0,
    roots: ?[*]u32 = null,
    num_roots: usize = 0,
    total_cost: f64 = 0.0,
    resources_used: [4]f64 = .{ 0.0, 0.0, 0.0, 0.0 },
    peak_node_resources: [4]f64 = .{ 0.0, 0.0, 0.0, 0.0 },
    optimality_gap_pct: f64 = 0.0,
    num_dims: u8 = 0,
    is_exact: c_int = 0,
};

pub const EGraphTreewidthResult = extern struct {
    nodes: ?[*]EGraphNode = null,
    num_nodes: usize = 0,
    roots: ?[*]u32 = null,
    num_roots: usize = 0,
    total_cost: f64 = 0.0,
    treewidth: usize = 0,
    bags_processed: usize = 0,
    max_bag_states: usize = 0,
    shared_classes: usize = 0,
    is_exact: c_int = 0,
};

pub const EGraphHandle = struct {
    allocator: Allocator,
    egraph: EGraph(DynNode, NoAnalysis),
};

fn defaultAllocator() Allocator {
    return std.heap.smp_allocator;
}

const TableCost = struct {
    pub const Cost = f64;
    costs: []const f64,
    pub fn nodeCost(self: *const @This(), node: *const DynNode) f64 {
        const idx: usize = node.op;
        return if (idx < self.costs.len) self.costs[idx] else 1.0;
    }
};

fn packDagNodesAndRoots(
    allocator: Allocator,
    dag: *const lang_mod.DagExpr(DynNode),
) Allocator.Error!struct {
    nodes: ?[*]EGraphNode,
    num_nodes: usize,
    roots: ?[*]u32,
    num_roots: usize,
} {
    const n_nodes = dag.nodes.items.len;
    const out_nodes = try allocator.alloc(EGraphNode, n_nodes);
    errdefer allocator.free(out_nodes);
    for (dag.nodes.items, 0..) |dn, i| {
        out_nodes[i] = .{
            .op = dn.op,
            .arity = dn.arity,
            ._pad = 0,
            .payload = dn.payload,
            .children = .{
                @intFromEnum(dn.children_buf[0]),
                @intFromEnum(dn.children_buf[1]),
                @intFromEnum(dn.children_buf[2]),
                @intFromEnum(dn.children_buf[3]),
            },
        };
    }

    const n_roots = dag.roots.items.len;
    const out_roots = try allocator.alloc(u32, n_roots);
    for (dag.roots.items, 0..) |rid, i| out_roots[i] = @intFromEnum(rid);

    return .{
        .nodes = if (n_nodes > 0) out_nodes.ptr else null,
        .num_nodes = n_nodes,
        .roots = if (n_roots > 0) out_roots.ptr else null,
        .num_roots = n_roots,
    };
}

/// Allocator-parameterized handle constructor (used both by `egraph_new` and exhaustive OOM tests).
pub fn createHandle(allocator: Allocator) Allocator.Error!*EGraphHandle {
    const h = try allocator.create(EGraphHandle);
    h.* = .{
        .allocator = allocator,
        .egraph = EGraph(DynNode, NoAnalysis).init(allocator),
    };
    return h;
}

pub fn destroyHandle(h: *EGraphHandle) void {
    const alloc = h.allocator;
    h.egraph.deinit();
    alloc.destroy(h);
}

pub fn extractDagWithAllocator(
    allocator: Allocator,
    h: *const EGraphHandle,
    roots: []const u32,
    op_costs: []const f64,
) !EGraphExtractResult {
    if (roots.len == 0) return error.InvalidArgs;
    const id_roots = try allocator.alloc(Id, roots.len);
    defer allocator.free(id_roots);
    for (roots, 0..) |r, i| id_roots[i] = @enumFromInt(r);

    const cf = TableCost{ .costs = op_costs };
    var res = try extract_mod.extractMultiRootOptimal(
        DynNode,
        NoAnalysis,
        TableCost,
        allocator,
        &h.egraph,
        &cf,
        id_roots,
        .{},
    );
    defer res.deinit(allocator);

    const packed_dag = try packDagNodesAndRoots(allocator, &res.dag);
    return .{
        .nodes = packed_dag.nodes,
        .num_nodes = packed_dag.num_nodes,
        .roots = packed_dag.roots,
        .num_roots = packed_dag.num_roots,
        .total_cost = res.cost,
        .is_exact = if (res.is_exact) 1 else 0,
    };
}

pub fn extractOptimalWithAllocator(
    allocator: Allocator,
    h: *const EGraphHandle,
    roots: []const u32,
    op_costs: []const f64,
    max_treewidth: u8,
) !EGraphExtractResult {
    if (roots.len == 0) return error.InvalidArgs;
    const id_roots = try allocator.alloc(Id, roots.len);
    defer allocator.free(id_roots);
    for (roots, 0..) |r, i| id_roots[i] = @enumFromInt(r);

    const cf = TableCost{ .costs = op_costs };
    var res = try treewidth_mod.extractOptimalAuto(
        DynNode,
        NoAnalysis,
        TableCost,
        allocator,
        &h.egraph,
        &cf,
        id_roots,
        .{ .max_treewidth = max_treewidth },
        .{},
    );
    defer res.deinit(allocator);

    const packed_dag = try packDagNodesAndRoots(allocator, &res.dag);
    return .{
        .nodes = packed_dag.nodes,
        .num_nodes = packed_dag.num_nodes,
        .roots = packed_dag.roots,
        .num_roots = packed_dag.num_roots,
        .total_cost = res.cost,
        .is_exact = if (res.is_exact) 1 else 0,
    };
}

fn extractMultiBudgetDim(
    comptime K: usize,
    allocator: Allocator,
    h: *const EGraphHandle,
    id_roots: []const Id,
    op_costs: []const f64,
    op_resources: []const f64,
    max_total: []const f64,
    max_node: ?[]const f64,
) !EGraphMultiBudgetResult {
    const MultiTableCost = struct {
        costs: []const f64,
        resources: []const f64,
        num_ops: usize,

        pub fn nodeCost(self: *const @This(), node: *const DynNode) f64 {
            const idx: usize = node.op;
            return if (idx < self.costs.len) self.costs[idx] else 1.0;
        }

        pub fn nodeResources(self: *const @This(), node: *const DynNode) [K]f64 {
            var out: [K]f64 = .{0.0} ** K;
            const idx: usize = node.op;
            if (idx < self.num_ops and (idx + 1) * K <= self.resources.len) {
                for (0..K) |d| out[d] = self.resources[idx * K + d];
            }
            return out;
        }
    };

    const cf = MultiTableCost{
        .costs = op_costs,
        .resources = op_resources,
        .num_ops = op_costs.len,
    };
    var budget = extract_mod.MultiResourceBudget(K){
        .max_total = .{std.math.inf(f64)} ** K,
        .max_node = .{std.math.inf(f64)} ** K,
    };
    for (0..K) |d| {
        budget.max_total[d] = max_total[d];
        if (max_node) |mn| budget.max_node[d] = mn[d];
    }

    var res = try extract_mod.extractMultiBudgetOptimal(
        DynNode,
        NoAnalysis,
        MultiTableCost,
        K,
        allocator,
        &h.egraph,
        &cf,
        id_roots,
        budget,
    );
    defer res.deinit(allocator);

    const packed_dag = try packDagNodesAndRoots(allocator, &res.dag);
    var out = EGraphMultiBudgetResult{
        .nodes = packed_dag.nodes,
        .num_nodes = packed_dag.num_nodes,
        .roots = packed_dag.roots,
        .num_roots = packed_dag.num_roots,
        .total_cost = res.cost,
        .optimality_gap_pct = res.optimality_gap_pct,
        .num_dims = @intCast(K),
        .is_exact = if (res.is_exact) 1 else 0,
    };
    for (0..K) |d| {
        out.resources_used[d] = res.resources_used[d];
        out.peak_node_resources[d] = res.peak_node_resources[d];
    }
    return out;
}

pub fn extractMultiBudgetWithAllocator(
    allocator: Allocator,
    h: *const EGraphHandle,
    roots: []const u32,
    op_costs: []const f64,
    op_resources: []const f64,
    num_dims: u8,
    max_total: []const f64,
    max_node: ?[]const f64,
) !EGraphMultiBudgetResult {
    if (roots.len == 0 or num_dims < 1 or num_dims > 4) return error.InvalidArgs;
    if (max_total.len < num_dims) return error.InvalidArgs;
    if (max_node) |mn| {
        if (mn.len < num_dims) return error.InvalidArgs;
    }
    const id_roots = try allocator.alloc(Id, roots.len);
    defer allocator.free(id_roots);
    for (roots, 0..) |r, i| id_roots[i] = @enumFromInt(r);

    return switch (num_dims) {
        1 => extractMultiBudgetDim(1, allocator, h, id_roots, op_costs, op_resources, max_total, max_node),
        2 => extractMultiBudgetDim(2, allocator, h, id_roots, op_costs, op_resources, max_total, max_node),
        3 => extractMultiBudgetDim(3, allocator, h, id_roots, op_costs, op_resources, max_total, max_node),
        4 => extractMultiBudgetDim(4, allocator, h, id_roots, op_costs, op_resources, max_total, max_node),
        else => error.InvalidArgs,
    };
}

pub fn extractTreewidthWithAllocator(
    allocator: Allocator,
    h: *const EGraphHandle,
    roots: []const u32,
    op_costs: []const f64,
    max_treewidth: u8,
) !EGraphTreewidthResult {
    if (roots.len == 0) return error.InvalidArgs;
    const id_roots = try allocator.alloc(Id, roots.len);
    defer allocator.free(id_roots);
    for (roots, 0..) |r, i| id_roots[i] = @enumFromInt(r);

    const cf = TableCost{ .costs = op_costs };
    var res = try treewidth_mod.extractTreewidthOptimal(
        DynNode,
        NoAnalysis,
        TableCost,
        allocator,
        &h.egraph,
        &cf,
        id_roots,
        .{ .max_treewidth = max_treewidth },
    );
    defer res.deinit(allocator);

    const packed_dag = try packDagNodesAndRoots(allocator, &res.dag);
    return .{
        .nodes = packed_dag.nodes,
        .num_nodes = packed_dag.num_nodes,
        .roots = packed_dag.roots,
        .num_roots = packed_dag.num_roots,
        .total_cost = res.cost,
        .treewidth = res.treewidth,
        .bags_processed = res.bags_processed,
        .max_bag_states = res.max_bag_states,
        .shared_classes = res.shared_classes,
        .is_exact = if (res.is_exact) 1 else 0,
    };
}

pub fn freeExtractResultWithAllocator(allocator: Allocator, res: *EGraphExtractResult) void {
    if (res.nodes) |p| {
        if (res.num_nodes > 0) allocator.free(p[0..res.num_nodes]);
    }
    if (res.roots) |p| {
        if (res.num_roots > 0) allocator.free(p[0..res.num_roots]);
    }
    res.* = .{};
}

pub fn freeMultiBudgetResultWithAllocator(allocator: Allocator, res: *EGraphMultiBudgetResult) void {
    if (res.nodes) |p| {
        if (res.num_nodes > 0) allocator.free(p[0..res.num_nodes]);
    }
    if (res.roots) |p| {
        if (res.num_roots > 0) allocator.free(p[0..res.num_roots]);
    }
    res.* = .{};
}

pub fn freeTreewidthResultWithAllocator(allocator: Allocator, res: *EGraphTreewidthResult) void {
    if (res.nodes) |p| {
        if (res.num_nodes > 0) allocator.free(p[0..res.num_nodes]);
    }
    if (res.roots) |p| {
        if (res.num_roots > 0) allocator.free(p[0..res.num_roots]);
    }
    res.* = .{};
}

pub fn loadSnapshotWithAllocator(allocator: Allocator, bytes: []const u8) !*EGraphHandle {
    var eg = try snap.loadSnapshot(DynNode, NoAnalysis, allocator, bytes);
    errdefer eg.deinit();
    const h = try allocator.create(EGraphHandle);
    h.* = .{ .allocator = allocator, .egraph = eg };
    return h;
}

pub fn dslEvalWithAllocator(allocator: Allocator, src: []const u8) ![]u8 {
    var sess = dsl.DslSession.init(allocator);
    defer sess.deinit();
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try sess.evalSource(src, &out);
    return out.toOwnedSlice(allocator);
}

// ============================================================================
// Exported C99 ABI Symbols
// ============================================================================

pub export fn egraph_new() callconv(.c) ?*EGraphHandle {
    return createHandle(defaultAllocator()) catch null;
}

pub export fn egraph_free(handle: ?*EGraphHandle) callconv(.c) void {
    const h = handle orelse return;
    destroyHandle(h);
}

pub export fn egraph_add_node(
    handle: ?*EGraphHandle,
    op: u16,
    payload: i64,
    children: ?[*]const u32,
    arity: u8,
) callconv(.c) u32 {
    const h = handle orelse return EGRAPH_INVALID_ID;
    if (arity > DynNode.max_arity) return EGRAPH_INVALID_ID;
    var node = DynNode{ .op = op, .payload = payload, .arity = arity };
    if (arity > 0) {
        const ptr = children orelse return EGRAPH_INVALID_ID;
        for (0..arity) |i| node.children_buf[i] = @enumFromInt(ptr[i]);
    }
    const id = h.egraph.add(node) catch return EGRAPH_INVALID_ID;
    return @intFromEnum(id);
}

pub export fn egraph_union(handle: ?*EGraphHandle, a: u32, b: u32) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const merged = h.egraph.union_(@enumFromInt(a), @enumFromInt(b)) catch return EGRAPH_ERR_INVALID_ARGS;
    return if (merged) 1 else 0;
}

pub export fn egraph_find(handle: ?*const EGraphHandle, id: u32) callconv(.c) u32 {
    const h = handle orelse return EGRAPH_INVALID_ID;
    if (id >= h.egraph.slab_len) return EGRAPH_INVALID_ID;
    return @intFromEnum(h.egraph.find(@enumFromInt(id)));
}

pub export fn egraph_rebuild(handle: ?*EGraphHandle) callconv(.c) usize {
    const h = handle orelse return 0;
    return h.egraph.rebuild() catch 0;
}

pub export fn egraph_node_count(handle: ?*const EGraphHandle) callconv(.c) usize {
    const h = handle orelse return 0;
    return h.egraph.nodeCount();
}

pub export fn egraph_class_count(handle: ?*const EGraphHandle) callconv(.c) usize {
    const h = handle orelse return 0;
    return h.egraph.classCount();
}

pub export fn egraph_extract_dag(
    handle: ?*const EGraphHandle,
    roots: ?[*]const u32,
    num_roots: usize,
    op_costs: ?[*]const f64,
    num_op_costs: usize,
    out_result: ?*EGraphExtractResult,
) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_result orelse return EGRAPH_ERR_INVALID_ARGS;
    const r_ptr = roots orelse return EGRAPH_ERR_INVALID_ARGS;
    const costs: []const f64 = if (op_costs) |p| p[0..num_op_costs] else &.{};
    out.* = extractDagWithAllocator(defaultAllocator(), h, r_ptr[0..num_roots], costs) catch return EGRAPH_ERR_INTERNAL;
    return EGRAPH_OK;
}

pub export fn egraph_extract_optimal(
    handle: ?*const EGraphHandle,
    roots: ?[*]const u32,
    num_roots: usize,
    op_costs: ?[*]const f64,
    num_op_costs: usize,
    max_treewidth: u8,
    out_result: ?*EGraphExtractResult,
) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_result orelse return EGRAPH_ERR_INVALID_ARGS;
    const r_ptr = roots orelse return EGRAPH_ERR_INVALID_ARGS;
    const costs: []const f64 = if (op_costs) |p| p[0..num_op_costs] else &.{};
    out.* = extractOptimalWithAllocator(defaultAllocator(), h, r_ptr[0..num_roots], costs, max_treewidth) catch return EGRAPH_ERR_INTERNAL;
    return EGRAPH_OK;
}

pub export fn egraph_extract_result_free(result: ?*EGraphExtractResult) callconv(.c) void {
    const r = result orelse return;
    freeExtractResultWithAllocator(defaultAllocator(), r);
}

pub export fn egraph_extract_multi_budget(
    handle: ?*const EGraphHandle,
    roots: ?[*]const u32,
    num_roots: usize,
    op_costs: ?[*]const f64,
    num_op_costs: usize,
    op_resources: ?[*]const f64,
    num_dims: u8,
    max_total: ?[*]const f64,
    max_node: ?[*]const f64,
    out_result: ?*EGraphMultiBudgetResult,
) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_result orelse return EGRAPH_ERR_INVALID_ARGS;
    const r_ptr = roots orelse return EGRAPH_ERR_INVALID_ARGS;
    const mt_ptr = max_total orelse return EGRAPH_ERR_INVALID_ARGS;
    if (num_dims < 1 or num_dims > 4) return EGRAPH_ERR_INVALID_ARGS;
    const costs: []const f64 = if (op_costs) |p| p[0..num_op_costs] else &.{};
    const res_len = num_op_costs * @as(usize, num_dims);
    const res_sl: []const f64 = if (op_resources) |p| p[0..res_len] else &.{};
    const mn_sl: ?[]const f64 = if (max_node) |p| p[0..num_dims] else null;

    out.* = extractMultiBudgetWithAllocator(
        defaultAllocator(),
        h,
        r_ptr[0..num_roots],
        costs,
        res_sl,
        num_dims,
        mt_ptr[0..num_dims],
        mn_sl,
    ) catch |err| switch (err) {
        error.InfeasibleBudget => return EGRAPH_ERR_INFEASIBLE_BUDGET,
        error.InvalidArgs => return EGRAPH_ERR_INVALID_ARGS,
        else => return EGRAPH_ERR_INTERNAL,
    };
    return EGRAPH_OK;
}

pub export fn egraph_multi_budget_result_free(result: ?*EGraphMultiBudgetResult) callconv(.c) void {
    const r = result orelse return;
    freeMultiBudgetResultWithAllocator(defaultAllocator(), r);
}

pub export fn egraph_extract_treewidth(
    handle: ?*const EGraphHandle,
    roots: ?[*]const u32,
    num_roots: usize,
    op_costs: ?[*]const f64,
    num_op_costs: usize,
    max_treewidth: u8,
    out_result: ?*EGraphTreewidthResult,
) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_result orelse return EGRAPH_ERR_INVALID_ARGS;
    const r_ptr = roots orelse return EGRAPH_ERR_INVALID_ARGS;
    const costs: []const f64 = if (op_costs) |p| p[0..num_op_costs] else &.{};

    out.* = extractTreewidthWithAllocator(
        defaultAllocator(),
        h,
        r_ptr[0..num_roots],
        costs,
        max_treewidth,
    ) catch |err| switch (err) {
        error.TreewidthExceeded => return EGRAPH_ERR_TREEWIDTH_EXCEEDED,
        error.InvalidArgs => return EGRAPH_ERR_INVALID_ARGS,
        else => return EGRAPH_ERR_INTERNAL,
    };
    return EGRAPH_OK;
}

pub export fn egraph_treewidth_result_free(result: ?*EGraphTreewidthResult) callconv(.c) void {
    const r = result orelse return;
    freeTreewidthResultWithAllocator(defaultAllocator(), r);
}

pub export fn egraph_save_snapshot(
    handle: ?*const EGraphHandle,
    out_bytes: ?*?[*]u8,
    out_len: ?*usize,
) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const ob = out_bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    const ol = out_len orelse return EGRAPH_ERR_INVALID_ARGS;
    const bytes = snap.saveSnapshot(DynNode, NoAnalysis, defaultAllocator(), &h.egraph) catch return EGRAPH_ERR_INTERNAL;
    ob.* = if (bytes.len > 0) bytes.ptr else null;
    ol.* = bytes.len;
    return EGRAPH_OK;
}

pub export fn egraph_bytes_free(ptr: ?[*]u8, len: usize) callconv(.c) void {
    const p = ptr orelse return;
    if (len > 0) defaultAllocator().free(p[0..len]);
}

pub export fn egraph_load_snapshot(bytes: ?[*]const u8, len: usize) callconv(.c) ?*EGraphHandle {
    const b = bytes orelse return null;
    return loadSnapshotWithAllocator(defaultAllocator(), b[0..len]) catch null;
}

pub export fn egraph_verify_snapshot(bytes: ?[*]const u8, len: usize) callconv(.c) c_int {
    const b = bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    _ = snap.verifyAnySnapshot(b[0..len]) catch return EGRAPH_ERR_INVALID_SNAPSHOT;
    return EGRAPH_OK;
}

pub export fn egraph_dsl_eval(
    src: ?[*]const u8,
    src_len: usize,
    out_buf: ?*?[*]u8,
    out_len: ?*usize,
) callconv(.c) c_int {
    const s = src orelse return EGRAPH_ERR_INVALID_ARGS;
    const ob = out_buf orelse return EGRAPH_ERR_INVALID_ARGS;
    const ol = out_len orelse return EGRAPH_ERR_INVALID_ARGS;
    const res = dslEvalWithAllocator(defaultAllocator(), s[0..src_len]) catch return EGRAPH_ERR_INTERNAL;
    ob.* = if (res.len > 0) res.ptr else null;
    ol.* = res.len;
    return EGRAPH_OK;
}

// G14: native guided patterns and slot-mapped opaque handles.
pub const EGraphPatternNode = extern struct {
    kind: u8, // 0 = variable, 1 = enode
    arity: u8 = 0,
    variable: u16 = 0,
    op: u16 = 0,
    _pad: u16 = 0,
    payload: i64 = 0,
    children: [4]u32 = .{ 0, 0, 0, 0 },
};
pub const EGraphRewrite = extern struct {
    lhs: ?[*]const EGraphPatternNode,
    num_lhs: usize,
    rhs: ?[*]const EGraphPatternNode,
    num_rhs: usize,
    name: ?[*]const u8 = null,
    name_len: usize = 0,
    priority: c_int = 0,
    max_matches_per_iter: usize = 0,
};
pub const EGraphGuidedConfig = extern struct {
    iter_limit: usize = 30,
    node_limit: usize = 10_000,
    beam_width: usize = 64,
    keep_top_k_per_class: usize = 4,
    prune_cost_factor: f64 = 1.75,
    default_max_matches_per_iter: usize = 64,
    max_cost_ratio: f64 = 0,
};
pub const EGraphGuidedReport = extern struct {
    stop_reason: u32 = 0,
    search_limited: c_int = 0,
    iterations: usize = 0,
    total_matches: usize = 0,
    total_merges: usize = 0,
    nodes_pruned: usize = 0,
    compacted_bytes: usize = 0,
    peak_nodes: usize = 0,
    final_nodes: usize = 0,
    final_classes: usize = 0,
};
fn nativePattern(allocator: Allocator, nodes: []const EGraphPatternNode) !struct { pattern: pattern_mod.Pattern(DynNode), vars: u64 } {
    if (nodes.len == 0 or nodes.len > 4096) return error.InvalidArgs;
    const built = try allocator.alloc(pattern_mod.PatternNode(DynNode), nodes.len);
    const expanded = try allocator.alloc(usize, nodes.len);
    const depth = try allocator.alloc(usize, nodes.len);
    for (nodes, 0..) |node, ni| {
        if (node.kind == 0) {
            if (node.variable >= 64 or node.arity != 0) return error.InvalidArgs;
            built[ni] = .{ .variable = @enumFromInt(node.variable) };
            expanded[ni] = 1;
            depth[ni] = 1;
        } else if (node.kind == 1) {
            if (node.arity > DynNode.max_arity) return error.InvalidArgs;
            var enode = DynNode{ .op = node.op, .payload = node.payload, .arity = node.arity };
            var size: usize = 1;
            var height: usize = 1;
            for (0..node.arity) |ci| {
                const child = node.children[ci];
                if (child >= ni) return error.InvalidArgs;
                enode.children_buf[ci] = @enumFromInt(child);
                size +|= expanded[child];
                height = @max(height, depth[child] + 1);
            }
            if (size > 65_536 or height > 512) return error.InvalidArgs;
            built[ni] = .{ .enode = enode };
            expanded[ni] = size;
            depth[ni] = height;
        } else return error.InvalidArgs;
    }
    const reachable = try allocator.alloc(bool, nodes.len);
    @memset(reachable, false);
    reachable[nodes.len - 1] = true;
    var vars: u64 = 0;
    var ni = nodes.len;
    while (ni > 0) {
        ni -= 1;
        if (!reachable[ni]) continue;
        const node = nodes[ni];
        if (node.kind == 0) {
            vars |= @as(u64, 1) << @as(u6, @intCast(node.variable));
        } else {
            for (node.children[0..node.arity]) |ch| reachable[ch] = true;
        }
    }
    return .{ .pattern = .fromSlice(built), .vars = vars };
}
/// Uses the handle's allocator, allowing exhaustive OOM tests to exercise the
/// exact same native-pattern conversion and guided runner as the exported ABI.
pub fn guidedSaturateWithAllocator(h: *EGraphHandle, rules: []const EGraphRewrite, costs: []const f64, roots: []const u32, config: EGraphGuidedConfig) !EGraphGuidedReport {
    for (costs) |cost| if (!std.math.isFinite(cost) or cost < 0) return error.InvalidArgs;
    if (!std.math.isFinite(config.prune_cost_factor) or config.prune_cost_factor < 0 or
        !std.math.isFinite(config.max_cost_ratio) or config.max_cost_ratio < 0) return error.InvalidArgs;
    for (roots) |id| if (id >= h.egraph.slab_len) return error.InvalidArgs;
    var arena = std.heap.ArenaAllocator.init(h.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const rewrites = try a.alloc(pattern_mod.Rewrite(DynNode, NoAnalysis), rules.len);
    const budgets = try a.alloc(schedule_mod.GuidedRuleBudget, rules.len);
    for (rules, 0..) |rule, ri| {
        const lp = rule.lhs orelse return error.InvalidArgs;
        const rp = rule.rhs orelse return error.InvalidArgs;
        if (rule.name == null and rule.name_len != 0) return error.InvalidArgs;
        const priority = std.math.cast(i16, rule.priority) orelse return error.InvalidArgs;
        const lhs = try nativePattern(a, lp[0..rule.num_lhs]);
        const rhs = try nativePattern(a, rp[0..rule.num_rhs]);
        if (rhs.vars & ~lhs.vars != 0) return error.InvalidArgs;
        const name = if (rule.name) |p| p[0..rule.name_len] else "c-guided";
        rewrites[ri] = .init(name, lhs.pattern, rhs.pattern);
        budgets[ri] = .{ .priority = priority, .max_matches_per_iter = if (rule.max_matches_per_iter == 0) config.default_max_matches_per_iter else rule.max_matches_per_iter, .max_cost_ratio = config.max_cost_ratio };
    }
    const pinned = try a.alloc(Id, roots.len);
    for (roots, 0..) |r, ri| pinned[ri] = @enumFromInt(r);
    const cf = TableCost{ .costs = costs };
    const runner = runner_mod.GuidedRunner(DynNode, NoAnalysis, TableCost).init(&cf, .{
        .iter_limit = config.iter_limit,
        .node_limit = config.node_limit,
        .beam_width = config.beam_width,
        .keep_top_k_per_class = config.keep_top_k_per_class,
        .prune_cost_factor = config.prune_cost_factor,
        .preserve_roots = pinned,
    });
    const report = try runner.run(&h.egraph, rewrites, budgets);
    return .{ .stop_reason = @intFromEnum(report.stop_reason), .search_limited = @intFromBool(report.search_limited), .iterations = report.iterations, .total_matches = report.total_matches, .total_merges = report.total_merges, .nodes_pruned = report.nodes_pruned, .compacted_bytes = report.compacted_bytes, .peak_nodes = report.peak_nodes, .final_nodes = report.final_nodes, .final_classes = report.final_classes };
}
fn nativeStatus(err: anyerror) c_int {
    return switch (err) {
        error.InvalidArgs => EGRAPH_ERR_INVALID_ARGS,
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INTERNAL,
    };
}
pub export fn egraph_guided_config_default(out: ?*EGraphGuidedConfig) callconv(.c) void {
    if (out) |p| p.* = .{};
}
pub export fn egraph_guided_saturate(handle: ?*EGraphHandle, rules: ?[*]const EGraphRewrite, num_rules: usize, op_costs: ?[*]const f64, num_costs: usize, roots: ?[*]const u32, num_roots: usize, config: ?*const EGraphGuidedConfig, out: ?*EGraphGuidedReport) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const report = out orelse return EGRAPH_ERR_INVALID_ARGS;
    if ((num_rules != 0 and rules == null) or (num_costs != 0 and op_costs == null) or (num_roots != 0 and roots == null)) return EGRAPH_ERR_INVALID_ARGS;
    const rule_slice: []const EGraphRewrite = if (rules) |p| p[0..num_rules] else &.{};
    const cost_slice: []const f64 = if (op_costs) |p| p[0..num_costs] else &.{};
    const root_slice: []const u32 = if (roots) |p| p[0..num_roots] else &.{};
    report.* = guidedSaturateWithAllocator(h, rule_slice, cost_slice, root_slice, if (config) |p| p.* else .{}) catch |err| return nativeStatus(err);
    return EGRAPH_OK;
}

pub const EGraphSlotPair = extern struct { key: u32, value: u32 };
pub const EGraphSlottedApplied = extern struct { id: u32 = EGRAPH_INVALID_ID, slots: ?[*]const EGraphSlotPair = null, num_slots: usize = 0 };
pub const EGraphSlottedHandle = struct { allocator: Allocator, egraph: slotted_mod.SlottedEGraph };
pub fn createSlottedHandle(allocator: Allocator) Allocator.Error!*EGraphSlottedHandle {
    const h = try allocator.create(EGraphSlottedHandle);
    h.* = .{ .allocator = allocator, .egraph = .init(allocator) };
    return h;
}
pub fn destroySlottedHandle(h: *EGraphSlottedHandle) void {
    const a = h.allocator;
    h.egraph.deinit();
    a.destroy(h);
}
pub fn loadSlottedWithAllocator(allocator: Allocator, bytes: []const u8) !*EGraphSlottedHandle {
    var graph = try snap.loadSlottedSnapshot(allocator, bytes);
    errdefer graph.deinit();
    const h = try allocator.create(EGraphSlottedHandle);
    h.* = .{ .allocator = allocator, .egraph = graph };
    return h;
}
fn appliedFromNative(allocator: Allocator, h: *const EGraphSlottedHandle, view: EGraphSlottedApplied) !slotted_mod.AppliedId {
    if (view.id >= h.egraph.uf.items.len or view.num_slots > 65_535 or (view.num_slots != 0 and view.slots == null)) return error.InvalidArgs;
    const pairs = try allocator.alloc(slotted_mod.SlotPair, view.num_slots);
    if (view.slots) |raw| {
        for (raw[0..view.num_slots], 0..) |p, i| {
            if (p.key >= slotted_mod.Slot.binder_base or p.value >= slotted_mod.Slot.binder_base) return error.InvalidArgs;
            pairs[i] = .{ .key = @enumFromInt(p.key), .val = @enumFromInt(p.value) };
        }
    }
    std.mem.sort(slotted_mod.SlotPair, pairs, {}, struct {
        fn less(_: void, l: slotted_mod.SlotPair, r: slotted_mod.SlotPair) bool {
            return @intFromEnum(l.key) < @intFromEnum(r.key);
        }
    }.less);
    for (pairs, 0..) |p, i| if (i != 0 and p.key == pairs[i - 1].key) return error.InvalidArgs;
    const cls = &h.egraph.classes.items[view.id];
    if (cls.alive) {
        if (pairs.len != cls.public_slots.len) return error.InvalidArgs;
        for (pairs, 0..) |p, i| if (@intFromEnum(p.key) != i) return error.InvalidArgs;
    }
    return .{ .id = @enumFromInt(view.id), .slots = .{ .pairs = pairs } };
}
fn transferApplied(app: slotted_mod.AppliedId) EGraphSlottedApplied {
    comptime {
        std.debug.assert(@sizeOf(EGraphSlotPair) == @sizeOf(slotted_mod.SlotPair));
        std.debug.assert(@alignOf(EGraphSlotPair) == @alignOf(slotted_mod.SlotPair));
    }
    return .{ .id = @intFromEnum(app.id), .slots = if (app.slots.pairs.len == 0) null else @ptrCast(app.slots.pairs.ptr), .num_slots = app.slots.pairs.len };
}
pub fn addSlottedWithAllocator(h: *EGraphSlottedHandle, op: u32, payload: i64, binders: []const u32, slots: []const u32, children: []const EGraphSlottedApplied) !EGraphSlottedApplied {
    if (binders.len > 4096 or slots.len > 65_535 or children.len > 64) return error.InvalidArgs;
    var arena = std.heap.ArenaAllocator.init(h.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bs = try a.alloc(slotted_mod.Slot, binders.len);
    for (binders, 0..) |b, i| {
        if (b >= slotted_mod.Slot.binder_base or std.mem.indexOfScalar(u32, binders[0..i], b) != null) return error.InvalidArgs;
        bs[i] = @enumFromInt(b);
    }
    const ss = try a.alloc(slotted_mod.Slot, slots.len);
    for (slots, 0..) |s, i| {
        if (s >= slotted_mod.Slot.binder_base) return error.InvalidArgs;
        ss[i] = @enumFromInt(s);
    }
    const chs = try a.alloc(slotted_mod.AppliedId, children.len);
    for (children, 0..) |c, i| chs[i] = try appliedFromNative(a, h, c);
    return transferApplied(try h.egraph.add(.{ .op = op, .payload = payload, .binders = bs, .direct_slots = ss, .children = chs }));
}
pub fn freeSlottedAppliedWithAllocator(h: *EGraphSlottedHandle, app: *EGraphSlottedApplied) void {
    if (app.slots) |ptr| if (app.num_slots != 0) h.allocator.free(@as([*]slotted_mod.SlotPair, @ptrCast(@constCast(ptr)))[0..app.num_slots]);
    app.* = .{};
}
pub export fn egraph_slotted_new() callconv(.c) ?*EGraphSlottedHandle {
    return createSlottedHandle(defaultAllocator()) catch null;
}
pub export fn egraph_slotted_free(handle: ?*EGraphSlottedHandle) callconv(.c) void {
    if (handle) |h| destroySlottedHandle(h);
}
pub export fn egraph_slotted_applied_free(handle: ?*EGraphSlottedHandle, app: ?*EGraphSlottedApplied) callconv(.c) void {
    const h = handle orelse return;
    const out = app orelse return;
    freeSlottedAppliedWithAllocator(h, out);
}
pub export fn egraph_slotted_add(handle: ?*EGraphSlottedHandle, op: u32, payload: i64, binders: ?[*]const u32, num_binders: usize, slots: ?[*]const u32, num_slots: usize, children: ?[*]const EGraphSlottedApplied, num_children: usize, out: ?*EGraphSlottedApplied) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const result = out orelse return EGRAPH_ERR_INVALID_ARGS;
    if ((num_binders != 0 and binders == null) or (num_slots != 0 and slots == null) or (num_children != 0 and children == null)) return EGRAPH_ERR_INVALID_ARGS;
    result.* = addSlottedWithAllocator(h, op, payload, if (binders) |p| p[0..num_binders] else &.{}, if (slots) |p| p[0..num_slots] else &.{}, if (children) |p| p[0..num_children] else &.{}) catch |err| return nativeStatus(err);
    return EGRAPH_OK;
}
pub export fn egraph_slotted_find(handle: ?*const EGraphSlottedHandle, input: ?*const EGraphSlottedApplied, out: ?*EGraphSlottedApplied) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const view = input orelse return EGRAPH_ERR_INVALID_ARGS;
    const result = out orelse return EGRAPH_ERR_INVALID_ARGS;
    var arena = std.heap.ArenaAllocator.init(h.allocator);
    defer arena.deinit();
    const app = appliedFromNative(arena.allocator(), h, view.*) catch |err| return nativeStatus(err);
    result.* = transferApplied(h.egraph.findApplied(app) catch |err| return nativeStatus(err));
    return EGRAPH_OK;
}
pub export fn egraph_slotted_union(handle: ?*EGraphSlottedHandle, a: ?*const EGraphSlottedApplied, b: ?*const EGraphSlottedApplied, changed: ?*c_int) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const av = a orelse return EGRAPH_ERR_INVALID_ARGS;
    const bv = b orelse return EGRAPH_ERR_INVALID_ARGS;
    var arena = std.heap.ArenaAllocator.init(h.allocator);
    defer arena.deinit();
    const aa = appliedFromNative(arena.allocator(), h, av.*) catch |err| return nativeStatus(err);
    const bb = appliedFromNative(arena.allocator(), h, bv.*) catch |err| return nativeStatus(err);
    const merged = h.egraph.unionApplied(aa, bb) catch |err| return nativeStatus(err);
    if (changed) |p| p.* = @intFromBool(merged);
    return EGRAPH_OK;
}
pub export fn egraph_slotted_equiv(handle: ?*const EGraphSlottedHandle, a: ?*const EGraphSlottedApplied, b: ?*const EGraphSlottedApplied, equivalent: ?*c_int) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const av = a orelse return EGRAPH_ERR_INVALID_ARGS;
    const bv = b orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = equivalent orelse return EGRAPH_ERR_INVALID_ARGS;
    var arena = std.heap.ArenaAllocator.init(h.allocator);
    defer arena.deinit();
    const aa = appliedFromNative(arena.allocator(), h, av.*) catch |err| return nativeStatus(err);
    const bb = appliedFromNative(arena.allocator(), h, bv.*) catch |err| return nativeStatus(err);
    out.* = @intFromBool(h.egraph.areEquiv(aa, bb) catch |err| return nativeStatus(err));
    return EGRAPH_OK;
}
pub export fn egraph_slotted_rebuild(handle: ?*EGraphSlottedHandle, merges: ?*usize) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const count = h.egraph.rebuild() catch |err| return nativeStatus(err);
    if (merges) |p| p.* = count;
    return EGRAPH_OK;
}
pub export fn egraph_slotted_node_count(handle: ?*const EGraphSlottedHandle) callconv(.c) usize {
    return if (handle) |h| h.egraph.nodeCount() else 0;
}
pub export fn egraph_slotted_save_snapshot(handle: ?*const EGraphSlottedHandle, out_bytes: ?*?[*]u8, out_len: ?*usize) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const bytes = out_bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    const len = out_len orelse return EGRAPH_ERR_INVALID_ARGS;
    bytes.* = null;
    len.* = 0;
    const encoded = snap.saveSlottedSnapshot(h.allocator, &h.egraph) catch |err| return nativeStatus(err);
    bytes.* = encoded.ptr;
    len.* = encoded.len;
    return EGRAPH_OK;
}
pub export fn egraph_slotted_load_snapshot(bytes: ?[*]const u8, len: usize, out_handle: ?*?*EGraphSlottedHandle) callconv(.c) c_int {
    const input = bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_handle orelse return EGRAPH_ERR_INVALID_ARGS;
    out.* = null;
    out.* = loadSlottedWithAllocator(defaultAllocator(), input[0..len]) catch |err| return if (err == error.OutOfMemory) EGRAPH_ERR_OUT_OF_MEMORY else EGRAPH_ERR_INVALID_SNAPSHOT;
    return EGRAPH_OK;
}

pub const EGraphPeakMemoryConfig = extern struct {
    memory_budget: u64 = std.math.maxInt(u64),
    num_streams: usize = 1,
    max_vertices: usize = 4096,
    max_states: usize = 200_000,
    max_choice_branches: usize = 100_000,
    allow_in_place: c_int = 1,
    num_threads: usize = 1,
};

pub const EGraphPeakMemoryResult = extern struct {
    nodes: ?[*]EGraphNode = null,
    num_nodes: usize = 0,
    roots: ?[*]u32 = null,
    num_roots: usize = 0,
    schedule: ?[*]u32 = null,
    starts: ?[*]f64 = null,
    finishes: ?[*]f64 = null,
    streams: ?[*]u8 = null,
    alias_inputs: ?[*]i32 = null,
    total_cost: f64 = 0.0,
    makespan: f64 = 0.0,
    peak_bytes: u64 = 0,
    treewidth: usize = 0,
    search_states: usize = 0,
    is_exact: c_int = 0,
};

const PeakTableCost = struct {
    pub const Cost = f64;
    costs: []const f64,
    outputs: []const u64,
    scratches: []const u64,
    aliases: []const i32,
    pub fn nodeCost(self: *const @This(), node: *const DynNode) f64 {
        const idx: usize = node.op;
        return if (idx < self.costs.len) self.costs[idx] else 1.0;
    }
    pub fn outputBytes(self: *const @This(), node: *const DynNode) u64 {
        const idx: usize = node.op;
        return if (idx < self.outputs.len) self.outputs[idx] else 0;
    }
    pub fn scratchBytes(self: *const @This(), node: *const DynNode) u64 {
        const idx: usize = node.op;
        return if (idx < self.scratches.len) self.scratches[idx] else 0;
    }
    pub fn aliasInput(self: *const @This(), node: *const DynNode) ?u32 {
        const idx: usize = node.op;
        if (idx >= self.aliases.len) return null;
        const raw = self.aliases[idx];
        return if (raw >= 0) @intCast(raw) else null;
    }
};

pub fn freePeakMemoryResultWithAllocator(allocator: Allocator, result: *EGraphPeakMemoryResult) void {
    if (result.nodes) |p| if (result.num_nodes > 0) allocator.free(p[0..result.num_nodes]);
    if (result.roots) |p| if (result.num_roots > 0) allocator.free(p[0..result.num_roots]);
    if (result.schedule) |p| if (result.num_nodes > 0) allocator.free(p[0..result.num_nodes]);
    if (result.starts) |p| if (result.num_nodes > 0) allocator.free(p[0..result.num_nodes]);
    if (result.finishes) |p| if (result.num_nodes > 0) allocator.free(p[0..result.num_nodes]);
    if (result.streams) |p| if (result.num_nodes > 0) allocator.free(p[0..result.num_nodes]);
    if (result.alias_inputs) |p| if (result.num_nodes > 0) allocator.free(p[0..result.num_nodes]);
    result.* = .{};
}

pub fn extractPeakMemoryWithAllocator(
    allocator: Allocator,
    h: *const EGraphHandle,
    roots: []const u32,
    op_costs: []const f64,
    op_output_bytes: []const u64,
    op_scratch_bytes: []const u64,
    op_alias_inputs: []const i32,
    config: EGraphPeakMemoryConfig,
) !EGraphPeakMemoryResult {
    if (roots.len == 0 or config.num_streams == 0 or config.num_streams > 8 or config.max_vertices == 0) return error.InvalidArgs;
    for (op_costs) |c| if (!std.math.isFinite(c) or c < 0.0) return error.InvalidArgs;
    for (op_alias_inputs) |a| if (a < -1 or a > 3) return error.InvalidArgs;
    for (roots) |r| if (r >= h.egraph.slab_len) return error.InvalidArgs;

    const id_roots = try allocator.alloc(Id, roots.len);
    defer allocator.free(id_roots);
    for (roots, 0..) |r, i| id_roots[i] = @enumFromInt(r);

    const cf = PeakTableCost{
        .costs = op_costs,
        .outputs = op_output_bytes,
        .scratches = op_scratch_bytes,
        .aliases = op_alias_inputs,
    };

    if (config.num_streams == 1) {
        var res = try optimal_mod.extractPeakMemoryOptimal(
            DynNode,
            NoAnalysis,
            PeakTableCost,
            allocator,
            &h.egraph,
            &cf,
            id_roots,
            .{
                .memory_budget = config.memory_budget,
                .max_vertices = config.max_vertices,
                .max_states = config.max_states,
                .max_choice_branches = config.max_choice_branches,
                .allow_in_place = config.allow_in_place != 0,
            },
        );
        defer res.deinit(allocator);

        const n = res.dag.nodes.items.len;
        const packed_dag = try packDagNodesAndRoots(allocator, &res.dag);
        errdefer {
            if (packed_dag.nodes) |p| if (packed_dag.num_nodes > 0) allocator.free(p[0..packed_dag.num_nodes]);
            if (packed_dag.roots) |p| if (packed_dag.num_roots > 0) allocator.free(p[0..packed_dag.num_roots]);
        }
        const schedule = try allocator.alloc(u32, n);
        errdefer allocator.free(schedule);
        const starts = try allocator.alloc(f64, n);
        errdefer allocator.free(starts);
        const finishes = try allocator.alloc(f64, n);
        errdefer allocator.free(finishes);
        const streams = try allocator.alloc(u8, n);
        errdefer allocator.free(streams);
        const alias_inputs = try allocator.alloc(i32, n);
        errdefer allocator.free(alias_inputs);

        var t: f64 = 0.0;
        for (res.schedule, 0..) |nid, step| {
            const idx = nid.index();
            schedule[step] = @intFromEnum(nid);
            const dur = cf.nodeCost(&res.dag.nodes.items[idx]);
            starts[idx] = t;
            t += dur;
            finishes[idx] = t;
            streams[idx] = 0;
        }
        for (res.alias_inputs, 0..) |opt, i| alias_inputs[i] = if (opt) |v| @intCast(v) else -1;

        return .{
            .nodes = packed_dag.nodes,
            .num_nodes = packed_dag.num_nodes,
            .roots = packed_dag.roots,
            .num_roots = packed_dag.num_roots,
            .schedule = if (n > 0) schedule.ptr else null,
            .starts = if (n > 0) starts.ptr else null,
            .finishes = if (n > 0) finishes.ptr else null,
            .streams = if (n > 0) streams.ptr else null,
            .alias_inputs = if (n > 0) alias_inputs.ptr else null,
            .total_cost = res.cost,
            .makespan = t,
            .peak_bytes = res.peak_bytes,
            .treewidth = res.treewidth,
            .search_states = res.search_states,
            .is_exact = if (res.is_exact) 1 else 0,
        };
    }

    var pool_opt: ?*parallel_mod.ParallelPool = null;
    if (config.num_threads > 1) {
        pool_opt = try parallel_mod.ParallelPool.init(allocator, config.num_threads);
    }
    defer if (pool_opt) |p| p.deinit();

    var res = try stream_mod.extractConcurrentPeakMemoryOptimal(
        DynNode,
        NoAnalysis,
        PeakTableCost,
        allocator,
        &h.egraph,
        &cf,
        id_roots,
        .{
            .memory_budget = config.memory_budget,
            .num_streams = config.num_streams,
            .max_vertices = config.max_vertices,
            .max_states = config.max_states,
            .max_choice_branches = config.max_choice_branches,
            .allow_in_place = config.allow_in_place != 0,
            .pool = pool_opt,
        },
    );
    defer res.deinit(allocator);

    const n = res.dag.nodes.items.len;
    const packed_dag = try packDagNodesAndRoots(allocator, &res.dag);
    errdefer {
        if (packed_dag.nodes) |p| if (packed_dag.num_nodes > 0) allocator.free(p[0..packed_dag.num_nodes]);
        if (packed_dag.roots) |p| if (packed_dag.num_roots > 0) allocator.free(p[0..packed_dag.num_roots]);
    }
    const schedule = try allocator.alloc(u32, n);
    errdefer allocator.free(schedule);
    const starts = try allocator.alloc(f64, n);
    errdefer allocator.free(starts);
    const finishes = try allocator.alloc(f64, n);
    errdefer allocator.free(finishes);
    const streams = try allocator.alloc(u8, n);
    errdefer allocator.free(streams);
    const alias_inputs = try allocator.alloc(i32, n);
    errdefer allocator.free(alias_inputs);

    for (res.schedule, 0..) |nid, i| schedule[i] = @intFromEnum(nid);
    @memcpy(starts, res.starts);
    @memcpy(finishes, res.finishes);
    @memcpy(streams, res.streams);
    for (res.alias_inputs, 0..) |opt, i| alias_inputs[i] = if (opt) |v| @intCast(v) else -1;

    return .{
        .nodes = packed_dag.nodes,
        .num_nodes = packed_dag.num_nodes,
        .roots = packed_dag.roots,
        .num_roots = packed_dag.num_roots,
        .schedule = if (n > 0) schedule.ptr else null,
        .starts = if (n > 0) starts.ptr else null,
        .finishes = if (n > 0) finishes.ptr else null,
        .streams = if (n > 0) streams.ptr else null,
        .alias_inputs = if (n > 0) alias_inputs.ptr else null,
        .total_cost = res.cost,
        .makespan = res.makespan,
        .peak_bytes = res.peak_bytes,
        .treewidth = res.treewidth,
        .search_states = res.search_states,
        .is_exact = if (res.is_exact) 1 else 0,
    };
}

pub export fn egraph_peak_memory_config_default(out: ?*EGraphPeakMemoryConfig) callconv(.c) void {
    if (out) |p| p.* = .{};
}

pub export fn egraph_extract_peak_memory(
    handle: ?*const EGraphHandle,
    roots: ?[*]const u32,
    num_roots: usize,
    op_costs: ?[*]const f64,
    op_output_bytes: ?[*]const u64,
    op_scratch_bytes: ?[*]const u64,
    op_alias_inputs: ?[*]const i32,
    num_ops: usize,
    config: ?*const EGraphPeakMemoryConfig,
    out_result: ?*EGraphPeakMemoryResult,
) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_result orelse return EGRAPH_ERR_INVALID_ARGS;
    out.* = .{};
    if (num_roots == 0 or roots == null) return EGRAPH_ERR_INVALID_ARGS;
    if (num_ops != 0 and (op_costs == null or op_output_bytes == null)) return EGRAPH_ERR_INVALID_ARGS;
    const costs: []const f64 = if (op_costs) |p| p[0..num_ops] else &.{};
    const outputs: []const u64 = if (op_output_bytes) |p| p[0..num_ops] else &.{};
    const scratches: []const u64 = if (op_scratch_bytes) |p| p[0..num_ops] else &.{};
    const aliases: []const i32 = if (op_alias_inputs) |p| p[0..num_ops] else &.{};
    out.* = extractPeakMemoryWithAllocator(
        defaultAllocator(),
        h,
        roots.?[0..num_roots],
        costs,
        outputs,
        scratches,
        aliases,
        if (config) |p| p.* else .{},
    ) catch |err| return switch (err) {
        error.InvalidArgs, error.InvalidStreams, error.InvalidCost, error.InvalidMemoryModel, error.InvalidGraph => EGRAPH_ERR_INVALID_ARGS,
        error.InfeasibleBudget => EGRAPH_ERR_INFEASIBLE_BUDGET,
        error.SearchLimitExceeded => EGRAPH_ERR_SEARCH_LIMIT,
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INTERNAL,
    };
    return EGRAPH_OK;
}

pub export fn egraph_peak_memory_result_free(result: ?*EGraphPeakMemoryResult) callconv(.c) void {
    const r = result orelse return;
    freePeakMemoryResultWithAllocator(defaultAllocator(), r);
}

// ============================================================================
// G17: Generalized Associative-Commutative (AC) E-Graph C99 ABI
// ============================================================================

pub const EGraphAcHandle = struct {
    allocator: Allocator,
    ac: ac_mod.AcEGraph,
};

pub const EGraphAcNode = extern struct {
    op: u16 = 0,
    is_fused_ac: u8 = 0,
    _pad: u8 = 0,
    child_start: u32 = 0,
    child_len: u32 = 0,
    _pad2: u32 = 0,
    payload: i64 = 0,
};

pub const EGraphAcExtractResult = extern struct {
    nodes: ?[*]EGraphAcNode = null,
    num_nodes: usize = 0,
    child_pool: ?[*]u32 = null,
    num_child_pool: usize = 0,
    roots: ?[*]u32 = null,
    num_roots: usize = 0,
    total_cost: f64 = 0.0,
    max_depth: u32 = 0,
    _pad: u32 = 0,
    fused_ac_nodes: usize = 0,
    binary_ac_nodes: usize = 0,
    is_exact: c_int = 0,
};

pub fn createAcHandle(allocator: Allocator) Allocator.Error!*EGraphAcHandle {
    const h = try allocator.create(EGraphAcHandle);
    h.* = .{
        .allocator = allocator,
        .ac = ac_mod.AcEGraph.init(allocator),
    };
    return h;
}

pub fn destroyAcHandle(h: *EGraphAcHandle) void {
    const alloc = h.allocator;
    h.ac.deinit();
    alloc.destroy(h);
}

pub fn freeAcExtractResultWithAllocator(allocator: Allocator, r: *EGraphAcExtractResult) void {
    if (r.nodes) |p| if (r.num_nodes > 0) allocator.free(p[0..r.num_nodes]);
    if (r.child_pool) |p| if (r.num_child_pool > 0) allocator.free(p[0..r.num_child_pool]);
    if (r.roots) |p| if (r.num_roots > 0) allocator.free(p[0..r.num_roots]);
    r.* = .{};
}

pub fn extractAcOptimalWithAllocator(
    allocator: Allocator,
    h: *const EGraphAcHandle,
    roots: []const u32,
    op_costs: []const f64,
    fused_op_costs: []const f64,
    max_fused_arity: u32,
) !EGraphAcExtractResult {
    if (roots.len == 0) return error.InvalidArgs;
    const id_roots = try allocator.alloc(Id, roots.len);
    defer allocator.free(id_roots);
    for (roots, 0..) |r, i| id_roots[i] = @enumFromInt(r);

    const cf = ac_mod.AcTableCost{
        .op_costs = op_costs,
        .fused_op_costs = fused_op_costs,
        .max_fused_arity = max_fused_arity,
    };
    var res = try ac_mod.extractAcOptimal(allocator, &h.ac, &cf, id_roots, .{});
    defer res.deinit(allocator);

    const out_nodes = try allocator.alloc(EGraphAcNode, res.nodes.len);
    errdefer allocator.free(out_nodes);
    for (res.nodes, 0..) |n, i| {
        out_nodes[i] = .{
            .op = n.op,
            .is_fused_ac = if (n.is_fused_ac) 1 else 0,
            .child_start = n.child_start,
            .child_len = n.child_len,
            .payload = n.payload,
        };
    }
    const out_pool = try allocator.alloc(u32, res.child_pool.len);
    errdefer allocator.free(out_pool);
    for (res.child_pool, 0..) |cid, i| out_pool[i] = @intFromEnum(cid);

    const out_roots = try allocator.alloc(u32, res.roots.len);
    for (res.roots, 0..) |rid, i| out_roots[i] = @intFromEnum(rid);

    return .{
        .nodes = if (out_nodes.len > 0) out_nodes.ptr else null,
        .num_nodes = out_nodes.len,
        .child_pool = if (out_pool.len > 0) out_pool.ptr else null,
        .num_child_pool = out_pool.len,
        .roots = if (out_roots.len > 0) out_roots.ptr else null,
        .num_roots = out_roots.len,
        .total_cost = res.total_cost,
        .max_depth = res.max_depth,
        .fused_ac_nodes = res.fused_ac_nodes,
        .binary_ac_nodes = res.binary_ac_nodes,
        .is_exact = if (res.is_exact) 1 else 0,
    };
}

pub export fn egraph_ac_new() callconv(.c) ?*EGraphAcHandle {
    return createAcHandle(defaultAllocator()) catch null;
}

pub export fn egraph_ac_free(handle: ?*EGraphAcHandle) callconv(.c) void {
    const h = handle orelse return;
    destroyAcHandle(h);
}

pub export fn egraph_ac_register_op(
    handle: ?*EGraphAcHandle,
    op: u16,
    identity_id: u32,
    absorber_id: u32,
    idempotent: c_int,
) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    h.ac.registerAc(.{
        .op = op,
        .identity = if (identity_id == EGRAPH_INVALID_ID) null else @enumFromInt(identity_id),
        .absorber = if (absorber_id == EGRAPH_INVALID_ID) null else @enumFromInt(absorber_id),
        .idempotent = idempotent != 0,
    }) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
    };
    return EGRAPH_OK;
}

pub export fn egraph_ac_add(
    handle: ?*EGraphAcHandle,
    op: u16,
    payload: i64,
    children: ?[*]const u32,
    num_children: usize,
) callconv(.c) u32 {
    const h = handle orelse return EGRAPH_INVALID_ID;
    if (num_children > 0 and children == null) return EGRAPH_INVALID_ID;
    var stack_buf: [16]Id = undefined;
    var heap_buf: ?[]Id = null;
    defer if (heap_buf) |b| h.allocator.free(b);
    const slice: []Id = if (num_children <= stack_buf.len)
        stack_buf[0..num_children]
    else blk: {
        const b = h.allocator.alloc(Id, num_children) catch return EGRAPH_INVALID_ID;
        heap_buf = b;
        break :blk b;
    };
    for (0..num_children) |i| slice[i] = @enumFromInt(children.?[i]);
    const id = h.ac.add(op, payload, slice) catch return EGRAPH_INVALID_ID;
    return @intFromEnum(id);
}

pub export fn egraph_ac_add_ac(
    handle: ?*EGraphAcHandle,
    op: u16,
    args: ?[*]const u32,
    num_args: usize,
) callconv(.c) u32 {
    const h = handle orelse return EGRAPH_INVALID_ID;
    if (num_args > 0 and args == null) return EGRAPH_INVALID_ID;
    var stack_buf: [32]Id = undefined;
    var heap_buf: ?[]Id = null;
    defer if (heap_buf) |b| h.allocator.free(b);
    const slice: []Id = if (num_args <= stack_buf.len)
        stack_buf[0..num_args]
    else blk: {
        const b = h.allocator.alloc(Id, num_args) catch return EGRAPH_INVALID_ID;
        heap_buf = b;
        break :blk b;
    };
    for (0..num_args) |i| slice[i] = @enumFromInt(args.?[i]);
    const id = h.ac.addAc(op, slice) catch return EGRAPH_INVALID_ID;
    return @intFromEnum(id);
}

pub export fn egraph_ac_union(handle: ?*EGraphAcHandle, a: u32, b: u32) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const merged = h.ac.union_(@enumFromInt(a), @enumFromInt(b)) catch |err| return switch (err) {
        error.InvalidClass => EGRAPH_ERR_INVALID_ARGS,
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INTERNAL,
    };
    return if (merged) 1 else 0;
}

pub export fn egraph_ac_find(handle: ?*const EGraphAcHandle, id: u32) callconv(.c) u32 {
    const h = handle orelse return EGRAPH_INVALID_ID;
    if (id >= h.ac.classes.items.len) return EGRAPH_INVALID_ID;
    return @intFromEnum(h.ac.find(@enumFromInt(id)));
}

pub export fn egraph_ac_rebuild(handle: ?*EGraphAcHandle) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const merges = h.ac.rebuild() catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INTERNAL,
    };
    return @intCast(@min(merges, @as(usize, std.math.maxInt(c_int))));
}

pub export fn egraph_ac_node_count(handle: ?*const EGraphAcHandle) callconv(.c) usize {
    const h = handle orelse return 0;
    return h.ac.nodeCount();
}

pub export fn egraph_ac_class_count(handle: ?*const EGraphAcHandle) callconv(.c) usize {
    const h = handle orelse return 0;
    return h.ac.classCount();
}

pub export fn egraph_ac_extract_optimal(
    handle: ?*const EGraphAcHandle,
    roots: ?[*]const u32,
    num_roots: usize,
    op_costs: ?[*]const f64,
    fused_op_costs: ?[*]const f64,
    max_fused_arity: u32,
    num_ops: usize,
    out_result: ?*EGraphAcExtractResult,
) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_result orelse return EGRAPH_ERR_INVALID_ARGS;
    out.* = .{};
    if (num_roots == 0 or roots == null) return EGRAPH_ERR_INVALID_ARGS;
    if (num_ops > 0 and op_costs == null) return EGRAPH_ERR_INVALID_ARGS;
    const costs: []const f64 = if (op_costs) |p| p[0..num_ops] else &.{};
    const fused: []const f64 = if (fused_op_costs) |p| p[0..num_ops] else &.{};
    out.* = extractAcOptimalWithAllocator(
        defaultAllocator(),
        h,
        roots.?[0..num_roots],
        costs,
        fused,
        max_fused_arity,
    ) catch |err| return switch (err) {
        error.InvalidArgs, error.InvalidClass => EGRAPH_ERR_INVALID_ARGS,
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INTERNAL,
    };
    return EGRAPH_OK;
}

pub export fn egraph_ac_extract_result_free(result: ?*EGraphAcExtractResult) callconv(.c) void {
    const r = result orelse return;
    freeAcExtractResultWithAllocator(defaultAllocator(), r);
}

// ============================================================================
// G18: Zero-Trust EGPRF01/EGPRF02 Proof Certificate C99 Verification ABI
// ============================================================================

pub const EGraphProofVerifyReport = extern struct {
    version: u32 = 0,
    lhs_term: u32 = 0,
    rhs_term: u32 = 0,
    _pad: u32 = 0,
    terms_checked: usize = 0,
    steps_checked: usize = 0,
    cong_steps: usize = 0,
    rule_steps: usize = 0,
    ac_steps: usize = 0,
    alpha_steps: usize = 0,
};

pub fn verifyProofCertWithAllocator(allocator: Allocator, bytes: []const u8) proof_verifier_mod.VerifyError!EGraphProofVerifyReport {
    const vr = try proof_verifier_mod.verifyProofBytes(allocator, bytes, &.{});
    return .{
        .version = vr.version,
        .lhs_term = vr.lhs_term,
        .rhs_term = vr.rhs_term,
        .terms_checked = vr.terms_checked,
        .steps_checked = vr.steps_checked,
        .cong_steps = vr.cong_steps_checked,
        .rule_steps = vr.rule_steps_checked,
        .ac_steps = vr.ac_steps_checked,
        .alpha_steps = vr.alpha_steps_checked,
    };
}

pub export fn egraph_verify_proof_cert(
    bytes: ?[*]const u8,
    len: usize,
    out_report: ?*EGraphProofVerifyReport,
) callconv(.c) c_int {
    if (bytes == null or len == 0) return EGRAPH_ERR_INVALID_ARGS;
    if (out_report) |r| r.* = .{};
    const rep = verifyProofCertWithAllocator(defaultAllocator(), bytes.?[0..len]) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INVALID_PROOF,
    };
    if (out_report) |r| r.* = rep;
    return EGRAPH_OK;
}

// ============================================================================
// G19: Zero-Dependency C99 Relational Database, Adaptive FreeJoin & Lattice ABI
// ============================================================================

pub const EGRAPH_REL_MERGE_OVERWRITE: u8 = 0;
pub const EGRAPH_REL_MERGE_KEEP_OLD: u8 = 1;
pub const EGRAPH_REL_MERGE_MIN: u8 = 2;
pub const EGRAPH_REL_MERGE_MAX: u8 = 3;
pub const EGRAPH_REL_MERGE_SUM_SAT: u8 = 4;
pub const EGRAPH_REL_MERGE_BIT_OR: u8 = 5;
pub const EGRAPH_REL_MERGE_BIT_AND: u8 = 6;
pub const EGRAPH_REL_MERGE_UNION_VAL: u8 = 7;
pub const EGRAPH_REL_MERGE_INTERVAL_MEET: u8 = 8;
pub const EGRAPH_REL_MERGE_INTERVAL_JOIN: u8 = 9;
pub const EGRAPH_REL_MERGE_CUSTOM: u8 = 10;

pub const EGraphRelMergeFn = ?*const fn (user_ctx: ?*anyopaque, old_val: u32, new_val: u32) callconv(.c) u32;
pub const EGraphRelRowCallback = ?*const fn (user_ctx: ?*anyopaque, bindings: [*]const u32, num_vars: usize) callconv(.c) void;

pub const EGraphRelTerm = extern struct {
    is_const: u8 = 0,
    var_idx: u8 = 0,
    _pad: u16 = 0,
    const_val: u32 = 0,
};

pub const EGraphRelAtom = extern struct {
    table_id: u32 = 0,
    num_terms: u32 = 0,
    terms: ?[*]const EGraphRelTerm = null,
};

pub const EGraphRelFilter = extern struct {
    op: u8 = 0,
    lhs_var: u8 = 0,
    rhs_var: u8 = 0,
    _pad: u8 = 0,
};

pub const EGraphRelActionTerm = extern struct {
    kind: u8 = 0,
    v0: u8 = 0,
    v1: u8 = 0,
    _pad: u8 = 0,
    const_val: u32 = 0,
};

pub const EGraphRelRule = extern struct {
    num_atoms: u32 = 0,
    atoms: ?[*]const EGraphRelAtom = null,
    num_filters: u32 = 0,
    filters: ?[*]const EGraphRelFilter = null,
    num_not_in: u32 = 0,
    not_in: ?[*]const EGraphRelAtom = null,
    target_table: u32 = 0,
    num_args: u32 = 0,
    args: ?[*]const EGraphRelActionTerm = null,
};

const CustomMergeBox = struct {
    func: *const fn (user_ctx: ?*anyopaque, old_val: u32, new_val: u32) callconv(.c) u32,
    user_ctx: ?*anyopaque,

    fn trampoline(raw: ?*anyopaque, old_v: rel_mod.Value, new_v: rel_mod.Value, _: *rel_mod.RelUnionFind) rel_mod.Value {
        const box: *const @This() = @ptrCast(@alignCast(raw.?));
        return box.func(box.user_ctx, old_v, new_v);
    }
};

pub const EGraphRelDb = struct {
    allocator: Allocator,
    db: rel_mod.Database,
    owned_names: std.ArrayList([]u8) = .empty,
    custom_boxes: std.ArrayList(*CustomMergeBox) = .empty,
};

pub fn createRelDb(allocator: Allocator) Allocator.Error!*EGraphRelDb {
    const h = try allocator.create(EGraphRelDb);
    h.* = .{
        .allocator = allocator,
        .db = rel_mod.Database.init(allocator),
    };
    return h;
}

pub fn destroyRelDb(h: *EGraphRelDb) void {
    const alloc = h.allocator;
    h.db.deinit();
    for (h.owned_names.items) |nm| alloc.free(nm);
    h.owned_names.deinit(alloc);
    for (h.custom_boxes.items) |bx| alloc.destroy(bx);
    h.custom_boxes.deinit(alloc);
    alloc.destroy(h);
}

pub fn relAddTableWithAllocator(
    h: *EGraphRelDb,
    name: []const u8,
    arity: u8,
    n_keys: u8,
    eq_sort_mask: u16,
    merge_policy: u8,
    custom_merge: EGraphRelMergeFn,
    custom_ctx: ?*anyopaque,
) !u32 {
    if (arity == 0 or arity > rel_mod.max_arity or n_keys == 0 or n_keys > arity) return error.InvalidArgs;
    const alloc = h.allocator;
    const name_copy = try alloc.dupe(u8, name);
    errdefer alloc.free(name_copy);

    var owned_box: ?*CustomMergeBox = null;
    errdefer if (owned_box) |bx| alloc.destroy(bx);

    const policy: rel_mod.MergePolicy = switch (merge_policy) {
        EGRAPH_REL_MERGE_OVERWRITE => .overwrite,
        EGRAPH_REL_MERGE_KEEP_OLD => .keep_old,
        EGRAPH_REL_MERGE_MIN => .min,
        EGRAPH_REL_MERGE_MAX => .max,
        EGRAPH_REL_MERGE_SUM_SAT => .sum_sat,
        EGRAPH_REL_MERGE_BIT_OR => .bit_or,
        EGRAPH_REL_MERGE_BIT_AND => .bit_and,
        EGRAPH_REL_MERGE_UNION_VAL => .union_val,
        EGRAPH_REL_MERGE_INTERVAL_MEET => .interval_meet,
        EGRAPH_REL_MERGE_INTERVAL_JOIN => .interval_join,
        EGRAPH_REL_MERGE_CUSTOM => blk: {
            const cfn = custom_merge orelse return error.InvalidArgs;
            const bx = try alloc.create(CustomMergeBox);
            bx.* = .{ .func = cfn, .user_ctx = custom_ctx };
            owned_box = bx;
            break :blk .{ .custom = .{ .ctx = bx, .func = CustomMergeBox.trampoline, .is_semilattice = true } };
        },
        else => return error.InvalidArgs,
    };

    try h.owned_names.ensureUnusedCapacity(alloc, 1);
    if (owned_box != null) try h.custom_boxes.ensureUnusedCapacity(alloc, 1);
    const tid = try h.db.addTable(.{
        .name = name_copy,
        .arity = arity,
        .n_keys = n_keys,
        .eq_sort_mask = eq_sort_mask,
        .merge = policy,
    });
    h.owned_names.appendAssumeCapacity(name_copy);
    if (owned_box) |bx| h.custom_boxes.appendAssumeCapacity(bx);
    return @intFromEnum(tid);
}

fn decodeRelAtoms(
    db: *const rel_mod.Database,
    arena: Allocator,
    c_atoms: []const EGraphRelAtom,
) ![]rel_mod.Atom {
    const out = try arena.alloc(rel_mod.Atom, c_atoms.len);
    for (c_atoms, 0..) |ca, i| {
        if (ca.table_id >= db.tables.items.len) return error.InvalidArgs;
        const rel_tbl = db.getTable(@enumFromInt(ca.table_id));
        if (ca.num_terms != rel_tbl.spec.arity or (ca.num_terms > 0 and ca.terms == null)) return error.InvalidArgs;
        const terms = try arena.alloc(rel_mod.QueryTerm, ca.num_terms);
        const raw_terms = ca.terms.?[0..ca.num_terms];
        for (raw_terms, 0..) |rt, ti| {
            if (rt.is_const != 0) {
                terms[ti] = .{ .constant = rt.const_val };
            } else {
                if (rt.var_idx >= rel_mod.max_vars) return error.InvalidArgs;
                terms[ti] = .{ .variable = rt.var_idx };
            }
        }
        out[i] = .{ .table = @enumFromInt(ca.table_id), .terms = terms };
    }
    return out;
}

fn decodeRelNegAtoms(
    db: *const rel_mod.Database,
    arena: Allocator,
    c_atoms: []const EGraphRelAtom,
) ![]rel_mod.NegatedAtom {
    const out = try arena.alloc(rel_mod.NegatedAtom, c_atoms.len);
    for (c_atoms, 0..) |ca, i| {
        if (ca.table_id >= db.tables.items.len) return error.InvalidArgs;
        const rel_tbl = db.getTable(@enumFromInt(ca.table_id));
        if (ca.num_terms != rel_tbl.spec.arity or (ca.num_terms > 0 and ca.terms == null)) return error.InvalidArgs;
        const terms = try arena.alloc(rel_mod.QueryTerm, ca.num_terms);
        for (ca.terms.?[0..ca.num_terms], 0..) |rt, ti| {
            if (rt.is_const != 0) {
                terms[ti] = .{ .constant = rt.const_val };
            } else {
                if (rt.var_idx >= rel_mod.max_vars) return error.InvalidArgs;
                terms[ti] = .{ .variable = rt.var_idx };
            }
        }
        out[i] = .{ .table = @enumFromInt(ca.table_id), .terms = terms };
    }
    return out;
}

fn decodeRelFilters(arena: Allocator, c_filters: []const EGraphRelFilter) ![]rel_mod.Filter {
    const out = try arena.alloc(rel_mod.Filter, c_filters.len);
    for (c_filters, 0..) |cf, i| {
        if (cf.lhs_var >= rel_mod.max_vars or cf.rhs_var >= rel_mod.max_vars) return error.InvalidArgs;
        const op: rel_mod.FilterOp = switch (cf.op) {
            0 => .eq,
            1 => .neq,
            2 => .lt,
            3 => .le,
            else => return error.InvalidArgs,
        };
        out[i] = .{ .op = op, .lhs_var = cf.lhs_var, .rhs_var = cf.rhs_var };
    }
    return out;
}

pub fn relQueryFreeJoinWithAllocator(
    h: *EGraphRelDb,
    atoms: []const EGraphRelAtom,
    filters: []const EGraphRelFilter,
    not_in: []const EGraphRelAtom,
    callback: EGraphRelRowCallback,
    user_ctx: ?*anyopaque,
) !usize {
    if (atoms.len == 0) return error.InvalidArgs;
    var arena = std.heap.ArenaAllocator.init(h.allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const z_atoms = try decodeRelAtoms(&h.db, aa, atoms);
    const z_filters = try decodeRelFilters(aa, filters);
    const z_not_in = try decodeRelNegAtoms(&h.db, aa, not_in);

    const Ctx = struct {
        cb: EGraphRelRowCallback,
        u: ?*anyopaque,
        count: usize = 0,
        fn on(self: *@This(), bindings: []const rel_mod.Value) Allocator.Error!void {
            self.count += 1;
            if (self.cb) |f| f(self.u, bindings.ptr, bindings.len);
        }
    };
    var ctx = Ctx{ .cb = callback, .u = user_ctx };
    try h.db.queryFreeJoin(.{ .atoms = z_atoms, .filters = z_filters, .not_in = z_not_in }, &ctx, Ctx.on);
    return ctx.count;
}

pub fn relRunRulesWithAllocator(
    h: *EGraphRelDb,
    c_rules: []const EGraphRelRule,
    max_iters: usize,
) !struct { saturated: bool, iterations: usize } {
    var arena = std.heap.ArenaAllocator.init(h.allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const z_rules = try aa.alloc(rel_mod.RelationalRule, c_rules.len);
    for (c_rules, 0..) |cr, ri| {
        if (cr.num_atoms == 0 or cr.atoms == null) return error.InvalidArgs;
        if (cr.num_filters > 0 and cr.filters == null) return error.InvalidArgs;
        if (cr.num_not_in > 0 and cr.not_in == null) return error.InvalidArgs;
        if (cr.target_table >= h.db.tables.items.len) return error.InvalidArgs;
        const target = h.db.getTable(@enumFromInt(cr.target_table));
        if (cr.num_args != target.spec.arity or (cr.num_args > 0 and cr.args == null)) return error.InvalidArgs;

        const z_atoms = try decodeRelAtoms(&h.db, aa, cr.atoms.?[0..cr.num_atoms]);
        const z_filters = if (cr.num_filters > 0) try decodeRelFilters(aa, cr.filters.?[0..cr.num_filters]) else &[_]rel_mod.Filter{};
        const z_not_in = if (cr.num_not_in > 0) try decodeRelNegAtoms(&h.db, aa, cr.not_in.?[0..cr.num_not_in]) else &[_]rel_mod.NegatedAtom{};

        const z_args = try aa.alloc(rel_mod.ActionTerm, cr.num_args);
        for (cr.args.?[0..cr.num_args], 0..) |ca, ai| {
            z_args[ai] = switch (ca.kind) {
                0 => blk: {
                    if (ca.v0 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .variable = ca.v0 };
                },
                1 => .{ .constant = ca.const_val },
                2 => blk: {
                    if (ca.v0 >= rel_mod.max_vars or ca.v1 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .add_vars = .{ ca.v0, ca.v1 } };
                },
                3 => blk: {
                    if (ca.v0 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .add_var_const = .{ .variable = ca.v0, .delta = ca.const_val } };
                },
                4 => blk: {
                    if (ca.v0 >= rel_mod.max_vars or ca.v1 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .min_vars = .{ ca.v0, ca.v1 } };
                },
                5 => blk: {
                    if (ca.v0 >= rel_mod.max_vars or ca.v1 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .max_vars = .{ ca.v0, ca.v1 } };
                },
                6 => blk: {
                    if (ca.v0 >= rel_mod.max_vars or ca.v1 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .bit_or_vars = .{ ca.v0, ca.v1 } };
                },
                7 => blk: {
                    if (ca.v0 >= rel_mod.max_vars or ca.v1 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .bit_and_vars = .{ ca.v0, ca.v1 } };
                },
                8 => blk: {
                    if (ca.v0 >= rel_mod.max_vars or ca.v1 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .interval_join_vars = .{ ca.v0, ca.v1 } };
                },
                9 => blk: {
                    if (ca.v0 >= rel_mod.max_vars or ca.v1 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .interval_meet_vars = .{ ca.v0, ca.v1 } };
                },
                10 => blk: {
                    if (ca.v0 >= rel_mod.max_vars or ca.v1 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .interval_add_vars = .{ ca.v0, ca.v1 } };
                },
                else => return error.InvalidArgs,
            };
        }
        const acts = try aa.alloc(rel_mod.RuleAction, 1);
        acts[0] = .{ .insert = .{ .table = @enumFromInt(cr.target_table), .args = z_args } };
        z_rules[ri] = .{
            .name = "c_rule",
            .query = .{ .atoms = z_atoms, .filters = z_filters, .not_in = z_not_in },
            .actions = acts,
        };
    }

    const rep = try h.db.runRules(z_rules, max_iters);
    return .{ .saturated = rep.saturated, .iterations = rep.iterations };
}

pub export fn egraph_rel_new() callconv(.c) ?*EGraphRelDb {
    return createRelDb(defaultAllocator()) catch null;
}

pub export fn egraph_rel_free(db: ?*EGraphRelDb) callconv(.c) void {
    const h = db orelse return;
    destroyRelDb(h);
}

pub export fn egraph_rel_add_table(
    db: ?*EGraphRelDb,
    name: ?[*:0]const u8,
    arity: u8,
    n_keys: u8,
    eq_sort_mask: u16,
    merge_policy: u8,
    custom_merge: EGraphRelMergeFn,
    custom_ctx: ?*anyopaque,
    out_table_id: ?*u32,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    const nm = if (name) |s| std.mem.span(s) else return EGRAPH_ERR_INVALID_ARGS;
    const tid = relAddTableWithAllocator(h, nm, arity, n_keys, eq_sort_mask, merge_policy, custom_merge, custom_ctx) catch |err| return switch (err) {
        error.InvalidArgs => EGRAPH_ERR_INVALID_ARGS,
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
    };
    if (out_table_id) |o| o.* = tid;
    return EGRAPH_OK;
}

pub export fn egraph_rel_insert(
    db: ?*EGraphRelDb,
    table_id: u32,
    row: ?[*]const u32,
    arity: usize,
    out_changed: ?*c_int,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    if (table_id >= h.db.tables.items.len or row == null) return EGRAPH_ERR_INVALID_ARGS;
    if (arity != h.db.getTable(@enumFromInt(table_id)).spec.arity) return EGRAPH_ERR_INVALID_ARGS;
    const changed = h.db.insert(@enumFromInt(table_id), row.?[0..arity]) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    if (out_changed) |o| o.* = if (changed) 1 else 0;
    return EGRAPH_OK;
}

pub export fn egraph_rel_lookup(
    db: ?*const EGraphRelDb,
    table_id: u32,
    keys: ?[*]const u32,
    n_keys: usize,
    out_row: ?[*]u32,
    arity: usize,
    out_found: ?*c_int,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    if (table_id >= h.db.tables.items.len or keys == null) return EGRAPH_ERR_INVALID_ARGS;
    const tbl = h.db.getTable(@enumFromInt(table_id));
    if (n_keys != tbl.spec.n_keys) return EGRAPH_ERR_INVALID_ARGS;
    if (out_row != null and arity < tbl.spec.arity) return EGRAPH_ERR_INVALID_ARGS;
    if (h.db.lookup(@enumFromInt(table_id), keys.?[0..n_keys])) |rid| {
        if (out_row) |dst| tbl.getRow(rid, dst[0..tbl.spec.arity]);
        if (out_found) |f| f.* = 1;
    } else {
        if (out_found) |f| f.* = 0;
    }
    return EGRAPH_OK;
}

pub export fn egraph_rel_delete_key(
    db: ?*EGraphRelDb,
    table_id: u32,
    keys: ?[*]const u32,
    n_keys: usize,
    out_deleted: ?*c_int,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    if (table_id >= h.db.tables.items.len or keys == null) return EGRAPH_ERR_INVALID_ARGS;
    if (n_keys != h.db.getTable(@enumFromInt(table_id)).spec.n_keys) return EGRAPH_ERR_INVALID_ARGS;
    const del = h.db.deleteKey(@enumFromInt(table_id), keys.?[0..n_keys]);
    if (out_deleted) |o| o.* = if (del) 1 else 0;
    return EGRAPH_OK;
}

pub export fn egraph_rel_subsume_key(
    db: ?*EGraphRelDb,
    table_id: u32,
    keys: ?[*]const u32,
    n_keys: usize,
    out_subsumed: ?*c_int,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    if (table_id >= h.db.tables.items.len or keys == null) return EGRAPH_ERR_INVALID_ARGS;
    if (n_keys != h.db.getTable(@enumFromInt(table_id)).spec.n_keys) return EGRAPH_ERR_INVALID_ARGS;
    const sub = h.db.subsumeKey(@enumFromInt(table_id), keys.?[0..n_keys]) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    if (out_subsumed) |o| o.* = if (sub) 1 else 0;
    return EGRAPH_OK;
}

pub export fn egraph_rel_row_count(db: ?*const EGraphRelDb, table_id: u32) callconv(.c) usize {
    const h = db orelse return 0;
    if (table_id >= h.db.tables.items.len) return 0;
    return h.db.getTable(@enumFromInt(table_id)).activeRowCount();
}

pub export fn egraph_rel_make_id(db: ?*EGraphRelDb) callconv(.c) u32 {
    const h = db orelse return EGRAPH_INVALID_ID;
    return h.db.makeId() catch EGRAPH_INVALID_ID;
}

pub export fn egraph_rel_union(db: ?*EGraphRelDb, a: u32, b: u32, out_merged: ?*c_int) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    const m = h.db.union_(a, b) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    if (out_merged) |o| o.* = if (m) 1 else 0;
    return EGRAPH_OK;
}

pub export fn egraph_rel_find(db: ?*const EGraphRelDb, id: u32) callconv(.c) u32 {
    const h = db orelse return EGRAPH_INVALID_ID;
    return h.db.find(id);
}

pub export fn egraph_rel_rebuild(db: ?*EGraphRelDb, out_changed: ?*c_int) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    const ch = h.db.rebuild() catch return EGRAPH_ERR_OUT_OF_MEMORY;
    if (out_changed) |o| o.* = if (ch) 1 else 0;
    return EGRAPH_OK;
}

pub export fn egraph_rel_query_free_join(
    db: ?*EGraphRelDb,
    atoms: ?[*]const EGraphRelAtom,
    num_atoms: usize,
    filters: ?[*]const EGraphRelFilter,
    num_filters: usize,
    not_in: ?[*]const EGraphRelAtom,
    num_not_in: usize,
    callback: EGraphRelRowCallback,
    user_ctx: ?*anyopaque,
    out_match_count: ?*usize,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    if (atoms == null or num_atoms == 0) return EGRAPH_ERR_INVALID_ARGS;
    if (num_filters > 0 and filters == null) return EGRAPH_ERR_INVALID_ARGS;
    if (num_not_in > 0 and not_in == null) return EGRAPH_ERR_INVALID_ARGS;
    const cnt = relQueryFreeJoinWithAllocator(
        h,
        atoms.?[0..num_atoms],
        if (num_filters > 0) filters.?[0..num_filters] else &.{},
        if (num_not_in > 0) not_in.?[0..num_not_in] else &.{},
        callback,
        user_ctx,
    ) catch |err| return switch (err) {
        error.InvalidArgs => EGRAPH_ERR_INVALID_ARGS,
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
    };
    if (out_match_count) |o| o.* = cnt;
    return EGRAPH_OK;
}

pub export fn egraph_rel_run_rules(
    db: ?*EGraphRelDb,
    rules: ?[*]const EGraphRelRule,
    num_rules: usize,
    max_iters: usize,
    out_saturated: ?*c_int,
    out_iters: ?*usize,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    if (num_rules > 0 and rules == null) return EGRAPH_ERR_INVALID_ARGS;
    const rep = relRunRulesWithAllocator(
        h,
        if (num_rules > 0) rules.?[0..num_rules] else &.{},
        max_iters,
    ) catch |err| return switch (err) {
        error.InvalidArgs => EGRAPH_ERR_INVALID_ARGS,
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
    };
    if (out_saturated) |s| s.* = if (rep.saturated) 1 else 0;
    if (out_iters) |it| it.* = rep.iterations;
    return EGRAPH_OK;
}

pub const EGraphRelTermSpec = extern struct {
    table_id: u32,
    output_col: u8 = 255,
    cost_col: u8 = 255,
    child_col_mask: u16 = 0,
    base_cost: f64 = 1.0,
};

pub const EGraphRelExtractReport = extern struct {
    total_cost: f64 = 0.0,
    dag_cost: f64 = 0.0,
    num_nodes: usize = 0,
    is_exact: c_int = 0,
};

pub fn relSaveSnapshotWithAllocator(allocator: Allocator, h: *const EGraphRelDb) snap.SnapshotError![]u8 {
    return snap.saveDatabaseSnapshot(allocator, &h.db);
}

pub fn relLoadSnapshotWithAllocator(allocator: Allocator, bytes: []const u8) snap.SnapshotError!*EGraphRelDb {
    var loaded_db = try snap.loadDatabaseSnapshot(allocator, bytes);
    errdefer loaded_db.deinit();
    const h = try allocator.create(EGraphRelDb);
    h.* = .{
        .allocator = allocator,
        .db = loaded_db,
    };
    return h;
}

pub fn relExtractDagWithAllocator(
    allocator: Allocator,
    h: *const EGraphRelDb,
    c_specs: []const EGraphRelTermSpec,
    roots: []const u32,
    optimal_dag: bool,
    lattice_cost_table: u32,
) rel_ext_mod.RelExtractError!EGraphRelExtractReport {
    if (c_specs.len == 0) return error.InvalidTableSpec;
    if (roots.len == 0) return error.EmptyRoots;
    const z_specs = try allocator.alloc(rel_ext_mod.TermTableSpec, c_specs.len);
    defer allocator.free(z_specs);
    for (c_specs, 0..) |cs, i| {
        z_specs[i] = .{
            .table = @enumFromInt(cs.table_id),
            .output_col = if (cs.output_col == 255) null else cs.output_col,
            .child_col_mask = if (cs.child_col_mask == 0) null else cs.child_col_mask,
            .base_cost = cs.base_cost,
            .cost_col = if (cs.cost_col == 255) null else cs.cost_col,
        };
    }
    const cfg = rel_ext_mod.RelExtractConfig{
        .lattice_cost_table = if (lattice_cost_table == EGRAPH_INVALID_ID) null else @enumFromInt(lattice_cost_table),
    };
    var dag = if (optimal_dag)
        try rel_ext_mod.extractRelationalDagOptimal(allocator, &h.db, z_specs, roots, cfg)
    else
        try rel_ext_mod.extractRelationalTree(allocator, &h.db, z_specs, roots, cfg);
    defer dag.deinit(allocator);
    return .{
        .total_cost = dag.total_cost,
        .dag_cost = dag.dagCost(),
        .num_nodes = dag.nodes.items.len,
        .is_exact = if (dag.is_exact) 1 else 0,
    };
}

pub export fn egraph_rel_save_snapshot(
    db: ?*const EGraphRelDb,
    out_bytes: ?*?[*]u8,
    out_len: ?*usize,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    const ob = out_bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    const ol = out_len orelse return EGRAPH_ERR_INVALID_ARGS;
    const bytes = relSaveSnapshotWithAllocator(defaultAllocator(), h) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INVALID_SNAPSHOT,
    };
    ob.* = if (bytes.len > 0) bytes.ptr else null;
    ol.* = bytes.len;
    return EGRAPH_OK;
}

pub export fn egraph_rel_load_snapshot(
    bytes: ?[*]const u8,
    len: usize,
    out_db: ?*?*EGraphRelDb,
) callconv(.c) c_int {
    const b = bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    const od = out_db orelse return EGRAPH_ERR_INVALID_ARGS;
    const h = relLoadSnapshotWithAllocator(defaultAllocator(), b[0..len]) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INVALID_SNAPSHOT,
    };
    od.* = h;
    return EGRAPH_OK;
}

pub export fn egraph_rel_extract_dag(
    db: ?*const EGraphRelDb,
    specs: ?[*]const EGraphRelTermSpec,
    num_specs: usize,
    roots: ?[*]const u32,
    num_roots: usize,
    optimal_dag: c_int,
    lattice_cost_table: u32,
    out_report: ?*EGraphRelExtractReport,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    const sp = specs orelse return EGRAPH_ERR_INVALID_ARGS;
    const rt = roots orelse return EGRAPH_ERR_INVALID_ARGS;
    const orp = out_report orelse return EGRAPH_ERR_INVALID_ARGS;
    if (num_specs == 0 or num_roots == 0) return EGRAPH_ERR_INVALID_ARGS;
    orp.* = relExtractDagWithAllocator(
        defaultAllocator(),
        h,
        sp[0..num_specs],
        rt[0..num_roots],
        optimal_dag != 0,
        lattice_cost_table,
    ) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        error.InvalidTableSpec, error.EmptyRoots, error.UnreachableRoot => EGRAPH_ERR_INVALID_ARGS,
        error.CyclicOrUnsatisfiable => EGRAPH_ERR_INTERNAL,
    };
    return EGRAPH_OK;
}

// ============================================================================
// G21: Exact Pareto Frontier C99 ABI, O(delta) DB/AC Checkpoints & Rel Proofs
// ============================================================================

pub const EGraphParetoConfig = extern struct {
    max_memory_budget: u64 = std.math.maxInt(u64),
    min_memory_budget: u64 = 0,
    max_points: usize = 64,
    max_vertices: usize = 4096,
    max_states_per_solve: usize = 100_000,
    max_choice_branches: usize = 100_000,
    allow_in_place: c_int = 1,
};

pub const EGraphParetoPoint = extern struct {
    nodes: ?[*]EGraphNode = null,
    num_nodes: usize = 0,
    roots: ?[*]u32 = null,
    num_roots: usize = 0,
    schedule: ?[*]u32 = null,
    alias_inputs: ?[*]i32 = null,
    latency: f64 = 0.0,
    peak_bytes: u64 = 0,
    search_states: usize = 0,
    is_exact: c_int = 0,
};

pub const EGraphParetoResult = extern struct {
    points: ?[*]EGraphParetoPoint = null,
    num_points: usize = 0,
    solves: usize = 0,
    total_search_states: usize = 0,
    treewidth: usize = 0,
    is_complete: c_int = 0,
};

pub fn freeParetoResultWithAllocator(allocator: Allocator, r: *EGraphParetoResult) void {
    if (r.points) |pts| {
        for (pts[0..r.num_points]) |*pt| {
            if (pt.nodes) |p| if (pt.num_nodes > 0) allocator.free(p[0..pt.num_nodes]);
            if (pt.roots) |p| if (pt.num_roots > 0) allocator.free(p[0..pt.num_roots]);
            if (pt.schedule) |p| if (pt.num_nodes > 0) allocator.free(p[0..pt.num_nodes]);
            if (pt.alias_inputs) |p| if (pt.num_nodes > 0) allocator.free(p[0..pt.num_nodes]);
        }
        if (r.num_points > 0) allocator.free(pts[0..r.num_points]);
    }
    r.* = .{};
}

pub fn extractParetoWithAllocator(
    allocator: Allocator,
    h: *const EGraphHandle,
    roots: []const u32,
    op_costs: []const f64,
    op_output_bytes: []const u64,
    op_scratch_bytes: []const u64,
    op_alias_inputs: []const i32,
    config: EGraphParetoConfig,
) !EGraphParetoResult {
    if (roots.len == 0 or op_costs.len != op_output_bytes.len) return error.InvalidArgs;
    if (op_scratch_bytes.len != 0 and op_scratch_bytes.len != op_costs.len) return error.InvalidArgs;
    if (op_alias_inputs.len != 0 and op_alias_inputs.len != op_costs.len) return error.InvalidArgs;
    for (op_costs) |c| if (!std.math.isFinite(c) or c < 0) return error.InvalidArgs;
    for (op_alias_inputs) |a| if (a < -1 or a >= @as(i32, DynNode.max_arity)) return error.InvalidArgs;

    const id_roots = try allocator.alloc(Id, roots.len);
    defer allocator.free(id_roots);
    for (roots, 0..) |r, i| {
        if (r >= h.egraph.slab_len) return error.InvalidArgs;
        id_roots[i] = @enumFromInt(r);
    }

    const cf = PeakTableCost{
        .costs = op_costs,
        .outputs = op_output_bytes,
        .scratches = op_scratch_bytes,
        .aliases = op_alias_inputs,
    };
    var frontier = try pareto_mod.extractParetoFrontier(
        DynNode,
        NoAnalysis,
        PeakTableCost,
        allocator,
        &h.egraph,
        &cf,
        id_roots,
        .{
            .max_memory_budget = config.max_memory_budget,
            .min_memory_budget = config.min_memory_budget,
            .max_points = config.max_points,
            .max_vertices = config.max_vertices,
            .max_states_per_solve = config.max_states_per_solve,
            .max_choice_branches_per_solve = config.max_choice_branches,
            .allow_in_place = config.allow_in_place != 0,
        },
    );
    defer frontier.deinit(allocator);

    const k = frontier.points.len;
    const pts: []EGraphParetoPoint = if (k > 0) try allocator.alloc(EGraphParetoPoint, k) else &.{};
    var built: usize = 0;
    errdefer {
        for (pts[0..built]) |*pt| {
            if (pt.nodes) |p| if (pt.num_nodes > 0) allocator.free(p[0..pt.num_nodes]);
            if (pt.roots) |p| if (pt.num_roots > 0) allocator.free(p[0..pt.num_roots]);
            if (pt.schedule) |p| if (pt.num_nodes > 0) allocator.free(p[0..pt.num_nodes]);
            if (pt.alias_inputs) |p| if (pt.num_nodes > 0) allocator.free(p[0..pt.num_nodes]);
        }
        if (k > 0) allocator.free(pts);
    }

    for (frontier.points, 0..) |*src, pi| {
        const n = src.dag.nodes.items.len;
        const packed_dag = try packDagNodesAndRoots(allocator, &src.dag);
        errdefer {
            if (packed_dag.nodes) |p| if (packed_dag.num_nodes > 0) allocator.free(p[0..packed_dag.num_nodes]);
            if (packed_dag.roots) |p| if (packed_dag.num_roots > 0) allocator.free(p[0..packed_dag.num_roots]);
        }
        const sched: []u32 = if (n > 0) try allocator.alloc(u32, n) else &.{};
        errdefer if (n > 0) allocator.free(sched);
        for (src.schedule, 0..) |sid, si| sched[si] = @intFromEnum(sid);

        const aliases: []i32 = if (n > 0) try allocator.alloc(i32, n) else &.{};
        errdefer if (n > 0) allocator.free(aliases);
        for (src.alias_inputs, 0..) |opt, i| aliases[i] = if (opt) |v| @intCast(v) else -1;

        pts[pi] = .{
            .nodes = packed_dag.nodes,
            .num_nodes = packed_dag.num_nodes,
            .roots = packed_dag.roots,
            .num_roots = packed_dag.num_roots,
            .schedule = if (n > 0) sched.ptr else null,
            .alias_inputs = if (n > 0) aliases.ptr else null,
            .latency = src.latency,
            .peak_bytes = src.peak_bytes,
            .search_states = src.search_states,
            .is_exact = if (src.is_exact) 1 else 0,
        };
        built += 1;
    }

    return .{
        .points = if (k > 0) pts.ptr else null,
        .num_points = k,
        .solves = frontier.solves,
        .total_search_states = frontier.total_search_states,
        .treewidth = frontier.treewidth,
        .is_complete = if (frontier.is_complete) 1 else 0,
    };
}

pub export fn egraph_pareto_config_default(out: ?*EGraphParetoConfig) callconv(.c) void {
    if (out) |p| p.* = .{};
}

pub export fn egraph_extract_pareto(
    handle: ?*const EGraphHandle,
    roots: ?[*]const u32,
    num_roots: usize,
    op_costs: ?[*]const f64,
    op_output_bytes: ?[*]const u64,
    op_scratch_bytes: ?[*]const u64,
    op_alias_inputs: ?[*]const i32,
    num_ops: usize,
    config: ?*const EGraphParetoConfig,
    out_result: ?*EGraphParetoResult,
) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_result orelse return EGRAPH_ERR_INVALID_ARGS;
    out.* = .{};
    if (num_roots == 0 or roots == null) return EGRAPH_ERR_INVALID_ARGS;
    if (num_ops != 0 and (op_costs == null or op_output_bytes == null)) return EGRAPH_ERR_INVALID_ARGS;
    const costs: []const f64 = if (op_costs) |p| p[0..num_ops] else &.{};
    const outputs: []const u64 = if (op_output_bytes) |p| p[0..num_ops] else &.{};
    const scratches: []const u64 = if (op_scratch_bytes) |p| p[0..num_ops] else &.{};
    const aliases: []const i32 = if (op_alias_inputs) |p| p[0..num_ops] else &.{};
    out.* = extractParetoWithAllocator(
        defaultAllocator(),
        h,
        roots.?[0..num_roots],
        costs,
        outputs,
        scratches,
        aliases,
        if (config) |c| c.* else .{},
    ) catch |err| return switch (err) {
        error.InvalidArgs, error.InvalidGraph, error.InvalidCost, error.InvalidMemoryModel, error.InvalidSchedule => EGRAPH_ERR_INVALID_ARGS,
        error.InfeasibleBudget => EGRAPH_ERR_INFEASIBLE_BUDGET,
        error.SearchLimitExceeded => EGRAPH_ERR_SEARCH_LIMIT,
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INTERNAL,
    };
    return EGRAPH_OK;
}

pub export fn egraph_pareto_result_free(result: ?*EGraphParetoResult) callconv(.c) void {
    const r = result orelse return;
    freeParetoResultWithAllocator(defaultAllocator(), r);
}

pub export fn egraph_ac_checkpoint(handle: ?*EGraphAcHandle, out_depth: ?*usize) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const tok = h.ac.checkpoint() catch return EGRAPH_ERR_OUT_OF_MEMORY;
    if (out_depth) |od| od.* = tok.depth;
    return EGRAPH_OK;
}

pub export fn egraph_ac_commit_checkpoint(handle: ?*EGraphAcHandle, depth: usize) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    if (depth < 1 or depth > h.ac.checkpointDepth()) return EGRAPH_ERR_INVALID_ARGS;
    h.ac.commitCheckpoint(.{ .depth = depth }) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    return EGRAPH_OK;
}

pub export fn egraph_ac_rollback(handle: ?*EGraphAcHandle, depth: usize) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    if (depth < 1 or depth > h.ac.checkpointDepth()) return EGRAPH_ERR_INVALID_ARGS;
    h.ac.rollback(.{ .depth = depth }) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    return EGRAPH_OK;
}

pub export fn egraph_rel_checkpoint(db: ?*EGraphRelDb, out_depth: ?*usize) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    const tok = h.db.checkpoint() catch return EGRAPH_ERR_OUT_OF_MEMORY;
    if (out_depth) |od| od.* = tok.depth;
    return EGRAPH_OK;
}

pub export fn egraph_rel_commit_checkpoint(db: ?*EGraphRelDb, depth: usize) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    if (depth < 1 or depth > h.db.checkpointDepth()) return EGRAPH_ERR_INVALID_ARGS;
    h.db.commitCheckpoint(.{ .depth = depth }) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    return EGRAPH_OK;
}

pub export fn egraph_rel_rollback(db: ?*EGraphRelDb, depth: usize) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    if (depth < 1 or depth > h.db.checkpointDepth()) return EGRAPH_ERR_INVALID_ARGS;
    h.db.rollback(.{ .depth = depth }) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    return EGRAPH_OK;
}

pub export fn egraph_rel_enable_proofs(db: ?*EGraphRelDb) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    h.db.enableProofs() catch return EGRAPH_ERR_OUT_OF_MEMORY;
    return EGRAPH_OK;
}

pub export fn egraph_rel_register_proof_table(
    db: ?*EGraphRelDb,
    table_id: u32,
    op: u16,
    output_col: u8,
    payload_col: u8,
    child_col_mask: u16,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    if (table_id >= h.db.tables.items.len) return EGRAPH_ERR_INVALID_ARGS;
    h.db.registerProofTermTable(.{
        .table = @enumFromInt(table_id),
        .op = op,
        .output_col = if (output_col == 255) null else output_col,
        .payload_col = if (payload_col == 255) null else payload_col,
        .child_col_mask = if (child_col_mask == 0) null else child_col_mask,
    }) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    return EGRAPH_OK;
}

pub export fn egraph_rel_union_rule(
    db: ?*EGraphRelDb,
    a: u32,
    b: u32,
    rule_name: ?[*:0]const u8,
    out_merged: ?*c_int,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    const rn: []const u8 = if (rule_name) |s| std.mem.span(s) else "";
    const m = h.db.unionWithRule(a, b, rn) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    if (out_merged) |o| o.* = if (m) 1 else 0;
    return EGRAPH_OK;
}

pub fn relExportProofWithAllocator(allocator: Allocator, h: *const EGraphRelDb, lhs: u32, rhs: u32) proof_cert_mod.CertError![]u8 {
    var cert = try h.db.exportProofCert(allocator, lhs, rhs);
    defer cert.deinit(allocator);
    return proof_cert_mod.saveProofCert(allocator, &cert);
}

pub export fn egraph_rel_export_proof(
    db: ?*const EGraphRelDb,
    lhs: u32,
    rhs: u32,
    out_bytes: ?*?[*]u8,
    out_len: ?*usize,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    const ob = out_bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    const ol = out_len orelse return EGRAPH_ERR_INVALID_ARGS;
    const bytes = relExportProofWithAllocator(defaultAllocator(), h, lhs, rhs) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        error.ExplanationsDisabled, error.NotEquivalent => EGRAPH_ERR_INVALID_PROOF,
        else => EGRAPH_ERR_INTERNAL,
    };
    ob.* = if (bytes.len > 0) bytes.ptr else null;
    ol.* = bytes.len;
    return EGRAPH_OK;
}

// ============================================================================
// G22 (`v1.6.0`): Hardware Multi-Stream/Register Schedule ABI, Adaptive Batch
//                 Free-Join ABI, and Cross-Boundary EGraph <-> Database Sync
// ============================================================================

pub const EGraphHwScheduleConfig = extern struct {
    num_streams: usize = 2,
    memory_budget: u64 = std.math.maxInt(u64),
    register_budget: u32 = std.math.maxInt(u32),
    max_live_values: u32 = std.math.maxInt(u32),
    allow_in_place: c_int = 1,
    max_states: usize = 250_000,
    max_choice_branches: usize = 100_000,
    max_vertices: usize = 4096,
};

pub const EGraphHwScheduleResult = extern struct {
    nodes: ?[*]EGraphNode = null,
    num_nodes: usize = 0,
    roots: ?[*]u32 = null,
    num_roots: usize = 0,
    schedule: ?[*]u32 = null,
    starts: ?[*]f64 = null,
    finishes: ?[*]f64 = null,
    streams: ?[*]u8 = null,
    alias_inputs: ?[*]i32 = null,
    makespan: f64 = 0.0,
    cost: f64 = 0.0,
    peak_bytes: u64 = 0,
    peak_regs: u32 = 0,
    peak_live_values: u32 = 0,
    treewidth: usize = 0,
    search_states: usize = 0,
    choice_branches: usize = 0,
    is_exact: c_int = 0,
};

const HwTableCost = struct {
    costs: []const f64,
    outputs: []const u64,
    scratches: []const u64,
    out_regs: []const u32,
    scr_regs: []const u32,
    stream_masks: []const u8,
    aliases: []const i32,
    all_mask: u8,

    pub fn nodeCost(self: *const @This(), n: *const DynNode) f64 {
        return if (n.op < self.costs.len) self.costs[n.op] else 1.0;
    }
    pub fn outputBytes(self: *const @This(), n: *const DynNode) u64 {
        return if (n.op < self.outputs.len) self.outputs[n.op] else 0;
    }
    pub fn scratchBytes(self: *const @This(), n: *const DynNode) u64 {
        return if (n.op < self.scratches.len) self.scratches[n.op] else 0;
    }
    pub fn outputRegs(self: *const @This(), n: *const DynNode) u32 {
        return if (n.op < self.out_regs.len) self.out_regs[n.op] else 0;
    }
    pub fn scratchRegs(self: *const @This(), n: *const DynNode) u32 {
        return if (n.op < self.scr_regs.len) self.scr_regs[n.op] else 0;
    }
    pub fn streamMask(self: *const @This(), n: *const DynNode) u8 {
        if (n.op < self.stream_masks.len and self.stream_masks[n.op] != 0) return self.stream_masks[n.op];
        return self.all_mask;
    }
    pub fn aliasInput(self: *const @This(), n: *const DynNode) ?u32 {
        if (n.op < self.aliases.len and self.aliases[n.op] >= 0) return @intCast(self.aliases[n.op]);
        return null;
    }
};

pub fn freeHwScheduleResultWithAllocator(allocator: Allocator, r: *EGraphHwScheduleResult) void {
    if (r.nodes) |p| if (r.num_nodes > 0) allocator.free(p[0..r.num_nodes]);
    if (r.roots) |p| if (r.num_roots > 0) allocator.free(p[0..r.num_roots]);
    if (r.schedule) |p| if (r.num_nodes > 0) allocator.free(p[0..r.num_nodes]);
    if (r.starts) |p| if (r.num_nodes > 0) allocator.free(p[0..r.num_nodes]);
    if (r.finishes) |p| if (r.num_nodes > 0) allocator.free(p[0..r.num_nodes]);
    if (r.streams) |p| if (r.num_nodes > 0) allocator.free(p[0..r.num_nodes]);
    if (r.alias_inputs) |p| if (r.num_nodes > 0) allocator.free(p[0..r.num_nodes]);
    r.* = .{};
}

pub fn extractHwScheduleWithAllocator(
    allocator: Allocator,
    h: *const EGraphHandle,
    roots: []const u32,
    op_costs: []const f64,
    op_output_bytes: []const u64,
    op_scratch_bytes: []const u64,
    op_output_regs: []const u32,
    op_scratch_regs: []const u32,
    op_stream_masks: []const u8,
    op_alias_inputs: []const i32,
    config: EGraphHwScheduleConfig,
) !EGraphHwScheduleResult {
    if (roots.len == 0 or config.num_streams == 0 or config.num_streams > 8) return error.InvalidArgs;
    if (op_costs.len != op_output_bytes.len) return error.InvalidArgs;
    if (op_scratch_bytes.len != 0 and op_scratch_bytes.len != op_costs.len) return error.InvalidArgs;
    if (op_output_regs.len != 0 and op_output_regs.len != op_costs.len) return error.InvalidArgs;
    if (op_scratch_regs.len != 0 and op_scratch_regs.len != op_costs.len) return error.InvalidArgs;
    if (op_stream_masks.len != 0 and op_stream_masks.len != op_costs.len) return error.InvalidArgs;
    if (op_alias_inputs.len != 0 and op_alias_inputs.len != op_costs.len) return error.InvalidArgs;
    for (op_costs) |c| if (!std.math.isFinite(c) or c < 0) return error.InvalidArgs;
    for (op_alias_inputs) |a| if (a < -1 or a >= @as(i32, DynNode.max_arity)) return error.InvalidArgs;

    const id_roots = try allocator.alloc(Id, roots.len);
    defer allocator.free(id_roots);
    for (roots, 0..) |r, i| {
        if (r >= h.egraph.slab_len) return error.InvalidArgs;
        id_roots[i] = @enumFromInt(r);
    }

    const cf = HwTableCost{
        .costs = op_costs,
        .outputs = op_output_bytes,
        .scratches = op_scratch_bytes,
        .out_regs = op_output_regs,
        .scr_regs = op_scratch_regs,
        .stream_masks = op_stream_masks,
        .aliases = op_alias_inputs,
        .all_mask = @intCast((@as(u16, 1) << @as(u4, @intCast(config.num_streams))) - 1),
    };
    var res = try hw_sched_mod.extractHardwareScheduleOptimal(
        DynNode,
        NoAnalysis,
        HwTableCost,
        allocator,
        &h.egraph,
        &cf,
        id_roots,
        .{
            .num_streams = config.num_streams,
            .memory_budget = config.memory_budget,
            .register_budget = config.register_budget,
            .max_live_values = config.max_live_values,
            .allow_in_place = config.allow_in_place != 0,
            .max_states = config.max_states,
            .max_choice_branches = config.max_choice_branches,
            .max_vertices = config.max_vertices,
        },
    );
    defer res.deinit(allocator);

    const n = res.dag.nodes.items.len;
    const packed_dag = try packDagNodesAndRoots(allocator, &res.dag);
    errdefer {
        if (packed_dag.nodes) |p| if (packed_dag.num_nodes > 0) allocator.free(p[0..packed_dag.num_nodes]);
        if (packed_dag.roots) |p| if (packed_dag.num_roots > 0) allocator.free(p[0..packed_dag.num_roots]);
    }
    const sched: []u32 = if (n > 0) try allocator.alloc(u32, n) else &.{};
    errdefer if (n > 0) allocator.free(sched);
    for (res.schedule, 0..) |sid, i| sched[i] = @intFromEnum(sid);

    const starts: []f64 = if (n > 0) try allocator.dupe(f64, res.starts) else &.{};
    errdefer if (n > 0) allocator.free(starts);
    const finishes: []f64 = if (n > 0) try allocator.dupe(f64, res.finishes) else &.{};
    errdefer if (n > 0) allocator.free(finishes);
    const streams: []u8 = if (n > 0) try allocator.dupe(u8, res.streams) else &.{};
    errdefer if (n > 0) allocator.free(streams);
    const aliases: []i32 = if (n > 0) try allocator.alloc(i32, n) else &.{};
    errdefer if (n > 0) allocator.free(aliases);
    for (res.alias_inputs, 0..) |opt, i| aliases[i] = if (opt) |v| @intCast(v) else -1;

    return .{
        .nodes = packed_dag.nodes,
        .num_nodes = packed_dag.num_nodes,
        .roots = packed_dag.roots,
        .num_roots = packed_dag.num_roots,
        .schedule = if (n > 0) sched.ptr else null,
        .starts = if (n > 0) starts.ptr else null,
        .finishes = if (n > 0) finishes.ptr else null,
        .streams = if (n > 0) streams.ptr else null,
        .alias_inputs = if (n > 0) aliases.ptr else null,
        .makespan = res.makespan,
        .cost = res.cost,
        .peak_bytes = res.peak_bytes,
        .peak_regs = res.peak_regs,
        .peak_live_values = res.peak_live_values,
        .treewidth = res.treewidth,
        .search_states = res.search_states,
        .choice_branches = res.choice_branches,
        .is_exact = if (res.is_exact) 1 else 0,
    };
}

pub export fn egraph_hw_schedule_config_default(out: ?*EGraphHwScheduleConfig) callconv(.c) void {
    if (out) |p| p.* = .{};
}

pub export fn egraph_extract_hw_schedule(
    handle: ?*const EGraphHandle,
    roots: ?[*]const u32,
    num_roots: usize,
    op_costs: ?[*]const f64,
    op_output_bytes: ?[*]const u64,
    op_scratch_bytes: ?[*]const u64,
    op_output_regs: ?[*]const u32,
    op_scratch_regs: ?[*]const u32,
    op_stream_masks: ?[*]const u8,
    op_alias_inputs: ?[*]const i32,
    num_ops: usize,
    config: ?*const EGraphHwScheduleConfig,
    out_result: ?*EGraphHwScheduleResult,
) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_result orelse return EGRAPH_ERR_INVALID_ARGS;
    out.* = .{};
    if (num_roots == 0 or roots == null) return EGRAPH_ERR_INVALID_ARGS;
    if (num_ops != 0 and (op_costs == null or op_output_bytes == null)) return EGRAPH_ERR_INVALID_ARGS;
    out.* = extractHwScheduleWithAllocator(
        defaultAllocator(),
        h,
        roots.?[0..num_roots],
        if (op_costs) |p| p[0..num_ops] else &.{},
        if (op_output_bytes) |p| p[0..num_ops] else &.{},
        if (op_scratch_bytes) |p| p[0..num_ops] else &.{},
        if (op_output_regs) |p| p[0..num_ops] else &.{},
        if (op_scratch_regs) |p| p[0..num_ops] else &.{},
        if (op_stream_masks) |p| p[0..num_ops] else &.{},
        if (op_alias_inputs) |p| p[0..num_ops] else &.{},
        if (config) |c| c.* else .{},
    ) catch |err| return switch (err) {
        error.InvalidArgs, error.InvalidGraph, error.InvalidCost, error.InvalidMemoryModel, error.InvalidSchedule, error.InvalidStreams, error.InvalidRegisterModel => EGRAPH_ERR_INVALID_ARGS,
        error.InfeasibleBudget => EGRAPH_ERR_INFEASIBLE_BUDGET,
        error.SearchLimitExceeded => EGRAPH_ERR_SEARCH_LIMIT,
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INTERNAL,
    };
    return EGRAPH_OK;
}

pub export fn egraph_hw_schedule_result_free(result: ?*EGraphHwScheduleResult) callconv(.c) void {
    const r = result orelse return;
    freeHwScheduleResultWithAllocator(defaultAllocator(), r);
}

pub fn relRunBatchAdaptiveWithAllocator(
    h: *EGraphRelDb,
    c_rules: []const EGraphRelRule,
    max_iters: usize,
) !free_join_mod.AdaptiveBatchStats {
    var arena = std.heap.ArenaAllocator.init(h.allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const z_rules = try aa.alloc(rel_mod.RelationalRule, c_rules.len);
    for (c_rules, 0..) |cr, ri| {
        if (cr.num_atoms == 0 or cr.atoms == null) return error.InvalidArgs;
        if (cr.num_filters > 0 and cr.filters == null) return error.InvalidArgs;
        if (cr.num_not_in > 0 and cr.not_in == null) return error.InvalidArgs;
        if (cr.target_table >= h.db.tables.items.len) return error.InvalidArgs;
        const target = h.db.getTable(@enumFromInt(cr.target_table));
        if (cr.num_args != target.spec.arity or (cr.num_args > 0 and cr.args == null)) return error.InvalidArgs;

        const z_atoms = try decodeRelAtoms(&h.db, aa, cr.atoms.?[0..cr.num_atoms]);
        const z_filters = if (cr.num_filters > 0) try decodeRelFilters(aa, cr.filters.?[0..cr.num_filters]) else &[_]rel_mod.Filter{};
        const z_not_in = if (cr.num_not_in > 0) try decodeRelNegAtoms(&h.db, aa, cr.not_in.?[0..cr.num_not_in]) else &[_]rel_mod.NegatedAtom{};
        const z_args = try aa.alloc(rel_mod.ActionTerm, cr.num_args);
        for (cr.args.?[0..cr.num_args], 0..) |ca, ai| {
            z_args[ai] = switch (ca.kind) {
                0 => blk: {
                    if (ca.v0 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .variable = ca.v0 };
                },
                1 => .{ .constant = ca.const_val },
                2 => blk: {
                    if (ca.v0 >= rel_mod.max_vars or ca.v1 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .add_vars = .{ ca.v0, ca.v1 } };
                },
                3 => blk: {
                    if (ca.v0 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .add_var_const = .{ .variable = ca.v0, .delta = ca.const_val } };
                },
                4 => blk: {
                    if (ca.v0 >= rel_mod.max_vars or ca.v1 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .min_vars = .{ ca.v0, ca.v1 } };
                },
                5 => blk: {
                    if (ca.v0 >= rel_mod.max_vars or ca.v1 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .max_vars = .{ ca.v0, ca.v1 } };
                },
                6 => blk: {
                    if (ca.v0 >= rel_mod.max_vars or ca.v1 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .bit_or_vars = .{ ca.v0, ca.v1 } };
                },
                7 => blk: {
                    if (ca.v0 >= rel_mod.max_vars or ca.v1 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .bit_and_vars = .{ ca.v0, ca.v1 } };
                },
                8 => blk: {
                    if (ca.v0 >= rel_mod.max_vars or ca.v1 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .interval_join_vars = .{ ca.v0, ca.v1 } };
                },
                9 => blk: {
                    if (ca.v0 >= rel_mod.max_vars or ca.v1 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .interval_meet_vars = .{ ca.v0, ca.v1 } };
                },
                10 => blk: {
                    if (ca.v0 >= rel_mod.max_vars or ca.v1 >= rel_mod.max_vars) return error.InvalidArgs;
                    break :blk .{ .interval_add_vars = .{ ca.v0, ca.v1 } };
                },
                else => return error.InvalidArgs,
            };
        }
        const z_acts = try aa.alloc(rel_mod.RuleAction, 1);
        z_acts[0] = .{ .insert = .{ .table = @enumFromInt(cr.target_table), .args = z_args } };
        z_rules[ri] = .{
            .name = "c_batch_rule",
            .query = .{ .atoms = z_atoms, .filters = z_filters, .not_in = z_not_in },
            .actions = z_acts,
        };
    }

    return free_join_mod.runRulesBatchAdaptive(&h.db, z_rules, .{ .max_iters = max_iters });
}

pub export fn egraph_rel_run_batch_adaptive(
    db: ?*EGraphRelDb,
    rules: ?[*]const EGraphRelRule,
    num_rules: usize,
    max_iters: usize,
    out_saturated: ?*c_int,
    out_iters: ?*usize,
    out_total_matches: ?*usize,
    out_cache_hits: ?*usize,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    if (num_rules > 0 and rules == null) return EGRAPH_ERR_INVALID_ARGS;
    const st = relRunBatchAdaptiveWithAllocator(
        h,
        if (num_rules > 0) rules.?[0..num_rules] else &.{},
        max_iters,
    ) catch |err| return switch (err) {
        error.InvalidArgs => EGRAPH_ERR_INVALID_ARGS,
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
    };
    if (out_saturated) |s| s.* = if (st.saturated) 1 else 0;
    if (out_iters) |it| it.* = st.iterations;
    if (out_total_matches) |tm| tm.* = st.total_matches;
    if (out_cache_hits) |ch| ch.* = st.cache_trie_hits;
    return EGRAPH_OK;
}

pub export fn egraph_hybrid_sync_to_db(
    egraph: ?*EGraphHandle,
    db: ?*EGraphRelDb,
    out_node_table_id: ?*u32,
    out_nodes_projected: ?*usize,
) callconv(.c) c_int {
    const eg_h = egraph orelse return EGRAPH_ERR_INVALID_ARGS;
    const db_h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    _ = eg_h.egraph.rebuild() catch return EGRAPH_ERR_OUT_OF_MEMORY;

    const tid = db_h.db.addTable(.{
        .name = "EGraphNode",
        .arity = 6,
        .n_keys = 6,
    }) catch return EGRAPH_ERR_OUT_OF_MEMORY;

    var projected: usize = 0;
    for (eg_h.egraph.classIds(), eg_h.egraph.classValues()) |cid, eclass| {
        for (eclass.nodes.items) |*node| {
            const ch = node.children();
            const c0: u32 = if (ch.len > 0) eg_h.egraph.find(ch[0]).raw() else EGRAPH_INVALID_ID;
            const c1: u32 = if (ch.len > 1) eg_h.egraph.find(ch[1]).raw() else EGRAPH_INVALID_ID;
            const pay_lo: u32 = @truncate(@as(u64, @bitCast(node.payload)));
            const row = [_]u32{ node.op, pay_lo, @intCast(ch.len), c0, c1, cid.raw() };
            const inserted = db_h.db.insert(tid, &row) catch return EGRAPH_ERR_OUT_OF_MEMORY;
            if (inserted) projected += 1;
        }
    }
    _ = db_h.db.rebuild() catch return EGRAPH_ERR_OUT_OF_MEMORY;
    if (out_node_table_id) |o| o.* = @intFromEnum(tid);
    if (out_nodes_projected) |p| p.* = projected;
    return EGRAPH_OK;
}

pub export fn egraph_hybrid_sync_from_db(
    egraph: ?*EGraphHandle,
    db: ?*EGraphRelDb,
    equiv_table_id: u32,
    out_unions_imported: ?*usize,
) callconv(.c) c_int {
    const eg_h = egraph orelse return EGRAPH_ERR_INVALID_ARGS;
    const db_h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    if (equiv_table_id >= db_h.db.tables.items.len) return EGRAPH_ERR_INVALID_ARGS;
    const tbl = db_h.db.getTable(@enumFromInt(equiv_table_id));
    if (tbl.spec.arity < 2) return EGRAPH_ERR_INVALID_ARGS;

    var imported: usize = 0;
    var ri: u32 = 0;
    while (ri < tbl.num_rows) : (ri += 1) {
        if (!tbl.isAlive(ri)) continue;
        const a = tbl.cols[0].items[ri];
        const b = tbl.cols[1].items[ri];
        if (a >= eg_h.egraph.slab_len or b >= eg_h.egraph.slab_len) continue;
        const merged = eg_h.egraph.union_(@enumFromInt(a), @enumFromInt(b)) catch return EGRAPH_ERR_OUT_OF_MEMORY;
        if (merged) imported += 1;
    }
    if (imported > 0) {
        _ = eg_h.egraph.rebuild() catch return EGRAPH_ERR_OUT_OF_MEMORY;
    }
    if (out_unions_imported) |o| o.* = imported;
    return EGRAPH_OK;
}

// ============================================================================
// G23 (`v1.7.0`): Guard-Certified Proofs, `EGRPH04` Delta-Snapshots & Incremental Cache
// ============================================================================

pub export fn egraph_verify_guard_proof_cert(
    bytes: ?[*]const u8,
    len: usize,
    out_steps_checked: ?*usize,
    out_guard_steps_checked: ?*usize,
) callconv(.c) c_int {
    if (bytes == null or len == 0) return EGRAPH_ERR_INVALID_ARGS;
    const alloc = defaultAllocator();
    const rep = proof_verifier_mod.verifyProofBytes(alloc, bytes.?[0..len], &.{}) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INVALID_ARGS,
    };
    if (out_steps_checked) |s| s.* = rep.steps_checked;
    if (out_guard_steps_checked) |g| g.* = rep.guard_steps_checked;
    return EGRAPH_OK;
}

pub export fn egraph_rel_save_delta_snapshot(
    db: ?*const EGraphRelDb,
    base_egrph03_bytes: ?[*]const u8,
    base_len: usize,
    omit_subsumed_rows: c_int,
    out_delta_bytes: ?*?[*]u8,
    out_delta_len: ?*usize,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    const base_ptr = base_egrph03_bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    const out_b = out_delta_bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    const out_l = out_delta_len orelse return EGRAPH_ERR_INVALID_ARGS;
    out_b.* = null;
    out_l.* = 0;

    const alloc = defaultAllocator();
    const base_slice = base_ptr[0..base_len];
    var base_db = snap.loadDatabaseSnapshot(alloc, base_slice) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INVALID_ARGS,
    };
    defer base_db.deinit();

    var marker = snap.captureDeltaBase(alloc, &base_db, base_slice) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INVALID_ARGS,
    };
    defer marker.deinit(alloc);

    const patch = snap.saveDatabaseDeltaSnapshot(alloc, &h.db, &marker, .{
        .omit_subsumed_rows = omit_subsumed_rows != 0,
    }) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INVALID_ARGS,
    };
    out_b.* = patch.ptr;
    out_l.* = patch.len;
    return EGRAPH_OK;
}

pub export fn egraph_rel_apply_delta_snapshot(
    db: ?*EGraphRelDb,
    base_egrph03_bytes: ?[*]const u8,
    base_len: usize,
    delta_bytes: ?[*]const u8,
    delta_len: usize,
    out_rows_added: ?*usize,
    out_mutations_applied: ?*usize,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    const base_ptr = base_egrph03_bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    const delta_ptr = delta_bytes orelse return EGRAPH_ERR_INVALID_ARGS;

    const st = snap.applyDatabaseDeltaSnapshot(
        h.allocator,
        &h.db,
        base_ptr[0..base_len],
        delta_ptr[0..delta_len],
    ) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INVALID_ARGS,
    };
    if (out_rows_added) |a| a.* = st.rows_added;
    if (out_mutations_applied) |m| m.* = st.rows_deleted + st.rows_subsumed + st.val_updates + st.uf_merges_applied;
    return EGRAPH_OK;
}

pub const EGraphIncrCache = struct {
    allocator: Allocator,
    extractor: incr_mod.IncrementalDagExtractor(DynNode, NoAnalysis, TableCost),
};

pub export fn egraph_incr_create(
    handle: ?*const EGraphHandle,
    roots: ?[*]const u32,
    num_roots: usize,
    op_costs: ?[*]const f64,
    num_ops: usize,
    out_total_cost: ?*f64,
    out_num_segments: ?*usize,
) callconv(.c) ?*EGraphIncrCache {
    const h = handle orelse return null;
    if (num_roots == 0 or roots == null or (num_ops > 0 and op_costs == null)) return null;
    const alloc = defaultAllocator();
    const id_roots = alloc.alloc(Id, num_roots) catch return null;
    defer alloc.free(id_roots);
    for (roots.?[0..num_roots], 0..) |r, i| {
        if (r >= h.egraph.slab_len) return null;
        id_roots[i] = @enumFromInt(r);
    }

    const cache = alloc.create(EGraphIncrCache) catch return null;
    cache.* = .{
        .allocator = alloc,
        .extractor = incr_mod.IncrementalDagExtractor(DynNode, NoAnalysis, TableCost).init(alloc),
    };
    const cf = TableCost{ .costs = if (num_ops > 0) op_costs.?[0..num_ops] else &.{} };
    const st = cache.extractor.build(&h.egraph, &cf, id_roots) catch {
        cache.extractor.deinit();
        alloc.destroy(cache);
        return null;
    };
    if (out_total_cost) |c| c.* = st.total_cost;
    if (out_num_segments) |s| s.* = st.total_segments;
    return cache;
}

pub export fn egraph_incr_destroy(cache: ?*EGraphIncrCache) callconv(.c) void {
    const c = cache orelse return;
    const alloc = c.allocator;
    c.extractor.deinit();
    alloc.destroy(c);
}

pub export fn egraph_incr_update_op_costs(
    cache: ?*EGraphIncrCache,
    handle: ?*const EGraphHandle,
    op_costs: ?[*]const f64,
    num_ops: usize,
    dirty_ops: ?[*]const u32,
    num_dirty_ops: usize,
    out_total_cost: ?*f64,
    out_dirty_segments: ?*usize,
    out_clean_segments_reused: ?*usize,
) callconv(.c) c_int {
    const c = cache orelse return EGRAPH_ERR_INVALID_ARGS;
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    if (num_ops > 0 and op_costs == null) return EGRAPH_ERR_INVALID_ARGS;
    if (num_dirty_ops > 0 and dirty_ops == null) return EGRAPH_ERR_INVALID_ARGS;

    const cf = TableCost{ .costs = if (num_ops > 0) op_costs.?[0..num_ops] else &.{} };
    const st = c.extractor.updateOpCosts(
        &h.egraph,
        &cf,
        if (num_dirty_ops > 0) dirty_ops.?[0..num_dirty_ops] else &.{},
    ) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INTERNAL,
    };
    if (out_total_cost) |tc| tc.* = st.total_cost;
    if (out_dirty_segments) |ds| ds.* = st.dirty_segments;
    if (out_clean_segments_reused) |cs| cs.* = st.clean_segments_reused;
    return EGRAPH_OK;
}

// ============================================================================
// G24 (`v1.8.0`): Zero-Copy Read-Only View (`egraph_ro_*`) & Global ILP Branch-and-Cut
// ============================================================================

pub const EGraphRoView = struct {
    allocator: Allocator,
    view: ro_mod.ReadOnlyView,
};

pub export fn egraph_ro_open(
    bytes: ?[*]const u8,
    len: usize,
    verify_sha256: c_int,
    out_view: ?*?*EGraphRoView,
) callconv(.c) c_int {
    const ptr = bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_view orelse return EGRAPH_ERR_INVALID_ARGS;
    out.* = null;
    if (len == 0) return EGRAPH_ERR_INVALID_SNAPSHOT;

    const alloc = defaultAllocator();
    var view = ro_mod.ReadOnlyView.openWithAllocator(alloc, ptr[0..len], .{
        .verify_sha256 = verify_sha256 != 0,
    }) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INVALID_SNAPSHOT,
    };
    const box = alloc.create(EGraphRoView) catch {
        view.deinit();
        return EGRAPH_ERR_OUT_OF_MEMORY;
    };
    box.* = .{ .allocator = alloc, .view = view };
    out.* = box;
    return EGRAPH_OK;
}

pub export fn egraph_ro_node_count(view: ?*const EGraphRoView) callconv(.c) u32 {
    const v = view orelse return 0;
    return v.view.nodeCount();
}

pub export fn egraph_ro_class_count(view: ?*const EGraphRoView) callconv(.c) u32 {
    const v = view orelse return 0;
    return v.view.classCount();
}

pub export fn egraph_ro_table_count(view: ?*const EGraphRoView) callconv(.c) usize {
    const v = view orelse return 0;
    return v.view.tableCount();
}

pub export fn egraph_ro_total_rows(view: ?*const EGraphRoView) callconv(.c) u32 {
    const v = view orelse return 0;
    return v.view.totalRows();
}

pub export fn egraph_ro_lookup_class(
    view: ?*const EGraphRoView,
    id: u32,
    out_canonical_class: ?*u32,
) callconv(.c) c_int {
    const v = view orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_canonical_class orelse return EGRAPH_ERR_INVALID_ARGS;
    const cid = v.view.lookupClass(id) orelse return EGRAPH_ERR_INVALID_ARGS;
    out.* = cid;
    return EGRAPH_OK;
}

pub export fn egraph_ro_lookup_node(
    view: ?*const EGraphRoView,
    id: u32,
    out_node: ?*EGraphNode,
) callconv(.c) c_int {
    const v = view orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_node orelse return EGRAPH_ERR_INVALID_ARGS;
    const dn = v.view.lookupDynNode(id) orelse return EGRAPH_ERR_INVALID_ARGS;
    var ch: [4]u32 = .{ EGRAPH_INVALID_ID, EGRAPH_INVALID_ID, EGRAPH_INVALID_ID, EGRAPH_INVALID_ID };
    for (0..dn.arity) |i| ch[i] = @intFromEnum(dn.children_buf[i]);
    out.* = .{
        .op = dn.op,
        .arity = dn.arity,
        ._pad = 0,
        .payload = dn.payload,
        .children = ch,
    };
    return EGRAPH_OK;
}

pub export fn egraph_ro_find_table(
    view: ?*const EGraphRoView,
    name: ?[*:0]const u8,
    out_table_idx: ?*usize,
    out_live_rows: ?*u32,
) callconv(.c) c_int {
    const v = view orelse return EGRAPH_ERR_INVALID_ARGS;
    const cname = name orelse return EGRAPH_ERR_INVALID_ARGS;
    const found = v.view.findTable(std.mem.span(cname)) orelse return EGRAPH_ERR_INVALID_ARGS;
    if (out_table_idx) |o| o.* = found.index;
    if (out_live_rows) |r| r.* = found.view.live_rows;
    return EGRAPH_OK;
}

pub export fn egraph_ro_read_cell(
    view: ?*const EGraphRoView,
    table_idx: usize,
    col: usize,
    row: u32,
    out_val: ?*u32,
) callconv(.c) c_int {
    const v = view orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_val orelse return EGRAPH_ERR_INVALID_ARGS;
    const tv = v.view.table(table_idx) orelse return EGRAPH_ERR_INVALID_ARGS;
    const val = tv.getCell(col, row) orelse return EGRAPH_ERR_INVALID_ARGS;
    out.* = val;
    return EGRAPH_OK;
}

pub export fn egraph_ro_close(view: ?*EGraphRoView) callconv(.c) void {
    const v = view orelse return;
    const alloc = v.allocator;
    v.view.deinit();
    alloc.destroy(v);
}

pub const EGraphBranchCutReport = extern struct {
    cost: f64 = 0.0,
    lp_root_bound: f64 = 0.0,
    num_nodes: usize = 0,
    bb_nodes_explored: usize = 0,
    cycle_cuts_added: usize = 0,
    gomory_cuts_added: usize = 0,
    is_exact: c_int = 0,
};

pub export fn egraph_extract_branch_cut(
    handle: ?*const EGraphHandle,
    roots: ?[*]const u32,
    num_roots: usize,
    op_costs: ?[*]const f64,
    num_ops: usize,
    max_bb_nodes: usize,
    out_report: ?*EGraphBranchCutReport,
) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const rep = out_report orelse return EGRAPH_ERR_INVALID_ARGS;
    if (num_roots == 0 or roots == null or (num_ops > 0 and op_costs == null)) return EGRAPH_ERR_INVALID_ARGS;

    const alloc = defaultAllocator();
    const id_roots = alloc.alloc(Id, num_roots) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    defer alloc.free(id_roots);
    for (roots.?[0..num_roots], 0..) |r, i| {
        if (r >= h.egraph.slab_len) return EGRAPH_ERR_INVALID_ARGS;
        id_roots[i] = @enumFromInt(r);
    }

    const cf = TableCost{ .costs = if (num_ops > 0) op_costs.?[0..num_ops] else &.{} };
    var res = branch_cut_mod.extractBranchCutOptimal(
        DynNode,
        NoAnalysis,
        TableCost,
        alloc,
        &h.egraph,
        &cf,
        id_roots,
        .{ .max_bb_nodes = if (max_bb_nodes > 0) max_bb_nodes else 50_000 },
    ) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        error.EmptyRoots, error.UnreachableRoot, error.InvalidCost => EGRAPH_ERR_INVALID_ARGS,
        error.CyclicOrUnsatisfiable => EGRAPH_ERR_INTERNAL,
    };
    defer res.deinit(alloc);

    rep.* = .{
        .cost = res.cost,
        .lp_root_bound = res.lp_root_bound,
        .num_nodes = res.dag.nodes.items.len,
        .bb_nodes_explored = res.bb_nodes_explored,
        .cycle_cuts_added = res.cycle_cuts_added,
        .gomory_cuts_added = res.gomory_cuts_added,
        .is_exact = if (res.is_exact) 1 else 0,
    };
    return EGRAPH_OK;
}

// ============================================================================
// G25 (`v1.9.0`): Unified Auto-Portfolio, Dominator-Scoped E-Graph, Zero-Copy RO
//                 Equi-Join Cursors & Parallel `EGRPH03` Snapshot Writer
// ============================================================================

pub const EGraphAutoExtractReport = extern struct {
    cost: f64 = 0.0,
    num_nodes: usize = 0,
    treewidth_bound: usize = 0,
    articulation_cuts: usize = 0,
    profile_ns: u64 = 0,
    solve_ns: u64 = 0,
    chosen_solver: u8 = 0,
    has_cycles: u8 = 0,
    is_exact: u8 = 0,
    _pad: u8 = 0,
};

pub export fn egraph_extract_exact_auto(
    handle: ?*const EGraphHandle,
    roots: ?[*]const u32,
    num_roots: usize,
    op_costs: ?[*]const f64,
    num_ops: usize,
    force_solver: c_int,
    out_report: ?*EGraphAutoExtractReport,
) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const rep = out_report orelse return EGRAPH_ERR_INVALID_ARGS;
    if (num_roots == 0 or roots == null or (num_ops > 0 and op_costs == null)) return EGRAPH_ERR_INVALID_ARGS;

    const alloc = defaultAllocator();
    const id_roots = alloc.alloc(Id, num_roots) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    defer alloc.free(id_roots);
    for (roots.?[0..num_roots], 0..) |r, i| {
        if (r >= h.egraph.slab_len) return EGRAPH_ERR_INVALID_ARGS;
        id_roots[i] = @enumFromInt(r);
    }

    const forced: ?auto_mod.SolverKind = if (force_solver < 0) null else switch (force_solver) {
        0 => .treewidth,
        1 => .branch_cut,
        2 => .branch_and_bound,
        5 => .hybrid,
        else => return EGRAPH_ERR_INVALID_ARGS,
    };

    const cf = TableCost{ .costs = if (num_ops > 0) op_costs.?[0..num_ops] else &.{} };
    var res = auto_mod.extractExactAuto(
        DynNode,
        NoAnalysis,
        TableCost,
        alloc,
        &h.egraph,
        &cf,
        id_roots,
        .{ .force_solver = forced },
    ) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        error.EGraphNotClean, error.NoAcyclicExtraction, error.InvalidGraph => EGRAPH_ERR_INVALID_ARGS,
        else => EGRAPH_ERR_INTERNAL,
    };
    defer res.deinit(alloc);

    rep.* = .{
        .cost = res.cost,
        .num_nodes = res.dag.nodes.items.len,
        .treewidth_bound = res.profile.treewidth_bound,
        .articulation_cuts = res.profile.articulation_cuts,
        .profile_ns = res.profile.profile_ns,
        .solve_ns = res.solve_ns,
        .chosen_solver = @intFromEnum(res.chosen_solver),
        .has_cycles = if (res.profile.has_cycles) 1 else 0,
        .is_exact = if (res.is_exact) 1 else 0,
    };
    return EGRAPH_OK;
}

pub export fn egraph_scope_push(handle: ?*EGraphHandle, out_depth: ?*usize) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    if (!h.egraph.clean) _ = h.egraph.rebuild() catch return EGRAPH_ERR_OUT_OF_MEMORY;
    const tok = h.egraph.checkpoint() catch return EGRAPH_ERR_OUT_OF_MEMORY;
    if (out_depth) |od| od.* = tok.depth;
    return EGRAPH_OK;
}

pub export fn egraph_scope_assume_eq(
    handle: ?*EGraphHandle,
    a: u32,
    b: u32,
    out_merged: ?*c_int,
) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    if (a >= h.egraph.slab_len or b >= h.egraph.slab_len) return EGRAPH_ERR_INVALID_ARGS;
    const m = h.egraph.unionWithReason(@enumFromInt(a), @enumFromInt(b), "c_scope_eq") catch return EGRAPH_ERR_OUT_OF_MEMORY;
    _ = h.egraph.rebuild() catch return EGRAPH_ERR_OUT_OF_MEMORY;
    if (out_merged) |om| om.* = if (m) 1 else 0;
    return EGRAPH_OK;
}

pub export fn egraph_scope_pop(handle: ?*EGraphHandle) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const d = h.egraph.checkpointDepth();
    if (d == 0) return EGRAPH_ERR_INVALID_ARGS;
    h.egraph.rollback(.{ .depth = d }) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    return EGRAPH_OK;
}

pub export fn egraph_scope_depth(handle: ?*const EGraphHandle) callconv(.c) usize {
    const h = handle orelse return 0;
    return h.egraph.checkpointDepth();
}

pub export fn egraph_ro_scan_eq_count(
    view: ?*const EGraphRoView,
    table_idx: usize,
    col: usize,
    needle: u32,
    out_hits: ?*u64,
) callconv(.c) c_int {
    const v = view orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_hits orelse return EGRAPH_ERR_INVALID_ARGS;
    const tv = v.view.table(table_idx) orelse return EGRAPH_ERR_INVALID_ARGS;
    if (col >= tv.arity) return EGRAPH_ERR_INVALID_ARGS;
    var cur = tv.scanEq(col, needle, tv.isColMonotonic(col));
    var c: u64 = 0;
    while (cur.next() != null) c += 1;
    out.* = c;
    return EGRAPH_OK;
}

pub export fn egraph_ro_join2_count(
    view: ?*const EGraphRoView,
    left_table_idx: usize,
    left_col: usize,
    right_table_idx: usize,
    right_col: usize,
    out_hits: ?*u64,
) callconv(.c) c_int {
    const v = view orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_hits orelse return EGRAPH_ERR_INVALID_ARGS;
    const lv = v.view.table(left_table_idx) orelse return EGRAPH_ERR_INVALID_ARGS;
    const rv = v.view.table(right_table_idx) orelse return EGRAPH_ERR_INVALID_ARGS;
    if (left_col >= lv.arity or right_col >= rv.arity) return EGRAPH_ERR_INVALID_ARGS;
    var j = ro_mod.ReadOnlyEquiJoin2.init(lv, left_col, rv, right_col);
    out.* = j.countAll();
    return EGRAPH_OK;
}

pub export fn egraph_ro_join3_count(
    view: ?*const EGraphRoView,
    t0_idx: usize,
    c0: usize,
    t1_idx: usize,
    c1_left: usize,
    c1_right: usize,
    t2_idx: usize,
    c2: usize,
    out_hits: ?*u64,
) callconv(.c) c_int {
    const v = view orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_hits orelse return EGRAPH_ERR_INVALID_ARGS;
    const v0 = v.view.table(t0_idx) orelse return EGRAPH_ERR_INVALID_ARGS;
    const v1 = v.view.table(t1_idx) orelse return EGRAPH_ERR_INVALID_ARGS;
    const v2 = v.view.table(t2_idx) orelse return EGRAPH_ERR_INVALID_ARGS;
    if (c0 >= v0.arity or c1_left >= v1.arity or c1_right >= v1.arity or c2 >= v2.arity) return EGRAPH_ERR_INVALID_ARGS;
    var j = ro_mod.ReadOnlyEquiJoin3.init(v0, c0, v1, c1_left, c1_right, v2, c2);
    out.* = j.countAll();
    return EGRAPH_OK;
}

pub export fn egraph_rel_save_snapshot_parallel(
    db: ?*const EGraphRelDb,
    num_threads: usize,
    out_bytes: ?*?[*]u8,
    out_len: ?*usize,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    const ob = out_bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    const ol = out_len orelse return EGRAPH_ERR_INVALID_ARGS;
    const alloc = defaultAllocator();

    var pool_opt: ?*parallel_mod.ParallelPool = null;
    if (num_threads > 1) {
        pool_opt = parallel_mod.ParallelPool.init(alloc, num_threads) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    }
    defer if (pool_opt) |p| p.deinit();

    const bytes = snap.saveDatabaseSnapshotParallel(alloc, &h.db, pool_opt) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INVALID_SNAPSHOT,
    };
    ob.* = if (bytes.len > 0) bytes.ptr else null;
    ol.* = bytes.len;
    return EGRAPH_OK;
}

// ============================================================================
// G26 (v2.0.0): Hybrid Treewidth+ILP Extractor, Scoped Relational DB, & Parallel Merkle-SHA-256 EGRPH03
// ============================================================================

pub const EGraphHybridExtractReport = extern struct {
    cost: f64 = 0.0,
    num_nodes: usize = 0,
    total_classes: usize = 0,
    active_separators: usize = 0,
    num_regions: usize = 0,
    corridor_regions_tw: usize = 0,
    pocket_regions_bc: usize = 0,
    fallback_regions_bnb: usize = 0,
    decompose_ns: u64 = 0,
    solve_ns: u64 = 0,
    is_exact: u8 = 0,
    _pad: [7]u8 = .{0} ** 7,
};

pub export fn egraph_extract_hybrid(
    handle: ?*const EGraphHandle,
    roots: ?[*]const u32,
    num_roots: usize,
    op_costs: ?[*]const f64,
    num_ops: usize,
    num_threads: usize,
    out_report: ?*EGraphHybridExtractReport,
) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const rep = out_report orelse return EGRAPH_ERR_INVALID_ARGS;
    if (num_roots == 0 or roots == null or (num_ops > 0 and op_costs == null)) return EGRAPH_ERR_INVALID_ARGS;

    const alloc = defaultAllocator();
    const id_roots = alloc.alloc(Id, num_roots) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    defer alloc.free(id_roots);
    for (roots.?[0..num_roots], 0..) |r, i| {
        if (r >= h.egraph.slab_len) return EGRAPH_ERR_INVALID_ARGS;
        id_roots[i] = @enumFromInt(r);
    }

    var pool_opt: ?*parallel_mod.ParallelPool = null;
    if (num_threads > 1) {
        pool_opt = parallel_mod.ParallelPool.init(alloc, num_threads) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    }
    defer if (pool_opt) |p| p.deinit();

    const cf = TableCost{ .costs = if (num_ops > 0) op_costs.?[0..num_ops] else &.{} };
    var res = hybrid_extract_mod.extractHybridTreewidthIlp(
        DynNode,
        NoAnalysis,
        TableCost,
        alloc,
        &h.egraph,
        &cf,
        id_roots,
        .{ .pool = pool_opt },
    ) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        error.EGraphNotClean, error.NoAcyclicExtraction, error.InvalidGraph => EGRAPH_ERR_INVALID_ARGS,
        else => EGRAPH_ERR_INTERNAL,
    };
    defer res.deinit(alloc);

    rep.* = .{
        .cost = res.cost,
        .num_nodes = res.dag.nodes.items.len,
        .total_classes = res.stats.total_classes,
        .active_separators = res.stats.active_separators,
        .num_regions = res.stats.num_regions,
        .corridor_regions_tw = res.stats.corridor_regions_tw,
        .pocket_regions_bc = res.stats.pocket_regions_bc,
        .fallback_regions_bnb = res.stats.fallback_regions_bnb,
        .decompose_ns = res.stats.decompose_ns,
        .solve_ns = res.stats.solve_ns,
        .is_exact = if (res.is_exact) 1 else 0,
    };
    return EGRAPH_OK;
}

pub export fn egraph_rel_scope_push(db: ?*EGraphRelDb, out_depth: ?*usize) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    _ = h.db.rebuild() catch return EGRAPH_ERR_OUT_OF_MEMORY;
    const tok = h.db.checkpoint() catch return EGRAPH_ERR_OUT_OF_MEMORY;
    if (out_depth) |od| od.* = tok.depth;
    return EGRAPH_OK;
}

pub export fn egraph_rel_scope_pop(db: ?*EGraphRelDb) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    const d = h.db.checkpointDepth();
    if (d == 0) return EGRAPH_ERR_INVALID_ARGS;
    h.db.rollback(.{ .depth = d }) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    return EGRAPH_OK;
}

pub export fn egraph_rel_scope_depth(db: ?*const EGraphRelDb) callconv(.c) usize {
    const h = db orelse return 0;
    return h.db.checkpointDepth();
}

pub export fn egraph_rel_save_snapshot_merkle_parallel(
    db: ?*const EGraphRelDb,
    num_threads: usize,
    out_bytes: ?*?[*]u8,
    out_len: ?*usize,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    const ob = out_bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    const ol = out_len orelse return EGRAPH_ERR_INVALID_ARGS;
    const alloc = defaultAllocator();

    var pool_opt: ?*parallel_mod.ParallelPool = null;
    if (num_threads > 1) {
        pool_opt = parallel_mod.ParallelPool.init(alloc, num_threads) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    }
    defer if (pool_opt) |p| p.deinit();

    const bytes = snap.saveDatabaseSnapshotParallelMerkle(alloc, &h.db, pool_opt) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INVALID_SNAPSHOT,
    };
    ob.* = if (bytes.len > 0) bytes.ptr else null;
    ol.* = bytes.len;
    return EGRAPH_OK;
}

pub export fn egraph_rel_verify_snapshot_parallel(
    bytes: ?[*]const u8,
    len: usize,
    num_threads: usize,
    out_is_merkle: ?*c_int,
    out_total_rows: ?*u32,
) callconv(.c) c_int {
    if (bytes == null or len == 0) return EGRAPH_ERR_INVALID_ARGS;
    const alloc = defaultAllocator();
    var pool_opt: ?*parallel_mod.ParallelPool = null;
    if (num_threads > 1) {
        pool_opt = parallel_mod.ParallelPool.init(alloc, num_threads) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    }
    defer if (pool_opt) |p| p.deinit();

    const hdr = snap.verifyDatabaseSnapshotParallel(bytes.?[0..len], pool_opt) catch return EGRAPH_ERR_INVALID_SNAPSHOT;
    if (out_is_merkle) |om| om.* = if ((hdr.flags & snap.flag_unified_merkle_sha256) != 0) 1 else 0;
    if (out_total_rows) |orows| orows.* = hdr.total_rows;
    return EGRAPH_OK;
}

// ============================================================================
// G27 (v2.1.0): 2-Vertex Cut (k<=2) Hybrid Extractor & Zero-Alloc SIMD RO Range / Semi-Join / Group-By
// ============================================================================

pub const EGraphHybridK2Report = extern struct {
    cost: f64 = 0.0,
    num_nodes: usize = 0,
    total_classes: usize = 0,
    active_separators: usize = 0,
    two_vertex_cuts: usize = 0,
    two_cut_dp_states: usize = 0,
    num_regions: usize = 0,
    corridor_regions_tw: usize = 0,
    pocket_regions_bc: usize = 0,
    fallback_regions_bnb: usize = 0,
    decompose_ns: u64 = 0,
    solve_ns: u64 = 0,
    is_exact: u8 = 0,
    _pad: [7]u8 = .{0} ** 7,
};

pub export fn egraph_extract_hybrid_k2(
    handle: ?*const EGraphHandle,
    roots: ?[*]const u32,
    num_roots: usize,
    op_costs: ?[*]const f64,
    num_ops: usize,
    num_threads: usize,
    out_report: ?*EGraphHybridK2Report,
) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const rep = out_report orelse return EGRAPH_ERR_INVALID_ARGS;
    if (num_roots == 0 or roots == null or (num_ops > 0 and op_costs == null)) return EGRAPH_ERR_INVALID_ARGS;

    const alloc = defaultAllocator();
    const id_roots = alloc.alloc(Id, num_roots) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    defer alloc.free(id_roots);
    for (roots.?[0..num_roots], 0..) |r, i| {
        if (r >= h.egraph.slab_len) return EGRAPH_ERR_INVALID_ARGS;
        id_roots[i] = @enumFromInt(r);
    }

    var pool_opt: ?*parallel_mod.ParallelPool = null;
    if (num_threads > 1) {
        pool_opt = parallel_mod.ParallelPool.init(alloc, num_threads) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    }
    defer if (pool_opt) |p| p.deinit();

    const cf = TableCost{ .costs = if (num_ops > 0) op_costs.?[0..num_ops] else &.{} };
    var res = hybrid_extract_mod.extractHybridTreewidthIlp(
        DynNode,
        NoAnalysis,
        TableCost,
        alloc,
        &h.egraph,
        &cf,
        id_roots,
        .{ .pool = pool_opt },
    ) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        error.EGraphNotClean, error.NoAcyclicExtraction, error.InvalidGraph => EGRAPH_ERR_INVALID_ARGS,
        else => EGRAPH_ERR_INTERNAL,
    };
    defer res.deinit(alloc);

    rep.* = .{
        .cost = res.cost,
        .num_nodes = res.dag.nodes.items.len,
        .total_classes = res.stats.total_classes,
        .active_separators = res.stats.active_separators,
        .two_vertex_cuts = res.stats.two_vertex_cuts,
        .two_cut_dp_states = res.stats.two_cut_dp_states,
        .num_regions = res.stats.num_regions,
        .corridor_regions_tw = res.stats.corridor_regions_tw,
        .pocket_regions_bc = res.stats.pocket_regions_bc,
        .fallback_regions_bnb = res.stats.fallback_regions_bnb,
        .decompose_ns = res.stats.decompose_ns,
        .solve_ns = res.stats.solve_ns,
        .is_exact = if (res.is_exact) 1 else 0,
    };
    return EGRAPH_OK;
}

pub export fn egraph_ro_scan_range_count(
    view: ?*const EGraphRoView,
    table_idx: usize,
    col: usize,
    lo: u32,
    hi: u32,
    out_hits: ?*u64,
) callconv(.c) c_int {
    const v = view orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_hits orelse return EGRAPH_ERR_INVALID_ARGS;
    const tv = v.view.table(table_idx) orelse return EGRAPH_ERR_INVALID_ARGS;
    if (col >= tv.arity) return EGRAPH_ERR_INVALID_ARGS;
    var cur = tv.scanRange(col, lo, hi, null);
    out.* = cur.countAll();
    return EGRAPH_OK;
}

pub export fn egraph_ro_semi_join_count(
    view: ?*const EGraphRoView,
    left_table_idx: usize,
    left_col: usize,
    right_table_idx: usize,
    right_col: usize,
    out_hits: ?*u64,
) callconv(.c) c_int {
    const v = view orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_hits orelse return EGRAPH_ERR_INVALID_ARGS;
    const lv = v.view.table(left_table_idx) orelse return EGRAPH_ERR_INVALID_ARGS;
    const rv = v.view.table(right_table_idx) orelse return EGRAPH_ERR_INVALID_ARGS;
    if (left_col >= lv.arity or right_col >= rv.arity) return EGRAPH_ERR_INVALID_ARGS;
    var cur = ro_mod.ReadOnlySemiJoin.init(lv, left_col, rv, right_col);
    out.* = cur.countAll();
    return EGRAPH_OK;
}

pub export fn egraph_ro_anti_join_count(
    view: ?*const EGraphRoView,
    left_table_idx: usize,
    left_col: usize,
    right_table_idx: usize,
    right_col: usize,
    out_hits: ?*u64,
) callconv(.c) c_int {
    const v = view orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_hits orelse return EGRAPH_ERR_INVALID_ARGS;
    const lv = v.view.table(left_table_idx) orelse return EGRAPH_ERR_INVALID_ARGS;
    const rv = v.view.table(right_table_idx) orelse return EGRAPH_ERR_INVALID_ARGS;
    if (left_col >= lv.arity or right_col >= rv.arity) return EGRAPH_ERR_INVALID_ARGS;
    var cur = ro_mod.ReadOnlyAntiJoin.init(lv, left_col, rv, right_col);
    out.* = cur.countAll();
    return EGRAPH_OK;
}

pub const EGraphRoGroupBySummary = extern struct {
    num_groups: u64 = 0,
    total_rows: u64 = 0,
    global_min: u32 = 0,
    global_max: u32 = 0,
    total_sum: u64 = 0,
};

pub export fn egraph_ro_group_by_sorted(
    view: ?*const EGraphRoView,
    table_idx: usize,
    key_col: usize,
    val_col: usize,
    out_summary: ?*EGraphRoGroupBySummary,
) callconv(.c) c_int {
    const v = view orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_summary orelse return EGRAPH_ERR_INVALID_ARGS;
    const tv = v.view.table(table_idx) orelse return EGRAPH_ERR_INVALID_ARGS;
    if (key_col >= tv.arity or val_col >= tv.arity) return EGRAPH_ERR_INVALID_ARGS;
    var cur = tv.groupBySorted(key_col, val_col);
    var sum = EGraphRoGroupBySummary{};
    var gmin: u32 = std.math.maxInt(u32);
    var gmax: u32 = 0;
    while (cur.next()) |g| {
        sum.num_groups += 1;
        sum.total_rows += g.count;
        if (g.min_val < gmin) gmin = g.min_val;
        if (g.max_val > gmax) gmax = g.max_val;
        sum.total_sum += g.sum_val;
    }
    if (sum.num_groups > 0) {
        sum.global_min = gmin;
        sum.global_max = gmax;
    }
    out.* = sum;
    return EGRAPH_OK;
}

// ============================================================================
// G28 (v2.2.0): ScopedHybridEngine, IncrementalHybridExtractor & EGRPH05 ABI
// ============================================================================

pub const EGraphScopedHybrid = struct {
    allocator: Allocator,
    hybrid: hybrid_mod.HybridEngine(DynNode, NoAnalysis),
    scoped: scoped_hybrid_mod.ScopedHybridEngine(DynNode, NoAnalysis),
    owned_names: std.ArrayList([]u8) = .empty,
};

pub const EGraphIncrHybrid = struct {
    allocator: Allocator,
    ext: hybrid_extract_mod.IncrementalHybridExtractor(DynNode, NoAnalysis),
};

pub const EGraphIncrHybridReport = extern struct {
    cost: f64 = 0.0,
    total_classes: usize = 0,
    active_separators: usize = 0,
    two_vertex_cuts: usize = 0,
    three_vertex_cuts: usize = 0,
    num_regions: usize = 0,
    dirty_tasks_solved: usize = 0,
    clean_tasks_reused: usize = 0,
    total_tasks: usize = 0,
    solve_ns: u64 = 0,
    max_cut_width: u8 = 0,
    is_exact: u8 = 0,
    _pad: [6]u8 = .{0} ** 6,
};

pub export fn egraph_hybrid_scope_new() callconv(.c) ?*EGraphScopedHybrid {
    const alloc = defaultAllocator();
    const h = alloc.create(EGraphScopedHybrid) catch return null;
    h.allocator = alloc;
    h.hybrid = hybrid_mod.HybridEngine(DynNode, NoAnalysis).init(alloc);
    h.scoped = scoped_hybrid_mod.ScopedHybridEngine(DynNode, NoAnalysis).init(alloc, &h.hybrid);
    h.owned_names = .empty;
    h.scoped.enableProofs() catch {
        h.scoped.deinit();
        h.hybrid.deinit();
        alloc.destroy(h);
        return null;
    };
    return h;
}

pub export fn egraph_hybrid_scope_free(eng: ?*EGraphScopedHybrid) callconv(.c) void {
    const h = eng orelse return;
    const alloc = h.allocator;
    h.scoped.deinit();
    h.hybrid.deinit();
    for (h.owned_names.items) |nm| alloc.free(nm);
    h.owned_names.deinit(alloc);
    alloc.destroy(h);
}

pub export fn egraph_hybrid_scope_add_node(
    eng: ?*EGraphScopedHybrid,
    op: u16,
    payload: i64,
    children: ?[*]const u32,
    num_children: usize,
    out_id: ?*u32,
) callconv(.c) c_int {
    const h = eng orelse return EGRAPH_ERR_INVALID_ARGS;
    if (num_children > DynNode.max_arity or (num_children > 0 and children == null)) return EGRAPH_ERR_INVALID_ARGS;
    var node = DynNode{ .op = op, .payload = payload, .arity = @intCast(num_children) };
    for (0..num_children) |i| {
        const cid = children.?[i];
        if (cid >= h.hybrid.egraph.slab_len) return EGRAPH_ERR_INVALID_ARGS;
        node.children_buf[i] = @enumFromInt(cid);
    }
    const id = h.hybrid.egraph.add(node) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    if (out_id) |o| o.* = @intFromEnum(id);
    return EGRAPH_OK;
}

pub export fn egraph_hybrid_scope_find(
    eng: ?*const EGraphScopedHybrid,
    id: u32,
    out_canon: ?*u32,
) callconv(.c) c_int {
    const h = eng orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_canon orelse return EGRAPH_ERR_INVALID_ARGS;
    if (id >= h.hybrid.egraph.slab_len) return EGRAPH_ERR_INVALID_ARGS;
    out.* = @intFromEnum(h.hybrid.egraph.find(@enumFromInt(id)));
    return EGRAPH_OK;
}

pub export fn egraph_hybrid_scope_add_table(
    eng: ?*EGraphScopedHybrid,
    name: ?[*]const u8,
    name_len: usize,
    arity: u8,
    n_keys: u8,
    eq_sort_mask: u16,
    merge_policy: u8,
    out_tid: ?*u32,
) callconv(.c) c_int {
    const h = eng orelse return EGRAPH_ERR_INVALID_ARGS;
    if (name == null or name_len == 0 or arity == 0 or arity > rel_mod.max_arity or n_keys == 0 or n_keys > arity) {
        return EGRAPH_ERR_INVALID_ARGS;
    }
    const policy: rel_mod.MergePolicy = switch (merge_policy) {
        EGRAPH_REL_MERGE_OVERWRITE => .overwrite,
        EGRAPH_REL_MERGE_KEEP_OLD => .keep_old,
        EGRAPH_REL_MERGE_MIN => .min,
        EGRAPH_REL_MERGE_MAX => .max,
        EGRAPH_REL_MERGE_SUM_SAT => .sum_sat,
        EGRAPH_REL_MERGE_BIT_OR => .bit_or,
        EGRAPH_REL_MERGE_BIT_AND => .bit_and,
        EGRAPH_REL_MERGE_INTERVAL_MEET => .interval_meet,
        EGRAPH_REL_MERGE_INTERVAL_JOIN => .interval_join,
        else => return EGRAPH_ERR_INVALID_ARGS,
    };
    const nm = h.allocator.dupe(u8, name.?[0..name_len]) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    h.owned_names.ensureUnusedCapacity(h.allocator, 1) catch {
        h.allocator.free(nm);
        return EGRAPH_ERR_OUT_OF_MEMORY;
    };
    const tid = h.hybrid.db.addTable(.{
        .name = nm,
        .arity = arity,
        .n_keys = n_keys,
        .eq_sort_mask = eq_sort_mask,
        .merge = policy,
    }) catch {
        h.allocator.free(nm);
        return EGRAPH_ERR_OUT_OF_MEMORY;
    };
    h.owned_names.appendAssumeCapacity(nm);
    if (out_tid) |o| o.* = @intFromEnum(tid);
    return EGRAPH_OK;
}

pub export fn egraph_hybrid_scope_insert_fact(
    eng: ?*EGraphScopedHybrid,
    tid: u32,
    row: ?[*]const u32,
    len: usize,
) callconv(.c) c_int {
    const h = eng orelse return EGRAPH_ERR_INVALID_ARGS;
    if (row == null or tid >= h.hybrid.db.tables.items.len) return EGRAPH_ERR_INVALID_ARGS;
    if (len != h.hybrid.db.getTable(@enumFromInt(tid)).spec.arity) return EGRAPH_ERR_INVALID_ARGS;
    _ = h.hybrid.db.insert(@enumFromInt(tid), row.?[0..len]) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    return EGRAPH_OK;
}

pub export fn egraph_hybrid_scope_table_live_rows(
    eng: ?*const EGraphScopedHybrid,
    tid: u32,
    out_live: ?*u32,
) callconv(.c) c_int {
    const h = eng orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_live orelse return EGRAPH_ERR_INVALID_ARGS;
    if (tid >= h.hybrid.db.tables.items.len) return EGRAPH_ERR_INVALID_ARGS;
    out.* = @intCast(h.hybrid.db.getTable(@enumFromInt(tid)).live_rows);
    return EGRAPH_OK;
}

pub export fn egraph_hybrid_scope_push(
    eng: ?*EGraphScopedHybrid,
    block_id: u32,
    out_depth: ?*usize,
) callconv(.c) c_int {
    const h = eng orelse return EGRAPH_ERR_INVALID_ARGS;
    h.scoped.pushBlock(block_id, &.{}) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    if (out_depth) |o| o.* = h.scoped.depth();
    return EGRAPH_OK;
}

pub export fn egraph_hybrid_scope_pop(eng: ?*EGraphScopedHybrid) callconv(.c) c_int {
    const h = eng orelse return EGRAPH_ERR_INVALID_ARGS;
    h.scoped.popBlock() catch |err| return switch (err) {
        error.NoActiveBlock => EGRAPH_ERR_INVALID_ARGS,
        else => EGRAPH_ERR_INTERNAL,
    };
    return EGRAPH_OK;
}

pub export fn egraph_hybrid_scope_assume(
    eng: ?*EGraphScopedHybrid,
    lhs: u32,
    rhs: u32,
    reason: ?[*]const u8,
    reason_len: usize,
) callconv(.c) c_int {
    const h = eng orelse return EGRAPH_ERR_INVALID_ARGS;
    if (lhs >= h.hybrid.egraph.slab_len or rhs >= h.hybrid.egraph.slab_len) return EGRAPH_ERR_INVALID_ARGS;
    const r_str: []const u8 = if (reason != null and reason_len > 0) reason.?[0..reason_len] else "c99_assume";
    const ca = h.hybrid.egraph.find(@enumFromInt(lhs));
    const cb = h.hybrid.egraph.find(@enumFromInt(rhs));
    if (ca != cb) {
        _ = h.hybrid.egraph.unionWithReason(ca, cb, r_str) catch return EGRAPH_ERR_OUT_OF_MEMORY;
        h.scoped.touched_eg_classes.append(h.allocator, ca) catch return EGRAPH_ERR_OUT_OF_MEMORY;
        h.scoped.touched_eg_classes.append(h.allocator, cb) catch return EGRAPH_ERR_OUT_OF_MEMORY;
        _ = h.hybrid.egraph.rebuild() catch return EGRAPH_ERR_OUT_OF_MEMORY;
    }
    const ra = h.hybrid.ensureRelId(ca) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    const rb = h.hybrid.ensureRelId(cb) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    if (h.hybrid.db.find(ra) != h.hybrid.db.find(rb)) {
        _ = h.hybrid.db.unionWithRule(ra, rb, r_str) catch return EGRAPH_ERR_OUT_OF_MEMORY;
        _ = h.hybrid.db.rebuild() catch return EGRAPH_ERR_OUT_OF_MEMORY;
    }
    return EGRAPH_OK;
}

pub export fn egraph_hybrid_scope_sync_bidirectional(eng: ?*EGraphScopedHybrid) callconv(.c) c_int {
    const h = eng orelse return EGRAPH_ERR_INVALID_ARGS;
    if (!h.hybrid.egraph.clean) _ = h.hybrid.egraph.rebuild() catch return EGRAPH_ERR_OUT_OF_MEMORY;
    _ = h.hybrid.db.rebuild() catch return EGRAPH_ERR_OUT_OF_MEMORY;
    _ = h.hybrid.syncEGraphToDb() catch return EGRAPH_ERR_OUT_OF_MEMORY;
    _ = h.hybrid.syncDbToEGraph() catch return EGRAPH_ERR_OUT_OF_MEMORY;
    return EGRAPH_OK;
}

pub export fn egraph_hybrid_scope_extract_auto(
    eng: ?*const EGraphScopedHybrid,
    roots: ?[*]const u32,
    num_roots: usize,
    op_costs: ?[*]const f64,
    num_ops: usize,
    out_report: ?*EGraphAutoExtractReport,
) callconv(.c) c_int {
    const h = eng orelse return EGRAPH_ERR_INVALID_ARGS;
    const rep = out_report orelse return EGRAPH_ERR_INVALID_ARGS;
    if (num_roots == 0 or roots == null or (num_ops > 0 and op_costs == null)) return EGRAPH_ERR_INVALID_ARGS;
    const alloc = defaultAllocator();
    const id_roots = alloc.alloc(Id, num_roots) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    defer alloc.free(id_roots);
    for (roots.?[0..num_roots], 0..) |r, i| {
        if (r >= h.hybrid.egraph.slab_len) return EGRAPH_ERR_INVALID_ARGS;
        id_roots[i] = @enumFromInt(r);
    }
    const cf = TableCost{ .costs = if (num_ops > 0) op_costs.?[0..num_ops] else &.{} };
    var res = auto_mod.extractExactAuto(DynNode, NoAnalysis, TableCost, alloc, &h.hybrid.egraph, &cf, id_roots, .{}) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        error.EGraphNotClean, error.NoAcyclicExtraction, error.InvalidGraph => EGRAPH_ERR_INVALID_ARGS,
        else => EGRAPH_ERR_INTERNAL,
    };
    defer res.deinit(alloc);
    rep.* = .{
        .cost = res.cost,
        .num_nodes = res.dag.nodes.items.len,
        .treewidth_bound = res.profile.treewidth_bound,
        .articulation_cuts = res.profile.articulation_cuts,
        .profile_ns = res.profile.profile_ns,
        .solve_ns = res.solve_ns,
        .chosen_solver = @intFromEnum(res.chosen_solver),
        .has_cycles = if (res.profile.has_cycles) 1 else 0,
        .is_exact = if (res.is_exact) 1 else 0,
    };
    return EGRAPH_OK;
}

pub export fn egraph_hybrid_scope_export_proof(
    eng: ?*EGraphScopedHybrid,
    lhs: u32,
    rhs: u32,
    out_bytes: ?*?[*]u8,
    out_len: ?*usize,
) callconv(.c) c_int {
    const h = eng orelse return EGRAPH_ERR_INVALID_ARGS;
    const ob = out_bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    const ol = out_len orelse return EGRAPH_ERR_INVALID_ARGS;
    if (lhs >= h.hybrid.egraph.slab_len or rhs >= h.hybrid.egraph.slab_len) return EGRAPH_ERR_INVALID_ARGS;
    const alloc = defaultAllocator();
    const bytes = h.scoped.exportBlockProofBytes(alloc, @enumFromInt(lhs), @enumFromInt(rhs)) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INVALID_ARGS,
    };
    ob.* = if (bytes.len > 0) bytes.ptr else null;
    ol.* = bytes.len;
    return EGRAPH_OK;
}

pub export fn egraph_incr_hybrid_new() callconv(.c) ?*EGraphIncrHybrid {
    const alloc = defaultAllocator();
    const h = alloc.create(EGraphIncrHybrid) catch return null;
    h.* = .{
        .allocator = alloc,
        .ext = hybrid_extract_mod.IncrementalHybridExtractor(DynNode, NoAnalysis).init(alloc),
    };
    return h;
}

pub export fn egraph_incr_hybrid_free(ext: ?*EGraphIncrHybrid) callconv(.c) void {
    const h = ext orelse return;
    const alloc = h.allocator;
    h.ext.deinit();
    alloc.destroy(h);
}

pub export fn egraph_incr_hybrid_build(
    ext: ?*EGraphIncrHybrid,
    handle: ?*const EGraphHandle,
    roots: ?[*]const u32,
    num_roots: usize,
    op_costs: ?[*]const f64,
    num_ops: usize,
    num_threads: usize,
    out_report: ?*EGraphIncrHybridReport,
) callconv(.c) c_int {
    const x = ext orelse return EGRAPH_ERR_INVALID_ARGS;
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const rep = out_report orelse return EGRAPH_ERR_INVALID_ARGS;
    if (num_roots == 0 or roots == null or (num_ops > 0 and op_costs == null)) return EGRAPH_ERR_INVALID_ARGS;

    const alloc = x.allocator;
    const id_roots = alloc.alloc(Id, num_roots) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    defer alloc.free(id_roots);
    for (roots.?[0..num_roots], 0..) |r, i| {
        if (r >= h.egraph.slab_len) return EGRAPH_ERR_INVALID_ARGS;
        id_roots[i] = @enumFromInt(r);
    }

    var pool_opt: ?*parallel_mod.ParallelPool = null;
    if (num_threads > 1) {
        pool_opt = parallel_mod.ParallelPool.init(alloc, num_threads) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    }
    defer if (pool_opt) |p| p.deinit();

    const cf = TableCost{ .costs = if (num_ops > 0) op_costs.?[0..num_ops] else &.{} };
    var res = x.ext.build(TableCost, &h.egraph, &cf, id_roots, .{ .pool = pool_opt }) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        error.EGraphNotClean, error.NoAcyclicExtraction, error.InvalidGraph => EGRAPH_ERR_INVALID_ARGS,
        else => EGRAPH_ERR_INTERNAL,
    };
    defer res.deinit(alloc);

    rep.* = .{
        .cost = res.cost,
        .total_classes = res.stats.total_classes,
        .active_separators = res.stats.active_separators,
        .two_vertex_cuts = res.stats.two_vertex_cuts,
        .three_vertex_cuts = res.stats.three_vertex_cuts,
        .num_regions = res.stats.num_regions,
        .dirty_tasks_solved = x.ext.regions.len,
        .clean_tasks_reused = 0,
        .total_tasks = x.ext.regions.len,
        .solve_ns = res.stats.solve_ns,
        .max_cut_width = res.stats.max_cut_width,
        .is_exact = if (res.is_exact) 1 else 0,
    };
    return EGRAPH_OK;
}

pub export fn egraph_incr_hybrid_update_costs(
    ext: ?*EGraphIncrHybrid,
    handle: ?*const EGraphHandle,
    op_costs: ?[*]const f64,
    num_ops: usize,
    num_threads: usize,
    out_report: ?*EGraphIncrHybridReport,
) callconv(.c) c_int {
    const x = ext orelse return EGRAPH_ERR_INVALID_ARGS;
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const rep = out_report orelse return EGRAPH_ERR_INVALID_ARGS;
    if (num_ops > 0 and op_costs == null) return EGRAPH_ERR_INVALID_ARGS;

    const alloc = x.allocator;
    var pool_opt: ?*parallel_mod.ParallelPool = null;
    if (num_threads > 1) {
        pool_opt = parallel_mod.ParallelPool.init(alloc, num_threads) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    }
    defer if (pool_opt) |p| p.deinit();

    const cf = TableCost{ .costs = if (num_ops > 0) op_costs.?[0..num_ops] else &.{} };
    var res = x.ext.updateCosts(TableCost, &h.egraph, &cf, .{ .pool = pool_opt }) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        error.EGraphNotClean, error.NoAcyclicExtraction, error.InvalidGraph => EGRAPH_ERR_INVALID_ARGS,
        else => EGRAPH_ERR_INTERNAL,
    };
    defer res.deinit(alloc);

    rep.* = .{
        .cost = res.cost,
        .total_classes = res.stats.total_classes,
        .active_separators = res.stats.active_separators,
        .two_vertex_cuts = res.stats.two_vertex_cuts,
        .three_vertex_cuts = res.stats.three_vertex_cuts,
        .num_regions = res.stats.num_regions,
        .dirty_tasks_solved = res.dirty_tasks_solved,
        .clean_tasks_reused = res.clean_tasks_reused,
        .total_tasks = res.total_tasks,
        .solve_ns = res.stats.solve_ns,
        .max_cut_width = res.stats.max_cut_width,
        .is_exact = if (res.is_exact) 1 else 0,
    };
    return EGRAPH_OK;
}

pub export fn egraph_rel_save_snapshot_v5(
    db: ?*const EGraphRelDb,
    merkle_sha256: c_int,
    num_threads: usize,
    out_bytes: ?*?[*]u8,
    out_len: ?*usize,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    const ob = out_bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    const ol = out_len orelse return EGRAPH_ERR_INVALID_ARGS;
    const alloc = defaultAllocator();

    var pool_opt: ?*parallel_mod.ParallelPool = null;
    if (num_threads > 1) {
        pool_opt = parallel_mod.ParallelPool.init(alloc, num_threads) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    }
    defer if (pool_opt) |p| p.deinit();

    const bytes = snap.saveDatabaseSnapshotEgrph05(alloc, &h.db, .{
        .merkle_sha256 = merkle_sha256 != 0,
        .pool = pool_opt,
    }) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INVALID_SNAPSHOT,
    };
    ob.* = if (bytes.len > 0) bytes.ptr else null;
    ol.* = bytes.len;
    return EGRAPH_OK;
}

pub export fn egraph_ro_col_encoding(
    view: ?*const EGraphRoView,
    table_idx: usize,
    col: usize,
    out_encoding: ?*u8,
) callconv(.c) c_int {
    const v = view orelse return EGRAPH_ERR_INVALID_ARGS;
    const out = out_encoding orelse return EGRAPH_ERR_INVALID_ARGS;
    const tv = v.view.table(table_idx) orelse return EGRAPH_ERR_INVALID_ARGS;
    if (col >= tv.arity) return EGRAPH_ERR_INVALID_ARGS;
    out.* = @intFromEnum(tv.colEncoding(col));
    return EGRAPH_OK;
}

// ============================================================================
// G29 (`v2.3.0`): Multi-Root Pareto Hybrid, Parallel ReadOnlyView, & DeltaChain
// ============================================================================

pub const EGraphDeltaChain = struct {
    chain: ro_mod.ReadOnlyDeltaChain,
};

pub const EGraphHybridParetoPoint = extern struct {
    cost: f64,
    resource: u64,
    num_nodes: usize,
};

pub const EGraphGroupBySummary = extern struct {
    num_groups: u64,
    total_rows: u64,
    global_min: u32,
    global_max: u32,
    total_sum: u64,
};

pub export fn egraph_extract_hybrid_pareto(
    handle: ?*const EGraphHandle,
    roots: ?[*]const u32,
    num_roots: usize,
    op_costs: ?[*]const f64,
    op_resources: ?[*]const u64,
    num_ops: usize,
    max_resource_budget: u64,
    num_threads: usize,
    out_points: ?[*]EGraphHybridParetoPoint,
    max_points: usize,
    out_num_points: ?*usize,
    out_is_exact: ?*c_int,
) callconv(.c) c_int {
    const h = handle orelse return EGRAPH_ERR_INVALID_ARGS;
    const rptr = roots orelse return EGRAPH_ERR_INVALID_ARGS;
    const onp = out_num_points orelse return EGRAPH_ERR_INVALID_ARGS;
    const oex = out_is_exact orelse return EGRAPH_ERR_INVALID_ARGS;
    if (num_roots == 0) return EGRAPH_ERR_INVALID_ARGS;
    if (num_ops > 0 and (op_costs == null or op_resources == null)) return EGRAPH_ERR_INVALID_ARGS;

    const alloc = defaultAllocator();
    const id_roots = alloc.alloc(Id, num_roots) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    defer alloc.free(id_roots);
    for (0..num_roots) |i| id_roots[i] = Id.fromRaw(rptr[i]);

    const CResCost = struct {
        pub const Cost = f64;
        costs: []const f64,
        res: []const u64,
        pub fn nodeCost(self: *const @This(), node: *const DynNode) f64 {
            return if (node.op < self.costs.len) self.costs[node.op] else 1.0;
        }
        pub fn nodeResource(self: *const @This(), node: *const DynNode) u64 {
            return if (node.op < self.res.len) self.res[node.op] else 1;
        }
    };
    const cf = CResCost{
        .costs = if (num_ops > 0) op_costs.?[0..num_ops] else &.{},
        .res = if (num_ops > 0) op_resources.?[0..num_ops] else &.{},
    };

    var pool_opt: ?*parallel_mod.ParallelPool = null;
    if (num_threads > 1) {
        pool_opt = parallel_mod.ParallelPool.init(alloc, num_threads) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    }
    defer if (pool_opt) |p| p.deinit();

    var res = hybrid_extract_mod.extractHybridPareto(DynNode, NoAnalysis, CResCost, alloc, &h.egraph, &cf, id_roots, .{
        .max_resource_budget = max_resource_budget,
        .pool = pool_opt,
    }) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        error.InfeasibleBudget => EGRAPH_ERR_INFEASIBLE_BUDGET,
        else => EGRAPH_ERR_INVALID_ARGS,
    };
    defer res.deinit(alloc);

    onp.* = res.points.len;
    oex.* = if (res.is_exact) 1 else 0;
    if (out_points) |op| {
        const to_copy = @min(res.points.len, max_points);
        for (0..to_copy) |i| {
            op[i] = .{
                .cost = res.points[i].cost,
                .resource = res.points[i].resource,
                .num_nodes = res.points[i].dag.nodes.items.len,
            };
        }
    }
    return EGRAPH_OK;
}

pub export fn egraph_ro_scan_range_parallel(
    view: ?*const EGraphRoView,
    table_idx: usize,
    col: usize,
    lo: u32,
    hi: u32,
    num_threads: usize,
    out_count: ?*u64,
) callconv(.c) c_int {
    const v = view orelse return EGRAPH_ERR_INVALID_ARGS;
    const oc = out_count orelse return EGRAPH_ERR_INVALID_ARGS;
    const tv = v.view.table(table_idx) orelse return EGRAPH_ERR_INVALID_ARGS;
    if (col >= tv.arity) return EGRAPH_ERR_INVALID_ARGS;
    const alloc = defaultAllocator();
    var pool_opt: ?*parallel_mod.ParallelPool = null;
    if (num_threads > 1) {
        pool_opt = parallel_mod.ParallelPool.init(alloc, num_threads) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    }
    defer if (pool_opt) |p| p.deinit();
    oc.* = tv.scanRangeParallel(col, lo, hi, pool_opt);
    return EGRAPH_OK;
}

pub export fn egraph_ro_semi_join_parallel(
    view: ?*const EGraphRoView,
    left_table: usize,
    left_col: usize,
    right_table: usize,
    right_col: usize,
    num_threads: usize,
    out_count: ?*u64,
) callconv(.c) c_int {
    const v = view orelse return EGRAPH_ERR_INVALID_ARGS;
    const oc = out_count orelse return EGRAPH_ERR_INVALID_ARGS;
    const lt = v.view.table(left_table) orelse return EGRAPH_ERR_INVALID_ARGS;
    const rt = v.view.table(right_table) orelse return EGRAPH_ERR_INVALID_ARGS;
    if (left_col >= lt.arity or right_col >= rt.arity) return EGRAPH_ERR_INVALID_ARGS;
    const alloc = defaultAllocator();
    var pool_opt: ?*parallel_mod.ParallelPool = null;
    if (num_threads > 1) {
        pool_opt = parallel_mod.ParallelPool.init(alloc, num_threads) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    }
    defer if (pool_opt) |p| p.deinit();
    oc.* = ro_mod.ReadOnlySemiJoin.countAllParallel(lt, left_col, rt, right_col, pool_opt);
    return EGRAPH_OK;
}

pub export fn egraph_ro_group_by_summary_parallel(
    view: ?*const EGraphRoView,
    table_idx: usize,
    key_col: usize,
    val_col: usize,
    num_threads: usize,
    out_summary: ?*EGraphGroupBySummary,
) callconv(.c) c_int {
    const v = view orelse return EGRAPH_ERR_INVALID_ARGS;
    const os = out_summary orelse return EGRAPH_ERR_INVALID_ARGS;
    const tv = v.view.table(table_idx) orelse return EGRAPH_ERR_INVALID_ARGS;
    if (key_col >= tv.arity or val_col >= tv.arity) return EGRAPH_ERR_INVALID_ARGS;
    const alloc = defaultAllocator();
    var pool_opt: ?*parallel_mod.ParallelPool = null;
    if (num_threads > 1) {
        pool_opt = parallel_mod.ParallelPool.init(alloc, num_threads) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    }
    defer if (pool_opt) |p| p.deinit();
    const s = tv.groupBySortedSummaryParallel(key_col, val_col, pool_opt);
    os.* = .{
        .num_groups = s.num_groups,
        .total_rows = s.total_rows,
        .global_min = s.global_min,
        .global_max = s.global_max,
        .total_sum = s.total_sum,
    };
    return EGRAPH_OK;
}

pub export fn egraph_rel_save_delta_chained(
    db: ?*const EGraphRelDb,
    base_bytes: ?[*]const u8,
    base_len: usize,
    prior_delta_ptrs: ?[*]const ?[*]const u8,
    prior_delta_lens: ?[*]const usize,
    num_prior_deltas: usize,
    omit_subsumed_rows: c_int,
    out_delta_bytes: ?*?[*]u8,
    out_delta_len: ?*usize,
) callconv(.c) c_int {
    const h = db orelse return EGRAPH_ERR_INVALID_ARGS;
    const bp = base_bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    const ob = out_delta_bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    const ol = out_delta_len orelse return EGRAPH_ERR_INVALID_ARGS;
    if (num_prior_deltas > ro_mod.max_chain_deltas) return EGRAPH_ERR_INVALID_ARGS;
    if (num_prior_deltas > 0 and (prior_delta_ptrs == null or prior_delta_lens == null)) return EGRAPH_ERR_INVALID_ARGS;

    const alloc = defaultAllocator();
    const base_slice = bp[0..base_len];
    var base_db = snap.loadDatabaseSnapshot(alloc, base_slice) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INVALID_SNAPSHOT,
    };
    defer base_db.deinit();

    var prev_slice = base_slice;
    for (0..num_prior_deltas) |i| {
        const dp = prior_delta_ptrs.?[i] orelse return EGRAPH_ERR_INVALID_ARGS;
        const dl = prior_delta_lens.?[i];
        const ds = dp[0..dl];
        _ = snap.applyDatabaseDeltaSnapshot(alloc, &base_db, prev_slice, ds) catch |err| return switch (err) {
            error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
            else => EGRAPH_ERR_INVALID_SNAPSHOT,
        };
        prev_slice = ds;
    }

    var marker = snap.captureDeltaBase(alloc, &base_db, prev_slice) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INVALID_SNAPSHOT,
    };
    defer marker.deinit(alloc);

    const bytes = snap.saveDatabaseDeltaSnapshot(alloc, &h.db, &marker, .{
        .omit_subsumed_rows = omit_subsumed_rows != 0,
    }) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INVALID_SNAPSHOT,
    };
    ob.* = if (bytes.len > 0) bytes.ptr else null;
    ol.* = bytes.len;
    return EGRAPH_OK;
}

pub export fn egraph_delta_chain_open(
    base_bytes: ?[*]const u8,
    base_len: usize,
    delta_ptrs: ?[*]const ?[*]const u8,
    delta_lens: ?[*]const usize,
    num_deltas: usize,
    verify_sha256: c_int,
) callconv(.c) ?*EGraphDeltaChain {
    const bp = base_bytes orelse return null;
    if (num_deltas > ro_mod.max_chain_deltas) return null;
    if (num_deltas > 0 and (delta_ptrs == null or delta_lens == null)) return null;

    var slices: [ro_mod.max_chain_deltas][]const u8 = undefined;
    for (0..num_deltas) |i| {
        const dp = delta_ptrs.?[i] orelse return null;
        slices[i] = dp[0..delta_lens.?[i]];
    }

    const ch = ro_mod.ReadOnlyDeltaChain.open(bp[0..base_len], slices[0..num_deltas], .{
        .verify_sha256 = verify_sha256 != 0,
    }) catch return null;

    const alloc = defaultAllocator();
    const box = alloc.create(EGraphDeltaChain) catch return null;
    box.* = .{ .chain = ch };
    return box;
}

pub export fn egraph_delta_chain_free(chain: ?*EGraphDeltaChain) callconv(.c) void {
    const c = chain orelse return;
    defaultAllocator().destroy(c);
}

pub export fn egraph_delta_chain_len(chain: ?*const EGraphDeltaChain) callconv(.c) usize {
    const c = chain orelse return 0;
    return c.chain.chainLen();
}

pub export fn egraph_delta_chain_live_rows(chain: ?*const EGraphDeltaChain, table_idx: usize) callconv(.c) u32 {
    const c = chain orelse return 0;
    return c.chain.effectiveLiveRowCount(table_idx);
}

pub export fn egraph_delta_chain_scan_range(
    chain: ?*const EGraphDeltaChain,
    table_idx: usize,
    col: usize,
    lo: u32,
    hi: u32,
    num_threads: usize,
    out_count: ?*u64,
) callconv(.c) c_int {
    const c = chain orelse return EGRAPH_ERR_INVALID_ARGS;
    const oc = out_count orelse return EGRAPH_ERR_INVALID_ARGS;
    const alloc = defaultAllocator();
    var pool_opt: ?*parallel_mod.ParallelPool = null;
    if (num_threads > 1) {
        pool_opt = parallel_mod.ParallelPool.init(alloc, num_threads) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    }
    defer if (pool_opt) |p| p.deinit();
    oc.* = c.chain.scanRangeCountParallel(table_idx, col, lo, hi, pool_opt);
    return EGRAPH_OK;
}

pub export fn egraph_delta_chain_group_by_key(
    chain: ?*const EGraphDeltaChain,
    table_idx: usize,
    key_col: usize,
    val_col: usize,
    key: u32,
    out_found: ?*c_int,
    out_count: ?*u64,
    out_min: ?*u32,
    out_max: ?*u32,
    out_sum: ?*u64,
) callconv(.c) c_int {
    const c = chain orelse return EGRAPH_ERR_INVALID_ARGS;
    const of = out_found orelse return EGRAPH_ERR_INVALID_ARGS;
    if (c.chain.groupByKeyAgg(table_idx, key_col, val_col, key)) |g| {
        of.* = 1;
        if (out_count) |p| p.* = g.count;
        if (out_min) |p| p.* = g.min_val;
        if (out_max) |p| p.* = g.max_val;
        if (out_sum) |p| p.* = g.sum_val;
    } else {
        of.* = 0;
    }
    return EGRAPH_OK;
}

pub export fn egraph_rel_compact_delta_chain_v5(
    base_bytes: ?[*]const u8,
    base_len: usize,
    delta_ptrs: ?[*]const ?[*]const u8,
    delta_lens: ?[*]const usize,
    num_deltas: usize,
    merkle_sha256: c_int,
    num_threads: usize,
    out_bytes: ?*?[*]u8,
    out_len: ?*usize,
) callconv(.c) c_int {
    const bp = base_bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    const ob = out_bytes orelse return EGRAPH_ERR_INVALID_ARGS;
    const ol = out_len orelse return EGRAPH_ERR_INVALID_ARGS;
    if (num_deltas > ro_mod.max_chain_deltas) return EGRAPH_ERR_INVALID_ARGS;
    if (num_deltas > 0 and (delta_ptrs == null or delta_lens == null)) return EGRAPH_ERR_INVALID_ARGS;

    var slices: [ro_mod.max_chain_deltas][]const u8 = undefined;
    for (0..num_deltas) |i| {
        const dp = delta_ptrs.?[i] orelse return EGRAPH_ERR_INVALID_ARGS;
        slices[i] = dp[0..delta_lens.?[i]];
    }

    const alloc = defaultAllocator();
    var pool_opt: ?*parallel_mod.ParallelPool = null;
    if (num_threads > 1) {
        pool_opt = parallel_mod.ParallelPool.init(alloc, num_threads) catch return EGRAPH_ERR_OUT_OF_MEMORY;
    }
    defer if (pool_opt) |p| p.deinit();

    const bytes = snap.compactDeltaChainToV5(alloc, bp[0..base_len], slices[0..num_deltas], .{
        .merkle_sha256 = merkle_sha256 != 0,
        .pool = pool_opt,
    }) catch |err| return switch (err) {
        error.OutOfMemory => EGRAPH_ERR_OUT_OF_MEMORY,
        else => EGRAPH_ERR_INVALID_SNAPSHOT,
    };
    ob.* = if (bytes.len > 0) bytes.ptr else null;
    ol.* = bytes.len;
    return EGRAPH_OK;
}
