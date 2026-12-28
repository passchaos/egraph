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

pub const EGRAPH_INVALID_ID: u32 = std.math.maxInt(u32);
pub const EGRAPH_OK: c_int = 0;
pub const EGRAPH_ERR_INVALID_ARGS: c_int = -1;
pub const EGRAPH_ERR_INTERNAL: c_int = -2;
pub const EGRAPH_ERR_INFEASIBLE_BUDGET: c_int = -3;
pub const EGRAPH_ERR_TREEWIDTH_EXCEEDED: c_int = -4;
pub const EGRAPH_ERR_INVALID_SNAPSHOT: c_int = -5;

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
