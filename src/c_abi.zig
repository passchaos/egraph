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
const proof_verifier_mod = @import("proof_verifier.zig");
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
