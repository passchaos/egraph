//! Zero-Overhead C99 ABI (`libegraph.a` / `libegraph.so`, `include/egraph.h`).
//!
//! Exposes opaque-handle `EGraphHandle` operations (`egraph_new`, `egraph_free`,
//! `egraph_add_node`, `egraph_union`, `egraph_find`, `egraph_rebuild`,
//! `egraph_extract_dag`, `egraph_save_snapshot`, `egraph_load_snapshot`,
//! `egraph_dsl_eval`) with zero runtime dependencies (backed by Zig 0.16's
//! thread-safe `std.heap.smp_allocator`, plus allocator-parameterized helpers
//! for exhaustive OOM verification in `src/tests.zig`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const EGraph = @import("egraph.zig").EGraph;
const NoAnalysis = @import("analysis.zig").NoAnalysis;
const dsl = @import("cli_dsl.zig");
const DynNode = dsl.DynNode;
const snap = @import("snapshot.zig");
const extract_mod = @import("extract.zig");

pub const EGRAPH_INVALID_ID: u32 = std.math.maxInt(u32);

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

pub const EGraphHandle = struct {
    allocator: Allocator,
    egraph: EGraph(DynNode, NoAnalysis),
};

fn defaultAllocator() Allocator {
    return std.heap.smp_allocator;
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

    const TableCost = struct {
        pub const Cost = f64;
        costs: []const f64,
        pub fn nodeCost(self: *const @This(), node: *const DynNode) f64 {
            const idx: usize = node.op;
            return if (idx < self.costs.len) self.costs[idx] else 1.0;
        }
    };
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

    const n_nodes = res.dag.nodes.items.len;
    const out_nodes = try allocator.alloc(EGraphNode, n_nodes);
    errdefer allocator.free(out_nodes);
    for (res.dag.nodes.items, 0..) |dn, i| {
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

    const n_roots = res.dag.roots.items.len;
    const out_roots = try allocator.alloc(u32, n_roots);
    for (res.dag.roots.items, 0..) |rid, i| out_roots[i] = @intFromEnum(rid);

    return .{
        .nodes = if (n_nodes > 0) out_nodes.ptr else null,
        .num_nodes = n_nodes,
        .roots = if (n_roots > 0) out_roots.ptr else null,
        .num_roots = n_roots,
        .total_cost = res.cost,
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
    const h = handle orelse return -1;
    const merged = h.egraph.union_(@enumFromInt(a), @enumFromInt(b)) catch return -1;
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
    const h = handle orelse return -1;
    const out = out_result orelse return -1;
    const r_ptr = roots orelse return -1;
    const costs: []const f64 = if (op_costs) |p| p[0..num_op_costs] else &.{};
    out.* = extractDagWithAllocator(defaultAllocator(), h, r_ptr[0..num_roots], costs) catch return -2;
    return 0;
}

pub export fn egraph_extract_result_free(result: ?*EGraphExtractResult) callconv(.c) void {
    const r = result orelse return;
    freeExtractResultWithAllocator(defaultAllocator(), r);
}

pub export fn egraph_save_snapshot(
    handle: ?*const EGraphHandle,
    out_bytes: ?*?[*]u8,
    out_len: ?*usize,
) callconv(.c) c_int {
    const h = handle orelse return -1;
    const ob = out_bytes orelse return -1;
    const ol = out_len orelse return -1;
    const bytes = snap.saveSnapshot(DynNode, NoAnalysis, defaultAllocator(), &h.egraph) catch return -2;
    ob.* = if (bytes.len > 0) bytes.ptr else null;
    ol.* = bytes.len;
    return 0;
}

pub export fn egraph_bytes_free(ptr: ?[*]u8, len: usize) callconv(.c) void {
    const p = ptr orelse return;
    if (len > 0) defaultAllocator().free(p[0..len]);
}

pub export fn egraph_load_snapshot(bytes: ?[*]const u8, len: usize) callconv(.c) ?*EGraphHandle {
    const b = bytes orelse return null;
    return loadSnapshotWithAllocator(defaultAllocator(), b[0..len]) catch null;
}

pub export fn egraph_dsl_eval(
    src: ?[*]const u8,
    src_len: usize,
    out_buf: ?*?[*]u8,
    out_len: ?*usize,
) callconv(.c) c_int {
    const s = src orelse return -1;
    const ob = out_buf orelse return -1;
    const ol = out_len orelse return -1;
    const res = dslEvalWithAllocator(defaultAllocator(), s[0..src_len]) catch return -2;
    ob.* = if (res.len > 0) res.ptr else null;
    ol.* = res.len;
    return 0;
}
