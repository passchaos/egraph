//! Zero-dependency E-Graph Serialization & Visualization:
//! - Graphviz `.dot` export (compatible with `egg`'s `Dot` clustered e-class view)
//! - `egraph-serialize` JSON export (schema-compatible with Rust `egg`, `egglog`,
//!   and interactive web visualizers such as `egraph-visualizer`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const egraph_mod = @import("egraph.zig");

/// Custom operator/node formatter callback writing human-readable label text
/// into `out` (escaping for DOT/JSON is handled automatically by the serializer).
pub fn FormatNodeFn(comptime Language: type) type {
    return *const fn (node: *const Language, out: *std.ArrayList(u8), allocator: Allocator) Allocator.Error!void;
}

/// Optional per-node cost callback for JSON serialization.
pub fn NodeCostFn(comptime Language: type) type {
    return *const fn (node: *const Language) f64;
}

pub fn DotOptions(comptime Language: type) type {
    return struct {
        format_node: ?FormatNodeFn(Language) = null,
        graph_name: []const u8 = "egraph",
        include_class_labels: bool = true,
    };
}

pub fn JsonOptions(comptime Language: type) type {
    return struct {
        format_op: ?FormatNodeFn(Language) = null,
        root_eclasses: []const Id = &.{},
        node_cost: ?NodeCostFn(Language) = null,
        pretty: bool = true,
    };
}

/// Default comptime-specialized node formatter that works out-of-the-box for any
/// Zig `Language` tagged union or struct (prints variant tag + scalar payloads
/// while omitting child `Id` fields since graph edges represent them).
pub fn defaultFormatNode(
    comptime Language: type,
    node: *const Language,
    out: *std.ArrayList(u8),
    allocator: Allocator,
) Allocator.Error!void {
    switch (@typeInfo(Language)) {
        .@"union" => |u| {
            if (u.tag_type) |_| {
                switch (node.*) {
                    inline else => |payload, tag| {
                        try out.appendSlice(allocator, @tagName(tag));
                        const P = @TypeOf(payload);
                        if (comptime shouldFormatPayload(P)) {
                            try out.append(allocator, '(');
                            try formatScalarPayload(P, payload, out, allocator);
                            try out.append(allocator, ')');
                        }
                    },
                }
                return;
            }
        },
        .@"struct" => {
            try out.appendSlice(allocator, @typeName(Language));
            return;
        },
        else => {},
    }
    try out.appendSlice(allocator, "node");
}

fn shouldFormatPayload(comptime P: type) bool {
    if (P == void or P == Id) return false;
    return switch (@typeInfo(P)) {
        .int, .float, .bool, .@"enum" => true,
        .pointer => |ptr| ptr.size == .slice and ptr.child == u8,
        .array => |arr| arr.child != Id and (arr.child == u8),
        else => false,
    };
}

fn formatScalarPayload(
    comptime P: type,
    val: P,
    out: *std.ArrayList(u8),
    allocator: Allocator,
) Allocator.Error!void {
    var buf: [64]u8 = undefined;
    switch (@typeInfo(P)) {
        .int => {
            const s = std.fmt.bufPrint(&buf, "{d}", .{val}) catch unreachable;
            try out.appendSlice(allocator, s);
        },
        .float => {
            const s = std.fmt.bufPrint(&buf, "{d}", .{val}) catch unreachable;
            try out.appendSlice(allocator, s);
        },
        .bool => {
            try out.appendSlice(allocator, if (val) "true" else "false");
        },
        .@"enum" => {
            try out.appendSlice(allocator, @tagName(val));
        },
        .pointer => {
            try out.appendSlice(allocator, val);
        },
        .array => {
            try out.appendSlice(allocator, &val);
        },
        else => {},
    }
}

fn appendDotEscaped(out: *std.ArrayList(u8), allocator: Allocator, raw: []const u8) Allocator.Error!void {
    for (raw) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            else => try out.append(allocator, ch),
        }
    }
}

fn appendJsonEscaped(out: *std.ArrayList(u8), allocator: Allocator, raw: []const u8) Allocator.Error!void {
    try out.append(allocator, '"');
    for (raw) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x08 => try out.appendSlice(allocator, "\\b"),
            0x0C => try out.appendSlice(allocator, "\\f"),
            else => {
                if (ch < 0x20) {
                    var esc: [6]u8 = undefined;
                    const s = std.fmt.bufPrint(&esc, "\\u{x:0>4}", .{ch}) catch unreachable;
                    try out.appendSlice(allocator, s);
                } else {
                    try out.append(allocator, ch);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

fn appendUsize(out: *std.ArrayList(u8), allocator: Allocator, v: usize) Allocator.Error!void {
    var buf: [32]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, "{d}", .{v}) catch unreachable;
    try out.appendSlice(allocator, s);
}

fn appendF64(out: *std.ArrayList(u8), allocator: Allocator, v: f64) Allocator.Error!void {
    if (std.math.isNan(v) or std.math.isInf(v)) {
        try out.appendSlice(allocator, "0.0");
        return;
    }
    var buf: [64]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, "{d}", .{v}) catch unreachable;
    try out.appendSlice(allocator, s);
}

/// Serializes `egraph` into a Graphviz `.dot` digraph with clustered e-classes
/// (`subgraph cluster_eclass_<id>`) and compound edges (`lhead=cluster_eclass_<child>`),
/// matching `egg`'s `EGraph::dot()` convention.
pub fn toDot(
    comptime Language: type,
    comptime Analysis: type,
    allocator: Allocator,
    egraph: *const egraph_mod.EGraph(Language, Analysis),
    options: DotOptions(Language),
) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var label_buf: std.ArrayList(u8) = .empty;
    defer label_buf.deinit(allocator);

    try out.appendSlice(allocator, "digraph ");
    try out.appendSlice(allocator, options.graph_name);
    try out.appendSlice(allocator, " {\n  compound=true;\n  clusterrank=local;\n");

    // 1. Emit clustered e-classes and their member e-nodes.
    for (egraph.classIds(), egraph.classValues()) |cid, eclass| {
        const c_raw = cid.raw();
        try out.appendSlice(allocator, "  subgraph cluster_eclass_");
        try appendUsize(&out, allocator, c_raw);
        try out.appendSlice(allocator, " {\n    style=\"dashed,rounded\";\n");
        if (options.include_class_labels) {
            try out.appendSlice(allocator, "    label=\"e");
            try appendUsize(&out, allocator, c_raw);
            try out.appendSlice(allocator, "\";\n");
        }

        for (eclass.nodes.items, 0..) |*node, n_idx| {
            label_buf.clearRetainingCapacity();
            if (options.format_node) |fmt_fn| {
                try fmt_fn(node, &label_buf, allocator);
            } else {
                try defaultFormatNode(Language, node, &label_buf, allocator);
            }

            try out.appendSlice(allocator, "    \"n_");
            try appendUsize(&out, allocator, c_raw);
            try out.append(allocator, '_');
            try appendUsize(&out, allocator, n_idx);
            try out.appendSlice(allocator, "\" [label=\"");
            try appendDotEscaped(&out, allocator, label_buf.items);
            try out.appendSlice(allocator, "\"];\n");
        }
        try out.appendSlice(allocator, "  }\n");
    }

    // 2. Emit directed edges from each e-node to its children's e-class clusters.
    for (egraph.classIds(), egraph.classValues()) |cid, eclass| {
        const c_raw = cid.raw();
        for (eclass.nodes.items, 0..) |*node, n_idx| {
            const ch = node.children();
            for (ch, 0..) |raw_child, arg_idx| {
                const child_canon = egraph.find(raw_child);
                const child_raw = child_canon.raw();
                try out.appendSlice(allocator, "  \"n_");
                try appendUsize(&out, allocator, c_raw);
                try out.append(allocator, '_');
                try appendUsize(&out, allocator, n_idx);
                try out.appendSlice(allocator, "\" -> \"n_");
                try appendUsize(&out, allocator, child_raw);
                try out.appendSlice(allocator, "_0\" [lhead=cluster_eclass_");
                try appendUsize(&out, allocator, child_raw);
                if (ch.len > 1) {
                    try out.appendSlice(allocator, ", label=\"");
                    try appendUsize(&out, allocator, arg_idx);
                    try out.append(allocator, '"');
                }
                try out.appendSlice(allocator, "];\n");
            }
        }
    }

    try out.appendSlice(allocator, "}\n");
    return out.toOwnedSlice(allocator);
}

/// Serializes `egraph` into `egraph-serialize`-compatible JSON (identical schema
/// to Rust `egg`/`egglog`: `nodes`, `root_eclasses`, and `class_data`).
pub fn toJson(
    comptime Language: type,
    comptime Analysis: type,
    allocator: Allocator,
    egraph: *const egraph_mod.EGraph(Language, Analysis),
    options: JsonOptions(Language),
) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var op_buf: std.ArrayList(u8) = .empty;
    defer op_buf.deinit(allocator);

    const nl = if (options.pretty) "\n" else "";
    const ind1 = if (options.pretty) "  " else "";
    const ind2 = if (options.pretty) "    " else "";
    const sp = if (options.pretty) " " else "";

    try out.appendSlice(allocator, "{");
    try out.appendSlice(allocator, nl);
    try out.appendSlice(allocator, ind1);
    try out.appendSlice(allocator, "\"nodes\":");
    try out.appendSlice(allocator, sp);
    try out.appendSlice(allocator, "{");

    var first_node = true;
    for (egraph.classIds(), egraph.classValues()) |cid, eclass| {
        const c_raw = cid.raw();
        for (eclass.nodes.items, 0..) |*node, n_idx| {
            if (!first_node) try out.append(allocator, ',');
            first_node = false;
            try out.appendSlice(allocator, nl);
            try out.appendSlice(allocator, ind2);

            // Key: "<class_id>.<node_idx>"
            try out.append(allocator, '"');
            try appendUsize(&out, allocator, c_raw);
            try out.append(allocator, '.');
            try appendUsize(&out, allocator, n_idx);
            try out.appendSlice(allocator, "\":");
            try out.appendSlice(allocator, sp);
            try out.appendSlice(allocator, "{\"op\":");
            try out.appendSlice(allocator, sp);

            op_buf.clearRetainingCapacity();
            if (options.format_op) |fmt_fn| {
                try fmt_fn(node, &op_buf, allocator);
            } else {
                try defaultFormatNode(Language, node, &op_buf, allocator);
            }
            try appendJsonEscaped(&out, allocator, op_buf.items);

            try out.appendSlice(allocator, ",\"children\":[");
            for (node.children(), 0..) |raw_child, ci| {
                if (ci > 0) try out.append(allocator, ',');
                const child_raw = egraph.find(raw_child).raw();
                try out.append(allocator, '"');
                try appendUsize(&out, allocator, child_raw);
                try out.appendSlice(allocator, ".0\"");
            }
            try out.appendSlice(allocator, "],\"eclass\":\"");
            try appendUsize(&out, allocator, c_raw);
            try out.appendSlice(allocator, "\",\"cost\":");
            const c_val: f64 = if (options.node_cost) |cf| cf(node) else 1.0;
            try appendF64(&out, allocator, c_val);
            try out.append(allocator, '}');
        }
    }

    if (!first_node) {
        try out.appendSlice(allocator, nl);
        try out.appendSlice(allocator, ind1);
    }
    try out.appendSlice(allocator, "},");
    try out.appendSlice(allocator, nl);

    // root_eclasses
    try out.appendSlice(allocator, ind1);
    try out.appendSlice(allocator, "\"root_eclasses\":");
    try out.appendSlice(allocator, sp);
    try out.append(allocator, '[');
    for (options.root_eclasses, 0..) |rid, ri| {
        if (ri > 0) try out.append(allocator, ',');
        try out.append(allocator, '"');
        try appendUsize(&out, allocator, egraph.find(rid).raw());
        try out.append(allocator, '"');
    }
    try out.appendSlice(allocator, "],");
    try out.appendSlice(allocator, nl);

    // class_data
    try out.appendSlice(allocator, ind1);
    try out.appendSlice(allocator, "\"class_data\":");
    try out.appendSlice(allocator, sp);
    try out.append(allocator, '{');
    for (egraph.classIds(), 0..) |cid, ci| {
        if (ci > 0) try out.append(allocator, ',');
        try out.appendSlice(allocator, nl);
        try out.appendSlice(allocator, ind2);
        try out.append(allocator, '"');
        try appendUsize(&out, allocator, cid.raw());
        try out.appendSlice(allocator, "\":");
        try out.appendSlice(allocator, sp);
        try out.appendSlice(allocator, "{\"type\":null}");
    }
    if (egraph.classIds().len > 0) {
        try out.appendSlice(allocator, nl);
        try out.appendSlice(allocator, ind1);
    }
    try out.appendSlice(allocator, "}");
    try out.appendSlice(allocator, nl);
    try out.appendSlice(allocator, "}");
    try out.appendSlice(allocator, nl);

    return out.toOwnedSlice(allocator);
}
