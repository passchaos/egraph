const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;

/// Result of merging two `Analysis.Data` semilattice values `a` and `b` into `a`.
pub const DidMerge = struct {
    /// True if `a` changed (became strictly greater in the semilattice).
    a_changed: bool,
    /// True if the merged result differs from `b` (meaning `b`'s parents may gain info).
    b_changed: bool,

    pub const none: DidMerge = .{ .a_changed = false, .b_changed = false };
    pub const left: DidMerge = .{ .a_changed = true, .b_changed = false };
    pub const right: DidMerge = .{ .a_changed = false, .b_changed = true };
    pub const both: DidMerge = .{ .a_changed = true, .b_changed = true };
};

/// Default no-op `Analysis` for e-graphs that do not attach per-class metadata.
pub const NoAnalysis = struct {
    pub const Data = void;

    pub fn make(_: anytype, _: anytype) Data {}

    pub fn merge(_: *Data, _: Data) DidMerge {
        return .none;
    }
};

pub fn validateAnalysis(comptime Analysis: type) void {
    comptime {
        if (!@hasDecl(Analysis, "Data")) {
            @compileError(@typeName(Analysis) ++ " must declare `pub const Data: type`");
        }
        if (!@hasDecl(Analysis, "make")) {
            @compileError(@typeName(Analysis) ++ " must declare `pub fn make(...) Data`");
        }
        if (!@hasDecl(Analysis, "merge")) {
            @compileError(@typeName(Analysis) ++ " must declare `pub fn merge(...) DidMerge`");
        }
    }
}

pub fn callMake(
    comptime Analysis: type,
    analysis: *Analysis,
    egraph: anytype,
    enode: anytype,
) Allocator.Error!Analysis.Data {
    const fn_info = @typeInfo(@TypeOf(Analysis.make)).@"fn";
    const result = switch (fn_info.params.len) {
        2 => Analysis.make(egraph, enode),
        3 => Analysis.make(analysis, egraph, enode),
        else => @compileError(@typeName(Analysis) ++ ".make must accept 2 params (egraph, enode) or 3 params (self, egraph, enode)"),
    };
    return switch (@typeInfo(@TypeOf(result))) {
        .error_union => result,
        else => result,
    };
}

pub fn callMerge(
    comptime Analysis: type,
    analysis: *Analysis,
    a: *Analysis.Data,
    b: Analysis.Data,
) Allocator.Error!DidMerge {
    const fn_info = @typeInfo(@TypeOf(Analysis.merge)).@"fn";
    const result = switch (fn_info.params.len) {
        2 => Analysis.merge(a, b),
        3 => Analysis.merge(analysis, a, b),
        else => @compileError(@typeName(Analysis) ++ ".merge must accept 2 params (a, b) or 3 params (self, a, b)"),
    };
    return switch (@typeInfo(@TypeOf(result))) {
        .error_union => result,
        else => result,
    };
}

pub fn callModify(
    comptime Analysis: type,
    analysis: *Analysis,
    egraph: anytype,
    id: Id,
) Allocator.Error!void {
    if (!@hasDecl(Analysis, "modify")) return;
    const fn_info = @typeInfo(@TypeOf(Analysis.modify)).@"fn";
    const result = switch (fn_info.params.len) {
        2 => Analysis.modify(egraph, id),
        3 => Analysis.modify(analysis, egraph, id),
        else => @compileError(@typeName(Analysis) ++ ".modify must accept 2 params (egraph, id) or 3 params (self, egraph, id)"),
    };
    return switch (@typeInfo(@TypeOf(result))) {
        .error_union => result,
        else => {},
    };
}

pub fn callDeinitData(
    comptime Analysis: type,
    analysis: *Analysis,
    data: *Analysis.Data,
    allocator: Allocator,
) void {
    if (!@hasDecl(Analysis, "deinitData")) return;
    const fn_info = @typeInfo(@TypeOf(Analysis.deinitData)).@"fn";
    switch (fn_info.params.len) {
        2 => Analysis.deinitData(data, allocator),
        3 => Analysis.deinitData(analysis, data, allocator),
        else => @compileError(@typeName(Analysis) ++ ".deinitData must accept 2 params (data, allocator) or 3 params (self, data, allocator)"),
    }
}
