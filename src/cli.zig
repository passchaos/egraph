//! Standalone Zero-Dependency `egraph` CLI (`zig-out/bin/egraph`, v2.0.0).
//!
//! Runs `egglog`-style S-expression programs from `.eg` files, `-e "..."`, or stdin,
//! including `(datatype ...)`, `(relation ...)`, `(rule ...)`, `(rewrite ...)`, `(run N)`,
//! `(extract ...)`, `(extract-treewidth ...)`, `(extract-budget ...)`,
//! `(peak-extract ...)`, `(stream-extract ...)`, `(check-dred ...)`, `(query ...)`,
//! `(check ...)`, SHA-256 `EGRPH01`/`EGRPH02` snapshots, and `--format json` telemetry.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const eg = @import("egraph");
const dsl = eg.dsl;

pub const cli_version = "2.0.0";

const OutputFormat = enum { text, json };

const IoHookCtx = struct {
    io: Io,
};

fn hostWriteFile(ctx_ptr: ?*anyopaque, path: []const u8, bytes: []const u8) anyerror!void {
    const ctx: *const IoHookCtx = @ptrCast(@alignCast(ctx_ptr.?));
    try Io.Dir.cwd().writeFile(ctx.io, .{ .sub_path = path, .data = bytes });
}

fn hostReadFile(ctx_ptr: ?*anyopaque, allocator: Allocator, path: []const u8) anyerror![]u8 {
    const ctx: *const IoHookCtx = @ptrCast(@alignCast(ctx_ptr.?));
    return Io.Dir.cwd().readFileAlloc(ctx.io, path, allocator, .limited(256 * 1024 * 1024));
}

fn writeJsonString(w: *Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            else => {
                if (c < 0x20) {
                    try w.print("\\u{x:0>4}", .{c});
                } else {
                    try w.writeByte(c);
                }
            },
        }
    }
    try w.writeByte('"');
}

fn emitJsonError(out: *Io.Writer, err_name: []const u8, context: ?[]const u8, elapsed_ns: u64) !void {
    try out.writeAll("{\"status\":\"error\",\"version\":\"" ++ cli_version ++ "\",\"error\":");
    try writeJsonString(out, err_name);
    if (context) |ctx| {
        try out.writeAll(",\"source\":");
        try writeJsonString(out, ctx);
    }
    try out.print(",\"elapsed_ns\":{d}}}\n", .{elapsed_ns});
    try out.flush();
}

fn emitJsonOk(out: *Io.Writer, session: *const dsl.DslSession, output_text: []const u8, elapsed_ns: u64) !void {
    var total_rows: usize = 0;
    for (session.db.tables.items) |*t| total_rows += t.activeRowCount();
    try out.print(
        "{{\"status\":\"ok\",\"version\":\"" ++ cli_version ++ "\",\"elapsed_ns\":{d},\"commands\":{d},\"checks_passed\":{d},\"egraph\":{{\"nodes\":{d},\"classes\":{d}}},\"slotted\":{{\"nodes\":{d},\"classes\":{d}}},\"relational\":{{\"tables\":{d},\"total_rows\":{d},\"dred_checks\":{d},\"dred_overdeleted\":{d},\"dred_rederived\":{d}}},\"extractions\":{{\"peak\":{d},\"stream\":{d},\"hw_schedule\":{d}}},\"proofs_verified\":{d},\"output\":",
        .{
            elapsed_ns,
            session.telemetry.commands_executed,
            session.telemetry.checks_passed,
            session.egraph.nodeCount(),
            session.egraph.classCount(),
            session.slotted.nodeCount(),
            session.slotted.liveClassCount(),
            session.db.tables.items.len,
            total_rows,
            session.telemetry.dred_checks,
            session.telemetry.dred_overdeleted,
            session.telemetry.dred_rederived,
            session.telemetry.peak_extractions,
            session.telemetry.stream_extractions,
            session.telemetry.hw_schedule_extractions,
            session.telemetry.proofs_verified,
        },
    );
    try writeJsonString(out, output_text);
    try out.writeAll("}\n");
    try out.flush();
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;
    const start_ts = Io.Clock.awake.now(io);

    var stdout_buf: [4096]u8 = undefined;
    var stdout_impl: Io.File.Writer = .init(.stdout(), io, &stdout_buf);
    const out = &stdout_impl.interface;

    var stderr_buf: [2048]u8 = undefined;
    var stderr_impl: Io.File.Writer = .init(.stderr(), io, &stderr_buf);
    const err_out = &stderr_impl.interface;

    var args_list: std.ArrayList([]const u8) = .empty;
    defer args_list.deinit(gpa);

    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next(); // skip argv[0]
    while (args_it.next()) |arg| {
        try args_list.append(gpa, arg);
    }

    var format: OutputFormat = .text;
    var scripts: std.ArrayList(union(enum) { file: []const u8, inline_src: []const u8, stdin }) = .empty;
    defer scripts.deinit(gpa);

    var i: usize = 0;
    while (i < args_list.items.len) : (i += 1) {
        const arg = args_list.items[i];
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            try out.print(
                \\egraph v{s} (Zig 0.16.0 standalone zero-dependency CLI)
                \\Usage:
                \\  egraph [--format text|json] [file.eg ...]   Run one or more S-expression DSL scripts
                \\  egraph [--format text|json] -e "(...)"      Evaluate inline S-expression script
                \\  egraph [--format text|json] -               Read S-expression script from stdin
                \\  egraph --version                            Print version string
                \\Exact extraction: (extract-treewidth ...), (extract-budget ...), (peak-extract ...), (stream-extract ...)
                \\Incremental DRed: (check-dred (retract ...) (expect ...) (absent ...) (count ...))
                \\Slotted snapshots: (save-snapshot "path" :slotted), (load-snapshot "path")
                \\
            , .{cli_version});
            try out.flush();
            return 0;
        } else if (std.mem.eql(u8, arg, "--version") or std.mem.eql(u8, arg, "-V")) {
            try out.print("egraph {s} (Zig 0.16.0, zero-dependency)\n", .{cli_version});
            try out.flush();
            return 0;
        } else if (std.mem.eql(u8, arg, "--format")) {
            i += 1;
            if (i >= args_list.items.len) {
                try err_out.print("egraph error: --format requires 'text' or 'json'\n", .{});
                try err_out.flush();
                return 2;
            }
            const val = args_list.items[i];
            if (std.mem.eql(u8, val, "json")) {
                format = .json;
            } else if (std.mem.eql(u8, val, "text")) {
                format = .text;
            } else {
                try err_out.print("egraph error: invalid --format '{s}' (expected 'text' or 'json')\n", .{val});
                try err_out.flush();
                return 2;
            }
        } else if (std.mem.eql(u8, arg, "-e") or std.mem.eql(u8, arg, "--eval")) {
            i += 1;
            if (i >= args_list.items.len) {
                const elapsed: u64 = @intCast(start_ts.durationTo(Io.Clock.awake.now(io)).nanoseconds);
                if (format == .json) {
                    try emitJsonError(out, "MissingEvalArgument", null, elapsed);
                } else {
                    try err_out.print("egraph error: -e requires a script argument\n", .{});
                    try err_out.flush();
                }
                return 2;
            }
            try scripts.append(gpa, .{ .inline_src = args_list.items[i] });
        } else if (std.mem.eql(u8, arg, "-")) {
            try scripts.append(gpa, .stdin);
        } else {
            try scripts.append(gpa, .{ .file = arg });
        }
    }

    if (scripts.items.len == 0) {
        try scripts.append(gpa, .stdin);
    }

    var hook_ctx = IoHookCtx{ .io = io };
    var session = dsl.DslSession.initWithFileHooks(gpa, .{
        .ctx = &hook_ctx,
        .writeFile = hostWriteFile,
        .readFile = hostReadFile,
    });
    defer session.deinit();

    var out_buf: std.ArrayList(u8) = .empty;
    defer out_buf.deinit(gpa);

    for (scripts.items) |item| {
        switch (item) {
            .stdin => {
                const src = try readAllStdin(gpa, io);
                defer gpa.free(src);
                session.evalSource(src, &out_buf) catch |e| {
                    const elapsed: u64 = @intCast(start_ts.durationTo(Io.Clock.awake.now(io)).nanoseconds);
                    if (format == .json) {
                        try emitJsonError(out, @errorName(e), "<stdin>", elapsed);
                    } else {
                        try err_out.print("egraph error: {s}\n", .{@errorName(e)});
                        try err_out.flush();
                    }
                    return 1;
                };
            },
            .inline_src => |src| {
                session.evalSource(src, &out_buf) catch |e| {
                    const elapsed: u64 = @intCast(start_ts.durationTo(Io.Clock.awake.now(io)).nanoseconds);
                    if (format == .json) {
                        try emitJsonError(out, @errorName(e), "<eval>", elapsed);
                    } else {
                        try err_out.print("egraph error: {s}\n", .{@errorName(e)});
                        try err_out.flush();
                    }
                    return 1;
                };
            },
            .file => |path| {
                const src = Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 * 1024 * 1024)) catch |e| {
                    const elapsed: u64 = @intCast(start_ts.durationTo(Io.Clock.awake.now(io)).nanoseconds);
                    if (format == .json) {
                        try emitJsonError(out, @errorName(e), path, elapsed);
                    } else {
                        try err_out.print("egraph error reading '{s}': {s}\n", .{ path, @errorName(e) });
                        try err_out.flush();
                    }
                    return 1;
                };
                defer gpa.free(src);
                session.evalSource(src, &out_buf) catch |e| {
                    const elapsed: u64 = @intCast(start_ts.durationTo(Io.Clock.awake.now(io)).nanoseconds);
                    if (format == .json) {
                        try emitJsonError(out, @errorName(e), path, elapsed);
                    } else {
                        try err_out.print("egraph error in '{s}': {s}\n", .{ path, @errorName(e) });
                        try err_out.flush();
                    }
                    return 1;
                };
            },
        }
    }

    const elapsed_ns: u64 = @intCast(start_ts.durationTo(Io.Clock.awake.now(io)).nanoseconds);
    if (format == .json) {
        try emitJsonOk(out, &session, out_buf.items, elapsed_ns);
    } else {
        if (out_buf.items.len > 0) {
            try out.writeAll(out_buf.items);
        }
        try out.flush();
    }
    return 0;
}

fn readAllStdin(allocator: Allocator, io: Io) ![]u8 {
    var stdin_buf: [4096]u8 = undefined;
    var rdr: Io.File.Reader = .init(.stdin(), io, &stdin_buf);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var chunk: [4096]u8 = undefined;
    while (true) {
        const n = rdr.interface.readSliceShort(&chunk) catch |e| switch (e) {
            error.ReadFailed => return error.ReadFailed,
        };
        if (n == 0) break;
        try out.appendSlice(allocator, chunk[0..n]);
    }
    return out.toOwnedSlice(allocator);
}
