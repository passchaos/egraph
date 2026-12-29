//! Standalone Zero-Dependency `egraph` CLI (`zig-out/bin/egraph`).
//!
//! Runs `egglog`-style S-expression programs from `.eg` files, `-e "..."`, or stdin,
//! including `(datatype ...)`, `(relation ...)`, `(rule ...)`, `(rewrite ...)`, `(run N)`,
//! `(extract ...)`, `(extract-treewidth ...)`, `(extract-budget ...)`, `(query ...)`,
//! `(check ...)`, and SHA-256 `EGRPH01`/`EGRPH02` snapshots
//! (`(save-snapshot "..." [:slotted])` / `(load-snapshot "...")`).

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const eg = @import("egraph");
const dsl = eg.dsl;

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

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;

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

    var hook_ctx = IoHookCtx{ .io = io };
    var session = dsl.DslSession.initWithFileHooks(gpa, .{
        .ctx = &hook_ctx,
        .writeFile = hostWriteFile,
        .readFile = hostReadFile,
    });
    defer session.deinit();

    var out_buf: std.ArrayList(u8) = .empty;
    defer out_buf.deinit(gpa);

    if (args_list.items.len == 0) {
        // Read program from stdin!
        const src = try readAllStdin(gpa, io);
        defer gpa.free(src);
        session.evalSource(src, &out_buf) catch |e| {
            try err_out.print("egraph error: {s}\n", .{@errorName(e)});
            try err_out.flush();
            return 1;
        };
    } else {
        var i: usize = 0;
        while (i < args_list.items.len) : (i += 1) {
            const arg = args_list.items[i];
            if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
                try out.print(
                    \\egraph (Zig 0.16.0 standalone zero-dependency CLI)
                    \\Usage:
                    \\  egraph [file.eg ...]       Run one or more S-expression DSL scripts
                    \\  egraph -e "(...)"          Evaluate inline S-expression script
                    \\  egraph -                   Read S-expression script from stdin
                    \\Exact extraction: (extract-treewidth expr), (extract-budget expr (caps...))
                    \\Slotted snapshots: (save-snapshot "path" :slotted), (load-snapshot "path")
                    \\
                , .{});
                try out.flush();
                return 0;
            } else if (std.mem.eql(u8, arg, "-e") or std.mem.eql(u8, arg, "--eval")) {
                i += 1;
                if (i >= args_list.items.len) {
                    try err_out.print("egraph error: -e requires a script argument\n", .{});
                    try err_out.flush();
                    return 2;
                }
                session.evalSource(args_list.items[i], &out_buf) catch |e| {
                    try err_out.print("egraph error: {s}\n", .{@errorName(e)});
                    try err_out.flush();
                    return 1;
                };
            } else if (std.mem.eql(u8, arg, "-")) {
                const src = try readAllStdin(gpa, io);
                defer gpa.free(src);
                session.evalSource(src, &out_buf) catch |e| {
                    try err_out.print("egraph error: {s}\n", .{@errorName(e)});
                    try err_out.flush();
                    return 1;
                };
            } else {
                const src = Io.Dir.cwd().readFileAlloc(io, arg, gpa, .limited(64 * 1024 * 1024)) catch |e| {
                    try err_out.print("egraph error reading '{s}': {s}\n", .{ arg, @errorName(e) });
                    try err_out.flush();
                    return 1;
                };
                defer gpa.free(src);
                session.evalSource(src, &out_buf) catch |e| {
                    try err_out.print("egraph error in '{s}': {s}\n", .{ arg, @errorName(e) });
                    try err_out.flush();
                    return 1;
                };
            }
        }
    }

    if (out_buf.items.len > 0) {
        try out.writeAll(out_buf.items);
    }
    try out.flush();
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
