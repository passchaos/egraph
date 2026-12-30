//! Linux-only, zero-libc child wall-clock/RSS probe. Usage: wait4 /absolute/binary [args...]
//! Forks from a small Zig process, avoiding Python-parent RSS inheritance.
const std = @import("std");
const linux = std.os.linux;

fn nowNs() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub fn main(init: std.process.Init) !void {
    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, init.gpa);
    defer it.deinit();
    _ = it.next();
    var argv: [65:null]?[*:0]const u8 = @splat(null);
    var argc: usize = 0;
    defer for (argv[0..argc]) |arg| init.gpa.free(std.mem.span(arg.?));
    while (it.next()) |arg| {
        if (argc == 64) return error.TooManyArguments;
        argv[argc] = (try init.gpa.dupeZ(u8, arg)).ptr;
        argc += 1;
    }
    if (argc == 0) return error.MissingExecutable;
    const envp = [_:null]?[*:0]const u8{};
    const start = nowNs();
    const pid = linux.fork();
    if (linux.errno(pid) != .SUCCESS) return error.ForkFailed;
    if (pid == 0) {
        _ = linux.execve(argv[0].?, &argv, &envp);
        linux.exit_group(127);
    }
    var status: u32 = 0;
    var usage: linux.rusage = undefined;
    while (true) {
        const rc = linux.wait4(@intCast(pid), &status, 0, &usage);
        switch (linux.errno(rc)) {
            .SUCCESS => break,
            .INTR => continue,
            else => return error.WaitFailed,
        }
    }
    const elapsed = nowNs() - start;
    var buf: [1024]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    try writer.interface.print("wait4: wall={d:.3} ms PeakRSS={d} KiB ({d:.2} MiB)\n", .{
        @as(f64, @floatFromInt(elapsed)) / 1e6,
        usage.maxrss,
        @as(f64, @floatFromInt(usage.maxrss)) / 1024.0,
    });
    try writer.interface.flush();
    if (!linux.W.IFEXITED(status) or linux.W.EXITSTATUS(status) != 0) return error.ChildFailed;
}
