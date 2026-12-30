//! Run the unchanged G27c workload with the full benchmark suite's writer/allocator types.
//! Useful for identical-source comparisons against immutable archived library revisions.
const std = @import("std");
const g27 = @import("g27.zig");

pub fn main(init: std.process.Init) !void {
    var buffer: [8192]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buffer);
    try g27.runG27c(init.gpa, &writer.interface);
    try writer.interface.flush();
}
