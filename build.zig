const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const test_filter = b.option([]const u8, "test-filter", "Run only tests whose names contain this text");
    const test_filters: []const []const u8 = if (test_filter) |filter| &.{filter} else &.{};

    const egraph_mod = b.addModule("egraph", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const lib_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .optimize = optimize,
        }),
        .filters = test_filters,
    });

    const run_lib_tests = b.addRunArtifact(lib_tests);
    const test_step = b.step("test", "Run egraph unit and integration tests");
    test_step.dependOn(&run_lib_tests.step);

    const bench_exe = b.addExecutable(.{
        .name = "egraph-bench",
        .root_module = b.createModule(.{
            .root_source_file = b.path("bench/bench.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "egraph", .module = egraph_mod },
            },
        }),
    });

    const run_bench = b.addRunArtifact(bench_exe);
    if (b.args) |args| {
        run_bench.addArgs(args);
    }

    const bench_step = b.step("bench", "Run egraph microbenchmarks");
    bench_step.dependOn(&run_bench.step);

    const bench_vs_exe = b.addExecutable(.{
        .name = "egraph-bench-vs",
        .root_module = b.createModule(.{
            .root_source_file = b.path("bench/vs_egg_egglog.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "egraph", .module = egraph_mod },
            },
        }),
    });

    const run_bench_vs = b.addRunArtifact(bench_vs_exe);
    if (b.args) |args| {
        run_bench_vs.addArgs(args);
    }

    const bench_vs_step = b.step("bench-vs", "Run head-to-head benchmark suite vs egg & egglog");
    bench_vs_step.dependOn(&run_bench_vs.step);

    const cli_exe = b.addExecutable(.{
        .name = "egraph",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/cli.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "egraph", .module = egraph_mod },
            },
        }),
    });
    b.installArtifact(cli_exe);

    const run_cli = b.addRunArtifact(cli_exe);
    if (b.args) |args| {
        run_cli.addArgs(args);
    }
    const cli_step = b.step("cli", "Run standalone zero-dependency egraph S-expression CLI");
    cli_step.dependOn(&run_cli.step);

    const c_abi_mod = b.createModule(.{
        .root_source_file = b.path("src/c_abi.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    const static_lib = b.addLibrary(.{
        .linkage = .static,
        .name = "egraph",
        .root_module = c_abi_mod,
    });
    b.installArtifact(static_lib);

    const shared_lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "egraph",
        .root_module = c_abi_mod,
    });
    b.installArtifact(shared_lib);

    b.installFile("include/egraph.h", "include/egraph.h");
}
