const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

/// Ultra-low-latency reusable worker-thread pool for deterministic parallel
/// read-only phases (partitioned `FreeJoin` WCOJ queries and `Runner` search).
///
/// - Calling thread acts as worker `0`; spawns `num_workers - 1` helper threads.
/// - Zero mutexes, zero syscalls during active waves (acquire/release generation
///   barrier with brief `spinLoopHint` followed by `std.Thread.yield`).
/// - When `num_threads <= 1`, spawns zero threads and executes inline at 0 ns overhead.
pub const ParallelPool = struct {
    pub const TaskFn = *const fn (ctx: *anyopaque, worker_idx: usize, num_workers: usize) void;

    const WorkerArg = struct {
        pool: *ParallelPool,
        worker_idx: usize,
    };

    allocator: Allocator,
    threads: []std.Thread = &.{},
    worker_args: []WorkerArg = &.{},
    num_workers: usize = 1,

    task_fn: ?TaskFn = null,
    task_ctx: ?*anyopaque = null,
    gen: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    done_count: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    inline fn futexWait(addr: *const std.atomic.Value(u32), expected: u32) void {
        if (comptime builtin.os.tag == .linux) {
            _ = std.os.linux.futex_4arg(&addr.raw, .{ .cmd = .WAIT, .private = true }, expected, null);
        } else {
            std.Thread.yield() catch {};
        }
    }

    inline fn futexWakeAll(addr: *const std.atomic.Value(u32)) void {
        if (comptime builtin.os.tag == .linux) {
            _ = std.os.linux.futex_3arg(&addr.raw, .{ .cmd = .WAKE, .private = true }, std.math.maxInt(i32));
        }
    }

    pub fn init(allocator: Allocator, requested_threads: usize) !*ParallelPool {
        const clamped = if (requested_threads == 0)
            (std.Thread.getCpuCount() catch 1)
        else
            requested_threads;
        const n = @max(@as(usize, 1), @min(clamped, 64));

        const self = try allocator.create(ParallelPool);
        errdefer allocator.destroy(self);

        self.* = .{
            .allocator = allocator,
            .num_workers = n,
        };

        if (n <= 1) return self;

        const n_helpers = n - 1;
        const threads = try allocator.alloc(std.Thread, n_helpers);
        errdefer allocator.free(threads);

        const args = try allocator.alloc(WorkerArg, n_helpers);
        errdefer allocator.free(args);

        self.threads = threads;
        self.worker_args = args;

        var spawned: usize = 0;
        errdefer {
            self.stop.store(true, .release);
            _ = self.gen.fetchAdd(1, .release);
            futexWakeAll(&self.gen);
            for (threads[0..spawned]) |t| t.join();
        }

        for (0..n_helpers) |i| {
            args[i] = .{ .pool = self, .worker_idx = i + 1 };
            threads[i] = try std.Thread.spawn(.{}, workerMain, .{&args[i]});
            spawned += 1;
        }

        return self;
    }

    pub fn deinit(self: *ParallelPool) void {
        if (self.threads.len > 0) {
            self.stop.store(true, .release);
            _ = self.gen.fetchAdd(1, .release);
            futexWakeAll(&self.gen);
            for (self.threads) |t| t.join();
            self.allocator.free(self.threads);
            self.allocator.free(self.worker_args);
        }
        const alloc = self.allocator;
        self.* = undefined;
        alloc.destroy(self);
    }

    fn workerMain(arg: *const WorkerArg) void {
        const pool = arg.pool;
        const widx = arg.worker_idx;
        var seen_gen: u32 = 0;

        while (true) {
            var cur_gen = pool.gen.load(.acquire);
            if (cur_gen == seen_gen) {
                var spins: usize = 0;
                while (cur_gen == seen_gen and spins < 128) : (spins += 1) {
                    std.atomic.spinLoopHint();
                    cur_gen = pool.gen.load(.acquire);
                }
                while (cur_gen == seen_gen) {
                    futexWait(&pool.gen, seen_gen);
                    cur_gen = pool.gen.load(.acquire);
                }
            }
            seen_gen = cur_gen;

            if (pool.stop.load(.acquire)) return;

            const func = pool.task_fn.?;
            const ctx = pool.task_ctx.?;
            func(ctx, widx, pool.num_workers);

            const prev = pool.done_count.fetchAdd(1, .release);
            if (prev + 1 == @as(u32, @intCast(pool.threads.len))) {
                futexWakeAll(&pool.done_count);
            }
        }
    }

    /// Executes `task_fn(ctx, worker_idx, num_workers)` across all workers
    /// `0..num_workers` (calling thread executes `worker_idx == 0`) and waits
    /// for all workers to finish before returning.
    pub fn dispatch(self: *ParallelPool, ctx: *anyopaque, task_fn: TaskFn) void {
        if (self.threads.len == 0) {
            task_fn(ctx, 0, 1);
            return;
        }

        self.task_fn = task_fn;
        self.task_ctx = ctx;
        self.done_count.store(0, .monotonic);
        _ = self.gen.fetchAdd(1, .release);
        futexWakeAll(&self.gen);

        // Calling thread executes partition 0 immediately.
        task_fn(ctx, 0, self.num_workers);

        const target: u32 = @intCast(self.threads.len);
        var done = self.done_count.load(.acquire);
        var spins: usize = 0;
        while (done < target and spins < 256) : (spins += 1) {
            std.atomic.spinLoopHint();
            done = self.done_count.load(.acquire);
        }
        while (done < target) {
            futexWait(&self.done_count, done);
            done = self.done_count.load(.acquire);
        }
    }
};
