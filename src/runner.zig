const std = @import("std");
const Allocator = std.mem.Allocator;
const id_mod = @import("id.zig");
const egraph_mod = @import("egraph.zig");
const pattern_mod = @import("pattern.zig");
const machine_mod = @import("machine.zig");
const parallel_mod = @import("parallel.zig");
const schedule_mod = @import("schedule.zig");

const Id = id_mod.Id;
const ParallelPool = parallel_mod.ParallelPool;
pub const RulesetId = schedule_mod.RulesetId;
pub const Schedule = schedule_mod.Schedule;

pub const StopReason = enum {
    saturated,
    iteration_limit,
    node_limit,
    time_limit,
};

pub const BackoffConfig = struct {
    /// Initial maximum matches per rule per iteration before banning.
    match_limit: usize = 1_000,
    /// Initial ban length in iterations when a rule exceeds `match_limit`.
    ban_length: usize = 5,
};

pub const SchedulerConfig = union(enum) {
    /// Applies every rule on every iteration without banning.
    simple,
    /// `egg`-style exponential backoff scheduler preventing associative /
    /// commutative rules from starving other rewrites.
    backoff: BackoffConfig,
};

pub const RunnerConfig = struct {
    iter_limit: usize = 30,
    node_limit: usize = 10_000,
    /// Wall-clock time budget in nanoseconds (`0` = unlimited).
    /// Requires `io` to be provided when non-zero; otherwise time limiting is inactive.
    time_limit_ns: u64 = 0,
    /// Optional Zig 0.16 `std.Io` handle used to measure iteration & total elapsed
    /// wall-clock time via `std.Io.Clock.awake`.
    io: ?std.Io = null,
    scheduler: SchedulerConfig = .{ .backoff = .{} },
    /// Number of worker threads for parallel read-only rule search (`1` = single-threaded,
    /// `0` = auto-detect CPU count). Apply + Rebuild always run sequentially in deterministic
    /// rule order, guaranteeing bit-for-bit identical saturation results across thread counts.
    num_threads: usize = 1,
    /// Enable semi-naive delta-driven E-Machine matching on iterations >= 1 (default: true).
    /// Set to false to force naive full-graph scans (e.g. for benchmarking).
    semi_naive: bool = true,
};

pub const IterationStats = struct {
    iteration: usize,
    egraph_nodes: usize,
    egraph_classes: usize,
    rules_searched: usize,
    rules_banned: usize,
    matches_found: usize,
    merges_applied: usize,
    rebuild_merges: usize,
    elapsed_ns: u64,
};

pub const RunReport = struct {
    stop_reason: StopReason,
    iterations: usize,
    egraph_nodes: usize,
    egraph_classes: usize,
    total_matches: usize,
    total_applications: usize,
    total_elapsed_ns: u64,
    history: std.ArrayList(IterationStats) = .empty,

    pub fn deinit(self: *RunReport, allocator: Allocator) void {
        self.history.deinit(allocator);
        self.* = undefined;
    }
};

const RuleBackoffState = struct {
    times_banned: u32 = 0,
    banned_until: usize = 0,
    /// Epoch at which this rule last completed a full (non-truncated) search.
    /// `null` means the rule must scan all classes matching its root op.
    last_complete_epoch: ?u64 = null,

    fn effectiveMatchLimit(self: RuleBackoffState, cfg: BackoffConfig) usize {
        const shift: u6 = @intCast(@min(self.times_banned, 30));
        return cfg.match_limit <<| shift;
    }

    fn nextBanLength(self: RuleBackoffState, cfg: BackoffConfig) usize {
        const shift: u6 = @intCast(@min(self.times_banned, 30));
        return cfg.ban_length <<| shift;
    }
};

/// Bounded Equality Saturation runner implementing the 3-phase `egg` loop:
/// **Compiled E-Machine Semi-Naive Search -> Apply -> Rebuild**, with op-tag
/// inverted indexing and pluggable simple/backoff scheduling.
pub fn Runner(comptime Language: type, comptime Analysis: type) type {
    const EG = egraph_mod.EGraph(Language, Analysis);
    const RW = pattern_mod.Rewrite(Language, Analysis);
    const Match = pattern_mod.Match;
    const Program = machine_mod.CompiledProgram(Language);

    return struct {
        const Self = @This();

        config: RunnerConfig,

        pub fn init(config: RunnerConfig) Self {
            return .{ .config = config };
        }

        pub fn run(
            self: Self,
            egraph: *EG,
            rules: []const RW,
        ) Allocator.Error!RunReport {
            return self.runWithPool(egraph, rules, null);
        }

        /// Runs bounded equality saturation using an optional pre-warmed `ParallelPool`
        /// (avoiding per-run thread creation latency in multi-pass compiler pipelines).
        /// Incremental reactive delta saturation starting from a pre-sealed `delta_epoch`:
        /// treats every rule as already complete through `delta_epoch - 1`, scanning ONLY
        /// classes/nodes added or modified at `>= delta_epoch` on iteration 0!
        pub fn runIncremental(
            self: Self,
            egraph: *EG,
            rules: []const RW,
            delta_epoch: u64,
        ) Allocator.Error!RunReport {
            return self.runWithPoolInternal(egraph, rules, null, delta_epoch);
        }

        pub fn runWithPool(
            self: Self,
            egraph: *EG,
            rules: []const RW,
            external_pool: ?*ParallelPool,
        ) Allocator.Error!RunReport {
            return self.runWithPoolInternal(egraph, rules, external_pool, null);
        }

        fn runWithPoolInternal(
            self: Self,
            egraph: *EG,
            rules: []const RW,
            external_pool: ?*ParallelPool,
            initial_delta_epoch: ?u64,
        ) Allocator.Error!RunReport {
            const allocator = egraph.allocator;
            const start_ts: ?std.Io.Timestamp = if (self.config.io) |io|
                std.Io.Clock.awake.now(io)
            else
                null;

            // Ensure invariants before starting saturation.
            if (!egraph.clean) {
                _ = try egraph.rebuild();
            }

            // Enable op-tag inverted index and semi-naive delta epoch tracking.
            try egraph.ensureOpIndex();
            if (initial_delta_epoch == null) {
                try egraph.beginEpochTracking();
            }

            var report = RunReport{
                .stop_reason = .saturated,
                .iterations = 0,
                .egraph_nodes = egraph.nodeCount(),
                .egraph_classes = egraph.classCount(),
                .total_matches = 0,
                .total_applications = 0,
                .total_elapsed_ns = 0,
            };
            errdefer report.deinit(allocator);

            // Pre-compile every pattern rule ONCE before the saturation loop!
            var compiled = try allocator.alloc(?Program, rules.len);
            @memset(compiled, null);
            defer {
                for (compiled) |*opt_p| {
                    if (opt_p.*) |*p| p.deinit(allocator);
                }
                allocator.free(compiled);
            }
            for (rules, 0..) |*rule, r_idx| {
                switch (rule.searcher) {
                    .pattern => |pat| {
                        compiled[r_idx] = try Program.compile(allocator, pat);
                    },
                    .custom => {},
                }
            }

            var rule_states = try allocator.alloc(RuleBackoffState, rules.len);
            defer allocator.free(rule_states);
            @memset(rule_states, .{});
            if (initial_delta_epoch) |delta_ep| {
                for (rule_states) |*rs| rs.last_complete_epoch = delta_ep;
            }

            const RuleBatch = struct {
                rule_idx: usize,
                matches: std.ArrayList(Match) = .empty,
                hit_limit: bool = false,

                fn deinit(b: *@This(), gpa: Allocator) void {
                    for (b.matches.items) |*m| m.deinit(gpa);
                    b.matches.deinit(gpa);
                }
            };

            var batches = try allocator.alloc(RuleBatch, rules.len);
            for (batches) |*b| b.* = .{ .rule_idx = 0 };
            defer {
                for (batches) |*b| b.deinit(allocator);
                allocator.free(batches);
            }

            // Reusable scratch buffers for semi-naive upward parent-hop expansion.
            var delta_candidates: std.ArrayList(Id) = .empty;
            defer delta_candidates.deinit(allocator);
            var frontier_a: std.ArrayList(Id) = .empty;
            defer frontier_a.deinit(allocator);
            var frontier_b: std.ArrayList(Id) = .empty;
            defer frontier_b.deinit(allocator);
            var delta_stamp: std.ArrayList(u32) = .empty;
            defer delta_stamp.deinit(allocator);
            var delta_gen: u32 = 0;

            // Opt-in reusable worker pool (`external_pool` avoids thread spawn cost completely!).
            var owned_pool: ?*ParallelPool = null;
            if (external_pool == null and self.config.num_threads != 1) {
                owned_pool = ParallelPool.init(allocator, self.config.num_threads) catch null;
            }
            defer if (owned_pool) |p| p.deinit();
            const pool: ?*ParallelPool = external_pool orelse owned_pool;

            // Dedicated zero-contention thread-local ArenaAllocator per worker thread!
            // Eliminates cross-thread allocator contention and steady-state mallocs during parallel search.
            var worker_arenas: []std.heap.ArenaAllocator = &.{};
            if (pool) |p| {
                if (p.num_workers > 1) {
                    worker_arenas = try allocator.alloc(std.heap.ArenaAllocator, p.num_workers);
                    for (worker_arenas) |*wa| wa.* = std.heap.ArenaAllocator.init(allocator);
                }
            }
            defer {
                for (worker_arenas) |*wa| wa.deinit();
                if (worker_arenas.len > 0) allocator.free(worker_arenas);
            }

            const SearchTask = struct {
                batch_idx: usize,
                rule_idx: usize,
                classes: ?[]const Id,
                limit: ?usize,
                matches: std.ArrayList(Match) = .empty,
                err: ?Allocator.Error = null,
            };
            var search_tasks: std.ArrayList(SearchTask) = .empty;
            defer search_tasks.deinit(allocator);

            const BatchSpan = struct {
                rule_idx: usize = 0,
                task_start: usize = 0,
                task_end: usize = 0,
                skipped: bool = false,
            };
            const par_spans = try allocator.alloc(BatchSpan, rules.len);
            defer allocator.free(par_spans);

            var delta_pool: std.ArrayList(Id) = .empty;
            defer delta_pool.deinit(allocator);
            const DeltaSpan = struct { start: usize, len: usize };
            var task_delta_spans: std.ArrayList(?DeltaSpan) = .empty;
            defer task_delta_spans.deinit(allocator);

            var iter: usize = 0;
            while (true) {
                // Check limits before starting iteration.
                if (iter >= self.config.iter_limit) {
                    report.stop_reason = .iteration_limit;
                    break;
                }
                if (egraph.nodeCount() >= self.config.node_limit) {
                    report.stop_reason = .node_limit;
                    break;
                }
                if (self.config.time_limit_ns > 0) {
                    if (self.config.io) |io| {
                        const elapsed_now = elapsedNs(start_ts.?, std.Io.Clock.awake.now(io));
                        if (elapsed_now >= self.config.time_limit_ns) {
                            report.stop_reason = .time_limit;
                            break;
                        }
                    }
                }

                const iter_start: ?std.Io.Timestamp = if (self.config.io) |io|
                    std.Io.Clock.awake.now(io)
                else
                    null;

                // Refresh op-tag inverted index (O(1) no-op if no merges occurred).
                try egraph.ensureOpIndex();

                // Fast-forward bans if every single rule is currently banned.
                if (rules.len > 0) {
                    switch (self.config.scheduler) {
                        .simple => {},
                        .backoff => {
                            var any_active = false;
                            var min_banned_until: usize = std.math.maxInt(usize);
                            for (rule_states) |st| {
                                if (iter >= st.banned_until) {
                                    any_active = true;
                                    break;
                                }
                                if (st.banned_until < min_banned_until) {
                                    min_banned_until = st.banned_until;
                                }
                            }
                            if (!any_active and min_banned_until > iter) {
                                const delta = min_banned_until - iter;
                                for (rule_states) |*st| {
                                    st.banned_until -= delta;
                                }
                            }
                        },
                    }
                }

                const search_epoch = egraph.current_epoch;
                const version_before = egraph.memo_version;
                var rules_searched: usize = 0;
                var rules_banned: usize = 0;
                var iter_matches: usize = 0;
                var batch_count: usize = 0;
                var used_parallel_search = false;

                // Phase 1: Compiled E-Machine Semi-Naive Search (read-only over current e-graph).
                if (pool != null and pool.?.num_workers > 1 and rules.len > 0) {
                    used_parallel_search = true;
                    const p = pool.?;
                    // Reset thread-local arenas retaining capacity (0 frees, 0 mallocs after warmup!).
                    for (worker_arenas) |*wa| _ = wa.reset(.retain_capacity);
                    search_tasks.clearRetainingCapacity();
                    delta_pool.clearRetainingCapacity();
                    task_delta_spans.clearRetainingCapacity();

                    var total_cand_work: usize = 0;

                    for (rules, 0..) |*rule, r_idx| {
                        var search_limit: ?usize = null;
                        switch (self.config.scheduler) {
                            .simple => {},
                            .backoff => |cfg| {
                                const st = rule_states[r_idx];
                                if (iter < st.banned_until) {
                                    rules_banned += 1;
                                    continue;
                                }
                                search_limit = st.effectiveMatchLimit(cfg) +| 1;
                            },
                        }

                        rules_searched += 1;
                        const b_idx = batch_count;
                        const t_start = search_tasks.items.len;
                        batch_count += 1;

                        if (compiled[r_idx]) |*prog| {
                            const op_slice: []const Id = if (prog.root_op_tag) |tag|
                                egraph.classesForOp(tag) orelse egraph.classIds()
                            else
                                egraph.classIds();
                            var used_delta = false;
                            var d_span: DeltaSpan = .{ .start = 0, .len = 0 };

                            if (self.config.semi_naive) if (rule_states[r_idx].last_complete_epoch) |last_ep| {
                                const raw_mod = egraph.modifiedSinceEpoch(last_ep);
                                if (raw_mod.len == 0) {
                                    par_spans[b_idx] = .{ .rule_idx = r_idx, .task_start = t_start, .task_end = t_start };
                                    continue;
                                }
                                const hops: u16 = if (rule.condition != null) prog.total_depth else prog.non_var_depth;
                                if (op_slice.len > 32 and hops == 0 and rule.condition == null and prog.root_op_tag != null) {
                                    const use_op_d = try egraph.delta_nodes.collectDeltaClassesForOp(
                                        allocator,
                                        @intCast(last_ep),
                                        @intCast(prog.root_op_tag.?),
                                        @max(op_slice.len / 2, 16),
                                        egraph,
                                        &delta_candidates,
                                        &delta_stamp,
                                        &delta_gen,
                                    );
                                    if (use_op_d) {
                                        used_delta = true;
                                        d_span = .{ .start = delta_pool.items.len, .len = delta_candidates.items.len };
                                        try delta_pool.appendSlice(allocator, delta_candidates.items);
                                    }
                                } else if (op_slice.len > 32) {
                                    const use_d = try collectDeltaCandidates(
                                        allocator,
                                        egraph,
                                        raw_mod,
                                        hops,
                                        op_slice.len / 2,
                                        &delta_candidates,
                                        &frontier_a,
                                        &frontier_b,
                                        &delta_stamp,
                                        &delta_gen,
                                    );
                                    if (use_d) {
                                        used_delta = true;
                                        d_span = .{ .start = delta_pool.items.len, .len = delta_candidates.items.len };
                                        try delta_pool.appendSlice(allocator, delta_candidates.items);
                                    }
                                }
                            };

                            const cand_len = if (used_delta) d_span.len else op_slice.len;
                            if (cand_len == 0) {
                                par_spans[b_idx] = .{ .rule_idx = r_idx, .task_start = t_start, .task_end = t_start };
                                continue;
                            }
                            total_cand_work += cand_len;

                            // Shard candidate e-classes across workers for balanced multi-core E-Machine scaling!
                            const num_chunks: usize = if (cand_len >= 128)
                                @min(p.num_workers * 2, (cand_len + 63) / 64)
                            else
                                1;

                            for (0..num_chunks) |ci| {
                                const s = (ci * cand_len) / num_chunks;
                                const e = ((ci + 1) * cand_len) / num_chunks;
                                if (s >= e) continue;
                                if (used_delta) {
                                    try search_tasks.append(allocator, .{
                                        .batch_idx = b_idx,
                                        .rule_idx = r_idx,
                                        .classes = null,
                                        .limit = search_limit,
                                    });
                                    try task_delta_spans.append(allocator, .{ .start = d_span.start + s, .len = e - s });
                                } else {
                                    try search_tasks.append(allocator, .{
                                        .batch_idx = b_idx,
                                        .rule_idx = r_idx,
                                        .classes = op_slice[s..e],
                                        .limit = search_limit,
                                    });
                                    try task_delta_spans.append(allocator, null);
                                }
                            }
                        } else {
                            total_cand_work += egraph.classCount();
                            try search_tasks.append(allocator, .{
                                .batch_idx = b_idx,
                                .rule_idx = r_idx,
                                .classes = null,
                                .limit = search_limit,
                            });
                            try task_delta_spans.append(allocator, null);
                        }
                        par_spans[b_idx] = .{ .rule_idx = r_idx, .task_start = t_start, .task_end = search_tasks.items.len };
                    }

                    // Bind delta slices now that `delta_pool` will not reallocate.
                    for (search_tasks.items, task_delta_spans.items) |*t, opt_sp| {
                        if (opt_sp) |sp| {
                            t.classes = delta_pool.items[sp.start .. sp.start + sp.len];
                        }
                    }

                    if (search_tasks.items.len > 0) {
                        const ParSearchCtx = struct {
                            arenas: []std.heap.ArenaAllocator,
                            eg: *const EG,
                            rules: []const RW,
                            compiled: []const ?Program,
                            tasks: []SearchTask,
                            next_task: std.atomic.Value(usize),

                            fn runWorker(raw: *anyopaque, worker_idx: usize, _: usize) void {
                                const sc: *@This() = @ptrCast(@alignCast(raw));
                                const local_alloc = sc.arenas[worker_idx].allocator();
                                while (true) {
                                    const tid = sc.next_task.fetchAdd(1, .monotonic);
                                    if (tid >= sc.tasks.len) break;
                                    const task = &sc.tasks[tid];
                                    if (sc.compiled[task.rule_idx]) |*prog| {
                                        prog.runOnClasses(local_alloc, sc.eg, task.classes.?, &task.matches, task.limit) catch |e| {
                                            task.err = e;
                                        };
                                    } else {
                                        sc.rules[task.rule_idx].search(local_alloc, sc.eg, &task.matches, task.limit) catch |e| {
                                            task.err = e;
                                        };
                                    }
                                }
                            }
                        };

                        var pctx = ParSearchCtx{
                            .arenas = worker_arenas,
                            .eg = egraph,
                            .rules = rules,
                            .compiled = compiled,
                            .tasks = search_tasks.items,
                            .next_task = std.atomic.Value(usize).init(0),
                        };

                        if (search_tasks.items.len >= 2 and total_cand_work >= 128) {
                            p.dispatch(&pctx, ParSearchCtx.runWorker);
                        } else {
                            ParSearchCtx.runWorker(&pctx, 0, 1);
                        }

                        for (search_tasks.items) |*t| {
                            if (t.err) |e| return e;
                        }
                    }

                    // Enforce scheduler limits deterministically across rule spans (zero copy!).
                    for (par_spans[0..batch_count]) |*sp| {
                        const r_idx = sp.rule_idx;
                        var rule_match_total: usize = 0;
                        for (search_tasks.items[sp.task_start..sp.task_end]) |*t| {
                            rule_match_total += t.matches.items.len;
                        }

                        var truncated = false;
                        switch (self.config.scheduler) {
                            .simple => {},
                            .backoff => |cfg| {
                                const lim = rule_states[r_idx].effectiveMatchLimit(cfg);
                                if (rule_match_total > lim) {
                                    sp.skipped = true;
                                    truncated = true;
                                    const ban_len = rule_states[r_idx].nextBanLength(cfg);
                                    rule_states[r_idx].banned_until = iter + ban_len;
                                    rule_states[r_idx].times_banned +|= 1;
                                    rule_match_total = 0;
                                }
                            },
                        }
                        if (!truncated) {
                            rule_states[r_idx].last_complete_epoch = search_epoch;
                        } else {
                            rule_states[r_idx].last_complete_epoch = null;
                        }
                        iter_matches += rule_match_total;
                    }
                } else {
                    for (rules, 0..) |*rule, r_idx| {
                        var search_limit: ?usize = null;
                        switch (self.config.scheduler) {
                            .simple => {},
                            .backoff => |cfg| {
                                const st = rule_states[r_idx];
                                if (iter < st.banned_until) {
                                    rules_banned += 1;
                                    continue;
                                }
                                search_limit = st.effectiveMatchLimit(cfg) +| 1;
                            },
                        }

                        rules_searched += 1;
                        var batch = &batches[batch_count];
                        for (batch.matches.items) |*m| m.deinit(allocator);
                        batch.matches.clearRetainingCapacity();
                        batch.rule_idx = r_idx;
                        batch.hit_limit = false;

                        if (compiled[r_idx]) |*prog| {
                            if (self.config.semi_naive and rule_states[r_idx].last_complete_epoch != null) {
                                const last_ep = rule_states[r_idx].last_complete_epoch.?;
                                const raw_mod = egraph.modifiedSinceEpoch(last_ep);
                                if (raw_mod.len > 0) {
                                    const op_slice: []const Id = if (prog.root_op_tag) |tag|
                                        egraph.classesForOp(tag) orelse egraph.classIds()
                                    else
                                        egraph.classIds();
                                    const hops: u16 = if (rule.condition != null) prog.total_depth else prog.non_var_depth;

                                    if (op_slice.len <= 32) {
                                        try prog.runOnClasses(allocator, egraph, op_slice, &batch.matches, search_limit);
                                    } else if (hops == 0 and rule.condition == null and prog.root_op_tag != null) {
                                        const use_op_delta = try egraph.delta_nodes.collectDeltaClassesForOp(
                                            allocator,
                                            @intCast(last_ep),
                                            @intCast(prog.root_op_tag.?),
                                            op_slice.len / 2,
                                            egraph,
                                            &delta_candidates,
                                            &delta_stamp,
                                            &delta_gen,
                                        );
                                        if (use_op_delta) {
                                            if (delta_candidates.items.len > 0) {
                                                try prog.runOnClasses(allocator, egraph, delta_candidates.items, &batch.matches, search_limit);
                                            }
                                        } else {
                                            try prog.runOnClasses(allocator, egraph, op_slice, &batch.matches, search_limit);
                                        }
                                    } else {
                                        const fallback_threshold = op_slice.len / 2;

                                        const use_delta = try collectDeltaCandidates(
                                            allocator,
                                            egraph,
                                            raw_mod,
                                            hops,
                                            fallback_threshold,
                                            &delta_candidates,
                                            &frontier_a,
                                            &frontier_b,
                                            &delta_stamp,
                                            &delta_gen,
                                        );

                                        if (use_delta) {
                                            try prog.runOnClasses(allocator, egraph, delta_candidates.items, &batch.matches, search_limit);
                                        } else {
                                            try prog.runOnClasses(allocator, egraph, op_slice, &batch.matches, search_limit);
                                        }
                                    }
                                }
                            } else {
                                try prog.runAll(allocator, egraph, &batch.matches, search_limit);
                            }
                        } else {
                            try rule.search(allocator, egraph, &batch.matches, search_limit);
                        }

                        var truncated = false;
                        switch (self.config.scheduler) {
                            .simple => {},
                            .backoff => |cfg| {
                                const lim = rule_states[r_idx].effectiveMatchLimit(cfg);
                                if (batch.matches.items.len > lim) {
                                    batch.hit_limit = true;
                                    truncated = true;
                                    const ban_len = rule_states[r_idx].nextBanLength(cfg);
                                    rule_states[r_idx].banned_until = iter + ban_len;
                                    rule_states[r_idx].times_banned +|= 1;
                                    for (batch.matches.items) |*m| m.deinit(allocator);
                                    batch.matches.clearRetainingCapacity();
                                }
                            },
                        }

                        if (!truncated) {
                            rule_states[r_idx].last_complete_epoch = search_epoch;
                        } else {
                            rule_states[r_idx].last_complete_epoch = null;
                        }

                        iter_matches += batch.matches.items.len;
                        batch_count += 1;
                    }
                }

                // Phase 2: Deterministic single-threaded canonical Apply (zero copy on parallel path!).
                var iter_merges: usize = 0;
                var hit_node_limit = false;
                if (used_parallel_search) {
                    for (par_spans[0..batch_count]) |sp| {
                        if (sp.skipped) continue;
                        const rule = &rules[sp.rule_idx];
                        for (search_tasks.items[sp.task_start..sp.task_end]) |*t| {
                            for (t.matches.items) |*m| {
                                if (egraph.nodeCount() >= self.config.node_limit) {
                                    hit_node_limit = true;
                                    break;
                                }
                                if (try rule.applyMatch(egraph, m)) {
                                    iter_merges += 1;
                                }
                            }
                            if (hit_node_limit) break;
                        }
                        if (hit_node_limit) break;
                    }
                } else {
                    for (batches[0..batch_count]) |*batch| {
                        const rule = &rules[batch.rule_idx];
                        for (batch.matches.items) |*m| {
                            if (egraph.nodeCount() >= self.config.node_limit) {
                                hit_node_limit = true;
                                break;
                            }
                            if (try rule.applyMatch(egraph, m)) {
                                iter_merges += 1;
                            }
                        }
                        if (hit_node_limit) break;
                    }
                }

                // Phase 3: Rebuild congruence closure and analysis fixpoint.
                const rebuild_merges = try egraph.rebuild();
                try egraph.advanceEpoch();

                const iter_elapsed: u64 = if (self.config.io) |io|
                    elapsedNs(iter_start.?, std.Io.Clock.awake.now(io))
                else
                    0;

                const cur_nodes = egraph.nodeCount();
                const cur_classes = egraph.classCount();

                try report.history.append(allocator, .{
                    .iteration = iter,
                    .egraph_nodes = cur_nodes,
                    .egraph_classes = cur_classes,
                    .rules_searched = rules_searched,
                    .rules_banned = rules_banned,
                    .matches_found = iter_matches,
                    .merges_applied = iter_merges,
                    .rebuild_merges = rebuild_merges,
                    .elapsed_ns = iter_elapsed,
                });

                report.total_matches += iter_matches;
                report.total_applications += iter_merges;
                iter += 1;
                report.iterations = iter;

                if (hit_node_limit or cur_nodes >= self.config.node_limit) {
                    report.stop_reason = .node_limit;
                    break;
                }

                const any_still_banned = blk: {
                    switch (self.config.scheduler) {
                        .simple => break :blk false,
                        .backoff => {
                            for (rule_states) |st| {
                                if (iter < st.banned_until) break :blk true;
                            }
                            break :blk false;
                        },
                    }
                };

                if (egraph.memo_version == version_before and !any_still_banned) {
                    report.stop_reason = .saturated;
                    break;
                }
            }

            report.egraph_nodes = egraph.nodeCount();
            report.egraph_classes = egraph.classCount();
            report.total_elapsed_ns = if (self.config.io) |io|
                elapsedNs(start_ts.?, std.Io.Clock.awake.now(io))
            else
                0;
            return report;
        }

        /// Executes a composable declarative `Schedule` (`run_ruleset`, `seq`,
        /// `repeat`, `saturate`) across multiple named `rulesets` on `egraph`,
        /// pre-compiling all rules once and tracking per-ruleset semi-naive
        /// delta epochs and `BackoffScheduler` state cleanly across stages!
        pub fn runSchedule(
            self: Self,
            egraph: *EG,
            rulesets: []const []const RW,
            sched: Schedule,
        ) Allocator.Error!RunReport {
            return self.runScheduleWithPool(egraph, rulesets, sched, null);
        }

        /// Executes a composable `Schedule` reusing an optional pre-warmed `ParallelPool`
        /// (zero per-run thread spawn overhead for multi-pass compiler pipelines).
        pub fn runScheduleWithPool(
            self: Self,
            egraph: *EG,
            rulesets: []const []const RW,
            sched: Schedule,
            external_pool: ?*ParallelPool,
        ) Allocator.Error!RunReport {
            const allocator = egraph.allocator;
            const start_ts: ?std.Io.Timestamp = if (self.config.io) |io|
                std.Io.Clock.awake.now(io)
            else
                null;

            if (!egraph.clean) {
                _ = try egraph.rebuild();
            }
            try egraph.ensureOpIndex();
            try egraph.beginEpochTracking();

            var report = RunReport{
                .stop_reason = .saturated,
                .iterations = 0,
                .egraph_nodes = egraph.nodeCount(),
                .egraph_classes = egraph.classCount(),
                .total_matches = 0,
                .total_applications = 0,
                .total_elapsed_ns = 0,
            };
            errdefer report.deinit(allocator);

            // Count total rules and maximum ruleset width for flat pre-compilation.
            var total_rules: usize = 0;
            var max_rs_len: usize = 0;
            for (rulesets) |rs| {
                total_rules += rs.len;
                if (rs.len > max_rs_len) max_rs_len = rs.len;
            }

            const rs_offsets = try allocator.alloc(usize, rulesets.len);
            defer allocator.free(rs_offsets);

            const compiled_all = try allocator.alloc(?Program, total_rules);
            @memset(compiled_all, null);
            defer {
                for (compiled_all) |*opt_p| {
                    if (opt_p.*) |*p| p.deinit(allocator);
                }
                allocator.free(compiled_all);
            }

            var off: usize = 0;
            for (rulesets, 0..) |rs, rs_i| {
                rs_offsets[rs_i] = off;
                for (rs, 0..) |*rule, r_i| {
                    switch (rule.searcher) {
                        .pattern => |pat| {
                            compiled_all[off + r_i] = try Program.compile(allocator, pat);
                        },
                        .custom => {},
                    }
                }
                off += rs.len;
            }

            const states_all = try allocator.alloc(RuleBackoffState, total_rules);
            defer allocator.free(states_all);
            @memset(states_all, .{});

            const RuleBatch = struct {
                rule_idx: usize,
                matches: std.ArrayList(Match) = .empty,
                hit_limit: bool = false,

                fn deinit(b: *@This(), gpa: Allocator) void {
                    for (b.matches.items) |*m| m.deinit(gpa);
                    b.matches.deinit(gpa);
                }
            };

            const batches = try allocator.alloc(RuleBatch, max_rs_len);
            for (batches) |*b| b.* = .{ .rule_idx = 0 };
            defer {
                for (batches) |*b| b.deinit(allocator);
                allocator.free(batches);
            }

            var delta_candidates: std.ArrayList(Id) = .empty;
            defer delta_candidates.deinit(allocator);
            var frontier_a: std.ArrayList(Id) = .empty;
            defer frontier_a.deinit(allocator);
            var frontier_b: std.ArrayList(Id) = .empty;
            defer frontier_b.deinit(allocator);
            var delta_stamp: std.ArrayList(u32) = .empty;
            defer delta_stamp.deinit(allocator);
            var delta_gen: u32 = 0;

            var owned_pool: ?*ParallelPool = null;
            if (external_pool == null and self.config.num_threads != 1) {
                owned_pool = ParallelPool.init(allocator, self.config.num_threads) catch null;
            }
            defer if (owned_pool) |p| p.deinit();
            const pool: ?*ParallelPool = external_pool orelse owned_pool;

            const SearchTask = struct {
                batch_idx: usize,
                rule_idx: usize,
                classes: ?[]const Id,
                limit: ?usize,
                matches: std.ArrayList(Match) = .empty,
                err: ?Allocator.Error = null,
            };
            var search_tasks: std.ArrayList(SearchTask) = .empty;
            defer {
                for (search_tasks.items) |*t| {
                    for (t.matches.items) |*m| m.deinit(allocator);
                    t.matches.deinit(allocator);
                }
                search_tasks.deinit(allocator);
            }
            var delta_pool: std.ArrayList(Id) = .empty;
            defer delta_pool.deinit(allocator);
            const DeltaSpan = struct { start: usize, len: usize };
            var task_delta_spans: std.ArrayList(?DeltaSpan) = .empty;
            defer task_delta_spans.deinit(allocator);

            const SchedExec = struct {
                cfg: RunnerConfig,
                allocator: Allocator,
                egraph: *EG,
                rulesets: []const []const RW,
                rs_offsets: []const usize,
                compiled_all: []const ?Program,
                states_all: []RuleBackoffState,
                batches: []RuleBatch,
                delta_candidates: *std.ArrayList(Id),
                frontier_a: *std.ArrayList(Id),
                frontier_b: *std.ArrayList(Id),
                delta_stamp: *std.ArrayList(u32),
                delta_gen: *u32,
                pool: ?*ParallelPool,
                search_tasks: *std.ArrayList(SearchTask),
                delta_pool: *std.ArrayList(Id),
                task_delta_spans: *std.ArrayList(?DeltaSpan),
                start_ts: ?std.Io.Timestamp,
                report: *RunReport,
                stopped_by_limit: bool = false,

                fn checkLimits(ex: *@This()) bool {
                    if (ex.report.iterations >= ex.cfg.iter_limit) {
                        ex.report.stop_reason = .iteration_limit;
                        ex.stopped_by_limit = true;
                        return false;
                    }
                    if (ex.egraph.nodeCount() >= ex.cfg.node_limit) {
                        ex.report.stop_reason = .node_limit;
                        ex.stopped_by_limit = true;
                        return false;
                    }
                    if (ex.cfg.time_limit_ns > 0) {
                        if (ex.cfg.io) |io| {
                            const elapsed_now = elapsedNs(ex.start_ts.?, std.Io.Clock.awake.now(io));
                            if (elapsed_now >= ex.cfg.time_limit_ns) {
                                ex.report.stop_reason = .time_limit;
                                ex.stopped_by_limit = true;
                                return false;
                            }
                        }
                    }
                    return true;
                }

                fn stepRuleset(ex: *@This(), rs_id: RulesetId) Allocator.Error!bool {
                    if (!ex.checkLimits()) return false;

                    const rs_idx = rs_id.index();
                    std.debug.assert(rs_idx < ex.rulesets.len);
                    const rules = ex.rulesets[rs_idx];
                    const base = ex.rs_offsets[rs_idx];
                    const compiled = ex.compiled_all[base .. base + rules.len];
                    const rule_states = ex.states_all[base .. base + rules.len];
                    const iter = ex.report.iterations;

                    const iter_start: ?std.Io.Timestamp = if (ex.cfg.io) |io|
                        std.Io.Clock.awake.now(io)
                    else
                        null;

                    try ex.egraph.ensureOpIndex();

                    // Fast-forward bans if all rules in this ruleset are banned.
                    if (rules.len > 0) {
                        switch (ex.cfg.scheduler) {
                            .simple => {},
                            .backoff => {
                                var any_active = false;
                                var min_banned_until: usize = std.math.maxInt(usize);
                                for (rule_states) |st| {
                                    if (iter >= st.banned_until) {
                                        any_active = true;
                                        break;
                                    }
                                    if (st.banned_until < min_banned_until) min_banned_until = st.banned_until;
                                }
                                if (!any_active and min_banned_until > iter) {
                                    const d = min_banned_until - iter;
                                    for (rule_states) |*st| st.banned_until -= d;
                                }
                            },
                        }
                    }

                    const search_epoch = ex.egraph.current_epoch;
                    const version_before = ex.egraph.memo_version;
                    var rules_searched: usize = 0;
                    var rules_banned: usize = 0;
                    var iter_matches: usize = 0;
                    var batch_count: usize = 0;

                    if (ex.pool != null and ex.pool.?.num_workers > 1 and rules.len > 0) {
                        const p = ex.pool.?;
                        for (ex.search_tasks.items) |*t| {
                            for (t.matches.items) |*m| m.deinit(ex.allocator);
                            t.matches.deinit(ex.allocator);
                        }
                        ex.search_tasks.clearRetainingCapacity();
                        ex.delta_pool.clearRetainingCapacity();
                        ex.task_delta_spans.clearRetainingCapacity();

                        for (rules, 0..) |*rule, r_idx| {
                            var search_limit: ?usize = null;
                            switch (ex.cfg.scheduler) {
                                .simple => {},
                                .backoff => |cfg| {
                                    const st = rule_states[r_idx];
                                    if (iter < st.banned_until) {
                                        rules_banned += 1;
                                        continue;
                                    }
                                    search_limit = st.effectiveMatchLimit(cfg) +| 1;
                                },
                            }
                            rules_searched += 1;
                            const b_idx = batch_count;
                            var batch = &ex.batches[b_idx];
                            for (batch.matches.items) |*m| m.deinit(ex.allocator);
                            batch.matches.clearRetainingCapacity();
                            batch.rule_idx = r_idx;
                            batch.hit_limit = false;
                            batch_count += 1;

                            if (compiled[r_idx]) |*prog| {
                                const op_slice: []const Id = if (prog.root_op_tag) |tag|
                                    ex.egraph.classesForOp(tag) orelse ex.egraph.classIds()
                                else
                                    ex.egraph.classIds();
                                var used_delta = false;
                                var d_span: DeltaSpan = .{ .start = 0, .len = 0 };

                                if (rule_states[r_idx].last_complete_epoch) |last_ep| {
                                    const raw_mod = ex.egraph.modifiedSinceEpoch(last_ep);
                                    if (raw_mod.len == 0) continue;
                                    if (op_slice.len > 32) {
                                        const hops: u16 = if (rule.condition != null) prog.total_depth else prog.non_var_depth;
                                        const use_d = try collectDeltaCandidates(
                                            ex.allocator,
                                            ex.egraph,
                                            raw_mod,
                                            hops,
                                            op_slice.len / 2,
                                            ex.delta_candidates,
                                            ex.frontier_a,
                                            ex.frontier_b,
                                            ex.delta_stamp,
                                            ex.delta_gen,
                                        );
                                        if (use_d) {
                                            used_delta = true;
                                            d_span = .{ .start = ex.delta_pool.items.len, .len = ex.delta_candidates.items.len };
                                            try ex.delta_pool.appendSlice(ex.allocator, ex.delta_candidates.items);
                                        }
                                    }
                                }
                                const cand_len = if (used_delta) d_span.len else op_slice.len;
                                if (cand_len == 0) continue;
                                const num_chunks: usize = if (cand_len >= 512)
                                    @min(p.num_workers * 2, (cand_len + 255) / 256)
                                else
                                    1;
                                for (0..num_chunks) |ci| {
                                    const s = (ci * cand_len) / num_chunks;
                                    const e = ((ci + 1) * cand_len) / num_chunks;
                                    if (s >= e) continue;
                                    if (used_delta) {
                                        try ex.search_tasks.append(ex.allocator, .{
                                            .batch_idx = b_idx,
                                            .rule_idx = r_idx,
                                            .classes = null,
                                            .limit = search_limit,
                                        });
                                        try ex.task_delta_spans.append(ex.allocator, .{ .start = d_span.start + s, .len = e - s });
                                    } else {
                                        try ex.search_tasks.append(ex.allocator, .{
                                            .batch_idx = b_idx,
                                            .rule_idx = r_idx,
                                            .classes = op_slice[s..e],
                                            .limit = search_limit,
                                        });
                                        try ex.task_delta_spans.append(ex.allocator, null);
                                    }
                                }
                            } else {
                                try ex.search_tasks.append(ex.allocator, .{
                                    .batch_idx = b_idx,
                                    .rule_idx = r_idx,
                                    .classes = null,
                                    .limit = search_limit,
                                });
                                try ex.task_delta_spans.append(ex.allocator, null);
                            }
                        }

                        for (ex.search_tasks.items, ex.task_delta_spans.items) |*t, opt_sp| {
                            if (opt_sp) |sp| {
                                t.classes = ex.delta_pool.items[sp.start .. sp.start + sp.len];
                            }
                        }

                        if (ex.search_tasks.items.len > 0) {
                            const ParSearchCtx = struct {
                                alloc: Allocator,
                                eg: *const EG,
                                rules: []const RW,
                                compiled: []const ?Program,
                                tasks: []SearchTask,
                                next_task: std.atomic.Value(usize),

                                fn runWorker(raw: *anyopaque, _: usize, _: usize) void {
                                    const sc: *@This() = @ptrCast(@alignCast(raw));
                                    while (true) {
                                        const tid = sc.next_task.fetchAdd(1, .monotonic);
                                        if (tid >= sc.tasks.len) break;
                                        const task = &sc.tasks[tid];
                                        if (sc.compiled[task.rule_idx]) |*prog| {
                                            prog.runOnClasses(sc.alloc, sc.eg, task.classes.?, &task.matches, task.limit) catch |e| {
                                                task.err = e;
                                            };
                                        } else {
                                            sc.rules[task.rule_idx].search(sc.alloc, sc.eg, &task.matches, task.limit) catch |e| {
                                                task.err = e;
                                            };
                                        }
                                    }
                                }
                            };
                            var pctx = ParSearchCtx{
                                .alloc = ex.allocator,
                                .eg = ex.egraph,
                                .rules = rules,
                                .compiled = compiled,
                                .tasks = ex.search_tasks.items,
                                .next_task = std.atomic.Value(usize).init(0),
                            };
                            p.dispatch(&pctx, ParSearchCtx.runWorker);
                            for (ex.search_tasks.items) |*t| {
                                if (t.err) |e| return e;
                            }
                            for (ex.search_tasks.items) |*t| {
                                if (t.matches.items.len == 0) continue;
                                var batch = &ex.batches[t.batch_idx];
                                if (batch.matches.items.len == 0) {
                                    std.mem.swap(std.ArrayList(Match), &batch.matches, &t.matches);
                                } else {
                                    try batch.matches.appendSlice(ex.allocator, t.matches.items);
                                    t.matches.clearRetainingCapacity();
                                }
                            }
                        }

                        for (ex.batches[0..batch_count]) |*batch| {
                            const r_idx = batch.rule_idx;
                            var truncated = false;
                            switch (ex.cfg.scheduler) {
                                .simple => {},
                                .backoff => |cfg| {
                                    const lim = rule_states[r_idx].effectiveMatchLimit(cfg);
                                    if (batch.matches.items.len > lim) {
                                        batch.hit_limit = true;
                                        truncated = true;
                                        const ban_len = rule_states[r_idx].nextBanLength(cfg);
                                        rule_states[r_idx].banned_until = iter + ban_len;
                                        rule_states[r_idx].times_banned +|= 1;
                                        for (batch.matches.items) |*m| m.deinit(ex.allocator);
                                        batch.matches.clearRetainingCapacity();
                                    }
                                },
                            }
                            rule_states[r_idx].last_complete_epoch = if (!truncated) search_epoch else null;
                            iter_matches += batch.matches.items.len;
                        }
                    } else {
                        for (rules, 0..) |*rule, r_idx| {
                            var search_limit: ?usize = null;
                            switch (ex.cfg.scheduler) {
                                .simple => {},
                                .backoff => |cfg| {
                                    const st = rule_states[r_idx];
                                    if (iter < st.banned_until) {
                                        rules_banned += 1;
                                        continue;
                                    }
                                    search_limit = st.effectiveMatchLimit(cfg) +| 1;
                                },
                            }
                            rules_searched += 1;
                            var batch = &ex.batches[batch_count];
                            for (batch.matches.items) |*m| m.deinit(ex.allocator);
                            batch.matches.clearRetainingCapacity();
                            batch.rule_idx = r_idx;
                            batch.hit_limit = false;

                            if (compiled[r_idx]) |*prog| {
                                if (rule_states[r_idx].last_complete_epoch) |last_ep| {
                                    const raw_mod = ex.egraph.modifiedSinceEpoch(last_ep);
                                    if (raw_mod.len > 0) {
                                        const op_slice: []const Id = if (prog.root_op_tag) |tag|
                                            ex.egraph.classesForOp(tag) orelse ex.egraph.classIds()
                                        else
                                            ex.egraph.classIds();
                                        if (op_slice.len <= 32) {
                                            try prog.runOnClasses(ex.allocator, ex.egraph, op_slice, &batch.matches, search_limit);
                                        } else {
                                            const hops: u16 = if (rule.condition != null) prog.total_depth else prog.non_var_depth;
                                            const use_delta = try collectDeltaCandidates(
                                                ex.allocator,
                                                ex.egraph,
                                                raw_mod,
                                                hops,
                                                op_slice.len / 2,
                                                ex.delta_candidates,
                                                ex.frontier_a,
                                                ex.frontier_b,
                                                ex.delta_stamp,
                                                ex.delta_gen,
                                            );
                                            if (use_delta) {
                                                try prog.runOnClasses(ex.allocator, ex.egraph, ex.delta_candidates.items, &batch.matches, search_limit);
                                            } else {
                                                try prog.runOnClasses(ex.allocator, ex.egraph, op_slice, &batch.matches, search_limit);
                                            }
                                        }
                                    }
                                } else {
                                    try prog.runAll(ex.allocator, ex.egraph, &batch.matches, search_limit);
                                }
                            } else {
                                try rule.search(ex.allocator, ex.egraph, &batch.matches, search_limit);
                            }

                            var truncated = false;
                            switch (ex.cfg.scheduler) {
                                .simple => {},
                                .backoff => |cfg| {
                                    const lim = rule_states[r_idx].effectiveMatchLimit(cfg);
                                    if (batch.matches.items.len > lim) {
                                        batch.hit_limit = true;
                                        truncated = true;
                                        const ban_len = rule_states[r_idx].nextBanLength(cfg);
                                        rule_states[r_idx].banned_until = iter + ban_len;
                                        rule_states[r_idx].times_banned +|= 1;
                                        for (batch.matches.items) |*m| m.deinit(ex.allocator);
                                        batch.matches.clearRetainingCapacity();
                                    }
                                },
                            }
                            rule_states[r_idx].last_complete_epoch = if (!truncated) search_epoch else null;
                            iter_matches += batch.matches.items.len;
                            batch_count += 1;
                        }
                    }

                    // Phase 2: Apply
                    var iter_merges: usize = 0;
                    var hit_node_limit = false;
                    for (ex.batches[0..batch_count]) |*batch| {
                        const rule = &rules[batch.rule_idx];
                        for (batch.matches.items) |*m| {
                            if (ex.egraph.nodeCount() >= ex.cfg.node_limit) {
                                hit_node_limit = true;
                                break;
                            }
                            if (try rule.applyMatch(ex.egraph, m)) {
                                iter_merges += 1;
                            }
                        }
                        if (hit_node_limit) break;
                    }

                    // Phase 3: Rebuild
                    const rebuild_merges = try ex.egraph.rebuild();
                    try ex.egraph.advanceEpoch();

                    const iter_elapsed: u64 = if (ex.cfg.io) |io|
                        elapsedNs(iter_start.?, std.Io.Clock.awake.now(io))
                    else
                        0;
                    const cur_nodes = ex.egraph.nodeCount();
                    const cur_classes = ex.egraph.classCount();

                    try ex.report.history.append(ex.allocator, .{
                        .iteration = iter,
                        .egraph_nodes = cur_nodes,
                        .egraph_classes = cur_classes,
                        .rules_searched = rules_searched,
                        .rules_banned = rules_banned,
                        .matches_found = iter_matches,
                        .merges_applied = iter_merges,
                        .rebuild_merges = rebuild_merges,
                        .elapsed_ns = iter_elapsed,
                    });

                    ex.report.total_matches += iter_matches;
                    ex.report.total_applications += iter_merges;
                    ex.report.iterations = iter + 1;

                    if (hit_node_limit or cur_nodes >= ex.cfg.node_limit) {
                        ex.report.stop_reason = .node_limit;
                        ex.stopped_by_limit = true;
                        return false;
                    }

                    const any_still_banned = blk: {
                        switch (ex.cfg.scheduler) {
                            .simple => break :blk false,
                            .backoff => {
                                for (rule_states) |st| {
                                    if (ex.report.iterations < st.banned_until) break :blk true;
                                }
                                break :blk false;
                            },
                        }
                    };
                    return ex.egraph.memo_version != version_before or any_still_banned;
                }

                fn eval(ex: *@This(), s: Schedule) Allocator.Error!bool {
                    if (ex.stopped_by_limit) return false;
                    switch (s) {
                        .run_ruleset => |rs_id| return ex.stepRuleset(rs_id),
                        .seq => |steps| {
                            var any_changed = false;
                            for (steps) |st| {
                                if (ex.stopped_by_limit) break;
                                if (try ex.eval(st)) any_changed = true;
                            }
                            return any_changed;
                        },
                        .repeat => |rep| {
                            var any_changed = false;
                            for (0..rep.count) |_| {
                                if (ex.stopped_by_limit) break;
                                if (try ex.eval(rep.body.*)) any_changed = true;
                            }
                            return any_changed;
                        },
                        .saturate => |body| {
                            var any_changed = false;
                            while (!ex.stopped_by_limit) {
                                const changed = try ex.eval(body.*);
                                if (changed) {
                                    any_changed = true;
                                } else {
                                    break;
                                }
                            }
                            return any_changed;
                        },
                    }
                }
            };

            var ex = SchedExec{
                .cfg = self.config,
                .allocator = allocator,
                .egraph = egraph,
                .rulesets = rulesets,
                .rs_offsets = rs_offsets,
                .compiled_all = compiled_all,
                .states_all = states_all,
                .batches = batches,
                .delta_candidates = &delta_candidates,
                .frontier_a = &frontier_a,
                .frontier_b = &frontier_b,
                .delta_stamp = &delta_stamp,
                .delta_gen = &delta_gen,
                .pool = pool,
                .search_tasks = &search_tasks,
                .delta_pool = &delta_pool,
                .task_delta_spans = &task_delta_spans,
                .start_ts = start_ts,
                .report = &report,
            };

            _ = try ex.eval(sched);

            report.egraph_nodes = egraph.nodeCount();
            report.egraph_classes = egraph.classCount();
            report.total_elapsed_ns = if (self.config.io) |io|
                elapsedNs(start_ts.?, std.Io.Clock.awake.now(io))
            else
                0;
            return report;
        }
    };
}

/// Persistent, zero-spawn-overhead **Parallel Semi-Naive Delta Runner** combining:
/// 1. Pre-warmed futex-backed `ParallelPool` (reused across multiple `run()` and
///    `runSchedule()` calls with 0% idle CPU during Apply/Rebuild),
/// 2. Per-worker zero-contention thread-local `ArenaAllocator`s + sharded E-Machine
///    read-only search,
/// 3. Exact per-epoch Semi-Naive `DeltaNodeTracker` + upward delta-frontier matching
///    (`semi_naive = true`), and
/// 4. Deterministic canonical single-threaded Apply + Rebuild (bit-for-bit identical
///    across 1T, 4T, and 8T!).
pub fn ParallelDeltaRunner(comptime Language: type, comptime Analysis: type) type {
    return struct {
        const Self = @This();
        pub const EG = egraph_mod.EGraph(Language, Analysis);
        pub const RW = pattern_mod.Rewrite(Language, Analysis);
        pub const BaseRunner = Runner(Language, Analysis);

        allocator: Allocator,
        config: RunnerConfig,
        pool: ?*ParallelPool = null,

        /// Initializes a `ParallelDeltaRunner` with a pre-warmed `ParallelPool`
        /// (`config.num_threads == 1` stays strictly single-threaded with zero threads spawned;
        /// `0` auto-detects CPU core count; `>= 2` spawns a reusable N-worker pool).
        pub fn init(allocator: Allocator, config: RunnerConfig) !Self {
            var cfg = config;
            cfg.semi_naive = true;
            var p: ?*ParallelPool = null;
            if (cfg.num_threads != 1) {
                p = try ParallelPool.init(allocator, cfg.num_threads);
            }
            return .{
                .allocator = allocator,
                .config = cfg,
                .pool = p,
            };
        }

        pub fn deinit(self: *Self) void {
            if (self.pool) |p| p.deinit();
            self.* = undefined;
        }

        /// Returns the active number of parallel search workers (`1` when single-threaded).
        pub fn threadCount(self: *const Self) usize {
            return if (self.pool) |p| p.num_workers else 1;
        }

        /// Runs semi-naive parallel equality saturation reusing the pre-warmed worker pool.
        pub fn run(self: *const Self, egraph: *EG, rules: []const RW) Allocator.Error!RunReport {
            return BaseRunner.init(self.config).runWithPool(egraph, rules, self.pool);
        }

        /// Runs a multi-stage composable `Schedule` reusing the pre-warmed worker pool
        /// and per-ruleset semi-naive delta tracking.
        pub fn runSchedule(
            self: *const Self,
            egraph: *EG,
            rulesets: []const []const RW,
            sched: Schedule,
        ) Allocator.Error!RunReport {
            return BaseRunner.init(self.config).runScheduleWithPool(egraph, rulesets, sched, self.pool);
        }
    };
}

/// Collects all canonical e-classes within `hops` upward parent edges of `raw_mod`.
/// Returns `false` if the candidate set exceeds `fallback_threshold` (caller should
/// scan the full op-tag index instead).
fn collectDeltaCandidates(
    allocator: Allocator,
    egraph: anytype,
    raw_mod: []const Id,
    hops: u16,
    fallback_threshold: usize,
    out_candidates: *std.ArrayList(Id),
    frontier_a: *std.ArrayList(Id),
    frontier_b: *std.ArrayList(Id),
    stamp: *std.ArrayList(u32),
    gen: *u32,
) Allocator.Error!bool {
    const EG = @TypeOf(egraph.*);
    const needed = egraph.slab_len;
    if (stamp.items.len < needed) {
        const old_len = stamp.items.len;
        try stamp.resize(allocator, needed);
        @memset(stamp.items[old_len..needed], 0);
    }
    if (gen.* == std.math.maxInt(u32)) {
        @memset(stamp.items, 0);
        gen.* = 1;
    } else {
        gen.* += 1;
    }
    const cur_stamp = gen.*;

    out_candidates.clearRetainingCapacity();
    frontier_a.clearRetainingCapacity();

    for (raw_mod) |raw_id| {
        const cid = egraph.find(raw_id);
        if (stamp.items[cid.index()] == cur_stamp) continue;
        stamp.items[cid.index()] = cur_stamp;
        try out_candidates.append(allocator, cid);
        if (out_candidates.items.len > fallback_threshold) return false;
        if (hops > 0) {
            try frontier_a.append(allocator, cid);
        }
    }

    var h: u16 = 0;
    while (h < hops and frontier_a.items.len > 0) : (h += 1) {
        frontier_b.clearRetainingCapacity();
        for (frontier_a.items) |cid| {
            const eclass = egraph.getClass(cid);
            var cur = egraph.parentHead(eclass);
            while (!EG.isParentEnd(cur)) {
                const edge = egraph.parentEdgeAt(cur);
                cur = egraph.parentNext(cur);
                const pid = egraph.find(edge.class_id);
                if (stamp.items[pid.index()] == cur_stamp) continue;
                stamp.items[pid.index()] = cur_stamp;
                try out_candidates.append(allocator, pid);
                if (out_candidates.items.len > fallback_threshold) return false;
                if (h + 1 < hops) {
                    try frontier_b.append(allocator, pid);
                }
            }
        }
        std.mem.swap(std.ArrayList(Id), frontier_a, frontier_b);
    }

    return true;
}

fn elapsedNs(start: std.Io.Timestamp, end: std.Io.Timestamp) u64 {
    const ns = start.durationTo(end).nanoseconds;
    return if (ns <= 0) 0 else @intCast(ns);
}
