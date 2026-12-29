const std = @import("std");
const Allocator = std.mem.Allocator;
const id_mod = @import("id.zig");
const lang_mod = @import("language.zig");
const egraph_mod = @import("egraph.zig");
const pattern_mod = @import("pattern.zig");
const machine_mod = @import("machine.zig");
const parallel_mod = @import("parallel.zig");
const schedule_mod = @import("schedule.zig");
const guided_mod = @import("guided.zig");

const Id = id_mod.Id;
const ParallelPool = parallel_mod.ParallelPool;
pub const RulesetId = schedule_mod.RulesetId;
pub const Schedule = schedule_mod.Schedule;
pub const GuidedRuleBudget = schedule_mod.GuidedRuleBudget;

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

        /// Runs `rules` inside an incremental O(delta) `EGraph.checkpoint()` scope,
        /// invokes `accept_fn(ctx, egraph, &report)`, and either commits (`true`) or
        /// rolls back in O(delta) (`false`) without cloning the whole e-graph!
        pub fn runSpeculative(
            self: Self,
            egraph: *EG,
            rules: []const RW,
            ctx: anytype,
            comptime accept_fn: fn (@TypeOf(ctx), *const EG, *const RunReport) bool,
        ) Allocator.Error!struct { report: RunReport, accepted: bool } {
            const cp = try egraph.checkpoint();
            var settled = false;
            errdefer if (!settled) {
                egraph.rollback(cp) catch {};
            };
            var rep = try self.runWithPool(egraph, rules, null);
            errdefer rep.deinit(egraph.allocator);
            if (accept_fn(ctx, egraph, &rep)) {
                try egraph.commitCheckpoint(cp);
                settled = true;
                return .{ .report = rep, .accepted = true };
            }
            try egraph.rollback(cp);
            settled = true;
            return .{ .report = rep, .accepted = false };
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

            const CompactMatchBuf = machine_mod.CompactMatchBuf;
            const RuleBatch = struct {
                rule_idx: usize,
                matches: std.ArrayList(Match) = .empty,
                compact: CompactMatchBuf = .{},
                hit_limit: bool = false,

                fn deinit(b: *@This(), gpa: Allocator) void {
                    for (b.matches.items) |*m| m.deinit(gpa);
                    b.matches.deinit(gpa);
                    b.compact.deinit(gpa);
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
                compact: CompactMatchBuf = .{},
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
                    // Worker arenas were already bounded-reset after the previous apply phase.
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

                            // G18 Fine-grained lock-free work-stealing shards across workers for 50k-200k scaling!
                            const num_chunks: usize = if (cand_len >= 128)
                                @min(p.num_workers * 8, (cand_len + 63) / 64)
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
                                        const rule = &sc.rules[task.rule_idx];
                                        const opt_rhs: ?pattern_mod.Pattern(Language) = if (sc.eg.explanations == null and rule.condition == null) switch (rule.applier) {
                                            .pattern => |rp| rp,
                                            .custom => null,
                                        } else null;
                                        prog.runOnClassesCompact(local_alloc, sc.eg, task.classes.?, &task.compact, task.limit, opt_rhs) catch |e| {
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
                            rule_match_total += if (compiled[r_idx] != null) t.compact.raw_matches else t.matches.items.len;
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
                        batch.compact.clearRetainingCapacity();
                        batch.rule_idx = r_idx;
                        batch.hit_limit = false;

                        if (compiled[r_idx]) |*prog| {
                            const opt_rhs: ?pattern_mod.Pattern(Language) = if (egraph.explanations == null and rule.condition == null) switch (rule.applier) {
                                .pattern => |rp| rp,
                                .custom => null,
                            } else null;
                            const op_slice: []const Id = if (prog.root_op_tag) |tag|
                                egraph.classesForOp(tag) orelse egraph.classIds()
                            else
                                egraph.classIds();
                            if (self.config.semi_naive and rule_states[r_idx].last_complete_epoch != null) {
                                const last_ep = rule_states[r_idx].last_complete_epoch.?;
                                const raw_mod = egraph.modifiedSinceEpoch(last_ep);
                                if (raw_mod.len > 0) {
                                    const hops: u16 = if (rule.condition != null) prog.total_depth else prog.non_var_depth;

                                    if (op_slice.len <= 32) {
                                        try prog.runOnClassesCompact(allocator, egraph, op_slice, &batch.compact, search_limit, opt_rhs);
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
                                                try prog.runOnClassesCompact(allocator, egraph, delta_candidates.items, &batch.compact, search_limit, opt_rhs);
                                            }
                                        } else {
                                            try prog.runOnClassesCompact(allocator, egraph, op_slice, &batch.compact, search_limit, opt_rhs);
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
                                            try prog.runOnClassesCompact(allocator, egraph, delta_candidates.items, &batch.compact, search_limit, opt_rhs);
                                        } else {
                                            try prog.runOnClassesCompact(allocator, egraph, op_slice, &batch.compact, search_limit, opt_rhs);
                                        }
                                    }
                                }
                            } else {
                                try prog.runOnClassesCompact(allocator, egraph, op_slice, &batch.compact, search_limit, opt_rhs);
                            }
                        } else {
                            try rule.search(allocator, egraph, &batch.matches, search_limit);
                        }

                        const raw_found = if (compiled[r_idx] != null) batch.compact.raw_matches else batch.matches.items.len;
                        var truncated = false;
                        switch (self.config.scheduler) {
                            .simple => {},
                            .backoff => |cfg| {
                                const lim = rule_states[r_idx].effectiveMatchLimit(cfg);
                                if (raw_found > lim) {
                                    batch.hit_limit = true;
                                    truncated = true;
                                    const ban_len = rule_states[r_idx].nextBanLength(cfg);
                                    rule_states[r_idx].banned_until = iter + ban_len;
                                    rule_states[r_idx].times_banned +|= 1;
                                    for (batch.matches.items) |*m| m.deinit(allocator);
                                    batch.matches.clearRetainingCapacity();
                                    batch.compact.clearRetainingCapacity();
                                }
                            },
                        }

                        if (!truncated) {
                            rule_states[r_idx].last_complete_epoch = search_epoch;
                        } else {
                            rule_states[r_idx].last_complete_epoch = null;
                        }

                        iter_matches += if (truncated) 0 else raw_found;
                        batch_count += 1;
                    }
                }

                // Phase 2: Deterministic single-threaded canonical Apply from compact match streams!
                var iter_merges: usize = 0;
                var hit_node_limit = false;
                const CompactApply = struct {
                    fn applyBuf(
                        alloc: Allocator,
                        eg: *EG,
                        rule: *const RW,
                        prog: *const Program,
                        buf: *const CompactMatchBuf,
                        node_limit: usize,
                        merges_out: *usize,
                        hit_limit_out: *bool,
                    ) Allocator.Error!void {
                        const stride: usize = buf.stride;
                        if (stride == 0 or buf.ids.items.len == 0) return;
                        const vregs = prog.var_regs;
                        const fast_pat = (rule.condition == null and eg.explanations == null and vregs.len <= 16 and rule.applier == .pattern);

                        if (fast_pat) {
                            const rhs = rule.applier.pattern;
                            var var_to_pos: [16]u8 = [_]u8{255} ** 16;
                            var all_inline = (rhs.nodes.len <= 32);
                            for (vregs, 0..) |vr, vi| {
                                if (vr.variable.index() < 16) {
                                    var_to_pos[vr.variable.index()] = @intCast(vi);
                                } else {
                                    all_inline = false;
                                }
                            }
                            if (all_inline) {
                                var off: usize = 0;
                                while (off + stride <= buf.ids.items.len) : (off += stride) {
                                    if (eg.nodeCount() >= node_limit) {
                                        hit_limit_out.* = true;
                                        return;
                                    }
                                    const row = buf.ids.items[off .. off + stride];
                                    const root = eg.findMut(row[0]);
                                    if (rhs.nodes.len == 1 and rhs.nodes[0] == .variable) {
                                        const pos = var_to_pos[rhs.nodes[0].variable.index()];
                                        const rhs_id = eg.findMut(row[1 + pos]);
                                        if (try eg.union_(root, rhs_id)) merges_out.* += 1;
                                        continue;
                                    }
                                    var ids: [32]Id = undefined;
                                    for (rhs.nodes, 0..) |pnode, ni| {
                                        switch (pnode) {
                                            .variable => |v| {
                                                ids[ni] = eg.findMut(row[1 + var_to_pos[v.index()]]);
                                            },
                                            .enode => |raw| {
                                                if (comptime !lang_mod.hasCustomDeinit(Language)) {
                                                    var copy = raw;
                                                    for (copy.childrenMut()) |*c| c.* = ids[c.index()];
                                                    ids[ni] = try eg.add(copy);
                                                } else {
                                                    var copy = try lang_mod.cloneNode(Language, raw, eg.allocator);
                                                    defer lang_mod.deinitNode(Language, &copy, eg.allocator);
                                                    for (copy.childrenMut()) |*c| c.* = ids[c.index()];
                                                    ids[ni] = try eg.add(copy);
                                                }
                                            },
                                        }
                                    }
                                    const rhs_id = ids[rhs.nodes.len - 1];
                                    if (try eg.union_(root, rhs_id)) merges_out.* += 1;
                                }
                                return;
                            }
                        }

                        var off: usize = 0;
                        while (off + stride <= buf.ids.items.len) : (off += stride) {
                            if (eg.nodeCount() >= node_limit) {
                                hit_limit_out.* = true;
                                return;
                            }
                            const row = buf.ids.items[off .. off + stride];
                            var m = Match{ .root_id = row[0], .subst = .{} };
                            defer m.deinit(alloc);
                            for (vregs, 0..) |vr, vi| {
                                try m.subst.put(alloc, vr.variable, row[1 + vi]);
                            }
                            if (try rule.applyMatch(eg, &m)) merges_out.* += 1;
                        }
                    }
                };

                if (used_parallel_search) {
                    for (par_spans[0..batch_count]) |sp| {
                        if (sp.skipped) continue;
                        const rule = &rules[sp.rule_idx];
                        for (search_tasks.items[sp.task_start..sp.task_end]) |*t| {
                            if (compiled[sp.rule_idx]) |*prog| {
                                try CompactApply.applyBuf(allocator, egraph, rule, prog, &t.compact, self.config.node_limit, &iter_merges, &hit_node_limit);
                            } else {
                                for (t.matches.items) |*m| {
                                    if (egraph.nodeCount() >= self.config.node_limit) {
                                        hit_node_limit = true;
                                        break;
                                    }
                                    if (try rule.applyMatch(egraph, m)) iter_merges += 1;
                                }
                            }
                            if (hit_node_limit) break;
                        }
                        if (hit_node_limit) break;
                    }
                    // Release excess search match memory BEFORE rebuild allocates parallel canonicalization scratch!
                    for (worker_arenas) |*wa| _ = wa.reset(.{ .retain_with_limit = 256 * 1024 });
                    search_tasks.clearRetainingCapacity();
                } else {
                    for (batches[0..batch_count]) |*batch| {
                        const rule = &rules[batch.rule_idx];
                        if (compiled[batch.rule_idx]) |*prog| {
                            try CompactApply.applyBuf(allocator, egraph, rule, prog, &batch.compact, self.config.node_limit, &iter_merges, &hit_node_limit);
                        } else {
                            for (batch.matches.items) |*m| {
                                if (egraph.nodeCount() >= self.config.node_limit) {
                                    hit_node_limit = true;
                                    break;
                                }
                                if (try rule.applyMatch(egraph, m)) iter_merges += 1;
                            }
                        }
                        if (hit_node_limit) break;
                    }
                    for (batches[0..batch_count]) |*batch| {
                        if (batch.compact.ids.capacity > 16384) {
                            batch.compact.clearAndFree(allocator);
                        } else {
                            batch.compact.clearRetainingCapacity();
                        }
                    }
                }

                // Phase 3: Rebuild congruence closure and analysis fixpoint (parallel when pool active!).
                const rebuild_merges = try egraph.rebuildWithPool(pool);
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
                    const rebuild_merges = try ex.egraph.rebuildWithPool(ex.pool);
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

// ============================================================================
// G13: Cost-Guided / Beam-Pruned Equality Saturation (`GuidedRunner`)
// ============================================================================

pub const GuidedConfig = struct {
    iter_limit: usize = 30,
    node_limit: usize = 10_000,
    /// Lowest-cost class frontier width (`0` = all). Pinned roots/their representative
    /// cones may exceed this width; they are never discarded just to satisfy the beam.
    beam_width: usize = 64,
    /// Fallback per-rule budget when `budgets` slice is empty or shorter than `rules`.
    default_budget: GuidedRuleBudget = .{},
    /// Minimum lowest-cost e-nodes always preserved per e-class during subsumption.
    keep_top_k_per_class: usize = 4,
    /// Reclaim unused class-node buffer capacity in place after subsumption.
    compact_subsumed: bool = true,
    /// Subsume extra nodes in a class whose bottom-up cost exceeds `best_cost * prune_cost_factor`
    /// (`<= 0.0` disables dominated-node subsumption).
    prune_cost_factor: f64 = 1.75,
    /// Optional target root e-classes always pinned inside the active beam.
    preserve_roots: []const Id = &.{},
    /// Also pin their current lowest-cost representative's child cone so high-cost
    /// intermediates needed for simplification are not starved by cheap leaf classes.
    pin_root_cone: bool = true,
};

pub const GuidedRunReport = struct {
    /// `.saturated` means a fixpoint of this guided schedule, not full rule saturation.
    stop_reason: StopReason = .saturated,
    /// True when beam/cost/budget filtering or subsumption restricted the search.
    search_limited: bool = false,
    iterations: usize = 0,
    total_matches: usize = 0,
    total_merges: usize = 0,
    nodes_pruned: usize = 0,
    compacted_bytes: usize = 0,
    peak_nodes: usize = 0,
    final_nodes: usize = 0,
    final_classes: usize = 0,
    /// Live-analysis/domain policy rejections before RHS instantiation.
    domain_pruned_matches: usize = 0,
};

/// Deterministic **Cost-Guided / Beam-Pruned Equality Saturation Runner**:
/// - Computes bottom-up additive class costs to a worklist fixpoint each iteration.
///   `CostFn.nodeCost` must be nonnegative; non-finite nodes cannot seed a witness.
/// - Searches a lowest-cost class frontier plus pinned roots/their representative cone,
///   prioritizing high-priority rules and productive low-cost matches under per-rule budgets.
/// - Subsumes alternatives above the current tree-cost cutoff and compacts class buffers,
///   preserving current minimum tree-cost witnesses and memo deduplication.
///
/// This is an opt-in heuristic schedule: a finite beam or subsumption can hide future
/// rewrites and globally optimal shared DAGs. It does not prove completeness relative
/// to unrestricted saturation. Use `Runner`/exact extraction when that proof is needed.
pub fn GuidedRunner(
    comptime Language: type,
    comptime Analysis: type,
    comptime CostFn: type,
) type {
    return struct {
        const Self = @This();
        pub const EG = egraph_mod.EGraph(Language, Analysis);
        pub const RW = pattern_mod.Rewrite(Language, Analysis);
        const Program = machine_mod.CompiledProgram(Language);

        config: GuidedConfig = .{},
        cost_fn: *const CostFn,

        pub fn init(cost_fn: *const CostFn, config: GuidedConfig) Self {
            return .{ .config = config, .cost_fn = cost_fn };
        }

        inline fn nodeCostF64(self: *const Self, egraph: *const EG, class_id: Id, node: *const Language) f64 {
            const raw = guided_mod.analyzedCostForClass(CostFn, self.cost_fn, egraph, class_id, node);
            return switch (@typeInfo(@TypeOf(raw))) {
                .int => @floatFromInt(raw),
                .float => @floatCast(raw),
                else => 0.0,
            };
        }

        fn computeBottomUpCosts(
            self: *const Self,
            egraph: *const EG,
            costs: *std.ArrayList(f64),
            queue: *std.ArrayList(usize),
            in_queue: *std.ArrayList(bool),
            allocator: Allocator,
        ) Allocator.Error!void {
            const class_values = egraph.classValues();
            const n = class_values.len;
            try costs.resize(allocator, n);
            @memset(costs.items, std.math.inf(f64));
            try queue.resize(allocator, n);
            try in_queue.resize(allocator, n);
            @memset(in_queue.items, true);
            for (queue.items, 0..) |*slot, i| slot.* = i;
            if (n == 0) return;

            // Dirty-worklist fixed point: no depth/sweep cap, even after dense slots swap.
            // Each class occurs at most once in this bounded ring queue at a time.
            var head: usize = 0;
            var tail: usize = 0;
            var count = n;
            while (count > 0) {
                const slot = queue.items[head];
                head = (head + 1) % n;
                count -= 1;
                in_queue.items[slot] = false;
                var best = costs.items[slot];
                for (class_values[slot].nodes.items) |*node| {
                    var total = self.nodeCostF64(egraph, egraph.classIds()[slot], node);
                    if (!std.math.isFinite(total) or total < 0.0) continue;
                    for (node.children()) |ch| {
                        const cs = egraph.classSlot(ch) orelse {
                            total = std.math.inf(f64);
                            break;
                        };
                        total += costs.items[cs];
                    }
                    if (total < best) best = total;
                }
                if (best >= costs.items[slot]) continue;
                costs.items[slot] = best;

                var edge = egraph.parentHead(&class_values[slot]);
                while (!EG.isParentEnd(edge)) {
                    const pid = egraph.parentClassIdAt(edge);
                    edge = egraph.parentNext(edge);
                    const parent_slot = egraph.classSlot(pid) orelse continue;
                    if (!in_queue.items[parent_slot]) {
                        queue.items[tail] = parent_slot;
                        tail = (tail + 1) % n;
                        count += 1;
                        in_queue.items[parent_slot] = true;
                    }
                }
            }
        }

        pub fn run(
            self: *const Self,
            egraph: *EG,
            rules: []const RW,
            budgets: []const GuidedRuleBudget,
        ) Allocator.Error!GuidedRunReport {
            const allocator = egraph.allocator;
            if (!egraph.clean) _ = try egraph.rebuild();

            var report = GuidedRunReport{
                .peak_nodes = egraph.nodeCount(),
            };
            if (rules.len == 0) {
                report.final_nodes = egraph.nodeCount();
                report.final_classes = egraph.classCount();
                return report;
            }

            const compiled = try allocator.alloc(?Program, rules.len);
            var compiled_init: usize = 0;
            defer {
                for (compiled[0..compiled_init]) |*opt_p| {
                    if (opt_p.*) |*p| p.deinit(allocator);
                }
                allocator.free(compiled);
            }
            for (rules, 0..) |*rule, i| {
                compiled[i] = switch (rule.searcher) {
                    .pattern => |pat| try Program.compile(allocator, pat),
                    .custom => null,
                };
                compiled_init += 1;
            }

            const RuleOrder = struct {
                idx: usize,
                priority: i16,
                fn lessThan(_: void, a: @This(), b: @This()) bool {
                    if (a.priority != b.priority) return a.priority > b.priority;
                    return a.idx < b.idx;
                }
            };
            const rule_order = try allocator.alloc(RuleOrder, rules.len);
            defer allocator.free(rule_order);
            for (0..rules.len) |i| {
                const bud = if (i < budgets.len) budgets[i] else self.config.default_budget;
                rule_order[i] = .{ .idx = i, .priority = bud.priority };
            }
            std.mem.sort(RuleOrder, rule_order, {}, RuleOrder.lessThan);

            const ClassRank = struct {
                id: Id,
                cost: f64,
                fn lessThan(_: void, a: @This(), b: @This()) bool {
                    if (a.cost != b.cost) return a.cost < b.cost;
                    return a.id.index() < b.id.index();
                }
            };
            const ScoredMatch = struct {
                match_idx: usize,
                cost: f64,
                root_id: u32,
                fn lessThan(_: void, a: @This(), b: @This()) bool {
                    if (a.cost != b.cost) return a.cost < b.cost;
                    if (a.root_id != b.root_id) return a.root_id < b.root_id;
                    return a.match_idx < b.match_idx;
                }
            };
            const NodeCostIdx = struct {
                idx: usize,
                cost: f64,
                fn lessThan(_: void, a: @This(), b: @This()) bool {
                    if (a.cost != b.cost) return a.cost < b.cost;
                    return a.idx < b.idx;
                }
            };

            var class_costs: std.ArrayList(f64) = .empty;
            defer class_costs.deinit(allocator);
            var cost_queue: std.ArrayList(usize) = .empty;
            defer cost_queue.deinit(allocator);
            var cost_in_queue: std.ArrayList(bool) = .empty;
            defer cost_in_queue.deinit(allocator);
            // Stable Id-indexed scores survive swap-removal of dense classes during apply.
            var costs_by_id: std.ArrayList(f64) = .empty;
            defer costs_by_id.deinit(allocator);
            var ranks: std.ArrayList(ClassRank) = .empty;
            defer ranks.deinit(allocator);
            var beam_ids: std.ArrayList(Id) = .empty;
            defer beam_ids.deinit(allocator);
            var beam_in_set: std.ArrayList(bool) = .empty;
            defer beam_in_set.deinit(allocator);
            var matches: std.ArrayList(pattern_mod.Match) = .empty;
            defer {
                for (matches.items) |*m| m.deinit(allocator);
                matches.deinit(allocator);
            }
            var scored: std.ArrayList(ScoredMatch) = .empty;
            defer scored.deinit(allocator);
            var node_ranks: std.ArrayList(NodeCostIdx) = .empty;
            defer node_ranks.deinit(allocator);
            var keep_mask: std.ArrayList(bool) = .empty;
            defer keep_mask.deinit(allocator);

            var iter: usize = 0;
            while (iter < self.config.iter_limit) : (iter += 1) {
                const version_before = egraph.memo_version;
                try self.computeBottomUpCosts(egraph, &class_costs, &cost_queue, &cost_in_queue, allocator);

                const class_ids = egraph.classIds();
                const n_classes = class_ids.len;
                try costs_by_id.resize(allocator, egraph.slab_len);
                @memset(costs_by_id.items, std.math.inf(f64));
                for (class_ids, 0..) |cid, slot| costs_by_id.items[cid.index()] = class_costs.items[slot];

                ranks.clearRetainingCapacity();
                try ranks.ensureTotalCapacity(allocator, n_classes);
                for (class_ids, 0..) |cid, slot| {
                    ranks.appendAssumeCapacity(.{ .id = cid, .cost = class_costs.items[slot] });
                }
                std.mem.sort(ClassRank, ranks.items, {}, ClassRank.lessThan);

                try beam_in_set.resize(allocator, n_classes);
                @memset(beam_in_set.items, false);
                beam_ids.clearRetainingCapacity();

                for (self.config.preserve_roots) |pr| {
                    if (egraph.classSlot(pr)) |slot| {
                        if (!beam_in_set.items[slot]) {
                            beam_in_set.items[slot] = true;
                            try beam_ids.append(allocator, class_ids[slot]);
                        }
                    }
                }

                if (self.config.pin_root_cone) {
                    var pinned_i: usize = 0;
                    while (pinned_i < beam_ids.items.len) : (pinned_i += 1) {
                        const slot = egraph.classSlot(beam_ids.items[pinned_i]).?;
                        var best_node: ?*const Language = null;
                        var best_cost = std.math.inf(f64);
                        for (egraph.classValues()[slot].nodes.items) |*node| {
                            var nc = self.nodeCostF64(egraph, egraph.classIds()[slot], node);
                            if (!std.math.isFinite(nc) or nc < 0.0) continue;
                            for (node.children()) |child| {
                                const cs = egraph.classSlot(child) orelse {
                                    nc = std.math.inf(f64);
                                    break;
                                };
                                nc += class_costs.items[cs];
                            }
                            if (nc < best_cost or (nc == best_cost and best_node != null and
                                node.children().len < best_node.?.children().len))
                            {
                                best_node = node;
                                best_cost = nc;
                            }
                        }
                        if (best_node) |node| {
                            for (node.children()) |child| {
                                const cs = egraph.classSlot(child) orelse continue;
                                if (!beam_in_set.items[cs]) {
                                    beam_in_set.items[cs] = true;
                                    try beam_ids.append(allocator, class_ids[cs]);
                                }
                            }
                        }
                    }
                }

                const max_beam = if (self.config.beam_width == 0) n_classes else @min(self.config.beam_width, n_classes);
                var min_beam_cost: f64 = std.math.inf(f64);
                for (ranks.items) |rk| {
                    if (beam_ids.items.len >= max_beam) break;
                    const slot = egraph.classSlot(rk.id) orelse continue;
                    if (!beam_in_set.items[slot]) {
                        beam_in_set.items[slot] = true;
                        try beam_ids.append(allocator, rk.id);
                    }
                    if (rk.cost < min_beam_cost) min_beam_cost = rk.cost;
                }
                if (!std.math.isFinite(min_beam_cost)) min_beam_cost = 1.0;
                if (beam_ids.items.len < n_classes) report.search_limited = true;

                var iter_merges: usize = 0;
                var hit_node_limit = false;

                for (rule_order) |ro| {
                    const r_idx = ro.idx;
                    const rule = &rules[r_idx];
                    const bud = if (r_idx < budgets.len) budgets[r_idx] else self.config.default_budget;

                    for (matches.items) |*m| m.deinit(allocator);
                    matches.clearRetainingCapacity();

                    // Earlier rules may have merged beam roots; avoid duplicate searches.
                    var beam_len: usize = 0;
                    for (beam_ids.items) |bid| {
                        const cid = egraph.find(bid);
                        if (std.mem.indexOfScalar(Id, beam_ids.items[0..beam_len], cid) == null) {
                            beam_ids.items[beam_len] = cid;
                            beam_len += 1;
                        }
                    }
                    beam_ids.shrinkRetainingCapacity(beam_len);
                    if (compiled[r_idx]) |*prog| {
                        try prog.runOnClasses(allocator, egraph, beam_ids.items, &matches, null);
                    } else {
                        try rule.search(allocator, egraph, &matches, null);
                    }
                    if (matches.items.len == 0) continue;

                    scored.clearRetainingCapacity();
                    try scored.ensureTotalCapacity(allocator, matches.items.len);
                    for (matches.items, 0..) |m, mi| {
                        const cid = egraph.find(m.root_id);
                        // Custom searchers obey the same beam contract as compiled rules.
                        if (std.mem.indexOfScalar(Id, beam_ids.items, cid) == null) continue;
                        const c = if (cid.index() < costs_by_id.items.len) costs_by_id.items[cid.index()] else std.math.inf(f64);
                        if (bud.max_cost_ratio > 0.0 and c > min_beam_cost * bud.max_cost_ratio + 1e-12) {
                            report.search_limited = true;
                            continue;
                        }
                        scored.appendAssumeCapacity(.{
                            .match_idx = mi,
                            .cost = c,
                            .root_id = @intFromEnum(m.root_id),
                        });
                    }
                    std.mem.sort(ScoredMatch, scored.items, {}, ScoredMatch.lessThan);

                    var productive: usize = 0;
                    for (scored.items) |sm| {
                        if (bud.max_matches_per_iter != 0 and productive >= bud.max_matches_per_iter) {
                            report.search_limited = true;
                            break;
                        }
                        if (egraph.nodeCount() >= self.config.node_limit) {
                            hit_node_limit = true;
                            break;
                        }
                        if (!guided_mod.permitsRewrite(CostFn, self.cost_fn, egraph, r_idx, &matches.items[sm.match_idx])) {
                            report.domain_pruned_matches += 1;
                            report.search_limited = true;
                            continue;
                        }
                        report.total_matches += 1;
                        const before_apply = egraph.memo_version;
                        if (try rule.applyMatch(egraph, &matches.items[sm.match_idx])) {
                            iter_merges += 1;
                        }
                        // No-op matches must not monopolize a rule's beam budget forever.
                        if (egraph.memo_version != before_apply) productive += 1;
                        report.peak_nodes = @max(report.peak_nodes, egraph.nodeCount());
                    }
                    if (hit_node_limit) break;
                }

                _ = try egraph.rebuild();
                report.total_merges += iter_merges;

                if (self.config.prune_cost_factor > 0.0 and self.config.keep_top_k_per_class > 0) {
                    try self.computeBottomUpCosts(egraph, &class_costs, &cost_queue, &cost_in_queue, allocator);
                    const cv = egraph.classValues();
                    for (cv, 0..) |*cls, slot| {
                        if (cls.nodes.items.len <= self.config.keep_top_k_per_class) continue;
                        const best_c = class_costs.items[slot];
                        if (!std.math.isFinite(best_c)) continue;

                        node_ranks.clearRetainingCapacity();
                        try node_ranks.ensureTotalCapacity(allocator, cls.nodes.items.len);
                        for (cls.nodes.items, 0..) |*node, ni| {
                            var nc = self.nodeCostF64(egraph, egraph.classIds()[slot], node);
                            var ok = std.math.isFinite(nc);
                            if (ok) {
                                for (node.children()) |ch| {
                                    const cs = egraph.classSlot(ch) orelse {
                                        ok = false;
                                        break;
                                    };
                                    nc += class_costs.items[cs];
                                }
                            }
                            node_ranks.appendAssumeCapacity(.{
                                .idx = ni,
                                .cost = if (ok and std.math.isFinite(nc)) nc else std.math.inf(f64),
                            });
                        }
                        std.mem.sort(NodeCostIdx, node_ranks.items, {}, NodeCostIdx.lessThan);

                        try keep_mask.resize(allocator, cls.nodes.items.len);
                        @memset(keep_mask.items, false);
                        // Preserve every current minimum-cost witness, including acyclic
                        // witnesses tied with zero-cost cyclic alternatives.
                        const cutoff = best_c * @max(1.0, self.config.prune_cost_factor) + 1e-12;
                        for (node_ranks.items, 0..) |nr, rank_pos| {
                            if (rank_pos < self.config.keep_top_k_per_class or nr.cost <= cutoff) {
                                keep_mask.items[nr.idx] = true;
                            }
                        }
                        const dropped = egraph.subsumeClassNodes(slot, keep_mask.items);
                        report.nodes_pruned += dropped;
                        if (dropped > 0) report.search_limited = true;
                        if (dropped > 0 and self.config.compact_subsumed) {
                            report.compacted_bytes += egraph.compactClassNodes(slot);
                        }
                    }
                }

                const cur_nodes = egraph.nodeCount();
                if (cur_nodes > report.peak_nodes) report.peak_nodes = cur_nodes;
                report.iterations = iter + 1;

                if (hit_node_limit) {
                    report.stop_reason = .node_limit;
                    break;
                }
                if (egraph.memo_version == version_before) {
                    report.stop_reason = .saturated;
                    break;
                }
            } else {
                report.stop_reason = .iteration_limit;
            }

            report.final_nodes = egraph.nodeCount();
            report.final_classes = egraph.classCount();
            return report;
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
