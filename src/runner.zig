const std = @import("std");
const Allocator = std.mem.Allocator;
const egraph_mod = @import("egraph.zig");
const pattern_mod = @import("pattern.zig");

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
/// **Search -> Apply -> Rebuild**, with pluggable simple/backoff scheduling.
pub fn Runner(comptime Language: type, comptime Analysis: type) type {
    const EG = egraph_mod.EGraph(Language, Analysis);
    const RW = pattern_mod.Rewrite(Language, Analysis);
    const Match = pattern_mod.Match;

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
            const allocator = egraph.allocator;
            const start_ts: ?std.Io.Timestamp = if (self.config.io) |io|
                std.Io.Clock.awake.now(io)
            else
                null;

            // Ensure invariants before starting saturation.
            if (!egraph.clean) {
                _ = try egraph.rebuild();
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

            var rule_states = try allocator.alloc(RuleBackoffState, rules.len);
            defer allocator.free(rule_states);
            @memset(rule_states, .{});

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

                const version_before = egraph.memo_version;
                var rules_searched: usize = 0;
                var rules_banned: usize = 0;
                var iter_matches: usize = 0;
                var batch_count: usize = 0;

                // Phase 1: Search (read-only over current e-graph).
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

                    try rule.search(allocator, egraph, &batch.matches, search_limit);

                    switch (self.config.scheduler) {
                        .simple => {},
                        .backoff => |cfg| {
                            const lim = rule_states[r_idx].effectiveMatchLimit(cfg);
                            if (batch.matches.items.len > lim) {
                                batch.hit_limit = true;
                                const ban_len = rule_states[r_idx].nextBanLength(cfg);
                                rule_states[r_idx].banned_until = iter + 1 + ban_len;
                                rule_states[r_idx].times_banned +|= 1;
                                // Trim excess matches so the banned rule doesn't explode this iter.
                                while (batch.matches.items.len > lim) {
                                    var popped = batch.matches.pop().?;
                                    popped.deinit(allocator);
                                }
                            }
                        },
                    }

                    iter_matches += batch.matches.items.len;
                    batch_count += 1;
                }

                // Phase 2: Apply all matched rewrites.
                var iter_merges: usize = 0;
                var hit_node_limit = false;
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

                // Phase 3: Rebuild congruence closure and analysis fixpoint.
                const rebuild_merges = try egraph.rebuild();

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

                // Saturated only if e-graph did not change AND no rules are currently banned.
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
    };
}

fn elapsedNs(start: std.Io.Timestamp, end: std.Io.Timestamp) u64 {
    const ns = start.durationTo(end).nanoseconds;
    return if (ns <= 0) 0 else @intCast(ns);
}
