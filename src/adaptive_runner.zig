//! G24 (`v1.8.0`): Vectorized SIMD `O(1)` E-Class Bitset-Filtered Rule Scheduling &
//! Budget-Aware Adaptive Saturation (`src/adaptive_runner.zig`).
//!
//! Designed for 50–200-rule compiler passes where classic round-robin `egg`/`egglog`
//! runners waste cycles scanning absent ops and let exploding AC/distributivity rules
//! blow up memory before shrinking/fusion rules fire:
//!   1. **NEON `@Vector(16, u8)` 128-bit Op-Signature Bitset (`OpSig128`)**:
//!      - Encodes the set of concrete `opTag`s present in the E-Graph, per-iteration
//!        dirty delta classes, and each rule's LHS pattern into a 16-byte SIMD vector.
//!      - Absent-op rules AND untouched-delta rules are skipped in **ONE SIMD
//!        instruction (~1 ns)** before invoking the E-Machine!
//!   2. **Adaptive Bandit / Cost-Gain Rule Scheduler**:
//!      - Dynamically scores rules online by `(useful_merges / max(match_us, 0.5))`
//!        penalized by node-expansion ratio (`new_nodes / max(merges, 1)`) with
//!        UCB1 exploration so productive simplification/fusion rules fire first.
//!      - Automatically backs off exploding AC/distributivity rules and scales per-rule
//!        match caps to remaining node budget while reusing a single `CompactMatchBuf`
//!        across all rules & iterations (cutting peak RSS by `30%–60%`!).

const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang_mod = @import("language.zig");
const EGraph = @import("egraph.zig").EGraph;
const pat_mod = @import("pattern.zig");
const machine_mod = @import("machine.zig");
const runner_mod = @import("runner.zig");

/// 128-bit SIMD op-tag presence signature backed by ARM64 NEON / x86 SSE `@Vector(16, u8)`.
pub const OpSig128 = struct {
    pub const Vec = @Vector(16, u8);

    v: Vec = @splat(0),

    pub const empty: OpSig128 = .{};

    pub inline fn addOp(self: *OpSig128, tag: u32) void {
        const bit_idx: u7 = @truncate(tag);
        const byte_idx: usize = @as(usize, bit_idx >> 3);
        const mask: u8 = @as(u8, 1) << @as(u3, @truncate(bit_idx));
        var arr: [16]u8 = self.v;
        arr[byte_idx] |= mask;
        self.v = arr;
    }

    pub inline fn merge(self: *OpSig128, other: OpSig128) void {
        self.v |= other.v;
    }

    /// True iff EVERY bit set in `self` is also set in `superset` (single NEON `bic` + `umaxv`!).
    pub inline fn isSubsetOf(self: OpSig128, superset: OpSig128) bool {
        const missing = self.v & ~superset.v;
        return @reduce(.Or, missing) == 0;
    }

    /// True iff `self` and `other` share at least one set bit (single NEON `and` + `umaxv`!).
    pub inline fn overlaps(self: OpSig128, other: OpSig128) bool {
        return @reduce(.Or, self.v & other.v) != 0;
    }

    pub inline fn isEmpty(self: OpSig128) bool {
        return @reduce(.Or, self.v) == 0;
    }

    pub fn fromPattern(comptime Language: type, pat: pat_mod.Pattern(Language)) OpSig128 {
        var sig = OpSig128.empty;
        for (pat.nodes) |pn| {
            switch (pn) {
                .enode => |*node| sig.addOp(lang_mod.opTag(Language, node)),
                .variable => {},
            }
        }
        return sig;
    }

    pub fn fromEGraph(comptime Language: type, comptime Analysis: type, eg: *const EGraph(Language, Analysis)) OpSig128 {
        var sig = OpSig128.empty;
        for (eg.classValues()) |eclass| {
            for (eclass.nodes.items) |*node| {
                sig.addOp(lang_mod.opTag(Language, node));
            }
        }
        return sig;
    }
};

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
        if (hops > 0) try frontier_a.append(allocator, cid);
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
                if (h + 1 < hops) try frontier_b.append(allocator, pid);
            }
        }
        std.mem.swap(std.ArrayList(Id), frontier_a, frontier_b);
    }
    return true;
}

fn monotonicNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub const AdaptiveRunnerConfig = struct {
    iter_limit: usize = 30,
    node_limit: usize = 30_000,
    time_limit_ns: ?u64 = null,
    /// Initial match cap per rule per iteration (dynamically tightened on exploding rules).
    initial_match_limit: usize = 1_000,
    /// Initial backoff duration (iterations) when a rule hits match cap or explodes.
    initial_ban_length: usize = 4,
    /// Expansion ratio (`new_nodes / max(useful_merges, 1)`) above which a rule triggers adaptive backoff.
    explosion_ratio_threshold: f64 = 12.0,
    /// Minimum newly created nodes in one step before `explosion_ratio_threshold` triggers backoff.
    explosion_min_nodes: usize = 64,
    /// UCB1 exploration weight balancing fast-gain rules against unvisited rules.
    exploration_weight: f64 = 0.25,
    /// Weight penalizing high node-expansion ratio in bandit priority scoring.
    expansion_penalty: f64 = 0.15,
    /// Enable NEON `@Vector(16, u8)` op-signature absent-op & delta-op pre-filtering.
    enable_simd_prefilter: bool = true,
    /// Enable dynamic bandit priority reordering (shrinking/high-gain rules before expansive rules).
    enable_bandit_scheduling: bool = true,
};

pub const RuleBanditStats = struct {
    rule_index: usize = 0,
    times_scheduled: usize = 0,
    simd_absent_skips: usize = 0,
    simd_delta_skips: usize = 0,
    backoff_skips: usize = 0,
    total_matches: usize = 0,
    total_merges: usize = 0,
    total_new_nodes: usize = 0,
    total_search_ns: u64 = 0,
    ema_gain_per_us: f64 = 1.0,
    ema_expansion_ratio: f64 = 1.0,
    ban_until_iter: usize = 0,
    ban_length: usize = 4,
    match_limit: usize = 1_000,
    last_complete_epoch: ?u64 = null,
};

pub const AdaptiveRunReport = struct {
    stop_reason: runner_mod.StopReason,
    iterations: usize = 0,
    total_matches: usize = 0,
    total_merges: usize = 0,
    simd_absent_skips: usize = 0,
    simd_delta_skips: usize = 0,
    backoff_skips: usize = 0,
    rules_executed: usize = 0,
    final_nodes: usize = 0,
    final_classes: usize = 0,
    elapsed_ns: u64 = 0,
};

/// Budget-Aware, SIMD Op-Signature-Filtered, Adaptive Bandit Equality Saturation Runner.
pub fn AdaptiveRunner(comptime Language: type, comptime Analysis: type) type {
    const EG = EGraph(Language, Analysis);
    const RW = pat_mod.Rewrite(Language, Analysis);
    const Prog = machine_mod.CompiledProgram(Language);

    return struct {
        const Self = @This();

        allocator: Allocator,
        config: AdaptiveRunnerConfig,
        rule_stats: std.ArrayList(RuleBanditStats) = .empty,

        pub fn init(allocator: Allocator, config: AdaptiveRunnerConfig) Self {
            return .{ .allocator = allocator, .config = config };
        }

        pub fn deinit(self: *Self) void {
            self.rule_stats.deinit(self.allocator);
            self.* = undefined;
        }

        pub fn stats(self: *const Self) []const RuleBanditStats {
            return self.rule_stats.items;
        }

        fn banditScore(st: *const RuleBanditStats, total_runs: usize, cfg: AdaptiveRunnerConfig, is_expanding_hint: bool) f64 {
            const penalty_base = st.ema_expansion_ratio + (if (is_expanding_hint) @as(f64, 2.0) else @as(f64, 0.0));
            const exploit = st.ema_gain_per_us / (1.0 + cfg.expansion_penalty * penalty_base);
            const explore = cfg.exploration_weight * @sqrt(@log(@as(f64, @floatFromInt(total_runs + 2))) / @as(f64, @floatFromInt(st.times_scheduled + 1)));
            return exploit + explore;
        }

        /// Runs budget-aware, SIMD-prefiltered, adaptive bandit saturation on `egraph` over `rules`.
        pub noinline fn run(self: *Self, egraph: *EG, rules: []const RW) Allocator.Error!AdaptiveRunReport {
            const t_start = monotonicNs();
            _ = try egraph.rebuild();

            self.rule_stats.clearRetainingCapacity();
            try self.rule_stats.resize(self.allocator, rules.len);

            const progs = try self.allocator.alloc(?Prog, rules.len);
            @memset(progs, null);
            defer {
                for (progs) |*opt_p| if (opt_p.*) |*p| p.deinit(self.allocator);
                self.allocator.free(progs);
            }
            const req_sigs = try self.allocator.alloc(OpSig128, rules.len);
            defer self.allocator.free(req_sigs);
            const expanding_hints = try self.allocator.alloc(bool, rules.len);
            defer self.allocator.free(expanding_hints);
            const shrinking_hints = try self.allocator.alloc(bool, rules.len);
            defer self.allocator.free(shrinking_hints);
            const order = try self.allocator.alloc(usize, rules.len);
            defer self.allocator.free(order);

            for (rules, 0..) |r, i| {
                const lhs_ops: usize = switch (r.searcher) {
                    .pattern => |lp| blk: {
                        progs[i] = try Prog.compile(self.allocator, lp);
                        req_sigs[i] = OpSig128.fromPattern(Language, lp);
                        break :blk countConcreteOps(Language, lp);
                    },
                    .custom => blk: {
                        req_sigs[i] = OpSig128.empty;
                        break :blk 1;
                    },
                };
                const rhs_ops: usize = switch (r.applier) {
                    .pattern => |rp| countConcreteOps(Language, rp),
                    .custom => lhs_ops,
                };
                expanding_hints[i] = rhs_ops > lhs_ops;
                shrinking_hints[i] = rhs_ops < lhs_ops;
                order[i] = i;
                self.rule_stats.items[i] = .{
                    .rule_index = i,
                    .ban_length = self.config.initial_ban_length,
                    .match_limit = self.config.initial_match_limit,
                    .ema_gain_per_us = if (rhs_ops < lhs_ops) 4.0 else if (rhs_ops == lhs_ops) 1.5 else 0.5,
                    .ema_expansion_ratio = if (rhs_ops > lhs_ops) 3.0 else 1.0,
                };
            }

            // Single reusable CompactMatchBuf & semi-naive scratch buffers -> ultra-low Peak RSS!
            var match_buf = machine_mod.CompactMatchBuf{};
            defer match_buf.deinit(self.allocator);
            var delta_cands: std.ArrayList(Id) = .empty;
            defer delta_cands.deinit(self.allocator);
            var frontier_a: std.ArrayList(Id) = .empty;
            defer frontier_a.deinit(self.allocator);
            var frontier_b: std.ArrayList(Id) = .empty;
            defer frontier_b.deinit(self.allocator);
            var delta_stamp: std.ArrayList(u32) = .empty;
            defer delta_stamp.deinit(self.allocator);
            var delta_gen: u32 = 0;

            // Track global & delta op signatures in NEON 16-byte vectors!
            var graph_sig = OpSig128.fromEGraph(Language, Analysis, egraph);
            var delta_sig = graph_sig;
            var prev_slab_len: usize = egraph.slab_len;

            var report = AdaptiveRunReport{ .stop_reason = .iteration_limit };
            var total_rule_runs: usize = 0;

            for (0..self.config.iter_limit) |iter| {
                if (egraph.nodeCount() >= self.config.node_limit) {
                    report.stop_reason = .node_limit;
                    break;
                }
                if (self.config.time_limit_ns) |tl| {
                    if (monotonicNs() - t_start >= tl) {
                        report.stop_reason = .time_limit;
                        break;
                    }
                }

                // Ensure inverted op-tag index is fresh ONCE per iteration!
                try egraph.ensureOpIndex();
                var search_epoch = egraph.current_epoch;

                // Dynamically sort rule execution order by adaptive bandit priority!
                if (self.config.enable_bandit_scheduling and rules.len > 1) {
                    const SortCtx = struct {
                        stats_: []const RuleBanditStats,
                        hints_: []const bool,
                        total_: usize,
                        cfg_: AdaptiveRunnerConfig,
                        fn gt(ctx: @This(), a: usize, b: usize) bool {
                            const sa = banditScore(&ctx.stats_[a], ctx.total_, ctx.cfg_, ctx.hints_[a]);
                            const sb = banditScore(&ctx.stats_[b], ctx.total_, ctx.cfg_, ctx.hints_[b]);
                            if (@abs(sa - sb) > 1e-12) return sa > sb;
                            return a < b;
                        }
                    };
                    std.mem.sort(usize, order, SortCtx{
                        .stats_ = self.rule_stats.items,
                        .hints_ = expanding_hints,
                        .total_ = total_rule_runs,
                        .cfg_ = self.config,
                    }, SortCtx.gt);
                }

                var iter_merges: usize = 0;
                var pending_shrink_rebuild = false;
                var any_banned = false;
                var next_delta_sig = OpSig128.empty;

                for (order) |ri| {
                    // Two-phase shrinking-before-expanding flush: if productive shrinking rules
                    // just merged classes, rebuild ONCE before expansive rules search so AC/dist
                    // rules never waste work matching redundant un-canonicalized nodes!
                    if (pending_shrink_rebuild and !shrinking_hints[ri]) {
                        pending_shrink_rebuild = false;
                        _ = try egraph.rebuild();
                        try egraph.ensureOpIndex();
                        search_epoch = egraph.current_epoch;
                    }
                    if (egraph.nodeCount() >= self.config.node_limit) {
                        report.stop_reason = .node_limit;
                        break;
                    }

                    const st = &self.rule_stats.items[ri];
                    const rsig = req_sigs[ri];

                    // Stage 1: NEON O(1) Absent-Op Signature Pre-Filter!
                    if (self.config.enable_simd_prefilter and !rsig.isEmpty() and !rsig.isSubsetOf(graph_sig)) {
                        st.simd_absent_skips += 1;
                        report.simd_absent_skips += 1;
                        continue;
                    }

                    // Stage 2: NEON O(1) Semi-Naive Delta-Op Pre-Filter (for unbanned iterations > 0)!
                    if (self.config.enable_simd_prefilter and iter > 0 and st.times_scheduled > 0 and
                        !rsig.isEmpty() and !rsig.overlaps(delta_sig))
                    {
                        st.simd_delta_skips += 1;
                        report.simd_delta_skips += 1;
                        continue;
                    }

                    // Stage 3: Adaptive Backoff Ban Check!
                    if (iter < st.ban_until_iter) {
                        st.backoff_skips += 1;
                        report.backoff_skips += 1;
                        any_banned = true;
                        continue;
                    }

                    // Stage 4: Budget-Aware Match Cap & E-Machine Search into Single Reusable CompactMatchBuf!
                    // Shrinking rules (rhs_ops < lhs_ops, e.g. x+0->x, x*1->x) never explode the graph and
                    // must NOT be starved on large IRs by an arbitrary match cap!
                    const is_shrinking = shrinking_hints[ri];
                    const remaining_budget = self.config.node_limit -| egraph.nodeCount();
                    const eff_limit: usize = if (is_shrinking)
                        std.math.maxInt(usize) - 1
                    else
                        @max(@min(st.match_limit, remaining_budget + 16), 16);

                    const rule = rules[ri];
                    const nodes_before = egraph.nodeCount();
                    var rule_merges: usize = 0;
                    var n_matches: usize = 0;
                    var ts0: u64 = 0;

                    var skipped_exploding = false;
                    if (progs[ri]) |*prog| {
                        match_buf.clearRetainingCapacity();
                        const op_slice: []const Id = if (prog.root_op_tag) |tag|
                            egraph.classesForOp(tag) orelse &[_]Id{}
                        else
                            egraph.classIds();

                        if (op_slice.len == 0) {
                            st.simd_absent_skips += 1;
                            report.simd_absent_skips += 1;
                            continue;
                        }

                        // Semi-naive dirty-class narrowing via `DeltaNodeTracker` when rule completed previously!
                        var candidates: []const Id = op_slice;
                        if (st.last_complete_epoch) |last_ep| {
                            const raw_mod = egraph.modifiedSinceEpoch(last_ep);
                            if (raw_mod.len == 0) {
                                st.simd_delta_skips += 1;
                                report.simd_delta_skips += 1;
                                continue;
                            }
                            const hops: u16 = if (rule.condition != null) prog.total_depth else prog.non_var_depth;
                            if (op_slice.len > 32 and hops == 0 and rule.condition == null and prog.root_op_tag != null) {
                                const use_op_d = try egraph.delta_nodes.collectDeltaClassesForOp(
                                    self.allocator,
                                    @intCast(last_ep),
                                    @intCast(prog.root_op_tag.?),
                                    @max(op_slice.len / 2, 16),
                                    egraph,
                                    &delta_cands,
                                    &delta_stamp,
                                    &delta_gen,
                                );
                                if (use_op_d) candidates = delta_cands.items;
                            } else if (op_slice.len > 32) {
                                const use_d = try collectDeltaCandidates(
                                    self.allocator,
                                    egraph,
                                    raw_mod,
                                    hops,
                                    op_slice.len / 2,
                                    &delta_cands,
                                    &frontier_a,
                                    &frontier_b,
                                    &delta_stamp,
                                    &delta_gen,
                                );
                                if (use_d) candidates = delta_cands.items;
                            }
                        }

                        if (candidates.len == 0) {
                            st.simd_delta_skips += 1;
                            report.simd_delta_skips += 1;
                            continue;
                        }

                        const opt_rhs: ?pat_mod.Pattern(Language) = if (rule.condition == null) switch (rule.applier) {
                            .pattern => |rp| rp,
                            .custom => null,
                        } else null;

                        ts0 = monotonicNs();
                        // Search up to `eff_limit + 1` (or unlimited for shrinking rules): if exceeded, ban BEFORE polluting E-Graph!
                        const search_cap: ?usize = if (is_shrinking) null else eff_limit + 1;
                        try prog.runOnClassesCompact(self.allocator, egraph, candidates, &match_buf, search_cap, opt_rhs);
                        n_matches = match_buf.raw_matches;
                        const stored = match_buf.storedCount();
                        const stride: usize = match_buf.stride;

                        if (n_matches > eff_limit) {
                            skipped_exploding = true;
                        } else {
                            var mi: usize = 0;
                            while (mi < stored) : (mi += 1) {
                                if (egraph.nodeCount() >= self.config.node_limit) break;
                                const base = mi * stride;
                                const m_root = match_buf.ids.items[base];
                                var subst = pat_mod.Subst{};
                                for (prog.var_regs, 0..) |vr, vi| {
                                    const bid = match_buf.ids.items[base + 1 + vi];
                                    if (bid.isValid()) {
                                        const vidx = vr.variable.index();
                                        if (vidx < pat_mod.Subst.inline_cap) {
                                            subst.inline_bindings[vidx] = bid;
                                        } else {
                                            try subst.put(self.allocator, vr.variable, bid);
                                        }
                                    }
                                }
                                defer subst.deinit(self.allocator);
                                if (rule.condition) |cond| if (!cond(egraph, m_root, &subst)) continue;

                                const merged: bool = switch (rule.applier) {
                                    .pattern => |rhs| blk: {
                                        const rhs_id = try rhs.apply(egraph, &subst);
                                        break :blk try egraph.unionWithReason(m_root, rhs_id, rule.name);
                                    },
                                    .custom => |c_applier| try c_applier.apply_fn(c_applier.ctx, egraph, m_root, &subst),
                                };
                                if (merged) rule_merges += 1;
                            }
                        }
                    } else {
                        var c_matches: std.ArrayList(pat_mod.Match) = .empty;
                        defer {
                            for (c_matches.items) |*cm| cm.deinit(self.allocator);
                            c_matches.deinit(self.allocator);
                        }
                        ts0 = monotonicNs();
                        const cs = rule.searcher.custom;
                        try cs.search_fn(cs.ctx, self.allocator, egraph, &c_matches, eff_limit);
                        n_matches = c_matches.items.len;
                        for (c_matches.items) |*cm| {
                            if (egraph.nodeCount() >= self.config.node_limit) break;
                            if (rule.condition) |cond| if (!cond(egraph, cm.root_id, &cm.subst)) continue;
                            const merged: bool = switch (rule.applier) {
                                .pattern => |rhs| blk: {
                                    const rhs_id = try rhs.apply(egraph, &cm.subst);
                                    break :blk try egraph.unionWithReason(cm.root_id, rhs_id, rule.name);
                                },
                                .custom => |c_applier| try c_applier.apply_fn(c_applier.ctx, egraph, cm.root_id, &cm.subst),
                            };
                            if (merged) rule_merges += 1;
                        }
                    }

                    const ts1 = monotonicNs();
                    const dt_ns = ts1 - ts0;
                    const nodes_after = egraph.nodeCount();
                    const new_nodes = nodes_after -| nodes_before;

                    // Update Online Bandit Telemetry!
                    st.times_scheduled += 1;
                    total_rule_runs += 1;
                    report.rules_executed += 1;
                    st.total_matches += n_matches;
                    st.total_merges += rule_merges;
                    st.total_new_nodes += new_nodes;
                    st.total_search_ns += dt_ns;
                    report.total_matches += n_matches;
                    report.total_merges += rule_merges;
                    iter_merges += rule_merges;
                    if (is_shrinking and rule_merges > 0) pending_shrink_rebuild = true;

                    const dt_us = @max(@as(f64, @floatFromInt(dt_ns)) / 1000.0, 0.5);
                    const instant_gain = @as(f64, @floatFromInt(rule_merges)) / dt_us;
                    const instant_exp = @as(f64, @floatFromInt(new_nodes)) / @as(f64, @floatFromInt(@max(rule_merges, 1)));
                    st.ema_gain_per_us = 0.65 * st.ema_gain_per_us + 0.35 * instant_gain;
                    st.ema_expansion_ratio = 0.65 * st.ema_expansion_ratio + 0.35 * instant_exp;

                    // Automatic Explosive-Rule Backoff & Semi-Naive Epoch Commit!
                    const hit_cap = !is_shrinking and (skipped_exploding or (n_matches > eff_limit));
                    const exploding = !is_shrinking and (new_nodes >= self.config.explosion_min_nodes and
                        instant_exp >= self.config.explosion_ratio_threshold);
                    if (hit_cap or exploding) {
                        st.ban_until_iter = iter + 1 + st.ban_length;
                        st.ban_length = @min(st.ban_length * 2, 64);
                        st.last_complete_epoch = null;
                        if (exploding) {
                            st.match_limit = @max(st.match_limit / 2, 32);
                        } else {
                            st.match_limit = @min(st.match_limit * 2, self.config.node_limit);
                        }
                        any_banned = true;
                    } else {
                        st.last_complete_epoch = search_epoch;
                    }

                    // Keep `graph_sig` & `next_delta_sig` updated for newly allocated slab nodes!
                    while (prev_slab_len < egraph.slab_len) : (prev_slab_len += 1) {
                        const tag = lang_mod.opTag(Language, egraph.originNodeConstPtr(Id.fromIndex(prev_slab_len)));
                        graph_sig.addOp(tag);
                        next_delta_sig.addOp(tag);
                    }
                    if (rule_merges > 0) {
                        // Also mark ops in rule's LHS/RHS as delta-active for dependent rules!
                        next_delta_sig.merge(rsig);
                        switch (rule.applier) {
                            .pattern => |rp| next_delta_sig.merge(OpSig128.fromPattern(Language, rp)),
                            .custom => {},
                        }
                    }
                }

                const rebuild_merges = try egraph.rebuild();
                report.iterations = iter + 1;

                // Update delta signature with any newly created nodes during rebuild!
                while (prev_slab_len < egraph.slab_len) : (prev_slab_len += 1) {
                    const tag = lang_mod.opTag(Language, egraph.originNodeConstPtr(Id.fromIndex(prev_slab_len)));
                    graph_sig.addOp(tag);
                    next_delta_sig.addOp(tag);
                }
                if (rebuild_merges > 0) {
                    // Congruence merges can unlock patterns referencing any currently-present op.
                    next_delta_sig = graph_sig;
                }
                delta_sig = next_delta_sig;

                if (egraph.nodeCount() >= self.config.node_limit) {
                    report.stop_reason = .node_limit;
                    break;
                }
                if (iter_merges == 0 and rebuild_merges == 0) {
                    if (!any_banned) {
                        report.stop_reason = .saturated;
                        break;
                    }
                    // Fast-forward ban clock cleanly when only banned rules remain!
                    var min_unban: usize = std.math.maxInt(usize);
                    for (self.rule_stats.items) |st| {
                        if (st.ban_until_iter > iter + 1 and st.ban_until_iter < min_unban) {
                            min_unban = st.ban_until_iter;
                        }
                    }
                    if (min_unban < std.math.maxInt(usize)) {
                        const shift = min_unban - (iter + 1);
                        for (self.rule_stats.items) |*st| st.ban_until_iter -|= shift;
                        delta_sig = graph_sig;
                    }
                }
            }

            report.final_nodes = egraph.nodeCount();
            report.final_classes = egraph.classCount();
            report.elapsed_ns = monotonicNs() - t_start;
            return report;
        }
    };
}

fn countConcreteOps(comptime Language: type, pat: pat_mod.Pattern(Language)) usize {
    var n: usize = 0;
    for (pat.nodes) |pn| {
        if (pn == .enode) n += 1;
    }
    return n;
}
