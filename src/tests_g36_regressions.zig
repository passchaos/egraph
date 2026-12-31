//! G36 v2 regressions adapted from immutable cc08 audit; historical defect comments describe v1.
//! Clean-room independent adversarial audit suite for egraph G36 v1.
const std = @import("std");
const t = std.testing;
const eg = @import("root.zig");
const kb = eg.known_bits_analysis;
const Allocator = std.mem.Allocator;
const Id = eg.Id;

// ============================================================================
// PART 1: Clean-Room Multi-Lane Transfer & Sync-Event Oracle
// ============================================================================

const AuditNode = struct {
    tag: u32 = 0,
    dur: f64 = 1.0,
    out_b: u64 = 0,
    scr_b: u64 = 0,
    out_r: u32 = 0,
    scr_r: u32 = 0,
    lane_mask: u8 = 0xff,
    lane_durs: ?[8]f64 = null,
    kids: eg.language.SmallIds(4) = .{},

    pub fn children(self: *const @This()) []const Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.kids.sliceMut();
    }
};

const AuditCF = struct {
    pub const Cost = f64;
    pub fn nodeCost(_: *const @This(), n: *const AuditNode) f64 {
        return n.dur;
    }
    pub fn outputBytes(_: *const @This(), n: *const AuditNode) u64 {
        return n.out_b;
    }
    pub fn scratchBytes(_: *const @This(), n: *const AuditNode) u64 {
        return n.scr_b;
    }
    pub fn outputRegs(_: *const @This(), n: *const AuditNode) u32 {
        return n.out_r;
    }
    pub fn scratchRegs(_: *const @This(), n: *const AuditNode) u32 {
        return n.scr_r;
    }
    pub fn laneMask(_: *const @This(), n: *const AuditNode) u8 {
        return n.lane_mask;
    }
    pub fn laneDurations(_: *const @This(), n: *const AuditNode) ?[8]f64 {
        return n.lane_durs;
    }
};

/// Clean-room exact binary64 positive accumulator using u2304 (completely independent
/// of ExactPositiveSum and tests_g36_schedule.zig's 34-limb accumulator).
fn cleanRoomExactF64Sum(values: []const f64) !f64 {
    var total_quantum: u2304 = 0; // units of 2^-1074
    for (values) |v| {
        if (!std.math.isFinite(v) or v < 0.0) return error.InvalidCost;
        const raw: u64 = @bitCast(v);
        const biased_exp: u64 = (raw >> 52) & 0x7ff;
        const frac: u64 = raw & 0x000f_ffff_ffff_ffff;
        if (biased_exp == 0 and frac == 0) continue;
        const significand: u64 = if (biased_exp == 0) frac else (frac | (@as(u64, 1) << 52));
        const shift_amt: u12 = if (biased_exp == 0) 0 else @intCast(biased_exp - 1);
        total_quantum += (@as(u2304, significand) << shift_amt);
    }
    if (total_quantum == 0) return 0.0;
    const msb_index: usize = 2303 - @as(usize, @intCast(@clz(total_quantum)));
    if (msb_index < 52) {
        // Subnormal result: exact!
        const sub_bits: u64 = @intCast(total_quantum);
        return @bitCast(sub_bits);
    }
    var drop: u12 = @intCast(msb_index - 52);
    var mant53: u64 = @intCast(total_quantum >> drop);
    if (drop > 0) {
        const low_mask: u2304 = (@as(u2304, 1) << drop) - 1;
        const rem: u2304 = total_quantum & low_mask;
        const tie: u2304 = @as(u2304, 1) << (drop - 1);
        if (rem > tie or (rem == tie and (mant53 & 1) == 1)) {
            mant53 += 1;
            if (mant53 == (@as(u64, 1) << 53)) {
                mant53 >>= 1;
                drop += 1;
            }
        }
    }
    const out_exp: u64 = @as(u64, drop) + 1;
    if (out_exp >= 0x7ff) return error.InvalidCost;
    return @bitCast((out_exp << 52) | (mant53 & 0x000f_ffff_ffff_ffff));
}

fn specIsActive(spec: eg.MultiLaneSpec) bool {
    if (spec.max_sync_events != null or spec.bytes_per_byte != 0.0) return true;
    for (spec.inter_lane_latency) |row| {
        for (row) |x| if (x != 0.0) return true;
    }
    return false;
}

fn edgeDelay(spec: eg.MultiLaneSpec, src_lane: u8, dst_lane: u8, bytes: u64) f64 {
    if (src_lane == dst_lane) return 0.0;
    return spec.inter_lane_latency[src_lane][dst_lane] + spec.bytes_per_byte * @as(f64, @floatFromInt(bytes));
}

fn nodeDurOnLane(n: AuditNode, lane: u8) f64 {
    return if (n.lane_durs) |ds| ds[lane] else n.dur;
}

fn cleanRoomBetter(a: eg.HwScheduleMetrics, b: eg.HwScheduleMetrics) bool {
    if (a.makespan != b.makespan) return a.makespan < b.makespan;
    if (a.cost != b.cost) return a.cost < b.cost;
    if (a.peak_bytes != b.peak_bytes) return a.peak_bytes < b.peak_bytes;
    if (a.peak_regs != b.peak_regs) return a.peak_regs < b.peak_regs;
    if (a.peak_live_values != b.peak_live_values) return a.peak_live_values < b.peak_live_values;
    return a.sync_events < b.sync_events;
}

fn cleanRoomSuppresses(obj: eg.ParetoObjectives, a: eg.HwScheduleMetrics, b: eg.HwScheduleMetrics) bool {
    if (a.makespan > b.makespan or a.peak_bytes > b.peak_bytes) return false;
    if (obj == .makespan_scratch_regs and a.peak_regs > b.peak_regs) return false;
    const prim_eq = switch (obj) {
        .makespan_scratch => a.makespan == b.makespan and a.peak_bytes == b.peak_bytes,
        .makespan_scratch_regs => a.makespan == b.makespan and a.peak_bytes == b.peak_bytes and a.peak_regs == b.peak_regs,
    };
    if (!prim_eq) return true;
    return !cleanRoomBetter(b, a);
}

fn cleanRoomInsertFrontier(a: Allocator, list: *std.ArrayList(eg.HwScheduleMetrics), cand: eg.HwScheduleMetrics, obj: eg.ParetoObjectives) !void {
    for (list.items) |ex| {
        if (cleanRoomSuppresses(obj, ex, cand)) return;
    }
    var w: usize = 0;
    for (list.items) |ex| {
        if (!cleanRoomSuppresses(obj, cand, ex)) {
            list.items[w] = ex;
            w += 1;
        }
    }
    list.items.len = w;
    try list.append(a, cand);
}

const MaxV = 8;
const SimState = struct {
    st: [MaxV]u8 = @splat(0), // 0=unstarted, 1=running, 2=done
    lane: [MaxV]u8 = @splat(0),
    fin: [MaxV]f64 = @splat(0.0),
    live_out: [MaxV]bool = @splat(false),
    rem_consumers: [MaxV]u32 = @splat(0),
    cur_bytes: u64 = 0,
    cur_regs: u32 = 0,
    cur_vals: u32 = 0,
    peak_bytes: u64 = 0,
    peak_regs: u32 = 0,
    peak_vals: u32 = 0,
    sync_cnt: u32 = 0,
    done_cnt: usize = 0,
    now: f64 = 0.0,
};

const CleanRoomOracle = struct {
    alloc: Allocator,
    dag: *const eg.DagExpr(AuditNode),
    cfg: eg.MultiLaneParetoConfig,
    is_root: [MaxV]bool = @splat(false),
    uniq_deps: [MaxV][4]u32 = @splat(@splat(0)),
    uniq_len: [MaxV]usize = @splat(0),
    frontier: std.ArrayList(eg.HwScheduleMetrics) = .empty,

    fn isReady(self: *const @This(), s: SimState, u: usize) bool {
        if (s.st[u] != 0) return false;
        for (self.uniq_deps[u][0..self.uniq_len[u]]) |v| {
            if (s.st[v] != 2) return false;
        }
        return true;
    }

    fn readyTimeOnLane(self: *const @This(), s: SimState, u: usize, dst_lane: u8) f64 {
        var req: f64 = 0.0;
        if (specIsActive(self.cfg.transfers)) {
            for (self.uniq_deps[u][0..self.uniq_len[u]]) |v| {
                const d = edgeDelay(self.cfg.transfers, s.lane[v], dst_lane, self.dag.nodes.items[v].out_b);
                req = @max(req, s.fin[v] + d);
            }
        } else {
            for (self.uniq_deps[u][0..self.uniq_len[u]]) |v| {
                req = @max(req, s.fin[v]);
            }
        }
        return req;
    }

    fn completeNode(self: *const @This(), s: *SimState, u: usize) void {
        const nd = self.dag.nodes.items[u];
        s.st[u] = 2;
        s.done_cnt += 1;
        s.cur_bytes -= nd.scr_b;
        s.cur_regs -= nd.scr_r;
        for (self.uniq_deps[u][0..self.uniq_len[u]]) |v| {
            s.rem_consumers[v] -= 1;
            if (s.rem_consumers[v] == 0 and !self.is_root[v] and s.live_out[v]) {
                s.live_out[v] = false;
                s.cur_bytes -= self.dag.nodes.items[v].out_b;
                s.cur_regs -= self.dag.nodes.items[v].out_r;
                s.cur_vals -= 1;
            }
        }
        if (s.rem_consumers[u] == 0 and !self.is_root[u] and s.live_out[u]) {
            s.live_out[u] = false;
            s.cur_bytes -= nd.out_b;
            s.cur_regs -= nd.out_r;
            s.cur_vals -= 1;
        }
    }

    fn explore(self: *@This(), s: SimState) !void {
        const n = self.dag.nodes.items.len;
        if (s.done_cnt == n) {
            if (s.now > self.cfg.makespan_budget) return;
            var terms: [MaxV * 5]f64 = undefined;
            var tc: usize = 0;
            const act = specIsActive(self.cfg.transfers);
            for (0..n) |u| {
                terms[tc] = nodeDurOnLane(self.dag.nodes.items[u], s.lane[u]);
                tc += 1;
                if (act) {
                    for (self.uniq_deps[u][0..self.uniq_len[u]]) |v| {
                        terms[tc] = edgeDelay(self.cfg.transfers, s.lane[v], s.lane[u], self.dag.nodes.items[v].out_b);
                        tc += 1;
                    }
                }
            }
            const exact_cost = try cleanRoomExactF64Sum(terms[0..tc]);
            try cleanRoomInsertFrontier(self.alloc, &self.frontier, .{
                .makespan = s.now,
                .cost = exact_cost,
                .peak_bytes = s.peak_bytes,
                .peak_regs = s.peak_regs,
                .peak_live_values = s.peak_vals,
                .sync_events = s.sync_cnt,
            }, self.cfg.objectives);
            return;
        }

        // Branch 1: Launch any ready & arrived node on any free permitted lane at s.now.
        for (0..n) |u| {
            if (!self.isReady(s, u)) continue;
            const nd = self.dag.nodes.items[u];
            for (0..self.cfg.num_lanes) |l_usize| {
                const l: u8 = @intCast(l_usize);
                if ((nd.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l)))) == 0) continue;
                var busy = false;
                for (0..n) |w| {
                    if (s.st[w] == 1 and s.lane[w] == l) {
                        busy = true;
                        break;
                    }
                }
                if (busy) continue;
                if (self.readyTimeOnLane(s, u, l) > s.now) continue;

                var added_sync: u32 = 0;
                if (specIsActive(self.cfg.transfers)) {
                    for (self.uniq_deps[u][0..self.uniq_len[u]]) |v| {
                        if (s.lane[v] != l) added_sync += 1;
                    }
                }
                const next_sync = s.sync_cnt + added_sync;
                if (self.cfg.transfers.max_sync_events) |cap| {
                    if (next_sync > cap) continue;
                }

                const nb_128: u128 = @as(u128, s.cur_bytes) + nd.out_b + nd.scr_b;
                const nr_64: u64 = @as(u64, s.cur_regs) + nd.out_r + nd.scr_r;
                const nv: u32 = s.cur_vals + 1;
                if (nb_128 > self.cfg.memory_budget or nr_64 > self.cfg.register_budget or nv > self.cfg.max_live_values) continue;

                var nxt = s;
                nxt.sync_cnt = next_sync;
                nxt.cur_bytes = @intCast(nb_128);
                nxt.cur_regs = @intCast(nr_64);
                nxt.cur_vals = nv;
                nxt.peak_bytes = @max(nxt.peak_bytes, nxt.cur_bytes);
                nxt.peak_regs = @max(nxt.peak_regs, nxt.cur_regs);
                nxt.peak_vals = @max(nxt.peak_vals, nxt.cur_vals);
                nxt.st[u] = 1;
                nxt.live_out[u] = true;
                nxt.lane[u] = l;
                const dur = nodeDurOnLane(nd, l);
                nxt.fin[u] = nxt.now + dur;
                if (dur == 0.0) {
                    self.completeNode(&nxt, u);
                }
                try self.explore(nxt);
            }
        }

        // Branch 2: Advance clock to earliest running finish OR earliest future ready arrival.
        var earliest = std.math.inf(f64);
        for (0..n) |u| {
            if (s.st[u] == 1) {
                earliest = @min(earliest, s.fin[u]);
            } else if (self.isReady(s, u)) {
                const nd = self.dag.nodes.items[u];
                for (0..self.cfg.num_lanes) |l_usize| {
                    const l: u8 = @intCast(l_usize);
                    if ((nd.lane_mask & (@as(u8, 1) << @as(u3, @intCast(l)))) == 0) continue;
                    const arr = self.readyTimeOnLane(s, u, l);
                    if (arr > s.now) earliest = @min(earliest, arr);
                }
            }
        }
        if (std.math.isFinite(earliest) and earliest > s.now) {
            var nxt = s;
            nxt.now = earliest;
            for (0..n) |u| {
                if (nxt.st[u] == 1 and nxt.fin[u] == earliest) {
                    self.completeNode(&nxt, u);
                }
            }
            try self.explore(nxt);
        }
    }
};

fn runCleanRoomOracle(alloc: Allocator, dag: *const eg.DagExpr(AuditNode), cfg: eg.MultiLaneParetoConfig) ![]eg.HwScheduleMetrics {
    var ctx = CleanRoomOracle{ .alloc = alloc, .dag = dag, .cfg = cfg };
    errdefer ctx.frontier.deinit(alloc);
    for (dag.roots.items) |r| ctx.is_root[r.index()] = true;

    var init = SimState{};
    for (dag.nodes.items, 0..) |nd, u| {
        const raw = nd.children();
        var ulen: usize = 0;
        for (raw, 0..) |c, i| {
            if (std.mem.indexOfScalar(Id, raw[0..i], c) != null) continue;
            ctx.uniq_deps[u][ulen] = @intCast(c.index());
            ulen += 1;
            init.rem_consumers[c.index()] += 1;
        }
        ctx.uniq_len[u] = ulen;
    }
    try ctx.explore(init);
    std.mem.sort(eg.HwScheduleMetrics, ctx.frontier.items, {}, struct {
        fn lt(_: void, a: eg.HwScheduleMetrics, b: eg.HwScheduleMetrics) bool {
            return cleanRoomBetter(a, b);
        }
    }.lt);
    return ctx.frontier.toOwnedSlice(alloc);
}

fn makeDag(alloc: Allocator, nodes: []const AuditNode, roots: []const u32) !eg.DagExpr(AuditNode) {
    var d = eg.DagExpr(AuditNode){};
    errdefer d.deinit(alloc);
    try d.nodes.appendSlice(alloc, nodes);
    for (roots) |r| try d.roots.append(alloc, Id.fromIndex(r));
    return d;
}

test "G36 v2 audit 1A: uncapped transfer symmetry and event-only co-selection telemetry" {
    const a = t.allocator;
    const cf = AuditCF{};

    // DEFECT #1A: Uncapped active-transfer idle-lane symmetry prunes all optimal sync_events schedules!
    {
        var dag = try makeDag(a, &.{
            .{ .tag = 0, .dur = 5, .lane_mask = 3 },
            .{ .tag = 1, .dur = 3, .lane_mask = 4 },
            .{ .tag = 2, .dur = 2, .lane_mask = 3, .kids = .init(&.{Id.fromIndex(1)}) },
            .{ .tag = 3, .dur = 3, .lane_mask = 4, .kids = .init(&.{Id.fromIndex(1)}) },
            .{ .tag = 4, .dur = 7, .lane_mask = 3, .kids = .init(&.{Id.fromIndex(2)}) },
            .{ .tag = 5, .dur = 6, .lane_mask = 3, .kids = .init(&.{ Id.fromIndex(0), Id.fromIndex(3) }) },
        }, &.{ 4, 5 });
        defer dag.deinit(a);

        var cfg = eg.MultiLaneParetoConfig{
            .num_lanes = 3,
            .max_states = 0,
            .max_frontier_points = 0,
            .homogeneous_lane_groups = @splat(0),
            .enable_lane_symmetry = true,
        };
        cfg.transfers.inter_lane_latency[0][2] = 1;
        cfg.transfers.inter_lane_latency[1][2] = 1;
        cfg.transfers.inter_lane_latency[2][0] = 1;
        cfg.transfers.inter_lane_latency[2][1] = 1;

        const gold = try runCleanRoomOracle(a, &dag, cfg);
        defer a.free(gold);
        try t.expectEqual(@as(usize, 1), gold.len);
        try t.expectEqual(@as(u32, 2), gold[0].sync_events); // True optimal sync_events is 2!

        var r_sym = try eg.extractMultiLaneParetoOptimal(AuditNode, AuditCF, a, &dag, &cf, cfg);
        defer r_sym.deinit(a);
        // Solver falsely claims is_exact=true, search_complete=true while returning sync_events=4 != 2!
        try t.expect(r_sym.is_exact and r_sym.search_complete);
        try t.expectEqual(gold[0], r_sym.points[0].metrics);
    }

    // DEFECT #2: refineHybridHwMultiLanePareto metadata contradiction (switched_choice == true AND kept_incumbent == true AND improved == false!)
    {
        var g = eg.EGraph(AuditNode, eg.NoAnalysis).init(a);
        defer g.deinit();
        const leaf = try g.add(.{ .tag = 0, .dur = 2, .lane_mask = 1 }); // lane 0
        // Baseline choice: consumer forced onto lane 1 -> sync_events = 1 (with T[0][1] = 0, max_sync_events = 2)
        const cross = try g.add(.{ .tag = 1, .dur = 3, .lane_mask = 2, .kids = .init(&.{leaf}) });
        // Alternative choice: consumer on lane 0 -> sync_events = 0 (same makespan=5, cost=5, peak_bytes=0, peak_regs=0, peak_live=2!)
        const same = try g.add(.{ .tag = 2, .dur = 3, .lane_mask = 1, .kids = .init(&.{leaf}) });
        _ = try g.union_(cross, same);
        _ = try g.rebuild();

        var base_dag = try makeDag(a, &.{
            .{ .tag = 0, .dur = 2, .lane_mask = 1 },
            .{ .tag = 1, .dur = 3, .lane_mask = 2, .kids = .init(&.{Id.fromIndex(0)}) },
        }, &.{1});
        defer base_dag.deinit(a);
        const base_ops = try a.dupe(eg.HybridHwOp, &.{
            .{ .node_idx = 0, .stream = 0, .start_time = 0, .end_time = 2 },
            .{ .node_idx = 1, .stream = 1, .start_time = 2, .end_time = 5 },
        });
        defer a.free(base_ops);
        const bp = eg.HybridHwParetoPoint(AuditNode){
            .dag = base_dag,
            .schedule = base_ops,
            .cost = 5,
            .makespan = 5,
            .peak_bytes = 0,
        };

        const mc = eg.MultiLaneParetoConfig{
            .num_lanes = 2,
            .max_states = 0,
            .max_frontier_points = 0,
            .transfers = .{ .max_sync_events = 2 },
        };
        var co = try eg.refineHybridHwMultiLanePareto(AuditNode, eg.NoAnalysis, AuditCF, a, &g, &.{cross}, &bp, &cf, .{
            .scheduling = mc,
            .max_choice_classes = 0,
            .max_candidates = 0,
            .max_frontier_points = 0,
        });
        defer co.deinit(a);

        try t.expect(co.is_exact and co.search_complete);
        try t.expectEqual(@as(u32, 1), co.baseline_metrics.sync_events);
        try t.expectEqual(@as(u32, 0), co.best_metrics.sync_events);
        // Contradiction: switched_choice is TRUE (incumbent evicted by DAG B), yet kept_incumbent is ALSO TRUE and improved is FALSE!
        try t.expect(co.switched_choice);
        try t.expect(!co.kept_incumbent);
        try t.expect(co.improved and co.improved_over_g32);
    }
}

test "G36 v2 audit 1B: E-Graph selection preserves the optimal four-event DAG" {
    const a = t.allocator;
    const cf = AuditCF{};
    var g = eg.EGraph(AuditNode, eg.NoAnalysis).init(a);
    defer g.deinit();

    // Directed T: T[2][0] = T[2][1] = 1, T[0][2] = T[1][2] = 0, T[0][1] = T[1][0] = 0!
    // Check MultiLaneSpec.equivalent(1, 0, 3, 0):
    //   k=0: T[1][0]==T[0][0] (0==0), T[0][1]==T[0][0] (0==0)
    //   k=1: T[1][1]==T[0][1] (0==0), T[1][1]==T[1][0] (0==0)
    //   k=2: T[1][2]==T[0][2] (0==0), T[2][1]==T[2][0] (1==1) -> TRUE!
    // Put a 0-duration root gather node on lane 2 (`lane_mask = 4`, delay from {0,1} to 2 is T[0][2]=T[1][2]=0!):
    //   Both children of root (on {0,1}) cross to lane 2 (+2 sync events in BOTH DAGs!).
    const n1 = try g.add(.{ .tag = 1, .dur = 3, .lane_mask = 4 });
    const n3 = try g.add(.{ .tag = 3, .dur = 3, .lane_mask = 4, .kids = .init(&.{n1}) });

    // DAG A (symmetric {0,1} masks):
    //   True best sync_events = 2 (1->a2, 3->a5) + 2 (a4->root, a5->root) = 4!
    //   With default symmetry bug = 4 + 2 = 6!
    const a0 = try g.add(.{ .tag = 10, .dur = 5, .lane_mask = 3 });
    const a2 = try g.add(.{ .tag = 12, .dur = 2, .lane_mask = 3, .kids = .init(&.{n1}) });
    const a4 = try g.add(.{ .tag = 14, .dur = 7, .lane_mask = 3, .kids = .init(&.{a2}) });
    const a5 = try g.add(.{ .tag = 15, .dur = 6, .lane_mask = 3, .kids = .init(&.{ a0, n3 }) });
    const root_a = try g.add(.{ .tag = 90, .dur = 0, .lane_mask = 4, .kids = .init(&.{ a4, a5 }) });

    // DAG B (pinned masks with 1 extra cross-lane edge b2(lane 1) -> b4(lane 0), while b0(lane 0) -> b5(lane 1)Wait:
    //   b0: lane 0, b2: lane 1 (+1 from n1), b4: lane 0 (+1 from b2!), b5: lane 1 (+1 from b0, +1 from n3)? That's 4+2=6.
    //   To get EXACTLY 5 sync_events (4 < 5 < 6!):
    //   b0: lane 1 (`mask=2`, runs [0,5] on lane 1!),
    //   b2: lane 0 (`mask=1`, arrives at 4 on lane 0 while b0 runs [0,5] on lane 1! +1 from n1),
    //   b4: lane 1 (`mask=2`, starts at 6 on lane 1! +1 from b2 on lane 0!),
    //   b5: lane 0 (`mask=1`, starts at 7 on lane 0! +1 from b0 on lane 1, +1 from n3? Wait: 1+1+1+1 = 4, +2 = 6.
    //   Wait: keep b5 on SAME lane as b0!
    //   b0: lane 0 [0,5], b2: lane 1 [4,6] (+1 from n1),
    //   Wait: at t=6, b4 wants [6,13] and b5 wants [7,13] — they MUST be on DIFFERENT lanes!
    //   How to get 1 cross-lane edge instead of 0 or 2? Have b5 NOT depend on b0, or add a 0-dur pass-through? No, different node count changes peak_live_values!
    //   Wait: root_b on lane 0 (`mask=1`) instead of lane 2!
    //   Check root_b on lane 0 (`mask=1`):
    //     b0: lane 0 [0,5]
    //     b2: lane 1 [4,6] (+1 from n1)
    //     b4: lane 0 [6,13] (+1 from b2! -> finishes on lane 0, so b4 -> root_b(lane 0) is +0!!)
    //     b5: lane 1 [7,13] (+1 from b0, +1 from n3 -> finishes on lane 1, so b5 -> root_b(lane 0) is +1!!)
    //     TOTAL sync_events of DAG B = 1 + 1 + 2 + 1 = **5**!!
    //   Whereas in DAG A with root_a on lane 2 (`mask=4`):
    //     True best of DAG A = 2 + 2 = **4**!!
    //     Buggy sym of DAG A = 4 + 2 = **6**!!
    //   AND both DAG A and DAG B have 7 nodes, identical makespan=13, identical cost=28, identical peak_bytes=0, peak_regs=0, peak_live_values=5!!)
    const b0 = try g.add(.{ .tag = 20, .dur = 5, .lane_mask = 1 });
    const b2 = try g.add(.{ .tag = 22, .dur = 2, .lane_mask = 2, .kids = .init(&.{n1}) });
    const b4 = try g.add(.{ .tag = 24, .dur = 7, .lane_mask = 1, .kids = .init(&.{b2}) });
    const b5 = try g.add(.{ .tag = 25, .dur = 6, .lane_mask = 2, .kids = .init(&.{ b0, n3 }) });
    const root_b = try g.add(.{ .tag = 91, .dur = 0, .lane_mask = 1, .kids = .init(&.{ b4, b5 }) });

    _ = try g.union_(root_a, root_b);
    _ = try g.rebuild();

    // Baseline = DAG B (pinned, sync_events = 5):
    var base_dag = try makeDag(a, &.{
        .{ .tag = 1, .dur = 3, .lane_mask = 4 },
        .{ .tag = 3, .dur = 3, .lane_mask = 4, .kids = .init(&.{Id.fromIndex(0)}) },
        .{ .tag = 20, .dur = 5, .lane_mask = 1 },
        .{ .tag = 22, .dur = 2, .lane_mask = 2, .kids = .init(&.{Id.fromIndex(0)}) },
        .{ .tag = 24, .dur = 7, .lane_mask = 1, .kids = .init(&.{Id.fromIndex(3)}) },
        .{ .tag = 25, .dur = 6, .lane_mask = 2, .kids = .init(&.{ Id.fromIndex(2), Id.fromIndex(1) }) },
        .{ .tag = 91, .dur = 0, .lane_mask = 1, .kids = .init(&.{ Id.fromIndex(4), Id.fromIndex(5) }) },
    }, &.{6});
    defer base_dag.deinit(a);
    const base_ops = try a.dupe(eg.HybridHwOp, &.{
        .{ .node_idx = 0, .stream = 2, .start_time = 0, .end_time = 3 },
        .{ .node_idx = 2, .stream = 0, .start_time = 0, .end_time = 5 },
        .{ .node_idx = 1, .stream = 2, .start_time = 3, .end_time = 6 },
        .{ .node_idx = 3, .stream = 1, .start_time = 4, .end_time = 6 },
        .{ .node_idx = 4, .stream = 0, .start_time = 6, .end_time = 13 },
        .{ .node_idx = 5, .stream = 1, .start_time = 7, .end_time = 13 },
        .{ .node_idx = 6, .stream = 0, .start_time = 13, .end_time = 13 },
    });
    defer a.free(base_ops);
    const bp = eg.HybridHwParetoPoint(AuditNode){ .dag = base_dag, .schedule = base_ops, .cost = 28, .makespan = 13, .peak_bytes = 0 };

    var mc = eg.MultiLaneParetoConfig{
        .num_lanes = 3,
        .max_states = 0,
        .max_frontier_points = 0,
        .homogeneous_lane_groups = @splat(0),
        .enable_lane_symmetry = true,
    };
    mc.transfers.inter_lane_latency[2][0] = 1;
    mc.transfers.inter_lane_latency[2][1] = 1;

    var res_sym = try eg.refineHybridHwMultiLanePareto(AuditNode, eg.NoAnalysis, AuditCF, a, &g, &.{root_a}, &bp, &cf, .{
        .scheduling = mc,
        .max_choice_classes = 0,
        .max_candidates = 0,
        .max_frontier_points = 0,
    });
    defer res_sym.deinit(a);

    mc.enable_lane_symmetry = false;
    var res_nosym = try eg.refineHybridHwMultiLanePareto(AuditNode, eg.NoAnalysis, AuditCF, a, &g, &.{root_a}, &bp, &cf, .{
        .scheduling = mc,
        .max_choice_classes = 0,
        .max_candidates = 0,
        .max_frontier_points = 0,
    });
    defer res_nosym.deinit(a);

    // True co-selection optimum (symmetry disabled) picks DAG A (tag 90) with sync_events = 4!
    try t.expect(res_nosym.is_exact and res_nosym.search_complete);
    try t.expectEqual(@as(u32, 4), res_nosym.best_metrics.sync_events);
    try t.expectEqual(@as(u32, 90), res_nosym.points[0].point.dag.nodes.items[res_nosym.points[0].point.dag.roots.items[0].index()].tag);

    // Default co-selection (symmetry enabled) claims is_exact=true, search_complete=true, yet picks WRONG DAG B (tag 91) with sync_events = 5!
    try t.expect(res_sym.is_exact and res_sym.search_complete);
    try t.expectEqual(res_nosym.best_metrics, res_sym.best_metrics);
    try t.expectEqual(@as(u32, 90), res_sym.points[0].point.dag.nodes.items[res_sym.points[0].point.dag.roots.items[0].index()].tag);
}

var cycle_make_counter: usize = 0;
const KBNode = struct {
    op: kb.Op,
    val: u64 = 0,
    kids: eg.language.SmallIds(3) = .{},
    pub fn children(self: *const @This()) []const Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.kids.sliceMut();
    }
};
const KBAdapter = struct {
    pub fn op(n: *const KBNode) kb.Op {
        cycle_make_counter += 1;
        return n.op;
    }
    pub fn constantValue(n: *const KBNode) u64 {
        return n.val;
    }
};
const KBAnalysis = kb.KnownBitsAnalysis(KBNode, KBAdapter);

test "G36 v2 audit 2A/2B/4: huge cyclic constants terminate and join/arity facts stay sound" {
    const a = t.allocator;
    const D = kb.KnownBitsRange64;

    // DEFECT #3A: Satisfiable 5-node cyclic e-class `x == umin(x + 1, C)` causes `2*C + 7` rebuild waves
    // (enumerating 0, 1, 2, ..., C one-by-one; hangs for O(2^64) steps when C = MAX_U64 - 1!).
    for ([_]u64{ 50, 500, 5000, std.math.maxInt(u64) - 1 }) |cap_c| {
        cycle_make_counter = 0;
        const started = cycleNanos();
        var g = eg.EGraph(KBNode, KBAnalysis).init(a);
        defer g.deinit();
        try g.beginEpochTracking();
        const x = try g.add(.{ .op = .unknown });
        const one = try g.add(.{ .op = .constant, .val = 1 });
        const cap = try g.add(.{ .op = .constant, .val = cap_c });
        const xp1 = try g.add(.{ .op = .add, .kids = .init(&.{ x, one }) });
        const clp = try g.add(.{ .op = .umin, .kids = .init(&.{ xp1, cap }) });
        _ = try g.union_(x, clp);
        _ = try g.rebuild();
        try t.expect(cycle_make_counter < 200);
        try t.expect(g.modified_log.items.len < 200);
        std.debug.print("G36 v2 cyclic min cap={x} make_calls={d} time_us={d} log={d}\n", .{ cap_c, cycle_make_counter, (cycleNanos() - started) / 1000, g.modified_log.items.len });
        try t.expect(g.classData(x).contains(cap_c));
    }

    // DEFECT #3B: Contradictory 5-node cyclic e-class `x = y & C; union(x, x + 1)` ALSO takes `C + 6` waves
    // to discover `is_bottom = true` (hangs for 2^63 steps when C = 0x7FFFFFFFFFFFFFFF)!
    for ([_]u64{ 63, 511, 0x7fff_ffff_ffff_ffff }) |mask_c| {
        cycle_make_counter = 0;
        const started = cycleNanos();
        var g = eg.EGraph(KBNode, KBAnalysis).init(a);
        defer g.deinit();
        try g.beginEpochTracking();
        const y = try g.add(.{ .op = .unknown });
        const m = try g.add(.{ .op = .constant, .val = mask_c });
        const one = try g.add(.{ .op = .constant, .val = 1 });
        const x = try g.add(.{ .op = .bit_and, .kids = .init(&.{ y, m }) });
        const xp1 = try g.add(.{ .op = .add, .kids = .init(&.{ x, one }) });
        _ = try g.union_(x, xp1);
        _ = try g.rebuild();
        try t.expect(cycle_make_counter < 200);
        try t.expect(g.modified_log.items.len < 200);
        std.debug.print("G36 v2 cyclic mask={x} make_calls={d} time_us={d} log={d} bottom={}\n", .{ mask_c, cycle_make_counter, (cycleNanos() - started) / 1000, g.modified_log.items.len, g.classData(x).is_bottom });
    }

    // DEFECT #4A: `KnownBitsRange64.bottom.join(unreduced)` skips `.reduce()`, violating bottom identity
    // and allowing contradictory unreduced facts to pass guards after `bottom.join(...)`!
    {
        var unred = D{};
        unred.bits = .{ .zeros = 1, .ones = 1 }; // contradictory!
        try t.expect(unred.join(unred).is_bottom);
        const via_bottom = D.bottom.join(unred);
        try t.expect(via_bottom.is_bottom);
        try t.expectEqual(via_bottom, unred.join(D.bottom));
        try t.expect(!via_bottom.knownNonZero());
    }

    // DEFECT #4B: `KnownBitsRange64.transfer(.constant, a, D.bottom, D.top)` returns `bottom` instead of `a`!
    {
        const forty_two = D.constant(42);
        const tr = D.transfer(.constant, forty_two, D.bottom, D.top);
        try t.expectEqual(forty_two, tr);
        try t.expectEqual(forty_two, D.transfer(.constant, forty_two, D.bottom, D.bottom));
        try t.expectEqual(D.constant(~@as(u64, 42)), D.transfer(.bit_not, forty_two, D.bottom, D.bottom));
    }

    // DEFECT #4C: `KnownBitsAnalysis.make` returns poisoning `Data.bottom` (instead of conservative `Data.top`)
    // when an operator node has unexpected arity (e.g., 3-input `.add`)!
    {
        var g = eg.EGraph(KBNode, KBAnalysis).init(a);
        defer g.deinit();
        const c1 = try g.add(.{ .op = .constant, .val = 1 });
        const c2 = try g.add(.{ .op = .constant, .val = 2 });
        const c3 = try g.add(.{ .op = .constant, .val = 3 });
        const ternary_add = try g.add(.{ .op = .add, .kids = .init(&.{ c1, c2, c3 }) });
        const valid_six = try g.add(.{ .op = .constant, .val = 6 });
        _ = try g.union_(ternary_add, valid_six);
        _ = try g.rebuild();
        // Valid constant 6 was annihilated to bottom by arity mismatch!
        try t.expectEqual(@as(u64, 6), g.classData(valid_six).constantValue().?);
    }
}

fn cycleNanos() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}
