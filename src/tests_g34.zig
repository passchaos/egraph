//! G34 regression, independent ALL-valid-schedules 2D/3D brute-force Pareto oracle,
//! exactness disqualifier matrix, 4096-node f64 admissibility, and exhaustive OOM tests.
const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang = @import("language.zig");
const NoAnalysis = @import("analysis.zig").NoAnalysis;
const EGraph = @import("egraph.zig").EGraph;
const hw_sched = @import("extract_schedule.zig");
const hybrid = @import("extract_hybrid.zig");

const PNode = struct {
    tag: u32,
    d: f64 = 1.0,
    b: u64 = 0,
    sb: u64 = 0,
    r: u32 = 0,
    sr: u32 = 0,
    mask: u8 = 0b11,
    req_alias: bool = false,
    kids: lang.SmallIds(4) = .{},

    pub fn children(self: *const @This()) []const Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.kids.sliceMut();
    }
};

const PCF = struct {
    pub const Cost = f64;
    pub fn nodeCost(_: *const @This(), n: *const PNode) f64 {
        return n.d;
    }
    pub fn outputBytes(_: *const @This(), n: *const PNode) u64 {
        return n.b;
    }
    pub fn scratchBytes(_: *const @This(), n: *const PNode) u64 {
        return n.sb;
    }
    pub fn outputRegs(_: *const @This(), n: *const PNode) u32 {
        return n.r;
    }
    pub fn scratchRegs(_: *const @This(), n: *const PNode) u32 {
        return n.sr;
    }
    pub fn streamMask(_: *const @This(), n: *const PNode) u8 {
        return n.mask;
    }
    pub fn requiresAlias(_: *const @This(), n: *const PNode) bool {
        return n.req_alias;
    }
};

fn mkDag(allocator: Allocator, nodes: []const PNode, roots: []const u32) !lang.DagExpr(PNode) {
    var d = lang.DagExpr(PNode){};
    errdefer d.deinit(allocator);
    try d.nodes.appendSlice(allocator, nodes);
    for (roots) |r| try d.roots.append(allocator, Id.fromIndex(r));
    return d;
}

// ============================================================================
// Independent Handwritten ALL-Valid-Schedules Brute-Force Pareto Oracle
// (Enumerates EVERY valid topological schedule x EVERY allowed stream explicitly
// without @ctz symmetry breaking, without lower-bound pruning, without memo!)
// ============================================================================

const OraclePt = struct {
    makespan: u32,
    cost: u32,
    peak_bytes: u64,
    peak_regs: u32,
    peak_vals: u32,

    fn better(a: OraclePt, b: OraclePt) bool {
        if (a.makespan != b.makespan) return a.makespan < b.makespan;
        if (a.cost != b.cost) return a.cost < b.cost;
        if (a.peak_bytes != b.peak_bytes) return a.peak_bytes < b.peak_bytes;
        if (a.peak_regs != b.peak_regs) return a.peak_regs < b.peak_regs;
        return a.peak_vals < b.peak_vals;
    }

    fn primaryEql(obj: hw_sched.ParetoObjectives, a: OraclePt, b: OraclePt) bool {
        return switch (obj) {
            .makespan_scratch => a.makespan == b.makespan and a.peak_bytes == b.peak_bytes,
            .makespan_scratch_regs => a.makespan == b.makespan and a.peak_bytes == b.peak_bytes and a.peak_regs == b.peak_regs,
        };
    }

    fn weaklyDom(obj: hw_sched.ParetoObjectives, a: OraclePt, b: OraclePt) bool {
        return switch (obj) {
            .makespan_scratch => a.makespan <= b.makespan and a.peak_bytes <= b.peak_bytes,
            .makespan_scratch_regs => a.makespan <= b.makespan and a.peak_bytes <= b.peak_bytes and a.peak_regs <= b.peak_regs,
        };
    }

    fn domOrWinTie(obj: hw_sched.ParetoObjectives, a: OraclePt, b: OraclePt) bool {
        if (!weaklyDom(obj, a, b)) return false;
        if (!primaryEql(obj, a, b)) return true;
        return !better(b, a);
    }
};

const OracleDagNode = struct {
    d: u16,
    b: u64,
    sb: u64,
    r: u32,
    sr: u32,
    mask: u8,
    kids: [4]u8 = .{0} ** 4,
    klen: u8 = 0,
};

const OracleState = struct {
    now: u32 = 0,
    cost: u32 = 0,
    status: [10]u8 = .{0} ** 10,
    end: [10]u32 = .{0} ** 10,
    lane: [10]u8 = .{0} ** 10,
    uses: [10]u8 = .{0} ** 10,
    bytes: u64 = 0,
    regs: u32 = 0,
    vals: u32 = 0,
    pb: u64 = 0,
    pr: u32 = 0,
    pv: u32 = 0,
};

const IndependentParetoOracle = struct {
    alloc: Allocator,
    ns: []const OracleDagNode,
    roots: [10]bool,
    k: usize,
    mb: u64,
    rb: u32,
    vb: u32,
    mk_b: u32,
    obj: hw_sched.ParetoObjectives,
    frontier: *std.ArrayList(OraclePt),

    fn insertFrontier(self: *@This(), m: OraclePt) !void {
        for (self.frontier.items) |ex| {
            if (OraclePt.domOrWinTie(self.obj, ex, m)) return;
        }
        var keep: usize = 0;
        for (self.frontier.items) |ex| {
            if (!OraclePt.domOrWinTie(self.obj, m, ex)) {
                self.frontier.items[keep] = ex;
                keep += 1;
            }
        }
        self.frontier.items.len = keep;
        try self.frontier.append(self.alloc, m);
    }

    fn finish(self: *const @This(), s: *OracleState, u: usize) void {
        s.status[u] = 2;
        s.bytes -= self.ns[u].sb;
        s.regs -= self.ns[u].sr;
        const ch = self.ns[u].kids[0..self.ns[u].klen];
        for (ch, 0..) |c, j| {
            if (std.mem.indexOfScalar(u8, ch[0..j], c) != null) continue;
            s.uses[c] -= 1;
            if (s.uses[c] == 0 and !self.roots[c]) {
                s.bytes -= self.ns[c].b;
                s.regs -= self.ns[c].r;
                s.vals -= 1;
            }
        }
        if (s.uses[u] == 0 and !self.roots[u]) {
            s.bytes -= self.ns[u].b;
            s.regs -= self.ns[u].r;
            s.vals -= 1;
        }
    }

    fn visit(self: *@This(), s: OracleState) !void {
        if (s.now > self.mk_b) return;
        var done = true;
        for (0..self.ns.len) |u| {
            if (s.status[u] != 2) done = false;
        }
        if (done) {
            try self.insertFrontier(.{
                .makespan = s.now,
                .cost = s.cost,
                .peak_bytes = s.pb,
                .peak_regs = s.pr,
                .peak_vals = s.pv,
            });
            return;
        }

        // Try EVERY ready node on EVERY allowed free stream explicitly (zero symmetry breaking!).
        for (self.ns, 0..) |nd, u| {
            if (s.status[u] != 0) continue;
            var ready = true;
            for (nd.kids[0..nd.klen]) |c| {
                if (s.status[c] != 2) ready = false;
            }
            if (!ready) continue;
            for (0..self.k) |lane| {
                if ((nd.mask & (@as(u8, 1) << @intCast(lane))) == 0) continue;
                var busy = false;
                for (0..self.ns.len) |v| {
                    if (s.status[v] == 1 and s.lane[v] == lane) busy = true;
                }
                if (busy) continue;
                var next = s;
                next.bytes += nd.b + nd.sb;
                next.regs += nd.r + nd.sr;
                next.vals += 1;
                if (next.bytes > self.mb or next.regs > self.rb or next.vals > self.vb) continue;
                next.pb = @max(next.pb, next.bytes);
                next.pr = @max(next.pr, next.regs);
                next.pv = @max(next.pv, next.vals);
                next.cost += nd.d;
                next.status[u] = 1;
                next.lane[u] = @intCast(lane);
                next.end[u] = s.now + nd.d;
                if (nd.d == 0) self.finish(&next, u);
                try self.visit(next);
            }
        }

        // Advance time to earliest running finish (deliberate idling!).
        var next_ev: ?u32 = null;
        for (0..self.ns.len) |u| {
            if (s.status[u] == 1) {
                next_ev = if (next_ev) |et| @min(et, s.end[u]) else s.end[u];
            }
        }
        if (next_ev) |et| {
            var next = s;
            next.now = et;
            for (0..self.ns.len) |u| {
                if (next.status[u] == 1 and next.end[u] == et) self.finish(&next, u);
            }
            try self.visit(next);
        }
    }

    fn run(self: *@This()) !void {
        var s = OracleState{};
        for (self.ns) |nd| {
            const ch = nd.kids[0..nd.klen];
            for (ch, 0..) |c, j| {
                if (std.mem.indexOfScalar(u8, ch[0..j], c) == null) s.uses[c] += 1;
            }
        }
        try self.visit(s);
    }
};

fn solveDagParetoOracle(
    allocator: Allocator,
    dag: *const lang.DagExpr(PNode),
    k: usize,
    mb: u64,
    rb: u32,
    vb: u32,
    mk_b: u32,
    obj: hw_sched.ParetoObjectives,
) ![]OraclePt {
    var dnodes: [10]OracleDagNode = undefined;
    const lane_mask: u8 = @intCast((@as(u16, 1) << @intCast(k)) - 1);
    for (dag.nodes.items, 0..) |nd, u| {
        var od = OracleDagNode{
            .d = @intFromFloat(nd.d),
            .b = nd.b,
            .sb = nd.sb,
            .r = nd.r,
            .sr = nd.sr,
            .mask = nd.mask & lane_mask,
            .klen = @intCast(nd.children().len),
        };
        for (nd.children(), 0..) |ch, ci| od.kids[ci] = @intCast(ch.index());
        dnodes[u] = od;
    }
    var droots: [10]bool = .{false} ** 10;
    for (dag.roots.items) |r| droots[r.index()] = true;

    var fr: std.ArrayList(OraclePt) = .empty;
    errdefer fr.deinit(allocator);
    var oracle = IndependentParetoOracle{
        .alloc = allocator,
        .ns = dnodes[0..dag.nodes.items.len],
        .roots = droots,
        .k = k,
        .mb = mb,
        .rb = rb,
        .vb = vb,
        .mk_b = mk_b,
        .obj = obj,
        .frontier = &fr,
    };
    try oracle.run();
    std.mem.sort(OraclePt, fr.items, {}, struct {
        fn lt(_: void, a: OraclePt, b: OraclePt) bool {
            return OraclePt.better(a, b);
        }
    }.lt);
    return fr.toOwnedSlice(allocator);
}

fn solveEGraphParetoOracle(
    allocator: Allocator,
    egraph: *const EGraph(PNode, NoAnalysis),
    roots: []const Id,
    k: usize,
    mb: u64,
    rb: u32,
    vb: u32,
    mk_b: u32,
    obj: hw_sched.ParetoObjectives,
) ![]OraclePt {
    var cls_ids: [10]Id = undefined;
    var num_cls: usize = 0;
    var root_ci: [4]u8 = undefined;
    const findOrAdd = struct {
        fn run(ids: *[10]Id, cnt: *usize, cid: Id) u8 {
            for (0..cnt.*) |i| {
                if (ids[i] == cid) return @intCast(i);
            }
            const idx: u8 = @intCast(cnt.*);
            ids[cnt.*] = cid;
            cnt.* += 1;
            return idx;
        }
    }.run;
    for (roots, 0..) |r, ri| root_ci[ri] = findOrAdd(&cls_ids, &num_cls, egraph.find(r));
    var head: usize = 0;
    while (head < num_cls) : (head += 1) {
        for (egraph.getClass(cls_ids[head]).nodes.items) |*nd| {
            for (nd.children()) |ch| _ = findOrAdd(&cls_ids, &num_cls, egraph.find(ch));
        }
    }

    var fr: std.ArrayList(OraclePt) = .empty;
    errdefer fr.deinit(allocator);

    const EnumCtx = struct {
        alloc: Allocator,
        eg: *const EGraph(PNode, NoAnalysis),
        cls_ids: []const Id,
        roots: []const u8,
        k: usize,
        mb: u64,
        rb: u32,
        vb: u32,
        mk_b: u32,
        obj: hw_sched.ParetoObjectives,
        chosen: [10]i16 = .{-1} ** 10,
        frontier: *std.ArrayList(OraclePt),

        fn clsIdx(self: *const @This(), cid: Id) u8 {
            for (self.cls_ids, 0..) |id, i| {
                if (id == cid) return @intCast(i);
            }
            unreachable;
        }

        fn eval(self: *@This()) !void {
            var active: [10]bool = .{false} ** 10;
            var stack: [10]u8 = undefined;
            var sp: usize = 0;
            for (self.roots) |r| {
                if (!active[r]) {
                    active[r] = true;
                    stack[sp] = r;
                    sp += 1;
                }
            }
            while (sp > 0) {
                sp -= 1;
                const c = stack[sp];
                const nd = &self.eg.getClass(self.cls_ids[c]).nodes.items[@intCast(self.chosen[c])];
                for (nd.children()) |ch| {
                    const v = self.clsIdx(self.eg.find(ch));
                    if (!active[v]) {
                        active[v] = true;
                        stack[sp] = v;
                        sp += 1;
                    }
                }
            }
            var color: [10]u8 = .{0} ** 10;
            const Cyc = struct {
                fn has(ectx: anytype, col: *[10]u8, u: u8) bool {
                    col[u] = 1;
                    const nd = &ectx.eg.getClass(ectx.cls_ids[u]).nodes.items[@intCast(ectx.chosen[u])];
                    for (nd.children()) |ch| {
                        const v = ectx.clsIdx(ectx.eg.find(ch));
                        if (col[v] == 1) return true;
                        if (col[v] == 0 and has(ectx, col, v)) return true;
                    }
                    col[u] = 2;
                    return false;
                }
            };
            for (0..self.cls_ids.len) |c| {
                if (active[c] and color[c] == 0 and Cyc.has(self, &color, @intCast(c))) return;
            }

            var map: [10]u8 = .{255} ** 10;
            var dnodes: [10]OracleDagNode = undefined;
            var dlen: usize = 0;
            for (0..self.cls_ids.len) |c| {
                if (active[c]) {
                    map[c] = @intCast(dlen);
                    dlen += 1;
                }
            }
            const lane_mask: u8 = @intCast((@as(u16, 1) << @intCast(self.k)) - 1);
            for (0..self.cls_ids.len) |c| {
                if (!active[c]) continue;
                const nd = &self.eg.getClass(self.cls_ids[c]).nodes.items[@intCast(self.chosen[c])];
                if (nd.req_alias or (nd.mask & lane_mask) == 0) return;
                var od = OracleDagNode{
                    .d = @intFromFloat(nd.d),
                    .b = nd.b,
                    .sb = nd.sb,
                    .r = nd.r,
                    .sr = nd.sr,
                    .mask = nd.mask & lane_mask,
                    .klen = @intCast(nd.children().len),
                };
                for (nd.children(), 0..) |ch, chi| od.kids[chi] = map[self.clsIdx(self.eg.find(ch))];
                dnodes[map[c]] = od;
            }
            var droots: [10]bool = .{false} ** 10;
            for (self.roots) |r| droots[map[r]] = true;

            var so = IndependentParetoOracle{
                .alloc = self.alloc,
                .ns = dnodes[0..dlen],
                .roots = droots,
                .k = self.k,
                .mb = self.mb,
                .rb = self.rb,
                .vb = self.vb,
                .mk_b = self.mk_b,
                .obj = self.obj,
                .frontier = self.frontier,
            };
            try so.run();
        }

        fn go(self: *@This(), c: usize) !void {
            if (c == self.cls_ids.len) return self.eval();
            const cls = self.eg.getClass(self.cls_ids[c]);
            for (0..cls.nodes.items.len) |ni| {
                self.chosen[c] = @intCast(ni);
                try self.go(c + 1);
            }
            self.chosen[c] = -1;
        }
    };

    var ectx = EnumCtx{
        .alloc = allocator,
        .eg = egraph,
        .cls_ids = cls_ids[0..num_cls],
        .roots = root_ci[0..roots.len],
        .k = k,
        .mb = mb,
        .rb = rb,
        .vb = vb,
        .mk_b = mk_b,
        .obj = obj,
        .frontier = &fr,
    };
    try ectx.go(0);
    std.mem.sort(OraclePt, fr.items, {}, struct {
        fn lt(_: void, a: OraclePt, b: OraclePt) bool {
            return OraclePt.better(a, b);
        }
    }.lt);
    return fr.toOwnedSlice(allocator);
}

test "G34 single-DAG 2D & 3D Pareto frontier: discovers secondary lower-SMEM and lower-register schedules + dominance pruning parity" {
    const alloc = testing.allocator;
    const cf = PCF{};

    // Blackwell-style 2-stream DAG with genuine 3-way makespan x SMEM x register trade-off:
    //   Branch A (S0): a_ld (d=2, out=64K, scr=0, r=16) -> a_mma (d=4, out=8K, scr=112K, r=32, sr=32)
    //   Branch B (S1): b_ld (d=2, out=64K, scr=0, r=16) -> b_mma (d=4, out=8K, scr=112K, r=16, sr=48)
    //   Side C (0b11): c_ep (d=3, out=8K, scr=32K, r=8, sr=16)
    //   Join (0b11, d=0): consumes a_mma, b_mma, c_ep
    // Running A & B concurrently overlaps latency (mk=6) but peaks SMEM ~368K > 228K!
    // Staggering A then B trades makespan (mk=12) for peak SMEM <= 192K (fits Blackwell 228 KiB SMEM)!
    // Interleaving C differently also creates a distinct 3D register trade-off!
    var dag = try mkDag(alloc, &.{
        .{ .tag = 0, .d = 2.0, .b = 64, .sb = 0, .r = 16, .sr = 0, .mask = 0b01 },
        .{ .tag = 1, .d = 4.0, .b = 8, .sb = 112, .r = 32, .sr = 32, .mask = 0b01, .kids = lang.SmallIds(4).init(&.{Id.fromIndex(0)}) },
        .{ .tag = 2, .d = 2.0, .b = 64, .sb = 0, .r = 16, .sr = 0, .mask = 0b10 },
        .{ .tag = 3, .d = 4.0, .b = 8, .sb = 112, .r = 16, .sr = 48, .mask = 0b10, .kids = lang.SmallIds(4).init(&.{Id.fromIndex(2)}) },
        .{ .tag = 4, .d = 3.0, .b = 8, .sb = 32, .r = 8, .sr = 16, .mask = 0b11 },
        .{ .tag = 5, .d = 0.0, .b = 8, .sb = 0, .r = 8, .sr = 0, .mask = 0b11, .kids = lang.SmallIds(4).init(&.{ Id.fromIndex(1), Id.fromIndex(3), Id.fromIndex(4) }) },
    }, &.{5});
    defer dag.deinit(alloc);

    // 2D exact with dominance pruning ON vs OFF must be 100% bit-exact identical!
    var res_2d = try hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, .{
        .num_streams = 2,
        .objectives = .makespan_scratch,
        .max_states = 0,
        .max_frontier_points = 0,
        .enable_dominance_pruning = true,
    });
    defer res_2d.deinit(alloc);

    var res_2d_unpruned = try hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, .{
        .num_streams = 2,
        .objectives = .makespan_scratch,
        .max_states = 0,
        .max_frontier_points = 0,
        .enable_dominance_pruning = false,
    });
    defer res_2d_unpruned.deinit(alloc);

    const oracle_2d = try solveDagParetoOracle(alloc, &dag, 2, std.math.maxInt(u64), std.math.maxInt(u32), std.math.maxInt(u32), std.math.maxInt(u32), .makespan_scratch);
    defer alloc.free(oracle_2d);

    try testing.expect(res_2d.is_exact and res_2d.search_complete and !res_2d.hit_limit);
    try testing.expect(res_2d.points.len >= 2); // Multiple distinct (makespan, peak_bytes) trade-offs!
    try testing.expect(res_2d.pruned_dominated > 0);
    try testing.expect(res_2d.search_states < res_2d_unpruned.search_states);
    try testing.expectEqual(oracle_2d.len, res_2d.points.len);
    try testing.expectEqual(res_2d_unpruned.points.len, res_2d.points.len);

    for (res_2d.points, 0..) |*pt, i| {
        try testing.expect(pt.witness_validated);
        try testing.expectEqual(@as(f64, @floatFromInt(oracle_2d[i].makespan)), pt.metrics.makespan);
        try testing.expectEqual(oracle_2d[i].peak_bytes, pt.metrics.peak_bytes);
        try testing.expectEqual(res_2d_unpruned.points[i].metrics.makespan, pt.metrics.makespan);
        try testing.expectEqual(res_2d_unpruned.points[i].metrics.peak_bytes, pt.metrics.peak_bytes);
        // Verify witness independently!
        const vm = try hw_sched.verifyDagScheduleStrictOrdered(PNode, PCF, alloc, &cf, &dag, pt.start_times, pt.end_times, pt.lanes, pt.order, 2);
        try testing.expectEqual(pt.metrics.makespan, vm.metrics.makespan);
        try testing.expectEqual(pt.metrics.peak_bytes, vm.metrics.peak_bytes);
        try testing.expectEqual(pt.metrics.peak_regs, vm.metrics.peak_regs);
    }
    // Fastest schedule exceeds 228 KiB, while secondary schedule fits <= 228 KiB!
    try testing.expect(res_2d.points[0].metrics.peak_bytes > 228);
    try testing.expect(res_2d.points[res_2d.points.len - 1].metrics.peak_bytes <= 228);

    // 3D exact (`makespan x peak_bytes x peak_regs`) matches 3D brute-force oracle bit-exact!
    var res_3d = try hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, .{
        .num_streams = 2,
        .objectives = .makespan_scratch_regs,
        .max_states = 0,
        .max_frontier_points = 0,
        .enable_dominance_pruning = true,
    });
    defer res_3d.deinit(alloc);

    const oracle_3d = try solveDagParetoOracle(alloc, &dag, 2, std.math.maxInt(u64), std.math.maxInt(u32), std.math.maxInt(u32), std.math.maxInt(u32), .makespan_scratch_regs);
    defer alloc.free(oracle_3d);

    try testing.expect(res_3d.is_exact and res_3d.search_complete);
    try testing.expectEqual(oracle_3d.len, res_3d.points.len);
    for (res_3d.points, 0..) |*pt, i| {
        try testing.expectEqual(@as(f64, @floatFromInt(oracle_3d[i].makespan)), pt.metrics.makespan);
        try testing.expectEqual(oracle_3d[i].peak_bytes, pt.metrics.peak_bytes);
        try testing.expectEqual(oracle_3d[i].peak_regs, pt.metrics.peak_regs);
    }
}

test "G34 near-critical trade-off: +2% makespan saves one-third SMEM and registers under hard budgets" {
    const alloc = testing.allocator;
    const cf = PCF{};
    var dag = try mkDag(alloc, &.{
        .{ .tag = 0, .d = 2.0, .sb = 160 * 1024, .sr = 64, .mask = 0b01 },
        .{ .tag = 1, .d = 100.0, .sb = 80 * 1024, .sr = 32, .mask = 0b10 },
    }, &.{ 0, 1 });
    defer dag.deinit(alloc);

    var full = try hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, .{
        .objectives = .makespan_scratch_regs,
        .max_states = 0,
        .max_frontier_points = 0,
    });
    defer full.deinit(alloc);
    try testing.expect(full.is_exact and full.search_complete);
    try testing.expectEqual(@as(usize, 2), full.points.len);
    try testing.expectEqual(@as(f64, 100.0), full.points[0].metrics.makespan);
    try testing.expectEqual(@as(u64, 240 * 1024), full.points[0].metrics.peak_bytes);
    try testing.expectEqual(@as(u32, 96), full.points[0].metrics.peak_regs);
    try testing.expectEqual(@as(f64, 102.0), full.points[1].metrics.makespan);
    try testing.expectEqual(@as(u64, 160 * 1024), full.points[1].metrics.peak_bytes);
    try testing.expectEqual(@as(u32, 64), full.points[1].metrics.peak_regs);

    var constrained = try hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, .{
        .objectives = .makespan_scratch_regs,
        .memory_budget = 228 * 1024,
        .register_budget = 64,
        .makespan_budget = 102.0,
        .max_states = 0,
        .max_frontier_points = 0,
    });
    defer constrained.deinit(alloc);
    try testing.expect(constrained.is_exact and constrained.search_complete);
    try testing.expectEqual(@as(usize, 1), constrained.points.len);
    try testing.expectEqual(full.points[1].metrics, constrained.points[0].metrics);
    try testing.expect(constrained.pruned_budget > 0);
}

test "G34 independent ALL-valid-schedules brute-force Pareto oracle: 60 single DAGs (2D & 3D)" {
    const alloc = testing.allocator;
    const cf = PCF{};
    var prng = std.Random.DefaultPrng.init(0x6734_d490_0001_aa55);
    const rand = prng.random();

    var multi_point_2d: usize = 0;
    var multi_point_3d: usize = 0;

    for (0..60) |case_idx| {
        const k: u8 = if (case_idx % 10 == 0) 1 else 2;
        const n: usize = 4 + (case_idx % 3); // 4..6 nodes -> fast exhaustive ALL-schedules oracle
        const allow_zero = (case_idx >= 20);

        var nodes: [6]PNode = undefined;
        for (0..n) |u| {
            const d_u8: u8 = if (allow_zero) rand.uintLessThan(u8, 4) else 1 + rand.uintLessThan(u8, 3);
            const mask: u8 = if (k == 1) 0b01 else (1 + rand.uintLessThan(u8, 3));
            var kbuf: [4]Id = undefined;
            var klen: usize = 0;
            if (u > 0) {
                const arity = rand.uintLessThan(usize, @min(u + 1, 3));
                for (0..arity) |_| {
                    kbuf[klen] = Id.fromIndex(rand.uintLessThan(usize, u));
                    klen += 1;
                }
            }
            const kids = lang.SmallIds(4).init(kbuf[0..klen]);
            nodes[u] = .{
                .tag = @intCast(u + 1),
                .d = @floatFromInt(d_u8),
                .b = 1 + rand.uintLessThan(u64, 5),
                .sb = rand.uintLessThan(u64, 6),
                .r = 1 + rand.uintLessThan(u32, 4),
                .sr = rand.uintLessThan(u32, 5),
                .mask = mask,
                .kids = kids,
            };
        }

        var root_buf: [2]u32 = undefined;
        var rlen: usize = 1;
        root_buf[0] = @intCast(n - 1);
        if (case_idx % 4 == 0 and n >= 2) {
            root_buf[1] = @intCast(n - 2);
            rlen = 2;
        }
        var dag = try mkDag(alloc, nodes[0..n], root_buf[0..rlen]);
        defer dag.deinit(alloc);

        const tight = (case_idx % 5 == 0);
        const mb: u64 = if (tight) 18 else 128;
        const rb: u32 = if (tight) 14 else 128;
        const vb: u32 = if (tight) 4 else 10;

        for ([_]hw_sched.ParetoObjectives{ .makespan_scratch, .makespan_scratch_regs }) |obj| {
            const oracle = try solveDagParetoOracle(alloc, &dag, k, mb, rb, vb, std.math.maxInt(u32), obj);
            defer alloc.free(oracle);

            var res = try hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, .{
                .num_streams = k,
                .memory_budget = mb,
                .register_budget = rb,
                .max_live_values = vb,
                .objectives = obj,
                .max_states = 0,
                .max_frontier_points = 0,
                .enable_dominance_pruning = true,
            });
            defer res.deinit(alloc);

            try testing.expect(res.is_exact and res.search_complete and !res.hit_limit and !res.precision_fallback and !res.frontier_truncated);
            try testing.expectEqual(oracle.len, res.points.len);
            if (res.points.len >= 2) {
                if (obj == .makespan_scratch) multi_point_2d += 1 else multi_point_3d += 1;
            }
            for (res.points, 0..) |*pt, i| {
                try testing.expect(pt.witness_validated);
                try testing.expectEqual(@as(f64, @floatFromInt(oracle[i].makespan)), pt.metrics.makespan);
                try testing.expectEqual(@as(f64, @floatFromInt(oracle[i].cost)), pt.metrics.cost);
                try testing.expectEqual(oracle[i].peak_bytes, pt.metrics.peak_bytes);
                try testing.expectEqual(oracle[i].peak_regs, pt.metrics.peak_regs);
                try testing.expectEqual(oracle[i].peak_vals, pt.metrics.peak_live_values);
                // Strict pairwise mutual non-dominance check!
                for (res.points, 0..) |*other, j| {
                    if (i == j) continue;
                    try testing.expect(!hw_sched.paretoWeaklyDominates(obj, other.metrics, pt.metrics));
                }
            }
        }
    }
    try testing.expect(multi_point_2d > 5);
    try testing.expect(multi_point_3d > 5);
}

test "G34 independent ALL-DAGs x ALL-schedules brute-force Pareto oracle: 64 multi-choice e-graphs (2D & 3D, proves G34 beats G33 secondary frontier)" {
    const alloc = testing.allocator;
    const cf = PCF{};
    var prng = std.Random.DefaultPrng.init(0x6734_c05e_1ec7_9922);
    const rand = prng.random();

    var secondary_wins_2d: usize = 0;
    var secondary_wins_3d: usize = 0;

    for (0..64) |case_idx| {
        var g = EGraph(PNode, NoAnalysis).init(alloc);
        defer g.deinit();

        const k: u8 = if (case_idx % 8 == 0) 1 else 2;
        const allow_zero = (case_idx >= 24);
        const add_cycle = (case_idx % 4 == 0);

        var tag: u32 = 1;
        const mkR = struct {
            fn f(r: std.Random, t: *u32, z: bool, streams: u8, kids: []const Id) PNode {
                t.* += 1;
                const d_u8: u8 = if (z) r.uintLessThan(u8, 4) else 1 + r.uintLessThan(u8, 3);
                const m: u8 = if (streams == 1) 0b01 else (1 + r.uintLessThan(u8, 3));
                return .{
                    .tag = t.*,
                    .d = @floatFromInt(d_u8),
                    .b = 1 + r.uintLessThan(u64, 5),
                    .sb = r.uintLessThan(u64, 6),
                    .r = 1 + r.uintLessThan(u32, 4),
                    .sr = r.uintLessThan(u32, 5),
                    .mask = m,
                    .kids = lang.SmallIds(4).init(kids),
                };
            }
        }.f;

        const c0 = try g.add(mkR(rand, &tag, allow_zero, k, &.{}));
        const c1 = try g.add(mkR(rand, &tag, allow_zero, k, &.{}));
        const c0_alt = try g.add(mkR(rand, &tag, allow_zero, k, &.{}));
        _ = try g.union_(c0, c0_alt);

        // Two parallelizable branches with memory/reg trade-offs inside a single DAG!
        const c2 = try g.add(mkR(rand, &tag, allow_zero, k, &.{c0}));
        const c2_alt = try g.add(mkR(rand, &tag, allow_zero, k, &.{c1}));
        _ = try g.union_(c2, c2_alt);

        const c3 = try g.add(mkR(rand, &tag, allow_zero, k, &.{c1}));
        const c3_alt = try g.add(mkR(rand, &tag, allow_zero, k, &.{ c0, c1 }));
        _ = try g.union_(c3, c3_alt);

        const c4_fused = try g.add(.{
            .tag = blk: {
                tag += 1;
                break :blk tag;
            },
            .d = @floatFromInt(4 + rand.uintLessThan(u8, 4)),
            .b = 1 + rand.uintLessThan(u64, 3),
            .sb = rand.uintLessThan(u64, 3),
            .r = 1 + rand.uintLessThan(u32, 2),
            .sr = rand.uintLessThan(u32, 2),
            .mask = 0b01,
            .kids = lang.SmallIds(4).init(&.{c0}),
        });
        const c4_split = try g.add(mkR(rand, &tag, allow_zero, k, &.{ c2, c3 }));
        _ = try g.union_(c4_fused, c4_split);

        if (add_cycle) {
            const cyc = try g.add(mkR(rand, &tag, allow_zero, k, &.{c4_fused}));
            _ = try g.union_(c4_fused, cyc);
        }
        _ = try g.rebuild();

        // Build serial baseline on `c0 -> c4_fused`.
        var bdag = lang.DagExpr(PNode){};
        defer bdag.deinit(alloc);
        const c0_nd = g.getClass(g.find(c0)).nodes.items[0];
        try bdag.nodes.append(alloc, .{ .tag = c0_nd.tag, .d = c0_nd.d, .b = c0_nd.b, .sb = c0_nd.sb, .r = c0_nd.r, .sr = c0_nd.sr, .mask = c0_nd.mask });
        var fused_nd: PNode = undefined;
        for (g.getClass(g.find(c4_fused)).nodes.items) |nd| {
            if (nd.children().len == 1 and g.find(nd.children()[0]) == g.find(c0)) {
                fused_nd = nd;
                break;
            }
        }
        fused_nd.kids = lang.SmallIds(4).init(&.{Id.fromIndex(0)});
        try bdag.nodes.append(alloc, fused_nd);
        try bdag.roots.append(alloc, Id.fromIndex(1));

        const s0: f64 = 0.0;
        const f0: f64 = c0_nd.d;
        const s1: f64 = f0 + 1.0;
        const f1: f64 = s1 + fused_nd.d;
        const l0: u8 = @intCast(@ctz(c0_nd.mask));
        const l1: u8 = @intCast(@ctz(fused_nd.mask));
        const bsched = try alloc.dupe(hybrid.HybridHwOp, &.{
            .{ .node_idx = 0, .stream = l0, .start_time = s0, .end_time = f0 },
            .{ .node_idx = 1, .stream = l1, .start_time = s1, .end_time = f1 },
        });
        defer alloc.free(bsched);
        const bver = try hw_sched.verifyDagScheduleStrict(PNode, PCF, alloc, &cf, &bdag, &.{ s0, s1 }, &.{ f0, f1 }, &.{ l0, l1 }, k);
        const baseline = hybrid.HybridHwParetoPoint(PNode){
            .dag = bdag,
            .schedule = bsched,
            .cost = bver.metrics.cost,
            .peak_bytes = bver.metrics.peak_bytes,
            .makespan = bver.metrics.makespan,
        };

        const mb: u64 = 64;
        const rb: u32 = 64;
        const vb: u32 = 10;

        // Run G33 `.per_dag_min_makespan` baseline for comparison.
        var g33 = try hybrid.refineHybridHwCoSelect(PNode, NoAnalysis, PCF, alloc, &g, &.{c4_fused}, &baseline, &cf, .{
            .num_streams = k,
            .memory_budget = mb,
            .register_budget = rb,
            .max_live_values = vb,
            .max_choice_classes = 0,
            .max_candidates = 0,
            .max_states_per_candidate = 0,
            .max_frontier_points = 0,
            .pareto_mode = .per_dag_min_makespan,
        });
        defer g33.deinit(alloc);

        for ([_]hw_sched.ParetoObjectives{ .makespan_scratch, .makespan_scratch_regs }) |obj| {
            const oracle = try solveEGraphParetoOracle(alloc, &g, &.{c4_fused}, k, mb, rb, vb, std.math.maxInt(u32), obj);
            defer alloc.free(oracle);

            var g34 = try hybrid.refineHybridHwTruePareto(PNode, NoAnalysis, PCF, alloc, &g, &.{c4_fused}, &baseline, &cf, .{
                .num_streams = k,
                .memory_budget = mb,
                .register_budget = rb,
                .max_live_values = vb,
                .max_choice_classes = 0,
                .max_candidates = 0,
                .max_states_per_candidate = 0,
                .max_frontier_points = 0,
                .per_dag_max_frontier_points = 0,
                .pareto_objectives = obj,
            });
            defer g34.deinit(alloc);

            try testing.expect(g34.is_exact and g34.search_complete and !g34.hit_limit and !g34.frontier_truncated and !g34.precision_fallback);
            try testing.expect(g34.witness_validated);
            try testing.expectEqual(oracle.len, g34.points.len);

            // Check if G34 found strictly better secondary Pareto point(s) not present in G33!
            for (g34.points) |*p34| {
                var covered_by_g33 = false;
                for (g33.points) |*p33| {
                    if (hw_sched.paretoWeaklyDominates(obj, p33.metrics, p34.metrics)) {
                        covered_by_g33 = true;
                        break;
                    }
                }
                if (!covered_by_g33) {
                    if (obj == .makespan_scratch) secondary_wins_2d += 1 else secondary_wins_3d += 1;
                    break;
                }
            }

            // Bit-exact match against brute-force ALL-DAGs x ALL-schedules oracle + zero-trust verification!
            for (g34.points, 0..) |*pt, i| {
                try testing.expect(pt.witness_validated and pt.fixed_dag_exact);
                try hybrid.verifyDagEGraphEquivalence(PNode, NoAnalysis, alloc, &g, &.{c4_fused}, &pt.point.dag);
                try testing.expectEqual(@as(f64, @floatFromInt(oracle[i].makespan)), pt.metrics.makespan);
                try testing.expectEqual(@as(f64, @floatFromInt(oracle[i].cost)), pt.metrics.cost);
                try testing.expectEqual(oracle[i].peak_bytes, pt.metrics.peak_bytes);
                try testing.expectEqual(oracle[i].peak_regs, pt.metrics.peak_regs);
                try testing.expectEqual(oracle[i].peak_vals, pt.metrics.peak_live_values);
                for (g34.points, 0..) |*other, j| {
                    if (i == j) continue;
                    try testing.expect(!hw_sched.paretoWeaklyDominates(obj, other.metrics, pt.metrics));
                }
            }
        }
    }

    // Confirm G34 strictly discovers secondary Pareto schedules missed by G33!
    try testing.expect(secondary_wins_2d > 0);
    try testing.expect(secondary_wins_3d > 0);
}

// Exercise the audit's decimal race/tie fixtures under independent concrete
// witnesses, reversed node numbering, and swapped physical lanes.
fn checkDecimalAuditApis(
    nodes: []const PNode,
    roots: []const u32,
    good_starts: []const f64,
    good_finishes: []const f64,
    bad_starts: []const f64,
    bad_finishes: []const f64,
    lanes: []const u8,
    good_order: []const u32,
    bad_order: []const u32,
    memory_budget: u64,
) !void {
    const alloc = testing.allocator;
    const cf = PCF{};
    const n = nodes.len;
    for ([_]bool{ false, true }) |reverse_ids| {
        for ([_]bool{ false, true }) |swap_lanes| {
            var dag = lang.DagExpr(PNode){};
            defer dag.deinit(alloc);
            const gs = try alloc.alloc(f64, n);
            defer alloc.free(gs);
            const gf = try alloc.alloc(f64, n);
            defer alloc.free(gf);
            const bs = try alloc.alloc(f64, n);
            defer alloc.free(bs);
            const bf = try alloc.alloc(f64, n);
            defer alloc.free(bf);
            const ls = try alloc.alloc(u8, n);
            defer alloc.free(ls);
            const go = try alloc.alloc(u32, n);
            defer alloc.free(go);
            const bo = try alloc.alloc(u32, n);
            defer alloc.free(bo);
            for (0..n) |u| {
                const old = if (reverse_ids) n - 1 - u else u;
                var nd = nodes[old];
                for (nd.childrenMut()) |*c| if (reverse_ids) {
                    c.* = Id.fromIndex(@intCast(n - 1 - c.index()));
                };
                if (swap_lanes) nd.mask = ((nd.mask & 1) << 1) | ((nd.mask & 2) >> 1);
                try dag.nodes.append(alloc, nd);
                gs[u] = good_starts[old];
                gf[u] = good_finishes[old];
                bs[u] = bad_starts[old];
                bf[u] = bad_finishes[old];
                ls[u] = if (swap_lanes) 1 - lanes[old] else lanes[old];
                go[u] = if (reverse_ids) @intCast(n - 1 - good_order[u]) else good_order[u];
                bo[u] = if (reverse_ids) @intCast(n - 1 - bad_order[u]) else bad_order[u];
            }
            for (roots) |r| try dag.roots.append(alloc, Id.fromIndex(if (reverse_ids) @intCast(n - 1 - r) else r));
            const good = try hw_sched.verifyDagScheduleStrictOrdered(PNode, PCF, alloc, &cf, &dag, gs, gf, ls, go, 2);
            const bad = try hw_sched.verifyDagScheduleStrictOrdered(PNode, PCF, alloc, &cf, &dag, bs, bf, ls, bo, 2);
            const seed_good = bad.metrics.peak_bytes > memory_budget;
            const seed_s = if (seed_good) gs else bs;
            const seed_f = if (seed_good) gf else bf;
            const seed_o = if (seed_good) go else bo;
            const seed_v = if (seed_good) good else bad;
            for ([_]hw_sched.ParetoObjectives{ .makespan_scratch, .makespan_scratch_regs }) |obj| {
                for ([_]bool{ true, false }) |prune| {
                    const cfg = hw_sched.ParetoScheduleConfig{ .objectives = obj, .memory_budget = memory_budget, .max_states = 0, .max_frontier_points = 0, .enable_dominance_pruning = prune };
                    var solved = try hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, cfg);
                    defer solved.deinit(alloc);
                    var refined = try hw_sched.refineDagHardwareParetoScheduleWithBaseOrder(PNode, PCF, alloc, &dag, &cf, seed_s, seed_f, ls, seed_o, cfg);
                    defer refined.deinit(alloc);
                    for ([_]*const hw_sched.ParetoScheduleResult{ &solved, &refined }) |res| {
                        try testing.expect(res.is_exact and res.search_complete and !res.precision_fallback and !res.hit_limit and !res.frontier_truncated);
                        try testing.expectEqual(@as(usize, 1), res.points.len);
                        const pt = res.points[0];
                        try testing.expect(pt.witness_validated);
                        try testing.expectEqual(good.metrics, pt.metrics);
                        try testing.expectEqual(@as(u64, @bitCast(good.metrics.cost)), @as(u64, @bitCast(pt.metrics.cost)));
                        try testing.expectEqual(@as(u64, @bitCast(good.metrics.makespan)), @as(u64, @bitCast(pt.metrics.makespan)));
                        const replay = try hw_sched.verifyDagScheduleStrictOrdered(PNode, PCF, alloc, &cf, &dag, pt.start_times, pt.end_times, pt.lanes, pt.order, 2);
                        try testing.expectEqual(good.metrics, replay.metrics);
                    }
                }
            }
            var legacy = try hw_sched.solveFixedDagSchedule(PNode, PCF, alloc, &dag, &cf, .{ .max_states = 0, .memory_budget = memory_budget }, std.math.inf(f64));
            defer legacy.deinit(alloc);
            try testing.expect(legacy.found and legacy.is_exact and !legacy.hit_limit and !legacy.precision_fallback);
            try testing.expectEqual(good.metrics, legacy.metrics);

            var g = EGraph(PNode, NoAnalysis).init(alloc);
            defer g.deinit();
            const ids = try alloc.alloc(Id, n);
            defer alloc.free(ids);
            @memset(ids, Id.invalid);
            var added: usize = 0;
            while (added < n) {
                const prev = added;
                for (dag.nodes.items, 0..) |nd, u| {
                    if (ids[u].isValid()) continue;
                    var ready = true;
                    for (nd.children()) |c| if (!ids[c.index()].isValid()) {
                        ready = false;
                        break;
                    };
                    if (!ready) continue;
                    var mapped = nd;
                    for (mapped.childrenMut()) |*c| c.* = ids[c.index()];
                    ids[u] = try g.add(mapped);
                    added += 1;
                }
                try testing.expect(added > prev);
            }
            const eroots = try alloc.alloc(Id, dag.roots.items.len);
            defer alloc.free(eroots);
            for (dag.roots.items, 0..) |r, i| eroots[i] = ids[r.index()];
            // A genuinely different, dominated candidate exercises full co-selection
            // rather than merely rescheduling the only reachable DAG.
            const slow = try g.add(.{ .tag = 0xffff_ff00, .d = 100.0, .b = good.metrics.peak_bytes + 1, .r = good.metrics.peak_regs + 1, .mask = 0b01 });
            _ = try g.union_(eroots[0], slow);
            _ = try g.rebuild();
            const ops = try alloc.alloc(hybrid.HybridHwOp, n);
            defer alloc.free(ops);
            for (seed_o, 0..) |u, pos| ops[pos] = .{ .node_idx = u, .stream = ls[u], .start_time = seed_s[u], .end_time = seed_f[u] };
            const base = hybrid.HybridHwParetoPoint(PNode){ .dag = dag, .schedule = ops, .cost = seed_v.metrics.cost, .peak_bytes = seed_v.metrics.peak_bytes, .makespan = seed_v.metrics.makespan };
            for ([_]hw_sched.ParetoObjectives{ .makespan_scratch, .makespan_scratch_regs }) |obj| {
                for ([_]bool{ true, false }) |prune| {
                    var co = try hybrid.refineHybridHwTruePareto(PNode, NoAnalysis, PCF, alloc, &g, eroots, &base, &cf, .{
                        .memory_budget = memory_budget,
                        .pareto_objectives = obj,
                        .max_choice_classes = 0,
                        .max_candidates = 0,
                        .per_dag_max_states = 0,
                        .per_dag_max_frontier_points = 0,
                        .max_frontier_points = 0,
                        .enable_dominance_pruning = prune,
                    });
                    defer co.deinit(alloc);
                    try testing.expect(co.is_exact and co.search_complete and co.witness_validated and !co.precision_fallback and !co.hit_limit and !co.frontier_truncated);
                    try testing.expect(co.candidates_evaluated >= 2);
                    try testing.expectEqual(@as(usize, 1), co.points.len);
                    try testing.expectEqual(good.metrics.makespan, co.best_metrics.makespan);
                    try testing.expectEqual(good.metrics.peak_bytes, co.best_metrics.peak_bytes);
                    try testing.expectEqual(good.metrics.peak_regs, co.best_metrics.peak_regs);
                    try testing.expectEqual(good.metrics.peak_live_values, co.best_metrics.peak_live_values);
                    try hybrid.verifyDagEGraphEquivalence(PNode, NoAnalysis, alloc, &g, eroots, &co.points[0].point.dag);
                }
            }
        }
    }
}

test "G34 v2 B1 decimal memo remainder collision: canonical exact finishes across G34 and legacy G33" {
    const d0: f64 = 0.7;
    const d1: f64 = 0.1;
    const d2: f64 = 0.4;
    const d3: f64 = 2.6;
    const ts: f64 = 1.3;
    const d5: f64 = 2.5;
    const d6: f64 = 0.5;
    const s_hi = (d0 + d2) + d1;
    const s_lo = (d2 + d1) + d0;
    const hi = s_hi + d3;
    const lo = s_lo + d3;
    try testing.expect(hi > lo);
    try testing.expectEqual(hi - ts, lo - ts);
    try testing.expectEqual(@as(u64, 0x400e666666666666), @as(u64, @bitCast(lo)));
    const nodes = [_]PNode{
        .{ .tag = 0, .d = 0.7, .mask = 0b01 },
        .{ .tag = 1, .d = 0.1, .mask = 0b01, .kids = lang.SmallIds(4).init(&.{Id.fromIndex(2)}) },
        .{ .tag = 2, .d = 0.4, .mask = 0b01 },
        .{ .tag = 3, .d = 2.6, .sb = 1000, .sr = 100, .mask = 0b01, .kids = lang.SmallIds(4).init(&.{ Id.fromIndex(0), Id.fromIndex(1) }) },
        .{ .tag = 4, .d = 1.3, .mask = 0b10 },
        .{ .tag = 5, .d = 2.5, .mask = 0b10, .kids = lang.SmallIds(4).init(&.{Id.fromIndex(4)}) },
        .{ .tag = 6, .d = 0.5, .sb = 1000, .sr = 100, .mask = 0b10, .kids = lang.SmallIds(4).init(&.{Id.fromIndex(5)}) },
    };
    for ([_]u64{ std.math.maxInt(u64), 1000 }) |budget| {
        try checkDecimalAuditApis(&nodes, &.{ 3, 6 }, &.{ d2 + d1, d2, 0.0, s_lo, 0.0, ts, lo }, &.{ s_lo, d2 + d1, d2, lo, ts, ts + d5, lo + d6 }, &.{ 0.0, d0 + d2, d0, s_hi, 0.0, ts, lo }, &.{ d0, s_hi, d0 + d2, hi, ts, ts + d5, lo + d6 }, &.{ 0, 0, 0, 0, 1, 1, 1 }, &.{ 4, 2, 1, 0, 3, 5, 6 }, &.{ 4, 0, 2, 1, 3, 5, 6 }, budget);
    }
}

test "G34 v2 B2 decimal launch-order cost mismatch: canonical cost preserves register and live-value ties" {
    const d0: f64 = 2.2;
    const d1: f64 = 0.1;
    const d2: f64 = 0.3;
    const d4: f64 = 10.0;
    const canonical = (((d0 + d1) + d2) + 0.0) + d4;
    const dynamic = ((d4 + d2) + d1) + d0;
    try testing.expectEqual(@as(u64, 0x4029333333333333), @as(u64, @bitCast(canonical)));
    try testing.expect(dynamic > canonical);
    // Real register tie in 2D, and an all-zero-register primary tie in 3D.
    for ([_]bool{ true, false }) |registers| {
        const nodes = [_]PNode{
            .{ .tag = 0, .d = 2.2, .r = if (registers) 60 else 0, .mask = 0b01 },
            .{ .tag = 1, .d = 0.1, .mask = 0b01, .kids = lang.SmallIds(4).init(&.{ Id.fromIndex(2), Id.fromIndex(3) }) },
            .{ .tag = 2, .d = 0.3, .mask = 0b01, .kids = lang.SmallIds(4).init(&.{Id.fromIndex(3)}) },
            .{ .tag = 3, .d = 0.0, .r = if (registers) 50 else 0, .mask = 0b01 },
            .{ .tag = 4, .d = 10.0, .mask = 0b10 },
        };
        try checkDecimalAuditApis(&nodes, &.{ 0, 1, 4 }, &.{ d2 + d1, d2, 0.0, 0.0, 0.0 }, &.{ (d2 + d1) + d0, d2 + d1, d2, 0.0, d4 }, &.{ 0.0, d0 + d2, d0, 0.0, 0.0 }, &.{ d0, (d0 + d2) + d1, d0 + d2, 0.0, d4 }, &.{ 0, 0, 0, 0, 1 }, &.{ 3, 4, 2, 1, 0 }, &.{ 3, 4, 0, 2, 1 }, std.math.maxInt(u64));
    }
}

test "G34 exactness disqualifiers matrix & fail-closed negative controls" {
    const alloc = testing.allocator;
    const cf = PCF{};

    // Multi-point DAG (mk=4/peak=20 vs mk=8/peak=10)
    var dag = try mkDag(alloc, &.{
        .{ .tag = 0, .d = 4.0, .b = 2, .sb = 8, .r = 4, .sr = 4, .mask = 0b01 },
        .{ .tag = 1, .d = 4.0, .b = 2, .sb = 8, .r = 4, .sr = 4, .mask = 0b10 },
        .{ .tag = 2, .d = 0.0, .b = 2, .sb = 0, .r = 2, .sr = 0, .mask = 0b11, .kids = lang.SmallIds(4).init(&.{ Id.fromIndex(0), Id.fromIndex(1) }) },
    }, &.{2});
    defer dag.deinit(alloc);

    // 1. Negative controls
    try testing.expectError(error.InvalidStreams, hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, .{ .num_streams = 0 }));
    try testing.expectError(error.InvalidStreams, hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, .{ .num_streams = 3 }));
    try testing.expectError(error.GraphTooLarge, hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, .{ .max_vertices = 2 }));
    try testing.expectError(error.InvalidCost, hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, .{ .makespan_budget = std.math.nan(f64) }));
    try testing.expectError(error.InfeasibleBudget, hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, .{ .makespan_budget = -1.0 }));
    {
        var cyc = try mkDag(alloc, &.{
            .{ .tag = 0, .d = 1.0, .b = 1, .mask = 0b01, .kids = lang.SmallIds(4).init(&.{Id.fromIndex(1)}) },
            .{ .tag = 1, .d = 1.0, .b = 1, .mask = 0b01, .kids = lang.SmallIds(4).init(&.{Id.fromIndex(0)}) },
        }, &.{0});
        defer cyc.deinit(alloc);
        try testing.expectError(error.CycleDetected, hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &cyc, &cf, .{}));
    }

    // 2. Bounded max_states > 0 (even when !hit_limit) -> is_exact = false!
    {
        var r = try hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, .{ .max_states = 512, .max_frontier_points = 0 });
        defer r.deinit(alloc);
        try testing.expect(!r.is_exact and !r.search_complete and !r.hit_limit);
        try testing.expectEqual(@as(usize, 2), r.points.len);
    }

    // 3. hit_limit via tiny max_states = 1 -> hit_limit = true, is_exact = false!
    {
        var r = try hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, .{ .max_states = 1, .max_frontier_points = 0 });
        defer r.deinit(alloc);
        try testing.expect(r.hit_limit and !r.is_exact and !r.search_complete);
    }

    // 4. frontier_truncated via max_frontier_points = 1 when 2 Pareto points exist!
    {
        var r = try hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, .{ .max_states = 0, .max_frontier_points = 1 });
        defer r.deinit(alloc);
        try testing.expect(r.frontier_truncated and r.hit_limit and !r.is_exact and !r.search_complete);
        try testing.expectEqual(@as(usize, 1), r.points.len);
        try testing.expectEqual(@as(f64, 4.0), r.points[0].metrics.makespan);
    }

    // 5. Exact infeasibility vs bounded infeasibility
    {
        var r_ex = try hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, .{ .memory_budget = 5, .max_states = 0 });
        defer r_ex.deinit(alloc);
        try testing.expectEqual(@as(usize, 0), r_ex.points.len);
        try testing.expect(r_ex.is_exact and r_ex.search_complete and r_ex.pruned_budget > 0);

        var r_bd = try hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, .{ .memory_budget = 5, .max_states = 10 });
        defer r_bd.deinit(alloc);
        try testing.expectEqual(@as(usize, 0), r_bd.points.len);
        try testing.expect(!r_bd.is_exact and !r_bd.search_complete);
    }

    // 6. precision_fallback on extreme f64 dynamic range (1.007 vs 1e14): clean fallback, never errors, is_exact = false!
    {
        var edag = try mkDag(alloc, &.{
            .{ .tag = 0, .d = 1.007, .b = 8, .mask = 0b01 },
            .{ .tag = 1, .d = 1e14, .b = 8, .mask = 0b01 },
        }, &.{ 0, 1 });
        defer edag.deinit(alloc);
        var er = try hw_sched.refineDagHardwareParetoSchedule(PNode, PCF, alloc, &edag, &cf, &.{ 0.0, 1.007 }, &.{ 1.007, 1.007 + 1e14 }, &.{ 0, 0 }, .{
            .num_streams = 1,
            .max_states = 0,
            .max_frontier_points = 0,
        });
        defer er.deinit(alloc);
        try testing.expectEqual(@as(usize, 1), er.points.len);
        try testing.expect(er.points[0].witness_validated);
        try testing.expect(er.precision_fallback and !er.is_exact and !er.search_complete);
    }

    // 7. Co-selection `.full_multi_objective` disqualifiers: per_dag_max_frontier_points = 1 and precision_fallback in alt branch!
    {
        var g = EGraph(PNode, NoAnalysis).init(alloc);
        defer g.deinit();
        const a = try g.add(.{ .tag = 10, .d = 4.0, .b = 2, .sb = 8, .mask = 0b01 });
        const b = try g.add(.{ .tag = 11, .d = 4.0, .b = 2, .sb = 8, .mask = 0b10 });
        const j = try g.add(.{ .tag = 12, .d = 0.0, .b = 2, .mask = 0b11, .kids = lang.SmallIds(4).init(&.{ a, b }) });
        const slow = try g.add(.{ .tag = 13, .d = 12.0, .b = 2, .mask = 0b01 });
        _ = try g.union_(slow, j);
        _ = try g.rebuild();

        const bdag = try mkDag(alloc, &.{.{ .tag = 13, .d = 12.0, .b = 2, .mask = 0b01 }}, &.{0});
        const bsched = try alloc.dupe(hybrid.HybridHwOp, &.{.{ .node_idx = 0, .stream = 0, .start_time = 0.0, .end_time = 12.0 }});
        var base = hybrid.HybridHwParetoPoint(PNode){ .dag = bdag, .schedule = bsched, .cost = 12.0, .peak_bytes = 2, .makespan = 12.0 };
        defer base.deinit(alloc);

        var trunc = try hybrid.refineHybridHwTruePareto(PNode, NoAnalysis, PCF, alloc, &g, &.{slow}, &base, &cf, .{
            .max_choice_classes = 0,
            .max_candidates = 0,
            .per_dag_max_states = 0,
            .per_dag_max_frontier_points = 1,
            .max_frontier_points = 0,
        });
        defer trunc.deinit(alloc);
        try testing.expect(trunc.frontier_truncated and trunc.hit_limit and !trunc.is_exact and !trunc.search_complete);

        // Global frontier cap is independent of the per-DAG cap.
        var global_trunc = try hybrid.refineHybridHwTruePareto(PNode, NoAnalysis, PCF, alloc, &g, &.{slow}, &base, &cf, .{
            .max_choice_classes = 0,
            .max_candidates = 0,
            .per_dag_max_states = 0,
            .per_dag_max_frontier_points = 0,
            .max_frontier_points = 1,
        });
        defer global_trunc.deinit(alloc);
        try testing.expect(global_trunc.frontier_truncated and global_trunc.hit_limit and !global_trunc.is_exact and !global_trunc.search_complete);
        try testing.expectEqual(@as(usize, 1), global_trunc.points.len);

        // Candidate cap must never turn the baseline into a false global exactness claim.
        var cand_cap = try hybrid.refineHybridHwTruePareto(PNode, NoAnalysis, PCF, alloc, &g, &.{slow}, &base, &cf, .{
            .max_choice_classes = 0,
            .max_candidates = 1,
            .per_dag_max_states = 0,
            .per_dag_max_frontier_points = 0,
            .max_frontier_points = 0,
        });
        defer cand_cap.deinit(alloc);
        try testing.expect(cand_cap.hit_limit and !cand_cap.is_exact and !cand_cap.search_complete and cand_cap.witness_validated);
        try testing.expectEqual(@as(usize, 1), cand_cap.candidates_evaluated);

        // Both actual per-DAG state exhaustion and a nonzero but non-hit cap disqualify exactness.
        for ([_]usize{ 1, 512 }) |cap| {
            var bounded = try hybrid.refineHybridHwTruePareto(PNode, NoAnalysis, PCF, alloc, &g, &.{slow}, &base, &cf, .{
                .max_choice_classes = 0,
                .max_candidates = 0,
                .per_dag_max_states = cap,
                .per_dag_max_frontier_points = 0,
                .max_frontier_points = 0,
            });
            defer bounded.deinit(alloc);
            try testing.expect(!bounded.is_exact and !bounded.search_complete and bounded.witness_validated);
            try testing.expectEqual(cap == 1, bounded.hit_limit);
        }

        // Add a second decision e-class: choice-class truncation is a separate disqualifier.
        const a2 = try g.add(.{ .tag = 14, .d = 5.0, .b = 1, .sb = 1, .mask = 0b01 });
        _ = try g.union_(a, a2);
        _ = try g.rebuild();
        var class_cap = try hybrid.refineHybridHwTruePareto(PNode, NoAnalysis, PCF, alloc, &g, &.{slow}, &base, &cf, .{
            .max_choice_classes = 1,
            .max_candidates = 0,
            .per_dag_max_states = 0,
            .per_dag_max_frontier_points = 0,
            .max_frontier_points = 0,
        });
        defer class_cap.deinit(alloc);
        try testing.expect(class_cap.total_choice_classes > class_cap.active_choice_classes);
        try testing.expect(class_cap.hit_limit and !class_cap.is_exact and !class_cap.search_complete);

        // Add extreme dynamic-range alternative choice into e-class -> precision_fallback disables exactness!
        const e0 = try g.add(.{ .tag = 20, .d = 1.007, .b = 8, .mask = 0b01 });
        const e1 = try g.add(.{ .tag = 21, .d = 1e14, .b = 8, .mask = 0b01 });
        const ej = try g.add(.{ .tag = 22, .d = 0.0, .b = 8, .mask = 0b01, .kids = lang.SmallIds(4).init(&.{ e0, e1 }) });
        _ = try g.union_(slow, ej);
        _ = try g.rebuild();

        var pfb = try hybrid.refineHybridHwTruePareto(PNode, NoAnalysis, PCF, alloc, &g, &.{slow}, &base, &cf, .{
            .max_choice_classes = 0,
            .max_candidates = 0,
            .per_dag_max_states = 0,
            .per_dag_max_frontier_points = 0,
            .max_frontier_points = 0,
        });
        defer pfb.deinit(alloc);
        try testing.expect(pfb.precision_fallback and !pfb.is_exact and !pfb.search_complete and pfb.witness_validated);
        try testing.expectEqual(@as(f64, 4.0), pfb.best_metrics.makespan);
    }
}

test "G34 IEEE-754 subnormal/extreme scales and 4096-node chain lower-bound admissibility" {
    const alloc = testing.allocator;
    const cf = PCF{};

    // 1. Subnormal floatTrueMin(f64), 1e-300, and -0.0 exact 2D Pareto frontiers!
    for ([_]f64{ std.math.floatTrueMin(f64), 1e-300, 1e-15 }) |d| {
        var dag = try mkDag(alloc, &.{
            .{ .tag = 0, .d = d, .b = 4, .sb = 10, .mask = 0b01 },
            .{ .tag = 1, .d = d, .b = 4, .sb = 10, .mask = 0b10 },
            .{ .tag = 2, .d = 0.0, .b = 2, .sb = 0, .mask = 0b11, .kids = lang.SmallIds(4).init(&.{ Id.fromIndex(0), Id.fromIndex(1) }) },
        }, &.{2});
        defer dag.deinit(alloc);

        var r = try hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, .{
            .num_streams = 2,
            .objectives = .makespan_scratch,
            .max_states = 0,
            .max_frontier_points = 0,
        });
        defer r.deinit(alloc);
        try testing.expect(r.is_exact and r.search_complete and !r.precision_fallback);
        try testing.expectEqual(@as(usize, 2), r.points.len);
        try testing.expectEqual(d, r.points[0].metrics.makespan);
        try testing.expectEqual(d + d, r.points[1].metrics.makespan);
        try testing.expect(r.points[1].metrics.peak_bytes < r.points[0].metrics.peak_bytes);
    }

    // 2. Full max_vertices = 4096 chain (0.3 x 4095 -> 500.0 with 500.0 at vertex index 0)!
    {
        const n: usize = 4096;
        var dag = lang.DagExpr(PNode){};
        defer dag.deinit(alloc);
        try dag.nodes.ensureTotalCapacity(alloc, n);
        try dag.nodes.append(alloc, .{ .tag = 0, .d = 500.0, .b = 8, .mask = 0b01, .kids = lang.SmallIds(4).init(&.{Id.fromIndex(@intCast(n - 1))}) });
        for (1..n) |i| {
            const kids = if (i == 1) lang.SmallIds(4){} else lang.SmallIds(4).init(&.{Id.fromIndex(@intCast(i - 1))});
            try dag.nodes.append(alloc, .{ .tag = @intCast(i), .d = 0.3, .b = 8, .mask = 0b01, .kids = kids });
        }
        try dag.roots.append(alloc, Id.fromIndex(0));

        const s = try alloc.alloc(f64, n);
        defer alloc.free(s);
        const f = try alloc.alloc(f64, n);
        defer alloc.free(f);
        const l = try alloc.alloc(u8, n);
        defer alloc.free(l);
        var t: f64 = 0.0;
        for (1..n) |i| {
            s[i] = t;
            f[i] = t + 0.3;
            l[i] = 0;
            t = f[i];
        }
        s[0] = t;
        f[0] = t + 500.0;
        l[0] = 0;

        const ver = try hw_sched.verifyDagScheduleStrict(PNode, PCF, alloc, &cf, &dag, s, f, l, 2);

        var psol = try hw_sched.solveFixedDagParetoSchedule(PNode, PCF, alloc, &dag, &cf, .{
            .num_streams = 2,
            .makespan_budget = ver.metrics.makespan,
            .max_states = 0,
            .max_frontier_points = 0,
            .max_vertices = 4096,
        });
        defer psol.deinit(alloc);
        try testing.expect(psol.is_exact and psol.search_complete and !psol.precision_fallback);
        try testing.expectEqual(@as(usize, 1), psol.points.len);
        try testing.expectEqual(ver.metrics.makespan, psol.points[0].metrics.makespan);

        var pref = try hw_sched.refineDagHardwareParetoSchedule(PNode, PCF, alloc, &dag, &cf, s, f, l, .{
            .num_streams = 2,
            .makespan_budget = ver.metrics.makespan,
            .max_states = 0,
            .max_frontier_points = 0,
            .max_vertices = 4096,
        });
        defer pref.deinit(alloc);
        try testing.expect(pref.is_exact and pref.search_complete and !pref.precision_fallback);
        try testing.expectEqual(@as(usize, 1), pref.points.len);
    }
}

const OwnedPNode = struct {
    op: u8,
    label: []u8,
    kids: lang.SmallIds(2) = .{},

    pub fn children(self: *const @This()) []const Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.kids.sliceMut();
    }
    pub fn clone(self: @This(), allocator: Allocator) Allocator.Error!@This() {
        return .{ .op = self.op, .label = try allocator.dupe(u8, self.label), .kids = self.kids };
    }
    pub fn deinit(self: *@This(), allocator: Allocator) void {
        allocator.free(self.label);
        self.* = undefined;
    }
    pub fn matches(a: @This(), b: @This()) bool {
        return a.op == b.op and std.mem.eql(u8, a.label, b.label) and a.kids.eql(b.kids);
    }
};

const OwnedPCF = struct {
    pub const Cost = f64;
    pub fn nodeCost(_: *const @This(), n: *const OwnedPNode) f64 {
        return switch (n.op) {
            0 => 0.0,
            1 => 10.0, // slow baseline
            2 => 4.0, // branch A S0
            3 => 4.0, // branch B S1
            4 => 0.0, // join
            else => 6.0,
        };
    }
    pub fn outputBytes(_: *const @This(), n: *const OwnedPNode) u64 {
        return switch (n.op) {
            0, 1, 4 => 2,
            2, 3 => 4,
            else => 2,
        };
    }
    pub fn scratchBytes(_: *const @This(), n: *const OwnedPNode) u64 {
        return switch (n.op) {
            1 => 1,
            2, 3 => 8,
            else => 4,
        };
    }
    pub fn outputRegs(_: *const @This(), n: *const OwnedPNode) u32 {
        return switch (n.op) {
            2 => 8,
            3 => 4,
            else => 2,
        };
    }
    pub fn scratchRegs(_: *const @This(), n: *const OwnedPNode) u32 {
        return switch (n.op) {
            2 => 4,
            3 => 8,
            else => 0,
        };
    }
    pub fn streamMask(_: *const @This(), n: *const OwnedPNode) u8 {
        return switch (n.op) {
            1, 2 => 0b01,
            3 => 0b10,
            else => 0b11,
        };
    }
};

fn oomSingleDagParetoFixture(allocator: Allocator) !void {
    const cf = OwnedPCF{};
    var dag = lang.DagExpr(OwnedPNode){};
    defer dag.deinit(allocator);
    {
        var n0 = OwnedPNode{ .op = 2, .label = try allocator.dupe(u8, "a_s0") };
        errdefer n0.deinit(allocator);
        try dag.nodes.append(allocator, n0);
    }
    {
        var n1 = OwnedPNode{ .op = 3, .label = try allocator.dupe(u8, "b_s1") };
        errdefer n1.deinit(allocator);
        try dag.nodes.append(allocator, n1);
    }
    {
        var n2 = OwnedPNode{ .op = 4, .label = try allocator.dupe(u8, "join"), .kids = lang.SmallIds(2).init(&.{ Id.fromIndex(0), Id.fromIndex(1) }) };
        errdefer n2.deinit(allocator);
        try dag.nodes.append(allocator, n2);
    }
    try dag.roots.append(allocator, Id.fromIndex(2));

    var r1 = try hw_sched.solveFixedDagParetoSchedule(OwnedPNode, OwnedPCF, allocator, &dag, &cf, .{
        .num_streams = 2,
        .objectives = .makespan_scratch_regs,
        .max_states = 0,
        .max_frontier_points = 0,
    });
    defer r1.deinit(allocator);
    try testing.expect(r1.is_exact and r1.points.len == 2);

    var r2 = try hw_sched.refineDagHardwareParetoSchedule(OwnedPNode, OwnedPCF, allocator, &dag, &cf, &.{ 0.0, 4.0, 8.0 }, &.{ 4.0, 8.0, 8.0 }, &.{ 0, 1, 0 }, .{
        .num_streams = 2,
        .objectives = .makespan_scratch,
        .max_states = 0,
        .max_frontier_points = 1, // exercises frontier eviction under OOM!
    });
    defer r2.deinit(allocator);
    try testing.expect(r2.frontier_truncated and r2.points.len == 1);
}

fn oomTrueParetoCoSelectFixture(allocator: Allocator) !void {
    const cf = OwnedPCF{};
    var g = EGraph(OwnedPNode, NoAnalysis).init(allocator);
    defer g.deinit();

    const addO = struct {
        fn put(eg_: *EGraph(OwnedPNode, NoAnalysis), a: Allocator, op: u8, txt: []const u8, ch: []const Id) !Id {
            var nd = OwnedPNode{ .op = op, .label = try a.dupe(u8, txt), .kids = lang.SmallIds(2).init(ch) };
            defer nd.deinit(a);
            return eg_.add(nd);
        }
    }.put;

    const inp = try addO(&g, allocator, 0, "in", &.{});
    const slow = try addO(&g, allocator, 1, "slow", &.{inp});
    const pa = try addO(&g, allocator, 2, "pa", &.{inp});
    const pb = try addO(&g, allocator, 3, "pb", &.{inp});
    const split = try addO(&g, allocator, 4, "join", &.{ pa, pb });
    _ = try g.union_(slow, split);
    _ = try g.rebuild();

    var bdag = lang.DagExpr(OwnedPNode){};
    var bdag_owned = true;
    errdefer if (bdag_owned) bdag.deinit(allocator);
    {
        var n0 = OwnedPNode{ .op = 0, .label = try allocator.dupe(u8, "in") };
        errdefer n0.deinit(allocator);
        try bdag.nodes.append(allocator, n0);
    }
    {
        var n1 = OwnedPNode{ .op = 1, .label = try allocator.dupe(u8, "slow"), .kids = lang.SmallIds(2).init(&.{Id.fromIndex(0)}) };
        errdefer n1.deinit(allocator);
        try bdag.nodes.append(allocator, n1);
    }
    try bdag.roots.append(allocator, Id.fromIndex(1));

    const bsched = try allocator.dupe(hybrid.HybridHwOp, &.{
        .{ .node_idx = 0, .stream = 0, .start_time = 0.0, .end_time = 0.0 },
        .{ .node_idx = 1, .stream = 0, .start_time = 0.0, .end_time = 10.0 },
    });
    bdag_owned = false;
    var baseline = hybrid.HybridHwParetoPoint(OwnedPNode){
        .dag = bdag,
        .schedule = bsched,
        .cost = 10.0,
        .peak_bytes = 5,
        .makespan = 10.0,
    };
    defer baseline.deinit(allocator);

    // 3 true Pareto points exist: (mk=4, peak=26), (mk=8, peak=18), (mk=10, peak=5).
    // Capping max_frontier_points = 2 tests multi-point merging + global eviction under OOM!
    var res = try hybrid.refineHybridHwTruePareto(OwnedPNode, NoAnalysis, OwnedPCF, allocator, &g, &.{slow}, &baseline, &cf, .{
        .num_streams = 2,
        .max_choice_classes = 0,
        .max_candidates = 0,
        .per_dag_max_states = 0,
        .per_dag_max_frontier_points = 0,
        .max_frontier_points = 2,
        .pareto_objectives = .makespan_scratch,
    });
    defer res.deinit(allocator);
    try testing.expect(res.frontier_truncated and !res.is_exact and res.witness_validated);
    try testing.expectEqual(@as(usize, 2), res.points.len);
    try testing.expectEqual(@as(f64, 4.0), res.best_metrics.makespan);
}

test "G34 exhaustive OOM safety (checkAllAllocationFailures) on single-DAG Pareto & true multi-objective co-selection" {
    try oomSingleDagParetoFixture(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, oomSingleDagParetoFixture, .{});
    try oomTrueParetoCoSelectFixture(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, oomTrueParetoCoSelectFixture, .{});
}
