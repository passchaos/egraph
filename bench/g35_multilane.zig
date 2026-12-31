//! CPU-only G35 model benchmarks: heterogeneous engines, co-selection and certified symmetry.
const std = @import("std");
const eg = @import("egraph");
const A = std.mem.Allocator;
const Id = eg.Id;
const Node = struct {
    tag: u32,
    d: f64,
    b: u64 = 0,
    sb: u64 = 0,
    r: u32 = 0,
    sr: u32 = 0,
    lane_mask: u8 = 255,
    lane_durations: ?[8]f64 = null,
    kids: eg.language.SmallIds(4) = .{},
    pub fn children(self: *const @This()) []const Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.kids.sliceMut();
    }
};
const CF = struct {
    pub const Cost = f64;
    pub fn nodeCost(_: *const @This(), n: *const Node) f64 {
        return n.d;
    }
    pub fn outputBytes(_: *const @This(), n: *const Node) u64 {
        return n.b;
    }
    pub fn scratchBytes(_: *const @This(), n: *const Node) u64 {
        return n.sb;
    }
    pub fn outputRegs(_: *const @This(), n: *const Node) u32 {
        return n.r;
    }
    pub fn scratchRegs(_: *const @This(), n: *const Node) u32 {
        return n.sr;
    }
    pub fn streamMask(_: *const @This(), n: *const Node) u8 {
        return n.lane_mask;
    }
    pub fn laneMask(_: *const @This(), n: *const Node) u8 {
        return n.lane_mask;
    }
    pub fn laneDurations(_: *const @This(), n: *const Node) ?[8]f64 {
        return n.lane_durations;
    }
};
fn now() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}
fn dagOf(a: A, nodes: []const Node, roots: []const u32) !eg.DagExpr(Node) {
    var d = eg.DagExpr(Node){};
    errdefer d.deinit(a);
    try d.nodes.appendSlice(a, nodes);
    for (roots) |r| try d.roots.append(a, Id.fromIndex(r));
    return d;
}
fn engines(a: A) !eg.DagExpr(Node) {
    return dagOf(a, &.{
        .{ .tag = 0, .d = 8, .b = 65536, .r = 16, .lane_mask = 0b01000101, .lane_durations = .{ 8, 8, 2, 8, 8, 8, 2, 8 } }, // TMA, fallback TC lane
        .{ .tag = 1, .d = 8, .b = 65536, .r = 16, .lane_mask = 0b10001010, .lane_durations = .{ 8, 8, 8, 3, 8, 8, 8, 3 } }, // collective, fallback CUDA lane
        .{ .tag = 2, .d = 5, .b = 65536, .sb = 65536, .r = 32, .sr = 32, .lane_mask = 0b00010001, .kids = .init(&.{Id.fromIndex(0)}) }, // TensorCore
        .{ .tag = 3, .d = 4, .b = 32768, .sb = 32768, .r = 16, .sr = 16, .lane_mask = 0b00100010, .kids = .init(&.{Id.fromIndex(1)}) }, // CUDA
        .{ .tag = 4, .d = 6, .b = 8192, .r = 4, .lane_mask = 0b01000101, .lane_durations = .{ 6, 6, 1.5, 6, 6, 6, 1.5, 6 } }, // auxiliary DMA
        .{ .tag = 5, .d = 3, .b = 16384, .sb = 16384, .r = 8, .sr = 8, .lane_mask = 0b00100010, .kids = .init(&.{Id.fromIndex(4)}) },
        .{ .tag = 6, .d = 0, .b = 32768, .r = 8, .kids = .init(&.{ Id.fromIndex(2), Id.fromIndex(3) }) },
        .{ .tag = 7, .d = 0, .b = 16384, .r = 8, .kids = .init(&.{ Id.fromIndex(5), Id.fromIndex(6) }) },
    }, &.{7});
}
const Quality = struct {
    frontier: usize = 0,
    fits: usize = 0,
    min_mk: f64 = std.math.inf(f64),
    max_mk: f64 = 0,
    min_peak: u64 = std.math.maxInt(u64),
    min_regs: u32 = std.math.maxInt(u32),
    fast_peak: u64 = 0,
    fast_regs: u32 = 0,
    best228: f64 = std.math.inf(f64),
    fn add(self: *@This(), m: eg.HwScheduleMetrics) void {
        self.frontier += 1;
        if (m.makespan < self.min_mk) {
            self.fast_peak = m.peak_bytes;
            self.fast_regs = m.peak_regs;
        }
        self.min_mk = @min(self.min_mk, m.makespan);
        self.max_mk = @max(self.max_mk, m.makespan);
        self.min_peak = @min(self.min_peak, m.peak_bytes);
        self.min_regs = @min(self.min_regs, m.peak_regs);
        if (m.peak_bytes <= 228 * 1024) {
            self.fits += 1;
            self.best228 = @min(self.best228, m.makespan);
        }
    }
};
pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const cf = CF{};
    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, a);
    defer args.deinit();
    _ = args.next();
    const mode = args.next() orelse return error.MissingMode;
    const case = args.next() orelse return error.MissingCase;
    const legacy = std.mem.eql(u8, mode, "g34");
    const lanes: u8 = if (legacy) 2 else if (std.mem.eql(u8, mode, "g35_m8")) 8 else if (std.mem.eql(u8, mode, "g35_m4")) 4 else if (std.mem.eql(u8, case, "homogeneous-m8")) 8 else 4;
    const symmetric = !std.mem.eql(u8, mode, "sym_off");
    const cfg = eg.MultiLaneParetoConfig{ .num_lanes = lanes, .max_states = 0, .max_frontier_points = 0, .homogeneous_lane_groups = @splat(0), .enable_lane_symmetry = symmetric };
    var q = Quality{};
    var states: usize = 0;
    var cuts: usize = 0;
    var exact = false;
    var candidates: usize = 1;
    var elapsed: u64 = 0;
    if (std.mem.eql(u8, case, "four-engine") or std.mem.startsWith(u8, case, "homogeneous")) {
        var dag = if (std.mem.eql(u8, case, "four-engine")) try engines(a) else try dagOf(a, &.{
            .{ .tag = 0, .d = 2, .sb = 16384, .sr = 8 }, .{ .tag = 1, .d = 3, .sb = 32768, .sr = 16 }, .{ .tag = 2, .d = 1, .sb = 65536, .sr = 32 }, .{ .tag = 3, .d = 4, .sb = 8192, .sr = 4 },
        }, &.{ 0, 1, 2, 3 });
        defer dag.deinit(a);
        const start = now();
        if (legacy) {
            var r = try eg.solveFixedDagParetoSchedule(Node, CF, a, &dag, &cf, .{ .num_streams = 2, .max_states = 0, .max_frontier_points = 0 });
            defer r.deinit(a);
            elapsed = now() - start;
            for (r.points) |p| q.add(p.metrics);
            states = r.search_states;
            exact = r.is_exact;
        } else {
            var r = try eg.extractMultiLaneParetoOptimal(Node, CF, a, &dag, &cf, cfg);
            defer r.deinit(a);
            elapsed = now() - start;
            for (r.points) |p| q.add(p.metrics);
            states = r.search_states;
            cuts = r.pruned_symmetry;
            exact = r.is_exact;
        }
    } else if (std.mem.eql(u8, case, "choice-engines")) {
        var g = eg.EGraph(Node, eg.NoAnalysis).init(a);
        defer g.deinit();
        const input = try g.add(.{ .tag = 0, .d = 0 });
        const slow = try g.add(.{ .tag = 1, .d = 20, .b = 16384, .sb = 32768, .r = 16, .sr = 16, .lane_mask = 1, .kids = .init(&.{input}) });
        const fused = try g.add(.{ .tag = 2, .d = 14, .b = 16384, .sb = 65536, .r = 32, .sr = 32, .lane_mask = 1, .kids = .init(&.{input}) });
        _ = try g.union_(slow, fused);
        const dma = try g.add(.{ .tag = 3, .d = 8, .b = 32768, .r = 16, .lane_mask = 0b01000101, .lane_durations = .{ 8, 8, 3, 8, 8, 8, 3, 8 }, .kids = .init(&.{input}) });
        const tc = try g.add(.{ .tag = 4, .d = 6, .b = 16384, .sb = 131072, .r = 32, .sr = 32, .lane_mask = 0b00010001, .kids = .init(&.{dma}) });
        const cuda = try g.add(.{ .tag = 5, .d = 3, .b = 16384, .sb = 65536, .r = 8, .sr = 16, .lane_mask = 0b00100010, .kids = .init(&.{input}) });
        const join = try g.add(.{ .tag = 6, .d = 0, .b = 16384, .r = 8, .kids = .init(&.{ tc, cuda }) });
        _ = try g.union_(slow, join);
        _ = try g.rebuild();
        var dag = try dagOf(a, &.{ .{ .tag = 0, .d = 0 }, .{ .tag = 1, .d = 20, .b = 16384, .sb = 32768, .r = 16, .sr = 16, .lane_mask = 1, .kids = .init(&.{Id.fromIndex(0)}) } }, &.{1});
        defer dag.deinit(a);
        const ops = try a.dupe(eg.HybridHwOp, &.{ .{ .node_idx = 0, .stream = 0, .start_time = 0, .end_time = 0 }, .{ .node_idx = 1, .stream = 0, .start_time = 0, .end_time = 20 } });
        defer a.free(ops);
        const base = eg.HybridHwParetoPoint(Node){ .dag = dag, .schedule = ops, .cost = 20, .peak_bytes = 49152, .makespan = 20 };
        const start = now();
        var r = if (legacy) try eg.refineHybridHwTruePareto(Node, eg.NoAnalysis, CF, a, &g, &.{slow}, &base, &cf, .{ .num_streams = 2, .max_choice_classes = 0, .max_candidates = 0, .max_states_per_candidate = 0, .max_frontier_points = 0, .per_dag_max_frontier_points = 0 }) else try eg.refineHybridHwMultiLanePareto(Node, eg.NoAnalysis, CF, a, &g, &.{slow}, &base, &cf, .{ .scheduling = cfg, .max_choice_classes = 0, .max_candidates = 0, .max_frontier_points = 0 });
        defer r.deinit(a);
        elapsed = now() - start;
        for (r.points) |p| q.add(p.metrics);
        states = r.total_search_states;
        exact = r.is_exact;
        candidates = r.candidates_evaluated;
    } else return error.UnknownCase;
    if (!exact or q.frontier == 0) return error.IncompleteBenchmark;
    var cut_buffer: [32]u8 = undefined;
    const cut_text = if (std.mem.eql(u8, case, "choice-engines")) "na" else try std.fmt.bufPrint(&cut_buffer, "{d}", .{cuts});
    var buffer: [2048]u8 = undefined;
    var out = std.Io.File.stdout().writer(init.io, &buffer);
    try out.interface.print("case={s} mode={s} lanes={d} time_us={d:.1} frontier={d} min_mk={d:.1} max_mk={d:.1} fast_peak={d} fast_regs={d} min_peak={d} min_regs={d} fits228={d} best228={d:.1} states={d} symmetry_cuts={s} candidates={d} exact={}\n", .{ case, mode, lanes, @as(f64, @floatFromInt(elapsed)) / 1e3, q.frontier, q.min_mk, q.max_mk, q.fast_peak, q.fast_regs, q.min_peak, q.min_regs, q.fits, q.best228, states, cut_text, candidates, exact });
    try out.interface.flush();
}
