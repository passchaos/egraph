const std = @import("std");
const eg = @import("root.zig");
const t = std.testing;
const Id = eg.Id;
const A = std.mem.Allocator;
const Time = eg.extract_arena.Time;

const Node = struct {
    tag: u16,
    d: f64 = 1.0,
    lm: u8 = 0xff,
    ld: ?[8]f64 = null,
    b: u64 = 0,
    sb: u64 = 0,
    r: u32 = 0,
    sr: u32 = 0,
    alignment: u64 = 1,
    scratch_alignment: u64 = 1,
    in_place_input_mask: u64 = 0,
    kids: eg.SmallIds(4) = .{},

    pub fn children(self: *const @This()) []const Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.kids.sliceMut();
    }
    pub fn mapChildren(self: @This(), f: anytype) @This() {
        var out = self;
        for (out.kids.sliceMut()) |*c| c.* = f(c.*);
        return out;
    }
};

const CF = struct {
    pub fn nodeCost(_: @This(), n: *const Node) f64 {
        return n.d;
    }
    pub fn laneMask(_: @This(), n: *const Node) u8 {
        return n.lm;
    }
    pub fn laneDurations(_: @This(), n: *const Node) ?[8]f64 {
        return n.ld;
    }
    pub fn outputBytes(_: @This(), n: *const Node) u64 {
        return n.b;
    }
    pub fn scratchBytes(_: @This(), n: *const Node) u64 {
        return n.sb;
    }
    pub fn outputRegs(_: @This(), n: *const Node) u32 {
        return n.r;
    }
    pub fn scratchRegs(_: @This(), n: *const Node) u32 {
        return n.sr;
    }
    pub fn outputAlignment(_: @This(), n: *const Node) u64 {
        return n.alignment;
    }
    pub fn scratchAlignment(_: @This(), n: *const Node) u64 {
        return n.scratch_alignment;
    }
    pub fn inPlaceInputMask(_: @This(), n: *const Node) u64 {
        return n.in_place_input_mask;
    }
};

fn dagOf(a: A, nodes: []const Node, roots: []const u32) !eg.DagExpr(Node) {
    var d = eg.DagExpr(Node){};
    errdefer d.deinit(a);
    try d.nodes.appendSlice(a, nodes);
    for (roots) |r| try d.roots.append(a, Id.fromIndex(r));
    return d;
}

fn exactConfig() eg.ArenaScheduleConfig {
    return .{
        .num_lanes = 1,
        .max_plan_states = 0,
        .max_total_states = 0,
        .max_expansions = 0,
        .max_frontier_points = 0,
        .max_vertices = 12,
    };
}

/// Independent naive greedy first-fit aligned arena packer over a fixed topological order
/// (no in-place reuse, allocates each buffer at the lowest currently free aligned offset).
fn greedyFirstFitArenaBytes(dag: *const eg.DagExpr(Node), order: []const u32) u64 {
    const n = dag.nodes.items.len;
    var uses: [16]u32 = @splat(0);
    var pinned: [16]bool = @splat(false);
    for (dag.roots.items) |r| pinned[r.index()] = true;
    for (dag.nodes.items) |nd| {
        const kids = nd.children();
        for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) {
            uses[c.index()] += 1;
        };
    }
    var live: [16]bool = @splat(false);
    var off: [16]u64 = @splat(0);
    var sz: [16]u64 = @splat(0);
    var max_end: u64 = 0;

    for (order) |u_| {
        const u: usize = u_;
        const nd = dag.nodes.items[u];
        const al = nd.alignment;
        const asz = if (nd.b == 0) @as(u64, 0) else ((nd.b + al - 1) / al) * al;
        sz[u] = asz;
        if (asz > 0) {
            var cand: u64 = 0;
            while (true) {
                var clash = false;
                var next_cand = cand;
                for (0..n) |v| if (live[v] and sz[v] > 0) {
                    if (cand < off[v] + sz[v] and off[v] < cand + asz) {
                        clash = true;
                        const jumped = ((off[v] + sz[v] + al - 1) / al) * al;
                        if (jumped > next_cand) next_cand = jumped;
                    }
                };
                if (!clash) break;
                cand = next_cand;
            }
            off[u] = cand;
            max_end = @max(max_end, cand + asz);
        }
        live[u] = true;
        const kids = nd.children();
        for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) {
            const p = c.index();
            uses[p] -= 1;
            if (uses[p] == 0 and !pinned[p]) live[p] = false;
        };
        if (uses[u] == 0 and !pinned[u]) live[u] = false;
    }
    return max_end;
}

test "G39 exact arena placement strictly dominates first-fit, proves unavoidable 2D fragmentation, and zero-copy in-place reuse" {
    const a = t.allocator;
    const cf = CF{};

    // 1. Exact B&B strictly beats greedy first-fit on fragmented multi-size DAG:
    //    n0 (256 B) -> n1 (128 B) -> n3 (384 B, root), and n0 -> n2 (0 B, kills n0 before n3).
    //    Greedy first-fit places n0=[0,256), n1=[256,384), then n3(384B) cannot fit in [0,256) -> 768 B!
    //    Exact B&B places n1=[0,128), n0=[128,384), then n3=[128,512) -> 512 B == peak_live_bytes (0 frag)!
    {
        var d = try dagOf(a, &.{
            .{ .tag = 0, .d = 1, .b = 256, .alignment = 64 },
            .{ .tag = 1, .d = 1, .b = 128, .alignment = 64, .kids = .init(&.{Id.fromIndex(0)}) },
            .{ .tag = 2, .d = 1, .b = 0, .alignment = 1, .kids = .init(&.{ Id.fromIndex(0), Id.fromIndex(1) }) },
            .{ .tag = 3, .d = 1, .b = 384, .alignment = 64, .kids = .init(&.{ Id.fromIndex(1), Id.fromIndex(2) }) },
        }, &.{3});
        defer d.deinit(a);

        const ff = greedyFirstFitArenaBytes(&d, &.{ 0, 1, 2, 3 });
        try t.expectEqual(@as(u64, 768), ff);

        var cfg = exactConfig();
        cfg.allow_in_place = false;
        cfg.objectives = .arena_only;
        var res = try eg.extractArenaParetoOptimal(Node, CF, a, &d, &cf, cfg);
        defer res.deinit(a);
        try t.expect(res.is_exact and res.search_complete);
        try t.expectEqual(@as(usize, 1), res.points.len);
        const p = &res.points[0];
        try t.expectEqual(@as(u64, 512), p.metrics.arena_bytes);
        try t.expectEqual(@as(u64, 512), p.metrics.peak_live_bytes);
        try t.expectEqual(@as(u64, 0), p.metrics.fragmentation_bytes);
        try t.expect(p.metrics.arena_bytes < ff);
        _ = try eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, p, cfg);
    }

    // 2. Unavoidable 2D interval-graph + alignment fragmentation (`arena_bytes > peak_live_bytes`)
    //    vs zero-copy in-place reuse eliminating the fragmentation!
    //    n0 (128B, al=128) & n1 (64B, al=64) live at n2 (0B, kills n0);
    //    n1 (64B, al=64) & n3 (64B, al=64) live at n3 (kills n1);
    //    n3 (64B, al=64) & n4 (128B, al=128, root) live at n4!
    //    Without in-place: peak_live_bytes = 192 B, yet EVERY valid aligned placement needs 256 B (frag = 64 B)!
    //    With in-place on n3 (reusing n1 at [128, 192)): arena_bytes drops to 192 B (frag = 0 B)!
    {
        var d = try dagOf(a, &.{
            .{ .tag = 0, .d = 1, .b = 128, .alignment = 128 },
            .{ .tag = 1, .d = 1, .b = 64, .alignment = 64 },
            .{ .tag = 2, .d = 1, .b = 0, .alignment = 1, .kids = .init(&.{ Id.fromIndex(0), Id.fromIndex(1) }) },
            .{ .tag = 3, .d = 1, .b = 64, .alignment = 64, .in_place_input_mask = 0b01, .kids = .init(&.{ Id.fromIndex(1), Id.fromIndex(2) }) },
            .{ .tag = 4, .d = 1, .b = 128, .alignment = 128, .kids = .init(&.{Id.fromIndex(3)}) },
        }, &.{4});
        defer d.deinit(a);

        var cfg_no_ip = exactConfig();
        cfg_no_ip.allow_in_place = false;
        cfg_no_ip.objectives = .arena_only;
        var r_no = try eg.extractArenaParetoOptimal(Node, CF, a, &d, &cf, cfg_no_ip);
        defer r_no.deinit(a);
        try t.expect(r_no.is_exact);
        try t.expectEqual(@as(usize, 1), r_no.points.len);
        try t.expectEqual(@as(u64, 192), r_no.points[0].metrics.peak_live_bytes);
        try t.expectEqual(@as(u64, 256), r_no.points[0].metrics.arena_bytes);
        try t.expectEqual(@as(u64, 64), r_no.points[0].metrics.fragmentation_bytes);
        try t.expect(r_no.points[0].metrics.arena_bytes > r_no.points[0].metrics.peak_live_bytes);
        _ = try eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &r_no.points[0], cfg_no_ip);

        var cfg_ip = exactConfig();
        cfg_ip.allow_in_place = true;
        cfg_ip.objectives = .arena_only;
        var r_ip = try eg.extractArenaParetoOptimal(Node, CF, a, &d, &cf, cfg_ip);
        defer r_ip.deinit(a);
        try t.expect(r_ip.is_exact);
        try t.expectEqual(@as(usize, 1), r_ip.points.len);
        try t.expectEqual(@as(u64, 192), r_ip.points[0].metrics.arena_bytes);
        try t.expectEqual(@as(u64, 0), r_ip.points[0].metrics.fragmentation_bytes);
        try t.expectEqual(@as(u32, 1), r_ip.points[0].metrics.inplace_reuses);
        try t.expectEqual(@as(?usize, 1), r_ip.points[0].in_place_source_idx[3]);
        try t.expectEqual(r_ip.points[0].offsets[1], r_ip.points[0].offsets[3]);
        _ = try eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &r_ip.points[0], cfg_ip);
    }

    // 3. Zero-copy shrinking in-place chain cutting `arena_bytes` strictly BELOW non-in-place `peak_live_bytes`:
    //    n0 (256B, al=128) -> n1 (128B, al=64, in_place=0) -> n2 (64B, al=16, in_place=0) + n3 (128B, al=64)
    {
        var d = try dagOf(a, &.{
            .{ .tag = 0, .d = 1, .b = 256, .alignment = 128 },
            .{ .tag = 1, .d = 1, .b = 128, .alignment = 64, .in_place_input_mask = 1, .kids = .init(&.{Id.fromIndex(0)}) },
            .{ .tag = 2, .d = 1, .b = 128, .alignment = 64, .kids = .init(&.{Id.fromIndex(1)}) },
            .{ .tag = 3, .d = 1, .b = 64, .alignment = 16, .in_place_input_mask = 1, .kids = .init(&.{ Id.fromIndex(1), Id.fromIndex(2) }) },
        }, &.{3});
        defer d.deinit(a);

        var cfg_no = exactConfig();
        cfg_no.allow_in_place = false;
        cfg_no.objectives = .arena_only;
        var r_no = try eg.extractArenaParetoOptimal(Node, CF, a, &d, &cf, cfg_no);
        defer r_no.deinit(a);
        const non_inplace_peak = r_no.points[0].metrics.peak_live_bytes;
        try t.expectEqual(@as(u64, 384), non_inplace_peak);

        var cfg_yes = exactConfig();
        cfg_yes.allow_in_place = true;
        cfg_yes.objectives = .arena_only;
        var r_yes = try eg.extractArenaParetoOptimal(Node, CF, a, &d, &cf, cfg_yes);
        defer r_yes.deinit(a);
        try t.expectEqual(@as(u64, 256), r_yes.points[0].metrics.arena_bytes);
        try t.expect(r_yes.points[0].metrics.arena_bytes < non_inplace_peak);
        try t.expectEqual(@as(u32, 2), r_yes.points[0].metrics.inplace_reuses);
        try t.expectEqual(@as(?usize, 0), r_yes.points[0].in_place_source_idx[1]);
        try t.expectEqual(@as(?usize, 1), r_yes.points[0].in_place_source_idx[3]);
        // n2(128B) fits inside the shrunk tail [128, 256) after n1 shrinks n0 from 256B -> 128B!
        _ = try eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &r_yes.points[0], cfg_yes);
    }
}

test "G39 Pareto trade-offs across all 4 objective modes and fixed-schedule placement" {
    const a = t.allocator;
    const cf = CF{};

    // 2-lane fork-join:
    //   n0 (128B, d=1, r=4) feeds BOTH n1 (128B, d=4, r=4, in_place_mask=1) and n2 (64B, d=4, r=8, no in-place).
    //   n3 (64B, d=1, r=2, root) consumes n1 and n2.
    //   - Parallel (2 lanes): n1 & n2 run together [1..5] -> makespan = 6, n1 CANNOT reuse n0 -> arena = 320 B, regs = 16!
    //   - Sequential (n2 [1..5] then n1 [5..9]): n0 dies on n1 -> n1 reuses n0 -> makespan = 10, arena = 192 B, regs = 12!
    var d = try dagOf(a, &.{
        .{ .tag = 0, .d = 1, .b = 128, .r = 4, .alignment = 64 },
        .{ .tag = 1, .d = 4, .b = 128, .r = 4, .alignment = 64, .in_place_input_mask = 1, .kids = .init(&.{Id.fromIndex(0)}) },
        .{ .tag = 2, .d = 4, .b = 64, .r = 8, .alignment = 64, .kids = .init(&.{Id.fromIndex(0)}) },
        .{ .tag = 3, .d = 1, .b = 64, .r = 2, .alignment = 64, .kids = .init(&.{ Id.fromIndex(1), Id.fromIndex(2) }) },
    }, &.{3});
    defer d.deinit(a);

    var cfg = exactConfig();
    cfg.num_lanes = 2;

    // 1. makespan_arena: retains BOTH parallel (mk=6, arena=320) and sequential in-place (mk=10, arena=192)!
    cfg.objectives = .makespan_arena;
    var r_ma = try eg.extractArenaParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer r_ma.deinit(a);
    try t.expect(r_ma.is_exact);
    try t.expectEqual(@as(usize, 2), r_ma.points.len);
    try t.expectEqual(@as(f64, 6.0), r_ma.points[0].metrics.base.makespan);
    try t.expectEqual(@as(u64, 320), r_ma.points[0].metrics.arena_bytes);
    try t.expectEqual(@as(u32, 0), r_ma.points[0].metrics.inplace_reuses);
    try t.expectEqual(@as(f64, 10.0), r_ma.points[1].metrics.base.makespan);
    try t.expectEqual(@as(u64, 256), r_ma.points[1].metrics.arena_bytes);
    try t.expectEqual(@as(u32, 1), r_ma.points[1].metrics.inplace_reuses);

    // 2. arena_only: collapses to the single minimum-arena solution (256 B, mk=10)!
    cfg.objectives = .arena_only;
    var r_ao = try eg.extractArenaParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer r_ao.deinit(a);
    try t.expect(r_ao.is_exact);
    try t.expectEqual(@as(usize, 1), r_ao.points.len);
    try t.expectEqual(@as(u64, 256), r_ao.points[0].metrics.arena_bytes);

    // 3. makespan_arena_regs & makespan_arena_inplace:
    for ([_]eg.ArenaParetoObjectives{ .makespan_arena_regs, .makespan_arena_inplace }) |obj| {
        cfg.objectives = obj;
        var rr = try eg.extractArenaParetoOptimal(Node, CF, a, &d, &cf, cfg);
        defer rr.deinit(a);
        try t.expect(rr.is_exact);
        try t.expect(rr.points.len >= 2);
        for (rr.points) |*p| _ = try eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, p, cfg);
    }

    // 4. Fixed-schedule placement (`extractArenaPlacementForSchedule`) on the sequential schedule!
    const t0 = try eg.extract_arena.timeUnits(0.0);
    const t1 = try eg.extract_arena.timeUnits(1.0);
    const t5 = try eg.extract_arena.timeUnits(5.0);
    const t9 = try eg.extract_arena.timeUnits(9.0);
    const t10 = try eg.extract_arena.timeUnits(10.0);
    cfg.objectives = .arena_only;
    var r_fix = try eg.extractArenaPlacementForSchedule(
        Node,
        CF,
        a,
        &d,
        &cf,
        &.{ t0, t5, t1, t9 },
        &.{ t1, t9, t5, t10 },
        &.{ 0, 0, 0, 0 },
        &.{ 0, 2, 1, 3 },
        cfg,
    );
    defer r_fix.deinit(a);
    try t.expect(r_fix.is_exact);
    try t.expectEqual(@as(usize, 1), r_fix.points.len);
    try t.expectEqual(@as(u64, 256), r_fix.points[0].metrics.arena_bytes);
    try t.expectEqual(@as(?usize, 0), r_fix.points[0].in_place_source_idx[1]);
    _ = try eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &r_fix.points[0], cfg);
}

// ============================================================================
// Independent clean-room unpruned brute-force oracle (`u2304` timestamps,
// independent interference-graph brute-force offset search, zero shared logic)
// ============================================================================
const OracleTime = u2304;

fn oracleUnits(v: f64) OracleTime {
    const bits: u64 = @bitCast(v);
    const e = (bits >> 52) & 0x7ff;
    const mant = bits & 0x000f_ffff_ffff_ffff;
    const sig: u64 = if (e == 0) mant else mant | (@as(u64, 1) << 52);
    const shift: u12 = if (e == 0) 0 else @intCast(e - 1);
    return @as(OracleTime, sig) << shift;
}

fn oracleFloat(units: OracleTime) f64 {
    if (units == 0) return 0.0;
    const bit_len: usize = 2304 - @as(usize, @intCast(@clz(units)));
    if (bit_len <= 52) return @bitCast(@as(u64, @intCast(units)));
    var shift: u12 = @intCast(bit_len - 53);
    var sig: u64 = @intCast(units >> shift);
    if (shift > 0) {
        const rem = units - (@as(OracleTime, sig) << shift);
        const half = @as(OracleTime, 1) << (shift - 1);
        if (rem > half or (rem == half and (sig & 1) != 0)) sig += 1;
    }
    if (sig == @as(u64, 1) << 53) {
        sig >>= 1;
        shift += 1;
    }
    const e: u64 = @as(u64, shift) + 1;
    return @bitCast((e << 52) | (sig & 0x000f_ffff_ffff_ffff));
}

fn oracleAlignUp(x: u64, al: u64) u64 {
    if (x == 0) return 0;
    return ((x + al - 1) / al) * al;
}

const OracleMetrics = struct {
    makespan: f64,
    cost: f64,
    arena_bytes: u64,
    peak_live_bytes: u64,
    fragmentation_bytes: u64,
    inplace_reuses: u32,
    peak_regs: u32,
    peak_live_values: u32,
    sync_events: u32,
};

fn oracleBetter(a: OracleMetrics, b: OracleMetrics) bool {
    if (a.makespan != b.makespan) return a.makespan < b.makespan;
    if (a.arena_bytes != b.arena_bytes) return a.arena_bytes < b.arena_bytes;
    if (a.peak_live_bytes != b.peak_live_bytes) return a.peak_live_bytes < b.peak_live_bytes;
    if (a.fragmentation_bytes != b.fragmentation_bytes) return a.fragmentation_bytes < b.fragmentation_bytes;
    if (a.inplace_reuses != b.inplace_reuses) return a.inplace_reuses > b.inplace_reuses;
    if (a.cost != b.cost) return a.cost < b.cost;
    if (a.peak_regs != b.peak_regs) return a.peak_regs < b.peak_regs;
    if (a.peak_live_values != b.peak_live_values) return a.peak_live_values < b.peak_live_values;
    return a.sync_events < b.sync_events;
}

fn oracleDomOrTie(obj: eg.ArenaParetoObjectives, a: OracleMetrics, b: OracleMetrics) bool {
    const weak = switch (obj) {
        .makespan_arena => a.makespan <= b.makespan and a.arena_bytes <= b.arena_bytes,
        .makespan_arena_inplace => a.makespan <= b.makespan and a.arena_bytes <= b.arena_bytes and a.inplace_reuses >= b.inplace_reuses,
        .makespan_arena_regs => a.makespan <= b.makespan and a.arena_bytes <= b.arena_bytes and a.peak_regs <= b.peak_regs,
        .arena_only => a.arena_bytes <= b.arena_bytes,
    };
    if (!weak) return false;
    const eq = switch (obj) {
        .makespan_arena => a.makespan == b.makespan and a.arena_bytes == b.arena_bytes,
        .makespan_arena_inplace => a.makespan == b.makespan and a.arena_bytes == b.arena_bytes and a.inplace_reuses == b.inplace_reuses,
        .makespan_arena_regs => a.makespan == b.makespan and a.arena_bytes == b.arena_bytes and a.peak_regs == b.peak_regs,
        .arena_only => a.arena_bytes == b.arena_bytes,
    };
    if (!eq) return true;
    return !oracleBetter(b, a);
}

/// Independent brute-force contiguous aligned offset search over all integer multiples
/// of each object's alignment (`0, align, 2*align, ...`) up to the budget/best cap!
/// Zero orientation logic, zero reachability closure — pure brute-force ground truth.
fn oracleBruteForceArena(
    n: usize,
    dag: *const eg.DagExpr(Node),
    starts: []const OracleTime,
    ends: []const OracleTime,
    order: []const u32,
    in_place: []const ?usize,
    arena_budget: u64,
) ?u64 {
    var out_sz: [8]u64 = @splat(0);
    var scr_sz: [8]u64 = @splat(0);
    var out_al: [8]u64 = @splat(1);
    var scr_al: [8]u64 = @splat(1);
    for (0..n) |u| {
        out_al[u] = dag.nodes.items[u].alignment;
        scr_al[u] = dag.nodes.items[u].scratch_alignment;
        out_sz[u] = oracleAlignUp(dag.nodes.items[u].b, out_al[u]);
        scr_sz[u] = oracleAlignUp(dag.nodes.items[u].sb, scr_al[u]);
    }

    // Build objects (in-place chains share one offset variable).
    var out_obj: [8]u8 = @splat(255);
    var scr_obj: [8]u8 = @splat(255);
    var obj_al: [16]u64 = @splat(1);
    var obj_max: [16]u64 = @splat(0);
    var k: usize = 0;
    for (order) |u_| {
        const u: usize = u_;
        if (out_sz[u] > 0) {
            if (in_place[u]) |p| {
                out_obj[u] = out_obj[p];
            } else {
                out_obj[u] = @intCast(k);
                obj_al[k] = out_al[u];
                obj_max[k] = out_sz[u];
                k += 1;
            }
        }
        if (scr_sz[u] > 0) {
            scr_obj[u] = @intCast(k);
            obj_al[k] = scr_al[u];
            obj_max[k] = scr_sz[u];
            k += 1;
        }
    }
    if (k == 0) return 0;

    // Replay timeline to collect exact pairwise conflict sizes `cd[a][b]`.
    var cd: [16][16]u64 = @splat(@splat(0));
    var uses: [8]u32 = @splat(0);
    var pinned: [8]bool = @splat(false);
    for (dag.roots.items) |r| pinned[r.index()] = true;
    for (0..n) |u| {
        const kids = dag.nodes.items[u].children();
        for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) {
            uses[c.index()] += 1;
        };
    }
    var times: [16]OracleTime = undefined;
    for (0..n) |u| {
        times[2 * u] = starts[u];
        times[2 * u + 1] = ends[u];
    }
    std.mem.sort(OracleTime, times[0 .. 2 * n], {}, std.sort.asc(OracleTime));

    var st: [8]u8 = @splat(0);
    var lout: [8]bool = @splat(false);
    var run: [8]bool = @splat(false);
    for (times[0 .. 2 * n], 0..) |tm, idx| {
        if (idx > 0 and tm == times[idx - 1]) continue;
        for (0..n) |u| if (st[u] == 1 and ends[u] == tm) {
            st[u] = 2;
            run[u] = false;
            const kids = dag.nodes.items[u].children();
            for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) {
                const p = c.index();
                uses[p] -= 1;
                if (uses[p] == 0 and !pinned[p]) lout[p] = false;
            };
            if (uses[u] == 0 and !pinned[u]) lout[u] = false;
        };
        for (order) |u_| if (starts[u_] == tm) {
            const u: usize = u_;
            const uo = out_obj[u];
            const us = scr_obj[u];
            for (0..n) |v| {
                if (lout[v] and uo != 255 and out_obj[v] != 255 and uo != out_obj[v]) {
                    cd[uo][out_obj[v]] = @max(cd[uo][out_obj[v]], out_sz[u]);
                    cd[out_obj[v]][uo] = @max(cd[out_obj[v]][uo], out_sz[v]);
                }
                if (run[v] and uo != 255 and scr_obj[v] != 255 and uo != scr_obj[v]) {
                    cd[uo][scr_obj[v]] = @max(cd[uo][scr_obj[v]], out_sz[u]);
                    cd[scr_obj[v]][uo] = @max(cd[scr_obj[v]][uo], scr_sz[v]);
                }
                if (lout[v] and us != 255 and out_obj[v] != 255 and us != out_obj[v]) {
                    cd[us][out_obj[v]] = @max(cd[us][out_obj[v]], scr_sz[u]);
                    cd[out_obj[v]][us] = @max(cd[out_obj[v]][us], out_sz[v]);
                }
                if (run[v] and us != 255 and scr_obj[v] != 255 and us != scr_obj[v]) {
                    cd[us][scr_obj[v]] = @max(cd[us][scr_obj[v]], scr_sz[u]);
                    cd[scr_obj[v]][us] = @max(cd[scr_obj[v]][us], scr_sz[v]);
                }
            }
            if (uo != 255 and us != 255 and uo != us) {
                cd[uo][us] = @max(cd[uo][us], out_sz[u]);
                cd[us][uo] = @max(cd[us][uo], scr_sz[u]);
            }
            st[u] = 1;
            lout[u] = true;
            run[u] = true;
            if (ends[u] == tm) {
                st[u] = 2;
                run[u] = false;
                const kids = dag.nodes.items[u].children();
                for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) {
                    const p = c.index();
                    uses[p] -= 1;
                    if (uses[p] == 0 and !pinned[p]) lout[p] = false;
                };
                if (uses[u] == 0 and !pinned[u]) lout[u] = false;
            }
        };
    }

    // Pure brute-force DFS over ALL aligned grid offsets `0, al, 2*al, ...` (with step gcd of alignments)!
    var sum_bound: u64 = 0;
    for (0..k) |i| sum_bound += obj_max[i] + obj_al[i];
    const limit: u64 = @min(arena_budget, sum_bound);

    const BF = struct {
        k: usize,
        al: *const [16]u64,
        msz: *const [16]u64,
        cd: *const [16][16]u64,
        best: u64,
        found: bool = false,
        off: [16]u64 = @splat(0),

        fn dfs(self: *@This(), idx: usize, cur_max: u64) void {
            if (self.found and cur_max >= self.best) return;
            if (cur_max > self.best) return;
            if (idx == self.k) {
                self.best = cur_max;
                self.found = true;
                return;
            }
            const step = self.al[idx];
            const sz = self.msz[idx];
            var x: u64 = 0;
            while (x + sz <= self.best and (!self.found or x + sz < self.best)) : (x += step) {
                var ok = true;
                for (0..idx) |j| {
                    const dij = self.cd[idx][j];
                    const dji = self.cd[j][idx];
                    if (dij > 0 or dji > 0) {
                        const i_below_j = (x + dij <= self.off[j]);
                        const j_below_i = (self.off[j] + dji <= x);
                        if (!i_below_j and !j_below_i) {
                            ok = false;
                            break;
                        }
                    }
                }
                if (!ok) continue;
                self.off[idx] = x;
                self.dfs(idx + 1, @max(cur_max, x + sz));
            }
        }
    };
    var bf = BF{ .k = k, .al = &obj_al, .msz = &obj_max, .cd = &cd, .best = limit };
    bf.dfs(0, 0);
    return if (bf.found) bf.best else null;
}

fn oracleSolve(
    a: A,
    dag: *const eg.DagExpr(Node),
    cfg: eg.ArenaScheduleConfig,
) ![]OracleMetrics {
    const n = dag.nodes.items.len;
    var pinned: [8]bool = @splat(false);
    for (dag.roots.items) |r| pinned[r.index()] = true;
    var init_uses: [8]u32 = @splat(0);
    for (0..n) |u| {
        const kids = dag.nodes.items[u].children();
        for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) {
            init_uses[c.index()] += 1;
        };
    }

    const OState = struct {
        st: [8]u8 = @splat(0),
        starts: [8]OracleTime = @splat(0),
        ends: [8]OracleTime = @splat(0),
        lanes: [8]u8 = @splat(0),
        uses: [8]u32 = @splat(0),
        order: [8]u32 = @splat(0),
        ip: [8]?usize = @splat(null),
        started: usize = 0,
        done: usize = 0,
        now: OracleTime = 0,
        pos_phase: bool = false,
        lb: u64 = 0,
        lr: u32 = 0,
        lv: u32 = 0,
        pb: u64 = 0,
        pr: u32 = 0,
        pv: u32 = 0,
        ev: u32 = 0,
        reuses: u32 = 0,
    };

    const Env = struct {
        a: A,
        dag: *const eg.DagExpr(Node),
        cfg: eg.ArenaScheduleConfig,
        pinned: [8]bool,
        out_sz: [8]u64,
        scr_sz: [8]u64,
        pts: std.ArrayList(OracleMetrics) = .empty,

        fn finish(self: *const @This(), s: *OState, u: usize) void {
            s.st[u] = 2;
            s.done += 1;
            s.lb -= self.scr_sz[u];
            s.lr -= self.dag.nodes.items[u].sr;
            const kids = self.dag.nodes.items[u].children();
            for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) {
                const p = c.index();
                s.uses[p] -= 1;
                if (s.uses[p] == 0 and !self.pinned[p]) {
                    s.lr -= self.dag.nodes.items[p].r;
                    s.lv -= 1;
                    if (s.ip[u] != null and s.ip[u].? == p) {
                        s.lb -= (self.out_sz[p] - self.out_sz[u]);
                    } else {
                        s.lb -= self.out_sz[p];
                    }
                }
            };
            if (s.uses[u] == 0 and !self.pinned[u]) {
                s.lb -= self.out_sz[u];
                s.lr -= self.dag.nodes.items[u].r;
                s.lv -= 1;
            }
        }

        fn dfs(self: *@This(), s: OState) !void {
            const nn = self.dag.nodes.items.len;
            if (s.done == nn) {
                var cost: OracleTime = 0;
                for (0..nn) |u| {
                    const nd = self.dag.nodes.items[u];
                    const d = if (nd.ld) |ds| ds[s.lanes[u]] else nd.d;
                    cost += oracleUnits(d);
                    const kids = nd.children();
                    for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null) {
                        const v = c.index();
                        const delay = try self.cfg.transfers.transferLatency(s.lanes[v], s.lanes[u], self.dag.nodes.items[v].b);
                        cost += oracleUnits(delay);
                    };
                }
                const mk = oracleFloat(s.now);
                if (self.cfg.makespan_budget) |mb| if (mk > mb) return;
                const arena_b = oracleBruteForceArena(nn, self.dag, s.starts[0..nn], s.ends[0..nn], s.order[0..nn], s.ip[0..nn], self.cfg.arena_budget) orelse return;
                if (arena_b > self.cfg.arena_budget) return;
                const om = OracleMetrics{
                    .makespan = mk,
                    .cost = oracleFloat(cost),
                    .arena_bytes = arena_b,
                    .peak_live_bytes = s.pb,
                    .fragmentation_bytes = arena_b - s.pb,
                    .inplace_reuses = s.reuses,
                    .peak_regs = s.pr,
                    .peak_live_values = s.pv,
                    .sync_events = s.ev,
                };
                for (self.pts.items) |p| if (oracleDomOrTie(self.cfg.objectives, p, om)) return;
                var keep: usize = 0;
                for (self.pts.items) |p| {
                    if (!oracleDomOrTie(self.cfg.objectives, om, p)) {
                        self.pts.items[keep] = p;
                        keep += 1;
                    }
                }
                self.pts.items.len = keep;
                try self.pts.append(self.a, om);
                return;
            }

            // Branch 1: launch ready ops with every legal (lane, in_place_choice) pair!
            for (0..nn) |u| {
                if (s.st[u] != 0) continue;
                const nd = self.dag.nodes.items[u];
                const kids = nd.children();
                var deps_ok = true;
                for (kids) |c| if (s.st[c.index()] != 2) {
                    deps_ok = false;
                    break;
                };
                if (!deps_ok) continue;

                const all_mask: u8 = @intCast((@as(u16, 1) << @as(u4, @intCast(self.cfg.num_lanes))) - 1);
                const eff_lm = nd.lm & all_mask;
                for (0..self.cfg.num_lanes) |l_| {
                    const l: u8 = @intCast(l_);
                    if ((eff_lm & (@as(u8, 1) << @as(u3, @intCast(l)))) == 0) continue;
                    var occ = false;
                    for (0..nn) |v| if (s.st[v] == 1 and s.lanes[v] == l) {
                        occ = true;
                        break;
                    };
                    if (occ) continue;
                    var arr: OracleTime = 0;
                    for (kids) |c| {
                        const v = c.index();
                        const delay = try self.cfg.transfers.transferLatency(s.lanes[v], l, self.dag.nodes.items[v].b);
                        arr = @max(arr, s.ends[v] + oracleUnits(delay));
                    }
                    if (arr > s.now) continue;
                    const dur = oracleUnits(if (nd.ld) |ds| ds[l] else nd.d);
                    if (dur == 0 and s.pos_phase) continue;

                    // Collect legal in-place options: `null` PLUS every eligible dying operand.
                    var ip_opts: [5]?usize = undefined;
                    var ip_len: usize = 0;
                    ip_opts[ip_len] = null;
                    ip_len += 1;
                    if (self.cfg.allow_in_place and nd.in_place_input_mask != 0 and self.out_sz[u] > 0) {
                        for (kids, 0..) |c, ci| {
                            if (ci >= 64) break;
                            if ((nd.in_place_input_mask & (@as(u64, 1) << @as(u6, @intCast(ci)))) == 0) continue;
                            const p = c.index();
                            if (self.pinned[p] or s.uses[p] != 1) continue;
                            var dup: usize = 0;
                            for (kids) |c2| if (c2.index() == p) {
                                dup += 1;
                            };
                            if (dup != 1) continue;
                            if (self.out_sz[p] < self.out_sz[u]) continue;
                            if (self.dag.nodes.items[p].alignment < nd.alignment) continue;
                            ip_opts[ip_len] = p;
                            ip_len += 1;
                        }
                    }

                    for (ip_opts[0..ip_len]) |chosen_ip| {
                        const add_out = if (chosen_ip != null) @as(u64, 0) else self.out_sz[u];
                        const nb: u128 = @as(u128, s.lb) + add_out + self.scr_sz[u];
                        const nr: u64 = @as(u64, s.lr) + nd.r + nd.sr;
                        const nv: u64 = @as(u64, s.lv) + 1;
                        if (nb > self.cfg.arena_budget or nb > self.cfg.memory_budget or nr > self.cfg.register_budget or nv > self.cfg.max_live_values) continue;

                        var q = s;
                        if (self.cfg.transfers.active()) {
                            for (kids, 0..) |c, i| if (std.mem.indexOfScalar(Id, kids[0..i], c) == null and s.lanes[c.index()] != l) {
                                q.ev += 1;
                            };
                        }
                        if (self.cfg.transfers.max_sync_events) |cap| if (q.ev > cap) continue;
                        q.st[u] = 1;
                        q.starts[u] = s.now;
                        q.ends[u] = s.now + dur;
                        q.lanes[u] = l;
                        q.order[q.started] = @intCast(u);
                        q.started += 1;
                        q.ip[u] = chosen_ip;
                        if (chosen_ip != null) q.reuses += 1;
                        q.lb = @intCast(nb);
                        q.lr = @intCast(nr);
                        q.lv = @intCast(nv);
                        q.pb = @max(q.pb, q.lb);
                        q.pr = @max(q.pr, q.lr);
                        q.pv = @max(q.pv, q.lv);
                        if (dur == 0) self.finish(&q, u) else q.pos_phase = true;
                        try self.dfs(q);
                    }
                }
            }

            // Branch 2: advance time to next completion or transfer arrival.
            var next: ?OracleTime = null;
            for (0..nn) |u| {
                if (s.st[u] == 1) next = if (next) |o| @min(o, s.ends[u]) else s.ends[u];
                if (s.st[u] == 0) {
                    const nd = self.dag.nodes.items[u];
                    var deps_ok = true;
                    for (nd.children()) |c| if (s.st[c.index()] != 2) {
                        deps_ok = false;
                        break;
                    };
                    if (!deps_ok) continue;
                    const all_mask: u8 = @intCast((@as(u16, 1) << @as(u4, @intCast(self.cfg.num_lanes))) - 1);
                    for (0..self.cfg.num_lanes) |l_| {
                        const l: u8 = @intCast(l_);
                        if (((nd.lm & all_mask) & (@as(u8, 1) << @as(u3, @intCast(l)))) == 0) continue;
                        var arr: OracleTime = 0;
                        for (nd.children()) |c| {
                            const v = c.index();
                            const delay = try self.cfg.transfers.transferLatency(s.lanes[v], l, self.dag.nodes.items[v].b);
                            arr = @max(arr, s.ends[v] + oracleUnits(delay));
                        }
                        if (arr > s.now) next = if (next) |o| @min(o, arr) else arr;
                    }
                }
            }
            if (next) |tm| {
                var q = s;
                q.now = tm;
                q.pos_phase = false;
                for (0..nn) |u| if (q.st[u] == 1 and q.ends[u] == tm) self.finish(&q, u);
                try self.dfs(q);
            }
        }
    };

    var out_sz: [8]u64 = @splat(0);
    var scr_sz: [8]u64 = @splat(0);
    for (0..n) |u| {
        out_sz[u] = oracleAlignUp(dag.nodes.items[u].b, dag.nodes.items[u].alignment);
        scr_sz[u] = oracleAlignUp(dag.nodes.items[u].sb, dag.nodes.items[u].scratch_alignment);
    }
    var env = Env{ .a = a, .dag = dag, .cfg = cfg, .pinned = pinned, .out_sz = out_sz, .scr_sz = scr_sz };
    errdefer env.pts.deinit(a);
    var s0 = OState{};
    s0.uses = init_uses;
    try env.dfs(s0);
    std.mem.sort(OracleMetrics, env.pts.items, {}, struct {
        fn lt(_: void, x: OracleMetrics, y: OracleMetrics) bool {
            return oracleBetter(x, y);
        }
    }.lt);
    return env.pts.toOwnedSlice(a);
}

test "G39 clean-room unpruned brute-force oracle across 48 multi-lane DAGs (M=1..8, alignments, in-place, multi-roots, zero-duration, repeated operands, transfers)" {
    const a = t.allocator;
    const cf = CF{};
    var prng = std.Random.DefaultPrng.init(0x39_0000_2027);
    const rng = prng.random();

    const aligns = [_]u64{ 1, 2, 4, 8 };
    const objs = [_]eg.ArenaParetoObjectives{ .makespan_arena, .makespan_arena_inplace, .makespan_arena_regs, .arena_only };

    var solves: usize = 0;
    for (0..48) |case_idx| {
        const n: usize = 3 + (case_idx % 3); // 3..5 nodes for fast exhaustive grid brute-force
        const num_lanes: u8 = @intCast(1 + (case_idx % 8)); // Covers ALL M = 1..8!

        var nodes_buf: [5]Node = undefined;
        for (0..n) |u| {
            var kbuf: [4]Id = undefined;
            var klen: usize = 0;
            if (u > 0) {
                if (case_idx % 6 == 0 and u == n - 1) {
                    // Explicit repeated-operand case `op(0, 0)`!
                    kbuf[0] = Id.fromIndex(0);
                    kbuf[1] = Id.fromIndex(0);
                    klen = 2;
                } else {
                    const deg = rng.uintLessThan(usize, @min(u, 2) + 1);
                    for (0..deg) |_| {
                        kbuf[klen] = Id.fromIndex(@intCast(rng.uintLessThan(usize, u)));
                        klen += 1;
                    }
                    if (deg == 0 and u == n - 1) {
                        kbuf[klen] = Id.fromIndex(@intCast(u - 1));
                        klen += 1;
                    }
                }
            }
            const kids = eg.SmallIds(4).init(kbuf[0..klen]);
            const dur: f64 = if (case_idx % 5 == 0 and u == 1)
                0.0 // Explicit zero-duration task!
            else if (case_idx % 4 == 0)
                @as(f64, @floatFromInt(1 + rng.uintLessThan(u32, 3))) * 0.25 // Decimal latency!
            else
                @as(f64, @floatFromInt(1 + rng.uintLessThan(u32, 3)));

            // Keep lane masks tight (1-2 lanes per node across 0..M-1) so unpruned oracle stays fast across ALL M=1..8!
            const l0 = rng.uintLessThan(u8, num_lanes);
            const l1 = if (case_idx % 3 == 0) rng.uintLessThan(u8, num_lanes) else l0;
            const lm: u8 = (@as(u8, 1) << @as(u3, @intCast(l0))) | (@as(u8, 1) << @as(u3, @intCast(l1)));
            const al = aligns[rng.uintLessThan(usize, aligns.len)];
            const sal = aligns[rng.uintLessThan(usize, aligns.len)];
            const raw_b: u64 = rng.uintLessThan(u64, 10);
            const raw_sb: u64 = if (rng.uintLessThan(u32, 3) == 0) rng.uintLessThan(u64, 5) else 0;
            const ip_mask: u64 = if (kids.len > 0 and rng.boolean()) (1 + rng.uintLessThan(u64, 3)) else 0;
            nodes_buf[u] = .{
                .tag = @intCast(u),
                .d = dur,
                .lm = lm,
                .b = raw_b,
                .sb = raw_sb,
                .r = rng.uintLessThan(u32, 5),
                .sr = if (raw_sb > 0) rng.uintLessThan(u32, 3) else 0,
                .alignment = al,
                .scratch_alignment = sal,
                .in_place_input_mask = ip_mask,
                .kids = kids,
            };
        }

        var roots_buf: [2]u32 = undefined;
        var rlen: usize = 1;
        roots_buf[0] = @intCast(n - 1);
        if (case_idx % 7 == 0 and n >= 3) {
            // Explicit multi-root DAG!
            roots_buf[1] = 0;
            rlen = 2;
        }
        var d = try dagOf(a, nodes_buf[0..n], roots_buf[0..rlen]);
        defer d.deinit(a);

        var cfg = exactConfig();
        cfg.num_lanes = num_lanes;
        cfg.objectives = objs[case_idx % objs.len];
        cfg.allow_in_place = (case_idx % 9 != 8);
        if (case_idx % 3 == 0 and num_lanes >= 2) {
            // Active inter-lane transfers & sync cap!
            for (0..num_lanes) |i| for (0..num_lanes) |j| if (i != j) {
                cfg.transfers.inter_lane_latency[i][j] = 0.5;
            };
            cfg.transfers.bytes_per_byte = 0.125;
            if (case_idx % 6 == 0) cfg.transfers.max_sync_events = 2;
        }
        if (case_idx % 4 == 1) cfg.arena_budget = 24;

        const oracle_pts = try oracleSolve(a, &d, cfg);
        defer a.free(oracle_pts);

        // Compare BOTH pruned (`enable_dominance_pruning = true`) and unpruned (`false`) against clean-room oracle!
        for ([_]bool{ true, false }) |prune| {
            var run_cfg = cfg;
            run_cfg.enable_dominance_pruning = prune;
            var res = try eg.extractArenaParetoOptimal(Node, CF, a, &d, &cf, run_cfg);
            defer res.deinit(a);
            try t.expect(res.is_exact and res.search_complete and !res.hit_limit);
            try t.expectEqual(oracle_pts.len, res.points.len);
            for (oracle_pts, res.points) |op, *wp| {
                const ver = try eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, wp, run_cfg);
                try t.expectEqual(@as(u64, @bitCast(op.makespan)), @as(u64, @bitCast(ver.base.makespan)));
                try t.expectEqual(@as(u64, @bitCast(op.cost)), @as(u64, @bitCast(ver.base.cost)));
                try t.expectEqual(op.arena_bytes, ver.arena_bytes);
                try t.expectEqual(op.peak_live_bytes, ver.peak_live_bytes);
                try t.expectEqual(op.fragmentation_bytes, ver.fragmentation_bytes);
                try t.expectEqual(op.inplace_reuses, ver.inplace_reuses);
                try t.expectEqual(op.peak_regs, ver.base.peak_regs);
                try t.expectEqual(op.peak_live_values, ver.base.peak_live_values);
                try t.expectEqual(op.sync_events, ver.base.sync_events);
            }
            solves += 1;
        }
    }
    try t.expectEqual(@as(usize, 96), solves);
}

test "G39 fail-closed verifyArenaScheduleStrict negative & tampering controls" {
    const a = t.allocator;
    const cf = CF{};

    // Valid baseline DAG with in-place reuse + scratch buffer:
    // n0 (128B, al=64) -> n1 (128B, al=64, sb=32, sal=16, in_place_mask=1) -> n2 (64B, al=16, root)
    var d = try dagOf(a, &.{
        .{ .tag = 0, .d = 2, .b = 128, .alignment = 64 },
        .{ .tag = 1, .d = 3, .b = 128, .sb = 32, .alignment = 64, .scratch_alignment = 16, .in_place_input_mask = 1, .kids = .init(&.{Id.fromIndex(0)}) },
        .{ .tag = 2, .d = 1, .b = 64, .alignment = 16, .kids = .init(&.{Id.fromIndex(1)}) },
    }, &.{2});
    defer d.deinit(a);

    var cfg = exactConfig();
    cfg.objectives = .arena_only;
    var res = try eg.extractArenaParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer res.deinit(a);
    try t.expectEqual(@as(usize, 1), res.points.len);
    const valid = &res.points[0];
    _ = try eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, valid, cfg);

    // 1. NaN / negative / +inf / -inf makespan_budget & transfer latency & duration rejections.
    for ([_]f64{ std.math.nan(f64), -1.0, std.math.inf(f64), -std.math.inf(f64) }) |bad| {
        var c_bad = cfg;
        c_bad.makespan_budget = bad;
        try t.expectError(error.InvalidCost, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, valid, c_bad));
        try t.expectError(error.InvalidCost, eg.extractArenaParetoOptimal(Node, CF, a, &d, &cf, c_bad));

        var c_tr = cfg;
        c_tr.num_lanes = 2;
        c_tr.transfers.inter_lane_latency[0][1] = bad;
        try t.expectError(error.InvalidCost, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, valid, c_tr));

        var d_bad = try dagOf(a, &.{.{ .tag = 0, .d = bad, .b = 16, .alignment = 16 }}, &.{0});
        defer d_bad.deinit(a);
        try t.expectError(error.InvalidCost, eg.extractArenaParetoOptimal(Node, CF, a, &d_bad, &cf, cfg));
    }

    // 2. Zero & non-power-of-two alignments (output and scratch).
    for ([_]u64{ 0, 3, 6, 12, 100 }) |bad_al| {
        var d_al = try dagOf(a, &.{.{ .tag = 0, .d = 1, .b = 16, .alignment = bad_al }}, &.{0});
        defer d_al.deinit(a);
        try t.expectError(error.InvalidAlignment, eg.extractArenaParetoOptimal(Node, CF, a, &d_al, &cf, cfg));

        var d_sal = try dagOf(a, &.{.{ .tag = 0, .d = 1, .b = 16, .sb = 16, .alignment = 16, .scratch_alignment = bad_al }}, &.{0});
        defer d_sal.deinit(a);
        try t.expectError(error.InvalidAlignment, eg.extractArenaParetoOptimal(Node, CF, a, &d_sal, &cf, cfg));
    }

    // 3. u64 offset + aligned_size overflow.
    {
        var w = valid.*;
        var offs = [_]u64{ std.math.maxInt(u64) - 63, valid.offsets[1], valid.offsets[2] };
        w.offsets = &offs;
        try t.expectError(error.InvalidArenaSchedule, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &w, cfg));
    }

    // 4. Misaligned output offset & misaligned scratch offset.
    {
        var w = valid.*;
        var offs = [_]u64{ 32, 32, valid.offsets[2] }; // 32 % 64 != 0!
        w.offsets = &offs;
        try t.expectError(error.InvalidAlignment, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &w, cfg));

        var w2 = valid.*;
        var soffs = [_]u64{ 0, valid.scratch_offsets[1] + 8, 0 }; // % 16 != 0!
        w2.scratch_offsets = &soffs;
        try t.expectError(error.InvalidAlignment, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &w2, cfg));
    }

    // 5. offset + aligned_size > arena_bytes and > arena_budget.
    {
        var w = valid.*;
        w.metrics.arena_bytes -= 16;
        try t.expectError(error.InvalidArenaSchedule, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &w, cfg));

        var c_tight = cfg;
        c_tight.arena_budget = valid.metrics.arena_bytes - 1;
        try t.expectError(error.InfeasibleBudget, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, valid, c_tight));
    }

    // 6. Pairwise byte-range overlap: output-scratch AND output-output!
    {
        var w = valid.*;
        // Overlap n1's scratch with n0/n1's output at offset 0!
        var soffs = [_]u64{ 0, valid.offsets[0], 0 };
        w.scratch_offsets = &soffs;
        try t.expectError(error.ArenaOverlapViolation, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &w, cfg));

        // Overlap n2's output with n1's output at offset 0 (n2 is NOT in-place on n1)!
        var w2 = valid.*;
        var offs = [_]u64{ valid.offsets[0], valid.offsets[1], valid.offsets[1] };
        w2.offsets = &offs;
        try t.expectError(error.ArenaOverlapViolation, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &w2, cfg));
    }

    // 7. ALL unsound in-place reuse rejections:
    // (a) Operand not in `in_place_input_mask` (n2 has mask=0)
    {
        var w = valid.*;
        var ip = [_]?usize{ null, 0, 1 };
        var offs = [_]u64{ valid.offsets[0], valid.offsets[1], valid.offsets[1] };
        w.in_place_source_idx = &ip;
        w.offsets = &offs;
        try t.expectError(error.InvalidInPlaceReuse, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &w, cfg));
    }
    // (b) `offset_out != offset_in` on claimed in-place reuse
    {
        var w = valid.*;
        var offs = [_]u64{ 0, 64, 192 };
        w.offsets = &offs;
        w.metrics.arena_bytes = 256;
        try t.expectError(error.InvalidInPlaceReuse, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &w, cfg));
    }
    // (c) `allow_in_place = false` rejects witness using in-place
    {
        var c_no_ip = cfg;
        c_no_ip.allow_in_place = false;
        try t.expectError(error.InvalidInPlaceReuse, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, valid, c_no_ip));
    }
    // (d) Operand is a pinned root -> CANNOT be overwritten in-place!
    {
        var d_root = try dagOf(a, &.{
            .{ .tag = 0, .d = 1, .b = 64, .alignment = 64 },
            .{ .tag = 1, .d = 1, .b = 64, .alignment = 64, .in_place_input_mask = 1, .kids = .init(&.{Id.fromIndex(0)}) },
        }, &.{ 0, 1 });
        defer d_root.deinit(a);
        var r_root = try eg.extractArenaParetoOptimal(Node, CF, a, &d_root, &cf, cfg);
        defer r_root.deinit(a);
        try t.expectEqual(@as(u32, 0), r_root.points[0].metrics.inplace_reuses);
        // Forge in-place on root n0:
        var w = r_root.points[0];
        var ip = [_]?usize{ null, 0 };
        var offs = [_]u64{ 0, 0 };
        w.in_place_source_idx = &ip;
        w.offsets = &offs;
        try t.expectError(error.InvalidInPlaceReuse, eg.verifyArenaScheduleStrict(Node, CF, a, &d_root, &cf, &w, cfg));
    }
    // (e) Operand still live for another consumer (`uses[0] == 2`)!
    {
        var d_two = try dagOf(a, &.{
            .{ .tag = 0, .d = 1, .b = 64, .alignment = 64 },
            .{ .tag = 1, .d = 1, .b = 64, .alignment = 64, .in_place_input_mask = 1, .kids = .init(&.{Id.fromIndex(0)}) },
            .{ .tag = 2, .d = 1, .b = 64, .alignment = 64, .kids = .init(&.{ Id.fromIndex(0), Id.fromIndex(1) }) },
        }, &.{2});
        defer d_two.deinit(a);
        var r_two = try eg.extractArenaParetoOptimal(Node, CF, a, &d_two, &cf, cfg);
        defer r_two.deinit(a);
        try t.expectEqual(@as(u32, 0), r_two.points[0].metrics.inplace_reuses);
        var w = r_two.points[0];
        var ip = [_]?usize{ null, 0, null };
        var offs = [_]u64{ 0, 0, 64 };
        w.in_place_source_idx = &ip;
        w.offsets = &offs;
        try t.expectError(error.InvalidInPlaceReuse, eg.verifyArenaScheduleStrict(Node, CF, a, &d_two, &cf, &w, cfg));
    }
    // (f) Duplicate operand conflict (`op(x, x)` with `in_place_input_mask = 0b11`)!
    {
        var d_dup = try dagOf(a, &.{
            .{ .tag = 0, .d = 1, .b = 64, .alignment = 64 },
            .{ .tag = 1, .d = 1, .b = 64, .alignment = 64, .in_place_input_mask = 0b11, .kids = .init(&.{ Id.fromIndex(0), Id.fromIndex(0) }) },
        }, &.{1});
        defer d_dup.deinit(a);
        var r_dup = try eg.extractArenaParetoOptimal(Node, CF, a, &d_dup, &cf, cfg);
        defer r_dup.deinit(a);
        try t.expectEqual(@as(u32, 0), r_dup.points[0].metrics.inplace_reuses);
        var w = r_dup.points[0];
        var ip = [_]?usize{ null, 0 };
        var offs = [_]u64{ 0, 0 };
        w.in_place_source_idx = &ip;
        w.offsets = &offs;
        try t.expectError(error.InvalidInPlaceReuse, eg.verifyArenaScheduleStrict(Node, CF, a, &d_dup, &cf, &w, cfg));
    }
    // (g) Incompatible alignment (`align_p = 16 < align_u = 128`) & insufficient size (`size_p = 64 < size_u = 128`)!
    {
        var d_inc_al = try dagOf(a, &.{
            .{ .tag = 0, .d = 1, .b = 128, .alignment = 16 },
            .{ .tag = 1, .d = 1, .b = 128, .alignment = 128, .in_place_input_mask = 1, .kids = .init(&.{Id.fromIndex(0)}) },
        }, &.{1});
        defer d_inc_al.deinit(a);
        var r_inc = try eg.extractArenaParetoOptimal(Node, CF, a, &d_inc_al, &cf, cfg);
        defer r_inc.deinit(a);
        try t.expectEqual(@as(u32, 0), r_inc.points[0].metrics.inplace_reuses);
        var w = r_inc.points[0];
        var ip = [_]?usize{ null, 0 };
        var offs = [_]u64{ 0, 0 };
        w.in_place_source_idx = &ip;
        w.offsets = &offs;
        try t.expectError(error.InvalidInPlaceReuse, eg.verifyArenaScheduleStrict(Node, CF, a, &d_inc_al, &cf, &w, cfg));

        var d_inc_sz = try dagOf(a, &.{
            .{ .tag = 0, .d = 1, .b = 64, .alignment = 128 },
            .{ .tag = 1, .d = 1, .b = 256, .alignment = 128, .in_place_input_mask = 1, .kids = .init(&.{Id.fromIndex(0)}) },
        }, &.{1});
        defer d_inc_sz.deinit(a);
        var r_sz = try eg.extractArenaParetoOptimal(Node, CF, a, &d_inc_sz, &cf, cfg);
        defer r_sz.deinit(a);
        try t.expectEqual(@as(u32, 0), r_sz.points[0].metrics.inplace_reuses);
        var w2 = r_sz.points[0];
        var ip2 = [_]?usize{ null, 0 };
        var offs2 = [_]u64{ 0, 0 };
        w2.in_place_source_idx = &ip2;
        w2.offsets = &offs2;
        try t.expectError(error.InvalidInPlaceReuse, eg.verifyArenaScheduleStrict(Node, CF, a, &d_inc_sz, &cf, &w2, cfg));
    }

    // 8. ALL tampered metrics & `witness_validated == false`.
    {
        var w = valid.*;
        w.witness_validated = false;
        try t.expectError(error.InvalidArenaSchedule, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &w, cfg));
    }
    {
        var w = valid.*;
        w.metrics.arena_bytes += 64;
        try t.expectError(error.InvalidArenaSchedule, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &w, cfg));
    }
    {
        var w = valid.*;
        w.metrics.peak_live_bytes += 1;
        try t.expectError(error.InvalidArenaSchedule, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &w, cfg));
    }
    {
        var w = valid.*;
        w.metrics.fragmentation_bytes += 1;
        try t.expectError(error.InvalidArenaSchedule, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &w, cfg));
    }
    {
        var w = valid.*;
        w.metrics.inplace_reuses += 1;
        try t.expectError(error.InvalidArenaSchedule, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &w, cfg));
    }
    {
        var w = valid.*;
        w.metrics.base.makespan += 0.5;
        try t.expectError(error.InvalidArenaSchedule, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &w, cfg));
    }
    {
        var w = valid.*;
        var bad_sz = [_]u64{ 64, 128, 64 };
        w.aligned_sizes = &bad_sz;
        try t.expectError(error.InvalidArenaSchedule, eg.verifyArenaScheduleStrict(Node, CF, a, &d, &cf, &w, cfg));
    }
}

test "G39 per-plan max_plan_states vs global max_total_states/max_expansions and conservative is_exact" {
    const a = t.allocator;
    const cf = CF{};

    // Chain of 2 eligible in-place ops -> 2 * 2 = 4 acyclic in-place plans!
    var d = try dagOf(a, &.{
        .{ .tag = 0, .d = 2, .b = 128, .alignment = 64 },
        .{ .tag = 1, .d = 2, .b = 128, .alignment = 64, .in_place_input_mask = 1, .kids = .init(&.{Id.fromIndex(0)}) },
        .{ .tag = 2, .d = 2, .b = 128, .alignment = 64, .in_place_input_mask = 1, .kids = .init(&.{Id.fromIndex(1)}) },
    }, &.{2});
    defer d.deinit(a);

    var unbounded = exactConfig();
    unbounded.num_lanes = 2;
    var full = try eg.extractArenaParetoOptimal(Node, CF, a, &d, &cf, unbounded);
    defer full.deinit(a);
    try t.expect(full.is_exact and full.search_complete and !full.hit_limit and !full.plan_hit_limit and !full.global_hit_limit);
    try t.expectEqual(@as(usize, 4), full.expansions_evaluated);

    // Per-plan `max_plan_states = 3` hits `plan_hit_limit` on each plan yet STILL visits all 4 expansions!
    var per_plan = unbounded;
    per_plan.max_plan_states = 3;
    per_plan.max_total_states = 1000;
    var r_plan = try eg.extractArenaParetoOptimal(Node, CF, a, &d, &cf, per_plan);
    defer r_plan.deinit(a);
    try t.expectEqual(@as(usize, 4), r_plan.expansions_evaluated);
    try t.expectEqual(@as(usize, 12), r_plan.search_states);
    try t.expect(r_plan.hit_limit and r_plan.plan_hit_limit and !r_plan.global_hit_limit);
    try t.expect(!r_plan.is_exact and !r_plan.search_complete);

    // Global `max_total_states = 6` halts globally after 2 expansions!
    var global_states = unbounded;
    global_states.max_plan_states = 3;
    global_states.max_total_states = 6;
    var r_gs = try eg.extractArenaParetoOptimal(Node, CF, a, &d, &cf, global_states);
    defer r_gs.deinit(a);
    try t.expectEqual(@as(usize, 2), r_gs.expansions_evaluated);
    try t.expectEqual(@as(usize, 6), r_gs.search_states);
    try t.expect(r_gs.hit_limit and r_gs.global_hit_limit and !r_gs.is_exact and !r_gs.search_complete);

    // Global `max_expansions = 2` halts globally after 2 expansions!
    var global_exp = unbounded;
    global_exp.max_expansions = 2;
    var r_ge = try eg.extractArenaParetoOptimal(Node, CF, a, &d, &cf, global_exp);
    defer r_ge.deinit(a);
    try t.expectEqual(@as(usize, 2), r_ge.expansions_evaluated);
    try t.expect(r_ge.hit_limit and r_ge.global_hit_limit and !r_ge.is_exact and !r_ge.search_complete);

    // Conservative `is_exact` on trivial 1-node DAG:
    var single = try dagOf(a, &.{.{ .tag = 0, .d = 1, .b = 16, .alignment = 16 }}, &.{0});
    defer single.deinit(a);

    var exact_nonhit = exactConfig();
    exact_nonhit.max_expansions = 64;
    exact_nonhit.max_frontier_points = 32;
    var r_ex = try eg.extractArenaParetoOptimal(Node, CF, a, &single, &cf, exact_nonhit);
    defer r_ex.deinit(a);
    try t.expect(!r_ex.hit_limit and r_ex.is_exact and r_ex.search_complete);

    var cap_plan = exact_nonhit;
    cap_plan.max_plan_states = 4096;
    var r_cp = try eg.extractArenaParetoOptimal(Node, CF, a, &single, &cf, cap_plan);
    defer r_cp.deinit(a);
    try t.expect(!r_cp.hit_limit and !r_cp.is_exact and !r_cp.search_complete);

    var cap_total = exact_nonhit;
    cap_total.max_total_states = 65536;
    var r_ct = try eg.extractArenaParetoOptimal(Node, CF, a, &single, &cf, cap_total);
    defer r_ct.deinit(a);
    try t.expect(!r_ct.hit_limit and !r_ct.is_exact and !r_ct.search_complete);
}

fn coSelectArenaFixture(a: A) !void {
    const cf = CF{};
    var g = eg.EGraph(Node, eg.NoAnalysis).init(a);
    defer g.deinit();

    // E-Graph offers two equivalent implementations of consumer `op`:
    // - `out_of_place` (in_place_input_mask = 0): needs 256 B arena -> INFEASIBLE under 128 B arena budget!
    // - `in_place`     (in_place_input_mask = 1): zero-copy reuses `n0` -> needs 128 B arena -> FEASIBLE!
    const n0 = try g.add(.{ .tag = 0, .d = 2, .b = 128, .alignment = 128 });
    const out_of_place = try g.add(.{ .tag = 1, .d = 2, .b = 128, .alignment = 128, .in_place_input_mask = 0, .kids = .init(&.{n0}) });
    const in_place = try g.add(.{ .tag = 10, .d = 2, .b = 128, .alignment = 128, .in_place_input_mask = 1, .kids = .init(&.{n0}) });
    _ = try g.union_(out_of_place, in_place);
    _ = try g.rebuild();

    var d = try dagOf(a, &.{
        .{ .tag = 0, .d = 2, .b = 128, .alignment = 128 },
        .{ .tag = 1, .d = 2, .b = 128, .alignment = 128, .in_place_input_mask = 0, .kids = .init(&.{Id.fromIndex(0)}) },
    }, &.{1});
    defer d.deinit(a);
    const ops = try a.dupe(eg.HybridHwOp, &.{
        .{ .node_idx = 0, .stream = 0, .start_time = 0, .end_time = 2 },
        .{ .node_idx = 1, .stream = 0, .start_time = 2, .end_time = 4 },
    });
    defer a.free(ops);
    const baseline = eg.HybridHwParetoPoint(Node){
        .dag = d,
        .schedule = ops,
        .cost = 4,
        .makespan = 4,
        .peak_bytes = 256,
    };

    var acfg = exactConfig();
    acfg.arena_budget = 128;
    acfg.objectives = .makespan_arena;

    var r = try eg.refineHybridHwArenaPareto(Node, eg.NoAnalysis, CF, a, &g, &.{out_of_place}, &baseline, &cf, .{
        .arena = acfg,
        .max_choice_classes = 6,
        .max_candidates = 32,
        .max_frontier_points = 32,
    });
    defer r.deinit(a);
    try t.expect(r.is_exact and r.search_complete and r.choice_space_complete);
    try t.expectEqual(@as(usize, 2), r.candidates_evaluated);
    try t.expectEqual(@as(usize, 1), r.points.len);
    try t.expectEqual(@as(u64, 128), r.points[0].metrics.arena_bytes);
    try t.expectEqual(@as(u32, 1), r.points[0].metrics.inplace_reuses);
    try t.expectEqual(@as(?usize, 0), r.points[0].in_place_source_idx[1]);
    try eg.verifyDagEGraphEquivalence(Node, eg.NoAnalysis, a, &g, &.{out_of_place}, &r.points[0].source);
    _ = try eg.verifyArenaScheduleStrict(Node, CF, a, &r.points[0].source, &cf, &r.points[0], acfg);
}

test "G39 E-Graph refineHybridHwArenaPareto escapes tight arena budget via zero-copy in-place choice" {
    try coSelectArenaFixture(t.allocator);
}

fn oomArenaFixture(a: A) !void {
    const cf = CF{};
    var d = try dagOf(a, &.{
        .{ .tag = 0, .d = 1, .b = 128, .r = 4, .alignment = 64 },
        .{ .tag = 1, .d = 4, .b = 128, .r = 4, .alignment = 64, .in_place_input_mask = 1, .kids = .init(&.{Id.fromIndex(0)}) },
        .{ .tag = 2, .d = 4, .b = 64, .r = 8, .alignment = 64, .kids = .init(&.{Id.fromIndex(0)}) },
        .{ .tag = 3, .d = 1, .b = 64, .r = 2, .alignment = 64, .kids = .init(&.{ Id.fromIndex(1), Id.fromIndex(2) }) },
    }, &.{3});
    defer d.deinit(a);

    var cfg = exactConfig();
    cfg.num_lanes = 2;
    cfg.objectives = .makespan_arena;
    cfg.max_frontier_points = 1; // Exercises frontier truncation + eviction under OOM!
    var r = try eg.extractArenaParetoOptimal(Node, CF, a, &d, &cf, cfg);
    defer r.deinit(a);

    const t0 = try eg.extract_arena.timeUnits(0.0);
    const t1 = try eg.extract_arena.timeUnits(1.0);
    const t5 = try eg.extract_arena.timeUnits(5.0);
    const t9 = try eg.extract_arena.timeUnits(9.0);
    const t10 = try eg.extract_arena.timeUnits(10.0);
    var r_fix = try eg.extractArenaPlacementForSchedule(
        Node,
        CF,
        a,
        &d,
        &cf,
        &.{ t0, t5, t1, t9 },
        &.{ t1, t9, t5, t10 },
        &.{ 0, 0, 0, 0 },
        &.{ 0, 2, 1, 3 },
        cfg,
    );
    defer r_fix.deinit(a);

    try coSelectArenaFixture(a);
}

test "G39 exhaustive OOM for arena Pareto B&B, fixed-schedule placement, frontier eviction, and E-Graph co-selection" {
    try t.checkAllAllocationFailures(t.allocator, oomArenaFixture, .{});
}
