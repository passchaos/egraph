const std = @import("std");
const Allocator = std.mem.Allocator;
const testing = std.testing;

const Id = @import("id.zig").Id;
const lang = @import("language.zig");
const EGraph = @import("egraph.zig").EGraph;
const NoAnalysis = @import("analysis.zig").NoAnalysis;
const hw_sched = @import("extract_schedule.zig");
const hybrid = @import("extract_hybrid.zig");

const PipeNode = union(enum) {
    leaf: i64,
    copy_s0: struct { tag: u16, scale: i64, a: Id },
    comp_s1: struct { tag: u16, bias: i64, a: Id },
    join_s1: struct { tag: u16, a: Id, b: Id },
    join_any: struct { tag: u16, a: Id, b: Id },
    cyc_any: struct { tag: u16, a: Id, b: Id },
    zero_op: struct { tag: u16, a: Id },
    gather_many: lang.SmallIds(24),

    pub fn children(self: *const PipeNode) []const Id {
        return switch (self.*) {
            .leaf => &.{},
            .copy_s0 => |*s| @as(*const [1]Id, &s.a)[0..1],
            .comp_s1 => |*s| @as(*const [1]Id, &s.a)[0..1],
            .join_s1 => |*s| @as(*const [2]Id, @ptrCast(&s.a))[0..2],
            .join_any => |*s| @as(*const [2]Id, @ptrCast(&s.a))[0..2],
            .cyc_any => |*s| @as(*const [2]Id, @ptrCast(&s.a))[0..2],
            .zero_op => |*s| @as(*const [1]Id, &s.a)[0..1],
            .gather_many => |*ids| ids.slice(),
        };
    }

    pub fn childrenMut(self: *PipeNode) []Id {
        return switch (self.*) {
            .leaf => &.{},
            .copy_s0 => |*s| @as(*[1]Id, &s.a)[0..1],
            .comp_s1 => |*s| @as(*[1]Id, &s.a)[0..1],
            .join_s1 => |*s| @as(*[2]Id, @ptrCast(&s.a))[0..2],
            .join_any => |*s| @as(*[2]Id, @ptrCast(&s.a))[0..2],
            .cyc_any => |*s| @as(*[2]Id, @ptrCast(&s.a))[0..2],
            .zero_op => |*s| @as(*[1]Id, &s.a)[0..1],
            .gather_many => |*ids| ids.sliceMut(),
        };
    }
};

fn evalNodeConcrete(node: PipeNode, child_vals: []const f64) f64 {
    return switch (node) {
        .leaf => |v| @as(f64, @floatFromInt(v)) * 0.75 + 1.25,
        .copy_s0 => |s| child_vals[0] * (@as(f64, @floatFromInt(s.scale)) * 0.5 + 1.0) - @as(f64, @floatFromInt(s.tag)) * 0.125,
        .comp_s1 => |s| (child_vals[0] * 1.5) + @as(f64, @floatFromInt(s.bias)) * 0.25 + @as(f64, @floatFromInt(s.tag)) * 0.0625,
        // Deliberately non-commutative and non-associative to catch any operand swap or corruption!
        .join_s1 => |s| (child_vals[0] * 1.75 - child_vals[1] * 0.625) + @as(f64, @floatFromInt(s.tag)) * 0.25,
        .join_any => |s| (child_vals[0] * 1.25 - child_vals[1] * 0.875) + @as(f64, @floatFromInt(s.tag)) * 0.5,
        .cyc_any => |s| (child_vals[0] - child_vals[1]) * 0.5 + @as(f64, @floatFromInt(s.tag)),
        .zero_op => |s| child_vals[0] + @as(f64, @floatFromInt(s.tag)) * 0.03125,
        .gather_many => blk: {
            var acc: f64 = 0.5;
            for (child_vals, 0..) |cv, i| {
                acc = acc * 0.9375 + cv * (@as(f64, @floatFromInt(i + 1)) * 0.125);
            }
            break :blk acc;
        },
    };
}

/// Evaluates `dag` unscheduled in topological order AND replays scheduled execution with physical
/// live-slot invalidation (wiping freed non-root slots to `NaN` immediately upon last consumer finish).
fn replayConcreteScheduledEval(
    allocator: Allocator,
    dag: *const lang.DagExpr(PipeNode),
    starts: []const f64,
    finishes: []const f64,
) ![]u64 {
    const n = dag.nodes.items.len;
    const is_root = try allocator.alloc(bool, n);
    defer allocator.free(is_root);
    @memset(is_root, false);
    for (dag.roots.items) |r| is_root[r.index()] = true;

    const uses = try allocator.alloc(u32, n);
    defer allocator.free(uses);
    @memset(uses, 0);
    const indeg = try allocator.alloc(u32, n);
    defer allocator.free(indeg);
    @memset(indeg, 0);
    for (dag.nodes.items, 0..) |*nd, u| {
        const ch = nd.children();
        for (ch, 0..) |c, ci| {
            if (std.mem.indexOfScalar(Id, ch[0..ci], c) == null) {
                uses[c.index()] += 1;
                indeg[u] += 1;
            }
        }
    }

    // 1. Reference unscheduled topological evaluation
    const topo = try allocator.alloc(u32, n);
    defer allocator.free(topo);
    var head: usize = 0;
    var tail: usize = 0;
    for (0..n) |u| if (indeg[u] == 0) {
        topo[tail] = @intCast(u);
        tail += 1;
    };
    while (head < tail) : (head += 1) {
        const u = topo[head];
        for (dag.nodes.items, 0..) |*pnd, pu| {
            const ch = pnd.children();
            for (ch, 0..) |c, ci| {
                if (c.index() == u and std.mem.indexOfScalar(Id, ch[0..ci], c) == null) {
                    indeg[pu] -= 1;
                    if (indeg[pu] == 0) {
                        topo[tail] = @intCast(pu);
                        tail += 1;
                    }
                }
            }
        }
    }
    try testing.expectEqual(n, tail);

    const ref_vals = try allocator.alloc(f64, n);
    defer allocator.free(ref_vals);
    var cbuf: [24]f64 = undefined;
    for (topo) |u| {
        const ch = dag.nodes.items[u].children();
        for (ch, 0..) |c, ci| cbuf[ci] = ref_vals[c.index()];
        ref_vals[u] = evalNodeConcrete(dag.nodes.items[u], cbuf[0..ch.len]);
    }

    // 2. Event-driven scheduled execution with destructive NaN poisoning on buffer release
    const state = try allocator.alloc(u8, n);
    defer allocator.free(state);
    @memset(state, 0);
    const rem_uses = try allocator.alloc(u32, n);
    defer allocator.free(rem_uses);
    @memcpy(rem_uses, uses);
    const slot_val = try allocator.alloc(f64, n);
    defer allocator.free(slot_val);
    for (slot_val) |*sv| sv.* = std.math.nan(f64);
    const pending_val = try allocator.alloc(f64, n);
    defer allocator.free(pending_val);

    var completed: usize = 0;
    var now: f64 = 0.0;
    while (completed < n) {
        for (topo) |u| {
            if (state[u] == 1 and finishes[u] == now) {
                state[u] = 2;
                slot_val[u] = pending_val[u];
                const ch = dag.nodes.items[u].children();
                for (ch, 0..) |c, ci| {
                    if (std.mem.indexOfScalar(Id, ch[0..ci], c) != null) continue;
                    rem_uses[c.index()] -= 1;
                    if (rem_uses[c.index()] == 0 and !is_root[c.index()]) {
                        slot_val[c.index()] = std.math.nan(f64);
                    }
                }
                if (rem_uses[u] == 0 and !is_root[u]) slot_val[u] = std.math.nan(f64);
                completed += 1;
            }
        }
        for (topo) |u| {
            if (state[u] != 0 or starts[u] != now) continue;
            const ch = dag.nodes.items[u].children();
            for (ch, 0..) |c, ci| {
                try testing.expectEqual(@as(u8, 2), state[c.index()]);
                try testing.expect(!std.math.isNan(slot_val[c.index()]));
                cbuf[ci] = slot_val[c.index()];
            }
            pending_val[u] = evalNodeConcrete(dag.nodes.items[u], cbuf[0..ch.len]);
            state[u] = 1;
            if (finishes[u] == now) {
                state[u] = 2;
                slot_val[u] = pending_val[u];
                for (ch, 0..) |c, ci| {
                    if (std.mem.indexOfScalar(Id, ch[0..ci], c) != null) continue;
                    rem_uses[c.index()] -= 1;
                    if (rem_uses[c.index()] == 0 and !is_root[c.index()]) {
                        slot_val[c.index()] = std.math.nan(f64);
                    }
                }
                if (rem_uses[u] == 0 and !is_root[u]) slot_val[u] = std.math.nan(f64);
                completed += 1;
            }
        }
        if (completed == n) break;
        var next = std.math.inf(f64);
        for (0..n) |u| {
            if (state[u] == 0 and starts[u] > now) next = @min(next, starts[u]);
            if (state[u] == 1 and finishes[u] > now) next = @min(next, finishes[u]);
        }
        now = next;
    }

    const out_bits = try allocator.alloc(u64, dag.roots.items.len);
    for (dag.roots.items, 0..) |r, ri| {
        const got = slot_val[r.index()];
        try testing.expect(!std.math.isNan(got));
        const got_bits: u64 = @bitCast(got);
        const ref_bits: u64 = @bitCast(ref_vals[r.index()]);
        try testing.expectEqual(ref_bits, got_bits);
        out_bits[ri] = got_bits;
    }
    return out_bits;
}

test "G32 cross-separator async overlap & concrete bit-exact semantic evaluation equivalence" {
    const alloc = testing.allocator;

    // ---- Part A: Hand-calculated 4-task cross-separator overlap ([A,B] | [C,D]: 12.0 -> 10.0) ----
    {
        const FourCost = struct {
            pub const Cost = f64;
            pub fn nodeCost(_: *const @This(), nd: *const PipeNode) f64 {
                return switch (nd.*) {
                    .leaf => 2.0,
                    .copy_s0 => 2.0,
                    .comp_s1, .join_s1 => 4.0,
                    else => 1.0,
                };
            }
            pub fn outputBytes(_: *const @This(), _: *const PipeNode) u64 {
                return 1;
            }
            pub fn scratchBytes(_: *const @This(), _: *const PipeNode) u64 {
                return 0;
            }
            pub fn outputRegs(_: *const @This(), _: *const PipeNode) u32 {
                return 1;
            }
            pub fn scratchRegs(_: *const @This(), _: *const PipeNode) u32 {
                return 0;
            }
            pub fn streamMask(_: *const @This(), nd: *const PipeNode) u8 {
                return switch (nd.*) {
                    .leaf, .copy_s0 => 0b01, // Stream 0 (Copy)
                    .comp_s1, .join_s1 => 0b10, // Stream 1 (Compute)
                    else => 0b11,
                };
            }
        };
        const cf = FourCost{};

        // A(0): copy0 d=2 S0; B(1): comp0(A) d=4 S1; C(2): copy1(A) d=2 S0; D(3): join(B,C) d=4 S1
        var dag = lang.DagExpr(PipeNode){};
        defer dag.deinit(alloc);
        try dag.nodes.append(alloc, .{ .leaf = 7 }); // A (0)
        try dag.nodes.append(alloc, .{ .comp_s1 = .{ .tag = 1, .bias = 3, .a = Id.fromIndex(0) } }); // B (1)
        try dag.nodes.append(alloc, .{ .copy_s0 = .{ .tag = 2, .scale = 5, .a = Id.fromIndex(0) } }); // C (2)
        try dag.nodes.append(alloc, .{ .join_s1 = .{ .tag = 3, .a = Id.fromIndex(1), .b = Id.fromIndex(2) } }); // D (3)
        try dag.roots.append(alloc, Id.fromIndex(3));

        // Barrier-segmented baseline: stage 0 = [A: 0..2, B: 2..6], stage 1 = [C: 6..8, D: 8..12]
        const b_starts = [_]f64{ 0.0, 2.0, 6.0, 8.0 };
        const b_finishes = [_]f64{ 2.0, 6.0, 8.0, 12.0 };
        const b_streams = [_]u8{ 0, 1, 0, 1 };

        var refined = try hw_sched.refineDagHardwareSchedule(
            PipeNode,
            FourCost,
            alloc,
            &dag,
            &cf,
            &b_starts,
            &b_finishes,
            &b_streams,
            .{ .num_streams = 2, .max_states = 0 },
        );
        defer refined.deinit(alloc);

        try testing.expect(refined.witness_validated);
        try testing.expect(refined.improved and !refined.kept_incumbent);
        try testing.expect(refined.is_exact and refined.search_complete and !refined.hit_limit);
        try testing.expectApproxEqAbs(@as(f64, 12.0), refined.baseline_metrics.makespan, 1e-9);
        try testing.expectApproxEqAbs(@as(f64, 10.0), refined.refined_metrics.makespan, 1e-9);
        try testing.expectEqual(@as(u64, 3), refined.baseline_metrics.peak_bytes);
        try testing.expectEqual(@as(u64, 3), refined.refined_metrics.peak_bytes);
        try testing.expectEqual(@as(u32, 3), refined.refined_metrics.peak_regs);
        try testing.expectEqual(@as(u32, 3), refined.refined_metrics.peak_live_values);

        // C(2) must overlap asynchronously with B(1): starts[2] == 2.0 < finishes[1] == 6.0!
        try testing.expect(refined.starts[2] < refined.finishes[1]);

        const base_bits = try replayConcreteScheduledEval(alloc, &dag, &b_starts, &b_finishes);
        defer alloc.free(base_bits);
        const ref_bits = try replayConcreteScheduledEval(alloc, &dag, refined.starts, refined.finishes);
        defer alloc.free(ref_bits);
        try testing.expectEqualSlices(u64, base_bits, ref_bits);
    }

    // ---- Part B: Real `k = 3` 3-Highway Hybrid E-Graph (`barrier_segmented = true`) refined ----
    {
        const HybridCost = struct {
            pub const Cost = f64;
            pub fn nodeCost(_: *const @This(), nd: *const PipeNode) f64 {
                return switch (nd.*) {
                    .leaf => 1.0,
                    .copy_s0 => |s| if (s.scale > 1) 2.0 else 6.0,
                    .comp_s1 => 5.0,
                    .join_s1 => 4.0,
                    .join_any => 3.0,
                    .cyc_any => 14.0,
                    else => 1.0,
                };
            }
            pub fn outputBytes(_: *const @This(), nd: *const PipeNode) u64 {
                return switch (nd.*) {
                    .leaf => 1024,
                    .copy_s0 => |s| if (s.scale > 1) 8192 else 2048,
                    .comp_s1 => 4096,
                    .join_s1, .join_any => 4096,
                    .cyc_any => 16384,
                    else => 1024,
                };
            }
            pub fn scratchBytes(_: *const @This(), nd: *const PipeNode) u64 {
                return switch (nd.*) {
                    .copy_s0 => |s| if (s.scale > 1) 4096 else 0,
                    .comp_s1 => 2048,
                    .join_s1, .join_any => 2048,
                    .cyc_any => 8192,
                    else => 0,
                };
            }
            pub fn outputRegs(_: *const @This(), nd: *const PipeNode) u32 {
                return switch (nd.*) {
                    .leaf => 8,
                    .copy_s0 => 12,
                    .comp_s1 => 24,
                    else => 16,
                };
            }
            pub fn scratchRegs(_: *const @This(), nd: *const PipeNode) u32 {
                return switch (nd.*) {
                    .comp_s1 => 16,
                    .join_s1, .join_any => 8,
                    else => 4,
                };
            }
            pub fn streamMask(_: *const @This(), nd: *const PipeNode) u8 {
                return switch (nd.*) {
                    .leaf, .join_any, .cyc_any => 0b11,
                    .copy_s0 => 0b01,
                    .comp_s1, .join_s1 => 0b10,
                    else => 0b11,
                };
            }
        };
        const cf = HybridCost{};

        var g = EGraph(PipeNode, NoAnalysis).init(alloc);
        defer g.deinit();
        const in0 = try g.add(.{ .leaf = 1 });
        const in1 = try g.add(.{ .leaf = 2 });
        const in2 = try g.add(.{ .leaf = 3 });
        var a = try g.add(.{ .join_any = .{ .tag = 1, .a = in0, .b = in1 } });
        var b = try g.add(.{ .join_any = .{ .tag = 2, .a = in1, .b = in2 } });
        var c = try g.add(.{ .join_any = .{ .tag = 3, .a = in2, .b = in0 } });

        var tag: u16 = 10;
        for (0..3) |_| {
            const fa = try g.add(.{ .copy_s0 = .{ .tag = tag, .scale = 2, .a = a } });
            const sa = try g.add(.{ .copy_s0 = .{ .tag = tag, .scale = 1, .a = a } });
            _ = try g.union_(fa, sa);
            a = fa;
            b = try g.add(.{ .comp_s1 = .{ .tag = tag + 1, .bias = 4, .a = b } });
            c = try g.add(.{ .copy_s0 = .{ .tag = tag + 2, .scale = 1, .a = c } });
            tag += 3;
        }
        const aux_root = try g.add(.{ .copy_s0 = .{ .tag = 500, .scale = 1, .a = a } });

        // Dense cyclic `k = 3` separator pocket
        const p0 = try g.add(.{ .join_any = .{ .tag = 100, .a = a, .b = b } });
        const p1 = try g.add(.{ .join_s1 = .{ .tag = 101, .a = b, .b = c } });
        const p2 = try g.add(.{ .join_any = .{ .tag = 102, .a = c, .b = a } });
        const p0_cyc = try g.add(.{ .cyc_any = .{ .tag = 103, .a = p1, .b = p2 } });
        _ = try g.union_(p0, p0_cyc);
        a = p0;
        b = p1;
        c = p2;

        for (0..3) |_| {
            a = try g.add(.{ .copy_s0 = .{ .tag = tag, .scale = 1, .a = a } });
            b = try g.add(.{ .comp_s1 = .{ .tag = tag + 1, .bias = 2, .a = b } });
            c = try g.add(.{ .copy_s0 = .{ .tag = tag + 2, .scale = 1, .a = c } });
            tag += 3;
        }
        const out0 = try g.add(.{ .join_s1 = .{ .tag = 901, .a = a, .b = b } });
        const out1 = try g.add(.{ .join_any = .{ .tag = 902, .a = b, .b = c } });
        _ = try g.rebuild();

        const roots = [_]Id{ out0, out1, aux_root };
        var hres = try hybrid.extractHybridHwPareto(PipeNode, NoAnalysis, HybridCost, alloc, &g, &cf, &roots, .{ .num_streams = 2 });
        defer hres.deinit(alloc);
        try testing.expect(hres.barrier_segmented and !hres.is_exact);
        try testing.expect(hres.points.len >= 1);

        const sel = &hres.points[hres.points.len - 1];
        var ref = try hybrid.refineHybridHwSchedule(PipeNode, HybridCost, alloc, sel, &cf, .{
            .num_streams = 2,
            .max_states = 4096,
            .source_is_exact = hres.is_exact,
        });
        defer ref.deinit(alloc);

        // Honest flags: source was barrier-segmented, so global e-graph exactness MUST remain false!
        try testing.expect(!ref.is_exact and !ref.search_complete);
        try testing.expect(ref.witness_validated);
        try testing.expect(ref.improved and !ref.kept_incumbent);
        try testing.expect(ref.refined_metrics.makespan < ref.baseline_metrics.makespan);
        try testing.expect(ref.refined_metrics.peak_bytes <= ref.baseline_metrics.peak_bytes);
        try testing.expect(ref.refined_metrics.peak_regs <= ref.baseline_metrics.peak_regs);
        try testing.expect(ref.refined_metrics.peak_live_values <= ref.baseline_metrics.peak_live_values);

        // Extract arrays for concrete 0-ULP multi-root replay on both schedules.
        const n = sel.dag.nodes.items.len;
        const bs = try alloc.alloc(f64, n);
        defer alloc.free(bs);
        const bf = try alloc.alloc(f64, n);
        defer alloc.free(bf);
        for (sel.schedule) |op| {
            bs[op.node_idx] = op.start_time;
            bf[op.node_idx] = op.end_time;
        }
        const rs = try alloc.alloc(f64, n);
        defer alloc.free(rs);
        const rf = try alloc.alloc(f64, n);
        defer alloc.free(rf);
        for (ref.point.schedule) |op| {
            rs[op.node_idx] = op.start_time;
            rf[op.node_idx] = op.end_time;
        }
        const b_eval = try replayConcreteScheduledEval(alloc, &sel.dag, bs, bf);
        defer alloc.free(b_eval);
        const r_eval = try replayConcreteScheduledEval(alloc, &ref.point.dag, rs, rf);
        defer alloc.free(r_eval);
        try testing.expectEqualSlices(u64, b_eval, r_eval);
    }
}

/// Completely independent integer-tick schedule oracle (no frontier memo, no `@ctz` symmetry pruning,
/// no calls to production schedule verifiers).
const TinyOracleSpec = struct {
    dur: []const u16,
    mask: []const u8,
    out_b: []const u64,
    scr_b: []const u64,
    out_r: []const u32,
    scr_r: []const u32,
    deps: []const [2]u8, // `before -> after`
    roots: []const u8,
};

fn solveIndependentTinyOracle(
    spec: TinyOracleSpec,
    mem_cap: u64,
    reg_cap: u32,
    val_cap: u32,
) ?u16 {
    var horizon: u16 = 0;
    for (spec.dur) |d| horizon += d;

    const Search = struct {
        sp: TinyOracleSpec,
        horizon: u16,
        mem_cap: u64,
        reg_cap: u32,
        val_cap: u32,
        starts: [8]u16 = .{0} ** 8,
        lanes: [8]u8 = .{0} ** 8,
        best: ?u16 = null,

        fn checkResources(self: *const @This(), mk: u16) bool {
            const n = self.sp.dur.len;
            var is_root: [8]bool = .{false} ** 8;
            for (self.sp.roots) |r| is_root[r] = true;

            var ends: [8]u16 = .{0} ** 8;
            var free_t: [8]u16 = .{0} ** 8;
            for (0..n) |i| {
                ends[i] = self.starts[i] + self.sp.dur[i];
                free_t[i] = if (is_root[i]) mk + 1 else ends[i];
            }
            for (self.sp.deps) |e| {
                if (!is_root[e[0]] and ends[e[1]] > free_t[e[0]]) free_t[e[0]] = ends[e[1]];
            }
            // Check every integer tick `0..mk` (all positive-integer durations & starts).
            for (0..@as(usize, mk) + 1) |tick_uz| {
                const t: u16 = @intCast(tick_uz);
                var lb: u64 = 0;
                var lr: u32 = 0;
                var lv: u32 = 0;
                for (0..n) |i| {
                    if (self.starts[i] <= t and t < free_t[i]) {
                        lb += self.sp.out_b[i];
                        lr += self.sp.out_r[i];
                        lv += 1;
                    }
                    if (self.starts[i] <= t and t < ends[i]) {
                        lb += self.sp.scr_b[i];
                        lr += self.sp.scr_r[i];
                    }
                }
                if (lb > self.mem_cap or lr > self.reg_cap or lv > self.val_cap) return false;
            }
            return true;
        }

        fn visit(self: *@This(), idx: usize, cur_mk: u16) void {
            if (idx == self.sp.dur.len) {
                if (self.checkResources(cur_mk)) {
                    if (self.best == null or cur_mk < self.best.?) self.best = cur_mk;
                }
                return;
            }
            const d = self.sp.dur[idx];
            const mask = self.sp.mask[idx];
            for (0..2) |lane| {
                if ((mask & (@as(u8, 1) << @intCast(lane))) == 0) continue;
                var t: u16 = 0;
                while (t + d <= self.horizon) : (t += 1) {
                    const fin = t + d;
                    if (self.best != null and fin >= self.best.?) continue;
                    var ok = true;
                    for (0..idx) |prev| {
                        const pend = self.starts[prev] + self.sp.dur[prev];
                        if (self.lanes[prev] == lane and t < pend and self.starts[prev] < fin) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) continue;
                    for (self.sp.deps) |e| {
                        if (e[1] == idx and e[0] < idx and self.starts[e[0]] + self.sp.dur[e[0]] > t) ok = false;
                        if (e[0] == idx and e[1] < idx and fin > self.starts[e[1]]) ok = false;
                    }
                    if (!ok) continue;
                    self.starts[idx] = t;
                    self.lanes[idx] = @intCast(lane);
                    self.visit(idx + 1, @max(cur_mk, fin));
                }
            }
        }
    };

    var s = Search{ .sp = spec, .horizon = horizon, .mem_cap = mem_cap, .reg_cap = reg_cap, .val_cap = val_cap };
    s.visit(0, 0);
    return s.best;
}

test "G32 independent tiny-DAG oracle parity, deliberate idling, duplicate operands, zero-dur & >32 fanout" {
    const alloc = testing.allocator;

    // ---- Part A: 5-task cross-cut + deliberate-idling DAG vs independent integer-tick oracle ----
    {
        // 0: S0 dur=1 out=20 scr=0 reg=10/0 (shared across 1 & 2)
        // 1: S1 dur=3 out=10 scr=30 reg=8/24 (deps=[0])
        // 2: S0 dur=2 out=30 scr=10 reg=16/8 (deps=[0])
        // 3: any dur=2 out=15 scr=20 reg=12/16 (deps=[1])
        // 4: S1 dur=1 out=10 scr=0 reg=8/4 (deps=[2,3])
        // Roots: [4, 2]
        const dur = [_]u16{ 1, 3, 2, 2, 1 };
        const mask = [_]u8{ 0b01, 0b10, 0b01, 0b11, 0b10 };
        const out_b = [_]u64{ 20, 10, 30, 15, 10 };
        const scr_b = [_]u64{ 0, 30, 10, 20, 0 };
        const out_r = [_]u32{ 10, 8, 16, 12, 8 };
        const scr_r = [_]u32{ 0, 24, 8, 16, 4 };
        const deps = [_][2]u8{ .{ 0, 1 }, .{ 0, 2 }, .{ 1, 3 }, .{ 2, 4 }, .{ 3, 4 } };
        const roots = [_]u8{ 4, 2 };
        const spec = TinyOracleSpec{
            .dur = &dur,
            .mask = &mask,
            .out_b = &out_b,
            .scr_b = &scr_b,
            .out_r = &out_r,
            .scr_r = &scr_r,
            .deps = &deps,
            .roots = &roots,
        };

        const SpecNode = struct {
            idx: u8,
            kids: lang.SmallIds(2),
            pub fn children(self: *const @This()) []const Id {
                return self.kids.slice();
            }
            pub fn childrenMut(self: *@This()) []Id {
                return self.kids.sliceMut();
            }
        };
        const SpecCF = struct {
            sp: TinyOracleSpec,
            pub fn nodeCost(self: *const @This(), n: *const SpecNode) f64 {
                return @floatFromInt(self.sp.dur[n.idx]);
            }
            pub fn outputBytes(self: *const @This(), n: *const SpecNode) u64 {
                return self.sp.out_b[n.idx];
            }
            pub fn scratchBytes(self: *const @This(), n: *const SpecNode) u64 {
                return self.sp.scr_b[n.idx];
            }
            pub fn outputRegs(self: *const @This(), n: *const SpecNode) u32 {
                return self.sp.out_r[n.idx];
            }
            pub fn scratchRegs(self: *const @This(), n: *const SpecNode) u32 {
                return self.sp.scr_r[n.idx];
            }
            pub fn streamMask(self: *const @This(), n: *const SpecNode) u8 {
                return self.sp.mask[n.idx];
            }
        };
        const cf = SpecCF{ .sp = spec };

        var dag = lang.DagExpr(SpecNode){};
        defer dag.deinit(alloc);
        try dag.nodes.append(alloc, .{ .idx = 0, .kids = .{} });
        try dag.nodes.append(alloc, .{ .idx = 1, .kids = lang.SmallIds(2).init(&.{Id.fromIndex(0)}) });
        try dag.nodes.append(alloc, .{ .idx = 2, .kids = lang.SmallIds(2).init(&.{Id.fromIndex(0)}) });
        try dag.nodes.append(alloc, .{ .idx = 3, .kids = lang.SmallIds(2).init(&.{Id.fromIndex(1)}) });
        try dag.nodes.append(alloc, .{ .idx = 4, .kids = lang.SmallIds(2).init(&.{ Id.fromIndex(2), Id.fromIndex(3) }) });
        try dag.roots.append(alloc, Id.fromIndex(4));
        try dag.roots.append(alloc, Id.fromIndex(2));

        // Conservative serial topological baseline (minimum live footprint, makespan = 9):
        // Order: 0[0..1](S0) -> 1[1..4](S1) -> 3[4..6](S1) -> 2[6..8](S0) -> 4[8..9](S1)
        const base_starts = [_]f64{ 0.0, 1.0, 6.0, 4.0, 8.0 };
        const base_finishes = [_]f64{ 1.0, 4.0, 8.0, 6.0, 9.0 };
        const base_streams = [_]u8{ 0, 1, 0, 1, 1 };

        // Note: at mem_cap=75, launching 1(out10+scr30) AND 2(out30+scr10) simultaneously with live 0(out20)
        // requires 20+40+40 = 100 > 75 -> solver MUST idle one stream at t=1 until t=3 or t=4!
        // Oracle-certified infeasible budget (`m = 65` has 0 valid schedules across the entire horizon):
        try testing.expectEqual(@as(?u16, null), solveIndependentTinyOracle(spec, 65, 46, 3));
        try testing.expectError(error.InfeasibleBudget, hw_sched.refineDagHardwareSchedule(
            SpecNode,
            SpecCF,
            alloc,
            &dag,
            &cf,
            &base_starts,
            &base_finishes,
            &base_streams,
            .{ .num_streams = 2, .memory_budget = 65, .register_budget = 46, .max_live_values = 3, .cap_to_incumbent_peaks = false, .max_states = 0 },
        ));

        const budgets = [_]struct { m: u64, r: u32, v: u32 }{
            .{ .m = 200, .r = 200, .v = 8 }, // unconstrained: full overlap
            .{ .m = 80, .r = 200, .v = 8 }, // intermediate memory: partial overlap + deliberate idling!
            .{ .m = 75, .r = 200, .v = 8 }, // minimum feasible memory!
            .{ .m = 200, .r = 58, .v = 8 }, // tight registers: forces deliberate idling!
            .{ .m = 200, .r = 200, .v = 3 }, // tight live-value ceiling
            .{ .m = 75, .r = 58, .v = 3 }, // simultaneous 3-resource tight ceiling
        };

        for (budgets) |b| {
            const expected = solveIndependentTinyOracle(spec, b.m, b.r, b.v).?;
            var res = try hw_sched.refineDagHardwareSchedule(
                SpecNode,
                SpecCF,
                alloc,
                &dag,
                &cf,
                &base_starts,
                &base_finishes,
                &base_streams,
                .{
                    .num_streams = 2,
                    .memory_budget = b.m,
                    .register_budget = b.r,
                    .max_live_values = b.v,
                    .cap_to_incumbent_peaks = false,
                    .max_states = 0,
                },
            );
            defer res.deinit(alloc);
            try testing.expect(res.is_exact and res.search_complete and !res.hit_limit);
            try testing.expect(res.witness_validated);
            try testing.expectApproxEqAbs(@as(f64, @floatFromInt(expected)), res.refined_metrics.makespan, 1e-9);
            try testing.expect(res.refined_metrics.makespan <= res.baseline_metrics.makespan);
            try testing.expect(res.refined_metrics.peak_bytes <= b.m);
            try testing.expect(res.refined_metrics.peak_regs <= b.r);
            try testing.expect(res.refined_metrics.peak_live_values <= b.v);
        }

        // Deliberate state-budget truncation (`max_states = 1`): must report `hit_limit = true`,
        // `is_exact = false`, `search_complete = false`, while remaining valid & non-worsening!
        var trunc = try hw_sched.refineDagHardwareSchedule(
            SpecNode,
            SpecCF,
            alloc,
            &dag,
            &cf,
            &base_starts,
            &base_finishes,
            &base_streams,
            .{
                .num_streams = 2,
                .memory_budget = 75,
                .register_budget = 200,
                .max_live_values = 8,
                .cap_to_incumbent_peaks = false,
                .max_states = 1,
            },
        );
        defer trunc.deinit(alloc);
        try testing.expect(trunc.hit_limit);
        try testing.expect(!trunc.is_exact and !trunc.search_complete);
        try testing.expect(trunc.witness_validated);
        try testing.expect(trunc.refined_metrics.makespan <= trunc.baseline_metrics.makespan);
        try testing.expect(trunc.refined_metrics.peak_bytes <= 75);
    }

    // ---- Part B: Duplicate operands (`join(x, x)`) + backward-indexed zero-duration chain (`2 -> 1 -> 0`) ----
    {
        const ZeroCF = struct {
            pub fn nodeCost(_: *const @This(), nd: *const PipeNode) f64 {
                return switch (nd.*) {
                    .leaf, .zero_op => 0.0,
                    else => 2.0,
                };
            }
            pub fn outputBytes(_: *const @This(), _: *const PipeNode) u64 {
                return 32;
            }
            pub fn streamMask(_: *const @This(), _: *const PipeNode) u8 {
                return 0b11;
            }
        };
        const zcf = ZeroCF{};

        // Non-topological indices: node 2 (leaf, dur=0) -> node 1 (zero_op, dur=0) -> node 0 (join_any(1, 1), dur=2)
        var dag = lang.DagExpr(PipeNode){};
        defer dag.deinit(alloc);
        try dag.nodes.append(alloc, .{ .join_any = .{ .tag = 9, .a = Id.fromIndex(1), .b = Id.fromIndex(1) } }); // 0
        try dag.nodes.append(alloc, .{ .zero_op = .{ .tag = 4, .a = Id.fromIndex(2) } }); // 1
        try dag.nodes.append(alloc, .{ .leaf = 11 }); // 2
        try dag.roots.append(alloc, Id.fromIndex(0));

        const bs = [_]f64{ 0.0, 0.0, 0.0 };
        const bf = [_]f64{ 2.0, 0.0, 0.0 };
        const bstr = [_]u8{ 0, 0, 0 };
        var res = try hw_sched.refineDagHardwareSchedule(PipeNode, ZeroCF, alloc, &dag, &zcf, &bs, &bf, &bstr, .{});
        defer res.deinit(alloc);
        try testing.expect(res.witness_validated and res.kept_incumbent);
        // Duplicate operand `join_any(1, 1)` charges `1` once: peak live is `{2, 1}` = 64 then `{1, 0}` = 64!
        try testing.expectEqual(@as(u64, 64), res.refined_metrics.peak_bytes);
        try testing.expectEqual(@as(u32, 2), res.refined_metrics.peak_live_values);
    }

    // ---- Part C: High-fanout (>32 consumers) & high-fanin (>16 inputs) lossless LIFO undo ----
    {
        const WideCF = struct {
            pub fn nodeCost(_: *const @This(), nd: *const PipeNode) f64 {
                return switch (nd.*) {
                    .leaf => 1.0,
                    .copy_s0 => 1.0,
                    .comp_s1 => 1.0,
                    .gather_many => 2.0,
                    else => 1.0,
                };
            }
            pub fn outputBytes(_: *const @This(), _: *const PipeNode) u64 {
                return 16;
            }
            pub fn streamMask(_: *const @This(), nd: *const PipeNode) u8 {
                return switch (nd.*) {
                    .copy_s0 => 0b01,
                    .comp_s1 => 0b10,
                    else => 0b11,
                };
            }
        };
        const wcf = WideCF{};

        // 1 shared leaf (index 0) consumed by 36 ops (18 copy_s0 + 18 comp_s1, > 32 old cap!),
        // followed by 2 `gather_many` nodes each consuming 18 inputs (> 16 old cap!), joined into 1 root!
        var dag = lang.DagExpr(PipeNode){};
        defer dag.deinit(alloc);
        try dag.nodes.append(alloc, .{ .leaf = 42 }); // 0
        var g0_ids: [18]Id = undefined;
        var g1_ids: [18]Id = undefined;
        for (0..18) |i| {
            const c0_idx: u32 = @intCast(dag.nodes.items.len);
            try dag.nodes.append(alloc, .{ .copy_s0 = .{ .tag = @intCast(i), .scale = 1, .a = Id.fromIndex(0) } });
            g0_ids[i] = Id.fromIndex(c0_idx);
            const c1_idx: u32 = @intCast(dag.nodes.items.len);
            try dag.nodes.append(alloc, .{ .comp_s1 = .{ .tag = @intCast(i), .bias = 1, .a = Id.fromIndex(0) } });
            g1_ids[i] = Id.fromIndex(c1_idx);
        }
        const gat0_idx: u32 = @intCast(dag.nodes.items.len);
        try dag.nodes.append(alloc, .{ .gather_many = lang.SmallIds(24).init(&g0_ids) });
        const gat1_idx: u32 = @intCast(dag.nodes.items.len);
        try dag.nodes.append(alloc, .{ .gather_many = lang.SmallIds(24).init(&g1_ids) });
        const root_idx: u32 = @intCast(dag.nodes.items.len);
        try dag.nodes.append(alloc, .{ .join_any = .{ .tag = 99, .a = Id.fromIndex(gat0_idx), .b = Id.fromIndex(gat1_idx) } });
        try dag.roots.append(alloc, Id.fromIndex(root_idx));

        const n = dag.nodes.items.len;
        const bs = try alloc.alloc(f64, n);
        defer alloc.free(bs);
        const bf = try alloc.alloc(f64, n);
        defer alloc.free(bf);
        const bstr = try alloc.alloc(u8, n);
        defer alloc.free(bstr);
        var cur_t: f64 = 0.0;
        for (0..n) |u| {
            const d = wcf.nodeCost(&dag.nodes.items[u]);
            const m = wcf.streamMask(&dag.nodes.items[u]);
            bs[u] = cur_t;
            bf[u] = cur_t + d;
            bstr[u] = if ((m & 0b01) != 0) 0 else 1;
            cur_t += d;
        }

        // Bounded `max_states = 96` forces active DFS backtracking across `finishNode`/`undoFinishNode`
        // on the 36-consumer leaf and 18-input gather nodes!
        var res = try hw_sched.refineDagHardwareSchedule(PipeNode, WideCF, alloc, &dag, &wcf, bs, bf, bstr, .{
            .num_streams = 2,
            .max_states = 96,
        });
        defer res.deinit(alloc);
        try testing.expect(res.witness_validated and res.improved);
        try testing.expect(res.refined_metrics.makespan < res.baseline_metrics.makespan);
    }
}

test "G32 fail-closed negative controls: cyclic, invalid, tampered, and over-budget schedules rejected" {
    const alloc = testing.allocator;

    const BaseCF = struct {
        bad_cost: ?f64 = null,
        bad_mask: ?u8 = null,
        req_alias: bool = false,
        huge_mem: bool = false,
        huge_reg: bool = false,

        pub fn nodeCost(self: *const @This(), _: *const PipeNode) f64 {
            return self.bad_cost orelse 2.0;
        }
        pub fn outputBytes(self: *const @This(), _: *const PipeNode) u64 {
            return if (self.huge_mem) std.math.maxInt(u64) - 4 else 64;
        }
        pub fn scratchBytes(self: *const @This(), _: *const PipeNode) u64 {
            return if (self.huge_mem) 16 else 16;
        }
        pub fn outputRegs(self: *const @This(), _: *const PipeNode) u32 {
            return if (self.huge_reg) std.math.maxInt(u32) - 2 else 8;
        }
        pub fn scratchRegs(self: *const @This(), _: *const PipeNode) u32 {
            return if (self.huge_reg) 8 else 4;
        }
        pub fn streamMask(self: *const @This(), nd: *const PipeNode) u8 {
            if (self.bad_mask) |m| return m;
            return switch (nd.*) {
                .copy_s0 => 0b01,
                .comp_s1 => 0b10,
                else => 0b11,
            };
        }
        pub fn aliasInput(_: *const @This(), nd: *const PipeNode) ?u32 {
            return switch (nd.*) {
                .copy_s0 => 0,
                else => null,
            };
        }
        pub fn requiresAlias(self: *const @This(), nd: *const PipeNode) bool {
            return self.req_alias and nd.* == .copy_s0;
        }
    };

    // Valid 3-node reference DAG: 0(leaf) -> 1(copy_s0) and 2(comp_s1)
    var dag = lang.DagExpr(PipeNode){};
    defer dag.deinit(alloc);
    try dag.nodes.append(alloc, .{ .leaf = 1 }); // 0
    try dag.nodes.append(alloc, .{ .copy_s0 = .{ .tag = 1, .scale = 1, .a = Id.fromIndex(0) } }); // 1 (S0)
    try dag.nodes.append(alloc, .{ .comp_s1 = .{ .tag = 2, .bias = 1, .a = Id.fromIndex(0) } }); // 2 (S1)
    try dag.roots.append(alloc, Id.fromIndex(1));
    try dag.roots.append(alloc, Id.fromIndex(2));

    const valid_s = [_]f64{ 0.0, 2.0, 4.0 };
    const valid_f = [_]f64{ 2.0, 4.0, 6.0 };
    const valid_str = [_]u8{ 0, 0, 1 };
    const cf = BaseCF{};

    // 1. Stream count & vertex cap errors
    try testing.expectError(error.InvalidStreams, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &cf, &valid_s, &valid_f, &valid_str, .{ .num_streams = 0 }));
    try testing.expectError(error.InvalidStreams, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &cf, &valid_s, &valid_f, &valid_str, .{ .num_streams = 3 }));
    try testing.expectError(error.GraphTooLarge, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &cf, &valid_s, &valid_f, &valid_str, .{ .max_vertices = 2 }));

    // 2. Empty DAG, empty roots, out-of-bounds child/root
    {
        var empty_dag = lang.DagExpr(PipeNode){};
        defer empty_dag.deinit(alloc);
        try testing.expectError(error.InvalidGraph, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &empty_dag, &cf, &.{}, &.{}, &.{}, .{}));

        var no_roots = lang.DagExpr(PipeNode){};
        defer no_roots.deinit(alloc);
        try no_roots.nodes.append(alloc, .{ .leaf = 0 });
        try testing.expectError(error.InvalidGraph, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &no_roots, &cf, &.{0.0}, &.{2.0}, &.{0}, .{}));

        var bad_root = lang.DagExpr(PipeNode){};
        defer bad_root.deinit(alloc);
        try bad_root.nodes.append(alloc, .{ .leaf = 0 });
        try bad_root.roots.append(alloc, Id.fromIndex(5));
        try testing.expectError(error.InvalidGraph, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &bad_root, &cf, &.{0.0}, &.{2.0}, &.{0}, .{}));

        var bad_child = lang.DagExpr(PipeNode){};
        defer bad_child.deinit(alloc);
        try bad_child.nodes.append(alloc, .{ .copy_s0 = .{ .tag = 1, .scale = 1, .a = Id.fromIndex(9) } });
        try bad_child.roots.append(alloc, Id.fromIndex(0));
        try testing.expectError(error.InvalidGraph, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &bad_child, &cf, &.{0.0}, &.{2.0}, &.{0}, .{}));
    }

    // 3. Cyclic graphs: self-loop, positive-duration 2-cycle, AND zero-duration 2-cycle at t=0!
    {
        var self_loop = lang.DagExpr(PipeNode){};
        defer self_loop.deinit(alloc);
        try self_loop.nodes.append(alloc, .{ .copy_s0 = .{ .tag = 1, .scale = 1, .a = Id.fromIndex(0) } });
        try self_loop.roots.append(alloc, Id.fromIndex(0));
        try testing.expectError(error.CycleDetected, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &self_loop, &cf, &.{0.0}, &.{2.0}, &.{0}, .{}));

        var cyc2 = lang.DagExpr(PipeNode){};
        defer cyc2.deinit(alloc);
        try cyc2.nodes.append(alloc, .{ .zero_op = .{ .tag = 1, .a = Id.fromIndex(1) } });
        try cyc2.nodes.append(alloc, .{ .zero_op = .{ .tag = 2, .a = Id.fromIndex(0) } });
        try cyc2.roots.append(alloc, Id.fromIndex(0));
        const zero_cf = BaseCF{ .bad_cost = 0.0 };
        try testing.expectError(error.CycleDetected, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &cyc2, &zero_cf, &.{ 0.0, 0.0 }, &.{ 0.0, 0.0 }, &.{ 0, 1 }, .{}));
    }

    // 4. Cost, alias, mask, and overflow model rejections
    try testing.expectError(error.InvalidCost, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &(BaseCF{ .bad_cost = -1.0 }), &valid_s, &valid_f, &valid_str, .{}));
    try testing.expectError(error.InvalidCost, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &(BaseCF{ .bad_cost = std.math.nan(f64) }), &valid_s, &valid_f, &valid_str, .{}));
    try testing.expectError(error.UnsupportedAlias, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &(BaseCF{ .req_alias = true }), &valid_s, &valid_f, &valid_str, .{}));
    try testing.expectError(error.InvalidStreams, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &(BaseCF{ .bad_mask = 0 }), &valid_s, &valid_f, &valid_str, .{}));
    try testing.expectError(error.StreamMaskViolation, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &cf, &valid_s, &valid_f, &.{ 0, 0, 0 }, .{ .num_streams = 1 }));
    try testing.expectError(error.InvalidMemoryModel, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &(BaseCF{ .huge_mem = true }), &valid_s, &valid_f, &valid_str, .{}));
    try testing.expectError(error.InvalidRegisterModel, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &(BaseCF{ .huge_reg = true }), &valid_s, &valid_f, &valid_str, .{}));

    // 5. Malformed timestamps, wrong affinity, dependency violation, stream overlap
    try testing.expectError(error.InvalidSchedule, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &cf, valid_s[0..2], &valid_f, &valid_str, .{}));
    try testing.expectError(error.InvalidSchedule, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &cf, &.{ -0.5, 2.0, 4.0 }, &.{ 1.5, 4.0, 6.0 }, &valid_str, .{}));
    try testing.expectError(error.InvalidSchedule, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &cf, &.{ std.math.nan(f64), 2.0, 4.0 }, &valid_f, &valid_str, .{}));
    try testing.expectError(error.InvalidSchedule, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &cf, &valid_s, &.{ 2.5, 4.0, 6.0 }, &valid_str, .{}));
    try testing.expectError(error.StreamMaskViolation, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &cf, &valid_s, &valid_f, &.{ 0, 1, 1 }, .{}));
    try testing.expectError(error.DependencyViolation, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &cf, &.{ 0.0, 1.5, 4.0 }, &.{ 2.0, 3.5, 6.0 }, &valid_str, .{}));
    // Stream 0 overlap: node 0 [0..2] on S0 and node 1 [2..4]? Valid. Force node 0 [0..3] (if dur=2 invalid) or put two independent S0 leaves at [0..2] & [1..3]:
    {
        var two_leaves = lang.DagExpr(PipeNode){};
        defer two_leaves.deinit(alloc);
        try two_leaves.nodes.append(alloc, .{ .leaf = 1 });
        try two_leaves.nodes.append(alloc, .{ .leaf = 2 });
        try two_leaves.roots.append(alloc, Id.fromIndex(0));
        try two_leaves.roots.append(alloc, Id.fromIndex(1));
        try testing.expectError(error.StreamOverlapViolation, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &two_leaves, &cf, &.{ 0.0, 1.0 }, &.{ 2.0, 3.0 }, &.{ 0, 0 }, .{}));
    }

    // 6. Over-budget baseline schedules rejected fail-closed (never silently returned!)
    try testing.expectError(error.InfeasibleBudget, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &cf, &valid_s, &valid_f, &valid_str, .{ .memory_budget = 64 }));
    try testing.expectError(error.InfeasibleBudget, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &cf, &valid_s, &valid_f, &valid_str, .{ .register_budget = 8 }));
    try testing.expectError(error.InfeasibleBudget, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &cf, &valid_s, &valid_f, &valid_str, .{ .max_live_values = 1 }));
    try testing.expectError(error.InfeasibleBudget, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &cf, &valid_s, &valid_f, &valid_str, .{ .makespan_budget = 5.0 }));
    try testing.expectError(error.InfeasibleBudget, hw_sched.refineDagHardwareSchedule(PipeNode, BaseCF, alloc, &dag, &cf, &valid_s, &valid_f, &valid_str, .{ .makespan_budget = -1.0 }));

    // 7. Hybrid wrapper negative controls (duplicate/invalid `HybridHwOp` rejected fail-closed)
    {
        var pt_dag = lang.DagExpr(PipeNode){};
        try pt_dag.nodes.append(alloc, .{ .leaf = 1 });
        try pt_dag.nodes.append(alloc, .{ .leaf = 2 });
        try pt_dag.roots.append(alloc, Id.fromIndex(0));
        try pt_dag.roots.append(alloc, Id.fromIndex(1));
        const dup_sched = try alloc.dupe(hybrid.HybridHwOp, &.{
            .{ .node_idx = 0, .stream = 0, .start_time = 0.0, .end_time = 2.0 },
            .{ .node_idx = 0, .stream = 1, .start_time = 0.0, .end_time = 2.0 },
        });
        var bad_pt = hybrid.HybridHwParetoPoint(PipeNode){
            .dag = pt_dag,
            .schedule = dup_sched,
            .cost = 4.0,
            .peak_bytes = 128,
            .makespan = 2.0,
        };
        defer bad_pt.deinit(alloc);
        try testing.expectError(error.InvalidSchedule, hybrid.refineHybridHwSchedule(PipeNode, BaseCF, alloc, &bad_pt, &cf, .{}));
    }
}

test "G32 non-worsening invariant on serial chains, single-region exact points, and peak-cap modes" {
    const alloc = testing.allocator;
    const SimpleCF = struct {
        pub const Cost = f64;
        pub fn nodeCost(_: *const @This(), _: *const PipeNode) f64 {
            return 3.0;
        }
        pub fn outputBytes(_: *const @This(), _: *const PipeNode) u64 {
            return 64;
        }
        pub fn scratchBytes(_: *const @This(), _: *const PipeNode) u64 {
            return 32;
        }
        pub fn streamMask(_: *const @This(), nd: *const PipeNode) u8 {
            return switch (nd.*) {
                .copy_s0 => 0b01,
                .comp_s1 => 0b10,
                else => 0b11,
            };
        }
    };
    const cf = SimpleCF{};

    // 1. Strictly serial chain (zero slack): must keep incumbent with exact same makespan!
    {
        var g = EGraph(PipeNode, NoAnalysis).init(alloc);
        defer g.deinit();
        var cur = try g.add(.{ .leaf = 0 });
        for (0..4) |i| {
            cur = try g.add(.{ .copy_s0 = .{ .tag = @intCast(i), .scale = 1, .a = cur } });
        }
        _ = try g.rebuild();
        var hres = try hybrid.extractHybridHwPareto(PipeNode, NoAnalysis, SimpleCF, alloc, &g, &cf, &.{cur}, .{ .num_streams = 2 });
        defer hres.deinit(alloc);
        try testing.expect(hres.is_exact and !hres.barrier_segmented);

        var ref = try hybrid.refineHybridHwSchedule(PipeNode, SimpleCF, alloc, &hres.points[0], &cf, .{
            .source_is_exact = hres.is_exact,
            .max_states = 0,
        });
        defer ref.deinit(alloc);
        try testing.expect(ref.kept_incumbent and !ref.improved);
        // Single-DAG refinement can certify `fixed_dag_exact`, NEVER unrestricted global e-graph optimality.
        try testing.expect(!ref.is_exact and !ref.search_complete and ref.fixed_dag_exact);
        try testing.expectEqual(ref.baseline_metrics.makespan, ref.refined_metrics.makespan);
    }

    // 2. `cap_to_incumbent_peaks = true` (default) vs `false` on a serial baseline of a parallel pair:
    // Serial baseline runs leaf0[0..3] then leaf1[3..6] then join[6..9] (makespan=9, peak=160).
    // Overlapping leaf0+leaf1 at [0..3] gives makespan=6, peak=192:
    //   - With `cap_to_incumbent_peaks = true`: peak stays <= 160, makespan stays 9 (kept_incumbent).
    //   - With `cap_to_incumbent_peaks = false, memory_budget = 256`: overlaps to makespan=6, peak=192!
    {
        var dag = lang.DagExpr(PipeNode){};
        defer dag.deinit(alloc);
        try dag.nodes.append(alloc, .{ .copy_s0 = .{ .tag = 1, .scale = 1, .a = Id.fromIndex(2) } }); // 0: S0 (deps 2)
        try dag.nodes.append(alloc, .{ .comp_s1 = .{ .tag = 2, .bias = 1, .a = Id.fromIndex(2) } }); // 1: S1 (deps 2)
        try dag.nodes.append(alloc, .{ .leaf = 5 }); // 2: shared leaf
        try dag.nodes.append(alloc, .{ .join_any = .{ .tag = 3, .a = Id.fromIndex(0), .b = Id.fromIndex(1) } }); // 3: root
        try dag.roots.append(alloc, Id.fromIndex(3));

        // Serial baseline: 2[0..3], 0[3..6], 1[6..9], 3[9..12] -> peak during 1[6..9] is out(2)+out(0)+out(1)+scr(1) = 64+64+64+32 = 224;
        // wait: if 0 and 1 have NO shared leaf (two independent leaves), serial peak is smaller than parallel peak!
        var indep = lang.DagExpr(PipeNode){};
        defer indep.deinit(alloc);
        try indep.nodes.append(alloc, .{ .leaf = 1 }); // 0
        try indep.nodes.append(alloc, .{ .leaf = 2 }); // 1
        try indep.nodes.append(alloc, .{ .join_any = .{ .tag = 3, .a = Id.fromIndex(0), .b = Id.fromIndex(1) } }); // 2
        try indep.roots.append(alloc, Id.fromIndex(2));
        // Serial: 0[0..3](96), 1[3..6](64+96=160), 2[6..9](64+64+96=224). Wait: 2 needs BOTH 0 and 1 so 224!
        // Make 0 and 1 two separate roots with scratch=128 so concurrent scratch exceeds serial scratch!
        const ScratchCF = struct {
            pub fn nodeCost(_: *const @This(), _: *const PipeNode) f64 {
                return 3.0;
            }
            pub fn outputBytes(_: *const @This(), _: *const PipeNode) u64 {
                return 32;
            }
            pub fn scratchBytes(_: *const @This(), _: *const PipeNode) u64 {
                return 128;
            }
            pub fn streamMask(_: *const @This(), _: *const PipeNode) u8 {
                return 0b11;
            }
        };
        const scf = ScratchCF{};
        var two_roots = lang.DagExpr(PipeNode){};
        defer two_roots.deinit(alloc);
        try two_roots.nodes.append(alloc, .{ .leaf = 10 });
        try two_roots.nodes.append(alloc, .{ .leaf = 20 });
        try two_roots.roots.append(alloc, Id.fromIndex(0));
        try two_roots.roots.append(alloc, Id.fromIndex(1));
        // Serial: 0[0..3] (peak = 32+128 = 160), 1[3..6] (peak = 32 + 32+128 = 192), makespan = 6.0.
        // Parallel: 0[0..3] + 1[0..3] (peak = 32+128 + 32+128 = 320), makespan = 3.0.
        const bs = [_]f64{ 0.0, 3.0 };
        const bf = [_]f64{ 3.0, 6.0 };
        const bstr = [_]u8{ 0, 1 };

        var capped = try hw_sched.refineDagHardwareSchedule(PipeNode, ScratchCF, alloc, &two_roots, &scf, &bs, &bf, &bstr, .{
            .cap_to_incumbent_peaks = true,
            .memory_budget = 512,
        });
        defer capped.deinit(alloc);
        try testing.expect(capped.kept_incumbent and !capped.improved);
        try testing.expectEqual(@as(u64, 192), capped.refined_metrics.peak_bytes);
        try testing.expectApproxEqAbs(@as(f64, 6.0), capped.refined_metrics.makespan, 1e-9);

        // Bounded default (`max_states = 512`) reports heuristic flags `is_exact = false, search_complete = false`!
        try testing.expect(!capped.is_exact and !capped.search_complete);

        var uncapped = try hw_sched.refineDagHardwareSchedule(PipeNode, ScratchCF, alloc, &two_roots, &scf, &bs, &bf, &bstr, .{
            .cap_to_incumbent_peaks = false,
            .memory_budget = 512,
        });
        defer uncapped.deinit(alloc);
        try testing.expect(uncapped.improved and !uncapped.kept_incumbent);
        try testing.expect(!uncapped.is_exact and !uncapped.search_complete);
        try testing.expectEqual(@as(u64, 320), uncapped.refined_metrics.peak_bytes);
        try testing.expectApproxEqAbs(@as(f64, 3.0), uncapped.refined_metrics.makespan, 1e-9);
    }
}

const OwnedLabelNode = struct {
    op: u8,
    label: []u8,
    kids: lang.SmallIds(2),

    pub fn children(self: *const @This()) []const Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.kids.sliceMut();
    }
    pub fn clone(self: @This(), allocator: Allocator) Allocator.Error!@This() {
        return .{
            .op = self.op,
            .label = try allocator.dupe(u8, self.label),
            .kids = self.kids,
        };
    }
    pub fn deinit(self: *@This(), allocator: Allocator) void {
        allocator.free(self.label);
        self.* = undefined;
    }
    pub fn matches(a: @This(), b: @This()) bool {
        return a.op == b.op and std.mem.eql(u8, a.label, b.label) and a.kids.eql(b.kids);
    }
};

fn oomHybridRefineFixture(allocator: Allocator) !void {
    const OwnedCF = struct {
        pub const Cost = f64;
        pub fn nodeCost(_: *const @This(), n: *const OwnedLabelNode) f64 {
            return switch (n.op) {
                0 => 2.0,
                1 => 4.0,
                2 => 2.0,
                else => 3.0,
            };
        }
        pub fn outputBytes(_: *const @This(), _: *const OwnedLabelNode) u64 {
            return 64;
        }
        pub fn scratchBytes(_: *const @This(), n: *const OwnedLabelNode) u64 {
            return if (n.op == 1) 32 else 0;
        }
        pub fn outputRegs(_: *const @This(), _: *const OwnedLabelNode) u32 {
            return 8;
        }
        pub fn scratchRegs(_: *const @This(), _: *const OwnedLabelNode) u32 {
            return 4;
        }
        pub fn streamMask(_: *const @This(), n: *const OwnedLabelNode) u8 {
            return switch (n.op) {
                0, 2 => 0b01,
                1 => 0b10,
                else => 0b11,
            };
        }
    };
    const cf = OwnedCF{};

    var g = EGraph(OwnedLabelNode, NoAnalysis).init(allocator);
    defer g.deinit();

    const mkNode = struct {
        fn make(a: Allocator, op: u8, txt: []const u8, ch: []const Id) !OwnedLabelNode {
            return .{
                .op = op,
                .label = try a.dupe(u8, txt),
                .kids = lang.SmallIds(2).init(ch),
            };
        }
    }.make;

    const addOwned = struct {
        fn put(eg_: *EGraph(OwnedLabelNode, NoAnalysis), a: Allocator, op: u8, txt: []const u8, ch: []const Id) !Id {
            var nd = try mkNode(a, op, txt, ch);
            defer nd.deinit(a);
            return eg_.add(nd);
        }
    }.put;

    const id0 = try addOwned(&g, allocator, 0, "in0", &.{});
    const id1 = try addOwned(&g, allocator, 0, "in1", &.{});
    const id_b0 = try addOwned(&g, allocator, 1, "comp0", &.{id0});
    const id_c0 = try addOwned(&g, allocator, 2, "copy0", &.{id1});
    const id_cut0 = try addOwned(&g, allocator, 3, "cut0", &.{ id_b0, id_c0 });
    const id_cyc = try addOwned(&g, allocator, 1, "cyc", &.{id_cut0});
    _ = try g.union_(id_b0, id_cyc);
    const id_ts0 = try addOwned(&g, allocator, 2, "tail_copy", &.{id_cut0});
    const id_ts1 = try addOwned(&g, allocator, 1, "tail_comp", &.{id_b0});
    const root = try addOwned(&g, allocator, 3, "root", &.{ id_ts0, id_ts1 });
    _ = try g.rebuild();

    var hres = try hybrid.extractHybridHwPareto(OwnedLabelNode, NoAnalysis, OwnedCF, allocator, &g, &cf, &.{root}, .{ .num_streams = 2 });
    defer hres.deinit(allocator);

    var ref = try hybrid.refineHybridHwSchedule(OwnedLabelNode, OwnedCF, allocator, &hres.points[hres.points.len - 1], &cf, .{
        .num_streams = 2,
        .max_states = 64,
        .source_is_exact = hres.is_exact,
    });
    defer ref.deinit(allocator);
    try testing.expect(ref.witness_validated);
    try testing.expect(ref.refined_metrics.makespan <= ref.baseline_metrics.makespan);
}

fn oomDagZeroDurFixture(allocator: Allocator) !void {
    const zcf = ZeroAuditCF{};
    var dag = try mkZeroAuditDag(allocator, &.{
        .{ .tag = 0, .d = 5.0, .b = 100, .sb = 0, .r = 1, .sr = 0, .mask = 0b01 },
        .{ .tag = 1, .d = 0.0, .b = 0, .sb = 100, .r = 0, .sr = 0, .mask = 0b10 },
        .{ .tag = 2, .d = 5.0, .b = 10, .sb = 0, .r = 1, .sr = 0, .mask = 0b10, .kids = lang.SmallIds(16).init(&.{Id.fromIndex(1)}) },
    }, &.{ 0, 2 });
    defer dag.deinit(allocator);
    var ref = try hw_sched.refineDagHardwareSchedule(
        ZeroAuditNode,
        ZeroAuditCF,
        allocator,
        &dag,
        &zcf,
        &.{ 5, 0, 0 },
        &.{ 10, 0, 5 },
        &.{ 0, 1, 1 },
        .{ .memory_budget = 110, .max_states = 0 },
    );
    defer ref.deinit(allocator);
    try testing.expect(ref.witness_validated and ref.is_exact);
}

test "G32 exhaustive OOM safety (checkAllAllocationFailures) including heap-owned Language payloads" {
    try oomHybridRefineFixture(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, oomHybridRefineFixture, .{});
    try oomDagZeroDurFixture(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, oomDagZeroDurFixture, .{});
}

const ZeroAuditNode = struct {
    tag: u32,
    d: f64 = 1.0,
    b: u64 = 1,
    sb: u64 = 0,
    r: u32 = 1,
    sr: u32 = 0,
    mask: u8 = 0b11,
    kids: lang.SmallIds(16) = .{},

    pub fn children(self: *const @This()) []const Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.kids.sliceMut();
    }
};

const ZeroAuditCF = struct {
    pub const Cost = f64;
    pub fn nodeCost(_: *const @This(), n: *const ZeroAuditNode) f64 {
        return n.d;
    }
    pub fn outputBytes(_: *const @This(), n: *const ZeroAuditNode) u64 {
        return n.b;
    }
    pub fn scratchBytes(_: *const @This(), n: *const ZeroAuditNode) u64 {
        return n.sb;
    }
    pub fn outputRegs(_: *const @This(), n: *const ZeroAuditNode) u32 {
        return n.r;
    }
    pub fn scratchRegs(_: *const @This(), n: *const ZeroAuditNode) u32 {
        return n.sr;
    }
    pub fn streamMask(_: *const @This(), n: *const ZeroAuditNode) u8 {
        return n.mask;
    }
};

fn mkZeroAuditDag(allocator: Allocator, nodes: []const ZeroAuditNode, roots: []const u32) !lang.DagExpr(ZeroAuditNode) {
    var d = lang.DagExpr(ZeroAuditNode){};
    errdefer d.deinit(allocator);
    try d.nodes.appendSlice(allocator, nodes);
    for (roots) |r| try d.roots.append(allocator, Id.fromIndex(r));
    return d;
}

test "G32 B2 regression: zero-duration phase ordering, scratch release, multi-zero Pareto order, and tampered orders" {
    const alloc = testing.allocator;
    const zcf = ZeroAuditCF{};

    // Counterexample A: rank-0 positive [0,5] on S0 alongside rank-1 zero [0,0] on S0 feeding rank-2 [0,5] on S1.
    {
        var dag = try mkZeroAuditDag(alloc, &.{
            .{ .tag = 0, .d = 5.0, .mask = 0b01 },
            .{ .tag = 1, .d = 0.0, .mask = 0b01 },
            .{ .tag = 2, .d = 5.0, .mask = 0b10, .kids = lang.SmallIds(16).init(&.{Id.fromIndex(1)}) },
        }, &.{ 0, 2 });
        defer dag.deinit(alloc);

        const direct = try hw_sched.verifyDagScheduleStrict(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, &.{ 0, 0, 0 }, &.{ 5, 0, 5 }, &.{ 0, 0, 1 }, 2);
        try testing.expectApproxEqAbs(@as(f64, 5.0), direct.metrics.makespan, 1e-12);
        // Also verify `verifyHardwareSchedule` handles zero-before-positive on the same lane cleanly.
        const hw_m = try hw_sched.verifyHardwareSchedule(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, &.{ 0, 0, 0 }, &.{ 5, 0, 5 }, &.{ 0, 0, 1 }, &.{ null, null, null }, 2);
        try testing.expectApproxEqAbs(@as(f64, 5.0), hw_m.makespan, 1e-12);

        var ref = try hw_sched.refineDagHardwareSchedule(
            ZeroAuditNode,
            ZeroAuditCF,
            alloc,
            &dag,
            &zcf,
            &.{ 5, 0, 0 },
            &.{ 10, 0, 5 },
            &.{ 0, 0, 1 },
            .{ .max_states = 0, .cap_to_incumbent_peaks = false },
        );
        defer ref.deinit(alloc);
        try testing.expect(ref.improved and ref.is_exact and ref.search_complete and !ref.hit_limit);
        try testing.expectApproxEqAbs(@as(f64, 5.0), ref.refined_metrics.makespan, 1e-12);
        const ord_ver = try hw_sched.verifyDagScheduleStrictOrdered(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, ref.starts, ref.finishes, ref.streams, ref.order, 2);
        try testing.expectEqual(ref.refined_metrics.peak_bytes, ord_ver.metrics.peak_bytes);

        // Tampered explicit orders must fail closed.
        try testing.expectError(error.InvalidSchedule, hw_sched.verifyDagScheduleStrictOrdered(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, &.{ 0, 0, 0 }, &.{ 5, 0, 5 }, &.{ 0, 0, 1 }, &.{ 0, 1, 2 }, 2)); // pos before zero at t=0
        try testing.expectError(error.InvalidSchedule, hw_sched.verifyDagScheduleStrictOrdered(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, &.{ 5, 0, 0 }, &.{ 10, 0, 5 }, &.{ 0, 0, 1 }, &.{ 0, 1, 2 }, 2)); // decreasing start time
        try testing.expectError(error.InvalidSchedule, hw_sched.verifyDagScheduleStrictOrdered(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, &.{ 0, 0, 0 }, &.{ 5, 0, 5 }, &.{ 0, 0, 1 }, &.{ 1, 1, 2 }, 2)); // duplicate node
        try testing.expectError(error.InvalidSchedule, hw_sched.verifyDagScheduleStrictOrdered(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, &.{ 0, 0, 0 }, &.{ 5, 0, 5 }, &.{ 0, 0, 1 }, &.{ 1, 0 }, 2)); // short order
    }

    // Counterexample B: dead zero-duration scratch (100 B) must complete and release BEFORE positive roots (100 B + 10 B = 110 B).
    {
        var dag = try mkZeroAuditDag(alloc, &.{
            .{ .tag = 0, .d = 5.0, .b = 100, .sb = 0, .r = 1, .sr = 0, .mask = 0b01 },
            .{ .tag = 1, .d = 0.0, .b = 0, .sb = 100, .r = 0, .sr = 0, .mask = 0b10 },
            .{ .tag = 2, .d = 5.0, .b = 10, .sb = 0, .r = 1, .sr = 0, .mask = 0b10 },
        }, &.{ 0, 2 });
        defer dag.deinit(alloc);

        const direct = try hw_sched.verifyDagScheduleStrict(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, &.{ 0, 0, 0 }, &.{ 5, 0, 5 }, &.{ 0, 1, 1 }, 2);
        try testing.expectEqual(@as(u64, 110), direct.metrics.peak_bytes);

        var ref = try hw_sched.refineDagHardwareSchedule(
            ZeroAuditNode,
            ZeroAuditCF,
            alloc,
            &dag,
            &zcf,
            &.{ 5, 0, 0 },
            &.{ 10, 0, 5 },
            &.{ 0, 1, 1 },
            .{ .memory_budget = 110, .max_states = 0 },
        );
        defer ref.deinit(alloc);
        try testing.expect(ref.improved and ref.is_exact and ref.search_complete);
        try testing.expectApproxEqAbs(@as(f64, 5.0), ref.refined_metrics.makespan, 1e-12);
        try testing.expectEqual(@as(u64, 110), ref.refined_metrics.peak_bytes);
    }

    // Counterexample C: two zero-duration ops at t=0 (root 100 B vs dead sink 100 B scratch) under 100 B cap.
    {
        var dag = try mkZeroAuditDag(alloc, &.{
            .{ .tag = 0, .d = 0.0, .b = 100, .sb = 0, .r = 1, .sr = 0, .mask = 0b01 },
            .{ .tag = 1, .d = 0.0, .b = 0, .sb = 100, .r = 0, .sr = 0, .mask = 0b10 },
        }, &.{0});
        defer dag.deinit(alloc);

        var ref = try hw_sched.refineDagHardwareSchedule(
            ZeroAuditNode,
            ZeroAuditCF,
            alloc,
            &dag,
            &zcf,
            &.{ 1, 0 },
            &.{ 1, 0 },
            &.{ 0, 1 },
            .{ .memory_budget = 100, .max_states = 0 },
        );
        defer ref.deinit(alloc);
        try testing.expect(ref.improved and ref.is_exact);
        try testing.expectApproxEqAbs(@as(f64, 0.0), ref.refined_metrics.makespan, 1e-12);
        try testing.expectEqual(@as(u64, 100), ref.refined_metrics.peak_bytes);
        const direct = try hw_sched.verifyDagScheduleStrict(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, ref.starts, ref.finishes, ref.streams, 2);
        try testing.expectEqual(@as(u64, 100), direct.metrics.peak_bytes);
    }

    // Counterexample D: byte-vs-register Pareto trade-off between two zero-duration roots at t=0.
    // Order [0, 1] -> peak (200 B, 10 R); order [1, 0] -> peak (100 B, 20 R).
    {
        var dag = try mkZeroAuditDag(alloc, &.{
            .{ .tag = 0, .d = 0.0, .b = 100, .sb = 0, .r = 0, .sr = 10, .mask = 0b01 },
            .{ .tag = 1, .d = 0.0, .b = 0, .sb = 100, .r = 10, .sr = 0, .mask = 0b10 },
        }, &.{ 0, 1 });
        defer dag.deinit(alloc);

        var mem_tight = try hw_sched.refineDagHardwareSchedule(
            ZeroAuditNode,
            ZeroAuditCF,
            alloc,
            &dag,
            &zcf,
            &.{ 1, 0 },
            &.{ 1, 0 },
            &.{ 0, 1 },
            .{ .memory_budget = 100, .register_budget = 20, .max_states = 0 },
        );
        defer mem_tight.deinit(alloc);
        try testing.expectApproxEqAbs(@as(f64, 0.0), mem_tight.refined_metrics.makespan, 1e-12);
        try testing.expectEqual(@as(u64, 100), mem_tight.refined_metrics.peak_bytes);
        try testing.expectEqual(@as(u32, 20), mem_tight.refined_metrics.peak_regs);
        try testing.expectEqualSlices(u32, &.{ 1, 0 }, mem_tight.order);

        var reg_tight = try hw_sched.refineDagHardwareSchedule(
            ZeroAuditNode,
            ZeroAuditCF,
            alloc,
            &dag,
            &zcf,
            &.{ 0, 1 },
            &.{ 0, 1 },
            &.{ 0, 1 },
            .{ .memory_budget = 200, .register_budget = 10, .max_states = 0 },
        );
        defer reg_tight.deinit(alloc);
        try testing.expectApproxEqAbs(@as(f64, 0.0), reg_tight.refined_metrics.makespan, 1e-12);
        try testing.expectEqual(@as(u64, 200), reg_tight.refined_metrics.peak_bytes);
        try testing.expectEqual(@as(u32, 10), reg_tight.refined_metrics.peak_regs);
        try testing.expectEqualSlices(u32, &.{ 0, 1 }, reg_tight.order);

        // Chaining `refineHybridHwSchedule` preserves the explicit witness order in `point.schedule`.
        const pt_dag = try mkZeroAuditDag(alloc, dag.nodes.items, &.{ 0, 1 });
        const pt_sched = try alloc.dupe(hybrid.HybridHwOp, &.{
            .{ .node_idx = 0, .stream = 0, .start_time = 0.0, .end_time = 0.0 },
            .{ .node_idx = 1, .stream = 1, .start_time = 0.0, .end_time = 0.0 },
        });
        var pt = hybrid.HybridHwParetoPoint(ZeroAuditNode){
            .dag = pt_dag,
            .schedule = pt_sched,
            .cost = 0.0,
            .peak_bytes = 200,
            .makespan = 0.0,
        };
        defer pt.deinit(alloc);
        var chained = try hybrid.refineHybridHwSchedule(ZeroAuditNode, ZeroAuditCF, alloc, &pt, &zcf, .{
            .memory_budget = 200,
            .register_budget = 10,
            .max_states = 0,
        });
        defer chained.deinit(alloc);
        try testing.expectEqual(@as(u64, 200), chained.refined_metrics.peak_bytes);
        try testing.expectEqual(@as(u32, 10), chained.refined_metrics.peak_regs);
        try testing.expectEqual(@as(u32, 0), chained.point.schedule[0].node_idx);
        try testing.expectEqual(@as(u32, 1), chained.point.schedule[1].node_idx);
    }

    // Non-causal zero-duration explicit order (parent before child at t=0) must return DependencyViolation.
    {
        var dag = try mkZeroAuditDag(alloc, &.{
            .{ .tag = 0, .d = 0.0, .mask = 0b01 },
            .{ .tag = 1, .d = 0.0, .mask = 0b01, .kids = lang.SmallIds(16).init(&.{Id.fromIndex(0)}) },
        }, &.{1});
        defer dag.deinit(alloc);
        try testing.expectError(
            error.DependencyViolation,
            hw_sched.verifyDagScheduleStrictOrdered(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, &.{ 0, 0 }, &.{ 0, 0 }, &.{ 0, 0 }, &.{ 1, 0 }, 2),
        );
    }
}

test "G32 B2 regression: 100-DAG independent brute-force exhaustive oracle covering zero-duration nodes" {
    const alloc = testing.allocator;
    const zcf = ZeroAuditCF{};

    const OState = struct {
        now: u16 = 0,
        status: [6]u8 = .{0} ** 6,
        end: [6]u16 = .{0} ** 6,
        lane: [6]u8 = .{0} ** 6,
        uses: [6]u8 = .{0} ** 6,
        bytes: u64 = 0,
        regs: u32 = 0,
        vals: u32 = 0,
    };
    const ExhaustiveZeroOracle = struct {
        ns: []const ZeroAuditNode,
        roots: [6]bool,
        k: usize,
        mb: u64,
        rb: u32,
        vb: u32,
        best: ?u16 = null,

        fn finish(self: *const @This(), s: *OState, u: usize) void {
            s.status[u] = 2;
            s.bytes -= self.ns[u].sb;
            s.regs -= self.ns[u].sr;
            const ch = self.ns[u].children();
            for (ch, 0..) |c, j| {
                if (std.mem.indexOfScalar(Id, ch[0..j], c) != null) continue;
                const ci = c.index();
                s.uses[ci] -= 1;
                if (s.uses[ci] == 0 and !self.roots[ci]) {
                    s.bytes -= self.ns[ci].b;
                    s.regs -= self.ns[ci].r;
                    s.vals -= 1;
                }
            }
            if (s.uses[u] == 0 and !self.roots[u]) {
                s.bytes -= self.ns[u].b;
                s.regs -= self.ns[u].r;
                s.vals -= 1;
            }
        }

        fn visit(self: *@This(), s: OState) void {
            if (self.best) |b| {
                if (s.now > b) return;
            }
            var complete = true;
            for (0..self.ns.len) |u| {
                if (s.status[u] != 2) complete = false;
            }
            if (complete) {
                self.best = if (self.best) |b| @min(b, s.now) else s.now;
                return;
            }
            for (self.ns, 0..) |nd, u| {
                if (s.status[u] != 0) continue;
                var ready = true;
                for (nd.children()) |c| {
                    if (s.status[c.index()] != 2) ready = false;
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
                    next.status[u] = 1;
                    next.lane[u] = @intCast(lane);
                    next.end[u] = s.now + @as(u16, @intFromFloat(nd.d));
                    if (nd.d == 0.0) self.finish(&next, u);
                    self.visit(next);
                }
            }
            var next_ev: ?u16 = null;
            for (0..self.ns.len) |u| {
                if (s.status[u] == 1) next_ev = if (next_ev) |et| @min(et, s.end[u]) else s.end[u];
            }
            if (next_ev) |et| {
                var next = s;
                next.now = et;
                for (0..self.ns.len) |u| {
                    if (next.status[u] == 1 and next.end[u] == et) self.finish(&next, u);
                }
                self.visit(next);
            }
        }

        fn solve(self: *@This()) ?u16 {
            var init_s = OState{};
            for (self.ns) |nd| {
                const ch = nd.children();
                for (ch, 0..) |c, j| {
                    if (std.mem.indexOfScalar(Id, ch[0..j], c) == null) init_s.uses[c.index()] += 1;
                }
            }
            self.visit(init_s);
            return self.best;
        }
    };

    var prng = std.Random.DefaultPrng.init(0x932a_a724);
    const rand = prng.random();

    for (0..100) |case_idx| {
        const n: usize = if (case_idx < 90) 4 else 5;
        var ns: [6]ZeroAuditNode = undefined;
        var bs: [6]f64 = undefined;
        var bf: [6]f64 = undefined;
        var bl: [6]u8 = undefined;
        var now: f64 = 0.0;
        var roots: [6]bool = .{false} ** 6;
        roots[n - 1] = true;
        if (case_idx % 3 == 0) roots[0] = true;

        for (0..n) |u| {
            const dur_u8: u8 = if (case_idx < 50) 1 + rand.uintLessThan(u8, 3) else rand.uintLessThan(u8, 4);
            ns[u] = .{
                .tag = @intCast(u),
                .d = @floatFromInt(dur_u8),
                .b = 1 + rand.uintLessThan(u64, 4),
                .sb = rand.uintLessThan(u64, 4),
                .r = 1 + rand.uintLessThan(u32, 3),
                .sr = rand.uintLessThan(u32, 3),
                .mask = 1 + rand.uintLessThan(u8, 3),
            };
            for (0..u) |v| {
                if (rand.boolean()) {
                    ns[u].kids.buf[ns[u].kids.len] = Id.fromIndex(v);
                    ns[u].kids.len += 1;
                }
            }
            if (u == n - 1 and ns[u].kids.len > 0 and case_idx % 5 == 0) {
                ns[u].kids.buf[ns[u].kids.len] = ns[u].kids.buf[0];
                ns[u].kids.len += 1;
            }
            bs[u] = now;
            bf[u] = now + ns[u].d;
            bl[u] = @intCast(@ctz(ns[u].mask));
            now = bf[u] + 1.0;
        }

        var dag = try mkZeroAuditDag(alloc, ns[0..n], &.{@intCast(n - 1)});
        defer dag.deinit(alloc);
        if (roots[0]) try dag.roots.append(alloc, Id.fromIndex(0));

        const base_vm = try hw_sched.verifyDagScheduleStrict(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, bs[0..n], bf[0..n], bl[0..n], 2);
        const cap = (case_idx % 2) == 0;
        const mb: u64 = if (cap) base_vm.metrics.peak_bytes else 64;
        const rb: u32 = if (cap) base_vm.metrics.peak_regs else 64;
        const vb: u32 = if (cap) base_vm.metrics.peak_live_values else 6;

        var oracle = ExhaustiveZeroOracle{ .ns = ns[0..n], .roots = roots, .k = 2, .mb = mb, .rb = rb, .vb = vb };
        const optimum = oracle.solve() orelse return error.OracleNoSolution;

        // Exact unbounded search (`max_states = 0`) must match the independent oracle 100/100 with 0 errors!
        var exact_res = try hw_sched.refineDagHardwareSchedule(
            ZeroAuditNode,
            ZeroAuditCF,
            alloc,
            &dag,
            &zcf,
            bs[0..n],
            bf[0..n],
            bl[0..n],
            .{
                .max_states = 0,
                .memory_budget = mb,
                .register_budget = rb,
                .max_live_values = vb,
                .cap_to_incumbent_peaks = cap,
            },
        );
        defer exact_res.deinit(alloc);

        try testing.expectApproxEqAbs(@as(f64, @floatFromInt(optimum)), exact_res.refined_metrics.makespan, 1e-12);
        try testing.expect(exact_res.is_exact and exact_res.search_complete and !exact_res.hit_limit and exact_res.witness_validated);
        try testing.expect(exact_res.refined_metrics.makespan <= exact_res.baseline_metrics.makespan);
        try testing.expect(exact_res.refined_metrics.peak_bytes <= mb);
        try testing.expect(exact_res.refined_metrics.peak_regs <= rb);
        try testing.expect(exact_res.refined_metrics.peak_live_values <= vb);
        const ord_check = try hw_sched.verifyDagScheduleStrictOrdered(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, exact_res.starts, exact_res.finishes, exact_res.streams, exact_res.order, 2);
        try testing.expectEqual(exact_res.refined_metrics.peak_bytes, ord_check.metrics.peak_bytes);
        try testing.expectEqual(exact_res.refined_metrics.peak_regs, ord_check.metrics.peak_regs);
        try testing.expectEqual(exact_res.refined_metrics.peak_live_values, ord_check.metrics.peak_live_values);

        // Bounded runs (`max_states = 1, 32`) must never error, never worsen, and always report heuristic flags!
        for ([_]usize{ 1, 32 }) |budget| {
            var bres = try hw_sched.refineDagHardwareSchedule(
                ZeroAuditNode,
                ZeroAuditCF,
                alloc,
                &dag,
                &zcf,
                bs[0..n],
                bf[0..n],
                bl[0..n],
                .{
                    .max_states = budget,
                    .memory_budget = mb,
                    .register_budget = rb,
                    .max_live_values = vb,
                    .cap_to_incumbent_peaks = cap,
                },
            );
            defer bres.deinit(alloc);
            try testing.expect(!bres.is_exact and !bres.search_complete and bres.witness_validated);
            try testing.expect(bres.refined_metrics.makespan <= base_vm.metrics.makespan);
            _ = try hw_sched.verifyDagScheduleStrict(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, bres.starts, bres.finishes, bres.streams, 2);
            _ = try hw_sched.verifyDagScheduleStrictOrdered(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, bres.starts, bres.finishes, bres.streams, bres.order, 2);
        }
    }
}

test "G32 B3 regression: strict duration consistency rejects positive collapse and large-timestamp slack" {
    const alloc = testing.allocator;
    const zcf = ZeroAuditCF{};

    // Negative control 1: d = 1e-10 collapsed to [0, 0] alongside d = 1.0 [0, 1] on same lane.
    {
        var dag = try mkZeroAuditDag(alloc, &.{
            .{ .tag = 0, .d = 1e-10, .b = 0, .r = 0, .mask = 0b01 },
            .{ .tag = 1, .d = 1.0, .b = 0, .r = 0, .mask = 0b01 },
        }, &.{ 0, 1 });
        defer dag.deinit(alloc);

        try testing.expectError(
            error.InvalidSchedule,
            hw_sched.verifyDagScheduleStrict(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, &.{ 0.0, 0.0 }, &.{ 0.0, 1.0 }, &.{ 0, 0 }, 1),
        );
        // Shrunk to non-zero 1e-15 must also be rejected.
        try testing.expectError(
            error.InvalidSchedule,
            hw_sched.verifyDagScheduleStrict(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, &.{ 0.0, 1e-15 }, &.{ 1e-15, 1.0 + 1e-15 }, &.{ 0, 0 }, 1),
        );
        // Legitimate non-overlapping [0, 1e-10] then [1e-10, 1 + 1e-10] must be accepted.
        const ok = try hw_sched.verifyDagScheduleStrict(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, &.{ 0.0, 1e-10 }, &.{ 1e-10, 1.0 + 1e-10 }, &.{ 0, 0 }, 1);
        try testing.expectApproxEqAbs(@as(f64, 1.0 + 1e-10), ok.metrics.makespan, 1e-15);
    }

    // Negative control 2: unit-duration task collapsed or shrunk at large absolute timestamp 1e12 / 1e16.
    {
        var dag = try mkZeroAuditDag(alloc, &.{
            .{ .tag = 0, .d = 1.0, .mask = 0b01 },
        }, &.{0});
        defer dag.deinit(alloc);

        try testing.expectError(
            error.InvalidSchedule,
            hw_sched.verifyDagScheduleStrict(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, &.{1e12}, &.{1e12}, &.{0}, 1),
        );
        try testing.expectError(
            error.InvalidSchedule,
            hw_sched.verifyDagScheduleStrict(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, &.{1e12}, &.{1e12 + 0.5}, &.{0}, 1),
        );
        try testing.expectError(
            error.InvalidSchedule,
            hw_sched.verifyDagScheduleStrict(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, &.{1e12}, &.{1e12 + 0.999}, &.{0}, 1),
        );
        // Unrepresentable time-origin where `1e16 + 1.0 == 1e16` in IEEE-754 `f64` fails closed.
        try testing.expectError(
            error.InvalidSchedule,
            hw_sched.verifyDagScheduleStrict(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, &.{1e16}, &.{1e16}, &.{0}, 1),
        );
        try testing.expectError(
            error.InvalidSchedule,
            hw_sched.verifyDagScheduleStrict(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, &.{1e16}, &.{1e16 + 2.0}, &.{0}, 1),
        );
        // Exact `[1e12, 1e12 + 1.0]` is representable and valid.
        const ok = try hw_sched.verifyDagScheduleStrict(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &dag, &.{1e12}, &.{1e12 + 1.0}, &.{0}, 1);
        try testing.expectApproxEqAbs(@as(f64, 1e12 + 1.0), ok.metrics.makespan, 1e-6);
    }

    // Negative control 3: zero-duration task inflated to non-zero, and shifted fractional stage sum positive control.
    {
        var zdag = try mkZeroAuditDag(alloc, &.{.{ .tag = 0, .d = 0.0, .mask = 0b01 }}, &.{0});
        defer zdag.deinit(alloc);
        try testing.expectError(
            error.InvalidSchedule,
            hw_sched.verifyDagScheduleStrict(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &zdag, &.{5.0}, &.{5.0 + 1e-12}, &.{0}, 1),
        );
        _ = try hw_sched.verifyDagScheduleStrict(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &zdag, &.{5.0}, &.{5.0}, &.{0}, 1);

        var fdag = try mkZeroAuditDag(alloc, &.{.{ .tag = 0, .d = 0.3, .mask = 0b01 }}, &.{0});
        defer fdag.deinit(alloc);
        const shifted_st: f64 = 100.0 + 0.1;
        const shifted_fn: f64 = 100.0 + (0.1 + 0.3);
        _ = try hw_sched.verifyDagScheduleStrict(ZeroAuditNode, ZeroAuditCF, alloc, &zcf, &fdag, &.{shifted_st}, &.{shifted_fn}, &.{0}, 1);
    }
}

test "G32 B4 regression: refineHybridHwSchedule never promotes source_is_exact to global e-graph optimality" {
    const alloc = testing.allocator;
    const ParetoChoice = union(enum) {
        slow: u32,
        fast: u32,

        pub fn children(_: *const @This()) []const Id {
            return &.{};
        }
        pub fn childrenMut(_: *@This()) []Id {
            return &.{};
        }
    };
    const ParetoCF = struct {
        pub const Cost = f64;
        pub fn nodeCost(_: *const @This(), n: *const ParetoChoice) f64 {
            return if (n.* == .slow) 9.0 else 2.0;
        }
        pub fn outputBytes(_: *const @This(), n: *const ParetoChoice) u64 {
            return if (n.* == .slow) 3 else 12;
        }
    };
    const pcf = ParetoCF{};

    var g = EGraph(ParetoChoice, NoAnalysis).init(alloc);
    defer g.deinit();
    const slow = try g.add(.{ .slow = 7 });
    const fast = try g.add(.{ .fast = 7 });
    _ = try g.union_(slow, fast);
    _ = try g.rebuild();

    var source = try hybrid.extractHybridHwPareto(ParetoChoice, NoAnalysis, ParetoCF, alloc, &g, &pcf, &.{slow}, .{});
    defer source.deinit(alloc);
    try testing.expect(source.is_exact);
    try testing.expectEqual(@as(usize, 2), source.points.len);

    var slow_idx: ?usize = null;
    for (source.points, 0..) |pt, i| {
        if (pt.makespan == 9.0 and pt.peak_bytes == 3) slow_idx = i;
    }
    try testing.expect(slow_idx != null);

    // Refining the slow (mk=9, 3B) point under relaxed memory_budget=20 where `fast` (mk=2, 12B) is feasible:
    // fixed_dag_exact is true (for this fixed DAG), while global `is_exact` and `search_complete` MUST be false!
    var ref = try hybrid.refineHybridHwSchedule(ParetoChoice, ParetoCF, alloc, &source.points[slow_idx.?], &pcf, .{
        .max_states = 0,
        .source_is_exact = source.is_exact,
        .cap_to_incumbent_peaks = false,
        .memory_budget = 20,
    });
    defer ref.deinit(alloc);
    try testing.expectApproxEqAbs(@as(f64, 9.0), ref.refined_metrics.makespan, 1e-12);
    try testing.expect(ref.fixed_dag_exact);
    try testing.expect(!ref.is_exact and !ref.search_complete);
    try testing.expect(ref.witness_validated);

    // Full `(source_is_exact x max_states)` matrix: global flags are ALWAYS false!
    for ([_]bool{ false, true }) |src_flag| {
        for ([_]usize{ 0, 1, 64 }) |budget| {
            var mref = try hybrid.refineHybridHwSchedule(ParetoChoice, ParetoCF, alloc, &source.points[slow_idx.?], &pcf, .{
                .max_states = budget,
                .source_is_exact = src_flag,
            });
            defer mref.deinit(alloc);
            try testing.expectEqual(budget == 0, mref.fixed_dag_exact);
            try testing.expect(!mref.is_exact and !mref.search_complete);
            try testing.expect(mref.witness_validated);
        }
    }
}
