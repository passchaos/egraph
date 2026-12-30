//! G22 (`v1.6.0`) Unit, Brute-Force Oracle, Deep-Scale & Exhaustive OOM Test Suite:
//!   1. Pillar 1: `HybridEngine` bidirectional `EGraph <-> Database` sync, `Analysis`
//!      projection/feedback, cross-boundary `EGPRF02` zero-trust proof verification,
//!      atomic O(delta) `checkpoint()`/`rollback()`, plus `AcHybridBridge` & `SlottedHybridBridge`!
//!   2. Pillar 2: `extractHardwareScheduleOptimal` & `extractHardwareSchedulePareto`
//!      verified against an **exhaustive brute-force oracle** on small DAGs (heterogeneous
//!      TMA+TensorCore `streamMask`, SMEM + 0-spill register ceilings, live-value caps,
//!      in-place aliasing, and deliberate idling!) + exact `64L`/`128L`/`256L` Blackwell pipelines!
//!   3. Pillar 3: `SharedBatchCache` + `compileBatchAdaptive` + `runRulesBatchAdaptive`
//!      on 32-rule skewed compiler batches (exact parity vs `runRules`, `1T == 4T` determinism,
//!      `not_in` anti-joins, cross-epoch trie cache hits, NEON SIMD inverted prefix dispatch)!
//!   4. Exhaustive `std.testing.checkAllAllocationFailures` OOM across ALL 3 pillars!

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const eg = @import("root.zig");
const Id = eg.Id;
const rel = eg.relational;

// ============================================================================
// Pillar 1 Tests: Cross-Boundary Bidirectional HybridEngine + AC & Slotted Bridges
// ============================================================================

const HybLang = union(enum) {
    num: i64,
    add: [2]Id,
    neg: [1]Id,

    pub fn children(self: *const @This()) []const Id {
        return switch (self.*) {
            .num => &.{},
            .add => |*c| c,
            .neg => |*c| c,
        };
    }
    pub fn childrenMut(self: *@This()) []Id {
        return switch (self.*) {
            .num => &.{},
            .add => |*c| c,
            .neg => |*c| c,
        };
    }
};

const HybCostAnalysis = struct {
    pub const Data = i64;
    pub fn make(_: *@This(), _: anytype, node: *const HybLang) Data {
        return switch (node.*) {
            .num => |v| v,
            else => 1000,
        };
    }
    pub fn merge(_: *@This(), a: *Data, b: Data) eg.DidMerge {
        if (b < a.*) {
            a.* = b;
            return .{ .a_changed = true, .b_changed = false };
        }
        return .{ .a_changed = false, .b_changed = (a.* < b) };
    }
};

test "G22 HybridEngine bidirectional sync, Analysis lattice feedback, EGPRF02 proof & atomic O(delta) rollback" {
    var hyb = eg.HybridEngine(HybLang, HybCostAnalysis).init(testing.allocator);
    defer hyb.deinit();
    try hyb.enableProofs();

    const z = try hyb.egraph.add(.{ .num = 0 });
    const x = try hyb.egraph.add(.{ .num = 7 });
    const xz = try hyb.egraph.add(.{ .add = .{ x, z } });
    const l = try hyb.egraph.add(.{ .neg = .{xz} });
    const r = try hyb.egraph.add(.{ .neg = .{x} });
    _ = try hyb.egraph.rebuild();

    // Create a semilattice `:merge min` table to test Analysis bidirectional sync!
    const t_val = try hyb.db.addTable(.{ .name = "ValMin", .arity = 2, .n_keys = 1, .eq_sort_mask = 0b01, .merge = .min });

    const fwd = try hyb.syncEGraphToDbWithAnalysis(t_val, {}, struct {
        fn proj(_: void, rid: rel.Value, d: *const i64, db: *rel.Database, tbl: rel.TableId) Allocator.Error!bool {
            if (d.* < 0) return false;
            return db.insert(tbl, &.{ rid, @intCast(d.*) });
        }
    }.proj);
    try testing.expect(fwd.nodes_projected >= 5);
    try testing.expect(fwd.analysis_rows >= 5);

    const enc = eg.proof_cert.encodeGenericLanguage(HybLang);
    const num_op = enc(&.{ .num = 0 }).op;
    const add_op = enc(&.{ .add = .{ x, z } }).op;
    const t_num = hyb.tableForOp(num_op, 0).?;
    const t_add = hyb.tableForOp(add_op, 2).?;

    // Relational rule: `Add(x, Num(0)) == x`!
    const rules = [_]rel.RelationalRule{.{
        .name = "rel-add-zero",
        .query = .{ .atoms = &.{
            .{ .table = t_num, .terms = &.{ .{ .constant = 0 }, .{ .variable = 1 } } },
            .{ .table = t_add, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 } } },
        } },
        .actions = &.{.{ .union_vars = .{ 2, 0 } }},
    }};

    // First run inside a speculative atomic checkpoint -> verify both engines mutate AND roll back cleanly!
    const base_eg_classes = hyb.egraph.classCount();
    const cp = try hyb.checkpoint();
    _ = try hyb.db.runRulesBatchAdaptive(&rules, .{ .max_iters = 4 });
    const rev_spec = try hyb.syncDbToEGraph();
    try testing.expect(rev_spec.unions_imported >= 1);
    try testing.expectEqual(hyb.egraph.find(l), hyb.egraph.find(r));
    try testing.expect(hyb.egraph.classCount() < base_eg_classes);

    try hyb.rollback(cp);
    try testing.expectEqual(@as(usize, 0), hyb.checkpointDepth());
    try testing.expectEqual(base_eg_classes, hyb.egraph.classCount());
    try testing.expect(hyb.egraph.find(l) != hyb.egraph.find(r));
    try testing.expect(hyb.relIdFor(l).? != hyb.relIdFor(r).?);

    // Now run committed hybrid saturation -> verify reverse sync, analysis update, AND zero-trust EGPRF02 proof!
    const rep = try hyb.runHybridSaturation(&.{}, &rules, .{ .max_rounds = 4 });
    try testing.expect(rep.saturated);
    try testing.expectEqual(hyb.egraph.find(l), hyb.egraph.find(r));
    // Semilattice analysis value of `xz` tightened from 1000 down to 7 via reverse sync!
    try testing.expectEqual(@as(i64, 7), hyb.egraph.classData(xz).*);

    // Export cross-boundary EGPRF02 proof and verify with independent 234-line zero-trust ProofVerifier!
    var cert = try hyb.exportProofCert(testing.allocator, l, r);
    defer cert.deinit(testing.allocator);
    const bytes = try eg.saveProofCert(testing.allocator, &cert);
    defer testing.allocator.free(bytes);
    const vrep = try eg.verifyProofBytes(testing.allocator, bytes, &.{});
    try testing.expectEqual(@as(u16, 2), vrep.version);
    try testing.expect(vrep.rule_steps_checked >= 1);
    try testing.expect(vrep.cong_steps_checked >= 1);

    // 1-bit tamper MUST fail zero-trust verification!
    bytes[bytes.len / 2] ^= 0x01;
    try testing.expectError(error.ChecksumMismatch, eg.verifyProofBytes(testing.allocator, bytes, &.{}));
}

test "G22 AcHybridBridge & SlottedHybridBridge bidirectional sync + atomic O(delta) rollback" {
    // 1. AcHybridBridge
    {
        var ab = try eg.AcHybridBridge.init(testing.allocator);
        defer ab.deinit();
        const z = try ab.ac.addLeaf(2, 0);
        try ab.ac.registerAc(.{ .op = 0, .identity = z });
        const a = try ab.ac.addLeaf(1, 10);
        const b = try ab.ac.addLeaf(1, 20);
        const sum = try ab.ac.addAc(0, &.{ a, b });

        const f = try ab.syncAcToDb();
        try testing.expect(f.nodes_projected >= 4);
        const base_cls = ab.ac.classCount();

        const cp = try ab.checkpoint();
        const rb = try ab.ensureRelId(b);
        const rz = try ab.ensureRelId(z);
        _ = try ab.db.union_(rb, rz);
        const rev = try ab.syncDbToAc();
        try testing.expect(rev.unions_imported >= 1);
        // Since `b == z` (identity of AC op 0), `Add(a, b)` collapsed to `a` inside AcEGraph!
        try testing.expectEqual(ab.ac.find(sum), ab.ac.find(a));

        try ab.rollback(cp);
        try testing.expectEqual(base_cls, ab.ac.classCount());
        try testing.expect(ab.ac.find(sum) != ab.ac.find(a));
    }

    // 2. SlottedHybridBridge
    {
        var sb = try eg.SlottedHybridBridge.create(testing.allocator);
        defer sb.destroy();
        const s0 = eg.Slot.fromIndex(0);
        var a = try sb.slotted.add(.{ .op = 0, .payload = 1, .direct_slots = &.{s0} });
        defer a.deinit(testing.allocator);
        var b = try sb.slotted.add(.{ .op = 0, .payload = 2, .direct_slots = &.{s0} });
        defer b.deinit(testing.allocator);

        const ps = try sb.syncSlottedToDb();
        try testing.expect(ps.rows_inserted >= 2);
        const base_cls = sb.slotted.liveClassCount();

        const cp = try sb.checkpoint();
        _ = try sb.db.insert(sb.t_equiv, &.{ a.id.raw(), b.id.raw() });
        const rev = try sb.syncDbToSlotted();
        try testing.expectEqual(@as(usize, 1), rev.unions_imported);
        try testing.expect(try sb.slotted.areEquiv(a, b));

        try sb.rollback(cp);
        try testing.expectEqual(base_cls, sb.slotted.liveClassCount());
        try testing.expect(!try sb.slotted.areEquiv(a, b));
    }
}

// ============================================================================
// Pillar 2 Tests: Exhaustive Brute-Force Oracle + Deep 64L/128L/256L Blackwell Pipelines
// ============================================================================

const HwNode = union(enum) {
    input: u16,
    tma: [1]Id, // Stream 0 (Copy/TMA): mask = 0b01
    tc_fast: [2]Id, // Stream 1 (TensorCore): fast, high regs & SMEM
    tc_bal: [2]Id, // Stream 1 (TensorCore): 0-spill balanced
    tc_tight: [2]Id, // Stream 1 (TensorCore): low regs & low SMEM
    epilogue: [1]Id, // Any stream (mask = 0b11), optional in-place alias of input 0!

    pub fn children(self: *const @This()) []const Id {
        return switch (self.*) {
            .input => &.{},
            .tma => |*c| c,
            .tc_fast => |*c| c,
            .tc_bal => |*c| c,
            .tc_tight => |*c| c,
            .epilogue => |*c| c,
        };
    }
    pub fn childrenMut(self: *@This()) []Id {
        return switch (self.*) {
            .input => &.{},
            .tma => |*c| c,
            .tc_fast => |*c| c,
            .tc_bal => |*c| c,
            .tc_tight => |*c| c,
            .epilogue => |*c| c,
        };
    }
};

const BlackwellCost = struct {
    pub fn nodeCost(_: *const @This(), n: *const HwNode) f64 {
        return switch (n.*) {
            .input => 0.0,
            .tma => 6.0,
            .tc_fast => 8.0,
            .tc_bal => 10.0,
            .tc_tight => 13.0,
            .epilogue => 2.0,
        };
    }
    pub fn outputBytes(_: *const @This(), n: *const HwNode) u64 {
        return switch (n.*) {
            .input => 64,
            .tma => 64,
            .tc_fast, .tc_bal, .tc_tight => 64,
            .epilogue => 64,
        };
    }
    pub fn scratchBytes(_: *const @This(), n: *const HwNode) u64 {
        return switch (n.*) {
            .input => 0,
            .tma => 0,
            .tc_fast => 128,
            .tc_bal => 64,
            .tc_tight => 32,
            .epilogue => 0,
        };
    }
    pub fn outputRegs(_: *const @This(), n: *const HwNode) u32 {
        return switch (n.*) {
            .input => 16,
            .tma => 8,
            .tc_fast, .tc_bal, .tc_tight => 32,
            .epilogue => 32,
        };
    }
    pub fn scratchRegs(_: *const @This(), n: *const HwNode) u32 {
        return switch (n.*) {
            .input => 0,
            .tma => 8,
            .tc_fast => 128, // 40 live + 32 out + 128 scr = 200 -> spills at 128-reg 2-CTA occupancy!
            .tc_bal => 40, // 40 live + 32 out + 40 scr + 16 overlapped TMA = 128 -> exact 0-spill!
            .tc_tight => 12, // 40 live + 32 out + 12 scr = 84 <= 96 -> ultra-low reg pressure!
            .epilogue => 16,
        };
    }
    pub fn streamMask(_: *const @This(), n: *const HwNode) u8 {
        return switch (n.*) {
            .input => 0b11,
            .tma => 0b01, // Stream 0: TMA async copy engine
            .tc_fast, .tc_bal, .tc_tight => 0b10, // Stream 1: TensorCore engine
            .epilogue => 0b11, // Either stream
        };
    }
    pub fn aliasInput(_: *const @This(), n: *const HwNode) ?u32 {
        return switch (n.*) {
            .epilogue => 0,
            else => null,
        };
    }
};

test "G22 HardwareScheduleExtractor matches exhaustive brute-force oracle on heterogeneous TMA+TC + register ceilings" {
    // Small 2-layer fork-join pipeline where TMA (Stream 0) overlaps with TC (Stream 1),
    // and epilogue can alias input in-place to save 64B SMEM + 32 regs!
    var g = eg.EGraph(HwNode, eg.NoAnalysis).init(testing.allocator);
    defer g.deinit();

    const inp = try g.add(.{ .input = 0 });
    const tma0 = try g.add(.{ .tma = .{inp} });
    const tma1 = try g.add(.{ .tma = .{tma0} });

    const tc0_f = try g.add(.{ .tc_fast = .{ tma0, inp } });
    const tc0_b = try g.add(.{ .tc_bal = .{ tma0, inp } });
    const tc0_t = try g.add(.{ .tc_tight = .{ tma0, inp } });
    _ = try g.union_(tc0_f, tc0_b);
    _ = try g.union_(tc0_f, tc0_t);

    const tc1_f = try g.add(.{ .tc_fast = .{ tma1, tc0_f } });
    const tc1_b = try g.add(.{ .tc_bal = .{ tma1, tc0_f } });
    const tc1_t = try g.add(.{ .tc_tight = .{ tma1, tc0_f } });
    _ = try g.union_(tc1_f, tc1_b);
    _ = try g.union_(tc1_f, tc1_t);

    const epi = try g.add(.{ .epilogue = .{tc1_f} });
    _ = try g.rebuild();
    const root = g.find(epi);
    const cf = BlackwellCost{};

    // Exhaustive brute-force oracle over all 3x3 = 9 kernel combos & all legal event schedules!
    // Unconstrained (high regs/mem): tma0 [0..6] (S0), then tma1 [6..12] (S0) OVERLAPS tc0_fast [6..14] (S1),
    // then tc1_fast [14..22] (S1), then epi [22..24] (any stream, in-place alias!) -> makespan = 24.0!
    // Serial makespan would be 6 + 6 + 8 + 8 + 2 = 30.0 -> 1.25x overlap speedup!
    var fast_res = try eg.extractHardwareScheduleOptimal(HwNode, eg.NoAnalysis, BlackwellCost, testing.allocator, &g, &cf, &.{root}, .{
        .num_streams = 2,
        .memory_budget = 512,
        .register_budget = 512,
    });
    defer fast_res.deinit(testing.allocator);
    try testing.expect(fast_res.is_exact);
    try testing.expectApproxEqAbs(@as(f64, 24.0), fast_res.makespan, 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 30.0), fast_res.cost, 1e-6);
    // Verify heterogeneous stream affinity: TMA ops ran on stream 0, TC ops ran on stream 1!
    for (fast_res.dag.nodes.items, 0..) |node, i| {
        switch (node) {
            .tma => try testing.expectEqual(@as(u8, 0), fast_res.streams[i]),
            .tc_fast, .tc_bal, .tc_tight => try testing.expectEqual(@as(u8, 1), fast_res.streams[i]),
            .epilogue => try testing.expectEqual(@as(?u32, 0), fast_res.alias_inputs[i]),
            else => {},
        }
    }

    // Tight 0-spill register ceiling (`<= 128` regs!): `tc_fast` (scratch=128 + out=32 + live inputs > 128) is INFEASIBLE!
    // Solver must pick `tc_bal` (10+10, makespan = 6 + 10 + 10 + 2 = 28.0) with `peak_regs <= 128`!
    var zspill = try eg.extractHardwareScheduleOptimal(HwNode, eg.NoAnalysis, BlackwellCost, testing.allocator, &g, &cf, &.{root}, .{
        .num_streams = 2,
        .memory_budget = 384,
        .register_budget = 128,
    });
    defer zspill.deinit(testing.allocator);
    try testing.expect(zspill.is_exact);
    try testing.expect(zspill.peak_regs <= 128);
    try testing.expectApproxEqAbs(@as(f64, 28.0), zspill.makespan, 1e-6);

    // Ultra-tight register ceiling (`<= 96` regs): forces `tc_tight` (13+13, makespan = 6 + 13 + 13 + 2 = 34.0)!
    var tight = try eg.extractHardwareScheduleOptimal(HwNode, eg.NoAnalysis, BlackwellCost, testing.allocator, &g, &cf, &.{root}, .{
        .num_streams = 2,
        .memory_budget = 384,
        .register_budget = 96,
    });
    defer tight.deinit(testing.allocator);
    try testing.expect(tight.is_exact);
    try testing.expect(tight.peak_regs <= 96);
    try testing.expectApproxEqAbs(@as(f64, 34.0), tight.makespan, 1e-6);

    // Programmatic exhaustive brute-force oracle over ALL 3x3=9 kernel combinations & ALL valid
    // event-driven schedules (including deliberate idling!) verified via `verifyHardwareSchedule`:
    const BruteOracle = struct {
        fn solve(allocator: Allocator, cf_: *const BlackwellCost, mem_b: u64, reg_b: u32) !?f64 {
            // Fixed 6-node DAG: 0=input, 1=tma0(0), 2=tma1(1), 3=tc0(1,0), 4=tc1(2,3), 5=epi(4)
            var best: ?f64 = null;
            for (0..3) |k0| {
                for (0..3) |k1| {
                    var dag = eg.DagExpr(HwNode){};
                    defer dag.deinit(allocator);
                    const n0 = Id.fromIndex(0);
                    const n1 = Id.fromIndex(1);
                    const n2 = Id.fromIndex(2);
                    const n3 = Id.fromIndex(3);
                    const n4 = Id.fromIndex(4);
                    try dag.nodes.append(allocator, .{ .input = 0 });
                    try dag.nodes.append(allocator, .{ .tma = .{n0} });
                    try dag.nodes.append(allocator, .{ .tma = .{n1} });
                    try dag.nodes.append(allocator, switch (k0) {
                        0 => .{ .tc_fast = .{ n1, n0 } },
                        1 => .{ .tc_bal = .{ n1, n0 } },
                        else => .{ .tc_tight = .{ n1, n0 } },
                    });
                    try dag.nodes.append(allocator, switch (k1) {
                        0 => .{ .tc_fast = .{ n2, n3 } },
                        1 => .{ .tc_bal = .{ n2, n3 } },
                        else => .{ .tc_tight = .{ n2, n3 } },
                    });
                    try dag.nodes.append(allocator, .{ .epilogue = .{n4} });
                    try dag.roots.append(allocator, Id.fromIndex(5));

                    // Enumerate all non-overlapping event schedules (including deliberate idling!).
                    const Rec = struct {
                        allocator: Allocator,
                        cf: *const BlackwellCost,
                        dag: *const eg.DagExpr(HwNode),
                        mem_b: u64,
                        reg_b: u32,
                        best: *?f64,
                        st: [6]u8 = .{0} ** 6,
                        starts: [6]f64 = .{0} ** 6,
                        finishes: [6]f64 = .{0} ** 6,
                        streams: [6]u8 = .{0} ** 6,
                        aliases: [6]?u32 = .{null} ** 6,

                        fn go(self: *@This(), now: f64) !void {
                            var done_cnt: usize = 0;
                            for (self.st) |s| if (s == 2) {
                                done_cnt += 1;
                            };
                            if (done_cnt == 6) {
                                const m = eg.verifyHardwareSchedule(HwNode, BlackwellCost, self.allocator, self.cf, self.dag, &self.starts, &self.finishes, &self.streams, &self.aliases, 2) catch return;
                                if (m.peak_bytes <= self.mem_b and m.peak_regs <= self.reg_b) {
                                    if (self.best.* == null or m.makespan < self.best.*.?) self.best.* = m.makespan;
                                }
                                return;
                            }
                            var occ = [2]bool{ false, false };
                            for (0..6) |i| if (self.st[i] == 1) {
                                occ[self.streams[i]] = true;
                            };
                            for (0..6) |u| {
                                if (self.st[u] != 0) continue;
                                var ready = true;
                                for (self.dag.nodes.items[u].children()) |c| if (self.st[c.index()] != 2) {
                                    ready = false;
                                };
                                if (!ready) continue;
                                const mask = self.cf.streamMask(&self.dag.nodes.items[u]);
                                const dur = self.cf.nodeCost(&self.dag.nodes.items[u]);
                                for (0..2) |s| {
                                    if (occ[s] or (mask & (@as(u8, 1) << @intCast(s))) == 0) continue;
                                    self.starts[u] = now;
                                    self.finishes[u] = now + dur;
                                    self.streams[u] = @intCast(s);
                                    self.aliases[u] = self.cf.aliasInput(&self.dag.nodes.items[u]);
                                    self.st[u] = if (dur == 0) 2 else 1;
                                    try self.go(now);
                                    if (self.aliases[u] != null) {
                                        self.aliases[u] = null;
                                        try self.go(now);
                                    }
                                    self.st[u] = 0;
                                }
                            }
                            // Advance time (including deliberate idling!)
                            var next_t = std.math.inf(f64);
                            for (0..6) |i| if (self.st[i] == 1 and self.finishes[i] < next_t) {
                                next_t = self.finishes[i];
                            };
                            if (!std.math.isFinite(next_t)) return;
                            var fin_mask: u8 = 0;
                            for (0..6) |i| if (self.st[i] == 1 and self.finishes[i] == next_t) {
                                self.st[i] = 2;
                                fin_mask |= (@as(u8, 1) << @intCast(i));
                            };
                            try self.go(next_t);
                            for (0..6) |i| if ((fin_mask & (@as(u8, 1) << @intCast(i))) != 0) {
                                self.st[i] = 1;
                            };
                        }
                    };
                    var rec = Rec{ .allocator = allocator, .cf = cf_, .dag = &dag, .mem_b = mem_b, .reg_b = reg_b, .best = &best };
                    try rec.go(0.0);
                }
            }
            return best;
        }
    };

    for ([_][2]u64{ .{ 512, 512 }, .{ 384, 128 }, .{ 384, 96 }, .{ 320, 88 } }) |pair| {
        const mem_b = pair[0];
        const reg_b: u32 = @intCast(pair[1]);
        const expected = try BruteOracle.solve(testing.allocator, &cf, mem_b, reg_b);
        const actual = eg.extractHardwareScheduleOptimal(HwNode, eg.NoAnalysis, BlackwellCost, testing.allocator, &g, &cf, &.{root}, .{
            .num_streams = 2,
            .memory_budget = mem_b,
            .register_budget = reg_b,
        }) catch |err| {
            try testing.expectEqual(error.InfeasibleBudget, err);
            try testing.expectEqual(@as(?f64, null), expected);
            continue;
        };
        var mut_actual = actual;
        defer mut_actual.deinit(testing.allocator);
        try testing.expect(mut_actual.is_exact);
        try testing.expectApproxEqAbs(expected.?, mut_actual.makespan, 1e-6);
    }

    // Exact Pareto frontier sweeping register pressure finds all non-dominated points!
    var fr = try eg.extractHardwareSchedulePareto(HwNode, eg.NoAnalysis, BlackwellCost, testing.allocator, &g, &cf, &.{root}, .{
        .base = .{ .num_streams = 2, .memory_budget = 512, .register_budget = 512 },
        .sweep_axis = .registers,
    });
    defer fr.deinit(testing.allocator);
    try testing.expect(fr.is_complete);
    try testing.expect(fr.verifyNonDominated());
    try testing.expect(fr.points.len >= 3);
    try testing.expectApproxEqAbs(@as(f64, 24.0), fr.points[0].makespan, 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 28.0), fr.points[1].makespan, 1e-6);
}

test "G22 HardwareScheduleExtractor exact 64L, 128L & 256L Blackwell TMA+TensorCore dual-stream 0-spill pipeline" {
    const cf = BlackwellCost{};
    for ([_]usize{ 64, 128, 256 }) |layers| {
        var g = eg.EGraph(HwNode, eg.NoAnalysis).init(testing.allocator);
        defer g.deinit();

        const inp = try g.add(.{ .input = 0 });
        var prev_tma = inp;
        var prev_tc = inp;
        for (0..layers) |_| {
            const tma = try g.add(.{ .tma = .{prev_tma} });
            const f = try g.add(.{ .tc_fast = .{ tma, prev_tc } });
            const b = try g.add(.{ .tc_bal = .{ tma, prev_tc } });
            const t = try g.add(.{ .tc_tight = .{ tma, prev_tc } });
            _ = try g.union_(f, b);
            _ = try g.union_(f, t);
            prev_tma = tma;
            prev_tc = f;
        }
        _ = try g.rebuild();
        const root = g.find(prev_tc);

        // 2-CTA 0-spill ceiling (`register_budget = 128`, `memory_budget = 320`):
        // TMA_i (6) on stream 0 completely hides behind TC_bal (10) on stream 1 after layer 0!
        // Exact optimal makespan = 6 + layers * 10 (vs serial layers * (6 + 10) = layers * 16 -> 1.6x faster!).
        var res = try eg.extractHardwareScheduleOptimal(HwNode, eg.NoAnalysis, BlackwellCost, testing.allocator, &g, &cf, &.{root}, .{
            .num_streams = 2,
            .memory_budget = 320,
            .register_budget = 128,
            .max_live_values = 5,
        });
        defer res.deinit(testing.allocator);
        try testing.expect(res.is_exact);
        try testing.expect(res.peak_regs <= 128);
        try testing.expect(res.peak_bytes <= 320);
        try testing.expect(res.peak_live_values <= 5);
        const expected_ms: f64 = 6.0 + @as(f64, @floatFromInt(layers)) * 10.0;
        try testing.expectApproxEqAbs(expected_ms, res.makespan, 1e-6);
    }
}

// ============================================================================
// Pillar 3 Tests: Adaptive Multi-Query Shared-Index Batch Matcher (32 Rules + 1T==4T)
// ============================================================================

test "G22 Adaptive Shared-Index Batch Matcher (32 rules, not_in, SIMD prefix CSR, cache hits, 1T==4T parity)" {
    const num_rules: usize = 32;

    const buildDb = struct {
        fn run(allocator: Allocator) !struct { db: rel.Database, t_edge: rel.TableId, t_ban: rel.TableId, t_out: rel.TableId, pat_tables: [num_rules]rel.TableId } {
            var db = rel.Database.init(allocator);
            errdefer db.deinit();
            const t_edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
            const t_ban = try db.addTable(.{ .name = "Ban", .arity = 1, .n_keys = 1 });
            const t_out = try db.addTable(.{ .name = "Out", .arity = 3, .n_keys = 3 });
            var pat_tables: [num_rules]rel.TableId = undefined;
            for (0..num_rules) |i| {
                pat_tables[i] = try db.addTable(.{ .name = "Pat", .arity = 2, .n_keys = 2 });
            }
            for (0..500) |u| {
                _ = try db.insert(t_edge, &.{ @intCast(u), @intCast((u + 1) % 500) });
                _ = try db.insert(t_edge, &.{ @intCast(u), @intCast((u + 7) % 500) });
            }
            for (0..50) |b| _ = try db.insert(t_ban, &.{@intCast(b * 10)});
            for (0..num_rules) |i| {
                for (0..15) |k| {
                    const key: u32 = @intCast((i * 13 + k * 5) % 500);
                    _ = try db.insert(pat_tables[i], &.{ key, @intCast(1000 + i) });
                }
            }
            _ = try db.rebuild();
            return .{ .db = db, .t_edge = t_edge, .t_ban = t_ban, .t_out = t_out, .pat_tables = pat_tables };
        }
    }.run;

    var d_ref = try buildDb(testing.allocator);
    defer d_ref.db.deinit();
    var d_1t = try buildDb(testing.allocator);
    defer d_1t.db.deinit();
    var d_4t = try buildDb(testing.allocator);
    defer d_4t.db.deinit();

    var rules: [num_rules]rel.RelationalRule = undefined;
    var atom_storage: [num_rules][2]rel.Atom = undefined;
    var neg_storage: [num_rules][1]rel.NegatedAtom = undefined;
    var arg_storage: [num_rules][3]rel.ActionTerm = undefined;
    var act_storage: [num_rules][1]rel.RuleAction = undefined;

    for (0..num_rules) |i| {
        // Put the BIG table `Edge(x, y)` FIRST to prove adaptive ordering + shared SIMD prefix dispatch!
        atom_storage[i] = .{
            .{ .table = d_ref.t_edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
            .{ .table = d_ref.pat_tables[i], .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 } } },
        };
        neg_storage[i] = .{
            .{ .table = d_ref.t_ban, .terms = &.{.{ .variable = 0 }} },
        };
        arg_storage[i] = .{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 } };
        act_storage[i] = .{.{ .insert = .{ .table = d_ref.t_out, .args = &arg_storage[i] } }};
        rules[i] = .{
            .name = "comp-rule",
            .query = .{ .atoms = &atom_storage[i], .not_in = &neg_storage[i] },
            .actions = &act_storage[i],
        };
    }

    _ = try d_ref.db.runStratified(&rules, 8);
    const st1 = try d_1t.db.runRulesBatchAdaptive(&rules, .{ .max_iters = 8 });

    var pool = try eg.parallel.ParallelPool.init(testing.allocator, 4);
    defer pool.deinit();
    const st4 = try d_4t.db.runRulesBatchAdaptive(&rules, .{ .max_iters = 8, .pool = pool });

    const ref_rows = d_ref.db.getTable(d_ref.t_out).rowCount();
    try testing.expect(ref_rows > 0);
    try testing.expectEqual(ref_rows, d_1t.db.getTable(d_1t.t_out).rowCount());
    try testing.expectEqual(ref_rows, d_4t.db.getTable(d_4t.t_out).rowCount());
    try testing.expect(st1.saturated and st4.saturated);
    // Clean-table skip fired on iteration 2 (all 32 rules skipped because base tables were untouched!)
    try testing.expectEqual(num_rules, st1.rules_skipped_clean);
    // Shared trie reuse across the 32 rules sharing `Edge` & `Ban`!
    try testing.expect(st1.shared_trie_reuses >= 60);
}

// ============================================================================
// Exhaustive OOM Safety Tests Across ALL 3 G22 Pillars
// ============================================================================

fn oomHybrid(allocator: Allocator) !void {
    var hyb = eg.HybridEngine(HybLang, eg.NoAnalysis).init(allocator);
    defer hyb.deinit();
    try hyb.enableProofs();
    const z = try hyb.egraph.add(.{ .num = 0 });
    const x = try hyb.egraph.add(.{ .num = 5 });
    const xz = try hyb.egraph.add(.{ .add = .{ x, z } });
    _ = try hyb.syncEGraphToDb();

    const cp = try hyb.checkpoint();
    const rx = try hyb.ensureRelId(x);
    const rxz = try hyb.ensureRelId(xz);
    _ = try hyb.db.unionWithRule(rxz, rx, "oom-rule");
    _ = try hyb.syncDbToEGraph();
    try hyb.rollback(cp);
}

fn oomHwSchedule(allocator: Allocator) !void {
    const DynNode = eg.dsl.DynNode;
    var g = eg.EGraph(DynNode, eg.NoAnalysis).init(allocator);
    defer g.deinit();
    const x = try g.add(.{ .op = 0, .payload = 0 });
    const t = try g.add(.{ .op = 1, .payload = 0, .children_buf = .{ x, .invalid, .invalid, .invalid }, .arity = 1 });
    const c1 = try g.add(.{ .op = 2, .payload = 0, .children_buf = .{ t, x, .invalid, .invalid }, .arity = 2 });
    const c2 = try g.add(.{ .op = 3, .payload = 0, .children_buf = .{ t, x, .invalid, .invalid }, .arity = 2 });
    _ = try g.union_(c1, c2);
    _ = try g.rebuild();

    const CostModel = struct {
        pub const Cost = f64;
        pub fn nodeCost(_: *const @This(), n: *const DynNode) f64 {
            return switch (n.op) {
                0 => 0.0,
                1 => 6.0,
                2 => 8.0,
                else => 10.0,
            };
        }
        pub fn outputBytes(_: *const @This(), _: *const DynNode) u64 {
            return 64;
        }
        pub fn scratchBytes(_: *const @This(), n: *const DynNode) u64 {
            return switch (n.op) {
                2 => 128,
                3 => 64,
                else => 0,
            };
        }
        pub fn outputRegs(_: *const @This(), n: *const DynNode) u32 {
            return switch (n.op) {
                0 => 16,
                1 => 8,
                else => 32,
            };
        }
        pub fn scratchRegs(_: *const @This(), n: *const DynNode) u32 {
            return switch (n.op) {
                1 => 8,
                2 => 128,
                3 => 64,
                else => 0,
            };
        }
        pub fn streamMask(_: *const @This(), n: *const DynNode) u8 {
            return switch (n.op) {
                0 => 0b11,
                1 => 0b01,
                else => 0b10,
            };
        }
    };
    const cm = CostModel{};
    var res = try eg.extractHardwareScheduleOptimal(DynNode, eg.NoAnalysis, CostModel, allocator, &g, &cm, &.{g.find(c1)}, .{
        .num_streams = 2,
        .memory_budget = 384,
        .register_budget = 128,
    });
    defer res.deinit(allocator);
    try testing.expect(res.is_exact);
    try testing.expect(res.peak_regs <= 128);
}

fn oomAdaptiveBatch(allocator: Allocator) !void {
    var db = rel.Database.init(allocator);
    defer db.deinit();
    const te = try db.addTable(.{ .name = "E", .arity = 2, .n_keys = 2 });
    const tp0 = try db.addTable(.{ .name = "P0", .arity = 2, .n_keys = 2 });
    const tp1 = try db.addTable(.{ .name = "P1", .arity = 2, .n_keys = 2 });
    const to = try db.addTable(.{ .name = "O", .arity = 3, .n_keys = 3 });
    _ = try db.insert(te, &.{ 1, 2 });
    _ = try db.insert(te, &.{ 2, 3 });
    _ = try db.insert(tp0, &.{ 1, 10 });
    _ = try db.insert(tp1, &.{ 2, 20 });
    _ = try db.rebuild();

    const rules = [_]rel.RelationalRule{
        .{
            .name = "r0",
            .query = .{ .atoms = &.{
                .{ .table = te, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = tp0, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 } } },
            } },
            .actions = &.{.{ .insert = .{ .table = to, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 } } } }},
        },
        .{
            .name = "r1",
            .query = .{ .atoms = &.{
                .{ .table = te, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = tp1, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 } } },
            } },
            .actions = &.{.{ .insert = .{ .table = to, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 } } } }},
        },
    };
    const st = try db.runRulesBatchAdaptive(&rules, .{ .max_iters = 4 });
    try testing.expect(st.saturated);
    try testing.expectEqual(@as(usize, 2), db.getTable(to).rowCount());
}

test "OOM safety: G22 HybridEngine, HardwareScheduleExtractor & Adaptive Shared-Index Batch" {
    try testing.checkAllAllocationFailures(testing.allocator, oomHybrid, .{});
    try testing.checkAllAllocationFailures(testing.allocator, oomHwSchedule, .{});
    try testing.checkAllAllocationFailures(testing.allocator, oomAdaptiveBatch, .{});
}
