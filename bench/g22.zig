//! G22 (`v1.6.0`) Standalone & Integrated Benchmark Suite:
//!   - G22a: Cross-Boundary `HybridEngine` Saturation + Zero-Trust `EGPRF02` Proof + O(delta) Rollback
//!   - G22b: Exact Hardware-Aware Dual-Stream TMA+TensorCore + 0-Spill Register-Pressure
//!           Extraction on 64L / 128L / 256L Blackwell ML Transformer Pipelines
//!   - G22c: Multi-Query Adaptive Shared-Index Batch Matcher on 32-Rule & 64-Rule
//!           Skewed Compiler Rewrite Batches (1T & 4T) vs Rust `egglog 3.0.0`!

const std = @import("std");
const Allocator = std.mem.Allocator;
const eg = @import("egraph");
const Id = eg.Id;
const rel = eg.relational;

fn monotonicNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

const HybExpr = union(enum) {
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

fn benchHybrid(allocator: Allocator) !void {
    const runs: usize = 20;
    var sat_ns: u64 = 0;
    var proof_ns: u64 = 0;
    var rb_ns: u64 = 0;
    var cert_bytes: usize = 0;
    var cong_steps: usize = 0;

    for (0..runs) |_| {
        var hyb = eg.HybridEngine(HybExpr, eg.NoAnalysis).init(allocator);
        defer hyb.deinit();
        try hyb.enableProofs();

        const z = try hyb.egraph.add(.{ .num = 0 });
        const x = try hyb.egraph.add(.{ .num = 7 });
        var l = try hyb.egraph.add(.{ .add = .{ x, z } });
        var r = x;
        for (0..32) |_| {
            l = try hyb.egraph.add(.{ .neg = .{l} });
            r = try hyb.egraph.add(.{ .neg = .{r} });
        }
        _ = try hyb.egraph.rebuild();

        // Sync term graph into relational DB and run a relational rewrite + congruence + reverse sync!
        const t0 = monotonicNs();
        _ = try hyb.syncEGraphToDb();
        const enc = eg.proof_cert.encodeGenericLanguage(HybExpr);
        const t_num = hyb.tableForOp(enc(&.{ .num = 0 }).op, 0).?;
        const t_add = hyb.tableForOp(enc(&.{ .add = .{ x, z } }).op, 2).?;
        const rules = [_]rel.RelationalRule{.{
            .name = "add-zero",
            .query = .{ .atoms = &.{
                .{ .table = t_num, .terms = &.{ .{ .constant = 0 }, .{ .variable = 1 } } },
                .{ .table = t_add, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 } } },
            } },
            .actions = &.{.{ .union_vars = .{ 2, 0 } }},
        }};

        // Time an O(delta) speculative hybrid checkpoint + relational run + reverse sync + rollback!
        const tr0 = monotonicNs();
        const cp = try hyb.checkpoint();
        _ = try hyb.db.runRulesBatchAdaptive(&rules, .{ .max_iters = 4 });
        _ = try hyb.syncDbToEGraph();
        try hyb.rollback(cp);
        rb_ns += monotonicNs() - tr0;

        // Committed hybrid saturation (sync + relational rule + reverse sync)
        const ts0 = monotonicNs();
        _ = try hyb.runHybridSaturation(&.{}, &rules, .{ .max_rounds = 4 });
        const ts1 = monotonicNs();
        sat_ns += (tr0 - t0) + (ts1 - ts0);

        const tp0 = monotonicNs();
        var cert = try hyb.exportProofCert(allocator, l, r);
        defer cert.deinit(allocator);
        const bytes = try eg.saveProofCert(allocator, &cert);
        defer allocator.free(bytes);
        const vrep = try eg.verifyProofBytes(allocator, bytes, &.{});
        proof_ns += monotonicNs() - tp0;
        cert_bytes = bytes.len;
        cong_steps = vrep.cong_steps_checked;
    }

    std.debug.print(
        "G22a.HybridEngine Chain-32 (sat / EGPRF02+verify / O(d) rb): {d:6.2} / {d:6.2} / {d:6.2} us  (bytes={}, cong={})\n",
        .{
            @as(f64, @floatFromInt(sat_ns)) / @as(f64, @floatFromInt(runs)) / 1e3,
            @as(f64, @floatFromInt(proof_ns)) / @as(f64, @floatFromInt(runs)) / 1e3,
            @as(f64, @floatFromInt(rb_ns)) / @as(f64, @floatFromInt(runs)) / 1e3,
            cert_bytes,
            cong_steps,
        },
    );
}

const HwNode = union(enum) {
    input: u16,
    tma: [1]Id,
    tc_fast: [2]Id,
    tc_bal: [2]Id,
    tc_tight: [2]Id,
    pub fn children(self: *const @This()) []const Id {
        return switch (self.*) {
            .input => &.{},
            .tma => |*c| c,
            .tc_fast => |*c| c,
            .tc_bal => |*c| c,
            .tc_tight => |*c| c,
        };
    }
    pub fn childrenMut(self: *@This()) []Id {
        return switch (self.*) {
            .input => &.{},
            .tma => |*c| c,
            .tc_fast => |*c| c,
            .tc_bal => |*c| c,
            .tc_tight => |*c| c,
        };
    }
};

const HwCost = struct {
    pub fn nodeCost(_: *const @This(), n: *const HwNode) f64 {
        return switch (n.*) {
            .input => 0.0,
            .tma => 6.0,
            .tc_fast => 8.0,
            .tc_bal => 10.0,
            .tc_tight => 13.0,
        };
    }
    pub fn outputBytes(_: *const @This(), _: *const HwNode) u64 {
        return 64;
    }
    pub fn scratchBytes(_: *const @This(), n: *const HwNode) u64 {
        return switch (n.*) {
            .input, .tma => 0,
            .tc_fast => 128,
            .tc_bal => 64,
            .tc_tight => 32,
        };
    }
    pub fn outputRegs(_: *const @This(), n: *const HwNode) u32 {
        return switch (n.*) {
            .input => 16,
            .tma => 8,
            else => 32,
        };
    }
    pub fn scratchRegs(_: *const @This(), n: *const HwNode) u32 {
        return switch (n.*) {
            .input => 0,
            .tma => 8,
            .tc_fast => 128,
            .tc_bal => 40,
            .tc_tight => 12,
        };
    }
    pub fn streamMask(_: *const @This(), n: *const HwNode) u8 {
        return switch (n.*) {
            .input => 0b11,
            .tma => 0b01,
            else => 0b10,
        };
    }
};

fn benchHwSchedule(allocator: Allocator) !void {
    const cf = HwCost{};
    for ([_]usize{ 64, 128, 256 }) |layers| {
        var g = eg.EGraph(HwNode, eg.NoAnalysis).init(allocator);
        defer g.deinit();

        const inp = try g.add(.{ .input = 0 });
        var pt = inp;
        var pc = inp;
        for (0..layers) |_| {
            const tma = try g.add(.{ .tma = .{pt} });
            const f = try g.add(.{ .tc_fast = .{ tma, pc } });
            const b = try g.add(.{ .tc_bal = .{ tma, pc } });
            const t = try g.add(.{ .tc_tight = .{ tma, pc } });
            _ = try g.union_(f, b);
            _ = try g.union_(f, t);
            pt = tma;
            pc = f;
        }
        _ = try g.rebuild();
        const root = g.find(pc);

        const runs: usize = if (layers <= 128) 5 else 3;
        var total_ns: u64 = 0;
        var ms: f64 = 0;
        var cost: f64 = 0;
        var pregs: u32 = 0;
        var pbytes: u64 = 0;
        var states: usize = 0;
        var exact = false;

        for (0..runs) |_| {
            const t0 = monotonicNs();
            var res = try eg.extractHardwareScheduleOptimal(HwNode, eg.NoAnalysis, HwCost, allocator, &g, &cf, &.{root}, .{
                .num_streams = 2,
                .memory_budget = 320,
                .register_budget = 128,
                .max_live_values = 5,
            });
            total_ns += monotonicNs() - t0;
            ms = res.makespan;
            cost = res.cost;
            pregs = res.peak_regs;
            pbytes = res.peak_bytes;
            states = res.search_states;
            exact = res.is_exact;
            res.deinit(allocator);
        }

        std.debug.print(
            "G22b.HwSchedule {:3}L Dual-Stream 0-Spill (exact={}): {d:6.3} ms  (makespan={d:.0} vs serial={d:.0} [{d:.2}x], regs={}/128, mem={}KiB, states={})\n",
            .{
                layers,
                exact,
                @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6,
                ms,
                cost,
                cost / ms,
                pregs,
                pbytes,
                states,
            },
        );
    }
}

fn runBatchWorkload(allocator: Allocator, comptime num_rules: usize, pool: ?*eg.parallel.ParallelPool) !void {
    const runs: usize = 5;
    var total_ns: u64 = 0;
    var out_rows: usize = 0;
    var trie_reuses: usize = 0;
    var pre_ints: usize = 0;
    var skipped: usize = 0;

    for (0..runs) |_| {
        var db = rel.Database.init(allocator);
        defer db.deinit();

        const t_ir = try db.addTable(.{ .name = "IR", .arity = 2, .n_keys = 2 });
        const t_use = try db.addTable(.{ .name = "Use", .arity = 2, .n_keys = 2 });
        const t_out = try db.addTable(.{ .name = "MatchOut", .arity = 3, .n_keys = 3 });
        var pat_tables: [num_rules]rel.TableId = undefined;
        for (0..num_rules) |i| {
            pat_tables[i] = try db.addTable(.{ .name = "Pat", .arity = 2, .n_keys = 2 });
        }

        // 10,000 IR edges + 10,000 Use edges (heavy compiler IR) + 32/64 selective pattern tables (16 hot keys each)!
        for (0..5_000) |u| {
            _ = try db.insert(t_ir, &.{ @intCast(u), @intCast((u + 1) % 5_000) });
            _ = try db.insert(t_ir, &.{ @intCast(u), @intCast((u + 17) % 5_000) });
            _ = try db.insert(t_use, &.{ @intCast((u + 1) % 5_000), @intCast((u + 3) % 5_000) });
            _ = try db.insert(t_use, &.{ @intCast((u + 17) % 5_000), @intCast((u + 23) % 5_000) });
        }
        for (0..num_rules) |i| {
            for (0..16) |k| {
                const key: u32 = @intCast((i * 73 + k * 29) % 5_000);
                _ = try db.insert(pat_tables[i], &.{ key, @intCast(10_000 + i) });
            }
        }
        _ = try db.rebuild();

        var rules: [num_rules]rel.RelationalRule = undefined;
        var atoms: [num_rules][3]rel.Atom = undefined;
        var args: [num_rules][3]rel.ActionTerm = undefined;
        var acts: [num_rules][1]rel.RuleAction = undefined;

        for (0..num_rules) |i| {
            // 3-way conjunctive compiler pattern: IR(x, y), Use(y, z), Pat_i(x, tag) -> MatchOut(x, z, tag)
            atoms[i] = .{
                .{ .table = t_ir, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = t_use, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                .{ .table = pat_tables[i], .terms = &.{ .{ .variable = 0 }, .{ .variable = 3 } } },
            };
            args[i] = .{ .{ .variable = 0 }, .{ .variable = 2 }, .{ .variable = 3 } };
            acts[i] = .{.{ .insert = .{ .table = t_out, .args = &args[i] } }};
            rules[i] = .{
                .name = "compiler-pass",
                .query = .{ .atoms = &atoms[i] },
                .actions = &acts[i],
            };
        }

        const t0 = monotonicNs();
        const st = try db.runRulesBatchAdaptive(&rules, .{ .max_iters = 4, .pool = pool });
        total_ns += monotonicNs() - t0;
        out_rows = db.getTable(t_out).rowCount();
        trie_reuses = st.shared_trie_reuses;
        pre_ints = st.simd_pre_intersections;
        skipped = st.rules_skipped_clean;
    }

    const label = if (pool != null) "4T" else "1T";
    std.debug.print(
        "G22c.AdaptiveBatch {:2}-Rule Compiler ({s}):  {d:6.3} ms  (rows={}, shared_reuses={}, simd_ints={}, clean_skip={})\n",
        .{ num_rules, label, @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6, out_rows, trie_reuses, pre_ints, skipped },
    );
}

fn runMultiEpochBatch(allocator: Allocator) !void {
    // 64-rule 4-epoch multi-pass compiler analysis:
    //  - 32 rules match `IR(x, y), Use(y, z), Pat_i(x, tag) -> Hop(z, tag)` (epoch 1)
    //  - 32 rules propagate `IR(a, b), Hop(a, tag), Guard_i(tag) -> Final(b, tag)` (epochs 2..4)
    // `IR` and `Use` (20k rows) are cached ONCE in `SharedBatchCache` across all 4 epochs!
    const runs: usize = 5;
    var total_ns: u64 = 0;
    var out_rows: usize = 0;
    var cache_hits: usize = 0;
    var clean_skip: usize = 0;

    for (0..runs) |_| {
        var db = rel.Database.init(allocator);
        defer db.deinit();
        const t_ir = try db.addTable(.{ .name = "IR", .arity = 2, .n_keys = 2 });
        const t_use = try db.addTable(.{ .name = "Use", .arity = 2, .n_keys = 2 });
        const t_hop = try db.addTable(.{ .name = "Hop", .arity = 2, .n_keys = 2 });
        const t_fin = try db.addTable(.{ .name = "Final", .arity = 2, .n_keys = 2 });
        var pat_t: [32]rel.TableId = undefined;
        var grd_t: [32]rel.TableId = undefined;
        for (0..32) |i| {
            pat_t[i] = try db.addTable(.{ .name = "Pat", .arity = 2, .n_keys = 2 });
            grd_t[i] = try db.addTable(.{ .name = "Grd", .arity = 1, .n_keys = 1 });
        }
        for (0..5_000) |u| {
            _ = try db.insert(t_ir, &.{ @intCast(u), @intCast((u + 1) % 5_000) });
            _ = try db.insert(t_ir, &.{ @intCast(u), @intCast((u + 17) % 5_000) });
            _ = try db.insert(t_use, &.{ @intCast((u + 1) % 5_000), @intCast((u + 3) % 5_000) });
            _ = try db.insert(t_use, &.{ @intCast((u + 17) % 5_000), @intCast((u + 23) % 5_000) });
        }
        for (0..32) |i| {
            for (0..8) |k| {
                _ = try db.insert(pat_t[i], &.{ @intCast((i * 73 + k * 29) % 5_000), @intCast(1000 + i) });
            }
            _ = try db.insert(grd_t[i], &.{@intCast(1000 + i)});
        }
        _ = try db.rebuild();

        var rules: [64]rel.RelationalRule = undefined;
        var atoms: [64][3]rel.Atom = undefined;
        var args: [64][2]rel.ActionTerm = undefined;
        var acts: [64][1]rel.RuleAction = undefined;

        for (0..32) |i| {
            atoms[i] = .{
                .{ .table = t_ir, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = t_use, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                .{ .table = pat_t[i], .terms = &.{ .{ .variable = 0 }, .{ .variable = 3 } } },
            };
            args[i] = .{ .{ .variable = 2 }, .{ .variable = 3 } };
            acts[i] = .{.{ .insert = .{ .table = t_hop, .args = &args[i] } }};
            rules[i] = .{ .name = "stage1", .query = .{ .atoms = &atoms[i] }, .actions = &acts[i] };
        }
        for (0..32) |i| {
            const ri = 32 + i;
            atoms[ri] = .{
                .{ .table = t_ir, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = t_hop, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 } } },
                .{ .table = grd_t[i], .terms = &.{.{ .variable = 2 }} },
            };
            args[ri] = .{ .{ .variable = 1 }, .{ .variable = 2 } };
            acts[ri] = .{.{ .insert = .{ .table = t_fin, .args = &args[ri] } }};
            rules[ri] = .{ .name = "stage2", .query = .{ .atoms = &atoms[ri] }, .actions = &acts[ri] };
        }

        const t0 = monotonicNs();
        const st = try db.runRulesBatchAdaptive(&rules, .{ .max_iters = 6 });
        total_ns += monotonicNs() - t0;
        out_rows = db.getTable(t_fin).rowCount();
        cache_hits = st.cache_trie_hits;
        clean_skip = st.rules_skipped_clean;
    }

    std.debug.print(
        "G22c.AdaptiveBatch 64-Rule Multi-Epoch (1T):{d:6.3} ms  (final_rows={}, cache_hits={}, clean_skip={})\n",
        .{ @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(runs)) / 1e6, out_rows, cache_hits, clean_skip },
    );
}

fn benchBatch(allocator: Allocator) !void {
    try runBatchWorkload(allocator, 32, null);
    try runBatchWorkload(allocator, 64, null);
    var pool = try eg.parallel.ParallelPool.init(allocator, 4);
    defer pool.deinit();
    try runBatchWorkload(allocator, 64, pool);
    try runMultiEpochBatch(allocator);
}

pub fn run(allocator: Allocator, _: std.Io, _: *std.Io.Writer) !void {
    try runAll(allocator);
}

pub fn runAll(allocator: Allocator) !void {
    std.debug.print("\n--- G22 (v1.6.0) Hybrid Bridge, Hardware Dual-Stream/0-Spill Extractor & Adaptive Multi-Query Batch ---\n", .{});
    try benchHybrid(allocator);
    try benchHwSchedule(allocator);
    try benchBatch(allocator);
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    var mode: enum { all, hybrid, hw, batch32, batch64, batch_multi } = .all;
    var it = try init.minimal.args.iterateAllocator(allocator);
    defer it.deinit();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--hybrid-only")) mode = .hybrid;
        if (std.mem.eql(u8, arg, "--hw-only")) mode = .hw;
        if (std.mem.eql(u8, arg, "--batch32")) mode = .batch32;
        if (std.mem.eql(u8, arg, "--batch64")) mode = .batch64;
        if (std.mem.eql(u8, arg, "--batch-multi")) mode = .batch_multi;
    }
    switch (mode) {
        .all => try runAll(allocator),
        .hybrid => try benchHybrid(allocator),
        .hw => try benchHwSchedule(allocator),
        .batch32 => try runBatchWorkload(allocator, 32, null),
        .batch64 => {
            try runBatchWorkload(allocator, 64, null);
            var pool = try eg.parallel.ParallelPool.init(allocator, 4);
            defer pool.deinit();
            try runBatchWorkload(allocator, 64, pool);
        },
        .batch_multi => try runMultiEpochBatch(allocator),
    }
}
