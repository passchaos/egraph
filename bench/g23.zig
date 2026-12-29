//! G23 (`v1.7.0`) Standalone & Integrated Benchmark Suite:
//!   - G23a: Conditional SMT/Interval-Guarded Rewrites (`GuardedRunner` with positive &
//!           negative memoization + SHA-256 witness digests + zero-trust `EGPRF02` verification)
//!           vs Rust `egg 0.11.0` (`ConditionalApplier` + `explain_equivalence`)!
//!   - G23b: Incremental Cost-Delta Re-Extraction (`IncrementalDagExtractor` on 64L/128L/256L
//!           ML Diamond DAGs + `IncrementalHwScheduleCache` on 64L/128L Blackwell Dual-Stream
//!           0-Spill pipelines) vs full exact extraction — verifying bit-exact cost parity!
//!   - G23c: Subsumption-Aware Compact Persistent `EGRPH04` Delta-Snapshots on 100k-Row
//!           Compiler Database vs Full `EGRPH03` & Rust `egglog 3.0.0` Re-Materialization,
//!           plus Deterministic Multi-Threaded `HybridEngine.runHybridSaturationParallel` (1T/4T/8T)!

const std = @import("std");
const Allocator = std.mem.Allocator;
const eg = @import("egraph");
const Id = eg.Id;
const rel = eg.relational;
const guarded = eg.guarded_rewrite;
const proof_cert = eg.proof_cert;
const proof_verifier = eg.proof_verifier;
const incr = eg.extract_incremental;
const hw_sched = eg.extract_schedule;
const treewidth = eg.treewidth;
const snapshot = eg.snapshot;

fn monotonicNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

// ============================================================================
// G23a: Guarded Saturation + Certified EGPRF02 Witness Verification
// ============================================================================

const GuardExpr = union(enum) {
    num: i64,
    div: [2]Id,
    vec: [1]Id,
    tma: [1]Id,
    add: [2]Id,

    pub fn children(self: *const @This()) []const Id {
        return switch (self.*) {
            .num => &.{},
            .div, .add => |*c| c,
            .vec, .tma => |*c| c,
        };
    }

    pub fn childrenMut(self: *@This()) []Id {
        return switch (self.*) {
            .num => &.{},
            .div, .add => |*c| c,
            .vec, .tma => |*c| c,
        };
    }
};

const GuardHooks = struct {
    pub fn eval(_: anytype, enode: GuardExpr) eg.IntervalData {
        return switch (enode) {
            .num => |v| eg.IntervalData.fromI64(v),
            else => .{},
        };
    }
};

const GuardAnalysis = eg.IntervalAnalysis(GuardExpr, GuardHooks);

fn encodeGuardOp(node: *const GuardExpr) proof_cert.EncodedOp {
    return switch (node.*) {
        .num => |v| .{ .op = 0, .payload = v },
        .div => .{ .op = 1, .payload = 0 },
        .vec => .{ .op = 2, .payload = 0 },
        .tma => .{ .op = 3, .payload = 0 },
        .add => .{ .op = 4, .payload = 0 },
    };
}

fn benchGuarded(allocator: Allocator, out: anytype) !void {
    const runs: usize = 20;
    var sat_ns: u64 = 0;
    var proof_ns: u64 = 0;
    var verify_ns: u64 = 0;
    var oracle_calls: usize = 0;
    var pos_hits: usize = 0;
    var neg_hits: usize = 0;
    var guard_steps: usize = 0;
    var cert_bytes_len: usize = 0;

    const div_lhs = [_]eg.PatternNode(GuardExpr){
        .{ .variable = @enumFromInt(0) },
        .{ .enode = .{ .div = .{ Id.fromIndex(0), Id.fromIndex(0) } } },
    };
    const div_rhs = [_]eg.PatternNode(GuardExpr){.{ .enode = .{ .num = 1 } }};
    const vec_lhs = [_]eg.PatternNode(GuardExpr){
        .{ .variable = @enumFromInt(0) },
        .{ .enode = .{ .vec = .{Id.fromIndex(0)} } },
    };
    const vec_rhs = [_]eg.PatternNode(GuardExpr){
        .{ .variable = @enumFromInt(0) },
        .{ .enode = .{ .tma = .{Id.fromIndex(0)} } },
    };
    const add0_lhs = [_]eg.PatternNode(GuardExpr){
        .{ .variable = @enumFromInt(0) },
        .{ .enode = .{ .num = 0 } },
        .{ .enode = .{ .add = .{ Id.fromIndex(0), Id.fromIndex(1) } } },
    };
    const add0_rhs = [_]eg.PatternNode(GuardExpr){.{ .variable = @enumFromInt(0) }};

    const gvars0 = [_]eg.Var{@enumFromInt(0)};
    const rules = [_]guarded.GuardedRewrite(GuardExpr, GuardAnalysis){
        guarded.GuardedRewrite(GuardExpr, GuardAnalysis).guarded("div-self", eg.Pattern(GuardExpr).fromSlice(&div_lhs), eg.Pattern(GuardExpr).fromSlice(&div_rhs), 0, &gvars0),
        guarded.GuardedRewrite(GuardExpr, GuardAnalysis).guarded("vec-tma", eg.Pattern(GuardExpr).fromSlice(&vec_lhs), eg.Pattern(GuardExpr).fromSlice(&vec_rhs), 3, &gvars0),
        guarded.GuardedRewrite(GuardExpr, GuardAnalysis).unguarded("add-zero", eg.Pattern(GuardExpr).fromSlice(&add0_lhs), eg.Pattern(GuardExpr).fromSlice(&add0_rhs)),
    };
    const oracle = guarded.intervalGuardOracle(GuardExpr, GuardAnalysis);

    for (0..runs) |_| {
        var egraph = eg.EGraph(GuardExpr, GuardAnalysis).initWithAnalysis(allocator, .{});
        defer egraph.deinit();
        try egraph.enableExplanations();

        const z = try egraph.add(.{ .num = 0 });
        const one = try egraph.add(.{ .num = 1 });
        var first_valid_expr: Id = Id.invalid;

        // 128 expressions: 64 provable (multiples of 16) + 64 refuted (0 or unaligned odds)
        // wrapped in add(..., 0) chains so saturation runs multiple iterations!
        for (0..64) |i| {
            const aligned_v: i64 = @intCast((i + 1) * 16);
            const bad_v: i64 = if (i % 2 == 0) 0 else @intCast(i * 2 + 1);
            const ca = try egraph.add(.{ .num = aligned_v });
            const cb = try egraph.add(.{ .num = bad_v });

            const ca_plus_0 = try egraph.add(.{ .add = .{ ca, z } });
            const da = try egraph.add(.{ .div = .{ ca_plus_0, ca } });
            if (i == 0) first_valid_expr = da;
            _ = try egraph.add(.{ .div = .{ cb, cb } });
            _ = try egraph.add(.{ .vec = .{ca} });
            _ = try egraph.add(.{ .vec = .{cb} });
        }
        _ = try egraph.rebuild();

        var gr = guarded.GuardedRunner(GuardExpr, GuardAnalysis).init(allocator, .{ .iter_limit = 8 });
        defer gr.deinit();

        const t0 = monotonicNs();
        const st = try gr.run(&egraph, &rules, oracle);
        const t1 = monotonicNs();
        sat_ns += t1 - t0;
        oracle_calls = st.oracle_calls;
        pos_hits = st.pos_cache_hits;
        neg_hits = st.neg_cache_hits;

        const tp0 = monotonicNs();
        var cert = try proof_cert.buildDagProofCert(GuardExpr, encodeGuardOp, allocator, egraph.explanations.?, first_valid_expr, one);
        defer cert.deinit(allocator);
        const bytes = try proof_cert.saveProofCert(allocator, &cert);
        defer allocator.free(bytes);
        const tp1 = monotonicNs();
        proof_ns += tp1 - tp0;
        cert_bytes_len = bytes.len;

        const tv0 = monotonicNs();
        const vrep = try proof_verifier.verifyProofBytes(allocator, bytes, &.{});
        const tv1 = monotonicNs();
        verify_ns += tv1 - tv0;
        guard_steps = vrep.guard_steps_checked;
    }

    const rf: f64 = @floatFromInt(runs);
    try out.print(
        "G23a.GuardedSat+EGPRF02 (128 exprs):       sat={d:6.1} us  proof={d:5.1} us  verify={d:4.1} us  (oracle={}, pos_hit={}, neg_hit={}, gsteps={}, {}B)\n",
        .{
            @as(f64, @floatFromInt(sat_ns)) / rf / 1e3,
            @as(f64, @floatFromInt(proof_ns)) / rf / 1e3,
            @as(f64, @floatFromInt(verify_ns)) / rf / 1e3,
            oracle_calls,
            pos_hits,
            neg_hits,
            guard_steps,
            cert_bytes_len,
        },
    );
}

// ============================================================================
// G23b: Incremental Cost-Delta Re-Extraction (64L / 128L / 256L) & Dual-Stream Hot-Spot
// ============================================================================

const IncMlNode = struct {
    op: u32,
    arity: u8 = 0,
    ch: [2]Id = .{ Id.invalid, Id.invalid },

    pub fn leaf(op: u32) @This() {
        return .{ .op = op, .arity = 0 };
    }
    pub fn unary(op: u32, a: Id) @This() {
        return .{ .op = op, .arity = 1, .ch = .{ a, Id.invalid } };
    }
    pub fn binary(op: u32, a: Id, b: Id) @This() {
        return .{ .op = op, .arity = 2, .ch = .{ a, b } };
    }
    pub fn children(self: *const @This()) []const Id {
        return self.ch[0..self.arity];
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.ch[0..self.arity];
    }
    pub fn eql(a: @This(), b: @This()) bool {
        return a.op == b.op and a.arity == b.arity and std.mem.eql(Id, a.ch[0..a.arity], b.ch[0..b.arity]);
    }
    pub fn hash(self: @This(), hasher: anytype) void {
        hasher.update(std.mem.asBytes(&self.op));
        hasher.update(std.mem.asBytes(&self.arity));
        hasher.update(std.mem.sliceAsBytes(self.ch[0..self.arity]));
    }
    pub fn opTag(self: *const @This()) u32 {
        return self.op;
    }
};

const IncMlCost = struct {
    pub const Cost = f64;
    costs: []f64,
    pub fn nodeCost(self: *const @This(), node: *const IncMlNode) f64 {
        return self.costs[node.op];
    }
};

fn benchIncrementalDag(allocator: Allocator, out: anytype, layers: usize) !void {
    var egraph = eg.EGraph(IncMlNode, eg.NoAnalysis).init(allocator);
    defer egraph.deinit();

    const costs = try allocator.alloc(f64, 1 + layers * 4);
    defer allocator.free(costs);
    costs[0] = 1.0;

    var prev = try egraph.add(IncMlNode.leaf(0));
    for (0..layers) |l| {
        const base: u32 = @intCast(1 + l * 4);
        costs[base] = 3.0;
        costs[base + 1] = 4.0;
        costs[base + 2] = 2.0;
        costs[base + 3] = if (l % 2 == 0) 7.5 else 11.0;
        const left = try egraph.add(IncMlNode.unary(base, prev));
        const right = try egraph.add(IncMlNode.unary(base + 1, prev));
        const unfused = try egraph.add(IncMlNode.binary(base + 2, left, right));
        const fused = try egraph.add(IncMlNode.unary(base + 3, prev));
        _ = try egraph.union_(unfused, fused);
        prev = unfused;
    }
    _ = try egraph.rebuild();

    const cf = IncMlCost{ .costs = costs };
    const roots = [_]Id{prev};
    var inc = incr.IncrementalDagExtractor(IncMlNode, eg.NoAnalysis, IncMlCost).init(allocator);
    defer inc.deinit();
    _ = try inc.build(&egraph, &cf, &roots);

    const updates: usize = 32;
    var inc_ns: u64 = 0;
    var full_ns: u64 = 0;
    var exact_parity = true;
    var dirty_segs: usize = 0;
    var total_segs: usize = 0;

    for (0..updates) |u| {
        const target_l = (u * 7 + 3) % layers;
        const fused_op: u32 = @intCast(1 + target_l * 4 + 3);
        costs[fused_op] = if (u % 2 == 0) 5.5 else 13.5;

        const ti0 = monotonicNs();
        const st = try inc.updateOpCosts(&egraph, &cf, &.{fused_op});
        const ti1 = monotonicNs();
        inc_ns += ti1 - ti0;
        dirty_segs = st.dirty_segments;
        total_segs = st.total_segments;

        const tf0 = monotonicNs();
        var full = try treewidth.extractOptimalAuto(IncMlNode, eg.NoAnalysis, IncMlCost, allocator, &egraph, &cf, &roots, .{}, .{});
        const tf1 = monotonicNs();
        full_ns += tf1 - tf0;
        if (@abs(full.cost - st.total_cost) > 1e-9) exact_parity = false;
        full.deinit(allocator);
    }

    const uf: f64 = @floatFromInt(updates);
    const inc_us = @as(f64, @floatFromInt(inc_ns)) / uf / 1e3;
    const full_us = @as(f64, @floatFromInt(full_ns)) / uf / 1e3;
    try out.print(
        "G23b.IncrDAG {:3}L (1-layer cost delta):    incr={d:5.2} us  vs full={d:7.2} us  ({d:5.1}x faster, dirty={}/{}, parity={})\n",
        .{ layers, inc_us, full_us, full_us / @max(inc_us, 0.001), dirty_segs, total_segs, exact_parity },
    );
}

const IncHwCost = struct {
    pub const Cost = f64;
    costs: []f64,
    regs: []u32,
    pub fn nodeCost(self: *const @This(), node: *const IncMlNode) f64 {
        return self.costs[node.op];
    }
    pub fn outputBytes(_: *const @This(), _: *const IncMlNode) u64 {
        return 16;
    }
    pub fn scratchBytes(_: *const @This(), _: *const IncMlNode) u64 {
        return 0;
    }
    pub fn outputRegs(_: *const @This(), _: *const IncMlNode) u32 {
        return 8;
    }
    pub fn scratchRegs(self: *const @This(), node: *const IncMlNode) u32 {
        return self.regs[node.op];
    }
    pub fn streamMask(_: *const @This(), node: *const IncMlNode) u8 {
        return if (node.op == 1) 0b01 else if (node.op == 0) 0b11 else 0b10;
    }
};

fn benchIncrementalHw(allocator: Allocator, out: anytype, layers: usize) !void {
    var egraph = eg.EGraph(IncMlNode, eg.NoAnalysis).init(allocator);
    defer egraph.deinit();

    const costs = try allocator.alloc(f64, 4 + layers * 2);
    defer allocator.free(costs);
    const regs = try allocator.alloc(u32, 4 + layers * 2);
    defer allocator.free(regs);
    costs[0] = 1.0;
    regs[0] = 0;
    costs[1] = 6.0;
    regs[1] = 8;

    const tc_ids = try allocator.alloc(Id, layers);
    defer allocator.free(tc_ids);

    var prev = try egraph.add(IncMlNode.leaf(0));
    for (0..layers) |l| {
        const op_b: u32 = @intCast(4 + l * 2);
        const op_t: u32 = op_b + 1;
        costs[op_b] = 10.0;
        regs[op_b] = 64;
        costs[op_t] = 13.0;
        regs[op_t] = 32;
        const tma = try egraph.add(IncMlNode.unary(1, prev));
        const tb = try egraph.add(IncMlNode.binary(op_b, prev, tma));
        const tt = try egraph.add(IncMlNode.binary(op_t, prev, tma));
        _ = try egraph.union_(tb, tt);
        tc_ids[l] = tb;
        prev = tb;
    }
    _ = try egraph.rebuild();

    const cf = IncHwCost{ .costs = costs, .regs = regs };
    const cfg = hw_sched.HwScheduleConfig{
        .num_streams = 2,
        .memory_budget = 256,
        .register_budget = 128,
    };
    const roots = [_]Id{prev};

    var cache = incr.IncrementalHwScheduleCache(IncMlNode, eg.NoAnalysis, IncHwCost).init(allocator, cfg);
    defer cache.deinit();
    _ = try cache.build(&egraph, &cf, &roots);

    const updates: usize = 8;
    var inc_ns: u64 = 0;
    var full_ns: u64 = 0;
    var fast_hits: usize = 0;
    var parity = true;

    for (0..updates) |u| {
        const l = (u * 5 + 4) % layers;
        const op_b: u32 = @intCast(4 + l * 2);
        regs[op_b] = 140; // exceed 128-reg ceiling -> force switch to `tc_tight`!

        const ti0 = monotonicNs();
        const st = try cache.updateHotspotClass(&egraph, &cf, tc_ids[l]);
        const ti1 = monotonicNs();
        inc_ns += ti1 - ti0;
        if (st.used_fast_patch) fast_hits += 1;

        const tf0 = monotonicNs();
        var full = try hw_sched.extractHardwareScheduleOptimal(IncMlNode, eg.NoAnalysis, IncHwCost, allocator, &egraph, &cf, &roots, cfg);
        const tf1 = monotonicNs();
        full_ns += tf1 - tf0;
        if (@abs(full.makespan - st.makespan) > 1e-9 or full.peak_regs != st.peak_regs) parity = false;
        full.deinit(allocator);
    }

    const uf: f64 = @floatFromInt(updates);
    const inc_us = @as(f64, @floatFromInt(inc_ns)) / uf / 1e3;
    const full_us = @as(f64, @floatFromInt(full_ns)) / uf / 1e3;
    try out.print(
        "G23b.IncrHwSched {:3}L (2-stream 0-spill):  incr={d:5.1} us  vs full={d:7.1} us  ({d:5.1}x faster, fast={}/{}, parity={})\n",
        .{ layers, inc_us, full_us, full_us / @max(inc_us, 0.001), fast_hits, updates, parity },
    );
}

// ============================================================================
// G23c: Compact EGRPH04 Delta-Snapshots (100k Rows) & Parallel Hybrid Saturation
// ============================================================================

fn benchDeltaSnapshots(allocator: Allocator, out: anytype) !void {
    // 100,419-row compiler database (matching G20b scale!) + 100 incremental mutations!
    var base_db = rel.Database.init(allocator);
    defer base_db.deinit();

    const t_edge = try base_db.addTable(.{ .name = "edge", .arity = 2, .n_keys = 2 });
    const t_cost = try base_db.addTable(.{ .name = "cost", .arity = 2, .n_keys = 1, .merge = .min });
    for (0..50_209) |i| {
        _ = try base_db.insert(t_edge, &.{ @intCast(i), @intCast((i + 1) % 50_209) });
        _ = try base_db.insert(t_cost, &.{ @intCast(i), @intCast(1000 + (i % 500)) });
    }
    _ = try base_db.insert(t_edge, &.{ 0, 50_208 });
    _ = try base_db.rebuild();

    const base_bytes = try snapshot.saveDatabaseSnapshot(allocator, &base_db);
    defer allocator.free(base_bytes);

    var marker = try snapshot.captureDeltaBase(allocator, &base_db, base_bytes);
    defer marker.deinit(allocator);

    // Apply 100 incremental compiler mutations: 60 new rows (30 subsumed), 20 lattice tightenings, 20 deletes!
    for (0..60) |k| {
        const key: u32 = @intCast(60_000 + k);
        _ = try base_db.insert(t_edge, &.{ key, key + 1 });
        if (k < 30) _ = try base_db.subsumeKey(t_edge, &.{ key, key + 1 });
    }
    for (0..20) |k| _ = try base_db.insert(t_cost, &.{ @intCast(k * 100), 17 });
    for (0..20) |k| _ = base_db.deleteRow(t_edge, @intCast(k * 50));
    _ = try base_db.rebuild();

    const runs: usize = 5;
    var save_delta_ns: u64 = 0;
    var apply_delta_ns: u64 = 0;
    var full_save_ns: u64 = 0;
    var full_load_ns: u64 = 0;
    var delta_len: usize = 0;

    for (0..runs) |_| {
        const tsd0 = monotonicNs();
        const dbytes = try snapshot.saveDatabaseDeltaSnapshot(allocator, &base_db, &marker, .{ .omit_subsumed_rows = true });
        const tsd1 = monotonicNs();
        save_delta_ns += tsd1 - tsd0;
        delta_len = dbytes.len;
        defer allocator.free(dbytes);

        const tsf0 = monotonicNs();
        const fbytes = try snapshot.saveDatabaseSnapshot(allocator, &base_db);
        const tsf1 = monotonicNs();
        full_save_ns += tsf1 - tsf0;
        defer allocator.free(fbytes);

        // Measure `applyDatabaseDeltaSnapshot` onto already-resident base cache!
        var loaded_base = try snapshot.loadDatabaseSnapshot(allocator, base_bytes);
        defer loaded_base.deinit();
        const tad0 = monotonicNs();
        _ = try snapshot.applyDatabaseDeltaSnapshot(allocator, &loaded_base, base_bytes, dbytes);
        const tad1 = monotonicNs();
        apply_delta_ns += tad1 - tad0;

        const tlf0 = monotonicNs();
        var loaded_full = try snapshot.loadDatabaseSnapshot(allocator, fbytes);
        const tlf1 = monotonicNs();
        full_load_ns += tlf1 - tlf0;
        loaded_full.deinit();
    }

    const rf: f64 = @floatFromInt(runs);
    const ratio = @as(f64, @floatFromInt(base_bytes.len)) / @as(f64, @floatFromInt(@max(delta_len, 1)));
    try out.print(
        "G23c.EGRPH04 Delta (100k DB + 100 muts):   save_delta={d:5.3} ms  apply_delta={d:5.3} ms  (full_load={d:5.3} ms, {d:5.1} KiB -> {} B = {d:5.0}x smaller!)\n",
        .{
            @as(f64, @floatFromInt(save_delta_ns)) / rf / 1e6,
            @as(f64, @floatFromInt(apply_delta_ns)) / rf / 1e6,
            @as(f64, @floatFromInt(full_load_ns)) / rf / 1e6,
            @as(f64, @floatFromInt(base_bytes.len)) / 1024.0,
            delta_len,
            ratio,
        },
    );
}

fn benchParallelHybrid(allocator: Allocator, out: anytype) !void {
    const num_rules = 32;
    const threads = [_]usize{ 1, 4, 8 };
    var times_ms: [3]f64 = .{ 0, 0, 0 };
    var rows_out: [3]u32 = .{ 0, 0, 0 };

    for (threads, 0..) |nt, ti| {
        const runs: usize = 3;
        var ns: u64 = 0;
        for (0..runs) |_| {
            var eng = eg.HybridEngine(IncMlNode, eg.NoAnalysis).init(allocator);
            defer eng.deinit();

            var prev = try eng.egraph.add(IncMlNode.leaf(0));
            for (0..64) |i| {
                prev = try eng.egraph.add(IncMlNode.unary(@intCast(1 + (i % 8)), prev));
            }
            _ = try eng.egraph.rebuild();

            const t_ir = try eng.db.addTable(.{ .name = "IR", .arity = 2, .n_keys = 2 });
            const t_use = try eng.db.addTable(.{ .name = "Use", .arity = 2, .n_keys = 2 });
            const t_out = try eng.db.addTable(.{ .name = "Out", .arity = 3, .n_keys = 3 });
            var pats: [num_rules]rel.TableId = undefined;
            for (0..num_rules) |i| pats[i] = try eng.db.addTable(.{ .name = "P", .arity = 2, .n_keys = 2 });

            for (0..4_000) |u| {
                _ = try eng.db.insert(t_ir, &.{ @intCast(u), @intCast((u + 1) % 4_000) });
                _ = try eng.db.insert(t_use, &.{ @intCast((u + 1) % 4_000), @intCast((u + 5) % 4_000) });
            }
            for (0..num_rules) |i| {
                for (0..24) |k| {
                    _ = try eng.db.insert(pats[i], &.{ @intCast((i * 71 + k * 19) % 4_000), @intCast(1000 + i) });
                }
            }
            _ = try eng.db.rebuild();

            var rules: [num_rules]rel.RelationalRule = undefined;
            var atoms: [num_rules][3]rel.Atom = undefined;
            var args: [num_rules][3]rel.ActionTerm = undefined;
            var acts: [num_rules][1]rel.RuleAction = undefined;
            for (0..num_rules) |i| {
                atoms[i] = .{
                    .{ .table = t_ir, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                    .{ .table = t_use, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                    .{ .table = pats[i], .terms = &.{ .{ .variable = 0 }, .{ .variable = 3 } } },
                };
                args[i] = .{ .{ .variable = 0 }, .{ .variable = 2 }, .{ .variable = 3 } };
                acts[i] = .{.{ .insert = .{ .table = t_out, .args = &args[i] } }};
                rules[i] = .{ .name = "hyb", .query = .{ .atoms = &atoms[i] }, .actions = &acts[i] };
            }

            const pool: ?*eg.parallel.ParallelPool = if (nt > 1) try eg.parallel.ParallelPool.init(allocator, nt) else null;
            defer if (pool) |p| p.deinit();

            const t0 = monotonicNs();
            _ = try eng.runHybridSaturationParallel(&.{}, &rules, .{ .max_rounds = 2, .batch_config = .{ .max_iters = 2 } }, pool);
            ns += monotonicNs() - t0;
            rows_out[ti] = eng.db.getTable(t_out).live_rows;
        }
        times_ms[ti] = @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(runs)) / 1e6;
    }

    const det = (rows_out[0] == rows_out[1]) and (rows_out[1] == rows_out[2]);
    try out.print(
        "G23c.ParallelHybrid (32-Rule Batch):       1T={d:5.3} ms  4T={d:5.3} ms  8T={d:5.3} ms  (rows={}, det={})\n",
        .{ times_ms[0], times_ms[1], times_ms[2], rows_out[0], det },
    );
}

pub fn run(allocator: Allocator, io: std.Io, out: anytype) !void {
    _ = io;
    try out.print("\n--- G23 (v1.7.0) Guarded SMT Rewrites, Incremental Cost-Delta Re-Extraction & EGRPH04 Delta-Snapshots ---\n", .{});
    try benchGuarded(allocator, out);
    try benchIncrementalDag(allocator, out, 64);
    try benchIncrementalDag(allocator, out, 128);
    try benchIncrementalDag(allocator, out, 256);
    try benchIncrementalHw(allocator, out, 64);
    try benchIncrementalHw(allocator, out, 128);
    try benchDeltaSnapshots(allocator, out);
    try benchParallelHybrid(allocator, out);
}

pub fn main() !void {
    const allocator = std.heap.smp_allocator;
    const StderrWriter = struct {
        pub fn print(_: @This(), comptime fmt: []const u8, args: anytype) !void {
            std.debug.print(fmt, args);
        }
    };
    const w = StderrWriter{};
    try benchGuarded(allocator, w);
    try benchIncrementalDag(allocator, w, 64);
    try benchIncrementalDag(allocator, w, 128);
    try benchIncrementalDag(allocator, w, 256);
    try benchIncrementalHw(allocator, w, 64);
    try benchIncrementalHw(allocator, w, 128);
    try benchDeltaSnapshots(allocator, w);
    try benchParallelHybrid(allocator, w);
}
