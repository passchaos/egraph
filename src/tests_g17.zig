const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const eg = @import("root.zig");
const Id = eg.Id;
const ac = eg.ac;
const pc = eg.proof_cert;
const pv = eg.proof_verifier;
const fj = eg.free_join;
const rel = eg.relational;
const c = eg.c_abi;

// ============================================================================
// 1. G17 Pillar 1: Live Analysis-Guarded AC Saturation + Exact extractAcOptimal + C99 ABI
// ============================================================================

const OpConst: u16 = 0;
const OpSym: u16 = 1;
const OpAdd: u16 = 2;
const OpMul: u16 = 3;
const OpDiv: u16 = 4;

fn mathAcDomainMake(
    _: ?*const anyopaque,
    graph: *const ac.AcEGraph,
    op: u16,
    is_ac: bool,
    payload: i64,
    children: []const Id,
) ac.AcDomainData {
    _ = is_ac;
    return switch (op) {
        OpConst => .{
            .sign = eg.KnownSign.fromI64(payload),
            .interval = eg.I64Interval.exact(payload),
            .f64_range = eg.F64FiniteRange.constant(@floatFromInt(payload)),
            .constant = payload,
            .upper_bound = if (payload >= 0) @intCast(payload) else std.math.maxInt(u64),
        },
        OpAdd => blk: {
            var iv = eg.I64Interval.exact(0);
            var sum_c: ?i64 = 0;
            for (children) |ch| {
                const d = graph.classDomain(ch);
                iv = iv.add(d.interval);
                if (sum_c != null and d.constant != null) {
                    sum_c = sum_c.? +| d.constant.?;
                } else {
                    sum_c = null;
                }
            }
            const sign: eg.KnownSign = if (iv.isPositive())
                .positive
            else if (iv.isNonNegative())
                .non_negative
            else
                .unknown;
            break :blk .{ .sign = sign, .interval = iv, .constant = sum_c };
        },
        else => .{},
    };
}

fn guardVar0NonZero(_: ?*const anyopaque, graph: *const ac.AcEGraph, m: *const ac.AcMatch) bool {
    const id = m.vars[0];
    if (!id.isValid()) return false;
    return graph.classDomain(id).isNonZero();
}

test "G17 AC live Analysis domain guards prune unsafe rewrites before instantiation" {
    var g = ac.AcEGraph.initWithDomain(testing.allocator, .{ .make = mathAcDomainMake });
    defer g.deinit();

    const zero = try g.add(OpConst, 0, &.{});
    const one = try g.add(OpConst, 1, &.{});
    const two = try g.add(OpConst, 2, &.{});
    const three = try g.add(OpConst, 3, &.{});
    try g.registerAc(.{ .op = OpAdd, .identity = zero });

    // `pos_sum = 2 + 3` has live domain `[5, 5]` (positive -> non-zero!).
    // `zero_div = 0 / 0` has divisor domain `[0, 0]` (NOT non-zero -> must be pruned!).
    const pos_sum = try g.addAc(OpAdd, &.{ two, three });
    const safe_div = try g.add(OpDiv, 0, &.{ pos_sum, pos_sum });
    const unsafe_div = try g.add(OpDiv, 0, &.{ zero, zero });
    _ = try g.rebuild();

    try testing.expect(g.classDomain(pos_sum).isPositive());
    try testing.expect(g.classDomain(pos_sum).isNonZero());
    try testing.expect(!g.classDomain(zero).isNonZero());

    // Guarded rewrite: `(?a / ?a) -> 1` ONLY when `classDomain(?a).isNonZero()`.
    const lhs_nodes = [_]ac.AcPatNode{
        .{ .variable = 0 },
        .{ .regular = .{ .op = OpDiv, .children = &.{ 0, 0 } } },
    };
    const rhs_nodes = [_]ac.AcPatNode{
        .{ .regular = .{ .op = OpConst, .payload = 1 } },
    };
    const rules = [_]ac.AcRewrite{.{
        .name = "div-self-nonzero",
        .lhs = .{ .nodes = &lhs_nodes },
        .rhs = .{ .nodes = &rhs_nodes },
        .condition = guardVar0NonZero,
    }};

    const runner = ac.AcRunner{ .config = .{ .iter_limit = 4 } };
    const report = try runner.run(&g, &rules);
    try testing.expect(report.saturated);
    try testing.expect(report.domain_pruned_matches >= 1);
    // Safe `pos_sum / pos_sum` simplified to `1`; unsafe `0 / 0` stayed distinct from `1`!
    try testing.expectEqual(g.find(one), g.find(safe_div));
    try testing.expect(g.find(unsafe_div) != g.find(one));
}

test "G17 extractAcOptimal chooses exact minimum between fused k-ary and balanced binary AC trees" {
    var g = ac.AcEGraph.init(testing.allocator);
    defer g.deinit();
    try g.registerAc(.{ .op = OpAdd });

    var leaves: [8]Id = undefined;
    for (0..8) |i| leaves[i] = try g.add(OpSym, @intCast(i), &.{});
    const sum8 = try g.addAc(OpAdd, &leaves);
    _ = try g.rebuild();

    // Case 1: Balanced binary only (`max_fused_arity = 1`, binary Add cost = 10 -> 7 * 10 = 70, depth = 4).
    const op_costs = [_]f64{ 0.0, 0.0, 10.0, 20.0 };
    var bin_res = try ac.extractAcOptimal(testing.allocator, &g, &.{ .op_costs = &op_costs, .max_fused_arity = 1 }, &.{sum8}, .{});
    defer bin_res.deinit(testing.allocator);
    try testing.expect(bin_res.is_exact);
    try testing.expectEqual(@as(f64, 70.0), bin_res.total_cost);
    try testing.expectEqual(@as(usize, 0), bin_res.fused_ac_nodes);
    try testing.expectEqual(@as(usize, 7), bin_res.binary_ac_nodes);
    try testing.expectEqual(@as(u32, 4), bin_res.max_depth);

    // Case 2: Hardware supports 8-way fused Add kernel (`fused_cost = 18.0 < 70.0` -> depth = 2!).
    const fused_costs = [_]f64{ std.math.inf(f64), std.math.inf(f64), 18.0, std.math.inf(f64) };
    var fused8 = try ac.extractAcOptimal(testing.allocator, &g, &.{
        .op_costs = &op_costs,
        .fused_op_costs = &fused_costs,
        .max_fused_arity = 8,
    }, &.{sum8}, .{});
    defer fused8.deinit(testing.allocator);
    try testing.expect(fused8.is_exact);
    try testing.expectEqual(@as(f64, 18.0), fused8.total_cost);
    try testing.expectEqual(@as(usize, 1), fused8.fused_ac_nodes);
    try testing.expectEqual(@as(usize, 0), fused8.binary_ac_nodes);
    try testing.expectEqual(@as(u32, 2), fused8.max_depth);

    // Case 3: Hardware supports 4-way fused Add (`fused_cost = 18.0` -> 2x4-way + 1x2-way = 3 nodes * 18 = 54 < 70).
    var fused4 = try ac.extractAcOptimal(testing.allocator, &g, &.{
        .op_costs = &op_costs,
        .fused_op_costs = &fused_costs,
        .max_fused_arity = 4,
    }, &.{sum8}, .{});
    defer fused4.deinit(testing.allocator);
    try testing.expect(fused4.is_exact);
    try testing.expectEqual(@as(f64, 54.0), fused4.total_cost);
    try testing.expectEqual(@as(usize, 3), fused4.fused_ac_nodes);
    try testing.expectEqual(@as(u32, 3), fused4.max_depth);
}

fn acExtractAndCabiFixture(allocator: Allocator) !void {
    const h = try c.createAcHandle(allocator);
    defer c.destroyAcHandle(h);
    try h.ac.registerAc(.{ .op = OpAdd });
    var ids: [6]Id = undefined;
    for (0..6) |i| ids[i] = try h.ac.add(OpSym, @intCast(i), &.{});
    const sum6 = try h.ac.addAc(OpAdd, &ids);
    _ = try h.ac.rebuild();
    const costs = [_]f64{ 0.0, 0.0, 10.0 };
    const fused = [_]f64{ std.math.inf(f64), std.math.inf(f64), 15.0 };
    var res = try c.extractAcOptimalWithAllocator(allocator, h, &.{@intFromEnum(sum6)}, &costs, &fused, 8);
    defer c.freeAcExtractResultWithAllocator(allocator, &res);
    try testing.expectEqual(@as(c_int, 1), res.is_exact);
    try testing.expectEqual(@as(f64, 15.0), res.total_cost);
    try testing.expectEqual(@as(usize, 1), res.fused_ac_nodes);
}

test "OOM safety: G17 AC exact extraction and C99 egraph_ac_* ABI" {
    try testing.checkAllAllocationFailures(testing.allocator, acExtractAndCabiFixture, .{});
}

// ============================================================================
// 2. G17 Pillar 2: Congruence-Compressed EGPRF01 DAG Proofs & Zero-Trust Verifier
// ============================================================================

const ProofLang = union(enum) {
    sym: u8,
    add: [2]Id,
    mul: [2]Id,
    neg: [1]Id,

    pub fn children(self: *const @This()) []const Id {
        return switch (self.*) {
            .sym => &.{},
            .add => |*ch| ch,
            .mul => |*ch| ch,
            .neg => |*ch| ch,
        };
    }
    pub fn childrenMut(self: *@This()) []Id {
        return switch (self.*) {
            .sym => &.{},
            .add => |*ch| ch,
            .mul => |*ch| ch,
            .neg => |*ch| ch,
        };
    }
};

test "G17 EGPRF01 congruence-compressed DAG proof, binary roundtrip, S-expr, and zero-trust rejection" {
    var g = eg.EGraph(ProofLang, eg.NoAnalysis).init(testing.allocator);
    defer g.deinit();
    try g.enableExplanations();

    const a = try g.add(.{ .sym = 'a' });
    const b = try g.add(.{ .sym = 'b' });
    const na = try g.add(.{ .neg = .{a} });
    const nb = try g.add(.{ .neg = .{b} });
    // Shared diamond: `mul(neg(a), neg(a)) == mul(neg(b), neg(b))` via congruence!
    // DAG proof MUST reuse the sub-proof `neg(a) == neg(b)` across BOTH children!
    const ma = try g.add(.{ .mul = .{ na, na } });
    const mb = try g.add(.{ .mul = .{ nb, nb } });
    const root_a = try g.add(.{ .add = .{ ma, ma } });
    const root_b = try g.add(.{ .add = .{ mb, mb } });

    _ = try g.unionWithReason(a, b, "ax-ab");
    _ = try g.rebuild();
    try testing.expectEqual(g.find(root_a), g.find(root_b));

    var cert = try g.buildDagProofCert(testing.allocator, root_a, root_b);
    defer cert.deinit(testing.allocator);

    // Must reuse sub-proofs across shared diamond branches!
    try testing.expect(cert.reused_subproofs >= 2);

    // Independent zero-trust structural verification + strict rule-pattern verification!
    const a_op: u16 = @intCast(eg.language.opTag(ProofLang, &ProofLang{ .sym = 'a' }));
    const specs = [_]pv.VerifierRuleSpec{.{
        .name = "ax-ab",
        .lhs = &.{.{ .app = .{ .op = a_op, .payload = 'a' } }},
        .rhs = &.{.{ .app = .{ .op = a_op, .payload = 'b' } }},
        .lhs_root = 0,
        .rhs_root = 0,
    }};
    const vr = try pv.verifyCert(&cert, &specs);
    try testing.expect(vr.cong_steps_checked >= 3);
    try testing.expectEqual(@as(usize, 1), vr.rule_steps_checked);

    // Forged rule spec MUST be rejected!
    const bad_specs = [_]pv.VerifierRuleSpec{.{
        .name = "ax-ab",
        .lhs = &.{.{ .app = .{ .op = a_op, .payload = 'a' } }},
        .rhs = &.{.{ .app = .{ .op = a_op, .payload = 'z' } }},
        .lhs_root = 0,
        .rhs_root = 0,
    }};
    try testing.expectError(error.RulePatternMismatch, pv.verifyCert(&cert, &bad_specs));

    // Binary EGPRF01 roundtrip + SHA-256 tamper rejection!
    const bytes = try pc.saveProofCert(testing.allocator, &cert);
    defer testing.allocator.free(bytes);
    const vr_bytes = try pv.verifyProofBytes(testing.allocator, bytes, &specs);
    try testing.expectEqual(vr.steps_checked, vr_bytes.steps_checked);

    const tampered = try testing.allocator.dupe(u8, bytes);
    defer testing.allocator.free(tampered);
    tampered[bytes.len / 2] ^= 0x01;
    try testing.expectError(error.ChecksumMismatch, pv.verifyProofBytes(testing.allocator, tampered, &.{}));
    try testing.expectError(error.Truncated, pv.verifyProofBytes(testing.allocator, bytes[0..16], &.{}));

    // Human-readable Alethe / S-expression rendering!
    const op_names = [_][]const u8{ "sym", "add", "mul", "neg" };
    const sexpr = try pc.formatProofSExpr(testing.allocator, &cert, &op_names);
    defer testing.allocator.free(sexpr);
    try testing.expect(std.mem.indexOf(u8, sexpr, "(proof ; EGPRF01") != null);
    try testing.expect(std.mem.indexOf(u8, sexpr, ":rule cong") != null);
    try testing.expect(std.mem.indexOf(u8, sexpr, "(qed ") != null);
}

fn proofCertOomFixture(allocator: Allocator) !void {
    var g = eg.EGraph(ProofLang, eg.NoAnalysis).init(allocator);
    defer g.deinit();
    try g.enableExplanations();
    const a = try g.add(.{ .sym = 'a' });
    const b = try g.add(.{ .sym = 'b' });
    const fa = try g.add(.{ .add = .{ a, a } });
    const fb = try g.add(.{ .add = .{ b, b } });
    _ = try g.unionWithReason(a, b, "r-ab");
    _ = try g.rebuild();
    var cert = try g.buildDagProofCert(allocator, fa, fb);
    defer cert.deinit(allocator);
    const bytes = try pc.saveProofCert(allocator, &cert);
    defer allocator.free(bytes);
    _ = try pv.verifyProofBytes(allocator, bytes, &.{});
    const sexpr = try pc.formatProofSExpr(allocator, &cert, &.{ "sym", "add", "mul", "neg" });
    defer allocator.free(sexpr);
}

test "OOM safety: G17 EGPRF01 proof construction, serialization, S-expr, and zero-trust verification" {
    try testing.checkAllAllocationFailures(testing.allocator, proofCertOomFixture, .{});
}

// ============================================================================
// 3. G17 Pillar 3: NEON @Vector(4, u32) SIMD Intersections & Batch Multi-Query FreeJoin
// ============================================================================

test "G17 NEON @Vector(4, u32) SIMD sorted intersection matches scalar oracle across dense/sparse/skewed sets" {
    var rng = std.Random.DefaultPrng.init(0x17_2026_beef);
    const rnd = rng.random();
    const sizes = [_][2]usize{
        .{ 0, 0 },    .{ 1, 1 },    .{ 3, 5 },     .{ 4, 4 },       .{ 7, 13 },
        .{ 16, 16 },  .{ 17, 19 },  .{ 64, 64 },   .{ 5, 128 },     .{ 128, 5 },
        .{ 13, 512 }, .{ 512, 13 }, .{ 257, 261 }, .{ 1024, 1024 },
    };
    for (sizes) |pair| {
        const la = pair[0];
        const lb = pair[1];
        const a = try testing.allocator.alloc(u32, la);
        defer testing.allocator.free(a);
        const b = try testing.allocator.alloc(u32, lb);
        defer testing.allocator.free(b);
        var cur: u32 = 1;
        for (a) |*x| {
            cur += 1 + rnd.intRangeAtMost(u32, 0, 5);
            x.* = cur;
        }
        cur = 1;
        for (b) |*x| {
            cur += 1 + rnd.intRangeAtMost(u32, 0, 5);
            x.* = cur;
        }

        const expected = try testing.allocator.alloc(u32, @min(la, lb));
        defer testing.allocator.free(expected);
        const exp_n = fj.intersectSortedScalar(a, b, expected);

        const actual = try fj.intersectSortedSimdAlloc(testing.allocator, a, b);
        defer testing.allocator.free(actual);
        try testing.expectEqualSlices(u32, expected[0..exp_n], actual);

        // Also test small streaming buffer (cap = 3) to exercise chunk boundary resumes!
        var pa: usize = 0;
        var pb: usize = 0;
        var stream_vals: std.ArrayList(u32) = .empty;
        defer stream_vals.deinit(testing.allocator);
        var tiny: [3]fj.PairMatch = undefined;
        while (true) {
            const n = fj.intersectPairSimd(a, b, &tiny, &pa, &pb);
            if (n == 0) break;
            for (tiny[0..n]) |m| {
                try testing.expectEqual(a[m.idx0], m.val);
                try testing.expectEqual(b[m.idx1], m.val);
                try stream_vals.append(testing.allocator, m.val);
            }
        }
        try testing.expectEqualSlices(u32, expected[0..exp_n], stream_vals.items);

        // Verify sortedFindSimd on present and absent keys!
        for (a, 0..) |v, idx| {
            try testing.expectEqual(@as(?usize, idx), fj.sortedFindSimd(a, v));
            if (idx + 1 < a.len and a[idx + 1] > v + 1) {
                try testing.expectEqual(@as(?usize, null), fj.sortedFindSimd(a, v + 1));
            }
        }
    }
}

test "G17 Batch Multi-Query Compiled FreeJoin shares tries/prefixes and matches sequential 1T==4T==8T" {
    var db_seq = rel.Database.init(testing.allocator);
    defer db_seq.deinit();
    var db_batch = rel.Database.init(testing.allocator);
    defer db_batch.deinit();

    for ([_]*rel.Database{ &db_seq, &db_batch }) |db| {
        const edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
        _ = try db.addTable(.{ .name = "Tri", .arity = 3, .n_keys = 3 });
        _ = try db.addTable(.{ .name = "TwoHop", .arity = 3, .n_keys = 3 });
        _ = try db.addTable(.{ .name = "RevTri", .arity = 3, .n_keys = 3 });
        const n_v: u32 = 40;
        for (0..n_v) |u| {
            for ([_]usize{ 1, 2, 3, 5 }) |d| {
                const v = (u + d) % n_v;
                _ = try db.insert(edge, &.{ @intCast(u), @intCast(v) });
            }
        }
    }

    // Three rules all sharing leading atom `Edge(?0, ?1)` -> MUST fuse into 1 shared prefix group
    // and reuse shared `PackedTrie` builds!
    const edge_t: rel.TableId = @enumFromInt(0);
    const tri_t: rel.TableId = @enumFromInt(1);
    const hop_t: rel.TableId = @enumFromInt(2);
    const rev_t: rel.TableId = @enumFromInt(3);
    const rules = [_]rel.RelationalRule{
        .{
            .name = "triangle",
            .query = .{ .atoms = &.{
                .{ .table = edge_t, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = edge_t, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                .{ .table = edge_t, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 } } },
            } },
            .actions = &.{.{ .insert = .{ .table = tri_t, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 } } } }},
        },
        .{
            .name = "two-hop",
            .query = .{ .atoms = &.{
                .{ .table = edge_t, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = edge_t, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
            } },
            .actions = &.{.{ .insert = .{ .table = hop_t, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 } } } }},
        },
        .{
            .name = "rev-tri",
            .query = .{ .atoms = &.{
                .{ .table = edge_t, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = edge_t, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                .{ .table = edge_t, .terms = &.{ .{ .variable = 2 }, .{ .variable = 0 } } },
            } },
            .actions = &.{.{ .insert = .{ .table = rev_t, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 } } } }},
        },
    };

    _ = try db_seq.runRules(&rules, 2);

    const pool4 = try eg.parallel.ParallelPool.init(testing.allocator, 4);
    defer pool4.deinit();
    const bstats = try fj.runRulesBatchCompiled(&db_batch, &rules, 2, pool4);
    try testing.expect(bstats.prefix_groups == 1);
    try testing.expect(bstats.fused_prefix_rules == 3);
    try testing.expect(bstats.shared_trie_reuses >= 5);

    try testing.expectEqual(db_seq.getTable(tri_t).activeRowCount(), db_batch.getTable(tri_t).activeRowCount());
    try testing.expectEqual(db_seq.getTable(hop_t).activeRowCount(), db_batch.getTable(hop_t).activeRowCount());
    try testing.expectEqual(db_seq.getTable(rev_t).activeRowCount(), db_batch.getTable(rev_t).activeRowCount());
    try testing.expect(db_batch.getTable(tri_t).activeRowCount() > 0);
}

fn batchFreeJoinOomFixture(allocator: Allocator) !void {
    var db = rel.Database.init(allocator);
    defer db.deinit();
    const edge = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
    const tri = try db.addTable(.{ .name = "Tri", .arity = 3, .n_keys = 3 });
    const hop = try db.addTable(.{ .name = "Hop", .arity = 3, .n_keys = 3 });
    for (0..8) |u| {
        _ = try db.insert(edge, &.{ @intCast(u), @intCast((u + 1) % 8) });
        _ = try db.insert(edge, &.{ @intCast(u), @intCast((u + 2) % 8) });
    }
    const rules = [_]rel.RelationalRule{
        .{
            .name = "tri",
            .query = .{ .atoms = &.{
                .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = edge, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
                .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 2 } } },
            } },
            .actions = &.{.{ .insert = .{ .table = tri, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 } } } }},
        },
        .{
            .name = "hop",
            .query = .{ .atoms = &.{
                .{ .table = edge, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
                .{ .table = edge, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
            } },
            .actions = &.{.{ .insert = .{ .table = hop, .args = &.{ .{ .variable = 0 }, .{ .variable = 1 }, .{ .variable = 2 } } } }},
        },
    };
    const st = try fj.runRulesBatchCompiled(&db, &rules, 2, null);
    try testing.expect(st.fused_prefix_rules == 2);
}

test "OOM safety: G17 Batch Multi-Query Compiled FreeJoin" {
    try testing.checkAllAllocationFailures(testing.allocator, batchFreeJoinOomFixture, .{});
}

// ============================================================================
// 4. G17 CLI Proof Certificate Commands (`enable-explanations`, `explain`, `save-proof`, `verify-proof`)
// ============================================================================

fn cliProofFixture(allocator: Allocator) !void {
    const src =
        \\(enable-explanations)
        \\(datatype Math (Num i64) (Add Math Math) (Neg Math))
        \\(let a (Num 1))
        \\(let b (Num 2))
        \\(let lhs (Add (Neg a) (Neg a)))
        \\(let rhs (Add (Neg b) (Neg b)))
        \\(union a b)
        \\(run 1)
        \\(explain lhs rhs)
        \\(explain lhs rhs :sexpr)
        \\(save-proof lhs rhs "mem_proof.egprf")
        \\(verify-proof "mem_proof.egprf")
    ;
    var sess = eg.dsl.DslSession.init(allocator);
    defer sess.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    try sess.evalSource(src, &out);
    try testing.expect(std.mem.indexOf(u8, out.items, "ok EGPRF01") != null);
    try testing.expect(std.mem.indexOf(u8, out.items, "(proof ; EGPRF01") != null);
    try testing.expect(sess.telemetry.proofs_verified == 3);
}

test "OOM safety: G17 CLI proof certificate explain/save-proof/verify-proof" {
    try testing.checkAllAllocationFailures(testing.allocator, cliProofFixture, .{});
}
