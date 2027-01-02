const std = @import("std");
const eg = @import("root.zig");
const t = std.testing;
const Id = eg.Id;
const Scalar64 = eg.relational_affine_analysis.ModularStrideRange64;
const Scalar4 = eg.relational_affine_analysis.ModularStrideRange(4);
const Dep64 = eg.LoopDependence64;
const Dep4 = eg.LoopDependence(4);
const DimBound = eg.TensorDimBound;
const LoopSpec = eg.LoopSpec;
const LoopDepQuery = eg.LoopDepQuery;
const RingBufferSpec = eg.RingBufferSpec;
const LoopAccess = eg.LoopAccess;

const Tag = enum(u8) {
    sym,
    const_,
    add,
    sub,
    neg,
    mul,
    shl,
    bit_and,
    bit_or,
    bit_xor,
    bit_not,
    select,
    umax,
};

const Expr = struct {
    tag: Tag,
    val: u64 = 0,
    align_mod: u64 = 0,
    bounded: bool = false,
    min_val: u64 = 0,
    max_val: u64 = 0,
    kids: eg.SmallIds(3) = .{},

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

const Adapter64 = struct {
    pub fn op(n: *const Expr) eg.LoopDepOp {
        return switch (n.tag) {
            .sym => .unknown,
            .const_ => .constant,
            .add => .add,
            .sub => .sub,
            .neg => .neg,
            .mul => .mul,
            .shl => .shl,
            .bit_and => .bit_and,
            .bit_or => .bit_or,
            .bit_xor => .bit_xor,
            .bit_not => .bit_not,
            .select => .select,
            .umax => .umax,
        };
    }
    pub fn constantValue(n: *const Expr) u64 {
        return n.val;
    }
    pub fn inputFacts(n: *const Expr) Scalar64 {
        var sc = Scalar64.top;
        if (n.align_mod > 1) {
            sc.stride = .{ .modulus = n.align_mod, .residue = 0 };
        }
        if (n.bounded) {
            sc.facts.range.umin = n.min_val;
            sc.facts.range.umax = n.max_val;
        }
        return sc.reduce();
    }
};

const Analysis64 = eg.LoopDependenceAnalysis(Expr, Adapter64);
const Graph64 = eg.EGraph(Expr, Analysis64);

fn sym(g: *Graph64, id: u64) !Id {
    return g.add(.{ .tag = .sym, .val = id });
}
fn symAligned(g: *Graph64, id: u64, align_mod: u64) !Id {
    return g.add(.{ .tag = .sym, .val = id, .align_mod = align_mod });
}
fn symBounded(g: *Graph64, id: u64, lo: u64, hi: u64, align_mod: u64) !Id {
    return g.add(.{ .tag = .sym, .val = id, .align_mod = align_mod, .bounded = true, .min_val = lo, .max_val = hi });
}
fn lit(g: *Graph64, v: u64) !Id {
    return g.add(.{ .tag = .const_, .val = v });
}
fn bin(g: *Graph64, tag: Tag, a: Id, b: Id) !Id {
    return g.add(.{ .tag = tag, .kids = .init(&.{ a, b }) });
}
fn un(g: *Graph64, tag: Tag, a: Id) !Id {
    return g.add(.{ .tag = tag, .kids = .init(&.{a}) });
}

fn concreteRangesOverlapMod(comptime width: u7, p1: u64, len1: u64, p2: u64, len2: u64) bool {
    if (len1 == 0 or len2 == 0) return false;
    const period: u128 = @as(u128, 1) << width;
    if (@as(u128, len1) + @as(u128, len2) > period) return true;
    const mask: u64 = if (width == 64) std.math.maxInt(u64) else (@as(u64, 1) << @as(u6, @intCast(width))) - 1;
    const diff: u128 = (p2 -% p1) & mask;
    return diff < @as(u128, len1) or diff + @as(u128, len2) > period;
}

fn evalAffineConcrete(comptime width: u7, terms: []const eg.TensorAffineTerm, off: u64, vals: []const u64) u64 {
    const mask: u64 = if (width == 64) std.math.maxInt(u64) else (@as(u64, 1) << @as(u6, @intCast(width))) - 1;
    var acc: u64 = off & mask;
    for (terms) |tm| {
        acc = (acc +% (tm.stride *% vals[tm.dim_id.index()])) & mask;
    }
    return acc;
}

test "G40 loop-carried RAW/WAR/WAW dependence proofs, stencil distance splitting, and 64-bit wrap-around traps" {
    const a = t.allocator;
    var g = Graph64.init(a);
    defer g.deinit();

    const base = try symAligned(&g, 0, 128);
    const iter = try sym(&g, 1);

    // 1. Disjoint non-wrapping strided accesses: `base + 128*i` (len=64) across `trip_count = 1024`.
    const addr_128i = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), iter));
    const loop_1024 = LoopSpec{ .iter_dim = iter, .min_iter = 0, .trip_count = 1024, .step = 1 };

    const v_waw = Analysis64.analyzeLoopCarriedDependence(&g, addr_128i, .write, 64, addr_128i, .write, 64, .{
        .loop = loop_1024,
        .min_dist = 1,
        .max_dist = 1023,
    }, &.{});
    try t.expect(v_waw.independent);
    try t.expectEqual(eg.LoopDepKind.waw, v_waw.dep_kind);
    try t.expectEqual(@as(u64, 1023), v_waw.proven_safe_up_to);
    try t.expect(!v_waw.is_bottom);

    // 2. 64-bit wrap-around trap: `base + 128*i` with `trip_count = (1 << 57) + 1`, `d = 2^57` wraps:
    //    `128 * 2^57 == 2^64 == 0 (mod 2^64)` -> MUST FAIL CLOSED!
    const pow57: u64 = @as(u64, 1) << 57;
    const loop_wrap = LoopSpec{ .iter_dim = iter, .min_iter = 0, .trip_count = pow57 + 1, .step = 1 };
    const v_wrap = Analysis64.analyzeLoopCarriedDependence(&g, addr_128i, .write, 64, addr_128i, .read, 64, .{
        .loop = loop_wrap,
        .min_dist = 1,
        .max_dist = pow57,
    }, &.{});
    try t.expect(!v_wrap.independent);
    try t.expectEqual(eg.LoopDepKind.raw, v_wrap.dep_kind);
    // Prefix `d in [1..2^57 - 1]` IS provably safe!
    try t.expectEqual(pow57 - 1, v_wrap.proven_safe_up_to);
    try t.expect(Analysis64.proveLoopCarriedIndependent(&g, addr_128i, .write, 64, addr_128i, .read, 64, .{
        .loop = loop_wrap,
        .min_dist = 1,
        .max_dist = pow57 - 1,
    }, &.{}));

    // Negative stride wrap-around trap: `base - 16*i` wraps at `d = 2^60`!
    const pow60: u64 = @as(u64, 1) << 60;
    const addr_neg16 = try bin(&g, .sub, base, try bin(&g, .mul, try lit(&g, 16), iter));
    try t.expect(!Analysis64.proveLoopCarriedIndependent(&g, addr_neg16, .write, 8, addr_neg16, .write, 8, .{
        .loop = .{ .iter_dim = iter, .min_iter = 0, .trip_count = pow60 + 1, .step = 1 },
        .min_dist = 1,
        .max_dist = pow60,
    }, &.{}));
    try t.expect(Analysis64.proveLoopCarriedIndependent(&g, addr_neg16, .write, 8, addr_neg16, .write, 8, .{
        .loop = .{ .iter_dim = iter, .min_iter = 0, .trip_count = pow60, .step = 1 },
        .min_dist = 1,
        .max_dist = pow60 - 1,
    }, &.{}));

    // 3. Stencil `A[i+2] = A[i] + ...`: Write `base + 4*i + 8` (len 4), Read `base + 4*i` (len 4).
    //    True RAW dependence at `d == 2` ONLY! `d == 1` and `d in [3..200]` are independent!
    const addr_4i = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), iter));
    const addr_4i_p8 = try bin(&g, .add, addr_4i, try lit(&g, 8));
    const loop_256 = LoopSpec{ .iter_dim = iter, .min_iter = 0, .trip_count = 256, .step = 1 };

    // d == 1: Read(i+1) - Write(i) = -4 (disjoint!).
    try t.expect(Analysis64.proveLoopCarriedIndependent(&g, addr_4i_p8, .write, 4, addr_4i, .read, 4, .{
        .loop = loop_256,
        .min_dist = 1,
        .max_dist = 1,
    }, &.{}));
    // d in [1..2]: hits real RAW at d == 2!
    const v_raw2 = Analysis64.analyzeLoopCarriedDependence(&g, addr_4i_p8, .write, 4, addr_4i, .read, 4, .{
        .loop = loop_256,
        .min_dist = 1,
        .max_dist = 10,
    }, &.{});
    try t.expect(!v_raw2.independent);
    try t.expectEqual(@as(u64, 1), v_raw2.proven_safe_up_to);
    // d in [3..255]: Read(i+d) - Write(i) >= +4 (disjoint!).
    try t.expect(Analysis64.proveLoopCarriedIndependent(&g, addr_4i_p8, .write, 4, addr_4i, .read, 4, .{
        .loop = loop_256,
        .min_dist = 3,
        .max_dist = 255,
    }, &.{}));
    // WAR direction `Read(i)` -> `Write(i+d)`: `Write(i+d) - Read(i) = 4*d + 8 >= 12` for ALL `d >= 1`!
    const v_war = Analysis64.analyzeLoopCarriedDependence(&g, addr_4i, .read, 4, addr_4i_p8, .write, 4, .{
        .loop = loop_256,
        .min_dist = 1,
        .max_dist = 255,
    }, &.{});
    try t.expect(v_war.independent);
    try t.expectEqual(eg.LoopDepKind.war, v_war.dep_kind);

    // 4. RAR is always independent on valid inputs; invalid specs / bottom fail closed.
    const v_rar = Analysis64.analyzeLoopCarriedDependence(&g, addr_4i, .read, 4, addr_4i, .read, 4, .{
        .loop = loop_256,
        .min_dist = 1,
        .max_dist = 255,
    }, &.{});
    try t.expect(v_rar.independent);
    try t.expectEqual(eg.LoopDepKind.rar, v_rar.dep_kind);

    // Invalid specs fail closed (`trip_count == 0`, `step == 0`, `min_dist == 0`, `max_dist < min_dist`).
    try t.expect(!Analysis64.proveLoopCarriedIndependent(&g, addr_128i, .read, 4, addr_128i, .read, 4, .{
        .loop = .{ .iter_dim = iter, .trip_count = 0 },
        .min_dist = 1,
        .max_dist = 1,
    }, &.{}));
    try t.expect(!Analysis64.proveLoopCarriedIndependent(&g, addr_128i, .read, 4, addr_128i, .read, 4, .{
        .loop = .{ .iter_dim = iter, .trip_count = 16, .step = 0 },
        .min_dist = 1,
        .max_dist = 1,
    }, &.{}));
    try t.expect(!Analysis64.proveLoopCarriedIndependent(&g, addr_128i, .write, 4, addr_128i, .write, 4, .{
        .loop = loop_256,
        .min_dist = 0,
        .max_dist = 5,
    }, &.{}));

    // Distinct bounded non-wrapping arrays prove independent even with different bases.
    const arr_a = try symBounded(&g, 10, 0x1000, 0x1fff, 16);
    const arr_b = try symBounded(&g, 11, 0x4000, 0x4fff, 16);
    const pa = try bin(&g, .add, arr_a, try bin(&g, .mul, try lit(&g, 4), iter));
    const pb = try bin(&g, .add, arr_b, try bin(&g, .mul, try lit(&g, 4), iter));
    try t.expect(Analysis64.proveLoopCarriedIndependent(&g, pa, .write, 4, pb, .read, 4, .{
        .loop = .{ .iter_dim = iter, .min_iter = 0, .trip_count = 64, .step = 1 },
        .min_dist = 1,
        .max_dist = 63,
    }, &.{}));
}

test "G40 circular ring-buffer (iter mod S) producer-write vs consumer-read disjointness & overflow traps" {
    const a = t.allocator;
    var g = Graph64.init(a);
    defer g.deinit();

    // Blackwell SM110 TMA -> WGMMA circular SMEM tile buffer:
    //   addr = smem_base + 16384 * slot + 128 * row + 4 * col
    // where `row in [0, 128)`, `col in [0, 32)` => inner tile span is `[0, 127*128 + 31*4 + 4) = [0, 16384)`!
    const smem_base = try symAligned(&g, 0, 1024);
    const slot = try sym(&g, 1);
    const row = try sym(&g, 2);
    const col = try sym(&g, 3);

    const tile_off = try bin(&g, .add, try bin(&g, .mul, try lit(&g, 128), row), try bin(&g, .mul, try lit(&g, 4), col));
    const slot_off = try bin(&g, .mul, try lit(&g, 16384), slot);
    const prod_addr = try bin(&g, .add, try bin(&g, .add, smem_base, slot_off), tile_off);
    // Equivalent reassociated consumer expression unified via E-Graph union-find!
    const smem_alias = try sym(&g, 99);
    _ = try g.union_(smem_base, smem_alias);
    _ = try g.rebuild();
    const cons_addr = try bin(&g, .add, smem_alias, try bin(&g, .add, slot_off, tile_off));

    const tile_bounds = [_]DimBound{
        .{ .dim_id = row, .min = 0, .extent = 128 },
        .{ .dim_id = col, .min = 0, .extent = 32 },
    };

    // 1. Double-buffered `S = 2`, active lag `1`: PROVEN DISJOINT!
    const v_db = Analysis64.analyzeRingBufferDisjointness(&g, prod_addr, 4, cons_addr, 4, .{
        .slot_dim = slot,
        .num_stages = 2,
        .min_lag = 1,
        .max_lag = 1,
    }, &tile_bounds, &.{});
    try t.expect(v_db.disjoint);
    try t.expect(!v_db.has_same_slot_lag);
    try t.expect(!v_db.is_bottom);

    // 2. Triple-buffered `S = 3`, active lags `1..2`: PROVEN DISJOINT!
    const v_tb = Analysis64.analyzeRingBufferDisjointness(&g, prod_addr, 4, cons_addr, 4, .{
        .slot_dim = slot,
        .num_stages = 3,
        .min_lag = 1,
        .max_lag = 2,
    }, &tile_bounds, &.{});
    try t.expect(v_tb.disjoint);
    try t.expect(!v_tb.has_same_slot_lag);

    // 3. Same-slot lag collision (`S = 2`, `lag = 2` -> `2 % 2 == 0`!): CAUGHT & REJECTED!
    const v_same = Analysis64.analyzeRingBufferDisjointness(&g, prod_addr, 4, cons_addr, 4, .{
        .slot_dim = slot,
        .num_stages = 2,
        .min_lag = 1,
        .max_lag = 2,
    }, &tile_bounds, &.{});
    try t.expect(!v_same.disjoint);
    try t.expect(v_same.has_same_slot_lag);

    // 4. Off-by-one inner-tile overflow into next circular slot (`row in [0, 129)` -> max byte 16512 > 16384):
    //    CAUGHT & REJECTED!
    const bad_bounds = [_]DimBound{
        .{ .dim_id = row, .min = 0, .extent = 129 },
        .{ .dim_id = col, .min = 0, .extent = 32 },
    };
    try t.expect(!Analysis64.proveRingBufferDisjoint(&g, prod_addr, 4, cons_addr, 4, .{
        .slot_dim = slot,
        .num_stages = 2,
        .min_lag = 1,
        .max_lag = 1,
    }, &bad_bounds, &.{}));

    // 5. 64-bit modular wrap-around ring buffer trap:
    //    `slot_stride = 2^62`: `S = 3` fits (`3 * 2^62 < 2^64`), `S = 4` wraps (`4 * 2^62 == 0 mod 2^64`)!
    const huge_stride: u64 = @as(u64, 1) << 62;
    const huge_addr = try bin(&g, .add, smem_base, try bin(&g, .mul, try lit(&g, huge_stride), slot));
    try t.expect(Analysis64.proveRingBufferDisjoint(&g, huge_addr, 64, huge_addr, 64, .{
        .slot_dim = slot,
        .num_stages = 3,
        .min_lag = 1,
        .max_lag = 2,
    }, &.{}, &.{}));
    // With `S = 4` and `lag = 1`, `delta = -1` gives `-2^62` and `delta = +3` gives `3 * 2^62 == -2^62` (still non-zero!),
    // while `S = 5` with `lag = 4` gives `delta = -4 -> -4*2^62 == 0 (mod 2^64)` -> ALIASES!
    try t.expect(!Analysis64.proveRingBufferDisjoint(&g, huge_addr, 64, huge_addr, 64, .{
        .slot_dim = slot,
        .num_stages = 5,
        .min_lag = 1,
        .max_lag = 4,
    }, &.{}, &.{}));
}

test "G40 legal loop unroll-by-U, 2D interchange, and 2D tiling proofs & counterexamples" {
    const a = t.allocator;
    var g = Graph64.init(a);
    defer g.deinit();

    const base = try symAligned(&g, 0, 128);
    const i = try sym(&g, 1);
    const j = try sym(&g, 2);

    // 1. Unroll-by-U on stencil `A[i+2] = A[i] + 1`:
    //    `U = 2` (checks `d = 1`): LEGAL!
    //    `U = 4` (checks `d in 1..3`, hits `d = 2` RAW): ILLEGAL!
    const a_i = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), i));
    const a_ip2 = try bin(&g, .add, a_i, try lit(&g, 8));
    const a_ip4 = try bin(&g, .add, a_i, try lit(&g, 16));
    const loop_i = LoopSpec{ .iter_dim = i, .min_iter = 0, .trip_count = 64, .step = 1 };

    const acc_d2 = [_]LoopAccess{
        .{ .addr = a_ip2, .kind = .write, .len = 4 },
        .{ .addr = a_i, .kind = .read, .len = 4 },
    };
    try t.expect(Analysis64.proveUnrollByULegal(&g, &acc_d2, loop_i, 2, &.{}).legal);
    try t.expect(!Analysis64.proveUnrollByULegal(&g, &acc_d2, loop_i, 4, &.{}).legal);

    // Distance-4 stencil `A[i+4] = A[i] + 1`: `U = 4` LEGAL (`d in 1..3`), `U = 5` ILLEGAL (`d = 4`)!
    const acc_d4 = [_]LoopAccess{
        .{ .addr = a_ip4, .kind = .write, .len = 4 },
        .{ .addr = a_i, .kind = .read, .len = 4 },
    };
    try t.expect(Analysis64.proveUnrollByULegal(&g, &acc_d4, loop_i, 4, &.{}).legal);
    try t.expect(!Analysis64.proveUnrollByULegal(&g, &acc_d4, loop_i, 5, &.{}).legal);

    // 2. 2D Wavefront `A[i][j] = A[i-1][j] + A[i][j-1]`:
    //    `addr(i, j) = base + 128*i + 4*j` (`trip_i = 32, trip_j = 32`).
    //    Directions are `(<, =)` and `(=, <)` -> ZERO `(<, >)` -> BOTH interchange AND tiling LEGAL!
    const ij = try bin(&g, .add, base, try bin(&g, .add, try bin(&g, .mul, try lit(&g, 128), i), try bin(&g, .mul, try lit(&g, 4), j)));
    const im1_j = try bin(&g, .sub, ij, try lit(&g, 128));
    const i_jm1 = try bin(&g, .sub, ij, try lit(&g, 4));
    const outer = LoopSpec{ .iter_dim = i, .min_iter = 1, .trip_count = 31, .step = 1 };
    const inner = LoopSpec{ .iter_dim = j, .min_iter = 1, .trip_count = 31, .step = 1 };

    const wave_acc = [_]LoopAccess{
        .{ .addr = ij, .kind = .write, .len = 4 },
        .{ .addr = im1_j, .kind = .read, .len = 4 },
        .{ .addr = i_jm1, .kind = .read, .len = 4 },
    };
    try t.expect(Analysis64.proveLoopInterchangeLegal(&g, &wave_acc, outer, inner, &.{}).legal);
    try t.expect(Analysis64.proveLoopTilingLegal(&g, &wave_acc, outer, inner, 8, 8, &.{}).legal);
    // Out-of-bounds row-wrap trap (`j in 0..31` with row stride 128 = 32*4 -> `A[1][0-1] == A[0][31]`!):
    // Genuine `(<, >)` dependence at `(d_i=1, d_j=31)` MUST BE CAUGHT!
    const oob_inner = LoopSpec{ .iter_dim = j, .min_iter = 0, .trip_count = 32, .step = 1 };
    try t.expect(!Analysis64.proveLoopInterchangeLegal(&g, &wave_acc, outer, oob_inner, &.{}).legal);

    // 3. Anti-diagonal `A[i][j] = A[i-1][j+1] + 1` -> `(<, >)` dependence at `(d_i=1, d_j=1)`:
    //    BOTH interchange AND tiling `(4, 4)` MUST BE REJECTED!
    const im1_jp1 = try bin(&g, .add, im1_j, try lit(&g, 4));
    const anti_acc = [_]LoopAccess{
        .{ .addr = ij, .kind = .write, .len = 4 },
        .{ .addr = im1_jp1, .kind = .read, .len = 4 },
    };
    try t.expect(!Analysis64.proveLoopInterchangeLegal(&g, &anti_acc, outer, inner, &.{}).legal);
    try t.expect(!Analysis64.proveLoopTilingLegal(&g, &anti_acc, outer, inner, 4, 4, &.{}).legal);
    // Degenerate `tile_outer = 1` preserves lexicographical order -> legal!
    try t.expect(Analysis64.proveLoopTilingLegal(&g, &anti_acc, outer, inner, 1, 4, &.{}).legal);

    // 4. Distance-4 anti-diagonal `A[i][j] = A[i-4][j+1] + 1`:
    //    Full interchange ILLEGAL (`d_i = 4, d_j = 1`),
    //    Tiling `(4, 8)` PROVEN LEGAL (`1 <= d_i <= 3` has ZERO `(<, >)`!),
    //    Tiling `(5, 8)` ILLEGAL (`d_i = 4` falls inside same outer tile)!
    const im4_jp1 = try bin(&g, .add, try bin(&g, .sub, ij, try lit(&g, 512)), try lit(&g, 4));
    const d4_anti_acc = [_]LoopAccess{
        .{ .addr = ij, .kind = .write, .len = 4 },
        .{ .addr = im4_jp1, .kind = .read, .len = 4 },
    };
    try t.expect(!Analysis64.proveLoopInterchangeLegal(&g, &d4_anti_acc, outer, inner, &.{}).legal);
    try t.expect(Analysis64.proveLoopTilingLegal(&g, &d4_anti_acc, outer, inner, 4, 8, &.{}).legal);
    try t.expect(!Analysis64.proveLoopTilingLegal(&g, &d4_anti_acc, outer, inner, 5, 8, &.{}).legal);

    // 5. 64-bit wrap-around `(<, >)` trap:
    //    `addr = base + (2^63 + 4)*i + 4*j` (`d_i = 2, d_j = 2` -> `2*(2^63 + 4) - 2*4 = 2^64 == 0 mod 2^64`!):
    //    MUST BE REJECTED for both interchange and tiling `(4, 4)`!
    const trap_stride: u64 = (@as(u64, 1) << 63) + 4;
    const trap_ij = try bin(&g, .add, base, try bin(&g, .add, try bin(&g, .mul, try lit(&g, trap_stride), i), try bin(&g, .mul, try lit(&g, 4), j)));
    const trap_acc = [_]LoopAccess{.{ .addr = trap_ij, .kind = .write, .len = 4 }};
    try t.expect(!Analysis64.proveLoopInterchangeLegal(&g, &trap_acc, outer, inner, &.{}).legal);
    try t.expect(!Analysis64.proveLoopTilingLegal(&g, &trap_acc, outer, inner, 4, 4, &.{}).legal);
}

test "G40 exhaustive 4-bit exact concrete wrapping oracle (0 unsound claims across dependence, ring-buffer, unroll, interchange, tiling)" {
    var prng = std.Random.DefaultPrng.init(0x640_0004_beef);
    const rng = prng.random();

    const d_base = Id.fromIndex(0);
    const d_i = Id.fromIndex(1);
    const d_j = Id.fromIndex(2);
    const d_k = Id.fromIndex(3);

    // Part A: 2,500 4-bit loop-carried RAW/WAR/WAW dependence checks against EXHAUSTIVE concrete [0..15]^3 oracle!
    var dep_checked: usize = 0;
    var dep_proved: usize = 0;
    for (0..2500) |_| {
        const s_b1: u64 = rng.uintLessThan(u64, 2);
        const s_b2: u64 = if (rng.boolean()) s_b1 else rng.uintLessThan(u64, 2);
        const si1: u64 = rng.uintLessThan(u64, 16);
        const si2: u64 = if (rng.uintLessThan(u8, 3) != 0) si1 else rng.uintLessThan(u64, 16);
        const sj1: u64 = rng.uintLessThan(u64, 16);
        const sj2: u64 = if (rng.boolean()) sj1 else rng.uintLessThan(u64, 16);
        const o1: u64 = rng.uintLessThan(u64, 16);
        const o2: u64 = rng.uintLessThan(u64, 16);
        const len1: u64 = rng.uintLessThan(u64, 5);
        const len2: u64 = rng.uintLessThan(u64, 5);

        const t1 = [_]eg.TensorAffineTerm{
            .{ .dim_id = d_base, .stride = s_b1 },
            .{ .dim_id = d_i, .stride = si1 },
            .{ .dim_id = d_j, .stride = sj1 },
        };
        const t2 = [_]eg.TensorAffineTerm{
            .{ .dim_id = d_base, .stride = s_b2 },
            .{ .dim_id = d_i, .stride = si2 },
            .{ .dim_id = d_j, .stride = sj2 },
        };
        const f1 = Dep4.fromTermsOffset(&t1, Scalar4.constant(o1), Scalar4.top);
        const f2 = Dep4.fromTermsOffset(&t2, Scalar4.constant(o2), Scalar4.top);

        const min_i: u64 = rng.uintLessThan(u64, 16);
        const trip: u64 = 1 + rng.uintLessThan(u64, 16);
        const step: u64 = 1 + rng.uintLessThan(u64, 15);
        const min_d: u64 = 1 + rng.uintLessThan(u64, 6);
        const max_d: u64 = min_d + rng.uintLessThan(u64, 10);
        const j_min: u64 = rng.uintLessThan(u64, 16);
        const j_ext: u64 = 1 + rng.uintLessThan(u64, 16 - j_min);

        const q = LoopDepQuery{
            .loop = .{ .iter_dim = d_i, .min_iter = min_i, .trip_count = trip, .step = step },
            .min_dist = min_d,
            .max_dist = max_d,
        };
        const bounds = [_]DimBound{.{ .dim_id = d_j, .min = j_min, .extent = j_ext }};
        const k1: eg.LoopAccessKind = if (rng.boolean()) .write else .read;
        const k2: eg.LoopAccessKind = if (k1 == .read) .write else if (rng.boolean()) .read else .write;

        const verdict = Dep4.analyzeLoopCarriedDependenceFacts(f1, k1, len1, f2, k2, len2, q, &bounds, &.{});
        dep_checked += 1;

        if (verdict.independent or verdict.proven_safe_up_to > 0) {
            const check_lo = if (verdict.independent) min_d else 1;
            const check_hi = if (verdict.independent) @min(max_d, trip - 1) else verdict.proven_safe_up_to;
            if (verdict.independent) dep_proved += 1;
            if (check_lo <= check_hi) {
                for (0..16) |bv| {
                    var jv: u64 = j_min;
                    while (jv < j_min + j_ext) : (jv += 1) {
                        var d: u64 = check_lo;
                        while (d <= check_hi) : (d += 1) {
                            if (d >= trip) break;
                            var k: u64 = 0;
                            while (k + d < trip) : (k += 1) {
                                const iv1: u64 = (min_i +% k *% step) & 0xf;
                                const iv2: u64 = (min_i +% (k + d) *% step) & 0xf;
                                const p1 = evalAffineConcrete(4, &t1, o1, &.{ bv, iv1, jv, 0 });
                                const p2 = evalAffineConcrete(4, &t2, o2, &.{ bv, iv2, jv, 0 });
                                try t.expect(!concreteRangesOverlapMod(4, p1, len1, p2, len2));
                            }
                        }
                    }
                }
            }
        }
    }
    try t.expect(dep_checked == 2500 and dep_proved > 150);

    // Part B: 2,000 4-bit circular ring-buffer `(iter mod S)` checks against EXHAUSTIVE concrete oracle!
    var rb_proved: usize = 0;
    for (0..2000) |_| {
        const S: u64 = 1 + rng.uintLessThan(u64, 8);
        const min_lag: u64 = rng.uintLessThan(u64, 8);
        const max_lag: u64 = min_lag + rng.uintLessThan(u64, 6);
        const slot_stride_p: u64 = rng.uintLessThan(u64, 16);
        const slot_stride_c: u64 = if (rng.uintLessThan(u8, 4) != 0) slot_stride_p else rng.uintLessThan(u64, 16);
        const tile_sp: u64 = rng.uintLessThan(u64, 16);
        const tile_sc: u64 = rng.uintLessThan(u64, 16);
        const inv_s: u64 = rng.uintLessThan(u64, 16);
        const op: u64 = rng.uintLessThan(u64, 16);
        const oc: u64 = rng.uintLessThan(u64, 16);
        const len_p: u64 = rng.uintLessThan(u64, 5);
        const len_c: u64 = rng.uintLessThan(u64, 5);
        const t_min: u64 = rng.uintLessThan(u64, 8);
        const t_ext: u64 = 1 + rng.uintLessThan(u64, @min(@as(u64, 4), 16 - t_min));

        const tp = [_]eg.TensorAffineTerm{
            .{ .dim_id = d_base, .stride = 1 },
            .{ .dim_id = d_i, .stride = slot_stride_p },
            .{ .dim_id = d_j, .stride = tile_sp },
            .{ .dim_id = d_k, .stride = inv_s },
        };
        const tc = [_]eg.TensorAffineTerm{
            .{ .dim_id = d_base, .stride = 1 },
            .{ .dim_id = d_i, .stride = slot_stride_c },
            .{ .dim_id = d_j, .stride = tile_sc },
            .{ .dim_id = d_k, .stride = inv_s },
        };
        const fp = Dep4.fromTermsOffset(&tp, Scalar4.constant(op), Scalar4.top);
        const fc = Dep4.fromTermsOffset(&tc, Scalar4.constant(oc), Scalar4.top);
        const tile_b = [_]DimBound{.{ .dim_id = d_j, .min = t_min, .extent = t_ext }};
        const inv_b = [_]DimBound{.{ .dim_id = d_k, .min = 0, .extent = 4 }};
        const spec = RingBufferSpec{ .slot_dim = d_i, .num_stages = S, .min_lag = min_lag, .max_lag = max_lag };

        const v = Dep4.analyzeRingBufferDisjointnessFacts(fp, len_p, fc, len_c, spec, &tile_b, &inv_b, &.{});
        if (v.disjoint) {
            rb_proved += 1;
            var lag: u64 = min_lag;
            while (lag <= max_lag) : (lag += 1) {
                const rem = lag % S;
                for (0..S) |sp_idx| {
                    const sp: u64 = @intCast(sp_idx);
                    const sc: u64 = (sp + S - rem) % S;
                    for (0..4) |kv| {
                        var jp: u64 = t_min;
                        while (jp < t_min + t_ext) : (jp += 1) {
                            var jc: u64 = t_min;
                            while (jc < t_min + t_ext) : (jc += 1) {
                                // Base cancels; check base = 0 and base = 13.
                                for ([2]u64{ 0, 13 }) |bv| {
                                    const pp = evalAffineConcrete(4, &tp, op, &.{ bv, sp, jp, kv });
                                    const pc = evalAffineConcrete(4, &tc, oc, &.{ bv, sc, jc, kv });
                                    try t.expect(!concreteRangesOverlapMod(4, pp, len_p, pc, len_c));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    try t.expect(rb_proved > 100);

    // Part C: 1,500 4-bit unroll-by-U + 2D interchange + 2D tiling checks against EXHAUSTIVE concrete execution-order oracle!
    var unroll_proved: usize = 0;
    var inter_proved: usize = 0;
    var tile_proved: usize = 0;
    for (0..1500) |_| {
        const si: u64 = rng.uintLessThan(u64, 16);
        const sj: u64 = rng.uintLessThan(u64, 16);
        const off_w: u64 = rng.uintLessThan(u64, 16);
        const off_r: u64 = rng.uintLessThan(u64, 16);
        const len_w: u64 = 1 + rng.uintLessThan(u64, 3);
        const len_r: u64 = 1 + rng.uintLessThan(u64, 3);
        const trip_i: u64 = 1 + rng.uintLessThan(u64, 6);
        const trip_j: u64 = 1 + rng.uintLessThan(u64, 6);
        const step_i: u64 = 1 + rng.uintLessThan(u64, 4);
        const step_j: u64 = 1 + rng.uintLessThan(u64, 4);
        const ti: u64 = 1 + rng.uintLessThan(u64, 5);
        const tj: u64 = 1 + rng.uintLessThan(u64, 5);
        const u_fac: u64 = 1 + rng.uintLessThan(u64, 5);

        const tw = [_]eg.TensorAffineTerm{
            .{ .dim_id = d_base, .stride = 1 },
            .{ .dim_id = d_i, .stride = si },
            .{ .dim_id = d_j, .stride = sj },
        };
        const tr = [_]eg.TensorAffineTerm{
            .{ .dim_id = d_base, .stride = 1 },
            .{ .dim_id = d_i, .stride = si },
            .{ .dim_id = d_j, .stride = sj },
        };
        const fw = Dep4.fromTermsOffset(&tw, Scalar4.constant(off_w), Scalar4.top);
        const fr = Dep4.fromTermsOffset(&tr, Scalar4.constant(off_r), Scalar4.top);
        const accs = [_]Dep4.AccessFact{
            .{ .fact = fw, .kind = .write, .len = len_w },
            .{ .fact = fr, .kind = .read, .len = len_r },
        };
        const outer = LoopSpec{ .iter_dim = d_i, .min_iter = 0, .trip_count = trip_i, .step = step_i };
        const inner = LoopSpec{ .iter_dim = d_j, .min_iter = 0, .trip_count = trip_j, .step = step_j };

        // Check unroll-by-U on outer loop (with fixed j = 0..trip_j-1).
        const u_v = Dep4.proveUnrollByULegalFacts(&accs, outer, u_fac, &.{.{ .dim_id = d_j, .min = 0, .extent = trip_j }}, &.{});
        if (u_v.legal) {
            unroll_proved += 1;
            for (0..trip_j) |jv| {
                for (0..trip_i) |k1| {
                    var k2 = k1 + 1;
                    while (k2 < trip_i and k2 - k1 < u_fac) : (k2 += 1) {
                        const iv1 = (k1 *% step_i) & 0xf;
                        const iv2 = (k2 *% step_i) & 0xf;
                        const w1 = evalAffineConcrete(4, &tw, off_w, &.{ 0, iv1, jv, 0 });
                        const r1 = evalAffineConcrete(4, &tr, off_r, &.{ 0, iv1, jv, 0 });
                        const w2 = evalAffineConcrete(4, &tw, off_w, &.{ 0, iv2, jv, 0 });
                        const r2 = evalAffineConcrete(4, &tr, off_r, &.{ 0, iv2, jv, 0 });
                        try t.expect(!concreteRangesOverlapMod(4, w1, len_w, w2, len_w));
                        try t.expect(!concreteRangesOverlapMod(4, w1, len_w, r2, len_r));
                        try t.expect(!concreteRangesOverlapMod(4, r1, len_r, w2, len_w));
                    }
                }
            }
        }

        // Check 2D interchange against exact concrete reversal check!
        const ic_v = Dep4.proveLoopInterchangeLegalFacts(&accs, outer, inner, &.{}, &.{});
        if (ic_v.legal) {
            inter_proved += 1;
            for (0..trip_i) |k_i1| {
                for (k_i1 + 1..trip_i) |k_i2| {
                    for (0..trip_j) |k_j2| {
                        for (k_j2 + 1..trip_j) |k_j1| {
                            const iv1 = (k_i1 *% step_i) & 0xf;
                            const iv2 = (k_i2 *% step_i) & 0xf;
                            const jv1 = (k_j1 *% step_j) & 0xf;
                            const jv2 = (k_j2 *% step_j) & 0xf;
                            const w1 = evalAffineConcrete(4, &tw, off_w, &.{ 0, iv1, jv1, 0 });
                            const r1 = evalAffineConcrete(4, &tr, off_r, &.{ 0, iv1, jv1, 0 });
                            const w2 = evalAffineConcrete(4, &tw, off_w, &.{ 0, iv2, jv2, 0 });
                            const r2 = evalAffineConcrete(4, &tr, off_r, &.{ 0, iv2, jv2, 0 });
                            try t.expect(!concreteRangesOverlapMod(4, w1, len_w, w2, len_w));
                            try t.expect(!concreteRangesOverlapMod(4, w1, len_w, r2, len_r));
                            try t.expect(!concreteRangesOverlapMod(4, r1, len_r, w2, len_w));
                        }
                    }
                }
            }
        }

        // Check 2D tiling `(ti, tj)` against EXACT concrete tiled execution order `(k_i/ti, k_j/tj, k_i, k_j)`!
        const tl_v = Dep4.proveLoopTilingLegalFacts(&accs, outer, inner, ti, tj, &.{}, &.{});
        if (tl_v.legal) {
            tile_proved += 1;
            for (0..trip_i) |k_i1| {
                for (0..trip_j) |k_j1| {
                    for (0..trip_i) |k_i2| {
                        for (0..trip_j) |k_j2| {
                            // Pair ordered `(1) < (2)` in original `(k_i, k_j)` order:
                            if (!(k_i1 < k_i2 or (k_i1 == k_i2 and k_j1 < k_j2))) continue;
                            // Reversed by tiling `(ii, jj, i, j)`?
                            const ii1 = k_i1 / ti;
                            const jj1 = k_j1 / tj;
                            const ii2 = k_i2 / ti;
                            const jj2 = k_j2 / tj;
                            const reversed = (ii2 < ii1) or (ii2 == ii1 and jj2 < jj1);
                            if (!reversed) continue;
                            const iv1 = (k_i1 *% step_i) & 0xf;
                            const iv2 = (k_i2 *% step_i) & 0xf;
                            const jv1 = (k_j1 *% step_j) & 0xf;
                            const jv2 = (k_j2 *% step_j) & 0xf;
                            const w1 = evalAffineConcrete(4, &tw, off_w, &.{ 0, iv1, jv1, 0 });
                            const r1 = evalAffineConcrete(4, &tr, off_r, &.{ 0, iv1, jv1, 0 });
                            const w2 = evalAffineConcrete(4, &tw, off_w, &.{ 0, iv2, jv2, 0 });
                            const r2 = evalAffineConcrete(4, &tr, off_r, &.{ 0, iv2, jv2, 0 });
                            try t.expect(!concreteRangesOverlapMod(4, w1, len_w, w2, len_w));
                            try t.expect(!concreteRangesOverlapMod(4, w1, len_w, r2, len_r));
                            try t.expect(!concreteRangesOverlapMod(4, r1, len_r, w2, len_w));
                        }
                    }
                }
            }
        }
    }
    try t.expect(unroll_proved > 150 and inter_proved > 150 and tile_proved > 250);
}

test "G40 100,000 randomized 64-bit adversarial wrap-around & concrete oracle checks (0 unsound claims)" {
    var prng = std.Random.DefaultPrng.init(0x640_6464_cafe);
    const rng = prng.random();

    const d_base = Id.fromIndex(0);
    const d_i = Id.fromIndex(1);
    const d_j = Id.fromIndex(2);

    const pickStride64 = struct {
        fn pick(r: std.Random) u64 {
            return switch (r.uintLessThan(u8, 6)) {
                0 => @as(u64, 1) << r.uintLessThan(u6, 63), // exact power-of-two (including 2^57..2^62 wrap traps!)
                1 => 0 -% (@as(u64, 1) << r.uintLessThan(u6, 63)), // negative power-of-two
                2 => (@as(u64, 1) << 63) +% (4 * (1 + r.uintLessThan(u64, 16))), // high-bit + small stride
                3 => 4 * (1 + r.uintLessThan(u64, 64)),
                4 => 0 -% (4 * (1 + r.uintLessThan(u64, 64))),
                else => r.int(u64),
            };
        }
    }.pick;

    var proved_dep: usize = 0;
    var proved_rb: usize = 0;
    var proved_unroll: usize = 0;
    var proved_nest: usize = 0;

    // 1. 25,000 64-bit loop-carried dependence checks.
    for (0..25_000) |_| {
        const s1 = pickStride64(rng);
        const s2 = if (rng.uintLessThan(u8, 4) != 0) s1 else pickStride64(rng);
        const o1: u64 = rng.uintLessThan(u64, 512);
        const o2: u64 = rng.uintLessThan(u64, 512);
        const len1: u64 = 1 + rng.uintLessThan(u64, 64);
        const len2: u64 = 1 + rng.uintLessThan(u64, 64);
        const trip: u64 = 2 + (if (rng.boolean()) rng.uintLessThan(u64, 1024) else (@as(u64, 1) << rng.uintLessThan(u6, 60)));
        const step: u64 = if (rng.boolean()) 1 else (1 + rng.uintLessThan(u64, 16));
        const min_d: u64 = 1 + rng.uintLessThan(u64, 8);
        const max_d: u64 = min_d + rng.uintLessThan(u64, @min(trip, @as(u64, 4096)));

        const t1 = [_]eg.TensorAffineTerm{ .{ .dim_id = d_base, .stride = 1 }, .{ .dim_id = d_i, .stride = s1 } };
        const t2 = [_]eg.TensorAffineTerm{ .{ .dim_id = d_base, .stride = 1 }, .{ .dim_id = d_i, .stride = s2 } };
        const f1 = Dep64.fromTermsOffset(&t1, Scalar64.constant(o1), Scalar64.top);
        const f2 = Dep64.fromTermsOffset(&t2, Scalar64.constant(o2), Scalar64.top);
        const q = LoopDepQuery{
            .loop = .{ .iter_dim = d_i, .min_iter = 0, .trip_count = trip, .step = step },
            .min_dist = min_d,
            .max_dist = max_d,
        };
        const v = Dep64.analyzeLoopCarriedDependenceFacts(f1, .write, len1, f2, .read, len2, q, &.{}, &.{});
        if (v.independent and min_d < trip) {
            proved_dep += 1;
            const eff_max = @min(max_d, trip - 1);
            // Sample boundary distances (`min_d`, `eff_max`, and random `d`) + random `k` + random `base`.
            const ds = [3]u64{ min_d, eff_max, min_d + rng.uintLessThan(u64, eff_max - min_d + 1) };
            for (ds) |d| {
                const k: u64 = rng.uintLessThan(u64, trip - d);
                const bv: u64 = rng.int(u64);
                const p1 = (bv +% s1 *% (k *% step) +% o1);
                const p2 = (bv +% s2 *% ((k +% d) *% step) +% o2);
                try t.expect(!concreteRangesOverlapMod(64, p1, len1, p2, len2));
            }
        }
    }

    // 2. 25,000 64-bit circular ring-buffer checks.
    for (0..25_000) |_| {
        const S: u64 = 1 + rng.uintLessThan(u64, 8);
        const min_lag: u64 = rng.uintLessThan(u64, 6);
        const max_lag: u64 = min_lag + rng.uintLessThan(u64, 4);
        const ss = pickStride64(rng);
        const ts = 4 * (1 + rng.uintLessThan(u64, 32));
        const ext = 1 + rng.uintLessThan(u64, 64);
        const lp = 1 + rng.uintLessThan(u64, 32);
        const lc = 1 + rng.uintLessThan(u64, 32);
        const tp = [_]eg.TensorAffineTerm{ .{ .dim_id = d_base, .stride = 1 }, .{ .dim_id = d_i, .stride = ss }, .{ .dim_id = d_j, .stride = ts } };
        const fp = Dep64.fromTermsOffset(&tp, Scalar64.constant(0), Scalar64.top);
        const v = Dep64.analyzeRingBufferDisjointnessFacts(
            fp,
            lp,
            fp,
            lc,
            .{ .slot_dim = d_i, .num_stages = S, .min_lag = min_lag, .max_lag = max_lag },
            &.{.{ .dim_id = d_j, .min = 0, .extent = ext }},
            &.{},
            &.{},
        );
        if (v.disjoint) {
            proved_rb += 1;
            const lag = min_lag + rng.uintLessThan(u64, max_lag - min_lag + 1);
            const sp = rng.uintLessThan(u64, S);
            const sc = (sp + S - (lag % S)) % S;
            const jp = rng.uintLessThan(u64, ext);
            const jc = rng.uintLessThan(u64, ext);
            const bv = rng.int(u64);
            const pp = bv +% ss *% sp +% ts *% jp;
            const pc = bv +% ss *% sc +% ts *% jc;
            try t.expect(!concreteRangesOverlapMod(64, pp, lp, pc, lc));
        }
    }

    // 3. 25,000 64-bit unroll-by-U checks.
    for (0..25_000) |_| {
        const s = pickStride64(rng);
        const o1 = rng.uintLessThan(u64, 256);
        const o2 = rng.uintLessThan(u64, 256);
        const len = 1 + rng.uintLessThan(u64, 32);
        const u_fac = 1 + rng.uintLessThan(u64, 16);
        const trip = 2 + rng.uintLessThan(u64, 512);
        const t1 = [_]eg.TensorAffineTerm{ .{ .dim_id = d_base, .stride = 1 }, .{ .dim_id = d_i, .stride = s } };
        const f1 = Dep64.fromTermsOffset(&t1, Scalar64.constant(o1), Scalar64.top);
        const f2 = Dep64.fromTermsOffset(&t1, Scalar64.constant(o2), Scalar64.top);
        const accs = [_]Dep64.AccessFact{
            .{ .fact = f1, .kind = .write, .len = len },
            .{ .fact = f2, .kind = .read, .len = len },
        };
        const lp = LoopSpec{ .iter_dim = d_i, .min_iter = 0, .trip_count = trip, .step = 1 };
        const v = Dep64.proveUnrollByULegalFacts(&accs, lp, u_fac, &.{}, &.{});
        if (v.legal and u_fac > 1) {
            proved_unroll += 1;
            const max_d = @min(u_fac - 1, trip - 1);
            const d = 1 + rng.uintLessThan(u64, max_d);
            const k = rng.uintLessThan(u64, trip - d);
            const bv = rng.int(u64);
            const w1 = bv +% s *% k +% o1;
            const r1 = bv +% s *% k +% o2;
            const w2 = bv +% s *% (k + d) +% o1;
            const r2 = bv +% s *% (k + d) +% o2;
            try t.expect(!concreteRangesOverlapMod(64, w1, len, w2, len));
            try t.expect(!concreteRangesOverlapMod(64, w1, len, r2, len));
            try t.expect(!concreteRangesOverlapMod(64, r1, len, w2, len));
        }
    }

    // 4. 25,000 64-bit 2D interchange + tiling checks.
    for (0..25_000) |_| {
        const si = pickStride64(rng);
        const sj = pickStride64(rng);
        const ow: u64 = rng.uintLessThan(u64, 256);
        const or_: u64 = rng.uintLessThan(u64, 256);
        const len: u64 = 1 + rng.uintLessThan(u64, 16);
        const trip_i: u64 = 2 + rng.uintLessThan(u64, 64);
        const trip_j: u64 = 2 + rng.uintLessThan(u64, 64);
        const ti: u64 = 2 + rng.uintLessThan(u64, 16);
        const tj: u64 = 2 + rng.uintLessThan(u64, 16);

        const terms = [_]eg.TensorAffineTerm{ .{ .dim_id = d_base, .stride = 1 }, .{ .dim_id = d_i, .stride = si }, .{ .dim_id = d_j, .stride = sj } };
        const fw = Dep64.fromTermsOffset(&terms, Scalar64.constant(ow), Scalar64.top);
        const fr = Dep64.fromTermsOffset(&terms, Scalar64.constant(or_), Scalar64.top);
        const accs = [_]Dep64.AccessFact{
            .{ .fact = fw, .kind = .write, .len = len },
            .{ .fact = fr, .kind = .read, .len = len },
        };
        const outer = LoopSpec{ .iter_dim = d_i, .trip_count = trip_i };
        const inner = LoopSpec{ .iter_dim = d_j, .trip_count = trip_j };
        const v_tile = Dep64.proveLoopTilingLegalFacts(&accs, outer, inner, ti, tj, &.{}, &.{});
        if (v_tile.legal and tj < trip_j) {
            proved_nest += 1;
            const max_di = @min(ti - 1, trip_i - 1);
            const di = 1 + rng.uintLessThan(u64, max_di);
            const dj = 1 + rng.uintLessThan(u64, trip_j - 1);
            const iv1 = rng.uintLessThan(u64, trip_i - di);
            const jv2 = rng.uintLessThan(u64, trip_j - dj);
            const iv2 = iv1 + di;
            const jv1 = jv2 + dj;
            const bv = rng.int(u64);
            const w1 = bv +% si *% iv1 +% sj *% jv1 +% ow;
            const r1 = bv +% si *% iv1 +% sj *% jv1 +% or_;
            const w2 = bv +% si *% iv2 +% sj *% jv2 +% ow;
            const r2 = bv +% si *% iv2 +% sj *% jv2 +% or_;
            try t.expect(!concreteRangesOverlapMod(64, w1, len, w2, len));
            try t.expect(!concreteRangesOverlapMod(64, w1, len, r2, len));
            try t.expect(!concreteRangesOverlapMod(64, r1, len, w2, len));
        }
    }

    try t.expect(proved_dep > 1000 and proved_rb > 1000 and proved_unroll > 1000 and proved_nest > 1000);
}

test "G40 cyclic E-Graph convergence, MAX_TERMS widening, DidMerge.none idempotence, and exhaustive OOM" {
    const a = t.allocator;
    {
        var g = Graph64.init(a);
        defer g.deinit();

        // 1. Scale-countdown & cyclic self-additions terminate cleanly and preserve `DidMerge.none`!
        const x = try sym(&g, 0);
        const y = try sym(&g, 1);
        const y_minus_x = try bin(&g, .sub, y, x);
        _ = try g.union_(y, y_minus_x);
        const two_y = try bin(&g, .mul, try lit(&g, 2), y);
        _ = try g.union_(y, two_y);
        _ = try g.rebuild();
        // Idempotent second rebuild & `DidMerge.none` on self-merge!
        var d_y = g.classData(g.find(y)).*;
        const dm = Analysis64.merge(&d_y, d_y);
        try t.expect(!dm.a_changed and !dm.b_changed);
        _ = try g.rebuild();

        // 2. Contradictory cycle `z == z + 1` detects `bottom` and fails closed on every query!
        const z = try sym(&g, 2);
        const z_p1 = try bin(&g, .add, z, try lit(&g, 1));
        _ = try g.union_(z, z_p1);
        _ = try g.rebuild();
        try t.expect(g.classData(g.find(z)).isBottom());
        try t.expect(!Analysis64.proveLoopCarriedIndependent(&g, z, .read, 4, z, .read, 4, .{
            .loop = .{ .iter_dim = x, .trip_count = 8 },
            .min_dist = 1,
            .max_dist = 4,
        }, &.{}));
        try t.expect(!Analysis64.proveRingBufferDisjoint(&g, z, 4, z, 4, .{
            .slot_dim = x,
            .num_stages = 2,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{}, &.{}));
        try t.expect(!Analysis64.proveUnrollByULegal(&g, &.{.{ .addr = z, .kind = .read, .len = 4 }}, .{
            .iter_dim = x,
            .trip_count = 8,
        }, 2, &.{}).legal);

        // 3. `MAX_TERMS` overflow widening (`6` distinct dims summed -> soundly drops to `<= 5` terms).
        var sum_id = try sym(&g, 10);
        for (11..16) |k| {
            sum_id = try bin(&g, .add, sum_id, try sym(&g, k));
        }
        _ = try g.rebuild();
        const wide_fact = Analysis64.canonicalize(&g, sum_id);
        try t.expect(!wide_fact.isBottom());
        try t.expect(wide_fact.layout.num_terms <= eg.loop_dependence_analysis.MAX_TERMS);
    }

    // 4. Exhaustive `checkAllAllocationFailures` OOM verification (0 leaks!).
    const OomCtx = struct {
        fn run(alloc: std.mem.Allocator) !void {
            var g = Graph64.init(alloc);
            defer g.deinit();
            const base = try symAligned(&g, 0, 128);
            const iter = try sym(&g, 1);
            const slot = try sym(&g, 2);
            const row = try sym(&g, 3);
            const addr_loop = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 64), iter));
            const addr_ring = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4096), slot)), try bin(&g, .mul, try lit(&g, 64), row));
            const alias = try sym(&g, 42);
            _ = try g.union_(base, alias);
            _ = try g.rebuild();
            try t.expect(Analysis64.proveLoopCarriedIndependent(&g, addr_loop, .write, 32, addr_loop, .read, 32, .{
                .loop = .{ .iter_dim = iter, .trip_count = 64 },
                .min_dist = 1,
                .max_dist = 63,
            }, &.{}));
            try t.expect(Analysis64.proveRingBufferDisjoint(&g, addr_ring, 32, addr_ring, 32, .{
                .slot_dim = slot,
                .num_stages = 3,
                .min_lag = 1,
                .max_lag = 2,
            }, &.{.{ .dim_id = row, .min = 0, .extent = 64 }}, &.{}));
        }
    };
    try t.checkAllAllocationFailures(a, OomCtx.run, .{});
}

test "G40 v2 audit regressions: [B1] non-affine selfRoot varying-dim soundness & [B2] Id.invalid/OOB fail-closed guards" {
    const a = t.allocator;

    // [B1-1] 1D loop-carried dependence & unroll:
    //        Write(i) = base + 4*i + 4*(i & 7) + 8 vs Read(i) = base + 4*i + 4*(i & 7), len=4, i in [0, 16)
    //        Concrete RAW collision at d=1: Write(0) = base+8 == Read(1) = base+8!
    {
        var g = Graph64.init(a);
        defer g.deinit();

        const base = try symAligned(&g, 0, 64);
        const iter = try sym(&g, 1);
        const batch = try sym(&g, 2);
        const c4 = try lit(&g, 4);
        const c7 = try lit(&g, 7);
        const c8 = try lit(&g, 8);
        const c3 = try lit(&g, 3);

        const i_and_7 = try bin(&g, .bit_and, iter, c7);
        const term_i = try bin(&g, .mul, c4, iter);
        const term_swz = try bin(&g, .mul, c4, i_and_7);
        const read_addr = try bin(&g, .add, try bin(&g, .add, base, term_i), term_swz);
        const write_addr = try bin(&g, .add, read_addr, c8);
        _ = try g.rebuild();

        const lp = LoopSpec{ .iter_dim = iter, .trip_count = 16 };
        const dep_v = Analysis64.analyzeLoopCarriedDependence(&g, write_addr, .write, 4, read_addr, .read, 4, .{
            .loop = lp,
            .min_dist = 1,
            .max_dist = 1,
        }, &.{});
        try t.expect(!dep_v.is_bottom);
        try t.expect(!dep_v.independent);

        const accs = [_]LoopAccess{
            .{ .addr = write_addr, .kind = .write, .len = 4 },
            .{ .addr = read_addr, .kind = .read, .len = 4 },
        };
        const unroll_v = Analysis64.proveUnrollByULegal(&g, &accs, lp, 2, &.{});
        try t.expect(!unroll_v.is_bottom);
        try t.expect(!unroll_v.legal);

        // Transitive unioned alias `k == (i & 7)` MUST also be caught as varying!
        const k_alias = try sym(&g, 99);
        _ = try g.union_(k_alias, i_and_7);
        _ = try g.rebuild();
        const aliased_read = try bin(&g, .add, try bin(&g, .add, base, term_i), try bin(&g, .mul, c4, k_alias));
        const aliased_write = try bin(&g, .add, aliased_read, c8);
        _ = try g.rebuild();
        try t.expect(!Analysis64.proveLoopCarriedIndependent(&g, aliased_write, .write, 4, aliased_read, .read, 4, .{
            .loop = lp,
            .min_dist = 1,
            .max_dist = 1,
        }, &.{}));

        // `MAX_TERMS` overflow depending on `iter`: `(x0+x1+x2+x3+x4+iter)` becomes a `selfRoot` E-Class
        // that transitively reaches `iter`, so `overflow + 4*i + 8` vs `overflow + 4*i` MUST NOT cancel!
        var ovf = try sym(&g, 200);
        for (201..205) |k| {
            ovf = try bin(&g, .add, ovf, try sym(&g, k));
        }
        ovf = try bin(&g, .add, ovf, iter);
        const ovf_read = try bin(&g, .add, ovf, term_i);
        const ovf_write = try bin(&g, .add, ovf_read, c8);
        _ = try g.rebuild();
        try t.expect(!Analysis64.proveLoopCarriedIndependent(&g, ovf_write, .write, 4, ovf_read, .read, 4, .{
            .loop = lp,
            .min_dist = 1,
            .max_dist = 1,
        }, &.{}));

        // Positive precision control: genuinely loop-invariant non-affine `4*(batch & 3)` DOES NOT depend on `iter`,
        // so `base + 4*(batch & 3) + 4*i` STILL proves loop-carried independent across `d in [1, 15]`!
        const b_and_3 = try bin(&g, .bit_and, batch, c3);
        const inv_addr = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, c4, b_and_3)), term_i);
        _ = try g.rebuild();
        try t.expect(Analysis64.proveLoopCarriedIndependent(&g, inv_addr, .write, 4, inv_addr, .read, 4, .{
            .loop = lp,
            .min_dist = 1,
            .max_dist = 15,
        }, &.{}));
    }

    // [B1-2] 2D Loop Interchange (`EXTRA-2`) & 2D Loop Tiling (`tile_outer=4, tile_inner=4`):
    //        Write = Read = base + 4*j + 4*(i & 1), len=4, i in [0, 4), j in [0, 4)
    //        Concrete (<, >) RAW hazard: (i=0, j=1) -> base+4 == (i=1, j=0) -> base+4 (di=+1, dj=-1)!
    {
        var g = Graph64.init(a);
        defer g.deinit();

        const base = try symAligned(&g, 0, 64);
        const dim_i = try sym(&g, 1);
        const dim_j = try sym(&g, 2);
        const c4 = try lit(&g, 4);
        const c1 = try lit(&g, 1);

        const i_and_1 = try bin(&g, .bit_and, dim_i, c1);
        const addr = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, c4, dim_j)), try bin(&g, .mul, c4, i_and_1));
        _ = try g.rebuild();

        const outer = LoopSpec{ .iter_dim = dim_i, .trip_count = 4 };
        const inner = LoopSpec{ .iter_dim = dim_j, .trip_count = 4 };
        const accs = [_]LoopAccess{
            .{ .addr = addr, .kind = .write, .len = 4 },
            .{ .addr = addr, .kind = .read, .len = 4 },
        };

        const iv = Analysis64.proveLoopInterchangeLegal(&g, &accs, outer, inner, &.{});
        try t.expect(!iv.is_bottom);
        try t.expect(!iv.legal);

        // With `trip = 8, tile_outer = 4, tile_inner = 4`: tiling reverses (i=0, j=4) vs (i=1, j=3) -> MUST be rejected!
        const outer8 = LoopSpec{ .iter_dim = dim_i, .trip_count = 8 };
        const inner8 = LoopSpec{ .iter_dim = dim_j, .trip_count = 8 };
        const tv = Analysis64.proveLoopTilingLegal(&g, &accs, outer8, inner8, 4, 4, &.{});
        try t.expect(!tv.is_bottom);
        try t.expect(!tv.legal);
    }

    // [B1-3] Circular Ring-Buffer Hopper/Blackwell TMA Swizzles (`EXTRA-1a/1b/1c`):
    {
        var g = Graph64.init(a);
        defer g.deinit();

        const base = try symAligned(&g, 0, 64);
        const slot = try sym(&g, 1);
        const tx = try sym(&g, 2);
        const c1 = try lit(&g, 1);
        const c3 = try lit(&g, 3);
        const c4 = try lit(&g, 4);
        const c16 = try lit(&g, 16);

        const slot16 = try bin(&g, .mul, c16, slot);
        const tx_and_3 = try bin(&g, .bit_and, tx, c3);
        const tx_xor_slot = try bin(&g, .bit_xor, tx, slot);
        const slot_and_1 = try bin(&g, .bit_and, slot, c1);

        // EXTRA-1a: base + 16*slot + 4*(tx & 3), len=8, S=2, lag=1, tx in [0, 4) -> OVERLAPS [base+16, base+20)!
        const addr_1a = try bin(&g, .add, try bin(&g, .add, base, slot16), try bin(&g, .mul, c4, tx_and_3));
        // EXTRA-1b: base + 16*slot + 4*(tx ^ slot), len=8, S=2, lag=1, tx in [0, 4) -> OVERLAPS [base+16, base+20)!
        const addr_1b = try bin(&g, .add, try bin(&g, .add, base, slot16), try bin(&g, .mul, c4, tx_xor_slot));
        // EXTRA-1c: prod = base + 4*(slot & 1) + 4 vs cons = base + 4*(slot & 1), len=4, S=2, lag=1 -> COLLIDES at base+4!
        const addr_1c_cons = try bin(&g, .add, base, try bin(&g, .mul, c4, slot_and_1));
        const addr_1c_prod = try bin(&g, .add, addr_1c_cons, c4);
        _ = try g.rebuild();

        const spec = RingBufferSpec{ .slot_dim = slot, .num_stages = 2, .min_lag = 1, .max_lag = 1 };
        const tbounds = [_]DimBound{.{ .dim_id = tx, .min = 0, .extent = 4 }};

        const v1a_overlap = Analysis64.analyzeRingBufferDisjointness(&g, addr_1a, 8, addr_1a, 8, spec, &tbounds, &.{});
        try t.expect(!v1a_overlap.is_bottom and !v1a_overlap.disjoint);
        // Precision check: at `len = 4`, `[base+0..16)` and `[base+16..32)` ARE genuinely disjoint -> still proven!
        const v1a_ok = Analysis64.analyzeRingBufferDisjointness(&g, addr_1a, 4, addr_1a, 4, spec, &tbounds, &.{});
        try t.expect(!v1a_ok.is_bottom and v1a_ok.disjoint);

        const v1b = Analysis64.analyzeRingBufferDisjointness(&g, addr_1b, 8, addr_1b, 8, spec, &tbounds, &.{});
        try t.expect(!v1b.is_bottom and !v1b.disjoint);

        const v1c = Analysis64.analyzeRingBufferDisjointness(&g, addr_1c_prod, 4, addr_1c_cons, 4, spec, &.{}, &.{});
        try t.expect(!v1c.is_bottom and !v1c.disjoint);
    }

    // [B2] `Id.invalid` and out-of-range `Id` fail closed cleanly with `is_bottom = true` (ZERO SIGABRT!)
    //      Tested BOTH before any `union_` (`!has_unions`) AND after `union_` + `rebuild()` (`has_unions`)!
    for ([_]bool{ false, true }) |do_union| {
        var g = Graph64.init(a);
        defer g.deinit();

        const base = try sym(&g, 0);
        const iter = try sym(&g, 1);
        const inner_dim = try sym(&g, 2);
        const addr = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), iter));
        if (do_union) {
            const alias = try sym(&g, 3);
            _ = try g.union_(base, alias);
            _ = try g.rebuild();
        }

        const bad_ids = [_]Id{ Id.invalid, Id.fromIndex(999_999) };
        for (bad_ids) |bad| {
            try t.expect(Analysis64.canonicalize(&g, bad).isBottom());

            // 1. `bounds` contains invalid/OOB `dim_id`.
            const v_dep_b = Analysis64.analyzeLoopCarriedDependence(&g, addr, .write, 4, addr, .read, 4, .{
                .loop = .{ .iter_dim = iter, .trip_count = 8 },
                .min_dist = 1,
                .max_dist = 4,
            }, &.{.{ .dim_id = bad, .min = 0, .extent = 4 }});
            try t.expect(!v_dep_b.independent and v_dep_b.is_bottom);

            // 2. `first_addr` / `second_addr` / `iter_dim` invalid/OOB.
            const v_dep_a = Analysis64.analyzeLoopCarriedDependence(&g, bad, .write, 4, addr, .read, 4, .{
                .loop = .{ .iter_dim = iter, .trip_count = 8 },
                .min_dist = 1,
                .max_dist = 4,
            }, &.{});
            try t.expect(!v_dep_a.independent and v_dep_a.is_bottom);

            const v_dep_i = Analysis64.analyzeLoopCarriedDependence(&g, addr, .write, 4, addr, .read, 4, .{
                .loop = .{ .iter_dim = bad, .trip_count = 8 },
                .min_dist = 1,
                .max_dist = 4,
            }, &.{});
            try t.expect(!v_dep_i.independent and v_dep_i.is_bottom);

            // 3. Ring-buffer with invalid/OOB in `tile_bounds`, `slot_dim`, `prod_addr`.
            const v_rb_tb = Analysis64.analyzeRingBufferDisjointness(&g, addr, 4, addr, 4, .{
                .slot_dim = iter,
                .num_stages = 2,
                .min_lag = 1,
                .max_lag = 1,
            }, &.{.{ .dim_id = bad, .min = 0, .extent = 4 }}, &.{});
            try t.expect(!v_rb_tb.disjoint and v_rb_tb.is_bottom);

            const v_rb_s = Analysis64.analyzeRingBufferDisjointness(&g, addr, 4, addr, 4, .{
                .slot_dim = bad,
                .num_stages = 2,
                .min_lag = 1,
                .max_lag = 1,
            }, &.{}, &.{});
            try t.expect(!v_rb_s.disjoint and v_rb_s.is_bottom);

            // 4. Unroll / Interchange / Tiling with invalid/OOB in `accesses`, `bounds`, or `iter_dim`.
            const v_unr = Analysis64.proveUnrollByULegal(&g, &.{.{ .addr = bad, .kind = .write, .len = 4 }}, .{
                .iter_dim = iter,
                .trip_count = 8,
            }, 2, &.{});
            try t.expect(!v_unr.legal and v_unr.is_bottom);

            const v_int = Analysis64.proveLoopInterchangeLegal(
                &g,
                &.{.{ .addr = addr, .kind = .write, .len = 4 }},
                .{ .iter_dim = iter, .trip_count = 4 },
                .{ .iter_dim = bad, .trip_count = 4 },
                &.{},
            );
            try t.expect(!v_int.legal and v_int.is_bottom);

            const v_til = Analysis64.proveLoopTilingLegal(
                &g,
                &.{.{ .addr = addr, .kind = .write, .len = 4 }},
                .{ .iter_dim = iter, .trip_count = 8 },
                .{ .iter_dim = inner_dim, .trip_count = 8 },
                4,
                4,
                &.{.{ .dim_id = bad, .min = 0, .extent = 4 }},
            );
            try t.expect(!v_til.legal and v_til.is_bottom);
        }
    }
}

test "G40 v3 audit regressions: [V2-B1] bidirectional equational seed taint (all 7 repros) & [V2-B2] dirty graph fail-closed" {
    const a = t.allocator;

    // [V2-B1.1] Zero-union derived `iter = add(k, 1)` (`k < iter`):
    //           w = base + 4*iter (len 4), r = w - 4 (len 4) -> concrete RAW w(0) == r(1) == base!
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        const k = try sym(&g, 1);
        const c1 = try lit(&g, 1);
        const c4 = try lit(&g, 4);
        const iter = try bin(&g, .add, k, c1);
        const w = try bin(&g, .add, base, try bin(&g, .mul, c4, iter));
        const r = try bin(&g, .sub, w, c4);
        const v = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 4, r, .read, 4, .{
            .loop = .{ .iter_dim = iter, .trip_count = 8 },
            .min_dist = 1,
            .max_dist = 1,
        }, &.{});
        try t.expect(!v.independent);
        // Contradictory narrow bound on coupled `k` (`k in [0, 1)` while `iter = k + 1` has `trip_count = 8`) MUST fail closed!
        const v_narrow = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 4, r, .read, 4, .{
            .loop = .{ .iter_dim = iter, .trip_count = 8 },
            .min_dist = 1,
            .max_dist = 1,
        }, &.{.{ .dim_id = k, .min = 0, .extent = 1 }});
        try t.expect(!v_narrow.independent and v_narrow.is_bottom);
    }

    // [V2-B1.2] Unioned `union_(iter, add(k, 1))`, `k < iter`:
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        const k = try sym(&g, 1);
        const iter = try sym(&g, 2);
        const c1 = try lit(&g, 1);
        const c4 = try lit(&g, 4);
        _ = try g.union_(iter, try bin(&g, .add, k, c1));
        _ = try g.rebuild();
        const w = try bin(&g, .add, base, try bin(&g, .mul, c4, iter));
        const r = try bin(&g, .sub, w, c4);
        const v = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 4, r, .read, 4, .{
            .loop = .{ .iter_dim = iter, .trip_count = 8 },
            .min_dist = 1,
            .max_dist = 1,
        }, &.{});
        try t.expect(!v.independent);
    }

    // [V2-B1.3] Unioned `union_(iter, add(k, 1))`, `iter < k`:
    //           r = base + 4*iter + 4*(k & 7), w = r + 8 -> RAW at iter=1 (k=0) vs iter=2 (k=1)!
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        const iter = try sym(&g, 1);
        const k = try sym(&g, 2);
        const c1 = try lit(&g, 1);
        const c4 = try lit(&g, 4);
        const c7 = try lit(&g, 7);
        const c8 = try lit(&g, 8);
        _ = try g.union_(iter, try bin(&g, .add, k, c1));
        _ = try g.rebuild();
        const r = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, c4, iter)), try bin(&g, .mul, c4, try bin(&g, .bit_and, k, c7)));
        const w = try bin(&g, .add, r, c8);
        const lp = LoopSpec{ .iter_dim = iter, .trip_count = 16 };
        const v = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 4, r, .read, 4, .{
            .loop = lp,
            .min_dist = 1,
            .max_dist = 1,
        }, &.{});
        try t.expect(!v.independent);
        const uv = Analysis64.proveUnrollByULegal(&g, &.{
            .{ .addr = w, .kind = .write, .len = 4 },
            .{ .addr = r, .kind = .read, .len = 4 },
        }, lp, 2, &.{});
        try t.expect(!uv.legal);
    }

    // [V2-B1.4] Ring-buffer `union_(slot, add(prev, 1))`, `prev < slot`:
    //           prod = base + 4*slot, cons = prod + 4, S=2, lag=1 -> prod(slot=1) == cons(slot=0)!
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        const prev = try sym(&g, 1);
        const slot = try sym(&g, 2);
        const c1 = try lit(&g, 1);
        const c4 = try lit(&g, 4);
        _ = try g.union_(slot, try bin(&g, .add, prev, c1));
        _ = try g.rebuild();
        const prod = try bin(&g, .add, base, try bin(&g, .mul, c4, slot));
        const cons = try bin(&g, .add, prod, c4);
        const rv = Analysis64.analyzeRingBufferDisjointness(&g, prod, 4, cons, 4, .{
            .slot_dim = slot,
            .num_stages = 2,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{}, &.{});
        try t.expect(!rv.disjoint);
    }

    // [V2-B1.5] Ring-buffer tile alias `union_(tx, add(ty, 1))`:
    //           addr = base + 16*slot + 4*(ty & 3), len=8, S=2, lag=1, tile_bounds={tx in [0, 4)}!
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        const slot = try sym(&g, 1);
        const tx = try sym(&g, 2);
        const ty = try sym(&g, 3);
        const c1 = try lit(&g, 1);
        const c3 = try lit(&g, 3);
        const c4 = try lit(&g, 4);
        const c16 = try lit(&g, 16);
        _ = try g.union_(tx, try bin(&g, .add, ty, c1));
        _ = try g.rebuild();
        const addr = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, c16, slot)), try bin(&g, .mul, c4, try bin(&g, .bit_and, ty, c3)));
        const rv = Analysis64.analyzeRingBufferDisjointness(&g, addr, 8, addr, 8, .{
            .slot_dim = slot,
            .num_stages = 2,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{.{ .dim_id = tx, .min = 0, .extent = 4 }}, &.{});
        try t.expect(!rv.disjoint);
    }

    // [V2-B1.6] 2D Interchange & Tiling `union_(i, add(k, 1))`, `k < i` on anti-diagonal A[i][j] = A[i-1][j+1]:
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        const k = try sym(&g, 1);
        const dim_i = try sym(&g, 2);
        const dim_j = try sym(&g, 3);
        const c1 = try lit(&g, 1);
        const c4 = try lit(&g, 4);
        const c128 = try lit(&g, 128);
        _ = try g.union_(dim_i, try bin(&g, .add, k, c1));
        _ = try g.rebuild();
        const ij = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, c128, dim_i)), try bin(&g, .mul, c4, dim_j));
        const im1_jp1 = try bin(&g, .add, try bin(&g, .sub, ij, c128), c4);
        const outer = LoopSpec{ .iter_dim = dim_i, .trip_count = 8 };
        const inner = LoopSpec{ .iter_dim = dim_j, .trip_count = 8 };
        const accs = [_]LoopAccess{
            .{ .addr = ij, .kind = .write, .len = 4 },
            .{ .addr = im1_jp1, .kind = .read, .len = 4 },
        };
        try t.expect(!Analysis64.proveLoopInterchangeLegal(&g, &accs, outer, inner, &.{}).legal);
        try t.expect(!Analysis64.proveLoopTilingLegal(&g, &accs, outer, inner, 4, 4, &.{}).legal);
    }

    // [V2-B1.7] Third-class equational constraint `union_(mul(2, iter), add(k, 1))` (+ precision controls!):
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        const iter = try sym(&g, 1);
        const k = try sym(&g, 2);
        const batch = try sym(&g, 3);
        const c1 = try lit(&g, 1);
        const c2 = try lit(&g, 2);
        const c3 = try lit(&g, 3);
        const c4 = try lit(&g, 4);
        const c8 = try lit(&g, 8);
        _ = try g.union_(try bin(&g, .mul, c2, iter), try bin(&g, .add, k, c1));
        // Also add a pure commutative rewrite `add(base, 4*iter) == add(4*iter, base)` as precision control!
        const term_4i = try bin(&g, .mul, c4, iter);
        const comm_a = try bin(&g, .add, base, term_4i);
        const comm_b = try bin(&g, .add, term_4i, base);
        _ = try g.union_(comm_a, comm_b);
        _ = try g.rebuild();

        const w = try bin(&g, .add, base, try bin(&g, .mul, c4, k));
        const r = try bin(&g, .sub, w, c8);
        const lp = LoopSpec{ .iter_dim = iter, .trip_count = 16 };
        try t.expect(!Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 4, r, .read, 4, .{
            .loop = lp,
            .min_dist = 1,
            .max_dist = 1,
        }, &.{}).independent);

        // Disconnected invariant `base + 4*(batch & 3) + 4*iter` and commutative `base + 4*iter` STILL prove independent!
        const inv_addr = try bin(&g, .add, comm_a, try bin(&g, .mul, c4, try bin(&g, .bit_and, batch, c3)));
        try t.expect(Analysis64.proveLoopCarriedIndependent(&g, inv_addr, .write, 4, inv_addr, .read, 4, .{
            .loop = lp,
            .min_dist = 1,
            .max_dist = 15,
        }, &.{}));
    }

    // [V2-B2] Un-rebuilt dirty graph (`!graph.clean`) MUST fail closed with `is_bottom = true`
    //         across `canonicalize` AND ALL 5 public query entrypoints!
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const dim_i = try sym(&g, 1);
        const dim_j = try sym(&g, 2);
        const dim_x = try sym(&g, 3);
        const c0 = try lit(&g, 0);
        const c4 = try lit(&g, 4);
        const c128 = try lit(&g, 128);
        const a_i = try bin(&g, .mul, c4, dim_i);
        const a_ij = try bin(&g, .add, try bin(&g, .mul, c128, dim_i), try bin(&g, .mul, c4, dim_j));
        const a_x = try bin(&g, .mul, c4, dim_x);
        const z = try bin(&g, .mul, c4, c0);
        _ = try g.union_(dim_x, dim_i);
        _ = try g.union_(a_x, z);
        // Intentionally DO NOT call `g.rebuild()` -> `g.clean == false`!
        try t.expect(!g.clean);

        try t.expect(Analysis64.canonicalize(&g, a_i).isBottom());

        const lp_i = LoopSpec{ .iter_dim = dim_i, .trip_count = 8 };
        const lp_j = LoopSpec{ .iter_dim = dim_j, .trip_count = 8 };

        const v_dep = Analysis64.analyzeLoopCarriedDependence(&g, a_i, .write, 4, a_i, .read, 4, .{
            .loop = lp_i,
            .min_dist = 1,
            .max_dist = 7,
        }, &.{});
        try t.expect(!v_dep.independent and v_dep.is_bottom);

        const v_rb = Analysis64.analyzeRingBufferDisjointness(&g, a_i, 4, a_i, 4, .{
            .slot_dim = dim_i,
            .num_stages = 2,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{}, &.{});
        try t.expect(!v_rb.disjoint and v_rb.is_bottom);

        const v_unr = Analysis64.proveUnrollByULegal(&g, &.{.{ .addr = a_i, .kind = .write, .len = 4 }}, lp_i, 2, &.{});
        try t.expect(!v_unr.legal and v_unr.is_bottom);

        const v_int = Analysis64.proveLoopInterchangeLegal(&g, &.{.{ .addr = a_ij, .kind = .write, .len = 4 }}, lp_i, lp_j, &.{});
        try t.expect(!v_int.legal and v_int.is_bottom);

        const v_til = Analysis64.proveLoopTilingLegal(&g, &.{.{ .addr = a_ij, .kind = .write, .len = 4 }}, lp_i, lp_j, 4, 4, &.{});
        try t.expect(!v_til.legal and v_til.is_bottom);
    }
}

test "G40 v4 audit regressions: [V3-B1] seed-domain narrowing bypass & [V3-B2] zero-bounds E-Class Scalar clamping across all 5 APIs + *Facts" {
    const a = t.allocator;

    // 0. Exhaustive 4-bit soundness oracle for `scalarContainsQuantifiedDomain`:
    //    Whenever it returns `true`, EVERY concrete point `(q_min + k*q_step) mod 16` (`0 <= k < q_count`)
    //    MUST satisfy `s.contains(v)` (0 false positives across IntRange/signed/KnownBits/ModularStride/wrapping!).
    {
        var prng = std.Random.DefaultPrng.init(0x640_0004_9999);
        const rng = prng.random();
        var ok_count: usize = 0;
        var rej_count: usize = 0;
        for (0..8000) |_| {
            const umin: u64 = if (rng.boolean()) 0 else rng.uintLessThan(u64, 16);
            const umax: u64 = if (rng.boolean()) 15 else umin + rng.uintLessThan(u64, 16 - umin);
            const smin: i64 = if (rng.boolean()) -8 else -8 + @as(i64, @intCast(rng.uintLessThan(u8, 16)));
            const smax: i64 = if (rng.boolean()) 7 else smin + @as(i64, @intCast(rng.uintLessThan(u8, @intCast(8 - smin))));
            const zmask: u64 = if (rng.boolean()) 0 else rng.uintLessThan(u64, 16);
            const omask: u64 = if (rng.boolean()) 0 else (rng.uintLessThan(u64, 16) & ~zmask);
            const mod_v: u64 = if (rng.boolean()) 1 else rng.uintLessThan(u64, 5);
            const res_v: u64 = if (mod_v == 0) rng.uintLessThan(u64, 16) else rng.uintLessThan(u64, mod_v);
            const s = (Scalar4{
                .facts = .{
                    .bits = .{ .zeros = zmask | ~@as(u64, 0xf), .ones = omask },
                    .range = .{ .umin = umin, .umax = umax, .smin = smin, .smax = smax },
                    .is_bottom = false,
                },
                .stride = .{ .modulus = mod_v, .residue = res_v },
            }).reduce();

            const q_min: u64 = rng.uintLessThan(u64, 16);
            const q_step: u64 = rng.uintLessThan(u64, 16);
            const q_count: u64 = 1 + rng.uintLessThan(u64, 16);

            const claimed = Dep4.scalarContainsQuantifiedDomain(s, q_min, q_step, q_count);
            if (claimed) {
                ok_count += 1;
                var k: u64 = 0;
                while (k < q_count) : (k += 1) {
                    const pt: u64 = (q_min +% k *% q_step) & 0xf;
                    try t.expect(s.contains(pt));
                }
            } else {
                rej_count += 1;
            }
        }
        try t.expect(ok_count > 100 and rej_count > 1000);
        // Signed-only restriction (`smin = -2, smax = 1` covers `{14, 15, 0, 1}`, full unsigned `[0, 15]`)
        // MUST reject `Q = {0, 1, 2, 3}`!
        const signed_narrow = (Scalar4{
            .facts = .{
                .bits = .{ .zeros = ~@as(u64, 0xf), .ones = 0 },
                .range = .{ .umin = 0, .umax = 15, .smin = -2, .smax = 1 },
                .is_bottom = false,
            },
            .stride = .{},
        }).reduce();
        try t.expect(!Dep4.scalarContainsQuantifiedDomain(signed_narrow, 0, 1, 4));
        // Wrapping odd-modulus trap (`period = 16`, `q_min = 0, q_step = 3, q_count = 7` wraps to `2`, not divisible by 3!).
        const mod3 = (Scalar4{ .stride = .{ .modulus = 3, .residue = 0 } }).reduce();
        try t.expect(Dep4.scalarContainsQuantifiedDomain(mod3, 0, 3, 6)); // {0,3,6,9,12,15} no wrap -> TRUE!
        try t.expect(!Dep4.scalarContainsQuantifiedDomain(mod3, 0, 3, 7)); // wraps to 2 -> FALSE!
    }

    // 1. [V3-B1](1) 1D Loop-Carried & Unroll-by-U: `union_(iter, k)` + `bounds = { k in [0, 2) }` (and direct `iter`)
    //    Concrete RAW collision at `k = 7, k + 1 = 8 < 10`: `w(7) = base + 56 == r(8) = base + 32 + 24`!
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        const iter = try sym(&g, 1);
        const k = try sym(&g, 2);
        _ = try g.union_(iter, k);
        _ = try g.rebuild();

        const w = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 8), iter));
        const r = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), iter)), try lit(&g, 24));
        const lp = LoopSpec{ .iter_dim = iter, .min_iter = 0, .trip_count = 10, .step = 1 };
        const narrow_k = [_]DimBound{.{ .dim_id = k, .min = 0, .extent = 2 }};
        const narrow_i = [_]DimBound{.{ .dim_id = iter, .min = 0, .extent = 2 }};
        const accs = [_]LoopAccess{
            .{ .addr = w, .kind = .write, .len = 4 },
            .{ .addr = r, .kind = .read, .len = 4 },
        };

        const v_k = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 4, r, .read, 4, .{ .loop = lp, .min_dist = 1, .max_dist = 1 }, &narrow_k);
        try t.expect(!v_k.independent and v_k.is_bottom);
        try t.expect(!Analysis64.proveLoopCarriedIndependent(&g, w, .write, 4, r, .read, 4, .{ .loop = lp, .min_dist = 1, .max_dist = 1 }, &narrow_i));

        const u_k = Analysis64.proveUnrollByULegal(&g, &accs, lp, 2, &narrow_k);
        try t.expect(!u_k.legal and u_k.is_bottom);
        const u_i = Analysis64.proveUnrollByULegal(&g, &accs, lp, 2, &narrow_i);
        try t.expect(!u_i.legal and u_i.is_bottom);

        // Standalone `*Facts` APIs MUST also fail closed on narrowed `bounds` OR narrowed `dim_scalars`!
        const d_base = Id.fromIndex(0);
        const d_iter = Id.fromIndex(1);
        const fw = Dep64.fromTermsOffset(&.{ .{ .dim_id = d_base, .stride = 1 }, .{ .dim_id = d_iter, .stride = 8 } }, Scalar64.constant(0), Scalar64.top);
        const fr = Dep64.fromTermsOffset(&.{ .{ .dim_id = d_base, .stride = 1 }, .{ .dim_id = d_iter, .stride = 4 } }, Scalar64.constant(24), Scalar64.top);
        const flp = LoopSpec{ .iter_dim = d_iter, .min_iter = 0, .trip_count = 10, .step = 1 };
        const fv_b = Dep64.analyzeLoopCarriedDependenceFacts(fw, .write, 4, fr, .read, 4, .{ .loop = flp, .min_dist = 1, .max_dist = 1 }, &.{.{ .dim_id = d_iter, .min = 0, .extent = 2 }}, &.{});
        try t.expect(!fv_b.independent and fv_b.is_bottom);
        const sc_even = (Scalar64{ .stride = .{ .modulus = 2, .residue = 0 } }).reduce();
        const fv_s = Dep64.analyzeLoopCarriedDependenceFacts(fw, .write, 4, fr, .read, 4, .{ .loop = flp, .min_dist = 1, .max_dist = 1 }, &.{}, &.{.{ .dim_id = d_iter, .scalar = sc_even }});
        try t.expect(!fv_s.independent and fv_s.is_bottom);
        const f_accs = [_]Dep64.AccessFact{
            .{ .fact = fw, .kind = .write, .len = 4 },
            .{ .fact = fr, .kind = .read, .len = 4 },
        };
        const fu_b = Dep64.proveUnrollByULegalFacts(&f_accs, flp, 2, &.{.{ .dim_id = d_iter, .min = 0, .extent = 2 }}, &.{});
        try t.expect(!fu_b.legal and fu_b.is_bottom);
    }

    // 2. [V3-B1](2) Circular Ring-Buffer: `union_(tx, ty)` + narrow `invariant_bounds` / conflicting duplicate `tile_bounds`!
    //    Concrete collision at `(slot_p = 0, tx_p = 2)` == `(slot_c = 1, tx_c = 0)` (`base + 8`)!
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        const slot = try sym(&g, 1);
        const tx = try sym(&g, 2);
        const ty = try sym(&g, 3);
        _ = try g.union_(tx, ty);
        _ = try g.rebuild();

        const addr = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 8), slot)), try bin(&g, .mul, try lit(&g, 4), tx));
        const spec = RingBufferSpec{ .slot_dim = slot, .num_stages = 2, .min_lag = 1, .max_lag = 1 };

        // Narrow `invariant_bounds` on unioned `ty`:
        const v_inv = Analysis64.analyzeRingBufferDisjointness(&g, addr, 4, addr, 4, spec, &.{.{ .dim_id = tx, .min = 0, .extent = 4 }}, &.{.{ .dim_id = ty, .min = 0, .extent = 1 }});
        try t.expect(!v_inv.disjoint and v_inv.is_bottom);

        // Conflicting duplicate `tile_bounds` on unioned `(tx, ty)`:
        const v_dup = Analysis64.analyzeRingBufferDisjointness(&g, addr, 4, addr, 4, spec, &.{
            .{ .dim_id = tx, .min = 0, .extent = 4 },
            .{ .dim_id = ty, .min = 0, .extent = 1 },
        }, &.{});
        try t.expect(!v_dup.disjoint and v_dup.is_bottom);

        // Narrow `invariant_bounds` directly on `slot`:
        const v_slot = Analysis64.analyzeRingBufferDisjointness(&g, addr, 4, addr, 4, spec, &.{.{ .dim_id = tx, .min = 0, .extent = 4 }}, &.{.{ .dim_id = slot, .min = 0, .extent = 1 }});
        try t.expect(!v_slot.disjoint and v_slot.is_bottom);

        // Standalone `*Facts`: duplicate conflicting `tile_bounds` (both orders!) and narrow `invariant_bounds` / `dim_scalars`:
        const d_base = Id.fromIndex(0);
        const d_slot = Id.fromIndex(1);
        const d_tx = Id.fromIndex(2);
        const faddr = Dep64.fromTermsOffset(&.{ .{ .dim_id = d_base, .stride = 1 }, .{ .dim_id = d_slot, .stride = 8 }, .{ .dim_id = d_tx, .stride = 4 } }, Scalar64.constant(0), Scalar64.top);
        const fspec = RingBufferSpec{ .slot_dim = d_slot, .num_stages = 2, .min_lag = 1, .max_lag = 1 };
        const fv_dup1 = Dep64.analyzeRingBufferDisjointnessFacts(faddr, 4, faddr, 4, fspec, &.{
            .{ .dim_id = d_tx, .min = 0, .extent = 4 },
            .{ .dim_id = d_tx, .min = 0, .extent = 1 },
        }, &.{}, &.{});
        try t.expect(!fv_dup1.disjoint and fv_dup1.is_bottom);
        const fv_dup2 = Dep64.analyzeRingBufferDisjointnessFacts(faddr, 4, faddr, 4, fspec, &.{
            .{ .dim_id = d_tx, .min = 0, .extent = 1 },
            .{ .dim_id = d_tx, .min = 0, .extent = 4 },
        }, &.{}, &.{});
        try t.expect(!fv_dup2.disjoint and fv_dup2.is_bottom);
        const fv_inv = Dep64.analyzeRingBufferDisjointnessFacts(faddr, 4, faddr, 4, fspec, &.{.{ .dim_id = d_tx, .min = 0, .extent = 4 }}, &.{.{ .dim_id = d_tx, .min = 0, .extent = 1 }}, &.{});
        try t.expect(!fv_inv.disjoint and fv_inv.is_bottom);
    }

    // 3. [V3-B1](3) 2D Loop Interchange & 2D Loop Tiling: `union_(dim_i, k)` + `bounds = { k in [0, 2) }`!
    //    Concrete `(<, >)` RAW reversal at `(i1 = 2, j1 = 2) -> (i2 = 3, j2 = 1)`: `w(2, 2) == r(3, 1) == base + 264`!
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        const dim_i = try sym(&g, 1);
        const dim_j = try sym(&g, 2);
        const k = try sym(&g, 3);
        _ = try g.union_(dim_i, k);
        _ = try g.rebuild();

        const w = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), dim_i)), try bin(&g, .mul, try lit(&g, 4), dim_j));
        const r = try bin(&g, .sub, try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 96), dim_i)), try bin(&g, .mul, try lit(&g, 4), dim_j)), try lit(&g, 28));
        const outer = LoopSpec{ .iter_dim = dim_i, .trip_count = 8 };
        const inner = LoopSpec{ .iter_dim = dim_j, .trip_count = 4 };
        const accs = [_]LoopAccess{
            .{ .addr = w, .kind = .write, .len = 4 },
            .{ .addr = r, .kind = .read, .len = 4 },
        };
        const narrow_k = [_]DimBound{.{ .dim_id = k, .min = 0, .extent = 2 }};

        const vi = Analysis64.proveLoopInterchangeLegal(&g, &accs, outer, inner, &narrow_k);
        try t.expect(!vi.legal and vi.is_bottom);
        const vt = Analysis64.proveLoopTilingLegal(&g, &accs, outer, inner, 4, 2, &narrow_k);
        try t.expect(!vt.legal and vt.is_bottom);

        // Standalone `*Facts`:
        const d_base = Id.fromIndex(0);
        const d_i = Id.fromIndex(1);
        const d_j = Id.fromIndex(2);
        const fw = Dep64.fromTermsOffset(&.{ .{ .dim_id = d_base, .stride = 1 }, .{ .dim_id = d_i, .stride = 128 }, .{ .dim_id = d_j, .stride = 4 } }, Scalar64.constant(0), Scalar64.top);
        const fr = Dep64.fromTermsOffset(&.{ .{ .dim_id = d_base, .stride = 1 }, .{ .dim_id = d_i, .stride = 96 }, .{ .dim_id = d_j, .stride = 4 } }, Scalar64.constant(0 -% @as(u64, 28)), Scalar64.top);
        const faccs = [_]Dep64.AccessFact{
            .{ .fact = fw, .kind = .write, .len = 4 },
            .{ .fact = fr, .kind = .read, .len = 4 },
        };
        const fvi = Dep64.proveLoopInterchangeLegalFacts(&faccs, .{ .iter_dim = d_i, .trip_count = 8 }, .{ .iter_dim = d_j, .trip_count = 4 }, &.{.{ .dim_id = d_i, .min = 0, .extent = 2 }}, &.{});
        try t.expect(!fvi.legal and fvi.is_bottom);
        const fvt = Dep64.proveLoopTilingLegalFacts(&faccs, .{ .iter_dim = d_i, .trip_count = 8 }, .{ .iter_dim = d_j, .trip_count = 4 }, 4, 2, &.{.{ .dim_id = d_i, .min = 0, .extent = 2 }}, &.{});
        try t.expect(!fvt.legal and fvt.is_bottom);
    }

    // 4. [V3-B2](1) Zero-bounds (`bounds = &.{}`) E-Class range clamping via `bit_and(raw, 1)` across
    //    Loop-Carried, Unroll, Interchange & Tiling (both unioned AND directly derived seed)!
    for ([_]bool{ false, true }) |direct_derived| {
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        const raw = try sym(&g, 1);
        const dim_j = try sym(&g, 2);
        const bit1 = try bin(&g, .bit_and, raw, try lit(&g, 1));
        const iter = if (direct_derived) bit1 else blk: {
            const it = try sym(&g, 3);
            _ = try g.union_(it, bit1);
            break :blk it;
        };
        _ = try g.rebuild();

        // 1D Loop-Carried & Unroll (`trip_count = 10`, collision at `k = 7 -> k + 1 = 8`):
        const w1 = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 8), iter));
        const r1 = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), iter)), try lit(&g, 24));
        const lp10 = LoopSpec{ .iter_dim = iter, .trip_count = 10 };
        const v_dep = Analysis64.analyzeLoopCarriedDependence(&g, w1, .write, 4, r1, .read, 4, .{ .loop = lp10, .min_dist = 1, .max_dist = 1 }, &.{});
        try t.expect(!v_dep.independent and v_dep.is_bottom);
        const v_unr = Analysis64.proveUnrollByULegal(&g, &.{
            .{ .addr = w1, .kind = .write, .len = 4 },
            .{ .addr = r1, .kind = .read, .len = 4 },
        }, lp10, 2, &.{});
        try t.expect(!v_unr.legal and v_unr.is_bottom);

        // 2D Interchange & Tiling (`outer = 8, inner = 4`, collision at `(2, 2) -> (3, 1)`):
        const w2 = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), iter)), try bin(&g, .mul, try lit(&g, 4), dim_j));
        const r2 = try bin(&g, .sub, try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 96), iter)), try bin(&g, .mul, try lit(&g, 4), dim_j)), try lit(&g, 28));
        const accs2 = [_]LoopAccess{
            .{ .addr = w2, .kind = .write, .len = 4 },
            .{ .addr = r2, .kind = .read, .len = 4 },
        };
        const outer = LoopSpec{ .iter_dim = iter, .trip_count = 8 };
        const inner = LoopSpec{ .iter_dim = dim_j, .trip_count = 4 };
        const vi = Analysis64.proveLoopInterchangeLegal(&g, &accs2, outer, inner, &.{});
        try t.expect(!vi.legal and vi.is_bottom);
        const vt = Analysis64.proveLoopTilingLegal(&g, &accs2, outer, inner, 4, 2, &.{});
        try t.expect(!vt.legal and vt.is_bottom);
    }

    // 5. [V3-B2](2) Zero-bounds (`bounds = &.{}`) ModularStride clamping (`mul(2, raw)`), KnownBits clamping
    //    (`bit_and(raw, ~4)` / `bit_or(raw, 4)`), AND Ring-Buffer `slot`/`tx` zero-bounds clamping!
    {
        // 5a. Loop-carried `union_(iter, mul(2, raw))`: `w = base + iter`, `r = base + 1`, len=1, `trip_count = 8, step = 1`
        //     Concrete RAW collision at `k = 1` (`iter = 1`): `w(1) == r(2) == base + 1`!
        var g1 = Graph64.init(a);
        defer g1.deinit();
        const base1 = try symAligned(&g1, 0, 64);
        const iter1 = try sym(&g1, 1);
        const raw1 = try sym(&g1, 2);
        _ = try g1.union_(iter1, try bin(&g1, .mul, try lit(&g1, 2), raw1));
        _ = try g1.rebuild();
        const w1 = try bin(&g1, .add, base1, iter1);
        const r1 = try bin(&g1, .add, base1, try lit(&g1, 1));
        const v1 = Analysis64.analyzeLoopCarriedDependence(&g1, w1, .write, 1, r1, .read, 1, .{
            .loop = .{ .iter_dim = iter1, .min_iter = 0, .trip_count = 8, .step = 1 },
            .min_dist = 1,
            .max_dist = 7,
        }, &.{});
        try t.expect(!v1.independent and v1.is_bottom);

        // 5b. Ring-buffer `union_(slot, mul(2, raw))`: `prod = base + slot`, `cons = base + 1`, len=1, `S = 3, lag = 1`
        //     Concrete collision at `slot_p = 1, slot_c = 0`: `prod == cons == base + 1`!
        var g2 = Graph64.init(a);
        defer g2.deinit();
        const base2 = try symAligned(&g2, 0, 64);
        const slot2 = try sym(&g2, 1);
        const raw2 = try sym(&g2, 2);
        _ = try g2.union_(slot2, try bin(&g2, .mul, try lit(&g2, 2), raw2));
        _ = try g2.rebuild();
        const p2 = try bin(&g2, .add, base2, slot2);
        const c2 = try bin(&g2, .add, base2, try lit(&g2, 1));
        const v2 = Analysis64.analyzeRingBufferDisjointness(&g2, p2, 1, c2, 1, .{
            .slot_dim = slot2,
            .num_stages = 3,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{}, &.{});
        try t.expect(!v2.disjoint and v2.is_bottom);

        // 5c. Ring-buffer tile dim `union_(tx, bit_and(raw, 1))` AND `union_(tx, mul(2, raw))`, `invariant_bounds = &.{}`:
        for ([_]bool{ false, true }) |use_mul2| {
            var g3 = Graph64.init(a);
            defer g3.deinit();
            const base3 = try symAligned(&g3, 0, 64);
            const slot3 = try sym(&g3, 1);
            const tx3 = try sym(&g3, 2);
            const raw3 = try sym(&g3, 3);
            const clamp = if (use_mul2)
                try bin(&g3, .mul, try lit(&g3, 2), raw3)
            else
                try bin(&g3, .bit_and, raw3, try lit(&g3, 1));
            _ = try g3.union_(tx3, clamp);
            _ = try g3.rebuild();
            const addr3 = try bin(&g3, .add, try bin(&g3, .add, base3, try bin(&g3, .mul, try lit(&g3, 8), slot3)), try bin(&g3, .mul, try lit(&g3, 4), tx3));
            const v3 = Analysis64.analyzeRingBufferDisjointness(&g3, addr3, 4, addr3, 4, .{
                .slot_dim = slot3,
                .num_stages = 2,
                .min_lag = 1,
                .max_lag = 1,
            }, &.{.{ .dim_id = tx3, .min = 0, .extent = 4 }}, &.{});
            try t.expect(!v3.disjoint and v3.is_bottom);
        }

        // 5d. KnownBits-only clamp (`bit_and(raw, ~4)` forces bit 2 == 0 while range is `[0, maxInt - 4]`, stride is `1`):
        var g4 = Graph64.init(a);
        defer g4.deinit();
        const base4 = try symAligned(&g4, 0, 64);
        const iter4 = try sym(&g4, 1);
        const raw4 = try sym(&g4, 2);
        _ = try g4.union_(iter4, try bin(&g4, .bit_and, raw4, try lit(&g4, ~@as(u64, 4))));
        _ = try g4.rebuild();
        const a4 = try bin(&g4, .add, base4, try bin(&g4, .mul, try lit(&g4, 4), iter4));
        const v4 = Analysis64.analyzeLoopCarriedDependence(&g4, a4, .write, 4, a4, .read, 4, .{
            .loop = .{ .iter_dim = iter4, .trip_count = 8 },
            .min_dist = 1,
            .max_dist = 7,
        }, &.{});
        try t.expect(!v4.independent and v4.is_bottom);
    }

    // 6. Indirect / multi-hop zero-bounds E-Class narrowing (even with `raw < k < iter` ID ordering!):
    {
        // 6a. `union_(add(iter, 1), mul(2, raw))` with `raw < iter`: `w = base + (iter + 1)` vs `r = base + 1`, len = 1.
        var g = Graph64.init(a);
        defer g.deinit();
        const raw = try sym(&g, 0);
        const base = try symAligned(&g, 1, 64);
        const iter = try sym(&g, 2);
        const ip1 = try bin(&g, .add, iter, try lit(&g, 1));
        _ = try g.union_(ip1, try bin(&g, .mul, try lit(&g, 2), raw));
        _ = try g.rebuild();
        const w = try bin(&g, .add, base, ip1);
        const r = try bin(&g, .add, base, try lit(&g, 1));
        const v = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 1, r, .read, 1, .{
            .loop = .{ .iter_dim = iter, .trip_count = 8 },
            .min_dist = 1,
            .max_dist = 7,
        }, &.{});
        try t.expect(!v.independent and v.is_bottom);
    }
    {
        // 6b. 2-hop chain (`k < raw < iter`): `union_(k, add(iter, 1))` + `union_(add(k, 1), mul(2, raw))`
        //     `w = base + (k + 1) == base + iter + 2` vs `r = base + 3`, len = 1 (collides at `iter = 1`)!
        var g = Graph64.init(a);
        defer g.deinit();
        const k = try sym(&g, 0);
        const raw = try sym(&g, 1);
        const base = try symAligned(&g, 2, 64);
        const iter = try sym(&g, 3);
        const c1 = try lit(&g, 1);
        _ = try g.union_(k, try bin(&g, .add, iter, c1));
        const kp1 = try bin(&g, .add, k, c1);
        _ = try g.union_(kp1, try bin(&g, .mul, try lit(&g, 2), raw));
        _ = try g.rebuild();
        const w = try bin(&g, .add, base, kp1);
        const r = try bin(&g, .add, base, try lit(&g, 3));
        const v = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 1, r, .read, 1, .{
            .loop = .{ .iter_dim = iter, .trip_count = 8 },
            .min_dist = 1,
            .max_dist = 7,
        }, &.{});
        try t.expect(!v.independent and v.is_bottom);
    }
    {
        // 6c. `union_(sub(iter, k), 0)` + `union_(k, bit_and(raw, 1))` (`bounds = &.{}`):
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        const iter = try sym(&g, 1);
        const raw = try sym(&g, 2);
        const k = try bin(&g, .bit_and, raw, try lit(&g, 1));
        _ = try g.union_(try bin(&g, .sub, iter, k), try lit(&g, 0));
        _ = try g.rebuild();
        const w = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 8), k));
        const r = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), k)), try lit(&g, 24));
        const v = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 4, r, .read, 4, .{
            .loop = .{ .iter_dim = iter, .trip_count = 10 },
            .min_dist = 1,
            .max_dist = 1,
        }, &.{});
        try t.expect(!v.independent and v.is_bottom);
    }

    // 7. Positive precision controls: genuine SUPERSET E-Class `Scalar`s (and `*Facts` superset bounds)
    //    MUST STILL SUCCEED across all 5 APIs!
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        // `iter_sup` has E-Class range `[0, 15]` -> genuine superset of `trip_count = 10, min_iter = 0, step = 1`!
        const iter_sup = try symBounded(&g, 2, 0, 15, 0);
        // `iter_even` has E-Class stride `2*Z` (`align_mod = 2`) AND `[0, 30]` -> genuine superset of `min_iter = 0, step = 2, trip_count = 8`!
        const iter_even = try symBounded(&g, 3, 0, 30, 2);
        // Also test `union_(iter_even_u, mul(2, raw_hi))` when `iter_even_u < raw_hi`:
        const iter_even_u = try sym(&g, 8);
        const raw_hi = try sym(&g, 9);
        _ = try g.union_(iter_even_u, try bin(&g, .mul, try lit(&g, 2), raw_hi));
        // Ring-buffer supersets: `slot_sup in [0, 7]` (superset of `S = 3`), `tx_sup in [0, 15]` (superset of `[0, 4)`).
        const slot_sup = try symBounded(&g, 4, 0, 7, 0);
        const tx_sup = try symBounded(&g, 5, 0, 15, 0);
        // 2D nest supersets: `i_sup in [0, 31]` (`trip = 8`), `j_sup in [0, 15]` (`trip = 4`).
        const i_sup = try symBounded(&g, 6, 0, 31, 0);
        const j_sup = try symBounded(&g, 7, 0, 15, 0);
        _ = try g.rebuild();

        // 7a. Loop-carried & Unroll with superset `[0, 15]` on `trip_count = 10`:
        const addr_sup = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 16), iter_sup));
        const lp_sup = LoopSpec{ .iter_dim = iter_sup, .min_iter = 0, .trip_count = 10, .step = 1 };
        const v_dep_sup = Analysis64.analyzeLoopCarriedDependence(&g, addr_sup, .write, 4, addr_sup, .read, 4, .{ .loop = lp_sup, .min_dist = 1, .max_dist = 9 }, &.{});
        try t.expect(v_dep_sup.independent and !v_dep_sup.is_bottom);
        const v_unr_sup = Analysis64.proveUnrollByULegal(&g, &.{.{ .addr = addr_sup, .kind = .write, .len = 4 }}, lp_sup, 4, &.{});
        try t.expect(v_unr_sup.legal and !v_unr_sup.is_bottom);

        // 7b. Loop-carried with superset `2*Z` on `min_iter = 0, step = 2, trip_count = 8`:
        const addr_even = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 8), iter_even));
        const v_even = Analysis64.analyzeLoopCarriedDependence(&g, addr_even, .write, 4, addr_even, .read, 4, .{
            .loop = .{ .iter_dim = iter_even, .min_iter = 0, .trip_count = 8, .step = 2 },
            .min_dist = 1,
            .max_dist = 7,
        }, &.{});
        try t.expect(v_even.independent and !v_even.is_bottom);
        const addr_even_u = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 8), iter_even_u));
        const v_even_u = Analysis64.analyzeLoopCarriedDependence(&g, addr_even_u, .write, 4, addr_even_u, .read, 4, .{
            .loop = .{ .iter_dim = iter_even_u, .min_iter = 0, .trip_count = 8, .step = 2 },
            .min_dist = 1,
            .max_dist = 7,
        }, &.{});
        try t.expect(v_even_u.independent and !v_even_u.is_bottom);

        // 7c. Ring-buffer with superset `slot_sup in [0, 7]` (`S = 3`) and `tx_sup in [0, 15]` (`tx in [0, 4)`):
        const addr_rb = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 16), slot_sup)), try bin(&g, .mul, try lit(&g, 4), tx_sup));
        const v_rb_sup = Analysis64.analyzeRingBufferDisjointness(&g, addr_rb, 4, addr_rb, 4, .{
            .slot_dim = slot_sup,
            .num_stages = 3,
            .min_lag = 1,
            .max_lag = 2,
        }, &.{.{ .dim_id = tx_sup, .min = 0, .extent = 4 }}, &.{});
        try t.expect(v_rb_sup.disjoint and !v_rb_sup.is_bottom);

        // 7d. 2D Interchange & Tiling with superset `i_sup in [0, 31]`, `j_sup in [0, 15]`:
        const ij = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), i_sup)), try bin(&g, .mul, try lit(&g, 4), j_sup));
        const im1_j = try bin(&g, .sub, ij, try lit(&g, 128));
        const wave_accs = [_]LoopAccess{
            .{ .addr = ij, .kind = .write, .len = 4 },
            .{ .addr = im1_j, .kind = .read, .len = 4 },
        };
        const outer_s = LoopSpec{ .iter_dim = i_sup, .min_iter = 1, .trip_count = 8, .step = 1 };
        const inner_s = LoopSpec{ .iter_dim = j_sup, .min_iter = 1, .trip_count = 4, .step = 1 };
        const vi_s = Analysis64.proveLoopInterchangeLegal(&g, &wave_accs, outer_s, inner_s, &.{});
        try t.expect(vi_s.legal and !vi_s.is_bottom);
        const vt_s = Analysis64.proveLoopTilingLegal(&g, &wave_accs, outer_s, inner_s, 4, 2, &.{});
        try t.expect(vt_s.legal and !vt_s.is_bottom);

        // 7e. Standalone `*Facts` with genuine superset `bounds` and `dim_scalars`:
        const d_base = Id.fromIndex(0);
        const d_iter = Id.fromIndex(1);
        const f_even = Dep64.fromTermsOffset(&.{ .{ .dim_id = d_base, .stride = 1 }, .{ .dim_id = d_iter, .stride = 8 } }, Scalar64.constant(0), Scalar64.top);
        const sc_even = (Scalar64{ .stride = .{ .modulus = 2, .residue = 0 } }).reduce();
        const fv_sup = Dep64.analyzeLoopCarriedDependenceFacts(
            f_even,
            .write,
            4,
            f_even,
            .read,
            4,
            .{ .loop = .{ .iter_dim = d_iter, .min_iter = 0, .trip_count = 8, .step = 2 }, .min_dist = 1, .max_dist = 7 },
            &.{.{ .dim_id = d_iter, .min = 0, .extent = 32 }},
            &.{.{ .dim_id = d_iter, .scalar = sc_even }},
        );
        try t.expect(fv_sup.independent and !fv_sup.is_bottom);
    }
}

test "G40 v5 audit regressions: [V4-B1] multi-seed / seed+base / non-affine equational clamps & [V4-B2] >2048-class all_varying fail-closed across all 5 APIs" {
    const a = t.allocator;

    // 1. [V4-B1](1) Pure-affine 2-seed clamp (`union_(add(i, j), 2*raw + 1)` and `union_(add(slot, tx), 2*raw)`)
    //    with `raw = sym(0)` (`raw.scalar == top`, ZERO nonlinear ops, ZERO extra alias symbol, `bounds = &.{}`)!
    {
        // 1a. 2D Interchange & Tiling `(4, 2)`: `add(i, j) == 2*raw + 1`
        //     Concrete `(<, >)` RAW reversal at `(2, 2) -> (3, 1)`: `w(2, 2) = base + 260 == r(3, 1) = base + 256 + (3 + 1)`!
        var g = Graph64.init(a);
        defer g.deinit();
        const raw = try sym(&g, 0);
        const base = try symAligned(&g, 1, 64);
        const dim_i = try sym(&g, 2);
        const dim_j = try sym(&g, 3);
        const ipj = try bin(&g, .add, dim_i, dim_j);
        const odd = try bin(&g, .add, try bin(&g, .mul, try lit(&g, 2), raw), try lit(&g, 1));
        _ = try g.union_(ipj, odd);
        _ = try g.rebuild();

        const w = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), dim_i)), try bin(&g, .mul, try lit(&g, 2), dim_j));
        const r = try bin(&g, .add, try bin(&g, .add, base, try lit(&g, 256)), ipj);
        const accs = [_]LoopAccess{
            .{ .addr = w, .kind = .write, .len = 1 },
            .{ .addr = r, .kind = .read, .len = 1 },
        };
        const outer = LoopSpec{ .iter_dim = dim_i, .trip_count = 8 };
        const inner = LoopSpec{ .iter_dim = dim_j, .trip_count = 4 };
        const vi = Analysis64.proveLoopInterchangeLegal(&g, &accs, outer, inner, &.{});
        try t.expect(!vi.legal and vi.is_bottom);
        const vt = Analysis64.proveLoopTilingLegal(&g, &accs, outer, inner, 4, 2, &.{});
        try t.expect(!vt.legal and vt.is_bottom);
    }
    {
        // 1b. 2D Interchange & Tiling `(4, 2)` with range clamp `union_(s, add(i, j))` + `union_(s, bit_and(raw, 1))`:
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        const dim_i = try sym(&g, 1);
        const dim_j = try sym(&g, 2);
        const s = try sym(&g, 3);
        const raw = try sym(&g, 4);
        _ = try g.union_(s, try bin(&g, .add, dim_i, dim_j));
        _ = try g.union_(s, try bin(&g, .bit_and, raw, try lit(&g, 1)));
        _ = try g.rebuild();

        const w = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), dim_i)), try bin(&g, .mul, try lit(&g, 4), dim_j));
        const r = try bin(&g, .sub, try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), dim_i)), try bin(&g, .mul, try lit(&g, 4), s)), try lit(&g, 136));
        const accs = [_]LoopAccess{
            .{ .addr = w, .kind = .write, .len = 4 },
            .{ .addr = r, .kind = .read, .len = 4 },
        };
        const outer = LoopSpec{ .iter_dim = dim_i, .trip_count = 8 };
        const inner = LoopSpec{ .iter_dim = dim_j, .trip_count = 4 };
        const vi = Analysis64.proveLoopInterchangeLegal(&g, &accs, outer, inner, &.{});
        try t.expect(!vi.legal and vi.is_bottom);
        const vt = Analysis64.proveLoopTilingLegal(&g, &accs, outer, inner, 4, 2, &.{});
        try t.expect(!vt.legal and vt.is_bottom);
    }
    {
        // 1c. Circular Ring-Buffer: `union_(add(slot, tx), mul(2, raw))`
        //     Concrete collision at `(slot_p = 0, tx_p = 1)` vs `(slot_c = 1, tx_c = 0)`: `prod = base + 1 == cons = base + 1`!
        var g = Graph64.init(a);
        defer g.deinit();
        const raw = try sym(&g, 0);
        const base = try symAligned(&g, 1, 64);
        const slot = try sym(&g, 2);
        const tx = try sym(&g, 3);
        const spt = try bin(&g, .add, slot, tx);
        _ = try g.union_(spt, try bin(&g, .mul, try lit(&g, 2), raw));
        _ = try g.rebuild();

        const prod = try bin(&g, .add, base, spt);
        const cons = try bin(&g, .add, base, try lit(&g, 1));
        const rv = Analysis64.analyzeRingBufferDisjointness(&g, prod, 1, cons, 1, .{
            .slot_dim = slot,
            .num_stages = 2,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{.{ .dim_id = tx, .min = 0, .extent = 4 }}, &.{});
        try t.expect(!rv.disjoint and rv.is_bottom);
    }

    // 2. [V4-B1](2) Pure-affine 1-seed + aligned base / bounded invariant clamp across ALL 5 public APIs!
    {
        // 2a. `r = add(base, iter)` unioned with `2*raw + 1` (`base` 64-aligned, `raw = sym(0)`):
        //     Concrete RAW at `k = 1 -> k + 1 = 2`: `w(1) = base + 2 == r(2) = base + 2`!
        var g = Graph64.init(a);
        defer g.deinit();
        const raw = try sym(&g, 0);
        const base = try symAligned(&g, 1, 64);
        const iter = try sym(&g, 2);
        const r = try bin(&g, .add, base, iter);
        _ = try g.union_(r, try bin(&g, .add, try bin(&g, .mul, try lit(&g, 2), raw), try lit(&g, 1)));
        _ = try g.rebuild();

        const w = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 2), iter));
        const lp = LoopSpec{ .iter_dim = iter, .trip_count = 10 };
        const v_dep = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 1, r, .read, 1, .{
            .loop = lp,
            .min_dist = 1,
            .max_dist = 1,
        }, &.{});
        try t.expect(!v_dep.independent and v_dep.is_bottom);

        const v_unr = Analysis64.proveUnrollByULegal(&g, &.{
            .{ .addr = w, .kind = .write, .len = 1 },
            .{ .addr = r, .kind = .read, .len = 1 },
        }, lp, 2, &.{});
        try t.expect(!v_unr.legal and v_unr.is_bottom);

        const v_rb = Analysis64.analyzeRingBufferDisjointness(&g, w, 1, r, 1, .{
            .slot_dim = iter,
            .num_stages = 3,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{}, &.{});
        try t.expect(!v_rb.disjoint and v_rb.is_bottom);
    }
    {
        // 2b. 2D Interchange & Tiling `(4, 2)`: `union_(r_cls, add(base, dim_i))` + `union_(r_cls, mul(2, raw))`!
        var g = Graph64.init(a);
        defer g.deinit();
        const r_cls = try sym(&g, 0);
        const base = try symAligned(&g, 1, 64);
        const dim_i = try sym(&g, 2);
        const dim_j = try sym(&g, 3);
        const raw = try sym(&g, 4);
        _ = try g.union_(r_cls, try bin(&g, .add, base, dim_i));
        _ = try g.union_(r_cls, try bin(&g, .mul, try lit(&g, 2), raw));
        _ = try g.rebuild();

        const w2 = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), dim_i)), try bin(&g, .mul, try lit(&g, 2), dim_j));
        const r2 = try bin(&g, .add, r_cls, try lit(&g, 257));
        const accs = [_]LoopAccess{
            .{ .addr = w2, .kind = .write, .len = 1 },
            .{ .addr = r2, .kind = .read, .len = 1 },
        };
        const outer = LoopSpec{ .iter_dim = dim_i, .trip_count = 8 };
        const inner = LoopSpec{ .iter_dim = dim_j, .trip_count = 4 };
        const vi = Analysis64.proveLoopInterchangeLegal(&g, &accs, outer, inner, &.{});
        try t.expect(!vi.legal and vi.is_bottom);
        const vt = Analysis64.proveLoopTilingLegal(&g, &accs, outer, inner, 4, 2, &.{});
        try t.expect(!vt.legal and vt.is_bottom);
    }
    {
        // 2c. Bounded invariant `inv = symBounded(1, 0, 1, 0)`: `union_(kk, add(inv, iter))` + `union_(kk, bit_and(raw, 1))`!
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        const inv = try symBounded(&g, 1, 0, 1, 0);
        const iter = try sym(&g, 2);
        const kk = try sym(&g, 3);
        const raw = try sym(&g, 4);
        _ = try g.union_(kk, try bin(&g, .add, inv, iter));
        _ = try g.union_(kk, try bin(&g, .bit_and, raw, try lit(&g, 1)));
        _ = try g.rebuild();

        const w = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), kk));
        const r = try bin(&g, .add, base, try lit(&g, 20));
        const v = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 4, r, .read, 4, .{
            .loop = .{ .iter_dim = iter, .trip_count = 10 },
            .min_dist = 1,
            .max_dist = 9,
        }, &.{});
        try t.expect(!v.independent and v.is_bottom);
    }

    // 3. [V4-B1](3) Non-affine / nonlinear seed clamps (`bit_xor`, `mul(iter, iter)`, `bit_or`, `shl`, `bit_xor(iter, 0) == 0`)
    //    across ALL 5 public APIs!
    {
        // 3a. `bit_xor(iter, 0) == 2*raw + 1` AND `mul(iter, iter) == 2*raw + 1` AND `bit_or(iter, 0) == 2*raw + 1`:
        for ([_]u8{ 0, 1, 2, 3 }) |mode| {
            var g = Graph64.init(a);
            defer g.deinit();
            const raw = try sym(&g, 0);
            const base = try symAligned(&g, 1, 64);
            const iter = try sym(&g, 2);
            const dim_j = try sym(&g, 3);
            const c0 = try lit(&g, 0);
            const c1 = try lit(&g, 1);
            const c2 = try lit(&g, 2);
            const nl = switch (mode) {
                0 => try bin(&g, .bit_xor, iter, c0),
                1 => try bin(&g, .mul, iter, iter),
                2 => try bin(&g, .bit_or, iter, c0),
                else => try bin(&g, .bit_xor, iter, c0),
            };
            const rhs = if (mode == 3) c0 else try bin(&g, .add, try bin(&g, .mul, c2, raw), c1);
            _ = try g.union_(nl, rhs);
            _ = try g.rebuild();

            const w_stride: u64 = if (mode == 1) 4 else 2;
            const w = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, w_stride), iter));
            const r = try bin(&g, .add, base, nl);
            const lp = LoopSpec{ .iter_dim = iter, .trip_count = 10 };

            const v_dep = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 1, r, .read, 1, .{
                .loop = lp,
                .min_dist = 1,
                .max_dist = 1,
            }, &.{});
            try t.expect(!v_dep.independent and v_dep.is_bottom);

            const v_unr = Analysis64.proveUnrollByULegal(&g, &.{
                .{ .addr = w, .kind = .write, .len = 1 },
                .{ .addr = r, .kind = .read, .len = 1 },
            }, lp, 2, &.{});
            try t.expect(!v_unr.legal and v_unr.is_bottom);

            const v_rb = Analysis64.analyzeRingBufferDisjointness(&g, w, 1, r, 1, .{
                .slot_dim = iter,
                .num_stages = 3,
                .min_lag = 1,
                .max_lag = 1,
            }, &.{}, &.{});
            try t.expect(!v_rb.disjoint and v_rb.is_bottom);

            const w2 = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), iter)), try bin(&g, .mul, c2, dim_j));
            const r2 = try bin(&g, .add, try bin(&g, .add, base, try lit(&g, 257)), nl);
            const accs2 = [_]LoopAccess{
                .{ .addr = w2, .kind = .write, .len = 1 },
                .{ .addr = r2, .kind = .read, .len = 1 },
            };
            const outer = LoopSpec{ .iter_dim = iter, .trip_count = 8 };
            const inner = LoopSpec{ .iter_dim = dim_j, .trip_count = 4 };
            const vi = Analysis64.proveLoopInterchangeLegal(&g, &accs2, outer, inner, &.{});
            try t.expect(!vi.legal and vi.is_bottom);
            const vt = Analysis64.proveLoopTilingLegal(&g, &accs2, outer, inner, 4, 2, &.{});
            try t.expect(!vt.legal and vt.is_bottom);
        }
    }

    // 4. [V4-B2] `>2048`-class E-Graph `all_varying` scale cap MUST fail closed (`is_bottom = true`)
    //    across ALL 5 public APIs when an unsatisfiable union (`k == iter + 1, k == 2 * raw`) is present!
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const k = try sym(&g, 0);
        const iter = try sym(&g, 1);
        const raw = try sym(&g, 2);
        const dim_j = try sym(&g, 3);
        _ = try g.union_(k, try bin(&g, .add, iter, try lit(&g, 1)));
        _ = try g.union_(k, try bin(&g, .mul, try lit(&g, 2), raw));
        var d: u64 = 100;
        while (d < 2155) : (d += 1) {
            _ = try sym(&g, d);
        }
        _ = try g.rebuild();
        try t.expect(g.class_ids.items.len > 2048);

        const w1 = try bin(&g, .add, try bin(&g, .mul, try lit(&g, 2), iter), try lit(&g, 1));
        const lp10 = LoopSpec{ .iter_dim = iter, .trip_count = 10 };

        const v_dep = Analysis64.analyzeLoopCarriedDependence(&g, w1, .write, 1, k, .read, 1, .{
            .loop = lp10,
            .min_dist = 1,
            .max_dist = 1,
        }, &.{});
        try t.expect(!v_dep.independent and v_dep.is_bottom);

        const v_unr = Analysis64.proveUnrollByULegal(&g, &.{
            .{ .addr = w1, .kind = .write, .len = 1 },
            .{ .addr = k, .kind = .read, .len = 1 },
        }, lp10, 2, &.{});
        try t.expect(!v_unr.legal and v_unr.is_bottom);

        const v_rb = Analysis64.analyzeRingBufferDisjointness(&g, w1, 1, k, 1, .{
            .slot_dim = iter,
            .num_stages = 3,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{}, &.{});
        try t.expect(!v_rb.disjoint and v_rb.is_bottom);

        const w2 = try bin(&g, .add, try bin(&g, .add, try bin(&g, .mul, try lit(&g, 128), iter), try bin(&g, .mul, try lit(&g, 2), dim_j)), try lit(&g, 1));
        const r2 = try bin(&g, .add, k, try lit(&g, 256));
        const accs2 = [_]LoopAccess{
            .{ .addr = w2, .kind = .write, .len = 1 },
            .{ .addr = r2, .kind = .read, .len = 1 },
        };
        const outer = LoopSpec{ .iter_dim = iter, .trip_count = 8 };
        const inner = LoopSpec{ .iter_dim = dim_j, .trip_count = 4 };
        const vi = Analysis64.proveLoopInterchangeLegal(&g, &accs2, outer, inner, &.{});
        try t.expect(!vi.legal and vi.is_bottom);
        const vt = Analysis64.proveLoopTilingLegal(&g, &accs2, outer, inner, 4, 2, &.{});
        try t.expect(!vt.legal and vt.is_bottom);
    }
}

test "G40 v6 audit regressions: [V5-B1] backward single-node propagation, [V5-B2] shared ext_mul raw symbol, [V5-B3] depth-2/mutual cycles & [V5-B4] duplicate canonical tile_bounds" {
    const a = t.allocator;

    // 1. [V5-B1](1) Non-constant non-affine single-node (`lshr(iter, 1)`, `mul(iter, iter)`, `bit_xor(iter, 1)`)
    //    unioned via `c = add(z, 1) == add(iter, 1)` across ALL 5 public APIs (`bounds = &.{}`)!
    for ([_]u8{ 0, 1, 2 }) |mode| {
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        const iter = try sym(&g, 1);
        const dim_j = try sym(&g, 2);
        const c1 = try lit(&g, 1);
        const c4 = try lit(&g, 4);
        const c128 = try lit(&g, 128);
        const z = switch (mode) {
            0 => try g.add(.{ .tag = .sym, .val = 999 }), // placeholder overwritten below if needed
            1 => try bin(&g, .mul, iter, iter),
            else => try bin(&g, .bit_xor, iter, c1),
        };
        const z_node = if (mode == 0) try bin(&g, .bit_and, iter, try lit(&g, ~@as(u64, 1))) else z;
        const c = try bin(&g, .add, z_node, c1);
        _ = try g.union_(c, try bin(&g, .add, iter, c1));
        _ = try g.rebuild();

        const w = try bin(&g, .add, base, try bin(&g, .mul, c4, iter));
        const r = try bin(&g, .sub, try bin(&g, .add, base, try bin(&g, .mul, c4, c)), c4);
        const lp10 = LoopSpec{ .iter_dim = iter, .trip_count = 10 };

        const v_dep = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 1, r, .read, 1, .{
            .loop = lp10,
            .min_dist = 1,
            .max_dist = 1,
        }, &.{});
        try t.expect(!v_dep.independent and v_dep.is_bottom);

        const v_unr = Analysis64.proveUnrollByULegal(&g, &.{
            .{ .addr = w, .kind = .write, .len = 1 },
            .{ .addr = r, .kind = .read, .len = 1 },
        }, lp10, 2, &.{});
        try t.expect(!v_unr.legal and v_unr.is_bottom);

        const v_rb = Analysis64.analyzeRingBufferDisjointness(&g, w, 1, r, 1, .{
            .slot_dim = iter,
            .num_stages = 4,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{}, &.{});
        try t.expect(!v_rb.disjoint and v_rb.is_bottom);

        const w2 = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, c128, iter)), try bin(&g, .mul, c4, dim_j));
        const r2 = try bin(&g, .add, try bin(&g, .sub, try bin(&g, .add, base, try bin(&g, .mul, c128, c)), try lit(&g, 124)), try bin(&g, .mul, c4, dim_j));
        const accs2 = [_]LoopAccess{
            .{ .addr = w2, .kind = .write, .len = 1 },
            .{ .addr = r2, .kind = .read, .len = 1 },
        };
        const outer = LoopSpec{ .iter_dim = iter, .trip_count = 8 };
        const inner = LoopSpec{ .iter_dim = dim_j, .trip_count = 4 };
        const vi = Analysis64.proveLoopInterchangeLegal(&g, &accs2, outer, inner, &.{});
        try t.expect(!vi.legal and vi.is_bottom);
        const vt = Analysis64.proveLoopTilingLegal(&g, &accs2, outer, inner, 4, 2, &.{});
        try t.expect(!vt.legal and vt.is_bottom);
    }

    // 2. [V5-B1](2) Constant-0 multi-node class path (`d = sub(z, iter) == 0` where `z = mul(iter, iter)` / `bit_xor(iter, 1)`)
    //    across ALL 5 public APIs!
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        const iter = try sym(&g, 1);
        const dim_j = try sym(&g, 2);
        const z = try bin(&g, .mul, iter, iter);
        const d = try bin(&g, .sub, z, iter);
        _ = try g.union_(d, try lit(&g, 0));
        _ = try g.rebuild();
        const md = try bin(&g, .mul, iter, d);

        const w = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), iter));
        const r = try bin(&g, .add, w, try bin(&g, .mul, try lit(&g, 2), md));
        const lp10 = LoopSpec{ .iter_dim = iter, .trip_count = 10 };

        const v_dep = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 1, r, .read, 1, .{
            .loop = lp10,
            .min_dist = 1,
            .max_dist = 1,
        }, &.{});
        try t.expect(!v_dep.independent and v_dep.is_bottom);

        const v_unr = Analysis64.proveUnrollByULegal(&g, &.{
            .{ .addr = w, .kind = .write, .len = 1 },
            .{ .addr = r, .kind = .read, .len = 1 },
        }, lp10, 2, &.{});
        try t.expect(!v_unr.legal and v_unr.is_bottom);

        const v_rb = Analysis64.analyzeRingBufferDisjointness(&g, w, 1, r, 1, .{
            .slot_dim = iter,
            .num_stages = 4,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{}, &.{});
        try t.expect(!v_rb.disjoint and v_rb.is_bottom);

        const w2 = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), iter)), try bin(&g, .mul, try lit(&g, 4), dim_j));
        const r2 = try bin(&g, .add, w2, try bin(&g, .mul, try lit(&g, 62), md));
        const accs2 = [_]LoopAccess{
            .{ .addr = w2, .kind = .write, .len = 1 },
            .{ .addr = r2, .kind = .read, .len = 1 },
        };
        const outer = LoopSpec{ .iter_dim = iter, .trip_count = 8 };
        const inner = LoopSpec{ .iter_dim = dim_j, .trip_count = 4 };
        const vi = Analysis64.proveLoopInterchangeLegal(&g, &accs2, outer, inner, &.{});
        try t.expect(!vi.legal and vi.is_bottom);
        const vt = Analysis64.proveLoopTilingLegal(&g, &accs2, outer, inner, 4, 2, &.{});
        try t.expect(!vt.legal and vt.is_bottom);
    }

    // 3. [V5-B1](3) 100% Pure-Affine, ZERO-nonlinear-ops single-node backward propagation
    //    (`ij = add(dim_i, dim_j)`, `z = add(s_al, ij)`, `c = add(z, 1) == add(dim_i, 1)`)!
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const s_al = try symAligned(&g, 0, 64);
        const dim_i = try sym(&g, 1);
        const dim_j = try sym(&g, 2);
        const base2 = try symAligned(&g, 3, 64);
        const c1 = try lit(&g, 1);
        const c4 = try lit(&g, 4);
        const c16 = try lit(&g, 16);
        const c128 = try lit(&g, 128);
        const ij = try bin(&g, .add, dim_i, dim_j);
        const z = try bin(&g, .add, s_al, ij);
        const c = try bin(&g, .add, z, c1);
        _ = try g.union_(c, try bin(&g, .add, dim_i, c1));
        _ = try g.rebuild();

        const c_m1 = try bin(&g, .sub, c, c1);
        const w2 = try bin(&g, .add, try bin(&g, .add, base2, try bin(&g, .mul, c128, c_m1)), try bin(&g, .mul, c4, dim_j));
        const r2 = try bin(&g, .add, try bin(&g, .add, try bin(&g, .add, base2, try bin(&g, .mul, c128, dim_i)), try bin(&g, .mul, c4, dim_j)), c4);
        const accs2 = [_]LoopAccess{
            .{ .addr = w2, .kind = .write, .len = 1 },
            .{ .addr = r2, .kind = .read, .len = 1 },
        };
        const outer = LoopSpec{ .iter_dim = dim_i, .trip_count = 8 };
        const inner = LoopSpec{ .iter_dim = dim_j, .trip_count = 4 };
        const vi = Analysis64.proveLoopInterchangeLegal(&g, &accs2, outer, inner, &.{});
        try t.expect(!vi.legal and vi.is_bottom);
        const vt = Analysis64.proveLoopTilingLegal(&g, &accs2, outer, inner, 4, 2, &.{});
        try t.expect(!vt.legal and vt.is_bottom);

        const prod = try bin(&g, .add, try bin(&g, .add, base2, try bin(&g, .mul, c16, c_m1)), try bin(&g, .mul, c4, dim_j));
        const cons = try bin(&g, .add, try bin(&g, .add, base2, try bin(&g, .mul, c16, dim_i)), try bin(&g, .mul, c4, dim_j));
        const rv = Analysis64.analyzeRingBufferDisjointness(&g, prod, 1, cons, 1, .{
            .slot_dim = dim_i,
            .num_stages = 2,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{.{ .dim_id = dim_j, .min = 0, .extent = 4 }}, &.{});
        try t.expect(!rv.disjoint and rv.is_bottom);
    }

    // 4. [V5-B2] Shared external symbol `raw` across multiple `ext_mul_nodes` classes
    //    (`c1 = 2*iter == 2*raw`, `c2 = 4*iter + 4 == 4*raw`, both `.mul` and `.shl`, plus 2D diagonal `2*i == 2*raw, 4*j == 4*raw`)!
    for ([_]bool{ false, true }) |use_shl| {
        var g = Graph64.init(a);
        defer g.deinit();
        const raw = try sym(&g, 0);
        const base = try symAligned(&g, 1, 64);
        const iter = try sym(&g, 2);
        const dim_j = try sym(&g, 3);
        const c1 = try bin(&g, .mul, try lit(&g, 2), iter);
        const rhs1 = if (use_shl) try bin(&g, .shl, raw, try lit(&g, 1)) else try bin(&g, .mul, try lit(&g, 2), raw);
        _ = try g.union_(c1, rhs1);
        const c2 = try bin(&g, .add, try bin(&g, .mul, try lit(&g, 4), iter), try lit(&g, 4));
        const rhs2 = if (use_shl) try bin(&g, .shl, raw, try lit(&g, 2)) else try bin(&g, .mul, try lit(&g, 4), raw);
        _ = try g.union_(c2, rhs2);
        _ = try g.rebuild();

        const b_c2 = try bin(&g, .add, base, c2);
        const b_2c1 = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 2), c1));
        const d = try bin(&g, .sub, b_c2, b_2c1);

        const w = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), iter));
        const r = try bin(&g, .sub, w, d);
        const lp10 = LoopSpec{ .iter_dim = iter, .trip_count = 10 };

        const v_dep = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 1, r, .read, 1, .{
            .loop = lp10,
            .min_dist = 1,
            .max_dist = 1,
        }, &.{});
        try t.expect(!v_dep.independent and v_dep.is_bottom);

        const v_unr = Analysis64.proveUnrollByULegal(&g, &.{
            .{ .addr = w, .kind = .write, .len = 1 },
            .{ .addr = r, .kind = .read, .len = 1 },
        }, lp10, 2, &.{});
        try t.expect(!v_unr.legal and v_unr.is_bottom);

        const v_rb = Analysis64.analyzeRingBufferDisjointness(&g, w, 1, r, 1, .{
            .slot_dim = iter,
            .num_stages = 4,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{}, &.{});
        try t.expect(!v_rb.disjoint and v_rb.is_bottom);

        const w2 = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), iter)), try bin(&g, .mul, try lit(&g, 4), dim_j));
        const r2 = try bin(&g, .sub, w2, try bin(&g, .mul, try lit(&g, 31), d));
        const accs2 = [_]LoopAccess{
            .{ .addr = w2, .kind = .write, .len = 1 },
            .{ .addr = r2, .kind = .read, .len = 1 },
        };
        const outer = LoopSpec{ .iter_dim = iter, .trip_count = 8 };
        const inner = LoopSpec{ .iter_dim = dim_j, .trip_count = 4 };
        const vi = Analysis64.proveLoopInterchangeLegal(&g, &accs2, outer, inner, &.{});
        try t.expect(!vi.legal and vi.is_bottom);
        const vt = Analysis64.proveLoopTilingLegal(&g, &accs2, outer, inner, 4, 2, &.{});
        try t.expect(!vt.legal and vt.is_bottom);
    }
    {
        // Diagonal-satisfiable 2D/Ring-buffer variant (`2*slot == 2*raw` and `4*tx == 4*raw`):
        var g = Graph64.init(a);
        defer g.deinit();
        const raw = try sym(&g, 0);
        const base = try symAligned(&g, 1, 64);
        const slot = try sym(&g, 2);
        const tx = try sym(&g, 3);
        const c1 = try bin(&g, .mul, try lit(&g, 2), slot);
        _ = try g.union_(c1, try bin(&g, .mul, try lit(&g, 2), raw));
        const c2 = try bin(&g, .mul, try lit(&g, 4), tx);
        _ = try g.union_(c2, try bin(&g, .mul, try lit(&g, 4), raw));
        _ = try g.rebuild();

        const d = try bin(&g, .sub, try bin(&g, .add, base, c2), try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 2), c1)));
        const cons = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), slot));
        const prod = try bin(&g, .add, cons, d);
        const rv = Analysis64.analyzeRingBufferDisjointness(&g, prod, 1, cons, 1, .{
            .slot_dim = slot,
            .num_stages = 4,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{.{ .dim_id = tx, .min = 0, .extent = 4 }}, &.{});
        try t.expect(!rv.disjoint and rv.is_bottom);
    }

    // 5. [V5-B3] Depth-2 cycle (`k == (k + iter) & 1`), mutual 2-class cycle (`k1 == (k2 & 1), k2 == k1 + iter`),
    //    AND `symAligned` alias attack (`union_(symAligned, expr)`) across ALL 5 public APIs!
    {
        // 5a. Depth-2 cycle `k == (k + iter) & 1`:
        var g = Graph64.init(a);
        defer g.deinit();
        const k = try sym(&g, 0);
        const base = try symAligned(&g, 1, 64);
        const iter = try sym(&g, 2);
        const dim_j = try sym(&g, 3);
        const m = try bin(&g, .add, k, iter);
        const e = try bin(&g, .bit_and, m, try lit(&g, 1));
        _ = try g.union_(k, e);
        _ = try g.rebuild();

        const w = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 64), iter)), try lit(&g, 8));
        const r = try bin(&g, .sub, try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 64), iter)), try bin(&g, .mul, try lit(&g, 4), k)), try lit(&g, 64));
        const lp10 = LoopSpec{ .iter_dim = iter, .trip_count = 10 };

        const v_dep = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 1, r, .read, 1, .{
            .loop = lp10,
            .min_dist = 1,
            .max_dist = 1,
        }, &.{});
        try t.expect(!v_dep.independent and v_dep.is_bottom);

        const v_unr = Analysis64.proveUnrollByULegal(&g, &.{
            .{ .addr = w, .kind = .write, .len = 1 },
            .{ .addr = r, .kind = .read, .len = 1 },
        }, lp10, 2, &.{});
        try t.expect(!v_unr.legal and v_unr.is_bottom);

        const v_rb = Analysis64.analyzeRingBufferDisjointness(&g, w, 1, r, 1, .{
            .slot_dim = iter,
            .num_stages = 4,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{}, &.{});
        try t.expect(!v_rb.disjoint and v_rb.is_bottom);

        const w2 = try bin(&g, .add, try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 256), iter)), try bin(&g, .mul, try lit(&g, 8), dim_j)), try lit(&g, 8));
        const r2 = try bin(&g, .sub, try bin(&g, .add, try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 256), iter)), try bin(&g, .mul, try lit(&g, 8), dim_j)), try bin(&g, .mul, try lit(&g, 4), k)), try lit(&g, 248));
        const accs2 = [_]LoopAccess{
            .{ .addr = w2, .kind = .write, .len = 1 },
            .{ .addr = r2, .kind = .read, .len = 1 },
        };
        const outer = LoopSpec{ .iter_dim = iter, .trip_count = 8 };
        const inner = LoopSpec{ .iter_dim = dim_j, .trip_count = 4 };
        const vi = Analysis64.proveLoopInterchangeLegal(&g, &accs2, outer, inner, &.{});
        try t.expect(!vi.legal and vi.is_bottom);
        const vt = Analysis64.proveLoopTilingLegal(&g, &accs2, outer, inner, 4, 2, &.{});
        try t.expect(!vt.legal and vt.is_bottom);
    }
    {
        // 5b. Mutual 2-class cycle `k1 == (k2 & 1), k2 == (k1 + iter) & 3` AND `symAligned` alias `union_(k_aligned, iter & 7)`:
        var g = Graph64.init(a);
        defer g.deinit();
        const k1 = try sym(&g, 0);
        const k2 = try sym(&g, 1);
        const base = try symAligned(&g, 2, 64);
        const iter = try sym(&g, 3);
        _ = try g.union_(k1, try bin(&g, .bit_and, k2, try lit(&g, 1)));
        _ = try g.union_(k2, try bin(&g, .bit_and, try bin(&g, .add, k1, iter), try lit(&g, 3)));
        _ = try g.rebuild();
        const addr = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), k1));
        const v_mut = Analysis64.analyzeLoopCarriedDependence(&g, addr, .write, 1, addr, .read, 1, .{
            .loop = .{ .iter_dim = iter, .trip_count = 8 },
            .min_dist = 1,
            .max_dist = 7,
        }, &.{});
        try t.expect(!v_mut.independent and v_mut.is_bottom);

        var g_al = Graph64.init(a);
        defer g_al.deinit();
        const k_al = try symAligned(&g_al, 0, 64);
        const base_al = try symAligned(&g_al, 1, 64);
        const iter_al = try sym(&g_al, 2);
        _ = try g_al.union_(k_al, try bin(&g_al, .bit_and, iter_al, try lit(&g_al, 7)));
        _ = try g_al.rebuild();
        const addr_al = try bin(&g_al, .add, base_al, k_al);
        const v_al = Analysis64.analyzeLoopCarriedDependence(&g_al, addr_al, .write, 1, addr_al, .read, 1, .{
            .loop = .{ .iter_dim = iter_al, .trip_count = 8 },
            .min_dist = 1,
            .max_dist = 7,
        }, &.{});
        try t.expect(!v_al.independent and v_al.is_bottom);
    }

    // 6. [V5-B4] Ring-buffer `tile_bounds` duplicate canonical ID bypass (`union_(tx, ty)` with identical `[0, 4)` bounds)!
    //    Concrete collision at `(slot_p = 0, tx_p = 1, ty_p = 0)` vs `(slot_c = 1, tx_c = 0, ty_c = 0)`: `prod = base + 16 == cons = base + 16`!
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        const slot = try sym(&g, 1);
        const tx = try sym(&g, 2);
        const ty = try sym(&g, 3);
        const diff_xy = try bin(&g, .sub, tx, ty);
        _ = try g.union_(tx, ty);
        _ = try g.rebuild();

        const cons = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 16), slot));
        const prod = try bin(&g, .add, cons, try bin(&g, .mul, try lit(&g, 16), diff_xy));
        const rv = Analysis64.analyzeRingBufferDisjointness(&g, prod, 4, cons, 4, .{
            .slot_dim = slot,
            .num_stages = 2,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{
            .{ .dim_id = tx, .min = 0, .extent = 4 },
            .{ .dim_id = ty, .min = 0, .extent = 4 },
        }, &.{});
        try t.expect(!rv.disjoint and rv.is_bottom);

        // Standalone `*Facts` duplicate `tile_bounds` with identical `[0, 4)` bounds MUST also fail closed!
        const d_base = Id.fromIndex(0);
        const d_slot = Id.fromIndex(1);
        const d_tx = Id.fromIndex(2);
        const faddr = Dep64.fromTermsOffset(&.{ .{ .dim_id = d_base, .stride = 1 }, .{ .dim_id = d_slot, .stride = 16 }, .{ .dim_id = d_tx, .stride = 4 } }, Scalar64.constant(0), Scalar64.top);
        const frv = Dep64.analyzeRingBufferDisjointnessFacts(faddr, 4, faddr, 4, .{
            .slot_dim = d_slot,
            .num_stages = 2,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{
            .{ .dim_id = d_tx, .min = 0, .extent = 4 },
            .{ .dim_id = d_tx, .min = 0, .extent = 4 },
        }, &.{}, &.{});
        try t.expect(!frv.disjoint and frv.is_bottom);
    }
}

test "G40 v7 audit regressions: [V6-B1] global non-t_fwd equational & bottom-class audit, [V6-B2] order-independent evalVerifiedClassPoly" {
    const a = t.allocator;

    // 1. [V6-B1](1) 100% Pure-Affine, ZERO nonlinear ops, ZERO bounds contradiction on loop-invariant symbols
    //    (`2*inv == 2*raw` and `4*inv + 4 == 4*raw`, both `.mul` and `.shl`) across ALL 5 public APIs!
    for ([_]bool{ false, true }) |use_shl| {
        var g = Graph64.init(a);
        defer g.deinit();
        const raw = try sym(&g, 0);
        const inv = try sym(&g, 1);
        const base = try symAligned(&g, 2, 64);
        const iter = try sym(&g, 3);
        const dim_j = try sym(&g, 4);
        const c1 = try bin(&g, .mul, try lit(&g, 2), inv);
        const rhs1 = if (use_shl) try bin(&g, .shl, raw, try lit(&g, 1)) else try bin(&g, .mul, try lit(&g, 2), raw);
        _ = try g.union_(c1, rhs1);
        const c2 = try bin(&g, .add, try bin(&g, .mul, try lit(&g, 4), inv), try lit(&g, 4));
        const rhs2 = if (use_shl) try bin(&g, .shl, raw, try lit(&g, 2)) else try bin(&g, .mul, try lit(&g, 4), raw);
        _ = try g.union_(c2, rhs2);
        _ = try g.rebuild();

        const d = try bin(&g, .sub, try bin(&g, .add, base, c2), try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 2), c1)));
        const w = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), iter));
        const r = try bin(&g, .sub, w, d);
        const lp10 = LoopSpec{ .iter_dim = iter, .trip_count = 10 };

        const v_dep = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 1, r, .read, 1, .{
            .loop = lp10,
            .min_dist = 1,
            .max_dist = 1,
        }, &.{});
        try t.expect(!v_dep.independent and v_dep.is_bottom);

        const v_unr = Analysis64.proveUnrollByULegal(&g, &.{
            .{ .addr = w, .kind = .write, .len = 1 },
            .{ .addr = r, .kind = .read, .len = 1 },
        }, lp10, 2, &.{});
        try t.expect(!v_unr.legal and v_unr.is_bottom);

        const v_rb = Analysis64.analyzeRingBufferDisjointness(&g, w, 1, r, 1, .{
            .slot_dim = iter,
            .num_stages = 4,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{}, &.{});
        try t.expect(!v_rb.disjoint and v_rb.is_bottom);

        const w2 = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), iter)), try bin(&g, .mul, try lit(&g, 4), dim_j));
        const r2 = try bin(&g, .sub, w2, try bin(&g, .mul, try lit(&g, 31), d));
        const accs2 = [_]LoopAccess{
            .{ .addr = w2, .kind = .write, .len = 1 },
            .{ .addr = r2, .kind = .read, .len = 1 },
        };
        const outer = LoopSpec{ .iter_dim = iter, .trip_count = 8 };
        const inner = LoopSpec{ .iter_dim = dim_j, .trip_count = 4 };
        const vi = Analysis64.proveLoopInterchangeLegal(&g, &accs2, outer, inner, &.{});
        try t.expect(!vi.legal and vi.is_bottom);
        const vt = Analysis64.proveLoopTilingLegal(&g, &accs2, outer, inner, 4, 2, &.{});
        try t.expect(!vt.legal and vt.is_bottom);
    }

    // 2. [V6-B1](2) Non-affine zero-bounds contradictions on loop-invariant symbols (`inv == inv ^ 1`,
    //    `sub(inv ^ 1, inv) == 0`, `symAligned(0, 64)` `inv == inv ^ 64`, and cyclic `inv == (inv & 1)`)
    //    across ALL 5 public APIs!
    for ([_]u8{ 0, 1, 2, 3 }) |mode| {
        var g = Graph64.init(a);
        defer g.deinit();
        const inv = if (mode == 2) try symAligned(&g, 0, 64) else try sym(&g, 0);
        const base = try symAligned(&g, 1, 64);
        const iter = try sym(&g, 2);
        const dim_j = try sym(&g, 3);
        const x = switch (mode) {
            2 => try bin(&g, .bit_xor, inv, try lit(&g, 64)),
            3 => try bin(&g, .bit_and, inv, try lit(&g, 1)),
            else => try bin(&g, .bit_xor, inv, try lit(&g, 1)),
        };
        const d = try bin(&g, .sub, x, inv);
        const d_sq = try bin(&g, .mul, d, d);
        if (mode == 1) {
            _ = try g.union_(d, try lit(&g, 0));
        } else {
            _ = try g.union_(x, inv);
        }
        _ = try g.rebuild();

        const w = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), iter));
        const r = try bin(&g, .sub, w, try bin(&g, .mul, try lit(&g, 4), d_sq));
        const lp10 = LoopSpec{ .iter_dim = iter, .trip_count = 10 };

        const v_dep = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 1, r, .read, 1, .{
            .loop = lp10,
            .min_dist = 1,
            .max_dist = 1,
        }, &.{});
        try t.expect(!v_dep.independent and v_dep.is_bottom);

        const v_unr = Analysis64.proveUnrollByULegal(&g, &.{
            .{ .addr = w, .kind = .write, .len = 1 },
            .{ .addr = r, .kind = .read, .len = 1 },
        }, lp10, 2, &.{});
        try t.expect(!v_unr.legal and v_unr.is_bottom);

        const v_rb = Analysis64.analyzeRingBufferDisjointness(&g, w, 1, r, 1, .{
            .slot_dim = iter,
            .num_stages = 4,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{}, &.{});
        try t.expect(!v_rb.disjoint and v_rb.is_bottom);

        const w2 = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), iter)), try bin(&g, .mul, try lit(&g, 4), dim_j));
        const r2 = try bin(&g, .sub, w2, try bin(&g, .mul, try lit(&g, 124), d_sq));
        const accs2 = [_]LoopAccess{
            .{ .addr = w2, .kind = .write, .len = 1 },
            .{ .addr = r2, .kind = .read, .len = 1 },
        };
        const outer = LoopSpec{ .iter_dim = iter, .trip_count = 8 };
        const inner = LoopSpec{ .iter_dim = dim_j, .trip_count = 4 };
        const vi = Analysis64.proveLoopInterchangeLegal(&g, &accs2, outer, inner, &.{});
        try t.expect(!vi.legal and vi.is_bottom);
        const vt = Analysis64.proveLoopTilingLegal(&g, &accs2, outer, inner, 4, 2, &.{});
        try t.expect(!vt.legal and vt.is_bottom);
    }

    // 3. [V6-B1](3) Literal `isBottom()` contradictions anywhere in the E-Graph (`0 == 1` and `inv == inv + 1`)
    //    across ALL 5 public APIs!
    for ([_]bool{ false, true }) |use_sym_cycle| {
        var g = Graph64.init(a);
        defer g.deinit();
        const base = try symAligned(&g, 0, 64);
        const iter = try sym(&g, 1);
        const dim_j = try sym(&g, 2);
        if (use_sym_cycle) {
            const inv = try sym(&g, 3);
            _ = try g.union_(inv, try bin(&g, .add, inv, try lit(&g, 1)));
        } else {
            _ = try g.union_(try lit(&g, 0), try lit(&g, 1));
        }
        _ = try g.rebuild();

        const w = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), iter));
        const lp10 = LoopSpec{ .iter_dim = iter, .trip_count = 10 };

        const v_dep = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 1, w, .read, 1, .{
            .loop = lp10,
            .min_dist = 1,
            .max_dist = 1,
        }, &.{});
        try t.expect(!v_dep.independent and v_dep.is_bottom);

        const v_unr = Analysis64.proveUnrollByULegal(&g, &.{
            .{ .addr = w, .kind = .write, .len = 1 },
            .{ .addr = w, .kind = .read, .len = 1 },
        }, lp10, 2, &.{});
        try t.expect(!v_unr.legal and v_unr.is_bottom);

        const v_rb = Analysis64.analyzeRingBufferDisjointness(&g, w, 1, w, 1, .{
            .slot_dim = iter,
            .num_stages = 4,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{}, &.{});
        try t.expect(!v_rb.disjoint and v_rb.is_bottom);

        const w2 = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), iter)), try bin(&g, .mul, try lit(&g, 4), dim_j));
        const accs2 = [_]LoopAccess{
            .{ .addr = w2, .kind = .write, .len = 1 },
            .{ .addr = w2, .kind = .read, .len = 1 },
        };
        const outer = LoopSpec{ .iter_dim = iter, .trip_count = 8 };
        const inner = LoopSpec{ .iter_dim = dim_j, .trip_count = 4 };
        const vi = Analysis64.proveLoopInterchangeLegal(&g, &accs2, outer, inner, &.{});
        try t.expect(!vi.legal and vi.is_bottom);
        const vt = Analysis64.proveLoopTilingLegal(&g, &accs2, outer, inner, 4, 2, &.{});
        try t.expect(!vt.legal and vt.is_bottom);
    }

    // 4. [V6-B2] Order-independent `evalVerifiedClassPoly` rejection of mixed non-affine + affine E-Nodes
    //    (`{bit_xor(inv, 1), add(inv, 0)}`, `mul(inv, inv)`, `{sym(k), bit_xor(inv, 1), add(inv, 0)}`)
    //    in BOTH insertion/union orders across ALL 5 public APIs + `width = 4`!
    for ([_]u8{ 0, 1, 2, 3 }) |variant| {
        var g = Graph64.init(a);
        defer g.deinit();
        const inv = try sym(&g, 0);
        const base = try symAligned(&g, 1, 64);
        const iter = try sym(&g, 2);
        const dim_j = try sym(&g, 3);
        const tx = try sym(&g, 4);
        const c0 = try lit(&g, 0);
        const c1 = try lit(&g, 1);

        var z_a: Id = undefined;
        var z_b: Id = undefined;
        switch (variant) {
            0 => {
                // `z_bad` (`bit_xor`) inserted BEFORE `z_id` (`add`):
                z_a = try bin(&g, .bit_xor, inv, c1);
                z_b = try bin(&g, .add, inv, c0);
                _ = try g.union_(z_a, z_b);
            },
            1 => {
                // `z_id` (`add`) inserted BEFORE `z_bad` (`bit_xor`):
                z_b = try bin(&g, .add, inv, c0);
                z_a = try bin(&g, .bit_xor, inv, c1);
                _ = try g.union_(z_b, z_a);
            },
            2 => {
                // Nonlinear `mul(inv, inv)` inserted BEFORE `add(inv, 0)`:
                z_a = try bin(&g, .mul, inv, inv);
                z_b = try bin(&g, .add, inv, c0);
                _ = try g.union_(z_a, z_b);
            },
            else => {
                // 3-node class `{sym(k), bit_xor(inv, 1), add(inv, 0)}`:
                const k = try sym(&g, 5);
                z_a = try bin(&g, .bit_xor, inv, c1);
                z_b = try bin(&g, .add, inv, c0);
                _ = try g.union_(k, z_a);
                _ = try g.union_(k, z_b);
            },
        }
        const c_lhs = try bin(&g, .add, z_a, iter);
        const c_rhs = try bin(&g, .add, inv, iter);
        _ = try g.union_(c_lhs, c_rhs);
        _ = try g.rebuild();

        const w = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), c_lhs));
        const r = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), c_rhs));
        const lp10 = LoopSpec{ .iter_dim = iter, .trip_count = 10 };

        const v_dep = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 1, r, .read, 1, .{
            .loop = lp10,
            .min_dist = 1,
            .max_dist = 1,
        }, &.{});
        try t.expect(!v_dep.independent and v_dep.is_bottom);

        const v_unr = Analysis64.proveUnrollByULegal(&g, &.{
            .{ .addr = w, .kind = .write, .len = 1 },
            .{ .addr = r, .kind = .read, .len = 1 },
        }, lp10, 2, &.{});
        try t.expect(!v_unr.legal and v_unr.is_bottom);

        const prod = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 16), c_lhs)), try bin(&g, .mul, try lit(&g, 4), tx));
        const cons = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 16), c_rhs)), try bin(&g, .mul, try lit(&g, 4), tx));
        const v_rb = Analysis64.analyzeRingBufferDisjointness(&g, prod, 4, cons, 4, .{
            .slot_dim = iter,
            .num_stages = 2,
            .min_lag = 1,
            .max_lag = 1,
        }, &.{.{ .dim_id = tx, .min = 0, .extent = 4 }}, &.{});
        try t.expect(!v_rb.disjoint and v_rb.is_bottom);

        const w2 = try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), c_lhs)), try bin(&g, .mul, try lit(&g, 4), dim_j));
        const r2 = try bin(&g, .add, try bin(&g, .add, try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 128), c_rhs)), try bin(&g, .mul, try lit(&g, 4), dim_j)), try lit(&g, 4));
        const accs2 = [_]LoopAccess{
            .{ .addr = w2, .kind = .write, .len = 1 },
            .{ .addr = r2, .kind = .read, .len = 1 },
        };
        const outer = LoopSpec{ .iter_dim = iter, .trip_count = 8 };
        const inner = LoopSpec{ .iter_dim = dim_j, .trip_count = 4 };
        const vi = Analysis64.proveLoopInterchangeLegal(&g, &accs2, outer, inner, &.{});
        try t.expect(!vi.legal and vi.is_bottom);
        const vt = Analysis64.proveLoopTilingLegal(&g, &accs2, outer, inner, 4, 2, &.{});
        try t.expect(!vt.legal and vt.is_bottom);
    }

    // 5. `width = 4` (`LoopDependenceAnalysisWidth(4, ...)`) `[V6-B2]` regression:
    {
        const Adapter4 = struct {
            pub fn op(n: *const Expr) eg.LoopDepOp {
                return Adapter64.op(n);
            }
            pub fn constantValue(n: *const Expr) u64 {
                return n.val & 0xF;
            }
            pub fn inputFacts(_: *const Expr) Scalar4 {
                return Scalar4.top;
            }
        };
        const Analysis4 = eg.LoopDependenceAnalysisWidth(4, Expr, Adapter4);
        const Graph4 = eg.EGraph(Expr, Analysis4);

        var g4 = Graph4.init(a);
        defer g4.deinit();
        const inv = try g4.add(.{ .tag = .sym, .val = 0 });
        const iter = try g4.add(.{ .tag = .sym, .val = 1 });
        const c0 = try g4.add(.{ .tag = .const_, .val = 0 });
        const c1 = try g4.add(.{ .tag = .const_, .val = 1 });
        const c2 = try g4.add(.{ .tag = .const_, .val = 2 });
        const z_bad = try g4.add(.{ .tag = .bit_xor, .kids = .init(&.{ inv, c1 }) });
        const z_id = try g4.add(.{ .tag = .add, .kids = .init(&.{ inv, c0 }) });
        _ = try g4.union_(z_bad, z_id);
        const c_lhs = try g4.add(.{ .tag = .add, .kids = .init(&.{ z_bad, iter }) });
        const c_rhs = try g4.add(.{ .tag = .add, .kids = .init(&.{ inv, iter }) });
        _ = try g4.union_(c_lhs, c_rhs);
        _ = try g4.rebuild();

        const w = try g4.add(.{ .tag = .mul, .kids = .init(&.{ c2, c_lhs }) });
        const r = try g4.add(.{ .tag = .mul, .kids = .init(&.{ c2, c_rhs }) });
        const v4 = Analysis4.analyzeLoopCarriedDependence(&g4, w, .write, 1, r, .read, 1, .{
            .loop = .{ .iter_dim = iter, .trip_count = 4 },
            .min_dist = 1,
            .max_dist = 1,
        }, &.{});
        try t.expect(!v4.independent and v4.is_bottom);
    }

    // 6. Constant-folding seed-coupled alias `union_(inv, bit_and(iter, 0))` with caller `bounds` on `inv`:
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const inv = try sym(&g, 0);
        const base = try symAligned(&g, 1, 64);
        const iter = try sym(&g, 2);
        _ = try g.union_(inv, try bin(&g, .bit_and, iter, try lit(&g, 0)));
        _ = try g.rebuild();
        const w = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), iter));
        const v_dep = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 1, w, .read, 1, .{
            .loop = .{ .iter_dim = iter, .trip_count = 8 },
            .min_dist = 1,
            .max_dist = 7,
        }, &.{.{ .dim_id = inv, .min = 0, .extent = 4 }});
        try t.expect(!v_dep.independent and v_dep.is_bottom);
    }
}

test "G40 v8 audit regressions: [V7-B1] cyclic EGraph.rebuild termination across Modes A, B, C (64-bit & 4-bit)" {
    const a = t.allocator;

    // Mode A (64-bit): constant-class even-stride cycles (`c1 == c1 + 4*x`, `c0 == c0 + 2*x`, `c0 == c0 - (x << 1)`).
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const x = try sym(&g, 0);
        const c1 = try lit(&g, 1);
        const c4 = try lit(&g, 4);
        const m = try bin(&g, .mul, x, c4);
        const a_node = try bin(&g, .add, c1, m);
        _ = try g.union_(c1, a_node);
        _ = try g.rebuild();

        const iter = try sym(&g, 1);
        const base = try symAligned(&g, 2, 64);
        const w = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), iter));
        const v = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 1, w, .read, 1, .{
            .loop = .{ .iter_dim = iter, .trip_count = 8 },
            .min_dist = 1,
            .max_dist = 7,
        }, &.{});
        try t.expect(!v.independent and v.is_bottom);
    }
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const x = try sym(&g, 0);
        const c0 = try lit(&g, 0);
        const c1 = try lit(&g, 1);
        const s_node = try bin(&g, .sub, c0, try bin(&g, .shl, x, c1));
        _ = try g.union_(c0, s_node);
        _ = try g.rebuild();
    }

    // Mode A (4-bit): `LoopDependenceAnalysisWidth(4, ...)` constant-class even-stride cycle.
    {
        const Adapter4 = struct {
            pub fn op(n: *const Expr) eg.LoopDepOp {
                return Adapter64.op(n);
            }
            pub fn constantValue(n: *const Expr) u64 {
                return n.val & 0xF;
            }
            pub fn inputFacts(_: *const Expr) Scalar4 {
                return Scalar4.top;
            }
        };
        const Analysis4 = eg.LoopDependenceAnalysisWidth(4, Expr, Adapter4);
        const Graph4 = eg.EGraph(Expr, Analysis4);

        var g4 = Graph4.init(a);
        defer g4.deinit();
        const x = try g4.add(.{ .tag = .sym, .val = 0 });
        const c1 = try g4.add(.{ .tag = .const_, .val = 1 });
        const c4 = try g4.add(.{ .tag = .const_, .val = 4 });
        const m = try g4.add(.{ .tag = .mul, .kids = .init(&.{ x, c4 }) });
        const a_node = try g4.add(.{ .tag = .add, .kids = .init(&.{ c1, m }) });
        _ = try g4.union_(c1, a_node);
        _ = try g4.rebuild();
    }

    // Mode B (64-bit): purely symbolic non-constant aligned-symbol stride cycle.
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const x = try sym(&g, 0);
        const y = try symAligned(&g, 1, 16);
        const m4 = try bin(&g, .mul, x, try lit(&g, 4));
        const m8 = try bin(&g, .mul, x, try lit(&g, 8));
        _ = try g.union_(y, m4);
        const a_node = try bin(&g, .add, y, m8);
        _ = try g.union_(y, a_node);
        _ = try g.rebuild();

        const iter = try sym(&g, 2);
        const base = try symAligned(&g, 3, 64);
        const w = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), iter));
        const v = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 1, w, .read, 1, .{
            .loop = .{ .iter_dim = iter, .trip_count = 8 },
            .min_dist = 1,
            .max_dist = 7,
        }, &.{});
        try t.expect(!v.independent and v.is_bottom);
    }

    // Mode C (64-bit): bounded interval-refinement & self-root offset-stride cycle (`umax(x, x + 1) == x`).
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const x = try symBounded(&g, 0, 0, @as(u64, 1) << 60, 1);
        const xp1 = try bin(&g, .add, x, try lit(&g, 1));
        const u = try bin(&g, .umax, x, xp1);
        _ = try g.union_(x, u);
        _ = try g.rebuild();

        const iter = try sym(&g, 1);
        const base = try symAligned(&g, 2, 64);
        const w = try bin(&g, .add, base, try bin(&g, .mul, try lit(&g, 4), iter));
        const v = Analysis64.analyzeLoopCarriedDependence(&g, w, .write, 1, w, .read, 1, .{
            .loop = .{ .iter_dim = iter, .trip_count = 8 },
            .min_dist = 1,
            .max_dist = 7,
        }, &.{});
        try t.expect(!v.independent and v.is_bottom);
    }
}
