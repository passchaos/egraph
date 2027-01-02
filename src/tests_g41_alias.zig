const std = @import("std");
const t = std.testing;
const eg = @import("root.zig");

const Id = eg.Id;
const SmallIds = eg.SmallIds;
const Op = eg.AliasAlignOp;
const AddrSpace = eg.AddrSpace;
const RegionSpec = eg.RegionSpec;
const DimBound = eg.TensorDimBound;
const VectorWidenSpec = eg.VectorWidenSpec;
const CpAsyncSpec = eg.CpAsyncSpec;
const Tma2dSpec = eg.Tma2dSpec;
const LoopIterAliasSpec = eg.LoopIterAliasSpec;

const Expr = struct {
    tag: Tag,
    val: u64 = 0,
    align_pow2: u6 = 0,
    umin: u64 = 0,
    umax: u64 = std.math.maxInt(u64),
    has_bounds: bool = false,
    space: AddrSpace = .unknown,
    region_id: u32 = 0,
    region_size: u64 = 0,
    kids: SmallIds(3) = .{},

    const Tag = enum(u8) {
        sym,
        const_,
        add,
        sub,
        neg,
        mul,
        bit_and,
        bit_or,
        bit_xor,
        bit_not,
        shl,
        lshr,
        ashr,
        umin,
        umax,
        smin,
        smax,
        select,
    };

    pub fn children(self: *const @This()) []const Id {
        return self.kids.slice();
    }
    pub fn childrenMut(self: *@This()) []Id {
        return self.kids.sliceMut();
    }
    pub fn eql(a: @This(), b: @This()) bool {
        return a.tag == b.tag and a.val == b.val and a.align_pow2 == b.align_pow2 and
            a.umin == b.umin and a.umax == b.umax and a.has_bounds == b.has_bounds and
            a.space == b.space and a.region_id == b.region_id and a.region_size == b.region_size and
            a.kids.eql(b.kids);
    }
    pub fn hash(self: @This()) u64 {
        var h = std.hash.Wyhash.init(@intFromEnum(self.tag));
        h.update(std.mem.asBytes(&self.val));
        h.update(&.{ self.align_pow2, @intFromBool(self.has_bounds), @intFromEnum(self.space) });
        h.update(std.mem.asBytes(&self.umin));
        h.update(std.mem.asBytes(&self.umax));
        h.update(std.mem.asBytes(&self.region_id));
        h.update(std.mem.asBytes(&self.region_size));
        return h.final() ^ self.kids.fastHash();
    }
    pub fn matches(a: @This(), b: @This()) bool {
        return a.tag == b.tag and a.val == b.val and a.kids.len == b.kids.len;
    }
};

fn makeAdapter(comptime width: u7) type {
    const Scalar = eg.AliasAlign(width).ScalarType;
    const BitsRange = eg.known_bits_analysis.ReducedProduct(width);
    const Stride = eg.relational_affine_analysis.ModularStride(width);
    const m: u64 = BitsRange.mask;
    return struct {
        pub fn op(n: *const Expr) Op {
            return switch (n.tag) {
                .sym => .unknown,
                .const_ => .constant,
                .add => .add,
                .sub => .sub,
                .neg => .neg,
                .mul => .mul,
                .bit_and => .bit_and,
                .bit_or => .bit_or,
                .bit_xor => .bit_xor,
                .bit_not => .bit_not,
                .shl => .shl,
                .lshr => .lshr,
                .ashr => .ashr,
                .umin => .umin,
                .umax => .umax,
                .smin => .smin,
                .smax => .smax,
                .select => .select,
            };
        }
        pub fn constantValue(n: *const Expr) u64 {
            return n.val & m;
        }
        pub fn inputFacts(n: *const Expr) Scalar {
            var sc = Scalar.top;
            if (n.has_bounds) {
                const lo = n.umin & m;
                const hi = n.umax & m;
                const bsc = Scalar{
                    .facts = .{
                        .bits = .{ .zeros = 0, .ones = 0 },
                        .range = .{
                            .umin = lo,
                            .umax = hi,
                            .smin = BitsRange.signed_min,
                            .smax = BitsRange.signed_max,
                        },
                        .is_bottom = false,
                    },
                    .stride = Stride.top,
                };
                sc = sc.meet(bsc);
            }
            return sc;
        }
        pub fn inputRegion(n: *const Expr) RegionSpec {
            return .{
                .addr_space = n.space,
                .region_id = n.region_id,
                .region_size = n.region_size,
                .base_align_pow2 = n.align_pow2,
            };
        }
    };
}

const Analysis64 = eg.AliasAlignAnalysis(Expr, makeAdapter(64));
const Graph64 = eg.EGraph(Expr, Analysis64);
const Analysis4 = eg.AliasAlignAnalysisWidth(4, Expr, makeAdapter(4));
const Graph4 = eg.EGraph(Expr, Analysis4);

fn sym64(g: *Graph64, id_val: u64) !Id {
    return g.add(.{ .tag = .sym, .val = id_val });
}
fn symPtr64(g: *Graph64, id_val: u64, space: AddrSpace, reg_id: u32, reg_sz: u64, align_p2: u6) !Id {
    return g.add(.{
        .tag = .sym,
        .val = id_val,
        .space = space,
        .region_id = reg_id,
        .region_size = reg_sz,
        .align_pow2 = align_p2,
    });
}
fn symBounded64(g: *Graph64, id_val: u64, lo: u64, hi: u64) !Id {
    return g.add(.{ .tag = .sym, .val = id_val, .umin = lo, .umax = hi, .has_bounds = true });
}
fn lit64(g: *Graph64, v: u64) !Id {
    return g.add(.{ .tag = .const_, .val = v });
}
fn bin64(g: *Graph64, tag: Expr.Tag, a: Id, b: Id) !Id {
    return g.add(.{ .tag = tag, .kids = SmallIds(3).init(&.{ a, b }) });
}
fn tri64(g: *Graph64, tag: Expr.Tag, a: Id, b: Id, c: Id) !Id {
    return g.add(.{ .tag = tag, .kids = SmallIds(3).init(&.{ a, b, c }) });
}

test "G41 alias exact 2^k alignment, gcd stride, relative alignment & wrapping-sound pointer arithmetic" {
    const a = t.allocator;
    var g = Graph64.init(a);
    defer g.deinit();

    // Base pointer aligned to 128B (`2^7`), thread/row indices `i, j`.
    const base = try symPtr64(&g, 0, .global, 1, 65536, 7);
    const i = try sym64(&g, 1);
    const j = try sym64(&g, 2);

    // `p1 = base + i * 16 + 32` -> 16B aligned (`2^4`), `.global`!
    const p1 = try bin64(&g, .add, try bin64(&g, .add, base, try bin64(&g, .mul, i, try lit64(&g, 16))), try lit64(&g, 32));
    // `p2 = base + j * 16 + 4` -> 4B aligned (`2^2`), residue `4 (mod 16)`!
    const p2 = try bin64(&g, .add, try bin64(&g, .add, base, try bin64(&g, .mul, j, try lit64(&g, 16))), try lit64(&g, 4));
    // `p3 = (base + i * 3) & ~15` -> align-down preserves `.global` and proves 16B alignment!
    const p3 = try bin64(&g, .bit_and, try bin64(&g, .add, base, try bin64(&g, .mul, i, try lit64(&g, 3))), try lit64(&g, ~@as(u64, 15)));
    // Relative alignment on unknown unaligned base: `(unk + 128*i) - (unk + 128*j) == 0 mod 128`!
    const unk = try sym64(&g, 3);
    const unk1 = try bin64(&g, .add, unk, try bin64(&g, .mul, i, try lit64(&g, 128)));
    const unk2 = try bin64(&g, .add, unk, try bin64(&g, .mul, j, try lit64(&g, 128)));
    _ = try g.rebuild();

    const v1 = Analysis64.analyzeAlignment(&g, p1);
    try t.expect(!v1.is_bottom);
    try t.expectEqual(@as(u7, 4), v1.align_pow2);
    try t.expectEqual(@as(u64, 16), v1.align_bytes);
    try t.expectEqual(AddrSpace.global, v1.addr_space);

    const v2 = Analysis64.analyzeAlignment(&g, p2);
    try t.expectEqual(@as(u7, 2), v2.align_pow2);
    try t.expectEqual(@as(u64, 4), v2.align_bytes);
    try t.expectEqual(@as(u64, 16), v2.stride.modulus);
    try t.expectEqual(@as(u64, 4), v2.stride.residue);

    const v3 = Analysis64.analyzeAlignment(&g, p3);
    try t.expectEqual(@as(u7, 4), v3.align_pow2);
    try t.expectEqual(@as(u64, 16), v3.align_bytes);
    try t.expectEqual(AddrSpace.global, v3.addr_space);

    // Modular interleaved disjointness: `p1 == 0 mod 16` (4B) vs `p2 == 4 mod 16` (4B) NEVER alias!
    try t.expect(Analysis64.proveNoAlias(&g, p1, 4, p2, 4, &.{}));
    // But `p1` (8B: bytes 0..7 mod 16) DOES overlap `p2` (4B: bytes 4..7 mod 16)!
    try t.expect(!Analysis64.proveNoAlias(&g, p1, 8, p2, 4, &.{}));

    // Relative alignment cancels unknown unaligned base `unk`!
    try t.expectEqual(@as(u7, 0), Analysis64.provenAlignPow2(&g, unk1));
    try t.expectEqual(@as(u7, 7), Analysis64.provenRelativeAlignPow2(&g, unk1, unk2, &.{}));
}

test "G41 alias distinct address spaces, in-bounds RegionSpec disjointness, one-past-the-end & wrap-around trap rejection" {
    const a = t.allocator;
    var g = Graph64.init(a);
    defer g.deinit();

    const g_ptr = try symPtr64(&g, 0, .global, 1, 1024, 4);
    const s_ptr = try symPtr64(&g, 1, .shared, 2, 1024, 4);
    const g2_ptr = try symPtr64(&g, 2, .global, 3, 1024, 4); // Distinct global allocation!
    const off_in = try symBounded64(&g, 3, 0, 1000);
    const off_oob = try symBounded64(&g, 4, 0, 2000); // Could exceed region_size = 1024!
    const off_end = try lit64(&g, 1024); // One-past-the-end!

    const p_g1_in = try bin64(&g, .add, g_ptr, off_in);
    const p_g2_in = try bin64(&g, .add, g2_ptr, off_in);
    const p_g1_oob = try bin64(&g, .add, g_ptr, off_oob);
    const p_g1_end = try bin64(&g, .add, g_ptr, off_end);

    // Classic 64-bit wrap-around trap: `base + 128 * x` at `x = 2^57` wraps to `base + 0`!
    const raw_base = try sym64(&g, 5);
    const x_unb = try sym64(&g, 6);
    const wrap_trap = try bin64(&g, .add, raw_base, try bin64(&g, .mul, x_unb, try lit64(&g, 128)));
    // And `raw_base - 16` vs `raw_base` (16B): wraps around cleanly ONLY if circular separation holds!
    const m16 = try bin64(&g, .sub, raw_base, try lit64(&g, 16));
    _ = try g.rebuild();

    // 1. Distinct address space (`.global` vs `.shared`): provably disjoint!
    const vs = Analysis64.analyzeAlias(&g, g_ptr, 16, s_ptr, 16, &.{});
    try t.expect(vs.no_alias and vs.reason == .distinct_addr_space);

    // 2. Distinct in-bounds regions in the SAME `.global` space: provably disjoint for 16B (`1000 + 16 <= 1024`)!
    const vr = Analysis64.analyzeAlias(&g, p_g1_in, 16, p_g2_in, 16, &.{});
    try t.expect(vr.no_alias and vr.reason == .distinct_region);

    // 3. Access length `32B` (`1000 + 32 = 1032 > 1024`) leaves region 1 -> fails closed (`no_alias = false`)!
    try t.expect(!Analysis64.proveNoAlias(&g, p_g1_in, 32, p_g2_in, 16, &.{}));

    // 4. Out-of-bounds offset `0..2000` drops region provenance -> fails closed!
    try t.expect(!Analysis64.proveNoAlias(&g, p_g1_oob, 16, p_g2_in, 16, &.{}));

    // 5. One-past-the-end `g_ptr + 1024` cannot claim region-1 interior disjointness vs `g2_ptr`!
    try t.expect(!Analysis64.proveNoAlias(&g, p_g1_end, 4, p_g2_in, 4, &.{}));

    // 6. Wrap-around trap `raw_base` vs `raw_base + 128 * x` MUST NOT claim no-alias (`x = 0` or `x = 2^57` collides)!
    try t.expect(!Analysis64.proveNoAlias(&g, raw_base, 16, wrap_trap, 16, &.{}));

    // 7. Circularly separated `[raw_base - 16, raw_base)` vs `[raw_base, raw_base + 16)`: provably disjoint mod 2^64!
    try t.expect(Analysis64.proveNoAlias(&g, m16, 16, raw_base, 16, &.{}));
    // But `17B` overlaps by 1 byte!
    try t.expect(!Analysis64.proveNoAlias(&g, m16, 17, raw_base, 16, &.{}));
}

test "G41 alias vector load/store widening legality: ld.global.v4.b32 / st.global.v4.b32 / ld.shared.v4.b32" {
    const a = t.allocator;
    var g = Graph64.init(a);
    defer g.deinit();

    // 16B-aligned global pointer (even with completely unknown upper address bits!).
    const gbase = try symPtr64(&g, 0, .global, 0, 0, 4); // 16B aligned, no region cap!
    const sbase = try symPtr64(&g, 1, .shared, 2, 4096, 4); // 16B aligned SMEM!
    const unaligned_g = try symPtr64(&g, 2, .global, 0, 0, 2); // Only 4B aligned!
    const row = try sym64(&g, 3);
    const lane = try sym64(&g, 4);

    // 1. Element-list widening for `ld.global.v4.b32` (`4 x 4B`, `16B` aligned):
    //    `p = gbase + 16*row`, lanes `p+0, p+4, p+8, p+12`.
    const p0 = try bin64(&g, .add, gbase, try bin64(&g, .mul, row, try lit64(&g, 16)));
    const p1 = try bin64(&g, .add, p0, try lit64(&g, 4));
    const p2 = try bin64(&g, .add, p0, try lit64(&g, 8));
    const p3 = try bin64(&g, .add, p0, try lit64(&g, 12));
    const p3_bad = try bin64(&g, .add, p0, try lit64(&g, 16)); // Gap!

    // Misaligned 4B base (`p_mis = unaligned_g + 16*row`).
    const m0 = try bin64(&g, .add, unaligned_g, try bin64(&g, .mul, row, try lit64(&g, 16)));
    const m1 = try bin64(&g, .add, m0, try lit64(&g, 4));
    const m2 = try bin64(&g, .add, m0, try lit64(&g, 8));
    const m3 = try bin64(&g, .add, m0, try lit64(&g, 12));

    // Lane-parameterized access: `s_vec = sbase + 64*row + 4*lane`.
    const s_vec = try bin64(&g, .add, try bin64(&g, .add, sbase, try bin64(&g, .mul, row, try lit64(&g, 64))), try bin64(&g, .mul, lane, try lit64(&g, 4)));
    // Non-contiguous stride-8 lane access: `s_strided = sbase + 8*lane`.
    const s_strided = try bin64(&g, .add, sbase, try bin64(&g, .mul, lane, try lit64(&g, 8)));
    _ = try g.rebuild();

    // Legal `ld.global.v4.b32` (`16B` alignment automatically proves zero-wrap even with unknown upper bits!).
    const v_ok = Analysis64.proveLoadStoreListWidenLegal(&g, &.{ p0, p1, p2, p3 }, VectorWidenSpec.ptxV4B32(.global), &.{});
    try t.expect(v_ok.legal and !v_ok.is_bottom);
    try t.expectEqual(@as(u64, 16), v_ok.proven_base_align_bytes);
    try t.expectEqual(@as(u64, 16), v_ok.total_vec_bytes);

    // Wrong space (asking for `.shared` on `.global` pointer) -> REJECTED!
    try t.expect(!Analysis64.proveLoadStoreListWidenLegal(&g, &.{ p0, p1, p2, p3 }, VectorWidenSpec.ptxV4B32(.shared), &.{}).legal);

    // Non-contiguous gap `p3_bad = p0 + 16` -> REJECTED!
    try t.expect(!Analysis64.proveLoadStoreListWidenLegal(&g, &.{ p0, p1, p2, p3_bad }, VectorWidenSpec.ptxV4B32(.global), &.{}).legal);

    // Misaligned 4B base (`m0`) -> REJECTED for `16B` `.v4.b32`!
    try t.expect(!Analysis64.proveLoadStoreListWidenLegal(&g, &.{ m0, m1, m2, m3 }, VectorWidenSpec.ptxV4B32(.global), &.{}).legal);

    // Legal `ld.shared.v4.b32` via lane-parameterized query!
    const vl_ok = Analysis64.proveLaneVectorWidenLegal(&g, s_vec, lane, VectorWidenSpec.ptxV4B32(.shared), &.{});
    try t.expect(vl_ok.legal and !vl_ok.is_bottom);
    try t.expectEqual(@as(u64, 16), vl_ok.total_vec_bytes);

    // Non-contiguous stride-8 (`s_strided`) -> REJECTED for 4B-element `.v4.b32`!
    try t.expect(!Analysis64.proveLaneVectorWidenLegal(&g, s_strided, lane, VectorWidenSpec.ptxV4B32(.shared), &.{}).legal);
}

test "G41 alias cp.async.cg (16B) & Blackwell UTMALDG.2D (16B/128B/4096B swizzle) legality proofs & traps" {
    const a = t.allocator;
    var g = Graph64.init(a);
    defer g.deinit();

    const g16 = try symPtr64(&g, 0, .global, 1, 1 << 20, 4); // 16B aligned global, 1 MiB region
    const g8 = try symPtr64(&g, 1, .global, 2, 1 << 20, 3); // 8B aligned global (illegal for cp.async.cg!)
    const s16 = try symPtr64(&g, 2, .shared, 3, 65536, 4); // 16B aligned SMEM
    const s128 = try symPtr64(&g, 3, .shared, 4, 65536, 7); // 128B aligned SMEM (SWIZZLE_128B)
    const s4096 = try symPtr64(&g, 4, .shared, 5, 65536, 12); // 4096B page/swizzle aligned SMEM!
    const row = try sym64(&g, 5);

    // 1. `cp.async.cg.shared.global` (`16B` strict):
    const src_cg = try bin64(&g, .add, g16, try bin64(&g, .mul, row, try lit64(&g, 16)));
    const dst_cg = try bin64(&g, .add, s16, try bin64(&g, .mul, row, try lit64(&g, 16)));

    // 2. `UTMALDG.2D`:
    //    - `g_tile = g16 + row * 256` (row stride 256B % 16 == 0, box_width = 128B, box_rows = 16 -> span 3968B <= 1 MiB!)
    //    - `g_bad_stride = g16 + row * 136` (136 % 16 == 8 != 0 -> ILLEGAL!)
    //    - `g_unb_wrap`: unbounded base without region cap (`umax = 2^64 - 16`, span = 3968B -> COULD WRAP -> ILLEGAL!)
    const g_tile = try bin64(&g, .add, g16, try bin64(&g, .mul, row, try lit64(&g, 256)));
    const g_bad_stride = try bin64(&g, .add, g16, try bin64(&g, .mul, row, try lit64(&g, 136)));
    const g_no_cap = try symPtr64(&g, 6, .global, 0, 0, 4); // 16B aligned, NO upper bound!
    const g_wrap_risk = try bin64(&g, .add, g_no_cap, try bin64(&g, .mul, row, try lit64(&g, 256)));
    _ = try g.rebuild();

    // `cp.async.cg` legal (`16B` global -> `16B` shared).
    const cg_ok = Analysis64.proveCpAsyncCgLegal(&g, dst_cg, src_cg, .{ .kind = .cg, .copy_bytes = 16 }, &.{});
    try t.expect(cg_ok.legal and !cg_ok.is_bottom);
    try t.expectEqual(@as(u64, 16), cg_ok.src_align_bytes);
    try t.expectEqual(@as(u64, 16), cg_ok.dst_align_bytes);

    // `cp.async.cg` rejects 8B transfer size (PTX ISA forbids non-16B `.cg`) and 8B-aligned source!
    try t.expect(!Analysis64.proveCpAsyncCgLegal(&g, dst_cg, src_cg, .{ .kind = .cg, .copy_bytes = 8 }, &.{}).legal);
    try t.expect(!Analysis64.proveCpAsyncCgLegal(&g, dst_cg, g8, .{ .kind = .cg, .copy_bytes = 16 }, &.{}).legal);
    // Swapped src/dst spaces (`.shared` -> `.global`) REJECTED!
    try t.expect(!Analysis64.proveCpAsyncCgLegal(&g, src_cg, dst_cg, .{ .kind = .cg, .copy_bytes = 16 }, &.{}).legal);
    // `cp.async.ca` allows 8B from 8B-aligned `.global` -> `16B`-aligned `.shared`!
    try t.expect(Analysis64.proveCpAsyncCgLegal(&g, dst_cg, g8, .{ .kind = .ca, .copy_bytes = 8 }, &.{}).legal);

    // `UTMALDG.2D` 16B / 128B / 4096B swizzle!
    const tma16 = Analysis64.proveUtmaldg2dLegal(&g, s16, g_tile, Tma2dSpec.utmaldg16B(128, 16, row), &.{});
    try t.expect(tma16.legal and tma16.proven_row_stride_bytes == 256);

    const tma128 = Analysis64.proveUtmaldg2dLegal(&g, s128, g_tile, Tma2dSpec.utmaldg128B(128, 16, row), &.{});
    try t.expect(tma128.legal and tma128.smem_align_bytes == 128);
    // `s16` (only 16B aligned) MUST FAIL `128B` swizzle!
    try t.expect(!Analysis64.proveUtmaldg2dLegal(&g, s16, g_tile, Tma2dSpec.utmaldg128B(128, 16, row), &.{}).legal);

    const tma4096 = Analysis64.proveUtmaldg2dLegal(&g, s4096, g_tile, Tma2dSpec.utmaldg4096B(128, 16, row), &.{});
    try t.expect(tma4096.legal and tma4096.smem_align_bytes == 4096);
    // `s128` (only 128B aligned) MUST FAIL `4096B` swizzle!
    try t.expect(!Analysis64.proveUtmaldg2dLegal(&g, s128, g_tile, Tma2dSpec.utmaldg4096B(128, 16, row), &.{}).legal);

    // Misaligned row stride `136B` (`136 % 16 != 0`) -> REJECTED!
    try t.expect(!Analysis64.proveUtmaldg2dLegal(&g, s128, g_bad_stride, Tma2dSpec.utmaldg128B(128, 16, row), &.{}).legal);

    // Unbounded global base (`g_wrap_risk`: `umax = 2^64 - 16`, span = 3968B > 16B) -> COULD WRAP -> REJECTED!
    try t.expect(!Analysis64.proveUtmaldg2dLegal(&g, s128, g_wrap_risk, Tma2dSpec.utmaldg128B(128, 16, row), &.{}).legal);
}

test "G41 alias cross-iteration loop-carried alias disjointness & vacuous-truth equational audit" {
    const a = t.allocator;
    var g = Graph64.init(a);
    defer g.deinit();

    const base = try symPtr64(&g, 0, .global, 1, 1 << 20, 4);
    const iter = try sym64(&g, 1);

    // Stencil `A[i]` (write 4B) vs `A[i + 2]` (read 4B):
    //   - Across `d = 1`: `addr1(k) = base + 4k`, `addr2(k+1) = base + 4(k+3)` -> disjoint!
    //   - Wait: `addr2(k) = base + 4(k+2)` vs `addr1(k+2) = base + 4(k+2)` -> COLLIDES at `d = 2`!
    const ai = try bin64(&g, .add, base, try bin64(&g, .mul, iter, try lit64(&g, 4)));
    const aip2 = try bin64(&g, .add, ai, try lit64(&g, 8));
    // Distinct region `B[i]` vs `A[i]`: disjoint across ALL `d >= 0`!
    const base_b = try symPtr64(&g, 2, .global, 2, 1 << 20, 4);
    const off_small = try symBounded64(&g, 3, 0, 1024);
    const b_acc = try bin64(&g, .add, base_b, off_small);
    const a_acc = try bin64(&g, .add, base, off_small);
    _ = try g.rebuild();

    // `A[i]` vs `A[i]` across `d in [1..100]` with `trip_count = 1000`: provably non-aliasing!
    const v_self = Analysis64.analyzeLoopIterAlias(&g, ai, 4, ai, 4, .{
        .loop = .{ .iter_dim = iter, .trip_count = 1000, .step = 1 },
        .min_dist = 1,
        .max_dist = 100,
    }, &.{});
    try t.expect(v_self.no_alias and !v_self.is_bottom);

    // `A[i]` at `k` vs `A[i]` at `k + d` with `trip_count = 2^62 + 2` (stride `4`, wraps at `d = 2^62`!): REJECTED!
    const v_wrap = Analysis64.analyzeLoopIterAlias(&g, ai, 4, ai, 4, .{
        .loop = .{ .iter_dim = iter, .trip_count = (@as(u64, 1) << 62) + 2, .step = 1 },
        .min_dist = 1,
        .max_dist = (@as(u64, 1) << 62) + 1,
    }, &.{});
    try t.expect(!v_wrap.no_alias);

    // `A[i+2]` at `k` vs `A[i]` at `k + d`: disjoint for `d = 1`, COLLIDES at `d = 2`!
    try t.expect(Analysis64.proveNoAliasAcrossIterations(&g, aip2, 4, ai, 4, .{
        .loop = .{ .iter_dim = iter, .trip_count = 64, .step = 1 },
        .min_dist = 1,
        .max_dist = 1,
    }, &.{}));
    try t.expect(!Analysis64.proveNoAliasAcrossIterations(&g, aip2, 4, ai, 4, .{
        .loop = .{ .iter_dim = iter, .trip_count = 64, .step = 1 },
        .min_dist = 1,
        .max_dist = 2,
    }, &.{}));

    // Distinct in-bounds regions `A` vs `B`: provably non-aliasing even at `d = 0..63`!
    const v_reg = Analysis64.analyzeLoopIterAlias(&g, a_acc, 4, b_acc, 4, .{
        .loop = .{ .iter_dim = iter, .trip_count = 64, .step = 1 },
        .min_dist = 0,
        .max_dist = 63,
    }, &.{});
    try t.expect(v_reg.no_alias and v_reg.reason == .distinct_region);

    // Equational seed-narrowing trap: `union_(iter, bit_and(iter, 3))` while querying `trip_count = 8` -> FAILS CLOSED!
    const masked = try bin64(&g, .bit_and, iter, try lit64(&g, 3));
    _ = try g.union_(iter, masked);
    _ = try g.rebuild();
    const v_trap = Analysis64.analyzeLoopIterAlias(&g, ai, 4, ai, 4, .{
        .loop = .{ .iter_dim = iter, .trip_count = 8, .step = 1 },
        .min_dist = 1,
        .max_dist = 7,
    }, &.{});
    try t.expect(!v_trap.no_alias and v_trap.is_bottom);
}

test "G41 alias adversarial [V6-B2] cross-component vacuous-truth & non-affine multi-node equation audit" {
    const a = t.allocator;
    // Unsatisfiable non-affine class `z = { bit_xor(inv, 1), add(inv, 0) }` coupled into `c = add(z, iter) == add(inv, iter)`.
    // MUST fail closed across ALL quantified queries (`analyzeLoopIterAlias`, `proveLaneVectorWidenLegal`, `proveUtmaldg2dLegal`)!
    var g = Graph64.init(a);
    defer g.deinit();
    const inv = try sym64(&g, 0);
    const iter = try sym64(&g, 1);
    const base = try symPtr64(&g, 2, .global, 1, 65536, 4);
    const smem = try symPtr64(&g, 3, .shared, 2, 65536, 7);
    const z_bad = try bin64(&g, .bit_xor, inv, try lit64(&g, 1));
    const z_id = try bin64(&g, .add, inv, try lit64(&g, 0));
    _ = try g.union_(z_bad, z_id);
    const c_lhs = try bin64(&g, .add, z_bad, iter);
    const c_rhs = try bin64(&g, .add, inv, iter);
    _ = try g.union_(c_lhs, c_rhs);
    _ = try g.rebuild();

    const w = try bin64(&g, .add, base, try bin64(&g, .mul, try lit64(&g, 4), c_lhs));
    const r = try bin64(&g, .add, base, try bin64(&g, .mul, try lit64(&g, 4), c_rhs));
    const tma_src = try bin64(&g, .add, base, try bin64(&g, .mul, try lit64(&g, 128), iter));
    const lane_src = try bin64(&g, .add, base, try bin64(&g, .mul, try lit64(&g, 4), iter));

    const v_loop = Analysis64.analyzeLoopIterAlias(&g, w, 4, r, 4, .{
        .loop = .{ .iter_dim = iter, .trip_count = 16, .step = 1 },
        .min_dist = 1,
        .max_dist = 4,
    }, &.{});
    try t.expect(!v_loop.no_alias and v_loop.is_bottom);

    const v_lane = Analysis64.proveLaneVectorWidenLegal(&g, lane_src, iter, VectorWidenSpec.ptxV4B32(.global), &.{});
    try t.expect(!v_lane.legal and v_lane.is_bottom);

    const v_tma = Analysis64.proveUtmaldg2dLegal(&g, smem, tma_src, Tma2dSpec.utmaldg128B(128, 16, iter), &.{});
    try t.expect(!v_tma.legal and v_tma.is_bottom);
}

fn eval4Bit(tag: Expr.Tag, val: u64, k0: u4, k1: u4, k2: u4) u4 {
    const s0: i4 = @bitCast(k0);
    const s1: i4 = @bitCast(k1);
    return switch (tag) {
        .sym => unreachable,
        .const_ => @truncate(val),
        .add => k0 +% k1,
        .sub => k0 -% k1,
        .neg => 0 -% k0,
        .mul => k0 *% k1,
        .bit_and => k0 & k1,
        .bit_or => k0 | k1,
        .bit_xor => k0 ^ k1,
        .bit_not => ~k0,
        .shl => if (k1 >= 4) 0 else k0 << @as(u2, @intCast(k1)),
        .lshr => if (k1 >= 4) 0 else k0 >> @as(u2, @intCast(k1)),
        .ashr => if (k1 >= 4) (if (s0 < 0) 0xF else 0) else @bitCast(s0 >> @as(u2, @intCast(k1))),
        .umin => @min(k0, k1),
        .umax => @max(k0, k1),
        .smin => @bitCast(@min(s0, s1)),
        .smax => @bitCast(@max(s0, s1)),
        .select => if (k0 != 0) k1 else k2,
    };
}

fn rangesOverlap4(a: u4, len1: u64, b: u4, len2: u64) bool {
    var m1: u16 = 0;
    for (0..@min(len1, 16)) |i| {
        const pos: u4 = a +% @as(u4, @truncate(i));
        m1 |= (@as(u16, 1) << pos);
    }
    var m2: u16 = 0;
    for (0..@min(len2, 16)) |i| {
        const pos: u4 = b +% @as(u4, @truncate(i));
        m2 |= (@as(u16, 1) << pos);
    }
    return (m1 & m2) != 0;
}

test "G41 alias 3,000-graph 4-bit randomized cyclic E-Graph fuzzer: zero hangs & exact concrete oracle soundness" {
    const a = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x4734_315f_0000_3000);
    const rng = prng.random();

    const bin_tags = [_]Expr.Tag{
        .add,  .sub,  .mul,  .bit_and, .bit_or, .bit_xor,
        .shl,  .lshr, .ashr, .umin,    .umax,   .smin,
        .smax,
    };

    var total_graphs: usize = 0;
    var total_sat_checks: usize = 0;
    var total_align_claims: usize = 0;
    var total_alias_claims: usize = 0;
    var total_widen_claims: usize = 0;
    var total_loop_claims: usize = 0;

    for (0..3000) |_| {
        var g = Graph4.init(a);
        defer g.deinit();

        const NodeRec = struct {
            id: Id,
            tag: Expr.Tag,
            val: u64 = 0,
            sym_idx: u8 = 0,
            k0: u8 = 0,
            k1: u8 = 0,
            k2: u8 = 0,
            align_p2: u6 = 0,
            has_bounds: bool = false,
            umin: u4 = 0,
            umax: u4 = 15,
            reg_id: u32 = 0,
            reg_size: u64 = 0,
            space: AddrSpace = .unknown,
        };

        var recs: [16]NodeRec = undefined;
        var n_recs: usize = 0;

        // Create 2 symbolic inputs (`sym0`, `sym1`) with randomized alignment, bounds, or regions!
        const mode = rng.uintLessThan(u8, 4);
        for (0..2) |si| {
            var align_p2: u6 = 0;
            var has_b = false;
            var lo: u4 = 0;
            var hi: u4 = 15;
            var rid: u32 = 0;
            var rsz: u64 = 0;
            const sp: AddrSpace = .unknown;

            if (mode == 1) {
                align_p2 = rng.uintLessThan(u6, 3); // 0, 1, or 2 (`1B`, `2B`, `4B`)
            } else if (mode == 2) {
                has_b = true;
                lo = rng.uintLessThan(u4, 8);
                hi = lo + @as(u4, @intCast(rng.uintLessThan(u8, @as(u8, 15 - lo) + 1)));
            } else if (mode == 3) {
                rid = @intCast(si + 1);
                rsz = 2 + rng.uintLessThan(u64, 5); // 2..6B regions inside 16B 4-bit address space
                align_p2 = if (rng.uintLessThan(u8, 2) == 0) 1 else 0;
            }

            const id = try g.add(.{
                .tag = .sym,
                .val = si,
                .align_pow2 = align_p2,
                .umin = lo,
                .umax = hi,
                .has_bounds = has_b,
                .space = sp,
                .region_id = rid,
                .region_size = rsz,
            });
            recs[n_recs] = .{
                .id = id,
                .tag = .sym,
                .sym_idx = @intCast(si),
                .align_p2 = align_p2,
                .has_bounds = has_b,
                .umin = lo,
                .umax = hi,
                .reg_id = rid,
                .reg_size = rsz,
                .space = sp,
            };
            n_recs += 1;
        }

        // Add 2 constants (`0..15`, biased toward powers of two & small strides).
        for (0..2) |_| {
            const cv: u4 = switch (rng.uintLessThan(u8, 6)) {
                0 => 0,
                1 => 1,
                2 => 2,
                3 => 4,
                4 => 8,
                else => rng.uintLessThan(u4, 15),
            };
            const id = try g.add(.{ .tag = .const_, .val = cv });
            recs[n_recs] = .{ .id = id, .tag = .const_, .val = cv };
            n_recs += 1;
        }

        // Build 6..10 random expressions.
        const extra = 6 + rng.uintLessThan(usize, 5);
        for (0..extra) |_| {
            const kind = rng.uintLessThan(u8, 12);
            if (kind == 0) {
                const tag: Expr.Tag = if (rng.uintLessThan(u8, 2) == 0) .neg else .bit_not;
                const k0: u8 = @intCast(rng.uintLessThan(usize, n_recs));
                const id = try g.add(.{ .tag = tag, .kids = SmallIds(3).init(&.{recs[k0].id}) });
                recs[n_recs] = .{ .id = id, .tag = tag, .k0 = k0 };
            } else if (kind == 1) {
                const k0: u8 = @intCast(rng.uintLessThan(usize, n_recs));
                const k1: u8 = @intCast(rng.uintLessThan(usize, n_recs));
                const k2: u8 = @intCast(rng.uintLessThan(usize, n_recs));
                const id = try g.add(.{ .tag = .select, .kids = SmallIds(3).init(&.{ recs[k0].id, recs[k1].id, recs[k2].id }) });
                recs[n_recs] = .{ .id = id, .tag = .select, .k0 = k0, .k1 = k1, .k2 = k2 };
            } else {
                const tag = bin_tags[rng.uintLessThan(usize, bin_tags.len)];
                const k0: u8 = @intCast(rng.uintLessThan(usize, n_recs));
                const k1: u8 = @intCast(rng.uintLessThan(usize, n_recs));
                const id = try g.add(.{ .tag = tag, .kids = SmallIds(3).init(&.{ recs[k0].id, recs[k1].id }) });
                recs[n_recs] = .{ .id = id, .tag = tag, .k0 = k0, .k1 = k1 };
            }
            n_recs += 1;
        }

        // Perform 1..4 random (often cyclic!) unions and rebuild!
        const n_unions = 1 + rng.uintLessThan(usize, 4);
        for (0..n_unions) |_| {
            const u = rng.uintLessThan(usize, n_recs);
            const v = rng.uintLessThan(usize, n_recs);
            _ = try g.union_(recs[u].id, recs[v].id);
        }
        _ = try g.rebuild();
        try t.expect(g.clean);
        total_graphs += 1;

        // Precompute canonical class IDs after rebuild.
        var canon: [16]Id = undefined;
        for (0..n_recs) |i| canon[i] = g.find(recs[i].id);

        // Exhaustively evaluate all `16 * 16 = 256` concrete 4-bit valuations!
        var sat_vals: [256][16]u4 = undefined;
        var sat_syms: [256][2]u4 = undefined;
        var n_sat: usize = 0;

        for (0..16) |s0_| {
            const s0: u4 = @intCast(s0_);
            if (recs[0].align_p2 > 0 and (s0 & ((@as(u4, 1) << @as(u2, @intCast(recs[0].align_p2))) - 1)) != 0) continue;
            if (recs[0].has_bounds and (s0 < recs[0].umin or s0 > recs[0].umax)) continue;
            if (recs[0].reg_id != 0 and @as(u64, s0) + recs[0].reg_size > 16) continue;

            for (0..16) |s1_| {
                const s1: u4 = @intCast(s1_);
                if (recs[1].align_p2 > 0 and (s1 & ((@as(u4, 1) << @as(u2, @intCast(recs[1].align_p2))) - 1)) != 0) continue;
                if (recs[1].has_bounds and (s1 < recs[1].umin or s1 > recs[1].umax)) continue;
                if (recs[1].reg_id != 0 and @as(u64, s1) + recs[1].reg_size > 16) continue;
                // Distinct regions must occupy disjoint non-wrapping intervals in 4-bit memory!
                if (recs[0].reg_id != 0 and recs[1].reg_id != 0 and recs[0].reg_id != recs[1].reg_id) {
                    if (rangesOverlap4(s0, recs[0].reg_size, s1, recs[1].reg_size)) continue;
                }

                var vals: [16]u4 = undefined;
                vals[0] = s0;
                vals[1] = s1;
                for (2..n_recs) |i| {
                    vals[i] = eval4Bit(recs[i].tag, recs[i].val, vals[recs[i].k0], vals[recs[i].k1], vals[recs[i].k2]);
                }

                // Check every E-Class equality induced by `union_()`.
                var eq_ok = true;
                outer: for (0..n_recs) |i| {
                    for (i + 1..n_recs) |j| {
                        if (canon[i] == canon[j] and vals[i] != vals[j]) {
                            eq_ok = false;
                            break :outer;
                        }
                    }
                }
                if (!eq_ok) continue;
                sat_vals[n_sat] = vals;
                sat_syms[n_sat] = .{ s0, s1 };
                n_sat += 1;
            }
        }

        if (n_sat == 0) {
            // Contradictory graph: quantified queries MUST NOT return a vacuous `true`!
            const vl = Analysis4.proveLaneVectorWidenLegal(&g, recs[n_recs - 1].id, recs[0].id, .{
                .elem_bytes = 2,
                .vec_lanes = 2,
                .required_align_bytes = 4,
            }, &.{});
            try t.expect(!vl.legal);
            const vloop = Analysis4.analyzeLoopIterAlias(&g, recs[n_recs - 1].id, 2, recs[n_recs - 2].id, 2, .{
                .loop = .{ .iter_dim = recs[0].id, .trip_count = 4, .step = 1 },
                .min_dist = 1,
                .max_dist = 2,
            }, &.{});
            try t.expect(!vloop.no_alias);
            continue;
        }
        total_sat_checks += n_sat;

        // 1. Verify alignment & gcd stride soundness across EVERY node and EVERY satisfying valuation!
        for (0..n_recs) |i| {
            const av = Analysis4.analyzeAlignment(&g, recs[i].id);
            if (av.is_bottom) {
                // Bottom MUST NEVER happen when concrete satisfying valuations exist!
                return error.UnsoundBottom;
            }
            if (av.align_pow2 > 0) total_align_claims += 1;
            for (0..n_sat) |si| {
                const v: u64 = sat_vals[si][i];
                if (av.align_pow2 >= 4) {
                    try t.expectEqual(@as(u64, 0), v);
                } else if (av.align_pow2 > 0) {
                    const am: u64 = @as(u64, 1) << @as(u6, @intCast(av.align_pow2));
                    try t.expectEqual(@as(u64, 0), v % am);
                }
                if (av.stride.modulus == 0) {
                    try t.expectEqual(av.stride.residue, v);
                } else {
                    try t.expectEqual(av.stride.residue, v % av.stride.modulus);
                }
            }
        }

        // 2. Verify pairwise alias disjointness on sampled node pairs & lengths!
        for (0..3) |_| {
            const i = rng.uintLessThan(usize, n_recs);
            const j = rng.uintLessThan(usize, n_recs);
            const l1: u64 = if (rng.uintLessThan(u8, 2) == 0) 2 else 4;
            const l2: u64 = if (rng.uintLessThan(u8, 2) == 0) 2 else 4;
            const al = Analysis4.analyzeAlias(&g, recs[i].id, l1, recs[j].id, l2, &.{});
            try t.expect(!al.is_bottom);
            if (al.no_alias) {
                total_alias_claims += 1;
                for (0..n_sat) |si| {
                    try t.expect(!rangesOverlap4(sat_vals[si][i], l1, sat_vals[si][j], l2));
                }
            }
        }

        // 3. Verify 2-lane vector widening list query `(elem=2B, lanes=2, align=4B)`!
        {
            const i = rng.uintLessThan(usize, n_recs);
            const j = rng.uintLessThan(usize, n_recs);
            const vw = Analysis4.proveLoadStoreListWidenLegal(&g, &.{ recs[i].id, recs[j].id }, .{
                .elem_bytes = 2,
                .vec_lanes = 2,
                .required_align_bytes = 4,
            }, &.{});
            if (vw.legal) {
                total_widen_claims += 1;
                for (0..n_sat) |si| {
                    const v0 = sat_vals[si][i];
                    const v1 = sat_vals[si][j];
                    try t.expectEqual(@as(u4, 0), v0 & 3);
                    try t.expectEqual(v0 +% 2, v1);
                    try t.expect(@as(u64, v0) + 4 <= 16);
                }
            }
        }

        // 4. Verify cross-iteration loop alias query along `sym0` (`trip_count = 4, d in 1..2`)!
        {
            const i = n_recs - 1;
            const j = n_recs - 2;
            const vl = Analysis4.analyzeLoopIterAlias(&g, recs[i].id, 2, recs[j].id, 2, .{
                .loop = .{ .iter_dim = recs[0].id, .trip_count = 4, .step = 1 },
                .min_dist = 1,
                .max_dist = 2,
            }, &.{});
            if (vl.no_alias) {
                total_loop_claims += 1;
                // Check every pair of satisfying valuations sharing the same `s1` with `s0' = s0 + d`!
                for (0..n_sat) |a_idx| {
                    const k0 = sat_syms[a_idx][0];
                    if (k0 >= 4) continue;
                    for (0..n_sat) |b_idx| {
                        if (sat_syms[b_idx][1] != sat_syms[a_idx][1]) continue;
                        const k1 = sat_syms[b_idx][0];
                        if (k1 >= 4 or k1 <= k0) continue;
                        const d = k1 - k0;
                        if (d >= 1 and d <= 2) {
                            try t.expect(!rangesOverlap4(sat_vals[a_idx][i], 2, sat_vals[b_idx][j], 2));
                        }
                    }
                }
            }
        }

        // 5. Verify lane-parameterized widening (`elem=2B, lanes=2, align=4B`), `cp.async.ca` (4B),
        //    and `UTMALDG.2D` (`4B` box, `box_rows=2`) on the same 4-bit cyclic E-Graph!
        {
            const target = n_recs - 1;
            const dst_idx = n_recs - 2;
            const v_lw = Analysis4.proveLaneVectorWidenLegal(&g, recs[target].id, recs[0].id, .{
                .elem_bytes = 2,
                .vec_lanes = 2,
                .required_align_bytes = 4,
            }, &.{});
            if (v_lw.legal) {
                for (0..n_sat) |a_idx| {
                    if (sat_syms[a_idx][0] != 0) continue;
                    const v0 = sat_vals[a_idx][target];
                    try t.expectEqual(@as(u4, 0), v0 & 3);
                    try t.expect(@as(u64, v0) + 4 <= 16);
                    for (0..n_sat) |b_idx| {
                        if (sat_syms[b_idx][1] == sat_syms[a_idx][1] and sat_syms[b_idx][0] == 1) {
                            try t.expectEqual(v0 +% 2, sat_vals[b_idx][target]);
                        }
                    }
                }
            }
            const v_cp = Analysis4.proveCpAsyncCgLegal(&g, recs[dst_idx].id, recs[target].id, .{
                .kind = .ca,
                .copy_bytes = 4,
                .require_typed_spaces = false,
            }, &.{});
            if (v_cp.legal) {
                for (0..n_sat) |si| {
                    const vs = sat_vals[si][target];
                    const vd = sat_vals[si][dst_idx];
                    try t.expectEqual(@as(u4, 0), vs & 3);
                    try t.expectEqual(@as(u4, 0), vd & 3);
                    try t.expect(@as(u64, vs) + 4 <= 16);
                    try t.expect(@as(u64, vd) + 4 <= 16);
                    try t.expect(!rangesOverlap4(vs, 4, vd, 4));
                }
            }
            const v_tma = Analysis4.proveUtmaldg2dLegal(&g, recs[dst_idx].id, recs[target].id, .{
                .swizzle = .none,
                .gmem_align_bytes = 4,
                .gmem_row_stride_align_bytes = 4,
                .smem_align_bytes = 4,
                .box_width_align_bytes = 4,
                .box_width_bytes = 4,
                .box_rows = 2,
                .row_dim = recs[0].id,
                .require_typed_spaces = false,
            }, &.{});
            if (v_tma.legal) {
                const rs = v_tma.proven_row_stride_bytes;
                try t.expect(rs >= 4 and (rs % 4) == 0);
                for (0..n_sat) |a_idx| {
                    if (sat_syms[a_idx][0] != 0) continue;
                    const g0 = sat_vals[a_idx][target];
                    const d0 = sat_vals[a_idx][dst_idx];
                    try t.expectEqual(@as(u4, 0), g0 & 3);
                    try t.expectEqual(@as(u4, 0), d0 & 3);
                    try t.expect(@as(u64, g0) + rs + 4 <= 16);
                    try t.expect(@as(u64, d0) + 8 <= 16);
                }
            }
        }
    }

    try t.expectEqual(@as(usize, 3000), total_graphs);
    try t.expect(total_sat_checks > 10000);
    try t.expect(total_align_claims > 100);
    try t.expect(total_alias_claims > 10);
    _ = .{ total_widen_claims, total_loop_claims };
}

test "G41 alias 1,000-graph 64-bit randomized cyclic E-Graph termination & adversarial Mode A/B/C fuzzer" {
    const a = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x4734_315f_0000_1000);
    const rng = prng.random();

    // First verify explicit adversarial Modes A, B, C (the classic G40 infinite-rebuild killers!).
    // Mode A: constant-class even-stride cycle (`c1 == c1 + 4*x`).
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const x = try sym64(&g, 0);
        const c1 = try lit64(&g, 1);
        const node = try bin64(&g, .add, c1, try bin64(&g, .mul, x, try lit64(&g, 4)));
        _ = try g.union_(c1, node);
        _ = try g.rebuild();
        try t.expect(g.clean);
    }
    // Mode B: purely symbolic aligned-symbol stride cycle (`y == 4*x == y + 8*x`).
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const x = try sym64(&g, 0);
        const y = try symPtr64(&g, 1, .global, 1, 4096, 4);
        const m4 = try bin64(&g, .mul, x, try lit64(&g, 4));
        const m8 = try bin64(&g, .mul, x, try lit64(&g, 8));
        _ = try g.union_(y, m4);
        _ = try g.union_(y, try bin64(&g, .add, y, m8));
        _ = try g.rebuild();
        try t.expect(g.clean);
    }
    // Mode C: bounded interval-refinement & self-root cycle (`umax(x, x + 1) == x`).
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const x = try symBounded64(&g, 0, 0, @as(u64, 1) << 60);
        const xp1 = try bin64(&g, .add, x, try lit64(&g, 1));
        const u = try bin64(&g, .umax, x, xp1);
        _ = try g.union_(x, u);
        _ = try g.rebuild();
        try t.expect(g.clean);
    }
    // Mode D: region offset cyclic feedback (`p == p + 4` on a RegionSpec pointer!).
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const p = try symPtr64(&g, 0, .global, 1, 4096, 4);
        const p4 = try bin64(&g, .add, p, try lit64(&g, 4));
        _ = try g.union_(p, p4);
        _ = try g.rebuild();
        try t.expect(g.clean);
        try t.expect(Analysis64.analyzeAlignment(&g, p).is_bottom);
    }

    // 1,000 randomized 64-bit cyclic E-Graphs!
    const bin_tags = [_]Expr.Tag{
        .add,  .sub,  .mul,  .bit_and, .bit_or, .bit_xor,
        .shl,  .lshr, .ashr, .umin,    .umax,   .smin,
        .smax,
    };
    const consts = [_]u64{ 0, 1, 2, 4, 8, 16, 64, 128, 4096, std.math.maxInt(u64) - 15 };

    for (0..1000) |gi| {
        var g = Graph64.init(a);
        defer g.deinit();
        var ids: [20]Id = undefined;
        var n_ids: usize = 0;

        // 3 base symbols (mixing aligned pointers, regions, bounded ranges, and unconstrained syms).
        ids[n_ids] = try symPtr64(&g, 0, .global, 1, 65536, @intCast(rng.uintLessThan(u6, 8)));
        n_ids += 1;
        ids[n_ids] = try symBounded64(&g, 1, 0, @as(u64, 1) << @as(u6, @intCast(4 + rng.uintLessThan(u6, 40))));
        n_ids += 1;
        ids[n_ids] = try sym64(&g, 2);
        n_ids += 1;

        for (0..3) |_| {
            ids[n_ids] = try lit64(&g, consts[rng.uintLessThan(usize, consts.len)]);
            n_ids += 1;
        }
        const n_expr = 8 + rng.uintLessThan(usize, 6);
        for (0..n_expr) |_| {
            const pick = rng.uintLessThan(u8, 10);
            if (pick == 0) {
                const k0 = ids[rng.uintLessThan(usize, n_ids)];
                const k1 = ids[rng.uintLessThan(usize, n_ids)];
                const k2 = ids[rng.uintLessThan(usize, n_ids)];
                ids[n_ids] = try tri64(&g, .select, k0, k1, k2);
            } else {
                const tag = bin_tags[rng.uintLessThan(usize, bin_tags.len)];
                const k0 = ids[rng.uintLessThan(usize, n_ids)];
                const k1 = ids[rng.uintLessThan(usize, n_ids)];
                ids[n_ids] = try bin64(&g, tag, k0, k1);
            }
            n_ids += 1;
        }

        const n_unions = 2 + rng.uintLessThan(usize, 5);
        for (0..n_unions) |_| {
            const u = rng.uintLessThan(usize, n_ids);
            const v = rng.uintLessThan(usize, n_ids);
            _ = try g.union_(ids[u], ids[v]);
        }
        _ = try g.rebuild();
        try t.expect(g.clean);

        // Exercise every query on the rebuilt cyclic graph (must terminate & never panic!).
        _ = Analysis64.analyzeAlignment(&g, ids[n_ids - 1]);
        _ = Analysis64.analyzeAlias(&g, ids[n_ids - 1], 16, ids[n_ids - 2], 16, &.{});
        _ = Analysis64.proveCpAsyncCgLegal(&g, ids[n_ids - 1], ids[0], .{ .kind = .cg, .copy_bytes = 16 }, &.{});
        _ = Analysis64.proveUtmaldg2dLegal(&g, ids[n_ids - 1], ids[0], Tma2dSpec.utmaldg128B(128, 16, ids[2]), &.{});
        _ = gi;
    }
}

test "G41 alias v2 audit regressions: [G41-V1-B4..B8] UTMALDG.2D aliasing/invariance/stride, widen space mix & loop inv_bounds" {
    const a = t.allocator;

    // 1. [G41-V1-B4] `proveUtmaldg2dLegal` with `require_typed_spaces == false` MUST reject self-aliasing `.generic` ptr!
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const row = try sym64(&g, 0);
        // Bounded 128B-aligned `.generic` pointer `[0, 0x10000]`.
        const base = try symPtr64(&g, 1, .generic, 1, 65536, 7);
        const other_reg = try symPtr64(&g, 2, .generic, 2, 65536, 7);
        const src_same = try bin64(&g, .add, base, try bin64(&g, .mul, try lit64(&g, 128), row));
        const src_disj_off = try bin64(&g, .add, try bin64(&g, .add, base, try lit64(&g, 4096)), try bin64(&g, .mul, try lit64(&g, 128), row));
        const src_disj_reg = try bin64(&g, .add, other_reg, try bin64(&g, .mul, try lit64(&g, 128), row));
        _ = try g.rebuild();

        var spec = Tma2dSpec.utmaldg128B(128, 16, row);
        spec.require_typed_spaces = false;

        // Exact self-aliasing (`dst == src_base` and `dst == src_same` flat) -> MUST return `legal = false`!
        var spec_flat = spec;
        spec_flat.row_dim = Id.invalid;
        try t.expect(!Analysis64.proveUtmaldg2dLegal(&g, base, base, spec_flat, &.{}).legal);
        try t.expect(!Analysis64.proveUtmaldg2dLegal(&g, base, src_same, spec, &.{}).legal);

        // Positive controls: disjoint offset on same `.generic` base (`4096 >= 2048`) AND distinct `.generic` RegionSpec -> `legal = true`!
        try t.expect(Analysis64.proveUtmaldg2dLegal(&g, base, src_disj_off, spec, &.{}).legal);
        try t.expect(Analysis64.proveUtmaldg2dLegal(&g, base, src_disj_reg, spec, &.{}).legal);
    }

    // 2. [G41-V1-B5] `proveUtmaldg2dLegal` MUST reject `dst_smem` varying with `row_dim` or `col_dim` (affine OR non-affine)!
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const row = try sym64(&g, 0);
        const col = try sym64(&g, 1);
        const stage = try sym64(&g, 2);
        const gbase = try symPtr64(&g, 3, .global, 1, 65536, 7);
        const sbase = try symPtr64(&g, 4, .shared, 2, 65536, 7);

        const gmem_rc = try bin64(&g, .add, gbase, try bin64(&g, .add, try bin64(&g, .mul, try lit64(&g, 128), row), try bin64(&g, .mul, try lit64(&g, 4), col)));
        const smem_row_var = try bin64(&g, .add, sbase, try bin64(&g, .mul, try lit64(&g, 128), row));
        const smem_col_var = try bin64(&g, .add, sbase, try bin64(&g, .mul, try lit64(&g, 128), col));
        const smem_nonaff = try bin64(&g, .add, sbase, try bin64(&g, .shl, try bin64(&g, .bit_and, row, try lit64(&g, 1)), try lit64(&g, 7)));
        const smem_inv = try bin64(&g, .add, sbase, try bin64(&g, .mul, try lit64(&g, 4096), stage));
        _ = try g.rebuild();

        var spec = Tma2dSpec.utmaldg128B(128, 16, row);
        spec.col_dim = col;
        spec.col_elem_bytes = 4;

        try t.expect(!Analysis64.proveUtmaldg2dLegal(&g, smem_row_var, gmem_rc, spec, &.{}).legal);
        try t.expect(!Analysis64.proveUtmaldg2dLegal(&g, smem_col_var, gmem_rc, spec, &.{}).legal);
        try t.expect(!Analysis64.proveUtmaldg2dLegal(&g, smem_nonaff, gmem_rc, spec, &.{}).legal);
        // Positive control: loop-invariant `stage in [0, 2)` is completely legal!
        try t.expect(Analysis64.proveUtmaldg2dLegal(&g, smem_inv, gmem_rc, spec, &.{.{ .dim_id = stage, .min = 0, .extent = 2 }}).legal);
    }

    // 3. [G41-V1-B6] `proveUtmaldg2dLegal` MUST enforce `gmem_row_stride_align_bytes` when `row_dim == Id.invalid` and `col_dim != Id.invalid`!
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const col = try sym64(&g, 0);
        const gbase = try symPtr64(&g, 1, .global, 1, 65536, 7);
        const sbase = try symPtr64(&g, 2, .shared, 2, 65536, 7);
        const gmem_c = try bin64(&g, .add, gbase, try bin64(&g, .mul, try lit64(&g, 4), col));
        _ = try g.rebuild();

        const bad_spec = Tma2dSpec{
            .swizzle = .none,
            .gmem_align_bytes = 16,
            .gmem_row_stride_align_bytes = 16,
            .smem_align_bytes = 16,
            .box_width_align_bytes = 4,
            .box_width_bytes = 8, // 8 % 16 != 0 -> MUST reject!
            .box_rows = 4,
            .row_dim = Id.invalid,
            .col_dim = col,
            .col_elem_bytes = 4,
        };
        try t.expect(!Analysis64.proveUtmaldg2dLegal(&g, sbase, gmem_c, bad_spec, &.{}).legal);

        var ok_spec = bad_spec;
        ok_spec.box_width_bytes = 16; // 16 % 16 == 0 -> legal!
        const vok = Analysis64.proveUtmaldg2dLegal(&g, sbase, gmem_c, ok_spec, &.{});
        try t.expect(vok.legal);
        try t.expectEqual(@as(u64, 16), vok.proven_row_stride_bytes);
    }

    // 4. [G41-V1-B7] `proveLoadStoreListWidenLegal` with `required_space == .unknown` MUST reject mixed hardware spaces!
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const p_g = try g.add(.{ .tag = .sym, .val = 10, .umin = 0, .umax = 0, .has_bounds = true, .space = .global });
        const p_s = try g.add(.{ .tag = .sym, .val = 11, .umin = 4, .umax = 4, .has_bounds = true, .space = .shared });
        const p_l = try g.add(.{ .tag = .sym, .val = 12, .umin = 8, .umax = 8, .has_bounds = true, .space = .local });
        const p_c = try g.add(.{ .tag = .sym, .val = 13, .umin = 12, .umax = 12, .has_bounds = true, .space = .constant });
        const p_gen4 = try g.add(.{ .tag = .sym, .val = 14, .umin = 4, .umax = 4, .has_bounds = true, .space = .generic });
        const g1 = try bin64(&g, .add, p_g, try lit64(&g, 4));
        const g2 = try bin64(&g, .add, p_g, try lit64(&g, 8));
        const g3 = try bin64(&g, .add, p_g, try lit64(&g, 12));
        _ = try g.rebuild();

        const spec_unk = VectorWidenSpec{
            .elem_bytes = 4,
            .vec_lanes = 4,
            .required_align_bytes = 16,
            .required_space = .unknown,
        };
        try t.expect(!Analysis64.proveLoadStoreListWidenLegal(&g, &.{ p_g, p_s, p_l, p_c }, spec_unk, &.{}).legal);
        try t.expect(!Analysis64.proveLoadStoreListWidenLegal(&g, &.{ p_g, p_gen4, g2, g3 }, spec_unk, &.{}).legal);
        // Positive control: 4 `.global` pointers with `required_space == .unknown` -> `legal = true`!
        try t.expect(Analysis64.proveLoadStoreListWidenLegal(&g, &.{ p_g, g1, g2, g3 }, spec_unk, &.{}).legal);
    }

    // 5. [G41-V1-B8] `analyzeLoopIterAlias` MUST validate `inv_bounds` BEFORE all early `no_alias = true` returns!
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const iter = try sym64(&g, 0);
        const inv = try g.add(.{ .tag = .sym, .val = 1, .umin = 10, .umax = 20, .has_bounds = true });
        const p_g = try symPtr64(&g, 2, .global, 1, 65536, 4);
        const p_s = try symPtr64(&g, 3, .shared, 2, 65536, 4);
        const p_g2 = try symPtr64(&g, 4, .global, 3, 65536, 4);
        _ = try g.rebuild();

        const empty_b = [_]DimBound{.{ .dim_id = inv, .min = 0, .extent = 0 }};
        const contra_b = [_]DimBound{.{ .dim_id = inv, .min = 0, .extent = 5 }}; // [0,4] disjoint from [10,20]!
        const lspec = LoopIterAliasSpec{ .loop = .{ .iter_dim = iter, .trip_count = 8, .step = 1 }, .min_dist = 1, .max_dist = 4 };
        const lspec_short = LoopIterAliasSpec{ .loop = .{ .iter_dim = iter, .trip_count = 2, .step = 1 }, .min_dist = 3, .max_dist = 4 };

        for ([_][]const DimBound{ &empty_b, &contra_b }) |b| {
            // Early return 1: zero-length
            const v_zero = Analysis64.analyzeLoopIterAlias(&g, p_g, 0, p_g, 4, lspec, b);
            try t.expect(!v_zero.no_alias and v_zero.is_bottom);
            // Early return 2: distinct AddrSpace (.global vs .shared)
            const v_sp = Analysis64.analyzeLoopIterAlias(&g, p_g, 4, p_s, 4, lspec, b);
            try t.expect(!v_sp.no_alias and v_sp.is_bottom);
            // Early return 3: distinct RegionSpec
            const v_reg = Analysis64.analyzeLoopIterAlias(&g, p_g, 4, p_g2, 4, lspec, b);
            try t.expect(!v_reg.no_alias and v_reg.is_bottom);
            // Early return 4: lc_min > max_eff_d
            const v_lc = Analysis64.analyzeLoopIterAlias(&g, p_g, 4, p_g, 4, lspec_short, b);
            try t.expect(!v_lc.no_alias and v_lc.is_bottom);
        }
    }
}

test "G41 alias dirty-graph, invalid/OOB Id, bottom poisoning & exhaustive checkAllAllocationFailures OOM" {
    const a = t.allocator;
    // 1. Dirty graph (`!graph.clean`) & `Id.invalid` / OOB fail-closed across ALL public queries.
    {
        var g = Graph64.init(a);
        defer g.deinit();
        const p1 = try symPtr64(&g, 0, .global, 1, 4096, 4);
        const p2 = try symPtr64(&g, 1, .shared, 2, 4096, 4);
        const p3 = try bin64(&g, .add, p1, try lit64(&g, 4));
        _ = try g.rebuild();

        // Invalid & OOB IDs fail closed!
        try t.expect(Analysis64.canonicalize(&g, Id.invalid).isBottom());
        try t.expect(Analysis64.canonicalize(&g, Id.fromIndex(9999)).isBottom());
        try t.expect(Analysis64.analyzeAlignment(&g, Id.invalid).is_bottom);
        try t.expect(!Analysis64.proveNoAlias(&g, p1, 4, Id.fromIndex(9999), 4, &.{}));
        try t.expect(!Analysis64.proveCpAsyncCgLegal(&g, Id.invalid, p1, .{}, &.{}).legal);
        try t.expect(!Analysis64.proveUtmaldg2dLegal(&g, p2, Id.fromIndex(9999), .{}, &.{}).legal);

        // Dirty graph (`union_` without `rebuild()`) fails closed!
        _ = try g.union_(p1, p3);
        try t.expect(!g.clean);
        try t.expect(Analysis64.canonicalize(&g, p1).isBottom());
        try t.expect(Analysis64.analyzeAlignment(&g, p1).is_bottom);
        try t.expect(!Analysis64.proveNoAlias(&g, p1, 16, p2, 16, &.{}));
        try t.expect(!Analysis64.proveCpAsyncCgLegal(&g, p2, p1, .{}, &.{}).legal);

        // After `rebuild()`, `p1 == p1 + 4` is `bottom` -> global bottom poisoning fails closed!
        _ = try g.rebuild();
        try t.expect(Analysis64.analyzeAlignment(&g, p2).is_bottom);
        try t.expect(!Analysis64.proveNoAlias(&g, p2, 16, p2, 16, &.{}));
    }

    // 2. Exhaustive OOM safety (`checkAllAllocationFailures`) on cyclic E-Graph construction + rebuild + queries!
    try t.checkAllAllocationFailures(t.allocator, struct {
        fn run(alloc: std.mem.Allocator) !void {
            var g = Graph64.init(alloc);
            defer g.deinit();
            const g16 = try symPtr64(&g, 0, .global, 1, 65536, 4);
            const s128 = try symPtr64(&g, 1, .shared, 2, 65536, 7);
            const row = try sym64(&g, 2);
            const p0 = try bin64(&g, .add, g16, try bin64(&g, .mul, row, try lit64(&g, 128)));
            const p1 = try bin64(&g, .add, p0, try lit64(&g, 4));
            const p2 = try bin64(&g, .add, p0, try lit64(&g, 8));
            const p3 = try bin64(&g, .add, p0, try lit64(&g, 12));
            const p0_alt = try bin64(&g, .add, p0, try lit64(&g, 0));
            _ = try g.union_(p0, p0_alt);
            _ = try g.rebuild();

            try t.expect(Analysis64.proveNoAlias(&g, p0, 16, s128, 16, &.{}));
            try t.expect(Analysis64.proveLoadStoreListWidenLegal(&g, &.{ p0, p1, p2, p3 }, VectorWidenSpec.ptxV4B32(.global), &.{}).legal);
            try t.expect(Analysis64.proveCpAsyncCgLegal(&g, s128, p0, .{ .kind = .cg, .copy_bytes = 16 }, &.{}).legal);
            try t.expect(Analysis64.proveUtmaldg2dLegal(&g, s128, p0, Tma2dSpec.utmaldg128B(128, 16, row), &.{}).legal);
        }
    }.run, .{});
}
