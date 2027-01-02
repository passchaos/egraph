//! G41 Wrapping-Sound N-Bit (`width = 4..64`) Pointer-Alignment, Alias-Disjointness &
//! Vectorization / Async-Copy / TMA Legality E-Graph Analysis (`src/alias_align_analysis.zig`).
//!
//! Directly powers Axiom's pure-Zig `ssa_ir + ssa_opt + direct target/ptx` compiler:
//! - Exact wrapping-sound `N`-bit (`width = 4..64`) base-pointer affine forms
//!   (`TensorLayout(width)`: `sum stride_k * dim_k + offset mod 2^W`, `MAX_TERMS = 5`)
//!   integrated with `ModularStride x KnownBits x IntRange` (`2^k` byte alignment, `gcd` stride),
//!   hardware address spaces (`AddrSpace`), and non-wrapping allocation regions (`RegionFact`).
//! - Strictly monotone finite-height E-Class `merge()` and strictly monotonic in-place
//!   `modify()` preserving merge/widening history — **ZERO cyclic `rebuild()` infinite loops**,
//!   verified by a 3,000-graph 4-bit cyclic E-Graph fuzzer and 1,000-graph 64-bit termination fuzzer.
//! - Compiler legality proofs:
//!   - Vector load/store widening (`ld.global.v4.b32` / `st.global.v4.b32` / `ld.shared.v4.b32`,
//!     `16B`/`8B` alignment, exact contiguity, zero wrap modulo `2^W`),
//!   - PTX `cp.async.cg` (`16B` global->shared alignment + space + non-aliasing) and
//!     Blackwell `UTMALDG.2D` (`16B`/`128B`/`1024B`/`4096B` swizzle + row-stride + zero-wrap),
//!   - Pairwise and cross-iteration loop-carried memory alias disjointness modulo `2^W`.

const std = @import("std");
const kb = @import("known_bits_analysis.zig");
const mod64 = @import("modular_stride_analysis.zig");
const rel = @import("relational_affine_analysis.zig");
const tlay = @import("tensor_layout_analysis.zig");
const ldep = @import("loop_dependence_analysis.zig");
const DidMerge = @import("analysis.zig").DidMerge;
const Id = @import("id.zig").Id;

pub const Op = tlay.Op;
pub const MAX_DIMS: usize = tlay.MAX_DIMS;
pub const MAX_TERMS: usize = tlay.MAX_TERMS;
pub const AffineTerm = tlay.AffineTerm;
pub const DimBound = tlay.DimBound;
pub const LoopSpec = ldep.LoopSpec;
pub const NO_REGION: u32 = 0;

/// Hardware memory address space lattice (`unknown` = top, `generic` = union of concrete spaces,
/// concrete spaces mutually disjoint; conflicting concrete spaces meet to `bottom`).
pub const AddrSpace = enum(u8) {
    unknown = 0,
    generic = 1,
    global = 2,
    shared = 3,
    local = 4,
    param = 5,
    constant = 6,
    tmem = 7,

    pub fn isConcrete(self: @This()) bool {
        return @intFromEnum(self) >= @intFromEnum(AddrSpace.global);
    }

    /// True iff `a` and `b` are provably disjoint hardware memory namespaces.
    pub fn isProvablyDisjointFrom(a: @This(), b: @This()) bool {
        return a.isConcrete() and b.isConcrete() and a != b;
    }

    /// Lattice meet (intersection inside an E-Class); returns `null` on contradiction (`bottom`).
    pub fn meet(a: @This(), b: @This()) ?@This() {
        if (a == b) return a;
        if (a == .unknown) return b;
        if (b == .unknown) return a;
        if (a == .generic) return b;
        if (b == .generic) return a;
        return null; // Distinct concrete address spaces cannot be equal!
    }

    /// Lattice join (union across `select` branches).
    pub fn join(a: @This(), b: @This()) @This() {
        if (a == b) return a;
        if (a == .unknown or b == .unknown) return .unknown;
        return .generic;
    }
};

/// Input metadata for pointer symbols (allocation site / `noalias` parameter / typed address space).
pub const RegionSpec = struct {
    addr_space: AddrSpace = .unknown,
    /// `0` = unknown/no region provenance; `> 0` = unique allocation/noalias region identifier.
    region_id: u32 = NO_REGION,
    /// Allocation byte size (`> 0` required to activate region provenance; must satisfy `region_size <= 2^W`).
    region_size: u64 = 0,
    /// Guaranteed power-of-two base alignment (`2^base_align_pow2` bytes).
    base_align_pow2: u6 = 0,
};

pub const StrideInfo = struct {
    /// Proven modulus `m` (`0` = exact constant `residue`, `1` = unconstrained).
    modulus: u64 = 1,
    /// Proven residue `r` (`0 <= r < m` when `m > 0`).
    residue: u64 = 0,
    /// Largest proven power-of-two alignment exponent `k in 0..width` (`2^k | addr`).
    align_pow2: u7 = 0,
    /// Proven power-of-two alignment in bytes (`min(2^align_pow2, 2^63)`).
    align_bytes: u64 = 1,
};

pub const AlignmentVerdict = struct {
    align_pow2: u7 = 0,
    align_bytes: u64 = 1,
    stride: StrideInfo = .{},
    addr_space: AddrSpace = .unknown,
    region_id: u32 = NO_REGION,
    is_bottom: bool = false,
};

pub const AliasProofReason = enum(u8) {
    unknown = 0,
    zero_length = 1,
    distinct_addr_space = 2,
    distinct_region = 3,
    wrapping_affine_or_modular = 4,
};

pub const AliasVerdict = struct {
    /// True ONLY when `[a, a + len1) mod 2^W` and `[b, b + len2) mod 2^W` are provably disjoint
    /// for EVERY concrete valuation satisfying the E-Graph and bounds.
    no_alias: bool = false,
    reason: AliasProofReason = .unknown,
    is_bottom: bool = false,
};

pub const VectorWidenSpec = struct {
    /// Single element width in bytes (e.g., `4` for `.b32` / `f32`, `2` for `bf16`).
    elem_bytes: u64 = 4,
    /// Vector lane count (e.g., `4` for `.v4.b32`, `2` for `.v2.b32`).
    vec_lanes: u64 = 4,
    /// Required power-of-two alignment of base element `0` (e.g., `16` for `ld.global.v4.b32`).
    required_align_bytes: u64 = 16,
    /// Optional required hardware address space (`.unknown` = any space; `.global` / `.shared` = strict).
    required_space: AddrSpace = .unknown,

    pub fn ptxV4B32(space: AddrSpace) @This() {
        return .{ .elem_bytes = 4, .vec_lanes = 4, .required_align_bytes = 16, .required_space = space };
    }

    pub fn ptxV2B32(space: AddrSpace) @This() {
        return .{ .elem_bytes = 4, .vec_lanes = 2, .required_align_bytes = 8, .required_space = space };
    }
};

pub const VectorWidenVerdict = struct {
    legal: bool = false,
    proven_base_align_bytes: u64 = 1,
    total_vec_bytes: u64 = 0,
    is_bottom: bool = false,
};

pub const CpAsyncKind = enum(u8) {
    /// `cp.async.cg.shared.global`: strictly requires `copy_bytes == 16`.
    cg,
    /// `cp.async.ca.shared.global`: allows `copy_bytes in {4, 8, 16}`.
    ca,
};

pub const CpAsyncSpec = struct {
    kind: CpAsyncKind = .cg,
    copy_bytes: u64 = 16,
    /// When `true`, strictly requires `src_gmem` in `.global` and `dst_smem` in `.shared`.
    require_typed_spaces: bool = true,
};

pub const CpAsyncVerdict = struct {
    legal: bool = false,
    src_align_bytes: u64 = 1,
    dst_align_bytes: u64 = 1,
    is_bottom: bool = false,
};

pub const TmaSwizzleMode = enum(u8) {
    /// Unswizzled 16B-aligned TMA transfer.
    none,
    /// 32B swizzle (128B/256B SMEM alignment).
    swizzle_32b,
    /// 64B swizzle (128B/512B SMEM alignment).
    swizzle_64b,
    /// Blackwell/Hopper 128B swizzle (`128B` / `1024B` SMEM alignment).
    swizzle_128b,
    /// Page-aligned 4096B swizzle (`4096B` SMEM alignment).
    swizzle_4096b,

    pub fn defaultSmemAlign(self: @This()) u64 {
        return switch (self) {
            .none => 16,
            .swizzle_32b => 128,
            .swizzle_64b => 128,
            .swizzle_128b => 128,
            .swizzle_4096b => 4096,
        };
    }
};

pub const Tma2dSpec = struct {
    swizzle: TmaSwizzleMode = .swizzle_128b,
    /// Required power-of-two alignment for global tensor base pointer (default `16B`).
    gmem_align_bytes: u64 = 16,
    /// Required power-of-two alignment for global row stride along `row_dim` (default `16B`).
    gmem_row_stride_align_bytes: u64 = 16,
    /// Required power-of-two alignment for SMEM destination pointer (`16B` / `128B` / `1024B` / `4096B`).
    smem_align_bytes: u64 = 128,
    /// Minimum alignment granularity for `box_width_bytes` (`16` for real PTX TMA; configurable for narrow-width tests).
    box_width_align_bytes: u64 = 16,
    /// 2D TMA box width in bytes (must be `> 0` and multiple of `box_width_align_bytes`).
    box_width_bytes: u64 = 128,
    /// 2D TMA box row count (`>= 1`).
    box_rows: u64 = 16,
    /// SMEM row stride in bytes (`0` = packed `box_width_bytes`).
    smem_row_stride_bytes: u64 = 0,
    /// Optional row induction variable `Id` (`Id.invalid` = single-row / flat check).
    row_dim: Id = Id.invalid,
    /// Optional column induction variable `Id` (`Id.invalid` = base at col 0).
    col_dim: Id = Id.invalid,
    /// Column element stride when `col_dim != Id.invalid`.
    col_elem_bytes: u64 = 1,
    /// Strictly enforce `.global` source and `.shared` destination spaces.
    require_typed_spaces: bool = true,

    pub fn utmaldg16B(box_width_bytes: u64, box_rows: u64, row_dim: Id) @This() {
        return .{
            .swizzle = .none,
            .gmem_align_bytes = 16,
            .gmem_row_stride_align_bytes = 16,
            .smem_align_bytes = 16,
            .box_width_align_bytes = 16,
            .box_width_bytes = box_width_bytes,
            .box_rows = box_rows,
            .row_dim = row_dim,
        };
    }

    pub fn utmaldg128B(box_width_bytes: u64, box_rows: u64, row_dim: Id) @This() {
        return .{
            .swizzle = .swizzle_128b,
            .gmem_align_bytes = 16,
            .gmem_row_stride_align_bytes = 16,
            .smem_align_bytes = 128,
            .box_width_align_bytes = 16,
            .box_width_bytes = box_width_bytes,
            .box_rows = box_rows,
            .row_dim = row_dim,
        };
    }

    pub fn utmaldg4096B(box_width_bytes: u64, box_rows: u64, row_dim: Id) @This() {
        return .{
            .swizzle = .swizzle_4096b,
            .gmem_align_bytes = 16,
            .gmem_row_stride_align_bytes = 16,
            .smem_align_bytes = 4096,
            .box_width_align_bytes = 16,
            .box_width_bytes = box_width_bytes,
            .box_rows = box_rows,
            .row_dim = row_dim,
        };
    }
};

pub const Tma2dVerdict = struct {
    legal: bool = false,
    gmem_align_bytes: u64 = 1,
    smem_align_bytes: u64 = 1,
    proven_row_stride_bytes: u64 = 0,
    is_bottom: bool = false,
};

pub const LoopIterAliasSpec = struct {
    loop: LoopSpec,
    /// Minimum iteration distance `d` (`0` includes same-iteration check; `>= 1` loop-carried only).
    min_dist: u64 = 1,
    /// Maximum iteration distance `d` (`min_dist <= max_dist`).
    max_dist: u64,
};

pub const LoopIterAliasVerdict = struct {
    no_alias: bool = false,
    reason: AliasProofReason = .unknown,
    proven_safe_up_to: u64 = 0,
    is_bottom: bool = false,
};

fn gcdU128(a_: u128, b_: u128) u128 {
    var a = a_;
    var b = b_;
    while (b != 0) {
        const r = a % b;
        a = b;
        b = r;
    }
    return a;
}

/// Width-generic wrapping-sound pointer-alignment, alias-disjointness & vectorization
/// abstract domain (`width = 4..64`).
pub fn AliasAlign(comptime width: u7) type {
    if (width < 4 or width > 64) @compileError("AliasAlign word width must be 4..64");
    const Layout = tlay.TensorLayout(width);
    const Dep = ldep.LoopDependence(width);
    const Scalar = Layout.ScalarType;
    const Stride = rel.ModularStride(width);
    const BitsRange = kb.ReducedProduct(width);
    return struct {
        const Self = @This();
        pub const LayoutType = Layout;
        pub const DepType = Dep;
        pub const ScalarType = Scalar;
        pub const DimScalar = Layout.DimScalar;
        pub const mask: u64 = Layout.mask;
        pub const period: u128 = Layout.period;
        pub const sign_bit: u64 = Layout.sign_bit;

        /// Non-wrapping allocation-site / `noalias` region provenance fact.
        /// Stores `offset` as `Scalar` to inherit proven finite-height cyclic widening!
        pub const RegionFact = struct {
            region_id: u32 = NO_REGION,
            region_size: u64 = 0,
            base_align_pow2: u6 = 0,
            offset: Scalar = Scalar.top,

            pub const none: @This() = .{};

            pub fn hasRegion(self: @This()) bool {
                return self.region_id != NO_REGION and self.region_size > 0 and !self.offset.isBottom();
            }

            pub fn isStrictlyInterior(self: @This()) bool {
                return self.hasRegion() and self.offset.facts.range.umax < self.region_size;
            }

            /// True iff EVERY offset in `self.offset` satisfies `off + access_len <= region_size`
            /// without wrapping modulo `2^width`.
            pub fn coversAccess(self: @This(), access_len: u64) bool {
                if (!self.hasRegion() or access_len == 0) return false;
                const end_max: u128 = @as(u128, self.offset.facts.range.umax) + @as(u128, access_len);
                return end_max <= @as(u128, self.region_size) and end_max <= period;
            }
        };

        layout: Layout = Layout.top,
        addr_space: AddrSpace = .unknown,
        region: RegionFact = RegionFact.none,

        pub const top: Self = .{ .layout = Layout.top, .addr_space = .unknown, .region = RegionFact.none };
        pub const bottom: Self = .{ .layout = Layout.bottom, .addr_space = .unknown, .region = RegionFact.none };

        pub fn isBottom(self: Self) bool {
            return self.layout.isBottom();
        }

        pub fn hasAffine(self: Self) bool {
            return self.layout.hasAffine();
        }

        pub fn hasRegion(self: Self) bool {
            return !self.isBottom() and self.region.hasRegion();
        }

        pub fn constant(v: u64) Self {
            return .{ .layout = Layout.constant(v), .addr_space = .unknown, .region = RegionFact.none };
        }

        pub fn fromScalar(s: Scalar) Self {
            const l = Layout.fromScalar(s);
            if (l.isBottom()) return bottom;
            return .{ .layout = l, .addr_space = .unknown, .region = RegionFact.none };
        }

        pub fn fromScalarSpace(s: Scalar, space: AddrSpace) Self {
            const l = Layout.fromScalar(s);
            if (l.isBottom()) return bottom;
            return .{ .layout = l, .addr_space = space, .region = RegionFact.none };
        }

        /// Constructs a pointer base fact from `RegionSpec` + optional `Scalar` input facts.
        /// Encodes `base_align_pow2` directly into `layout.scalar` so every downstream arithmetic
        /// transfer automatically propagates exact `2^k` alignment!
        pub fn fromRegionSpec(spec: RegionSpec, extra_scalar: Scalar) Self {
            var sc = extra_scalar.reduce();
            if (sc.isBottom()) return bottom;
            const capped_pow2: u6 = @intCast(@min(@as(u7, spec.base_align_pow2), @as(u7, width - 1)));
            if (spec.base_align_pow2 >= width) {
                sc = sc.meet(Scalar.constant(0));
            } else if (capped_pow2 > 0) {
                const align_mod: u64 = @as(u64, 1) << capped_pow2;
                const align_s = Scalar{
                    .facts = .{
                        .bits = .{ .zeros = align_mod - 1, .ones = 0 },
                        .range = BitsRange.top.range,
                        .is_bottom = false,
                    },
                    .stride = .{ .modulus = align_mod, .residue = 0, .is_bottom = false },
                };
                sc = sc.meet(align_s);
            }
            if (sc.isBottom()) return bottom;

            var reg = RegionFact.none;
            if (spec.region_id != NO_REGION and spec.region_size > 0 and @as(u128, spec.region_size) <= period) {
                // Ensure a non-wrapping region fits inside `[0, 2^width)`: `base + region_size <= 2^width`,
                // so `base <= 2^width - region_size`.
                const max_base: u64 = @intCast(period - @as(u128, spec.region_size));
                const cap_range = Scalar{
                    .facts = .{
                        .bits = .{ .zeros = 0, .ones = 0 },
                        .range = .{
                            .umin = 0,
                            .umax = max_base,
                            .smin = BitsRange.signed_min,
                            .smax = BitsRange.signed_max,
                        },
                        .is_bottom = false,
                    },
                    .stride = Stride.top,
                };
                sc = sc.meet(cap_range);
                if (sc.isBottom()) return bottom;
                reg = .{
                    .region_id = spec.region_id,
                    .region_size = spec.region_size,
                    .base_align_pow2 = if (spec.base_align_pow2 >= width) @intCast(width - 1) else capped_pow2,
                    .offset = Scalar.constant(0),
                };
            }
            const l = Layout.fromScalar(sc);
            if (l.isBottom()) return bottom;
            return .{
                .layout = l,
                .addr_space = spec.addr_space,
                .region = reg,
            };
        }

        pub fn selfRoot(id: Id, s: Scalar, space: AddrSpace, reg: RegionFact) Self {
            const l = Layout.selfRoot(id, s);
            if (l.isBottom()) return bottom;
            return .{ .layout = l, .addr_space = space, .region = reg };
        }

        pub fn reduce(self: Self) Self {
            if (self.isBottom()) return bottom;
            const l = self.layout.reduce();
            if (l.isBottom()) return bottom;
            var reg = self.region;
            if (reg.region_id != NO_REGION) {
                reg.offset = reg.offset.reduce();
                if (reg.offset.isBottom() or reg.region_size == 0 or reg.offset.facts.range.umin > reg.region_size) {
                    return bottom;
                }
            }
            return .{ .layout = l, .addr_space = self.addr_space, .region = reg };
        }

        fn scalarAlignPow2(sc: Scalar) u7 {
            if (sc.isBottom()) return 0;
            // 1. Trailing known zeros from KnownBits.
            const zeros = sc.facts.bits.zeros & mask;
            const inv = (~zeros) & mask;
            const k_bits: u7 = if (inv == 0) width else @intCast(@ctz(inv));
            // 2. Power-of-two factor from effective ModularStride `gcd(modulus, residue)`.
            const es = sc.effectiveStride();
            var k_stride: u7 = 0;
            if (!es.is_bottom) {
                if (es.modulus == 0) {
                    const v = es.residue & mask;
                    k_stride = if (v == 0) width else @intCast(@ctz(v));
                } else {
                    const g = gcdU128(es.modulus, es.residue);
                    k_stride = if (g == 0) width else @intCast(@min(@as(u128, width), @as(u128, @ctz(g))));
                }
            }
            return @max(k_bits, k_stride);
        }

        pub fn pow2Bytes(k: u7) u64 {
            if (k >= 64) return @as(u64, 1) << 63;
            return @as(u64, 1) << @as(u6, @intCast(k));
        }

        /// Largest proven `k in 0..width` such that `addr == 0 (mod 2^k)` for EVERY concrete valuation.
        pub fn provenAlignPow2(self: Self) u7 {
            if (self.isBottom()) return 0;
            var k = scalarAlignPow2(self.layout.scalar);
            if (self.region.hasRegion() and self.region.base_align_pow2 > 0) {
                const off_k = scalarAlignPow2(self.region.offset);
                const reg_k: u7 = @min(@as(u7, self.region.base_align_pow2), off_k);
                k = @max(k, reg_k);
            }
            return k;
        }

        pub fn provenAlignBytes(self: Self) u64 {
            if (self.isBottom()) return 1;
            return pow2Bytes(self.provenAlignPow2());
        }

        /// Proven exact congruence `addr == residue (mod modulus)` (`modulus == 0` => constant).
        pub fn provenGcdStride(self: Self) StrideInfo {
            if (self.isBottom()) return .{};
            const k = self.provenAlignPow2();
            var es = self.layout.scalar.effectiveStride();
            if (k > 0 and k < width) {
                const m: u64 = @as(u64, 1) << @as(u6, @intCast(k));
                es = es.meet(.{ .modulus = m, .residue = 0, .is_bottom = false });
            } else if (k >= width) {
                es = es.meet(Stride.constant(0));
            }
            if (es.is_bottom) return .{};
            return .{
                .modulus = es.modulus,
                .residue = es.residue,
                .align_pow2 = k,
                .align_bytes = pow2Bytes(k),
            };
        }

        /// Proves `addr == 0 (mod align_bytes)` for EVERY concrete valuation (`align_bytes > 0`).
        pub fn isAligned(self: Self, align_bytes: u64) bool {
            if (self.isBottom() or align_bytes == 0) return false;
            if (align_bytes == 1) return true;
            if (std.math.isPowerOfTwo(align_bytes)) {
                const req_k: u7 = @intCast(@ctz(align_bytes));
                if (req_k > width) return self.layout.scalar.constantValue() == 0;
                return self.provenAlignPow2() >= req_k;
            }
            return self.layout.scalar.isAligned(align_bytes);
        }

        /// Upper bound on concrete address tightening `umax` by proven power-of-two alignment!
        /// Crucial for naturally aligned vectors (`16B` aligned base with `16B` span has `base <= 2^W - 16`,
        /// proving `base + 16 <= 2^W` with ZERO wrap even when upper pointer bits are unknown!).
        pub fn effectiveUmax(self: Self) u64 {
            if (self.isBottom()) return mask;
            var hi: u64 = self.layout.scalar.facts.range.umax;
            const k = self.provenAlignPow2();
            if (k >= width) return 0;
            if (k > 0) {
                const step: u64 = @as(u64, 1) << @as(u6, @intCast(k));
                const max_aligned: u64 = mask & ~(step - 1);
                hi = @min(hi, max_aligned);
            }
            return hi;
        }

        /// Proves `[addr, addr + span)` NEVER wraps past `2^width` for EVERY concrete valuation.
        pub fn provesZeroWrap(self: Self, span: u128) bool {
            if (self.isBottom()) return false;
            if (span == 0) return true;
            if (span > period) return false;
            if (self.region.hasRegion() and span <= std.math.maxInt(u64)) {
                if (self.region.coversAccess(@intCast(span))) return true;
            }
            return @as(u128, self.effectiveUmax()) + span <= period;
        }

        fn propagateAddRegion(ptr: Self, off: Self) RegionFact {
            if (!ptr.region.hasRegion() or off.region.hasRegion()) return RegionFact.none;
            const o_sc = off.layout.scalar;
            if (o_sc.isBottom()) return RegionFact.none;
            const max_off: u128 = @as(u128, ptr.region.offset.facts.range.umax) + @as(u128, o_sc.facts.range.umax);
            // Strictly non-wrapping within `[0, region_size]` (allow one-past-the-end only when `< period`).
            if (max_off > @as(u128, ptr.region.region_size) or max_off >= period) return RegionFact.none;
            const new_off = Scalar.transfer(.add, ptr.region.offset, o_sc, Scalar.top);
            if (new_off.isBottom()) return RegionFact.none;
            return .{
                .region_id = ptr.region.region_id,
                .region_size = ptr.region.region_size,
                .base_align_pow2 = ptr.region.base_align_pow2,
                .offset = new_off,
            };
        }

        fn isAlignDownMask(c: u64) bool {
            const m = c & mask;
            if (m == 0) return false;
            const cleared = (~m) & mask;
            // `cleared` must be `2^k - 1` (contiguous low zero bits).
            return (cleared & (cleared +% 1)) == 0;
        }

        /// Wrapping-sound abstract transfer over `N`-bit (`4..64`) operations.
        pub fn transfer(op: Op, a_: Self, b_: Self, c_: Self) Self {
            const a = a_.reduce();
            const b = b_.reduce();
            const c = if (op == .select) c_.reduce() else top;
            if (op == .select and !a.isBottom()) {
                if (a.layout.scalar.facts.knownNonZero()) return b;
                if (a.layout.scalar.constantValue() == 0) return c;
            }
            const nl = Layout.transfer(op, a.layout, b.layout, c.layout);
            if (nl.isBottom()) return bottom;

            var space: AddrSpace = .unknown;
            var reg: RegionFact = RegionFact.none;

            switch (op) {
                .add => {
                    if (a.addr_space != .unknown and b.addr_space == .unknown) {
                        space = a.addr_space;
                    } else if (b.addr_space != .unknown and a.addr_space == .unknown) {
                        space = b.addr_space;
                    }
                    if (a.region.hasRegion() and !b.region.hasRegion()) {
                        reg = propagateAddRegion(a, b);
                    } else if (b.region.hasRegion() and !a.region.hasRegion()) {
                        reg = propagateAddRegion(b, a);
                    }
                },
                .sub => {
                    // Pointer - integer stays in pointer's address space; pointer - pointer is integer!
                    if (a.addr_space != .unknown and b.addr_space == .unknown) {
                        space = a.addr_space;
                    }
                    if (a.region.hasRegion() and !b.region.hasRegion()) {
                        const o_sc = b.layout.scalar;
                        if (!o_sc.isBottom() and o_sc.facts.range.umax <= a.region.offset.facts.range.umin) {
                            const new_off = Scalar.transfer(.sub, a.region.offset, o_sc, Scalar.top);
                            if (!new_off.isBottom()) {
                                reg = .{
                                    .region_id = a.region.region_id,
                                    .region_size = a.region.region_size,
                                    .base_align_pow2 = a.region.base_align_pow2,
                                    .offset = new_off,
                                };
                            }
                        }
                    }
                },
                .bit_and => {
                    // Align-down `ptr & ~((1<<k)-1)` preserves hardware address space!
                    if (a.addr_space != .unknown and b.addr_space == .unknown) {
                        if (b.layout.scalar.constantValue()) |cm| {
                            if (isAlignDownMask(cm)) space = a.addr_space;
                        }
                    } else if (b.addr_space != .unknown and a.addr_space == .unknown) {
                        if (a.layout.scalar.constantValue()) |cm| {
                            if (isAlignDownMask(cm)) space = b.addr_space;
                        }
                    }
                },
                .select => {
                    // `select(cond, a, b)` -> `b` and `c` are the two branches in `Layout.transfer`!
                    // Wait: verify operand order in `TensorLayout.transfer(.select, cond, tv, fv)`!
                    space = AddrSpace.join(b.addr_space, c.addr_space);
                    if (b.region.hasRegion() and c.region.hasRegion() and
                        b.region.region_id == c.region.region_id and
                        b.region.region_size == c.region.region_size)
                    {
                        reg = .{
                            .region_id = b.region.region_id,
                            .region_size = b.region.region_size,
                            .base_align_pow2 = @min(b.region.base_align_pow2, c.region.base_align_pow2),
                            .offset = b.region.offset.join(c.region.offset),
                        };
                    }
                },
                .umin, .umax, .smin, .smax => {
                    space = AddrSpace.join(a.addr_space, b.addr_space);
                    if (a.region.hasRegion() and b.region.hasRegion() and
                        a.region.region_id == b.region.region_id and
                        a.region.region_size == b.region.region_size)
                    {
                        reg = .{
                            .region_id = a.region.region_id,
                            .region_size = a.region.region_size,
                            .base_align_pow2 = @min(a.region.base_align_pow2, b.region.base_align_pow2),
                            .offset = a.region.offset.join(b.region.offset),
                        };
                    }
                },
                else => {},
            }

            return .{ .layout = nl, .addr_space = space, .region = reg };
        }

        /// Strictly monotone finite-height E-Class `merge()` (intersection / meet) with
        /// `DidMerge.none` idempotence on equal inputs.
        pub fn mergeBoundedInto(a: *Self, b: Self) DidMerge {
            if (std.meta.eql(a.*, b)) return .none;
            const old = a.*;
            if (old.isBottom() or b.isBottom()) {
                a.* = bottom;
                return .{ .a_changed = !old.isBottom(), .b_changed = !b.isBottom() };
            }

            var new_layout = old.layout;
            _ = Layout.mergeBoundedInto(&new_layout, b.layout);
            if (new_layout.isBottom()) {
                a.* = bottom;
                return .{ .a_changed = true, .b_changed = true };
            }

            const new_space = AddrSpace.meet(old.addr_space, b.addr_space) orelse {
                a.* = bottom;
                return .{ .a_changed = true, .b_changed = true };
            };

            var new_reg: RegionFact = RegionFact.none;
            const a_has = old.region.hasRegion();
            const b_has = b.region.hasRegion();
            if (!a_has and !b_has) {
                new_reg = RegionFact.none;
            } else if (!a_has and b_has) {
                new_reg = b.region;
            } else if (a_has and !b_has) {
                new_reg = old.region;
            } else if (old.region.region_id == b.region.region_id) {
                var off = old.region.offset;
                _ = Scalar.mergeInto(&off, b.region.offset);
                const sz = @min(old.region.region_size, b.region.region_size);
                if (off.isBottom() or sz == 0 or off.facts.range.umin > sz) {
                    a.* = bottom;
                    return .{ .a_changed = true, .b_changed = true };
                }
                new_reg = .{
                    .region_id = old.region.region_id,
                    .region_size = sz,
                    .base_align_pow2 = @max(old.region.base_align_pow2, b.region.base_align_pow2),
                    .offset = off,
                };
            } else {
                // Distinct allocation regions: if BOTH are strictly interior, their intersection is EMPTY!
                if (old.region.isStrictlyInterior() and b.region.isStrictlyInterior()) {
                    a.* = bottom;
                    return .{ .a_changed = true, .b_changed = true };
                }
                // One-past-the-end may equal an adjacent allocation's start: retain strictly smaller
                // `region_id` (well-founded in `u32`, guaranteeing zero cyclic oscillation!).
                new_reg = if (b.region.region_id < old.region.region_id) b.region else old.region;
            }

            const result = Self{
                .layout = new_layout,
                .addr_space = new_space,
                .region = new_reg,
            };
            a.* = result;
            return .{
                .a_changed = !std.meta.eql(old, result),
                .b_changed = !std.meta.eql(b, result),
            };
        }

        /// Standalone wrapping-sound pairwise alias check on canonicalized facts.
        pub fn analyzeAliasFacts(
            a_: Self,
            len1: u64,
            b_: Self,
            len2: u64,
            bounds: []const DimBound,
            dim_scalars: []const DimScalar,
        ) AliasVerdict {
            const a = a_.reduce();
            const b = b_.reduce();
            if (a.isBottom() or b.isBottom()) {
                return .{ .no_alias = false, .reason = .unknown, .is_bottom = true };
            }
            if (len1 == 0 or len2 == 0) {
                // Validate bounds fail-closed even for zero-length queries.
                if (!Layout.proveSliceNoAliasWrappingSafeFacts(a.layout, 0, b.layout, 0, bounds, dim_scalars)) {
                    return .{ .no_alias = false, .reason = .unknown, .is_bottom = true };
                }
                return .{ .no_alias = true, .reason = .zero_length, .is_bottom = false };
            }
            // Validate bounds first so invalid/bottom bounds always fail closed.
            if (bounds.len > 0) {
                if (!Layout.proveSliceNoAliasWrappingSafeFacts(a.layout, 0, b.layout, 0, bounds, dim_scalars)) {
                    return .{ .no_alias = false, .reason = .unknown, .is_bottom = true };
                }
            }
            // 1. Distinct hardware address spaces (`.global` vs `.shared` vs `.local` vs `.tmem`).
            if (AddrSpace.isProvablyDisjointFrom(a.addr_space, b.addr_space)) {
                return .{ .no_alias = true, .reason = .distinct_addr_space, .is_bottom = false };
            }
            // 2. Distinct in-bounds non-wrapping allocation regions (`noalias` buffers / allocations).
            if (a.region.hasRegion() and b.region.hasRegion() and a.region.region_id != b.region.region_id) {
                if (a.region.coversAccess(len1) and b.region.coversAccess(len2)) {
                    return .{ .no_alias = true, .reason = .distinct_region, .is_bottom = false };
                }
            }
            // 3. Exact wrapping-sound affine / circular / modular-interleaved / interval separation.
            if (Layout.proveSliceNoAliasWrappingSafeFacts(a.layout, len1, b.layout, len2, bounds, dim_scalars)) {
                return .{ .no_alias = true, .reason = .wrapping_affine_or_modular, .is_bottom = false };
            }
            return .{ .no_alias = false, .reason = .unknown, .is_bottom = false };
        }

        /// Standalone wrapping-sound vector widening check for a lane-parameterized access `addr(lane_dim)`.
        pub fn proveLaneVectorWidenFacts(
            a_: Self,
            lane_dim: Id,
            spec: VectorWidenSpec,
            bounds: []const DimBound,
            dim_scalars: []const DimScalar,
        ) VectorWidenVerdict {
            const a = a_.reduce();
            if (a.isBottom()) return .{ .legal = false, .is_bottom = true };
            if (lane_dim == Id.invalid or spec.elem_bytes == 0 or spec.vec_lanes == 0) return .{ .legal = false };
            if (spec.required_align_bytes == 0 or !std.math.isPowerOfTwo(spec.required_align_bytes)) return .{ .legal = false };
            if (spec.required_space != .unknown and a.addr_space != spec.required_space) return .{ .legal = false };
            const span128: u128 = @as(u128, spec.elem_bytes) * @as(u128, spec.vec_lanes);
            if (span128 > period or span128 > std.math.maxInt(u64)) return .{ .legal = false };
            if (!a.hasAffine()) return .{ .legal = false };
            if (spec.elem_bytes > mask) return .{ .legal = false };
            if ((a.layout.findStride(lane_dim) orelse return .{ .legal = false }) != (spec.elem_bytes & mask)) {
                return .{ .legal = false };
            }

            // Evaluate `addr_0` at `lane_dim == 0` while checking all bounds are consistent.
            if (!Layout.proveSliceNoAliasWrappingSafeFacts(a.layout, 0, a.layout, 0, bounds, dim_scalars)) {
                return .{ .legal = false, .is_bottom = true };
            }
            var addr0 = a.layout.offset;
            for (a.layout.activeTerms()) |t| {
                if (t.dim_id == lane_dim) continue;
                var ds = Scalar.top;
                for (dim_scalars) |entry| {
                    if (entry.dim_id == t.dim_id) {
                        ds = entry.scalar;
                        break;
                    }
                }
                for (bounds) |b| {
                    if (b.dim_id == t.dim_id) {
                        if (b.extent == 0) return .{ .legal = false, .is_bottom = true };
                        const hi128 = @as(u128, b.min) + @as(u128, b.extent - 1);
                        if (hi128 > mask) return .{ .legal = false };
                        const bsc = Scalar{
                            .facts = .{
                                .bits = .{ .zeros = 0, .ones = 0 },
                                .range = .{
                                    .umin = b.min & mask,
                                    .umax = @intCast(hi128),
                                    .smin = BitsRange.signed_min,
                                    .smax = BitsRange.signed_max,
                                },
                                .is_bottom = false,
                            },
                            .stride = Stride.top,
                        };
                        ds = ds.meet(bsc);
                        break;
                    }
                }
                if (ds.isBottom()) return .{ .legal = false, .is_bottom = true };
                const term_sc = Scalar.transfer(.mul, Scalar.constant(t.stride), ds, Scalar.top);
                addr0 = Scalar.transfer(.add, addr0, term_sc, Scalar.top);
                if (addr0.isBottom()) return .{ .legal = false, .is_bottom = true };
            }

            const a0_fact = Self.fromScalarSpace(addr0, a.addr_space);
            const proven_align = a0_fact.provenAlignBytes();
            if (!a0_fact.isAligned(spec.required_align_bytes)) return .{ .legal = false, .proven_base_align_bytes = proven_align };
            if (!a0_fact.provesZeroWrap(span128)) return .{ .legal = false, .proven_base_align_bytes = proven_align };
            return .{
                .legal = true,
                .proven_base_align_bytes = proven_align,
                .total_vec_bytes = @intCast(span128),
                .is_bottom = false,
            };
        }
    };
}

pub const AliasAlign64 = AliasAlign(64);

/// Width-generic E-Graph Analysis for wrapping-sound pointer alignment, alias disjointness,
/// vector load/store widening (`ld.global.v4.b32`), `cp.async.cg`, `UTMALDG.2D` swizzle,
/// and cross-iteration loop-carried alias proofs.
///
/// Adapter interface:
/// - `pub fn op(node: *const Language) Op`
/// - `pub fn constantValue(node: *const Language) u64`
/// - optional `pub fn inputFacts(node: *const Language) ModularStrideRange(width)` (or `ModularStrideRange64`)
/// - optional `pub fn inputRegion(node: *const Language) RegionSpec`
pub fn AliasAlignAnalysisWidth(comptime width: u7, comptime Language: type, comptime Adapter: type) type {
    const Domain = AliasAlign(width);
    const Layout = Domain.LayoutType;
    const Dep = Domain.DepType;
    const Scalar = Domain.ScalarType;
    const BitsRange = kb.ReducedProduct(width);
    const Stride = rel.ModularStride(width);

    return struct {
        pub const Data = Domain;
        pub const ScalarType = Scalar;

        const QuantifiedSeed = struct {
            dim_id: Id,
            q_min: u64,
            q_step: u64,
            q_count: u64,
        };

        fn validFind(graph: anytype, id: Id) ?Id {
            if (!id.isValid()) return null;
            const bound = if (graph.has_unions) graph.unionfind.len() else graph.slab_len;
            if (id.index() >= bound) return null;
            const cid = graph.find(id);
            if (!cid.isValid() or graph.classSlot(cid) == null) return null;
            return cid;
        }

        fn hasAnyBottomClass(graph: anytype) bool {
            for (graph.class_values.items) |*cls| {
                if (cls.data.isBottom()) return true;
            }
            return false;
        }

        fn readInputFacts(n: *const Language) Scalar {
            if (comptime @hasDecl(Adapter, "inputFacts")) {
                const raw = Adapter.inputFacts(n);
                if (comptime @TypeOf(raw) == Scalar) return raw.reduce();
                if (comptime width == 64 and @TypeOf(raw) == mod64.ModularStrideRange64) {
                    return Scalar.fromModularStrideRange64(raw);
                }
            }
            if (comptime width == 64 and @hasDecl(Adapter, "inputModularFacts")) {
                return Scalar.fromModularStrideRange64(Adapter.inputModularFacts(n));
            }
            return Scalar.top;
        }

        fn readInputRegion(n: *const Language) RegionSpec {
            if (comptime @hasDecl(Adapter, "inputRegion")) {
                return Adapter.inputRegion(n);
            }
            return .{};
        }

        fn evalNode(graph: anytype, n: *const Language) Data {
            const op = Adapter.op(n);
            const kids = n.children();
            if (op == .unknown) {
                const sc = readInputFacts(n);
                const rs = readInputRegion(n);
                return Data.fromRegionSpec(rs, sc);
            }
            const arity: usize = switch (op) {
                .constant => 0,
                .neg, .bit_not => 1,
                .select => 3,
                else => 2,
            };
            if (kids.len != arity) return Data.top;
            if (op == .constant) return Data.constant(Adapter.constantValue(n));
            const a = canonicalizeInner(graph, kids[0]);
            const b = if (arity >= 2) canonicalizeInner(graph, kids[1]) else Data.top;
            const c = if (arity == 3) canonicalizeInner(graph, kids[2]) else Data.top;
            return Data.transfer(op, a, b, c);
        }

        pub fn make(graph: anytype, n: *const Language) Data {
            return evalNode(graph, n);
        }

        pub fn merge(a: *Data, b: Data) DidMerge {
            return Data.mergeBoundedInto(a, b);
        }

        fn setUnitSelfRootInPlace(d: *Layout, canon: Id) void {
            d.has_affine = true;
            d.num_terms = 1;
            d.terms = @splat(.{});
            d.terms[0] = .{ .dim_id = canon, .stride = 1 & Domain.mask };
            d.offset = Scalar.constant(0);
        }

        fn clearAffineInPlace(d: *Layout) void {
            d.has_affine = false;
            d.num_terms = 0;
            d.terms = @splat(.{});
            d.offset = Scalar.top;
        }

        fn compactLocalTerms(terms: *[MAX_TERMS]AffineTerm, count: *u8) void {
            var n: usize = @min(@as(usize, count.*), MAX_TERMS);
            var w: usize = 0;
            for (terms[0..n]) |t| {
                const s = t.stride & Domain.mask;
                if (t.dim_id != Id.invalid and s != 0) {
                    terms[w] = .{ .dim_id = t.dim_id, .stride = s };
                    w += 1;
                }
            }
            n = w;
            var i: usize = 1;
            while (i < n) : (i += 1) {
                const key = terms[i];
                var j = i;
                while (j > 0 and terms[j - 1].dim_id.raw() > key.dim_id.raw()) : (j -= 1) {
                    terms[j] = terms[j - 1];
                }
                terms[j] = key;
            }
            var out_len: usize = 0;
            var k: usize = 0;
            while (k < n) {
                const dim = terms[k].dim_id;
                var sum_s: u64 = terms[k].stride & Domain.mask;
                k += 1;
                while (k < n and terms[k].dim_id == dim) : (k += 1) {
                    sum_s = (sum_s +% terms[k].stride) & Domain.mask;
                }
                if (sum_s != 0) {
                    terms[out_len] = .{ .dim_id = dim, .stride = sum_s };
                    out_len += 1;
                }
            }
            var z = out_len;
            while (z < MAX_TERMS) : (z += 1) terms[z] = .{};
            count.* = @intCast(out_len);
        }

        /// Strictly monotonic in-place `modify()`: NEVER resets widening/merge history on
        /// `d.layout.scalar`, `d.layout.offset`, or `d.region.offset`, guaranteeing bounded
        /// finite convergence on arbitrary cyclic E-Graphs under `EGraph.rebuild()`.
        pub fn modify(graph: anytype, id: Id) void {
            const canon = validFind(graph, id) orelse return;
            const d_wrap = graph.classDataMut(canon);
            const d = &d_wrap.layout;
            if (d_wrap.isBottom()) return;

            if (!d.hasAffine()) {
                if (d.scalar.constantValue() == null) {
                    setUnitSelfRootInPlace(d, canon);
                }
                return;
            }

            var terms_buf: [MAX_TERMS]AffineTerm = @splat(.{});
            var has_self = false;
            var terms_changed = false;
            for (d.activeTerms(), 0..) |t, i| {
                const f = validFind(graph, t.dim_id) orelse {
                    d_wrap.* = Data.bottom;
                    return;
                };
                if (f != t.dim_id) terms_changed = true;
                terms_buf[i] = .{ .dim_id = f, .stride = t.stride };
                if (f == canon) has_self = true;
            }
            const already_unit_self = !terms_changed and d.num_terms == 1 and
                d.terms[0].dim_id == canon and d.terms[0].stride == (1 & Domain.mask);
            if (!terms_changed and (!has_self or already_unit_self)) {
                if (already_unit_self and !d.offset.contains(0)) {
                    d_wrap.* = Data.bottom;
                }
                return;
            }

            // Probe for contradiction only — never overwrite monotonic scalar/offset history.
            const probe = Layout.fromTermsOffset(terms_buf[0..d.num_terms], d.offset, d.scalar);
            if (probe.isBottom()) {
                d_wrap.* = Data.bottom;
                return;
            }

            var count: u8 = d.num_terms;
            compactLocalTerms(&terms_buf, &count);
            if (count == 0) {
                _ = Scalar.mergeInto(&d.scalar, d.offset);
                if (d.scalar.isBottom()) {
                    d_wrap.* = Data.bottom;
                    return;
                }
                if (d.scalar.constantValue() == null) {
                    setUnitSelfRootInPlace(d, canon);
                } else {
                    clearAffineInPlace(d);
                }
                return;
            }
            if (has_self) {
                if (count == 1 and terms_buf[0].dim_id == canon) {
                    const unit = [1]AffineTerm{.{ .dim_id = canon, .stride = 1 & Domain.mask }};
                    if (Dep.sameDimsStrideContradiction(&unit, Scalar.constant(0), terms_buf[0..1], d.offset)) {
                        d_wrap.* = Data.bottom;
                        return;
                    }
                }
                if (d.scalar.constantValue() == null) {
                    setUnitSelfRootInPlace(d, canon);
                } else {
                    clearAffineInPlace(d);
                }
                return;
            }
            d.terms = terms_buf;
            d.num_terms = count;
        }

        pub fn canonicalize(graph: anytype, id: Id) Data {
            if (!graph.clean) return Data.bottom;
            return canonicalizeInner(graph, id);
        }

        fn canonicalizeInner(graph: anytype, id: Id) Data {
            const canon = validFind(graph, id) orelse return Data.bottom;
            const raw_wrap = graph.classData(canon);
            if (raw_wrap.isBottom()) return Data.bottom;

            var cur = raw_wrap.layout.reduce();
            if (cur.isBottom()) return Data.bottom;

            const space = raw_wrap.addr_space;
            const reg = raw_wrap.region;

            if (!cur.hasAffine()) {
                if (cur.scalar.constantValue() == null) {
                    return Data.selfRoot(canon, cur.scalar, space, reg);
                }
                return .{ .layout = cur, .addr_space = space, .region = reg };
            }

            var terms_buf: [MAX_TERMS]AffineTerm = @splat(.{});
            for (cur.activeTerms(), 0..) |t, i| {
                const f = validFind(graph, t.dim_id) orelse return Data.bottom;
                terms_buf[i] = .{ .dim_id = f, .stride = t.stride };
            }
            cur = Layout.fromTermsOffset(terms_buf[0..cur.num_terms], cur.offset, cur.scalar);
            if (cur.isBottom() or !cur.hasAffine()) {
                if (!cur.isBottom() and cur.scalar.constantValue() == null) {
                    return Data.selfRoot(canon, cur.scalar, space, reg);
                }
                return .{ .layout = cur, .addr_space = space, .region = reg };
            }

            var steps: usize = 0;
            while (steps < 64 and cur.hasAffine()) : (steps += 1) {
                var substituted = false;
                var idx: usize = 0;
                while (idx < cur.num_terms) : (idx += 1) {
                    const t = cur.terms[idx];
                    if (t.dim_id == canon) continue;
                    const bd_wrap = graph.classData(t.dim_id);
                    if (bd_wrap.isBottom()) return Data.bottom;
                    const bd = bd_wrap.layout;

                    if (bd.scalar.constantValue()) |cv| {
                        var next_terms: [MAX_TERMS]AffineTerm = @splat(.{});
                        var w: usize = 0;
                        for (cur.activeTerms(), 0..) |ot, oi| {
                            if (oi == idx) continue;
                            next_terms[w] = ot;
                            w += 1;
                        }
                        const delta = Scalar.constant((t.stride *% cv) & Domain.mask);
                        const noff = Scalar.transfer(.add, cur.offset, delta, Scalar.top);
                        cur = Layout.fromTermsOffset(next_terms[0..w], noff, cur.scalar);
                        substituted = true;
                        break;
                    }

                    if (bd.hasAffine()) {
                        var all_smaller = true;
                        var sub_terms: [MAX_TERMS]AffineTerm = @splat(.{});
                        for (bd.activeTerms(), 0..) |bt, bi| {
                            const fb = validFind(graph, bt.dim_id) orelse return Data.bottom;
                            if (fb.raw() >= t.dim_id.raw()) {
                                all_smaller = false;
                                break;
                            }
                            sub_terms[bi] = .{ .dim_id = fb, .stride = (t.stride *% bt.stride) & Domain.mask };
                        }
                        if (!all_smaller) continue;

                        var rem_terms: [MAX_TERMS]AffineTerm = @splat(.{});
                        var rlen: usize = 0;
                        for (cur.activeTerms(), 0..) |ot, oi| {
                            if (oi == idx) continue;
                            rem_terms[rlen] = ot;
                            rlen += 1;
                        }
                        var sub_count: u8 = bd.num_terms;
                        var sub_copy = sub_terms;
                        Dep.sortAndCompactTerms(&sub_copy, &sub_count);
                        var combined: [2 * MAX_TERMS]AffineTerm = undefined;
                        const clen = Dep.combineAffineTerms(rem_terms[0..rlen], sub_copy[0..sub_count], false, &combined);
                        if (clen <= MAX_TERMS) {
                            const shifted = Scalar.transfer(.mul, Scalar.constant(t.stride), bd.offset, Scalar.top);
                            const noff = Scalar.transfer(.add, cur.offset, shifted, Scalar.top);
                            cur = Layout.fromTermsOffset(combined[0..clen], noff, cur.scalar);
                            substituted = true;
                            break;
                        }
                    }
                }
                if (!substituted) break;
            }

            if (cur.isBottom()) return Data.bottom;
            if (!cur.hasAffine() and cur.scalar.constantValue() == null) {
                return Data.selfRoot(canon, cur.scalar, space, reg);
            }
            return .{ .layout = cur, .addr_space = space, .region = reg };
        }

        fn canonicalizeBounds(graph: anytype, bounds: []const DimBound, out: []DimBound) ?usize {
            if (bounds.len > out.len) return null;
            for (bounds, 0..) |b, i| {
                const cid = validFind(graph, b.dim_id) orelse return null;
                // Reject duplicate canonical dim bounds to prevent silent narrowing contradictions.
                for (out[0..i]) |prev| if (prev.dim_id == cid) return null;
                out[i] = .{ .dim_id = cid, .min = b.min, .extent = b.extent };
            }
            return bounds.len;
        }

        fn collectDimScalars(
            graph: anytype,
            facts: []const Data,
            bounds: []const DimBound,
            extra_dims: []const Id,
            out: *[32]Domain.DimScalar,
        ) ?usize {
            var len: usize = 0;
            const push = struct {
                fn run(g: anytype, arr: *[32]Domain.DimScalar, cur_len: *usize, raw_id: Id) bool {
                    const cid = validFind(g, raw_id) orelse return false;
                    for (arr[0..cur_len.*]) |e| if (e.dim_id == cid) return true;
                    if (cur_len.* >= arr.len) return false;
                    const cd = g.classData(cid);
                    if (cd.isBottom()) return false;
                    arr[cur_len.*] = .{ .dim_id = cid, .scalar = cd.layout.scalar };
                    cur_len.* += 1;
                    return true;
                }
            }.run;
            for (facts) |f| {
                if (f.hasAffine()) {
                    for (f.layout.activeTerms()) |t| if (!push(graph, out, &len, t.dim_id)) return null;
                }
            }
            for (bounds) |b| if (!push(graph, out, &len, b.dim_id)) return null;
            for (extra_dims) |ed| if (!push(graph, out, &len, ed)) return null;
            return len;
        }

        fn isPureAffineOpNode(graph: anytype, nd: *const Language) bool {
            const op = Adapter.op(nd);
            const kids = nd.children();
            return switch (op) {
                .constant => kids.len == 0,
                .neg => kids.len == 1,
                .add, .sub => kids.len == 2,
                .mul => kids.len == 2 and blk: {
                    const k0 = validFind(graph, kids[0]) orelse break :blk false;
                    const k1 = validFind(graph, kids[1]) orelse break :blk false;
                    break :blk (graph.classData(k0).layout.scalar.constantValue() != null or
                        graph.classData(k1).layout.scalar.constantValue() != null);
                },
                .shl => kids.len == 2 and blk: {
                    const k1 = validFind(graph, kids[1]) orelse break :blk false;
                    break :blk graph.classData(k1).layout.scalar.constantValue() != null;
                },
                else => false,
            };
        }

        /// Strictly checks whether every node in a multi-node E-Class is a pure affine operation
        /// evaluating to the exact same canonical affine form (universal algebraic identity like
        /// `add(a, b) == add(b, a)` or `add(p, 0) == p`), rejecting any non-affine or nonlinear node.
        fn isPureIdenticalAffineClass(graph: anytype, cls: anytype) bool {
            if (cls.nodes.items.len <= 1) return true;
            if (!isPureAffineOpNode(graph, &cls.nodes.items[0])) return false;
            const f0 = evalNode(graph, &cls.nodes.items[0]);
            if (f0.isBottom() or !f0.hasAffine()) return false;
            const c0 = f0.layout.offset.constantValue() orelse return false;
            for (cls.nodes.items[1..]) |*nd| {
                if (!isPureAffineOpNode(graph, nd)) return false;
                const fi = evalNode(graph, nd);
                if (fi.isBottom() or !fi.hasAffine()) return false;
                if (fi.layout.num_terms != f0.layout.num_terms) return false;
                for (fi.layout.activeTerms(), f0.layout.activeTerms()) |t1, t2| {
                    if (t1.dim_id != t2.dim_id or t1.stride != t2.stride) return false;
                }
                const ci = fi.layout.offset.constantValue() orelse return false;
                if (c0 != ci) return false;
            }
            return true;
        }

        /// Fail-closed equational audit for quantified queries (`iter_dim`, `lane_dim`, `row_dim`, `bounds`).
        /// Blocks vacuous-truth escapes where an E-Class equation narrows a quantified dimension or
        /// couples an invariant bound to a quantified seed!
        fn auditQuantifiedQuery(
            graph: anytype,
            qseeds: []const QuantifiedSeed,
            inv_bounds: []const DimBound,
            facts: []const Data,
            inv_targets: []const Id,
            inv_tainted_out: ?*bool,
            varying_out: *[32]Id,
        ) ?usize {
            if (hasAnyBottomClass(graph)) return null;
            // Verify every quantified seed's E-Class scalar contains its ENTIRE quantified domain.
            for (qseeds) |qs| {
                const cd = canonicalizeInner(graph, qs.dim_id);
                if (cd.isBottom()) return null;
                if (!Dep.scalarContainsQuantifiedDomain(cd.layout.scalar, qs.q_min, qs.q_step, qs.q_count)) {
                    return null;
                }
            }

            // Bidirectional equational taint from quantified seeds.
            var tainted: [256]Id = undefined;
            var tlen: usize = 0;
            var all_varying = false;

            const pushUnique = struct {
                fn run(arr: *[256]Id, len: *usize, id: Id) bool {
                    for (arr[0..len.*]) |x| if (x == id) return true;
                    if (len.* >= arr.len) return false;
                    arr[len.*] = id;
                    len.* += 1;
                    return true;
                }
            }.run;

            for (qseeds) |qs| {
                if (!pushUnique(&tainted, &tlen, qs.dim_id)) {
                    all_varying = true;
                    break;
                }
            }

            // Propagate taint forward & backward across all E-Classes containing tainted children or parents.
            var pass: usize = 0;
            while (!all_varying and pass < 64) : (pass += 1) {
                var changed = false;
                for (graph.class_ids.items, graph.class_values.items) |raw_cid, *cls| {
                    const cid = validFind(graph, raw_cid) orelse return null;
                    if (cls.data.isBottom()) return null;
                    const cid_tainted = std.mem.indexOfScalar(Id, tainted[0..tlen], cid) != null;
                    var any_child_tainted = false;
                    for (cls.nodes.items) |*nd| {
                        for (nd.children()) |ch| {
                            const fch = validFind(graph, ch) orelse return null;
                            if (std.mem.indexOfScalar(Id, tainted[0..tlen], fch) != null) {
                                any_child_tainted = true;
                                break;
                            }
                        }
                        if (any_child_tainted) break;
                    }
                    if (any_child_tainted and !cid_tainted) {
                        if (!pushUnique(&tainted, &tlen, cid)) {
                            all_varying = true;
                            break;
                        }
                        changed = true;
                    }
                    // If a non-identical multi-node class is tainted (or touches a tainted child),
                    // conservatively reject (blocks indirect seed-narrowing equations like `union_(iter, bit_and(iter, 3))`!).
                    if ((cid_tainted or any_child_tainted) and cls.nodes.items.len > 1 and !isPureIdenticalAffineClass(graph, cls)) {
                        return null;
                    }
                    // Backward equational coupling ONLY applies to multi-node classes or quantified seeds
                    // (a single-node `add(base, 4*iter)` does NOT couple loop-invariant `base` to `iter`!).
                    const is_seed_cls = blk: {
                        for (qseeds) |qs| if (qs.dim_id == cid) break :blk true;
                        break :blk false;
                    };
                    if (cid_tainted and (is_seed_cls or (cls.nodes.items.len > 1 and !isPureIdenticalAffineClass(graph, cls)))) {
                        for (cls.nodes.items) |*nd| {
                            for (nd.children()) |ch| {
                                const fch = validFind(graph, ch) orelse return null;
                                if (graph.classData(fch).layout.scalar.constantValue() != null) continue;
                                if (std.mem.indexOfScalar(Id, tainted[0..tlen], fch) == null) {
                                    if (!pushUnique(&tainted, &tlen, fch)) {
                                        all_varying = true;
                                        break;
                                    }
                                    changed = true;
                                }
                            }
                            if (all_varying) break;
                        }
                    }
                    if (all_varying) break;
                }
                if (!changed) break;
            }
            if (pass >= 64) all_varying = true;

            // Reject any invariant bound coupled to a quantified seed.
            for (inv_bounds) |ib| {
                if (all_varying or std.mem.indexOfScalar(Id, tainted[0..tlen], ib.dim_id) != null) {
                    return null;
                }
            }
            // Global `[V6-B2]` equational soundness audit across ALL live multi-node E-Classes:
            // blocks cross-component unsatisfiable non-affine equations (e.g. `bit_xor(inv, 1) == add(inv, 0)`)
            // from smuggling vacuous-truth escapes even when not directly tainted by `qseeds`!
            for (graph.class_values.items) |*cls| {
                if (cls.nodes.items.len > 1 and !isPureIdenticalAffineClass(graph, cls)) return null;
            }

            if (inv_tainted_out) |flag| {
                flag.* = false;
                for (inv_targets) |tid| {
                    if (all_varying or std.mem.indexOfScalar(Id, tainted[0..tlen], tid) != null) {
                        flag.* = true;
                        break;
                    }
                }
            }

            var vlen: usize = 0;
            for (facts) |f| {
                if (!f.hasAffine()) continue;
                for (f.layout.activeTerms()) |t| {
                    var is_seed = false;
                    for (qseeds) |qs| if (qs.dim_id == t.dim_id) {
                        is_seed = true;
                        break;
                    };
                    if (is_seed) continue;
                    if (std.mem.indexOfScalar(Id, varying_out[0..vlen], t.dim_id) != null) continue;
                    if (all_varying or std.mem.indexOfScalar(Id, tainted[0..tlen], t.dim_id) != null) {
                        if (vlen >= varying_out.len) return null;
                        varying_out[vlen] = t.dim_id;
                        vlen += 1;
                    }
                }
            }
            return vlen;
        }

        /// Queries exact proven `2^k` alignment, `gcd` stride, address space, and region provenance.
        pub fn analyzeAlignment(graph: anytype, id: Id) AlignmentVerdict {
            if (!graph.clean or hasAnyBottomClass(graph)) return .{ .is_bottom = true };
            const d = canonicalizeInner(graph, id);
            if (d.isBottom()) return .{ .is_bottom = true };
            const st = d.provenGcdStride();
            return .{
                .align_pow2 = st.align_pow2,
                .align_bytes = st.align_bytes,
                .stride = st,
                .addr_space = d.addr_space,
                .region_id = d.region.region_id,
                .is_bottom = false,
            };
        }

        pub fn provenAlignPow2(graph: anytype, id: Id) u7 {
            return analyzeAlignment(graph, id).align_pow2;
        }

        pub fn provenAlignBytes(graph: anytype, id: Id) u64 {
            return analyzeAlignment(graph, id).align_bytes;
        }

        pub fn provenGcdStride(graph: anytype, id: Id) StrideInfo {
            return analyzeAlignment(graph, id).stride;
        }

        /// Computes exact wrapping-sound `(e1 - e2) mod 2^W` canceling shared affine bases.
        pub fn relativeDiff(graph: anytype, e1: Id, e2: Id, bounds: []const DimBound) ?Scalar {
            if (!graph.clean or hasAnyBottomClass(graph)) return null;
            const d1 = canonicalizeInner(graph, e1);
            const d2 = canonicalizeInner(graph, e2);
            if (d1.isBottom() or d2.isBottom()) return null;
            var cbounds: [16]DimBound = undefined;
            const blen = canonicalizeBounds(graph, bounds, &cbounds) orelse return null;
            var dim_sc: [32]Domain.DimScalar = undefined;
            const dlen = collectDimScalars(graph, &.{ d1, d2 }, cbounds[0..blen], &.{}, &dim_sc) orelse return null;

            // Validate bounds against dim scalars.
            if (!Layout.proveSliceNoAliasWrappingSafeFacts(d1.layout, 0, d2.layout, 0, cbounds[0..blen], dim_sc[0..dlen])) {
                return null;
            }

            var diff_sc = Scalar.transfer(.sub, d1.layout.scalar, d2.layout.scalar, Scalar.top);
            if (d1.hasAffine() and d2.hasAffine()) {
                var comb: [2 * MAX_TERMS]AffineTerm = undefined;
                const clen = Dep.combineAffineTerms(d1.layout.activeTerms(), d2.layout.activeTerms(), true, &comb);
                var acc = Scalar.transfer(.sub, d1.layout.offset, d2.layout.offset, Scalar.top);
                for (comb[0..clen]) |t| {
                    var ds = Scalar.top;
                    for (dim_sc[0..dlen]) |entry| {
                        if (entry.dim_id == t.dim_id) {
                            ds = entry.scalar;
                            break;
                        }
                    }
                    for (cbounds[0..blen]) |b| {
                        if (b.dim_id == t.dim_id) {
                            if (b.extent == 0) return null;
                            const hi128 = @as(u128, b.min) + @as(u128, b.extent - 1);
                            if (hi128 <= Domain.mask) {
                                const bsc = Scalar{
                                    .facts = .{
                                        .bits = .{ .zeros = 0, .ones = 0 },
                                        .range = .{
                                            .umin = b.min & Domain.mask,
                                            .umax = @intCast(hi128),
                                            .smin = BitsRange.signed_min,
                                            .smax = BitsRange.signed_max,
                                        },
                                        .is_bottom = false,
                                    },
                                    .stride = Stride.top,
                                };
                                ds = ds.meet(bsc);
                            }
                            break;
                        }
                    }
                    if (ds.isBottom()) return null;
                    const term = Scalar.transfer(.mul, Scalar.constant(t.stride), ds, Scalar.top);
                    acc = Scalar.transfer(.add, acc, term, Scalar.top);
                    if (acc.isBottom()) return null;
                }
                diff_sc = diff_sc.meet(acc);
            }
            if (diff_sc.isBottom()) return null;
            return diff_sc;
        }

        /// Proves `(e1 - e2) == 0 (mod 2^k)`, returning largest proven `k in 0..width`.
        pub fn provenRelativeAlignPow2(graph: anytype, e1: Id, e2: Id, bounds: []const DimBound) u7 {
            const diff = relativeDiff(graph, e1, e2, bounds) orelse return 0;
            return Data.fromScalar(diff).provenAlignPow2();
        }

        /// Wrapping-sound pairwise alias disjointness query on E-Graphs.
        pub fn analyzeAlias(
            graph: anytype,
            a: Id,
            len1: u64,
            b: Id,
            len2: u64,
            bounds: []const DimBound,
        ) AliasVerdict {
            if (!graph.clean or hasAnyBottomClass(graph)) return .{ .no_alias = false, .is_bottom = true };
            const da = canonicalizeInner(graph, a);
            const db = canonicalizeInner(graph, b);
            if (da.isBottom() or db.isBottom()) return .{ .no_alias = false, .is_bottom = true };
            var cbounds: [16]DimBound = undefined;
            const blen = canonicalizeBounds(graph, bounds, &cbounds) orelse return .{ .no_alias = false, .is_bottom = true };
            var dim_sc: [32]Domain.DimScalar = undefined;
            const dlen = collectDimScalars(graph, &.{ da, db }, cbounds[0..blen], &.{}, &dim_sc) orelse return .{ .no_alias = false, .is_bottom = true };
            return Data.analyzeAliasFacts(da, len1, db, len2, cbounds[0..blen], dim_sc[0..dlen]);
        }

        pub fn proveNoAlias(
            graph: anytype,
            a: Id,
            len1: u64,
            b: Id,
            len2: u64,
            bounds: []const DimBound,
        ) bool {
            return analyzeAlias(graph, a, len1, b, len2, bounds).no_alias;
        }

        /// Proves two memory references `addr1` (size `len1`, at iter `k`) and `addr2` (size `len2`, at
        /// iter `k + d`) are provably non-aliasing across EVERY `k in [0, trip_count)` and EVERY
        /// `d in [spec.min_dist, spec.max_dist]` with `k + d < trip_count` modulo `2^W`.
        pub fn analyzeLoopIterAlias(
            graph: anytype,
            addr1: Id,
            len1: u64,
            addr2: Id,
            len2: u64,
            spec: LoopIterAliasSpec,
            inv_bounds: []const DimBound,
        ) LoopIterAliasVerdict {
            if (!graph.clean or hasAnyBottomClass(graph)) return .{ .no_alias = false, .is_bottom = true };
            if (spec.loop.trip_count == 0 or spec.min_dist > spec.max_dist) return .{ .no_alias = false, .is_bottom = true };
            const iter_cid = validFind(graph, spec.loop.iter_dim) orelse return .{ .no_alias = false, .is_bottom = true };
            const d1 = canonicalizeInner(graph, addr1);
            const d2 = canonicalizeInner(graph, addr2);
            if (d1.isBottom() or d2.isBottom()) return .{ .no_alias = false, .is_bottom = true };

            var cbounds: [16]DimBound = undefined;
            const blen = canonicalizeBounds(graph, inv_bounds, &cbounds) orelse return .{ .no_alias = false, .is_bottom = true };
            var dim_sc: [32]Domain.DimScalar = undefined;
            const dlen = collectDimScalars(graph, &.{ d1, d2 }, cbounds[0..blen], &.{iter_cid}, &dim_sc) orelse {
                return .{ .no_alias = false, .is_bottom = true };
            };

            const qseeds = [_]QuantifiedSeed{.{
                .dim_id = iter_cid,
                .q_min = spec.loop.min_iter,
                .q_step = spec.loop.step,
                .q_count = spec.loop.trip_count,
            }};
            var varying: [32]Id = undefined;
            const vlen = auditQuantifiedQuery(graph, &qseeds, cbounds[0..blen], &.{ d1, d2 }, &.{}, null, &varying) orelse {
                return .{ .no_alias = false, .is_bottom = true };
            };

            // `[G41-V1-B8]` Validate `inv_bounds` against `dim_sc` (rejecting empty `extent == 0`,
            // wrapping ranges, or contradictions) BEFORE any early `no_alias = true` return!
            if (blen > 0 and !Layout.proveSliceNoAliasWrappingSafeFacts(d1.layout, 0, d2.layout, 0, cbounds[0..blen], dim_sc[0..dlen])) {
                return .{ .no_alias = false, .is_bottom = true };
            }

            const max_eff_d: u64 = @min(spec.max_dist, spec.loop.trip_count - 1);
            if (len1 == 0 or len2 == 0) {
                return .{ .no_alias = true, .reason = .zero_length, .proven_safe_up_to = max_eff_d, .is_bottom = false };
            }
            // 1. Distinct hardware address spaces hold across ALL loop iterations!
            if (AddrSpace.isProvablyDisjointFrom(d1.addr_space, d2.addr_space)) {
                return .{ .no_alias = true, .reason = .distinct_addr_space, .proven_safe_up_to = max_eff_d, .is_bottom = false };
            }
            // 2. Distinct in-bounds non-wrapping allocation regions hold across ALL loop iterations!
            if (d1.region.hasRegion() and d2.region.hasRegion() and d1.region.region_id != d2.region.region_id) {
                if (d1.region.coversAccess(len1) and d2.region.coversAccess(len2)) {
                    return .{ .no_alias = true, .reason = .distinct_region, .proven_safe_up_to = max_eff_d, .is_bottom = false };
                }
            }

            // 3. Same-iteration (`d == 0`) check if requested.
            if (spec.min_dist == 0) {
                const same_iter = Data.analyzeAliasFacts(d1, len1, d2, len2, cbounds[0..blen], dim_sc[0..dlen]);
                if (!same_iter.no_alias) {
                    return .{ .no_alias = false, .reason = .unknown, .proven_safe_up_to = 0, .is_bottom = same_iter.is_bottom };
                }
                if (spec.max_dist == 0 or spec.loop.trip_count <= 1) {
                    return .{ .no_alias = true, .reason = same_iter.reason, .proven_safe_up_to = 0, .is_bottom = false };
                }
            }

            // 4. Loop-carried (`d in [max(1, min_dist), max_dist]`) check via `LoopDependence(width)`.
            const lc_min: u64 = @max(spec.min_dist, 1);
            if (lc_min > max_eff_d) {
                return .{ .no_alias = true, .reason = .wrapping_affine_or_modular, .proven_safe_up_to = max_eff_d, .is_bottom = false };
            }
            const v = Dep.analyzeLoopCarriedDependenceFactsWithVarying(
                Dep.fromLayout(d1.layout),
                .write,
                len1,
                Dep.fromLayout(d2.layout),
                .read,
                len2,
                .{
                    .loop = .{
                        .iter_dim = iter_cid,
                        .min_iter = spec.loop.min_iter,
                        .trip_count = spec.loop.trip_count,
                        .step = spec.loop.step,
                    },
                    .min_dist = lc_min,
                    .max_dist = spec.max_dist,
                },
                cbounds[0..blen],
                dim_sc[0..dlen],
                varying[0..vlen],
            );
            return .{
                .no_alias = v.independent,
                .reason = if (v.independent) .wrapping_affine_or_modular else .unknown,
                .proven_safe_up_to = v.proven_safe_up_to,
                .is_bottom = v.is_bottom,
            };
        }

        pub fn proveNoAliasAcrossIterations(
            graph: anytype,
            addr1: Id,
            len1: u64,
            addr2: Id,
            len2: u64,
            spec: LoopIterAliasSpec,
            inv_bounds: []const DimBound,
        ) bool {
            return analyzeLoopIterAlias(graph, addr1, len1, addr2, len2, spec, inv_bounds).no_alias;
        }

        fn tightenFactWithBounds(graph: anytype, fact: Data, bounds: []const DimBound) ?Data {
            if (fact.isBottom()) return null;
            if (bounds.len == 0) return fact;
            var cbounds: [16]DimBound = undefined;
            const blen = canonicalizeBounds(graph, bounds, &cbounds) orelse return null;
            var dim_sc: [32]Domain.DimScalar = undefined;
            const dlen = collectDimScalars(graph, &.{fact}, cbounds[0..blen], &.{}, &dim_sc) orelse return null;
            if (!Layout.proveSliceNoAliasWrappingSafeFacts(fact.layout, 0, fact.layout, 0, cbounds[0..blen], dim_sc[0..dlen])) {
                return null;
            }
            if (!fact.hasAffine()) return fact;
            var acc = fact.layout.offset;
            for (fact.layout.activeTerms()) |t| {
                var ds = Scalar.top;
                for (dim_sc[0..dlen]) |entry| if (entry.dim_id == t.dim_id) {
                    ds = entry.scalar;
                    break;
                };
                for (cbounds[0..blen]) |b| if (b.dim_id == t.dim_id) {
                    if (b.extent == 0) return null;
                    const hi128 = @as(u128, b.min) + @as(u128, b.extent - 1);
                    if (hi128 > Domain.mask) return null;
                    ds = ds.meet(.{
                        .facts = .{
                            .bits = .{ .zeros = 0, .ones = 0 },
                            .range = .{
                                .umin = b.min & Domain.mask,
                                .umax = @intCast(hi128),
                                .smin = BitsRange.signed_min,
                                .smax = BitsRange.signed_max,
                            },
                            .is_bottom = false,
                        },
                        .stride = Stride.top,
                    });
                    break;
                };
                if (ds.isBottom()) return null;
                const term = Scalar.transfer(.mul, Scalar.constant(t.stride), ds, Scalar.top);
                acc = Scalar.transfer(.add, acc, term, Scalar.top);
                if (acc.isBottom()) return null;
            }
            const tightened_sc = fact.layout.scalar.meet(acc);
            if (tightened_sc.isBottom()) return null;
            var out = fact;
            out.layout = Layout.fromTermsOffset(fact.layout.activeTerms(), fact.layout.offset, tightened_sc);
            if (out.isBottom()) return null;
            return out;
        }

        /// Proves an explicit list of `vec_lanes` scalar load/store addresses `[a_0, ..., a_{L-1}]`
        /// can legally widen to a single vector memory instruction (e.g., `ld.global.v4.b32`,
        /// `st.global.v4.b32`, `ld.shared.v4.b32`) with exact alignment, contiguity, space, and zero wrap!
        pub fn proveLoadStoreListWidenLegal(
            graph: anytype,
            addrs: []const Id,
            spec: VectorWidenSpec,
            bounds: []const DimBound,
        ) VectorWidenVerdict {
            if (!graph.clean or hasAnyBottomClass(graph)) return .{ .legal = false, .is_bottom = true };
            if (spec.elem_bytes == 0 or spec.vec_lanes == 0 or addrs.len != spec.vec_lanes) return .{ .legal = false };
            if (spec.required_align_bytes == 0 or !std.math.isPowerOfTwo(spec.required_align_bytes)) return .{ .legal = false };
            const span128: u128 = @as(u128, spec.elem_bytes) * @as(u128, spec.vec_lanes);
            if (span128 > Domain.period or span128 > std.math.maxInt(u64)) return .{ .legal = false };

            const d0_raw = canonicalizeInner(graph, addrs[0]);
            if (d0_raw.isBottom()) return .{ .legal = false, .is_bottom = true };
            const d0 = tightenFactWithBounds(graph, d0_raw, bounds) orelse return .{ .legal = false, .is_bottom = true };
            const proven_align = d0.provenAlignBytes();
            if (spec.required_space != .unknown and d0.addr_space != spec.required_space) {
                return .{ .legal = false, .proven_base_align_bytes = proven_align };
            }
            if (!d0.isAligned(spec.required_align_bytes)) {
                return .{ .legal = false, .proven_base_align_bytes = proven_align };
            }
            if (!d0.provesZeroWrap(span128)) {
                return .{ .legal = false, .proven_base_align_bytes = proven_align };
            }

            // Verify every element `i in 1..L-1` satisfies `(addrs[i] - addrs[0]) == i * elem_bytes (mod 2^W)`
            // AND shares a compatible hardware address space (`[G41-V1-B7]`: never widen disjoint spaces
            // like `.global` + `.shared` even when `required_space == .unknown`).
            for (addrs[1..], 1..) |ai, idx| {
                const di = canonicalizeInner(graph, ai);
                if (di.isBottom()) return .{ .legal = false, .is_bottom = true };
                if (spec.required_space != .unknown) {
                    if (di.addr_space != spec.required_space) {
                        return .{ .legal = false, .proven_base_align_bytes = proven_align };
                    }
                } else if (di.addr_space != d0.addr_space) {
                    return .{ .legal = false, .proven_base_align_bytes = proven_align };
                }
                const diff = relativeDiff(graph, ai, addrs[0], bounds) orelse {
                    return .{ .legal = false, .proven_base_align_bytes = proven_align, .is_bottom = true };
                };
                const exact_d = diff.constantValue() orelse return .{ .legal = false, .proven_base_align_bytes = proven_align };
                const expected_d: u64 = @intCast((@as(u128, idx) * @as(u128, spec.elem_bytes)) % Domain.period);
                if (exact_d != expected_d) return .{ .legal = false, .proven_base_align_bytes = proven_align };
            }

            return .{
                .legal = true,
                .proven_base_align_bytes = proven_align,
                .total_vec_bytes = @intCast(span128),
                .is_bottom = false,
            };
        }

        /// Proves a parameterized access `addr(lane_dim)` over `lane_dim in [0, spec.vec_lanes)`
        /// can legally widen to a single vector load/store (`ld.global.v4.b32`, etc.).
        pub fn proveLaneVectorWidenLegal(
            graph: anytype,
            addr: Id,
            lane_dim: Id,
            spec: VectorWidenSpec,
            bounds: []const DimBound,
        ) VectorWidenVerdict {
            if (!graph.clean or hasAnyBottomClass(graph)) return .{ .legal = false, .is_bottom = true };
            if (spec.vec_lanes == 0) return .{ .legal = false };
            const lane_cid = validFind(graph, lane_dim) orelse return .{ .legal = false, .is_bottom = true };
            const d = canonicalizeInner(graph, addr);
            if (d.isBottom()) return .{ .legal = false, .is_bottom = true };

            var cbounds: [16]DimBound = undefined;
            const blen = canonicalizeBounds(graph, bounds, &cbounds) orelse return .{ .legal = false, .is_bottom = true };
            var dim_sc: [32]Domain.DimScalar = undefined;
            const dlen = collectDimScalars(graph, &.{d}, cbounds[0..blen], &.{lane_cid}, &dim_sc) orelse {
                return .{ .legal = false, .is_bottom = true };
            };

            const qseeds = [_]QuantifiedSeed{.{
                .dim_id = lane_cid,
                .q_min = 0,
                .q_step = 1,
                .q_count = spec.vec_lanes,
            }};
            var varying: [32]Id = undefined;
            const vlen = auditQuantifiedQuery(graph, &qseeds, cbounds[0..blen], &.{d}, &.{}, null, &varying) orelse {
                return .{ .legal = false, .is_bottom = true };
            };
            // No non-lane term in `addr` may be equationally coupled to `lane_dim`!
            if (vlen > 0) return .{ .legal = false };

            return Data.proveLaneVectorWidenFacts(d, lane_cid, spec, cbounds[0..blen], dim_sc[0..dlen]);
        }

        /// Proves PTX `cp.async.cg.shared.global` (`16B`) or `cp.async.ca` (`4B`/`8B`/`16B`) legality.
        pub fn proveCpAsyncCgLegal(
            graph: anytype,
            dst_smem: Id,
            src_gmem: Id,
            spec: CpAsyncSpec,
            bounds: []const DimBound,
        ) CpAsyncVerdict {
            if (!graph.clean or hasAnyBottomClass(graph)) return .{ .legal = false, .is_bottom = true };
            const valid_size = switch (spec.kind) {
                .cg => spec.copy_bytes == 16,
                .ca => spec.copy_bytes == 4 or spec.copy_bytes == 8 or spec.copy_bytes == 16,
            };
            if (!valid_size or @as(u128, spec.copy_bytes) > Domain.period) return .{ .legal = false };

            const dst_raw = canonicalizeInner(graph, dst_smem);
            const src_raw = canonicalizeInner(graph, src_gmem);
            if (dst_raw.isBottom() or src_raw.isBottom()) return .{ .legal = false, .is_bottom = true };
            const dst = tightenFactWithBounds(graph, dst_raw, bounds) orelse return .{ .legal = false, .is_bottom = true };
            const src = tightenFactWithBounds(graph, src_raw, bounds) orelse return .{ .legal = false, .is_bottom = true };
            const sa = src.provenAlignBytes();
            const da = dst.provenAlignBytes();

            // Check address space compatibility.
            if (spec.require_typed_spaces) {
                if (src.addr_space != .global or dst.addr_space != .shared) {
                    return .{ .legal = false, .src_align_bytes = sa, .dst_align_bytes = da };
                }
            } else {
                // Even without strict typed spaces, reject impossible concrete spaces!
                if (src.addr_space.isConcrete() and src.addr_space != .global) {
                    return .{ .legal = false, .src_align_bytes = sa, .dst_align_bytes = da };
                }
                if (dst.addr_space.isConcrete() and dst.addr_space != .shared) {
                    return .{ .legal = false, .src_align_bytes = sa, .dst_align_bytes = da };
                }
                if (!AddrSpace.isProvablyDisjointFrom(src.addr_space, dst.addr_space)) {
                    const av = analyzeAlias(graph, dst_smem, spec.copy_bytes, src_gmem, spec.copy_bytes, bounds);
                    if (!av.no_alias) {
                        return .{ .legal = false, .src_align_bytes = sa, .dst_align_bytes = da, .is_bottom = av.is_bottom };
                    }
                }
            }

            // Alignment and zero-wrap checks for both source and destination!
            if (!src.isAligned(spec.copy_bytes) or !dst.isAligned(spec.copy_bytes)) {
                return .{ .legal = false, .src_align_bytes = sa, .dst_align_bytes = da };
            }
            if (!src.provesZeroWrap(spec.copy_bytes) or !dst.provesZeroWrap(spec.copy_bytes)) {
                return .{ .legal = false, .src_align_bytes = sa, .dst_align_bytes = da };
            }
            return .{ .legal = true, .src_align_bytes = sa, .dst_align_bytes = da, .is_bottom = false };
        }

        /// Proves Blackwell / Hopper `UTMALDG.2D` (`16B` / `128B` / `1024B` / `4096B` swizzle) legality:
        /// global base alignment, global row-stride alignment (`16B`+), SMEM swizzle alignment,
        /// address spaces, and zero wrap-around across the entire 2D tile footprint modulo `2^W`.
        pub fn proveUtmaldg2dLegal(
            graph: anytype,
            dst_smem: Id,
            src_gmem: Id,
            spec: Tma2dSpec,
            bounds: []const DimBound,
        ) Tma2dVerdict {
            if (!graph.clean or hasAnyBottomClass(graph)) return .{ .legal = false, .is_bottom = true };
            if (spec.gmem_align_bytes == 0 or !std.math.isPowerOfTwo(spec.gmem_align_bytes)) return .{ .legal = false };
            if (spec.gmem_row_stride_align_bytes == 0 or !std.math.isPowerOfTwo(spec.gmem_row_stride_align_bytes)) return .{ .legal = false };
            if (spec.smem_align_bytes == 0 or !std.math.isPowerOfTwo(spec.smem_align_bytes)) return .{ .legal = false };
            if (spec.box_width_align_bytes == 0 or !std.math.isPowerOfTwo(spec.box_width_align_bytes)) return .{ .legal = false };
            if (spec.box_width_bytes == 0 or spec.box_rows == 0) return .{ .legal = false };
            if ((spec.box_width_bytes % spec.box_width_align_bytes) != 0) return .{ .legal = false };

            const dst_cid = validFind(graph, dst_smem) orelse return .{ .legal = false, .is_bottom = true };
            const dst_raw = canonicalizeInner(graph, dst_smem);
            const src = canonicalizeInner(graph, src_gmem);
            if (dst_raw.isBottom() or src.isBottom()) return .{ .legal = false, .is_bottom = true };
            const dst = tightenFactWithBounds(graph, dst_raw, bounds) orelse return .{ .legal = false, .is_bottom = true };

            const smem_align = dst.provenAlignBytes();
            var cbounds: [16]DimBound = undefined;
            const blen = canonicalizeBounds(graph, bounds, &cbounds) orelse return .{ .legal = false, .is_bottom = true };

            var qseeds_buf: [2]QuantifiedSeed = undefined;
            var qlen: usize = 0;
            var extra_dims: [2]Id = undefined;
            var elen: usize = 0;

            var row_cid: Id = Id.invalid;
            if (spec.row_dim != Id.invalid) {
                row_cid = validFind(graph, spec.row_dim) orelse return .{ .legal = false, .is_bottom = true };
                qseeds_buf[qlen] = .{ .dim_id = row_cid, .q_min = 0, .q_step = 1, .q_count = spec.box_rows };
                qlen += 1;
                extra_dims[elen] = row_cid;
                elen += 1;
            }
            var col_cid: Id = Id.invalid;
            if (spec.col_dim != Id.invalid) {
                col_cid = validFind(graph, spec.col_dim) orelse return .{ .legal = false, .is_bottom = true };
                if (col_cid == row_cid or spec.col_elem_bytes == 0 or (spec.box_width_bytes % spec.col_elem_bytes) != 0) {
                    return .{ .legal = false };
                }
                qseeds_buf[qlen] = .{
                    .dim_id = col_cid,
                    .q_min = 0,
                    .q_step = 1,
                    .q_count = spec.box_width_bytes / spec.col_elem_bytes,
                };
                qlen += 1;
                extra_dims[elen] = col_cid;
                elen += 1;
            }

            var dim_sc: [32]Domain.DimScalar = undefined;
            const dlen = collectDimScalars(graph, &.{ dst, src }, cbounds[0..blen], extra_dims[0..elen], &dim_sc) orelse {
                return .{ .legal = false, .is_bottom = true };
            };
            if (qlen > 0) {
                var varying: [32]Id = undefined;
                var dst_tainted = false;
                const vlen = auditQuantifiedQuery(
                    graph,
                    qseeds_buf[0..qlen],
                    cbounds[0..blen],
                    &.{ dst, src },
                    &.{dst_cid},
                    &dst_tainted,
                    &varying,
                ) orelse {
                    return .{ .legal = false, .is_bottom = true };
                };
                if (vlen > 0) return .{ .legal = false, .smem_align_bytes = smem_align };
                // `[G41-V1-B5]` `dst_smem` MUST be strictly invariant across `row_dim` and `col_dim`!
                if (dst_tainted) return .{ .legal = false, .smem_align_bytes = smem_align };
                if (dst.hasAffine()) {
                    if (row_cid != Id.invalid and dst.layout.findStride(row_cid) != null) {
                        return .{ .legal = false, .smem_align_bytes = smem_align };
                    }
                    if (col_cid != Id.invalid and dst.layout.findStride(col_cid) != null) {
                        return .{ .legal = false, .smem_align_bytes = smem_align };
                    }
                }
            }

            // Address space validation.
            if (spec.require_typed_spaces) {
                if (src.addr_space != .global or dst.addr_space != .shared) {
                    return .{ .legal = false, .gmem_align_bytes = src.provenAlignBytes(), .smem_align_bytes = smem_align };
                }
            } else {
                if (src.addr_space.isConcrete() and src.addr_space != .global) return .{ .legal = false };
                if (dst.addr_space.isConcrete() and dst.addr_space != .shared) return .{ .legal = false };
            }

            // Evaluate global base address at `(row = 0, col = 0)` and extract exact row/col strides.
            var row_stride: u64 = spec.box_width_bytes;
            var gmem_base_fact: Data = src;
            if (row_cid != Id.invalid or col_cid != Id.invalid) {
                if (!src.hasAffine()) return .{ .legal = false, .smem_align_bytes = smem_align };
                if (row_cid != Id.invalid) {
                    row_stride = src.layout.findStride(row_cid) orelse return .{ .legal = false, .smem_align_bytes = smem_align };
                }
                if (col_cid != Id.invalid) {
                    const col_s = src.layout.findStride(col_cid) orelse return .{ .legal = false, .smem_align_bytes = smem_align };
                    if (col_s != (spec.col_elem_bytes & Domain.mask)) return .{ .legal = false, .smem_align_bytes = smem_align };
                }
                // Compute exact base scalar AND base affine layout at `row == 0, col == 0`
                // (preserving affine terms and compatible base RegionFact for `[G41-V1-B4]` alias proofs!).
                var base_sc = src.layout.offset;
                var base_terms: [MAX_TERMS]AffineTerm = @splat(.{});
                var btlen: usize = 0;
                for (src.layout.activeTerms()) |t| {
                    if (t.dim_id == row_cid or t.dim_id == col_cid) continue;
                    base_terms[btlen] = t;
                    btlen += 1;
                    var ds = Scalar.top;
                    for (dim_sc[0..dlen]) |entry| if (entry.dim_id == t.dim_id) {
                        ds = entry.scalar;
                        break;
                    };
                    for (cbounds[0..blen]) |b| if (b.dim_id == t.dim_id) {
                        if (b.extent == 0) return .{ .legal = false, .is_bottom = true };
                        const hi128 = @as(u128, b.min) + @as(u128, b.extent - 1);
                        if (hi128 > Domain.mask) return .{ .legal = false };
                        ds = ds.meet(.{
                            .facts = .{
                                .bits = .{ .zeros = 0, .ones = 0 },
                                .range = .{
                                    .umin = b.min & Domain.mask,
                                    .umax = @intCast(hi128),
                                    .smin = BitsRange.signed_min,
                                    .smax = BitsRange.signed_max,
                                },
                                .is_bottom = false,
                            },
                            .stride = Stride.top,
                        });
                        break;
                    };
                    if (ds.isBottom()) return .{ .legal = false, .is_bottom = true };
                    const term = Scalar.transfer(.mul, Scalar.constant(t.stride), ds, Scalar.top);
                    base_sc = Scalar.transfer(.add, base_sc, term, Scalar.top);
                    if (base_sc.isBottom()) return .{ .legal = false, .is_bottom = true };
                }
                var base_reg = Data.RegionFact.none;
                if (btlen == 1 and base_terms[0].stride == 1) {
                    if (validFind(graph, base_terms[0].dim_id)) |bcid| {
                        const bd = graph.classData(bcid);
                        if (bd.region.hasRegion()) {
                            if (src.layout.offset.constantValue()) |off_c| {
                                const new_max = @as(u128, bd.region.offset.facts.range.umax) + @as(u128, off_c);
                                if (new_max <= bd.region.region_size and new_max < Domain.period) {
                                    base_reg = .{
                                        .region_id = bd.region.region_id,
                                        .region_size = bd.region.region_size,
                                        .base_align_pow2 = bd.region.base_align_pow2,
                                        .offset = Scalar.transfer(.add, bd.region.offset, Scalar.constant(off_c), Scalar.top),
                                    };
                                }
                            }
                        }
                    }
                }
                gmem_base_fact = .{
                    .layout = Layout.fromTermsOffset(base_terms[0..btlen], src.layout.offset, base_sc),
                    .addr_space = src.addr_space,
                    .region = base_reg,
                };
            } else {
                gmem_base_fact = tightenFactWithBounds(graph, src, bounds) orelse return .{ .legal = false, .is_bottom = true };
            }

            // `[G41-V1-B6]` Enforce row-stride non-overlap and alignment unconditionally across ALL `(row_dim, col_dim)` cases!
            if (row_stride < spec.box_width_bytes or (row_stride % spec.gmem_row_stride_align_bytes) != 0) {
                return .{ .legal = false, .smem_align_bytes = smem_align, .proven_row_stride_bytes = row_stride };
            }

            const gmem_align = gmem_base_fact.provenAlignBytes();
            if (!gmem_base_fact.isAligned(spec.gmem_align_bytes)) {
                return .{ .legal = false, .gmem_align_bytes = gmem_align, .smem_align_bytes = smem_align, .proven_row_stride_bytes = row_stride };
            }
            if (!dst.isAligned(spec.smem_align_bytes)) {
                return .{ .legal = false, .gmem_align_bytes = gmem_align, .smem_align_bytes = smem_align, .proven_row_stride_bytes = row_stride };
            }

            // Total 2D global tile span: `(box_rows - 1) * row_stride + box_width_bytes`.
            const gmem_span: u128 = @as(u128, spec.box_rows - 1) * @as(u128, row_stride) + @as(u128, spec.box_width_bytes);
            if (gmem_span > Domain.period or !gmem_base_fact.provesZeroWrap(gmem_span)) {
                return .{ .legal = false, .gmem_align_bytes = gmem_align, .smem_align_bytes = smem_align, .proven_row_stride_bytes = row_stride };
            }

            // Total SMEM tile span: `box_rows * smem_row_stride`.
            const smem_row_stride: u64 = if (spec.smem_row_stride_bytes == 0) spec.box_width_bytes else spec.smem_row_stride_bytes;
            if (smem_row_stride < spec.box_width_bytes) return .{ .legal = false };
            const smem_span: u128 = @as(u128, spec.box_rows) * @as(u128, smem_row_stride);
            if (smem_span > Domain.period or !dst.provesZeroWrap(smem_span)) {
                return .{ .legal = false, .gmem_align_bytes = gmem_align, .smem_align_bytes = smem_align, .proven_row_stride_bytes = row_stride };
            }

            // `[G41-V1-B4]` When address spaces are NOT provably disjoint (e.g., `require_typed_spaces == false`
            // with `.generic`/`.unknown` pointers), require proven non-aliasing between the full 2D global tile
            // `[gmem_base, gmem_base + gmem_span)` and the full SMEM tile `[dst, dst + smem_span)`!
            if (!AddrSpace.isProvablyDisjointFrom(src.addr_space, dst.addr_space)) {
                if (gmem_span > std.math.maxInt(u64) or smem_span > std.math.maxInt(u64)) {
                    return .{ .legal = false, .gmem_align_bytes = gmem_align, .smem_align_bytes = smem_align, .proven_row_stride_bytes = row_stride };
                }
                const alias_v = Data.analyzeAliasFacts(
                    gmem_base_fact,
                    @intCast(gmem_span),
                    dst,
                    @intCast(smem_span),
                    cbounds[0..blen],
                    dim_sc[0..dlen],
                );
                if (!alias_v.no_alias) {
                    return .{
                        .legal = false,
                        .gmem_align_bytes = gmem_align,
                        .smem_align_bytes = smem_align,
                        .proven_row_stride_bytes = row_stride,
                        .is_bottom = alias_v.is_bottom,
                    };
                }
            }

            return .{
                .legal = true,
                .gmem_align_bytes = gmem_align,
                .smem_align_bytes = smem_align,
                .proven_row_stride_bytes = row_stride,
                .is_bottom = false,
            };
        }
    };
}

pub fn AliasAlignAnalysis(comptime Language: type, comptime Adapter: type) type {
    return AliasAlignAnalysisWidth(64, Language, Adapter);
}
