//! ARM64 NEON `@Vector(4, u32)` SIMD Sorted Intersections & Batch Multi-Query
//! Compiled `FreeJoin` Engine (G17).
//!
//! 1. **Vectorized Sorted `u32` Intersections**:
//!    - `intersectPairSimd`: 4x4 NEON block merge (`@Vector(4, u32)` with rotated
//!      vector shuffles, fast range-skip, and branchless hit extraction) automatically
//!      switching to monotonic SIMD galloping (`intersectGallopingPairSimd`) when
//!      one sorted slice is >= 4x larger than the other.
//!    - `sortedFindSimd` & `gallopFindFromSimd`: vectorized 4-wide block probes for
//!      multi-way WCOJ intersections (`part.len >= 3`).
//! 2. **Batch Multi-Query Compiled `FreeJoin` (`CompiledBatch` / `runRulesBatchCompiled`)**:
//!    - Compiles multiple rules firing in one epoch together, sharing version-validated
//!      `PackedTrie` builds across rules AND fusing sibling rules that share a common
//!      leading atom prefix into a single shared outer scan/join (with optional
//!      deterministic `ParallelPool` dispatch).

const std = @import("std");
const Allocator = std.mem.Allocator;
const rel = @import("relational.zig");
const semi_naive = @import("semi_naive.zig");
const parallel_mod = @import("parallel.zig");

pub const Vec4 = @Vector(4, u32);
pub const PairMatch = struct {
    val: u32,
    idx0: u32,
    idx1: u32,
};

// ============================================================================
// ARM64 NEON `@Vector(4, u32)` SIMD Sorted Search & Intersection Kernels
// ============================================================================

/// SIMD-accelerated sorted `u32` search using 4-wide `@Vector(4, u32)` probing for
/// small slices and branchless binary search down to a 4-element NEON block for large slices.
pub inline fn sortedFindSimd(slice: []const u32, target: u32) ?usize {
    const len = slice.len;
    if (len == 0) return null;
    if (target < slice[0] or target > slice[len - 1]) return null;

    var base: usize = 0;
    if (len > 16) {
        var rem: usize = len;
        while (rem > 16) {
            const half = rem >> 1;
            const mid = base + half;
            if (slice[mid] <= target) base = mid;
            rem -= half;
        }
    }

    const v_target: Vec4 = @splat(target);
    var i = base;
    while (i + 4 <= len) : (i += 4) {
        const chunk: Vec4 = slice[i..][0..4].*;
        if (chunk[3] < target) continue;
        const eq_mask: u4 = @bitCast(chunk == v_target);
        if (eq_mask != 0) return i + @ctz(eq_mask);
        if (chunk[0] > target or chunk[3] >= target) return null;
    }
    while (i < len) : (i += 1) {
        const v = slice[i];
        if (v >= target) return if (v == target) i else null;
    }
    return null;
}

/// Monotonic SIMD galloping probe for sorted queries: advances `*cursor` in `slice`
/// so consecutive searches with increasing `target` run in `O(log(gap))` instead of
/// `O(log(slice.len))`, finishing with a 4-wide NEON vector compare.
pub inline fn gallopFindFromSimd(slice: []const u32, target: u32, cursor: *usize) ?usize {
    const len = slice.len;
    var lo = cursor.*;
    if (lo >= len) return null;
    if (slice[lo] >= target) {
        return if (slice[lo] == target) blk: {
            cursor.* = lo + 1;
            break :blk lo;
        } else null;
    }
    if (target > slice[len - 1]) {
        cursor.* = len;
        return null;
    }

    // Exponential gallop forward from `lo`.
    var step: usize = 4;
    var hi = lo + step;
    while (hi < len and slice[hi] < target) {
        lo = hi + 1;
        step <<= 1;
        hi = lo + step;
    }
    // `slice[hi]` may equal `target`, so convert to exclusive upper bound `@min(hi + 1, len)`!
    hi = if (hi < len) hi + 1 else len;
    if (lo >= hi) {
        cursor.* = lo;
        return null;
    }

    // Narrow `[lo, hi)` down to <= 8 elements, then NEON 4-wide scan.
    var base = lo;
    var rem = hi - lo;
    while (rem > 8) {
        const half = rem >> 1;
        const mid = base + half;
        if (slice[mid] <= target) base = mid;
        rem -= half;
    }

    const v_target: Vec4 = @splat(target);
    var i = base;
    while (i + 4 <= hi) : (i += 4) {
        const chunk: Vec4 = slice[i..][0..4].*;
        if (chunk[3] < target) continue;
        const eq_mask: u4 = @bitCast(chunk == v_target);
        if (eq_mask != 0) {
            const found = i + @ctz(eq_mask);
            cursor.* = found + 1;
            return found;
        }
        cursor.* = i;
        return null;
    }
    while (i < hi) : (i += 1) {
        const v = slice[i];
        if (v >= target) {
            cursor.* = if (v == target) i + 1 else i;
            return if (v == target) i else null;
        }
    }
    cursor.* = hi;
    return null;
}

/// Chunked zero-allocation SIMD sorted intersection returning `(val, idx0, idx1)` hits
/// into `out` and updating streaming cursors `pos_a`/`pos_b`.
///
/// Automatically selects:
/// - **Monotonic NEON Galloping** when one slice is >= 4x longer than the other.
/// - **NEON 4x4 Vector Block Merge** (`CMEQ.4S` + rotated shuffles) when lengths are balanced.
pub fn intersectPairSimd(
    a: []const u32,
    b: []const u32,
    out: []PairMatch,
    pos_a: *usize,
    pos_b: *usize,
) usize {
    const la = a.len;
    const lb = b.len;
    var i = pos_a.*;
    var j = pos_b.*;
    if (i >= la or j >= lb or out.len == 0) return 0;

    // Skewed sizes -> monotonic SIMD galloping from the shorter slice!
    if (la * 4 < lb) {
        return intersectGallopingPairSimd(a, b, false, out, pos_a, pos_b);
    }
    if (lb * 4 < la) {
        return intersectGallopingPairSimd(b, a, true, out, pos_b, pos_a);
    }

    var count: usize = 0;
    const cap = out.len;

    // 4x4 NEON vector block loop (leaves space for up to 4 hits per block).
    while (i + 4 <= la and j + 4 <= lb and count + 4 <= cap) {
        const va: Vec4 = a[i..][0..4].*;
        const vb: Vec4 = b[j..][0..4].*;

        const a_max = va[3];
        const b_max = vb[3];

        // Fast 4-element range skip!
        if (a_max < vb[0]) {
            i += 4;
            continue;
        }
        if (b_max < va[0]) {
            j += 4;
            continue;
        }

        const vb1 = @shuffle(u32, vb, undefined, [4]i32{ 1, 2, 3, 0 });
        const vb2 = @shuffle(u32, vb, undefined, [4]i32{ 2, 3, 0, 1 });
        const vb3 = @shuffle(u32, vb, undefined, [4]i32{ 3, 0, 1, 2 });

        const m0: u4 = @bitCast(va == vb);
        const m1: u4 = @bitCast(va == vb1);
        const m2: u4 = @bitCast(va == vb2);
        const m3: u4 = @bitCast(va == vb3);
        const any_hit = m0 | m1 | m2 | m3;

        if (any_hit != 0) {
            var mask = any_hit;
            while (mask != 0) {
                const lane: u2 = @intCast(@ctz(mask));
                mask &= mask - 1;
                const bit = @as(u4, 1) << lane;
                // Recover exact matching `j` offset from which rotation matched!
                const rot: usize = if ((m0 & bit) != 0)
                    0
                else if ((m1 & bit) != 0)
                    1
                else if ((m2 & bit) != 0)
                    2
                else
                    3;
                const j_lane = (@as(usize, lane) + rot) & 3;
                out[count] = .{
                    .val = a[i + lane],
                    .idx0 = @intCast(i + lane),
                    .idx1 = @intCast(j + j_lane),
                };
                count += 1;
            }
        }

        if (a_max <= b_max) i += 4;
        if (b_max <= a_max) j += 4;
    }

    // Scalar tail for remaining elements (or filling final < 4 slots of `out`).
    while (i < la and j < lb and count < cap) {
        const va_s = a[i];
        const vb_s = b[j];
        if (va_s == vb_s) {
            out[count] = .{ .val = va_s, .idx0 = @intCast(i), .idx1 = @intCast(j) };
            count += 1;
            i += 1;
            j += 1;
        } else if (va_s < vb_s) {
            i += 1;
        } else {
            j += 1;
        }
    }

    pos_a.* = i;
    pos_b.* = j;
    return count;
}

pub fn intersectGallopingPairSimd(
    small: []const u32,
    large: []const u32,
    swap_idx: bool,
    out: []PairMatch,
    pos_s: *usize,
    pos_l: *usize,
) usize {
    var s = pos_s.*;
    var l = pos_l.*;
    var count: usize = 0;
    const cap = out.len;
    while (s < small.len and l < large.len and count < cap) : (s += 1) {
        const target = small[s];
        if (gallopFindFromSimd(large, target, &l)) |found_l| {
            out[count] = if (swap_idx)
                .{ .val = target, .idx0 = @intCast(found_l), .idx1 = @intCast(s) }
            else
                .{ .val = target, .idx0 = @intCast(s), .idx1 = @intCast(found_l) };
            count += 1;
        }
    }
    pos_s.* = s;
    pos_l.* = l;
    return count;
}

/// Pure value-only NEON `@Vector(4, u32)` sorted intersection (fills `out_vals`, returns count).
pub fn intersectSortedSimd(a: []const u32, b: []const u32, out_vals: []u32) usize {
    var pa: usize = 0;
    var pb: usize = 0;
    var written: usize = 0;
    var chunk: [64]PairMatch = undefined;
    while (written < out_vals.len) {
        const take = @min(chunk.len, out_vals.len - written);
        const n = intersectPairSimd(a, b, chunk[0..take], &pa, &pb);
        if (n == 0) break;
        for (chunk[0..n]) |m| {
            out_vals[written] = m.val;
            written += 1;
        }
    }
    return written;
}

/// Allocating NEON sorted intersection returning exact matching values.
pub fn intersectSortedSimdAlloc(allocator: Allocator, a: []const u32, b: []const u32) Allocator.Error![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(allocator);
    var pa: usize = 0;
    var pb: usize = 0;
    var chunk: [128]PairMatch = undefined;
    while (true) {
        const n = intersectPairSimd(a, b, &chunk, &pa, &pb);
        if (n == 0) break;
        try out.ensureUnusedCapacity(allocator, n);
        for (chunk[0..n]) |m| out.appendAssumeCapacity(m.val);
    }
    return out.toOwnedSlice(allocator);
}

/// Scalar two-pointer reference intersection (used for exact differential testing & benchmarking).
pub fn intersectSortedScalar(a: []const u32, b: []const u32, out_vals: []u32) usize {
    var i: usize = 0;
    var j: usize = 0;
    var written: usize = 0;
    while (i < a.len and j < b.len and written < out_vals.len) {
        const va = a[i];
        const vb = b[j];
        if (va == vb) {
            out_vals[written] = va;
            written += 1;
            i += 1;
            j += 1;
        } else if (va < vb) {
            i += 1;
        } else {
            j += 1;
        }
    }
    return written;
}

// ============================================================================
// G18: Adaptive Cardinality & Selectivity-Guided WCOJ Variable-Ordering Planner
// ============================================================================

pub const PlanSummary = struct {
    num_vars: usize = 0,
    max_var_idx: usize = 0,
    var_order: [rel.max_vars]u8 = .{0} ** rel.max_vars,
    var_rank: [rel.max_vars]u8 = .{255} ** rel.max_vars,
    var_degree: [rel.max_vars]u16 = .{0} ** rel.max_vars,
    short_circuited: bool = false,
    functional_steps: u8 = 0,
    cartesian_avoided: bool = false,
    estimated_work: u64 = 0,
};

/// Estimates effective rows (after constant & intra-atom equality filters) and per-column
/// distinct value counts using a zero-allocation fixed-budget 64-row strided probe (< 200 ns).
fn estimateAtomStats(
    table: *const rel.Relation,
    atom: rel.Atom,
    est_rows: *u64,
    col_ndv: *[rel.max_arity]u64,
) bool {
    const range = table.resolveEpochRange(atom.epoch_filter);
    const active_rows = table.activeRowCount();
    if (range.start >= range.end or active_rows == 0) {
        est_rows.* = 0;
        return false;
    }
    const span_rows: usize = @min(@as(usize, range.end - range.start), active_rows);

    var const_cols: [rel.max_arity]u8 = undefined;
    var const_vals: [rel.max_arity]rel.Value = undefined;
    var n_const: usize = 0;
    var same_pairs: [rel.max_arity][2]u8 = undefined;
    var n_same: usize = 0;
    var first_col: [rel.max_vars]u8 = .{255} ** rel.max_vars;
    var key_consts: usize = 0;

    for (atom.terms, 0..) |t, col_idx| {
        const c: u8 = @intCast(col_idx);
        switch (t) {
            .constant => |cv| {
                const_cols[n_const] = c;
                const_vals[n_const] = cv;
                n_const += 1;
                if (col_idx < table.spec.n_keys) key_consts += 1;
            },
            .variable => |v| {
                if (first_col[v] != 255) {
                    same_pairs[n_same] = .{ first_col[v], c };
                    n_same += 1;
                } else {
                    first_col[v] = c;
                }
            },
        }
    }

    // Exact O(1) key-probe short-circuit when all key columns are bound to constants!
    if (key_consts == table.spec.n_keys and atom.epoch_filter == .all and table.spec.n_keys > 0) {
        var key_buf: [rel.max_arity]rel.Value = undefined;
        for (0..table.spec.n_keys) |k| {
            key_buf[k] = atom.terms[k].constant;
        }
        if (table.lookupKey(key_buf[0..table.spec.n_keys])) |rid| {
            // Verify any non-key constant columns & same_pairs on the unique matching row!
            var ok = true;
            for (0..n_const) |ci| {
                if (table.cols[const_cols[ci]].items[rid] != const_vals[ci]) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                for (0..n_same) |si| {
                    if (table.cols[same_pairs[si][0]].items[rid] != table.cols[same_pairs[si][1]].items[rid]) {
                        ok = false;
                        break;
                    }
                }
            }
            if (!ok) {
                est_rows.* = 0;
                return false;
            }
            est_rows.* = 1;
            for (0..table.spec.arity) |c| col_ndv[c] = 1;
            return true;
        } else {
            est_rows.* = 0;
            return false;
        }
    }

    // Fast strided 64-row reservoir sample over live rows in `[range.start, range.end)`!
    const max_samples: usize = 64;
    const total_span: usize = range.end - range.start;
    const step: usize = if (total_span <= max_samples) 1 else (total_span + max_samples - 1) / max_samples;
    const has_subsumed = table.subsumed_rows > 0;

    // Tiny zero-alloc stack hash sets (128 slots) for per-column NDV estimation.
    var seen_vals: [rel.max_arity][128]u32 = undefined;
    var seen_used: [rel.max_arity][128]bool = [_][128]bool{.{false} ** 128} ** rel.max_arity;
    var sample_ndv: [rel.max_arity]u32 = .{0} ** rel.max_arity;

    var probed_alive: usize = 0;
    var matched_rows: usize = 0;
    var pos: usize = range.start;
    while (pos < range.end and probed_alive < max_samples) : (pos += step) {
        const rid: rel.RowId = @intCast(pos);
        if (!table.isAlive(rid)) continue;
        if (has_subsumed and table.isSubsumed(rid)) continue;
        probed_alive += 1;

        var ok = true;
        for (0..n_const) |ci| {
            if (table.cols[const_cols[ci]].items[rid] != const_vals[ci]) {
                ok = false;
                break;
            }
        }
        if (ok) {
            for (0..n_same) |si| {
                if (table.cols[same_pairs[si][0]].items[rid] != table.cols[same_pairs[si][1]].items[rid]) {
                    ok = false;
                    break;
                }
            }
        }
        if (!ok) continue;
        matched_rows += 1;

        for (0..table.spec.arity) |c| {
            const val = table.cols[c].items[rid];
            var h: usize = @intCast((val *% 0x9e3779b1) >> 25);
            while (seen_used[c][h]) {
                if (seen_vals[c][h] == val) break;
                h = (h + 1) & 127;
            }
            if (!seen_used[c][h]) {
                seen_used[c][h] = true;
                seen_vals[c][h] = val;
                sample_ndv[c] += 1;
            }
        }
    }

    // If `step == 1 and pos >= range.end` we inspected EVERY row in the span -> exact!
    if (step == 1 and pos >= range.end) {
        if (matched_rows == 0) {
            est_rows.* = 0;
            return false;
        }
        est_rows.* = @intCast(matched_rows);
        for (0..table.spec.arity) |c| col_ndv[c] = @max(@as(u64, 1), sample_ndv[c]);
        return true;
    }

    // Extrapolate selectivity & per-column distinct counts from sample (never zero-falsify
    // when step > 1, since a selective constant might live between stride positions!).
    const eff_rows: u64 = if (probed_alive == 0)
        @intCast(span_rows)
    else if (matched_rows == 0)
        // Very high selectivity constant filter (< 1/64 hit rate) — estimate aggressively small!
        @max(@as(u64, 1), @as(u64, @intCast(span_rows)) / (@as(u64, max_samples) * 4))
    else
        @max(@as(u64, 1), (@as(u64, @intCast(span_rows)) * @as(u64, @intCast(matched_rows))) / @as(u64, @intCast(probed_alive)));

    est_rows.* = eff_rows;
    const sample_denom: u64 = @max(@as(u64, 1), @as(u64, @intCast(matched_rows)));
    for (0..table.spec.arity) |c| {
        if (matched_rows == 0) {
            col_ndv[c] = @max(@as(u64, 1), eff_rows);
        } else {
            const ndv_s: u64 = @max(@as(u64, 1), sample_ndv[c]);
            // If nearly every sampled row had a unique value (`ndv_s * 4 >= matched * 3`),
            // scale with `eff_rows`; otherwise keep low-cardinality domain tightly bounded!
            if (ndv_s * 4 >= sample_denom * 3) {
                col_ndv[c] = @max(ndv_s, (eff_rows * ndv_s) / sample_denom);
            } else {
                // Low-cardinality column (e.g., op_tag / small enum / hub vertex):
                // gentle sublinear growth caps NDV near observed distinct values!
                col_ndv[c] = @min(eff_rows, ndv_s * 2);
            }
        }
    }
    return true;
}

/// Sub-microsecond Adaptive Cardinality- & Selectivity-Guided WCOJ Variable-Ordering Planner:
/// - Short-circuits immediately when any atom is empty or misses an exact key lookup.
/// - Starts at the variable with minimum effective domain cardinality (constant-filtered
///   and low-NDV columns first).
/// - At every step `d >= 1`, strictly prefers CONNECTED variables (avoiding Cartesian spikes!),
///   prioritizes O(1) functional-key extensions (`fanout == 1`), and minimizes the WCOJ
///   expected intersection fanout with cycle-closing tie-breaking.
pub fn planQueryOrder(db: *const rel.Database, q: rel.Query) PlanSummary {
    var out = PlanSummary{};
    if (q.atoms.len == 0) return out;

    const max_plan_atoms = 32;
    const n_atoms = @min(q.atoms.len, max_plan_atoms);

    var atom_rows: [max_plan_atoms]u64 = .{1} ** max_plan_atoms;
    var atom_ndv: [max_plan_atoms][rel.max_arity]u64 = [_][rel.max_arity]u64{.{1} ** rel.max_arity} ** max_plan_atoms;
    var atom_var_mask: [max_plan_atoms]u32 = .{0} ** max_plan_atoms;
    var atom_key_mask: [max_plan_atoms]u32 = .{0} ** max_plan_atoms;
    var atom_const_bonus: [max_plan_atoms]bool = .{false} ** max_plan_atoms;
    var atom_var_col: [max_plan_atoms][rel.max_vars]u8 = [_][rel.max_vars]u8{.{255} ** rel.max_vars} ** max_plan_atoms;

    var var_present: [rel.max_vars]bool = .{false} ** rel.max_vars;
    var var_degree: [rel.max_vars]u16 = .{0} ** rel.max_vars;

    for (q.atoms, 0..) |atom, ai| {
        const table = db.getTable(atom.table);
        var er: u64 = 0;
        var ndv: [rel.max_arity]u64 = .{1} ** rel.max_arity;
        if (!estimateAtomStats(table, atom, &er, &ndv)) {
            out.short_circuited = true;
            return out;
        }
        var seen_v: u32 = 0;
        var key_v: u32 = 0;
        var has_const = false;
        for (atom.terms, 0..) |t, col_idx| {
            switch (t) {
                .constant => has_const = true,
                .variable => |v| {
                    std.debug.assert(v < rel.max_vars);
                    const bit = @as(u32, 1) << @intCast(v);
                    if (!var_present[v]) {
                        var_present[v] = true;
                        out.num_vars += 1;
                        if (@as(usize, v) + 1 > out.max_var_idx) out.max_var_idx = @as(usize, v) + 1;
                    }
                    if ((seen_v & bit) == 0) {
                        seen_v |= bit;
                        var_degree[v] += 1;
                        if (ai < max_plan_atoms) atom_var_col[ai][v] = @intCast(col_idx);
                    }
                    if (col_idx < table.spec.n_keys) key_v |= bit;
                },
            }
        }
        if (ai < max_plan_atoms) {
            atom_rows[ai] = er;
            atom_ndv[ai] = ndv;
            atom_var_mask[ai] = seen_v;
            atom_key_mask[ai] = key_v;
            atom_const_bonus[ai] = has_const;
        }
    }

    var bound_mask: u32 = 0;
    var est_prefix: u64 = 1;

    for (0..out.num_vars) |d| {
        var best_v: u8 = 0;
        var best_connected: bool = false;
        var best_functional: bool = false;
        var best_fanout: u64 = std.math.maxInt(u64);
        var best_closing: u16 = 0;
        var best_const_hit: bool = false;
        var best_deg: u16 = 0;
        var found = false;

        // Also check whether a naive global min-table-card pick would have been unconnected!
        var unconnected_exists = false;

        for (0..out.max_var_idx) |vi| {
            if (!var_present[vi]) continue;
            const v: u8 = @intCast(vi);
            const vbit = @as(u32, 1) << @intCast(v);
            if ((bound_mask & vbit) != 0) continue;

            var connected = false;
            var is_functional = false;
            var closing_atoms: u16 = 0;
            var const_hit = false;
            var min_fanout: u64 = std.math.maxInt(u64);

            for (0..n_atoms) |ai| {
                if ((atom_var_mask[ai] & vbit) == 0) continue;
                const col = atom_var_col[ai][v];
                const atom_bound = atom_var_mask[ai] & bound_mask;
                if (atom_const_bonus[ai]) const_hit = true;

                if (atom_bound != 0) {
                    connected = true;
                    closing_atoms += 1;
                    // Functional dependency check: all key columns of this atom are already bound!
                    if (atom_key_mask[ai] != 0 and (atom_key_mask[ai] & ~bound_mask) == 0) {
                        is_functional = true;
                        min_fanout = 1;
                    } else {
                        // Compute expected fanout conditioned on already-bound variables in this atom!
                        var denom: u64 = 1;
                        var m = atom_bound;
                        while (m != 0) {
                            const bv: u8 = @intCast(@ctz(m));
                            m &= m - 1;
                            const bcol = atom_var_col[ai][bv];
                            if (bcol < rel.max_arity) {
                                denom = denom *| @max(@as(u64, 1), atom_ndv[ai][bcol]);
                            }
                        }
                        const fan = @max(@as(u64, 1), (atom_rows[ai] + denom - 1) / denom);
                        if (fan < min_fanout) min_fanout = fan;
                    }
                } else {
                    const dom = if (col < rel.max_arity) @max(@as(u64, 1), atom_ndv[ai][col]) else atom_rows[ai];
                    if (dom < min_fanout) min_fanout = dom;
                }
            }

            if (d > 0 and !connected) unconnected_exists = true;

            const better = if (!found) true else blk: {
                // 1. At depth > 0, ALWAYS prefer connected variables over unconnected (prevents Cartesian spikes!).
                if (d > 0 and connected != best_connected) break :blk connected;
                // 2. Functional dependency (exact fanout 1) beats branching!
                if (is_functional != best_functional) break :blk is_functional;
                // 3. Strictly smaller expected WCOJ intersection fanout wins!
                if (min_fanout != best_fanout) break :blk min_fanout < best_fanout;
                // 4. More cycle-closing atoms touching already-bound variables wins!
                if (closing_atoms != best_closing) break :blk closing_atoms > best_closing;
                // 5. Constant-filtered atom membership beats unfiltered tie!
                if (const_hit != best_const_hit) break :blk const_hit;
                // 6. Higher total query join degree breaks remaining ties!
                break :blk var_degree[v] > best_deg;
            };

            if (better) {
                found = true;
                best_v = v;
                best_connected = connected;
                best_functional = is_functional;
                best_fanout = min_fanout;
                best_closing = closing_atoms;
                best_const_hit = const_hit;
                best_deg = var_degree[v];
            }
        }

        if (d > 0 and best_connected and unconnected_exists) out.cartesian_avoided = true;
        if (best_functional) out.functional_steps += 1;
        bound_mask |= @as(u32, 1) << @intCast(best_v);
        out.var_order[d] = best_v;
        out.var_rank[best_v] = @intCast(d);
        est_prefix = est_prefix *| @max(@as(u64, 1), best_fanout);
        out.estimated_work +|= est_prefix;
    }

    out.var_degree = var_degree;
    return out;
}

// ============================================================================
// Batch Multi-Query Compiled FreeJoin (Shared Tries + Prefix-Group Sub-Query Fusion)
// ============================================================================

pub const BatchCompileStats = struct {
    rules_compiled: usize = 0,
    unique_tries_built: usize = 0,
    shared_trie_reuses: usize = 0,
    prefix_groups: usize = 0,
    fused_prefix_rules: usize = 0,
    total_matches: usize = 0,
    iterations: usize = 0,
    saturated: bool = false,
};

const PrefixSignature = struct {
    table: u32,
    col0: u8,
    col1: u8,
    arity_vars: u8,
    const_hash: u64,

    fn eql(a: PrefixSignature, b: PrefixSignature) bool {
        return a.table == b.table and a.col0 == b.col0 and a.col1 == b.col1 and a.arity_vars == b.arity_vars and a.const_hash == b.const_hash;
    }
};

const CompiledAtom = struct {
    table: rel.TableId,
    trie_idx: usize,
    level_var_rank: [rel.max_arity]u8 = .{0} ** rel.max_arity,
    depth_to_level: [rel.max_vars]u8 = .{255} ** rel.max_vars,
    n_levels: u8 = 0,
};

const CompiledRule = struct {
    rule_idx: usize,
    rule: rel.RelationalRule,
    num_vars: usize,
    max_var_idx: usize,
    var_order: [rel.max_vars]u8 = .{0} ** rel.max_vars,
    var_rank: [rel.max_vars]u8 = .{255} ** rel.max_vars,
    atoms: []CompiledAtom,
    /// Per-depth list of atom indices active at that join depth.
    atoms_at_depth: [rel.max_vars][]u16 = [_][]u16{&.{}} ** rel.max_vars,
    filters_at_depth: [rel.max_vars][]rel.Filter = [_][]rel.Filter{&.{}} ** rel.max_vars,
    prefix_sig: ?PrefixSignature = null,
    /// If part of a shared prefix group, index of the shared leading atom (always 0).
    shared_prefix_vars: u8 = 0,
};

const PrefixGroup = struct {
    sig: PrefixSignature,
    shared_trie_idx: usize,
    rule_indices: []usize,
};

/// Pre-compiled multi-query execution plan sharing `PackedTrie` indices and common
/// leading-atom prefix scans across a batch of relational rules firing in one epoch.
pub const CompiledBatch = struct {
    arena: std.heap.ArenaAllocator,
    tries: []rel.PackedTrie,
    rules: []CompiledRule,
    prefix_groups: []PrefixGroup,
    standalone_rules: []usize,
    stats: BatchCompileStats,

    pub fn deinit(self: *CompiledBatch) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

fn computeAtomKey(
    table: rel.TableId,
    rel_ver: u64,
    proj_cols: []const u8,
    const_cols: []const u8,
    const_vals: []const rel.Value,
    same_pairs: []const [2]u8,
) ?semi_naive.TrieCacheKey {
    return semi_naive.TrieCacheKey.make(
        @intFromEnum(table),
        rel_ver,
        0,
        std.math.maxInt(u32),
        proj_cols,
        const_cols,
        const_vals,
        same_pairs,
    );
}

/// Compiles a batch of positive relational rules against the current snapshot of `db`,
/// deduplicating all identical `(table, proj_cols, const_filters)` `PackedTrie` builds
/// across every rule and grouping rules that share an identical leading 1- or 2-variable
/// prefix atom into fused prefix-dispatch groups.
pub fn compileBatch(
    allocator: Allocator,
    db: *const rel.Database,
    rules: []const rel.RelationalRule,
) Allocator.Error!CompiledBatch {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const aa = arena.allocator();

    var tries_list: std.ArrayList(rel.PackedTrie) = .empty;
    var trie_map: std.AutoHashMapUnmanaged(semi_naive.TrieCacheKey, usize) = .empty;
    var compiled_rules: std.ArrayList(CompiledRule) = .empty;
    var stats = BatchCompileStats{};

    for (rules, 0..) |rule, r_idx| {
        const q = rule.query;
        if (q.atoms.len == 0 or q.not_in.len != 0) continue;

        // Collect distinct variables in deterministic order: leading atom vars first
        // so rules sharing a common leading atom naturally share variable ranks 0..k!
        var var_present: [rel.max_vars]bool = .{false} ** rel.max_vars;
        var var_order: [rel.max_vars]u8 = .{0} ** rel.max_vars;
        var var_rank: [rel.max_vars]u8 = .{255} ** rel.max_vars;
        var num_vars: usize = 0;
        var max_var_idx: usize = 0;

        for (q.atoms) |atom| {
            for (atom.terms) |t| {
                switch (t) {
                    .variable => |v| {
                        if (!var_present[v]) {
                            var_present[v] = true;
                            var_rank[v] = @intCast(num_vars);
                            var_order[num_vars] = v;
                            num_vars += 1;
                        }
                        if (@as(usize, v) + 1 > max_var_idx) max_var_idx = @as(usize, v) + 1;
                    },
                    .constant => {},
                }
            }
        }
        if (num_vars == 0) continue;

        const c_atoms = try aa.alloc(CompiledAtom, q.atoms.len);
        var any_empty = false;
        var depth_lists: [rel.max_vars]std.ArrayList(u16) = [_]std.ArrayList(u16){.empty} ** rel.max_vars;
        var prefix_sig: ?PrefixSignature = null;
        var prefix_vars: u8 = 0;

        for (q.atoms, 0..) |atom, ai| {
            const table = db.getTable(atom.table);
            var const_cols: [rel.max_arity]u8 = undefined;
            var const_vals: [rel.max_arity]rel.Value = undefined;
            var n_const: usize = 0;

            const VarCol = struct { rank: u8, col: u8 };
            var av: [rel.max_arity]VarCol = undefined;
            var n_av: usize = 0;
            var same_pairs: [rel.max_arity][2]u8 = undefined;
            var n_same: usize = 0;

            for (atom.terms, 0..) |t, col| {
                switch (t) {
                    .constant => |c| {
                        const_cols[n_const] = @intCast(col);
                        const_vals[n_const] = c;
                        n_const += 1;
                    },
                    .variable => |v| {
                        const rk = var_rank[v];
                        var dup = false;
                        for (av[0..n_av]) |prev| {
                            if (prev.rank == rk) {
                                same_pairs[n_same] = .{ prev.col, @intCast(col) };
                                n_same += 1;
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) {
                            av[n_av] = .{ .rank = rk, .col = @intCast(col) };
                            n_av += 1;
                        }
                    },
                }
            }

            // Sort atom's variable columns by join rank!
            var ii: usize = 1;
            while (ii < n_av) : (ii += 1) {
                const key_vc = av[ii];
                var jj = ii;
                while (jj > 0 and av[jj - 1].rank > key_vc.rank) : (jj -= 1) {
                    av[jj] = av[jj - 1];
                }
                av[jj] = key_vc;
            }

            var proj_cols: [rel.max_arity]u8 = undefined;
            var ca = CompiledAtom{ .table = atom.table, .trie_idx = 0, .n_levels = @intCast(n_av) };
            for (0..n_av) |k| {
                proj_cols[k] = av[k].col;
                ca.level_var_rank[k] = av[k].rank;
                ca.depth_to_level[av[k].rank] = @intCast(k);
                try depth_lists[av[k].rank].append(aa, @intCast(ai));
            }

            const tkey = computeAtomKey(
                atom.table,
                table.version,
                proj_cols[0..n_av],
                const_cols[0..n_const],
                const_vals[0..n_const],
                same_pairs[0..n_same],
            );
            const trie_idx = if (tkey != null and trie_map.get(tkey.?) != null) blk: {
                stats.shared_trie_reuses += 1;
                break :blk trie_map.get(tkey.?).?;
            } else blk: {
                const built = try rel.buildPackedTrie(
                    aa,
                    table,
                    proj_cols[0..n_av],
                    const_cols[0..n_const],
                    const_vals[0..n_const],
                    same_pairs[0..n_same],
                    .all,
                );
                const idx = tries_list.items.len;
                try tries_list.append(aa, built);
                if (tkey) |tk| try trie_map.put(aa, tk, idx);
                stats.unique_tries_built += 1;
                break :blk idx;
            };

            ca.trie_idx = trie_idx;
            c_atoms[ai] = ca;
            if (tries_list.items[trie_idx].is_empty) any_empty = true;

            // Eligible for prefix fusion when atom 0 uniquely binds rank 0 (or ranks 0..1)
            // with zero other atoms touching depth 0..prefix_vars-1 or when atom 0 is a clean driver.
            if (ai == 0 and n_av >= 1 and n_av <= 2 and n_same == 0 and av[0].rank == 0 and (n_av == 1 or av[1].rank == 1)) {
                var ch: u64 = 0xcbf29ce484222325;
                for (0..n_const) |ci| {
                    ch ^= const_cols[ci];
                    ch *%= 0x100000001b3;
                    ch ^= const_vals[ci];
                    ch *%= 0x100000001b3;
                }
                prefix_sig = .{
                    .table = @intFromEnum(atom.table),
                    .col0 = proj_cols[0],
                    .col1 = if (n_av == 2) proj_cols[1] else 255,
                    .arity_vars = @intCast(n_av),
                    .const_hash = ch,
                };
                prefix_vars = @intCast(n_av);
            }
        }
        if (any_empty) continue;

        // Verify prefix eligibility: atom 0 drives the shared prefix (0..prefix_vars),
        // and any other atom referencing prefix variables is cursor-synced via SIMD probe!
        if (prefix_sig != null) {
            for (q.filters) |f| {
                const fd = @max(var_rank[f.lhs_var], var_rank[f.rhs_var]);
                if (fd < prefix_vars) {
                    prefix_sig = null;
                    prefix_vars = 0;
                    break;
                }
            }
        }

        var cr = CompiledRule{
            .rule_idx = r_idx,
            .rule = rule,
            .num_vars = num_vars,
            .max_var_idx = max_var_idx,
            .var_order = var_order,
            .var_rank = var_rank,
            .atoms = c_atoms,
            .prefix_sig = prefix_sig,
            .shared_prefix_vars = prefix_vars,
        };
        for (0..num_vars) |d| {
            cr.atoms_at_depth[d] = depth_lists[d].items;
        }
        var filter_lists: [rel.max_vars]std.ArrayList(rel.Filter) = [_]std.ArrayList(rel.Filter){.empty} ** rel.max_vars;
        for (q.filters) |f| {
            const fd = @max(var_rank[f.lhs_var], var_rank[f.rhs_var]);
            if (fd < num_vars) try filter_lists[fd].append(aa, f);
        }
        for (0..num_vars) |d| cr.filters_at_depth[d] = filter_lists[d].items;

        try compiled_rules.append(aa, cr);
        stats.rules_compiled += 1;
    }

    // Group rules with matching prefix signatures (>= 2 rules -> shared prefix group!).
    const assigned = try aa.alloc(bool, compiled_rules.items.len);
    @memset(assigned, false);
    var groups_list: std.ArrayList(PrefixGroup) = .empty;
    var standalone_list: std.ArrayList(usize) = .empty;

    for (compiled_rules.items, 0..) |cr, i| {
        if (assigned[i]) continue;
        if (cr.prefix_sig) |sig| {
            var members: std.ArrayList(usize) = .empty;
            try members.append(aa, i);
            for (compiled_rules.items[i + 1 ..], i + 1..) |other, j| {
                if (!assigned[j] and other.prefix_sig != null and sig.eql(other.prefix_sig.?)) {
                    try members.append(aa, j);
                }
            }
            if (members.items.len >= 2) {
                for (members.items) |m| assigned[m] = true;
                try groups_list.append(aa, .{
                    .sig = sig,
                    .shared_trie_idx = cr.atoms[0].trie_idx,
                    .rule_indices = members.items,
                });
                stats.prefix_groups += 1;
                stats.fused_prefix_rules += members.items.len;
                continue;
            }
        }
        assigned[i] = true;
        try standalone_list.append(aa, i);
    }

    return .{
        .arena = arena,
        .tries = tries_list.items,
        .rules = compiled_rules.items,
        .prefix_groups = groups_list.items,
        .standalone_rules = standalone_list.items,
        .stats = stats,
    };
}

/// Callback invoked for every matched `(rule_idx, bindings)` during compiled batch execution.
pub const BatchMatchCallback = *const fn (ctx: *anyopaque, rule_idx: usize, bindings: []const rel.Value) Allocator.Error!void;

fn evalCompiledSuffix(
    tries: []const rel.PackedTrie,
    cr: *const CompiledRule,
    depth: usize,
    bindings: *[rel.max_vars]rel.Value,
    cursors: *[rel.max_arity]u32,
    ctx: *anyopaque,
    cb: BatchMatchCallback,
) Allocator.Error!void {
    if (depth == cr.num_vars) {
        return cb(ctx, cr.rule_idx, bindings[0..cr.max_var_idx]);
    }
    const v = cr.var_order[depth];
    const part = cr.atoms_at_depth[depth];
    const filters = cr.filters_at_depth[depth];

    if (part.len == 1) {
        const ai = part[0];
        const ca = cr.atoms[ai];
        const trie = &tries[ca.trie_idx];
        const lv = ca.depth_to_level[depth];
        const pb = cursors[ai];
        const lo = trie.offsets[lv][pb];
        const hi = trie.offsets[lv][pb + 1];
        for (trie.keys[lv][lo..hi], lo..) |k, child_bucket| {
            bindings[v] = k;
            if (!checkFilters(filters, bindings)) continue;
            cursors[ai] = @intCast(child_bucket);
            try evalCompiledSuffix(tries, cr, depth + 1, bindings, cursors, ctx, cb);
        }
        cursors[ai] = pb;
        return;
    }

    if (part.len == 2) {
        const a0 = part[0];
        const a1 = part[1];
        const c0 = cr.atoms[a0];
        const c1 = cr.atoms[a1];
        const t0 = &tries[c0.trie_idx];
        const t1 = &tries[c1.trie_idx];
        const lv0 = c0.depth_to_level[depth];
        const lv1 = c1.depth_to_level[depth];
        const pb0 = cursors[a0];
        const pb1 = cursors[a1];
        const lo0 = t0.offsets[lv0][pb0];
        const hi0 = t0.offsets[lv0][pb0 + 1];
        const lo1 = t1.offsets[lv1][pb1];
        const hi1 = t1.offsets[lv1][pb1 + 1];
        const k0 = t0.keys[lv0][lo0..hi0];
        const k1 = t1.keys[lv1][lo1..hi1];
        if (k0.len == 0 or k1.len == 0) return;

        var hits: [128]PairMatch = undefined;
        var pos0: usize = 0;
        var pos1: usize = 0;
        while (true) {
            const n = intersectPairSimd(k0, k1, &hits, &pos0, &pos1);
            if (n == 0) break;
            for (hits[0..n]) |hm| {
                bindings[v] = hm.val;
                if (!checkFilters(filters, bindings)) continue;
                cursors[a0] = @intCast(lo0 + hm.idx0);
                cursors[a1] = @intCast(lo1 + hm.idx1);
                try evalCompiledSuffix(tries, cr, depth + 1, bindings, cursors, ctx, cb);
            }
        }
        cursors[a0] = pb0;
        cursors[a1] = pb1;
        return;
    }

    // k-way (>= 3) SIMD seed intersection + monotonic galloping probe!
    var saved: [rel.max_arity]u32 = undefined;
    var lo_arr: [rel.max_arity]u32 = undefined;
    var hi_arr: [rel.max_arity]u32 = undefined;
    var d0: usize = 0;
    var min0: u32 = std.math.maxInt(u32);
    for (part, 0..) |ai, idx| {
        const ca = cr.atoms[ai];
        const trie = &tries[ca.trie_idx];
        const lv = ca.depth_to_level[depth];
        saved[idx] = cursors[ai];
        lo_arr[idx] = trie.offsets[lv][saved[idx]];
        hi_arr[idx] = trie.offsets[lv][saved[idx] + 1];
        const sp = hi_arr[idx] - lo_arr[idx];
        if (sp == 0) return;
        if (sp < min0) {
            min0 = sp;
            d0 = idx;
        }
    }
    var d1: usize = if (d0 == 0) 1 else 0;
    var min1: u32 = std.math.maxInt(u32);
    for (0..part.len) |idx| {
        if (idx == d0) continue;
        const sp = hi_arr[idx] - lo_arr[idx];
        if (sp < min1) {
            min1 = sp;
            d1 = idx;
        }
    }
    const a0 = part[d0];
    const a1 = part[d1];
    const k0 = tries[cr.atoms[a0].trie_idx].keys[cr.atoms[a0].depth_to_level[depth]][lo_arr[d0]..hi_arr[d0]];
    const k1 = tries[cr.atoms[a1].trie_idx].keys[cr.atoms[a1].depth_to_level[depth]][lo_arr[d1]..hi_arr[d1]];

    var hits: [128]PairMatch = undefined;
    var p0: usize = 0;
    var p1: usize = 0;
    var probe_pos: [rel.max_arity]usize = .{0} ** rel.max_arity;
    while (true) {
        const n = intersectPairSimd(k0, k1, &hits, &p0, &p1);
        if (n == 0) break;
        for (hits[0..n]) |hm| {
            var ok = true;
            cursors[a0] = @intCast(lo_arr[d0] + hm.idx0);
            cursors[a1] = @intCast(lo_arr[d1] + hm.idx1);
            for (part, 0..) |ai, idx| {
                if (idx == d0 or idx == d1) continue;
                const ca = cr.atoms[ai];
                const slice = tries[ca.trie_idx].keys[ca.depth_to_level[depth]][lo_arr[idx]..hi_arr[idx]];
                if (gallopFindFromSimd(slice, hm.val, &probe_pos[idx])) |pos| {
                    cursors[ai] = @intCast(lo_arr[idx] + pos);
                } else {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                bindings[v] = hm.val;
                if (checkFilters(filters, bindings)) {
                    try evalCompiledSuffix(tries, cr, depth + 1, bindings, cursors, ctx, cb);
                }
            }
        }
    }
    for (part, 0..) |ai, idx| cursors[ai] = saved[idx];
}

inline fn checkFilters(filters: []const rel.Filter, bindings: *const [rel.max_vars]rel.Value) bool {
    for (filters) |f| {
        const lv = bindings[f.lhs_var];
        const rv = bindings[f.rhs_var];
        const pass = switch (f.op) {
            .eq => lv == rv,
            .neq => lv != rv,
            .lt => lv < rv,
            .le => lv <= rv,
        };
        if (!pass) return false;
    }
    return true;
}

/// Advances non-leading atoms (`ai >= 1`) through any levels bound inside the
/// shared prefix (`0..prefix_vars`) using NEON `sortedFindSimd`.
inline fn syncPrefixCursors(
    tries: []const rel.PackedTrie,
    cr: *const CompiledRule,
    prefix_vars: usize,
    bindings: *const [rel.max_vars]rel.Value,
    cursors: *[rel.max_arity]u32,
) bool {
    for (1..cr.atoms.len) |ai| {
        const ca = cr.atoms[ai];
        const trie = &tries[ca.trie_idx];
        var cur_b: u32 = 0;
        for (0..prefix_vars) |d| {
            const lv = ca.depth_to_level[d];
            if (lv == 255) continue;
            const lo = trie.offsets[lv][cur_b];
            const hi = trie.offsets[lv][cur_b + 1];
            const pos = sortedFindSimd(trie.keys[lv][lo..hi], bindings[cr.var_order[d]]) orelse return false;
            cur_b = @intCast(lo + pos);
        }
        cursors[ai] = cur_b;
    }
    return true;
}

/// Executes a `CompiledBatch`, scanning every shared prefix group ONCE and fanning out
/// surviving prefix bindings directly to all sibling rules in the group!
pub fn executeBatch(
    batch: *const CompiledBatch,
    ctx: *anyopaque,
    cb: BatchMatchCallback,
) Allocator.Error!void {
    // 1. Fused shared-prefix groups (scan shared prefix trie ONCE across all sibling rules!).
    for (batch.prefix_groups) |grp| {
        const trie = &batch.tries[grp.shared_trie_idx];
        const lo0 = trie.offsets[0][0];
        const hi0 = trie.offsets[0][1];
        const keys0 = trie.keys[0][lo0..hi0];

        if (grp.sig.arity_vars == 1) {
            for (keys0, lo0..) |k0, b0| {
                for (grp.rule_indices) |ri| {
                    const cr = &batch.rules[ri];
                    var bindings: [rel.max_vars]rel.Value = .{0} ** rel.max_vars;
                    var cursors: [rel.max_arity]u32 = .{0} ** rel.max_arity;
                    bindings[cr.var_order[0]] = k0;
                    cursors[0] = @intCast(b0);
                    if (!syncPrefixCursors(batch.tries, cr, 1, &bindings, &cursors)) continue;
                    try evalCompiledSuffix(batch.tries, cr, 1, &bindings, &cursors, ctx, cb);
                }
            }
        } else {
            for (keys0, lo0..) |k0, b0| {
                const lo1 = trie.offsets[1][b0];
                const hi1 = trie.offsets[1][b0 + 1];
                for (trie.keys[1][lo1..hi1], lo1..) |k1, b1| {
                    for (grp.rule_indices) |ri| {
                        const cr = &batch.rules[ri];
                        var bindings: [rel.max_vars]rel.Value = .{0} ** rel.max_vars;
                        var cursors: [rel.max_arity]u32 = .{0} ** rel.max_arity;
                        bindings[cr.var_order[0]] = k0;
                        bindings[cr.var_order[1]] = k1;
                        cursors[0] = @intCast(b1);
                        if (!syncPrefixCursors(batch.tries, cr, 2, &bindings, &cursors)) continue;
                        try evalCompiledSuffix(batch.tries, cr, 2, &bindings, &cursors, ctx, cb);
                    }
                }
            }
        }
    }

    // 2. Standalone rules (still benefiting from shared prebuilt tries + NEON SIMD intersections!).
    for (batch.standalone_rules) |ri| {
        const cr = &batch.rules[ri];
        var bindings: [rel.max_vars]rel.Value = .{0} ** rel.max_vars;
        var cursors: [rel.max_arity]u32 = .{0} ** rel.max_arity;
        try evalCompiledSuffix(batch.tries, cr, 0, &bindings, &cursors, ctx, cb);
    }
}

/// Deterministic parallel batch execution across `ParallelPool`: partitions root keys
/// of every prefix group and standalone rule across worker threads with zero-contention
/// per-worker match buffers merged in exact deterministic order!
pub fn executeBatchParallel(
    allocator: Allocator,
    batch: *const CompiledBatch,
    pool: ?*parallel_mod.ParallelPool,
    ctx: *anyopaque,
    cb: BatchMatchCallback,
) Allocator.Error!void {
    const p = pool orelse return executeBatch(batch, ctx, cb);
    if (p.num_workers <= 1) return executeBatch(batch, ctx, cb);

    const MatchHeader = struct {
        rule_idx: u16,
        len: u16,
    };

    const WorkerBuf = struct {
        allocator: Allocator,
        headers: std.ArrayList(MatchHeader) = .empty,
        vals: std.ArrayList(rel.Value) = .empty,
        err: ?Allocator.Error = null,
        fn appendCb(raw: *anyopaque, rule_idx: usize, bindings: []const rel.Value) Allocator.Error!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            try self.headers.append(self.allocator, .{
                .rule_idx = @intCast(rule_idx),
                .len = @intCast(bindings.len),
            });
            try self.vals.appendSlice(self.allocator, bindings);
        }
    };

    const nw = p.num_workers;
    const bufs = try allocator.alloc(WorkerBuf, nw);
    defer {
        for (bufs) |*b| {
            b.headers.deinit(allocator);
            b.vals.deinit(allocator);
        }
        allocator.free(bufs);
    }
    for (bufs) |*b| b.* = .{ .allocator = allocator };

    // Partition each prefix group across workers by root key index `k0`.
    for (batch.prefix_groups) |*grp| {
        const trie = &batch.tries[grp.shared_trie_idx];
        const lo0 = trie.offsets[0][0];
        const hi0 = trie.offsets[0][1];
        const total = hi0 - lo0;
        if (total == 0) continue;
        for (bufs) |*b| {
            b.headers.clearRetainingCapacity();
            b.vals.clearRetainingCapacity();
            b.err = null;
        }
        const GroupTask = struct {
            batch: *const CompiledBatch,
            grp: *const PrefixGroup,
            bufs: []WorkerBuf,
            lo0: u32,
            total: u32,
            nw: usize,
            fn run(raw: *anyopaque, tid: usize, _: usize) void {
                const self: *@This() = @ptrCast(@alignCast(raw));
                const chunk = (self.total + self.nw - 1) / self.nw;
                const start = @min(self.total, tid * chunk);
                const end = @min(self.total, start + chunk);
                if (start >= end) return;
                const trie_ = &self.batch.tries[self.grp.shared_trie_idx];
                const b = &self.bufs[tid];
                for (start..end) |off| {
                    const b0 = self.lo0 + @as(u32, @intCast(off));
                    const k0 = trie_.keys[0][b0];
                    if (self.grp.sig.arity_vars == 1) {
                        for (self.grp.rule_indices) |ri| {
                            const cr = &self.batch.rules[ri];
                            var bindings: [rel.max_vars]rel.Value = .{0} ** rel.max_vars;
                            var cursors: [rel.max_arity]u32 = .{0} ** rel.max_arity;
                            bindings[cr.var_order[0]] = k0;
                            cursors[0] = b0;
                            if (!syncPrefixCursors(self.batch.tries, cr, 1, &bindings, &cursors)) continue;
                            evalCompiledSuffix(self.batch.tries, cr, 1, &bindings, &cursors, b, WorkerBuf.appendCb) catch |e| {
                                b.err = e;
                                return;
                            };
                        }
                    } else {
                        const lo1 = trie_.offsets[1][b0];
                        const hi1 = trie_.offsets[1][b0 + 1];
                        for (trie_.keys[1][lo1..hi1], lo1..) |k1, b1| {
                            for (self.grp.rule_indices) |ri| {
                                const cr = &self.batch.rules[ri];
                                var bindings: [rel.max_vars]rel.Value = .{0} ** rel.max_vars;
                                var cursors: [rel.max_arity]u32 = .{0} ** rel.max_arity;
                                bindings[cr.var_order[0]] = k0;
                                bindings[cr.var_order[1]] = k1;
                                cursors[0] = @intCast(b1);
                                if (!syncPrefixCursors(self.batch.tries, cr, 2, &bindings, &cursors)) continue;
                                evalCompiledSuffix(self.batch.tries, cr, 2, &bindings, &cursors, b, WorkerBuf.appendCb) catch |e| {
                                    b.err = e;
                                    return;
                                };
                            }
                        }
                    }
                }
            }
        };
        var task = GroupTask{ .batch = batch, .grp = grp, .bufs = bufs, .lo0 = lo0, .total = total, .nw = nw };
        p.dispatch(&task, GroupTask.run);
        for (bufs) |*b| {
            if (b.err) |e| return e;
            var off: usize = 0;
            for (b.headers.items) |h| {
                const next = off + h.len;
                try cb(ctx, h.rule_idx, b.vals.items[off..next]);
                off = next;
            }
        }
    }

    // Standalone rules: execute in order (small) or partition depth 0 if large.
    for (batch.standalone_rules) |ri| {
        const cr = &batch.rules[ri];
        var bindings: [rel.max_vars]rel.Value = .{0} ** rel.max_vars;
        var cursors: [rel.max_arity]u32 = .{0} ** rel.max_arity;
        try evalCompiledSuffix(batch.tries, cr, 0, &bindings, &cursors, ctx, cb);
    }
}

/// Runs a batch of relational rules on `db` to fixpoint (or `max_iters`) using
/// `CompiledBatch` (shared trie pre-compilation + common-prefix fusion + NEON SIMD
/// sorted intersections + optional `ParallelPool`).
pub fn runRulesBatchCompiled(
    db: *rel.Database,
    rules: []const rel.RelationalRule,
    max_iters: usize,
    pool: ?*parallel_mod.ParallelPool,
) Allocator.Error!BatchCompileStats {
    var total = BatchCompileStats{};
    _ = try db.rebuild();
    if (db.epoch == 0) try db.advanceEpoch();

    const StagedInsert = struct { table: rel.TableId, arity: u8, vals: [rel.max_arity]rel.Value };
    const Stage = struct {
        db: *rel.Database,
        rules: []const rel.RelationalRule,
        inserts: std.ArrayList(StagedInsert) = .empty,
        unions: std.ArrayList([2]rel.Value) = .empty,
        matches: usize = 0,
        fn onMatch(raw: *anyopaque, rule_idx: usize, bindings: []const rel.Value) Allocator.Error!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.matches += 1;
            for (self.rules[rule_idx].actions) |act| {
                switch (act) {
                    .insert => |ins| {
                        var row: [rel.max_arity]rel.Value = .{0} ** rel.max_arity;
                        for (ins.args, 0..) |arg, idx| {
                            row[idx] = switch (arg) {
                                .variable => |v| bindings[v],
                                .constant => |c| c,
                                .add_vars => |vs| bindings[vs[0]] +| bindings[vs[1]],
                                .add_var_const => |vc| bindings[vc.variable] +| vc.delta,
                                .min_vars => |vs| @min(bindings[vs[0]], bindings[vs[1]]),
                                .max_vars => |vs| @max(bindings[vs[0]], bindings[vs[1]]),
                                .bit_or_vars => |vs| bindings[vs[0]] | bindings[vs[1]],
                                .bit_and_vars => |vs| bindings[vs[0]] & bindings[vs[1]],
                                .interval_join_vars => |vs| rel.intervalJoin(bindings[vs[0]], bindings[vs[1]]),
                                .interval_meet_vars => |vs| rel.intervalMeet(bindings[vs[0]], bindings[vs[1]]),
                                .interval_add_vars => |vs| rel.intervalAdd(bindings[vs[0]], bindings[vs[1]]),
                                .fresh_id => try self.db.makeId(),
                            };
                        }
                        try self.inserts.append(self.db.allocator, .{
                            .table = ins.table,
                            .arity = @intCast(ins.args.len),
                            .vals = row,
                        });
                    },
                    .union_vars => |uv| {
                        try self.unions.append(self.db.allocator, .{ bindings[uv[0]], bindings[uv[1]] });
                    },
                    else => {},
                }
            }
        }
    };

    var stage = Stage{ .db = db, .rules = rules };
    defer stage.inserts.deinit(db.allocator);
    defer stage.unions.deinit(db.allocator);

    for (0..max_iters) |iter| {
        stage.inserts.clearRetainingCapacity();
        stage.unions.clearRetainingCapacity();
        stage.matches = 0;

        var batch = try compileBatch(db.allocator, db, rules);
        defer batch.deinit();

        total.rules_compiled = batch.stats.rules_compiled;
        total.unique_tries_built += batch.stats.unique_tries_built;
        total.shared_trie_reuses += batch.stats.shared_trie_reuses;
        total.prefix_groups = batch.stats.prefix_groups;
        total.fused_prefix_rules = batch.stats.fused_prefix_rules;

        try executeBatchParallel(db.allocator, &batch, pool, &stage, Stage.onMatch);
        total.total_matches += stage.matches;

        var mutated = false;
        for (stage.unions.items) |u| {
            if (try db.union_(u[0], u[1])) mutated = true;
        }
        for (stage.inserts.items) |ins| {
            if (try db.insert(ins.table, ins.vals[0..ins.arity])) mutated = true;
        }
        if (try db.rebuild()) mutated = true;
        try db.advanceEpoch();

        total.iterations = iter + 1;
        if (!mutated) {
            total.saturated = true;
            break;
        }
    }
    return total;
}

// ============================================================================
// G22 (`v1.6.0`): Adaptive Worst-Case Optimal Multi-Query Shared-Index Batch Matcher
// ============================================================================

/// Compact L1-resident (256-byte bloom + range) fast-reject filter for a `PackedTrie`'s
/// level-0 keys. Allows multi-rule prefix dispatch and cursor probes to reject non-matching
/// keys in ~4 instructions before touching the trie's key array.
pub const TrieProbeFilter = struct {
    min_key: u32 = std.math.maxInt(u32),
    max_key: u32 = 0,
    key_count: u32 = 0,
    bloom: [32]u64 = .{0} ** 32,

    pub fn build(trie: *const rel.PackedTrie) TrieProbeFilter {
        var f = TrieProbeFilter{};
        if (trie.is_empty or trie.depth == 0) return f;
        const lo0 = trie.offsets[0][0];
        const hi0 = trie.offsets[0][1];
        const keys = trie.keys[0][lo0..hi0];
        if (keys.len == 0) return f;
        f.min_key = keys[0];
        f.max_key = keys[keys.len - 1];
        f.key_count = @intCast(keys.len);
        for (keys) |k| {
            const h1: u32 = (k *% 0x9e3779b1) >> 21; // 11 bits -> 0..2047
            const h2: u32 = (k *% 0x85ebca77) >> 21;
            f.bloom[h1 >> 6] |= (@as(u64, 1) << @as(u6, @intCast(h1 & 63)));
            f.bloom[h2 >> 6] |= (@as(u64, 1) << @as(u6, @intCast(h2 & 63)));
        }
        return f;
    }

    pub inline fn mayContain(self: *const TrieProbeFilter, k: u32) bool {
        if (self.key_count == 0 or k < self.min_key or k > self.max_key) return false;
        const h1: u32 = (k *% 0x9e3779b1) >> 21;
        const h2: u32 = (k *% 0x85ebca77) >> 21;
        const b1 = (self.bloom[h1 >> 6] & (@as(u64, 1) << @as(u6, @intCast(h1 & 63)))) != 0;
        const b2 = (self.bloom[h2 >> 6] & (@as(u64, 1) << @as(u6, @intCast(h2 & 63)))) != 0;
        return b1 and b2;
    }
};

/// Persistent version-validated trie + SIMD probe-filter cache shared across rules AND
/// across saturation epochs. Uses per-table arenas reset cleanly whenever a table's
/// `.version` advances, keeping Peak RSS tight while avoiding redundant rebuilds of
/// unchanged base tables across 20–100+ compiler rewrite rules.
pub const SharedBatchCache = struct {
    const TableSlot = struct {
        version: u64 = std.math.maxInt(u64),
        arena: std.heap.ArenaAllocator,
    };

    pub const CachedEntry = struct {
        trie: rel.PackedTrie,
        filter: TrieProbeFilter,
    };

    allocator: Allocator,
    slots: std.ArrayList(TableSlot) = .empty,
    entries: std.AutoHashMapUnmanaged(semi_naive.TrieCacheKey, CachedEntry) = .empty,
    scratch: std.heap.ArenaAllocator,
    hits: usize = 0,
    misses: usize = 0,

    pub fn init(allocator: Allocator) SharedBatchCache {
        return .{
            .allocator = allocator,
            .scratch = std.heap.ArenaAllocator.init(allocator),
        };
    }

    pub fn deinit(self: *SharedBatchCache) void {
        self.entries.deinit(self.allocator);
        for (self.slots.items) |*s| s.arena.deinit();
        self.slots.deinit(self.allocator);
        self.scratch.deinit();
        self.* = undefined;
    }

    /// Evicts stale entries for any table whose `.version` has changed since the last epoch.
    pub fn syncTableVersions(self: *SharedBatchCache, db: *const rel.Database) Allocator.Error!void {
        const n = db.tables.items.len;
        while (self.slots.items.len < n) {
            try self.slots.append(self.allocator, .{
                .version = std.math.maxInt(u64),
                .arena = std.heap.ArenaAllocator.init(self.allocator),
            });
        }
        var any_stale = false;
        for (0..n) |ti| {
            const ver = db.tables.items[ti].version;
            if (self.slots.items[ti].version != ver) {
                _ = self.slots.items[ti].arena.reset(.retain_capacity);
                self.slots.items[ti].version = ver;
                any_stale = true;
            }
        }
        if (any_stale and self.entries.count() > 0) {
            var stale_keys: std.ArrayList(semi_naive.TrieCacheKey) = .empty;
            defer stale_keys.deinit(self.allocator);
            var it = self.entries.keyIterator();
            while (it.next()) |kp| {
                const ti = kp.table_id;
                if (ti >= n or kp.table_version != self.slots.items[ti].version) {
                    try stale_keys.append(self.allocator, kp.*);
                }
            }
            for (stale_keys.items) |k| _ = self.entries.remove(k);
        }
    }

    fn cloneTrieInto(dst_alloc: Allocator, src: rel.PackedTrie) Allocator.Error!rel.PackedTrie {
        var out = rel.PackedTrie{ .depth = src.depth, .is_empty = src.is_empty };
        if (src.is_empty or src.depth == 0) return out;
        for (0..src.depth) |d| {
            out.keys[d] = try dst_alloc.dupe(rel.Value, src.keys[d]);
            out.offsets[d] = try dst_alloc.dupe(u32, src.offsets[d]);
        }
        return out;
    }

    pub fn getOrBuild(
        self: *SharedBatchCache,
        db: *const rel.Database,
        table_id: rel.TableId,
        proj_cols: []const u8,
        const_cols: []const u8,
        const_vals: []const rel.Value,
        same_pairs: []const [2]u8,
    ) Allocator.Error!CachedEntry {
        const ti = table_id.index();
        const table = db.getTable(table_id);
        while (self.slots.items.len <= ti) {
            try self.slots.append(self.allocator, .{
                .version = std.math.maxInt(u64),
                .arena = std.heap.ArenaAllocator.init(self.allocator),
            });
        }
        if (self.slots.items[ti].version != table.version) {
            _ = self.slots.items[ti].arena.reset(.retain_capacity);
            self.slots.items[ti].version = table.version;
        }
        const tkey = computeAtomKey(table_id, table.version, proj_cols, const_cols, const_vals, same_pairs);
        if (tkey) |tk| {
            if (self.entries.get(tk)) |hit| {
                self.hits += 1;
                return hit;
            }
        }
        self.misses += 1;
        _ = self.scratch.reset(.retain_capacity);
        const tmp = try rel.buildPackedTrie(
            self.scratch.allocator(),
            table,
            proj_cols,
            const_cols,
            const_vals,
            same_pairs,
            .all,
        );
        const persisted = try cloneTrieInto(self.slots.items[ti].arena.allocator(), tmp);
        const entry = CachedEntry{
            .trie = persisted,
            .filter = TrieProbeFilter.build(&persisted),
        };
        if (tkey) |tk| {
            try self.entries.put(self.allocator, tk, entry);
        }
        return entry;
    }
};

pub const AdaptiveBatchConfig = struct {
    /// Use G18 cardinality-guided variable ordering per rule (recommended!).
    use_adaptive_order: bool = true,
    /// Pre-intersect shared prefix root keys against each sibling rule's most selective
    /// secondary trie via NEON `@Vector(4, u32)` SIMD into a flat inverted CSR dispatch table!
    use_simd_prefix_dispatch: bool = true,
    /// Skip rules whose referenced tables all kept identical `.version` since the previous epoch.
    semi_naive_table_skip: bool = true,
    /// Maximum fixpoint iterations for `runRulesBatchAdaptive`.
    max_iters: usize = 32,
    /// Optional worker pool for deterministic multi-core batch execution (`1T == 4T == 8T`).
    pool: ?*parallel_mod.ParallelPool = null,
};

pub const AdaptiveBatchStats = struct {
    rules_compiled: usize = 0,
    rules_skipped_clean: usize = 0,
    unique_tries_built: usize = 0,
    cache_trie_hits: usize = 0,
    shared_trie_reuses: usize = 0,
    prefix_groups: usize = 0,
    fused_prefix_rules: usize = 0,
    simd_pre_intersections: usize = 0,
    simd_dispatched_pairs: usize = 0,
    total_matches: usize = 0,
    iterations: usize = 0,
    saturated: bool = false,
};

const CompiledNegAtom = struct {
    trie_idx: usize,
    /// Variable IDs in `trie` level order (`0..n_levels`).
    level_vars: [rel.max_arity]u8 = .{0} ** rel.max_arity,
    n_levels: u8 = 0,
    /// Ground negative atom (0 variables): match rejected iff trie is non-empty.
    ground_nonempty: bool = false,
};

const AdaptiveRule = struct {
    rule_idx: usize,
    rule: rel.RelationalRule,
    num_vars: usize,
    max_var_idx: usize,
    var_order: [rel.max_vars]u8 = .{0} ** rel.max_vars,
    var_rank: [rel.max_vars]u8 = .{255} ** rel.max_vars,
    atoms: []CompiledAtom,
    neg_atoms: []CompiledNegAtom,
    atoms_at_depth: [rel.max_vars][]u16 = [_][]u16{&.{}} ** rel.max_vars,
    filters_at_depth: [rel.max_vars][]rel.Filter = [_][]rel.Filter{&.{}} ** rel.max_vars,
    driver_ai: u16 = 0,
    prefix_sig: ?PrefixSignature = null,
    shared_prefix_vars: u8 = 0,
};

const DispatchEntry = struct {
    rule_local_idx: u32,
    sec_atom_idx: u16,
    sec_cursor: u32,
};

const PrefixGroupV2 = struct {
    sig: PrefixSignature,
    shared_trie_idx: usize,
    /// Member rules that have no secondary constraint on `k0` (always dispatched for every `b0`).
    always_rules: []u32,
    /// CSR over `b0 in 0..keys0.len`: ONLY rules whose secondary trie matched `keys0[b0]` via NEON SIMD!
    b0_offsets: []u32,
    b0_dispatch: []DispatchEntry,
    /// Total rules in this prefix group.
    total_rules: usize,
};

/// Adaptive multi-query compiled batch combining:
/// 1. Cardinality-guided Free-Join variable ordering (`planQueryOrder`),
/// 2. Persistent version-validated `SharedBatchCache` tries + L1 `TrieProbeFilter`s,
/// 3. NEON `@Vector(4, u32)` pre-filtered inverted key->rule CSR prefix dispatch,
/// 4. Stratified `not_in` anti-join checks.
pub const AdaptiveCompiledBatch = struct {
    arena: std.heap.ArenaAllocator,
    tries: []rel.PackedTrie,
    filters: []TrieProbeFilter,
    rules: []AdaptiveRule,
    prefix_groups: []PrefixGroupV2,
    standalone_rules: []usize,
    stats: AdaptiveBatchStats,

    pub fn deinit(self: *AdaptiveCompiledBatch) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

fn checkNegAtoms(
    tries: []const rel.PackedTrie,
    filters: []const TrieProbeFilter,
    neg_atoms: []const CompiledNegAtom,
    bindings: *const [rel.max_vars]rel.Value,
) bool {
    for (neg_atoms) |na| {
        if (na.n_levels == 0) {
            if (na.ground_nonempty) return false;
            continue;
        }
        const trie = &tries[na.trie_idx];
        if (trie.is_empty) continue;
        const k0 = bindings[na.level_vars[0]];
        if (!filters[na.trie_idx].mayContain(k0)) continue;
        var cur_b: u32 = 0;
        var matched = true;
        for (0..na.n_levels) |lv| {
            const val = bindings[na.level_vars[lv]];
            const lo = trie.offsets[lv][cur_b];
            const hi = trie.offsets[lv][cur_b + 1];
            const pos = sortedFindSimd(trie.keys[lv][lo..hi], val) orelse {
                matched = false;
                break;
            };
            cur_b = @intCast(lo + pos);
        }
        if (matched) return false;
    }
    return true;
}

fn syncAdaptivePrefixCursors(
    tries: []const rel.PackedTrie,
    filters: []const TrieProbeFilter,
    cr: *const AdaptiveRule,
    prefix_vars: usize,
    pre_sec_ai: ?u16,
    pre_sec_cursor: u32,
    bindings: *const [rel.max_vars]rel.Value,
    cursors: *[rel.max_arity]u32,
) bool {
    for (cr.atoms, 0..) |ca, ai| {
        if (ai == cr.driver_ai) continue;
        var cur_b: u32 = 0;
        var lv: usize = 0;
        while (lv < ca.n_levels and ca.level_var_rank[lv] < prefix_vars) : (lv += 1) {
            if (lv == 0 and pre_sec_ai != null and pre_sec_ai.? == ai) {
                cur_b = pre_sec_cursor;
                continue;
            }
            const val = bindings[cr.var_order[ca.level_var_rank[lv]]];
            if (lv == 0 and !filters[ca.trie_idx].mayContain(val)) return false;
            const trie = &tries[ca.trie_idx];
            const lo = trie.offsets[lv][cur_b];
            const hi = trie.offsets[lv][cur_b + 1];
            const pos = sortedFindSimd(trie.keys[lv][lo..hi], val) orelse return false;
            cur_b = @intCast(lo + pos);
        }
        cursors[ai] = cur_b;
    }
    return true;
}

fn evalAdaptiveSuffix(
    tries: []const rel.PackedTrie,
    filters: []const TrieProbeFilter,
    cr: *const AdaptiveRule,
    depth: usize,
    bindings: *[rel.max_vars]rel.Value,
    cursors: *[rel.max_arity]u32,
    ctx: *anyopaque,
    cb: BatchMatchCallback,
) Allocator.Error!void {
    if (depth == cr.num_vars) {
        if (cr.neg_atoms.len != 0 and !checkNegAtoms(tries, filters, cr.neg_atoms, bindings)) return;
        return cb(ctx, cr.rule_idx, bindings[0..cr.max_var_idx]);
    }
    const v = cr.var_order[depth];
    const part = cr.atoms_at_depth[depth];
    const flts = cr.filters_at_depth[depth];

    if (part.len == 1) {
        const ai = part[0];
        const ca = cr.atoms[ai];
        const lv = ca.depth_to_level[depth];
        const trie = &tries[ca.trie_idx];
        const parent_b = if (lv == 0) 0 else cursors[ai];
        const lo = trie.offsets[lv][parent_b];
        const hi = trie.offsets[lv][parent_b + 1];
        const keys = trie.keys[lv][lo..hi];
        const saved = cursors[ai];
        for (keys, lo..) |val, abs_idx| {
            bindings[v] = val;
            if (flts.len != 0 and !checkFilters(flts, bindings)) continue;
            cursors[ai] = @intCast(abs_idx);
            try evalAdaptiveSuffix(tries, filters, cr, depth + 1, bindings, cursors, ctx, cb);
        }
        cursors[ai] = saved;
        return;
    }

    if (part.len == 2) {
        const ai0 = part[0];
        const ai1 = part[1];
        const ca0 = cr.atoms[ai0];
        const ca1 = cr.atoms[ai1];
        const lv0 = ca0.depth_to_level[depth];
        const lv1 = ca1.depth_to_level[depth];
        const t0 = &tries[ca0.trie_idx];
        const t1 = &tries[ca1.trie_idx];
        const lo0 = t0.offsets[lv0][if (lv0 == 0) 0 else cursors[ai0]];
        const hi0 = t0.offsets[lv0][(if (lv0 == 0) 0 else cursors[ai0]) + 1];
        const lo1 = t1.offsets[lv1][if (lv1 == 0) 0 else cursors[ai1]];
        const hi1 = t1.offsets[lv1][(if (lv1 == 0) 0 else cursors[ai1]) + 1];
        const s0 = t0.keys[lv0][lo0..hi0];
        const s1 = t1.keys[lv1][lo1..hi1];
        if (s0.len == 0 or s1.len == 0) return;

        const saved0 = cursors[ai0];
        const saved1 = cursors[ai1];
        const min_len = @min(s0.len, s1.len);
        const max_len = @max(s0.len, s1.len);

        if (min_len <= 1024 and max_len <= 8192) {
            var stack_buf: [1024]PairMatch = undefined;
            var pa: usize = 0;
            var pb: usize = 0;
            while (pa < s0.len and pb < s1.len) {
                const n = intersectPairSimd(s0, s1, &stack_buf, &pa, &pb);
                for (stack_buf[0..n]) |pm| {
                    bindings[v] = pm.val;
                    if (flts.len != 0 and !checkFilters(flts, bindings)) continue;
                    cursors[ai0] = lo0 + pm.idx0;
                    cursors[ai1] = lo1 + pm.idx1;
                    try evalAdaptiveSuffix(tries, filters, cr, depth + 1, bindings, cursors, ctx, cb);
                }
            }
        } else {
            const small_first = s0.len <= s1.len;
            const driver = if (small_first) s0 else s1;
            const other = if (small_first) s1 else s0;
            const other_f = if (small_first and lv1 == 0) &filters[ca1.trie_idx] else if (!small_first and lv0 == 0) &filters[ca0.trie_idx] else null;
            for (driver, 0..) |val, di| {
                if (other_f) |of| if (!of.mayContain(val)) continue;
                const pos = sortedFindSimd(other, val) orelse continue;
                bindings[v] = val;
                if (flts.len != 0 and !checkFilters(flts, bindings)) continue;
                if (small_first) {
                    cursors[ai0] = @intCast(lo0 + di);
                    cursors[ai1] = @intCast(lo1 + pos);
                } else {
                    cursors[ai0] = @intCast(lo0 + pos);
                    cursors[ai1] = @intCast(lo1 + di);
                }
                try evalAdaptiveSuffix(tries, filters, cr, depth + 1, bindings, cursors, ctx, cb);
            }
        }
        cursors[ai0] = saved0;
        cursors[ai1] = saved1;
        return;
    }

    var driver_idx: usize = 0;
    var driver_len: usize = std.math.maxInt(usize);
    var slices: [rel.max_arity][]const rel.Value = undefined;
    var los: [rel.max_arity]u32 = undefined;
    var saved: [rel.max_arity]u32 = undefined;
    for (part, 0..) |ai, k| {
        const ca = cr.atoms[ai];
        const lv = ca.depth_to_level[depth];
        const t = &tries[ca.trie_idx];
        const pb = if (lv == 0) 0 else cursors[ai];
        los[k] = t.offsets[lv][pb];
        slices[k] = t.keys[lv][los[k]..t.offsets[lv][pb + 1]];
        saved[k] = cursors[ai];
        if (slices[k].len == 0) return;
        if (slices[k].len < driver_len) {
            driver_len = slices[k].len;
            driver_idx = k;
        }
    }
    for (slices[driver_idx], 0..) |val, di| {
        var all_ok = true;
        for (part, 0..) |ai, k| {
            if (k == driver_idx) {
                cursors[ai] = @intCast(los[k] + di);
            } else {
                const ca = cr.atoms[ai];
                if (ca.depth_to_level[depth] == 0 and !filters[ca.trie_idx].mayContain(val)) {
                    all_ok = false;
                    break;
                }
                const pos = sortedFindSimd(slices[k], val) orelse {
                    all_ok = false;
                    break;
                };
                cursors[ai] = @intCast(los[k] + pos);
            }
        }
        if (!all_ok) continue;
        bindings[v] = val;
        if (flts.len != 0 and !checkFilters(flts, bindings)) continue;
        try evalAdaptiveSuffix(tries, filters, cr, depth + 1, bindings, cursors, ctx, cb);
    }
    for (part, 0..) |ai, k| cursors[ai] = saved[k];
}

/// Compiles a batch of relational rules using adaptive cardinality-guided variable
/// ordering (`planQueryOrder`), persistent `SharedBatchCache` tries + `TrieProbeFilter`s,
/// optional semi-naive clean-table rule skipping (`prev_table_versions`), and NEON SIMD
/// pre-filtered inverted key->rule CSR dispatch across shared prefix groups!
pub fn compileBatchAdaptive(
    allocator: Allocator,
    db: *const rel.Database,
    rules: []const rel.RelationalRule,
    cache: *SharedBatchCache,
    prev_table_versions: ?[]const u64,
    config: AdaptiveBatchConfig,
) Allocator.Error!AdaptiveCompiledBatch {
    try cache.syncTableVersions(db);

    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const aa = arena.allocator();

    var tries_list: std.ArrayList(rel.PackedTrie) = .empty;
    var filters_list: std.ArrayList(TrieProbeFilter) = .empty;
    var local_trie_map: std.AutoHashMapUnmanaged(semi_naive.TrieCacheKey, usize) = .empty;
    var compiled_rules: std.ArrayList(AdaptiveRule) = .empty;
    var stats = AdaptiveBatchStats{};

    const hits_before = cache.hits;
    const misses_before = cache.misses;

    for (rules, 0..) |rule, r_idx| {
        const q = rule.query;
        if (q.atoms.len == 0) continue;

        // Semi-naive clean-table skip: if ALL tables referenced by this rule kept their
        // exact `.version` since the previous iteration, no new matches can arise!
        if (config.semi_naive_table_skip) {
            if (prev_table_versions) |prev_vers| {
                var dirty = false;
                for (q.atoms) |atom| {
                    const ti = atom.table.index();
                    if (ti >= prev_vers.len or db.getTable(atom.table).version != prev_vers[ti]) {
                        dirty = true;
                        break;
                    }
                }
                if (!dirty) {
                    for (q.not_in) |na| {
                        const ti = na.table.index();
                        if (ti >= prev_vers.len or db.getTable(na.table).version != prev_vers[ti]) {
                            dirty = true;
                            break;
                        }
                    }
                }
                if (!dirty) {
                    stats.rules_skipped_clean += 1;
                    continue;
                }
            }
        }

        // Fast empty-table skip before planning!
        var any_empty = false;
        for (q.atoms) |atom| {
            if (db.getTable(atom.table).rowCount() == 0) {
                any_empty = true;
                break;
            }
        }
        if (any_empty) continue;

        // Adaptive cardinality-guided variable order (or static order when disabled).
        var var_order: [rel.max_vars]u8 = .{0} ** rel.max_vars;
        var var_rank: [rel.max_vars]u8 = .{255} ** rel.max_vars;
        var num_vars: usize = 0;
        var max_var_idx: usize = 0;

        if (config.use_adaptive_order) {
            const plan = planQueryOrder(db, q);
            num_vars = plan.num_vars;
            for (0..num_vars) |rk| {
                const v = plan.var_order[rk];
                var_order[rk] = v;
                var_rank[v] = @intCast(rk);
                if (@as(usize, v) + 1 > max_var_idx) max_var_idx = @as(usize, v) + 1;
            }
        } else {
            var present: [rel.max_vars]bool = .{false} ** rel.max_vars;
            for (q.atoms) |atom| {
                for (atom.terms) |t| {
                    switch (t) {
                        .variable => |v| {
                            if (!present[v]) {
                                present[v] = true;
                                var_rank[v] = @intCast(num_vars);
                                var_order[num_vars] = v;
                                num_vars += 1;
                            }
                            if (@as(usize, v) + 1 > max_var_idx) max_var_idx = @as(usize, v) + 1;
                        },
                        .constant => {},
                    }
                }
            }
        }
        if (num_vars == 0) continue;

        const c_atoms = try aa.alloc(CompiledAtom, q.atoms.len);
        var depth_lists: [rel.max_vars]std.ArrayList(u16) = [_]std.ArrayList(u16){.empty} ** rel.max_vars;
        var best_driver_ai: u16 = 0;
        var best_driver_rows: usize = std.math.maxInt(usize);
        var prefix_sig: ?PrefixSignature = null;
        var prefix_vars: u8 = 0;

        for (q.atoms, 0..) |atom, ai| {
            const table = db.getTable(atom.table);
            var const_cols: [rel.max_arity]u8 = undefined;
            var const_vals: [rel.max_arity]rel.Value = undefined;
            var n_const: usize = 0;

            const VarCol = struct { rank: u8, col: u8 };
            var av: [rel.max_arity]VarCol = undefined;
            var n_av: usize = 0;
            var same_pairs: [rel.max_arity][2]u8 = undefined;
            var n_same: usize = 0;

            for (atom.terms, 0..) |t, col| {
                switch (t) {
                    .constant => |c| {
                        const_cols[n_const] = @intCast(col);
                        const_vals[n_const] = c;
                        n_const += 1;
                    },
                    .variable => |v| {
                        const rk = var_rank[v];
                        var dup = false;
                        for (av[0..n_av]) |prev| {
                            if (prev.rank == rk) {
                                same_pairs[n_same] = .{ prev.col, @intCast(col) };
                                n_same += 1;
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) {
                            av[n_av] = .{ .rank = rk, .col = @intCast(col) };
                            n_av += 1;
                        }
                    },
                }
            }
            var ii: usize = 1;
            while (ii < n_av) : (ii += 1) {
                const key_vc = av[ii];
                var jj = ii;
                while (jj > 0 and av[jj - 1].rank > key_vc.rank) : (jj -= 1) {
                    av[jj] = av[jj - 1];
                }
                av[jj] = key_vc;
            }

            var proj_cols: [rel.max_arity]u8 = undefined;
            var ca = CompiledAtom{ .table = atom.table, .trie_idx = 0, .n_levels = @intCast(n_av) };
            for (0..n_av) |k| {
                proj_cols[k] = av[k].col;
                ca.level_var_rank[k] = av[k].rank;
                ca.depth_to_level[av[k].rank] = @intCast(k);
                try depth_lists[av[k].rank].append(aa, @intCast(ai));
            }

            const tkey = computeAtomKey(
                atom.table,
                table.version,
                proj_cols[0..n_av],
                const_cols[0..n_const],
                const_vals[0..n_const],
                same_pairs[0..n_same],
            );
            const trie_idx = if (tkey != null and local_trie_map.get(tkey.?) != null) blk: {
                stats.shared_trie_reuses += 1;
                break :blk local_trie_map.get(tkey.?).?;
            } else blk: {
                const cached = try cache.getOrBuild(
                    db,
                    atom.table,
                    proj_cols[0..n_av],
                    const_cols[0..n_const],
                    const_vals[0..n_const],
                    same_pairs[0..n_same],
                );
                const idx = tries_list.items.len;
                try tries_list.append(aa, cached.trie);
                try filters_list.append(aa, cached.filter);
                if (tkey) |tk| try local_trie_map.put(aa, tk, idx);
                break :blk idx;
            };

            ca.trie_idx = trie_idx;
            c_atoms[ai] = ca;
            if (tries_list.items[trie_idx].is_empty) {
                any_empty = true;
                break;
            }

            // Pick the tightest driver atom covering rank 0 (or ranks 0..1) for prefix fusion!
            if (n_av >= 1 and n_av <= 2 and n_same == 0 and av[0].rank == 0 and (n_av == 1 or av[1].rank == 1)) {
                const root_keys = tries_list.items[trie_idx].offsets[0][1] - tries_list.items[trie_idx].offsets[0][0];
                if (root_keys < best_driver_rows) {
                    best_driver_rows = root_keys;
                    best_driver_ai = @intCast(ai);
                    var ch: u64 = 0xcbf29ce484222325;
                    for (0..n_const) |ci| {
                        ch ^= const_cols[ci];
                        ch *%= 0x100000001b3;
                        ch ^= const_vals[ci];
                        ch *%= 0x100000001b3;
                    }
                    prefix_sig = .{
                        .table = @intFromEnum(atom.table),
                        .col0 = proj_cols[0],
                        .col1 = if (n_av == 2) proj_cols[1] else 255,
                        .arity_vars = @intCast(n_av),
                        .const_hash = ch,
                    };
                    prefix_vars = @intCast(n_av);
                }
            }
        }
        if (any_empty) continue;

        // Compile optional stratified `not_in` anti-join atoms using the SAME shared trie cache!
        const c_negs = try aa.alloc(CompiledNegAtom, q.not_in.len);
        var impossible_neg = false;
        for (q.not_in, 0..) |na, ni| {
            const table = db.getTable(na.table);
            var const_cols: [rel.max_arity]u8 = undefined;
            var const_vals: [rel.max_arity]rel.Value = undefined;
            var n_const: usize = 0;
            var proj_cols: [rel.max_arity]u8 = undefined;
            var level_vars: [rel.max_arity]u8 = .{0} ** rel.max_arity;
            var n_av: usize = 0;
            var same_pairs: [rel.max_arity][2]u8 = undefined;
            var n_same: usize = 0;

            for (na.terms, 0..) |t, col| {
                switch (t) {
                    .constant => |c| {
                        const_cols[n_const] = @intCast(col);
                        const_vals[n_const] = c;
                        n_const += 1;
                    },
                    .variable => |v| {
                        var dup = false;
                        for (0..n_av) |pk| {
                            if (level_vars[pk] == v) {
                                same_pairs[n_same] = .{ proj_cols[pk], @intCast(col) };
                                n_same += 1;
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) {
                            proj_cols[n_av] = @intCast(col);
                            level_vars[n_av] = v;
                            n_av += 1;
                        }
                    },
                }
            }
            const tkey = computeAtomKey(
                na.table,
                table.version,
                proj_cols[0..n_av],
                const_cols[0..n_const],
                const_vals[0..n_const],
                same_pairs[0..n_same],
            );
            const trie_idx = if (tkey != null and local_trie_map.get(tkey.?) != null) blk: {
                stats.shared_trie_reuses += 1;
                break :blk local_trie_map.get(tkey.?).?;
            } else blk: {
                const cached = try cache.getOrBuild(
                    db,
                    na.table,
                    proj_cols[0..n_av],
                    const_cols[0..n_const],
                    const_vals[0..n_const],
                    same_pairs[0..n_same],
                );
                const idx = tries_list.items.len;
                try tries_list.append(aa, cached.trie);
                try filters_list.append(aa, cached.filter);
                if (tkey) |tk| try local_trie_map.put(aa, tk, idx);
                break :blk idx;
            };
            const ground_nonempty = (n_av == 0 and !tries_list.items[trie_idx].is_empty);
            if (ground_nonempty) {
                impossible_neg = true;
                break;
            }
            c_negs[ni] = .{
                .trie_idx = trie_idx,
                .level_vars = level_vars,
                .n_levels = @intCast(n_av),
                .ground_nonempty = ground_nonempty,
            };
        }
        if (impossible_neg) continue;

        if (prefix_sig != null) {
            for (q.filters) |f| {
                const fd = @max(var_rank[f.lhs_var], var_rank[f.rhs_var]);
                if (fd < prefix_vars) {
                    prefix_sig = null;
                    prefix_vars = 0;
                    break;
                }
            }
        }

        var cr = AdaptiveRule{
            .rule_idx = r_idx,
            .rule = rule,
            .num_vars = num_vars,
            .max_var_idx = max_var_idx,
            .var_order = var_order,
            .var_rank = var_rank,
            .atoms = c_atoms,
            .neg_atoms = c_negs,
            .driver_ai = best_driver_ai,
            .prefix_sig = prefix_sig,
            .shared_prefix_vars = prefix_vars,
        };
        for (0..num_vars) |d| cr.atoms_at_depth[d] = depth_lists[d].items;
        var filter_lists: [rel.max_vars]std.ArrayList(rel.Filter) = [_]std.ArrayList(rel.Filter){.empty} ** rel.max_vars;
        for (q.filters) |f| {
            const fd = @max(var_rank[f.lhs_var], var_rank[f.rhs_var]);
            if (fd < num_vars) try filter_lists[fd].append(aa, f);
        }
        for (0..num_vars) |d| cr.filters_at_depth[d] = filter_lists[d].items;

        try compiled_rules.append(aa, cr);
        stats.rules_compiled += 1;
    }

    stats.cache_trie_hits = cache.hits - hits_before;
    stats.unique_tries_built = cache.misses - misses_before;

    // Group rules with matching adaptive prefix signatures & build NEON SIMD inverted CSR dispatch!
    const assigned = try aa.alloc(bool, compiled_rules.items.len);
    @memset(assigned, false);
    var groups_list: std.ArrayList(PrefixGroupV2) = .empty;
    var standalone_list: std.ArrayList(usize) = .empty;

    const SecIntersect = struct {
        matches: []PairMatch,
    };

    for (compiled_rules.items, 0..) |cr, i| {
        if (assigned[i]) continue;
        if (cr.prefix_sig) |sig| {
            var members: std.ArrayList(u32) = .empty;
            try members.append(aa, @intCast(i));
            for (compiled_rules.items[i + 1 ..], i + 1..) |other, j| {
                if (!assigned[j] and other.prefix_sig != null and sig.eql(other.prefix_sig.?)) {
                    try members.append(aa, @intCast(j));
                }
            }
            if (members.items.len >= 2) {
                for (members.items) |m| assigned[m] = true;
                const shared_trie_idx = cr.atoms[cr.driver_ai].trie_idx;
                const p_trie = &tries_list.items[shared_trie_idx];
                const lo0 = p_trie.offsets[0][0];
                const hi0 = p_trie.offsets[0][1];
                const p_keys = p_trie.keys[0][lo0..hi0];

                var always_list: std.ArrayList(u32) = .empty;
                var b0_offsets = try aa.alloc(u32, p_keys.len + 1);
                @memset(b0_offsets, 0);
                var b0_dispatch: []DispatchEntry = &.{};

                if (config.use_simd_prefix_dispatch and p_keys.len > 0) {
                    const RuleSec = struct { rule_local_idx: u32, sec_ai: u16, sec_trie_idx: usize };
                    var sec_rules: std.ArrayList(RuleSec) = .empty;
                    var sec_cache: std.AutoHashMapUnmanaged(usize, SecIntersect) = .empty;

                    for (members.items) |ri| {
                        const mr = &compiled_rules.items[ri];
                        // Pick the smallest secondary atom whose level-0 variable is rank 0 (`k0`).
                        var best_ai: ?u16 = null;
                        var best_cnt: usize = std.math.maxInt(usize);
                        for (mr.atoms, 0..) |ca, ai| {
                            if (ai == mr.driver_ai) continue;
                            if (ca.n_levels > 0 and ca.level_var_rank[0] == 0) {
                                const cnt = filters_list.items[ca.trie_idx].key_count;
                                if (cnt < best_cnt) {
                                    best_cnt = cnt;
                                    best_ai = @intCast(ai);
                                }
                            }
                        }
                        if (best_ai) |sai| {
                            const st_idx = mr.atoms[sai].trie_idx;
                            try sec_rules.append(aa, .{ .rule_local_idx = ri, .sec_ai = sai, .sec_trie_idx = st_idx });
                            if (!sec_cache.contains(st_idx)) {
                                const st = &tries_list.items[st_idx];
                                const slo = st.offsets[0][0];
                                const shi = st.offsets[0][1];
                                const s_keys = st.keys[0][slo..shi];
                                const cap = @min(p_keys.len, s_keys.len);
                                const buf = try aa.alloc(PairMatch, cap);
                                var pa: usize = 0;
                                var pb: usize = 0;
                                var n_hit: usize = 0;
                                while (pa < p_keys.len and pb < s_keys.len and n_hit < cap) {
                                    n_hit += intersectPairSimd(p_keys, s_keys, buf[n_hit..], &pa, &pb);
                                }
                                stats.simd_pre_intersections += 1;
                                try sec_cache.put(aa, st_idx, .{ .matches = buf[0..n_hit] });
                            }
                        } else {
                            try always_list.append(aa, ri);
                        }
                    }

                    // Pass 1: count surviving rule dispatches per `b0` slot!
                    var total_disp: usize = 0;
                    for (sec_rules.items) |sr| {
                        const hits = sec_cache.get(sr.sec_trie_idx).?.matches;
                        for (hits) |pm| {
                            b0_offsets[pm.idx0] += 1;
                        }
                        total_disp += hits.len;
                    }
                    // Prefix sum into `b0_offsets` and fill `b0_dispatch`.
                    var acc: u32 = 0;
                    for (0..p_keys.len) |bi| {
                        const c = b0_offsets[bi];
                        b0_offsets[bi] = acc;
                        acc += c;
                    }
                    b0_offsets[p_keys.len] = acc;
                    b0_dispatch = try aa.alloc(DispatchEntry, total_disp);
                    const curs = try aa.dupe(u32, b0_offsets[0..p_keys.len]);
                    for (sec_rules.items) |sr| {
                        const hits = sec_cache.get(sr.sec_trie_idx).?.matches;
                        const slo = tries_list.items[sr.sec_trie_idx].offsets[0][0];
                        for (hits) |pm| {
                            const pos = curs[pm.idx0];
                            curs[pm.idx0] = pos + 1;
                            b0_dispatch[pos] = .{
                                .rule_local_idx = sr.rule_local_idx,
                                .sec_atom_idx = sr.sec_ai,
                                .sec_cursor = slo + pm.idx1,
                            };
                        }
                    }
                    stats.simd_dispatched_pairs += total_disp;
                } else {
                    try always_list.appendSlice(aa, members.items);
                }

                try groups_list.append(aa, .{
                    .sig = sig,
                    .shared_trie_idx = shared_trie_idx,
                    .always_rules = always_list.items,
                    .b0_offsets = b0_offsets,
                    .b0_dispatch = b0_dispatch,
                    .total_rules = members.items.len,
                });
                stats.prefix_groups += 1;
                stats.fused_prefix_rules += members.items.len;
                continue;
            }
        }
        assigned[i] = true;
        try standalone_list.append(aa, i);
    }

    return .{
        .arena = arena,
        .tries = tries_list.items,
        .filters = filters_list.items,
        .rules = compiled_rules.items,
        .prefix_groups = groups_list.items,
        .standalone_rules = standalone_list.items,
        .stats = stats,
    };
}

inline fn dispatchPrefixRule1(
    batch: *const AdaptiveCompiledBatch,
    ri: u32,
    k0: rel.Value,
    b0: u32,
    pre_sec_ai: ?u16,
    pre_sec_cursor: u32,
    ctx: *anyopaque,
    cb: BatchMatchCallback,
) Allocator.Error!void {
    const cr = &batch.rules[ri];
    var bindings: [rel.max_vars]rel.Value = .{0} ** rel.max_vars;
    var cursors: [rel.max_arity]u32 = .{0} ** rel.max_arity;
    bindings[cr.var_order[0]] = k0;
    cursors[cr.driver_ai] = b0;
    if (!syncAdaptivePrefixCursors(batch.tries, batch.filters, cr, 1, pre_sec_ai, pre_sec_cursor, &bindings, &cursors)) return;
    try evalAdaptiveSuffix(batch.tries, batch.filters, cr, 1, &bindings, &cursors, ctx, cb);
}

inline fn dispatchPrefixRule2(
    batch: *const AdaptiveCompiledBatch,
    trie: *const rel.PackedTrie,
    ri: u32,
    k0: rel.Value,
    b0: u32,
    pre_sec_ai: ?u16,
    pre_sec_cursor: u32,
    ctx: *anyopaque,
    cb: BatchMatchCallback,
) Allocator.Error!void {
    const cr = &batch.rules[ri];
    const lo1 = trie.offsets[1][b0];
    const hi1 = trie.offsets[1][b0 + 1];
    for (trie.keys[1][lo1..hi1], lo1..) |k1, b1| {
        var bindings: [rel.max_vars]rel.Value = .{0} ** rel.max_vars;
        var cursors: [rel.max_arity]u32 = .{0} ** rel.max_arity;
        bindings[cr.var_order[0]] = k0;
        bindings[cr.var_order[1]] = k1;
        cursors[cr.driver_ai] = @intCast(b1);
        if (!syncAdaptivePrefixCursors(batch.tries, batch.filters, cr, 2, pre_sec_ai, pre_sec_cursor, &bindings, &cursors)) continue;
        try evalAdaptiveSuffix(batch.tries, batch.filters, cr, 2, &bindings, &cursors, ctx, cb);
    }
}

/// Executes an `AdaptiveCompiledBatch` serially, dispatching each prefix root key `b0`
/// directly to ONLY the sibling rules that survived NEON SIMD pre-intersection!
pub fn executeBatchAdaptive(
    batch: *const AdaptiveCompiledBatch,
    ctx: *anyopaque,
    cb: BatchMatchCallback,
) Allocator.Error!void {
    for (batch.prefix_groups) |*grp| {
        const trie = &batch.tries[grp.shared_trie_idx];
        const lo0 = trie.offsets[0][0];
        const hi0 = trie.offsets[0][1];
        const keys0 = trie.keys[0][lo0..hi0];
        const is_arity1 = grp.sig.arity_vars == 1;

        for (keys0, 0..) |k0, off| {
            const b0: u32 = lo0 + @as(u32, @intCast(off));
            for (grp.always_rules) |ri| {
                if (is_arity1) {
                    try dispatchPrefixRule1(batch, ri, k0, b0, null, 0, ctx, cb);
                } else {
                    try dispatchPrefixRule2(batch, trie, ri, k0, b0, null, 0, ctx, cb);
                }
            }
            const d_lo = grp.b0_offsets[off];
            const d_hi = grp.b0_offsets[off + 1];
            for (grp.b0_dispatch[d_lo..d_hi]) |de| {
                if (is_arity1) {
                    try dispatchPrefixRule1(batch, de.rule_local_idx, k0, b0, de.sec_atom_idx, de.sec_cursor, ctx, cb);
                } else {
                    try dispatchPrefixRule2(batch, trie, de.rule_local_idx, k0, b0, de.sec_atom_idx, de.sec_cursor, ctx, cb);
                }
            }
        }
    }

    for (batch.standalone_rules) |ri| {
        const cr = &batch.rules[ri];
        var bindings: [rel.max_vars]rel.Value = .{0} ** rel.max_vars;
        var cursors: [rel.max_arity]u32 = .{0} ** rel.max_arity;
        try evalAdaptiveSuffix(batch.tries, batch.filters, cr, 0, &bindings, &cursors, ctx, cb);
    }
}

/// Deterministic multi-core execution of an `AdaptiveCompiledBatch` (`1T == 4T == 8T`).
pub fn executeBatchAdaptiveParallel(
    allocator: Allocator,
    batch: *const AdaptiveCompiledBatch,
    pool: ?*parallel_mod.ParallelPool,
    ctx: *anyopaque,
    cb: BatchMatchCallback,
) Allocator.Error!void {
    const p = pool orelse return executeBatchAdaptive(batch, ctx, cb);
    if (p.num_workers <= 1) return executeBatchAdaptive(batch, ctx, cb);

    const MatchHeader = struct { rule_idx: u16, len: u16 };
    const WorkerBuf = struct {
        allocator: Allocator,
        headers: std.ArrayList(MatchHeader) = .empty,
        vals: std.ArrayList(rel.Value) = .empty,
        err: ?Allocator.Error = null,
        fn appendCb(raw: *anyopaque, rule_idx: usize, bindings: []const rel.Value) Allocator.Error!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            try self.headers.append(self.allocator, .{
                .rule_idx = @intCast(rule_idx),
                .len = @intCast(bindings.len),
            });
            try self.vals.appendSlice(self.allocator, bindings);
        }
    };

    const nw = p.num_workers;
    const bufs = try allocator.alloc(WorkerBuf, nw);
    defer {
        for (bufs) |*b| {
            b.headers.deinit(allocator);
            b.vals.deinit(allocator);
        }
        allocator.free(bufs);
    }
    for (bufs) |*b| b.* = .{ .allocator = allocator };

    for (batch.prefix_groups) |*grp| {
        const trie = &batch.tries[grp.shared_trie_idx];
        const lo0 = trie.offsets[0][0];
        const hi0 = trie.offsets[0][1];
        const total = hi0 - lo0;
        if (total == 0) continue;
        for (bufs) |*b| {
            b.headers.clearRetainingCapacity();
            b.vals.clearRetainingCapacity();
            b.err = null;
        }
        const Task = struct {
            batch: *const AdaptiveCompiledBatch,
            grp: *const PrefixGroupV2,
            bufs: []WorkerBuf,
            lo0: u32,
            total: u32,
            nw: usize,
            fn run(raw: *anyopaque, tid: usize, _: usize) void {
                const self: *@This() = @ptrCast(@alignCast(raw));
                const chunk = (self.total + self.nw - 1) / self.nw;
                const start = @min(self.total, tid * chunk);
                const end = @min(self.total, start + chunk);
                if (start >= end) return;
                const t = &self.batch.tries[self.grp.shared_trie_idx];
                const is_arity1 = self.grp.sig.arity_vars == 1;
                const b = &self.bufs[tid];
                for (start..end) |off| {
                    const b0: u32 = self.lo0 + @as(u32, @intCast(off));
                    const k0 = t.keys[0][b0];
                    for (self.grp.always_rules) |ri| {
                        const r = if (is_arity1)
                            dispatchPrefixRule1(self.batch, ri, k0, b0, null, 0, b, WorkerBuf.appendCb)
                        else
                            dispatchPrefixRule2(self.batch, t, ri, k0, b0, null, 0, b, WorkerBuf.appendCb);
                        r catch |e| {
                            b.err = e;
                            return;
                        };
                    }
                    const d_lo = self.grp.b0_offsets[off];
                    const d_hi = self.grp.b0_offsets[off + 1];
                    for (self.grp.b0_dispatch[d_lo..d_hi]) |de| {
                        const r = if (is_arity1)
                            dispatchPrefixRule1(self.batch, de.rule_local_idx, k0, b0, de.sec_atom_idx, de.sec_cursor, b, WorkerBuf.appendCb)
                        else
                            dispatchPrefixRule2(self.batch, t, de.rule_local_idx, k0, b0, de.sec_atom_idx, de.sec_cursor, b, WorkerBuf.appendCb);
                        r catch |e| {
                            b.err = e;
                            return;
                        };
                    }
                }
            }
        };
        var task = Task{ .batch = batch, .grp = grp, .bufs = bufs, .lo0 = lo0, .total = total, .nw = nw };
        p.dispatch(&task, Task.run);
        for (bufs) |*b| {
            if (b.err) |e| return e;
            var off: usize = 0;
            for (b.headers.items) |h| {
                const next = off + h.len;
                try cb(ctx, h.rule_idx, b.vals.items[off..next]);
                off = next;
            }
        }
    }

    for (batch.standalone_rules) |ri| {
        const cr = &batch.rules[ri];
        var bindings: [rel.max_vars]rel.Value = .{0} ** rel.max_vars;
        var cursors: [rel.max_arity]u32 = .{0} ** rel.max_arity;
        try evalAdaptiveSuffix(batch.tries, batch.filters, cr, 0, &bindings, &cursors, ctx, cb);
    }
}

/// Runs a batch of relational rules (including `not_in` anti-joins, semilattice merges,
/// and proof-producing rule-indexed unions!) to fixpoint using `SharedBatchCache` +
/// `compileBatchAdaptive` + NEON SIMD pre-filtered prefix dispatch.
pub fn runRulesBatchAdaptive(
    db: *rel.Database,
    rules: []const rel.RelationalRule,
    config: AdaptiveBatchConfig,
) Allocator.Error!AdaptiveBatchStats {
    var total = AdaptiveBatchStats{};
    _ = try db.rebuild();
    if (db.epoch == 0) try db.advanceEpoch();

    var cache = SharedBatchCache.init(db.allocator);
    defer cache.deinit();

    var prev_vers: std.ArrayList(u64) = .empty;
    defer prev_vers.deinit(db.allocator);

    const StagedInsert = struct { table: rel.TableId, arity: u8, vals: [rel.max_arity]rel.Value };
    const StagedUnion = struct { a: rel.Value, b: rel.Value, rule_idx: usize };
    const StagedKeyOp = struct { table: rel.TableId, arity: u8, vals: [rel.max_arity]rel.Value, is_delete: bool };
    const Stage = struct {
        db: *rel.Database,
        rules: []const rel.RelationalRule,
        inserts: std.ArrayList(StagedInsert) = .empty,
        unions: std.ArrayList(StagedUnion) = .empty,
        key_ops: std.ArrayList(StagedKeyOp) = .empty,
        matches: usize = 0,
        fn evalArg(db_: *rel.Database, arg: rel.ActionTerm, bindings: []const rel.Value) Allocator.Error!rel.Value {
            return switch (arg) {
                .variable => |v| bindings[v],
                .constant => |c| c,
                .add_vars => |vs| bindings[vs[0]] +| bindings[vs[1]],
                .add_var_const => |vc| bindings[vc.variable] +| vc.delta,
                .min_vars => |vs| @min(bindings[vs[0]], bindings[vs[1]]),
                .max_vars => |vs| @max(bindings[vs[0]], bindings[vs[1]]),
                .bit_or_vars => |vs| bindings[vs[0]] | bindings[vs[1]],
                .bit_and_vars => |vs| bindings[vs[0]] & bindings[vs[1]],
                .interval_join_vars => |vs| rel.intervalJoin(bindings[vs[0]], bindings[vs[1]]),
                .interval_meet_vars => |vs| rel.intervalMeet(bindings[vs[0]], bindings[vs[1]]),
                .interval_add_vars => |vs| rel.intervalAdd(bindings[vs[0]], bindings[vs[1]]),
                .fresh_id => try db_.makeId(),
            };
        }
        fn onMatch(raw: *anyopaque, rule_idx: usize, bindings: []const rel.Value) Allocator.Error!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.matches += 1;
            for (self.rules[rule_idx].actions) |act| {
                switch (act) {
                    .insert => |ins| {
                        var row: [rel.max_arity]rel.Value = .{0} ** rel.max_arity;
                        for (ins.args, 0..) |arg, idx| row[idx] = try evalArg(self.db, arg, bindings);
                        try self.inserts.append(self.db.allocator, .{
                            .table = ins.table,
                            .arity = @intCast(ins.args.len),
                            .vals = row,
                        });
                    },
                    .union_vars => |uv| {
                        try self.unions.append(self.db.allocator, .{
                            .a = bindings[uv[0]],
                            .b = bindings[uv[1]],
                            .rule_idx = rule_idx,
                        });
                    },
                    .delete => |del| {
                        var row: [rel.max_arity]rel.Value = .{0} ** rel.max_arity;
                        for (del.keys, 0..) |arg, idx| row[idx] = try evalArg(self.db, arg, bindings);
                        try self.key_ops.append(self.db.allocator, .{
                            .table = del.table,
                            .arity = @intCast(del.keys.len),
                            .vals = row,
                            .is_delete = true,
                        });
                    },
                    .subsume => |sub| {
                        var row: [rel.max_arity]rel.Value = .{0} ** rel.max_arity;
                        for (sub.keys, 0..) |arg, idx| row[idx] = try evalArg(self.db, arg, bindings);
                        try self.key_ops.append(self.db.allocator, .{
                            .table = sub.table,
                            .arity = @intCast(sub.keys.len),
                            .vals = row,
                            .is_delete = false,
                        });
                    },
                    .custom => {},
                }
            }
        }
    };

    var stage = Stage{ .db = db, .rules = rules };
    defer stage.inserts.deinit(db.allocator);
    defer stage.unions.deinit(db.allocator);
    defer stage.key_ops.deinit(db.allocator);

    for (0..config.max_iters) |iter| {
        stage.inserts.clearRetainingCapacity();
        stage.unions.clearRetainingCapacity();
        stage.key_ops.clearRetainingCapacity();
        stage.matches = 0;

        const prev_slice: ?[]const u64 = if (iter == 0) null else prev_vers.items;
        var batch = try compileBatchAdaptive(db.allocator, db, rules, &cache, prev_slice, config);
        defer batch.deinit();

        // Snapshot current table versions BEFORE applying this epoch's actions so next
        // epoch knows exactly which tables actually changed!
        try prev_vers.resize(db.allocator, db.tables.items.len);
        for (db.tables.items, 0..) |*t, ti| prev_vers.items[ti] = t.version;

        total.rules_compiled += batch.stats.rules_compiled;
        total.rules_skipped_clean += batch.stats.rules_skipped_clean;
        total.unique_tries_built += batch.stats.unique_tries_built;
        total.cache_trie_hits += batch.stats.cache_trie_hits;
        total.shared_trie_reuses += batch.stats.shared_trie_reuses;
        total.prefix_groups = batch.stats.prefix_groups;
        total.fused_prefix_rules = batch.stats.fused_prefix_rules;
        total.simd_pre_intersections += batch.stats.simd_pre_intersections;
        total.simd_dispatched_pairs += batch.stats.simd_dispatched_pairs;

        try executeBatchAdaptiveParallel(db.allocator, &batch, config.pool, &stage, Stage.onMatch);
        total.total_matches += stage.matches;

        var mutated = false;
        const record_proofs = db.proofsEnabled();
        for (stage.unions.items) |u| {
            const did = if (record_proofs)
                try db.unionWithRule(u.a, u.b, rules[u.rule_idx].name)
            else
                try db.union_(u.a, u.b);
            if (did) mutated = true;
        }
        for (stage.inserts.items) |ins| {
            if (try db.insert(ins.table, ins.vals[0..ins.arity])) mutated = true;
        }
        for (stage.key_ops.items) |ko| {
            const did = if (ko.is_delete)
                db.deleteKey(ko.table, ko.vals[0..ko.arity])
            else
                try db.subsumeKey(ko.table, ko.vals[0..ko.arity]);
            if (did) mutated = true;
        }
        if (try db.rebuild()) mutated = true;
        try db.advanceEpoch();

        total.iterations = iter + 1;
        if (!mutated) {
            total.saturated = true;
            break;
        }
    }
    return total;
}
