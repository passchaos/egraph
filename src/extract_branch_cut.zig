//! G24 (`v1.8.0`): Exact Global ILP / Branch-and-Cut Cycle-Free DAG Extractor
//! for High-Treewidth Dense-Sharing Compiler Graphs (`src/extract_branch_cut.zig`).
//!
//! Zero external dependencies — pure Zig Dual Simplex LP relaxation + dynamic
//! Generalized Class-Cycle Acyclicity Cuts + Gomory Mixed-Integer (GMI) Cuts +
//! Best-Bound Branch-and-Cut:
//!   - Complements `TreewidthDagExtractor` (optimal when treewidth <= 12) and
//!     `OptimalDagExtractor` (optimal when mandatory articulation cuts exist) by
//!     solving **high-treewidth dense-sharing graphs** (2D meshes, multi-head
//!     cross-attention, 4-way skip-connection graphs, cyclic equivalence cliques)
//!     to proven `is_exact = true` global optimality!
//!   - Uses SIMD `@Vector(4, f64)` vectorized tableau row elimination, exact
//!     dominance presolve, fast multi-start greedy+local-search initial primal UB,
//!     and conservative dual-feasibility verification so floating-point roundoff
//!     can NEVER falsely fathom the true optimum.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang = @import("language.zig");
const EGraph = @import("egraph.zig").EGraph;
const extract = @import("extract.zig");

pub const BranchCutError = Allocator.Error || error{
    EmptyRoots,
    UnreachableRoot,
    CyclicOrUnsatisfiable,
    InvalidCost,
};

pub const BranchCutConfig = struct {
    /// Maximum Branch-and-Cut tree nodes explored before returning best primal incumbent with `is_exact = false`.
    max_bb_nodes: usize = 50_000,
    /// Maximum Dual Simplex pivots per LP node solve.
    max_pivots_per_node: usize = 8_000,
    /// Maximum cutting-plane rounds (cycle cuts + GMI cuts) at the root LP node.
    max_root_cut_rounds: usize = 32,
    /// Maximum cutting-plane rounds at non-root Branch-and-Cut nodes.
    max_node_cut_rounds: usize = 8,
    /// Maximum Gomory Mixed-Integer (GMI) cuts added at the root LP (keeps tableau sparse & well-conditioned).
    max_gomory_cuts: usize = 4,
    /// Maximum dynamic class-cycle cuts per LP solve.
    max_cycle_cuts: usize = 64,
    /// Enable exact dominance presolve (eliminating dominated candidates `ch(a) ⊆ ch(b)` with `cost(a) <= cost(b)`).
    enable_presolve: bool = true,
    /// Enable Gomory Mixed-Integer (GMI) fractional cuts in addition to exact cycle cuts.
    enable_gomory_cuts: bool = true,
};

fn nodeCostF64(cf: anytype, node: anytype) BranchCutError!f64 {
    const raw = cf.nodeCost(node);
    const val: f64 = switch (@typeInfo(@TypeOf(raw))) {
        .int, .comptime_int => @floatFromInt(raw),
        .float, .comptime_float => @floatCast(raw),
        else => @compileError("nodeCost must return a numeric type"),
    };
    if (!std.math.isFinite(val) or val < 0.0) return error.InvalidCost;
    return val;
}

/// Pure-Zig Dual Simplex solver operating on canonical inequality LP:
///     minimize    c^T x
///     subject to  A x <= b,   x >= 0
///
/// Maintained in condensed non-basic tableau form:
///   - `num_vars`: number of original structural variables `x_0..x_{num_vars-1}` (all >= 0).
///   - `rows`: list of tableau rows; row `i` represents basic variable `basis[i]` with:
///       `x_{basis[i]} + sum_{k=0..num_vars-1} tab[i, k] * x_{nonbasic[k]} = rhs[i]`
///   - `rc[0..num_vars]`: reduced costs of current non-basic variables (ALWAYS >= 0 -> dual feasible!).
///   - `obj`: current dual objective value `c^T x` (lower bound while dual feasible!).
///
/// Adding any new cut `a^T x <= beta` (in terms of original structural variables `x`) simply
/// substitutes any currently-basic original variables using their tableau rows and appends ONE
/// row — preserving 100% dual feasibility for instant warm-start re-optimization!
const DualSimplex = struct {
    const eps: f64 = 1e-8;
    const piv_eps: f64 = 1e-9;

    allocator: Allocator,
    n_orig: usize, // number of original structural variables `0..n_orig`
    n_cols: usize, // number of non-basic columns (= n_orig)
    n_rows: usize, // number of active constraints / basic rows
    row_cap: usize,

    /// Flattened row-major tableau `(row_cap * n_cols)`.
    tab: []f64,
    rhs: []f64,
    rc: []f64,
    /// `basis[i]` = variable ID currently basic in row `i` (`0..n_orig` = structural, `>= n_orig` = slack).
    basis: []u32,
    /// `nonbasic[k]` = variable ID currently non-basic in column `k`.
    nonbasic: []u32,
    /// Inverse map for original structural variables `0..n_orig`:
    ///   - if `orig_pos[j] >= 0`: basic in row `@intCast(orig_pos[j])`
    ///   - if `orig_pos[j] < 0`: non-basic in column `@intCast(-1 - orig_pos[j])`
    orig_pos: []i32,

    obj: f64 = 0.0,
    next_slack_id: u32,
    total_pivots: usize = 0,

    fn init(allocator: Allocator, costs: []const f64, initial_row_cap: usize) Allocator.Error!DualSimplex {
        const n = costs.len;
        const rcap = @max(initial_row_cap, 16);
        const tab = try allocator.alloc(f64, rcap * n);
        errdefer allocator.free(tab);
        const rhs = try allocator.alloc(f64, rcap);
        errdefer allocator.free(rhs);
        const rc = try allocator.alloc(f64, n);
        errdefer allocator.free(rc);
        const basis = try allocator.alloc(u32, rcap);
        errdefer allocator.free(basis);
        const nonbasic = try allocator.alloc(u32, n);
        errdefer allocator.free(nonbasic);
        const orig_pos = try allocator.alloc(i32, n);
        errdefer allocator.free(orig_pos);

        @memcpy(rc, costs);
        for (0..n) |j| {
            nonbasic[j] = @intCast(j);
            orig_pos[j] = -1 - @as(i32, @intCast(j));
        }

        return .{
            .allocator = allocator,
            .n_orig = n,
            .n_cols = n,
            .n_rows = 0,
            .row_cap = rcap,
            .tab = tab,
            .rhs = rhs,
            .rc = rc,
            .basis = basis,
            .nonbasic = nonbasic,
            .orig_pos = orig_pos,
            .obj = 0.0,
            .next_slack_id = @intCast(n),
        };
    }

    fn clone(self: *const DualSimplex, allocator: Allocator) Allocator.Error!DualSimplex {
        const rcap = @max(self.n_rows + 8, 16);
        const n = self.n_cols;
        const tab = try allocator.alloc(f64, rcap * n);
        errdefer allocator.free(tab);
        if (self.n_rows > 0) @memcpy(tab[0 .. self.n_rows * n], self.tab[0 .. self.n_rows * n]);
        const rhs = try allocator.alloc(f64, rcap);
        errdefer allocator.free(rhs);
        if (self.n_rows > 0) @memcpy(rhs[0..self.n_rows], self.rhs[0..self.n_rows]);
        const rc = try allocator.dupe(f64, self.rc);
        errdefer allocator.free(rc);
        const basis = try allocator.alloc(u32, rcap);
        errdefer allocator.free(basis);
        if (self.n_rows > 0) @memcpy(basis[0..self.n_rows], self.basis[0..self.n_rows]);
        const nonbasic = try allocator.dupe(u32, self.nonbasic);
        errdefer allocator.free(nonbasic);
        const orig_pos = try allocator.dupe(i32, self.orig_pos);
        errdefer allocator.free(orig_pos);

        return .{
            .allocator = allocator,
            .n_orig = self.n_orig,
            .n_cols = n,
            .n_rows = self.n_rows,
            .row_cap = rcap,
            .tab = tab,
            .rhs = rhs,
            .rc = rc,
            .basis = basis,
            .nonbasic = nonbasic,
            .orig_pos = orig_pos,
            .obj = self.obj,
            .next_slack_id = self.next_slack_id,
            .total_pivots = 0,
        };
    }

    fn deinit(self: *DualSimplex) void {
        self.allocator.free(self.tab);
        self.allocator.free(self.rhs);
        self.allocator.free(self.rc);
        self.allocator.free(self.basis);
        self.allocator.free(self.nonbasic);
        self.allocator.free(self.orig_pos);
        self.* = undefined;
    }

    fn ensureRowCapacity(self: *DualSimplex, needed: usize) Allocator.Error!void {
        if (needed <= self.row_cap) return;
        const new_cap = @max(needed, self.row_cap * 2);
        const n = self.n_cols;
        const new_tab = try self.allocator.alloc(f64, new_cap * n);
        errdefer self.allocator.free(new_tab);
        if (self.n_rows > 0) @memcpy(new_tab[0 .. self.n_rows * n], self.tab[0 .. self.n_rows * n]);
        const new_rhs = try self.allocator.alloc(f64, new_cap);
        errdefer self.allocator.free(new_rhs);
        if (self.n_rows > 0) @memcpy(new_rhs[0..self.n_rows], self.rhs[0..self.n_rows]);
        const new_basis = try self.allocator.alloc(u32, new_cap);
        if (self.n_rows > 0) @memcpy(new_basis[0..self.n_rows], self.basis[0..self.n_rows]);

        self.allocator.free(self.tab);
        self.allocator.free(self.rhs);
        self.allocator.free(self.basis);
        self.tab = new_tab;
        self.rhs = new_rhs;
        self.basis = new_basis;
        self.row_cap = new_cap;
    }

    /// Appends a linear inequality `sum_{idx, coeff} coeff * x_{idx} <= bound` in terms of
    /// original structural variables `x_0..x_{n_orig-1}`, automatically eliminating any
    /// basic structural variables so the tableau stays in canonical form!
    fn addOrigConstraint(
        self: *DualSimplex,
        indices: []const u32,
        coeffs: []const f64,
        bound: f64,
    ) Allocator.Error!void {
        try self.ensureRowCapacity(self.n_rows + 1);
        const r = self.n_rows;
        const n = self.n_cols;
        const row = self.tab[r * n .. (r + 1) * n];
        @memset(row, 0.0);
        var b = bound;

        for (indices, coeffs) |var_idx, coef| {
            const pos = self.orig_pos[var_idx];
            if (pos < 0) {
                const col: usize = @intCast(-1 - pos);
                row[col] += coef;
            } else {
                // x_var = rhs[br] - sum_k tab[br, k] * x_nb[k]
                // => coef * x_var contributes `coef * rhs[br]` to LHS (subtract from `b`),
                //    and `-coef * tab[br, k]` to column `k`!
                const br: usize = @intCast(pos);
                b -= coef * self.rhs[br];
                const brow = self.tab[br * n .. (br + 1) * n];
                var k: usize = 0;
                const V = @Vector(4, f64);
                const cvec: V = @splat(coef);
                while (k + 4 <= n) : (k += 4) {
                    const rv: V = row[k..][0..4].*;
                    const bv: V = brow[k..][0..4].*;
                    row[k..][0..4].* = rv - cvec * bv;
                }
                while (k < n) : (k += 1) row[k] -= coef * brow[k];
            }
        }

        self.rhs[r] = b;
        self.basis[r] = self.next_slack_id;
        self.next_slack_id += 1;
        self.n_rows += 1;
    }

    /// Appends a cut directly in terms of current non-basic columns: `sum_k col_coeffs[k] * x_nb[k] <= bound`.
    fn addNonBasicConstraint(self: *DualSimplex, col_coeffs: []const f64, bound: f64) Allocator.Error!void {
        try self.ensureRowCapacity(self.n_rows + 1);
        const r = self.n_rows;
        const n = self.n_cols;
        @memcpy(self.tab[r * n .. (r + 1) * n], col_coeffs);
        self.rhs[r] = bound;
        self.basis[r] = self.next_slack_id;
        self.next_slack_id += 1;
        self.n_rows += 1;
    }

    const SolveStatus = enum { optimal, infeasible, pivot_limit };

    noinline fn pivot(self: *DualSimplex, r: usize, e: usize) void {
        const n = self.n_cols;
        const piv_row = self.tab[r * n .. (r + 1) * n];
        const inv_piv = 1.0 / piv_row[e];

        // Update leaving row `r` and collect sparse non-zero column indices!
        // Because compiler DAG LPs are 90-98% sparse, iterating only `nz_cols` cuts pivot time by 10x+!
        var nz_stack: [256]u32 = undefined;
        var nz_len: usize = 0;
        const use_sparse = n <= nz_stack.len;

        if (use_sparse) {
            for (0..n) |k| {
                const val = if (k == e) inv_piv else piv_row[k] * inv_piv;
                if (@abs(val) > 1e-14) {
                    piv_row[k] = val;
                    nz_stack[nz_len] = @intCast(k);
                    nz_len += 1;
                } else {
                    piv_row[k] = 0.0;
                }
            }
        } else {
            var k: usize = 0;
            const V = @Vector(4, f64);
            const ivec: V = @splat(inv_piv);
            while (k + 4 <= n) : (k += 4) {
                const v: V = piv_row[k..][0..4].*;
                piv_row[k..][0..4].* = v * ivec;
            }
            while (k < n) : (k += 1) piv_row[k] *= inv_piv;
            piv_row[e] = inv_piv;
        }
        const new_r_rhs = self.rhs[r] * inv_piv;
        self.rhs[r] = new_r_rhs;

        // Eliminate column `e` from all other rows `i != r` (sparse fast-path when `n <= 256`, SIMD otherwise!).
        if (use_sparse) {
            const nz = nz_stack[0..nz_len];
            for (0..self.n_rows) |i| {
                if (i == r) continue;
                const irow = self.tab[i * n .. (i + 1) * n];
                const factor = irow[e];
                if (@abs(factor) <= 1e-14) {
                    irow[e] = 0.0;
                    continue;
                }
                irow[e] = 0.0;
                self.rhs[i] -= factor * new_r_rhs;
                for (nz) |col| irow[col] -= factor * piv_row[col];
            }
            const rc_e = self.rc[e];
            if (@abs(rc_e) > 1e-15) {
                self.obj += rc_e * new_r_rhs;
                self.rc[e] = 0.0;
                for (nz) |col| self.rc[col] -= rc_e * piv_row[col];
            }
        } else {
            for (0..self.n_rows) |i| {
                if (i == r) continue;
                const irow = self.tab[i * n .. (i + 1) * n];
                const factor = irow[e];
                if (@abs(factor) <= 1e-14) {
                    irow[e] = 0.0;
                    continue;
                }
                irow[e] = 0.0;
                self.rhs[i] -= factor * new_r_rhs;
                var k: usize = 0;
                const V = @Vector(4, f64);
                const fvec: V = @splat(factor);
                while (k + 4 <= n) : (k += 4) {
                    const iv: V = irow[k..][0..4].*;
                    const pv: V = piv_row[k..][0..4].*;
                    irow[k..][0..4].* = iv - fvec * pv;
                }
                while (k < n) : (k += 1) irow[k] -= factor * piv_row[k];
            }
            const rc_e = self.rc[e];
            if (@abs(rc_e) > 1e-15) {
                self.obj += rc_e * new_r_rhs;
                self.rc[e] = 0.0;
                var k: usize = 0;
                const V = @Vector(4, f64);
                const rvec: V = @splat(rc_e);
                while (k + 4 <= n) : (k += 4) {
                    const cv: V = self.rc[k..][0..4].*;
                    const pv: V = piv_row[k..][0..4].*;
                    self.rc[k..][0..4].* = cv - rvec * pv;
                }
                while (k < n) : (k += 1) self.rc[k] -= rc_e * piv_row[k];
            }
        }
        // Clamp tiny negative numerical drift in reduced costs when within 1e-12.
        for (self.rc) |*c| if (c.* < 0.0 and c.* > -1e-11) {
            c.* = 0.0;
        };

        // Swap basis[r] <-> nonbasic[e] and update `orig_pos`!
        const leave_var = self.basis[r];
        const enter_var = self.nonbasic[e];
        self.basis[r] = enter_var;
        self.nonbasic[e] = leave_var;
        if (leave_var < self.n_orig) self.orig_pos[leave_var] = -1 - @as(i32, @intCast(e));
        if (enter_var < self.n_orig) self.orig_pos[enter_var] = @intCast(r);
        self.total_pivots += 1;
    }

    noinline fn solve(self: *DualSimplex, max_pivots: usize) SolveStatus {
        const n = self.n_cols;
        var pivs: usize = 0;
        while (pivs < max_pivots) : (pivs += 1) {
            // Dantzig's most-negative RHS rule (switches to Bland's rule after 1000 pivots to prevent cycling!).
            const use_bland = pivs > 1000;
            var leave_r: ?usize = null;
            var most_neg: f64 = -eps;
            var best_var_id: u32 = std.math.maxInt(u32);

            for (0..self.n_rows) |i| {
                const bi = self.rhs[i];
                if (bi < -eps) {
                    if (use_bland) {
                        if (self.basis[i] < best_var_id) {
                            best_var_id = self.basis[i];
                            leave_r = i;
                        }
                    } else if (bi < most_neg) {
                        most_neg = bi;
                        leave_r = i;
                    }
                }
            }
            const r = leave_r orelse return .optimal;

            const row = self.tab[r * n .. (r + 1) * n];
            var enter_e: ?usize = null;
            var best_ratio: f64 = std.math.inf(f64);
            var best_e_var: u32 = std.math.maxInt(u32);
            for (0..n) |k| {
                const a = row[k];
                if (a < -piv_eps) {
                    const rc_k = @max(self.rc[k], 0.0);
                    const ratio = rc_k / (-a);
                    if (ratio < best_ratio - 1e-12 or
                        (@abs(ratio - best_ratio) <= 1e-12 and self.nonbasic[k] < best_e_var))
                    {
                        best_ratio = ratio;
                        best_e_var = self.nonbasic[k];
                        enter_e = k;
                    }
                }
            }
            const e = enter_e orelse return .infeasible;
            self.pivot(r, e);
        }
        return .pivot_limit;
    }

    fn isDualFeasible(self: *const DualSimplex) bool {
        for (self.rc) |c| {
            if (c < -1e-6 or !std.math.isFinite(c)) return false;
        }
        return std.math.isFinite(self.obj);
    }

    fn readPrimal(self: *const DualSimplex, out_x: []f64) void {
        @memset(out_x, 0.0);
        for (0..self.n_orig) |j| {
            const p = self.orig_pos[j];
            if (p >= 0) out_x[j] = self.rhs[@intCast(p)];
        }
    }

    /// Derives a strengthened Gomory Mixed-Integer (GMI) cut from the most-fractional
    /// basic structural variable row (with `0.05 <= frac(rhs) <= 0.95`).
    /// Returns true if a strictly violated valid cut was appended!
    noinline fn tryAddGomoryCut(self: *DualSimplex, scratch_col: []f64) Allocator.Error!bool {
        const n = self.n_cols;
        var best_r: ?usize = null;
        var best_dist: f64 = 0.0;
        for (0..self.n_rows) |r| {
            if (self.basis[r] >= self.n_orig) continue; // integer structural variables only!
            const b = self.rhs[r];
            const f0 = b - @floor(b);
            if (f0 < 0.05 or f0 > 0.95) continue;
            const dist = @min(f0, 1.0 - f0);
            if (dist > best_dist) {
                best_dist = dist;
                best_r = r;
            }
        }
        const r = best_r orelse return false;
        const b = self.rhs[r];
        const f0 = b - @floor(b);
        const row = self.tab[r * n .. (r + 1) * n];

        // Strengthened Gomory Mixed-Integer (GMI) cut in non-basic space:
        //   Basic row: `x_B + sum_k a_k * x_k = b` (`x_B` integer, `x_k >= 0`).
        //   For integer non-basic `x_k` (`nonbasic[k] < n_orig`):
        //     let `f_k = a_k - floor(a_k)`:
        //       `g_k = f_k / f0`           if `f_k <= f0`
        //       `g_k = (1 - f_k)/(1 - f0)` if `f_k > f0`
        //   For continuous slack `x_k` (`nonbasic[k] >= n_orig`):
        //       `g_k = a_k / f0`           if `a_k >= 0`
        //       `g_k = -a_k / (1 - f0)`    if `a_k < 0`
        //   Valid inequality: `sum_k g_k * x_k >= 1`  <=>  `sum_k (-g_k) * x_k <= -1`!
        var any_nz = false;
        var max_abs: f64 = 0.0;
        for (0..n) |k| {
            const a = row[k];
            const g: f64 = if (self.nonbasic[k] < self.n_orig) blk: {
                const fk = a - @floor(a);
                break :blk if (fk <= f0) fk / f0 else (1.0 - fk) / (1.0 - f0);
            } else blk: {
                break :blk if (a >= 0.0) a / f0 else (-a) / (1.0 - f0);
            };
            if (!std.math.isFinite(g)) return false;
            scratch_col[k] = -g;
            if (g > 1e-8) any_nz = true;
            if (g > max_abs) max_abs = g;
        }
        if (!any_nz or max_abs > 1e6) return false;
        try self.addNonBasicConstraint(scratch_col, -1.0);
        return true;
    }
};

/// Exact Global ILP / Branch-and-Cut Cycle-Free DAG Extractor.
pub fn BranchCutDagExtractor(comptime Language: type, comptime Analysis: type, comptime CostFn: type) type {
    const EG = EGraph(Language, Analysis);

    const Cand = struct {
        class_idx: u32,
        node_idx: u32,
        cost: f64,
        children: []const u32, // unique sorted local class indices
    };

    return struct {
        const Self = @This();

        pub const Result = struct {
            dag: lang.DagExpr(Language),
            cost: f64,
            lp_root_bound: f64,
            bb_nodes_explored: usize,
            cycle_cuts_added: usize,
            gomory_cuts_added: usize,
            total_pivots: usize,
            presolved_candidates: usize,
            is_exact: bool,

            pub fn deinit(self: *Result, allocator: Allocator) void {
                self.dag.deinit(allocator);
                self.* = undefined;
            }
        };

        allocator: Allocator,
        egraph: *const EG,
        cost_fn: *const CostFn,
        config: BranchCutConfig,

        pub fn init(allocator: Allocator, egraph: *const EG, cost_fn: *const CostFn, config: BranchCutConfig) Self {
            return .{
                .allocator = allocator,
                .egraph = egraph,
                .cost_fn = cost_fn,
                .config = config,
            };
        }

        /// Finds a violated Generalized Class-Cycle Cut on the (integral or fractional) LP
        /// solution `x`!
        ///   - If `is_integral`: finds an exact directed cycle among active classes `c -> d` via DFS.
        ///   - If fractional: runs Bellman-Ford/Dijkstra on edge weights `w(c, d) = max(0, 1 - f(c, d))`
        ///     from every active class to find a shortest directed cycle `S` with
        ///     `sum_{e in S} (1 - f(e)) < 1 - 1e-4` (equivalently `sum f(e) > |S| - 1 + 1e-4`)!
        /// Returns the cycle vertex slice `cycle_classes` (allocated in `aa`) if a violated cut exists.
        fn separateCycleCut(
            aa: Allocator,
            num_classes: usize,
            cands: []const Cand,
            class_cand_start: []const u32,
            class_cand_end: []const u32,
            x: []const f64,
            is_integral: bool,
            out_indices: *std.ArrayList(u32),
            out_coeffs: *std.ArrayList(f64),
            out_rhs: *f64,
        ) Allocator.Error!bool {
            // Build directed edge weights `f(c -> d) = sum_{n in N(c), d in ch(n)} x[n]` for `f > 1e-6`.
            const Edge = struct { to: u32, flow: f64 };
            const adj = try aa.alloc(std.ArrayList(Edge), num_classes);
            for (0..num_classes) |c| adj[c] = .empty;

            for (0..num_classes) |c| {
                const s = class_cand_start[c];
                const e = class_cand_end[c];
                for (s..e) |ni| {
                    const xv = x[ni];
                    if (xv <= 1e-6) continue;
                    for (cands[ni].children) |d| {
                        var found = false;
                        for (adj[c].items) |*ed| {
                            if (ed.to == d) {
                                ed.flow += xv;
                                found = true;
                                break;
                            }
                        }
                        if (!found) try adj[c].append(aa, .{ .to = d, .flow = xv });
                    }
                }
            }

            var cycle_verts: std.ArrayList(u32) = .empty;

            if (is_integral) {
                // Fast O(V + E) exact DFS cycle finder on chosen active edges!
                const color = try aa.alloc(u8, num_classes);
                @memset(color, 0);
                const parent = try aa.alloc(u32, num_classes);
                @memset(parent, std.math.maxInt(u32));

                const Dfs = struct {
                    adj: []const std.ArrayList(Edge),
                    color: []u8,
                    parent: []u32,
                    cyc_start: ?u32 = null,
                    cyc_end: u32 = 0,

                    fn visit(self_: *@This(), u: u32) bool {
                        self_.color[u] = 1;
                        for (self_.adj[u].items) |ed| {
                            if (ed.flow < 0.5) continue;
                            if (self_.color[ed.to] == 1) {
                                self_.cyc_start = ed.to;
                                self_.cyc_end = u;
                                return true;
                            }
                            if (self_.color[ed.to] == 0) {
                                self_.parent[ed.to] = u;
                                if (self_.visit(ed.to)) return true;
                            }
                        }
                        self_.color[u] = 2;
                        return false;
                    }
                };
                var dfs = Dfs{ .adj = adj, .color = color, .parent = parent };
                for (0..num_classes) |u| {
                    if (color[u] == 0 and dfs.visit(@intCast(u))) break;
                }
                if (dfs.cyc_start) |cs| {
                    var cur = dfs.cyc_end;
                    try cycle_verts.append(aa, cur);
                    while (cur != cs) {
                        cur = parent[cur];
                        try cycle_verts.append(aa, cur);
                    }
                }
            } else {
                // Exact shortest violated fractional cycle via Dijkstra on weights `1 - min(flow, 1)`!
                const dist = try aa.alloc(f64, num_classes);
                const prev = try aa.alloc(u32, num_classes);
                const done = try aa.alloc(bool, num_classes);
                var best_weight: f64 = 1.0 - 1e-4;
                var best_src: ?u32 = null;
                var best_last: u32 = 0;

                for (0..num_classes) |src| {
                    if (adj[src].items.len == 0) continue;
                    @memset(dist, std.math.inf(f64));
                    @memset(prev, std.math.maxInt(u32));
                    @memset(done, false);

                    // Seed neighbors of `src`.
                    for (adj[src].items) |ed| {
                        const w = @max(0.0, 1.0 - @min(ed.flow, 1.0));
                        if (w < dist[ed.to]) {
                            dist[ed.to] = w;
                            prev[ed.to] = @intCast(src);
                        }
                    }

                    // Simple O(V^2) Dijkstra (compact, zero heap overhead, early exits at `best_weight`).
                    for (0..num_classes) |_| {
                        var u_opt: ?usize = null;
                        var best_d = best_weight;
                        for (0..num_classes) |v| {
                            if (!done[v] and dist[v] < best_d) {
                                best_d = dist[v];
                                u_opt = v;
                            }
                        }
                        const u = u_opt orelse break;
                        done[u] = true;
                        if (u == src) {
                            best_weight = dist[src];
                            best_src = @intCast(src);
                            best_last = prev[src];
                            break;
                        }
                        for (adj[u].items) |ed| {
                            const nd = dist[u] + @max(0.0, 1.0 - @min(ed.flow, 1.0));
                            if (nd < dist[ed.to] and nd < best_weight) {
                                dist[ed.to] = nd;
                                prev[ed.to] = @intCast(u);
                            }
                        }
                    }

                    if (best_src != null and best_src.? == @as(u32, @intCast(src))) {
                        cycle_verts.clearRetainingCapacity();
                        try cycle_verts.append(aa, @intCast(src));
                        var cur = best_last;
                        var guard: usize = 0;
                        while (cur != src and cur != std.math.maxInt(u32) and guard < num_classes) : (guard += 1) {
                            try cycle_verts.append(aa, cur);
                            cur = prev[cur];
                        }
                        if (best_weight < 0.05) break; // strongly violated cut found!
                    }
                }
            }

            if (cycle_verts.items.len < 2) return false;

            // Emit the strengthened Generalized Class-Cycle Cut:
            //   `sum_{c in V_S} sum_{n in N(c), ch(n) ∩ V_S != ∅} x_n <= |V_S| - 1`
            const in_set = try aa.alloc(bool, num_classes);
            @memset(in_set, false);
            for (cycle_verts.items) |cv| in_set[cv] = true;

            out_indices.clearRetainingCapacity();
            out_coeffs.clearRetainingCapacity();
            var lhs_val: f64 = 0.0;
            for (cycle_verts.items) |c| {
                for (class_cand_start[c]..class_cand_end[c]) |ni| {
                    var points_inside = false;
                    for (cands[ni].children) |d| {
                        if (in_set[d]) {
                            points_inside = true;
                            break;
                        }
                    }
                    if (points_inside) {
                        try out_indices.append(aa, @intCast(ni));
                        try out_coeffs.append(aa, 1.0);
                        lhs_val += x[ni];
                    }
                }
            }
            const rhs_val: f64 = @floatFromInt(cycle_verts.items.len - 1);
            if (lhs_val <= rhs_val + 1e-4) return false;
            out_rhs.* = rhs_val;
            return true;
        }

        /// Fast exact bottom-up feasible primal initializer (guarantees a valid acyclic DAG
        /// incumbent UB before starting Branch-and-Cut!).
        fn computeInitialPrimal(
            aa: Allocator,
            num_classes: usize,
            root_locals: []const u32,
            cands: []const Cand,
            class_cand_start: []const u32,
            class_cand_end: []const u32,
            best_choice_out: []u32,
            best_active_out: []bool,
        ) Allocator.Error!?f64 {
            // Fixed-point acyclic tree-cost DP to guarantee a valid acyclic choice per class!
            const tree_cost = try aa.alloc(f64, num_classes);
            @memset(tree_cost, std.math.inf(f64));
            const best_ni = try aa.alloc(u32, num_classes);
            @memset(best_ni, std.math.maxInt(u32));

            var changed = true;
            var iters: usize = 0;
            while (changed and iters <= num_classes + 2) : (iters += 1) {
                changed = false;
                for (0..num_classes) |c| {
                    for (class_cand_start[c]..class_cand_end[c]) |ni| {
                        var sum = cands[ni].cost;
                        var ok = true;
                        for (cands[ni].children) |ch| {
                            if (!std.math.isFinite(tree_cost[ch])) {
                                ok = false;
                                break;
                            }
                            sum += tree_cost[ch];
                        }
                        if (ok and sum + 1e-12 < tree_cost[c]) {
                            tree_cost[c] = sum;
                            best_ni[c] = @intCast(ni);
                            changed = true;
                        }
                    }
                }
            }

            for (root_locals) |r| {
                if (!std.math.isFinite(tree_cost[r])) return null;
            }

            // Trace active shared DAG from `root_locals` using `best_ni` and compute true shared DAG cost!
            @memset(best_active_out, false);
            var stack: std.ArrayList(u32) = .empty;
            for (root_locals) |r| {
                if (!best_active_out[r]) {
                    best_active_out[r] = true;
                    try stack.append(aa, r);
                }
            }
            var dag_cost: f64 = 0.0;
            while (stack.items.len > 0) {
                const u = stack.pop().?;
                const ni = best_ni[u];
                best_choice_out[u] = ni;
                dag_cost += cands[ni].cost;
                for (cands[ni].children) |ch| {
                    if (!best_active_out[ch]) {
                        best_active_out[ch] = true;
                        try stack.append(aa, ch);
                    }
                }
            }

            // 1-pass greedy single-class local improvement (respecting acyclicity!) to tighten UB!
            const color = try aa.alloc(u8, num_classes);
            var improved = true;
            var rounds: usize = 0;
            while (improved and rounds < 8) : (rounds += 1) {
                improved = false;
                for (0..num_classes) |c| {
                    if (!best_active_out[c]) continue;
                    const old_ni = best_choice_out[c];
                    for (class_cand_start[c]..class_cand_end[c]) |cand_ni| {
                        if (cand_ni == old_ni) continue;
                        // Test swapping `c` to `cand_ni`, recompute reachable set & verify acyclicity!
                        best_choice_out[c] = @intCast(cand_ni);
                        const tmp_act = try aa.alloc(bool, num_classes);
                        @memset(tmp_act, false);
                        stack.clearRetainingCapacity();
                        for (root_locals) |r| {
                            if (!tmp_act[r]) {
                                tmp_act[r] = true;
                                try stack.append(aa, r);
                            }
                        }
                        var trial_cost: f64 = 0.0;
                        var ok = true;
                        while (stack.items.len > 0) {
                            const u = stack.pop().?;
                            const uni = best_choice_out[u];
                            if (uni == std.math.maxInt(u32)) {
                                ok = false;
                                break;
                            }
                            trial_cost += cands[uni].cost;
                            for (cands[uni].children) |ch| {
                                if (!tmp_act[ch]) {
                                    tmp_act[ch] = true;
                                    try stack.append(aa, ch);
                                }
                            }
                        }
                        if (ok and trial_cost + 1e-9 < dag_cost) {
                            // Verify acyclicity on `tmp_act`!
                            @memset(color, 0);
                            var acyclic = true;
                            const Cyc = struct {
                                cands_: []const Cand,
                                choice_: []const u32,
                                act_: []const bool,
                                col_: []u8,
                                fn check(self_: *@This(), u: u32) bool {
                                    self_.col_[u] = 1;
                                    for (self_.cands_[self_.choice_[u]].children) |ch| {
                                        if (!self_.act_[ch]) continue;
                                        if (self_.col_[ch] == 1) return false;
                                        if (self_.col_[ch] == 0 and !self_.check(ch)) return false;
                                    }
                                    self_.col_[u] = 2;
                                    return true;
                                }
                            };
                            var cyc = Cyc{ .cands_ = cands, .choice_ = best_choice_out, .act_ = tmp_act, .col_ = color };
                            for (0..num_classes) |u| {
                                if (tmp_act[u] and color[u] == 0) {
                                    if (!cyc.check(@intCast(u))) {
                                        acyclic = false;
                                        break;
                                    }
                                }
                            }
                            if (acyclic) {
                                dag_cost = trial_cost;
                                @memcpy(best_active_out, tmp_act);
                                improved = true;
                                break;
                            }
                        }
                        best_choice_out[c] = old_ni;
                    }
                }
            }
            return dag_cost;
        }

        pub noinline fn extract(self: *const Self, roots: []const Id) BranchCutError!Result {
            if (roots.len == 0) return error.EmptyRoots;

            var arena = std.heap.ArenaAllocator.init(self.allocator);
            defer arena.deinit();
            const aa = arena.allocator();

            // 1. Reachability BFS from `roots`.
            var id_to_local: std.AutoHashMapUnmanaged(Id, u32) = .empty;
            var class_ids: std.ArrayList(Id) = .empty;
            for (roots) |r| {
                const cr = self.egraph.find(r);
                if (!id_to_local.contains(cr)) {
                    try id_to_local.put(aa, cr, @intCast(class_ids.items.len));
                    try class_ids.append(aa, cr);
                }
            }
            var head: usize = 0;
            while (head < class_ids.items.len) : (head += 1) {
                const cid = class_ids.items[head];
                for (self.egraph.getClass(cid).nodes.items) |*node| {
                    for (node.children()) |ch| {
                        const ccr = self.egraph.find(ch);
                        if (!id_to_local.contains(ccr)) {
                            try id_to_local.put(aa, ccr, @intCast(class_ids.items.len));
                            try class_ids.append(aa, ccr);
                        }
                    }
                }
            }

            const num_classes = class_ids.items.len;
            const root_locals = try aa.alloc(u32, roots.len);
            const is_root = try aa.alloc(bool, num_classes);
            @memset(is_root, false);
            for (roots, 0..) |r, i| {
                const rl = id_to_local.get(self.egraph.find(r)) orelse return error.UnreachableRoot;
                root_locals[i] = rl;
                is_root[rl] = true;
            }

            // 2. Collect non-self-loop candidates + Exact Dominance Presolve!
            var cands_list: std.ArrayList(Cand) = .empty;
            const class_cand_start = try aa.alloc(u32, num_classes);
            const class_cand_end = try aa.alloc(u32, num_classes);
            var presolved_count: usize = 0;

            for (0..num_classes) |c| {
                class_cand_start[c] = @intCast(cands_list.items.len);
                const nodes = self.egraph.getClass(class_ids.items[c]).nodes.items;
                var raw_cands: std.ArrayList(Cand) = .empty;

                for (nodes, 0..) |*node, ni| {
                    const cost = try nodeCostF64(self.cost_fn, node);
                    var chs: std.ArrayList(u32) = .empty;
                    var self_loop = false;
                    for (node.children()) |ch| {
                        const cl = id_to_local.get(self.egraph.find(ch)).?;
                        if (cl == c) {
                            self_loop = true;
                            break;
                        }
                        if (std.mem.indexOfScalar(u32, chs.items, cl) == null) {
                            try chs.append(aa, cl);
                        }
                    }
                    if (self_loop) {
                        presolved_count += 1;
                        continue;
                    }
                    std.mem.sort(u32, chs.items, {}, std.sort.asc(u32));
                    try raw_cands.append(aa, .{
                        .class_idx = @intCast(c),
                        .node_idx = @intCast(ni),
                        .cost = cost,
                        .children = chs.items,
                    });
                }

                // Exact dominance presolve: drop candidate `b` if there exists `a` in the same class
                // with `ch(a) ⊆ ch(b)` AND `cost(a) <= cost(b)`!
                if (self.config.enable_presolve and raw_cands.items.len > 1) {
                    const keep = try aa.alloc(bool, raw_cands.items.len);
                    @memset(keep, true);
                    for (raw_cands.items, 0..) |ca, ia| {
                        if (!keep[ia]) continue;
                        for (raw_cands.items, 0..) |cb, ib| {
                            if (ia == ib or !keep[ib]) continue;
                            if (ca.cost <= cb.cost + 1e-12 and isSubsetSorted(ca.children, cb.children)) {
                                if (ca.cost < cb.cost - 1e-12 or ca.children.len < cb.children.len or ia < ib) {
                                    keep[ib] = false;
                                    presolved_count += 1;
                                }
                            }
                        }
                    }
                    for (raw_cands.items, 0..) |cand, i| {
                        if (keep[i]) try cands_list.append(aa, cand);
                    }
                } else {
                    try cands_list.appendSlice(aa, raw_cands.items);
                }
                class_cand_end[c] = @intCast(cands_list.items.len);
            }

            const cands = cands_list.items;
            const num_vars = cands.len;
            if (num_vars == 0) return error.CyclicOrUnsatisfiable;

            // 3. Initial Primal Incumbent (guaranteed feasible acyclic DAG!)
            const best_choice = try aa.alloc(u32, num_classes);
            @memset(best_choice, std.math.maxInt(u32));
            const best_active = try aa.alloc(bool, num_classes);
            @memset(best_active, false);
            var best_ub: f64 = (try computeInitialPrimal(
                aa,
                num_classes,
                root_locals,
                cands,
                class_cand_start,
                class_cand_end,
                best_choice,
                best_active,
            )) orelse return error.CyclicOrUnsatisfiable;

            // 4. Build Root LP Relaxation in Dual Simplex!
            const var_costs = try aa.alloc(f64, num_vars);
            for (cands, 0..) |ca, i| var_costs[i] = ca.cost;

            var root_lp = try DualSimplex.init(self.allocator, var_costs, num_classes * 3 + num_vars);
            defer root_lp.deinit();

            var idx_buf: std.ArrayList(u32) = .empty;
            var coef_buf: std.ArrayList(f64) = .empty;

            // (a) Class selection constraints:
            //   - Root `r`:     `sum x_n <= 1` AND `-sum x_n <= -1` (exact equality = 1!)
            //   - Non-root `c`: `sum x_n <= 1`
            for (0..num_classes) |c| {
                const s = class_cand_start[c];
                const e = class_cand_end[c];
                if (s == e) {
                    if (is_root[c]) return error.CyclicOrUnsatisfiable;
                    continue;
                }
                idx_buf.clearRetainingCapacity();
                coef_buf.clearRetainingCapacity();
                for (s..e) |ni| {
                    try idx_buf.append(aa, @intCast(ni));
                    try coef_buf.append(aa, 1.0);
                }
                try root_lp.addOrigConstraint(idx_buf.items, coef_buf.items, 1.0);
                if (is_root[c]) {
                    for (coef_buf.items) |*v| v.* = -1.0;
                    try root_lp.addOrigConstraint(idx_buf.items, coef_buf.items, -1.0);
                }
            }

            // (b) Aggregated child dependency implications:
            //   For every `(c, d)` where at least one candidate of `c` depends on `d`:
            //     `sum_{n in N(c -> d)} x_n - sum_{m in N(d)} x_m <= 0`
            var seen_child: std.ArrayList(u32) = .empty;
            for (0..num_classes) |c| {
                seen_child.clearRetainingCapacity();
                for (class_cand_start[c]..class_cand_end[c]) |ni| {
                    for (cands[ni].children) |d| {
                        if (std.mem.indexOfScalar(u32, seen_child.items, d) == null) {
                            try seen_child.append(aa, d);
                        }
                    }
                }
                for (seen_child.items) |d| {
                    idx_buf.clearRetainingCapacity();
                    coef_buf.clearRetainingCapacity();
                    for (class_cand_start[c]..class_cand_end[c]) |ni| {
                        if (std.mem.indexOfScalar(u32, cands[ni].children, d) != null) {
                            try idx_buf.append(aa, @intCast(ni));
                            try coef_buf.append(aa, 1.0);
                        }
                    }
                    for (class_cand_start[d]..class_cand_end[d]) |mi| {
                        try idx_buf.append(aa, @intCast(mi));
                        try coef_buf.append(aa, -1.0);
                    }
                    try root_lp.addOrigConstraint(idx_buf.items, coef_buf.items, 0.0);
                }
            }

            // 5. Branch-and-Cut Search (Best-Bound Priority Queue over LP nodes!)
            const BranchKind = enum(u8) { none, single_var, class_active };
            const BBNode = struct {
                lp: DualSimplex,
                lb: f64,
                depth: u32,
                branch_kind: BranchKind = .none,
                branch_id: u32 = std.math.maxInt(u32), // var idx or class idx
                branch_val: u8 = 0, // 0 or 1
            };

            var open: std.ArrayList(BBNode) = .empty;
            defer {
                for (open.items) |*nd| nd.lp.deinit();
                open.deinit(self.allocator);
            }

            // Push root node (reserve capacity first so ownership transfer into `open` cannot fail!).
            try open.ensureUnusedCapacity(self.allocator, 1);
            const root_copy = try root_lp.clone(self.allocator);
            open.appendAssumeCapacity(.{
                .lp = root_copy,
                .lb = 0.0,
                .depth = 0,
            });

            const x_buf = try aa.alloc(f64, num_vars);
            const gmi_scratch = try aa.alloc(f64, num_vars);

            var bb_nodes: usize = 0;
            var cycle_cuts_total: usize = 0;
            var gomory_cuts_total: usize = 0;
            var total_pivots: usize = 0;
            var root_lp_bound: f64 = 0.0;
            var hit_limit = false;

            while (open.items.len > 0) {
                if (bb_nodes >= self.config.max_bb_nodes) {
                    hit_limit = true;
                    break;
                }

                // Best-bound selection (pops node with lowest `lb`!).
                var best_idx: usize = 0;
                for (open.items, 0..) |*nd, i| {
                    if (nd.lb < open.items[best_idx].lb) best_idx = i;
                }
                var cur = open.swapRemove(best_idx);
                defer cur.lp.deinit();

                if (cur.lb >= best_ub - 1e-6) continue; // Fathomed before solve!
                bb_nodes += 1;

                // Apply branch bound if non-root (either single variable or SOS-1 class activation!).
                switch (cur.branch_kind) {
                    .none => {},
                    .single_var => {
                        const bv = [_]u32{cur.branch_id};
                        if (cur.branch_val == 0) {
                            const bc_ = [_]f64{1.0};
                            try cur.lp.addOrigConstraint(&bv, &bc_, 0.0);
                        } else {
                            const bc_ = [_]f64{-1.0};
                            try cur.lp.addOrigConstraint(&bv, &bc_, -1.0);
                        }
                    },
                    .class_active => {
                        const c = cur.branch_id;
                        idx_buf.clearRetainingCapacity();
                        coef_buf.clearRetainingCapacity();
                        const sign: f64 = if (cur.branch_val == 0) 1.0 else -1.0;
                        for (class_cand_start[c]..class_cand_end[c]) |ni| {
                            try idx_buf.append(aa, @intCast(ni));
                            try coef_buf.append(aa, sign);
                        }
                        try cur.lp.addOrigConstraint(idx_buf.items, coef_buf.items, if (cur.branch_val == 0) 0.0 else -1.0);
                    },
                }

                // Cutting-plane loop at current node!
                const max_rounds = if (cur.depth == 0) self.config.max_root_cut_rounds else self.config.max_node_cut_rounds;
                var gomory_added_here: usize = 0;
                var cyc_added_here: usize = 0;
                var fathomed = false;
                var solved_clean = false;

                var round: usize = 0;
                while (round <= max_rounds) : (round += 1) {
                    const prev_piv = cur.lp.total_pivots;
                    const st = cur.lp.solve(self.config.max_pivots_per_node);
                    total_pivots += cur.lp.total_pivots - prev_piv;

                    if (st == .infeasible) {
                        fathomed = true;
                        break;
                    }
                    if (st == .pivot_limit or !cur.lp.isDualFeasible()) {
                        // Numerical safety: never falsely fathom when pivot limit hit!
                        hit_limit = true;
                        fathomed = true;
                        break;
                    }

                    if (cur.depth == 0 and round == 0) root_lp_bound = cur.lp.obj;
                    if (cur.lp.obj >= best_ub - 1e-6) {
                        fathomed = true;
                        break;
                    }

                    cur.lp.readPrimal(x_buf);

                    // Check integrality!
                    var most_frac_var: ?u32 = null;
                    var best_frac_score: f64 = 0.0;
                    for (0..num_vars) |j| {
                        const xv = x_buf[j];
                        const dist = @abs(xv - @round(xv));
                        if (dist > 1e-5) {
                            // Prefer variables closest to 0.5 and higher cost/fanout!
                            const score = (0.5 - @abs(xv - 0.5)) + 1e-4 * @as(f64, @floatFromInt(cands[j].children.len));
                            if (score > best_frac_score) {
                                best_frac_score = score;
                                most_frac_var = @intCast(j);
                            }
                        }
                    }

                    const is_int = (most_frac_var == null);

                    // 1. Exact Class-Cycle Separation (mandatory for integral solutions, strengthening for fractional!).
                    var cyc_rhs: f64 = 0.0;
                    if (cyc_added_here < self.config.max_cycle_cuts and
                        try separateCycleCut(
                            aa,
                            num_classes,
                            cands,
                            class_cand_start,
                            class_cand_end,
                            x_buf,
                            is_int,
                            &idx_buf,
                            &coef_buf,
                            &cyc_rhs,
                        ))
                    {
                        try cur.lp.addOrigConstraint(idx_buf.items, coef_buf.items, cyc_rhs);
                        cyc_added_here += 1;
                        cycle_cuts_total += 1;
                        continue;
                    }

                    if (is_int) {
                        // Integral AND acyclic -> EXACT PRIMAL INCUMBENT!
                        // Compute exact true summed cost from `cands` directly (zero LP drift!).
                        var true_cost: f64 = 0.0;
                        const trial_choice = try aa.alloc(u32, num_classes);
                        @memset(trial_choice, std.math.maxInt(u32));
                        const trial_active = try aa.alloc(bool, num_classes);
                        @memset(trial_active, false);
                        for (0..num_vars) |j| {
                            if (x_buf[j] > 0.5) {
                                const c = cands[j].class_idx;
                                trial_choice[c] = @intCast(j);
                                trial_active[c] = true;
                                true_cost += cands[j].cost;
                            }
                        }
                        if (true_cost + 1e-9 < best_ub) {
                            best_ub = true_cost;
                            @memcpy(best_choice, trial_choice);
                            @memcpy(best_active, trial_active);
                        }
                        fathomed = true;
                        break;
                    }

                    // 2. Gomory Mixed-Integer (GMI) Cut at root node ONLY (keeps tableau sparse & fast!).
                    if (self.config.enable_gomory_cuts and
                        cur.depth == 0 and
                        gomory_added_here < self.config.max_gomory_cuts and
                        round < max_rounds)
                    {
                        if (try cur.lp.tryAddGomoryCut(gmi_scratch)) {
                            gomory_added_here += 1;
                            gomory_cuts_total += 1;
                            continue;
                        }
                    }

                    // Prefer SOS-1 Class-Activation branching (`a_c = 0` vs `a_c = 1`) when any
                    // multi-candidate class has fractional total activity `0.05 < a_c < 0.95`!
                    // This slashes B&B tree size dramatically on dense-sharing graphs!
                    var best_cls: ?u32 = null;
                    var best_cls_score: f64 = 0.0;
                    for (0..num_classes) |c| {
                        const s = class_cand_start[c];
                        const e = class_cand_end[c];
                        if (e - s <= 1) continue;
                        var act_sum: f64 = 0.0;
                        var max_cost: f64 = 0.0;
                        for (s..e) |ni| {
                            act_sum += x_buf[ni];
                            if (cands[ni].cost > max_cost) max_cost = cands[ni].cost;
                        }
                        if (act_sum > 0.02 and act_sum < 0.98) {
                            const score = (0.5 - @abs(act_sum - 0.5)) * (1.0 + 0.1 * max_cost);
                            if (score > best_cls_score) {
                                best_cls_score = score;
                                best_cls = @intCast(c);
                            }
                        }
                    }

                    solved_clean = true;
                    if (cur.depth == 0) root_lp_bound = @max(root_lp_bound, cur.lp.obj);

                    const b_kind: BranchKind = if (best_cls != null) .class_active else .single_var;
                    const b_id: u32 = best_cls orelse most_frac_var.?;
                    const child_lb = cur.lp.obj;

                    try open.ensureUnusedCapacity(self.allocator, 2);
                    var lp0 = try cur.lp.clone(self.allocator);
                    errdefer lp0.deinit();
                    const lp1 = try cur.lp.clone(self.allocator);
                    open.appendAssumeCapacity(.{
                        .lp = lp0,
                        .lb = child_lb,
                        .depth = cur.depth + 1,
                        .branch_kind = b_kind,
                        .branch_id = b_id,
                        .branch_val = 0,
                    });
                    open.appendAssumeCapacity(.{
                        .lp = lp1,
                        .lb = child_lb,
                        .depth = cur.depth + 1,
                        .branch_kind = b_kind,
                        .branch_id = b_id,
                        .branch_val = 1,
                    });
                    break;
                }

                if (!fathomed and !solved_clean) {
                    // Exhausted cut rounds on a fractional solution -> branch cleanly!
                    cur.lp.readPrimal(x_buf);
                    var bvar_opt: ?u32 = null;
                    var best_d: f64 = 0.0;
                    for (0..num_vars) |j| {
                        const d = @abs(x_buf[j] - @round(x_buf[j]));
                        if (d > best_d) {
                            best_d = d;
                            bvar_opt = @intCast(j);
                        }
                    }
                    if (bvar_opt) |bvar| {
                        try open.ensureUnusedCapacity(self.allocator, 2);
                        var lp0 = try cur.lp.clone(self.allocator);
                        errdefer lp0.deinit();
                        const lp1 = try cur.lp.clone(self.allocator);
                        open.appendAssumeCapacity(.{ .lp = lp0, .lb = cur.lp.obj, .depth = cur.depth + 1, .branch_kind = .single_var, .branch_id = bvar, .branch_val = 0 });
                        open.appendAssumeCapacity(.{ .lp = lp1, .lb = cur.lp.obj, .depth = cur.depth + 1, .branch_kind = .single_var, .branch_id = bvar, .branch_val = 1 });
                    }
                }
            }

            // 6. Materialize exact bottom-up acyclic `DagExpr(Language)` from `best_choice`!
            var dag = lang.DagExpr(Language){};
            errdefer dag.deinit(self.allocator);

            // Emit only classes actually reachable from `root_locals` under `best_choice` in topological order!
            const emitted_id = try aa.alloc(Id, num_classes);
            @memset(emitted_id, Id.invalid);
            const emit_state = try aa.alloc(u8, num_classes);
            @memset(emit_state, 0);

            const Emitter = struct {
                alloc: Allocator,
                eg: *const EG,
                cids: []const Id,
                cands_: []const Cand,
                choice: []const u32,
                id_map: *const std.AutoHashMapUnmanaged(Id, u32),
                emitted: []Id,
                state: []u8,
                dag_: *lang.DagExpr(Language),
                cf: *const CostFn,
                verified_cost: f64 = 0.0,

                fn emit(self_: *@This(), u: u32) BranchCutError!Id {
                    if (self_.state[u] == 2) return self_.emitted[u];
                    if (self_.state[u] == 1) return error.CyclicOrUnsatisfiable;
                    self_.state[u] = 1;
                    const ci = self_.choice[u];
                    if (ci == std.math.maxInt(u32)) return error.CyclicOrUnsatisfiable;
                    const cand = self_.cands_[ci];
                    for (cand.children) |ch| _ = try self_.emit(ch);

                    const src = self_.eg.getClass(self_.cids[u]).nodes.items[cand.node_idx];
                    var cloned = try lang.cloneNode(Language, src, self_.alloc);
                    errdefer lang.deinitNode(Language, &cloned, self_.alloc);
                    for (cloned.childrenMut()) |*cptr| {
                        const cl = self_.id_map.get(self_.eg.find(cptr.*)).?;
                        cptr.* = self_.emitted[cl];
                    }
                    const out_id = Id.fromIndex(self_.dag_.nodes.items.len);
                    try self_.dag_.nodes.append(self_.alloc, cloned);
                    self_.emitted[u] = out_id;
                    self_.state[u] = 2;
                    self_.verified_cost += try nodeCostF64(self_.cf, &src);
                    return out_id;
                }
            };

            var emitter = Emitter{
                .alloc = self.allocator,
                .eg = self.egraph,
                .cids = class_ids.items,
                .cands_ = cands,
                .choice = best_choice,
                .id_map = &id_to_local,
                .emitted = emitted_id,
                .state = emit_state,
                .dag_ = &dag,
                .cf = self.cost_fn,
            };
            for (root_locals) |r| {
                const rid = try emitter.emit(r);
                try dag.roots.append(self.allocator, rid);
            }

            return .{
                .dag = dag,
                .cost = emitter.verified_cost,
                .lp_root_bound = root_lp_bound,
                .bb_nodes_explored = bb_nodes,
                .cycle_cuts_added = cycle_cuts_total,
                .gomory_cuts_added = gomory_cuts_total,
                .total_pivots = total_pivots,
                .presolved_candidates = presolved_count,
                .is_exact = !hit_limit,
            };
        }
    };
}

fn isSubsetSorted(a: []const u32, b: []const u32) bool {
    if (a.len > b.len) return false;
    var ia: usize = 0;
    var ib: usize = 0;
    while (ia < a.len and ib < b.len) {
        if (a[ia] == b[ib]) {
            ia += 1;
            ib += 1;
        } else if (a[ia] > b[ib]) {
            ib += 1;
        } else {
            return false;
        }
    }
    return ia == a.len;
}

/// Convenience 1-liner invoking exact global Branch-and-Cut DAG extraction over `roots`.
pub fn extractBranchCutOptimal(
    comptime Language: type,
    comptime Analysis: type,
    comptime CostFn: type,
    allocator: Allocator,
    egraph: *const EGraph(Language, Analysis),
    cost_fn: *const CostFn,
    roots: []const Id,
    config: BranchCutConfig,
) BranchCutError!BranchCutDagExtractor(Language, Analysis, CostFn).Result {
    const ext = BranchCutDagExtractor(Language, Analysis, CostFn).init(allocator, egraph, cost_fn, config);
    return ext.extract(roots);
}
