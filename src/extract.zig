const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang_mod = @import("language.zig");
const egraph_mod = @import("egraph.zig");

pub const ExtractError = Allocator.Error || error{
    EGraphNotClean,
    NoAcyclicExtraction,
    CycleDetected,
};

/// Arithmetic and comparison operations supporting both unsigned integer costs
/// (`usize`, `u64`, `u128`, ...) and floating-point costs (`f32`, `f64`).
pub fn CostOps(comptime Cost: type) type {
    comptime {
        switch (@typeInfo(Cost)) {
            .float => {},
            .int => |info| {
                if (info.signedness != .unsigned) {
                    @compileError("Integer Cost type must be unsigned, got " ++ @typeName(Cost));
                }
            },
            else => @compileError("Cost type must be float or unsigned integer, got " ++ @typeName(Cost)),
        }
    }

    return struct {
        pub inline fn zero() Cost {
            return 0;
        }

        pub inline fn infinity() Cost {
            return switch (@typeInfo(Cost)) {
                .float => std.math.inf(Cost),
                .int => std.math.maxInt(Cost),
                else => unreachable,
            };
        }

        pub inline fn isFinite(c: Cost) bool {
            return switch (@typeInfo(Cost)) {
                .float => std.math.isFinite(c) and c >= 0,
                .int => c < std.math.maxInt(Cost),
                else => unreachable,
            };
        }

        pub inline fn add(a: Cost, b: Cost) Cost {
            if (!isFinite(a) or !isFinite(b)) return infinity();
            return switch (@typeInfo(Cost)) {
                .float => a + b,
                .int => a +| b,
                else => unreachable,
            };
        }

        pub inline fn lessThan(a: Cost, b: Cost) bool {
            return switch (@typeInfo(Cost)) {
                .float => blk: {
                    if (std.math.isNan(a)) break :blk false;
                    if (std.math.isNan(b)) break :blk false;
                    break :blk a < b;
                },
                .int => a < b,
                else => unreachable,
            };
        }

        pub inline fn max(a: Cost, b: Cost) Cost {
            return if (lessThan(a, b)) b else a;
        }
    };
}

pub fn callNodeCost(comptime Language: type, comptime CostFn: type, cost_fn: *const CostFn, enode: *const Language) CostFn.Cost {
    if (@hasDecl(CostFn, "nodeCost")) {
        return cost_fn.nodeCost(enode);
    }
    const arity = enode.children().len;
    var stack_zeros: [32]CostFn.Cost = [_]CostFn.Cost{CostOps(CostFn.Cost).zero()} ** 32;
    std.debug.assert(arity <= stack_zeros.len);
    return cost_fn.cost(enode, stack_zeros[0..arity]);
}

pub fn callTreeCost(
    comptime Language: type,
    comptime CostFn: type,
    cost_fn: *const CostFn,
    enode: *const Language,
    child_costs: []const CostFn.Cost,
) CostFn.Cost {
    if (@hasDecl(CostFn, "cost")) {
        return cost_fn.cost(enode, child_costs);
    }
    const Ops = CostOps(CostFn.Cost);
    var total = cost_fn.nodeCost(enode);
    for (child_costs) |cc| {
        total = Ops.add(total, cc);
    }
    return total;
}

/// Built-in AST node count cost function (`1 + sum(children)`).
pub fn AstSize(comptime Language: type) type {
    return struct {
        pub const Cost = usize;

        pub fn nodeCost(_: *const @This(), _: *const Language) Cost {
            return 1;
        }

        pub fn cost(_: *const @This(), _: *const Language, child_costs: []const Cost) Cost {
            var sum: usize = 1;
            for (child_costs) |c| {
                sum +|= c;
            }
            return sum;
        }
    };
}

/// Built-in AST depth cost function (`1 + max(children)`).
pub fn AstDepth(comptime Language: type) type {
    return struct {
        pub const Cost = usize;

        pub fn nodeCost(_: *const @This(), _: *const Language) Cost {
            return 1;
        }

        pub fn cost(_: *const @This(), _: *const Language, child_costs: []const Cost) Cost {
            var m: usize = 0;
            for (child_costs) |c| {
                if (c > m) m = c;
            }
            return m +| 1;
        }
    };
}

/// Measured-latency (or FLOPs / DRAM bytes) cost adapter allowing callers to
/// attach real benchmarked `f64` costs directly to e-nodes (e.g., GPU kernel
/// latencies in microseconds or nanoseconds) with an optional fallback function.
pub fn MeasuredCost(comptime Language: type) type {
    lang_mod.validateLanguage(Language);
    const CostMap = std.HashMapUnmanaged(Language, f64, lang_mod.LanguageContext(Language), 80);

    return struct {
        const Self = @This();

        pub const Cost = f64;
        pub const FallbackFn = *const fn (ctx: ?*anyopaque, enode: *const Language) f64;

        allocator: Allocator,
        table: CostMap = .empty,
        default_cost: f64,
        fallback_fn: ?FallbackFn = null,
        fallback_ctx: ?*anyopaque = null,

        pub fn init(allocator: Allocator, default_cost: f64) Self {
            return .{
                .allocator = allocator,
                .default_cost = default_cost,
            };
        }

        pub fn deinit(self: *Self) void {
            if (comptime lang_mod.hasCustomDeinit(Language)) {
                var it = self.table.keyIterator();
                while (it.next()) |k| {
                    lang_mod.deinitNode(Language, k, self.allocator);
                }
            }
            self.table.deinit(self.allocator);
            self.* = undefined;
        }

        pub fn setFallback(self: *Self, fallback_fn: FallbackFn, ctx: ?*anyopaque) void {
            self.fallback_fn = fallback_fn;
            self.fallback_ctx = ctx;
        }

        /// Registers a measured cost for an exact canonical e-node.
        pub fn setCost(self: *Self, enode: Language, latency: f64) Allocator.Error!void {
            std.debug.assert(std.math.isFinite(latency) and latency >= 0.0);
            if (self.table.getPtr(enode)) |existing| {
                existing.* = latency;
                return;
            }
            var key = try lang_mod.cloneNode(Language, enode, self.allocator);
            errdefer lang_mod.deinitNode(Language, &key, self.allocator);
            try self.table.put(self.allocator, key, latency);
        }

        /// Canonicalizes `enode`'s children using `egraph` before recording its measured cost.
        pub fn setCostCanonical(self: *Self, egraph: anytype, enode: Language, latency: f64) Allocator.Error!void {
            var copy = try lang_mod.cloneNode(Language, enode, self.allocator);
            defer lang_mod.deinitNode(Language, &copy, self.allocator);
            for (copy.childrenMut()) |*c| {
                c.* = egraph.find(c.*);
            }
            try self.setCost(copy, latency);
        }

        pub fn nodeCost(self: *const Self, enode: *const Language) f64 {
            if (self.table.get(enode.*)) |measured| {
                return measured;
            }
            if (self.fallback_fn) |f| {
                return f(self.fallback_ctx, enode);
            }
            return self.default_cost;
        }

        pub fn cost(self: *const Self, enode: *const Language, child_costs: []const f64) f64 {
            var total = self.nodeCost(enode);
            for (child_costs) |c| {
                total += c;
            }
            return total;
        }
    };
}

/// Classic bottom-up fixed-point Tree Extractor supporting arbitrary monotone
/// `CostFn`s (integer or `f64`). Guaranteed cycle-free even on cyclic e-graphs.
pub fn TreeExtractor(comptime Language: type, comptime Analysis: type, comptime CostFn: type) type {
    const EG = egraph_mod.EGraph(Language, Analysis);
    const Cost = CostFn.Cost;
    const Ops = CostOps(Cost);

    return struct {
        const Self = @This();

        pub const BestEntry = struct {
            cost: Cost,
            node_idx: usize,
        };

        pub const Result = struct {
            expr: lang_mod.RecExpr(Language),
            cost: Cost,

            pub fn deinit(self: *Result, allocator: Allocator) void {
                self.expr.deinit(allocator);
            }
        };

        allocator: Allocator,
        egraph: *const EG,
        best: std.AutoHashMapUnmanaged(Id, BestEntry) = .empty,

        pub fn init(allocator: Allocator, egraph: *const EG, cost_fn: *const CostFn) ExtractError!Self {
            if (!egraph.clean) return error.EGraphNotClean;

            var self = Self{
                .allocator = allocator,
                .egraph = egraph,
            };
            errdefer self.deinit();

            var child_costs_buf: std.ArrayList(Cost) = .empty;
            defer child_costs_buf.deinit(allocator);

            var changed = true;
            while (changed) {
                changed = false;
                for (egraph.classIds(), egraph.classValues()) |cid, eclass| {
                    for (eclass.nodes.items, 0..) |*node, node_idx| {
                        const children = node.children();
                        child_costs_buf.clearRetainingCapacity();
                        try child_costs_buf.ensureTotalCapacity(allocator, children.len);

                        var all_finite = true;
                        for (children) |ch| {
                            const ch_canon = egraph.find(ch);
                            if (self.best.get(ch_canon)) |entry| {
                                child_costs_buf.appendAssumeCapacity(entry.cost);
                            } else {
                                all_finite = false;
                                break;
                            }
                        }
                        if (!all_finite) continue;

                        const candidate_cost = callTreeCost(Language, CostFn, cost_fn, node, child_costs_buf.items);
                        if (!Ops.isFinite(candidate_cost)) continue;

                        if (self.best.getPtr(cid)) |cur| {
                            if (Ops.lessThan(candidate_cost, cur.cost)) {
                                cur.* = .{ .cost = candidate_cost, .node_idx = node_idx };
                                changed = true;
                            }
                        } else {
                            try self.best.put(allocator, cid, .{ .cost = candidate_cost, .node_idx = node_idx });
                            changed = true;
                        }
                    }
                }
            }

            return self;
        }

        pub fn deinit(self: *Self) void {
            self.best.deinit(self.allocator);
            self.* = undefined;
        }

        pub fn bestCost(self: *const Self, id: Id) ?Cost {
            const entry = self.best.get(self.egraph.find(id)) orelse return null;
            return entry.cost;
        }

        pub fn bestNode(self: *const Self, id: Id) ?*const Language {
            const canon = self.egraph.find(id);
            const entry = self.best.get(canon) orelse return null;
            return &self.egraph.getClass(canon).nodes.items[entry.node_idx];
        }

        /// Reconstructs the globally optimal tree `RecExpr` for `root`.
        pub fn extractBest(self: *const Self, root: Id) ExtractError!Result {
            const canon_root = self.egraph.find(root);
            const root_entry = self.best.get(canon_root) orelse return error.NoAcyclicExtraction;

            var expr: lang_mod.RecExpr(Language) = .{};
            errdefer expr.deinit(self.allocator);

            var visiting: std.AutoHashMapUnmanaged(Id, void) = .empty;
            defer visiting.deinit(self.allocator);

            _ = try self.emitTree(canon_root, &expr, &visiting);

            return .{
                .expr = expr,
                .cost = root_entry.cost,
            };
        }

        fn emitTree(
            self: *const Self,
            class_id: Id,
            expr: *lang_mod.RecExpr(Language),
            visiting: *std.AutoHashMapUnmanaged(Id, void),
        ) ExtractError!Id {
            const canon = self.egraph.find(class_id);
            if (visiting.contains(canon)) return error.CycleDetected;
            try visiting.put(self.allocator, canon, {});
            defer _ = visiting.remove(canon);

            const entry = self.best.get(canon) orelse return error.NoAcyclicExtraction;
            const src_node = self.egraph.getClass(canon).nodes.items[entry.node_idx];

            var copy = try lang_mod.cloneNode(Language, src_node, self.allocator);
            errdefer lang_mod.deinitNode(Language, &copy, self.allocator);

            for (copy.childrenMut()) |*c| {
                c.* = try self.emitTree(c.*, expr, visiting);
            }

            const out_id = try expr.add(self.allocator, copy);
            // `expr.add` clones `copy`, so release our temporary clone.
            lang_mod.deinitNode(Language, &copy, self.allocator);
            return out_id;
        }
    };
}

pub const DagExtractorConfig = struct {
    /// Maximum states explored by exact active-frontier Branch-and-Bound before
    /// falling back to iterative local + shared-subexpression improvement.
    /// Set to `0` to skip Branch-and-Bound and run heuristic extraction only.
    exact_state_budget: usize = 64_000,
    /// Maximum passes of local single-class + coordinated shared-subexpression
    /// improvement when exact Branch-and-Bound reaches its budget.
    max_local_iters: usize = 32,
};

/// Shared-subexpression-aware DAG Extractor.
///
/// Properly accounts for shared e-classes (paying each shared node's `nodeCost`
/// ONCE even when consumed by multiple branches or multiple output roots),
/// guaranteeing strictly cycle-free extraction via:
///   1. Guaranteed-acyclic bottom-up tree initialization,
///   2. Exact active-frontier Branch-and-Bound (provably globally optimal on
///      small/medium subgraphs with admissible MRV lower bounds), and
///   3. Iterative local & coordinated shared-subexpression swap refinement for
///      large graphs exceeding `exact_state_budget`.
pub fn DagExtractor(comptime Language: type, comptime Analysis: type, comptime CostFn: type) type {
    const EG = egraph_mod.EGraph(Language, Analysis);
    const Cost = CostFn.Cost;
    const Ops = CostOps(Cost);

    return struct {
        const Self = @This();

        pub const Result = struct {
            dag: lang_mod.DagExpr(Language),
            cost: Cost,
            /// True when Branch-and-Bound proved global DAG optimality without
            /// exhausting `exact_state_budget`.
            is_exact: bool,

            pub fn deinit(self: *Result, allocator: Allocator) void {
                self.dag.deinit(allocator);
            }
        };

        allocator: Allocator,
        egraph: *const EG,
        cost_fn: *const CostFn,
        config: DagExtractorConfig,

        pub fn init(
            allocator: Allocator,
            egraph: *const EG,
            cost_fn: *const CostFn,
            config: DagExtractorConfig,
        ) Self {
            return .{
                .allocator = allocator,
                .egraph = egraph,
                .cost_fn = cost_fn,
                .config = config,
            };
        }

        /// Extracts the optimal shared-node DAG for a single root e-class.
        pub fn extract(self: *const Self, root: Id) ExtractError!Result {
            const roots = [_]Id{root};
            return self.extractMulti(&roots);
        }

        /// Extracts the globally optimal shared-node DAG serving all `roots`
        /// simultaneously (ideal for multi-output ML blocks & physics systems).
        pub fn extractMulti(self: *const Self, roots: []const Id) ExtractError!Result {
            if (!self.egraph.clean) return error.EGraphNotClean;
            std.debug.assert(roots.len > 0);

            const allocator = self.allocator;

            // Step 0: Collect all canonical e-classes reachable from `roots` into dense indices 0..K.
            var class_to_local: std.AutoHashMapUnmanaged(Id, usize) = .empty;
            defer class_to_local.deinit(allocator);

            var local_to_class: std.ArrayList(Id) = .empty;
            defer local_to_class.deinit(allocator);

            var bfs_idx: usize = 0;
            for (roots) |r| {
                const canon = self.egraph.find(r);
                const gop = try class_to_local.getOrPut(allocator, canon);
                if (!gop.found_existing) {
                    gop.value_ptr.* = local_to_class.items.len;
                    try local_to_class.append(allocator, canon);
                }
            }
            while (bfs_idx < local_to_class.items.len) : (bfs_idx += 1) {
                const cid = local_to_class.items[bfs_idx];
                const eclass = self.egraph.getClass(cid);
                for (eclass.nodes.items) |node| {
                    for (node.children()) |ch| {
                        const ch_canon = self.egraph.find(ch);
                        const gop = try class_to_local.getOrPut(allocator, ch_canon);
                        if (!gop.found_existing) {
                            gop.value_ptr.* = local_to_class.items.len;
                            try local_to_class.append(allocator, ch_canon);
                        }
                    }
                }
            }

            const num_classes = local_to_class.items.len;

            var local_roots = try allocator.alloc(usize, roots.len);
            defer allocator.free(local_roots);
            for (roots, 0..) |r, i| {
                local_roots[i] = class_to_local.get(self.egraph.find(r)).?;
            }

            // Build compact per-class node tables (local child indices + self costs).
            const CandidateInfo = struct {
                node_idx: usize,
                self_cost: Cost,
                tree_cost: Cost,
                children_start: usize,
                children_len: usize,
            };

            var all_children: std.ArrayList(usize) = .empty;
            defer all_children.deinit(allocator);

            var candidates_per_class = try allocator.alloc([]CandidateInfo, num_classes);
            for (candidates_per_class) |*s| s.* = &.{};
            defer {
                for (candidates_per_class) |s| {
                    if (s.len > 0) allocator.free(s);
                }
                allocator.free(candidates_per_class);
            }

            var min_node_cost = try allocator.alloc(Cost, num_classes);
            defer allocator.free(min_node_cost);

            for (local_to_class.items, 0..) |cid, u| {
                const eclass = self.egraph.getClass(cid);
                const cands = try allocator.alloc(CandidateInfo, eclass.nodes.items.len);
                candidates_per_class[u] = cands;

                var min_c = Ops.infinity();
                for (eclass.nodes.items, 0..) |*node, j| {
                    const start = all_children.items.len;
                    for (node.children()) |ch| {
                        try all_children.append(allocator, class_to_local.get(self.egraph.find(ch)).?);
                    }
                    const sc = callNodeCost(Language, CostFn, self.cost_fn, node);
                    if (Ops.lessThan(sc, min_c)) min_c = sc;
                    cands[j] = .{
                        .node_idx = j,
                        .self_cost = sc,
                        .tree_cost = Ops.infinity(),
                        .children_start = start,
                        .children_len = all_children.items.len - start,
                    };
                }
                min_node_cost[u] = min_c;
            }

            // Step 1: Bottom-up tree pass for guaranteed-acyclic initialization & candidate ordering.
            var tree_best_cost = try allocator.alloc(Cost, num_classes);
            defer allocator.free(tree_best_cost);
            @memset(tree_best_cost, Ops.infinity());

            var tree_choice = try allocator.alloc(?usize, num_classes);
            defer allocator.free(tree_choice);
            @memset(tree_choice, null);

            var changed = true;
            while (changed) {
                changed = false;
                for (0..num_classes) |u| {
                    for (candidates_per_class[u]) |*cand| {
                        const ch_slice = all_children.items[cand.children_start .. cand.children_start + cand.children_len];
                        var total = cand.self_cost;
                        var ok = Ops.isFinite(total);
                        if (ok) {
                            for (ch_slice) |v| {
                                if (!Ops.isFinite(tree_best_cost[v])) {
                                    ok = false;
                                    break;
                                }
                                total = Ops.add(total, tree_best_cost[v]);
                            }
                        }
                        if (!ok) continue;
                        cand.tree_cost = total;
                        if (Ops.lessThan(total, tree_best_cost[u])) {
                            tree_best_cost[u] = total;
                            tree_choice[u] = cand.node_idx;
                            changed = true;
                        }
                    }
                }
            }

            // Verify all roots have an acyclic derivation.
            for (local_roots) |r| {
                if (tree_choice[r] == null) return error.NoAcyclicExtraction;
            }

            // Sort candidates in each class by ascending tree_cost for tight B&B pruning.
            const CandSort = struct {
                fn lessThan(_: void, a: CandidateInfo, b: CandidateInfo) bool {
                    if (Ops.lessThan(a.tree_cost, b.tree_cost)) return true;
                    if (Ops.lessThan(b.tree_cost, a.tree_cost)) return false;
                    if (Ops.lessThan(a.self_cost, b.self_cost)) return true;
                    if (Ops.lessThan(b.self_cost, a.self_cost)) return false;
                    return a.node_idx < b.node_idx;
                }
            };
            for (candidates_per_class) |cands| {
                std.mem.sort(CandidateInfo, cands, {}, CandSort.lessThan);
            }

            // Build lookup from (u, node_idx) -> index in sorted candidates_per_class[u].
            var node_to_cand = try allocator.alloc([]usize, num_classes);
            for (node_to_cand) |*s| s.* = &.{};
            defer {
                for (node_to_cand) |s| {
                    if (s.len > 0) allocator.free(s);
                }
                allocator.free(node_to_cand);
            }
            for (0..num_classes) |u| {
                const map = try allocator.alloc(usize, candidates_per_class[u].len);
                node_to_cand[u] = map;
                for (candidates_per_class[u], 0..) |cand, ci| {
                    map[cand.node_idx] = ci;
                }
            }

            // Initial best solution from tree extraction, evaluated with exact DAG cost!
            var best_choice = try allocator.alloc(?usize, num_classes);
            defer allocator.free(best_choice);
            @memcpy(best_choice, tree_choice);

            const scratch_state = try allocator.alloc(u8, num_classes);
            defer allocator.free(scratch_state);

            const EvalHelper = struct {
                fn evalDagCost(
                    roots_local: []const usize,
                    choices: []const ?usize,
                    cands_table: []const []CandidateInfo,
                    n2c: []const []usize,
                    children_pool: []const usize,
                    visit_state: []u8,
                ) ?Cost {
                    @memset(visit_state, 0);
                    var total = Ops.zero();
                    for (roots_local) |r| {
                        if (!dfsCost(r, choices, cands_table, n2c, children_pool, visit_state, &total)) {
                            return null;
                        }
                    }
                    return total;
                }

                fn dfsCost(
                    u: usize,
                    choices: []const ?usize,
                    cands_table: []const []CandidateInfo,
                    n2c: []const []usize,
                    children_pool: []const usize,
                    visit_state: []u8,
                    total: *Cost,
                ) bool {
                    if (visit_state[u] == 2) return true;
                    if (visit_state[u] == 1) return false; // cycle!
                    const node_idx = choices[u] orelse return false;
                    visit_state[u] = 1;
                    const cand = cands_table[u][n2c[u][node_idx]];
                    const ch_slice = children_pool[cand.children_start .. cand.children_start + cand.children_len];
                    for (ch_slice) |v| {
                        if (!dfsCost(v, choices, cands_table, n2c, children_pool, visit_state, total)) {
                            return false;
                        }
                    }
                    visit_state[u] = 2;
                    total.* = Ops.add(total.*, cand.self_cost);
                    return Ops.isFinite(total.*);
                }

                fn createsCycle(
                    u: usize,
                    ch_slice: []const usize,
                    chosen: []const ?usize,
                    cands_table: []const []CandidateInfo,
                    n2c: []const []usize,
                    children_pool: []const usize,
                    visited: []u8,
                ) bool {
                    for (ch_slice) |v| {
                        if (v == u) return true;
                    }
                    @memset(visited, 0);
                    for (ch_slice) |v| {
                        if (canReachTarget(v, u, chosen, cands_table, n2c, children_pool, visited)) {
                            return true;
                        }
                    }
                    return false;
                }

                fn canReachTarget(
                    cur: usize,
                    target: usize,
                    chosen: []const ?usize,
                    cands_table: []const []CandidateInfo,
                    n2c: []const []usize,
                    children_pool: []const usize,
                    visited: []u8,
                ) bool {
                    if (cur == target) return true;
                    if (visited[cur] != 0) return false;
                    visited[cur] = 1;
                    const node_idx = chosen[cur] orelse return false;
                    const cand = cands_table[cur][n2c[cur][node_idx]];
                    const ch_slice = children_pool[cand.children_start .. cand.children_start + cand.children_len];
                    for (ch_slice) |nxt| {
                        if (canReachTarget(nxt, target, chosen, cands_table, n2c, children_pool, visited)) {
                            return true;
                        }
                    }
                    return false;
                }
            };

            var best_cost = EvalHelper.evalDagCost(
                local_roots,
                best_choice,
                candidates_per_class,
                node_to_cand,
                all_children.items,
                scratch_state,
            ) orelse return error.NoAcyclicExtraction;

            // Step 2: Exact Active-Frontier Branch-and-Bound.
            var is_exact = false;
            if (self.config.exact_state_budget > 0) {
                const bnb_chosen = try allocator.alloc(?usize, num_classes);
                defer allocator.free(bnb_chosen);
                @memset(bnb_chosen, null);

                var required_count = try allocator.alloc(u32, num_classes);
                defer allocator.free(required_count);
                @memset(required_count, 0);
                for (local_roots) |r| {
                    required_count[r] += 1;
                }

                const BnB = struct {
                    cands_table: []const []CandidateInfo,
                    n2c: []const []usize,
                    children_pool: []const usize,
                    min_costs: []const Cost,
                    chosen: []?usize,
                    required: []u32,
                    best_choice: []?usize,
                    best_cost: *Cost,
                    cycle_buf: []u8,
                    states_visited: usize = 0,
                    budget: usize,
                    hit_budget: bool = false,

                    fn search(ctx: *@This(), current_cost: Cost) void {
                        if (ctx.hit_budget) return;
                        ctx.states_visited += 1;
                        if (ctx.states_visited > ctx.budget) {
                            ctx.hit_budget = true;
                            return;
                        }

                        // Compute admissible lower bound + select next undecided required class (MRV).
                        var lb = Ops.zero();
                        var next_u: ?usize = null;
                        var best_branch_factor: usize = std.math.maxInt(usize);

                        for (0..ctx.chosen.len) |u| {
                            if (ctx.required[u] > 0 and ctx.chosen[u] == null) {
                                lb = Ops.add(lb, ctx.min_costs[u]);
                                const bf = ctx.cands_table[u].len;
                                if (bf < best_branch_factor) {
                                    best_branch_factor = bf;
                                    next_u = u;
                                }
                            }
                        }

                        const total_lb = Ops.add(current_cost, lb);
                        if (!Ops.lessThan(total_lb, ctx.best_cost.*)) {
                            return;
                        }

                        const u = next_u orelse {
                            // All required classes are decided and strictly beat best_cost!
                            ctx.best_cost.* = current_cost;
                            @memcpy(ctx.best_choice, ctx.chosen);
                            return;
                        };

                        for (ctx.cands_table[u]) |cand| {
                            if (!Ops.isFinite(cand.tree_cost)) continue;
                            const next_cost = Ops.add(current_cost, cand.self_cost);
                            if (!Ops.lessThan(next_cost, ctx.best_cost.*)) continue;

                            const ch_slice = ctx.children_pool[cand.children_start .. cand.children_start + cand.children_len];
                            if (EvalHelper.createsCycle(
                                u,
                                ch_slice,
                                ctx.chosen,
                                ctx.cands_table,
                                ctx.n2c,
                                ctx.children_pool,
                                ctx.cycle_buf,
                            )) {
                                continue;
                            }

                            ctx.chosen[u] = cand.node_idx;
                            for (ch_slice) |v| {
                                ctx.required[v] += 1;
                            }

                            ctx.search(next_cost);

                            for (ch_slice) |v| {
                                ctx.required[v] -= 1;
                            }
                            ctx.chosen[u] = null;

                            if (ctx.hit_budget) return;
                        }
                    }
                };

                var bnb = BnB{
                    .cands_table = candidates_per_class,
                    .n2c = node_to_cand,
                    .children_pool = all_children.items,
                    .min_costs = min_node_cost,
                    .chosen = bnb_chosen,
                    .required = required_count,
                    .best_choice = best_choice,
                    .best_cost = &best_cost,
                    .cycle_buf = scratch_state,
                    .budget = self.config.exact_state_budget,
                };
                bnb.search(Ops.zero());
                is_exact = !bnb.hit_budget;
            }

            // Step 3: Iterative local & coordinated shared-subexpression improvement
            // when exact search was skipped or reached its state budget.
            if (!is_exact and self.config.max_local_iters > 0) {
                var trial_choice = try allocator.alloc(?usize, num_classes);
                defer allocator.free(trial_choice);

                const active_mask = try allocator.alloc(u8, num_classes);
                defer allocator.free(active_mask);

                var round: usize = 0;
                while (round < self.config.max_local_iters) : (round += 1) {
                    var improved = false;

                    // Fill any unchosen entries with tree_choice so trial swaps are always complete.
                    for (0..num_classes) |u| {
                        if (best_choice[u] == null) best_choice[u] = tree_choice[u];
                    }

                    // Mark currently active classes reachable from roots.
                    _ = EvalHelper.evalDagCost(
                        local_roots,
                        best_choice,
                        candidates_per_class,
                        node_to_cand,
                        all_children.items,
                        active_mask,
                    );

                    // 3a. Single-class swap pass.
                    for (0..num_classes) |u| {
                        if (active_mask[u] != 2) continue;
                        const orig = best_choice[u];
                        for (candidates_per_class[u]) |cand| {
                            if (!Ops.isFinite(cand.tree_cost)) continue;
                            if (orig != null and orig.? == cand.node_idx) continue;
                            best_choice[u] = cand.node_idx;
                            if (EvalHelper.evalDagCost(
                                local_roots,
                                best_choice,
                                candidates_per_class,
                                node_to_cand,
                                all_children.items,
                                scratch_state,
                            )) |new_cost| {
                                if (Ops.lessThan(new_cost, best_cost)) {
                                    best_cost = new_cost;
                                    improved = true;
                                    break;
                                }
                            }
                            best_choice[u] = orig;
                        }
                    }

                    // 3b. Coordinated shared-subexpression swap pass:
                    // For each candidate shared class `s`, try switching all active classes
                    // that have a node consuming `s` to their cheapest node consuming `s`.
                    _ = EvalHelper.evalDagCost(
                        local_roots,
                        best_choice,
                        candidates_per_class,
                        node_to_cand,
                        all_children.items,
                        active_mask,
                    );
                    for (0..num_classes) |shared_s| {
                        @memcpy(trial_choice, best_choice);
                        var switched_count: usize = 0;
                        for (0..num_classes) |u| {
                            if (active_mask[u] != 2 or u == shared_s) continue;
                            var best_using_s: ?usize = null;
                            var best_using_cost = Ops.infinity();
                            for (candidates_per_class[u]) |cand| {
                                if (!Ops.isFinite(cand.tree_cost)) continue;
                                const ch_slice = all_children.items[cand.children_start .. cand.children_start + cand.children_len];
                                var uses_s = false;
                                for (ch_slice) |v| {
                                    if (v == shared_s) {
                                        uses_s = true;
                                        break;
                                    }
                                }
                                if (uses_s and Ops.lessThan(cand.self_cost, best_using_cost)) {
                                    best_using_cost = cand.self_cost;
                                    best_using_s = cand.node_idx;
                                }
                            }
                            if (best_using_s) |ni| {
                                if (trial_choice[u] == null or trial_choice[u].? != ni) {
                                    trial_choice[u] = ni;
                                    switched_count += 1;
                                }
                            }
                        }
                        if (switched_count >= 2) {
                            if (EvalHelper.evalDagCost(
                                local_roots,
                                trial_choice,
                                candidates_per_class,
                                node_to_cand,
                                all_children.items,
                                scratch_state,
                            )) |new_cost| {
                                if (Ops.lessThan(new_cost, best_cost)) {
                                    best_cost = new_cost;
                                    @memcpy(best_choice, trial_choice);
                                    improved = true;
                                }
                            }
                        }
                    }

                    if (!improved) break;
                }
            }

            // Step 4: Reconstruct strictly acyclic, deduplicated topological DagExpr.
            var dag: lang_mod.DagExpr(Language) = .{};
            errdefer dag.deinit(allocator);

            const emitted = try allocator.alloc(?Id, num_classes);
            defer allocator.free(emitted);
            @memset(emitted, null);

            @memset(scratch_state, 0);

            const Emitter = struct {
                allocator: Allocator,
                egraph: *const EG,
                local_to_class: []const Id,
                class_to_local: *const std.AutoHashMapUnmanaged(Id, usize),
                best_choice: []const ?usize,
                emitted: []?Id,
                visiting: []u8,
                dag: *lang_mod.DagExpr(Language),

                fn emit(em: *@This(), u: usize) ExtractError!Id {
                    if (em.emitted[u]) |existing| return existing;
                    if (em.visiting[u] == 1) return error.CycleDetected;
                    em.visiting[u] = 1;

                    const cid = em.local_to_class[u];
                    const node_idx = em.best_choice[u] orelse return error.NoAcyclicExtraction;
                    const src_node = em.egraph.getClass(cid).nodes.items[node_idx];

                    var copy = try lang_mod.cloneNode(Language, src_node, em.allocator);
                    errdefer lang_mod.deinitNode(Language, &copy, em.allocator);

                    for (copy.childrenMut()) |*c| {
                        const child_local = em.class_to_local.get(em.egraph.find(c.*)).?;
                        c.* = try em.emit(child_local);
                    }

                    const out_id = Id.fromIndex(em.dag.nodes.items.len);
                    try em.dag.nodes.append(em.allocator, copy);
                    errdefer {
                        if (em.dag.nodes.pop()) |popped| {
                            var tmp = popped;
                            lang_mod.deinitNode(Language, &tmp, em.allocator);
                        }
                    }
                    try em.dag.eclass_ids.append(em.allocator, cid);

                    em.visiting[u] = 2;
                    em.emitted[u] = out_id;
                    return out_id;
                }
            };

            var emitter = Emitter{
                .allocator = allocator,
                .egraph = self.egraph,
                .local_to_class = local_to_class.items,
                .class_to_local = &class_to_local,
                .best_choice = best_choice,
                .emitted = emitted,
                .visiting = scratch_state,
                .dag = &dag,
            };

            try dag.roots.ensureTotalCapacity(allocator, local_roots.len);
            for (local_roots) |r| {
                const emitted_root = try emitter.emit(r);
                dag.roots.appendAssumeCapacity(emitted_root);
            }

            // Recompute exact final cost directly from emitted unique DAG nodes.
            var verified_cost = Ops.zero();
            for (dag.eclass_ids.items, 0..) |cid, idx| {
                const u = class_to_local.get(cid).?;
                const node_idx = best_choice[u].?;
                _ = idx;
                const cand = candidates_per_class[u][node_to_cand[u][node_idx]];
                verified_cost = Ops.add(verified_cost, cand.self_cost);
            }

            return .{
                .dag = dag,
                .cost = verified_cost,
                .is_exact = is_exact,
            };
        }
    };
}
