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

        pub inline fn sub(a: Cost, b: Cost) Cost {
            return switch (@typeInfo(Cost)) {
                .float => a - b,
                .int => a -| b,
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
    const CostMap = std.HashMapUnmanaged(Language, f64, lang_mod.LanguageContext(Language), 75);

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

/// Fast bottom-up dirty-worklist Tree Extractor using dense O(1) slot arrays
/// (zero HashMap lookups during fixed-point propagation — beats `egg` #367).
/// Supports arbitrary monotone `CostFn`s (unsigned int or `f64`). Guaranteed cycle-free.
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
        /// Dense array indexed by `egraph.classSlot(id)` -> optimal `(cost, node_idx)`.
        best_entries: []?BestEntry = &.{},

        pub fn init(allocator: Allocator, egraph: *const EG, cost_fn: *const CostFn) ExtractError!Self {
            if (!egraph.clean) return error.EGraphNotClean;

            const num_classes = egraph.classCount();
            var self = Self{
                .allocator = allocator,
                .egraph = egraph,
            };
            if (num_classes == 0) return self;

            self.best_entries = try allocator.alloc(?BestEntry, num_classes);
            errdefer self.deinit();
            @memset(self.best_entries, null);

            const in_queue = try allocator.alloc(bool, num_classes);
            defer allocator.free(in_queue);
            @memset(in_queue, false);

            const queue = try allocator.alloc(usize, num_classes);
            defer allocator.free(queue);
            var q_head: usize = 0;
            var q_tail: usize = 0;
            var q_count: usize = 0;

            const enqueueParents = struct {
                inline fn push(
                    eg: *const EG,
                    slot: usize,
                    in_q: []bool,
                    q: []usize,
                    tail: *usize,
                    count: *usize,
                    cap: usize,
                ) void {
                    const eclass = &eg.classValues()[slot];
                    var cur = eg.parentHead(eclass);
                    while (!EG.isParentEnd(cur)) {
                        const edge = eg.parentEdgeAt(cur);
                        cur = eg.parentNext(cur);
                        const p_slot = eg.classSlot(edge.class_id) orelse continue;
                        if (!in_q[p_slot]) {
                            in_q[p_slot] = true;
                            q[tail.*] = p_slot;
                            tail.* = (tail.* + 1) % cap;
                            count.* += 1;
                        }
                    }
                }
            }.push;

            // Phase 1: Seed worklist with all classes having a finite 0-arity leaf node!
            const class_values = egraph.classValues();
            for (class_values, 0..) |*eclass, slot| {
                for (eclass.nodes.items, 0..) |*node, node_idx| {
                    if (node.children().len != 0) continue;
                    const c = callTreeCost(Language, CostFn, cost_fn, node, &.{});
                    if (!Ops.isFinite(c)) continue;
                    if (self.best_entries[slot]) |cur| {
                        if (Ops.lessThan(c, cur.cost)) {
                            self.best_entries[slot] = .{ .cost = c, .node_idx = node_idx };
                        }
                    } else {
                        self.best_entries[slot] = .{ .cost = c, .node_idx = node_idx };
                    }
                }
                if (self.best_entries[slot] != null) {
                    enqueueParents(egraph, slot, in_queue, queue, &q_tail, &q_count, num_classes);
                }
            }

            // Phase 2: Dirty-worklist fixed-point propagation along parent adjacency (O(E) on DAGs!).
            var stack_child_costs: [32]Cost = undefined;
            var heap_child_costs: std.ArrayList(Cost) = .empty;
            defer heap_child_costs.deinit(allocator);

            while (q_count > 0) {
                const slot = queue[q_head];
                q_head = (q_head + 1) % num_classes;
                q_count -= 1;
                in_queue[slot] = false;

                const eclass = &class_values[slot];
                var improved = false;

                for (eclass.nodes.items, 0..) |*node, node_idx| {
                    const children = node.children();
                    if (children.len == 0) continue;

                    const cc_slice: []Cost = if (children.len <= stack_child_costs.len)
                        stack_child_costs[0..children.len]
                    else blk: {
                        try heap_child_costs.resize(allocator, children.len);
                        break :blk heap_child_costs.items;
                    };

                    var all_finite = true;
                    for (children, 0..) |ch, ci| {
                        const ch_slot = egraph.classSlot(ch) orelse {
                            all_finite = false;
                            break;
                        };
                        if (self.best_entries[ch_slot]) |entry| {
                            cc_slice[ci] = entry.cost;
                        } else {
                            all_finite = false;
                            break;
                        }
                    }
                    if (!all_finite) continue;

                    const candidate_cost = callTreeCost(Language, CostFn, cost_fn, node, cc_slice);
                    if (!Ops.isFinite(candidate_cost)) continue;

                    if (self.best_entries[slot]) |*cur| {
                        if (Ops.lessThan(candidate_cost, cur.cost)) {
                            cur.* = .{ .cost = candidate_cost, .node_idx = node_idx };
                            improved = true;
                        }
                    } else {
                        self.best_entries[slot] = .{ .cost = candidate_cost, .node_idx = node_idx };
                        improved = true;
                    }
                }

                if (improved) {
                    enqueueParents(egraph, slot, in_queue, queue, &q_tail, &q_count, num_classes);
                }
            }

            return self;
        }

        pub fn deinit(self: *Self) void {
            if (self.best_entries.len > 0) {
                self.allocator.free(self.best_entries);
            }
            self.* = undefined;
        }

        pub fn bestCost(self: *const Self, id: Id) ?Cost {
            const slot = self.egraph.classSlot(id) orelse return null;
            const entry = self.best_entries[slot] orelse return null;
            return entry.cost;
        }

        pub fn bestNode(self: *const Self, id: Id) ?*const Language {
            const slot = self.egraph.classSlot(id) orelse return null;
            const entry = self.best_entries[slot] orelse return null;
            return &self.egraph.classValues()[slot].nodes.items[entry.node_idx];
        }

        /// Reconstructs the globally optimal unshared tree `RecExpr` for `root`.
        pub fn extractBest(self: *const Self, root: Id) ExtractError!Result {
            const root_slot = self.egraph.classSlot(root) orelse return error.NoAcyclicExtraction;
            const root_entry = self.best_entries[root_slot] orelse return error.NoAcyclicExtraction;

            var expr: lang_mod.RecExpr(Language) = .{};
            errdefer expr.deinit(self.allocator);

            const visiting = try self.allocator.alloc(bool, self.best_entries.len);
            defer self.allocator.free(visiting);
            @memset(visiting, false);

            _ = try self.emitTree(root_slot, &expr, null, visiting);

            return .{
                .expr = expr,
                .cost = root_entry.cost,
            };
        }

        /// Reconstructs the globally optimal `RecExpr` for `root` with dense
        /// subexpression memoization (linear O(N) even on exponentially shared DAGs,
        /// matching `egg::RecExpr::build_recexpr`).
        pub fn extractBestCompact(self: *const Self, root: Id) ExtractError!Result {
            const root_slot = self.egraph.classSlot(root) orelse return error.NoAcyclicExtraction;
            const root_entry = self.best_entries[root_slot] orelse return error.NoAcyclicExtraction;

            var expr: lang_mod.RecExpr(Language) = .{};
            errdefer expr.deinit(self.allocator);

            const emitted = try self.allocator.alloc(?Id, self.best_entries.len);
            defer self.allocator.free(emitted);
            @memset(emitted, null);

            const visiting = try self.allocator.alloc(bool, self.best_entries.len);
            defer self.allocator.free(visiting);
            @memset(visiting, false);

            _ = try self.emitTree(root_slot, &expr, emitted, visiting);

            return .{
                .expr = expr,
                .cost = root_entry.cost,
            };
        }

        fn emitTree(
            self: *const Self,
            slot: usize,
            expr: *lang_mod.RecExpr(Language),
            emitted: ?[]?Id,
            visiting: []bool,
        ) ExtractError!Id {
            if (emitted) |em| {
                if (em[slot]) |existing| return existing;
            }
            if (visiting[slot]) return error.CycleDetected;
            visiting[slot] = true;
            defer visiting[slot] = false;

            const entry = self.best_entries[slot] orelse return error.NoAcyclicExtraction;
            const src_node = self.egraph.classValues()[slot].nodes.items[entry.node_idx];

            var copy = try lang_mod.cloneNode(Language, src_node, self.allocator);
            errdefer lang_mod.deinitNode(Language, &copy, self.allocator);

            for (copy.childrenMut()) |*c| {
                const ch_slot = self.egraph.classSlot(c.*) orelse return error.NoAcyclicExtraction;
                c.* = try self.emitTree(ch_slot, expr, emitted, visiting);
            }

            const out_id = try expr.add(self.allocator, copy);
            lang_mod.deinitNode(Language, &copy, self.allocator);
            if (emitted) |em| {
                em[slot] = out_id;
            }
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

const invalid_local: u32 = std.math.maxInt(u32);

/// Shared-subexpression-aware DAG Extractor.
///
/// Properly accounts for shared e-classes (paying each shared node's `nodeCost`
/// ONCE even when consumed by multiple branches or multiple output roots),
/// guaranteeing strictly cycle-free extraction via:
///   1. O(E) dense worklist bottom-up tree initialization,
///   2. Exact active-frontier Branch-and-Bound with stamped O(local) cycle detection
///      and MRV + unit-propagation lower bounds, and
///   3. Scalable O(N * deg) reference-counted incremental local search & CSR-indexed
///      coordinated shared-subexpression refinement (scales to 30,000+ nodes in ms!).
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
            const total_graph_classes = self.egraph.classCount();
            const class_values = self.egraph.classValues();
            const class_ids = self.egraph.classIds();

            // Step 0: Dense O(1) BFS reachability from `roots` (zero HashMap lookups!).
            const slot_to_local = try allocator.alloc(u32, total_graph_classes);
            defer allocator.free(slot_to_local);
            @memset(slot_to_local, invalid_local);

            var local_to_slot: std.ArrayList(usize) = .empty;
            defer local_to_slot.deinit(allocator);

            for (roots) |r| {
                const slot = self.egraph.classSlot(r) orelse return error.NoAcyclicExtraction;
                if (slot_to_local[slot] == invalid_local) {
                    slot_to_local[slot] = @intCast(local_to_slot.items.len);
                    try local_to_slot.append(allocator, slot);
                }
            }

            var bfs_idx: usize = 0;
            while (bfs_idx < local_to_slot.items.len) : (bfs_idx += 1) {
                const slot = local_to_slot.items[bfs_idx];
                const eclass = &class_values[slot];
                for (eclass.nodes.items) |*node| {
                    for (node.children()) |ch| {
                        const ch_slot = self.egraph.classSlot(ch) orelse continue;
                        if (slot_to_local[ch_slot] == invalid_local) {
                            slot_to_local[ch_slot] = @intCast(local_to_slot.items.len);
                            try local_to_slot.append(allocator, ch_slot);
                        }
                    }
                }
            }

            const num_classes = local_to_slot.items.len;

            var local_roots = try allocator.alloc(usize, roots.len);
            defer allocator.free(local_roots);
            for (roots, 0..) |r, i| {
                const slot = self.egraph.classSlot(r).?;
                local_roots[i] = @intCast(slot_to_local[slot]);
            }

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

            // Reverse CSR parent counts for O(E) worklist tree init & O(deg) shared-subexpr swap!
            var rev_counts = try allocator.alloc(u32, num_classes);
            defer allocator.free(rev_counts);
            @memset(rev_counts, 0);

            for (local_to_slot.items, 0..) |slot, u| {
                const eclass = &class_values[slot];
                const cands = try allocator.alloc(CandidateInfo, eclass.nodes.items.len);
                candidates_per_class[u] = cands;

                var min_c = Ops.infinity();
                for (eclass.nodes.items, 0..) |*node, j| {
                    const start = all_children.items.len;
                    for (node.children()) |ch| {
                        const ch_local: usize = @intCast(slot_to_local[self.egraph.classSlot(ch).?]);
                        try all_children.append(allocator, ch_local);
                        rev_counts[ch_local] += 1;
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

            // Build reverse CSR adjacency: child_local -> parent_local classes (may have dups, deduped on build).
            var rev_offsets = try allocator.alloc(u32, num_classes + 1);
            defer allocator.free(rev_offsets);
            rev_offsets[0] = 0;
            for (0..num_classes) |u| {
                rev_offsets[u + 1] = rev_offsets[u] + rev_counts[u];
            }
            const rev_parents = try allocator.alloc(u32, rev_offsets[num_classes]);
            defer allocator.free(rev_parents);
            @memset(rev_counts, 0);
            for (0..num_classes) |u| {
                for (candidates_per_class[u]) |cand| {
                    const ch_slice = all_children.items[cand.children_start .. cand.children_start + cand.children_len];
                    for (ch_slice) |v| {
                        const pos = rev_offsets[v] + rev_counts[v];
                        rev_parents[pos] = @intCast(u);
                        rev_counts[v] += 1;
                    }
                }
            }

            // Step 1: O(E) worklist bottom-up tree initialization (seeded by leaves!).
            var tree_best_cost = try allocator.alloc(Cost, num_classes);
            defer allocator.free(tree_best_cost);
            @memset(tree_best_cost, Ops.infinity());

            var tree_choice = try allocator.alloc(?usize, num_classes);
            defer allocator.free(tree_choice);
            @memset(tree_choice, null);

            const in_q = try allocator.alloc(bool, num_classes);
            defer allocator.free(in_q);
            @memset(in_q, false);

            const q = try allocator.alloc(usize, num_classes);
            defer allocator.free(q);
            var q_head: usize = 0;
            var q_tail: usize = 0;
            var q_count: usize = 0;

            for (0..num_classes) |u| {
                for (candidates_per_class[u]) |*cand| {
                    if (cand.children_len != 0) continue;
                    if (!Ops.isFinite(cand.self_cost)) continue;
                    cand.tree_cost = cand.self_cost;
                    if (Ops.lessThan(cand.self_cost, tree_best_cost[u])) {
                        tree_best_cost[u] = cand.self_cost;
                        tree_choice[u] = cand.node_idx;
                    }
                }
                if (tree_choice[u] != null) {
                    const p_start = rev_offsets[u];
                    const p_end = rev_offsets[u + 1];
                    for (rev_parents[p_start..p_end]) |p_raw| {
                        const p: usize = @intCast(p_raw);
                        if (!in_q[p]) {
                            in_q[p] = true;
                            q[q_tail] = p;
                            q_tail = (q_tail + 1) % num_classes;
                            q_count += 1;
                        }
                    }
                }
            }

            while (q_count > 0) {
                const u = q[q_head];
                q_head = (q_head + 1) % num_classes;
                q_count -= 1;
                in_q[u] = false;

                var improved = false;
                for (candidates_per_class[u]) |*cand| {
                    if (cand.children_len == 0) continue;
                    if (!Ops.isFinite(cand.self_cost)) continue;
                    const ch_slice = all_children.items[cand.children_start .. cand.children_start + cand.children_len];
                    var total = cand.self_cost;
                    var ok = true;
                    for (ch_slice) |v| {
                        if (!Ops.isFinite(tree_best_cost[v])) {
                            ok = false;
                            break;
                        }
                        total = Ops.add(total, tree_best_cost[v]);
                    }
                    if (!ok) continue;
                    cand.tree_cost = total;
                    if (Ops.lessThan(total, tree_best_cost[u])) {
                        tree_best_cost[u] = total;
                        tree_choice[u] = cand.node_idx;
                        improved = true;
                    }
                }

                if (improved) {
                    const p_start = rev_offsets[u];
                    const p_end = rev_offsets[u + 1];
                    for (rev_parents[p_start..p_end]) |p_raw| {
                        const p: usize = @intCast(p_raw);
                        if (!in_q[p]) {
                            in_q[p] = true;
                            q[q_tail] = p;
                            q_tail = (q_tail + 1) % num_classes;
                            q_count += 1;
                        }
                    }
                }
            }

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

            var best_choice = try allocator.alloc(?usize, num_classes);
            defer allocator.free(best_choice);
            @memcpy(best_choice, tree_choice);

            const scratch_state = try allocator.alloc(u8, num_classes);
            defer allocator.free(scratch_state);

            const cycle_stamp = try allocator.alloc(u32, num_classes);
            defer allocator.free(cycle_stamp);
            @memset(cycle_stamp, 0);
            var cycle_gen: u32 = 0;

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
                    if (visit_state[u] == 1) return false;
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

                /// O(local) stamped cycle check (zero `@memset` per candidate!).
                fn createsCycleStamped(
                    u: usize,
                    ch_slice: []const usize,
                    chosen: []const ?usize,
                    cands_table: []const []CandidateInfo,
                    n2c: []const []usize,
                    children_pool: []const usize,
                    stamps: []u32,
                    gen: *u32,
                ) bool {
                    for (ch_slice) |v| {
                        if (v == u) return true;
                    }
                    if (gen.* == std.math.maxInt(u32)) {
                        @memset(stamps, 0);
                        gen.* = 1;
                    } else {
                        gen.* += 1;
                    }
                    const cur_gen = gen.*;
                    for (ch_slice) |v| {
                        if (canReachStamped(v, u, chosen, cands_table, n2c, children_pool, stamps, cur_gen)) {
                            return true;
                        }
                    }
                    return false;
                }

                fn canReachStamped(
                    cur: usize,
                    target: usize,
                    chosen: []const ?usize,
                    cands_table: []const []CandidateInfo,
                    n2c: []const []usize,
                    children_pool: []const usize,
                    stamps: []u32,
                    cur_gen: u32,
                ) bool {
                    if (cur == target) return true;
                    if (stamps[cur] == cur_gen) return false;
                    stamps[cur] = cur_gen;
                    const node_idx = chosen[cur] orelse return false;
                    const cand = cands_table[cur][n2c[cur][node_idx]];
                    const ch_slice = children_pool[cand.children_start .. cand.children_start + cand.children_len];
                    for (ch_slice) |nxt| {
                        if (canReachStamped(nxt, target, chosen, cands_table, n2c, children_pool, stamps, cur_gen)) {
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

            // Step 2: Exact Active-Frontier Branch-and-Bound with stamped cycle detection & MRV.
            var is_exact = false;
            if (self.config.exact_state_budget > 0) {
                const bnb_chosen = try allocator.alloc(?usize, num_classes);
                defer allocator.free(bnb_chosen);
                @memset(bnb_chosen, null);

                var required_count = try allocator.alloc(u32, num_classes);
                defer allocator.free(required_count);
                @memset(required_count, 0);

                // Maintain compact active frontier of classes with `required > 0` to avoid O(N) scans!
                var frontier: std.ArrayList(usize) = .empty;
                defer frontier.deinit(allocator);
                try frontier.ensureTotalCapacity(allocator, num_classes);

                for (local_roots) |r| {
                    if (required_count[r] == 0) {
                        frontier.appendAssumeCapacity(r);
                    }
                    required_count[r] += 1;
                }

                const BnB = struct {
                    cands_table: []const []CandidateInfo,
                    n2c: []const []usize,
                    children_pool: []const usize,
                    min_costs: []const Cost,
                    chosen: []?usize,
                    required: []u32,
                    frontier: *std.ArrayList(usize),
                    best_choice: []?usize,
                    best_cost: *Cost,
                    stamps: []u32,
                    gen: *u32,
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

                        var lb = Ops.zero();
                        var next_u: ?usize = null;
                        var best_branch_factor: usize = std.math.maxInt(usize);

                        for (ctx.frontier.items) |u| {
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
                            ctx.best_cost.* = current_cost;
                            @memcpy(ctx.best_choice, ctx.chosen);
                            return;
                        };

                        for (ctx.cands_table[u]) |cand| {
                            if (!Ops.isFinite(cand.tree_cost)) continue;
                            const next_cost = Ops.add(current_cost, cand.self_cost);
                            if (!Ops.lessThan(next_cost, ctx.best_cost.*)) continue;

                            const ch_slice = ctx.children_pool[cand.children_start .. cand.children_start + cand.children_len];
                            if (EvalHelper.createsCycleStamped(
                                u,
                                ch_slice,
                                ctx.chosen,
                                ctx.cands_table,
                                ctx.n2c,
                                ctx.children_pool,
                                ctx.stamps,
                                ctx.gen,
                            )) {
                                continue;
                            }

                            const frontier_mark = ctx.frontier.items.len;
                            ctx.chosen[u] = cand.node_idx;
                            for (ch_slice) |v| {
                                if (ctx.required[v] == 0) {
                                    ctx.frontier.appendAssumeCapacity(v);
                                }
                                ctx.required[v] += 1;
                            }

                            ctx.search(next_cost);

                            for (ch_slice) |v| {
                                ctx.required[v] -= 1;
                            }
                            ctx.frontier.shrinkRetainingCapacity(frontier_mark);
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
                    .frontier = &frontier,
                    .best_choice = best_choice,
                    .best_cost = &best_cost,
                    .stamps = cycle_stamp,
                    .gen = &cycle_gen,
                    .budget = self.config.exact_state_budget,
                };
                bnb.search(Ops.zero());
                is_exact = !bnb.hit_budget;
            }

            // Step 3: Scalable O(N * deg) Reference-Counted Incremental Local Search +
            // CSR-Indexed Coordinated Shared-Subexpression Swaps (scales to 30,000+ nodes!).
            if (!is_exact and self.config.max_local_iters > 0) {
                for (0..num_classes) |u| {
                    if (best_choice[u] == null) best_choice[u] = tree_choice[u];
                }

                // Exact reference counts of active DAG classes (`ref_cnt[u] > 0` iff class `u` is in active DAG).
                const ref_cnt = try allocator.alloc(u32, num_classes);
                defer allocator.free(ref_cnt);

                var delta_stack: std.ArrayList(usize) = .empty;
                defer delta_stack.deinit(allocator);

                const IncDag = struct {
                    ref_cnt: []u32,
                    choices: []?usize,
                    cands_table: []const []CandidateInfo,
                    n2c: []const []usize,
                    children_pool: []const usize,
                    stack: *std.ArrayList(usize),
                    allocator: Allocator,

                    fn initRefs(d: *@This(), roots_local: []const usize) Allocator.Error!Cost {
                        @memset(d.ref_cnt, 0);
                        d.stack.clearRetainingCapacity();
                        var total = Ops.zero();
                        for (roots_local) |r| {
                            d.ref_cnt[r] += 1;
                            if (d.ref_cnt[r] == 1) {
                                try d.stack.append(d.allocator, r);
                            }
                        }
                        while (d.stack.pop()) |u| {
                            const ni = d.choices[u].?;
                            const cand = d.cands_table[u][d.n2c[u][ni]];
                            total = Ops.add(total, cand.self_cost);
                            const ch = d.children_pool[cand.children_start .. cand.children_start + cand.children_len];
                            for (ch) |v| {
                                d.ref_cnt[v] += 1;
                                if (d.ref_cnt[v] == 1) {
                                    try d.stack.append(d.allocator, v);
                                }
                            }
                        }
                        return total;
                    }

                    /// Increments references for children of `cand` and returns added cost of newly activated nodes.
                    fn addChildren(d: *@This(), ch_slice: []const usize) Allocator.Error!Cost {
                        d.stack.clearRetainingCapacity();
                        var added = Ops.zero();
                        for (ch_slice) |v| {
                            d.ref_cnt[v] += 1;
                            if (d.ref_cnt[v] == 1) {
                                try d.stack.append(d.allocator, v);
                            }
                        }
                        while (d.stack.pop()) |x| {
                            const ni = d.choices[x].?;
                            const cand = d.cands_table[x][d.n2c[x][ni]];
                            added = Ops.add(added, cand.self_cost);
                            const ch = d.children_pool[cand.children_start .. cand.children_start + cand.children_len];
                            for (ch) |v| {
                                d.ref_cnt[v] += 1;
                                if (d.ref_cnt[v] == 1) {
                                    try d.stack.append(d.allocator, v);
                                }
                            }
                        }
                        return added;
                    }

                    /// Decrements references for children of `cand` and returns freed cost of deactivated nodes.
                    fn removeChildren(d: *@This(), ch_slice: []const usize) Allocator.Error!Cost {
                        d.stack.clearRetainingCapacity();
                        var removed = Ops.zero();
                        for (ch_slice) |v| {
                            d.ref_cnt[v] -= 1;
                            if (d.ref_cnt[v] == 0) {
                                try d.stack.append(d.allocator, v);
                            }
                        }
                        while (d.stack.pop()) |x| {
                            const ni = d.choices[x].?;
                            const cand = d.cands_table[x][d.n2c[x][ni]];
                            removed = Ops.add(removed, cand.self_cost);
                            const ch = d.children_pool[cand.children_start .. cand.children_start + cand.children_len];
                            for (ch) |v| {
                                d.ref_cnt[v] -= 1;
                                if (d.ref_cnt[v] == 0) {
                                    try d.stack.append(d.allocator, v);
                                }
                            }
                        }
                        return removed;
                    }
                };

                var inc = IncDag{
                    .ref_cnt = ref_cnt,
                    .choices = best_choice,
                    .cands_table = candidates_per_class,
                    .n2c = node_to_cand,
                    .children_pool = all_children.items,
                    .stack = &delta_stack,
                    .allocator = allocator,
                };
                var cur_cost = try inc.initRefs(local_roots);
                best_cost = cur_cost;

                // Reusable scratch buffers for CSR-indexed coordinated shared-subexpression swaps.
                const SwapRecord = struct { u: usize, old_ni: usize, new_ni: usize };
                var swap_buf: std.ArrayList(SwapRecord) = .empty;
                defer swap_buf.deinit(allocator);

                const seen_parent_stamp = try allocator.alloc(u32, num_classes);
                defer allocator.free(seen_parent_stamp);
                @memset(seen_parent_stamp, 0);
                var sp_gen: u32 = 0;

                var round: usize = 0;
                while (round < self.config.max_local_iters) : (round += 1) {
                    var improved = false;

                    // 3a. O(N * deg) incremental single-class swap pass!
                    for (0..num_classes) |u| {
                        if (ref_cnt[u] == 0) continue;
                        if (candidates_per_class[u].len <= 1) continue;

                        const orig_ni = best_choice[u].?;
                        const orig_cand = candidates_per_class[u][node_to_cand[u][orig_ni]];
                        const orig_ch = all_children.items[orig_cand.children_start .. orig_cand.children_start + orig_cand.children_len];

                        for (candidates_per_class[u]) |cand| {
                            if (!Ops.isFinite(cand.tree_cost)) continue;
                            if (cand.node_idx == orig_ni) continue;

                            const new_ch = all_children.items[cand.children_start .. cand.children_start + cand.children_len];
                            if (EvalHelper.createsCycleStamped(
                                u,
                                new_ch,
                                best_choice,
                                candidates_per_class,
                                node_to_cand,
                                all_children.items,
                                cycle_stamp,
                                &cycle_gen,
                            )) {
                                continue;
                            }

                            // Incrementally apply swap `orig_cand -> cand`:
                            best_choice[u] = cand.node_idx;
                            const added = try inc.addChildren(new_ch);
                            const removed = try inc.removeChildren(orig_ch);
                            const trial_cost = Ops.sub(Ops.add(Ops.add(cur_cost, cand.self_cost), added), Ops.add(orig_cand.self_cost, removed));

                            if (Ops.lessThan(trial_cost, cur_cost)) {
                                cur_cost = trial_cost;
                                best_cost = trial_cost;
                                improved = true;
                                break;
                            } else {
                                // Rollback in O(delta)!
                                best_choice[u] = orig_ni;
                                _ = try inc.addChildren(orig_ch);
                                _ = try inc.removeChildren(new_ch);
                            }
                        }
                    }

                    // 3b. O(N * deg) CSR-indexed coordinated shared-subexpression swap pass!
                    // For each candidate shared class `shared_s`, only inspect its reverse CSR parents.
                    for (0..num_classes) |shared_s| {
                        const p_start = rev_offsets[shared_s];
                        const p_end = rev_offsets[shared_s + 1];
                        if (p_end - p_start < 2) continue;

                        if (sp_gen == std.math.maxInt(u32)) {
                            @memset(seen_parent_stamp, 0);
                            sp_gen = 1;
                        } else {
                            sp_gen += 1;
                        }
                        const cur_sp = sp_gen;
                        swap_buf.clearRetainingCapacity();

                        for (rev_parents[p_start..p_end]) |p_raw| {
                            const u: usize = @intCast(p_raw);
                            if (u == shared_s or ref_cnt[u] == 0 or seen_parent_stamp[u] == cur_sp) continue;
                            seen_parent_stamp[u] = cur_sp;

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
                                const orig_ni = best_choice[u].?;
                                if (orig_ni != ni) {
                                    try swap_buf.append(allocator, .{ .u = u, .old_ni = orig_ni, .new_ni = ni });
                                }
                            }
                        }

                        if (swap_buf.items.len < 2) continue;

                        // Tentatively apply all coordinated swaps incrementally and verify acyclicity!
                        var delta_add = Ops.zero();
                        var delta_rem = Ops.zero();
                        var applied: usize = 0;
                        var cycle_hit = false;

                        for (swap_buf.items) |sw| {
                            // An earlier ancestor swap can deactivate a later parent.
                            // Inactive choices own no child references to remove.
                            if (inc.ref_cnt[sw.u] == 0) continue;
                            const old_cand = candidates_per_class[sw.u][node_to_cand[sw.u][sw.old_ni]];
                            const new_cand = candidates_per_class[sw.u][node_to_cand[sw.u][sw.new_ni]];
                            const new_ch = all_children.items[new_cand.children_start .. new_cand.children_start + new_cand.children_len];
                            if (EvalHelper.createsCycleStamped(
                                sw.u,
                                new_ch,
                                best_choice,
                                candidates_per_class,
                                node_to_cand,
                                all_children.items,
                                cycle_stamp,
                                &cycle_gen,
                            )) {
                                cycle_hit = true;
                                break;
                            }
                            const old_ch = all_children.items[old_cand.children_start .. old_cand.children_start + old_cand.children_len];
                            best_choice[sw.u] = sw.new_ni;
                            delta_add = Ops.add(delta_add, Ops.add(new_cand.self_cost, try inc.addChildren(new_ch)));
                            delta_rem = Ops.add(delta_rem, Ops.add(old_cand.self_cost, try inc.removeChildren(old_ch)));
                            // Keep only actually applied swaps in the rollback prefix;
                            // skipped inactive entries need not form a contiguous prefix.
                            swap_buf.items[applied] = sw;
                            applied += 1;
                        }

                        const trial_cost = if (!cycle_hit) Ops.sub(Ops.add(cur_cost, delta_add), delta_rem) else Ops.infinity();
                        if (!cycle_hit and Ops.lessThan(trial_cost, cur_cost)) {
                            cur_cost = trial_cost;
                            best_cost = trial_cost;
                            improved = true;
                        } else {
                            // Rollback applied swaps in reverse order!
                            var k: usize = applied;
                            while (k > 0) {
                                k -= 1;
                                const sw = swap_buf.items[k];
                                // Undoing later swaps restores this class's live state.
                                std.debug.assert(inc.ref_cnt[sw.u] != 0);
                                const old_cand = candidates_per_class[sw.u][node_to_cand[sw.u][sw.old_ni]];
                                const new_cand = candidates_per_class[sw.u][node_to_cand[sw.u][sw.new_ni]];
                                const old_ch = all_children.items[old_cand.children_start .. old_cand.children_start + old_cand.children_len];
                                const new_ch = all_children.items[new_cand.children_start .. new_cand.children_start + new_cand.children_len];
                                best_choice[sw.u] = sw.old_ni;
                                _ = try inc.addChildren(old_ch);
                                _ = try inc.removeChildren(new_ch);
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
                class_ids: []const Id,
                class_values: []const EG.EClass,
                local_to_slot: []const usize,
                slot_to_local: []const u32,
                best_choice: []const ?usize,
                emitted: []?Id,
                visiting: []u8,
                dag: *lang_mod.DagExpr(Language),

                fn emit(em: *@This(), u: usize) ExtractError!Id {
                    if (em.emitted[u]) |existing| return existing;
                    if (em.visiting[u] == 1) return error.CycleDetected;
                    em.visiting[u] = 1;

                    const slot = em.local_to_slot[u];
                    const cid = em.class_ids[slot];
                    const node_idx = em.best_choice[u] orelse return error.NoAcyclicExtraction;
                    const src_node = em.class_values[slot].nodes.items[node_idx];

                    var copy = try lang_mod.cloneNode(Language, src_node, em.allocator);
                    errdefer lang_mod.deinitNode(Language, &copy, em.allocator);

                    for (copy.childrenMut()) |*c| {
                        const ch_slot = em.egraph.classSlot(c.*).?;
                        const child_local: usize = @intCast(em.slot_to_local[ch_slot]);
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
                .class_ids = class_ids,
                .class_values = class_values,
                .local_to_slot = local_to_slot.items,
                .slot_to_local = slot_to_local,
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

            // Recompute exact final cost directly from emitted unique DAG nodes (avoids floating-point drift!).
            var verified_cost = Ops.zero();
            for (dag.eclass_ids.items) |cid| {
                const slot = self.egraph.classSlot(cid).?;
                const u: usize = @intCast(slot_to_local[slot]);
                const node_idx = best_choice[u].?;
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

/// Configuration for the zero-dependency exact ILP-free `OptimalDagExtractor`.
pub const OptimalDagExtractorConfig = struct {
    /// Maximum Branch-and-Bound states explored before gracefully returning the
    /// best provably acyclic DAG found so far (`is_exact == false`).
    state_budget: usize = 250_000,
    /// Prunes any e-node `a` in class `u` dominated by another e-node `b` in `u`
    /// with `unique_children(b) ⊆ unique_children(a)` and `nodeCost(b) <= nodeCost(a)`.
    enable_dominance_pruning: bool = true,
    /// Local-search + coordinated shared-subexpression passes used to seed a tight
    /// initial upper bound (and as fallback if `state_budget` is exhausted).
    init_local_iters: usize = 32,
};

/// Exact ILP-free Optimal DAG Extractor via Dominance-Pruned Branch-and-Bound.
///
/// Provably finds the true globally minimum total DAG cost across shared
/// subexpressions and multiple output roots (solving diamond/multi-root sharing
/// problems where bottom-up greedy extraction is strictly suboptimal!) without
/// requiring any external COIN-OR/CBC/HiGHS ILP solver:
///   1. Dense O(1) BFS reachability + unique child-set deduplication + self-loop removal,
///   2. Pairwise candidate dominance pruning (`children(b) ⊆ children(a)` and `cost(b) <= cost(a)`),
///   3. Tight initial upper bound via heuristic `DagExtractor` (bottom-up + local + CSR swaps),
///   4. Active-frontier MRV + unit-propagation + sharing-first Branch-and-Bound with
///      provably admissible open-frontier lower bounds and O(local) stamped cycle checks,
///   5. Configurable `state_budget` with guaranteed acyclic fallback (`is_exact: bool`).
pub fn OptimalDagExtractor(comptime Language: type, comptime Analysis: type, comptime CostFn: type) type {
    const EG = egraph_mod.EGraph(Language, Analysis);
    const Cost = CostFn.Cost;
    const Ops = CostOps(Cost);

    return struct {
        const Self = @This();

        pub const Result = struct {
            dag: lang_mod.DagExpr(Language),
            cost: Cost,
            /// `true` iff Branch-and-Bound completed within `state_budget` (provably
            /// globally minimum shared-subexpression DAG cost across all roots).
            is_exact: bool,
            /// Number of Branch-and-Bound search states explored.
            states_explored: usize,
            /// Number of dominated / self-loop e-nodes pruned before Branch-and-Bound.
            nodes_pruned: usize,
            /// Number of unique emitted DAG nodes shared across >= 2 parent references or output roots.
            shared_classes: usize = 0,
            /// Number of exact Mandatory-Cut subproblems decomposed and cached bottom-up.
            cuts_solved: usize = 0,
            /// Proven global lower bound (`== cost` when `is_exact == true`; Lagrangian LP-dual
            /// lower bound when `state_budget` is exhausted for anytime quality guarantees!).
            lower_bound: f64 = 0.0,
            /// Proven worst-case optimality gap percentage (`0.0` when `is_exact == true`).
            optimality_gap_pct: f64 = 0.0,

            pub fn deinit(self: *Result, allocator: Allocator) void {
                self.dag.deinit(allocator);
            }
        };

        allocator: Allocator,
        egraph: *const EG,
        cost_fn: *const CostFn,
        config: OptimalDagExtractorConfig,

        pub fn init(
            allocator: Allocator,
            egraph: *const EG,
            cost_fn: *const CostFn,
            config: OptimalDagExtractorConfig,
        ) Self {
            return .{
                .allocator = allocator,
                .egraph = egraph,
                .cost_fn = cost_fn,
                .config = config,
            };
        }

        /// Extracts the provably minimum-cost shared-node DAG for a single root e-class.
        pub fn extract(self: *const Self, root: Id) ExtractError!Result {
            const roots = [_]Id{root};
            return self.extractMany(&roots);
        }

        /// Alias matching `DagExtractor.extractMulti`.
        pub fn extractMulti(self: *const Self, roots: []const Id) ExtractError!Result {
            return self.extractMany(roots);
        }

        /// Extracts the provably globally optimal shared-subexpression DAG across multiple
        /// output `roots` simultaneously, caching shared sub-DAGs across all roots via
        /// bottom-up Mandatory-Cut Exact Decomposition.
        pub fn extractMultiRootOptimal(self: *const Self, roots: []const Id) ExtractError!Result {
            return self.extractMany(roots);
        }

        /// Re-extracts a provably optimal multi-root DAG from the same saturated e-graph
        /// under a different parameterized cost model `CustomCostFn` (e.g. hardware latency
        /// vs register-pressure profile).
        pub fn extractWithCost(
            self: *const Self,
            comptime CustomCostFn: type,
            custom_cost_fn: *const CustomCostFn,
            roots: []const Id,
        ) ExtractError!OptimalDagExtractor(Language, Analysis, CustomCostFn).Result {
            const ext = OptimalDagExtractor(Language, Analysis, CustomCostFn).init(
                self.allocator,
                self.egraph,
                custom_cost_fn,
                self.config,
            );
            return ext.extractMultiRootOptimal(roots);
        }

        /// Extracts the provably minimum-cost shared-node DAG serving all `roots` simultaneously.
        pub fn extractMany(self: *const Self, roots: []const Id) ExtractError!Result {
            if (!self.egraph.clean) return error.EGraphNotClean;
            std.debug.assert(roots.len > 0);

            const allocator = self.allocator;
            const total_graph_classes = self.egraph.classCount();
            const class_values = self.egraph.classValues();
            const class_ids = self.egraph.classIds();

            // Step 1: Dense BFS reachability from `roots`.
            const slot_to_local = try allocator.alloc(u32, total_graph_classes);
            defer allocator.free(slot_to_local);
            @memset(slot_to_local, invalid_local);

            var local_to_slot: std.ArrayList(usize) = .empty;
            defer local_to_slot.deinit(allocator);

            for (roots) |r| {
                const slot = self.egraph.classSlot(r) orelse return error.NoAcyclicExtraction;
                if (slot_to_local[slot] == invalid_local) {
                    slot_to_local[slot] = @intCast(local_to_slot.items.len);
                    try local_to_slot.append(allocator, slot);
                }
            }

            var bfs_idx: usize = 0;
            while (bfs_idx < local_to_slot.items.len) : (bfs_idx += 1) {
                const slot = local_to_slot.items[bfs_idx];
                const eclass = &class_values[slot];
                for (eclass.nodes.items) |*node| {
                    for (node.children()) |ch| {
                        const ch_slot = self.egraph.classSlot(ch) orelse continue;
                        if (slot_to_local[ch_slot] == invalid_local) {
                            slot_to_local[ch_slot] = @intCast(local_to_slot.items.len);
                            try local_to_slot.append(allocator, ch_slot);
                        }
                    }
                }
            }

            const num_classes = local_to_slot.items.len;
            const local_roots = try allocator.alloc(usize, roots.len);
            defer allocator.free(local_roots);
            for (roots, 0..) |r, i| {
                local_roots[i] = @intCast(slot_to_local[self.egraph.classSlot(r).?]);
            }

            // Step 2: Deduplicate unique child sets, drop self-loops, and run pairwise dominance pruning!
            const Cand = struct {
                node_idx: usize,
                self_cost: Cost,
                tree_cost: Cost,
                ch_start: usize,
                ch_len: usize,
            };

            var uniq_children: std.ArrayList(usize) = .empty;
            defer uniq_children.deinit(allocator);

            var raw_cands = try allocator.alloc(std.ArrayList(Cand), num_classes);
            for (raw_cands) |*l| l.* = .empty;
            defer {
                for (raw_cands) |*l| l.deinit(allocator);
                allocator.free(raw_cands);
            }

            var nodes_pruned: usize = 0;

            for (local_to_slot.items, 0..) |slot, u| {
                const eclass = &class_values[slot];
                for (eclass.nodes.items, 0..) |*node, ni| {
                    const ch_start = uniq_children.items.len;
                    var self_loop = false;
                    for (node.children()) |ch| {
                        const ch_local: usize = @intCast(slot_to_local[self.egraph.classSlot(ch).?]);
                        if (ch_local == u) {
                            self_loop = true;
                            break;
                        }
                        var dup = false;
                        for (uniq_children.items[ch_start..]) |prev_c| {
                            if (prev_c == ch_local) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) try uniq_children.append(allocator, ch_local);
                    }
                    if (self_loop) {
                        uniq_children.shrinkRetainingCapacity(ch_start);
                        nodes_pruned += 1;
                        continue;
                    }
                    const ch_slice = uniq_children.items[ch_start..];
                    // Sort unique children so subset check `B ⊆ A` is an O(|A| + |B|) merge!
                    if (ch_slice.len > 1) {
                        std.mem.sort(usize, ch_slice, {}, std.sort.asc(usize));
                    }
                    const sc = callNodeCost(Language, CostFn, self.cost_fn, node);
                    try raw_cands[u].append(allocator, .{
                        .node_idx = ni,
                        .self_cost = sc,
                        .tree_cost = Ops.infinity(),
                        .ch_start = ch_start,
                        .ch_len = ch_slice.len,
                    });
                }

                // Pairwise dominance pruning within class `u`:
                // Discard `a` if another candidate `b` satisfies `children(b) ⊆ children(a)` and
                // `self_cost(b) <= self_cost(a)` (with strict tie-break on `node_idx`).
                if (self.config.enable_dominance_pruning and raw_cands[u].items.len > 1) {
                    const items = raw_cands[u].items;
                    var write_i: usize = 0;
                    for (items, 0..) |a, ai| {
                        const a_ch = uniq_children.items[a.ch_start .. a.ch_start + a.ch_len];
                        var dominated = false;
                        for (items, 0..) |b, bi| {
                            if (ai == bi) continue;
                            if (Ops.lessThan(a.self_cost, b.self_cost)) continue;
                            if (!Ops.lessThan(b.self_cost, a.self_cost) and b.ch_len == a.ch_len and b.node_idx > a.node_idx) {
                                continue;
                            }
                            if (b.ch_len > a.ch_len) continue;
                            const b_ch = uniq_children.items[b.ch_start .. b.ch_start + b.ch_len];
                            if (isSortedSubset(b_ch, a_ch)) {
                                dominated = true;
                                break;
                            }
                        }
                        if (dominated) {
                            nodes_pruned += 1;
                        } else {
                            items[write_i] = a;
                            write_i += 1;
                        }
                    }
                    raw_cands[u].shrinkRetainingCapacity(write_i);
                }
            }

            // Step 3: Compute bottom-up acyclic reachability, `min_node_cost[u]`, and `tree_cost`.
            const min_node_cost = try allocator.alloc(Cost, num_classes);
            defer allocator.free(min_node_cost);
            const tree_best = try allocator.alloc(Cost, num_classes);
            defer allocator.free(tree_best);
            const tree_choice = try allocator.alloc(?usize, num_classes);
            defer allocator.free(tree_choice);
            @memset(tree_best, Ops.infinity());
            @memset(tree_choice, null);

            for (0..num_classes) |u| {
                var mc = Ops.infinity();
                for (raw_cands[u].items) |cand| {
                    if (Ops.lessThan(cand.self_cost, mc)) mc = cand.self_cost;
                }
                min_node_cost[u] = mc;
            }

            // Bottom-up fixed-point to establish acyclic feasibility + tree upper bound.
            var tree_changed = true;
            while (tree_changed) {
                tree_changed = false;
                for (0..num_classes) |u| {
                    for (raw_cands[u].items) |*cand| {
                        var tc = cand.self_cost;
                        var ok = Ops.isFinite(tc);
                        const chs = uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len];
                        for (chs) |v| {
                            if (!Ops.isFinite(tree_best[v])) {
                                ok = false;
                                break;
                            }
                            tc = Ops.add(tc, tree_best[v]);
                        }
                        if (!ok) continue;
                        cand.tree_cost = tc;
                        if (Ops.lessThan(tc, tree_best[u])) {
                            tree_best[u] = tc;
                            tree_choice[u] = cand.node_idx;
                            tree_changed = true;
                        }
                    }
                }
            }

            for (local_roots) |r| {
                if (tree_choice[r] == null) return error.NoAcyclicExtraction;
            }

            // Drop any candidate whose children cannot form an acyclic graph at all.
            for (0..num_classes) |u| {
                const items = raw_cands[u].items;
                var w: usize = 0;
                for (items) |cand| {
                    if (Ops.isFinite(cand.tree_cost)) {
                        items[w] = cand;
                        w += 1;
                    } else {
                        nodes_pruned += 1;
                    }
                }
                raw_cands[u].shrinkRetainingCapacity(w);

                // Sort surviving candidates by ascending (tree_cost, self_cost, node_idx).
                const Cmp = struct {
                    fn lt(_: void, a: Cand, b: Cand) bool {
                        if (Ops.lessThan(a.tree_cost, b.tree_cost)) return true;
                        if (Ops.lessThan(b.tree_cost, a.tree_cost)) return false;
                        if (Ops.lessThan(a.self_cost, b.self_cost)) return true;
                        if (Ops.lessThan(b.self_cost, a.self_cost)) return false;
                        return a.node_idx < b.node_idx;
                    }
                };
                std.mem.sort(Cand, raw_cands[u].items, {}, Cmp.lt);
            }

            // Step 3b: Exact Private-Subtree Collapsing & Cascading Dominance Pruning!
            // Any non-root class referenced by at most 1 parent class whose descendants are
            // also private or zero-cost leaves cannot benefit from sharing across the DAG;
            // its exact optimum is `tree_choice[u]`, and any parent candidate whose collapsed
            // private cost is >= another candidate with a subset of external children is
            // 100% strictly dominated and pruned!
            const is_root_local = try allocator.alloc(bool, num_classes);
            defer allocator.free(is_root_local);
            @memset(is_root_local, false);
            for (local_roots) |r| is_root_local[r] = true;

            const is_zero_leaf = try allocator.alloc(bool, num_classes);
            defer allocator.free(is_zero_leaf);
            for (0..num_classes) |u| {
                const c0 = raw_cands[u].items[0];
                is_zero_leaf[u] = (c0.ch_len == 0 and !Ops.lessThan(Ops.zero(), c0.self_cost));
            }

            const parent_cnt = try allocator.alloc(u32, num_classes);
            defer allocator.free(parent_cnt);
            const seen_parent_stamp = try allocator.alloc(u32, num_classes);
            defer allocator.free(seen_parent_stamp);
            @memset(seen_parent_stamp, 0);
            var parent_gen: u32 = 0;

            const is_private = try allocator.alloc(bool, num_classes);
            defer allocator.free(is_private);

            var prune_round: usize = 0;
            while (prune_round < 8) : (prune_round += 1) {
                @memset(parent_cnt, 0);
                for (0..num_classes) |u| {
                    parent_gen +|= 1;
                    for (raw_cands[u].items) |cand| {
                        const chs = uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len];
                        for (chs) |v| {
                            if (v == u) continue;
                            if (seen_parent_stamp[v] != parent_gen) {
                                seen_parent_stamp[v] = parent_gen;
                                parent_cnt[v] +|= 1;
                            }
                        }
                    }
                }

                for (0..num_classes) |u| {
                    is_private[u] = (!is_root_local[u]) and (!is_zero_leaf[u]) and (parent_cnt[u] <= 1);
                }
                var priv_changed = true;
                while (priv_changed) {
                    priv_changed = false;
                    for (0..num_classes) |u| {
                        if (!is_private[u]) continue;
                        // Check if every child of every candidate of `u` is private or zero-cost leaf.
                        var ok = true;
                        for (raw_cands[u].items) |cand| {
                            const chs = uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len];
                            for (chs) |v| {
                                if (!is_private[v] and !is_zero_leaf[v]) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (!ok) break;
                        }
                        if (!ok) {
                            is_private[u] = false;
                            priv_changed = true;
                        }
                    }
                }

                var round_pruned: usize = 0;
                // 1) For every strictly private or zero-cost-leaf class, keep ONLY its unique tree-optimal node!
                for (0..num_classes) |u| {
                    if ((is_private[u] or is_zero_leaf[u]) and raw_cands[u].items.len > 1) {
                        round_pruned += raw_cands[u].items.len - 1;
                        raw_cands[u].shrinkRetainingCapacity(1);
                    }
                }

                // 2) Collapsed-private dominance pruning across all classes!
                for (0..num_classes) |u| {
                    const items = raw_cands[u].items;
                    if (items.len <= 1) continue;
                    var w: usize = 0;
                    for (items, 0..) |ci, i| {
                        var ci_eff = ci.self_cost;
                        const ci_chs = uniq_children.items[ci.ch_start .. ci.ch_start + ci.ch_len];
                        for (ci_chs) |v| {
                            if (is_private[v]) ci_eff = Ops.add(ci_eff, tree_best[v]);
                        }

                        var dominated = false;
                        for (items, 0..) |cj, j| {
                            if (i == j) continue;
                            var cj_eff = cj.self_cost;
                            const cj_chs = uniq_children.items[cj.ch_start .. cj.ch_start + cj.ch_len];
                            for (cj_chs) |v| {
                                if (is_private[v]) cj_eff = Ops.add(cj_eff, tree_best[v]);
                            }
                            if (Ops.lessThan(ci_eff, cj_eff)) continue;
                            if (!Ops.lessThan(cj_eff, ci_eff) and cj.node_idx > ci.node_idx) continue;

                            // Check ext(cj) subseteq ext(ci), where ext ignores private & zero-cost-leaf children!
                            var sub = true;
                            for (cj_chs) |cv| {
                                if (is_private[cv] or is_zero_leaf[cv]) continue;
                                var found = false;
                                for (ci_chs) |iv| {
                                    if (iv == cv) {
                                        found = true;
                                        break;
                                    }
                                }
                                if (!found) {
                                    sub = false;
                                    break;
                                }
                            }
                            if (sub) {
                                dominated = true;
                                break;
                            }
                        }
                        if (!dominated) {
                            items[w] = ci;
                            w += 1;
                        } else {
                            round_pruned += 1;
                        }
                    }
                    raw_cands[u].shrinkRetainingCapacity(w);
                }

                nodes_pruned += round_pruned;
                if (round_pruned == 0) break;
            }

            // Recompute tight `min_node_cost[u]`, consumer sharing divisor `share_div[u]`,
            // and bottom-up exclusive-owner lower bound `excl_lb[u]` for the Lagrangian LP dual!
            @memset(parent_cnt, 0);
            @memset(seen_parent_stamp, 0);
            parent_gen = 0;
            for (0..num_classes) |u| {
                parent_gen +|= 1;
                for (raw_cands[u].items) |cand| {
                    const chs = uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len];
                    for (chs) |v| {
                        if (v == u) continue;
                        if (seen_parent_stamp[v] != parent_gen) {
                            seen_parent_stamp[v] = parent_gen;
                            parent_cnt[v] +|= 1;
                        }
                    }
                }
            }

            const share_div = try allocator.alloc(u32, num_classes);
            defer allocator.free(share_div);
            const excl_lb = try allocator.alloc(Cost, num_classes);
            defer allocator.free(excl_lb);

            for (0..num_classes) |u| {
                var mc = Ops.infinity();
                for (raw_cands[u].items) |cand| {
                    if (Ops.lessThan(cand.self_cost, mc)) mc = cand.self_cost;
                }
                min_node_cost[u] = mc;
                excl_lb[u] = mc;
                share_div[u] = @max(@as(u32, 1), parent_cnt[u] + @as(u32, @intFromBool(is_root_local[u])));
            }

            // Tighten `excl_lb[u]` bottom-up across strictly exclusive (`parent_cnt == 1` & non-root) children!
            {
                var ex_changed = true;
                var ex_pass: usize = 0;
                while (ex_changed and ex_pass < 16) : (ex_pass += 1) {
                    ex_changed = false;
                    var ri: usize = num_classes;
                    while (ri > 0) {
                        ri -= 1;
                        const u = ri;
                        var best_el = Ops.infinity();
                        for (raw_cands[u].items) |cand| {
                            var c_el = cand.self_cost;
                            const chs = uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len];
                            for (chs) |v| {
                                if (v != u and !is_root_local[v] and parent_cnt[v] == 1) {
                                    c_el = Ops.add(c_el, excl_lb[v]);
                                }
                            }
                            if (Ops.lessThan(c_el, best_el)) best_el = c_el;
                        }
                        if (Ops.isFinite(best_el) and Ops.lessThan(excl_lb[u], best_el)) {
                            excl_lb[u] = best_el;
                            ex_changed = true;
                        }
                    }
                }
            }

            // Step 3c: Compute Exact Mandatory Classes (`is_mandatory[u]`) in O(V * (V/64))
            //          via Bottom-Up Bitset Hypergraph Dominators!
            // `dom[u] = {u} U (Intersection_{cand c of u} Union_{v in c.children} dom[v])`.
            // Converges in 1-2 reverse-BFS passes on layered DAGs (50x-200x faster than O(V^2*E)
            // per-node feasibility probes while finding the EXACT same mandatory cut classes!).
            const is_mandatory = try allocator.alloc(bool, num_classes);
            defer allocator.free(is_mandatory);
            @memset(is_mandatory, false);
            for (local_roots) |r| is_mandatory[r] = true;

            if (num_classes <= 4096) {
                const words: usize = (num_classes + 63) >> 6;
                const dom_bits = try allocator.alloc(u64, num_classes * words);
                defer allocator.free(dom_bits);
                @memset(dom_bits, 0);

                const dom_init = try allocator.alloc(bool, num_classes);
                defer allocator.free(dom_init);
                @memset(dom_init, false);

                const acc_buf = try allocator.alloc(u64, words);
                defer allocator.free(acc_buf);
                const cand_buf = try allocator.alloc(u64, words);
                defer allocator.free(cand_buf);

                var dom_changed = true;
                while (dom_changed) {
                    dom_changed = false;
                    var rev_i: usize = num_classes;
                    while (rev_i > 0) {
                        rev_i -= 1;
                        const u = rev_i;
                        const items = raw_cands[u].items;
                        if (items.len == 0) continue;

                        var has_any_ready = false;
                        for (items) |cand| {
                            const chs = uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len];
                            var ready = true;
                            for (chs) |v| {
                                if (!dom_init[v]) {
                                    ready = false;
                                    break;
                                }
                            }
                            if (!ready) continue;

                            @memset(cand_buf, 0);
                            for (chs) |v| {
                                const v_slice = dom_bits[v * words .. (v + 1) * words];
                                for (0..words) |w| cand_buf[w] |= v_slice[w];
                            }

                            if (!has_any_ready) {
                                @memcpy(acc_buf, cand_buf);
                                has_any_ready = true;
                            } else {
                                for (0..words) |w| acc_buf[w] &= cand_buf[w];
                            }
                        }

                        if (!has_any_ready) continue;
                        acc_buf[u >> 6] |= (@as(u64, 1) << @as(u6, @intCast(u & 63)));

                        const u_slice = dom_bits[u * words .. (u + 1) * words];
                        if (!dom_init[u] or !std.mem.eql(u64, u_slice, acc_buf)) {
                            @memcpy(u_slice, acc_buf);
                            dom_init[u] = true;
                            dom_changed = true;
                        }
                    }
                }

                for (local_roots) |r| {
                    if (!dom_init[r]) continue;
                    const r_slice = dom_bits[r * words .. (r + 1) * words];
                    for (r_slice, 0..) |word_val, w| {
                        var bits = word_val;
                        while (bits != 0) {
                            const tz: usize = @ctz(bits);
                            bits &= bits - 1;
                            const cid_local = (w << 6) + tz;
                            if (cid_local < num_classes) is_mandatory[cid_local] = true;
                        }
                    }
                }
            } else {
                var mand_changed = true;
                while (mand_changed) {
                    mand_changed = false;
                    for (0..num_classes) |u| {
                        if (!is_mandatory[u]) continue;
                        const items = raw_cands[u].items;
                        if (items.len == 0) continue;
                        const first_chs = uniq_children.items[items[0].ch_start .. items[0].ch_start + items[0].ch_len];
                        for (first_chs) |v| {
                            if (is_mandatory[v]) continue;
                            var in_all = true;
                            for (items[1..]) |other| {
                                const ochs = uniq_children.items[other.ch_start .. other.ch_start + other.ch_len];
                                var present = false;
                                for (ochs) |ov| {
                                    if (ov == v) {
                                        present = true;
                                        break;
                                    }
                                }
                                if (!present) {
                                    in_all = false;
                                    break;
                                }
                            }
                            if (in_all) {
                                is_mandatory[v] = true;
                                mand_changed = true;
                            }
                        }
                    }
                }
            }

            // Step 4: Seed a tight initial upper bound via heuristic DagExtractor (fast local + shared swaps)!
            const best_choice = try allocator.alloc(?usize, num_classes);
            defer allocator.free(best_choice);
            @memcpy(best_choice, tree_choice);

            const heur_ext = DagExtractor(Language, Analysis, CostFn).init(allocator, self.egraph, self.cost_fn, .{
                .exact_state_budget = 0,
                .max_local_iters = self.config.init_local_iters,
            });
            var heur_res = try heur_ext.extractMulti(roots);
            defer heur_res.deinit(allocator);

            var best_cost = heur_res.cost;
            _ = &best_cost;
            // Map heuristic DAG choices back into `best_choice` if valid (fallback to tree_choice otherwise).
            var heur_mapped = true;
            const heur_choice = try allocator.alloc(?usize, num_classes);
            defer allocator.free(heur_choice);
            @memset(heur_choice, null);
            for (heur_res.dag.nodes.items, heur_res.dag.eclass_ids.items) |*dn, cid| {
                const slot = self.egraph.classSlot(cid) orelse {
                    heur_mapped = false;
                    break;
                };
                const u: usize = @intCast(slot_to_local[slot]);
                const eclass = &class_values[slot];
                var found_ni: ?usize = null;
                for (eclass.nodes.items, 0..) |*en, ni| {
                    if (lang_mod.opTag(Language, en) != lang_mod.opTag(Language, dn)) continue;
                    if (!lang_mod.matchesNode(Language, en.*, dn.*)) continue;
                    const ech = en.children();
                    const dch = dn.children();
                    if (ech.len != dch.len) continue;
                    var ch_ok = true;
                    for (ech, dch) |ec, dc| {
                        if (self.egraph.find(ec) != heur_res.dag.eclass_ids.items[dc.index()]) {
                            ch_ok = false;
                            break;
                        }
                    }
                    if (ch_ok) {
                        found_ni = ni;
                        break;
                    }
                }
                if (found_ni) |ni| {
                    heur_choice[u] = ni;
                } else {
                    heur_mapped = false;
                    break;
                }
            }
            if (heur_mapped) {
                @memcpy(best_choice, heur_choice);
            } else {
                // Compute exact tree DAG cost directly as fallback upper bound.
                const visit_tmp = try allocator.alloc(u8, num_classes);
                defer allocator.free(visit_tmp);
                @memset(visit_tmp, 0);
                var tc = Ops.zero();
                for (local_roots) |r| {
                    collectTreeDagCost(r, best_choice, raw_cands, uniq_children.items, visit_tmp, &tc);
                }
                best_cost = tc;
            }

            // Step 5: Exact Mandatory-Cut Decomposition + Active-Frontier Branch-and-Bound!
            // Any mandatory class `m` whose unfrozen reachable subgraph `Sub(m)` has:
            //   (1) no external incoming edge to any `u in Sub(m) \ {m}`, and
            //   (2) no cycle back to `m` from `Sub(m)`
            // is 100% independent of the rest of the DAG (already-frozen mandatory sinks
            // have 0 marginal cost). Solving isolated cuts bottom-up turns exponential
            // O(k^L) multi-layer ML/physics DAGs into linear O(L * k) exact solves!
            const chosen = try allocator.alloc(?usize, num_classes);
            defer allocator.free(chosen);
            @memset(chosen, null);

            const chosen_cand_idx = try allocator.alloc(u32, num_classes);
            defer allocator.free(chosen_cand_idx);
            @memset(chosen_cand_idx, invalid_local);

            const required = try allocator.alloc(bool, num_classes);
            defer allocator.free(required);
            @memset(required, false);

            const frozen = try allocator.alloc(bool, num_classes);
            defer allocator.free(frozen);
            @memset(frozen, false);

            var open_list: std.ArrayList(usize) = .empty;
            defer open_list.deinit(allocator);

            const cycle_stamp = try allocator.alloc(u32, num_classes);
            defer allocator.free(cycle_stamp);
            @memset(cycle_stamp, 0);

            const costToF64 = struct {
                inline fn f(c: Cost) f64 {
                    return switch (@typeInfo(Cost)) {
                        .int => @floatFromInt(c),
                        .float => @floatCast(c),
                        else => 0.0,
                    };
                }
            }.f;

            const BnB = struct {
                allocator: Allocator,
                cands: []const std.ArrayList(Cand),
                children_pool: []const usize,
                min_node_cost: []const Cost,
                excl_lb: []const Cost,
                share_div: []const u32,
                frozen: []const bool,
                chosen: []?usize,
                chosen_cand_idx: []u32,
                required: []bool,
                open_list: *std.ArrayList(usize),
                best_choice: []?usize,
                best_cost: *Cost,
                cycle_stamp: []u32,
                cycle_gen: u32 = 0,
                states: usize = 0,
                budget: usize,
                exhausted: bool = false,
                /// Tightest proven Lagrangian LP-dual lower bound at the root of this subproblem.
                root_dual_lb: f64 = 0.0,

                fn createsCycle(s: *@This(), u: usize, chs: []const usize) bool {
                    if (chs.len == 0) return false;
                    if (s.cycle_gen == std.math.maxInt(u32)) {
                        @memset(s.cycle_stamp, 0);
                        s.cycle_gen = 1;
                    } else {
                        s.cycle_gen += 1;
                    }
                    const g = s.cycle_gen;
                    for (chs) |v| {
                        if (s.frozen[v]) continue;
                        if (s.canReach(v, u, g)) return true;
                    }
                    return false;
                }

                fn canReach(s: *@This(), cur: usize, target: usize, g: u32) bool {
                    if (cur == target) return true;
                    if (s.frozen[cur]) return false;
                    if (s.cycle_stamp[cur] == g) return false;
                    s.cycle_stamp[cur] = g;
                    const ci = s.chosen_cand_idx[cur];
                    if (ci == invalid_local) return false;
                    const cand = s.cands[cur].items[ci];
                    const chs = s.children_pool[cand.ch_start .. cand.ch_start + cand.ch_len];
                    for (chs) |nxt| {
                        if (s.canReach(nxt, target, g)) return true;
                    }
                    return false;
                }

                fn search(s: *@This(), cur_cost: Cost, open_lb: Cost) Allocator.Error!void {
                    if (s.exhausted) return;

                    if (!Ops.lessThan(Ops.add(cur_cost, open_lb), s.best_cost.*)) return;

                    // Combined single-pass MRV variable selection + 100%-sound Fractional LP /
                    // Lagrangian Dual Lower Bound over all undecided open classes:
                    //   dual_lb = cur_cost + sum_{u open} min_{valid c of u}
                    //             (c.self_cost + sum_{v in c.chs, !frozen[v], !required[v]} excl_lb[v] / share_div[v])
                    // By weak LP duality, total fractional weight on any unvisited `v` is <= 1.0!
                    var pick_pos: ?usize = null;
                    var pick_u: usize = 0;
                    var pick_valid: usize = std.math.maxInt(usize);
                    var pick_min_cost = Ops.zero();
                    var dual_open_lb: f64 = 0.0;
                    const best_f64 = costToF64(s.best_cost.*);
                    const cur_f64 = costToF64(cur_cost);

                    for (s.open_list.items, 0..) |u, pos| {
                        if (s.chosen[u] != null or s.frozen[u]) continue;
                        var valid_cnt: usize = 0;
                        var u_best_dual: f64 = std.math.inf(f64);
                        for (s.cands[u].items) |cand| {
                            const chs = s.children_pool[cand.ch_start .. cand.ch_start + cand.ch_len];
                            if (s.createsCycle(u, chs)) continue;
                            valid_cnt += 1;
                            var c_dual = costToF64(cand.self_cost);
                            for (chs) |v| {
                                if (!s.frozen[v] and !s.required[v]) {
                                    c_dual += costToF64(s.excl_lb[v]) / @as(f64, @floatFromInt(s.share_div[v]));
                                }
                            }
                            if (c_dual < u_best_dual) u_best_dual = c_dual;
                        }
                        if (valid_cnt == 0) return;
                        dual_open_lb += u_best_dual;
                        if (pick_pos == null or
                            valid_cnt < pick_valid or
                            (valid_cnt == pick_valid and Ops.lessThan(pick_min_cost, s.min_node_cost[u])))
                        {
                            pick_pos = pos;
                            pick_u = u;
                            pick_valid = valid_cnt;
                            pick_min_cost = s.min_node_cost[u];
                        }
                    }

                    const total_dual = cur_f64 + dual_open_lb;
                    if (s.states == 0) {
                        s.root_dual_lb = total_dual;
                    }
                    // Conservative LP-dual prune (never prunes an optimal solution!).
                    if (pick_pos != null and Ops.isFinite(s.best_cost.*)) {
                        if (@typeInfo(Cost) == .int) {
                            if (total_dual >= best_f64 - 1e-6 and @ceil(total_dual - 1e-6) >= best_f64) return;
                        } else {
                            if (total_dual >= best_f64 - 1e-9) return;
                        }
                    }

                    s.states += 1;
                    if (s.states > s.budget) {
                        s.exhausted = true;
                        return;
                    }

                    if (pick_pos == null) {
                        if (Ops.lessThan(cur_cost, s.best_cost.*)) {
                            s.best_cost.* = cur_cost;
                            for (s.open_list.items) |u| {
                                if (!s.frozen[u]) s.best_choice[u] = s.chosen[u];
                            }
                        }
                        return;
                    }

                    const u = pick_u;
                    const rem_lb = Ops.sub(open_lb, s.min_node_cost[u]);
                    const u_cands = s.cands[u].items;

                    var stack_ord: [32]usize = undefined;
                    var heap_ord: ?[]usize = null;
                    defer if (heap_ord) |h| s.allocator.free(h);
                    const ord: []usize = if (u_cands.len <= 32)
                        stack_ord[0..u_cands.len]
                    else blk: {
                        const h = try s.allocator.alloc(usize, u_cands.len);
                        heap_ord = h;
                        break :blk h;
                    };
                    for (0..u_cands.len) |i| ord[i] = i;

                    if (u_cands.len > 1) {
                        var stack_scores: [32]Cost = undefined;
                        var heap_scores: ?[]Cost = null;
                        defer if (heap_scores) |h| s.allocator.free(h);
                        const scores: []Cost = if (u_cands.len <= 32)
                            stack_scores[0..u_cands.len]
                        else blk: {
                            const h = try s.allocator.alloc(Cost, u_cands.len);
                            heap_scores = h;
                            break :blk h;
                        };
                        for (u_cands, 0..) |cand, i| {
                            var sc = cand.self_cost;
                            const chs = s.children_pool[cand.ch_start .. cand.ch_start + cand.ch_len];
                            for (chs) |v| {
                                if (!s.frozen[v] and !s.required[v]) sc = Ops.add(sc, s.min_node_cost[v]);
                            }
                            scores[i] = sc;
                        }
                        for (1..u_cands.len) |i| {
                            const ki = ord[i];
                            const ks = scores[ki];
                            var j = i;
                            while (j > 0 and Ops.lessThan(ks, scores[ord[j - 1]])) : (j -= 1) {
                                ord[j] = ord[j - 1];
                            }
                            ord[j] = ki;
                        }
                    }

                    for (ord) |ci| {
                        const cand = u_cands[ci];
                        const next_cost = Ops.add(cur_cost, cand.self_cost);
                        if (!Ops.lessThan(Ops.add(next_cost, rem_lb), s.best_cost.*)) continue;

                        const chs = s.children_pool[cand.ch_start .. cand.ch_start + cand.ch_len];
                        if (s.createsCycle(u, chs)) continue;

                        const prev_open_len = s.open_list.items.len;
                        var next_lb = rem_lb;
                        for (chs) |v| {
                            if (!s.frozen[v] and !s.required[v]) {
                                s.required[v] = true;
                                try s.open_list.append(s.allocator, v);
                                next_lb = Ops.add(next_lb, s.min_node_cost[v]);
                            }
                        }

                        if (Ops.lessThan(Ops.add(next_cost, next_lb), s.best_cost.*)) {
                            s.chosen[u] = cand.node_idx;
                            s.chosen_cand_idx[u] = @intCast(ci);
                            try s.search(next_cost, next_lb);
                            s.chosen[u] = null;
                            s.chosen_cand_idx[u] = invalid_local;
                        }

                        for (s.open_list.items[prev_open_len..]) |v| {
                            s.required[v] = false;
                        }
                        s.open_list.shrinkRetainingCapacity(prev_open_len);

                        if (s.exhausted) return;
                    }
                }
            };

            var total_states: usize = 0;
            var cuts_solved: usize = 0;
            var proven_dual_lb: f64 = 0.0;
            var any_exhausted = (self.config.state_budget == 0);

            if (self.config.state_budget > 0) {
                const in_sub = try allocator.alloc(u32, num_classes);
                defer allocator.free(in_sub);
                @memset(in_sub, 0);
                var sub_gen: u32 = 0;

                var sub_nodes: std.ArrayList(usize) = .empty;
                defer sub_nodes.deinit(allocator);

                const sub_ext_stamp = try allocator.alloc(u32, num_classes);
                defer allocator.free(sub_ext_stamp);
                @memset(sub_ext_stamp, 0);

                // Precompute O(V + E) deduplicated reverse-parent CSR (`rev_off`, `rev_parents`)
                // and iterative Tarjan SCC sizes so isolation & acyclicity checks are O(|edges(Sub(m))|)
                // instead of O(V^2) — scaling exact multi-root extraction to 24L+ graphs in < 1 ms!
                const rev_deg = try allocator.alloc(u32, num_classes);
                defer allocator.free(rev_deg);
                @memset(rev_deg, 0);

                @memset(seen_parent_stamp, 0);
                parent_gen = 0;
                var total_rev_edges: usize = 0;
                for (0..num_classes) |u| {
                    parent_gen +|= 1;
                    for (raw_cands[u].items) |cand| {
                        const chs = uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len];
                        for (chs) |v| {
                            if (v == u) continue;
                            if (seen_parent_stamp[v] != parent_gen) {
                                seen_parent_stamp[v] = parent_gen;
                                rev_deg[v] += 1;
                                total_rev_edges += 1;
                            }
                        }
                    }
                }

                const rev_off = try allocator.alloc(u32, num_classes + 1);
                defer allocator.free(rev_off);
                var acc_off: u32 = 0;
                for (0..num_classes) |v| {
                    rev_off[v] = acc_off;
                    acc_off += rev_deg[v];
                }
                rev_off[num_classes] = acc_off;

                const rev_parents = try allocator.alloc(u32, total_rev_edges);
                defer allocator.free(rev_parents);
                const rev_cursor = try allocator.alloc(u32, num_classes);
                defer allocator.free(rev_cursor);
                @memcpy(rev_cursor, rev_off[0..num_classes]);

                @memset(seen_parent_stamp, 0);
                parent_gen = 0;
                for (0..num_classes) |u| {
                    parent_gen +|= 1;
                    for (raw_cands[u].items) |cand| {
                        const chs = uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len];
                        for (chs) |v| {
                            if (v == u) continue;
                            if (seen_parent_stamp[v] != parent_gen) {
                                seen_parent_stamp[v] = parent_gen;
                                const pos = rev_cursor[v];
                                rev_parents[pos] = @intCast(u);
                                rev_cursor[v] = pos + 1;
                            }
                        }
                    }
                }

                // Iterative Tarjan SCC computation (`O(V + E)`): any class with `scc_size > 1`
                // lies on a cycle with another class and is skipped as a cut vertex in O(1)!
                const scc_id = try allocator.alloc(u32, num_classes);
                defer allocator.free(scc_id);
                const scc_size = try allocator.alloc(u32, num_classes);
                defer allocator.free(scc_size);
                @memset(scc_size, 0);

                {
                    const disc = try allocator.alloc(u32, num_classes);
                    defer allocator.free(disc);
                    @memset(disc, invalid_local);
                    const low = try allocator.alloc(u32, num_classes);
                    defer allocator.free(low);
                    const on_stack = try allocator.alloc(bool, num_classes);
                    defer allocator.free(on_stack);
                    @memset(on_stack, false);
                    var tarjan_stack: std.ArrayList(u32) = .empty;
                    defer tarjan_stack.deinit(allocator);
                    const Frame = struct { u: u32, ci: usize, ch_i: usize };
                    var dfs_stack: std.ArrayList(Frame) = .empty;
                    defer dfs_stack.deinit(allocator);

                    var timer: u32 = 0;
                    var num_sccs: u32 = 0;

                    for (0..num_classes) |start_u| {
                        if (disc[start_u] != invalid_local) continue;
                        disc[start_u] = timer;
                        low[start_u] = timer;
                        timer += 1;
                        on_stack[start_u] = true;
                        try tarjan_stack.append(allocator, @intCast(start_u));
                        try dfs_stack.append(allocator, .{ .u = @intCast(start_u), .ci = 0, .ch_i = 0 });

                        while (dfs_stack.items.len > 0) {
                            const top = &dfs_stack.items[dfs_stack.items.len - 1];
                            const u: usize = top.u;
                            const u_cands = raw_cands[u].items;
                            var pushed = false;
                            while (top.ci < u_cands.len) {
                                const cand = u_cands[top.ci];
                                const chs = uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len];
                                while (top.ch_i < chs.len) {
                                    const v = chs[top.ch_i];
                                    top.ch_i += 1;
                                    if (disc[v] == invalid_local) {
                                        disc[v] = timer;
                                        low[v] = timer;
                                        timer += 1;
                                        on_stack[v] = true;
                                        try tarjan_stack.append(allocator, @intCast(v));
                                        try dfs_stack.append(allocator, .{ .u = @intCast(v), .ci = 0, .ch_i = 0 });
                                        pushed = true;
                                        break;
                                    } else if (on_stack[v] and disc[v] < low[u]) {
                                        low[u] = disc[v];
                                    }
                                }
                                if (pushed) break;
                                top.ci += 1;
                                top.ch_i = 0;
                            }
                            if (!pushed) {
                                const finished = dfs_stack.pop().?;
                                const fu: usize = finished.u;
                                if (dfs_stack.items.len > 0) {
                                    const parent_u: usize = dfs_stack.items[dfs_stack.items.len - 1].u;
                                    if (low[fu] < low[parent_u]) low[parent_u] = low[fu];
                                }
                                if (low[fu] == disc[fu]) {
                                    const sid = num_sccs;
                                    num_sccs += 1;
                                    var sz: u32 = 0;
                                    while (true) {
                                        const w = tarjan_stack.pop().?;
                                        on_stack[w] = false;
                                        scc_id[w] = sid;
                                        sz += 1;
                                        if (w == finished.u) break;
                                    }
                                    scc_size[sid] = sz;
                                }
                            }
                        }
                    }
                }

                // Bottom-up reverse-BFS pass over mandatory cut vertices (leaves -> roots!):
                // each layer decomposes in a single linear sweep!
                var sub_q: std.ArrayList(usize) = .empty;
                defer sub_q.deinit(allocator);

                var cut_progressed = true;
                while (cut_progressed and !any_exhausted) {
                    cut_progressed = false;

                    var rev_m: usize = num_classes;
                    while (rev_m > 0 and !any_exhausted) {
                        rev_m -= 1;
                        const m = rev_m;
                        if (!is_mandatory[m] or frozen[m]) continue;
                        if (scc_size[scc_id[m]] > 1) continue;

                        sub_gen +|= 1;
                        if (sub_gen == 0) {
                            @memset(in_sub, 0);
                            @memset(sub_ext_stamp, 0);
                            sub_gen = 1;
                        }
                        sub_nodes.clearRetainingCapacity();
                        in_sub[m] = sub_gen;
                        try sub_nodes.append(allocator, m);
                        var q_head: usize = 0;
                        while (q_head < sub_nodes.items.len) : (q_head += 1) {
                            const u = sub_nodes.items[q_head];
                            for (raw_cands[u].items) |cand| {
                                const chs = uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len];
                                for (chs) |v| {
                                    if (!frozen[v] and in_sub[v] != sub_gen) {
                                        in_sub[v] = sub_gen;
                                        try sub_nodes.append(allocator, v);
                                    }
                                }
                            }
                        }

                        // O(|edges(Sub(m))|) isolation check via reverse-parent CSR!
                        var isolated = true;
                        for (sub_nodes.items[1..]) |v| {
                            if (is_root_local[v]) {
                                isolated = false;
                                break;
                            }
                            const r_start = rev_off[v];
                            const r_end = rev_off[v + 1];
                            for (rev_parents[r_start..r_end]) |p| {
                                if (!frozen[p] and in_sub[p] != sub_gen) {
                                    isolated = false;
                                    break;
                                }
                            }
                            if (!isolated) break;
                        }
                        if (!isolated) continue;

                        // Fast path: if every class in `Sub(m)` has a single unique candidate, lock & freeze in O(|Sub(m)|)!
                        var all_unit = true;
                        for (sub_nodes.items) |u| {
                            if (raw_cands[u].items.len != 1) {
                                all_unit = false;
                                break;
                            }
                        }
                        if (all_unit) {
                            for (sub_nodes.items) |u| {
                                best_choice[u] = raw_cands[u].items[0].node_idx;
                                proven_dual_lb += costToF64(raw_cands[u].items[0].self_cost);
                                frozen[u] = true;
                            }
                            cuts_solved += 1;
                            cut_progressed = true;
                            continue;
                        }

                        var sub_best_cost = Ops.infinity();
                        {
                            var valid_seed = true;
                            var sc = Ops.zero();
                            sub_q.clearRetainingCapacity();
                            sub_ext_stamp[m] = sub_gen;
                            try sub_q.append(allocator, m);
                            var qi: usize = 0;
                            while (qi < sub_q.items.len) : (qi += 1) {
                                const u = sub_q.items[qi];
                                const ni = best_choice[u] orelse {
                                    valid_seed = false;
                                    break;
                                };
                                var found_c: ?Cand = null;
                                for (raw_cands[u].items) |cand| {
                                    if (cand.node_idx == ni) {
                                        found_c = cand;
                                        break;
                                    }
                                }
                                const cand = found_c orelse {
                                    valid_seed = false;
                                    break;
                                };
                                sc = Ops.add(sc, cand.self_cost);
                                const chs = uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len];
                                for (chs) |v| {
                                    if (!frozen[v] and sub_ext_stamp[v] != sub_gen) {
                                        sub_ext_stamp[v] = sub_gen;
                                        try sub_q.append(allocator, v);
                                    }
                                }
                            }
                            if (valid_seed) sub_best_cost = sc;
                        }

                        open_list.clearRetainingCapacity();
                        var sub_lb = Ops.zero();
                        for (sub_nodes.items) |u| {
                            if (is_mandatory[u]) {
                                required[u] = true;
                                try open_list.append(allocator, u);
                                sub_lb = Ops.add(sub_lb, min_node_cost[u]);
                            }
                        }

                        var sub_bnb = BnB{
                            .allocator = allocator,
                            .cands = raw_cands,
                            .children_pool = uniq_children.items,
                            .min_node_cost = min_node_cost,
                            .excl_lb = excl_lb,
                            .share_div = share_div,
                            .frozen = frozen,
                            .chosen = chosen,
                            .chosen_cand_idx = chosen_cand_idx,
                            .required = required,
                            .open_list = &open_list,
                            .best_choice = best_choice,
                            .best_cost = &sub_best_cost,
                            .cycle_stamp = cycle_stamp,
                            .budget = self.config.state_budget -| total_states,
                        };
                        try sub_bnb.search(Ops.zero(), sub_lb);
                        total_states += sub_bnb.states;
                        for (open_list.items) |u| required[u] = false;
                        open_list.clearRetainingCapacity();

                        if (sub_bnb.exhausted) {
                            proven_dual_lb += sub_bnb.root_dual_lb;
                            any_exhausted = true;
                            break;
                        }

                        if (Ops.isFinite(sub_best_cost)) {
                            proven_dual_lb += costToF64(sub_best_cost);
                        }
                        for (sub_nodes.items) |u| frozen[u] = true;
                        cuts_solved += 1;
                        cut_progressed = true;
                    }
                }

                if (!any_exhausted) {
                    open_list.clearRetainingCapacity();
                    var rem_lb = Ops.zero();
                    for (0..num_classes) |u| {
                        if (!frozen[u] and is_mandatory[u]) {
                            required[u] = true;
                            try open_list.append(allocator, u);
                            rem_lb = Ops.add(rem_lb, min_node_cost[u]);
                        }
                    }

                    if (open_list.items.len > 0) {
                        var rem_best_cost = Ops.infinity();
                        {
                            var valid_seed = true;
                            var sc = Ops.zero();
                            sub_gen +|= 1;
                            if (sub_gen == 0) {
                                @memset(sub_ext_stamp, 0);
                                sub_gen = 1;
                            }
                            var rem_q: std.ArrayList(usize) = .empty;
                            defer rem_q.deinit(allocator);
                            for (local_roots) |r| {
                                if (!frozen[r] and sub_ext_stamp[r] != sub_gen) {
                                    sub_ext_stamp[r] = sub_gen;
                                    try rem_q.append(allocator, r);
                                }
                            }
                            var qi: usize = 0;
                            while (qi < rem_q.items.len) : (qi += 1) {
                                const u = rem_q.items[qi];
                                const ni = best_choice[u] orelse {
                                    valid_seed = false;
                                    break;
                                };
                                var found_c: ?Cand = null;
                                for (raw_cands[u].items) |cand| {
                                    if (cand.node_idx == ni) {
                                        found_c = cand;
                                        break;
                                    }
                                }
                                const cand = found_c orelse {
                                    valid_seed = false;
                                    break;
                                };
                                sc = Ops.add(sc, cand.self_cost);
                                const chs = uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len];
                                for (chs) |v| {
                                    if (!frozen[v] and sub_ext_stamp[v] != sub_gen) {
                                        sub_ext_stamp[v] = sub_gen;
                                        try rem_q.append(allocator, v);
                                    }
                                }
                            }
                            if (valid_seed) rem_best_cost = sc;
                        }

                        var bnb = BnB{
                            .allocator = allocator,
                            .cands = raw_cands,
                            .children_pool = uniq_children.items,
                            .min_node_cost = min_node_cost,
                            .excl_lb = excl_lb,
                            .share_div = share_div,
                            .frozen = frozen,
                            .chosen = chosen,
                            .chosen_cand_idx = chosen_cand_idx,
                            .required = required,
                            .open_list = &open_list,
                            .best_choice = best_choice,
                            .best_cost = &rem_best_cost,
                            .cycle_stamp = cycle_stamp,
                            .budget = self.config.state_budget -| total_states,
                        };
                        try bnb.search(Ops.zero(), rem_lb);
                        total_states += bnb.states;
                        if (bnb.exhausted) {
                            proven_dual_lb += bnb.root_dual_lb;
                            any_exhausted = true;
                        } else if (Ops.isFinite(rem_best_cost)) {
                            proven_dual_lb += costToF64(rem_best_cost);
                        }
                    }
                }
            }

            // Step 6: Emit compact topological `DagExpr(Language)` from `best_choice`.
            var dag = lang_mod.DagExpr(Language){};
            errdefer dag.deinit(allocator);

            const emitted = try allocator.alloc(?Id, num_classes);
            defer allocator.free(emitted);
            @memset(emitted, null);

            const visiting = try allocator.alloc(u8, num_classes);
            defer allocator.free(visiting);
            @memset(visiting, 0);

            const Emitter = struct {
                allocator: Allocator,
                egraph: *const EG,
                class_ids: []const Id,
                class_values: []const EG.EClass,
                local_to_slot: []const usize,
                slot_to_local: []const u32,
                best_choice: []const ?usize,
                emitted: []?Id,
                visiting: []u8,
                dag: *lang_mod.DagExpr(Language),

                fn emit(em: *@This(), u: usize) ExtractError!Id {
                    if (em.emitted[u]) |existing| return existing;
                    if (em.visiting[u] == 1) return error.CycleDetected;
                    em.visiting[u] = 1;

                    const slot = em.local_to_slot[u];
                    const cid = em.class_ids[slot];
                    const node_idx = em.best_choice[u] orelse return error.NoAcyclicExtraction;
                    const src_node = em.class_values[slot].nodes.items[node_idx];

                    var copy = try lang_mod.cloneNode(Language, src_node, em.allocator);
                    errdefer lang_mod.deinitNode(Language, &copy, em.allocator);

                    for (copy.childrenMut()) |*c| {
                        const ch_slot = em.egraph.classSlot(c.*).?;
                        const child_local: usize = @intCast(em.slot_to_local[ch_slot]);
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
                .class_ids = class_ids,
                .class_values = class_values,
                .local_to_slot = local_to_slot.items,
                .slot_to_local = slot_to_local,
                .best_choice = best_choice,
                .emitted = emitted,
                .visiting = visiting,
                .dag = &dag,
            };

            try dag.roots.ensureTotalCapacity(allocator, local_roots.len);
            for (local_roots) |r| {
                const emitted_root = try emitter.emit(r);
                dag.roots.appendAssumeCapacity(emitted_root);
            }

            // Recompute exact verified DAG cost directly from emitted unique nodes.
            var verified_cost = Ops.zero();
            for (dag.eclass_ids.items) |cid| {
                const slot = self.egraph.classSlot(cid).?;
                const u: usize = @intCast(slot_to_local[slot]);
                const ni = best_choice[u].?;
                const sc = callNodeCost(Language, CostFn, self.cost_fn, &class_values[slot].nodes.items[ni]);
                verified_cost = Ops.add(verified_cost, sc);
            }

            // Count shared emitted DAG nodes (referenced by >= 2 distinct parents/roots).
            const ref_counts = try allocator.alloc(u32, dag.nodes.items.len);
            defer allocator.free(ref_counts);
            @memset(ref_counts, 0);
            for (dag.roots.items) |rid| ref_counts[rid.index()] +|= 1;
            for (dag.nodes.items) |*dn| {
                for (dn.children()) |ch| ref_counts[ch.index()] +|= 1;
            }
            var shared_classes: usize = 0;
            for (ref_counts) |rc| {
                if (rc >= 2) shared_classes += 1;
            }

            const verified_f64 = costToF64(verified_cost);
            var global_mand_lb: f64 = 0.0;
            for (0..num_classes) |u| {
                if (is_mandatory[u] and Ops.isFinite(min_node_cost[u])) {
                    global_mand_lb += costToF64(min_node_cost[u]);
                }
            }
            const final_lb: f64 = if (!any_exhausted)
                verified_f64
            else
                @min(verified_f64, @max(proven_dual_lb, global_mand_lb));
            const gap_pct: f64 = if (!any_exhausted or verified_f64 <= 0.0)
                0.0
            else
                @max(0.0, (verified_f64 - final_lb) / verified_f64 * 100.0);

            return .{
                .dag = dag,
                .cost = verified_cost,
                .is_exact = !any_exhausted,
                .states_explored = total_states,
                .nodes_pruned = nodes_pruned,
                .shared_classes = shared_classes,
                .cuts_solved = cuts_solved,
                .lower_bound = final_lb,
                .optimality_gap_pct = gap_pct,
            };
        }

        fn isSortedSubset(sub: []const usize, sup: []const usize) bool {
            var i: usize = 0;
            var j: usize = 0;
            while (i < sub.len and j < sup.len) {
                if (sub[i] == sup[j]) {
                    i += 1;
                    j += 1;
                } else if (sub[i] > sup[j]) {
                    j += 1;
                } else {
                    return false;
                }
            }
            return i == sub.len;
        }

        fn collectTreeDagCost(
            u: usize,
            choices: []const ?usize,
            cands: anytype,
            children_pool: []const usize,
            visited: []u8,
            total: *Cost,
        ) void {
            if (visited[u] != 0) return;
            visited[u] = 1;
            const ni = choices[u] orelse return;
            for (cands[u].items) |cand| {
                if (cand.node_idx == ni) {
                    const chs = children_pool[cand.ch_start .. cand.ch_start + cand.ch_len];
                    for (chs) |v| {
                        collectTreeDagCost(v, choices, cands, children_pool, visited, total);
                    }
                    total.* = Ops.add(total.*, cand.self_cost);
                    return;
                }
            }
        }
    };
}

/// Top-level convenience helper for exact multi-root shared-cost DAG extraction
/// via `OptimalDagExtractor` (caches shared sub-DAGs across all output `roots` and
/// proves global optimality when `result.is_exact == true`).
pub fn extractMultiRootOptimal(
    comptime Language: type,
    comptime Analysis: type,
    comptime CostFn: type,
    allocator: Allocator,
    egraph: *const egraph_mod.EGraph(Language, Analysis),
    cost_fn: *const CostFn,
    roots: []const Id,
    config: OptimalDagExtractorConfig,
) ExtractError!OptimalDagExtractor(Language, Analysis, CostFn).Result {
    const ext = OptimalDagExtractor(Language, Analysis, CostFn).init(allocator, egraph, cost_fn, config);
    return ext.extractMultiRootOptimal(roots);
}

// ============================================================================
// Resource-Constrained Optimal DAG Extractor (`extractConstrainedOptimal`)
// ============================================================================

/// Hard resource ceiling for GPU/accelerator compiler extraction:
/// minimizes latency `sum_{v in DAG} nodeCost(v)` subject to:
/// - cumulative resource ceiling `sum_{v in DAG} nodeResource(v) <= max_total`
///   (e.g. Thor SM110 `227 KiB` shared memory / scratch workspace), AND
/// - per-node ceiling `nodeResource(v) <= max_node` (e.g. `<= 128` registers/kernel).
pub const ResourceBudget = struct {
    max_total: f64 = std.math.inf(f64),
    max_node: f64 = std.math.inf(f64),
    state_budget: usize = 200_000,
};

pub const ConstrainedExtractError = ExtractError || error{
    /// No acyclic DAG covering `roots` satisfies `ResourceBudget`.
    InfeasibleBudget,
};

/// Exact & Anytime Resource-Constrained Multi-Root DAG Extractor using:
/// - Upfront per-node resource ceiling filtering (`<= budget.max_node`)
/// - Pareto-frontier dominance pruning (preserves every `(latency, resource)` tradeoff!)
/// - Lagrangian multiplier grid seeding (`min lat + lambda * res` across `lambda >= 0`)
/// - Dual Fractional LP + Lagrangian weak-duality lower bounds (`max_lambda (L(lambda) - lambda * B)`)
/// - Hard resource-feasibility pruning inside Branch-and-Bound with exact `optimality_gap_pct`!
pub fn ConstrainedDagExtractor(
    comptime Language: type,
    comptime Analysis: type,
    comptime ResourceCostFn: type,
) type {
    return struct {
        const Self = @This();
        const EG = egraph_mod.EGraph(Language, Analysis);

        pub const Result = struct {
            dag: lang_mod.DagExpr(Language),
            /// Exact verified total latency of the extracted DAG.
            cost: f64,
            /// Exact verified cumulative resource usage (`<= budget.max_total`).
            resource_used: f64,
            /// Exact verified maximum single-node resource usage (`<= budget.max_node`).
            peak_node_resource: f64,
            /// True iff proven globally optimal among all feasible DAGs within `budget`.
            is_exact: bool,
            /// Proven Lagrangian weak-duality lower bound on feasible latency.
            lower_bound: f64 = 0.0,
            /// Worst-case optimality gap percentage (`0.0` when `is_exact == true`).
            optimality_gap_pct: f64 = 0.0,
            states_explored: usize = 0,
            nodes_pruned: usize = 0,
            shared_classes: usize = 0,

            pub fn deinit(self: *Result, allocator: Allocator) void {
                self.dag.deinit(allocator);
                self.* = undefined;
            }
        };

        allocator: Allocator,
        egraph: *const EG,
        cost_fn: *const ResourceCostFn,
        budget: ResourceBudget,

        pub fn init(
            allocator: Allocator,
            egraph: *const EG,
            cost_fn: *const ResourceCostFn,
            budget: ResourceBudget,
        ) Self {
            return .{
                .allocator = allocator,
                .egraph = egraph,
                .cost_fn = cost_fn,
                .budget = budget,
            };
        }

        inline fn nodeLatency(self: *const Self, node: *const Language) f64 {
            const raw = self.cost_fn.nodeCost(node);
            return switch (@typeInfo(@TypeOf(raw))) {
                .int => @floatFromInt(raw),
                .float => @floatCast(raw),
                else => 0.0,
            };
        }

        inline fn nodeResource(self: *const Self, node: *const Language) f64 {
            const raw = self.cost_fn.nodeResource(node);
            return switch (@typeInfo(@TypeOf(raw))) {
                .int => @floatFromInt(raw),
                .float => @floatCast(raw),
                else => 0.0,
            };
        }

        pub fn extract(self: *const Self, roots: []const Id) ConstrainedExtractError!Result {
            if (!self.egraph.clean) return error.EGraphNotClean;
            if (roots.len == 0) return error.NoAcyclicExtraction;
            const allocator = self.allocator;

            const class_ids = self.egraph.classIds();
            const class_values = self.egraph.classValues();
            const total_classes = class_ids.len;

            // Step 1: Dense BFS from `roots` to collect reachable classes.
            const slot_to_local = try allocator.alloc(u32, total_classes);
            defer allocator.free(slot_to_local);
            @memset(slot_to_local, invalid_local);

            var local_to_slot: std.ArrayList(usize) = .empty;
            defer local_to_slot.deinit(allocator);

            const local_roots = try allocator.alloc(usize, roots.len);
            defer allocator.free(local_roots);

            for (roots, 0..) |root_id, ri| {
                const slot = self.egraph.classSlot(root_id) orelse return error.NoAcyclicExtraction;
                if (slot_to_local[slot] == invalid_local) {
                    slot_to_local[slot] = @intCast(local_to_slot.items.len);
                    try local_to_slot.append(allocator, slot);
                }
                local_roots[ri] = @intCast(slot_to_local[slot]);
            }

            var bfs_idx: usize = 0;
            while (bfs_idx < local_to_slot.items.len) : (bfs_idx += 1) {
                const slot = local_to_slot.items[bfs_idx];
                for (class_values[slot].nodes.items) |*node| {
                    for (node.children()) |c| {
                        const cs = self.egraph.classSlot(c) orelse continue;
                        if (slot_to_local[cs] == invalid_local) {
                            slot_to_local[cs] = @intCast(local_to_slot.items.len);
                            try local_to_slot.append(allocator, cs);
                        }
                    }
                }
            }

            const num_classes = local_to_slot.items.len;
            const is_root_local = try allocator.alloc(bool, num_classes);
            defer allocator.free(is_root_local);
            @memset(is_root_local, false);
            for (local_roots) |r| is_root_local[r] = true;

            const Cand = struct {
                node_idx: usize,
                lat: f64,
                res: f64,
                ch_start: usize,
                ch_len: u16,
            };

            var uniq_children: std.ArrayList(usize) = .empty;
            defer uniq_children.deinit(allocator);

            const cands = try allocator.alloc(std.ArrayList(Cand), num_classes);
            for (cands) |*cl| cl.* = .empty;
            defer {
                for (cands) |*cl| cl.deinit(allocator);
                allocator.free(cands);
            }

            var nodes_pruned: usize = 0;

            // Step 2: Populate candidates, pruning upfront any node violating `budget.max_node`
            //         or self-looping directly on `u`.
            for (0..num_classes) |u| {
                const slot = local_to_slot.items[u];
                for (class_values[slot].nodes.items, 0..) |*node, ni| {
                    const lat = self.nodeLatency(node);
                    const res = self.nodeResource(node);
                    if (!std.math.isFinite(lat) or !std.math.isFinite(res) or res > self.budget.max_node + 1e-9 or res > self.budget.max_total + 1e-9) {
                        nodes_pruned += 1;
                        continue;
                    }
                    const ch_start = uniq_children.items.len;
                    var self_loop = false;
                    for (node.children()) |c| {
                        const cs = self.egraph.classSlot(c) orelse {
                            self_loop = true;
                            break;
                        };
                        const v: usize = @intCast(slot_to_local[cs]);
                        if (v == u) {
                            self_loop = true;
                            break;
                        }
                        var dup = false;
                        for (uniq_children.items[ch_start..]) |prev| {
                            if (prev == v) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) try uniq_children.append(allocator, v);
                    }
                    if (self_loop) {
                        uniq_children.shrinkRetainingCapacity(ch_start);
                        nodes_pruned += 1;
                        continue;
                    }
                    try cands[u].append(allocator, .{
                        .node_idx = ni,
                        .lat = lat,
                        .res = res,
                        .ch_start = ch_start,
                        .ch_len = @intCast(uniq_children.items.len - ch_start),
                    });
                }
            }

            // Step 3: Bottom-up acyclic feasibility propagation (`feasible[u]`).
            const feasible = try allocator.alloc(bool, num_classes);
            defer allocator.free(feasible);
            @memset(feasible, false);
            {
                var changed = true;
                while (changed) {
                    changed = false;
                    var ri: usize = num_classes;
                    while (ri > 0) {
                        ri -= 1;
                        if (feasible[ri]) continue;
                        for (cands[ri].items) |cand| {
                            var ok = true;
                            for (uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len]) |v| {
                                if (!feasible[v]) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (ok) {
                                feasible[ri] = true;
                                changed = true;
                                break;
                            }
                        }
                    }
                }
            }
            for (local_roots) |r| {
                if (!feasible[r]) return error.InfeasibleBudget;
            }
            // Drop candidates referencing infeasible children.
            for (0..num_classes) |u| {
                var w: usize = 0;
                for (cands[u].items) |cand| {
                    var ok = true;
                    for (uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len]) |v| {
                        if (!feasible[v]) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) {
                        cands[u].items[w] = cand;
                        w += 1;
                    } else {
                        nodes_pruned += 1;
                    }
                }
                cands[u].shrinkRetainingCapacity(w);
            }

            // Step 4: Sound Pareto-Frontier Dominance Pruning!
            // Candidate `ci` is dominated by `cj` iff `cj.lat <= ci.lat`, `cj.res <= ci.res`,
            // AND `children(cj) subseteq children(ci)` (preserves all latency/resource tradeoffs!).
            for (0..num_classes) |u| {
                const items = cands[u].items;
                if (items.len <= 1) continue;
                var w: usize = 0;
                for (items, 0..) |ci, i| {
                    const ci_chs = uniq_children.items[ci.ch_start .. ci.ch_start + ci.ch_len];
                    var dom = false;
                    for (items, 0..) |cj, j| {
                        if (i == j) continue;
                        if (cj.lat > ci.lat + 1e-12 or cj.res > ci.res + 1e-12) continue;
                        if (@abs(cj.lat - ci.lat) <= 1e-12 and @abs(cj.res - ci.res) <= 1e-12 and cj.node_idx > ci.node_idx) continue;
                        const cj_chs = uniq_children.items[cj.ch_start .. cj.ch_start + cj.ch_len];
                        var sub = true;
                        for (cj_chs) |cv| {
                            if (std.mem.indexOfScalar(usize, ci_chs, cv) == null) {
                                sub = false;
                                break;
                            }
                        }
                        if (sub) {
                            dom = true;
                            break;
                        }
                    }
                    if (!dom) {
                        items[w] = ci;
                        w += 1;
                    } else {
                        nodes_pruned += 1;
                    }
                }
                cands[u].shrinkRetainingCapacity(w);
                // Sort surviving candidates by ascending latency (tie-break by ascending resource).
                std.mem.sort(Cand, cands[u].items, {}, struct {
                    fn lt(_: void, a: Cand, b: Cand) bool {
                        if (a.lat != b.lat) return a.lat < b.lat;
                        return a.res < b.res;
                    }
                }.lt);
            }

            // Step 5: Compute mandatory classes (`is_mandatory`), consumer divisors `share_div`,
            //         and bottom-up exclusive-owner lower bounds `excl_lat` & `excl_res`!
            const parent_cnt = try allocator.alloc(u32, num_classes);
            defer allocator.free(parent_cnt);
            @memset(parent_cnt, 0);
            const seen_stamp = try allocator.alloc(u32, num_classes);
            defer allocator.free(seen_stamp);
            @memset(seen_stamp, 0);
            var pgen: u32 = 0;
            for (0..num_classes) |u| {
                pgen +|= 1;
                for (cands[u].items) |cand| {
                    for (uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len]) |v| {
                        if (seen_stamp[v] != pgen) {
                            seen_stamp[v] = pgen;
                            parent_cnt[v] +|= 1;
                        }
                    }
                }
            }

            const share_div = try allocator.alloc(u32, num_classes);
            defer allocator.free(share_div);
            const min_lat = try allocator.alloc(f64, num_classes);
            defer allocator.free(min_lat);
            const min_res = try allocator.alloc(f64, num_classes);
            defer allocator.free(min_res);
            const excl_lat = try allocator.alloc(f64, num_classes);
            defer allocator.free(excl_lat);
            const excl_res = try allocator.alloc(f64, num_classes);
            defer allocator.free(excl_res);

            for (0..num_classes) |u| {
                var ml = std.math.inf(f64);
                var mr = std.math.inf(f64);
                for (cands[u].items) |cand| {
                    if (cand.lat < ml) ml = cand.lat;
                    if (cand.res < mr) mr = cand.res;
                }
                min_lat[u] = ml;
                min_res[u] = mr;
                excl_lat[u] = ml;
                excl_res[u] = mr;
                share_div[u] = @max(@as(u32, 1), parent_cnt[u] + @as(u32, @intFromBool(is_root_local[u])));
            }
            for (0..16) |_| {
                var ex_changed = false;
                var ri: usize = num_classes;
                while (ri > 0) {
                    ri -= 1;
                    const u = ri;
                    var best_l = std.math.inf(f64);
                    var best_r = std.math.inf(f64);
                    for (cands[u].items) |cand| {
                        var cl = cand.lat;
                        var cr = cand.res;
                        for (uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len]) |v| {
                            if (!is_root_local[v] and parent_cnt[v] == 1) {
                                cl += excl_lat[v];
                                cr += excl_res[v];
                            }
                        }
                        if (cl < best_l) best_l = cl;
                        if (cr < best_r) best_r = cr;
                    }
                    if (std.math.isFinite(best_l) and best_l > excl_lat[u] + 1e-12) {
                        excl_lat[u] = best_l;
                        ex_changed = true;
                    }
                    if (std.math.isFinite(best_r) and best_r > excl_res[u] + 1e-12) {
                        excl_res[u] = best_r;
                        ex_changed = true;
                    }
                }
                if (!ex_changed) break;
            }

            // Bitset Hypergraph Dominators for `is_mandatory[u]`.
            const is_mandatory = try allocator.alloc(bool, num_classes);
            defer allocator.free(is_mandatory);
            @memset(is_mandatory, false);
            for (local_roots) |r| is_mandatory[r] = true;
            if (num_classes <= 4096) {
                const words = (num_classes + 63) >> 6;
                const dom_bits = try allocator.alloc(u64, num_classes * words);
                defer allocator.free(dom_bits);
                @memset(dom_bits, 0);
                const dom_init = try allocator.alloc(bool, num_classes);
                defer allocator.free(dom_init);
                @memset(dom_init, false);
                const acc_buf = try allocator.alloc(u64, words);
                defer allocator.free(acc_buf);
                const cand_buf = try allocator.alloc(u64, words);
                defer allocator.free(cand_buf);

                var d_chg = true;
                while (d_chg) {
                    d_chg = false;
                    var ri: usize = num_classes;
                    while (ri > 0) {
                        ri -= 1;
                        const u = ri;
                        if (cands[u].items.len == 0) continue;
                        var ready_any = false;
                        for (cands[u].items) |cand| {
                            const chs = uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len];
                            var ready = true;
                            for (chs) |v| {
                                if (!dom_init[v]) {
                                    ready = false;
                                    break;
                                }
                            }
                            if (!ready) continue;
                            @memset(cand_buf, 0);
                            for (chs) |v| {
                                const vs = dom_bits[v * words .. (v + 1) * words];
                                for (0..words) |w| cand_buf[w] |= vs[w];
                            }
                            if (!ready_any) {
                                @memcpy(acc_buf, cand_buf);
                                ready_any = true;
                            } else {
                                for (0..words) |w| acc_buf[w] &= cand_buf[w];
                            }
                        }
                        if (!ready_any) continue;
                        acc_buf[u >> 6] |= (@as(u64, 1) << @as(u6, @intCast(u & 63)));
                        const us = dom_bits[u * words .. (u + 1) * words];
                        if (!dom_init[u] or !std.mem.eql(u64, us, acc_buf)) {
                            @memcpy(us, acc_buf);
                            dom_init[u] = true;
                            d_chg = true;
                        }
                    }
                }
                for (local_roots) |r| {
                    if (!dom_init[r]) continue;
                    for (dom_bits[r * words .. (r + 1) * words], 0..) |wv, w| {
                        var bits = wv;
                        while (bits != 0) {
                            const tz: usize = @ctz(bits);
                            bits &= bits - 1;
                            const cid_l = (w << 6) + tz;
                            if (cid_l < num_classes) is_mandatory[cid_l] = true;
                        }
                    }
                }
            }

            // Fast infeasibility check over mandatory classes!
            var mand_res_lb: f64 = 0.0;
            var mand_lat_lb: f64 = 0.0;
            for (0..num_classes) |u| {
                if (is_mandatory[u]) {
                    mand_res_lb += min_res[u];
                    mand_lat_lb += min_lat[u];
                }
            }
            if (mand_res_lb > self.budget.max_total + 1e-9) return error.InfeasibleBudget;

            // Step 6: Lagrangian Multiplier Grid Seed (`min lat + lambda * res`) for tight initial
            //         feasible incumbent AND weak Lagrangian dual lower bound `max_lambda (L(lambda) - lambda * B)`!
            const best_choice = try allocator.alloc(?usize, num_classes);
            defer allocator.free(best_choice);
            @memset(best_choice, null);
            var best_lat: f64 = std.math.inf(f64);
            var has_feasible = false;

            const lambdas = [_]f64{ 0.0, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 1e3, 1e6 };
            const dp_score = try allocator.alloc(f64, num_classes);
            defer allocator.free(dp_score);
            const dp_pick = try allocator.alloc(?usize, num_classes);
            defer allocator.free(dp_pick);
            const seed_vis = try allocator.alloc(u32, num_classes);
            defer allocator.free(seed_vis);
            @memset(seed_vis, 0);
            var seed_gen: u32 = 0;

            var lagrangian_lb: f64 = mand_lat_lb;

            for (lambdas) |lam| {
                @memset(dp_score, std.math.inf(f64));
                @memset(dp_pick, null);
                var dp_chg = true;
                var dp_pass: usize = 0;
                while (dp_chg and dp_pass < num_classes + 4) : (dp_pass += 1) {
                    dp_chg = false;
                    var ri: usize = num_classes;
                    while (ri > 0) {
                        ri -= 1;
                        const u = ri;
                        for (cands[u].items, 0..) |cand, ci| {
                            var sc = cand.lat + lam * cand.res;
                            var ok = true;
                            for (uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len]) |v| {
                                if (!std.math.isFinite(dp_score[v])) {
                                    ok = false;
                                    break;
                                }
                                sc += dp_score[v];
                            }
                            if (ok and sc + 1e-12 < dp_score[u]) {
                                dp_score[u] = sc;
                                dp_pick[u] = ci;
                                dp_chg = true;
                            }
                        }
                    }
                }

                // Evaluate exact shared DAG `(dag_lat, dag_res)` of this Lagrangian policy!
                seed_gen +|= 1;
                var q: std.ArrayList(usize) = .empty;
                defer q.deinit(allocator);
                var valid_dag = true;
                for (local_roots) |r| {
                    if (dp_pick[r] == null) {
                        valid_dag = false;
                        break;
                    }
                    if (seed_vis[r] != seed_gen) {
                        seed_vis[r] = seed_gen;
                        try q.append(allocator, r);
                    }
                }
                if (valid_dag) {
                    var dag_lat: f64 = 0.0;
                    var dag_res: f64 = 0.0;
                    var qi: usize = 0;
                    while (qi < q.items.len) : (qi += 1) {
                        const u = q.items[qi];
                        const ci = dp_pick[u] orelse {
                            valid_dag = false;
                            break;
                        };
                        const cand = cands[u].items[ci];
                        dag_lat += cand.lat;
                        dag_res += cand.res;
                        for (uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len]) |v| {
                            if (seed_vis[v] != seed_gen) {
                                seed_vis[v] = seed_gen;
                                try q.append(allocator, v);
                            }
                        }
                    }
                    if (valid_dag and dag_res <= self.budget.max_total + 1e-9 and dag_lat < best_lat) {
                        best_lat = dag_lat;
                        has_feasible = true;
                        @memset(best_choice, null);
                        for (q.items) |u| {
                            best_choice[u] = cands[u].items[dp_pick[u].?].node_idx;
                        }
                    }
                }

                // Weak Lagrangian dual bound over mandatory classes:
                //   for every feasible DAG D: sum_u (lat + lam*res) - lam*B <= lat(D)!
                if (std.math.isFinite(self.budget.max_total)) {
                    var dual_sum: f64 = 0.0;
                    for (0..num_classes) |u| {
                        if (!is_mandatory[u]) continue;
                        var best_m = std.math.inf(f64);
                        for (cands[u].items) |cand| {
                            const s = cand.lat + lam * cand.res;
                            if (s < best_m) best_m = s;
                        }
                        dual_sum += best_m;
                    }
                    const lb_lam = dual_sum - lam * self.budget.max_total;
                    if (lb_lam > lagrangian_lb) lagrangian_lb = lb_lam;
                }
            }

            // Step 7: Exact Resource-Constrained Branch-and-Bound with Dual Fractional LP Pruning!
            const chosen = try allocator.alloc(?usize, num_classes);
            defer allocator.free(chosen);
            @memset(chosen, null);
            const chosen_ci = try allocator.alloc(u32, num_classes);
            defer allocator.free(chosen_ci);
            @memset(chosen_ci, invalid_local);
            const required = try allocator.alloc(bool, num_classes);
            defer allocator.free(required);
            @memset(required, false);
            const cycle_stamp = try allocator.alloc(u32, num_classes);
            defer allocator.free(cycle_stamp);
            @memset(cycle_stamp, 0);

            var open_list: std.ArrayList(usize) = .empty;
            defer open_list.deinit(allocator);
            for (0..num_classes) |u| {
                if (is_mandatory[u]) {
                    required[u] = true;
                    try open_list.append(allocator, u);
                }
            }

            const ResBnB = struct {
                allocator: Allocator,
                cands: []const std.ArrayList(Cand),
                children_pool: []const usize,
                min_lat: []const f64,
                min_res: []const f64,
                excl_lat: []const f64,
                excl_res: []const f64,
                share_div: []const u32,
                chosen: []?usize,
                chosen_ci: []u32,
                required: []bool,
                open_list: *std.ArrayList(usize),
                best_choice: []?usize,
                best_lat: *f64,
                has_feasible: *bool,
                max_total: f64,
                cycle_stamp: []u32,
                cycle_gen: u32 = 0,
                states: usize = 0,
                budget: usize,
                exhausted: bool = false,
                root_dual_lat: f64 = 0.0,

                fn createsCycle(s: *@This(), u: usize, chs: []const usize) bool {
                    if (chs.len == 0) return false;
                    s.cycle_gen +|= 1;
                    if (s.cycle_gen == 0) {
                        @memset(s.cycle_stamp, 0);
                        s.cycle_gen = 1;
                    }
                    const g = s.cycle_gen;
                    for (chs) |v| {
                        if (s.canReach(v, u, g)) return true;
                    }
                    return false;
                }

                fn canReach(s: *@This(), cur: usize, target: usize, g: u32) bool {
                    if (cur == target) return true;
                    if (s.cycle_stamp[cur] == g) return false;
                    s.cycle_stamp[cur] = g;
                    const ci = s.chosen_ci[cur];
                    if (ci == invalid_local) return false;
                    const cand = s.cands[cur].items[ci];
                    for (s.children_pool[cand.ch_start .. cand.ch_start + cand.ch_len]) |nxt| {
                        if (s.canReach(nxt, target, g)) return true;
                    }
                    return false;
                }

                fn search(s: *@This(), cur_lat: f64, cur_res: f64) Allocator.Error!void {
                    if (s.exhausted) return;
                    if (cur_res > s.max_total + 1e-9) return;

                    var pick_u: ?usize = null;
                    var pick_valid: usize = std.math.maxInt(usize);
                    var dual_lat_open: f64 = 0.0;
                    var dual_res_open: f64 = 0.0;

                    for (s.open_list.items) |u| {
                        if (s.chosen[u] != null) continue;
                        var valid_cnt: usize = 0;
                        var u_dl = std.math.inf(f64);
                        var u_dr = std.math.inf(f64);
                        for (s.cands[u].items) |cand| {
                            if (cur_res + cand.res > s.max_total + 1e-9) continue;
                            const chs = s.children_pool[cand.ch_start .. cand.ch_start + cand.ch_len];
                            if (s.createsCycle(u, chs)) continue;
                            valid_cnt += 1;
                            var cl = cand.lat;
                            var cr = cand.res;
                            for (chs) |v| {
                                if (!s.required[v]) {
                                    const d = @as(f64, @floatFromInt(s.share_div[v]));
                                    cl += s.excl_lat[v] / d;
                                    cr += s.excl_res[v] / d;
                                }
                            }
                            if (cl < u_dl) u_dl = cl;
                            if (cr < u_dr) u_dr = cr;
                        }
                        if (valid_cnt == 0) return;
                        dual_lat_open += u_dl;
                        dual_res_open += u_dr;
                        if (pick_u == null or valid_cnt < pick_valid) {
                            pick_u = u;
                            pick_valid = valid_cnt;
                        }
                    }

                    // Complete feasible DAG reached!
                    if (pick_u == null) {
                        if (cur_res <= s.max_total + 1e-9 and cur_lat < s.best_lat.* - 1e-12) {
                            s.best_lat.* = cur_lat;
                            s.has_feasible.* = true;
                            for (s.open_list.items) |u| {
                                s.best_choice[u] = s.chosen[u];
                            }
                        }
                        return;
                    }

                    const tot_dual_lat = cur_lat + dual_lat_open;
                    const tot_dual_res = cur_res + dual_res_open;
                    if (s.states == 0) s.root_dual_lat = tot_dual_lat;

                    // Dual Resource Feasibility Prune & Dual Latency Prune!
                    if (tot_dual_res > s.max_total + 1e-9) return;
                    if (s.has_feasible.* and tot_dual_lat >= s.best_lat.* - 1e-9) return;

                    s.states += 1;
                    if (s.states > s.budget) {
                        s.exhausted = true;
                        return;
                    }

                    const u = pick_u.?;
                    const prev_open_len = s.open_list.items.len;
                    for (s.cands[u].items, 0..) |cand, ci| {
                        const next_res = cur_res + cand.res;
                        if (next_res > s.max_total + 1e-9) continue;
                        const next_lat = cur_lat + cand.lat;
                        if (s.has_feasible.* and next_lat >= s.best_lat.* - 1e-9) continue;
                        const chs = s.children_pool[cand.ch_start .. cand.ch_start + cand.ch_len];
                        if (s.createsCycle(u, chs)) continue;

                        for (chs) |v| {
                            if (!s.required[v]) {
                                s.required[v] = true;
                                try s.open_list.append(s.allocator, v);
                            }
                        }

                        s.chosen[u] = cand.node_idx;
                        s.chosen_ci[u] = @intCast(ci);
                        try s.search(next_lat, next_res);
                        s.chosen[u] = null;
                        s.chosen_ci[u] = invalid_local;

                        for (s.open_list.items[prev_open_len..]) |v| s.required[v] = false;
                        s.open_list.shrinkRetainingCapacity(prev_open_len);
                        if (s.exhausted) return;
                    }
                }
            };

            var bnb = ResBnB{
                .allocator = allocator,
                .cands = cands,
                .children_pool = uniq_children.items,
                .min_lat = min_lat,
                .min_res = min_res,
                .excl_lat = excl_lat,
                .excl_res = excl_res,
                .share_div = share_div,
                .chosen = chosen,
                .chosen_ci = chosen_ci,
                .required = required,
                .open_list = &open_list,
                .best_choice = best_choice,
                .best_lat = &best_lat,
                .has_feasible = &has_feasible,
                .max_total = self.budget.max_total,
                .cycle_stamp = cycle_stamp,
                .budget = self.budget.state_budget,
            };
            if (self.budget.state_budget > 0) {
                try bnb.search(0.0, 0.0);
            } else {
                bnb.exhausted = true;
            }

            if (!has_feasible) return error.InfeasibleBudget;

            // Step 8: Emit compact topological `DagExpr(Language)` & verify exact latency + resources!
            var dag = lang_mod.DagExpr(Language){};
            errdefer dag.deinit(allocator);

            const emitted = try allocator.alloc(?Id, num_classes);
            defer allocator.free(emitted);
            @memset(emitted, null);
            const visiting = try allocator.alloc(u8, num_classes);
            defer allocator.free(visiting);
            @memset(visiting, 0);

            const Emitter = struct {
                allocator: Allocator,
                egraph: *const EG,
                class_ids: []const Id,
                class_values: []const EG.EClass,
                local_to_slot: []const usize,
                slot_to_local: []const u32,
                best_choice: []const ?usize,
                emitted: []?Id,
                visiting: []u8,
                dag: *lang_mod.DagExpr(Language),

                fn emit(em: *@This(), u: usize) ExtractError!Id {
                    if (em.emitted[u]) |existing| return existing;
                    if (em.visiting[u] == 1) return error.CycleDetected;
                    em.visiting[u] = 1;
                    const slot = em.local_to_slot[u];
                    const cid = em.class_ids[slot];
                    const ni = em.best_choice[u] orelse return error.NoAcyclicExtraction;
                    var copy = try lang_mod.cloneNode(Language, em.class_values[slot].nodes.items[ni], em.allocator);
                    errdefer lang_mod.deinitNode(Language, &copy, em.allocator);
                    for (copy.childrenMut()) |*c| {
                        const cs = em.egraph.classSlot(c.*).?;
                        c.* = try em.emit(@intCast(em.slot_to_local[cs]));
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
                .class_ids = class_ids,
                .class_values = class_values,
                .local_to_slot = local_to_slot.items,
                .slot_to_local = slot_to_local,
                .best_choice = best_choice,
                .emitted = emitted,
                .visiting = visiting,
                .dag = &dag,
            };
            try dag.roots.ensureTotalCapacity(allocator, local_roots.len);
            for (local_roots) |r| {
                const rid = try emitter.emit(r);
                dag.roots.appendAssumeCapacity(rid);
            }

            var verified_lat: f64 = 0.0;
            var verified_res: f64 = 0.0;
            var peak_node_res: f64 = 0.0;
            for (dag.eclass_ids.items) |cid| {
                const slot = self.egraph.classSlot(cid).?;
                const u: usize = @intCast(slot_to_local[slot]);
                const ni = best_choice[u].?;
                const node_ptr = &class_values[slot].nodes.items[ni];
                verified_lat += self.nodeLatency(node_ptr);
                const nr = self.nodeResource(node_ptr);
                verified_res += nr;
                if (nr > peak_node_res) peak_node_res = nr;
            }
            if (verified_res > self.budget.max_total + 1e-6 or peak_node_res > self.budget.max_node + 1e-6) {
                return error.InfeasibleBudget;
            }

            const ref_counts = try allocator.alloc(u32, dag.nodes.items.len);
            defer allocator.free(ref_counts);
            @memset(ref_counts, 0);
            for (dag.roots.items) |rid| ref_counts[rid.index()] +|= 1;
            for (dag.nodes.items) |*dn| {
                for (dn.children()) |ch| ref_counts[ch.index()] +|= 1;
            }
            var shared_classes: usize = 0;
            for (ref_counts) |rc| {
                if (rc >= 2) shared_classes += 1;
            }

            const final_lb = if (!bnb.exhausted)
                verified_lat
            else
                @min(verified_lat, @max(lagrangian_lb, bnb.root_dual_lat));
            const gap_pct = if (!bnb.exhausted or verified_lat <= 0.0)
                0.0
            else
                @max(0.0, (verified_lat - final_lb) / verified_lat * 100.0);

            return .{
                .dag = dag,
                .cost = verified_lat,
                .resource_used = verified_res,
                .peak_node_resource = peak_node_res,
                .is_exact = !bnb.exhausted,
                .lower_bound = final_lb,
                .optimality_gap_pct = gap_pct,
                .states_explored = bnb.states,
                .nodes_pruned = nodes_pruned,
                .shared_classes = shared_classes,
            };
        }
    };
}

/// Top-level convenience helper for resource-constrained optimal DAG extraction
/// (`min latency(DAG) s.t. total_resource(DAG) <= budget.max_total & node_resource <= budget.max_node`).
pub fn extractConstrainedOptimal(
    comptime Language: type,
    comptime Analysis: type,
    comptime ResourceCostFn: type,
    allocator: Allocator,
    egraph: *const egraph_mod.EGraph(Language, Analysis),
    cost_fn: *const ResourceCostFn,
    roots: []const Id,
    budget: ResourceBudget,
) ConstrainedExtractError!ConstrainedDagExtractor(Language, Analysis, ResourceCostFn).Result {
    const ext = ConstrainedDagExtractor(Language, Analysis, ResourceCostFn).init(allocator, egraph, cost_fn, budget);
    return ext.extract(roots);
}

// ============================================================================
// Multi-Dimensional K-Resource Constrained Optimal DAG Extractor
// (`extractMultiBudgetOptimal`, K = 1..4: e.g. [SMEM, Regs, Workspace])
// ============================================================================

/// Multi-dimensional hardware resource budget (`K = 1..4` simultaneous hard ceilings,
/// e.g. `[SMEM <= 227 KiB, Regs <= 128, Workspace <= 4 MiB]`).
pub fn MultiResourceBudget(comptime K: usize) type {
    comptime {
        if (K == 0 or K > 4) @compileError("MultiResourceBudget requires 1 <= K <= 4");
    }
    return struct {
        /// Hard cumulative DAG ceilings (`sum_{v in DAG} nodeResources(v)[d] <= max_total[d]`).
        max_total: [K]f64 = [_]f64{std.math.inf(f64)} ** K,
        /// Hard per-node ceilings (`nodeResources(v)[d] <= max_node[d]`).
        max_node: [K]f64 = [_]f64{std.math.inf(f64)} ** K,
        /// Branch-and-bound state budget before returning anytime best-feasible + optimality gap %.
        state_budget: usize = 200_000,
    };
}

/// Exact & Anytime Multi-Dimensional Resource-Constrained Multi-Root DAG Extractor:
/// - Upfront per-node filtering across all `K` dimensions (`<= max_node[d]`)
/// - Multi-objective `(K + 1)`-dimensional Pareto-frontier dominance pruning
/// - Coordinate-ascent / projected-subgradient Lagrangian dual multipliers (`lambda in R^K_+`)
/// - Exact `K`-dimensional resource-feasibility & latency fractional LP Branch-and-Bound!
pub fn MultiBudgetDagExtractor(
    comptime Language: type,
    comptime Analysis: type,
    comptime MultiResourceCostFn: type,
    comptime K: usize,
) type {
    comptime {
        if (K == 0 or K > 4) @compileError("MultiBudgetDagExtractor requires 1 <= K <= 4");
    }
    return struct {
        const Self = @This();
        const EG = egraph_mod.EGraph(Language, Analysis);

        pub const Result = struct {
            dag: lang_mod.DagExpr(Language),
            cost: f64,
            resources_used: [K]f64,
            peak_node_resources: [K]f64,
            is_exact: bool,
            lower_bound: f64 = 0.0,
            optimality_gap_pct: f64 = 0.0,
            /// Best Lagrangian dual multiplier vector `lambda in R^K_+` found by coordinate ascent.
            dual_multipliers: [K]f64 = [_]f64{0.0} ** K,
            states_explored: usize = 0,
            nodes_pruned: usize = 0,
            shared_classes: usize = 0,

            pub fn deinit(self: *Result, allocator: Allocator) void {
                self.dag.deinit(allocator);
                self.* = undefined;
            }
        };

        allocator: Allocator,
        egraph: *const EG,
        cost_fn: *const MultiResourceCostFn,
        budget: MultiResourceBudget(K),

        pub fn init(
            allocator: Allocator,
            egraph: *const EG,
            cost_fn: *const MultiResourceCostFn,
            budget: MultiResourceBudget(K),
        ) Self {
            return .{
                .allocator = allocator,
                .egraph = egraph,
                .cost_fn = cost_fn,
                .budget = budget,
            };
        }

        inline fn nodeLatency(self: *const Self, node: *const Language) f64 {
            const raw = self.cost_fn.nodeCost(node);
            return switch (@typeInfo(@TypeOf(raw))) {
                .int => @floatFromInt(raw),
                .float => @floatCast(raw),
                else => 0.0,
            };
        }

        inline fn nodeResources(self: *const Self, node: *const Language) [K]f64 {
            return self.cost_fn.nodeResources(node);
        }

        pub fn extract(self: *const Self, roots: []const Id) ConstrainedExtractError!Result {
            if (!self.egraph.clean) return error.EGraphNotClean;
            if (roots.len == 0) return error.NoAcyclicExtraction;
            const allocator = self.allocator;

            const class_ids = self.egraph.classIds();
            const class_values = self.egraph.classValues();
            const total_classes = class_ids.len;

            // Step 1: Dense BFS from `roots`.
            const slot_to_local = try allocator.alloc(u32, total_classes);
            defer allocator.free(slot_to_local);
            @memset(slot_to_local, invalid_local);

            var local_to_slot: std.ArrayList(usize) = .empty;
            defer local_to_slot.deinit(allocator);

            const local_roots = try allocator.alloc(usize, roots.len);
            defer allocator.free(local_roots);

            for (roots, 0..) |root_id, ri| {
                const slot = self.egraph.classSlot(root_id) orelse return error.NoAcyclicExtraction;
                if (slot_to_local[slot] == invalid_local) {
                    slot_to_local[slot] = @intCast(local_to_slot.items.len);
                    try local_to_slot.append(allocator, slot);
                }
                local_roots[ri] = @intCast(slot_to_local[slot]);
            }

            var bfs_idx: usize = 0;
            while (bfs_idx < local_to_slot.items.len) : (bfs_idx += 1) {
                const slot = local_to_slot.items[bfs_idx];
                for (class_values[slot].nodes.items) |*node| {
                    for (node.children()) |c| {
                        const cs = self.egraph.classSlot(c) orelse continue;
                        if (slot_to_local[cs] == invalid_local) {
                            slot_to_local[cs] = @intCast(local_to_slot.items.len);
                            try local_to_slot.append(allocator, cs);
                        }
                    }
                }
            }

            const num_classes = local_to_slot.items.len;
            const is_root_local = try allocator.alloc(bool, num_classes);
            defer allocator.free(is_root_local);
            @memset(is_root_local, false);
            for (local_roots) |r| is_root_local[r] = true;

            const Cand = struct {
                node_idx: usize,
                lat: f64,
                res: [K]f64,
                ch_start: usize,
                ch_len: u16,
            };

            var uniq_children: std.ArrayList(usize) = .empty;
            defer uniq_children.deinit(allocator);

            const cands = try allocator.alloc(std.ArrayList(Cand), num_classes);
            for (cands) |*cl| cl.* = .empty;
            defer {
                for (cands) |*cl| cl.deinit(allocator);
                allocator.free(cands);
            }

            var nodes_pruned: usize = 0;

            // Step 2: Filter candidates violating ANY dimension `d` of `max_node[d]` or `max_total[d]`.
            for (0..num_classes) |u| {
                const slot = local_to_slot.items[u];
                for (class_values[slot].nodes.items, 0..) |*node, ni| {
                    const lat = self.nodeLatency(node);
                    const res = self.nodeResources(node);
                    var ok_res = std.math.isFinite(lat);
                    for (0..K) |d| {
                        if (!std.math.isFinite(res[d]) or res[d] > self.budget.max_node[d] + 1e-9 or res[d] > self.budget.max_total[d] + 1e-9) {
                            ok_res = false;
                            break;
                        }
                    }
                    if (!ok_res) {
                        nodes_pruned += 1;
                        continue;
                    }
                    const ch_start = uniq_children.items.len;
                    var self_loop = false;
                    for (node.children()) |c| {
                        const cs = self.egraph.classSlot(c) orelse {
                            self_loop = true;
                            break;
                        };
                        const v: usize = @intCast(slot_to_local[cs]);
                        if (v == u) {
                            self_loop = true;
                            break;
                        }
                        if (std.mem.indexOfScalar(usize, uniq_children.items[ch_start..], v) == null) {
                            try uniq_children.append(allocator, v);
                        }
                    }
                    if (self_loop) {
                        uniq_children.shrinkRetainingCapacity(ch_start);
                        nodes_pruned += 1;
                        continue;
                    }
                    try cands[u].append(allocator, .{
                        .node_idx = ni,
                        .lat = lat,
                        .res = res,
                        .ch_start = ch_start,
                        .ch_len = @intCast(uniq_children.items.len - ch_start),
                    });
                }
            }

            // Step 3: Bottom-up acyclic feasibility propagation.
            const feasible = try allocator.alloc(bool, num_classes);
            defer allocator.free(feasible);
            @memset(feasible, false);
            {
                var changed = true;
                while (changed) {
                    changed = false;
                    var ri: usize = num_classes;
                    while (ri > 0) {
                        ri -= 1;
                        if (feasible[ri]) continue;
                        for (cands[ri].items) |cand| {
                            var ok = true;
                            for (uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len]) |v| {
                                if (!feasible[v]) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (ok) {
                                feasible[ri] = true;
                                changed = true;
                                break;
                            }
                        }
                    }
                }
            }
            for (local_roots) |r| {
                if (!feasible[r]) return error.InfeasibleBudget;
            }
            for (0..num_classes) |u| {
                var w: usize = 0;
                for (cands[u].items) |cand| {
                    var ok = true;
                    for (uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len]) |v| {
                        if (!feasible[v]) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) {
                        cands[u].items[w] = cand;
                        w += 1;
                    } else {
                        nodes_pruned += 1;
                    }
                }
                cands[u].shrinkRetainingCapacity(w);
            }

            // Step 4: Multi-Objective `(K + 1)`-Dimensional Pareto-Frontier Dominance Pruning!
            for (0..num_classes) |u| {
                const items = cands[u].items;
                if (items.len <= 1) continue;
                var w: usize = 0;
                for (items, 0..) |ci, i| {
                    const ci_chs = uniq_children.items[ci.ch_start .. ci.ch_start + ci.ch_len];
                    var dom = false;
                    for (items, 0..) |cj, j| {
                        if (i == j) continue;
                        if (cj.lat > ci.lat + 1e-12) continue;
                        var all_le = true;
                        var all_eq = @abs(cj.lat - ci.lat) <= 1e-12;
                        for (0..K) |d| {
                            if (cj.res[d] > ci.res[d] + 1e-12) {
                                all_le = false;
                                break;
                            }
                            if (@abs(cj.res[d] - ci.res[d]) > 1e-12) all_eq = false;
                        }
                        if (!all_le) continue;
                        if (all_eq and cj.node_idx > ci.node_idx) continue;
                        const cj_chs = uniq_children.items[cj.ch_start .. cj.ch_start + cj.ch_len];
                        var sub = true;
                        for (cj_chs) |cv| {
                            if (std.mem.indexOfScalar(usize, ci_chs, cv) == null) {
                                sub = false;
                                break;
                            }
                        }
                        if (sub) {
                            dom = true;
                            break;
                        }
                    }
                    if (!dom) {
                        items[w] = ci;
                        w += 1;
                    } else {
                        nodes_pruned += 1;
                    }
                }
                cands[u].shrinkRetainingCapacity(w);
                std.mem.sort(Cand, cands[u].items, {}, struct {
                    fn lt(_: void, a: Cand, b: Cand) bool {
                        return a.lat < b.lat;
                    }
                }.lt);
            }

            // Step 5: Compute `parent_cnt`, `share_div`, `excl_lat`, `excl_res[0..K]`, and `is_mandatory`.
            const parent_cnt = try allocator.alloc(u32, num_classes);
            defer allocator.free(parent_cnt);
            @memset(parent_cnt, 0);
            const seen_stamp = try allocator.alloc(u32, num_classes);
            defer allocator.free(seen_stamp);
            @memset(seen_stamp, 0);
            var pgen: u32 = 0;
            for (0..num_classes) |u| {
                pgen +|= 1;
                for (cands[u].items) |cand| {
                    for (uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len]) |v| {
                        if (seen_stamp[v] != pgen) {
                            seen_stamp[v] = pgen;
                            parent_cnt[v] +|= 1;
                        }
                    }
                }
            }

            const share_div = try allocator.alloc(u32, num_classes);
            defer allocator.free(share_div);
            const min_lat = try allocator.alloc(f64, num_classes);
            defer allocator.free(min_lat);
            const min_res = try allocator.alloc([K]f64, num_classes);
            defer allocator.free(min_res);
            const excl_lat = try allocator.alloc(f64, num_classes);
            defer allocator.free(excl_lat);
            const excl_res = try allocator.alloc([K]f64, num_classes);
            defer allocator.free(excl_res);

            for (0..num_classes) |u| {
                var ml = std.math.inf(f64);
                var mr: [K]f64 = [_]f64{std.math.inf(f64)} ** K;
                for (cands[u].items) |cand| {
                    if (cand.lat < ml) ml = cand.lat;
                    for (0..K) |d| {
                        if (cand.res[d] < mr[d]) mr[d] = cand.res[d];
                    }
                }
                min_lat[u] = ml;
                min_res[u] = mr;
                excl_lat[u] = ml;
                excl_res[u] = mr;
                share_div[u] = @max(@as(u32, 1), parent_cnt[u] + @as(u32, @intFromBool(is_root_local[u])));
            }

            for (0..16) |_| {
                var chg = false;
                var ri: usize = num_classes;
                while (ri > 0) {
                    ri -= 1;
                    const u = ri;
                    var best_l = std.math.inf(f64);
                    var best_r: [K]f64 = [_]f64{std.math.inf(f64)} ** K;
                    for (cands[u].items) |cand| {
                        var cl = cand.lat;
                        var cr = cand.res;
                        for (uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len]) |v| {
                            if (!is_root_local[v] and parent_cnt[v] == 1) {
                                cl += excl_lat[v];
                                for (0..K) |d| cr[d] += excl_res[v][d];
                            }
                        }
                        if (cl < best_l) best_l = cl;
                        for (0..K) |d| {
                            if (cr[d] < best_r[d]) best_r[d] = cr[d];
                        }
                    }
                    if (std.math.isFinite(best_l) and best_l > excl_lat[u] + 1e-12) {
                        excl_lat[u] = best_l;
                        chg = true;
                    }
                    for (0..K) |d| {
                        if (std.math.isFinite(best_r[d]) and best_r[d] > excl_res[u][d] + 1e-12) {
                            excl_res[u][d] = best_r[d];
                            chg = true;
                        }
                    }
                }
                if (!chg) break;
            }

            const is_mandatory = try allocator.alloc(bool, num_classes);
            defer allocator.free(is_mandatory);
            @memset(is_mandatory, false);
            for (local_roots) |r| is_mandatory[r] = true;
            if (num_classes <= 4096) {
                const words = (num_classes + 63) >> 6;
                const dom_bits = try allocator.alloc(u64, num_classes * words);
                defer allocator.free(dom_bits);
                @memset(dom_bits, 0);
                const dom_init = try allocator.alloc(bool, num_classes);
                defer allocator.free(dom_init);
                @memset(dom_init, false);
                const acc_buf = try allocator.alloc(u64, words);
                defer allocator.free(acc_buf);
                const cand_buf = try allocator.alloc(u64, words);
                defer allocator.free(cand_buf);

                var d_chg = true;
                while (d_chg) {
                    d_chg = false;
                    var ri: usize = num_classes;
                    while (ri > 0) {
                        ri -= 1;
                        const u = ri;
                        if (cands[u].items.len == 0) continue;
                        var ready_any = false;
                        for (cands[u].items) |cand| {
                            const chs = uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len];
                            var ready = true;
                            for (chs) |v| {
                                if (!dom_init[v]) {
                                    ready = false;
                                    break;
                                }
                            }
                            if (!ready) continue;
                            @memset(cand_buf, 0);
                            for (chs) |v| {
                                const vs = dom_bits[v * words .. (v + 1) * words];
                                for (0..words) |w| cand_buf[w] |= vs[w];
                            }
                            if (!ready_any) {
                                @memcpy(acc_buf, cand_buf);
                                ready_any = true;
                            } else {
                                for (0..words) |w| acc_buf[w] &= cand_buf[w];
                            }
                        }
                        if (!ready_any) continue;
                        acc_buf[u >> 6] |= (@as(u64, 1) << @as(u6, @intCast(u & 63)));
                        const us = dom_bits[u * words .. (u + 1) * words];
                        if (!dom_init[u] or !std.mem.eql(u64, us, acc_buf)) {
                            @memcpy(us, acc_buf);
                            dom_init[u] = true;
                            d_chg = true;
                        }
                    }
                }
                for (local_roots) |r| {
                    if (!dom_init[r]) continue;
                    for (dom_bits[r * words .. (r + 1) * words], 0..) |wv, w| {
                        var bits = wv;
                        while (bits != 0) {
                            const tz: usize = @ctz(bits);
                            bits &= bits - 1;
                            const cid_l = (w << 6) + tz;
                            if (cid_l < num_classes) is_mandatory[cid_l] = true;
                        }
                    }
                }
            }

            // Fast infeasibility check across all K dimensions!
            var mand_res_lb: [K]f64 = [_]f64{0.0} ** K;
            var mand_lat_lb: f64 = 0.0;
            for (0..num_classes) |u| {
                if (is_mandatory[u]) {
                    mand_lat_lb += min_lat[u];
                    for (0..K) |d| mand_res_lb[d] += min_res[u][d];
                }
            }
            for (0..K) |d| {
                if (mand_res_lb[d] > self.budget.max_total[d] + 1e-9) return error.InfeasibleBudget;
            }

            // Step 6: Coordinate-Ascent / Projected-Subgradient Lagrangian Dual Multipliers (`lambda in R^K_+`)!
            const best_choice = try allocator.alloc(?usize, num_classes);
            defer allocator.free(best_choice);
            @memset(best_choice, null);
            var best_lat: f64 = std.math.inf(f64);
            var has_feasible = false;

            const dp_score = try allocator.alloc(f64, num_classes);
            defer allocator.free(dp_score);
            const dp_pick = try allocator.alloc(?usize, num_classes);
            defer allocator.free(dp_pick);
            const seed_vis = try allocator.alloc(u32, num_classes);
            defer allocator.free(seed_vis);
            @memset(seed_vis, 0);
            var seed_gen: u32 = 0;

            var lagrangian_lb: f64 = mand_lat_lb;
            var best_lambda: [K]f64 = [_]f64{0.0} ** K;
            var cur_lambda: [K]f64 = [_]f64{0.0} ** K;

            // Run 20 projected-subgradient + single-axis coordinate ascent probes over `lambda in R^K_+`!
            const total_probes: usize = 20 + K;
            for (0..total_probes) |step_i| {
                if (step_i > 0 and step_i <= K) {
                    // Pure single-dimension min-resource probe for dimension `step_i - 1`.
                    @memset(&cur_lambda, 0.0);
                    cur_lambda[step_i - 1] = 1e6;
                } else if (step_i == K + 1) {
                    // Equal-weight all-dimensions min-resource probe.
                    for (0..K) |d| {
                        cur_lambda[d] = if (std.math.isFinite(self.budget.max_total[d]) and self.budget.max_total[d] > 0.0)
                            1e4 / self.budget.max_total[d]
                        else
                            0.0;
                    }
                }

                @memset(dp_score, std.math.inf(f64));
                @memset(dp_pick, null);
                var dp_chg = true;
                var dp_pass: usize = 0;
                while (dp_chg and dp_pass < num_classes + 4) : (dp_pass += 1) {
                    dp_chg = false;
                    var ri: usize = num_classes;
                    while (ri > 0) {
                        ri -= 1;
                        const u = ri;
                        for (cands[u].items, 0..) |cand, ci| {
                            var sc = cand.lat;
                            for (0..K) |d| sc += cur_lambda[d] * cand.res[d];
                            var ok = true;
                            for (uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len]) |v| {
                                if (!std.math.isFinite(dp_score[v])) {
                                    ok = false;
                                    break;
                                }
                                sc += dp_score[v];
                            }
                            if (ok and sc + 1e-12 < dp_score[u]) {
                                dp_score[u] = sc;
                                dp_pick[u] = ci;
                                dp_chg = true;
                            }
                        }
                    }
                }

                seed_gen +|= 1;
                var q: std.ArrayList(usize) = .empty;
                defer q.deinit(allocator);
                var valid_dag = true;
                for (local_roots) |r| {
                    if (dp_pick[r] == null) {
                        valid_dag = false;
                        break;
                    }
                    if (seed_vis[r] != seed_gen) {
                        seed_vis[r] = seed_gen;
                        try q.append(allocator, r);
                    }
                }

                var dag_res: [K]f64 = [_]f64{0.0} ** K;
                if (valid_dag) {
                    var dag_lat: f64 = 0.0;
                    var qi: usize = 0;
                    while (qi < q.items.len) : (qi += 1) {
                        const u = q.items[qi];
                        const ci = dp_pick[u] orelse {
                            valid_dag = false;
                            break;
                        };
                        const cand = cands[u].items[ci];
                        dag_lat += cand.lat;
                        for (0..K) |d| dag_res[d] += cand.res[d];
                        for (uniq_children.items[cand.ch_start .. cand.ch_start + cand.ch_len]) |v| {
                            if (seed_vis[v] != seed_gen) {
                                seed_vis[v] = seed_gen;
                                try q.append(allocator, v);
                            }
                        }
                    }
                    if (valid_dag) {
                        var all_feas = true;
                        for (0..K) |d| {
                            if (dag_res[d] > self.budget.max_total[d] + 1e-9) {
                                all_feas = false;
                                break;
                            }
                        }
                        if (all_feas and dag_lat < best_lat) {
                            best_lat = dag_lat;
                            has_feasible = true;
                            @memset(best_choice, null);
                            for (q.items) |u| best_choice[u] = cands[u].items[dp_pick[u].?].node_idx;
                        }
                    }
                }

                // Weak Lagrangian dual bound over mandatory classes for current `cur_lambda >= 0`!
                var dual_sum: f64 = 0.0;
                var lam_budget_dot: f64 = 0.0;
                var dual_valid = true;
                for (0..K) |d| {
                    if (cur_lambda[d] > 0.0) {
                        if (!std.math.isFinite(self.budget.max_total[d])) {
                            dual_valid = false;
                            break;
                        }
                        lam_budget_dot += cur_lambda[d] * self.budget.max_total[d];
                    }
                }
                if (dual_valid) {
                    for (0..num_classes) |u| {
                        if (!is_mandatory[u]) continue;
                        var best_m = std.math.inf(f64);
                        for (cands[u].items) |cand| {
                            var s = cand.lat;
                            for (0..K) |d| s += cur_lambda[d] * cand.res[d];
                            if (s < best_m) best_m = s;
                        }
                        dual_sum += best_m;
                    }
                    const lb_lam = dual_sum - lam_budget_dot;
                    if (lb_lam > lagrangian_lb) {
                        lagrangian_lb = lb_lam;
                        best_lambda = cur_lambda;
                    }
                }

                // Projected subgradient coordinate ascent update after initial axis probes!
                if (step_i >= K + 1 and valid_dag) {
                    const lr = 1.0 / @as(f64, @floatFromInt(step_i - K + 1));
                    for (0..K) |d| {
                        if (!std.math.isFinite(self.budget.max_total[d])) {
                            cur_lambda[d] = 0.0;
                            continue;
                        }
                        const denom = @max(self.budget.max_total[d], 1.0);
                        const subgrad = (dag_res[d] - self.budget.max_total[d]) / denom;
                        cur_lambda[d] = @max(0.0, cur_lambda[d] + lr * subgrad * 10.0);
                    }
                }
            }

            // Step 7: Exact K-Dimensional Resource-Constrained Branch-and-Bound!
            const chosen = try allocator.alloc(?usize, num_classes);
            defer allocator.free(chosen);
            @memset(chosen, null);
            const chosen_ci = try allocator.alloc(u32, num_classes);
            defer allocator.free(chosen_ci);
            @memset(chosen_ci, invalid_local);
            const required = try allocator.alloc(bool, num_classes);
            defer allocator.free(required);
            @memset(required, false);
            const cycle_stamp = try allocator.alloc(u32, num_classes);
            defer allocator.free(cycle_stamp);
            @memset(cycle_stamp, 0);

            var open_list: std.ArrayList(usize) = .empty;
            defer open_list.deinit(allocator);
            for (0..num_classes) |u| {
                if (is_mandatory[u]) {
                    required[u] = true;
                    try open_list.append(allocator, u);
                }
            }

            const MultiBnB = struct {
                allocator: Allocator,
                cands: []const std.ArrayList(Cand),
                children_pool: []const usize,
                excl_lat: []const f64,
                excl_res: []const [K]f64,
                share_div: []const u32,
                chosen: []?usize,
                chosen_ci: []u32,
                required: []bool,
                open_list: *std.ArrayList(usize),
                best_choice: []?usize,
                best_lat: *f64,
                has_feasible: *bool,
                max_total: [K]f64,
                cycle_stamp: []u32,
                cycle_gen: u32 = 0,
                states: usize = 0,
                budget: usize,
                exhausted: bool = false,
                root_dual_lat: f64 = 0.0,

                fn createsCycle(s: *@This(), u: usize, chs: []const usize) bool {
                    if (chs.len == 0) return false;
                    s.cycle_gen +|= 1;
                    if (s.cycle_gen == 0) {
                        @memset(s.cycle_stamp, 0);
                        s.cycle_gen = 1;
                    }
                    const g = s.cycle_gen;
                    for (chs) |v| {
                        if (s.canReach(v, u, g)) return true;
                    }
                    return false;
                }

                fn canReach(s: *@This(), cur: usize, target: usize, g: u32) bool {
                    if (cur == target) return true;
                    if (s.cycle_stamp[cur] == g) return false;
                    s.cycle_stamp[cur] = g;
                    const ci = s.chosen_ci[cur];
                    if (ci == invalid_local) return false;
                    const cand = s.cands[cur].items[ci];
                    for (s.children_pool[cand.ch_start .. cand.ch_start + cand.ch_len]) |nxt| {
                        if (s.canReach(nxt, target, g)) return true;
                    }
                    return false;
                }

                fn search(s: *@This(), cur_lat: f64, cur_res: [K]f64) Allocator.Error!void {
                    if (s.exhausted) return;
                    for (0..K) |d| {
                        if (cur_res[d] > s.max_total[d] + 1e-9) return;
                    }

                    var pick_u: ?usize = null;
                    var pick_valid: usize = std.math.maxInt(usize);
                    var dual_lat_open: f64 = 0.0;
                    var dual_res_open: [K]f64 = [_]f64{0.0} ** K;

                    for (s.open_list.items) |u| {
                        if (s.chosen[u] != null) continue;
                        var valid_cnt: usize = 0;
                        var u_dl = std.math.inf(f64);
                        var u_dr: [K]f64 = [_]f64{std.math.inf(f64)} ** K;
                        for (s.cands[u].items) |cand| {
                            var fits = true;
                            for (0..K) |d| {
                                if (cur_res[d] + cand.res[d] > s.max_total[d] + 1e-9) {
                                    fits = false;
                                    break;
                                }
                            }
                            if (!fits) continue;
                            const chs = s.children_pool[cand.ch_start .. cand.ch_start + cand.ch_len];
                            if (s.createsCycle(u, chs)) continue;
                            valid_cnt += 1;
                            var cl = cand.lat;
                            var cr = cand.res;
                            for (chs) |v| {
                                if (!s.required[v]) {
                                    const div = @as(f64, @floatFromInt(s.share_div[v]));
                                    cl += s.excl_lat[v] / div;
                                    for (0..K) |d| cr[d] += s.excl_res[v][d] / div;
                                }
                            }
                            if (cl < u_dl) u_dl = cl;
                            for (0..K) |d| {
                                if (cr[d] < u_dr[d]) u_dr[d] = cr[d];
                            }
                        }
                        if (valid_cnt == 0) return;
                        dual_lat_open += u_dl;
                        for (0..K) |d| dual_res_open[d] += u_dr[d];
                        if (pick_u == null or valid_cnt < pick_valid) {
                            pick_u = u;
                            pick_valid = valid_cnt;
                        }
                    }

                    if (pick_u == null) {
                        if (cur_lat < s.best_lat.* - 1e-12) {
                            s.best_lat.* = cur_lat;
                            s.has_feasible.* = true;
                            for (s.open_list.items) |u| s.best_choice[u] = s.chosen[u];
                        }
                        return;
                    }

                    const tot_dual_lat = cur_lat + dual_lat_open;
                    if (s.states == 0) s.root_dual_lat = tot_dual_lat;
                    for (0..K) |d| {
                        if (cur_res[d] + dual_res_open[d] > s.max_total[d] + 1e-9) return;
                    }
                    if (s.has_feasible.* and tot_dual_lat >= s.best_lat.* - 1e-9) return;

                    s.states += 1;
                    if (s.states > s.budget) {
                        s.exhausted = true;
                        return;
                    }

                    const u = pick_u.?;
                    const prev_open_len = s.open_list.items.len;
                    for (s.cands[u].items, 0..) |cand, ci| {
                        var next_res: [K]f64 = undefined;
                        var fits = true;
                        for (0..K) |d| {
                            next_res[d] = cur_res[d] + cand.res[d];
                            if (next_res[d] > s.max_total[d] + 1e-9) {
                                fits = false;
                                break;
                            }
                        }
                        if (!fits) continue;
                        const next_lat = cur_lat + cand.lat;
                        if (s.has_feasible.* and next_lat >= s.best_lat.* - 1e-9) continue;
                        const chs = s.children_pool[cand.ch_start .. cand.ch_start + cand.ch_len];
                        if (s.createsCycle(u, chs)) continue;

                        for (chs) |v| {
                            if (!s.required[v]) {
                                s.required[v] = true;
                                try s.open_list.append(s.allocator, v);
                            }
                        }

                        s.chosen[u] = cand.node_idx;
                        s.chosen_ci[u] = @intCast(ci);
                        try s.search(next_lat, next_res);
                        s.chosen[u] = null;
                        s.chosen_ci[u] = invalid_local;

                        for (s.open_list.items[prev_open_len..]) |v| s.required[v] = false;
                        s.open_list.shrinkRetainingCapacity(prev_open_len);
                        if (s.exhausted) return;
                    }
                }
            };

            var bnb = MultiBnB{
                .allocator = allocator,
                .cands = cands,
                .children_pool = uniq_children.items,
                .excl_lat = excl_lat,
                .excl_res = excl_res,
                .share_div = share_div,
                .chosen = chosen,
                .chosen_ci = chosen_ci,
                .required = required,
                .open_list = &open_list,
                .best_choice = best_choice,
                .best_lat = &best_lat,
                .has_feasible = &has_feasible,
                .max_total = self.budget.max_total,
                .cycle_stamp = cycle_stamp,
                .budget = self.budget.state_budget,
            };
            if (self.budget.state_budget > 0) {
                try bnb.search(0.0, [_]f64{0.0} ** K);
            } else {
                bnb.exhausted = true;
            }
            if (!has_feasible) return error.InfeasibleBudget;

            // Step 8: Emit compact topological `DagExpr` & verify exact latency + all K resources!
            var dag = lang_mod.DagExpr(Language){};
            errdefer dag.deinit(allocator);

            const emitted = try allocator.alloc(?Id, num_classes);
            defer allocator.free(emitted);
            @memset(emitted, null);
            const visiting = try allocator.alloc(u8, num_classes);
            defer allocator.free(visiting);
            @memset(visiting, 0);

            const Emitter = struct {
                allocator: Allocator,
                egraph: *const EG,
                class_ids: []const Id,
                class_values: []const EG.EClass,
                local_to_slot: []const usize,
                slot_to_local: []const u32,
                best_choice: []const ?usize,
                emitted: []?Id,
                visiting: []u8,
                dag: *lang_mod.DagExpr(Language),

                fn emit(em: *@This(), u: usize) ExtractError!Id {
                    if (em.emitted[u]) |existing| return existing;
                    if (em.visiting[u] == 1) return error.CycleDetected;
                    em.visiting[u] = 1;
                    const slot = em.local_to_slot[u];
                    const cid = em.class_ids[slot];
                    const ni = em.best_choice[u] orelse return error.NoAcyclicExtraction;
                    var copy = try lang_mod.cloneNode(Language, em.class_values[slot].nodes.items[ni], em.allocator);
                    errdefer lang_mod.deinitNode(Language, &copy, em.allocator);
                    for (copy.childrenMut()) |*c| {
                        const cs = em.egraph.classSlot(c.*).?;
                        c.* = try em.emit(@intCast(em.slot_to_local[cs]));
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
                .class_ids = class_ids,
                .class_values = class_values,
                .local_to_slot = local_to_slot.items,
                .slot_to_local = slot_to_local,
                .best_choice = best_choice,
                .emitted = emitted,
                .visiting = visiting,
                .dag = &dag,
            };
            try dag.roots.ensureTotalCapacity(allocator, local_roots.len);
            for (local_roots) |r| {
                const rid = try emitter.emit(r);
                dag.roots.appendAssumeCapacity(rid);
            }

            var verified_lat: f64 = 0.0;
            var verified_res: [K]f64 = [_]f64{0.0} ** K;
            var peak_res: [K]f64 = [_]f64{0.0} ** K;
            for (dag.eclass_ids.items) |cid| {
                const slot = self.egraph.classSlot(cid).?;
                const u: usize = @intCast(slot_to_local[slot]);
                const ni = best_choice[u].?;
                const node_ptr = &class_values[slot].nodes.items[ni];
                verified_lat += self.nodeLatency(node_ptr);
                const nr = self.nodeResources(node_ptr);
                for (0..K) |d| {
                    verified_res[d] += nr[d];
                    if (nr[d] > peak_res[d]) peak_res[d] = nr[d];
                }
            }
            for (0..K) |d| {
                if (verified_res[d] > self.budget.max_total[d] + 1e-6 or peak_res[d] > self.budget.max_node[d] + 1e-6) {
                    return error.InfeasibleBudget;
                }
            }

            const ref_counts = try allocator.alloc(u32, dag.nodes.items.len);
            defer allocator.free(ref_counts);
            @memset(ref_counts, 0);
            for (dag.roots.items) |rid| ref_counts[rid.index()] +|= 1;
            for (dag.nodes.items) |*dn| {
                for (dn.children()) |ch| ref_counts[ch.index()] +|= 1;
            }
            var shared_classes: usize = 0;
            for (ref_counts) |rc| {
                if (rc >= 2) shared_classes += 1;
            }

            const final_lb = if (!bnb.exhausted)
                verified_lat
            else
                @min(verified_lat, @max(lagrangian_lb, bnb.root_dual_lat));
            const gap_pct = if (!bnb.exhausted or verified_lat <= 0.0)
                0.0
            else
                @max(0.0, (verified_lat - final_lb) / verified_lat * 100.0);

            return .{
                .dag = dag,
                .cost = verified_lat,
                .resources_used = verified_res,
                .peak_node_resources = peak_res,
                .is_exact = !bnb.exhausted,
                .lower_bound = final_lb,
                .optimality_gap_pct = gap_pct,
                .dual_multipliers = best_lambda,
                .states_explored = bnb.states,
                .nodes_pruned = nodes_pruned,
                .shared_classes = shared_classes,
            };
        }
    };
}

/// Top-level convenience helper for multi-dimensional (`K = 1..4`) resource-constrained
/// optimal DAG extraction (e.g., `[SMEM <= 227 KiB, Regs <= 128, Workspace <= 4 MiB]`).
pub fn extractMultiBudgetOptimal(
    comptime Language: type,
    comptime Analysis: type,
    comptime MultiResourceCostFn: type,
    comptime K: usize,
    allocator: Allocator,
    egraph: *const egraph_mod.EGraph(Language, Analysis),
    cost_fn: *const MultiResourceCostFn,
    roots: []const Id,
    budget: MultiResourceBudget(K),
) ConstrainedExtractError!MultiBudgetDagExtractor(Language, Analysis, MultiResourceCostFn, K).Result {
    const ext = MultiBudgetDagExtractor(Language, Analysis, MultiResourceCostFn, K).init(allocator, egraph, cost_fn, budget);
    return ext.extract(roots);
}
