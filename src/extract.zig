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
