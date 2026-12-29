//! Min-Fill Elimination Tree Decomposition & Parallel Exact Treewidth DP DAG Extractor (`src/treewidth.zig`).
//!
//! Guarantees polynomial-time `O(N * 2^tw)` exact optimal shared-cost DAG extraction
//! independent of DAG depth (`64L–512L` deep compiler IR / multi-branch diamond graphs)
//! for e-graphs of bounded treewidth (`tw <= max_treewidth`, default `10`):
//! 1. Builds the undirected primal graph `G_primal` (cliquifying every `{u} U children(cand)`
//!    hyperedge so every e-node lies completely inside a unique tree-decomposition bag).
//! 2. Computes a **Heap-Accelerated Incremental Min-Fill Elimination Ordering** (`O(N * tw^3 + N log N)`)
//!    and rooted **Elimination Tree** of bags satisfying the running-intersection property.
//! 3. Executes a **Compact Sparse 3-State Bottom-Up Bag DP** (`{0: inactive, 1: need_node, 2: has_node}`)
//!    backed by dense `AutoArrayHashMapUnmanaged` tables and per-bag trace arenas, with
//!    optional **level-synchronous `ParallelPool` evaluation** of independent sub-tree bags
//!    delivering bit-exact `1T == 4T == 8T` determinism!
//! 4. Provides `extractOptimalAuto`, which runs `TreewidthDagExtractor` when `tw <= max_treewidth`
//!    and seamlessly falls back to `OptimalDagExtractor` (BnB) on high-treewidth or cyclic graphs.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang_mod = @import("language.zig");
const egraph_mod = @import("egraph.zig");
const extract_mod = @import("extract.zig");
const ParallelPool = @import("parallel.zig").ParallelPool;

pub const TreewidthConfig = struct {
    /// Maximum allowed treewidth (`bag_size - 1`, max `11` for 2-bit packed `u32` keys).
    max_treewidth: u8 = 10,
    /// Maximum sparse DP states per bag before falling back with `error.StateBudgetExceeded`.
    max_bag_states: usize = 65_536,
    /// Optional thread pool for deterministic level-synchronous parallel sub-tree bag DP.
    pool: ?*ParallelPool = null,
};

pub const TreewidthError = extract_mod.ExtractError || error{
    /// Primal graph treewidth exceeds `config.max_treewidth`.
    TreewidthExceeded,
    /// Sparse bag DP exceeded `config.max_bag_states`.
    StateBudgetExceeded,
};

const invalid_u32: u32 = std.math.maxInt(u32);

const HeapItem = struct {
    score: u64,
    v: u32,
};

const MinHeap = struct {
    items: std.ArrayList(HeapItem) = .empty,

    fn deinit(self: *MinHeap, allocator: Allocator) void {
        self.items.deinit(allocator);
    }

    fn push(self: *MinHeap, allocator: Allocator, item: HeapItem) Allocator.Error!void {
        try self.items.append(allocator, item);
        var i = self.items.items.len - 1;
        while (i > 0) {
            const p = (i - 1) >> 1;
            if (self.items.items[p].score <= self.items.items[i].score) break;
            std.mem.swap(HeapItem, &self.items.items[p], &self.items.items[i]);
            i = p;
        }
    }

    fn pop(self: *MinHeap) ?HeapItem {
        if (self.items.items.len == 0) return null;
        const top = self.items.items[0];
        const last = self.items.pop().?;
        if (self.items.items.len > 0) {
            self.items.items[0] = last;
            var i: usize = 0;
            const len = self.items.items.len;
            while (true) {
                const l = (i << 1) + 1;
                const r = l + 1;
                var smallest = i;
                if (l < len and self.items.items[l].score < self.items.items[smallest].score) smallest = l;
                if (r < len and self.items.items[r].score < self.items.items[smallest].score) smallest = r;
                if (smallest == i) break;
                std.mem.swap(HeapItem, &self.items.items[i], &self.items.items[smallest]);
                i = smallest;
            }
        }
        return top;
    }
};

const TraceRef = packed struct(u64) {
    bag: u32,
    idx: u32,

    const empty: TraceRef = .{ .bag = invalid_u32, .idx = 0 };
};

const TraceNode = union(enum) {
    merge: struct { left: TraceRef, right: TraceRef },
    decide: struct { prev: TraceRef, u: u32, node_idx: u32 },
};

const DpEntry = struct {
    cost: f64,
    trace: TraceRef,
};

const BagTable = std.AutoArrayHashMapUnmanaged(u32, DpEntry);

inline fn getState(key: u32, pos: usize) u2 {
    return @truncate(key >> @as(u5, @intCast(pos * 2)));
}

inline fn setState(key: u32, pos: usize, st: u2) u32 {
    const sh: u5 = @intCast(pos * 2);
    return (key & ~(@as(u32, 3) << sh)) | (@as(u32, st) << sh);
}

const Cand = struct {
    u: u32,
    node_idx: u32,
    cost: f64,
    ch_start: u32,
    ch_len: u16,
};

fn solveSingleBag(
    allocator: Allocator,
    t: usize,
    bverts: []const u32,
    child_list: []const u32,
    cands: []const Cand,
    ch_pool: []const u32,
    is_root_t: bool,
    max_bag_states: usize,
    proj_tables: []BagTable,
    proj_verts: [][]u32,
    bag_traces: []std.ArrayList(TraceNode),
    cur_dp: *BagTable,
    next_dp: *BagTable,
    peak_out: *usize,
) TreewidthError!void {
    const bsize = bverts.len;
    const t_u32: u32 = @intCast(t);

    cur_dp.clearRetainingCapacity();
    try cur_dp.put(allocator, 0, .{ .cost = 0.0, .trace = TraceRef.empty });

    // 4a. Merge every child bag's projected table (`B_c \ {c} subseteq B_t`) into `cur_dp`!
    for (child_list) |c| {
        const cverts = proj_verts[c];
        var c_to_t: [16]u8 = undefined;
        for (cverts, 0..) |cv, ci| {
            const pos = std.mem.indexOfScalar(u32, bverts, cv).?;
            c_to_t[ci] = @intCast(pos);
        }

        const l_keys = cur_dp.keys();
        const l_vals = cur_dp.values();
        const r_keys = proj_tables[c].keys();
        const r_vals = proj_tables[c].values();

        next_dp.clearRetainingCapacity();
        for (l_keys, l_vals) |kl, vl| {
            for (r_keys, r_vals) |kr, vr| {
                var combined = kl;
                var valid = true;
                for (0..cverts.len) |ci| {
                    const sr = getState(kr, ci);
                    if (sr == 0) continue;
                    const tpos: usize = c_to_t[ci];
                    const sl = getState(kl, tpos);
                    if (sl == 2 and sr == 2) {
                        valid = false;
                        break;
                    }
                    const merged: u2 = if (sl == 2 or sr == 2) 2 else 1;
                    combined = setState(combined, tpos, merged);
                }
                if (!valid) continue;
                const ncost = vl.cost + vr.cost;
                const gop = try next_dp.getOrPut(allocator, combined);
                if (!gop.found_existing or ncost + 1e-12 < gop.value_ptr.cost) {
                    const tidx: u32 = @intCast(bag_traces[t].items.len);
                    try bag_traces[t].append(allocator, .{ .merge = .{ .left = vl.trace, .right = vr.trace } });
                    gop.value_ptr.* = .{ .cost = ncost, .trace = .{ .bag = t_u32, .idx = tidx } };
                }
                if (next_dp.count() > max_bag_states) return error.StateBudgetExceeded;
            }
        }

        std.mem.swap(BagTable, cur_dp, next_dp);
        if (cur_dp.count() > peak_out.*) peak_out.* = cur_dp.count();
    }

    // 4b. Expand all candidates whose unique home bag is `t` until fixpoint!
    if (cands.len > 0) {
        const MappedCand = struct {
            u: u32,
            u_pos: u8,
            node_idx: u32,
            cost: f64,
            ch_pos: [16]u8 = undefined,
            ch_len: u8 = 0,
        };
        var stack_mc: [32]MappedCand = undefined;
        const heap_mc: ?[]MappedCand = if (cands.len > stack_mc.len)
            try allocator.alloc(MappedCand, cands.len)
        else
            null;
        defer if (heap_mc) |hm| allocator.free(hm);
        const mcands = if (heap_mc) |hm| hm else stack_mc[0..cands.len];

        for (cands, 0..) |cand, mi| {
            var mc = MappedCand{
                .u = cand.u,
                .u_pos = @intCast(std.mem.indexOfScalar(u32, bverts, cand.u).?),
                .node_idx = cand.node_idx,
                .cost = cand.cost,
            };
            const chs = ch_pool[cand.ch_start .. cand.ch_start + cand.ch_len];
            mc.ch_len = @intCast(@min(chs.len, 16));
            for (chs[0..mc.ch_len], 0..) |cv, ci| {
                mc.ch_pos[ci] = @intCast(std.mem.indexOfScalar(u32, bverts, cv).?);
            }
            mcands[mi] = mc;
        }

        // Dense insertion-order sweep over `cur_dp` until fixpoint (no snapshot alloc needed!).
        for (0..bsize + 1) |_| {
            var improved = false;
            const cur_count = cur_dp.count();
            var si: usize = 0;
            while (si < cur_count) : (si += 1) {
                const k = cur_dp.keys()[si];
                const v = cur_dp.values()[si];
                for (mcands) |mc| {
                    const su = getState(k, mc.u_pos);
                    if (su == 2) continue;
                    var nk = setState(k, mc.u_pos, 2);
                    for (mc.ch_pos[0..mc.ch_len]) |cp| {
                        if (getState(nk, cp) == 0) nk = setState(nk, cp, 1);
                    }
                    const ncost = v.cost + mc.cost;
                    const gop = try cur_dp.getOrPut(allocator, nk);
                    if (!gop.found_existing or ncost + 1e-12 < gop.value_ptr.cost) {
                        const tidx: u32 = @intCast(bag_traces[t].items.len);
                        try bag_traces[t].append(allocator, .{ .decide = .{
                            .prev = v.trace,
                            .u = mc.u,
                            .node_idx = mc.node_idx,
                        } });
                        gop.value_ptr.* = .{ .cost = ncost, .trace = .{ .bag = t_u32, .idx = tidx } };
                        improved = true;
                    }
                    if (cur_dp.count() > max_bag_states) return error.StateBudgetExceeded;
                }
            }
            if (cur_dp.count() > peak_out.*) peak_out.* = cur_dp.count();
            if (!improved) break;
        }
    }

    // 4c. Forget vertex `t`: enforce root constraint & forbid unresolved `need_node`!
    const t_pos = std.mem.indexOfScalar(u32, bverts, t_u32).?;
    const p_len = bsize - 1;
    if (p_len > 0) {
        const pv = try allocator.alloc(u32, p_len);
        var w: usize = 0;
        for (bverts, 0..) |bv, bi| {
            if (bi != t_pos) {
                pv[w] = bv;
                w += 1;
            }
        }
        proj_verts[t] = pv;
    }

    const f_keys = cur_dp.keys();
    const f_vals = cur_dp.values();
    for (f_keys, f_vals) |k, ev| {
        const st_t = getState(k, t_pos);
        if (is_root_t) {
            if (st_t != 2) continue;
        } else {
            if (st_t == 1) continue;
        }
        var pk: u32 = 0;
        var pw: usize = 0;
        for (0..bsize) |bi| {
            if (bi == t_pos) continue;
            pk = setState(pk, pw, getState(k, bi));
            pw += 1;
        }
        const gop = try proj_tables[t].getOrPut(allocator, pk);
        if (!gop.found_existing or ev.cost + 1e-12 < gop.value_ptr.cost) {
            gop.value_ptr.* = ev;
        }
    }
}

/// Exact Treewidth DP Multi-Root Shared-Cost DAG Extractor.
pub fn TreewidthDagExtractor(
    comptime Language: type,
    comptime Analysis: type,
    comptime CostFn: type,
) type {
    return struct {
        const Self = @This();
        const EG = egraph_mod.EGraph(Language, Analysis);

        pub const Result = struct {
            dag: lang_mod.DagExpr(Language),
            cost: f64,
            treewidth: usize,
            bags_processed: usize,
            max_bag_states: usize,
            shared_classes: usize,
            is_exact: bool = true,

            pub fn deinit(self: *Result, allocator: Allocator) void {
                self.dag.deinit(allocator);
                self.* = undefined;
            }
        };

        allocator: Allocator,
        egraph: *const EG,
        cost_fn: *const CostFn,
        config: TreewidthConfig,

        pub fn init(
            allocator: Allocator,
            egraph: *const EG,
            cost_fn: *const CostFn,
            config: TreewidthConfig,
        ) Self {
            return .{
                .allocator = allocator,
                .egraph = egraph,
                .cost_fn = cost_fn,
                .config = config,
            };
        }

        inline fn nodeCostF64(self: *const Self, node: *const Language) f64 {
            const raw = self.cost_fn.nodeCost(node);
            return switch (@typeInfo(@TypeOf(raw))) {
                .int => @floatFromInt(raw),
                .float => @floatCast(raw),
                else => 0.0,
            };
        }

        fn computeVertexScore(
            adj: []const std.ArrayList(u32),
            eliminated: []const bool,
            v: usize,
            max_tw: usize,
        ) u64 {
            var stack_nbrs: [16]u32 = undefined;
            var deg: usize = 0;
            for (adj[v].items) |nb| {
                if (!eliminated[nb]) {
                    if (deg < stack_nbrs.len) stack_nbrs[deg] = nb;
                    deg += 1;
                }
            }
            if (deg <= 1) {
                return (@as(u64, @intCast(deg)) << 24) | @as(u64, @intCast(v));
            }
            if (deg > max_tw) {
                // Defer high-degree vertices behind all bounded-degree candidates!
                const capped_deg: u64 = @min(deg, 0xFFFF);
                return (@as(u64, 0xFF_FFFF) << 40) | (capped_deg << 24) | @as(u64, @intCast(v));
            }
            const nbrs = stack_nbrs[0..deg];
            var fill: u64 = 0;
            for (nbrs, 0..) |a, ai| {
                for (nbrs[ai + 1 ..]) |b| {
                    if (std.mem.indexOfScalar(u32, adj[a].items, b) == null) fill += 1;
                }
            }
            return (fill << 40) | (@as(u64, @intCast(deg)) << 24) | @as(u64, @intCast(v));
        }

        pub fn extract(self: *const Self, roots: []const Id) TreewidthError!Result {
            if (!self.egraph.clean) return error.EGraphNotClean;
            if (roots.len == 0) return error.NoAcyclicExtraction;
            const out_alloc = self.allocator;
            var scratch_arena = std.heap.ArenaAllocator.init(out_alloc);
            defer scratch_arena.deinit();
            const allocator = scratch_arena.allocator();
            const max_tw: usize = @min(self.config.max_treewidth, 11);

            const class_ids = self.egraph.classIds();
            const class_values = self.egraph.classValues();
            const total_classes = class_ids.len;

            // Step 1: Dense BFS from `roots` to collect reachable classes.
            const slot_to_local = try allocator.alloc(u32, total_classes);
            defer allocator.free(slot_to_local);
            @memset(slot_to_local, invalid_u32);

            var local_to_slot: std.ArrayList(usize) = .empty;
            defer local_to_slot.deinit(allocator);

            const local_roots = try allocator.alloc(usize, roots.len);
            defer allocator.free(local_roots);

            for (roots, 0..) |rid, ri| {
                const slot = self.egraph.classSlot(rid) orelse return error.NoAcyclicExtraction;
                if (slot_to_local[slot] == invalid_u32) {
                    slot_to_local[slot] = @intCast(local_to_slot.items.len);
                    try local_to_slot.append(allocator, slot);
                }
                local_roots[ri] = @intCast(slot_to_local[slot]);
            }

            var bfs_i: usize = 0;
            while (bfs_i < local_to_slot.items.len) : (bfs_i += 1) {
                const slot = local_to_slot.items[bfs_i];
                for (class_values[slot].nodes.items) |*node| {
                    for (node.children()) |c| {
                        const cs = self.egraph.classSlot(c) orelse continue;
                        if (slot_to_local[cs] == invalid_u32) {
                            slot_to_local[cs] = @intCast(local_to_slot.items.len);
                            try local_to_slot.append(allocator, cs);
                        }
                    }
                }
            }

            const n = local_to_slot.items.len;
            const is_root = try allocator.alloc(bool, n);
            defer allocator.free(is_root);
            @memset(is_root, false);
            for (local_roots) |r| is_root[r] = true;

            var ch_pool: std.ArrayList(u32) = .empty;
            defer ch_pool.deinit(allocator);
            const cands_by_u = try allocator.alloc(std.ArrayList(Cand), n);
            for (cands_by_u) |*cl| cl.* = .empty;
            defer {
                for (cands_by_u) |*cl| cl.deinit(allocator);
                allocator.free(cands_by_u);
            }

            for (0..n) |u| {
                const slot = local_to_slot.items[u];
                for (class_values[slot].nodes.items, 0..) |*node, ni| {
                    const cost = self.nodeCostF64(node);
                    if (!std.math.isFinite(cost)) continue;
                    const ch_start: u32 = @intCast(ch_pool.items.len);
                    var self_loop = false;
                    for (node.children()) |c| {
                        const cs = self.egraph.classSlot(c) orelse {
                            self_loop = true;
                            break;
                        };
                        const v: u32 = slot_to_local[cs];
                        if (v == u) {
                            self_loop = true;
                            break;
                        }
                        if (std.mem.indexOfScalar(u32, ch_pool.items[ch_start..], v) == null) {
                            try ch_pool.append(allocator, v);
                        }
                    }
                    if (self_loop) {
                        ch_pool.shrinkRetainingCapacity(ch_start);
                        continue;
                    }
                    try cands_by_u[u].append(allocator, .{
                        .u = @intCast(u),
                        .node_idx = @intCast(ni),
                        .cost = cost,
                        .ch_start = ch_start,
                        .ch_len = @intCast(ch_pool.items.len - ch_start),
                    });
                }
                if (cands_by_u[u].items.len == 0 and is_root[u]) return error.NoAcyclicExtraction;
            }

            // Sound dominance pruning: drop `ci` if `cj` has `cj.cost <= ci.cost` and `children(cj) subseteq children(ci)`.
            for (0..n) |u| {
                const items = cands_by_u[u].items;
                if (items.len <= 1) continue;
                var w: usize = 0;
                for (items, 0..) |ci, i| {
                    const ci_chs = ch_pool.items[ci.ch_start .. ci.ch_start + ci.ch_len];
                    var dom = false;
                    for (items, 0..) |cj, j| {
                        if (i == j) continue;
                        if (cj.cost > ci.cost + 1e-12) continue;
                        if (@abs(cj.cost - ci.cost) <= 1e-12 and cj.node_idx > ci.node_idx) continue;
                        const cj_chs = ch_pool.items[cj.ch_start .. cj.ch_start + cj.ch_len];
                        var sub = true;
                        for (cj_chs) |cv| {
                            if (std.mem.indexOfScalar(u32, ci_chs, cv) == null) {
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
                    }
                }
                cands_by_u[u].shrinkRetainingCapacity(w);
            }

            // Step 2: Build Undirected Primal Graph `G_primal` (cliquify `{u} U chs` per candidate).
            const adj = try allocator.alloc(std.ArrayList(u32), n);
            for (adj) |*al| al.* = .empty;
            defer {
                for (adj) |*al| al.deinit(allocator);
                allocator.free(adj);
            }

            const addUndirEdge = struct {
                fn f(gpa: Allocator, g: []std.ArrayList(u32), a: u32, b: u32) Allocator.Error!void {
                    if (a == b) return;
                    if (std.mem.indexOfScalar(u32, g[a].items, b) == null) {
                        try g[a].append(gpa, b);
                    }
                    if (std.mem.indexOfScalar(u32, g[b].items, a) == null) {
                        try g[b].append(gpa, a);
                    }
                }
            }.f;

            for (0..n) |u| {
                const u32_u: u32 = @intCast(u);
                for (cands_by_u[u].items) |cand| {
                    const chs = ch_pool.items[cand.ch_start .. cand.ch_start + cand.ch_len];
                    for (chs, 0..) |v, idx| {
                        try addUndirEdge(allocator, adj, u32_u, v);
                        for (chs[idx + 1 ..]) |w| {
                            try addUndirEdge(allocator, adj, v, w);
                        }
                    }
                }
            }

            // Step 3: Heap-Accelerated Incremental Min-Fill Elimination (`O(N * tw^3 + N log N)`)!
            const eliminated = try allocator.alloc(bool, n);
            defer allocator.free(eliminated);
            @memset(eliminated, false);

            const elim_order = try allocator.alloc(u32, n);
            defer allocator.free(elim_order);
            const order_to_v = try allocator.alloc(u32, n);
            defer allocator.free(order_to_v);

            const bag_verts = try allocator.alloc(std.ArrayList(u32), n);
            for (bag_verts) |*bv| bv.* = .empty;
            defer {
                for (bag_verts) |*bv| bv.deinit(allocator);
                allocator.free(bag_verts);
            }

            const cur_score = try allocator.alloc(u64, n);
            defer allocator.free(cur_score);
            const dirty_stamp = try allocator.alloc(u32, n);
            defer allocator.free(dirty_stamp);
            @memset(dirty_stamp, 0);

            var heap = MinHeap{};
            defer heap.deinit(allocator);
            try heap.items.ensureTotalCapacity(allocator, n * 2);

            for (0..n) |v| {
                const sc = computeVertexScore(adj, eliminated, v, max_tw);
                cur_score[v] = sc;
                try heap.push(allocator, .{ .score = sc, .v = @intCast(v) });
            }

            var live_nbrs: std.ArrayList(u32) = .empty;
            defer live_nbrs.deinit(allocator);

            var actual_tw: usize = 0;
            for (0..n) |step| {
                var best_v: usize = 0;
                while (heap.pop()) |top| {
                    const v: usize = top.v;
                    if (!eliminated[v] and top.score == cur_score[v]) {
                        best_v = v;
                        break;
                    }
                }

                live_nbrs.clearRetainingCapacity();
                for (adj[best_v].items) |nb| {
                    if (!eliminated[nb]) try live_nbrs.append(allocator, nb);
                }
                if (live_nbrs.items.len > max_tw) return error.TreewidthExceeded;
                if (live_nbrs.items.len > actual_tw) actual_tw = live_nbrs.items.len;

                try bag_verts[best_v].ensureTotalCapacity(allocator, live_nbrs.items.len + 1);
                bag_verts[best_v].appendAssumeCapacity(@intCast(best_v));
                bag_verts[best_v].appendSliceAssumeCapacity(live_nbrs.items);
                std.mem.sort(u32, bag_verts[best_v].items, {}, std.sort.asc(u32));

                // Triangulate: make `live_nbrs` a clique!
                for (live_nbrs.items, 0..) |a, ai| {
                    for (live_nbrs.items[ai + 1 ..]) |b| {
                        try addUndirEdge(allocator, adj, a, b);
                    }
                }

                eliminated[best_v] = true;
                elim_order[best_v] = @intCast(step);
                order_to_v[step] = @intCast(best_v);

                // Incrementally update Min-Fill scores ONLY for `live_nbrs` and their live neighbors!
                const stamp: u32 = @intCast(step + 1);
                for (live_nbrs.items) |a| {
                    if (dirty_stamp[a] != stamp) {
                        dirty_stamp[a] = stamp;
                        const sc = computeVertexScore(adj, eliminated, a, max_tw);
                        if (sc != cur_score[a]) {
                            cur_score[a] = sc;
                            try heap.push(allocator, .{ .score = sc, .v = a });
                        }
                    }
                    for (adj[a].items) |nb| {
                        if (!eliminated[nb] and dirty_stamp[nb] != stamp) {
                            dirty_stamp[nb] = stamp;
                            const sc = computeVertexScore(adj, eliminated, nb, max_tw);
                            if (sc != cur_score[nb]) {
                                cur_score[nb] = sc;
                                try heap.push(allocator, .{ .score = sc, .v = nb });
                            }
                        }
                    }
                }
            }

            // Build Elimination Tree parent/children links (`parent[v] = argmin_{nb in B_v \ {v}} elim_order[nb]`).
            const parent_bag = try allocator.alloc(u32, n);
            defer allocator.free(parent_bag);
            @memset(parent_bag, invalid_u32);

            const child_bags = try allocator.alloc(std.ArrayList(u32), n);
            for (child_bags) |*cb| cb.* = .empty;
            defer {
                for (child_bags) |*cb| cb.deinit(allocator);
                allocator.free(child_bags);
            }

            for (0..n) |v| {
                var p: u32 = invalid_u32;
                var p_ord: u32 = invalid_u32;
                for (bag_verts[v].items) |x| {
                    if (x == v) continue;
                    if (elim_order[x] < p_ord) {
                        p_ord = elim_order[x];
                        p = x;
                    }
                }
                parent_bag[v] = p;
                if (p != invalid_u32) {
                    try child_bags[p].append(allocator, @intCast(v));
                }
            }
            // Deterministic child ordering per bag (`1T == 4T == 8T`)!
            for (child_bags) |*cb| {
                if (cb.items.len > 1) std.mem.sort(u32, cb.items, {}, std.sort.asc(u32));
            }

            // Assign every candidate `(u, cand)` to its UNIQUE home bag `w = argmin_{x in {u} U chs} elim_order[x]`.
            const bag_cands = try allocator.alloc(std.ArrayList(Cand), n);
            for (bag_cands) |*bc| bc.* = .empty;
            defer {
                for (bag_cands) |*bc| bc.deinit(allocator);
                allocator.free(bag_cands);
            }

            for (0..n) |u| {
                for (cands_by_u[u].items) |cand| {
                    var home: u32 = @intCast(u);
                    var home_ord: u32 = elim_order[u];
                    for (ch_pool.items[cand.ch_start .. cand.ch_start + cand.ch_len]) |v| {
                        if (elim_order[v] < home_ord) {
                            home_ord = elim_order[v];
                            home = v;
                        }
                    }
                    try bag_cands[home].append(allocator, cand);
                }
            }

            // Step 4: Compact Sparse 3-State Bottom-Up Bag DP with Coarse Subtree Parallelism
            // & Zero-Contention Per-Worker `ArenaAllocator`s!
            const best_choice = try allocator.alloc(?u32, n);
            defer allocator.free(best_choice);
            @memset(best_choice, null);

            var peak_bag_states: usize = 0;

            {
                var dp_arena = std.heap.ArenaAllocator.init(allocator);
                defer dp_arena.deinit();
                const dp_alloc = dp_arena.allocator();

                const bag_traces = try dp_alloc.alloc(std.ArrayList(TraceNode), n);
                for (bag_traces) |*bt| bt.* = .empty;
                const proj_tables = try dp_alloc.alloc(BagTable, n);
                for (proj_tables) |*pt| pt.* = .{};
                const proj_verts = try dp_alloc.alloc([]u32, n);
                @memset(proj_verts, &.{});

                // Compute elimination-tree roots & optional parallel disjoint subtree roots!
                var tree_roots: std.ArrayList(u32) = .empty;
                for (0..n) |v| {
                    if (parent_bag[v] == invalid_u32) try tree_roots.append(dp_alloc, @intCast(v));
                }

                var par_subtrees: std.ArrayList(u32) = .empty;
                var spine_nodes: std.ArrayList(u32) = .empty;

                const can_parallelize = if (self.config.pool) |pool| pool.num_workers > 1 else false;
                if (can_parallelize) {
                    if (tree_roots.items.len >= 2) {
                        try par_subtrees.appendSlice(dp_alloc, tree_roots.items);
                    } else if (tree_roots.items.len == 1) {
                        var cur_r = tree_roots.items[0];
                        while (child_bags[cur_r].items.len == 1) {
                            try spine_nodes.append(dp_alloc, cur_r);
                            cur_r = child_bags[cur_r].items[0];
                        }
                        if (child_bags[cur_r].items.len >= 2) {
                            try spine_nodes.append(dp_alloc, cur_r);
                            try par_subtrees.appendSlice(dp_alloc, child_bags[cur_r].items);
                        } else {
                            spine_nodes.clearRetainingCapacity();
                        }
                    }
                }

                const SubtreeSolver = struct {
                    fn solveSubtreePostOrder(
                        w_alloc: Allocator,
                        sub_root: u32,
                        bag_verts_: []const std.ArrayList(u32),
                        child_bags_: []const std.ArrayList(u32),
                        bag_cands_: []const std.ArrayList(Cand),
                        ch_pool_: []const u32,
                        is_root_: []const bool,
                        max_bag_states_: usize,
                        proj_tables_: []BagTable,
                        proj_verts_: [][]u32,
                        bag_traces_: []std.ArrayList(TraceNode),
                        w_cur: *BagTable,
                        w_next: *BagTable,
                        local_peak: *usize,
                    ) TreewidthError!void {
                        const Frame = struct { v: u32, expanded: bool };
                        var stack: std.ArrayList(Frame) = .empty;
                        try stack.append(w_alloc, .{ .v = sub_root, .expanded = false });

                        while (stack.pop()) |fr| {
                            const t: usize = fr.v;
                            if (!fr.expanded and child_bags_[t].items.len > 0) {
                                try stack.append(w_alloc, .{ .v = fr.v, .expanded = true });
                                var ci: usize = child_bags_[t].items.len;
                                while (ci > 0) {
                                    ci -= 1;
                                    try stack.append(w_alloc, .{ .v = child_bags_[t].items[ci], .expanded = false });
                                }
                                continue;
                            }
                            try solveSingleBag(
                                w_alloc,
                                t,
                                bag_verts_[t].items,
                                child_bags_[t].items,
                                bag_cands_[t].items,
                                ch_pool_,
                                is_root_[t],
                                max_bag_states_,
                                proj_tables_,
                                proj_verts_,
                                bag_traces_,
                                w_cur,
                                w_next,
                                local_peak,
                            );
                        }
                    }
                };

                // Per-worker arenas backed directly by thread-safe `out_alloc` (zero shared arena contention!)
                var worker_arenas: []std.heap.ArenaAllocator = &.{};
                defer {
                    for (worker_arenas) |*wa| wa.deinit();
                    if (worker_arenas.len > 0) out_alloc.free(worker_arenas);
                }

                if (can_parallelize and par_subtrees.items.len >= 2) {
                    const pool = self.config.pool.?;
                    const n_workers = @min(pool.num_workers, par_subtrees.items.len);
                    worker_arenas = try out_alloc.alloc(std.heap.ArenaAllocator, n_workers);
                    for (worker_arenas) |*wa| wa.* = std.heap.ArenaAllocator.init(out_alloc);

                    const worker_errs = try dp_alloc.alloc(?TreewidthError, n_workers);
                    @memset(worker_errs, null);
                    const worker_peaks = try dp_alloc.alloc(usize, n_workers);
                    @memset(worker_peaks, 0);

                    const ParCtx = struct {
                        arenas: []std.heap.ArenaAllocator,
                        subtrees: []const u32,
                        n_workers: usize,
                        bag_verts: []const std.ArrayList(u32),
                        child_bags: []const std.ArrayList(u32),
                        bag_cands: []const std.ArrayList(Cand),
                        ch_pool: []const u32,
                        is_root: []const bool,
                        max_bag_states: usize,
                        proj_tables: []BagTable,
                        proj_verts: [][]u32,
                        bag_traces: []std.ArrayList(TraceNode),
                        worker_errs: []?TreewidthError,
                        worker_peaks: []usize,

                        fn run(raw: *anyopaque, tid: usize, _: usize) void {
                            const ctx: *@This() = @ptrCast(@alignCast(raw));
                            if (tid >= ctx.n_workers) return;
                            const w_alloc = ctx.arenas[tid].allocator();
                            var w_cur: BagTable = .{};
                            var w_next: BagTable = .{};
                            var local_peak: usize = 0;

                            var idx = tid;
                            while (idx < ctx.subtrees.len) : (idx += ctx.n_workers) {
                                SubtreeSolver.solveSubtreePostOrder(
                                    w_alloc,
                                    ctx.subtrees[idx],
                                    ctx.bag_verts,
                                    ctx.child_bags,
                                    ctx.bag_cands,
                                    ctx.ch_pool,
                                    ctx.is_root,
                                    ctx.max_bag_states,
                                    ctx.proj_tables,
                                    ctx.proj_verts,
                                    ctx.bag_traces,
                                    &w_cur,
                                    &w_next,
                                    &local_peak,
                                ) catch |err| {
                                    ctx.worker_errs[tid] = err;
                                    return;
                                };
                            }
                            ctx.worker_peaks[tid] = local_peak;
                        }
                    };

                    var pctx = ParCtx{
                        .arenas = worker_arenas,
                        .subtrees = par_subtrees.items,
                        .n_workers = n_workers,
                        .bag_verts = bag_verts,
                        .child_bags = child_bags,
                        .bag_cands = bag_cands,
                        .ch_pool = ch_pool.items,
                        .is_root = is_root,
                        .max_bag_states = self.config.max_bag_states,
                        .proj_tables = proj_tables,
                        .proj_verts = proj_verts,
                        .bag_traces = bag_traces,
                        .worker_errs = worker_errs,
                        .worker_peaks = worker_peaks,
                    };
                    pool.dispatch(&pctx, ParCtx.run);

                    for (worker_errs) |maybe_e| {
                        if (maybe_e) |e| return e;
                    }
                    for (worker_peaks) |wp| {
                        if (wp > peak_bag_states) peak_bag_states = wp;
                    }

                    if (spine_nodes.items.len > 0) {
                        var s_cur: BagTable = .{};
                        var s_next: BagTable = .{};
                        var si: usize = spine_nodes.items.len;
                        while (si > 0) {
                            si -= 1;
                            const t: usize = spine_nodes.items[si];
                            try solveSingleBag(
                                dp_alloc,
                                t,
                                bag_verts[t].items,
                                child_bags[t].items,
                                bag_cands[t].items,
                                ch_pool.items,
                                is_root[t],
                                self.config.max_bag_states,
                                proj_tables,
                                proj_verts,
                                bag_traces,
                                &s_cur,
                                &s_next,
                                &peak_bag_states,
                            );
                        }
                    }
                } else {
                    var serial_cur: BagTable = .{};
                    var serial_next: BagTable = .{};
                    for (0..n) |step| {
                        const t: usize = order_to_v[step];
                        try solveSingleBag(
                            dp_alloc,
                            t,
                            bag_verts[t].items,
                            child_bags[t].items,
                            bag_cands[t].items,
                            ch_pool.items,
                            is_root[t],
                            self.config.max_bag_states,
                            proj_tables,
                            proj_verts,
                            bag_traces,
                            &serial_cur,
                            &serial_next,
                            &peak_bag_states,
                        );
                    }
                }

                // Step 5: Collect optimal choices from all elimination-tree root bags!
                const Walker = struct {
                    traces: []const std.ArrayList(TraceNode),
                    choices: []?u32,

                    fn walk(w: @This(), ref: TraceRef) void {
                        if (ref.bag == invalid_u32) return;
                        switch (w.traces[ref.bag].items[ref.idx]) {
                            .merge => |m| {
                                w.walk(m.left);
                                w.walk(m.right);
                            },
                            .decide => |d| {
                                w.walk(d.prev);
                                w.choices[d.u] = d.node_idx;
                            },
                        }
                    }
                };
                const walker = Walker{ .traces = bag_traces, .choices = best_choice };

                for (tree_roots.items) |v| {
                    const entry = proj_tables[v].get(0) orelse return error.NoAcyclicExtraction;
                    walker.walk(entry.trace);
                }
            }

            // Step 6: Emit compact topological `DagExpr(Language)` on caller's `out_alloc`!
            var dag = lang_mod.DagExpr(Language){};
            errdefer dag.deinit(out_alloc);

            const emitted = try allocator.alloc(?Id, n);
            defer allocator.free(emitted);
            @memset(emitted, null);
            const visiting = try allocator.alloc(u8, n);
            defer allocator.free(visiting);
            @memset(visiting, 0);

            const Emitter = struct {
                allocator: Allocator,
                egraph: *const EG,
                class_ids: []const Id,
                class_values: []const EG.EClass,
                local_to_slot: []const usize,
                slot_to_local: []const u32,
                best_choice: []const ?u32,
                emitted: []?Id,
                visiting: []u8,
                dag: *lang_mod.DagExpr(Language),

                fn emit(em: *@This(), u: usize) extract_mod.ExtractError!Id {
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
                .allocator = out_alloc,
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
            try dag.roots.ensureTotalCapacity(out_alloc, local_roots.len);
            for (local_roots) |r| {
                const rid = try emitter.emit(r);
                dag.roots.appendAssumeCapacity(rid);
            }

            var verified_cost: f64 = 0.0;
            for (dag.eclass_ids.items) |cid| {
                const slot = self.egraph.classSlot(cid).?;
                const u: usize = @intCast(slot_to_local[slot]);
                const ni = best_choice[u].?;
                verified_cost += self.nodeCostF64(&class_values[slot].nodes.items[ni]);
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

            return .{
                .dag = dag,
                .cost = verified_cost,
                .treewidth = actual_tw,
                .bags_processed = n,
                .max_bag_states = peak_bag_states,
                .shared_classes = shared_classes,
                .is_exact = true,
            };
        }
    };
}

/// Top-level convenience helper for exact Min-Fill Treewidth DP multi-root DAG extraction.
pub fn extractTreewidthOptimal(
    comptime Language: type,
    comptime Analysis: type,
    comptime CostFn: type,
    allocator: Allocator,
    egraph: *const egraph_mod.EGraph(Language, Analysis),
    cost_fn: *const CostFn,
    roots: []const Id,
    config: TreewidthConfig,
) TreewidthError!TreewidthDagExtractor(Language, Analysis, CostFn).Result {
    const ext = TreewidthDagExtractor(Language, Analysis, CostFn).init(allocator, egraph, cost_fn, config);
    return ext.extract(roots);
}

/// Convenience helper for deterministic parallel level-synchronous Treewidth DP extraction over `ParallelPool`.
pub fn extractTreewidthOptimalParallel(
    comptime Language: type,
    comptime Analysis: type,
    comptime CostFn: type,
    allocator: Allocator,
    egraph: *const egraph_mod.EGraph(Language, Analysis),
    cost_fn: *const CostFn,
    roots: []const Id,
    pool: *ParallelPool,
    config: TreewidthConfig,
) TreewidthError!TreewidthDagExtractor(Language, Analysis, CostFn).Result {
    var cfg = config;
    cfg.pool = pool;
    const ext = TreewidthDagExtractor(Language, Analysis, CostFn).init(allocator, egraph, cost_fn, cfg);
    return ext.extract(roots);
}

/// Automatic hybrid exact DAG extractor: attempts polynomial-time `TreewidthDagExtractor`
/// (`tw <= tw_config.max_treewidth`) first, and seamlessly falls back to `OptimalDagExtractor`
/// (Mandatory-Cut + Lagrangian LP-Dual BnB) on high-treewidth or zero-cost cyclic graphs!
pub fn extractOptimalAuto(
    comptime Language: type,
    comptime Analysis: type,
    comptime CostFn: type,
    allocator: Allocator,
    egraph: *const egraph_mod.EGraph(Language, Analysis),
    cost_fn: *const CostFn,
    roots: []const Id,
    tw_config: TreewidthConfig,
    bnb_config: extract_mod.OptimalDagExtractorConfig,
) extract_mod.ExtractError!extract_mod.OptimalDagExtractor(Language, Analysis, CostFn).Result {
    if (extractTreewidthOptimal(Language, Analysis, CostFn, allocator, egraph, cost_fn, roots, tw_config)) |tw_res| {
        const Cost = CostFn.Cost;
        const conv_cost: Cost = switch (@typeInfo(Cost)) {
            .int => @intFromFloat(@round(tw_res.cost)),
            .float => @floatCast(tw_res.cost),
            else => @compileError("unsupported Cost type"),
        };
        return .{
            .dag = tw_res.dag,
            .cost = conv_cost,
            .is_exact = true,
            .states_explored = tw_res.max_bag_states,
            .nodes_pruned = 0,
            .shared_classes = tw_res.shared_classes,
            .cuts_solved = tw_res.bags_processed,
            .lower_bound = tw_res.cost,
            .optimality_gap_pct = 0.0,
        };
    } else |err| switch (err) {
        error.TreewidthExceeded, error.StateBudgetExceeded, error.CycleDetected => {
            return extract_mod.extractMultiRootOptimal(Language, Analysis, CostFn, allocator, egraph, cost_fn, roots, bnb_config);
        },
        else => |e| return e,
    }
}

/// Min-fill ordering for schedule/frontier solvers. This ordering only prioritizes
/// search: a wide graph never silently restricts the set of legal schedules.
pub const MinFillOrdering = struct {
    order: []u32,
    rank: []u32,
    treewidth: usize,

    pub fn deinit(self: *MinFillOrdering, allocator: Allocator) void {
        allocator.free(self.order);
        allocator.free(self.rank);
        self.* = undefined;
    }
};

pub fn minFillOrdering(
    out_allocator: Allocator,
    num_vertices: usize,
    edges: []const [2]u32,
) (Allocator.Error || error{InvalidGraph})!MinFillOrdering {
    if (num_vertices > 0xFF_FFFF) return error.InvalidGraph;
    var arena = std.heap.ArenaAllocator.init(out_allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const adj = try allocator.alloc(std.ArrayList(u32), num_vertices);
    for (adj) |*a| a.* = .empty;
    for (edges) |edge| {
        const a = edge[0];
        const b = edge[1];
        if (a >= num_vertices or b >= num_vertices) return error.InvalidGraph;
        if (a == b) continue;
        if (std.mem.indexOfScalar(u32, adj[a].items, b) == null) {
            try adj[a].append(allocator, b);
            try adj[b].append(allocator, a);
        }
    }
    const eliminated = try allocator.alloc(bool, num_vertices);
    const dirty = try allocator.alloc(bool, num_vertices);
    @memset(eliminated, false);
    const Score = struct {
        fn get(lists: []const std.ArrayList(u32), gone: []const bool, v: usize) u64 {
            var nbrs: [64]u32 = undefined;
            var degree: usize = 0;
            for (lists[v].items) |nb| {
                if (gone[nb]) continue;
                if (degree < nbrs.len) nbrs[degree] = nb;
                degree += 1;
            }
            var fill: u64 = 0;
            if (degree > nbrs.len) {
                fill = 0xFF_FFFF;
            } else {
                for (nbrs[0..degree], 0..) |a, i| {
                    for (nbrs[i + 1 .. degree]) |b| {
                        if (std.mem.indexOfScalar(u32, lists[a].items, b) == null) fill += 1;
                    }
                }
            }
            return (fill << 40) | (@as(u64, @intCast(@min(degree, 0xFFFF))) << 24) | @as(u64, @intCast(v));
        }
    };
    var heap = MinHeap{};
    for (0..num_vertices) |v| try heap.push(allocator, .{ .score = Score.get(adj, eliminated, v), .v = @intCast(v) });
    const order = try out_allocator.alloc(u32, num_vertices);
    errdefer out_allocator.free(order);
    const rank = try out_allocator.alloc(u32, num_vertices);
    errdefer out_allocator.free(rank);
    var nbrs: std.ArrayList(u32) = .empty;
    var width: usize = 0;
    for (0..num_vertices) |step| {
        var vertex: u32 = undefined;
        while (true) {
            const item = heap.pop() orelse return error.InvalidGraph;
            if (eliminated[item.v]) continue;
            const score = Score.get(adj, eliminated, item.v);
            if (score != item.score) {
                try heap.push(allocator, .{ .score = score, .v = item.v });
                continue;
            }
            vertex = item.v;
            break;
        }
        order[step] = vertex;
        rank[vertex] = @intCast(step);
        nbrs.clearRetainingCapacity();
        @memset(dirty, false);
        for (adj[vertex].items) |nb| {
            if (eliminated[nb]) continue;
            try nbrs.append(allocator, nb);
            dirty[nb] = true;
            for (adj[nb].items) |other| {
                if (!eliminated[other]) dirty[other] = true;
            }
        }
        width = @max(width, nbrs.items.len);
        for (nbrs.items, 0..) |a, i| {
            for (nbrs.items[i + 1 ..]) |b| {
                if (std.mem.indexOfScalar(u32, adj[a].items, b) == null) {
                    try adj[a].append(allocator, b);
                    try adj[b].append(allocator, a);
                }
            }
        }
        eliminated[vertex] = true;
        for (dirty, 0..) |changed, v| {
            if (changed and !eliminated[v]) {
                try heap.push(allocator, .{ .score = Score.get(adj, eliminated, v), .v = @intCast(v) });
            }
        }
    }
    return .{ .order = order, .rank = rank, .treewidth = width };
}
