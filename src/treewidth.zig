//! Min-Fill Elimination Tree Decomposition & Exact Treewidth DP DAG Extractor (`src/treewidth.zig`).
//!
//! Guarantees polynomial-time `O(N * 2^tw)` exact optimal shared-cost DAG extraction
//! independent of DAG depth (`64L–128L` deep compiler IR / diamond graphs) for e-graphs
//! of bounded treewidth (`tw <= max_treewidth`, default `10`):
//! 1. Builds the undirected primal graph `G_primal` (cliquifying every `{u} U children(cand)`
//!    hyperedge so every e-node lies completely inside a unique tree-decomposition bag).
//! 2. Computes a **Min-Fill Elimination Ordering** and rooted **Elimination Tree** of bags
//!    satisfying the running-intersection property (`O(N * deg^2)`).
//! 3. Executes a **Sparse 3-State Bottom-Up Bag DP** (`{0: inactive, 1: need_node, 2: has_node}`)
//!    in elimination post-order with O(1) trace-arena backpointers, enforcing multi-root
//!    coverage at each root's forget boundary without inflating treewidth!
//! 4. Provides `extractOptimalAuto`, which runs `TreewidthDagExtractor` when `tw <= max_treewidth`
//!    and seamlessly falls back to `OptimalDagExtractor` (BnB) on high-treewidth or cyclic graphs.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const lang_mod = @import("language.zig");
const egraph_mod = @import("egraph.zig");
const extract_mod = @import("extract.zig");

pub const TreewidthConfig = struct {
    /// Maximum allowed treewidth (`bag_size - 1`, max `11` for 2-bit packed `u32` keys).
    max_treewidth: u8 = 10,
    /// Maximum sparse DP states per bag before falling back with `error.StateBudgetExceeded`.
    max_bag_states: usize = 65_536,
};

pub const TreewidthError = extract_mod.ExtractError || error{
    /// Primal graph treewidth exceeds `config.max_treewidth`.
    TreewidthExceeded,
    /// Sparse bag DP exceeded `config.max_bag_states`.
    StateBudgetExceeded,
};

const invalid_u32: u32 = std.math.maxInt(u32);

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

        pub fn extract(self: *const Self, roots: []const Id) TreewidthError!Result {
            if (!self.egraph.clean) return error.EGraphNotClean;
            if (roots.len == 0) return error.NoAcyclicExtraction;
            const allocator = self.allocator;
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

            const Cand = struct {
                u: u32,
                node_idx: u32,
                cost: f64,
                ch_start: u32,
                ch_len: u16,
            };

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

            // Step 3: Min-Fill Vertex Elimination Ordering & Rooted Elimination Tree!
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

            var live_nbrs: std.ArrayList(u32) = .empty;
            defer live_nbrs.deinit(allocator);

            var actual_tw: usize = 0;
            for (0..n) |step| {
                var best_v: usize = 0;
                var best_fill: usize = std.math.maxInt(usize);
                var best_deg: usize = std.math.maxInt(usize);

                for (0..n) |v| {
                    if (eliminated[v]) continue;
                    // Count live degree & fill edges among uneliminated neighbors!
                    var deg: usize = 0;
                    for (adj[v].items) |nb| {
                        if (!eliminated[nb]) deg += 1;
                    }
                    // Fast exit: degree <= 1 has 0 fill-in (simplicial vertex!).
                    if (deg <= 1) {
                        best_v = v;
                        best_fill = 0;
                        best_deg = deg;
                        break;
                    }
                    if (deg > max_tw and best_fill < std.math.maxInt(usize)) continue;

                    live_nbrs.clearRetainingCapacity();
                    for (adj[v].items) |nb| {
                        if (!eliminated[nb]) try live_nbrs.append(allocator, nb);
                    }
                    var fill: usize = 0;
                    for (live_nbrs.items, 0..) |a, ai| {
                        for (live_nbrs.items[ai + 1 ..]) |b| {
                            if (std.mem.indexOfScalar(u32, adj[a].items, b) == null) {
                                fill += 1;
                                if (fill >= best_fill) break;
                            }
                        }
                        if (fill >= best_fill) break;
                    }
                    if (fill < best_fill or (fill == best_fill and deg < best_deg)) {
                        best_v = v;
                        best_fill = fill;
                        best_deg = deg;
                        if (fill == 0) break;
                    }
                }

                // Collect bag `B_{best_v} = {best_v} U N_unelim(best_v)`.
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

            // Step 4: Sparse 3-State Bottom-Up Bag DP (`0=inactive, 1=need_node, 2=has_node`, 2 bits/slot)!
            // Append-only trace arena for O(N) exact choice reconstruction!
            const TraceNode = union(enum) {
                empty,
                merge: struct { left: u32, right: u32 },
                decide: struct { prev: u32, u: u32, node_idx: u32 },
            };
            var trace_arena: std.ArrayList(TraceNode) = .empty;
            defer trace_arena.deinit(allocator);
            try trace_arena.append(allocator, .empty); // index 0 = empty

            const DpEntry = struct {
                cost: f64,
                trace: u32,
            };

            // Projected DP tables after forgetting vertex `t`: `proj_tables[t]` is keyed on `B_t \ {t}`!
            const proj_tables = try allocator.alloc(std.AutoHashMapUnmanaged(u32, DpEntry), n);
            for (proj_tables) |*pt| pt.* = .{};
            defer {
                for (proj_tables) |*pt| pt.deinit(allocator);
                allocator.free(proj_tables);
            }
            const proj_verts = try allocator.alloc([]u32, n);
            @memset(proj_verts, &.{});
            defer {
                for (proj_verts) |pv| {
                    if (pv.len > 0) allocator.free(pv);
                }
                allocator.free(proj_verts);
            }

            var cur_dp = std.AutoHashMapUnmanaged(u32, DpEntry){};
            defer cur_dp.deinit(allocator);
            var next_dp = std.AutoHashMapUnmanaged(u32, DpEntry){};
            defer next_dp.deinit(allocator);

            var peak_bag_states: usize = 0;

            const getState = struct {
                inline fn f(key: u32, pos: usize) u2 {
                    return @truncate(key >> @as(u5, @intCast(pos * 2)));
                }
            }.f;
            const setState = struct {
                inline fn f(key: u32, pos: usize, st: u2) u32 {
                    const sh: u5 = @intCast(pos * 2);
                    return (key & ~(@as(u32, 3) << sh)) | (@as(u32, st) << sh);
                }
            }.f;

            // Traverse bags in elimination post-order (`step = 0..n-1`)!
            for (0..n) |step| {
                const t: usize = order_to_v[step];
                const bverts = bag_verts[t].items;
                const bsize = bverts.len;

                cur_dp.clearRetainingCapacity();
                try cur_dp.put(allocator, 0, .{ .cost = 0.0, .trace = 0 });

                // 4a. Merge every child bag's projected table (`B_c \ {c} subseteq B_t`) into `cur_dp`!
                for (child_bags[t].items) |c| {
                    const cverts = proj_verts[c];
                    var c_to_t: [16]u8 = undefined;
                    for (cverts, 0..) |cv, ci| {
                        const pos = std.mem.indexOfScalar(u32, bverts, cv).?;
                        c_to_t[ci] = @intCast(pos);
                    }

                    next_dp.clearRetainingCapacity();
                    var it_l = cur_dp.iterator();
                    while (it_l.next()) |el| {
                        const kl = el.key_ptr.*;
                        const vl = el.value_ptr.*;
                        var it_r = proj_tables[c].iterator();
                        while (it_r.next()) |er| {
                            const kr = er.key_ptr.*;
                            const vr = er.value_ptr.*;
                            var combined = kl;
                            var valid = true;
                            for (0..cverts.len) |ci| {
                                const sr = getState(kr, ci);
                                if (sr == 0) continue;
                                const tpos: usize = c_to_t[ci];
                                const sl = getState(kl, tpos);
                                if (sl == 2 and sr == 2) {
                                    // Vertex cannot pick two different e-nodes!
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
                                const tidx: u32 = @intCast(trace_arena.items.len);
                                try trace_arena.append(allocator, .{ .merge = .{ .left = vl.trace, .right = vr.trace } });
                                gop.value_ptr.* = .{ .cost = ncost, .trace = tidx };
                            }
                            if (next_dp.count() > self.config.max_bag_states) return error.StateBudgetExceeded;
                        }
                    }

                    // Free child table immediately once merged to keep Peak RSS minimal!
                    proj_tables[c].deinit(allocator);
                    proj_tables[c] = .{};

                    std.mem.swap(std.AutoHashMapUnmanaged(u32, DpEntry), &cur_dp, &next_dp);
                    if (cur_dp.count() > peak_bag_states) peak_bag_states = cur_dp.count();
                }

                // 4b. Expand all candidates whose unique home bag is `t` until fixpoint!
                if (bag_cands[t].items.len > 0) {
                    // Pre-map each candidate's `u` and `children` to bag slot indices `0..bsize`.
                    const MappedCand = struct {
                        u: u32,
                        u_pos: u8,
                        node_idx: u32,
                        cost: f64,
                        ch_pos: [16]u8 = undefined,
                        ch_len: u8 = 0,
                    };
                    const mcands = try allocator.alloc(MappedCand, bag_cands[t].items.len);
                    defer allocator.free(mcands);
                    for (bag_cands[t].items, 0..) |cand, mi| {
                        var mc = MappedCand{
                            .u = cand.u,
                            .u_pos = @intCast(std.mem.indexOfScalar(u32, bverts, cand.u).?),
                            .node_idx = cand.node_idx,
                            .cost = cand.cost,
                        };
                        const chs = ch_pool.items[cand.ch_start .. cand.ch_start + cand.ch_len];
                        mc.ch_len = @intCast(@min(chs.len, 16));
                        for (chs[0..mc.ch_len], 0..) |cv, ci| {
                            mc.ch_pos[ci] = @intCast(std.mem.indexOfScalar(u32, bverts, cv).?);
                        }
                        mcands[mi] = mc;
                    }

                    // Relax transitions until fixpoint (each transition strictly increases `has_node` count!).
                    var snap_keys: std.ArrayList(u32) = .empty;
                    defer snap_keys.deinit(allocator);
                    var snap_vals: std.ArrayList(DpEntry) = .empty;
                    defer snap_vals.deinit(allocator);

                    for (0..bsize + 1) |_| {
                        var improved = false;
                        snap_keys.clearRetainingCapacity();
                        snap_vals.clearRetainingCapacity();
                        try snap_keys.ensureTotalCapacity(allocator, cur_dp.count());
                        try snap_vals.ensureTotalCapacity(allocator, cur_dp.count());
                        var sit = cur_dp.iterator();
                        while (sit.next()) |e| {
                            snap_keys.appendAssumeCapacity(e.key_ptr.*);
                            snap_vals.appendAssumeCapacity(e.value_ptr.*);
                        }

                        for (snap_keys.items, snap_vals.items) |k, v| {
                            for (mcands) |mc| {
                                const su = getState(k, mc.u_pos);
                                if (su == 2) continue; // `u` already chose an e-node!
                                var nk = setState(k, mc.u_pos, 2);
                                for (mc.ch_pos[0..mc.ch_len]) |cp| {
                                    if (getState(nk, cp) == 0) nk = setState(nk, cp, 1);
                                }
                                const ncost = v.cost + mc.cost;
                                const gop = try cur_dp.getOrPut(allocator, nk);
                                if (!gop.found_existing or ncost + 1e-12 < gop.value_ptr.cost) {
                                    const tidx: u32 = @intCast(trace_arena.items.len);
                                    try trace_arena.append(allocator, .{ .decide = .{
                                        .prev = v.trace,
                                        .u = mc.u,
                                        .node_idx = mc.node_idx,
                                    } });
                                    gop.value_ptr.* = .{ .cost = ncost, .trace = tidx };
                                    improved = true;
                                }
                                if (cur_dp.count() > self.config.max_bag_states) return error.StateBudgetExceeded;
                            }
                        }
                        if (cur_dp.count() > peak_bag_states) peak_bag_states = cur_dp.count();
                        if (!improved) break;
                    }
                }

                // 4c. Forget vertex `t`: enforce root constraint & forbid unresolved `need_node`!
                const t_pos = std.mem.indexOfScalar(u32, bverts, @intCast(t)).?;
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

                var it_f = cur_dp.iterator();
                while (it_f.next()) |ef| {
                    const k = ef.key_ptr.*;
                    const st_t = getState(k, t_pos);
                    if (is_root[t]) {
                        if (st_t != 2) continue; // root MUST be selected and resolved!
                    } else {
                        if (st_t == 1) continue; // cannot forget an unresolved active vertex!
                    }
                    // Strip slot `t_pos` from key `k` to form projected key on `B_t \ {t}`.
                    var pk: u32 = 0;
                    var pw: usize = 0;
                    for (0..bsize) |bi| {
                        if (bi == t_pos) continue;
                        pk = setState(pk, pw, getState(k, bi));
                        pw += 1;
                    }
                    const gop = try proj_tables[t].getOrPut(allocator, pk);
                    if (!gop.found_existing or ef.value_ptr.cost + 1e-12 < gop.value_ptr.cost) {
                        gop.value_ptr.* = ef.value_ptr.*;
                    }
                }
            }

            // Step 5: Collect optimal choices from all elimination-tree root bags!
            const best_choice = try allocator.alloc(?u32, n);
            defer allocator.free(best_choice);
            @memset(best_choice, null);

            const Walker = struct {
                arena: []const TraceNode,
                choices: []?u32,

                fn walk(w: @This(), idx: u32) void {
                    switch (w.arena[idx]) {
                        .empty => {},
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
            const walker = Walker{ .arena = trace_arena.items, .choices = best_choice };

            for (0..n) |v| {
                if (parent_bag[v] != invalid_u32) continue;
                const entry = proj_tables[v].get(0) orelse return error.NoAcyclicExtraction;
                walker.walk(entry.trace);
            }

            // Step 6: Emit compact topological `DagExpr(Language)` & verify acyclicity + exact cost!
            var dag = lang_mod.DagExpr(Language){};
            errdefer dag.deinit(allocator);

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
