//! Rule-Indexed Relational E-Graph Congruence & `EGPRF02` Proof Forest (`RelProofForest`).
//!
//! Zero-overhead opt-in proof recorder attached lazily (`?*RelProofForest = null`) to
//! `relational.Database`. Tracks:
//!   1. Constructor origin terms for every equivalence-class `Value` created in
//!      proof-registered term tables (`registerProofTermTable`),
//!   2. Rule-labeled union justifications (`.rule`), external unions (`.external`),
//!      AC canonicalization steps (`.ac_canon`), and functional-dependency congruence
//!      closure merges (`.congruence`) emitted during `insert` & `rebuild`,
//!   3. Shortest-path BFS + congruence-compressed DAG `EGPRF02` certificate export
//!      verified independently by the unmodified < 250-line zero-trust `ProofVerifier`!

const std = @import("std");
const Allocator = std.mem.Allocator;
const rel_mod = @import("relational.zig");
const pc = @import("proof_cert.zig");

pub const Value = rel_mod.Value;
pub const RowId = rel_mod.RowId;
pub const TableId = rel_mod.TableId;
pub const max_arity = rel_mod.max_arity;
pub const max_proof_children: usize = 8;

pub const ProofTermTableSpec = struct {
    table: TableId,
    /// Constructor operator tag written into `CertTerm.op`.
    op: u16,
    /// Column holding the produced e-class `Value` (default: `arity - 1`).
    output_col: ?u8 = null,
    /// Bitmask of columns holding child e-class `Value`s (default: `eq_sort_mask` minus `output_col`).
    child_col_mask: ?u16 = null,
    /// Optional column holding a scalar integer payload written into `CertTerm.payload`.
    payload_col: ?u8 = null,
};

pub const RelOriginTerm = struct {
    op: u16,
    payload: i64 = 0,
    children: [max_proof_children]Value = .{0} ** max_proof_children,
    child_len: u8 = 0,
    valid: bool = false,
};

pub const RelEdgeKind = union(enum) {
    rule: u32, // index into `rule_names`
    external,
    congruence,
    ac_canon: struct { ac_op: u16, identity_val: ?Value },
};

pub const RelProofEdge = struct {
    a: Value,
    b: Value,
    kind: RelEdgeKind,
};

const AdjRef = struct {
    to: Value,
    edge_idx: u32,
    reversed: bool,
};

pub const RegisteredTermTable = struct {
    op: u16,
    output_col: u8,
    child_cols: [max_proof_children]u8 = .{0} ** max_proof_children,
    num_children: u8 = 0,
    payload_col: ?u8 = null,
    /// Per-RowId raw origin `Value` (preserving pre-canonicalization term IDs across `rebuild`).
    row_origins: std.ArrayList(Value) = .empty,

    pub fn deinit(self: *RegisteredTermTable, allocator: Allocator) void {
        self.row_origins.deinit(allocator);
    }
};

pub const ProofCheckpoint = struct {
    edges_len: usize,
    origins_len: usize,
};

pub const RelProofForest = struct {
    allocator: Allocator,
    /// Registered term-table descriptors indexed by `TableId.index()`.
    term_tables: std.ArrayList(?RegisteredTermTable) = .empty,
    /// Ground constructor origin term per raw `Value` ID.
    origins: std.ArrayList(RelOriginTerm) = .empty,
    /// Interned rule names referenced by `.rule` edges.
    rule_names: std.ArrayList([]u8) = .empty,
    rule_map: std.StringHashMapUnmanaged(u32) = .empty,
    /// Chronological union justification edges (append-only; trivially unwindable on rollback!).
    edges: std.ArrayList(RelProofEdge) = .empty,
    /// Undirected adjacency lists per `Value` ID for BFS shortest-proof search.
    adj: std.ArrayList(std.ArrayList(AdjRef)) = .empty,

    pub fn init(allocator: Allocator) RelProofForest {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *RelProofForest) void {
        for (self.term_tables.items) |*opt| {
            if (opt.*) |*rt| rt.deinit(self.allocator);
        }
        self.term_tables.deinit(self.allocator);
        self.origins.deinit(self.allocator);
        for (self.rule_names.items) |rn| self.allocator.free(rn);
        self.rule_names.deinit(self.allocator);
        self.rule_map.deinit(self.allocator);
        self.edges.deinit(self.allocator);
        for (self.adj.items) |*lst| lst.deinit(self.allocator);
        self.adj.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn checkpoint(self: *const RelProofForest) ProofCheckpoint {
        return .{
            .edges_len = self.edges.items.len,
            .origins_len = self.origins.items.len,
        };
    }

    pub fn rollback(self: *RelProofForest, cp: ProofCheckpoint) void {
        // Unwind adjacency entries for discarded edges in reverse order (strict O(delta)!).
        var ei = self.edges.items.len;
        while (ei > cp.edges_len) {
            ei -= 1;
            const e = self.edges.items[ei];
            if (e.a < self.adj.items.len and self.adj.items[e.a].items.len > 0) {
                if (self.adj.items[e.a].items[self.adj.items[e.a].items.len - 1].edge_idx == ei) {
                    _ = self.adj.items[e.a].pop();
                }
            }
            if (e.b < self.adj.items.len and self.adj.items[e.b].items.len > 0) {
                if (self.adj.items[e.b].items[self.adj.items[e.b].items.len - 1].edge_idx == ei) {
                    _ = self.adj.items[e.b].pop();
                }
            }
        }
        self.edges.shrinkRetainingCapacity(cp.edges_len);
        if (cp.origins_len < self.origins.items.len) {
            self.origins.shrinkRetainingCapacity(cp.origins_len);
        }
    }

    pub fn registerTermTable(self: *RelProofForest, db: *const rel_mod.Database, spec: ProofTermTableSpec) Allocator.Error!void {
        const tid = spec.table.index();
        const tbl = db.getTable(spec.table);
        const arity = tbl.spec.arity;
        const out_col: u8 = spec.output_col orelse (arity - 1);
        const eq_mask = tbl.spec.eq_sort_mask;
        const child_mask: u16 = spec.child_col_mask orelse (eq_mask & ~(@as(u16, 1) << @as(u4, @intCast(out_col))));

        var child_cols: [max_proof_children]u8 = .{0} ** max_proof_children;
        var n_ch: u8 = 0;
        for (0..arity) |c| {
            if (((child_mask >> @as(u4, @intCast(c))) & 1) != 0 and n_ch < max_proof_children) {
                child_cols[n_ch] = @intCast(c);
                n_ch += 1;
            }
        }

        if (self.term_tables.items.len <= tid) {
            const old_len = self.term_tables.items.len;
            try self.term_tables.resize(self.allocator, tid + 1);
            @memset(self.term_tables.items[old_len .. tid + 1], null);
        }
        if (self.term_tables.items[tid]) |*prev| prev.deinit(self.allocator);
        self.term_tables.items[tid] = .{
            .op = spec.op,
            .output_col = out_col,
            .child_cols = child_cols,
            .num_children = n_ch,
            .payload_col = spec.payload_col,
        };

        // Backfill any rows already inserted before `registerTermTable`.
        var row_buf: [max_arity]Value = undefined;
        for (0..tbl.num_rows) |r_us| {
            const r: RowId = @intCast(r_us);
            if (!tbl.isAlive(r)) continue;
            tbl.getRow(r, row_buf[0..arity]);
            try self.recordRowInserted(spec.table, r, row_buf[0..arity]);
        }
    }

    pub fn getRegistered(self: *RelProofForest, table: TableId) ?*RegisteredTermTable {
        const idx = table.index();
        if (idx >= self.term_tables.items.len) return null;
        return if (self.term_tables.items[idx]) |*rt| rt else null;
    }

    fn ensureOriginSlot(self: *RelProofForest, id: Value) Allocator.Error!void {
        const need = @as(usize, id) + 1;
        if (self.origins.items.len >= need) return;
        const old = self.origins.items.len;
        try self.origins.resize(self.allocator, need);
        for (old..need) |i| self.origins.items[i] = .{ .op = 0, .valid = false };
    }

    fn ensureAdjSlot(self: *RelProofForest, id: Value) Allocator.Error!void {
        const need = @as(usize, id) + 1;
        if (self.adj.items.len >= need) return;
        const old = self.adj.items.len;
        try self.adj.resize(self.allocator, need);
        for (old..need) |i| self.adj.items[i] = .empty;
    }

    /// Records the pre-canonicalization origin term and row->origin mapping for an inserted row.
    pub fn recordRowInserted(self: *RelProofForest, table: TableId, row_id: RowId, raw_row: []const Value) Allocator.Error!void {
        const rt = self.getRegistered(table) orelse return;
        const out_id = raw_row[rt.output_col];

        const need_rows = @as(usize, row_id) + 1;
        if (rt.row_origins.items.len < need_rows) {
            const old = rt.row_origins.items.len;
            try rt.row_origins.resize(self.allocator, need_rows);
            @memset(rt.row_origins.items[old..need_rows], std.math.maxInt(Value));
        }
        rt.row_origins.items[row_id] = out_id;

        try self.ensureOriginSlot(out_id);
        if (!self.origins.items[out_id].valid) {
            var orig = RelOriginTerm{
                .op = rt.op,
                .payload = if (rt.payload_col) |pc_col| @as(i64, @intCast(raw_row[pc_col])) else 0,
                .child_len = rt.num_children,
                .valid = true,
            };
            for (0..rt.num_children) |k| {
                orig.children[k] = raw_row[rt.child_cols[k]];
            }
            self.origins.items[out_id] = orig;
        }
    }

    /// Returns the raw origin `Value` recorded for `row_id` in `table`, falling back to `fallback`.
    pub fn rowOrigin(self: *const RelProofForest, table: TableId, row_id: RowId, fallback: Value) Value {
        const tid = table.index();
        if (tid >= self.term_tables.items.len) return fallback;
        const rt = &(self.term_tables.items[tid] orelse return fallback);
        if (row_id >= rt.row_origins.items.len) return fallback;
        const v = rt.row_origins.items[row_id];
        return if (v == std.math.maxInt(Value)) fallback else v;
    }

    fn internRule(self: *RelProofForest, name: []const u8) Allocator.Error!u32 {
        if (self.rule_map.get(name)) |idx| return idx;
        const dup = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(dup);
        const idx: u32 = @intCast(self.rule_names.items.len);
        try self.rule_names.append(self.allocator, dup);
        errdefer _ = self.rule_names.pop();
        try self.rule_map.put(self.allocator, dup, idx);
        return idx;
    }

    fn addEdge(self: *RelProofForest, a: Value, b: Value, kind: RelEdgeKind) Allocator.Error!void {
        if (a == b) return;
        try self.ensureAdjSlot(@max(a, b));
        try self.adj.items[a].ensureUnusedCapacity(self.allocator, 1);
        try self.adj.items[b].ensureUnusedCapacity(self.allocator, 1);
        const eidx: u32 = @intCast(self.edges.items.len);
        try self.edges.append(self.allocator, .{ .a = a, .b = b, .kind = kind });
        self.adj.items[a].appendAssumeCapacity(.{ .to = b, .edge_idx = eidx, .reversed = false });
        self.adj.items[b].appendAssumeCapacity(.{ .to = a, .edge_idx = eidx, .reversed = true });
    }

    pub fn recordRuleEdge(self: *RelProofForest, a: Value, b: Value, rule_name: []const u8) Allocator.Error!void {
        if (a == b) return;
        if (rule_name.len == 0) {
            return self.addEdge(a, b, .external);
        }
        const rid = try self.internRule(rule_name);
        try self.addEdge(a, b, .{ .rule = rid });
    }

    pub fn recordExternalEdge(self: *RelProofForest, a: Value, b: Value) Allocator.Error!void {
        try self.addEdge(a, b, .external);
    }

    pub fn recordCongruenceEdge(self: *RelProofForest, a: Value, b: Value) Allocator.Error!void {
        if (a == b) return;
        if (a < self.origins.items.len and b < self.origins.items.len) {
            const oa = self.origins.items[a];
            const ob = self.origins.items[b];
            if (oa.valid and ob.valid and oa.op == ob.op and oa.payload == ob.payload and oa.child_len == ob.child_len) {
                return self.addEdge(a, b, .congruence);
            }
        }
        // In cross-boundary HybridEngine projection, an e-class ID may carry an origin from a
        // different constructor in the same class; never emit a malformed congruence edge!
        try self.addEdge(a, b, .external);
    }

    pub fn recordAcCanonEdge(self: *RelProofForest, a: Value, b: Value, ac_op: u16, identity_val: ?Value) Allocator.Error!void {
        try self.addEdge(a, b, .{ .ac_canon = .{ .ac_op = ac_op, .identity_val = identity_val } });
    }

    /// Exports a congruence-compressed, SHA-256-ready `EGPRF02` `DagProofCert` proving
    /// `lhs == rhs` using shortest-path BFS over `RelProofForest` + recursive sub-proof
    /// DAG memoization. Independently verifiable by `proof_verifier.verifyCert`!
    pub fn exportProofCert(
        self: *const RelProofForest,
        allocator: Allocator,
        lhs: Value,
        rhs: Value,
    ) pc.CertError!pc.DagProofCert {
        const Exporter = struct {
            pf: *const RelProofForest,
            allocator: Allocator,
            builder: pc.ProofDagBuilder,
            term_cache: std.AutoHashMapUnmanaged(Value, u32) = .empty,
            pair_cache: std.AutoHashMapUnmanaged([2]Value, u32) = .empty,
            reused: usize = 0,

            fn deinit(ex: *@This()) void {
                ex.builder.deinit();
                ex.term_cache.deinit(ex.allocator);
                ex.pair_cache.deinit(ex.allocator);
            }

            fn internValue(ex: *@This(), v: Value) pc.CertError!u32 {
                if (ex.term_cache.get(v)) |tid| return tid;
                if (v < ex.pf.origins.items.len and ex.pf.origins.items[v].valid) {
                    const orig = ex.pf.origins.items[v];
                    var ch_ids: [max_proof_children]u32 = undefined;
                    for (0..orig.child_len) |k| {
                        ch_ids[k] = try ex.internValue(orig.children[k]);
                    }
                    const tid = try ex.builder.addTerm(orig.op, orig.payload, ch_ids[0..orig.child_len]);
                    try ex.term_cache.put(ex.allocator, v, tid);
                    return tid;
                }
                // Unregistered abstract leaf value (op = 0xFFFF, payload = v).
                const tid = try ex.builder.addTerm(0xFFFF, @as(i64, @intCast(v)), &.{});
                try ex.term_cache.put(ex.allocator, v, tid);
                return tid;
            }

            fn buildPair(ex: *@This(), start: Value, end: Value, depth: usize) pc.CertError!u32 {
                if (depth > 256) return error.MalformedCertificate;
                const t_start = try ex.internValue(start);
                const t_end = try ex.internValue(end);
                if (t_start == t_end) {
                    return try ex.builder.addRefl(t_start);
                }
                if (ex.pair_cache.get(.{ start, end })) |cached| {
                    ex.reused += 1;
                    return cached;
                }
                if (ex.pair_cache.get(.{ end, start })) |rev_cached| {
                    ex.reused += 1;
                    const s = try ex.builder.addSymm(rev_cached);
                    try ex.pair_cache.put(ex.allocator, .{ start, end }, s);
                    return s;
                }

                // Shortest-path BFS in `pf.adj` from `start` to `end`.
                if (start >= ex.pf.adj.items.len or end >= ex.pf.adj.items.len) {
                    return error.NotEquivalent;
                }
                const n = ex.pf.adj.items.len;
                const prev_node = try ex.allocator.alloc(Value, n);
                defer ex.allocator.free(prev_node);
                @memset(prev_node, std.math.maxInt(Value));
                const prev_edge = try ex.allocator.alloc(u32, n);
                defer ex.allocator.free(prev_edge);
                const prev_rev = try ex.allocator.alloc(bool, n);
                defer ex.allocator.free(prev_rev);

                var queue: std.ArrayList(Value) = .empty;
                defer queue.deinit(ex.allocator);
                try queue.append(ex.allocator, start);
                prev_node[start] = start;

                var qhead: usize = 0;
                var found = false;
                while (qhead < queue.items.len) : (qhead += 1) {
                    const u = queue.items[qhead];
                    if (u == end) {
                        found = true;
                        break;
                    }
                    for (ex.pf.adj.items[u].items) |ar| {
                        if (prev_node[ar.to] != std.math.maxInt(Value)) continue;
                        prev_node[ar.to] = u;
                        prev_edge[ar.to] = ar.edge_idx;
                        prev_rev[ar.to] = ar.reversed;
                        try queue.append(ex.allocator, ar.to);
                    }
                }
                if (!found) return error.NotEquivalent;

                // Reconstruct path hops from `start` to `end`.
                const Hop = struct { from: Value, to: Value, edge_idx: u32, reversed: bool };
                var hops: std.ArrayList(Hop) = .empty;
                defer hops.deinit(ex.allocator);
                var cur = end;
                while (cur != start) {
                    const p = prev_node[cur];
                    try hops.append(ex.allocator, .{
                        .from = p,
                        .to = cur,
                        .edge_idx = prev_edge[cur],
                        .reversed = prev_rev[cur],
                    });
                    cur = p;
                }
                std.mem.reverse(Hop, hops.items);

                var acc_step: ?u32 = null;
                for (hops.items) |hop| {
                    const edge = ex.pf.edges.items[hop.edge_idx];
                    const t_l = try ex.internValue(hop.from);
                    const t_r = try ex.internValue(hop.to);
                    const hop_step: u32 = if (t_l == t_r)
                        try ex.builder.addRefl(t_l)
                    else switch (edge.kind) {
                        .rule => |rid| try ex.builder.addRule(ex.pf.rule_names.items[rid], t_l, t_r, hop.reversed),
                        .external => try ex.builder.addExternal(t_l, t_r),
                        .ac_canon => |ac| blk: {
                            const id_t: ?u32 = if (ac.identity_val) |iv| try ex.internValue(iv) else null;
                            break :blk try ex.builder.addAcCanon(t_l, t_r, ac.ac_op, id_t);
                        },
                        .congruence => blk: {
                            if (hop.from >= ex.pf.origins.items.len or hop.to >= ex.pf.origins.items.len) {
                                return error.CongruenceMismatch;
                            }
                            const ol = ex.pf.origins.items[hop.from];
                            const or_ = ex.pf.origins.items[hop.to];
                            if (!ol.valid or !or_.valid or ol.op != or_.op or ol.payload != or_.payload or ol.child_len != or_.child_len) {
                                return error.CongruenceMismatch;
                            }
                            var csteps: [max_proof_children]u32 = undefined;
                            for (0..ol.child_len) |k| {
                                csteps[k] = try ex.buildPair(ol.children[k], or_.children[k], depth + 1);
                            }
                            break :blk try ex.builder.addCong(t_l, t_r, csteps[0..ol.child_len]);
                        },
                    };
                    if (acc_step) |prev_s| {
                        acc_step = try ex.builder.addTrans(prev_s, hop_step);
                    } else {
                        acc_step = hop_step;
                    }
                }
                const final_step = acc_step orelse try ex.builder.addRefl(t_start);
                try ex.pair_cache.put(ex.allocator, .{ start, end }, final_step);
                return final_step;
            }
        };

        var ex = Exporter{
            .pf = self,
            .allocator = allocator,
            .builder = pc.ProofDagBuilder.init(allocator),
        };
        defer ex.deinit();
        ex.builder.uses_v2 = true; // Emit EGPRF02 certificate verified by ProofVerifier!

        const root_step = try ex.buildPair(lhs, rhs, 0);
        const t_lhs = try ex.internValue(lhs);
        const t_rhs = try ex.internValue(rhs);
        var cert = try ex.builder.finish(root_step, t_lhs, t_rhs);
        cert.reused_subproofs = ex.reused;
        return cert;
    }
};
