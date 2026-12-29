//! Congruence-Compressed DAG Proof Certificates (`EGPRF01` Binary + Alethe/S-Expr).
//!
//! Compiles equational proofs from `ExplanationForest(Language)` into self-contained,
//! deduplicated, topologically sorted DAG proof certificates that share repeated
//! sub-proofs and congruence lemmas across branches, serialize to deterministic
//! SHA-256-checksummed `EGPRF01` binary bytes, and render to human-readable
//! Alethe/`lemma`-compatible S-expression proof scripts.
//!
//! Independent zero-trust verification lives in `src/proof_verifier.zig` (< 200 lines)
//! with ZERO dependency on `EGraph` or `UnionFind`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const Id = @import("id.zig").Id;
const lang_mod = @import("language.zig");
const explain_mod = @import("explain.zig");
const DynNode = @import("cli_dsl.zig").DynNode;

pub const magic: [8]u8 = "EGPRF01\x00".*;
pub const magic_v2: [8]u8 = "EGPRF02\x00".*;
pub const format_version: u32 = 1;
pub const format_version_v2: u32 = 2;

pub const CertError = error{
    NotEquivalent,
    ExplanationsDisabled,
    InvalidMagic,
    UnsupportedVersion,
    Truncated,
    ChecksumMismatch,
    MalformedCertificate,
    CongruenceMismatch,
} || Allocator.Error;

pub const CertTerm = struct {
    op: u16,
    payload: i64 = 0,
    child_start: u32 = 0,
    child_len: u16 = 0,
};

pub const CertStepKind = enum(u8) {
    refl = 0,
    rule = 1,
    external = 2,
    symm = 3,
    trans = 4,
    cong = 5,
    /// EGPRF02: Associative-Commutative flattening/permutation (+ optional identity strip).
    /// `arg0` = AC op id, `arg1` = identity term idx (or `maxInt(u32)` if none).
    ac_canon = 6,
    /// EGPRF02: Capture-avoiding alpha-equivalence over bound slot/variable names.
    /// `arg0` = binder op id, `arg1` = variable-reference op id.
    alpha_eq = 7,
};

pub const CertStep = struct {
    kind: CertStepKind,
    lhs: u32,
    rhs: u32,
    /// For `.rule`: rule_name index; `.symm`: sub-step idx; `.trans`: first step idx;
    /// `.cong`: start offset into `step_children`.
    arg0: u32 = 0,
    /// For `.rule`: 1 if reversed else 0; `.trans`: second step idx;
    /// `.cong`: number of child steps in `step_children`.
    arg1: u32 = 0,
};

/// Self-contained congruence-compressed DAG equational proof certificate.
pub const DagProofCert = struct {
    rule_names: [][]u8,
    terms: []CertTerm,
    term_children: []u32,
    steps: []CertStep,
    step_children: []u32,
    root_step: u32,
    lhs_term: u32,
    rhs_term: u32,
    /// `1` for `EGPRF01`, `2` for `EGPRF02` (AC + alpha-equiv steps).
    version: u32 = format_version,
    /// Count of deduplicated sub-proof cache hits during congruence DAG construction.
    reused_subproofs: usize = 0,

    pub fn deinit(self: *DagProofCert, allocator: Allocator) void {
        for (self.rule_names) |rn| allocator.free(rn);
        allocator.free(self.rule_names);
        allocator.free(self.terms);
        allocator.free(self.term_children);
        allocator.free(self.steps);
        allocator.free(self.step_children);
        self.* = undefined;
    }

    pub fn termChildren(self: *const DagProofCert, term_idx: u32) []const u32 {
        const t = self.terms[term_idx];
        return self.term_children[t.child_start .. t.child_start + t.child_len];
    }

    pub fn stepChildren(self: *const DagProofCert, step_idx: u32) []const u32 {
        const s = self.steps[step_idx];
        if (s.kind != .cong) return &.{};
        return self.step_children[s.arg0 .. s.arg0 + s.arg1];
    }
};

pub const EncodedOp = struct {
    op: u16,
    payload: i64 = 0,
};

pub fn encodeDynNode(node: *const DynNode) EncodedOp {
    return .{ .op = node.op, .payload = node.payload };
}

/// Default generic encoder for any Zig tagged-union `Language`: encodes op tag into `op`
/// and optional leaf scalar (`i64`/`u64`/`u32`/`i32`/`u8`) into `payload`.
pub fn encodeGenericLanguage(comptime Language: type) fn (*const Language) EncodedOp {
    return struct {
        fn enc(node: *const Language) EncodedOp {
            const op: u16 = @intCast(lang_mod.opTag(Language, node));
            var payload: i64 = 0;
            if (comptime @typeInfo(Language) == .@"union") {
                inline for (@typeInfo(Language).@"union".fields) |f| {
                    if (std.mem.eql(u8, f.name, @tagName(node.*))) {
                        const v = @field(node.*, f.name);
                        switch (@typeInfo(f.type)) {
                            .int => payload = @intCast(v),
                            .float => payload = @bitCast(@as(f64, @floatCast(v))),
                            else => {},
                        }
                    }
                }
            } else if (comptime @hasField(Language, "payload")) {
                payload = @intCast(node.payload);
            }
            return .{ .op = op, .payload = payload };
        }
    }.enc;
}

/// Builds a congruence-compressed DAG proof certificate proving `start == end`
/// from `ExplanationForest(Language)` via BFS shortest-path search + memoized
/// recursive congruence expansion.
pub fn buildDagProofCert(
    comptime Language: type,
    comptime encodeOp: fn (*const Language) EncodedOp,
    allocator: Allocator,
    forest: *const explain_mod.ExplanationForest(Language),
    start: Id,
    end: Id,
) CertError!DagProofCert {
    if (start.index() >= forest.nodes.items.len or end.index() >= forest.nodes.items.len) {
        return error.NotEquivalent;
    }

    const Builder = struct {
        allocator: Allocator,
        forest: *const explain_mod.ExplanationForest(Language),
        rule_names: std.ArrayList([]u8) = .empty,
        rule_map: std.StringHashMapUnmanaged(u32) = .empty,
        terms: std.ArrayList(CertTerm) = .empty,
        term_children: std.ArrayList(u32) = .empty,
        id_to_term: std.AutoHashMapUnmanaged(u32, u32) = .empty,
        term_dedup: std.HashMapUnmanaged(TermKey, u32, TermKeyCtx, 80) = .empty,
        steps: std.ArrayList(CertStep) = .empty,
        step_children: std.ArrayList(u32) = .empty,
        pair_memo: std.AutoHashMapUnmanaged(u64, u32) = .empty,
        active_pairs: std.AutoHashMapUnmanaged(u64, void) = .empty,
        reused_subproofs: usize = 0,

        const TermKey = struct {
            op: u16,
            payload: i64,
            child_start: u32,
            child_len: u16,
        };
        const TermKeyCtx = struct {
            pool: *const std.ArrayList(u32),
            pub fn hash(ctx: @This(), k: TermKey) u64 {
                var h = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
                h.update(std.mem.asBytes(&k.op));
                h.update(std.mem.asBytes(&k.payload));
                const ch = ctx.pool.items[k.child_start .. k.child_start + k.child_len];
                h.update(std.mem.sliceAsBytes(ch));
                return h.final();
            }
            pub fn eql(ctx: @This(), a: TermKey, b: TermKey) bool {
                if (a.op != b.op or a.payload != b.payload or a.child_len != b.child_len) return false;
                const ca = ctx.pool.items[a.child_start .. a.child_start + a.child_len];
                const cb = ctx.pool.items[b.child_start .. b.child_start + b.child_len];
                return std.mem.eql(u32, ca, cb);
            }
        };

        fn deinit(b: *@This()) void {
            for (b.rule_names.items) |rn| b.allocator.free(rn);
            b.rule_names.deinit(b.allocator);
            b.rule_map.deinit(b.allocator);
            b.terms.deinit(b.allocator);
            b.term_children.deinit(b.allocator);
            b.id_to_term.deinit(b.allocator);
            b.term_dedup.deinit(b.allocator);
            b.steps.deinit(b.allocator);
            b.step_children.deinit(b.allocator);
            b.pair_memo.deinit(b.allocator);
            b.active_pairs.deinit(b.allocator);
        }

        fn internRule(b: *@This(), name: []const u8) Allocator.Error!u32 {
            if (b.rule_map.get(name)) |idx| return idx;
            const dup = try b.allocator.dupe(u8, name);
            errdefer b.allocator.free(dup);
            const idx: u32 = @intCast(b.rule_names.items.len);
            try b.rule_names.append(b.allocator, dup);
            errdefer _ = b.rule_names.pop();
            try b.rule_map.put(b.allocator, dup, idx);
            return idx;
        }

        fn internTerm(b: *@This(), id: Id) CertError!u32 {
            const raw: u32 = @intFromEnum(id);
            if (b.id_to_term.get(raw)) |ti| return ti;
            if (id.index() >= b.forest.nodes.items.len) return error.NotEquivalent;

            const enode = &b.forest.nodes.items[id.index()].enode;
            const enc = encodeOp(enode);
            const ch_slice = enode.children();
            var child_terms: [16]u32 = undefined;
            var heap_children: ?[]u32 = null;
            defer if (heap_children) |hc| b.allocator.free(hc);
            const c_buf: []u32 = if (ch_slice.len <= child_terms.len)
                child_terms[0..ch_slice.len]
            else blk: {
                const hc = try b.allocator.alloc(u32, ch_slice.len);
                heap_children = hc;
                break :blk hc;
            };
            for (ch_slice, 0..) |cid, i| {
                c_buf[i] = try b.internTerm(cid);
            }

            const c_start: u32 = @intCast(b.term_children.items.len);
            try b.term_children.appendSlice(b.allocator, c_buf);
            const key = TermKey{
                .op = enc.op,
                .payload = enc.payload,
                .child_start = c_start,
                .child_len = @intCast(c_buf.len),
            };
            const ctx = TermKeyCtx{ .pool = &b.term_children };
            if (b.term_dedup.getContext(key, ctx)) |existing| {
                b.term_children.shrinkRetainingCapacity(c_start);
                try b.id_to_term.put(b.allocator, raw, existing);
                return existing;
            }

            const tid: u32 = @intCast(b.terms.items.len);
            try b.terms.append(b.allocator, .{
                .op = enc.op,
                .payload = enc.payload,
                .child_start = c_start,
                .child_len = @intCast(c_buf.len),
            });
            try b.term_dedup.putContext(b.allocator, key, tid, ctx);
            try b.id_to_term.put(b.allocator, raw, tid);
            return tid;
        }

        fn emitStep(b: *@This(), step: CertStep) Allocator.Error!u32 {
            const idx: u32 = @intCast(b.steps.items.len);
            try b.steps.append(b.allocator, step);
            return idx;
        }

        fn pairKey(a: Id, c: Id) u64 {
            return (@as(u64, @intFromEnum(a)) << 32) | @as(u64, @intFromEnum(c));
        }

        fn buildPair(b: *@This(), a: Id, c: Id) CertError!u32 {
            const pk = pairKey(a, c);
            if (b.pair_memo.get(pk)) |cached| {
                b.reused_subproofs += 1;
                return cached;
            }
            const rev_pk = pairKey(c, a);
            if (b.pair_memo.get(rev_pk)) |rev_cached| {
                b.reused_subproofs += 1;
                const rev_step = b.steps.items[rev_cached];
                const sid = try b.emitStep(.{
                    .kind = .symm,
                    .lhs = rev_step.rhs,
                    .rhs = rev_step.lhs,
                    .arg0 = rev_cached,
                });
                try b.pair_memo.put(b.allocator, pk, sid);
                return sid;
            }

            const ta = try b.internTerm(a);
            const tc = try b.internTerm(c);
            if (ta == tc) {
                const sid = try b.emitStep(.{ .kind = .refl, .lhs = ta, .rhs = tc });
                try b.pair_memo.put(b.allocator, pk, sid);
                return sid;
            }

            if (b.active_pairs.contains(pk)) return error.CongruenceMismatch;
            try b.active_pairs.put(b.allocator, pk, {});
            defer _ = b.active_pairs.remove(pk);

            // O(1) direct-edge fast path: avoids O(N) BFS allocation when `a` and `c`
            // share a direct rewrite/congruence/external edge in the explanation graph!
            var direct_step: [1]explain_mod.ProofStep = undefined;
            var owned_chain: ?explain_mod.Explanation = null;
            defer if (owned_chain) |*ch| ch.deinit(b.allocator);

            const steps_slice: []const explain_mod.ProofStep = blk: {
                var cur_e = b.forest.nodes.items[a.index()].adj_head;
                while (cur_e != std.math.maxInt(u32)) {
                    const edge = b.forest.adj_edges.items[cur_e];
                    if (edge.to == c) {
                        direct_step[0] = .{
                            .from = a,
                            .to = c,
                            .justification = edge.justification,
                            .reversed = edge.reversed,
                        };
                        break :blk direct_step[0..1];
                    }
                    cur_e = edge.next;
                }
                owned_chain = b.forest.explainShortest(b.allocator, a, c) catch |err| switch (err) {
                    error.NotEquivalent => return error.NotEquivalent,
                    error.OutOfMemory => return error.OutOfMemory,
                };
                break :blk owned_chain.?.steps.items;
            };

            var acc_step: ?u32 = null;
            for (steps_slice) |st| {
                const step_lhs = try b.internTerm(st.from);
                const step_rhs = try b.internTerm(st.to);
                const edge_step: u32 = if (step_lhs == step_rhs)
                    try b.emitStep(.{ .kind = .refl, .lhs = step_lhs, .rhs = step_rhs })
                else switch (st.justification) {
                    .rule => |rname| blk: {
                        const rid = try b.internRule(rname);
                        break :blk try b.emitStep(.{
                            .kind = .rule,
                            .lhs = step_lhs,
                            .rhs = step_rhs,
                            .arg0 = rid,
                            .arg1 = if (st.reversed) 1 else 0,
                        });
                    },
                    .external => try b.emitStep(.{
                        .kind = .external,
                        .lhs = step_lhs,
                        .rhs = step_rhs,
                    }),
                    .congruence => blk: {
                        const na = &b.forest.nodes.items[st.from.index()].enode;
                        const nb = &b.forest.nodes.items[st.to.index()].enode;
                        const ea = encodeOp(na);
                        const eb = encodeOp(nb);
                        const ca = na.children();
                        const cb = nb.children();
                        if (ea.op != eb.op or ea.payload != eb.payload or ca.len != cb.len) {
                            return error.CongruenceMismatch;
                        }
                        var csteps: std.ArrayList(u32) = .empty;
                        defer csteps.deinit(b.allocator);
                        try csteps.ensureTotalCapacity(b.allocator, ca.len);
                        for (ca, cb) |child_a, child_b| {
                            const cs = try b.buildPair(child_a, child_b);
                            csteps.appendAssumeCapacity(cs);
                        }
                        const start_off: u32 = @intCast(b.step_children.items.len);
                        try b.step_children.appendSlice(b.allocator, csteps.items);
                        break :blk try b.emitStep(.{
                            .kind = .cong,
                            .lhs = step_lhs,
                            .rhs = step_rhs,
                            .arg0 = start_off,
                            .arg1 = @intCast(csteps.items.len),
                        });
                    },
                };

                if (acc_step) |prev| {
                    const prev_s = b.steps.items[prev];
                    const cur_s = b.steps.items[edge_step];
                    acc_step = try b.emitStep(.{
                        .kind = .trans,
                        .lhs = prev_s.lhs,
                        .rhs = cur_s.rhs,
                        .arg0 = prev,
                        .arg1 = edge_step,
                    });
                } else {
                    acc_step = edge_step;
                }
            }

            const final_step = acc_step orelse try b.emitStep(.{ .kind = .refl, .lhs = ta, .rhs = tc });
            try b.pair_memo.put(b.allocator, pk, final_step);
            return final_step;
        }
    };

    var builder = Builder{ .allocator = allocator, .forest = forest };
    defer builder.deinit();

    const root_step = try builder.buildPair(start, end);
    const lhs_term = try builder.internTerm(start);
    const rhs_term = try builder.internTerm(end);

    const owned_rules = try builder.rule_names.toOwnedSlice(allocator);
    errdefer {
        for (owned_rules) |rn| allocator.free(rn);
        allocator.free(owned_rules);
    }
    const owned_terms = try builder.terms.toOwnedSlice(allocator);
    errdefer allocator.free(owned_terms);
    const owned_tchildren = try builder.term_children.toOwnedSlice(allocator);
    errdefer allocator.free(owned_tchildren);
    const owned_steps = try builder.steps.toOwnedSlice(allocator);
    errdefer allocator.free(owned_steps);
    const owned_schildren = try builder.step_children.toOwnedSlice(allocator);

    return .{
        .rule_names = owned_rules,
        .terms = owned_terms,
        .term_children = owned_tchildren,
        .steps = owned_steps,
        .step_children = owned_schildren,
        .root_step = root_step,
        .lhs_term = lhs_term,
        .rhs_term = rhs_term,
        .reused_subproofs = builder.reused_subproofs,
    };
}

// ============================================================================
// EGPRF01 Compact Binary Serialization (Deterministic + SHA-256 Checksummed)
// ============================================================================

fn appendInt(comptime T: type, buf: *std.ArrayList(u8), allocator: Allocator, v: T) Allocator.Error!void {
    var raw: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &raw, v, .little);
    try buf.appendSlice(allocator, &raw);
}

fn readInt(comptime T: type, bytes: []const u8, pos: *usize) CertError!T {
    if (pos.* + @sizeOf(T) > bytes.len) return error.Truncated;
    const v = std.mem.readInt(T, bytes[pos.*..][0..@sizeOf(T)], .little);
    pos.* += @sizeOf(T);
    return v;
}

pub fn saveProofCert(allocator: Allocator, cert: *const DagProofCert) Allocator.Error![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);

    var ver = cert.version;
    for (cert.steps) |s| {
        if (s.kind == .ac_canon or s.kind == .alpha_eq) {
            ver = format_version_v2;
            break;
        }
    }
    try buf.appendSlice(allocator, if (ver >= format_version_v2) &magic_v2 else &magic);
    try appendInt(u32, &buf, allocator, ver);
    try appendInt(u32, &buf, allocator, @intCast(cert.rule_names.len));
    try appendInt(u32, &buf, allocator, @intCast(cert.terms.len));
    try appendInt(u32, &buf, allocator, @intCast(cert.term_children.len));
    try appendInt(u32, &buf, allocator, @intCast(cert.steps.len));
    try appendInt(u32, &buf, allocator, @intCast(cert.step_children.len));
    try appendInt(u32, &buf, allocator, cert.root_step);
    try appendInt(u32, &buf, allocator, cert.lhs_term);
    try appendInt(u32, &buf, allocator, cert.rhs_term);

    for (cert.rule_names) |rn| {
        try appendInt(u32, &buf, allocator, @intCast(rn.len));
        try buf.appendSlice(allocator, rn);
    }
    for (cert.terms) |t| {
        try appendInt(u16, &buf, allocator, t.op);
        try appendInt(u16, &buf, allocator, t.child_len);
        try appendInt(u32, &buf, allocator, t.child_start);
        try appendInt(i64, &buf, allocator, t.payload);
    }
    for (cert.term_children) |c| try appendInt(u32, &buf, allocator, c);
    for (cert.steps) |s| {
        try buf.append(allocator, @intFromEnum(s.kind));
        try appendInt(u32, &buf, allocator, s.lhs);
        try appendInt(u32, &buf, allocator, s.rhs);
        try appendInt(u32, &buf, allocator, s.arg0);
        try appendInt(u32, &buf, allocator, s.arg1);
    }
    for (cert.step_children) |sc| try appendInt(u32, &buf, allocator, sc);

    var digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(buf.items, &digest, .{});
    try buf.appendSlice(allocator, &digest);
    return buf.toOwnedSlice(allocator);
}

pub fn loadProofCert(allocator: Allocator, bytes: []const u8) CertError!DagProofCert {
    if (bytes.len < 8 + 36 + Sha256.digest_length) return error.Truncated;
    const is_v1 = std.mem.eql(u8, bytes[0..8], &magic);
    const is_v2 = std.mem.eql(u8, bytes[0..8], &magic_v2);
    if (!is_v1 and !is_v2) return error.InvalidMagic;

    const payload_len = bytes.len - Sha256.digest_length;
    var expected: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(bytes[0..payload_len], &expected, .{});
    if (!std.crypto.timing_safe.eql([Sha256.digest_length]u8, expected, bytes[payload_len..][0..Sha256.digest_length].*)) {
        return error.ChecksumMismatch;
    }

    const body = bytes[0..payload_len];
    var pos: usize = 8;
    const ver = try readInt(u32, body, &pos);
    if ((is_v1 and ver != format_version) or (is_v2 and ver != format_version_v2)) return error.UnsupportedVersion;
    const n_rules = try readInt(u32, body, &pos);
    const n_terms = try readInt(u32, body, &pos);
    const n_tc = try readInt(u32, body, &pos);
    const n_steps = try readInt(u32, body, &pos);
    const n_sc = try readInt(u32, body, &pos);
    const root_step = try readInt(u32, body, &pos);
    const lhs_term = try readInt(u32, body, &pos);
    const rhs_term = try readInt(u32, body, &pos);
    const rem = body.len - pos;
    if (n_rules > rem / 4 or n_terms > rem / 16 or n_tc > rem / 4 or n_steps > rem / 17 or n_sc > rem / 4) {
        return error.Truncated;
    }

    const rule_names = try allocator.alloc([]u8, n_rules);
    var rules_filled: usize = 0;
    errdefer {
        for (rule_names[0..rules_filled]) |rn| allocator.free(rn);
        allocator.free(rule_names);
    }
    for (0..n_rules) |i| {
        const rlen = try readInt(u32, body, &pos);
        if (pos + rlen > body.len) return error.Truncated;
        rule_names[i] = try allocator.dupe(u8, body[pos .. pos + rlen]);
        rules_filled += 1;
        pos += rlen;
    }

    const terms = try allocator.alloc(CertTerm, n_terms);
    errdefer allocator.free(terms);
    for (0..n_terms) |i| {
        const op = try readInt(u16, body, &pos);
        const child_len = try readInt(u16, body, &pos);
        const child_start = try readInt(u32, body, &pos);
        const payload = try readInt(i64, body, &pos);
        terms[i] = .{ .op = op, .child_len = child_len, .child_start = child_start, .payload = payload };
    }

    const term_children = try allocator.alloc(u32, n_tc);
    errdefer allocator.free(term_children);
    for (0..n_tc) |i| term_children[i] = try readInt(u32, body, &pos);

    const steps = try allocator.alloc(CertStep, n_steps);
    errdefer allocator.free(steps);
    for (0..n_steps) |i| {
        if (pos + 1 > body.len) return error.Truncated;
        const raw_kind = body[pos];
        pos += 1;
        const max_kind: u8 = if (ver >= format_version_v2) @intFromEnum(CertStepKind.alpha_eq) else @intFromEnum(CertStepKind.cong);
        if (raw_kind > max_kind) return error.MalformedCertificate;
        const lhs = try readInt(u32, body, &pos);
        const rhs = try readInt(u32, body, &pos);
        const arg0 = try readInt(u32, body, &pos);
        const arg1 = try readInt(u32, body, &pos);
        steps[i] = .{ .kind = @enumFromInt(raw_kind), .lhs = lhs, .rhs = rhs, .arg0 = arg0, .arg1 = arg1 };
    }

    const step_children = try allocator.alloc(u32, n_sc);
    errdefer allocator.free(step_children);
    for (0..n_sc) |i| step_children[i] = try readInt(u32, body, &pos);

    if (pos != body.len) return error.MalformedCertificate;

    return .{
        .rule_names = rule_names,
        .terms = terms,
        .term_children = term_children,
        .steps = steps,
        .step_children = step_children,
        .root_step = root_step,
        .lhs_term = lhs_term,
        .rhs_term = rhs_term,
        .version = ver,
    };
}

// ============================================================================
// Human-Readable Alethe / `lemma`-Compatible S-Expression Proof Export
// ============================================================================

pub fn formatProofSExpr(
    allocator: Allocator,
    cert: *const DagProofCert,
    op_names: []const []const u8,
) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, if (cert.version >= format_version_v2) "(proof ; EGPRF02\n" else "(proof ; EGPRF01\n");
    for (cert.terms, 0..) |t, ti| {
        try out.print(allocator, "  (term t{} (", .{ti});
        if (t.op < op_names.len) {
            try out.appendSlice(allocator, op_names[t.op]);
        } else {
            try out.print(allocator, "op{}", .{t.op});
        }
        if (t.payload != 0 or t.child_len == 0) {
            try out.print(allocator, " #{}", .{t.payload});
        }
        for (cert.term_children[t.child_start .. t.child_start + t.child_len]) |cid| {
            try out.print(allocator, " t{}", .{cid});
        }
        try out.appendSlice(allocator, "))\n");
    }
    for (cert.steps, 0..) |s, si| {
        try out.print(allocator, "  (step s{} (= t{} t{}) ", .{ si, s.lhs, s.rhs });
        switch (s.kind) {
            .refl => try out.appendSlice(allocator, ":rule refl"),
            .external => try out.appendSlice(allocator, ":rule trust-external"),
            .rule => {
                const rname = if (s.arg0 < cert.rule_names.len) cert.rule_names[s.arg0] else "?";
                const dir = if (s.arg1 != 0) "rev" else "fwd";
                try out.print(allocator, ":rule rewrite :args (\"{s}\" {s})", .{ rname, dir });
            },
            .symm => try out.print(allocator, ":rule symm :premises (s{})", .{s.arg0}),
            .trans => try out.print(allocator, ":rule trans :premises (s{} s{})", .{ s.arg0, s.arg1 }),
            .cong => {
                try out.appendSlice(allocator, ":rule cong :premises (");
                const children = cert.step_children[s.arg0 .. s.arg0 + s.arg1];
                for (children, 0..) |cs, j| {
                    if (j > 0) try out.append(allocator, ' ');
                    try out.print(allocator, "s{}", .{cs});
                }
                try out.append(allocator, ')');
            },
            .ac_canon => {
                if (s.arg1 == std.math.maxInt(u32)) {
                    try out.print(allocator, ":rule ac-canon :args (op{})", .{s.arg0});
                } else {
                    try out.print(allocator, ":rule ac-canon :args (op{} :id t{})", .{ s.arg0, s.arg1 });
                }
            },
            .alpha_eq => try out.print(allocator, ":rule alpha-eq :args (op{} op{})", .{ s.arg0, s.arg1 }),
        }
        try out.appendSlice(allocator, ")\n");
    }
    try out.print(allocator, "  (qed s{} (= t{} t{}))\n)\n", .{ cert.root_step, cert.lhs_term, cert.rhs_term });
    return out.toOwnedSlice(allocator);
}

// ============================================================================
// G18: Reusable EGPRF01/EGPRF02 Proof DAG Builder (AcEGraph & SlottedEGraph)
// ============================================================================

/// Generic OOM-safe builder for congruence-compressed `EGPRF01`/`EGPRF02` DAG proof
/// certificates, including `.ac_canon` (AC flattening/permutation + identity strip)
/// and `.alpha_eq` (capture-avoiding alpha-equivalence) steps.
pub const ProofDagBuilder = struct {
    allocator: Allocator,
    rule_names: std.ArrayList([]u8) = .empty,
    rule_map: std.StringHashMapUnmanaged(u32) = .empty,
    terms: std.ArrayList(CertTerm) = .empty,
    term_children: std.ArrayList(u32) = .empty,
    term_dedup: std.HashMapUnmanaged(TKey, u32, TKeyCtx, 80) = .empty,
    steps: std.ArrayList(CertStep) = .empty,
    step_children: std.ArrayList(u32) = .empty,
    uses_v2: bool = false,

    const TKey = struct { op: u16, payload: i64, child_start: u32, child_len: u16 };
    const TKeyCtx = struct {
        pool: *const std.ArrayList(u32),
        pub fn hash(ctx: @This(), k: TKey) u64 {
            var h = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
            h.update(std.mem.asBytes(&k.op));
            h.update(std.mem.asBytes(&k.payload));
            h.update(std.mem.sliceAsBytes(ctx.pool.items[k.child_start .. k.child_start + k.child_len]));
            return h.final();
        }
        pub fn eql(ctx: @This(), a: TKey, b: TKey) bool {
            if (a.op != b.op or a.payload != b.payload or a.child_len != b.child_len) return false;
            return std.mem.eql(u32, ctx.pool.items[a.child_start .. a.child_start + a.child_len], ctx.pool.items[b.child_start .. b.child_start + b.child_len]);
        }
    };

    pub fn init(allocator: Allocator) ProofDagBuilder {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *ProofDagBuilder) void {
        for (self.rule_names.items) |rn| self.allocator.free(rn);
        self.rule_names.deinit(self.allocator);
        self.rule_map.deinit(self.allocator);
        self.terms.deinit(self.allocator);
        self.term_children.deinit(self.allocator);
        self.term_dedup.deinit(self.allocator);
        self.steps.deinit(self.allocator);
        self.step_children.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn internRule(self: *ProofDagBuilder, name: []const u8) Allocator.Error!u32 {
        if (self.rule_map.get(name)) |idx| return idx;
        const dup = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(dup);
        const idx: u32 = @intCast(self.rule_names.items.len);
        try self.rule_names.append(self.allocator, dup);
        errdefer _ = self.rule_names.pop();
        try self.rule_map.put(self.allocator, dup, idx);
        return idx;
    }

    pub fn addTerm(self: *ProofDagBuilder, op: u16, payload: i64, children: []const u32) Allocator.Error!u32 {
        const c_start: u32 = @intCast(self.term_children.items.len);
        try self.term_children.appendSlice(self.allocator, children);
        const key = TKey{ .op = op, .payload = payload, .child_start = c_start, .child_len = @intCast(children.len) };
        const ctx = TKeyCtx{ .pool = &self.term_children };
        if (self.term_dedup.getContext(key, ctx)) |existing| {
            self.term_children.shrinkRetainingCapacity(c_start);
            return existing;
        }
        const tid: u32 = @intCast(self.terms.items.len);
        try self.terms.append(self.allocator, .{
            .op = op,
            .payload = payload,
            .child_start = c_start,
            .child_len = @intCast(children.len),
        });
        try self.term_dedup.putContext(self.allocator, key, tid, ctx);
        return tid;
    }

    fn emitStep(self: *ProofDagBuilder, s: CertStep) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.steps.items.len);
        try self.steps.append(self.allocator, s);
        return idx;
    }

    pub fn addRefl(self: *ProofDagBuilder, term: u32) Allocator.Error!u32 {
        return self.emitStep(.{ .kind = .refl, .lhs = term, .rhs = term });
    }

    pub fn addRule(self: *ProofDagBuilder, name: []const u8, lhs: u32, rhs: u32, reversed: bool) Allocator.Error!u32 {
        const rid = try self.internRule(name);
        return self.emitStep(.{ .kind = .rule, .lhs = lhs, .rhs = rhs, .arg0 = rid, .arg1 = if (reversed) 1 else 0 });
    }

    pub fn addExternal(self: *ProofDagBuilder, lhs: u32, rhs: u32) Allocator.Error!u32 {
        return self.emitStep(.{ .kind = .external, .lhs = lhs, .rhs = rhs });
    }

    pub fn addSymm(self: *ProofDagBuilder, step_idx: u32) Allocator.Error!u32 {
        const sub = self.steps.items[step_idx];
        return self.emitStep(.{ .kind = .symm, .lhs = sub.rhs, .rhs = sub.lhs, .arg0 = step_idx });
    }

    pub fn addTrans(self: *ProofDagBuilder, s0: u32, s1: u32) Allocator.Error!u32 {
        return self.emitStep(.{
            .kind = .trans,
            .lhs = self.steps.items[s0].lhs,
            .rhs = self.steps.items[s1].rhs,
            .arg0 = s0,
            .arg1 = s1,
        });
    }

    pub fn addCong(self: *ProofDagBuilder, lhs: u32, rhs: u32, child_steps: []const u32) Allocator.Error!u32 {
        const start: u32 = @intCast(self.step_children.items.len);
        try self.step_children.appendSlice(self.allocator, child_steps);
        return self.emitStep(.{
            .kind = .cong,
            .lhs = lhs,
            .rhs = rhs,
            .arg0 = start,
            .arg1 = @intCast(child_steps.len),
        });
    }

    pub fn addAcCanon(self: *ProofDagBuilder, lhs: u32, rhs: u32, ac_op: u16, identity_term: ?u32) Allocator.Error!u32 {
        self.uses_v2 = true;
        return self.emitStep(.{
            .kind = .ac_canon,
            .lhs = lhs,
            .rhs = rhs,
            .arg0 = ac_op,
            .arg1 = identity_term orelse std.math.maxInt(u32),
        });
    }

    pub fn addAlphaEq(self: *ProofDagBuilder, lhs: u32, rhs: u32, binder_op: u16, var_op: u16) Allocator.Error!u32 {
        self.uses_v2 = true;
        return self.emitStep(.{
            .kind = .alpha_eq,
            .lhs = lhs,
            .rhs = rhs,
            .arg0 = binder_op,
            .arg1 = var_op,
        });
    }

    /// Transfers ownership of all buffers into a self-contained `DagProofCert`.
    /// Call `deinit()` on `self` after `finish()` (it frees only temporary hash maps).
    pub fn finish(self: *ProofDagBuilder, root_step: u32, lhs_term: u32, rhs_term: u32) Allocator.Error!DagProofCert {
        const owned_rules = try self.rule_names.toOwnedSlice(self.allocator);
        errdefer {
            for (owned_rules) |rn| self.allocator.free(rn);
            self.allocator.free(owned_rules);
        }
        const owned_terms = try self.terms.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(owned_terms);
        const owned_tc = try self.term_children.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(owned_tc);
        const owned_steps = try self.steps.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(owned_steps);
        const owned_sc = try self.step_children.toOwnedSlice(self.allocator);
        self.rule_map.clearRetainingCapacity();
        self.term_dedup.clearRetainingCapacity();
        return .{
            .rule_names = owned_rules,
            .terms = owned_terms,
            .term_children = owned_tc,
            .steps = owned_steps,
            .step_children = owned_sc,
            .root_step = root_step,
            .lhs_term = lhs_term,
            .rhs_term = rhs_term,
            .version = if (self.uses_v2) format_version_v2 else format_version,
        };
    }
};

/// Optional identity leaf descriptor for `ac_canon` proofs.
pub const IdentityLeaf = struct {
    op: u16,
    payload: i64 = 0,
};

/// Ground expression node used for `AcEGraph` and `SlottedEGraph` `EGPRF02` proof export.
pub const ExprTermNode = struct {
    op: u16,
    payload: i64 = 0,
    children: []const u32 = &.{},
};

fn internExprTree(b: *ProofDagBuilder, nodes: []const ExprTermNode, idx: u32, memo: []?u32) CertError!u32 {
    if (idx >= nodes.len) return error.MalformedCertificate;
    if (memo[idx]) |t| return t;
    const n = nodes[idx];
    var stack_c: [32]u32 = undefined;
    var heap_c: ?[]u32 = null;
    defer if (heap_c) |hc| b.allocator.free(hc);
    const c_buf: []u32 = if (n.children.len <= stack_c.len)
        stack_c[0..n.children.len]
    else blk: {
        const hc = try b.allocator.alloc(u32, n.children.len);
        heap_c = hc;
        break :blk hc;
    };
    for (n.children, 0..) |ci, i| {
        if (ci >= idx) return error.MalformedCertificate;
        c_buf[i] = try internExprTree(b, nodes, ci, memo);
    }
    const tid = try b.addTerm(n.op, n.payload, c_buf);
    memo[idx] = tid;
    return tid;
}

/// Builds an `EGPRF02` certificate proving `lhs == rhs` under AC flattening/permutation
/// (+ optional identity stripping) on `ac_op`, optionally bridged by an explicit rewrite step.
pub fn buildAcCanonProofCert(
    allocator: Allocator,
    lhs_nodes: []const ExprTermNode,
    lhs_root: u32,
    rhs_nodes: []const ExprTermNode,
    rhs_root: u32,
    ac_op: u16,
    identity_leaf: ?IdentityLeaf,
) CertError!DagProofCert {
    var b = ProofDagBuilder.init(allocator);
    defer b.deinit();

    const ml = try allocator.alloc(?u32, lhs_nodes.len);
    defer allocator.free(ml);
    @memset(ml, null);
    const mr = try allocator.alloc(?u32, rhs_nodes.len);
    defer allocator.free(mr);
    @memset(mr, null);

    const tl = try internExprTree(&b, lhs_nodes, lhs_root, ml);
    const tr = try internExprTree(&b, rhs_nodes, rhs_root, mr);
    const id_term: ?u32 = if (identity_leaf) |il| try b.addTerm(il.op, il.payload, &.{}) else null;
    const step = try b.addAcCanon(tl, tr, ac_op, id_term);
    return b.finish(step, tl, tr);
}

/// Builds an `EGPRF02` certificate proving `lhs == rhs` under capture-avoiding
/// alpha-equivalence (`binder_op` binds slot `payload`, `var_op` references slot `payload`).
pub fn buildAlphaEquivProofCert(
    allocator: Allocator,
    lhs_nodes: []const ExprTermNode,
    lhs_root: u32,
    rhs_nodes: []const ExprTermNode,
    rhs_root: u32,
    binder_op: u16,
    var_op: u16,
) CertError!DagProofCert {
    var b = ProofDagBuilder.init(allocator);
    defer b.deinit();

    const ml = try allocator.alloc(?u32, lhs_nodes.len);
    defer allocator.free(ml);
    @memset(ml, null);
    const mr = try allocator.alloc(?u32, rhs_nodes.len);
    defer allocator.free(mr);
    @memset(mr, null);

    const tl = try internExprTree(&b, lhs_nodes, lhs_root, ml);
    const tr = try internExprTree(&b, rhs_nodes, rhs_root, mr);
    const step = try b.addAlphaEq(tl, tr, binder_op, var_op);
    return b.finish(step, tl, tr);
}
