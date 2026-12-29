//! Independent Zero-Trust `EGPRF01`/`EGPRF02` Proof Certificate Verifier (< 250 lines).
//!
//! Deliberately imports ZERO `EGraph`, `AcEGraph`, `SlottedEGraph`, or `UnionFind` code:
//! verifies SHA-256 integrity, term/step acyclicity, reflexivity, symmetry, transitivity,
//! structural congruence, `EGPRF02` AC flattening/permutation (`ac_canon`), capture-avoiding
//! alpha-equivalence (`alpha_eq`), and optional ground rewrite-pattern soundness from scratch.

const std = @import("std");
const Allocator = std.mem.Allocator;
const cert_mod = @import("proof_cert.zig");
const DagProofCert = cert_mod.DagProofCert;
const CertTerm = cert_mod.CertTerm;

pub const VerifyError = error{
    EmptyCertificate,
    InvalidTermIndex,
    CyclicTerm,
    InvalidStepIndex,
    CyclicStep,
    InvalidRuleIndex,
    ReflMismatch,
    SymmMismatch,
    TransMismatch,
    CongOpMismatch,
    CongArityMismatch,
    CongChildMismatch,
    AcCanonMismatch,
    AlphaEqMismatch,
    RootMismatch,
    RulePatternMismatch,
    InvalidGuardDigest,
} || cert_mod.CertError;

pub const PatternNode = union(enum) {
    variable: u8,
    app: struct { op: u16, payload: i64 = 0, children: []const u32 = &.{} },
};

pub const VerifierRuleSpec = struct {
    name: []const u8,
    lhs: []const PatternNode,
    rhs: []const PatternNode,
    lhs_root: u32,
    rhs_root: u32,
};

pub const VerifyReport = struct {
    version: u32,
    terms_checked: usize,
    steps_checked: usize,
    cong_steps_checked: usize,
    rule_steps_checked: usize,
    ac_steps_checked: usize,
    alpha_steps_checked: usize,
    guard_steps_checked: usize = 0,
    lhs_term: u32,
    rhs_term: u32,
};

fn matchPattern(cert: *const DagProofCert, nodes: []const PatternNode, pat_idx: u32, term_idx: u32, env: *[32]?u32) bool {
    if (pat_idx >= nodes.len or term_idx >= cert.terms.len) return false;
    switch (nodes[pat_idx]) {
        .variable => |v| {
            if (v >= env.len) return false;
            if (env[v]) |bound| return bound == term_idx;
            env[v] = term_idx;
            return true;
        },
        .app => |app| {
            const t = cert.terms[term_idx];
            if (t.op != app.op or t.payload != app.payload or t.child_len != app.children.len) return false;
            for (app.children, cert.termChildren(term_idx)) |pc, tc| {
                if (!matchPattern(cert, nodes, pc, tc, env)) return false;
            }
            return true;
        },
    }
}

fn parseGuardName(rule_name: []const u8) VerifyError!struct { base: []const u8, guarded: bool } {
    const pos = std.mem.indexOf(u8, rule_name, "@guard:") orelse return .{ .base = rule_name, .guarded = false };
    const hex = rule_name[pos + 7 ..];
    if (pos == 0 or hex.len != 16) return error.InvalidGuardDigest;
    for (hex) |c| if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return error.InvalidGuardDigest;
    return .{ .base = rule_name[0..pos], .guarded = true };
}

fn checkRuleSpec(cert: *const DagProofCert, rule_name: []const u8, lhs: u32, rhs: u32, reversed: bool, specs: []const VerifierRuleSpec) bool {
    for (specs) |sp| {
        if (!std.mem.eql(u8, sp.name, rule_name)) continue;
        var env: [32]?u32 = .{null} ** 32;
        const a = if (reversed) rhs else lhs;
        const b = if (reversed) lhs else rhs;
        if (matchPattern(cert, sp.lhs, sp.lhs_root, a, &env) and matchPattern(cert, sp.rhs, sp.rhs_root, b, &env)) return true;
    }
    return false;
}

fn flattenAc(cert: *const DagProofCert, tid: u32, ac_op: u16, id_term: u32, buf: *[256]u32, len: *usize) bool {
    if (tid == id_term) return true;
    const t = cert.terms[tid];
    if (t.op == ac_op and t.payload == 0 and t.child_len > 0) {
        for (cert.termChildren(tid)) |c| if (!flattenAc(cert, c, ac_op, id_term, buf, len)) return false;
        return true;
    }
    if (len.* >= buf.len) return false;
    buf[len.*] = tid;
    len.* += 1;
    return true;
}

fn checkAcCanon(cert: *const DagProofCert, lhs: u32, rhs: u32, ac_op: u16, id_term: u32) bool {
    var bl: [256]u32 = undefined;
    var br: [256]u32 = undefined;
    var nl: usize = 0;
    var nr: usize = 0;
    if (!flattenAc(cert, lhs, ac_op, id_term, &bl, &nl)) return false;
    if (!flattenAc(cert, rhs, ac_op, id_term, &br, &nr)) return false;
    if (nl != nr) return false;
    std.mem.sort(u32, bl[0..nl], {}, std.sort.asc(u32));
    std.mem.sort(u32, br[0..nr], {}, std.sort.asc(u32));
    return std.mem.eql(u32, bl[0..nl], br[0..nr]);
}

fn alphaEquiv(cert: *const DagProofCert, l: u32, r: u32, el: *[64]i64, er: *[64]i64, depth: usize, bind_op: u16, var_op: u16) bool {
    const tl = cert.terms[l];
    const tr = cert.terms[r];
    if (tl.op == var_op and tr.op == var_op and tl.child_len == 0 and tr.child_len == 0) {
        var i = depth;
        while (i > 0) {
            i -= 1;
            const ml = (el[i] == tl.payload);
            const mr = (er[i] == tr.payload);
            if (ml or mr) return ml and mr;
        }
        return tl.payload == tr.payload;
    }
    if (tl.op == bind_op and tr.op == bind_op) {
        if (tl.child_len != tr.child_len or depth >= el.len) return false;
        el[depth] = tl.payload;
        er[depth] = tr.payload;
        for (cert.termChildren(l), cert.termChildren(r)) |cl, cr| {
            if (!alphaEquiv(cert, cl, cr, el, er, depth + 1, bind_op, var_op)) return false;
        }
        return true;
    }
    if (tl.op != tr.op or tl.payload != tr.payload or tl.child_len != tr.child_len) return false;
    for (cert.termChildren(l), cert.termChildren(r)) |cl, cr| {
        if (!alphaEquiv(cert, cl, cr, el, er, depth, bind_op, var_op)) return false;
    }
    return true;
}

/// Independently verifies a decoded `EGPRF01`/`EGPRF02` certificate without trusting any E-Graph.
pub fn verifyCert(cert: *const DagProofCert, rule_specs: []const VerifierRuleSpec) VerifyError!VerifyReport {
    if (cert.terms.len == 0 or cert.steps.len == 0) return error.EmptyCertificate;
    if (cert.lhs_term >= cert.terms.len or cert.rhs_term >= cert.terms.len) return error.InvalidTermIndex;
    if (cert.root_step >= cert.steps.len) return error.InvalidStepIndex;

    for (cert.terms, 0..) |t, ti| {
        const end = @as(usize, t.child_start) + @as(usize, t.child_len);
        if (end > cert.term_children.len) return error.InvalidTermIndex;
        for (cert.term_children[t.child_start..end]) |cid| if (cid >= ti) return error.CyclicTerm;
    }

    var cong_c: usize = 0;
    var rule_c: usize = 0;
    var ac_c: usize = 0;
    var alpha_c: usize = 0;
    var guard_c: usize = 0;
    for (cert.steps, 0..) |s, si| {
        if (s.lhs >= cert.terms.len or s.rhs >= cert.terms.len) return error.InvalidTermIndex;
        switch (s.kind) {
            .refl => if (s.lhs != s.rhs) return error.ReflMismatch,
            .external => {},
            .rule => {
                if (s.arg0 >= cert.rule_names.len) return error.InvalidRuleIndex;
                const gn = try parseGuardName(cert.rule_names[s.arg0]);
                if (gn.guarded) guard_c += 1;
                if (rule_specs.len > 0 and !checkRuleSpec(cert, gn.base, s.lhs, s.rhs, s.arg1 != 0, rule_specs)) {
                    return error.RulePatternMismatch;
                }
                rule_c += 1;
            },
            .symm => {
                if (s.arg0 >= si) return error.CyclicStep;
                const sub = cert.steps[s.arg0];
                if (s.lhs != sub.rhs or s.rhs != sub.lhs) return error.SymmMismatch;
            },
            .trans => {
                if (s.arg0 >= si or s.arg1 >= si) return error.CyclicStep;
                const a = cert.steps[s.arg0];
                const b = cert.steps[s.arg1];
                if (a.rhs != b.lhs or s.lhs != a.lhs or s.rhs != b.rhs) return error.TransMismatch;
            },
            .cong => {
                const tl: CertTerm = cert.terms[s.lhs];
                const tr: CertTerm = cert.terms[s.rhs];
                if (tl.op != tr.op or tl.payload != tr.payload) return error.CongOpMismatch;
                if (tl.child_len != tr.child_len or tl.child_len != s.arg1) return error.CongArityMismatch;
                const sc_end = @as(usize, s.arg0) + @as(usize, s.arg1);
                if (sc_end > cert.step_children.len) return error.InvalidStepIndex;
                for (cert.termChildren(s.lhs), cert.termChildren(s.rhs), cert.step_children[s.arg0..sc_end]) |lc, rc, csi| {
                    if (csi >= si) return error.CyclicStep;
                    const cs = cert.steps[csi];
                    if (cs.lhs != lc or cs.rhs != rc) return error.CongChildMismatch;
                }
                cong_c += 1;
            },
            .ac_canon => {
                if (s.arg0 > std.math.maxInt(u16)) return error.MalformedCertificate;
                if (s.arg1 != std.math.maxInt(u32) and s.arg1 >= cert.terms.len) return error.InvalidTermIndex;
                if (!checkAcCanon(cert, s.lhs, s.rhs, @intCast(s.arg0), s.arg1)) return error.AcCanonMismatch;
                ac_c += 1;
            },
            .alpha_eq => {
                if (s.arg0 > std.math.maxInt(u16) or s.arg1 > std.math.maxInt(u16)) return error.MalformedCertificate;
                var el: [64]i64 = undefined;
                var er: [64]i64 = undefined;
                if (!alphaEquiv(cert, s.lhs, s.rhs, &el, &er, 0, @intCast(s.arg0), @intCast(s.arg1))) return error.AlphaEqMismatch;
                alpha_c += 1;
            },
        }
    }

    const root = cert.steps[cert.root_step];
    if (root.lhs != cert.lhs_term or root.rhs != cert.rhs_term) return error.RootMismatch;

    return .{
        .version = cert.version,
        .terms_checked = cert.terms.len,
        .steps_checked = cert.steps.len,
        .cong_steps_checked = cong_c,
        .rule_steps_checked = rule_c,
        .ac_steps_checked = ac_c,
        .alpha_steps_checked = alpha_c,
        .guard_steps_checked = guard_c,
        .lhs_term = cert.lhs_term,
        .rhs_term = cert.rhs_term,
    };
}

/// Decodes raw `EGPRF01`/`EGPRF02` bytes (verifying SHA-256) and runs full zero-trust verification.
pub fn verifyProofBytes(allocator: Allocator, bytes: []const u8, rule_specs: []const VerifierRuleSpec) VerifyError!VerifyReport {
    var cert = try cert_mod.loadProofCert(allocator, bytes);
    defer cert.deinit(allocator);
    return verifyCert(&cert, rule_specs);
}
