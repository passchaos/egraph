//! Independent Zero-Trust `EGPRF01` Proof Certificate Verifier (< 200 lines).
//!
//! Deliberately imports ZERO `EGraph` or `UnionFind` code: verifies SHA-256
//! integrity, topological acyclicity of every term & proof step, reflexivity,
//! symmetry, transitivity endpoint equality, exact structural congruence over
//! every child sub-proof, and optional ground rewrite-pattern soundness from scratch.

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
    RootMismatch,
    RulePatternMismatch,
} || cert_mod.CertError;

/// Optional ground rewrite-pattern specification for zero-trust `.rule` step checking.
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
    terms_checked: usize,
    steps_checked: usize,
    cong_steps_checked: usize,
    rule_steps_checked: usize,
    lhs_term: u32,
    rhs_term: u32,
};

fn matchPattern(
    cert: *const DagProofCert,
    nodes: []const PatternNode,
    pat_idx: u32,
    term_idx: u32,
    env: *[32]?u32,
) bool {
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
            const ch = cert.term_children[t.child_start .. t.child_start + t.child_len];
            for (app.children, ch) |pc, tc| {
                if (!matchPattern(cert, nodes, pc, tc, env)) return false;
            }
            return true;
        },
    }
}

fn checkRuleSpec(cert: *const DagProofCert, rule_name: []const u8, lhs: u32, rhs: u32, reversed: bool, specs: []const VerifierRuleSpec) bool {
    for (specs) |sp| {
        if (!std.mem.eql(u8, sp.name, rule_name)) continue;
        var env: [32]?u32 = .{null} ** 32;
        const first_t = if (reversed) rhs else lhs;
        const second_t = if (reversed) lhs else rhs;
        if (matchPattern(cert, sp.lhs, sp.lhs_root, first_t, &env) and
            matchPattern(cert, sp.rhs, sp.rhs_root, second_t, &env))
        {
            return true;
        }
    }
    return false;
}

/// Independently verifies a decoded `DagProofCert` without trusting `EGraph` or `UnionFind`.
/// When `rule_specs` is non-empty, every `.rule` step is also verified against the
/// declared rewrite pattern specification (rejecting forged rewrite steps).
pub fn verifyCert(cert: *const DagProofCert, rule_specs: []const VerifierRuleSpec) VerifyError!VerifyReport {
    if (cert.terms.len == 0 or cert.steps.len == 0) return error.EmptyCertificate;
    if (cert.lhs_term >= cert.terms.len or cert.rhs_term >= cert.terms.len) return error.InvalidTermIndex;
    if (cert.root_step >= cert.steps.len) return error.InvalidStepIndex;

    // 1. Verify topological acyclicity and child bounds of every ground term.
    for (cert.terms, 0..) |t, ti| {
        const end = @as(usize, t.child_start) + @as(usize, t.child_len);
        if (end > cert.term_children.len) return error.InvalidTermIndex;
        for (cert.term_children[t.child_start..end]) |cid| {
            if (cid >= ti) return error.CyclicTerm;
        }
    }

    // 2. Independently audit every proof step in topological DAG order.
    var cong_checked: usize = 0;
    var rule_checked: usize = 0;
    for (cert.steps, 0..) |s, si| {
        if (s.lhs >= cert.terms.len or s.rhs >= cert.terms.len) return error.InvalidTermIndex;
        switch (s.kind) {
            .refl => {
                if (s.lhs != s.rhs) return error.ReflMismatch;
            },
            .external => {},
            .rule => {
                if (s.arg0 >= cert.rule_names.len) return error.InvalidRuleIndex;
                if (rule_specs.len > 0) {
                    const rname = cert.rule_names[s.arg0];
                    if (!checkRuleSpec(cert, rname, s.lhs, s.rhs, s.arg1 != 0, rule_specs)) {
                        return error.RulePatternMismatch;
                    }
                }
                rule_checked += 1;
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
                const lc = cert.term_children[tl.child_start .. tl.child_start + tl.child_len];
                const rc = cert.term_children[tr.child_start .. tr.child_start + tr.child_len];
                const sc = cert.step_children[s.arg0..sc_end];
                for (lc, rc, sc) |l_child, r_child, cstep_idx| {
                    if (cstep_idx >= si) return error.CyclicStep;
                    const cs = cert.steps[cstep_idx];
                    if (cs.lhs != l_child or cs.rhs != r_child) return error.CongChildMismatch;
                }
                cong_checked += 1;
            },
        }
    }

    // 3. Verify root proof step proves the declared goal `lhs_term == rhs_term`.
    const root = cert.steps[cert.root_step];
    if (root.lhs != cert.lhs_term or root.rhs != cert.rhs_term) return error.RootMismatch;

    return .{
        .terms_checked = cert.terms.len,
        .steps_checked = cert.steps.len,
        .cong_steps_checked = cong_checked,
        .rule_steps_checked = rule_checked,
        .lhs_term = cert.lhs_term,
        .rhs_term = cert.rhs_term,
    };
}

/// Decodes raw `EGPRF01` bytes (verifying SHA-256) and runs full zero-trust verification.
pub fn verifyProofBytes(allocator: Allocator, bytes: []const u8, rule_specs: []const VerifierRuleSpec) VerifyError!VerifyReport {
    var cert = try cert_mod.loadProofCert(allocator, bytes);
    defer cert.deinit(allocator);
    return verifyCert(&cert, rule_specs);
}
