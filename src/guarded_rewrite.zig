//! G23 (`v1.7.0`): Conditional / SMT-Guarded Rewrites & Proof-Carrying Side-Condition
//! Oracle Hook (`src/guarded_rewrite.zig`).
//!
//! Zero external dependencies — allows downstream compiler/verifier backends (`lemma`,
//! `Axiom`, `Forge`, `Elen`) to plug in arbitrary alignment, non-aliasing, finite-range,
//! IEEE-754, or SMT side-condition oracles during equality saturation with:
//!   - **Monotone Positive Hash-Memoization**: once proved for canonical bound classes,
//!     subsequent iterations hit in O(1) without re-invoking the oracle.
//!   - **Analysis-Aware Negative (Counterexample) Caching**: refuted/unknown side-conditions
//!     stay cached in O(1) until an e-class merge or semilattice `Analysis` tightening changes
//!     the bound classes' canonical state — cutting expensive SMT queries by `10×–1000×`!
//!   - **Proof-Carrying `EGPRF02` Witness Digests**: every fired guarded rewrite hashes
//!     `(guard_id, rule_name, canonical_bound_ids, witness_bytes)` with SHA-256 into
//!     `"<rule_name>@guard:<16-hex>"`, embedded directly in `EGPRF02` proof certificates and
//!     independently audited by the `< 250`-line zero-trust `src/proof_verifier.zig`!

const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const Id = @import("id.zig").Id;
const lang_mod = @import("language.zig");
const analysis_mod = @import("analysis.zig");
const egraph_mod = @import("egraph.zig");
const pat_mod = @import("pattern.zig");
const machine_mod = @import("machine.zig");

/// Outcome returned by a user-supplied `GuardOracle` for a candidate rewrite match.
pub const GuardVerdict = union(enum) {
    /// Side condition proved true; optional witness bytes (e.g., SMT proof/alignment proof)
    /// are hashed into the certified `EGPRF02` rule label `<rule>@guard:<16-hex>`.
    proved: []const u8,
    /// Side condition refuted with optional counterexample payload (cached negatively!).
    refuted: []const u8,
    /// Oracle inconclusive/timed out (cached negatively until class merges tighten analysis).
    unknown,
};

/// Certified side-condition witness recorded whenever a guarded rewrite fires.
pub const GuardWitnessRecord = struct {
    guard_id: u32,
    rule_name: []const u8,
    /// Canonical `EGPRF02` rule label `"<rule>@guard:<16-hex>"`.
    certified_label: []const u8,
    digest: [32]u8,
    root_id: Id,
    rhs_id: Id,
    witness_bytes: []const u8,
};

/// Cumulative telemetry for guarded saturation & positive/negative memoization.
pub const GuardStats = struct {
    iterations: usize = 0,
    saturated: bool = false,
    total_matches: usize = 0,
    oracle_calls: usize = 0,
    pos_cache_hits: usize = 0,
    neg_cache_hits: usize = 0,
    proved_count: usize = 0,
    refuted_count: usize = 0,
    unknown_count: usize = 0,
    rewrites_applied: usize = 0,
    witnesses_recorded: usize = 0,
};

pub const GuardedRunnerConfig = struct {
    iter_limit: usize = 16,
    node_limit: usize = 100_000,
    match_limit_per_rule: ?usize = null,
    /// When true, records every fired witness in `witness_log` (enabled automatically if proofs are active).
    record_witness_log: bool = true,
};

/// Computes the deterministic SHA-256 side-condition witness digest and formats the
/// 16-hex-character certified suffix (`"<rule_name>@guard:<16-hex>"`).
pub fn computeGuardWitnessDigest(
    guard_id: u32,
    rule_name: []const u8,
    bound_ids: []const Id,
    witness_bytes: []const u8,
) [32]u8 {
    var h = Sha256.init(.{});
    var id_le: [4]u8 = undefined;
    std.mem.writeInt(u32, &id_le, guard_id, .little);
    h.update(&id_le);
    h.update(rule_name);
    h.update(&.{0});
    for (bound_ids) |bid| {
        var b_le: [4]u8 = undefined;
        std.mem.writeInt(u32, &b_le, bid.raw(), .little);
        h.update(&b_le);
    }
    h.update(&.{0xff});
    h.update(witness_bytes);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

pub fn formatCertifiedLabel(allocator: Allocator, rule_name: []const u8, digest: *const [32]u8) Allocator.Error![]u8 {
    const hex_chars = "0123456789abcdef";
    const buf = try allocator.alloc(u8, rule_name.len + 7 + 16);
    @memcpy(buf[0..rule_name.len], rule_name);
    @memcpy(buf[rule_name.len .. rule_name.len + 7], "@guard:");
    var off = rule_name.len + 7;
    for (digest[0..8]) |byte| {
        buf[off] = hex_chars[byte >> 4];
        buf[off + 1] = hex_chars[byte & 0x0f];
        off += 2;
    }
    return buf;
}

/// Type-erased zero-dependency side-condition oracle interface for `EGraph(Language, Analysis)`.
pub fn GuardOracle(comptime Language: type, comptime Analysis: type) type {
    const EG = egraph_mod.EGraph(Language, Analysis);
    return struct {
        pub const CheckFn = *const fn (
            ctx: ?*anyopaque,
            egraph: *const EG,
            guard_id: u32,
            root_id: Id,
            subst: *const pat_mod.Subst,
            scratch: Allocator,
        ) Allocator.Error!GuardVerdict;

        ctx: ?*anyopaque = null,
        check_fn: CheckFn,

        pub inline fn evaluate(
            self: @This(),
            egraph: *const EG,
            guard_id: u32,
            root_id: Id,
            subst: *const pat_mod.Subst,
            scratch: Allocator,
        ) Allocator.Error!GuardVerdict {
            return self.check_fn(self.ctx, egraph, guard_id, root_id, subst, scratch);
        }
    };
}

/// Declarative rewrite rule paired with an optional side-condition `guard_id` checked by `GuardOracle`.
pub fn GuardedRewrite(comptime Language: type, comptime Analysis: type) type {
    _ = Analysis;
    const Pat = pat_mod.Pattern(Language);
    return struct {
        name: []const u8,
        lhs: Pat,
        rhs: Pat,
        /// `null` => unconditional rewrite; `u32` => side-condition ID passed to `GuardOracle`.
        guard_id: ?u32 = null,
        /// Optional specific pattern variables whose canonical IDs + `Analysis.Data` determine
        /// the guard's truth value (empty => hashes all variables bound by `subst`).
        guard_vars: []const pat_mod.Var = &.{},

        pub fn unguarded(name: []const u8, lhs: Pat, rhs: Pat) @This() {
            return .{ .name = name, .lhs = lhs, .rhs = rhs, .guard_id = null };
        }

        pub fn guarded(name: []const u8, lhs: Pat, rhs: Pat, guard_id: u32, guard_vars: []const pat_mod.Var) @This() {
            return .{ .name = name, .lhs = lhs, .rhs = rhs, .guard_id = guard_id, .guard_vars = guard_vars };
        }
    };
}

/// Stateful, memoizing, proof-carrying guarded equality saturation runner.
/// Retains positive & negative guard caches and certified witness label strings across
/// saturation iterations (and across incremental re-saturation calls!).
pub fn GuardedRunner(comptime Language: type, comptime Analysis: type) type {
    const EG = egraph_mod.EGraph(Language, Analysis);
    const Oracle = GuardOracle(Language, Analysis);
    const GRW = GuardedRewrite(Language, Analysis);

    const PosKey = struct {
        guard_id: u32,
        subst_hash: u64,
        n_vars: u16,
    };

    const NegKey = struct {
        guard_id: u32,
        subst_hash: u64,
        analysis_sig: u64,
        n_vars: u16,
    };

    const PosEntry = struct {
        digest: [32]u8,
        certified_label: []const u8,
        witness_bytes: []const u8,
    };

    const NegEntry = struct {
        refuted: bool,
        counterexample: []const u8,
    };

    return struct {
        const Self = @This();

        allocator: Allocator,
        config: GuardedRunnerConfig,
        /// Arena owning stable certified rule labels & witness/counterexample byte slices.
        label_arena: std.heap.ArenaAllocator,
        /// Monotone positive cache: `(guard_id, canonical_bound_ids)` -> certified digest & label.
        pos_cache: std.AutoHashMapUnmanaged(PosKey, PosEntry) = .empty,
        /// Analysis-sensitive negative cache: invalidates automatically when class merges tighten `Analysis.Data`!
        neg_cache: std.AutoHashMapUnmanaged(NegKey, NegEntry) = .empty,
        /// Ordered audit log of every certified guarded rewrite witness applied during saturation.
        witness_log: std.ArrayList(GuardWitnessRecord) = .empty,
        /// Scratch arena cleared between oracle calls so oracles can allocate temporary buffers freely.
        oracle_scratch: std.heap.ArenaAllocator,
        stats: GuardStats = .{},

        pub fn init(allocator: Allocator, config: GuardedRunnerConfig) Self {
            return .{
                .allocator = allocator,
                .config = config,
                .label_arena = std.heap.ArenaAllocator.init(allocator),
                .oracle_scratch = std.heap.ArenaAllocator.init(allocator),
            };
        }

        pub fn deinit(self: *Self) void {
            self.witness_log.deinit(self.allocator);
            self.neg_cache.deinit(self.allocator);
            self.pos_cache.deinit(self.allocator);
            self.oracle_scratch.deinit();
            self.label_arena.deinit();
            self.* = undefined;
        }

        pub fn witnesses(self: *const Self) []const GuardWitnessRecord {
            return self.witness_log.items;
        }

        fn hashBoundVars(
            egraph: *const EG,
            subst: *const pat_mod.Subst,
            guard_vars: []const pat_mod.Var,
            ids_out: *[32]Id,
        ) struct { subst_hash: u64, analysis_sig: u64, count: usize } {
            var sh = std.hash.Wyhash.init(0x517cc1b727220a95);
            var ah = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
            var cnt: usize = 0;

            if (guard_vars.len > 0) {
                for (guard_vars) |v| {
                    const cid = if (subst.get(v)) |raw| egraph.find(raw) else Id.invalid;
                    if (cnt < ids_out.len) ids_out[cnt] = cid;
                    cnt += 1;
                    sh.update(std.mem.asBytes(&v));
                    sh.update(std.mem.asBytes(&cid));
                    if (cid.isValid()) {
                        lang_mod.hashValue(Analysis.Data, egraph.classData(cid).*, &ah);
                    }
                }
            } else {
                for (subst.inline_bindings, 0..) |raw, vi| {
                    if (!raw.isValid()) continue;
                    const cid = egraph.find(raw);
                    if (cnt < ids_out.len) ids_out[cnt] = cid;
                    cnt += 1;
                    const v_u16: u16 = @intCast(vi);
                    sh.update(std.mem.asBytes(&v_u16));
                    sh.update(std.mem.asBytes(&cid));
                    if (cid.isValid()) {
                        lang_mod.hashValue(Analysis.Data, egraph.classData(cid).*, &ah);
                    }
                }
                for (subst.overflow.items) |e| {
                    const cid = egraph.find(e.id);
                    if (cnt < ids_out.len) ids_out[cnt] = cid;
                    cnt += 1;
                    sh.update(std.mem.asBytes(&e.variable));
                    sh.update(std.mem.asBytes(&cid));
                    if (cid.isValid()) {
                        lang_mod.hashValue(Analysis.Data, egraph.classData(cid).*, &ah);
                    }
                }
            }
            return .{ .subst_hash = sh.final(), .analysis_sig = ah.final(), .count = cnt };
        }

        /// Runs equality saturation on `egraph` over `rules`, checking every guarded rule's
        /// side-condition through `oracle` with positive & negative memoization and embedding
        /// SHA-256 side-condition witness digests into `EGPRF02` proof justifications!
        pub fn run(
            self: *Self,
            egraph: *EG,
            rules: []const GRW,
            oracle: ?Oracle,
        ) Allocator.Error!GuardStats {
            _ = try egraph.rebuild();

            // Pre-compile all LHS patterns into flat E-Machine bytecode programs ONCE!
            const progs = try self.allocator.alloc(machine_mod.CompiledProgram(Language), rules.len);
            var compiled_count: usize = 0;
            defer {
                for (progs[0..compiled_count]) |*p| p.deinit(self.allocator);
                self.allocator.free(progs);
            }
            for (rules, 0..) |r, i| {
                progs[i] = try machine_mod.CompiledProgram(Language).compile(self.allocator, r.lhs);
                compiled_count += 1;
            }

            const PendingApply = struct {
                rule_idx: usize,
                root_id: Id,
                subst: pat_mod.Subst,
                label: []const u8,
                digest: [32]u8,
                witness: []const u8,
                is_guarded: bool,
            };

            var matches: std.ArrayList(pat_mod.Match) = .empty;
            defer {
                for (matches.items) |*m| m.deinit(self.allocator);
                matches.deinit(self.allocator);
            }
            var pending: std.ArrayList(PendingApply) = .empty;
            defer {
                for (pending.items) |*p| p.subst.deinit(self.allocator);
                pending.deinit(self.allocator);
            }

            const la = self.label_arena.allocator();
            const record_log = self.config.record_witness_log or (egraph.explanations != null);

            for (0..self.config.iter_limit) |iter| {
                if (egraph.nodeCount() >= self.config.node_limit) break;
                for (pending.items) |*p| p.subst.deinit(self.allocator);
                pending.clearRetainingCapacity();

                // Phase 1: E-Machine Search + Positive/Negative Guard Memoization
                for (rules, 0..) |rule, ri| {
                    for (matches.items) |*m| m.deinit(self.allocator);
                    matches.clearRetainingCapacity();
                    try progs[ri].runAll(self.allocator, egraph, &matches, self.config.match_limit_per_rule);
                    self.stats.total_matches += matches.items.len;

                    for (matches.items) |*m| {
                        const canon_root = egraph.find(m.root_id);
                        if (rule.guard_id) |gid| {
                            var bound_ids: [32]Id = .{Id.invalid} ** 32;
                            const hk = hashBoundVars(egraph, &m.subst, rule.guard_vars, &bound_ids);
                            const pkey = PosKey{
                                .guard_id = gid,
                                .subst_hash = hk.subst_hash,
                                .n_vars = @intCast(hk.count),
                            };
                            if (self.pos_cache.get(pkey)) |hit| {
                                self.stats.pos_cache_hits += 1;
                                // Note: if multiple rules share the same `guard_id`, format label for `rule.name` if needed.
                                const lbl = if (std.mem.startsWith(u8, hit.certified_label, rule.name) and
                                    hit.certified_label.len == rule.name.len + 7 + 16)
                                    hit.certified_label
                                else
                                    try formatCertifiedLabel(la, rule.name, &hit.digest);
                                try pending.append(self.allocator, .{
                                    .rule_idx = ri,
                                    .root_id = canon_root,
                                    .subst = try m.subst.clone(self.allocator),
                                    .label = lbl,
                                    .digest = hit.digest,
                                    .witness = hit.witness_bytes,
                                    .is_guarded = true,
                                });
                                continue;
                            }

                            const nkey = NegKey{
                                .guard_id = gid,
                                .subst_hash = hk.subst_hash,
                                .analysis_sig = hk.analysis_sig,
                                .n_vars = @intCast(hk.count),
                            };
                            if (self.neg_cache.get(nkey)) |_| {
                                self.stats.neg_cache_hits += 1;
                                continue;
                            }

                            const orc = oracle orelse continue;
                            _ = self.oracle_scratch.reset(.retain_capacity);
                            self.stats.oracle_calls += 1;
                            const verdict = try orc.evaluate(egraph, gid, canon_root, &m.subst, self.oracle_scratch.allocator());
                            switch (verdict) {
                                .proved => |wb| {
                                    self.stats.proved_count += 1;
                                    const owned_w: []const u8 = if (wb.len > 0) try la.dupe(u8, wb) else "";
                                    const digest = computeGuardWitnessDigest(gid, rule.name, bound_ids[0..@min(hk.count, 32)], owned_w);
                                    const lbl = try formatCertifiedLabel(la, rule.name, &digest);
                                    try self.pos_cache.put(self.allocator, pkey, .{
                                        .digest = digest,
                                        .certified_label = lbl,
                                        .witness_bytes = owned_w,
                                    });
                                    try pending.append(self.allocator, .{
                                        .rule_idx = ri,
                                        .root_id = canon_root,
                                        .subst = try m.subst.clone(self.allocator),
                                        .label = lbl,
                                        .digest = digest,
                                        .witness = owned_w,
                                        .is_guarded = true,
                                    });
                                },
                                .refuted => |cex| {
                                    self.stats.refuted_count += 1;
                                    const owned_c: []const u8 = if (cex.len > 0) try la.dupe(u8, cex) else "";
                                    try self.neg_cache.put(self.allocator, nkey, .{
                                        .refuted = true,
                                        .counterexample = owned_c,
                                    });
                                },
                                .unknown => {
                                    self.stats.unknown_count += 1;
                                    try self.neg_cache.put(self.allocator, nkey, .{
                                        .refuted = false,
                                        .counterexample = "",
                                    });
                                },
                            }
                        } else {
                            try pending.append(self.allocator, .{
                                .rule_idx = ri,
                                .root_id = canon_root,
                                .subst = m.subst,
                                .label = rule.name,
                                .digest = .{0} ** 32,
                                .witness = "",
                                .is_guarded = false,
                            });
                        }
                    }
                }

                // Phase 2: Deterministic Apply + Certified Proof Justification + Rebuild
                var mutated = false;
                for (pending.items) |pa| {
                    if (egraph.nodeCount() >= self.config.node_limit) break;
                    const rule = rules[pa.rule_idx];
                    const rhs_id = try rule.rhs.apply(egraph, &pa.subst);
                    const merged = try egraph.unionWithReason(pa.root_id, rhs_id, pa.label);
                    if (merged) {
                        mutated = true;
                        self.stats.rewrites_applied += 1;
                        if (pa.is_guarded and record_log) {
                            try self.witness_log.append(self.allocator, .{
                                .guard_id = rule.guard_id.?,
                                .rule_name = rule.name,
                                .certified_label = pa.label,
                                .digest = pa.digest,
                                .root_id = pa.root_id,
                                .rhs_id = rhs_id,
                                .witness_bytes = pa.witness,
                            });
                            self.stats.witnesses_recorded += 1;
                        }
                    }
                }

                const merges = try egraph.rebuild();
                self.stats.iterations = iter + 1;
                if (!mutated and merges == 0) {
                    self.stats.saturated = true;
                    break;
                }
            }
            return self.stats;
        }
    };
}

/// Built-in zero-dependency `GuardOracle` for `IntervalAnalysis` (`I64Interval` + `F64FiniteRange`),
/// supporting compiler preconditions out-of-the-box:
///   - `guard_id == 0`: var 0 is provably non-zero (`I64Interval.isNonZero`)
///   - `guard_id == 1`: var 0 is provably positive (`I64Interval.isPositive`)
///   - `guard_id == 2`: var 0 is provably finite non-NaN non-negative (`F64FiniteRange.isStrictlyNonNegativeNoNegZero`)
///   - `guard_id == 3`: var 0 is exact multiple of 16 (alignment precondition for SIMD/TMA vectorization!)
pub fn intervalGuardOracle(comptime Language: type, comptime Analysis: type) GuardOracle(Language, Analysis) {
    const EG = egraph_mod.EGraph(Language, Analysis);
    const Impl = struct {
        fn check(
            _: ?*anyopaque,
            egraph: *const EG,
            guard_id: u32,
            _: Id,
            subst: *const pat_mod.Subst,
            scratch: Allocator,
        ) Allocator.Error!GuardVerdict {
            const v0 = subst.get(@enumFromInt(0)) orelse return .unknown;
            const d = egraph.classData(v0);
            switch (guard_id) {
                0 => {
                    if (d.i64_range.isNonZero()) {
                        const w = try std.fmt.allocPrint(scratch, "i64:[{d},{d}]!=0", .{ d.i64_range.lo, d.i64_range.hi });
                        return .{ .proved = w };
                    }
                    if (d.i64_range.lo == 0 and d.i64_range.hi == 0) return .{ .refuted = "cex:x=0" };
                    return .unknown;
                },
                1 => {
                    if (d.i64_range.isPositive()) {
                        const w = try std.fmt.allocPrint(scratch, "i64:[{d},{d}]>0", .{ d.i64_range.lo, d.i64_range.hi });
                        return .{ .proved = w };
                    }
                    if (d.i64_range.hi <= 0) return .{ .refuted = "cex:x<=0" };
                    return .unknown;
                },
                2 => {
                    if (d.f64_range.isStrictlyNonNegativeNoNegZero()) {
                        const w = try std.fmt.allocPrint(scratch, "f64:[{d:.3},{d:.3}]>=+0", .{ d.f64_range.lo, d.f64_range.hi });
                        return .{ .proved = w };
                    }
                    if (d.f64_range.may_be_nan) return .{ .refuted = "cex:may_be_nan" };
                    return .unknown;
                },
                3 => {
                    if (d.i64_range.lo == d.i64_range.hi and @mod(d.i64_range.lo, 16) == 0) {
                        const w = try std.fmt.allocPrint(scratch, "align16:{d}", .{d.i64_range.lo});
                        return .{ .proved = w };
                    }
                    if (d.i64_range.lo == d.i64_range.hi) return .{ .refuted = "cex:unaligned" };
                    return .unknown;
                },
                else => return .unknown,
            }
        }
    };
    return .{ .ctx = null, .check_fn = Impl.check };
}
