//! Zero-Dependency `egglog`-Style S-Expression DSL Engine (`src/cli_dsl.zig`).
//!
//! Powers the standalone `zig-out/bin/egraph` CLI AND embeds cleanly into any Zig
//! program or exhaustive OOM test suite. Supports:
//! - `(datatype Name (Ctor Type1 ...) ...)` — dynamic constructors backed by `EGraph(DynNode, NoAnalysis)`
//! - `(relation Name (Type1 ...) [:merge min|max|sum_sat|bit_or|bit_and])` & `(function Name (K...) V [:merge ...])`
//! - `(let name expr)`, `(union e1 e2)`, `(set (Rel k...) val)`, `(delete (Rel k...))`, `(subsume (Rel k...))`
//! - `(rewrite lhs rhs)` — algebraic e-graph rewrite rules with automatic variable binding
//! - `(rule (body... (not neg...) (!= a b) ...) (head...))` — relational rules with stratified anti-join
//! - `(run N)` — saturates both `EGraph` rules and stratified relational rules up to `N` iterations
//! - `(extract expr)` — optimal `TreeExtractor` extraction formatted as S-expression
//! - `(query (Rel ...))` — Free-Join relational query output
//! - `(check (= e1 e2))` & `(check (Rel v1 ...))` — assertion checks (`error.CheckFailed` on mismatch)
//! - `(set-cost Ctor latency)` & `(set-resource Ctor dim amount)` — nonnegative cost/resource tables
//! - `(extract-treewidth expr [max_tw])` & `(extract-budget expr (totals...) [(node_caps...)])`
//!   — exact shared-DAG extraction; `(roots e1 e2 ...)` selects multiple outputs
//! - `(slotted-add name op (binders...) (slots...) (children...))`, `(slotted-union a b)`,
//!   `(slotted-check-equiv a b)` — slot-mapped tensor/lambda graph construction
//! - `(save-snapshot "path" [:slotted])`, `(load-snapshot "path")`, `(verify-snapshot "path")`
//!   — SHA-256 `EGRPH01`/`EGRPH02` binary persistence (schemas/names stay in the session)

const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;
const EGraph = @import("egraph.zig").EGraph;
const NoAnalysis = @import("analysis.zig").NoAnalysis;
const pat_mod = @import("pattern.zig");
const Pattern = pat_mod.Pattern;
const OwnedPattern = pat_mod.OwnedPattern;
const PatternBuilder = pat_mod.PatternBuilder;
const Rewrite = pat_mod.Rewrite;
const Runner = @import("runner.zig").Runner;
const extract_mod = @import("extract.zig");
const AstSize = extract_mod.AstSize;
const TreeExtractor = extract_mod.TreeExtractor;
const rel = @import("relational.zig");
const snap = @import("snapshot.zig");
const slotted_mod = @import("slotted.zig");
const treewidth_mod = @import("treewidth.zig");
const optimal_mod = @import("optimal_extract.zig");
const stream_mod = @import("stream_extract.zig");
const hw_sched = @import("extract_schedule.zig");
const dred_mod = @import("relational_dred.zig");
const proof_cert_mod = @import("proof_cert.zig");
const proof_verifier_mod = @import("proof_verifier.zig");
const branch_cut_mod = @import("extract_branch_cut.zig");
const adaptive_mod = @import("adaptive_runner.zig");
const ro_mod = @import("readonly_view.zig");
const auto_mod = @import("extract_auto.zig");
const hybrid_extract_mod = @import("extract_hybrid.zig");
const parallel_mod = @import("parallel.zig");

/// Compact pure-value dynamic AST e-node compatible with `DefaultCodec` (`EGRPH01` snapshots),
/// `FlatHashcons`, `CompiledProgram` E-Machine, and `TreeExtractor`/`DagExtractor`.
pub const DynNode = struct {
    pub const op_int: u16 = 0;
    pub const op_sym: u16 = 1;
    pub const op_ctor_base: u16 = 2;
    pub const max_arity: usize = 4;

    op: u16,
    payload: i64 = 0,
    children_buf: [max_arity]Id = .{ .invalid, .invalid, .invalid, .invalid },
    arity: u8 = 0,

    pub fn children(self: *const DynNode) []const Id {
        return self.children_buf[0..self.arity];
    }

    pub fn childrenMut(self: *DynNode) []Id {
        return self.children_buf[0..self.arity];
    }

    pub fn opTag(self: *const DynNode) u32 {
        return self.op;
    }

    pub fn makeInt(v: i64) DynNode {
        return .{ .op = op_int, .payload = v, .arity = 0 };
    }

    pub fn makeSym(sym_id: u32) DynNode {
        return .{ .op = op_sym, .payload = @intCast(sym_id), .arity = 0 };
    }

    pub fn makeCtor(op: u16, args: []const Id) DynNode {
        var n = DynNode{ .op = op, .payload = 0, .arity = @intCast(args.len) };
        for (args, 0..) |a, i| n.children_buf[i] = a;
        return n;
    }
};

pub const DslError = Allocator.Error || snap.SnapshotError || rel.StratificationError || extract_mod.ExtractError || extract_mod.ConstrainedExtractError || treewidth_mod.TreewidthError || stream_mod.StreamError || dred_mod.DRedError || proof_verifier_mod.VerifyError || branch_cut_mod.BranchCutError || auto_mod.AutoExtractError || error{
    SyntaxError,
    UnknownCommand,
    UnknownSymbol,
    UnknownRelation,
    ArityMismatch,
    CheckFailed,
    SnapshotIoError,
    UnsupportedFeature,
};

pub const SExpr = union(enum) {
    int: i64,
    str: []const u8,
    sym: []const u8,
    list: []SExpr,

    pub fn deinit(self: *SExpr, allocator: Allocator) void {
        switch (self.*) {
            .list => |items| {
                for (items) |*it| it.deinit(allocator);
                allocator.free(items);
            },
            .str => |s| allocator.free(s),
            .sym => |s| allocator.free(s),
            .int => {},
        }
    }
};

/// Parses a sequence of top-level S-expressions (ignoring `; ...` line comments).
pub fn parseProgram(allocator: Allocator, src: []const u8) (Allocator.Error || error{SyntaxError})![]SExpr {
    var forms: std.ArrayList(SExpr) = .empty;
    errdefer {
        for (forms.items) |*f| f.deinit(allocator);
        forms.deinit(allocator);
    }

    var pos: usize = 0;
    while (true) {
        skipWsAndComments(src, &pos);
        if (pos >= src.len) break;
        var expr = try parseOne(allocator, src, &pos);
        errdefer expr.deinit(allocator);
        try forms.append(allocator, expr);
    }
    return forms.toOwnedSlice(allocator);
}

fn skipWsAndComments(src: []const u8, pos: *usize) void {
    while (pos.* < src.len) {
        const c = src[pos.*];
        if (c == ' ' or c == '\t' or c == '\n' or c == '\r') {
            pos.* += 1;
        } else if (c == ';') {
            while (pos.* < src.len and src[pos.*] != '\n') pos.* += 1;
        } else {
            break;
        }
    }
}

fn parseOne(allocator: Allocator, src: []const u8, pos: *usize) (Allocator.Error || error{SyntaxError})!SExpr {
    skipWsAndComments(src, pos);
    if (pos.* >= src.len) return error.SyntaxError;

    const c = src[pos.*];
    if (c == '(') {
        pos.* += 1;
        var list: std.ArrayList(SExpr) = .empty;
        errdefer {
            for (list.items) |*it| it.deinit(allocator);
            list.deinit(allocator);
        }
        while (true) {
            skipWsAndComments(src, pos);
            if (pos.* >= src.len) return error.SyntaxError;
            if (src[pos.*] == ')') {
                pos.* += 1;
                return .{ .list = try list.toOwnedSlice(allocator) };
            }
            var child = try parseOne(allocator, src, pos);
            errdefer child.deinit(allocator);
            try list.append(allocator, child);
        }
    }
    if (c == ')') return error.SyntaxError;

    if (c == '"') {
        pos.* += 1;
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        while (pos.* < src.len and src[pos.*] != '"') {
            if (src[pos.*] == '\\' and pos.* + 1 < src.len) {
                pos.* += 1;
                const esc = switch (src[pos.*]) {
                    'n' => @as(u8, '\n'),
                    't' => @as(u8, '\t'),
                    'r' => @as(u8, '\r'),
                    '"' => @as(u8, '"'),
                    '\\' => @as(u8, '\\'),
                    else => src[pos.*],
                };
                try out.append(allocator, esc);
                pos.* += 1;
            } else {
                try out.append(allocator, src[pos.*]);
                pos.* += 1;
            }
        }
        if (pos.* >= src.len or src[pos.*] != '"') return error.SyntaxError;
        pos.* += 1;
        return .{ .str = try out.toOwnedSlice(allocator) };
    }

    // Atom: integer or symbol.
    const start = pos.*;
    while (pos.* < src.len) {
        const ch = src[pos.*];
        if (ch == ' ' or ch == '\t' or ch == '\n' or ch == '\r' or ch == '(' or ch == ')' or ch == ';' or ch == '"') break;
        pos.* += 1;
    }
    const tok = src[start..pos.*];
    if (tok.len == 0) return error.SyntaxError;

    if (std.fmt.parseInt(i64, tok, 10)) |num| {
        return .{ .int = num };
    } else |_| {}

    const owned_sym = try allocator.dupe(u8, tok);
    return .{ .sym = owned_sym };
}

const CtorInfo = struct {
    name: []u8,
    op: u16,
    arity: u8,
    cost: f64 = 1.0,
    resources: [4]f64 = .{ 0.0, 0.0, 0.0, 0.0 },
    output_bytes: u64 = 0,
    scratch_bytes: u64 = 0,
    alias_input: ?u32 = null,
    output_regs: u32 = 0,
    scratch_regs: u32 = 0,
    stream_mask: u8 = 0xff,
};

pub const DslTelemetry = struct {
    commands_executed: usize = 0,
    checks_passed: usize = 0,
    dred_checks: usize = 0,
    dred_overdeleted: usize = 0,
    dred_rederived: usize = 0,
    peak_extractions: usize = 0,
    stream_extractions: usize = 0,
    hw_schedule_extractions: usize = 0,
    proofs_verified: usize = 0,
};

const StoredRewrite = struct {
    name: []u8,
    lhs: OwnedPattern(DynNode),
    rhs: OwnedPattern(DynNode),

    fn deinit(self: *StoredRewrite, allocator: Allocator) void {
        allocator.free(self.name);
        self.lhs.deinit(allocator);
        self.rhs.deinit(allocator);
    }
};

const StoredRelRule = struct {
    name: []u8,
    atoms: []rel.Atom,
    atom_terms: [][]rel.QueryTerm,
    not_in: []rel.NegatedAtom,
    neg_terms: [][]rel.QueryTerm,
    filters: []rel.Filter,
    actions: []rel.RuleAction,
    action_args: [][]rel.ActionTerm,

    fn deinit(self: *StoredRelRule, allocator: Allocator) void {
        allocator.free(self.name);
        for (self.atom_terms) |ts| allocator.free(ts);
        allocator.free(self.atom_terms);
        allocator.free(self.atoms);
        for (self.neg_terms) |ts| allocator.free(ts);
        allocator.free(self.neg_terms);
        allocator.free(self.not_in);
        allocator.free(self.filters);
        for (self.action_args) |as| allocator.free(as);
        allocator.free(self.action_args);
        allocator.free(self.actions);
    }

    fn asRule(self: *const StoredRelRule) rel.RelationalRule {
        return .{
            .name = self.name,
            .query = .{
                .atoms = self.atoms,
                .filters = self.filters,
                .not_in = self.not_in,
            },
            .actions = self.actions,
        };
    }
};

/// Optional host I/O callbacks for `(save-snapshot ...)` and `(load-snapshot ...)`.
/// When `null`, `DslSession` stores snapshots in an in-memory map keyed by path
/// (making unit & exhaustive OOM testing 100% deterministic with zero filesystem side effects!).
pub const FileHooks = struct {
    ctx: ?*anyopaque = null,
    writeFile: *const fn (ctx: ?*anyopaque, path: []const u8, bytes: []const u8) anyerror!void,
    readFile: *const fn (ctx: ?*anyopaque, allocator: Allocator, path: []const u8) anyerror![]u8,
};

/// Stateful `egglog`-style evaluator combining classic/slotted e-graphs, relational
/// queries, exact treewidth/multi-budget extraction, and `EGRPH01`/`EGRPH02` snapshots.
pub const DslSession = struct {
    allocator: Allocator,
    egraph: EGraph(DynNode, NoAnalysis),
    slotted: slotted_mod.SlottedEGraph,
    slotted_bindings: std.StringHashMapUnmanaged(slotted_mod.AppliedId) = .empty,
    db: rel.Database,
    ctors: std.ArrayList(CtorInfo) = .empty,
    ctor_by_name: std.StringHashMapUnmanaged(usize) = .empty,
    symbols: std.ArrayList([]u8) = .empty,
    sym_by_name: std.StringHashMapUnmanaged(u32) = .empty,
    bindings: std.StringHashMapUnmanaged(Id) = .empty,
    binding_keys: std.ArrayList([]u8) = .empty,
    rel_by_name: std.StringHashMapUnmanaged(rel.TableId) = .empty,
    rel_names: std.ArrayList([]u8) = .empty,
    rewrites: std.ArrayList(StoredRewrite) = .empty,
    rel_rules: std.ArrayList(StoredRelRule) = .empty,
    mem_snapshots: std.StringHashMapUnmanaged([]u8) = .empty,
    file_hooks: ?FileHooks = null,
    telemetry: DslTelemetry = .{},

    pub fn init(allocator: Allocator) DslSession {
        return .{
            .allocator = allocator,
            .egraph = EGraph(DynNode, NoAnalysis).init(allocator),
            .slotted = slotted_mod.SlottedEGraph.init(allocator),
            .db = rel.Database.init(allocator),
        };
    }

    pub fn initWithFileHooks(allocator: Allocator, hooks: FileHooks) DslSession {
        var s = init(allocator);
        s.file_hooks = hooks;
        return s;
    }

    pub fn deinit(self: *DslSession) void {
        self.egraph.deinit();
        var sbit = self.slotted_bindings.iterator();
        while (sbit.next()) |e| {
            self.allocator.free(e.key_ptr.*);
            e.value_ptr.deinit(self.allocator);
        }
        self.slotted_bindings.deinit(self.allocator);
        self.slotted.deinit();
        self.db.deinit();

        for (self.ctors.items) |c| self.allocator.free(c.name);
        self.ctors.deinit(self.allocator);
        self.ctor_by_name.deinit(self.allocator);

        for (self.symbols.items) |s| self.allocator.free(s);
        self.symbols.deinit(self.allocator);
        self.sym_by_name.deinit(self.allocator);

        for (self.binding_keys.items) |k| self.allocator.free(k);
        self.binding_keys.deinit(self.allocator);
        self.bindings.deinit(self.allocator);

        for (self.rel_names.items) |n| self.allocator.free(n);
        self.rel_names.deinit(self.allocator);
        self.rel_by_name.deinit(self.allocator);

        for (self.rewrites.items) |*rw| rw.deinit(self.allocator);
        self.rewrites.deinit(self.allocator);

        for (self.rel_rules.items) |*rr| rr.deinit(self.allocator);
        self.rel_rules.deinit(self.allocator);

        var sit = self.mem_snapshots.iterator();
        while (sit.next()) |e| {
            self.allocator.free(e.key_ptr.*);
            self.allocator.free(e.value_ptr.*);
        }
        self.mem_snapshots.deinit(self.allocator);
    }

    fn internSymbol(self: *DslSession, name: []const u8) Allocator.Error!u32 {
        if (self.sym_by_name.get(name)) |sid| return sid;
        const owned = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(owned);
        const sid: u32 = @intCast(self.symbols.items.len);
        try self.symbols.append(self.allocator, owned);
        errdefer _ = self.symbols.pop();
        try self.sym_by_name.put(self.allocator, owned, sid);
        return sid;
    }

    const sym_val_tag: rel.Value = 0x8000_0000;

    fn intToVal(v: i64) rel.Value {
        return @bitCast(@as(i32, @truncate(v)));
    }

    fn internValue(self: *DslSession, expr: SExpr) DslError!rel.Value {
        return switch (expr) {
            .int => |v| intToVal(v),
            .sym => |s| blk: {
                if (self.bindings.get(s)) |id| break :blk @intFromEnum(self.egraph.find(id));
                const sid = try self.internSymbol(s);
                break :blk sym_val_tag | sid;
            },
            .str => |s| blk: {
                const sid = try self.internSymbol(s);
                break :blk sym_val_tag | sid;
            },
            .list => error.SyntaxError,
        };
    }

    fn formatValue(self: *const DslSession, v: rel.Value, out: *std.ArrayList(u8)) Allocator.Error!void {
        if ((v & sym_val_tag) != 0) {
            const sid: usize = @intCast(v & ~sym_val_tag);
            if (sid < self.symbols.items.len) {
                try out.appendSlice(self.allocator, self.symbols.items[sid]);
                return;
            }
        }
        var num_buf: [32]u8 = undefined;
        const sl = std.fmt.bufPrint(&num_buf, "{d}", .{v}) catch unreachable;
        try out.appendSlice(self.allocator, sl);
    }

    /// Evaluates a full DSL script, appending printed outputs (`(extract ...)`, `(query ...)`, etc.)
    /// to `out_buf`.
    pub fn evalSource(self: *DslSession, src: []const u8, out_buf: *std.ArrayList(u8)) DslError!void {
        const forms = try parseProgram(self.allocator, src);
        defer {
            for (forms) |*f| f.deinit(self.allocator);
            self.allocator.free(forms);
        }
        for (forms) |form| {
            try self.evalCommand(form, out_buf);
            self.telemetry.commands_executed += 1;
        }
    }

    fn evalCommand(self: *DslSession, form: SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const list = switch (form) {
            .list => |l| l,
            else => return error.SyntaxError,
        };
        if (list.len == 0) return error.SyntaxError;
        const head = switch (list[0]) {
            .sym => |s| s,
            else => return error.SyntaxError,
        };

        if (std.mem.eql(u8, head, "datatype")) {
            return self.cmdDatatype(list[1..]);
        } else if (std.mem.eql(u8, head, "relation")) {
            return self.cmdRelation(list[1..], false);
        } else if (std.mem.eql(u8, head, "function")) {
            return self.cmdRelation(list[1..], true);
        } else if (std.mem.eql(u8, head, "let")) {
            return self.cmdLet(list[1..]);
        } else if (std.mem.eql(u8, head, "union")) {
            if (list.len != 3) return error.ArityMismatch;
            const a = try self.evalExpr(list[1]);
            const b = try self.evalExpr(list[2]);
            _ = try self.egraph.union_(a, b);
            _ = try self.egraph.rebuild();
            return;
        } else if (std.mem.eql(u8, head, "set")) {
            return self.cmdSet(list[1..]);
        } else if (std.mem.eql(u8, head, "delete")) {
            return self.cmdDeleteOrSubsume(list[1..], false);
        } else if (std.mem.eql(u8, head, "subsume")) {
            return self.cmdDeleteOrSubsume(list[1..], true);
        } else if (std.mem.eql(u8, head, "rewrite")) {
            return self.cmdRewrite(list[1..]);
        } else if (std.mem.eql(u8, head, "rule")) {
            return self.cmdRule(list[1..]);
        } else if (std.mem.eql(u8, head, "run")) {
            const iters: usize = if (list.len >= 2) switch (list[1]) {
                .int => |n| if (n < 0) return error.SyntaxError else @intCast(n),
                else => return error.SyntaxError,
            } else 1;
            return self.cmdRun(iters);
        } else if (std.mem.eql(u8, head, "set-cost")) {
            return self.cmdSetCost(list[1..]);
        } else if (std.mem.eql(u8, head, "set-resource")) {
            return self.cmdSetResource(list[1..]);
        } else if (std.mem.eql(u8, head, "set-memory")) {
            return self.cmdSetMemory(list[1..]);
        } else if (std.mem.eql(u8, head, "set-hw")) {
            return self.cmdSetHw(list[1..]);
        } else if (std.mem.eql(u8, head, "extract")) {
            if (list.len != 2) return error.ArityMismatch;
            return self.cmdExtract(list[1], out_buf);
        } else if (std.mem.eql(u8, head, "extract-treewidth")) {
            return self.cmdExtractTreewidth(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "extract-ilp")) {
            return self.cmdExtractIlp(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "run-adaptive")) {
            if (list.len != 2) return error.ArityMismatch;
            const n = switch (list[1]) {
                .int => |v| v,
                else => return error.SyntaxError,
            };
            if (n < 0) return error.SyntaxError;
            return self.cmdRunAdaptive(@intCast(n), out_buf);
        } else if (std.mem.eql(u8, head, "ro-inspect")) {
            if (list.len != 2) return error.ArityMismatch;
            const path = switch (list[1]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            return self.cmdRoInspect(path, out_buf);
        } else if (std.mem.eql(u8, head, "extract-auto")) {
            return self.cmdExtractAuto(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "scope-push")) {
            if (list.len != 2) return error.ArityMismatch;
            const label = switch (list[1]) {
                .str => |s| s,
                .sym => |s| s,
                else => return error.SyntaxError,
            };
            return self.cmdScopePush(label, out_buf);
        } else if (std.mem.eql(u8, head, "scope-assume")) {
            if (list.len != 3) return error.ArityMismatch;
            return self.cmdScopeAssume(list[1], list[2], out_buf);
        } else if (std.mem.eql(u8, head, "scope-pop")) {
            if (list.len != 1) return error.ArityMismatch;
            return self.cmdScopePop(out_buf);
        } else if (std.mem.eql(u8, head, "ro-join")) {
            if (list.len != 6) return error.ArityMismatch;
            return self.cmdRoJoin(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "extract-hybrid")) {
            return self.cmdExtractHybrid(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "db-scope-push")) {
            if (list.len != 2) return error.ArityMismatch;
            const label = switch (list[1]) {
                .str => |s| s,
                .sym => |s| s,
                else => return error.SyntaxError,
            };
            return self.cmdDbScopePush(label, out_buf);
        } else if (std.mem.eql(u8, head, "db-scope-pop")) {
            if (list.len != 1) return error.ArityMismatch;
            return self.cmdDbScopePop(out_buf);
        } else if (std.mem.eql(u8, head, "save-db-merkle")) {
            if (list.len != 2) return error.ArityMismatch;
            const path = switch (list[1]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            return self.cmdSaveDbMerkle(path, out_buf);
        } else if (std.mem.eql(u8, head, "save-db-v5")) {
            if (list.len != 2) return error.ArityMismatch;
            const path = switch (list[1]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            return self.cmdSaveDbV5(path, out_buf);
        } else if (std.mem.eql(u8, head, "ro-format")) {
            if (list.len != 2) return error.ArityMismatch;
            const path = switch (list[1]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            return self.cmdRoFormat(path, out_buf);
        } else if (std.mem.eql(u8, head, "extract-hybrid-pareto")) {
            if (list.len < 3) return error.ArityMismatch;
            return self.cmdExtractHybridPareto(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "ro-range-par")) {
            if (list.len != 7) return error.ArityMismatch;
            return self.cmdRoRangePar(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "ro-groupby-par")) {
            if (list.len != 6) return error.ArityMismatch;
            return self.cmdRoGroupByPar(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "save-db-delta-chain")) {
            if (list.len < 3) return error.ArityMismatch;
            return self.cmdSaveDbDeltaChain(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "ro-chain-range")) {
            if (list.len < 7) return error.ArityMismatch;
            return self.cmdRoChainRange(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "compact-delta-chain")) {
            if (list.len < 4) return error.ArityMismatch;
            return self.cmdCompactDeltaChain(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "save-db-v5-syms")) {
            if (list.len < 3) return error.ArityMismatch;
            return self.cmdSaveDbV5Syms(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "ro-mmap-range")) {
            if (list.len != 7) return error.ArityMismatch;
            return self.cmdRoMmapRange(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "ro-mmap-sym-lookup")) {
            if (list.len != 5) return error.ArityMismatch;
            return self.cmdRoMmapSymLookup(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "ro-chain-mmap-range")) {
            if (list.len < 7) return error.ArityMismatch;
            return self.cmdRoChainMmapRange(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "extract-hybrid-hw-pareto")) {
            if (list.len < 3) return error.ArityMismatch;
            return self.cmdExtractHybridHwPareto(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "hybrid-scope-push")) {
            if (list.len != 2) return error.ArityMismatch;
            const label = switch (list[1]) {
                .str => |s| s,
                .sym => |s| s,
                else => return error.SyntaxError,
            };
            return self.cmdHybridScopePush(label, out_buf);
        } else if (std.mem.eql(u8, head, "hybrid-scope-pop")) {
            if (list.len != 1) return error.ArityMismatch;
            return self.cmdHybridScopePop(out_buf);
        } else if (std.mem.eql(u8, head, "ro-range")) {
            if (list.len != 6) return error.ArityMismatch;
            return self.cmdRoRange(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "ro-semijoin")) {
            if (list.len != 6) return error.ArityMismatch;
            return self.cmdRoSemiJoin(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "ro-groupby")) {
            if (list.len != 5) return error.ArityMismatch;
            return self.cmdRoGroupBy(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "extract-budget") or std.mem.eql(u8, head, "extract-multi-budget")) {
            return self.cmdExtractBudget(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "peak-extract")) {
            return self.cmdPeakExtract(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "stream-extract")) {
            return self.cmdStreamExtract(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "hw-schedule-extract")) {
            return self.cmdHwScheduleExtract(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "slotted-add")) {
            return self.cmdSlottedAdd(list[1..]);
        } else if (std.mem.eql(u8, head, "slotted-union")) {
            return self.cmdSlottedUnion(list[1..]);
        } else if (std.mem.eql(u8, head, "slotted-check-equiv")) {
            return self.cmdSlottedCheckEquiv(list[1..]);
        } else if (std.mem.eql(u8, head, "query")) {
            if (list.len != 2) return error.ArityMismatch;
            return self.cmdQuery(list[1], out_buf);
        } else if (std.mem.eql(u8, head, "check")) {
            if (list.len != 2) return error.ArityMismatch;
            try self.cmdCheck(list[1]);
            self.telemetry.checks_passed += 1;
            return;
        } else if (std.mem.eql(u8, head, "check-dred")) {
            return self.cmdCheckDred(list[1..], out_buf);
        } else if (std.mem.eql(u8, head, "enable-explanations")) {
            if (list.len != 1) return error.ArityMismatch;
            try self.egraph.enableExplanations();
            return;
        } else if (std.mem.eql(u8, head, "explain")) {
            if (list.len != 3 and list.len != 4) return error.ArityMismatch;
            const emit_sexpr = if (list.len == 4) switch (list[3]) {
                .sym => |s| std.mem.eql(u8, s, ":sexpr"),
                else => return error.SyntaxError,
            } else false;
            return self.cmdExplain(list[1], list[2], emit_sexpr, out_buf);
        } else if (std.mem.eql(u8, head, "save-proof")) {
            if (list.len != 4) return error.ArityMismatch;
            const path = switch (list[3]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            return self.cmdSaveProof(list[1], list[2], path);
        } else if (std.mem.eql(u8, head, "verify-proof")) {
            if (list.len != 2) return error.ArityMismatch;
            const path = switch (list[1]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            return self.cmdVerifyProof(path, out_buf);
        } else if (std.mem.eql(u8, head, "save-snapshot")) {
            if (list.len != 2 and list.len != 3) return error.ArityMismatch;
            const path = switch (list[1]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            var is_slotted = false;
            if (list.len == 3) {
                const tag = switch (list[2]) {
                    .sym => |s| s,
                    else => return error.SyntaxError,
                };
                if (!std.mem.eql(u8, tag, ":slotted")) return error.SyntaxError;
                is_slotted = true;
            }
            return self.cmdSaveSnapshot(path, is_slotted);
        } else if (std.mem.eql(u8, head, "save-slotted-snapshot")) {
            if (list.len != 2) return error.ArityMismatch;
            const path = switch (list[1]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            return self.cmdSaveSnapshot(path, true);
        } else if (std.mem.eql(u8, head, "load-snapshot")) {
            if (list.len != 2) return error.ArityMismatch;
            const path = switch (list[1]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            return self.cmdLoadSnapshot(path, false);
        } else if (std.mem.eql(u8, head, "load-slotted-snapshot")) {
            if (list.len != 2) return error.ArityMismatch;
            const path = switch (list[1]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            return self.cmdLoadSnapshot(path, true);
        } else if (std.mem.eql(u8, head, "save-db")) {
            if (list.len != 2) return error.ArityMismatch;
            const path = switch (list[1]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            return self.cmdSaveDbSnapshot(path);
        } else if (std.mem.eql(u8, head, "load-db")) {
            if (list.len != 2) return error.ArityMismatch;
            const path = switch (list[1]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            return self.cmdLoadDbSnapshot(path);
        } else if (std.mem.eql(u8, head, "save-db-delta")) {
            if (list.len != 3) return error.ArityMismatch;
            const base_path = switch (list[1]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            const delta_path = switch (list[2]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            return self.cmdSaveDbDelta(base_path, delta_path, out_buf);
        } else if (std.mem.eql(u8, head, "apply-db-delta")) {
            if (list.len != 3) return error.ArityMismatch;
            const base_path = switch (list[1]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            const delta_path = switch (list[2]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            return self.cmdApplyDbDelta(base_path, delta_path, out_buf);
        } else if (std.mem.eql(u8, head, "checkpoint")) {
            if (list.len != 1) return error.ArityMismatch;
            const eg_tok = try self.egraph.checkpoint();
            errdefer self.egraph.rollback(eg_tok) catch {};
            _ = try self.db.checkpoint();
            try out_buf.print(self.allocator, "ok checkpoint depth={d}\n", .{eg_tok.depth});
            return;
        } else if (std.mem.eql(u8, head, "commit")) {
            if (list.len != 1) return error.ArityMismatch;
            const d = self.egraph.checkpointDepth();
            if (d == 0 or self.db.checkpointDepth() != d) return error.SyntaxError;
            try self.egraph.commitCheckpoint(.{ .depth = d });
            try self.db.commitCheckpoint(.{ .depth = d });
            try out_buf.print(self.allocator, "ok commit depth={d}\n", .{d - 1});
            return;
        } else if (std.mem.eql(u8, head, "rollback")) {
            if (list.len != 1) return error.ArityMismatch;
            const d = self.egraph.checkpointDepth();
            if (d == 0 or self.db.checkpointDepth() != d) return error.SyntaxError;
            try self.egraph.rollback(.{ .depth = d });
            try self.db.rollback(.{ .depth = d });
            try out_buf.print(self.allocator, "ok rollback depth={d}\n", .{d - 1});
            return;
        } else if (std.mem.eql(u8, head, "sync-egraph-to-db")) {
            if (list.len != 1) return error.ArityMismatch;
            return self.cmdSyncEGraphToDb(out_buf);
        } else if (std.mem.eql(u8, head, "sync-db-to-egraph")) {
            if (list.len != 2) return error.ArityMismatch;
            return self.cmdSyncDbToEGraph(list[1], out_buf);
        } else if (std.mem.eql(u8, head, "verify-snapshot")) {
            if (list.len != 2) return error.ArityMismatch;
            const path = switch (list[1]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            return self.cmdVerifySnapshot(path, out_buf);
        } else if (self.rel_by_name.get(head)) |tid| {
            // Bare relation fact insertion: `(Edge 1 2)`!
            var row_buf: [16]rel.Value = undefined;
            const t = self.db.getTable(tid);
            if (list.len - 1 != t.spec.arity) return error.ArityMismatch;
            for (list[1..], 0..) |arg, i| {
                row_buf[i] = try self.internValue(arg);
            }
            _ = try self.db.insert(tid, row_buf[0..t.spec.arity]);
            return;
        }
        return error.UnknownCommand;
    }

    fn cmdDatatype(self: *DslSession, args: []const SExpr) DslError!void {
        if (args.len < 2) return error.SyntaxError;
        // args[0] = type name, args[1..] = `(Ctor ArgT ...)` variants
        for (args[1..]) |variant| {
            const vl = switch (variant) {
                .list => |l| l,
                else => return error.SyntaxError,
            };
            if (vl.len == 0 or vl.len - 1 > DynNode.max_arity) return error.ArityMismatch;
            const cname = switch (vl[0]) {
                .sym => |s| s,
                else => return error.SyntaxError,
            };
            if (self.ctor_by_name.contains(cname)) continue;
            const owned = try self.allocator.dupe(u8, cname);
            errdefer self.allocator.free(owned);
            const idx = self.ctors.items.len;
            const op: u16 = @intCast(DynNode.op_ctor_base + idx);
            try self.ctors.append(self.allocator, .{
                .name = owned,
                .op = op,
                .arity = @intCast(vl.len - 1),
            });
            errdefer _ = self.ctors.pop();
            try self.ctor_by_name.put(self.allocator, owned, idx);
        }
    }

    fn parseMergePolicy(name: []const u8) DslError!rel.MergePolicy {
        if (std.mem.eql(u8, name, "min")) return .min;
        if (std.mem.eql(u8, name, "max")) return .max;
        if (std.mem.eql(u8, name, "sum_sat")) return .sum_sat;
        if (std.mem.eql(u8, name, "bit_or") or std.mem.eql(u8, name, "bit-or")) return .bit_or;
        if (std.mem.eql(u8, name, "bit_and") or std.mem.eql(u8, name, "bit-and")) return .bit_and;
        if (std.mem.eql(u8, name, "interval_meet") or std.mem.eql(u8, name, "interval-meet")) return .interval_meet;
        if (std.mem.eql(u8, name, "interval_join") or std.mem.eql(u8, name, "interval-join")) return .interval_join;
        if (std.mem.eql(u8, name, "overwrite")) return .overwrite;
        if (std.mem.eql(u8, name, "keep_old")) return .keep_old;
        return error.SyntaxError;
    }

    fn cmdRelation(self: *DslSession, args: []const SExpr, is_function: bool) DslError!void {
        if (args.len < 2) return error.SyntaxError;
        const rname = switch (args[0]) {
            .sym => |s| s,
            else => return error.SyntaxError,
        };
        const key_types = switch (args[1]) {
            .list => |l| l,
            else => return error.SyntaxError,
        };
        var merge: rel.MergePolicy = if (is_function) .overwrite else .union_val;
        var opt_idx: usize = if (is_function) 3 else 2;
        if (is_function and args.len < 3) return error.SyntaxError;
        while (opt_idx + 1 < args.len) : (opt_idx += 2) {
            const flag = switch (args[opt_idx]) {
                .sym => |s| s,
                else => return error.SyntaxError,
            };
            const val = switch (args[opt_idx + 1]) {
                .sym => |s| s,
                else => return error.SyntaxError,
            };
            if (std.mem.eql(u8, flag, ":merge")) {
                merge = try parseMergePolicy(val);
            }
        }

        const n_keys: u8 = @intCast(key_types.len);
        const arity: u8 = if (is_function) n_keys + 1 else n_keys;
        if (arity == 0 or arity > 16) return error.ArityMismatch;

        const owned = try self.allocator.dupe(u8, rname);
        errdefer self.allocator.free(owned);
        try self.rel_names.append(self.allocator, owned);
        errdefer _ = self.rel_names.pop();
        const tid = try self.db.addTable(.{
            .name = owned,
            .arity = arity,
            .n_keys = n_keys,
            .merge = merge,
        });
        try self.rel_by_name.put(self.allocator, owned, tid);
    }

    fn cmdLet(self: *DslSession, args: []const SExpr) DslError!void {
        if (args.len != 2) return error.ArityMismatch;
        const name = switch (args[0]) {
            .sym => |s| s,
            else => return error.SyntaxError,
        };
        const id = try self.evalExpr(args[1]);
        if (self.bindings.getPtr(name)) |slot| {
            slot.* = id;
        } else {
            const owned = try self.allocator.dupe(u8, name);
            errdefer self.allocator.free(owned);
            try self.binding_keys.append(self.allocator, owned);
            errdefer _ = self.binding_keys.pop();
            try self.bindings.put(self.allocator, owned, id);
        }
    }

    fn cmdSet(self: *DslSession, args: []const SExpr) DslError!void {
        if (args.len != 2) return error.ArityMismatch;
        const call = switch (args[0]) {
            .list => |l| l,
            else => return error.SyntaxError,
        };
        if (call.len == 0) return error.SyntaxError;
        const rname = switch (call[0]) {
            .sym => |s| s,
            else => return error.SyntaxError,
        };
        const tid = self.rel_by_name.get(rname) orelse return error.UnknownRelation;
        const t = self.db.getTable(tid);
        if (call.len - 1 + 1 != t.spec.arity) return error.ArityMismatch;
        var row_buf: [16]rel.Value = undefined;
        for (call[1..], 0..) |ka, i| row_buf[i] = try self.internValue(ka);
        row_buf[t.spec.arity - 1] = try self.internValue(args[1]);
        _ = try self.db.insert(tid, row_buf[0..t.spec.arity]);
    }

    fn cmdDeleteOrSubsume(self: *DslSession, args: []const SExpr, is_subsume: bool) DslError!void {
        if (args.len != 1) return error.ArityMismatch;
        const call = switch (args[0]) {
            .list => |l| l,
            else => return error.SyntaxError,
        };
        if (call.len == 0) return error.SyntaxError;
        const rname = switch (call[0]) {
            .sym => |s| s,
            else => return error.SyntaxError,
        };
        const tid = self.rel_by_name.get(rname) orelse return error.UnknownRelation;
        const t = self.db.getTable(tid);
        if (call.len - 1 != t.spec.n_keys) return error.ArityMismatch;
        var key_buf: [16]rel.Value = undefined;
        for (call[1..], 0..) |ka, i| key_buf[i] = try self.internValue(ka);
        if (is_subsume) {
            _ = try self.db.subsumeKey(tid, key_buf[0..t.spec.n_keys]);
        } else {
            _ = self.db.deleteKey(tid, key_buf[0..t.spec.n_keys]);
        }
    }

    fn evalExpr(self: *DslSession, expr: SExpr) DslError!Id {
        switch (expr) {
            .int => |v| return self.egraph.add(DynNode.makeInt(v)),
            .str => |s| {
                const sid = try self.internSymbol(s);
                return self.egraph.add(DynNode.makeSym(sid));
            },
            .sym => |s| {
                if (self.bindings.get(s)) |id| return self.egraph.find(id);
                if (self.ctor_by_name.get(s)) |ci| {
                    const c = self.ctors.items[ci];
                    if (c.arity != 0) return error.ArityMismatch;
                    return self.egraph.add(DynNode.makeCtor(c.op, &.{}));
                }
                const sid = try self.internSymbol(s);
                return self.egraph.add(DynNode.makeSym(sid));
            },
            .list => |l| {
                if (l.len == 0) return error.SyntaxError;
                const cname = switch (l[0]) {
                    .sym => |s| s,
                    else => return error.SyntaxError,
                };
                const ci = self.ctor_by_name.get(cname) orelse return error.UnknownSymbol;
                const ctor = self.ctors.items[ci];
                if (l.len - 1 != ctor.arity) return error.ArityMismatch;
                var chs: [DynNode.max_arity]Id = undefined;
                for (l[1..], 0..) |arg, i| {
                    chs[i] = try self.evalExpr(arg);
                }
                return self.egraph.add(DynNode.makeCtor(ctor.op, chs[0..ctor.arity]));
            },
        }
    }

    fn buildPatternRec(
        self: *DslSession,
        pb: *PatternBuilder(DynNode),
        var_names: *std.ArrayList([]const u8),
        expr: SExpr,
    ) DslError!Id {
        switch (expr) {
            .int => |v| return pb.node(DynNode.makeInt(v)),
            .str => |s| {
                const sid = try self.internSymbol(s);
                return pb.node(DynNode.makeSym(sid));
            },
            .sym => |s| {
                if (self.ctor_by_name.get(s)) |ci| {
                    const c = self.ctors.items[ci];
                    if (c.arity == 0) return pb.node(DynNode.makeCtor(c.op, &.{}));
                }
                // Bind/reuse pattern variable!
                for (var_names.items, 0..) |vn, vi| {
                    if (std.mem.eql(u8, vn, s)) return pb.variable(@intCast(vi));
                }
                const vi: u32 = @intCast(var_names.items.len);
                try var_names.append(self.allocator, s);
                return pb.variable(vi);
            },
            .list => |l| {
                if (l.len == 0) return error.SyntaxError;
                const cname = switch (l[0]) {
                    .sym => |s| s,
                    else => return error.SyntaxError,
                };
                const ci = self.ctor_by_name.get(cname) orelse return error.UnknownSymbol;
                const ctor = self.ctors.items[ci];
                if (l.len - 1 != ctor.arity) return error.ArityMismatch;
                var chs: [DynNode.max_arity]Id = undefined;
                for (l[1..], 0..) |arg, i| {
                    chs[i] = try self.buildPatternRec(pb, var_names, arg);
                }
                return pb.node(DynNode.makeCtor(ctor.op, chs[0..ctor.arity]));
            },
        }
    }

    fn cmdRewrite(self: *DslSession, args: []const SExpr) DslError!void {
        if (args.len != 2) return error.ArityMismatch;
        var var_names: std.ArrayList([]const u8) = .empty;
        defer var_names.deinit(self.allocator);

        var pb_l = PatternBuilder(DynNode).init(self.allocator);
        defer pb_l.deinit();
        _ = try self.buildPatternRec(&pb_l, &var_names, args[0]);
        var lhs = try pb_l.buildOwned();
        errdefer lhs.deinit(self.allocator);

        var pb_r = PatternBuilder(DynNode).init(self.allocator);
        defer pb_r.deinit();
        _ = try self.buildPatternRec(&pb_r, &var_names, args[1]);
        var rhs = try pb_r.buildOwned();
        errdefer rhs.deinit(self.allocator);

        const rname = try std.fmt.allocPrint(self.allocator, "rw_{d}", .{self.rewrites.items.len});
        errdefer self.allocator.free(rname);

        try self.rewrites.append(self.allocator, .{
            .name = rname,
            .lhs = lhs,
            .rhs = rhs,
        });
    }

    fn internRelVar(allocator: Allocator, vnames: *std.ArrayList([]const u8), name: []const u8) Allocator.Error!u8 {
        for (vnames.items, 0..) |vn, vi| {
            if (std.mem.eql(u8, vn, name)) return @intCast(vi);
        }
        const vi: u8 = @intCast(vnames.items.len);
        try vnames.append(allocator, name);
        return vi;
    }

    fn parseQueryTerm(
        self: *DslSession,
        vnames: *std.ArrayList([]const u8),
        expr: SExpr,
    ) DslError!rel.QueryTerm {
        return switch (expr) {
            .int => |v| .{ .constant = intToVal(v) },
            .str => |s| .{ .constant = try self.internValue(.{ .str = s }) },
            .sym => |s| .{ .variable = try internRelVar(self.allocator, vnames, s) },
            .list => error.SyntaxError,
        };
    }

    fn cmdRule(self: *DslSession, args: []const SExpr) DslError!void {
        if (args.len != 2) return error.ArityMismatch;
        const body_list = switch (args[0]) {
            .list => |l| l,
            else => return error.SyntaxError,
        };
        const head_list = switch (args[1]) {
            .list => |l| l,
            else => return error.SyntaxError,
        };

        var vnames: std.ArrayList([]const u8) = .empty;
        defer vnames.deinit(self.allocator);

        var atoms: std.ArrayList(rel.Atom) = .empty;
        var atom_terms: std.ArrayList([]rel.QueryTerm) = .empty;
        var negs: std.ArrayList(rel.NegatedAtom) = .empty;
        var neg_terms: std.ArrayList([]rel.QueryTerm) = .empty;
        var filters: std.ArrayList(rel.Filter) = .empty;
        var actions: std.ArrayList(rel.RuleAction) = .empty;
        var action_args: std.ArrayList([]rel.ActionTerm) = .empty;

        errdefer {
            for (atom_terms.items) |ts| self.allocator.free(ts);
            atom_terms.deinit(self.allocator);
            atoms.deinit(self.allocator);
            for (neg_terms.items) |ts| self.allocator.free(ts);
            neg_terms.deinit(self.allocator);
            negs.deinit(self.allocator);
            filters.deinit(self.allocator);
            for (action_args.items) |as| self.allocator.free(as);
            action_args.deinit(self.allocator);
            actions.deinit(self.allocator);
        }

        // Parse body atoms, `(not (Rel ...))` anti-joins, and `(!= a b)` / `(< a b)` / `(<= a b)` filters.
        for (body_list) |b_item| {
            const bl = switch (b_item) {
                .list => |l| l,
                else => return error.SyntaxError,
            };
            if (bl.len == 0) return error.SyntaxError;
            const op = switch (bl[0]) {
                .sym => |s| s,
                else => return error.SyntaxError,
            };
            if (std.mem.eql(u8, op, "not")) {
                if (bl.len != 2) return error.ArityMismatch;
                const inner = switch (bl[1]) {
                    .list => |l| l,
                    else => return error.SyntaxError,
                };
                if (inner.len == 0) return error.SyntaxError;
                const rname = switch (inner[0]) {
                    .sym => |s| s,
                    else => return error.SyntaxError,
                };
                const tid = self.rel_by_name.get(rname) orelse return error.UnknownRelation;
                const t = self.db.getTable(tid);
                if (inner.len - 1 != t.spec.arity) return error.ArityMismatch;
                try neg_terms.ensureUnusedCapacity(self.allocator, 1);
                try negs.ensureUnusedCapacity(self.allocator, 1);
                const ts = try self.allocator.alloc(rel.QueryTerm, t.spec.arity);
                errdefer self.allocator.free(ts);
                for (inner[1..], 0..) |a, i| ts[i] = try self.parseQueryTerm(&vnames, a);
                neg_terms.appendAssumeCapacity(ts);
                negs.appendAssumeCapacity(.{ .table = tid, .terms = ts });
            } else if (std.mem.eql(u8, op, "!=") or std.mem.eql(u8, op, "<") or std.mem.eql(u8, op, "<=")) {
                if (bl.len != 3) return error.ArityMismatch;
                const lhs_name = switch (bl[1]) {
                    .sym => |s| s,
                    else => return error.SyntaxError,
                };
                const rhs_name = switch (bl[2]) {
                    .sym => |s| s,
                    else => return error.SyntaxError,
                };
                const fop: rel.FilterOp = if (std.mem.eql(u8, op, "!=")) .neq else if (std.mem.eql(u8, op, "<")) .lt else .le;
                try filters.append(self.allocator, .{
                    .op = fop,
                    .lhs_var = try internRelVar(self.allocator, &vnames, lhs_name),
                    .rhs_var = try internRelVar(self.allocator, &vnames, rhs_name),
                });
            } else {
                const tid = self.rel_by_name.get(op) orelse return error.UnknownRelation;
                const t = self.db.getTable(tid);
                if (bl.len - 1 != t.spec.arity) return error.ArityMismatch;
                try atom_terms.ensureUnusedCapacity(self.allocator, 1);
                try atoms.ensureUnusedCapacity(self.allocator, 1);
                const ts = try self.allocator.alloc(rel.QueryTerm, t.spec.arity);
                errdefer self.allocator.free(ts);
                for (bl[1..], 0..) |a, i| ts[i] = try self.parseQueryTerm(&vnames, a);
                atom_terms.appendAssumeCapacity(ts);
                atoms.appendAssumeCapacity(.{ .table = tid, .terms = ts });
            }
        }

        // Parse head actions: `(Rel a...)`, `(set (Rel k...) val)`, `(delete (Rel k...))`, `(subsume (Rel k...))`, `(union a b)`!
        for (head_list) |h_item| {
            const hl = switch (h_item) {
                .list => |l| l,
                else => return error.SyntaxError,
            };
            if (hl.len == 0) return error.SyntaxError;
            const op = switch (hl[0]) {
                .sym => |s| s,
                else => return error.SyntaxError,
            };
            if (std.mem.eql(u8, op, "set")) {
                if (hl.len != 3) return error.ArityMismatch;
                const call = switch (hl[1]) {
                    .list => |l| l,
                    else => return error.SyntaxError,
                };
                if (call.len == 0) return error.SyntaxError;
                const rname = switch (call[0]) {
                    .sym => |s| s,
                    else => return error.SyntaxError,
                };
                const tid = self.rel_by_name.get(rname) orelse return error.UnknownRelation;
                const t = self.db.getTable(tid);
                if (call.len - 1 + 1 != t.spec.arity) return error.ArityMismatch;
                try action_args.ensureUnusedCapacity(self.allocator, 1);
                try actions.ensureUnusedCapacity(self.allocator, 1);
                const a_terms = try self.allocator.alloc(rel.ActionTerm, t.spec.arity);
                errdefer self.allocator.free(a_terms);
                for (call[1..], 0..) |ka, i| a_terms[i] = try self.parseActionTerm(&vnames, ka);
                a_terms[t.spec.arity - 1] = try self.parseActionTerm(&vnames, hl[2]);
                action_args.appendAssumeCapacity(a_terms);
                actions.appendAssumeCapacity(.{ .insert = .{ .table = tid, .args = a_terms } });
            } else if (std.mem.eql(u8, op, "delete") or std.mem.eql(u8, op, "subsume")) {
                if (hl.len != 2) return error.ArityMismatch;
                const call = switch (hl[1]) {
                    .list => |l| l,
                    else => return error.SyntaxError,
                };
                if (call.len == 0) return error.SyntaxError;
                const rname = switch (call[0]) {
                    .sym => |s| s,
                    else => return error.SyntaxError,
                };
                const tid = self.rel_by_name.get(rname) orelse return error.UnknownRelation;
                const t = self.db.getTable(tid);
                if (call.len - 1 != t.spec.n_keys) return error.ArityMismatch;
                try action_args.ensureUnusedCapacity(self.allocator, 1);
                try actions.ensureUnusedCapacity(self.allocator, 1);
                const a_terms = try self.allocator.alloc(rel.ActionTerm, t.spec.n_keys);
                errdefer self.allocator.free(a_terms);
                for (call[1..], 0..) |ka, i| a_terms[i] = try self.parseActionTerm(&vnames, ka);
                action_args.appendAssumeCapacity(a_terms);
                if (std.mem.eql(u8, op, "delete")) {
                    actions.appendAssumeCapacity(.{ .delete = .{ .table = tid, .keys = a_terms } });
                } else {
                    actions.appendAssumeCapacity(.{ .subsume = .{ .table = tid, .keys = a_terms } });
                }
            } else {
                const tid = self.rel_by_name.get(op) orelse return error.UnknownRelation;
                const t = self.db.getTable(tid);
                if (hl.len - 1 != t.spec.arity) return error.ArityMismatch;
                try action_args.ensureUnusedCapacity(self.allocator, 1);
                try actions.ensureUnusedCapacity(self.allocator, 1);
                const a_terms = try self.allocator.alloc(rel.ActionTerm, t.spec.arity);
                errdefer self.allocator.free(a_terms);
                for (hl[1..], 0..) |ka, i| a_terms[i] = try self.parseActionTerm(&vnames, ka);
                action_args.appendAssumeCapacity(a_terms);
                actions.appendAssumeCapacity(.{ .insert = .{ .table = tid, .args = a_terms } });
            }
        }

        try self.rel_rules.ensureUnusedCapacity(self.allocator, 1);
        const rname = try std.fmt.allocPrint(self.allocator, "rel_{d}", .{self.rel_rules.items.len});
        errdefer self.allocator.free(rname);
        const owned_atoms = try atoms.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(owned_atoms);
        const owned_atom_terms = try atom_terms.toOwnedSlice(self.allocator);
        errdefer {
            for (owned_atom_terms) |ts| self.allocator.free(ts);
            self.allocator.free(owned_atom_terms);
        }
        const owned_negs = try negs.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(owned_negs);
        const owned_neg_terms = try neg_terms.toOwnedSlice(self.allocator);
        errdefer {
            for (owned_neg_terms) |ts| self.allocator.free(ts);
            self.allocator.free(owned_neg_terms);
        }
        const owned_filters = try filters.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(owned_filters);
        const owned_actions = try actions.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(owned_actions);
        const owned_action_args = try action_args.toOwnedSlice(self.allocator);

        self.rel_rules.appendAssumeCapacity(.{
            .name = rname,
            .atoms = owned_atoms,
            .atom_terms = owned_atom_terms,
            .not_in = owned_negs,
            .neg_terms = owned_neg_terms,
            .filters = owned_filters,
            .actions = owned_actions,
            .action_args = owned_action_args,
        });
    }

    fn parseActionTerm(self: *DslSession, vnames: *std.ArrayList([]const u8), expr: SExpr) DslError!rel.ActionTerm {
        return switch (expr) {
            .int => |v| .{ .constant = intToVal(v) },
            .str => |s| .{ .constant = try self.internValue(.{ .str = s }) },
            .sym => |s| .{ .variable = try internRelVar(self.allocator, vnames, s) },
            .list => |l| blk: {
                if (l.len == 3) {
                    const op = switch (l[0]) {
                        .sym => |s| s,
                        else => return error.SyntaxError,
                    };
                    if (std.mem.eql(u8, op, "+")) {
                        const va = switch (l[1]) {
                            .sym => |s| try internRelVar(self.allocator, vnames, s),
                            else => return error.SyntaxError,
                        };
                        switch (l[2]) {
                            .sym => |s| break :blk .{ .add_vars = .{ va, try internRelVar(self.allocator, vnames, s) } },
                            .int => |c| break :blk .{ .add_var_const = .{ .variable = va, .delta = intToVal(c) } },
                            else => return error.SyntaxError,
                        }
                    }
                }
                return error.SyntaxError;
            },
        };
    }

    fn cmdRun(self: *DslSession, iters: usize) DslError!void {
        if (self.rewrites.items.len > 0) {
            const rw_slice = try self.allocator.alloc(Rewrite(DynNode, NoAnalysis), self.rewrites.items.len);
            defer self.allocator.free(rw_slice);
            for (self.rewrites.items, 0..) |*sr, i| {
                rw_slice[i] = Rewrite(DynNode, NoAnalysis).init(sr.name, sr.lhs.asPattern(), sr.rhs.asPattern());
            }
            var rep = try Runner(DynNode, NoAnalysis).init(.{
                .iter_limit = iters,
                .node_limit = 500_000,
                .scheduler = .simple,
            }).run(&self.egraph, rw_slice);
            rep.deinit(self.allocator);
        }
        if (self.rel_rules.items.len > 0) {
            const rr_slice = try self.allocator.alloc(rel.RelationalRule, self.rel_rules.items.len);
            defer self.allocator.free(rr_slice);
            for (self.rel_rules.items, 0..) |*sr, i| rr_slice[i] = sr.asRule();
            _ = try self.db.runStratified(rr_slice, iters);
        }
    }

    fn formatRecExpr(
        self: *const DslSession,
        nodes: []const DynNode,
        idx: usize,
        out: *std.ArrayList(u8),
    ) Allocator.Error!void {
        const n = nodes[idx];
        if (n.op == DynNode.op_int) {
            var buf: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, "{d}", .{n.payload}) catch unreachable;
            try out.appendSlice(self.allocator, s);
        } else if (n.op == DynNode.op_sym) {
            const sid: usize = @intCast(n.payload);
            if (sid < self.symbols.items.len) {
                try out.appendSlice(self.allocator, self.symbols.items[sid]);
            } else {
                try out.appendSlice(self.allocator, "sym");
            }
        } else {
            const ci: usize = n.op - DynNode.op_ctor_base;
            const cname = if (ci < self.ctors.items.len) self.ctors.items[ci].name else "op";
            if (n.arity == 0) {
                try out.appendSlice(self.allocator, cname);
            } else {
                try out.append(self.allocator, '(');
                try out.appendSlice(self.allocator, cname);
                for (n.children()) |ch| {
                    try out.append(self.allocator, ' ');
                    try self.formatRecExpr(nodes, ch.index(), out);
                }
                try out.append(self.allocator, ')');
            }
        }
    }

    fn cmdExtract(self: *DslSession, expr: SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const root = try self.evalExpr(expr);
        if (!self.egraph.clean) _ = try self.egraph.rebuild();
        const cf = AstSize(DynNode){};
        var te = try TreeExtractor(DynNode, NoAnalysis, AstSize(DynNode)).init(self.allocator, &self.egraph, &cf);
        defer te.deinit();
        var res = try te.extractBest(root);
        defer res.deinit(self.allocator);
        try self.formatRecExpr(res.expr.nodes.items, res.expr.nodes.items.len - 1, out_buf);
        try out_buf.append(self.allocator, '\n');
    }

    fn cmdQuery(self: *DslSession, expr: SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const ql = switch (expr) {
            .list => |l| l,
            else => return error.SyntaxError,
        };
        if (ql.len == 0) return error.SyntaxError;
        const rname = switch (ql[0]) {
            .sym => |s| s,
            else => return error.SyntaxError,
        };
        const tid = self.rel_by_name.get(rname) orelse return error.UnknownRelation;
        const t = self.db.getTable(tid);
        if (ql.len - 1 != t.spec.arity) return error.ArityMismatch;

        var vnames: std.ArrayList([]const u8) = .empty;
        defer vnames.deinit(self.allocator);
        const terms = try self.allocator.alloc(rel.QueryTerm, t.spec.arity);
        defer self.allocator.free(terms);
        for (ql[1..], 0..) |a, i| terms[i] = try self.parseQueryTerm(&vnames, a);

        const atom = [_]rel.Atom{.{ .table = tid, .terms = terms }};
        const Ctx = struct {
            sess: *const DslSession,
            rname: []const u8,
            terms: []const rel.QueryTerm,
            out: *std.ArrayList(u8),
            fn cb(c: *@This(), bindings: []const rel.Value) Allocator.Error!void {
                try c.out.append(c.sess.allocator, '(');
                try c.out.appendSlice(c.sess.allocator, c.rname);
                for (c.terms) |tm| {
                    try c.out.append(c.sess.allocator, ' ');
                    const v = switch (tm) {
                        .variable => |vi| bindings[vi],
                        .constant => |cv| cv,
                    };
                    try c.sess.formatValue(v, c.out);
                }
                try c.out.appendSlice(c.sess.allocator, ")\n");
            }
        };
        var ctx = Ctx{ .sess = self, .rname = rname, .terms = terms, .out = out_buf };
        _ = try self.db.rebuild();
        _ = try self.db.queryFreeJoin(.{ .atoms = &atom }, &ctx, Ctx.cb);
    }

    fn cmdCheck(self: *DslSession, expr: SExpr) DslError!void {
        const cl = switch (expr) {
            .list => |l| l,
            else => return error.SyntaxError,
        };
        if (cl.len == 0) return error.SyntaxError;
        const head = switch (cl[0]) {
            .sym => |s| s,
            else => return error.SyntaxError,
        };
        if (std.mem.eql(u8, head, "=")) {
            if (cl.len != 3) return error.ArityMismatch;
            const a = try self.evalExpr(cl[1]);
            const b = try self.evalExpr(cl[2]);
            if (self.egraph.find(a) != self.egraph.find(b)) return error.CheckFailed;
            return;
        }
        const tid = self.rel_by_name.get(head) orelse return error.UnknownRelation;
        _ = try self.db.rebuild();
        const t = self.db.getTable(tid);
        if (cl.len - 1 != t.spec.arity) return error.ArityMismatch;
        var row_buf: [16]rel.Value = undefined;
        for (cl[1..], 0..) |a, i| row_buf[i] = try self.internValue(a);
        const rid = self.db.lookup(tid, row_buf[0..t.spec.n_keys]) orelse return error.CheckFailed;
        for (t.spec.n_keys..t.spec.arity) |c| {
            if (t.getCell(rid, c) != row_buf[c]) return error.CheckFailed;
        }
    }

    fn parseNumberF64(expr: SExpr) DslError!f64 {
        const value: f64 = switch (expr) {
            .int => |v| @floatFromInt(v),
            .sym => |s| std.fmt.parseFloat(f64, s) catch return error.SyntaxError,
            else => return error.SyntaxError,
        };
        // Exact cost/resource solvers require nonnegative, finite weights and ceilings.
        if (!std.math.isFinite(value) or value < 0.0) return error.SyntaxError;
        return value;
    }

    fn parseSlottedSlot(self: *DslSession, expr: SExpr) DslError!slotted_mod.Slot {
        return switch (expr) {
            .int => |v| blk: {
                if (v < 0 or v >= slotted_mod.Slot.binder_base) return error.SyntaxError;
                break :blk slotted_mod.Slot.fromIndex(@intCast(v));
            },
            .sym => |s| slotted_mod.Slot.fromIndex(try self.internSymbol(s)),
            else => error.SyntaxError,
        };
    }

    fn slottedBinding(self: *const DslSession, name: []const u8) DslError!slotted_mod.AppliedId {
        const app = self.slotted_bindings.get(name) orelse return error.UnknownSymbol;
        // Loading an earlier snapshot can invalidate bindings added after it was saved.
        if (app.id.index() >= self.slotted.classes.items.len) return error.UnknownSymbol;
        return app;
    }

    fn evalRoots(self: *DslSession, expr: SExpr) DslError![]Id {
        if (expr == .list and expr.list.len > 0 and expr.list[0] == .sym and
            std.mem.eql(u8, expr.list[0].sym, "roots"))
        {
            if (expr.list.len == 1) return error.ArityMismatch;
            const roots = try self.allocator.alloc(Id, expr.list.len - 1);
            errdefer self.allocator.free(roots);
            for (expr.list[1..], 0..) |item, i| roots[i] = try self.evalExpr(item);
            return roots;
        }
        const roots = try self.allocator.alloc(Id, 1);
        errdefer self.allocator.free(roots);
        roots[0] = try self.evalExpr(expr);
        return roots;
    }

    fn cmdSetCost(self: *DslSession, args: []const SExpr) DslError!void {
        if (args.len != 2) return error.ArityMismatch;
        const cname = switch (args[0]) {
            .sym => |s| s,
            else => return error.SyntaxError,
        };
        const ci = self.ctor_by_name.get(cname) orelse return error.UnknownSymbol;
        self.ctors.items[ci].cost = try parseNumberF64(args[1]);
    }

    fn cmdSetResource(self: *DslSession, args: []const SExpr) DslError!void {
        if (args.len != 3) return error.ArityMismatch;
        const cname = switch (args[0]) {
            .sym => |s| s,
            else => return error.SyntaxError,
        };
        const dim_i = switch (args[1]) {
            .int => |v| v,
            else => return error.SyntaxError,
        };
        if (dim_i < 0 or dim_i >= 4) return error.SyntaxError;
        const ci = self.ctor_by_name.get(cname) orelse return error.UnknownSymbol;
        self.ctors.items[ci].resources[@intCast(dim_i)] = try parseNumberF64(args[2]);
    }

    const DslCostFn = struct {
        pub const Cost = f64;
        ctors: []const CtorInfo,
        pub fn nodeCost(self: *const @This(), n: *const DynNode) f64 {
            if (n.op < DynNode.op_ctor_base) return 0.0;
            const ci: usize = n.op - DynNode.op_ctor_base;
            return if (ci < self.ctors.len) self.ctors[ci].cost else 1.0;
        }
    };

    noinline fn cmdRunAdaptive(self: *DslSession, iters: usize, out_buf: *std.ArrayList(u8)) DslError!void {
        if (self.rewrites.items.len > 0) {
            const rw_slice = try self.allocator.alloc(Rewrite(DynNode, NoAnalysis), self.rewrites.items.len);
            defer self.allocator.free(rw_slice);
            for (self.rewrites.items, 0..) |*sr, i| {
                rw_slice[i] = Rewrite(DynNode, NoAnalysis).init(sr.name, sr.lhs.asPattern(), sr.rhs.asPattern());
            }
            var ar = adaptive_mod.AdaptiveRunner(DynNode, NoAnalysis).init(self.allocator, .{
                .iter_limit = iters,
                .node_limit = 500_000,
            });
            defer ar.deinit();
            const rep = try ar.run(&self.egraph, rw_slice);
            try out_buf.print(self.allocator, "ok adaptive iters={d} nodes={d} classes={d} simd_skips={d}\n", .{
                rep.iterations, rep.final_nodes, rep.final_classes, rep.simd_absent_skips + rep.simd_delta_skips,
            });
        }
    }

    noinline fn cmdExtractIlp(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        if (args.len != 1) return error.ArityMismatch;
        const roots = try self.evalRoots(args[0]);
        defer self.allocator.free(roots);
        if (!self.egraph.clean) _ = try self.egraph.rebuild();
        const cf = DslCostFn{ .ctors = self.ctors.items };
        var res = try branch_cut_mod.extractBranchCutOptimal(
            DynNode,
            NoAnalysis,
            DslCostFn,
            self.allocator,
            &self.egraph,
            &cf,
            roots,
            .{},
        );
        defer res.deinit(self.allocator);
        try out_buf.print(self.allocator, "ilp cost={d:.3} exact={s} bb={d} cuts={d} nodes={d}\n", .{
            res.cost,
            if (res.is_exact) "true" else "false",
            res.bb_nodes_explored,
            res.cycle_cuts_added + res.gomory_cuts_added,
            res.dag.nodes.items.len,
        });
    }

    noinline fn cmdRoInspect(self: *DslSession, path: []const u8, out_buf: *std.ArrayList(u8)) DslError!void {
        var owned: ?[]u8 = null;
        defer if (owned) |b| self.allocator.free(b);
        const bytes = try self.readSnapBytes(path, &owned);
        var view = try ro_mod.ReadOnlyView.openWithAllocator(self.allocator, bytes, .{ .verify_sha256 = true });
        defer view.deinit();
        try out_buf.print(self.allocator, "ok ro tables={d} rows={d} nodes={d} classes={d}\n", .{
            view.tableCount(), view.totalRows(), view.nodeCount(), view.classCount(),
        });
    }

    noinline fn cmdExtractAuto(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        if (args.len != 1) return error.ArityMismatch;
        const roots = try self.evalRoots(args[0]);
        defer self.allocator.free(roots);
        if (!self.egraph.clean) _ = try self.egraph.rebuild();
        const cf = DslCostFn{ .ctors = self.ctors.items };
        var res = try auto_mod.extractExactAuto(
            DynNode,
            NoAnalysis,
            DslCostFn,
            self.allocator,
            &self.egraph,
            &cf,
            roots,
            .{},
        );
        defer res.deinit(self.allocator);
        try out_buf.print(self.allocator, "auto solver={s} cost={d:.3} tw={d} cuts={d} cyclic={s} exact={s} nodes={d}\n", .{
            @tagName(res.chosen_solver),
            res.cost,
            res.profile.treewidth_bound,
            res.profile.articulation_cuts,
            if (res.profile.has_cycles) "true" else "false",
            if (res.is_exact) "true" else "false",
            res.dag.nodes.items.len,
        });
    }

    noinline fn cmdScopePush(self: *DslSession, label: []const u8, out_buf: *std.ArrayList(u8)) DslError!void {
        if (!self.egraph.clean) _ = try self.egraph.rebuild();
        const tok = try self.egraph.checkpoint();
        try out_buf.print(self.allocator, "ok scope-push label={s} depth={d}\n", .{ label, tok.depth });
    }

    noinline fn cmdScopeAssume(self: *DslSession, lhs_expr: SExpr, rhs_expr: SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const a = try self.evalExpr(lhs_expr);
        const b = try self.evalExpr(rhs_expr);
        _ = try self.egraph.unionWithReason(a, b, "scope_assume");
        _ = try self.egraph.rebuild();
        try out_buf.print(self.allocator, "ok scope-assume depth={d}\n", .{self.egraph.checkpointDepth()});
    }

    noinline fn cmdScopePop(self: *DslSession, out_buf: *std.ArrayList(u8)) DslError!void {
        const d = self.egraph.checkpointDepth();
        if (d == 0) return error.InvalidArguments;
        try self.egraph.rollback(.{ .depth = d });
        try out_buf.print(self.allocator, "ok scope-pop depth={d}\n", .{self.egraph.checkpointDepth()});
    }

    noinline fn cmdRoJoin(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const path = switch (args[0]) {
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const t1_name = switch (args[1]) {
            .sym => |s| s,
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const c1: usize = switch (args[2]) {
            .int => |v| if (v >= 0) @intCast(v) else return error.SyntaxError,
            else => return error.SyntaxError,
        };
        const t2_name = switch (args[3]) {
            .sym => |s| s,
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const c2: usize = switch (args[4]) {
            .int => |v| if (v >= 0) @intCast(v) else return error.SyntaxError,
            else => return error.SyntaxError,
        };
        var owned: ?[]u8 = null;
        defer if (owned) |b| self.allocator.free(b);
        const bytes = try self.readSnapBytes(path, &owned);
        var view = try ro_mod.ReadOnlyView.openWithAllocator(self.allocator, bytes, .{ .verify_sha256 = true });
        defer view.deinit();
        const f1 = view.findTable(t1_name) orelse return error.UnknownSymbol;
        const f2 = view.findTable(t2_name) orelse return error.UnknownSymbol;
        var join = ro_mod.ReadOnlyEquiJoin2.init(f1.view, c1, f2.view, c2);
        const hits = join.countAll();
        try out_buf.print(self.allocator, "ok ro-join hits={d}\n", .{hits});
    }

    noinline fn cmdExtractHybrid(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        if (args.len != 1) return error.ArityMismatch;
        const roots = try self.evalRoots(args[0]);
        defer self.allocator.free(roots);
        if (!self.egraph.clean) _ = try self.egraph.rebuild();
        const cf = DslCostFn{ .ctors = self.ctors.items };
        var res = try hybrid_extract_mod.extractHybridTreewidthIlp(
            DynNode,
            NoAnalysis,
            DslCostFn,
            self.allocator,
            &self.egraph,
            &cf,
            roots,
            .{},
        );
        defer res.deinit(self.allocator);
        try out_buf.print(self.allocator, "hybrid cost={d:.3} regions={d} seps={d} k2_cuts={d} k3_cuts={d} tw_regs={d} bc_regs={d} exact={s} nodes={d}\n", .{
            res.cost,
            res.stats.num_regions,
            res.stats.active_separators,
            res.stats.two_vertex_cuts,
            res.stats.three_vertex_cuts,
            res.stats.corridor_regions_tw,
            res.stats.pocket_regions_bc,
            if (res.is_exact) "true" else "false",
            res.dag.nodes.items.len,
        });
    }

    noinline fn cmdDbScopePush(self: *DslSession, label: []const u8, out_buf: *std.ArrayList(u8)) DslError!void {
        _ = try self.db.rebuild();
        const tok = try self.db.checkpoint();
        try out_buf.print(self.allocator, "ok db-scope-push label={s} depth={d}\n", .{ label, tok.depth });
    }

    noinline fn cmdDbScopePop(self: *DslSession, out_buf: *std.ArrayList(u8)) DslError!void {
        const d = self.db.checkpointDepth();
        if (d == 0) return error.InvalidArguments;
        try self.db.rollback(.{ .depth = d });
        try out_buf.print(self.allocator, "ok db-scope-pop depth={d}\n", .{self.db.checkpointDepth()});
    }

    noinline fn cmdSaveDbMerkle(self: *DslSession, path: []const u8, out_buf: *std.ArrayList(u8)) DslError!void {
        _ = try self.db.rebuild();
        const bytes = try snap.saveDatabaseSnapshotParallelMerkle(self.allocator, &self.db, null);
        const blen = bytes.len;
        try self.writeSnapBytes(path, bytes);
        try out_buf.print(self.allocator, "ok save-db-merkle bytes={d}\n", .{blen});
    }

    noinline fn cmdSaveDbV5(self: *DslSession, path: []const u8, out_buf: *std.ArrayList(u8)) DslError!void {
        _ = try self.db.rebuild();
        const bytes = try snap.saveDatabaseSnapshotEgrph05(self.allocator, &self.db, .{ .merkle_sha256 = true });
        const blen = bytes.len;
        try self.writeSnapBytes(path, bytes);
        try out_buf.print(self.allocator, "ok save-db-v5 bytes={d}\n", .{blen});
    }

    noinline fn cmdRoFormat(self: *DslSession, path: []const u8, out_buf: *std.ArrayList(u8)) DslError!void {
        var owned: ?[]u8 = null;
        defer if (owned) |b| self.allocator.free(b);
        const bytes = try self.readSnapBytes(path, &owned);
        var view = try ro_mod.ReadOnlyView.openWithAllocator(self.allocator, bytes, .{ .verify_sha256 = true });
        defer view.deinit();
        try out_buf.print(self.allocator, "ok ro-format fmt={s} tables={d} rows={d}\n", .{
            @tagName(view.format),
            view.tableCount(),
            view.totalRows(),
        });
    }

    fn parseUsizeArg(arg: SExpr) DslError!usize {
        return switch (arg) {
            .int => |v| if (v >= 0) @intCast(v) else error.SyntaxError,
            else => error.SyntaxError,
        };
    }

    fn parseU32Arg(arg: SExpr) DslError!u32 {
        return switch (arg) {
            .int => |v| if (v >= 0) @intCast(v) else error.SyntaxError,
            else => error.SyntaxError,
        };
    }

    fn resolveRoTableIdx(view: *const ro_mod.ReadOnlyView, arg: SExpr) DslError!usize {
        return switch (arg) {
            .int => |v| if (v >= 0 and @as(usize, @intCast(v)) < view.tableCount()) @intCast(v) else error.InvalidArguments,
            .sym, .str => |nm| (view.findTable(nm) orelse return error.UnknownSymbol).index,
            else => error.SyntaxError,
        };
    }

    noinline fn cmdExtractHybridPareto(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const budget = try parseUsizeArg(args[0]);
        if (!self.egraph.clean) _ = try self.egraph.rebuild();

        var roots: std.ArrayList(Id) = .empty;
        defer roots.deinit(self.allocator);
        for (args[1..]) |arg| {
            const rid = try self.evalExpr(arg);
            try roots.append(self.allocator, rid);
        }

        const DslResCost = struct {
            pub const Cost = f64;
            pub fn nodeCost(_: *const @This(), node: *const DynNode) f64 {
                return @floatFromInt(1 + node.arity);
            }
            pub fn nodeResource(_: *const @This(), node: *const DynNode) u64 {
                return @as(u64, 1) + @as(u64, node.arity) * 2;
            }
        };
        const cf = DslResCost{};
        var res = hybrid_extract_mod.extractHybridPareto(DynNode, NoAnalysis, DslResCost, self.allocator, &self.egraph, &cf, roots.items, .{
            .max_resource_budget = @intCast(budget),
        }) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.InvalidArguments,
        };
        defer res.deinit(self.allocator);
        const best = res.points[res.points.len - 1];
        try out_buf.print(
            self.allocator,
            "ok extract-hybrid-pareto roots={d} points={d} best_cost={d:.2} best_res={d} exact={s} nodes={d}\n",
            .{ roots.items.len, res.points.len, best.cost, best.resource, if (res.is_exact) "true" else "false", best.dag.nodes.items.len },
        );
    }

    noinline fn cmdRoRangePar(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const path = switch (args[0]) {
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const col = try parseUsizeArg(args[2]);
        const lo = try parseU32Arg(args[3]);
        const hi = try parseU32Arg(args[4]);
        const threads = try parseUsizeArg(args[5]);
        var owned: ?[]u8 = null;
        defer if (owned) |b| self.allocator.free(b);
        const bytes = try self.readSnapBytes(path, &owned);
        var view = try ro_mod.ReadOnlyView.openWithAllocator(self.allocator, bytes, .{ .verify_sha256 = true });
        defer view.deinit();
        const ti = try resolveRoTableIdx(&view, args[1]);
        const tv = view.table(ti) orelse return error.InvalidArguments;
        var pool_opt: ?*parallel_mod.ParallelPool = null;
        if (threads > 1) {
            pool_opt = parallel_mod.ParallelPool.init(self.allocator, threads) catch |err|
                return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidArguments;
        }
        defer if (pool_opt) |p| p.deinit();
        const cnt = tv.scanRangeParallel(col, lo, hi, pool_opt);
        try out_buf.print(self.allocator, "ok ro-range-par count={d} threads={d}\n", .{ cnt, @max(threads, 1) });
    }

    noinline fn cmdRoGroupByPar(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const path = switch (args[0]) {
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const kc = try parseUsizeArg(args[2]);
        const vc = try parseUsizeArg(args[3]);
        const threads = try parseUsizeArg(args[4]);
        var owned: ?[]u8 = null;
        defer if (owned) |b| self.allocator.free(b);
        const bytes = try self.readSnapBytes(path, &owned);
        var view = try ro_mod.ReadOnlyView.openWithAllocator(self.allocator, bytes, .{ .verify_sha256 = true });
        defer view.deinit();
        const ti = try resolveRoTableIdx(&view, args[1]);
        const tv = view.table(ti) orelse return error.InvalidArguments;
        var pool_opt: ?*parallel_mod.ParallelPool = null;
        if (threads > 1) {
            pool_opt = parallel_mod.ParallelPool.init(self.allocator, threads) catch |err|
                return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidArguments;
        }
        defer if (pool_opt) |p| p.deinit();
        const sum = tv.groupBySortedSummaryParallel(kc, vc, pool_opt);
        try out_buf.print(
            self.allocator,
            "ok ro-groupby-par groups={d} rows={d} min={d} max={d} sum={d}\n",
            .{ sum.num_groups, sum.total_rows, sum.global_min, sum.global_max, sum.total_sum },
        );
    }

    noinline fn cmdSaveDbDeltaChain(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const base_path = switch (args[0]) {
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const out_path = switch (args[1]) {
            .str => |s| s,
            else => return error.SyntaxError,
        };
        _ = try self.db.rebuild();
        var owned_base: ?[]u8 = null;
        defer if (owned_base) |b| self.allocator.free(b);
        const base_bytes = try self.readSnapBytes(base_path, &owned_base);

        var base_db = try snap.loadDatabaseSnapshot(self.allocator, base_bytes);
        defer base_db.deinit();

        var owned_priors: std.ArrayList(?[]u8) = .empty;
        defer {
            for (owned_priors.items) |mb| if (mb) |b| self.allocator.free(b);
            owned_priors.deinit(self.allocator);
        }
        var prev_bytes = base_bytes;
        for (args[2..]) |pa| {
            const ppath = switch (pa) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            var ob: ?[]u8 = null;
            const pb = try self.readSnapBytes(ppath, &ob);
            try owned_priors.append(self.allocator, ob);
            _ = try snap.applyDatabaseDeltaSnapshot(self.allocator, &base_db, prev_bytes, pb);
            prev_bytes = pb;
        }

        var marker = try snap.captureDeltaBase(self.allocator, &base_db, prev_bytes);
        defer marker.deinit(self.allocator);
        const dbytes = try snap.saveDatabaseDeltaSnapshot(self.allocator, &self.db, &marker, .{});
        const dlen = dbytes.len;
        try self.writeSnapBytes(out_path, dbytes);
        try out_buf.print(self.allocator, "ok save-db-delta-chain depth={d} bytes={d}\n", .{ args.len - 1, dlen });
    }

    noinline fn cmdRoChainRange(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const base_path = switch (args[0]) {
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const col = try parseUsizeArg(args[2]);
        const lo = try parseU32Arg(args[3]);
        const hi = try parseU32Arg(args[4]);
        const n_d = args.len - 5;
        if (n_d > ro_mod.max_chain_deltas) return error.InvalidArguments;

        var owned_base: ?[]u8 = null;
        defer if (owned_base) |b| self.allocator.free(b);
        const base_bytes = try self.readSnapBytes(base_path, &owned_base);

        var owned_d: [ro_mod.max_chain_deltas]?[]u8 = .{null} ** ro_mod.max_chain_deltas;
        defer for (owned_d) |mb| if (mb) |b| self.allocator.free(b);
        var slices: [ro_mod.max_chain_deltas][]const u8 = undefined;
        for (0..n_d) |i| {
            const dp = switch (args[5 + i]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            slices[i] = try self.readSnapBytes(dp, &owned_d[i]);
        }

        const chain = try ro_mod.ReadOnlyDeltaChain.open(base_bytes, slices[0..n_d], .{ .verify_sha256 = true });
        const ti = try resolveRoTableIdx(&chain.base, args[1]);
        const cnt = chain.scanRangeCount(ti, col, lo, hi);
        const live = chain.effectiveLiveRowCount(ti);
        try out_buf.print(self.allocator, "ok ro-chain-range deltas={d} live={d} count={d}\n", .{ n_d, live, cnt });
    }

    noinline fn cmdCompactDeltaChain(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const base_path = switch (args[0]) {
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const out_path = switch (args[1]) {
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const n_d = args.len - 2;
        if (n_d > ro_mod.max_chain_deltas) return error.InvalidArguments;

        var owned_base: ?[]u8 = null;
        defer if (owned_base) |b| self.allocator.free(b);
        const base_bytes = try self.readSnapBytes(base_path, &owned_base);

        var owned_d: [ro_mod.max_chain_deltas]?[]u8 = .{null} ** ro_mod.max_chain_deltas;
        defer for (owned_d) |mb| if (mb) |b| self.allocator.free(b);
        var slices: [ro_mod.max_chain_deltas][]const u8 = undefined;
        for (0..n_d) |i| {
            const dp = switch (args[2 + i]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
            slices[i] = try self.readSnapBytes(dp, &owned_d[i]);
        }

        const v5 = try snap.compactDeltaChainToV5(self.allocator, base_bytes, slices[0..n_d], .{ .merkle_sha256 = true });
        const blen = v5.len;
        try self.writeSnapBytes(out_path, v5);
        try out_buf.print(self.allocator, "ok compact-delta-chain deltas={d} bytes={d}\n", .{ n_d, blen });
    }

    noinline fn cmdSaveDbV5Syms(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const path = switch (args[0]) {
            .str => |s| s,
            else => return error.SyntaxError,
        };
        var syms: std.ArrayList([]const u8) = .empty;
        defer syms.deinit(self.allocator);
        for (args[1..]) |sa| {
            const s = switch (sa) {
                .str, .sym => |v| v,
                else => return error.SyntaxError,
            };
            try syms.append(self.allocator, s);
        }
        _ = try self.db.rebuild();
        const bytes = try snap.saveDatabaseSnapshotEgrph05(self.allocator, &self.db, .{
            .merkle_sha256 = true,
            .zonemaps = true,
            .symbols = syms.items,
        });
        const blen = bytes.len;
        try self.writeSnapBytes(path, bytes);
        try out_buf.print(self.allocator, "ok save-db-v5-syms syms={d} bytes={d}\n", .{ syms.items.len, blen });
    }

    noinline fn cmdRoMmapRange(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const path = switch (args[0]) {
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const col = try parseUsizeArg(args[2]);
        const lo = try parseU32Arg(args[3]);
        const hi = try parseU32Arg(args[4]);
        const threads = try parseUsizeArg(args[5]);
        var view = ro_mod.ReadOnlyView.openFileMmapWithAllocator(self.allocator, path, .{ .verify_sha256 = true }) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.MmapOpenFailed, error.MmapFailed => error.SnapshotIoError,
            else => |e| e,
        };
        defer view.deinit();
        const ti = try resolveRoTableIdx(&view, args[1]);
        const tv = view.table(ti) orelse return error.InvalidArguments;
        var pool_opt: ?*parallel_mod.ParallelPool = null;
        if (threads > 1) {
            pool_opt = parallel_mod.ParallelPool.init(self.allocator, threads) catch |err|
                return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidArguments;
        }
        defer if (pool_opt) |p| p.deinit();
        const cnt = tv.scanRangeParallel(col, lo, hi, pool_opt);
        const zskip = tv.zonesSkippedForRange(col, lo, hi);
        try out_buf.print(self.allocator, "ok ro-mmap-range count={d} zones_skipped={d} mmap={s}\n", .{
            cnt, zskip, if (view.isMmapBacked()) "true" else "false",
        });
    }

    noinline fn cmdRoMmapSymLookup(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const path = switch (args[0]) {
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const col = try parseUsizeArg(args[2]);
        const sym_name = switch (args[3]) {
            .str, .sym => |s| s,
            else => return error.SyntaxError,
        };
        var view = ro_mod.ReadOnlyView.openFileMmapWithAllocator(self.allocator, path, .{ .verify_sha256 = true }) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.MmapOpenFailed, error.MmapFailed => error.SnapshotIoError,
            else => |e| e,
        };
        defer view.deinit();
        const ti = try resolveRoTableIdx(&view, args[1]);
        const tv = view.table(ti) orelse return error.InvalidArguments;
        var rows_buf: [64]u32 = undefined;
        const found = tv.lookupBySymbol(&view, col, sym_name, &rows_buf);
        try out_buf.print(self.allocator, "ok ro-mmap-sym-lookup sym={s} found={d} syms={d}\n", .{ sym_name, found, view.symbolCount() });
    }

    noinline fn cmdRoChainMmapRange(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const base_path = switch (args[0]) {
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const col = try parseUsizeArg(args[2]);
        const lo = try parseU32Arg(args[3]);
        const hi = try parseU32Arg(args[4]);
        const n_d = args.len - 5;
        if (n_d > ro_mod.max_chain_deltas) return error.InvalidArguments;
        var dpaths: [ro_mod.max_chain_deltas][]const u8 = undefined;
        for (0..n_d) |i| {
            dpaths[i] = switch (args[5 + i]) {
                .str => |s| s,
                else => return error.SyntaxError,
            };
        }
        var chain = ro_mod.ReadOnlyDeltaChain.openFilesMmap(base_path, dpaths[0..n_d], .{ .verify_sha256 = true }) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.MmapOpenFailed, error.MmapFailed => error.SnapshotIoError,
            else => |e| e,
        };
        defer chain.deinit();
        const ti = try resolveRoTableIdx(&chain.base, args[1]);
        const cnt = chain.scanRangeCount(ti, col, lo, hi);
        const live = chain.effectiveLiveRowCount(ti);
        try out_buf.print(self.allocator, "ok ro-chain-mmap-range deltas={d} live={d} count={d}\n", .{ n_d, live, cnt });
    }

    noinline fn cmdExtractHybridHwPareto(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const mem_budget = try parseUsizeArg(args[0]);
        if (!self.egraph.clean) _ = try self.egraph.rebuild();
        var roots: std.ArrayList(Id) = .empty;
        defer roots.deinit(self.allocator);
        for (args[1..]) |arg| try roots.append(self.allocator, try self.evalExpr(arg));

        const DslHwParetoCost = struct {
            pub const Cost = f64;
            pub fn nodeCost(_: *const @This(), node: *const DynNode) f64 {
                return @floatFromInt(2 + node.arity * 2);
            }
            pub fn outputBytes(_: *const @This(), node: *const DynNode) u64 {
                return (@as(u64, 1) + @as(u64, node.arity)) * 1024;
            }
            pub fn scratchBytes(_: *const @This(), node: *const DynNode) u64 {
                return @as(u64, node.arity) * 512;
            }
            pub fn streamMask(_: *const @This(), node: *const DynNode) u8 {
                return if ((node.op & 1) == 0) 0b01 else 0b10;
            }
        };
        const cf = DslHwParetoCost{};
        var res = hybrid_extract_mod.extractHybridHwPareto(DynNode, NoAnalysis, DslHwParetoCost, self.allocator, &self.egraph, &cf, roots.items, .{
            .num_streams = 2,
            .max_memory_budget = @intCast(mem_budget),
        }) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.InvalidArguments,
        };
        defer res.deinit(self.allocator);
        const best = res.points[res.points.len - 1];
        try out_buf.print(
            self.allocator,
            "ok extract-hybrid-hw-pareto roots={d} points={d} cost={d:.1} peak={d} makespan={d:.1} exact={s} local_exact={} barrier_segmented={}\n",
            .{ roots.items.len, res.points.len, best.cost, best.peak_bytes, best.makespan, if (res.is_exact) "true" else "false", res.local_exact, res.barrier_segmented },
        );
    }

    noinline fn cmdHybridScopePush(self: *DslSession, label: []const u8, out_buf: *std.ArrayList(u8)) DslError!void {
        if (!self.egraph.clean) _ = try self.egraph.rebuild();
        _ = try self.db.rebuild();
        const eg_tok = try self.egraph.checkpoint();
        errdefer self.egraph.rollback(eg_tok) catch {};
        const db_tok = try self.db.checkpoint();
        try out_buf.print(self.allocator, "ok hybrid-scope-push label={s} eg_depth={d} db_depth={d}\n", .{ label, eg_tok.depth, db_tok.depth });
    }

    noinline fn cmdHybridScopePop(self: *DslSession, out_buf: *std.ArrayList(u8)) DslError!void {
        const eg_d = self.egraph.checkpointDepth();
        const db_d = self.db.checkpointDepth();
        if (eg_d == 0 or db_d == 0) return error.InvalidArguments;
        try self.egraph.rollback(.{ .depth = eg_d });
        try self.db.rollback(.{ .depth = db_d });
        try out_buf.print(self.allocator, "ok hybrid-scope-pop eg_depth={d} db_depth={d}\n", .{ self.egraph.checkpointDepth(), self.db.checkpointDepth() });
    }

    noinline fn cmdRoRange(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const path = switch (args[0]) {
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const tname = switch (args[1]) {
            .sym => |s| s,
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const col: usize = switch (args[2]) {
            .int => |v| if (v >= 0) @intCast(v) else return error.SyntaxError,
            else => return error.SyntaxError,
        };
        const lo: u32 = switch (args[3]) {
            .int => |v| if (v >= 0) @intCast(v) else return error.SyntaxError,
            else => return error.SyntaxError,
        };
        const hi: u32 = switch (args[4]) {
            .int => |v| if (v >= 0) @intCast(v) else return error.SyntaxError,
            else => return error.SyntaxError,
        };
        var owned: ?[]u8 = null;
        defer if (owned) |b| self.allocator.free(b);
        const bytes = try self.readSnapBytes(path, &owned);
        var view = try ro_mod.ReadOnlyView.openWithAllocator(self.allocator, bytes, .{ .verify_sha256 = true });
        defer view.deinit();
        const f = view.findTable(tname) orelse return error.UnknownSymbol;
        var cur = f.view.scanRange(col, lo, hi, null);
        const hits = cur.countAll();
        try out_buf.print(self.allocator, "ok ro-range hits={d}\n", .{hits});
    }

    noinline fn cmdRoSemiJoin(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const path = switch (args[0]) {
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const t1_name = switch (args[1]) {
            .sym => |s| s,
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const c1: usize = switch (args[2]) {
            .int => |v| if (v >= 0) @intCast(v) else return error.SyntaxError,
            else => return error.SyntaxError,
        };
        const t2_name = switch (args[3]) {
            .sym => |s| s,
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const c2: usize = switch (args[4]) {
            .int => |v| if (v >= 0) @intCast(v) else return error.SyntaxError,
            else => return error.SyntaxError,
        };
        var owned: ?[]u8 = null;
        defer if (owned) |b| self.allocator.free(b);
        const bytes = try self.readSnapBytes(path, &owned);
        var view = try ro_mod.ReadOnlyView.openWithAllocator(self.allocator, bytes, .{ .verify_sha256 = true });
        defer view.deinit();
        const f1 = view.findTable(t1_name) orelse return error.UnknownSymbol;
        const f2 = view.findTable(t2_name) orelse return error.UnknownSymbol;
        var cur = ro_mod.ReadOnlySemiJoin.init(f1.view, c1, f2.view, c2);
        const hits = cur.countAll();
        try out_buf.print(self.allocator, "ok ro-semijoin hits={d}\n", .{hits});
    }

    noinline fn cmdRoGroupBy(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const path = switch (args[0]) {
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const tname = switch (args[1]) {
            .sym => |s| s,
            .str => |s| s,
            else => return error.SyntaxError,
        };
        const kcol: usize = switch (args[2]) {
            .int => |v| if (v >= 0) @intCast(v) else return error.SyntaxError,
            else => return error.SyntaxError,
        };
        const vcol: usize = switch (args[3]) {
            .int => |v| if (v >= 0) @intCast(v) else return error.SyntaxError,
            else => return error.SyntaxError,
        };
        var owned: ?[]u8 = null;
        defer if (owned) |b| self.allocator.free(b);
        const bytes = try self.readSnapBytes(path, &owned);
        var view = try ro_mod.ReadOnlyView.openWithAllocator(self.allocator, bytes, .{ .verify_sha256 = true });
        defer view.deinit();
        const f = view.findTable(tname) orelse return error.UnknownSymbol;
        var cur = f.view.groupBySorted(kcol, vcol);
        var groups: u64 = 0;
        var total_rows: u64 = 0;
        var total_sum: u64 = 0;
        while (cur.next()) |g| {
            groups += 1;
            total_rows += g.count;
            total_sum += g.sum_val;
        }
        try out_buf.print(self.allocator, "ok ro-groupby groups={d} rows={d} sum={d}\n", .{ groups, total_rows, total_sum });
    }

    noinline fn cmdExtractTreewidth(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        if (args.len < 1 or args.len > 2) return error.ArityMismatch;
        const roots = try self.evalRoots(args[0]);
        defer self.allocator.free(roots);
        if (!self.egraph.clean) _ = try self.egraph.rebuild();
        const max_tw: u8 = if (args.len == 2) blk: {
            const v = switch (args[1]) {
                .int => |n| n,
                else => return error.SyntaxError,
            };
            if (v < 0 or v > 11) return error.SyntaxError;
            break :blk @intCast(v);
        } else 10;

        const cf = DslCostFn{ .ctors = self.ctors.items };
        var res = try treewidth_mod.extractTreewidthOptimal(
            DynNode,
            NoAnalysis,
            DslCostFn,
            self.allocator,
            &self.egraph,
            &cf,
            roots,
            .{ .max_treewidth = max_tw },
        );
        defer res.deinit(self.allocator);
        for (res.dag.roots.items) |root| {
            try self.formatRecExpr(res.dag.nodes.items, root.index(), out_buf);
            try out_buf.append(self.allocator, '\n');
        }
    }

    fn runMultiBudgetDim(
        self: *DslSession,
        comptime K: usize,
        roots: []const Id,
        caps: []const f64,
        node_caps: ?[]const f64,
        out_buf: *std.ArrayList(u8),
    ) DslError!void {
        const MultiCost = struct {
            ctors: []const CtorInfo,
            pub fn nodeCost(mc: *const @This(), n: *const DynNode) f64 {
                if (n.op < DynNode.op_ctor_base) return 0.0;
                const ci: usize = n.op - DynNode.op_ctor_base;
                return if (ci < mc.ctors.len) mc.ctors[ci].cost else 1.0;
            }
            pub fn nodeResources(mc: *const @This(), n: *const DynNode) [K]f64 {
                var out: [K]f64 = .{0.0} ** K;
                if (n.op < DynNode.op_ctor_base) return out;
                const ci: usize = n.op - DynNode.op_ctor_base;
                if (ci < mc.ctors.len) {
                    for (0..K) |d| out[d] = mc.ctors[ci].resources[d];
                }
                return out;
            }
        };
        const cf = MultiCost{ .ctors = self.ctors.items };
        var budget = extract_mod.MultiResourceBudget(K){
            .max_total = .{std.math.inf(f64)} ** K,
            .max_node = .{std.math.inf(f64)} ** K,
        };
        for (0..K) |d| {
            budget.max_total[d] = caps[d];
            if (node_caps) |nc| budget.max_node[d] = nc[d];
        }
        var res = try extract_mod.extractMultiBudgetOptimal(
            DynNode,
            NoAnalysis,
            MultiCost,
            K,
            self.allocator,
            &self.egraph,
            &cf,
            roots,
            budget,
        );
        defer res.deinit(self.allocator);
        for (res.dag.roots.items) |root| {
            try self.formatRecExpr(res.dag.nodes.items, root.index(), out_buf);
            try out_buf.append(self.allocator, '\n');
        }
    }

    noinline fn cmdExtractBudget(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        if (args.len < 2 or args.len > 3) return error.ArityMismatch;
        const roots = try self.evalRoots(args[0]);
        defer self.allocator.free(roots);
        if (!self.egraph.clean) _ = try self.egraph.rebuild();

        const cap_list = switch (args[1]) {
            .list => |l| l,
            else => return error.SyntaxError,
        };
        if (cap_list.len < 1 or cap_list.len > 4) return error.ArityMismatch;
        var caps: [4]f64 = .{ 0, 0, 0, 0 };
        for (cap_list, 0..) |item, i| caps[i] = try parseNumberF64(item);

        var node_caps_buf: [4]f64 = .{ 0, 0, 0, 0 };
        const node_caps: ?[]const f64 = if (args.len == 3) blk: {
            const nl = switch (args[2]) {
                .list => |l| l,
                else => return error.SyntaxError,
            };
            if (nl.len != cap_list.len) return error.ArityMismatch;
            for (nl, 0..) |item, i| node_caps_buf[i] = try parseNumberF64(item);
            break :blk node_caps_buf[0..nl.len];
        } else null;

        switch (cap_list.len) {
            1 => try self.runMultiBudgetDim(1, roots, caps[0..1], node_caps, out_buf),
            2 => try self.runMultiBudgetDim(2, roots, caps[0..2], node_caps, out_buf),
            3 => try self.runMultiBudgetDim(3, roots, caps[0..3], node_caps, out_buf),
            4 => try self.runMultiBudgetDim(4, roots, caps[0..4], node_caps, out_buf),
            else => unreachable,
        }
    }

    fn cmdSetMemory(self: *DslSession, args: []const SExpr) DslError!void {
        // `(set-memory Ctor output_bytes [scratch_bytes [alias_arg]])`
        if (args.len < 2 or args.len > 4) return error.ArityMismatch;
        const cname = switch (args[0]) {
            .sym => |s| s,
            else => return error.SyntaxError,
        };
        const ci = self.ctor_by_name.get(cname) orelse return error.UnknownSymbol;
        const out_i = switch (args[1]) {
            .int => |v| v,
            else => return error.SyntaxError,
        };
        if (out_i < 0) return error.SyntaxError;
        self.ctors.items[ci].output_bytes = @intCast(out_i);
        if (args.len >= 3) {
            const scr_i = switch (args[2]) {
                .int => |v| v,
                else => return error.SyntaxError,
            };
            if (scr_i < 0) return error.SyntaxError;
            self.ctors.items[ci].scratch_bytes = @intCast(scr_i);
        }
        if (args.len == 4) {
            const al_i = switch (args[3]) {
                .int => |v| v,
                else => return error.SyntaxError,
            };
            if (al_i < -1 or al_i >= 4) return error.SyntaxError;
            self.ctors.items[ci].alias_input = if (al_i >= 0) @intCast(al_i) else null;
        }
    }

    const DslPeakCostFn = struct {
        pub const Cost = f64;
        ctors: []const CtorInfo,
        pub fn nodeCost(self: *const @This(), n: *const DynNode) f64 {
            if (n.op < DynNode.op_ctor_base) return 0.0;
            const ci: usize = n.op - DynNode.op_ctor_base;
            return if (ci < self.ctors.len) self.ctors[ci].cost else 1.0;
        }
        pub fn outputBytes(self: *const @This(), n: *const DynNode) u64 {
            if (n.op < DynNode.op_ctor_base) return 0;
            const ci: usize = n.op - DynNode.op_ctor_base;
            return if (ci < self.ctors.len) self.ctors[ci].output_bytes else 0;
        }
        pub fn scratchBytes(self: *const @This(), n: *const DynNode) u64 {
            if (n.op < DynNode.op_ctor_base) return 0;
            const ci: usize = n.op - DynNode.op_ctor_base;
            return if (ci < self.ctors.len) self.ctors[ci].scratch_bytes else 0;
        }
        pub fn aliasInput(self: *const @This(), n: *const DynNode) ?u32 {
            if (n.op < DynNode.op_ctor_base) return null;
            const ci: usize = n.op - DynNode.op_ctor_base;
            return if (ci < self.ctors.len) self.ctors[ci].alias_input else null;
        }
    };

    noinline fn cmdPeakExtract(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        // `(peak-extract expr budget_bytes [:no-alias])`
        if (args.len < 2 or args.len > 3) return error.ArityMismatch;
        const roots = try self.evalRoots(args[0]);
        defer self.allocator.free(roots);
        const budget_i = switch (args[1]) {
            .int => |v| v,
            else => return error.SyntaxError,
        };
        if (budget_i < 0) return error.SyntaxError;
        var allow_alias = true;
        if (args.len == 3) {
            const flag = switch (args[2]) {
                .sym => |s| s,
                else => return error.SyntaxError,
            };
            if (!std.mem.eql(u8, flag, ":no-alias")) return error.SyntaxError;
            allow_alias = false;
        }
        if (!self.egraph.clean) _ = try self.egraph.rebuild();
        const cf = DslPeakCostFn{ .ctors = self.ctors.items };
        var res = try optimal_mod.extractPeakMemoryOptimal(
            DynNode,
            NoAnalysis,
            DslPeakCostFn,
            self.allocator,
            &self.egraph,
            &cf,
            roots,
            .{ .memory_budget = @intCast(budget_i), .allow_in_place = allow_alias },
        );
        defer res.deinit(self.allocator);
        self.telemetry.peak_extractions += 1;
        var line_buf: [160]u8 = undefined;
        const summary = std.fmt.bufPrint(&line_buf, "(peak-result cost {d:.3} peak {d} exact {s})\n", .{
            res.cost,
            res.peak_bytes,
            if (res.is_exact) "true" else "false",
        }) catch unreachable;
        try out_buf.appendSlice(self.allocator, summary);
        for (res.dag.roots.items) |root| {
            try self.formatRecExpr(res.dag.nodes.items, root.index(), out_buf);
            try out_buf.append(self.allocator, '\n');
        }
    }

    fn cmdSetHw(self: *DslSession, args: []const SExpr) DslError!void {
        // `(set-hw Ctor output_regs [scratch_regs [stream_mask]])`
        if (args.len < 2 or args.len > 4) return error.ArityMismatch;
        const cname = switch (args[0]) {
            .sym => |s| s,
            else => return error.SyntaxError,
        };
        const ci = self.ctor_by_name.get(cname) orelse return error.UnknownSymbol;
        const out_r = switch (args[1]) {
            .int => |v| v,
            else => return error.SyntaxError,
        };
        if (out_r < 0 or out_r > std.math.maxInt(u32)) return error.SyntaxError;
        self.ctors.items[ci].output_regs = @intCast(out_r);
        if (args.len >= 3) {
            const scr_r = switch (args[2]) {
                .int => |v| v,
                else => return error.SyntaxError,
            };
            if (scr_r < 0 or scr_r > std.math.maxInt(u32)) return error.SyntaxError;
            self.ctors.items[ci].scratch_regs = @intCast(scr_r);
        }
        if (args.len >= 4) {
            const sm = switch (args[3]) {
                .int => |v| v,
                else => return error.SyntaxError,
            };
            if (sm < 1 or sm > 255) return error.SyntaxError;
            self.ctors.items[ci].stream_mask = @intCast(sm);
        }
    }

    const DslHwCost = struct {
        ctors: []const CtorInfo,
        all_mask: u8,
        pub fn nodeCost(self: *const @This(), n: *const DynNode) f64 {
            if (n.op < DynNode.op_ctor_base) return 0.0;
            const ci: usize = n.op - DynNode.op_ctor_base;
            return if (ci < self.ctors.len) self.ctors[ci].cost else 1.0;
        }
        pub fn outputBytes(self: *const @This(), n: *const DynNode) u64 {
            if (n.op < DynNode.op_ctor_base) return 0;
            const ci: usize = n.op - DynNode.op_ctor_base;
            return if (ci < self.ctors.len) self.ctors[ci].output_bytes else 0;
        }
        pub fn scratchBytes(self: *const @This(), n: *const DynNode) u64 {
            if (n.op < DynNode.op_ctor_base) return 0;
            const ci: usize = n.op - DynNode.op_ctor_base;
            return if (ci < self.ctors.len) self.ctors[ci].scratch_bytes else 0;
        }
        pub fn outputRegs(self: *const @This(), n: *const DynNode) u32 {
            if (n.op < DynNode.op_ctor_base) return 0;
            const ci: usize = n.op - DynNode.op_ctor_base;
            return if (ci < self.ctors.len) self.ctors[ci].output_regs else 0;
        }
        pub fn scratchRegs(self: *const @This(), n: *const DynNode) u32 {
            if (n.op < DynNode.op_ctor_base) return 0;
            const ci: usize = n.op - DynNode.op_ctor_base;
            return if (ci < self.ctors.len) self.ctors[ci].scratch_regs else 0;
        }
        pub fn streamMask(self: *const @This(), n: *const DynNode) u8 {
            if (n.op < DynNode.op_ctor_base) return self.all_mask;
            const ci: usize = n.op - DynNode.op_ctor_base;
            if (ci < self.ctors.len) {
                const m = self.ctors[ci].stream_mask & self.all_mask;
                if (m != 0) return m;
            }
            return self.all_mask;
        }
        pub fn aliasInput(self: *const @This(), n: *const DynNode) ?u32 {
            if (n.op < DynNode.op_ctor_base) return null;
            const ci: usize = n.op - DynNode.op_ctor_base;
            return if (ci < self.ctors.len) self.ctors[ci].alias_input else null;
        }
    };

    noinline fn cmdHwScheduleExtract(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        // `(hw-schedule-extract expr mem_budget reg_budget num_streams)`
        if (args.len != 4) return error.ArityMismatch;
        const roots = try self.evalRoots(args[0]);
        defer self.allocator.free(roots);
        const mem_i = switch (args[1]) {
            .int => |v| v,
            else => return error.SyntaxError,
        };
        const reg_i = switch (args[2]) {
            .int => |v| v,
            else => return error.SyntaxError,
        };
        const streams_i = switch (args[3]) {
            .int => |v| v,
            else => return error.SyntaxError,
        };
        if (mem_i < 0 or reg_i < 0 or reg_i > std.math.maxInt(u32) or streams_i < 1 or streams_i > 8) {
            return error.SyntaxError;
        }
        if (!self.egraph.clean) _ = try self.egraph.rebuild();
        const cf = DslHwCost{
            .ctors = self.ctors.items,
            .all_mask = @intCast((@as(u16, 1) << @as(u4, @intCast(streams_i))) - 1),
        };
        var res = hw_sched.extractHardwareScheduleOptimal(
            DynNode,
            NoAnalysis,
            DslHwCost,
            self.allocator,
            &self.egraph,
            &cf,
            roots,
            .{
                .num_streams = @intCast(streams_i),
                .memory_budget = @intCast(mem_i),
                .register_budget = @intCast(reg_i),
                .allow_in_place = true,
            },
        ) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.CheckFailed,
        };
        defer res.deinit(self.allocator);
        self.telemetry.hw_schedule_extractions += 1;
        try out_buf.print(
            self.allocator,
            "(hw-schedule makespan {d:.3} cost {d:.3} peak-bytes {d} peak-regs {d} live-vals {d} exact {s})\n",
            .{ res.makespan, res.cost, res.peak_bytes, res.peak_regs, res.peak_live_values, if (res.is_exact) "true" else "false" },
        );
    }

    fn cmdSyncEGraphToDb(self: *DslSession, out_buf: *std.ArrayList(u8)) DslError!void {
        if (!self.egraph.clean) _ = try self.egraph.rebuild();
        const tid = if (self.rel_by_name.get("EGraphNode")) |ex|
            ex
        else blk: {
            const name_owned = try self.allocator.dupe(u8, "EGraphNode");
            errdefer self.allocator.free(name_owned);
            const t = try self.db.addTable(.{ .name = name_owned, .arity = 5, .n_keys = 5 });
            try self.rel_names.append(self.allocator, name_owned);
            try self.rel_by_name.put(self.allocator, name_owned, t);
            break :blk t;
        };
        var projected: usize = 0;
        for (self.egraph.classIds(), self.egraph.classValues()) |cid, eclass| {
            for (eclass.nodes.items) |*node| {
                const ch = node.children();
                const c0: u32 = if (ch.len > 0) self.egraph.find(ch[0]).raw() else std.math.maxInt(u32);
                const c1: u32 = if (ch.len > 1) self.egraph.find(ch[1]).raw() else std.math.maxInt(u32);
                const pay: u32 = @truncate(@as(u64, @bitCast(node.payload)));
                if (try self.db.insert(tid, &.{ node.op, pay, c0, c1, cid.raw() })) projected += 1;
            }
        }
        _ = try self.db.rebuild();
        try out_buf.print(self.allocator, "ok sync-egraph-to-db projected={d}\n", .{projected});
    }

    fn cmdSyncDbToEGraph(self: *DslSession, rel_expr: SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        const rname = switch (rel_expr) {
            .sym => |s| s,
            else => return error.SyntaxError,
        };
        const tid = self.rel_by_name.get(rname) orelse return error.UnknownSymbol;
        const tbl = self.db.getTable(tid);
        if (tbl.spec.arity < 2) return error.ArityMismatch;
        var imported: usize = 0;
        var ri: u32 = 0;
        while (ri < tbl.num_rows) : (ri += 1) {
            if (!tbl.isAlive(ri)) continue;
            const a = tbl.cols[0].items[ri];
            const b = tbl.cols[1].items[ri];
            if (a >= self.egraph.slab_len or b >= self.egraph.slab_len) continue;
            if (try self.egraph.union_(@enumFromInt(a), @enumFromInt(b))) imported += 1;
        }
        if (imported > 0) _ = try self.egraph.rebuild();
        try out_buf.print(self.allocator, "ok sync-db-to-egraph imported={d}\n", .{imported});
    }

    noinline fn cmdStreamExtract(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        // `(stream-extract expr budget_bytes num_streams [:no-alias])`
        if (args.len < 3 or args.len > 4) return error.ArityMismatch;
        const roots = try self.evalRoots(args[0]);
        defer self.allocator.free(roots);
        const budget_i = switch (args[1]) {
            .int => |v| v,
            else => return error.SyntaxError,
        };
        const streams_i = switch (args[2]) {
            .int => |v| v,
            else => return error.SyntaxError,
        };
        if (budget_i < 0 or streams_i < 1 or streams_i > 8) return error.SyntaxError;
        var allow_alias = true;
        if (args.len == 4) {
            const flag = switch (args[3]) {
                .sym => |s| s,
                else => return error.SyntaxError,
            };
            if (!std.mem.eql(u8, flag, ":no-alias")) return error.SyntaxError;
            allow_alias = false;
        }
        if (!self.egraph.clean) _ = try self.egraph.rebuild();
        const cf = DslPeakCostFn{ .ctors = self.ctors.items };
        var res = try stream_mod.extractConcurrentPeakMemoryOptimal(
            DynNode,
            NoAnalysis,
            DslPeakCostFn,
            self.allocator,
            &self.egraph,
            &cf,
            roots,
            .{
                .memory_budget = @intCast(budget_i),
                .num_streams = @intCast(streams_i),
                .allow_in_place = allow_alias,
            },
        );
        defer res.deinit(self.allocator);
        self.telemetry.stream_extractions += 1;
        var line_buf: [200]u8 = undefined;
        const summary = std.fmt.bufPrint(&line_buf, "(stream-result makespan {d:.3} cost {d:.3} peak {d} streams {d} pareto {d} exact {s})\n", .{
            res.makespan,
            res.cost,
            res.peak_bytes,
            streams_i,
            res.pareto.len,
            if (res.is_exact) "true" else "false",
        }) catch unreachable;
        try out_buf.appendSlice(self.allocator, summary);
        for (res.dag.roots.items) |root| {
            try self.formatRecExpr(res.dag.nodes.items, root.index(), out_buf);
            try out_buf.append(self.allocator, '\n');
        }
    }

    fn cmdCheckDred(self: *DslSession, args: []const SExpr, out_buf: *std.ArrayList(u8)) DslError!void {
        // `(check-dred [(facts Rel...)] (retract (Rel k...)) | (insert (Rel v...)) | (expect (Rel v...)) | (absent (Rel k...)) | (count Rel N) ...)`
        if (args.len == 0) return error.ArityMismatch;
        const rr_slice = try self.allocator.alloc(rel.RelationalRule, self.rel_rules.items.len);
        defer self.allocator.free(rr_slice);
        for (self.rel_rules.items, 0..) |*sr, i| rr_slice[i] = sr.asRule();

        var fact_tables: std.ArrayList(rel.TableId) = .empty;
        defer fact_tables.deinit(self.allocator);
        var start_idx: usize = 0;

        if (args[0] == .list and args[0].list.len > 0 and args[0].list[0] == .sym and std.mem.eql(u8, args[0].list[0].sym, "facts")) {
            for (args[0].list[1..]) |item| {
                const rname = switch (item) {
                    .sym => |s| s,
                    else => return error.SyntaxError,
                };
                const tid = self.rel_by_name.get(rname) orelse return error.UnknownRelation;
                try fact_tables.append(self.allocator, tid);
            }
            start_idx = 1;
        } else if (self.db.epoch != 0) {
            // Infer pure base-fact tables (never targeted by a rule head) if db already materialized.
            const is_target = try self.allocator.alloc(bool, self.db.tables.items.len);
            defer self.allocator.free(is_target);
            @memset(is_target, false);
            for (rr_slice) |rule| {
                for (rule.actions) |act| switch (act) {
                    .insert => |ins| is_target[ins.table.index()] = true,
                    else => {},
                };
            }
            for (0..self.db.tables.items.len) |ti| {
                if (!is_target[ti]) try fact_tables.append(self.allocator, rel.TableId.fromIndex(ti));
            }
        }

        var dred = try self.db.beginDRedMaintenance(rr_slice, .{ .facts = .{ .fact_tables = fact_tables.items } });
        defer dred.deinit();
        const init_rep = try dred.run(256);
        if (!init_rep.saturated) return error.CheckFailed;

        var total_overdeleted: usize = 0;
        var total_rederived: usize = 0;
        var last_tuples: usize = init_rep.tuples;
        var last_derivations: usize = init_rep.derivations;

        for (args[start_idx..]) |clause| {
            const cl = switch (clause) {
                .list => |l| l,
                else => return error.SyntaxError,
            };
            if (cl.len == 0) return error.SyntaxError;
            const kind = switch (cl[0]) {
                .sym => |s| s,
                else => return error.SyntaxError,
            };
            if (std.mem.eql(u8, kind, "retract") or std.mem.eql(u8, kind, "insert")) {
                if (cl.len != 2) return error.ArityMismatch;
                const fl = switch (cl[1]) {
                    .list => |l| l,
                    else => return error.SyntaxError,
                };
                if (fl.len == 0) return error.SyntaxError;
                const rname = switch (fl[0]) {
                    .sym => |s| s,
                    else => return error.SyntaxError,
                };
                const tid = self.rel_by_name.get(rname) orelse return error.UnknownRelation;
                const t = self.db.getTable(tid);
                var row_buf: [16]rel.Value = undefined;
                if (std.mem.eql(u8, kind, "retract")) {
                    if (fl.len - 1 != t.spec.n_keys) return error.ArityMismatch;
                    for (fl[1..], 0..) |a, i| row_buf[i] = try self.internValue(a);
                    _ = try dred.retractFact(tid, row_buf[0..t.spec.n_keys]);
                } else {
                    if (fl.len - 1 != t.spec.arity) return error.ArityMismatch;
                    for (fl[1..], 0..) |a, i| row_buf[i] = try self.internValue(a);
                    _ = try dred.insertFact(tid, row_buf[0..t.spec.arity]);
                }
                const rep = try dred.run(256);
                if (!rep.saturated or rep.reference.reset_tables != 0) return error.CheckFailed;
                total_overdeleted += rep.overdeleted;
                total_rederived += rep.rederived;
                last_tuples = rep.tuples;
                last_derivations = rep.derivations;
            } else if (std.mem.eql(u8, kind, "expect")) {
                if (cl.len != 2) return error.ArityMismatch;
                try self.cmdCheck(cl[1]);
                self.telemetry.checks_passed += 1;
            } else if (std.mem.eql(u8, kind, "absent")) {
                if (cl.len != 2) return error.ArityMismatch;
                const fl = switch (cl[1]) {
                    .list => |l| l,
                    else => return error.SyntaxError,
                };
                if (fl.len == 0) return error.SyntaxError;
                const rname = switch (fl[0]) {
                    .sym => |s| s,
                    else => return error.SyntaxError,
                };
                const tid = self.rel_by_name.get(rname) orelse return error.UnknownRelation;
                const t = self.db.getTable(tid);
                if (fl.len - 1 != t.spec.n_keys) return error.ArityMismatch;
                var row_buf: [16]rel.Value = undefined;
                for (fl[1..], 0..) |a, i| row_buf[i] = try self.internValue(a);
                if (self.db.lookup(tid, row_buf[0..t.spec.n_keys]) != null) return error.CheckFailed;
                self.telemetry.checks_passed += 1;
            } else if (std.mem.eql(u8, kind, "count")) {
                if (cl.len != 3) return error.ArityMismatch;
                const rname = switch (cl[1]) {
                    .sym => |s| s,
                    else => return error.SyntaxError,
                };
                const expected_i = switch (cl[2]) {
                    .int => |v| v,
                    else => return error.SyntaxError,
                };
                if (expected_i < 0) return error.SyntaxError;
                const tid = self.rel_by_name.get(rname) orelse return error.UnknownRelation;
                if (self.db.getTable(tid).activeRowCount() != @as(usize, @intCast(expected_i))) return error.CheckFailed;
                self.telemetry.checks_passed += 1;
            } else return error.SyntaxError;
        }
        self.telemetry.dred_checks += 1;
        self.telemetry.dred_overdeleted += total_overdeleted;
        self.telemetry.dred_rederived += total_rederived;
        var line_buf: [192]u8 = undefined;
        const summary = std.fmt.bufPrint(&line_buf, "(dred-ok overdeleted {d} rederived {d} tuples {d} derivations {d})\n", .{
            total_overdeleted,
            total_rederived,
            last_tuples,
            last_derivations,
        }) catch unreachable;
        try out_buf.appendSlice(self.allocator, summary);
    }

    fn cmdSlottedAdd(self: *DslSession, args: []const SExpr) DslError!void {
        // `(slotted-add name op (binders...) (slots...) (children...))`
        if (args.len != 5) return error.ArityMismatch;
        const name = switch (args[0]) {
            .sym => |s| s,
            else => return error.SyntaxError,
        };
        const op_raw = switch (args[1]) {
            .int => |v| if (v < 0 or v > std.math.maxInt(u32)) return error.SyntaxError else @as(u32, @intCast(v)),
            .sym => |s| try self.internSymbol(s),
            else => return error.SyntaxError,
        };
        const b_list = switch (args[2]) {
            .list => |l| l,
            else => return error.SyntaxError,
        };
        const s_list = switch (args[3]) {
            .list => |l| l,
            else => return error.SyntaxError,
        };
        const c_list = switch (args[4]) {
            .list => |l| l,
            else => return error.SyntaxError,
        };

        const binders = try self.allocator.alloc(slotted_mod.Slot, b_list.len);
        defer self.allocator.free(binders);
        for (b_list, 0..) |b, i| {
            binders[i] = try self.parseSlottedSlot(b);
            if (std.mem.indexOfScalar(slotted_mod.Slot, binders[0..i], binders[i]) != null) return error.SyntaxError;
        }

        const dslots = try self.allocator.alloc(slotted_mod.Slot, s_list.len);
        defer self.allocator.free(dslots);
        for (s_list, 0..) |s, i| {
            dslots[i] = try self.parseSlottedSlot(s);
        }

        const chs = try self.allocator.alloc(slotted_mod.AppliedId, c_list.len);
        defer self.allocator.free(chs);
        for (c_list, 0..) |c, i| {
            const cname = switch (c) {
                .sym => |s| s,
                else => return error.SyntaxError,
            };
            chs[i] = try self.slottedBinding(cname);
        }

        var app = try self.slotted.add(.{
            .op = op_raw,
            .binders = binders,
            .direct_slots = dslots,
            .children = chs,
        });
        errdefer app.deinit(self.allocator);

        if (self.slotted_bindings.getPtr(name)) |existing| {
            existing.deinit(self.allocator);
            existing.* = app;
        } else {
            const owned = try self.allocator.dupe(u8, name);
            errdefer self.allocator.free(owned);
            try self.slotted_bindings.put(self.allocator, owned, app);
        }
    }

    fn cmdSlottedUnion(self: *DslSession, args: []const SExpr) DslError!void {
        if (args.len != 2) return error.ArityMismatch;
        const an = switch (args[0]) {
            .sym => |s| s,
            else => return error.SyntaxError,
        };
        const bn = switch (args[1]) {
            .sym => |s| s,
            else => return error.SyntaxError,
        };
        const a = try self.slottedBinding(an);
        const b = try self.slottedBinding(bn);
        _ = try self.slotted.unionApplied(a, b);
        _ = try self.slotted.rebuild();
    }

    fn cmdSlottedCheckEquiv(self: *DslSession, args: []const SExpr) DslError!void {
        if (args.len != 2) return error.ArityMismatch;
        const an = switch (args[0]) {
            .sym => |s| s,
            else => return error.SyntaxError,
        };
        const bn = switch (args[1]) {
            .sym => |s| s,
            else => return error.SyntaxError,
        };
        const a = try self.slottedBinding(an);
        const b = try self.slottedBinding(bn);
        if (!try self.slotted.areEquiv(a, b)) return error.CheckFailed;
    }

    fn cmdSaveSnapshot(self: *DslSession, path: []const u8, is_slotted: bool) DslError!void {
        const bytes: []u8 = if (is_slotted) blk: {
            if (self.slotted.dirty or self.slotted.dirty_worklist.items.len > 0) _ = try self.slotted.rebuild();
            break :blk try snap.saveSlottedSnapshot(self.allocator, &self.slotted);
        } else blk: {
            if (!self.egraph.clean) _ = try self.egraph.rebuild();
            break :blk try snap.saveSnapshot(DynNode, NoAnalysis, self.allocator, &self.egraph);
        };

        if (self.file_hooks) |hooks| {
            defer self.allocator.free(bytes);
            hooks.writeFile(hooks.ctx, path, bytes) catch return error.SnapshotIoError;
            return;
        }
        errdefer self.allocator.free(bytes);
        if (self.mem_snapshots.getPtr(path)) |existing| {
            self.allocator.free(existing.*);
            existing.* = bytes;
        } else {
            const pcopy = try self.allocator.dupe(u8, path);
            errdefer self.allocator.free(pcopy);
            try self.mem_snapshots.put(self.allocator, pcopy, bytes);
        }
    }

    fn cmdLoadSnapshot(self: *DslSession, path: []const u8, force_slotted: bool) DslError!void {
        var owned_bytes: ?[]u8 = null;
        defer if (owned_bytes) |b| self.allocator.free(b);

        const bytes: []const u8 = if (self.file_hooks) |hooks| blk: {
            owned_bytes = hooks.readFile(hooks.ctx, self.allocator, path) catch return error.SnapshotIoError;
            break :blk owned_bytes.?;
        } else self.mem_snapshots.get(path) orelse return error.SnapshotIoError;

        const hdr = try snap.verifyAnySnapshot(bytes);
        switch (hdr) {
            .slotted_v2 => {
                var loaded = try snap.loadSlottedSnapshot(self.allocator, bytes);
                self.slotted.deinit();
                self.slotted = loaded;
                _ = &loaded;
            },
            .unified_v3 => {
                if (force_slotted) return error.InvalidMagic;
                try self.installLoadedDb(bytes);
            },
            .delta_v4 => return error.InvalidMagic,
            .egraph_v1 => {
                if (force_slotted) return error.InvalidMagic;
                var loaded = try snap.loadSnapshot(DynNode, NoAnalysis, self.allocator, bytes);
                self.egraph.deinit();
                self.egraph = loaded;
                var it = self.bindings.iterator();
                while (it.next()) |e| {
                    if (e.value_ptr.*.index() < self.egraph.slab_len) {
                        e.value_ptr.* = self.egraph.find(e.value_ptr.*);
                    }
                }
                _ = &loaded;
            },
        }
    }

    fn cmdSaveDbSnapshot(self: *DslSession, path: []const u8) DslError!void {
        _ = try self.db.rebuild();
        const bytes = try snap.saveDatabaseSnapshot(self.allocator, &self.db);
        if (self.file_hooks) |hooks| {
            defer self.allocator.free(bytes);
            hooks.writeFile(hooks.ctx, path, bytes) catch return error.SnapshotIoError;
            return;
        }
        errdefer self.allocator.free(bytes);
        if (self.mem_snapshots.getPtr(path)) |existing| {
            self.allocator.free(existing.*);
            existing.* = bytes;
        } else {
            const pcopy = try self.allocator.dupe(u8, path);
            errdefer self.allocator.free(pcopy);
            try self.mem_snapshots.put(self.allocator, pcopy, bytes);
        }
    }

    fn installLoadedDb(self: *DslSession, bytes: []const u8) DslError!void {
        var loaded = try snap.loadDatabaseSnapshot(self.allocator, bytes);
        errdefer loaded.deinit();
        var new_names: std.ArrayList([]u8) = .empty;
        errdefer {
            for (new_names.items) |n| self.allocator.free(n);
            new_names.deinit(self.allocator);
        }
        var new_map: std.StringHashMapUnmanaged(rel.TableId) = .empty;
        errdefer new_map.deinit(self.allocator);
        for (loaded.tables.items, 0..) |*tbl, i| {
            const ncopy = try self.allocator.dupe(u8, tbl.spec.name);
            errdefer self.allocator.free(ncopy);
            try new_names.append(self.allocator, ncopy);
            try new_map.put(self.allocator, ncopy, @enumFromInt(@as(u32, @intCast(i))));
        }
        // Infallible swap (DslSession owns table name strings in `rel_names`):
        for (self.rel_names.items) |n| self.allocator.free(n);
        self.rel_names.deinit(self.allocator);
        self.rel_by_name.deinit(self.allocator);
        self.rel_names = new_names;
        self.rel_by_name = new_map;
        self.db.deinit();
        self.db = loaded;
    }

    fn cmdLoadDbSnapshot(self: *DslSession, path: []const u8) DslError!void {
        var owned_bytes: ?[]u8 = null;
        defer if (owned_bytes) |b| self.allocator.free(b);
        const bytes: []const u8 = if (self.file_hooks) |hooks| blk: {
            owned_bytes = hooks.readFile(hooks.ctx, self.allocator, path) catch return error.SnapshotIoError;
            break :blk owned_bytes.?;
        } else self.mem_snapshots.get(path) orelse return error.SnapshotIoError;
        try self.installLoadedDb(bytes);
    }

    fn cmdVerifySnapshot(self: *DslSession, path: []const u8, out_buf: *std.ArrayList(u8)) DslError!void {
        var owned_bytes: ?[]u8 = null;
        defer if (owned_bytes) |b| self.allocator.free(b);

        const bytes: []const u8 = if (self.file_hooks) |hooks| blk: {
            owned_bytes = hooks.readFile(hooks.ctx, self.allocator, path) catch return error.SnapshotIoError;
            break :blk owned_bytes.?;
        } else self.mem_snapshots.get(path) orelse return error.SnapshotIoError;

        const hdr = try snap.verifyAnySnapshot(bytes);
        switch (hdr) {
            .egraph_v1 => try out_buf.appendSlice(self.allocator, "ok EGRPH01\n"),
            .slotted_v2 => try out_buf.appendSlice(self.allocator, "ok EGRPH02\n"),
            .unified_v3 => try out_buf.appendSlice(self.allocator, "ok EGRPH03\n"),
            .delta_v4 => try out_buf.appendSlice(self.allocator, "ok EGRPH04\n"),
        }
    }

    fn readSnapBytes(self: *DslSession, path: []const u8, owned_out: *?[]u8) DslError![]const u8 {
        if (self.file_hooks) |hooks| {
            const b = hooks.readFile(hooks.ctx, self.allocator, path) catch return error.SnapshotIoError;
            owned_out.* = b;
            return b;
        }
        return self.mem_snapshots.get(path) orelse return error.SnapshotIoError;
    }

    fn writeSnapBytes(self: *DslSession, path: []const u8, bytes: []u8) DslError!void {
        if (self.file_hooks) |hooks| {
            defer self.allocator.free(bytes);
            hooks.writeFile(hooks.ctx, path, bytes) catch return error.SnapshotIoError;
            return;
        }
        errdefer self.allocator.free(bytes);
        if (self.mem_snapshots.getPtr(path)) |existing| {
            self.allocator.free(existing.*);
            existing.* = bytes;
        } else {
            const pcopy = try self.allocator.dupe(u8, path);
            errdefer self.allocator.free(pcopy);
            try self.mem_snapshots.put(self.allocator, pcopy, bytes);
        }
    }

    fn cmdSaveDbDelta(self: *DslSession, base_path: []const u8, delta_path: []const u8, out_buf: *std.ArrayList(u8)) DslError!void {
        _ = try self.db.rebuild();
        var owned_base: ?[]u8 = null;
        defer if (owned_base) |b| self.allocator.free(b);
        const base_bytes = try self.readSnapBytes(base_path, &owned_base);
        var base_db = try snap.loadDatabaseSnapshot(self.allocator, base_bytes);
        defer base_db.deinit();
        var marker = try snap.captureDeltaBase(self.allocator, &base_db, base_bytes);
        defer marker.deinit(self.allocator);
        const patch = try snap.saveDatabaseDeltaSnapshot(self.allocator, &self.db, &marker, .{ .omit_subsumed_rows = true });
        const patch_len = patch.len;
        try self.writeSnapBytes(delta_path, patch);
        try out_buf.print(self.allocator, "ok EGRPH04 bytes={d}\n", .{patch_len});
    }

    fn cmdApplyDbDelta(self: *DslSession, base_path: []const u8, delta_path: []const u8, out_buf: *std.ArrayList(u8)) DslError!void {
        var owned_base: ?[]u8 = null;
        defer if (owned_base) |b| self.allocator.free(b);
        const base_bytes = try self.readSnapBytes(base_path, &owned_base);
        var owned_delta: ?[]u8 = null;
        defer if (owned_delta) |b| self.allocator.free(b);
        const delta_bytes = try self.readSnapBytes(delta_path, &owned_delta);
        try self.installLoadedDb(base_bytes);
        const st = try snap.applyDatabaseDeltaSnapshot(self.allocator, &self.db, base_bytes, delta_bytes);
        try out_buf.print(self.allocator, "ok apply-delta added={d} deleted={d} subsumed={d} updates={d}\n", .{
            st.rows_added, st.rows_deleted, st.rows_subsumed, st.val_updates,
        });
    }

    fn cmdExplain(self: *DslSession, lhs_expr: SExpr, rhs_expr: SExpr, emit_sexpr: bool, out_buf: *std.ArrayList(u8)) DslError!void {
        if (!self.egraph.clean) _ = try self.egraph.rebuild();
        const a = try self.evalExpr(lhs_expr);
        const b = try self.evalExpr(rhs_expr);
        const ex = self.egraph.explanations orelse return error.ExplanationsDisabled;
        var cert = try proof_cert_mod.buildDagProofCert(DynNode, proof_cert_mod.encodeDynNode, self.allocator, ex, a, b);
        defer cert.deinit(self.allocator);
        const vr = try proof_verifier_mod.verifyCert(&cert, &.{});
        self.telemetry.proofs_verified += 1;
        if (emit_sexpr) {
            var op_names: std.ArrayList([]const u8) = .empty;
            defer op_names.deinit(self.allocator);
            try op_names.ensureTotalCapacity(self.allocator, self.ctors.items.len);
            for (self.ctors.items) |c| op_names.appendAssumeCapacity(c.name);
            const sexpr = try proof_cert_mod.formatProofSExpr(self.allocator, &cert, op_names.items);
            defer self.allocator.free(sexpr);
            try out_buf.appendSlice(self.allocator, sexpr);
        } else {
            try out_buf.print(self.allocator, "ok EGPRF01 terms={d} steps={d} cong={d} rules={d} reused={d}\n", .{
                vr.terms_checked,
                vr.steps_checked,
                vr.cong_steps_checked,
                vr.rule_steps_checked,
                cert.reused_subproofs,
            });
        }
    }

    fn cmdSaveProof(self: *DslSession, lhs_expr: SExpr, rhs_expr: SExpr, path: []const u8) DslError!void {
        if (!self.egraph.clean) _ = try self.egraph.rebuild();
        const a = try self.evalExpr(lhs_expr);
        const b = try self.evalExpr(rhs_expr);
        const ex = self.egraph.explanations orelse return error.ExplanationsDisabled;
        var cert = try proof_cert_mod.buildDagProofCert(DynNode, proof_cert_mod.encodeDynNode, self.allocator, ex, a, b);
        defer cert.deinit(self.allocator);
        _ = try proof_verifier_mod.verifyCert(&cert, &.{});
        const bytes = try proof_cert_mod.saveProofCert(self.allocator, &cert);
        if (self.file_hooks) |hooks| {
            defer self.allocator.free(bytes);
            hooks.writeFile(hooks.ctx, path, bytes) catch return error.SnapshotIoError;
            return;
        }
        errdefer self.allocator.free(bytes);
        if (self.mem_snapshots.getPtr(path)) |existing| {
            self.allocator.free(existing.*);
            existing.* = bytes;
        } else {
            const pcopy = try self.allocator.dupe(u8, path);
            errdefer self.allocator.free(pcopy);
            try self.mem_snapshots.put(self.allocator, pcopy, bytes);
        }
    }

    fn cmdVerifyProof(self: *DslSession, path: []const u8, out_buf: *std.ArrayList(u8)) DslError!void {
        var owned_bytes: ?[]u8 = null;
        defer if (owned_bytes) |b| self.allocator.free(b);
        const bytes: []const u8 = if (self.file_hooks) |hooks| blk: {
            owned_bytes = hooks.readFile(hooks.ctx, self.allocator, path) catch return error.SnapshotIoError;
            break :blk owned_bytes.?;
        } else self.mem_snapshots.get(path) orelse return error.SnapshotIoError;
        const vr = try proof_verifier_mod.verifyProofBytes(self.allocator, bytes, &.{});
        self.telemetry.proofs_verified += 1;
        if (vr.version >= proof_cert_mod.format_version_v2) {
            try out_buf.print(self.allocator, "ok EGPRF02 terms={d} steps={d} cong={d} rules={d} ac={d} alpha={d}\n", .{
                vr.terms_checked,
                vr.steps_checked,
                vr.cong_steps_checked,
                vr.rule_steps_checked,
                vr.ac_steps_checked,
                vr.alpha_steps_checked,
            });
        } else {
            try out_buf.print(self.allocator, "ok EGPRF01 terms={d} steps={d} cong={d} rules={d}\n", .{
                vr.terms_checked,
                vr.steps_checked,
                vr.cong_steps_checked,
                vr.rule_steps_checked,
            });
        }
    }
};
