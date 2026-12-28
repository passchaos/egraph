const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = @import("id.zig").Id;

/// Zero-allocation bounded inline list of child `Id`s, ideal for variable-arity
/// ML macro nodes (e.g., `FlashAttention`, `FusedBlock`, `Concat`) while keeping
/// the `Language` type a plain copyable value type.
pub fn SmallIds(comptime max_arity: usize) type {
    comptime {
        if (max_arity == 0 or max_arity > 255) {
            @compileError("SmallIds max_arity must be in 1..255");
        }
    }
    return struct {
        const Self = @This();

        buf: [max_arity]Id = [_]Id{.invalid} ** max_arity,
        len: u8 = 0,

        pub fn init(ids: []const Id) Self {
            std.debug.assert(ids.len <= max_arity);
            var out: Self = .{};
            out.len = @intCast(ids.len);
            for (ids, 0..) |id, i| {
                out.buf[i] = id;
            }
            return out;
        }

        pub inline fn slice(self: *const Self) []const Id {
            return self.buf[0..self.len];
        }

        pub inline fn sliceMut(self: *Self) []Id {
            return self.buf[0..self.len];
        }

        pub fn eql(a: Self, b: Self) bool {
            if (a.len != b.len) return false;
            return std.mem.eql(Id, a.slice(), b.slice());
        }

        pub fn hashWith(self: Self, hasher: *std.hash.Wyhash) void {
            hasher.update(std.mem.asBytes(&self.len));
            hasher.update(std.mem.sliceAsBytes(self.slice()));
        }

        pub inline fn fastHash(self: Self) u64 {
            var acc: u64 = self.len;
            for (self.slice()) |id| {
                acc = mixU64(acc, id.raw());
            }
            return acc;
        }
    };
}

/// Validates at compile time that `Language` satisfies the e-graph language contract:
/// - `pub fn children(self: *const Language) []const Id`
/// - `pub fn childrenMut(self: *Language) []Id`
/// Optional methods:
/// - `pub fn hash(self: Language) u64` or `pub fn hash(self: Language, hasher: *std.hash.Wyhash) void`
/// - `pub fn eql(a: Language, b: Language) bool`
/// - `pub fn matches(a: Language, b: Language) bool`
/// - `pub fn clone(self: Language, allocator: Allocator) Allocator.Error!Language`
/// - `pub fn deinit(self: *Language, allocator: Allocator) void`
pub fn validateLanguage(comptime Language: type) void {
    comptime {
        if (!@hasDecl(Language, "children")) {
            @compileError(@typeName(Language) ++ " must declare `pub fn children(self: *const Self) []const Id`");
        }
        if (!@hasDecl(Language, "childrenMut")) {
            @compileError(@typeName(Language) ++ " must declare `pub fn childrenMut(self: *Self) []Id`");
        }
        if (@hasDecl(Language, "deinit")) {
            if (!@hasDecl(Language, "clone")) {
                @compileError(@typeName(Language) ++ " declares `deinit` and must also declare `pub fn clone(self: Self, allocator: std.mem.Allocator) std.mem.Allocator.Error!Self`");
            }
            if (!@hasDecl(Language, "matches")) {
                @compileError(@typeName(Language) ++ " declares `deinit` and must also declare `pub fn matches(pattern_node: Self, target_node: Self) bool`");
            }
        }
    }
}

pub inline fn hasCustomDeinit(comptime Language: type) bool {
    return @hasDecl(Language, "deinit");
}

pub inline fn cloneNode(comptime Language: type, node: Language, allocator: Allocator) Allocator.Error!Language {
    if (@hasDecl(Language, "clone")) {
        return node.clone(allocator);
    }
    return node;
}

pub inline fn deinitNode(comptime Language: type, node: *Language, allocator: Allocator) void {
    if (@hasDecl(Language, "deinit")) {
        node.deinit(allocator);
    }
}

pub fn hashValue(comptime T: type, value: T, hasher: *std.hash.Wyhash) void {
    if (@typeInfo(T) == .@"struct" or @typeInfo(T) == .@"union" or @typeInfo(T) == .@"enum") {
        if (@hasDecl(T, "hashWith")) {
            value.hashWith(hasher);
            return;
        }
        if (@hasDecl(T, "hash")) {
            const params = @typeInfo(@TypeOf(T.hash)).@"fn".params;
            if (params.len == 2) {
                T.hash(value, hasher);
                return;
            } else if (params.len == 1) {
                const h: u64 = T.hash(value);
                hasher.update(std.mem.asBytes(&h));
                return;
            }
        }
    }
    switch (@typeInfo(T)) {
        .void, .null, .undefined, .noreturn => {},
        .bool => {
            const b: u8 = @intFromBool(value);
            hasher.update(&.{b});
        },
        .int => {
            hasher.update(std.mem.asBytes(&value));
        },
        .float => |f| {
            const IntT = std.meta.Int(.unsigned, f.bits);
            const bits: IntT = @bitCast(value);
            hasher.update(std.mem.asBytes(&bits));
        },
        .@"enum" => {
            const tag = @intFromEnum(value);
            hasher.update(std.mem.asBytes(&tag));
        },
        .array => |arr| {
            for (value) |elem| {
                hashValue(arr.child, elem, hasher);
            }
        },
        .vector => |vec| {
            const arr: [vec.len]vec.child = value;
            for (arr) |elem| {
                hashValue(vec.child, elem, hasher);
            }
        },
        .optional => |opt| {
            if (value) |v| {
                hasher.update(&.{1});
                hashValue(opt.child, v, hasher);
            } else {
                hasher.update(&.{0});
            }
        },
        .pointer => |ptr| switch (ptr.size) {
            .slice => {
                const slice_len: usize = value.len;
                hasher.update(std.mem.asBytes(&slice_len));
                for (value) |elem| {
                    hashValue(ptr.child, elem, hasher);
                }
            },
            .one => {
                const addr: usize = @intFromPtr(value);
                hasher.update(std.mem.asBytes(&addr));
            },
            else => @compileError("Unsupported pointer type in structural hash: " ++ @typeName(T)),
        },
        .@"struct" => |st| {
            inline for (st.fields) |field| {
                hashValue(field.type, @field(value, field.name), hasher);
            }
        },
        .@"union" => |un| {
            if (un.tag_type == null) {
                @compileError("Untagged union requires custom `hash` method: " ++ @typeName(T));
            }
            const tag = std.meta.activeTag(value);
            hashValue(@TypeOf(tag), tag, hasher);
            switch (value) {
                inline else => |payload| {
                    hashValue(@TypeOf(payload), payload, hasher);
                },
            }
        },
        else => @compileError("Unsupported type in structural hash: " ++ @typeName(T)),
    }
}

pub fn eqlValue(comptime T: type, a: T, b: T) bool {
    if (@typeInfo(T) == .@"struct" or @typeInfo(T) == .@"union" or @typeInfo(T) == .@"enum") {
        if (@hasDecl(T, "eql")) {
            return T.eql(a, b);
        }
    }
    return switch (@typeInfo(T)) {
        .void, .null => true,
        .bool, .int, .@"enum" => a == b,
        .float => |f| blk: {
            const IntT = std.meta.Int(.unsigned, f.bits);
            break :blk @as(IntT, @bitCast(a)) == @as(IntT, @bitCast(b));
        },
        .array => |arr| blk: {
            for (a, b) |ea, eb| {
                if (!eqlValue(arr.child, ea, eb)) break :blk false;
            }
            break :blk true;
        },
        .vector => |vec| blk: {
            const aa: [vec.len]vec.child = a;
            const bb: [vec.len]vec.child = b;
            for (aa, bb) |ea, eb| {
                if (!eqlValue(vec.child, ea, eb)) break :blk false;
            }
            break :blk true;
        },
        .optional => |opt| blk: {
            if (a == null and b == null) break :blk true;
            if (a == null or b == null) break :blk false;
            break :blk eqlValue(opt.child, a.?, b.?);
        },
        .pointer => |ptr| switch (ptr.size) {
            .slice => blk: {
                if (a.len != b.len) break :blk false;
                for (a, b) |ea, eb| {
                    if (!eqlValue(ptr.child, ea, eb)) break :blk false;
                }
                break :blk true;
            },
            .one => a == b,
            else => @compileError("Unsupported pointer type in structural eql: " ++ @typeName(T)),
        },
        .@"struct" => |st| blk: {
            inline for (st.fields) |field| {
                if (!eqlValue(field.type, @field(a, field.name), @field(b, field.name))) {
                    break :blk false;
                }
            }
            break :blk true;
        },
        .@"union" => |un| blk: {
            if (un.tag_type == null) {
                @compileError("Untagged union requires custom `eql` method: " ++ @typeName(T));
            }
            const tag_a = std.meta.activeTag(a);
            const tag_b = std.meta.activeTag(b);
            if (tag_a != tag_b) break :blk false;
            switch (a) {
                inline else => |payload_a, tag| {
                    const payload_b = @field(b, @tagName(tag));
                    break :blk eqlValue(@TypeOf(payload_a), payload_a, payload_b);
                },
            }
        },
        else => @compileError("Unsupported type in structural eql: " ++ @typeName(T)),
    };
}

const FX_K: u64 = 0x517cc1b727220a95;

inline fn mixU64(acc: u64, v: u64) u64 {
    return (std.math.rotl(u64, acc, 5) ^ v) *% FX_K;
}

inline fn finalizeHash(h: u64) u64 {
    return h ^ (h >> 32);
}

fn fastHashValue(comptime T: type, value: T, acc: *u64) void {
    if (@typeInfo(T) == .@"struct" or @typeInfo(T) == .@"union" or @typeInfo(T) == .@"enum") {
        if (@hasDecl(T, "fastHash")) {
            acc.* = mixU64(acc.*, T.fastHash(value));
            return;
        }
        if (@hasDecl(T, "hashWith")) {
            var hasher = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
            value.hashWith(&hasher);
            acc.* = mixU64(acc.*, hasher.final());
            return;
        }
        if (@hasDecl(T, "hash")) {
            const params = @typeInfo(@TypeOf(T.hash)).@"fn".params;
            if (params.len == 2) {
                var hasher = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
                T.hash(value, &hasher);
                acc.* = mixU64(acc.*, hasher.final());
                return;
            } else if (params.len == 1) {
                acc.* = mixU64(acc.*, T.hash(value));
                return;
            }
        }
    }
    switch (@typeInfo(T)) {
        .void, .null, .undefined, .noreturn => {},
        .bool => acc.* = mixU64(acc.*, @intFromBool(value)),
        .int => |info| {
            if (info.bits <= 64) {
                const U = std.meta.Int(.unsigned, info.bits);
                const bits: U = @bitCast(value);
                acc.* = mixU64(acc.*, @as(u64, bits));
            } else {
                const bytes = std.mem.asBytes(&value);
                acc.* = mixU64(acc.*, std.hash.Wyhash.hash(0x9e3779b97f4a7c15, bytes));
            }
        },
        .float => |f| {
            const IntT = std.meta.Int(.unsigned, f.bits);
            const bits: IntT = @bitCast(value);
            if (f.bits <= 64) {
                acc.* = mixU64(acc.*, @as(u64, bits));
            } else {
                acc.* = mixU64(acc.*, std.hash.Wyhash.hash(0x9e3779b97f4a7c15, std.mem.asBytes(&bits)));
            }
        },
        .@"enum" => |e| {
            const tag = @intFromEnum(value);
            if (@typeInfo(e.tag_type).int.bits <= 64) {
                const U = std.meta.Int(.unsigned, @typeInfo(e.tag_type).int.bits);
                const bits: U = @bitCast(tag);
                acc.* = mixU64(acc.*, @as(u64, bits));
            } else {
                acc.* = mixU64(acc.*, std.hash.Wyhash.hash(0x9e3779b97f4a7c15, std.mem.asBytes(&tag)));
            }
        },
        .array => |arr| {
            if (arr.child == Id and arr.len == 2) {
                const packed_ids: u64 = (@as(u64, value[0].raw()) << 32) | @as(u64, value[1].raw());
                acc.* = mixU64(acc.*, packed_ids);
            } else if (arr.child == Id and arr.len == 1) {
                acc.* = mixU64(acc.*, value[0].raw());
            } else {
                for (value) |elem| {
                    fastHashValue(arr.child, elem, acc);
                }
            }
        },
        .vector => |vec| {
            const arr: [vec.len]vec.child = value;
            for (arr) |elem| {
                fastHashValue(vec.child, elem, acc);
            }
        },
        .optional => |opt| {
            if (value) |v| {
                acc.* = mixU64(acc.*, 1);
                fastHashValue(opt.child, v, acc);
            } else {
                acc.* = mixU64(acc.*, 0);
            }
        },
        .pointer => |ptr| switch (ptr.size) {
            .slice => {
                acc.* = mixU64(acc.*, value.len);
                for (value) |elem| {
                    fastHashValue(ptr.child, elem, acc);
                }
            },
            .one => acc.* = mixU64(acc.*, @intFromPtr(value)),
            else => @compileError("Unsupported pointer type in structural hash: " ++ @typeName(T)),
        },
        .@"struct" => |st| {
            inline for (st.fields) |field| {
                fastHashValue(field.type, @field(value, field.name), acc);
            }
        },
        .@"union" => |un| {
            if (un.tag_type == null) {
                @compileError("Untagged union requires custom `hash` method: " ++ @typeName(T));
            }
            const tag = std.meta.activeTag(value);
            fastHashValue(@TypeOf(tag), tag, acc);
            switch (value) {
                inline else => |payload| {
                    fastHashValue(@TypeOf(payload), payload, acc);
                },
            }
        },
        else => @compileError("Unsupported type in structural hash: " ++ @typeName(T)),
    }
}

pub inline fn hashNode(comptime Language: type, node: Language) u64 {
    var acc: u64 = 0x9e3779b97f4a7c15;
    fastHashValue(Language, node, &acc);
    return finalizeHash(acc);
}

/// Optional compile-time upper bound on `opTag(Language, node)` when the
/// language has a small, dense enum discriminant (`<= 256` variants).
/// When non-null, the E-Graph stores its inverted operator index in a flat
/// array indexed directly by `opTag` with zero hashing.
pub fn opTagCount(comptime Language: type) ?usize {
    @setEvalBranchQuota(10_000);
    if (@hasDecl(Language, "opTag")) {
        if (@hasDecl(Language, "op_tag_count")) {
            return Language.op_tag_count;
        }
        return null;
    }
    if (@hasDecl(Language, "matches")) {
        return 1;
    }
    switch (@typeInfo(Language)) {
        .@"union" => |un| {
            if (un.tag_type) |TagT| {
                return enumDenseCount(TagT);
            }
            return 1;
        },
        .@"struct" => |st| {
            if (comptime findOpEnumField(st.fields)) |idx| {
                return enumDenseCount(st.fields[idx].type);
            }
            return 1;
        },
        else => return 1,
    }
}

fn enumDenseCount(comptime EnumT: type) ?usize {
    const info = @typeInfo(EnumT);
    if (info != .@"enum") return null;
    const e = info.@"enum";
    if (!e.is_exhaustive or e.fields.len == 0 or e.fields.len > 256) return null;
    inline for (e.fields, 0..) |f, i| {
        if (f.value != i) return null;
    }
    return e.fields.len;
}

fn findOpEnumField(comptime fields: []const std.builtin.Type.StructField) ?usize {
    inline for (fields, 0..) |f, i| {
        if (std.mem.eql(u8, f.name, "op") and @typeInfo(f.type) == .@"enum") {
            return i;
        }
    }
    inline for (fields, 0..) |f, i| {
        if (@typeInfo(f.type) == .@"enum") {
            return i;
        }
    }
    return null;
}

/// Extracts a sound operator discriminant tag for inverted e-class indexing.
/// Invariant: `matchesNode(a, b) == true` ALWAYS implies `opTag(a) == opTag(b)`.
pub inline fn opTag(comptime Language: type, node: *const Language) u32 {
    if (@hasDecl(Language, "opTag")) {
        return Language.opTag(node);
    }
    if (@hasDecl(Language, "matches")) {
        return 0;
    }
    switch (@typeInfo(Language)) {
        .@"union" => |un| {
            if (un.tag_type != null) {
                return @intCast(@intFromEnum(std.meta.activeTag(node.*)));
            }
            return 0;
        },
        .@"struct" => |st| {
            if (comptime findOpEnumField(st.fields)) |idx| {
                const field_name = st.fields[idx].name;
                return @intCast(@intFromEnum(@field(node.*, field_name)));
            }
            return 0;
        },
        else => return 0,
    }
}

pub fn eqlNode(comptime Language: type, a: Language, b: Language) bool {
    return eqlValue(Language, a, b);
}

/// Checks whether two e-nodes represent the same operator and non-child payload,
/// ignoring child `Id` values. Used by `Pattern` e-matching.
pub fn matchesNode(comptime Language: type, pattern_node: Language, target_node: Language) bool {
    if (@hasDecl(Language, "matches")) {
        return Language.matches(pattern_node, target_node);
    }
    const p_children = pattern_node.children();
    const t_children = target_node.children();
    if (p_children.len != t_children.len) return false;
    var tmp = pattern_node;
    @memcpy(tmp.childrenMut(), t_children);
    return eqlNode(Language, tmp, target_node);
}

/// HashMap context for `std.HashMapUnmanaged(Language, V, LanguageContext(Language), ...)`.
pub fn LanguageContext(comptime Language: type) type {
    return struct {
        pub fn hash(_: @This(), key: Language) u64 {
            return hashNode(Language, key);
        }

        pub fn eql(_: @This(), a: Language, b: Language) bool {
            return eqlNode(Language, a, b);
        }
    };
}

/// ArrayHashMap context for `std.ArrayHashMapUnmanaged(Language, V, LanguageArrayContext(Language), ...)`.
pub fn LanguageArrayContext(comptime Language: type) type {
    return struct {
        pub fn hash(_: @This(), key: Language) u32 {
            return @truncate(hashNode(Language, key));
        }

        pub fn eql(_: @This(), a: Language, b: Language, _: usize) bool {
            return eqlNode(Language, a, b);
        }
    };
}

/// Flat topological expression tree (`nodes[len - 1]` is the root).
/// Every child `Id` inside `nodes[i]` refers to an index `< i`.
pub fn RecExpr(comptime Language: type) type {
    validateLanguage(Language);
    return struct {
        const Self = @This();

        nodes: std.ArrayList(Language) = .empty,

        pub fn deinit(self: *Self, allocator: Allocator) void {
            if (comptime hasCustomDeinit(Language)) {
                for (self.nodes.items) |*n| {
                    deinitNode(Language, n, allocator);
                }
            }
            self.nodes.deinit(allocator);
            self.* = .{};
        }

        pub fn clone(self: *const Self, allocator: Allocator) Allocator.Error!Self {
            var out: Self = .{};
            errdefer out.deinit(allocator);
            try out.nodes.ensureTotalCapacity(allocator, self.nodes.items.len);
            for (self.nodes.items) |n| {
                const copy = try cloneNode(Language, n, allocator);
                out.nodes.appendAssumeCapacity(copy);
            }
            return out;
        }

        pub fn add(self: *Self, allocator: Allocator, node: Language) Allocator.Error!Id {
            const id = Id.fromIndex(self.nodes.items.len);
            const copy = try cloneNode(Language, node, allocator);
            errdefer {
                var tmp = copy;
                deinitNode(Language, &tmp, allocator);
            }
            try self.nodes.append(allocator, copy);
            return id;
        }

        pub inline fn len(self: *const Self) usize {
            return self.nodes.items.len;
        }

        pub inline fn slice(self: *const Self) []const Language {
            return self.nodes.items;
        }

        pub inline fn rootId(self: *const Self) Id {
            std.debug.assert(self.nodes.items.len > 0);
            return Id.fromIndex(self.nodes.items.len - 1);
        }

        pub inline fn rootNode(self: *const Self) *const Language {
            std.debug.assert(self.nodes.items.len > 0);
            return &self.nodes.items[self.nodes.items.len - 1];
        }
    };
}

/// Deduplicated, topologically sorted computation DAG supporting single-root
/// and multi-root graphs. Shared subexpressions appear exactly once in `nodes`,
/// with `eclass_ids[i]` recording the canonical e-class from which `nodes[i]`
/// was extracted, and `roots` listing the indices of the requested output roots.
pub fn DagExpr(comptime Language: type) type {
    validateLanguage(Language);
    return struct {
        const Self = @This();

        nodes: std.ArrayList(Language) = .empty,
        eclass_ids: std.ArrayList(Id) = .empty,
        roots: std.ArrayList(Id) = .empty,

        pub fn deinit(self: *Self, allocator: Allocator) void {
            if (comptime hasCustomDeinit(Language)) {
                for (self.nodes.items) |*n| {
                    deinitNode(Language, n, allocator);
                }
            }
            self.nodes.deinit(allocator);
            self.eclass_ids.deinit(allocator);
            self.roots.deinit(allocator);
            self.* = .{};
        }

        pub inline fn len(self: *const Self) usize {
            return self.nodes.items.len;
        }

        pub inline fn slice(self: *const Self) []const Language {
            return self.nodes.items;
        }

        pub inline fn rootSlice(self: *const Self) []const Id {
            return self.roots.items;
        }

        pub inline fn rootId(self: *const Self) Id {
            std.debug.assert(self.roots.items.len > 0);
            return self.roots.items[0];
        }

        pub inline fn rootNode(self: *const Self) *const Language {
            return &self.nodes.items[self.rootId().index()];
        }
    };
}
