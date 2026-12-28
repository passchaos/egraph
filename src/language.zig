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

pub fn hashNode(comptime Language: type, node: Language) u64 {
    var hasher = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
    hashValue(Language, node, &hasher);
    return hasher.final();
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
