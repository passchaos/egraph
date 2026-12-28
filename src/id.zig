const std = @import("std");
const Allocator = std.mem.Allocator;

/// Compact 32-bit handle identifying an e-class in an `EGraph` or a node in a
/// `RecExpr`, `DagExpr`, or `Pattern`.
pub const Id = enum(u32) {
    _,

    pub const invalid: Id = @enumFromInt(std.math.maxInt(u32));

    pub inline fn fromRaw(value: u32) Id {
        return @enumFromInt(value);
    }

    pub inline fn raw(self: Id) u32 {
        return @intFromEnum(self);
    }

    pub inline fn fromIndex(idx: usize) Id {
        std.debug.assert(idx < std.math.maxInt(u32));
        return @enumFromInt(@as(u32, @intCast(idx)));
    }

    pub inline fn index(self: Id) usize {
        return @intCast(@intFromEnum(self));
    }

    pub inline fn isValid(self: Id) bool {
        return self != invalid;
    }

    pub inline fn order(a: Id, b: Id) std.math.Order {
        return std.math.order(a.raw(), b.raw());
    }

    pub fn lessThan(_: void, a: Id, b: Id) bool {
        return a.raw() < b.raw();
    }
};

/// Disjoint-set (Union-Find) data structure with path compression and
/// deterministic canonical root selection (always the smaller `Id`).
pub const UnionFind = struct {
    parents: std.ArrayList(Id) = .empty,

    pub fn deinit(self: *UnionFind, allocator: Allocator) void {
        self.parents.deinit(allocator);
        self.* = .{};
    }

    pub fn clone(self: *const UnionFind, allocator: Allocator) Allocator.Error!UnionFind {
        var cloned: UnionFind = .{};
        try cloned.parents.appendSlice(allocator, self.parents.items);
        return cloned;
    }

    pub inline fn len(self: *const UnionFind) usize {
        return self.parents.items.len;
    }

    pub inline fn isEmpty(self: *const UnionFind) bool {
        return self.parents.items.len == 0;
    }

    /// Allocates a new singleton equivalence class and returns its canonical `Id`.
    pub fn makeSet(self: *UnionFind, allocator: Allocator) Allocator.Error!Id {
        const id = Id.fromIndex(self.parents.items.len);
        try self.parents.append(allocator, id);
        return id;
    }

    /// Rolls back the most recent `makeSet` call (used for OOM rollback).
    pub fn popLast(self: *UnionFind) void {
        _ = self.parents.pop();
    }

    /// Returns the canonical representative of `id` without mutating internal links.
    pub fn find(self: *const UnionFind, id: Id) Id {
        var cur = id;
        while (true) {
            const p = self.parents.items[cur.index()];
            if (p == cur) return cur;
            cur = p;
        }
    }

    /// Returns the canonical representative of `id` with full iterative path compression.
    pub fn findMut(self: *UnionFind, id: Id) Id {
        var root = id;
        while (true) {
            const p = self.parents.items[root.index()];
            if (p == root) break;
            root = p;
        }
        var cur = id;
        while (cur != root) {
            const next = self.parents.items[cur.index()];
            self.parents.items[cur.index()] = root;
            cur = next;
        }
        return root;
    }

    /// Returns true if `id` is currently a canonical root.
    pub inline fn isCanonical(self: *const UnionFind, id: Id) bool {
        return self.parents.items[id.index()] == id;
    }

    /// Unions two canonical roots, deterministically picking the smaller `Id` as
    /// the surviving canonical representative.
    pub fn unionRoots(self: *UnionFind, root_a: Id, root_b: Id) Id {
        std.debug.assert(self.isCanonical(root_a));
        std.debug.assert(self.isCanonical(root_b));
        if (root_a == root_b) return root_a;
        const winner: Id = if (root_a.raw() < root_b.raw()) root_a else root_b;
        const loser: Id = if (root_a.raw() < root_b.raw()) root_b else root_a;
        self.parents.items[loser.index()] = winner;
        return winner;
    }

    /// Points `loser_root` directly to `winner_root`. Both must currently be roots.
    pub fn unionTo(self: *UnionFind, loser_root: Id, winner_root: Id) void {
        std.debug.assert(self.isCanonical(loser_root));
        std.debug.assert(self.isCanonical(winner_root));
        std.debug.assert(loser_root != winner_root);
        self.parents.items[loser_root.index()] = winner_root;
    }
};
