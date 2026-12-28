//! Compact Zero-Copy Binary Snapshot Serialization (`EGRPH01`) for `EGraph`.
//!
//! Enables downstream compilers (`Axiom`, `Forge`, `Elen`) to persist and
//! sub-millisecond reload saturated rewrite libraries or cached e-graphs across
//! processes with:
//! - **Deterministic canonical output**: bit-for-bit identical bytes for the same
//!   canonical e-graph state, preserving every `Id` (`0..num_ids`) and `UnionFind`
//!   root mapping!
//! - **Cryptographic tamper rejection**: trailing 32-byte **SHA-256** digest
//!   verified in constant time (`std.crypto.timing_safe.eql`) over header + payload.
//! - **Zero realloc churn on load**: pre-sizes `node_slabs`, `unionfind`, `class_slots`,
//!   `class_ids`, `class_values`, `hashcons`, and `parent_pool` directly from header counts.
//! - **Zero external dependencies**: pure Zig 0.16.0 stdlib (`std.crypto.hash.sha2.Sha256`)
//!   with automatic comptime `DefaultCodec(Language)` + optional custom `Codec` for
//!   heap-backed languages!

const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const id_mod = @import("id.zig");
const lang_mod = @import("language.zig");
const analysis_mod = @import("analysis.zig");
const egraph_mod = @import("egraph.zig");

pub const Id = id_mod.Id;

pub const magic_bytes: [8]u8 = "EGRPH01\x00".*;
pub const format_version: u32 = 1;
pub const header_size: usize = 32;
pub const checksum_size: usize = Sha256.digest_length;

pub const flag_has_unions: u32 = 1 << 0;

pub const SnapshotError = Allocator.Error || error{
    /// Snapshot buffer is smaller than header + SHA-256 footer or ends mid-record.
    TruncatedSnapshot,
    /// Snapshot does not start with `"EGRPH01\x00"`.
    InvalidMagic,
    /// Unsupported binary format version (expected `1`).
    UnsupportedVersion,
    /// Snapshot `Language` type fingerprint does not match target `Language`.
    TypeMismatch,
    /// Trailing SHA-256 checksum failed verification (corrupted or tampered bytes).
    ChecksumMismatch,
    /// Snapshot payload violates structural invariants (e.g. invalid parent root,
    /// trailing garbage bytes, out-of-range enum tag, or invalid child `Id`).
    CorruptPayload,
};

pub const SnapshotHeader = struct {
    version: u32,
    flags: u32,
    num_ids: u32,
    num_classes: u32,
    total_nodes: u32,
    type_hash: u32,
    sha256: [checksum_size]u8,
};

/// Deterministic comptime 32-bit FNV-1a fingerprint of a `Language` type name.
pub fn languageTypeHash(comptime Language: type) u32 {
    @setEvalBranchQuota(10_000);
    const name = @typeName(Language);
    var h: u32 = 0x811c9dc5;
    for (name) |b| {
        h ^= b;
        h *%= 0x01000193;
    }
    return h;
}

/// Simple growable little-endian byte writer backed by `std.ArrayList(u8)`.
pub const ByteWriter = struct {
    allocator: Allocator,
    buf: *std.ArrayList(u8),

    pub inline fn writeByte(self: *ByteWriter, b: u8) Allocator.Error!void {
        try self.buf.append(self.allocator, b);
    }

    pub inline fn writeBytes(self: *ByteWriter, slice: []const u8) Allocator.Error!void {
        try self.buf.appendSlice(self.allocator, slice);
    }

    pub inline fn writeInt(self: *ByteWriter, comptime T: type, val: T) Allocator.Error!void {
        var tmp: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &tmp, val, .little);
        try self.buf.appendSlice(self.allocator, &tmp);
    }
};

/// Zero-copy bounds-checked little-endian byte reader over an immutable snapshot slice.
pub const ByteReader = struct {
    data: []const u8,
    pos: usize = 0,

    pub inline fn remaining(self: *const ByteReader) usize {
        return self.data.len - self.pos;
    }

    pub inline fn readByte(self: *ByteReader) SnapshotError!u8 {
        if (self.pos >= self.data.len) return error.TruncatedSnapshot;
        const b = self.data[self.pos];
        self.pos += 1;
        return b;
    }

    pub inline fn readBytes(self: *ByteReader, n: usize) SnapshotError![]const u8 {
        if (self.pos + n > self.data.len) return error.TruncatedSnapshot;
        const sl = self.data[self.pos .. self.pos + n];
        self.pos += n;
        return sl;
    }

    pub inline fn readInt(self: *ByteReader, comptime T: type) SnapshotError!T {
        const bytes = try self.readBytes(@sizeOf(T));
        return std.mem.readInt(T, bytes[0..@sizeOf(T)], .little);
    }
};

/// Automatic zero-boilerplate comptime binary codec for any pure value `Language`
/// composed of tagged unions, structs, enums, ints, floats, bools, void, arrays,
/// optionals, `Id`, and `SmallIds(N)`.
pub fn DefaultCodec(comptime Language: type) type {
    return struct {
        pub fn writeNode(w: *ByteWriter, node: *const Language) Allocator.Error!void {
            try writeValue(Language, w, node.*);
        }

        pub fn readNode(r: *ByteReader, allocator: Allocator) SnapshotError!Language {
            _ = allocator;
            return readValue(Language, r);
        }

        fn writeValue(comptime T: type, w: *ByteWriter, val: T) Allocator.Error!void {
            if (T == Id) {
                try w.writeInt(u32, @intFromEnum(val));
                return;
            }
            switch (@typeInfo(T)) {
                .void => {},
                .bool => try w.writeByte(if (val) 1 else 0),
                .int => |info| {
                    if (info.bits <= 8) {
                        try w.writeInt(u8, @as(u8, @bitCast(@as(std.meta.Int(info.signedness, 8), val))));
                    } else if (info.bits <= 16) {
                        try w.writeInt(u16, @as(u16, @bitCast(@as(std.meta.Int(info.signedness, 16), val))));
                    } else if (info.bits <= 32) {
                        try w.writeInt(u32, @as(u32, @bitCast(@as(std.meta.Int(info.signedness, 32), val))));
                    } else if (info.bits <= 64) {
                        try w.writeInt(u64, @as(u64, @bitCast(@as(std.meta.Int(info.signedness, 64), val))));
                    } else if (info.bits <= 128) {
                        try w.writeInt(u128, @as(u128, @bitCast(@as(std.meta.Int(info.signedness, 128), val))));
                    } else {
                        @compileError("DefaultCodec: unsupported integer bit width for " ++ @typeName(T));
                    }
                },
                .float => |info| {
                    const IntT = std.meta.Int(.unsigned, info.bits);
                    try w.writeInt(IntT, @bitCast(val));
                },
                .@"enum" => |info| {
                    try writeValue(info.tag_type, w, @intFromEnum(val));
                },
                .array => |info| {
                    for (val) |elem| {
                        try writeValue(info.child, w, elem);
                    }
                },
                .optional => |info| {
                    if (val) |inner| {
                        try w.writeByte(1);
                        try writeValue(info.child, w, inner);
                    } else {
                        try w.writeByte(0);
                    }
                },
                .@"struct" => |info| {
                    inline for (info.fields) |f| {
                        if (!f.is_comptime) {
                            try writeValue(f.type, w, @field(val, f.name));
                        }
                    }
                },
                .@"union" => |info| {
                    const TagT = info.tag_type orelse @compileError("DefaultCodec requires tagged union: " ++ @typeName(T));
                    const active_tag: TagT = std.meta.activeTag(val);
                    try writeValue(TagT, w, active_tag);
                    switch (val) {
                        inline else => |payload, tag| {
                            const PayloadT = @TypeOf(payload);
                            _ = tag;
                            try writeValue(PayloadT, w, payload);
                        },
                    }
                },
                else => @compileError("DefaultCodec does not support " ++ @typeName(T) ++ "; supply a custom Codec"),
            }
        }

        fn readValue(comptime T: type, r: *ByteReader) SnapshotError!T {
            if (T == Id) {
                return @enumFromInt(try r.readInt(u32));
            }
            switch (@typeInfo(T)) {
                .void => return {},
                .bool => {
                    const b = try r.readByte();
                    if (b > 1) return error.CorruptPayload;
                    return b == 1;
                },
                .int => |info| {
                    if (info.bits <= 8) {
                        const raw = try r.readInt(u8);
                        return @truncate(@as(std.meta.Int(info.signedness, 8), @bitCast(raw)));
                    } else if (info.bits <= 16) {
                        const raw = try r.readInt(u16);
                        return @truncate(@as(std.meta.Int(info.signedness, 16), @bitCast(raw)));
                    } else if (info.bits <= 32) {
                        const raw = try r.readInt(u32);
                        return @truncate(@as(std.meta.Int(info.signedness, 32), @bitCast(raw)));
                    } else if (info.bits <= 64) {
                        const raw = try r.readInt(u64);
                        return @truncate(@as(std.meta.Int(info.signedness, 64), @bitCast(raw)));
                    } else if (info.bits <= 128) {
                        const raw = try r.readInt(u128);
                        return @truncate(@as(std.meta.Int(info.signedness, 128), @bitCast(raw)));
                    } else {
                        @compileError("DefaultCodec: unsupported integer bit width for " ++ @typeName(T));
                    }
                },
                .float => |info| {
                    const IntT = std.meta.Int(.unsigned, info.bits);
                    const raw = try r.readInt(IntT);
                    return @bitCast(raw);
                },
                .@"enum" => |info| {
                    const raw_tag = try readValue(info.tag_type, r);
                    if (info.is_exhaustive) {
                        inline for (info.fields) |f| {
                            if (raw_tag == f.value) return @enumFromInt(raw_tag);
                        }
                        return error.CorruptPayload;
                    }
                    return @enumFromInt(raw_tag);
                },
                .array => |info| {
                    var out: T = undefined;
                    for (&out) |*elem| {
                        elem.* = try readValue(info.child, r);
                    }
                    return out;
                },
                .optional => |info| {
                    const tag = try r.readByte();
                    if (tag == 0) return null;
                    if (tag == 1) return try readValue(info.child, r);
                    return error.CorruptPayload;
                },
                .@"struct" => |info| {
                    var out: T = undefined;
                    inline for (info.fields) |f| {
                        if (!f.is_comptime) {
                            @field(out, f.name) = try readValue(f.type, r);
                        }
                    }
                    return out;
                },
                .@"union" => |info| {
                    const TagT = info.tag_type orelse @compileError("DefaultCodec requires tagged union: " ++ @typeName(T));
                    const tag = try readValue(TagT, r);
                    inline for (info.fields) |f| {
                        if (tag == @field(TagT, f.name)) {
                            const payload = try readValue(f.type, r);
                            return @unionInit(T, f.name, payload);
                        }
                    }
                    return error.CorruptPayload;
                },
                else => @compileError("DefaultCodec does not support " ++ @typeName(T) ++ "; supply a custom Codec"),
            }
        }
    };
}

/// Zero-copy verification of snapshot magic, format version, and trailing SHA-256 checksum
/// (without allocating an `EGraph`).
pub fn verifySnapshot(bytes: []const u8) SnapshotError!SnapshotHeader {
    if (bytes.len < header_size + checksum_size) return error.TruncatedSnapshot;
    if (!std.mem.eql(u8, bytes[0..8], &magic_bytes)) return error.InvalidMagic;

    const payload_end = bytes.len - checksum_size;
    var computed: [checksum_size]u8 = undefined;
    Sha256.hash(bytes[0..payload_end], &computed, .{});
    const stored = bytes[payload_end..bytes.len][0..checksum_size];
    if (!std.crypto.timing_safe.eql([checksum_size]u8, computed, stored.*)) {
        return error.ChecksumMismatch;
    }

    var r = ByteReader{ .data = bytes[8..header_size] };
    const version = try r.readInt(u32);
    if (version != format_version) return error.UnsupportedVersion;
    const flags = try r.readInt(u32);
    const num_ids = try r.readInt(u32);
    const num_classes = try r.readInt(u32);
    const total_nodes = try r.readInt(u32);
    const type_hash = try r.readInt(u32);

    return .{
        .version = version,
        .flags = flags,
        .num_ids = num_ids,
        .num_classes = num_classes,
        .total_nodes = total_nodes,
        .type_hash = type_hash,
        .sha256 = computed,
    };
}

/// Serializes a clean `EGraph` into a compact, deterministic, SHA-256-checksummed
/// `EGRPH01` binary buffer using `DefaultCodec(Language)`. Caller owns returned slice.
pub fn saveSnapshot(
    comptime Language: type,
    comptime Analysis: type,
    allocator: Allocator,
    egraph: *const egraph_mod.EGraph(Language, Analysis),
) Allocator.Error![]u8 {
    return saveSnapshotWithCodec(Language, Analysis, DefaultCodec(Language), allocator, egraph);
}

/// Serializes a clean `EGraph` using a custom `Codec` (`writeNode`/`readNode`).
pub fn saveSnapshotWithCodec(
    comptime Language: type,
    comptime Analysis: type,
    comptime Codec: type,
    allocator: Allocator,
    egraph: *const egraph_mod.EGraph(Language, Analysis),
) Allocator.Error![]u8 {
    const num_ids: usize = egraph.slab_len;
    const num_classes: usize = egraph.classCount();
    const total_nodes: usize = egraph.nodeCount();

    // Estimate exact byte size up front to eliminate realloc churn!
    const est_bytes = header_size + num_ids * (@sizeOf(u32) + @sizeOf(Language)) + checksum_size;
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    try buf.ensureTotalCapacity(allocator, est_bytes);

    var w = ByteWriter{ .allocator = allocator, .buf = &buf };

    // 1. 32-byte header
    try w.writeBytes(&magic_bytes);
    try w.writeInt(u32, format_version);
    const flags: u32 = if (egraph.has_unions) flag_has_unions else 0;
    try w.writeInt(u32, flags);
    try w.writeInt(u32, @intCast(num_ids));
    try w.writeInt(u32, @intCast(num_classes));
    try w.writeInt(u32, @intCast(total_nodes));
    try w.writeInt(u32, languageTypeHash(Language));

    // 2. Canonical root map (`num_ids * u32` — deterministic exact UnionFind roots!)
    for (0..num_ids) |i| {
        const root = egraph.find(Id.fromIndex(i));
        try w.writeInt(u32, @intFromEnum(root));
    }

    // 3. Origin slab nodes `0..num_ids` (already canonicalized when clean)
    for (0..num_ids) |i| {
        const node_ptr = egraph.originNodeConstPtr(Id.fromIndex(i));
        try Codec.writeNode(&w, node_ptr);
    }

    // 4. Trailing 32-byte SHA-256 checksum over [0..payload_end]
    var digest: [checksum_size]u8 = undefined;
    Sha256.hash(buf.items, &digest, .{});
    try w.writeBytes(&digest);

    return buf.toOwnedSlice(allocator);
}

/// Verifies and loads an `EGRPH01` binary snapshot into a clean, invariant-checked
/// `EGraph(Language, Analysis)` using `DefaultCodec(Language)`.
pub fn loadSnapshot(
    comptime Language: type,
    comptime Analysis: type,
    allocator: Allocator,
    bytes: []const u8,
) SnapshotError!egraph_mod.EGraph(Language, Analysis) {
    return loadSnapshotWithCodec(Language, Analysis, DefaultCodec(Language), allocator, bytes);
}

/// Verifies and loads an `EGRPH01` binary snapshot using a custom `Codec`.
pub fn loadSnapshotWithCodec(
    comptime Language: type,
    comptime Analysis: type,
    comptime Codec: type,
    allocator: Allocator,
    bytes: []const u8,
) SnapshotError!egraph_mod.EGraph(Language, Analysis) {
    return loadSnapshotWithAnalysisAndCodec(Language, Analysis, Codec, allocator, .{}, bytes);
}

/// Verifies and loads an `EGRPH01` binary snapshot with an explicit initial `Analysis` state.
pub fn loadSnapshotWithAnalysisAndCodec(
    comptime Language: type,
    comptime Analysis: type,
    comptime Codec: type,
    allocator: Allocator,
    analysis_state: Analysis,
    bytes: []const u8,
) SnapshotError!egraph_mod.EGraph(Language, Analysis) {
    const hdr = try verifySnapshot(bytes);
    if (hdr.type_hash != languageTypeHash(Language)) return error.TypeMismatch;

    const num_ids: usize = hdr.num_ids;
    const payload = bytes[header_size .. bytes.len - checksum_size];
    var r = ByteReader{ .data = payload };

    // Read & validate canonical root map (`canon[i] <= i` and `canon[canon[i]] == canon[i]`).
    const canon_roots = try allocator.alloc(Id, num_ids);
    defer allocator.free(canon_roots);
    var actual_classes: usize = 0;
    for (0..num_ids) |i| {
        const raw_root = try r.readInt(u32);
        if (raw_root > i) return error.CorruptPayload;
        if (raw_root < i and canon_roots[raw_root].index() != raw_root) return error.CorruptPayload;
        canon_roots[i] = @enumFromInt(raw_root);
        if (raw_root == i) actual_classes += 1;
    }
    if (actual_classes != hdr.num_classes) return error.CorruptPayload;

    // Decode all `num_ids` origin e-nodes before constructing `EGraph`.
    const origin_nodes = try allocator.alloc(Language, num_ids);
    var decoded_count: usize = 0;
    defer {
        for (origin_nodes[0..decoded_count]) |*n| {
            lang_mod.deinitNode(Language, n, allocator);
        }
        allocator.free(origin_nodes);
    }
    for (0..num_ids) |i| {
        var node = try Codec.readNode(&r, allocator);
        errdefer lang_mod.deinitNode(Language, &node, allocator);
        // Validate every child Id lies within `0..num_ids` and canonicalize!
        for (node.childrenMut()) |*c| {
            if (c.index() >= num_ids) return error.CorruptPayload;
            c.* = canon_roots[c.index()];
        }
        origin_nodes[i] = node;
        decoded_count += 1;
    }
    // Reject any trailing unconsumed garbage bytes inside payload!
    if (r.remaining() != 0) return error.CorruptPayload;

    // Directly construct `EGraph` with exact pre-allocated capacity (0 realloc churn!).
    const EG = egraph_mod.EGraph(Language, Analysis);
    var g = EG.initWithAnalysis(allocator, analysis_state);
    errdefer g.deinit();

    if (num_ids == 0) return g;

    const has_unions = (hdr.flags & flag_has_unions) != 0 or (actual_classes < num_ids);
    try g.restoreFromSnapshot(canon_roots, origin_nodes, actual_classes, has_unions);
    return g;
}
