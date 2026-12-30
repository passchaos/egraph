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
const builtin = @import("builtin");
const slotted_mod = @import("slotted.zig");
const rel_mod = @import("relational.zig");
const ParallelPool = @import("parallel.zig").ParallelPool;

pub const Id = id_mod.Id;

pub const magic_bytes: [8]u8 = "EGRPH01\x00".*;
pub const format_version: u32 = 1;
pub const slotted_magic_bytes: [8]u8 = "EGRPH02\x00".*;
pub const slotted_format_version: u32 = 2;
pub const unified_magic_bytes: [8]u8 = "EGRPH03\x00".*;
pub const unified_format_version: u32 = 3;
pub const delta_magic_bytes: [8]u8 = "EGRPH04\x00".*;
pub const delta_format_version: u32 = 4;
/// G28 (`v2.2.0`): Compressed Columnar Bit-Packed / Dictionary / RLE-Sorted Snapshot Tier (`EGRPH05`).
pub const compressed_magic_bytes: [8]u8 = "EGRPH05\x00".*;
pub const compressed_format_version: u32 = 5;

pub const ColEncoding = enum(u8) {
    raw_u32 = 0,
    bitpacked = 1,
    dict_bitpacked = 2,
    rle_sorted = 3,
};

/// G30 (`v2.4.0`): Rows per Min/Max Zone-Map skip block inside `EGRPH05` compressed columns.
pub const v5_zone_rows: usize = 65_536;

pub const Egrph05Options = struct {
    merkle_sha256: bool = true,
    pool: ?*ParallelPool = null,
    /// G30 (`v2.4.0`): Embed per-64K-row `(min, max)` Zone-Map skip headers per column (~0.02% overhead).
    zonemaps: bool = true,
    /// G30 (`v2.4.0`): Optional persistent dictionary-encoded string/symbol table (`sym_id = 0..symbols.len-1`).
    symbols: []const []const u8 = &.{},
};
pub const flag_unified_has_db: u32 = 1 << 0;
pub const flag_unified_has_egraph: u32 = 1 << 1;
/// G26 (`v2.0.0`): Opt-in parallel chunked Merkle-SHA-256 integrity mode for `EGRPH03`/`EGRPH05`.
pub const flag_unified_merkle_sha256: u32 = 1 << 2;
/// G30 (`v2.4.0`): Per-64K-row `(min, max)` Zone-Map skip headers appended after each `EGRPH05` column payload.
pub const flag_unified_v5_zonemaps: u32 = 1 << 3;
/// G30 (`v2.4.0`): Persistent UTF-8 string/symbol dictionary appended after `EGRPH05` tables.
pub const flag_unified_v5_symdict: u32 = 1 << 4;
pub const merkle_chunk_bytes: usize = 256 * 1024;
pub const flag_delta_omit_subsumed: u32 = 1 << 0;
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
    /// Table uses a non-serializable `.custom` function pointer merge policy.
    UnsupportedCustomMerge,
    /// `EGRPH04` delta snapshot `base_sha256` does not match the target base `EGRPH03` snapshot.
    BaseChecksumMismatch,
};

pub const UnifiedSnapshotHeader = struct {
    version: u32,
    flags: u32,
    num_tables: u32,
    total_rows: u32,
    uf_len: u32,
    eg_bytes_len: u32,
    sha256: [checksum_size]u8,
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

// ============================================================================
// G12: Slotted E-Graph Binary Snapshot (`EGRPH02`) with SHA-256 Tamper Check
// ============================================================================

pub const flag_slotted_dirty: u32 = 1 << 0;

pub const SlottedSnapshotHeader = struct {
    version: u32,
    flags: u32,
    num_ids: u32,
    live_classes: u32,
    total_nodes: u32,
    next_slot_id: u32,
    sha256: [checksum_size]u8,
};

pub const DeltaSnapshotHeader = struct {
    version: u32,
    flags: u32,
    num_base_tables: u32,
    num_new_tables: u32,
    delta_rows_added: u32,
    delta_mutations: u32,
    base_sha256: [checksum_size]u8,
    sha256: [checksum_size]u8,
};

pub const AnySnapshotHeader = union(enum) {
    egraph_v1: SnapshotHeader,
    slotted_v2: SlottedSnapshotHeader,
    unified_v3: UnifiedSnapshotHeader,
    delta_v4: DeltaSnapshotHeader,
};

/// Zero-copy verification of an `EGRPH02` Slotted E-Graph snapshot header and
/// trailing SHA-256 checksum (without allocating).
pub fn verifySlottedSnapshot(bytes: []const u8) SnapshotError!SlottedSnapshotHeader {
    if (bytes.len < header_size + checksum_size) return error.TruncatedSnapshot;
    if (!std.mem.eql(u8, bytes[0..8], &slotted_magic_bytes)) return error.InvalidMagic;

    const payload_end = bytes.len - checksum_size;
    var computed: [checksum_size]u8 = undefined;
    Sha256.hash(bytes[0..payload_end], &computed, .{});
    const stored = bytes[payload_end..bytes.len][0..checksum_size];
    if (!std.crypto.timing_safe.eql([checksum_size]u8, computed, stored.*)) {
        return error.ChecksumMismatch;
    }

    var r = ByteReader{ .data = bytes[8..header_size] };
    const version = try r.readInt(u32);
    if (version != slotted_format_version) return error.UnsupportedVersion;
    const flags = try r.readInt(u32);
    const num_ids = try r.readInt(u32);
    const live_classes = try r.readInt(u32);
    const total_nodes = try r.readInt(u32);
    const next_slot_id = try r.readInt(u32);

    return .{
        .version = version,
        .flags = flags,
        .num_ids = num_ids,
        .live_classes = live_classes,
        .total_nodes = total_nodes,
        .next_slot_id = next_slot_id,
        .sha256 = computed,
    };
}

/// Zero-copy verification accepting `EGRPH01` (`EGraph`), `EGRPH02` (`SlottedEGraph`), or `EGRPH03` (`Database`/Unified).
pub fn verifyAnySnapshot(bytes: []const u8) SnapshotError!AnySnapshotHeader {
    if (bytes.len < header_size + checksum_size) return error.TruncatedSnapshot;
    if (std.mem.eql(u8, bytes[0..8], &magic_bytes)) {
        return .{ .egraph_v1 = try verifySnapshot(bytes) };
    }
    if (std.mem.eql(u8, bytes[0..8], &slotted_magic_bytes)) {
        return .{ .slotted_v2 = try verifySlottedSnapshot(bytes) };
    }
    if (std.mem.eql(u8, bytes[0..8], &unified_magic_bytes)) {
        return .{ .unified_v3 = try verifyDatabaseSnapshot(bytes) };
    }
    if (std.mem.eql(u8, bytes[0..8], &delta_magic_bytes)) {
        return .{ .delta_v4 = try verifyDatabaseDeltaSnapshot(bytes) };
    }
    return error.InvalidMagic;
}

fn writeSlotMap(w: *ByteWriter, m: slotted_mod.SlotMap) Allocator.Error!void {
    try w.writeInt(u32, @intCast(m.pairs.len));
    for (m.pairs) |p| {
        try w.writeInt(u32, @intFromEnum(p.key));
        try w.writeInt(u32, @intFromEnum(p.val));
    }
}

fn readSlotMap(r: *ByteReader, allocator: Allocator) SnapshotError!slotted_mod.SlotMap {
    const len = try r.readInt(u32);
    if (len == 0) return .empty;
    // Guard against bogus length claims exceeding remaining bytes!
    if (@as(usize, len) > r.remaining() / 8) return error.TruncatedSnapshot;
    const pairs = try allocator.alloc(slotted_mod.SlotPair, len);
    errdefer allocator.free(pairs);
    for (pairs, 0..) |*p, i| {
        const k = try r.readInt(u32);
        const v = try r.readInt(u32);
        if (i > 0 and k <= @intFromEnum(pairs[i - 1].key)) return error.CorruptPayload;
        p.* = .{ .key = @enumFromInt(k), .val = @enumFromInt(v) };
    }
    return .{ .pairs = pairs };
}

/// Serializes a `SlottedEGraph` (`Slot`, `SlotMap`, `SymmetryGroup`, canonical
/// binder/public slots, and Union-Find slot-renaming chains) into a deterministic,
/// SHA-256-checksummed `EGRPH02` binary snapshot. Caller owns returned slice.
pub fn saveSlottedSnapshot(
    allocator: Allocator,
    seg: *const slotted_mod.SlottedEGraph,
) Allocator.Error![]u8 {
    const num_ids: usize = seg.classes.items.len;
    const live_classes: usize = seg.liveClassCount();
    const total_nodes: usize = seg.nodeCount();

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    try buf.ensureTotalCapacity(allocator, header_size + 8 + num_ids * 48 + total_nodes * 48 + checksum_size);

    var w = ByteWriter{ .allocator = allocator, .buf = &buf };

    // 1. 32-byte header
    try w.writeBytes(&slotted_magic_bytes);
    try w.writeInt(u32, slotted_format_version);
    const flags: u32 = if (seg.dirty) flag_slotted_dirty else 0;
    try w.writeInt(u32, flags);
    try w.writeInt(u32, @intCast(num_ids));
    try w.writeInt(u32, @intCast(live_classes));
    try w.writeInt(u32, @intCast(total_nodes));
    try w.writeInt(u32, seg.next_slot_id);

    // 2. Metadata
    try w.writeInt(u64, @intCast(seg.redundant_eliminated));

    // 3. Per-class UF entry + live class payload (`public_slots`, `SymmetryGroup`, `CanonNode`s)
    for (0..num_ids) |i| {
        const uf_e = seg.uf.items[i];
        try w.writeInt(u32, @intFromEnum(uf_e.parent));
        try writeSlotMap(&w, uf_e.perm);

        const cls = seg.classes.items[i];
        try w.writeByte(if (cls.alive) 1 else 0);
        if (!cls.alive) continue;

        try w.writeInt(u32, @intCast(cls.public_slots.len));
        for (cls.public_slots) |s| try w.writeInt(u32, @intFromEnum(s));

        try w.writeInt(u32, @intCast(cls.group.elements.items.len));
        for (cls.group.elements.items) |elem| {
            try writeSlotMap(&w, elem);
        }

        try w.writeInt(u32, @intCast(cls.nodes.items.len));
        for (cls.nodes.items) |node| {
            try w.writeInt(u32, node.op);
            try w.writeInt(i64, node.payload);
            try w.writeInt(u16, node.num_binders);
            try w.writeInt(u32, @intCast(node.direct_slots.len));
            for (node.direct_slots) |s| try w.writeInt(u32, @intFromEnum(s));
            try w.writeInt(u32, @intCast(node.children.len));
            for (node.children) |ch| {
                try w.writeInt(u32, @intFromEnum(ch.id));
                try writeSlotMap(&w, ch.slots);
            }
        }
    }

    // 4. Trailing 32-byte SHA-256 digest
    var digest: [checksum_size]u8 = undefined;
    Sha256.hash(buf.items, &digest, .{});
    try w.writeBytes(&digest);

    return buf.toOwnedSlice(allocator);
}

/// Verifies and restores a `SlottedEGraph` from an `EGRPH02` SHA-256 binary snapshot,
/// preserving exact `Id`s, `SlotMap` UF chains, `SymmetryGroup` automorphisms,
/// canonical binder/public slots, and rebuilding the hashcons without realloc churn.
pub fn loadSlottedSnapshot(
    allocator: Allocator,
    bytes: []const u8,
) SnapshotError!slotted_mod.SlottedEGraph {
    const hdr = try verifySlottedSnapshot(bytes);
    const num_ids: usize = hdr.num_ids;
    const payload = bytes[header_size .. bytes.len - checksum_size];
    var r = ByteReader{ .data = payload };

    const redundant_eliminated = try r.readInt(u64);

    var seg = slotted_mod.SlottedEGraph.init(allocator);
    errdefer seg.deinit();
    seg.dirty = (hdr.flags & flag_slotted_dirty) != 0;
    seg.next_slot_id = hdr.next_slot_id;
    seg.redundant_eliminated = @intCast(redundant_eliminated);

    if (num_ids > 0) {
        try seg.uf.ensureTotalCapacity(allocator, num_ids);
        try seg.classes.ensureTotalCapacity(allocator, num_ids);
    }

    var actual_live: usize = 0;
    var actual_nodes: usize = 0;

    for (0..num_ids) |i| {
        const parent_raw = try r.readInt(u32);
        if (parent_raw >= num_ids) return error.CorruptPayload;
        var perm = try readSlotMap(&r, allocator);
        errdefer perm.deinit(allocator);

        const alive_byte = try r.readByte();
        if (alive_byte > 1) return error.CorruptPayload;
        const alive = alive_byte == 1;
        if (alive and parent_raw != i) return error.CorruptPayload;

        seg.uf.appendAssumeCapacity(.{ .parent = @enumFromInt(parent_raw), .perm = perm });
        // `perm` is now owned by `seg.uf`!
        perm = .empty;

        seg.classes.appendAssumeCapacity(.{
            .id = Id.fromIndex(i),
            .alive = alive,
        });
        const cls = &seg.classes.items[i];

        if (!alive) continue;
        actual_live += 1;

        const n_pub = try r.readInt(u32);
        if (@as(usize, n_pub) > r.remaining() / 4) return error.TruncatedSnapshot;
        if (n_pub > 0) {
            const pslots = try allocator.alloc(slotted_mod.Slot, n_pub);
            errdefer allocator.free(pslots);
            for (pslots) |*s| s.* = @enumFromInt(try r.readInt(u32));
            cls.public_slots = pslots;
        }

        const n_grp = try r.readInt(u32);
        if (n_grp == 0 or n_grp > slotted_mod.SymmetryGroup.max_elements) return error.CorruptPayload;
        try cls.group.elements.ensureTotalCapacity(allocator, n_grp);
        for (0..n_grp) |_| {
            const sm = try readSlotMap(&r, allocator);
            cls.group.elements.appendAssumeCapacity(sm);
        }

        const n_nodes = try r.readInt(u32);
        if (@as(usize, n_nodes) > r.remaining() / 16) return error.TruncatedSnapshot;
        try cls.nodes.ensureTotalCapacity(allocator, n_nodes);
        for (0..n_nodes) |_| {
            const op = try r.readInt(u32);
            const node_payload = try r.readInt(i64);
            const num_binders = try r.readInt(u16);

            const n_ds = try r.readInt(u32);
            if (@as(usize, n_ds) > r.remaining() / 4) return error.TruncatedSnapshot;
            const ds: []slotted_mod.Slot = if (n_ds > 0) blk: {
                const sl = try allocator.alloc(slotted_mod.Slot, n_ds);
                errdefer allocator.free(sl);
                for (sl) |*s| s.* = @enumFromInt(try r.readInt(u32));
                break :blk sl;
            } else &.{};
            errdefer if (ds.len > 0) allocator.free(ds);

            const n_ch = try r.readInt(u32);
            if (@as(usize, n_ch) > r.remaining() / 8) return error.TruncatedSnapshot;
            const chs: []slotted_mod.AppliedId = if (n_ch > 0) blk: {
                const sl = try allocator.alloc(slotted_mod.AppliedId, n_ch);
                var ch_done: usize = 0;
                errdefer {
                    for (sl[0..ch_done]) |*c| c.deinit(allocator);
                    allocator.free(sl);
                }
                for (sl) |*c| {
                    const cid = try r.readInt(u32);
                    if (cid >= num_ids) return error.CorruptPayload;
                    const sm = try readSlotMap(&r, allocator);
                    c.* = .{ .id = @enumFromInt(cid), .slots = sm };
                    ch_done += 1;
                }
                break :blk sl;
            } else &.{};
            errdefer {
                for (chs) |*c| c.deinit(allocator);
                if (chs.len > 0) allocator.free(chs);
            }

            cls.nodes.appendAssumeCapacity(.{
                .op = op,
                .payload = node_payload,
                .num_binders = num_binders,
                .direct_slots = ds,
                .children = chs,
            });
            actual_nodes += 1;
        }
    }

    if (r.remaining() != 0) return error.CorruptPayload;
    if (actual_live != hdr.live_classes or actual_nodes != hdr.total_nodes) return error.CorruptPayload;

    // Verify UF acyclicity (every parent chain reaches an alive root within `num_ids` steps).
    for (0..num_ids) |i| {
        var cur: usize = i;
        var hops: usize = 0;
        while (seg.uf.items[cur].parent.index() != cur) {
            cur = seg.uf.items[cur].parent.index();
            hops += 1;
            if (hops > num_ids) return error.CorruptPayload;
        }
        if (!seg.classes.items[cur].alive) return error.CorruptPayload;
    }

    try seg.rebuildHashconsFromClasses();
    return seg;
}

// ============================================================================
// EGRPH03: Zero-Copy Streaming Unified Relational Database + EGraph Snapshots
// ============================================================================

fn encodeMergePolicy(policy: rel_mod.MergePolicy) SnapshotError!u8 {
    return switch (policy) {
        .overwrite => 0,
        .keep_old => 1,
        .min => 2,
        .max => 3,
        .sum_sat => 4,
        .bit_or => 5,
        .bit_and => 6,
        .union_val => 7,
        .interval_meet => 8,
        .interval_join => 9,
        .custom => return error.UnsupportedCustomMerge,
    };
}

fn decodeMergePolicy(tag: u8) SnapshotError!rel_mod.MergePolicy {
    return switch (tag) {
        0 => .overwrite,
        1 => .keep_old,
        2 => .min,
        3 => .max,
        4 => .sum_sat,
        5 => .bit_or,
        6 => .bit_and,
        7 => .union_val,
        8 => .interval_meet,
        9 => .interval_join,
        else => return error.CorruptPayload,
    };
}

/// Streaming SHA-256 hashing writer wrapping any byte-sink with `writeAll([]const u8)`.
fn StreamingHashSink(comptime Sink: type) type {
    return struct {
        sink: Sink,
        hasher: Sha256 = Sha256.init(.{}),

        fn writeBytes(self: *@This(), data: []const u8) !void {
            if (data.len == 0) return;
            self.hasher.update(data);
            try self.sink.writeAll(data);
        }

        fn writeInt(self: *@This(), comptime T: type, val: T) !void {
            var tmp: [@sizeOf(T)]u8 = undefined;
            std.mem.writeInt(T, &tmp, val, .little);
            try self.writeBytes(&tmp);
        }

        fn writeSliceU32(self: *@This(), items: []const u32) !void {
            if (items.len == 0) return;
            if (comptime builtin.cpu.arch.endian() == .little) {
                try self.writeBytes(std.mem.sliceAsBytes(items));
            } else {
                for (items) |v| try self.writeInt(u32, v);
            }
        }

        fn writeSliceU64(self: *@This(), items: []const u64) !void {
            if (items.len == 0) return;
            if (comptime builtin.cpu.arch.endian() == .little) {
                try self.writeBytes(std.mem.sliceAsBytes(items));
            } else {
                for (items) |v| try self.writeInt(u64, v);
            }
        }

        fn finishChecksum(self: *@This()) !void {
            var digest: [checksum_size]u8 = undefined;
            self.hasher.final(&digest);
            try self.sink.writeAll(&digest);
        }
    };
}

const ArrayListSink = struct {
    allocator: Allocator,
    buf: *std.ArrayList(u8),
    pub fn writeAll(self: ArrayListSink, data: []const u8) Allocator.Error!void {
        try self.buf.appendSlice(self.allocator, data);
    }
};

fn dbEncodedByteSize(db: *const rel_mod.Database, eg_bytes_len: usize) SnapshotError!usize {
    var total: usize = header_size + checksum_size;
    total += 16; // epoch (u64) + uf_parents_len (u32) + uf_displaced_len (u32)
    total += db.uf.parents.items.len * 4;
    total += db.uf.displaced.items.len * 4;
    for (db.tables.items) |*tbl| {
        _ = try encodeMergePolicy(tbl.spec.merge);
        // name_len(u32) + name + arity(u8)+n_keys(u8)+eq_mask(u16)+merge(u8)+pad(3)
        // + num_rows(u32)+live_rows(u32)+subsumed_rows(u32)+rebuild_cursor(u32)
        // + epoch_offsets_len(u32)+alive_words(u32)+subsumed_words(u32)
        total += 4 + tbl.spec.name.len + 8 + 16 + 12;
        total += tbl.epoch_offsets.items.len * 4;
        const alive_words = (tbl.num_rows + 63) >> 6;
        total += alive_words * 8;
        const sub_words: usize = if (tbl.subsumed_rows > 0) @min(tbl.subsumed_bits.items.len, alive_words) else 0;
        total += sub_words * 8;
        total += @as(usize, tbl.spec.arity) * @as(usize, tbl.num_rows) * 4;
    }
    total += eg_bytes_len;
    return total;
}

/// Streams a SHA-256 checksummed `EGRPH03` snapshot of `db` (plus optional
/// embedded `EGRPH01` `eg_bytes`) directly to any `sink` exposing `writeAll([]const u8)`
/// with zero intermediate whole-snapshot buffering!
pub fn streamDatabaseSnapshot(
    db: *const rel_mod.Database,
    eg_bytes: ?[]const u8,
    sink: anytype,
) !void {
    // Validate all merge policies before streaming any bytes.
    var total_rows: u64 = 0;
    for (db.tables.items) |*tbl| {
        _ = try encodeMergePolicy(tbl.spec.merge);
        total_rows += tbl.live_rows;
    }
    const eg_slice = eg_bytes orelse &[_]u8{};
    const flags: u32 = flag_unified_has_db | (if (eg_bytes != null) flag_unified_has_egraph else 0);

    var hs = StreamingHashSink(@TypeOf(sink)){ .sink = sink };
    try hs.writeBytes(&unified_magic_bytes);
    try hs.writeInt(u32, unified_format_version);
    try hs.writeInt(u32, flags);
    try hs.writeInt(u32, @intCast(db.tables.items.len));
    try hs.writeInt(u32, @intCast(@min(total_rows, std.math.maxInt(u32))));
    try hs.writeInt(u32, @intCast(db.uf.parents.items.len));
    try hs.writeInt(u32, @intCast(eg_slice.len));

    // Database payload: epoch + UF + bulk columnar SoA tables.
    try hs.writeInt(u64, @intCast(db.epoch));
    try hs.writeInt(u32, @intCast(db.uf.parents.items.len));
    try hs.writeInt(u32, @intCast(db.uf.displaced.items.len));
    try hs.writeSliceU32(db.uf.parents.items);
    try hs.writeSliceU32(db.uf.displaced.items);

    for (db.tables.items) |*tbl| {
        const merge_tag = try encodeMergePolicy(tbl.spec.merge);
        try hs.writeInt(u32, @intCast(tbl.spec.name.len));
        try hs.writeBytes(tbl.spec.name);
        try hs.writeInt(u8, tbl.spec.arity);
        try hs.writeInt(u8, tbl.spec.n_keys);
        try hs.writeInt(u16, tbl.spec.eq_sort_mask);
        try hs.writeInt(u8, merge_tag);
        try hs.writeBytes(&[_]u8{ 0, 0, 0 });

        try hs.writeInt(u32, tbl.num_rows);
        try hs.writeInt(u32, tbl.live_rows);
        try hs.writeInt(u32, tbl.subsumed_rows);
        try hs.writeInt(u32, @intCast(@min(tbl.rebuild_cursor, std.math.maxInt(u32))));

        const alive_words: usize = (tbl.num_rows + 63) >> 6;
        const sub_words: usize = if (tbl.subsumed_rows > 0) @min(tbl.subsumed_bits.items.len, alive_words) else 0;
        try hs.writeInt(u32, @intCast(tbl.epoch_offsets.items.len));
        try hs.writeInt(u32, @intCast(alive_words));
        try hs.writeInt(u32, @intCast(sub_words));

        try hs.writeSliceU32(tbl.epoch_offsets.items);
        if (alive_words > 0) try hs.writeSliceU64(tbl.alive_bits.items[0..alive_words]);
        if (sub_words > 0) try hs.writeSliceU64(tbl.subsumed_bits.items[0..sub_words]);
        for (0..tbl.spec.arity) |c| {
            try hs.writeSliceU32(tbl.cols[c].items[0..tbl.num_rows]);
        }
    }

    if (eg_slice.len > 0) {
        try hs.writeBytes(eg_slice);
    }
    try hs.finishChecksum();
}

/// Serializes `db` into an exact-sized single-allocation SHA-256 checksummed `EGRPH03` buffer.
pub fn saveDatabaseSnapshot(allocator: Allocator, db: *const rel_mod.Database) SnapshotError![]u8 {
    const exact_size = try dbEncodedByteSize(db, 0);
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    try buf.ensureTotalCapacityPrecise(allocator, exact_size);
    try streamDatabaseSnapshot(db, null, ArrayListSink{ .allocator = allocator, .buf = &buf });
    return buf.toOwnedSlice(allocator);
}

/// Serializes both an `EGraph` (`EGRPH01`) and a relational `Database` (`EGRPH03`)
/// atomically into a single SHA-256 checksummed `EGRPH03` unified snapshot.
pub fn saveUnifiedSnapshot(
    comptime Language: type,
    comptime Analysis: type,
    allocator: Allocator,
    eg: *const egraph_mod.EGraph(Language, Analysis),
    db: *const rel_mod.Database,
) SnapshotError![]u8 {
    const eg_bytes = try saveSnapshot(Language, Analysis, allocator, eg);
    defer allocator.free(eg_bytes);
    const exact_size = try dbEncodedByteSize(db, eg_bytes.len);
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    try buf.ensureTotalCapacityPrecise(allocator, exact_size);
    try streamDatabaseSnapshot(db, eg_bytes, ArrayListSink{ .allocator = allocator, .buf = &buf });
    return buf.toOwnedSlice(allocator);
}

inline fn writeIntAt(out: []u8, pos: *usize, comptime T: type, val: T) void {
    const sz = @sizeOf(T);
    std.mem.writeInt(T, out[pos.*..][0..sz], val, .little);
    pos.* += sz;
}

inline fn writeSliceU32At(out: []u8, off: usize, src: []const u32) void {
    if (src.len == 0) return;
    if (comptime builtin.cpu.arch.endian() == .little) {
        @memcpy(out[off .. off + src.len * 4], std.mem.sliceAsBytes(src));
    } else {
        var p = off;
        for (src) |v| {
            std.mem.writeInt(u32, out[p..][0..4], v, .little);
            p += 4;
        }
    }
}

inline fn writeSliceU64At(out: []u8, off: usize, src: []const u64) void {
    if (src.len == 0) return;
    if (comptime builtin.cpu.arch.endian() == .little) {
        @memcpy(out[off .. off + src.len * 8], std.mem.sliceAsBytes(src));
    } else {
        var p = off;
        for (src) |v| {
            std.mem.writeInt(u64, out[p..][0..8], v, .little);
            p += 8;
        }
    }
}

/// Returns the exact byte size required to encode `db` into an `EGRPH03` snapshot buffer
/// (for pre-allocating or `mmap`-sizing target buffers before `saveDatabaseSnapshotParallelInto`).
pub fn databaseSnapshotByteSize(db: *const rel_mod.Database) SnapshotError!usize {
    return dbEncodedByteSize(db, 0);
}

/// Zero-allocation deterministic chunked Merkle-SHA-256 digest over `payload`.
/// Uses 256 KiB domain-separated leaf chunks computed in parallel across `pool`
/// in bounded 256-chunk stack waves (`1T == 4T == 8T` bit-for-bit identical!).
pub noinline fn computeMerkleSha256(payload: []const u8, pool: ?*ParallelPool) [checksum_size]u8 {
    const leaf_domain = "EGRPH03M\x00";
    const root_domain = "EGRPH03R\x00";
    const num_chunks: usize = if (payload.len == 0) 1 else (payload.len + merkle_chunk_bytes - 1) / merkle_chunk_bytes;

    var root_hasher = Sha256.init(.{});
    root_hasher.update(root_domain);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, @intCast(payload.len), .little);
    root_hasher.update(&len_le);
    var cnt_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &cnt_le, @intCast(num_chunks), .little);
    root_hasher.update(&cnt_le);

    const hashOneLeaf = struct {
        fn go(data: []const u8, chunk_idx: usize) [checksum_size]u8 {
            const start = chunk_idx * merkle_chunk_bytes;
            const end = @min(start + merkle_chunk_bytes, data.len);
            const slice = if (start < data.len) data[start..end] else &[_]u8{};
            var h = Sha256.init(.{});
            h.update(leaf_domain);
            var idx_le: [8]u8 = undefined;
            std.mem.writeInt(u64, &idx_le, @intCast(chunk_idx), .little);
            h.update(&idx_le);
            var clen_le: [8]u8 = undefined;
            std.mem.writeInt(u64, &clen_le, @intCast(slice.len), .little);
            h.update(&clen_le);
            h.update(slice);
            var out_d: [checksum_size]u8 = undefined;
            h.final(&out_d);
            return out_d;
        }
    }.go;

    const wave_cap: usize = 256;
    if (pool != null and pool.?.num_workers > 1 and num_chunks > 1) {
        var wave_leaves: [wave_cap][checksum_size]u8 = undefined;
        var base: usize = 0;
        while (base < num_chunks) {
            const wave_len = @min(wave_cap, num_chunks - base);
            const Ctx = struct {
                data: []const u8,
                base_idx: usize,
                count: usize,
                leaves: [][checksum_size]u8,
                next: std.atomic.Value(usize),
            };
            var ctx = Ctx{
                .data = payload,
                .base_idx = base,
                .count = wave_len,
                .leaves = wave_leaves[0..wave_len],
                .next = std.atomic.Value(usize).init(0),
            };
            const worker = struct {
                fn run(raw: *anyopaque, _: usize, _: usize) void {
                    const c: *Ctx = @ptrCast(@alignCast(raw));
                    while (true) {
                        const local = c.next.fetchAdd(1, .monotonic);
                        if (local >= c.count) break;
                        c.leaves[local] = hashOneLeaf(c.data, c.base_idx + local);
                    }
                }
            }.run;
            pool.?.dispatch(@ptrCast(&ctx), worker);
            for (wave_leaves[0..wave_len]) |*leaf| {
                root_hasher.update(leaf);
            }
            base += wave_len;
        }
    } else {
        for (0..num_chunks) |ci| {
            const leaf = hashOneLeaf(payload, ci);
            root_hasher.update(&leaf);
        }
    }

    var final_digest: [checksum_size]u8 = undefined;
    root_hasher.final(&final_digest);
    return final_digest;
}

/// Computes the exact `EGRPH03` trailing 32-byte digest for `payload` according to header `flags`
/// (standard single-stream SHA-256 when `flag_unified_merkle_sha256` is clear, or parallel
/// chunked Merkle-SHA-256 when set!).
pub fn computeUnifiedDigest(payload: []const u8, flags: u32, pool: ?*ParallelPool) [checksum_size]u8 {
    if ((flags & flag_unified_merkle_sha256) != 0) {
        return computeMerkleSha256(payload, pool);
    }
    var digest: [checksum_size]u8 = undefined;
    Sha256.hash(payload, &digest, .{});
    return digest;
}

/// Encodes `db` directly into a caller-supplied pre-allocated / `mmap` buffer `out`
/// across `pool` in parallel with zero buffer allocation/page-fault churn!
pub noinline fn saveDatabaseSnapshotParallelInto(
    allocator: Allocator,
    db: *const rel_mod.Database,
    out: []u8,
    pool: ?*ParallelPool,
    compute_sha256: bool,
) SnapshotError!usize {
    return encodeDatabaseIntoSliceParallel(allocator, db, null, out, pool, compute_sha256, false);
}

/// Encodes `db` into a caller-supplied pre-allocated / `mmap` buffer `out` across `pool`
/// with parallel chunked Merkle-SHA-256 integrity (both SoA encode AND SHA-256 run in parallel!).
pub noinline fn saveDatabaseSnapshotParallelMerkleInto(
    allocator: Allocator,
    db: *const rel_mod.Database,
    out: []u8,
    pool: ?*ParallelPool,
) SnapshotError!usize {
    return encodeDatabaseIntoSliceParallel(allocator, db, null, out, pool, true, true);
}

fn encodeDatabaseIntoBufferParallel(
    allocator: Allocator,
    db: *const rel_mod.Database,
    eg_bytes: ?[]const u8,
    pool: ?*ParallelPool,
    use_merkle: bool,
) SnapshotError![]u8 {
    const eg_slice = eg_bytes orelse &[_]u8{};
    const exact_size = try dbEncodedByteSize(db, eg_slice.len);
    const out = try allocator.alloc(u8, exact_size);
    errdefer allocator.free(out);
    _ = try encodeDatabaseIntoSliceParallel(allocator, db, eg_bytes, out, pool, true, use_merkle);
    return out;
}

fn encodeDatabaseIntoSliceParallel(
    allocator: Allocator,
    db: *const rel_mod.Database,
    eg_bytes: ?[]const u8,
    out: []u8,
    pool: ?*ParallelPool,
    compute_sha256: bool,
    use_merkle: bool,
) SnapshotError!usize {
    var total_rows: u64 = 0;
    for (db.tables.items) |*tbl| {
        _ = try encodeMergePolicy(tbl.spec.merge);
        total_rows += tbl.live_rows;
    }
    const eg_slice = eg_bytes orelse &[_]u8{};
    const exact_size = try dbEncodedByteSize(db, eg_slice.len);
    if (out.len < exact_size) return error.TruncatedSnapshot;

    const CopyTask = union(enum) {
        u32_chunk: struct { dst_off: usize, src: []const u32 },
        u64_chunk: struct { dst_off: usize, src: []const u64 },
        byte_chunk: struct { dst_off: usize, src: []const u8 },
    };

    var tasks: std.ArrayList(CopyTask) = .empty;
    defer tasks.deinit(allocator);

    const flags: u32 = flag_unified_has_db |
        (if (eg_bytes != null) flag_unified_has_egraph else 0) |
        (if (use_merkle) flag_unified_merkle_sha256 else 0);
    var pos: usize = 0;
    @memcpy(out[0..8], &unified_magic_bytes);
    pos = 8;
    writeIntAt(out, &pos, u32, unified_format_version);
    writeIntAt(out, &pos, u32, flags);
    writeIntAt(out, &pos, u32, @intCast(db.tables.items.len));
    writeIntAt(out, &pos, u32, @intCast(@min(total_rows, std.math.maxInt(u32))));
    writeIntAt(out, &pos, u32, @intCast(db.uf.parents.items.len));
    writeIntAt(out, &pos, u32, @intCast(eg_slice.len));

    // Database payload: epoch + UF + bulk columnar SoA tables.
    writeIntAt(out, &pos, u64, @intCast(db.epoch));
    writeIntAt(out, &pos, u32, @intCast(db.uf.parents.items.len));
    writeIntAt(out, &pos, u32, @intCast(db.uf.displaced.items.len));

    const chunk_u32: usize = 65_536; // 256 KiB per parallel work-stealing chunk
    const chunk_u64: usize = 32_768; // 256 KiB per chunk

    const pushU32 = struct {
        fn go(alloc: Allocator, list: *std.ArrayList(CopyTask), base_off: *usize, slice: []const u32) Allocator.Error!void {
            var i: usize = 0;
            while (i < slice.len) {
                const end = @min(i + chunk_u32, slice.len);
                try list.append(alloc, .{ .u32_chunk = .{ .dst_off = base_off.*, .src = slice[i..end] } });
                base_off.* += (end - i) * 4;
                i = end;
            }
        }
    }.go;

    const pushU64 = struct {
        fn go(alloc: Allocator, list: *std.ArrayList(CopyTask), base_off: *usize, slice: []const u64) Allocator.Error!void {
            var i: usize = 0;
            while (i < slice.len) {
                const end = @min(i + chunk_u64, slice.len);
                try list.append(alloc, .{ .u64_chunk = .{ .dst_off = base_off.*, .src = slice[i..end] } });
                base_off.* += (end - i) * 8;
                i = end;
            }
        }
    }.go;

    try pushU32(allocator, &tasks, &pos, db.uf.parents.items);
    try pushU32(allocator, &tasks, &pos, db.uf.displaced.items);

    for (db.tables.items) |*tbl| {
        const merge_tag = try encodeMergePolicy(tbl.spec.merge);
        writeIntAt(out, &pos, u32, @intCast(tbl.spec.name.len));
        @memcpy(out[pos .. pos + tbl.spec.name.len], tbl.spec.name);
        pos += tbl.spec.name.len;
        writeIntAt(out, &pos, u8, tbl.spec.arity);
        writeIntAt(out, &pos, u8, tbl.spec.n_keys);
        writeIntAt(out, &pos, u16, tbl.spec.eq_sort_mask);
        writeIntAt(out, &pos, u8, merge_tag);
        @memset(out[pos .. pos + 3], 0);
        pos += 3;

        writeIntAt(out, &pos, u32, tbl.num_rows);
        writeIntAt(out, &pos, u32, tbl.live_rows);
        writeIntAt(out, &pos, u32, tbl.subsumed_rows);
        writeIntAt(out, &pos, u32, @intCast(@min(tbl.rebuild_cursor, std.math.maxInt(u32))));

        const alive_words: usize = (tbl.num_rows + 63) >> 6;
        const sub_words: usize = if (tbl.subsumed_rows > 0) @min(tbl.subsumed_bits.items.len, alive_words) else 0;
        writeIntAt(out, &pos, u32, @intCast(tbl.epoch_offsets.items.len));
        writeIntAt(out, &pos, u32, @intCast(alive_words));
        writeIntAt(out, &pos, u32, @intCast(sub_words));

        try pushU32(allocator, &tasks, &pos, tbl.epoch_offsets.items);
        if (alive_words > 0) try pushU64(allocator, &tasks, &pos, tbl.alive_bits.items[0..alive_words]);
        if (sub_words > 0) try pushU64(allocator, &tasks, &pos, tbl.subsumed_bits.items[0..sub_words]);
        for (0..tbl.spec.arity) |c| {
            try pushU32(allocator, &tasks, &pos, tbl.cols[c].items[0..tbl.num_rows]);
        }
    }

    if (eg_slice.len > 0) {
        try tasks.append(allocator, .{ .byte_chunk = .{ .dst_off = pos, .src = eg_slice } });
        pos += eg_slice.len;
    }

    const payload_end = exact_size - checksum_size;
    std.debug.assert(pos == payload_end);

    if (pool != null and pool.?.num_workers > 1 and tasks.items.len > 1) {
        const Ctx = struct {
            out: []u8,
            tasks: []const CopyTask,
            next: std.atomic.Value(usize),
        };
        var ctx = Ctx{
            .out = out,
            .tasks = tasks.items,
            .next = std.atomic.Value(usize).init(0),
        };
        const worker = struct {
            fn run(raw: *anyopaque, _: usize, _: usize) void {
                const c: *Ctx = @ptrCast(@alignCast(raw));
                while (true) {
                    const idx = c.next.fetchAdd(1, .monotonic);
                    if (idx >= c.tasks.len) break;
                    switch (c.tasks[idx]) {
                        .u32_chunk => |ch| writeSliceU32At(c.out, ch.dst_off, ch.src),
                        .u64_chunk => |ch| writeSliceU64At(c.out, ch.dst_off, ch.src),
                        .byte_chunk => |ch| @memcpy(c.out[ch.dst_off .. ch.dst_off + ch.src.len], ch.src),
                    }
                }
            }
        }.run;
        pool.?.dispatch(@ptrCast(&ctx), worker);
    } else {
        for (tasks.items) |t| {
            switch (t) {
                .u32_chunk => |ch| writeSliceU32At(out, ch.dst_off, ch.src),
                .u64_chunk => |ch| writeSliceU64At(out, ch.dst_off, ch.src),
                .byte_chunk => |ch| @memcpy(out[ch.dst_off .. ch.dst_off + ch.src.len], ch.src),
            }
        }
    }

    if (compute_sha256) {
        const digest = computeUnifiedDigest(out[0..payload_end], flags, pool);
        @memcpy(out[payload_end..exact_size], &digest);
    } else {
        @memset(out[payload_end..exact_size], 0);
    }
    return exact_size;
}

/// Multi-threaded parallel `EGRPH03` snapshot writer dispatching columnar SoA encoding
/// across `pool` into pre-computed non-overlapping slices of a single contiguous output
/// buffer. Produces **100% bit-for-bit identical bytes & SHA-256** to `saveDatabaseSnapshot`
/// across all thread counts (`1T == 4T == 8T`)!
pub noinline fn saveDatabaseSnapshotParallel(
    allocator: Allocator,
    db: *const rel_mod.Database,
    pool: ?*ParallelPool,
) SnapshotError![]u8 {
    return encodeDatabaseIntoBufferParallel(allocator, db, null, pool, false);
}

/// G26 (`v2.0.0`): Multi-threaded parallel `EGRPH03` snapshot writer with parallel
/// chunked Merkle-SHA-256 integrity (`flag_unified_merkle_sha256`), scaling both SoA
/// encoding AND SHA-256 integrity hashing across `pool` (`1T == 4T == 8T` bit-identical!).
pub noinline fn saveDatabaseSnapshotParallelMerkle(
    allocator: Allocator,
    db: *const rel_mod.Database,
    pool: ?*ParallelPool,
) SnapshotError![]u8 {
    return encodeDatabaseIntoBufferParallel(allocator, db, null, pool, true);
}

/// Multi-threaded parallel unified `EGRPH03` (`EGraph` + `Database`) snapshot writer,
/// bit-for-bit identical to `saveUnifiedSnapshot` across all thread counts!
pub noinline fn saveUnifiedSnapshotParallel(
    comptime Language: type,
    comptime Analysis: type,
    allocator: Allocator,
    eg: *const egraph_mod.EGraph(Language, Analysis),
    db: *const rel_mod.Database,
    pool: ?*ParallelPool,
) SnapshotError![]u8 {
    const eg_bytes = try saveSnapshot(Language, Analysis, allocator, eg);
    defer allocator.free(eg_bytes);
    return encodeDatabaseIntoBufferParallel(allocator, db, eg_bytes, pool, false);
}

/// G26 (`v2.0.0`): Multi-threaded parallel unified `EGRPH03` writer with parallel
/// chunked Merkle-SHA-256 integrity (`1T == 4T == 8T` bit-identical!).
pub noinline fn saveUnifiedSnapshotParallelMerkle(
    comptime Language: type,
    comptime Analysis: type,
    allocator: Allocator,
    eg: *const egraph_mod.EGraph(Language, Analysis),
    db: *const rel_mod.Database,
    pool: ?*ParallelPool,
) SnapshotError![]u8 {
    const eg_bytes = try saveSnapshot(Language, Analysis, allocator, eg);
    defer allocator.free(eg_bytes);
    return encodeDatabaseIntoBufferParallel(allocator, db, eg_bytes, pool, true);
}

/// Verifies an `EGRPH03` snapshot's magic, version, and trailing SHA-256 / Merkle-SHA-256
/// digest in constant time without allocating any heap memory.
pub fn verifyDatabaseSnapshot(bytes: []const u8) SnapshotError!UnifiedSnapshotHeader {
    return verifyDatabaseSnapshotParallel(bytes, null);
}

/// G26 (`v2.0.0`): Parallel-capable `EGRPH03` integrity verifier (zero heap allocations!).
/// Automatically detects standard SHA-256 vs `flag_unified_merkle_sha256` from header flags
/// and hashes Merkle chunks concurrently across `pool` when enabled!
pub noinline fn verifyDatabaseSnapshotParallel(bytes: []const u8, pool: ?*ParallelPool) SnapshotError!UnifiedSnapshotHeader {
    if (bytes.len < header_size + checksum_size) return error.TruncatedSnapshot;
    if (std.mem.eql(u8, bytes[0..8], &compressed_magic_bytes)) {
        return verifyDatabaseSnapshotEgrph05(bytes, pool);
    }
    if (!std.mem.eql(u8, bytes[0..8], &unified_magic_bytes)) return error.InvalidMagic;

    const payload_end = bytes.len - checksum_size;
    var r = ByteReader{ .data = bytes[8..payload_end] };
    const version = try r.readInt(u32);
    if (version != unified_format_version) return error.UnsupportedVersion;
    const flags = try r.readInt(u32);
    const num_tables = try r.readInt(u32);
    const total_rows = try r.readInt(u32);
    const uf_len = try r.readInt(u32);
    const eg_bytes_len = try r.readInt(u32);
    if ((flags & flag_unified_has_db) == 0) return error.CorruptPayload;
    if (((flags & flag_unified_has_egraph) != 0) != (eg_bytes_len > 0)) return error.CorruptPayload;

    const computed = computeUnifiedDigest(bytes[0..payload_end], flags, pool);
    const stored = bytes[payload_end..bytes.len];
    if (!std.crypto.timing_safe.eql([checksum_size]u8, computed, stored[0..checksum_size].*)) {
        return error.ChecksumMismatch;
    }

    return .{
        .version = version,
        .flags = flags,
        .num_tables = num_tables,
        .total_rows = total_rows,
        .uf_len = uf_len,
        .eg_bytes_len = eg_bytes_len,
        .sha256 = computed,
    };
}

fn readSliceU32Bulk(r: *ByteReader, dst: []u32) SnapshotError!void {
    if (dst.len == 0) return;
    const byte_len = std.math.mul(usize, dst.len, 4) catch return error.TruncatedSnapshot;
    const src = try r.readBytes(byte_len);
    if (comptime builtin.cpu.arch.endian() == .little) {
        @memcpy(std.mem.sliceAsBytes(dst), src);
    } else {
        for (dst, 0..) |*v, i| {
            v.* = std.mem.readInt(u32, src[i * 4 ..][0..4], .little);
        }
    }
}

fn readSliceU64Bulk(r: *ByteReader, dst: []u64) SnapshotError!void {
    if (dst.len == 0) return;
    const byte_len = std.math.mul(usize, dst.len, 8) catch return error.TruncatedSnapshot;
    const src = try r.readBytes(byte_len);
    if (comptime builtin.cpu.arch.endian() == .little) {
        @memcpy(std.mem.sliceAsBytes(dst), src);
    } else {
        for (dst, 0..) |*v, i| {
            v.* = std.mem.readInt(u64, src[i * 8 ..][0..8], .little);
        }
    }
}

fn loadDbPayloadFromReader(
    allocator: Allocator,
    r: *ByteReader,
    hdr: UnifiedSnapshotHeader,
) SnapshotError!rel_mod.Database {
    var db = rel_mod.Database.init(allocator);
    errdefer db.deinit();

    const epoch_u64 = try r.readInt(u64);
    const uf_parents_len = try r.readInt(u32);
    const uf_displaced_len = try r.readInt(u32);
    if (uf_parents_len != hdr.uf_len) return error.CorruptPayload;
    if (@as(usize, uf_parents_len) > r.remaining() / 4) return error.TruncatedSnapshot;
    if (@as(usize, uf_displaced_len) > r.remaining() / 4) return error.TruncatedSnapshot;

    db.epoch = @intCast(epoch_u64);
    if (uf_parents_len > 0) {
        try db.uf.parents.resize(allocator, uf_parents_len);
        try readSliceU32Bulk(r, db.uf.parents.items);
        for (db.uf.parents.items) |p| {
            if (p >= uf_parents_len) return error.CorruptPayload;
        }
        // Verify UF acyclicity.
        for (0..uf_parents_len) |i| {
            var cur: usize = i;
            var hops: usize = 0;
            while (db.uf.parents.items[cur] != cur) {
                cur = db.uf.parents.items[cur];
                hops += 1;
                if (hops > uf_parents_len) return error.CorruptPayload;
            }
        }
    }
    if (uf_displaced_len > 0) {
        try db.uf.displaced.resize(allocator, uf_displaced_len);
        try readSliceU32Bulk(r, db.uf.displaced.items);
        for (db.uf.displaced.items) |d| {
            if (d >= uf_parents_len) return error.CorruptPayload;
        }
    }

    try db.tables.ensureTotalCapacity(allocator, hdr.num_tables);
    try db.owned_table_names.ensureTotalCapacity(allocator, hdr.num_tables);

    var actual_live_total: u64 = 0;
    for (0..hdr.num_tables) |_| {
        const name_len = try r.readInt(u32);
        if (name_len > r.remaining()) return error.TruncatedSnapshot;
        const name_src = try r.readBytes(name_len);
        const arity = try r.readByte();
        const n_keys = try r.readByte();
        const eq_sort_mask = try r.readInt(u16);
        const merge_tag = try r.readByte();
        _ = try r.readBytes(3); // reserved padding

        if (arity == 0 or arity > rel_mod.max_arity or n_keys == 0 or n_keys > arity) return error.CorruptPayload;
        const merge_policy = try decodeMergePolicy(merge_tag);

        const num_rows = try r.readInt(u32);
        const live_rows = try r.readInt(u32);
        const subsumed_rows = try r.readInt(u32);
        const rebuild_cursor = try r.readInt(u32);
        if (live_rows > num_rows or subsumed_rows > live_rows) return error.CorruptPayload;
        if (rebuild_cursor > uf_displaced_len) return error.CorruptPayload;

        const ep_len = try r.readInt(u32);
        const alive_words = try r.readInt(u32);
        const sub_words = try r.readInt(u32);
        const expected_alive_words: u32 = (num_rows + 63) >> 6;
        if (ep_len == 0 or alive_words != expected_alive_words or sub_words > alive_words) return error.CorruptPayload;
        if (subsumed_rows > 0 and sub_words == 0) return error.CorruptPayload;

        const owned_name = try allocator.dupe(u8, name_src);
        errdefer allocator.free(owned_name);

        var tbl = rel_mod.Relation{
            .spec = .{
                .name = owned_name,
                .arity = arity,
                .n_keys = n_keys,
                .eq_sort_mask = eq_sort_mask,
                .merge = merge_policy,
            },
            .num_rows = num_rows,
            .live_rows = live_rows,
            .subsumed_rows = subsumed_rows,
            .rebuild_cursor = rebuild_cursor,
            .version = 1,
        };
        errdefer tbl.deinit(allocator);

        if (@as(usize, ep_len) > r.remaining() / 4) return error.TruncatedSnapshot;
        try tbl.epoch_offsets.resize(allocator, ep_len);
        try readSliceU32Bulk(r, tbl.epoch_offsets.items);
        if (tbl.epoch_offsets.items[0] != 0) return error.CorruptPayload;
        for (1..ep_len) |ei| {
            if (tbl.epoch_offsets.items[ei] < tbl.epoch_offsets.items[ei - 1] or tbl.epoch_offsets.items[ei] > num_rows) {
                return error.CorruptPayload;
            }
        }

        if (alive_words > 0) {
            if (@as(usize, alive_words) > r.remaining() / 8) return error.TruncatedSnapshot;
            try tbl.alive_bits.resize(allocator, alive_words);
            try readSliceU64Bulk(r, tbl.alive_bits.items);
            var pop: u64 = 0;
            for (tbl.alive_bits.items, 0..) |w, wi| {
                const masked = if (wi + 1 == alive_words and (num_rows & 63) != 0)
                    w & ((@as(u64, 1) << @as(u6, @intCast(num_rows & 63))) - 1)
                else
                    w;
                if (masked != w) return error.CorruptPayload;
                pop += @popCount(masked);
            }
            if (pop != live_rows) return error.CorruptPayload;
        }

        if (sub_words > 0) {
            if (@as(usize, sub_words) > r.remaining() / 8) return error.TruncatedSnapshot;
            try tbl.subsumed_bits.resize(allocator, sub_words);
            try readSliceU64Bulk(r, tbl.subsumed_bits.items);
            var pop: u64 = 0;
            for (tbl.subsumed_bits.items, 0..) |w, wi| {
                const masked = if (wi + 1 == alive_words and (num_rows & 63) != 0)
                    w & ((@as(u64, 1) << @as(u6, @intCast(num_rows & 63))) - 1)
                else
                    w;
                if (masked != w) return error.CorruptPayload;
                pop += @popCount(masked);
            }
            if (pop != subsumed_rows) return error.CorruptPayload;
        }

        for (0..arity) |c| {
            if (@as(usize, num_rows) > r.remaining() / 4) return error.TruncatedSnapshot;
            try tbl.cols[c].resize(allocator, num_rows);
            try readSliceU32Bulk(r, tbl.cols[c].items);
        }

        try tbl.rebuildKeyIndex(allocator);
        db.owned_table_names.appendAssumeCapacity(owned_name);
        db.tables.appendAssumeCapacity(tbl);
        actual_live_total += live_rows;
    }

    if (@min(actual_live_total, std.math.maxInt(u32)) != hdr.total_rows) return error.CorruptPayload;
    return db;
}

/// Zero-deserialization-spike loader restoring a `relational.Database` from a
/// verified `EGRPH03` snapshot with exact table specs, semilattice merge policies,
/// union-find chains, epochs, subsumption bitsets, and single-pass key indices.
pub fn loadDatabaseSnapshot(allocator: Allocator, bytes: []const u8) SnapshotError!rel_mod.Database {
    if (bytes.len >= 8 and std.mem.eql(u8, bytes[0..8], &compressed_magic_bytes)) {
        return loadDatabaseSnapshotEgrph05(allocator, bytes);
    }
    const hdr = try verifyDatabaseSnapshot(bytes);
    const payload_end = bytes.len - checksum_size;
    var r = ByteReader{ .data = bytes[header_size..payload_end] };
    var db = try loadDbPayloadFromReader(allocator, &r, hdr);
    errdefer db.deinit();
    if (r.remaining() != hdr.eg_bytes_len) return error.CorruptPayload;
    return db;
}

/// Loads both the embedded `EGraph` (`EGRPH01`) and `relational.Database` (`EGRPH03`)
/// from a verified unified `EGRPH03` snapshot.
pub fn loadUnifiedSnapshot(
    comptime Language: type,
    comptime Analysis: type,
    allocator: Allocator,
    bytes: []const u8,
    analysis_state: Analysis,
) SnapshotError!struct { egraph: egraph_mod.EGraph(Language, Analysis), db: rel_mod.Database } {
    const hdr = try verifyDatabaseSnapshot(bytes);
    if ((hdr.flags & flag_unified_has_egraph) == 0 or hdr.eg_bytes_len == 0) return error.CorruptPayload;
    const payload_end = bytes.len - checksum_size;
    var r = ByteReader{ .data = bytes[header_size..payload_end] };
    var db = try loadDbPayloadFromReader(allocator, &r, hdr);
    errdefer db.deinit();
    if (r.remaining() != hdr.eg_bytes_len) return error.CorruptPayload;
    const eg_slice = try r.readBytes(hdr.eg_bytes_len);
    var eg = try loadSnapshotWithAnalysisAndCodec(Language, Analysis, DefaultCodec(Language), allocator, analysis_state, eg_slice);
    errdefer eg.deinit();
    return .{ .egraph = eg, .db = db };
}

// ============================================================================
// G23 (`v1.7.0`): Subsumption-Aware Compact Persistent `EGRPH04` Delta-Snapshots
// ============================================================================

/// Options controlling `EGRPH04` binary delta-snapshot emission.
pub const DeltaSnapshotOptions = struct {
    /// When true, newly appended rows that are already marked subsumed are omitted
    /// from the delta patch — shrinking build-cache patches on saturated compiler tables!
    omit_subsumed_rows: bool = false,
};

/// Result telemetry returned by `applyDatabaseDeltaSnapshot`.
pub const DeltaApplyStats = struct {
    rows_added: usize = 0,
    rows_deleted: usize = 0,
    rows_subsumed: usize = 0,
    val_updates: usize = 0,
    uf_merges_applied: usize = 0,
    new_tables_added: usize = 0,
    subsumed_omitted_in_patch: bool = false,
};

/// Lightweight baseline metadata captured from an `EGRPH03` snapshot + live `Database`
/// so subsequent mutations can be emitted as compact O(delta) `EGRPH04` binary patches
/// chained via SHA-256 (`base_sha256` + trailing `delta_sha256`).
pub const DeltaBaseMarker = struct {
    pub const TableBase = struct {
        num_rows: u32,
        arity: u8,
        n_keys: u8,
        /// Snapshot of base alive/subsumed bitwords & non-key value columns for detecting
        /// exact deletions, subsumptions, and semilattice `:merge` updates on pre-base rows!
        alive_bits: []u64 = &.{},
        subsumed_bits: []u64 = &.{},
        val_cols: [rel_mod.max_arity][]u32 = [_][]u32{&.{}} ** rel_mod.max_arity,

        fn deinit(self: *TableBase, allocator: Allocator) void {
            if (self.alive_bits.len > 0) allocator.free(self.alive_bits);
            if (self.subsumed_bits.len > 0) allocator.free(self.subsumed_bits);
            for (self.val_cols) |vc| if (vc.len > 0) allocator.free(vc);
        }
    };

    base_sha256: [checksum_size]u8,
    base_uf_len: u32,
    base_uf_displaced_len: u32,
    tables: []TableBase = &.{},

    pub fn deinit(self: *DeltaBaseMarker, allocator: Allocator) void {
        for (self.tables) |*t| t.deinit(allocator);
        if (self.tables.len > 0) allocator.free(self.tables);
        self.* = undefined;
    }
};

/// Captures a `DeltaBaseMarker` tied cryptographically to `base_egrph03_bytes` (verifying
/// its `EGRPH03` SHA-256 digest!) and the matching baseline state of `db`.
pub fn captureDeltaBase(
    allocator: Allocator,
    db: *const rel_mod.Database,
    base_bytes: []const u8,
) SnapshotError!DeltaBaseMarker {
    var base_sha: [checksum_size]u8 = undefined;
    if (base_bytes.len >= 8 and std.mem.eql(u8, base_bytes[0..8], &delta_magic_bytes)) {
        const dhdr = try verifyDatabaseDeltaSnapshot(base_bytes);
        if (@as(usize, dhdr.num_base_tables) + @as(usize, dhdr.num_new_tables) != db.tables.items.len) {
            return error.BaseChecksumMismatch;
        }
        base_sha = dhdr.sha256;
    } else {
        const hdr = try verifyDatabaseSnapshot(base_bytes);
        if (hdr.num_tables != db.tables.items.len or hdr.uf_len != db.uf.parents.items.len) {
            return error.BaseChecksumMismatch;
        }
        base_sha = hdr.sha256;
    }
    const n = db.tables.items.len;
    const tbuf: []DeltaBaseMarker.TableBase = if (n > 0) try allocator.alloc(DeltaBaseMarker.TableBase, n) else &.{};
    var built: usize = 0;
    errdefer {
        for (tbuf[0..built]) |*t| t.deinit(allocator);
        if (n > 0) allocator.free(tbuf);
    }

    for (db.tables.items, 0..) |*tbl, ti| {
        const aw = (tbl.num_rows + 63) >> 6;
        var tb = DeltaBaseMarker.TableBase{
            .num_rows = tbl.num_rows,
            .arity = tbl.spec.arity,
            .n_keys = tbl.spec.n_keys,
        };
        errdefer tb.deinit(allocator);
        if (aw > 0) tb.alive_bits = try allocator.dupe(u64, tbl.alive_bits.items[0..aw]);
        const sw: usize = if (tbl.subsumed_rows > 0) @min(tbl.subsumed_bits.items.len, aw) else 0;
        if (sw > 0) tb.subsumed_bits = try allocator.dupe(u64, tbl.subsumed_bits.items[0..sw]);
        var col: usize = tbl.spec.n_keys;
        while (col < tbl.spec.arity) : (col += 1) {
            if (tbl.num_rows > 0) tb.val_cols[col] = try allocator.dupe(u32, tbl.cols[col].items[0..tbl.num_rows]);
        }
        tbuf[ti] = tb;
        built += 1;
    }

    return .{
        .base_sha256 = base_sha,
        .base_uf_len = @intCast(db.uf.parents.items.len),
        .base_uf_displaced_len = @intCast(db.uf.displaced.items.len),
        .tables = tbuf,
    };
}

/// Zero-copy verification of an `EGRPH04` delta-snapshot header and trailing SHA-256 checksum.
pub fn verifyDatabaseDeltaSnapshot(bytes: []const u8) SnapshotError!DeltaSnapshotHeader {
    const delta_hdr_size: usize = header_size + checksum_size; // 32-byte header + 32-byte base_sha256
    if (bytes.len < delta_hdr_size + checksum_size) return error.TruncatedSnapshot;
    if (!std.mem.eql(u8, bytes[0..8], &delta_magic_bytes)) return error.InvalidMagic;

    const payload_end = bytes.len - checksum_size;
    var computed: [checksum_size]u8 = undefined;
    Sha256.hash(bytes[0..payload_end], &computed, .{});
    const stored = bytes[payload_end..bytes.len][0..checksum_size];
    if (!std.crypto.timing_safe.eql([checksum_size]u8, computed, stored.*)) {
        return error.ChecksumMismatch;
    }

    var r = ByteReader{ .data = bytes[8..delta_hdr_size] };
    const version = try r.readInt(u32);
    if (version != delta_format_version) return error.UnsupportedVersion;
    const flags = try r.readInt(u32);
    const num_base_tables = try r.readInt(u32);
    const num_new_tables = try r.readInt(u32);
    const delta_rows_added = try r.readInt(u32);
    const delta_mutations = try r.readInt(u32);
    const base_sha_slice = try r.readBytes(checksum_size);
    var base_sha: [checksum_size]u8 = undefined;
    @memcpy(&base_sha, base_sha_slice);

    return .{
        .version = version,
        .flags = flags,
        .num_base_tables = num_base_tables,
        .num_new_tables = num_new_tables,
        .delta_rows_added = delta_rows_added,
        .delta_mutations = delta_mutations,
        .base_sha256 = base_sha,
        .sha256 = computed,
    };
}

inline fn bitSet(words: []const u64, idx: u32) bool {
    const w = idx >> 6;
    if (w >= words.len) return false;
    return (words[w] & (@as(u64, 1) << @as(u6, @intCast(idx & 63)))) != 0;
}

/// Emits a compact, SHA-256-chained `EGRPH04` binary delta-snapshot capturing ONLY
/// mutations in `db` since `base` (new UF merges, new tables, newly appended live rows
/// with optional subsumption omission, deleted/subsumed pre-base rows, and semilattice
/// value updates on pre-base rows).
pub fn saveDatabaseDeltaSnapshot(
    allocator: Allocator,
    db: *const rel_mod.Database,
    base: *const DeltaBaseMarker,
    opts: DeltaSnapshotOptions,
) SnapshotError![]u8 {
    if (db.tables.items.len < base.tables.len or db.uf.parents.items.len < base.base_uf_len or db.uf.displaced.items.len < base.base_uf_displaced_len) {
        return error.CorruptPayload;
    }

    // Collect compact per-table delta payloads into temporary lists before streaming header + SHA-256.
    const TableDelta = struct {
        added_rows: std.ArrayList(u32) = .empty, // flat row-major tuples (arity * count)
        added_subsumed: std.ArrayList(u8) = .empty, // 0 or 1 per added row
        deleted_ids: std.ArrayList(u32) = .empty,
        subsumed_ids: std.ArrayList(u32) = .empty,
        val_updates: std.ArrayList(u32) = .empty, // triples: (row_id, col_idx, new_val)

        fn deinit(self: *@This(), a: Allocator) void {
            self.added_rows.deinit(a);
            self.added_subsumed.deinit(a);
            self.deleted_ids.deinit(a);
            self.subsumed_ids.deinit(a);
            self.val_updates.deinit(a);
        }
    };

    const nb = base.tables.len;
    const tdeltas: []TableDelta = if (nb > 0) try allocator.alloc(TableDelta, nb) else &.{};
    for (tdeltas) |*td| td.* = .{};
    defer {
        for (tdeltas) |*td| td.deinit(allocator);
        if (nb > 0) allocator.free(tdeltas);
    }

    var total_added: u32 = 0;
    var total_muts: u32 = 0;

    for (0..nb) |ti| {
        const tbl = &db.tables.items[ti];
        const tb = &base.tables[ti];
        if (tbl.num_rows < tb.num_rows or tbl.spec.arity != tb.arity or tbl.spec.n_keys != tb.n_keys) {
            return error.CorruptPayload;
        }
        const td = &tdeltas[ti];

        // 1. Pre-base row mutations (deletes, subsumptions, semilattice value updates).
        var ri: u32 = 0;
        while (ri < tb.num_rows) : (ri += 1) {
            const was_alive = bitSet(tb.alive_bits, ri);
            const is_alive = tbl.isAlive(ri);
            if (was_alive and !is_alive) {
                try td.deleted_ids.append(allocator, ri);
                total_muts +|= 1;
                continue;
            }
            if (is_alive) {
                const was_sub = bitSet(tb.subsumed_bits, ri);
                const is_sub = tbl.isSubsumed(ri);
                if (!was_sub and is_sub) {
                    try td.subsumed_ids.append(allocator, ri);
                    total_muts +|= 1;
                }
                var col: usize = tb.n_keys;
                while (col < tb.arity) : (col += 1) {
                    const new_v = tbl.cols[col].items[ri];
                    if (new_v != tb.val_cols[col][ri]) {
                        try td.val_updates.append(allocator, ri);
                        try td.val_updates.append(allocator, @intCast(col));
                        try td.val_updates.append(allocator, new_v);
                        total_muts +|= 1;
                    }
                }
            }
        }

        // 2. Newly appended rows beyond `tb.num_rows` (omitting dead rows & optionally subsumed rows!).
        ri = tb.num_rows;
        while (ri < tbl.num_rows) : (ri += 1) {
            if (!tbl.isAlive(ri)) continue;
            const is_sub = tbl.isSubsumed(ri);
            if (opts.omit_subsumed_rows and is_sub) continue;
            for (0..tbl.spec.arity) |c| {
                try td.added_rows.append(allocator, tbl.cols[c].items[ri]);
            }
            try td.added_subsumed.append(allocator, if (is_sub) 1 else 0);
            total_added +|= 1;
        }
    }

    // Count new tables & check merge policy serializability.
    const num_new_tables: u32 = @intCast(db.tables.items.len - nb);
    for (db.tables.items[nb..]) |*nt| {
        _ = try encodeMergePolicy(nt.spec.merge);
        total_added +|= nt.live_rows;
    }

    const new_uf_merges: u32 = @intCast(db.uf.displaced.items.len - base.base_uf_displaced_len);
    total_muts +|= new_uf_merges;

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    var hs = StreamingHashSink(ArrayListSink){ .sink = .{ .allocator = allocator, .buf = &buf } };

    const flags: u32 = if (opts.omit_subsumed_rows) flag_delta_omit_subsumed else 0;
    try hs.writeBytes(&delta_magic_bytes);
    try hs.writeInt(u32, delta_format_version);
    try hs.writeInt(u32, flags);
    try hs.writeInt(u32, @intCast(nb));
    try hs.writeInt(u32, num_new_tables);
    try hs.writeInt(u32, total_added);
    try hs.writeInt(u32, total_muts);
    try hs.writeBytes(&base.base_sha256);

    // Payload Section A: UF growth (`new_uf_len`, new `displaced` -> `(child, new_parent)` pairs!).
    try hs.writeInt(u64, db.epoch);
    try hs.writeInt(u32, @intCast(db.uf.parents.items.len));
    try hs.writeInt(u32, new_uf_merges);
    for (db.uf.displaced.items[base.base_uf_displaced_len..]) |child| {
        try hs.writeInt(u32, child);
        try hs.writeInt(u32, db.uf.find(child));
    }

    // Payload Section B: Per-base-table compact deltas.
    for (0..nb) |ti| {
        const td = &tdeltas[ti];
        try hs.writeInt(u32, @intCast(td.added_subsumed.items.len));
        try hs.writeSliceU32(td.added_rows.items);
        if (td.added_subsumed.items.len > 0) try hs.writeBytes(td.added_subsumed.items);

        try hs.writeInt(u32, @intCast(td.deleted_ids.items.len));
        try hs.writeSliceU32(td.deleted_ids.items);

        try hs.writeInt(u32, @intCast(td.subsumed_ids.items.len));
        try hs.writeSliceU32(td.subsumed_ids.items);

        try hs.writeInt(u32, @intCast(td.val_updates.items.len / 3));
        try hs.writeSliceU32(td.val_updates.items);
    }

    // Payload Section C: Any newly created tables beyond `nb`.
    for (db.tables.items[nb..]) |*nt| {
        const mp = try encodeMergePolicy(nt.spec.merge);
        try hs.writeInt(u32, @intCast(nt.spec.name.len));
        try hs.writeBytes(nt.spec.name);
        try hs.writeInt(u8, nt.spec.arity);
        try hs.writeInt(u8, nt.spec.n_keys);
        try hs.writeInt(u16, nt.spec.eq_sort_mask);
        try hs.writeInt(u8, mp);
        var live_kept: u32 = 0;
        var ri: u32 = 0;
        while (ri < nt.num_rows) : (ri += 1) {
            if (!nt.isAlive(ri)) continue;
            if (opts.omit_subsumed_rows and nt.isSubsumed(ri)) continue;
            live_kept += 1;
        }
        try hs.writeInt(u32, live_kept);
        ri = 0;
        while (ri < nt.num_rows) : (ri += 1) {
            if (!nt.isAlive(ri)) continue;
            const sub = nt.isSubsumed(ri);
            if (opts.omit_subsumed_rows and sub) continue;
            for (0..nt.spec.arity) |c| try hs.writeInt(u32, nt.cols[c].items[ri]);
            try hs.writeInt(u8, if (sub) 1 else 0);
        }
    }

    try hs.finishChecksum();
    return buf.toOwnedSlice(allocator);
}

/// Verifies `delta_bytes` (SHA-256 + `base_sha256` chain match against `base_egrph03_bytes`)
/// and applies the `EGRPH04` delta patch in-place onto `db` in O(delta) time!
pub fn applyDatabaseDeltaSnapshot(
    allocator: Allocator,
    db: *rel_mod.Database,
    prev_snapshot_bytes: []const u8,
    delta_bytes: []const u8,
) SnapshotError!DeltaApplyStats {
    const prev_sha: [checksum_size]u8 = if (prev_snapshot_bytes.len >= 8 and std.mem.eql(u8, prev_snapshot_bytes[0..8], &delta_magic_bytes))
        (try verifyDatabaseDeltaSnapshot(prev_snapshot_bytes)).sha256
    else
        (try verifyDatabaseSnapshot(prev_snapshot_bytes)).sha256;
    const dhdr = try verifyDatabaseDeltaSnapshot(delta_bytes);
    if (!std.crypto.timing_safe.eql([checksum_size]u8, prev_sha, dhdr.base_sha256)) {
        return error.BaseChecksumMismatch;
    }
    if (db.tables.items.len != dhdr.num_base_tables) return error.BaseChecksumMismatch;

    const delta_hdr_size: usize = header_size + checksum_size;
    const payload_end = delta_bytes.len - checksum_size;
    var r = ByteReader{ .data = delta_bytes[delta_hdr_size..payload_end] };

    var stats = DeltaApplyStats{
        .subsumed_omitted_in_patch = (dhdr.flags & flag_delta_omit_subsumed) != 0,
    };

    // Section A: UF growth & merges
    const target_epoch = try r.readInt(u64);
    const target_uf_len = try r.readInt(u32);
    const n_merges = try r.readInt(u32);
    if (target_uf_len < db.uf.parents.items.len) return error.CorruptPayload;
    while (db.uf.parents.items.len < target_uf_len) {
        _ = try db.makeId();
    }
    for (0..n_merges) |_| {
        const ch = try r.readInt(u32);
        const pa = try r.readInt(u32);
        if (ch >= target_uf_len or pa >= target_uf_len) return error.CorruptPayload;
        if (try db.union_(ch, pa)) stats.uf_merges_applied += 1;
    }

    // Section B: Per-base-table deltas
    var row_buf: [rel_mod.max_arity]rel_mod.Value = undefined;
    for (0..dhdr.num_base_tables) |ti| {
        const tid = rel_mod.TableId.fromIndex(ti);
        const arity = db.getTable(tid).spec.arity;

        const n_added = try r.readInt(u32);
        if (@as(usize, n_added) * (@as(usize, arity) * 4 + 1) > r.remaining()) return error.TruncatedSnapshot;
        const added_vals: []u32 = if (n_added > 0) try allocator.alloc(u32, @as(usize, n_added) * arity) else &.{};
        defer if (n_added > 0) allocator.free(added_vals);
        if (n_added > 0) try readSliceU32Bulk(&r, added_vals);
        const added_subs = if (n_added > 0) try r.readBytes(n_added) else &[_]u8{};

        const n_del = try r.readInt(u32);
        if (@as(usize, n_del) > r.remaining() / 4) return error.TruncatedSnapshot;
        for (0..n_del) |_| {
            const rid = try r.readInt(u32);
            if (rid >= db.getTable(tid).num_rows) return error.CorruptPayload;
            if (db.deleteRow(tid, rid)) stats.rows_deleted += 1;
        }

        const n_sub = try r.readInt(u32);
        if (@as(usize, n_sub) > r.remaining() / 4) return error.TruncatedSnapshot;
        for (0..n_sub) |_| {
            const rid = try r.readInt(u32);
            if (rid >= db.getTable(tid).num_rows) return error.CorruptPayload;
            if (try db.subsumeRow(tid, rid)) stats.rows_subsumed += 1;
        }

        const n_vu = try r.readInt(u32);
        if (@as(usize, n_vu) > r.remaining() / 12) return error.TruncatedSnapshot;
        for (0..n_vu) |_| {
            const rid = try r.readInt(u32);
            const col = try r.readInt(u32);
            const val = try r.readInt(u32);
            const tbl = &db.tables.items[ti];
            if (rid >= tbl.num_rows or col < tbl.spec.n_keys or col >= tbl.spec.arity) return error.CorruptPayload;
            tbl.cols[col].items[rid] = val;
            tbl.version +|= 1;
            stats.val_updates += 1;
        }

        for (0..n_added) |ai| {
            const base_off = ai * arity;
            @memcpy(row_buf[0..arity], added_vals[base_off .. base_off + arity]);
            _ = try db.insert(tid, row_buf[0..arity]);
            if (added_subs[ai] != 0) {
                const n_keys = db.getTable(tid).spec.n_keys;
                _ = try db.subsumeKey(tid, row_buf[0..n_keys]);
            }
            stats.rows_added += 1;
        }
    }

    // Section C: Newly added tables
    for (0..dhdr.num_new_tables) |_| {
        const name_len = try r.readInt(u32);
        const name_src = try r.readBytes(name_len);
        const arity = try r.readInt(u8);
        const n_keys = try r.readInt(u8);
        const eq_mask = try r.readInt(u16);
        const mp = try decodeMergePolicy(try r.readInt(u8));
        if (arity == 0 or arity > rel_mod.max_arity or n_keys > arity) return error.CorruptPayload;

        const owned_name = try db.allocator.dupe(u8, name_src);
        errdefer db.allocator.free(owned_name);
        try db.owned_table_names.append(db.allocator, owned_name);
        const tid = try db.addTable(.{
            .name = owned_name,
            .arity = arity,
            .n_keys = n_keys,
            .eq_sort_mask = eq_mask,
            .merge = mp,
        });
        stats.new_tables_added += 1;

        const n_rows = try r.readInt(u32);
        for (0..n_rows) |_| {
            for (0..arity) |c| row_buf[c] = try r.readInt(u32);
            const is_sub = try r.readInt(u8);
            _ = try db.insert(tid, row_buf[0..arity]);
            if (is_sub != 0) _ = try db.subsumeKey(tid, row_buf[0..n_keys]);
            stats.rows_added += 1;
        }
    }

    if (r.remaining() != 0) return error.CorruptPayload;
    _ = try db.rebuild();
    if (target_epoch > db.epoch) {
        while (db.epoch < target_epoch) try db.advanceEpoch();
    }
    return stats;
}

/// Convenience 1-liner: verifies and loads `base_egrph03_bytes`, verifies the SHA-256
/// chain of `delta_bytes`, and applies the `EGRPH04` delta patch cleanly!
pub fn loadDatabaseWithDelta(
    allocator: Allocator,
    base_egrph03_bytes: []const u8,
    delta_bytes: []const u8,
) SnapshotError!rel_mod.Database {
    var db = try loadDatabaseSnapshot(allocator, base_egrph03_bytes);
    errdefer db.deinit();
    _ = try applyDatabaseDeltaSnapshot(allocator, &db, base_egrph03_bytes, delta_bytes);
    return db;
}

// ============================================================================
// G28 (`v2.2.0`): Compressed Columnar Bit-Packed / Dictionary / RLE `EGRPH05`
// ============================================================================

pub inline fn unpackBitsFromBytes(bytes: []const u8, data_off: usize, row: usize, bw: u8) u32 {
    if (bw == 0) return 0;
    const bit_pos = row * @as(usize, bw);
    const w_idx = bit_pos >> 6;
    const shift: u6 = @intCast(bit_pos & 63);
    const off = data_off + w_idx * 8;
    const w0 = std.mem.readInt(u64, bytes[off..][0..8], .little);
    const mask: u64 = if (bw == 32) 0xFFFF_FFFF else (@as(u64, 1) << @as(u6, @intCast(bw))) - 1;
    const rem: usize = 64 - @as(usize, shift);
    if (rem >= bw) {
        return @truncate((w0 >> shift) & mask);
    }
    const w1 = std.mem.readInt(u64, bytes[off + 8 ..][0..8], .little);
    const combined = (w0 >> shift) | (w1 << @as(u6, @intCast(rem)));
    return @truncate(combined & mask);
}

const ColPlan = struct {
    enc: ColEncoding,
    bw: u8,
    dict_len: u16,
    meta_u32: u32, // base_val (bitpacked) or num_runs (rle_sorted)
    payload_bytes: usize,
    dict_vals: [256]u32 = undefined,
};

fn planColumnEncoding(vals: []const u32) ColPlan {
    const n = vals.len;
    if (n == 0) {
        return .{ .enc = .raw_u32, .bw = 32, .dict_len = 0, .meta_u32 = 0, .payload_bytes = 0 };
    }
    const raw_bytes = n * 4;
    var min_v: u32 = vals[0];
    var max_v: u32 = vals[0];
    var mono = true;
    var num_runs: u32 = 1;
    var prev = vals[0];

    // Zero-alloc stack dictionary tracker (up to 256 distinct values).
    var dict_vals: [256]u32 = undefined;
    var dict_len: usize = 1;
    var dict_ok = true;
    dict_vals[0] = vals[0];
    // Tiny 512-slot open-addressed index on stack for O(1) distinct lookup!
    var dict_ht: [512]u16 = .{0xFFFF} ** 512;
    dict_ht[(vals[0] *% 2654435761) >> 23] = 0;

    for (vals[1..]) |v| {
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
        if (v < prev) mono = false;
        if (v != prev) {
            num_runs +|= 1;
            prev = v;
        }
        if (dict_ok) {
            var slot: usize = (v *% 2654435761) >> 23;
            while (true) : (slot = (slot + 1) & 511) {
                const idx = dict_ht[slot];
                if (idx == 0xFFFF) {
                    if (dict_len < 256) {
                        dict_ht[slot] = @intCast(dict_len);
                        dict_vals[dict_len] = v;
                        dict_len += 1;
                    } else {
                        dict_ok = false;
                    }
                    break;
                }
                if (dict_vals[idx] == v) break;
            }
        }
    }

    // 1. Candidate: FoR fixed-width bitpacking
    const span = max_v - min_v;
    const for_bw: u8 = if (span == 0) 0 else @intCast(32 - @clz(span));
    const for_words: usize = if (for_bw == 0) 0 else ((n * @as(usize, for_bw) + 63) / 64);
    const for_bytes: usize = for_words * 8;

    var best = ColPlan{
        .enc = if (for_bw < 32 and for_bytes < raw_bytes) .bitpacked else .raw_u32,
        .bw = if (for_bw < 32 and for_bytes < raw_bytes) for_bw else 32,
        .dict_len = 0,
        .meta_u32 = if (for_bw < 32 and for_bytes < raw_bytes) min_v else 0,
        .payload_bytes = if (for_bw < 32 and for_bytes < raw_bytes) for_bytes else raw_bytes,
    };

    // 2. Candidate: Dictionary + bitpacked sorted codes (beats FoR on sparse wide-range domains!)
    if (dict_ok and dict_len >= 2 and dict_len <= 256) {
        const code_bw: u8 = @intCast(32 - @clz(@as(u32, @intCast(dict_len - 1))));
        const code_words: usize = (n * @as(usize, code_bw) + 63) / 64;
        const dict_bytes: usize = dict_len * 4 + code_words * 8;
        if (dict_bytes < best.payload_bytes) {
            std.mem.sort(u32, dict_vals[0..dict_len], {}, std.sort.asc(u32));
            best = .{
                .enc = .dict_bitpacked,
                .bw = code_bw,
                .dict_len = @intCast(dict_len),
                .meta_u32 = 0,
                .payload_bytes = dict_bytes,
                .dict_vals = dict_vals,
            };
        }
    }

    // 3. Candidate: Sorted RLE (`(val: u32, end_row_excl: u32)` per run!)
    if (mono and num_runs > 0) {
        const rle_bytes: usize = @as(usize, num_runs) * 8;
        if (rle_bytes < best.payload_bytes) {
            best = .{
                .enc = .rle_sorted,
                .bw = 0,
                .dict_len = 0,
                .meta_u32 = num_runs,
                .payload_bytes = rle_bytes,
            };
        }
    }

    return best;
}

/// Saves a `relational.Database` into the G28 (`v2.2.0`) compressed columnar `EGRPH05`
/// format (auto-selecting per-column FoR bit-packing, sorted dictionary+bitpack, or sorted RLE,
/// with optional parallel Merkle-SHA-256 integrity across `opts.pool`!).
pub noinline fn saveDatabaseSnapshotEgrph05(
    allocator: Allocator,
    db: *const rel_mod.Database,
    opts: Egrph05Options,
) SnapshotError![]u8 {
    for (db.tables.items) |*tbl| {
        if (tbl.spec.merge == .custom) return error.UnsupportedCustomMerge;
    }

    var total_rows: u32 = 0;
    for (db.tables.items) |*tbl| total_rows +|= @intCast(tbl.live_rows);

    const n_tables = db.tables.items.len;
    const col_plans = try allocator.alloc([rel_mod.max_arity]ColPlan, n_tables);
    defer allocator.free(col_plans);

    const emit_zm = opts.zonemaps;
    const emit_syms = opts.symbols.len > 0;
    var sym_text_bytes: usize = 0;
    for (opts.symbols) |s| sym_text_bytes += s.len;

    // Pre-plan every column & compute exact total byte size for ONE single allocation!
    var payload_len: usize = 8 + 4 + db.uf.parents.items.len * 4 + 4 + db.uf.displaced.items.len * 4;
    for (db.tables.items, 0..) |*tbl, ti| {
        const n = tbl.num_rows;
        const num_zones: usize = if (emit_zm) ((n + v5_zone_rows - 1) / v5_zone_rows) else 0;
        const all_alive = (tbl.live_rows == n);
        const alive_w: usize = if (all_alive) 0 else tbl.alive_bits.items.len;
        const sub_w: usize = if (tbl.subsumed_rows == 0) 0 else tbl.subsumed_bits.items.len;
        payload_len += 4 + tbl.spec.name.len + 8 + 16 + 12 + tbl.epoch_offsets.items.len * 4 + alive_w * 8 + sub_w * 8;
        for (0..tbl.spec.arity) |c| {
            const p = planColumnEncoding(tbl.cols[c].items[0..n]);
            col_plans[ti][c] = p;
            payload_len += 12 + p.payload_bytes + num_zones * 8;
        }
    }
    if (emit_syms) {
        payload_len += 4 + (opts.symbols.len + 1) * 4 + sym_text_bytes;
    }

    const total_len = header_size + payload_len + checksum_size;
    const out = try allocator.alloc(u8, total_len);
    errdefer allocator.free(out);

    var flags: u32 = flag_unified_has_db;
    if (opts.merkle_sha256) flags |= flag_unified_merkle_sha256;
    if (emit_zm) flags |= flag_unified_v5_zonemaps;
    if (emit_syms) flags |= flag_unified_v5_symdict;

    // 32-byte header
    @memcpy(out[0..8], &compressed_magic_bytes);
    std.mem.writeInt(u32, out[8..12], compressed_format_version, .little);
    std.mem.writeInt(u32, out[12..16], flags, .little);
    std.mem.writeInt(u32, out[16..20], @intCast(n_tables), .little);
    std.mem.writeInt(u32, out[20..24], total_rows, .little);
    std.mem.writeInt(u32, out[24..28], @intCast(db.uf.parents.items.len), .little);
    std.mem.writeInt(u32, out[28..32], 0, .little); // eg_bytes_len

    var pos: usize = header_size;
    std.mem.writeInt(u64, out[pos..][0..8], db.epoch, .little);
    pos += 8;
    std.mem.writeInt(u32, out[pos..][0..4], @intCast(db.uf.parents.items.len), .little);
    pos += 4;
    for (db.uf.parents.items) |p| {
        std.mem.writeInt(u32, out[pos..][0..4], p, .little);
        pos += 4;
    }
    std.mem.writeInt(u32, out[pos..][0..4], @intCast(db.uf.displaced.items.len), .little);
    pos += 4;
    for (db.uf.displaced.items) |d| {
        std.mem.writeInt(u32, out[pos..][0..4], d, .little);
        pos += 4;
    }

    for (db.tables.items, 0..) |*tbl, ti| {
        const n = tbl.num_rows;
        std.mem.writeInt(u32, out[pos..][0..4], @intCast(tbl.spec.name.len), .little);
        pos += 4;
        @memcpy(out[pos .. pos + tbl.spec.name.len], tbl.spec.name);
        pos += tbl.spec.name.len;

        out[pos] = tbl.spec.arity;
        out[pos + 1] = tbl.spec.n_keys;
        std.mem.writeInt(u16, out[pos + 2 ..][0..2], tbl.spec.eq_sort_mask, .little);
        out[pos + 4] = encodeMergePolicy(tbl.spec.merge) catch return error.UnsupportedCustomMerge;
        out[pos + 5] = 0;
        out[pos + 6] = 0;
        out[pos + 7] = 0;
        pos += 8;

        std.mem.writeInt(u32, out[pos..][0..4], n, .little);
        std.mem.writeInt(u32, out[pos + 4 ..][0..4], @intCast(tbl.live_rows), .little);
        std.mem.writeInt(u32, out[pos + 8 ..][0..4], @intCast(tbl.subsumed_rows), .little);
        std.mem.writeInt(u32, out[pos + 12 ..][0..4], @intCast(tbl.rebuild_cursor), .little);
        pos += 16;

        const all_alive = (tbl.live_rows == n);
        const alive_w: usize = if (all_alive) 0 else tbl.alive_bits.items.len;
        const sub_w: usize = if (tbl.subsumed_rows == 0) 0 else tbl.subsumed_bits.items.len;
        std.mem.writeInt(u32, out[pos..][0..4], @intCast(tbl.epoch_offsets.items.len), .little);
        std.mem.writeInt(u32, out[pos + 4 ..][0..4], @intCast(alive_w), .little);
        std.mem.writeInt(u32, out[pos + 8 ..][0..4], @intCast(sub_w), .little);
        pos += 12;

        for (tbl.epoch_offsets.items) |ep| {
            std.mem.writeInt(u32, out[pos..][0..4], ep, .little);
            pos += 4;
        }
        if (alive_w > 0) {
            for (tbl.alive_bits.items) |w| {
                std.mem.writeInt(u64, out[pos..][0..8], w, .little);
                pos += 8;
            }
        }
        if (sub_w > 0) {
            for (tbl.subsumed_bits.items) |w| {
                std.mem.writeInt(u64, out[pos..][0..8], w, .little);
                pos += 8;
            }
        }

        // Encode each column according to `col_plans[ti][c]` + per-64K-row Zone-Maps (concurrently across `opts.pool`!).
        const num_zones: usize = if (emit_zm) ((n + v5_zone_rows - 1) / v5_zone_rows) else 0;
        const ColJob = struct {
            dst: []u8,
            zm_dst: []u8,
            vals: []const u32,
            plan: *const ColPlan,
        };
        var jobs: [rel_mod.max_arity]ColJob = undefined;
        const ar = tbl.spec.arity;
        for (0..ar) |c| {
            const p = &col_plans[ti][c];
            out[pos] = @intFromEnum(p.enc);
            out[pos + 1] = p.bw;
            std.mem.writeInt(u16, out[pos + 2 ..][0..2], p.dict_len, .little);
            std.mem.writeInt(u32, out[pos + 4 ..][0..4], p.meta_u32, .little);
            std.mem.writeInt(u32, out[pos + 8 ..][0..4], @intCast(p.payload_bytes), .little);
            pos += 12;
            const col_dst = out[pos .. pos + p.payload_bytes];
            pos += p.payload_bytes;
            const zm_bytes = num_zones * 8;
            const zm_dst = out[pos .. pos + zm_bytes];
            pos += zm_bytes;
            jobs[c] = .{
                .dst = col_dst,
                .zm_dst = zm_dst,
                .vals = tbl.cols[c].items[0..n],
                .plan = p,
            };
        }
        const encodeOne = struct {
            fn go(job: ColJob) void {
                const p = job.plan;
                const vals = job.vals;
                var off: usize = 0;
                switch (p.enc) {
                    .raw_u32 => {
                        for (vals) |v| {
                            std.mem.writeInt(u32, job.dst[off..][0..4], v, .little);
                            off += 4;
                        }
                    },
                    .bitpacked => {
                        if (p.payload_bytes > 0) {
                            const base_v = p.meta_u32;
                            const bw: u7 = @intCast(p.bw);
                            var acc: u64 = 0;
                            var bits: u7 = 0;
                            for (vals) |v| {
                                const d: u64 = v - base_v;
                                acc |= d << @as(u6, @intCast(bits));
                                bits += bw;
                                if (bits >= 64) {
                                    std.mem.writeInt(u64, job.dst[off..][0..8], acc, .little);
                                    off += 8;
                                    bits -= 64;
                                    acc = if (bits == 0) 0 else d >> @as(u6, @intCast(bw - bits));
                                }
                            }
                            if (bits > 0) {
                                std.mem.writeInt(u64, job.dst[off..][0..8], acc, .little);
                                off += 8;
                            }
                        }
                    },
                    .dict_bitpacked => {
                        const dl: usize = p.dict_len;
                        for (p.dict_vals[0..dl]) |dv| {
                            std.mem.writeInt(u32, job.dst[off..][0..4], dv, .little);
                            off += 4;
                        }
                        const code_bytes = p.payload_bytes - dl * 4;
                        if (code_bytes > 0) {
                            var ht_k: [512]u32 = .{0} ** 512;
                            var ht_v: [512]u16 = .{0xFFFF} ** 512;
                            for (p.dict_vals[0..dl], 0..) |dv, ci| {
                                var sl: usize = (dv *% 2654435761) >> 23;
                                while (ht_v[sl] != 0xFFFF) : (sl = (sl + 1) & 511) {}
                                ht_k[sl] = dv;
                                ht_v[sl] = @intCast(ci);
                            }
                            const bw: u7 = @intCast(p.bw);
                            var acc: u64 = 0;
                            var bits: u7 = 0;
                            for (vals) |v| {
                                var sl: usize = (v *% 2654435761) >> 23;
                                while (ht_k[sl] != v) : (sl = (sl + 1) & 511) {}
                                const d: u64 = ht_v[sl];
                                acc |= d << @as(u6, @intCast(bits));
                                bits += bw;
                                if (bits >= 64) {
                                    std.mem.writeInt(u64, job.dst[off..][0..8], acc, .little);
                                    off += 8;
                                    bits -= 64;
                                    acc = if (bits == 0) 0 else d >> @as(u6, @intCast(bw - bits));
                                }
                            }
                            if (bits > 0) {
                                std.mem.writeInt(u64, job.dst[off..][0..8], acc, .little);
                                off += 8;
                            }
                        }
                    },
                    .rle_sorted => {
                        var run_val = vals[0];
                        for (vals[1..], 1..) |v, ri| {
                            if (v != run_val) {
                                std.mem.writeInt(u32, job.dst[off..][0..4], run_val, .little);
                                std.mem.writeInt(u32, job.dst[off + 4 ..][0..4], @intCast(ri), .little);
                                off += 8;
                                run_val = v;
                            }
                        }
                        std.mem.writeInt(u32, job.dst[off..][0..4], run_val, .little);
                        std.mem.writeInt(u32, job.dst[off + 4 ..][0..4], @intCast(vals.len), .little);
                        off += 8;
                    },
                }
                // G30 (`v2.4.0`): Emit per-64K-row `(zone_min, zone_max)` skip headers in the same pass!
                if (job.zm_dst.len > 0) {
                    var z: usize = 0;
                    var start: usize = 0;
                    while (start < vals.len) : ({
                        start += v5_zone_rows;
                        z += 1;
                    }) {
                        const end = @min(vals.len, start + v5_zone_rows);
                        var zmin: u32 = vals[start];
                        var zmax: u32 = vals[start];
                        for (vals[start + 1 .. end]) |v| {
                            if (v < zmin) zmin = v;
                            if (v > zmax) zmax = v;
                        }
                        std.mem.writeInt(u32, job.zm_dst[z * 8 ..][0..4], zmin, .little);
                        std.mem.writeInt(u32, job.zm_dst[z * 8 + 4 ..][0..4], zmax, .little);
                    }
                }
            }
        }.go;

        if (opts.pool != null and opts.pool.?.num_workers > 1 and ar > 1 and n >= 8192) {
            const Ctx = struct {
                js: []const ColJob,
                next: std.atomic.Value(usize),
            };
            var ctx = Ctx{ .js = jobs[0..ar], .next = std.atomic.Value(usize).init(0) };
            const wfn = struct {
                fn run(raw: *anyopaque, _: usize, _: usize) void {
                    const c: *Ctx = @ptrCast(@alignCast(raw));
                    while (true) {
                        const idx = c.next.fetchAdd(1, .monotonic);
                        if (idx >= c.js.len) break;
                        encodeOne(c.js[idx]);
                    }
                }
            }.run;
            opts.pool.?.dispatch(@ptrCast(&ctx), wfn);
        } else {
            for (jobs[0..ar]) |jb| encodeOne(jb);
        }
    }

    // G30 (`v2.4.0`): Optional persistent UTF-8 String/Symbol Dictionary section
    if (emit_syms) {
        std.mem.writeInt(u32, out[pos..][0..4], @intCast(opts.symbols.len), .little);
        pos += 4;
        var cur_off: u32 = 0;
        std.mem.writeInt(u32, out[pos..][0..4], 0, .little);
        pos += 4;
        for (opts.symbols) |s| {
            cur_off += @intCast(s.len);
            std.mem.writeInt(u32, out[pos..][0..4], cur_off, .little);
            pos += 4;
        }
        for (opts.symbols) |s| {
            @memcpy(out[pos .. pos + s.len], s);
            pos += s.len;
        }
    }

    std.debug.assert(pos == header_size + payload_len);
    const digest = computeUnifiedDigest(out[0..pos], flags, opts.pool);
    @memcpy(out[pos..][0..checksum_size], &digest);
    return out;
}

/// Verifies an `EGRPH05` compressed snapshot's header and SHA-256 / parallel Merkle-SHA-256 checksum!
pub noinline fn verifyDatabaseSnapshotEgrph05(
    bytes: []const u8,
    pool: ?*ParallelPool,
) SnapshotError!UnifiedSnapshotHeader {
    if (bytes.len < header_size + checksum_size) return error.TruncatedSnapshot;
    if (!std.mem.eql(u8, bytes[0..8], &compressed_magic_bytes)) return error.InvalidMagic;

    const version = std.mem.readInt(u32, bytes[8..12], .little);
    if (version != compressed_format_version) return error.UnsupportedVersion;
    const flags = std.mem.readInt(u32, bytes[12..16], .little);

    const payload_end = bytes.len - checksum_size;
    const computed = computeUnifiedDigest(bytes[0..payload_end], flags, pool);
    const stored = bytes[payload_end..][0..checksum_size];
    if (!std.crypto.timing_safe.eql([checksum_size]u8, computed, stored.*)) {
        return error.ChecksumMismatch;
    }

    return .{
        .version = version,
        .flags = flags,
        .num_tables = std.mem.readInt(u32, bytes[16..20], .little),
        .total_rows = std.mem.readInt(u32, bytes[20..24], .little),
        .uf_len = std.mem.readInt(u32, bytes[24..28], .little),
        .eg_bytes_len = std.mem.readInt(u32, bytes[28..32], .little),
        .sha256 = computed,
    };
}

/// Loads a verified `EGRPH05` compressed columnar snapshot back into a live `relational.Database`!
pub noinline fn loadDatabaseSnapshotEgrph05(
    allocator: Allocator,
    bytes: []const u8,
) SnapshotError!rel_mod.Database {
    const hdr = try verifyDatabaseSnapshotEgrph05(bytes, null);
    const payload_end = bytes.len - checksum_size;
    var pos: usize = header_size;

    var db = rel_mod.Database.init(allocator);
    errdefer db.deinit();

    if (pos + 12 > payload_end) return error.TruncatedSnapshot;
    db.epoch = std.mem.readInt(u64, bytes[pos..][0..8], .little);
    pos += 8;
    const uf_len = std.mem.readInt(u32, bytes[pos..][0..4], .little);
    pos += 4;
    if (pos + @as(usize, uf_len) * 4 + 4 > payload_end) return error.TruncatedSnapshot;
    try db.uf.parents.ensureTotalCapacity(allocator, uf_len);
    for (0..uf_len) |_| {
        db.uf.parents.appendAssumeCapacity(std.mem.readInt(u32, bytes[pos..][0..4], .little));
        pos += 4;
    }
    const disp_len = std.mem.readInt(u32, bytes[pos..][0..4], .little);
    pos += 4;
    if (pos + @as(usize, disp_len) * 4 > payload_end) return error.TruncatedSnapshot;
    try db.uf.displaced.ensureTotalCapacity(allocator, disp_len);
    for (0..disp_len) |_| {
        db.uf.displaced.appendAssumeCapacity(std.mem.readInt(u32, bytes[pos..][0..4], .little));
        pos += 4;
    }

    for (0..hdr.num_tables) |_| {
        if (pos + 4 > payload_end) return error.TruncatedSnapshot;
        const name_len = std.mem.readInt(u32, bytes[pos..][0..4], .little);
        pos += 4;
        if (pos + name_len + 8 + 16 + 12 > payload_end) return error.TruncatedSnapshot;
        const name_src = bytes[pos .. pos + name_len];
        pos += name_len;

        const arity = bytes[pos];
        const n_keys = bytes[pos + 1];
        const eq_mask = std.mem.readInt(u16, bytes[pos + 2 ..][0..2], .little);
        const mp = try decodeMergePolicy(bytes[pos + 4]);
        pos += 8;
        if (arity == 0 or arity > rel_mod.max_arity or n_keys > arity) return error.CorruptPayload;

        try db.owned_table_names.ensureUnusedCapacity(allocator, 1);
        const owned_name = try allocator.dupe(u8, name_src);
        db.owned_table_names.appendAssumeCapacity(owned_name);
        const tid = try db.addTable(.{
            .name = owned_name,
            .arity = arity,
            .n_keys = n_keys,
            .eq_sort_mask = eq_mask,
            .merge = mp,
        });
        const tbl = db.getTableMut(tid);

        const num_rows = std.mem.readInt(u32, bytes[pos..][0..4], .little);
        const live_rows = std.mem.readInt(u32, bytes[pos + 4 ..][0..4], .little);
        const sub_rows = std.mem.readInt(u32, bytes[pos + 8 ..][0..4], .little);
        const rebuild_cursor = std.mem.readInt(u32, bytes[pos + 12 ..][0..4], .little);
        pos += 16;

        const ep_len = std.mem.readInt(u32, bytes[pos..][0..4], .little);
        const alive_w = std.mem.readInt(u32, bytes[pos + 4 ..][0..4], .little);
        const sub_w = std.mem.readInt(u32, bytes[pos + 8 ..][0..4], .little);
        pos += 12;

        const meta_bytes = @as(usize, ep_len) * 4 + @as(usize, alive_w) * 8 + @as(usize, sub_w) * 8;
        if (pos + meta_bytes > payload_end) return error.TruncatedSnapshot;

        tbl.num_rows = num_rows;
        tbl.live_rows = live_rows;
        tbl.subsumed_rows = sub_rows;
        tbl.rebuild_cursor = rebuild_cursor;
        tbl.epoch_offsets.clearRetainingCapacity();
        try tbl.epoch_offsets.ensureTotalCapacity(allocator, ep_len);
        for (0..ep_len) |_| {
            tbl.epoch_offsets.appendAssumeCapacity(std.mem.readInt(u32, bytes[pos..][0..4], .little));
            pos += 4;
        }

        const req_words = (@as(usize, num_rows) + 63) / 64;
        try tbl.alive_bits.resize(allocator, req_words);
        if (alive_w == 0) {
            if (live_rows != num_rows) return error.CorruptPayload;
            @memset(tbl.alive_bits.items, ~@as(u64, 0));
            if (num_rows > 0 and (num_rows & 63) != 0) {
                tbl.alive_bits.items[req_words - 1] = (@as(u64, 1) << @as(u6, @intCast(num_rows & 63))) - 1;
            }
        } else {
            if (alive_w != req_words) return error.CorruptPayload;
            for (0..alive_w) |wi| {
                tbl.alive_bits.items[wi] = std.mem.readInt(u64, bytes[pos..][0..8], .little);
                pos += 8;
            }
        }
        if (sub_w == 0) {
            if (sub_rows != 0) return error.CorruptPayload;
            tbl.subsumed_bits.clearRetainingCapacity();
        } else {
            if (sub_w > req_words) return error.CorruptPayload;
            try tbl.subsumed_bits.resize(allocator, sub_w);
            for (0..sub_w) |wi| {
                tbl.subsumed_bits.items[wi] = std.mem.readInt(u64, bytes[pos..][0..8], .little);
                pos += 8;
            }
        }

        const has_zm = (hdr.flags & flag_unified_v5_zonemaps) != 0;
        const zm_bytes: usize = if (has_zm) (((@as(usize, num_rows) + v5_zone_rows - 1) / v5_zone_rows) * 8) else 0;
        for (0..arity) |c| {
            if (pos + 12 > payload_end) return error.TruncatedSnapshot;
            const enc_raw = bytes[pos];
            if (enc_raw > 3) return error.CorruptPayload;
            const enc: ColEncoding = @enumFromInt(enc_raw);
            const bw = bytes[pos + 1];
            const dict_len = std.mem.readInt(u16, bytes[pos + 2 ..][0..2], .little);
            const meta_u32 = std.mem.readInt(u32, bytes[pos + 4 ..][0..4], .little);
            const pay_len = std.mem.readInt(u32, bytes[pos + 8 ..][0..4], .little);
            pos += 12;
            if (pos + pay_len + zm_bytes > payload_end) return error.TruncatedSnapshot;
            const data_off = pos;
            pos += pay_len + zm_bytes;

            try tbl.cols[c].ensureTotalCapacity(allocator, num_rows);
            switch (enc) {
                .raw_u32 => {
                    if (pay_len != @as(usize, num_rows) * 4) return error.CorruptPayload;
                    for (0..num_rows) |ri| {
                        tbl.cols[c].appendAssumeCapacity(std.mem.readInt(u32, bytes[data_off + ri * 4 ..][0..4], .little));
                    }
                },
                .bitpacked => {
                    if (bw > 32) return error.CorruptPayload;
                    const need_bytes: usize = if (bw == 0) 0 else ((@as(usize, num_rows) * @as(usize, bw) + 63) / 64) * 8;
                    if (pay_len != need_bytes) return error.CorruptPayload;
                    for (0..num_rows) |ri| {
                        tbl.cols[c].appendAssumeCapacity(meta_u32 +% unpackBitsFromBytes(bytes, data_off, ri, bw));
                    }
                },
                .dict_bitpacked => {
                    if (dict_len == 0 or dict_len > 256 or bw > 8) return error.CorruptPayload;
                    const dl: usize = dict_len;
                    const code_off = data_off + dl * 4;
                    const need_codes: usize = if (bw == 0) 0 else ((@as(usize, num_rows) * @as(usize, bw) + 63) / 64) * 8;
                    if (pay_len != dl * 4 + need_codes) return error.CorruptPayload;
                    for (0..num_rows) |ri| {
                        const code = unpackBitsFromBytes(bytes, code_off, ri, bw);
                        if (code >= dl) return error.CorruptPayload;
                        tbl.cols[c].appendAssumeCapacity(std.mem.readInt(u32, bytes[data_off + @as(usize, code) * 4 ..][0..4], .little));
                    }
                },
                .rle_sorted => {
                    const num_runs = meta_u32;
                    if (pay_len != @as(usize, num_runs) * 8) return error.CorruptPayload;
                    var cur_row: usize = 0;
                    for (0..num_runs) |ri| {
                        const rv = std.mem.readInt(u32, bytes[data_off + ri * 8 ..][0..4], .little);
                        const end_row = std.mem.readInt(u32, bytes[data_off + ri * 8 + 4 ..][0..4], .little);
                        if (end_row < cur_row or end_row > num_rows) return error.CorruptPayload;
                        while (cur_row < end_row) : (cur_row += 1) {
                            tbl.cols[c].appendAssumeCapacity(rv);
                        }
                    }
                    if (cur_row != num_rows) return error.CorruptPayload;
                },
            }
        }

        try tbl.rebuildKeyIndex(allocator);
    }

    if ((hdr.flags & flag_unified_v5_symdict) != 0) {
        if (pos + 4 > payload_end) return error.TruncatedSnapshot;
        const n_syms: usize = std.mem.readInt(u32, bytes[pos..][0..4], .little);
        pos += 4;
        const offs_bytes = (n_syms + 1) * 4;
        if (pos + offs_bytes > payload_end) return error.TruncatedSnapshot;
        const total_text: usize = std.mem.readInt(u32, bytes[pos + n_syms * 4 ..][0..4], .little);
        pos += offs_bytes;
        if (pos + total_text > payload_end) return error.TruncatedSnapshot;
        pos += total_text;
    }

    if (pos + hdr.eg_bytes_len != payload_end) return error.CorruptPayload;
    return db;
}

/// G29 (`v2.3.0`): Verifies an entire SHA-256-chained `EGRPH05`/`EGRPH03` base + `1..N`
/// `EGRPH04` incremental delta append log, replays every delta in order, and compacts the
/// live result into a single fresh compressed columnar `EGRPH05` snapshot!
pub noinline fn compactDeltaChainToV5(
    allocator: Allocator,
    base_bytes: []const u8,
    delta_chain: []const []const u8,
    opts: Egrph05Options,
) SnapshotError![]u8 {
    var db = try loadDatabaseSnapshot(allocator, base_bytes);
    defer db.deinit();

    var prev = base_bytes;
    for (delta_chain) |delta_bytes| {
        _ = try applyDatabaseDeltaSnapshot(allocator, &db, prev, delta_bytes);
        prev = delta_bytes;
    }

    // Compact tombstones so the fresh EGRPH05 snapshot achieves maximum RLE/bitpack density!
    for (db.tables.items) |*tbl| {
        if (tbl.live_rows < tbl.num_rows) {
            tbl.compact();
        }
    }
    _ = try db.rebuild();
    return saveDatabaseSnapshotEgrph05(allocator, &db, opts);
}
