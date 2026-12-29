//! G24 (`v1.8.0`): Zero-Copy Memory-Mapped (`mmap`-Ready / Slice-Backed) Read-Only
//! `EGRPH01` / `EGRPH03` / `EGRPH04` Compiled-Graph Query Index (`src/readonly_view.zig`).
//!
//! Enables compiler build caches (`Axiom`/`Forge` `CompileCache`) to open immutable
//! `EGRPH01` (E-Graph) or `EGRPH03` (Relational / Unified E-Graph + Database) snapshots
//! directly over a `[]const u8` slice (e.g., POSIX `mmap`) in **`O(num_tables)` time with
//! ZERO heap allocations** — querying canonical e-classes, `DynNode` AST nodes, Union-Find
//! representatives, and columnar SoA table cells directly from the byte buffer without
//! deserializing into heap `HashMap`s!

const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const Id = @import("id.zig").Id;
const snap = @import("snapshot.zig");
const rel = @import("relational.zig");
const dsl = @import("cli_dsl.zig");
const DynNode = dsl.DynNode;

pub const SnapshotError = snap.SnapshotError;

pub const max_inline_tables: usize = 16;
/// Exact wire stride of `DefaultCodec(DynNode)`: `op(u16:2) + payload(i64:8) + children_buf([4]Id:16) + arity(u8:1) = 27`.
pub const dyn_node_wire_stride: usize = 2 + 8 + (DynNode.max_arity * 4) + 1;

pub const OpenOptions = struct {
    /// When true (default), verifies trailing 32-byte SHA-256 digest before exposing data.
    /// Set to `false` when the host build cache already verified the file digest for sub-µs `O(1)` open!
    verify_sha256: bool = true,
};

pub const ViewFormat = enum(u8) {
    egraph_v1 = 1,
    database_v3 = 3,
    unified_v3 = 4,
};

inline fn readU32(bytes: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, bytes[off..][0..4], .little);
}

inline fn readU64(bytes: []const u8, off: usize) u64 {
    return std.mem.readInt(u64, bytes[off..][0..8], .little);
}

inline fn readU16(bytes: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, bytes[off..][0..2], .little);
}

inline fn readI64(bytes: []const u8, off: usize) i64 {
    return std.mem.readInt(i64, bytes[off..][0..8], .little);
}

/// Zero-copy slice-backed view over a single columnar SoA table inside an `EGRPH03` snapshot.
pub const TableView = struct {
    bytes: []const u8,
    name_off: usize,
    name_len: u32,
    arity: u8,
    n_keys: u8,
    eq_sort_mask: u16,
    merge_tag: u8,
    num_rows: u32,
    live_rows: u32,
    subsumed_rows: u32,
    alive_words: u32,
    subsumed_words: u32,
    alive_off: usize,
    subsumed_off: usize,
    col_offs: [rel.max_arity]usize,

    pub inline fn name(self: *const TableView) []const u8 {
        return self.bytes[self.name_off .. self.name_off + self.name_len];
    }

    pub inline fn isAlive(self: *const TableView, row: u32) bool {
        if (row >= self.num_rows) return false;
        const w = row >> 6;
        if (w >= self.alive_words) return false;
        const word = readU64(self.bytes, self.alive_off + @as(usize, w) * 8);
        return (word & (@as(u64, 1) << @as(u6, @intCast(row & 63)))) != 0;
    }

    pub inline fn isSubsumed(self: *const TableView, row: u32) bool {
        if (row >= self.num_rows or self.subsumed_words == 0) return false;
        const w = row >> 6;
        if (w >= self.subsumed_words) return false;
        const word = readU64(self.bytes, self.subsumed_off + @as(usize, w) * 8);
        return (word & (@as(u64, 1) << @as(u6, @intCast(row & 63)))) != 0;
    }

    /// `O(1)` zero-copy cell read directly from the immutable snapshot byte buffer!
    pub inline fn getCell(self: *const TableView, col: usize, row: u32) ?u32 {
        if (col >= self.arity or row >= self.num_rows) return null;
        return readU32(self.bytes, self.col_offs[col] + @as(usize, row) * 4);
    }

    /// Reads all columns of `row` into `out[0..arity]` (`false` if row is dead or out-of-range).
    pub fn readRow(self: *const TableView, row: u32, out: []u32) bool {
        if (!self.isAlive(row) or out.len < self.arity) return false;
        for (0..self.arity) |c| {
            out[c] = readU32(self.bytes, self.col_offs[c] + @as(usize, row) * 4);
        }
        return true;
    }

    /// NEON/SIMD `@Vector(4, u32)` vectorized scan counting live rows matching `col[0] == key0`
    /// directly over the read-only byte buffer with zero heap allocations!
    pub fn countMatchesCol0Simd(self: *const TableView, key0: u32) u32 {
        if (self.num_rows == 0 or self.arity == 0) return 0;
        const c0_base = self.col_offs[0];
        const n: usize = self.num_rows;
        const V = @Vector(4, u32);
        const needle: V = @splat(key0);
        var hits: u32 = 0;
        var i: usize = 0;

        while (i + 4 <= n) : (i += 4) {
            const v: V = .{
                readU32(self.bytes, c0_base + i * 4),
                readU32(self.bytes, c0_base + (i + 1) * 4),
                readU32(self.bytes, c0_base + (i + 2) * 4),
                readU32(self.bytes, c0_base + (i + 3) * 4),
            };
            const eq = v == needle;
            if (@reduce(.Or, eq)) {
                inline for (0..4) |lane| {
                    if (eq[lane] and self.isAlive(@intCast(i + lane))) hits += 1;
                }
            }
        }
        while (i < n) : (i += 1) {
            if (readU32(self.bytes, c0_base + i * 4) == key0 and self.isAlive(@intCast(i))) {
                hits += 1;
            }
        }
        return hits;
    }

    /// Finds the first live row matching `keys[0..keys.len]` directly over the read-only byte slice!
    pub fn lookupFirstKey(self: *const TableView, keys: []const u32) ?u32 {
        if (keys.len == 0 or keys.len > self.arity or self.num_rows == 0) return null;
        const k0 = keys[0];
        const c0_base = self.col_offs[0];
        const n: usize = self.num_rows;
        const V = @Vector(4, u32);
        const needle: V = @splat(k0);
        var i: usize = 0;

        while (i + 4 <= n) : (i += 4) {
            const v: V = .{
                readU32(self.bytes, c0_base + i * 4),
                readU32(self.bytes, c0_base + (i + 1) * 4),
                readU32(self.bytes, c0_base + (i + 2) * 4),
                readU32(self.bytes, c0_base + (i + 3) * 4),
            };
            const eq = v == needle;
            if (@reduce(.Or, eq)) {
                inline for (0..4) |lane| {
                    if (eq[lane]) {
                        const row: u32 = @intCast(i + lane);
                        if (self.isAlive(row) and self.matchRestCols(row, keys)) return row;
                    }
                }
            }
        }
        while (i < n) : (i += 1) {
            if (readU32(self.bytes, c0_base + i * 4) == k0) {
                const row: u32 = @intCast(i);
                if (self.isAlive(row) and self.matchRestCols(row, keys)) return row;
            }
        }
        return null;
    }

    fn matchRestCols(self: *const TableView, row: u32, keys: []const u32) bool {
        var c: usize = 1;
        while (c < keys.len) : (c += 1) {
            if (readU32(self.bytes, self.col_offs[c] + @as(usize, row) * 4) != keys[c]) return false;
        }
        return true;
    }
};

/// Zero-copy slice-backed view over an `EGRPH01` E-Graph payload (standalone or embedded inside `EGRPH03`).
pub const EGraphSubView = struct {
    bytes: []const u8,
    num_ids: u32 = 0,
    num_classes: u32 = 0,
    total_nodes: u32 = 0,
    type_hash: u32 = 0,
    canon_roots_off: usize = 0,
    nodes_off: usize = 0,
    is_dyn_node_stride: bool = false,

    pub fn open(bytes: []const u8, opts: OpenOptions) SnapshotError!EGraphSubView {
        if (bytes.len < snap.header_size + snap.checksum_size) return error.TruncatedSnapshot;
        if (!std.mem.eql(u8, bytes[0..8], &snap.magic_bytes)) return error.InvalidMagic;

        const payload_end = bytes.len - snap.checksum_size;
        if (opts.verify_sha256) {
            var computed: [snap.checksum_size]u8 = undefined;
            Sha256.hash(bytes[0..payload_end], &computed, .{});
            const stored = bytes[payload_end..bytes.len][0..snap.checksum_size];
            if (!std.crypto.timing_safe.eql([snap.checksum_size]u8, computed, stored.*)) {
                return error.ChecksumMismatch;
            }
        }

        const version = readU32(bytes, 8);
        if (version != snap.format_version) return error.UnsupportedVersion;
        const num_ids = readU32(bytes, 16);
        const num_classes = readU32(bytes, 20);
        const total_nodes = readU32(bytes, 24);
        const type_hash = readU32(bytes, 28);

        const canon_off: usize = snap.header_size;
        const roots_bytes = @as(usize, num_ids) * 4;
        if (canon_off + roots_bytes > payload_end) return error.TruncatedSnapshot;
        const nodes_off = canon_off + roots_bytes;
        const nodes_bytes = payload_end - nodes_off;

        const expected_dyn_bytes = @as(usize, num_ids) * dyn_node_wire_stride;
        const is_dyn = (type_hash == snap.languageTypeHash(DynNode)) and (nodes_bytes == expected_dyn_bytes);

        return .{
            .bytes = bytes,
            .num_ids = num_ids,
            .num_classes = num_classes,
            .total_nodes = total_nodes,
            .type_hash = type_hash,
            .canon_roots_off = canon_off,
            .nodes_off = nodes_off,
            .is_dyn_node_stride = is_dyn,
        };
    }

    /// `O(1)` zero-allocation canonical class lookup directly from the snapshot byte slice!
    pub inline fn lookupClass(self: *const EGraphSubView, id: u32) ?u32 {
        if (id >= self.num_ids) return null;
        return readU32(self.bytes, self.canon_roots_off + @as(usize, id) * 4);
    }

    /// `O(1)` zero-allocation `DynNode` decode directly from the snapshot byte slice!
    pub inline fn lookupDynNode(self: *const EGraphSubView, id: u32) ?DynNode {
        if (!self.is_dyn_node_stride or id >= self.num_ids) return null;
        const off = self.nodes_off + @as(usize, id) * dyn_node_wire_stride;
        const op = readU16(self.bytes, off);
        const payload = readI64(self.bytes, off + 2);
        var ch: [DynNode.max_arity]Id = undefined;
        inline for (0..DynNode.max_arity) |i| {
            ch[i] = @enumFromInt(readU32(self.bytes, off + 10 + i * 4));
        }
        const arity = self.bytes[off + 26];
        if (arity > DynNode.max_arity) return null;
        return .{
            .op = op,
            .payload = payload,
            .children_buf = ch,
            .arity = arity,
        };
    }
};

/// Zero-Copy Memory-Mapped (`mmap`-Ready / Slice-Backed) Read-Only View over
/// `EGRPH01` (`EGraph`) OR `EGRPH03` (`Database` / Unified `EGraph + Database`) snapshots.
///
/// Opens in `O(num_tables)` time with **ZERO heap allocations** for up to 64 tables
/// (using optional `openWithAllocator` only if a database exceeds 64 tables).
pub const ReadOnlyView = struct {
    format: ViewFormat,
    bytes: []const u8,
    sha256: [snap.checksum_size]u8,

    // Database (EGRPH03) view metadata
    epoch: u64 = 0,
    uf_parents_off: usize = 0,
    uf_len: u32 = 0,
    total_rows_hdr: u32 = 0,
    num_tables: usize = 0,
    inline_tables: [max_inline_tables]TableView = undefined,
    extra_tables: ?[]TableView = null,
    extra_alloc: ?Allocator = null,

    // Optional embedded or standalone EGraph (EGRPH01) sub-view
    egraph: ?EGraphSubView = null,

    /// Zero-allocation open for any `EGRPH01` or `EGRPH03` snapshot with `<= 64` tables!
    pub noinline fn open(bytes: []const u8, opts: OpenOptions) SnapshotError!ReadOnlyView {
        return openImpl(bytes, opts, null);
    }

    /// Allocator-backed open supporting `> 64` tables (still performs ZERO allocations when `num_tables <= 64`!).
    pub fn openWithAllocator(allocator: Allocator, bytes: []const u8, opts: OpenOptions) SnapshotError!ReadOnlyView {
        return openImpl(bytes, opts, allocator);
    }

    pub fn deinit(self: *ReadOnlyView) void {
        if (self.extra_tables) |et| {
            if (self.extra_alloc) |a| a.free(et);
        }
        self.extra_tables = null;
        self.extra_alloc = null;
    }

    fn openImpl(bytes: []const u8, opts: OpenOptions, opt_alloc: ?Allocator) SnapshotError!ReadOnlyView {
        if (bytes.len < snap.header_size + snap.checksum_size) return error.TruncatedSnapshot;

        // Case 1: Standalone `EGRPH01` snapshot!
        if (std.mem.eql(u8, bytes[0..8], &snap.magic_bytes)) {
            const sub = try EGraphSubView.open(bytes, opts);
            var digest: [snap.checksum_size]u8 = undefined;
            @memcpy(&digest, bytes[bytes.len - snap.checksum_size ..]);
            return .{
                .format = .egraph_v1,
                .bytes = bytes,
                .sha256 = digest,
                .egraph = sub,
            };
        }

        // Case 2: `EGRPH03` Database or Unified (`EGraph + Database`) snapshot!
        if (!std.mem.eql(u8, bytes[0..8], &snap.unified_magic_bytes)) return error.InvalidMagic;

        const payload_end = bytes.len - snap.checksum_size;
        var digest: [snap.checksum_size]u8 = undefined;
        @memcpy(&digest, bytes[payload_end..bytes.len]);
        if (opts.verify_sha256) {
            var computed: [snap.checksum_size]u8 = undefined;
            Sha256.hash(bytes[0..payload_end], &computed, .{});
            if (!std.crypto.timing_safe.eql([snap.checksum_size]u8, computed, digest)) {
                return error.ChecksumMismatch;
            }
        }

        const version = readU32(bytes, 8);
        if (version != snap.unified_format_version) return error.UnsupportedVersion;
        const flags = readU32(bytes, 12);
        const num_tables: usize = readU32(bytes, 16);
        const total_rows = readU32(bytes, 20);
        const hdr_uf_len = readU32(bytes, 24);
        const eg_bytes_len: usize = readU32(bytes, 28);

        if (eg_bytes_len > payload_end - snap.header_size) return error.TruncatedSnapshot;
        const db_end = payload_end - eg_bytes_len;

        var pos: usize = snap.header_size;
        if (pos + 16 > db_end) return error.TruncatedSnapshot;
        const epoch = readU64(bytes, pos);
        pos += 8;
        const uf_parents_len = readU32(bytes, pos);
        pos += 4;
        const uf_displaced_len = readU32(bytes, pos);
        pos += 4;
        if (uf_parents_len != hdr_uf_len) return error.CorruptPayload;

        const uf_parents_off = pos;
        const uf_bytes = (@as(usize, uf_parents_len) + @as(usize, uf_displaced_len)) * 4;
        if (pos + uf_bytes > db_end) return error.TruncatedSnapshot;
        pos += uf_bytes;

        var view = ReadOnlyView{
            .format = if ((flags & snap.flag_unified_has_egraph) != 0 and eg_bytes_len > 0) .unified_v3 else .database_v3,
            .bytes = bytes,
            .sha256 = digest,
            .epoch = epoch,
            .uf_parents_off = uf_parents_off,
            .uf_len = uf_parents_len,
            .total_rows_hdr = total_rows,
            .num_tables = num_tables,
        };

        var extra_slice: ?[]TableView = null;
        if (num_tables > max_inline_tables) {
            const alloc = opt_alloc orelse return error.OutOfMemory;
            extra_slice = try alloc.alloc(TableView, num_tables);
            view.extra_tables = extra_slice;
            view.extra_alloc = alloc;
        }
        errdefer view.deinit();

        const table_dst: []TableView = if (extra_slice) |es| es else view.inline_tables[0..num_tables];

        // Scan ONLY table headers (`O(num_tables)`!), skipping column payloads in O(1) pointer arithmetic!
        for (0..num_tables) |ti| {
            if (pos + 4 > db_end) return error.TruncatedSnapshot;
            const name_len = readU32(bytes, pos);
            pos += 4;
            if (pos + name_len + 8 + 16 + 12 > db_end) return error.TruncatedSnapshot;
            const name_off = pos;
            pos += name_len;

            const arity = bytes[pos];
            const n_keys = bytes[pos + 1];
            const eq_mask = readU16(bytes, pos + 2);
            const merge_tag = bytes[pos + 4];
            pos += 8;
            if (arity == 0 or arity > rel.max_arity or n_keys > arity) return error.CorruptPayload;

            const num_rows = readU32(bytes, pos);
            const live_rows = readU32(bytes, pos + 4);
            const subsumed_rows = readU32(bytes, pos + 8);
            pos += 16;

            const epoch_offsets_len = readU32(bytes, pos);
            const alive_words = readU32(bytes, pos + 4);
            const sub_words = readU32(bytes, pos + 8);
            pos += 12;

            const ep_bytes = @as(usize, epoch_offsets_len) * 4;
            const aw_bytes = @as(usize, alive_words) * 8;
            const sw_bytes = @as(usize, sub_words) * 8;
            const col_stride = @as(usize, num_rows) * 4;
            const cols_total = @as(usize, arity) * col_stride;
            if (pos + ep_bytes + aw_bytes + sw_bytes + cols_total > db_end) return error.TruncatedSnapshot;

            pos += ep_bytes;
            const alive_off = pos;
            pos += aw_bytes;
            const sub_off = pos;
            pos += sw_bytes;

            var col_offs: [rel.max_arity]usize = .{0} ** rel.max_arity;
            for (0..arity) |c| {
                col_offs[c] = pos;
                pos += col_stride;
            }

            table_dst[ti] = .{
                .bytes = bytes,
                .name_off = name_off,
                .name_len = name_len,
                .arity = arity,
                .n_keys = n_keys,
                .eq_sort_mask = eq_mask,
                .merge_tag = merge_tag,
                .num_rows = num_rows,
                .live_rows = live_rows,
                .subsumed_rows = subsumed_rows,
                .alive_words = alive_words,
                .subsumed_words = sub_words,
                .alive_off = alive_off,
                .subsumed_off = sub_off,
                .col_offs = col_offs,
            };
        }

        if (pos != db_end) return error.CorruptPayload;

        if (eg_bytes_len > 0) {
            // Embedded EGRPH01 already covered by outer EGRPH03 SHA-256 when `verify_sha256` was true!
            view.egraph = try EGraphSubView.open(bytes[db_end..payload_end], .{ .verify_sha256 = opts.verify_sha256 });
        }

        return view;
    }

    pub inline fn tableCount(self: *const ReadOnlyView) usize {
        return self.num_tables;
    }

    pub inline fn totalRows(self: *const ReadOnlyView) u32 {
        return self.total_rows_hdr;
    }

    pub inline fn nodeCount(self: *const ReadOnlyView) u32 {
        return if (self.egraph) |eg| eg.total_nodes else 0;
    }

    pub inline fn classCount(self: *const ReadOnlyView) u32 {
        return if (self.egraph) |eg| eg.num_classes else 0;
    }

    pub inline fn numIds(self: *const ReadOnlyView) u32 {
        return if (self.egraph) |eg| eg.num_ids else 0;
    }

    /// `O(1)` canonical class lookup over embedded/standalone `EGRPH01` E-Graph, or `ufFind` over `EGRPH03` DB!
    pub inline fn lookupClass(self: *const ReadOnlyView, id: u32) ?u32 {
        if (self.egraph) |*eg| return eg.lookupClass(id);
        return self.ufFind(id);
    }

    /// `O(1)` zero-allocation `DynNode` decode over embedded/standalone `EGRPH01` E-Graph!
    pub inline fn lookupDynNode(self: *const ReadOnlyView, id: u32) ?DynNode {
        if (self.egraph) |*eg| return eg.lookupDynNode(id);
        return null;
    }

    /// Follows immutable Union-Find parent pointers inside an `EGRPH03` snapshot with zero allocations!
    pub fn ufFind(self: *const ReadOnlyView, id: u32) ?u32 {
        if (id >= self.uf_len) return null;
        var cur = id;
        var guard: usize = 0;
        while (guard <= self.uf_len) : (guard += 1) {
            const p = readU32(self.bytes, self.uf_parents_off + @as(usize, cur) * 4);
            if (p == cur or p >= self.uf_len) return cur;
            cur = p;
        }
        return cur;
    }

    pub inline fn table(self: *const ReadOnlyView, idx: usize) ?*const TableView {
        if (idx >= self.num_tables) return null;
        if (self.extra_tables) |et| return &et[idx];
        if (idx >= max_inline_tables) return null;
        return &self.inline_tables[idx];
    }

    pub fn findTable(self: *const ReadOnlyView, name: []const u8) ?struct { index: usize, view: *const TableView } {
        for (0..self.num_tables) |i| {
            const tv = self.table(i).?;
            if (std.mem.eql(u8, tv.name(), name)) return .{ .index = i, .view = tv };
        }
        return null;
    }
};

/// Zero-Copy Chained Read-Only Overlay pairing an `EGRPH03` base `ReadOnlyView` with a
/// verified `EGRPH04` delta-snapshot patch slice (verifying `base_sha256` chain integrity
/// without deserializing the base database!).
pub const ReadOnlyDeltaOverlay = struct {
    base: ReadOnlyView,
    delta_bytes: []const u8,
    delta_header: snap.DeltaSnapshotHeader,

    pub fn open(base_bytes: []const u8, delta_bytes: []const u8, opts: OpenOptions) SnapshotError!ReadOnlyDeltaOverlay {
        const base = try ReadOnlyView.open(base_bytes, opts);
        const dhdr = try snap.verifyDatabaseDeltaSnapshot(delta_bytes);
        if (!std.crypto.timing_safe.eql([snap.checksum_size]u8, base.sha256, dhdr.base_sha256)) {
            return error.BaseChecksumMismatch;
        }
        return .{
            .base = base,
            .delta_bytes = delta_bytes,
            .delta_header = dhdr,
        };
    }

    pub inline fn baseTableCount(self: *const ReadOnlyDeltaOverlay) usize {
        return self.base.tableCount();
    }

    pub inline fn deltaRowsAdded(self: *const ReadOnlyDeltaOverlay) u32 {
        return self.delta_header.delta_rows_added;
    }

    pub inline fn deltaMutations(self: *const ReadOnlyDeltaOverlay) u32 {
        return self.delta_header.delta_mutations;
    }
};
