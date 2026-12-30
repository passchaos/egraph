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
const ParallelPool = @import("parallel.zig").ParallelPool;

pub const SnapshotError = snap.SnapshotError;

/// G30 (`v2.4.0`): Error set for zero-copy POSIX `mmap` file-backed views.
pub const MmapError = SnapshotError || error{
    MmapOpenFailed,
    MmapFailed,
};

/// G30 (`v2.4.0`): Pure zero-dependency, zero-heap-allocation POSIX `mmap(PROT_READ, MAP_PRIVATE)`
/// file mapping backed directly by Linux syscalls (closing the FD immediately after `mmap` so
/// zero file descriptors remain open while the OS page cache serves zero-copy slices!).
pub const MmapFile = struct {
    ptr: [*]align(4096) const u8,
    len: usize,

    pub fn openReadOnly(path: []const u8) MmapError!MmapFile {
        if (comptime @import("builtin").os.tag != .linux) return error.MmapFailed;
        const linux = std.os.linux;
        if (path.len == 0 or path.len >= 4096) return error.MmapOpenFailed;
        var path_z: [4096]u8 = undefined;
        @memcpy(path_z[0..path.len], path);
        path_z[path.len] = 0;

        const fd_rc = linux.openat(linux.AT.FDCWD, @ptrCast(&path_z), .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(fd_rc) != .SUCCESS) return error.MmapOpenFailed;
        const fd: linux.fd_t = @intCast(fd_rc);
        defer _ = linux.close(fd);

        const sz_rc = linux.lseek(fd, 0, linux.SEEK.END);
        if (linux.errno(sz_rc) != .SUCCESS) return error.MmapFailed;
        if (sz_rc == 0) return error.TruncatedSnapshot;
        const sz: usize = @intCast(sz_rc);

        const ptr_rc = linux.mmap(null, sz, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        if (linux.errno(ptr_rc) != .SUCCESS) return error.MmapFailed;
        return .{
            .ptr = @ptrFromInt(ptr_rc),
            .len = sz,
        };
    }

    pub inline fn slice(self: *const MmapFile) []const u8 {
        return self.ptr[0..self.len];
    }

    pub fn deinit(self: *MmapFile) void {
        if (comptime @import("builtin").os.tag == .linux) {
            if (self.len > 0) {
                _ = std.os.linux.munmap(self.ptr, self.len);
                self.len = 0;
            }
        }
    }
};

pub const max_inline_tables: usize = 16;
/// Exact wire stride of `DefaultCodec(DynNode)`: `op(u16:2) + payload(i64:8) + children_buf([4]Id:16) + arity(u8:1) = 27`.
pub const dyn_node_wire_stride: usize = 2 + 8 + (DynNode.max_arity * 4) + 1;

pub const OpenOptions = struct {
    /// When true (default), verifies trailing 32-byte SHA-256 or Merkle-SHA-256 digest before exposing data.
    /// Set to `false` when the host build cache already verified the file digest for sub-µs `O(1)` open!
    verify_sha256: bool = true,
    /// Optional worker pool used when verifying parallel Merkle-SHA-256 `EGRPH03` snapshots!
    pool: ?*@import("parallel.zig").ParallelPool = null,
};

pub const ViewFormat = enum(u8) {
    egraph_v1 = 1,
    database_v3 = 3,
    unified_v3 = 4,
    database_v5 = 5,
};

/// G28 (`v2.2.0`): Zero-copy per-column encoding descriptor for `EGRPH05` compressed tables.
/// Stored inline inside `TableView` (0 heap allocations!).
pub const ColMeta = struct {
    enc: snap.ColEncoding = .raw_u32,
    bw: u8 = 32,
    dict_len: u16 = 0,
    meta_u32: u32 = 0, // base_val (bitpacked) or num_runs (rle_sorted)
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
    col_meta: [rel.max_arity]ColMeta = [_]ColMeta{.{}} ** rel.max_arity,
    zone_offs: [rel.max_arity]usize = .{0} ** rel.max_arity,
    num_zones: u32 = 0,

    pub inline fn name(self: *const TableView) []const u8 {
        return self.bytes[self.name_off .. self.name_off + self.name_len];
    }

    pub inline fn colEncoding(self: *const TableView, col: usize) snap.ColEncoding {
        if (col >= self.arity) return .raw_u32;
        return self.col_meta[col].enc;
    }

    pub inline fn hasZoneMaps(self: *const TableView) bool {
        return self.num_zones > 0;
    }

    pub inline fn zoneMin(self: *const TableView, col: usize, z: usize) u32 {
        return readU32(self.bytes, self.zone_offs[col] + z * 8);
    }

    pub inline fn zoneMax(self: *const TableView, col: usize, z: usize) u32 {
        return readU32(self.bytes, self.zone_offs[col] + z * 8 + 4);
    }

    /// Returns how many 64K-row zones in `col` are provably disjoint from `[lo, hi]`!
    pub fn zonesSkippedForRange(self: *const TableView, col: usize, lo: u32, hi: u32) u32 {
        if (col >= self.arity or self.num_zones == 0 or lo > hi) return 0;
        var skipped: u32 = 0;
        for (0..self.num_zones) |z| {
            if (self.zoneMax(col, z) < lo or self.zoneMin(col, z) > hi) skipped += 1;
        }
        return skipped;
    }

    /// G30 (`v2.4.0`): Zero-allocation zone-map-pruned secondary point lookup returning alive row IDs
    /// where `table[col] == needle` into caller-provided `out_rows`!
    pub fn lookupPoints(self: *const TableView, col: usize, needle: u32, out_rows: []u32) usize {
        if (col >= self.arity or out_rows.len == 0) return 0;
        var cur = self.scanEq(col, needle, self.isColMonotonic(col));
        var k: usize = 0;
        while (k < out_rows.len) {
            const r = cur.next() orelse break;
            out_rows[k] = r;
            k += 1;
        }
        return k;
    }

    /// G30 (`v2.4.0`): Zero-allocation dictionary-encoded String/Symbol secondary lookup!
    /// Resolves `sym_name -> sym_id` in `view`'s `EGRPH05` symbol dictionary and returns matching rows.
    pub fn lookupBySymbol(self: *const TableView, view: *const ReadOnlyView, col: usize, sym_name: []const u8, out_rows: []u32) usize {
        const sid = view.findSymbolId(sym_name) orelse return 0;
        return self.lookupPoints(col, sid, out_rows);
    }

    pub inline fn isAlive(self: *const TableView, row: u32) bool {
        if (row >= self.num_rows) return false;
        if (self.alive_words == 0) return self.live_rows == self.num_rows;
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

    /// G28 (`v2.2.0`): Zero-copy cell decode supporting `EGRPH03` (`raw_u32`) AND compressed
    /// `EGRPH05` (`bitpacked`, `dict_bitpacked`, `rle_sorted`) without full decompression!
    pub inline fn readColUnchecked(self: *const TableView, col: usize, row: u32) u32 {
        const m = self.col_meta[col];
        const base = self.col_offs[col];
        return switch (m.enc) {
            .raw_u32 => readU32(self.bytes, base + @as(usize, row) * 4),
            .bitpacked => m.meta_u32 +% snap.unpackBitsFromBytes(self.bytes, base, row, m.bw),
            .dict_bitpacked => blk: {
                const code_off = base + @as(usize, m.dict_len) * 4;
                const code = snap.unpackBitsFromBytes(self.bytes, code_off, row, m.bw);
                break :blk readU32(self.bytes, base + @as(usize, code) * 4);
            },
            .rle_sorted => blk: {
                var lo: usize = 0;
                var hi: usize = m.meta_u32;
                while (lo < hi) {
                    const mid = lo + ((hi - lo) >> 1);
                    if (readU32(self.bytes, base + mid * 8 + 4) <= row) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                break :blk readU32(self.bytes, base + lo * 8);
            },
        };
    }

    /// `O(1)` (or `O(log runs)` for RLE) zero-copy cell read directly from the immutable snapshot buffer!
    pub inline fn getCell(self: *const TableView, col: usize, row: u32) ?u32 {
        if (col >= self.arity or row >= self.num_rows) return null;
        return self.readColUnchecked(col, row);
    }

    /// Reads all columns of `row` into `out[0..arity]` (`false` if row is dead or out-of-range).
    pub fn readRow(self: *const TableView, row: u32, out: []u32) bool {
        if (!self.isAlive(row) or out.len < self.arity) return false;
        for (0..self.arity) |c| {
            out[c] = self.readColUnchecked(c, row);
        }
        return true;
    }

    /// NEON/SIMD `@Vector(4, u32)` vectorized scan counting live rows matching `col[0] == key0`
    /// directly over `EGRPH03` or compressed `EGRPH05` byte buffers with zero heap allocations!
    pub fn countMatchesCol0Simd(self: *const TableView, key0: u32) u32 {
        if (self.num_rows == 0 or self.arity == 0) return 0;
        var cur = self.scanRange(0, key0, key0, null);
        return @intCast(cur.countAll());
    }

    /// Finds the first live row matching `keys[0..keys.len]` directly over the read-only byte slice!
    pub fn lookupFirstKey(self: *const TableView, keys: []const u32) ?u32 {
        if (keys.len == 0 or keys.len > self.arity or self.num_rows == 0) return null;
        const k0 = keys[0];
        if (self.col_meta[0].enc != .raw_u32) {
            var cur = self.scanEq(0, k0, self.col_meta[0].enc == .rle_sorted);
            while (cur.next()) |row| {
                if (self.matchRestCols(row, keys)) return row;
            }
            return null;
        }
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
            if (self.readColUnchecked(c, row) != keys[c]) return false;
        }
        return true;
    }

    /// Checks whether column `col` is monotonically non-decreasing across all `num_rows`
    /// (`O(1)` instant `true` for `EGRPH05` `.rle_sorted` columns!).
    pub fn isColMonotonic(self: *const TableView, col: usize) bool {
        if (col >= self.arity or self.num_rows <= 1) return true;
        if (self.col_meta[col].enc == .rle_sorted) return true;
        var prev = self.readColUnchecked(col, 0);
        var i: u32 = 1;
        while (i < self.num_rows) : (i += 1) {
            const cur = self.readColUnchecked(col, i);
            if (cur < prev) return false;
            prev = cur;
        }
        return true;
    }

    /// `O(log N)` (or `O(log runs)` for RLE!) zero-allocation lower bound on monotonic column `col`.
    pub inline fn lowerBoundCol(self: *const TableView, col: usize, needle: u32) u32 {
        const m = self.col_meta[col];
        if (m.enc == .rle_sorted) {
            const base = self.col_offs[col];
            const n_runs: usize = m.meta_u32;
            var lo: usize = 0;
            var hi: usize = n_runs;
            while (lo < hi) {
                const mid = lo + ((hi - lo) >> 1);
                if (readU32(self.bytes, base + mid * 8) < needle) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if (lo == 0) return 0;
            if (lo >= n_runs) return self.num_rows;
            return readU32(self.bytes, base + (lo - 1) * 8 + 4);
        }
        var lo: usize = 0;
        var hi: usize = self.num_rows;
        while (lo < hi) {
            const mid = lo + ((hi - lo) >> 1);
            if (self.readColUnchecked(col, @intCast(mid)) < needle) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return @intCast(lo);
    }

    /// Zero-allocation equality-filter cursor over column `col == needle` (NEON `@Vector(4, u32)`
    /// accelerated when unsorted, `O(log N + matches)` or `O(log runs)` when sorted/RLE).
    pub const ColEqCursor = struct {
        table: *const TableView,
        col: usize,
        needle: u32,
        pos: u32,
        sorted: bool,

        pub fn next(self: *ColEqCursor) ?u32 {
            const t = self.table;
            if (self.col >= t.arity) return null;
            const n = t.num_rows;
            const m = t.col_meta[self.col];

            if (self.sorted) {
                while (self.pos < n) {
                    const row = self.pos;
                    const v = t.readColUnchecked(self.col, row);
                    if (v != self.needle) {
                        self.pos = n;
                        return null;
                    }
                    self.pos = row + 1;
                    if (t.isAlive(row)) return row;
                }
                return null;
            }

            // G30 (`v2.4.0`): Zone-Map 64K-row block skip on unsorted columns (zero page-faults on disjoint zones!)
            if (t.num_zones > 0) {
                while (self.pos < n) {
                    const z: usize = @as(usize, self.pos) / snap.v5_zone_rows;
                    if (z >= t.num_zones) break;
                    if (self.needle < t.zoneMin(self.col, z) or self.needle > t.zoneMax(self.col, z)) {
                        const next_row: usize = @min(@as(usize, n), (z + 1) * snap.v5_zone_rows);
                        self.pos = @intCast(next_row);
                    } else {
                        break;
                    }
                }
                if (self.pos >= n) return null;
            }

            if (m.enc == .raw_u32) {
                const base = t.col_offs[self.col];
                const V = @Vector(4, u32);
                const nvec: V = @splat(self.needle);
                var i: usize = self.pos;
                while (i + 4 <= n) : (i += 4) {
                    const v: V = .{
                        readU32(t.bytes, base + i * 4),
                        readU32(t.bytes, base + (i + 1) * 4),
                        readU32(t.bytes, base + (i + 2) * 4),
                        readU32(t.bytes, base + (i + 3) * 4),
                    };
                    const eq = v == nvec;
                    if (@reduce(.Or, eq)) {
                        inline for (0..4) |lane| {
                            if (eq[lane]) {
                                const row: u32 = @intCast(i + lane);
                                if (t.isAlive(row)) {
                                    self.pos = row + 1;
                                    return row;
                                }
                            }
                        }
                    }
                }
                while (i < n) : (i += 1) {
                    if (readU32(t.bytes, base + i * 4) == self.needle) {
                        const row: u32 = @intCast(i);
                        if (t.isAlive(row)) {
                            self.pos = row + 1;
                            return row;
                        }
                    }
                }
                self.pos = n;
                return null;
            }

            var i: u32 = self.pos;
            while (i < n) : (i += 1) {
                if (t.readColUnchecked(self.col, i) == self.needle and t.isAlive(i)) {
                    self.pos = i + 1;
                    return i;
                }
            }
            self.pos = n;
            return null;
        }
    };

    /// Creates a zero-allocation cursor yielding every live row where `col == needle`.
    pub fn scanEq(self: *const TableView, col: usize, needle: u32, col_is_sorted: bool) ColEqCursor {
        const eff_sorted = col_is_sorted or (col < self.arity and self.col_meta[col].enc == .rle_sorted);
        const start: u32 = if (eff_sorted and col < self.arity) self.lowerBoundCol(col, needle) else 0;
        return .{
            .table = self,
            .col = col,
            .needle = needle,
            .pos = start,
            .sorted = eff_sorted,
        };
    }

    /// Returns `true` iff at least one alive row satisfies `table[col] == needle` (`0` heap bytes!).
    pub fn existsEq(self: *const TableView, col: usize, needle: u32, col_is_sorted: bool) bool {
        var cur = self.scanEq(col, needle, col_is_sorted);
        return cur.next() != null;
    }

    /// G27/G28 (`v2.2.0`): Zero-allocation NEON `@Vector(4, u32)` range-scan cursor (`lo <= table[col] <= hi`).
    /// Directly executes SIMD comparisons over `EGRPH03` raw columns AND compressed `EGRPH05`
    /// bit-packed / dictionary-encoded / RLE-sorted columns without decompressing to heap!
    pub const ColRangeCursor = struct {
        table: *const TableView,
        col: usize,
        lo: u32,
        hi: u32,
        pos: u32,
        sorted: bool,

        pub fn next(self: *ColRangeCursor) ?u32 {
            const t = self.table;
            if (self.col >= t.arity or self.lo > self.hi) return null;
            const n = t.num_rows;
            const m = t.col_meta[self.col];
            const base = t.col_offs[self.col];

            if (self.sorted) {
                while (self.pos < n) {
                    const row = self.pos;
                    const v = t.readColUnchecked(self.col, row);
                    if (v > self.hi) {
                        self.pos = n;
                        return null;
                    }
                    self.pos = row + 1;
                    if (v >= self.lo and t.isAlive(row)) return row;
                }
                return null;
            }

            const V = @Vector(4, u32);
            const lo_v: V = @splat(self.lo);
            const hi_v: V = @splat(self.hi);
            var i: usize = self.pos;
            if (m.enc == .raw_u32) {
                while (i + 4 <= n) : (i += 4) {
                    const v: V = .{
                        readU32(t.bytes, base + i * 4),
                        readU32(t.bytes, base + (i + 1) * 4),
                        readU32(t.bytes, base + (i + 2) * 4),
                        readU32(t.bytes, base + (i + 3) * 4),
                    };
                    const hit = (v >= lo_v) & (v <= hi_v);
                    if (@reduce(.Or, hit)) {
                        inline for (0..4) |lane| {
                            if (hit[lane]) {
                                const row: u32 = @intCast(i + lane);
                                if (t.isAlive(row)) {
                                    self.pos = row + 1;
                                    return row;
                                }
                            }
                        }
                    }
                }
            }
            while (i < n) : (i += 1) {
                const row: u32 = @intCast(i);
                const v = t.readColUnchecked(self.col, row);
                if (v >= self.lo and v <= self.hi and t.isAlive(row)) {
                    self.pos = row + 1;
                    return row;
                }
            }
            self.pos = n;
            return null;
        }

        /// Direct NEON SIMD vectorized range count over BOTH raw `EGRPH03` AND compressed `EGRPH05`
        /// bit-packed / dictionary-encoded / RLE-sorted columns (`0` decompression, `0` heap bytes!).
        pub fn countAll(self: *ColRangeCursor) u64 {
            const t = self.table;
            if (self.col >= t.arity or self.lo > self.hi) return 0;
            const n = t.num_rows;
            const m = t.col_meta[self.col];
            const base = t.col_offs[self.col];
            const all_alive = (t.live_rows == n);

            if (self.sorted or m.enc == .rle_sorted) {
                const hi_pos: usize = if (self.hi == std.math.maxInt(u32)) n else t.lowerBoundCol(self.col, self.hi + 1);
                const start: usize = @min(@as(usize, self.pos), hi_pos);
                self.pos = n;
                if (all_alive) return @intCast(hi_pos - start);
                var cnt: u64 = 0;
                var r: usize = start;
                while (r < hi_pos) : (r += 1) {
                    if (t.isAlive(@intCast(r))) cnt += 1;
                }
                return cnt;
            }

            // G30 (`v2.4.0`): Per-64K-row Zone-Map skip + O(1) full-zone short-circuit directly over mmap!
            if (t.num_zones > 0 and self.pos == 0) {
                self.pos = n;
                return t.countZoneMappedRange(self.col, self.lo, self.hi, null);
            }

            // G28 (`v2.2.0`): Direct NEON `@Vector(4, u32)` SIMD count over `EGRPH05` bit-packed
            // and sorted-dictionary columns (compares directly in compressed code/delta space!).
            if (m.enc == .bitpacked) {
                const base_v = m.meta_u32;
                if (self.hi < base_v) {
                    self.pos = n;
                    return 0;
                }
                const d_lo: u32 = if (self.lo <= base_v) 0 else self.lo - base_v;
                const d_hi: u32 = self.hi - base_v;
                if (m.bw == 0) {
                    self.pos = n;
                    if (d_lo == 0) {
                        if (all_alive) return n - self.pos;
                        var c0: u64 = 0;
                        for (self.pos..n) |r| if (t.isAlive(@intCast(r))) {
                            c0 += 1;
                        };
                        return c0;
                    }
                    return 0;
                }
                return countBitpackedSimd(t, base, m.bw, d_lo, d_hi, self.pos, all_alive, &self.pos);
            }

            if (m.enc == .dict_bitpacked) {
                const dl: usize = m.dict_len;
                // Binary search sorted dictionary ONCE to map `[lo, hi]` -> `[code_lo, code_hi]`!
                var c_lo: usize = 0;
                var hi_b: usize = dl;
                while (c_lo < hi_b) {
                    const mid = c_lo + ((hi_b - c_lo) >> 1);
                    if (readU32(t.bytes, base + mid * 4) < self.lo) c_lo = mid + 1 else hi_b = mid;
                }
                var c_hi_excl: usize = c_lo;
                hi_b = dl;
                while (c_hi_excl < hi_b) {
                    const mid = c_hi_excl + ((hi_b - c_hi_excl) >> 1);
                    if (readU32(t.bytes, base + mid * 4) <= self.hi) c_hi_excl = mid + 1 else hi_b = mid;
                }
                if (c_lo >= c_hi_excl) {
                    self.pos = n;
                    return 0;
                }
                const code_off = base + dl * 4;
                return countBitpackedSimd(t, code_off, m.bw, @intCast(c_lo), @intCast(c_hi_excl - 1), self.pos, all_alive, &self.pos);
            }

            var cnt: u64 = 0;
            const V = @Vector(4, u32);
            const lo_v: V = @splat(self.lo);
            const hi_v: V = @splat(self.hi);
            var i: usize = self.pos;
            if (all_alive) {
                while (i + 4 <= n) : (i += 4) {
                    const v: V = .{
                        readU32(t.bytes, base + i * 4),
                        readU32(t.bytes, base + (i + 1) * 4),
                        readU32(t.bytes, base + (i + 2) * 4),
                        readU32(t.bytes, base + (i + 3) * 4),
                    };
                    const hit = (v >= lo_v) & (v <= hi_v);
                    const bits: u4 = @bitCast(hit);
                    cnt += @popCount(bits);
                }
                while (i < n) : (i += 1) {
                    const v = readU32(t.bytes, base + i * 4);
                    if (v >= self.lo and v <= self.hi) cnt += 1;
                }
            } else {
                while (i + 4 <= n) : (i += 4) {
                    const v: V = .{
                        readU32(t.bytes, base + i * 4),
                        readU32(t.bytes, base + (i + 1) * 4),
                        readU32(t.bytes, base + (i + 2) * 4),
                        readU32(t.bytes, base + (i + 3) * 4),
                    };
                    const hit = (v >= lo_v) & (v <= hi_v);
                    if (@reduce(.Or, hit)) {
                        inline for (0..4) |lane| {
                            if (hit[lane] and t.isAlive(@intCast(i + lane))) cnt += 1;
                        }
                    }
                }
                while (i < n) : (i += 1) {
                    const v = readU32(t.bytes, base + i * 4);
                    if (v >= self.lo and v <= self.hi and t.isAlive(@intCast(i))) cnt += 1;
                }
            }
            self.pos = n;
            return cnt;
        }
    };

    /// G29 (`v2.3.0`): Fast register-window NEON `@Vector(4, u32)` bit-packed range counter
    /// over `[start_row .. end_row)` — keeps a 128-bit shift register in CPU registers so
    /// 4-wide NEON unpacking avoids redundant unaligned memory loads!
    /// Zero-branch comptime-specialized 8-wide ARM64 NEON bit-packed range counter!
    /// Key mathematical property: for ANY bit width `cbw ∈ 1..16`, `8` consecutive packed
    /// elements occupy EXACTLY `cbw` bytes (`8 * cbw` bits), so once `i` is aligned to a
    /// multiple of `8`, EVERY 8-element block starts on an exact byte boundary (`bit_off == 0`)!
    inline fn countBitpackedComptime(
        comptime cbw: u8,
        bytes: []const u8,
        data_off: usize,
        d_lo: u32,
        d_hi: u32,
        start_row: usize,
        end_row: usize,
    ) u64 {
        const mask32: u32 = (@as(u32, 1) << @as(u5, cbw)) - 1;
        const V8 = @Vector(8, u32);
        const lo_v: V8 = @splat(d_lo);
        const hi_v: V8 = @splat(d_hi);
        const mask_v: V8 = @splat(mask32);

        var cnt: u64 = 0;
        var i: usize = start_row;
        // Align head to multiple of 8
        const head_end = @min(end_row, (i + 7) & ~@as(usize, 7));
        while (i < head_end) : (i += 1) {
            const v = snap.unpackBitsFromBytes(bytes, data_off, i, cbw);
            if (v >= d_lo and v <= d_hi) cnt += 1;
        }
        // Safe bound: we read 8 bytes (cbw<=8) or 16 bytes (cbw<=16) starting at `byte_off`;
        // leave 1 tail block for scalar unpack so we never read past `bytes.len`!
        const safe_end: usize = if (end_row >= 16) ((end_row - 8) & ~@as(usize, 7)) else i;
        var byte_off: usize = data_off + (i >> 3) * @as(usize, cbw);
        if (cbw <= 8) {
            while (i < safe_end) : ({
                i += 8;
                byte_off += cbw;
            }) {
                const w: u64 = readU64(bytes, byte_off);
                const v: V8 = .{
                    @truncate(w),
                    @truncate(w >> (1 * cbw)),
                    @truncate(w >> (2 * cbw)),
                    @truncate(w >> (3 * cbw)),
                    @truncate(w >> (4 * cbw)),
                    @truncate(w >> (5 * cbw)),
                    @truncate(w >> (6 * cbw)),
                    @truncate(w >> (7 * cbw)),
                };
                const vm = v & mask_v;
                const hit = (vm >= lo_v) & (vm <= hi_v);
                const bits: u8 = @bitCast(hit);
                cnt += @popCount(bits);
            }
        } else {
            while (i < safe_end) : ({
                i += 8;
                byte_off += cbw;
            }) {
                const w0: u64 = readU64(bytes, byte_off);
                const w1: u64 = readU64(bytes, byte_off + 8);
                const w: u128 = @as(u128, w0) | (@as(u128, w1) << 64);
                const v: V8 = .{
                    @truncate(w),
                    @truncate(w >> (1 * cbw)),
                    @truncate(w >> (2 * cbw)),
                    @truncate(w >> (3 * cbw)),
                    @truncate(w >> (4 * cbw)),
                    @truncate(w >> (5 * cbw)),
                    @truncate(w >> (6 * cbw)),
                    @truncate(w >> (7 * cbw)),
                };
                const vm = v & mask_v;
                const hit = (vm >= lo_v) & (vm <= hi_v);
                const bits: u8 = @bitCast(hit);
                cnt += @popCount(bits);
            }
        }
        while (i < end_row) : (i += 1) {
            const v = snap.unpackBitsFromBytes(bytes, data_off, i, cbw);
            if (v >= d_lo and v <= d_hi) cnt += 1;
        }
        return cnt;
    }

    fn countBitpackedRangeSlice(
        t: *const TableView,
        data_off: usize,
        bw: u8,
        d_lo: u32,
        d_hi: u32,
        start_row: usize,
        end_row: usize,
        all_alive: bool,
    ) u64 {
        if (start_row >= end_row) return 0;
        if (bw == 0) {
            if (d_lo == 0) {
                if (all_alive) return @intCast(end_row - start_row);
                var c0: u64 = 0;
                for (start_row..end_row) |r| if (t.isAlive(@intCast(r))) {
                    c0 += 1;
                };
                return c0;
            }
            return 0;
        }
        if (all_alive and bw <= 16) {
            switch (bw) {
                inline 1...16 => |cbw| return countBitpackedComptime(cbw, t.bytes, data_off, d_lo, d_hi, start_row, end_row),
                else => unreachable,
            }
        }

        const V = @Vector(4, u32);
        const lo_v: V = @splat(d_lo);
        const hi_v: V = @splat(d_hi);
        var cnt: u64 = 0;
        var i: usize = start_row;

        if (all_alive) {
            while (i + 4 <= end_row) : (i += 4) {
                const v: V = .{
                    snap.unpackBitsFromBytes(t.bytes, data_off, i, bw),
                    snap.unpackBitsFromBytes(t.bytes, data_off, i + 1, bw),
                    snap.unpackBitsFromBytes(t.bytes, data_off, i + 2, bw),
                    snap.unpackBitsFromBytes(t.bytes, data_off, i + 3, bw),
                };
                const hit = (v >= lo_v) & (v <= hi_v);
                const bits: u4 = @bitCast(hit);
                cnt += @popCount(bits);
            }
            while (i < end_row) : (i += 1) {
                const v = snap.unpackBitsFromBytes(t.bytes, data_off, i, bw);
                if (v >= d_lo and v <= d_hi) cnt += 1;
            }
        } else {
            while (i + 4 <= end_row) : (i += 4) {
                const v: V = .{
                    snap.unpackBitsFromBytes(t.bytes, data_off, i, bw),
                    snap.unpackBitsFromBytes(t.bytes, data_off, i + 1, bw),
                    snap.unpackBitsFromBytes(t.bytes, data_off, i + 2, bw),
                    snap.unpackBitsFromBytes(t.bytes, data_off, i + 3, bw),
                };
                const hit = (v >= lo_v) & (v <= hi_v);
                if (@reduce(.Or, hit)) {
                    inline for (0..4) |lane| {
                        if (hit[lane] and t.isAlive(@intCast(i + lane))) cnt += 1;
                    }
                }
            }
            while (i < end_row) : (i += 1) {
                const v = snap.unpackBitsFromBytes(t.bytes, data_off, i, bw);
                if (v >= d_lo and v <= d_hi and t.isAlive(@intCast(i))) cnt += 1;
            }
        }
        return cnt;
    }

    fn countBitpackedSimd(
        t: *const TableView,
        data_off: usize,
        bw: u8,
        d_lo: u32,
        d_hi: u32,
        start_pos: u32,
        all_alive: bool,
        pos_out: *u32,
    ) u64 {
        const cnt = countBitpackedRangeSlice(t, data_off, bw, d_lo, d_hi, start_pos, t.num_rows, all_alive);
        pos_out.* = t.num_rows;
        return cnt;
    }

    fn countRawRangeSlice(t: *const TableView, base: usize, lo: u32, hi: u32, start_row: usize, end_row: usize, all_alive: bool) u64 {
        const V = @Vector(4, u32);
        const lo_v: V = @splat(lo);
        const hi_v: V = @splat(hi);
        var cnt: u64 = 0;
        var i: usize = start_row;
        if (all_alive) {
            while (i + 4 <= end_row) : (i += 4) {
                const v: V = .{
                    readU32(t.bytes, base + i * 4),
                    readU32(t.bytes, base + (i + 1) * 4),
                    readU32(t.bytes, base + (i + 2) * 4),
                    readU32(t.bytes, base + (i + 3) * 4),
                };
                const hit = (v >= lo_v) & (v <= hi_v);
                const bits: u4 = @bitCast(hit);
                cnt += @popCount(bits);
            }
            while (i < end_row) : (i += 1) {
                const v = readU32(t.bytes, base + i * 4);
                if (v >= lo and v <= hi) cnt += 1;
            }
        } else {
            while (i + 4 <= end_row) : (i += 4) {
                const v: V = .{
                    readU32(t.bytes, base + i * 4),
                    readU32(t.bytes, base + (i + 1) * 4),
                    readU32(t.bytes, base + (i + 2) * 4),
                    readU32(t.bytes, base + (i + 3) * 4),
                };
                const hit = (v >= lo_v) & (v <= hi_v);
                if (@reduce(.Or, hit)) {
                    inline for (0..4) |lane| {
                        if (hit[lane] and t.isAlive(@intCast(i + lane))) cnt += 1;
                    }
                }
            }
            while (i < end_row) : (i += 1) {
                const v = readU32(t.bytes, base + i * 4);
                if (v >= lo and v <= hi and t.isAlive(@intCast(i))) cnt += 1;
            }
        }
        return cnt;
    }

    // Keep the zoned path out of the legacy counter's call graph. In particular,
    // countAll -> scanRangeParallel -> countAll must never recurse on zone-list overflow.
    noinline fn countZoneMappedRange(self: *const TableView, col: usize, lo: u32, hi: u32, pool: ?*ParallelPool) u64 {
        const m = self.col_meta[col];
        const n: usize = self.num_rows;
        const all_alive = self.live_rows == self.num_rows;
        const base = self.col_offs[col];

        var eff_off_z: usize = base;
        var eff_lo_z: u32 = lo;
        var eff_hi_z: u32 = hi;
        var is_bp_z = false;
        if (m.enc == .bitpacked) {
            const base_v = m.meta_u32;
            if (hi < base_v) return 0;
            eff_lo_z = if (lo <= base_v) 0 else lo - base_v;
            eff_hi_z = hi - base_v;
            is_bp_z = true;
        } else if (m.enc == .dict_bitpacked) {
            const dl: usize = m.dict_len;
            var c_lo: usize = 0;
            var hb: usize = dl;
            while (c_lo < hb) {
                const mid = c_lo + ((hb - c_lo) >> 1);
                if (readU32(self.bytes, base + mid * 4) < lo) c_lo = mid + 1 else hb = mid;
            }
            var c_hi_excl: usize = c_lo;
            hb = dl;
            while (c_hi_excl < hb) {
                const mid = c_hi_excl + ((hb - c_hi_excl) >> 1);
                if (readU32(self.bytes, base + mid * 4) <= hi) c_hi_excl = mid + 1 else hb = mid;
            }
            if (c_lo >= c_hi_excl) return 0;
            eff_off_z = base + dl * 4;
            eff_lo_z = @intCast(c_lo);
            eff_hi_z = @intCast(c_hi_excl - 1);
            is_bp_z = true;
        }

        // Collect partial-overlap zones & immediately account for O(1) full-contained zones!
        var exact_cnt: u64 = 0;
        var partial_rows: usize = 0;
        var p_zones: [256]u32 = undefined;
        var n_p: usize = 0;
        var overflow_p = false;

        for (0..self.num_zones) |z| {
            const zmin = self.zoneMin(col, z);
            const zmax = self.zoneMax(col, z);
            if (zmax < lo or zmin > hi) continue; // SKIP ENTIRE 64K-ROW ZONE (0 page faults!)
            const zs = z * snap.v5_zone_rows;
            const ze = @min(n, zs + snap.v5_zone_rows);
            if (all_alive and zmin >= lo and zmax <= hi) {
                exact_cnt += @intCast(ze - zs); // O(1) FULL-ZONE SHORT-CIRCUIT!
                continue;
            }
            partial_rows += ze - zs;
            if (n_p < p_zones.len) {
                p_zones[n_p] = @intCast(z);
                n_p += 1;
            } else {
                overflow_p = true;
            }
        }

        if (partial_rows == 0) return exact_cnt;

        if (!overflow_p) {
            if (pool == null or pool.?.num_workers <= 1 or partial_rows < 16384) {
                for (p_zones[0..n_p]) |z| {
                    const zs = @as(usize, z) * snap.v5_zone_rows;
                    const ze = @min(n, zs + snap.v5_zone_rows);
                    exact_cnt += if (is_bp_z)
                        countBitpackedRangeSlice(self, eff_off_z, m.bw, eff_lo_z, eff_hi_z, zs, ze, all_alive)
                    else
                        countRawRangeSlice(self, eff_off_z, eff_lo_z, eff_hi_z, zs, ze, all_alive);
                }
                return exact_cnt;
            }
            // Parallelize across ONLY the active partial zones (splitting single huge partial zone across workers too!)
            const pz = pool.?;
            const nw_z: usize = @min(pz.num_workers, 64);
            const ZCtx = struct {
                t: *const TableView,
                eff_off: usize,
                bw: u8,
                eff_lo: u32,
                eff_hi: u32,
                all_alive: bool,
                is_bp: bool,
                nw: usize,
                n: usize,
                p_zones: []const u32,
                partial_rows: usize,
                slots: [64][8]u64 = [_][8]u64{.{0} ** 8} ** 64,
            };
            var zctx = ZCtx{
                .t = self,
                .eff_off = eff_off_z,
                .bw = m.bw,
                .eff_lo = eff_lo_z,
                .eff_hi = eff_hi_z,
                .all_alive = all_alive,
                .is_bp = is_bp_z,
                .nw = nw_z,
                .n = n,
                .p_zones = p_zones[0..n_p],
                .partial_rows = partial_rows,
            };
            const zworker = struct {
                fn run(raw: *anyopaque, wid: usize, _: usize) void {
                    const c: *ZCtx = @ptrCast(@alignCast(raw));
                    if (wid >= c.nw) return;
                    const vs = (c.partial_rows * wid) / c.nw;
                    const ve = (c.partial_rows * (wid + 1)) / c.nw;
                    var acc: u64 = 0;
                    var vcur: usize = 0;
                    for (c.p_zones) |z| {
                        const zs = @as(usize, z) * snap.v5_zone_rows;
                        const ze = @min(c.n, zs + snap.v5_zone_rows);
                        const zlen = ze - zs;
                        const zend_v = vcur + zlen;
                        if (zend_v > vs and vcur < ve) {
                            const lo_r = zs + (if (vs > vcur) vs - vcur else 0);
                            const hi_r = zs + (@min(ve, zend_v) - vcur);
                            acc += if (c.is_bp)
                                countBitpackedRangeSlice(c.t, c.eff_off, c.bw, c.eff_lo, c.eff_hi, lo_r, hi_r, c.all_alive)
                            else
                                countRawRangeSlice(c.t, c.eff_off, c.eff_lo, c.eff_hi, lo_r, hi_r, c.all_alive);
                        }
                        vcur = zend_v;
                    }
                    c.slots[wid][0] = acc;
                }
            }.run;
            pz.dispatch(@ptrCast(&zctx), zworker);
            for (0..nw_z) |w| exact_cnt += zctx.slots[w][0];
            return exact_cnt;
        }

        // More than 256 partial zones: scan only partial-overlap zones directly.
        // Fully contained zones are already in exact_cnt; never re-enter countAll.
        for (0..self.num_zones) |z| {
            const zmin = self.zoneMin(col, z);
            const zmax = self.zoneMax(col, z);
            if (zmax < lo or zmin > hi) continue;
            if (all_alive and zmin >= lo and zmax <= hi) continue;
            const zs = z * snap.v5_zone_rows;
            const ze = @min(n, zs + snap.v5_zone_rows);
            exact_cnt += if (is_bp_z)
                countBitpackedRangeSlice(self, eff_off_z, m.bw, eff_lo_z, eff_hi_z, zs, ze, all_alive)
            else
                countRawRangeSlice(self, eff_off_z, eff_lo_z, eff_hi_z, zs, ze, all_alive);
        }
        return exact_cnt;
    }

    /// G29 (`v2.3.0`): Zero-allocation parallel partitioned NEON SIMD range count over `EGRPH03`
    /// and compressed `EGRPH05` columns across `ParallelPool` (`1T == 4T == 8T` bit-exact!).
    pub noinline fn scanRangeParallel(
        self: *const TableView,
        col: usize,
        lo: u32,
        hi: u32,
        pool: ?*ParallelPool,
    ) u64 {
        if (col >= self.arity or lo > hi or self.num_rows == 0) return 0;
        const m = self.col_meta[col];
        const n: usize = self.num_rows;
        const all_alive = (self.live_rows == n);
        const base = self.col_offs[col];

        if (m.enc == .rle_sorted) {
            var cur = self.scanRange(col, lo, hi, true);
            return cur.countAll();
        }

        if (self.num_zones > 0) return self.countZoneMappedRange(col, lo, hi, pool);

        if (pool == null or pool.?.num_workers <= 1 or n < 8192) {
            var cur = self.scanRange(col, lo, hi, false);
            return cur.countAll();
        }

        const p = pool.?;
        const nw: usize = @min(p.num_workers, 64);

        // Pre-resolve compressed comparison bounds once before thread dispatch!
        var eff_off: usize = base;
        var eff_lo: u32 = lo;
        var eff_hi: u32 = hi;
        var is_bp = false;
        if (m.enc == .bitpacked) {
            const base_v = m.meta_u32;
            if (hi < base_v) return 0;
            eff_lo = if (lo <= base_v) 0 else lo - base_v;
            eff_hi = hi - base_v;
            is_bp = true;
        } else if (m.enc == .dict_bitpacked) {
            const dl: usize = m.dict_len;
            var c_lo: usize = 0;
            var hb: usize = dl;
            while (c_lo < hb) {
                const mid = c_lo + ((hb - c_lo) >> 1);
                if (readU32(self.bytes, base + mid * 4) < lo) c_lo = mid + 1 else hb = mid;
            }
            var c_hi_excl: usize = c_lo;
            hb = dl;
            while (c_hi_excl < hb) {
                const mid = c_hi_excl + ((hb - c_hi_excl) >> 1);
                if (readU32(self.bytes, base + mid * 4) <= hi) c_hi_excl = mid + 1 else hb = mid;
            }
            if (c_lo >= c_hi_excl) return 0;
            eff_off = base + dl * 4;
            eff_lo = @intCast(c_lo);
            eff_hi = @intCast(c_hi_excl - 1);
            is_bp = true;
        }

        const Ctx = struct {
            t: *const TableView,
            eff_off: usize,
            bw: u8,
            eff_lo: u32,
            eff_hi: u32,
            all_alive: bool,
            is_bp: bool,
            nw: usize,
            n: usize,
            // Cache-line padded per-worker accumulators (zero false sharing, zero heap allocs!)
            slots: [64][8]u64 = [_][8]u64{.{0} ** 8} ** 64,
        };
        var ctx = Ctx{
            .t = self,
            .eff_off = eff_off,
            .bw = m.bw,
            .eff_lo = eff_lo,
            .eff_hi = eff_hi,
            .all_alive = all_alive,
            .is_bp = is_bp,
            .nw = nw,
            .n = n,
        };
        const worker = struct {
            fn run(raw: *anyopaque, wid: usize, _: usize) void {
                const c: *Ctx = @ptrCast(@alignCast(raw));
                if (wid >= c.nw) return;
                const s = (c.n * wid) / c.nw;
                const e = (c.n * (wid + 1)) / c.nw;
                c.slots[wid][0] = if (c.is_bp)
                    countBitpackedRangeSlice(c.t, c.eff_off, c.bw, c.eff_lo, c.eff_hi, s, e, c.all_alive)
                else
                    countRawRangeSlice(c.t, c.eff_off, c.eff_lo, c.eff_hi, s, e, c.all_alive);
            }
        }.run;
        p.dispatch(@ptrCast(&ctx), worker);

        var total: u64 = 0;
        for (0..nw) |w| total += ctx.slots[w][0];
        return total;
    }

    const RunAgg = struct { min_v: u32, max_v: u32, sum_v: u64 };

    /// Zero-branch comptime-specialized 8-wide ARM64 NEON bit-packed `(min, max, sum)` aggregator!
    inline fn aggBitpackedComptime(
        comptime cbw: u8,
        bytes: []const u8,
        vbase: usize,
        vb: u32,
        run_start: usize,
        run_end: usize,
    ) RunAgg {
        const cnt: u64 = @intCast(run_end - run_start);
        const mask32: u32 = (@as(u32, 1) << @as(u5, cbw)) - 1;
        const V8 = @Vector(8, u32);
        const mask_v: V8 = @splat(mask32);
        var vmin: V8 = @splat(std.math.maxInt(u32));
        var vmax: V8 = @splat(0);
        var vsum: @Vector(8, u64) = @splat(0);
        var min_d: u32 = std.math.maxInt(u32);
        var max_d: u32 = 0;
        var sum_d: u64 = 0;

        var r: usize = run_start;
        const head_end = @min(run_end, (r + 7) & ~@as(usize, 7));
        while (r < head_end) : (r += 1) {
            const d = snap.unpackBitsFromBytes(bytes, vbase, r, cbw);
            if (d < min_d) min_d = d;
            if (d > max_d) max_d = d;
            sum_d += d;
        }
        const safe_end: usize = if (run_end >= 16) ((run_end - 8) & ~@as(usize, 7)) else r;
        var byte_off: usize = vbase + (r >> 3) * @as(usize, cbw);
        if (cbw <= 8) {
            while (r < safe_end) : ({
                r += 8;
                byte_off += cbw;
            }) {
                const w: u64 = readU64(bytes, byte_off);
                const v: V8 = .{
                    @truncate(w),
                    @truncate(w >> (1 * cbw)),
                    @truncate(w >> (2 * cbw)),
                    @truncate(w >> (3 * cbw)),
                    @truncate(w >> (4 * cbw)),
                    @truncate(w >> (5 * cbw)),
                    @truncate(w >> (6 * cbw)),
                    @truncate(w >> (7 * cbw)),
                };
                const vm = v & mask_v;
                vmin = @min(vmin, vm);
                vmax = @max(vmax, vm);
                vsum += @as(@Vector(8, u64), vm);
            }
        } else {
            while (r < safe_end) : ({
                r += 8;
                byte_off += cbw;
            }) {
                const w0: u64 = readU64(bytes, byte_off);
                const w1: u64 = readU64(bytes, byte_off + 8);
                const w: u128 = @as(u128, w0) | (@as(u128, w1) << 64);
                const v: V8 = .{
                    @truncate(w),
                    @truncate(w >> (1 * cbw)),
                    @truncate(w >> (2 * cbw)),
                    @truncate(w >> (3 * cbw)),
                    @truncate(w >> (4 * cbw)),
                    @truncate(w >> (5 * cbw)),
                    @truncate(w >> (6 * cbw)),
                    @truncate(w >> (7 * cbw)),
                };
                const vm = v & mask_v;
                vmin = @min(vmin, vm);
                vmax = @max(vmax, vm);
                vsum += @as(@Vector(8, u64), vm);
            }
        }
        min_d = @min(min_d, @reduce(.Min, vmin));
        max_d = @max(max_d, @reduce(.Max, vmax));
        sum_d += @reduce(.Add, vsum);
        while (r < run_end) : (r += 1) {
            const d = snap.unpackBitsFromBytes(bytes, vbase, r, cbw);
            if (d < min_d) min_d = d;
            if (d > max_d) max_d = d;
            sum_d += d;
        }
        return .{ .min_v = vb +% min_d, .max_v = vb +% max_d, .sum_v = sum_d + cnt * @as(u64, vb) };
    }

    /// Fast comptime NEON bit-packed `(min, max, sum)` aggregator for `[run_start .. run_end)`.
    fn aggBitpackedRun(t: *const TableView, vbase: usize, bw: u8, vb: u32, run_start: usize, run_end: usize) RunAgg {
        const cnt: u64 = @intCast(run_end - run_start);
        if (bw == 0) return .{ .min_v = vb, .max_v = vb, .sum_v = cnt * @as(u64, vb) };
        if (bw <= 16) {
            switch (bw) {
                inline 1...16 => |cbw| return aggBitpackedComptime(cbw, t.bytes, vbase, vb, run_start, run_end),
                else => unreachable,
            }
        }
        var min_d: u32 = std.math.maxInt(u32);
        var max_d: u32 = 0;
        var sum_d: u64 = 0;
        for (run_start..run_end) |r| {
            const d = snap.unpackBitsFromBytes(t.bytes, vbase, r, bw);
            if (d < min_d) min_d = d;
            if (d > max_d) max_d = d;
            sum_d += d;
        }
        return .{ .min_v = vb +% min_d, .max_v = vb +% max_d, .sum_v = sum_d + cnt * @as(u64, vb) };
    }

    /// G29 (`v2.3.0`): Zero-allocation parallel sorted-key Group-By summary (`num_groups`,
    /// `total_rows`, `global_min`, `global_max`, `total_sum`) directly over `mmap`'d `EGRPH05` / `EGRPH03`!
    pub noinline fn groupBySortedSummaryParallel(
        self: *const TableView,
        key_col: usize,
        val_col: usize,
        pool: ?*ParallelPool,
    ) GroupBySummary {
        var out = GroupBySummary{};
        if (key_col >= self.arity or val_col >= self.arity or self.num_rows == 0) return out;
        const km = self.col_meta[key_col];
        const vm = self.col_meta[val_col];
        const n: usize = self.num_rows;
        const all_alive = (self.live_rows == n);

        if (pool == null or pool.?.num_workers <= 1 or n < 8192) {
            var cur = self.groupBySorted(key_col, val_col);
            var gmin: u32 = std.math.maxInt(u32);
            var gmax: u32 = 0;
            while (cur.next()) |g| {
                out.num_groups += 1;
                out.total_rows += g.count;
                if (g.min_val < gmin) gmin = g.min_val;
                if (g.max_val > gmax) gmax = g.max_val;
                out.total_sum += g.sum_val;
            }
            if (out.num_groups > 0) {
                out.global_min = gmin;
                out.global_max = gmax;
            }
            return out;
        }

        const p = pool.?;
        const nw: usize = @min(p.num_workers, 64);

        const Slot = struct {
            num_groups: u64 = 0,
            total_rows: u64 = 0,
            global_min: u32 = std.math.maxInt(u32),
            global_max: u32 = 0,
            total_sum: u64 = 0,
            _pad: [4]u64 = .{0} ** 4,
        };
        const Ctx = struct {
            t: *const TableView,
            key_col: usize,
            val_col: usize,
            km: ColMeta,
            vm: ColMeta,
            all_alive: bool,
            nw: usize,
            slots: [64]Slot = [_]Slot{.{}} ** 64,
        };
        var ctx = Ctx{
            .t = self,
            .key_col = key_col,
            .val_col = val_col,
            .km = km,
            .vm = vm,
            .all_alive = all_alive,
            .nw = nw,
        };

        const worker = struct {
            fn run(raw: *anyopaque, wid: usize, _: usize) void {
                const c: *Ctx = @ptrCast(@alignCast(raw));
                if (wid >= c.nw) return;
                const t = c.t;
                const kbase = t.col_offs[c.key_col];
                const vbase = t.col_offs[c.val_col];
                var sl = Slot{};

                if (c.km.enc == .rle_sorted) {
                    const n_runs: usize = c.km.meta_u32;
                    const rs = (n_runs * wid) / c.nw;
                    const re = (n_runs * (wid + 1)) / c.nw;
                    if (rs >= re) return;
                    var cur_start: usize = if (rs == 0) 0 else readU32(t.bytes, kbase + (rs - 1) * 8 + 4);
                    for (rs..re) |ri| {
                        const run_end: usize = readU32(t.bytes, kbase + ri * 8 + 4);
                        const run_start = cur_start;
                        cur_start = run_end;
                        if (run_start >= run_end) continue;
                        if (c.all_alive) {
                            const cnt: u64 = @intCast(run_end - run_start);
                            sl.num_groups += 1;
                            sl.total_rows += cnt;
                            if (c.vm.enc == .bitpacked) {
                                const a = aggBitpackedRun(t, vbase, c.vm.bw, c.vm.meta_u32, run_start, run_end);
                                if (a.min_v < sl.global_min) sl.global_min = a.min_v;
                                if (a.max_v > sl.global_max) sl.global_max = a.max_v;
                                sl.total_sum += a.sum_v;
                            } else {
                                var r: usize = run_start;
                                while (r < run_end) : (r += 1) {
                                    const v = t.readColUnchecked(c.val_col, @intCast(r));
                                    if (v < sl.global_min) sl.global_min = v;
                                    if (v > sl.global_max) sl.global_max = v;
                                    sl.total_sum += v;
                                }
                            }
                        } else {
                            var cnt: u64 = 0;
                            var r: usize = run_start;
                            while (r < run_end) : (r += 1) {
                                const ru: u32 = @intCast(r);
                                if (!t.isAlive(ru)) continue;
                                const v = t.readColUnchecked(c.val_col, ru);
                                cnt += 1;
                                if (v < sl.global_min) sl.global_min = v;
                                if (v > sl.global_max) sl.global_max = v;
                                sl.total_sum += v;
                            }
                            if (cnt > 0) {
                                sl.num_groups += 1;
                                sl.total_rows += cnt;
                            }
                        }
                    }
                } else {
                    const tot: usize = t.num_rows;
                    var s: usize = (tot * wid) / c.nw;
                    var e: usize = (tot * (wid + 1)) / c.nw;
                    // Align start & end strictly to sorted-key boundaries (zero boundary stitching!)
                    if (wid > 0 and s < tot) {
                        const prev_k = t.readColUnchecked(c.key_col, @intCast(s - 1));
                        while (s < tot and t.readColUnchecked(c.key_col, @intCast(s)) == prev_k) : (s += 1) {}
                    }
                    if (wid + 1 < c.nw and e > 0 and e < tot) {
                        const last_k = t.readColUnchecked(c.key_col, @intCast(e - 1));
                        while (e < tot and t.readColUnchecked(c.key_col, @intCast(e)) == last_k) : (e += 1) {}
                    }
                    var r: usize = s;
                    while (r < e) {
                        if (!c.all_alive and !t.isAlive(@intCast(r))) {
                            r += 1;
                            continue;
                        }
                        const key = t.readColUnchecked(c.key_col, @intCast(r));
                        var gcnt: u64 = 0;
                        while (r < e and t.readColUnchecked(c.key_col, @intCast(r)) == key) : (r += 1) {
                            const ru: u32 = @intCast(r);
                            if (!c.all_alive and !t.isAlive(ru)) continue;
                            const v = t.readColUnchecked(c.val_col, ru);
                            gcnt += 1;
                            if (v < sl.global_min) sl.global_min = v;
                            if (v > sl.global_max) sl.global_max = v;
                            sl.total_sum += v;
                        }
                        if (gcnt > 0) {
                            sl.num_groups += 1;
                            sl.total_rows += gcnt;
                        }
                    }
                }
                c.slots[wid] = sl;
            }
        }.run;

        p.dispatch(@ptrCast(&ctx), worker);

        var gmin: u32 = std.math.maxInt(u32);
        var gmax: u32 = 0;
        for (0..nw) |w| {
            const sl = ctx.slots[w];
            if (sl.num_groups == 0) continue;
            out.num_groups += sl.num_groups;
            out.total_rows += sl.total_rows;
            if (sl.global_min < gmin) gmin = sl.global_min;
            if (sl.global_max > gmax) gmax = sl.global_max;
            out.total_sum += sl.total_sum;
        }
        if (out.num_groups > 0) {
            out.global_min = gmin;
            out.global_max = gmax;
        }
        return out;
    }

    /// G29 (`v2.3.0`): Parallel deterministic (`1T == 4T == 8T`) materialized Group-By over
    /// sorted/RLE `EGRPH05` / `EGRPH03` columns returning ordered `[]GroupAgg`!
    pub noinline fn groupBySortedParallel(
        self: *const TableView,
        allocator: Allocator,
        key_col: usize,
        val_col: usize,
        pool: ?*ParallelPool,
    ) Allocator.Error![]GroupAgg {
        if (key_col >= self.arity or val_col >= self.arity or self.num_rows == 0) return &.{};
        const km = self.col_meta[key_col];
        const vm = self.col_meta[val_col];
        const all_alive = (self.live_rows == self.num_rows);

        // Direct lock-free parallel materialization when RLE-sorted & all-alive (`out[rs..re]`)!
        if (km.enc == .rle_sorted and all_alive and pool != null and pool.?.num_workers > 1 and km.meta_u32 >= 64) {
            const n_runs: usize = km.meta_u32;
            const out = try allocator.alloc(GroupAgg, n_runs);
            const p = pool.?;
            const nw: usize = @min(p.num_workers, 64);
            const Ctx = struct {
                t: *const TableView,
                key_col: usize,
                val_col: usize,
                vm: ColMeta,
                n_runs: usize,
                nw: usize,
                out: []GroupAgg,
            };
            var ctx = Ctx{
                .t = self,
                .key_col = key_col,
                .val_col = val_col,
                .vm = vm,
                .n_runs = n_runs,
                .nw = nw,
                .out = out,
            };
            const worker = struct {
                fn run(raw: *anyopaque, wid: usize, _: usize) void {
                    const c: *Ctx = @ptrCast(@alignCast(raw));
                    if (wid >= c.nw) return;
                    const t = c.t;
                    const kbase = t.col_offs[c.key_col];
                    const vbase = t.col_offs[c.val_col];
                    const rs = (c.n_runs * wid) / c.nw;
                    const re = (c.n_runs * (wid + 1)) / c.nw;
                    var cur_start: usize = if (rs == 0) 0 else readU32(t.bytes, kbase + (rs - 1) * 8 + 4);
                    for (rs..re) |ri| {
                        const key = readU32(t.bytes, kbase + ri * 8);
                        const run_end: usize = readU32(t.bytes, kbase + ri * 8 + 4);
                        const run_start = cur_start;
                        cur_start = run_end;
                        const cnt: u64 = @intCast(run_end - run_start);
                        if (c.vm.enc == .bitpacked) {
                            const a = aggBitpackedRun(t, vbase, c.vm.bw, c.vm.meta_u32, run_start, run_end);
                            c.out[ri] = .{ .key = key, .count = cnt, .min_val = a.min_v, .max_val = a.max_v, .sum_val = a.sum_v };
                        } else {
                            var min_v: u32 = std.math.maxInt(u32);
                            var max_v: u32 = 0;
                            var sum_v: u64 = 0;
                            for (run_start..run_end) |r| {
                                const v = t.readColUnchecked(c.val_col, @intCast(r));
                                if (v < min_v) min_v = v;
                                if (v > max_v) max_v = v;
                                sum_v += v;
                            }
                            c.out[ri] = .{ .key = key, .count = cnt, .min_val = min_v, .max_val = max_v, .sum_val = sum_v };
                        }
                    }
                }
            }.run;
            p.dispatch(@ptrCast(&ctx), worker);
            return out;
        }

        // Fallback streaming materialization (exact parity for non-RLE / deleted tables)
        var list: std.ArrayList(GroupAgg) = .empty;
        errdefer list.deinit(allocator);
        var cur = self.groupBySorted(key_col, val_col);
        while (cur.next()) |g| try list.append(allocator, g);
        return list.toOwnedSlice(allocator);
    }

    /// Open a zero-allocation range-scan cursor over `lo <= col <= hi` (`is_sorted_hint == null` auto-detects).
    pub fn scanRange(self: *const TableView, col: usize, lo: u32, hi: u32, is_sorted_hint: ?bool) ColRangeCursor {
        const sorted = is_sorted_hint orelse self.isColMonotonic(col);
        const start: u32 = if (sorted and col < self.arity and lo <= hi) self.lowerBoundCol(col, lo) else 0;
        return .{ .table = self, .col = col, .lo = lo, .hi = hi, .pos = start, .sorted = sorted };
    }

    /// G27/G28 (`v2.2.0`): Zero-allocation multi-predicate SIMD-accelerated filtered scan cursor!
    pub const FilterCursor = struct {
        table: *const TableView,
        filters: [4]ColFilter = undefined,
        num_filters: u8 = 0,
        pos: u32 = 0,

        pub fn next(self: *FilterCursor) ?u32 {
            const t = self.table;
            const n = t.num_rows;
            if (self.num_filters == 0) {
                while (self.pos < n) {
                    const r = self.pos;
                    self.pos += 1;
                    if (t.isAlive(r)) return r;
                }
                return null;
            }
            const f0 = self.filters[0];
            if (f0.col >= t.arity) return null;
            const m0_meta = t.col_meta[f0.col];
            const base0 = t.col_offs[f0.col];
            const V = @Vector(4, u32);
            const lo0: V = @splat(f0.lo);
            const hi0: V = @splat(f0.hi);

            var i: usize = self.pos;
            if (m0_meta.enc == .raw_u32) {
                while (i + 4 <= n) : (i += 4) {
                    const v0: V = .{
                        readU32(t.bytes, base0 + i * 4),
                        readU32(t.bytes, base0 + (i + 1) * 4),
                        readU32(t.bytes, base0 + (i + 2) * 4),
                        readU32(t.bytes, base0 + (i + 3) * 4),
                    };
                    const m0 = evalFilterSimd(f0.op, v0, lo0, hi0);
                    if (@reduce(.Or, m0)) {
                        inline for (0..4) |lane| {
                            if (m0[lane]) {
                                const row: u32 = @intCast(i + lane);
                                if (t.isAlive(row) and self.matchRest(row)) {
                                    self.pos = row + 1;
                                    return row;
                                }
                            }
                        }
                    }
                }
            } else {
                while (i + 4 <= n) : (i += 4) {
                    const v0: V = .{
                        t.readColUnchecked(f0.col, @intCast(i)),
                        t.readColUnchecked(f0.col, @intCast(i + 1)),
                        t.readColUnchecked(f0.col, @intCast(i + 2)),
                        t.readColUnchecked(f0.col, @intCast(i + 3)),
                    };
                    const m0 = evalFilterSimd(f0.op, v0, lo0, hi0);
                    if (@reduce(.Or, m0)) {
                        inline for (0..4) |lane| {
                            if (m0[lane]) {
                                const row: u32 = @intCast(i + lane);
                                if (t.isAlive(row) and self.matchRest(row)) {
                                    self.pos = row + 1;
                                    return row;
                                }
                            }
                        }
                    }
                }
            }
            while (i < n) : (i += 1) {
                const row: u32 = @intCast(i);
                const val0 = t.readColUnchecked(f0.col, row);
                if (f0.evalScalar(val0) and t.isAlive(row) and self.matchRest(row)) {
                    self.pos = row + 1;
                    return row;
                }
            }
            self.pos = n;
            return null;
        }

        fn matchRest(self: *const FilterCursor, row: u32) bool {
            const t = self.table;
            var fi: usize = 1;
            while (fi < self.num_filters) : (fi += 1) {
                const flt = self.filters[fi];
                if (flt.col >= t.arity) return false;
                const val = t.readColUnchecked(flt.col, row);
                if (!flt.evalScalar(val)) return false;
            }
            return true;
        }

        pub fn countAll(self: *FilterCursor) u64 {
            var cnt: u64 = 0;
            while (self.next() != null) cnt += 1;
            return cnt;
        }
    };

    /// Open a zero-allocation multi-predicate SIMD filtered scan cursor (up to 4 column predicates).
    pub fn scanFilter(self: *const TableView, filters: []const ColFilter) FilterCursor {
        var cur = FilterCursor{ .table = self };
        const nf = @min(filters.len, 4);
        cur.num_filters = @intCast(nf);
        for (0..nf) |i| cur.filters[i] = filters[i];
        return cur;
    }

    /// Open a zero-allocation hash-free sorted-key streaming Group-By cursor (`min`, `max`, `sum`, `count`).
    pub fn groupBySorted(self: *const TableView, key_col: usize, val_col: usize) ReadOnlyGroupByCursor {
        return ReadOnlyGroupByCursor.init(self, key_col, val_col);
    }

    /// `O(log N + K)` zero-allocation single-key aggregate (`count`, `min`, `max`, `sum`) on a
    /// sorted `key_col` directly over `EGRPH03` or compressed `EGRPH05` bytes!
    pub fn groupByKeyAgg(self: *const TableView, key_col: usize, val_col: usize, target_key: u32) ?GroupAgg {
        if (key_col >= self.arity or val_col >= self.arity) return null;
        const n = self.num_rows;
        var r: usize = self.lowerBoundCol(key_col, target_key);
        var count: u64 = 0;
        var min_v: u32 = std.math.maxInt(u32);
        var max_v: u32 = 0;
        var sum_v: u64 = 0;
        while (r < n) : (r += 1) {
            const ru: u32 = @intCast(r);
            const k = self.readColUnchecked(key_col, ru);
            if (k != target_key) break;
            if (!self.isAlive(ru)) continue;
            const v = self.readColUnchecked(val_col, ru);
            count += 1;
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
            sum_v += v;
        }
        if (count == 0) return null;
        return .{ .key = target_key, .count = count, .min_val = min_v, .max_val = max_v, .sum_val = sum_v };
    }
};

/// G27 (`v2.1.0`): Column filter predicate for zero-allocation NEON SIMD `TableView.scanFilter`.
pub const ColFilter = struct {
    pub const Op = enum(u8) { eq, neq, lt, le, gt, ge, between };
    col: usize,
    op: Op,
    lo: u32,
    hi: u32 = 0,

    pub fn eq(col: usize, val: u32) ColFilter {
        return .{ .col = col, .op = .eq, .lo = val, .hi = val };
    }
    pub fn between(col: usize, lo: u32, hi: u32) ColFilter {
        return .{ .col = col, .op = .between, .lo = lo, .hi = hi };
    }
    pub fn ge(col: usize, val: u32) ColFilter {
        return .{ .col = col, .op = .ge, .lo = val };
    }
    pub fn le(col: usize, val: u32) ColFilter {
        return .{ .col = col, .op = .le, .lo = val };
    }
    pub fn gt(col: usize, val: u32) ColFilter {
        return .{ .col = col, .op = .gt, .lo = val };
    }
    pub fn lt(col: usize, val: u32) ColFilter {
        return .{ .col = col, .op = .lt, .lo = val };
    }

    pub inline fn evalScalar(self: ColFilter, v: u32) bool {
        return switch (self.op) {
            .eq => v == self.lo,
            .neq => v != self.lo,
            .lt => v < self.lo,
            .le => v <= self.lo,
            .gt => v > self.lo,
            .ge => v >= self.lo,
            .between => v >= self.lo and v <= self.hi,
        };
    }
};

inline fn evalFilterSimd(op: ColFilter.Op, v: @Vector(4, u32), lo: @Vector(4, u32), hi: @Vector(4, u32)) @Vector(4, bool) {
    return switch (op) {
        .eq => v == lo,
        .neq => v != lo,
        .lt => v < lo,
        .le => v <= lo,
        .gt => v > lo,
        .ge => v >= lo,
        .between => (v >= lo) & (v <= hi),
    };
}

/// G27 (`v2.1.0`): Streaming Group-By aggregate result emitted by `ReadOnlyGroupByCursor`.
pub const GroupAgg = struct {
    key: u32,
    count: u64,
    min_val: u32,
    max_val: u32,
    sum_val: u64,
};

/// G29 (`v2.3.0`): Zero-allocation global summary returned by `groupBySortedSummaryParallel`.
pub const GroupBySummary = struct {
    num_groups: u64 = 0,
    total_rows: u64 = 0,
    global_min: u32 = 0,
    global_max: u32 = 0,
    total_sum: u64 = 0,
};

/// G27 (`v2.1.0`): Zero-allocation, hash-free sorted-key streaming Group-By cursor (`min`, `max`, `sum`, `count`).
/// Streams `GroupAgg` entries in a single sequential cache-friendly pass directly over immutable `EGRPH03`
/// columnar slices (`0` hash maps, `0` heap bytes!).
pub const ReadOnlyGroupByCursor = struct {
    table: *const TableView,
    key_col: usize,
    val_col: usize,
    pos: u32 = 0,
    run_idx: u32 = 0,

    pub fn init(table: *const TableView, key_col: usize, val_col: usize) ReadOnlyGroupByCursor {
        return .{ .table = table, .key_col = key_col, .val_col = val_col, .pos = 0, .run_idx = 0 };
    }

    pub fn next(self: *ReadOnlyGroupByCursor) ?GroupAgg {
        const t = self.table;
        if (self.key_col >= t.arity or self.val_col >= t.arity) return null;
        const n = t.num_rows;
        const km = t.col_meta[self.key_col];
        const vm = t.col_meta[self.val_col];
        const kbase = t.col_offs[self.key_col];
        const vbase = t.col_offs[self.val_col];
        const all_alive = (t.live_rows == n);

        // G28 (`v2.2.0`): RLE-Direct Super-Fast Path! Each run `(key, run_end)` IS a complete group
        // (zero per-row key reads or RLE binary searches even when some rows are deleted!).
        if (km.enc == .rle_sorted) {
            const n_runs = km.meta_u32;
            while (self.run_idx < n_runs) {
                const key = readU32(t.bytes, kbase + @as(usize, self.run_idx) * 8);
                const run_end = readU32(t.bytes, kbase + @as(usize, self.run_idx) * 8 + 4);
                const run_start = self.pos;
                self.run_idx += 1;
                self.pos = run_end;
                if (run_start >= run_end) continue;

                var count: u64 = 0;
                var min_v: u32 = std.math.maxInt(u32);
                var max_v: u32 = 0;
                var sum_v: u64 = 0;
                if (all_alive) {
                    count = run_end - run_start;
                    if (vm.enc == .bitpacked) {
                        const vb = vm.meta_u32;
                        const bw = vm.bw;
                        var min_d: u32 = std.math.maxInt(u32);
                        var max_d: u32 = 0;
                        var sum_d: u64 = 0;
                        var r: usize = run_start;
                        while (r < run_end) : (r += 1) {
                            const d = snap.unpackBitsFromBytes(t.bytes, vbase, r, bw);
                            if (d < min_d) min_d = d;
                            if (d > max_d) max_d = d;
                            sum_d += d;
                        }
                        min_v = vb +% min_d;
                        max_v = vb +% max_d;
                        sum_v = sum_d + count * @as(u64, vb);
                    } else {
                        var r: u32 = run_start;
                        while (r < run_end) : (r += 1) {
                            const v = t.readColUnchecked(self.val_col, r);
                            if (v < min_v) min_v = v;
                            if (v > max_v) max_v = v;
                            sum_v += v;
                        }
                    }
                } else {
                    var r: u32 = run_start;
                    while (r < run_end) : (r += 1) {
                        if (!t.isAlive(r)) continue;
                        const v = t.readColUnchecked(self.val_col, r);
                        count += 1;
                        if (v < min_v) min_v = v;
                        if (v > max_v) max_v = v;
                        sum_v += v;
                    }
                }
                if (count > 0) {
                    return .{ .key = key, .count = count, .min_val = min_v, .max_val = max_v, .sum_val = sum_v };
                }
            }
            return null;
        }

        while (self.pos < n and !all_alive and !t.isAlive(self.pos)) : (self.pos += 1) {}
        if (self.pos >= n) return null;

        const first_r = self.pos;
        const key = t.readColUnchecked(self.key_col, first_r);
        const v0 = t.readColUnchecked(self.val_col, first_r);
        var count: u64 = 1;
        var min_v: u32 = v0;
        var max_v: u32 = v0;
        var sum_v: u64 = v0;
        var r: usize = first_r + 1;

        if (all_alive and km.enc == .raw_u32 and vm.enc == .raw_u32) {
            while (r < n) : (r += 1) {
                const k = readU32(t.bytes, kbase + r * 4);
                if (k != key) break;
                const v = readU32(t.bytes, vbase + r * 4);
                count += 1;
                if (v < min_v) min_v = v;
                if (v > max_v) max_v = v;
                sum_v += v;
            }
        } else if (all_alive) {
            while (r < n) : (r += 1) {
                const ru: u32 = @intCast(r);
                const k = t.readColUnchecked(self.key_col, ru);
                if (k != key) break;
                const v = t.readColUnchecked(self.val_col, ru);
                count += 1;
                if (v < min_v) min_v = v;
                if (v > max_v) max_v = v;
                sum_v += v;
            }
        } else {
            while (r < n) : (r += 1) {
                const ru: u32 = @intCast(r);
                if (!t.isAlive(ru)) continue;
                const k = t.readColUnchecked(self.key_col, ru);
                if (k != key) break;
                const v = t.readColUnchecked(self.val_col, ru);
                count += 1;
                if (v < min_v) min_v = v;
                if (v > max_v) max_v = v;
                sum_v += v;
            }
        }
        self.pos = @intCast(r);
        return .{ .key = key, .count = count, .min_val = min_v, .max_val = max_v, .sum_val = sum_v };
    }
};

/// G27/G28 (`v2.2.0`): Zero-allocation streaming Semi-Join cursor (`left ⋉ right` on `left[lc] == right[rc]`).
/// Supports both `EGRPH03` and compressed `EGRPH05` (with O(num_runs) RLE-direct merge counting!).
pub const ReadOnlySemiJoin = struct {
    left: *const TableView,
    left_col: usize,
    right: *const TableView,
    right_col: usize,
    left_sorted: bool,
    right_sorted: bool,
    left_pos: u32 = 0,
    right_pos: u32 = 0,

    pub fn init(left: *const TableView, left_col: usize, right: *const TableView, right_col: usize) ReadOnlySemiJoin {
        return .{
            .left = left,
            .left_col = left_col,
            .right = right,
            .right_col = right_col,
            .left_sorted = left.isColMonotonic(left_col),
            .right_sorted = right.isColMonotonic(right_col),
        };
    }

    pub fn initWithSortHints(
        left: *const TableView,
        left_col: usize,
        right: *const TableView,
        right_col: usize,
        left_sorted: bool,
        right_sorted: bool,
    ) ReadOnlySemiJoin {
        return .{
            .left = left,
            .left_col = left_col,
            .right = right,
            .right_col = right_col,
            .left_sorted = left_sorted,
            .right_sorted = right_sorted,
        };
    }

    pub fn next(self: *ReadOnlySemiJoin) ?u32 {
        const l = self.left;
        const r = self.right;
        if (self.left_col >= l.arity or self.right_col >= r.arity) return null;

        if (self.left_sorted and self.right_sorted) {
            const rn = r.num_rows;
            while (self.left_pos < l.num_rows) {
                const lr = self.left_pos;
                self.left_pos += 1;
                if (!l.isAlive(lr)) continue;
                const lk = l.readColUnchecked(self.left_col, lr);
                while (self.right_pos < rn) {
                    const rk = r.readColUnchecked(self.right_col, self.right_pos);
                    if (rk < lk or !r.isAlive(self.right_pos)) {
                        self.right_pos += 1;
                    } else {
                        break;
                    }
                }
                if (self.right_pos >= rn) {
                    self.left_pos = l.num_rows;
                    return null;
                }
                const rk = r.readColUnchecked(self.right_col, self.right_pos);
                if (rk == lk) return lr;
            }
            return null;
        }

        while (self.left_pos < l.num_rows) {
            const lr = self.left_pos;
            self.left_pos += 1;
            if (!l.isAlive(lr)) continue;
            const lk = l.readColUnchecked(self.left_col, lr);
            if (r.existsEq(self.right_col, lk, self.right_sorted)) return lr;
        }
        return null;
    }

    // Resolve raw-column metadata once per join, not for every emitted row.
    // Sorted duplicate runs let four-lane comparisons count/skip whole runs without
    // constructing a generic row cursor or branching through compressed decoders.
    noinline fn countRawSorted(self: *ReadOnlySemiJoin) u64 {
        const l = self.left;
        const r = self.right;
        const lb = l.col_offs[self.left_col];
        const rb = r.col_offs[self.right_col];
        const all_left_alive = l.live_rows == l.num_rows;
        const all_right_alive = r.live_rows == r.num_rows;
        var count: u64 = 0;
        while (self.left_pos < l.num_rows) {
            const start = self.left_pos;
            const key = readU32(l.bytes, lb + @as(usize, start) * 4);
            while (self.right_pos < r.num_rows) {
                const rk = readU32(r.bytes, rb + @as(usize, self.right_pos) * 4);
                if (rk < key or (!all_right_alive and !r.isAlive(self.right_pos))) {
                    self.right_pos += 1;
                } else break;
            }
            const matches = self.right_pos < r.num_rows and
                readU32(r.bytes, rb + @as(usize, self.right_pos) * 4) == key;
            var end = start;
            const kv: @Vector(4, u32) = @splat(key);
            while (l.num_rows - end >= 4) : (end += 4) {
                const off = lb + @as(usize, end) * 4;
                const values: @Vector(4, u32) = .{
                    readU32(l.bytes, off),     readU32(l.bytes, off + 4),
                    readU32(l.bytes, off + 8), readU32(l.bytes, off + 12),
                };
                if (!@reduce(.And, values == kv)) break;
            }
            while (end < l.num_rows and readU32(l.bytes, lb + @as(usize, end) * 4) == key) : (end += 1) {}
            if (matches) {
                if (all_left_alive) {
                    count += end - start;
                } else {
                    for (start..end) |row| if (l.isAlive(@intCast(row))) {
                        count += 1;
                    };
                }
            }
            self.left_pos = end;
        }
        return count;
    }

    pub fn countAll(self: *ReadOnlySemiJoin) u64 {
        const l = self.left;
        const r = self.right;
        if (self.left_col >= l.arity or self.right_col >= r.arity) return 0;
        // G28 (`v2.2.0`): O(num_runs) RLE-direct Semi-Join count on compressed `EGRPH05`
        // (works both when all_alive AND with deleted rows via fast alive-bit range scan!).
        const lm = l.col_meta[self.left_col];
        if (lm.enc == .raw_u32 and r.col_meta[self.right_col].enc == .raw_u32 and
            self.left_sorted and self.right_sorted) return self.countRawSorted();
        if (lm.enc == .rle_sorted and self.left_pos == 0) {
            const lbase = l.col_offs[self.left_col];
            const n_runs = lm.meta_u32;
            const all_alive = (l.live_rows == l.num_rows);
            var cnt: u64 = 0;
            var prev_end: u32 = 0;
            for (0..n_runs) |ri| {
                const key = readU32(l.bytes, lbase + ri * 8);
                const end_r = readU32(l.bytes, lbase + ri * 8 + 4);
                if (r.existsEq(self.right_col, key, self.right_sorted)) {
                    if (all_alive) {
                        cnt += end_r - prev_end;
                    } else {
                        var row: u32 = prev_end;
                        while (row < end_r) : (row += 1) {
                            if (l.isAlive(row)) cnt += 1;
                        }
                    }
                }
                prev_end = end_r;
            }
            self.left_pos = l.num_rows;
            return cnt;
        }
        var c: u64 = 0;
        while (self.next() != null) c += 1;
        return c;
    }

    /// G29 (`v2.3.0`): Zero-allocation parallel partitioned Semi-Join count across `ParallelPool`
    /// directly over compressed `EGRPH05` / `EGRPH03` columns (`1T == 4T == 8T` bit-exact!).
    pub noinline fn countAllParallel(
        left: *const TableView,
        left_col: usize,
        right: *const TableView,
        right_col: usize,
        pool: ?*ParallelPool,
    ) u64 {
        if (left_col >= left.arity or right_col >= right.arity or left.num_rows == 0 or right.num_rows == 0) return 0;
        const lm = left.col_meta[left_col];
        const work_units: usize = if (lm.enc == .rle_sorted) lm.meta_u32 else left.num_rows;
        if (pool == null or pool.?.num_workers <= 1 or work_units < 512) {
            var cur = ReadOnlySemiJoin.init(left, left_col, right, right_col);
            return cur.countAll();
        }

        const p = pool.?;
        const nw: usize = @min(p.num_workers, 64);
        const right_sorted = right.isColMonotonic(right_col);
        const all_alive = (left.live_rows == left.num_rows);

        const Ctx = struct {
            l: *const TableView,
            lc: usize,
            r: *const TableView,
            rc: usize,
            lm: ColMeta,
            right_sorted: bool,
            all_alive: bool,
            nw: usize,
            slots: [64][8]u64 = [_][8]u64{.{0} ** 8} ** 64,
        };
        var ctx = Ctx{
            .l = left,
            .lc = left_col,
            .r = right,
            .rc = right_col,
            .lm = lm,
            .right_sorted = right_sorted,
            .all_alive = all_alive,
            .nw = nw,
        };
        const worker = struct {
            fn run(raw: *anyopaque, wid: usize, _: usize) void {
                const c: *Ctx = @ptrCast(@alignCast(raw));
                if (wid >= c.nw) return;
                const l = c.l;
                const r = c.r;
                var cnt: u64 = 0;
                if (c.lm.enc == .rle_sorted) {
                    const n_runs: usize = c.lm.meta_u32;
                    const base = l.col_offs[c.lc];
                    const rs = (n_runs * wid) / c.nw;
                    const re = (n_runs * (wid + 1)) / c.nw;
                    if (rs >= re) return;
                    var prev_end: u32 = if (rs == 0) 0 else readU32(l.bytes, base + (rs - 1) * 8 + 4);
                    for (rs..re) |ri| {
                        const key = readU32(l.bytes, base + ri * 8);
                        const end_r = readU32(l.bytes, base + ri * 8 + 4);
                        if (r.existsEq(c.rc, key, c.right_sorted)) {
                            if (c.all_alive) {
                                cnt += end_r - prev_end;
                            } else {
                                var row: u32 = prev_end;
                                while (row < end_r) : (row += 1) {
                                    if (l.isAlive(row)) cnt += 1;
                                }
                            }
                        }
                        prev_end = end_r;
                    }
                } else {
                    const tot: usize = l.num_rows;
                    const s = (tot * wid) / c.nw;
                    const e = (tot * (wid + 1)) / c.nw;
                    for (s..e) |row| {
                        const ru: u32 = @intCast(row);
                        if (!c.all_alive and !l.isAlive(ru)) continue;
                        const k = l.readColUnchecked(c.lc, ru);
                        if (r.existsEq(c.rc, k, c.right_sorted)) cnt += 1;
                    }
                }
                c.slots[wid][0] = cnt;
            }
        }.run;
        p.dispatch(@ptrCast(&ctx), worker);

        var total: u64 = 0;
        for (0..nw) |w| total += ctx.slots[w][0];
        return total;
    }
};

/// G27/G28 (`v2.2.0`): Zero-allocation streaming Anti-Join cursor (`left ▷ right`: rows of `left`
/// with NO alive matching row in `right`, supporting `EGRPH03` and compressed `EGRPH05`!).
pub const ReadOnlyAntiJoin = struct {
    left: *const TableView,
    left_col: usize,
    right: *const TableView,
    right_col: usize,
    left_sorted: bool,
    right_sorted: bool,
    left_pos: u32 = 0,
    right_pos: u32 = 0,

    pub fn init(left: *const TableView, left_col: usize, right: *const TableView, right_col: usize) ReadOnlyAntiJoin {
        return .{
            .left = left,
            .left_col = left_col,
            .right = right,
            .right_col = right_col,
            .left_sorted = left.isColMonotonic(left_col),
            .right_sorted = right.isColMonotonic(right_col),
        };
    }

    pub fn next(self: *ReadOnlyAntiJoin) ?u32 {
        const l = self.left;
        const r = self.right;
        if (self.left_col >= l.arity or self.right_col >= r.arity) return null;

        if (self.left_sorted and self.right_sorted) {
            const rn = r.num_rows;
            while (self.left_pos < l.num_rows) {
                const lr = self.left_pos;
                self.left_pos += 1;
                if (!l.isAlive(lr)) continue;
                const lk = l.readColUnchecked(self.left_col, lr);
                while (self.right_pos < rn) {
                    const rk = r.readColUnchecked(self.right_col, self.right_pos);
                    if (rk < lk or !r.isAlive(self.right_pos)) {
                        self.right_pos += 1;
                    } else {
                        break;
                    }
                }
                if (self.right_pos >= rn) return lr;
                const rk = r.readColUnchecked(self.right_col, self.right_pos);
                if (rk != lk) return lr;
            }
            return null;
        }

        while (self.left_pos < l.num_rows) {
            const lr = self.left_pos;
            self.left_pos += 1;
            if (!l.isAlive(lr)) continue;
            const lk = l.readColUnchecked(self.left_col, lr);
            if (!r.existsEq(self.right_col, lk, self.right_sorted)) return lr;
        }
        return null;
    }

    pub fn countAll(self: *ReadOnlyAntiJoin) u64 {
        const l = self.left;
        const r = self.right;
        if (self.left_col >= l.arity or self.right_col >= r.arity) return 0;
        const lm = l.col_meta[self.left_col];
        if (lm.enc == .rle_sorted and self.left_pos == 0) {
            const lbase = l.col_offs[self.left_col];
            const n_runs = lm.meta_u32;
            const all_alive = (l.live_rows == l.num_rows);
            var cnt: u64 = 0;
            var prev_end: u32 = 0;
            for (0..n_runs) |ri| {
                const key = readU32(l.bytes, lbase + ri * 8);
                const end_r = readU32(l.bytes, lbase + ri * 8 + 4);
                if (!r.existsEq(self.right_col, key, self.right_sorted)) {
                    if (all_alive) {
                        cnt += end_r - prev_end;
                    } else {
                        var row: u32 = prev_end;
                        while (row < end_r) : (row += 1) {
                            if (l.isAlive(row)) cnt += 1;
                        }
                    }
                }
                prev_end = end_r;
            }
            self.left_pos = l.num_rows;
            return cnt;
        }
        var c: u64 = 0;
        while (self.next() != null) c += 1;
        return c;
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

    /// Zero-allocation pattern descriptor for direct AST pattern lookup over immutable
    /// `EGRPH01` / `EGRPH03` snapshot byte buffers!
    pub const DynPatternSpec = struct {
        op: u16,
        expected_arity: ?u8 = null,
        expected_payload: ?i64 = null,
        /// Optional required op-tag for each child position (`null` = wildcard variable `?x`).
        child_ops: []const ?u16 = &.{},
    };

    pub const PatternHit = struct {
        node_id: u32,
        class_id: u32,
        node: DynNode,
    };

    /// Zero-allocation streaming cursor scanning canonical `DynNode`s matching `spec`
    /// directly over the read-only snapshot byte buffer (`0` heap allocations!).
    pub const PatternCursor = struct {
        view: *const EGraphSubView,
        spec: DynPatternSpec,
        pos: u32 = 0,

        pub fn next(self: *PatternCursor) ?PatternHit {
            const v = self.view;
            if (!v.is_dyn_node_stride) return null;
            while (self.pos < v.num_ids) {
                const id = self.pos;
                self.pos += 1;
                const off = v.nodes_off + @as(usize, id) * dyn_node_wire_stride;
                const op = readU16(v.bytes, off);
                if (op != self.spec.op) continue;
                const arity = v.bytes[off + 26];
                if (arity > DynNode.max_arity) continue;
                if (self.spec.expected_arity) |ea| if (arity != ea) continue;
                const payload = readI64(v.bytes, off + 2);
                if (self.spec.expected_payload) |ep| if (payload != ep) continue;
                if (self.spec.child_ops.len > arity) continue;

                var ch: [DynNode.max_arity]Id = undefined;
                inline for (0..DynNode.max_arity) |ci| {
                    ch[ci] = @enumFromInt(readU32(v.bytes, off + 10 + ci * 4));
                }

                // Verify optional child op constraints via canonical `lookupClass` + `lookupDynNode`!
                var matched = true;
                for (self.spec.child_ops, 0..) |opt_cop, ci| {
                    if (opt_cop) |req_op| {
                        const raw_cid = ch[ci].raw();
                        const canon_cid = v.lookupClass(raw_cid) orelse {
                            matched = false;
                            break;
                        };
                        const raw_nd = v.lookupDynNode(raw_cid);
                        const canon_nd = v.lookupDynNode(canon_cid);
                        const ok_raw = if (raw_nd) |rnd| rnd.op == req_op else false;
                        const ok_canon = if (canon_nd) |cnd| cnd.op == req_op else false;
                        if (!ok_raw and !ok_canon) {
                            matched = false;
                            break;
                        }
                    }
                }
                if (!matched) continue;

                const class_id = v.lookupClass(id) orelse id;
                return .{
                    .node_id = id,
                    .class_id = class_id,
                    .node = .{
                        .op = op,
                        .payload = payload,
                        .children_buf = ch,
                        .arity = arity,
                    },
                };
            }
            return null;
        }

        pub fn countAll(self: *PatternCursor) u64 {
            var c: u64 = 0;
            while (self.next() != null) c += 1;
            return c;
        }
    };

    /// Zero-allocation cursor matching all `DynNode`s with operator `op`.
    pub fn scanByOp(self: *const EGraphSubView, op: u16) PatternCursor {
        return .{ .view = self, .spec = .{ .op = op } };
    }

    /// Zero-allocation cursor matching all `DynNode`s satisfying `spec`.
    pub fn matchPattern(self: *const EGraphSubView, spec: DynPatternSpec) PatternCursor {
        return .{ .view = self, .spec = spec };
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

    // G30 (`v2.4.0`): Optional persistent UTF-8 String/Symbol dictionary inside `EGRPH05`
    sym_count: u32 = 0,
    sym_offs_off: usize = 0,
    sym_data_off: usize = 0,
    sym_data_len: usize = 0,

    // G30 (`v2.4.0`): Optional OS-backed POSIX `mmap` mapping (unmapped cleanly on `deinit()`)
    mmap_backing: ?MmapFile = null,

    /// Zero-allocation open for any `EGRPH01`, `EGRPH03`, or `EGRPH05` snapshot with `<= 16` tables!
    pub noinline fn open(bytes: []const u8, opts: OpenOptions) SnapshotError!ReadOnlyView {
        return openImpl(bytes, opts, null);
    }

    /// Allocator-backed open supporting `> 16` tables (still performs ZERO allocations when `num_tables <= 16`!).
    pub fn openWithAllocator(allocator: Allocator, bytes: []const u8, opts: OpenOptions) SnapshotError!ReadOnlyView {
        return openImpl(bytes, opts, allocator);
    }

    /// G30 (`v2.4.0`): True zero-copy OS-backed POSIX `mmap(PROT_READ, MAP_PRIVATE)` file open!
    /// Skips heap file-reads completely (`0` heap bytes for `<= 16` tables); call `view.deinit()` to `munmap`.
    pub noinline fn openFileMmap(path: []const u8, opts: OpenOptions) MmapError!ReadOnlyView {
        var mf = try MmapFile.openReadOnly(path);
        errdefer mf.deinit();
        var view = try openImpl(mf.slice(), opts, null);
        view.mmap_backing = mf;
        return view;
    }

    /// G30 (`v2.4.0`): Allocator-backed POSIX `mmap` file open supporting `> 16` tables.
    pub noinline fn openFileMmapWithAllocator(allocator: Allocator, path: []const u8, opts: OpenOptions) MmapError!ReadOnlyView {
        var mf = try MmapFile.openReadOnly(path);
        errdefer mf.deinit();
        var view = try openImpl(mf.slice(), opts, allocator);
        view.mmap_backing = mf;
        return view;
    }

    pub inline fn isMmapBacked(self: *const ReadOnlyView) bool {
        return self.mmap_backing != null;
    }

    pub inline fn symbolCount(self: *const ReadOnlyView) usize {
        return self.sym_count;
    }

    /// Zero-copy `O(1)` UTF-8 slice into the persisted `EGRPH05` symbol dictionary!
    pub inline fn symbolSlice(self: *const ReadOnlyView, sym_id: u32) ?[]const u8 {
        if (sym_id >= self.sym_count) return null;
        const s: usize = readU32(self.bytes, self.sym_offs_off + @as(usize, sym_id) * 4);
        const e: usize = readU32(self.bytes, self.sym_offs_off + @as(usize, sym_id + 1) * 4);
        if (e < s or e > self.sym_data_len) return null;
        return self.bytes[self.sym_data_off + s .. self.sym_data_off + e];
    }

    /// Zero-allocation symbol lookup (`name -> sym_id`) directly over the `EGRPH05` dictionary!
    pub fn findSymbolId(self: *const ReadOnlyView, name: []const u8) ?u32 {
        if (self.sym_count == 0) return null;
        // Fast O(log N) probe assuming lexicographically sorted dictionary; fallback to scan if unsorted!
        var lo: usize = 0;
        var hi: usize = self.sym_count;
        while (lo < hi) {
            const mid = lo + ((hi - lo) >> 1);
            const s = self.symbolSlice(@intCast(mid)) orelse return null;
            switch (std.mem.order(u8, s, name)) {
                .eq => return @intCast(mid),
                .lt => lo = mid + 1,
                .gt => hi = mid,
            }
        }
        // Fallback linear scan for caller-supplied unsorted dictionaries
        for (0..self.sym_count) |i| {
            const s = self.symbolSlice(@intCast(i)) orelse continue;
            if (std.mem.eql(u8, s, name)) return @intCast(i);
        }
        return null;
    }

    pub fn deinit(self: *ReadOnlyView) void {
        if (self.extra_tables) |et| {
            if (self.extra_alloc) |a| a.free(et);
        }
        self.extra_tables = null;
        self.extra_alloc = null;
        if (self.mmap_backing) |*mf| {
            mf.deinit();
            self.mmap_backing = null;
        }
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

        // Case 2: `EGRPH03` Database / Unified OR G28 `EGRPH05` Compressed Columnar Database!
        const is_v5 = std.mem.eql(u8, bytes[0..8], &snap.compressed_magic_bytes);
        if (!is_v5 and !std.mem.eql(u8, bytes[0..8], &snap.unified_magic_bytes)) return error.InvalidMagic;

        const payload_end = bytes.len - snap.checksum_size;
        const version = readU32(bytes, 8);
        const expected_ver = if (is_v5) snap.compressed_format_version else snap.unified_format_version;
        if (version != expected_ver) return error.UnsupportedVersion;
        const flags = readU32(bytes, 12);

        var digest: [snap.checksum_size]u8 = undefined;
        @memcpy(&digest, bytes[payload_end..bytes.len]);
        if (opts.verify_sha256) {
            const computed = snap.computeUnifiedDigest(bytes[0..payload_end], flags, opts.pool);
            if (!std.crypto.timing_safe.eql([snap.checksum_size]u8, computed, digest)) {
                return error.ChecksumMismatch;
            }
        }
        const num_tables: usize = readU32(bytes, 16);
        const total_rows = readU32(bytes, 20);
        const hdr_uf_len = readU32(bytes, 24);
        const eg_bytes_len: usize = readU32(bytes, 28);

        if (eg_bytes_len > payload_end - snap.header_size) return error.TruncatedSnapshot;
        const db_end = payload_end - eg_bytes_len;

        var pos: usize = snap.header_size;
        if (pos + 12 > db_end) return error.TruncatedSnapshot;
        const epoch = readU64(bytes, pos);
        pos += 8;
        const uf_parents_len = readU32(bytes, pos);
        pos += 4;
        var uf_parents_off: usize = 0;
        if (is_v5) {
            if (uf_parents_len != hdr_uf_len) return error.CorruptPayload;
            uf_parents_off = pos;
            const p_bytes = @as(usize, uf_parents_len) * 4;
            if (pos + p_bytes + 4 > db_end) return error.TruncatedSnapshot;
            pos += p_bytes;
            const disp_len = readU32(bytes, pos);
            pos += 4;
            const d_bytes = @as(usize, disp_len) * 4;
            if (pos + d_bytes > db_end) return error.TruncatedSnapshot;
            pos += d_bytes;
        } else {
            if (pos + 4 > db_end) return error.TruncatedSnapshot;
            const uf_displaced_len = readU32(bytes, pos);
            pos += 4;
            if (uf_parents_len != hdr_uf_len) return error.CorruptPayload;
            uf_parents_off = pos;
            const uf_bytes = (@as(usize, uf_parents_len) + @as(usize, uf_displaced_len)) * 4;
            if (pos + uf_bytes > db_end) return error.TruncatedSnapshot;
            pos += uf_bytes;
        }

        var view = ReadOnlyView{
            .format = if (is_v5) .database_v5 else if ((flags & snap.flag_unified_has_egraph) != 0 and eg_bytes_len > 0) .unified_v3 else .database_v3,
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
            if (pos + ep_bytes + aw_bytes + sw_bytes > db_end) return error.TruncatedSnapshot;

            pos += ep_bytes;
            const alive_off = pos;
            pos += aw_bytes;
            const sub_off = pos;
            pos += sw_bytes;

            var col_offs: [rel.max_arity]usize = .{0} ** rel.max_arity;
            var col_meta: [rel.max_arity]ColMeta = [_]ColMeta{.{}} ** rel.max_arity;
            var zone_offs: [rel.max_arity]usize = .{0} ** rel.max_arity;
            var num_zones: u32 = 0;

            if (is_v5) {
                if (alive_words == 0 and live_rows != num_rows) return error.CorruptPayload;
                const has_zm = (flags & snap.flag_unified_v5_zonemaps) != 0;
                num_zones = if (has_zm) @intCast((@as(usize, num_rows) + snap.v5_zone_rows - 1) / snap.v5_zone_rows) else 0;
                const zm_bytes: usize = @as(usize, num_zones) * 8;
                for (0..arity) |c| {
                    if (pos + 12 > db_end) return error.TruncatedSnapshot;
                    const enc_raw = bytes[pos];
                    if (enc_raw > 3) return error.CorruptPayload;
                    const enc: snap.ColEncoding = @enumFromInt(enc_raw);
                    const bw = bytes[pos + 1];
                    const dict_len = readU16(bytes, pos + 2);
                    const meta_u32 = readU32(bytes, pos + 4);
                    const pay_len = readU32(bytes, pos + 8);
                    pos += 12;
                    if (pos + pay_len + zm_bytes > db_end) return error.TruncatedSnapshot;
                    switch (enc) {
                        .raw_u32 => if (pay_len != @as(usize, num_rows) * 4) return error.CorruptPayload,
                        .bitpacked => {
                            if (bw > 32) return error.CorruptPayload;
                            const need: usize = if (bw == 0) 0 else ((@as(usize, num_rows) * @as(usize, bw) + 63) / 64) * 8;
                            if (pay_len != need) return error.CorruptPayload;
                        },
                        .dict_bitpacked => {
                            if (dict_len == 0 or dict_len > 256 or bw > 8) return error.CorruptPayload;
                            const need: usize = @as(usize, dict_len) * 4 + (if (bw == 0) 0 else ((@as(usize, num_rows) * @as(usize, bw) + 63) / 64) * 8);
                            if (pay_len != need) return error.CorruptPayload;
                        },
                        .rle_sorted => {
                            if (pay_len != @as(usize, meta_u32) * 8) return error.CorruptPayload;
                        },
                    }
                    col_offs[c] = pos;
                    col_meta[c] = .{ .enc = enc, .bw = bw, .dict_len = dict_len, .meta_u32 = meta_u32 };
                    pos += pay_len;
                    zone_offs[c] = pos;
                    pos += zm_bytes;
                }
            } else {
                const col_stride = @as(usize, num_rows) * 4;
                const cols_total = @as(usize, arity) * col_stride;
                if (pos + cols_total > db_end) return error.TruncatedSnapshot;
                for (0..arity) |c| {
                    col_offs[c] = pos;
                    pos += col_stride;
                }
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
                .col_meta = col_meta,
                .zone_offs = zone_offs,
                .num_zones = num_zones,
            };
        }

        if (is_v5 and (flags & snap.flag_unified_v5_symdict) != 0) {
            if (pos + 4 > db_end) return error.TruncatedSnapshot;
            const n_syms = readU32(bytes, pos);
            pos += 4;
            const offs_off = pos;
            const offs_bytes = (@as(usize, n_syms) + 1) * 4;
            if (pos + offs_bytes > db_end) return error.TruncatedSnapshot;
            const total_text: usize = readU32(bytes, offs_off + @as(usize, n_syms) * 4);
            pos += offs_bytes;
            const data_off = pos;
            if (pos + total_text > db_end) return error.TruncatedSnapshot;
            pos += total_text;
            view.sym_count = n_syms;
            view.sym_offs_off = offs_off;
            view.sym_data_off = data_off;
            view.sym_data_len = total_text;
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

pub const Join2Hit = struct {
    left_row: u32,
    right_row: u32,
    join_key: u32,
};

/// Zero-allocation streaming 2-way equi-join cursor (`left[left_col] == right[right_col]`)
/// executing directly over immutable `EGRPH03` `TableView` byte slices (`0` heap bytes!).
/// Automatically uses `O(log |R|)` binary-search probing when `right[right_col]` is monotonic
/// and ARM64 NEON `@Vector(4, u32)` block probing otherwise!
pub const ReadOnlyEquiJoin2 = struct {
    left: *const TableView,
    left_col: usize,
    right: *const TableView,
    right_col: usize,
    right_sorted: bool,
    left_pos: u32 = 0,
    active_left_row: u32 = 0,
    active_key: u32 = 0,
    right_cursor: TableView.ColEqCursor = undefined,
    has_active: bool = false,

    pub fn init(left: *const TableView, left_col: usize, right: *const TableView, right_col: usize) ReadOnlyEquiJoin2 {
        return initWithSortHint(left, left_col, right, right_col, right.isColMonotonic(right_col));
    }

    pub fn initWithSortHint(
        left: *const TableView,
        left_col: usize,
        right: *const TableView,
        right_col: usize,
        right_sorted: bool,
    ) ReadOnlyEquiJoin2 {
        return .{
            .left = left,
            .left_col = left_col,
            .right = right,
            .right_col = right_col,
            .right_sorted = right_sorted,
        };
    }

    pub fn next(self: *ReadOnlyEquiJoin2) ?Join2Hit {
        if (self.left_col >= self.left.arity or self.right_col >= self.right.arity) return null;
        while (true) {
            if (self.has_active) {
                if (self.right_cursor.next()) |rr| {
                    return .{
                        .left_row = self.active_left_row,
                        .right_row = rr,
                        .join_key = self.active_key,
                    };
                }
                self.has_active = false;
            }
            while (self.left_pos < self.left.num_rows) {
                const lr = self.left_pos;
                self.left_pos += 1;
                if (!self.left.isAlive(lr)) continue;
                const key = self.left.readColUnchecked(self.left_col, lr);
                self.active_left_row = lr;
                self.active_key = key;
                self.right_cursor = self.right.scanEq(self.right_col, key, self.right_sorted);
                self.has_active = true;
                break;
            }
            if (!self.has_active) return null;
        }
    }

    pub fn countAll(self: *ReadOnlyEquiJoin2) u64 {
        var c: u64 = 0;
        while (self.next() != null) c += 1;
        return c;
    }
};

pub const Join3Hit = struct {
    row0: u32,
    row1: u32,
    row2: u32,
    key01: u32,
    key12: u32,
};

/// Zero-allocation streaming 3-way equi-join cursor:
///   `t0[c0] == t1[c1_left]  AND  t1[c1_right] == t2[c2]`
/// executing directly over immutable `EGRPH03` `TableView` byte slices (`0` heap bytes!).
pub const ReadOnlyEquiJoin3 = struct {
    j01: ReadOnlyEquiJoin2,
    t1: *const TableView,
    c1_right: usize,
    t2: *const TableView,
    c2: usize,
    t2_sorted: bool,
    cur01: Join2Hit = undefined,
    cur_k12: u32 = 0,
    t2_cursor: TableView.ColEqCursor = undefined,
    has_active: bool = false,

    pub fn init(
        t0: *const TableView,
        c0: usize,
        t1: *const TableView,
        c1_left: usize,
        c1_right: usize,
        t2: *const TableView,
        c2: usize,
    ) ReadOnlyEquiJoin3 {
        return .{
            .j01 = ReadOnlyEquiJoin2.init(t0, c0, t1, c1_left),
            .t1 = t1,
            .c1_right = c1_right,
            .t2 = t2,
            .c2 = c2,
            .t2_sorted = t2.isColMonotonic(c2),
        };
    }

    pub fn next(self: *ReadOnlyEquiJoin3) ?Join3Hit {
        if (self.c1_right >= self.t1.arity or self.c2 >= self.t2.arity) return null;
        while (true) {
            if (self.has_active) {
                if (self.t2_cursor.next()) |r2| {
                    return .{
                        .row0 = self.cur01.left_row,
                        .row1 = self.cur01.right_row,
                        .row2 = r2,
                        .key01 = self.cur01.join_key,
                        .key12 = self.cur_k12,
                    };
                }
                self.has_active = false;
            }
            const h01 = self.j01.next() orelse return null;
            const k12 = self.t1.readColUnchecked(self.c1_right, h01.right_row);
            self.cur01 = h01;
            self.cur_k12 = k12;
            self.t2_cursor = self.t2.scanEq(self.c2, k12, self.t2_sorted);
            self.has_active = true;
        }
    }

    pub fn countAll(self: *ReadOnlyEquiJoin3) u64 {
        var c: u64 = 0;
        while (self.next() != null) c += 1;
        return c;
    }
};

/// Zero-copy slice index into a single base table's `EGRPH04` delta section!
pub const TableDeltaView = struct {
    arity: u8 = 0,
    added_count: u32 = 0,
    added_rows_off: usize = 0,
    deleted_count: u32 = 0,
    deleted_ids_off: usize = 0,
    subsumed_count: u32 = 0,
    subsumed_ids_off: usize = 0,
    val_upd_count: u32 = 0,
    val_upd_off: usize = 0,

    /// `O(log deleted_count)` binary search checking whether base row `row` was deleted in `EGRPH04`.
    pub fn isDeleted(self: *const TableDeltaView, delta_bytes: []const u8, row: u32) bool {
        if (self.deleted_count == 0) return false;
        var lo: usize = 0;
        var hi: usize = self.deleted_count;
        while (lo < hi) {
            const mid = lo + ((hi - lo) >> 1);
            const v = readU32(delta_bytes, self.deleted_ids_off + mid * 4);
            if (v == row) return true;
            if (v < row) lo = mid + 1 else hi = mid;
        }
        return false;
    }

    /// `O(log val_upd_count)` binary search for an updated semilattice cell value on base `row`, `col`.
    pub fn lookupUpdatedCell(self: *const TableDeltaView, delta_bytes: []const u8, row: u32, col: usize) ?u32 {
        if (self.val_upd_count == 0) return null;
        var lo: usize = 0;
        var hi: usize = self.val_upd_count;
        while (lo < hi) {
            const mid = lo + ((hi - lo) >> 1);
            const off = self.val_upd_off + mid * 12;
            const r = readU32(delta_bytes, off);
            const c = readU32(delta_bytes, off + 4);
            if (r == row and c == col) return readU32(delta_bytes, off + 8);
            if (r < row or (r == row and c < col)) lo = mid + 1 else hi = mid;
        }
        return null;
    }

    /// `O(1)` read of cell `(added_idx, col)` from rows newly appended in `EGRPH04`.
    pub inline fn getAddedCell(self: *const TableDeltaView, delta_bytes: []const u8, added_idx: u32, col: usize) ?u32 {
        if (added_idx >= self.added_count or col >= self.arity) return null;
        const elem_idx = @as(usize, added_idx) * @as(usize, self.arity) + col;
        return readU32(delta_bytes, self.added_rows_off + elem_idx * 4);
    }
};

/// Zero-Copy Chained Read-Only Overlay pairing an `EGRPH03` base `ReadOnlyView` with a
/// verified `EGRPH04` delta-snapshot patch slice (verifying `base_sha256` chain integrity
/// and indexing per-table delta sections with ZERO heap allocations!).
pub const ReadOnlyDeltaOverlay = struct {
    base: ReadOnlyView,
    delta_bytes: []const u8,
    delta_header: snap.DeltaSnapshotHeader,
    table_deltas: [max_inline_tables]TableDeltaView = [_]TableDeltaView{.{}} ** max_inline_tables,
    indexed_tables: usize = 0,

    pub noinline fn open(base_bytes: []const u8, delta_bytes: []const u8, opts: OpenOptions) SnapshotError!ReadOnlyDeltaOverlay {
        const base = try ReadOnlyView.open(base_bytes, opts);
        const dhdr = try snap.verifyDatabaseDeltaSnapshot(delta_bytes);
        if (!std.crypto.timing_safe.eql([snap.checksum_size]u8, base.sha256, dhdr.base_sha256)) {
            return error.BaseChecksumMismatch;
        }

        // Zero-allocation walk of Section A + Section B offsets inside `delta_bytes`!
        const payload_end = delta_bytes.len - snap.checksum_size;
        var pos: usize = 8 + (6 * 4) + snap.checksum_size; // EGRPH04 header = 64 bytes
        if (pos + 16 > payload_end) return error.TruncatedSnapshot;
        pos += 8; // epoch
        pos += 4; // new_uf_len
        const new_uf_merges = readU32(delta_bytes, pos);
        pos += 4;
        const uf_bytes = @as(usize, new_uf_merges) * 8;
        if (pos + uf_bytes > payload_end) return error.TruncatedSnapshot;
        pos += uf_bytes;

        const nb: usize = @min(@as(usize, dhdr.num_base_tables), base.tableCount());
        if (nb > max_inline_tables) return error.CorruptPayload;

        var overlay = ReadOnlyDeltaOverlay{
            .base = base,
            .delta_bytes = delta_bytes,
            .delta_header = dhdr,
            .indexed_tables = nb,
        };

        for (0..nb) |ti| {
            const tv = base.table(ti) orelse return error.CorruptPayload;
            const arity = tv.arity;
            if (pos + 4 > payload_end) return error.TruncatedSnapshot;
            const added_cnt = readU32(delta_bytes, pos);
            pos += 4;
            const added_rows_off = pos;
            const added_rows_bytes = @as(usize, added_cnt) * @as(usize, arity) * 4;
            if (pos + added_rows_bytes + added_cnt > payload_end) return error.TruncatedSnapshot;
            pos += added_rows_bytes + added_cnt;

            if (pos + 4 > payload_end) return error.TruncatedSnapshot;
            const del_cnt = readU32(delta_bytes, pos);
            pos += 4;
            const del_off = pos;
            if (pos + @as(usize, del_cnt) * 4 > payload_end) return error.TruncatedSnapshot;
            pos += @as(usize, del_cnt) * 4;

            if (pos + 4 > payload_end) return error.TruncatedSnapshot;
            const sub_cnt = readU32(delta_bytes, pos);
            pos += 4;
            const sub_off = pos;
            if (pos + @as(usize, sub_cnt) * 4 > payload_end) return error.TruncatedSnapshot;
            pos += @as(usize, sub_cnt) * 4;

            if (pos + 4 > payload_end) return error.TruncatedSnapshot;
            const upd_cnt = readU32(delta_bytes, pos);
            pos += 4;
            const upd_off = pos;
            if (pos + @as(usize, upd_cnt) * 12 > payload_end) return error.TruncatedSnapshot;
            pos += @as(usize, upd_cnt) * 12;

            overlay.table_deltas[ti] = .{
                .arity = arity,
                .added_count = added_cnt,
                .added_rows_off = added_rows_off,
                .deleted_count = del_cnt,
                .deleted_ids_off = del_off,
                .subsumed_count = sub_cnt,
                .subsumed_ids_off = sub_off,
                .val_upd_count = upd_cnt,
                .val_upd_off = upd_off,
            };
        }

        return overlay;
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

    /// Returns the effective live row count of table `ti` (`base.live_rows - deleted + added`).
    pub inline fn effectiveLiveRowCount(self: *const ReadOnlyDeltaOverlay, ti: usize) u32 {
        const tv = self.base.table(ti) orelse return 0;
        if (ti >= self.indexed_tables) return tv.live_rows;
        const td = &self.table_deltas[ti];
        return (tv.live_rows -| td.deleted_count) +| td.added_count;
    }

    /// Checks whether base row `row` of table `ti` is live after applying the `EGRPH04` overlay!
    pub inline fn isBaseRowLive(self: *const ReadOnlyDeltaOverlay, ti: usize, row: u32) bool {
        const tv = self.base.table(ti) orelse return false;
        if (!tv.isAlive(row)) return false;
        if (ti < self.indexed_tables and self.table_deltas[ti].isDeleted(self.delta_bytes, row)) return false;
        return true;
    }

    /// Reads effective cell value for base row `row` (reflecting any `EGRPH04` semilattice merge update!).
    pub fn getEffectiveBaseCell(self: *const ReadOnlyDeltaOverlay, ti: usize, col: usize, row: u32) ?u32 {
        if (!self.isBaseRowLive(ti, row)) return null;
        if (ti < self.indexed_tables) {
            if (self.table_deltas[ti].lookupUpdatedCell(self.delta_bytes, row, col)) |nv| return nv;
        }
        const tv = self.base.table(ti) orelse return null;
        return tv.getCell(col, row);
    }

    /// Zero-allocation live key lookup across BOTH `EGRPH03` base rows (skipping delta-deleted rows
    /// and applying semilattice cell updates) AND newly appended `EGRPH04` delta rows!
    pub fn lookupFirstKey(self: *const ReadOnlyDeltaOverlay, ti: usize, keys: []const u32, out_row: []u32) bool {
        const tv = self.base.table(ti) orelse return false;
        if (keys.len == 0 or keys.len > tv.arity or out_row.len < tv.arity) return false;

        // 1. Check live base rows
        var r: u32 = 0;
        while (r < tv.num_rows) : (r += 1) {
            if (!self.isBaseRowLive(ti, r)) continue;
            var match = true;
            for (keys, 0..) |kv, c| {
                const cv = self.getEffectiveBaseCell(ti, c, r) orelse {
                    match = false;
                    break;
                };
                if (cv != kv) {
                    match = false;
                    break;
                }
            }
            if (match) {
                for (0..tv.arity) |c| {
                    out_row[c] = self.getEffectiveBaseCell(ti, c, r).?;
                }
                return true;
            }
        }
        // 2. Check newly added delta rows (including superseded functional-key updates!)
        if (ti < self.indexed_tables) {
            const td = &self.table_deltas[ti];
            var ai: u32 = 0;
            while (ai < td.added_count) : (ai += 1) {
                var match = true;
                for (keys, 0..) |kv, c| {
                    if (td.getAddedCell(self.delta_bytes, ai, c) != kv) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    for (0..tv.arity) |c| {
                        out_row[c] = td.getAddedCell(self.delta_bytes, ai, c).?;
                    }
                    return true;
                }
            }
        }
        return false;
    }

    /// Zero-allocation live 2-way equi-join count across BOTH `EGRPH03` base rows (minus delta deletes
    /// & applying delta cell updates) AND newly appended `EGRPH04` delta rows!
    pub fn join2Count(self: *const ReadOnlyDeltaOverlay, t_left: usize, col_l: usize, t_right: usize, col_r: usize) u64 {
        const lv = self.base.table(t_left) orelse return 0;
        const rv = self.base.table(t_right) orelse return 0;
        if (col_l >= lv.arity or col_r >= rv.arity) return 0;

        const r_has_upd = (t_right < self.indexed_tables and self.table_deltas[t_right].val_upd_count > 0);
        const r_sorted = !r_has_upd and rv.isColMonotonic(col_r);
        var hits: u64 = 0;

        // Helper closure-style probe of a single left key against live right base + delta rows!
        const probeRight = struct {
            fn count(ov: *const ReadOnlyDeltaOverlay, r_idx: usize, r_tbl: *const TableView, cr: usize, key: u32, sorted: bool, has_upd: bool) u64 {
                var c: u64 = 0;
                if (!has_upd) {
                    var cur = r_tbl.scanEq(cr, key, sorted);
                    while (cur.next()) |rr| {
                        if (r_idx >= ov.indexed_tables or !ov.table_deltas[r_idx].isDeleted(ov.delta_bytes, rr)) c += 1;
                    }
                } else {
                    var rr: u32 = 0;
                    while (rr < r_tbl.num_rows) : (rr += 1) {
                        if (ov.getEffectiveBaseCell(r_idx, cr, rr)) |val| {
                            if (val == key) c += 1;
                        }
                    }
                }
                if (r_idx < ov.indexed_tables) {
                    const rtd = &ov.table_deltas[r_idx];
                    var ai: u32 = 0;
                    while (ai < rtd.added_count) : (ai += 1) {
                        if (rtd.getAddedCell(ov.delta_bytes, ai, cr)) |val| {
                            if (val == key) c += 1;
                        }
                    }
                }
                return c;
            }
        }.count;

        // 1. Live base rows on left
        var lr: u32 = 0;
        while (lr < lv.num_rows) : (lr += 1) {
            if (self.getEffectiveBaseCell(t_left, col_l, lr)) |key| {
                hits += probeRight(self, t_right, rv, col_r, key, r_sorted, r_has_upd);
            }
        }
        // 2. Newly added delta rows on left
        if (t_left < self.indexed_tables) {
            const ltd = &self.table_deltas[t_left];
            var ai: u32 = 0;
            while (ai < ltd.added_count) : (ai += 1) {
                if (ltd.getAddedCell(self.delta_bytes, ai, col_l)) |key| {
                    hits += probeRight(self, t_right, rv, col_r, key, r_sorted, r_has_upd);
                }
            }
        }
        return hits;
    }

    /// G27 (`v2.1.0`): Zero-allocation live range count (`lo <= table[col] <= hi`) across
    /// BOTH `EGRPH03` base rows (respecting `EGRPH04` deletions & semilattice cell updates)
    /// AND newly appended `EGRPH04` delta rows (`0` heap bytes!).
    pub fn scanRangeCount(self: *const ReadOnlyDeltaOverlay, ti: usize, col: usize, lo: u32, hi: u32) u64 {
        const tv = self.base.table(ti) orelse return 0;
        if (col >= tv.arity or lo > hi) return 0;
        var cnt: u64 = 0;

        if (ti < self.indexed_tables and self.table_deltas[ti].deleted_count == 0 and self.table_deltas[ti].val_upd_count == 0) {
            var cur = tv.scanRange(col, lo, hi, null);
            cnt += cur.countAll();
        } else {
            var r: u32 = 0;
            while (r < tv.num_rows) : (r += 1) {
                const v = self.getEffectiveBaseCell(ti, col, r) orelse continue;
                if (v >= lo and v <= hi) cnt += 1;
            }
        }

        if (ti < self.indexed_tables) {
            const td = &self.table_deltas[ti];
            var ar: u32 = 0;
            while (ar < td.added_count) : (ar += 1) {
                const v = td.getAddedCell(self.delta_bytes, ar, col) orelse continue;
                if (v >= lo and v <= hi) cnt += 1;
            }
        }
        return cnt;
    }

    /// G27 (`v2.1.0`): Zero-allocation live single-key aggregate (`count`, `min`, `max`, `sum`)
    /// across BOTH `EGRPH03` base rows and `EGRPH04` delta updates/deletions/insertions (`0` heap bytes!).
    pub fn groupByKeyAgg(self: *const ReadOnlyDeltaOverlay, ti: usize, key_col: usize, val_col: usize, target_key: u32) ?GroupAgg {
        const tv = self.base.table(ti) orelse return null;
        if (key_col >= tv.arity or val_col >= tv.arity) return null;
        var count: u64 = 0;
        var min_v: u32 = std.math.maxInt(u32);
        var max_v: u32 = 0;
        var sum_v: u64 = 0;

        var r: u32 = 0;
        while (r < tv.num_rows) : (r += 1) {
            const k = self.getEffectiveBaseCell(ti, key_col, r) orelse continue;
            if (k != target_key) continue;
            const v = self.getEffectiveBaseCell(ti, val_col, r) orelse continue;
            count += 1;
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
            sum_v += v;
        }
        if (ti < self.indexed_tables) {
            const td = &self.table_deltas[ti];
            var ar: u32 = 0;
            while (ar < td.added_count) : (ar += 1) {
                const k = td.getAddedCell(self.delta_bytes, ar, key_col) orelse continue;
                if (k != target_key) continue;
                const v = td.getAddedCell(self.delta_bytes, ar, val_col) orelse continue;
                count += 1;
                if (v < min_v) min_v = v;
                if (v > max_v) max_v = v;
                sum_v += v;
            }
        }
        if (count == 0) return null;
        return .{ .key = target_key, .count = count, .min_val = min_v, .max_val = max_v, .sum_val = sum_v };
    }

    fn existsLiveValue(self: *const ReadOnlyDeltaOverlay, ti: usize, col: usize, needle: u32) bool {
        const tv = self.base.table(ti) orelse return false;
        if (col >= tv.arity) return false;
        if (ti < self.indexed_tables and self.table_deltas[ti].deleted_count == 0 and self.table_deltas[ti].val_upd_count == 0) {
            if (tv.existsEq(col, needle, tv.isColMonotonic(col))) return true;
        } else {
            var r: u32 = 0;
            while (r < tv.num_rows) : (r += 1) {
                if (self.getEffectiveBaseCell(ti, col, r)) |v| {
                    if (v == needle) return true;
                }
            }
        }
        if (ti < self.indexed_tables) {
            const td = &self.table_deltas[ti];
            var ar: u32 = 0;
            while (ar < td.added_count) : (ar += 1) {
                if (td.getAddedCell(self.delta_bytes, ar, col)) |v| {
                    if (v == needle) return true;
                }
            }
        }
        return false;
    }

    /// G27 (`v2.1.0`): Zero-allocation live Semi-Join count (`t_left[c_left] ∈ t_right[c_right]`)
    /// directly over `EGRPH03` + `EGRPH04` delta overlay (`0` heap bytes!).
    pub fn semiJoinCount(self: *const ReadOnlyDeltaOverlay, tl: usize, cl: usize, tr: usize, cr: usize) u64 {
        const tv_l = self.base.table(tl) orelse return 0;
        const tv_r = self.base.table(tr) orelse return 0;
        if (cl >= tv_l.arity or cr >= tv_r.arity) return 0;
        var cnt: u64 = 0;
        var r: u32 = 0;
        while (r < tv_l.num_rows) : (r += 1) {
            const k = self.getEffectiveBaseCell(tl, cl, r) orelse continue;
            if (self.existsLiveValue(tr, cr, k)) cnt += 1;
        }
        if (tl < self.indexed_tables) {
            const td = &self.table_deltas[tl];
            var ar: u32 = 0;
            while (ar < td.added_count) : (ar += 1) {
                const k = td.getAddedCell(self.delta_bytes, ar, cl) orelse continue;
                if (self.existsLiveValue(tr, cr, k)) cnt += 1;
            }
        }
        return cnt;
    }
};

/// G29 (`v2.3.0`): Maximum number of SHA-256-chained `EGRPH04` deltas stacked in a zero-copy
/// `ReadOnlyDeltaChain` over an `EGRPH05` / `EGRPH03` base snapshot!
pub const max_chain_deltas: usize = 16;

/// G29 (`v2.3.0`): Zero-allocation, zero-copy multi-delta view stacking `0..16` SHA-256-chained
/// `EGRPH04` incremental append-log deltas directly over an `EGRPH05` or `EGRPH03` base snapshot!
///
/// Cryptographically verifies every link (`base.sha256 == d0.base_sha256`,
/// `d0.sha256 == d1.base_sha256`, ..., `d_{k-2}.sha256 == d_{k-1}.base_sha256`) at `open()`
/// with `0` heap allocations, and supports `O(delta)` + parallel NEON SIMD range queries,
/// Semi-Joins, and Group-By aggregations without loading or decompressing the base snapshot!
pub const ReadOnlyDeltaChain = struct {
    base: ReadOnlyView,
    num_deltas: usize = 0,
    delta_bytes: [max_chain_deltas][]const u8 = [_][]const u8{&.{}} ** max_chain_deltas,
    delta_headers: [max_chain_deltas]snap.DeltaSnapshotHeader = undefined,
    table_deltas: [max_chain_deltas][max_inline_tables]TableDeltaView =
        [_][max_inline_tables]TableDeltaView{[_]TableDeltaView{.{}} ** max_inline_tables} ** max_chain_deltas,
    /// `cum_rows[0][ti] = base_rows`, `cum_rows[d+1][ti] = cum_rows[d][ti] + delta[d].added_count`.
    cum_rows: [max_chain_deltas + 1][max_inline_tables]u32 =
        [_][max_inline_tables]u32{[_]u32{0} ** max_inline_tables} ** (max_chain_deltas + 1),
    indexed_tables: usize = 0,
    /// G30 (`v2.4.0`): Optional OS-backed POSIX `mmap` mappings for base + `0..16` deltas!
    mmap_deltas: [max_chain_deltas]?MmapFile = .{null} ** max_chain_deltas,

    /// G30 (`v2.4.0`): True zero-copy OS-backed POSIX `mmap` open for base `EGRPH05`/`EGRPH03`
    /// file + `0..16` SHA-256-chained `EGRPH04` delta files (`0` heap allocations!).
    /// Call `chain.deinit()` to cleanly `munmap` every backing file.
    pub noinline fn openFilesMmap(
        base_path: []const u8,
        delta_paths: []const []const u8,
        opts: OpenOptions,
    ) MmapError!ReadOnlyDeltaChain {
        if (delta_paths.len > max_chain_deltas) return error.UnsupportedVersion;
        var base_mf = try MmapFile.openReadOnly(base_path);
        errdefer base_mf.deinit();

        var delta_mfs: [max_chain_deltas]?MmapFile = .{null} ** max_chain_deltas;
        var delta_slices: [max_chain_deltas][]const u8 = undefined;
        errdefer for (&delta_mfs) |*mm| if (mm.*) |*m| m.deinit();

        for (delta_paths, 0..) |dp, i| {
            const mf = try MmapFile.openReadOnly(dp);
            delta_mfs[i] = mf;
            delta_slices[i] = mf.slice();
        }

        var chain = try open(base_mf.slice(), delta_slices[0..delta_paths.len], opts);
        chain.base.mmap_backing = base_mf;
        chain.mmap_deltas = delta_mfs;
        return chain;
    }

    pub fn deinit(self: *ReadOnlyDeltaChain) void {
        self.base.deinit();
        for (&self.mmap_deltas) |*mm| {
            if (mm.*) |*m| {
                m.deinit();
                mm.* = null;
            }
        }
    }

    pub noinline fn open(
        base_bytes: []const u8,
        deltas: []const []const u8,
        opts: OpenOptions,
    ) SnapshotError!ReadOnlyDeltaChain {
        if (deltas.len > max_chain_deltas) return error.UnsupportedVersion;
        const base = try ReadOnlyView.open(base_bytes, opts);
        const nb = base.tableCount();
        if (nb > max_inline_tables) return error.CorruptPayload;

        var chain = ReadOnlyDeltaChain{
            .base = base,
            .num_deltas = deltas.len,
            .indexed_tables = nb,
        };
        for (0..nb) |ti| {
            const tv = base.table(ti) orelse return error.CorruptPayload;
            chain.cum_rows[0][ti] = tv.num_rows;
        }

        var prev_sha = base.sha256;
        for (deltas, 0..) |db, d| {
            const dhdr = try snap.verifyDatabaseDeltaSnapshot(db);
            if (!std.crypto.timing_safe.eql([snap.checksum_size]u8, prev_sha, dhdr.base_sha256)) {
                return error.BaseChecksumMismatch;
            }
            if (dhdr.num_base_tables < nb) return error.BaseChecksumMismatch;

            chain.delta_bytes[d] = db;
            chain.delta_headers[d] = dhdr;

            const payload_end = db.len - snap.checksum_size;
            var pos: usize = 8 + (6 * 4) + snap.checksum_size;
            if (pos + 16 > payload_end) return error.TruncatedSnapshot;
            pos += 8; // epoch
            pos += 4; // target_uf_len
            const new_uf_merges = readU32(db, pos);
            pos += 4;
            const uf_bytes = @as(usize, new_uf_merges) * 8;
            if (pos + uf_bytes > payload_end) return error.TruncatedSnapshot;
            pos += uf_bytes;

            for (0..nb) |ti| {
                const tv = base.table(ti) orelse return error.CorruptPayload;
                const arity = tv.arity;
                if (pos + 4 > payload_end) return error.TruncatedSnapshot;
                const added_cnt = readU32(db, pos);
                pos += 4;
                const added_rows_off = pos;
                const added_rows_bytes = @as(usize, added_cnt) * @as(usize, arity) * 4;
                if (pos + added_rows_bytes + added_cnt > payload_end) return error.TruncatedSnapshot;
                pos += added_rows_bytes + added_cnt;

                if (pos + 4 > payload_end) return error.TruncatedSnapshot;
                const del_cnt = readU32(db, pos);
                pos += 4;
                const del_off = pos;
                if (pos + @as(usize, del_cnt) * 4 > payload_end) return error.TruncatedSnapshot;
                pos += @as(usize, del_cnt) * 4;

                if (pos + 4 > payload_end) return error.TruncatedSnapshot;
                const sub_cnt = readU32(db, pos);
                pos += 4;
                const sub_off = pos;
                if (pos + @as(usize, sub_cnt) * 4 > payload_end) return error.TruncatedSnapshot;
                pos += @as(usize, sub_cnt) * 4;

                if (pos + 4 > payload_end) return error.TruncatedSnapshot;
                const upd_cnt = readU32(db, pos);
                pos += 4;
                const upd_off = pos;
                if (pos + @as(usize, upd_cnt) * 12 > payload_end) return error.TruncatedSnapshot;
                pos += @as(usize, upd_cnt) * 12;

                chain.table_deltas[d][ti] = .{
                    .arity = arity,
                    .added_count = added_cnt,
                    .added_rows_off = added_rows_off,
                    .deleted_count = del_cnt,
                    .deleted_ids_off = del_off,
                    .subsumed_count = sub_cnt,
                    .subsumed_ids_off = sub_off,
                    .val_upd_count = upd_cnt,
                    .val_upd_off = upd_off,
                };
                chain.cum_rows[d + 1][ti] = chain.cum_rows[d][ti] + added_cnt;
            }
            prev_sha = dhdr.sha256;
        }
        return chain;
    }

    pub inline fn chainLen(self: *const ReadOnlyDeltaChain) usize {
        return self.num_deltas;
    }

    pub inline fn totalRows(self: *const ReadOnlyDeltaChain, ti: usize) u32 {
        if (ti >= self.indexed_tables) return 0;
        return self.cum_rows[self.num_deltas][ti];
    }

    /// Returns whether global row `row` in table `ti` is live after applying all chained deltas.
    pub fn isRowLive(self: *const ReadOnlyDeltaChain, ti: usize, row: u32) bool {
        if (ti >= self.indexed_tables) return false;
        if (row >= self.cum_rows[self.num_deltas][ti]) return false;

        var start_delta: usize = 0;
        if (row < self.cum_rows[0][ti]) {
            const tv = self.base.table(ti) orelse return false;
            if (!tv.isAlive(row)) return false;
            start_delta = 0;
        } else {
            // Find which delta `d` appended `row`
            var d: usize = 0;
            while (d < self.num_deltas and row >= self.cum_rows[d + 1][ti]) : (d += 1) {}
            if (d >= self.num_deltas) return false;
            start_delta = d + 1;
        }

        var k = start_delta;
        while (k < self.num_deltas) : (k += 1) {
            if (self.table_deltas[k][ti].isDeleted(self.delta_bytes[k], row)) return false;
        }
        return true;
    }

    /// Returns the effective cell `(ti, col, row)` across base + `0..16` deltas, or `null` if dead!
    pub fn getEffectiveCell(self: *const ReadOnlyDeltaChain, ti: usize, col: usize, row: u32) ?u32 {
        if (ti >= self.indexed_tables) return null;
        const tv = self.base.table(ti) orelse return null;
        if (col >= tv.arity or row >= self.cum_rows[self.num_deltas][ti]) return null;

        var origin_plus_one: usize = 0; // 0 => base, d+1 => added in delta `d`
        var orig_val: u32 = 0;
        if (row < self.cum_rows[0][ti]) {
            if (!tv.isAlive(row)) return null;
            orig_val = tv.readColUnchecked(col, row);
            origin_plus_one = 0;
        } else {
            var d: usize = 0;
            while (d < self.num_deltas and row >= self.cum_rows[d + 1][ti]) : (d += 1) {}
            if (d >= self.num_deltas) return null;
            const local_ar = row - self.cum_rows[d][ti];
            orig_val = self.table_deltas[d][ti].getAddedCell(self.delta_bytes[d], local_ar, col) orelse return null;
            origin_plus_one = d + 1;
        }

        // Check deletions in any later delta
        var k = origin_plus_one;
        while (k < self.num_deltas) : (k += 1) {
            if (self.table_deltas[k][ti].isDeleted(self.delta_bytes[k], row)) return null;
        }

        // Latest value update wins (reverse walk from `num_deltas - 1` down to `origin_plus_one`)!
        var rk = self.num_deltas;
        while (rk > origin_plus_one) {
            rk -= 1;
            if (self.table_deltas[rk][ti].lookupUpdatedCell(self.delta_bytes[rk], row, col)) |nv| return nv;
        }
        return orig_val;
    }

    fn baseRowTouchedBefore(self: *const ReadOnlyDeltaChain, ti: usize, col: usize, row: u32, before_delta: usize) bool {
        for (0..before_delta) |p| {
            const td = &self.table_deltas[p][ti];
            if (td.isDeleted(self.delta_bytes[p], row)) return true;
            if (td.lookupUpdatedCell(self.delta_bytes[p], row, col) != null) return true;
        }
        return false;
    }

    /// Exact live row count for table `ti` across base + all stacked deltas (`0` heap allocs!).
    pub fn effectiveLiveRowCount(self: *const ReadOnlyDeltaChain, ti: usize) u32 {
        const tv = self.base.table(ti) orelse return 0;
        var live: i64 = @intCast(tv.live_rows);
        const base_n = self.cum_rows[0][ti];
        for (0..self.num_deltas) |d| {
            const td = &self.table_deltas[d][ti];
            const db = self.delta_bytes[d];
            // Adjust for newly deleted base rows (each deleted base row counted once!)
            var di: u32 = 0;
            while (di < td.deleted_count) : (di += 1) {
                const r = readU32(db, td.deleted_ids_off + @as(usize, di) * 4);
                if (r < base_n and tv.isAlive(r)) {
                    var seen_before = false;
                    for (0..d) |p| if (self.table_deltas[p][ti].isDeleted(self.delta_bytes[p], r)) {
                        seen_before = true;
                        break;
                    };
                    if (!seen_before) live -= 1;
                }
            }
            // Count added rows from delta `d` that survive all later deltas
            var ar: u32 = 0;
            while (ar < td.added_count) : (ar += 1) {
                const gr = self.cum_rows[d][ti] + ar;
                if (self.isRowLive(ti, gr)) live += 1;
            }
        }
        return if (live < 0) 0 else @intCast(live);
    }

    /// G29 (`v2.3.0`): Zero-allocation parallel NEON SIMD range count over `EGRPH05`/`EGRPH03`
    /// base + `1..16` chained `EGRPH04` deltas (`O(base/P + total_delta)`!).
    pub noinline fn scanRangeCountParallel(
        self: *const ReadOnlyDeltaChain,
        ti: usize,
        col: usize,
        lo: u32,
        hi: u32,
        pool: ?*ParallelPool,
    ) u64 {
        const tv = self.base.table(ti) orelse return 0;
        if (col >= tv.arity or lo > hi) return 0;
        const base_n = self.cum_rows[0][ti];

        // 1. Fast parallel NEON SIMD / RLE scan over the compressed base snapshot!
        var cnt: i64 = @intCast(tv.scanRangeParallel(col, lo, hi, pool));

        // 2. Exact O(delta) zero-alloc correction for every touched base row (each counted once!)
        for (0..self.num_deltas) |d| {
            const td = &self.table_deltas[d][ti];
            const db = self.delta_bytes[d];

            var di: u32 = 0;
            while (di < td.deleted_count) : (di += 1) {
                const r = readU32(db, td.deleted_ids_off + @as(usize, di) * 4);
                if (r >= base_n or !tv.isAlive(r)) continue;
                if (self.baseRowTouchedBefore(ti, col, r, d)) continue;
                const bv = tv.readColUnchecked(col, r);
                if (bv >= lo and bv <= hi) cnt -= 1;
            }

            var ui: u32 = 0;
            while (ui < td.val_upd_count) : (ui += 1) {
                const off = td.val_upd_off + @as(usize, ui) * 12;
                const r = readU32(db, off);
                const c = readU32(db, off + 4);
                if (c != col or r >= base_n or !tv.isAlive(r)) continue;
                if (td.isDeleted(db, r)) continue;
                if (self.baseRowTouchedBefore(ti, col, r, d)) continue;
                // Ensure no duplicate update for same `(r, col)` earlier in this delta
                var dup_in_d = false;
                var uj: u32 = 0;
                while (uj < ui) : (uj += 1) {
                    const o2 = td.val_upd_off + @as(usize, uj) * 12;
                    if (readU32(db, o2) == r and readU32(db, o2 + 4) == col) {
                        dup_in_d = true;
                        break;
                    }
                }
                if (dup_in_d) continue;

                const bv = tv.readColUnchecked(col, r);
                const base_in = (bv >= lo and bv <= hi);
                const eff = self.getEffectiveCell(ti, col, r);
                const eff_in = if (eff) |ev| (ev >= lo and ev <= hi) else false;
                if (base_in and !eff_in) cnt -= 1 else if (!base_in and eff_in) cnt += 1;
            }
        }

        // 3. Scan newly appended rows across all stacked deltas!
        const tot_n = self.cum_rows[self.num_deltas][ti];
        var gr: u32 = base_n;
        while (gr < tot_n) : (gr += 1) {
            if (self.getEffectiveCell(ti, col, gr)) |ev| {
                if (ev >= lo and ev <= hi) cnt += 1;
            }
        }
        return if (cnt < 0) 0 else @intCast(cnt);
    }

    pub fn scanRangeCount(self: *const ReadOnlyDeltaChain, ti: usize, col: usize, lo: u32, hi: u32) u64 {
        return self.scanRangeCountParallel(ti, col, lo, hi, null);
    }

    /// Zero-allocation exact point existence check across base + `1..16` deltas!
    pub fn existsLiveValue(self: *const ReadOnlyDeltaChain, ti: usize, col: usize, needle: u32) bool {
        const tv = self.base.table(ti) orelse return false;
        if (col >= tv.arity) return false;
        const base_n = self.cum_rows[0][ti];

        // Check added rows first (O(delta), often hot hits!)
        const tot_n = self.cum_rows[self.num_deltas][ti];
        var gr: u32 = base_n;
        while (gr < tot_n) : (gr += 1) {
            if (self.getEffectiveCell(ti, col, gr)) |v| if (v == needle) return true;
        }
        // Check value-updated base rows
        for (0..self.num_deltas) |d| {
            const td = &self.table_deltas[d][ti];
            const db = self.delta_bytes[d];
            var ui: u32 = 0;
            while (ui < td.val_upd_count) : (ui += 1) {
                const off = td.val_upd_off + @as(usize, ui) * 12;
                const r = readU32(db, off);
                const c = readU32(db, off + 4);
                const nv = readU32(db, off + 8);
                if (c == col and nv == needle and r < base_n) {
                    if (self.getEffectiveCell(ti, col, r)) |ev| if (ev == needle) return true;
                }
            }
        }
        // Check base table (using binary search / RLE when monotonic!)
        if (tv.isColMonotonic(col)) {
            var lo_i: usize = 0;
            var hi_i: usize = base_n;
            while (lo_i < hi_i) {
                const mid = lo_i + ((hi_i - lo_i) >> 1);
                if (tv.readColUnchecked(col, @intCast(mid)) < needle) lo_i = mid + 1 else hi_i = mid;
            }
            var r: usize = lo_i;
            while (r < base_n and tv.readColUnchecked(col, @intCast(r)) == needle) : (r += 1) {
                if (self.getEffectiveCell(ti, col, @intCast(r))) |ev| if (ev == needle) return true;
            }
            return false;
        }
        var r: u32 = 0;
        while (r < base_n) : (r += 1) {
            if (tv.readColUnchecked(col, r) == needle) {
                if (self.getEffectiveCell(ti, col, r)) |ev| if (ev == needle) return true;
            }
        }
        return false;
    }

    /// Zero-allocation exact Semi-Join count across base + `1..16` deltas!
    pub fn semiJoinCount(self: *const ReadOnlyDeltaChain, tl: usize, cl: usize, tr: usize, cr: usize) u64 {
        const tv_l = self.base.table(tl) orelse return 0;
        const tv_r = self.base.table(tr) orelse return 0;
        if (cl >= tv_l.arity or cr >= tv_r.arity) return 0;
        var cnt: u64 = 0;
        const tot_l = self.cum_rows[self.num_deltas][tl];
        var r: u32 = 0;
        while (r < tot_l) : (r += 1) {
            const k = self.getEffectiveCell(tl, cl, r) orelse continue;
            if (self.existsLiveValue(tr, cr, k)) cnt += 1;
        }
        return cnt;
    }

    /// Zero-allocation point Group-By aggregate for a single `key` across base + `1..16` deltas!
    pub fn groupByKeyAgg(self: *const ReadOnlyDeltaChain, ti: usize, key_col: usize, val_col: usize, key: u32) ?GroupAgg {
        const tv = self.base.table(ti) orelse return null;
        if (key_col >= tv.arity or val_col >= tv.arity) return null;
        const base_n = self.cum_rows[0][ti];
        var cnt: u64 = 0;
        var min_v: u32 = std.math.maxInt(u32);
        var max_v: u32 = 0;
        var sum_v: u64 = 0;

        // 1. Base rows matching `key` (fast binary-search range when monotonic!)
        if (tv.isColMonotonic(key_col)) {
            var lo_i: usize = 0;
            var hi_i: usize = base_n;
            while (lo_i < hi_i) {
                const mid = lo_i + ((hi_i - lo_i) >> 1);
                if (tv.readColUnchecked(key_col, @intCast(mid)) < key) lo_i = mid + 1 else hi_i = mid;
            }
            var r: usize = lo_i;
            while (r < base_n and tv.readColUnchecked(key_col, @intCast(r)) == key) : (r += 1) {
                const ru: u32 = @intCast(r);
                const eff_k = self.getEffectiveCell(ti, key_col, ru) orelse continue;
                if (eff_k != key) continue;
                const v = self.getEffectiveCell(ti, val_col, ru) orelse continue;
                cnt += 1;
                if (v < min_v) min_v = v;
                if (v > max_v) max_v = v;
                sum_v += v;
            }
            // Also check any base row whose `key_col` was mutated to `key` (if key_col is a value col)
            for (0..self.num_deltas) |d| {
                const td = &self.table_deltas[d][ti];
                const db = self.delta_bytes[d];
                var ui: u32 = 0;
                while (ui < td.val_upd_count) : (ui += 1) {
                    const off = td.val_upd_off + @as(usize, ui) * 12;
                    const ru = readU32(db, off);
                    const c = readU32(db, off + 4);
                    if (c != key_col or ru >= base_n) continue;
                    if (tv.readColUnchecked(key_col, ru) == key) continue;
                    if (self.baseRowTouchedBefore(ti, key_col, ru, d)) continue;
                    const eff_k = self.getEffectiveCell(ti, key_col, ru) orelse continue;
                    if (eff_k != key) continue;
                    const v = self.getEffectiveCell(ti, val_col, ru) orelse continue;
                    cnt += 1;
                    if (v < min_v) min_v = v;
                    if (v > max_v) max_v = v;
                    sum_v += v;
                }
            }
        } else {
            var ru: u32 = 0;
            while (ru < base_n) : (ru += 1) {
                const eff_k = self.getEffectiveCell(ti, key_col, ru) orelse continue;
                if (eff_k != key) continue;
                const v = self.getEffectiveCell(ti, val_col, ru) orelse continue;
                cnt += 1;
                if (v < min_v) min_v = v;
                if (v > max_v) max_v = v;
                sum_v += v;
            }
        }

        // 2. Added rows across all stacked deltas
        const tot_n = self.cum_rows[self.num_deltas][ti];
        var gr: u32 = base_n;
        while (gr < tot_n) : (gr += 1) {
            const eff_k = self.getEffectiveCell(ti, key_col, gr) orelse continue;
            if (eff_k != key) continue;
            const v = self.getEffectiveCell(ti, val_col, gr) orelse continue;
            cnt += 1;
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
            sum_v += v;
        }
        if (cnt == 0) return null;
        return .{ .key = key, .count = cnt, .min_val = min_v, .max_val = max_v, .sum_val = sum_v };
    }
};
