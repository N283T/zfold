//! Pure-Zig A3M multiple sequence alignment (MSA) parser and subsampler for E1-600M.
//!
//! Matches `simplefold2/data/msa.py`:
//! - Strips lowercase insertion letters (`a`–`z`) and `.` (A2M insert gaps) on load.
//! - Row 0 is the query sequence; rows `1..N-1` are homologous alignment rows.
//! - Samples up to `n_msa` unique rows (default 8), removes `-` gaps, filters rows
//!   longer than `max_msa_seqlen`, caps cumulative tokens to `max_tokens - query.len`,
//!   and shuffles them into E1's multi-sequence context.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const max_msa_rows: usize = 10_000;
pub const default_n_msa: usize = 8;
pub const default_max_msa_seqlen: usize = 8192;
pub const default_max_tokens: usize = 1_000_000;

pub const Msa = struct {
    allocator: Allocator,
    /// Aligned rows (insertions stripped; gaps '-' kept). Row 0 is the query.
    rows: [][]u8,
    /// Per-column deletion counts (number of lowercase insertions preceding each column).
    deletions: [][]u16 = &.{},

    pub fn deinit(self: *Msa) void {
        for (self.rows) |r| self.allocator.free(r);
        self.allocator.free(self.rows);
        for (self.deletions) |d| self.allocator.free(d);
        if (self.deletions.len > 0) self.allocator.free(self.deletions);
        self.* = undefined;
    }

    /// Parse an A3M text buffer (insertions `a..z` counted into `deletions`, `.` ignored).
    pub fn parseA3m(allocator: Allocator, data: []const u8, limit: usize) !Msa {
        var rows: std.ArrayList([]u8) = .empty;
        errdefer {
            for (rows.items) |r| allocator.free(r);
            rows.deinit(allocator);
        }
        var dels: std.ArrayList([]u16) = .empty;
        errdefer {
            for (dels.items) |d| allocator.free(d);
            dels.deinit(allocator);
        }

        var cur: std.ArrayList(u8) = .empty;
        defer cur.deinit(allocator);
        var cur_del: std.ArrayList(u16) = .empty;
        defer cur_del.deinit(allocator);
        var pending_del: u16 = 0;
        var in_record = false;

        var lines = std.mem.splitScalar(u8, data, '\n');
        while (lines.next()) |line_raw| {
            const line = std.mem.trim(u8, line_raw, " \t\r");
            if (line.len == 0) continue;
            if (line[0] == '>') {
                if (in_record and cur.items.len > 0) {
                    try rows.append(allocator, try cur.toOwnedSlice(allocator));
                    try dels.append(allocator, try cur_del.toOwnedSlice(allocator));
                    if (rows.items.len >= limit) break;
                }
                cur.clearRetainingCapacity();
                cur_del.clearRetainingCapacity();
                pending_del = 0;
                in_record = true;
            } else if (in_record) {
                for (line) |ch| {
                    if (ch == 0 or ch == ' ' or ch == '\t' or ch == '\r' or ch == '.') continue;
                    if (ch >= 'a' and ch <= 'z') {
                        pending_del +|= 1;
                        continue;
                    }
                    try cur.append(allocator, ch);
                    try cur_del.append(allocator, pending_del);
                    pending_del = 0;
                }
            }
        }
        if (in_record and cur.items.len > 0 and rows.items.len < limit) {
            try rows.append(allocator, try cur.toOwnedSlice(allocator));
            try dels.append(allocator, try cur_del.toOwnedSlice(allocator));
        }

        if (rows.items.len > 0) {
            const width = rows.items[0].len;
            for (rows.items[1..]) |r| {
                if (r.len != width) return error.MsaWidthMismatch;
            }
        }

        return .{
            .allocator = allocator,
            .rows = try rows.toOwnedSlice(allocator),
            .deletions = try dels.toOwnedSlice(allocator),
        };
    }

    pub fn readA3mFile(allocator: Allocator, io: std.Io, path: []const u8, limit: usize) !Msa {
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
        defer allocator.free(raw);
        return parseA3m(allocator, raw, limit);
    }

    /// Sample up to `n_msa` homologous rows (skipping query row 0), strip `-` gaps,
    /// apply length & token budget limits, and return owned gap-free sequences.
    pub fn sampleContext(
        self: *const Msa,
        allocator: Allocator,
        query_len: usize,
        n_msa: usize,
        seed: u64,
    ) ![][]u8 {
        if (self.rows.len <= 1 or n_msa == 0) return try allocator.alloc([]u8, 0);

        const avail = self.rows.len - 1; // rows[1..]
        const n_pick = @min(n_msa, avail);

        // Partial Fisher-Yates to draw `n_pick` unique indices from `0..avail`
        const idx_pool = try allocator.alloc(usize, avail);
        defer allocator.free(idx_pool);
        for (idx_pool, 0..) |*v, i| v.* = i;

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (0..n_pick) |i| {
            const j = i + rng.uintLessThan(usize, avail - i);
            std.mem.swap(usize, &idx_pool[i], &idx_pool[j]);
        }

        var out: std.ArrayList([]u8) = .empty;
        errdefer {
            for (out.items) |s| allocator.free(s);
            out.deinit(allocator);
        }

        var cum_tokens: usize = 0;
        const budget: usize = if (default_max_tokens > query_len) default_max_tokens - query_len else 0;
        for (idx_pool[0..n_pick]) |rel_i| {
            const aligned = self.rows[1 + rel_i];
            var ungapped_len: usize = 0;
            for (aligned) |ch| {
                if (ch != '-') ungapped_len += 1;
            }
            if (ungapped_len == 0 or ungapped_len > default_max_msa_seqlen) continue;
            if (cum_tokens + ungapped_len > budget) break;
            cum_tokens += ungapped_len;

            const seq = try allocator.alloc(u8, ungapped_len);
            var w: usize = 0;
            for (aligned) |ch| {
                if (ch != '-') {
                    seq[w] = ch;
                    w += 1;
                }
            }
            try out.append(allocator, seq);
        }

        return out.toOwnedSlice(allocator);
    }
};

pub fn freeContext(allocator: Allocator, ctx: [][]u8) void {
    for (ctx) |s| allocator.free(s);
    allocator.free(ctx);
}

test "parseA3m strips insertions and samples gap-free homologs" {
    const sample_a3m =
        \\#comment line
        \\>query
        \\ACDEF
        \\>hit1
        \\ACd-eEF.
        \\>hit2
        \\A-DEFxyz
        \\>hit3
        \\GCDEF
        \\
    ;
    var msa = try Msa.parseA3m(std.testing.allocator, sample_a3m, 100);
    defer msa.deinit();
    try std.testing.expectEqual(@as(usize, 4), msa.rows.len);
    try std.testing.expectEqualStrings("ACDEF", msa.rows[0]);
    try std.testing.expectEqualStrings("AC-EF", msa.rows[1]);
    try std.testing.expectEqualStrings("A-DEF", msa.rows[2]);
    try std.testing.expectEqualStrings("GCDEF", msa.rows[3]);

    const ctx = try msa.sampleContext(std.testing.allocator, 5, 2, 42);
    defer freeContext(std.testing.allocator, ctx);
    try std.testing.expectEqual(@as(usize, 2), ctx.len);
    for (ctx) |s| {
        for (s) |ch| try std.testing.expect(ch != '-');
    }
}
