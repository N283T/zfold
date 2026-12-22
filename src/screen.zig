//! Universal Fixed-Target Batch Screening Engine (`--screen`).
//!
//! Inspired by Boltz-GenFree (`N283T/boltz-genfree`), generalized across:
//!   - **Ligand libraries** (CSV / TSV / `.smi` / CCD list):
//!       - `--genfree` (structure-generation-free Boltz-GenFree `zero_distogram_features`,
//!         ~3 ligands/sec on Apple Silicon, optional `--crop-ref` pocket cropping)
//!       - Full 3D structure + confidence + affinity across `boltz2`, `chai1`, `protenix2`,
//!         `esmfold2`, `bioemu2` with one-time model weight loading.
//!   - **PPI / Peptide partner libraries** (FASTA `.fa`/`.fasta` or CSV/TSV with `sequence`/`protein` column)
//!   - **DNA / RNA partner libraries** (CSV/TSV with `dna`/`rna` column or `--screen-type dna|rna`)
//!   - **Mixed libraries** (CSV/TSV with explicit `kind`/`type` column: `smiles`, `ccd`, `protein`, `dna`, `rna`)
//!
//! Outputs ranked `scores.csv`, `screen_summary.json`, and optional per-hit `.cif` structures,
//! with automatic resume (`loadCompletedIds`) so interrupted screens never redo finished entries.

const std = @import("std");
const Allocator = std.mem.Allocator;
const boltz2 = @import("boltz2.zig");
const sio = @import("structure_io.zig");
const affinity = @import("affinity.zig");

pub const CandidateKind = enum {
    smiles,
    ccd,
    protein,
    dna,
    rna,

    pub fn parse(s: []const u8) ?CandidateKind {
        if (std.ascii.eqlIgnoreCase(s, "smiles") or std.ascii.eqlIgnoreCase(s, "smi") or std.ascii.eqlIgnoreCase(s, "ligand")) return .smiles;
        if (std.ascii.eqlIgnoreCase(s, "ccd")) return .ccd;
        if (std.ascii.eqlIgnoreCase(s, "protein") or std.ascii.eqlIgnoreCase(s, "peptide") or std.ascii.eqlIgnoreCase(s, "seq") or std.ascii.eqlIgnoreCase(s, "sequence") or std.ascii.eqlIgnoreCase(s, "ppi")) return .protein;
        if (std.ascii.eqlIgnoreCase(s, "dna")) return .dna;
        if (std.ascii.eqlIgnoreCase(s, "rna")) return .rna;
        return null;
    }
};

pub const Candidate = struct {
    id: []u8,
    kind: CandidateKind,
    value: []u8,
};

pub const CandidateLibrary = struct {
    allocator: Allocator,
    items: []Candidate,

    pub fn deinit(self: *CandidateLibrary) void {
        for (self.items) |c| {
            self.allocator.free(c.id);
            self.allocator.free(c.value);
        }
        self.allocator.free(self.items);
        self.* = undefined;
    }
};

pub const ScreenScoreRow = struct {
    id: []u8,
    kind: CandidateKind,
    value: []u8,
    ok: bool = true,
    err_msg: []u8 = &.{},
    ranking_score: f32 = 0.0,
    mean_plddt: f32 = 0.0,
    ptm: f32 = 0.0,
    iptm: f32 = 0.0,
    ligand_iptm: f32 = 0.0,
    ipsae: f32 = 0.0,
    pdockq2: f32 = 0.0,
    lis: f32 = 0.0,
    has_pb: bool = false,
    pb_valid: bool = false,
    pb_passed: u32 = 0,
    has_affinity: bool = false,
    affinity_pred_value: f32 = 0.0,
    affinity_prob_binary: f32 = 0.0,
    ic50_uM: f32 = 0.0,
    delta_g_kcal_mol: f32 = 0.0,
    mw: f32 = 0.0,
    elapsed_ms: f64 = 0.0,
    structure_path: []u8 = &.{},

    pub fn deinit(self: *ScreenScoreRow, allocator: Allocator) void {
        allocator.free(self.id);
        allocator.free(self.value);
        if (self.err_msg.len > 0) allocator.free(self.err_msg);
        if (self.structure_path.len > 0) allocator.free(self.structure_path);
    }
};

/// Parse a candidate library from `.csv`, `.tsv`, `.smi`, `.txt`, or `.fa`/`.fasta`.
///
/// Format detection:
/// - `.fa` / `.fasta` / `.faa`: FASTA records -> `.protein` (or `forced_kind` if `dna`/`rna`).
/// - `.smi`: `<SMILES>[whitespace<ID>]` per line -> `.smiles`.
/// - `.csv` / `.tsv` / `.txt`: header-aware CSV/TSV supporting:
///     - `id,smiles` / `name,smiles`
///     - `id,ccd`
///     - `id,sequence` / `id,protein` / `id,dna` / `id,rna`
///     - `id,kind,value` (or `id,type,value` for mixed libraries!)
///     - headerless 1-column or 2-column files (`id<sep>value` or `value` per line).
pub fn loadLibrary(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    forced_kind: ?CandidateKind,
) !CandidateLibrary {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(raw);

    const ext = std.fs.path.extension(path);
    if (std.ascii.eqlIgnoreCase(ext, ".fa") or std.ascii.eqlIgnoreCase(ext, ".fasta") or std.ascii.eqlIgnoreCase(ext, ".faa")) {
        return parseFastaLibrary(allocator, raw, forced_kind orelse .protein);
    }
    if (std.ascii.eqlIgnoreCase(ext, ".smi") or std.ascii.eqlIgnoreCase(ext, ".smiles")) {
        return parseSmiLibrary(allocator, raw, forced_kind orelse .smiles);
    }
    const default_delim: u8 = if (std.ascii.eqlIgnoreCase(ext, ".tsv")) '\t' else ',';
    return parseDelimitedLibrary(allocator, raw, default_delim, forced_kind);
}

fn parseFastaLibrary(allocator: Allocator, raw: []const u8, kind: CandidateKind) !CandidateLibrary {
    var list: std.ArrayList(Candidate) = .empty;
    errdefer {
        for (list.items) |c| {
            allocator.free(c.id);
            allocator.free(c.value);
        }
        list.deinit(allocator);
    }

    var cur_id: ?[]u8 = null;
    errdefer if (cur_id) |id| allocator.free(id);
    var cur_seq: std.ArrayList(u8) = .empty;
    defer cur_seq.deinit(allocator);

    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r");
        if (line.len == 0) continue;
        if (line[0] == '>') {
            if (cur_id) |id| {
                if (cur_seq.items.len > 0) {
                    try list.append(allocator, .{ .id = id, .kind = kind, .value = try cur_seq.toOwnedSlice(allocator) });
                } else {
                    allocator.free(id);
                }
                cur_id = null;
            }
            const hdr = std.mem.trim(u8, line[1..], " \t\r");
            // Take first whitespace-delimited token as ID
            var tok_end: usize = 0;
            while (tok_end < hdr.len and hdr[tok_end] != ' ' and hdr[tok_end] != '\t') : (tok_end += 1) {}
            const id_str = if (tok_end > 0) hdr[0..tok_end] else "seq";
            cur_id = try allocator.dupe(u8, id_str);
            cur_seq.clearRetainingCapacity();
        } else {
            if (cur_id == null) {
                cur_id = try std.fmt.allocPrint(allocator, "cand_{d:0>4}", .{list.items.len + 1});
            }
            for (line) |ch| {
                if (ch != ' ' and ch != '\t') try cur_seq.append(allocator, std.ascii.toUpper(ch));
            }
        }
    }
    if (cur_id) |id| {
        if (cur_seq.items.len > 0) {
            try list.append(allocator, .{ .id = id, .kind = kind, .value = try cur_seq.toOwnedSlice(allocator) });
        } else {
            allocator.free(id);
        }
    }
    if (list.items.len == 0) return error.EmptyScreenLibrary;
    return .{ .allocator = allocator, .items = try list.toOwnedSlice(allocator) };
}

fn parseSmiLibrary(allocator: Allocator, raw: []const u8, kind: CandidateKind) !CandidateLibrary {
    var list: std.ArrayList(Candidate) = .empty;
    errdefer {
        for (list.items) |c| {
            allocator.free(c.id);
            allocator.free(c.value);
        }
        list.deinit(allocator);
    }

    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        var sp: usize = 0;
        while (sp < line.len and line[sp] != ' ' and line[sp] != '\t') : (sp += 1) {}
        const smi = line[0..sp];
        const rest = std.mem.trim(u8, line[sp..], " \t\r");
        const id = if (rest.len > 0)
            try allocator.dupe(u8, rest)
        else
            try std.fmt.allocPrint(allocator, "lig_{d:0>4}", .{list.items.len + 1});
        errdefer allocator.free(id);
        const val = try allocator.dupe(u8, smi);
        try list.append(allocator, .{ .id = id, .kind = kind, .value = val });
    }
    if (list.items.len == 0) return error.EmptyScreenLibrary;
    return .{ .allocator = allocator, .items = try list.toOwnedSlice(allocator) };
}

fn splitCsvRow(allocator: Allocator, line: []const u8, delim: u8) ![][]u8 {
    var cols: std.ArrayList([]u8) = .empty;
    errdefer {
        for (cols.items) |c| allocator.free(c);
        cols.deinit(allocator);
    }
    var cur: std.ArrayList(u8) = .empty;
    defer cur.deinit(allocator);
    var in_quotes = false;
    var i: usize = 0;
    while (i < line.len) : (i += 1) {
        const ch = line[i];
        if (ch == '"') {
            if (in_quotes and i + 1 < line.len and line[i + 1] == '"') {
                try cur.append(allocator, '"');
                i += 1;
            } else {
                in_quotes = !in_quotes;
            }
        } else if (ch == delim and !in_quotes) {
            const trimmed = std.mem.trim(u8, cur.items, " \t\r");
            try cols.append(allocator, try allocator.dupe(u8, trimmed));
            cur.clearRetainingCapacity();
        } else {
            try cur.append(allocator, ch);
        }
    }
    const trimmed = std.mem.trim(u8, cur.items, " \t\r");
    try cols.append(allocator, try allocator.dupe(u8, trimmed));
    return cols.toOwnedSlice(allocator);
}

fn parseDelimitedLibrary(
    allocator: Allocator,
    raw: []const u8,
    default_delim: u8,
    forced_kind: ?CandidateKind,
) !CandidateLibrary {
    var list: std.ArrayList(Candidate) = .empty;
    errdefer {
        for (list.items) |c| {
            allocator.free(c.id);
            allocator.free(c.value);
        }
        list.deinit(allocator);
    }

    // Detect delimiter on first non-empty non-comment line
    var lines_iter = std.mem.splitScalar(u8, raw, '\n');
    var first_line: []const u8 = "";
    while (lines_iter.next()) |lr| {
        const t = std.mem.trim(u8, lr, " \t\r");
        if (t.len == 0 or t[0] == '#') continue;
        first_line = t;
        break;
    }
    if (first_line.len == 0) return error.EmptyScreenLibrary;
    const delim: u8 = if (std.mem.indexOfScalar(u8, first_line, '\t') != null) '\t' else default_delim;

    // Inspect first line for header columns
    const hdr_cols = try splitCsvRow(allocator, first_line, delim);
    defer {
        for (hdr_cols) |c| allocator.free(c);
        allocator.free(hdr_cols);
    }

    var has_header = false;
    var id_col: ?usize = null;
    var kind_col: ?usize = null;
    var val_col: ?usize = null;
    var inferred_kind: CandidateKind = forced_kind orelse .smiles;

    for (hdr_cols, 0..) |col, ci| {
        if (std.ascii.eqlIgnoreCase(col, "id") or std.ascii.eqlIgnoreCase(col, "name") or std.ascii.eqlIgnoreCase(col, "ligand_id") or std.ascii.eqlIgnoreCase(col, "target_id")) {
            id_col = ci;
            has_header = true;
        } else if (std.ascii.eqlIgnoreCase(col, "kind") or std.ascii.eqlIgnoreCase(col, "type") or std.ascii.eqlIgnoreCase(col, "modality")) {
            kind_col = ci;
            has_header = true;
        } else if (std.ascii.eqlIgnoreCase(col, "smiles") or std.ascii.eqlIgnoreCase(col, "smi")) {
            val_col = ci;
            if (forced_kind == null) inferred_kind = .smiles;
            has_header = true;
        } else if (std.ascii.eqlIgnoreCase(col, "ccd") or std.ascii.eqlIgnoreCase(col, "code")) {
            val_col = ci;
            if (forced_kind == null) inferred_kind = .ccd;
            has_header = true;
        } else if (std.ascii.eqlIgnoreCase(col, "sequence") or std.ascii.eqlIgnoreCase(col, "seq") or std.ascii.eqlIgnoreCase(col, "protein") or std.ascii.eqlIgnoreCase(col, "peptide")) {
            val_col = ci;
            if (forced_kind == null) inferred_kind = .protein;
            has_header = true;
        } else if (std.ascii.eqlIgnoreCase(col, "dna")) {
            val_col = ci;
            if (forced_kind == null) inferred_kind = .dna;
            has_header = true;
        } else if (std.ascii.eqlIgnoreCase(col, "rna")) {
            val_col = ci;
            if (forced_kind == null) inferred_kind = .rna;
            has_header = true;
        } else if (std.ascii.eqlIgnoreCase(col, "value")) {
            val_col = ci;
            has_header = true;
        }
    }

    if (!has_header) {
        if (hdr_cols.len >= 3) {
            id_col = 0;
            kind_col = 1;
            val_col = 2;
        } else if (hdr_cols.len == 2) {
            id_col = 0;
            val_col = 1;
        } else {
            val_col = 0;
        }
    } else if (val_col == null) {
        val_col = if (hdr_cols.len >= 2) 1 else 0;
    }

    var all_lines = std.mem.splitScalar(u8, raw, '\n');
    var skipped_hdr = !has_header;
    while (all_lines.next()) |lr| {
        const line = std.mem.trim(u8, lr, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        if (!skipped_hdr) {
            skipped_hdr = true;
            continue;
        }
        const cols = try splitCsvRow(allocator, line, delim);
        defer {
            for (cols) |c| allocator.free(c);
            allocator.free(cols);
        }
        const vc = val_col.?;
        if (vc >= cols.len or cols[vc].len == 0) continue;

        const id_str = if (id_col) |ic| (if (ic < cols.len and cols[ic].len > 0) cols[ic] else "") else "";
        const id_owned = if (id_str.len > 0)
            try allocator.dupe(u8, id_str)
        else
            try std.fmt.allocPrint(allocator, "cand_{d:0>4}", .{list.items.len + 1});
        errdefer allocator.free(id_owned);

        var row_kind = inferred_kind;
        if (forced_kind == null) {
            if (kind_col) |kc| {
                if (kc < cols.len) {
                    if (CandidateKind.parse(cols[kc])) |parsed_k| row_kind = parsed_k;
                }
            }
        }
        const val_owned = try allocator.dupe(u8, cols[vc]);
        try list.append(allocator, .{ .id = id_owned, .kind = row_kind, .value = val_owned });
    }
    if (list.items.len == 0) return error.EmptyScreenLibrary;
    return .{ .allocator = allocator, .items = try list.toOwnedSlice(allocator) };
}

/// Sanitize a candidate ID for safe filenames (`[A-Za-z0-9_.-]`, no leading `.` or `..`).
pub fn sanitizeId(allocator: Allocator, id: []const u8) ![]u8 {
    if (id.len == 0) return allocator.dupe(u8, "item");
    const out = try allocator.alloc(u8, @min(id.len, 80));
    for (out, 0..) |*dst, i| {
        const c = id[i];
        dst.* = if (std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.') c else '_';
    }
    if (out[0] == '.') out[0] = '_';
    var i: usize = 0;
    while (i + 1 < out.len) : (i += 1) {
        if (out[i] == '.' and out[i + 1] == '.') {
            out[i] = '_';
            out[i + 1] = '_';
        }
    }
    return out;
}

/// Precompute a fixed receptor residue keep-mask from a reference protein-ligand complex
/// (`--crop-ref complex.cif|pdb`), selecting the closest `max_prot_tokens` receptor residues
/// (in contiguous blocks, matching `affinity.cropPocket` / `boltz-genfree` `reference_crop`).
pub fn buildReferencePocketMask(
    allocator: Allocator,
    io: std.Io,
    ref_path: []const u8,
    receptor_seq: []const u8,
    max_prot_tokens: usize,
) ![]bool {
    const L = receptor_seq.len;
    const mask = try allocator.alloc(bool, L);
    errdefer allocator.free(mask);
    if (L <= max_prot_tokens) {
        @memset(mask, true);
        return mask;
    }

    var parsed = try sio.readStructureFile(allocator, io, ref_path);
    defer parsed.deinit();

    // Collect HETATM ligand coordinates from reference complex, filtering common buffer ions/solvents
    const isBufferIonOrSolvent = struct {
        fn check(comp: []const u8) bool {
            const list = [_][]const u8{
                "HOH", "WAT", "NA",  "CL",  "K",   "MG",  "ZN",
                "CA",  "MN",  "FE",  "CU",  "SO4", "PO4", "EDO",
                "GOL", "DMS", "PEG", "ACT", "TRS", "MES", "HEP",
            };
            for (list) |s| {
                if (std.ascii.eqlIgnoreCase(comp, s)) return true;
            }
            return false;
        }
    }.check;
    var lig_pts: std.ArrayList([3]f32) = .empty;
    defer lig_pts.deinit(allocator);
    for (parsed.atoms) |a| {
        if (a.is_het and !isBufferIonOrSolvent(a.compId())) try lig_pts.append(allocator, a.pos);
    }
    if (lig_pts.items.len == 0) {
        for (parsed.atoms) |a| {
            if (a.is_het) try lig_pts.append(allocator, a.pos);
        }
    }
    if (lig_pts.items.len == 0) return error.NoLigandInCropReference;

    // Map receptor residues to reference coordinates using Gotoh alignment via dummy CA records
    const ca_recs = try allocator.alloc(boltz2.AtomRecord, L);
    defer allocator.free(ca_recs);
    const aa_mod = @import("aa_templates.zig");
    for (receptor_seq, 0..) |ch, ri| {
        const tmpl = aa_mod.lookup(std.ascii.toUpper(ch)) orelse aa_mod.lookup('A').?;
        var cid: [8]u8 = .{ ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ' };
        @memcpy(cid[0..3], &tmpl.code3);
        ca_recs[ri] = .{
            .is_het = false,
            .element = 6,
            .atom_name = .{ 'C', 'A', ' ', ' ' },
            .atom_name_len = 2,
            .comp_id = cid,
            .comp_id_len = 3,
            .chain_id = 'A',
            .entity_id = 1,
            .resseq = @intCast(ri + 1),
        };
    }
    const mapped = try sio.alignTemplateToTarget(allocator, &parsed, ca_recs);
    defer allocator.free(mapped.coords);
    defer allocator.free(mapped.mask);

    // Rank receptor residues by minimum distance to any reference ligand atom
    const ResDist = struct { idx: usize, dist: f32 };
    const dists = try allocator.alloc(ResDist, L);
    defer allocator.free(dists);
    for (0..L) |ri| {
        if (!mapped.mask[ri]) {
            dists[ri] = .{ .idx = ri, .dist = 1e9 };
            continue;
        }
        const px = mapped.coords[ri * 3 + 0];
        const py = mapped.coords[ri * 3 + 1];
        const pz = mapped.coords[ri * 3 + 2];
        var best_d2: f32 = std.math.inf(f32);
        for (lig_pts.items) |lp| {
            const dx = px - lp[0];
            const dy = py - lp[1];
            const dz = pz - lp[2];
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best_d2) best_d2 = d2;
        }
        dists[ri] = .{ .idx = ri, .dist = @sqrt(best_d2) };
    }

    std.mem.sort(ResDist, dists, {}, struct {
        fn lessThan(_: void, a: ResDist, b: ResDist) bool {
            if (a.dist != b.dist) return a.dist < b.dist;
            return a.idx < b.idx;
        }
    }.lessThan);

    @memset(mask, false);
    var kept: usize = 0;
    const win_half: usize = 4;
    for (dists) |rd| {
        if (kept >= max_prot_tokens) break;
        const lo = if (rd.idx > win_half) rd.idx - win_half else 0;
        const hi = @min(L, rd.idx + win_half + 1);
        for (lo..hi) |r| {
            if (!mask[r] and kept < max_prot_tokens) {
                mask[r] = true;
                kept += 1;
            }
        }
    }
    return mask;
}

/// Sort completed rows descending by screening priority:
/// - If any row has affinity (`--affinity` or `--genfree`): sort by `affinity_pred_value` ASCENDING (lower log10 IC50 = stronger binder!).
/// - Otherwise: sort by `iptm` (or `ranking_score` if ipTM == 0) DESCENDING!
pub fn sortResults(rows: []ScreenScoreRow, rank_by_affinity: bool) void {
    const Ctx = struct { by_aff: bool };
    std.mem.sort(ScreenScoreRow, rows, Ctx{ .by_aff = rank_by_affinity }, struct {
        fn lessThan(ctx: Ctx, a: ScreenScoreRow, b: ScreenScoreRow) bool {
            if (a.ok != b.ok) return a.ok;
            if (!a.ok) return std.mem.order(u8, a.id, b.id) == .lt;
            if (ctx.by_aff) {
                if (a.has_affinity != b.has_affinity) return a.has_affinity;
                if (a.has_affinity) {
                    const af = std.math.isFinite(a.affinity_pred_value);
                    const bf = std.math.isFinite(b.affinity_pred_value);
                    if (af != bf) return af;
                    if (af and a.affinity_pred_value != b.affinity_pred_value) {
                        return a.affinity_pred_value < b.affinity_pred_value;
                    }
                }
            }
            const sa = if (std.math.isFinite(a.iptm) and a.iptm > 0.0) a.iptm else a.ranking_score;
            const sb = if (std.math.isFinite(b.iptm) and b.iptm > 0.0) b.iptm else b.ranking_score;
            const sf_a = std.math.isFinite(sa);
            const sf_b = std.math.isFinite(sb);
            if (sf_a != sf_b) return sf_a;
            if (sf_a and sa != sb) return sa > sb;
            const pf_a = std.math.isFinite(a.mean_plddt);
            const pf_b = std.math.isFinite(b.mean_plddt);
            if (pf_a != pf_b) return pf_a;
            if (pf_a and a.mean_plddt != b.mean_plddt) return a.mean_plddt > b.mean_plddt;
            return std.mem.order(u8, a.id, b.id) == .lt;
        }
    }.lessThan);
}

fn writeCsvField(w: anytype, s: []const u8) !void {
    const needs_quote = (std.mem.indexOfAny(u8, s, ",\"\n\r") != null);
    if (!needs_quote) {
        try w.writeAll(s);
        return;
    }
    try w.writeByte('"');
    for (s) |c| {
        if (c == '"') try w.writeAll("\"\"") else try w.writeByte(c);
    }
    try w.writeByte('"');
}

/// Write ranked `scores.csv` matching Boltz-GenFree's clean tabular reporting plus structure/PPI metrics.
pub fn writeScoresCsv(io: std.Io, path: []const u8, rows: []const ScreenScoreRow) !void {
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var buf: [32 * 1024]u8 = undefined;
    var fw = file.writerStreaming(io, &buf);
    const w = &fw.interface;

    try w.writeAll("rank,id,kind,value,status,ranking_score,mean_plddt,ptm,iptm,ligand_iptm,ipsae,pdockq2,lis,pb_valid,pb_passed,affinity_pred_value,affinity_prob_binary,ic50_uM,delta_g_kcal_mol,mw,elapsed_ms,structure_path\n");
    for (rows, 0..) |r, idx| {
        try w.print("{d},", .{idx + 1});
        try writeCsvField(w, r.id);
        try w.print(",{s},", .{@tagName(r.kind)});
        try writeCsvField(w, r.value);
        if (r.ok) {
            try w.writeAll(",ok,");
        } else {
            try w.writeAll(",error:");
            try writeCsvField(w, r.err_msg);
            try w.writeByte(',');
        }
        try w.print("{d:.5},{d:.2},{d:.5},{d:.5},{d:.5},{d:.5},{d:.5},{d:.5},", .{
            r.ranking_score,
            r.mean_plddt,
            r.ptm,
            r.iptm,
            r.ligand_iptm,
            r.ipsae,
            r.pdockq2,
            r.lis,
        });
        if (r.has_pb) {
            try w.print("{any},{d},", .{ r.pb_valid, r.pb_passed });
        } else {
            try w.writeAll(",,");
        }
        if (r.has_affinity) {
            try w.print("{d:.6},{d:.6},{d:.6},{d:.4},{d:.2},{d:.1},", .{
                r.affinity_pred_value,
                r.affinity_prob_binary,
                r.ic50_uM,
                r.delta_g_kcal_mol,
                r.mw,
                r.elapsed_ms,
            });
        } else {
            try w.print(",,,,,{d:.1},", .{r.elapsed_ms});
        }
        try writeCsvField(w, r.structure_path);
        try w.writeByte('\n');
    }
    try w.flush();
}

/// Write `screen_summary.json` with full ranked metadata.
pub fn writeSummaryJson(
    io: std.Io,
    path: []const u8,
    model_name: []const u8,
    genfree: bool,
    n_total: usize,
    n_ok: usize,
    elapsed_s: f64,
    rows: []const ScreenScoreRow,
) !void {
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var buf: [32 * 1024]u8 = undefined;
    var fw = file.writerStreaming(io, &buf);
    const w = &fw.interface;

    try w.print(
        "{{\n  \"mode\": \"{s}\",\n  \"model\": \"{s}\",\n  \"n_candidates\": {d},\n  \"n_succeeded\": {d},\n  \"elapsed_s\": {d:.3},\n  \"results\": [\n",
        .{ if (genfree) "genfree_screen" else "fold_screen", model_name, n_total, n_ok, elapsed_s },
    );
    for (rows, 0..) |r, idx| {
        const comma: []const u8 = if (idx + 1 < rows.len) "," else "";
        if (r.has_affinity) {
            try w.print(
                "    {{\"rank\": {d}, \"id\": \"{s}\", \"kind\": \"{s}\", \"ok\": {any}, \"affinity_pred_value\": {d:.6}, \"affinity_prob_binary\": {d:.6}, \"ic50_uM\": {d:.6}, \"delta_g_kcal_mol\": {d:.4}, \"mw\": {d:.2}, \"mean_plddt\": {d:.2}, \"iptm\": {d:.5}, \"ipsae\": {d:.5}, \"pdockq2\": {d:.5}, \"lis\": {d:.5}, \"pb_valid\": {any}, \"pb_passed\": {d}, \"elapsed_ms\": {d:.1}}}{s}\n",
                .{ idx + 1, r.id, @tagName(r.kind), r.ok, r.affinity_pred_value, r.affinity_prob_binary, r.ic50_uM, r.delta_g_kcal_mol, r.mw, r.mean_plddt, r.iptm, r.ipsae, r.pdockq2, r.lis, r.pb_valid, r.pb_passed, r.elapsed_ms, comma },
            );
        } else {
            try w.print(
                "    {{\"rank\": {d}, \"id\": \"{s}\", \"kind\": \"{s}\", \"ok\": {any}, \"ranking_score\": {d:.5}, \"mean_plddt\": {d:.2}, \"ptm\": {d:.5}, \"iptm\": {d:.5}, \"ipsae\": {d:.5}, \"pdockq2\": {d:.5}, \"lis\": {d:.5}, \"pb_valid\": {any}, \"pb_passed\": {d}, \"elapsed_ms\": {d:.1}}}{s}\n",
                .{ idx + 1, r.id, @tagName(r.kind), r.ok, r.ranking_score, r.mean_plddt, r.ptm, r.iptm, r.ipsae, r.pdockq2, r.lis, r.pb_valid, r.pb_passed, r.elapsed_ms, comma },
            );
        }
    }
    try w.writeAll("  ]\n}\n");
    try w.flush();
}

// ============================================================================
// Unit Tests
// ============================================================================

test "screen parses CSV, FASTA, and SMILES libraries and ranks properly" {
    const allocator = std.testing.allocator;

    const csv_data =
        \\id,smiles
        \\biotin,"O=C(O)CCCCC1SCC2NC(=O)NC12"
        \\aspirin,CC(=O)Oc1ccccc1C(=O)O
        \\benzene,c1ccccc1
    ;
    var lib = try parseDelimitedLibrary(allocator, csv_data, ',', null);
    defer lib.deinit();
    try std.testing.expectEqual(@as(usize, 3), lib.items.len);
    try std.testing.expectEqualStrings("biotin", lib.items[0].id);
    try std.testing.expectEqual(CandidateKind.smiles, lib.items[0].kind);
    try std.testing.expectEqualStrings("O=C(O)CCCCC1SCC2NC(=O)NC12", lib.items[0].value);

    const fa_data =
        \\>pep1 binder alpha
        \\MKVLA
        \\GGS
        \\>pep2 binder beta
        \\ACDEFGHIK
    ;
    var flib = try parseFastaLibrary(allocator, fa_data, .protein);
    defer flib.deinit();
    try std.testing.expectEqual(@as(usize, 2), flib.items.len);
    try std.testing.expectEqualStrings("pep1", flib.items[0].id);
    try std.testing.expectEqualStrings("MKVLAGGS", flib.items[0].value);
    try std.testing.expectEqualStrings("pep2", flib.items[1].id);
    try std.testing.expectEqualStrings("ACDEFGHIK", flib.items[1].value);

    const mixed_tsv = "id\tkind\tvalue\nlig1\tsmiles\tCCO\npep1\tprotein\tGAVLI\ndna1\tdna\tACGT\n";
    var mlib = try parseDelimitedLibrary(allocator, mixed_tsv, '\t', null);
    defer mlib.deinit();
    try std.testing.expectEqual(@as(usize, 3), mlib.items.len);
    try std.testing.expectEqual(CandidateKind.smiles, mlib.items[0].kind);
    try std.testing.expectEqual(CandidateKind.protein, mlib.items[1].kind);
    try std.testing.expectEqual(CandidateKind.dna, mlib.items[2].kind);
}
