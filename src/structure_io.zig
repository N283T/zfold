//! Pure-Zig PDB and mmCIF structure reader & sequence-to-structure template mapper.
//!
//! Powers:
//!   - `--input-structure <FILE> --affinity`: direct Boltz-2 binding affinity scoring on
//!     existing crystal / docked complexes.
//!   - `PATCHR++` (`src/inpaint.zig`): aligns partial experimental structures (missing loops,
//!     disordered termini, missing side-chain atoms) onto full target sequences.
//!   - `RGI` (`src/rgi.zig`): loads external reference PDB/mmCIF structures for differentiable
//!     RMSD and anchor restraints.

const std = @import("std");
const Allocator = std.mem.Allocator;
const boltz2 = @import("boltz2.zig");
const aa = @import("aa_templates.zig");
const na = @import("nucleic_templates.zig");
const lig_mod = @import("ligand.zig");
const zchem = @import("zchem");

pub const ParsedAtom = struct {
    is_het: bool,
    element: u8,
    atom_name: [4]u8,
    atom_name_len: u8,
    comp_id: [8]u8,
    comp_id_len: u8,
    chain_id: u8,
    resseq: i32,
    ins_code: u8 = ' ',
    pos: [3]f32,

    pub fn atomName(self: *const ParsedAtom) []const u8 {
        return self.atom_name[0..self.atom_name_len];
    }

    pub fn compId(self: *const ParsedAtom) []const u8 {
        return self.comp_id[0..self.comp_id_len];
    }

    pub fn toAtomRecord(self: *const ParsedAtom, entity_id: u32, ordinal_resseq: u32) boltz2.AtomRecord {
        return .{
            .is_het = self.is_het,
            .element = self.element,
            .atom_name = self.atom_name,
            .atom_name_len = self.atom_name_len,
            .comp_id = self.comp_id,
            .comp_id_len = self.comp_id_len,
            .chain_id = self.chain_id,
            .entity_id = entity_id,
            .resseq = ordinal_resseq,
        };
    }
};

pub const ParsedStructure = struct {
    allocator: Allocator,
    atoms: []ParsedAtom,

    pub fn deinit(self: *ParsedStructure) void {
        self.allocator.free(self.atoms);
        self.* = undefined;
    }

    /// Convert to flat `(AtomRecord[], coords[N*3])` arrays with 1-based per-chain residue ordinals.
    pub fn toRecordsAndCoords(self: *const ParsedStructure, allocator: Allocator) !struct {
        records: []boltz2.AtomRecord,
        coords: []f32,
    } {
        const n = self.atoms.len;
        const records = try allocator.alloc(boltz2.AtomRecord, n);
        errdefer allocator.free(records);
        const coords = try allocator.alloc(f32, n * 3);
        errdefer allocator.free(coords);

        var cur_chain: u8 = 0;
        var cur_resseq: i32 = std.math.minInt(i32);
        var cur_ins: u8 = 0;
        var cur_het: bool = false;
        var cur_comp: [8]u8 = @splat(0);
        var cur_comp_len: u8 = 0;
        var ordinal: u32 = 0;
        var entity_counter: u32 = 0;

        for (self.atoms, 0..) |a, i| {
            const same_comp = a.comp_id_len == cur_comp_len and std.mem.eql(u8, a.comp_id[0..a.comp_id_len], cur_comp[0..cur_comp_len]);
            if (a.chain_id != cur_chain or a.is_het != cur_het or (a.is_het and (!same_comp or a.resseq != cur_resseq or a.ins_code != cur_ins))) {
                cur_chain = a.chain_id;
                cur_het = a.is_het;
                cur_resseq = a.resseq;
                cur_ins = a.ins_code;
                cur_comp = a.comp_id;
                cur_comp_len = a.comp_id_len;
                ordinal = 1;
                entity_counter += 1;
            } else if (a.resseq != cur_resseq or a.ins_code != cur_ins) {
                cur_resseq = a.resseq;
                cur_ins = a.ins_code;
                ordinal += 1;
            }
            records[i] = a.toAtomRecord(entity_counter, if (a.is_het) 1 else ordinal);
            coords[i * 3 + 0] = a.pos[0];
            coords[i * 3 + 1] = a.pos[1];
            coords[i * 3 + 2] = a.pos[2];
        }
        return .{ .records = records, .coords = coords };
    }
};

pub fn res3ToAa1(comp: []const u8) ?u8 {
    if (comp.len != 3) return null;
    const map = .{
        .{ "ALA", 'A' }, .{ "ARG", 'R' }, .{ "ASN", 'N' }, .{ "ASP", 'D' }, .{ "CYS", 'C' },
        .{ "GLN", 'Q' }, .{ "GLU", 'E' }, .{ "GLY", 'G' }, .{ "HIS", 'H' }, .{ "ILE", 'I' },
        .{ "LEU", 'L' }, .{ "LYS", 'K' }, .{ "MET", 'M' }, .{ "PHE", 'F' }, .{ "PRO", 'P' },
        .{ "SER", 'S' }, .{ "THR", 'T' }, .{ "TRP", 'W' }, .{ "TYR", 'Y' }, .{ "VAL", 'V' },
        // Common modified residues mapped to canonical parent
        .{ "MSE", 'M' }, .{ "HID", 'H' }, .{ "HIE", 'H' }, .{ "HIP", 'H' }, .{ "CYX", 'C' },
        .{ "SEP", 'S' }, .{ "TPO", 'T' }, .{ "PTR", 'Y' },
    };
    inline for (map) |kv| {
        if (std.ascii.eqlIgnoreCase(comp, kv[0])) return kv[1];
    }
    return null;
}

pub fn compToDna1(comp: []const u8) ?u8 {
    if (std.ascii.eqlIgnoreCase(comp, "DA")) return 'A';
    if (std.ascii.eqlIgnoreCase(comp, "DC")) return 'C';
    if (std.ascii.eqlIgnoreCase(comp, "DG")) return 'G';
    if (std.ascii.eqlIgnoreCase(comp, "DT")) return 'T';
    return null;
}

pub fn compToRna1(comp: []const u8) ?u8 {
    if (comp.len == 1) {
        const c = std.ascii.toUpper(comp[0]);
        if (c == 'A' or c == 'C' or c == 'G' or c == 'U') return c;
    }
    return null;
}

fn isWater(comp: []const u8) bool {
    return std.ascii.eqlIgnoreCase(comp, "HOH") or
        std.ascii.eqlIgnoreCase(comp, "WAT") or
        std.ascii.eqlIgnoreCase(comp, "DOD") or
        std.ascii.eqlIgnoreCase(comp, "SOL");
}

fn parseElement(sym_raw: []const u8, atom_name: []const u8) u8 {
    const sym = std.mem.trim(u8, sym_raw, " \t\r\n");
    if (sym.len > 0 and sym[0] != '.' and sym[0] != '?') {
        if (zchem.element.fromSymbol(sym)) |z| return z;
    }
    // Fallback: infer from atom name first 2 alpha chars (for CL/FE/BR/SE/ZN/MG), then 1 char
    var buf: [2]u8 = undefined;
    var blen: usize = 0;
    for (atom_name) |ch| {
        if (std.ascii.isAlphabetic(ch)) {
            buf[blen] = ch;
            blen += 1;
            if (blen == 2) break;
        }
    }
    if (blen >= 2) {
        const two_metals = [_][]const u8{ "CL", "FE", "BR", "SE", "ZN", "MG", "MN", "CU", "CO", "NI", "NA", "LI", "SI", "AS", "RB", "SR", "MO", "AG", "CD", "SN", "CS", "BA", "PT", "AU", "HG", "PB" };
        for (two_metals) |tm| {
            if (std.ascii.eqlIgnoreCase(buf[0..2], tm)) {
                if (zchem.element.fromSymbol(buf[0..2])) |z| return z;
            }
        }
    }
    if (blen >= 1) {
        if (zchem.element.fromSymbol(buf[0..1])) |z| return z;
    }
    return 6; // Carbon fallback
}

fn makeParsedAtom(
    is_het: bool,
    element: u8,
    atom_name: []const u8,
    comp_id: []const u8,
    chain_id: u8,
    resseq: i32,
    ins_code: u8,
    pos: [3]f32,
) ParsedAtom {
    var an: [4]u8 = .{ ' ', ' ', ' ', ' ' };
    const an_len = @min(atom_name.len, 4);
    @memcpy(an[0..an_len], atom_name[0..an_len]);
    var ci: [8]u8 = .{ ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ' };
    const ci_len = @min(comp_id.len, 8);
    @memcpy(ci[0..ci_len], comp_id[0..ci_len]);
    return .{
        .is_het = is_het,
        .element = element,
        .atom_name = an,
        .atom_name_len = @intCast(an_len),
        .comp_id = ci,
        .comp_id_len = @intCast(ci_len),
        .chain_id = chain_id,
        .resseq = resseq,
        .ins_code = ins_code,
        .pos = pos,
    };
}

/// Read a `.pdb`, `.ent`, `.cif`, `.pdb.gz`, or `.cif.gz` structure file (heavy atoms of model 1, altloc '.'/'?'/'A', excluding water).
pub fn readStructureFile(allocator: Allocator, io: std.Io, path: []const u8) !ParsedStructure {
    const is_gz = std.ascii.endsWithIgnoreCase(path, ".gz");
    const raw = if (is_gz) blk: {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        var in_buf: [64 * 1024]u8 = undefined;
        var fr = file.readerStreaming(io, &in_buf);
        var flate_buf: [std.compress.flate.max_window_len]u8 = undefined;
        var decomp = std.compress.flate.Decompress.init(&fr.interface, .gzip, &flate_buf);
        var aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer aw.deinit();
        _ = try decomp.reader.streamRemaining(&aw.writer);
        break :blk try aw.toOwnedSlice();
    } else try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(raw);
    const stem = if (is_gz) path[0 .. path.len - 3] else path;
    if (std.ascii.endsWithIgnoreCase(stem, ".pdb") or std.ascii.endsWithIgnoreCase(stem, ".ent")) {
        return parsePdb(allocator, raw);
    }
    return parseCif(allocator, raw);
}

pub fn parsePdb(allocator: Allocator, text: []const u8) !ParsedStructure {
    var atoms: std.ArrayList(ParsedAtom) = .empty;
    errdefer atoms.deinit(allocator);

    var lines = std.mem.splitScalar(u8, text, '\n');
    var seen_model = false;
    while (lines.next()) |line_raw| {
        const line = std.mem.trimEnd(u8, line_raw, "\r");
        if (std.mem.startsWith(u8, line, "ENDMDL")) {
            if (seen_model) break;
            continue;
        }
        if (std.mem.startsWith(u8, line, "MODEL")) {
            if (seen_model) break;
            seen_model = true;
            continue;
        }
        const is_atom = std.mem.startsWith(u8, line, "ATOM  ");
        const is_het = std.mem.startsWith(u8, line, "HETATM");
        if (!is_atom and !is_het) continue;
        if (line.len < 54) continue;

        const alt = line[16];
        if (alt != ' ' and alt != 'A' and alt != '1') continue;

        const aname = std.mem.trim(u8, line[12..16], " ");
        const comp = std.mem.trim(u8, line[17..20], " ");
        if (isWater(comp)) continue;

        const chain_id: u8 = if (line[21] == ' ') 'A' else line[21];
        const resseq = std.fmt.parseInt(i32, std.mem.trim(u8, line[22..26], " "), 10) catch 1;
        const ins_ch: u8 = if (line.len > 26 and line[26] != ' ') line[26] else ' ';
        const x = std.fmt.parseFloat(f32, std.mem.trim(u8, line[30..38], " ")) catch continue;
        const y = std.fmt.parseFloat(f32, std.mem.trim(u8, line[38..46], " ")) catch continue;
        const z = std.fmt.parseFloat(f32, std.mem.trim(u8, line[46..54], " ")) catch continue;
        const elem_str = if (line.len >= 78) line[76..78] else "";
        const elem = parseElement(elem_str, aname);
        if (elem == 1) continue; // skip hydrogens

        // Treat canonical amino acids / nucleotides marked HETATM (e.g., MSE) as polymer if recognized
        const eff_het = is_het and (res3ToAa1(comp) == null and compToDna1(comp) == null and compToRna1(comp) == null);
        const pa = makeParsedAtom(eff_het, elem, aname, comp, chain_id, resseq, ins_ch, .{ x, y, z });
        try atoms.append(allocator, pa);
    }
    return .{ .allocator = allocator, .atoms = try atoms.toOwnedSlice(allocator) };
}

fn nextCifToken(line: []const u8, pos: *usize) ?[]const u8 {
    var i = pos.*;
    while (i < line.len and (line[i] == ' ' or line[i] == '\t' or line[i] == '\r')) i += 1;
    if (i >= line.len or line[i] == '#') {
        pos.* = line.len;
        return null;
    }
    if (line[i] == '\'' or line[i] == '"') {
        const q = line[i];
        i += 1;
        const start = i;
        while (i < line.len) : (i += 1) {
            if (line[i] == q and (i + 1 == line.len or line[i + 1] == ' ' or line[i + 1] == '\t' or line[i + 1] == '\r')) {
                const tok = line[start..i];
                pos.* = i + 1;
                return tok;
            }
        }
        pos.* = line.len;
        return line[start..];
    }
    const start = i;
    while (i < line.len and line[i] != ' ' and line[i] != '\t' and line[i] != '\r') i += 1;
    pos.* = i;
    return line[start..i];
}

pub fn parseCif(allocator: Allocator, text: []const u8) !ParsedStructure {
    var atoms: std.ArrayList(ParsedAtom) = .empty;
    errdefer atoms.deinit(allocator);

    var lines = std.mem.splitScalar(u8, text, '\n');
    var in_loop = false;
    var in_atom_site = false;
    var reading_rows = false;
    var n_cols: usize = 0;

    var col_group: ?usize = null;
    var col_elem: ?usize = null;
    var col_atom: ?usize = null;
    var col_auth_atom: ?usize = null;
    var col_alt: ?usize = null;
    var col_comp: ?usize = null;
    var col_asym: ?usize = null;
    var col_auth_asym: ?usize = null;
    var col_seq: ?usize = null;
    var col_auth_seq: ?usize = null;
    var col_ins: ?usize = null;
    var col_x: ?usize = null;
    var col_y: ?usize = null;
    var col_z: ?usize = null;
    var col_model: ?usize = null;
    var first_model_num: ?[]const u8 = null;

    var cols_buf: [128][]const u8 = undefined;

    while (lines.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r");
        if (line.len == 0) continue;

        if (std.mem.eql(u8, line, "loop_")) {
            if (reading_rows and in_atom_site) break;
            in_loop = true;
            in_atom_site = false;
            reading_rows = false;
            n_cols = 0;
            continue;
        }
        if (line[0] == '#') {
            if (reading_rows and in_atom_site) break;
            in_loop = false;
            continue;
        }
        if (in_loop and line[0] == '_') {
            if (std.mem.startsWith(u8, line, "_atom_site.")) {
                in_atom_site = true;
                const field = line["_atom_site.".len..];
                if (std.mem.eql(u8, field, "group_PDB")) col_group = n_cols else if (std.mem.eql(u8, field, "type_symbol")) col_elem = n_cols else if (std.mem.eql(u8, field, "label_atom_id")) col_atom = n_cols else if (std.mem.eql(u8, field, "auth_atom_id")) col_auth_atom = n_cols else if (std.mem.eql(u8, field, "label_alt_id")) col_alt = n_cols else if (std.mem.eql(u8, field, "label_comp_id")) col_comp = n_cols else if (std.mem.eql(u8, field, "label_asym_id")) col_asym = n_cols else if (std.mem.eql(u8, field, "auth_asym_id")) col_auth_asym = n_cols else if (std.mem.eql(u8, field, "label_seq_id")) col_seq = n_cols else if (std.mem.eql(u8, field, "auth_seq_id")) col_auth_seq = n_cols else if (std.mem.eql(u8, field, "pdbx_PDB_ins_code")) col_ins = n_cols else if (std.mem.eql(u8, field, "Cartn_x")) col_x = n_cols else if (std.mem.eql(u8, field, "Cartn_y")) col_y = n_cols else if (std.mem.eql(u8, field, "Cartn_z")) col_z = n_cols else if (std.mem.eql(u8, field, "pdbx_PDB_model_num")) col_model = n_cols;
            }
            n_cols += 1;
            continue;
        }

        if (in_loop and in_atom_site) {
            if (line[0] == '_' or std.mem.startsWith(u8, line, "data_")) break;
            reading_rows = true;
            var pos: usize = 0;
            var c: usize = 0;
            while (c < n_cols and c < cols_buf.len) {
                const tok = nextCifToken(line, &pos) orelse break;
                cols_buf[c] = tok;
                c += 1;
            }
            if (c < n_cols) continue;

            if (col_model) |cm| {
                if (first_model_num == null) first_model_num = cols_buf[cm];
                if (!std.mem.eql(u8, cols_buf[cm], first_model_num.?)) continue;
            }
            if (col_alt) |ca| {
                const alt = cols_buf[ca];
                if (!std.mem.eql(u8, alt, ".") and !std.mem.eql(u8, alt, "?") and !std.mem.eql(u8, alt, "A")) continue;
            }
            const comp = if (col_comp) |cc| cols_buf[cc] else continue;
            if (isWater(comp)) continue;

            const aname = if (col_atom) |ca| cols_buf[ca] else if (col_auth_atom) |ca| cols_buf[ca] else continue;
            const elem_str = if (col_elem) |ce| cols_buf[ce] else "";
            const elem = parseElement(elem_str, aname);
            if (elem == 1) continue; // skip hydrogens

            const group = if (col_group) |cg| cols_buf[cg] else "ATOM";
            const is_het_raw = std.mem.eql(u8, group, "HETATM");
            const asym_str = if (col_auth_asym) |ca| cols_buf[ca] else if (col_asym) |ca| cols_buf[ca] else "A";
            const chain_id: u8 = if (asym_str.len > 0) asym_str[0] else 'A';

            var resseq: i32 = 1;
            if (col_seq) |cs| {
                resseq = std.fmt.parseInt(i32, cols_buf[cs], 10) catch blk: {
                    if (col_auth_seq) |cas| break :blk std.fmt.parseInt(i32, cols_buf[cas], 10) catch 1;
                    break :blk 1;
                };
            } else if (col_auth_seq) |cas| {
                resseq = std.fmt.parseInt(i32, cols_buf[cas], 10) catch 1;
            }

            const x = if (col_x) |cx| (std.fmt.parseFloat(f32, cols_buf[cx]) catch continue) else continue;
            const y = if (col_y) |cy| (std.fmt.parseFloat(f32, cols_buf[cy]) catch continue) else continue;
            const z = if (col_z) |cz| (std.fmt.parseFloat(f32, cols_buf[cz]) catch continue) else continue;

            const eff_het = is_het_raw and (res3ToAa1(comp) == null and compToDna1(comp) == null and compToRna1(comp) == null);
            var pa = makeParsedAtom(eff_het, elem, aname, comp, chain_id, resseq, ' ', .{ x, y, z });
            if (col_ins) |ci| {
                const ins_s = cols_buf[ci];
                if (ins_s.len > 0 and ins_s[0] != '.' and ins_s[0] != '?') pa.ins_code = ins_s[0];
            }
            try atoms.append(allocator, pa);
        }
    }
    return .{ .allocator = allocator, .atoms = try atoms.toOwnedSlice(allocator) };
}

/// Align a partial template structure onto a target's `[]boltz2.AtomRecord` list.
///
/// Uses global Needleman-Wunsch sequence alignment per polymer chain so missing internal loops,
/// disordered N/C termini, non-1-based PDB numbering, and missing side-chain atoms are all
/// mapped accurately onto the exact target atom indices.
pub fn alignTemplateToTarget(
    allocator: Allocator,
    template: *const ParsedStructure,
    target_atoms: []const boltz2.AtomRecord,
) !struct {
    coords: []f32, // [target_atoms.len * 3]
    mask: []bool, // [target_atoms.len]
    n_matched_atoms: usize,
    n_matched_residues: usize,
    n_total_residues: usize,
} {
    const N = target_atoms.len;
    const out_coords = try allocator.alloc(f32, N * 3);
    errdefer allocator.free(out_coords);
    @memset(out_coords, 0.0);
    const out_mask = try allocator.alloc(bool, N);
    errdefer allocator.free(out_mask);
    @memset(out_mask, false);

    // Group target polymer residues by chain_id
    const TargetRes = struct {
        chain_id: u8,
        resseq: u32,
        letter: u8,
        atom_start: usize,
        atom_end: usize,
    };
    var tgt_residues: std.ArrayList(TargetRes) = .empty;
    defer tgt_residues.deinit(allocator);

    var i: usize = 0;
    while (i < N) {
        const a = target_atoms[i];
        if (a.is_het) {
            i += 1;
            continue;
        }
        const start = i;
        while (i < N and !target_atoms[i].is_het and target_atoms[i].chain_id == a.chain_id and target_atoms[i].resseq == a.resseq) : (i += 1) {}
        const comp = a.compId();
        const letter: u8 = res3ToAa1(comp) orelse compToDna1(comp) orelse compToRna1(comp) orelse 'X';
        try tgt_residues.append(allocator, .{
            .chain_id = a.chain_id,
            .resseq = a.resseq,
            .letter = letter,
            .atom_start = start,
            .atom_end = i,
        });
    }

    // Group template polymer residues by chain_id
    const TmplRes = struct {
        chain_id: u8,
        resseq: i32,
        letter: u8,
        atom_start: usize,
        atom_end: usize,
    };
    var tmpl_residues: std.ArrayList(TmplRes) = .empty;
    defer tmpl_residues.deinit(allocator);

    var ti: usize = 0;
    while (ti < template.atoms.len) {
        const a = template.atoms[ti];
        if (a.is_het) {
            ti += 1;
            continue;
        }
        const start = ti;
        while (ti < template.atoms.len and !template.atoms[ti].is_het and template.atoms[ti].chain_id == a.chain_id and template.atoms[ti].resseq == a.resseq) : (ti += 1) {}
        const comp = a.compId();
        const letter: u8 = res3ToAa1(comp) orelse compToDna1(comp) orelse compToRna1(comp) orelse 'X';
        try tmpl_residues.append(allocator, .{
            .chain_id = a.chain_id,
            .resseq = a.resseq,
            .letter = letter,
            .atom_start = start,
            .atom_end = ti,
        });
    }

    var n_matched_atoms: usize = 0;
    var n_matched_res: usize = 0;

    // Collect distinct target polymer chain IDs
    var seen_chains: std.ArrayList(u8) = .empty;
    defer seen_chains.deinit(allocator);
    for (tgt_residues.items) |r| {
        if (std.mem.indexOfScalar(u8, seen_chains.items, r.chain_id) == null) {
            try seen_chains.append(allocator, r.chain_id);
        }
    }

    // For each target chain, find matching template chain (same chain_id, or fallback to single template chain)
    for (seen_chains.items) |cid| {
        var t_idx_list: std.ArrayList(usize) = .empty;
        defer t_idx_list.deinit(allocator);
        for (tgt_residues.items, 0..) |r, idx| {
            if (r.chain_id == cid) try t_idx_list.append(allocator, idx);
        }
        var p_idx_list: std.ArrayList(usize) = .empty;
        defer p_idx_list.deinit(allocator);
        for (tmpl_residues.items, 0..) |r, idx| {
            if (r.chain_id == cid) try p_idx_list.append(allocator, idx);
        }
        if (p_idx_list.items.len == 0 and seen_chains.items.len == 1) {
            for (0..tmpl_residues.items.len) |idx| try p_idx_list.append(allocator, idx);
        }
        if (p_idx_list.items.len == 0) continue;

        const m = t_idx_list.items.len;
        const n = p_idx_list.items.len;
        // Gotoh affine-gap global alignment (match=+5, mismatch=-4, gap_open=-12, gap_extend=-1)
        // so deleted loops always align as a single contiguous gap rather than fragmenting.
        const neg_inf: i32 = -1_000_000_000;
        const gap_open: i32 = -12;
        const gap_ext: i32 = -1;
        const stride = n + 1;
        const sz = (m + 1) * stride;
        const M = try allocator.alloc(i32, sz);
        defer allocator.free(M);
        const Ix = try allocator.alloc(i32, sz); // gap in template (advance r)
        defer allocator.free(Ix);
        const Iy = try allocator.alloc(i32, sz); // gap in target (advance c)
        defer allocator.free(Iy);
        const tb_m = try allocator.alloc(u8, sz); // 0=M, 1=Ix, 2=Iy
        defer allocator.free(tb_m);
        const tb_x = try allocator.alloc(u8, sz); // 0=open from M, 1=extend Ix
        defer allocator.free(tb_x);
        const tb_y = try allocator.alloc(u8, sz); // 0=open from M, 2=extend Iy
        defer allocator.free(tb_y);

        @memset(M, neg_inf);
        @memset(Ix, neg_inf);
        @memset(Iy, neg_inf);
        @memset(tb_m, 0);
        @memset(tb_x, 0);
        @memset(tb_y, 0);

        M[0] = 0;
        for (1..m + 1) |r| {
            Ix[r * stride + 0] = gap_open + gap_ext * @as(i32, @intCast(r - 1));
            tb_x[r * stride + 0] = if (r == 1) 0 else 1;
        }
        for (1..n + 1) |c| {
            Iy[0 * stride + c] = gap_open + gap_ext * @as(i32, @intCast(c - 1));
            tb_y[0 * stride + c] = if (c == 1) 0 else 2;
        }

        for (1..m + 1) |r| {
            const lc = tgt_residues.items[t_idx_list.items[r - 1]].letter;
            for (1..n + 1) |c| {
                const rc = tmpl_residues.items[p_idx_list.items[c - 1]].letter;
                const sc: i32 = if (lc == rc) 5 else -4;
                const idx = r * stride + c;
                const up = (r - 1) * stride + c;
                const lf = r * stride + (c - 1);
                const dg = (r - 1) * stride + (c - 1);

                // Ix(r, c)
                const xo = M[up] + gap_open;
                const xe = Ix[up] + gap_ext;
                if (xe >= xo) {
                    Ix[idx] = xe;
                    tb_x[idx] = 1;
                } else {
                    Ix[idx] = xo;
                    tb_x[idx] = 0;
                }

                // Iy(r, c)
                const yo = M[lf] + gap_open;
                const ye = Iy[lf] + gap_ext;
                if (ye >= yo) {
                    Iy[idx] = ye;
                    tb_y[idx] = 2;
                } else {
                    Iy[idx] = yo;
                    tb_y[idx] = 0;
                }

                // M(r, c)
                var best_prev = M[dg];
                var best_st: u8 = 0;
                if (Ix[dg] > best_prev) {
                    best_prev = Ix[dg];
                    best_st = 1;
                }
                if (Iy[dg] > best_prev) {
                    best_prev = Iy[dg];
                    best_st = 2;
                }
                M[idx] = best_prev + sc;
                tb_m[idx] = best_st;
            }
        }

        // Pick best terminal state at (m, n)
        const end_idx = m * stride + n;
        var state: u8 = 0;
        var best_end = M[end_idx];
        if (Ix[end_idx] > best_end) {
            best_end = Ix[end_idx];
            state = 1;
        }
        if (Iy[end_idx] > best_end) {
            state = 2;
        }

        // Backtrack matched residue pairs
        var r = m;
        var c = n;
        while (r > 0 or c > 0) {
            const idx = r * stride + c;
            if (state == 0) {
                const prev_st = tb_m[idx];
                const tr = tgt_residues.items[t_idx_list.items[r - 1]];
                const pr = tmpl_residues.items[p_idx_list.items[c - 1]];
                if (tr.letter == pr.letter) {
                    var res_any = false;
                    for (tr.atom_start..tr.atom_end) |ta_i| {
                        const tname = target_atoms[ta_i].atomName();
                        for (pr.atom_start..pr.atom_end) |pa_i| {
                            if (std.mem.eql(u8, template.atoms[pa_i].atomName(), tname)) {
                                out_coords[ta_i * 3 + 0] = template.atoms[pa_i].pos[0];
                                out_coords[ta_i * 3 + 1] = template.atoms[pa_i].pos[1];
                                out_coords[ta_i * 3 + 2] = template.atoms[pa_i].pos[2];
                                out_mask[ta_i] = true;
                                n_matched_atoms += 1;
                                res_any = true;
                                break;
                            }
                        }
                    }
                    if (res_any) n_matched_res += 1;
                }
                r -= 1;
                c -= 1;
                state = prev_st;
            } else if (state == 1) {
                state = tb_x[idx];
                r -= 1;
            } else {
                state = tb_y[idx];
                c -= 1;
            }
        }
    }

    // Also match HETATM ligand atoms by (chain_id, atom_name) or order within het chain
    var tmpl_het_used = try allocator.alloc(bool, template.atoms.len);
    defer allocator.free(tmpl_het_used);
    @memset(tmpl_het_used, false);
    for (target_atoms, 0..) |ta, ta_i| {
        if (!ta.is_het) continue;
        // Exact (chain_id, atom_name) match first
        var found: ?usize = null;
        for (template.atoms, 0..) |pa, pa_i| {
            if (!pa.is_het or tmpl_het_used[pa_i]) continue;
            if (pa.chain_id == ta.chain_id and std.mem.eql(u8, pa.atomName(), ta.atomName())) {
                found = pa_i;
                break;
            }
        }
        // Fallback: same element in same chain (or any unused het atom with same element if only 1 ligand)
        if (found == null) {
            for (template.atoms, 0..) |pa, pa_i| {
                if (!pa.is_het or tmpl_het_used[pa_i]) continue;
                if (pa.element == ta.element) {
                    found = pa_i;
                    break;
                }
            }
        }
        if (found) |pa_i| {
            tmpl_het_used[pa_i] = true;
            out_coords[ta_i * 3 + 0] = template.atoms[pa_i].pos[0];
            out_coords[ta_i * 3 + 1] = template.atoms[pa_i].pos[1];
            out_coords[ta_i * 3 + 2] = template.atoms[pa_i].pos[2];
            out_mask[ta_i] = true;
            n_matched_atoms += 1;
        }
    }

    return .{
        .coords = out_coords,
        .mask = out_mask,
        .n_matched_atoms = n_matched_atoms,
        .n_matched_residues = n_matched_res,
        .n_total_residues = tgt_residues.items.len,
    };
}

/// Extract polymer sequences (protein/DNA/RNA) from a parsed structure, grouped by chain.
pub const ExtractedChain = struct {
    chain_id: u8,
    kind: boltz2.ChainKind,
    seq: []u8,
};

pub fn extractPolymerChains(allocator: Allocator, parsed: *const ParsedStructure) ![]ExtractedChain {
    var chains: std.ArrayList(ExtractedChain) = .empty;
    errdefer {
        for (chains.items) |c| allocator.free(c.seq);
        chains.deinit(allocator);
    }

    var i: usize = 0;
    while (i < parsed.atoms.len) {
        if (parsed.atoms[i].is_het) {
            i += 1;
            continue;
        }
        const cid = parsed.atoms[i].chain_id;
        var seq: std.ArrayList(u8) = .empty;
        errdefer seq.deinit(allocator);
        var kind: boltz2.ChainKind = .protein;
        var last_res: i32 = std.math.minInt(i32);

        while (i < parsed.atoms.len and !parsed.atoms[i].is_het and parsed.atoms[i].chain_id == cid) : (i += 1) {
            const a = parsed.atoms[i];
            if (a.resseq == last_res) continue;
            last_res = a.resseq;
            const comp = a.compId();
            if (res3ToAa1(comp)) |aa1| {
                kind = .protein;
                try seq.append(allocator, aa1);
            } else if (compToDna1(comp)) |d1| {
                kind = .dna;
                try seq.append(allocator, d1);
            } else if (compToRna1(comp)) |r1| {
                kind = .rna;
                try seq.append(allocator, r1);
            }
        }
        if (seq.items.len > 0) {
            try chains.append(allocator, .{
                .chain_id = cid,
                .kind = kind,
                .seq = try seq.toOwnedSlice(allocator),
            });
        } else {
            seq.deinit(allocator);
        }
    }
    return chains.toOwnedSlice(allocator);
}

// ============================================================================
// Unit Tests
// ============================================================================

test "parsePdb, parseCif, and alignTemplateToTarget with internal missing loop" {
    const allocator = std.testing.allocator;
    // Partial PDB with residues 1..2 (AL) and 5..6 (GA), missing residues 3..4 (VV)
    const pdb_text =
        \\ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N
        \\ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C
        \\ATOM      3  N   LEU A   2       3.800   0.000   0.000  1.00 20.00           N
        \\ATOM      4  CA  LEU A   2       5.258   0.000   0.000  1.00 20.00           C
        \\ATOM      5  N   GLY A   5      12.000   1.000   0.000  1.00 20.00           N
        \\ATOM      6  CA  GLY A   5      13.458   1.000   0.000  1.00 20.00           C
        \\ATOM      7  N   ALA A   6      15.800   1.000   0.000  1.00 20.00           N
        \\ATOM      8  CA  ALA A   6      17.258   1.000   0.000  1.00 20.00           C
        \\END
        \\
    ;
    var parsed = try parsePdb(allocator, pdb_text);
    defer parsed.deinit();
    try std.testing.expectEqual(@as(usize, 8), parsed.atoms.len);

    // Build full target atom list for "ALVVGA" (N, CA per residue)
    const full_seq = "ALVVGA";
    var tgt_atoms: [12]boltz2.AtomRecord = undefined;
    for (full_seq, 0..) |ch, r| {
        const tmpl = aa.lookup(ch).?;
        for ([_][]const u8{ "N", "CA" }, 0..) |aname, li| {
            var an: [4]u8 = .{ ' ', ' ', ' ', ' ' };
            @memcpy(an[0..aname.len], aname);
            var cid: [8]u8 = .{ ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ' };
            @memcpy(cid[0..3], &tmpl.code3);
            tgt_atoms[r * 2 + li] = .{
                .is_het = false,
                .element = if (li == 0) 7 else 6,
                .atom_name = an,
                .atom_name_len = @intCast(aname.len),
                .comp_id = cid,
                .comp_id_len = 3,
                .chain_id = 'A',
                .entity_id = 1,
                .resseq = @intCast(r + 1),
            };
        }
    }

    const mapped = try alignTemplateToTarget(allocator, &parsed, &tgt_atoms);
    defer allocator.free(mapped.coords);
    defer allocator.free(mapped.mask);

    try std.testing.expectEqual(@as(usize, 8), mapped.n_matched_atoms);
    try std.testing.expectEqual(@as(usize, 4), mapped.n_matched_residues);
    try std.testing.expectEqual(@as(usize, 6), mapped.n_total_residues);
    // Residues 1,2 (atoms 0..4) and 5,6 (atoms 8..12) matched; gap residues 3,4 (atoms 4..8) false!
    try std.testing.expect(mapped.mask[0] and mapped.mask[3]);
    try std.testing.expect(!mapped.mask[4] and !mapped.mask[7]);
    try std.testing.expect(mapped.mask[8] and mapped.mask[11]);
    try std.testing.expectApproxEqAbs(@as(f32, 13.458), mapped.coords[9 * 3 + 0], 1e-3);
}
