//! Small-molecule ligand featurization (SMILES & wwPDB CCD) powered by `zchem`.
//!
//! Produces heavy-atom 3D reference conformers and Boltz-2 bond tables in pure
//! Zig with zero Python/RDKit runtime dependencies:
//! - SMILES: `zchem.parseSmiles` -> `zchem.embed.embed` (ETKDGv3 + UFF) -> heavy atoms
//! - CCD: `zchem.ccd.parseBlock` (from standalone `.cif` or streaming `components.cif.gz`)
//!   -> `Component.toMol` (aromaticity perception + ideal/model 3D coords, with
//!   `zchem.embed.embed` fallback when coordinates are missing).

const std = @import("std");
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");

/// Boltz-2 `type_bonds` values (with the +1 offset from `boltz/data/tokenize/boltz2.py`:
/// 0 = no bond, 1 = OTHER, 2 = SINGLE, 3 = DOUBLE, 4 = TRIPLE, 5 = AROMATIC, 6 = COVALENT).
pub const bond_other: u32 = 1;
pub const bond_single: u32 = 2;
pub const bond_double: u32 = 3;
pub const bond_triple: u32 = 4;
pub const bond_aromatic: u32 = 5;
pub const bond_covalent: u32 = 6;

pub const LigandAtom = struct {
    name: [4]u8,
    name_len: u8,
    element: u8,
    charge: f32,
    pos: [3]f32,
    is_chiral: bool = false,

    pub fn nameSlice(self: *const LigandAtom) []const u8 {
        return self.name[0..self.name_len];
    }
};

pub const LigandBond = struct {
    a1: u32,
    a2: u32,
    boltz_type: u32,
};

pub const Ligand = struct {
    allocator: Allocator,
    comp_id: []u8,
    atoms: []LigandAtom,
    bonds: []LigandBond,
    mol_weight: f32 = 0.0,

    pub fn deinit(self: *Ligand) void {
        self.allocator.free(self.comp_id);
        self.allocator.free(self.atoms);
        self.allocator.free(self.bonds);
        self.* = undefined;
    }
};

fn bondOrderToBoltz(order: zchem.mol.BondOrder, is_aromatic: bool) u32 {
    if (is_aromatic or order == .aromatic) return bond_aromatic;
    return switch (order) {
        .single => bond_single,
        .double => bond_double,
        .triple => bond_triple,
        .aromatic => bond_aromatic,
        else => bond_other,
    };
}

fn formatAtomName(buf: *[4]u8, raw: []const u8) u8 {
    buf.* = .{ ' ', ' ', ' ', ' ' };
    const n: usize = @min(raw.len, 4);
    @memcpy(buf[0..n], raw[0..n]);
    return @intCast(n);
}

fn makeElementName(buf: *[4]u8, atomic_num: u8, counter: u32) u8 {
    const sym = zchem.element.symbol(atomic_num);
    var tmp: [16]u8 = undefined;
    var sym_up: [4]u8 = undefined;
    const slen = @min(sym.len, 2);
    for (0..slen) |i| sym_up[i] = std.ascii.toUpper(sym[i]);
    const formatted = std.fmt.bufPrint(&tmp, "{s}{d}", .{ sym_up[0..slen], counter }) catch sym_up[0..slen];
    return formatAtomName(buf, formatted);
}

fn centerAtoms(atoms: []LigandAtom) void {
    if (atoms.len == 0) return;
    var mean: [3]f64 = .{ 0, 0, 0 };
    for (atoms) |a| {
        mean[0] += a.pos[0];
        mean[1] += a.pos[1];
        mean[2] += a.pos[2];
    }
    const inv: f64 = 1.0 / @as(f64, @floatFromInt(atoms.len));
    for (atoms) |*a| {
        a.pos[0] -= @floatCast(mean[0] * inv);
        a.pos[1] -= @floatCast(mean[1] * inv);
        a.pos[2] -= @floatCast(mean[2] * inv);
    }
}

fn embedWithFallback(allocator: Allocator, mol: *const zchem.Mol, seed: u64) !zchem.Mol {
    if (zchem.embed.embed(allocator, mol, .{
        .seed = seed,
        .optimize = true,
        .torsions = .etkdg_v3,
    })) |m| {
        return m;
    } else |_| {}

    if (zchem.embed.embed(allocator, mol, .{
        .seed = seed,
        .optimize = true,
        .torsions = .zchem,
    })) |m| {
        return m;
    } else |_| {}

    return zchem.embed.embed(allocator, mol, .{
        .seed = seed,
        .optimize = false,
        .torsions = .zchem,
    });
}

/// Build a 3D ligand from a SMILES string using `zchem` (ETKDGv3 + UFF).
pub fn fromSmiles(allocator: Allocator, smiles: []const u8, comp_id: []const u8, seed: u64) !Ligand {
    var mol = try zchem.parseSmiles(allocator, smiles, .{
        .sanitize = true,
        .remove_hs = true,
        .smiles_dialect = .rdkit,
        .lenient = true,
    });
    defer mol.deinit();

    var mol3d = try embedWithFallback(allocator, &mol, seed);
    defer mol3d.deinit();

    const coords3d = mol3d.coords orelse return error.EmbedNoCoords;

    // Input heavy atoms remain at indices 0..mol.atoms.items.len in mol3d
    var idx_map = try allocator.alloc(?u32, mol.atoms.items.len);
    defer allocator.free(idx_map);
    @memset(idx_map, null);

    var atoms_list: std.ArrayList(LigandAtom) = .empty;
    errdefer atoms_list.deinit(allocator);

    var elem_counts: [128]u32 = @splat(0);
    for (mol.atoms.items, 0..) |a, i| {
        if (a.atomic_num == 1) continue;
        const z: u8 = if (a.atomic_num < 128) a.atomic_num else 0;
        elem_counts[z] += 1;
        var name_buf: [4]u8 = undefined;
        const name_len = makeElementName(&name_buf, z, elem_counts[z]);
        const c = coords3d[i];
        idx_map[i] = @intCast(atoms_list.items.len);
        try atoms_list.append(allocator, .{
            .name = name_buf,
            .name_len = name_len,
            .element = z,
            .charge = @floatFromInt(a.formal_charge),
            .pos = .{ @floatCast(c[0]), @floatCast(c[1]), @floatCast(c[2]) },
            .is_chiral = (a.chiral_tag != .none),
        });
    }
    if (atoms_list.items.len == 0) return error.EmptyLigand;

    var bonds_list: std.ArrayList(LigandBond) = .empty;
    errdefer bonds_list.deinit(allocator);
    for (mol.bonds.items) |b| {
        const a1 = idx_map[b.begin] orelse continue;
        const a2 = idx_map[b.end] orelse continue;
        try bonds_list.append(allocator, .{
            .a1 = @min(a1, a2),
            .a2 = @max(a1, a2),
            .boltz_type = bondOrderToBoltz(b.order, b.is_aromatic),
        });
    }

    const atoms = try atoms_list.toOwnedSlice(allocator);
    errdefer allocator.free(atoms);
    centerAtoms(atoms);

    const bonds = try bonds_list.toOwnedSlice(allocator);
    errdefer allocator.free(bonds);

    const cid = try allocator.dupe(u8, comp_id);
    const mw: f32 = @floatCast(zchem.descriptors.molWeight(&mol));
    return .{
        .allocator = allocator,
        .comp_id = cid,
        .atoms = atoms,
        .bonds = bonds,
        .mol_weight = mw,
    };
}

/// Build a 3D ligand from a single wwPDB CCD mmCIF data block.
pub fn fromCcdBlock(allocator: Allocator, text: []const u8, seed: u64) !Ligand {
    var comp = try zchem.ccd.parseBlock(allocator, text, null);
    defer comp.deinit();

    // Prefer sanitized Molecule via zchem (perceives aromaticity cleanly and keeps atom row mapping)
    var rows: []zchem.AtomIdx = &.{};
    if (comp.toMol(allocator, .{
        .sanitize = true,
        .remove_hs = true,
        .lenient = true,
        .rows = &rows,
    })) |mol_val| {
        var mol = mol_val;
        defer mol.deinit();
        defer allocator.free(rows);

        var embedded: ?zchem.Mol = null;
        defer if (embedded) |*m| m.deinit();

        const coords_slice: []const zchem.mol.Coord = if (mol.coords) |c| c else blk: {
            embedded = try embedWithFallback(allocator, &mol, seed);
            break :blk embedded.?.coords orelse return error.EmbedNoCoords;
        };

        var idx_map = try allocator.alloc(?u32, mol.atoms.items.len);
        defer allocator.free(idx_map);
        @memset(idx_map, null);

        var atoms_list: std.ArrayList(LigandAtom) = .empty;
        errdefer atoms_list.deinit(allocator);

        for (mol.atoms.items, 0..) |a, i| {
            if (a.atomic_num == 1) continue;
            const z: u8 = if (a.atomic_num < 128) a.atomic_num else 0;
            var name_buf: [4]u8 = undefined;
            const raw_name = comp.atoms[rows[i]].name;
            const name_len = formatAtomName(&name_buf, raw_name);
            const c = coords_slice[i];
            idx_map[i] = @intCast(atoms_list.items.len);
            try atoms_list.append(allocator, .{
                .name = name_buf,
                .name_len = name_len,
                .element = z,
                .charge = @floatFromInt(a.formal_charge),
                .pos = .{ @floatCast(c[0]), @floatCast(c[1]), @floatCast(c[2]) },
                .is_chiral = (a.chiral_tag != .none),
            });
        }
        if (atoms_list.items.len == 0) return error.EmptyLigand;

        var bonds_list: std.ArrayList(LigandBond) = .empty;
        errdefer bonds_list.deinit(allocator);
        for (mol.bonds.items) |b| {
            const a1 = idx_map[b.begin] orelse continue;
            const a2 = idx_map[b.end] orelse continue;
            try bonds_list.append(allocator, .{
                .a1 = @min(a1, a2),
                .a2 = @max(a1, a2),
                .boltz_type = bondOrderToBoltz(b.order, b.is_aromatic),
            });
        }

        const atoms = try atoms_list.toOwnedSlice(allocator);
        errdefer allocator.free(atoms);
        centerAtoms(atoms);
        const bonds = try bonds_list.toOwnedSlice(allocator);
        errdefer allocator.free(bonds);
        const cid = try allocator.dupe(u8, comp.id);
        const mw: f32 = @floatCast(zchem.descriptors.molWeight(&mol));
        return .{
            .allocator = allocator,
            .comp_id = cid,
            .atoms = atoms,
            .bonds = bonds,
            .mol_weight = mw,
        };
    } else |_| {
        // Fallback for unusual/metal components where full sanitization fails: use raw CCD tables
        const source = comp.bestCoords();
        var idx_map = try allocator.alloc(?u32, comp.atoms.len);
        defer allocator.free(idx_map);
        @memset(idx_map, null);

        var atoms_list: std.ArrayList(LigandAtom) = .empty;
        errdefer atoms_list.deinit(allocator);
        for (comp.atoms, 0..) |a, i| {
            if (a.spec.atomic_num == 1) continue;
            const pos_opt: ?zchem.mol.Coord = switch (source) {
                .ideal => a.ideal orelse a.model,
                .model => a.model orelse a.ideal,
                .none => null,
            };
            const p = pos_opt orelse zchem.mol.Coord{ 0, 0, 0 };
            var name_buf: [4]u8 = undefined;
            const name_len = formatAtomName(&name_buf, a.name);
            idx_map[i] = @intCast(atoms_list.items.len);
            try atoms_list.append(allocator, .{
                .name = name_buf,
                .name_len = name_len,
                .element = if (a.spec.atomic_num < 128) a.spec.atomic_num else 0,
                .charge = @floatFromInt(a.spec.formal_charge),
                .pos = .{ @floatCast(p[0]), @floatCast(p[1]), @floatCast(p[2]) },
            });
        }
        if (atoms_list.items.len == 0) return error.EmptyLigand;

        var bonds_list: std.ArrayList(LigandBond) = .empty;
        errdefer bonds_list.deinit(allocator);
        for (comp.bonds) |b| {
            const a1 = idx_map[b.begin] orelse continue;
            const a2 = idx_map[b.end] orelse continue;
            try bonds_list.append(allocator, .{
                .a1 = @min(a1, a2),
                .a2 = @max(a1, a2),
                .boltz_type = bondOrderToBoltz(b.order, b.order == .aromatic),
            });
        }

        const atoms = try atoms_list.toOwnedSlice(allocator);
        errdefer allocator.free(atoms);
        centerAtoms(atoms);
        const bonds = try bonds_list.toOwnedSlice(allocator);
        errdefer allocator.free(bonds);
        var raw_mw: f64 = 0.0;
        for (comp.atoms) |a| raw_mw += zchem.element.atomicWeight(a.spec.atomic_num);
        const cid = try allocator.dupe(u8, comp.id);
        return .{
            .allocator = allocator,
            .comp_id = cid,
            .atoms = atoms,
            .bonds = bonds,
            .mol_weight = @floatCast(raw_mw),
        };
    }
}

/// Extract a single `data_<CODE>` block by streaming a gzipped wwPDB `components.cif.gz`.
pub fn extractBlockFromGzip(allocator: Allocator, io: std.Io, gz_path: []const u8, code: []const u8) ![]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, gz_path, .{});
    defer file.close(io);

    var in_buf: [64 * 1024]u8 = undefined;
    var fr = file.readerStreaming(io, &in_buf);
    var flate_buf: [std.compress.flate.max_window_len]u8 = undefined;
    var decomp = std.compress.flate.Decompress.init(&fr.interface, .gzip, &flate_buf);
    const reader = &decomp.reader;

    var header_buf: [64]u8 = undefined;
    const target_hdr = try std.fmt.bufPrint(&header_buf, "data_{s}", .{code});

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var collecting = false;

    while (true) {
        const line_opt = reader.takeDelimiter('\n') catch |err| switch (err) {
            error.StreamTooLong => {
                // Skip overly long non-header line if not collecting
                if (!collecting) {
                    _ = try reader.discardDelimiterInclusive('\n');
                    continue;
                }
                return err;
            },
            else => return err,
        };
        const line = line_opt orelse break;
        const trimmed = std.mem.trimEnd(u8, line, "\r \t");
        if (std.mem.startsWith(u8, trimmed, "data_")) {
            if (collecting) break;
            if (std.ascii.eqlIgnoreCase(trimmed, target_hdr)) {
                collecting = true;
                try out.appendSlice(allocator, trimmed);
                try out.append(allocator, '\n');
            }
        } else if (collecting) {
            try out.appendSlice(allocator, line);
            try out.append(allocator, '\n');
        }
    }

    if (!collecting or out.items.len == 0) return error.CcdComponentNotFound;
    return out.toOwnedSlice(allocator);
}

/// Load a CCD ligand from either a direct `.cif` file path, a directory of `<CODE>.cif` files,
/// or a local wwPDB `components.cif.gz` archive (e.g. `~/pdb/data/monomers/components.cif.gz`).
pub fn loadCcd(
    allocator: Allocator,
    io: std.Io,
    code_or_path: []const u8,
    ccd_dir: ?[]const u8,
    home: []const u8,
    seed: u64,
) !Ligand {
    // 1. Direct path if readable
    if (std.Io.Dir.cwd().readFileAlloc(io, code_or_path, allocator, .unlimited)) |raw| {
        defer allocator.free(raw);
        return fromCcdBlock(allocator, raw, seed);
    } else |_| {}

    // Uppercase code for dictionary lookup
    var upper_buf: [32]u8 = undefined;
    if (code_or_path.len == 0 or code_or_path.len > upper_buf.len) return error.InvalidCcdCode;
    for (code_or_path, 0..) |c, i| upper_buf[i] = std.ascii.toUpper(c);
    const code = upper_buf[0..code_or_path.len];

    var fname_buf: [40]u8 = undefined;
    const fname = try std.fmt.bufPrint(&fname_buf, "{s}.cif", .{code});

    // 2. Search individual .cif directories
    const search_dirs = [_]?[]const u8{
        ccd_dir,
        try std.fs.path.join(allocator, &.{ home, ".cache", "zfold", "ccd" }),
        try std.fs.path.join(allocator, &.{ home, ".cache", "localfold", "ccd" }),
    };
    defer allocator.free(search_dirs[1].?);
    defer allocator.free(search_dirs[2].?);

    for (search_dirs) |dir_opt| {
        const dir = dir_opt orelse continue;
        const full = try std.fs.path.join(allocator, &.{ dir, fname });
        defer allocator.free(full);
        if (std.Io.Dir.cwd().readFileAlloc(io, full, allocator, .unlimited)) |raw| {
            defer allocator.free(raw);
            return fromCcdBlock(allocator, raw, seed);
        } else |_| {}
    }

    // 3. Stream components.cif.gz if present
    const gz_candidates = [_]?[]const u8{
        if (ccd_dir) |d| try std.fs.path.join(allocator, &.{ d, "components.cif.gz" }) else null,
        try std.fs.path.join(allocator, &.{ home, "pdb", "data", "monomers", "components.cif.gz" }),
        try std.fs.path.join(allocator, &.{ home, ".cache", "zfold", "components.cif.gz" }),
    };
    defer if (gz_candidates[0]) |p| allocator.free(p);
    defer allocator.free(gz_candidates[1].?);
    defer allocator.free(gz_candidates[2].?);

    for (gz_candidates) |gz_opt| {
        const gz = gz_opt orelse continue;
        if (extractBlockFromGzip(allocator, io, gz, code)) |block| {
            defer allocator.free(block);
            return fromCcdBlock(allocator, block, seed);
        } else |_| {}
    }

    return error.CcdComponentNotFound;
}

test "fromSmiles builds 3D centered ligand with aromatic bonds (aspirin & sotorasib)" {
    const allocator = std.testing.allocator;

    // Aspirin: 13 heavy atoms, 13 heavy bonds (6 aromatic)
    var asp = try fromSmiles(allocator, "CC(=O)Oc1ccccc1C(=O)O", "ASP", 42);
    defer asp.deinit();
    try std.testing.expectEqual(@as(usize, 13), asp.atoms.len);
    try std.testing.expectEqual(@as(usize, 13), asp.bonds.len);
    var n_arom: usize = 0;
    for (asp.bonds) |b| {
        if (b.boltz_type == bond_aromatic) n_arom += 1;
    }
    try std.testing.expectEqual(@as(usize, 6), n_arom);
    var sum: [3]f64 = .{ 0, 0, 0 };
    for (asp.atoms) |a| {
        for (0..3) |d| {
            try std.testing.expect(std.math.isFinite(a.pos[d]));
            sum[d] += a.pos[d];
        }
    }
    try std.testing.expect(@abs(sum[0]) < 1e-4);
    try std.testing.expect(@abs(sum[1]) < 1e-4);
    try std.testing.expect(@abs(sum[2]) < 1e-4);

    // Sotorasib (KRAS G12C inhibitor, 41 heavy atoms)
    var sot = try fromSmiles(
        allocator,
        "C=CC(=O)N1CCN(C[C@@H]1C)c2nc(=O)n(c3nc(c(cc23)F)c4c(cccc4O)F)c5c(C(C)C)ccnc5C",
        "SOT",
        42,
    );
    defer sot.deinit();
    try std.testing.expectEqual(@as(usize, 41), sot.atoms.len);
    try std.testing.expect(sot.bonds.len >= 44);
}

test "fromCcdBlock parses glycerol (GOL) with ideal coordinates" {
    const allocator = std.testing.allocator;
    const gol_cif =
        \\data_GOL
        \\_chem_comp.id GOL
        \\loop_
        \\_chem_comp_atom.atom_id
        \\_chem_comp_atom.type_symbol
        \\_chem_comp_atom.charge
        \\_chem_comp_atom.pdbx_model_Cartn_x_ideal
        \\_chem_comp_atom.pdbx_model_Cartn_y_ideal
        \\_chem_comp_atom.pdbx_model_Cartn_z_ideal
        \\C1 C 0 -1.258 0.004 -0.256
        \\O1 O 0 -2.411 0.145 0.576
        \\C2 C 0 0.000 -0.231 0.583
        \\O2 O 0 0.000 -1.525 1.186
        \\C3 C 0 1.258 -0.004 -0.256
        \\O3 O 0 2.411 0.145 0.576
        \\loop_
        \\_chem_comp_bond.atom_id_1
        \\_chem_comp_bond.atom_id_2
        \\_chem_comp_bond.value_order
        \\C1 O1 SING
        \\C1 C2 SING
        \\C2 O2 SING
        \\C2 C3 SING
        \\C3 O3 SING
        \\
    ;
    var gol = try fromCcdBlock(allocator, gol_cif, 42);
    defer gol.deinit();
    try std.testing.expectEqualStrings("GOL", gol.comp_id);
    try std.testing.expectEqual(@as(usize, 6), gol.atoms.len);
    try std.testing.expectEqual(@as(usize, 5), gol.bonds.len);
    try std.testing.expectEqualStrings("C1", gol.atoms[0].nameSlice());
    try std.testing.expectEqual(bond_single, gol.bonds[0].boltz_type);
}
