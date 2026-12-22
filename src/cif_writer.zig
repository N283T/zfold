//! Minimal mmCIF and PDB coordinate writers for predicted biomolecular structures
//! (proteins, DNA/RNA nucleic acids, and small-molecule HETATM ligands).

const std = @import("std");
const feat = @import("featurize.zig");
const boltz2 = @import("boltz2.zig");

fn ensureParentDir(io: std.Io, path: []const u8) !void {
    if (std.fs.path.dirname(path)) |dir| {
        if (dir.len > 0) try std.Io.Dir.cwd().createDirPath(io, dir);
    }
}

pub fn writeStructure(io: std.Io, path: []const u8, pf: *const feat.ProteinFeatures, coords: []const f32, bfactors: ?[]const f32) !void {
    try ensureParentDir(io, path);
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var buf: [64 * 1024]u8 = undefined;
    var fw = file.writerStreaming(io, &buf);
    const w = &fw.interface;
    if (std.ascii.endsWithIgnoreCase(path, ".pdb")) {
        try writePdb(w, pf, coords, bfactors);
    } else {
        try writeCif(w, pf, coords, bfactors);
    }
    try w.flush();
}

pub fn writeBoltz2Structure(io: std.Io, path: []const u8, inp: *const boltz2.Boltz2Input, coords: []const f32, bfactors: ?[]const f32) !void {
    try writeAtomRecordsStructure(io, path, inp.atoms, coords, bfactors);
}

pub fn writeAtomRecordsStructure(io: std.Io, path: []const u8, atoms: []const boltz2.AtomRecord, coords: []const f32, bfactors: ?[]const f32) !void {
    try ensureParentDir(io, path);
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var buf: [64 * 1024]u8 = undefined;
    var fw = file.writerStreaming(io, &buf);
    const w = &fw.interface;
    if (std.ascii.endsWithIgnoreCase(path, ".pdb")) {
        try writeAtomRecordsPdb(w, atoms, coords, bfactors);
    } else {
        try writeAtomRecordsCif(w, atoms, coords, bfactors);
    }
    try w.flush();
}

const cif_header =
    \\data_zfold
    \\#
    \\loop_
    \\_atom_site.group_PDB
    \\_atom_site.id
    \\_atom_site.type_symbol
    \\_atom_site.label_atom_id
    \\_atom_site.label_alt_id
    \\_atom_site.label_comp_id
    \\_atom_site.label_asym_id
    \\_atom_site.label_entity_id
    \\_atom_site.label_seq_id
    \\_atom_site.pdbx_PDB_ins_code
    \\_atom_site.Cartn_x
    \\_atom_site.Cartn_y
    \\_atom_site.Cartn_z
    \\_atom_site.occupancy
    \\_atom_site.B_iso_or_equiv
    \\_atom_site.auth_seq_id
    \\_atom_site.auth_comp_id
    \\_atom_site.auth_asym_id
    \\_atom_site.auth_atom_id
    \\_atom_site.pdbx_PDB_model_num
    \\
;

pub fn writeCif(w: *std.Io.Writer, pf: *const feat.ProteinFeatures, coords: []const f32, bfactors: ?[]const f32) !void {
    try w.writeAll(cif_header);
    var cur_ent: usize = 0;
    var prev_cid: u8 = 0;
    for (pf.atoms, 0..) |a, i| {
        if (prev_cid == 0 or a.chain_id != prev_cid) {
            cur_ent += 1;
            prev_cid = a.chain_id;
        }
        const x = coords[i * 3 + 0];
        const y = coords[i * 3 + 1];
        const z = coords[i * 3 + 2];
        const bf: f32 = if (bfactors) |b| b[i] else 0.0;
        const el = feat.elementSymbol(a.element);
        try w.print(
            "ATOM {d} {s} {s} . {s} {c} {d} {d} ? {d:.3} {d:.3} {d:.3} 1.00 {d:.2} {d} {s} {c} {s} 1\n",
            .{ i + 1, el, a.atom_name, &a.resname, a.chain_id, cur_ent, a.resseq, x, y, z, bf, a.resseq, &a.resname, a.chain_id, a.atom_name },
        );
    }
    try w.writeAll("#\n");
}

pub fn writePdb(w: *std.Io.Writer, pf: *const feat.ProteinFeatures, coords: []const f32, bfactors: ?[]const f32) !void {
    for (pf.atoms, 0..) |a, i| {
        const x = coords[i * 3 + 0];
        const y = coords[i * 3 + 1];
        const z = coords[i * 3 + 2];
        const bf: f32 = if (bfactors) |b| b[i] else 0.0;
        const el = feat.elementSymbol(a.element);
        var name4: [4]u8 = "    ".*;
        if (a.atom_name.len < 4) {
            @memcpy(name4[1 .. 1 + a.atom_name.len], a.atom_name);
        } else {
            @memcpy(&name4, a.atom_name[0..4]);
        }
        try w.print(
            "ATOM  {d:>5} {s} {s} {c}{d:>4}    {d:>8.3}{d:>8.3}{d:>8.3}  1.00{d:>6.2}          {s:>2}\n",
            .{ (i + 1) % 100000, &name4, &a.resname, a.chain_id, a.resseq, x, y, z, bf, el },
        );
    }
    try w.writeAll("END\n");
}

fn cifQuoteAtom(buf: *[8]u8, name: []const u8) []const u8 {
    if (std.mem.indexOfScalar(u8, name, '\'') != null) {
        buf[0] = '"';
        @memcpy(buf[1 .. 1 + name.len], name);
        buf[1 + name.len] = '"';
        return buf[0 .. name.len + 2];
    }
    return name;
}

pub fn writeBoltz2Cif(w: *std.Io.Writer, inp: *const boltz2.Boltz2Input, coords: []const f32, bfactors: ?[]const f32) !void {
    try writeAtomRecordsCif(w, inp.atoms, coords, bfactors);
}

pub fn writeAtomRecordsCif(w: *std.Io.Writer, atoms: []const boltz2.AtomRecord, coords: []const f32, bfactors: ?[]const f32) !void {
    try w.writeAll(cif_header);
    var qbuf: [8]u8 = undefined;
    for (atoms, 0..) |a, i| {
        const x = coords[i * 3 + 0];
        const y = coords[i * 3 + 1];
        const z = coords[i * 3 + 2];
        const bf: f32 = if (bfactors) |b| b[i] else 0.0;
        const grp: []const u8 = if (a.is_het) "HETATM" else "ATOM";
        const el = a.elementSymbol();
        const aname = cifQuoteAtom(&qbuf, a.atomName());
        const comp = a.compId();
        const seq_str: []const u8 = if (a.is_het) "." else "";
        if (a.is_het) {
            try w.print(
                "{s} {d} {s} {s} . {s} {c} {d} {s} ? {d:.3} {d:.3} {d:.3} 1.00 {d:.2} {d} {s} {c} {s} 1\n",
                .{ grp, i + 1, el, aname, comp, a.chain_id, a.entity_id, seq_str, x, y, z, bf, a.resseq, comp, a.chain_id, aname },
            );
        } else {
            try w.print(
                "{s} {d} {s} {s} . {s} {c} {d} {d} ? {d:.3} {d:.3} {d:.3} 1.00 {d:.2} {d} {s} {c} {s} 1\n",
                .{ grp, i + 1, el, aname, comp, a.chain_id, a.entity_id, a.resseq, x, y, z, bf, a.resseq, comp, a.chain_id, aname },
            );
        }
    }
    try w.writeAll("#\n");
}

pub fn writeBoltz2Pdb(w: *std.Io.Writer, inp: *const boltz2.Boltz2Input, coords: []const f32, bfactors: ?[]const f32) !void {
    try writeAtomRecordsPdb(w, inp.atoms, coords, bfactors);
}

pub fn writeAtomRecordsPdb(w: *std.Io.Writer, atoms: []const boltz2.AtomRecord, coords: []const f32, bfactors: ?[]const f32) !void {
    for (atoms, 0..) |a, i| {
        const x = coords[i * 3 + 0];
        const y = coords[i * 3 + 1];
        const z = coords[i * 3 + 2];
        const bf: f32 = if (bfactors) |b| b[i] else 0.0;
        const grp: []const u8 = if (a.is_het) "HETATM" else "ATOM  ";
        const el = a.elementSymbol();
        const raw_name = a.atomName();
        var name4: [4]u8 = "    ".*;
        if (raw_name.len < 4 and el.len == 1) {
            @memcpy(name4[1 .. 1 + raw_name.len], raw_name);
        } else {
            const n = @min(raw_name.len, 4);
            @memcpy(name4[0..n], raw_name[0..n]);
        }
        const comp = a.compId();
        var res3: [3]u8 = "   ".*;
        const cl = @min(comp.len, 3);
        @memcpy(res3[3 - cl .. 3], comp[0..cl]);
        try w.print(
            "{s}{d:>5} {s} {s} {c}{d:>4}    {d:>8.3}{d:>8.3}{d:>8.3}  1.00{d:>6.2}          {s:>2}\n",
            .{ grp, (i + 1) % 100000, &name4, &res3, a.chain_id, a.resseq, x, y, z, bf, el },
        );
    }
    try w.writeAll("END\n");
}
