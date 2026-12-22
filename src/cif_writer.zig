//! Minimal mmCIF and PDB coordinate writers for predicted structures.

const std = @import("std");
const feat = @import("featurize.zig");

pub fn writeStructure(io: std.Io, path: []const u8, pf: *const feat.ProteinFeatures, coords: []const f32, bfactors: ?[]const f32) !void {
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

pub fn writeCif(w: *std.Io.Writer, pf: *const feat.ProteinFeatures, coords: []const f32, bfactors: ?[]const f32) !void {
    try w.writeAll(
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
    );
    for (pf.atoms, 0..) |a, i| {
        const x = coords[i * 3 + 0];
        const y = coords[i * 3 + 1];
        const z = coords[i * 3 + 2];
        const bf: f32 = if (bfactors) |b| b[i] else 0.0;
        const el = feat.elementSymbol(a.element);
        try w.print(
            "ATOM {d} {s} {s} . {s} {c} 1 {d} ? {d:.3} {d:.3} {d:.3} 1.00 {d:.2} {d} {s} {c} {s} 1\n",
            .{ i + 1, el, a.atom_name, &a.resname, a.chain_id, a.resseq, x, y, z, bf, a.resseq, &a.resname, a.chain_id, a.atom_name },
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
