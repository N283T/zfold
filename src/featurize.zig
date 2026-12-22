//! Pure-Zig protein monomer and multimer featurization for SimpleFold2, E1-600M,
//! and ESMC-6B. Zero Python / RDKit / atomworks runtime dependency.

const std = @import("std");
const Allocator = std.mem.Allocator;
pub const aa = @import("aa_templates.zig");

pub const ref_scale: f32 = 5.0;
pub const coord_scale: f32 = 16.0;

pub const ChainSpec = struct {
    chain_id: u8,
    sequence: []const u8,
};

pub const AtomMeta = struct {
    chain_id: u8,
    resseq: u32,
    resname: [3]u8,
    atom_name: []const u8,
    element: u8,
    token_idx: u32,
};

pub const ProteinFeatures = struct {
    allocator: Allocator,
    n_tokens: u32,
    n_atoms: u32,
    max_atoms_per_token: u32,

    chains: []ChainSpec,
    atoms: []AtomMeta,

    // Token-level features
    res_feat: []f32, // [M, 37]
    residue_pe_pos: []f32, // [M, 4]: residue_index, entity_id, asym_id, sym_id
    token_rep_atom_idxs: []u32, // [M]
    pool_idx: []u32, // [M, max_atoms_per_token]
    pool_w: []f32, // [M, max_atoms_per_token]

    // Atom-level features
    atom_to_token_map: []u32, // [N]
    atom_to_tokatom_idx: []u32, // [N]: local atom index within residue (0..n_res_atoms-1)
    token_asym_id: []u32, // [M]: chain index (0..n_chains-1)
    ref_pos_scaled: []f32, // [N, 3] (Angstrom / 5.0)
    atom_pe_pos: []f32, // [N, 4]: [ref_space_uid, ref_pos_scaled]
    /// Static atom feature block of width 425 = 37 (res_feat) + 1 (charge) + 1 (ref_mask) +
    /// 1 (resolved_mask) + 1 (is_atomized) + 128 (ref_element) + 256 (ref_atom_name_chars).
    atom_tail_425: []f32, // [N, 425] (actually ordered per SimpleFold2: see buildAtomInput)

    // Exact per-atom fields for SimpleFold2 atom_input assembly:
    // [ref_pos_emb (768), noised_pos_emb (768), atom_feat_from_res (37), atom_index_from_res (256),
    //  ref_charge (1), ref_mask (1), resolved (1), is_atomized (1), ref_element (128), ref_atom_name_chars (256)]
    atom_post_index_388: []f32, // [N, 388] (charge..ref_atom_name_chars)
    atom_res_feat_37: []f32, // [N, 37]
    atom_to_token_f32: []f32, // [N]

    pub fn deinit(self: *ProteinFeatures) void {
        const a = self.allocator;
        for (self.chains) |c| a.free(c.sequence);
        a.free(self.chains);
        a.free(self.atoms);
        a.free(self.res_feat);
        a.free(self.residue_pe_pos);
        a.free(self.token_rep_atom_idxs);
        a.free(self.pool_idx);
        a.free(self.pool_w);
        a.free(self.atom_to_token_map);
        a.free(self.atom_to_tokatom_idx);
        a.free(self.token_asym_id);
        a.free(self.ref_pos_scaled);
        a.free(self.atom_pe_pos);
        a.free(self.atom_tail_425);
        a.free(self.atom_post_index_388);
        a.free(self.atom_res_feat_37);
        a.free(self.atom_to_token_f32);
        self.* = undefined;
    }
};

/// Build all SimpleFold2 protein features from a `:`-separated sequence string
/// (e.g. `"NLYIQWLKDGGPSSGRPPPS"` for a monomer or `"SEQ1:SEQ2"` for a multimer).
pub fn buildProtein(allocator: Allocator, seq_spec: []const u8) !ProteinFeatures {
    var chain_list: std.ArrayList(ChainSpec) = .empty;
    errdefer {
        for (chain_list.items) |c| allocator.free(c.sequence);
        chain_list.deinit(allocator);
    }

    var it = std.mem.splitScalar(u8, seq_spec, ':');
    var chain_idx: usize = 0;
    while (it.next()) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (trimmed.len == 0) continue;
        const clean = try allocator.alloc(u8, trimmed.len);
        errdefer allocator.free(clean);
        for (trimmed, clean) |c, *dst| {
            const up = std.ascii.toUpper(c);
            if (aa.lookupOrUnk(up) == null) return error.UnsupportedAminoAcid;
            dst.* = up;
        }
        const cid: u8 = @intCast('A' + (chain_idx % 26));
        try chain_list.append(allocator, .{ .chain_id = cid, .sequence = clean });
        chain_idx += 1;
    }
    if (chain_list.items.len == 0) return error.EmptySequence;

    // Assign entity_id and sym_id matching SimpleFold2 / AF3 conventions:
    // identical sequences share entity_id and get incrementing sym_id (0, 1, ...).
    const n_chains = chain_list.items.len;
    const chain_entity = try allocator.alloc(u32, n_chains);
    defer allocator.free(chain_entity);
    const chain_sym = try allocator.alloc(u32, n_chains);
    defer allocator.free(chain_sym);
    var next_entity: u32 = 0;
    for (chain_list.items, 0..) |ch, ci| {
        var found_entity: ?u32 = null;
        var sym: u32 = 0;
        for (chain_list.items[0..ci], 0..) |prev, pi| {
            if (std.mem.eql(u8, prev.sequence, ch.sequence)) {
                found_entity = chain_entity[pi];
                sym += 1;
            }
        }
        if (found_entity) |eid| {
            chain_entity[ci] = eid;
            chain_sym[ci] = sym;
        } else {
            chain_entity[ci] = next_entity;
            chain_sym[ci] = 0;
            next_entity += 1;
        }
    }

    // Count tokens and atoms
    var n_tokens: u32 = 0;
    var n_atoms: u32 = 0;
    var max_atoms: u32 = 1;
    for (chain_list.items) |ch| {
        for (ch.sequence) |c| {
            const tpl = aa.lookupOrUnk(c).?;
            n_tokens += 1;
            const na: u32 = @intCast(tpl.atoms.len);
            n_atoms += na;
            if (na > max_atoms) max_atoms = na;
        }
    }

    const atoms = try allocator.alloc(AtomMeta, n_atoms);
    errdefer allocator.free(atoms);
    const res_feat = try allocator.alloc(f32, @as(usize, n_tokens) * 37);
    errdefer allocator.free(res_feat);
    @memset(res_feat, 0.0);
    const residue_pe_pos = try allocator.alloc(f32, @as(usize, n_tokens) * 4);
    errdefer allocator.free(residue_pe_pos);
    const token_rep_atom_idxs = try allocator.alloc(u32, n_tokens);
    errdefer allocator.free(token_rep_atom_idxs);
    const pool_idx = try allocator.alloc(u32, @as(usize, n_tokens) * max_atoms);
    errdefer allocator.free(pool_idx);
    @memset(pool_idx, 0);
    const pool_w = try allocator.alloc(f32, @as(usize, n_tokens) * max_atoms);
    errdefer allocator.free(pool_w);
    @memset(pool_w, 0.0);

    const atom_to_token_map = try allocator.alloc(u32, n_atoms);
    errdefer allocator.free(atom_to_token_map);
    const atom_to_tokatom_idx = try allocator.alloc(u32, n_atoms);
    errdefer allocator.free(atom_to_tokatom_idx);
    const token_asym_id = try allocator.alloc(u32, n_tokens);
    errdefer allocator.free(token_asym_id);
    const atom_to_token_f32 = try allocator.alloc(f32, n_atoms);
    errdefer allocator.free(atom_to_token_f32);
    const ref_pos_scaled = try allocator.alloc(f32, @as(usize, n_atoms) * 3);
    errdefer allocator.free(ref_pos_scaled);
    const atom_pe_pos = try allocator.alloc(f32, @as(usize, n_atoms) * 4);
    errdefer allocator.free(atom_pe_pos);
    const atom_tail_425 = try allocator.alloc(f32, 1); // unused placeholder kept for ABI clarity
    errdefer allocator.free(atom_tail_425);
    const atom_post_index_388 = try allocator.alloc(f32, @as(usize, n_atoms) * 388);
    errdefer allocator.free(atom_post_index_388);
    @memset(atom_post_index_388, 0.0);
    const atom_res_feat_37 = try allocator.alloc(f32, @as(usize, n_atoms) * 37);
    errdefer allocator.free(atom_res_feat_37);
    @memset(atom_res_feat_37, 0.0);

    var tok: u32 = 0;
    var aidx: u32 = 0;
    for (chain_list.items, 0..) |ch, ci| {
        for (ch.sequence, 0..) |c, r_in_chain| {
            const tpl = aa.lookupOrUnk(c).?;
            // res_feat[tok]: [is_protein=1, is_rna=0, is_dna=0, is_ligand=0, is_atomized=0, restype(32)]
            const rf = res_feat[@as(usize, tok) * 37 ..][0..37];
            rf[0] = 1.0;
            rf[5 + tpl.restype_idx] = 1.0;

            // residue_pe_pos: [residue_index, entity_id, asym_id, sym_id]
            const rp = residue_pe_pos[@as(usize, tok) * 4 ..][0..4];
            rp[0] = @floatFromInt(r_in_chain);
            rp[1] = @floatFromInt(chain_entity[ci]);
            rp[2] = @floatFromInt(ci);
            rp[3] = @floatFromInt(chain_sym[ci]);
            token_asym_id[tok] = @intCast(ci);

            const start_atom = aidx;
            token_rep_atom_idxs[tok] = start_atom + tpl.rep_atom_local;
            const n_res_atoms: f32 = @floatFromInt(tpl.atoms.len);
            const w: f32 = 1.0 / (n_res_atoms + 1e-6);

            for (tpl.atoms, 0..) |at, slot| {
                atoms[aidx] = .{
                    .chain_id = ch.chain_id,
                    .resseq = @intCast(r_in_chain + 1),
                    .resname = tpl.code3,
                    .atom_name = at.name,
                    .element = at.element,
                    .token_idx = tok,
                };
                atom_to_token_map[aidx] = tok;
                atom_to_tokatom_idx[aidx] = @intCast(slot);
                atom_to_token_f32[aidx] = @floatFromInt(tok);
                pool_idx[@as(usize, tok) * max_atoms + slot] = aidx;
                pool_w[@as(usize, tok) * max_atoms + slot] = w;

                const rps = ref_pos_scaled[@as(usize, aidx) * 3 ..][0..3];
                rps[0] = at.ref_pos[0] / ref_scale;
                rps[1] = at.ref_pos[1] / ref_scale;
                rps[2] = at.ref_pos[2] / ref_scale;

                const ap = atom_pe_pos[@as(usize, aidx) * 4 ..][0..4];
                ap[0] = @floatFromInt(tok); // ref_space_uid = residue index globally
                ap[1] = rps[0];
                ap[2] = rps[1];
                ap[3] = rps[2];

                @memcpy(atom_res_feat_37[@as(usize, aidx) * 37 ..][0..37], rf);

                // atom_post_index_388:
                //   [0]: ref_charge
                //   [1]: ref_mask (1.0)
                //   [2]: resolved_atom_mask (1.0)
                //   [3]: is_atomized_atom_level (0.0)
                //   [4..132]: ref_element one-hot (128)
                //   [132..388]: ref_atom_name_chars (4 * 64)
                const post = atom_post_index_388[@as(usize, aidx) * 388 ..][0..388];
                post[0] = at.charge;
                post[1] = 1.0;
                post[2] = 1.0;
                post[3] = 0.0;
                if (at.element < 128) post[4 + at.element] = 1.0;
                // AF3 atom name char encoding: pad to 4 chars with spaces, ord(c) - 32.
                for (0..4) |ci_char| {
                    const ch_byte: u8 = if (ci_char < at.name.len) at.name[ci_char] else ' ';
                    const code: usize = if (ch_byte >= 32 and ch_byte < 96) ch_byte - 32 else 0;
                    post[132 + ci_char * 64 + code] = 1.0;
                }

                aidx += 1;
            }
            tok += 1;
        }
    }

    return .{
        .allocator = allocator,
        .n_tokens = n_tokens,
        .n_atoms = n_atoms,
        .max_atoms_per_token = max_atoms,
        .chains = try chain_list.toOwnedSlice(allocator),
        .atoms = atoms,
        .res_feat = res_feat,
        .residue_pe_pos = residue_pe_pos,
        .token_rep_atom_idxs = token_rep_atom_idxs,
        .pool_idx = pool_idx,
        .pool_w = pool_w,
        .atom_to_token_map = atom_to_token_map,
        .atom_to_tokatom_idx = atom_to_tokatom_idx,
        .token_asym_id = token_asym_id,
        .ref_pos_scaled = ref_pos_scaled,
        .atom_pe_pos = atom_pe_pos,
        .atom_tail_425 = atom_tail_425,
        .atom_post_index_388 = atom_post_index_388,
        .atom_res_feat_37 = atom_res_feat_37,
        .atom_to_token_f32 = atom_to_token_f32,
    };
}

/// Element atomic number to standard symbol (covers all protein elements).
pub fn elementSymbol(z: u8) []const u8 {
    return switch (z) {
        1 => "H",
        6 => "C",
        7 => "N",
        8 => "O",
        15 => "P",
        16 => "S",
        34 => "SE",
        else => "X",
    };
}

test "featurize 20 standard amino acids matches atomworks layout" {
    var pf = try buildProtein(std.testing.allocator, "ACDEFGHIKLMNPQRSTVWY");
    defer pf.deinit();
    try std.testing.expectEqual(@as(u32, 20), pf.n_tokens);
    try std.testing.expectEqual(@as(u32, 167), pf.n_atoms);
    try std.testing.expectEqual(@as(u32, 14), pf.max_atoms_per_token);
    // GLY (index 5) has 4 atoms and rep atom = CA (local 1)
    try std.testing.expectEqualStrings("GLY", &pf.atoms[pf.token_rep_atom_idxs[5]].resname);
    try std.testing.expectEqualStrings("CA", pf.atoms[pf.token_rep_atom_idxs[5]].atom_name);
    // ALA (index 0) rep atom = CB
    try std.testing.expectEqualStrings("CB", pf.atoms[pf.token_rep_atom_idxs[0]].atom_name);
}
