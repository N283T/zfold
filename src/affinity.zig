//! Universal Boltz-2 Binding Affinity Prediction Engine (`boltz2_aff`).
//!
//! Works with ANY structure-prediction model in `zfold` (`boltz2`, `protenix2`, `chai1`,
//! `esmfold2`, `bioemu2`) by:
//!   1. `cropPocket`: Spatial+contiguous pocket cropper matching official
//!      `boltz/data/crop/affinity.py` (`neighborhood_size=10`, `max_tokens_protein=200`,
//!      `max_tokens=256`, `max_atoms=2048`).
//!   2. `mapCoordsToBoltz2`: Maps predicted 3D atomic coordinates from any model's
//!      `[]boltz2.AtomRecord` layout into a (possibly cropped) `Boltz2Input`.
//!   3. `AffinityModel`: Runs the official `affinity_module1` (8-layer masked
//!      `PairformerNoSeqModule`) + `affinity_module2` (4-layer masked `PairformerNoSeqModule`)
//!      ensemble in FP32 (matching official `torch.autocast(enabled=False)`), with optional
//!      molecular-weight correction (`--affinity-mw-correction`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const gpu = @import("gpu.zig");
const metal = gpu.metal;
const st = @import("safetensors.zig");
const pf = @import("pairformer.zig");
const aa = @import("aa_templates.zig");
const na = @import("nucleic_templates.zig");
const lig_mod = @import("ligand.zig");
const boltz2 = @import("boltz2.zig");

const token_s: u32 = boltz2.token_s; // 384
const token_z: u32 = boltz2.token_z; // 128

pub const CropConfig = struct {
    neighborhood_size: usize = 10,
    max_tokens_protein: usize = 200,
    max_tokens: usize = 256,
    max_atoms: usize = 2048,
};

pub const CropResult = struct {
    allocator: Allocator,
    keep_mask: []bool, // [T_full]
    was_cropped: bool,
    n_full_tokens: usize,
    n_kept_tokens: usize,
    n_kept_protein: usize,
    n_kept_atoms: usize,

    pub fn deinit(self: *CropResult) void {
        self.allocator.free(self.keep_mask);
        self.* = undefined;
    }
};

const AtomKey = struct {
    chain_id: u8,
    resseq: u32,
    is_het: bool,
    name: [4]u8,
    name_len: u8,
};

fn makeAtomKey(rec: boltz2.AtomRecord) AtomKey {
    var nm: [4]u8 = .{ 0, 0, 0, 0 };
    const s = rec.atomName();
    @memcpy(nm[0..s.len], s);
    return .{
        .chain_id = rec.chain_id,
        .resseq = rec.resseq,
        .is_het = rec.is_het,
        .name = nm,
        .name_len = @intCast(s.len),
    };
}

fn makeAtomKeyParts(chain_id: u8, resseq: u32, is_het: bool, name: []const u8) AtomKey {
    var nm: [4]u8 = .{ 0, 0, 0, 0 };
    const nlen = @min(name.len, 4);
    @memcpy(nm[0..nlen], name[0..nlen]);
    return .{
        .chain_id = chain_id,
        .resseq = resseq,
        .is_het = is_het,
        .name = nm,
        .name_len = @intCast(nlen),
    };
}

/// Find the 3D coordinate of a specific atom from `(src_atoms, src_coords)`.
fn buildAtomLookup(
    allocator: Allocator,
    src_atoms: []const boltz2.AtomRecord,
) !std.AutoHashMap(AtomKey, u32) {
    var map = std.AutoHashMap(AtomKey, u32).init(allocator);
    try map.ensureTotalCapacity(@intCast(src_atoms.len));
    for (src_atoms, 0..) |rec, idx| {
        map.putAssumeCapacity(makeAtomKey(rec), @intCast(idx));
    }
    return map;
}

/// Crop a biomolecular complex around `target_ligand_chain` matching official
/// `boltz/data/crop/affinity.py` (`AffinityCropper`).
///
/// Works with predicted 3D structures from any folding model (`boltz2`, `protenix2`,
/// `chai1`, `esmfold2`, `bioemu2`). If the full complex already satisfies
/// `n_non_ligand <= max_tokens_protein`, `n_tokens <= max_tokens`, and `n_atoms <= max_atoms`,
/// returns `was_cropped = false` with all tokens kept.
pub fn cropPocket(
    allocator: Allocator,
    chains: []const boltz2.ChainInput,
    src_atoms: []const boltz2.AtomRecord,
    src_coords: []const f32,
    target_ligand_chain: usize,
    cfg: CropConfig,
) !CropResult {
    if (target_ligand_chain >= chains.len) return error.InvalidLigandChain;
    if (chains[target_ligand_chain] != .ligand) return error.InvalidLigandChain;

    const chain_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

    const TokenInfo = struct {
        asym_id: u32,
        res_idx: i32,
        atom_num: usize,
        is_nonpolymer: bool,
        is_target_ligand: bool,
        resolved: bool,
        center: [3]f32,
    };

    var tokens: std.ArrayList(TokenInfo) = .empty;
    defer tokens.deinit(allocator);

    var atom_map = try buildAtomLookup(allocator, src_atoms);
    defer atom_map.deinit();

    // Also track per-chain ligand atom index list in src_atoms for fallback if atom names differ
    var chain_het_atoms: std.ArrayList(std.ArrayList(u32)) = .empty;
    defer {
        for (chain_het_atoms.items) |*l| l.deinit(allocator);
        chain_het_atoms.deinit(allocator);
    }
    try chain_het_atoms.resize(allocator, chains.len);
    for (chain_het_atoms.items) |*l| l.* = .empty;
    for (src_atoms, 0..) |rec, a_i| {
        if (!rec.is_het) continue;
        for (0..chains.len) |ci| {
            if (rec.chain_id == chain_letters[ci % chain_letters.len]) {
                try chain_het_atoms.items[ci].append(allocator, @intCast(a_i));
                break;
            }
        }
    }

    var total_atoms: usize = 0;
    var total_non_ligand: usize = 0;
    var chain_ranges = try allocator.alloc([2]usize, chains.len);
    defer allocator.free(chain_ranges);

    for (chains, 0..) |ch_in, c_idx| {
        const c_start = tokens.items.len;
        const ch_char: u8 = chain_letters[c_idx % chain_letters.len];
        switch (ch_in) {
            .protein => |seq| {
                for (seq, 0..) |ch, r_idx| {
                    const tmpl = aa.lookup(ch) orelse return error.UnknownAminoAcid;
                    const key = makeAtomKeyParts(ch_char, @intCast(r_idx + 1), false, "CA");
                    const ai_opt = atom_map.get(key);
                    const coord: [3]f32 = if (ai_opt) |ai|
                        .{ src_coords[@as(usize, ai) * 3 + 0], src_coords[@as(usize, ai) * 3 + 1], src_coords[@as(usize, ai) * 3 + 2] }
                    else
                        .{ 0, 0, 0 };
                    try tokens.append(allocator, .{
                        .asym_id = @intCast(c_idx),
                        .res_idx = @intCast(r_idx),
                        .atom_num = tmpl.atoms.len,
                        .is_nonpolymer = false,
                        .is_target_ligand = false,
                        .resolved = ai_opt != null,
                        .center = coord,
                    });
                    total_atoms += tmpl.atoms.len;
                    total_non_ligand += 1;
                }
            },
            .dna, .rna => |seq| {
                const is_dna = (ch_in == .dna);
                for (seq, 0..) |ch, r_idx| {
                    const tmpl = (if (is_dna) na.getDna(ch) else na.getRna(ch)) orelse return error.UnknownNucleotide;
                    const center_name = tmpl.atoms[tmpl.center_idx].name;
                    const key = makeAtomKeyParts(ch_char, @intCast(r_idx + 1), false, center_name);
                    const ai_opt = atom_map.get(key);
                    const coord: [3]f32 = if (ai_opt) |ai|
                        .{ src_coords[@as(usize, ai) * 3 + 0], src_coords[@as(usize, ai) * 3 + 1], src_coords[@as(usize, ai) * 3 + 2] }
                    else
                        .{ 0, 0, 0 };
                    try tokens.append(allocator, .{
                        .asym_id = @intCast(c_idx),
                        .res_idx = @intCast(r_idx),
                        .atom_num = tmpl.atoms.len,
                        .is_nonpolymer = false,
                        .is_target_ligand = false,
                        .resolved = ai_opt != null,
                        .center = coord,
                    });
                    total_atoms += tmpl.atoms.len;
                    total_non_ligand += 1;
                }
            },
            .ligand => |lig| {
                for (lig.atoms, 0..) |at, li| {
                    const key = makeAtomKeyParts(ch_char, 1, true, at.nameSlice());
                    const ai_opt: ?u32 = atom_map.get(key) orelse if (li < chain_het_atoms.items[c_idx].items.len)
                        chain_het_atoms.items[c_idx].items[li]
                    else
                        null;
                    const coord: [3]f32 = if (ai_opt) |ai|
                        .{ src_coords[@as(usize, ai) * 3 + 0], src_coords[@as(usize, ai) * 3 + 1], src_coords[@as(usize, ai) * 3 + 2] }
                    else
                        at.pos;
                    try tokens.append(allocator, .{
                        .asym_id = @intCast(c_idx),
                        .res_idx = 0,
                        .atom_num = 1,
                        .is_nonpolymer = true,
                        .is_target_ligand = (c_idx == target_ligand_chain),
                        .resolved = true,
                        .center = coord,
                    });
                    total_atoms += 1;
                }
            },
        }
        chain_ranges[c_idx] = .{ c_start, tokens.items.len };
    }

    const T_full = tokens.items.len;
    const keep_mask = try allocator.alloc(bool, T_full);
    errdefer allocator.free(keep_mask);

    if (T_full <= cfg.max_tokens and total_atoms <= cfg.max_atoms and total_non_ligand <= cfg.max_tokens_protein) {
        @memset(keep_mask, true);
        return .{
            .allocator = allocator,
            .keep_mask = keep_mask,
            .was_cropped = false,
            .n_full_tokens = T_full,
            .n_kept_tokens = T_full,
            .n_kept_protein = total_non_ligand,
            .n_kept_atoms = total_atoms,
        };
    }

    // Collect target ligand center coordinates
    var lig_centers: std.ArrayList([3]f32) = .empty;
    defer lig_centers.deinit(allocator);
    for (tokens.items) |tk| {
        if (tk.is_target_ligand) try lig_centers.append(allocator, tk.center);
    }
    if (lig_centers.items.len == 0) return error.EmptyLigand;

    // Minimum Euclidean distance from each token center to any target ligand atom
    const IdxDist = struct {
        idx: usize,
        dist: f32,
    };
    const sorted = try allocator.alloc(IdxDist, T_full);
    defer allocator.free(sorted);
    for (tokens.items, 0..) |tk, ti| {
        if (!tk.resolved) {
            sorted[ti] = .{ .idx = ti, .dist = std.math.inf(f32) };
            continue;
        }
        var best_d2: f32 = std.math.inf(f32);
        for (lig_centers.items) |lc| {
            const dx = tk.center[0] - lc[0];
            const dy = tk.center[1] - lc[1];
            const dz = tk.center[2] - lc[2];
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best_d2) best_d2 = d2;
        }
        sorted[ti] = .{ .idx = ti, .dist = @sqrt(best_d2) };
    }

    // Stable ascending sort by distance (matching numpy argsort)
    std.mem.sort(IdxDist, sorted, {}, struct {
        fn lessThan(_: void, a: IdxDist, b: IdxDist) bool {
            if (a.dist != b.dist) return a.dist < b.dist;
            return a.idx < b.idx;
        }
    }.lessThan);

    @memset(keep_mask, false);
    var kept_tokens: usize = 0;
    var kept_atoms: usize = 0;
    var kept_non_ligand: usize = 0;

    for (sorted) |item| {
        const tk = tokens.items[item.idx];
        const c_range = chain_ranges[tk.asym_id];
        const c_start = c_range[0];
        const c_end = c_range[1];
        const chain_len = c_end - c_start;

        var win_min_r: i32 = std.math.minInt(i32);
        var win_max_r: i32 = std.math.maxInt(i32);
        if (chain_len > cfg.neighborhood_size) {
            win_min_r = tk.res_idx;
            win_max_r = tk.res_idx;
            while (true) {
                var win_count: usize = 0;
                for (c_start..c_end) |ti| {
                    const r = tokens.items[ti].res_idx;
                    if (r >= win_min_r and r <= win_max_r) win_count += 1;
                }
                if (win_count >= cfg.neighborhood_size or win_count >= chain_len) break;
                win_min_r -= 1;
                win_max_r += 1;
            }
        }

        // Count newly added tokens, atoms, and non-ligand (protein/NA) tokens
        var new_tokens: usize = 0;
        var new_atoms: usize = 0;
        var new_non_ligand: usize = 0;
        for (c_start..c_end) |ti| {
            const r = tokens.items[ti].res_idx;
            if (r < win_min_r or r > win_max_r) continue;
            if (keep_mask[ti]) continue;
            new_tokens += 1;
            new_atoms += tokens.items[ti].atom_num;
            if (!tokens.items[ti].is_nonpolymer) new_non_ligand += 1;
        }

        if (kept_tokens + new_tokens > cfg.max_tokens or
            kept_atoms + new_atoms > cfg.max_atoms or
            kept_non_ligand + new_non_ligand > cfg.max_tokens_protein)
        {
            break;
        }

        for (c_start..c_end) |ti| {
            const r = tokens.items[ti].res_idx;
            if (r < win_min_r or r > win_max_r) continue;
            if (keep_mask[ti]) continue;
            keep_mask[ti] = true;
        }
        kept_tokens += new_tokens;
        kept_atoms += new_atoms;
        kept_non_ligand += new_non_ligand;
    }

    return .{
        .allocator = allocator,
        .keep_mask = keep_mask,
        .was_cropped = (kept_tokens < T_full),
        .n_full_tokens = T_full,
        .n_kept_tokens = kept_tokens,
        .n_kept_protein = kept_non_ligand,
        .n_kept_atoms = kept_atoms,
    };
}

/// Map 3D coordinates from any model's `(src_atoms, src_coords)` into the atom order
/// of `target_inp` (full or cropped `Boltz2Input`).
pub fn mapCoordsToBoltz2(
    allocator: Allocator,
    target_inp: *const boltz2.Boltz2Input,
    src_atoms: []const boltz2.AtomRecord,
    src_coords: []const f32,
) ![]f32 {
    const N = target_inp.n_atoms_real;
    const out = try allocator.alloc(f32, @as(usize, N) * 3);
    errdefer allocator.free(out);
    @memset(out, 0.0);

    // Fast path: exact 1-to-1 match (same model, uncropped)
    if (src_atoms.len == N) {
        var exact = true;
        for (target_inp.atoms, src_atoms) |ta, sa| {
            if (ta.chain_id != sa.chain_id or ta.resseq != sa.resseq or ta.is_het != sa.is_het or !std.mem.eql(u8, ta.atomName(), sa.atomName())) {
                exact = false;
                break;
            }
        }
        if (exact) {
            @memcpy(out, src_coords[0 .. @as(usize, N) * 3]);
            return out;
        }
    }

    var atom_map = try buildAtomLookup(allocator, src_atoms);
    defer atom_map.deinit();

    // Per-chain het-atom fallback indices (in case ligand atom names differ across models)
    var het_by_chain = std.AutoHashMap(u8, std.ArrayList(u32)).init(allocator);
    defer {
        var it = het_by_chain.valueIterator();
        while (it.next()) |list| list.deinit(allocator);
        het_by_chain.deinit();
    }
    for (src_atoms, 0..) |rec, idx| {
        if (!rec.is_het) continue;
        const gop = try het_by_chain.getOrPut(rec.chain_id);
        if (!gop.found_existing) gop.value_ptr.* = .empty;
        try gop.value_ptr.append(allocator, @intCast(idx));
    }

    var het_cursor = std.AutoHashMap(u8, usize).init(allocator);
    defer het_cursor.deinit();

    var missing: usize = 0;
    for (target_inp.atoms, 0..) |ta, dst_i| {
        const key = makeAtomKey(ta);
        var src_idx_opt = atom_map.get(key);
        if (src_idx_opt == null and ta.is_het) {
            if (het_by_chain.get(ta.chain_id)) |list| {
                const cur_gop = try het_cursor.getOrPut(ta.chain_id);
                if (!cur_gop.found_existing) cur_gop.value_ptr.* = 0;
                const pos = cur_gop.value_ptr.*;
                cur_gop.value_ptr.* = pos + 1;
                if (pos < list.items.len) src_idx_opt = list.items[pos];
            }
        }
        if (src_idx_opt) |si| {
            out[dst_i * 3 + 0] = src_coords[@as(usize, si) * 3 + 0];
            out[dst_i * 3 + 1] = src_coords[@as(usize, si) * 3 + 1];
            out[dst_i * 3 + 2] = src_coords[@as(usize, si) * 3 + 2];
        } else {
            missing += 1;
        }
    }
    if (missing > 0) {
        std.debug.print("[affinity] warning: {d}/{d} atoms missing in source pose (zero-filled)\n", .{ missing, N });
    }
    return out;
}

// ============================================================================
// Boltz-2 Affinity Module (`affinity_module1` + `affinity_module2`)
// ============================================================================

const HeadOutput = struct {
    pred_value: f32,
    logits_binary: f32,
    prob_binary: f32,
};

pub const AffinityModule = struct {
    allocator: Allocator,
    boundaries: []f32, // [63]
    dist_embed: metal.Buffer, // [64, 128]
    s_to_z_prod_in1: gpu.Linear, // [128, 384] no bias
    s_to_z_prod_in2: gpu.Linear, // [128, 384] no bias
    z_norm: pf.LayerNorm, // [128] w+b
    z_linear: gpu.Linear, // [128, 128] no bias
    pw_init_norm: pf.LayerNorm, // [256] w+b
    pw_init_lin: gpu.Linear, // [128, 256] no bias
    pw_transitions: [2]pf.Transition, // dim=128, hidden=256
    layers: []pf.PairformerNoSeqLayer, // 8 (module1) or 4 (module2)

    // CPU FP32 weights for AffinityHeadsTransformer (tiny, <0.1 ms)
    out_mlp_0_w: []f32, // [128 * 128]
    out_mlp_0_b: []f32, // [128]
    out_mlp_2_w: []f32, // [384 * 128]
    out_mlp_2_b: []f32, // [384]
    val_0_w: []f32, // [384 * 384]
    val_0_b: []f32, // [384]
    val_2_w: []f32, // [384 * 384]
    val_2_b: []f32, // [384]
    val_4_w: []f32, // [384]
    val_4_b: f32,
    score_0_w: []f32, // [384 * 384]
    score_0_b: []f32, // [384]
    score_2_w: []f32, // [384 * 384]
    score_2_b: []f32, // [384]
    score_4_w: []f32, // [384]
    score_4_b: f32,
    bin_w: f32,
    bin_b: f32,

    fn loadF32Alloc(allocator: Allocator, store: *const st.Store, name: []const u8, len: usize) ![]f32 {
        const buf = try allocator.alloc(f32, len);
        errdefer allocator.free(buf);
        try store.copyAsF32(name, buf);
        return buf;
    }

    pub fn load(
        allocator: Allocator,
        eng: *gpu.Engine,
        store: *const st.Store,
        prefix: []const u8,
        num_layers: usize,
        prefer_bf16: bool,
    ) !AffinityModule {
        var b: [256]u8 = undefined;

        const boundaries = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.boundaries", .{prefix}), 63);
        errdefer allocator.free(boundaries);
        const dist_embed = try eng.loadF32(store, try std.fmt.bufPrint(&b, "{s}.dist_bin_pairwise_embed.weight", .{prefix}));
        errdefer dist_embed.deinit();

        const s2z1 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.s_to_z_prod_in1", .{prefix}), false, prefer_bf16);
        errdefer s2z1.deinit();
        const s2z2 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.s_to_z_prod_in2", .{prefix}), false, prefer_bf16);
        errdefer s2z2.deinit();

        const z_norm = try pf.LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.z_norm", .{prefix}), true, true);
        errdefer z_norm.deinit();
        const z_linear = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.z_linear", .{prefix}), false, prefer_bf16);
        errdefer z_linear.deinit();

        const pw_init_norm = try pf.LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.pairwise_conditioner.dim_pairwise_init_proj.0", .{prefix}), true, true);
        errdefer pw_init_norm.deinit();
        const pw_init_lin = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.pairwise_conditioner.dim_pairwise_init_proj.1", .{prefix}), false, prefer_bf16);
        errdefer pw_init_lin.deinit();

        var pw_transitions: [2]pf.Transition = undefined;
        var pw_loaded: usize = 0;
        errdefer for (0..pw_loaded) |i| pw_transitions[i].deinit();
        for (0..2) |i| {
            pw_transitions[i] = try pf.Transition.load(eng, store, try std.fmt.bufPrint(&b, "{s}.pairwise_conditioner.transitions.{d}", .{ prefix, i }), prefer_bf16);
            pw_loaded += 1;
        }

        const layers = try allocator.alloc(pf.PairformerNoSeqLayer, num_layers);
        var layers_loaded: usize = 0;
        errdefer {
            for (0..layers_loaded) |i| layers[i].deinit();
            allocator.free(layers);
        }
        for (0..num_layers) |i| {
            layers[i] = try pf.PairformerNoSeqLayer.load(eng, store, try std.fmt.bufPrint(&b, "{s}.pairformer_stack.layers.{d}", .{ prefix, i }), prefer_bf16);
            layers_loaded += 1;
        }

        const out_mlp_0_w = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.affinity_heads.affinity_out_mlp.0.weight", .{prefix}), 128 * 128);
        errdefer allocator.free(out_mlp_0_w);
        const out_mlp_0_b = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.affinity_heads.affinity_out_mlp.0.bias", .{prefix}), 128);
        errdefer allocator.free(out_mlp_0_b);
        const out_mlp_2_w = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.affinity_heads.affinity_out_mlp.2.weight", .{prefix}), 384 * 128);
        errdefer allocator.free(out_mlp_2_w);
        const out_mlp_2_b = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.affinity_heads.affinity_out_mlp.2.bias", .{prefix}), 384);
        errdefer allocator.free(out_mlp_2_b);

        const val_0_w = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.affinity_heads.to_affinity_pred_value.0.weight", .{prefix}), 384 * 384);
        errdefer allocator.free(val_0_w);
        const val_0_b = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.affinity_heads.to_affinity_pred_value.0.bias", .{prefix}), 384);
        errdefer allocator.free(val_0_b);
        const val_2_w = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.affinity_heads.to_affinity_pred_value.2.weight", .{prefix}), 384 * 384);
        errdefer allocator.free(val_2_w);
        const val_2_b = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.affinity_heads.to_affinity_pred_value.2.bias", .{prefix}), 384);
        errdefer allocator.free(val_2_b);
        const val_4_w = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.affinity_heads.to_affinity_pred_value.4.weight", .{prefix}), 384);
        errdefer allocator.free(val_4_w);
        var scalar_tmp: [1]f32 = undefined;
        try store.copyAsF32(try std.fmt.bufPrint(&b, "{s}.affinity_heads.to_affinity_pred_value.4.bias", .{prefix}), &scalar_tmp);
        const val_4_b = scalar_tmp[0];

        const score_0_w = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.affinity_heads.to_affinity_pred_score.0.weight", .{prefix}), 384 * 384);
        errdefer allocator.free(score_0_w);
        const score_0_b = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.affinity_heads.to_affinity_pred_score.0.bias", .{prefix}), 384);
        errdefer allocator.free(score_0_b);
        const score_2_w = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.affinity_heads.to_affinity_pred_score.2.weight", .{prefix}), 384 * 384);
        errdefer allocator.free(score_2_w);
        const score_2_b = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.affinity_heads.to_affinity_pred_score.2.bias", .{prefix}), 384);
        errdefer allocator.free(score_2_b);
        const score_4_w = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.affinity_heads.to_affinity_pred_score.4.weight", .{prefix}), 384);
        errdefer allocator.free(score_4_w);
        try store.copyAsF32(try std.fmt.bufPrint(&b, "{s}.affinity_heads.to_affinity_pred_score.4.bias", .{prefix}), &scalar_tmp);
        const score_4_b = scalar_tmp[0];

        try store.copyAsF32(try std.fmt.bufPrint(&b, "{s}.affinity_heads.to_affinity_logits_binary.weight", .{prefix}), &scalar_tmp);
        const bin_w = scalar_tmp[0];
        try store.copyAsF32(try std.fmt.bufPrint(&b, "{s}.affinity_heads.to_affinity_logits_binary.bias", .{prefix}), &scalar_tmp);
        const bin_b = scalar_tmp[0];

        return .{
            .allocator = allocator,
            .boundaries = boundaries,
            .dist_embed = dist_embed,
            .s_to_z_prod_in1 = s2z1,
            .s_to_z_prod_in2 = s2z2,
            .z_norm = z_norm,
            .z_linear = z_linear,
            .pw_init_norm = pw_init_norm,
            .pw_init_lin = pw_init_lin,
            .pw_transitions = pw_transitions,
            .layers = layers,
            .out_mlp_0_w = out_mlp_0_w,
            .out_mlp_0_b = out_mlp_0_b,
            .out_mlp_2_w = out_mlp_2_w,
            .out_mlp_2_b = out_mlp_2_b,
            .val_0_w = val_0_w,
            .val_0_b = val_0_b,
            .val_2_w = val_2_w,
            .val_2_b = val_2_b,
            .val_4_w = val_4_w,
            .val_4_b = val_4_b,
            .score_0_w = score_0_w,
            .score_0_b = score_0_b,
            .score_2_w = score_2_w,
            .score_2_b = score_2_b,
            .score_4_w = score_4_w,
            .score_4_b = score_4_b,
            .bin_w = bin_w,
            .bin_b = bin_b,
        };
    }

    pub fn deinit(self: *AffinityModule) void {
        self.allocator.free(self.boundaries);
        self.dist_embed.deinit();
        self.s_to_z_prod_in1.deinit();
        self.s_to_z_prod_in2.deinit();
        self.z_norm.deinit();
        self.z_linear.deinit();
        self.pw_init_norm.deinit();
        self.pw_init_lin.deinit();
        for (self.pw_transitions) |t| t.deinit();
        for (self.layers) |l| l.deinit();
        self.allocator.free(self.layers);
        self.allocator.free(self.out_mlp_0_w);
        self.allocator.free(self.out_mlp_0_b);
        self.allocator.free(self.out_mlp_2_w);
        self.allocator.free(self.out_mlp_2_b);
        self.allocator.free(self.val_0_w);
        self.allocator.free(self.val_0_b);
        self.allocator.free(self.val_2_w);
        self.allocator.free(self.val_2_b);
        self.allocator.free(self.val_4_w);
        self.allocator.free(self.score_0_w);
        self.allocator.free(self.score_0_b);
        self.allocator.free(self.score_2_w);
        self.allocator.free(self.score_2_b);
        self.allocator.free(self.score_4_w);
    }

    fn cpuLinearRelu(x: []const f32, w: []const f32, b: []const f32, out: []f32, apply_relu: bool) void {
        const in_d = x.len;
        const out_d = out.len;
        for (0..out_d) |o| {
            var acc: f32 = b[o];
            const row = w[o * in_d .. (o + 1) * in_d];
            for (0..in_d) |i| acc += row[i] * x[i];
            out[o] = if (apply_relu and acc < 0.0) 0.0 else acc;
        }
    }

    pub fn forward(
        self: *const AffinityModule,
        eng: *gpu.Engine,
        T: u32,
        s_inputs_aff: metal.Buffer,
        z_masked: metal.Buffer,
        rep_coords_opt: ?[]const [3]f32,
        cross_pair_mask_buf: metal.Buffer,
        sc: *const pf.Scratch,
        z_out_capture: ?[]f32,
    ) !HeadOutput {
        const TT: u32 = T * T;
        const C: u32 = token_z;

        // Precompute pairwise distance bins from representative atom coordinates.
        // When `rep_coords_opt == null` (Boltz-GenFree `zero_distogram_features` mode),
        // `dist_emb` stays identically zero and no 3D structure generation is needed.
        var dist_bins_opt: ?metal.Buffer = null;
        defer if (dist_bins_opt) |b| b.deinit();
        if (rep_coords_opt) |rep_coords| {
            const dist_bins_buf = try eng.allocU32(TT);
            const db = dist_bins_buf.slice(u32);
            for (0..T) |i| {
                const ci = rep_coords[i];
                for (0..T) |j| {
                    const cj = rep_coords[j];
                    const dx = ci[0] - cj[0];
                    const dy = ci[1] - cj[1];
                    const dz = ci[2] - cj[2];
                    const d = @sqrt(dx * dx + dy * dy + dz * dz);
                    var bin: u32 = 0;
                    for (self.boundaries) |bnd| {
                        if (d > bnd) bin += 1;
                    }
                    db[i * T + j] = bin;
                }
            }
            dist_bins_opt = dist_bins_buf;
        }

        const z = try eng.allocF32(@as(usize, TT) * C);
        defer z.deinit();
        const z1 = try eng.allocF32(@as(usize, T) * C);
        defer z1.deinit();
        const z2 = try eng.allocF32(@as(usize, T) * C);
        defer z2.deinit();
        const pw_cat = try eng.allocF32(@as(usize, TT) * 2 * C);
        defer pw_cat.deinit();
        const pw_norm = try eng.allocF32(@as(usize, TT) * 2 * C);
        defer pw_norm.deinit();
        const pw_z = try eng.allocF32(@as(usize, TT) * C);
        defer pw_z.deinit();
        const dist_emb = try eng.allocF32(@as(usize, TT) * C);
        defer dist_emb.deinit();
        @memset(dist_emb.slice(f32), 0.0);

        {
            const pool = metal.AutoreleasePool.push();
            defer pool.pop();

            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);

            // 1. z = z_linear(z_norm(z_masked)) + s_to_z_prod_in1(s)[i] + s_to_z_prod_in2(s)[j]
            self.z_norm.forward(eng, &enc, z_masked, sc.z_norm, TT, C);
            eng.linear(&enc, sc.z_norm, self.z_linear, z, TT);
            eng.linear(&enc, s_inputs_aff, self.s_to_z_prod_in1, z1, T);
            eng.linear(&enc, s_inputs_aff, self.s_to_z_prod_in2, z2, T);
            eng.pairOuterAddPair(&enc, z, z1, z2, T, C);

            // 2. z = z + PairwiseConditioning(z_trunk=z, token_rel_pos_feats=distogram or zeros)
            if (dist_bins_opt) |dist_bins_buf| {
                eng.pairAddEmbed(&enc, dist_emb, self.dist_embed, dist_bins_buf, T, C);
            }
            eng.copyCols(&enc, z, pw_cat, TT, C, C, 0, 2 * C, 0);
            eng.copyCols(&enc, dist_emb, pw_cat, TT, C, C, 0, 2 * C, C);
            self.pw_init_norm.forward(eng, &enc, pw_cat, pw_norm, TT, 2 * C);
            eng.linear(&enc, pw_norm, self.pw_init_lin, pw_z, TT);
            for (self.pw_transitions) |t| {
                t.forwardAdd(eng, &enc, pw_z, TT, sc.z_norm, sc.z_trans_h1, sc.z_trans_h2);
            }
            eng.addScaled(&enc, z, pw_z, TT * C, 1.0);

            // 3. PairformerNoSeqModule stack with cross_pair_mask
            for (self.layers) |layer| {
                layer.forwardMasked(eng, &enc, z, T, cross_pair_mask_buf, sc);
            }

            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        const z_host = z.slice(f32);
        if (z_out_capture) |cap| {
            @memcpy(cap[0 .. @as(usize, TT) * C], z_host[0 .. @as(usize, TT) * C]);
        }

        // 4. AffinityHeadsTransformer: masked mean (with diagonal zeroed) + MLP heads
        const mask_host = cross_pair_mask_buf.slice(f32);
        var g_in: [128]f32 = @splat(0.0);
        var denom: f32 = 0.0;
        for (0..T) |i| {
            for (0..T) |j| {
                if (i == j) continue;
                const m = mask_host[i * T + j];
                if (m == 0.0) continue;
                denom += m;
                const base = (i * T + j) * 128;
                for (0..128) |c| g_in[c] += z_host[base + c] * m;
            }
        }
        const inv_denom: f32 = 1.0 / (denom + 1e-7);
        for (0..128) |c| g_in[c] *= inv_denom;

        var h128: [128]f32 = undefined;
        var g384: [384]f32 = undefined;
        cpuLinearRelu(&g_in, self.out_mlp_0_w, self.out_mlp_0_b, &h128, true);
        cpuLinearRelu(&h128, self.out_mlp_2_w, self.out_mlp_2_b, &g384, true);

        var vh1: [384]f32 = undefined;
        var vh2: [384]f32 = undefined;
        cpuLinearRelu(&g384, self.val_0_w, self.val_0_b, &vh1, true);
        cpuLinearRelu(&vh1, self.val_2_w, self.val_2_b, &vh2, true);
        var pred_value: f32 = self.val_4_b;
        for (0..384) |i| pred_value += self.val_4_w[i] * vh2[i];

        var sh1: [384]f32 = undefined;
        var sh2: [384]f32 = undefined;
        cpuLinearRelu(&g384, self.score_0_w, self.score_0_b, &sh1, true);
        cpuLinearRelu(&sh1, self.score_2_w, self.score_2_b, &sh2, true);
        var pred_score: f32 = self.score_4_b;
        for (0..384) |i| pred_score += self.score_4_w[i] * sh2[i];

        const logits_binary: f32 = self.bin_w * pred_score + self.bin_b;
        const prob_binary: f32 = 1.0 / (1.0 + @exp(-logits_binary));

        return .{
            .pred_value = pred_value,
            .logits_binary = logits_binary,
            .prob_binary = prob_binary,
        };
    }
};

pub const AffinityResult = struct {
    pred_value: f32, // log10(IC50 in uM)
    prob_binary: f32, // P(binder) in [0, 1]
    pred_value1: f32,
    prob_binary1: f32,
    pred_value2: f32,
    prob_binary2: f32,
    ic50_uM: f32, // 10^pred_value
    delta_g_kcal_mol: f32, // (6 - pred_value) * (-1.364)
    mw: f32,
    mw_correction_applied: bool,
    n_tokens: u32,
    n_protein_tokens: u32,
    was_cropped: bool,
};

pub const AffinityModel = struct {
    allocator: Allocator,
    mod1: AffinityModule, // 8 PairformerNoSeqLayers
    mod2: AffinityModule, // 4 PairformerNoSeqLayers

    /// Load Boltz-2 affinity ensemble (`affinity_module1` + `affinity_module2`).
    /// Official Boltz-2 runs both affinity modules in FP32 (`prefer_bf16 = false`).
    pub fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefer_bf16: bool) !AffinityModel {
        eng.beginWeightCacheStore(store, prefer_bf16);
        errdefer eng.abortWeightCache();
        var mod1 = try AffinityModule.load(allocator, eng, store, "affinity_module1", 8, prefer_bf16);
        errdefer mod1.deinit();
        const mod2 = try AffinityModule.load(allocator, eng, store, "affinity_module2", 4, prefer_bf16);
        eng.endWeightCache();
        return .{
            .allocator = allocator,
            .mod1 = mod1,
            .mod2 = mod2,
        };
    }

    pub fn deinit(self: *AffinityModel) void {
        self.mod1.deinit();
        self.mod2.deinit();
    }

    pub fn predict(
        self: *const AffinityModel,
        eng: *gpu.Engine,
        inp: *const boltz2.Boltz2Input,
        s_inputs_aff: metal.Buffer,
        z_trunk: metal.Buffer,
        coords: []const f32,
        target_ligand_asym_id: u32,
        mw: f32,
        mw_correction: bool,
        was_cropped: bool,
    ) !AffinityResult {
        return self.predictWithDebug(
            eng,
            inp,
            s_inputs_aff,
            z_trunk,
            coords,
            target_ligand_asym_id,
            mw,
            mw_correction,
            was_cropped,
            null,
            null,
        );
    }

    /// Boltz-GenFree structure-generation-free affinity prediction (`zero_distogram_features`).
    /// Runs both affinity heads directly on trunk `(s_inputs_aff, z_trunk)` with zero distogram
    /// conditioning — bypassing diffusion completely for ultra-fast virtual screening.
    pub fn predictGenFree(
        self: *const AffinityModel,
        eng: *gpu.Engine,
        inp: *const boltz2.Boltz2Input,
        s_inputs_aff: metal.Buffer,
        z_trunk: metal.Buffer,
        target_ligand_asym_id: u32,
        mw: f32,
        mw_correction: bool,
        was_cropped: bool,
    ) !AffinityResult {
        return self.predictWithDebug(
            eng,
            inp,
            s_inputs_aff,
            z_trunk,
            null,
            target_ligand_asym_id,
            mw,
            mw_correction,
            was_cropped,
            null,
            null,
        );
    }

    pub fn predictWithDebug(
        self: *const AffinityModel,
        eng: *gpu.Engine,
        inp: *const boltz2.Boltz2Input,
        s_inputs_aff: metal.Buffer,
        z_trunk: metal.Buffer,
        coords_opt: ?[]const f32,
        target_ligand_asym_id: u32,
        mw: f32,
        mw_correction: bool,
        was_cropped: bool,
        z_mod1_out: ?[]f32,
        z_mod2_out: ?[]f32,
    ) !AffinityResult {
        const T = inp.n_tokens;
        const TT = T * T;

        // Build cross_pair_mask: lig[i]*rec[j] + rec[i]*lig[j] + lig[i]*lig[j]
        // where rec = (mol_type == 0) (protein) and lig = (asym_id == target_ligand_asym_id).
        const cross_mask_buf = try eng.allocF32(TT);
        defer cross_mask_buf.deinit();
        const cm = cross_mask_buf.slice(f32);

        var n_prot: u32 = 0;
        var n_lig: u32 = 0;
        for (0..T) |i| {
            const is_rec = (inp.mol_type[i] == @backingInt(boltz2.ChainKind.protein));
            const is_lig = (inp.asym_id[i] == target_ligand_asym_id and inp.mol_type[i] == @backingInt(boltz2.ChainKind.nonpolymer));
            if (is_rec) n_prot += 1;
            if (is_lig) n_lig += 1;
            for (0..T) |j| {
                const j_rec = (inp.mol_type[j] == @backingInt(boltz2.ChainKind.protein));
                const j_lig = (inp.asym_id[j] == target_ligand_asym_id and inp.mol_type[j] == @backingInt(boltz2.ChainKind.nonpolymer));
                const active = (is_lig and j_rec) or (is_rec and j_lig) or (is_lig and j_lig);
                cm[i * T + j] = if (active) 1.0 else 0.0;
            }
        }
        if (n_lig == 0) return error.NoTargetLigand;

        // z_affinity = z_trunk * cross_pair_mask[:, :, None]
        const z_masked = try eng.allocF32(@as(usize, TT) * token_z);
        defer z_masked.deinit();
        {
            const src = z_trunk.slice(f32);
            const dst = z_masked.slice(f32);
            for (0..TT) |idx| {
                const m = cm[idx];
                const base = idx * token_z;
                if (m == 0.0) {
                    @memset(dst[base .. base + token_z], 0.0);
                } else {
                    @memcpy(dst[base .. base + token_z], src[base .. base + token_z]);
                }
            }
        }

        // Gather representative atom coordinates [T, 3] (null in Boltz-GenFree zero-distogram mode)
        var rep_coords_buf: ?[][3]f32 = null;
        defer if (rep_coords_buf) |buf| self.allocator.free(buf);
        if (coords_opt) |coords| {
            const rc = try self.allocator.alloc([3]f32, T);
            for (0..T) |ti| {
                const a = inp.token_to_rep_atom[ti];
                rc[ti] = .{
                    coords[@as(usize, a) * 3 + 0],
                    coords[@as(usize, a) * 3 + 1],
                    coords[@as(usize, a) * 3 + 2],
                };
            }
            rep_coords_buf = rc;
        }
        const rep_coords_opt: ?[]const [3]f32 = if (rep_coords_buf) |rc| rc else null;

        var sc = try pf.Scratch.init(eng, T, token_s, token_z, 16, 4, 32);
        defer sc.deinit();

        const out1 = try self.mod1.forward(eng, T, s_inputs_aff, z_masked, rep_coords_opt, cross_mask_buf, &sc, z_mod1_out);
        const out2 = try self.mod2.forward(eng, T, s_inputs_aff, z_masked, rep_coords_opt, cross_mask_buf, &sc, z_mod2_out);

        var ens_val: f32 = 0.5 * (out1.pred_value + out2.pred_value);
        const ens_prob: f32 = 0.5 * (out1.prob_binary + out2.prob_binary);

        const apply_mw = (mw_correction and mw > 0.0);
        if (apply_mw) {
            const model_coef: f64 = 1.03525938;
            const mw_coef: f64 = -0.59992683;
            const bias: f64 = 2.83288489;
            const mw_pow: f64 = std.math.pow(f64, @as(f64, mw), 0.3);
            ens_val = @floatCast(model_coef * @as(f64, ens_val) + mw_coef * mw_pow + bias);
        }

        const ic50_uM: f32 = @floatCast(std.math.pow(f64, 10.0, @as(f64, ens_val)));
        const delta_g: f32 = (6.0 - ens_val) * (-1.364);

        return .{
            .pred_value = ens_val,
            .prob_binary = ens_prob,
            .pred_value1 = out1.pred_value,
            .prob_binary1 = out1.prob_binary,
            .pred_value2 = out2.pred_value,
            .prob_binary2 = out2.prob_binary,
            .ic50_uM = ic50_uM,
            .delta_g_kcal_mol = delta_g,
            .mw = mw,
            .mw_correction_applied = apply_mw,
            .n_tokens = T,
            .n_protein_tokens = n_prot,
            .was_cropped = was_cropped,
        };
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

test "cropPocket respects max_tokens_protein=200 and preserves target ligand" {
    const allocator = std.testing.allocator;

    // 350-residue alanine chain positioned along X axis (residues 150..200 near ligand at x=0)
    const seq: [350]u8 = @splat('A');
    var lig = try lig_mod.fromSmiles(allocator, "CC(=O)Oc1ccccc1C(=O)O", "AIN", 42);
    defer lig.deinit();

    const chains = [_]boltz2.ChainInput{
        .{ .protein = &seq },
        .{ .ligand = &lig },
    };

    // Build synthetic AtomRecord + coords: protein CA at x = (r - 175) * 3.8, ligand near x = 0
    const n_atoms = 350 * 5 + lig.atoms.len; // ALA has 5 heavy atoms
    const atoms = try allocator.alloc(boltz2.AtomRecord, n_atoms);
    defer allocator.free(atoms);
    const coords = try allocator.alloc(f32, n_atoms * 3);
    defer allocator.free(coords);

    var ai: usize = 0;
    const ala_names = [_][]const u8{ "N", "CA", "C", "O", "CB" };
    for (0..350) |r| {
        const x: f32 = (@as(f32, @floatFromInt(r)) - 175.0) * 3.8;
        for (ala_names) |aname| {
            var an: [4]u8 = .{ ' ', ' ', ' ', ' ' };
            @memcpy(an[0..aname.len], aname);
            atoms[ai] = .{
                .is_het = false,
                .element = 6,
                .atom_name = an,
                .atom_name_len = @intCast(aname.len),
                .comp_id = .{ 'A', 'L', 'A', ' ', ' ', ' ', ' ', ' ' },
                .comp_id_len = 3,
                .chain_id = 'A',
                .entity_id = 1,
                .resseq = @intCast(r + 1),
            };
            coords[ai * 3 + 0] = x;
            coords[ai * 3 + 1] = 0.0;
            coords[ai * 3 + 2] = 0.0;
            ai += 1;
        }
    }
    for (lig.atoms) |lat| {
        const aname = lat.nameSlice();
        var an: [4]u8 = .{ ' ', ' ', ' ', ' ' };
        @memcpy(an[0..aname.len], aname);
        atoms[ai] = .{
            .is_het = true,
            .element = lat.element,
            .atom_name = an,
            .atom_name_len = @intCast(aname.len),
            .comp_id = .{ 'A', 'I', 'N', ' ', ' ', ' ', ' ', ' ' },
            .comp_id_len = 3,
            .chain_id = 'B',
            .entity_id = 2,
            .resseq = 1,
        };
        coords[ai * 3 + 0] = lat.pos[0];
        coords[ai * 3 + 1] = lat.pos[1];
        coords[ai * 3 + 2] = lat.pos[2];
        ai += 1;
    }

    var res = try cropPocket(allocator, &chains, atoms, coords, 1, .{});
    defer res.deinit();

    try std.testing.expect(res.was_cropped);
    try std.testing.expect(res.n_kept_protein <= 200);
    try std.testing.expect(res.n_kept_protein >= 190); // should pack close to 200
    try std.testing.expect(res.n_kept_tokens <= 256);
    try std.testing.expect(res.n_kept_atoms <= 2048);

    // Every target ligand token must be kept
    for (350..res.n_full_tokens) |ti| {
        try std.testing.expect(res.keep_mask[ti]);
    }
    // Pocket center residue 175 must be kept; far termini (0, 349) must be cropped out
    try std.testing.expect(res.keep_mask[175]);
    try std.testing.expect(!res.keep_mask[0]);
    try std.testing.expect(!res.keep_mask[349]);
}

test "triAttnMasked matches exact CPU FP32 reference for starting and ending modes" {
    var eng = try gpu.Engine.init();
    defer eng.deinit();

    const T: u32 = 17;
    const H: u32 = 4;
    const D: u32 = 32;
    const HD: u32 = H * D;
    const TT: u32 = T * T;

    const q_buf = try eng.allocF32(@as(usize, TT) * HD);
    defer q_buf.deinit();
    const k_buf = try eng.allocF32(@as(usize, TT) * HD);
    defer k_buf.deinit();
    const v_buf = try eng.allocF32(@as(usize, TT) * HD);
    defer v_buf.deinit();
    const g_buf = try eng.allocF32(@as(usize, TT) * HD);
    defer g_buf.deinit();
    const b_buf = try eng.allocF32(@as(usize, TT) * H);
    defer b_buf.deinit();
    const mask_buf = try eng.allocF32(TT);
    defer mask_buf.deinit();
    const out_buf = try eng.allocF32(@as(usize, TT) * HD);
    defer out_buf.deinit();

    var prng = std.Random.DefaultPrng.init(0xA11F_C0DE);
    const rng = prng.random();
    for (q_buf.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 2.0;
    for (k_buf.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 2.0;
    for (v_buf.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 2.0;
    for (g_buf.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 2.0;
    for (b_buf.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 1.0;

    // Cross-pair mask: tokens 0..11 = protein, tokens 12..16 = ligand
    const pm = mask_buf.slice(f32);
    for (0..T) |i| {
        const i_lig = i >= 12;
        for (0..T) |j| {
            const j_lig = j >= 12;
            pm[i * T + j] = if (i_lig or j_lig) 1.0 else 0.0;
        }
    }

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    for ([_]bool{ true, false }) |starting| {
        const cb = try eng.dev.commandBuffer(&eng.diag);
        const enc = try cb.encoder(&eng.diag);
        eng.triAttnMasked(&enc, q_buf, k_buf, v_buf, g_buf, b_buf, mask_buf, out_buf, T, H, D, starting);
        enc.end();
        cb.commit();
        try cb.wait(&eng.diag);

        const q = q_buf.slice(f32);
        const k = k_buf.slice(f32);
        const v = v_buf.slice(f32);
        const g = g_buf.slice(f32);
        const b = b_buf.slice(f32);
        const pm_s = mask_buf.slice(f32);
        const gpu_out = out_buf.slice(f32);
        var max_err: f32 = 0.0;

        for (0..T) |row_idx| {
            for (0..T) |q_pos| {
                const i = if (starting) row_idx else q_pos;
                const j = if (starting) q_pos else row_idx;
                for (0..H) |h| {
                    var logits: [T]f32 = undefined;
                    var max_l: f32 = -std.math.inf(f32);
                    for (0..T) |kk| {
                        const q_off = (i * T + j) * HD + h * D;
                        const k_off = (if (starting) (i * T + kk) else (kk * T + j)) * HD + h * D;
                        var dot: f32 = 0.0;
                        for (0..D) |d| dot += q[q_off + d] * k[k_off + d];
                        const b_idx = if (starting) (j * T + kk) * H + h else (kk * T + i) * H + h;
                        const m_idx = if (starting) (i * T + kk) else (kk * T + j);
                        const logit = dot * scale + b[b_idx] + (pm_s[m_idx] - 1.0) * 1.0e9;
                        logits[kk] = logit;
                        if (logit > max_l) max_l = logit;
                    }
                    var sum_e: f32 = 0.0;
                    var probs: [T]f32 = undefined;
                    for (0..T) |kk| {
                        const e = @exp(logits[kk] - max_l);
                        probs[kk] = e;
                        sum_e += e;
                    }
                    const out_base = (i * T + j) * HD + h * D;
                    for (0..D) |d| {
                        var acc: f32 = 0.0;
                        for (0..T) |kk| {
                            const v_off = (if (starting) (i * T + kk) else (kk * T + j)) * HD + h * D;
                            acc += (probs[kk] / sum_e) * v[v_off + d];
                        }
                        const gate = 1.0 / (1.0 + @exp(-g[out_base + d]));
                        const ref = acc * gate;
                        const err = @abs(gpu_out[out_base + d] - ref);
                        if (err > max_err) max_err = err;
                    }
                }
            }
        }
        const tol: f32 = if (eng.dev.isCuda()) 4e-3 else 1e-4;
        try std.testing.expect(max_err < tol);
    }
}
