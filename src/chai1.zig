//! Chai-1 (`models_v2` + ESM2-3B) all-atom biomolecular structure prediction engine
//! in pure Zig + Apple Metal.
//!
//! Architecture:
//! - ESM2-3B (`src/esm2.zig`): 36-layer PLM (`C=2560, H=40, D=64`) per protein chain (zeros for DNA/RNA/ligand).
//! - FeatureEmbedding (`fe.input_projs.*` + `bond.weight`):
//!   - `ATOM` (395 -> 128 trunk + 128 struct, with `AtomRefPos / 10.0`)
//!   - `ATOM_PAIR` (14 -> 16 trunk + 16 struct, 12-bin sq-dist + `1/(1+sq)` + valid)
//!   - `TOKEN` (2638 -> 384, including ESM2-3B, 33-class ResidueType/MSAProfile)
//!   - `TOKEN_PAIR` (163 -> 256 trunk + 256 struct) + `bond.weight` (512)
//!   - `MSA` (42 -> 64)
//! - TokenEmbedder: 3-block parallel `AtomTransformer` (`W_q=32, W_k=128`, same-ref-space mask)
//!   -> mean-pool -> `s_init [T, 384]`, `s_struct_init [T, 384]`, `z_init [T, T, 256]`.
//! - Trunk (recycled `N` passes, initialized from `s_init, z_init`):
//!   - `MSAModule` (4 blocks, `c_m=64, c_z=256`, outer residual `z = z_before + z_after`;
//!     each block: 8-head 8x8 OPM -> parallel `msa_tr + pwa` -> parallel `tri_mul + pair_tr` -> `tri_attn`)
//!   - `PairformerStack` (48 parallel blocks, `c_s=384, c_z=256`, fused `TriMul`, untransposed `o2` `TriAttn`, `APB` with `sigmoid(g+1)`)
//! - DiffusionModule (`sigma_data=16.0`, 16-block `DiffusionTransformer`, 2nd-order Heun EDM sampler):
//!   - `DiffusionConditioning` (invariant `pair_z`, `s_base`, `cond_enc`, `cond_dec`, `ap_enc` precomputed once)
//!   - `AtomAttentionEncoder` -> 16-block `DiffusionTransformer` (`c_a=768, H=16, D=48`) -> `AtomAttentionDecoder`
//! - ConfidenceHead (4 parallel Pairformer blocks -> per-atom pLDDT via ATOM37 index, PAE, pTM, ipTM).

const std = @import("std");
const Allocator = std.mem.Allocator;
const metal = @import("metal.zig");
const st = @import("safetensors.zig");
const gpu = @import("gpu.zig");
const esm2 = @import("esm2.zig");
const aa = @import("aa_templates.zig");
const nuc = @import("nucleic_templates.zig");
const ligand = @import("ligand.zig");
const boltz2 = @import("boltz2.zig");
const inpaint_mod = @import("inpaint.zig");
const ipsae_mod = @import("ipsae.zig");
const msa_mod = @import("msa.zig");

pub const c_s: u32 = 384;
pub const c_z: u32 = 256;
pub const c_m: u32 = 64;
pub const c_a: u32 = 768;
pub const c_atom: u32 = 128;
pub const c_atompair: u32 = 16;
pub const c_noise: u32 = 256;
pub const n_msa_blocks: usize = 4;
pub const n_trunk_blocks: usize = 48;
pub const n_diff_blocks: usize = 16;
pub const n_atom_blocks: usize = 3;
pub const n_conf_blocks: usize = 4;
pub const h_tri: u32 = 4;
pub const d_tri: u32 = 64;
pub const h_apb_trunk: u32 = 16;
pub const d_apb_trunk: u32 = 24;
pub const h_apb_diff: u32 = 16;
pub const d_apb_diff: u32 = 48;
pub const h_atom: u32 = 4;
pub const d_atom: u32 = 32;
pub const w_q: u32 = 32;
pub const w_k: u32 = 128;
pub const plddt_bins: u32 = 50;
pub const pae_bins: u32 = 64;
pub const max_tokatoms: u32 = 24;
pub const sigma_data: f32 = 16.0;
pub const default_steps: u32 = 200;

const eps_ln: f32 = 1e-5;
const eps_adaln: f32 = 0.1;

const ATOM37 = [37][]const u8{
    "N",   "CA",  "C",   "CB",  "O",   "CG",  "CG1", "CG2", "OG",  "OG1", "SG",
    "CD",  "CD1", "CD2", "ND1", "ND2", "OD1", "OD2", "SD",  "CE",  "CE1", "CE2",
    "CE3", "NE",  "NE1", "NE2", "OE1", "OE2", "CH2", "NH1", "NH2", "OH",  "CZ",
    "CZ2", "CZ3", "NZ",  "OXT",
};

pub fn atomNameToAtom37(name: []const u8) u32 {
    for (ATOM37, 0..) |ref, i| {
        if (std.mem.eql(u8, name, ref)) return @intCast(i);
    }
    return 0;
}

fn readF32Alloc(alloc: Allocator, store: *const st.Store, name: []const u8) ![]f32 {
    const info = store.get(name) orelse {
        std.debug.print("Missing tensor: {s}\n", .{name});
        return error.MissingTensor;
    };
    const out = try alloc.alloc(f32, info.numel());
    errdefer alloc.free(out);
    try store.copyAsF32(name, out);
    return out;
}

fn padName4(name: []const u8) [4]u8 {
    var out: [4]u8 = .{ ' ', ' ', ' ', ' ' };
    const n = @min(name.len, 4);
    for (0..n) |i| out[i] = name[i];
    return out;
}

fn makeAtomRecord(is_het: bool, chain_id: u8, entity_id: u32, resseq: u32, comp_id: []const u8, atom_name: []const u8, element: u8) boltz2.AtomRecord {
    var rec: boltz2.AtomRecord = .{
        .is_het = is_het,
        .element = element,
        .atom_name = .{ ' ', ' ', ' ', ' ' },
        .atom_name_len = @intCast(@min(atom_name.len, 4)),
        .comp_id = .{ ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ' },
        .comp_id_len = @intCast(@min(comp_id.len, 8)),
        .chain_id = chain_id,
        .entity_id = entity_id,
        .resseq = resseq,
    };
    const rn = @min(comp_id.len, 8);
    for (0..rn) |i| rec.comp_id[i] = comp_id[i];
    const an = @min(atom_name.len, 4);
    for (0..an) |i| rec.atom_name[i] = atom_name[i];
    return rec;
}

/// Map 1-letter protein/MSA char to Chai-1 33-class vocabulary index.
pub fn protCharToChaiRestype(c: u8) u32 {
    return switch (std.ascii.toUpper(c)) {
        'A' => 0,
        'R' => 1,
        'N' => 2,
        'D' => 3,
        'C' => 4,
        'Q' => 5,
        'E' => 6,
        'G' => 7,
        'H' => 8,
        'I' => 9,
        'L' => 10,
        'K' => 11,
        'M' => 12,
        'F' => 13,
        'P' => 14,
        'S' => 15,
        'T' => 16,
        'W' => 17,
        'Y' => 18,
        'V' => 19,
        '-', '.' => 31,
        else => 20, // X
    };
}

pub fn rnaCharToChaiRestype(c: u8) u32 {
    return switch (std.ascii.toUpper(c)) {
        'A' => 21,
        'C' => 22,
        'G' => 23,
        'U', 'T' => 24,
        else => 25,
    };
}

pub fn dnaCharToChaiRestype(c: u8) u32 {
    return switch (std.ascii.toUpper(c)) {
        'A' => 26,
        'C' => 27,
        'G' => 28,
        'T', 'U' => 29,
        else => 30,
    };
}

// ---- Weight Structs ----

const LayerNormW = struct {
    w: metal.Buffer,
    b: metal.Buffer,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8) !LayerNormW {
        var buf: [256]u8 = undefined;
        const w = try eng.loadF32(store, try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}));
        errdefer w.deinit();
        const b = try eng.loadF32(store, try std.fmt.bufPrint(&buf, "{s}.bias", .{prefix}));
        errdefer b.deinit();
        return .{ .w = w, .b = b };
    }
    fn deinit(self: *LayerNormW) void {
        self.w.deinit();
        self.b.deinit();
    }
};

const TransitionW = struct {
    ln: LayerNormW,
    lin_ab: gpu.Linear,
    lin_out: gpu.Linear,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !TransitionW {
        var buf: [256]u8 = undefined;
        var ln = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.layer_norm", .{prefix}));
        errdefer ln.deinit();
        var lin_ab = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.linear_no_bias_ab", .{prefix}), false, bf16);
        errdefer lin_ab.deinit();
        var lin_out = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.linear_out", .{prefix}), false, bf16);
        errdefer lin_out.deinit();
        return .{ .ln = ln, .lin_ab = lin_ab, .lin_out = lin_out };
    }
    fn deinit(self: *TransitionW) void {
        self.ln.deinit();
        self.lin_ab.deinit();
        self.lin_out.deinit();
    }
};

const TriMulW = struct {
    ln_in: LayerNormW,
    p_a1: gpu.Linear, // [256, 256]
    p_b1: gpu.Linear,
    p_a2: gpu.Linear,
    p_b2: gpu.Linear,
    g_a1: gpu.Linear,
    g_b1: gpu.Linear,
    g_a2: gpu.Linear,
    g_b2: gpu.Linear,
    g_out: gpu.Linear,
    lin_out: gpu.Linear,

    fn load(alloc: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !TriMulW {
        var buf: [256]u8 = undefined;
        var ln_in = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.layernorm_z_in", .{prefix}));
        errdefer ln_in.deinit();

        const wp = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.merged_linear_p.weight", .{prefix}));
        defer alloc.free(wp);
        const wg = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.merged_linear_g.weight", .{prefix}));
        defer alloc.free(wg);
        const sz: usize = c_z * c_z;

        var p_a1 = try eng.createLinearFromF32(wp[0..sz], c_z, c_z, null, bf16);
        errdefer p_a1.deinit();
        var p_b1 = try eng.createLinearFromF32(wp[sz .. 2 * sz], c_z, c_z, null, bf16);
        errdefer p_b1.deinit();
        var p_a2 = try eng.createLinearFromF32(wp[2 * sz .. 3 * sz], c_z, c_z, null, bf16);
        errdefer p_a2.deinit();
        var p_b2 = try eng.createLinearFromF32(wp[3 * sz .. 4 * sz], c_z, c_z, null, bf16);
        errdefer p_b2.deinit();

        var g_a1 = try eng.createLinearFromF32(wg[0..sz], c_z, c_z, null, bf16);
        errdefer g_a1.deinit();
        var g_b1 = try eng.createLinearFromF32(wg[sz .. 2 * sz], c_z, c_z, null, bf16);
        errdefer g_b1.deinit();
        var g_a2 = try eng.createLinearFromF32(wg[2 * sz .. 3 * sz], c_z, c_z, null, bf16);
        errdefer g_a2.deinit();
        var g_b2 = try eng.createLinearFromF32(wg[3 * sz .. 4 * sz], c_z, c_z, null, bf16);
        errdefer g_b2.deinit();
        var g_out = try eng.createLinearFromF32(wg[4 * sz .. 5 * sz], c_z, c_z, null, bf16);
        errdefer g_out.deinit();

        var lin_out = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.linear_z_out", .{prefix}), false, bf16);
        errdefer lin_out.deinit();

        return .{
            .ln_in = ln_in,
            .p_a1 = p_a1,
            .p_b1 = p_b1,
            .p_a2 = p_a2,
            .p_b2 = p_b2,
            .g_a1 = g_a1,
            .g_b1 = g_b1,
            .g_a2 = g_a2,
            .g_b2 = g_b2,
            .g_out = g_out,
            .lin_out = lin_out,
        };
    }

    fn deinit(self: *TriMulW) void {
        self.ln_in.deinit();
        self.p_a1.deinit();
        self.p_b1.deinit();
        self.p_a2.deinit();
        self.p_b2.deinit();
        self.g_a1.deinit();
        self.g_b1.deinit();
        self.g_a2.deinit();
        self.g_b2.deinit();
        self.g_out.deinit();
        self.lin_out.deinit();
    }
};

/// Fused Chai-1 TriangleAttention (Start + End).
/// Normalized at load time so both Trunk/MSA and ConfidenceHead share the exact same runtime path!
const TriAttnW = struct {
    ln: ?LayerNormW, // null for Trunk/MSA (no affine), non-null for ConfidenceHead
    b1: gpu.Linear, // [H=4, 256]
    b2: gpu.Linear, // [H=4, 256]
    q1: gpu.Linear, // [256, 256]
    k1: gpu.Linear,
    v1: gpu.Linear,
    g1: gpu.Linear,
    q2: gpu.Linear,
    k2: gpu.Linear,
    v2: gpu.Linear,
    g2: gpu.Linear,
    out1: gpu.Linear, // [256, 256] (first half of linear_out)
    out2: gpu.Linear, // [256, 256] (second half of linear_out)

    fn loadTrunk(alloc: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !TriAttnW {
        var buf: [256]u8 = undefined;
        const wb = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.pair2b.weight", .{prefix}));
        defer alloc.free(wb);
        const w1 = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.pair2qkvg1.weight", .{prefix}));
        defer alloc.free(w1);
        const w2 = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.pair2qkvg2.weight", .{prefix}));
        defer alloc.free(w2);
        const wo = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.linear_out.weight", .{prefix}));
        defer alloc.free(wo);
        const sc = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.out_scalers", .{prefix}));
        defer alloc.free(sc);

        // pair2b [8, 256] -> [2, 4, 256]
        const bsz = h_tri * c_z;
        var b1 = try eng.createLinearFromF32(wb[0..bsz], h_tri, c_z, null, bf16);
        errdefer b1.deinit();
        var b2 = try eng.createLinearFromF32(wb[bsz .. 2 * bsz], h_tri, c_z, null, bf16);
        errdefer b2.deinit();

        // pair2qkvg1/2 [1024, 256] = [H=4, 4(qkvg), D=64, C=256] -> split into 4 x [H*D=256, 256]
        const tmp = try alloc.alloc(f32, 4 * c_z * c_z);
        defer alloc.free(tmp);
        const splitHD = struct {
            fn reorder(src: []const f32, dst: []f32) void {
                for (0..h_tri) |h| {
                    for (0..4) |k| {
                        for (0..d_tri) |d| {
                            const src_row = (h * 4 + k) * d_tri + d;
                            const dst_row = (k * h_tri + h) * d_tri + d;
                            @memcpy(dst[dst_row * c_z ..][0..c_z], src[src_row * c_z ..][0..c_z]);
                        }
                    }
                }
            }
        }.reorder;

        const sz = c_z * c_z;
        splitHD(w1, tmp);
        var q1 = try eng.createLinearFromF32(tmp[0..sz], c_z, c_z, null, bf16);
        errdefer q1.deinit();
        var k1 = try eng.createLinearFromF32(tmp[sz .. 2 * sz], c_z, c_z, null, bf16);
        errdefer k1.deinit();
        var v1 = try eng.createLinearFromF32(tmp[2 * sz .. 3 * sz], c_z, c_z, null, bf16);
        errdefer v1.deinit();
        var g1 = try eng.createLinearFromF32(tmp[3 * sz .. 4 * sz], c_z, c_z, null, bf16);
        errdefer g1.deinit();

        splitHD(w2, tmp);
        var q2 = try eng.createLinearFromF32(tmp[0..sz], c_z, c_z, null, bf16);
        errdefer q2.deinit();
        var k2 = try eng.createLinearFromF32(tmp[sz .. 2 * sz], c_z, c_z, null, bf16);
        errdefer k2.deinit();
        var v2 = try eng.createLinearFromF32(tmp[2 * sz .. 3 * sz], c_z, c_z, null, bf16);
        errdefer v2.deinit();
        var g2 = try eng.createLinearFromF32(tmp[3 * sz .. 4 * sz], c_z, c_z, null, bf16);
        errdefer g2.deinit();

        // linear_out [256, 512] * out_scalers[:, None] -> out1 [256, 256] + out2 [256, 256]
        const o1_w = try alloc.alloc(f32, sz);
        defer alloc.free(o1_w);
        const o2_w = try alloc.alloc(f32, sz);
        defer alloc.free(o2_w);
        for (0..c_z) |r| {
            const s = sc[r];
            for (0..c_z) |c| {
                o1_w[r * c_z + c] = wo[r * (2 * c_z) + c] * s;
                o2_w[r * c_z + c] = wo[r * (2 * c_z) + c_z + c] * s;
            }
        }
        var out1 = try eng.createLinearFromF32(o1_w, c_z, c_z, null, bf16);
        errdefer out1.deinit();
        var out2 = try eng.createLinearFromF32(o2_w, c_z, c_z, null, bf16);
        errdefer out2.deinit();

        return .{
            .ln = null,
            .b1 = b1,
            .b2 = b2,
            .q1 = q1,
            .k1 = k1,
            .v1 = v1,
            .g1 = g1,
            .q2 = q2,
            .k2 = k2,
            .v2 = v2,
            .g2 = g2,
            .out1 = out1,
            .out2 = out2,
        };
    }

    fn loadConf(alloc: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !TriAttnW {
        var buf: [256]u8 = undefined;
        var ln = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.pair_layer_norm", .{prefix}));
        errdefer ln.deinit();

        // pair2qkvgb: [2056, 256] = [qkvg1(1024) | qkvg2(1024) | b(8)]
        // where each qkvg is ALREADY [4(qkvg), H=4, D=64, C=256]!
        const wp = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.pair2qkvgb.weight", .{prefix}));
        defer alloc.free(wp);
        const wo = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.linear_out.weight", .{prefix}));
        defer alloc.free(wo);

        const sz = c_z * c_z;
        const bsz = h_tri * c_z;
        const w1 = wp[0 .. 4 * sz];
        const w2 = wp[4 * sz .. 8 * sz];
        const wb = wp[8 * sz .. 8 * sz + 2 * bsz];

        var b1 = try eng.createLinearFromF32(wb[0..bsz], h_tri, c_z, null, bf16);
        errdefer b1.deinit();
        var b2 = try eng.createLinearFromF32(wb[bsz .. 2 * bsz], h_tri, c_z, null, bf16);
        errdefer b2.deinit();

        var q1 = try eng.createLinearFromF32(w1[0..sz], c_z, c_z, null, bf16);
        errdefer q1.deinit();
        var k1 = try eng.createLinearFromF32(w1[sz .. 2 * sz], c_z, c_z, null, bf16);
        errdefer k1.deinit();
        var v1 = try eng.createLinearFromF32(w1[2 * sz .. 3 * sz], c_z, c_z, null, bf16);
        errdefer v1.deinit();
        var g1 = try eng.createLinearFromF32(w1[3 * sz .. 4 * sz], c_z, c_z, null, bf16);
        errdefer g1.deinit();

        var q2 = try eng.createLinearFromF32(w2[0..sz], c_z, c_z, null, bf16);
        errdefer q2.deinit();
        var k2 = try eng.createLinearFromF32(w2[sz .. 2 * sz], c_z, c_z, null, bf16);
        errdefer k2.deinit();
        var v2 = try eng.createLinearFromF32(w2[2 * sz .. 3 * sz], c_z, c_z, null, bf16);
        errdefer v2.deinit();
        var g2 = try eng.createLinearFromF32(w2[3 * sz .. 4 * sz], c_z, c_z, null, bf16);
        errdefer g2.deinit();

        // linear_out [512, 512]: output is split into [256, 256] and summed -> sum rows r and r+256!
        const o1_w = try alloc.alloc(f32, sz);
        defer alloc.free(o1_w);
        const o2_w = try alloc.alloc(f32, sz);
        defer alloc.free(o2_w);
        for (0..c_z) |r| {
            for (0..c_z) |c| {
                o1_w[r * c_z + c] = wo[r * (2 * c_z) + c] + wo[(r + c_z) * (2 * c_z) + c];
                o2_w[r * c_z + c] = wo[r * (2 * c_z) + c_z + c] + wo[(r + c_z) * (2 * c_z) + c_z + c];
            }
        }
        var out1 = try eng.createLinearFromF32(o1_w, c_z, c_z, null, bf16);
        errdefer out1.deinit();
        var out2 = try eng.createLinearFromF32(o2_w, c_z, c_z, null, bf16);
        errdefer out2.deinit();

        return .{
            .ln = ln,
            .b1 = b1,
            .b2 = b2,
            .q1 = q1,
            .k1 = k1,
            .v1 = v1,
            .g1 = g1,
            .q2 = q2,
            .k2 = k2,
            .v2 = v2,
            .g2 = g2,
            .out1 = out1,
            .out2 = out2,
        };
    }

    fn deinit(self: *TriAttnW) void {
        if (self.ln) |*l| l.deinit();
        self.b1.deinit();
        self.b2.deinit();
        self.q1.deinit();
        self.k1.deinit();
        self.v1.deinit();
        self.g1.deinit();
        self.q2.deinit();
        self.k2.deinit();
        self.v2.deinit();
        self.g2.deinit();
        self.out1.deinit();
        self.out2.deinit();
    }
};

const ApbW = struct {
    s_ln: LayerNormW,
    z_ln: LayerNormW,
    z_lin: gpu.Linear, // [16, 256]
    w_q: gpu.Linear, // [384, 384] with query_bias!
    w_k: gpu.Linear, // [384, 384]
    w_v: gpu.Linear, // [384, 384]
    w_g: gpu.Linear, // [384, 384]
    w_out: gpu.Linear, // [384, 384]

    fn load(alloc: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !ApbW {
        var buf: [256]u8 = undefined;
        var s_ln = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.single_layer_norm", .{prefix}));
        errdefer s_ln.deinit();
        var z_ln = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.pair_layer_norm", .{prefix}));
        errdefer z_ln.deinit();
        var z_lin = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.pair_linear", .{prefix}), false, bf16);
        errdefer z_lin.deinit();

        // input2qkvg.weight: [C=384, 4, H=16, D=24] -> transpose to 4 x [H*D=384, C=384]
        const w_in = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.attention.input2qkvg.weight", .{prefix}));
        defer alloc.free(w_in);
        const q_bias = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.attention.query_bias", .{prefix}));
        defer alloc.free(q_bias);
        const w_o_raw = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.attention.output_proj.weight", .{prefix}));
        defer alloc.free(w_o_raw);

        const sz = c_s * c_s;
        const wq_f = try alloc.alloc(f32, sz);
        defer alloc.free(wq_f);
        const wk_f = try alloc.alloc(f32, sz);
        defer alloc.free(wk_f);
        const wv_f = try alloc.alloc(f32, sz);
        defer alloc.free(wv_f);
        const wg_f = try alloc.alloc(f32, sz);
        defer alloc.free(wg_f);

        for (0..c_s) |c_in| {
            for (0..c_s) |hd| {
                wq_f[hd * c_s + c_in] = w_in[(c_in * 4 + 0) * c_s + hd];
                wk_f[hd * c_s + c_in] = w_in[(c_in * 4 + 1) * c_s + hd];
                wv_f[hd * c_s + c_in] = w_in[(c_in * 4 + 2) * c_s + hd];
                wg_f[hd * c_s + c_in] = w_in[(c_in * 4 + 3) * c_s + hd];
            }
        }
        // output_proj.weight: [H*D=384, C=384] -> transpose to [C=384, H*D=384]
        const wo_f = try alloc.alloc(f32, sz);
        defer alloc.free(wo_f);
        for (0..c_s) |hd| {
            for (0..c_s) |c_out| {
                wo_f[c_out * c_s + hd] = w_o_raw[hd * c_s + c_out];
            }
        }

        var lin_q = try eng.createLinearFromF32(wq_f, c_s, c_s, q_bias, bf16);
        errdefer lin_q.deinit();
        var lin_k = try eng.createLinearFromF32(wk_f, c_s, c_s, null, bf16);
        errdefer lin_k.deinit();
        var lin_v = try eng.createLinearFromF32(wv_f, c_s, c_s, null, bf16);
        errdefer lin_v.deinit();
        var lin_g = try eng.createLinearFromF32(wg_f, c_s, c_s, null, bf16);
        errdefer lin_g.deinit();
        var lin_out = try eng.createLinearFromF32(wo_f, c_s, c_s, null, bf16);
        errdefer lin_out.deinit();

        return .{ .s_ln = s_ln, .z_ln = z_ln, .z_lin = z_lin, .w_q = lin_q, .w_k = lin_k, .w_v = lin_v, .w_g = lin_g, .w_out = lin_out };
    }

    fn deinit(self: *ApbW) void {
        self.s_ln.deinit();
        self.z_ln.deinit();
        self.z_lin.deinit();
        self.w_q.deinit();
        self.w_k.deinit();
        self.w_v.deinit();
        self.w_g.deinit();
        self.w_out.deinit();
    }
};

const PairformerBlockW = struct {
    tri_mul: TriMulW,
    tri_attn: TriAttnW,
    trans_pair: TransitionW,
    apb: ApbW,
    trans_single: TransitionW,

    fn loadTrunk(alloc: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !PairformerBlockW {
        var buf: [256]u8 = undefined;
        var tm = try TriMulW.load(alloc, eng, store, try std.fmt.bufPrint(&buf, "{s}.triangle_multiplication", .{prefix}), bf16);
        errdefer tm.deinit();
        var ta = try TriAttnW.loadTrunk(alloc, eng, store, try std.fmt.bufPrint(&buf, "{s}.triangle_attention", .{prefix}), bf16);
        errdefer ta.deinit();
        var tp = try TransitionW.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.transition_pair", .{prefix}), bf16);
        errdefer tp.deinit();
        var apb = try ApbW.load(alloc, eng, store, try std.fmt.bufPrint(&buf, "{s}.attention_pair_bias", .{prefix}), bf16);
        errdefer apb.deinit();
        var ts = try TransitionW.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.transition_single", .{prefix}), bf16);
        errdefer ts.deinit();
        return .{ .tri_mul = tm, .tri_attn = ta, .trans_pair = tp, .apb = apb, .trans_single = ts };
    }

    fn loadConf(alloc: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !PairformerBlockW {
        var buf: [256]u8 = undefined;
        var tm = try TriMulW.load(alloc, eng, store, try std.fmt.bufPrint(&buf, "{s}.triangle_multiplication", .{prefix}), bf16);
        errdefer tm.deinit();
        var ta = try TriAttnW.loadConf(alloc, eng, store, try std.fmt.bufPrint(&buf, "{s}.triangle_attention", .{prefix}), bf16);
        errdefer ta.deinit();
        var tp = try TransitionW.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.transition_pair", .{prefix}), bf16);
        errdefer tp.deinit();
        var apb = try ApbW.load(alloc, eng, store, try std.fmt.bufPrint(&buf, "{s}.attention_pair_bias", .{prefix}), bf16);
        errdefer apb.deinit();
        var ts = try TransitionW.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.transition_single", .{prefix}), bf16);
        errdefer ts.deinit();
        return .{ .tri_mul = tm, .tri_attn = ta, .trans_pair = tp, .apb = apb, .trans_single = ts };
    }

    fn deinit(self: *PairformerBlockW) void {
        self.tri_mul.deinit();
        self.tri_attn.deinit();
        self.trans_pair.deinit();
        self.apb.deinit();
        self.trans_single.deinit();
    }
};

const MsaBlockW = struct {
    // OPM
    opm_a: gpu.Linear, // [64, 64]
    opm_b: gpu.Linear, // [64, 64]
    opm_ln: LayerNormW, // 512, eps=0.1
    opm_out: gpu.Linear, // [256, 512] with bias
    // MSA transition + PWA (blocks 0..2 only)
    has_msa_upd: bool,
    msa_tr: TransitionW,
    pwa_ln_z: LayerNormW,
    pwa_z2b: gpu.Linear, // [8, 256]
    pwa_ln_m: LayerNormW,
    pwa_v: gpu.Linear, // [256, 64]
    pwa_g: gpu.Linear, // [256, 64]
    pwa_out: gpu.Linear, // [64, 256]
    // Pair updates
    tri_mul: TriMulW,
    pair_tr: TransitionW,
    tri_attn: TriAttnW,

    fn load(alloc: Allocator, eng: *gpu.Engine, store: *const st.Store, idx: usize, bf16: bool) !MsaBlockW {
        var buf: [256]u8 = undefined;
        const mp = "trunk.msa_module";

        const wab = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.outer_product_mean.{d}.weight_ab", .{ mp, idx }));
        defer alloc.free(wab);
        const opm_sz = c_m * c_m;
        var opm_a = try eng.createLinearFromF32(wab[0..opm_sz], c_m, c_m, null, bf16);
        errdefer opm_a.deinit();
        var opm_b = try eng.createLinearFromF32(wab[opm_sz .. 2 * opm_sz], c_m, c_m, null, bf16);
        errdefer opm_b.deinit();
        var opm_ln = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.outer_product_mean.{d}.ln_out", .{ mp, idx }));
        errdefer opm_ln.deinit();
        var opm_out = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.outer_product_mean.{d}.linear_out", .{ mp, idx }), true, bf16);
        errdefer opm_out.deinit();

        const has_upd = idx < 3;
        var msa_tr: TransitionW = undefined;
        var pwa_ln_z: LayerNormW = undefined;
        var pwa_z2b: gpu.Linear = undefined;
        var pwa_ln_m: LayerNormW = undefined;
        var pwa_v: gpu.Linear = undefined;
        var pwa_g: gpu.Linear = undefined;
        var pwa_out: gpu.Linear = undefined;
        if (has_upd) {
            msa_tr = try TransitionW.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.msa_transition.{d}", .{ mp, idx }), bf16);
            errdefer msa_tr.deinit();
            pwa_ln_z = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.msa_pair_weighted_averaging.{d}.layernorm_pair", .{ mp, idx }));
            errdefer pwa_ln_z.deinit();
            pwa_z2b = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.msa_pair_weighted_averaging.{d}.linear_pair", .{ mp, idx }), false, bf16);
            errdefer pwa_z2b.deinit();
            pwa_ln_m = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.msa_pair_weighted_averaging.{d}.layernorm_msa", .{ mp, idx }));
            errdefer pwa_ln_m.deinit();
            const wvg = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.msa_pair_weighted_averaging.{d}.linear_msa2vg.weight", .{ mp, idx }));
            defer alloc.free(wvg);
            const vg_sz: usize = 256 * c_m;
            pwa_v = try eng.createLinearFromF32(wvg[0..vg_sz], 256, c_m, null, bf16);
            errdefer pwa_v.deinit();
            pwa_g = try eng.createLinearFromF32(wvg[vg_sz .. 2 * vg_sz], 256, c_m, null, bf16);
            errdefer pwa_g.deinit();
            pwa_out = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.msa_pair_weighted_averaging.{d}.linear_out_no_bias", .{ mp, idx }), false, bf16);
            errdefer pwa_out.deinit();
        }
        errdefer if (has_upd) {
            msa_tr.deinit();
            pwa_ln_z.deinit();
            pwa_z2b.deinit();
            pwa_ln_m.deinit();
            pwa_v.deinit();
            pwa_g.deinit();
            pwa_out.deinit();
        };

        var tri_mul = try TriMulW.load(alloc, eng, store, try std.fmt.bufPrint(&buf, "{s}.triangular_multiplication.{d}", .{ mp, idx }), bf16);
        errdefer tri_mul.deinit();
        var pair_tr = try TransitionW.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.pair_transition.{d}", .{ mp, idx }), bf16);
        errdefer pair_tr.deinit();
        var tri_attn = try TriAttnW.loadTrunk(alloc, eng, store, try std.fmt.bufPrint(&buf, "{s}.triangular_attention.{d}", .{ mp, idx }), bf16);
        errdefer tri_attn.deinit();

        return .{
            .opm_a = opm_a,
            .opm_b = opm_b,
            .opm_ln = opm_ln,
            .opm_out = opm_out,
            .has_msa_upd = has_upd,
            .msa_tr = msa_tr,
            .pwa_ln_z = pwa_ln_z,
            .pwa_z2b = pwa_z2b,
            .pwa_ln_m = pwa_ln_m,
            .pwa_v = pwa_v,
            .pwa_g = pwa_g,
            .pwa_out = pwa_out,
            .tri_mul = tri_mul,
            .pair_tr = pair_tr,
            .tri_attn = tri_attn,
        };
    }

    fn deinit(self: *MsaBlockW) void {
        self.opm_a.deinit();
        self.opm_b.deinit();
        self.opm_ln.deinit();
        self.opm_out.deinit();
        if (self.has_msa_upd) {
            self.msa_tr.deinit();
            self.pwa_ln_z.deinit();
            self.pwa_z2b.deinit();
            self.pwa_ln_m.deinit();
            self.pwa_v.deinit();
            self.pwa_g.deinit();
            self.pwa_out.deinit();
        }
        self.tri_mul.deinit();
        self.pair_tr.deinit();
        self.tri_attn.deinit();
    }
};

const AtomBlockW = struct {
    attn_adaln: gpu.Linear, // [256, 128]
    w_q: gpu.Linear, // [128, 128] with q_bias!
    w_k: gpu.Linear, // [128, 128]
    w_v: gpu.Linear, // [128, 128]
    gate_proj: gpu.Linear, // out_proj [128, 128] + bias
    tr_adaln: gpu.Linear, // [256, 128]
    tr_ab: gpu.Linear, // [512, 128]
    tr_b: gpu.Linear, // [128, 256]
    tr_gate: gpu.Linear, // [128, 128] + bias

    fn load(alloc: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, idx: usize, bf16: bool) !AtomBlockW {
        var buf: [256]u8 = undefined;
        var attn_adaln = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.local_attentions.{d}.single_layer_norm.lin_s_merged", .{ prefix, idx }), false, bf16);
        errdefer attn_adaln.deinit();

        const qkv_w = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.local_attentions.{d}.to_qkv.weight", .{ prefix, idx }));
        defer alloc.free(qkv_w);
        const qb = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.local_attentions.{d}.q_bias", .{ prefix, idx }));
        defer alloc.free(qb);
        const sz = c_atom * c_atom;
        var lin_q = try eng.createLinearFromF32(qkv_w[0..sz], c_atom, c_atom, qb, bf16);
        errdefer lin_q.deinit();
        var lin_k = try eng.createLinearFromF32(qkv_w[sz .. 2 * sz], c_atom, c_atom, null, bf16);
        errdefer lin_k.deinit();
        var lin_v = try eng.createLinearFromF32(qkv_w[2 * sz .. 3 * sz], c_atom, c_atom, null, bf16);
        errdefer lin_v.deinit();
        var gate_proj = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.local_attentions.{d}.out_proj", .{ prefix, idx }), true, bf16);
        errdefer gate_proj.deinit();

        var tr_adaln = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.transitions.{d}.ada_ln.lin_s_merged", .{ prefix, idx }), false, bf16);
        errdefer tr_adaln.deinit();
        var tr_ab = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.transitions.{d}.linear_a_nobias_double", .{ prefix, idx }), false, bf16);
        errdefer tr_ab.deinit();
        var tr_b = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.transitions.{d}.linear_b_nobias", .{ prefix, idx }), false, bf16);
        errdefer tr_b.deinit();
        var tr_gate = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.transitions.{d}.linear_s_biasinit_m2", .{ prefix, idx }), true, bf16);
        errdefer tr_gate.deinit();

        return .{
            .attn_adaln = attn_adaln,
            .w_q = lin_q,
            .w_k = lin_k,
            .w_v = lin_v,
            .gate_proj = gate_proj,
            .tr_adaln = tr_adaln,
            .tr_ab = tr_ab,
            .tr_b = tr_b,
            .tr_gate = tr_gate,
        };
    }

    fn deinit(self: *AtomBlockW) void {
        self.attn_adaln.deinit();
        self.w_q.deinit();
        self.w_k.deinit();
        self.w_v.deinit();
        self.gate_proj.deinit();
        self.tr_adaln.deinit();
        self.tr_ab.deinit();
        self.tr_b.deinit();
        self.tr_gate.deinit();
    }
};

const AtomTransformerW = struct {
    pair_ln: LayerNormW, // [16]
    pair_bias_proj: gpu.Linear, // [12, 16] (3 blocks x 4 heads)
    blocks: [n_atom_blocks]AtomBlockW,

    fn load(alloc: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !AtomTransformerW {
        var buf: [256]u8 = undefined;
        var pair_ln = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.blocked_pairs2blocked_bias.0", .{prefix}));
        errdefer pair_ln.deinit();
        const pb_w = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.blocked_pairs2blocked_bias.1.weight", .{prefix}));
        defer alloc.free(pb_w);
        var pair_bias_proj = try eng.createLinearFromF32(pb_w, 12, c_atompair, null, bf16);
        errdefer pair_bias_proj.deinit();

        var blocks: [n_atom_blocks]AtomBlockW = undefined;
        var loaded: usize = 0;
        errdefer for (0..loaded) |i| blocks[i].deinit();
        for (0..n_atom_blocks) |i| {
            blocks[i] = try AtomBlockW.load(alloc, eng, store, prefix, i, bf16);
            loaded = i + 1;
        }
        return .{ .pair_ln = pair_ln, .pair_bias_proj = pair_bias_proj, .blocks = blocks };
    }

    fn deinit(self: *AtomTransformerW) void {
        self.pair_ln.deinit();
        self.pair_bias_proj.deinit();
        for (&self.blocks) |*b| b.deinit();
    }
};

const PairUpdateBlockW = struct {
    proj_h: gpu.Linear, // [16, 128]
    proj_w: gpu.Linear, // [16, 128]
    mlp0: gpu.Linear, // [16, 16]
    mlp2: gpu.Linear, // [16, 16]

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !PairUpdateBlockW {
        var buf: [256]u8 = undefined;
        var ph = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.atom_single_to_atom_pair_proj_h.1", .{prefix}), false, bf16);
        errdefer ph.deinit();
        var pw = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.atom_single_to_atom_pair_proj_w.1", .{prefix}), false, bf16);
        errdefer pw.deinit();
        var m0 = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.atom_pair_mlp.0", .{prefix}), false, bf16);
        errdefer m0.deinit();
        var m2 = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.atom_pair_mlp.2", .{prefix}), false, bf16);
        errdefer m2.deinit();
        return .{ .proj_h = ph, .proj_w = pw, .mlp0 = m0, .mlp2 = m2 };
    }

    fn deinit(self: *PairUpdateBlockW) void {
        self.proj_h.deinit();
        self.proj_w.deinit();
        self.mlp0.deinit();
        self.mlp2.deinit();
    }
};

const DiffBlockW = struct {
    pair_ln: LayerNormW,
    pair_lin: gpu.Linear, // [16, 256]
    norm_in: gpu.Linear, // [1536, 384]
    w_q: gpu.Linear, // [768, 768] + q_bias
    w_k: gpu.Linear, // [768, 768]
    w_v: gpu.Linear, // [768, 768]
    to_out: gpu.Linear, // [768, 768]
    gate_proj: gpu.Linear, // [768, 384] + bias
    tr_adaln: gpu.Linear, // [1536, 384]
    tr_ab: gpu.Linear, // [3072, 768]
    tr_b: gpu.Linear, // [768, 1536]
    tr_gate: gpu.Linear, // [768, 384] + bias

    fn load(alloc: Allocator, eng: *gpu.Engine, store: *const st.Store, idx: usize, bf16: bool) !DiffBlockW {
        var buf: [256]u8 = undefined;
        var bp_buf: [128]u8 = undefined;
        const bp = try std.fmt.bufPrint(&bp_buf, "diff.diffusion_transformer.blocks.{d}", .{idx});

        var pair_ln = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.pair_layer_norm", .{bp}));
        errdefer pair_ln.deinit();
        var pair_lin = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.pair_linear", .{bp}), false, bf16);
        errdefer pair_lin.deinit();
        var norm_in = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.norm_in.lin_s_merged", .{bp}), false, bf16);
        errdefer norm_in.deinit();

        // to_qkv [2304, 768] = [H=16, 3, D=48, 768] -> reorder to 3 x [768, 768]
        const qkv_raw = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.to_qkv.weight", .{bp}));
        defer alloc.free(qkv_raw);
        const qb = try readF32Alloc(alloc, store, try std.fmt.bufPrint(&buf, "{s}.q_bias", .{bp}));
        defer alloc.free(qb);

        const sz = c_a * c_a;
        const tmp = try alloc.alloc(f32, 3 * sz);
        defer alloc.free(tmp);
        for (0..h_apb_diff) |h| {
            for (0..3) |k| {
                for (0..d_apb_diff) |d| {
                    const sr = (h * 3 + k) * d_apb_diff + d;
                    const dr = (k * h_apb_diff + h) * d_apb_diff + d;
                    @memcpy(tmp[dr * c_a ..][0..c_a], qkv_raw[sr * c_a ..][0..c_a]);
                }
            }
        }
        var lin_q = try eng.createLinearFromF32(tmp[0..sz], c_a, c_a, qb, bf16);
        errdefer lin_q.deinit();
        var lin_k = try eng.createLinearFromF32(tmp[sz .. 2 * sz], c_a, c_a, null, bf16);
        errdefer lin_k.deinit();
        var lin_v = try eng.createLinearFromF32(tmp[2 * sz .. 3 * sz], c_a, c_a, null, bf16);
        errdefer lin_v.deinit();

        var to_out = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.to_out", .{bp}), false, bf16);
        errdefer to_out.deinit();
        var gate_proj = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.gate_proj.0", .{bp}), true, bf16);
        errdefer gate_proj.deinit();
        var tr_adaln = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.transition.ada_ln.lin_s_merged", .{bp}), false, bf16);
        errdefer tr_adaln.deinit();
        var tr_ab = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.transition.linear_a_nobias_double", .{bp}), false, bf16);
        errdefer tr_ab.deinit();
        var tr_b = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.transition.linear_b_nobias", .{bp}), false, bf16);
        errdefer tr_b.deinit();
        var tr_gate = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.transition.linear_s_biasinit_m2", .{bp}), true, bf16);
        errdefer tr_gate.deinit();

        return .{
            .pair_ln = pair_ln,
            .pair_lin = pair_lin,
            .norm_in = norm_in,
            .w_q = lin_q,
            .w_k = lin_k,
            .w_v = lin_v,
            .to_out = to_out,
            .gate_proj = gate_proj,
            .tr_adaln = tr_adaln,
            .tr_ab = tr_ab,
            .tr_b = tr_b,
            .tr_gate = tr_gate,
        };
    }

    fn deinit(self: *DiffBlockW) void {
        self.pair_ln.deinit();
        self.pair_lin.deinit();
        self.norm_in.deinit();
        self.w_q.deinit();
        self.w_k.deinit();
        self.w_v.deinit();
        self.to_out.deinit();
        self.gate_proj.deinit();
        self.tr_adaln.deinit();
        self.tr_ab.deinit();
        self.tr_b.deinit();
        self.tr_gate.deinit();
    }
};

// ---- Input Representation ----

pub const ChaiInput = struct {
    allocator: Allocator,
    n_tokens: u32,
    n_atoms_real: u32,
    n_atoms_pad: u32,
    n_msa: u32,

    // Pre-embedded feature buffers on GPU (computed from fe.input_projs + bond.weight)
    atom_trunk: metal.Buffer, // [N_pad, 128]
    atom_struct: metal.Buffer, // [N_pad, 128]
    tok_emb: metal.Buffer, // [T, 384]
    tp_trunk: metal.Buffer, // [T*T, 256]
    tp_struct: metal.Buffer, // [T*T, 256]
    msa_emb: metal.Buffer, // [S*T, 64]

    // Geometry & index buffers on GPU
    ref_pos: metal.Buffer, // [N_pad, 3] (Angstroms, for ATOM_PAIR distogram)
    atom_mask: metal.Buffer, // [N_pad] f32
    atom_uid: metal.Buffer, // [N_pad] u32
    atom_to_token: metal.Buffer, // [N_pad] u32
    atom_within_token: metal.Buffer, // [N_pad] u32 (ATOM37 index)
    pool_idx: metal.Buffer, // [T, max_tokatoms] u32
    pool_w: metal.Buffer, // [T, max_tokatoms] f32
    msa_mask: metal.Buffer, // [S*T] f32

    // Host metadata
    esm_emb_host: []f32, // [T * 2560] kept for oracle verification
    rep_atom_idx: []u32, // [T]
    token_asym_id: []u32, // [T]
    atom_records: []boltz2.AtomRecord, // [N_real]

    pub fn deinit(self: *ChaiInput) void {
        self.atom_trunk.deinit();
        self.atom_struct.deinit();
        self.tok_emb.deinit();
        self.tp_trunk.deinit();
        self.tp_struct.deinit();
        self.msa_emb.deinit();
        self.ref_pos.deinit();
        self.atom_mask.deinit();
        self.atom_uid.deinit();
        self.atom_to_token.deinit();
        self.atom_within_token.deinit();
        self.pool_idx.deinit();
        self.pool_w.deinit();
        self.msa_mask.deinit();
        self.allocator.free(self.esm_emb_host);
        self.allocator.free(self.rep_atom_idx);
        self.allocator.free(self.token_asym_id);
        self.allocator.free(self.atom_records);
    }

    pub fn build(
        allocator: Allocator,
        eng: *gpu.Engine,
        model: *const Model,
        esm_model: ?*const esm2.Esm2Model,
        chains: []const boltz2.ChainInput,
        chain_msas: ?[]const ?*const msa_mod.Msa,
        max_msa_rows: u32,
    ) !ChaiInput {
        var asym_list: std.ArrayList(u32) = .empty;
        defer asym_list.deinit(allocator);
        var entity_list: std.ArrayList(u32) = .empty;
        defer entity_list.deinit(allocator);
        var sym_list: std.ArrayList(u32) = .empty;
        defer sym_list.deinit(allocator);
        var res_idx_list: std.ArrayList(u32) = .empty;
        defer res_idx_list.deinit(allocator);
        var tok_idx_list: std.ArrayList(u32) = .empty;
        defer tok_idx_list.deinit(allocator);
        var restype_list: std.ArrayList(u32) = .empty;
        defer restype_list.deinit(allocator);
        var rep_atom_list: std.ArrayList(u32) = .empty;
        defer rep_atom_list.deinit(allocator);
        var tok_chain_idx: std.ArrayList(usize) = .empty;
        defer tok_chain_idx.deinit(allocator);
        var tok_local_res: std.ArrayList(usize) = .empty;
        defer tok_local_res.deinit(allocator);
        var tok_is_prot: std.ArrayList(bool) = .empty;
        defer tok_is_prot.deinit(allocator);

        var ref_pos_arr: std.ArrayList([3]f32) = .empty;
        defer ref_pos_arr.deinit(allocator);
        var ref_chg_arr: std.ArrayList(f32) = .empty;
        defer ref_chg_arr.deinit(allocator);
        var ref_elem_arr: std.ArrayList(u8) = .empty;
        defer ref_elem_arr.deinit(allocator);
        var ref_name_arr: std.ArrayList([4]u8) = .empty;
        defer ref_name_arr.deinit(allocator);
        var uid_arr: std.ArrayList(u32) = .empty;
        defer uid_arr.deinit(allocator);
        var a2t_arr: std.ArrayList(u32) = .empty;
        defer a2t_arr.deinit(allocator);
        var awt_arr: std.ArrayList(u32) = .empty;
        defer awt_arr.deinit(allocator);
        var records: std.ArrayList(boltz2.AtomRecord) = .empty;
        errdefer records.deinit(allocator);
        var bond_pairs: std.ArrayList([2]u32) = .empty;
        defer bond_pairs.deinit(allocator);

        // Deduplicate entity_id & sym_id
        var entity_ids = try allocator.alloc(u32, chains.len);
        defer allocator.free(entity_ids);
        var sym_ids = try allocator.alloc(u32, chains.len);
        defer allocator.free(sym_ids);
        var next_entity: u32 = 1;
        for (chains, 0..) |ch, ci| {
            var found: ?u32 = null;
            var sym_cnt: u32 = 0;
            for (0..ci) |pj| {
                const same = switch (ch) {
                    .protein => |s| switch (chains[pj]) {
                        .protein => |ps| std.mem.eql(u8, s, ps),
                        else => false,
                    },
                    .dna => |s| switch (chains[pj]) {
                        .dna => |ps| std.mem.eql(u8, s, ps),
                        else => false,
                    },
                    .rna => |s| switch (chains[pj]) {
                        .rna => |ps| std.mem.eql(u8, s, ps),
                        else => false,
                    },
                    .ligand => |l| switch (chains[pj]) {
                        .ligand => |pl| std.mem.eql(u8, l.comp_id, pl.comp_id),
                        else => false,
                    },
                };
                if (same) {
                    found = entity_ids[pj];
                    sym_cnt += 1;
                }
            }
            if (found) |eid| {
                entity_ids[ci] = eid;
                sym_ids[ci] = sym_cnt;
            } else {
                entity_ids[ci] = next_entity;
                sym_ids[ci] = 0;
                next_entity += 1;
            }
        }

        // Compute ESM2-3B embeddings per unique protein chain
        var esm_per_chain = try allocator.alloc(?[]f32, chains.len);
        defer {
            for (esm_per_chain) |opt| if (opt) |s| allocator.free(s);
            allocator.free(esm_per_chain);
        }
        @memset(esm_per_chain, null);
        if (esm_model) |em| {
            for (chains, 0..) |ch, ci| {
                if (ch == .protein) {
                    esm_per_chain[ci] = try em.encodeSequence(eng, ch.protein);
                }
            }
        }

        var next_uid: u32 = 0;
        for (chains, 0..) |ch, ci| {
            const asym_id: u32 = @intCast(ci + 1);
            const eid = entity_ids[ci];
            const sid = sym_ids[ci];
            const chain_char: u8 = if (ci < 26) @as(u8, 'A') + @as(u8, @intCast(ci)) else 'Z';

            switch (ch) {
                .protein => |seq| {
                    for (seq, 0..) |raw_c, ri| {
                        const c = std.ascii.toUpper(raw_c);
                        const tmpl = aa.lookupOrUnk(c) orelse return error.InvalidResidue;
                        const tok_idx: u32 = @intCast(restype_list.items.len);
                        const uid = next_uid;
                        next_uid += 1;

                        var rep_idx: u32 = @intCast(ref_pos_arr.items.len);
                        for (tmpl.atoms) |at| {
                            const atom_idx: u32 = @intCast(ref_pos_arr.items.len);
                            if (std.mem.eql(u8, at.name, "CA")) rep_idx = atom_idx;
                            try ref_pos_arr.append(allocator, at.ref_pos);
                            try ref_chg_arr.append(allocator, at.charge);
                            try ref_elem_arr.append(allocator, at.element);
                            try ref_name_arr.append(allocator, padName4(at.name));
                            try uid_arr.append(allocator, uid);
                            try a2t_arr.append(allocator, tok_idx);
                            try awt_arr.append(allocator, atomNameToAtom37(at.name));
                            try records.append(allocator, makeAtomRecord(false, chain_char, eid, @intCast(ri + 1), &tmpl.code3, at.name, at.element));
                        }
                        try asym_list.append(allocator, asym_id);
                        try entity_list.append(allocator, eid);
                        try sym_list.append(allocator, sid);
                        try res_idx_list.append(allocator, @intCast(ri));
                        try tok_idx_list.append(allocator, tok_idx);
                        try restype_list.append(allocator, protCharToChaiRestype(c));
                        try rep_atom_list.append(allocator, rep_idx);
                        try tok_chain_idx.append(allocator, ci);
                        try tok_local_res.append(allocator, ri);
                        try tok_is_prot.append(allocator, true);
                    }
                },
                .dna => |seq| {
                    for (seq, 0..) |raw_c, ri| {
                        const c = std.ascii.toUpper(raw_c);
                        const tmpl = nuc.getDna(c) orelse return error.InvalidResidue;
                        const tok_idx: u32 = @intCast(restype_list.items.len);
                        const uid = next_uid;
                        next_uid += 1;

                        var mean: [3]f32 = .{ 0, 0, 0 };
                        for (tmpl.atoms) |at| {
                            mean[0] += at.pos[0];
                            mean[1] += at.pos[1];
                            mean[2] += at.pos[2];
                        }
                        const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(tmpl.atoms.len));
                        mean[0] *= inv_n;
                        mean[1] *= inv_n;
                        mean[2] *= inv_n;

                        var rep_idx: u32 = @intCast(ref_pos_arr.items.len);
                        for (tmpl.atoms) |at| {
                            const atom_idx: u32 = @intCast(ref_pos_arr.items.len);
                            if (std.mem.eql(u8, at.name, "C1'")) rep_idx = atom_idx;
                            try ref_pos_arr.append(allocator, .{ at.pos[0] - mean[0], at.pos[1] - mean[1], at.pos[2] - mean[2] });
                            try ref_chg_arr.append(allocator, at.charge);
                            try ref_elem_arr.append(allocator, at.element);
                            try ref_name_arr.append(allocator, padName4(at.name));
                            try uid_arr.append(allocator, uid);
                            try a2t_arr.append(allocator, tok_idx);
                            try awt_arr.append(allocator, 0);
                            try records.append(allocator, makeAtomRecord(false, chain_char, eid, @intCast(ri + 1), tmpl.comp_id, at.name, at.element));
                        }
                        try asym_list.append(allocator, asym_id);
                        try entity_list.append(allocator, eid);
                        try sym_list.append(allocator, sid);
                        try res_idx_list.append(allocator, @intCast(ri));
                        try tok_idx_list.append(allocator, tok_idx);
                        try restype_list.append(allocator, dnaCharToChaiRestype(c));
                        try rep_atom_list.append(allocator, rep_idx);
                        try tok_chain_idx.append(allocator, ci);
                        try tok_local_res.append(allocator, ri);
                        try tok_is_prot.append(allocator, false);
                    }
                },
                .rna => |seq| {
                    for (seq, 0..) |raw_c, ri| {
                        const c = std.ascii.toUpper(raw_c);
                        const tmpl = nuc.getRna(c) orelse return error.InvalidResidue;
                        const tok_idx: u32 = @intCast(restype_list.items.len);
                        const uid = next_uid;
                        next_uid += 1;

                        var mean: [3]f32 = .{ 0, 0, 0 };
                        for (tmpl.atoms) |at| {
                            mean[0] += at.pos[0];
                            mean[1] += at.pos[1];
                            mean[2] += at.pos[2];
                        }
                        const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(tmpl.atoms.len));
                        mean[0] *= inv_n;
                        mean[1] *= inv_n;
                        mean[2] *= inv_n;

                        var rep_idx: u32 = @intCast(ref_pos_arr.items.len);
                        for (tmpl.atoms) |at| {
                            const atom_idx: u32 = @intCast(ref_pos_arr.items.len);
                            if (std.mem.eql(u8, at.name, "C1'")) rep_idx = atom_idx;
                            try ref_pos_arr.append(allocator, .{ at.pos[0] - mean[0], at.pos[1] - mean[1], at.pos[2] - mean[2] });
                            try ref_chg_arr.append(allocator, at.charge);
                            try ref_elem_arr.append(allocator, at.element);
                            try ref_name_arr.append(allocator, padName4(at.name));
                            try uid_arr.append(allocator, uid);
                            try a2t_arr.append(allocator, tok_idx);
                            try awt_arr.append(allocator, 0);
                            try records.append(allocator, makeAtomRecord(false, chain_char, eid, @intCast(ri + 1), tmpl.comp_id, at.name, at.element));
                        }
                        try asym_list.append(allocator, asym_id);
                        try entity_list.append(allocator, eid);
                        try sym_list.append(allocator, sid);
                        try res_idx_list.append(allocator, @intCast(ri));
                        try tok_idx_list.append(allocator, tok_idx);
                        try restype_list.append(allocator, rnaCharToChaiRestype(c));
                        try rep_atom_list.append(allocator, rep_idx);
                        try tok_chain_idx.append(allocator, ci);
                        try tok_local_res.append(allocator, ri);
                        try tok_is_prot.append(allocator, false);
                    }
                },
                .ligand => |lig| {
                    const tok_base: u32 = @intCast(restype_list.items.len);
                    const uid = next_uid;
                    next_uid += 1;

                    var mean: [3]f32 = .{ 0, 0, 0 };
                    for (lig.atoms) |at| {
                        mean[0] += at.pos[0];
                        mean[1] += at.pos[1];
                        mean[2] += at.pos[2];
                    }
                    const inv_n: f32 = if (lig.atoms.len > 0) 1.0 / @as(f32, @floatFromInt(lig.atoms.len)) else 1.0;
                    mean[0] *= inv_n;
                    mean[1] *= inv_n;
                    mean[2] *= inv_n;

                    for (lig.atoms, 0..) |at, ai| {
                        const tok_idx: u32 = tok_base + @as(u32, @intCast(ai));
                        const atom_idx: u32 = @intCast(ref_pos_arr.items.len);
                        try ref_pos_arr.append(allocator, .{ at.pos[0] - mean[0], at.pos[1] - mean[1], at.pos[2] - mean[2] });
                        try ref_chg_arr.append(allocator, at.charge);
                        try ref_elem_arr.append(allocator, at.element);
                        try ref_name_arr.append(allocator, padName4(at.nameSlice()));
                        try uid_arr.append(allocator, uid);
                        try a2t_arr.append(allocator, tok_idx);
                        try awt_arr.append(allocator, 0);
                        try records.append(allocator, makeAtomRecord(true, chain_char, eid, 1, lig.comp_id, at.nameSlice(), at.element));

                        try asym_list.append(allocator, asym_id);
                        try entity_list.append(allocator, eid);
                        try sym_list.append(allocator, sid);
                        try res_idx_list.append(allocator, 0);
                        try tok_idx_list.append(allocator, tok_idx);
                        try restype_list.append(allocator, 20); // UNK/ligand
                        try rep_atom_list.append(allocator, atom_idx);
                        try tok_chain_idx.append(allocator, ci);
                        try tok_local_res.append(allocator, ai);
                        try tok_is_prot.append(allocator, false);
                    }
                    for (lig.bonds) |bnd| {
                        try bond_pairs.append(allocator, .{ tok_base + bnd.a1, tok_base + bnd.a2 });
                        try bond_pairs.append(allocator, .{ tok_base + bnd.a2, tok_base + bnd.a1 });
                    }
                },
            }
        }

        const T: u32 = @intCast(restype_list.items.len);
        const N_real: u32 = @intCast(ref_pos_arr.items.len);
        const N_pad: u32 = ((N_real + w_q - 1) / w_q) * w_q;

        // Gather ESM2 embeddings [T, 2560]
        const esm_host = try allocator.alloc(f32, @as(usize, T) * esm2.HIDDEN_DIM);
        errdefer allocator.free(esm_host);
        @memset(esm_host, 0);
        for (0..T) |ti| {
            if (tok_is_prot.items[ti]) {
                if (esm_per_chain[tok_chain_idx.items[ti]]) |emb| {
                    const lr = tok_local_res.items[ti];
                    @memcpy(esm_host[ti * esm2.HIDDEN_DIM ..][0..esm2.HIDDEN_DIM], emb[lr * esm2.HIDDEN_DIM ..][0..esm2.HIDDEN_DIM]);
                }
            }
        }

        // Build MSA rows
        var n_msa: u32 = 1;
        if (chain_msas) |msas| {
            var max_r: usize = 1;
            for (msas) |opt_m| {
                if (opt_m) |m| max_r = @max(max_r, m.rows.len);
            }
            n_msa = @intCast(@min(max_r, @max(@as(usize, 1), @as(usize, max_msa_rows))));
        }

        // Allocate GPU buffers
        var ref_pos = try eng.allocF32(@as(usize, N_pad) * 3);
        errdefer ref_pos.deinit();
        var atom_mask = try eng.allocF32(N_pad);
        errdefer atom_mask.deinit();
        var atom_uid = try eng.allocU32(N_pad);
        errdefer atom_uid.deinit();
        var atom_to_token = try eng.allocU32(N_pad);
        errdefer atom_to_token.deinit();
        var atom_within_token = try eng.allocU32(N_pad);
        errdefer atom_within_token.deinit();
        var pool_idx = try eng.allocU32(@as(usize, T) * max_tokatoms);
        errdefer pool_idx.deinit();
        var pool_w = try eng.allocF32(@as(usize, T) * max_tokatoms);
        errdefer pool_w.deinit();
        var msa_mask = try eng.allocF32(@as(usize, n_msa) * T);
        errdefer msa_mask.deinit();

        @memset(ref_pos.slice(f32), 0);
        @memset(atom_mask.slice(f32), 0);
        @memset(atom_uid.slice(u32), 0xFFFF_FFFF);
        @memset(atom_to_token.slice(u32), 0);
        @memset(atom_within_token.slice(u32), 0);
        @memset(pool_idx.slice(u32), 0);
        @memset(pool_w.slice(f32), 0);

        const rp_s = ref_pos.slice(f32);
        const am_s = atom_mask.slice(f32);
        const au_s = atom_uid.slice(u32);
        const a2t_s = atom_to_token.slice(u32);
        const awt_s = atom_within_token.slice(u32);
        for (0..N_real) |a| {
            rp_s[a * 3 + 0] = ref_pos_arr.items[a][0];
            rp_s[a * 3 + 1] = ref_pos_arr.items[a][1];
            rp_s[a * 3 + 2] = ref_pos_arr.items[a][2];
            am_s[a] = 1.0;
            au_s[a] = uid_arr.items[a];
            a2t_s[a] = a2t_arr.items[a];
            awt_s[a] = awt_arr.items[a];
        }

        // Token mean-pooling table
        const tok_counts = try allocator.alloc(u32, T);
        defer allocator.free(tok_counts);
        @memset(tok_counts, 0);
        const pi_s = pool_idx.slice(u32);
        const pw_s = pool_w.slice(f32);
        for (0..N_real) |a| {
            const ti = a2t_arr.items[a];
            const slot = tok_counts[ti];
            if (slot < max_tokatoms) {
                pi_s[ti * max_tokatoms + slot] = @intCast(a);
                tok_counts[ti] = slot + 1;
            }
        }
        for (0..T) |ti| {
            const cnt = tok_counts[ti];
            if (cnt > 0) {
                const inv: f32 = 1.0 / @as(f32, @floatFromInt(cnt));
                for (0..cnt) |s| pw_s[ti * max_tokatoms + s] = inv;
            }
        }

        // ---- Feature Embedding via fe.input_projs + bond.weight ----

        // 1. ATOM: [N_pad, 395] -> [N_pad, 256] -> split (128 trunk, 128 struct)
        var atom_in = try eng.allocF32(@as(usize, N_pad) * 395);
        defer atom_in.deinit();
        const ai_s = atom_in.slice(f32);
        @memset(ai_s, 0);
        for (0..N_pad) |a| {
            const row = ai_s[a * 395 ..][0..395];
            if (a < N_real) {
                const nm = ref_name_arr.items[a];
                for (0..4) |ci| {
                    const code: usize = if (nm[ci] >= 32 and nm[ci] < 96) @intCast(nm[ci] - 32) else 64;
                    row[ci * 65 + code] = 1.0;
                }
                row[260] = ref_chg_arr.items[a];
                const el: usize = @min(@as(usize, ref_elem_arr.items[a]), 128);
                row[261 + el] = 1.0;
                row[391] = 1.0; // AtomRefMask
                row[392] = ref_pos_arr.items[a][0] / 10.0; // RefPos / 10.0!
                row[393] = ref_pos_arr.items[a][1] / 10.0;
                row[394] = ref_pos_arr.items[a][2] / 10.0;
            } else {
                for (0..4) |ci| row[ci * 65 + 64] = 1.0;
                row[261 + 129] = 1.0;
            }
        }
        var atom_emb_256 = try eng.allocF32(@as(usize, N_pad) * 256);
        defer atom_emb_256.deinit();
        var atom_trunk = try eng.allocF32(@as(usize, N_pad) * c_atom);
        errdefer atom_trunk.deinit();
        var atom_struct = try eng.allocF32(@as(usize, N_pad) * c_atom);
        errdefer atom_struct.deinit();

        // 2. MSA raw features [S, T, 42] + compute MSAProfile [T, 33] & MSADeletionMean [T]
        var msa_in = try eng.allocF32(@as(usize, n_msa) * T * 42);
        defer msa_in.deinit();
        const mi_s = msa_in.slice(f32);
        @memset(mi_s, 0);
        const mm_s = msa_mask.slice(f32);
        @memset(mm_s, 1.0);

        const msa_prof = try allocator.alloc(f32, @as(usize, T) * 33);
        defer allocator.free(msa_prof);
        @memset(msa_prof, 0);
        const msa_del_mean = try allocator.alloc(f32, T);
        defer allocator.free(msa_del_mean);
        @memset(msa_del_mean, 0);
        const msa_tok_cnt = try allocator.alloc(f32, T);
        defer allocator.free(msa_tok_cnt);
        @memset(msa_tok_cnt, 0);

        for (0..n_msa) |s| {
            for (0..T) |ti| {
                const row = mi_s[(s * T + ti) * 42 ..][0..42];
                var rt: u32 = restype_list.items[ti];
                var del: f32 = 0.0;
                var src_cls: usize = 4; // NONE (query & masked cells use 4 in Chai-1)
                var valid_cell = (s == 0);
                if (s > 0) {
                    rt = 31; // gap
                    if (tok_is_prot.items[ti]) {
                        if (chain_msas) |msas| {
                            const ci = tok_chain_idx.items[ti];
                            if (ci < msas.len) {
                                if (msas[ci]) |m| {
                                    if (s < m.rows.len) {
                                        const lr = tok_local_res.items[ti];
                                        if (lr < m.rows[s].len) {
                                            rt = protCharToChaiRestype(m.rows[s][lr]);
                                            del = if (s < m.deletions.len and lr < m.deletions[s].len)
                                                @floatFromInt(m.deletions[s][lr])
                                            else
                                                0.0;
                                            src_cls = 2; // homolog (uniref/colabfold)
                                            valid_cell = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                mm_s[s * T + ti] = if (valid_cell) 1.0 else 0.0;
                // [IsPairedMSA(1) | MSADataSource(6) | MSADeletionValue(1) | MSAHasDeletion(1) | MSAOneHot(33)]
                row[0] = 0.0;
                row[1 + src_cls] = 1.0;
                row[7] = (2.0 / std.math.pi) * std.math.atan(del / 3.0);
                row[8] = if (del > 0.0) 1.0 else 0.0;
                row[9 + rt] = 1.0;

                if (valid_cell) {
                    msa_prof[ti * 33 + rt] += 1.0;
                    msa_del_mean[ti] += del;
                    msa_tok_cnt[ti] += 1.0;
                }
            }
        }
        for (0..T) |ti| {
            const den = @max(msa_tok_cnt[ti], 1.0);
            for (0..33) |k| msa_prof[ti * 33 + k] /= den;
            msa_del_mean[ti] = (2.0 / std.math.pi) * std.math.atan((msa_del_mean[ti] / den) / 3.0);
        }
        var msa_emb = try eng.allocF32(@as(usize, n_msa) * T * c_m);
        errdefer msa_emb.deinit();

        // 3. TOKEN: [T, 2638] -> [T, 384]
        var tok_in = try eng.allocF32(@as(usize, T) * 2638);
        defer tok_in.deinit();
        const ti_s = tok_in.slice(f32);
        @memset(ti_s, 0);
        for (0..T) |ti| {
            const row = ti_s[ti * 2638 ..][0..2638];
            // 0: ChainIsCropped(1) = 0
            // 1..2561: ESMEmbeddings(2560)
            @memcpy(row[1..2561], esm_host[ti * esm2.HIDDEN_DIM ..][0..esm2.HIDDEN_DIM]);
            // 2561..2563: IsDistillation(2) = one_hot(0)
            row[2561] = 1.0;
            // 2563: MSADeletionMean(1)
            row[2563] = msa_del_mean[ti];
            // 2564..2597: MSAProfile(33)
            @memcpy(row[2564..2597], msa_prof[ti * 33 ..][0..33]);
            // 2597: MissingChainContact(1) = 0
            // 2598..2631: ResidueType(33)
            row[2598 + restype_list.items[ti]] = 1.0;
            // 2631..2634: TokenBFactor(3) = one_hot(2 = mask)
            row[2631 + 2] = 1.0;
            // 2634..2638: TokenPLDDT(4) = one_hot(3 = mask)
            row[2634 + 3] = 1.0;
        }
        var tok_emb = try eng.allocF32(@as(usize, T) * c_s);
        errdefer tok_emb.deinit();

        // 4. TOKEN_PAIR: [T*T, 163] -> [T*T, 512] + bond.weight -> split (256 trunk, 256 struct)
        var tp_in = try eng.allocF32(@as(usize, T) * T * 163);
        defer tp_in.deinit();
        const tp_s = tp_in.slice(f32);
        @memset(tp_s, 0);
        for (0..T) |i| {
            for (0..T) |j| {
                const row = tp_s[(i * T + j) * 163 ..][0..163];
                // 0..6: DockingConstraintGenerator(6) = one_hot(5 = mask)
                row[5] = 1.0;
                const rel_e: i32 = @as(i32, @intCast(entity_list.items[i])) - @as(i32, @intCast(entity_list.items[j]));
                const rel_s: i32 = @as(i32, @intCast(sym_list.items[i])) - @as(i32, @intCast(sym_list.items[j]));
                const same_chain = (asym_list.items[i] == asym_list.items[j]);
                const rc: usize = if (rel_e != 0) 5 else @intCast(std.math.clamp(rel_s + 2, 0, 4));
                const re: usize = @intCast(std.math.clamp(rel_e + 1, 0, 2));
                const rel_ri: i32 = @as(i32, @intCast(res_idx_list.items[i])) - @as(i32, @intCast(res_idx_list.items[j]));
                const rsep: usize = if (same_chain) @intCast(std.math.clamp(rel_ri + 33, 0, 65)) else 66;
                const rel_ti: i32 = @as(i32, @intCast(tok_idx_list.items[i])) - @as(i32, @intCast(tok_idx_list.items[j]));
                const rtok: usize = if (same_chain and rel_ri == 0) @intCast(std.math.clamp(rel_ti + 32, 0, 65)) else 66;
                row[6 + rc] = 1.0; // RelativeChain (6)
                row[12 + re] = 1.0; // RelativeEntity (3)
                row[15 + rsep] = 1.0; // RelativeSequenceSeparation (67)
                row[82 + rtok] = 1.0; // RelativeTokenSeparation (67)
                row[149 + 6] = 1.0; // TokenDistanceRestraint masked (7)
                row[156 + 6] = 1.0; // TokenPairPocketRestraint masked (7)
            }
        }
        var tp_emb_512 = try eng.allocF32(@as(usize, T) * T * 512);
        defer tp_emb_512.deinit();
        var tp_trunk = try eng.allocF32(@as(usize, T) * T * c_z);
        errdefer tp_trunk.deinit();
        var tp_struct = try eng.allocF32(@as(usize, T) * T * c_z);
        errdefer tp_struct.deinit();

        // Execute all feature projections on GPU and wait before freeing staging buffers
        var cb = try eng.dev.commandBuffer(&eng.diag);
        {
            var enc = try cb.encoder(&eng.diag);
            eng.linear(&enc, atom_in, model.fe_atom, atom_emb_256, N_pad);
            eng.copyCols(&enc, atom_emb_256, atom_trunk, N_pad, c_atom, 256, 0, c_atom, 0);
            eng.copyCols(&enc, atom_emb_256, atom_struct, N_pad, c_atom, 256, c_atom, c_atom, 0);
            eng.linear(&enc, tok_in, model.fe_token, tok_emb, T);
            eng.linear(&enc, tp_in, model.fe_token_pair, tp_emb_512, T * T);
            eng.copyCols(&enc, tp_emb_512, tp_trunk, T * T, c_z, 512, 0, c_z, 0);
            eng.copyCols(&enc, tp_emb_512, tp_struct, T * T, c_z, 512, c_z, c_z, 0);
            eng.linear(&enc, msa_in, model.fe_msa, msa_emb, n_msa * T);
            enc.end();
        }
        cb.commit();
        try cb.wait(&eng.diag);

        // Add declared ligand covalent bond embeddings on CPU (sparse, exact)
        if (bond_pairs.items.len > 0) {
            const tpt_s = tp_trunk.slice(f32);
            const tps_s = tp_struct.slice(f32);
            for (bond_pairs.items) |bp| {
                const ij = @as(usize, bp[0]) * T + bp[1];
                for (0..c_z) |c| {
                    tpt_s[ij * c_z + c] += model.bond_w_host[c];
                    tps_s[ij * c_z + c] += model.bond_w_host[c_z + c];
                }
            }
        }

        return .{
            .allocator = allocator,
            .n_tokens = T,
            .n_atoms_real = N_real,
            .n_atoms_pad = N_pad,
            .n_msa = n_msa,
            .atom_trunk = atom_trunk,
            .atom_struct = atom_struct,
            .tok_emb = tok_emb,
            .tp_trunk = tp_trunk,
            .tp_struct = tp_struct,
            .msa_emb = msa_emb,
            .ref_pos = ref_pos,
            .atom_mask = atom_mask,
            .atom_uid = atom_uid,
            .atom_to_token = atom_to_token,
            .atom_within_token = atom_within_token,
            .pool_idx = pool_idx,
            .pool_w = pool_w,
            .msa_mask = msa_mask,
            .esm_emb_host = esm_host,
            .rep_atom_idx = try rep_atom_list.toOwnedSlice(allocator),
            .token_asym_id = try asym_list.toOwnedSlice(allocator),
            .atom_records = try records.toOwnedSlice(allocator),
        };
    }
};

// ---- Output / Intermediate Structs ----

pub const TrunkOut = struct {
    s_init: metal.Buffer, // [T, 384]
    s_struct_init: metal.Buffer, // [T, 384]
    z_init: metal.Buffer, // [T*T, 256]
    s_trunk: metal.Buffer, // [T, 384]
    z_trunk: metal.Buffer, // [T*T, 256]

    pub fn deinit(self: *TrunkOut) void {
        self.s_init.deinit();
        self.s_struct_init.deinit();
        self.z_init.deinit();
        self.s_trunk.deinit();
        self.z_trunk.deinit();
    }
};

pub const DiffPrep = struct {
    pair_z: metal.Buffer, // [T*T, 256]
    s_base: metal.Buffer, // [T, 384]
    a_base: metal.Buffer, // [N_pad, 128]
    cond_enc: metal.Buffer, // [N_pad, 128]
    cond_dec: metal.Buffer, // [N_pad, 128]
    ap_enc: metal.Buffer, // [N_pad*128, 16]
    enc_bias: metal.Buffer, // [N_pad*128, 12]
    dec_bias: metal.Buffer, // [N_pad*128, 12]
    diff_pb: [n_diff_blocks]metal.Buffer, // each [T*T, 16]

    pub fn deinit(self: *DiffPrep) void {
        self.pair_z.deinit();
        self.s_base.deinit();
        self.a_base.deinit();
        self.cond_enc.deinit();
        self.cond_dec.deinit();
        self.ap_enc.deinit();
        self.enc_bias.deinit();
        self.dec_bias.deinit();
        for (&self.diff_pb) |*b| b.deinit();
    }
};

pub const ConfidenceResult = struct {
    allocator: Allocator,
    plddt_atom: []f32, // [N_real] in [0, 100]
    pae_logits: []f32, // [T*T*64]
    mean_plddt: f32,
    ptm: f32,
    iptm: f32,
    ipsae: f32 = 0.0,
    pdockq: f32 = 0.0,
    pdockq2: f32 = 0.0,
    lis: f32 = 0.0,

    pub fn deinit(self: *ConfidenceResult) void {
        self.allocator.free(self.plddt_atom);
        self.allocator.free(self.pae_logits);
    }
};

// ---- Main Chai-1 Model ----

pub const Model = struct {
    allocator: Allocator,

    // Feature embedding
    fe_atom: gpu.Linear, // [256, 395] + bias
    fe_ap_trunk_w: metal.Buffer, // [16, 14]
    fe_ap_trunk_b: metal.Buffer, // [16]
    fe_ap_struct_w: metal.Buffer, // [16, 14]
    fe_ap_struct_b: metal.Buffer, // [16]
    fe_token: gpu.Linear, // [384, 2638] + bias
    fe_token_pair: gpu.Linear, // [512, 163] + bias
    fe_msa: gpu.Linear, // [64, 42] + bias
    bond_w_host: []f32, // [512]

    // TokenEmbedder
    tok_to_atom_cond: gpu.Linear, // [128, 128]
    tok_pair_upd: PairUpdateBlockW,
    tok_atom_tr: AtomTransformerW,
    tok_to_token_single: gpu.Linear, // [384, 128]
    tok_single_proj_trunk: gpu.Linear, // [384, 768]
    tok_single_proj_struct: gpu.Linear, // [384, 768]
    tok_outer_sum_proj: gpu.Linear, // [512, 384]
    tok_pair_proj_trunk: gpu.Linear, // [256, 256]

    // Trunk
    rec_s_ln: LayerNormW,
    rec_s_lin: gpu.Linear, // [384, 384]
    rec_z_ln: LayerNormW,
    rec_z_lin: gpu.Linear, // [256, 256]
    msa_s2m: gpu.Linear, // [64, 384]
    msa_blocks: [n_msa_blocks]MsaBlockW,
    trunk_blocks: []PairformerBlockW, // 48

    // Diffusion
    dc_tp_ln: LayerNormW, // 512
    dc_tp_lin: gpu.Linear, // [256, 512]
    dc_pair_tr1: TransitionW,
    dc_pair_tr2: TransitionW,
    dc_pair_ln: LayerNormW, // 256
    dc_ts_ln: LayerNormW, // 768
    dc_ts_lin: gpu.Linear, // [384, 768]
    dc_fourier_w: []f32, // [256]
    dc_fourier_b: []f32, // [256]
    dc_fourier_ln: LayerNormW, // 256
    dc_fourier_lin: gpu.Linear, // [384, 256]
    dc_single_tr1: TransitionW,
    dc_single_tr2: TransitionW,
    dc_single_ln: LayerNormW, // 384

    diff_enc_to_atom_cond: gpu.Linear, // [128, 128]
    diff_enc_t2a_ln: LayerNormW, // 384
    diff_enc_t2a_lin: gpu.Linear, // [128, 384]
    diff_enc_prev_pos: gpu.Linear, // [128, 3]
    diff_enc_tp2ap_ln: LayerNormW, // 256
    diff_enc_tp2ap_lin: gpu.Linear, // [16, 256]
    diff_enc_pair_upd: PairUpdateBlockW,
    diff_enc_atom_tr: AtomTransformerW,
    diff_enc_to_tok: gpu.Linear, // [768, 128]
    diff_cond_to_tok: gpu.Linear, // [768, 384]
    diff_blocks: [n_diff_blocks]DiffBlockW,
    diff_post_attn_ln: LayerNormW, // 768
    diff_post_cond_ln: LayerNormW, // 128
    diff_dec_tok2atom: gpu.Linear, // [128, 768]
    diff_dec_atom_tr: AtomTransformerW,
    diff_dec_pos_ln: LayerNormW, // 128
    diff_dec_pos_lin: gpu.Linear, // [3, 128]

    // ConfidenceHead
    conf_s2p: gpu.Linear, // [512, 384]
    conf_dist_bins: []f32, // [15]
    conf_dist_proj: gpu.Linear, // [256, 16]
    conf_blocks: [n_conf_blocks]PairformerBlockW,
    conf_pae: gpu.Linear, // [64, 256]
    conf_plddt: gpu.Linear, // [1850, 384]

    pub fn load(allocator: Allocator, eng: *gpu.Engine, path: []const u8, bf16: bool) !Model {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();
        eng.beginWeightCacheStore(&store, bf16);
        errdefer eng.abortWeightCache();

        // Feature embedding
        var fe_atom = try eng.loadLinear(&store, "fe.input_projs.ATOM.0", true, bf16);
        errdefer fe_atom.deinit();
        const ap_w = try readF32Alloc(allocator, &store, "fe.input_projs.ATOM_PAIR.0.weight");
        defer allocator.free(ap_w);
        const ap_b = try readF32Alloc(allocator, &store, "fe.input_projs.ATOM_PAIR.0.bias");
        defer allocator.free(ap_b);
        var fe_ap_trunk_w = try eng.allocF32(16 * 14);
        errdefer fe_ap_trunk_w.deinit();
        var fe_ap_trunk_b = try eng.allocF32(16);
        errdefer fe_ap_trunk_b.deinit();
        var fe_ap_struct_w = try eng.allocF32(16 * 14);
        errdefer fe_ap_struct_w.deinit();
        var fe_ap_struct_b = try eng.allocF32(16);
        errdefer fe_ap_struct_b.deinit();
        @memcpy(fe_ap_trunk_w.slice(f32), ap_w[0 .. 16 * 14]);
        @memcpy(fe_ap_trunk_b.slice(f32), ap_b[0..16]);
        @memcpy(fe_ap_struct_w.slice(f32), ap_w[16 * 14 .. 32 * 14]);
        @memcpy(fe_ap_struct_b.slice(f32), ap_b[16..32]);

        var fe_token = try eng.loadLinear(&store, "fe.input_projs.TOKEN.0", true, bf16);
        errdefer fe_token.deinit();
        var fe_token_pair = try eng.loadLinear(&store, "fe.input_projs.TOKEN_PAIR.0", true, bf16);
        errdefer fe_token_pair.deinit();
        var fe_msa = try eng.loadLinear(&store, "fe.input_projs.MSA.0", true, bf16);
        errdefer fe_msa.deinit();
        const bond_w_host = try readF32Alloc(allocator, &store, "bond.weight");
        errdefer allocator.free(bond_w_host);

        // TokenEmbedder
        const tae = "tok.token_single_input_emb.atom_encoder";
        var tok_to_atom_cond = try eng.loadLinear(&store, tae ++ ".to_atom_cond", false, bf16);
        errdefer tok_to_atom_cond.deinit();
        var tok_pair_upd = try PairUpdateBlockW.load(eng, &store, tae ++ ".pair_update_block", bf16);
        errdefer tok_pair_upd.deinit();
        var tok_atom_tr = try AtomTransformerW.load(allocator, eng, &store, tae ++ ".atom_transformer.local_diffn_transformer", bf16);
        errdefer tok_atom_tr.deinit();
        var tok_to_token_single = try eng.loadLinear(&store, tae ++ ".to_token_single.0", false, bf16);
        errdefer tok_to_token_single.deinit();
        var tok_single_proj_trunk = try eng.loadLinear(&store, "tok.token_single_proj_in_trunk", false, bf16);
        errdefer tok_single_proj_trunk.deinit();
        var tok_single_proj_struct = try eng.loadLinear(&store, "tok.token_single_proj_in_structure", false, bf16);
        errdefer tok_single_proj_struct.deinit();
        var tok_outer_sum_proj = try eng.loadLinear(&store, "tok.token_single_to_token_pair_outer_sum_proj", false, bf16);
        errdefer tok_outer_sum_proj.deinit();
        var tok_pair_proj_trunk = try eng.loadLinear(&store, "tok.token_pair_proj_in_trunk", false, bf16);
        errdefer tok_pair_proj_trunk.deinit();

        // Trunk
        var rec_s_ln = try LayerNormW.load(eng, &store, "trunk.token_single_recycle_proj.0");
        errdefer rec_s_ln.deinit();
        var rec_s_lin = try eng.loadLinear(&store, "trunk.token_single_recycle_proj.1", false, bf16);
        errdefer rec_s_lin.deinit();
        var rec_z_ln = try LayerNormW.load(eng, &store, "trunk.token_pair_recycle_proj.0");
        errdefer rec_z_ln.deinit();
        var rec_z_lin = try eng.loadLinear(&store, "trunk.token_pair_recycle_proj.1", false, bf16);
        errdefer rec_z_lin.deinit();
        var msa_s2m = try eng.loadLinear(&store, "trunk.msa_module.linear_s2m", false, bf16);
        errdefer msa_s2m.deinit();

        var msa_blocks: [n_msa_blocks]MsaBlockW = undefined;
        var msa_loaded: usize = 0;
        errdefer for (0..msa_loaded) |i| msa_blocks[i].deinit();
        for (0..n_msa_blocks) |i| {
            msa_blocks[i] = try MsaBlockW.load(allocator, eng, &store, i, bf16);
            msa_loaded = i + 1;
        }

        const trunk_blocks = try allocator.alloc(PairformerBlockW, n_trunk_blocks);
        var tb_loaded: usize = 0;
        errdefer {
            for (0..tb_loaded) |i| trunk_blocks[i].deinit();
            allocator.free(trunk_blocks);
        }
        var buf: [256]u8 = undefined;
        for (0..n_trunk_blocks) |i| {
            trunk_blocks[i] = try PairformerBlockW.loadTrunk(allocator, eng, &store, try std.fmt.bufPrint(&buf, "trunk.pairformer_stack.blocks.{d}", .{i}), bf16);
            tb_loaded = i + 1;
        }

        // Diffusion Conditioning
        var dc_tp_ln = try LayerNormW.load(eng, &store, "diff.diffusion_conditioning.token_pair_proj.0");
        errdefer dc_tp_ln.deinit();
        var dc_tp_lin = try eng.loadLinear(&store, "diff.diffusion_conditioning.token_pair_proj.1", false, bf16);
        errdefer dc_tp_lin.deinit();
        var dc_pair_tr1 = try TransitionW.load(eng, &store, "diff.diffusion_conditioning.pair_trans1", bf16);
        errdefer dc_pair_tr1.deinit();
        var dc_pair_tr2 = try TransitionW.load(eng, &store, "diff.diffusion_conditioning.pair_trans2", bf16);
        errdefer dc_pair_tr2.deinit();
        var dc_pair_ln = try LayerNormW.load(eng, &store, "diff.diffusion_conditioning.pair_ln");
        errdefer dc_pair_ln.deinit();

        var dc_ts_ln = try LayerNormW.load(eng, &store, "diff.diffusion_conditioning.token_in_proj.0");
        errdefer dc_ts_ln.deinit();
        var dc_ts_lin = try eng.loadLinear(&store, "diff.diffusion_conditioning.token_in_proj.1", false, bf16);
        errdefer dc_ts_lin.deinit();
        const dc_fourier_w = try readF32Alloc(allocator, &store, "diff.diffusion_conditioning.fourier_embedding.weights");
        errdefer allocator.free(dc_fourier_w);
        const dc_fourier_b = try readF32Alloc(allocator, &store, "diff.diffusion_conditioning.fourier_embedding.bias");
        errdefer allocator.free(dc_fourier_b);
        var dc_fourier_ln = try LayerNormW.load(eng, &store, "diff.diffusion_conditioning.fourier_proj.0");
        errdefer dc_fourier_ln.deinit();
        var dc_fourier_lin = try eng.loadLinear(&store, "diff.diffusion_conditioning.fourier_proj.1", false, bf16);
        errdefer dc_fourier_lin.deinit();
        var dc_single_tr1 = try TransitionW.load(eng, &store, "diff.diffusion_conditioning.single_trans1", bf16);
        errdefer dc_single_tr1.deinit();
        var dc_single_tr2 = try TransitionW.load(eng, &store, "diff.diffusion_conditioning.single_trans2", bf16);
        errdefer dc_single_tr2.deinit();
        var dc_single_ln = try LayerNormW.load(eng, &store, "diff.diffusion_conditioning.single_ln");
        errdefer dc_single_ln.deinit();

        // Diffusion Encoder / Transformer / Decoder
        const dae = "diff.atom_attention_encoder";
        var diff_enc_to_atom_cond = try eng.loadLinear(&store, dae ++ ".to_atom_cond", false, bf16);
        errdefer diff_enc_to_atom_cond.deinit();
        var diff_enc_t2a_ln = try LayerNormW.load(eng, &store, dae ++ ".token_to_atom_single.0");
        errdefer diff_enc_t2a_ln.deinit();
        var diff_enc_t2a_lin = try eng.loadLinear(&store, dae ++ ".token_to_atom_single.1", false, bf16);
        errdefer diff_enc_t2a_lin.deinit();
        var diff_enc_prev_pos = try eng.loadLinear(&store, dae ++ ".prev_pos_embed", false, bf16);
        errdefer diff_enc_prev_pos.deinit();
        var diff_enc_tp2ap_ln = try LayerNormW.load(eng, &store, dae ++ ".token_pair_to_atom_pair.0");
        errdefer diff_enc_tp2ap_ln.deinit();
        var diff_enc_tp2ap_lin = try eng.loadLinear(&store, dae ++ ".token_pair_to_atom_pair.1", false, bf16);
        errdefer diff_enc_tp2ap_lin.deinit();
        var diff_enc_pair_upd = try PairUpdateBlockW.load(eng, &store, dae ++ ".pair_update_block", bf16);
        errdefer diff_enc_pair_upd.deinit();
        var diff_enc_atom_tr = try AtomTransformerW.load(allocator, eng, &store, dae ++ ".atom_transformer.local_diffn_transformer", bf16);
        errdefer diff_enc_atom_tr.deinit();
        var diff_enc_to_tok = try eng.loadLinear(&store, dae ++ ".to_token_single.0", false, bf16);
        errdefer diff_enc_to_tok.deinit();
        var diff_cond_to_tok = try eng.loadLinear(&store, "diff.structure_cond_to_token_structure_proj", false, bf16);
        errdefer diff_cond_to_tok.deinit();

        var diff_blocks: [n_diff_blocks]DiffBlockW = undefined;
        var db_loaded: usize = 0;
        errdefer for (0..db_loaded) |i| diff_blocks[i].deinit();
        for (0..n_diff_blocks) |i| {
            diff_blocks[i] = try DiffBlockW.load(allocator, eng, &store, i, bf16);
            db_loaded = i + 1;
        }

        var diff_post_attn_ln = try LayerNormW.load(eng, &store, "diff.post_attn_layernorm");
        errdefer diff_post_attn_ln.deinit();
        var diff_post_cond_ln = try LayerNormW.load(eng, &store, "diff.post_atom_cond_layernorm");
        errdefer diff_post_cond_ln.deinit();
        const dad = "diff.atom_attention_decoder";
        var diff_dec_tok2atom = try eng.loadLinear(&store, dad ++ ".token_to_atom", false, bf16);
        errdefer diff_dec_tok2atom.deinit();
        var diff_dec_atom_tr = try AtomTransformerW.load(allocator, eng, &store, dad ++ ".atom_transformer.local_diffn_transformer", bf16);
        errdefer diff_dec_atom_tr.deinit();
        var diff_dec_pos_ln = try LayerNormW.load(eng, &store, dad ++ ".to_pos_updates.0");
        errdefer diff_dec_pos_ln.deinit();
        var diff_dec_pos_lin = try eng.loadLinear(&store, dad ++ ".to_pos_updates.1", false, bf16);
        errdefer diff_dec_pos_lin.deinit();

        // ConfidenceHead
        var conf_s2p = try eng.loadLinear(&store, "conf.single_to_pair_proj", false, bf16);
        errdefer conf_s2p.deinit();
        const conf_dist_bins = try readF32Alloc(allocator, &store, "conf.atom_distance_v_bins");
        errdefer allocator.free(conf_dist_bins);
        var conf_dist_proj = try eng.loadLinear(&store, "conf.atom_distance_bins_projection", false, bf16);
        errdefer conf_dist_proj.deinit();
        var conf_blocks: [n_conf_blocks]PairformerBlockW = undefined;
        var cb_loaded: usize = 0;
        errdefer for (0..cb_loaded) |i| conf_blocks[i].deinit();
        for (0..n_conf_blocks) |i| {
            conf_blocks[i] = try PairformerBlockW.loadConf(allocator, eng, &store, try std.fmt.bufPrint(&buf, "conf.blocks.{d}", .{i}), bf16);
            cb_loaded = i + 1;
        }
        var conf_pae = try eng.loadLinear(&store, "conf.pae_projection", false, bf16);
        errdefer conf_pae.deinit();
        var conf_plddt = try eng.loadLinear(&store, "conf.plddt_projection", false, bf16);
        errdefer conf_plddt.deinit();

        eng.endWeightCache();
        return .{
            .allocator = allocator,
            .fe_atom = fe_atom,
            .fe_ap_trunk_w = fe_ap_trunk_w,
            .fe_ap_trunk_b = fe_ap_trunk_b,
            .fe_ap_struct_w = fe_ap_struct_w,
            .fe_ap_struct_b = fe_ap_struct_b,
            .fe_token = fe_token,
            .fe_token_pair = fe_token_pair,
            .fe_msa = fe_msa,
            .bond_w_host = bond_w_host,
            .tok_to_atom_cond = tok_to_atom_cond,
            .tok_pair_upd = tok_pair_upd,
            .tok_atom_tr = tok_atom_tr,
            .tok_to_token_single = tok_to_token_single,
            .tok_single_proj_trunk = tok_single_proj_trunk,
            .tok_single_proj_struct = tok_single_proj_struct,
            .tok_outer_sum_proj = tok_outer_sum_proj,
            .tok_pair_proj_trunk = tok_pair_proj_trunk,
            .rec_s_ln = rec_s_ln,
            .rec_s_lin = rec_s_lin,
            .rec_z_ln = rec_z_ln,
            .rec_z_lin = rec_z_lin,
            .msa_s2m = msa_s2m,
            .msa_blocks = msa_blocks,
            .trunk_blocks = trunk_blocks,
            .dc_tp_ln = dc_tp_ln,
            .dc_tp_lin = dc_tp_lin,
            .dc_pair_tr1 = dc_pair_tr1,
            .dc_pair_tr2 = dc_pair_tr2,
            .dc_pair_ln = dc_pair_ln,
            .dc_ts_ln = dc_ts_ln,
            .dc_ts_lin = dc_ts_lin,
            .dc_fourier_w = dc_fourier_w,
            .dc_fourier_b = dc_fourier_b,
            .dc_fourier_ln = dc_fourier_ln,
            .dc_fourier_lin = dc_fourier_lin,
            .dc_single_tr1 = dc_single_tr1,
            .dc_single_tr2 = dc_single_tr2,
            .dc_single_ln = dc_single_ln,
            .diff_enc_to_atom_cond = diff_enc_to_atom_cond,
            .diff_enc_t2a_ln = diff_enc_t2a_ln,
            .diff_enc_t2a_lin = diff_enc_t2a_lin,
            .diff_enc_prev_pos = diff_enc_prev_pos,
            .diff_enc_tp2ap_ln = diff_enc_tp2ap_ln,
            .diff_enc_tp2ap_lin = diff_enc_tp2ap_lin,
            .diff_enc_pair_upd = diff_enc_pair_upd,
            .diff_enc_atom_tr = diff_enc_atom_tr,
            .diff_enc_to_tok = diff_enc_to_tok,
            .diff_cond_to_tok = diff_cond_to_tok,
            .diff_blocks = diff_blocks,
            .diff_post_attn_ln = diff_post_attn_ln,
            .diff_post_cond_ln = diff_post_cond_ln,
            .diff_dec_tok2atom = diff_dec_tok2atom,
            .diff_dec_atom_tr = diff_dec_atom_tr,
            .diff_dec_pos_ln = diff_dec_pos_ln,
            .diff_dec_pos_lin = diff_dec_pos_lin,
            .conf_s2p = conf_s2p,
            .conf_dist_bins = conf_dist_bins,
            .conf_dist_proj = conf_dist_proj,
            .conf_blocks = conf_blocks,
            .conf_pae = conf_pae,
            .conf_plddt = conf_plddt,
        };
    }

    pub fn deinit(self: *Model) void {
        self.fe_atom.deinit();
        self.fe_ap_trunk_w.deinit();
        self.fe_ap_trunk_b.deinit();
        self.fe_ap_struct_w.deinit();
        self.fe_ap_struct_b.deinit();
        self.fe_token.deinit();
        self.fe_token_pair.deinit();
        self.fe_msa.deinit();
        self.allocator.free(self.bond_w_host);
        self.tok_to_atom_cond.deinit();
        self.tok_pair_upd.deinit();
        self.tok_atom_tr.deinit();
        self.tok_to_token_single.deinit();
        self.tok_single_proj_trunk.deinit();
        self.tok_single_proj_struct.deinit();
        self.tok_outer_sum_proj.deinit();
        self.tok_pair_proj_trunk.deinit();
        self.rec_s_ln.deinit();
        self.rec_s_lin.deinit();
        self.rec_z_ln.deinit();
        self.rec_z_lin.deinit();
        self.msa_s2m.deinit();
        for (&self.msa_blocks) |*b| b.deinit();
        for (self.trunk_blocks) |*b| b.deinit();
        self.allocator.free(self.trunk_blocks);
        self.dc_tp_ln.deinit();
        self.dc_tp_lin.deinit();
        self.dc_pair_tr1.deinit();
        self.dc_pair_tr2.deinit();
        self.dc_pair_ln.deinit();
        self.dc_ts_ln.deinit();
        self.dc_ts_lin.deinit();
        self.allocator.free(self.dc_fourier_w);
        self.allocator.free(self.dc_fourier_b);
        self.dc_fourier_ln.deinit();
        self.dc_fourier_lin.deinit();
        self.dc_single_tr1.deinit();
        self.dc_single_tr2.deinit();
        self.dc_single_ln.deinit();
        self.diff_enc_to_atom_cond.deinit();
        self.diff_enc_t2a_ln.deinit();
        self.diff_enc_t2a_lin.deinit();
        self.diff_enc_prev_pos.deinit();
        self.diff_enc_tp2ap_ln.deinit();
        self.diff_enc_tp2ap_lin.deinit();
        self.diff_enc_pair_upd.deinit();
        self.diff_enc_atom_tr.deinit();
        self.diff_enc_to_tok.deinit();
        self.diff_cond_to_tok.deinit();
        for (&self.diff_blocks) |*b| b.deinit();
        self.diff_post_attn_ln.deinit();
        self.diff_post_cond_ln.deinit();
        self.diff_dec_tok2atom.deinit();
        self.diff_dec_atom_tr.deinit();
        self.diff_dec_pos_ln.deinit();
        self.diff_dec_pos_lin.deinit();
        self.conf_s2p.deinit();
        self.allocator.free(self.conf_dist_bins);
        self.conf_dist_proj.deinit();
        for (&self.conf_blocks) |*b| b.deinit();
        self.conf_pae.deinit();
        self.conf_plddt.deinit();
    }

    // ---- Reusable GPU block encoders ----

    fn encodeTransition(
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        x_in: metal.Buffer,
        dst: metal.Buffer,
        w: *const TransitionW,
        rows: u32,
        dim: u32,
        xn: metal.Buffer,
        ab: metal.Buffer,
        sw: metal.Buffer,
        out_tmp: metal.Buffer,
    ) void {
        const half_d = w.lin_ab.out_dim / 2;
        eng.layerNorm(enc, x_in, w.ln.w, w.ln.b, xn, rows, dim, eps_ln);
        eng.linear(enc, xn, w.lin_ab, ab, rows);
        eng.swigluSplit(enc, ab, sw, rows, half_d);
        eng.linear(enc, sw, w.lin_out, out_tmp, rows);
        eng.addScaled(enc, dst, out_tmp, rows * dim, 1.0);
    }

    fn encodeTriMul(
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        z_in: metal.Buffer,
        z_dst: metal.Buffer,
        w: *const TriMulW,
        T: u32,
        zn: metal.Buffer,
        a: metal.Buffer,
        b: metal.Buffer,
        ga: metal.Buffer,
        gb: metal.Buffer,
        x1: metal.Buffer,
        x2: metal.Buffer,
        x1n: metal.Buffer,
        x2n: metal.Buffer,
        gout: metal.Buffer,
        tmp: metal.Buffer,
    ) void {
        const TT = T * T;
        const TTC = TT * c_z;
        eng.layerNorm(enc, z_in, w.ln_in.w, w.ln_in.b, zn, TT, c_z, eps_ln);

        // Outgoing: a1 * sig(g_a1), b1 * sig(g_b1)
        eng.linear(enc, zn, w.p_a1, a, TT);
        eng.linear(enc, zn, w.g_a1, ga, TT);
        eng.sigmoidMul(enc, ga, a, a, TTC);
        eng.linear(enc, zn, w.p_b1, b, TT);
        eng.linear(enc, zn, w.g_b1, gb, TT);
        eng.sigmoidMul(enc, gb, b, b, TTC);
        eng.triMulContract(enc, a, b, x1, T, c_z, true);
        eng.layerNorm(enc, x1, null, null, x1n, TT, c_z, eps_ln);

        // Incoming: a2 * sig(g_a2), b2 * sig(g_b2)
        eng.linear(enc, zn, w.p_a2, a, TT);
        eng.linear(enc, zn, w.g_a2, ga, TT);
        eng.sigmoidMul(enc, ga, a, a, TTC);
        eng.linear(enc, zn, w.p_b2, b, TT);
        eng.linear(enc, zn, w.g_b2, gb, TT);
        eng.sigmoidMul(enc, gb, b, b, TTC);
        eng.triMulContract(enc, a, b, x2, T, c_z, false);
        eng.layerNorm(enc, x2, null, null, x2n, TT, c_z, eps_ln);

        eng.addScaled(enc, x1n, x2n, TTC, 1.0);
        eng.linear(enc, x1n, w.lin_out, tmp, TT);
        eng.linear(enc, zn, w.g_out, gout, TT);
        eng.sigmoidMulAdd(enc, z_dst, gout, tmp, TTC);
    }

    fn encodeTriAttn(
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        z_in: metal.Buffer,
        z_dst: metal.Buffer,
        w: *const TriAttnW,
        T: u32,
        pn: metal.Buffer,
        pn_t: metal.Buffer,
        q: metal.Buffer,
        k: metal.Buffer,
        v: metal.Buffer,
        g: metal.Buffer,
        b_buf: metal.Buffer,
        o: metal.Buffer,
        tmp: metal.Buffer,
    ) void {
        const TT = T * T;
        if (w.ln) |ln_w| {
            eng.layerNorm(enc, z_in, ln_w.w, ln_w.b, pn, TT, c_z, eps_ln);
        } else {
            eng.layerNorm(enc, z_in, null, null, pn, TT, c_z, eps_ln);
        }

        // Direction 1 (starting on pn)
        eng.linear(enc, pn, w.b1, b_buf, TT);
        eng.linear(enc, pn, w.q1, q, TT);
        eng.linear(enc, pn, w.k1, k, TT);
        eng.linear(enc, pn, w.v1, v, TT);
        eng.linear(enc, pn, w.g1, g, TT);
        eng.triAttn(enc, q, k, v, g, b_buf, o, T, h_tri, d_tri, true);
        eng.linear(enc, o, w.out1, tmp, TT);
        eng.addScaled(enc, z_dst, tmp, TT * c_z, 1.0);

        // Direction 2 (starting on pn^T -> o2 untransposed, matching Chai-1!)
        eng.chaiPairTranspose(enc, pn, pn_t, T, c_z);
        eng.linear(enc, pn, w.b2, b_buf, TT);
        eng.linear(enc, pn_t, w.q2, q, TT);
        eng.linear(enc, pn_t, w.k2, k, TT);
        eng.linear(enc, pn_t, w.v2, v, TT);
        eng.linear(enc, pn_t, w.g2, g, TT);
        eng.triAttn(enc, q, k, v, g, b_buf, o, T, h_tri, d_tri, true);
        eng.linear(enc, o, w.out2, tmp, TT);
        eng.addScaled(enc, z_dst, tmp, TT * c_z, 1.0);
    }

    fn encodeApb(
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        s_in: metal.Buffer,
        z_in: metal.Buffer,
        s_dst: metal.Buffer,
        w: *const ApbW,
        T: u32,
        sn: metal.Buffer,
        zn: metal.Buffer,
        pb: metal.Buffer,
        q: metal.Buffer,
        k: metal.Buffer,
        v: metal.Buffer,
        g: metal.Buffer,
        o: metal.Buffer,
        tmp: metal.Buffer,
    ) void {
        const TT = T * T;
        eng.layerNorm(enc, s_in, w.s_ln.w, w.s_ln.b, sn, T, c_s, eps_ln);
        eng.layerNorm(enc, z_in, w.z_ln.w, w.z_ln.b, zn, TT, c_z, eps_ln);
        eng.linear(enc, zn, w.z_lin, pb, TT);

        eng.linear(enc, sn, w.w_q, q, T);
        eng.linear(enc, sn, w.w_k, k, T);
        eng.linear(enc, sn, w.w_v, v, T);
        eng.linear(enc, sn, w.w_g, g, T);
        eng.chaiAddConst(enc, g, T * c_s, 1.0); // sigmoid(g + 1.0)!
        eng.sdpaPairBiasGated(enc, q, k, v, g, pb, o, T, h_apb_trunk, d_apb_trunk, h_apb_trunk, 0);
        eng.linear(enc, o, w.w_out, tmp, T);
        eng.addScaled(enc, s_dst, tmp, T * c_s, 1.0);
    }

    /// Build atom pair buffer [N_pad * 128, 16] via pair_update_block + 2-layer MLP + bias [N_pad * 128, 12].
    fn buildAtomPairAndBias(
        eng: *gpu.Engine,
        inp: *const ChaiInput,
        cond: metal.Buffer,
        w_ap: metal.Buffer,
        b_ap: metal.Buffer,
        z_p: ?metal.Buffer,
        pu: *const PairUpdateBlockW,
        at: *const AtomTransformerW,
        out_p: metal.Buffer,
        out_bias: metal.Buffer,
    ) !void {
        const N_pad = inp.n_atoms_pad;
        const T = inp.n_tokens;
        const pairs = N_pad * w_k;

        var c_relu = try eng.allocF32(@as(usize, N_pad) * c_atom);
        defer c_relu.deinit();
        var c_q = try eng.allocF32(@as(usize, N_pad) * c_atompair);
        defer c_q.deinit();
        var c_k = try eng.allocF32(@as(usize, N_pad) * c_atompair);
        defer c_k.deinit();
        var p_h = try eng.allocF32(@as(usize, pairs) * c_atompair);
        defer p_h.deinit();
        var p_tmp = try eng.allocF32(@as(usize, pairs) * c_atompair);
        defer p_tmp.deinit();

        var cb = try eng.dev.commandBuffer(&eng.diag);
        {
            var enc = try cb.encoder(&eng.diag);
            eng.copyCols(&enc, cond, c_relu, N_pad, c_atom, c_atom, 0, c_atom, 0);
            eng.reluInplace(&enc, c_relu, N_pad * c_atom);
            eng.linear(&enc, c_relu, pu.proj_h, c_q, N_pad);
            eng.linear(&enc, c_relu, pu.proj_w, c_k, N_pad);
            eng.chaiAtomPairInit(&enc, inp.ref_pos, inp.atom_mask, inp.atom_uid, w_ap, b_ap, c_q, c_k, z_p, inp.atom_to_token, out_p, N_pad, T, c_atompair);
            // 2-layer MLP: p += mlp2(relu(mlp0(p)))
            eng.linear(&enc, out_p, pu.mlp0, p_h, pairs);
            eng.reluInplace(&enc, p_h, pairs * c_atompair);
            eng.linear(&enc, p_h, pu.mlp2, p_tmp, pairs);
            eng.addScaled(&enc, out_p, p_tmp, pairs * c_atompair, 1.0);
            // blocked_pairs2blocked_bias: LN -> [N_pad * 128, 12]
            eng.layerNorm(&enc, out_p, at.pair_ln.w, at.pair_ln.b, p_tmp, pairs, c_atompair, eps_ln);
            eng.linear(&enc, p_tmp, at.pair_bias_proj, out_bias, pairs);
            enc.end();
        }
        cb.commit();
        try cb.wait(&eng.diag);
    }

    /// Encode 3-block parallel Chai-1 AtomTransformer into `enc`. Updates `x` in place.
    fn encodeAtomTransformer(
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        x: metal.Buffer,
        cond: metal.Buffer,
        bias: metal.Buffer,
        inp: *const ChaiInput,
        at: *const AtomTransformerW,
        ss: metal.Buffer, // [N_pad, 256]
        an: metal.Buffer, // [N_pad, 128]
        q: metal.Buffer, // [N_pad, 128]
        k: metal.Buffer, // [N_pad, 128]
        v: metal.Buffer, // [N_pad, 128]
        g: metal.Buffer, // [N_pad, 128]
        o: metal.Buffer, // [N_pad, 128]
        ab: metal.Buffer, // [N_pad, 512]
        sw: metal.Buffer, // [N_pad, 256]
        tr_out: metal.Buffer, // [N_pad, 128]
    ) void {
        const N_pad = inp.n_atoms_pad;
        for (0..n_atom_blocks) |b| {
            const blk = &at.blocks[b];
            // Attention branch
            eng.linear(enc, cond, blk.attn_adaln, ss, N_pad);
            eng.chaiAdalnRaw(enc, x, ss, an, N_pad, c_atom, eps_adaln);
            eng.linear(enc, an, blk.w_q, q, N_pad);
            eng.linear(enc, an, blk.w_k, k, N_pad);
            eng.linear(enc, an, blk.w_v, v, N_pad);
            eng.linear(enc, cond, blk.gate_proj, g, N_pad);
            eng.chaiAtomWindowSdpa(enc, q, k, v, g, bias, inp.atom_mask, inp.atom_uid, o, N_pad, h_atom, d_atom, 12, @intCast(b * h_atom));

            // Transition branch (parallel on same x!)
            eng.linear(enc, cond, blk.tr_adaln, ss, N_pad);
            eng.chaiAdalnRaw(enc, x, ss, an, N_pad, c_atom, eps_adaln);
            eng.linear(enc, an, blk.tr_ab, ab, N_pad);
            eng.swigluSplit(enc, ab, sw, N_pad, 256);
            eng.linear(enc, sw, blk.tr_b, tr_out, N_pad);
            eng.linear(enc, cond, blk.tr_gate, g, N_pad);

            // x = x + sigmoid(tr_gate)*tr_out + o
            eng.sigmoidMulAdd(enc, x, g, tr_out, N_pad * c_atom);
            eng.addScaled(enc, x, o, N_pad * c_atom, 1.0);
            if (b + 1 < n_atom_blocks) {
                eng.chaiMaskRows(enc, x, inp.atom_mask, N_pad, c_atom);
            }
        }
    }

    // ---- Stage 1 + 2: TokenEmbedder + Trunk (recycled) ----

    pub fn runTrunk(self: *const Model, eng: *gpu.Engine, inp: *const ChaiInput, recycles: u32) !TrunkOut {
        const T = inp.n_tokens;
        const TT = T * T;
        const N_pad = inp.n_atoms_pad;
        const S = inp.n_msa;
        const pairs = N_pad * w_k;

        // 1. TokenEmbedder
        var a_init = try eng.allocF32(@as(usize, N_pad) * c_atom);
        defer a_init.deinit();
        var a_cond = try eng.allocF32(@as(usize, N_pad) * c_atom);
        defer a_cond.deinit();
        var p_buf = try eng.allocF32(@as(usize, pairs) * c_atompair);
        defer p_buf.deinit();
        var bias_buf = try eng.allocF32(@as(usize, pairs) * 12);
        defer bias_buf.deinit();

        {
            var cb = try eng.dev.commandBuffer(&eng.diag);
            var enc = try cb.encoder(&eng.diag);
            eng.linear(&enc, inp.atom_trunk, self.tok_to_atom_cond, a_init, N_pad);
            eng.layerNorm(&enc, a_init, null, null, a_cond, N_pad, c_atom, eps_ln);
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }
        try buildAtomPairAndBias(eng, inp, a_cond, self.fe_ap_trunk_w, self.fe_ap_trunk_b, null, &self.tok_pair_upd, &self.tok_atom_tr, p_buf, bias_buf);

        var s_init = try eng.allocF32(@as(usize, T) * c_s);
        errdefer s_init.deinit();
        var s_struct_init = try eng.allocF32(@as(usize, T) * c_s);
        errdefer s_struct_init.deinit();
        var z_init = try eng.allocF32(@as(usize, TT) * c_z);
        errdefer z_init.deinit();

        {
            var ss = try eng.allocF32(@as(usize, N_pad) * 256);
            defer ss.deinit();
            var an = try eng.allocF32(@as(usize, N_pad) * c_atom);
            defer an.deinit();
            var q = try eng.allocF32(@as(usize, N_pad) * c_atom);
            defer q.deinit();
            var k = try eng.allocF32(@as(usize, N_pad) * c_atom);
            defer k.deinit();
            var v = try eng.allocF32(@as(usize, N_pad) * c_atom);
            defer v.deinit();
            var g = try eng.allocF32(@as(usize, N_pad) * c_atom);
            defer g.deinit();
            var o = try eng.allocF32(@as(usize, N_pad) * c_atom);
            defer o.deinit();
            var ab = try eng.allocF32(@as(usize, N_pad) * 512);
            defer ab.deinit();
            var sw = try eng.allocF32(@as(usize, N_pad) * 256);
            defer sw.deinit();
            var tr_out = try eng.allocF32(@as(usize, N_pad) * c_atom);
            defer tr_out.deinit();
            var a_tok = try eng.allocF32(@as(usize, N_pad) * c_s);
            defer a_tok.deinit();
            var pooled = try eng.allocF32(@as(usize, T) * c_s);
            defer pooled.deinit();
            var s_cat = try eng.allocF32(@as(usize, T) * 768);
            defer s_cat.deinit();
            var outer_512 = try eng.allocF32(@as(usize, T) * 512);
            defer outer_512.deinit();
            var z_pre = try eng.allocF32(@as(usize, TT) * c_z);
            defer z_pre.deinit();

            var cb = try eng.dev.commandBuffer(&eng.diag);
            var enc = try cb.encoder(&eng.diag);
            encodeAtomTransformer(eng, &enc, a_init, a_cond, bias_buf, inp, &self.tok_atom_tr, ss, an, q, k, v, g, o, ab, sw, tr_out);
            eng.linear(&enc, a_init, self.tok_to_token_single, a_tok, N_pad);
            eng.reluInplace(&enc, a_tok, N_pad * c_s);
            eng.poolTokens(&enc, a_tok, inp.pool_idx, inp.pool_w, pooled, T, max_tokatoms, c_s);
            eng.copyCols(&enc, pooled, s_cat, T, c_s, c_s, 0, 768, 0);
            eng.copyCols(&enc, inp.tok_emb, s_cat, T, c_s, c_s, 0, 768, c_s);
            eng.linear(&enc, s_cat, self.tok_single_proj_trunk, s_init, T);
            eng.linear(&enc, s_cat, self.tok_single_proj_struct, s_struct_init, T);

            eng.linear(&enc, s_init, self.tok_outer_sum_proj, outer_512, T);
            eng.copyCols(&enc, inp.tp_trunk, z_pre, TT, c_z, c_z, 0, c_z, 0);
            eng.pairOuterAdd(&enc, z_pre, outer_512, T, c_z);
            eng.linear(&enc, z_pre, self.tok_pair_proj_trunk, z_init, TT);
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        // 2. Trunk Recycles (s_trunk, z_trunk start from s_init, z_init!)
        var s_trunk = try eng.allocF32(@as(usize, T) * c_s);
        errdefer s_trunk.deinit();
        var z_trunk = try eng.allocF32(@as(usize, TT) * c_z);
        errdefer z_trunk.deinit();
        @memcpy(s_trunk.slice(f32), s_init.slice(f32));
        @memcpy(z_trunk.slice(f32), z_init.slice(f32));

        // Shared trunk scratch buffers
        var s_old = try eng.allocF32(@as(usize, T) * c_s);
        defer s_old.deinit();
        var z_old = try eng.allocF32(@as(usize, TT) * c_z);
        defer z_old.deinit();
        var z_before_msa = try eng.allocF32(@as(usize, TT) * c_z);
        defer z_before_msa.deinit();
        var s_tmp = try eng.allocF32(@as(usize, T) * c_s);
        defer s_tmp.deinit();
        var z_tmp = try eng.allocF32(@as(usize, TT) * c_z);
        defer z_tmp.deinit();
        var zn = try eng.allocF32(@as(usize, TT) * c_z);
        defer zn.deinit();
        var zn_t = try eng.allocF32(@as(usize, TT) * c_z);
        defer zn_t.deinit();
        var tm_a = try eng.allocF32(@as(usize, TT) * c_z);
        defer tm_a.deinit();
        var tm_b = try eng.allocF32(@as(usize, TT) * c_z);
        defer tm_b.deinit();
        var tm_ga = try eng.allocF32(@as(usize, TT) * c_z);
        defer tm_ga.deinit();
        var tm_gb = try eng.allocF32(@as(usize, TT) * c_z);
        defer tm_gb.deinit();
        var tm_x1 = try eng.allocF32(@as(usize, TT) * c_z);
        defer tm_x1.deinit();
        var tm_x2 = try eng.allocF32(@as(usize, TT) * c_z);
        defer tm_x2.deinit();
        var tm_x1n = try eng.allocF32(@as(usize, TT) * c_z);
        defer tm_x1n.deinit();
        var tm_x2n = try eng.allocF32(@as(usize, TT) * c_z);
        defer tm_x2n.deinit();
        var tm_gout = try eng.allocF32(@as(usize, TT) * c_z);
        defer tm_gout.deinit();
        var pair_ab = try eng.allocF32(@as(usize, TT) * 2048); // MSA pair_tr uses 2048, Pairformer uses 1024
        defer pair_ab.deinit();
        var pair_sw = try eng.allocF32(@as(usize, TT) * 1024);
        defer pair_sw.deinit();
        var pb_tri = try eng.allocF32(@as(usize, TT) * 16); // reused for tri_attn(4), pwa(8), apb(16)
        defer pb_tri.deinit();

        // Single / APB scratch
        var sn = try eng.allocF32(@as(usize, T) * c_s);
        defer sn.deinit();
        var apb_q = try eng.allocF32(@as(usize, T) * c_s);
        defer apb_q.deinit();
        var apb_k = try eng.allocF32(@as(usize, T) * c_s);
        defer apb_k.deinit();
        var apb_v = try eng.allocF32(@as(usize, T) * c_s);
        defer apb_v.deinit();
        var apb_g = try eng.allocF32(@as(usize, T) * c_s);
        defer apb_g.deinit();
        var apb_o = try eng.allocF32(@as(usize, T) * c_s);
        defer apb_o.deinit();
        var s_ab = try eng.allocF32(@as(usize, T) * 1536);
        defer s_ab.deinit();
        var s_sw = try eng.allocF32(@as(usize, T) * 768);
        defer s_sw.deinit();

        // MSA scratch
        const ST = S * T;
        var m = try eng.allocF32(@as(usize, ST) * c_m);
        defer m.deinit();
        var m_old = try eng.allocF32(@as(usize, ST) * c_m);
        defer m_old.deinit();
        var mn = try eng.allocF32(@as(usize, ST) * c_m);
        defer mn.deinit();
        var m_a = try eng.allocF32(@as(usize, ST) * c_m);
        defer m_a.deinit();
        var m_b = try eng.allocF32(@as(usize, ST) * c_m);
        defer m_b.deinit();
        var opm_512 = try eng.allocF32(@as(usize, TT) * 512);
        defer opm_512.deinit();
        var opm_n = try eng.allocF32(@as(usize, TT) * 512);
        defer opm_n.deinit();
        var m_ab = try eng.allocF32(@as(usize, ST) * 512);
        defer m_ab.deinit();
        var m_sw = try eng.allocF32(@as(usize, ST) * 256);
        defer m_sw.deinit();
        var m_tmp = try eng.allocF32(@as(usize, ST) * c_m);
        defer m_tmp.deinit();
        var pwa_v = try eng.allocF32(@as(usize, ST) * 256);
        defer pwa_v.deinit();
        var pwa_g = try eng.allocF32(@as(usize, ST) * 256);
        defer pwa_g.deinit();
        var pwa_o = try eng.allocF32(@as(usize, ST) * 256);
        defer pwa_o.deinit();
        var s2m_buf = try eng.allocF32(@as(usize, T) * c_m);
        defer s2m_buf.deinit();

        const n_passes: u32 = recycles + 1;
        for (0..n_passes) |_| {
            // Recycle projection + MSA module
            {
                var cb = try eng.dev.commandBuffer(&eng.diag);
                var enc = try cb.encoder(&eng.diag);
                // z = z_init + rec_z(LN(z_prev))
                eng.layerNorm(&enc, z_trunk, self.rec_z_ln.w, self.rec_z_ln.b, zn, TT, c_z, eps_ln);
                eng.linear(&enc, zn, self.rec_z_lin, z_trunk, TT);
                eng.addScaled(&enc, z_trunk, z_init, TT * c_z, 1.0);
                // s = s_init + rec_s(LN(s_prev))
                eng.layerNorm(&enc, s_trunk, self.rec_s_ln.w, self.rec_s_ln.b, sn, T, c_s, eps_ln);
                eng.linear(&enc, sn, self.rec_s_lin, s_trunk, T);
                eng.addScaled(&enc, s_trunk, s_init, T * c_s, 1.0);

                // Save z_before_msa for Chai-1's outer residual!
                eng.copyCols(&enc, z_trunk, z_before_msa, TT, c_z, c_z, 0, c_z, 0);

                // m = msa_emb + linear_s2m(s)
                eng.copyCols(&enc, inp.msa_emb, m, ST, c_m, c_m, 0, c_m, 0);
                eng.linear(&enc, s_trunk, self.msa_s2m, s2m_buf, T);
                eng.addBroadcastRows(&enc, m, s2m_buf, ST, c_m, T);

                for (0..n_msa_blocks) |b| {
                    const mb = &self.msa_blocks[b];
                    // 1. OPM (8-head 8x8 -> 512 -> LN(eps=0.1) -> linear_out)
                    eng.layerNorm(&enc, m, null, null, mn, ST, c_m, eps_ln);
                    eng.chaiMaskRows(&enc, mn, inp.msa_mask, ST, c_m);
                    eng.linear(&enc, mn, mb.opm_a, m_a, ST);
                    eng.linear(&enc, mn, mb.opm_b, m_b, ST);
                    eng.chaiOpm8Head(&enc, m_a, m_b, opm_512, S, T);
                    eng.layerNorm(&enc, opm_512, mb.opm_ln.w, mb.opm_ln.b, opm_n, TT, 512, eps_adaln);
                    eng.linear(&enc, opm_n, mb.opm_out, z_tmp, TT);
                    eng.addScaled(&enc, z_trunk, z_tmp, TT * c_z, 1.0);

                    // 2. MSA transition + PWA (parallel on m, using updated z_trunk)
                    if (mb.has_msa_upd) {
                        eng.copyCols(&enc, m, m_old, ST, c_m, c_m, 0, c_m, 0);
                        encodeTransition(eng, &enc, m_old, m, &mb.msa_tr, ST, c_m, mn, m_ab, m_sw, m_tmp);
                        eng.layerNorm(&enc, z_trunk, mb.pwa_ln_z.w, mb.pwa_ln_z.b, zn, TT, c_z, eps_ln);
                        eng.linear(&enc, zn, mb.pwa_z2b, pb_tri, TT);
                        eng.pairSoftmaxJ(&enc, pb_tri, T, 8);
                        eng.layerNorm(&enc, m_old, mb.pwa_ln_m.w, mb.pwa_ln_m.b, mn, ST, c_m, eps_ln);
                        eng.linear(&enc, mn, mb.pwa_v, pwa_v, ST);
                        eng.chaiMaskRows(&enc, pwa_v, inp.msa_mask, ST, 256);
                        eng.linear(&enc, mn, mb.pwa_g, pwa_g, ST);
                        eng.msaPairAvg(&enc, pwa_v, pwa_g, pb_tri, pwa_o, S, T, 8, 32);
                        eng.linear(&enc, pwa_o, mb.pwa_out, m_tmp, ST);
                        eng.addScaled(&enc, m, m_tmp, ST * c_m, 1.0);
                    }

                    // 3. Pair update: tri_mul + pair_transition parallel, THEN tri_attn sequential!
                    eng.copyCols(&enc, z_trunk, z_old, TT, c_z, c_z, 0, c_z, 0);
                    encodeTriMul(eng, &enc, z_old, z_trunk, &mb.tri_mul, T, zn, tm_a, tm_b, tm_ga, tm_gb, tm_x1, tm_x2, tm_x1n, tm_x2n, tm_gout, z_tmp);
                    encodeTransition(eng, &enc, z_old, z_trunk, &mb.pair_tr, TT, c_z, zn, pair_ab, pair_sw, z_tmp);

                    eng.copyCols(&enc, z_trunk, z_old, TT, c_z, c_z, 0, c_z, 0);
                    encodeTriAttn(eng, &enc, z_old, z_trunk, &mb.tri_attn, T, zn, zn_t, tm_a, tm_b, tm_ga, tm_gb, pb_tri, tm_x1, z_tmp);
                }

                // Chai-1 outer MSA residual: z = z_before_msa + z
                eng.addScaled(&enc, z_trunk, z_before_msa, TT * c_z, 1.0);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }

            // 48-block PairformerStack (commit every 6 blocks)
            var b_idx: usize = 0;
            while (b_idx < n_trunk_blocks) {
                const b_end = @min(b_idx + 6, n_trunk_blocks);
                var cb = try eng.dev.commandBuffer(&eng.diag);
                var enc = try cb.encoder(&eng.diag);
                for (b_idx..b_end) |bi| {
                    const blk = &self.trunk_blocks[bi];
                    eng.copyCols(&enc, z_trunk, z_old, TT, c_z, c_z, 0, c_z, 0);
                    eng.copyCols(&enc, s_trunk, s_old, T, c_s, c_s, 0, c_s, 0);

                    encodeTriMul(eng, &enc, z_old, z_trunk, &blk.tri_mul, T, zn, tm_a, tm_b, tm_ga, tm_gb, tm_x1, tm_x2, tm_x1n, tm_x2n, tm_gout, z_tmp);
                    encodeTriAttn(eng, &enc, z_old, z_trunk, &blk.tri_attn, T, zn, zn_t, tm_a, tm_b, tm_ga, tm_gb, pb_tri, tm_x1, z_tmp);
                    encodeTransition(eng, &enc, z_old, z_trunk, &blk.trans_pair, TT, c_z, zn, pair_ab, pair_sw, z_tmp);

                    encodeApb(eng, &enc, s_old, z_old, s_trunk, &blk.apb, T, sn, zn, pb_tri, apb_q, apb_k, apb_v, apb_g, apb_o, s_tmp);
                    encodeTransition(eng, &enc, s_old, s_trunk, &blk.trans_single, T, c_s, sn, s_ab, s_sw, s_tmp);
                }
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
                b_idx = b_end;
            }
        }

        return .{
            .s_init = s_init,
            .s_struct_init = s_struct_init,
            .z_init = z_init,
            .s_trunk = s_trunk,
            .z_trunk = z_trunk,
        };
    }

    // ---- Stage 3: Diffusion Precomputation & Single Denoise Step ----

    pub fn prepareDiffusion(self: *const Model, eng: *gpu.Engine, inp: *const ChaiInput, trunk: *const TrunkOut) !DiffPrep {
        const T = inp.n_tokens;
        const TT = T * T;
        const N_pad = inp.n_atoms_pad;
        const pairs = N_pad * w_k;

        var pair_z = try eng.allocF32(@as(usize, TT) * c_z);
        errdefer pair_z.deinit();
        var s_base = try eng.allocF32(@as(usize, T) * c_s);
        errdefer s_base.deinit();
        var a_base = try eng.allocF32(@as(usize, N_pad) * c_atom);
        errdefer a_base.deinit();
        var cond_enc = try eng.allocF32(@as(usize, N_pad) * c_atom);
        errdefer cond_enc.deinit();
        var cond_dec = try eng.allocF32(@as(usize, N_pad) * c_atom);
        errdefer cond_dec.deinit();
        var ap_enc = try eng.allocF32(@as(usize, pairs) * c_atompair);
        errdefer ap_enc.deinit();
        var enc_bias = try eng.allocF32(@as(usize, pairs) * 12);
        errdefer enc_bias.deinit();
        var dec_bias = try eng.allocF32(@as(usize, pairs) * 12);
        errdefer dec_bias.deinit();
        var diff_pb: [n_diff_blocks]metal.Buffer = undefined;
        var pb_alloc: usize = 0;
        errdefer for (0..pb_alloc) |i| diff_pb[i].deinit();
        for (0..n_diff_blocks) |i| {
            diff_pb[i] = try eng.allocF32(@as(usize, TT) * h_apb_diff);
            pb_alloc = i + 1;
        }

        var z_p = try eng.allocF32(@as(usize, TT) * c_atompair);
        defer z_p.deinit();

        {
            var tp_cat = try eng.allocF32(@as(usize, TT) * 512);
            defer tp_cat.deinit();
            var tp_cat_n = try eng.allocF32(@as(usize, TT) * 512);
            defer tp_cat_n.deinit();
            var p0 = try eng.allocF32(@as(usize, TT) * c_z);
            defer p0.deinit();
            var pn = try eng.allocF32(@as(usize, TT) * c_z);
            defer pn.deinit();
            var p_ab = try eng.allocF32(@as(usize, TT) * 1024);
            defer p_ab.deinit();
            var p_sw = try eng.allocF32(@as(usize, TT) * 512);
            defer p_sw.deinit();
            var p_tmp = try eng.allocF32(@as(usize, TT) * c_z);
            defer p_tmp.deinit();

            var s_cat = try eng.allocF32(@as(usize, T) * 768);
            defer s_cat.deinit();
            var s_cat_n = try eng.allocF32(@as(usize, T) * 768);
            defer s_cat_n.deinit();
            var sn = try eng.allocF32(@as(usize, T) * c_s);
            defer sn.deinit();
            var t2a = try eng.allocF32(@as(usize, T) * c_atom);
            defer t2a.deinit();
            var a_t2a = try eng.allocF32(@as(usize, N_pad) * c_atom);
            defer a_t2a.deinit();

            var cb = try eng.dev.commandBuffer(&eng.diag);
            var enc = try cb.encoder(&eng.diag);

            // Pair conditioning: [z_trunk | tp_struct] -> LN -> lin -> trans1 -> trans2 -> pair_ln
            eng.copyCols(&enc, trunk.z_trunk, tp_cat, TT, c_z, c_z, 0, 512, 0);
            eng.copyCols(&enc, inp.tp_struct, tp_cat, TT, c_z, c_z, 0, 512, c_z);
            eng.layerNorm(&enc, tp_cat, self.dc_tp_ln.w, self.dc_tp_ln.b, tp_cat_n, TT, 512, eps_ln);
            eng.linear(&enc, tp_cat_n, self.dc_tp_lin, p0, TT);
            encodeTransition(eng, &enc, p0, p0, &self.dc_pair_tr1, TT, c_z, pn, p_ab, p_sw, p_tmp);
            encodeTransition(eng, &enc, p0, p0, &self.dc_pair_tr2, TT, c_z, pn, p_ab, p_sw, p_tmp);
            eng.layerNorm(&enc, p0, self.dc_pair_ln.w, self.dc_pair_ln.b, pair_z, TT, c_z, eps_ln);

            // Precompute all 16 DiffusionTransformer pair biases!
            for (0..n_diff_blocks) |b| {
                eng.layerNorm(&enc, pair_z, self.diff_blocks[b].pair_ln.w, self.diff_blocks[b].pair_ln.b, pn, TT, c_z, eps_ln);
                eng.linear(&enc, pn, self.diff_blocks[b].pair_lin, diff_pb[b], TT);
            }

            // Single base: [s_struct_init | s_trunk] -> LN -> lin
            eng.copyCols(&enc, trunk.s_struct_init, s_cat, T, c_s, c_s, 0, 768, 0);
            eng.copyCols(&enc, trunk.s_trunk, s_cat, T, c_s, c_s, 0, 768, c_s);
            eng.layerNorm(&enc, s_cat, self.dc_ts_ln.w, self.dc_ts_ln.b, s_cat_n, T, 768, eps_ln);
            eng.linear(&enc, s_cat_n, self.dc_ts_lin, s_base, T);

            // Atom conditioning
            eng.linear(&enc, inp.atom_struct, self.diff_enc_to_atom_cond, a_base, N_pad);
            eng.layerNorm(&enc, trunk.s_trunk, self.diff_enc_t2a_ln.w, self.diff_enc_t2a_ln.b, sn, T, c_s, eps_ln);
            eng.linear(&enc, sn, self.diff_enc_t2a_lin, t2a, T);
            eng.gatherRows(&enc, t2a, inp.atom_to_token, a_t2a, N_pad, c_atom);
            eng.addScaled(&enc, a_t2a, a_base, N_pad * c_atom, 1.0);
            eng.layerNorm(&enc, a_t2a, null, null, cond_enc, N_pad, c_atom, eps_ln);
            eng.layerNorm(&enc, cond_enc, self.diff_post_cond_ln.w, self.diff_post_cond_ln.b, cond_dec, N_pad, c_atom, eps_ln);

            // token_pair_to_atom_pair
            eng.layerNorm(&enc, pair_z, self.diff_enc_tp2ap_ln.w, self.diff_enc_tp2ap_ln.b, pn, TT, c_z, eps_ln);
            eng.linear(&enc, pn, self.diff_enc_tp2ap_lin, z_p, TT);

            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        // Build ap_enc + enc_bias
        try buildAtomPairAndBias(eng, inp, cond_enc, self.fe_ap_struct_w, self.fe_ap_struct_b, z_p, &self.diff_enc_pair_upd, &self.diff_enc_atom_tr, ap_enc, enc_bias);

        // Precompute dec_bias from ap_enc
        {
            var p_tmp = try eng.allocF32(@as(usize, pairs) * c_atompair);
            defer p_tmp.deinit();
            var cb = try eng.dev.commandBuffer(&eng.diag);
            var enc = try cb.encoder(&eng.diag);
            eng.layerNorm(&enc, ap_enc, self.diff_dec_atom_tr.pair_ln.w, self.diff_dec_atom_tr.pair_ln.b, p_tmp, pairs, c_atompair, eps_ln);
            eng.linear(&enc, p_tmp, self.diff_dec_atom_tr.pair_bias_proj, dec_bias, pairs);
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        return .{
            .pair_z = pair_z,
            .s_base = s_base,
            .a_base = a_base,
            .cond_enc = cond_enc,
            .cond_dec = cond_dec,
            .ap_enc = ap_enc,
            .enc_bias = enc_bias,
            .dec_bias = dec_bias,
            .diff_pb = diff_pb,
        };
    }

    const DiffScratch = struct {
        f_cos: metal.Buffer, // [256]
        f_n: metal.Buffer, // [256]
        f_proj: metal.Buffer, // [384]
        single_s: metal.Buffer, // [T, 384]
        s0: metal.Buffer, // [T, 384]
        sn: metal.Buffer, // [T, 384]
        s_ab: metal.Buffer, // [T, 1536]
        s_sw: metal.Buffer, // [T, 768]
        s_tmp: metal.Buffer, // [T, 384]
        r_noisy: metal.Buffer, // [N_pad, 3]
        q_enc: metal.Buffer, // [N_pad, 128]
        q_dec: metal.Buffer, // [N_pad, 128]
        a_ss: metal.Buffer, // [N_pad, 256]
        a_n: metal.Buffer, // [N_pad, 128]
        a_q: metal.Buffer, // [N_pad, 128]
        a_k: metal.Buffer, // [N_pad, 128]
        a_v: metal.Buffer, // [N_pad, 128]
        a_g: metal.Buffer, // [N_pad, 128]
        a_o: metal.Buffer, // [N_pad, 128]
        a_ab: metal.Buffer, // [N_pad, 512]
        a_sw: metal.Buffer, // [N_pad, 256]
        a_tr: metal.Buffer, // [N_pad, 128]
        a_tok: metal.Buffer, // [N_pad, 768]
        tok_a: metal.Buffer, // [T, 768]
        tok_a_old: metal.Buffer, // [T, 768]
        tok_ss: metal.Buffer, // [T, 1536]
        tok_an: metal.Buffer, // [T, 768]
        tok_q: metal.Buffer, // [T, 768]
        tok_k: metal.Buffer, // [T, 768]
        tok_v: metal.Buffer, // [T, 768]
        tok_o: metal.Buffer, // [T, 768]
        tok_g: metal.Buffer, // [T, 768]
        tok_tmp: metal.Buffer, // [T, 768]
        tok_ab: metal.Buffer, // [T, 3072]
        tok_sw: metal.Buffer, // [T, 1536]
        dec_t2a: metal.Buffer, // [T, 128]
        r_upd: metal.Buffer, // [N_pad, 3]
        cuda_graph: metal.CudaGraphSlot = .{},

        fn init(eng: *gpu.Engine, T: u32, N_pad: u32) !DiffScratch {
            return .{
                .f_cos = try eng.allocF32(256),
                .f_n = try eng.allocF32(256),
                .f_proj = try eng.allocF32(c_s),
                .single_s = try eng.allocF32(@as(usize, T) * c_s),
                .s0 = try eng.allocF32(@as(usize, T) * c_s),
                .sn = try eng.allocF32(@as(usize, T) * c_s),
                .s_ab = try eng.allocF32(@as(usize, T) * 1536),
                .s_sw = try eng.allocF32(@as(usize, T) * 768),
                .s_tmp = try eng.allocF32(@as(usize, T) * c_s),
                .r_noisy = try eng.allocF32(@as(usize, N_pad) * 3),
                .q_enc = try eng.allocF32(@as(usize, N_pad) * c_atom),
                .q_dec = try eng.allocF32(@as(usize, N_pad) * c_atom),
                .a_ss = try eng.allocF32(@as(usize, N_pad) * 256),
                .a_n = try eng.allocF32(@as(usize, N_pad) * c_atom),
                .a_q = try eng.allocF32(@as(usize, N_pad) * c_atom),
                .a_k = try eng.allocF32(@as(usize, N_pad) * c_atom),
                .a_v = try eng.allocF32(@as(usize, N_pad) * c_atom),
                .a_g = try eng.allocF32(@as(usize, N_pad) * c_atom),
                .a_o = try eng.allocF32(@as(usize, N_pad) * c_atom),
                .a_ab = try eng.allocF32(@as(usize, N_pad) * 512),
                .a_sw = try eng.allocF32(@as(usize, N_pad) * 256),
                .a_tr = try eng.allocF32(@as(usize, N_pad) * c_atom),
                .a_tok = try eng.allocF32(@as(usize, N_pad) * c_a),
                .tok_a = try eng.allocF32(@as(usize, T) * c_a),
                .tok_a_old = try eng.allocF32(@as(usize, T) * c_a),
                .tok_ss = try eng.allocF32(@as(usize, T) * 1536),
                .tok_an = try eng.allocF32(@as(usize, T) * c_a),
                .tok_q = try eng.allocF32(@as(usize, T) * c_a),
                .tok_k = try eng.allocF32(@as(usize, T) * c_a),
                .tok_v = try eng.allocF32(@as(usize, T) * c_a),
                .tok_o = try eng.allocF32(@as(usize, T) * c_a),
                .tok_g = try eng.allocF32(@as(usize, T) * c_a),
                .tok_tmp = try eng.allocF32(@as(usize, T) * c_a),
                .tok_ab = try eng.allocF32(@as(usize, T) * 3072),
                .tok_sw = try eng.allocF32(@as(usize, T) * 1536),
                .dec_t2a = try eng.allocF32(@as(usize, T) * c_atom),
                .r_upd = try eng.allocF32(@as(usize, N_pad) * 3),
            };
        }

        fn deinit(self: *DiffScratch) void {
            self.f_cos.deinit();
            self.f_n.deinit();
            self.f_proj.deinit();
            self.single_s.deinit();
            self.s0.deinit();
            self.sn.deinit();
            self.s_ab.deinit();
            self.s_sw.deinit();
            self.s_tmp.deinit();
            self.r_noisy.deinit();
            self.q_enc.deinit();
            self.q_dec.deinit();
            self.a_ss.deinit();
            self.a_n.deinit();
            self.a_q.deinit();
            self.a_k.deinit();
            self.a_v.deinit();
            self.a_g.deinit();
            self.a_o.deinit();
            self.a_ab.deinit();
            self.a_sw.deinit();
            self.a_tr.deinit();
            self.a_tok.deinit();
            self.tok_a.deinit();
            self.tok_a_old.deinit();
            self.tok_ss.deinit();
            self.tok_an.deinit();
            self.tok_q.deinit();
            self.tok_k.deinit();
            self.tok_v.deinit();
            self.tok_o.deinit();
            self.tok_g.deinit();
            self.tok_tmp.deinit();
            self.tok_ab.deinit();
            self.tok_sw.deinit();
            self.dec_t2a.deinit();
            self.r_upd.deinit();
            self.cuda_graph.deinit();
        }
    };

    fn encodeDenoiseStep(
        self: *const Model,
        eng: *gpu.Engine,
        enc: *const metal.Encoder,
        inp: *const ChaiInput,
        prep: *const DiffPrep,
        sc: *const DiffScratch,
    ) void {
        const T = inp.n_tokens;
        const N_pad = inp.n_atoms_pad;

        // Single conditioning
        eng.layerNorm(enc, sc.f_cos, self.dc_fourier_ln.w, self.dc_fourier_ln.b, sc.f_n, 1, 256, eps_ln);
        eng.linear(enc, sc.f_n, self.dc_fourier_lin, sc.f_proj, 1);
        eng.copyCols(enc, prep.s_base, sc.s0, T, c_s, c_s, 0, c_s, 0);
        eng.addBroadcastRows(enc, sc.s0, sc.f_proj, T, c_s, 1);
        encodeTransition(eng, enc, sc.s0, sc.s0, &self.dc_single_tr1, T, c_s, sc.sn, sc.s_ab, sc.s_sw, sc.s_tmp);
        encodeTransition(eng, enc, sc.s0, sc.s0, &self.dc_single_tr2, T, c_s, sc.sn, sc.s_ab, sc.s_sw, sc.s_tmp);
        eng.layerNorm(enc, sc.s0, self.dc_single_ln.w, self.dc_single_ln.b, sc.single_s, T, c_s, eps_ln);

        // AtomAttentionEncoder
        eng.linear(enc, sc.r_noisy, self.diff_enc_prev_pos, sc.q_enc, N_pad);
        eng.addScaled(enc, sc.q_enc, prep.a_base, N_pad * c_atom, 1.0);
        encodeAtomTransformer(eng, enc, sc.q_enc, prep.cond_enc, prep.enc_bias, inp, &self.diff_enc_atom_tr, sc.a_ss, sc.a_n, sc.a_q, sc.a_k, sc.a_v, sc.a_g, sc.a_o, sc.a_ab, sc.a_sw, sc.a_tr);
        eng.linear(enc, sc.q_enc, self.diff_enc_to_tok, sc.a_tok, N_pad);
        eng.reluInplace(enc, sc.a_tok, N_pad * c_a);
        eng.poolTokens(enc, sc.a_tok, inp.pool_idx, inp.pool_w, sc.tok_a, T, max_tokatoms, c_a);
        eng.linear(enc, sc.single_s, self.diff_cond_to_tok, sc.tok_tmp, T);
        eng.addScaled(enc, sc.tok_a, sc.tok_tmp, T * c_a, 1.0);

        // 16-block DiffusionTransformer
        for (0..n_diff_blocks) |b| {
            const blk = &self.diff_blocks[b];
            eng.copyCols(enc, sc.tok_a, sc.tok_a_old, T, c_a, c_a, 0, c_a, 0);

            // Attention branch
            eng.linear(enc, sc.single_s, blk.norm_in, sc.tok_ss, T);
            eng.chaiAdalnRaw(enc, sc.tok_a_old, sc.tok_ss, sc.tok_an, T, c_a, eps_adaln);
            eng.linear(enc, sc.tok_an, blk.w_q, sc.tok_q, T);
            eng.linear(enc, sc.tok_an, blk.w_k, sc.tok_k, T);
            eng.linear(enc, sc.tok_an, blk.w_v, sc.tok_v, T);
            eng.sdpaEx(enc, sc.tok_q, sc.tok_k, sc.tok_v, .f32_bias, prep.diff_pb[b], sc.tok_o, T, h_apb_diff, h_apb_diff, d_apb_diff, T, T);
            eng.linear(enc, sc.tok_o, blk.to_out, sc.tok_tmp, T);
            eng.linear(enc, sc.single_s, blk.gate_proj, sc.tok_g, T);
            eng.sigmoidMulAdd(enc, sc.tok_a, sc.tok_g, sc.tok_tmp, T * c_a);

            // Transition branch (parallel on tok_a_old!)
            eng.linear(enc, sc.single_s, blk.tr_adaln, sc.tok_ss, T);
            eng.chaiAdalnRaw(enc, sc.tok_a_old, sc.tok_ss, sc.tok_an, T, c_a, eps_adaln);
            eng.linear(enc, sc.tok_an, blk.tr_ab, sc.tok_ab, T);
            eng.swigluSplit(enc, sc.tok_ab, sc.tok_sw, T, 1536);
            eng.linear(enc, sc.tok_sw, blk.tr_b, sc.tok_tmp, T);
            eng.linear(enc, sc.single_s, blk.tr_gate, sc.tok_g, T);
            eng.sigmoidMulAdd(enc, sc.tok_a, sc.tok_g, sc.tok_tmp, T * c_a);
        }

        // Post-LN + AtomAttentionDecoder
        eng.layerNorm(enc, sc.tok_a, self.diff_post_attn_ln.w, self.diff_post_attn_ln.b, sc.tok_an, T, c_a, eps_ln);
        eng.linear(enc, sc.tok_an, self.diff_dec_tok2atom, sc.dec_t2a, T);
        eng.gatherRows(enc, sc.dec_t2a, inp.atom_to_token, sc.q_dec, N_pad, c_atom);
        eng.addScaled(enc, sc.q_dec, sc.q_enc, N_pad * c_atom, 1.0);
        encodeAtomTransformer(eng, enc, sc.q_dec, prep.cond_dec, prep.dec_bias, inp, &self.diff_dec_atom_tr, sc.a_ss, sc.a_n, sc.a_q, sc.a_k, sc.a_v, sc.a_g, sc.a_o, sc.a_ab, sc.a_sw, sc.a_tr);
        eng.layerNorm(enc, sc.q_dec, self.diff_dec_pos_ln.w, self.diff_dec_pos_ln.b, sc.a_n, N_pad, c_atom, eps_ln);
        eng.linear(enc, sc.a_n, self.diff_dec_pos_lin, sc.r_upd, N_pad);
    }

    fn denoiseStep(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const ChaiInput,
        prep: *const DiffPrep,
        sc: *DiffScratch,
        x_noisy_host: []const f32, // [N_pad * 3]
        sigma: f32,
        x_den_out: []f32, // [N_pad * 3]
    ) !void {
        const N_pad = inp.n_atoms_pad;

        // 1. Fourier time embedding on CPU: cos(2*pi*(0.25*ln(max(sigma, eps)) * w + b))
        const x_t: f32 = 0.25 * @log(@max(sigma, 1.1920928955078125e-7));
        const fc = sc.f_cos.slice(f32);
        const two_pi: f32 = 2.0 * std.math.pi;
        for (0..256) |i| {
            fc[i] = @cos(two_pi * (x_t * self.dc_fourier_w[i] + self.dc_fourier_b[i]));
        }

        // Scale noisy coords r_noisy = x_noisy / sqrt(sigma^2 + 256)
        const denom: f32 = sigma * sigma + 256.0;
        const inv_norm: f32 = 1.0 / @sqrt(denom);
        const rn = sc.r_noisy.slice(f32);
        for (0..@as(usize, N_pad) * 3) |i| rn[i] = x_noisy_host[i] * inv_norm;

        if (sc.cuda_graph.graph) |g| {
            sc.f_cos.flushHostToDevice();
            sc.r_noisy.flushHostToDevice();
            try g.launch(&eng.diag);
            sc.r_upd.markDeviceDirty();
            try eng.dev.syncCuda(&eng.diag);
        } else {
            const do_capture = eng.dev.hasCudaGraphs() and !sc.cuda_graph.failed and sc.cuda_graph.steps == 1;
            if (do_capture) {
                sc.f_cos.flushHostToDevice();
                sc.r_noisy.flushHostToDevice();
            }
            const capturing = if (do_capture) eng.dev.beginCudaGraphCapture(&eng.diag) else false;
            var cb = try eng.dev.commandBuffer(&eng.diag);
            {
                var enc = try cb.encoder(&eng.diag);
                self.encodeDenoiseStep(eng, &enc, inp, prep, sc);
                enc.end();
            }
            cb.commit();
            if (capturing) {
                if (eng.dev.endCudaGraphCapture(&eng.diag)) |g| {
                    sc.cuda_graph.graph = g;
                    try g.launch(&eng.diag);
                    sc.r_upd.markDeviceDirty();
                    try eng.dev.syncCuda(&eng.diag);
                } else |_| {
                    sc.cuda_graph.failed = true;
                    var cb2 = try eng.dev.commandBuffer(&eng.diag);
                    {
                        var enc2 = try cb2.encoder(&eng.diag);
                        self.encodeDenoiseStep(eng, &enc2, inp, prep, sc);
                        enc2.end();
                    }
                    cb2.commit();
                    try cb2.wait(&eng.diag);
                }
            } else {
                try cb.wait(&eng.diag);
            }
            sc.cuda_graph.steps +|= 1;
        }

        // EDM skip + out combine
        const c_skip: f32 = 256.0 / denom;
        const c_out: f32 = sigma_data * sigma * inv_norm;
        const ru = sc.r_upd.slice(f32);
        for (0..@as(usize, N_pad) * 3) |i| {
            x_den_out[i] = c_skip * x_noisy_host[i] + c_out * ru[i];
        }
    }

    // ---- Chai-1 2nd-Order Heun EDM Sampler ----

    fn randn(rng: *std.Random.DefaultPrng) f32 {
        const r1 = @max(rng.random().float(f32), 1e-12);
        const r2 = rng.random().float(f32);
        return @sqrt(-2.0 * @log(r1)) * @cos(2.0 * std.math.pi * r2);
    }

    fn centerAndRotateJoint(coords: []f32, tmpl: []f32, fixed_mask: []const bool, n_real: usize, rng: *std.Random.DefaultPrng) void {
        var mean: [3]f32 = .{ 0, 0, 0 };
        var cnt: f32 = 0;
        for (0..n_real) |i| {
            if (!fixed_mask[i]) continue;
            mean[0] += tmpl[i * 3 + 0];
            mean[1] += tmpl[i * 3 + 1];
            mean[2] += tmpl[i * 3 + 2];
            cnt += 1;
        }
        const inv: f32 = 1.0 / @max(cnt, 1.0);
        mean[0] *= inv;
        mean[1] *= inv;
        mean[2] *= inv;

        var q: [4]f32 = .{ randn(rng), randn(rng), randn(rng), randn(rng) };
        const qn = @sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        if (qn > 1e-8) {
            for (&q) |*v| v.* /= qn;
        } else {
            q = .{ 1, 0, 0, 0 };
        }
        const w = q[0];
        const xq = q[1];
        const yq = q[2];
        const zq = q[3];
        const R: [3][3]f32 = .{
            .{ 1 - 2 * (yq * yq + zq * zq), 2 * (xq * yq - zq * w), 2 * (xq * zq + yq * w) },
            .{ 2 * (xq * yq + zq * w), 1 - 2 * (xq * xq + zq * zq), 2 * (yq * zq - xq * w) },
            .{ 2 * (xq * zq - yq * w), 2 * (yq * zq + xq * w), 1 - 2 * (xq * xq + yq * yq) },
        };
        for (0..n_real) |i| {
            const px = coords[i * 3 + 0] - mean[0];
            const py = coords[i * 3 + 1] - mean[1];
            const pz = coords[i * 3 + 2] - mean[2];
            coords[i * 3 + 0] = R[0][0] * px + R[0][1] * py + R[0][2] * pz;
            coords[i * 3 + 1] = R[1][0] * px + R[1][1] * py + R[1][2] * pz;
            coords[i * 3 + 2] = R[2][0] * px + R[2][1] * py + R[2][2] * pz;

            const tx = tmpl[i * 3 + 0] - mean[0];
            const ty = tmpl[i * 3 + 1] - mean[1];
            const tz = tmpl[i * 3 + 2] - mean[2];
            tmpl[i * 3 + 0] = R[0][0] * tx + R[0][1] * ty + R[0][2] * tz;
            tmpl[i * 3 + 1] = R[1][0] * tx + R[1][1] * ty + R[1][2] * tz;
            tmpl[i * 3 + 2] = R[2][0] * tx + R[2][1] * ty + R[2][2] * tz;
        }
        @memset(coords[n_real * 3 ..], 0);
    }

    fn centerAndRotate(coords: []f32, n_real: usize, rng: *std.Random.DefaultPrng) void {
        var mean: [3]f32 = .{ 0, 0, 0 };
        for (0..n_real) |i| {
            mean[0] += coords[i * 3 + 0];
            mean[1] += coords[i * 3 + 1];
            mean[2] += coords[i * 3 + 2];
        }
        const inv: f32 = 1.0 / @as(f32, @floatFromInt(@max(n_real, 1)));
        mean[0] *= inv;
        mean[1] *= inv;
        mean[2] *= inv;

        // Uniform random 3D rotation via unit quaternion
        var q: [4]f32 = .{ randn(rng), randn(rng), randn(rng), randn(rng) };
        const qn = @sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        if (qn > 1e-8) {
            for (&q) |*v| v.* /= qn;
        } else {
            q = .{ 1, 0, 0, 0 };
        }
        const w = q[0];
        const x = q[1];
        const y = q[2];
        const z = q[3];
        const R = [3][3]f32{
            .{ 1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y) },
            .{ 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x) },
            .{ 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y) },
        };
        for (0..n_real) |i| {
            const px = coords[i * 3 + 0] - mean[0];
            const py = coords[i * 3 + 1] - mean[1];
            const pz = coords[i * 3 + 2] - mean[2];
            coords[i * 3 + 0] = R[0][0] * px + R[0][1] * py + R[0][2] * pz;
            coords[i * 3 + 1] = R[1][0] * px + R[1][1] * py + R[1][2] * pz;
            coords[i * 3 + 2] = R[2][0] * px + R[2][1] * py + R[2][2] * pz;
        }
        @memset(coords[n_real * 3 ..], 0);
    }

    /// Run Chai-1 2nd-order Heun diffusion sampling -> newly allocated [N_pad * 3] coords (Angstroms).
    pub fn sample(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const ChaiInput,
        prep: *const DiffPrep,
        n_steps: u32,
        seed: u64,
    ) ![]f32 {
        return self.sampleGuided(eng, inp, prep, n_steps, seed, .{});
    }

    /// Guided Chai-1 diffusion sampling with optional RGI restraints and PATCHR++ inpainting.
    pub fn sampleGuided(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const ChaiInput,
        prep: *const DiffPrep,
        n_steps: u32,
        seed: u64,
        guidance: inpaint_mod.DiffusionGuidance,
    ) ![]f32 {
        const T = inp.n_tokens;
        const N_pad = inp.n_atoms_pad;
        const N_real = inp.n_atoms_real;
        const N_real3: usize = @as(usize, N_real) * 3;
        const N = @max(n_steps, 2);

        var sc = try DiffScratch.init(eng, T, N_pad);
        defer sc.deinit();

        const x = try self.allocator.alloc(f32, @as(usize, N_pad) * 3);
        errdefer self.allocator.free(x);
        const x_hat = try self.allocator.alloc(f32, @as(usize, N_pad) * 3);
        defer self.allocator.free(x_hat);
        const x_den = try self.allocator.alloc(f32, @as(usize, N_pad) * 3);
        defer self.allocator.free(x_den);
        const d_i = try self.allocator.alloc(f32, @as(usize, N_pad) * 3);
        defer self.allocator.free(d_i);
        const x_euler = try self.allocator.alloc(f32, @as(usize, N_pad) * 3);
        defer self.allocator.free(x_euler);

        // InferenceNoiseSchedule(s_max=80, s_min=4e-4, p=7, sigma_data=16) at midpoints
        const sigmas = try self.allocator.alloc(f32, N);
        defer self.allocator.free(sigmas);
        const s_max_inv_p: f64 = std.math.pow(f64, 80.0, 1.0 / 7.0);
        const s_min_inv_p: f64 = std.math.pow(f64, 4e-4, 1.0 / 7.0);
        for (0..N) |i| {
            const t_mid: f64 = @as(f64, @floatFromInt(2 * i + 1)) / @as(f64, @floatFromInt(2 * N));
            const base = s_max_inv_p + t_mid * (s_min_inv_p - s_max_inv_p);
            sigmas[i] = @floatCast(16.0 * std.math.pow(f64, base, 7.0));
        }

        var rng = std.Random.DefaultPrng.init(seed);
        var inp_state: ?inpaint_mod.InpaintState = if (guidance.inpaint) |plan|
            try inpaint_mod.InpaintState.initFromPlan(self.allocator, plan)
        else
            null;
        defer if (inp_state) |*s| s.deinit();

        for (0..N_real3) |i| x[i] = randn(&rng) * sigmas[0];
        @memset(x[N_real3..], 0);

        const gamma_val: f32 = @min(80.0 / @as(f32, @floatFromInt(N)), @sqrt(@as(f32, 2.0)) - 1.0);
        for (0..N - 1) |step| {
            const sc_t = sigmas[step];
            const sn_t = if (inp_state != null and step + 1 == N - 1) @as(f32, 0.0) else sigmas[step + 1];
            if (inp_state) |*st_i| {
                // Keep Chai-1's native center+SO(3) augmentation on BOTH x and tmpl_coords identically!
                centerAndRotateJoint(x, st_i.tmpl_coords, st_i.fixed_mask, N_real, &rng);
            } else {
                centerAndRotate(x, N_real, &rng);
            }

            const gamma: f32 = if (sc_t >= 4e-4 and sc_t <= 80.0) gamma_val else 0.0;
            const sh: f32 = sc_t * (1.0 + gamma);
            const noise_sd: f32 = 1.003 * @sqrt(@max(sh * sh - sc_t * sc_t, 1e-6));
            for (0..N_real3) |i| x_hat[i] = x[i] + noise_sd * randn(&rng);
            if (inp_state) |*st_i| {
                st_i.injectNoise(x_hat[0..N_real3], sh, rng.random());
            }
            @memset(x_hat[N_real3..], 0);

            try self.denoiseStep(eng, inp, prep, &sc, x_hat, sh, x_den);
            if (guidance.rgi) |re| {
                try re.minimize(x_den[0..N_real3], sh);
            }
            if (guidance.sym_glue) |sg| {
                try sg.project(x_den[0..N_real3], sh);
            }
            if (inp_state) |*st_i| {
                st_i.syncRigidAlign(x_hat[0..N_real3], x_den[0..N_real3]);
            }
            const dt = sn_t - sh;
            for (0..N_real3) |i| {
                d_i[i] = (x_hat[i] - x_den[i]) / sh;
                x_euler[i] = x_hat[i] + dt * d_i[i];
            }
            @memset(x_euler[N_real3..], 0);

            if (sn_t > 0.0 and inp_state == null) {
                try self.denoiseStep(eng, inp, prep, &sc, x_euler, sn_t, x_den);
                if (guidance.rgi) |re| {
                    try re.minimize(x_den[0..N_real3], sn_t);
                }
                if (guidance.sym_glue) |sg| {
                    try sg.project(x_den[0..N_real3], sn_t);
                }
                for (0..N_real3) |i| {
                    const d_ip = (x_euler[i] - x_den[i]) / sn_t;
                    x[i] = x_hat[i] + dt * 0.5 * (d_i[i] + d_ip);
                }
            } else {
                @memcpy(x, x_euler);
            }
            if (inp_state) |*st_i| {
                st_i.resetFixed(x[0..N_real3]);
            }
            @memset(x[N_real3..], 0);
        }

        if (guidance.inpaint) |plan| {
            if (plan.opts.lrd_enabled and plan.n_boundary_atoms > 0 and plan.opts.lrd_steps > 0) {
                const lrd_sigmas = try inpaint_mod.buildLrdSchedule(
                    self.allocator,
                    plan.opts.lrd_sigma_start,
                    16.0 * 4e-4,
                    7.0,
                    plan.opts.lrd_steps,
                );
                defer self.allocator.free(lrd_sigmas);
                var lrd_state = try inpaint_mod.InpaintState.initForLrd(self.allocator, plan, x[0..N_real3]);
                defer lrd_state.deinit();

                for (0..N_real3) |i| x[i] += lrd_sigmas[0] * randn(&rng);
                lrd_state.resetFixed(x[0..N_real3]);

                for (0..plan.opts.lrd_steps) |step| {
                    const step_pool = metal.AutoreleasePool.push();
                    defer step_pool.pop();
                    const sc_t = lrd_sigmas[step];
                    const sn_t = lrd_sigmas[step + 1];
                    centerAndRotateJoint(x, lrd_state.tmpl_coords, lrd_state.fixed_mask, N_real, &rng);
                    const sh = sc_t;
                    @memcpy(x_hat[0..N_real3], x[0..N_real3]);
                    lrd_state.injectNoise(x_hat[0..N_real3], sh, rng.random());
                    @memset(x_hat[N_real3..], 0);

                    try self.denoiseStep(eng, inp, prep, &sc, x_hat, sh, x_den);
                    if (guidance.rgi) |re| {
                        try re.minimize(x_den[0..N_real3], sh);
                    }
                    if (guidance.sym_glue) |sg| {
                        try sg.project(x_den[0..N_real3], sh);
                    }
                    lrd_state.syncRigidAlign(x_hat[0..N_real3], x_den[0..N_real3]);
                    const dt = sn_t - sh;
                    for (0..N_real3) |i| {
                        x[i] = x_hat[i] + dt * (x_hat[i] - x_den[i]) / sh;
                    }
                    lrd_state.resetFixed(x[0..N_real3]);
                    @memset(x[N_real3..], 0);
                }
            }
            inpaint_mod.alignBackToOriginal(plan, x[0..N_real3]);
        }

        return x;
    }

    // ---- Stage 4: ConfidenceHead ----

    pub fn runConfidence(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const ChaiInput,
        trunk: *const TrunkOut,
        coords: []const f32, // [>= N_real * 3]
    ) !ConfidenceResult {
        const T = inp.n_tokens;
        const TT = T * T;
        const N_real = inp.n_atoms_real;

        var s = try eng.allocF32(@as(usize, T) * c_s);
        defer s.deinit();
        var z = try eng.allocF32(@as(usize, TT) * c_z);
        defer z.deinit();
        var s_old = try eng.allocF32(@as(usize, T) * c_s);
        defer s_old.deinit();
        var z_old = try eng.allocF32(@as(usize, TT) * c_z);
        defer z_old.deinit();

        // Build 16-bin one-hot distance matrix from representative atom coords
        var dist_oh = try eng.allocF32(@as(usize, TT) * 16);
        defer dist_oh.deinit();
        const doh = dist_oh.slice(f32);
        @memset(doh, 0);
        for (0..T) |i| {
            const ri = inp.rep_atom_idx[i];
            const x0 = coords[ri * 3 + 0];
            const y0 = coords[ri * 3 + 1];
            const z0 = coords[ri * 3 + 2];
            for (0..T) |j| {
                const rj = inp.rep_atom_idx[j];
                const dx = x0 - coords[rj * 3 + 0];
                const dy = y0 - coords[rj * 3 + 1];
                const dz = z0 - coords[rj * 3 + 2];
                const d = @sqrt(dx * dx + dy * dy + dz * dz);
                // torch.searchsorted(atom_distance_v_bins, d) (leftmost: bins[k] >= d)
                var bin: usize = 15;
                for (self.conf_dist_bins, 0..) |edge, k| {
                    if (d <= edge) {
                        bin = k;
                        break;
                    }
                }
                doh[(i * T + j) * 16 + bin] = 1.0;
            }
        }

        // Scratch
        var s2p = try eng.allocF32(@as(usize, T) * 512);
        defer s2p.deinit();
        var zn = try eng.allocF32(@as(usize, TT) * c_z);
        defer zn.deinit();
        var zn_t = try eng.allocF32(@as(usize, TT) * c_z);
        defer zn_t.deinit();
        var z_tmp = try eng.allocF32(@as(usize, TT) * c_z);
        defer z_tmp.deinit();
        var tm_a = try eng.allocF32(@as(usize, TT) * c_z);
        defer tm_a.deinit();
        var tm_b = try eng.allocF32(@as(usize, TT) * c_z);
        defer tm_b.deinit();
        var tm_ga = try eng.allocF32(@as(usize, TT) * c_z);
        defer tm_ga.deinit();
        var tm_gb = try eng.allocF32(@as(usize, TT) * c_z);
        defer tm_gb.deinit();
        var tm_x1 = try eng.allocF32(@as(usize, TT) * c_z);
        defer tm_x1.deinit();
        var tm_x2 = try eng.allocF32(@as(usize, TT) * c_z);
        defer tm_x2.deinit();
        var tm_x1n = try eng.allocF32(@as(usize, TT) * c_z);
        defer tm_x1n.deinit();
        var tm_x2n = try eng.allocF32(@as(usize, TT) * c_z);
        defer tm_x2n.deinit();
        var tm_gout = try eng.allocF32(@as(usize, TT) * c_z);
        defer tm_gout.deinit();
        var pair_ab = try eng.allocF32(@as(usize, TT) * 1024);
        defer pair_ab.deinit();
        var pair_sw = try eng.allocF32(@as(usize, TT) * 512);
        defer pair_sw.deinit();
        var pb = try eng.allocF32(@as(usize, TT) * 16);
        defer pb.deinit();
        var sn = try eng.allocF32(@as(usize, T) * c_s);
        defer sn.deinit();
        var apb_q = try eng.allocF32(@as(usize, T) * c_s);
        defer apb_q.deinit();
        var apb_k = try eng.allocF32(@as(usize, T) * c_s);
        defer apb_k.deinit();
        var apb_v = try eng.allocF32(@as(usize, T) * c_s);
        defer apb_v.deinit();
        var apb_g = try eng.allocF32(@as(usize, T) * c_s);
        defer apb_g.deinit();
        var apb_o = try eng.allocF32(@as(usize, T) * c_s);
        defer apb_o.deinit();
        var s_tmp = try eng.allocF32(@as(usize, T) * c_s);
        defer s_tmp.deinit();
        var s_ab = try eng.allocF32(@as(usize, T) * 1536);
        defer s_ab.deinit();
        var s_sw = try eng.allocF32(@as(usize, T) * 768);
        defer s_sw.deinit();

        var pae_buf = try eng.allocF32(@as(usize, TT) * pae_bins);
        defer pae_buf.deinit();
        var plddt37_buf = try eng.allocF32(@as(usize, T) * 37 * plddt_bins);
        defer plddt37_buf.deinit();

        var cb = try eng.dev.commandBuffer(&eng.diag);
        {
            var enc = try cb.encoder(&eng.diag);
            eng.copyCols(&enc, trunk.s_trunk, s, T, c_s, c_s, 0, c_s, 0);
            eng.copyCols(&enc, trunk.z_trunk, z, TT, c_z, c_z, 0, c_z, 0);
            eng.linear(&enc, trunk.s_init, self.conf_s2p, s2p, T);
            eng.pairOuterAdd(&enc, z, s2p, T, c_z);
            eng.linear(&enc, dist_oh, self.conf_dist_proj, z_tmp, TT);
            eng.addScaled(&enc, z, z_tmp, TT * c_z, 1.0);

            for (0..n_conf_blocks) |b| {
                const blk = &self.conf_blocks[b];
                eng.copyCols(&enc, z, z_old, TT, c_z, c_z, 0, c_z, 0);
                eng.copyCols(&enc, s, s_old, T, c_s, c_s, 0, c_s, 0);

                encodeTriMul(eng, &enc, z_old, z, &blk.tri_mul, T, zn, tm_a, tm_b, tm_ga, tm_gb, tm_x1, tm_x2, tm_x1n, tm_x2n, tm_gout, z_tmp);
                encodeTriAttn(eng, &enc, z_old, z, &blk.tri_attn, T, zn, zn_t, tm_a, tm_b, tm_ga, tm_gb, pb, tm_x1, z_tmp);
                encodeTransition(eng, &enc, z_old, z, &blk.trans_pair, TT, c_z, zn, pair_ab, pair_sw, z_tmp);

                encodeApb(eng, &enc, s_old, z_old, s, &blk.apb, T, sn, zn, pb, apb_q, apb_k, apb_v, apb_g, apb_o, s_tmp);
                encodeTransition(eng, &enc, s_old, s, &blk.trans_single, T, c_s, sn, s_ab, s_sw, s_tmp);
            }

            eng.layerNorm(&enc, s, null, null, sn, T, c_s, eps_ln);
            eng.layerNorm(&enc, z, null, null, zn, TT, c_z, eps_ln);
            eng.linear(&enc, zn, self.conf_pae, pae_buf, TT);
            eng.linear(&enc, sn, self.conf_plddt, plddt37_buf, T);
            enc.end();
        }
        cb.commit();
        try cb.wait(&eng.diag);

        // Compute per-atom pLDDT in [0, 100]
        const plddt_atom = try self.allocator.alloc(f32, N_real);
        errdefer self.allocator.free(plddt_atom);
        const p37 = plddt37_buf.slice(f32);
        const a2t = inp.atom_to_token.slice(u32);
        const awt = inp.atom_within_token.slice(u32);
        var sum_plddt: f64 = 0;
        for (0..N_real) |a| {
            const ti = a2t[a];
            const slot = awt[a];
            const logits = p37[(ti * 37 + slot) * plddt_bins ..][0..plddt_bins];
            var mx: f32 = -std.math.inf(f32);
            for (logits) |v| mx = @max(mx, v);
            var se: f64 = 0;
            var ev: f64 = 0;
            for (logits, 0..) |v, b| {
                const e = @exp(@as(f64, v - mx));
                se += e;
                ev += e * ((@as(f64, @floatFromInt(b)) + 0.5) / 50.0);
            }
            const score: f32 = @floatCast(100.0 * ev / @max(se, 1e-30));
            plddt_atom[a] = score;
            sum_plddt += score;
        }
        const mean_plddt: f32 = @floatCast(sum_plddt / @as(f64, @floatFromInt(@max(N_real, 1))));

        // Compute pTM and ipTM from PAE logits (64 bins in [0, 32] A)
        const pae_logits = try self.allocator.dupe(f32, pae_buf.slice(f32));
        errdefer self.allocator.free(pae_logits);
        const d0: f64 = @max(1.24 * std.math.pow(f64, @as(f64, @floatFromInt(@max(T, 19) - 15)), 1.0 / 3.0) - 1.8, 0.5);
        var tm_w: [pae_bins]f64 = undefined;
        for (0..pae_bins) |b| {
            const center = (@as(f64, @floatFromInt(b)) + 0.5) * 0.5;
            tm_w[b] = 1.0 / (1.0 + (center / d0) * (center / d0));
        }

        var ptm: f64 = 0;
        var iptm: f64 = 0;
        var has_inter = false;
        for (0..T) |i| {
            var row_tm: f64 = 0;
            var row_itm: f64 = 0;
            var inter_cnt: usize = 0;
            for (0..T) |j| {
                const logits = pae_logits[(i * T + j) * pae_bins ..][0..pae_bins];
                var mx: f32 = -std.math.inf(f32);
                for (logits) |v| mx = @max(mx, v);
                var se: f64 = 0;
                var val: f64 = 0;
                for (logits, 0..) |v, b| {
                    const e = @exp(@as(f64, v - mx));
                    se += e;
                    val += e * tm_w[b];
                }
                const cell = val / @max(se, 1e-30);
                row_tm += cell;
                if (inp.token_asym_id[i] != inp.token_asym_id[j]) {
                    row_itm += cell;
                    inter_cnt += 1;
                    has_inter = true;
                }
            }
            ptm = @max(ptm, row_tm / @as(f64, @floatFromInt(T)));
            if (inter_cnt > 0) {
                iptm = @max(iptm, row_itm / @as(f64, @floatFromInt(inter_cnt)));
            }
        }
        if (!has_inter) iptm = 0.0;

        var ipsae_v: f32 = 0.0;
        var pdq_v: f32 = 0.0;
        var pdq2_v: f32 = 0.0;
        var lis_v: f32 = 0.0;
        if (has_inter) {
            const pae_mat = try self.allocator.alloc(f32, @as(usize, T) * T);
            defer self.allocator.free(pae_mat);
            for (0..T) |i| {
                for (0..T) |j| {
                    const logits = pae_logits[(i * T + j) * pae_bins ..][0..pae_bins];
                    var mx: f32 = -std.math.inf(f32);
                    for (logits) |v| mx = @max(mx, v);
                    var se: f64 = 0;
                    var ep: f64 = 0;
                    for (logits, 0..) |v, b| {
                        const e = @exp(@as(f64, v - mx));
                        se += e;
                        ep += e * ((@as(f64, @floatFromInt(b)) + 0.5) * 0.5);
                    }
                    pae_mat[i * T + j] = @floatCast(ep / @max(se, 1e-30));
                }
            }
            var ir = try ipsae_mod.computeFromAtoms(self.allocator, pae_mat, inp.atom_records, inp.rep_atom_idx, coords, plddt_atom, 1.0, inp.token_asym_id);
            defer ir.deinit();
            ipsae_v = ir.ipsae;
            pdq_v = ir.pdockq;
            pdq2_v = ir.pdockq2;
            lis_v = ir.lis;
        }

        return .{
            .allocator = self.allocator,
            .plddt_atom = plddt_atom,
            .pae_logits = pae_logits,
            .mean_plddt = mean_plddt,
            .ptm = @floatCast(ptm),
            .iptm = @floatCast(iptm),
            .ipsae = ipsae_v,
            .pdockq = pdq_v,
            .pdockq2 = pdq2_v,
            .lis = lis_v,
        };
    }

    // ---- Oracle Verification ----

    fn readNpyF32(alloc: Allocator, io: std.Io, path: []const u8) ![]f32 {
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(512 * 1024 * 1024));
        defer alloc.free(raw);
        if (raw.len < 10 or !std.mem.eql(u8, raw[0..6], "\x93NUMPY")) return error.InvalidNpy;
        const maj = raw[6];
        const hdr_len: usize = if (maj == 1)
            std.mem.readInt(u16, raw[8..10], .little)
        else
            std.mem.readInt(u32, raw[8..12], .little);
        const data_off: usize = (if (maj == 1) @as(usize, 10) else @as(usize, 12)) + hdr_len;
        const n_bytes = raw.len - data_off;
        const n_floats = n_bytes / 4;
        const out = try alloc.alloc(f32, n_floats);
        @memcpy(std.mem.sliceAsBytes(out), raw[data_off .. data_off + n_floats * 4]);
        return out;
    }

    fn reportDiff(label: []const u8, got: []const f32, ref: []const f32) void {
        const n = @min(got.len, ref.len);
        var max_abs: f64 = 0;
        var sum_sq: f64 = 0;
        var ref_sq: f64 = 0;
        for (0..n) |i| {
            const d: f64 = @as(f64, got[i]) - @as(f64, ref[i]);
            max_abs = @max(max_abs, @abs(d));
            sum_sq += d * d;
            ref_sq += @as(f64, ref[i]) * @as(f64, ref[i]);
        }
        const rmse = @sqrt(sum_sq / @as(f64, @floatFromInt(@max(n, 1))));
        const rel = @sqrt(sum_sq) / @max(@sqrt(ref_sq), 1e-12);
        std.debug.print("  [oracle] {s: <16}: max={e:.3}  rmse={e:.3}  rel={e:.3}\n", .{ label, max_abs, rmse, rel });
    }

    pub fn verifyOracle(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const ChaiInput,
        oracle_dir: []const u8,
        recycles: u32,
        io: std.Io,
    ) !void {
        var pbuf: [512]u8 = undefined;
        std.debug.print("Running Chai-1 stage-by-stage oracle verification against {s} (recycles={d})...\n", .{ oracle_dir, recycles });

        // 1. ESM2-3B
        const ref_esm = try readNpyF32(self.allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/esm_emb.npy", .{oracle_dir}));
        defer self.allocator.free(ref_esm);
        reportDiff("esm_emb", inp.esm_emb_host, ref_esm);

        // 2. TokenEmbedder + Trunk
        var trunk = try self.runTrunk(eng, inp, recycles);
        defer trunk.deinit();

        const ref_si = try readNpyF32(self.allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/s_init.npy", .{oracle_dir}));
        defer self.allocator.free(ref_si);
        reportDiff("s_init", trunk.s_init.slice(f32), ref_si);

        const ref_zi = try readNpyF32(self.allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/z_init.npy", .{oracle_dir}));
        defer self.allocator.free(ref_zi);
        reportDiff("z_init", trunk.z_init.slice(f32), ref_zi);

        const ref_st = try readNpyF32(self.allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/s_trunk.npy", .{oracle_dir}));
        defer self.allocator.free(ref_st);
        reportDiff("s_trunk", trunk.s_trunk.slice(f32), ref_st);

        const ref_zt = try readNpyF32(self.allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/z_trunk.npy", .{oracle_dir}));
        defer self.allocator.free(ref_zt);
        reportDiff("z_trunk", trunk.z_trunk.slice(f32), ref_zt);

        // 3. Diffusion single step at sigma=20.0
        var prep = try self.prepareDiffusion(eng, inp, &trunk);
        defer prep.deinit();
        var sc = try DiffScratch.init(eng, inp.n_tokens, inp.n_atoms_pad);
        defer sc.deinit();

        const ref_xn = try readNpyF32(self.allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/x_noisy.npy", .{oracle_dir}));
        defer self.allocator.free(ref_xn);
        const ref_xd = try readNpyF32(self.allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/x_denoised.npy", .{oracle_dir}));
        defer self.allocator.free(ref_xd);

        const got_xd = try self.allocator.alloc(f32, @as(usize, inp.n_atoms_pad) * 3);
        defer self.allocator.free(got_xd);
        try self.denoiseStep(eng, inp, &prep, &sc, ref_xn, 20.0, got_xd);
        reportDiff("x_denoised(t=20)", got_xd[0 .. @as(usize, inp.n_atoms_real) * 3], ref_xd[0 .. @as(usize, inp.n_atoms_real) * 3]);

        // 4. ConfidenceHead on x_denoised
        var conf = try self.runConfidence(eng, inp, &trunk, got_xd);
        defer conf.deinit();
        const ref_pl = try readNpyF32(self.allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/plddt_atom.npy", .{oracle_dir}));
        defer self.allocator.free(ref_pl);
        const ref_pae = try readNpyF32(self.allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/pae_logits.npy", .{oracle_dir}));
        defer self.allocator.free(ref_pae);
        reportDiff("plddt_atom", conf.plddt_atom, ref_pl);
        reportDiff("pae_logits", conf.pae_logits, ref_pae);
        std.debug.print("  [oracle] Zig pLDDT={d:.2}  pTM={d:.4}\n", .{ conf.mean_plddt, conf.ptm });
    }
};

test "chai1 vocabulary and atom37 lookup" {
    try std.testing.expectEqual(@as(u32, 0), protCharToChaiRestype('A'));
    try std.testing.expectEqual(@as(u32, 19), protCharToChaiRestype('V'));
    try std.testing.expectEqual(@as(u32, 31), protCharToChaiRestype('-'));
    try std.testing.expectEqual(@as(u32, 21), rnaCharToChaiRestype('A'));
    try std.testing.expectEqual(@as(u32, 29), dnaCharToChaiRestype('T'));
    try std.testing.expectEqual(@as(u32, 0), atomNameToAtom37("N"));
    try std.testing.expectEqual(@as(u32, 1), atomNameToAtom37("CA"));
    try std.testing.expectEqual(@as(u32, 36), atomNameToAtom37("OXT"));
    try std.testing.expectEqual(@as(u32, 0), atomNameToAtom37("C1'"));
}
