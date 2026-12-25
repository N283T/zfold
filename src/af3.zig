//! Google DeepMind AlphaFold 3 (`af3.bin.zst` -> `model.safetensors`)
//! all-atom biomolecular structure prediction engine in pure Zig + Apple Metal.
//!
//! Architecture (exact match to `google-deepmind/alphafold3`):
//! - Evoformer Conditioning AtomCrossAttEncoder (has_coords=false, c_atom=128,
//!   c_atompair=16, 3-block CrossAttTransformer W_q=32/W_k=128 clamped windows,
//!   H=4, D=32) -> target_feat [T, 447]
//! - Trunk (N_cycle passes; official 10 via --recycles 9, default 3):
//!   - Empty TemplateEmbedding (2-block Pairformer, c_t=64, H=4, D=16)
//!   - MSA Stack (4 blocks, c_m=64, c_z=128: OPM(32) + Pair-Weighted MSA Attn +
//!     MSA Transition + TriMulOut/In + TriAttn1/2 + Pair Transition)
//!   - Trunk Pairformer (48 blocks, c_s=384, c_z=128, H_tri=4/D_tri=32, H_apb=16/D_apb=24)
//! - DiffusionHead (sigma_data=16.0, Karras EDM 200 steps default, gamma_0=0.8,
//!   gamma_min=1.0, noise_scale=1.003, step_scale=1.5):
//!   - Pair & Single Conditioning (fixed 256-dim Fourier noise embeddings)
//!   - AtomCrossAttEncoder (has_coords=true, c_token=768)
//!   - 24-block DiffusionTransformer (c_a=768, c_s=384, c_z=128, H=16, D=48)
//!   - AtomCrossAttDecoder (3-block CrossAttTransformer -> [N, 3])
//! - ConfidenceHead (4-block Pairformer -> per-atom pLDDT, PAE, PDE, pTM, ipTM, ipSAE)

const std = @import("std");
const Allocator = std.mem.Allocator;
const metal = @import("metal.zig");
const st = @import("safetensors.zig");
const gpu = @import("gpu.zig");
const aa = @import("aa_templates.zig");
const nuc = @import("nucleic_templates.zig");
const ligand = @import("ligand.zig");
const boltz2 = @import("boltz2.zig");
const inpaint_mod = @import("inpaint.zig");
const ipsae_mod = @import("ipsae.zig");
const msa_mod = @import("msa.zig");
const sio = @import("structure_io.zig");
const cif_writer = @import("cif_writer.zig");

pub const c_s: u32 = 384;
pub const c_z: u32 = 128;
pub const c_t: u32 = 64;
pub const c_m: u32 = 64;
pub const c_s_inputs: u32 = 447; // 31 aatype + 31 profile + 1 deletion_mean + 384 atom_enc
pub const c_token: u32 = 768;
pub const c_atom: u32 = 128;
pub const c_atompair: u32 = 16;
pub const c_noise: u32 = 256;
pub const n_templ_blocks: usize = 2;
pub const n_msa_blocks: usize = 4;
pub const n_trunk_blocks: usize = 48;
pub const n_diff_blocks: usize = 24;
pub const n_atom_blocks: usize = 3;
pub const n_conf_blocks: usize = 4;
pub const h_tri: u32 = 4;
pub const d_tri: u32 = 32;
pub const h_tri_t: u32 = 4;
pub const d_tri_t: u32 = 16;
pub const h_apb_trunk: u32 = 16;
pub const d_apb_trunk: u32 = 24;
pub const h_apb_diff: u32 = 16;
pub const d_apb_diff: u32 = 48;
pub const h_atom: u32 = 4;
pub const d_atom: u32 = 32;
pub const w_q: u32 = 32;
pub const w_k: u32 = 128;
pub const relp_dim: u32 = 139;
pub const msa_feat_dim: u32 = 34; // 32 one_hot + has_del(1) + del_val(1)
pub const num_restypes: u32 = 31; // POLYMER_TYPES_WITH_UNKNOWN_AND_GAP
pub const plddt_bins: u32 = 50;
pub const pae_bins: u32 = 64;
pub const dist_bins: u32 = 39;
pub const max_tokatoms: u32 = 24;
pub const sigma_data: f32 = 16.0;
pub const default_steps: u32 = 200;
pub const default_step_scale: f32 = 1.5;

const eps: f32 = 1e-5;

// Fixed Fourier noise-level embedding constants from
// `alphafold3/src/alphafold3/model/network/noise_level_embeddings.py`.
const noise_weight = [256]f32{
    0.45873642,  0.06516238,  -0.07278306, -0.26992258, 0.64292115,
    -0.40763968, 3.60116863,  0.54461384,  -0.32644904, 2.10888267,
    1.30805349,  1.19838560,  -1.37745857, 1.99475312,  -1.64120293,
    1.07823789,  -0.02288206, 0.88305283,  0.48099944,  0.17655374,
    0.30281949,  0.80646873,  0.62605333,  -0.23965347, -1.02609432,
    0.75006109,  -0.19913037, 0.07466396,  0.66431236,  -0.60990530,
    -0.69709194, -0.44453633, -1.77656078, 0.02299878,  0.04095552,
    0.35485864,  -0.47602659, -0.98820388, -0.24106771, -1.07254291,
    -0.99741757, 0.22697604,  1.41390419,  1.54984057,  -0.12237291,
    0.20156337,  0.61767143,  0.23959029,  0.92454034,  1.84082258,
    0.89030224,  0.39598912,  -1.52224910, 0.29669049,  1.52356744,
    -0.33968377, 0.24155144,  -0.52308381, -0.23622665, 0.92825454,
    -0.63864607, -0.62169307, 0.78623551,  -0.80352145, -0.45496067,
    1.30877995,  -0.06686528, 1.00248849,  -0.63593471, 0.16372502,
    -1.46133232, 1.10562658,  -0.01693927, 0.28684548,  -0.72843230,
    0.66133535,  -1.92225552, 0.70241231,  -0.96868867, -0.47309339,
    -1.66894221, 0.46018723,  -0.56806105, 0.32694784,  -0.46529883,
    1.02299964,  0.84688205,  1.19581807,  -1.82454145, 0.05999713,
    -0.59530073, 1.44862521,  -0.34933713, -0.46564487, -0.55005538,
    -1.61170268, 0.17502306,  0.38670063,  -1.12133658, -0.29343036,
    -0.52527446, -1.26285112, 1.07982683,  0.51215219,  1.48963666,
    1.09847653,  -0.01563358, 0.32574457,  1.94779706,  -1.29198587,
    1.06249654,  -0.86965990, 0.22975266,  -0.27182648, -0.21130897,
    -0.41773933, -0.02329035, 1.31049252,  0.05579265,  -1.23127055,
    -0.99691105, 0.27058721,  -0.72509319, -0.14421797, -1.48605061,
    1.35041201,  1.29619241,  -1.01022530, -0.79787987, -0.16166858,
    0.87210685,  1.69248152,  1.42469788,  -0.72325104, -1.24823737,
    0.07051118,  0.71332991,  -0.07360429, -0.91955227, -2.68856549,
    -0.44033936, 0.35482934,  -0.57933813, 0.97468042,  -0.31050494,
    -0.88454425, -2.08785224, 0.47322822,  -0.02400172, 0.26644820,
    -0.19147627, -2.10538960, -1.27962470, -1.35999286, 2.09867334,
    0.65099514,  0.21604492,  -0.45951018, 0.15994427,  -0.31420693,
    -0.65202618, -0.61077976, -1.06100249, -1.47254968, 1.18165290,
    -0.78656220, 1.28182006,  1.80323684,  1.09196901,  0.26118696,
    -0.30168581, 0.39749333,  0.26812574,  -1.51995814, -0.46909946,
    0.03874255,  -1.36774313, 2.30143976,  2.06959820,  -0.41647521,
    1.85624206,  0.49019700,  -0.06726539, 0.00457313,  0.23915423,
    -1.84971249, -0.20482327, -0.34097880, -0.57933033, -1.10541213,
    -0.30269983, -0.16430426, -0.82371718, 0.10345812,  1.78753936,
    0.04786763,  1.86778629,  -0.65214992, 0.81544143,  -0.28214937,
    0.31187257,  0.57661986,  1.21938801,  -1.56046617, 0.38046429,
    -0.18235965, 0.81794524,  -0.40474343, 0.46538028,  -1.15558851,
    0.59625793,  -1.07801270, 0.07310858,  0.61526084,  0.55518496,
    -0.49787554, 0.92703879,  -1.27780271, -0.83373469, -0.43015575,
    0.41877759,  -1.03987372, -1.46055734, 0.61282396,  0.15590595,
    -0.34269521, 0.56509072,  -1.17904210, 0.11374855,  -1.83310866,
    0.38734794,  -0.58623004, 0.77931106,  1.53930688,  -0.70299625,
    -0.11389336, -1.14818096, -0.44400632, 1.21887410,  0.64066756,
    -0.70249403, -0.27244881, 0.38586098,  -1.07925785, 0.12448707,
    -1.28286278, 0.37827531,  0.68812364,  1.65695465,  0.12440517,
    -0.03689830, 1.10224664,  -0.28323629, -0.47939169, 0.70120829,
    -0.67204583,
};

const noise_bias = [256]f32{
    0.00465965, 0.21738243, 0.22277749, 0.68463874, 0.84596848, 0.17337036,
    0.39573753, 0.78153563, 0.86311185, 0.21782327, 0.24377882, 0.42310703,
    0.19887352, 0.10486019, 0.48707581, 0.22205460, 0.97263455, 0.29714966,
    0.11244559, 0.53020525, 0.36796236, 0.37294638, 0.80261672, 0.04669094,
    0.86319661, 0.75907171, 0.77297020, 0.01114798, 0.55850804, 0.91799915,
    0.23032320, 0.12154722, 0.26701927, 0.42934716, 0.47951782, 0.96782577,
    0.86785042, 0.61985648, 0.05743814, 0.41800117, 0.68881893, 0.60575199,
    0.21058667, 0.64412105, 0.63958526, 0.89390790, 0.69755554, 0.89345169,
    0.53330755, 0.56985939, 0.30724049, 0.00984561, 0.91407037, 0.92118979,
    0.94153070, 0.81097460, 0.70537627, 0.32810748, 0.47227263, 0.11821401,
    0.44983089, 0.30767226, 0.31756389, 0.62969446, 0.69892538, 0.16949117,
    0.06207097, 0.46717727, 0.95348179, 0.62363589, 0.49018729, 0.06920040,
    0.39333904, 0.41299903, 0.52514863, 0.61197245, 0.56871891, 0.65053988,
    0.22203422, 0.46748531, 0.86931503, 0.87050021, 0.40208721, 0.32084906,
    0.55084610, 0.94584596, 0.76279902, 0.36250532, 0.74272907, 0.66682065,
    0.96452832, 0.64768302, 0.88070846, 0.56995463, 0.06395614, 0.69499350,
    0.44494808, 0.39775658, 0.20280898, 0.33363521, 0.05999005, 0.44414878,
    0.65227020, 0.01199079, 0.71995056, 0.19045687, 0.48342144, 0.25127733,
    0.66515994, 0.22465158, 0.22313106, 0.06302810, 0.55783665, 0.93625581,
    0.58800840, 0.72525370, 0.52879298, 0.77195418, 0.15548682, 0.01028740,
    0.39325142, 0.45401239, 0.71494079, 0.33011997, 0.05050695, 0.26381660,
    0.63064706, 0.47604024, 0.08593416, 0.00383425, 0.06352687, 0.05510247,
    0.03552997, 0.35810637, 0.56094289, 0.60922170, 0.88599777, 0.45419788,
    0.40486634, 0.71297824, 0.34976673, 0.97825217, 0.12915993, 0.09566259,
    0.64318919, 0.16717327, 0.82308614, 0.32672071, 0.81688786, 0.84857118,
    0.99922776, 0.07551706, 0.18766022, 0.13051236, 0.39136350, 0.08768725,
    0.92048228, 0.87185788, 0.39158428, 0.79224777, 0.17492688, 0.68902445,
    0.81980729, 0.70458186, 0.59489477, 0.93324888, 0.49986637, 0.40705478,
    0.89202917, 0.20673239, 0.39339757, 0.20996964, 0.02923799, 0.53992438,
    0.40119815, 0.10366607, 0.08044600, 0.95551598, 0.20518017, 0.68826210,
    0.90159297, 0.69008791, 0.86880815, 0.16246438, 0.89628279, 0.11481643,
    0.61353648, 0.41545081, 0.92478311, 0.78212476, 0.48292696, 0.79621077,
    0.11947489, 0.01747024, 0.22928023, 0.87387264, 0.86349785, 0.89526737,
    0.58904779, 0.13896775, 0.68194926, 0.55824125, 0.44428205, 0.55422378,
    0.28189969, 0.27923775, 0.09979951, 0.66994715, 0.45943546, 0.71207762,
    0.17300689, 0.83434916, 0.02573085, 0.45858085, 0.55934799, 0.30676675,
    0.52219367, 0.34544575, 0.19280875, 0.26937950, 0.07147646, 0.06295013,
    0.76382887, 0.38737607, 0.58825982, 0.17423475, 0.05509448, 0.97228825,
    0.94380617, 0.91664016, 0.18800116, 0.41771865, 0.59420645, 0.77371931,
    0.64687788, 0.27284670, 0.22310913, 0.15663862, 0.45573199, 0.50386798,
    0.66712272, 0.71649647, 0.28475654, 0.83415413, 0.75261366, 0.61517799,
    0.93544555, 0.76141870, 0.85474241, 0.74766934, 0.33459592, 0.78477907,
    0.07250881, 0.10174239, 0.95332730, 0.80793905,
};

fn readF32Alloc(alloc: Allocator, store: *const st.Store, name: []const u8) ![]f32 {
    const info = store.get(name) orelse {
        std.debug.print("Missing AF3 tensor: {s}\n", .{name});
        return error.MissingTensor;
    };
    const out = try alloc.alloc(f32, info.numel());
    errdefer alloc.free(out);
    try store.copyAsF32(name, out);
    return out;
}

// ============================================================================
// Weight structs
// ============================================================================

const LayerNormW = struct {
    w: metal.Buffer,
    b: ?metal.Buffer,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, has_bias: bool) !LayerNormW {
        var buf: [256]u8 = undefined;
        const w = try eng.loadF32(store, try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}));
        errdefer w.deinit();
        var b: ?metal.Buffer = null;
        if (has_bias) {
            b = try eng.loadF32(store, try std.fmt.bufPrint(&buf, "{s}.bias", .{prefix}));
        }
        return .{ .w = w, .b = b };
    }
    fn deinit(self: *LayerNormW) void {
        self.w.deinit();
        if (self.b) |bb| bb.deinit();
    }
};

const AdaLnW = struct {
    ln_s: LayerNormW, // no bias
    scale: gpu.Linear, // with bias
    bias: gpu.Linear, // no bias

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !AdaLnW {
        var b: [256]u8 = undefined;
        var ln_s = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.ln_s", .{prefix}), false);
        errdefer ln_s.deinit();
        var sc = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.scale", .{prefix}), true, bf16);
        errdefer sc.deinit();
        var bs = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.bias", .{prefix}), false, bf16);
        errdefer bs.deinit();
        return .{ .ln_s = ln_s, .scale = sc, .bias = bs };
    }
    fn deinit(self: *AdaLnW) void {
        self.ln_s.deinit();
        self.scale.deinit();
        self.bias.deinit();
    }
};

const TransitionW = struct {
    ln: LayerNormW,
    w12: gpu.Linear, // [2*H, C] (first H = swish gate a, second H = value b)
    w3: gpu.Linear, // [C, H]

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !TransitionW {
        var b: [256]u8 = undefined;
        var ln = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.ln", .{prefix}), true);
        errdefer ln.deinit();
        var w12 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.w12", .{prefix}), false, bf16);
        errdefer w12.deinit();
        var w3 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.w3", .{prefix}), false, bf16);
        errdefer w3.deinit();
        return .{ .ln = ln, .w12 = w12, .w3 = w3 };
    }
    fn deinit(self: *TransitionW) void {
        self.ln.deinit();
        self.w12.deinit();
        self.w3.deinit();
    }
};

const CondTransitionW = struct {
    adaln: AdaLnW,
    w12: gpu.Linear,
    w3: gpu.Linear,
    az: gpu.Linear, // with bias (AdaLN-zero)

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !CondTransitionW {
        var b: [256]u8 = undefined;
        var ad = try AdaLnW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.adaln", .{prefix}), bf16);
        errdefer ad.deinit();
        var w12 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.w12", .{prefix}), false, bf16);
        errdefer w12.deinit();
        var w3 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.w3", .{prefix}), false, bf16);
        errdefer w3.deinit();
        var az = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.az", .{prefix}), true, bf16);
        errdefer az.deinit();
        return .{ .adaln = ad, .w12 = w12, .w3 = w3, .az = az };
    }
    fn deinit(self: *CondTransitionW) void {
        self.adaln.deinit();
        self.w12.deinit();
        self.w3.deinit();
        self.az.deinit();
    }
};

const TriMulW = struct {
    ln_in: LayerNormW,
    ln_out: LayerNormW,
    ab_p: gpu.Linear, // [2*C, C] pre-deinterleaved (& incoming swapped for tri_mul_packed)
    ab_g: gpu.Linear, // [2*C, C]
    out_p: gpu.Linear,
    out_g: gpu.Linear,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !TriMulW {
        var b: [256]u8 = undefined;
        var ln_in = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.ln_in", .{prefix}), true);
        errdefer ln_in.deinit();
        var ln_out = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.ln_out", .{prefix}), true);
        errdefer ln_out.deinit();
        var ab_p = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.ab_p", .{prefix}), false, bf16);
        errdefer ab_p.deinit();
        var ab_g = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.ab_g", .{prefix}), false, bf16);
        errdefer ab_g.deinit();
        var out_p = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.out_p", .{prefix}), false, bf16);
        errdefer out_p.deinit();
        var out_g = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.out_g", .{prefix}), false, bf16);
        errdefer out_g.deinit();
        return .{ .ln_in = ln_in, .ln_out = ln_out, .ab_p = ab_p, .ab_g = ab_g, .out_p = out_p, .out_g = out_g };
    }
    fn deinit(self: *TriMulW) void {
        self.ln_in.deinit();
        self.ln_out.deinit();
        self.ab_p.deinit();
        self.ab_g.deinit();
        self.out_p.deinit();
        self.out_g.deinit();
    }
};

const TriAttnW = struct {
    ln: LayerNormW,
    b: gpu.Linear,
    q: gpu.Linear,
    k: gpu.Linear,
    v: gpu.Linear,
    g: gpu.Linear,
    o: gpu.Linear,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !TriAttnW {
        var buf: [256]u8 = undefined;
        var ln = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.ln", .{prefix}), true);
        errdefer ln.deinit();
        var lb = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.b", .{prefix}), false, false);
        errdefer lb.deinit();
        var lq = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.q", .{prefix}), false, bf16);
        errdefer lq.deinit();
        var lk = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.k", .{prefix}), false, bf16);
        errdefer lk.deinit();
        var lv = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.v", .{prefix}), false, bf16);
        errdefer lv.deinit();
        var lg = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.g", .{prefix}), false, bf16);
        errdefer lg.deinit();
        var lo = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.o", .{prefix}), false, bf16);
        errdefer lo.deinit();
        return .{ .ln = ln, .b = lb, .q = lq, .k = lk, .v = lv, .g = lg, .o = lo };
    }
    fn deinit(self: *TriAttnW) void {
        self.ln.deinit();
        self.b.deinit();
        self.q.deinit();
        self.k.deinit();
        self.v.deinit();
        self.g.deinit();
        self.o.deinit();
    }
};

const SingleAttnW = struct {
    ln_z: LayerNormW,
    proj_z: gpu.Linear,
    ln_s: LayerNormW,
    q: gpu.Linear, // with bias
    k: gpu.Linear,
    v: gpu.Linear,
    g: gpu.Linear,
    o: gpu.Linear,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !SingleAttnW {
        var b: [256]u8 = undefined;
        var ln_z = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.ln_z", .{prefix}), true);
        errdefer ln_z.deinit();
        var proj_z = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_z", .{prefix}), false, false);
        errdefer proj_z.deinit();
        var ln_s = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.ln_s", .{prefix}), true);
        errdefer ln_s.deinit();
        var lq = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.q", .{prefix}), true, bf16);
        errdefer lq.deinit();
        var lk = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.k", .{prefix}), false, bf16);
        errdefer lk.deinit();
        var lv = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.v", .{prefix}), false, bf16);
        errdefer lv.deinit();
        var lg = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.g", .{prefix}), false, bf16);
        errdefer lg.deinit();
        var lo = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.o", .{prefix}), false, bf16);
        errdefer lo.deinit();
        return .{ .ln_z = ln_z, .proj_z = proj_z, .ln_s = ln_s, .q = lq, .k = lk, .v = lv, .g = lg, .o = lo };
    }
    fn deinit(self: *SingleAttnW) void {
        self.ln_z.deinit();
        self.proj_z.deinit();
        self.ln_s.deinit();
        self.q.deinit();
        self.k.deinit();
        self.v.deinit();
        self.g.deinit();
        self.o.deinit();
    }
};

const PairformerBlockW = struct {
    tri_out: TriMulW,
    tri_in: TriMulW,
    tri_att_s: TriAttnW,
    tri_att_e: TriAttnW,
    pair_trans: TransitionW,
    single_att: ?SingleAttnW,
    single_trans: ?TransitionW,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, with_single: bool, bf16: bool) !PairformerBlockW {
        var b: [256]u8 = undefined;
        var to = try TriMulW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.tri_mul_out", .{prefix}), bf16);
        errdefer to.deinit();
        var ti = try TriMulW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.tri_mul_in", .{prefix}), bf16);
        errdefer ti.deinit();
        var ts = try TriAttnW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.tri_att_start", .{prefix}), bf16);
        errdefer ts.deinit();
        var te = try TriAttnW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.tri_att_end", .{prefix}), bf16);
        errdefer te.deinit();
        var pt = try TransitionW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.pair_trans", .{prefix}), bf16);
        errdefer pt.deinit();
        var sa: ?SingleAttnW = null;
        var st_w: ?TransitionW = null;
        if (with_single) {
            sa = try SingleAttnW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.single_att", .{prefix}), bf16);
            errdefer sa.?.deinit();
            st_w = try TransitionW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.single_trans", .{prefix}), bf16);
        }
        return .{ .tri_out = to, .tri_in = ti, .tri_att_s = ts, .tri_att_e = te, .pair_trans = pt, .single_att = sa, .single_trans = st_w };
    }
    fn deinit(self: *PairformerBlockW) void {
        self.tri_out.deinit();
        self.tri_in.deinit();
        self.tri_att_s.deinit();
        self.tri_att_e.deinit();
        self.pair_trans.deinit();
        if (self.single_att) |*s| s.deinit();
        if (self.single_trans) |*s| s.deinit();
    }
};

const MsaBlockW = struct {
    // OPM
    opm_ln: LayerNormW,
    opm_left: gpu.Linear,
    opm_right: gpu.Linear,
    opm_out: gpu.Linear, // with bias
    // MSAAttention
    att_ln_m: LayerNormW,
    att_ln_z: LayerNormW,
    att_pair_b: gpu.Linear,
    att_v: gpu.Linear,
    att_g: gpu.Linear,
    att_o: gpu.Linear,
    // MSA Transition
    msa_trans: TransitionW,
    // Pair stack
    pair_stack: PairformerBlockW,

    fn load(eng: *gpu.Engine, store: *const st.Store, idx: usize, bf16: bool) !MsaBlockW {
        var pfx_buf: [64]u8 = undefined;
        var b: [256]u8 = undefined;
        const pfx = try std.fmt.bufPrint(&pfx_buf, "msa.{d}", .{idx});

        var opm_ln = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.opm.ln", .{pfx}), true);
        errdefer opm_ln.deinit();
        var opm_left = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.opm.left", .{pfx}), false, false);
        errdefer opm_left.deinit();
        var opm_right = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.opm.right", .{pfx}), false, false);
        errdefer opm_right.deinit();
        var opm_out = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.opm.out", .{pfx}), true, bf16);
        errdefer opm_out.deinit();

        var att_ln_m = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.att.ln_m", .{pfx}), true);
        errdefer att_ln_m.deinit();
        var att_ln_z = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.att.ln_z", .{pfx}), true);
        errdefer att_ln_z.deinit();
        var att_pair_b = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.att.pair_b", .{pfx}), false, false);
        errdefer att_pair_b.deinit();
        var att_v = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.att.v", .{pfx}), false, false);
        errdefer att_v.deinit();
        var att_g = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.att.g", .{pfx}), false, false);
        errdefer att_g.deinit();
        var att_o = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.att.o", .{pfx}), false, false);
        errdefer att_o.deinit();

        var msa_trans = try TransitionW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.msa_trans", .{pfx}), bf16);
        errdefer msa_trans.deinit();
        var ps = try PairformerBlockW.load(eng, store, pfx, false, bf16);
        errdefer ps.deinit();

        return .{
            .opm_ln = opm_ln,
            .opm_left = opm_left,
            .opm_right = opm_right,
            .opm_out = opm_out,
            .att_ln_m = att_ln_m,
            .att_ln_z = att_ln_z,
            .att_pair_b = att_pair_b,
            .att_v = att_v,
            .att_g = att_g,
            .att_o = att_o,
            .msa_trans = msa_trans,
            .pair_stack = ps,
        };
    }
    fn deinit(self: *MsaBlockW) void {
        self.opm_ln.deinit();
        self.opm_left.deinit();
        self.opm_right.deinit();
        self.opm_out.deinit();
        self.att_ln_m.deinit();
        self.att_ln_z.deinit();
        self.att_pair_b.deinit();
        self.att_v.deinit();
        self.att_g.deinit();
        self.att_o.deinit();
        self.msa_trans.deinit();
        self.pair_stack.deinit();
    }
};

const AtomCrossBlockW = struct {
    pair_b: gpu.Linear, // [4, 16]
    adaln_q: AdaLnW,
    adaln_k: AdaLnW,
    q: gpu.Linear, // with bias
    k: gpu.Linear,
    v: gpu.Linear,
    g: gpu.Linear,
    o: gpu.Linear,
    az: gpu.Linear, // with bias
    ffw: CondTransitionW,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !AtomCrossBlockW {
        var b: [256]u8 = undefined;
        var pair_b = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.pair_b", .{prefix}), false, false);
        errdefer pair_b.deinit();
        var adaln_q = try AdaLnW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.adaln_q", .{prefix}), bf16);
        errdefer adaln_q.deinit();
        var adaln_k = try AdaLnW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.adaln_k", .{prefix}), bf16);
        errdefer adaln_k.deinit();
        var lq = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.att.q", .{prefix}), true, bf16);
        errdefer lq.deinit();
        var lk = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.att.k", .{prefix}), false, bf16);
        errdefer lk.deinit();
        var lv = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.att.v", .{prefix}), false, bf16);
        errdefer lv.deinit();
        var lg = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.att.g", .{prefix}), false, bf16);
        errdefer lg.deinit();
        var lo = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.att.o", .{prefix}), false, bf16);
        errdefer lo.deinit();
        var az = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.att.az", .{prefix}), true, bf16);
        errdefer az.deinit();
        var ffw = try CondTransitionW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.ffw", .{prefix}), bf16);
        errdefer ffw.deinit();
        return .{
            .pair_b = pair_b,
            .adaln_q = adaln_q,
            .adaln_k = adaln_k,
            .q = lq,
            .k = lk,
            .v = lv,
            .g = lg,
            .o = lo,
            .az = az,
            .ffw = ffw,
        };
    }
    fn deinit(self: *AtomCrossBlockW) void {
        self.pair_b.deinit();
        self.adaln_q.deinit();
        self.adaln_k.deinit();
        self.q.deinit();
        self.k.deinit();
        self.v.deinit();
        self.g.deinit();
        self.o.deinit();
        self.az.deinit();
        self.ffw.deinit();
    }
};

const AtomCrossTransW = struct {
    pair_ln: LayerNormW, // no bias (16,)
    blocks: [n_atom_blocks]AtomCrossBlockW,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !AtomCrossTransW {
        var b: [256]u8 = undefined;
        var pair_ln = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.pair_ln", .{prefix}), false);
        errdefer pair_ln.deinit();
        var blocks: [n_atom_blocks]AtomCrossBlockW = undefined;
        var loaded: usize = 0;
        errdefer for (0..loaded) |i| blocks[i].deinit();
        for (0..n_atom_blocks) |i| {
            blocks[i] = try AtomCrossBlockW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.blocks.{d}", .{ prefix, i }), bf16);
            loaded += 1;
        }
        return .{ .pair_ln = pair_ln, .blocks = blocks };
    }
    fn deinit(self: *AtomCrossTransW) void {
        self.pair_ln.deinit();
        for (&self.blocks) |*bl| bl.deinit();
    }
};

const AtomEncW = struct {
    ref_pos: gpu.Linear, // [128, 3]
    ref_mask: gpu.Linear, // [128, 1]
    ref_element: gpu.Linear, // [128, 128]
    ref_charge: gpu.Linear, // [128, 1]
    ref_atom_name: gpu.Linear, // [128, 256]
    pair_offsets_w: metal.Buffer, // [16, 3] F32
    pair_distances_w: metal.Buffer, // [16] F32
    pair_valid_w: metal.Buffer, // [16] F32
    s2p_row: gpu.Linear, // [16, 128]
    s2p_col: gpu.Linear, // [16, 128]
    pair_mlp_1: gpu.Linear,
    pair_mlp_2: gpu.Linear,
    pair_mlp_3: gpu.Linear,
    trunk_s_ln: ?LayerNormW,
    trunk_s_proj: ?gpu.Linear,
    trunk_z_ln: ?LayerNormW,
    trunk_z_proj: ?gpu.Linear,
    pos_to_feat: ?gpu.Linear, // [128, 3]
    proj_aggr: gpu.Linear, // [384 or 768, 128]
    trans: AtomCrossTransW,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, has_coords: bool, bf16: bool) !AtomEncW {
        var b: [256]u8 = undefined;
        var ref_pos = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.ref_pos", .{prefix}), false, false);
        errdefer ref_pos.deinit();
        var ref_mask = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.ref_mask", .{prefix}), false, false);
        errdefer ref_mask.deinit();
        var ref_element = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.ref_element", .{prefix}), false, bf16);
        errdefer ref_element.deinit();
        var ref_charge = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.ref_charge", .{prefix}), false, false);
        errdefer ref_charge.deinit();
        var ref_atom_name = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.ref_atom_name", .{prefix}), false, bf16);
        errdefer ref_atom_name.deinit();

        const po_w = try eng.loadF32(store, try std.fmt.bufPrint(&b, "{s}.pair_offsets.weight", .{prefix}));
        errdefer po_w.deinit();
        const pd_w = try eng.loadF32(store, try std.fmt.bufPrint(&b, "{s}.pair_distances.weight", .{prefix}));
        errdefer pd_w.deinit();
        const pv_w = try eng.loadF32(store, try std.fmt.bufPrint(&b, "{s}.pair_valid.weight", .{prefix}));
        errdefer pv_w.deinit();

        var s2p_row = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.s2p_row", .{prefix}), false, false);
        errdefer s2p_row.deinit();
        var s2p_col = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.s2p_col", .{prefix}), false, false);
        errdefer s2p_col.deinit();
        var m1 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.pair_mlp_1", .{prefix}), false, false);
        errdefer m1.deinit();
        var m2 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.pair_mlp_2", .{prefix}), false, false);
        errdefer m2.deinit();
        var m3 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.pair_mlp_3", .{prefix}), false, false);
        errdefer m3.deinit();

        var trunk_s_ln: ?LayerNormW = null;
        var trunk_s_proj: ?gpu.Linear = null;
        var trunk_z_ln: ?LayerNormW = null;
        var trunk_z_proj: ?gpu.Linear = null;
        var pos_to_feat: ?gpu.Linear = null;
        if (has_coords) {
            trunk_s_ln = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.trunk_s_ln", .{prefix}), false);
            errdefer trunk_s_ln.?.deinit();
            trunk_s_proj = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.trunk_s_proj", .{prefix}), false, bf16);
            errdefer trunk_s_proj.?.deinit();
            trunk_z_ln = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.trunk_z_ln", .{prefix}), false);
            errdefer trunk_z_ln.?.deinit();
            trunk_z_proj = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.trunk_z_proj", .{prefix}), false, false);
            errdefer trunk_z_proj.?.deinit();
            pos_to_feat = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.pos_to_feat", .{prefix}), false, false);
            errdefer pos_to_feat.?.deinit();
        }
        var proj_aggr = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_aggr", .{prefix}), false, bf16);
        errdefer proj_aggr.deinit();
        var trans = try AtomCrossTransW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.trans", .{prefix}), bf16);
        errdefer trans.deinit();

        return .{
            .ref_pos = ref_pos,
            .ref_mask = ref_mask,
            .ref_element = ref_element,
            .ref_charge = ref_charge,
            .ref_atom_name = ref_atom_name,
            .pair_offsets_w = po_w,
            .pair_distances_w = pd_w,
            .pair_valid_w = pv_w,
            .s2p_row = s2p_row,
            .s2p_col = s2p_col,
            .pair_mlp_1 = m1,
            .pair_mlp_2 = m2,
            .pair_mlp_3 = m3,
            .trunk_s_ln = trunk_s_ln,
            .trunk_s_proj = trunk_s_proj,
            .trunk_z_ln = trunk_z_ln,
            .trunk_z_proj = trunk_z_proj,
            .pos_to_feat = pos_to_feat,
            .proj_aggr = proj_aggr,
            .trans = trans,
        };
    }
    fn deinit(self: *AtomEncW) void {
        self.ref_pos.deinit();
        self.ref_mask.deinit();
        self.ref_element.deinit();
        self.ref_charge.deinit();
        self.ref_atom_name.deinit();
        self.pair_offsets_w.deinit();
        self.pair_distances_w.deinit();
        self.pair_valid_w.deinit();
        self.s2p_row.deinit();
        self.s2p_col.deinit();
        self.pair_mlp_1.deinit();
        self.pair_mlp_2.deinit();
        self.pair_mlp_3.deinit();
        if (self.trunk_s_ln) |*x| x.deinit();
        if (self.trunk_s_proj) |*x| x.deinit();
        if (self.trunk_z_ln) |*x| x.deinit();
        if (self.trunk_z_proj) |*x| x.deinit();
        if (self.pos_to_feat) |*x| x.deinit();
        self.proj_aggr.deinit();
        self.trans.deinit();
    }
};

const DiffBlockW = struct {
    pair_b: gpu.Linear, // [16, 128]
    adaln: AdaLnW,
    q: gpu.Linear, // with bias
    k: gpu.Linear,
    v: gpu.Linear,
    g: gpu.Linear,
    o: gpu.Linear,
    az: gpu.Linear, // with bias
    ffw: CondTransitionW,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !DiffBlockW {
        var b: [256]u8 = undefined;
        var pair_b = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.pair_b", .{prefix}), false, false);
        errdefer pair_b.deinit();
        var adaln = try AdaLnW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.adaln", .{prefix}), bf16);
        errdefer adaln.deinit();
        var lq = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.att.q", .{prefix}), true, bf16);
        errdefer lq.deinit();
        var lk = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.att.k", .{prefix}), false, bf16);
        errdefer lk.deinit();
        var lv = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.att.v", .{prefix}), false, bf16);
        errdefer lv.deinit();
        var lg = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.att.g", .{prefix}), false, bf16);
        errdefer lg.deinit();
        var lo = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.att.o", .{prefix}), false, bf16);
        errdefer lo.deinit();
        var az = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.att.az", .{prefix}), true, bf16);
        errdefer az.deinit();
        var ffw = try CondTransitionW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.ffw", .{prefix}), bf16);
        errdefer ffw.deinit();
        return .{ .pair_b = pair_b, .adaln = adaln, .q = lq, .k = lk, .v = lv, .g = lg, .o = lo, .az = az, .ffw = ffw };
    }
    fn deinit(self: *DiffBlockW) void {
        self.pair_b.deinit();
        self.adaln.deinit();
        self.q.deinit();
        self.k.deinit();
        self.v.deinit();
        self.g.deinit();
        self.o.deinit();
        self.az.deinit();
        self.ffw.deinit();
    }
};

// ============================================================================
// Input builder (protein / DNA / RNA / ligand + optional per-chain A3M MSA)
// ============================================================================

pub const ChainSpec = boltz2.ChainInput;

fn padName4(name: []const u8) [4]u8 {
    var out = [4]u8{ ' ', ' ', ' ', ' ' };
    const n = @min(name.len, 4);
    for (0..n) |i| out[i] = name[i];
    return out;
}

fn makeAtomRecord(is_het: bool, chain: u8, entity_id: u32, res_seq: u32, res_name: []const u8, atom_name: []const u8, elem: u8) boltz2.AtomRecord {
    var rn = [8]u8{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const rlen = @min(res_name.len, 8);
    @memcpy(rn[0..rlen], res_name[0..rlen]);
    var an = [4]u8{ ' ', ' ', ' ', ' ' };
    const alen = @min(atom_name.len, 4);
    @memcpy(an[0..alen], atom_name[0..alen]);
    return .{
        .is_het = is_het,
        .element = elem,
        .atom_name = an,
        .atom_name_len = @intCast(alen),
        .comp_id = rn,
        .comp_id_len = @intCast(rlen),
        .chain_id = chain,
        .entity_id = entity_id,
        .resseq = res_seq,
    };
}

/// AF3 POLYMER_TYPES_WITH_UNKNOWN_AND_GAP (31 classes):
/// 0..19: ARNDCQEGHILKMFPSTWYV, 20: UNK, 21: GAP ('-'),
/// 22..25: RNA A,G,C,U, 26..29: DNA DA,DG,DC,DT, 30: UNK_NUCLEIC.
fn msaProtCharToAf3Id(ch: u8) u32 {
    const c = std.ascii.toUpper(ch);
    if (c == '-' or c == '.') return 21; // GAP
    if (aa.lookup(c)) |tmpl| return tmpl.restype_idx;
    return 20; // UNK
}

pub const Af3Input = struct {
    allocator: Allocator,
    n_tokens: u32,
    n_atoms_real: u32,
    n_atoms_pad: u32,
    n_msa: u32,

    // Atom features on GPU
    ref_pos: metal.Buffer, // [N_pad, 3]
    ref_mask: metal.Buffer, // [N_pad, 1]
    ref_element: metal.Buffer, // [N_pad, 128] (one-hot at atomic number z_el directly!)
    ref_charge: metal.Buffer, // [N_pad, 1] (asinh(charge))
    ref_atom_name: metal.Buffer, // [N_pad, 256] (4 x 64 one-hot of ord(c)-32)
    atom_mask: metal.Buffer, // [N_pad]
    atom_uid: metal.Buffer, // [N_pad] u32
    atom_to_token: metal.Buffer, // [N_pad] u32
    atom_tokatom: metal.Buffer, // [N_pad] u32 (dense-24 slot index)
    pool_idx: metal.Buffer, // [T, 24] u32
    pool_w: metal.Buffer, // [T, 24] f32

    // Token / Pair / MSA features on GPU
    tok_head: metal.Buffer, // [T, 63] = [aatype_onehot(31) | profile(31) | del_mean(1)]
    relp: metal.Buffer, // [T*T, 139]
    bond: metal.Buffer, // [T*T, 1]
    msa_feat: metal.Buffer, // [S*T, 34]
    msa_mask: metal.Buffer, // [S*T]

    // Host metadata
    rep_atom_idx: []u32, // [T] pseudo-beta atom index (CA for GLY, CB for AA, C4/C2 for NA, self for ligand)
    token_asym_id: []u32, // [T]
    atom_records: []boltz2.AtomRecord, // [N_real]
    ligand_bonds: [][2]u32, // [n_bonds] atom indices for CONECT/CIF

    pub fn deinit(self: *Af3Input) void {
        self.ref_pos.deinit();
        self.ref_mask.deinit();
        self.ref_element.deinit();
        self.ref_charge.deinit();
        self.ref_atom_name.deinit();
        self.atom_mask.deinit();
        self.atom_uid.deinit();
        self.atom_to_token.deinit();
        self.atom_tokatom.deinit();
        self.pool_idx.deinit();
        self.pool_w.deinit();
        self.tok_head.deinit();
        self.relp.deinit();
        self.bond.deinit();
        self.msa_feat.deinit();
        self.msa_mask.deinit();
        self.allocator.free(self.rep_atom_idx);
        self.allocator.free(self.token_asym_id);
        self.allocator.free(self.atom_records);
        self.allocator.free(self.ligand_bonds);
        self.* = undefined;
    }

    pub fn build(
        allocator: Allocator,
        eng: *gpu.Engine,
        chains: []const ChainSpec,
        chain_msas: ?[]const ?*const msa_mod.Msa,
        max_msa_rows: u32,
    ) !Af3Input {
        var asym_list: std.ArrayList(u32) = .empty;
        defer asym_list.deinit(allocator);
        var entity_list: std.ArrayList(u32) = .empty;
        defer entity_list.deinit(allocator);
        var sym_list: std.ArrayList(u32) = .empty;
        defer sym_list.deinit(allocator);
        var res_idx_list: std.ArrayList(u32) = .empty;
        defer res_idx_list.deinit(allocator);
        var restype_list: std.ArrayList(u32) = .empty;
        defer restype_list.deinit(allocator);
        var rep_atom_list: std.ArrayList(u32) = .empty;
        errdefer rep_atom_list.deinit(allocator);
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
        var tokatom_arr: std.ArrayList(u32) = .empty;
        defer tokatom_arr.deinit(allocator);
        var records: std.ArrayList(boltz2.AtomRecord) = .empty;
        errdefer records.deinit(allocator);

        var bond_tok_pairs: std.ArrayList([2]u32) = .empty;
        defer bond_tok_pairs.deinit(allocator);
        var bond_atom_pairs: std.ArrayList([2]u32) = .empty;
        errdefer bond_atom_pairs.deinit(allocator);

        // Entity & symmetry ID assignment (1-based)
        var entity_ids = try allocator.alloc(u32, chains.len);
        defer allocator.free(entity_ids);
        var sym_ids = try allocator.alloc(u32, chains.len);
        defer allocator.free(sym_ids);
        var next_entity: u32 = 1;
        for (chains, 0..) |ch, ci| {
            var found: ?u32 = null;
            var sym_cnt: u32 = 1;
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
                        .ligand => |pl| blk: {
                            if (l.atoms.len != pl.atoms.len or l.bonds.len != pl.bonds.len) break :blk false;
                            var eq = true;
                            for (l.atoms, pl.atoms) |a1, a2| {
                                if (a1.element != a2.element) {
                                    eq = false;
                                    break;
                                }
                            }
                            if (eq) {
                                for (l.bonds, pl.bonds) |b1, b2| {
                                    if (b1.a1 != b2.a1 or b1.a2 != b2.a2 or b1.boltz_type != b2.boltz_type) {
                                        eq = false;
                                        break;
                                    }
                                }
                            }
                            break :blk eq;
                        },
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
                sym_ids[ci] = 1;
                next_entity += 1;
            }
        }

        var next_uid: u32 = 1;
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

                        var mean: [3]f32 = .{ 0, 0, 0 };
                        for (tmpl.atoms) |at| {
                            mean[0] += at.ref_pos[0];
                            mean[1] += at.ref_pos[1];
                            mean[2] += at.ref_pos[2];
                        }
                        const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(tmpl.atoms.len));
                        mean[0] *= inv_n;
                        mean[1] *= inv_n;
                        mean[2] *= inv_n;

                        var rep_idx: u32 = @intCast(ref_pos_arr.items.len);
                        const rep_name: []const u8 = if (std.mem.eql(u8, &tmpl.code3, "GLY")) "CA" else "CB";
                        for (tmpl.atoms, 0..) |at, ai| {
                            const atom_idx: u32 = @intCast(ref_pos_arr.items.len);
                            if (std.mem.eql(u8, at.name, rep_name)) rep_idx = atom_idx;
                            try ref_pos_arr.append(allocator, .{ at.ref_pos[0] - mean[0], at.ref_pos[1] - mean[1], at.ref_pos[2] - mean[2] });
                            try ref_chg_arr.append(allocator, at.charge);
                            try ref_elem_arr.append(allocator, at.element);
                            try ref_name_arr.append(allocator, padName4(at.name));
                            try uid_arr.append(allocator, uid);
                            try a2t_arr.append(allocator, tok_idx);
                            try tokatom_arr.append(allocator, @intCast(ai));
                            try records.append(allocator, makeAtomRecord(false, chain_char, eid, @intCast(ri + 1), &tmpl.code3, at.name, at.element));
                        }
                        try asym_list.append(allocator, asym_id);
                        try entity_list.append(allocator, eid);
                        try sym_list.append(allocator, sid);
                        try res_idx_list.append(allocator, @intCast(ri + 1));
                        try restype_list.append(allocator, tmpl.restype_idx);
                        try rep_atom_list.append(allocator, rep_idx);
                        try tok_chain_idx.append(allocator, ci);
                        try tok_local_res.append(allocator, ri);
                        try tok_is_prot.append(allocator, true);
                    }
                },
                .rna => |seq| {
                    for (seq, 0..) |raw_c, ri| {
                        const c = std.ascii.toUpper(raw_c);
                        const tmpl = nuc.getRna(c) orelse return error.InvalidResidue;
                        const tok_idx: u32 = @intCast(restype_list.items.len);
                        const uid = next_uid;
                        next_uid += 1;
                        // AF3 POLYMER_TYPES_WITH_UNKNOWN_AND_GAP: RNA A=22, G=23, C=24, U=25, N=30
                        const rt: u32 = switch (c) {
                            'A' => 22,
                            'G' => 23,
                            'C' => 24,
                            'U' => 25,
                            else => 30,
                        };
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
                        const base_atom: u32 = @intCast(ref_pos_arr.items.len);
                        const rep_idx = base_atom + tmpl.disto_idx;
                        for (tmpl.atoms, 0..) |at, ai| {
                            try ref_pos_arr.append(allocator, .{ at.pos[0] - mean[0], at.pos[1] - mean[1], at.pos[2] - mean[2] });
                            try ref_chg_arr.append(allocator, at.charge);
                            try ref_elem_arr.append(allocator, at.element);
                            try ref_name_arr.append(allocator, padName4(at.name));
                            try uid_arr.append(allocator, uid);
                            try a2t_arr.append(allocator, tok_idx);
                            // CCD order for nucleotides has OP3 at slot 0 and P at slot 1
                            try tokatom_arr.append(allocator, @intCast(@min(ai + 1, max_tokatoms - 1)));
                            try records.append(allocator, makeAtomRecord(false, chain_char, eid, @intCast(ri + 1), tmpl.comp_id, at.name, at.element));
                        }
                        try asym_list.append(allocator, asym_id);
                        try entity_list.append(allocator, eid);
                        try sym_list.append(allocator, sid);
                        try res_idx_list.append(allocator, @intCast(ri + 1));
                        try restype_list.append(allocator, rt);
                        try rep_atom_list.append(allocator, rep_idx);
                        try tok_chain_idx.append(allocator, ci);
                        try tok_local_res.append(allocator, ri);
                        try tok_is_prot.append(allocator, false);
                    }
                },
                .dna => |seq| {
                    for (seq, 0..) |raw_c, ri| {
                        const c = std.ascii.toUpper(raw_c);
                        const tmpl = nuc.getDna(c) orelse return error.InvalidResidue;
                        const tok_idx: u32 = @intCast(restype_list.items.len);
                        const uid = next_uid;
                        next_uid += 1;
                        // AF3 POLYMER_TYPES_WITH_UNKNOWN_AND_GAP: DNA DA=26, DG=27, DC=28, DT=29, N=30
                        const rt: u32 = switch (c) {
                            'A' => 26,
                            'G' => 27,
                            'C' => 28,
                            'T' => 29,
                            else => 30,
                        };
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
                        const base_atom: u32 = @intCast(ref_pos_arr.items.len);
                        const rep_idx = base_atom + tmpl.disto_idx;
                        for (tmpl.atoms, 0..) |at, ai| {
                            try ref_pos_arr.append(allocator, .{ at.pos[0] - mean[0], at.pos[1] - mean[1], at.pos[2] - mean[2] });
                            try ref_chg_arr.append(allocator, at.charge);
                            try ref_elem_arr.append(allocator, at.element);
                            try ref_name_arr.append(allocator, padName4(at.name));
                            try uid_arr.append(allocator, uid);
                            try a2t_arr.append(allocator, tok_idx);
                            try tokatom_arr.append(allocator, @intCast(@min(ai + 1, max_tokatoms - 1)));
                            try records.append(allocator, makeAtomRecord(false, chain_char, eid, @intCast(ri + 1), tmpl.comp_id, at.name, at.element));
                        }
                        try asym_list.append(allocator, asym_id);
                        try entity_list.append(allocator, eid);
                        try sym_list.append(allocator, sid);
                        try res_idx_list.append(allocator, @intCast(ri + 1));
                        try restype_list.append(allocator, rt);
                        try rep_atom_list.append(allocator, rep_idx);
                        try tok_chain_idx.append(allocator, ci);
                        try tok_local_res.append(allocator, ri);
                        try tok_is_prot.append(allocator, false);
                    }
                },
                .ligand => |lig| {
                    const uid = next_uid;
                    next_uid += 1;
                    const base_tok: u32 = @intCast(restype_list.items.len);
                    const base_atom: u32 = @intCast(ref_pos_arr.items.len);
                    var mean: [3]f32 = .{ 0, 0, 0 };
                    for (lig.atoms) |at| {
                        mean[0] += at.pos[0];
                        mean[1] += at.pos[1];
                        mean[2] += at.pos[2];
                    }
                    const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(@max(lig.atoms.len, 1)));
                    mean[0] *= inv_n;
                    mean[1] *= inv_n;
                    mean[2] *= inv_n;
                    for (lig.atoms, 0..) |at, ai| {
                        const tok_idx: u32 = base_tok + @as(u32, @intCast(ai));
                        const atom_idx: u32 = @intCast(ref_pos_arr.items.len);
                        const aname = at.nameSlice();
                        try ref_pos_arr.append(allocator, .{ at.pos[0] - mean[0], at.pos[1] - mean[1], at.pos[2] - mean[2] });
                        try ref_chg_arr.append(allocator, at.charge);
                        try ref_elem_arr.append(allocator, at.element);
                        try ref_name_arr.append(allocator, padName4(aname));
                        try uid_arr.append(allocator, uid);
                        try a2t_arr.append(allocator, tok_idx);
                        try tokatom_arr.append(allocator, 0);
                        try records.append(allocator, makeAtomRecord(true, chain_char, eid, 1, lig.comp_id, aname, at.element));

                        try asym_list.append(allocator, asym_id);
                        try entity_list.append(allocator, eid);
                        try sym_list.append(allocator, sid);
                        try res_idx_list.append(allocator, 1); // all atoms of same ligand share residue_index
                        try restype_list.append(allocator, 20); // UNK
                        try rep_atom_list.append(allocator, atom_idx);
                        try tok_chain_idx.append(allocator, ci);
                        try tok_local_res.append(allocator, ai);
                        try tok_is_prot.append(allocator, false);
                    }
                    for (lig.bonds) |bd| {
                        try bond_tok_pairs.append(allocator, .{ base_tok + bd.a1, base_tok + bd.a2 });
                        try bond_atom_pairs.append(allocator, .{ base_atom + bd.a1, base_atom + bd.a2 });
                    }
                },
            }
        }

        const T: u32 = @intCast(restype_list.items.len);
        const N_real: u32 = @intCast(ref_pos_arr.items.len);
        const N_pad: u32 = ((N_real + w_q - 1) / w_q) * w_q;

        // Upload atom feature buffers
        const ref_pos_buf = try eng.allocF32(@as(usize, N_pad) * 3);
        errdefer ref_pos_buf.deinit();
        const ref_mask_buf = try eng.allocF32(N_pad);
        errdefer ref_mask_buf.deinit();
        const ref_elem_buf = try eng.allocF32(@as(usize, N_pad) * 128);
        errdefer ref_elem_buf.deinit();
        const ref_chg_buf = try eng.allocF32(N_pad);
        errdefer ref_chg_buf.deinit();
        const ref_name_buf = try eng.allocF32(@as(usize, N_pad) * 256);
        errdefer ref_name_buf.deinit();
        const atom_mask_buf = try eng.allocF32(N_pad);
        errdefer atom_mask_buf.deinit();
        const atom_uid_buf = try eng.allocU32(N_pad);
        errdefer atom_uid_buf.deinit();
        const a2t_buf = try eng.allocU32(N_pad);
        errdefer a2t_buf.deinit();
        const tokatom_buf = try eng.allocU32(N_pad);
        errdefer tokatom_buf.deinit();

        const rp_s = ref_pos_buf.slice(f32);
        @memset(rp_s, 0);
        const rm_s = ref_mask_buf.slice(f32);
        @memset(rm_s, 0);
        const re_s = ref_elem_buf.slice(f32);
        @memset(re_s, 0);
        const rc_s = ref_chg_buf.slice(f32);
        @memset(rc_s, 0);
        const rn_s = ref_name_buf.slice(f32);
        @memset(rn_s, 0);
        const am_s = atom_mask_buf.slice(f32);
        @memset(am_s, 0);
        const uid_s = atom_uid_buf.slice(u32);
        @memset(uid_s, 0);
        const a2t_s = a2t_buf.slice(u32);
        @memset(a2t_s, 0);
        const ta_s = tokatom_buf.slice(u32);
        @memset(ta_s, 0);

        for (0..N_real) |i| {
            rp_s[i * 3 + 0] = ref_pos_arr.items[i][0];
            rp_s[i * 3 + 1] = ref_pos_arr.items[i][1];
            rp_s[i * 3 + 2] = ref_pos_arr.items[i][2];
            rm_s[i] = 1.0;
            rc_s[i] = std.math.asinh(ref_chg_arr.items[i]);
            am_s[i] = 1.0;
            uid_s[i] = uid_arr.items[i];
            a2t_s[i] = a2t_arr.items[i];
            ta_s[i] = tokatom_arr.items[i];

            // CRITICAL: AF3 encodes atomic number directly (`jax.nn.one_hot(element, 128)`), NOT z-1!
            const z_el = ref_elem_arr.items[i];
            if (z_el < 128) re_s[i * 128 + z_el] = 1.0;

            const nm = ref_name_arr.items[i];
            for (0..4) |ci| {
                const code: usize = if (nm[ci] >= 32) @min(@as(usize, nm[ci] - 32), 63) else 0;
                rn_s[i * 256 + ci * 64 + code] = 1.0;
            }
        }

        // Token pooling tables [T, 24]
        const pool_idx_buf = try eng.allocU32(@as(usize, T) * max_tokatoms);
        errdefer pool_idx_buf.deinit();
        const pool_w_buf = try eng.allocF32(@as(usize, T) * max_tokatoms);
        errdefer pool_w_buf.deinit();
        const pidx = pool_idx_buf.slice(u32);
        const pw = pool_w_buf.slice(f32);
        @memset(pidx, 0);
        @memset(pw, 0);
        const counts = try allocator.alloc(u32, T);
        defer allocator.free(counts);
        @memset(counts, 0);
        for (0..N_real) |i| {
            const t = a2t_arr.items[i];
            const slot = counts[t];
            if (slot < max_tokatoms) {
                pidx[@as(usize, t) * max_tokatoms + slot] = @intCast(i);
                counts[t] = slot + 1;
            }
        }
        for (0..T) |t| {
            const cnt = counts[t];
            if (cnt > 0) {
                const inv: f32 = 1.0 / @as(f32, @floatFromInt(cnt));
                for (0..cnt) |s| pw[t * max_tokatoms + s] = inv;
            }
        }

        // Build MSA + profile + deletion_mean
        var n_msa: u32 = 1;
        if (chain_msas) |cm| {
            var extra: u32 = 0;
            for (cm) |opt_m| {
                if (opt_m) |m| {
                    if (m.rows.len > 1) extra += @intCast(m.rows.len - 1);
                }
            }
            n_msa = @min(1 + extra, @max(max_msa_rows, 1));
        }

        const msa_feat_buf = try eng.allocF32(@as(usize, n_msa) * T * msa_feat_dim);
        errdefer msa_feat_buf.deinit();
        const msa_mask_buf = try eng.allocF32(@as(usize, n_msa) * T);
        errdefer msa_mask_buf.deinit();
        const mf_s = msa_feat_buf.slice(f32);
        @memset(mf_s, 0);
        @memset(msa_mask_buf.slice(f32), 1.0);

        // Row 0: query sequence
        for (0..T) |t| {
            mf_s[t * msa_feat_dim + restype_list.items[t]] = 1.0;
        }
        // Extra MSA rows (round-robin block-diagonal unpaired per chain, gap=21 elsewhere, supports protein & RNA)
        const del_sum_tok = try allocator.alloc(f64, T);
        defer allocator.free(del_sum_tok);
        const msa_cnt_tok = try allocator.alloc(usize, T);
        defer allocator.free(msa_cnt_tok);
        @memset(del_sum_tok, 0.0);
        @memset(msa_cnt_tok, 1); // query row

        if (chain_msas) |cm| {
            const next_ri = try allocator.alloc(usize, cm.len);
            defer allocator.free(next_ri);
            @memset(next_ri, 1);

            var row_cursor: u32 = 1;
            while (row_cursor < n_msa) {
                var progressed = false;
                for (cm, 0..) |opt_m, ci| {
                    if (row_cursor >= n_msa) break;
                    const m = opt_m orelse continue;
                    const ri = next_ri[ci];
                    if (ri >= m.rows.len) continue;
                    next_ri[ci] = ri + 1;
                    progressed = true;

                    const row_base = @as(usize, row_cursor) * T * msa_feat_dim;
                    for (0..T) |t| {
                        const rt_q = restype_list.items[t];
                        const is_rna_tok = (rt_q >= 22 and rt_q <= 25);
                        if (tok_chain_idx.items[t] == ci and (tok_is_prot.items[t] or is_rna_tok)) {
                            const lpos = tok_local_res.items[t];
                            const ch_aa: u8 = if (lpos < m.rows[ri].len) m.rows[ri][lpos] else '-';
                            const code: u32 = if (tok_is_prot.items[t])
                                msaProtCharToAf3Id(ch_aa)
                            else switch (std.ascii.toUpper(ch_aa)) {
                                'A' => 22,
                                'C' => 23,
                                'G' => 24,
                                'U', 'T' => 25,
                                '-' => 21,
                                else => 20,
                            };
                            mf_s[row_base + t * msa_feat_dim + code] = 1.0;
                            const dcnt: u16 = if (ri < m.deletions.len and lpos < m.deletions[ri].len) m.deletions[ri][lpos] else 0;
                            del_sum_tok[t] += @floatFromInt(dcnt);
                            msa_cnt_tok[t] += 1;
                            if (dcnt > 0) {
                                mf_s[row_base + t * msa_feat_dim + 32] = 1.0;
                                mf_s[row_base + t * msa_feat_dim + 33] = (2.0 / std.math.pi) * std.math.atan(@as(f32, @floatFromInt(dcnt)) / 3.0);
                            }
                        } else {
                            mf_s[row_base + t * msa_feat_dim + 21] = 1.0; // AF3 GAP = 21!
                        }
                    }
                    row_cursor += 1;
                }
                if (!progressed) break;
            }
            n_msa = row_cursor;
        }

        // Token head [T, 63] = [aatype_onehot(31) | profile(31) | deletion_mean(1)]
        const tok_head_buf = try eng.allocF32(@as(usize, T) * 63);
        errdefer tok_head_buf.deinit();
        const th_s = tok_head_buf.slice(f32);
        @memset(th_s, 0);
        const inv_s: f32 = 1.0 / @as(f32, @floatFromInt(n_msa));
        for (0..T) |t| {
            th_s[t * 63 + restype_list.items[t]] = 1.0;
            for (0..n_msa) |s| {
                const mbase = (s * T + t) * msa_feat_dim;
                for (0..num_restypes) |k| th_s[t * 63 + 31 + k] += mf_s[mbase + k] * inv_s;
            }
            th_s[t * 63 + 62] = @floatCast(del_sum_tok[t] / @as(f64, @floatFromInt(@max(msa_cnt_tok[t], 1))));
        }

        // RelativePositionEncoding [T*T, 139]
        const relp_buf = try eng.allocF32(@as(usize, T) * T * relp_dim);
        errdefer relp_buf.deinit();
        const rp2 = relp_buf.slice(f32);
        @memset(rp2, 0);
        for (0..T) |i| {
            for (0..T) |j| {
                const base = (i * T + j) * relp_dim;
                const same_chain = asym_list.items[i] == asym_list.items[j];
                const same_res = res_idx_list.items[i] == res_idx_list.items[j];
                const same_ent = entity_list.items[i] == entity_list.items[j];
                const d_res: usize = if (same_chain) blk: {
                    const diff: i64 = @as(i64, res_idx_list.items[i]) - @as(i64, res_idx_list.items[j]) + 32;
                    break :blk @intCast(std.math.clamp(diff, 0, 64));
                } else 65;
                rp2[base + d_res] = 1.0;

                const d_tok: usize = if (same_chain and same_res) blk: {
                    const diff: i64 = @as(i64, @intCast(i)) - @as(i64, @intCast(j)) + 32;
                    break :blk @intCast(std.math.clamp(diff, 0, 64));
                } else 65;
                rp2[base + 66 + d_tok] = 1.0;

                if (same_ent) rp2[base + 132] = 1.0;

                const d_sym: usize = if (same_ent) blk: {
                    const diff: i64 = @as(i64, sym_list.items[i]) - @as(i64, sym_list.items[j]) + 2;
                    break :blk @intCast(std.math.clamp(diff, 0, 4));
                } else 5;
                rp2[base + 133 + d_sym] = 1.0;
            }
        }

        // Covalent bond contact matrix [T*T, 1]
        const bond_buf = try eng.allocF32(@as(usize, T) * T);
        errdefer bond_buf.deinit();
        const bd_s = bond_buf.slice(f32);
        @memset(bd_s, 0);
        for (bond_tok_pairs.items) |pr| {
            const a = pr[0];
            const b = pr[1];
            if (a < T and b < T and !(a == 0 and b == 0)) {
                bd_s[@as(usize, a) * T + b] = 1.0;
                bd_s[@as(usize, b) * T + a] = 1.0;
            }
        }

        const asym_host = try allocator.dupe(u32, asym_list.items);
        errdefer allocator.free(asym_host);

        return .{
            .allocator = allocator,
            .n_tokens = T,
            .n_atoms_real = N_real,
            .n_atoms_pad = N_pad,
            .n_msa = n_msa,
            .ref_pos = ref_pos_buf,
            .ref_mask = ref_mask_buf,
            .ref_element = ref_elem_buf,
            .ref_charge = ref_chg_buf,
            .ref_atom_name = ref_name_buf,
            .atom_mask = atom_mask_buf,
            .atom_uid = atom_uid_buf,
            .atom_to_token = a2t_buf,
            .atom_tokatom = tokatom_buf,
            .pool_idx = pool_idx_buf,
            .pool_w = pool_w_buf,
            .tok_head = tok_head_buf,
            .relp = relp_buf,
            .bond = bond_buf,
            .msa_feat = msa_feat_buf,
            .msa_mask = msa_mask_buf,
            .rep_atom_idx = try rep_atom_list.toOwnedSlice(allocator),
            .token_asym_id = asym_host,
            .atom_records = try records.toOwnedSlice(allocator),
            .ligand_bonds = try bond_atom_pairs.toOwnedSlice(allocator),
        };
    }

    /// Inject symmetric covalent bond features (e.g. AF3 `bondedAtomPairs`, Boltz `bond`,
    /// or `cyclic: true` head-to-tail peptide bonds) directly into `bond [T*T, 1]`.
    pub fn addTokenBonds(self: *Af3Input, pairs: []const [2]u32) void {
        const T: usize = self.n_tokens;
        const bd_s = self.bond.slice(f32);
        for (pairs) |pr| {
            const a = pr[0];
            const b = pr[1];
            if (a < T and b < T and a != b) {
                bd_s[@as(usize, a) * T + b] = 1.0;
                bd_s[@as(usize, b) * T + a] = 1.0;
            }
        }
    }

    pub fn writePdb(self: *const Af3Input, allocator: Allocator, coords: []const f32, plddt_atom: ?[]const f32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        const w = out.writer(allocator);
        for (self.atom_records, 0..) |rec, i| {
            const bfac: f32 = if (plddt_atom) |p| p[i] * 100.0 else 0.0;
            const kind = if (rec.is_het) "HETATM" else "ATOM  ";
            const rn = rec.compId();
            const an = rec.atomName();
            var an_col = [4]u8{ ' ', ' ', ' ', ' ' };
            if (an.len == 4) {
                @memcpy(&an_col, an);
            } else {
                for (0..an.len) |k| an_col[k + 1] = an[k];
            }
            const sym = elemSym(rec.element);
            try w.print(
                "{s}{d:>5} {s} {s:>3} {c}{d:>4}    {d:>8.3}{d:>8.3}{d:>8.3}  1.00{d:>6.2}          {s:>2}\n",
                .{ kind, (i + 1) % 100000, an_col, rn, rec.chain_id, rec.resseq % 10000, coords[i * 3], coords[i * 3 + 1], coords[i * 3 + 2], bfac, sym },
            );
        }
        for (self.ligand_bonds) |bd| {
            try w.print("CONECT{d:>5}{d:>5}\n", .{ bd[0] + 1, bd[1] + 1 });
        }
        try w.writeAll("END\n");
        return out.toOwnedSlice(allocator);
    }

    pub fn writeCif(self: *const Af3Input, allocator: Allocator, coords: []const f32, plddt_atom: ?[]const f32) ![]u8 {
        return cif_writer.writeCif(allocator, "zfold_af3", self.atom_records, coords, plddt_atom, 100.0);
    }
};

fn elemSym(z: u8) []const u8 {
    return switch (z) {
        1 => "H",
        6 => "C",
        7 => "N",
        8 => "O",
        9 => "F",
        11 => "NA",
        12 => "MG",
        15 => "P",
        16 => "S",
        17 => "CL",
        19 => "K",
        20 => "CA",
        25 => "MN",
        26 => "FE",
        29 => "CU",
        30 => "ZN",
        35 => "BR",
        53 => "I",
        else => "C",
    };
}

// ============================================================================
// Result structs
// ============================================================================

pub const TrunkOut = struct {
    target_feat: metal.Buffer, // [T, 447]
    s_trunk: metal.Buffer, // [T, 384]
    z_trunk: metal.Buffer, // [T*T, 128]

    pub fn deinit(self: *TrunkOut) void {
        self.target_feat.deinit();
        self.s_trunk.deinit();
        self.z_trunk.deinit();
    }
};

pub const DiffPrep = struct {
    pair_cond: metal.Buffer, // [T*T, 128]
    single_s_base: metal.Buffer, // [T, 384]
    c_l: metal.Buffer, // [N_pad, 128]
    p_lm: metal.Buffer, // [N_pad*128, 16]
    enc_bias: [n_atom_blocks]metal.Buffer, // [N_pad*128, 4]
    dec_bias: [n_atom_blocks]metal.Buffer, // [N_pad*128, 4]
    diff_bias: [n_diff_blocks]metal.Buffer, // [T*T, 16]

    pub fn deinit(self: *DiffPrep) void {
        self.pair_cond.deinit();
        self.single_s_base.deinit();
        self.c_l.deinit();
        self.p_lm.deinit();
        for (&self.enc_bias) |*x| x.deinit();
        for (&self.dec_bias) |*x| x.deinit();
        for (&self.diff_bias) |*x| x.deinit();
    }
};

pub const ConfidenceResult = struct {
    allocator: Allocator,
    plddt_atom: []f32, // [N_real] in 0..1
    mean_plddt: f32, // 0..100
    ptm: f32,
    iptm: f32,
    ipsae: f32 = 0.0,
    pdockq: f32 = 0.0,
    pdockq2: f32 = 0.0,
    lis: f32 = 0.0,

    pub fn deinit(self: *ConfidenceResult) void {
        self.allocator.free(self.plddt_atom);
    }
};

/// Extracted per-token structural template features for AF3 `TemplateEmbedding`.
pub const TemplateHit = struct {
    allocator: Allocator,
    n_tokens: u32,
    aatype: []u32, // [T] AF3 polymer index (0..30, gap=21 for unmapped tokens)
    pb_pos: [][3]f32, // [T] pseudo-beta (CB, or CA for Gly) coordinates
    pb_mask: []f32, // [T] 1.0 if pseudo-beta atom resolved
    bb_n: [][3]f32, // [T] backbone N
    bb_ca: [][3]f32, // [T] backbone CA
    bb_c: [][3]f32, // [T] backbone C
    bb_mask: []f32, // [T] 1.0 if N, CA, C all resolved
    n_mapped_residues: usize,

    pub fn deinit(self: *TemplateHit) void {
        self.allocator.free(self.aatype);
        self.allocator.free(self.pb_pos);
        self.allocator.free(self.pb_mask);
        self.allocator.free(self.bb_n);
        self.allocator.free(self.bb_ca);
        self.allocator.free(self.bb_c);
        self.allocator.free(self.bb_mask);
        self.* = undefined;
    }
};

/// Build an AF3 `TemplateHit` from a parsed `.cif`/`.pdb` structure.
/// Maps template residues onto `inp` either via explicit AF3 JSON `(query_indices, template_indices)`
/// for `target_chain_idx` OR automatically via `structure_io.alignTemplateToTarget`.
pub fn buildTemplateHitFromParsed(
    allocator: Allocator,
    inp: *const Af3Input,
    parsed: *const sio.ParsedStructure,
    target_chain_idx: ?usize,
    template_chain_id: ?[]const u8,
    query_indices: []const u32,
    template_indices: []const u32,
) !TemplateHit {
    const T: usize = inp.n_tokens;
    const aatype = try allocator.alloc(u32, T);
    errdefer allocator.free(aatype);
    const pb_pos = try allocator.alloc([3]f32, T);
    errdefer allocator.free(pb_pos);
    const pb_mask = try allocator.alloc(f32, T);
    errdefer allocator.free(pb_mask);
    const bb_n = try allocator.alloc([3]f32, T);
    errdefer allocator.free(bb_n);
    const bb_ca = try allocator.alloc([3]f32, T);
    errdefer allocator.free(bb_ca);
    const bb_c = try allocator.alloc([3]f32, T);
    errdefer allocator.free(bb_c);
    const bb_mask = try allocator.alloc(f32, T);
    errdefer allocator.free(bb_mask);

    @memset(aatype, 21); // AF3 gap token = 21 for unmapped positions
    @memset(pb_pos, .{ 0, 0, 0 });
    @memset(pb_mask, 0.0);
    @memset(bb_n, .{ 0, 0, 0 });
    @memset(bb_ca, .{ 0, 0, 0 });
    @memset(bb_c, .{ 0, 0, 0 });
    @memset(bb_mask, 0.0);

    var n_mapped: usize = 0;

    // Case 1: Explicit AF3 JSON index mapping (`queryIndices` & `templateIndices`)
    if (target_chain_idx != null and query_indices.len > 0 and query_indices.len == template_indices.len) {
        const target_asym: u32 = @intCast(target_chain_idx.? + 1);
        // Find token indices belonging to `target_asym`
        var chain_toks: std.ArrayList(usize) = .empty;
        defer chain_toks.deinit(allocator);
        for (0..T) |t| {
            if (inp.token_asym_id[t] == target_asym) try chain_toks.append(allocator, t);
        }

        // Group parsed template polymer residues (optionally filtered by template_chain_id)
        const TplRes = struct { start: usize, end: usize, aa_id: u32 };
        var tpl_res: std.ArrayList(TplRes) = .empty;
        defer tpl_res.deinit(allocator);
        const filter_cid: ?u8 = if (template_chain_id) |tc| (if (tc.len > 0) tc[0] else null) else null;

        var ai: usize = 0;
        while (ai < parsed.atoms.len) {
            const a = parsed.atoms[ai];
            if (a.is_het or (filter_cid != null and a.chain_id != filter_cid.?)) {
                ai += 1;
                continue;
            }
            const rstart = ai;
            const rseq = a.resseq;
            const cid = a.chain_id;
            const comp = a.compId();
            while (ai < parsed.atoms.len and !parsed.atoms[ai].is_het and parsed.atoms[ai].chain_id == cid and parsed.atoms[ai].resseq == rseq) : (ai += 1) {}
            const aa1 = sio.res3ToAa1(comp) orelse continue;
            const aa_id: u32 = if (aa.lookup(aa1)) |tmpl| tmpl.restype_idx else 20;
            try tpl_res.append(allocator, .{ .start = rstart, .end = ai, .aa_id = aa_id });
        }

        for (query_indices, template_indices) |qi, ti_idx| {
            if (qi >= chain_toks.items.len or ti_idx >= tpl_res.items.len) continue;
            const tok = chain_toks.items[qi];
            const tr = tpl_res.items[ti_idx];
            var has_n = false;
            var has_ca = false;
            var has_c = false;
            var has_cb = false;
            var p_n: [3]f32 = .{ 0, 0, 0 };
            var p_ca: [3]f32 = .{ 0, 0, 0 };
            var p_c: [3]f32 = .{ 0, 0, 0 };
            var p_cb: [3]f32 = .{ 0, 0, 0 };
            for (parsed.atoms[tr.start..tr.end]) |pa| {
                const nm = pa.atomName();
                if (std.mem.eql(u8, nm, "N")) {
                    p_n = pa.pos;
                    has_n = true;
                } else if (std.mem.eql(u8, nm, "CA")) {
                    p_ca = pa.pos;
                    has_ca = true;
                } else if (std.mem.eql(u8, nm, "C")) {
                    p_c = pa.pos;
                    has_c = true;
                } else if (std.mem.eql(u8, nm, "CB")) {
                    p_cb = pa.pos;
                    has_cb = true;
                }
            }
            aatype[tok] = tr.aa_id;
            if (tr.aa_id == 7) { // GLY -> pseudo-beta is CA
                if (has_ca) {
                    pb_pos[tok] = p_ca;
                    pb_mask[tok] = 1.0;
                }
            } else if (has_cb) {
                pb_pos[tok] = p_cb;
                pb_mask[tok] = 1.0;
            }
            if (has_n and has_ca and has_c) {
                bb_n[tok] = p_n;
                bb_ca[tok] = p_ca;
                bb_c[tok] = p_c;
                bb_mask[tok] = 1.0;
            }
            if (pb_mask[tok] > 0.0 or bb_mask[tok] > 0.0) n_mapped += 1;
        }
    } else {
        // Case 2: Gotoh affine-gap alignment of template structure onto `inp.atom_records`
        // Optional filtering to a specific target chain and/or template chain
        var filtered_atoms: std.ArrayList(sio.ParsedAtom) = .empty;
        defer filtered_atoms.deinit(allocator);
        const filter_cid: ?u8 = if (template_chain_id) |tc| (if (tc.len > 0) tc[0] else null) else null;
        if (filter_cid) |fc| {
            for (parsed.atoms) |pa| {
                if (pa.chain_id == fc) try filtered_atoms.append(allocator, pa);
            }
        }
        const effective_parsed: sio.ParsedStructure = if (filter_cid != null and filtered_atoms.items.len > 0)
            .{ .allocator = allocator, .atoms = filtered_atoms.items }
        else
            parsed.*;

        const mapped = try sio.alignTemplateToTarget(allocator, &effective_parsed, inp.atom_records);
        defer allocator.free(mapped.coords);
        defer allocator.free(mapped.mask);

        const a2t_s = inp.atom_to_token.slice(u32);
        const has_n = try allocator.alloc(bool, T);
        defer allocator.free(has_n);
        const has_ca = try allocator.alloc(bool, T);
        defer allocator.free(has_ca);
        const has_c = try allocator.alloc(bool, T);
        defer allocator.free(has_c);
        const has_cb = try allocator.alloc(bool, T);
        defer allocator.free(has_cb);
        @memset(has_n, false);
        @memset(has_ca, false);
        @memset(has_c, false);
        @memset(has_cb, false);

        for (inp.atom_records, 0..) |rec, ai| {
            if (!mapped.mask[ai] or rec.is_het) continue;
            const tok = a2t_s[ai];
            if (tok >= T) continue;
            if (target_chain_idx) |tci| {
                if (inp.token_asym_id[tok] != @as(u32, @intCast(tci + 1))) continue;
            }
            const aa1 = sio.res3ToAa1(rec.compId()) orelse continue;
            if (aa.lookup(aa1)) |tmpl| aatype[tok] = tmpl.restype_idx;
            const nm = rec.atomName();
            const pos = [3]f32{ mapped.coords[ai * 3 + 0], mapped.coords[ai * 3 + 1], mapped.coords[ai * 3 + 2] };
            if (std.mem.eql(u8, nm, "N")) {
                bb_n[tok] = pos;
                has_n[tok] = true;
            } else if (std.mem.eql(u8, nm, "CA")) {
                bb_ca[tok] = pos;
                has_ca[tok] = true;
            } else if (std.mem.eql(u8, nm, "C")) {
                bb_c[tok] = pos;
                has_c[tok] = true;
            } else if (std.mem.eql(u8, nm, "CB")) {
                pb_pos[tok] = pos;
                has_cb[tok] = true;
            }
        }
        for (0..T) |tok| {
            if (aatype[tok] == 7) { // GLY
                if (has_ca[tok]) {
                    pb_pos[tok] = bb_ca[tok];
                    pb_mask[tok] = 1.0;
                }
            } else if (has_cb[tok]) {
                pb_mask[tok] = 1.0;
            }
            if (has_n[tok] and has_ca[tok] and has_c[tok]) {
                bb_mask[tok] = 1.0;
            }
            if (pb_mask[tok] > 0.0 or bb_mask[tok] > 0.0) n_mapped += 1;
        }
    }

    return .{
        .allocator = allocator,
        .n_tokens = @intCast(T),
        .aatype = aatype,
        .pb_pos = pb_pos,
        .pb_mask = pb_mask,
        .bb_n = bb_n,
        .bb_ca = bb_ca,
        .bb_c = bb_c,
        .bb_mask = bb_mask,
        .n_mapped_residues = n_mapped,
    };
}

// ============================================================================
// AlphaFold 3 Model
// ============================================================================

pub const Model = struct {
    allocator: Allocator,

    // 1. Evoformer Conditioning AtomCrossAttEncoder (has_coords=false)
    cond_enc: AtomEncW,

    // 2. Trunk input + recycle
    left_single: gpu.Linear,
    right_single: gpu.Linear,
    single_act: gpu.Linear,
    prev_z_ln: LayerNormW,
    prev_z: gpu.Linear,
    prev_s_ln: LayerNormW,
    prev_s: gpu.Linear,
    relpos: gpu.Linear,
    bond: gpu.Linear,
    msa_act: gpu.Linear,
    msa_target_feat: gpu.Linear,

    // TemplateEmbedding (2 blocks, C=64)
    templ_query_ln: LayerNormW,
    templ_emb_8: gpu.Linear, // [64, 128]
    templ_empty_bias: metal.Buffer, // [64] = emb_2[:, 0] + emb_3[:, 0] (for empty template aatype=0)
    // CPU copies of template pair embedding weights 0..7 for real structural templates:
    // 0: dgram [64, 39], 1: pb_mask [64], 2: aa_j [64, 31], 3: aa_i [64, 31],
    // 4..6: unit_vec x/y/z [64], 7: bb_mask [64]
    templ_emb_0: []f32,
    templ_emb_1: []f32,
    templ_emb_2: []f32,
    templ_emb_3: []f32,
    templ_emb_4: []f32,
    templ_emb_5: []f32,
    templ_emb_6: []f32,
    templ_emb_7: []f32,
    templ_blocks: [n_templ_blocks]PairformerBlockW,
    templ_out_ln: LayerNormW,
    templ_out_lin: gpu.Linear, // [128, 64]

    // 4-block MSA Stack
    msa_blocks: [n_msa_blocks]MsaBlockW,

    // 48-block Trunk Pairformer
    trunk_blocks: []PairformerBlockW,

    // 3. DiffusionHead
    diff_pair_cond_ln: LayerNormW, // no bias (267,)
    diff_pair_cond_proj: gpu.Linear, // [128, 267]
    diff_pair_trans: [2]TransitionW,
    diff_single_cond_ln: LayerNormW, // no bias (831,)
    diff_single_cond_proj: gpu.Linear, // [384, 831]
    diff_noise_ln: LayerNormW, // no bias (256,)
    diff_noise_proj: gpu.Linear, // [384, 256]
    diff_single_trans: [2]TransitionW,
    diff_enc: AtomEncW,
    diff_s_emb_ln: LayerNormW, // no bias (384,)
    diff_s_emb_proj: gpu.Linear, // [768, 384]
    diff_trans_pair_ln: LayerNormW, // no bias (128,)
    diff_blocks: []DiffBlockW,
    diff_out_ln: LayerNormW, // no bias (768,)
    diff_dec_proj_bcast: gpu.Linear, // [128, 768]
    diff_dec_trans: AtomCrossTransW,
    diff_dec_out_ln: LayerNormW, // no bias (128,)
    diff_dec_to_pos: gpu.Linear, // [3, 128]

    // 4. ConfidenceHead
    conf_left_tf: gpu.Linear, // [128, 447] (broadcast col j!)
    conf_right_tf: gpu.Linear, // [128, 447] (broadcast row i!)
    conf_dgram_proj: gpu.Linear, // [128, 39]
    conf_blocks: [n_conf_blocks]PairformerBlockW,
    conf_pae_ln: LayerNormW,
    conf_pae: gpu.Linear, // [64, 128]
    conf_plddt_ln: LayerNormW,
    conf_plddt_w: metal.Buffer, // [24, 384, 50] F32

    pub fn load(allocator: Allocator, eng: *gpu.Engine, path: []const u8, bf16: bool) !Model {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();
        eng.beginWeightCacheStore(&store, bf16);
        errdefer eng.abortWeightCache();

        var b: [256]u8 = undefined;
        var cond_enc = try AtomEncW.load(eng, &store, "cond_enc", false, bf16);
        errdefer cond_enc.deinit();

        var left_single = try eng.loadLinear(&store, "trunk.left_single", false, bf16);
        errdefer left_single.deinit();
        var right_single = try eng.loadLinear(&store, "trunk.right_single", false, bf16);
        errdefer right_single.deinit();
        var single_act = try eng.loadLinear(&store, "trunk.single_act", false, bf16);
        errdefer single_act.deinit();
        var prev_z_ln = try LayerNormW.load(eng, &store, "trunk.prev_z_ln", true);
        errdefer prev_z_ln.deinit();
        var prev_z = try eng.loadLinear(&store, "trunk.prev_z", false, bf16);
        errdefer prev_z.deinit();
        var prev_s_ln = try LayerNormW.load(eng, &store, "trunk.prev_s_ln", true);
        errdefer prev_s_ln.deinit();
        var prev_s = try eng.loadLinear(&store, "trunk.prev_s", false, bf16);
        errdefer prev_s.deinit();
        var relpos = try eng.loadLinear(&store, "trunk.relpos", false, bf16);
        errdefer relpos.deinit();
        var bond = try eng.loadLinear(&store, "trunk.bond", false, false);
        errdefer bond.deinit();
        var msa_act = try eng.loadLinear(&store, "trunk.msa_act", false, false);
        errdefer msa_act.deinit();
        var msa_tf = try eng.loadLinear(&store, "trunk.msa_target_feat", false, bf16);
        errdefer msa_tf.deinit();

        // TemplateEmbedding
        var templ_query_ln = try LayerNormW.load(eng, &store, "templ.query_ln", true);
        errdefer templ_query_ln.deinit();
        var templ_emb_8 = try eng.loadLinear(&store, "templ.emb_8", false, false);
        errdefer templ_emb_8.deinit();
        // Load template_pair_embedding_{0..7} CPU weights (tiny, < 250 KB total) for real templates
        const templ_emb_0 = try readF32Alloc(allocator, &store, "templ.emb_0.weight"); // [64, 39]
        errdefer allocator.free(templ_emb_0);
        const templ_emb_1 = try readF32Alloc(allocator, &store, "templ.emb_1.weight"); // [64, 1]
        errdefer allocator.free(templ_emb_1);
        const templ_emb_2 = try readF32Alloc(allocator, &store, "templ.emb_2.weight"); // [64, 31]
        errdefer allocator.free(templ_emb_2);
        const templ_emb_3 = try readF32Alloc(allocator, &store, "templ.emb_3.weight"); // [64, 31]
        errdefer allocator.free(templ_emb_3);
        const templ_emb_4 = try readF32Alloc(allocator, &store, "templ.emb_4.weight"); // [64, 1]
        errdefer allocator.free(templ_emb_4);
        const templ_emb_5 = try readF32Alloc(allocator, &store, "templ.emb_5.weight"); // [64, 1]
        errdefer allocator.free(templ_emb_5);
        const templ_emb_6 = try readF32Alloc(allocator, &store, "templ.emb_6.weight"); // [64, 1]
        errdefer allocator.free(templ_emb_6);
        const templ_emb_7 = try readF32Alloc(allocator, &store, "templ.emb_7.weight"); // [64, 1]
        errdefer allocator.free(templ_emb_7);
        // Precompute empty-template constant vector: emb_2[:, 0] + emb_3[:, 0] (aatype=0 one-hot)
        const templ_empty_bias = try eng.allocF32(c_t);
        errdefer templ_empty_bias.deinit();
        const teb_s = templ_empty_bias.slice(f32);
        for (0..c_t) |c| {
            teb_s[c] = templ_emb_2[c * num_restypes + 0] + templ_emb_3[c * num_restypes + 0];
        }
        var templ_blocks: [n_templ_blocks]PairformerBlockW = undefined;
        var tb_loaded: usize = 0;
        errdefer for (0..tb_loaded) |i| templ_blocks[i].deinit();
        for (0..n_templ_blocks) |i| {
            templ_blocks[i] = try PairformerBlockW.load(eng, &store, try std.fmt.bufPrint(&b, "templ.blocks.{d}", .{i}), false, bf16);
            tb_loaded += 1;
        }
        var templ_out_ln = try LayerNormW.load(eng, &store, "templ.out_ln", true);
        errdefer templ_out_ln.deinit();
        var templ_out_lin = try eng.loadLinear(&store, "templ.out_lin", false, bf16);
        errdefer templ_out_lin.deinit();

        // MSA stack
        var msa_blocks: [n_msa_blocks]MsaBlockW = undefined;
        var m_loaded: usize = 0;
        errdefer for (0..m_loaded) |i| msa_blocks[i].deinit();
        for (0..n_msa_blocks) |i| {
            msa_blocks[i] = try MsaBlockW.load(eng, &store, i, bf16);
            m_loaded += 1;
        }

        // 48-block Trunk Pairformer
        const trunk_blocks = try allocator.alloc(PairformerBlockW, n_trunk_blocks);
        var t_loaded: usize = 0;
        errdefer {
            for (0..t_loaded) |i| trunk_blocks[i].deinit();
            allocator.free(trunk_blocks);
        }
        for (0..n_trunk_blocks) |i| {
            trunk_blocks[i] = try PairformerBlockW.load(eng, &store, try std.fmt.bufPrint(&b, "pairformer.{d}", .{i}), true, bf16);
            t_loaded += 1;
        }

        // DiffusionHead
        var d_pc_ln = try LayerNormW.load(eng, &store, "diff.pair_cond_ln", false);
        errdefer d_pc_ln.deinit();
        var d_pc_proj = try eng.loadLinear(&store, "diff.pair_cond_proj", false, false);
        errdefer d_pc_proj.deinit();
        var d_pt: [2]TransitionW = undefined;
        d_pt[0] = try TransitionW.load(eng, &store, "diff.pair_trans.0", bf16);
        errdefer d_pt[0].deinit();
        d_pt[1] = try TransitionW.load(eng, &store, "diff.pair_trans.1", bf16);
        errdefer d_pt[1].deinit();

        var d_sc_ln = try LayerNormW.load(eng, &store, "diff.single_cond_ln", false);
        errdefer d_sc_ln.deinit();
        var d_sc_proj = try eng.loadLinear(&store, "diff.single_cond_proj", false, false);
        errdefer d_sc_proj.deinit();
        var d_n_ln = try LayerNormW.load(eng, &store, "diff.noise_ln", false);
        errdefer d_n_ln.deinit();
        var d_n_proj = try eng.loadLinear(&store, "diff.noise_proj", false, false);
        errdefer d_n_proj.deinit();
        var d_st: [2]TransitionW = undefined;
        d_st[0] = try TransitionW.load(eng, &store, "diff.single_trans.0", bf16);
        errdefer d_st[0].deinit();
        d_st[1] = try TransitionW.load(eng, &store, "diff.single_trans.1", bf16);
        errdefer d_st[1].deinit();

        var diff_enc = try AtomEncW.load(eng, &store, "diff.enc", true, bf16);
        errdefer diff_enc.deinit();
        var d_se_ln = try LayerNormW.load(eng, &store, "diff.s_emb_ln", false);
        errdefer d_se_ln.deinit();
        var d_se_proj = try eng.loadLinear(&store, "diff.s_emb_proj", false, false);
        errdefer d_se_proj.deinit();
        var d_tp_ln = try LayerNormW.load(eng, &store, "diff.trans.pair_ln", false);
        errdefer d_tp_ln.deinit();

        const diff_blocks = try allocator.alloc(DiffBlockW, n_diff_blocks);
        var d_loaded: usize = 0;
        errdefer {
            for (0..d_loaded) |i| diff_blocks[i].deinit();
            allocator.free(diff_blocks);
        }
        for (0..n_diff_blocks) |i| {
            diff_blocks[i] = try DiffBlockW.load(eng, &store, try std.fmt.bufPrint(&b, "diff.trans.{d}", .{i}), bf16);
            d_loaded += 1;
        }
        var d_out_ln = try LayerNormW.load(eng, &store, "diff.out_ln", false);
        errdefer d_out_ln.deinit();
        var d_dec_pb = try eng.loadLinear(&store, "diff.dec.proj_bcast", false, bf16);
        errdefer d_dec_pb.deinit();
        var d_dec_tr = try AtomCrossTransW.load(eng, &store, "diff.dec.trans", bf16);
        errdefer d_dec_tr.deinit();
        var d_dec_ln = try LayerNormW.load(eng, &store, "diff.dec.out_ln", false);
        errdefer d_dec_ln.deinit();
        var d_dec_pos = try eng.loadLinear(&store, "diff.dec.to_pos", false, false);
        errdefer d_dec_pos.deinit();

        // ConfidenceHead
        var c_ltf = try eng.loadLinear(&store, "conf.left_tf", false, bf16);
        errdefer c_ltf.deinit();
        var c_rtf = try eng.loadLinear(&store, "conf.right_tf", false, bf16);
        errdefer c_rtf.deinit();
        var c_dg = try eng.loadLinear(&store, "conf.dgram_proj", false, false);
        errdefer c_dg.deinit();
        var c_blocks: [n_conf_blocks]PairformerBlockW = undefined;
        var c_loaded: usize = 0;
        errdefer for (0..c_loaded) |i| c_blocks[i].deinit();
        for (0..n_conf_blocks) |i| {
            c_blocks[i] = try PairformerBlockW.load(eng, &store, try std.fmt.bufPrint(&b, "conf.blocks.{d}", .{i}), true, bf16);
            c_loaded += 1;
        }
        var c_pae_ln = try LayerNormW.load(eng, &store, "conf.pae_ln", true);
        errdefer c_pae_ln.deinit();
        var c_pae = try eng.loadLinear(&store, "conf.pae", false, false);
        errdefer c_pae.deinit();
        var c_plddt_ln = try LayerNormW.load(eng, &store, "conf.plddt_ln", true);
        errdefer c_plddt_ln.deinit();
        // Rearrange conf.plddt.weight [24*50, 384] -> [24, 384, 50] for ef2PlddtAtom!
        const plddt_raw = try readF32Alloc(allocator, &store, "conf.plddt.weight");
        defer allocator.free(plddt_raw);
        const c_plddt_w = try eng.allocF32(@as(usize, max_tokatoms) * c_s * plddt_bins);
        errdefer c_plddt_w.deinit();
        const pw_s = c_plddt_w.slice(f32);
        for (0..max_tokatoms) |slot| {
            for (0..plddt_bins) |bin| {
                const src_row = (slot * plddt_bins + bin) * c_s;
                for (0..c_s) |c| {
                    pw_s[(slot * c_s + c) * plddt_bins + bin] = plddt_raw[src_row + c];
                }
            }
        }

        eng.endWeightCache();
        return .{
            .allocator = allocator,
            .cond_enc = cond_enc,
            .left_single = left_single,
            .right_single = right_single,
            .single_act = single_act,
            .prev_z_ln = prev_z_ln,
            .prev_z = prev_z,
            .prev_s_ln = prev_s_ln,
            .prev_s = prev_s,
            .relpos = relpos,
            .bond = bond,
            .msa_act = msa_act,
            .msa_target_feat = msa_tf,
            .templ_query_ln = templ_query_ln,
            .templ_emb_8 = templ_emb_8,
            .templ_empty_bias = templ_empty_bias,
            .templ_emb_0 = templ_emb_0,
            .templ_emb_1 = templ_emb_1,
            .templ_emb_2 = templ_emb_2,
            .templ_emb_3 = templ_emb_3,
            .templ_emb_4 = templ_emb_4,
            .templ_emb_5 = templ_emb_5,
            .templ_emb_6 = templ_emb_6,
            .templ_emb_7 = templ_emb_7,
            .templ_blocks = templ_blocks,
            .templ_out_ln = templ_out_ln,
            .templ_out_lin = templ_out_lin,
            .msa_blocks = msa_blocks,
            .trunk_blocks = trunk_blocks,
            .diff_pair_cond_ln = d_pc_ln,
            .diff_pair_cond_proj = d_pc_proj,
            .diff_pair_trans = d_pt,
            .diff_single_cond_ln = d_sc_ln,
            .diff_single_cond_proj = d_sc_proj,
            .diff_noise_ln = d_n_ln,
            .diff_noise_proj = d_n_proj,
            .diff_single_trans = d_st,
            .diff_enc = diff_enc,
            .diff_s_emb_ln = d_se_ln,
            .diff_s_emb_proj = d_se_proj,
            .diff_trans_pair_ln = d_tp_ln,
            .diff_blocks = diff_blocks,
            .diff_out_ln = d_out_ln,
            .diff_dec_proj_bcast = d_dec_pb,
            .diff_dec_trans = d_dec_tr,
            .diff_dec_out_ln = d_dec_ln,
            .diff_dec_to_pos = d_dec_pos,
            .conf_left_tf = c_ltf,
            .conf_right_tf = c_rtf,
            .conf_dgram_proj = c_dg,
            .conf_blocks = c_blocks,
            .conf_pae_ln = c_pae_ln,
            .conf_pae = c_pae,
            .conf_plddt_ln = c_plddt_ln,
            .conf_plddt_w = c_plddt_w,
        };
    }

    pub fn deinit(self: *Model) void {
        self.cond_enc.deinit();
        self.left_single.deinit();
        self.right_single.deinit();
        self.single_act.deinit();
        self.prev_z_ln.deinit();
        self.prev_z.deinit();
        self.prev_s_ln.deinit();
        self.prev_s.deinit();
        self.relpos.deinit();
        self.bond.deinit();
        self.msa_act.deinit();
        self.msa_target_feat.deinit();
        self.templ_query_ln.deinit();
        self.templ_emb_8.deinit();
        self.templ_empty_bias.deinit();
        self.allocator.free(self.templ_emb_0);
        self.allocator.free(self.templ_emb_1);
        self.allocator.free(self.templ_emb_2);
        self.allocator.free(self.templ_emb_3);
        self.allocator.free(self.templ_emb_4);
        self.allocator.free(self.templ_emb_5);
        self.allocator.free(self.templ_emb_6);
        self.allocator.free(self.templ_emb_7);
        for (&self.templ_blocks) |*tb| tb.deinit();
        self.templ_out_ln.deinit();
        self.templ_out_lin.deinit();
        for (&self.msa_blocks) |*mb| mb.deinit();
        for (self.trunk_blocks) |*tb| tb.deinit();
        self.allocator.free(self.trunk_blocks);
        self.diff_pair_cond_ln.deinit();
        self.diff_pair_cond_proj.deinit();
        self.diff_pair_trans[0].deinit();
        self.diff_pair_trans[1].deinit();
        self.diff_single_cond_ln.deinit();
        self.diff_single_cond_proj.deinit();
        self.diff_noise_ln.deinit();
        self.diff_noise_proj.deinit();
        self.diff_single_trans[0].deinit();
        self.diff_single_trans[1].deinit();
        self.diff_enc.deinit();
        self.diff_s_emb_ln.deinit();
        self.diff_s_emb_proj.deinit();
        self.diff_trans_pair_ln.deinit();
        for (self.diff_blocks) |*db| db.deinit();
        self.allocator.free(self.diff_blocks);
        self.diff_out_ln.deinit();
        self.diff_dec_proj_bcast.deinit();
        self.diff_dec_trans.deinit();
        self.diff_dec_out_ln.deinit();
        self.diff_dec_to_pos.deinit();
        self.conf_left_tf.deinit();
        self.conf_right_tf.deinit();
        self.conf_dgram_proj.deinit();
        for (&self.conf_blocks) |*cb| cb.deinit();
        self.conf_pae_ln.deinit();
        self.conf_pae.deinit();
        self.conf_plddt_ln.deinit();
        self.conf_plddt_w.deinit();
    }

    // ========================================================================
    // Shared GPU building blocks
    // ========================================================================

    fn runTransition(eng: *gpu.Engine, enc: *const metal.Encoder, x: metal.Buffer, w: *const TransitionW, rows: u32, dim: u32, norm_buf: metal.Buffer, h2_buf: metal.Buffer, h_buf: metal.Buffer, out_buf: metal.Buffer) void {
        const hid = w.w3.in_dim;
        eng.layerNorm(enc, x, w.ln.w, w.ln.b, norm_buf, rows, dim, eps);
        eng.linear(enc, norm_buf, w.w12, h2_buf, rows);
        eng.swigluSplit(enc, h2_buf, h_buf, rows, hid);
        eng.linear(enc, h_buf, w.w3, out_buf, rows);
        eng.addScaled(enc, x, out_buf, rows * dim, 1.0);
    }

    fn runAdaLn(eng: *gpu.Engine, enc: *const metal.Encoder, a: metal.Buffer, s: metal.Buffer, w: *const AdaLnW, rows: u32, c_a: u32, c_s_d: u32, a_n: metal.Buffer, s_n: metal.Buffer, sc: metal.Buffer, sh: metal.Buffer, out: metal.Buffer) void {
        eng.layerNorm(enc, a, null, null, a_n, rows, c_a, eps);
        eng.layerNorm(enc, s, w.ln_s.w, null, s_n, rows, c_s_d, eps);
        eng.linear(enc, s_n, w.scale, sc, rows);
        eng.linear(enc, s_n, w.bias, sh, rows);
        eng.sigmoidFma(enc, sc, a_n, sh, out, rows * c_a);
    }

    const PairScratch = struct {
        zn: metal.Buffer, // [T*T, 128]
        ab: metal.Buffer, // [T*T, 256]
        ab_g: metal.Buffer, // [T*T, 256]
        c_buf: metal.Buffer, // [T*T, 128]
        g_buf: metal.Buffer, // [T*T, 128]
        q: metal.Buffer, // [T*T, 128]
        k: metal.Buffer, // [T*T, 128]
        v: metal.Buffer, // [T*T, 128]
        o: metal.Buffer, // [T*T, 128]
        b_tri: metal.Buffer, // [T*T, 16] (4-head tri_attn, 8-head MSA, 16-head single_att)
        b_tri_t: metal.Buffer, // [T*T, 4] (transposed bias for AF3 pair_attention2!)
        tr_2h: metal.Buffer, // [T*T, 1024] (2 * 4 * 128)
        tr_h: metal.Buffer, // [T*T, 512]
        s_n: metal.Buffer, // [T, 384]
        s_q: metal.Buffer, // [T, 384]
        s_k: metal.Buffer, // [T, 384]
        s_v: metal.Buffer, // [T, 384]
        s_g: metal.Buffer, // [T, 384]
        s_o: metal.Buffer, // [T, 384]
        st_2h: metal.Buffer, // [T, 3072]
        st_h: metal.Buffer, // [T, 1536]

        fn init(eng: *gpu.Engine, T: u32) !PairScratch {
            const tt: usize = @as(usize, T) * T;
            return .{
                .zn = try eng.allocF32(tt * c_z),
                .ab = try eng.allocF32(tt * c_z * 2),
                .ab_g = try eng.allocF32(tt * c_z * 2),
                .c_buf = try eng.allocF32(tt * c_z),
                .g_buf = try eng.allocF32(tt * c_z),
                .q = try eng.allocF32(tt * c_z),
                .k = try eng.allocF32(tt * c_z),
                .v = try eng.allocF32(tt * c_z),
                .o = try eng.allocF32(tt * c_z),
                .b_tri = try eng.allocF32(tt * 16),
                .b_tri_t = try eng.allocF32(tt * 4),
                .tr_2h = try eng.allocF32(tt * c_z * 8),
                .tr_h = try eng.allocF32(tt * c_z * 4),
                .s_n = try eng.allocF32(@as(usize, T) * c_s),
                .s_q = try eng.allocF32(@as(usize, T) * c_s),
                .s_k = try eng.allocF32(@as(usize, T) * c_s),
                .s_v = try eng.allocF32(@as(usize, T) * c_s),
                .s_g = try eng.allocF32(@as(usize, T) * c_s),
                .s_o = try eng.allocF32(@as(usize, T) * c_s),
                .st_2h = try eng.allocF32(@as(usize, T) * c_s * 8),
                .st_h = try eng.allocF32(@as(usize, T) * c_s * 4),
            };
        }
        fn deinit(self: *PairScratch) void {
            self.zn.deinit();
            self.ab.deinit();
            self.ab_g.deinit();
            self.c_buf.deinit();
            self.g_buf.deinit();
            self.q.deinit();
            self.k.deinit();
            self.v.deinit();
            self.o.deinit();
            self.b_tri.deinit();
            self.b_tri_t.deinit();
            self.tr_2h.deinit();
            self.tr_h.deinit();
            self.s_n.deinit();
            self.s_q.deinit();
            self.s_k.deinit();
            self.s_v.deinit();
            self.s_g.deinit();
            self.s_o.deinit();
            self.st_2h.deinit();
            self.st_h.deinit();
        }
    };

    fn runTriMul(eng: *gpu.Engine, enc: *const metal.Encoder, z: metal.Buffer, w: *const TriMulW, T: u32, C: u32, outgoing: bool, sc: *const PairScratch) void {
        const tt = T * T;
        eng.layerNorm(enc, z, w.ln_in.w, w.ln_in.b, sc.zn, tt, C, eps);
        eng.linear(enc, sc.zn, w.ab_p, sc.ab, tt);
        eng.linear(enc, sc.zn, w.ab_g, sc.ab_g, tt);
        eng.sigmoidMul(enc, sc.ab_g, sc.ab, sc.ab, tt * C * 2);
        eng.triMulPacked(enc, sc.ab, sc.c_buf, T, C, outgoing);
        eng.layerNorm(enc, sc.c_buf, w.ln_out.w, w.ln_out.b, sc.o, tt, C, eps);
        eng.linear(enc, sc.o, w.out_p, sc.c_buf, tt);
        eng.linear(enc, sc.zn, w.out_g, sc.g_buf, tt);
        eng.sigmoidMulAdd(enc, z, sc.g_buf, sc.c_buf, tt * C);
    }

    fn runTriAttn(eng: *gpu.Engine, enc: *const metal.Encoder, z: metal.Buffer, w: *const TriAttnW, T: u32, C: u32, H: u32, D: u32, starting: bool, sc: *const PairScratch) void {
        const tt = T * T;
        eng.layerNorm(enc, z, w.ln.w, w.ln.b, sc.zn, tt, C, eps);
        eng.linear(enc, sc.zn, w.b, sc.b_tri, tt);
        eng.linear(enc, sc.zn, w.q, sc.q, tt);
        eng.linear(enc, sc.zn, w.k, sc.k, tt);
        eng.linear(enc, sc.zn, w.v, sc.v, tt);
        eng.linear(enc, sc.zn, w.g, sc.g_buf, tt);
        // CRITICAL AF3 convention (`modules.py:225-246`):
        // In GridSelfAttention(transpose=True) (pair_attention2 / ending node),
        // nonbatched_bias is computed BEFORE transposing act, so it indexes B[q, k]
        // whereas tri_attn(starting=false) reads B[k, q]. Transposing b_tri -> b_tri_t
        // makes tri_attn(starting=false) match AF3 bit-for-bit!
        if (starting) {
            eng.triAttn(enc, sc.q, sc.k, sc.v, sc.g_buf, sc.b_tri, sc.o, T, H, D, true);
        } else {
            eng.chaiPairTranspose(enc, sc.b_tri, sc.b_tri_t, T, H);
            eng.triAttn(enc, sc.q, sc.k, sc.v, sc.g_buf, sc.b_tri_t, sc.o, T, H, D, false);
        }
        eng.linear(enc, sc.o, w.o, sc.c_buf, tt);
        eng.addScaled(enc, z, sc.c_buf, tt * C, 1.0);
    }

    fn runPairformerBlock(eng: *gpu.Engine, enc: *const metal.Encoder, s_opt: ?metal.Buffer, z: metal.Buffer, blk: *const PairformerBlockW, T: u32, C: u32, H_tri: u32, D_tri: u32, sc: *const PairScratch) void {
        const tt = T * T;
        runTriMul(eng, enc, z, &blk.tri_out, T, C, true, sc);
        runTriMul(eng, enc, z, &blk.tri_in, T, C, false, sc);
        runTriAttn(eng, enc, z, &blk.tri_att_s, T, C, H_tri, D_tri, true, sc);
        runTriAttn(eng, enc, z, &blk.tri_att_e, T, C, H_tri, D_tri, false, sc);
        runTransition(eng, enc, z, &blk.pair_trans, tt, C, sc.zn, sc.tr_2h, sc.tr_h, sc.c_buf);

        if (s_opt) |s| {
            const sa = &blk.single_att.?;
            eng.layerNorm(enc, s, sa.ln_s.w, sa.ln_s.b, sc.s_n, T, c_s, eps);
            eng.layerNorm(enc, z, sa.ln_z.w, sa.ln_z.b, sc.zn, tt, C, eps);
            eng.linear(enc, sc.zn, sa.proj_z, sc.b_tri, tt);
            eng.linear(enc, sc.s_n, sa.q, sc.s_q, T);
            eng.linear(enc, sc.s_n, sa.k, sc.s_k, T);
            eng.linear(enc, sc.s_n, sa.v, sc.s_v, T);
            eng.linear(enc, sc.s_n, sa.g, sc.s_g, T);
            eng.sdpaPairBiasGated(enc, sc.s_q, sc.s_k, sc.s_v, sc.s_g, sc.b_tri, sc.s_o, T, h_apb_trunk, d_apb_trunk, h_apb_trunk, 0);
            eng.linear(enc, sc.s_o, sa.o, sc.s_n, T);
            eng.addScaled(enc, s, sc.s_n, T * c_s, 1.0);
            runTransition(eng, enc, s, &blk.single_trans.?, T, c_s, sc.s_n, sc.st_2h, sc.st_h, sc.s_o);
        }
    }

    const AtomScratch = struct {
        a_n: metal.Buffer, // [N_pad, 128]
        s_n: metal.Buffer, // [N_pad, 128]
        sc: metal.Buffer, // [N_pad, 128]
        sh: metal.Buffer, // [N_pad, 128]
        q_norm: metal.Buffer, // [N_pad, 128]
        k_norm: metal.Buffer, // [N_pad, 128]
        q_p: metal.Buffer, // [N_pad, 128]
        k_p: metal.Buffer, // [N_pad, 128]
        v_p: metal.Buffer, // [N_pad, 128]
        g_p: metal.Buffer, // [N_pad, 128]
        o_p: metal.Buffer, // [N_pad, 128]
        ff2h: metal.Buffer, // [N_pad, 512]
        ffh: metal.Buffer, // [N_pad, 256]

        fn init(eng: *gpu.Engine, N_pad: u32) !AtomScratch {
            const n: usize = N_pad;
            return .{
                .a_n = try eng.allocF32(n * c_atom),
                .s_n = try eng.allocF32(n * c_atom),
                .sc = try eng.allocF32(n * c_atom),
                .sh = try eng.allocF32(n * c_atom),
                .q_norm = try eng.allocF32(n * c_atom),
                .k_norm = try eng.allocF32(n * c_atom),
                .q_p = try eng.allocF32(n * c_atom),
                .k_p = try eng.allocF32(n * c_atom),
                .v_p = try eng.allocF32(n * c_atom),
                .g_p = try eng.allocF32(n * c_atom),
                .o_p = try eng.allocF32(n * c_atom),
                .ff2h = try eng.allocF32(n * c_atom * 4),
                .ffh = try eng.allocF32(n * c_atom * 2),
            };
        }
        fn deinit(self: *AtomScratch) void {
            self.a_n.deinit();
            self.s_n.deinit();
            self.sc.deinit();
            self.sh.deinit();
            self.q_norm.deinit();
            self.k_norm.deinit();
            self.q_p.deinit();
            self.k_p.deinit();
            self.v_p.deinit();
            self.g_p.deinit();
            self.o_p.deinit();
            self.ff2h.deinit();
            self.ffh.deinit();
        }
    };

    fn runAtomCrossTransformer(
        eng: *gpu.Engine,
        enc: *const metal.Encoder,
        q: metal.Buffer,
        c: metal.Buffer,
        biases: *const [n_atom_blocks]metal.Buffer,
        atom_mask: metal.Buffer,
        trans: *const AtomCrossTransW,
        N_pad: u32,
        N_real: u32,
        asc: *const AtomScratch,
    ) void {
        for (0..n_atom_blocks) |b| {
            const blk = &trans.blocks[b];
            // AF3 CrossAttention applies separate AdaLN_q and AdaLN_k directly to q (NOT chained!)
            runAdaLn(eng, enc, q, c, &blk.adaln_q, N_pad, c_atom, c_atom, asc.a_n, asc.s_n, asc.sc, asc.sh, asc.q_norm);
            runAdaLn(eng, enc, q, c, &blk.adaln_k, N_pad, c_atom, c_atom, asc.a_n, asc.s_n, asc.sc, asc.sh, asc.k_norm);

            eng.linear(enc, asc.q_norm, blk.q, asc.q_p, N_pad);
            eng.linear(enc, asc.k_norm, blk.k, asc.k_p, N_pad);
            eng.linear(enc, asc.k_norm, blk.v, asc.v_p, N_pad);
            eng.linear(enc, asc.q_norm, blk.g, asc.g_p, N_pad);
            eng.af3AtomWindowSdpa(enc, asc.q_p, asc.k_p, asc.v_p, asc.g_p, biases[b], atom_mask, asc.o_p, N_pad, N_real, h_atom, d_atom, h_atom, 0);
            eng.linear(enc, asc.o_p, blk.o, asc.a_n, N_pad);
            eng.linear(enc, c, blk.az, asc.sc, N_pad);
            eng.sigmoidMulAdd(enc, q, asc.sc, asc.a_n, N_pad * c_atom);

            const ffw = &blk.ffw;
            runAdaLn(eng, enc, q, c, &ffw.adaln, N_pad, c_atom, c_atom, asc.a_n, asc.s_n, asc.sc, asc.sh, asc.q_norm);
            eng.linear(enc, asc.q_norm, ffw.w12, asc.ff2h, N_pad);
            eng.swigluSplit(enc, asc.ff2h, asc.ffh, N_pad, c_atom * 2);
            eng.linear(enc, asc.ffh, ffw.w3, asc.a_n, N_pad);
            eng.linear(enc, c, ffw.az, asc.sc, N_pad);
            eng.sigmoidMulAdd(enc, q, asc.sc, asc.a_n, N_pad * c_atom);
        }
        eng.chaiMaskRows(enc, q, atom_mask, N_pad, c_atom);
    }

    fn buildAtomPairAndCond(
        eng: *gpu.Engine,
        inp: *const Af3Input,
        ae: *const AtomEncW,
        s_trunk_opt: ?metal.Buffer,
        z_cond_opt: ?metal.Buffer,
        c_l: metal.Buffer, // out [N_pad, 128]
        p_lm: metal.Buffer, // out [N_pad * 128, 16]
    ) !void {
        const T = inp.n_tokens;
        const N_pad = inp.n_atoms_pad;
        const N_real = inp.n_atoms_real;
        const np = N_pad * w_k;

        const tmp_c = try eng.allocF32(@as(usize, N_pad) * c_atom);
        defer tmp_c.deinit();
        const c_relu = try eng.allocF32(@as(usize, N_pad) * c_atom);
        defer c_relu.deinit();
        const c_row = try eng.allocF32(@as(usize, N_pad) * c_atompair);
        defer c_row.deinit();
        const c_col = try eng.allocF32(@as(usize, N_pad) * c_atompair);
        defer c_col.deinit();
        const p_h1 = try eng.allocF32(@as(usize, np) * c_atompair);
        defer p_h1.deinit();
        const p_h2 = try eng.allocF32(@as(usize, np) * c_atompair);
        defer p_h2.deinit();

        var s_n: ?metal.Buffer = null;
        var s_p: ?metal.Buffer = null;
        var z_n: ?metal.Buffer = null;
        var z_p: ?metal.Buffer = null;
        defer {
            if (s_n) |x| x.deinit();
            if (s_p) |x| x.deinit();
            if (z_n) |x| x.deinit();
            if (z_p) |x| x.deinit();
        }
        if (s_trunk_opt != null) {
            s_n = try eng.allocF32(@as(usize, T) * c_s);
            s_p = try eng.allocF32(@as(usize, T) * c_atom);
        }
        if (z_cond_opt != null) {
            z_n = try eng.allocF32(@as(usize, T) * T * c_z);
            z_p = try eng.allocF32(@as(usize, T) * T * c_atompair);
        }

        const cb = try eng.dev.commandBuffer(&eng.diag);
        const enc = try cb.encoder(&eng.diag);

        // Per-atom single conditioning: ref_pos + ref_mask + ref_element + ref_charge + ref_atom_name
        eng.linear(&enc, inp.ref_pos, ae.ref_pos, c_l, N_pad);
        eng.linear(&enc, inp.ref_mask, ae.ref_mask, tmp_c, N_pad);
        eng.addScaled(&enc, c_l, tmp_c, N_pad * c_atom, 1.0);
        eng.linear(&enc, inp.ref_element, ae.ref_element, tmp_c, N_pad);
        eng.addScaled(&enc, c_l, tmp_c, N_pad * c_atom, 1.0);
        eng.linear(&enc, inp.ref_charge, ae.ref_charge, tmp_c, N_pad);
        eng.addScaled(&enc, c_l, tmp_c, N_pad * c_atom, 1.0);
        eng.linear(&enc, inp.ref_atom_name, ae.ref_atom_name, tmp_c, N_pad);
        eng.addScaled(&enc, c_l, tmp_c, N_pad * c_atom, 1.0);
        eng.chaiMaskRows(&enc, c_l, inp.atom_mask, N_pad, c_atom);

        // Broadcast trunk single conditioning if provided (`embeddings['single']`)
        if (s_trunk_opt) |s_tr| {
            eng.layerNorm(&enc, s_tr, ae.trunk_s_ln.?.w, null, s_n.?, T, c_s, eps);
            eng.linear(&enc, s_n.?, ae.trunk_s_proj.?, s_p.?, T);
            eng.gatherAddMasked(&enc, c_l, s_p.?, inp.atom_to_token, inp.atom_mask, N_pad, c_atom);
        }

        // Pair conditioning: offsets + inv_sq_dists + valid_mask
        eng.af3AtomPairInit(&enc, inp.ref_pos, inp.atom_mask, inp.atom_uid, ae.pair_offsets_w, ae.pair_distances_w, ae.pair_valid_w, p_lm, N_pad, N_real, c_atompair);

        // Add row/col single projections + optional trunk pair conditioning
        eng.copyCols(&enc, c_l, c_relu, N_pad, c_atom, c_atom, 0, c_atom, 0);
        eng.reluInplace(&enc, c_relu, N_pad * c_atom);
        eng.linear(&enc, c_relu, ae.s2p_row, c_row, N_pad);
        eng.linear(&enc, c_relu, ae.s2p_col, c_col, N_pad);
        if (z_cond_opt) |zc| {
            const tt = T * T;
            eng.layerNorm(&enc, zc, ae.trunk_z_ln.?.w, null, z_n.?, tt, c_z, eps);
            eng.linear(&enc, z_n.?, ae.trunk_z_proj.?, z_p.?, tt);
        }
        eng.af3AtomPairAdd(&enc, p_lm, c_row, c_col, z_p, inp.atom_to_token, inp.atom_mask, N_pad, N_real, T, c_atompair);

        // 3-layer residual ReLU pair MLP
        eng.copyCols(&enc, p_lm, p_h1, np, c_atompair, c_atompair, 0, c_atompair, 0);
        eng.reluInplace(&enc, p_h1, np * c_atompair);
        eng.linear(&enc, p_h1, ae.pair_mlp_1, p_h2, np);
        eng.reluInplace(&enc, p_h2, np * c_atompair);
        eng.linear(&enc, p_h2, ae.pair_mlp_2, p_h1, np);
        eng.reluInplace(&enc, p_h1, np * c_atompair);
        eng.linear(&enc, p_h1, ae.pair_mlp_3, p_h2, np);
        eng.addScaled(&enc, p_lm, p_h2, np * c_atompair, 1.0);

        enc.end();
        cb.commit();
        try cb.wait(&eng.diag);
    }

    // ========================================================================
    // Stage 1: Evoformer Conditioning + Recycling Trunk
    // ========================================================================

    /// Precompute cycle-invariant template pair embedding sum `emb_0..7` `[T*T, 64]` on CPU
    /// matching `SingleTemplateEmbedding.construct_input` in `alphafold3/model/network/template_modules.py`.
    fn precomputeTemplateConst(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const Af3Input,
        hit: *const TemplateHit,
    ) !metal.Buffer {
        const T: usize = inp.n_tokens;
        const buf = try eng.allocF32(T * T * c_t);
        errdefer buf.deinit();
        const out = buf.slice(f32);

        // Precompute squared distogram bin edges (min_bin=3.25, max_bin=50.75, 39 bins)
        var lower_sq: [dist_bins]f32 = undefined;
        var upper_sq: [dist_bins]f32 = undefined;
        for (0..dist_bins) |b| {
            const edge = 3.25 + (50.75 - 3.25) * (@as(f32, @floatFromInt(b)) / @as(f32, @floatFromInt(dist_bins - 1)));
            lower_sq[b] = edge * edge;
        }
        for (0..dist_bins - 1) |b| upper_sq[b] = lower_sq[b + 1];
        upper_sq[dist_bins - 1] = 1e8;

        // Precompute per-residue backbone rotation R_i from (C - CA, N - CA) matching
        // `Rot3Array.from_two_vectors(e0 = C - CA, e1 = N - CA)`:
        // x_axis = normalize(e0), e2 = normalize(x_axis x e1), y_axis = e2 x x_axis, z_axis = e2
        const rot_rows = try self.allocator.alloc([3][3]f32, T);
        defer self.allocator.free(rot_rows);
        for (0..T) |i| {
            if (hit.bb_mask[i] > 0.5) {
                const e0 = [3]f32{ hit.bb_c[i][0] - hit.bb_ca[i][0], hit.bb_c[i][1] - hit.bb_ca[i][1], hit.bb_c[i][2] - hit.bb_ca[i][2] };
                const e1 = [3]f32{ hit.bb_n[i][0] - hit.bb_ca[i][0], hit.bb_n[i][1] - hit.bb_ca[i][1], hit.bb_n[i][2] - hit.bb_ca[i][2] };
                const n0 = @sqrt(e0[0] * e0[0] + e0[1] * e0[1] + e0[2] * e0[2] + 1e-8);
                const rx = [3]f32{ e0[0] / n0, e0[1] / n0, e0[2] / n0 };
                // z = normalize(rx x e1)
                const cx = [3]f32{
                    rx[1] * e1[2] - rx[2] * e1[1],
                    rx[2] * e1[0] - rx[0] * e1[2],
                    rx[0] * e1[1] - rx[1] * e1[0],
                };
                const nz = @sqrt(cx[0] * cx[0] + cx[1] * cx[1] + cx[2] * cx[2] + 1e-8);
                const rz = [3]f32{ cx[0] / nz, cx[1] / nz, cx[2] / nz };
                // y = rz x rx
                const ry = [3]f32{
                    rz[1] * rx[2] - rz[2] * rx[1],
                    rz[2] * rx[0] - rz[0] * rx[2],
                    rz[0] * rx[1] - rz[1] * rx[0],
                };
                // Store rows of R^T = [rx; ry; rz] so R^T * v = [dot(rx, v), dot(ry, v), dot(rz, v)]
                rot_rows[i] = .{ rx, ry, rz };
            } else {
                rot_rows[i] = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } };
            }
        }

        for (0..T) |i| {
            const aai = @min(hit.aatype[i], num_restypes - 1);
            const pbi = hit.pb_pos[i];
            const pbmi = hit.pb_mask[i];
            const bbmi = hit.bb_mask[i];
            const cai = hit.bb_ca[i];
            const rti = rot_rows[i];

            for (0..T) |j| {
                const aaj = @min(hit.aatype[j], num_restypes - 1);
                const same_chain: f32 = if (inp.token_asym_id[i] == inp.token_asym_id[j]) 1.0 else 0.0;
                const pbm = pbmi * hit.pb_mask[j] * same_chain;
                const bbm = bbmi * hit.bb_mask[j] * same_chain;

                var dbin: ?usize = null;
                if (pbm > 0.5) {
                    const dx = pbi[0] - hit.pb_pos[j][0];
                    const dy = pbi[1] - hit.pb_pos[j][1];
                    const dz = pbi[2] - hit.pb_pos[j][2];
                    const d2 = dx * dx + dy * dy + dz * dz;
                    for (0..dist_bins) |b| {
                        if (d2 > lower_sq[b] and d2 < upper_sq[b]) {
                            dbin = b;
                            break;
                        }
                    }
                }

                var ux: f32 = 0.0;
                var uy: f32 = 0.0;
                var uz: f32 = 0.0;
                if (bbm > 0.5) {
                    const vx = hit.bb_ca[j][0] - cai[0];
                    const vy = hit.bb_ca[j][1] - cai[1];
                    const vz = hit.bb_ca[j][2] - cai[2];
                    const lx = rti[0][0] * vx + rti[0][1] * vy + rti[0][2] * vz;
                    const ly = rti[1][0] * vx + rti[1][1] * vy + rti[1][2] * vz;
                    const lz = rti[2][0] * vx + rti[2][1] * vy + rti[2][2] * vz;
                    const inv_n = 1.0 / @sqrt(lx * lx + ly * ly + lz * lz + 1e-8);
                    ux = lx * inv_n;
                    uy = ly * inv_n;
                    uz = lz * inv_n;
                }

                const dst = out[(i * T + j) * c_t ..][0..c_t];
                for (0..c_t) |c| {
                    var acc: f32 = self.templ_emb_2[c * num_restypes + aaj] + self.templ_emb_3[c * num_restypes + aai];
                    if (dbin) |b| acc += self.templ_emb_0[c * dist_bins + b];
                    if (pbm > 0.0) acc += self.templ_emb_1[c] * pbm;
                    if (bbm > 0.0) {
                        acc += self.templ_emb_4[c] * ux +
                            self.templ_emb_5[c] * uy +
                            self.templ_emb_6[c] * uz +
                            self.templ_emb_7[c] * bbm;
                    }
                    dst[c] = acc;
                }
            }
        }
        return buf;
    }

    pub fn runTrunk(self: *const Model, eng: *gpu.Engine, inp: *const Af3Input, recycles: u32) !TrunkOut {
        return self.runTrunkWithTemplates(eng, inp, recycles, &.{});
    }

    pub fn runTrunkWithTemplates(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const Af3Input,
        recycles: u32,
        templates: []const TemplateHit,
    ) !TrunkOut {
        const T = inp.n_tokens;
        const tt = T * T;
        const N_pad = inp.n_atoms_pad;
        const N_real = inp.n_atoms_real;
        const np = N_pad * w_k;
        const S = inp.n_msa;

        // 1. Evoformer Conditioning AtomCrossAttEncoder -> target_feat [T, 447]
        const target_feat = try eng.allocF32(@as(usize, T) * c_s_inputs);
        errdefer target_feat.deinit();
        {
            const c_l = try eng.allocF32(@as(usize, N_pad) * c_atom);
            defer c_l.deinit();
            const q_l = try eng.allocF32(@as(usize, N_pad) * c_atom);
            defer q_l.deinit();
            const p_lm = try eng.allocF32(@as(usize, np) * c_atompair);
            defer p_lm.deinit();
            const p_ln = try eng.allocF32(@as(usize, np) * c_atompair);
            defer p_ln.deinit();
            var biases: [n_atom_blocks]metal.Buffer = undefined;
            for (0..n_atom_blocks) |i| biases[i] = try eng.allocF32(@as(usize, np) * h_atom);
            defer for (&biases) |*x| x.deinit();

            try buildAtomPairAndCond(eng, inp, &self.cond_enc, null, null, c_l, p_lm);
            var asc = try AtomScratch.init(eng, N_pad);
            defer asc.deinit();
            const q_tok = try eng.allocF32(@as(usize, N_pad) * c_s);
            defer q_tok.deinit();
            const a_tok = try eng.allocF32(@as(usize, T) * c_s);
            defer a_tok.deinit();

            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            eng.layerNorm(&enc, p_lm, self.cond_enc.trans.pair_ln.w, null, p_ln, np, c_atompair, eps);
            for (0..n_atom_blocks) |i| {
                eng.linear(&enc, p_ln, self.cond_enc.trans.blocks[i].pair_b, biases[i], np);
            }
            eng.copyCols(&enc, c_l, q_l, N_pad, c_atom, c_atom, 0, c_atom, 0);
            runAtomCrossTransformer(eng, &enc, q_l, c_l, &biases, inp.atom_mask, &self.cond_enc.trans, N_pad, N_real, &asc);
            eng.linear(&enc, q_l, self.cond_enc.proj_aggr, q_tok, N_pad);
            eng.reluInplace(&enc, q_tok, N_pad * c_s);
            eng.poolTokens(&enc, q_tok, inp.pool_idx, inp.pool_w, a_tok, T, max_tokatoms, c_s);
            // target_feat = [tok_head(63) | a_tok(384)] = 447!
            eng.copyCols(&enc, inp.tok_head, target_feat, T, 63, 63, 0, c_s_inputs, 0);
            eng.copyCols(&enc, a_tok, target_feat, T, c_s, c_s, 0, c_s_inputs, 63);
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        // 2. Precompute cycle-invariant base embeddings (s_init, z_init)
        const s_init = try eng.allocF32(@as(usize, T) * c_s);
        defer s_init.deinit();
        const z_init = try eng.allocF32(@as(usize, tt) * c_z);
        defer z_init.deinit();
        const s = try eng.allocF32(@as(usize, T) * c_s);
        errdefer s.deinit();
        const z = try eng.allocF32(@as(usize, tt) * c_z);
        errdefer z.deinit();
        @memset(s.slice(f32), 0);
        @memset(z.slice(f32), 0);

        {
            const z1 = try eng.allocF32(@as(usize, T) * c_z);
            defer z1.deinit();
            const z2 = try eng.allocF32(@as(usize, T) * c_z);
            defer z2.deinit();
            const tmp = try eng.allocF32(@as(usize, tt) * c_z);
            defer tmp.deinit();
            @memset(z_init.slice(f32), 0);

            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            eng.linear(&enc, target_feat, self.single_act, s_init, T);
            eng.linear(&enc, target_feat, self.left_single, z1, T);
            eng.linear(&enc, target_feat, self.right_single, z2, T);
            eng.pairOuterAddPair(&enc, z_init, z1, z2, T, c_z);
            eng.linear(&enc, inp.relp, self.relpos, tmp, tt);
            eng.addScaled(&enc, z_init, tmp, tt * c_z, 1.0);
            eng.linear(&enc, inp.bond, self.bond, tmp, tt);
            eng.addScaled(&enc, z_init, tmp, tt * c_z, 1.0);
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        // Scratch for Template, MSA, and Trunk Pairformer
        var sc = try PairScratch.init(eng, T);
        defer sc.deinit();
        const t_act = try eng.allocF32(@as(usize, tt) * c_t);
        defer t_act.deinit();
        const t_out = try eng.allocF32(@as(usize, tt) * c_t);
        defer t_out.deinit();

        const m_buf = try eng.allocF32(@as(usize, S) * T * c_m);
        defer m_buf.deinit();
        const m_n = try eng.allocF32(@as(usize, S) * T * c_m);
        defer m_n.deinit();
        const m_s_proj = try eng.allocF32(@as(usize, T) * c_m);
        defer m_s_proj.deinit();
        const opm_a = try eng.allocF32(@as(usize, S) * T * 32);
        defer opm_a.deinit();
        const opm_b = try eng.allocF32(@as(usize, S) * T * 32);
        defer opm_b.deinit();
        const opm_raw = try eng.allocF32(@as(usize, tt) * 1024);
        defer opm_raw.deinit();
        const opm_norm = try eng.allocF32(tt);
        defer opm_norm.deinit();
        const m_v = try eng.allocF32(@as(usize, S) * T * c_m);
        defer m_v.deinit();
        const m_g = try eng.allocF32(@as(usize, S) * T * c_m);
        defer m_g.deinit();
        const m_o = try eng.allocF32(@as(usize, S) * T * c_m);
        defer m_o.deinit();
        const m_out = try eng.allocF32(@as(usize, S) * T * c_m);
        defer m_out.deinit();
        const m_tr_2h = try eng.allocF32(@as(usize, S) * T * c_m * 8);
        defer m_tr_2h.deinit();
        const m_tr_h = try eng.allocF32(@as(usize, S) * T * c_m * 4);
        defer m_tr_h.deinit();

        // Precompute cycle-invariant template pair embeddings for any real templates
        var templ_const_bufs: []metal.Buffer = &.{};
        var n_templ_const: usize = 0;
        defer {
            for (templ_const_bufs[0..n_templ_const]) |tb| tb.deinit();
            if (templ_const_bufs.len > 0) self.allocator.free(templ_const_bufs);
        }
        var t_q_proj: ?metal.Buffer = null;
        defer if (t_q_proj) |b| b.deinit();
        var t_sum: ?metal.Buffer = null;
        defer if (t_sum) |b| b.deinit();
        if (templates.len > 0) {
            templ_const_bufs = try self.allocator.alloc(metal.Buffer, templates.len);
            for (templates, 0..) |*hit, ti| {
                templ_const_bufs[ti] = try self.precomputeTemplateConst(eng, inp, hit);
                n_templ_const += 1;
            }
            t_q_proj = try eng.allocF32(@as(usize, tt) * c_t);
            t_sum = try eng.allocF32(@as(usize, tt) * c_t);
        }

        // 3. Recycling loop (recycles + 1 trunk passes)
        for (0..recycles + 1) |_| {
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);

                // Recycle z: z = z_init + prev_z(LN(prev_z_val))
                eng.layerNorm(&enc, z, self.prev_z_ln.w, self.prev_z_ln.b, sc.zn, tt, c_z, eps);
                eng.linear(&enc, sc.zn, self.prev_z, z, tt);
                eng.addScaled(&enc, z, z_init, tt * c_z, 1.0);

                // TemplateEmbedding (real templates if provided, else 1 dummy empty template)
                eng.layerNorm(&enc, z, self.templ_query_ln.w, self.templ_query_ln.b, sc.zn, tt, c_z, eps);
                if (templates.len == 0) {
                    eng.linear(&enc, sc.zn, self.templ_emb_8, t_act, tt);
                    eng.pairAddConst(&enc, t_act, self.templ_empty_bias, T, c_t);
                    for (0..n_templ_blocks) |ti| {
                        runPairformerBlock(eng, &enc, null, t_act, &self.templ_blocks[ti], T, c_t, h_tri_t, d_tri_t, &sc);
                    }
                    eng.layerNorm(&enc, t_act, self.templ_out_ln.w, self.templ_out_ln.b, t_out, tt, c_t, eps);
                    eng.reluInplace(&enc, t_out, tt * c_t);
                    eng.linear(&enc, t_out, self.templ_out_lin, sc.c_buf, tt);
                    eng.addScaled(&enc, z, sc.c_buf, tt * c_z, 1.0);
                } else {
                    const tq = t_q_proj.?;
                    const ts = t_sum.?;
                    eng.linear(&enc, sc.zn, self.templ_emb_8, tq, tt);
                    const inv_nt: f32 = 1.0 / (1e-7 + @as(f32, @floatFromInt(templates.len)));
                    for (0..templates.len) |tk| {
                        eng.copyCols(&enc, tq, t_act, tt, c_t, c_t, 0, c_t, 0);
                        eng.addScaled(&enc, t_act, templ_const_bufs[tk], tt * c_t, 1.0);
                        for (0..n_templ_blocks) |ti| {
                            runPairformerBlock(eng, &enc, null, t_act, &self.templ_blocks[ti], T, c_t, h_tri_t, d_tri_t, &sc);
                        }
                        eng.layerNorm(&enc, t_act, self.templ_out_ln.w, self.templ_out_ln.b, t_out, tt, c_t, eps);
                        if (tk == 0) {
                            eng.copyCols(&enc, t_out, ts, tt, c_t, c_t, 0, c_t, 0);
                            if (templates.len > 1) eng.addScaled(&enc, ts, ts, tt * c_t, inv_nt - 1.0);
                        } else {
                            eng.addScaled(&enc, ts, t_out, tt * c_t, inv_nt);
                        }
                    }
                    eng.reluInplace(&enc, ts, tt * c_t);
                    eng.linear(&enc, ts, self.templ_out_lin, sc.c_buf, tt);
                    eng.addScaled(&enc, z, sc.c_buf, tt * c_z, 1.0);
                }

                // MSA stack (4 blocks)
                eng.linear(&enc, inp.msa_feat, self.msa_act, m_buf, S * T);
                eng.linear(&enc, target_feat, self.msa_target_feat, m_s_proj, T);
                eng.addBroadcastRows(&enc, m_buf, m_s_proj, S * T, c_m, T);

                for (0..n_msa_blocks) |b| {
                    const mb = &self.msa_blocks[b];
                    // OPM
                    eng.layerNorm(&enc, m_buf, mb.opm_ln.w, mb.opm_ln.b, m_n, S * T, c_m, eps);
                    eng.linear(&enc, m_n, mb.opm_left, opm_a, S * T);
                    eng.linear(&enc, m_n, mb.opm_right, opm_b, S * T);
                    eng.af2OpmRaw(&enc, opm_a, opm_b, inp.msa_mask, opm_raw, opm_norm, S, T, 32);
                    eng.linear(&enc, opm_raw, mb.opm_out, sc.c_buf, tt);
                    eng.af2DivAddPair(&enc, z, sc.c_buf, opm_norm, T, c_z);

                    // MSAAttention (pair-weighted averaging)
                    eng.layerNorm(&enc, m_buf, mb.att_ln_m.w, mb.att_ln_m.b, m_n, S * T, c_m, eps);
                    eng.linear(&enc, m_n, mb.att_v, m_v, S * T);
                    eng.linear(&enc, m_n, mb.att_g, m_g, S * T);
                    eng.layerNorm(&enc, z, mb.att_ln_z.w, mb.att_ln_z.b, sc.zn, tt, c_z, eps);
                    eng.linear(&enc, sc.zn, mb.att_pair_b, sc.b_tri, tt);
                    eng.pairSoftmaxJ(&enc, sc.b_tri, T, 8);
                    eng.msaPairAvg(&enc, m_v, m_g, sc.b_tri, m_o, S, T, 8, 8);
                    eng.linear(&enc, m_o, mb.att_o, m_out, S * T);
                    eng.addScaled(&enc, m_buf, m_out, S * T * c_m, 1.0);

                    // MSA Transition
                    runTransition(eng, &enc, m_buf, &mb.msa_trans, S * T, c_m, m_n, m_tr_2h, m_tr_h, m_out);

                    // Pair stack
                    runPairformerBlock(eng, &enc, null, z, &mb.pair_stack, T, c_z, h_tri, d_tri, &sc);
                }

                // Recycle s: s = s_init + prev_s(LN(prev_s_val))
                eng.layerNorm(&enc, s, self.prev_s_ln.w, self.prev_s_ln.b, sc.s_n, T, c_s, eps);
                eng.linear(&enc, sc.s_n, self.prev_s, s, T);
                eng.addScaled(&enc, s, s_init, T * c_s, 1.0);

                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }

            // 48-block Trunk Pairformer (batched by 8)
            var b: usize = 0;
            while (b < n_trunk_blocks) : (b += 8) {
                const end_b = @min(b + 8, n_trunk_blocks);
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                for (b..end_b) |bi| {
                    runPairformerBlock(eng, &enc, s, z, &self.trunk_blocks[bi], T, c_z, h_tri, d_tri, &sc);
                }
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
        }

        return .{ .target_feat = target_feat, .s_trunk = s, .z_trunk = z };
    }

    // ========================================================================
    // Stage 2: Prepare Diffusion Invariant Tensors
    // ========================================================================

    pub fn prepareDiffusion(self: *const Model, eng: *gpu.Engine, inp: *const Af3Input, trunk: *const TrunkOut) !DiffPrep {
        const T = inp.n_tokens;
        const tt = T * T;
        const N_pad = inp.n_atoms_pad;
        const np = N_pad * w_k;

        const pair_cond = try eng.allocF32(@as(usize, tt) * c_z);
        errdefer pair_cond.deinit();
        const single_s_base = try eng.allocF32(@as(usize, T) * c_s);
        errdefer single_s_base.deinit();
        const c_l = try eng.allocF32(@as(usize, N_pad) * c_atom);
        errdefer c_l.deinit();
        const p_lm = try eng.allocF32(@as(usize, np) * c_atompair);
        errdefer p_lm.deinit();

        var enc_bias: [n_atom_blocks]metal.Buffer = undefined;
        var dec_bias: [n_atom_blocks]metal.Buffer = undefined;
        var diff_bias: [n_diff_blocks]metal.Buffer = undefined;
        for (0..n_atom_blocks) |i| {
            enc_bias[i] = try eng.allocF32(@as(usize, np) * h_atom);
            dec_bias[i] = try eng.allocF32(@as(usize, np) * h_atom);
        }
        for (0..n_diff_blocks) |i| diff_bias[i] = try eng.allocF32(@as(usize, tt) * h_apb_diff);

        const z_cat_dim: u32 = c_z + relp_dim; // 267
        const s_cat_dim: u32 = c_s + c_s_inputs; // 831
        const z_cat = try eng.allocF32(@as(usize, tt) * z_cat_dim);
        defer z_cat.deinit();
        const z_cat_n = try eng.allocF32(@as(usize, tt) * z_cat_dim);
        defer z_cat_n.deinit();
        const zn = try eng.allocF32(@as(usize, tt) * c_z);
        defer zn.deinit();
        const z2h = try eng.allocF32(@as(usize, tt) * c_z * 4);
        defer z2h.deinit();
        const zh = try eng.allocF32(@as(usize, tt) * c_z * 2);
        defer zh.deinit();
        const zo = try eng.allocF32(@as(usize, tt) * c_z);
        defer zo.deinit();
        const s_cat = try eng.allocF32(@as(usize, T) * s_cat_dim);
        defer s_cat.deinit();
        const s_cat_n = try eng.allocF32(@as(usize, T) * s_cat_dim);
        defer s_cat_n.deinit();
        const p_ln = try eng.allocF32(@as(usize, np) * c_atompair);
        defer p_ln.deinit();

        const cb = try eng.dev.commandBuffer(&eng.diag);
        const enc = try cb.encoder(&eng.diag);

        // pair_cond = pair_cond_proj(pair_cond_ln([z_trunk | relp])) + pair_trans_0 + pair_trans_1
        eng.copyCols(&enc, trunk.z_trunk, z_cat, tt, c_z, c_z, 0, z_cat_dim, 0);
        eng.copyCols(&enc, inp.relp, z_cat, tt, relp_dim, relp_dim, 0, z_cat_dim, c_z);
        eng.layerNorm(&enc, z_cat, self.diff_pair_cond_ln.w, null, z_cat_n, tt, z_cat_dim, eps);
        eng.linear(&enc, z_cat_n, self.diff_pair_cond_proj, pair_cond, tt);
        runTransition(eng, &enc, pair_cond, &self.diff_pair_trans[0], tt, c_z, zn, z2h, zh, zo);
        runTransition(eng, &enc, pair_cond, &self.diff_pair_trans[1], tt, c_z, zn, z2h, zh, zo);

        // single_s_base = single_cond_proj(single_cond_ln([s_trunk | target_feat]))
        eng.copyCols(&enc, trunk.s_trunk, s_cat, T, c_s, c_s, 0, s_cat_dim, 0);
        eng.copyCols(&enc, trunk.target_feat, s_cat, T, c_s_inputs, c_s_inputs, 0, s_cat_dim, c_s);
        eng.layerNorm(&enc, s_cat, self.diff_single_cond_ln.w, null, s_cat_n, T, s_cat_dim, eps);
        eng.linear(&enc, s_cat_n, self.diff_single_cond_proj, single_s_base, T);

        enc.end();
        cb.commit();
        try cb.wait(&eng.diag);

        // Atom encoder conditioning (uses embeddings['single'] = trunk.s_trunk and pair_cond!)
        try buildAtomPairAndCond(eng, inp, &self.diff_enc, trunk.s_trunk, pair_cond, c_l, p_lm);

        // Precompute pair logits for atom encoder, atom decoder, and 24-block diffusion transformer
        const cb2 = try eng.dev.commandBuffer(&eng.diag);
        const enc2 = try cb2.encoder(&eng.diag);

        eng.layerNorm(&enc2, p_lm, self.diff_enc.trans.pair_ln.w, null, p_ln, np, c_atompair, eps);
        for (0..n_atom_blocks) |i| {
            eng.linear(&enc2, p_ln, self.diff_enc.trans.blocks[i].pair_b, enc_bias[i], np);
        }
        eng.layerNorm(&enc2, p_lm, self.diff_dec_trans.pair_ln.w, null, p_ln, np, c_atompair, eps);
        for (0..n_atom_blocks) |i| {
            eng.linear(&enc2, p_ln, self.diff_dec_trans.blocks[i].pair_b, dec_bias[i], np);
        }
        eng.layerNorm(&enc2, pair_cond, self.diff_trans_pair_ln.w, null, zn, tt, c_z, eps);
        for (0..n_diff_blocks) |i| {
            eng.linear(&enc2, zn, self.diff_blocks[i].pair_b, diff_bias[i], tt);
        }

        enc2.end();
        cb2.commit();
        try cb2.wait(&eng.diag);

        return .{
            .pair_cond = pair_cond,
            .single_s_base = single_s_base,
            .c_l = c_l,
            .p_lm = p_lm,
            .enc_bias = enc_bias,
            .dec_bias = dec_bias,
            .diff_bias = diff_bias,
        };
    }

    // ========================================================================
    // Stage 3: Denoising Step & Karras EDM Sampler (with Guided Inpaint/RGI/Sym)
    // ========================================================================

    const DiffScratch = struct {
        r_noisy: metal.Buffer, // [N_pad, 3]
        r_upd: metal.Buffer, // [N_pad, 3]
        noise_n: metal.Buffer, // [256]
        noise_ln: metal.Buffer, // [256]
        noise_s: metal.Buffer, // [384]
        single_s: metal.Buffer, // [T, 384]
        s_n: metal.Buffer, // [T, 384]
        s_2h: metal.Buffer, // [T, 1536]
        s_h: metal.Buffer, // [T, 768]
        s_o: metal.Buffer, // [T, 384]
        q_l: metal.Buffer, // [N_pad, 128]
        q_skip: metal.Buffer, // [N_pad, 128]
        q_tok: metal.Buffer, // [N_pad, 768]
        a_tok: metal.Buffer, // [T, 768]
        a_n: metal.Buffer, // [T, 768]
        a_sc: metal.Buffer, // [T, 768]
        a_sh: metal.Buffer, // [T, 768]
        a_mod: metal.Buffer, // [T, 768]
        q_p: metal.Buffer, // [T, 768]
        k_p: metal.Buffer, // [T, 768]
        v_p: metal.Buffer, // [T, 768]
        g_p: metal.Buffer, // [T, 768]
        o_p: metal.Buffer, // [T, 768]
        ff2h: metal.Buffer, // [T, 3072]
        ffh: metal.Buffer, // [T, 1536]
        tok_to_atom: metal.Buffer, // [T, 128]
        asc: AtomScratch,
        cuda_graph: metal.CudaGraphSlot = .{},

        fn init(eng: *gpu.Engine, T: u32, N_pad: u32) !DiffScratch {
            return .{
                .r_noisy = try eng.allocF32(@as(usize, N_pad) * 3),
                .r_upd = try eng.allocF32(@as(usize, N_pad) * 3),
                .noise_n = try eng.allocF32(c_noise),
                .noise_ln = try eng.allocF32(c_noise),
                .noise_s = try eng.allocF32(c_s),
                .single_s = try eng.allocF32(@as(usize, T) * c_s),
                .s_n = try eng.allocF32(@as(usize, T) * c_s),
                .s_2h = try eng.allocF32(@as(usize, T) * c_s * 4),
                .s_h = try eng.allocF32(@as(usize, T) * c_s * 2),
                .s_o = try eng.allocF32(@as(usize, T) * c_s),
                .q_l = try eng.allocF32(@as(usize, N_pad) * c_atom),
                .q_skip = try eng.allocF32(@as(usize, N_pad) * c_atom),
                .q_tok = try eng.allocF32(@as(usize, N_pad) * c_token),
                .a_tok = try eng.allocF32(@as(usize, T) * c_token),
                .a_n = try eng.allocF32(@as(usize, T) * c_token),
                .a_sc = try eng.allocF32(@as(usize, T) * c_token),
                .a_sh = try eng.allocF32(@as(usize, T) * c_token),
                .a_mod = try eng.allocF32(@as(usize, T) * c_token),
                .q_p = try eng.allocF32(@as(usize, T) * c_token),
                .k_p = try eng.allocF32(@as(usize, T) * c_token),
                .v_p = try eng.allocF32(@as(usize, T) * c_token),
                .g_p = try eng.allocF32(@as(usize, T) * c_token),
                .o_p = try eng.allocF32(@as(usize, T) * c_token),
                .ff2h = try eng.allocF32(@as(usize, T) * c_token * 4),
                .ffh = try eng.allocF32(@as(usize, T) * c_token * 2),
                .tok_to_atom = try eng.allocF32(@as(usize, T) * c_atom),
                .asc = try AtomScratch.init(eng, N_pad),
            };
        }
        fn deinit(self: *DiffScratch) void {
            self.r_noisy.deinit();
            self.r_upd.deinit();
            self.noise_n.deinit();
            self.noise_ln.deinit();
            self.noise_s.deinit();
            self.single_s.deinit();
            self.s_n.deinit();
            self.s_2h.deinit();
            self.s_h.deinit();
            self.s_o.deinit();
            self.q_l.deinit();
            self.q_skip.deinit();
            self.q_tok.deinit();
            self.a_tok.deinit();
            self.a_n.deinit();
            self.a_sc.deinit();
            self.a_sh.deinit();
            self.a_mod.deinit();
            self.q_p.deinit();
            self.k_p.deinit();
            self.v_p.deinit();
            self.g_p.deinit();
            self.o_p.deinit();
            self.ff2h.deinit();
            self.ffh.deinit();
            self.tok_to_atom.deinit();
            self.asc.deinit();
            self.cuda_graph.deinit();
        }
    };

    fn encodeDenoiseStep(
        self: *const Model,
        eng: *gpu.Engine,
        enc: *const metal.Encoder,
        inp: *const Af3Input,
        prep: *const DiffPrep,
        dsc: *const DiffScratch,
    ) void {
        const T = inp.n_tokens;
        const N_pad = inp.n_atoms_pad;

        // Single conditioning: single_s = single_s_base + noise_s + single_trans_0 + single_trans_1
        eng.layerNorm(enc, dsc.noise_n, self.diff_noise_ln.w, null, dsc.noise_ln, 1, c_noise, eps);
        eng.linear(enc, dsc.noise_ln, self.diff_noise_proj, dsc.noise_s, 1);
        eng.copyCols(enc, prep.single_s_base, dsc.single_s, T, c_s, c_s, 0, c_s, 0);
        eng.addBroadcastRows(enc, dsc.single_s, dsc.noise_s, T, c_s, 1);
        runTransition(eng, enc, dsc.single_s, &self.diff_single_trans[0], T, c_s, dsc.s_n, dsc.s_2h, dsc.s_h, dsc.s_o);
        runTransition(eng, enc, dsc.single_s, &self.diff_single_trans[1], T, c_s, dsc.s_n, dsc.s_2h, dsc.s_h, dsc.s_o);

        // AtomCrossAttEncoder (has_coords=true)
        eng.linear(enc, dsc.r_noisy, self.diff_enc.pos_to_feat.?, dsc.q_l, N_pad);
        eng.chaiMaskRows(enc, dsc.q_l, inp.atom_mask, N_pad, c_atom);
        eng.addScaled(enc, dsc.q_l, prep.c_l, N_pad * c_atom, 1.0);
        runAtomCrossTransformer(eng, enc, dsc.q_l, prep.c_l, &prep.enc_bias, inp.atom_mask, &self.diff_enc.trans, N_pad, inp.n_atoms_real, &dsc.asc);
        eng.copyCols(enc, dsc.q_l, dsc.q_skip, N_pad, c_atom, c_atom, 0, c_atom, 0);

        eng.linear(enc, dsc.q_l, self.diff_enc.proj_aggr, dsc.q_tok, N_pad);
        eng.reluInplace(enc, dsc.q_tok, N_pad * c_token);
        eng.poolTokens(enc, dsc.q_tok, inp.pool_idx, inp.pool_w, dsc.a_tok, T, max_tokatoms, c_token);

        // a_tok += s_emb_proj(s_emb_ln(single_s))
        eng.layerNorm(enc, dsc.single_s, self.diff_s_emb_ln.w, null, dsc.s_n, T, c_s, eps);
        eng.linear(enc, dsc.s_n, self.diff_s_emb_proj, dsc.a_n, T);
        eng.addScaled(enc, dsc.a_tok, dsc.a_n, T * c_token, 1.0);

        // 24-block DiffusionTransformer
        for (0..n_diff_blocks) |b| {
            const blk = &self.diff_blocks[b];
            runAdaLn(eng, enc, dsc.a_tok, dsc.single_s, &blk.adaln, T, c_token, c_s, dsc.a_n, dsc.s_n, dsc.a_sc, dsc.a_sh, dsc.a_mod);
            eng.linear(enc, dsc.a_mod, blk.q, dsc.q_p, T);
            eng.linear(enc, dsc.a_mod, blk.k, dsc.k_p, T);
            eng.linear(enc, dsc.a_mod, blk.v, dsc.v_p, T);
            eng.linear(enc, dsc.a_mod, blk.g, dsc.g_p, T);
            eng.sdpaPairBiasGated(enc, dsc.q_p, dsc.k_p, dsc.v_p, dsc.g_p, prep.diff_bias[b], dsc.o_p, T, h_apb_diff, d_apb_diff, h_apb_diff, 0);
            eng.linear(enc, dsc.o_p, blk.o, dsc.a_n, T);
            eng.linear(enc, dsc.single_s, blk.az, dsc.a_sc, T);
            eng.sigmoidMulAdd(enc, dsc.a_tok, dsc.a_sc, dsc.a_n, T * c_token);

            const ffw = &blk.ffw;
            runAdaLn(eng, enc, dsc.a_tok, dsc.single_s, &ffw.adaln, T, c_token, c_s, dsc.a_n, dsc.s_n, dsc.a_sc, dsc.a_sh, dsc.a_mod);
            eng.linear(enc, dsc.a_mod, ffw.w12, dsc.ff2h, T);
            eng.swigluSplit(enc, dsc.ff2h, dsc.ffh, T, c_token * 2);
            eng.linear(enc, dsc.ffh, ffw.w3, dsc.a_n, T);
            eng.linear(enc, dsc.single_s, ffw.az, dsc.a_sc, T);
            eng.sigmoidMulAdd(enc, dsc.a_tok, dsc.a_sc, dsc.a_n, T * c_token);
        }

        // a_tok = output_norm(a_tok)
        eng.layerNorm(enc, dsc.a_tok, self.diff_out_ln.w, null, dsc.a_n, T, c_token, eps);

        // AtomCrossAttDecoder
        eng.linear(enc, dsc.a_n, self.diff_dec_proj_bcast, dsc.tok_to_atom, T);
        eng.gatherAddMasked(enc, dsc.q_skip, dsc.tok_to_atom, inp.atom_to_token, inp.atom_mask, N_pad, c_atom);
        eng.chaiMaskRows(enc, dsc.q_skip, inp.atom_mask, N_pad, c_atom);
        runAtomCrossTransformer(eng, enc, dsc.q_skip, prep.c_l, &prep.dec_bias, inp.atom_mask, &self.diff_dec_trans, N_pad, inp.n_atoms_real, &dsc.asc);
        eng.layerNorm(enc, dsc.q_skip, self.diff_dec_out_ln.w, null, dsc.asc.a_n, N_pad, c_atom, eps);
        eng.linear(enc, dsc.asc.a_n, self.diff_dec_to_pos, dsc.r_upd, N_pad);
    }

    fn denoiseStep(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const Af3Input,
        prep: *const DiffPrep,
        x_noisy: []const f32,
        t_hat: f32,
        x_denoised: []f32,
        dsc: *DiffScratch,
    ) !void {
        const N_real: usize = inp.n_atoms_real;

        const c_in: f32 = 1.0 / @sqrt(sigma_data * sigma_data + t_hat * t_hat);
        const rn = dsc.r_noisy.slice(f32);
        @memset(rn, 0);
        for (0..N_real * 3) |i| rn[i] = x_noisy[i] * c_in;

        const t_log: f32 = @log(t_hat / sigma_data) * 0.25;
        const nn = dsc.noise_n.slice(f32);
        for (0..c_noise) |i| {
            nn[i] = @cos(2.0 * std.math.pi * (t_log * noise_weight[i] + noise_bias[i]));
        }

        if (dsc.cuda_graph.graph) |g| {
            dsc.r_noisy.flushHostToDevice();
            dsc.noise_n.flushHostToDevice();
            try g.launch(&eng.diag);
            dsc.r_upd.markDeviceDirty();
            try eng.dev.syncCuda(&eng.diag);
        } else {
            const do_capture = eng.dev.hasCudaGraphs() and !dsc.cuda_graph.failed and dsc.cuda_graph.steps == 1;
            if (do_capture) {
                dsc.r_noisy.flushHostToDevice();
                dsc.noise_n.flushHostToDevice();
            }
            const capturing = if (do_capture) eng.dev.beginCudaGraphCapture(&eng.diag) else false;
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            self.encodeDenoiseStep(eng, &enc, inp, prep, dsc);
            enc.end();
            cb.commit();
            if (capturing) {
                if (eng.dev.endCudaGraphCapture(&eng.diag)) |g| {
                    dsc.cuda_graph.graph = g;
                    try g.launch(&eng.diag);
                    dsc.r_upd.markDeviceDirty();
                    try eng.dev.syncCuda(&eng.diag);
                } else |_| {
                    dsc.cuda_graph.failed = true;
                    const cb2 = try eng.dev.commandBuffer(&eng.diag);
                    const enc2 = try cb2.encoder(&eng.diag);
                    self.encodeDenoiseStep(eng, &enc2, inp, prep, dsc);
                    enc2.end();
                    cb2.commit();
                    try cb2.wait(&eng.diag);
                }
            } else {
                try cb.wait(&eng.diag);
            }
            dsc.cuda_graph.steps +|= 1;
        }

        // EDM preconditioning combine
        const s_ratio = t_hat / sigma_data;
        const c_skip = 1.0 / (1.0 + s_ratio * s_ratio);
        const c_out = t_hat / @sqrt(1.0 + s_ratio * s_ratio);
        const ru = dsc.r_upd.slice(f32);
        for (0..N_real * 3) |i| {
            x_denoised[i] = c_skip * x_noisy[i] + c_out * ru[i];
        }
    }

    pub fn sample(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const Af3Input,
        prep: *const DiffPrep,
        n_steps: u32,
        seed: u64,
        step_scale: f32,
    ) ![]f32 {
        return self.sampleGuided(eng, inp, prep, n_steps, seed, step_scale, .{});
    }

    pub fn sampleGuided(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const Af3Input,
        prep: *const DiffPrep,
        n_steps: u32,
        seed: u64,
        step_scale: f32,
        guidance: inpaint_mod.DiffusionGuidance,
    ) ![]f32 {
        const N_real: usize = inp.n_atoms_real;
        const N3 = N_real * 3;
        var dsc = try DiffScratch.init(eng, inp.n_tokens, inp.n_atoms_pad);
        defer dsc.deinit();

        const x = try self.allocator.alloc(f32, N3);
        errdefer self.allocator.free(x);
        const x_noisy = try self.allocator.alloc(f32, N3);
        defer self.allocator.free(x_noisy);
        const x_den = try self.allocator.alloc(f32, N3);
        defer self.allocator.free(x_den);

        const sched = try self.allocator.alloc(f32, n_steps + 1);
        defer self.allocator.free(sched);
        const s_max_r: f64 = std.math.pow(f64, 160.0, 1.0 / 7.0);
        const s_min_r: f64 = std.math.pow(f64, 4e-4, 1.0 / 7.0);
        for (0..n_steps + 1) |i| {
            const frac = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_steps));
            sched[i] = @floatCast(16.0 * std.math.pow(f64, s_max_r + frac * (s_min_r - s_max_r), 7.0));
        }

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        var inp_state: ?inpaint_mod.InpaintState = if (guidance.inpaint) |plan|
            try inpaint_mod.InpaintState.initFromPlan(self.allocator, plan)
        else
            null;
        defer if (inp_state) |*s| s.deinit();

        for (0..N3) |i| x[i] = sched[0] * rng.floatNorm(f32);

        for (0..n_steps) |si| {
            const c_last = sched[si];
            const c_cur = sched[si + 1];
            if (inp_state == null) {
                centreRandomAugment(x, N_real, rng);
            }

            const gamma: f32 = if (c_cur > 1.0) 0.8 else 0.0;
            const t_hat = c_last * (gamma + 1.0);
            const delta_s = @sqrt(@max(t_hat * t_hat - c_last * c_last, 0.0));
            for (0..N3) |i| {
                x_noisy[i] = x[i] + 1.003 * delta_s * rng.floatNorm(f32);
            }
            if (inp_state) |*st_i| {
                st_i.injectNoise(x_noisy, t_hat, rng);
            }
            try self.denoiseStep(eng, inp, prep, x_noisy, t_hat, x_den, &dsc);
            if (guidance.rgi) |re| {
                try re.minimize(x_den, t_hat);
            }
            if (guidance.sym_glue) |sg| {
                try sg.project(x_den, t_hat);
            }
            if (inp_state) |*st_i| {
                st_i.syncRigidAlign(x_noisy, x_den);
            }
            const dt = c_cur - t_hat;
            const coeff = step_scale * dt / t_hat;
            for (0..N3) |i| {
                x[i] = x_noisy[i] + coeff * (x_noisy[i] - x_den[i]);
            }
            if (inp_state) |*st_i| {
                st_i.resetFixed(x);
            }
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
                var lrd_state = try inpaint_mod.InpaintState.initForLrd(self.allocator, plan, x);
                defer lrd_state.deinit();

                for (0..N3) |i| x[i] += lrd_sigmas[0] * rng.floatNorm(f32);
                lrd_state.resetFixed(x);

                for (0..plan.opts.lrd_steps) |si| {
                    const step_pool = metal.AutoreleasePool.push();
                    defer step_pool.pop();
                    const c_last = lrd_sigmas[si];
                    const c_cur = lrd_sigmas[si + 1];
                    const gamma: f32 = if (c_cur > 1.0) 0.8 else 0.0;
                    const t_hat = c_last * (gamma + 1.0);
                    const delta_s = @sqrt(@max(t_hat * t_hat - c_last * c_last, 0.0));
                    for (0..N3) |i| x_noisy[i] = x[i] + 1.003 * delta_s * rng.floatNorm(f32);
                    lrd_state.injectNoise(x_noisy, t_hat, rng);

                    try self.denoiseStep(eng, inp, prep, x_noisy, t_hat, x_den, &dsc);
                    if (guidance.rgi) |re| {
                        try re.minimize(x_den, t_hat);
                    }
                    if (guidance.sym_glue) |sg| {
                        try sg.project(x_den, t_hat);
                    }
                    lrd_state.syncRigidAlign(x_noisy, x_den);
                    const coeff = step_scale * (c_cur - t_hat) / t_hat;
                    for (0..N3) |i| x[i] = x_noisy[i] + coeff * (x_noisy[i] - x_den[i]);
                    lrd_state.resetFixed(x);
                }
            }
            inpaint_mod.alignBackToOriginal(plan, x);
        }

        return x;
    }

    // ========================================================================
    // Stage 4: ConfidenceHead (4-block Pairformer -> pLDDT, PAE, pTM, ipTM, ipSAE)
    // ========================================================================

    pub fn runConfidence(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const Af3Input,
        trunk: *const TrunkOut,
        coords: []const f32,
    ) !ConfidenceResult {
        const T = inp.n_tokens;
        const tt = T * T;
        const N_real = inp.n_atoms_real;

        const s = try eng.allocF32(@as(usize, T) * c_s);
        defer s.deinit();
        const z = try eng.allocF32(@as(usize, tt) * c_z);
        defer z.deinit();
        const left_p = try eng.allocF32(@as(usize, T) * c_z);
        defer left_p.deinit();
        const right_p = try eng.allocF32(@as(usize, T) * c_z);
        defer right_p.deinit();
        const d_oh_buf = try eng.allocF32(@as(usize, tt) * dist_bins);
        defer d_oh_buf.deinit();
        const pae_buf = try eng.allocF32(@as(usize, tt) * pae_bins);
        defer pae_buf.deinit();
        const plddt_buf = try eng.allocF32(N_real);
        defer plddt_buf.deinit();

        // AF3 distogram: 39 squared bins linspace(3.25, 50.75, 39) (`template_modules.py:56-73`)
        var lo_sq: [dist_bins]f32 = undefined;
        var hi_sq: [dist_bins]f32 = undefined;
        for (0..dist_bins) |b| {
            const v: f32 = 3.25 + (50.75 - 3.25) * (@as(f32, @floatFromInt(b)) / @as(f32, dist_bins - 1));
            lo_sq[b] = v * v;
        }
        for (0..dist_bins - 1) |b| hi_sq[b] = lo_sq[b + 1];
        hi_sq[dist_bins - 1] = 1.0e8;

        const doh = d_oh_buf.slice(f32);
        @memset(doh, 0);
        for (0..T) |i| {
            const ai = inp.rep_atom_idx[i];
            const xi = coords[ai * 3 + 0];
            const yi = coords[ai * 3 + 1];
            const zi = coords[ai * 3 + 2];
            for (0..T) |j| {
                const aj = inp.rep_atom_idx[j];
                const dx = xi - coords[aj * 3 + 0];
                const dy = yi - coords[aj * 3 + 1];
                const dz = zi - coords[aj * 3 + 2];
                const dist2 = dx * dx + dy * dy + dz * dz;
                const ij = i * T + j;
                for (0..dist_bins) |b| {
                    if (dist2 > lo_sq[b] and dist2 < hi_sq[b]) {
                        doh[ij * dist_bins + b] = 1.0;
                    }
                }
            }
        }

        var sc = try PairScratch.init(eng, T);
        defer sc.deinit();

        @memcpy(s.slice(f32), trunk.s_trunk.slice(f32));
        @memcpy(z.slice(f32), trunk.z_trunk.slice(f32));

        const cb = try eng.dev.commandBuffer(&eng.diag);
        const enc = try cb.encoder(&eng.diag);

        // CRITICAL AF3 `confidence_head.py:80-85`:
        // `out = left_tf(tf)` -> [1, T, 128] (col j!)
        // `out += right_tf(tf)[:, None]` -> [T, 1, 128] (row i!)
        eng.linear(&enc, trunk.target_feat, self.conf_left_tf, left_p, T);
        eng.linear(&enc, trunk.target_feat, self.conf_right_tf, right_p, T);
        eng.pairOuterAddPair(&enc, z, right_p, left_p, T, c_z);
        eng.linear(&enc, d_oh_buf, self.conf_dgram_proj, sc.c_buf, tt);
        eng.addScaled(&enc, z, sc.c_buf, tt * c_z, 1.0);

        for (0..n_conf_blocks) |b| {
            runPairformerBlock(eng, &enc, s, z, &self.conf_blocks[b], T, c_z, h_tri, d_tri, &sc);
        }

        eng.layerNorm(&enc, z, self.conf_pae_ln.w, self.conf_pae_ln.b, sc.zn, tt, c_z, eps);
        eng.linear(&enc, sc.zn, self.conf_pae, pae_buf, tt);

        eng.layerNorm(&enc, s, self.conf_plddt_ln.w, self.conf_plddt_ln.b, sc.s_n, T, c_s, eps);
        eng.ef2PlddtAtom(&enc, sc.s_n, inp.atom_to_token, inp.atom_tokatom, self.conf_plddt_w, plddt_buf, N_real, c_s, plddt_bins);

        enc.end();
        cb.commit();
        try cb.wait(&eng.diag);

        const plddt_atom = try self.allocator.alloc(f32, N_real);
        @memcpy(plddt_atom, plddt_buf.slice(f32)[0..N_real]);
        var sum_plddt: f64 = 0;
        for (plddt_atom) |v| sum_plddt += v;
        const mean_plddt: f32 = @floatCast((sum_plddt / @as(f64, @floatFromInt(@max(N_real, 1)))) * 100.0);

        const pae_s = pae_buf.slice(f32);
        const has_frame = try self.allocator.alloc(bool, T);
        defer self.allocator.free(has_frame);
        for (0..T) |t| {
            const ra = inp.rep_atom_idx[t];
            has_frame[t] = (ra < inp.atom_records.len and !inp.atom_records[ra].is_het);
        }
        const scores = computePtmIptm(pae_s, inp.token_asym_id, has_frame, T);
        var ipsae_v: f32 = 0.0;
        var pdq_v: f32 = 0.0;
        var pdq2_v: f32 = 0.0;
        var lis_v: f32 = 0.0;
        if (scores.iptm > 0.0) {
            const pae_mat = try self.allocator.alloc(f32, tt);
            defer self.allocator.free(pae_mat);
            for (0..T) |i| {
                for (0..T) |j| {
                    const base = (i * T + j) * pae_bins;
                    var mx: f32 = -std.math.inf(f32);
                    for (0..pae_bins) |b| mx = @max(mx, pae_s[base + b]);
                    var denom: f64 = 0.0;
                    var ep: f64 = 0.0;
                    for (0..pae_bins) |b| {
                        const w = @exp(@as(f64, pae_s[base + b] - mx));
                        denom += w;
                        ep += w * ((@as(f64, @floatFromInt(b)) + 0.5) * 0.5);
                    }
                    pae_mat[i * T + j] = @floatCast(ep / @max(denom, 1e-30));
                }
            }
            var ir = try ipsae_mod.computeFromAtoms(self.allocator, pae_mat, inp.atom_records, inp.rep_atom_idx, coords, plddt_atom, 100.0, inp.token_asym_id);
            defer ir.deinit();
            ipsae_v = ir.ipsae;
            pdq_v = ir.pdockq;
            pdq2_v = ir.pdockq2;
            lis_v = ir.lis;
        }
        return .{
            .allocator = self.allocator,
            .plddt_atom = plddt_atom,
            .mean_plddt = mean_plddt,
            .ptm = scores.ptm,
            .iptm = scores.iptm,
            .ipsae = ipsae_v,
            .pdockq = pdq_v,
            .pdockq2 = pdq2_v,
            .lis = lis_v,
        };
    }
};

fn computePtmIptm(pae_logits: []const f32, asym_id: []const u32, token_has_frame: []const bool, T: u32) struct { ptm: f32, iptm: f32 } {
    const n_eff: f64 = @floatFromInt(@max(T, 19));
    const d0: f64 = 1.24 * std.math.cbrt(n_eff - 15.0) - 1.8;
    var best_ptm: f64 = 0.0;
    var best_iptm: f64 = 0.0;
    var has_inter = false;

    for (0..T) |i| {
        if (i < token_has_frame.len and !token_has_frame[i]) continue;
        var sum_all: f64 = 0.0;
        var sum_inter: f64 = 0.0;
        var cnt_inter: usize = 0;
        for (0..T) |j| {
            const base = (i * T + j) * pae_bins;
            var mx: f32 = -std.math.inf(f32);
            for (0..pae_bins) |b| mx = @max(mx, pae_logits[base + b]);
            var denom: f64 = 0.0;
            var tm_ij: f64 = 0.0;
            for (0..pae_bins) |b| {
                const w: f64 = @exp(@as(f64, pae_logits[base + b] - mx));
                denom += w;
                const center: f64 = (@as(f64, @floatFromInt(b)) + 0.5) * 0.5;
                tm_ij += w / (1.0 + (center / d0) * (center / d0));
            }
            const val = tm_ij / @max(denom, 1e-30);
            sum_all += val;
            if (asym_id[i] != asym_id[j]) {
                sum_inter += val;
                cnt_inter += 1;
            }
        }
        best_ptm = @max(best_ptm, sum_all / @as(f64, @floatFromInt(@max(T, 1))));
        if (cnt_inter > 0) {
            has_inter = true;
            best_iptm = @max(best_iptm, sum_inter / @as(f64, @floatFromInt(cnt_inter)));
        }
    }
    return .{
        .ptm = @floatCast(best_ptm),
        .iptm = if (has_inter) @floatCast(best_iptm) else 0.0,
    };
}

fn centreRandomAugment(x: []f32, n: usize, rng: std.Random) void {
    var mean = [3]f64{ 0, 0, 0 };
    for (0..n) |i| {
        mean[0] += x[i * 3 + 0];
        mean[1] += x[i * 3 + 1];
        mean[2] += x[i * 3 + 2];
    }
    const inv = 1.0 / @as(f64, @floatFromInt(@max(n, 1)));
    mean[0] *= inv;
    mean[1] *= inv;
    mean[2] *= inv;

    const q0 = rng.floatNorm(f64);
    const q1 = rng.floatNorm(f64);
    const q2 = rng.floatNorm(f64);
    const q3 = rng.floatNorm(f64);
    const qn = @sqrt(@max(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3, 1e-12));
    const w = q0 / qn;
    const vx = q1 / qn;
    const vy = q2 / qn;
    const vz = q3 / qn;
    const R = [9]f64{
        1 - 2 * (vy * vy + vz * vz), 2 * (vx * vy - w * vz),      2 * (vx * vz + w * vy),
        2 * (vx * vy + w * vz),      1 - 2 * (vx * vx + vz * vz), 2 * (vy * vz - w * vx),
        2 * (vx * vz - w * vy),      2 * (vy * vz + w * vx),      1 - 2 * (vx * vx + vy * vy),
    };
    const tx = rng.floatNorm(f64);
    const ty = rng.floatNorm(f64);
    const tz = rng.floatNorm(f64);

    for (0..n) |i| {
        const px = @as(f64, x[i * 3 + 0]) - mean[0];
        const py = @as(f64, x[i * 3 + 1]) - mean[1];
        const pz = @as(f64, x[i * 3 + 2]) - mean[2];
        x[i * 3 + 0] = @floatCast(R[0] * px + R[1] * py + R[2] * pz + tx);
        x[i * 3 + 1] = @floatCast(R[3] * px + R[4] * py + R[5] * pz + ty);
        x[i * 3 + 2] = @floatCast(R[6] * px + R[7] * py + R[8] * pz + tz);
    }
}

test "af3 polymer restype and ptm helpers" {
    try std.testing.expectEqual(@as(u32, 0), msaProtCharToAf3Id('A'));
    try std.testing.expectEqual(@as(u32, 19), msaProtCharToAf3Id('V'));
    try std.testing.expectEqual(@as(u32, 20), msaProtCharToAf3Id('X'));
    try std.testing.expectEqual(@as(u32, 21), msaProtCharToAf3Id('-'));

    var logits: [4 * pae_bins]f32 = undefined;
    @memset(&logits, 0.0);
    const asym = [_]u32{ 1, 2 };
    const hf = [_]bool{ true, true };
    const sc = computePtmIptm(&logits, &asym, &hf, 2);
    try std.testing.expect(sc.ptm > 0.0 and sc.ptm < 1.0);
    try std.testing.expect(sc.iptm > 0.0 and sc.iptm < 1.0);
}
