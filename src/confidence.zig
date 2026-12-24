//! SimpleFold2 Confidence Head (`ConfidenceHead`) and AlphaFold3-style
//! confidence metrics (pLDDT, pTM, ipTM, gPDE, steric clash, ranking score)
//! on Apple Metal GPU.
//!
//! Matches `simplefold2/confidence/mlx/head.py` and `simplefold2/confidence/metrics.py`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const gpu = @import("gpu.zig");
const metal = gpu.metal;
const st = @import("safetensors.zig");
const feat = @import("featurize.zig");
const sf2 = @import("sf2.zig");
const ipsae_mod = @import("ipsae.zig");

const ln_eps: f32 = 1e-5;
const clamp_s_trunk: f32 = 512.0;

const LayerNormWeights = struct {
    w: metal.Buffer,
    b: metal.Buffer,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8) !LayerNormWeights {
        var b1: [256]u8 = undefined;
        const wk = try std.fmt.bufPrint(&b1, "{s}.weight", .{prefix});
        const w = try eng.loadF32(store, wk);
        errdefer w.deinit();
        const bk = try std.fmt.bufPrint(&b1, "{s}.bias", .{prefix});
        const b = try eng.loadF32(store, bk);
        return .{ .w = w, .b = b };
    }

    fn deinit(self: LayerNormWeights) void {
        self.w.deinit();
        self.b.deinit();
    }
};

const TriMulWeights = struct {
    norm_in: LayerNormWeights,
    proj_a: gpu.Linear,
    proj_b: gpu.Linear,
    gate_a: gpu.Linear,
    gate_b: gpu.Linear,
    norm_out: LayerNormWeights,
    proj_out: gpu.Linear,
    gate_out: gpu.Linear,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8) !TriMulWeights {
        var b: [256]u8 = undefined;
        const norm_in = try LayerNormWeights.load(eng, store, try std.fmt.bufPrint(&b, "{s}.norm_in", .{prefix}));
        errdefer norm_in.deinit();
        const proj_a = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_a", .{prefix}), false, false);
        errdefer proj_a.deinit();
        const proj_b = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_b", .{prefix}), false, false);
        errdefer proj_b.deinit();
        const gate_a = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.gate_a", .{prefix}), false, false);
        errdefer gate_a.deinit();
        const gate_b = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.gate_b", .{prefix}), false, false);
        errdefer gate_b.deinit();
        const norm_out = try LayerNormWeights.load(eng, store, try std.fmt.bufPrint(&b, "{s}.norm_out", .{prefix}));
        errdefer norm_out.deinit();
        const proj_out = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_out", .{prefix}), false, false);
        errdefer proj_out.deinit();
        const gate_out = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.gate_out", .{prefix}), false, false);
        return .{
            .norm_in = norm_in,
            .proj_a = proj_a,
            .proj_b = proj_b,
            .gate_a = gate_a,
            .gate_b = gate_b,
            .norm_out = norm_out,
            .proj_out = proj_out,
            .gate_out = gate_out,
        };
    }

    fn deinit(self: TriMulWeights) void {
        self.norm_in.deinit();
        self.proj_a.deinit();
        self.proj_b.deinit();
        self.gate_a.deinit();
        self.gate_b.deinit();
        self.norm_out.deinit();
        self.proj_out.deinit();
        self.gate_out.deinit();
    }
};

const HeadLayer = struct {
    blk: sf2.Block,
    pair_to_bias_ln: LayerNormWeights,
    pair_to_bias_proj: gpu.Linear,
    pair_update_ln: LayerNormWeights,
    pair_update_proj: gpu.Linear,
    pt_ln: LayerNormWeights,
    pt_lin1: gpu.Linear,
    pt_lin2: gpu.Linear,
    tri_out: TriMulWeights,
    tri_in: TriMulWeights,

    fn deinit(self: HeadLayer) void {
        self.blk.deinit();
        self.pair_to_bias_ln.deinit();
        self.pair_to_bias_proj.deinit();
        self.pair_update_ln.deinit();
        self.pair_update_proj.deinit();
        self.pt_ln.deinit();
        self.pt_lin1.deinit();
        self.pt_lin2.deinit();
        self.tri_out.deinit();
        self.tri_in.deinit();
    }
};

pub const ConfidenceMetrics = struct {
    allocator: Allocator,
    plddt_atom: []f32, // [N] in [0, 100]
    mean_plddt: f32, // [0, 100]
    ptm: f32,
    iptm: f32,
    ipsae: f32 = 0.0,
    pdockq: f32 = 0.0,
    pdockq2: f32 = 0.0,
    lis: f32 = 0.0,
    gpde: f32,
    fraction_disordered: f32 = 0.0,
    has_clash: bool,
    ranking_score: f32,

    pub fn deinit(self: *ConfidenceMetrics) void {
        self.allocator.free(self.plddt_atom);
        self.* = undefined;
    }
};

pub const ConfidenceHead = struct {
    allocator: Allocator,
    hidden_size: u32,
    pair_rank: u32,
    num_heads: u32,
    num_plddt_bins: u32,
    num_pae_bins: u32,
    num_pde_bins: u32,
    num_distogram_bins: u32,
    max_atoms_per_token: u32,

    s_trunk_ln: LayerNormWeights,
    flow_latent_ln: LayerNormWeights,
    s_combine_proj: gpu.Linear,
    pair_sum_a: gpu.Linear,
    pair_sum_b: gpu.Linear,
    distance_bins: []f32,
    distance_proj_w: metal.Buffer, // [C, n_bins]

    layers: []HeadLayer,

    pae_ln: LayerNormWeights,
    pae_head: gpu.Linear,
    pde_ln: LayerNormWeights,
    pde_head: gpu.Linear,
    distogram_ln: LayerNormWeights,
    distogram_head: gpu.Linear,
    plddt_ln: LayerNormWeights,
    plddt_weight: metal.Buffer, // [max_atoms_per_token, D, num_plddt_bins]

    pub fn load(allocator: Allocator, eng: *gpu.Engine, confidence_file: []const u8) !ConfidenceHead {
        var store = try st.Store.open(allocator, confidence_file);
        defer store.deinit();
        eng.beginWeightCacheStore(&store, false);
        errdefer eng.abortWeightCache();

        const s_trunk_ln = try LayerNormWeights.load(eng, &store, "s_trunk_ln");
        errdefer s_trunk_ln.deinit();
        const flow_latent_ln = try LayerNormWeights.load(eng, &store, "flow_latent_ln");
        errdefer flow_latent_ln.deinit();
        const s_combine_proj = try eng.loadLinear(&store, "s_combine_proj", false, false);
        errdefer s_combine_proj.deinit();
        const pair_sum_a = try eng.loadLinear(&store, "pair_sum_a", false, false);
        errdefer pair_sum_a.deinit();
        const pair_sum_b = try eng.loadLinear(&store, "pair_sum_b", false, false);
        errdefer pair_sum_b.deinit();

        const db_info = store.get("distance_bins") orelse return error.MissingTensor;
        const distance_bins = try allocator.alloc(f32, db_info.numel());
        errdefer allocator.free(distance_bins);
        try store.copyAsF32("distance_bins", distance_bins);

        const distance_proj_w = try eng.loadF32(&store, "distance_proj.weight");
        errdefer distance_proj_w.deinit();

        // Count blocks
        var depth: usize = 0;
        var buf: [256]u8 = undefined;
        while (true) : (depth += 1) {
            const k = try std.fmt.bufPrint(&buf, "blocks.{d}.attn.proj.weight", .{depth});
            if (store.get(k) == null) break;
        }
        if (depth == 0) return error.MissingTensor;

        const layers = try allocator.alloc(HeadLayer, depth);
        errdefer allocator.free(layers);
        var loaded: usize = 0;
        errdefer for (layers[0..loaded]) |l| l.deinit();

        for (0..depth) |i| {
            const blk = try sf2.Block.load(eng, &store, try std.fmt.bufPrint(&buf, "blocks.{d}", .{i}), false, false);
            errdefer blk.deinit();
            const p2b_ln = try LayerNormWeights.load(eng, &store, try std.fmt.bufPrint(&buf, "pair_to_bias_lns.{d}", .{i}));
            errdefer p2b_ln.deinit();
            const p2b_proj = try eng.loadLinear(&store, try std.fmt.bufPrint(&buf, "pair_to_bias_projs.{d}", .{i}), false, false);
            errdefer p2b_proj.deinit();
            const pu_ln = try LayerNormWeights.load(eng, &store, try std.fmt.bufPrint(&buf, "pair_update_lns.{d}", .{i}));
            errdefer pu_ln.deinit();
            const pu_proj = try eng.loadLinear(&store, try std.fmt.bufPrint(&buf, "pair_update_projs.{d}", .{i}), false, false);
            errdefer pu_proj.deinit();
            const pt_ln = try LayerNormWeights.load(eng, &store, try std.fmt.bufPrint(&buf, "pair_transitions.{d}.0", .{i}));
            errdefer pt_ln.deinit();
            const pt_lin1 = try eng.loadLinear(&store, try std.fmt.bufPrint(&buf, "pair_transitions.{d}.1", .{i}), true, false);
            errdefer pt_lin1.deinit();
            const pt_lin2 = try eng.loadLinear(&store, try std.fmt.bufPrint(&buf, "pair_transitions.{d}.3", .{i}), true, false);
            errdefer pt_lin2.deinit();
            const tri_out = try TriMulWeights.load(eng, &store, try std.fmt.bufPrint(&buf, "tri_mul_out.{d}", .{i}));
            errdefer tri_out.deinit();
            const tri_in = try TriMulWeights.load(eng, &store, try std.fmt.bufPrint(&buf, "tri_mul_in.{d}", .{i}));

            layers[i] = .{
                .blk = blk,
                .pair_to_bias_ln = p2b_ln,
                .pair_to_bias_proj = p2b_proj,
                .pair_update_ln = pu_ln,
                .pair_update_proj = pu_proj,
                .pt_ln = pt_ln,
                .pt_lin1 = pt_lin1,
                .pt_lin2 = pt_lin2,
                .tri_out = tri_out,
                .tri_in = tri_in,
            };
            loaded += 1;
        }

        const pae_ln = try LayerNormWeights.load(eng, &store, "pae_ln");
        errdefer pae_ln.deinit();
        const pae_head = try eng.loadLinear(&store, "pae_head", true, false);
        errdefer pae_head.deinit();
        const pde_ln = try LayerNormWeights.load(eng, &store, "pde_ln");
        errdefer pde_ln.deinit();
        const pde_head = try eng.loadLinear(&store, "pde_head", true, false);
        errdefer pde_head.deinit();
        const distogram_ln = try LayerNormWeights.load(eng, &store, "distogram_ln");
        errdefer distogram_ln.deinit();
        const distogram_head = try eng.loadLinear(&store, "distogram_head", true, false);
        errdefer distogram_head.deinit();
        const plddt_ln = try LayerNormWeights.load(eng, &store, "plddt_ln");
        errdefer plddt_ln.deinit();

        const pw_info = store.get("plddt_weight") orelse return error.MissingTensor;
        if (pw_info.ndim != 3) return error.ShapeMismatch;
        const plddt_weight = try eng.loadF32(&store, "plddt_weight");
        errdefer plddt_weight.deinit();

        eng.endWeightCache();
        return .{
            .allocator = allocator,
            .hidden_size = s_combine_proj.out_dim,
            .pair_rank = pair_sum_a.out_dim,
            .num_heads = layers[0].blk.num_heads,
            .num_plddt_bins = @intCast(pw_info.shape[2]),
            .num_pae_bins = pae_head.out_dim,
            .num_pde_bins = pde_head.out_dim,
            .num_distogram_bins = distogram_head.out_dim,
            .max_atoms_per_token = @intCast(pw_info.shape[0]),
            .s_trunk_ln = s_trunk_ln,
            .flow_latent_ln = flow_latent_ln,
            .s_combine_proj = s_combine_proj,
            .pair_sum_a = pair_sum_a,
            .pair_sum_b = pair_sum_b,
            .distance_bins = distance_bins,
            .distance_proj_w = distance_proj_w,
            .layers = layers,
            .pae_ln = pae_ln,
            .pae_head = pae_head,
            .pde_ln = pde_ln,
            .pde_head = pde_head,
            .distogram_ln = distogram_ln,
            .distogram_head = distogram_head,
            .plddt_ln = plddt_ln,
            .plddt_weight = plddt_weight,
        };
    }

    pub fn deinit(self: *ConfidenceHead) void {
        self.s_trunk_ln.deinit();
        self.flow_latent_ln.deinit();
        self.s_combine_proj.deinit();
        self.pair_sum_a.deinit();
        self.pair_sum_b.deinit();
        self.allocator.free(self.distance_bins);
        self.distance_proj_w.deinit();
        for (self.layers) |l| l.deinit();
        self.allocator.free(self.layers);
        self.pae_ln.deinit();
        self.pae_head.deinit();
        self.pde_ln.deinit();
        self.pde_head.deinit();
        self.distogram_ln.deinit();
        self.distogram_head.deinit();
        self.plddt_ln.deinit();
        self.plddt_weight.deinit();
        self.* = undefined;
    }

    fn runTriMul(
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        tm: TriMulWeights,
        z: metal.Buffer, // [T*T, C], updated in place
        z_in: metal.Buffer, // [T*T, C]
        tmp_g: metal.Buffer, // [T*T, C]
        tmp_p: metal.Buffer, // [T*T, C]
        a_buf: metal.Buffer, // [T*T, C]
        b_buf: metal.Buffer, // [T*T, C]
        T: u32,
        C: u32,
        outgoing: bool,
    ) void {
        const TT = T * T;
        const TTC = TT * C;
        eng.layerNorm(enc, z, tm.norm_in.w, tm.norm_in.b, z_in, TT, C, ln_eps);
        eng.linear(enc, z_in, tm.gate_a, tmp_g, TT);
        eng.linear(enc, z_in, tm.proj_a, tmp_p, TT);
        eng.sigmoidMul(enc, tmp_g, tmp_p, a_buf, TTC);

        eng.linear(enc, z_in, tm.gate_b, tmp_g, TT);
        eng.linear(enc, z_in, tm.proj_b, tmp_p, TT);
        eng.sigmoidMul(enc, tmp_g, tmp_p, b_buf, TTC);

        eng.triMulContract(enc, a_buf, b_buf, tmp_p, T, C, outgoing);
        eng.layerNorm(enc, tmp_p, tm.norm_out.w, tm.norm_out.b, tmp_p, TT, C, ln_eps);
        eng.linear(enc, tmp_p, tm.proj_out, a_buf, TT);
        eng.linear(enc, z_in, tm.gate_out, tmp_g, TT);
        eng.sigmoidMulAdd(enc, z, tmp_g, a_buf, TTC);
    }

    /// Score one predicted structure (`coords` in Angstrom) given `(s_trunk, flow_latent)`
    /// produced by `sf2.Model.forwardConfidenceLatents`.
    pub fn score(
        self: *const ConfidenceHead,
        allocator: Allocator,
        eng: *gpu.Engine,
        pf: *const feat.ProteinFeatures,
        s_trunk_host: []const f32, // [M * D]
        flow_latent_host: []const f32, // [M * D]
        coords: []const f32, // [N * 3] in Angstrom
    ) !ConfidenceMetrics {
        const pool = metal.AutoreleasePool.push();
        defer pool.pop();

        const T = pf.n_tokens;
        const N = pf.n_atoms;
        const D = self.hidden_size;
        const C = self.pair_rank;
        const H = self.num_heads;
        const TT: u32 = @intCast(@as(usize, T) * T);
        const TT_u: usize = @as(usize, T) * T;
        const n_dist_bins: u32 = @intCast(self.distance_bins.len + 1);

        // 1. Compute distance_bin_idx [T, T] on CPU from representative atom coords (in Angstrom)
        const dist_bin_buf = try eng.allocU32(TT_u);
        defer dist_bin_buf.deinit();
        {
            const bins_dst = dist_bin_buf.slice(u32);
            for (0..T) |i| {
                const ri = pf.token_rep_atom_idxs[i];
                const xi = coords[ri * 3 + 0];
                const yi = coords[ri * 3 + 1];
                const zi = coords[ri * 3 + 2];
                for (0..T) |j| {
                    const rj = pf.token_rep_atom_idxs[j];
                    const dx = xi - coords[rj * 3 + 0];
                    const dy = yi - coords[rj * 3 + 1];
                    const dz = zi - coords[rj * 3 + 2];
                    const d = @sqrt(dx * dx + dy * dy + dz * dz);
                    var b: u32 = 0;
                    for (self.distance_bins) |edge| {
                        if (d > edge) b += 1;
                    }
                    bins_dst[i * T + j] = b;
                }
            }
        }

        const rope = try sf2.Model.buildNDimRoPE(eng, pf.residue_pe_pos, T, self.layers[0].blk.head_dim, self.layers[0].blk.rope_bases);
        defer rope.cos.deinit();
        defer rope.sin.deinit();

        // Upload s_trunk and flow_latent
        const s_trunk_buf = try eng.allocF32(@as(usize, T) * D);
        defer s_trunk_buf.deinit();
        @memcpy(s_trunk_buf.slice(f32)[0 .. @as(usize, T) * D], s_trunk_host);

        const fl_buf = try eng.allocF32(@as(usize, T) * D);
        defer fl_buf.deinit();
        @memcpy(fl_buf.slice(f32)[0 .. @as(usize, T) * D], flow_latent_host);

        // Scratch buffers
        const s_cat = try eng.allocF32(@as(usize, T) * 2 * D);
        defer s_cat.deinit();
        const s_buf = try eng.allocF32(@as(usize, T) * D);
        defer s_buf.deinit();
        const pa_buf = try eng.allocF32(@as(usize, T) * C);
        defer pa_buf.deinit();
        const pb_buf = try eng.allocF32(@as(usize, T) * C);
        defer pb_buf.deinit();
        const p12_buf = try eng.allocF32(@as(usize, T) * 2 * C);
        defer p12_buf.deinit();

        const z_buf = try eng.allocF32(@as(usize, TT) * C);
        defer z_buf.deinit();
        const z_in = try eng.allocF32(@as(usize, TT) * C);
        defer z_in.deinit();
        const z_g = try eng.allocF32(@as(usize, TT) * C);
        defer z_g.deinit();
        const z_p = try eng.allocF32(@as(usize, TT) * C);
        defer z_p.deinit();
        const z_a = try eng.allocF32(@as(usize, TT) * C);
        defer z_a.deinit();
        const z_b = try eng.allocF32(@as(usize, TT) * C);
        defer z_b.deinit();
        const pt_mid_dim = self.layers[0].pt_lin1.out_dim;
        const pt_mid = try eng.allocF32(@as(usize, TT) * pt_mid_dim);
        defer pt_mid.deinit();
        const attn_bias = try eng.allocF32(@as(usize, TT) * H);
        defer attn_bias.deinit();

        // Token block scratch
        const tok_h = try eng.allocF32(@as(usize, T) * D);
        defer tok_h.deinit();
        const tok_qkv = try eng.allocF32(@as(usize, T) * 3 * D);
        defer tok_qkv.deinit();
        const tok_q = try eng.allocF32(@as(usize, T) * D);
        defer tok_q.deinit();
        const tok_k = try eng.allocF32(@as(usize, T) * D);
        defer tok_k.deinit();
        const tok_v = try eng.allocF32(@as(usize, T) * D);
        defer tok_v.deinit();
        const tok_attn = try eng.allocF32(@as(usize, T) * D);
        defer tok_attn.deinit();
        const tok_mlp1 = try eng.allocF32(@as(usize, T) * self.layers[0].blk.mlp_hidden);
        defer tok_mlp1.deinit();
        const tok_mlp3 = try eng.allocF32(@as(usize, T) * self.layers[0].blk.mlp_hidden);
        defer tok_mlp3.deinit();

        // Output buffers
        const pae_logits_buf = try eng.allocF32(@as(usize, TT) * self.num_pae_bins);
        defer pae_logits_buf.deinit();
        const pde_logits_buf = try eng.allocF32(@as(usize, TT) * self.num_pde_bins);
        defer pde_logits_buf.deinit();
        const dist_logits_buf = try eng.allocF32(@as(usize, TT) * self.num_distogram_bins);
        defer dist_logits_buf.deinit();
        const dist_tmp_buf = try eng.allocF32(@as(usize, TT) * self.num_distogram_bins);
        defer dist_tmp_buf.deinit();

        const a2t_u32 = try eng.allocU32(N);
        defer a2t_u32.deinit();
        @memcpy(a2t_u32.slice(u32)[0..N], pf.atom_to_token_map);
        const slot_u32 = try eng.allocU32(N);
        defer slot_u32.deinit();
        @memcpy(slot_u32.slice(u32)[0..N], pf.atom_to_tokatom_idx);

        const atom_s = try eng.allocF32(@as(usize, N) * D);
        defer atom_s.deinit();
        const plddt_logits_buf = try eng.allocF32(@as(usize, N) * self.num_plddt_bins);
        defer plddt_logits_buf.deinit();

        // Execute entire ConfidenceHead on Metal GPU!
        {
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);

            // s = s_combine_proj([s_trunk_ln(clip(s_trunk, -512, 512)), flow_latent_ln(flow_latent)])
            eng.clipInplace(&enc, s_trunk_buf, T * D, clamp_s_trunk);
            eng.layerNorm(&enc, s_trunk_buf, self.s_trunk_ln.w, self.s_trunk_ln.b, s_trunk_buf, T, D, ln_eps);
            eng.layerNorm(&enc, fl_buf, self.flow_latent_ln.w, self.flow_latent_ln.b, fl_buf, T, D, ln_eps);
            eng.copyCols(&enc, s_trunk_buf, s_cat, T, D, D, 0, 2 * D, 0);
            eng.copyCols(&enc, fl_buf, s_cat, T, D, D, 0, 2 * D, D);
            eng.linear(&enc, s_cat, self.s_combine_proj, s_buf, T);

            // z = pair_sum_a(s)[:, None] + pair_sum_b(s)[None, :] + distance_proj[dist_bin]
            eng.linear(&enc, s_buf, self.pair_sum_a, pa_buf, T);
            eng.linear(&enc, s_buf, self.pair_sum_b, pb_buf, T);
            eng.pairInit(&enc, z_buf, pa_buf, pb_buf, dist_bin_buf, self.distance_proj_w, T, C, n_dist_bins);

            // 4 joint token + pair blocks
            for (self.layers) |layer| {
                // pair -> per-head attention bias [T, T, H]
                eng.layerNorm(&enc, z_buf, layer.pair_to_bias_ln.w, layer.pair_to_bias_ln.b, z_in, TT, C, ln_eps);
                eng.linear(&enc, z_in, layer.pair_to_bias_proj, attn_bias, TT);

                // token TransformerBlock with additive pair bias
                sf2.Model.runBlockBiased(
                    eng,
                    &enc,
                    layer.blk,
                    s_buf,
                    null,
                    rope.cos,
                    rope.sin,
                    attn_bias,
                    T,
                    0,
                    0,
                    eng.dummy,
                    eng.dummy,
                    tok_h,
                    tok_qkv,
                    tok_q,
                    tok_k,
                    tok_v,
                    tok_attn,
                    tok_mlp1,
                    tok_mlp3,
                );

                // z += p1[:, None] + p2[None, :]
                eng.layerNorm(&enc, s_buf, layer.pair_update_ln.w, layer.pair_update_ln.b, tok_h, T, D, ln_eps);
                eng.linear(&enc, tok_h, layer.pair_update_proj, p12_buf, T);
                eng.pairOuterAdd(&enc, z_buf, p12_buf, T, C);

                // Triangle multiplicative updates (outgoing, then incoming)
                runTriMul(eng, &enc, layer.tri_out, z_buf, z_in, z_g, z_p, z_a, z_b, T, C, true);
                runTriMul(eng, &enc, layer.tri_in, z_buf, z_in, z_g, z_p, z_a, z_b, T, C, false);

                // Pair transition: z += lin2(relu(lin1(ln(z))))
                eng.layerNorm(&enc, z_buf, layer.pt_ln.w, layer.pt_ln.b, z_in, TT, C, ln_eps);
                eng.linear(&enc, z_in, layer.pt_lin1, pt_mid, TT);
                eng.reluInplace(&enc, pt_mid, TT * pt_mid_dim);
                eng.linear(&enc, pt_mid, layer.pt_lin2, z_a, TT);
                eng.addScaled(&enc, z_buf, z_a, TT * C, 1.0);
            }

            // Heads: pAE, pDE (symmetrized input), distogram (symmetrized output), pLDDT
            eng.layerNorm(&enc, z_buf, self.pae_ln.w, self.pae_ln.b, z_in, TT, C, ln_eps);
            eng.linear(&enc, z_in, self.pae_head, pae_logits_buf, TT);

            eng.pairSymAdd(&enc, z_buf, z_a, T, C);
            eng.layerNorm(&enc, z_a, self.pde_ln.w, self.pde_ln.b, z_in, TT, C, ln_eps);
            eng.linear(&enc, z_in, self.pde_head, pde_logits_buf, TT);

            eng.layerNorm(&enc, z_buf, self.distogram_ln.w, self.distogram_ln.b, z_in, TT, C, ln_eps);
            eng.linear(&enc, z_in, self.distogram_head, dist_tmp_buf, TT);
            eng.pairSymAdd(&enc, dist_tmp_buf, dist_logits_buf, T, self.num_distogram_bins);

            eng.gatherRows(&enc, s_buf, a2t_u32, atom_s, N, D);
            eng.layerNorm(&enc, atom_s, self.plddt_ln.w, self.plddt_ln.b, atom_s, N, D, ln_eps);
            eng.plddtProject(&enc, atom_s, self.plddt_weight, slot_u32, plddt_logits_buf, N, D, self.num_plddt_bins, self.max_atoms_per_token);

            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        // 2. Compute scalar metrics on CPU in fp64 (exact match to `simplefold2/confidence/metrics.py`)
        const plddt_atom = try allocator.alloc(f32, N);
        errdefer allocator.free(plddt_atom);
        const pl_raw = plddt_logits_buf.slice(f32);
        const nb_pl: usize = self.num_plddt_bins;
        const bw_pl: f64 = 1.0 / @as(f64, @floatFromInt(nb_pl));
        var plddt_sum: f64 = 0.0;
        for (0..N) |a| {
            const row = pl_raw[a * nb_pl ..][0..nb_pl];
            var max_v: f32 = -std.math.inf(f32);
            for (row) |v| max_v = @max(max_v, v);
            var sum_e: f64 = 0.0;
            var exp_val: f64 = 0.0;
            for (row, 0..) |v, bi| {
                const e = @exp(@as(f64, v - max_v));
                sum_e += e;
                exp_val += e * ((@as(f64, @floatFromInt(bi)) + 0.5) * bw_pl);
            }
            const p100: f64 = 100.0 * (exp_val / sum_e);
            plddt_atom[a] = @floatCast(p100);
            plddt_sum += p100;
        }
        const mean_plddt: f32 = @floatCast(plddt_sum / @as(f64, @floatFromInt(N)));

        // pTM & ipTM from pAE logits [T, T, 64] on [0, 32]
        const nb_pae: usize = self.num_pae_bins;
        if (nb_pae > 128) return error.UnsupportedConfig;
        const ptm_norm: f64 = 1.24 * std.math.pow(f64, @floatFromInt(@max(T, 19) - 15), 1.0 / 3.0) - 1.8;
        const bw_pae: f64 = 32.0 / @as(f64, @floatFromInt(nb_pae));
        var bin_w: [128]f64 = undefined;
        for (0..nb_pae) |bi| {
            const center = (@as(f64, @floatFromInt(bi)) + 0.5) * bw_pae;
            const r = center / ptm_norm;
            bin_w[bi] = 1.0 / (1.0 + r * r);
        }

        const pae_raw = pae_logits_buf.slice(f32);
        const pae_mat: ?[]f32 = if (pf.chains.len > 1) try allocator.alloc(f32, TT_u) else null;
        defer if (pae_mat) |pm| allocator.free(pm);
        var bin_centers: [128]f64 = undefined;
        for (0..nb_pae) |bi| bin_centers[bi] = (@as(f64, @floatFromInt(bi)) + 0.5) * bw_pae;

        var best_ptm: f64 = 0.0;
        var best_iptm: f64 = 0.0;
        for (0..T) |i| {
            var row_ptm_sum: f64 = 0.0;
            var row_iptm_sum: f64 = 0.0;
            var diff_cnt: f64 = 0.0;
            const ci = pf.token_asym_id[i];
            for (0..T) |j| {
                const row = pae_raw[(i * T + j) * nb_pae ..][0..nb_pae];
                var max_v: f32 = -std.math.inf(f32);
                for (row) |v| max_v = @max(max_v, v);
                var sum_e: f64 = 0.0;
                var w_sum: f64 = 0.0;
                var e_pae: f64 = 0.0;
                for (row, 0..) |v, bi| {
                    const e = @exp(@as(f64, v - max_v));
                    sum_e += e;
                    w_sum += e * bin_w[bi];
                    e_pae += e * bin_centers[bi];
                }
                if (pae_mat) |pm| pm[i * T + j] = @floatCast(e_pae / sum_e);
                const cell = w_sum / sum_e;
                row_ptm_sum += cell;
                if (pf.token_asym_id[j] != ci) {
                    row_iptm_sum += cell;
                    diff_cnt += 1.0;
                }
            }
            const ptm_i = row_ptm_sum / @as(f64, @floatFromInt(T));
            if (ptm_i > best_ptm) best_ptm = ptm_i;
            if (diff_cnt > 0.0) {
                const iptm_i = row_iptm_sum / (1e-8 + diff_cnt);
                if (iptm_i > best_iptm) best_iptm = iptm_i;
            }
        }

        // Dunbrack Lab ipSAE / pDockQ / pDockQ2 / LIS for multimers
        var ipsae_v: f32 = 0.0;
        var pdockq_v: f32 = 0.0;
        var pdockq2_v: f32 = 0.0;
        var lis_v: f32 = 0.0;
        if (pae_mat) |pm| {
            const cb_coords = try allocator.alloc([3]f32, T);
            defer allocator.free(cb_coords);
            const plddt_tok = try allocator.alloc(f32, T);
            defer allocator.free(plddt_tok);
            const is_poly = try allocator.alloc(bool, T);
            defer allocator.free(is_poly);
            const is_nuc = try allocator.alloc(bool, T);
            defer allocator.free(is_nuc);
            @memset(is_poly, true);
            @memset(is_nuc, false);
            for (0..T) |t| {
                const ra = pf.token_rep_atom_idxs[t];
                cb_coords[t] = .{ coords[ra * 3 + 0], coords[ra * 3 + 1], coords[ra * 3 + 2] };
                plddt_tok[t] = plddt_atom[ra];
            }
            var ir = try ipsae_mod.compute(
                allocator,
                pm,
                cb_coords,
                plddt_tok,
                pf.token_asym_id,
                is_poly,
                is_nuc,
                ipsae_mod.default_pae_cutoff,
                ipsae_mod.default_dist_cutoff,
            );
            defer ir.deinit();
            ipsae_v = ir.ipsae;
            pdockq_v = ir.pdockq;
            pdockq2_v = ir.pdockq2;
            lis_v = ir.lis;
        }

        // gPDE from pde_logits [T, T, 64] ([0, 32]) and distogram_logits [T, T, 64] ([2, 22], contact <= 8A)
        const nb_pde: usize = self.num_pde_bins;
        const nb_dist: usize = self.num_distogram_bins;
        const bw_pde: f64 = 32.0 / @as(f64, @floatFromInt(nb_pde));
        const bw_dist: f64 = (22.0 - 2.0) / @as(f64, @floatFromInt(nb_dist));
        const pde_raw = pde_logits_buf.slice(f32);
        const dist_raw = dist_logits_buf.slice(f32);
        var gpde_num: f64 = 0.0;
        var gpde_den: f64 = 0.0;
        for (0..TT) |ij| {
            // expected PDE
            const prow = pde_raw[ij * nb_pde ..][0..nb_pde];
            var pm: f32 = -std.math.inf(f32);
            for (prow) |v| pm = @max(pm, v);
            var pse: f64 = 0.0;
            var pval: f64 = 0.0;
            for (prow, 0..) |v, bi| {
                const e = @exp(@as(f64, v - pm));
                pse += e;
                pval += e * ((@as(f64, @floatFromInt(bi)) + 0.5) * bw_pde);
            }
            const pde_ij = pval / pse;

            // contact prob (upper bin edge <= 8.0)
            const drow = dist_raw[ij * nb_dist ..][0..nb_dist];
            var dm: f32 = -std.math.inf(f32);
            for (drow) |v| dm = @max(dm, v);
            var dse: f64 = 0.0;
            var dc: f64 = 0.0;
            for (drow, 0..) |v, bi| {
                const e = @exp(@as(f64, v - dm));
                dse += e;
                const upper_edge = 2.0 + @as(f64, @floatFromInt(bi + 1)) * bw_dist;
                if (upper_edge <= 8.0 + 1e-6) dc += e;
            }
            const cprob = dc / dse;
            gpde_num += cprob * pde_ij;
            gpde_den += cprob;
        }
        const gpde: f32 = @floatCast(gpde_num / (gpde_den + 1e-8));

        // AF3 inter-chain steric clash veto (>100 atom pairs < 1.1 A or >50% of smaller chain)
        var has_clash = false;
        if (pf.chains.len >= 2) {
            const clash_r2: f32 = 1.1 * 1.1;
            // Compute atom ranges per chain
            var starts = try allocator.alloc(usize, pf.chains.len);
            defer allocator.free(starts);
            var ends = try allocator.alloc(usize, pf.chains.len);
            defer allocator.free(ends);
            @memset(starts, N);
            @memset(ends, 0);
            for (0..N) |a| {
                const ch = pf.token_asym_id[pf.atom_to_token_map[a]];
                if (a < starts[ch]) starts[ch] = a;
                if (a + 1 > ends[ch]) ends[ch] = a + 1;
            }
            outer: for (0..pf.chains.len) |ci| {
                const ni = ends[ci] - starts[ci];
                if (ni == 0) continue;
                for (ci + 1..pf.chains.len) |cj| {
                    const nj = ends[cj] - starts[cj];
                    if (nj == 0) continue;
                    var clashes: usize = 0;
                    for (starts[ci]..ends[ci]) |ai| {
                        const xi = coords[ai * 3 + 0];
                        const yi = coords[ai * 3 + 1];
                        const zi = coords[ai * 3 + 2];
                        for (starts[cj]..ends[cj]) |aj| {
                            const dx = xi - coords[aj * 3 + 0];
                            const dy = yi - coords[aj * 3 + 1];
                            const dz = zi - coords[aj * 3 + 2];
                            if (dx * dx + dy * dy + dz * dz < clash_r2) clashes += 1;
                        }
                    }
                    if (clashes > 100 or @as(f64, @floatFromInt(clashes)) / @as(f64, @floatFromInt(@min(ni, nj))) > 0.5) {
                        has_clash = true;
                        break :outer;
                    }
                }
            }
        }

        // Approximate AF3 fraction_disordered using relative solvent exposure (Shrake-Rupley proxy on representative atoms)
        const n_sphere: usize = 32;
        var sphere_pts: [n_sphere][3]f32 = undefined;
        const golden: f32 = std.math.pi * (3.0 - @sqrt(5.0));
        for (0..n_sphere) |si| {
            const y: f32 = 1.0 - (2.0 * @as(f32, @floatFromInt(si)) + 1.0) / @as(f32, @floatFromInt(n_sphere));
            const r: f32 = @sqrt(@max(0.0, 1.0 - y * y));
            const theta: f32 = golden * @as(f32, @floatFromInt(si));
            sphere_pts[si] = .{ @cos(theta) * r, y, @sin(theta) * r };
        }
        const probe_r: f32 = 3.2; // effective residue Cβ+probe radius (Å)
        const occ_r2: f32 = 5.2 * 5.2;
        var n_disordered: usize = 0;
        for (0..T) |i| {
            const ri = pf.token_rep_atom_idxs[i];
            const xi = coords[ri * 3 + 0];
            const yi = coords[ri * 3 + 1];
            const zi = coords[ri * 3 + 2];
            var exposed: usize = 0;
            for (sphere_pts) |sp| {
                const px = xi + probe_r * sp[0];
                const py = yi + probe_r * sp[1];
                const pz = zi + probe_r * sp[2];
                var blocked = false;
                for (0..T) |j| {
                    if (j == i) continue;
                    const rj = pf.token_rep_atom_idxs[j];
                    const dx = px - coords[rj * 3 + 0];
                    const dy = py - coords[rj * 3 + 1];
                    const dz = pz - coords[rj * 3 + 2];
                    if (dx * dx + dy * dy + dz * dz < occ_r2) {
                        blocked = true;
                        break;
                    }
                }
                if (!blocked) exposed += 1;
            }
            const rasa: f32 = @as(f32, @floatFromInt(exposed)) / @as(f32, @floatFromInt(n_sphere));
            if (rasa > 0.583) n_disordered += 1;
        }
        const fraction_disordered: f32 = if (T > 0) @as(f32, @floatFromInt(n_disordered)) / @as(f32, @floatFromInt(T)) else 0.0;

        const base_score: f64 = if (pf.chains.len <= 1) best_ptm else 0.8 * best_iptm + 0.2 * best_ptm;
        const ranking_score: f32 = @floatCast(base_score + 0.5 * @as(f64, fraction_disordered) - (if (has_clash) @as(f64, 100.0) else 0.0));

        return .{
            .allocator = allocator,
            .plddt_atom = plddt_atom,
            .mean_plddt = mean_plddt,
            .ptm = @floatCast(best_ptm),
            .iptm = @floatCast(best_iptm),
            .ipsae = ipsae_v,
            .pdockq = pdockq_v,
            .pdockq2 = pdockq2_v,
            .lis = lis_v,
            .gpde = gpde,
            .fraction_disordered = fraction_disordered,
            .has_clash = has_clash,
            .ranking_score = ranking_score,
        };
    }
};
