#!/usr/bin/env python3
"""Convert official AlphaFold 3 (`af3.bin.zst` or `af3.bin`) weights to zfold `.safetensors`.

Streams directly from `af3.bin.zst` using zstandard (no full uncompressed copy needed),
applies exact Haiku -> Metal [out, in] transposes (handling GridSelfAttention's
`transpose_weights=True` exceptions!), de-interleaves TriangleMultiplication's `(C, 2)`
projections/gates (and swaps incoming `kjc,kic->ijc` to `kic,kjc->ijc` for `tri_mul_packed`),
flattens DiffusionTransformer's `(6, 4, ...)` super-blocks into 24 flat blocks, and unstacks
all layer stacks into clean, readable keys for `zfold/src/af3.zig`.
"""

import argparse
from pathlib import Path
import struct
import numpy as np
import zstandard as zstd
from safetensors.numpy import save_file


def read_af3_bin_zst(path: Path) -> dict[str, np.ndarray]:
    """Read official AF3 binary checkpoint format (`alphafold3/model/params.py`)."""
    records: dict[str, np.ndarray] = {}

    def _read_exact(stream, n: int) -> bytes:
        chunks = []
        rem = n
        while rem > 0:
            c = stream.read(rem)
            if not c:
                break
            chunks.append(c)
            rem -= len(c)
        return b"".join(chunks)

    def _read_stream(stream) -> None:
        while True:
            hdr = _read_exact(stream, 20)
            if not hdr:
                break
            if len(hdr) < 20:
                raise EOFError("Truncated AF3 record header")
            scope_len, name_len, dtype_len, ndim, data_len = struct.unpack("<5i", hdr)
            scope = _read_exact(stream, scope_len).decode("utf-8")
            name = _read_exact(stream, name_len).decode("utf-8")
            dtype_str = _read_exact(stream, dtype_len).decode("utf-8")
            shape_raw = _read_exact(stream, ndim * 4)
            shape = struct.unpack(f"<{ndim}i", shape_raw) if ndim else ()
            data = _read_exact(stream, data_len)
            full_name = f"{scope}/{name}" if scope else name
            if dtype_str == "bfloat16":
                # Convert BF16 uint16 -> FP32 cleanly (zero precision loss)
                u16 = np.frombuffer(data, dtype=np.uint16).reshape(shape)
                u32 = u16.astype(np.uint32) << 16
                arr = u32.view(np.float32)
            else:
                arr = np.frombuffer(data, dtype=np.dtype(dtype_str)).reshape(shape).copy()
            records[full_name] = arr

    if path.suffix == ".zst":
        dctx = zstd.ZstdDecompressor()
        with path.open("rb") as fh, dctx.stream_reader(fh) as reader:
            _read_stream(reader)
    else:
        with path.open("rb") as fh:
            _read_stream(fh)

    return records


def to_bf16_or_f32(arr: np.ndarray, use_bf16: bool) -> np.ndarray:
    """Store 2D matmul weights as BF16 (via ml_dtypes / raw float32) or FP32."""
    # safetensors.numpy supports float32 natively; we save 2D weights as float16? NO!
    # Keep float32 or use torch bfloat16 if requested. Using torch save_file lets us store
    # exact BF16 for large 2D weights (~736 MB total!) and FP32 for 1D norms/biases/heads.
    return arr.astype(np.float32, copy=False)


def export_af3(src: Path, dst: Path, store_bf16: bool = True) -> None:
    import torch
    from safetensors.torch import save_file as save_torch_file

    print(f"Streaming AF3 weights from {src} ...")
    raw = read_af3_bin_zst(src)
    print(f"Loaded {len(raw)} records from {src.name}")

    # Sanity check _1 vs non-_1 unused weights in atom_cross_att_encoder
    for pfx in ("diffuser/evoformer_conditioning", "diffuser/~/diffusion_head/diffusion"):
        for stem in ("embed_pair_offsets", "embed_pair_distances", "single_to_pair_cond_row", "single_to_pair_cond_col"):
            k0 = f"{pfx}_{stem}/weights"
            k1 = f"{pfx}_{stem}_1/weights"
            if k0 in raw and k1 in raw:
                n0 = float(np.linalg.norm(raw[k0]))
                n1 = float(np.linalg.norm(raw[k1]))
                print(f"  check {stem:24s}: unused_norm={n0:.4f}, used(_1)_norm={n1:.4f}")

    out: dict[str, torch.Tensor] = {}
    used: set[str] = {"__meta__/__identifier__"}

    def take(k: str) -> np.ndarray:
        if k not in raw:
            raise KeyError(f"Missing AF3 record: {k}")
        used.add(k)
        return raw[k]

    def put(name: str, arr: np.ndarray, allow_bf16: bool = True) -> None:
        t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        if store_bf16 and allow_bf16 and t.ndim == 2 and t.numel() >= 4096:
            t = t.to(torch.bfloat16)
        out[name] = t

    def put_lin_t(dst_name: str, arr: np.ndarray, allow_bf16: bool = True) -> None:
        """Haiku Linear [in, out] -> [out, in]."""
        assert arr.ndim == 2, f"{dst_name}: expected 2D, got {arr.shape}"
        put(dst_name, arr.T, allow_bf16=allow_bf16)

    def put_ln(src_pfx: str, dst_pfx: str, has_offset: bool = True) -> None:
        put(f"{dst_pfx}.weight", take(f"{src_pfx}/scale"), allow_bf16=False)
        if has_offset:
            put(f"{dst_pfx}.bias", take(f"{src_pfx}/offset"), allow_bf16=False)

    # ---- Helper for stacked Pairformer / MSA / Template layers ----

    def export_trimul_stack(src_pfx: str, dst_fmt: str, n_layers: int, outgoing: bool) -> None:
        ln_in_s = take(f"{src_pfx}/left_norm_input/scale")
        ln_in_o = take(f"{src_pfx}/left_norm_input/offset")
        ln_c_s = take(f"{src_pfx}/center_norm/scale")
        ln_c_o = take(f"{src_pfx}/center_norm/offset")
        proj = take(f"{src_pfx}/projection/weights")       # [L, C, 2C] interleaved (C, 2)
        gate = take(f"{src_pfx}/gate/weights")             # [L, C, 2C] interleaved (C, 2)
        out_p = take(f"{src_pfx}/output_projection/weights")  # [L, C, C]
        out_g = take(f"{src_pfx}/gating_linear/weights")      # [L, C, C]

        C = proj.shape[1]
        for i in range(n_layers):
            dp = dst_fmt.format(i)
            put(f"{dp}.ln_in.weight", ln_in_s[i], False)
            put(f"{dp}.ln_in.bias", ln_in_o[i], False)
            put(f"{dp}.ln_out.weight", ln_c_s[i], False)
            put(f"{dp}.ln_out.bias", ln_c_o[i], False)
            # De-interleave [C_in, 2*C] -> (C_in, C, 2)
            # AF3 outgoing: ikc,jkc->ijc -> a=[...,0], b=[...,1] -> pack [a, b]
            # AF3 incoming: kjc,kic->ijc -> a=[...,0] is kjc, b=[...,1] is kic ->
            # zfold tri_mul_packed(incoming) computes kic,kjc->ijc -> pack [b, a]!
            p_ab = proj[i].reshape(C, C, 2)
            g_ab = gate[i].reshape(C, C, 2)
            if outgoing:
                p_packed = np.concatenate([p_ab[:, :, 0].T, p_ab[:, :, 1].T], axis=0)  # [2C, C]
                g_packed = np.concatenate([g_ab[:, :, 0].T, g_ab[:, :, 1].T], axis=0)
            else:
                p_packed = np.concatenate([p_ab[:, :, 1].T, p_ab[:, :, 0].T], axis=0)  # [2C, C]
                g_packed = np.concatenate([g_ab[:, :, 1].T, g_ab[:, :, 0].T], axis=0)
            put(f"{dp}.ab_p.weight", p_packed)
            put(f"{dp}.ab_g.weight", g_packed)
            put_lin_t(f"{dp}.out_p.weight", out_p[i])
            put_lin_t(f"{dp}.out_g.weight", out_g[i])

    def export_triattn_stack(src_pfx: str, dst_fmt: str, n_layers: int) -> None:
        ln_s = take(f"{src_pfx}/act_norm/scale")
        ln_o = take(f"{src_pfx}/act_norm/offset")
        # CRITICAL: In AF3 GridSelfAttention, q_projection, k_projection, gating_query
        # have transpose_weights=True, so they are ALREADY [out, in]!
        # Shapes: q/k: (L, H, D, C_in), gate: (L, H*D, C_in)
        # v_projection has transpose_weights=False: (L, C_in, H, D) -> needs transpose!
        q_w = take(f"{src_pfx}/q_projection/weights")
        k_w = take(f"{src_pfx}/k_projection/weights")
        v_w = take(f"{src_pfx}/v_projection/weights")
        g_w = take(f"{src_pfx}/gating_query/weights")
        b_w = take(f"{src_pfx}/pair_bias_projection/weights")  # (L, C_in, H)
        o_w = take(f"{src_pfx}/output_projection/weights")     # (L, H*D, C_out)

        L_, H, D, C_in = q_w.shape
        assert L_ == n_layers
        for i in range(n_layers):
            dp = dst_fmt.format(i)
            put(f"{dp}.ln.weight", ln_s[i], False)
            put(f"{dp}.ln.bias", ln_o[i], False)
            put(f"{dp}.q.weight", q_w[i].reshape(H * D, C_in))
            put(f"{dp}.k.weight", k_w[i].reshape(H * D, C_in))
            put(f"{dp}.v.weight", v_w[i].reshape(C_in, H * D).T)
            put(f"{dp}.g.weight", g_w[i])  # ALREADY [H*D, C_in]!
            put_lin_t(f"{dp}.b.weight", b_w[i])
            put_lin_t(f"{dp}.o.weight", o_w[i])

    def export_transition_stack(src_pfx: str, dst_fmt: str, n_layers: int) -> None:
        ln_s = take(f"{src_pfx}/input_layer_norm/scale")
        ln_o = take(f"{src_pfx}/input_layer_norm/offset")
        t1 = take(f"{src_pfx}/transition1/weights")  # (L, C, 2*H) -> split [0..H], [H..2*H]
        t2 = take(f"{src_pfx}/transition2/weights")  # (L, H, C)
        for i in range(n_layers):
            dp = dst_fmt.format(i)
            put(f"{dp}.ln.weight", ln_s[i], False)
            put(f"{dp}.ln.bias", ln_o[i], False)
            put_lin_t(f"{dp}.w12.weight", t1[i])  # [2*H, C]: first H = swish gate a, second H = value b
            put_lin_t(f"{dp}.w3.weight", t2[i])

    def export_pairformer_stack(src_pfx: str, dst_pfx: str, n_layers: int, with_single: bool) -> None:
        export_trimul_stack(f"{src_pfx}/triangle_multiplication_outgoing", f"{dst_pfx}.{{}}.tri_mul_out", n_layers, True)
        export_trimul_stack(f"{src_pfx}/triangle_multiplication_incoming", f"{dst_pfx}.{{}}.tri_mul_in", n_layers, False)
        export_triattn_stack(f"{src_pfx}/pair_attention1", f"{dst_pfx}.{{}}.tri_att_start", n_layers)
        export_triattn_stack(f"{src_pfx}/pair_attention2", f"{dst_pfx}.{{}}.tri_att_end", n_layers)
        export_transition_stack(f"{src_pfx}/pair_transition", f"{dst_pfx}.{{}}.pair_trans", n_layers)

        if with_single:
            z_ln_s = take(f"{src_pfx}/single_pair_logits_norm/scale")
            z_ln_o = take(f"{src_pfx}/single_pair_logits_norm/offset")
            z_proj = take(f"{src_pfx}/single_pair_logits_projection/weights")  # (L, 128, 16)
            s_ln_s = take(f"{src_pfx}/single_attention_layer_norm/scale")
            s_ln_o = take(f"{src_pfx}/single_attention_layer_norm/offset")
            q_w = take(f"{src_pfx}/single_attention_q_projection/weights")     # (L, 384, 16, 24)
            q_b = take(f"{src_pfx}/single_attention_q_projection/bias")        # (L, 16, 24)
            k_w = take(f"{src_pfx}/single_attention_k_projection/weights")     # (L, 384, 16, 24)
            v_w = take(f"{src_pfx}/single_attention_v_projection/weights")     # (L, 384, 16, 24)
            g_w = take(f"{src_pfx}/single_attention_gating_query/weights")     # (L, 384, 384)
            o_w = take(f"{src_pfx}/single_attention_transition2/weights")      # (L, 384, 384)
            for i in range(n_layers):
                dp = f"{dst_pfx}.{i}.single_att"
                put(f"{dp}.ln_z.weight", z_ln_s[i], False)
                put(f"{dp}.ln_z.bias", z_ln_o[i], False)
                put_lin_t(f"{dp}.proj_z.weight", z_proj[i])
                put(f"{dp}.ln_s.weight", s_ln_s[i], False)
                put(f"{dp}.ln_s.bias", s_ln_o[i], False)
                put(f"{dp}.q.weight", q_w[i].reshape(384, 384).T)
                put(f"{dp}.q.bias", q_b[i].reshape(384), False)
                put(f"{dp}.k.weight", k_w[i].reshape(384, 384).T)
                put(f"{dp}.v.weight", v_w[i].reshape(384, 384).T)
                put_lin_t(f"{dp}.g.weight", g_w[i])
                put_lin_t(f"{dp}.o.weight", o_w[i])
            export_transition_stack(f"{src_pfx}/single_transition", f"{dst_pfx}.{{}}.single_trans", n_layers)

    def export_atom_cross_transformer(src_pfx: str, inner_name: str, dst_pfx: str, n_layers: int = 3) -> None:
        put(f"{dst_pfx}.pair_ln.weight", take(f"{src_pfx}/pair_input_layer_norm/scale"), False)
        # (16, 3, 4) -> per layer [4, 16]
        pl = take(f"{src_pfx}/pair_logits_projection/weights")  # (16, 3, 4)
        for i in range(n_layers):
            put(f"{dst_pfx}.blocks.{i}.pair_b.weight", pl[:, i, :].T, False)

        base = f"{src_pfx}/__layer_stack_with_per_layer/{inner_name}"
        q_sc_ln = take(f"{base}qsingle_cond_layer_norm/scale")
        q_sc_sw = take(f"{base}qsingle_cond_scale/weights")
        q_sc_sb = take(f"{base}qsingle_cond_scale/bias")
        q_sc_bw = take(f"{base}qsingle_cond_bias/weights")
        k_sc_ln = take(f"{base}ksingle_cond_layer_norm/scale")
        k_sc_sw = take(f"{base}ksingle_cond_scale/weights")
        k_sc_sb = take(f"{base}ksingle_cond_scale/bias")
        k_sc_bw = take(f"{base}ksingle_cond_bias/weights")
        q_w = take(f"{base}q_projection/weights")  # (3, 128, 4, 32)
        q_b = take(f"{base}q_projection/bias")     # (3, 4, 32)
        k_w = take(f"{base}k_projection/weights")  # (3, 128, 4, 32)
        v_w = take(f"{base}v_projection/weights")  # (3, 128, 4, 32)
        g_w = take(f"{base}gating_query/weights")  # (3, 128, 128)
        o_w = take(f"{base}transition2/weights")   # (3, 128, 128)
        az_w = take(f"{base}adaptive_zero_cond/weights")
        az_b = take(f"{base}adaptive_zero_cond/bias")
        ff_sc_ln = take(f"{base}ffw_single_cond_layer_norm/scale")
        ff_sc_sw = take(f"{base}ffw_single_cond_scale/weights")
        ff_sc_sb = take(f"{base}ffw_single_cond_scale/bias")
        ff_sc_bw = take(f"{base}ffw_single_cond_bias/weights")
        ff_t1 = take(f"{base}ffw_transition1/weights")  # (3, 128, 512)
        ff_t2 = take(f"{base}ffw_transition2/weights")  # (3, 256, 128)
        ff_az_w = take(f"{base}ffw_adaptive_zero_cond/weights")
        ff_az_b = take(f"{base}ffw_adaptive_zero_cond/bias")

        for i in range(n_layers):
            dp = f"{dst_pfx}.blocks.{i}"
            # Q AdaLN
            put(f"{dp}.adaln_q.ln_s.weight", q_sc_ln[i], False)
            put_lin_t(f"{dp}.adaln_q.scale.weight", q_sc_sw[i])
            put(f"{dp}.adaln_q.scale.bias", q_sc_sb[i], False)
            put_lin_t(f"{dp}.adaln_q.bias.weight", q_sc_bw[i])
            # K AdaLN
            put(f"{dp}.adaln_k.ln_s.weight", k_sc_ln[i], False)
            put_lin_t(f"{dp}.adaln_k.scale.weight", k_sc_sw[i])
            put(f"{dp}.adaln_k.scale.bias", k_sc_sb[i], False)
            put_lin_t(f"{dp}.adaln_k.bias.weight", k_sc_bw[i])
            # Attention
            put(f"{dp}.att.q.weight", q_w[i].reshape(128, 128).T)
            put(f"{dp}.att.q.bias", q_b[i].reshape(128), False)
            put(f"{dp}.att.k.weight", k_w[i].reshape(128, 128).T)
            put(f"{dp}.att.v.weight", v_w[i].reshape(128, 128).T)
            put_lin_t(f"{dp}.att.g.weight", g_w[i])
            put_lin_t(f"{dp}.att.o.weight", o_w[i])
            put_lin_t(f"{dp}.att.az.weight", az_w[i])
            put(f"{dp}.att.az.bias", az_b[i], False)
            # FFW
            put(f"{dp}.ffw.adaln.ln_s.weight", ff_sc_ln[i], False)
            put_lin_t(f"{dp}.ffw.adaln.scale.weight", ff_sc_sw[i])
            put(f"{dp}.ffw.adaln.scale.bias", ff_sc_sb[i], False)
            put_lin_t(f"{dp}.ffw.adaln.bias.weight", ff_sc_bw[i])
            put_lin_t(f"{dp}.ffw.w12.weight", ff_t1[i])
            put_lin_t(f"{dp}.ffw.w3.weight", ff_t2[i])
            put_lin_t(f"{dp}.ffw.az.weight", ff_az_w[i])
            put(f"{dp}.ffw.az.bias", ff_az_b[i], False)

    # =========================================================================
    # 1. Evoformer Conditioning AtomCrossAttEncoder (has_coords=False)
    # =========================================================================
    ec = "diffuser/evoformer_conditioning"
    put_lin_t("cond_enc.ref_pos.weight", take(f"{ec}_embed_ref_pos/weights"), False)
    put_lin_t("cond_enc.ref_mask.weight", take(f"{ec}_embed_ref_mask/weights"), False)
    put_lin_t("cond_enc.ref_element.weight", take(f"{ec}_embed_ref_element/weights"))
    put_lin_t("cond_enc.ref_charge.weight", take(f"{ec}_embed_ref_charge/weights"), False)
    put_lin_t("cond_enc.ref_atom_name.weight", take(f"{ec}_embed_ref_atom_name/weights"))
    # NOTE: `_1` weights are the active ones used in `atom_cross_att_encoder`; mark unused ones as accounted for!
    for unused_stem in ("embed_pair_offsets", "embed_pair_distances", "single_to_pair_cond_row", "single_to_pair_cond_col"):
        used.add(f"{ec}_{unused_stem}/weights")
    put_lin_t("cond_enc.pair_offsets.weight", take(f"{ec}_embed_pair_offsets_1/weights"), False)
    put_lin_t("cond_enc.pair_distances.weight", take(f"{ec}_embed_pair_distances_1/weights"), False)
    put_lin_t("cond_enc.pair_valid.weight", take(f"{ec}_embed_pair_offsets_valid/weights"), False)
    put_lin_t("cond_enc.s2p_row.weight", take(f"{ec}_single_to_pair_cond_row_1/weights"), False)
    put_lin_t("cond_enc.s2p_col.weight", take(f"{ec}_single_to_pair_cond_col_1/weights"), False)
    put_lin_t("cond_enc.pair_mlp_1.weight", take(f"{ec}_pair_mlp_1/weights"), False)
    put_lin_t("cond_enc.pair_mlp_2.weight", take(f"{ec}_pair_mlp_2/weights"), False)
    put_lin_t("cond_enc.pair_mlp_3.weight", take(f"{ec}_pair_mlp_3/weights"), False)
    put_lin_t("cond_enc.proj_aggr.weight", take(f"{ec}_project_atom_features_for_aggr/weights"))
    export_atom_cross_transformer(
        f"{ec}_atom_transformer_encoder",
        "evoformer_conditioning_atom_transformer_encoder",
        "cond_enc.trans",
        n_layers=3,
    )

    # =========================================================================
    # 2. Evoformer Trunk (Input + Template + 4-block MSA + 48-block Pairformer)
    # =========================================================================
    ev = "diffuser/evoformer"
    put_lin_t("trunk.left_single.weight", take(f"{ev}/left_single/weights"))
    put_lin_t("trunk.right_single.weight", take(f"{ev}/right_single/weights"))
    put_lin_t("trunk.single_act.weight", take(f"{ev}/single_activations/weights"))
    put_ln(f"{ev}/prev_embedding_layer_norm", "trunk.prev_z_ln")
    put_lin_t("trunk.prev_z.weight", take(f"{ev}/prev_embedding/weights"))
    put_ln(f"{ev}/prev_single_embedding_layer_norm", "trunk.prev_s_ln")
    put_lin_t("trunk.prev_s.weight", take(f"{ev}/prev_single_embedding/weights"))
    put_lin_t("trunk.relpos.weight", take(f"{ev}/~_relative_encoding/position_activations/weights"))
    put_lin_t("trunk.bond.weight", take(f"{ev}/bond_embedding/weights"), False)
    put_lin_t("trunk.msa_act.weight", take(f"{ev}/msa_activations/weights"), False)
    put_lin_t("trunk.msa_target_feat.weight", take(f"{ev}/extra_msa_target_feat/weights"))

    # TemplateEmbedding (2 blocks, C=64)
    te = f"{ev}/template_embedding"
    ste = f"{te}/single_template_embedding"
    put_ln(f"{ste}/query_embedding_norm", "templ.query_ln")
    put_ln(f"{ste}/output_layer_norm", "templ.out_ln")
    put_lin_t("templ.out_lin.weight", take(f"{te}/output_linear/weights"))
    for k_idx in range(9):
        w = take(f"{ste}/template_pair_embedding_{k_idx}/weights")
        if w.ndim == 1:
            put(f"templ.emb_{k_idx}.weight", w[:, None], False)  # [64, 1]
        else:
            put_lin_t(f"templ.emb_{k_idx}.weight", w, False)
    export_pairformer_stack(
        f"{ste}/__layer_stack_no_per_layer/template_embedding_iteration",
        "templ.blocks",
        n_layers=2,
        with_single=False,
    )

    # MSA Stack (4 blocks)
    ms = f"{ev}/__layer_stack_no_per_layer/msa_stack"
    # OPM
    opm_ln_s = take(f"{ms}/outer_product_mean/layer_norm_input/scale")
    opm_ln_o = take(f"{ms}/outer_product_mean/layer_norm_input/offset")
    opm_l = take(f"{ms}/outer_product_mean/left_projection/weights")   # (4, 64, 32)
    opm_r = take(f"{ms}/outer_product_mean/right_projection/weights")  # (4, 64, 32)
    opm_ow = take(f"{ms}/outer_product_mean/output_w")                 # (4, 32, 32, 128)
    opm_ob = take(f"{ms}/outer_product_mean/output_b")                 # (4, 128)
    # MSAAttention (pair-weighted averaging)
    ma_an_s = take(f"{ms}/msa_attention1/act_norm/scale")
    ma_an_o = take(f"{ms}/msa_attention1/act_norm/offset")
    ma_pn_s = take(f"{ms}/msa_attention1/pair_norm/scale")
    ma_pn_o = take(f"{ms}/msa_attention1/pair_norm/offset")
    ma_pl = take(f"{ms}/msa_attention1/pair_logits/weights")           # (4, 128, 8)
    ma_v = take(f"{ms}/msa_attention1/v_projection/weights")           # (4, 64, 8, 8)
    ma_g = take(f"{ms}/msa_attention1/gating_query/weights")           # (4, 64, 64)
    ma_o = take(f"{ms}/msa_attention1/output_projection/weights")      # (4, 64, 64)
    for i in range(4):
        dp = f"msa.{i}"
        put(f"{dp}.opm.ln.weight", opm_ln_s[i], False)
        put(f"{dp}.opm.ln.bias", opm_ln_o[i], False)
        put_lin_t(f"{dp}.opm.left.weight", opm_l[i], False)
        put_lin_t(f"{dp}.opm.right.weight", opm_r[i], False)
        put(f"{dp}.opm.out.weight", opm_ow[i].reshape(1024, 128).T)
        put(f"{dp}.opm.out.bias", opm_ob[i], False)
        put(f"{dp}.att.ln_m.weight", ma_an_s[i], False)
        put(f"{dp}.att.ln_m.bias", ma_an_o[i], False)
        put(f"{dp}.att.ln_z.weight", ma_pn_s[i], False)
        put(f"{dp}.att.ln_z.bias", ma_pn_o[i], False)
        put_lin_t(f"{dp}.att.pair_b.weight", ma_pl[i], False)
        put(f"{dp}.att.v.weight", ma_v[i].reshape(64, 64).T, False)
        put_lin_t(f"{dp}.att.g.weight", ma_g[i], False)
        put_lin_t(f"{dp}.att.o.weight", ma_o[i], False)
    export_transition_stack(f"{ms}/msa_transition", "msa.{}.msa_trans", 4)
    export_pairformer_stack(ms, "msa", n_layers=4, with_single=False)

    # Trunk Pairformer (48 blocks, with_single=True)
    export_pairformer_stack(
        f"{ev}/__layer_stack_no_per_layer_1/trunk_pairformer",
        "pairformer",
        n_layers=48,
        with_single=True,
    )

    # =========================================================================
    # 3. DiffusionHead
    # =========================================================================
    dh = "diffuser/~/diffusion_head"
    put_ln(f"{dh}/pair_cond_initial_norm", "diff.pair_cond_ln", has_offset=False)
    put_lin_t("diff.pair_cond_proj.weight", take(f"{dh}/pair_cond_initial_projection/weights"))
    for i in range(2):
        put_ln(f"{dh}/pair_transition_{i}ffw_layer_norm", f"diff.pair_trans.{i}.ln")
        put_lin_t(f"diff.pair_trans.{i}.w12.weight", take(f"{dh}/pair_transition_{i}ffw_transition1/weights"))
        put_lin_t(f"diff.pair_trans.{i}.w3.weight", take(f"{dh}/pair_transition_{i}ffw_transition2/weights"))

    put_ln(f"{dh}/single_cond_initial_norm", "diff.single_cond_ln", has_offset=False)
    put_lin_t("diff.single_cond_proj.weight", take(f"{dh}/single_cond_initial_projection/weights"))
    put_ln(f"{dh}/noise_embedding_initial_norm", "diff.noise_ln", has_offset=False)
    put_lin_t("diff.noise_proj.weight", take(f"{dh}/noise_embedding_initial_projection/weights"))
    for i in range(2):
        put_ln(f"{dh}/single_transition_{i}ffw_layer_norm", f"diff.single_trans.{i}.ln")
        put_lin_t(f"diff.single_trans.{i}.w12.weight", take(f"{dh}/single_transition_{i}ffw_transition1/weights"))
        put_lin_t(f"diff.single_trans.{i}.w3.weight", take(f"{dh}/single_transition_{i}ffw_transition2/weights"))

    put_ln(f"{dh}/single_cond_embedding_norm", "diff.s_emb_ln", has_offset=False)
    put_lin_t("diff.s_emb_proj.weight", take(f"{dh}/single_cond_embedding_projection/weights"))
    put_ln(f"{dh}/output_norm", "diff.out_ln", has_offset=False)

    # Diffusion Atom Encoder + Decoder
    de = f"{dh}/diffusion"
    put_lin_t("diff.enc.ref_pos.weight", take(f"{de}_embed_ref_pos/weights"), False)
    put_lin_t("diff.enc.ref_mask.weight", take(f"{de}_embed_ref_mask/weights"), False)
    put_lin_t("diff.enc.ref_element.weight", take(f"{de}_embed_ref_element/weights"))
    put_lin_t("diff.enc.ref_charge.weight", take(f"{de}_embed_ref_charge/weights"), False)
    put_lin_t("diff.enc.ref_atom_name.weight", take(f"{de}_embed_ref_atom_name/weights"))
    for unused_stem in ("embed_pair_offsets", "embed_pair_distances", "single_to_pair_cond_row", "single_to_pair_cond_col"):
        used.add(f"{de}_{unused_stem}/weights")
    put_lin_t("diff.enc.pair_offsets.weight", take(f"{de}_embed_pair_offsets_1/weights"), False)
    put_lin_t("diff.enc.pair_distances.weight", take(f"{de}_embed_pair_distances_1/weights"), False)
    put_lin_t("diff.enc.pair_valid.weight", take(f"{de}_embed_pair_offsets_valid/weights"), False)
    put_lin_t("diff.enc.s2p_row.weight", take(f"{de}_single_to_pair_cond_row_1/weights"), False)
    put_lin_t("diff.enc.s2p_col.weight", take(f"{de}_single_to_pair_cond_col_1/weights"), False)
    put_ln(f"{de}_lnorm_trunk_single_cond", "diff.enc.trunk_s_ln", has_offset=False)
    put_lin_t("diff.enc.trunk_s_proj.weight", take(f"{de}_embed_trunk_single_cond/weights"))
    put_ln(f"{de}_lnorm_trunk_pair_cond", "diff.enc.trunk_z_ln", has_offset=False)
    put_lin_t("diff.enc.trunk_z_proj.weight", take(f"{de}_embed_trunk_pair_cond/weights"), False)
    put_lin_t("diff.enc.pos_to_feat.weight", take(f"{de}_atom_positions_to_features/weights"), False)
    put_lin_t("diff.enc.pair_mlp_1.weight", take(f"{de}_pair_mlp_1/weights"), False)
    put_lin_t("diff.enc.pair_mlp_2.weight", take(f"{de}_pair_mlp_2/weights"), False)
    put_lin_t("diff.enc.pair_mlp_3.weight", take(f"{de}_pair_mlp_3/weights"), False)
    put_lin_t("diff.enc.proj_aggr.weight", take(f"{de}_project_atom_features_for_aggr/weights"))
    export_atom_cross_transformer(
        f"{de}_atom_transformer_encoder",
        "diffusion_atom_transformer_encoder",
        "diff.enc.trans",
        n_layers=3,
    )

    put_lin_t("diff.dec.proj_bcast.weight", take(f"{de}_project_token_features_for_broadcast/weights"))
    export_atom_cross_transformer(
        f"{de}_atom_transformer_decoder",
        "diffusion_atom_transformer_decoder",
        "diff.dec.trans",
        n_layers=3,
    )
    put_ln(f"{de}_atom_features_layer_norm", "diff.dec.out_ln", has_offset=False)
    put_lin_t("diff.dec.to_pos.weight", take(f"{de}_atom_features_to_position_update/weights"), False)

    # Diffusion Transformer (6 super-blocks x 4 = 24 flat blocks)
    dt = f"{dh}/transformer"
    put_ln(f"{dt}/pair_input_layer_norm", "diff.trans.pair_ln", has_offset=False)
    dt_pl = take(f"{dt}/__layer_stack_with_per_layer/pair_logits_projection/weights")  # (6, 128, 4, 16)
    dtb = f"{dt}/__layer_stack_with_per_layer/__layer_stack_with_per_layer/transformer"
    dt_sc_ln = take(f"{dtb}single_cond_layer_norm/scale").reshape(24, 384)
    dt_sc_sw = take(f"{dtb}single_cond_scale/weights").reshape(24, 384, 768)
    dt_sc_sb = take(f"{dtb}single_cond_scale/bias").reshape(24, 768)
    dt_sc_bw = take(f"{dtb}single_cond_bias/weights").reshape(24, 384, 768)
    dt_q_w = take(f"{dtb}q_projection/weights").reshape(24, 768, 768)
    dt_q_b = take(f"{dtb}q_projection/bias").reshape(24, 768)
    dt_k_w = take(f"{dtb}k_projection/weights").reshape(24, 768, 768)
    dt_v_w = take(f"{dtb}v_projection/weights").reshape(24, 768, 768)
    dt_g_w = take(f"{dtb}gating_query/weights").reshape(24, 768, 768)
    dt_o_w = take(f"{dtb}transition2/weights").reshape(24, 768, 768)
    dt_az_w = take(f"{dtb}adaptive_zero_cond/weights").reshape(24, 384, 768)
    dt_az_b = take(f"{dtb}adaptive_zero_cond/bias").reshape(24, 768)
    dt_ff_ln = take(f"{dtb}ffw_single_cond_layer_norm/scale").reshape(24, 384)
    dt_ff_sw = take(f"{dtb}ffw_single_cond_scale/weights").reshape(24, 384, 768)
    dt_ff_sb = take(f"{dtb}ffw_single_cond_scale/bias").reshape(24, 768)
    dt_ff_bw = take(f"{dtb}ffw_single_cond_bias/weights").reshape(24, 384, 768)
    dt_ff_t1 = take(f"{dtb}ffw_transition1/weights").reshape(24, 768, 3072)
    dt_ff_t2 = take(f"{dtb}ffw_transition2/weights").reshape(24, 1536, 768)
    dt_ff_az_w = take(f"{dtb}ffw_adaptive_zero_cond/weights").reshape(24, 384, 768)
    dt_ff_az_b = take(f"{dtb}ffw_adaptive_zero_cond/bias").reshape(24, 768)

    for i in range(24):
        sb, lb = divmod(i, 4)
        dp = f"diff.trans.{i}"
        put(f"{dp}.pair_b.weight", dt_pl[sb, :, lb, :].T, False)  # [16, 128]
        put(f"{dp}.adaln.ln_s.weight", dt_sc_ln[i], False)
        put_lin_t(f"{dp}.adaln.scale.weight", dt_sc_sw[i])
        put(f"{dp}.adaln.scale.bias", dt_sc_sb[i], False)
        put_lin_t(f"{dp}.adaln.bias.weight", dt_sc_bw[i])
        put_lin_t(f"{dp}.att.q.weight", dt_q_w[i])
        put(f"{dp}.att.q.bias", dt_q_b[i], False)
        put_lin_t(f"{dp}.att.k.weight", dt_k_w[i])
        put_lin_t(f"{dp}.att.v.weight", dt_v_w[i])
        put_lin_t(f"{dp}.att.g.weight", dt_g_w[i])
        put_lin_t(f"{dp}.att.o.weight", dt_o_w[i])
        put_lin_t(f"{dp}.att.az.weight", dt_az_w[i])
        put(f"{dp}.att.az.bias", dt_az_b[i], False)
        put(f"{dp}.ffw.adaln.ln_s.weight", dt_ff_ln[i], False)
        put_lin_t(f"{dp}.ffw.adaln.scale.weight", dt_ff_sw[i])
        put(f"{dp}.ffw.adaln.scale.bias", dt_ff_sb[i], False)
        put_lin_t(f"{dp}.ffw.adaln.bias.weight", dt_ff_bw[i])
        put_lin_t(f"{dp}.ffw.w12.weight", dt_ff_t1[i])
        put_lin_t(f"{dp}.ffw.w3.weight", dt_ff_t2[i])
        put_lin_t(f"{dp}.ffw.az.weight", dt_ff_az_w[i])
        put(f"{dp}.ffw.az.bias", dt_ff_az_b[i], False)

    # =========================================================================
    # 4. ConfidenceHead + DistogramHead
    # =========================================================================
    ch = "diffuser/confidence_head"
    put_lin_t("conf.left_tf.weight", take(f"{ch}/~_embed_features/left_target_feat_project/weights"))
    put_lin_t("conf.right_tf.weight", take(f"{ch}/~_embed_features/right_target_feat_project/weights"))
    put_lin_t("conf.dgram_proj.weight", take(f"{ch}/~_embed_features/distogram_feat_project/weights"), False)
    export_pairformer_stack(
        f"{ch}/__layer_stack_no_per_layer/confidence_pairformer",
        "conf.blocks",
        n_layers=4,
        with_single=True,
    )
    put_ln(f"{ch}/logits_ln", "conf.pde_ln")
    put_lin_t("conf.pde.weight", take(f"{ch}/left_half_distance_logits/weights"), False)
    put_ln(f"{ch}/pae_logits_ln", "conf.pae_ln")
    put_lin_t("conf.pae.weight", take(f"{ch}/pae_logits/weights"), False)
    put_ln(f"{ch}/plddt_logits_ln", "conf.plddt_ln")
    put("conf.plddt.weight", take(f"{ch}/plddt_logits/weights").reshape(384, 24 * 50).T, False)
    put_ln(f"{ch}/experimentally_resolved_ln", "conf.exp_res_ln")
    put("conf.exp_res.weight", take(f"{ch}/experimentally_resolved_logits/weights").reshape(384, 24 * 2).T, False)
    put_lin_t("distogram.half_logits.weight", take("diffuser/distogram_head/half_logits/weights"), False)

    # Verify 100% coverage!
    unaccounted = sorted(set(raw.keys()) - used)
    if unaccounted:
        raise RuntimeError(f"Unaccounted AF3 records ({len(unaccounted)}): {unaccounted[:10]}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    save_torch_file(out, str(dst))
    total_params = sum(t.numel() for t in out.values())
    print(f"Verified 100% ({len(used)}/{len(raw)}) AF3 records -> {len(out)} safetensors tensors "
          f"({total_params / 1e6:.2f}M params) -> {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export AF3 af3.bin.zst to zfold safetensors")
    parser.add_argument(
        "--src",
        type=Path,
        default=Path.home() / ".cache/zfold/af3/af3.bin.zst",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path.home() / ".cache/zfold/af3/model.safetensors",
    )
    parser.add_argument("--f32", action="store_true", help="Store all weights as FP32 instead of BF16+FP32")
    args = parser.parse_args()
    export_af3(args.src, args.dst, store_bf16=not args.f32)


if __name__ == "__main__":
    main()
