#!/usr/bin/env python3
"""Independent PyTorch CPU FP32 oracle verifier for BioEmu2 (`bioemu2-preview`).

Loads `~/.cache/zfold/bioemu2/model.safetensors`, executes the exact BioEmu2
forward pass in PyTorch FP32 on CPU, invokes `zfold --model bioemu2 --bioemu2-oracle`,
and checks stage-by-stage `rel_L2`, `rmse`, and `max_abs` across:
  s_inputs, s_init, z_init, s_trunk, z_trunk, pdistogram, ctx_q0, ctx_sc0, ctx_a0, step0_denoised.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

AA1_TO_TOK = {
    "A": 2, "R": 3, "N": 4, "D": 5, "C": 6, "Q": 7, "E": 8, "G": 9, "H": 10, "I": 11,
    "L": 12, "K": 13, "M": 14, "F": 15, "P": 16, "S": 17, "T": 18, "W": 19, "Y": 20, "V": 21,
}


def ln(x: torch.Tensor, w: torch.Tensor | None = None, b: torch.Tensor | None = None, eps: float = 1e-5) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],), weight=w, bias=b, eps=eps)


def linear(x: torch.Tensor, sd: dict[str, torch.Tensor], p: str, bias: bool = False) -> torch.Tensor:
    return F.linear(x, sd[f"{p}.weight"], sd[f"{p}.bias"] if bias else None)


def swiglu(x: torch.Tensor, sd: dict[str, torch.Tensor], p: str, norm: bool = True, residual: bool = True) -> torch.Tensor:
    h = ln(x, sd[f"{p}.norm.weight"], sd[f"{p}.norm.bias"]) if norm else x
    y = linear(F.silu(linear(h, sd, f"{p}.fc1")) * linear(h, sd, f"{p}.fc2"), sd, f"{p}.fc3")
    return (x + y) if residual else y


def trimul(z: torch.Tensor, sd: dict[str, torch.Tensor], p: str, outgoing: bool) -> torch.Tensor:
    C = z.shape[-1]
    xn = ln(z, sd[f"{p}.norm_in.weight"], sd[f"{p}.norm_in.bias"])
    ab = linear(xn, sd, f"{p}.p_in") * torch.sigmoid(linear(xn, sd, f"{p}.g_in"))
    a, b = ab[..., :C], ab[..., C:]
    if outgoing:
        mid = torch.einsum("ikc,jkc->ijc", a, b)
    else:
        mid = torch.einsum("kic,kjc->ijc", a, b)
    mid = ln(mid, sd[f"{p}.norm_out.weight"], sd[f"{p}.norm_out.bias"])
    out = linear(mid, sd, f"{p}.p_out") * torch.sigmoid(linear(xn, sd, f"{p}.g_out"))
    return z + out


def atom_features(sd: dict[str, torch.Tensor], p: str, ref_pos: torch.Tensor, charge: torch.Tensor, elem: torch.Tensor, chars: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
    cont = torch.cat([ref_pos, charge.unsqueeze(-1)], dim=-1)
    c = F.linear(cont, sd[f"{p}.proj_atom_continuous.weight"])
    c = c + sd[f"{p}.embed_element.weight"][elem]
    for q in range(4):
        c = c + sd[f"{p}.embed_atom_name_chars.{q}.weight"][chars[:, q]]
    return c * pad.unsqueeze(-1)


def atom_pair_geom(sd: dict[str, torch.Tensor], p: str, ref_pos: torch.Tensor, uid: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
    N = ref_pos.shape[0]
    W, H = 32, 128
    pr = torch.zeros((N, H, 16), dtype=torch.float32)
    w_pos = sd[f"{p}.embed_atompair_ref_pos.weight"]  # [16, 3]
    w_dist = sd[f"{p}.embed_atompair_ref_dist.weight"].squeeze(-1)  # [16]
    w_mask = sd[f"{p}.embed_atompair_mask.weight"].squeeze(-1)  # [16]
    for q in range(N):
        if pad[q] < 0.5:
            continue
        k0 = (q // W) * W - 48
        for t in range(H):
            k = k0 + t
            if 0 <= k < N and pad[k] > 0.5 and uid[k] == uid[q]:
                d = ref_pos[k] - ref_pos[q]
                inv = 1.0 / (1.0 + (d * d).sum())
                pr[q, t] = F.linear(d, w_pos) + w_dist * inv + w_mask
    return pr


def atom_pair_tail(sd: dict[str, torch.Tensor], p: str, pr: torch.Tensor, c: torch.Tensor, pad: torch.Tensor, z_p: torch.Tensor | None = None, atom_tok: torch.Tensor | None = None) -> torch.Tensor:
    N = c.shape[0]
    W, H = 32, 128
    cr = F.relu(c)
    cq = linear(cr, sd, f"{p}.c_to_p_trans_q.1")
    ck = linear(cr, sd, f"{p}.c_to_p_trans_k.1")
    pr = pr.clone()
    for q in range(N):
        k0 = (q // W) * W - 48
        for t in range(H):
            k = k0 + t
            pr[q, t] += cq[q]
            if 0 <= k < N:
                pr[q, t] += ck[k]
                if z_p is not None and pad[q] > 0.5 and pad[k] > 0.5:
                    pr[q, t] += z_p[atom_tok[q], atom_tok[k]]
    h = linear(F.relu(pr), sd, f"{p}.p_mlp.1")
    h = linear(F.relu(h), sd, f"{p}.p_mlp.3")
    h = linear(F.relu(h), sd, f"{p}.p_mlp.5")
    return pr + h


def window_attn_layer(x: torch.Tensor, c_cond: torch.Tensor, map_idx: torch.Tensor | None, bias: torch.Tensor, pad: torch.Tensor, sd: dict[str, torch.Tensor], p: str, attn_sub: str, heads: int) -> torch.Tensor:
    N, D = x.shape
    HD = D // heads
    cm = linear(F.silu(ln(c_cond, sd[f"{p}.cond.0.weight"], sd[f"{p}.cond.0.bias"])), sd, f"{p}.cond.2", bias=True)
    if map_idx is not None:
        cm = cm[map_idx]
    al_a, be_a, ga_a, al_m, be_m, ga_m = cm.chunk(6, dim=-1)

    h = ln(x) * (1.0 + al_a) + be_a
    ap = f"{p}.{attn_sub}"
    qkv = linear(h, sd, f"{ap}.proj_qkv")
    q, k, v = qkv.chunk(3, dim=-1)
    q = (q + sd[f"{ap}.proj_q_bias"]).view(N, heads, HD)
    k = k.view(N, heads, HD)
    v = v.view(N, heads, HD)
    g = linear(h, sd, f"{ap}.proj_g")

    out = torch.zeros((N, heads, HD), dtype=torch.float32)
    scale = 1.0 / math.sqrt(HD)
    for qi in range(N):
        k0 = (qi // 32) * 32 - 48
        ks = []
        valid_t = []
        for t in range(128):
            ki = k0 + t
            if 0 <= ki < N and pad[ki] > 0.5:
                ks.append(ki)
                valid_t.append(t)
        ks_t = torch.tensor(ks, dtype=torch.long)
        vt_t = torch.tensor(valid_t, dtype=torch.long)
        scores = torch.einsum("hd,khd->hk", q[qi], k[ks_t]) * scale + bias[qi, vt_t].transpose(0, 1)
        probs = F.softmax(scores, dim=-1)
        out[qi] = torch.einsum("hk,khd->hd", probs, v[ks_t])
    o = out.reshape(N, D) * torch.sigmoid(g)
    x = x + ga_a * linear(o, sd, f"{ap}.proj_o")

    hm = ln(x) * (1.0 + al_m) + be_m
    x = x + ga_m * swiglu(hm, sd, f"{p}.transition", norm=False, residual=False)
    return x


def token_attn_layer(x: torch.Tensor, c_cond: torch.Tensor, bias: torch.Tensor, sd: dict[str, torch.Tensor], p: str, heads: int) -> torch.Tensor:
    T, D = x.shape
    HD = D // heads
    cm = linear(F.silu(ln(c_cond, sd[f"{p}.cond.0.weight"], sd[f"{p}.cond.0.bias"])), sd, f"{p}.cond.2", bias=True)
    al_a, be_a, ga_a, al_m, be_m, ga_m = cm.chunk(6, dim=-1)

    h = ln(x) * (1.0 + al_a) + be_a
    ap = f"{p}.attention.pair_bias_attn"
    qkv = linear(h, sd, f"{ap}.proj_qkv")
    q, k, v = qkv.chunk(3, dim=-1)
    q = (q + sd[f"{ap}.proj_q_bias"]).view(T, heads, HD)
    k = k.view(T, heads, HD)
    v = v.view(T, heads, HD)
    g = linear(h, sd, f"{ap}.proj_g")

    scores = torch.einsum("ihd,jhd->hij", q, k) / math.sqrt(HD) + bias.permute(2, 0, 1)
    probs = F.softmax(scores, dim=-1)
    o = torch.einsum("hij,jhd->ihd", probs, v).reshape(T, D) * torch.sigmoid(g)
    x = x + ga_a * linear(o, sd, f"{ap}.proj_o")

    hm = ln(x) * (1.0 + al_m) + be_m
    x = x + ga_m * swiglu(hm, sd, f"{p}.transition", norm=False, residual=False)
    return x


def rel_pos(sd: dict[str, torch.Tensor], p: str, T: int) -> torch.Tensor:
    idx = torch.arange(T, dtype=torch.long)
    d_res = torch.clamp(idx[:, None] - idx[None, :] + 32, 0, 64)
    d_tok = torch.where(idx[:, None] == idx[None, :], torch.tensor(32), torch.tensor(65))
    d_chain = torch.full((T, T), 2, dtype=torch.long)
    out = (
        sd[f"{p}.embed_rel_pos.weight"][d_res]
        + sd[f"{p}.embed_rel_token.weight"][d_tok]
        + sd[f"{p}.embed_same_entity.weight"].squeeze(-1)[None, None, :]
        + sd[f"{p}.embed_rel_chain.weight"][d_chain]
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", default="NLYIQWLKDGGPSSGRPPPS")
    parser.add_argument("--mode", default="equilibrium", choices=["equilibrium", "structure"])
    parser.add_argument("--recycles", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/bioemu2_oracle_1l2y"))
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    ref_aa = json.loads(Path("/Users/n283t/ghq/github.com/sokrypton/colabfold-metal/af3/reference-conformers.json").read_text())

    seq = args.seq
    T = len(seq)
    res_types, ref_pos_l, charge_l, elem_l, chars_l, uid_l, atom_tok_l, center_l = [], [], [], [], [], [], [], []
    a_idx = 0
    for ti, ch in enumerate(seq):
        res_types.append(AA1_TO_TOK[ch])
        atoms = ref_aa[ch]["internal"]
        pts = np.array([a["pos"] for a in atoms], dtype=np.float32)
        pts -= pts.mean(axis=0, keepdims=True)
        center_l.append(a_idx + 1)  # CA
        for li, a in enumerate(atoms):
            ref_pos_l.append(pts[li])
            charge_l.append(float(a["charge"]))
            elem_l.append(int(a["element"]))
            nm = a["name"].strip()
            c4 = [ord(c) - 32 for c in nm] + [0] * (4 - len(nm))
            chars_l.append(c4)
            uid_l.append(ti)
            atom_tok_l.append(ti)
            a_idx += 1

    N_real = a_idx
    N_pad = ((N_real + 31) // 32) * 32
    ref_pos = torch.zeros((N_pad, 3), dtype=torch.float32)
    ref_pos[:N_real] = torch.from_numpy(np.stack(ref_pos_l))
    charge = torch.zeros((N_pad,), dtype=torch.float32)
    charge[:N_real] = torch.tensor(charge_l)
    elem = torch.zeros((N_pad,), dtype=torch.long)
    elem[:N_real] = torch.tensor(elem_l)
    chars = torch.zeros((N_pad, 4), dtype=torch.long)
    chars[:N_real] = torch.tensor(chars_l)
    uid = torch.zeros((N_pad,), dtype=torch.long)
    uid[:N_real] = torch.tensor(uid_l)
    pad = torch.zeros((N_pad,), dtype=torch.float32)
    pad[:N_real] = 1.0
    atom_tok = torch.zeros((N_pad,), dtype=torch.long)
    atom_tok[:N_real] = torch.tensor(atom_tok_l)
    atom_tok_or_pad = torch.full((N_pad,), T, dtype=torch.long)
    atom_tok_or_pad[:N_real] = torch.tensor(atom_tok_l)
    center_idx = torch.tensor(center_l, dtype=torch.long)

    t0 = time.time()
    sd = load_file(str(Path.home() / ".cache/zfold/bioemu2/model.safetensors"))
    print(f"Loaded BioEmu2 safetensors ({len(sd)} tensors) in {time.time() - t0:.2f}s")

    # 1. InputEmbedder
    ie = "input_embedder.atom_attention_encoder"
    c_in = atom_features(sd, ie, ref_pos, charge, elem, chars, pad)
    p_in = atom_pair_geom(sd, ie, ref_pos, uid, pad)
    p_in = atom_pair_tail(sd, ie, p_in, c_in, pad)
    q_in = c_in.clone()
    for l in range(3):
        lp = f"{ie}.atom_encoder_layers.{l}.transformer_layer"
        ap = f"{lp}.attention.attention_layer.pair_bias_attn"
        bias_l = linear(ln(p_in, sd[f"{ap}.norm_z.weight"]), sd, f"{ap}.proj_z")
        q_in = window_attn_layer(q_in, c_in, None, bias_l, pad, sd, lp, "attention.attention_layer.pair_bias_attn", 4)
    q2t = F.relu(linear(q_in, sd, f"{ie}.atom_to_token_trans.0"))
    s_pool = torch.zeros((T, 384), dtype=torch.float32)
    for ti in range(T):
        m = (atom_tok[:N_real] == ti)
        s_pool[ti] = q2t[:N_real][m].sum(dim=0) / (m.sum().float() + 1e-6)
    rt_oh = F.one_hot(torch.tensor(res_types, dtype=torch.long), num_classes=33).float()
    del_mean = torch.zeros((T, 1), dtype=torch.float32)
    pocket = torch.zeros((T, 4), dtype=torch.float32); pocket[:, 0] = 1.0
    s_inputs = torch.cat([s_pool, rt_oh, rt_oh, del_mean, pocket], dim=-1)  # [T, 455]

    # 2. Trunk Init & Recycling
    se = "sequence_embedder"
    meth_id = 4 if args.mode == "equilibrium" else 7
    s_init = linear(s_inputs, sd, f"{se}.s_init") + sd[f"{se}.method_conditioning.embedding.weight"][meth_id]
    z_init = (
        linear(s_inputs, sd, f"{se}.z_init_1")[:, None, :]
        + linear(s_inputs, sd, f"{se}.z_init_2")[None, :, :]
        + 2.0 * sd[f"{se}.method_conditioning.pair_embedding.weight"][meth_id]
        + sd[f"{se}.contact_conditioning.encoding_unspecified"]
        + rel_pos(sd, f"{se}.rel_pos", T)
    )

    msa_feat = torch.cat([rt_oh, torch.zeros((T, 2)), torch.ones((T, 1))], dim=-1).unsqueeze(0)  # [1, T, 36]
    s = torch.zeros_like(s_init)
    z = torch.zeros_like(z_init)
    for rec in range(args.recycles + 1):
        tr = time.time()
        s = s_init + linear(ln(s, sd[f"{se}.s_norm.weight"], sd[f"{se}.s_norm.bias"]), sd, f"{se}.s_recycle")
        z = z_init + linear(ln(z, sd[f"{se}.z_norm.weight"], sd[f"{se}.z_norm.bias"]), sd, f"{se}.z_recycle")
        m = linear(msa_feat, sd, f"{se}.msa_module.msa_proj") + linear(s_inputs, sd, f"{se}.msa_module.s_proj").unsqueeze(0)
        for l in range(4):
            mp = f"{se}.msa_module.layers.{l}"
            # PWA
            mn = ln(m, sd[f"{mp}.pair_weighted_averaging.norm_m.weight"], sd[f"{mp}.pair_weighted_averaging.norm_m.bias"])
            zn = ln(z, sd[f"{mp}.pair_weighted_averaging.norm_z.weight"], sd[f"{mp}.pair_weighted_averaging.norm_z.bias"])
            v = linear(mn, sd, f"{mp}.pair_weighted_averaging.proj_m").view(1, T, 8, 32)
            g = linear(mn, sd, f"{mp}.pair_weighted_averaging.proj_g").view(1, T, 8, 32)
            w = F.softmax(linear(zn, sd, f"{mp}.pair_weighted_averaging.proj_z"), dim=1)  # [T, T, 8]
            o = (torch.einsum("ijh,sjhd->sihd", w, v) * torch.sigmoid(g)).reshape(1, T, 256)
            m = m + linear(o, sd, f"{mp}.pair_weighted_averaging.proj_o")
            m = swiglu(m, sd, f"{mp}.msa_transition")
            # OPM
            mn = ln(m, sd[f"{mp}.outer_product_mean.norm.weight"], sd[f"{mp}.outer_product_mean.norm.bias"])
            ab = linear(mn, sd, f"{mp}.outer_product_mean.proj_ab")
            oa, ob = ab[..., :32], ab[..., 32:]
            opm = torch.einsum("sic,sjd->ijcd", oa, ob).reshape(T, T, 1024)
            z = z + linear(opm, sd, f"{mp}.outer_product_mean.proj_o", bias=True)
            z = trimul(z, sd, f"{mp}.tri_mul_out", True)
            z = trimul(z, sd, f"{mp}.tri_mul_in", False)
            z = swiglu(z, sd, f"{mp}.z_transition")
        for l in range(48):
            pp = f"{se}.pairmixer_module.layers.{l}"
            z = trimul(z, sd, f"{pp}.tri_mul_out", True)
            z = trimul(z, sd, f"{pp}.tri_mul_in", False)
            z = swiglu(z, sd, f"{pp}.transition_z")
        print(f"  PyTorch pass {rec + 1}/{args.recycles + 1} done in {time.time() - tr:.2f}s |s|={s.norm():.3f} |z|={z.norm():.3f}")

    pdist = linear(z + z.transpose(0, 1), sd, "distogram_module.distogram", bias=True)

    # 3. Static Context
    sm = "structure_module"
    z_cat = torch.cat([z, rel_pos(sd, "rel_pos", T)], dim=-1)
    z_cond = linear(ln(z_cat, sd[f"{sm}.pairwise_conditioner.dim_pairwise_init_proj.0.weight"], sd[f"{sm}.pairwise_conditioner.dim_pairwise_init_proj.0.bias"]), sd, f"{sm}.pairwise_conditioner.dim_pairwise_init_proj.1")
    for i in range(2):
        z_cond = swiglu(z_cond, sd, f"{sm}.pairwise_conditioner.transitions.{i}")

    af = f"{sm}.atom_feature_embedder"
    q0 = atom_features(sd, af, ref_pos, charge, elem, chars, pad)
    s2c = linear(ln(s, sd[f"{af}.s_to_c_trans.0.weight"], sd[f"{af}.s_to_c_trans.0.bias"]), sd, f"{af}.s_to_c_trans.1")
    c_sm = q0 + s2c[atom_tok] * pad.unsqueeze(-1)
    z2p = linear(ln(z, sd[f"{af}.z_to_p_trans.0.weight"], sd[f"{af}.z_to_p_trans.0.bias"]), sd, f"{af}.z_to_p_trans.1")
    p_sm = atom_pair_geom(sd, af, ref_pos, uid, pad)
    p_sm = atom_pair_tail(sd, af, p_sm, c_sm, pad, z2p, atom_tok)

    sc0 = linear(
        ln(torch.cat([s, s_inputs], dim=-1), sd[f"{sm}.single_conditioner.norm_single.weight"], sd[f"{sm}.single_conditioner.norm_single.bias"]),
        sd, f"{sm}.single_conditioner.single_embed", bias=True,
    )
    a0 = linear(ln(s, sd[f"{sm}.s_trunk_to_a.0.weight"], sd[f"{sm}.s_trunk_to_a.0.bias"]), sd, f"{sm}.s_trunk_to_a.1")

    # 4. Step-0 Denoiser
    sigma0 = 16.0 * 160.0 * 1.8
    g_rng = torch.Generator().manual_seed(42)
    r_noisy0 = torch.randn((N_pad, 3), generator=g_rng) * sigma0

    sd2, s2 = 16.0 * 16.0, sigma0 * sigma0
    c_in = 1.0 / math.sqrt(s2 + sd2)
    c_skip = sd2 / (s2 + sd2)
    c_out = sigma0 * 16.0 / math.sqrt(sd2 + s2)
    c_noise = 0.25 * math.log(sigma0 / 16.0)

    four = torch.cos(2.0 * math.pi * (c_noise * sd[f"{sm}.single_conditioner.fourier_embed.proj.weight"].squeeze(-1) + sd[f"{sm}.single_conditioner.fourier_embed.proj.bias"]))
    f768 = linear(ln(four, sd[f"{sm}.single_conditioner.norm_fourier.weight"], sd[f"{sm}.single_conditioner.norm_fourier.bias"]), sd, f"{sm}.single_conditioner.fourier_to_single")
    cnd_t = sc0 + f768.unsqueeze(0)
    for i in range(2):
        cnd_t = swiglu(cnd_t, sd, f"{sm}.single_conditioner.transitions.{i}")
    cnd = torch.cat([cnd_t, torch.zeros((1, 768))], dim=0)

    r_in = r_noisy0 * pad.unsqueeze(-1) * c_in
    q = q0 + linear(r_in, sd, f"{af}.r_to_q_trans")
    a = a0 + linear(r_in[center_idx], sd, f"{sm}.r_token_to_a")

    for l in range(16):
        lp = f"{sm}.layers.{l}"
        abp = f"{lp}.atom_block.transformer_layer.attention.attention_layer.pair_bias_attn"
        tbp = f"{lp}.token_block.attention.pair_bias_attn"
        wb = linear(ln(p_sm, sd[f"{abp}.norm_z.weight"]), sd, f"{abp}.proj_z")
        tb = linear(ln(z_cond, sd[f"{tbp}.norm_z.weight"]), sd, f"{tbp}.proj_z")
        q = window_attn_layer(q, cnd, atom_tok_or_pad, wb, pad, sd, f"{lp}.atom_block.transformer_layer", "attention.attention_layer.pair_bias_attn", 4)
        a = token_attn_layer(a, cnd_t, tb, sd, f"{lp}.token_block", 16)

        cp = f"{lp}.coupling"
        cqc = linear(F.silu(ln(cnd, sd[f"{cp}.q_coupling_cond.0.weight"], sd[f"{cp}.q_coupling_cond.0.bias"])), sd, f"{cp}.q_coupling_cond.2", bias=True)[atom_tok_or_pad]
        csc = linear(F.silu(ln(cnd_t, sd[f"{cp}.s_coupling_cond.0.weight"], sd[f"{cp}.s_coupling_cond.0.bias"])), sd, f"{cp}.s_coupling_cond.2", bias=True)

        sq = torch.cat([a[atom_tok] * pad.unsqueeze(-1), q], dim=-1)
        qs = torch.cat([q[center_idx], a], dim=-1)
        sqn = ln(sq) * (1.0 + cqc[:, :896]) + cqc[:, 896:1792]
        qsn = ln(qs) * (1.0 + csc[:, :896]) + csc[:, 896:1792]
        dq = swiglu(sqn, sd, f"{cp}.s_to_q_mixer", norm=False, residual=False)
        da = swiglu(qsn, sd, f"{cp}.q_to_s_mixer", norm=False, residual=False)
        q = q + cqc[:, 1792:] * dq
        a = a + csc[:, 1792:] * da

    ro = f"{sm}.readout"
    h = linear(q, sd, f"{ro}.q_to_hidden") + linear(a, sd, f"{ro}.s_to_hidden")[atom_tok] * pad.unsqueeze(-1)
    r_upd = linear(ln(h, sd[f"{ro}.to_out.0.weight"]), sd, f"{ro}.to_out.1")
    den0 = c_skip * r_noisy0 + c_out * r_upd

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ref_pos.numpy().astype(np.float32).tofile(args.out_dir / "ref_pos.bin")
    r_noisy0.numpy().astype(np.float32).tofile(args.out_dir / "step0_r_noisy.bin")

    cmd = [
        "/Users/n283t/ghq/github.com/N283T/zfold/zig-out/bin/zfold",
        "--model", "bioemu2",
        "--bioemu2-mode", args.mode,
        "--sequence", seq,
        "--recycles", str(args.recycles),
        "--steps", "1",
        "--bioemu2-oracle", str(args.out_dir),
        "-o", str(args.out_dir / "out.cif"),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    print(res.stderr)
    if res.returncode != 0:
        sys.exit(res.returncode)

    def cmp(name: str, pt_t: torch.Tensor, zf_file: str) -> None:
        x = pt_t.detach().cpu().numpy().reshape(-1).astype(np.float64)
        y = np.fromfile(args.out_dir / zf_file, dtype=np.float32).astype(np.float64)
        assert x.shape == y.shape, f"{name}: {x.shape} vs {y.shape}"
        rel = np.linalg.norm(x - y) / (np.linalg.norm(x) + 1e-12)
        rmse = np.sqrt(np.mean((x - y) ** 2))
        mx = np.max(np.abs(x - y))
        print(f"  {name:18s}: rel_L2={rel:.3e}  rmse={rmse:.3e}  max_abs={mx:.3e}")

    print(f"=== BioEmu2 Stage-by-Stage FP32 Parity ({args.mode}, recycles={args.recycles}) ===")
    cmp("s_inputs", s_inputs, "zfold_s_inputs.bin")
    cmp("s_init", s_init, "zfold_s_init.bin")
    cmp("z_init", z_init, "zfold_z_init.bin")
    cmp("s_trunk", s, "zfold_s_trunk.bin")
    cmp("z_trunk", z, "zfold_z_trunk.bin")
    cmp("pdistogram", pdist, "zfold_pdistogram.bin")
    cmp("ctx_q0", q0, "zfold_ctx_q0.bin")
    cmp("ctx_sc0", sc0, "zfold_ctx_sc0.bin")
    cmp("ctx_a0", a0, "zfold_ctx_a0.bin")
    cmp("step0_denoised", den0, "zfold_step0_denoised.bin")


if __name__ == "__main__":
    main()
