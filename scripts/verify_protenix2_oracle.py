#!/usr/bin/env python3
"""Standalone PyTorch CPU FP32 oracle for ByteDance Protenix-2 (protenix_base_default_v2.0.0).

Loads ~/.cache/zfold/protenix2/model.safetensors directly (zero protenix package dependency),
runs deterministic FP32 inference on a protein sequence (default 1L2Y Trp-cage),
dumps stage-by-stage oracle tensors (.npy) for Zig/Metal numerical parity verification,
and optionally runs full 200-step diffusion + confidence head to validate CA-RMSD against crystal.
"""

import argparse
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


AA1_TO_3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}

PRO_RESTYPE = {
    "ALA": 0, "ARG": 1, "ASN": 2, "ASP": 3, "CYS": 4,
    "GLN": 5, "GLU": 6, "GLY": 7, "HIS": 8, "ILE": 9,
    "LEU": 10, "LYS": 11, "MET": 12, "PHE": 13, "PRO": 14,
    "SER": 15, "THR": 16, "TRP": 17, "TYR": 18, "VAL": 19,
    "UNK": 20,
}


def load_aa_templates_from_zig(path: str):
    """Parse exact heavy-atom templates from src/aa_templates.zig so features match Zig bit-for-bit."""
    src = Path(path).read_text()
    templates = {}
    for m in re.finditer(r"const atoms_([A-Z]{3}) = \[_\]AtomTemplate\{(.*?)\n\};", src, re.S):
        res3 = m.group(1)
        body = m.group(2)
        atoms = []
        for am in re.finditer(
            r'\.name = "([^"]+)", \.element = (\d+), \.charge = ([-\d.e+]+), \.ref_pos = \.\{ ([-\d.e+]+), ([-\d.e+]+), ([-\d.e+]+) \}',
            body,
        ):
            atoms.append((
                am.group(1),
                int(am.group(2)),
                float(am.group(3)),
                [float(am.group(4)), float(am.group(5)), float(am.group(6))],
            ))
        templates[res3] = atoms
    return templates


class Weights:
    def __init__(self, path: str):
        self.f = safe_open(path, framework="pt", device="cpu")
        self.keys = set(self.f.keys())

    def get(self, k: str) -> torch.Tensor:
        return self.f.get_tensor(k).float()

    def has(self, k: str) -> bool:
        return k in self.keys


def ln(x: torch.Tensor, w: Weights, prefix: str, has_scale: bool = True, has_bias: bool = True, eps: float = 1e-5) -> torch.Tensor:
    weight = w.get(f"{prefix}.weight") if has_scale else None
    bias = w.get(f"{prefix}.bias") if has_bias else None
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)


def lin(x: torch.Tensor, w: Weights, prefix: str, bias: bool = False) -> torch.Tensor:
    wt = w.get(f"{prefix}.weight")
    b = w.get(f"{prefix}.bias") if (bias and w.has(f"{prefix}.bias")) else None
    return F.linear(x, wt, b)


def adaln(a: torch.Tensor, s: torch.Tensor, w: Weights, prefix: str) -> torch.Tensor:
    a_n = F.layer_norm(a, (a.shape[-1],), None, None, 1e-5)
    s_n = ln(s, w, f"{prefix}.layernorm_s", has_scale=True, has_bias=False)
    scale = torch.sigmoid(lin(s_n, w, f"{prefix}.linear_s", bias=True))
    shift = lin(s_n, w, f"{prefix}.linear_nobias_s", bias=False)
    return scale * a_n + shift


def transition(x: torch.Tensor, w: Weights, prefix: str) -> torch.Tensor:
    y = ln(x, w, f"{prefix}.layernorm1")
    a = lin(y, w, f"{prefix}.linear_no_bias_a")
    b = lin(y, w, f"{prefix}.linear_no_bias_b")
    return lin(F.silu(a) * b, w, f"{prefix}.linear_no_bias")


def conditioned_transition(a: torch.Tensor, s: torch.Tensor, w: Weights, prefix: str) -> torch.Tensor:
    an = adaln(a, s, w, f"{prefix}.adaln")
    h = F.silu(lin(an, w, f"{prefix}.linear_nobias_a1")) * lin(an, w, f"{prefix}.linear_nobias_a2")
    out = lin(h, w, f"{prefix}.linear_nobias_b")
    gate = torch.sigmoid(lin(s, w, f"{prefix}.linear_s", bias=True))
    return gate * out


def rearrange_qk(x: torch.Tensor, n_q: int = 32, n_k: int = 128):
    # x: [N, ...]
    N = x.shape[0]
    n_blocks = math.ceil(N / n_q)
    q_pad = n_blocks * n_q - N
    pad_left = (n_k - n_q) // 2
    pad_right = int((n_blocks - 0.5) * n_q + n_k / 2 - N + 0.5)

    q_padded = F.pad(x, (0, 0) * (x.ndim - 1) + (0, q_pad))
    q_tr = q_padded.reshape(n_blocks, n_q, *x.shape[1:])

    k_padded = F.pad(x, (0, 0) * (x.ndim - 1) + (pad_left, pad_right))
    k_tr = k_padded.unfold(0, n_k, n_q)  # [n_blocks, ..., n_k]
    # move last dim (n_k) to dim 1
    dims = [0, k_tr.ndim - 1] + list(range(1, k_tr.ndim - 1))
    k_tr = k_tr.permute(*dims).contiguous()
    return q_tr, k_tr, n_blocks, q_pad, pad_left, pad_right


def build_local_mask(N: int, n_q: int = 32, n_k: int = 128):
    n_blocks = math.ceil(N / n_q)
    q_idx = torch.arange(n_blocks * n_q).reshape(n_blocks, n_q)
    pad_left = (n_k - n_q) // 2
    k_idx = torch.arange(n_blocks)[:, None] * n_q - pad_left + torch.arange(n_k)[None, :]
    valid_q = q_idx < N
    valid_k = (k_idx >= 0) & (k_idx < N)
    return valid_q[:, :, None] & valid_k[:, None, :]  # [n_blocks, n_q, n_k]


def attention_pair_bias(
    a: torch.Tensor,
    s: torch.Tensor,
    z: torch.Tensor,
    w: Weights,
    prefix: str,
    n_heads: int,
    has_s: bool,
    create_offset_ln_z: bool,
    cross_attention_mode: bool,
    local_mask: torch.Tensor = None,
    n_q: int = 32,
    n_k: int = 128,
) -> torch.Tensor:
    if has_s:
        a_n = adaln(a, s, w, f"{prefix}.layernorm_a")
    else:
        a_n = ln(a, w, f"{prefix}.layernorm_a")

    if cross_attention_mode:
        # CRITICAL: Protenix chains layernorm_kv on the already-normalized a_n!
        if has_s:
            kv = adaln(a_n, s, w, f"{prefix}.layernorm_kv")
        else:
            kv = ln(a_n, w, f"{prefix}.layernorm_kv")
    else:
        kv = a_n

    d = a.shape[-1] // n_heads
    q = lin(a_n, w, f"{prefix}.attention.linear_q", bias=True).reshape(-1, n_heads, d) / math.sqrt(d)
    k = lin(kv, w, f"{prefix}.attention.linear_k").reshape(-1, n_heads, d)
    v = lin(kv, w, f"{prefix}.attention.linear_v").reshape(-1, n_heads, d)
    g = torch.sigmoid(lin(a_n, w, f"{prefix}.attention.linear_g")).reshape(-1, n_heads, d)

    bias = lin(ln(z, w, f"{prefix}.layernorm_z", has_scale=True, has_bias=create_offset_ln_z), w, f"{prefix}.linear_nobias_z")

    if local_mask is not None:
        # q, k, v: [N, H, d], bias: [B, n_q, n_k, H]
        N = a.shape[0]
        q_tr, _, n_blocks, q_pad, pad_left, pad_right = rearrange_qk(q, n_q, n_k)
        _, k_tr, *_ = rearrange_qk(k, n_q, n_k)
        _, v_tr, *_ = rearrange_qk(v, n_q, n_k)
        # [B, H, n_q, d]
        q_h = q_tr.permute(0, 2, 1, 3)
        k_h = k_tr.permute(0, 2, 1, 3)
        v_h = v_tr.permute(0, 2, 1, 3)
        scores = torch.matmul(q_h, k_h.transpose(-1, -2)) + bias.permute(0, 3, 1, 2)
        # Mask invalid positions with -1e10
        scores = scores + (~local_mask[:, None, :, :]).float() * (-1e10)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_h).permute(0, 2, 1, 3).reshape(n_blocks * n_q, n_heads, d)[:N]
    else:
        # Global attention: q, k, v: [T, H, d], bias: [T, T, H]
        q_h = q.transpose(0, 1)
        k_h = k.transpose(0, 1)
        v_h = v.transpose(0, 1)
        scores = torch.matmul(q_h, k_h.transpose(-1, -2)) + bias.permute(2, 0, 1)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_h).transpose(0, 1)

    out = (out * g).reshape(a.shape[0], -1)
    out = lin(out, w, f"{prefix}.attention.linear_o")
    if has_s:
        out = torch.sigmoid(lin(s, w, f"{prefix}.linear_a_last", bias=True)) * out
    return out


def atom_transformer(q: torch.Tensor, c: torch.Tensor, p: torch.Tensor, local_mask: torch.Tensor, w: Weights, prefix: str, n_blocks: int = 3) -> torch.Tensor:
    for b in range(n_blocks):
        bp = f"{prefix}.diffusion_transformer.blocks.{b}"
        q = q + attention_pair_bias(
            q, c, p, w, f"{bp}.attention_pair_bias",
            n_heads=4, has_s=True, create_offset_ln_z=False,
            cross_attention_mode=True, local_mask=local_mask,
        )
        q = q + conditioned_transition(q, c, w, f"{bp}.conditioned_transition_block")
    return q


def atom_attention_encoder(
    feats: dict,
    w: Weights,
    prefix: str,
    has_coords: bool,
    r_l: torch.Tensor = None,
    s_trunk: torch.Tensor = None,
    pair_z: torch.Tensor = None,
):
    N = feats["ref_pos"].shape[0]
    T = feats["n_tokens"]
    ref_pos = feats["ref_pos"]
    ref_charge = feats["ref_charge"]
    ref_mask = feats["ref_mask"]
    ref_elem = feats["ref_element"]
    ref_chars = feats["ref_atom_name_chars"]
    a2t = feats["atom_to_token_idx"]
    d_lm = feats["d_lm"]
    v_lm = feats["v_lm"]
    local_mask = feats["local_mask"]

    c_l = lin(ref_pos, w, f"{prefix}.linear_no_bias_ref_pos") + lin(torch.arcsinh(ref_charge).unsqueeze(-1), w, f"{prefix}.linear_no_bias_ref_charge")
    f_cat = torch.cat([ref_mask.unsqueeze(-1), ref_elem, ref_chars.reshape(N, 256)], dim=-1)
    c_l = (c_l + lin(f_cat, w, f"{prefix}.linear_no_bias_f")) * ref_mask.unsqueeze(-1)

    p_lm = (lin(d_lm, w, f"{prefix}.linear_no_bias_d") * v_lm) * local_mask.unsqueeze(-1).float()
    inv_d = 1.0 / (1.0 + (d_lm ** 2).sum(dim=-1, keepdim=True))
    p_lm = p_lm + lin(inv_d, w, f"{prefix}.linear_no_bias_invd") * v_lm
    p_lm = p_lm + lin(v_lm, w, f"{prefix}.linear_no_bias_v")

    if has_coords:
        z_proj = lin(ln(pair_z, w, f"{prefix}.layernorm_z", has_scale=True, has_bias=False), w, f"{prefix}.linear_no_bias_z")
        a2t_q, a2t_k, *_ = rearrange_qk(a2t, 32, 128)
        p_lm = p_lm + z_proj[a2t_q[:, :, None], a2t_k[:, None, :]]
        s_proj = lin(ln(s_trunk, w, f"{prefix}.layernorm_s", has_scale=True, has_bias=False), w, f"{prefix}.linear_no_bias_s")
        c_l = c_l + s_proj[a2t]
        q_l = c_l + lin(r_l, w, f"{prefix}.linear_no_bias_r")
    else:
        q_l = c_l.clone()

    c_q, c_k, *_ = rearrange_qk(c_l, 32, 128)
    p_lm = p_lm + lin(F.relu(c_q), w, f"{prefix}.linear_no_bias_cl")[:, :, None, :]
    p_lm = p_lm + lin(F.relu(c_k), w, f"{prefix}.linear_no_bias_cm")[:, None, :, :]

    # small_mlp: ReLU -> L1 -> ReLU -> L3 -> ReLU -> L5
    h = lin(F.relu(p_lm), w, f"{prefix}.small_mlp.1")
    h = lin(F.relu(h), w, f"{prefix}.small_mlp.3")
    h = lin(F.relu(h), w, f"{prefix}.small_mlp.5")
    p_lm = p_lm + h

    q_l = atom_transformer(q_l, c_l, p_lm, local_mask, w, f"{prefix}.atom_transformer")

    q_proj = F.relu(lin(q_l, w, f"{prefix}.linear_no_bias_q"))
    a_tok = torch.zeros(T, q_proj.shape[-1], dtype=torch.float32)
    counts = torch.zeros(T, 1, dtype=torch.float32)
    a_tok.index_add_(0, a2t, q_proj)
    counts.index_add_(0, a2t, torch.ones(N, 1))
    a_tok = a_tok / counts.clamp(min=1.0)
    return a_tok, q_l, c_l, p_lm


def tri_mul(z: torch.Tensor, w: Weights, prefix: str, outgoing: bool) -> torch.Tensor:
    zn = ln(z, w, f"{prefix}.layer_norm_in")
    a = torch.sigmoid(lin(zn, w, f"{prefix}.linear_a_g")) * lin(zn, w, f"{prefix}.linear_a_p")
    b = torch.sigmoid(lin(zn, w, f"{prefix}.linear_b_g")) * lin(zn, w, f"{prefix}.linear_b_p")
    if outgoing:
        x = torch.einsum("ikc,jkc->ijc", a, b)
    else:
        x = torch.einsum("kic,kjc->ijc", a, b)
    x = lin(ln(x, w, f"{prefix}.layer_norm_out"), w, f"{prefix}.linear_z")
    return x * torch.sigmoid(lin(zn, w, f"{prefix}.linear_g"))


def tri_attn(z: torch.Tensor, w: Weights, prefix: str, starting: bool, n_heads: int = 8) -> torch.Tensor:
    if not starting:
        z = z.transpose(0, 1).contiguous()
    T, _, C = z.shape
    d = C // n_heads
    zn = ln(z, w, f"{prefix}.layer_norm")
    bias = lin(zn, w, f"{prefix}.linear").permute(2, 0, 1)  # [H, T, T]
    q = lin(zn, w, f"{prefix}.mha.linear_q").reshape(T, T, n_heads, d).permute(0, 2, 1, 3) / math.sqrt(d)
    k = lin(zn, w, f"{prefix}.mha.linear_k").reshape(T, T, n_heads, d).permute(0, 2, 1, 3)
    v = lin(zn, w, f"{prefix}.mha.linear_v").reshape(T, T, n_heads, d).permute(0, 2, 1, 3)
    g = torch.sigmoid(lin(zn, w, f"{prefix}.mha.linear_g")).reshape(T, T, n_heads, d)
    scores = torch.matmul(q, k.transpose(-1, -2)) + bias.unsqueeze(0)  # [T, H, T, T]
    attn = F.softmax(scores, dim=-1)
    out = torch.matmul(attn, v).permute(0, 2, 1, 3) * g
    out = lin(out.reshape(T, T, C), w, f"{prefix}.mha.linear_o")
    if not starting:
        out = out.transpose(0, 1).contiguous()
    return out


def pairformer_block(s: torch.Tensor, z: torch.Tensor, w: Weights, prefix: str, has_single: bool = True):
    z = z + tri_mul(z, w, f"{prefix}.tri_mul_out", outgoing=True)
    z = z + tri_mul(z, w, f"{prefix}.tri_mul_in", outgoing=False)
    z = z + tri_attn(z, w, f"{prefix}.tri_att_start", starting=True, n_heads=8)
    z = z + tri_attn(z, w, f"{prefix}.tri_att_end", starting=False, n_heads=8)
    z = z + transition(z, w, f"{prefix}.pair_transition")
    if has_single:
        s = s + attention_pair_bias(
            s, None, z, w, f"{prefix}.attention_pair_bias",
            n_heads=16, has_s=False, create_offset_ln_z=True, cross_attention_mode=False,
        )
        s = s + transition(s, w, f"{prefix}.single_transition")
    return s, z


def outer_product_mean(m: torch.Tensor, w: Weights, prefix: str) -> torch.Tensor:
    S = m.shape[0]
    mn = ln(m, w, f"{prefix}.layer_norm")
    a = lin(mn, w, f"{prefix}.linear_1")  # [S, T, 32]
    b = lin(mn, w, f"{prefix}.linear_2")  # [S, T, 32]
    outer = torch.einsum("sic,sjd->ijcd", a, b).reshape(m.shape[1], m.shape[1], -1)
    out = lin(outer, w, f"{prefix}.linear_out", bias=True)
    return out / (float(S) + 1e-3)


def msa_pair_weighted_avg(m: torch.Tensor, z: torch.Tensor, w: Weights, prefix: str) -> torch.Tensor:
    S, T, _ = m.shape
    mn = ln(m, w, f"{prefix}.layernorm_m")
    v = lin(mn, w, f"{prefix}.linear_no_bias_mv").reshape(S, T, 8, 8)
    g = torch.sigmoid(lin(mn, w, f"{prefix}.linear_no_bias_mg")).reshape(S, T, 8, 8)
    b = lin(ln(z, w, f"{prefix}.layernorm_z"), w, f"{prefix}.linear_no_bias_z")  # [T, T, 8]
    wt = F.softmax(b, dim=-2)
    wv = torch.einsum("ijh,sjhc->sihc", wt, v)
    return lin((g * wv).reshape(S, T, 64), w, f"{prefix}.linear_no_bias_out")


def msa_module(msa_feat: torch.Tensor, z: torch.Tensor, s_inputs: torch.Tensor, w: Weights) -> torch.Tensor:
    m = lin(msa_feat, w, "msa_module.linear_no_bias_m") + lin(s_inputs, w, "msa_module.linear_no_bias_s").unsqueeze(0)
    for b in range(4):
        bp = f"msa_module.blocks.{b}"
        z = z + outer_product_mean(m, w, f"{bp}.outer_product_mean_msa")
        if b < 3:
            m = m + msa_pair_weighted_avg(m, z, w, f"{bp}.msa_stack.msa_pair_weighted_averaging")
            m = m + transition(m, w, f"{bp}.msa_stack.transition_m")
        _, z = pairformer_block(None, z, w, f"{bp}.pair_stack", has_single=False)
    return z


def build_protein_features(seq: str, templates: dict):
    T = len(seq)
    ref_pos_list = []
    ref_charge_list = []
    ref_elem_list = []
    ref_chars_list = []
    ref_uid_list = []
    a2t_list = []
    tokatom_list = []
    rep_mask_list = []
    ca_indices = []

    for i, ch in enumerate(seq):
        res3 = AA1_TO_3[ch]
        atoms = templates[res3]
        coords = np.array([a[3] for a in atoms], dtype=np.float32)
        coords = coords - coords.mean(axis=0, keepdims=True)
        rep_name = "CA" if res3 == "GLY" else "CB"
        for local_idx, (name, elem, charge, _) in enumerate(atoms):
            if name == "CA":
                ca_indices.append(len(ref_pos_list))
            ref_pos_list.append(coords[local_idx])
            ref_charge_list.append(charge)
            elem_oh = np.zeros(128, dtype=np.float32)
            elem_oh[elem - 1] = 1.0
            ref_elem_list.append(elem_oh)
            padded = name.ljust(4)[:4]
            chars_oh = np.zeros((4, 64), dtype=np.float32)
            for ci, c in enumerate(padded):
                chars_oh[ci, max(0, min(63, ord(c) - 32))] = 1.0
            ref_chars_list.append(chars_oh)
            ref_uid_list.append(i + 1)  # 1-based so valid atoms never match 0-padding
            a2t_list.append(i)
            tokatom_list.append(local_idx)
            rep_mask_list.append(1 if name == rep_name else 0)

    N = len(ref_pos_list)
    ref_pos = torch.tensor(np.array(ref_pos_list), dtype=torch.float32)
    ref_charge = torch.tensor(ref_charge_list, dtype=torch.float32)
    ref_mask = torch.ones(N, dtype=torch.float32)
    ref_element = torch.tensor(np.array(ref_elem_list), dtype=torch.float32)
    ref_atom_name_chars = torch.tensor(np.array(ref_chars_list), dtype=torch.float32)
    ref_space_uid = torch.tensor(ref_uid_list, dtype=torch.long)
    a2t = torch.tensor(a2t_list, dtype=torch.long)
    tokatom = torch.tensor(tokatom_list, dtype=torch.long)
    rep_mask = torch.tensor(rep_mask_list, dtype=torch.bool)

    q_pos, k_pos, *_ = rearrange_qk(ref_pos, 32, 128)
    q_uid, k_uid, *_ = rearrange_qk(ref_space_uid, 32, 128)
    local_mask = build_local_mask(N, 32, 128)
    d_lm = q_pos[:, :, None, :] - k_pos[:, None, :, :]
    v_lm = (q_uid[:, :, None] == k_uid[:, None, :]).unsqueeze(-1).float()

    restype_idx = torch.tensor([PRO_RESTYPE[AA1_TO_3[c]] for c in seq], dtype=torch.long)
    restype_oh = F.one_hot(restype_idx, 32).float()
    profile = restype_oh.clone()
    deletion_mean = torch.zeros(T, 1, dtype=torch.float32)

    # Single-sequence MSA: [1, T, 34]
    msa_feat = torch.cat([restype_oh.unsqueeze(0), torch.zeros(1, T, 2)], dim=-1)

    # RelativePositionEncoding features [T, T, 139]
    idx = torch.arange(T)
    d_res = torch.clamp(idx[:, None] - idx[None, :] + 32, 0, 64)
    a_rel_pos = F.one_hot(d_res, 66).float()
    same_res = (idx[:, None] == idx[None, :]).long()
    d_tok = torch.clamp(idx[:, None] - idx[None, :] + 32, 0, 64) * same_res + (1 - same_res) * 65
    a_rel_tok = F.one_hot(d_tok, 66).float()
    b_same_entity = torch.ones(T, T, 1, dtype=torch.float32)
    d_chain = torch.full((T, T), 2, dtype=torch.long)  # sym_i - sym_j + 2 = 2
    a_rel_chain = F.one_hot(d_chain, 6).float()
    relp = torch.cat([a_rel_pos, a_rel_tok, b_same_entity, a_rel_chain], dim=-1)
    token_bonds = torch.zeros(T, T, 1, dtype=torch.float32)

    return {
        "n_tokens": T,
        "n_atoms": N,
        "ca_indices": ca_indices,
        "ref_pos": ref_pos,
        "ref_charge": ref_charge,
        "ref_mask": ref_mask,
        "ref_element": ref_element,
        "ref_atom_name_chars": ref_atom_name_chars,
        "ref_space_uid": ref_space_uid,
        "atom_to_token_idx": a2t,
        "atom_to_tokatom_idx": tokatom,
        "distogram_rep_atom_mask": rep_mask,
        "d_lm": d_lm,
        "v_lm": v_lm,
        "local_mask": local_mask,
        "restype": restype_oh,
        "profile": profile,
        "deletion_mean": deletion_mean,
        "msa_feat": msa_feat,
        "relp": relp,
        "token_bonds": token_bonds,
    }


def diffusion_prepare_pair(relp: torch.Tensor, z_trunk: torch.Tensor, w: Weights) -> torch.Tensor:
    dc = "diffusion_module.diffusion_conditioning"
    relpe = lin(relp, w, f"{dc}.relpe.linear_no_bias")
    pair_z = torch.cat([z_trunk, relpe], dim=-1)
    pair_z = lin(ln(pair_z, w, f"{dc}.layernorm_z", has_scale=True, has_bias=False), w, f"{dc}.linear_no_bias_z")
    pair_z = pair_z + transition(pair_z, w, f"{dc}.transition_z1")
    pair_z = pair_z + transition(pair_z, w, f"{dc}.transition_z2")
    return pair_z


def diffusion_denoise(
    x_noisy: torch.Tensor,
    t_hat: float,
    feats: dict,
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    pair_z: torch.Tensor,
    w: Weights,
    sigma_data: float = 16.0,
) -> torch.Tensor:
    dc = "diffusion_module.diffusion_conditioning"
    r_noisy = x_noisy / math.sqrt(sigma_data ** 2 + t_hat ** 2)

    # Single conditioning
    s_cat = torch.cat([s_trunk, s_inputs], dim=-1)
    single_s = lin(ln(s_cat, w, f"{dc}.layernorm_s", has_scale=True, has_bias=False), w, f"{dc}.linear_no_bias_s")
    t_log = math.log(t_hat / sigma_data) / 4.0
    fw = w.get(f"{dc}.fourier_embedding.w")
    fb = w.get(f"{dc}.fourier_embedding.b")
    noise_n = torch.cos(2.0 * math.pi * (t_log * fw + fb))
    noise_s = lin(ln(noise_n, w, f"{dc}.layernorm_n", has_scale=True, has_bias=False), w, f"{dc}.linear_no_bias_n")
    single_s = single_s + noise_s.unsqueeze(0)
    single_s = single_s + transition(single_s, w, f"{dc}.transition_s1")
    single_s = single_s + transition(single_s, w, f"{dc}.transition_s2")

    # AtomAttentionEncoder (has_coords=True)
    a_token, q_skip, c_skip, p_skip = atom_attention_encoder(
        feats, w, "diffusion_module.atom_attention_encoder",
        has_coords=True, r_l=r_noisy, s_trunk=s_trunk, pair_z=pair_z,
    )

    a_token = a_token + lin(ln(single_s, w, "diffusion_module.layernorm_s", has_scale=True, has_bias=False), w, "diffusion_module.linear_no_bias_s")

    # 24-block DiffusionTransformer
    for b in range(24):
        bp = f"diffusion_module.diffusion_transformer.blocks.{b}"
        a_token = a_token + attention_pair_bias(
            a_token, single_s, pair_z, w, f"{bp}.attention_pair_bias",
            n_heads=16, has_s=True, create_offset_ln_z=False, cross_attention_mode=False,
        )
        a_token = a_token + conditioned_transition(a_token, single_s, w, f"{bp}.conditioned_transition_block")

    a_token = ln(a_token, w, "diffusion_module.layernorm_a", has_scale=True, has_bias=False)

    # AtomAttentionDecoder
    dec = "diffusion_module.atom_attention_decoder"
    q = lin(a_token, w, f"{dec}.linear_no_bias_a")[feats["atom_to_token_idx"]] + q_skip
    q = atom_transformer(q, c_skip, p_skip, feats["local_mask"], w, f"{dec}.atom_transformer")
    r_update = lin(ln(q, w, f"{dec}.layernorm_q", has_scale=True, has_bias=False), w, f"{dec}.linear_no_bias_out")

    s_ratio = t_hat / sigma_data
    return (1.0 / (1.0 + s_ratio ** 2)) * x_noisy + (t_hat / math.sqrt(1.0 + s_ratio ** 2)) * r_update


def confidence_head(feats: dict, s_inputs: torch.Tensor, s_trunk: torch.Tensor, z_trunk: torch.Tensor, coords: torch.Tensor, w: Weights):
    ch = "confidence_head"
    s = ln(torch.clamp(s_trunk, -512.0, 512.0), w, f"{ch}.input_strunk_ln")
    z = z_trunk + lin(s_inputs, w, f"{ch}.linear_no_bias_s1").unsqueeze(0) + lin(s_inputs, w, f"{ch}.linear_no_bias_s2").unsqueeze(1)
    rep_coords = coords[feats["distogram_rep_atom_mask"]]
    dist = torch.cdist(rep_coords, rep_coords)
    lower = w.get(f"{ch}.lower_bins")
    upper = w.get(f"{ch}.upper_bins")
    d_oh = ((dist.unsqueeze(-1) > lower) & (dist.unsqueeze(-1) < upper)).float()
    z = z + lin(d_oh, w, f"{ch}.linear_no_bias_d") + lin(dist.unsqueeze(-1), w, f"{ch}.linear_no_bias_d_wo_onehot")
    for b in range(4):
        s, z = pairformer_block(s, z, w, f"{ch}.pairformer_stack.blocks.{b}", has_single=True)
    pae_logits = lin(ln(z, w, f"{ch}.pae_ln"), w, f"{ch}.linear_no_bias_pae")
    pde_logits = lin(ln(z + z.transpose(0, 1), w, f"{ch}.pde_ln"), w, f"{ch}.linear_no_bias_pde")
    a = s[feats["atom_to_token_idx"]]
    a_plddt = ln(a, w, f"{ch}.plddt_ln")
    plddt_w = w.get(f"{ch}.plddt_weight")  # [24, 384, 50]
    plddt_logits = torch.einsum("nc,ncb->nb", a_plddt, plddt_w[feats["atom_to_tokatom_idx"]])
    plddt_probs = F.softmax(plddt_logits, dim=-1)
    bins = (torch.arange(50, dtype=torch.float32) + 0.5) / 50.0
    plddt_atom = (plddt_probs * bins).sum(dim=-1)
    # pTM from PAE
    pae_probs = F.softmax(pae_logits, dim=-1)
    pae_centers = (torch.arange(64, dtype=torch.float32) + 0.5) * 0.5
    T = feats["n_tokens"]
    d0 = 1.24 * (max(T, 19) - 15) ** (1.0 / 3.0) - 1.8
    ptm_mat = (pae_probs / (1.0 + (pae_centers / d0) ** 2)).sum(dim=-1)
    ptm = ptm_mat.mean(dim=-1).max().item()
    return plddt_atom, pae_logits, pde_logits, ptm


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    P = P - P.mean(0, keepdims=True)
    Q = Q - Q.mean(0, keepdims=True)
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, np.sign(d)]) @ U.T
    diff = (P @ R.T) - Q
    return float(np.sqrt((diff ** 2).sum(axis=-1).mean()))


def load_crystal_ca(pdb_path: str) -> np.ndarray:
    coords = []
    seen = set()
    for line in Path(pdb_path).read_text().splitlines():
        if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
            alt = line[16]
            if alt not in (" ", "A"):
                continue
            key = (line[21], line[22:27])
            if key in seen:
                continue
            seen.add(key)
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        elif line.startswith("ENDMDL"):
            break
    return np.array(coords, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.expanduser("~/.cache/zfold/protenix2/model.safetensors"))
    ap.add_argument("--aa-templates", default="src/aa_templates.zig")
    ap.add_argument("--seq", default="NLYIQWLKDGGPSSGRPPPS")
    ap.add_argument("--cycles", type=int, default=2, help="Number of trunk cycles (default 2 for fast oracle)")
    ap.add_argument("--dump-dir", default="/tmp/px2_oracle_1l2y")
    ap.add_argument("--full-sample", action="store_true", help="Also run full diffusion sampling to verify crystal RMSD")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--crystal", default="/tmp/1l2y.pdb")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(os.cpu_count() or 8)
    w = Weights(args.weights)
    templates = load_aa_templates_from_zig(args.aa_templates)
    feats = build_protein_features(args.seq, templates)
    T, N = feats["n_tokens"], feats["n_atoms"]
    print(f"Protenix-2 oracle: T={T} tokens, N={N} atoms, cycles={args.cycles}")

    with torch.no_grad():
        a_enc, _, _, _ = atom_attention_encoder(feats, w, "input_embedder.atom_attention_encoder", has_coords=False)
        s_inputs = torch.cat([a_enc, feats["restype"], feats["profile"], feats["deletion_mean"]], dim=-1)
        s_init = lin(s_inputs, w, "linear_no_bias_sinit")
        z_init = (
            lin(s_init, w, "linear_no_bias_zinit1").unsqueeze(1)
            + lin(s_init, w, "linear_no_bias_zinit2").unsqueeze(0)
            + lin(feats["relp"], w, "relative_position_encoding.linear_no_bias")
            + lin(feats["token_bonds"], w, "linear_no_bias_token_bond")
        )
        print(f"s_inputs std={s_inputs.std():.5f}, z_init std={z_init.std():.5f} ({time.time()-t0:.1f}s)")

        s = torch.zeros_like(s_init)
        z = torch.zeros_like(z_init)
        for cyc in range(args.cycles):
            z = z_init + lin(ln(z, w, "layernorm_z_cycle"), w, "linear_no_bias_z_cycle")
            z = msa_module(feats["msa_feat"], z, s_inputs, w)
            s = s_init + lin(ln(s, w, "layernorm_s"), w, "linear_no_bias_s")
            for b in range(48):
                s, z = pairformer_block(s, z, w, f"pairformer_stack.blocks.{b}", has_single=True)
            print(f"  cycle {cyc+1}/{args.cycles}: s std={s.std():.5f}, z std={z.std():.5f} ({time.time()-t0:.1f}s)")

        pair_z = diffusion_prepare_pair(feats["relp"], z, w)
        torch.manual_seed(42)
        x_noisy = torch.randn(N, 3, dtype=torch.float32) * 20.0
        t_test = 20.0
        x_denoised = diffusion_denoise(x_noisy, t_test, feats, s_inputs, s, pair_z, w)
        print(f"x_denoised (t=20): std={x_denoised.std():.5f} ({time.time()-t0:.1f}s)")

        plddt_atom, pae_logits, pde_logits, ptm = confidence_head(feats, s_inputs, s, z, x_denoised, w)
        print(f"confidence (on t=20 x_denoised): pLDDT={plddt_atom.mean()*100:.2f}, pTM={ptm:.4f}")

        if args.dump_dir:
            os.makedirs(args.dump_dir, exist_ok=True)
            for name, arr in [
                ("s_inputs", s_inputs),
                ("s_init", s_init),
                ("z_init", z_init),
                ("s_trunk", s),
                ("z_trunk", z),
                ("pair_z", pair_z),
                ("x_noisy", x_noisy),
                ("x_denoised", x_denoised),
                ("plddt_atom", plddt_atom),
                ("pae_logits", pae_logits),
            ]:
                np.save(os.path.join(args.dump_dir, f"{name}.npy"), arr.numpy().astype(np.float32))
            print(f"Dumped oracle tensors to {args.dump_dir}")

        if args.full_sample:
            s_max, s_min, rho, sigma_data = 160.0, 4e-4, 7.0, 16.0
            idx = torch.arange(args.steps + 1, dtype=torch.float32)
            sched = sigma_data * (s_max ** (1 / rho) + (idx / args.steps) * (s_min ** (1 / rho) - s_max ** (1 / rho))) ** rho
            sched[-1] = 0.0
            torch.manual_seed(42)
            x = sched[0].item() * torch.randn(N, 3)
            for si in range(args.steps):
                c_last = sched[si].item()
                c_cur = sched[si + 1].item()
                x = x - x.mean(dim=0, keepdim=True)
                gamma = 0.8 if c_cur > 1.0 else 0.0
                t_hat = c_last * (gamma + 1.0)
                delta_s = math.sqrt(max(t_hat ** 2 - c_last ** 2, 0.0))
                xn = x + 1.003 * delta_s * torch.randn(N, 3)
                xd = diffusion_denoise(xn, t_hat, feats, s_inputs, s, pair_z, w)
                x = xn + 1.5 * (c_cur - t_hat) * ((xn - xd) / t_hat)
            plddt_s, _, _, ptm_s = confidence_head(feats, s_inputs, s, z, x, w)
            print(f"Sampled ({args.steps} steps): pLDDT={plddt_s.mean()*100:.2f}, pTM={ptm_s:.4f}")
            if os.path.exists(args.crystal):
                ca_pred = x[feats["ca_indices"]].numpy()
                ca_ref = load_crystal_ca(args.crystal)
                print(f"Crystal CA-RMSD vs {args.crystal}: {kabsch_rmsd(ca_pred, ca_ref):.3f} A")


if __name__ == "__main__":
    main()
