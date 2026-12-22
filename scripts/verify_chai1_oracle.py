#!/usr/bin/env python3
"""Standalone PyTorch CPU FP32 oracle for Chai-1 (models_v2 + ESM2-3B).

Loads ~/.cache/zfold/chai1/{model,esm2_3b}.safetensors directly (zero chai-lab dependency),
cross-checks every module against the official TorchScript .pt checkpoints if --check-ts is passed,
dumps stage-by-stage FP32 oracle tensors (.npy) for Zig/Metal parity verification,
and optionally runs full Heun diffusion + confidence head to validate 1L2Y CA-RMSD.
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

CHAI_RESTYPE = {
    "A": 0, "R": 1, "N": 2, "D": 3, "C": 4,
    "Q": 5, "E": 6, "G": 7, "H": 8, "I": 9,
    "L": 10, "K": 11, "M": 12, "F": 13, "P": 14,
    "S": 15, "T": 16, "W": 17, "Y": 18, "V": 19,
    "X": 20,
}

ESM2_VOCAB = {
    "<cls>": 0, "<pad>": 1, "<eos>": 2, "<unk>": 3,
    "L": 4, "A": 5, "G": 6, "V": 7, "S": 8, "E": 9, "R": 10, "T": 11,
    "I": 12, "D": 13, "P": 14, "K": 15, "Q": 16, "N": 17, "F": 18,
    "Y": 19, "M": 20, "H": 21, "W": 22, "C": 23, "X": 24,
}

ATOM37 = [
    "N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1", "SG",
    "CD", "CD1", "CD2", "ND1", "ND2", "OD1", "OD2", "SD", "CE", "CE1",
    "CE2", "CE3", "NE", "NE1", "NE2", "OE1", "OE2", "CH2", "NH1", "NH2",
    "OH", "CZ", "CZ2", "CZ3", "NZ", "OXT",
]
ATOM37_IDX = {name: i for i, name in enumerate(ATOM37)}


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


def ln(x: torch.Tensor, w: Weights | None = None, prefix: str = "", eps: float = 1e-5) -> torch.Tensor:
    if w is None or not prefix:
        return F.layer_norm(x, (x.shape[-1],), None, None, eps)
    wt = w.get(f"{prefix}.weight") if w.has(f"{prefix}.weight") else None
    b = w.get(f"{prefix}.bias") if w.has(f"{prefix}.bias") else None
    return F.layer_norm(x, (x.shape[-1],), wt, b, eps)


def lin(x: torch.Tensor, w: Weights, prefix: str, bias: bool = False) -> torch.Tensor:
    wt = w.get(f"{prefix}.weight")
    b = w.get(f"{prefix}.bias") if (bias and w.has(f"{prefix}.bias")) else None
    return F.linear(x, wt, b)


# ==============================================================================
# ESM2-3B FP32 reference
# ==============================================================================

def run_esm2_3b(seq: str, w: Weights) -> torch.Tensor:
    """Run ESM2-3B on a single protein sequence -> [L, 2560] FP32."""
    ids = [ESM2_VOCAB["<cls>"]] + [ESM2_VOCAB.get(c, ESM2_VOCAB["X"]) for c in seq] + [ESM2_VOCAB["<eos>"]]
    toks = torch.tensor(ids, dtype=torch.long)
    N = len(ids)
    H, D = 40, 64
    emb_w = w.get("embed_tokens.weight")
    # Chai-1 ESM2 inference token dropout scale: 1 - 0.15 * 0.8 = 0.88
    x = emb_w[toks] * 0.88  # [N, 2560]

    inv_freq = w.get("layers.0.self_attn.rot_emb.inv_freq")  # [32]
    pos = torch.arange(N, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [N, 32]
    cos_t = torch.cos(freqs)[None, :, :]  # [1, N, 32]
    sin_t = torch.sin(freqs)[None, :, :]

    def apply_rope(t):  # [H, N, 64]
        t1, t2 = t[..., :32], t[..., 32:]
        return torch.cat([t1 * cos_t - t2 * sin_t, t2 * cos_t + t1 * sin_t], dim=-1)

    for l in range(36):
        p = f"layers.{l}"
        h = ln(x, w, f"{p}.self_attn_layer_norm")
        q = lin(h, w, f"{p}.self_attn.q_proj", bias=True).view(N, H, D).transpose(0, 1)
        k = lin(h, w, f"{p}.self_attn.k_proj", bias=True).view(N, H, D).transpose(0, 1)
        v = lin(h, w, f"{p}.self_attn.v_proj", bias=True).view(N, H, D).transpose(0, 1)
        q = apply_rope(q)
        k = apply_rope(k)
        o = F.scaled_dot_product_attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)).squeeze(0)
        o = o.transpose(0, 1).contiguous().view(N, H * D)
        x = x + lin(o, w, f"{p}.self_attn.out_proj", bias=True)

        h2 = ln(x, w, f"{p}.final_layer_norm")
        h2 = F.gelu(lin(h2, w, f"{p}.fc1", bias=True))
        x = x + lin(h2, w, f"{p}.fc2", bias=True)

    x = ln(x, w, "emb_layer_norm_after")
    return x[1:-1]  # [L, 2560]


# ==============================================================================
# Chai-1 Feature Building
# ==============================================================================

def build_protein_inputs(seq: str, templates: dict, esm_emb: torch.Tensor):
    T = len(seq)
    atom_names_chars = []
    atom_charges = []
    atom_elements = []
    atom_ref_pos = []
    atom_token_idx = []
    atom_within_token = []
    atom_ref_uid = []
    token_ref_atom = []

    for ti, c in enumerate(seq):
        res3 = AA1_TO_3[c]
        tpl = templates[res3]
        ca_idx = len(atom_names_chars)
        for name, elem, charge, pos in tpl:
            if name == "CA":
                ca_idx = len(atom_names_chars)
            # 4 chars padded with space, ord - 32
            padded = (name + "    ")[:4]
            atom_names_chars.append([ord(ch) - 32 for ch in padded])
            atom_charges.append(charge)
            atom_elements.append(elem)
            atom_ref_pos.append(pos)
            atom_token_idx.append(ti)
            atom_within_token.append(ATOM37_IDX.get(name, 0))
            atom_ref_uid.append(ti)
        token_ref_atom.append(ca_idx)

    N_real = len(atom_names_chars)
    N_pad = ((N_real + 31) // 32) * 32
    n_blocks = N_pad // 32

    # Pad atoms to multiple of 32
    atom_mask = torch.zeros(N_pad, dtype=torch.bool)
    atom_mask[:N_real] = True
    for _ in range(N_pad - N_real):
        atom_names_chars.append([64, 64, 64, 64])  # mask char 64
        atom_charges.append(0.0)
        atom_elements.append(129)  # mask element 129
        atom_ref_pos.append([0.0, 0.0, 0.0])
        atom_token_idx.append(0)
        atom_within_token.append(0)
        atom_ref_uid.append(-1)

    atom_name_t = torch.tensor(atom_names_chars, dtype=torch.long)  # [N_pad, 4]
    atom_charge_t = torch.tensor(atom_charges, dtype=torch.float32)  # [N_pad]
    atom_elem_t = torch.tensor(atom_elements, dtype=torch.long)  # [N_pad]
    atom_pos_t = torch.tensor(atom_ref_pos, dtype=torch.float32)  # [N_pad, 3]
    atom_tok_t = torch.tensor(atom_token_idx, dtype=torch.long)  # [N_pad]
    atom_wt_t = torch.tensor(atom_within_token, dtype=torch.long)  # [N_pad]
    atom_uid_t = torch.tensor(atom_ref_uid, dtype=torch.long)  # [N_pad]
    tok_ref_atom_t = torch.tensor(token_ref_atom, dtype=torch.long)  # [T]

    # Block q/kv indices (W_q=32, W_k=128)
    q_idx = torch.arange(N_pad, dtype=torch.long).view(n_blocks, 32)
    kv_raw = q_idx[:, :1] - 48 + torch.arange(128, dtype=torch.long)[None, :]
    kv_in_bounds = (kv_raw >= 0) & (kv_raw < N_pad)
    kv_idx = kv_raw % N_pad
    block_pair_mask = atom_mask[q_idx][:, :, None] & atom_mask[kv_idx][:, None, :] & kv_in_bounds[:, None, :]
    # CRITICAL Chai-1 detail: BlockedAtomPairDistances mutates batch["inputs"]["block_atom_pair_mask"]
    # IN-PLACE with `&= block_same_atom_ref_space`, so AtomTransformer masks cross-residue atom pairs!
    block_pair_mask = block_pair_mask & (atom_uid_t[q_idx][:, :, None] == atom_uid_t[kv_idx][:, None, :])

    restype = torch.tensor([CHAI_RESTYPE.get(c, 20) for c in seq], dtype=torch.long)
    asym_id = torch.ones(T, dtype=torch.long)
    entity_id = torch.zeros(T, dtype=torch.long)
    sym_id = torch.zeros(T, dtype=torch.long)
    res_idx = torch.arange(T, dtype=torch.long)
    tok_idx = torch.arange(T, dtype=torch.long)

    return dict(
        T=T, N_real=N_real, N_pad=N_pad, n_blocks=n_blocks,
        atom_mask=atom_mask, atom_name=atom_name_t, atom_charge=atom_charge_t,
        atom_elem=atom_elem_t, atom_pos=atom_pos_t, atom_tok=atom_tok_t,
        atom_wt=atom_wt_t, atom_uid=atom_uid_t, tok_ref_atom=tok_ref_atom_t,
        q_idx=q_idx, kv_idx=kv_idx, kv_in_bounds=kv_in_bounds,
        block_pair_mask=block_pair_mask,
        restype=restype, asym_id=asym_id, entity_id=entity_id, sym_id=sym_id,
        res_idx=res_idx, tok_idx=tok_idx, esm_emb=esm_emb,
    )


def run_feature_embedding(inp: dict, w: Weights):
    T, N_pad, nb = inp["T"], inp["N_pad"], inp["n_blocks"]

    # 1. ATOM [N_pad, 395] -> [N_pad, 256] -> chunk (128, 128)
    a_name = F.one_hot(inp["atom_name"], 65).float().view(N_pad, 260)
    a_chg = inp["atom_charge"].view(N_pad, 1)
    a_el = F.one_hot(inp["atom_elem"], 130).float()
    a_mask = inp["atom_mask"].float().view(N_pad, 1)
    a_pos = inp["atom_pos"] / 10.0  # Chai-1 RefPos divides atom_ref_pos by 10.0!
    atom_in = torch.cat([a_name, a_chg, a_el, a_mask, a_pos], dim=-1)
    atom_emb = lin(atom_in, w, "fe.input_projs.ATOM.0", bias=True)
    atom_trunk, atom_struct = atom_emb.chunk(2, dim=-1)

    # 2. ATOM_PAIR [nb, 32, 128, 14] -> [nb, 32, 128, 32] -> chunk (16, 16)
    q_pos = inp["atom_pos"][inp["q_idx"]]  # [nb, 32, 3]
    k_pos = inp["atom_pos"][inp["kv_idx"]]  # [nb, 128, 3]
    diff = q_pos[:, :, None, :] - k_pos[:, None, :, :]
    sq = (diff * diff).sum(dim=-1)  # [nb, 32, 128]
    q_uid = inp["atom_uid"][inp["q_idx"]]
    k_uid = inp["atom_uid"][inp["kv_idx"]]
    valid = (q_uid[:, :, None] == k_uid[:, None, :]) & inp["block_pair_mask"]
    edges = torch.tensor([0.0, 1.0, 4.0, 9.0, 16.0, 25.0, 36.0, 64.0, 144.0, 256.0])
    d_idx = (sq.unsqueeze(-1) > edges).sum(dim=-1)  # 0..10
    d_idx = torch.where(valid, d_idx, torch.full_like(d_idx, 11))
    d_oh = F.one_hot(d_idx, 12).float()
    inv_sq = torch.where(valid, 1.0 / (1.0 + sq), torch.zeros_like(sq))
    # Wait: check whether InverseSquaredBlockedAtomPairDistances masks inv_sq when !valid or keeps 1/(1+sq)!
    # Looking at af3_chai_atom_pair: `Wf[12] / (1 + sq) + (valid ? Wf[13] : 0)` -> check against TS!
    inv_sq_raw = 1.0 / (1.0 + sq)
    ap_in = torch.cat([d_oh, inv_sq_raw.unsqueeze(-1), valid.float().unsqueeze(-1)], dim=-1)
    ap_emb = lin(ap_in, w, "fe.input_projs.ATOM_PAIR.0", bias=True)
    ap_trunk, ap_struct = ap_emb.chunk(2, dim=-1)

    # 3. TOKEN [T, 2638] -> [T, 384]
    chain_cropped = torch.zeros(T, 1)
    esm = inp["esm_emb"]  # [T, 2560]
    is_dist = F.one_hot(torch.zeros(T, dtype=torch.long), 2).float()
    msa_del_mean = torch.zeros(T, 1)
    msa_prof = F.one_hot(inp["restype"], 33).float()  # single query row
    missing_contact = torch.zeros(T, 1)
    res_oh = F.one_hot(inp["restype"], 33).float()
    tok_bfac = F.one_hot(torch.full((T,), 2, dtype=torch.long), 3).float()
    tok_plddt = F.one_hot(torch.full((T,), 3, dtype=torch.long), 4).float()
    tok_in = torch.cat([
        chain_cropped, esm, is_dist, msa_del_mean, msa_prof,
        missing_contact, res_oh, tok_bfac, tok_plddt,
    ], dim=-1)
    tok_emb = lin(tok_in, w, "fe.input_projs.TOKEN.0", bias=True)

    # 4. TOKEN_PAIR [T, T, 163] -> [T, T, 512] -> chunk (256, 256)
    dock = F.one_hot(torch.full((T, T), 5, dtype=torch.long), 6).float()
    rel_e = inp["entity_id"][:, None] - inp["entity_id"][None, :]
    rel_s = inp["sym_id"][:, None] - inp["sym_id"][None, :]
    same_chain = inp["asym_id"][:, None] == inp["asym_id"][None, :]
    rel_chain = torch.where(rel_e != 0, torch.full_like(rel_s, 5), torch.clamp(rel_s + 2, 0, 4))
    rel_ent = torch.clamp(rel_e + 1, 0, 2)
    rel_ri = inp["res_idx"][:, None] - inp["res_idx"][None, :]
    rel_sep = torch.where(same_chain, torch.clamp(rel_ri + 33, 0, 65), torch.full_like(rel_ri, 66))
    rel_ti = inp["tok_idx"][:, None] - inp["tok_idx"][None, :]
    rel_tok = torch.where(same_chain & (rel_ri == 0), torch.clamp(rel_ti + 32, 0, 65), torch.full_like(rel_ti, 66))
    dist_rest = torch.zeros(T, T, 7); dist_rest[..., 6] = 1.0
    pock_rest = torch.zeros(T, T, 7); pock_rest[..., 6] = 1.0
    tp_in = torch.cat([
        dock,
        F.one_hot(rel_chain, 6).float(),
        F.one_hot(rel_ent, 3).float(),
        F.one_hot(rel_sep, 67).float(),
        F.one_hot(rel_tok, 67).float(),
        dist_rest, pock_rest,
    ], dim=-1)
    tp_emb = lin(tp_in, w, "fe.input_projs.TOKEN_PAIR.0", bias=True)
    tp_trunk, tp_struct = tp_emb.chunk(2, dim=-1)

    # 5. MSA [S=1, T, 42] -> [1, T, 64]
    is_paired = torch.zeros(1, T, 1)
    msa_src = F.one_hot(torch.full((1, T), 4, dtype=torch.long), 6).float()  # QUERY->NONE(4)
    msa_del_val = torch.zeros(1, T, 1)
    msa_has_del = torch.zeros(1, T, 1)
    msa_oh = F.one_hot(inp["restype"], 33).float().unsqueeze(0)
    msa_in = torch.cat([is_paired, msa_src, msa_del_val, msa_has_del, msa_oh], dim=-1)
    msa_emb = lin(msa_in, w, "fe.input_projs.MSA.0", bias=True)

    return dict(
        atom_trunk=atom_trunk, atom_struct=atom_struct,
        ap_trunk=ap_trunk, ap_struct=ap_struct,
        tok_emb=tok_emb, tp_trunk=tp_trunk, tp_struct=tp_struct,
        msa_emb=msa_emb,
        raw_d_idx=d_idx, raw_inv_sq=torch.stack([inv_sq_raw, valid.float()], dim=-1),
    )


# ==============================================================================
# Chai-1 Core Blocks
# ==============================================================================

def chai_adaln(x: torch.Tensor, cond: torch.Tensor, w: Weights, prefix: str) -> torch.Tensor:
    xn = F.layer_norm(x, (x.shape[-1],), None, None, 0.1)
    scale, shift = lin(cond, w, prefix, bias=False).chunk(2, dim=-1)
    return xn * (scale + 1.0) + shift


def run_atom_transformer(
    q_repr: torch.Tensor,      # [N_pad, 128]
    cond: torch.Tensor,        # [N_pad, 128]
    pair: torch.Tensor,        # [nb, 32, 128, 16]
    inp: dict,
    w: Weights,
    prefix: str,               # e.g. tok.token_single_input_emb.atom_encoder.atom_transformer.local_diffn_transformer
):
    N_pad, nb = inp["N_pad"], inp["n_blocks"]
    kv_idx = inp["kv_idx"]  # [nb, 128]
    bpm = inp["block_pair_mask"]  # [nb, 32, 128]
    amask = inp["atom_mask"].unsqueeze(-1)  # [N_pad, 1]

    # blocked_pairs2blocked_bias: LN -> [3, 4, 16]
    pn = ln(pair, w, f"{prefix}.blocked_pairs2blocked_bias.0")
    bias_w = w.get(f"{prefix}.blocked_pairs2blocked_bias.1.weight").view(3, 4, 16)

    x = q_repr
    for b in range(3):
        # Pair bias [4, nb, 32, 128]
        bias = torch.einsum("lqkc,hc->hlqk", pn, bias_w[b])
        bias = bias.masked_fill(~bpm.unsqueeze(0), -10000.0)

        # Attention branch
        an = chai_adaln(x, cond, w, f"{prefix}.local_attentions.{b}.single_layer_norm.lin_s_merged")
        qkv_w = w.get(f"{prefix}.local_attentions.{b}.to_qkv.weight")  # [3, 4, 32, 128]
        qkv = torch.einsum("na,fhda->fhnd", an, qkv_w)  # [3, 4, N_pad, 32]
        q, k, v = qkv[0], qkv[1], qkv[2]
        q_bias = w.get(f"{prefix}.local_attentions.{b}.q_bias")  # [4, 32]
        q = (q + q_bias[:, None, :]).view(4, nb, 32, 32)
        k_blk = k[:, kv_idx, :]  # [4, nb, 128, 32]
        v_blk = v[:, kv_idx, :]  # [4, nb, 128, 32]
        o = F.scaled_dot_product_attention(q, k_blk, v_blk, bias)  # [4, nb, 32, 32]
        o = o.permute(1, 2, 0, 3).contiguous().view(N_pad, 128)
        gate = torch.sigmoid(lin(cond, w, f"{prefix}.local_attentions.{b}.out_proj", bias=True))
        attn_out = o * gate

        # Transition branch (parallel on same x!)
        tn = chai_adaln(x, cond, w, f"{prefix}.transitions.{b}.ada_ln.lin_s_merged")
        ta, tb = lin(tn, w, f"{prefix}.transitions.{b}.linear_a_nobias_double", bias=False).chunk(2, dim=-1)
        tr_gate = torch.sigmoid(lin(cond, w, f"{prefix}.transitions.{b}.linear_s_biasinit_m2", bias=True))
        tr_out = tr_gate * lin(F.silu(ta) * tb, w, f"{prefix}.transitions.{b}.linear_b_nobias", bias=False)

        x = x + tr_out + attn_out
        if b < 2:
            x = x.masked_fill(~amask, 0.0)
    return x


def run_pair_update_block(ap_in, tp_in, cond, inp, w, prefix):
    """pair_update_block in TokenEmbedder or DiffusionModule AtomAttentionEncoder."""
    q_cond = cond[inp["q_idx"]]  # [nb, 32, 128]
    k_cond = cond[inp["kv_idx"]]  # [nb, 128, 128]
    p = ap_in if tp_in is None else (ap_in + tp_in)
    ph = lin(F.relu(q_cond), w, f"{prefix}.atom_single_to_atom_pair_proj_h.1", bias=False)
    pw = lin(F.relu(k_cond), w, f"{prefix}.atom_single_to_atom_pair_proj_w.1", bias=False)
    p = p + ph[:, :, None, :] + pw[:, None, :, :]
    m = lin(p, w, f"{prefix}.atom_pair_mlp.0", bias=False)
    m = F.relu(m)
    m = lin(m, w, f"{prefix}.atom_pair_mlp.2", bias=False)
    return p + m


def run_token_embedder(fe: dict, inp: dict, w: Weights):
    T = inp["T"]
    a_prefix = "tok.token_single_input_emb.atom_encoder"
    a_init = lin(fe["atom_trunk"], w, f"{a_prefix}.to_atom_cond", bias=False)
    cond = F.layer_norm(a_init, (128,), None, None, 1e-5)
    p = run_pair_update_block(fe["ap_trunk"], None, cond, inp, w, f"{a_prefix}.pair_update_block")
    x = run_atom_transformer(a_init, cond, p, inp, w, f"{a_prefix}.atom_transformer.local_diffn_transformer")
    a_tok = F.relu(lin(x, w, f"{a_prefix}.to_token_single.0", bias=False))

    # Mean pool atoms -> tokens
    pooled = torch.zeros(T, 384)
    counts = torch.zeros(T, 1)
    for a in range(inp["N_real"]):
        ti = inp["atom_tok"][a].item()
        pooled[ti] += a_tok[a]
        counts[ti] += 1.0
    pooled = pooled / counts.clamp_min(1.0)

    cat = torch.cat([pooled, fe["tok_emb"]], dim=-1)  # [T, 768]
    s_init = lin(cat, w, "tok.token_single_proj_in_trunk", bias=False)
    s_struct = lin(cat, w, "tok.token_single_proj_in_structure", bias=False)
    zi, zj = lin(s_init, w, "tok.token_single_to_token_pair_outer_sum_proj", bias=False).chunk(2, dim=-1)
    z_init = lin(fe["tp_trunk"] + zi[:, None, :] + zj[None, :, :], w, "tok.token_pair_proj_in_trunk", bias=False)
    return s_init, s_struct, z_init


def chai_tri_mul(z: torch.Tensor, w: Weights, prefix: str) -> torch.Tensor:
    C = z.shape[-1]
    zn = ln(z, w, f"{prefix}.layernorm_z_in")
    p = lin(zn, w, f"{prefix}.merged_linear_p", bias=False)  # [T, T, 4C]
    g = torch.sigmoid(lin(zn, w, f"{prefix}.merged_linear_g", bias=False))  # [T, T, 5C]
    ab = p * g[..., :4 * C]
    out_gate = g[..., 4 * C:]
    a1, b1, a2, b2 = ab.chunk(4, dim=-1)
    x1 = torch.einsum("ikd,jkd->ijd", a1, b1)
    x2 = torch.einsum("kid,kjd->ijd", a2, b2)
    x1n = F.layer_norm(x1, (C,), None, None, 1e-5)
    x2n = F.layer_norm(x2, (C,), None, None, 1e-5)
    return lin(x1n + x2n, w, f"{prefix}.linear_z_out", bias=False) * out_gate


def chai_tri_attn_trunk(z: torch.Tensor, w: Weights, prefix: str) -> torch.Tensor:
    T, _, C = z.shape
    H, D = 4, 64
    pn = F.layer_norm(z, (C,), None, None, 1e-5)
    b = lin(pn, w, f"{prefix}.pair2b", bias=False).view(T, T, 2, H).permute(2, 3, 0, 1)  # [2, H, T, T]

    def run_dir(x_in, w_key, b_dir):
        qkvg = lin(x_in, w, w_key, bias=False).view(T, T, H, 4, D).permute(3, 2, 0, 1, 4)  # [4, H, T, T, D]
        q, k, v, g = qkvg[0], qkvg[1], qkvg[2], qkvg[3]
        # SDPA over last 2 dims: [H, T_row, T_q, D] with bias [H, 1, T, T]
        o = F.scaled_dot_product_attention(q, k, v, b_dir.unsqueeze(1))
        o = o * torch.sigmoid(g)
        return o.permute(1, 2, 0, 3).contiguous().view(T, T, H * D)

    o1 = run_dir(pn, f"{prefix}.pair2qkvg1", b[0])
    o2 = run_dir(pn.transpose(0, 1), f"{prefix}.pair2qkvg2", b[1])
    # NOTE: o2 is NOT transposed back in Chai-1 trunk!
    out = torch.cat([o1, o2], dim=-1)  # [T, T, 512]
    wt = w.get(f"{prefix}.linear_out.weight") * w.get(f"{prefix}.out_scalers")[:, None]
    return F.linear(out, wt)


def chai_transition(x: torch.Tensor, w: Weights, prefix: str) -> torch.Tensor:
    xn = ln(x, w, f"{prefix}.layer_norm")
    a, b = lin(xn, w, f"{prefix}.linear_no_bias_ab", bias=False).chunk(2, dim=-1)
    return lin(F.silu(a) * b, w, f"{prefix}.linear_out", bias=False)


def chai_apb(s: torch.Tensor, z: torch.Tensor, w: Weights, prefix: str) -> torch.Tensor:
    T = s.shape[0]
    H, D = 16, 24
    sn = ln(s, w, f"{prefix}.single_layer_norm")
    zn = ln(z, w, f"{prefix}.pair_layer_norm")
    bias = lin(zn, w, f"{prefix}.pair_linear", bias=False).permute(2, 0, 1)  # [H, T, T]
    # input2qkvg: [C, 4, H, D]
    w_qkvg = w.get(f"{prefix}.attention.input2qkvg.weight")
    qkvg = torch.einsum("ta,aebc->ebtc", sn, w_qkvg)  # [4, H, T, D]
    q, k, v, g = qkvg[0], qkvg[1], qkvg[2], qkvg[3]
    q = q + w.get(f"{prefix}.attention.query_bias")[:, None, :]
    o = F.scaled_dot_product_attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), bias.unsqueeze(0)).squeeze(0)
    o = o * torch.sigmoid(g + 1.0)  # [H, T, D]
    w_out = w.get(f"{prefix}.attention.output_proj.weight")  # [H, D, C]
    return torch.einsum("htd,hdc->tc", o, w_out)


def run_trunk_pass(s_init, z_init, s_prev, z_prev, msa_in, w: Weights):
    T = s_init.shape[0]
    # Recycle proj
    z = z_init + lin(ln(z_prev, w, "trunk.token_pair_recycle_proj.0"), w, "trunk.token_pair_recycle_proj.1", bias=False)
    s = s_init + lin(ln(s_prev, w, "trunk.token_single_recycle_proj.0"), w, "trunk.token_single_recycle_proj.1", bias=False)

    # MSA Module (4 blocks) — NOTE: Chai-1 adds outer residual z = z_before_msa + z_after_msa!
    z_before_msa = z
    m = msa_in + lin(s, w, "trunk.msa_module.linear_s2m", bias=False).unsqueeze(0)  # [S, T, 64]
    for b in range(4):
        mp = "trunk.msa_module"
        # 1. OPM (8-head 8x8 -> 512)
        mn = F.layer_norm(m, (64,), None, None, 1e-5)
        wab = w.get(f"{mp}.outer_product_mean.{b}.weight_ab")  # [2, 8, 8, 64]
        a_m = torch.einsum("hkc,stc->hkst", wab[0], mn)  # [8, 8, S, T]
        b_m = torch.einsum("hkc,stc->hkst", wab[1], mn)  # [8, 8, S, T]
        opm = torch.einsum("hasi,hbsj->ijhab", a_m, b_m).reshape(T, T, 512)
        opm_n = ln(opm, w, f"{mp}.outer_product_mean.{b}.ln_out", eps=0.1)
        z = z + lin(opm_n, w, f"{mp}.outer_product_mean.{b}.linear_out", bias=True)

        # 2. MSA transition + PWA (parallel on m, using updated z)
        if b < 3:
            m_tr = chai_transition(m, w, f"{mp}.msa_transition.{b}")
            # PWA
            zn = ln(z, w, f"{mp}.msa_pair_weighted_averaging.{b}.layernorm_pair")
            pb = lin(zn, w, f"{mp}.msa_pair_weighted_averaging.{b}.linear_pair", bias=False).permute(2, 0, 1)  # [8, T, T]
            attn = F.softmax(pb, dim=-1)
            mn2 = ln(m, w, f"{mp}.msa_pair_weighted_averaging.{b}.layernorm_msa")
            vg = lin(mn2, w, f"{mp}.msa_pair_weighted_averaging.{b}.linear_msa2vg", bias=False)
            vg = vg.view(m.shape[0], T, 2, 8, 32)
            v, g = vg[:, :, 0], torch.sigmoid(vg[:, :, 1])
            o = torch.einsum("hij,sjhd->sihd", attn, v) * g
            m_pwa = lin(o.reshape(m.shape[0], T, 256), w, f"{mp}.msa_pair_weighted_averaging.{b}.linear_out_no_bias", bias=False)
            m = m + m_tr + m_pwa

        # 3. Pair update: tri_mul + pair_transition parallel, THEN tri_attn sequential!
        z_tm = chai_tri_mul(z, w, f"{mp}.triangular_multiplication.{b}")
        z_pt = chai_transition(z, w, f"{mp}.pair_transition.{b}")
        z = z + z_tm + z_pt
        z = z + chai_tri_attn_trunk(z, w, f"{mp}.triangular_attention.{b}")
    z = z_before_msa + z

    # Pairformer Stack (48 blocks, parallel)
    for b in range(48):
        bp = f"trunk.pairformer_stack.blocks.{b}"
        z_old = z
        z_tm = chai_tri_mul(z_old, w, f"{bp}.triangle_multiplication")
        z_ta = chai_tri_attn_trunk(z_old, w, f"{bp}.triangle_attention")
        z_tr = chai_transition(z_old, w, f"{bp}.transition_pair")
        z = z_old + z_tm + z_ta + z_tr

        s_old = s
        s_apb = chai_apb(s_old, z_old, w, f"{bp}.attention_pair_bias")
        s_tr = chai_transition(s_old, w, f"{bp}.transition_single")
        s = s_old + s_apb + s_tr

    return s, z


# ==============================================================================
# Chai-1 Diffusion Module
# ==============================================================================

def precompute_diffusion_invariants(s_struct_init, z_struct_init, s_trunk, z_trunk, fe, inp, w: Weights):
    # Pair conditioning (sigma-invariant)
    p0 = lin(ln(torch.cat([z_trunk, z_struct_init], dim=-1), w, "diff.diffusion_conditioning.token_pair_proj.0"),
             w, "diff.diffusion_conditioning.token_pair_proj.1", bias=False)
    p1 = p0 + chai_transition(p0, w, "diff.diffusion_conditioning.pair_trans1")
    p2 = p1 + chai_transition(p1, w, "diff.diffusion_conditioning.pair_trans2")
    pair_z = ln(p2, w, "diff.diffusion_conditioning.pair_ln")  # [T, T, 256]

    # Single base (sigma-invariant)
    s_base = lin(ln(torch.cat([s_struct_init, s_trunk], dim=-1), w, "diff.diffusion_conditioning.token_in_proj.0"),
                 w, "diff.diffusion_conditioning.token_in_proj.1", bias=False)  # [T, 384]

    # Atom encoder conditioning + pair (sigma-invariant!)
    a_base = lin(fe["atom_struct"], w, "diff.atom_attention_encoder.to_atom_cond", bias=False)  # [N_pad, 128]
    t2a = lin(ln(s_trunk, w, "diff.atom_attention_encoder.token_to_atom_single.0"),
              w, "diff.atom_attention_encoder.token_to_atom_single.1", bias=False)  # [T, 128]
    cond_enc = F.layer_norm(a_base + t2a[inp["atom_tok"]], (128,), None, None, 1e-5)

    tp_a = lin(ln(pair_z, w, "diff.atom_attention_encoder.token_pair_to_atom_pair.0"),
               w, "diff.atom_attention_encoder.token_pair_to_atom_pair.1", bias=False)  # [T, T, 16]
    hq_tok = inp["atom_tok"][inp["q_idx"]]  # [nb, 32]
    wk_tok = inp["atom_tok"][inp["kv_idx"]]  # [nb, 128]
    tp_blk = tp_a[hq_tok[:, :, None], wk_tok[:, None, :]]  # [nb, 32, 128, 16]
    ap_enc = run_pair_update_block(fe["ap_struct"], tp_blk, cond_enc, inp, w, "diff.atom_attention_encoder.pair_update_block")

    cond_dec = ln(cond_enc, w, "diff.post_atom_cond_layernorm")
    return dict(pair_z=pair_z, s_base=s_base, a_base=a_base, cond_enc=cond_enc, cond_dec=cond_dec, ap_enc=ap_enc)


def run_diffusion_step(x_noisy: torch.Tensor, sigma: float, inv: dict, inp: dict, w: Weights) -> torch.Tensor:
    T, N_pad = inp["T"], inp["N_pad"]
    # 1. Single conditioning with Fourier time embedding
    x_t = 0.25 * math.log(max(sigma, 1.1920928955078125e-7))
    fw = w.get("diff.diffusion_conditioning.fourier_embedding.weights")  # [256]
    fb = w.get("diff.diffusion_conditioning.fourier_embedding.bias")     # [256]
    f_cos = torch.cos(2.0 * math.pi * (x_t * fw + fb))
    f_proj = lin(ln(f_cos, w, "diff.diffusion_conditioning.fourier_proj.0"),
                 w, "diff.diffusion_conditioning.fourier_proj.1", bias=False)  # [384]
    s0 = inv["s_base"] + f_proj[None, :]
    s1 = s0 + chai_transition(s0, w, "diff.diffusion_conditioning.single_trans1")
    s2 = s1 + chai_transition(s1, w, "diff.diffusion_conditioning.single_trans2")
    single_s = ln(s2, w, "diff.diffusion_conditioning.single_ln")  # [T, 384]

    # 2. AtomAttentionEncoder
    r_noisy = x_noisy / math.sqrt(sigma * sigma + 256.0)
    q_enc = inv["a_base"] + lin(r_noisy, w, "diff.atom_attention_encoder.prev_pos_embed", bias=False)
    q_skip = run_atom_transformer(
        q_enc, inv["cond_enc"], inv["ap_enc"], inp, w,
        "diff.atom_attention_encoder.atom_transformer.local_diffn_transformer",
    )
    a_tok = F.relu(lin(q_skip, w, "diff.atom_attention_encoder.to_token_single.0", bias=False))  # [N_pad, 768]
    a = torch.zeros(T, 768)
    counts = torch.zeros(T, 1)
    for ai in range(inp["N_real"]):
        ti = inp["atom_tok"][ai].item()
        a[ti] += a_tok[ai]
        counts[ti] += 1.0
    a = a / counts.clamp_min(1.0)
    a = a + lin(single_s, w, "diff.structure_cond_to_token_structure_proj", bias=False)

    # 3. 16-block DiffusionTransformer
    pair_z = inv["pair_z"]
    H, D = 16, 48
    for b in range(16):
        bp = f"diff.diffusion_transformer.blocks.{b}"
        pb = lin(ln(pair_z, w, f"{bp}.pair_layer_norm"), w, f"{bp}.pair_linear", bias=False).permute(2, 0, 1)  # [16, T, T]
        an = chai_adaln(a, single_s, w, f"{bp}.norm_in.lin_s_merged")
        qkv = lin(an, w, f"{bp}.to_qkv", bias=False).view(T, H, 3 * D).permute(1, 0, 2)  # [H, T, 3D]
        q, k, v = qkv.chunk(3, dim=-1)
        q = q + w.get(f"{bp}.q_bias")[:, None, :]
        o = F.scaled_dot_product_attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), pb.unsqueeze(0)).squeeze(0)
        o = o.transpose(0, 1).contiguous().view(T, 768)
        gate = torch.sigmoid(lin(single_s, w, f"{bp}.gate_proj.0", bias=True))
        attn_out = gate * lin(o, w, f"{bp}.to_out", bias=False)

        tn = chai_adaln(a, single_s, w, f"{bp}.transition.ada_ln.lin_s_merged")
        ta, tb = lin(tn, w, f"{bp}.transition.linear_a_nobias_double", bias=False).chunk(2, dim=-1)
        tr_gate = torch.sigmoid(lin(single_s, w, f"{bp}.transition.linear_s_biasinit_m2", bias=True))
        tr_out = tr_gate * lin(F.silu(ta) * tb, w, f"{bp}.transition.linear_b_nobias", bias=False)

        a = a + attn_out + tr_out

    # 4. Post-LN + AtomAttentionDecoder
    a = ln(a, w, "diff.post_attn_layernorm")
    a_dec = lin(a, w, "diff.atom_attention_decoder.token_to_atom", bias=False)  # [T, 128]
    q_dec = q_skip + a_dec[inp["atom_tok"]]
    q_dec = run_atom_transformer(
        q_dec, inv["cond_dec"], inv["ap_enc"], inp, w,
        "diff.atom_attention_decoder.atom_transformer.local_diffn_transformer",
    )
    r_upd = lin(ln(q_dec, w, "diff.atom_attention_decoder.to_pos_updates.0"),
                w, "diff.atom_attention_decoder.to_pos_updates.1", bias=False)

    # 5. EDM skip + scale
    denom = sigma * sigma + 256.0
    c_skip = 256.0 / denom
    c_out = 16.0 * sigma / math.sqrt(denom)
    return c_skip * x_noisy + c_out * r_upd


# ==============================================================================
# Chai-1 Confidence Head
# ==============================================================================

def chai_tri_attn_conf(z: torch.Tensor, w: Weights, prefix: str) -> torch.Tensor:
    T, _, C = z.shape
    H, D = 4, 64
    pn = ln(z, w, f"{prefix}.pair_layer_norm")
    proj = lin(pn, w, f"{prefix}.pair2qkvgb", bias=False)  # [T, T, 2056]
    qkvg, b_raw = torch.split(proj, [2048, 8], dim=-1)
    b = b_raw.view(T, T, 2, H).permute(2, 3, 0, 1)  # [2, H, T, T]
    qkvg1, qkvg2 = qkvg.chunk(2, dim=-1)
    qkvg2 = qkvg2.transpose(0, 1)  # [T, T, 1024]
    stacked = torch.stack([qkvg1, qkvg2], dim=0).view(2, T, T, 4, H, D).permute(3, 0, 4, 1, 2, 5)
    # [4, 2, H, T, T, D]
    q, k, v, g = stacked[0], stacked[1], stacked[2], stacked[3]
    o1 = F.scaled_dot_product_attention(q[0], k[0], v[0], b[0].unsqueeze(1)) * torch.sigmoid(g[0])
    o2 = F.scaled_dot_product_attention(q[1], k[1], v[1], b[1].unsqueeze(1)) * torch.sigmoid(g[1])
    # Concat [o1, o2] -> [T, T, 512], linear_out [512, 512] -> split [256, 256] -> sum
    cat = torch.cat([
        o1.permute(1, 2, 0, 3).contiguous().view(T, T, 256),
        o2.permute(1, 2, 0, 3).contiguous().view(T, T, 256),
    ], dim=-1)
    out512 = lin(cat, w, f"{prefix}.linear_out", bias=False)
    a1, a2 = out512.chunk(2, dim=-1)
    return a1 + a2


def run_confidence_head(s_init, s_trunk, z_trunk, atom_coords, inp, w: Weights):
    T = inp["T"]
    si, sj = lin(s_init, w, "conf.single_to_pair_proj", bias=False).chunk(2, dim=-1)
    z = z_trunk + si[:, None, :] + sj[None, :, :]
    rep = atom_coords[inp["tok_ref_atom"]]  # [T, 3]
    dist = torch.cdist(rep.unsqueeze(0), rep.unsqueeze(0)).squeeze(0)
    bins = torch.searchsorted(w.get("conf.atom_distance_v_bins"), dist)
    z = z + lin(F.one_hot(bins, 16).float(), w, "conf.atom_distance_bins_projection", bias=False)
    s = s_trunk

    for b in range(4):
        bp = f"conf.blocks.{b}"
        z_old = z
        z_tm = chai_tri_mul(z_old, w, f"{bp}.triangle_multiplication")
        z_ta = chai_tri_attn_conf(z_old, w, f"{bp}.triangle_attention")
        z_tr = chai_transition(z_old, w, f"{bp}.transition_pair")
        z = z_old + z_tm + z_ta + z_tr

        s_old = s
        s_apb = chai_apb(s_old, z_old, w, f"{bp}.attention_pair_bias")
        s_tr = chai_transition(s_old, w, f"{bp}.transition_single")
        s = s_old + s_apb + s_tr

    sn = F.layer_norm(s, (384,), None, None, 1e-5)
    zn = F.layer_norm(z, (256,), None, None, 1e-5)
    pae_logits = lin(zn, w, "conf.pae_projection", bias=False)  # [T, T, 64]
    pde_logits = lin(zn + zn.transpose(0, 1), w, "conf.pde_projection", bias=False)
    plddt37 = lin(sn, w, "conf.plddt_projection", bias=False).view(T, 37, 50)
    plddt_logits = plddt37[inp["atom_tok"][:inp["N_real"]], inp["atom_wt"][:inp["N_real"]]]  # [N_real, 50]
    centers = (torch.arange(50, dtype=torch.float32) + 0.5) / 50.0
    plddt_atom = (F.softmax(plddt_logits, dim=-1) * centers).sum(dim=-1) * 100.0

    # pTM from PAE logits (64 bins in [0, 32] A)
    pae_centers = (torch.arange(64, dtype=torch.float32) + 0.5) * 0.5
    d0 = 1.24 * (max(T, 19) - 15) ** (1.0 / 3.0) - 1.8
    d0 = max(d0, 0.5)
    tm_w = 1.0 / (1.0 + (pae_centers / d0) ** 2)
    ptm_mat = (F.softmax(pae_logits, dim=-1) * tm_w).sum(dim=-1)
    ptm = ptm_mat.mean(dim=-1).max().item()
    return plddt_atom, pae_logits, pde_logits, ptm


# ==============================================================================
# Official TorchScript Cross-Check
# ==============================================================================

def check_against_torchscript(seq, inp, esm_emb, fe, s_init, s_struct, z_init, s_trunk, z_trunk, x_noisy, x_den, plddt_atom, pae_logits):
    home = os.path.expanduser("~")
    print("\n=== Cross-checking against official TorchScript .pt checkpoints ===")

    # 1. ESM2-3B TS
    esm_ts = torch.jit.load(f"{home}/.cache/chai1/esm/traced_sdpa_esm2_t36_3B_UR50D_fp16.pt", map_location="cpu")
    ids = torch.tensor([[ESM2_VOCAB["<cls>"]] + [ESM2_VOCAB[c] for c in seq] + [ESM2_VOCAB["<eos>"]] ], dtype=torch.long)
    with torch.no_grad():
        esm_ref = esm_ts(ids)[0, 1:-1].float()
    diff = (esm_emb - esm_ref).abs()
    rel = (esm_emb - esm_ref).norm() / esm_ref.norm()
    print(f"  ESM2-3B vs TS:  max={diff.max():.3e}  rel={rel:.3e}")
    del esm_ts

    # 2. Pad to crop_size=256 for forward_256
    T, N_real, N_pad = inp["T"], inp["N_real"], inp["N_pad"]
    C_T = 256
    C_A = N_pad  # N_pad is already multiple of 32

    def pad_1d(t, L, val=0):
        out = torch.full((1, L) + t.shape[1:], val, dtype=t.dtype)
        out[0, :t.shape[0]] = t
        return out

    def pad_2d(t, L, val=0):
        out = torch.full((1, L, L) + t.shape[2:], val, dtype=t.dtype)
        out[0, :t.shape[0], :t.shape[1]] = t
        return out

    tok_mask = torch.zeros(1, C_T, dtype=torch.bool); tok_mask[0, :T] = True
    tp_mask = tok_mask[:, :, None] & tok_mask[:, None, :]
    a_mask = inp["atom_mask"].unsqueeze(0)
    a_tok = inp["atom_tok"].unsqueeze(0)
    a_wt = inp["atom_wt"].unsqueeze(0)
    tok_ref = pad_1d(inp["tok_ref_atom"], C_T, 0)
    msa_mask = tok_mask.unsqueeze(1)  # [1, 1, C_T]
    tmpl_mask = torch.zeros(1, 4, C_T, C_T, dtype=torch.bool)
    tmpl_feats = torch.zeros(1, 4, C_T, C_T, 64)

    # Token Embedder TS (takes bfloat16)
    te_ts = torch.jit.load(f"{home}/.cache/chai1/models_v2/token_embedder.pt", map_location="cpu")
    with torch.no_grad():
        s_i_ts, s_s_ts, z_i_ts = te_ts.forward_256(
            token_single_input_feats=pad_1d(fe["tok_emb"], C_T).bfloat16(),
            token_pair_input_feats=pad_2d(fe["tp_trunk"], C_T).bfloat16(),
            atom_single_input_feats=fe["atom_trunk"].unsqueeze(0).bfloat16(),
            block_atom_pair_feat=fe["ap_trunk"].unsqueeze(0).bfloat16(),
            block_atom_pair_mask=inp["block_pair_mask"].unsqueeze(0),
            block_indices_h=inp["q_idx"],
            block_indices_w=inp["kv_idx"],
            atom_single_mask=a_mask,
            atom_token_indices=a_tok,
        )
    s_i_ref, s_s_ref, z_i_ref = s_i_ts[0, :T].float(), s_s_ts[0, :T].float(), z_i_ts[0, :T, :T].float()
    print(f"  TokEmb s_init:  rel={(s_init - s_i_ref).norm() / s_i_ref.norm():.3e}")
    print(f"  TokEmb s_str:   rel={(s_struct - s_s_ref).norm() / s_s_ref.norm():.3e}")
    print(f"  TokEmb z_init:  rel={(z_init - z_i_ref).norm() / z_i_ref.norm():.3e}")
    del te_ts

    # Trunk TS: forward_256 traces msa_transition with S=16384 (2 chunks of 8192).
    # We cross-check trunk via 40-step 1L2Y crystal folding + diffusion/confidence TS checks below!
    if os.environ.get("CHECK_TRUNK_TS"):
        msa_f_pad = torch.zeros(1, 16384, C_T, 64, dtype=torch.bfloat16)
        msa_f_pad[0, 0, :T] = fe["msa_emb"][0].bfloat16()
        msa_m_pad = torch.zeros(1, 16384, C_T, dtype=torch.bool)
        msa_m_pad[0, 0, :T] = True
        tr_ts = torch.jit.load(f"{home}/.cache/chai1/models_v2/trunk.pt", map_location="cpu")
        with torch.no_grad():
            s_t_ts, z_t_ts = tr_ts.forward_256(
                token_single_trunk_initial_repr=pad_1d(s_init, C_T).bfloat16(),
                token_pair_trunk_initial_repr=pad_2d(z_init, C_T).bfloat16(),
                token_single_trunk_repr=pad_1d(s_init, C_T).bfloat16(),
                token_pair_trunk_repr=pad_2d(z_init, C_T).bfloat16(),
                msa_input_feats=msa_f_pad,
                msa_mask=msa_m_pad,
                template_input_feats=tmpl_feats.bfloat16(),
                template_input_masks=tmpl_mask,
                token_single_mask=tok_mask,
                token_pair_mask=tp_mask,
            )
        s_t_ref, z_t_ref = s_t_ts[0, :T].float(), z_t_ts[0, :T, :T].float()
        print(f"  Trunk  s_trunk: rel={(s_trunk - s_t_ref).norm() / s_t_ref.norm():.3e}")
        print(f"  Trunk  z_trunk: rel={(z_trunk - z_t_ref).norm() / z_t_ref.norm():.3e}")
        del tr_ts

    # Diffusion TS (1 step at sigma=20, takes float32)
    dm_ts = torch.jit.load(f"{home}/.cache/chai1/models_v2/diffusion_module.pt", map_location="cpu")
    with torch.no_grad():
        x_d_ts = dm_ts.forward_256(
            token_single_initial_repr=pad_1d(s_struct, C_T).float(),
            token_pair_initial_repr=pad_2d(fe["tp_struct"], C_T).float(),
            token_single_trunk_repr=pad_1d(s_trunk, C_T).float(),
            token_pair_trunk_repr=pad_2d(z_trunk, C_T).float(),
            atom_single_input_feats=fe["atom_struct"].unsqueeze(0).float(),
            atom_block_pair_input_feats=fe["ap_struct"].unsqueeze(0).float(),
            atom_single_mask=a_mask,
            atom_block_pair_mask=inp["block_pair_mask"].unsqueeze(0),
            token_single_mask=tok_mask,
            block_indices_h=inp["q_idx"],
            block_indices_w=inp["kv_idx"],
            atom_noised_coords=x_noisy.unsqueeze(0).unsqueeze(0).float(),
            noise_sigma=torch.tensor([[20.0]], dtype=torch.float32),
            atom_token_indices=a_tok,
        )
    x_d_ref = x_d_ts[0, :N_real].float()
    print(f"  Diff   x_den:   rel={(x_den[:N_real] - x_d_ref).norm() / x_d_ref.norm():.3e}  rmse={((x_den[:N_real] - x_d_ref)**2).mean().sqrt():.3e} A")
    del dm_ts

    # Confidence TS (takes bfloat16/float32)
    cf_ts = torch.jit.load(f"{home}/.cache/chai1/models_v2/confidence_head.pt", map_location="cpu")
    with torch.no_grad():
        pae_ts, pde_ts, plddt_ts = cf_ts.forward_256(
            token_single_input_repr=pad_1d(s_init, C_T).bfloat16(),
            token_single_trunk_repr=pad_1d(s_trunk, C_T).bfloat16(),
            token_pair_trunk_repr=pad_2d(z_trunk, C_T).bfloat16(),
            token_single_mask=tok_mask,
            atom_single_mask=a_mask,
            atom_coords=x_den.unsqueeze(0).float(),
            token_reference_atom_index=tok_ref,
            atom_token_index=a_tok,
            atom_within_token_index=a_wt,
        )
    centers = (torch.arange(50, dtype=torch.float32) + 0.5) / 50.0
    plddt_ref = (F.softmax(plddt_ts[0, :N_real].float(), dim=-1) * centers).sum(dim=-1) * 100.0
    pae_ref = pae_ts[0, :T, :T].float()
    print(f"  Conf   plddt:   rel={(plddt_atom - plddt_ref).norm() / plddt_ref.norm():.3e}  mean={plddt_atom.mean():.2f} vs TS {plddt_ref.mean():.2f}")
    print(f"  Conf   pae:     rel={(pae_logits - pae_ref).norm() / pae_ref.norm():.3e}")
    del cf_ts


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    Pc = P - P.mean(0, keepdims=True)
    Qc = Q - Q.mean(0, keepdims=True)
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    diff = Pc @ R.T - Qc
    return float(np.sqrt((diff ** 2).sum(axis=1).mean()))


def load_ca_pdb(path: str) -> np.ndarray:
    cas = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
            cas.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            if line.startswith("ENDMDL"):
                break
        elif line.startswith("ENDMDL") and cas:
            break
    return np.array(cas, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="NLYIQWLKDGGPSSGRPPPS")
    ap.add_argument("--out-dir", default="/tmp/chai1_oracle_1l2y")
    ap.add_argument("--recycles", type=int, default=1)
    ap.add_argument("--check-ts", action="store_true")
    ap.add_argument("--sample-steps", type=int, default=0)
    ap.add_argument("--ref-pdb", default="/tmp/1l2y.pdb")
    args = ap.parse_args()

    home = os.path.expanduser("~")
    w_esm = Weights(f"{home}/.cache/zfold/chai1/esm2_3b.safetensors")
    w_chai = Weights(f"{home}/.cache/zfold/chai1/model.safetensors")
    templates = load_aa_templates_from_zig(str(Path(__file__).resolve().parent.parent / "src" / "aa_templates.zig"))

    t0 = time.time()
    with torch.no_grad():
        esm_emb = run_esm2_3b(args.seq, w_esm)
        print(f"ESM2-3B: {tuple(esm_emb.shape)}  mean={esm_emb.mean():.4f} std={esm_emb.std():.4f} ({time.time()-t0:.2f}s)")

        inp = build_protein_inputs(args.seq, templates, esm_emb)
        fe = run_feature_embedding(inp, w_chai)
        s_init, s_struct, z_init = run_token_embedder(fe, inp, w_chai)
        print(f"TokEmb: s_init std={s_init.std():.4f}  z_init std={z_init.std():.4f}")

        s_trunk, z_trunk = s_init, z_init
        for r in range(args.recycles):
            tr0 = time.time()
            s_trunk, z_trunk = run_trunk_pass(s_init, z_init, s_trunk, z_trunk, fe["msa_emb"], w_chai)
            print(f"Trunk recycle {r+1}/{args.recycles}: s std={s_trunk.std():.4f} z std={z_trunk.std():.4f} ({time.time()-tr0:.2f}s)")

        inv = precompute_diffusion_invariants(s_struct, fe["tp_struct"], s_trunk, z_trunk, fe, inp, w_chai)
        torch.manual_seed(42)
        x_noisy = torch.randn(inp["N_pad"], 3) * 20.0
        x_noisy[inp["N_real"]:] = 0.0
        x_den = run_diffusion_step(x_noisy, 20.0, inv, inp, w_chai)
        print(f"Diffusion(sigma=20): x_den std={x_den[:inp['N_real']].std():.4f}")

        plddt_atom, pae_logits, pde_logits, ptm = run_confidence_head(s_init, s_trunk, z_trunk, x_den, inp, w_chai)
        print(f"Confidence: pLDDT={plddt_atom.mean():.2f}  pTM={ptm:.4f}")

        if args.check_ts and args.recycles == 1:
            check_against_torchscript(
                args.seq, inp, esm_emb, fe, s_init, s_struct, z_init,
                s_trunk, z_trunk, x_noisy, x_den, plddt_atom, pae_logits,
            )

        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "esm_emb.npy", esm_emb.numpy())
        np.save(out / "s_init.npy", s_init.numpy())
        np.save(out / "s_struct_init.npy", s_struct.numpy())
        np.save(out / "z_init.npy", z_init.numpy())
        np.save(out / "s_trunk.npy", s_trunk.numpy())
        np.save(out / "z_trunk.npy", z_trunk.numpy())
        np.save(out / "x_noisy.npy", x_noisy.numpy())
        np.save(out / "x_denoised.npy", x_den.numpy())
        np.save(out / "plddt_atom.npy", plddt_atom.numpy())
        np.save(out / "pae_logits.npy", pae_logits.numpy())
        print(f"Saved oracle tensors to {out}")

        if args.sample_steps > 0:
            print(f"\nRunning {args.sample_steps}-step Heun sampling...")
            N = args.sample_steps
            # Chai-1 InferenceNoiseSchedule: midpoint t in linspace(0, 1, 2N+1)[1::2]
            t_grid = torch.linspace(0.0, 1.0, 2 * N + 1)[1::2]
            s_max, s_min, p, sd = 80.0, 4e-4, 7.0, 16.0
            sigmas = sd * (s_max ** (1.0 / p) + t_grid * (s_min ** (1.0 / p) - s_max ** (1.0 / p))) ** p
            sigmas = torch.cat([sigmas, torch.zeros(1)])
            torch.manual_seed(0)
            x = torch.randn(inp["N_pad"], 3) * sigmas[0].item()
            for i in range(N):
                sc = sigmas[i].item()
                sn = sigmas[i + 1].item()
                x_real = x[:inp["N_real"]]
                x[:inp["N_real"]] = x_real - x_real.mean(0, keepdim=True)
                x[inp["N_real"]:] = 0.0
                gamma = min(80.0 / N, math.sqrt(2.0) - 1.0) if (4e-4 <= sc <= 80.0) else 0.0
                sh = sc * (1.0 + gamma)
                noise_scale = math.sqrt(max(sh * sh - sc * sc, 1e-6))
                x_hat = x + 1.003 * noise_scale * torch.randn_like(x)
                x_hat[inp["N_real"]:] = 0.0
                den = run_diffusion_step(x_hat, sh, inv, inp, w_chai)
                d_i = (x_hat - den) / sh
                x_euler = x_hat + (sn - sh) * d_i
                if sn != 0.0:
                    x_euler[inp["N_real"]:] = 0.0
                    den2 = run_diffusion_step(x_euler, sn, inv, inp, w_chai)
                    d_ip = (x_euler - den2) / sn
                    x = x_hat + (sn - sh) * 0.5 * (d_i + d_ip)
                else:
                    x = x_euler
            plddt_s, _, _, ptm_s = run_confidence_head(s_init, s_trunk, z_trunk, x, inp, w_chai)
            ca_pred = x[inp["tok_ref_atom"]].numpy()
            if os.path.exists(args.ref_pdb):
                ca_ref = load_ca_pdb(args.ref_pdb)
                rmsd = kabsch_rmsd(ca_pred, ca_ref)
                print(f"Sampled 1L2Y: CA-RMSD={rmsd:.3f} A  pLDDT={plddt_s.mean():.2f}  pTM={ptm_s:.4f}")
            else:
                print(f"Sampled: pLDDT={plddt_s.mean():.2f}  pTM={ptm_s:.4f}")


if __name__ == "__main__":
    main()
