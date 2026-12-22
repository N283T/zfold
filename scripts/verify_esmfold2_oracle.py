#!/usr/bin/env python3
"""Independent PyTorch CPU FP32 oracle for Biohub ESMFold2 (Experimental-Fast).

Loads:
  - ~/.cache/simplefold2/esmc-6b (Biohub ESMC-6B, 80 layers, d=2560)
  - ~/.cache/zfold/esmfold2/model.safetensors (Biohub ESMFold2-Experimental-Fast)

Runs exact upstream forward math (matching evolutionaryscale/esm experimental.py & layers.py),
evaluates CA-RMSD against an optional reference crystal PDB, and dumps stage-by-stage FP32
oracle tensors for bit-accurate zfold Metal verification.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

# Reuse canonical protein constants directly from /tmp/ef2_src/protein_utils.py if present,
# or embed the exact tables below so this script is completely standalone.
PROTEIN_RESIDUE_TO_RES_TYPE = {
    "ALA": 2, "ARG": 3, "ASN": 4, "ASP": 5, "CYS": 6,
    "GLN": 7, "GLU": 8, "GLY": 9, "HIS": 10, "ILE": 11,
    "LEU": 12, "LYS": 13, "MET": 14, "PHE": 15, "PRO": 16,
    "SER": 17, "THR": 18, "TRP": 19, "TYR": 20, "VAL": 21,
}
PROTEIN_1TO3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
    "X": "UNK",
}
ESM_VOCAB = {
    "L": 4, "A": 5, "G": 6, "V": 7, "S": 8, "E": 9, "R": 10,
    "T": 11, "I": 12, "D": 13, "P": 14, "K": 15, "Q": 16, "N": 17,
    "F": 18, "Y": 19, "M": 20, "H": 21, "W": 22, "C": 23, "X": 3,
}
PROTEIN_HEAVY_ATOMS = {
    "ALA": ["N", "CA", "C", "O", "CB"],
    "ARG": ["N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"],
    "ASN": ["N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"],
    "ASP": ["N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"],
    "CYS": ["N", "CA", "C", "O", "CB", "SG"],
    "GLN": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"],
    "GLU": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"],
    "GLY": ["N", "CA", "C", "O"],
    "HIS": ["N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"],
    "ILE": ["N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"],
    "LEU": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"],
    "LYS": ["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"],
    "MET": ["N", "CA", "C", "O", "CB", "CG", "SD", "CE"],
    "PHE": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "PRO": ["N", "CA", "C", "O", "CB", "CG", "CD"],
    "SER": ["N", "CA", "C", "O", "CB", "OG"],
    "THR": ["N", "CA", "C", "O", "CB", "OG1", "CG2"],
    "TRP": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    "TYR": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"],
    "VAL": ["N", "CA", "C", "O", "CB", "CG1", "CG2"],
    "UNK": ["N", "CA", "C", "O"],
}
PROTEIN_CHARGED_ATOMS = {("LYS", "NZ"): 1, ("ARG", "NH2"): 1, ("HIS", "ND1"): 1}
ELEM_Z = {"C": 6, "N": 7, "O": 8, "S": 16}

# Load PROTEIN_REF_POS from /tmp/ef2_src/protein_utils.py or fallback
sys.path.insert(0, "/tmp/ef2_src")
from protein_utils import PROTEIN_REF_POS  # noqa: E402


def encode_atom_name(name: str) -> list[int]:
    padded = name.ljust(4)[:4]
    return [ord(c) - 32 if c != " " else 0 for c in padded]


def load_sharded_safetensors(dir_path: str) -> dict[str, torch.Tensor]:
    idx_path = os.path.join(dir_path, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path) as f:
            idx = json.load(f)
        files = sorted(set(idx["weight_map"].values()))
        tensors: dict[str, torch.Tensor] = {}
        for fn in files:
            tensors.update(load_file(os.path.join(dir_path, fn), device="cpu"))
        return tensors
    single = os.path.join(dir_path, "model.safetensors")
    return load_file(single, device="cpu")


def run_esmc_chain(esmc_w: dict[str, torch.Tensor], seq: str) -> torch.Tensor:
    """Run ESMC-6B on a single chain in FP32.
    Returns hidden states [L_seq, 81, 2560]:
      slot 0    = raw embedding before block 0
      slot 1..79 = outputs after blocks 0..78
      slot 80   = final_norm(output after block 79)
    """
    n_layers = 80
    d_model = 2560
    n_heads = 40
    head_dim = 64
    inv_res_scale = 1.0 / math.sqrt(n_layers / 36.0)

    ids = [0] + [ESM_VOCAB.get(c, 3) for c in seq] + [2]
    L = len(ids)
    embed_w = esmc_w["esmc.embed.weight"].float()
    x = embed_w[torch.tensor(ids, dtype=torch.long)]  # [L, 2560]

    # RoPE
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / head_dim))
    pos = torch.arange(L, dtype=torch.float32)[:, None]
    ang = pos * inv_freq[None, :]
    cos = torch.cat([ang.cos(), ang.cos()], dim=-1)[:, None, :]  # [L, 1, 64]
    sin = torch.cat([ang.sin(), ang.sin()], dim=-1)[:, None, :]

    def apply_rope(t: torch.Tensor) -> torch.Tensor:
        t1, t2 = t.chunk(2, dim=-1)
        rot = torch.cat([-t2, t1], dim=-1)
        return t * cos + rot * sin

    states = []
    for bi in range(n_layers):
        # ESMFold2 / EsmcModel saves input to block bi at slot bi!
        states.append(x[1 : 1 + len(seq)].clone())
        p = f"esmc.transformer.blocks.{bi}"
        h = F.layer_norm(
            x, (d_model,),
            esmc_w[f"{p}.attn.layernorm_qkv.layer_norm_weight"].float(),
            esmc_w[f"{p}.attn.layernorm_qkv.layer_norm_bias"].float(),
            1e-5,
        )
        qkv = F.linear(h, esmc_w[f"{p}.attn.layernorm_qkv.weight"].float())
        q, k, v = qkv.chunk(3, dim=-1)
        q = F.layer_norm(q, (d_model,), esmc_w[f"{p}.attn.q_ln.weight"].float(), None, 1e-5)
        k = F.layer_norm(k, (d_model,), esmc_w[f"{p}.attn.k_ln.weight"].float(), None, 1e-5)
        q = apply_rope(q.view(L, n_heads, head_dim)).transpose(0, 1).unsqueeze(0)
        k = apply_rope(k.view(L, n_heads, head_dim)).transpose(0, 1).unsqueeze(0)
        v = v.view(L, n_heads, head_dim).transpose(0, 1).unsqueeze(0)
        attn = F.scaled_dot_product_attention(q, k, v)[0].transpose(0, 1).reshape(L, d_model)
        x = x + F.linear(attn, esmc_w[f"{p}.attn.out_proj.weight"].float()) * inv_res_scale

        h = F.layer_norm(
            x, (d_model,),
            esmc_w[f"{p}.ffn.layer_norm_weight"].float(),
            esmc_w[f"{p}.ffn.layer_norm_bias"].float(),
            1e-5,
        )
        fc1 = F.linear(h, esmc_w[f"{p}.ffn.fc1_weight"].float())
        a, b = fc1.chunk(2, dim=-1)
        x = x + F.linear(F.silu(a) * b, esmc_w[f"{p}.ffn.fc2_weight"].float()) * inv_res_scale

    final_x = F.layer_norm(x, (d_model,), esmc_w["esmc.transformer.norm.weight"].float(), None, 1e-5)
    states.append(final_x[1 : 1 + len(seq)].clone())
    return torch.stack(states, dim=1)  # [L_seq, 81, 2560]


def prepare_multichain_protein(chains: list[str]) -> dict[str, torch.Tensor]:
    L = sum(len(s) for s in chains)
    atom_records = []
    res_type_vals = []
    residue_index_vals = []
    asym_id_vals = []
    entity_id_vals = []
    sym_id_vals = []
    distogram_rep = []

    seen_entities: dict[str, tuple[int, int]] = {}
    atom_cursor = 0
    tok_cursor = 0
    for ci, seq in enumerate(chains):
        if seq not in seen_entities:
            ent = len(seen_entities)
            seen_entities[seq] = (ent, 0)
            sym = 0
        else:
            ent, cnt = seen_entities[seq]
            sym = cnt + 1
            seen_entities[seq] = (ent, sym)
        for ri, ch in enumerate(seq):
            res3 = PROTEIN_1TO3.get(ch, "UNK")
            atoms = PROTEIN_HEAVY_ATOMS[res3]
            start = atom_cursor
            for name in atoms:
                atom_records.append((
                    tok_cursor,
                    name,
                    ELEM_Z[name[0]],
                    PROTEIN_CHARGED_ATOMS.get((res3, name), 0),
                    PROTEIN_REF_POS[res3][name],
                ))
                atom_cursor += 1
            rep = "CB" if "CB" in atoms else "CA"
            distogram_rep.append(start + atoms.index(rep))
            res_type_vals.append(PROTEIN_RESIDUE_TO_RES_TYPE.get(res3, 22))
            residue_index_vals.append(ri)
            asym_id_vals.append(ci)
            entity_id_vals.append(ent)
            sym_id_vals.append(sym)
            tok_cursor += 1

    n_real = len(atom_records)
    n_atoms = ((n_real + 31) // 32) * 32

    ref_pos = torch.zeros(n_atoms, 3, dtype=torch.float32)
    ref_element = torch.zeros(n_atoms, dtype=torch.long)
    ref_charge = torch.zeros(n_atoms, dtype=torch.float32)
    ref_atom_name_chars = torch.zeros(n_atoms, 4, dtype=torch.long)
    ref_space_uid = torch.zeros(n_atoms, dtype=torch.long)
    atom_mask = torch.zeros(n_atoms, dtype=torch.float32)
    atom_to_token = torch.zeros(n_atoms, dtype=torch.long)

    for i, (t_idx, name, elem, chg, pos) in enumerate(atom_records):
        ref_pos[i] = torch.tensor(pos, dtype=torch.float32)
        ref_element[i] = elem
        ref_charge[i] = float(chg)
        ref_atom_name_chars[i] = torch.tensor(encode_atom_name(name), dtype=torch.long)
        ref_space_uid[i] = t_idx
        atom_mask[i] = 1.0
        atom_to_token[i] = t_idx

    return {
        "L": L,
        "A": n_atoms,
        "A_real": n_real,
        "token_index": torch.arange(L, dtype=torch.long),
        "residue_index": torch.tensor(residue_index_vals, dtype=torch.long),
        "asym_id": torch.tensor(asym_id_vals, dtype=torch.long),
        "entity_id": torch.tensor(entity_id_vals, dtype=torch.long),
        "sym_id": torch.tensor(sym_id_vals, dtype=torch.long),
        "res_type": torch.tensor(res_type_vals, dtype=torch.long),
        "distogram_atom_idx": torch.tensor(distogram_rep, dtype=torch.long),
        "ref_pos": ref_pos,
        "ref_element": ref_element,
        "ref_charge": ref_charge,
        "ref_atom_name_chars": ref_atom_name_chars,
        "ref_space_uid": ref_space_uid,
        "atom_mask": atom_mask,
        "atom_to_token": atom_to_token,
    }


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],))


def build_3d_rope(ref_pos: torch.Tensor, ref_space_uid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # n_spatial_per_axis=2, base=20; n_uid_pairs=10, base=10000; head_dim=32 -> half_dim=16
    spatial_inv = 1.0 / (20.0 ** (torch.arange(2, dtype=torch.float32) / 2.0))
    uid_inv = 1.0 / (10000.0 ** (torch.arange(10, dtype=torch.float32) / 10.0))
    sp = (ref_pos[:, :, None] * spatial_inv[None, None, :]).reshape(-1, 6)
    uid = ref_space_uid.float()[:, None] * uid_inv[None, :]
    freqs = torch.cat([sp, uid], dim=-1)  # [A, 16]
    # Upstream casts cos/sin to bfloat16
    cos = freqs.cos().to(torch.bfloat16).float()
    sin = freqs.sin().to(torch.bfloat16).float()
    return cos, sin


def apply_3d_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [A, H, 32], cos/sin: [A, 16]
    c = cos[:, None, :]
    s = sin[:, None, :]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def swa_atom_transformer(
    w: dict[str, torch.Tensor],
    prefix: str,
    x: torch.Tensor,
    c: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    atom_mask: torch.Tensor,
    n_blocks: int = 3,
    half_window: int = 64,
) -> torch.Tensor:
    A = x.shape[0]
    valid = atom_mask > 0.5
    rank = torch.cumsum(valid.long(), dim=0) - 1
    within = (rank[:, None] - rank[None, :]).abs() <= half_window
    allowed = within & valid[None, :] & valid[:, None]
    allowed = allowed | torch.eye(A, dtype=torch.bool)
    c_silu = F.silu(c)

    for b in range(n_blocks):
        bp = f"{prefix}.blocks.{b}"
        mod = F.linear(c_silu, w[f"{bp}.adaln_modulation.1.weight"])
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod.chunk(6, dim=-1)

        # Attention
        h = rms_norm(x) * (1.0 + scale_a) + shift_a
        qkv = F.linear(h, w[f"{bp}.attn.Wqkv.weight"]).view(A, 3, 4, 32)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q = apply_3d_rope(rms_norm(q), cos, sin)
        k = apply_3d_rope(rms_norm(k), cos, sin)
        # Upstream casts q, k, v to bfloat16 for SDPA!
        q_bf = q.to(torch.bfloat16)
        k_bf = k.to(torch.bfloat16)
        v_bf = v.to(torch.bfloat16)
        out = F.scaled_dot_product_attention(
            q_bf.transpose(0, 1).unsqueeze(0),
            k_bf.transpose(0, 1).unsqueeze(0),
            v_bf.transpose(0, 1).unsqueeze(0),
            attn_mask=allowed[None, None, :, :],
            scale=32.0 ** -0.5,
        )[0].transpose(0, 1).float()
        out = out * valid[:, None, None].float()
        out = out.reshape(A, 128) * torch.sigmoid(F.linear(h, w[f"{bp}.attn.gate_proj.weight"]))
        out = F.linear(out, w[f"{bp}.attn.out_proj.weight"])
        x = x + gate_a * out

        # FFN
        h = rms_norm(x) * (1.0 + scale_f) + shift_f
        u1, u2 = F.linear(h, w[f"{bp}.ffn.w_up.weight"]).chunk(2, dim=-1)
        ffn_out = F.linear(F.silu(u1) * u2, w[f"{bp}.ffn.w_down.weight"])
        x = x + gate_f * ffn_out

    return x


def build_atom_feats(feat: dict[str, torch.Tensor]) -> torch.Tensor:
    A = feat["A"]
    m = feat["atom_mask"]
    elem_oh = F.one_hot(feat["ref_element"], 128).float() * m[:, None]
    chars_oh = F.one_hot(feat["ref_atom_name_chars"], 64).float() * m[:, None, None]
    return torch.cat(
        [
            feat["ref_pos"],
            feat["ref_charge"][:, None],
            m[:, None],
            elem_oh,
            chars_oh.reshape(A, 256),
        ],
        dim=-1,
    )  # [A, 389]


def scatter_mean_atoms(q_to_a: torch.Tensor, atom_to_token: torch.Tensor, atom_mask: torch.Tensor, T: int) -> torch.Tensor:
    D = q_to_a.shape[-1]
    out = torch.zeros(T, D, dtype=torch.float32)
    cnt = torch.zeros(T, 1, dtype=torch.float32)
    m = atom_mask[:, None]
    out.index_add_(0, atom_to_token, q_to_a * m)
    cnt.index_add_(0, atom_to_token, m)
    return out / cnt.clamp(min=1e-9)


def rel_pos_encode(w: dict[str, torch.Tensor], feat: dict[str, torch.Tensor]) -> torch.Tensor:
    ri = feat["residue_index"]
    ti = feat["token_index"]
    asym = feat["asym_id"]
    sym = feat["sym_id"]
    ent = feat["entity_id"]
    rb, cb = 32, 2
    same_chain = asym[:, None] == asym[None, :]
    same_res = ri[:, None] == ri[None, :]
    same_ent = ent[:, None] == ent[None, :]

    d_res = torch.where(same_chain, (ri[:, None] - ri[None, :] + rb).clamp(0, 2 * rb), 2 * rb + 1)
    d_tok = torch.where(same_chain & same_res, (ti[:, None] - ti[None, :] + rb).clamp(0, 2 * rb), 2 * rb + 1)
    d_ch = torch.where(same_chain, 2 * cb + 1, (sym[:, None] - sym[None, :] + cb).clamp(0, 2 * cb))

    feats = torch.cat(
        [
            F.one_hot(d_res, 2 * rb + 2).float(),
            F.one_hot(d_tok, 2 * rb + 2).float(),
            same_ent.float().unsqueeze(-1),
            F.one_hot(d_ch, 2 * cb + 2).float(),
        ],
        dim=-1,
    )  # [T, T, 139]
    return F.linear(feats, w["rel_pos.embed.weight"])


def tri_mul(w: dict[str, torch.Tensor], prefix: str, z: torch.Tensor, outgoing: bool) -> torch.Tensor:
    e = f"{prefix}._engine"
    C = z.shape[-1]
    x = F.layer_norm(z, (C,), w[f"{e}.norm_start.weight"], w[f"{e}.norm_start.bias"], 1e-5)
    bundled = F.linear(x, w[f"{e}.proj_bundle.weight"])
    sig, gate_logits = bundled.split(2 * C, dim=-1)
    routed = sig * torch.sigmoid(gate_logits)
    a, b = routed.chunk(2, dim=-1)
    if outgoing:
        c = torch.einsum("ikd,jkd->ijd", a, b)
    else:
        c = torch.einsum("kid,kjd->ijd", a, b)
    c = F.layer_norm(c, (C,), w[f"{e}.norm_mix.weight"], w[f"{e}.norm_mix.bias"], 1e-5)
    c = F.linear(c, w[f"{e}.proj_emit.weight"])
    g = torch.sigmoid(F.linear(x, w[f"{e}.proj_gate.weight"]))
    return c * g


def pair_transition(w: dict[str, torch.Tensor], prefix: str, z: torch.Tensor) -> torch.Tensor:
    C = z.shape[-1]
    x = F.layer_norm(z, (C,), w[f"{prefix}.norm.weight"], w[f"{prefix}.norm.bias"], 1e-5)
    x1, x2 = F.linear(x, w[f"{prefix}.ffn.w12.weight"]).chunk(2, dim=-1)
    return F.linear(F.silu(x1) * x2, w[f"{prefix}.ffn.w3.weight"])


def run_trunk_blocks(w: dict[str, torch.Tensor], prefix: str, z: torch.Tensor, n_layers: int) -> torch.Tensor:
    for b in range(n_layers):
        bp = f"{prefix}.blocks.{b}"
        z = z + tri_mul(w, f"{bp}.tri_mul_out", z, outgoing=True)
        z = z + tri_mul(w, f"{bp}.tri_mul_in", z, outgoing=False)
        z = z + pair_transition(w, f"{bp}.pair_transition", z)
    return z


def transition_layer(w: dict[str, torch.Tensor], prefix: str, x: torch.Tensor) -> torch.Tensor:
    C = x.shape[-1]
    h = F.layer_norm(x, (C,), w[f"{prefix}.norm.weight"], w[f"{prefix}.norm.bias"], 1e-5)
    a = F.linear(h, w[f"{prefix}.a_proj.weight"])
    b = F.linear(h, w[f"{prefix}.b_proj.weight"])
    return F.linear(F.silu(a) * b, w[f"{prefix}.out_proj.weight"])


def ada_ln(w: dict[str, torch.Tensor], prefix: str, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    C = a.shape[-1]
    a_n = F.layer_norm(a, (C,), None, None, 1e-5)
    s_n = F.layer_norm(s, (C,), w[f"{prefix}.s_scale"], None, 1e-5)
    g = torch.sigmoid(F.linear(s_n, w[f"{prefix}.s_gate.weight"], w[f"{prefix}.s_gate.bias"]))
    sh = F.linear(s_n, w[f"{prefix}.s_shift.weight"])
    return g * a_n + sh


def prepare_diffusion_pair(w: dict[str, torch.Tensor], z_trunk: torch.Tensor, rel_pos: torch.Tensor) -> list[torch.Tensor]:
    dm = "structure_head.diffusion_module"
    z = torch.cat([z_trunk, rel_pos], dim=-1)
    z = F.layer_norm(z, (512,), w[f"{dm}.conditioning.z_input_norm.weight"], w[f"{dm}.conditioning.z_input_norm.bias"], 1e-5)
    z = F.linear(z, w[f"{dm}.conditioning.z_proj.weight"])
    for l in range(2):
        z = z + transition_layer(w, f"{dm}.conditioning.z_transitions.{l}", z)
    biases = []
    for b in range(12):
        ap = f"{dm}.token_transformer.attn_blocks.{b}"
        zn = F.layer_norm(z, (256,), w[f"{ap}.pair_norm.weight"], w[f"{ap}.pair_norm.bias"], 1e-5)
        pb = F.linear(zn, w[f"{ap}.pair_bias_proj.weight"])  # [T, T, 16]
        biases.append(pb.permute(2, 0, 1).contiguous())  # [16, T, T]
    return biases


def diffusion_denoise(
    w: dict[str, torch.Tensor],
    x_noisy: torch.Tensor,
    t_hat: float,
    s_inputs: torch.Tensor,
    pair_biases: list[torch.Tensor],
    c0_diff: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    feat: dict[str, torch.Tensor],
    sigma: float = 16.0,
) -> torch.Tensor:
    dm = "structure_head.diffusion_module"
    T = feat["L"]
    A = feat["A"]

    # Step conditioning
    s = F.layer_norm(s_inputs, (451,), w[f"{dm}.conditioning.s_input_norm.weight"], w[f"{dm}.conditioning.s_input_norm.bias"], 1e-5)
    s = F.linear(s, w[f"{dm}.conditioning.s_proj.weight"])
    t_noise = 0.25 * math.log(max(t_hat / sigma, 1e-20))
    fourier = torch.cos(2.0 * math.pi * (t_noise * w[f"{dm}.conditioning.fourier.w"] + w[f"{dm}.conditioning.fourier.b"]))
    n = F.layer_norm(fourier, (256,), w[f"{dm}.conditioning.noise_norm.weight"], w[f"{dm}.conditioning.noise_norm.bias"], 1e-5)
    n = F.linear(n, w[f"{dm}.conditioning.noise_proj.weight"])
    s = s + n[None, :]
    for l in range(2):
        s = s + transition_layer(w, f"{dm}.conditioning.s_transitions.{l}", s)

    # Atom encoder
    denom = math.sqrt(t_hat * t_hat + sigma * sigma)
    r_noisy = x_noisy / denom
    r_in = torch.cat([r_noisy, torch.zeros_like(r_noisy)], dim=-1)  # [A, 6]
    q = c0_diff + F.linear(r_in, w[f"{dm}.atom_encoder.coords_linear.weight"])
    q = swa_atom_transformer(w, f"{dm}.atom_encoder.atom_transformer", q, c0_diff, cos, sin, feat["atom_mask"])
    q_skip = q
    a = scatter_mean_atoms(
        F.relu(F.linear(q, w[f"{dm}.atom_encoder.atom_to_token_linear.weight"])),
        feat["atom_to_token"],
        feat["atom_mask"],
        T,
    )

    # Add step s
    s_sn = F.layer_norm(s, (768,), w[f"{dm}.s_step_norm.weight"], w[f"{dm}.s_step_norm.bias"], 1e-5)
    a = a + F.linear(s_sn, w[f"{dm}.s_to_token.weight"])

    # 12 token transformer blocks
    for b in range(12):
        ap = f"{dm}.token_transformer.attn_blocks.{b}"
        tp = f"{dm}.token_transformer.transition_blocks.{b}"

        # AttentionPairBias
        x = ada_ln(w, f"{ap}.adaln", a, s)
        q_t = F.linear(x, w[f"{ap}.q_proj.weight"], w[f"{ap}.q_proj.bias"]).view(T, 16, 48).transpose(0, 1)
        kv_t = F.linear(x, w[f"{ap}.kv_proj.weight"])
        k_t, v_t = kv_t.chunk(2, dim=-1)
        k_t = k_t.view(T, 16, 48).transpose(0, 1)
        v_t = v_t.view(T, 16, 48).transpose(0, 1)
        g_t = torch.sigmoid(F.linear(x, w[f"{ap}.g_proj.weight"]))
        logits = torch.matmul(q_t, k_t.transpose(-1, -2)) * (48.0 ** -0.5) + pair_biases[b]
        attn = torch.softmax(logits, dim=-1)
        ctx = torch.matmul(attn, v_t).transpose(0, 1).reshape(T, 768) * g_t
        out = F.linear(ctx, w[f"{ap}.out_proj.weight"])
        out = torch.sigmoid(F.linear(s, w[f"{ap}.out_gate.weight"], w[f"{ap}.out_gate.bias"])) * out
        a = a + out

        # ConditionedTransitionBlock
        x = ada_ln(w, f"{tp}.adaln", a, s)
        sw_a, sw_b = F.linear(x, w[f"{tp}.lin_swish.weight"]).chunk(2, dim=-1)
        out = F.linear(F.silu(sw_a) * sw_b, w[f"{tp}.lin_out.weight"])
        out = torch.sigmoid(F.linear(s, w[f"{tp}.output_gate.weight"], w[f"{tp}.output_gate.bias"])) * out
        a = a + out

    # Token norm + atom decoder
    a = F.layer_norm(a, (768,), w[f"{dm}.token_norm.weight"], w[f"{dm}.token_norm.bias"], 1e-5)
    a_to_q = F.linear(a, w[f"{dm}.atom_decoder.token_to_atom_linear.weight"])[feat["atom_to_token"]]
    q = q_skip + a_to_q
    q = swa_atom_transformer(w, f"{dm}.atom_decoder.atom_transformer", q, c0_diff, cos, sin, feat["atom_mask"])
    q = F.layer_norm(q, (128,), w[f"{dm}.atom_decoder.norm.weight"], w[f"{dm}.atom_decoder.norm.bias"], 1e-5)
    r_update = F.linear(q, w[f"{dm}.atom_decoder.output_linear.weight"])

    s2 = sigma * sigma
    t2 = t_hat * t_hat
    return (s2 / (s2 + t2)) * x_noisy + (sigma * t_hat / math.sqrt(s2 + t2)) * r_update


def weighted_rigid_align(x: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    w = mask[:, None].double()
    x64 = x.double()
    t64 = target.double()
    wsum = w.sum().clamp(min=1e-8)
    cx = (x64 * w).sum(dim=0, keepdim=True) / wsum
    ct = (t64 * w).sum(dim=0, keepdim=True) / wsum
    xc = x64 - cx
    tc = t64 - ct
    cov = (tc * w).T @ xc
    U, _, Vh = torch.linalg.svd(cov)
    d = torch.linalg.det(U @ Vh)
    S = torch.diag(torch.tensor([1.0, 1.0, -1.0 if d < 0 else 1.0], dtype=torch.float64))
    R = U @ S @ Vh
    return (xc @ R.T + ct).float()


def random_rotation() -> torch.Tensor:
    q = torch.randn(4)
    scale = torch.sqrt((q * q).sum())
    if q[0] < 0:
        scale = -scale
    q = q / scale
    r, i, j, k = q.unbind()
    two_s = 2.0 / (q * q).sum()
    return torch.tensor(
        [
            [1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r)],
            [two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r)],
            [two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j)],
        ],
        dtype=torch.float32,
    )


def run_confidence(
    w: dict[str, torch.Tensor],
    s_inputs: torch.Tensor,
    z_trunk: torch.Tensor,
    rel_pos: torch.Tensor,
    coords: torch.Tensor,
    feat: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, float, float, float]:
    ch = "confidence_head"
    T = feat["L"]
    A = feat["A"]
    s_n = F.layer_norm(s_inputs, (451,), w[f"{ch}.s_inputs_norm.weight"], w[f"{ch}.s_inputs_norm.bias"], 1e-5)
    z = F.layer_norm(z_trunk, (256,), w[f"{ch}.z_norm.weight"], w[f"{ch}.z_norm.bias"], 1e-5)
    z = z + rel_pos
    z = z + F.linear(s_n, w[f"{ch}.s_to_z.weight"])[:, None, :]
    z = z + F.linear(s_n, w[f"{ch}.s_to_z_transpose.weight"])[None, :, :]
    p1 = F.linear(s_n, w[f"{ch}.s_to_z_prod_in1.weight"])
    p2 = F.linear(s_n, w[f"{ch}.s_to_z_prod_in2.weight"])
    z = z + F.linear(p1[:, None, :] * p2[None, :, :], w[f"{ch}.s_to_z_prod_out.weight"])

    rep = coords[feat["distogram_atom_idx"]]  # [T, 3]
    dist = torch.cdist(rep[None], rep[None], compute_mode="donot_use_mm_for_euclid_dist")[0]
    bins = (dist[:, :, None] > w[f"{ch}.boundaries"]).sum(dim=-1).long()
    z = z + w[f"{ch}.dist_bin_pairwise_embed.weight"][bins]

    z = z + run_trunk_blocks(w, f"{ch}.folding_trunk", z, n_layers=4)

    # Row attention pooling
    scores = F.linear(z, w[f"{ch}.row_attention_pooling.attn_proj.weight"]).squeeze(-1)  # [T, T]
    wts = F.softmax(scores, dim=-1)
    pooled = torch.einsum("ij,ijd->id", wts, z)
    single = F.linear(pooled, w[f"{ch}.row_attention_pooling.out_proj.weight"])  # [T, 384]

    # Per-atom pLDDT
    s_atom = F.layer_norm(single[feat["atom_to_token"]], (384,), w[f"{ch}.plddt_ln.weight"], w[f"{ch}.plddt_ln.bias"], 1e-5)
    a2t = feat["atom_to_token"].tolist()
    slots = []
    k = 0
    for a in range(A):
        if a > 0 and a2t[a] != a2t[a - 1]:
            k = 0
        slots.append(min(k, 22))
        k += 1
    slot_t = torch.tensor(slots, dtype=torch.long)
    plddt_w = w[f"{ch}.plddt_weight"][slot_t]  # [A, 384, 50]
    plddt_logits = torch.einsum("ac,acb->ab", s_atom, plddt_w)
    probs = F.softmax(plddt_logits, dim=-1)
    centers = (torch.arange(50, dtype=torch.float32) + 0.5) / 50.0
    plddt_atom = (probs * centers).sum(dim=-1)

    m = feat["atom_mask"]
    mean_plddt = float((plddt_atom * m).sum() / (m.sum() + 1e-5))

    # PAE / pTM / ipTM
    pae_logits = F.linear(z, w[f"{ch}.pae_head.weight"])  # [T, T, 64]
    pae_probs = F.softmax(pae_logits, dim=-1)
    bw = 32.0 / 64.0
    pae_centers = (torch.arange(64, dtype=torch.float32) + 0.5) * bw
    pae = (pae_probs * pae_centers).sum(dim=-1)

    d0 = 1.24 * (max(T, 19) - 15.0) ** (1.0 / 3.0) - 1.8
    tm_bin = 1.0 / (1.0 + (pae_centers / d0) ** 2)
    tm_exp = (pae_probs * tm_bin).sum(dim=-1)  # [T, T]
    ptm = float((tm_exp.sum(dim=-1) / (T + 1e-5)).max())
    asym = feat["asym_id"]
    inter = (asym[:, None] != asym[None, :]).float()
    iptm = float(((tm_exp * inter).sum(dim=-1) / (inter.sum(dim=-1) + 1e-5)).max()) if inter.sum() > 0 else 0.0
    return plddt_atom, pae, mean_plddt, ptm, iptm


def load_ca_from_pdb(path: str) -> np.ndarray:
    coords = []
    with open(path) as f:
        for line in f:
            if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
                if line[16] not in (" ", "A"):
                    continue
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.array(coords, dtype=np.float64)


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.linalg.det(U @ Vt)
    S = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = U @ S @ Vt
    diff = Pc @ R - Qc
    return float(np.sqrt((diff * diff).sum(axis=1).mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", required=True, help="Sequence(s), colon-separated for multimers")
    ap.add_argument("--esmc-dir", default=os.path.expanduser("~/.cache/simplefold2/esmc-6b"))
    ap.add_argument("--ef2-weights", default=os.path.expanduser("~/.cache/zfold/esmfold2/model.safetensors"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=14)
    ap.add_argument("--ref-pdb", default="")
    ap.add_argument("--dump-dir", default="")
    args = ap.parse_args()

    chains = args.sequence.split(":")
    feat = prepare_multichain_protein(chains)
    T, A, A_real = feat["L"], feat["A"], feat["A_real"]
    print(f"ESMFold2 oracle: T={T}, A={A} (real={A_real}), chains={len(chains)}")

    t0 = time.time()
    esmc_w = load_sharded_safetensors(args.esmc_dir)
    ef2_w = load_file(args.ef2_weights, device="cpu")
    print(f"Loaded weights in {time.time() - t0:.2f}s")

    # 1. ESMC-6B hidden states
    t0 = time.time()
    chain_hs = []
    cache: dict[str, torch.Tensor] = {}
    for s in chains:
        if s not in cache:
            cache[s] = run_esmc_chain(esmc_w, s)
        chain_hs.append(cache[s])
    lm_hidden = torch.cat(chain_hs, dim=0)  # [T, 81, 2560]
    del esmc_w
    print(f"ESMC-6B done in {time.time() - t0:.2f}s")

    # 2. LanguageModelShim
    t0 = time.time()
    ln_hs = F.layer_norm(
        lm_hidden, (2560,),
        ef2_w["language_model.base_z_linear.0.weight"],
        ef2_w["language_model.base_z_linear.0.bias"],
        1e-5,
    )
    proj_hs = F.linear(ln_hs, ef2_w["language_model.base_z_linear.1.weight"])  # [T, 81, 256]
    mix = F.softmax(ef2_w["language_model.base_z_combine"], dim=0)
    s_lm = torch.einsum("k,tkd->td", mix, proj_hs)
    s_lm = F.linear(
        s_lm,
        ef2_w["language_model.base_z_mlp.0.downproject.weight"],
        ef2_w["language_model.base_z_mlp.0.downproject.bias"],
    )
    pair_in = torch.cat([s_lm[:, None, :] * s_lm[None, :, :], s_lm[:, None, :] - s_lm[None, :, :]], dim=-1)
    h_p = F.gelu(F.linear(pair_in, ef2_w["language_model.base_z_mlp.0.output_mlp.0.weight"], ef2_w["language_model.base_z_mlp.0.output_mlp.0.bias"]))
    h_p = F.linear(h_p, ef2_w["language_model.base_z_mlp.0.output_mlp.2.weight"], ef2_w["language_model.base_z_mlp.0.output_mlp.2.bias"])
    lm_z = F.layer_norm(h_p, (256,), ef2_w["language_model.base_z_mlp.1.weight"], ef2_w["language_model.base_z_mlp.1.bias"], 1e-5)
    print(f"LM shim done in {time.time() - t0:.2f}s, lm_z norm={lm_z.norm():.4f}")

    # 3. InputsEmbedder
    t0 = time.time()
    atom_feats = build_atom_feats(feat)
    cos, sin = build_3d_rope(feat["ref_pos"], feat["ref_space_uid"])
    ie = "inputs_embedder.atom_attention_encoder"
    c0_ie = F.layer_norm(
        F.linear(atom_feats, ef2_w[f"{ie}.atom_linear.weight"]),
        (128,), ef2_w[f"{ie}.atom_norm.weight"], ef2_w[f"{ie}.atom_norm.bias"], 1e-5,
    )
    q_ie = swa_atom_transformer(ef2_w, f"{ie}.atom_transformer", c0_ie, c0_ie, cos, sin, feat["atom_mask"])
    a_ie = scatter_mean_atoms(
        F.relu(F.linear(q_ie, ef2_w[f"{ie}.atom_to_token_linear.weight"])),
        feat["atom_to_token"], feat["atom_mask"], T,
    )
    aa_oh = F.one_hot(feat["res_type"], 33).float()
    s_inputs = torch.cat([a_ie, aa_oh, torch.zeros(T, 34)], dim=-1)  # [T, 451]
    print(f"InputsEmbedder done in {time.time() - t0:.2f}s, s_inputs norm={s_inputs.norm():.4f}")

    # 4. z_init & FoldingTrunk (num_loops + 1 = 4 passes)
    t0 = time.time()
    rel_pos = rel_pos_encode(ef2_w, feat)
    z_init = (
        F.linear(s_inputs, ef2_w["z_init_1.weight"])[:, None, :]
        + F.linear(s_inputs, ef2_w["z_init_2.weight"])[None, :, :]
        + rel_pos
        + lm_z
    )
    z = torch.zeros_like(z_init)
    for loop in range(4):
        z_rec = F.layer_norm(z, (256,), ef2_w["pair_loop_proj.0.weight"], ef2_w["pair_loop_proj.0.bias"], 1e-5)
        z = z_init + F.linear(z_rec, ef2_w["pair_loop_proj.1.weight"])
        z = run_trunk_blocks(ef2_w, "folding_trunk", z, n_layers=24)
    z_trunk = z
    print(f"FoldingTrunk (4x24) done in {time.time() - t0:.2f}s, z_trunk norm={z_trunk.norm():.4f}")

    # 5. Diffusion prep + deterministic single-step oracle + full Karras sampling
    t0 = time.time()
    pair_biases = prepare_diffusion_pair(ef2_w, z_trunk, rel_pos)
    dm = "structure_head.diffusion_module"
    c0_diff = F.layer_norm(
        F.linear(atom_feats, ef2_w[f"{dm}.atom_encoder.atom_linear.weight"]),
        (128,), ef2_w[f"{dm}.atom_encoder.atom_norm.weight"], ef2_w[f"{dm}.atom_encoder.atom_norm.bias"], 1e-5,
    )

    torch.manual_seed(args.seed)
    x_noisy_test = torch.randn(A, 3, dtype=torch.float32) * 16.0
    t_hat_test = 20.0
    x_denoised_test = diffusion_denoise(
        ef2_w, x_noisy_test, t_hat_test, s_inputs, pair_biases, c0_diff, cos, sin, feat
    )
    print(f"Single denoise test: norm={x_denoised_test.norm():.4f}")

    # Full Karras sampling (s_max=160, s_min=0.0004, p=7, sigma=16, max_sigma=256)
    torch.manual_seed(args.seed)
    sigma_data = 16.0
    p = 7.0
    k = torch.arange(args.steps, dtype=torch.float32)
    base = (160.0 ** (1.0 / p)) + (k / (args.steps - 1)) * ((0.0004 ** (1.0 / p)) - (160.0 ** (1.0 / p)))
    sched = F.pad(sigma_data * base.pow(p), (0, 1), value=0.0)
    sched = sched[sched <= 256.0]
    sched = F.pad(sched, (1, 0), value=256.0)
    print(f"Karras schedule ({len(sched)-1} steps): {[round(float(v), 4) for v in sched]}")

    x = float(sched[0]) * torch.randn(A, 3, dtype=torch.float32)
    mask = feat["atom_mask"]
    for i in range(len(sched) - 1):
        sig_tm = float(sched[i])
        sig_t = float(sched[i + 1])
        gamma = 0.8 if sig_t > 1.0 else 0.0
        # Center + random rotation + translation
        mean = (x * mask[:, None]).sum(dim=0, keepdim=True) / mask.sum().clamp(min=1.0)
        x = (x - mean) @ random_rotation() + torch.randn(1, 3)
        t_hat = sig_tm * (1.0 + gamma)
        eps_std = 1.003 * math.sqrt(max(t_hat * t_hat - sig_tm * sig_tm, 0.0))
        x_noisy = x + eps_std * torch.randn_like(x)
        x_den = diffusion_denoise(ef2_w, x_noisy, t_hat, s_inputs, pair_biases, c0_diff, cos, sin, feat)
        x_noisy = weighted_rigid_align(x_noisy, x_den, mask)
        x = x_noisy + 1.5 * (sig_t - t_hat) * (x_noisy - x_den) / t_hat
    x_sample = x
    print(f"Sampling done in {time.time() - t0:.2f}s")

    # 6. Confidence head
    t0 = time.time()
    plddt_atom, pae, mean_plddt, ptm, iptm = run_confidence(ef2_w, s_inputs, z_trunk, rel_pos, x_sample, feat)
    print(f"Confidence done in {time.time() - t0:.2f}s: pLDDT={mean_plddt*100:.2f}, pTM={ptm:.4f}, ipTM={iptm:.4f}")

    if args.ref_pdb:
        # Extract CA indices (slot 1 of every residue)
        ca_idx = []
        a2t = feat["atom_to_token"].tolist()
        for t in range(T):
            first = a2t.index(t)
            ca_idx.append(first + 1)
        ca_pred = x_sample[ca_idx].numpy().astype(np.float64)
        ca_ref = load_ca_from_pdb(args.ref_pdb)
        n = min(len(ca_pred), len(ca_ref))
        rmsd = kabsch_rmsd(ca_pred[:n], ca_ref[:n])
        print(f"CA-RMSD vs {args.ref_pdb}: {rmsd:.3f} A (n={n})")

    if args.dump_dir:
        d = Path(args.dump_dir)
        d.mkdir(parents=True, exist_ok=True)
        lm_z.numpy().astype(np.float32).tofile(d / "lm_z.f32")
        s_inputs.numpy().astype(np.float32).tofile(d / "s_inputs.f32")
        z_init.numpy().astype(np.float32).tofile(d / "z_init.f32")
        z_trunk.numpy().astype(np.float32).tofile(d / "z_trunk.f32")
        x_noisy_test.numpy().astype(np.float32).tofile(d / "x_noisy_in.f32")
        x_denoised_test.numpy().astype(np.float32).tofile(d / "x_denoised_out.f32")
        x_sample.numpy().astype(np.float32).tofile(d / "x_sample.f32")
        plddt_atom.numpy().astype(np.float32).tofile(d / "plddt_atom.f32")
        pae.numpy().astype(np.float32).tofile(d / "pae.f32")
        (d / "metrics.txt").write_text(
            f"t_hat_test={t_hat_test}\nmean_plddt={mean_plddt:.8f}\nptm={ptm:.8f}\niptm={iptm:.8f}\n"
        )
        print(f"Dumped oracle tensors to {d}")


if __name__ == "__main__":
    main()
