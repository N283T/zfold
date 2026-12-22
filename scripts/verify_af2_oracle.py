#!/usr/bin/env python3
"""Independent PyTorch CPU FP32 oracle for AlphaFold 2 (monomer & multimer)
loading directly from biofold-jl/alphafold2 .safetensors weights.

Can both:
1. Run standalone folding on a sequence (or colon-separated multimer) and check RMSD vs PDB.
2. Dump stage-by-stage FP32 oracle tensors to verify zfold's Zig + Metal AF2 backend.
"""
import argparse
import json
import math
import os
import struct
import sys
import types
import numpy as np
import torch
import torch.nn.functional as F

RESTYPES = "ARNDCQEGHILKMFPSTWYV"
RESTYPE_ORDER = {c: i for i, c in enumerate(RESTYPES)}
ATOM37_NAMES = [
    "N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1", "SG",
    "CD", "CD1", "CD2", "ND1", "ND2", "OD1", "OD2", "SD", "CE", "CE1",
    "CE2", "CE3", "NE", "NE1", "NE2", "OE1", "OE2", "CH2", "NH1", "NH2",
    "OH", "CZ", "CZ2", "CZ3", "NZ", "OXT",
]
RESTYPE_3 = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK",
]


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for k, info in hdr.items():
            if k == "__metadata__":
                continue
            off0, off1 = info["data_offsets"]
            f.seek(base + off0)
            arr = np.frombuffer(f.read(off1 - off0), dtype=np.float32).copy()
            out[k] = torch.from_numpy(arr.reshape(info["shape"]))
    return out


def load_af2_constants():
    rc_path = "/tmp/af2_residue_constants.py"
    sys.modules["tree"] = types.ModuleType("tree")
    jax_mod = types.ModuleType("jax")
    jnp_mod = types.ModuleType("jax.numpy")
    jax_mod.numpy = jnp_mod
    jax_mod.tree = types.ModuleType("jax.tree")
    def _tmap(f, x):
        if isinstance(x, dict): return {k: _tmap(f, v) for k, v in x.items()}
        if isinstance(x, list): return [_tmap(f, v) for v in x]
        if isinstance(x, tuple): return tuple(_tmap(f, v) for v in x)
        return f(x)
    jax_mod.tree.map = _tmap
    sys.modules["jax"] = jax_mod
    sys.modules["jax.numpy"] = jnp_mod
    with open(rc_path) as f:
        src = f.read()
    ns = {}
    exec(src, ns)
    atom37_to_atom14 = np.zeros((21, 37), dtype=np.int64)
    atom37_mask = np.zeros((21, 37), dtype=np.float32)
    for i, r1 in enumerate(ns["restypes"]):
        r3 = ns["restype_1to3"][r1]
        for a14_idx, aname in enumerate(ns["restype_name_to_atom14_names"][r3]):
            if aname:
                a37_idx = ns["atom_order"][aname]
                atom37_to_atom14[i, a37_idx] = a14_idx
                atom37_mask[i, a37_idx] = 1.0
    return {
        "default_frame": torch.tensor(np.asarray(ns["restype_rigid_group_default_frame"], dtype=np.float32)),
        "atom14_to_rg": torch.tensor(np.asarray(ns["restype_atom14_to_rigid_group"], dtype=np.int64)),
        "atom14_mask": torch.tensor(np.asarray(ns["restype_atom14_mask"], dtype=np.float32)),
        "atom14_pos": torch.tensor(np.asarray(ns["restype_atom14_rigid_group_positions"], dtype=np.float32)),
        "atom37_to_atom14": torch.tensor(atom37_to_atom14),
        "atom37_mask": torch.tensor(atom37_mask),
    }


def ln(x, w, pfx):
    scale = w[f"{pfx}.scale"].reshape(-1)
    bias = w[f"{pfx}.bias"].reshape(-1)
    return F.layer_norm(x, (x.shape[-1],), scale, bias, eps=1e-5)


def lin(x, w, pfx, has_bias=True):
    wt = w[f"{pfx}.weight"]
    b = w[f"{pfx}.bias"] if (has_bias and f"{pfx}.bias" in w) else None
    return F.linear(x, wt, b)


def gated_mha(x, w, pfx, num_heads, bias_2d=None, mask=None):
    """Biofold-jl MHA: qkv.weight [3*H*D, C] where each H*D has D outer, H inner!
    gate.weight [H*D, C] and gate.bias [H*D] have D outer, H inner.
    out.weight [C, H*D] has D outer, H inner.
    x: [B, N, C], bias_2d: [B_or_1, H, N, N] or None, mask: [B, N] or None.
    """
    B, N, C = x.shape
    qkv = F.linear(x, w[f"{pfx}.qkv.weight"])  # [B, N, 3*W]
    W = qkv.shape[-1] // 3
    D = W // num_heads
    q, k, v = qkv.split(W, dim=-1)
    # Biofold-jl _prep_qkv: reshape(_qkv, head_dim, num_heads, 3) -> head_dim fastest -> C-order [H, D]
    q = q.view(B, N, num_heads, D).permute(0, 2, 1, 3)  # [B, H, N, D]
    k = k.view(B, N, num_heads, D).permute(0, 2, 1, 3)
    v = v.view(B, N, num_heads, D).permute(0, 2, 1, 3)

    scores = torch.matmul(q * (D ** -0.5), k.transpose(-1, -2))  # [B, H, N, N]
    if bias_2d is not None:
        scores = scores + bias_2d
    if mask is not None:
        scores = scores + (1.0 - mask[:, None, None, :]) * (-1e9)
    attn = F.softmax(scores, dim=-1)
    o = torch.matmul(attn, v)  # [B, H, N, D]
    # Back to [B, N, H, D] -> [B, N, W]
    o = o.permute(0, 2, 1, 3).reshape(B, N, W)
    g = torch.sigmoid(lin(x, w, f"{pfx}.gate"))
    o = o * g
    return lin(o, w, f"{pfx}.out")


def msa_row_attn(m, z, msa_mask, w, pfx, num_heads=8):
    # m: [S, L, C], z: [L, L, Cz], msa_mask: [S, L]
    mn = ln(m, w, f"{pfx}.layer_norm_in")
    zn = ln(z, w, f"{pfx}.layer_norm_z")
    b = F.linear(zn, w[f"{pfx}.linear_z.weight"])  # [L, L, H]
    b = b.permute(2, 0, 1).unsqueeze(0)  # [1, H, L, L]
    return m + gated_mha(mn, w, f"{pfx}.mha", num_heads, bias_2d=b, mask=msa_mask)


def msa_col_attn(m, msa_mask, w, pfx, num_heads=8):
    # Attend across S for each residue L
    mt = m.transpose(0, 1)  # [L, S, C]
    mn = ln(mt, w, f"{pfx}.layer_norm")
    mask_t = msa_mask.transpose(0, 1)  # [L, S]
    upd = gated_mha(mn, w, f"{pfx}.mha", num_heads, mask=mask_t)
    return m + upd.transpose(0, 1)


def msa_col_global_attn(m, msa_mask, w, pfx, num_heads=8):
    # m: [S, L, C], msa_mask: [S, L]
    S, L, C = m.shape
    mn = ln(m, w, f"{pfx}.layer_norm")  # [S, L, C]
    # q_avg: masked mean over S -> [L, C]
    m_sum = msa_mask.sum(dim=0, keepdim=False).unsqueeze(-1) + 1e-10  # [L, 1]
    q_avg = (mn * msa_mask.unsqueeze(-1)).sum(dim=0) / m_sum  # [L, C]
    q = F.linear(q_avg, w[f"{pfx}.linear_q.weight"])  # [L, H*D]
    W = q.shape[-1]
    D = W // num_heads
    q = q.view(L, num_heads, D) * (D ** -0.5)  # [L, H, D]
    k = F.linear(mn, w[f"{pfx}.linear_k.weight"]).transpose(0, 1)  # [L, S, D]
    v = F.linear(mn, w[f"{pfx}.linear_v.weight"]).transpose(0, 1)  # [L, S, D]
    scores = torch.matmul(q, k.transpose(-1, -2))  # [L, H, S]
    scores = scores + (1.0 - msa_mask.transpose(0, 1).unsqueeze(1)) * (-1e9)
    attn = F.softmax(scores, dim=-1)  # [L, H, S]
    o = torch.matmul(attn, v)  # [L, H, D]
    o = o.reshape(1, L, W)  # [1, L, W] with H outer, D inner
    g = torch.sigmoid(lin(mn, w, f"{pfx}.linear_g"))  # [S, L, W]
    out = lin(o * g, w, f"{pfx}.linear_o")  # [S, L, C]
    return m + out


def transition(x, w, pfx):
    xn = ln(x, w, f"{pfx}.layer_norm")
    h = F.relu(lin(xn, w, f"{pfx}.linear_1"))
    return x + lin(h, w, f"{pfx}.linear_2")


def outer_product_mean(m, msa_mask, w, pfx):
    # m: [S, L, C], msa_mask: [S, L]
    mn = ln(m, w, f"{pfx}.layer_norm")
    a = lin(mn, w, f"{pfx}.linear1") * msa_mask.unsqueeze(-1)  # [S, L, 32]
    b = lin(mn, w, f"{pfx}.linear2") * msa_mask.unsqueeze(-1)  # [S, L, 32]
    # outer: [L, L, 32, 32] -> flatten [L, L, 1024]
    outer = torch.einsum("sia,sjb->ijab", a, b).reshape(m.shape[1], m.shape[1], -1)
    norm = torch.einsum("si,sj->ij", msa_mask, msa_mask).unsqueeze(-1) + 1e-3
    # NOTE: AF2 divides (outer @ W + b) by (1e-3 + norm) OR outer/norm @ W + b?
    # Check af2.metal line 308: pair += (bias + Y) / (1e-3 + norm)! Wait: in AF2 Haiku,
    # outer = outer / (1e-3 + norm), then @ W + b? Let's check exact Haiku:
    # Haiku: outer = jnp.einsum('bca,bde->acde', a, b); outer = outer @ output_w + output_b; return outer / (1e-3 + norm)!
    # Wait: in OpenFold/BioFold, norm divides AFTER output_w + output_b!
    out = lin(outer, w, f"{pfx}.linear_out") / norm
    return out


def tri_mul(z, pair_mask, w, pfx, outgoing=True):
    zn = ln(z, w, f"{pfx}.layer_norm")
    ab = lin(zn, w, f"{pfx}.core.glu_ab.linear")  # [L, L, 4*H]
    H = ab.shape[-1] // 4
    ap, bp, ag, bg = ab.split(H, dim=-1)
    m = pair_mask.unsqueeze(-1)
    a = ap * torch.sigmoid(ag) * m
    b = bp * torch.sigmoid(bg) * m
    if outgoing:
        c = torch.einsum("ikh,jkh->ijh", a, b)
    else:
        c = torch.einsum("kih,kjh->ijh", a, b)
    cn = ln(c, w, f"{pfx}.core.layer_norm_out")
    out = lin(cn, w, f"{pfx}.core.glu_out.linear")
    gate = torch.sigmoid(lin(zn, w, f"{pfx}.core.glu_out.gate"))
    return z + out * gate


def tri_attn(z, pair_mask, w, pfx, starting=True, num_heads=4):
    # starting: attend along j for each row i; bias[i, j, k] = linear(zn)[j, k]
    # ending: attend along i for each col j; bias[i, j, k] = linear(zn)[k, i] (i.e. transpose of linear(zn))
    if not starting:
        z_in = z.transpose(0, 1)  # [L_j, L_i, C]
        mask_in = pair_mask.transpose(0, 1)
    else:
        z_in = z
        mask_in = pair_mask
    zn = ln(z_in, w, f"{pfx}.layer_norm")
    b = F.linear(zn, w[f"{pfx}.linear.weight"])  # [L, L, H]
    if starting:
        b = b.permute(2, 0, 1).unsqueeze(0)  # [1, H, L, L]
    else:
        # For ending node: z_in is z^T, so zn[j, i] = LN(z[i, j]).
        # Original AF2 ending bias for query (i, j) attending to key (k, j) is linear(LN(z))[k, i] = b_z[k, i] = b_zin[i, k]!
        # Wait: b above is linear(zn)[row, col] = linear(LN(z))[col, row] = b_z[col, row]!
        # So b[i, k] = b_z[k, i], which is ALREADY transposed!
        # Let's double check! z_in[row, col] = z[col, row].
        # So b[row, col] = linear(LN(z[col, row])).
        # In ending attention, batch=j, query_pos=i, key_pos=k.
        # We want bias(query=i, key=k) = linear(LN(z[k, i])) = b[i, k]!
        # YES! b.permute(2, 0, 1) gives [H, i, k] = linear(LN(z[k, i]))!
        b = b.permute(2, 0, 1).unsqueeze(0)
    upd = gated_mha(zn, w, f"{pfx}.mha", num_heads, bias_2d=b, mask=mask_in)
    if not starting:
        upd = upd.transpose(0, 1)
    return z + upd


def pair_stack(z, pair_mask, w, pfx):
    z = tri_mul(z, pair_mask, w, f"{pfx}.tri_mul_out", outgoing=True)
    z = tri_mul(z, pair_mask, w, f"{pfx}.tri_mul_in", outgoing=False)
    z = tri_attn(z, pair_mask, w, f"{pfx}.tri_att_start", starting=True)
    z = tri_attn(z, pair_mask, w, f"{pfx}.tri_att_end", starting=False)
    z = transition(z, w, f"{pfx}.pair_transition")
    return z


def rigid_apply(R, t, pts):
    # R: [L, 3, 3], t: [L, 3], pts: [L, ..., 3]
    orig_shape = pts.shape
    p = pts.reshape(R.shape[0], -1, 3)
    out = torch.einsum("lij,lnj->lni", R, p) + t.unsqueeze(1)
    return out.reshape(orig_shape)


def rigid_apply_inv(R, t, pts):
    orig_shape = pts.shape
    p = pts.reshape(R.shape[0], -1, 3) - t.unsqueeze(1)
    out = torch.einsum("lji,lnj->lni", R, p)
    return out.reshape(orig_shape)


def rigid_compose(R1, t1, R2, t2):
    R = torch.matmul(R1, R2)
    t = torch.einsum("...ij,...j->...i", R1, t2) + t1
    return R, t


def quat_to_rot(q_xyz):
    # q_xyz: [L, 3], w=1 normalized
    w = torch.ones_like(q_xyz[:, :1])
    q = torch.cat([w, q_xyz], dim=-1)
    q = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=1e-6)
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = torch.stack([
        torch.stack([1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qw*qz),     2*(qx*qz + qw*qy)], dim=-1),
        torch.stack([2*(qx*qy + qw*qz),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qw*qx)], dim=-1),
        torch.stack([2*(qx*qz - qw*qy),     2*(qy*qz + qw*qx),     1 - 2*(qx*qx + qy*qy)], dim=-1),
    ], dim=-2)
    return R


def ipa_forward(s, z, R, t, seq_mask, w, pfx, is_multimer=False):
    L, C = s.shape
    H, Cs, Pq, Pv = 12, 16, 4, 8
    Cz = z.shape[-1]
    if not is_multimer:
        q = lin(s, w, f"{pfx}.linear_q").view(L, H, Cs)
        kv = lin(s, w, f"{pfx}.linear_kv").view(L, H, 2, Cs)
        k, v = kv[:, :, 0, :], kv[:, :, 1, :]
        # Point projections monomer: [L, 3*H*P] -> [L, 3, H, P] -> [L, H, P, 3]
        qp_loc = lin(s, w, f"{pfx}.linear_q_pts.linear").view(L, 3, H, Pq).permute(0, 2, 3, 1)
        kvp_loc = lin(s, w, f"{pfx}.linear_kv_pts.linear").view(L, 3, H, Pq + Pv).permute(0, 2, 3, 1)
        kp_loc = kvp_loc[:, :, :Pq, :]
        vp_loc = kvp_loc[:, :, Pq:, :]
    else:
        # Multimer: q/k/v used _mha_qkv_w -> wait, check [D, H] vs [H, D]!
        # Let's check exact multimer weight layout from weight_loading.jl!
        q = F.linear(s, w[f"{pfx}.linear_q.weight"]).view(L, H, Cs)
        k = F.linear(s, w[f"{pfx}.linear_k.weight"]).view(L, H, Cs)
        v = F.linear(s, w[f"{pfx}.linear_v.weight"]).view(L, H, Cs)
        # Multimer point proj: [L, H, 3, P] -> [L, H, P, 3]
        qp_loc = lin(s, w, f"{pfx}.linear_q_pts.linear").view(L, H, 3, Pq).permute(0, 1, 3, 2)
        kp_loc = lin(s, w, f"{pfx}.linear_k_pts.linear").view(L, H, 3, Pq).permute(0, 1, 3, 2)
        vp_loc = lin(s, w, f"{pfx}.linear_v_pts.linear").view(L, H, 3, Pv).permute(0, 1, 3, 2)

    qp = rigid_apply(R, t, qp_loc)  # [L, H, Pq, 3]
    kp = rigid_apply(R, t, kp_loc)
    vp = rigid_apply(R, t, vp_loc)

    b2d = lin(z, w, f"{pfx}.linear_b")  # [L, L, H]
    pw = F.softplus(w[f"{pfx}.head_weights.w"]) * math.sqrt(1.0 / (Pq * 9.0 / 2.0))  # [H]

    # Scalar logits: [L_q, L_k, H]
    sc = torch.einsum("qhc,khc->qkh", q * (Cs ** -0.5), k)
    # Point squared distance: [L_q, L_k, H]
    diff = qp[:, None, :, :, :] - kp[None, :, :, :, :]
    d2 = (diff * diff).sum(dim=(-1, -2))  # [L, L, H]
    logits = (sc + b2d - 0.5 * pw[None, None, :] * d2) * math.sqrt(1.0 / 3.0)
    pair_m = seq_mask[:, None] * seq_mask[None, :]
    logits = logits - 1e5 * (1.0 - pair_m[:, :, None])
    attn = F.softmax(logits, dim=1)  # [L_q, L_k, H]

    # Outputs
    o_sc = torch.einsum("qkh,khc->qhc", attn, v).reshape(L, H * Cs)
    o_pt_g = torch.einsum("qkh,khpx->qhpx", attn, vp)  # [L, H, Pv, 3]
    o_pt_l = rigid_apply_inv(R, t, o_pt_g)  # [L, H, Pv, 3]
    o_pt_x = o_pt_l[:, :, :, 0].reshape(L, H * Pv)
    o_pt_y = o_pt_l[:, :, :, 1].reshape(L, H * Pv)
    o_pt_z = o_pt_l[:, :, :, 2].reshape(L, H * Pv)
    o_pt_n = torch.sqrt(torch.clamp((o_pt_l * o_pt_l).sum(dim=-1), min=1e-8)).reshape(L, H * Pv)
    o_pair = torch.einsum("qkh,qkc->qhc", attn, z).reshape(L, H * Cz)
    fin = torch.cat([o_sc, o_pt_x, o_pt_y, o_pt_z, o_pt_n, o_pair], dim=-1)
    return lin(fin, w, f"{pfx}.linear_out")


def structure_module(single, pair, aatype, seq_mask, w, consts, is_multimer=False):
    L = single.shape[0]
    s_init = ln(single, w, "structure_module.layer_norm_s")
    s = lin(s_init, w, "structure_module.linear_in")
    z = ln(pair, w, "structure_module.layer_norm_z")
    R = torch.eye(3).unsqueeze(0).expand(L, 3, 3).clone()
    t = torch.zeros(L, 3)

    for _ in range(8):
        s = s + ipa_forward(s, z, R, t, seq_mask, w, "structure_module.fold.ipa", is_multimer=is_multimer)
        s = ln(s, w, "structure_module.fold.layer_norm_ipa")
        h = F.relu(lin(s, w, "structure_module.fold.transition.layers.layer_1.chain.layer_1"))
        h = F.relu(lin(h, w, "structure_module.fold.transition.layers.layer_1.chain.layer_2"))
        s = s + lin(h, w, "structure_module.fold.transition.layers.layer_1.chain.layer_3")
        s = ln(s, w, "structure_module.fold.transition.layer_norm")
        upd = lin(s, w, "structure_module.fold.backbone_update.linear")
        dR = quat_to_rot(upd[:, :3])
        dt = upd[:, 3:]
        R, t = rigid_compose(R, t, dR, dt)

    # Sidechain angles
    ar = "structure_module.fold.angle_resnet"
    a = lin(F.relu(s), w, f"{ar}.linear_in") + lin(F.relu(s_init), w, f"{ar}.linear_initial")
    for blk in ["layer_1", "layer_2"]:
        h = F.relu(lin(F.relu(a), w, f"{ar}.blocks.{blk}.linear_1"))
        a = a + lin(h, w, f"{ar}.blocks.{blk}.linear_2")
    unnorm = lin(F.relu(a), w, f"{ar}.linear_out").view(L, 7, 2)
    angles = unnorm / torch.clamp(torch.linalg.norm(unnorm, dim=-1, keepdim=True), min=1e-6)

    pos_scale = 20.0 if is_multimer else 10.0
    t_ang = t * pos_scale

    # Build 8 rigid group frames per residue
    # angles[:, q] = [sin, cos]
    aa = torch.clamp(aatype, 0, 20)
    def_f = consts["default_frame"][aa]  # [L, 8, 4, 4]
    D_R = def_f[:, :, :3, :3]
    D_t = def_f[:, :, :3, 3]
    sin_a = torch.cat([torch.zeros(L, 1), angles[:, :, 0]], dim=1)  # [L, 8]
    cos_a = torch.cat([torch.ones(L, 1), angles[:, :, 1]], dim=1)
    zeros = torch.zeros_like(sin_a)
    ones = torch.ones_like(sin_a)
    Rx = torch.stack([
        torch.stack([ones, zeros, zeros], dim=-1),
        torch.stack([zeros, cos_a, -sin_a], dim=-1),
        torch.stack([zeros, sin_a, cos_a], dim=-1),
    ], dim=-2)  # [L, 8, 3, 3]
    f_R = torch.matmul(D_R, Rx)
    f_t = D_t.clone()
    # Chain chi2..chi4: frames[5] = frames[4] @ frames[5], etc.
    frames_R = [f_R[:, g] for g in range(8)]
    frames_t = [f_t[:, g] for g in range(8)]
    for g in (5, 6, 7):
        frames_R[g], frames_t[g] = rigid_compose(frames_R[g - 1], frames_t[g - 1], frames_R[g], frames_t[g])
    all_R = torch.stack(frames_R, dim=1)  # [L, 8, 3, 3]
    all_t = torch.stack(frames_t, dim=1)  # [L, 8, 3]
    # Compose with backbone frame
    glob_R, glob_t = rigid_compose(R.unsqueeze(1).expand(-1, 8, -1, -1), t_ang.unsqueeze(1).expand(-1, 8, -1), all_R, all_t)

    # Atom14 positions
    a14_rg = consts["atom14_to_rg"][aa]  # [L, 14]
    a14_lit = consts["atom14_pos"][aa]   # [L, 14, 3]
    a14_m = consts["atom14_mask"][aa]    # [L, 14]
    idx_R = a14_rg[:, :, None, None].expand(-1, -1, 3, 3)
    idx_t = a14_rg[:, :, None].expand(-1, -1, 3)
    R14 = torch.gather(glob_R, 1, idx_R)
    t14 = torch.gather(glob_t, 1, idx_t)
    pos14 = (torch.einsum("laik,lak->lai", R14, a14_lit) + t14) * a14_m.unsqueeze(-1)

    # Atom37 positions
    a37_to_14 = consts["atom37_to_atom14"][aa]  # [L, 37]
    a37_m = consts["atom37_mask"][aa] * seq_mask.unsqueeze(-1)
    pos37 = torch.gather(pos14, 1, a37_to_14.unsqueeze(-1).expand(-1, -1, 3)) * a37_m.unsqueeze(-1)
    return s, pos37


def run_af2(seqs, weights_path, recycles=3, dump_dir=None):
    w = load_safetensors(weights_path)
    consts = load_af2_constants()
    is_multimer = "structure_module.fold.ipa.linear_k.weight" in w
    opm_first = is_multimer

    # Build token arrays
    aatype_list, ri_list, asym_list, entity_list, sym_list = [], [], [], [], []
    seq_to_ent = {}
    ent_count = {}
    for ci, seq in enumerate(seqs):
        if seq not in seq_to_ent:
            seq_to_ent[seq] = len(seq_to_ent) + 1
            ent_count[seq] = 0
        ent = seq_to_ent[seq]
        sym = ent_count[seq]
        ent_count[seq] += 1
        for r_i, ch in enumerate(seq):
            aatype_list.append(RESTYPE_ORDER.get(ch, 20))
            ri_list.append(r_i)
            asym_list.append(ci + 1)
            entity_list.append(ent)
            sym_list.append(sym)
    L = len(aatype_list)
    aatype = torch.tensor(aatype_list, dtype=torch.long)
    ri = torch.tensor(ri_list, dtype=torch.long)
    asym = torch.tensor(asym_list, dtype=torch.long)
    entity = torch.tensor(entity_list, dtype=torch.long)
    sym = torch.tensor(sym_list, dtype=torch.long)
    seq_mask = torch.ones(L, dtype=torch.float32)
    pair_mask = torch.ones(L, L, dtype=torch.float32)

    # Target feat
    aa_oh = F.one_hot(aatype, 21).float()
    if is_multimer:
        target_feat = aa_oh  # [L, 21]
    else:
        target_feat = torch.cat([torch.zeros(L, 1), aa_oh], dim=-1)  # [L, 22]

    # Single-sequence MSA feat [1, L, 49] and Extra MSA feat [1, L, 25]
    msa_oh = F.one_hot(aatype, 23).float().unsqueeze(0)  # [1, L, 23]
    msa_feat = torch.cat([
        msa_oh,
        torch.zeros(1, L, 1),  # has_deletion
        torch.zeros(1, L, 1),  # deletion_value
        msa_oh,                # cluster_profile
        torch.zeros(1, L, 1),  # deletion_mean
    ], dim=-1)
    msa_mask = torch.ones(1, L, dtype=torch.float32)
    # When no extra MSA rows exist, AF2 uses 1 zero-masked dummy row (extra_msa_mask = 0)
    extra_feat = torch.cat([F.one_hot(torch.zeros(1, L, dtype=torch.long), 23).float(), torch.zeros(1, L, 2)], dim=-1)
    extra_mask = torch.zeros(1, L, dtype=torch.float32)

    # Relpos
    diff = ri[:, None] - ri[None, :]
    if is_multimer:
        same_chain = (asym[:, None] == asym[None, :])
        clipped = torch.clamp(diff + 32, 0, 64)
        off_bin = torch.where(same_chain, clipped, torch.full_like(clipped, 65))
        oh_off = F.one_hot(off_bin, 66).float()
        same_ent = (entity[:, None] == entity[None, :]).float().unsqueeze(-1)
        rc = torch.clamp(sym[:, None] - sym[None, :] + 2, 0, 4)
        rc_bin = torch.where(entity[:, None] == entity[None, :], rc, torch.full_like(rc, 5))
        oh_rc = F.one_hot(rc_bin, 6).float()
        relpos_feat = torch.cat([oh_off, same_ent, oh_rc], dim=-1)  # [L, L, 73]
    else:
        # Monomer (with +200 residue gap if multi-chain passed to monomer)
        clipped = torch.clamp(diff + 32, 0, 64)
        same_chain = (asym[:, None] == asym[None, :])
        off_bin = torch.where(same_chain, clipped, torch.where(asym[:, None] > asym[None, :], torch.full_like(clipped, 64), torch.zeros_like(clipped)))
        relpos_feat = F.one_hot(off_bin, 65).float()

    n_extra = sum(1 for k in w if k.startswith("extra_msa_stack.blocks.") and k.endswith(".msa_transition.linear_1.bias"))
    n_evo = sum(1 for k in w if k.startswith("evoformer.blocks.") and k.endswith(".msa_transition.linear_1.bias"))
    print(f"AF2 {'multimer' if is_multimer else 'monomer'}: L={L}, extra={n_extra}, evo={n_evo}, passes={recycles+1}")

    prev_m = torch.zeros(L, 256)
    prev_z = torch.zeros(L, L, 128)
    prev_pos = torch.zeros(L, 37, 3)

    saved = {}
    for r in range(recycles + 1):
        # Input embedder
        left = lin(target_feat, w, "input_embedder.linear_i")
        right = lin(target_feat, w, "input_embedder.linear_j")
        z = left[:, None, :] + right[None, :, :] + lin(relpos_feat, w, "input_embedder.relpos_encoding.linear")
        m = lin(msa_feat, w, "input_embedder.linear_msa") + lin(target_feat, w, "input_embedder.linear_target_msa").unsqueeze(0)

        # Recycling embedder
        m[0] = m[0] + ln(prev_m, w, "recycling_embedder.layer_norm_m")
        z = z + ln(prev_z, w, "recycling_embedder.layer_norm_z")
        # Prev pos pseudo-beta distogram (15 bins, 3.25..20.75)
        pb_idx = torch.where(aatype == 7, torch.ones_like(aatype), torch.full_like(aatype, 3))
        pb = prev_pos[torch.arange(L), pb_idx]  # [L, 3]
        d2 = ((pb[:, None, :] - pb[None, :, :]) ** 2).sum(dim=-1)
        bins = torch.linspace(3.25, 20.75, 15)
        sq_lo = (bins ** 2)[None, None, :]
        sq_hi = torch.cat([bins[1:] ** 2, torch.tensor([1e8])])[None, None, :]
        dgram = ((d2.unsqueeze(-1) > sq_lo) & (d2.unsqueeze(-1) < sq_hi)).float()
        z = z + lin(dgram, w, "recycling_embedder.linear")

        if r == 0 and dump_dir:
            saved["m_init"] = m.clone()
            saved["z_init"] = z.clone()

        # Extra MSA stack
        e = lin(extra_feat, w, "extra_msa_embedder.linear")
        for b in range(1, n_extra + 1):
            pfx = f"extra_msa_stack.blocks.block_{b}"
            if opm_first:
                z = z + outer_product_mean(e, extra_mask, w, f"{pfx}.outer_product_mean")
            e = msa_row_attn(e, z, extra_mask, w, f"{pfx}.msa_att_row", num_heads=8)
            e = msa_col_global_attn(e, extra_mask, w, f"{pfx}.msa_att_col", num_heads=8)
            e = transition(e, w, f"{pfx}.msa_transition")
            if not opm_first:
                z = z + outer_product_mean(e, extra_mask, w, f"{pfx}.outer_product_mean")
            z = pair_stack(z, pair_mask, w, f"{pfx}.pair_stack")

        if r == 0 and dump_dir:
            saved["z_after_extra"] = z.clone()

        # Main Evoformer stack
        for b in range(1, n_evo + 1):
            pfx = f"evoformer.blocks.block_{b}"
            if opm_first:
                z = z + outer_product_mean(m, msa_mask, w, f"{pfx}.outer_product_mean")
            m = msa_row_attn(m, z, msa_mask, w, f"{pfx}.msa_att_row", num_heads=8)
            m = msa_col_attn(m, msa_mask, w, f"{pfx}.msa_att_col", num_heads=8)
            m = transition(m, w, f"{pfx}.msa_transition")
            if not opm_first:
                z = z + outer_product_mean(m, msa_mask, w, f"{pfx}.outer_product_mean")
            z = pair_stack(z, pair_mask, w, f"{pfx}.pair_stack")

        single = lin(m[0], w, "evoformer.single_projection")
        s_out, pos37 = structure_module(single, z, aatype, seq_mask, w, consts, is_multimer=is_multimer)

        # Heads
        pl_h = ln(s_out, w, "aux_heads.plddt.layer_norm")
        pl_h = F.relu(lin(pl_h, w, "aux_heads.plddt.linear_1"))
        pl_h = F.relu(lin(pl_h, w, "aux_heads.plddt.linear_2"))
        pl_logits = lin(pl_h, w, "aux_heads.plddt.linear_3")
        pl_probs = F.softmax(pl_logits, dim=-1)
        plddt = (pl_probs * ((torch.arange(50).float() + 0.5) * 2.0)).sum(dim=-1)

        pae_logits = lin(z, w, "aux_heads.tm.linear")
        pae_probs = F.softmax(pae_logits, dim=-1)
        step = 31.0 / 62.0
        centers = torch.cat([torch.arange(63).float() * step + step / 2.0, torch.tensor([62 * step + step / 2.0 + step])])
        d0 = 1.24 * (max(L, 19) - 15.0) ** (1.0 / 3.0) - 1.8
        tm_mat = (pae_probs / (1.0 + (centers / d0) ** 2)).sum(dim=-1)
        ptm = tm_mat.mean(dim=-1).max().item()
        print(f"  pass {r+1}/{recycles+1}: mean pLDDT={plddt.mean().item():.2f}, pTM={ptm:.4f}")

        prev_m = m[0].clone()
        prev_z = z.clone()
        prev_pos = pos37.clone()

    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        saved["single"] = single
        saved["pair"] = z
        saved["sm_act"] = s_out
        saved["pos37"] = pos37
        saved["plddt"] = plddt
        saved["pae_logits"] = pae_logits
        for k, v in saved.items():
            v.detach().cpu().numpy().astype(np.float32).tofile(os.path.join(dump_dir, f"{k}.bin"))
        print(f"Dumped {len(saved)} oracle tensors to {dump_dir}")

    return pos37, plddt, aatype, consts


def kabsch_rmsd(P, Q):
    Pc = P - P.mean(0)
    Qc = Q - Q.mean(0)
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    diff = Pc @ R.T - Qc
    return float(np.sqrt((diff ** 2).sum(-1).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="NLYIQWLKDGGPSSGRPPPS")
    ap.add_argument("--weights", default=os.path.expanduser("~/.cache/zfold/af2/model_1_ptm.safetensors"))
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--ref-pdb", default=None)
    ap.add_argument("--dump-dir", default=None)
    args = ap.parse_args()
    seqs = args.seq.split(":")
    with torch.no_grad():
        pos37, plddt, aatype, consts = run_af2(seqs, args.weights, recycles=args.recycles, dump_dir=args.dump_dir)
    if args.ref_pdb:
        ref_ca = []
        with open(args.ref_pdb) as f:
            for line in f:
                if line.startswith("ENDMDL"):
                    break
                if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
                    ref_ca.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        ref_ca = np.array(ref_ca, dtype=np.float64)
        pred_ca = pos37[:, 1, :].numpy().astype(np.float64)
        print(f"CA RMSD vs {args.ref_pdb}: {kabsch_rmsd(pred_ca, ref_ca):.3f} A")


if __name__ == "__main__":
    main()
