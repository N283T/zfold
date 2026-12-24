#!/usr/bin/env python3
"""Official PyTorch CPU FP32 oracle for Boltz-2 stage-by-stage parity verification.

Loads the exact upstream `jwohlwend/boltz` modules and weights from
`~/.cache/zfold/boltz2/model.safetensors` + `config.json`, runs a deterministic
CPU FP32 forward pass on a target protein sequence (default: 1L2Y Trp-cage),
and saves input features + intermediate & final tensors to `--out-dir`.
"""

from __future__ import annotations

import argparse
import json
import sys
import os
import time
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

BOLTZ_SRC = Path(os.path.expanduser(os.environ.get("BOLTZ_SRC", "~/ghq/github.com/jwohlwend/boltz/src")))
if str(BOLTZ_SRC) not in sys.path:
    sys.path.insert(0, str(BOLTZ_SRC))

# `boltz.model.loss.diffusionv2` imports `einx` at module top-level for training loss only;
# `weighted_rigid_align` does not use it.
if "einx" not in sys.modules:
    sys.modules["einx"] = types.ModuleType("einx")
if "boltz.model.potentials.potentials" not in sys.modules:
    pot_mod = types.ModuleType("boltz.model.potentials.potentials")
    pot_mod.get_potentials = lambda *a, **kw: []
    sys.modules["boltz.model.potentials.potentials"] = pot_mod

from boltz.data import const  # noqa: E402
from boltz.model.layers.pairformer import PairformerModule  # noqa: E402
from boltz.model.modules.confidencev2 import ConfidenceModule  # noqa: E402
from boltz.model.modules.diffusion_conditioning import DiffusionConditioning  # noqa: E402
from boltz.model.modules.diffusionv2 import AtomDiffusion  # noqa: E402
from boltz.model.modules.encodersv2 import RelativePositionEncoder  # noqa: E402
from boltz.model.modules.trunkv2 import (  # noqa: E402
    ContactConditioning,
    DistogramModule,
    InputEmbedder,
    MSAModule,
)

AA1_TO_3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}

ELEM_MAP = {"C": 6, "N": 7, "O": 8, "S": 16}


def _load_ref_conformers() -> dict[str, list[tuple[str, int, float, list[float]]]]:
    """Load canonical AA reference conformers from REF_CONFORMERS (JSON)."""
    ref_path = Path(os.environ.get("REF_CONFORMERS", "reference-conformers.json")).expanduser()
    data = json.loads(ref_path.read_text())
    out = {}
    for aa1, entry in data.items():
        if aa1 not in AA1_TO_3:
            continue
        atoms = []
        for a in entry["internal"]:
            atoms.append((a["name"], int(a["element"]), float(a["charge"]), [float(x) for x in a["pos"]]))
        out[aa1] = atoms
    return out


def _convert_atom_name(name: str) -> list[int]:
    name = name.strip()
    chars = [ord(c) - 32 for c in name]
    return chars + [0] * (4 - len(chars))


def build_protein_feats(chains: list[str], seed: int = 42, zero_ref_aug: bool = True) -> dict[str, torch.Tensor]:
    """Build exact Boltz-2 protein features matching `featurizerv2.py`."""
    conformers = _load_ref_conformers()
    W = 32

    res_types = []
    residue_index = []
    asym_id = []
    entity_id = []
    sym_id = []
    entity_map: dict[str, int] = {}
    entity_sym_count: dict[int, int] = {}

    atom_ref_pos = []
    atom_charge = []
    atom_elem = []
    atom_name_chars = []
    atom_uid = []
    atom_to_token = []
    token_to_rep_atom = []
    token_to_center_atom = []
    frames_idx = []

    token_idx = 0
    atom_idx = 0
    for c_idx, seq in enumerate(chains):
        if seq not in entity_map:
            entity_map[seq] = len(entity_map)
            entity_sym_count[entity_map[seq]] = 0
        eid = entity_map[seq]
        sid = entity_sym_count[eid]
        entity_sym_count[eid] += 1

        for r_idx, aa1 in enumerate(seq):
            aa3 = AA1_TO_3[aa1]
            tok_id = const.token_ids[aa3]
            res_types.append(tok_id)
            residue_index.append(r_idx)
            asym_id.append(c_idx)
            entity_id.append(eid)
            sym_id.append(sid)

            atoms = conformers[aa1]
            # Center conformer coords
            pts = np.array([a[3] for a in atoms], dtype=np.float32)
            pts = pts - pts.mean(axis=0, keepdims=True)
            names = [a[0] for a in atoms]
            # N=0, CA=1, C=2, O=3, CB=4 (if non-GLY)
            n_idx = names.index("N")
            ca_idx = names.index("CA")
            c_idx_local = names.index("C")
            cb_idx = names.index("CB") if "CB" in names else ca_idx

            token_to_center_atom.append(atom_idx + ca_idx)
            token_to_rep_atom.append(atom_idx + cb_idx)
            frames_idx.append([atom_idx + n_idx, atom_idx + ca_idx, atom_idx + c_idx_local])

            for local_i, (aname, elem, chg, _) in enumerate(atoms):
                atom_ref_pos.append(pts[local_i])
                atom_charge.append(chg)
                atom_elem.append(elem)
                atom_name_chars.append(_convert_atom_name(aname))
                atom_uid.append(token_idx)
                atom_to_token.append(token_idx)
                atom_idx += 1

            token_idx += 1

    L = token_idx
    N = atom_idx
    N_pad = ((N + W - 1) // W) * W
    pad_len = N_pad - N

    ref_pos = np.zeros((N_pad, 3), dtype=np.float32)
    ref_pos[:N] = np.stack(atom_ref_pos, axis=0)
    ref_charge = np.zeros((N_pad,), dtype=np.float32)
    ref_charge[:N] = np.array(atom_charge, dtype=np.float32)

    ref_elem_oh = np.zeros((N_pad, const.num_elements), dtype=np.float32)
    for i, e in enumerate(atom_elem):
        ref_elem_oh[i, e] = 1.0

    ref_chars_oh = np.zeros((N_pad, 4, 64), dtype=np.float32)
    for i, ch4 in enumerate(atom_name_chars):
        for k in range(4):
            ref_chars_oh[i, k, ch4[k]] = 1.0

    ref_uid = np.zeros((N_pad,), dtype=np.int64)
    ref_uid[:N] = np.array(atom_uid, dtype=np.int64)

    atom_pad_mask = np.zeros((N_pad,), dtype=np.float32)
    atom_pad_mask[:N] = 1.0

    a2t = np.zeros((N_pad, L), dtype=np.float32)
    for i, t in enumerate(atom_to_token):
        a2t[i, t] = 1.0

    t2rep = np.zeros((L, N_pad), dtype=np.float32)
    for t, a in enumerate(token_to_rep_atom):
        t2rep[t, a] = 1.0

    res_type_t = torch.tensor(res_types, dtype=torch.long)
    res_type_oh = torch.nn.functional.one_hot(res_type_t, num_classes=const.num_tokens).float()

    # Single-sequence dummy MSA (S = 1)
    msa = res_type_t.unsqueeze(0)  # [1, L]
    msa_paired = torch.ones((1, L), dtype=torch.float32)
    has_deletion = torch.zeros((1, L), dtype=torch.float32)
    deletion_value = torch.zeros((1, L), dtype=torch.float32)
    msa_mask = torch.ones((1, L), dtype=torch.float32)
    profile = res_type_oh.clone()  # [L, 33]
    deletion_mean = torch.zeros((L,), dtype=torch.float32)

    # Contact conditioning: all UNSPECIFIED (=0)
    contact_cond = torch.zeros((L, L, len(const.contact_conditioning_info)), dtype=torch.float32)
    contact_cond[:, :, const.contact_conditioning_info["UNSPECIFIED"]] = 1.0

    feats = {
        "token_index": torch.arange(L, dtype=torch.long).unsqueeze(0),
        "residue_index": torch.tensor(residue_index, dtype=torch.long).unsqueeze(0),
        "asym_id": torch.tensor(asym_id, dtype=torch.long).unsqueeze(0),
        "entity_id": torch.tensor(entity_id, dtype=torch.long).unsqueeze(0),
        "sym_id": torch.tensor(sym_id, dtype=torch.long).unsqueeze(0),
        "mol_type": torch.zeros((1, L), dtype=torch.long),  # PROTEIN = 0
        "res_type": res_type_oh.unsqueeze(0),
        "token_bonds": torch.zeros((1, L, L, 1), dtype=torch.float32),
        "type_bonds": torch.zeros((1, L, L), dtype=torch.long),
        "token_pad_mask": torch.ones((1, L), dtype=torch.float32),
        "contact_conditioning": contact_cond.unsqueeze(0),
        "contact_threshold": torch.zeros((1, L, L), dtype=torch.float32),
        "method_feature": torch.full((1, L), const.method_types_ids["x-ray diffraction"], dtype=torch.long),
        "modified": torch.zeros((1, L), dtype=torch.long),
        "cyclic_period": torch.zeros((1, L), dtype=torch.float32),
        "ref_pos": torch.from_numpy(ref_pos).unsqueeze(0),
        "ref_charge": torch.from_numpy(ref_charge).unsqueeze(0),
        "ref_element": torch.from_numpy(ref_elem_oh).unsqueeze(0),
        "ref_atom_name_chars": torch.from_numpy(ref_chars_oh).unsqueeze(0),
        "ref_space_uid": torch.from_numpy(ref_uid).unsqueeze(0),
        "atom_pad_mask": torch.from_numpy(atom_pad_mask).unsqueeze(0),
        "atom_to_token": torch.from_numpy(a2t).unsqueeze(0),
        "token_to_rep_atom": torch.from_numpy(t2rep).unsqueeze(0),
        "frames_idx": torch.tensor(frames_idx, dtype=torch.long).unsqueeze(0),
        "msa": msa.unsqueeze(0),
        "msa_paired": msa_paired.unsqueeze(0),
        "has_deletion": has_deletion.unsqueeze(0),
        "deletion_value": deletion_value.unsqueeze(0),
        "msa_mask": msa_mask.unsqueeze(0),
        "profile": profile.unsqueeze(0),
        "deletion_mean": deletion_mean.unsqueeze(0),
    }
    return feats


def _load_sub(mod: torch.nn.Module, sd: dict[str, torch.Tensor], prefix: str) -> None:
    sub = {}
    plen = len(prefix)
    for k, v in sd.items():
        if k.startswith(prefix):
            sub[k[plen:]] = v
    # Re-create output_projection_linear alias expected by DiffusionTransformerLayer
    extra = {}
    for k, v in sub.items():
        if ".output_projection.0." in k:
            alias = k.replace(".output_projection.0.", ".output_projection_linear.")
            if alias not in sub and alias in mod.state_dict():
                extra[alias] = v
    sub.update(extra)
    missing, unexpected = mod.load_state_dict(sub, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"{prefix}: missing={missing[:5]} ({len(missing)}), unexpected={unexpected[:5]} ({len(unexpected)})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", default="NLYIQWLKDGGPSSGRPPPS")
    parser.add_argument("--model-dir", type=Path, default=Path.home() / ".cache/zfold/boltz2")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/boltz2_oracle_1l2y"))
    parser.add_argument("--recycles", type=int, default=3)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)

    cfg = json.loads((args.model_dir / "config.json").read_text())
    t0 = time.time()
    sd = load_file(str(args.model_dir / "model.safetensors"))
    print(f"Loaded {len(sd)} safetensors in {time.time() - t0:.2f}s")

    token_s = cfg["token_s"]
    token_z = cfg["token_z"]
    atom_s = cfg["atom_s"]
    atom_z = cfg["atom_z"]
    W = cfg["atoms_per_window_queries"]
    H = cfg["atoms_per_window_keys"]

    input_embedder = InputEmbedder(
        atom_s=atom_s, atom_z=atom_z, token_s=token_s, token_z=token_z,
        atoms_per_window_queries=W, atoms_per_window_keys=H,
        atom_feature_dim=cfg["atom_feature_dim"],
        use_no_atom_char=cfg["use_no_atom_char"],
        use_atom_backbone_feat=cfg["use_atom_backbone_feat"],
        use_residue_feats_atoms=cfg["use_residue_feats_atoms"],
        **cfg["embedder_args"],
    ).eval()
    _load_sub(input_embedder, sd, "input_embedder.")

    s_init_lin = torch.nn.Linear(token_s, token_s, bias=False).eval()
    s_init_lin.weight.copy_(sd["s_init.weight"])
    z_init_1 = torch.nn.Linear(token_s, token_z, bias=False).eval()
    z_init_1.weight.copy_(sd["z_init_1.weight"])
    z_init_2 = torch.nn.Linear(token_s, token_z, bias=False).eval()
    z_init_2.weight.copy_(sd["z_init_2.weight"])
    rel_pos = RelativePositionEncoder(
        token_z, fix_sym_check=cfg["fix_sym_check"], cyclic_pos_enc=cfg["cyclic_pos_enc"]
    ).eval()
    _load_sub(rel_pos, sd, "rel_pos.")
    token_bonds_lin = torch.nn.Linear(1, token_z, bias=False).eval()
    token_bonds_lin.weight.copy_(sd["token_bonds.weight"])
    token_bonds_type = torch.nn.Embedding(len(const.bond_types) + 1, token_z).eval()
    token_bonds_type.weight.copy_(sd["token_bonds_type.weight"])
    contact_cond = ContactConditioning(
        token_z=token_z,
        cutoff_min=cfg["conditioning_cutoff_min"],
        cutoff_max=cfg["conditioning_cutoff_max"],
    ).eval()
    _load_sub(contact_cond, sd, "contact_conditioning.")

    s_norm = torch.nn.LayerNorm(token_s).eval()
    s_norm.weight.copy_(sd["s_norm.weight"])
    s_norm.bias.copy_(sd["s_norm.bias"])
    z_norm = torch.nn.LayerNorm(token_z).eval()
    z_norm.weight.copy_(sd["z_norm.weight"])
    z_norm.bias.copy_(sd["z_norm.bias"])
    s_recycle = torch.nn.Linear(token_s, token_s, bias=False).eval()
    s_recycle.weight.copy_(sd["s_recycle.weight"])
    z_recycle = torch.nn.Linear(token_z, token_z, bias=False).eval()
    z_recycle.weight.copy_(sd["z_recycle.weight"])

    msa_module = MSAModule(token_z=token_z, token_s=token_s, **cfg["msa_args"]).eval()
    _load_sub(msa_module, sd, "msa_module.")

    pairformer_args = dict(cfg["pairformer_args"])
    pairformer_args["v2"] = True
    pairformer = PairformerModule(token_s, token_z, **pairformer_args).eval()
    _load_sub(pairformer, sd, "pairformer_module.")

    distogram_mod = DistogramModule(token_z, cfg["num_bins"]).eval()
    _load_sub(distogram_mod, sd, "distogram_module.")

    diff_cond_mod = DiffusionConditioning(
        token_s=token_s, token_z=token_z, atom_s=atom_s, atom_z=atom_z,
        atoms_per_window_queries=W, atoms_per_window_keys=H,
        atom_feature_dim=cfg["atom_feature_dim"],
        atom_encoder_depth=cfg["score_model_args"]["atom_encoder_depth"],
        atom_encoder_heads=cfg["score_model_args"]["atom_encoder_heads"],
        token_transformer_depth=cfg["score_model_args"]["token_transformer_depth"],
        token_transformer_heads=cfg["score_model_args"]["token_transformer_heads"],
        atom_decoder_depth=cfg["score_model_args"]["atom_decoder_depth"],
        atom_decoder_heads=cfg["score_model_args"]["atom_decoder_heads"],
        conditioning_transition_layers=cfg["score_model_args"]["conditioning_transition_layers"],
        use_no_atom_char=cfg["use_no_atom_char"],
        use_atom_backbone_feat=cfg["use_atom_backbone_feat"],
        use_residue_feats_atoms=cfg["use_residue_feats_atoms"],
    ).eval()
    _load_sub(diff_cond_mod, sd, "diffusion_conditioning.")

    diff_proc = dict(cfg["diffusion_process_args"])
    diff_proc.pop("mse_rotational_alignment", None)
    diff_proc["noise_scale"] = 1.003
    diff_proc["step_scale"] = 1.5
    score_args = dict(cfg["score_model_args"])
    score_args["token_s"] = token_s
    score_args["atom_s"] = atom_s
    score_args["atoms_per_window_queries"] = W
    score_args["atoms_per_window_keys"] = H
    atom_diff = AtomDiffusion(score_model_args=score_args, **diff_proc).eval()
    _load_sub(atom_diff, sd, "structure_module.")

    conf_args = dict(cfg["confidence_model_args"])
    conf_args["pairformer_args"] = dict(conf_args["pairformer_args"])
    conf_args["confidence_args"] = dict(conf_args["confidence_args"])
    conf_mod = ConfidenceModule(
        token_s=token_s, token_z=token_z,
        token_level_confidence=True,
        bond_type_feature=cfg["bond_type_feature"],
        fix_sym_check=cfg["fix_sym_check"],
        cyclic_pos_enc=cfg["cyclic_pos_enc"],
        conditioning_cutoff_min=cfg["conditioning_cutoff_min"],
        conditioning_cutoff_max=cfg["conditioning_cutoff_max"],
        **conf_args,
    ).eval()
    _load_sub(conf_mod, sd, "confidence_module.")

    chains = args.seq.split(":")
    feats = build_protein_feats(chains, seed=args.seed)
    L = feats["res_type"].shape[1]
    N_pad = feats["ref_pos"].shape[1]
    N_real = int(feats["atom_pad_mask"].sum().item())
    print(f"Target: L={L} tokens, N={N_real} atoms (padded to {N_pad})")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "ref_pos.npy", feats["ref_pos"][0].numpy())

    # 1. InputEmbedder + z_init
    t1 = time.time()
    s_inputs = input_embedder(feats)
    s_init = s_init_lin(s_inputs)
    z_init = z_init_1(s_inputs)[:, :, None] + z_init_2(s_inputs)[:, None, :]
    rel_pos_enc = rel_pos(feats)
    z_init = z_init + rel_pos_enc
    z_init = z_init + token_bonds_lin(feats["token_bonds"].float())
    z_init = z_init + token_bonds_type(feats["type_bonds"].long())
    z_init = z_init + contact_cond(feats)
    print(f"InputEmbedder + z_init done in {time.time() - t1:.2f}s  |s_inputs|={s_inputs.norm():.3f} |z_init|={z_init.norm():.3f}")

    np.save(args.out_dir / "s_inputs.npy", s_inputs[0].numpy())
    np.save(args.out_dir / "s_init.npy", s_init[0].numpy())
    np.save(args.out_dir / "z_init.npy", z_init[0].numpy())

    # 2. Recycling trunk (MSA + 64-block Pairformer)
    s = torch.zeros_like(s_init)
    z = torch.zeros_like(z_init)
    mask = feats["token_pad_mask"].float()
    pair_mask = mask[:, :, None] * mask[:, None, :]

    for rec in range(args.recycles + 1):
        tr = time.time()
        s = s_init + s_recycle(s_norm(s))
        z = z_init + z_recycle(z_norm(z))
        z = z + msa_module(z, s_inputs, feats)
        if rec == 0:
            np.save(args.out_dir / "z_after_msa0.npy", z[0].numpy())
        s, z = pairformer(s, z, mask=mask, pair_mask=pair_mask)
        print(f"  Recycle {rec}/{args.recycles} done in {time.time() - tr:.2f}s  |s|={s.norm():.3f} |z|={z.norm():.3f}")
        if rec == 0:
            np.save(args.out_dir / "s_rec0.npy", s[0].numpy())
            np.save(args.out_dir / "z_rec0.npy", z[0].numpy())

    pdistogram = distogram_mod(z)
    np.save(args.out_dir / "s_trunk.npy", s[0].numpy())
    np.save(args.out_dir / "z_trunk.npy", z[0].numpy())
    np.save(args.out_dir / "pdistogram.npy", pdistogram[0].numpy())

    # 3. DiffusionConditioning
    td = time.time()
    q, c, to_keys, atom_enc_bias, atom_dec_bias, token_trans_bias = diff_cond_mod(
        s_trunk=s, z_trunk=z, relative_position_encoding=rel_pos_enc, feats=feats
    )
    diff_cond = {
        "q": q, "c": c, "to_keys": to_keys,
        "atom_enc_bias": atom_enc_bias,
        "atom_dec_bias": atom_dec_bias,
        "token_trans_bias": token_trans_bias,
    }
    print(f"DiffusionConditioning done in {time.time() - td:.2f}s  |q|={q.norm():.3f} |c|={c.norm():.3f}")
    np.save(args.out_dir / "diff_q.npy", q[0].numpy())
    np.save(args.out_dir / "diff_c.npy", c[0].numpy())

    # 4. Deterministic step-0 denoiser check (fixed r_noisy & sigma)
    sigmas = atom_diff.sample_schedule(args.steps)
    sigma0 = float(sigmas[0].item()) * (1.0 + 0.8)  # t_hat at step 0
    g = torch.Generator().manual_seed(args.seed)
    r_noisy0 = torch.randn((1, N_pad, 3), generator=g) * sigma0
    ts0 = time.time()
    denoised0 = atom_diff.preconditioned_network_forward(
        r_noisy0,
        sigma0,
        network_condition_kwargs=dict(
            s_trunk=s.float(), s_inputs=s_inputs.float(), feats=feats,
            diffusion_conditioning=diff_cond, multiplicity=1,
        ),
    )
    print(f"Step-0 denoiser done in {time.time() - ts0:.2f}s  sigma0={sigma0:.4f} |denoised0|={denoised0.norm():.3f}")
    np.save(args.out_dir / "step0_r_noisy.npy", r_noisy0[0].numpy())
    np.save(args.out_dir / "step0_denoised.npy", denoised0[0].numpy())

    # 5. Full confidence pass on denoised0 (or full sampling if steps <= 20)
    steering_args = {
        "fk_steering": False,
        "physical_guidance_update": False,
        "contact_guidance_update": False,
    }
    tsamp = time.time()
    struct_out = atom_diff.sample(
        atom_mask=feats["atom_pad_mask"].float(),
        num_sampling_steps=args.steps,
        multiplicity=1,
        steering_args=steering_args,
        s_trunk=s.float(),
        s_inputs=s_inputs.float(),
        feats=feats,
        diffusion_conditioning=diff_cond,
    )
    sample_coords = struct_out["sample_atom_coords"]
    print(f"Sampling ({args.steps} steps) done in {time.time() - tsamp:.2f}s")
    np.save(args.out_dir / "sample_coords.npy", sample_coords[0].numpy())

    # 6. Confidence module
    tc = time.time()
    conf_out = conf_mod(
        s_inputs=s_inputs, s=s, z=z,
        x_pred=sample_coords,
        feats=feats,
        pred_distogram_logits=pdistogram[:, :, :, 0],
        multiplicity=1,
    )
    print(
        f"Confidence done in {time.time() - tc:.2f}s: "
        f"pLDDT={conf_out['complex_plddt'].item()*100:.2f} "
        f"pTM={conf_out['ptm'].item():.4f} "
        f"ipTM={conf_out['iptm'].item():.4f} "
        f"gPDE={conf_out['complex_pde'].item():.4f}"
    )
    np.save(args.out_dir / "plddt.npy", conf_out["plddt"][0].numpy())
    np.save(args.out_dir / "pae_logits.npy", conf_out["pae_logits"][0].numpy())
    np.save(args.out_dir / "pde_logits.npy", conf_out["pde_logits"][0].numpy())

    summary = {
        "seq": args.seq,
        "L": L,
        "N_real": N_real,
        "N_pad": N_pad,
        "recycles": args.recycles,
        "steps": args.steps,
        "sigma0": sigma0,
        "complex_plddt": float(conf_out["complex_plddt"].item()),
        "ptm": float(conf_out["ptm"].item()),
        "iptm": float(conf_out["iptm"].item()),
        "complex_pde": float(conf_out["complex_pde"].item()),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved oracle tensors to {args.out_dir}")


if __name__ == "__main__":
    main()
