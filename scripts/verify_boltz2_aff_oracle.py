#!/usr/bin/env python3
"""FP32 Oracle Verification for zfold's Boltz-2 Binding Affinity Engine (`boltz2_aff`).

Compares `zfold --model boltz2 --boltz2-aff-oracle` against the official PyTorch
`boltz.model.modules.affinity.AffinityModule` (`affinity_module1` [8 layers] +
`affinity_module2` [4 layers]) in CPU FP32 using `~/.cache/zfold/boltz2/affinity.safetensors`.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

BOLTZ_SRC = Path(os.path.expanduser(os.environ.get("BOLTZ_SRC", "~/ghq/github.com/jwohlwend/boltz/src")))
sys.path.insert(0, str(BOLTZ_SRC))

from boltz.model.modules.affinity import AffinityModule  # noqa: E402

AA_HEAVY_ATOMS = {
    "A": 5, "C": 6, "D": 8, "E": 9, "F": 11,
    "G": 4, "H": 10, "I": 8, "K": 9, "L": 8,
    "M": 8, "N": 8, "P": 7, "Q": 9, "R": 11,
    "S": 6, "T": 7, "V": 7, "W": 14, "Y": 12,
}


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


def main() -> None:
    aff_st_path = Path.home() / ".cache/zfold/boltz2/affinity.safetensors"
    zfold_bin = Path(__file__).resolve().parent.parent / "zig-out/bin/zfold"
    out_dir = Path("/tmp/boltz2_aff_oracle")
    out_dir.mkdir(parents=True, exist_ok=True)

    seq = "NLYIQWLKDGGPSSGRPPPS"  # Trp-cage (1L2Y, 20 aa)
    smiles = "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin (13 heavy atoms, MW=180.159)
    n_lig = 13

    n_prot = len(seq)
    T = n_prot + n_lig
    n_atoms_prot = sum(AA_HEAVY_ATOMS[c] for c in seq)
    N = n_atoms_prot + n_lig

    # Build exact token_to_rep_atom [1, T, N]
    token_to_rep = torch.zeros(1, T, N, dtype=torch.float32)
    a_idx = 0
    for ti, ch in enumerate(seq):
        rep_local = 1 if ch == "G" else 4  # CA for GLY, CB otherwise
        token_to_rep[0, ti, a_idx + rep_local] = 1.0
        a_idx += AA_HEAVY_ATOMS[ch]
    for li in range(n_lig):
        token_to_rep[0, n_prot + li, a_idx] = 1.0
        a_idx += 1
    assert a_idx == N

    # Deterministic FP32 inputs matching realistic trunk & coordinate scales
    rng = np.random.default_rng(2026)
    s_inputs_np = (rng.standard_normal((T, 384)) * 0.5).astype(np.float32)
    z_trunk_np = (rng.standard_normal((T, T, 128)) * 0.5).astype(np.float32)
    # Place protein atoms around origin and ligand ~5A away so distogram bins span [2, 22] A
    x_pred_np = (rng.standard_normal((N, 3)) * 6.0).astype(np.float32)
    x_pred_np[n_atoms_prot:] += np.array([5.0, 2.0, -3.0], dtype=np.float32)

    s_inputs_np.tofile(out_dir / "oracle_s_inputs_aff.bin")
    z_trunk_np.tofile(out_dir / "oracle_z_trunk.bin")
    x_pred_np.tofile(out_dir / "oracle_x_pred.bin")

    # Build official PyTorch AffinityModule 1 (8 layers) and 2 (4 layers)
    sd = load_file(str(aff_st_path))

    def build_module(prefix: str, num_blocks: int) -> AffinityModule:
        mod = AffinityModule(
            token_s=384,
            token_z=128,
            pairformer_args={
                "num_blocks": num_blocks,
                "num_heads": 4,
                "dropout": 0.0,
                "pairwise_head_width": 32,
                "pairwise_num_heads": 4,
                "post_layer_norm": False,
                "activation_checkpointing": False,
                "v2": True,
            },
            transformer_args={
                "token_s": 384,
                "num_blocks": 1,
                "num_heads": 1,
                "activation_checkpointing": False,
            },
        )
        sub_sd = {k[len(prefix) + 1:]: v for k, v in sd.items() if k.startswith(prefix + ".")}
        missing, unexpected = mod.load_state_dict(sub_sd, strict=True)
        assert not missing and not unexpected, (missing, unexpected)
        mod.eval().float()
        return mod

    mod1 = build_module("affinity_module1", 8)
    mod2 = build_module("affinity_module2", 4)

    # Capture PairformerNoSeqModule output z from both modules
    captured = {}

    def make_hook(tag: str):
        def hook(_module, _inp, output):
            captured[tag] = output.detach().cpu().numpy()[0].astype(np.float32)
        return hook

    mod1.pairformer_stack.register_forward_hook(make_hook("z_mod1"))
    mod2.pairformer_stack.register_forward_hook(make_hook("z_mod2"))

    mol_type = torch.zeros(1, T, dtype=torch.long)
    mol_type[0, n_prot:] = 3  # NONPOLYMER
    aff_mask = torch.zeros(1, T, dtype=torch.bool)
    aff_mask[0, n_prot:] = True
    pad_mask = torch.ones(1, T, dtype=torch.float32)

    feats = {
        "token_to_rep_atom": token_to_rep,
        "token_pad_mask": pad_mask,
        "mol_type": mol_type,
        "affinity_token_mask": aff_mask,
    }

    s_t = torch.from_numpy(s_inputs_np).unsqueeze(0)
    z_t = torch.from_numpy(z_trunk_np).unsqueeze(0)
    x_t = torch.from_numpy(x_pred_np).unsqueeze(0)

    # Apply official boltz2.py pre-masking: z_affinity = z * cross_pair_mask[:, :, None]
    rec_m = (mol_type[0] == 0).float()
    lig_m = aff_mask[0].float()
    cross_m = lig_m[:, None] * rec_m[None, :] + rec_m[:, None] * lig_m[None, :] + lig_m[:, None] * lig_m[None, :]
    z_aff = z_t * cross_m[None, :, :, None]

    with torch.no_grad():
        out1 = mod1(s_inputs=s_t, z=z_aff, x_pred=x_t, feats=feats, multiplicity=1, use_kernels=False)
        out2 = mod2(s_inputs=s_t, z=z_aff, x_pred=x_t, feats=feats, multiplicity=1, use_kernels=False)

    val1 = float(out1["affinity_pred_value"].item())
    prob1 = float(torch.sigmoid(out1["affinity_logits_binary"]).item())
    val2 = float(out2["affinity_pred_value"].item())
    prob2 = float(torch.sigmoid(out2["affinity_logits_binary"]).item())
    ens_val = 0.5 * (val1 + val2)
    ens_prob = 0.5 * (prob1 + prob2)

    # Run zfold --model boltz2 --boltz2-aff-oracle
    cmd = [
        str(zfold_bin),
        "--model", "boltz2",
        "--sequence", seq,
        "--smiles", smiles,
        "--recycles", "0",
        "--boltz2-aff-oracle", str(out_dir),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # Parse zfold metrics
    zf = {}
    for line in (out_dir / "zfold_aff_metrics.txt").read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            zf[k.strip()] = float(v.strip())

    # Official MW correction using exact zchem MW reported by zfold (verify MW matches Aspirin 180.159)
    mw = zf["mw"]
    assert abs(mw - 180.159) < 0.05, f"Unexpected Aspirin MW: {mw}"
    ens_val_mw = 1.03525938 * ens_val - 0.59992683 * (mw ** 0.3) + 2.83288489

    z_mod1_zf = np.fromfile(out_dir / "zfold_aff_z_mod1.bin", dtype=np.float32).reshape(T, T, 128)
    z_mod2_zf = np.fromfile(out_dir / "zfold_aff_z_mod2.bin", dtype=np.float32).reshape(T, T, 128)

    r1 = rel_l2(z_mod1_zf, captured["z_mod1"])
    r2 = rel_l2(z_mod2_zf, captured["z_mod2"])
    m1 = float(np.max(np.abs(z_mod1_zf - captured["z_mod1"])))
    m2 = float(np.max(np.abs(z_mod2_zf - captured["z_mod2"])))

    print("\n=== Boltz-2 Affinity FP32 Oracle Parity (zfold Metal vs PyTorch CPU) ===")
    print(f"z_mod1 (8 layers): rel_L2 = {r1:.3e}, max_abs = {m1:.3e}")
    print(f"z_mod2 (4 layers): rel_L2 = {r2:.3e}, max_abs = {m2:.3e}")
    checks = [
        ("val1", zf["iso_val1"], val1),
        ("prob1", zf["iso_prob1"], prob1),
        ("val2", zf["iso_val2"], val2),
        ("prob2", zf["iso_prob2"], prob2),
        ("ens_val", zf["iso_ens_val"], ens_val),
        ("ens_prob", zf["iso_ens_prob"], ens_prob),
        ("ens_val_mw", zf["iso_ens_val_mw"], ens_val_mw),
    ]
    max_scalar_err = 0.0
    for name, zv, pv in checks:
        err = abs(zv - pv)
        max_scalar_err = max(max_scalar_err, err)
        print(f"  {name:12s}: zfold={zv:+.7f}  pytorch={pv:+.7f}  abs_err={err:.3e}")

    assert r1 < 1e-5, f"z_mod1 rel_L2 too large: {r1}"
    assert r2 < 1e-5, f"z_mod2 rel_L2 too large: {r2}"
    assert max_scalar_err < 1e-5, f"Scalar abs_err too large: {max_scalar_err}"
    print("\nPASS: Exact FP32 oracle parity verified against official PyTorch Boltz-2 AffinityModule!")


if __name__ == "__main__":
    main()
