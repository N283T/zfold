#!/usr/bin/env python3
"""Compare zfold Boltz-2 GPU tensors against official PyTorch CPU FP32 oracle."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np


def compare(name: str, ref: np.ndarray, got: np.ndarray) -> None:
    r = ref.astype(np.float64).ravel()
    g = got.astype(np.float64).ravel()
    assert r.shape == g.shape, f"{name}: shape mismatch {r.shape} vs {g.shape}"
    diff = np.abs(r - g)
    rel_l2 = np.linalg.norm(r - g) / (np.linalg.norm(r) + 1e-12)
    cos = np.dot(r, g) / (np.linalg.norm(r) * np.linalg.norm(g) + 1e-12)
    print(
        f"  {name:18s} shape={str(ref.shape):16s} "
        f"cos={cos:.8f}  rel_L2={rel_l2:.3e}  max_abs={diff.max():.3e}  rmse={np.sqrt((diff**2).mean()):.3e}"
    )


def main() -> None:
    odir = Path("/tmp/boltz2_oracle_1l2y")
    summary = json.loads((odir / "summary.json").read_text())

    # Convert oracle .npy inputs to raw float32 .bin for zfold --boltz2-oracle
    for stem in ["ref_pos", "step0_r_noisy", "sample_coords"]:
        arr = np.load(odir / f"{stem}.npy").astype(np.float32)
        arr.tofile(odir / f"{stem}.bin")

    cmd = [
        str(Path(__file__).resolve().parent.parent / "zig-out/bin/zfold"),
        "--model", "boltz2",
        "--sequence", summary["seq"],
        "--recycles", str(summary["recycles"]),
        "--steps", "20",
        "--seed", "42",
        "--boltz2-oracle", str(odir),
        "-o", str(odir / "zfold_1l2y.cif"),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    print("\n=== Stage-by-stage Parity: zfold (Zig+Metal FP32) vs Official Boltz-2 (PyTorch CPU FP32) ===")
    pairs = [
        ("s_inputs", "s_inputs.npy", "zfold_s_inputs.bin"),
        ("z_init", "z_init.npy", "zfold_z_init.bin"),
        ("s_trunk", "s_trunk.npy", "zfold_s_trunk.bin"),
        ("z_trunk", "z_trunk.npy", "zfold_z_trunk.bin"),
        ("pdistogram", "pdistogram.npy", "zfold_pdistogram.bin"),
        ("diff_q", "diff_q.npy", "zfold_diff_q.bin"),
        ("diff_c", "diff_c.npy", "zfold_diff_c.bin"),
        ("step0_denoised", "step0_denoised.npy", "zfold_step0_denoised.bin"),
        ("plddt (0..100)", "plddt.npy", "zfold_plddt.bin"),
    ]
    for label, ref_f, got_f in pairs:
        ref = np.load(odir / ref_f)
        if label.startswith("plddt"):
            ref = ref * 100.0
        got = np.fromfile(odir / got_f, dtype=np.float32).reshape(ref.shape)
        compare(label, ref, got)

    print(
        f"\nOracle summary: pLDDT={summary['complex_plddt']*100:.2f} "
        f"pTM={summary['ptm']:.4f} ipTM={summary['iptm']:.4f} gPDE={summary['complex_pde']:.4f}"
    )


if __name__ == "__main__":
    main()
