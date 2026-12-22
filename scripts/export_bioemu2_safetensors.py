#!/usr/bin/env python3
"""Export official microsoft/bioemu2 (bioemu2-preview) checkpoint to zfold safetensors format.

Reads `~/.cache/bioemu2/checkpoint.ckpt` (and `config.yaml`) and writes:
  - `~/.cache/zfold/bioemu2/model.safetensors` (FP32, `module.` prefix stripped)
  - `~/.cache/zfold/bioemu2/config.json`
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path.home() / ".cache/bioemu2/checkpoint.ckpt",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / ".cache/zfold/bioemu2",
    )
    args = parser.parse_args()

    t0 = time.time()
    print(f"Loading {args.ckpt} ...")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd_raw = ckpt["model_ema"]

    tensors: dict[str, torch.Tensor] = {}
    for k, v in sd_raw.items():
        if not k.startswith("module."):
            continue
        name = k[len("module.") :]
        tensors[name] = v.detach().to(dtype=torch.float32).contiguous()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_st = args.out_dir / "model.safetensors"
    save_file(tensors, str(out_st))

    cfg = {
        "model": "bioemu2-preview",
        "atom_s": 128,
        "atom_z": 16,
        "token_s": 384,
        "token_z": 256,
        "s_input_dim": 455,
        "msa_s": 128,
        "msa_blocks": 4,
        "pairmixer_blocks": 48,
        "a_s": 768,
        "diffusion_layers": 16,
        "atom_heads": 4,
        "token_heads": 16,
        "window_q": 32,
        "window_k": 128,
        "num_bins_distogram": 64,
        "sigma_min": 0.0004,
        "sigma_max": 160.0,
        "sigma_data": 16.0,
        "num_tensors": len(tensors),
    }
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    size_mb = out_st.stat().st_size / (1024 * 1024)
    print(f"Exported {len(tensors)} tensors ({size_mb:.1f} MiB) to {out_st} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
