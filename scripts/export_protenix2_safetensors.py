#!/usr/bin/env python3
"""Export ByteDance Protenix-2 v2.0.0 PyTorch checkpoint (.pt) to standard .safetensors."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from safetensors.torch import save_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src",
        default=os.path.expanduser("~/.cache/protenix2/protenix_base_default_v2.0.0.pt"),
    )
    ap.add_argument(
        "--dst",
        default=os.path.expanduser("~/.cache/zfold/protenix2/model.safetensors"),
    )
    args = ap.parse_args()

    ckpt = torch.load(args.src, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        name = k[7:] if k.startswith("module.") else k
        out[name] = v.detach().to(torch.float32).contiguous()

    dst = Path(args.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst))
    total_mb = sum(t.numel() * 4 for t in out.values()) / (1024 * 1024)
    print(f"Exported {len(out)} FP32 tensors ({total_mb:.1f} MiB) -> {dst}")


if __name__ == "__main__":
    main()
