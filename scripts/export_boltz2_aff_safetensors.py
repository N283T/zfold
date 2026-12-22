#!/usr/bin/env python3
"""Export Boltz-2 Affinity head weights (affinity_module1 & affinity_module2)
from official `boltz2_aff.ckpt` to `~/.cache/zfold/boltz2/affinity.safetensors`.

All 4,953 trunk/diffusion/confidence tensors in `boltz2_aff.ckpt` are bitwise
identical to `boltz2_conf.ckpt` (`model.safetensors`), so this exports only the
520 affinity-specific tensors (~25 MB) with zero duplication.

Usage:
    python3 scripts/export_boltz2_aff_safetensors.py \
        --ckpt ~/.cache/zfold/boltz2/boltz2_aff.ckpt \
        --out ~/.cache/zfold/boltz2/affinity.safetensors
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

import torch
from safetensors.torch import save_file


class _StubObj(dict):
    def __setstate__(self, state):
        if isinstance(state, dict):
            self.update(state)


def _install_unpickle_stubs() -> None:
    for mod_name in [
        "omegaconf",
        "omegaconf.dictconfig",
        "omegaconf.listconfig",
        "omegaconf.base",
        "omegaconf.nodes",
        "omegaconf.basecontainer",
        "pytorch_lightning",
        "pytorch_lightning.callbacks",
        "pytorch_lightning.callbacks.model_checkpoint",
    ]:
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__getattr__ = lambda name: type(name, (_StubObj,), {})
            sys.modules[mod_name] = m


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Boltz-2 affinity heads to safetensors")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path.home() / ".cache/zfold/boltz2/boltz2_aff.ckpt",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path.home() / ".cache/zfold/boltz2/affinity.safetensors",
    )
    args = parser.parse_args()

    _install_unpickle_stubs()
    print(f"Loading {args.ckpt} ...")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd: dict[str, torch.Tensor] = ckpt["state_dict"]

    tensors: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("affinity_module1.") or k.startswith("affinity_module2."):
            tensors[k] = v.detach().contiguous().to(torch.float32)

    if not tensors:
        raise RuntimeError("No affinity_module1/2 tensors found in checkpoint!")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out))
    mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Saved {len(tensors)} affinity tensors ({mb:.1f} MiB) -> {args.out}")


if __name__ == "__main__":
    main()
