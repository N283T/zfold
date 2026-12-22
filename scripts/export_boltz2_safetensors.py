#!/usr/bin/env python3
"""Export official Boltz-2 checkpoint (.ckpt) to zfold safetensors + config.json.

Usage:
    python3 scripts/export_boltz2_safetensors.py \
        --ckpt ~/.cache/boltz/boltz2_conf.ckpt \
        --out-dir ~/.cache/zfold/boltz2
"""

from __future__ import annotations

import argparse
import json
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
    """Allow torch.load of Lightning checkpoints without omegaconf/lightning installed."""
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


def _unwrap(x):
    if isinstance(x, _StubObj):
        if "_val" in x:
            return _unwrap(x["_val"])
        if "_content" in x:
            return _unwrap(x["_content"])
        return {k: _unwrap(v) for k, v in x.items() if not k.startswith("_")}
    if isinstance(x, dict):
        return {k: _unwrap(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_unwrap(v) for v in x]
    return x


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Boltz-2 ckpt to safetensors")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path.home() / ".cache/boltz/boltz2_conf.ckpt",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / ".cache/zfold/boltz2",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Store 2D projection weights as bf16 to halve file size",
    )
    args = parser.parse_args()

    _install_unpickle_stubs()
    print(f"Loading {args.ckpt} ...")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hp = _unwrap(ckpt.get("hyper_parameters", {}))
    sd: dict[str, torch.Tensor] = ckpt["state_dict"]

    tensors: dict[str, torch.Tensor] = {}
    skipped_aliases = 0
    for k, v in sd.items():
        # DiffusionTransformerLayer aliases output_projection_linear into output_projection.0
        if ".output_projection_linear." in k:
            alias = k.replace(".output_projection_linear.", ".output_projection.0.")
            assert alias in sd, f"Missing expected alias {alias} for {k}"
            assert torch.equal(v, sd[alias]), f"Alias mismatch: {k} vs {alias}"
            skipped_aliases += 1
            continue
        t = v.detach().contiguous()
        if args.bf16 and t.ndim == 2 and t.dtype == torch.float32:
            t = t.to(torch.bfloat16)
        else:
            t = t.to(torch.float32)
        tensors[k] = t

    args.out_dir.mkdir(parents=True, exist_ok=True)
    st_path = args.out_dir / ("model_bf16.safetensors" if args.bf16 else "model.safetensors")
    cfg_path = args.out_dir / "config.json"

    print(
        f"Saving {len(tensors)} tensors (skipped {skipped_aliases} exact aliases) "
        f"-> {st_path}"
    )
    save_file(tensors, str(st_path))

    cfg = {
        "model": "boltz2",
        "atom_s": hp["atom_s"],
        "atom_z": hp["atom_z"],
        "token_s": hp["token_s"],
        "token_z": hp["token_z"],
        "atom_feature_dim": hp["atom_feature_dim"],
        "atoms_per_window_queries": hp["atoms_per_window_queries"],
        "atoms_per_window_keys": hp["atoms_per_window_keys"],
        "num_bins": hp["num_bins"],
        "embedder_args": hp["embedder_args"],
        "msa_args": hp["msa_args"],
        "pairformer_args": hp["pairformer_args"],
        "score_model_args": hp["score_model_args"],
        "diffusion_process_args": hp["diffusion_process_args"],
        "confidence_model_args": hp["confidence_model_args"],
        "template_args": hp["template_args"],
        "bond_type_feature": hp.get("bond_type_feature", True),
        "fix_sym_check": hp.get("fix_sym_check", True),
        "cyclic_pos_enc": hp.get("cyclic_pos_enc", True),
        "conditioning_cutoff_min": hp.get("conditioning_cutoff_min", 4.0),
        "conditioning_cutoff_max": hp.get("conditioning_cutoff_max", 20.0),
        "use_no_atom_char": hp.get("use_no_atom_char", False),
        "use_atom_backbone_feat": hp.get("use_atom_backbone_feat", False),
        "use_residue_feats_atoms": hp.get("use_residue_feats_atoms", False),
        "inference_defaults": {
            "recycling_steps": 3,
            "sampling_steps": 200,
            "noise_scale": 1.003,
            "step_scale": 1.5,
        },
    }
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    size_mb = st_path.stat().st_size / (1024 * 1024)
    print(f"Done! {st_path} ({size_mb:.1f} MiB), {cfg_path}")


if __name__ == "__main__":
    main()
