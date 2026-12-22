#!/usr/bin/env python3
"""Export Chai-1 v2 TorchScript checkpoints + ESM2-3B to safetensors for zfold.

Outputs:
  ~/.cache/zfold/chai1/model.safetensors   (~1.1 GiB, FP32)
  ~/.cache/zfold/chai1/esm2_3b.safetensors (~5.3 GiB, F16/BF16, skipping lm_head)
"""

import argparse
import os
import torch
from safetensors.torch import save_file


def export_chai1(src_dir: str, out_path: str):
    parts = [
        ("fe", "feature_embedding.pt"),
        ("bond", "bond_loss_input_proj.pt"),
        ("tok", "token_embedder.pt"),
        ("trunk", "trunk.pt"),
        ("diff", "diffusion_module.pt"),
        ("conf", "confidence_head.pt"),
    ]
    tensors = {}
    for prefix, fname in parts:
        p = os.path.join(src_dir, fname)
        m = torch.jit.load(p, map_location="cpu")
        sd = m.state_dict()
        for k, v in sd.items():
            # Skip template-only weights to keep checkpoint compact if desired,
            # or keep all for completeness (templates are < 1 MB).
            t = v.detach().cpu().contiguous()
            if t.is_floating_point():
                t = t.float()
            tensors[f"{prefix}.{k}"] = t
        print(f"  loaded {fname}: {len(sd)} tensors")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    save_file(tensors, out_path)
    print(f"Wrote {out_path} ({len(tensors)} tensors, {os.path.getsize(out_path)/1e6:.1f} MB)")


def export_esm2(src_path: str, out_path: str):
    m = torch.jit.load(src_path, map_location="cpu")
    sd = m.state_dict()
    tensors = {}
    for k, v in sd.items():
        if k.startswith("lm_head."):
            continue
        t = v.detach().cpu().contiguous()
        # Keep 2D projection weights in F16 (matches source) and norms/biases/inv_freq in F32
        if t.ndim <= 1 or "embed_tokens" in k:
            t = t.float()
        tensors[k] = t
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    save_file(tensors, out_path)
    print(f"Wrote {out_path} ({len(tensors)} tensors, {os.path.getsize(out_path)/1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chai-dir", default=os.path.expanduser("~/.cache/chai1/models_v2"))
    ap.add_argument("--esm2-pt", default=os.path.expanduser("~/.cache/chai1/esm/traced_sdpa_esm2_t36_3B_UR50D_fp16.pt"))
    ap.add_argument("--out-dir", default=os.path.expanduser("~/.cache/zfold/chai1"))
    args = ap.parse_args()

    export_chai1(args.chai_dir, os.path.join(args.out_dir, "model.safetensors"))
    export_esm2(args.esm2_pt, os.path.join(args.out_dir, "esm2_3b.safetensors"))


if __name__ == "__main__":
    main()
