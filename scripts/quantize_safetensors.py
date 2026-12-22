#!/usr/bin/env python3
"""Offline safetensors quantizer for zfold (Q8 symmetric & Q4 affine).

Creates pre-quantized `.safetensors` files (or sharded directories like ESMC-6B) that
`zfold` loads with zero conversion overhead via direct memcpy into fused Metal GEMM buffers:
  - Q8 (`--bits 8`): `I8` weights `[N, K]` + `F32` `<name>__q_scale` (`[N, K/32]` for G=32
    or `[N]` with `--per-channel`, matching `colabfold-metal` / `af3-any-model` layout).
  - Q4 (`--bits 4`): `U8` nibble-packed weights `[N, K/2]` + `F16` `<name>__q_scale_bias`
    (`[N, K/32, 2]` as `(scale, bias)` pairs, Apple MLX affine 4-bit layout).

Usage:
  uv run --with torch --with safetensors --with numpy python3 scripts/quantize_safetensors.py \
      ~/.cache/zfold/boltz2/model.safetensors ~/.cache/zfold/boltz2/model_q8.safetensors --bits 8
  uv run --with torch --with safetensors --with numpy python3 scripts/quantize_safetensors.py \
      ~/.cache/simplefold2/esmc-6b ~/.cache/zfold/esmc-6b-q4 --bits 4
"""

import argparse
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

SKIP_SUBSTRINGS = (
    "embed",
    "norm",
    "plddt",
    "pae",
    "pde",
    "distogram",
    "pos_update",
    "r_to_q",
    "velocity",
    "adaln",
    "adaLN",
    "time_embed",
    "confidence_heads",
    "affinity_heads",
    "lm_head",
)


def should_quantize(name: str, tensor: torch.Tensor, include_all: bool) -> bool:
    if tensor.ndim != 2 or not name.endswith(".weight"):
        return False
    rows, cols = tensor.shape
    if rows < 64 or cols < 64 or (cols % 32) != 0:
        return False
    if not include_all:
        low = name.lower()
        for sub in SKIP_SUBSTRINGS:
            if sub.lower() in low:
                return False
    return True


def quantize_q8(w: torch.Tensor, per_channel: bool) -> tuple[torch.Tensor, torch.Tensor]:
    wf = w.float()
    rows, cols = wf.shape
    if per_channel:
        amax = wf.abs().amax(dim=1)
        scale = torch.where(amax > 0, amax / 127.0, torch.zeros_like(amax))
        inv = torch.where(amax > 0, 127.0 / amax, torch.zeros_like(amax))
        q = torch.clamp(torch.round(wf * inv[:, None]), -127, 127).to(torch.int8)
        return q.contiguous(), scale.to(torch.float32).contiguous()
    g = cols // 32
    wg = wf.reshape(rows, g, 32)
    amax = wg.abs().amax(dim=2)
    scale = torch.where(amax > 0, amax / 127.0, torch.zeros_like(amax))
    inv = torch.where(amax > 0, 127.0 / amax, torch.zeros_like(amax))
    q = torch.clamp(torch.round(wg * inv[:, :, None]), -127, 127).to(torch.int8).reshape(rows, cols)
    return q.contiguous(), scale.to(torch.float32).contiguous()


def quantize_q4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    wf = w.float()
    rows, cols = wf.shape
    g = cols // 32
    wg = wf.reshape(rows, g, 32)
    vmin = wg.amin(dim=2)
    vmax = wg.amax(dim=2)
    bias_h = vmin.to(torch.float16)
    bias_f = bias_h.float()
    rng = vmax - bias_f
    scale_h = torch.where(rng > 0, (rng / 15.0).to(torch.float16), torch.zeros_like(bias_h))
    scale_f = scale_h.float()
    inv = torch.where(scale_f > 0, 1.0 / scale_f, torch.zeros_like(scale_f))
    q = torch.clamp(torch.round((wg - bias_f[:, :, None]) * inv[:, :, None]), 0, 15).to(torch.uint8)
    # Pack pairs: low nibble = even k, high nibble = odd k
    q_pairs = q.reshape(rows, cols // 2, 2)
    packed = (q_pairs[:, :, 0] | (q_pairs[:, :, 1] << 4)).contiguous()
    sb = torch.stack([scale_h, bias_h], dim=-1).contiguous()  # [rows, g, 2] float16
    return packed, sb


def quantize_file(src: Path, dst: Path, bits: int, per_channel: bool, include_all: bool) -> tuple[int, int, int, int]:
    sd = load_file(str(src))
    out: dict[str, torch.Tensor] = {}
    n_quant = 0
    n_keep = 0
    in_bytes = 0
    out_bytes = 0
    for k, v in sd.items():
        in_bytes += v.numel() * v.element_size()
        if should_quantize(k, v, include_all):
            if bits == 8:
                q, sc = quantize_q8(v, per_channel=per_channel)
                out[k] = q
                out[k + "__q_scale"] = sc
                out_bytes += q.numel() * q.element_size() + sc.numel() * sc.element_size()
            else:
                q, sb = quantize_q4(v)
                out[k] = q
                out[k + "__q_scale_bias"] = sb
                out_bytes += q.numel() * q.element_size() + sb.numel() * sb.element_size()
            n_quant += 1
        else:
            out[k] = v
            out_bytes += v.numel() * v.element_size()
            n_keep += 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst))
    return n_quant, n_keep, in_bytes, out_bytes


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-quantize zfold safetensors to Q8 or Q4.")
    ap.add_argument("src", type=Path, help="Input .safetensors file or directory")
    ap.add_argument("dst", type=Path, help="Output .safetensors file or directory")
    ap.add_argument("--bits", type=int, choices=[4, 8], default=8)
    ap.add_argument("--per-channel", action="store_true", help="Use per-channel INT8 (colabfold-metal style)")
    ap.add_argument("--include-all", action="store_true", help="Quantize all eligible 2D .weight tensors")
    args = ap.parse_args()

    if args.src.is_dir():
        shards = sorted(p for p in args.src.glob("*.safetensors") if p.name != "confidence.safetensors")
        assert shards, f"No .safetensors found in {args.src}"
        tot_q = tot_k = tot_in = tot_out = 0
        for sh in shards:
            nq, nk, ib, ob = quantize_file(sh, args.dst / sh.name, args.bits, args.per_channel, args.include_all)
            tot_q += nq
            tot_k += nk
            tot_in += ib
            tot_out += ob
        print(
            f"Quantized {len(shards)} shard(s) ({tot_q} quantized, {tot_k} kept): "
            f"{tot_in / 1e6:.1f} MB -> {tot_out / 1e6:.1f} MB ({tot_in / max(tot_out, 1):.2f}x smaller)"
        )
    else:
        nq, nk, ib, ob = quantize_file(args.src, args.dst, args.bits, args.per_channel, args.include_all)
        print(
            f"Quantized {args.src.name} ({nq} quantized, {nk} kept): "
            f"{ib / 1e6:.1f} MB -> {ob / 1e6:.1f} MB ({ib / max(ob, 1):.2f}x smaller)"
        )


if __name__ == "__main__":
    main()
