# Model Weights, Storage & Licenses

`zfold` **never bundles pretrained model weights**. You must download weights from their official upstream repositories (accepting any required terms) and, for PyTorch/JAX checkpoints, export them to `.safetensors` using the helper scripts in `scripts/`.

## Setup & Diagnostics

```bash
# Inspect GPU, Metal 4 MPP, checkpoints, and weight caches
./zig-out/bin/zfold --doctor

# List upstream sources, licenses, and readiness status
./zig-out/bin/zfold --setup-weights

# Download direct safetensors checkpoints (af2, af2-multimer, esmfold2)
./zig-out/bin/zfold --setup-weights --model af2,af2-multimer,esmfold2
```

## Default Local Weight Paths

| Model | Default Path | Override Flag | Source / Export Script |
|---|---|---|---|
| **AlphaFold 2** | `~/.cache/zfold/af2/model_1_ptm.safetensors`, `model_1_multimer_v3.safetensors` | `--af2-weights` | Direct download from [`biofold-jl/alphafold2`](https://huggingface.co/biofold-jl/alphafold2) |
| **OpenFold** | `~/.cache/zfold/openfold/model.safetensors` | `--openfold-weights` | `scripts/export_openfold_safetensors.py` (`finetuning_no_templ_ptm_1.pt`) |
| **AlphaFold 3** | `~/.cache/zfold/af3/model.safetensors` | `--af3-dir` | `scripts/export_af3_safetensors.py` (`af3.bin.zst`) |
| **Boltz-2** | `~/.cache/zfold/boltz2/model.safetensors` (+ `affinity.safetensors` [`33.4 MiB`]) | `--boltz2-dir`, `--boltz2-aff` | `scripts/export_boltz2_safetensors.py` (`boltz2_conf.ckpt`), `scripts/export_boltz2_aff_safetensors.py` (`boltz2_aff.ckpt`) |
| **BioEmu2** | `~/.cache/zfold/bioemu2/model.safetensors` | `--bioemu2-dir` | `scripts/export_bioemu2_safetensors.py` (`checkpoints/bioemu2-preview/checkpoint.ckpt`) |
| **ESMFold2** | `~/.cache/zfold/esmfold2/model.safetensors` (+ `ESMC-6B`) | `--esmfold2-dir` | Direct download from [`biohub/ESMFold2-Experimental-Fast`](https://huggingface.co/biohub/ESMFold2-Experimental-Fast) |
| **Protenix-2** | `~/.cache/zfold/protenix2/model.safetensors` | `--protenix2-dir` | `scripts/export_protenix2_safetensors.py` (`protenix_base_default_v2.0.0.pt`) |
| **Chai-1** | `~/.cache/zfold/chai1/{model,esm2_3b}.safetensors` | `--chai1-dir` | `scripts/export_chai1_safetensors.py` (`models_v2/*.pt` + `traced_sdpa_esm2_t36_3B_UR50D_fp16.pt`) |
| **SimpleFold2 & PLMs** | `~/.cache/simplefold2/{e1-600m,esmc-6b,simplefold2_{155m,410m,850m,3b},simplefold2_confidence}` | `--cache-dir` | Official Hugging Face repos (`Profluent-Bio/E1-600m`, `biohub/ESMC-6B`, `apple/SimpleFold2`) |

### Pre-Quantizing Checkpoints (Optional)

Reduce disk usage `2.7×–3.9×` and avoid cold-start CPU quantization (especially helpful on CUDA/WSL2):

```bash
uv run --with torch --with safetensors --with numpy python3 scripts/quantize_safetensors.py \
  ~/.cache/zfold/boltz2/model.safetensors ~/.cache/zfold/boltz2_q8/model.safetensors --bits 8
```

## Weight Cache Environment Variables & Disk Usage

`zfold` writes packed zero-copy `mmap` caches beside each checkpoint (or under `ZFOLD_WEIGHT_CACHE_DIR`):

- Pattern: `<src_path>.zfold_wcache_v1_{bf16,f32,q8,q4}[_mpp].bin`
- `ZFOLD_NO_WEIGHT_CACHE=1` — disable cache reads and writes
- `ZFOLD_WEIGHT_CACHE_DIR=/path` — store caches in a separate directory (e.g. a faster SSD)
- Manage via `--list-cache`, `--warm-cache`, `--clear-cache`, `--no-weight-cache`, `--rebuild-weight-cache` (never deletes `.safetensors`).

Example cache sizes (M5 Ultra, `ReleaseFast`): `ESMC-6B Q8` `6.7G`, `ESM2-3B Q8` `3.0G`, `Boltz-2 BF16` `1.5G`, `BioEmu2 BF16` `1.1G`, `Protenix-2 BF16` `889M`, `AlphaFold 3 BF16` `703M`, `AlphaFold 2 BF16` `179M`, `OpenFold BF16` `178M`.

## Upstream Licenses & Commercial-Use Summary

See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) for the complete table and disclaimers. Highlights:

- **Permissive (code & weights)**: Boltz-2 (MIT), BioEmu2 (MIT + Microsoft AUP), OpenFold (Apache 2.0), Chai-1 `v0.4.2+` (Apache 2.0), AlphaFold 2 weights (CC BY 4.0, attribution required), ESMFold2 (MIT + Biohub AUP), ESM2-3B (MIT), E1-600M (Profluent-E1 Clickthrough, attribution required).
- **Verify checkpoint source**: `biohub/ESMC-6B` is MIT; legacy EvolutionaryScale releases use the Cambrian Open License.
- **Non-commercial / restricted weights**:
  - **AlphaFold 3**: DeepMind AlphaFold 3 Model Parameters Terms of Use (**non-commercial only**; requires approval).
  - **SimpleFold2**: Apple Machine Learning Research Model License (**non-commercial research only**).
  - **Protenix-2**: ByteDance `protenix-v2` checkpoints are **proprietary / restricted** (code and v1 weights are Apache 2.0).

This document is informational and not legal advice; always verify the official license text accompanying each checkpoint.
