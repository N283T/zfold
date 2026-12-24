# zfold

[![Status: Alpha](https://img.shields.io/badge/status-alpha%20%2F%20active%20development-orange)](#alpha-status)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25614946.svg)](https://doi.org/10.5281/zenodo.25614946)
[![Zig 0.17.1](https://img.shields.io/badge/zig-0.17.1-f7a41d)](https://ziglang.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Standalone multi-model biomolecular structure prediction and equilibrium ensemble engine written in **pure Zig 0.17.1** with native **Apple Metal GPU** (MSL 3.1 + Metal 4 TensorOps MPP), **NVIDIA CUDA GPU** (`dlopen` + NVRTC + cuBLAS + inline-PTX Tensor Core FA-2), and **cross-platform multi-threaded SIMD CPU** backends (`--device auto|metal|cuda|cpu`, macOS & Linux `x86_64`/`aarch64`).

**Zero Python, PyTorch, MLX, RDKit, Xcode CLI, or compile-time CUDA SDK dependencies.** Only [`zchem`](https://github.com/N283T/zchem) is used for pure-Zig cheminformatics.

> [!WARNING]
> <a id="alpha-status"></a>**Alpha / Active Development:** `zfold` is experimental software under active development. CLI flags, cache formats, and internal APIs may change. **Platform focus:** development and kernel optimization currently prioritize **macOS / Apple Silicon (Metal)**; the NVIDIA CUDA (Linux/WSL2) and SIMD CPU backends are functional and tested but less heavily tuned. Pretrained model weights are **not bundled** and remain governed by their respective upstream licenses (including non-commercial restrictions on AlphaFold 3, SimpleFold2, and Protenix-2 v2 weights — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

## Supported Models

9 folding architectures and 3 standalone protein language models (PLMs) inside a single `~1.5 MB` native binary (full details & FP32 oracle parity in [docs/models.md](docs/models.md)):

| Model | Flag | Params | Modalities / Highlights |
|---|---|---:|---|
| **Apple SimpleFold2** | `--model 155m\|410m\|850m\|3b` | up to 9.6B | Proteins & multimers, A3M MSA, `ConfidenceHead` |
| **Boltz-2** (+ Affinity) | `--model boltz2` (`--affinity`) | 521M (+8.4M) | Protein/DNA/RNA/SMILES/CCD, MSA, templates, cyclic, universal `boltz2_aff` |
| **Microsoft BioEmu2** | `--model bioemu2` | 512M | Equilibrium ensembles & structure prediction (all-atom) |
| **DeepMind AlphaFold 2** | `--model af2\|af2-multimer` | 93M | Monomer & multimer v3, templates, MSA, `pLDDT`/`pTM`/`ipTM`/`ipSAE` |
| **OpenFold** | `--model openfold\|of` | 93M | Template-free Evoformer + IPA (`0.37 s` fold on `1UBQ`, `100 MiB` Q8) |
| **DeepMind AlphaFold 3** | `--model af3` | 368M | All-atom complex predictor, templates, MSA, `ipSAE`, `PoseBusters`, affinity |
| **Biohub ESMFold2** | `--model esmfold2\|ef2` | 6.2B | Zero-MSA all-atom folding (`ESMC-6B` + 4×24 pair trunk + EDM) |
| **ByteDance Protenix-2** | `--model protenix2\|px2` | 464M | Scaled AF3 (`c_z=256`, `c_m=128`), all-atom complexes |
| **Chai Discovery Chai-1** | `--model chai1` | 3.1B | `ESM2-3B`-augmented all-atom predictor, Heun EDM |
| **Standalone PLMs** | `--model esmc\|esm2\|e1` | 600M–6B | Single-seq & 1×-load FASTA batch embeddings (`f32`/`bf16`/`f16`) |

## Key Capabilities

- **Compute Backends & Quantization:** Native Metal 4 TensorOps MPP (up to `81.7 TFLOP/s` BF16), runtime CUDA/NVRTC/cuBLAS + Tensor Core FlashAttention-2, multi-threaded SIMD/AMX CPU, fused INT8 (`--q8`) / INT4 (`--q4`) up to **3.2× less VRAM**, and bit-exact zero-copy `mmap` weight caching (`WeightCache`). See [docs/backends.md](docs/backends.md).
- **Inputs & Design Workflows:** Unified YAML & official AF3 JSON (`--input`), real templates (`--template`), cyclic peptides (`--cyclic`), covalent bonds, native Boltz-2 & universal `--pocket` / `--contact`, **PATCHR++** loop inpainting (`--inpaint`), **RGI** restraint-guided inference (`--restraints`), direct crystal affinity (`--input-structure --affinity`), **ShellFold++** symmetry & Caspar–Klug capsids (`--symmetry`), **Boltz-GenFree** & universal batch screening (`--screen`), multi-model consensus ensembles, **ipSAE/pDockQ2/LIS**, **PoseBusters** (10/10 zero-RDKit checks), trunk embedding reuse (`--embed-only` / `--load-emb`), and resident stdio/HTTP servers (`--serve`, `--serve-http`). See [docs/features.md](docs/features.md).

## Quick Start

Requires **Zig `0.17.1`** (`zchem` is fetched automatically from GitHub via `build.zig.zon`).

```bash
git clone https://github.com/N283T/zfold.git && cd zfold
zig build -Doptimize=ReleaseFast
zig build test --summary all

# Check GPU, Metal 4 MPP / CUDA / CPU, checkpoints, and weight caches
./zig-out/bin/zfold --doctor

# Inspect upstream weight sources & licenses (direct download for af2, af2-multimer, esmfold2)
./zig-out/bin/zfold --setup-weights
./zig-out/bin/zfold --setup-weights --model af2,esmfold2

# Fold a protein (zero-MSA)
./zig-out/bin/zfold --model esmfold2 --q8 \
  --sequence GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE \
  -o 6mrr_ef2.cif

# Fold a protein-ligand complex with binding affinity + PoseBusters
./zig-out/bin/zfold --model boltz2 --bf16 \
  --sequence AEAGITGTWYNQLGSTFIVTAGADGALTGTYESAVGNAESRYVLTGRYDSAPATDGSGTALGWTVAWKNNYRNAHSATTWSGQYVGGAEARINTQWLLTSGTTEANAWKSTLVGHDTFTKVKPSAAS \
  --smiles "OC(=O)CCCC[C@@H]1SC[C@@H]2NC(=O)N[C@H]12" --affinity -o strep_biotin.cif

# GPU-accelerated LoRA fine-tuning for SimpleFold2 (zero Python/PyTorch)
./zig-out/bin/zfold finetune --model 155m --device auto --data target.cif.gz --steps 100 -o lora.safetensors
# Optional: precompute frozen E1-600M + ESMC-6B embeddings once per structure
./zig-out/bin/zfold finetune --model 155m --device auto --live-plm --data target.cif.gz --steps 100 -o lora.safetensors

# Run a resident multi-model HTTP/1.1 server (eliminates load & page-wire latency on req #2+)
./zig-out/bin/zfold --serve-http 127.0.0.1:18765 --model openfold,esmfold2 --q8
```

For Linux/WSL2 CUDA builds, cross-compile or build natively with `zig build -Dtarget=x86_64-linux-gnu -Doptimize=ReleaseFast` and run with `--device cuda` (or `--device auto`).

## Benchmark Highlights

Measured with `ReleaseFast` on **Apple M5 Ultra (96 GiB)** and **NVIDIA RTX 5080 (16 GiB, WSL2)** (full tables, parity numbers, and methodology caveats in [docs/benchmarks.md](docs/benchmarks.md)):

| Scenario | Platform / Mode | Result | Notes |
|---|---|---:|---|
| **Boltz-2 `1UBQ`** (`L=76, r=3, 200s`) | M5 Ultra BF16 MPP v5 + `WeightCache` | **`1.49 s`** (load `17 ms`) | `pLDDT 90.36`, `pTM 0.8937`; `1.15×` faster total vs `cf-af3` INT8 (`1.71 s`) |
| **Boltz-2 `GFP`** (`L=238, r=3, 50s`) | M5 Ultra BF16 MPP v5 + `WeightCache` | **`1.20 s`** (load `17 ms`) | `pLDDT 75.09`, `pTM 0.8650`; `1.09×` faster total vs `cf-af3` INT8 (`1.31 s`) |
| **Boltz-2 `L=262`** (`r=3, 50s`) | RTX 5080 CUDA BF16 (cuBLAS + FA-2) | **`3.69 s`** (trunk `2.13 s`) | `3.6×` speedup vs pre-opt; `1.52×` faster than M5 Ultra (`5.60 s`) |
| **ESMFold2 + ESMC-6B Q8** (`1UBQ`) | M5 Ultra `--serve-http` steady-state | **`0.38 s / seq`** | 6.2B params resident in `7.0 GiB` VRAM (`2.48×` faster than warm CLI) |
| **Boltz-2 BF16** (`1UBQ, r=3, 50s`) | M5 Ultra `--serve` steady-state | **`0.47 s / seq`** | Bit-exact `0.000000e+00 Å` vs CLI |
| **ESMFold2 + ESMC-6B Q8** (`1UBQ`) | M5 Ultra warm `WeightCache` CLI | **`0.95 s`** (load `75 ms`) | `3.11×` faster than warm-OS uncached (`2.95 s`); cache `6.7G + 196M` |
| **AlphaFold 3 Q4** (`1UBQ, r=1, 10s`) | M5 Ultra CPU (30 threads) + cache | **`2.46 s`** (load `8 ms`) | `222 MiB`, `1.53×` faster than pre-opt CPU (`3.77 s`) |
| **Lumazine Synthase** (`I`, 60-mer) | M5 Ultra ESMFold2 `--q8` | **`33.91 s`** (`0.21 Å` fit) | 9,240 aa / 70,560 atoms, `0.0%` clash, `pLDDT 92.53` |
| **Boltz-GenFree** (Strep × 8 ligands) | M5 Ultra `--genfree` (`recycles=0`) | **`0.32 s / lig`** | Zero diffusion; `1.68 s` 1× weight load |
| **SimpleFold2 LoRA fine-tune** (`1LYZ`, 1000 atoms) | M5 Ultra `--device metal` (FP32 batched) | **`33.3 ms / step`** | `11.5×` faster than CPU (`381.6 ms/step`); `max\|dloss\|=8.0e-8`, `max\|dgnorm\|=0.0` |

**Caveats:** Warm `WeightCache` trades extra disk (`178M–6.7G` per checkpoint) and a one-time cold build cost for fast loads; on Apple Silicon, `AGXAccelerator` shifts lazy `mmap` page-wiring into first inference (eliminated in `--serve`/`--serve-http`). On WSL2 CUDA, cold Q8/Q4 load time is still dominated by CPU quantization + synchronous `cuMemcpyHtoD` unless checkpoints are pre-quantized with `scripts/quantize_safetensors.py`. `zfold finetune` defaults to `--zero-plm` for fast smoke/CI runs (use `--live-plm` when `E1-600M`/`ESMC-6B` weights are cached; missing PLM weights fall back to `--zero-plm` with a warning). On M5 Ultra, `simplefold2_155m` LoRA fine-tuning currently plateaus around `31–34 ms/step` for `326–1000` atoms due to host-side Kabsch/AdamW and command-buffer sync overhead (`1CRN` `3.1×`, `1UBQ` `6.3×`, `1LYZ` `11.5×`); the CUDA fine-tuning backend is cross-compiled and shares the same FP32 kernels but has not yet been benchmarked on an NVIDIA GPU. See [docs/benchmarks.md](docs/benchmarks.md) for all model-specific caveats.

## Documentation

| Guide | Description |
|---|---|
| [docs/index.md](docs/index.md) | Documentation overview |
| [docs/models.md](docs/models.md) | All 9 folding models + 3 PLMs, architecture modules, and FP32 oracle parity |
| [docs/backends.md](docs/backends.md) | Metal 4 MPP, CUDA/NVRTC/cuBLAS/FA-2, SIMD/AMX CPU, Q8/Q4, and `WeightCache` |
| [docs/features.md](docs/features.md) | YAML/AF3-JSON, templates, cyclic, pockets, PATCHR++, RGI, ShellFold++, screening, ensembles, ipSAE, PoseBusters, embeddings, servers, and CLI recipes |
| [docs/benchmarks.md](docs/benchmarks.md) | Full verified M5 Ultra (Metal & CPU) and RTX 5080 (CUDA) benchmark tables and caveats |
| [docs/weights-and-licenses.md](docs/weights-and-licenses.md) | Weight setup, export scripts, cache env vars, and upstream licensing summary |

## License & Attribution

`zfold` source code is licensed under the [MIT License](LICENSE). Pretrained model weights and upstream architectures are copyright their respective authors and subject to separate licenses — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the complete breakdown before commercial use or redistribution.
