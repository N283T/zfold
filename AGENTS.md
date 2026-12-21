# AGENTS.md — zfold

## Project Overview

`zfold` is a standalone protein structure prediction engine in **Zig 0.17.1 + native Apple Metal GPU** (part of the ZBioKit ecosystem), implementing Apple's **SimpleFold2** pipeline (`E1-600M` + `ESMC-6B` + `BioMoleculeFlowTransformer` + AF3/EDM flow-matching sampler) with zero Python/PyTorch/MLX runtime dependencies.

## Build & Verification Commands

```bash
# Build ReleaseFast binary
zig build -Doptimize=ReleaseFast

# Run unit tests (Metal runtime, safetensors F32/BF16, GPU GEMM/LayerNorm/RMSNorm/ModulateLN/SDPA, featurizer)
zig build test --summary all

# Format check
zig fmt --check build.zig build.zig.zon src/*.zig

# Full stage-by-stage oracle parity against official Apple MLX SimpleFold2
/Users/n283t/ghq/github.com/apple-aiml-research/ml-simplefold/.venv/bin/python scripts/oracle_verify.py --steps 200 --seed 42 --bf16

# Real experimental crystal benchmark (read-only PDB/mmCIF references)
/Users/n283t/ghq/github.com/apple-aiml-research/ml-simplefold/.venv/bin/python scripts/benchmark_crystals.py
```

## Architecture & Module Map

- `src/metal.zig` — Self-contained Metal runtime via `dlopen` + `objc_msgSend`; compiles MSL 3.1 (`0x30001`) at runtime with `fastMathEnabled = false`.
- `src/shaders/ops.metal` — Metal compute shaders (`gemm_f32_nt`, `gemm_bf16_nt`, `layer_norm`, `rms_norm`, `modulate_ln`, `silu_*`, `swiglu_split`, `gated_add`, `add_scaled`, `clip_inplace`, `rope_1d`, `rope_nd`, `split_qkv`, `sdpa`, `gather_rows`, `pool_tokens`, `fourier_encode`, `copy_cols`).
- `src/gpu.zig` — High-level Metal engine, pipeline cache, weight loader (`F32`/`BF16`), and CPU-verified kernel unit tests.
- `src/safetensors.zig` — Pure-Zig `mmap`-backed single-file and multi-shard `.safetensors` reader (`F32`, `BF16`, `F16`, `I32`, `I64`).
- `src/aa_templates.zig` — Standard 20-AA CCD ideal heavy-atom reference conformers, element/charge metadata, representative atom indices, and E1/ESMC token IDs.
- `src/featurize.zig` — Monomer & multimer protein featurization (`:` separator, entity/sym IDs, pooling tables, 4D PE positions, AF3 atom-name char one-hot).
- `src/e1.zig` — Profluent-Bio E1-600M (30 layers, 31 output states, homomer dedup).
- `src/esmc.zig` — Biohub ESMC-6B (80 layers, 81 output states, key remapping, homomer dedup).
- `src/sf2.zig` — SimpleFold2 `BioMoleculeFlowTransformer` (auto-inferred dims for 155M/410M/850M/3B) and 200-step AF3/EDM Karras sampler.
- `src/cif_writer.zig` — mmCIF (`.cif`) and PDB (`.pdb`) output writer.
- `src/main.zig` — CLI entrypoint (`zfold`).

## Rules & Conventions

- **Zero external Zig dependencies** (`build.zig.zon` has no third-party deps).
- **Never commit model weights** or generated `.cif`/`.pdb`/`.bin` outputs. Weights stay in `~/.cache/simplefold2/`.
- **Never modify `$HOME/pdb`**; treat all local PDB mirrors as strictly read-only.
- **Correctness first**: Any kernel or architecture change must pass `zig build test` and maintain `< 1e-4` step-0 velocity `rel_L2` vs IEEE FP32 CPU oracle (`scripts/oracle_verify.py --cpu-sf2`).
- Use Conventional Commits in English.
