# AGENTS.md — zfold

## Project Overview

`zfold` is a standalone protein structure prediction engine in **Zig 0.17.1 + native Apple Metal GPU** (part of the ZBioKit ecosystem), implementing the full Apple **SimpleFold2** stack (`E1-600M` with A3M MSA + `ESMC-6B` + `BioMoleculeFlowTransformer` 155M..3B + `ConfidenceHead` pLDDT/pTM/ipTM/gPDE) with zero Python/PyTorch/MLX runtime dependencies.

## Build & Verification Commands

```bash
# Build ReleaseFast binary
zig build -Doptimize=ReleaseFast

# Run unit tests (Metal runtime, safetensors, GPU kernels incl. SDPA masks/bias, triangle mul, pLDDT, featurizer, A3M MSA)
zig build test --summary all

# Format check
zig fmt --check build.zig build.zig.zon src/*.zig

# Full stage-by-stage oracle parity against official Apple MLX SimpleFold2-155M
/Users/n283t/ghq/github.com/apple-aiml-research/ml-simplefold/.venv/bin/python scripts/oracle_verify.py --steps 200 --seed 42 --bf16

# Full SimpleFold2-3B + ConfidenceHead oracle parity against official Apple MLX
/Users/n283t/ghq/github.com/apple-aiml-research/ml-simplefold/.venv/bin/python scripts/oracle_verify_3b_conf.py --steps 200 --seed 42 --bf16

# Real experimental crystal benchmark (read-only PDB/mmCIF references)
/Users/n283t/ghq/github.com/apple-aiml-research/ml-simplefold/.venv/bin/python scripts/benchmark_crystals.py --model 3b
```

## Architecture & Module Map

- `src/metal.zig` — Self-contained Metal runtime via `dlopen` + `objc_msgSend`; compiles MSL 3.1 (`0x30001`) at runtime with `fastMathEnabled = false`. Uses `bufferUninit` for weight tensors to avoid double-touching GBs of unified memory.
- `src/shaders/ops.metal` — Metal compute shaders: `gemm_f32_nt`, `gemm_bf16_nt`, `layer_norm`, `rms_norm`, `modulate_ln`, `silu_*`, `swiglu_split`, `gated_add`, `add_scaled`, `clip_inplace`, `rope_1d`, `rope_nd`, `split_qkv`, `sdpa` (global, local window, O(L) seq_within/seq_causal masks, f32 pair bias), `gather_rows`, `pool_tokens`, `fourier_encode`, `copy_cols`, `sigmoid_mul*`, `relu_inplace`, `pair_outer_sum`, `tri_mul_contract`, `pair_sym_add`, `plddt_project`.
- `src/gpu.zig` — High-level Metal engine, pipeline cache, weight loader (`F32`/`BF16`), and CPU-verified kernel unit tests.
- `src/safetensors.zig` — Pure-Zig `mmap`-backed single-file and multi-shard `.safetensors` reader (`F32`, `BF16`, `F16`, `I32`, `I64`, SIMD F32->BF16).
- `src/aa_templates.zig` — Standard 20-AA CCD ideal heavy-atom reference conformers, element/charge metadata, representative atom indices, and E1/ESMC token IDs.
- `src/featurize.zig` — Monomer & multimer protein featurization (`:` separator, entity/sym/asym IDs, pooling tables, `atom_to_tokatom_idx`, 4D PE positions, AF3 atom-name char one-hot).
- `src/msa.zig` — Pure-Zig `.a3m` MSA parser (strips lowercase insertions & `.`) and deterministic homolog subsampler.
- `src/e1.zig` — Profluent-Bio E1-600M (30 layers, 31 output states, single-sequence + multi-sequence MSA context, homomer dedup).
- `src/esmc.zig` — Biohub ESMC-6B (80 layers, 81 output states, key remapping, homomer dedup).
- `src/sf2.zig` — SimpleFold2 `BioMoleculeFlowTransformer` (auto-inferred dims for 155M/410M/850M/3B), `sampleMany` (reuses `encoding_latent`), and `forwardConfidenceLatents` (`t=1.0` trunk pass).
- `src/confidence.zig` — SimpleFold2 `ConfidenceHead` (4-layer pair + triangle multiplicative updates + pLDDT/pAE/pDE/distogram heads) and AF3 metrics (pLDDT, pTM, ipTM, gPDE, clash veto, ranking score).
- `src/cif_writer.zig` — mmCIF (`.cif`) and PDB (`.pdb`) output writer with optional per-atom pLDDT B-factors.
- `src/main.zig` — CLI entrypoint (`zfold`, including `--msa`, `--num-samples`, `--confidence`, `--json-summary`).

## Rules & Conventions

- **Zero external Zig dependencies** (`build.zig.zon` has no third-party deps).
- **Never commit model weights** or generated `.cif`/`.pdb`/`.bin` outputs. Weights stay in `~/.cache/simplefold2/`.
- **Never modify `$HOME/pdb`**; treat all local PDB mirrors as strictly read-only.
- **Correctness first**: Any kernel or architecture change must pass `zig build test` and maintain `< 1e-4` step-0 velocity `rel_L2` vs IEEE FP32 CPU oracle (`scripts/oracle_verify.py --cpu-sf2`).
- Use Conventional Commits in English.
