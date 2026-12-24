# AGENTS.md — zfold

## Project Overview

`zfold` is a standalone multi-model protein structure prediction engine in **Zig 0.17.1 + native Apple Metal GPU** (part of the ZBioKit ecosystem), implementing:
- **Apple SimpleFold2** (`E1-600M` with A3M MSA + `ESMC-6B` + `BioMoleculeFlowTransformer` 155M..3B + `ConfidenceHead`)
- **Boltz-2** (`InputEmbedder` + `MSAModule` + 64-block `PairformerModule` + `DiffusionConditioning` + EDM `AtomDiffusion` + 8-block `ConfidenceModule`)

with zero Python/PyTorch/MLX runtime dependencies.

## Build & Verification Commands

```bash
# Build ReleaseFast binary
zig build -Doptimize=ReleaseFast

# Run unit tests (Metal runtime, safetensors, GPU kernels incl. Pairformer/TriAttn/MSA/AtomWindowSDPA, Kabsch align, featurizer, A3M MSA)
zig build test --summary all

# Format check
zig fmt --check build.zig build.zig.zon src/*.zig

# Boltz-2 stage-by-stage parity against official PyTorch CPU FP32 oracle
/Users/n283t/ghq/github.com/apple-aiml-research/ml-simplefold/.venv/bin/python scripts/boltz2_oracle.py --recycles 3 --steps 20 --seed 42
/Users/n283t/ghq/github.com/apple-aiml-research/ml-simplefold/.venv/bin/python scripts/verify_boltz2_oracle.py

# SimpleFold2 oracle parity against official Apple MLX
/Users/n283t/ghq/github.com/apple-aiml-research/ml-simplefold/.venv/bin/python scripts/oracle_verify.py --steps 200 --seed 42 --bf16
/Users/n283t/ghq/github.com/apple-aiml-research/ml-simplefold/.venv/bin/python scripts/oracle_verify_3b_conf.py --steps 200 --seed 42 --bf16

# Real experimental crystal benchmark (read-only PDB/mmCIF references)
/Users/n283t/ghq/github.com/apple-aiml-research/ml-simplefold/.venv/bin/python scripts/benchmark_crystals.py --model boltz2
/Users/n283t/ghq/github.com/apple-aiml-research/ml-simplefold/.venv/bin/python scripts/benchmark_crystals.py --model 3b
```

## Architecture & Module Map

- `src/metal.zig` — Self-contained Metal runtime via `dlopen` + `objc_msgSend`; compiles MSL 3.1 (`0x30001`) at runtime with `fastMathEnabled = false`, plus optional Metal 4 (`0x40000`) `compileLibraryOpt`/`pipelineFromLib` and `GPUStartTime`/`GPUEndTime` timing (`gpuTimeUs`). Uses `bufferUninit` for weight tensors to avoid double-touching GBs of unified memory and `bufferNoCopy` (`newBufferWithBytesNoCopy:length:options:deallocator:`) for zero-copy `mmap` weight caches.
- `src/cpu_ops.zig` — Cross-platform multi-threaded SIMD CPU backend (`Pool` with 4000-iter spin-then-futex, `fastExp8`/`sigmoid8`/`silu8`, SIMD Q4 nibble dequant, 8 MiB AMX `cblas_sgemm` staging on macOS, channel-first 4×4 register-blocked `TriMul`, 2-pass vectorized SIMD attention for `TriAttn`/`sdpaPairBiasGated`/`atomWindowSdpa`/`af2MsaRowAttn`, and parity unit tests).
- `src/shaders/mpp_gemm.metal` — Metal 4 TensorOps (`mpp::tensor_ops::matmul2d`) GEMMs (`f32`/`bf16`/`bfloat×bfloat→f32|bf16`, `32×64`, `32×128`, `64×32`, `64×64`, `64×128`, and `32×256` tiles with hardware `cb.store(mC)`, up to `81.7 TFLOP/s` BF16 on M5 Ultra), Batched TriMul (`outgoing`/`incoming`, `f32`/`bf16`/`bf16_y16`), zero-SMEM register-only `TriAttn v3` (`execution_simdgroup`, `D=32` `16×64`/`32×32` & `D=64` `16×64`, `_nt`/`_m`), zero-SMEM Diffusion SDPA `mpp_sdpa_pbg_v3_bf16_d48` (`QS=16, KT=64, D=48`, staging `q + q_bias` into per-simdgroup threadgroup memory to avoid an Apple Metal 4 `matmul2d` `D=48` `get_left_input_cooperative_tensor` + `Q.load` bug), fused register `SwiGLU GEMM` (`32×256`/`64×128`), fused register `TriMul` gate GEMM (`64×128`, quartered weights), fused dual-GEMM `TriMul` out + residual + emitted next-LN (`128ch`, FP32 and `halfz` FP16 variants), fused residual-accum + 1/2 emitted next-LNs (`128ch`, FP32 and `halfz` FP16 variants), fused Diffusion epilogues (`mul_inplace_y16_{32x128,64x128}`, `gated_add_{32x64,64x128}`), BF16 `sdpa_pair_bias_gated` (`D=32, 64`), and BF16 FlashAttention-2 (`D=64, 128`). Dynamically loaded with silent MSL 3.1 fallback (`--no-mpp` to compare, `--bench-kernels` to measure).
- `src/shaders/ops.metal` — Metal compute shaders: `gemm_f32_nt`, `gemm_bf16_nt`, race-free `layer_norm` / `rms_norm` / `modulate_ln`, `layer_norm_f32_to_bf16`, `layer_norm_f16_to_bf16`, `silu_*`, `swiglu_split`, `swiglu_split_bf16`, `swiglu_boltz_mul`, `sigmoid_fma`, `sigmoid_mul_add_bf16`, `gated_add`, `add_scaled`, `clip_inplace`, `rope_1d`, `rope_nd`, `split_qkv`, `sdpa`, tiled FlashAttention-2 `sdpa_flash_d{32,64,128}` (all 5 `mask_mode`s + GQA + windowing), Metal BF16/FP16/Q8/Q4/TriMul layout & fused norm/bias helpers (`metal_f32_to_bf16`, `metal_f32_to_f16`, `metal_f16_to_f32`, `metal_dequant_q{8,4}_to_bf16`, `metal_pair_bias_bf16`, `metal_tri_*`, `metal_tri_pg_sigmoid_to_ch_bf16`, `metal_tri_ch_ln_to_bf16`, `metal_tri_ch_bf16_ln_to_bf16`, `metal_adaln_apply_bf16`, `metal_adaln_presig_bf16`, `metal_bias_sigmoid_split`), `boltz2_conf_pair_reduce`, `sdpa_pair_bias_gated`, `atom_window_sdpa`, `atom_pair_init`, `atom_pair_add`, `tri_mul_contract`, `tri_mul_packed`, `tri_attn`, `pair_softmax_j`, `msa_pair_avg`, `outer_product_mean`, `pair_outer_sum`, `pair_outer_ops`, `pair_sym_add`, `gather_rows`, `gather_add_masked`, `add_broadcast_rows`, `pool_tokens`, `fourier_encode`, `copy_cols`, `plddt_project`.
- `src/gpu.zig` — High-level Metal engine, pipeline cache, `MetalScratch` (with `retired` buffer list for unretained-CB safety), zero-copy `mmap` packed GPU weight cache (`CacheHeader`/`CacheEntry`/`MappedArena`, `beginWeightCache`/`beginWeightCacheStore`/`endWeightCache`/`abortWeightCache`, `inspectWeightCacheFile`, `lastWeightCacheTag`, `ZFOLD_NO_WEIGHT_CACHE=1` / `ZFOLD_WEIGHT_CACHE_DIR` env vars, `<src>.zfold_wcache_v1_{mode}.bin` with 64 KB zeroed tail padding aligned to VM page size, `maxBufferLength` guard, and atomic `.tmp` rename across `loadF32`/`loadWeight`/`createLinearFromF32` and all BF16 packers — enabled inside all 13 `Model.load` functions), weight loader (`F32`/`BF16`/`Q8`/`Q4`), load-time BF16 packers (`concatBf16Weights`, `packSwigluBf16Weights`, `packSwigluBoltzBf16Weights`, `packTriGateBf16Weights`), Metal 4 v3/v4/v5 Pairformer, Diffusion & Confidence helpers (`layerNormToBf16`, `layerNormF16ToBf16`, `f32ToF16`, `f16ToF32`, `f32ToBf16`, `gemmBf16X16`, `swigluSplitBf16`, `triMulFusedBf16`, `triMulFusedV4Bf16`, `sigmoidMulAddBf16`, `pairBiasBf16`, `pairBiasBf16Off`, `triAttnQkvgBf16`, `triAttnV3Bf16`, `sdpaPbgV3Bf16D48`, `gemmSwigluBf16`, `gemmTriDualAddBf16`, `gemmTriDualAddBf16HalfZ`, `gemmAccumLnBf16`, `gemmAccumLnBf16HalfZ`, `gemmMulInplaceBf16`, `gemmGatedAddBf16`, `adalnApplyBf16`, `adalnPresigBf16`, `biasSigmoidSplit`, `boltz2ConfPairReduce`), `benchKernels()`, and CPU-verified kernel unit tests.
- `src/safetensors.zig` — Pure-Zig `mmap`-backed single-file and multi-shard `.safetensors` reader (`F32`, `BF16`, `F16`, `I32`, `I64`, SIMD F32->BF16) with single-file and combined multi-shard `(size, mtime)` fingerprints (`cache_base_path`, `fingerprint_size/lo/hi`) and stat-only `statFingerprint` for instant `--list-cache`/`--doctor` validation.
- `src/aa_templates.zig` — Standard 20-AA CCD ideal heavy-atom reference conformers, element/charge metadata, representative atom indices, and E1/ESMC token IDs.
- `src/featurize.zig` — Monomer & multimer protein featurization (`:` separator, entity/sym/asym IDs, pooling tables, `atom_to_tokatom_idx`, 4D PE positions, AF3 atom-name char one-hot).
- `src/msa.zig` — Pure-Zig `.a3m` MSA parser (tracks per-column deletion counts for Boltz-2 and strips insertions/`.` for E1-600M) and deterministic homolog subsampler.
- `src/pairformer.zig` — Reusable AF3/Boltz-2 Pairformer stack (`LayerNorm`, `Transition`, `TriMul`, `TriAttn`, `AttentionPairBias`, `PairformerNoSeqLayer`, `PairformerLayer`, `Scratch`). `Transition.load` and `TriMul.load` only allocate legacy v3 buffers (`fc12_bf16`, `pg_in_bf16`) if v4 packed buffers (`fc12_swiglu_bf16`, `pg_gate_q_bf16`) are unavailable.
- `src/boltz2.zig` — Complete Boltz-2 engine (`Boltz2Input`, `InputEmbedder`, `MSAModule`, 64-block `PairformerModule`, `DiffusionConditioning`, EDM `AtomDiffusion` + 3×3 Jacobi SVD Kabsch `weightedRigidAlign`, 8-block `ConfidenceModule`).
- `src/e1.zig` — Profluent-Bio E1-600M (30 layers, 31 output states, single-sequence + multi-sequence MSA context, homomer dedup).
- `src/esmc.zig` — Biohub ESMC-6B (80 layers, 81 output states, key remapping, homomer dedup).
- `src/sf2.zig` — SimpleFold2 `BioMoleculeFlowTransformer` (auto-inferred dims for 155M/410M/850M/3B), `sampleMany`, and `forwardConfidenceLatents`.
- `src/confidence.zig` — SimpleFold2 `ConfidenceHead` and AF3 confidence metrics.
- `src/cif_writer.zig` — mmCIF (`.cif`) and PDB (`.pdb`) output writer with optional per-atom pLDDT B-factors.
- `src/serve.zig` — Resident multi-model inference server (`--serve` newline-delimited JSON-over-stdio daemon and `--serve-http [HOST:]PORT` pure-Zig HTTP/1.1 REST API using `std.Io.net`) with shared `ModelPool` slots across all 9 folding models, `affinity`, and 3 PLMs (`esmc`/`esm2`/`e1`), inline mmCIF serialization, `preload`/`unload`/`ping`/`models`/`quit`, and unit tests.
- `src/af2.zig` — AlphaFold 2 & OpenFold engine (`writeCif` factored out for zero-temp-file inline mmCIF responses in `serve.zig`).
- `src/main.zig` — Unified CLI entrypoint (`--model 155m|410m|850m|3b|boltz2`, `--msa`, `--recycles`, `--num-samples`, `--confidence`, `--json-summary`, plus `--doctor`, `--setup-weights`, `--serve`, `--serve-http`, `--list-cache`, `--clear-cache`, `--warm-cache`, `--no-weight-cache`, `--rebuild-weight-cache`, `--weight-cache-dir`, and `[cache hit]`/`[cache built]` load tags).

## Rules & Conventions

- **Zero external Zig dependencies** (`build.zig.zon` has no third-party deps).
- **Never commit model weights** or generated `.cif`/`.pdb`/`.bin` outputs. Weights stay in `~/.cache/simplefold2/` and `~/.cache/zfold/`.
- **Never modify `$HOME/pdb`**; treat all local PDB mirrors as strictly read-only.
- **Correctness first**: Any kernel or architecture change must pass `zig build test`, maintain bitwise determinism across repeated runs, and keep `< 1e-4` parity vs IEEE FP32 CPU oracles.
- Use Conventional Commits in English.
