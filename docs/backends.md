# Compute Backends & Zero-Copy Weight Caching

`zfold` selects compute backends at runtime with `--device auto|metal|cuda|cpu` (`auto` picks Metal on Apple Silicon, CUDA when available on Linux/WSL2, and SIMD CPU otherwise).

> [!NOTE]
> **Current platform focus:** Development and low-level kernel tuning currently prioritize **macOS / Apple Silicon (Metal / Metal 4 MPP)**. The NVIDIA CUDA (Linux/WSL2) and cross-platform SIMD CPU backends are functional and verified against upstream oracles, but receive secondary optimization priority.

## 1. Apple Metal GPU (MSL 3.1 + Metal 4 TensorOps MPP)

- **Self-contained runtime (`src/metal.zig`, `src/gpu.zig`)**: Uses `dlopen` + `objc_msgSend` for `Metal.framework` with zero Xcode CLI dependency. Compiles MSL 3.1 (`0x30001`) at runtime with `fastMathEnabled = false` and native `bfloat`. Uses `bufferUninit` for weight tensors and `bufferNoCopy` (`newBufferWithBytesNoCopy:length:options:deallocator:`) for zero-copy `mmap` weight caches.
- **Core MSL 3.1 kernels (`src/shaders/ops.metal`)**:
  - Hardware-accelerated `simdgroup_bfloat8x8` (BF16) / `simdgroup_float8x8` (FP32) tiled GEMMs (`BM=64, BN=64, BK=32` + small-M `16×32`).
  - Fused on-the-fly dequantizing Q8 (`G=32` & per-channel INT8) and Q4 (`G=32` affine `half2` INT4) `simdgroup_bfloat8x8` GEMMs (`--q8`, `--q4`, plus auto-detected pre-quantized `.safetensors`).
  - FlashAttention-2 `simdgroup_float8x8` MMA (`BQ=32, BK=32`, `D ≤ 64`) for `TriAttn`, AF2 MSA Row/Col Attention, Pair-Biased Gated SDPA, and `W=32/H=128` Windowed Atom SDPA, plus tiled `sdpa_flash_d{32,64,128}` (all 5 `mask_mode`s, GQA, block-local windowing, zero-NaN guard).
  - `16×16×16` SMEM + `4×4` register-blocked `TriMul` (separate & packed), `OuterProductMean` (`32×32` & Chai-1 8-head `8×8`), tiled SMEM MSA `PairWeightedAveraging`, single-pass register-cached `LayerNorm` / `RMSNorm` / `ModulateLN`, and 8-thread NEON SIMD `safetensors` weight loading.
- **Metal 4 TensorOps MPP (`src/shaders/mpp_gemm.metal`)**:
  - Dynamically compiled with `MTLLanguageVersion4_0` (`0x40000`) with silent fallback to MSL 3.1 on older macOS/GPUs (`--no-mpp` disables MPP for A/B testing; `--bench-kernels` measures GPU `GPUStartTime`/`GPUEndTime` µs).
  - `mpp::tensor_ops::matmul2d` GEMMs (`f32`/`bf16`/`bfloat×bfloat→f32|bf16`, `32×64`, `32×128`, `64×32`, `64×64`, `64×128`, `32×256` tiles with hardware `cb.store(mC)`, up to **81.7 TFLOP/s** BF16 on M5 Ultra).
  - Batched `TriMul` (`outgoing`/`incoming`, `f32`/`bf16`/`bf16_y16`).
  - Zero-SMEM register-only `TriAttn v3` (`execution_simdgroup`, `D=32` `16×64`/`32×32` & `D=64` `16×64`).
  - Zero-SMEM Diffusion SDPA `mpp_sdpa_pbg_v3_bf16_d48` (`QS=16, KT=64, D=48`): stages `q + q_bias` into 1.5 KB/simdgroup threadgroup memory to work around an Apple Metal 4 `matmul2d` `D=48` `get_left_input_cooperative_tensor` + `Q.load` corruption bug (dropping `max_diff` from `4.249–4.796` to `0.0003–0.051`).
  - Boltz-2 v5 fused kernels: FP16 (`half`) Pairformer residual stream (`halfz` dual-add / accum-ln + `layer_norm_f16_to_bf16`), GPU Confidence pair softmax reduction (`boltz2_conf_pair_reduce`), fused register `SwiGLU GEMM`, fused register `TriMul` gate GEMM, fused Diffusion epilogues (`mul_inplace`, `gated_add`, `metal_adaln_apply_bf16`, `metal_adaln_presig_bf16`, `metal_bias_sigmoid_split`), batched 48-gate token projection (`tok_all_gates`), and precomputed atom-layer conditioning.
- **Caveats**: Metal 4 MPP requires macOS/Apple Silicon supporting `MTLLanguageVersion4_0`. `MetalScratch` keeps retired grown buffers alive until `Engine.deinit()` for `commandBufferWithUnretainedReferences` safety.

## 2. NVIDIA CUDA GPU (Linux / WSL2, `--device cuda`)

- **Zero compile-time CUDA SDK dependency (`src/cuda.zig`, `src/shaders/cuda_{common,flash,gemm,core,models}.cu`)**:
  - Dynamically loads `libcuda.so.1`, `libnvrtc.so`, and optional `libcublas.so` via `dlopen` (preloads `libnvrtc-builtins.so` for non-FHS loaders).
  - Compiles all 87 kernels to PTX for the detected SM architecture via NVRTC, cached on disk in `~/.cache/zfold/`.
  - Linux builds target `-Dtarget=x86_64-linux-gnu` so system glibc resolves WSL2/CUDA libraries cleanly.
- **Pure `cuMemAlloc` VRAM + lazy host shadow (`src/metal.zig`)**:
  - WSL2 reports `CONCURRENT_MANAGED_ACCESS=0` (measured `cuMemAllocManaged` `37.7 GB/s` vs `cuMemAlloc` `804.2 GB/s`, a 21× gap on RTX 5080).
  - Weights call `freezeWeight()` once via `uploadWeightSync()` to live exclusively in VRAM; activations stay in VRAM between kernels and sync lazily on `.slice()` / `.bytes()`.
- **Tensor Core FlashAttention-2 (`src/shaders/cuda_flash.cu`)**:
  - Zero-header inline PTX (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, `ldmatrix`, `ex2.approx.ftz.f32`, guarded `-inf` softmax) wired into `tri_attn`, `sdpa_pair_bias_gated`, `atom_window_sdpa`, `sdpa`, `af2_msa_row_attn`, `af2_msa_col_attn`, `chai_atom_window_sdpa`, and `af3_atom_window_sdpa`.
- **cuBLAS Tensor Core GEMM, batched `TriMul`, & GPU-dequantized Q8/Q4**:
  - FP32 uses `cublasSgemm_v2`; BF16 uses `cublasGemmEx` (`CUBLAS_GEMM_DEFAULT_TENSOR_OP`) for `M >= 16`; `triMulContract` / `triMulPacked` (`T >= 32`) use `cublasGemmStridedBatchedEx` with coalesced 32×32 SMEM tile pack/unpack kernels.
  - Q8/Q4 weights dequantize on GPU (`dequant_q8_to_bf16`, `dequant_q4_to_bf16`) into reusable VRAM scratch buffers for cuBLAS Tensor Core execution, paired with a buffer-`(id, version, off, n)`-keyed BF16 activation cache, 8-warp single-pass `float4` norms (`layer_norm_vec`, `rms_norm_vec`, `modulate_ln_vec`), and `float4` elementwise kernels.
- **Caveats**: On-the-fly CPU quantization + synchronous `cuMemcpyHtoD` dominates cold-start `load` time for Q8/Q4 on WSL2; pre-quantizing checkpoints (`scripts/quantize_safetensors.py`) avoids the CPU quantization overhead. Minor numeric deltas vs Metal reflect BF16 Tensor Core MMA + `ex2.approx.ftz.f32` rounding.

## 3. Cross-Platform SIMD CPU Backend (`--device cpu`, `--threads N`)

- Complete multi-threaded SIMD CPU backend (`src/cpu_ops.zig`) covering all 74 compute ops across all 9 folding models + 3 PLMs + `--inpaint` / `--restraints` / `--symmetry` / `--affinity` / `--screen` / `--embed-only`.
- Cross-compiles cleanly to `x86_64-linux-gnu` and `aarch64-linux-gnu`.
- Uses a persistent spin-then-futex thread pool (4000-iter spin), `fastExp8`/`sigmoid8`/`silu8`, SIMD Q4 nibble dequantization, 8 MiB macOS Accelerate AMX `cblas_sgemm` staging, channel-first 4×4 register-blocked `TriMul`, and 2-pass vectorized SIMD attention.
- Supports portable zero-copy `mmap` CPU weight caching (`*.zfold_wcache_v1_{mode}.bin`, no Metal required).

## 4. Fused Quantization (`--bf16`, `--q8`, `--q4`)

- Both on-the-fly quantization from standard checkpoints (`--q8`, `--q4`) and zero-conversion loading from pre-quantized `.safetensors` created by `scripts/quantize_safetensors.py`:

```bash
uv run --with torch --with safetensors --with numpy python3 scripts/quantize_safetensors.py \
  ~/.cache/zfold/boltz2/model.safetensors ~/.cache/zfold/boltz2_q8/model.safetensors --bits 8
./zig-out/bin/zfold --model boltz2 --boltz2-dir ~/.cache/zfold/boltz2_q8 --sequence ... -o out.cif
```

- Cuts VRAM and disk up to **3.2×** (`ESMFold2 + ESMC-6B`: `12.4 GiB → 7.0 GiB Q8 / 3.9 GiB Q4`) while keeping Q8 RMSD `≤ 0.066 Å` on Boltz-2/Chai-1/ESMFold2/AF2 (see [Benchmarks](benchmarks.md)).

## 5. Universal Zero-Copy Packed Weight Cache (`WeightCache`)

Enabled across all 13 models and sharded checkpoints (single-file and combined multi-shard `(size, mtime)` fingerprints via `src/safetensors.zig`):

- File naming: `<src_path>.zfold_wcache_v1_{bf16,f32,q8,q4}[_mpp].bin`, written atomically via `.tmp` rename with 64 KB zeroed tail padding aligned to VM page size (`16 KB`), `maxBufferLength` guard, and FNV-1a tag validation.
- Automatically invalidated if source file size or `mtime` changes; shared across models using the same checkpoint (e.g., `ESMC-6B` shared by `esmfold2`, `SimpleFold2`, and `--model esmc`).
- On Apple Metal, skipping redundant v3 `fc12_bf16` / `pg_in_bf16` buffers when v4 packed weights succeed trims Boltz-2 BF16 MPP cache from `1.7G` to `1.5G` (`1.65 GB`).
- **Bit-exact**: verified `0.000000e+00 Å` raw RMSD and `0.000000e+00` `|ΔpLDDT|` vs uncached across all tested models (18/18 cold & warm `.cif` comparisons).

### Cache CLI & Environment Variables

```bash
./zig-out/bin/zfold --doctor
./zig-out/bin/zfold --list-cache
./zig-out/bin/zfold --warm-cache --model boltz2,af3,openfold --bf16
./zig-out/bin/zfold --clear-cache --model openfold

# Per-run controls
./zig-out/bin/zfold --model boltz2 --bf16 --no-weight-cache --sequence ...
./zig-out/bin/zfold --model boltz2 --bf16 --rebuild-weight-cache --sequence ...
./zig-out/bin/zfold --model boltz2 --bf16 --weight-cache-dir /path/to/cache --sequence ...
```

| Env Var | Effect |
|---|---|
| `ZFOLD_NO_WEIGHT_CACHE=1` | Bypass reading/writing weight caches |
| `ZFOLD_WEIGHT_CACHE_DIR=/path` | Override cache directory |

**Trade-offs**: First-run cache generation adds one-time write/quantization cost (e.g., `~100 ms` on BF16 Boltz-2). Large models consume substantial extra disk (`6.7G` for `ESMC-6B Q8`, `3.0G` for `ESM2-3B Q8`, `1.5G` for `Boltz-2 BF16`). Caches exceeding Metal `maxBufferLength` are skipped cleanly. On Apple Silicon, `AGXAccelerator` shifts lazy `mmap` GPU page-table wiring from `Load` into `Trunk`/first infer (eliminated entirely for request #2+ in `--serve` / `--serve-http`).
