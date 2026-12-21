# zfold

Standalone protein structure prediction (monomers and multimers) written in **pure Zig 0.17.1 + native Apple Metal GPU**, implementing the full **Apple SimpleFold2** inference pipeline with **zero Python, PyTorch, MLX, RDKit, or Xcode CLI dependencies**.

## Architecture

`zfold` executes the entire 6.75B-parameter SimpleFold2 single-sequence folding stack end-to-end inside a single native binary (`~840 KB`):

1. **Pure-Zig Featurization** (`src/featurize.zig`, `src/aa_templates.zig`)
   - Embedded CCD ideal heavy-atom reference conformers for all 20 standard amino acids (167 atoms total), AF3 atom-name character one-hot encoding, representative atom indices (Cβ / Cα for Gly), 4D token & atom rotary positions, and monomer/multimer entity/sym ID assignment (`:` chain separator or multi-record FASTA).
2. **Profluent-Bio E1-600M** (`src/e1.zig`)
   - 30-layer Transformer (`d=1280`, 20 heads, `clip_qkv=8.0`, within-sequence RoPE `θ=10000` + global RoPE `θ=500000` every 3rd layer), exporting all 31 per-layer states.
3. **Biohub ESMC-6B** (`src/esmc.zig`)
   - 80-layer Transformer (`d=2560`, 40 heads, `ffn=6912`, `inv_res_scale = 1/sqrt(80/36)`, full-`d_model` Q/K LayerNorm, split-half SwiGLU), streaming directly from 6-shard `.safetensors` via `mmap` and exporting all 81 per-layer states.
4. **SimpleFold2 `BioMoleculeFlowTransformer` + AF3/EDM Flow-Matching Sampler** (`src/sf2.zig`)
   - Auto-infers layer depths and hidden dimensions from checkpoint shapes (`155m`, `410m`, `850m`, `3b`).
   - Runs `encoding_trunk` (8 blocks), `atom_encoder` (block-local `(32, 128)` attention + 4D `NDimRoPE` + SimpleFold2 `eps`-outside-`sqrt` QK-RMSNorm), token pooling, self-conditioning, `flow_trunk` (AdaLN-Zero DiT blocks), long-skip `atom_decoder`, and `AdaLNOutputModule` across 200 Karras EDM/flow steps.
5. **Native Apple Metal Compute Engine** (`src/metal.zig`, `src/gpu.zig`, `src/shaders/ops.metal`)
   - Loads `Metal.framework` and `libobjc` at runtime via `dlopen` + `objc_msgSend` and compiles MSL 3.1 kernels from embedded source (`fastMathEnabled = false`, native `bfloat` support) — no Xcode or `xcrun metal` required.
   - Custom `simdgroup_float8x8` tiled F32/BF16 GEMM, online-softmax global & block-local SDPA, LayerNorm, RMSNorm, fused AdaLN `modulate_ln`, 1D & 4D RoPE, Fourier encoding, and token pooling.
6. **Structure Output** (`src/cif_writer.zig`)
   - Writes standard mmCIF (`.cif`) or PDB (`.pdb`) all-atom coordinates.

## Verification & Benchmarks (Apple M5 Ultra, 96 GiB)

### 1. Numerical Parity vs Official Apple SimpleFold2

Tested on `1L2Y` (`NLYIQWLKDGGPSSGRPPPS`, 20 residues, 153 heavy atoms) using identical Gaussian noise streams (`scripts/oracle_verify.py`):

| Benchmark | Metric | Result |
|---|---|---|
| **SF2-155M vs IEEE FP32 CPU oracle** (step-0 velocity) | Cosine / `rel_L2` | **`1.0000000`** / **`6.33e-6`** |
| **SF2-155M vs IEEE FP32 CPU oracle** (20-step coords) | Kabsch all-atom RMSD | **`0.00053 Å`** |
| **E1-600M** (31 layers, Zig+Metal vs MLX) | Cosine / `rel_L2` | **`0.9999978`** / `2.36e-3` |
| **ESMC-6B** (81 layers, Zig+Metal vs MLX) | Cosine / `rel_L2` | **`0.9999991`** / `2.46e-3` |
| **End-to-End 200-step (F32)** (E1 + ESMC + SF2-155M vs MLX) | Kabsch all-atom RMSD | **`0.01178 Å`** (8.36 s) |
| **End-to-End 200-step (`--bf16`)** (E1 + ESMC + SF2-155M vs MLX) | Kabsch all-atom RMSD | **`0.01543 Å`** (7.43 s) |

### 2. Experimental Crystal & NMR Structure Folding (`zfold --bf16 --steps 200 --seed 42`)

Pure-Zig single-sequence predictions (no MSA, no templates) evaluated against experimental PDB structures (`scripts/benchmark_crystals.py`):

| Target | Length | Chains | Cα RMSD | TM-score | Wall Time (warm cache) |
|---|---:|---:|---:|---:|---:|
| `1BRS` (Barnase–Barstar complex) | 197 | 2 | **0.69 Å** | **0.9829** | 8.84 s |
| `1UBQ` (Human Ubiquitin) | 76 | 1 | **0.90 Å** | **0.9530** | 8.1 s* |
| `1QYS` (Top7 de novo) | 91 | 1 | **1.30 Å** | **0.8958** | 7.99 s |
| `6MRR` (de novo NTF2-like) | 68 | 1 | **2.13 Å** | **0.8352** | 8.04 s |

\*Cold OS page-cache load of the 25.4 GB ESMC-6B shards adds ~8–10 s on first read; warm-cache end-to-end runs complete in 7–9 s total.

## Build & Usage

Requires Zig `0.17.1` on Apple silicon macOS (`aarch64-macos`).

```bash
zig build -Doptimize=ReleaseFast
zig build test --summary all
```

### Model Weights

`zfold` reads standard Hugging Face `.safetensors` directories from `~/.cache/simplefold2/` (or `$SIMPLEFOLD2_CACHE` / `--cache-dir`):

- `~/.cache/simplefold2/e1-600m/` — `Profluent-Bio/E1-600m` (`model.safetensors`)
- `~/.cache/simplefold2/esmc-6b/` — `biohub/ESMC-6B` (`model-00001-of-00006.safetensors` .. `model-00006-of-00006.safetensors`)
- `~/.cache/simplefold2/simplefold2_155m/` — `apple/SimpleFold2-155M` (`model.safetensors`)

(All three are publicly downloadable from Hugging Face without authentication; please review each model's upstream license before commercial use.)

### Examples

```bash
# Fold a monomer from a sequence
./zig-out/bin/zfold --sequence NLYIQWLKDGGPSSGRPPPS -o 1l2y.cif --bf16

# Fold a heterodimer / multimer (separate chains with ':')
./zig-out/bin/zfold --sequence "VINTFDGVADYL...:KKAVINGEQIRS..." -o complex.cif --bf16

# Fold from a multi-record FASTA into PDB format
./zig-out/bin/zfold --fasta target.fasta -o pred.pdb --bf16 --steps 200 --seed 42
```

## License

MIT (see [LICENSE](LICENSE)). Reference architectures and pretrained model weights are copyright their respective authors (Apple Inc., Profluent Bio, Chan Zuckerberg Biohub).
