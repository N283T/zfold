# zfold

Standalone protein structure prediction (monomers and multimers) written in **pure Zig 0.17.1 + native Apple Metal GPU**, implementing the full **Apple SimpleFold2** stack (`E1-600M` + `ESMC-6B` + `SimpleFold2-155M..3B` + **A3M MSA** + **SimpleFold2-Confidence** pLDDT/pTM/ipTM/gPDE) with **zero Python, PyTorch, MLX, RDKit, or Xcode CLI dependencies**.

## Architecture

`zfold` runs up to **9.6B+ parameters** (`E1-600M` + `ESMC-6B` + `SimpleFold2-3B` + `SimpleFold2-Confidence`) end-to-end inside a single native Zig binary (`~1.1 MB`):

1. **Pure-Zig Featurization & A3M MSA** (`src/featurize.zig`, `src/aa_templates.zig`, `src/msa.zig`)
   - Embedded CCD ideal heavy-atom reference conformers for all 20 standard amino acids (167 atoms total), AF3 atom-name character one-hot encoding, representative atom indices (Cβ / Cα for Gly), 4D token & atom rotary positions, and monomer/multimer entity/sym ID assignment (`:` chain separator or multi-record FASTA).
   - Native `.a3m` MSA parser (strips lowercase insertions and `.`), deterministic subsampling (`--n-msa 8`), and gap-free homolog context assembly.
2. **Profluent-Bio E1-600M** (`src/e1.zig`)
   - 30-layer Transformer (`d=1280`, 20 heads, `clip_qkv=8.0`), supporting both single-sequence and multi-sequence MSA context with per-sequence `within_seq_position_ids` (`θ=10000`, block-diagonal mask) and `global_position_ids` (`θ=500000`, block-causal mask every 3rd layer), exporting all 31 per-layer states.
3. **Biohub ESMC-6B** (`src/esmc.zig`)
   - 80-layer Transformer (`d=2560`, 40 heads, `ffn=6912`, `inv_res_scale = 1/sqrt(80/36)`, full-`d_model` Q/K LayerNorm, split-half SwiGLU, homomer dedup), streaming directly from 6-shard `.safetensors` via `mmap` and exporting all 81 per-layer states.
4. **SimpleFold2 `BioMoleculeFlowTransformer` + AF3/EDM Flow-Matching Sampler** (`src/sf2.zig`)
   - Auto-infers layer depths and hidden dimensions from checkpoint shapes — the exact same code runs `155m`, `410m`, `850m`, and the flagship `3b` (`d=2048`, 32 heads, 56 transformer blocks).
   - Multi-sample generation (`--num-samples K`) reuses `encoding_trunk` latents, RoPE tables, and GPU scratch buffers across all samples.
5. **SimpleFold2-Confidence Head & Multi-Sample Ranking** (`src/confidence.zig`)
   - Runs the 3B confidence trunk at `t=1.0` followed by the 4-layer pair track (`pair_rank=64`, pair-biased 32-head attention, outgoing & incoming AlphaFold2 Triangle Multiplicative Updates, pair transitions) and pLDDT / pAE / pDE / distogram heads.
   - Computes per-atom **pLDDT** (written into mmCIF/PDB B-factor column), **pTM**, **ipTM** (multimers), **gPDE**, AF3 steric clash veto, and **ranking score**, with optional `--json-summary`.
6. **Native Apple Metal Compute Engine** (`src/metal.zig`, `src/gpu.zig`, `src/shaders/ops.metal`)
   - Loads `Metal.framework` and `libobjc` at runtime via `dlopen` + `objc_msgSend` and compiles MSL 3.1 kernels from embedded source (`fastMathEnabled = false`, native `bfloat` support) — no Xcode or `xcrun metal` required.
   - Custom `simdgroup_float8x8` tiled F32/BF16 GEMM, O(1)-memory online-softmax SDPA (global, block-local `(32, 128)`, O(L) sequence-ID within/causal masks, and additive float pair bias), LayerNorm, RMSNorm, fused AdaLN `modulate_ln`, 1D/4D RoPE, Fourier encoding, token pooling, triangle multiplicative contraction, and pLDDT projection.
7. **Structure Output** (`src/cif_writer.zig`)
   - Writes standard mmCIF (`.cif`) or PDB (`.pdb`) all-atom coordinates with pLDDT B-factors.

## Verification & Benchmarks (Apple M5 Ultra, 96 GiB)

### 1. Numerical Parity vs Official Apple SimpleFold2

Verified with identical Gaussian noise streams (`scripts/oracle_verify.py`, `scripts/oracle_verify_3b_conf.py`):

| Benchmark | Metric | Result |
|---|---|---|
| **SF2-155M vs IEEE FP32 CPU oracle** (step-0 velocity) | Cosine / `rel_L2` | **`1.0000000`** / **`6.33e-6`** |
| **SF2-155M vs IEEE FP32 CPU oracle** (20-step coords) | Kabsch all-atom RMSD | **`0.00053 Å`** |
| **ConfidenceHead vs IEEE FP32 CPU oracle** (153 atoms) | pLDDT RMSE / pTM diff | **`0.0030`** / **`< 1e-4`** |
| **E1-600M single-seq** (31 layers, Zig+Metal vs MLX) | Cosine / `rel_L2` | **`0.9999978`** / `2.36e-3` |
| **E1-600M with A3M MSA** (31 layers, Zig+Metal vs MLX) | Cosine / `rel_L2` | **`0.9999986`** / `2.05e-3` |
| **ESMC-6B** (81 layers, Zig+Metal vs MLX) | Cosine / `rel_L2` | **`0.9999991`** / `2.46e-3` |
| **End-to-End 200-step `155M`** (F32 / `--bf16` vs MLX) | Kabsch all-atom RMSD | **`0.0118 Å`** / **`0.0154 Å`** (7.4 s) |
| **End-to-End 200-step `3B`** (`--bf16` vs MLX) | Kabsch all-atom RMSD | **`0.00855 Å`** (21.6 s sample) |

### 2. Experimental Crystal & NMR Structure Folding (`--bf16 --steps 200 --seed 42`)

Pure-Zig single-sequence predictions (zero MSA, zero templates) evaluated against experimental PDB structures (`scripts/benchmark_crystals.py`):

| Target | Len | Chains | SF2-155M Cα RMSD (TM) | **SF2-3B Cα RMSD (TM)** | SF2-3B Wall |
|---|---:|---:|---:|---:|---:|
| `6MRR` (de novo NTF2-like) | 68 | 1 | 2.13 Å (0.835) | **0.32 Å (0.988)** | 44.5 s |
| `1BRS` (Barnase–Barstar complex) | 197 | 2 | 0.69 Å (0.983) | **0.37 Å (0.995)** | 35.8 s |
| `1L2Y` (Trp-cage) | 20 | 1 | 4.30 Å (0.046) | **0.67 Å (0.485)** | 41.0 s |
| `2GB1` (Protein G) | 56 | 1 | 4.13 Å (0.440) | **0.96 Å (0.876)** | 47.8 s |
| `1QYS` (Top7 de novo) | 91 | 1 | 1.30 Å (0.896) | **1.19 Å (0.919)** | 29.7 s |
| `1UBQ` (Human Ubiquitin) | 76 | 1 | 0.90 Å (0.953) | **1.96 Å (0.924)** | 30.2 s |
| `5CAJ` + `5caj-a.a3m` (MSA, n=8) | 261 | 1 | **1.79 Å (0.968)** | — | 11.3 s (155M) |

On `1BRS` (`--model 3b --num-samples 3 --confidence --bf16`), all 3 samples fold to `0.37–0.43 Å` Cα RMSD (`TM = 0.993–0.995`) with `pLDDT = 96.4`, `pTM = 0.891`, `ipTM = 0.885`, `gPDE = 0.33 Å`, `clash = false` (scoring all 3 samples in 7.3 s).

## Build & Usage

Requires Zig `0.17.1` on Apple silicon macOS (`aarch64-macos`).

```bash
zig build -Doptimize=ReleaseFast
zig build test --summary all
```

### Model Weights

`zfold` reads standard `.safetensors` directories from `~/.cache/simplefold2/` (or `$SIMPLEFOLD2_CACHE` / `--cache-dir`):

- `~/.cache/simplefold2/e1-600m/` — `Profluent-Bio/E1-600m`
- `~/.cache/simplefold2/esmc-6b/` — `biohub/ESMC-6B`
- `~/.cache/simplefold2/simplefold2_155m/` or `simplefold2_3b/` (also `410m`, `850m`) — Apple SimpleFold2 checkpoints
- `~/.cache/simplefold2/simplefold2_confidence/` — Apple SimpleFold2-Confidence (optional, for `--confidence`)

### Examples

```bash
# Fast monomer folding with SimpleFold2-155M
./zig-out/bin/zfold --sequence NLYIQWLKDGGPSSGRPPPS -o 1l2y.cif --bf16

# Flagship SimpleFold2-3B heterodimer with 3 samples, Confidence ranking, pLDDT B-factors & JSON summary
./zig-out/bin/zfold --sequence "VINTFDGVADYL...:KKAVINGEQIRS..." \
  --model 3b --bf16 --num-samples 3 --confidence \
  -o complex.cif --json-summary complex.json

# MSA-guided folding from FASTA + A3M alignment
./zig-out/bin/zfold --fasta target.fasta --msa target.a3m --n-msa 8 \
  --model 3b --bf16 --confidence -o pred.pdb
```

## License

MIT (see [LICENSE](LICENSE)). Reference architectures and pretrained model weights are copyright their respective authors (Apple Inc., Profluent Bio, Chan Zuckerberg Biohub).
