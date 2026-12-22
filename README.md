# zfold

Standalone multi-model protein structure prediction (monomers and multimers) written in **pure Zig 0.17.1 + native Apple Metal GPU**, with **zero Python, PyTorch, MLX, RDKit, or Xcode CLI dependencies** at runtime.

### Supported Models

| Model | Flag | Parameters | Architecture |
|---|---|---:|---|
| **Apple SimpleFold2** | `--model 155m\|410m\|850m\|3b` | up to **9.6B** | `E1-600M` (with A3M MSA) + `ESMC-6B` + `BioMoleculeFlowTransformer` + `ConfidenceHead` |
| **Boltz-2** | `--model boltz2` | **521M** | `InputEmbedder` + `MSAModule` (4 blocks) + `PairformerModule` (64 blocks, 3 recycles) + EDM `AtomDiffusion` (24-layer `TokenTransformer`, Kabsch `weightedRigidAlign`) + `ConfidenceModule` (8-block Pairformer, intra/inter PAE & PDE, pLDDT/pTM/ipTM/gPDE) |

## Architecture

Everything runs inside a single native Zig binary (`~1.2 MB`, zero external Zig dependencies):

1. **Pure-Zig Featurization & A3M MSA** (`src/featurize.zig`, `src/aa_templates.zig`, `src/msa.zig`)
   - Embedded CCD ideal heavy-atom reference conformers for all 20 standard amino acids (167 heavy atoms total), AF3 atom-name character one-hot encoding, representative atom indices (Cβ / Cα for Gly), monomer/multimer entity/sym/asym ID assignment (`:` chain separator or multi-record FASTA).
   - Native `.a3m` MSA parser tracking per-column lowercase deletion counts (`has_deletion`, `deletion_value`, `deletion_mean`, profile) for Boltz-2 and gap-free homolog sampling for E1-600M.
2. **Reusable AF3/Boltz-2 Pairformer Stack** (`src/pairformer.zig`)
   - Shared `LayerNorm`, `Transition` (SwiGLU), `TriMul` (Outgoing & Incoming), `TriAttn` (Starting & Ending Node with fused output gating), `AttentionPairBias` (v2), `PairformerNoSeqLayer`, `PairformerLayer`, and zero-allocation-per-block `Scratch` workspaces.
3. **Boltz-2 Engine** (`src/boltz2.zig`)
   - Full `InputEmbedder` (`AtomEncoder` + 3-layer windowed `W=32, H=128` `AtomAttentionEncoder`), `RelativePositionEncoder` (`r_max=32, s_max=2, fix_sym_check=true`), `ContactConditioning`, `MSAModule` (4 blocks: `PairWeightedAveraging`, `Transition`, `OuterProductMean`, `PairformerNoSeqLayer`), 64-block `PairformerModule` with recycling, `DistogramModule`, `DiffusionConditioning`, EDM `AtomDiffusion` (with random SO(3) augmentation and pure-Zig 3×3 Jacobi SVD Kabsch `weightedRigidAlign`), and 8-block `ConfidenceModule`.
4. **SimpleFold2 Stack** (`src/e1.zig`, `src/esmc.zig`, `src/sf2.zig`, `src/confidence.zig`)
   - Profluent-Bio `E1-600M` (30 layers, MSA context), Biohub `ESMC-6B` (80 layers, 6-shard `mmap`), `BioMoleculeFlowTransformer` (`155m..3b`), and `SimpleFold2-Confidence`.
5. **Native Apple Metal Compute Engine** (`src/metal.zig`, `src/gpu.zig`, `src/shaders/ops.metal`)
   - Loads `Metal.framework` and `libobjc` at runtime via `dlopen` + `objc_msgSend` and compiles MSL 3.1 kernels from embedded source (`fastMathEnabled = false`, native `bfloat` support).
   - Custom `simdgroup_float8x8` tiled F32/BF16 GEMM, O(1)-memory online-softmax SDPA (global, block-local, sequence-ID within/causal, strided pair-biased gated, and Boltz-2 `W=32, H=128` windowed atom SDPA), Triangle Multiplicative contraction (split & packed), Triangle Attention (starting & ending node), MSA `PairWeightedAveraging` & `OuterProductMean`, race-free `LayerNorm` / `RMSNorm` / `ModulateLN`, Boltz-2 `AdaLN` & `SwiGLU`, 1D/4D RoPE, Fourier encoding, and token pooling.
6. **Structure Output** (`src/cif_writer.zig`)
   - Writes standard mmCIF (`.cif`) or PDB (`.pdb`) all-atom coordinates with per-atom pLDDT B-factors and optional `--json-summary`.

## Verification & Benchmarks (Apple M5 Ultra, 96 GiB)

### 1. Boltz-2 Numerical Parity vs Official PyTorch CPU FP32

Verified stage-by-stage against upstream `jwohlwend/boltz` (`scripts/boltz2_oracle.py`, `scripts/verify_boltz2_oracle.py`), with bitwise `0.0` determinism across repeated runs:

| Stage (`1L2Y`, 3 recycles / 256 Pairformer blocks) | Cosine | `rel_L2` | RMSE |
|---|---:|---:|---:|
| `s_inputs` (`InputEmbedder`) | **`1.00000000`** | `6.40e-8` | `1.95e-8` |
| `z_init` (`RelativePositionEncoder` + pair init) | **`1.00000000`** | `8.45e-8` | `5.19e-7` |
| `s_trunk` (after 4 passes × 64 Pairformer blocks) | **`1.00000000`** | **`1.07e-6`** | `6.53e-5` |
| `z_trunk` (after 4 passes × 64 Pairformer blocks) | **`1.00000000`** | **`3.30e-7`** | `1.33e-5` |
| `pdistogram` | **`1.00000000`** | `4.26e-7` | `4.92e-6` |
| `step0_denoised` (`AtomDiffusion` denoiser) | **`1.00000000`** | **`1.95e-6`** | **`0.000019 Å`** |
| `ConfidenceModule` (`pLDDT` 0–100 / `pTM` / `gPDE`) | **`1.00000000`** | **`1.16e-7`** | **`0.000011`** (`96.14` vs `96.14`, `0.5007` vs `0.5007`) |

2-chain heterodimer parity (`NLYIQWLKDG:GPSSGRPPPS`, 1 recycle): `s_trunk rel_L2 = 9.97e-7`, `z_trunk rel_L2 = 3.85e-7`, `step0_denoised rel_L2 = 1.62e-6`, `pLDDT = 58.95 vs 58.95`, `pTM = 0.1648 vs 0.1648`, `ipTM = 0.0059 vs 0.0059`.

### 2. SimpleFold2 Numerical Parity vs Official Apple SimpleFold2

Verified with identical Gaussian noise streams (`scripts/oracle_verify.py`, `scripts/oracle_verify_3b_conf.py`):

| Benchmark | Metric | Result |
|---|---|---|
| **SF2-155M vs IEEE FP32 CPU oracle** (step-0 velocity) | Cosine / `rel_L2` | **`1.0000000`** / **`6.33e-6`** |
| **SF2-155M vs IEEE FP32 CPU oracle** (20-step coords) | Kabsch all-atom RMSD | **`0.00053 Å`** |
| **ConfidenceHead vs IEEE FP32 CPU oracle** (153 atoms) | pLDDT RMSE / pTM diff | **`0.0030`** / **`< 1e-4`** |
| **E1-600M single-seq / A3M MSA** (31 layers vs MLX) | Cosine | **`0.9999978`** / **`0.9999986`** |
| **ESMC-6B** (81 layers vs MLX) | Cosine | **`0.9999991`** |
| **End-to-End 200-step `155M` / `3B`** (`--bf16` vs MLX) | Kabsch all-atom RMSD | **`0.0154 Å`** / **`0.00855 Å`** |

### 3. Experimental Crystal & NMR Structure Folding (`--bf16 --steps 200 --seed 42`)

Evaluated against experimental PDB structures (`scripts/benchmark_crystals.py`):

| Target | Len | Chains | Mode | **Boltz-2 Cα RMSD (TM)** | Boltz-2 Wall | **SF2-3B Cα RMSD (TM)** | SF2-3B Wall |
|---|---:|---:|---|---:|---:|---:|---:|
| `1L2Y` (Trp-cage) | 20 | 1 | zero MSA | **0.55 Å (0.527)** | **13.2 s** | 0.67 Å (0.485) | 41.0 s |
| `6MRR` (de novo NTF2-like) | 68 | 1 | zero MSA | **0.46 Å (0.978)** | **15.3 s** | **0.32 Å (0.988)** | 44.5 s |
| `2GB1` (Protein G) | 56 | 1 | zero MSA | **1.00 Å (0.870)** | **17.8 s** | **0.96 Å (0.876)** | 47.8 s |
| `1UBQ` (Human Ubiquitin) | 76 | 1 | zero MSA | **1.84 Å (0.937)** | **15.5 s** | 1.96 Å (0.924) | 30.2 s |
| `1QYS` (Top7 de novo) | 91 | 1 | zero MSA | 3.36 Å (0.692) | **15.9 s** | **1.19 Å (0.919)** | 29.7 s |
| `1BRS` (Barnase–Barstar) | 197 | 2 | zero MSA | 15.50 Å (0.198)\* | 22.8 s | **0.37 Å (0.995)** | 35.8 s |
| `5CAJ` + `5caj-a.a3m` | 261 | 1 | A3M MSA | **1.66 Å (0.965)** (`pTM=0.912`) | **35.8 s** | 1.79 Å (0.968, 155M) | 11.3 s |

\*Boltz-2 is MSA-driven (without MSA, large natural heterodimers like `1BRS` or `5CAJ` require MSAs — adding `5caj-a.a3m` drops `5CAJ` from `20.65 Å` / `pLDDT=32.6` to **`1.66 Å` / `TM=0.965` / `pLDDT=89.2`**).

## Build & Usage

Requires Zig `0.17.1` on Apple silicon macOS (`aarch64-macos`).

```bash
zig build -Doptimize=ReleaseFast
zig build test --summary all
```

### Model Weights

- **Boltz-2** (`~/.cache/zfold/boltz2/model.safetensors`, exported once from official `boltz-community/boltz-2` `boltz2_conf.ckpt` via `scripts/export_boltz2_safetensors.py`)
- **SimpleFold2** (`~/.cache/simplefold2/` or `$SIMPLEFOLD2_CACHE` / `--cache-dir`): `e1-600m`, `esmc-6b`, `simplefold2_{155m,410m,850m,3b}`, `simplefold2_confidence`

### Examples

```bash
# Boltz-2 monomer folding (200 steps, BF16, built-in ConfidenceModule pLDDT/pTM/gPDE)
./zig-out/bin/zfold --model boltz2 --sequence NLYIQWLKDGGPSSGRPPPS --bf16 -o 1l2y.cif

# Boltz-2 with A3M MSA + 3 ranked samples + JSON summary
./zig-out/bin/zfold --model boltz2 --fasta target.fasta --msa target.a3m --n-msa 256 \
  --bf16 --num-samples 3 -o pred.cif --json-summary pred.json

# SimpleFold2-3B heterodimer with 3 samples & Confidence ranking (zero MSA)
./zig-out/bin/zfold --model 3b --sequence "VINTFDGVADYL...:KKAVINGEQIRS..." \
  --bf16 --num-samples 3 --confidence -o complex.cif --json-summary complex.json
```

## License

MIT (see [LICENSE](LICENSE)). Reference architectures and pretrained model weights are copyright their respective authors (MIT Boltz team, Apple Inc., Profluent Bio, Chan Zuckerberg Biohub).
