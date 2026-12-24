# zfold

Standalone multi-model biomolecular structure prediction & equilibrium ensemble engine written in **pure Zig 0.17.1 + native Apple Metal GPU, NVIDIA CUDA GPU (`dlopen` + NVRTC + cuBLAS), & cross-platform multi-threaded SIMD CPU** (`--device auto|metal|cuda|cpu`, macOS & Linux `x86_64`/`aarch64`), with **zero Python, PyTorch, MLX, RDKit, Xcode CLI, or compile-time CUDA SDK dependencies**.

### Supported Models

| Model | Flag | Parameters | Capabilities |
|---|---|---:|---|
| **Apple SimpleFold2** | `--model 155m\|410m\|850m\|3b` | up to **9.6B** | Protein monomers & multimers, A3M MSA (`E1-600M` + `ESMC-6B` + `BioMoleculeFlowTransformer` + `ConfidenceHead`) |
| **Boltz-2** | `--model boltz2` (+ `--affinity`) | **521M** (+ **8.4M** aff) | **Proteins, DNA, RNA, SMILES & wwPDB CCD ligands** (pure-Zig 3D ETKDGv3/UFF conformers via [`zchem`](https://github.com/N283T/zchem)), A3M MSA, **`TemplateV2Module` (`--template`, 81 weights)**, **native `cyclic_period` / `cyclic_conditioning_init` (`--cyclic`)**, 64-block Pairformer trunk + EDM `AtomDiffusion` + 8-block `ConfidenceModule` + **universal `--affinity` binding affinity head** (`boltz2_aff`, works across `boltz2`, `chai1`, `protenix2`, `esmfold2`, `bioemu2`) |
| **Microsoft BioEmu2** (`bioemu2-preview`) | `--model bioemu2` | **512M** | **Equilibrium structural ensembles & structure prediction** (`--bioemu2-mode equilibrium\|structure`, `--num-samples K`) across proteins, DNA/RNA, and SMILES/CCD ligands; `PairMixerSequenceEmbedder` (4 MSA + 48 PairMixer blocks) + 16-layer dual-stream EDM denoiser |
| **DeepMind AlphaFold 2** (`model_1_ptm`, `model_1_multimer_v3`) | `--model af2\|af2-multimer` | **93M** | **Fast single-pass Evoformer + Invariant Point Attention (IPA) Structure Module** (monomer & multimer v3 auto-detected from `.safetensors`), **`TemplateEmbedding` (`--template`, including Multimer v3 blank template)**, `nearest_neighbor_clusters` per-chain A3M MSA + ExtraMSA stack, rigid-body torsion all-atom (`atom14 -> atom37`) reconstruction, `pLDDT`, `pTM`, `ipTM`, `ipSAE` |
| **OpenFold** (`finetuning_no_templ_ptm_1.pt`) | `--model openfold\|of` | **93M** | **Template-free OpenFold Evoformer + IPA Structure Module** (`scripts/export_openfold_safetensors.py` -> native `af2.zig` Metal BF16/Q8/Q4 backend), A3M MSA + ExtraMSA stack, `pLDDT`, `pTM` (`0.37 s` fold on `1UBQ`, `99.9 MiB` in Q8) |
| **DeepMind AlphaFold 3** (`af3.bin.zst`) | `--model af3` | **368M** | **Official AlphaFold 3 all-atom biomolecular predictor** (proteins, multimers, DNA, RNA, SMILES/CCD ligands via `zchem`, A3M MSA); clamped `W_q=32/W_k=128` `AtomCrossAttEncoder` + 2-block `TemplateEmbedding` + 4-block `MSAStack` + 48-block `Pairformer` + 24-block `DiffusionHead` (Karras EDM) + 4-block `ConfidenceHead` (`pLDDT`, `pTM`, `ipTM`, `ipSAE`, `PoseBusters`, `--affinity`, `--inpaint`, `--restraints`, `--symmetry`, `--screen`) |
| **Biohub ESMFold2** (`ESMFold2-Experimental-Fast` + `ESMC-6B`) | `--model esmfold2\|ef2` | **6.2B** | **Ultra-fast zero-MSA all-atom folding** (proteins, multimers, DNA/RNA, SMILES/CCD ligands via `zchem`); `ESMC-6B` + `LanguageModelShim` + 3-block SWA 3D-RoPE atom encoder + 24-block pair-only trunk (×4 passes) + 10-step Karras EDM diffusion + 4-block `ConfidenceHead` (`pLDDT`, `pTM`, `ipTM`) |
| **ByteDance Protenix-2** (`protenix_base_default_v2.0.0`) | `--model protenix2\|px2` | **464M** | **Scaled AlphaFold 3 (`c_z=256`, `c_m=128`) all-atom complex predictor** (proteins, multimers, DNA/RNA, SMILES/CCD ligands via `zchem`, A3M MSA); 4-block `MSAModule` + 48-block `PairformerStack` + 24-block `DiffusionModule` (Karras EDM) + 4-block `ConfidenceHead` (`pLDDT`, `pTM`, `ipTM`) |
| **Chai Discovery Chai-1** (`models_v2` + `ESM2-3B`) | `--model chai1` | **3.1B** | **ESM2-3B-augmented all-atom biomolecular predictor** (proteins, multimers, DNA/RNA, SMILES/CCD ligands via `zchem`, A3M MSA); `ESM2-3B` + `FeatureEmbedding` + `TokenEmbedder` + 4-block `MSAModule` + 48-block parallel `PairformerStack` + 16-block `DiffusionModule` (2nd-order Heun EDM) + 4-block `ConfidenceHead` (`pLDDT`, `pTM`, `ipTM`) |

## Architecture

Everything runs inside a single native Zig binary (`~1.5 MB`), with `zchem` as its only Zig dependency for pure-Zig cheminformatics:

1. **Pure-Zig Biomolecular Featurization & Cheminformatics** (`src/featurize.zig`, `src/aa_templates.zig`, `src/nucleic_templates.zig`, `src/ligand.zig`, `src/msa.zig`)
   - Embedded wwPDB CCD ideal heavy-atom templates for all 20 standard amino acids, 4 RNA nucleotides (`A/G/C/U`), and 4 DNA nucleotides (`DA/DG/DC/DT`).
   - Pure-Zig small-molecule ligand pipeline powered by `zchem`: SMILES parsing + ETKDGv3/UFF 3D conformer generation (`--smiles`), standalone `.cif` or streaming `components.cif.gz` CCD lookup (`--ccd`, `--ccd-dir`), aromaticity perception, and Boltz-2 bond type encoding (`token_bonds`, `type_bonds`).
   - Native `.a3m` MSA parser tracking per-column lowercase deletion counts (`has_deletion`, `deletion_value`, `deletion_mean`, profile) for Boltz-2/BioEmu2 and homolog sampling for E1-600M.
2. **Reusable Pairformer / PairMixer Stack** (`src/pairformer.zig`)
   - Shared `LayerNorm`, `Transition` (SwiGLU), `TriMul` (Outgoing & Incoming packed), `TriAttn` (Starting & Ending Node), `AttentionPairBias`, `PairformerNoSeqLayer`, and `PairformerLayer`.
3. **Boltz-2 Engine & Universal Binding Affinity** (`src/boltz2.zig`, `src/affinity.zig`)
   - Full `InputEmbedder` (`AtomEncoder` + 3-layer windowed `W=32, H=128` `AtomAttentionEncoder` + per-token `mol_type` conditioning + single-sequence `affinity=True` profile), `RelativePositionEncoder`, `ContactConditioning`, `token_bonds` / `token_bonds_type`, 4-block `MSAModule`, 64-block `PairformerModule` with recycling, `DistogramModule`, `DiffusionConditioning`, EDM `AtomDiffusion` (SO(3) augmentation + pure-Zig 3×3 Jacobi SVD Kabsch `weightedRigidAlign`), and 8-block `ConfidenceModule` (with dynamic nonpolymer frames and `ligand_iptm`).
   - **Universal `--affinity` (`boltz2_aff`)**: spatial+contiguous `AffinityCropper` (`neighborhood_size=10`, `max_tokens_protein=200`, `max_tokens=256`, `max_atoms=2048`), universal 3D coordinate mapper from any model's predicted complex (`boltz2`, `chai1`, `protenix2`, `esmfold2`, `bioemu2`), `affinity_module1` (8 masked `PairformerNoSeqLayer`s) + `affinity_module2` (4 masked `PairformerNoSeqLayer`s) FP32 ensemble, `--affinity-pose input|rediffuse`, and optional `--affinity-mw-correction` (via `zchem.descriptors.molWeight`).
4. **BioEmu2 Engine** (`src/bioemu2.zig`)
   - Full `bioemu2-preview` `InputEmbedder` (`s_inputs [T, 455]`), `PairMixerSequenceEmbedder` (method conditioning `4=equilibrium` / `7=structure`, 4 MSA layers + 48 PairMixer blocks × 4 passes), 64-bin `DistogramModule`, and 16-layer dual-stream `BioMoaCModel` EDM denoiser (windowed atom transformer `q [N, 128]`, global token transformer `a [T, 768]`, bidirectional adaLN-Zero SwiGLU coupling `896 -> 128/768`, dual-stream readout).
5. **AlphaFold 2 & OpenFold Engine** (`src/af2.zig`, `src/af2_constants.zig`, `scripts/export_openfold_safetensors.py`)
   - Unified monomer (`model_1..5_ptm`), OpenFold (`finetuning_no_templ_ptm_1.pt`), and multimer (`model_1..5_multimer_v3`) graph: `InputEmbedder` + `RecyclingEmbedder` (15-bin pseudo-beta distogram), 4-block `ExtraMSAStack` (Global Column Attention), 48-block `EvoformerStack` (Row/Col Attention, OuterProductMean, Triangle Multiplication & Attention), 8-iteration shared-weight IPA + `QuatRigid` Structure Module, torsion `AngleResnet` + canonical `atom14 -> atom37` reconstruction, and `pLDDT` / `PAE` / `pTM` / `ipTM` / `ipSAE` heads.
6. **AlphaFold 3 Engine** (`src/af3.zig`, `scripts/export_af3_safetensors.py`)
   - Official DeepMind AlphaFold 3 (`af3.bin.zst`, 368.38M params, 100% 405/405 record coverage): `evoformer_conditioning` clamped-window (`W_q=32, W_k=128`) `AtomCrossAttEncoder` (`c_s_inputs=447`, atomic-number element encoding, 31-class polymer/nucleic vocabulary), 2-block `TemplateEmbedding` (`c_t=64`), 4-block `MSAStack` (`c_m=64`), 48-block `TrunkPairformer` (`c_s=384, c_z=128`, exact `GridSelfAttention` pre-transpose bias), `DiffusionHead` (fixed 256-dim Fourier noise embeddings, 24-block flattened super-block `DiffusionTransformer`, 3-block encoder/decoder `CrossAttTransformer`), and 4-block `ConfidenceHead` (`pLDDT`, `PAE`, `pTM`, `ipTM`, `ipSAE`/`pDockQ2`/`LIS`). Supports `--bf16`/`--q8`/`--q4`, `--inpaint`, `--restraints`, `--symmetry`, `--screen`, `--affinity`, and `PoseBusters`.
6. **ESMFold2 Engine** (`src/esmfold2.zig`, `src/esmfold2_constants.zig`)
   - Biohub `ESMC-6B` (`embedSequenceWithEmbed`: slot 0 = raw embed, 1..79 = block 0..78, 80 = final_norm) + `LanguageModelShim` (`SingleToPair([a*b | a-b])` + GELU MLP), 3-block SWA 3D+UID RoPE atom transformer, 4-pass × 24-block pair-only `FoldingTrunk` (`TriMulOut + TriMulIn + PairTransition`), 12-block pair-biased `DiffusionModule` (10-step Karras EDM capped at `σ ≤ 256`), and 4-block `ConfidenceHead` (row attention pooling + per-atom 50-bin `pLDDT` + `PAE`/`pTM`/`ipTM`).
7. **Protenix-2 Engine** (`src/protenix2.zig`)
   - Scaled AF3 (`c_s=384, c_z=256, c_m=128, c_token=768`): `InputFeatureEmbedder` (chained cross-attention `AtomAttentionEncoder`, `W_q=32/W_k=128`), 4-block `MSAModule` (`OuterProductMean` + `MSAPairWeightedAveraging` + pair stack), 48-block `PairformerStack` (`H_tri=8, D_tri=32, H_apb=16, D_apb=24`), invariant-precomputed `DiffusionConditioning` + 24-block `DiffusionTransformer` + `AtomAttentionDecoder` (Karras EDM), and 4-block `ConfidenceHead` (`pLDDT`, `PAE`, `pTM`, `ipTM`).
8. **Chai-1 Engine** (`src/esm2.zig`, `src/chai1.zig`)
   - Standalone 36-layer `ESM2-3B` (`C=2560, H=40, D=64`, split-half RoPE, exact GELU) + `FeatureEmbedding` (`ATOM`, `ATOM_PAIR`, `TOKEN`, `TOKEN_PAIR`, `MSA` + ligand bond projection) + `TokenEmbedder` (3-block parallel `AtomTransformer` with same-ref-space mask) + recycled Trunk (4-block `MSAModule` with 8-head 8×8 OPM & outer residual + 48-block parallel `PairformerStack`) + 16-block `DiffusionModule` (2nd-order Heun EDM sampler) + 4-block `ConfidenceHead` (ATOM37 per-atom `pLDDT`, `PAE`, `pTM`, `ipTM`).
9. **SimpleFold2 Stack** (`src/e1.zig`, `src/esmc.zig`, `src/sf2.zig`, `src/confidence.zig`)
   - Profluent-Bio `E1-600M` (30 layers), Biohub `ESMC-6B` (80 layers, 6-shard `mmap`), `BioMoleculeFlowTransformer` (`155m..3b`), and `SimpleFold2-Confidence`.
10. **Native Apple Metal & Cross-Platform SIMD CPU Compute Engine + Fused Q8/Q4 Quantization** (`src/metal.zig`, `src/cpu_ops.zig`, `src/gpu.zig`, `src/shaders/ops.metal`, `src/safetensors.zig`)
    - Runtime `dlopen` of `Metal.framework` + embedded MSL 3.1 kernels (`fastMathEnabled = false`, native `bfloat`), plus a complete **cross-platform multi-threaded SIMD CPU backend (`--device auto|metal|cpu`, `--threads N`)** covering all 74 compute ops with a persistent spin-then-futex thread pool, register-blocked SIMD `F32`/`BF16`/`Q8`/`Q4` GEMMs (plus automatic macOS Accelerate AMX `cblas_sgemm` acceleration), and zero-overhead `auto` fallback on Linux `x86_64` / `aarch64`.
    - Hardware-accelerated `simdgroup_bfloat8x8` (BF16) / `simdgroup_float8x8` (FP32) tiled GEMMs (`BM=64, BN=64, BK=32` + specialized small-M `16×32` tile, `float4` loads, hardware-transposed `simdgroup_load`, direct `simdgroup_store`), **fused on-the-fly dequantizing Q8 (`G=32` & `colabfold-metal`-compatible per-channel INT8) and Q4 (`G=32` affine `half2` INT4) `simdgroup_bfloat8x8` GEMMs** (`--q8`, `--q4`, plus auto-detected pre-quantized `.safetensors`), **FlashAttention-2 `simdgroup_float8x8` MMA** (`BQ=32, BK=32`, `D ≤ 64`) for `TriAttn`, AF2 MSA Row/Col Attention, Pair-Biased Gated SDPA, and `W=32/H=128` Windowed Atom SDPA, `16×16×16` SMEM + `4×4` register-blocked `TriMul` (separate & packed), `simdgroup_float8x8` MMA `OuterProductMean` (`32×32` & Chai-1 8-head `8×8`), tiled SMEM MSA `PairWeightedAveraging`, single-pass register-cached `LayerNorm` / `RMSNorm` / `ModulateLN`, and 8-thread NEON SIMD `safetensors` weight loading.
11. **Biomolecular Structure Output** (`src/cif_writer.zig`, `src/af2.zig`)
   - Writes standard mmCIF (`.cif`) or PDB (`.pdb`) all-atom coordinates for proteins (`ATOM`), DNA/RNA (`ATOM` with `DA/DG/DC/DT/A/G/C/U`), and small-molecule ligands (`HETATM` with element symbols and per-atom pLDDT B-factors).

## Verification & Benchmarks (Apple M5 Ultra, 96 GiB)

### 1. Stage-by-Stage FP32 Numerical Parity vs Official PyTorch CPU

All seven model families achieve exact numerical parity against upstream FP32 CPU references, with bitwise `0.0` determinism across repeated runs:

| Model / Target | `s_inputs` `rel_L2` | `s_trunk` `rel_L2` | `z_trunk` `rel_L2` | `step0_denoised` `rel_L2` (RMSE) | Confidence / Notes |
|---|---:|---:|---:|---:|---|
| **Boltz-2** (`1L2Y`, 3 recycles) | `6.40e-8` | `1.07e-6` | `3.30e-7` | **`1.95e-6`** (`0.000019 Å`) | `pLDDT 96.14 vs 96.14`, `pTM 0.5007 vs 0.5007` |
| **Boltz-2 4-Entity Complex** (`Prot + DNA + RNA + CCD GOL`) | `1.37e-7` | `1.02e-6` | `4.58e-7` | **`2.08e-6`** (`0.000018 Å`) | `pLDDT 68.33 vs 68.33`, `pTM 0.3076`, `ipTM 0.2042`, `gPDE 0.4923` (exact 4-digit match) |
| **Boltz-2 Affinity (`boltz2_aff`)** (`1L2Y` + Aspirin) | — | — | `1.03e-6` (`z_mod1`) / `5.40e-7` (`z_mod2`) | — | `ens_val abs_err 3.49e-7`, `ens_prob abs_err 7.51e-8`, `prob2 abs_err 9.13e-10`, `mw_corr abs_err 3.28e-7` |
| **BioEmu2** (`1L2Y`, equilibrium, 2 passes) | `1.49e-7` | `3.22e-8` | `2.92e-7` | **`6.52e-6`** (`0.000038 Å`) | `ctx_q0 = 0.00e+00`, bitwise `0`-byte diff across runs |
| **AlphaFold 2 Monomer** (`model_1_ptm`, `1L2Y`, 4 passes) | `3.94e-8` (`m_init`) | `3.13e-7` (`single`) | `3.77e-7` (`pair`) | **`1.73e-6`** (`pos37`, `0.000004 Å`) | `pLDDT 88.42 vs 88.42`, `pTM 0.1142 vs 0.1142` (`0.64 s`) |
| **AlphaFold 2 Multimer** (`model_1_multimer_v3`, `1L2Y`, 4 passes) | `3.21e-8` (`m_init`) | `4.27e-7` (`single`) | `5.42e-7` (`pair`) | **`6.26e-7`** (`pos37`, `0.000001 Å`) | `pLDDT 66.96 vs 66.96`, `pTM 0.0656 vs 0.0656` (`0.63 s`) |
| **ESMFold2** (`Experimental-Fast`, `1L2Y`, 4 passes) | `4.67e-5` (RMSE) | `8.31e-6` (`lm_z`) | `2.00e-3` (RMSE) | **`0.0018 Å`** (`t=20`) | **`pLDDT 89.97 vs 89.97`**, **`pTM 0.3278 vs 0.3278`**, `plddt_atom RMSE 5.05e-6`, `pae RMSE 1.14e-4` |
| **Protenix-2** (`v2.0.0`, `1L2Y`, 2 cycles) | **`1.37e-8`** | **`2.39e-7`** | **`7.18e-7`** | **`1.41e-6`** (`0.000007 Å`) | **`pLDDT 91.24 vs 91.24`**, **`pTM 0.3348 vs 0.3348`**, `plddt_atom rel 1.03e-7` |
| **Chai-1** (`models_v2` + `ESM2-3B`, `1L2Y`, 3 recycles) | **`9.08e-7`** (`esm`) / **`1.38e-6`** (`s_init`) | **`6.28e-7`** | **`6.40e-7`** | **`3.35e-7`** (`0.000008 Å`) | **`pLDDT 91.90 vs 91.90`**, **`pTM 0.5576 vs 0.5576`**, `plddt_atom rel 1.14e-7`, `pae rel 4.69e-7` |
| **SimpleFold2-155M** (`1L2Y` vs IEEE FP32) | — | — | — | `6.33e-6` (vel0) | 20-step Kabsch RMSD **`0.00053 Å`**, `pLDDT` RMSE `0.0030` |

### 2. Biomolecular Complexes & Universal Binding Affinity (`--bf16 --affinity`)

| Complex | Model / Mode | Wall (Aff) | Structure / Crop | Affinity (`pred_value`, `IC50`, `ΔG`, `P(binder)`) |
|---|---|---:|---|---|
| **Streptavidin + D-Biotin** | `boltz2 --affinity` | **6.43 s** (**0.11 s**) | `lig_ipTM=0.9719`, full (`143 tok`) | `val=+0.156`, `IC50=1.43 µM`, `ΔG=-7.97 kcal/mol`, **`P=0.849`** |
| **Streptavidin + Aspirin** (decoy) | `boltz2 --affinity` | **6.41 s** (**0.07 s**) | `lig_ipTM=0.9401`, full (`140 tok`) | `val=+1.780`, `IC50=60.3 µM`, `ΔG=-5.76 kcal/mol`, **`P=0.488`** |
| **Streptavidin + D-Biotin** | `chai1 --affinity` | **10.46 s** (**1.21 s**) | `ipTM=0.9857`, `pLDDT=96.74` | `val=+0.192`, `IC50=1.56 µM`, `ΔG=-7.92 kcal/mol`, **`P=0.841`** |
| **Streptavidin + D-Biotin** | `esmfold2 --affinity` | **9.46 s** (**1.24 s**) | `ipTM=0.9824`, `pLDDT=96.31` | `val=+0.235`, `IC50=1.72 µM`, `ΔG=-7.86 kcal/mol`, **`P=0.842`** |
| **Streptavidin + D-Biotin** | `protenix2 --affinity` | **9.15 s** (**1.21 s**) | full (`143 tok`, zero MSA) | `val=+0.175`, `IC50=1.50 µM`, `ΔG=-7.94 kcal/mol`, **`P=0.856`** |
| **CA-II (260 aa) + Acetazolamide** | `boltz2 --affinity` | **13.49 s** (**2.40 s**) | `lig_ipTM=0.9633`, **cropped `212/273 tok`** | **`val=-0.766`**, **`IC50=171 nM`**, **`ΔG=-9.23 kcal/mol`**, **`P=0.982`** |
| **CA-II (260 aa) + Acetazolamide** | `protenix2 --affinity` | **19.26 s** (**4.10 s**) | **cropped `213/273 tok`** (zero MSA) | **`val=-0.226`**, `IC50=594 nM`, `ΔG=-8.49 kcal/mol`, **`P=0.966`** |
| **Drew-Dickerson B-DNA 12-bp duplex** | `boltz2` (`--dna ...`) | **13.3 s** | `pLDDT=98.29`, `score=0.8760` | 12/12 Watson-Crick `C1'-C1'` mean **`10.53 Å`** (ideal ~10.6 Å) |
| **U1A Protein + U1 snRNA Hairpin** | `boltz2` (`--rna ...`) | **19.9 s** | `pLDDT=87.48`, `pTM=0.7972`, `ipTM=0.6978` | 82 protein–RNA interface atoms `< 4 Å` |

### 3. Experimental Crystal / NMR Folding & BioEmu2 Ensembles (`--bf16 --steps 200 --seed 42`)

| Target | Len | Mode | **ESMFold2 Cα RMSD (TM)** | **AlphaFold 2 Cα RMSD (TM)** | **Boltz-2 Cα RMSD (TM)** | **BioEmu2 Cα RMSD (TM)** | **SF2-3B Cα RMSD (TM)** |
|---|---:|---|---:|---:|---:|---:|---:|
| `1L2Y` (Trp-cage) | 20 | zero MSA | **0.70 Å** (`pLDDT=89.8`, **0.85 s**) | **0.61 Å** (`pLDDT=88.4`, **1.0 s**) | **0.55 Å (0.527)** (13.2 s) | **0.30 Å (0.765)** (14.5 s); eq 5-sample `0.58–1.94 Å` | 0.67 Å (0.485) (41.0 s) |
| `6MRR` (de novo NTF2) | 68 | zero MSA | **1.18 Å (0.934)** (`pLDDT=81.2`, **1.0 s**) | **1.89 Å (0.857)** (`pLDDT=85.1`, **0.83 s**); multimer **1.84 Å** | **0.46 Å (0.978)** (15.3 s) | **1.61 Å (0.912)** (16.8 s) | **0.32 Å (0.988)** (44.5 s) |
| `2GB1` (Protein G) | 56 | zero MSA | **0.93 Å (0.885)** (`pLDDT=83.1`, **1.1 s**) | — | **1.00 Å (0.870)** (17.8 s) | 3.06 Å (0.627) (19.0 s) | **0.96 Å (0.876)** (47.8 s) |
| `1UBQ` (Ubiquitin) | 76 | zero MSA | — | — | **1.84 Å (0.937)** (15.5 s) | — | 1.96 Å (0.924) (30.2 s) |
| `1QYS` (Top7) | 91 | zero MSA | **2.95 Å (0.740)** (`pTM=0.809`, **1.2 s**) | — | 3.36 Å (0.692) (15.9 s) | — | **1.19 Å (0.919)** (29.7 s) |
| `1BRS` (Barnase–Barstar) | 195 | zero MSA (2 chains) | **0.59 Å (0.990)** (`ipTM=0.946`, **3.1 s**) | — | 15.50 Å (needs MSA) | — | **0.37 Å (0.995)** (35.8 s) |
| `5CAJ` + `5caj-a.a3m` | 261 | A3M MSA | — | **1.81 Å (0.962)** (`pLDDT=94.0`, `pTM=0.906`, **5.35 s**) | **1.66 Å (0.965)** (`pTM=0.912`, 35.8 s) | — | 1.79 Å (0.968, 155M, 11.3 s) |

### 4. Apple M5 Ultra Metal Throughput (`--bf16`, FP32 Oracle Parity Preserved)

| Model & Target | Workload | Compute (Trunk / Fold) | Diffusion + Conf | Total Wall |
|---|---|---:|---:|---:|
| **AlphaFold 2** `6MRR` (`L=68`) | 3 recycles | **0.33 s** | — | **0.72 s** |
| **OpenFold** `1UBQ` (`L=76`) | 3 recycles (zero MSA, BF16 / Q8) | **0.37 s** | — | **0.79 s** |
| **AlphaFold 3** `1UBQ` (`L=76`) | 4 / 10 cycles, 200 steps (core `0.282 Å` vs Boltz-2) | **0.32 s** / **0.75 s** | **3.25 s** | **4.12 s** |
| **AlphaFold 3** `GCN4` (`L=66`, 2 chains) | 4 cycles, 200 steps (`ipTM=0.777`, `pDockQ2=0.906`) | **0.28 s** | **2.61 s** | **3.52 s** |
| **AlphaFold 3** `B-DNA` (`2×12 nt`) | 4 cycles, 200 steps (`pLDDT=93.26`, `LIS=0.736`) | **0.16 s** | **2.34 s** | **2.60 s** |
| **AlphaFold 2** `5CAJ+MSA` (`L=261`) | 128/1024 MSA, 3 recycles | **5.35 s** | — | **5.40 s** |
| **Boltz-2** `6MRR` (`L=68`) | 3 recycles, 50 steps | **0.36 s** | **0.85 s** | **2.86 s** |
| **Protenix-2** `5CAJ+MSA` (`L=261`) | 128 MSA, 4 cycles, 50 steps | **7.05 s** | **1.56 s** | **8.78 s** |
| **Chai-1** `5CAJ+MSA` (`L=261`) | ESM2-3B + 128 MSA, 3 recycles, 50 steps | **4.71 s** | **2.60 s** | **8.34 s** |
| **ESMFold2** `6MRR` (`L=68`) | ESMC-6B + 4×24 Trunk + Karras EDM | **0.44 s** | **0.11 s** | **7.58 s** |

#### Metal 4 TensorOps (MPP), Batched TriMul, Pairformer MPP & FlashAttention-2 (Apple M5 Ultra, `--bench-kernels` / `--no-mpp`)

`zfold` dynamically compiles `src/shaders/mpp_gemm.metal` with `MTLLanguageVersion4_0` (`0x40000`, silent fallback to MSL 3.1 on older macOS/GPUs; `--no-mpp` disables MPP for A/B comparison) and adds tiled `sdpa_flash_d{32,64,128}` (all 5 `mask_mode`s, GQA, block-local windowing, zero-NaN guard) plus `GPUStartTime`/`GPUEndTime` microbenchmarking (`--bench-kernels`).

- **Kernel microbenchmarks (`zfold --device metal --bench-kernels`, median GPU µs)**:
  - **BF16 GEMM (`bfloat×bfloat → float`)**: `[256×2560]×[6912×2560]^T`: `1110.8 → 110.9 µs` (**`81.7 TFLOP/s`**); `[512×2560]×[2560×2560]^T`: `386.1 → 93.0 µs` (**`72.2 TFLOP/s`**); `[256×2560]×[2560×2560]^T`: `227.1 → 65.6 µs` (`51.1 TFLOP/s`). Pairformer tall-skinny tiles (`conv + matmul2d`): `[56644×128]×[512×128]^T`: `345.6 → 132.2 µs` (`64×64`, **`2.61×`**); `[147456×128]×[256×128]^T`: `484.6 → 285.8 µs` (`64×64`, **`1.70×`**); `[147456×128]×[128×128]^T`: `251.1 → 190.7 µs` (`64×64`, **`1.32×`**).
  - **Zero-SMEM Register-Only `TriAttn v3` (`execution_simdgroup`, `bfloat`, `H=4, D=32`)**: `T=128`: `265.0 (msl) → 104.4 (v3 qkvg) →` **`31.3 µs`** (`16×64`, **`8.47×` vs MSL / `3.33×` vs qkvg**); `T=238`: `1630.5 → 633.6 →` **`121.7 µs`** (`16×64`, **`13.40×` vs MSL / `5.20×` vs qkvg**; `32×32` is `150.0 µs`, so `32×32` is gated at `T >= 320`); `T=384`: `5893.3 → 2330.5 →` **`441.0 µs`** (`32×32`, **`13.36×` vs MSL / `5.28×` vs qkvg**).
  - **Fused Register `SwiGLU GEMM` (`mpp_gemm_swiglu_bf16`)**: `M=56644 K=128 H=512`: `357.8 →` **`153.5 µs` (`2.33×`)**; `M=147456 K=128 H=512`: `998.1 →` **`387.4 µs` (`2.58×`)**.
  - **Batched TriMul (`C=128`) & Fused v4**: `T=128`: `151.1 → 41.0 µs` (`mpp_bf16`), full v4 (`tri_gate + batched_y16 + bf16_ln + dual_add_ln`) **`89.7 µs`**; `T=238`: full v4 **`297.5 µs`**; `T=384`: full v4 **`788.4 µs`**.
  - **MPP BF16 `sdpa_pair_bias_gated` (`H=16, D=32`)**: `T=128`: `39.3 → 29.2 µs` (**`1.34×`**); `T=238`: `66.4 → 46.4 µs` (**`1.43×`**); `T=384`: `104.7 → 70.0 µs` (**`1.50×`**).
  - **SDPA FlashAttention-2**: `L=256 H=40 D=64`: `1237.7 → 64.3 µs` (`msl_fa2`, `19.2×`) / **`58.2 µs`** (`mpp_bf16_fa2`, **`21.3×`**); `L=512 H=16 D=64`: `2285.5 → 99.6 / 95.2 µs` (**`24.0×`**); `L=256 H=20 D=128`: `1326.7 → 92.1 µs` (`msl_fa2`, **`14.4×`**); `L=512 H=20 D=128`: `4604.3 → 315.2 / 217.7 µs` (**`21.1×`**).
- **Real-model A/B & parity (Apple M5 Ultra, `ReleaseFast`, GPU idle verified via `IOAccelerator`)**:
  - **E1-600M** (`126 res`, bf16): `76 → 41 ms` (**`1.85×`**).
  - **ESMC-6B** (`126 res` / `252 res`, bf16): `294 → 178 ms` (**`1.65×`**) / `626 → 243 ms` infer+save (**`2.58×`**; `L=504` vs `--no-mpp`: `591 → 336 ms`, **`1.76×`**). Embedding parity: `pooled` `cos=0.999999` (`rel_L2=1.0–1.2e-3`), `single` `cos=0.999993` (`rel_L2=3.7e-3`).
  - **SimpleFold2-155M** (`126 res`, 20 steps, bf16): sample `211 → 90 ms` (**`2.34×`**).
  - **Boltz-2 (`r=3`, BF16 MPP v5 vs v4, `--no-mpp`, & `colabfold-metal` `6891dfd` INT8)**:
    - `1UBQ` (`L=76`, 200 steps): Trunk `395 (--no-mpp) → 162 (v4) →` **`157 ms (v5)`** (**`2.52×`** vs `--no-mpp`), DiffCond `8 ms`, Diffusion `4079 (--no-mpp) → 2005 (v4) →` **`1233 ms (v5)`** (**`1.16×` faster** than `cf-af3`'s `1427.4 ms`, **`3.31×`** vs `--no-mpp`), Conf `19 → 12 →` **`9 ms`**, compute total **`1407 ms`** (**`1.12×` faster** than `cf-af3`'s `1579.5 ms`), wall total `1.64 s` (load `233 ms`), `pLDDT=90.36, pTM=0.8937, gPDE=0.367`, Cα Kabsch **`0.0326 Å`** vs `--no-mpp` (`0.0177 Å` vs v4). `cf-af3` (INT8, FP16 activations): Trunk `135.1 ms`, Diffusion `1427.4 ms`, Conf `8.9 ms`, compute total `1579.5 ms` (`pLDDT=50.09, pTM=0.3537`).
    - `GFP` (`L=238`, 50 steps): Trunk `2489 (v1) → 1667 (v2) → 1329 (v3) → 607 (v4) →` **`591 ms (v5)`** (**`4.21×`** vs v1, faster than `cf-af3`'s `594.5 ms`), DiffCond `39 ms`, Diffusion `629 (v4) →` **`416 ms (v5)`** (**`1.25×` faster** than `cf-af3`'s `520.2 ms`), Conf `141 → 111 → 97 → 72 (v4) →` **`50 ms (v5)`**, compute total **`1096 ms`** (**`1.07×` faster** than `cf-af3`'s `1172.8 ms`), wall total `1.34 s` (load `238 ms`), `pLDDT=75.09, pTM=0.8650, gPDE=0.844`, Cα Kabsch **`0.1766 Å`** vs v2. `cf-af3`: Trunk `594.5 ms`, Diffusion `520.2 ms`, Conf `31.1 ms`, compute total `1172.8 ms` (`pLDDT=39.38, pTM=0.1431`).
    - `L=384` (50 steps): Trunk `8743 (--no-mpp) → 7368 (v1) → 4909 (v2) → 3632 (v3) → 1485 (v4) →` **`1459 ms (v5)`** (**`5.99×`** vs `--no-mpp`, `1.016×` vs `cf-af3`'s `1436.6 ms`), DiffCond `85 ms`, Diffusion `1466 (--no-mpp) → 748 (v4) →` **`468 ms (v5)`** (**`1.16×` faster** than `cf-af3`'s `543.4 ms`), Conf `401 → 186 (v4) →` **`127 ms (v5)`**, compute total **`2139 ms`** (`1.010×` vs `cf-af3`'s `2118.7 ms`), wall total `2.38 s` (load `234 ms`), `pLDDT=63.12, pTM=0.3023`. `cf-af3`: Trunk `1436.6 ms`, Diffusion `543.4 ms`, Conf `83.0 ms`, compute total `2118.7 ms` (`pLDDT=41.04, pTM=0.1814`).
  - **Boltz-2 v5 additions**: FP16 (`half`) Pairformer residual stream (`halfz` dual-add and accum-ln kernels + `layer_norm_f16_to_bf16`) around all 64 Trunk blocks and 8 Confidence blocks, GPU Confidence pair softmax reduction (`boltz2_conf_pair_reduce`, `< 1e-5` vs CPU FP64), zero-SMEM register-only Diffusion SDPA `mpp_sdpa_pbg_v3_bf16_d48` (`QS=16, KT=64, D=48`, staging `q + q_bias` in 1.5 KB/simdgroup threadgroup memory to work around an Apple Metal 4 `matmul2d` `D=48` `get_left_input_cooperative_tensor` + `Q.load` corruption bug where `max_diff` dropped from `4.249–4.796` to `0.0003–0.051`), small-M BF16 GEMMs (`32×64`, `32×128`), fused Diffusion epilogues (`mul_inplace`, `gated_add`, `metal_adaln_apply_bf16`, `metal_adaln_presig_bf16`, `metal_bias_sigmoid_split`), batched 48-gate token projection (`tok_all_gates`), and precomputed atom-layer conditioning (`atom_{enc,dec}_cond`).
  - **Universal zero-copy packed GPU weight cache (`WeightCache`, `mmap` + Metal `newBufferWithBytesNoCopy:`) across all 13 models & sharded checkpoints**:
    - Persists packed/quantized GPU weights (including `loadF32`, `loadWeight`, `createLinearFromF32`, `concatBf16Weights`, `packSwigluBf16Weights`, `packSwigluBoltzBf16Weights`, and `packTriGateBf16Weights`) to `<src_path>.zfold_wcache_v1_{bf16,f32,q8,q4}[_mpp].bin` via atomic `.tmp` rename (for sharded directories like `ESMC-6B` and `SimpleFold2-3B`, hashes every sorted shard's size and `mtime` into a single combined fingerprint and shares the cache across models using the same checkpoint). Includes 64 KB zeroed tail padding aligned to VM page size (`16 KB`), `maxBufferLength` guard before finalizing, FNV-1a tag validation, and auto-invalidation on source size/`mtime` mismatch (`ZFOLD_NO_WEIGHT_CACHE=1` disables it). Skipping redundant v3 `fc12_bf16` / `pg_in_bf16` buffers when v4 packed weights succeed trims the Boltz-2 BF16 MPP cache from `1.7G` to **`1.5G` (`1.65 GB`)**.
    - Warm-cache **Boltz-2** `Load` drops from **`229–238 ms` → `17 ms`** (`~13.5×` faster). `AGXAccelerator` lazily wires the `mmap`ped pages on the first command buffer (`+78–96 ms` shifted into `Trunk`), yielding a net **`-131 to -150 ms` wall-clock gain** and beating `colabfold-metal` (`cf-af3` `6891dfd`, INT8) on **total `Load + Compute` wall-clock across all three lengths** (verified bit-exact **`0.000000e+00 Å`** raw RMSD and **`0.000000e+00`** mean/max `|ΔpLDDT|` vs uncached on `1UBQ` and `FP32 L=64`):
      - `1UBQ` (`L=76, r=3, 200 steps`): Load `17 ms`, Trunk `238 ms`, DiffCond `8 ms`, Diff `1218 ms`, Conf `9 ms`, **`Load+Compute 1490 ms`** (`time real 1.53 s`; vs uncached `1640 ms` and `cf-af3` `138 + 1576 = 1714 ms`, **`1.15×` faster**). Cold build: Load `329 ms` (`1741 ms`).
      - `GFP` (`L=238, r=3, 50 steps`): Load `17 ms`, Trunk `687 ms`, DiffCond `38 ms`, Diff `410 ms`, Conf `50 ms`, **`Load+Compute 1202 ms`** (`time real 1.25 s`; vs uncached `1334 ms` and `cf-af3` `137 + 1171 = 1308 ms`, **`1.09×` faster**).
      - `L=384` (`r=3, 50 steps`): Load `17 ms`, Trunk `1551 ms`, DiffCond `85 ms`, Diff `462 ms`, Conf `127 ms`, **`Load+Compute 2242 ms`** (`time real 2.30 s`; vs uncached `2373 ms` and `cf-af3` `147 + 2124 = 2271 ms`, **`1.013×` faster**).
      - `FP32 L=64` (`r=1, 5 steps`): Cold build Load `354 ms` (`583 ms`, `real 0.65 s`) → Warm hit Load `17 ms`, Trunk `239 ms`, Diff `67 ms`, Conf `11 ms`, **`339 ms`** (`real 0.37 s`).
    - **Cross-model warm-cache speedups (Apple M5 Ultra, `ReleaseFast`, warm-OS-cache `ZFOLD_NO_WEIGHT_CACHE=1` baseline vs warm hit; 18/18 cold & warm `.cif` comparisons exact `0.000000e+00 Å` / `0.000000e+00` `|ΔB|`)**:
      - `ESMFold2 + ESMC-6B --q8` (`1UBQ`): load `2414 →` **`75 ms`**, wall `2.95 →` **`0.95 s`** (**`3.11×`**; cold SSD `7.91 s` → `0.95 s`), cache `6.7G + 196M`.
      - `Chai-1 + ESM2-3B --q8` (`1UBQ, 20s`): load+encode `3303 →` **`434 ms`**, wall `3.98 →` **`1.07 s`** (**`3.72×`**), cache `3.0G + 340M`.
      - `SimpleFold2-155M --q8` (`1UBQ, 20s`): load `471+1537+274 →` **`11+66+5 ms`**, wall `2.67 →` **`0.96 s`** (**`2.78×`**; reuses shared `ESMC-6B Q8` cache), cache `686M + 256M`.
      - `Boltz-2 + Affinity --bf16` (`1L2Y+Asp, r=1, 10s`): load `234 →` **`23 ms`** (aff `14 → 11 ms`), wall `0.51 →` **`0.36 s`** (**`1.42×`**), cache `1.5G + 28M`.
      - `BioEmu2 --bf16` (`1L2Y, 10s`): load `174 →` **`17 ms`**, wall `0.48 →` **`0.36 s`** (**`1.33×`**), cache `1.1G`.
      - `Protenix-2 --bf16` (`1UBQ, 20s`): load `192 →` **`30 ms`**, wall `0.79 →` **`0.67 s`** (**`1.18×`**), cache `889M`.
      - `AlphaFold 3 --bf16` (`1UBQ, 20s`): load `100 →` **`11 ms`**, wall `0.57 →` **`0.51 s`** (**`1.12×`**), cache `703M`.
      - `AlphaFold 2 --bf16` (`1UBQ`): load `49 →` **`11 ms`**, wall `0.38 →` **`0.34 s`** (**`1.12×`**), cache `179M`.
      - `OpenFold --bf16` (`1UBQ`): load `47 →` **`10 ms`**, wall `0.37 →` **`0.33 s`** (**`1.12×`**), cache `178M`.
  - **Boltz-2 FP32 exact** (`64 res`, `r=1, steps=5`): `Trunk 148 → 133 ms`, `Diffusion 83 → 73 ms`, **`0.000000e+00 Å`** raw RMSD (`1.45e-13 Å` Kabsch) and `0.000000e+00` mean `|ΔpLDDT|` vs `--no-mpp`.
- **Caveats**: Metal 4 MPP requires macOS/Apple Silicon supporting `MTLLanguageVersion4_0` (older systems fall back silently to MSL 3.1 + tiled `sdpa_flash`). `MetalScratch` keeps retired grown buffers alive until `Engine.deinit()` for `commandBufferWithUnretainedReferences` safety. Metal 4 v5 + `WeightCache` beats `colabfold-metal` (`cf-af3`) on Diffusion across all three lengths (`1.16×–1.25×` faster) and on total `Load + Compute` wall-clock for `1UBQ` (`1.15×`), `GFP` (`1.09×`), and `L=384` (`1.013×`) using **BF16 weights** (vs `cf-af3`'s INT8 weights), while keeping `pLDDT=90.36/75.09/63.12`. Trade-offs for `WeightCache`: first-run cache generation adds one-time write/quantization cost (e.g., `~100 ms` on BF16 Boltz-2), large models consume substantial extra disk (`6.7G` for `ESMC-6B Q8`, `3.0G` for `ESM2-3B Q8`, `1.5G` for `Boltz-2 BF16`), caches exceeding `maxBufferLength` are skipped cleanly, and `AGXAccelerator` shifts lazy `mmap` GPU page-table wiring from `Load` into `Trunk`/first infer (use `ZFOLD_NO_WEIGHT_CACHE=1` to bypass). Confidence remains slightly slower at `L=238/384` (`50 vs 31 ms`, `127 vs 83 ms`). On the synthetic zero-MSA `L=384` concatenation (`GFP+UBQ+UBQ70`), `v5` lands in the same low-confidence basin as `--no-mpp` (`pLDDT=63.12, pTM=0.3023` vs `63.93 / 0.3191`). Note also that `cf-af3`'s `core/gemm_tensor.metal` uses the same `get_left_input_cooperative_tensor` + `Q.load(mQ)` pattern on `half`, which is a plausible contributor to its lower single-sequence `pLDDT`/`pTM` (`50.09/39.38/41.04`), though we did not patch `cf-af3` to verify that directly.

### 5. Fused INT8 (`--q8`) & INT4 (`--q4`) Quantized Inference (`6MRR` / `1STP`, Apple M5 Ultra)

Fused on-the-fly dequantizing `simdgroup_bfloat8x8` Metal GEMM kernels work across all 7 model families (both on-the-fly from standard checkpoints via `--q8` / `--q4` and zero-conversion from pre-quantized `.safetensors` created by `scripts/quantize_safetensors.py`):

| Model & Target | BF16 VRAM | **Q8 VRAM** | **Q8 vs BF16 Cα RMSD** | **Q4 VRAM** | **Q4 vs BF16 Cα RMSD** | Notes |
|---|---:|---:|---:|---:|---:|---|
| **ESMFold2 + ESMC-6B** (`6MRR`) | 12,441 MiB | **7,000 MiB** | **`0.054 Å`** (`pLDDT 81.16`) | **3,891 MiB** | **`0.635 Å`** (`pLDDT 79.56`) | **3.2× less VRAM**, trunk `472 -> 366 ms`, wall `2.00 s` |
| **Chai-1 + ESM2-3B** (`6MRR`, 50 steps) | 6,000 MiB | **3,376 MiB** | **`0.052 Å`** (`pLDDT 72.43`) | **1,877 MiB** | `2.200 Å` (`pLDDT 68.87`) | **3.2× less VRAM**, wall `3.69 -> 2.19 s` |
| **Boltz-2** (`6MRR`, 50 steps) | 965 MiB | **543 MiB** | **`0.066 Å`** (`pLDDT 95.05`) | **302 MiB** | **`0.226 Å`** (`pLDDT 94.77`) | Pre-quantized disk: `2.03 GB -> 742 MB (Q8) / 518 MB (Q4)` |
| **Boltz-2 + Strep/Biotin + `--affinity`** | 993 MiB | **571 MiB** | **`0.034 Å`** (`lig_ipTM 0.973`) | **331 MiB** | `2.359 Å` (`lig_ipTM 0.962`) | Q8 affinity `0.132 / P=0.862` vs BF16 `0.140 / P=0.854` |
| **AlphaFold 2** (`6MRR`) | 176 MiB | **100 MiB** | **`0.015 Å`** (`pLDDT 85.05`) | 56 MiB | `3.335 Å` | Q8 is lossless (`0.41 s` total); use Q8 for AF2 |
| **OpenFold** (`1UBQ`, zero MSA) | 176 MiB | **100 MiB** | **`pLDDT 74.02`** (`1.98 Å` core vs Boltz-2) | — | — | `380 ms` fold in 99.9 MiB VRAM |
| **AlphaFold 3** (`1UBQ`, 200 steps) | 702 MiB | **396 MiB** | **`0.625 Å`** (`pLDDT 87.34`, `3.80 s`) | **222 MiB** | **`0.702 Å`** (`pLDDT 86.59`, `3.70 s`) | Core(1–70) vs Boltz-2: BF16 `0.321 Å` (`r=9: 0.282 Å`), Q4 `0.702 Å` in 222 MiB! |
| **SimpleFold2-155M + E1/ESMC-6B** (`GCN4`, 50 steps) | 13,674 MiB | **7,747 MiB** | **`pLDDT 88.9`** (`C2 fit 0.34 Å`) | — | — | **1.8× less VRAM**, `365 ms` sampling |

### 6. PATCHR++ Inpainting (`--inpaint`), RGI Restraints (`--restraints`), and Direct Crystal Affinity (`--input-structure`)

All three engines run in pure Zig with zero Python/PyTorch/OpenMM runtime dependencies and compose freely across all 6 generative models (**SimpleFold2 `155m/410m/850m/3b`**, `boltz2`, `chai1`, `protenix2`, `esmfold2`, `bioemu2`) and quantization modes (`--bf16`, `--q8`, `--q4`):

- **PATCHR++ (`src/inpaint.zig`, `--inpaint partial.cif|pdb`)**: Generalized Template-Constrained Diffusion (TCD) with Gotoh affine-gap template mapping (`src/structure_io.zig`), direct clean-template-to-denoised Kabsch frame synchronization (eliminating high-sigma center-of-mass drift across all 6 diffusion/flow architectures), Stage-2 Local Refinement Diffusion (LRD, ±3 boundary residues from `σ = 1.5 Å`), and a pure-Zig local junction peptide geometry CG relaxer (`< 5 ms`, zero OpenMM).
- **RGI (`src/rgi.zig`, `--restraints config.json`)**: `cddlab/rgi_toolkit`-compatible Restraint-Guided Inference with atom-selection DSL (`chain`, `resid`, `name`, `resname`, `backbone`, `protein`, `ligand`, `and`/`or`/`not`), analytical-gradient Distance / Angle / Blondel-Karplus Dihedral / Kabsch Reference-RMSD / `zchem` Ligand-Conformer restraints, `[stop_sigma, start_sigma]` gating, and sparse active-atom PR+ Nonlinear CG (`+2–4 ms` total across 100 steps).
- **Direct Complex Affinity (`--input-structure complex.cif|pdb --affinity`)**: Scores existing crystal or docked protein-ligand complexes directly with Boltz-2 `AffinityModule` without running diffusion, auto-extracting polymer chains when `--sequence` is omitted.

**PATCHR++ 8-Residue Missing-Loop Inpainting Benchmark (Ubiquitin `res 33–40` deleted, Apple M5 Ultra):**

| Model & Precision | Core Template Drift | Rebuilt Loop Cα RMSD (`33–40`) | Junction C–N Err (pre → post) | Max Chain C–N Err | Quality |
|---|---:|---:|---:|---:|---|
| **Boltz-2** (BF16, 100 steps) | **`0.0000 Å`** | **`0.125 Å`** | `0.055 → 0.000 Å` | `0.027 Å` | `pLDDT 91.22, pTM 0.891` |
| **Chai-1** (INT8 `--q8`, 100 steps) | **`0.0000 Å`** | **`0.225 Å`** | `0.006 → 0.000 Å` | `0.027 Å` | `pLDDT 90.84, pTM 0.913` |
| **BioEmu2** (`structure`, INT8 `--q8`) | **`0.0000 Å`** | **`0.278 Å`** | `0.012 → 0.000 Å` | `0.027 Å` | `3.49 s` total |
| **Protenix-2** (BF16, 100 steps) | **`0.0000 Å`** | **`0.305 Å`** | `0.005 → 0.000 Å` | `0.027 Å` | `3.00 s` total |
| **SimpleFold2-155M** (BF16, 100 steps, `res 30–39` 10-aa) | **`0.0000 Å`** | **`0.382 Å`** | `0.023 → 0.000 Å` | `0.034 Å` | `902 ms` sample, full RMSD `0.158 Å` |
| **ESMFold2** (INT8 `--q8`) | **`0.0000 Å`** | **`0.502 Å`** | `0.024 → 0.000 Å` | `0.285 Å` | `pLDDT 81.09, 2.40 s` |
| **Composed Strep+Biotin** (`--inpaint` + `--restraints` + `--affinity`) | **`0.0000 Å`** | **`0.125 Å`** (`res 45–50`) | `0.028 → 0.000 Å` | `0.027 Å` | `lig_ipTM 0.970, ΔG -7.93 kcal/mol` |

**RGI Distance Steering (`CA(8)–CA(48)`: `15.864 Å → 24.000 Å` target) & Direct Crystal Affinity:**
- **RGI**: Boltz-2 `23.999 Å` (`err 0.001 Å`, `pLDDT 91.20`), Protenix-2 `24.000 Å` (`err 0.000 Å`), Chai-1 Q8 `23.994 Å` (`err 0.006 Å`, `pLDDT 90.71`), ESMFold2 Q8 `23.992 Å` (`err 0.008 Å`, `pLDDT 81.66`).
- **Direct `--input-structure strep_biotin.cif --smiles <BIOTIN> --affinity`**: matches fold+affinity `pred_value = 0.1884`, `ΔG = -7.93 kcal/mol`, `P(binder) = 0.8332` identically to 4 decimals in **`1.26 s`** (zero diffusion).

### 7. ShellFold++ Symmetric Macromolecular Assemblies (`--symmetry`)

Pure-Zig implementation of Anthropic ShellFold-style symmetry-guided assembly (`src/shellfold.zig`) generalized to all 6 generative engines (**SimpleFold2 `155m/410m/850m/3b`**, `boltz2`, `esmfold2`, `protenix2`, `chai1`, `bioemu2`), INT8/INT4 quantization (`--q8`/`--q4`), RGI restraints (`--restraints`), and small-molecule ligands (`--smiles`/`--ccd`):

- **Exact symmetry groups & Caspar–Klug viral capsids**: Cyclic (`C<n>`), Dihedral (`D<n>`), Tetrahedral (`T`, 12), Octahedral (`O`, 24), Icosahedral (`I`, 60), Helical (`H`, configurable `--helix-twist`, `--helix-rise`, `--helix-order`, `--helix-dyad`, `--helix-steps`), **Caspar–Klug quasi-symmetry (`--symmetry I --lattice T --hand laevo|dextro`, `60 × T` capsid copies for `T = h² + hk + k²` e.g. `T=3` 180-mer, `T=4` 240-mer, `T=7` 420-mer)**, and **automatic point-group detection (`--symmetry auto`)** screening `C2..C6, D2..D4, T, O, I`.
- **Closed-form 2-axis + multi-start SE(3) Gauss-Newton solver**: fits observed oligomer interfaces onto the canonical symmetry frame (or north-pole Caspar–Klug hexagonal net `patch(T)`), followed by permutation-invariant `SymmetryGlue` guided diffusion refinement, full-assembly interface connectivity & clash evaluation, and 60–420+ chain mmCIF expansion (`A..Z, AA..ZZ`).

| Assembly Target | Symmetry & Size | Model & Precision | Fit RMSD | Clashes | Connected (`weakest`) | Shell Radius | Confidence | Wall Time |
|---|---|---|---:|---:|---:|---:|---|---:|
| **Lumazine Synthase** (`1HQK`) | **`I` (60-mer, 9,240 aa, 70,560 atoms)** | ESMFold2 `--q8` (`7.0 GiB`) | **`0.21 Å`** | **`0.0%`** | Yes (`27`) | **`68.0 ± 9.7 Å`** | **`pLDDT 92.53, pTM 0.926, ipTM 0.910`** | **`33.91 s`** |
| **MS2 Coat Protein** (`2MS2`) | **`I` Caspar–Klug `T=3` (180-mer, 23,220 aa, 173,520 atoms)** | ESMFold2 `--q8` (`7.0 GiB`) | `8.65 Å` | **`0.0%`** | — | **`141.5 ± 7.5 Å`** | `pLDDT 79.13` | **`18.30 s`** |
| **HBV Core Protein** (`1QGT`) | **`I` Caspar–Klug `T=4` (240-mer, 35,760 aa, 284,160 atoms)** | ESMFold2 `--q8` (`7.0 GiB`) | `8.02 Å` | `23.5%` | — | **`123.7 ± 11.8 Å`** | `pLDDT 82.58` | **`22.43 s`** |
| **Human H-Ferritin** (`2FHA`) | **`O` (24-mer, 4,248 aa, 34,824 atoms)** | ESMFold2 `--q8` (`7.0 GiB`) | `8.42 Å` | `2.8%` | Yes (`138`) | **`56.3 ± 6.4 Å`** | `pLDDT 72.16` | **`27.74 s`** |
| **E. coli Dps** (`1DPS`) | **`T` (12-mer, 2,004 aa, 15,768 atoms)** | ESMFold2 `--q8` (`7.0 GiB`) | **`2.83 Å`** | `2.4%` | Yes (`201`) | **`34.4 ± 6.8 Å`** | `pLDDT 77.46, pTM 0.523` | **`27.19 s`** |
| **Streptavidin** (`--symmetry auto`) | **Auto → `D2` (4-mer, 512 aa, 3,788 atoms)** | ESMFold2 `--q8` (`7.0 GiB`) | **`0.31 Å`** | **`0.0%`** | Yes (`57`) | **`21.4 ± 6.2 Å`** | **`pLDDT 89.28, pTM 0.936, ipTM 0.930`** | **`11.97 s`** |
| **Streptavidin + 4× Biotin** | **`D2` + Ligand (4-mer, 508 aa, 3,820 atoms)** | Boltz-2 `--bf16` (`965 MiB`) | **`0.16 Å`** | **`0.0%`** | Yes (`97`) | **`20.9 ± 5.9 Å`** | `pLDDT 76.01, pTM 0.639, ipTM 0.587` | **`36.57 s`** |
| **GCN4 Leucine Zipper** | **`C2` (2-mer, 66 aa, 558 atoms)** | SimpleFold2-155M `--q8` (`7.75 GiB`) | **`0.34 Å`** | **`0.0%`** | Yes (`137`) | **`5.4 ± 1.9 Å`** | Round-1 SymmetryGlue | **`2.64 s`** |

### 8. Universal Fixed-Target Batch Screening (`--screen` & Boltz-GenFree `--genfree`)

Screen a fixed receptor target (`--sequence`/`--fasta` + optional `--msa`, `--dna`/`--rna`, or fixed cofactors) against an arbitrary candidate library (`.csv`, `.tsv`, `.smi`, or `.fa`/`.fasta`) with **one-time model weight loading** (`src/screen.zig`), writing ranked `scores.csv`, `screen_summary.json`, and optional per-hit `.cif` structures:

- **Boltz-GenFree (`--screen ligands.csv --genfree`)**: Exact structure-generation-free (`zero_distogram_features`) ligand affinity screening inspired by [`N283T/boltz-genfree`](https://github.com/N283T/boltz-genfree). Skips diffusion completely (`recycles = 0` default or `--recycles 3` for higher accuracy; optional `--crop-ref complex.cif` reference pocket cropping for long receptors `> 200` aa).
- **Full-Structure Screening (`--screen library.{csv,tsv,fa} --model <155m|410m|850m|3b|boltz2|esmfold2|chai1|protenix2|bioemu2>`)**: Supports small-molecule ligands (`smiles`/`ccd`, with optional `--affinity`), **PPI / peptide partner libraries** (FASTA or CSV/TSV), **DNA/RNA libraries**, or **mixed-modality TSV/CSV** (`id,kind,value`) in a single run without reloading weights or PLMs (`E1-600M` / `ESMC-6B` / `ESM2-3B`).

| Screening Benchmark (Apple M5 Ultra) | Mode & Model | Weight Load (1×) | Throughput / Candidate | Top Ranked Result |
|---|---|---:|---:|---|
| **Streptavidin × 8 Ligands** (`--genfree`, `recycles=0`) | Boltz-GenFree `--bf16` (zero diffusion) | `1.68 s` (`993 MiB`) | **`0.32 s / ligand` (~3.1 lig/s)** | `#1 desthiobiotin`, `#2 iminobiotin` (`4.29 s` total) |
| **Streptavidin × 8 Ligands** (`--genfree --recycles 3`) | Boltz-GenFree `--bf16` (zero diffusion) | `1.71 s` (`993 MiB`) | **`1.04 s / ligand`** | **`#1 biotin`** (`val=0.462, P=0.878, ΔG=-7.55 kcal/mol`, `10.05 s` total) |
| **MDM2 × 4 Peptides** (FASTA PPI screen) | ESMFold2 `--q8` (`ESMC-6B` 1× load) | `7.24 s` (`7.0 GiB`) | **`0.73 s / complex`** | **`#1 PMI_superbinder`** (`ipTM 0.940, pLDDT 92.0`) vs `polyG` (`ipTM 0.126`) |
| **GCN4 × 3 Peptides** (FASTA PPI screen) | SimpleFold2-155M `--q8 --confidence` (`E1+ESMC+SF2+Conf` 1× load) | `2.69 s` | **`0.63 s / complex`** | `ipTM 0.698, ipSAE 0.376, pDockQ2 0.831, LIS 0.696` (`4.64 s` total) |
| **Streptavidin × Mixed (`smiles`+`protein`+`dna`)** | Boltz-2 `--bf16 --steps 50 --affinity` | `1.68 s` (`993 MiB`) | **`2.36 s / complex`** | **`#1 biotin`** (`ipTM 0.974, ΔG=-7.71`), **`#2 Strep-tag II`** (`ipTM 0.892, pLDDT 90.3`) |

### 9. Built-In Interface & Pose Quality Metrics: ipSAE (`src/ipsae.zig`) & PoseBusters (`src/posebusters.zig`)

- **ipSAE + pDockQ / pDockQ2 / LIS (`src/ipsae.zig`)**: Pure-Zig implementation of [DunbrackLab/IPSAE v4](https://github.com/DunbrackLab/IPSAE) computed automatically from the PAE matrix + Cβ coordinates + pLDDT across **all 7 PAE-capable models** (`af2-multimer`, `af3`, `simplefold2 --confidence`, `boltz2`, `esmfold2`, `protenix2`, `chai1`) and `--screen` (`MDM2 + PMI`: `ipSAE = 0.9006, pDockQ2 = 0.7017, LIS = 0.7872` vs `polyG`: `0.0000`; `AF2-Multimer Q8 GCN4`: `ipSAE = 0.4308, pDockQ2 = 0.7681, LIS = 0.7694` in `0.62 s`; `SimpleFold2-155M Q8 GCN4`: `ipSAE = 0.3282, pDockQ2 = 0.7953, LIS = 0.6731`).
- **PoseBusters (`src/posebusters.zig`)**: Zero-RDKit, `zchem`-powered 10-check physical/chemical pose validator (connectivity, covalent bond lengths ±20%, 1,3-bond angles ±20%, internal vdW clash, 5/6-membered aromatic ring flatness ≤ 0.10 Å, sp² C=C double-bond flatness ≤ 0.10 Å, tetrahedral chirality preservation, ligand–protein distance ≤ 5.0 Å, protein steric clash `d/(r_i+r_j) ≥ 0.75`, and 3D voxel `ShapeTversky(α=1,β=0,vdw=0.8) ≤ 0.05` volume overlap). Auto-runs on every predicted protein–ligand complex (`Boltz-2 Strep+Biotin`: **`PB-valid=true (10/10)`**, `min_prot_d = 2.57 Å`, `vol_ov = 0.00%`, `< 1 ms`).

### 10. Unified YAML & Official AF3 JSON Input (`--input`), Real Templates (`--template`), Cyclic/Covalent Bonds, & Multi-Model Consensus (`src/input_spec.zig`, `src/ensemble.zig`)

- **Unified Pure-Zig Input Parser (`-i` / `--input job.yaml|af3_job.json`)**: Automatically parses **unified zfold YAML**, **Boltz-2 YAML** (`sequences`, `constraints: [bond, contact, pocket]`, `templates`, `properties: [affinity]`), and **official AlphaFold 3 JSON** (`dialect: "alphafold3"`, directly consuming `zafdb` output with inline `unpairedMsa`/`pairedMsa`, inline `mmcif` templates + `queryIndices`/`templateIndices`, and `bondedAtomPairs`) — executable on any of the 9 models via `--model` override.
- **Real AF3 `TemplateEmbedding` (`--template` / YAML `templates:` / AF3 JSON `templates`)**: Computes exact AF3 squared Cβ distograms (`39` bins), `pseudo_beta_mask`, `aatype_i/j`, `Rot3Array.from_two_vectors(C-CA, N-CA)` backbone unit vectors, and 2-block `c_t=64` Pairformer across arbitrary multi-template sets (`Streptavidin + Biotin` zero-MSA AF3: `pLDDT 37.30 -> 96.40`, `pTM 0.278 -> 0.939`, `ipTM 0.284 -> 0.965`, `PB-valid 10/10`, `dG -7.94 kcal/mol` in `3.21 s` total, `+2 ms` trunk overhead).
- **Cyclic Peptides (`--cyclic` / `cyclic: true`) & Covalent Bonds (`bondedAtomPairs` / `constraints.bond`)**: Injects covalent token-bond features into AF3/Boltz-2 trunks and activates analytical RGI bond/contact/pocket restraints across all generative models (`cyclo-(CWKDGVPLNYCR)` + Cys1–Cys11 disulfide: head-to-tail `C(12)–N(1) = 1.330 Å`, disulfide `SG(1)–SG(11) = 2.050 Å` on both AF3 & Boltz-2, `1.01 Å` inter-model Cα RMSD).
- **Multi-Model Consensus Ensemble (`--model af3,boltz2,protenix2,esmfold2,openfold` or YAML `models:`)**: Sequentially executes all requested models on the same input spec, computes the full all-vs-all pairwise Kabsch Cα RMSD & Zhang–Skolnick TM-score matrix, ranks by composite self-confidence + structural consensus (`ensemble_ranking.csv`, `ensemble_summary.json`, `best.cif`), and isolates outliers (`MDM2+PMI` 4-model Q8 ensemble in **`11.20 s`**: `boltz2` vs `esmfold2` **`TM = 0.9805, 0.66 Å`**, `af3` **`TM = 0.885, 1.62 Å`**; `1UBQ` 5-model Q8 ensemble in **`17.02 s`**).

### 11. Embedding Extraction (`--embed-only` / `--save-emb`), Trunk Caching (`--load-emb`), Standalone PLMs (`esmc`/`esm2`/`e1`), & Native Pocket Conditioning (`--pocket`)

- **Pure-Zig `.safetensors` Embedding Export & Trunk Caching (`src/embeddings.zig`, `src/safetensors.zig`)**:
  - `--save-emb out.safetensors` & `--embed-only` (skipping Diffusion / Structure Module / Confidence) across all 9 folding models with configurable `--emb-dtype f32|bf16|f16` and `--no-pair-emb` (`AF3 1UBQ` BF16 `322 ms` trunk -> `1.57 MiB`; `Boltz-2 1UBQ` F16 `407 ms` trunk -> `3.00 MiB`; `OpenFold 1UBQ` Q8 `--no-pair-emb` -> `192 KiB` in `0.86 s`).
  - `--load-emb trunk.safetensors` on `af3`, `boltz2`, `protenix2`, `chai1`: skips the entire 48–64 block Pairformer trunk and runs Diffusion + Confidence in `< 1 s` (`AF3 1UBQ`: `pLDDT=90.08, pTM=0.8323` in `0.93 s`; `Boltz-2 1UBQ`: `pLDDT=91.41, pTM=0.8920` in `1.23 s`).

### 12. Cross-Platform Pure-Zig SIMD CPU Backend (`--device cpu`, `--threads N`) & Linux Support

Every model in `zfold` (all 9 folding architectures + 3 standalone PLMs + `--inpaint` / `--restraints` / `--symmetry` / `--affinity` / `--screen` / `--embed-only`) runs natively on CPU (`src/cpu_ops.zig`) with zero Metal calls and cross-compiles cleanly to **`x86_64-linux-gnu`** and **`aarch64-linux-gnu`** (`--device auto` picks Metal on Apple Silicon and CPU automatically on Linux). CPU mode now also supports portable zero-copy `mmap` weight caching (`*.zfold_wcache_v1_{mode}.bin`, no Metal required), channel-first 4×4 register-blocked `TriMul`, 2-pass vectorized SIMD attention (`fastExp8`/`sigmoid8`/`silu8`), SIMD Q4 nibble dequantization, and wider 8 MiB macOS AMX (`cblas_sgemm`) GEMM staging.

**CPU Optimization Before vs After (Apple M5 Ultra, `ReleaseFast`, 30 CPU threads; `opt_nc vs base` RMSD `3.4e-4 – 4.4e-4 Å`, `cached vs uncached` bit-exact `0.000000e+00 Å`)**:

| Model & Target (CPU) | Before `real` (Load / Trunk / Diff+Conf) | After Uncached `real` | **After + CPU Cache `real`** (Load / Trunk / Diff+Conf) | Speedup |
|---|---:|---:|---:|---:|
| **AlphaFold 3 Q4** (`1UBQ, r=1, 10s`) | `3.77 s` (`293 / 1497 / 1970 ms`) | `2.72 s` | **`2.46 s`** (`8 / 1094 / 1355 ms`) | **`1.53×`** |
| **Boltz-2 BF16** (`1UBQ, r=1, 10s`) | `4.41 s` (`197 / 1919 / 2129+118 ms`) | `3.12 s` | **`2.92 s`** (`20 / 1360 / 1424+90 ms`) | **`1.51×`** |
| **OpenFold BF16** (`1UBQ, r=1`) | `1.73 s` (`39 / 1682 ms`) | `1.65 s` | **`1.38 s`** (`11 / 1362 ms`) | **`1.25×`** |
| **Boltz-2 Q8** (`1L2Y, r=1, 20s`) | `3.11 s` (`338 / 810 / 1882+48 ms`) | `2.93 s` | **`2.62 s`** (`18 / 576 / 1976+37 ms`) | **`1.19×`** |

| Model & Target (Apple M5 Ultra, 30 CPU threads) | Precision | Metal Wall | **CPU Wall** | **CPU vs Metal Parity** |
|---|---|---:|---:|---|
| **OpenFold** (`1L2Y`, `r=1`) | FP32 / Q8 | `0.60 s` | **`0.97 s`** (`876 ms` fold) | FP32 raw Cα RMSD **`0.00022 Å`**, Q8 `dRMSD 0.0040 Å` (`pLDDT 81.26 vs 81.30`) |
| **E1-600M** (`1UBQ`, `L=76`, `--embed-only`) | Q8 | `0.20 s` | **`0.42 s`** (`274 ms` infer) | `single cos = 0.999989`, `pooled cos = 0.999997` |
| **SimpleFold2-155M** (`1L2Y`, 50 steps) | Q8 | `8.01 s` (cold) | **`4.04 s`** (`E1 113ms + ESMC-6B 627ms + SF2 1.55s`) | Exact flow parity |
| **SimpleFold2-155M** (`1UBQ`, `L=76`, 50 steps) | Q8 | `2.40 s` | **`6.67 s`** (`E1 274ms + ESMC-6B 1.83s + SF2 2.82s`) | **`dRMSD = 0.0119 Å`** |
| **Boltz-2** (`1L2Y`, `r=1`, 50 steps) | Q8 | `2.63 s` | **`5.90 s`** (`trunk 828ms + diff 4.73s + conf 46ms`) | **`dRMSD = 0.0201 Å`**, `pLDDT 89.61 vs 89.57`, `score 0.8026 vs 0.8022` |
| **AlphaFold 3** (`1L2Y`, `r=1`, 50 steps) | Q4 (`222 MiB`) | `1.46 s` | **`5.53 s`** (`trunk 648ms + diff 4.66s`) | **`dRMSD = 0.0302 Å`**, `pLDDT 93.45 vs 93.41` |
| **`zfixer --loop-engine zfold`** (`1UBQ` 8-aa gap, 100% CPU) | `155m` / `boltz2` Q8 | — | **`14.2 s`** (`155m`) / **`21.3 s`** (`boltz2`) | 76/76 residues rebuilt, `max Cα–Cα = 3.95 Å`, zero GPU required |
- **Standalone Metal PLMs (`--model esmc|esm2|e1`) & 1×-Load FASTA Batch (`--embed-batch seqs.fasta`)**:
  - Run `ESMC-6B`, `ESM2-3B`, or `E1-600M` directly on Apple Metal (`--bf16`/`--q8`/`--q4`) for per-residue `[L, D]` + mean-pooled `[D]` embeddings, or batch-extract FASTA libraries with 1× weight load (`ESM2-3B Q8`: **54–76 ms / seq**; `E1-600M`: **27–43 ms / seq**; `AF3 --no-pair-emb`: **103–156 ms / seq**).
- **Native Boltz-2 `ContactConditioning` & Universal `--pocket` / `--contact` Steering**:
  - `--pocket CHAIN:RES1,RES2-RES3[@BINDER][:MAX_DIST]` and `--contact C1:R1-C2:R2[:MAX_DIST]` (plus YAML `constraints:`) drive **exact native Boltz-2 trunk + confidence `ContactConditioning`** (`POCKET>BINDER`, `BINDER>POCKET`, `CONTACT`, `FourierEmbedding` + `Linear(132->128)`) on Boltz-2, and RGI analytical pocket steering across all other generative models (and Boltz-2 with `--pocket-force`). Verified on `Streptavidin + Aspirin` pure native Boltz-2: `--pocket A:35,37,67,79,88,98` places ligand at `2.08 Å` from core (`14.92 Å` from N-term), while `--pocket A:1-8` moves it to **`3.05 Å` from N-term** (`11.10 Å` from core, `PB-valid 10/10`, `lig_ipTM=0.889`, `2.51 s`).

## Build & Usage

Requires Zig `0.17.1` on Apple silicon macOS (`aarch64-macos`) with `../zchem` checked out alongside `zfold`.

```bash
zig build -Doptimize=ReleaseFast
zig build test --summary all

# System & model readiness check (GPU, Metal 4 MPP, checkpoints, and weight caches)
./zig-out/bin/zfold --doctor

# Zero-copy GPU weight cache management (instant, never deletes .safetensors)
./zig-out/bin/zfold --list-cache
./zig-out/bin/zfold --warm-cache --model boltz2,af3,openfold --bf16
./zig-out/bin/zfold --clear-cache --model openfold
./zig-out/bin/zfold --model boltz2 --bf16 --no-weight-cache --sequence ...
./zig-out/bin/zfold --model boltz2 --bf16 --rebuild-weight-cache --sequence ...
./zig-out/bin/zfold --model boltz2 --bf16 --weight-cache-dir /path/to/cache --sequence ...

# Transparent upstream weight setup & licenses (never bundles weights)
./zig-out/bin/zfold --setup-weights
./zig-out/bin/zfold --setup-weights --model af2,boltz2,af3

# Resident multi-model server (zero weight load & zero page-wiring across requests)
# 1) Newline-delimited JSON-over-stdio daemon
./zig-out/bin/zfold --serve --model boltz2 --bf16 --affinity
# 2) Pure-Zig HTTP/1.1 REST API (GET /health, /v1/models; POST /v1/{fold,embed,preload,unload,quit})
./zig-out/bin/zfold --serve-http 127.0.0.1:18765 --model openfold,esmfold2 --q8
curl -sS -X POST http://127.0.0.1:18765/v1/fold -H 'Content-Type: application/json' \
  -d '{"model":"esmfold2","sequence":"MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG","return_cif":true}'
```

#### Resident Server Steady-State Latency (`--serve` / `--serve-http`, Apple M5 Ultra, `ReleaseFast`)

Keeping models resident in unified GPU memory eliminates both weight loading and lazy `mmap` page-wiring after the first warm-up request (verified bit-exact `0.000000e+00 Å` raw RMSD and `0.000000e+00` `mean|ΔB|` vs CLI for `boltz2`):

| Mode & Model (Target) | Req #1 (incl. 1× GPU page-wire) | **Req #2+ (steady-state)** | Notes |
|---|---:|---:|---|
| **`--serve` Boltz-2 BF16** (`1UBQ, r=3, 50s`) | `656.7 ms` | **`467.4 ms`** | Preload `41 ms [cache hit]`; `1.84×` faster than warm-cache CLI |
| **`--serve` Boltz-2 BF16 + Affinity** (`1L2Y+Asp, r=1, 10s`) | — | **`149.0 ms`** | Preload `1 ms`; `dG=-7.790 kcal/mol`, `P=0.1883` |
| **`--serve-http` ESMFold2 + ESMC-6B Q8** (`1UBQ`) | `2331.2 ms` | **`383.0 ms`** | **6.2B params in 0.38 s/seq** (`2.48×` faster than warm CLI, `7.7×` vs warm-OS uncached) |
| **`--serve-http` ESMC-6B Q8 Embed** (`1UBQ, 2560-d`) | — | **`97.0 ms`** | Reuses resident `esmc` slot shared with `esmfold2` |
| **`--serve-http` OpenFold Q8** (`1UBQ, return_cif=true`) | `449.7 ms` | **`437.3 ms`** | Returns `40.3 KB` inline mmCIF JSON |

### Model Weights

- **Chai-1** (`~/.cache/zfold/chai1/{model,esm2_3b}.safetensors`, or `--chai1-dir`): exported from Chai-1 `models_v2/*.pt` + `traced_sdpa_esm2_t36_3B_UR50D_fp16.pt` via `scripts/export_chai1_safetensors.py`
- **Protenix-2** (`~/.cache/zfold/protenix2/model.safetensors`, or `--protenix2-dir`): exported from `protenix_base_default_v2.0.0.pt` via `scripts/export_protenix2_safetensors.py`
- **ESMFold2** (`~/.cache/zfold/esmfold2/model.safetensors`, or `--esmfold2-dir`): directly from [`biohub/ESMFold2-Experimental-Fast`](https://huggingface.co/biohub/ESMFold2-Experimental-Fast) + `biohub/ESMC-6B` (`~/.cache/simplefold2/esmc-6b`)
- **AlphaFold 2** (`~/.cache/zfold/af2/model_1_ptm.safetensors`, `model_1_multimer_v3.safetensors`, or `--af2-weights`): standard `.safetensors` directly from [`biofold-jl/alphafold2`](https://huggingface.co/biofold-jl/alphafold2) (DeepMind CC BY 4.0 weights)
- **Boltz-2** (`~/.cache/zfold/boltz2/model.safetensors` + optional `affinity.safetensors` [`33.4 MiB`]): exported from `boltz-community/boltz-2` `boltz2_conf.ckpt` (`scripts/export_boltz2_safetensors.py`) and `boltz2_aff.ckpt` (`scripts/export_boltz2_aff_safetensors.py`, affinity-only delta with zero weight duplication)
- **BioEmu2** (`~/.cache/zfold/bioemu2/model.safetensors`): exported from `microsoft/bioemu2` `checkpoints/bioemu2-preview/checkpoint.ckpt` via `scripts/export_bioemu2_safetensors.py`
- **SimpleFold2** (`~/.cache/simplefold2/` or `--cache-dir`): `e1-600m`, `esmc-6b`, `simplefold2_{155m,410m,850m,3b}`, `simplefold2_confidence`

### Examples

```bash
# Chai-1 (ESM2-3B + all-atom complex folding: proteins, DNA/RNA, SMILES/CCD, A3M MSA)
./zig-out/bin/zfold --model chai1 --bf16 --sequence NLYIQWLKDGGPSSGRPPPS -o 1l2y_chai1.cif
./zig-out/bin/zfold --model chai1 --bf16 --dna CGCGAATTCGCG:CGCGAATTCGCG -o dna_chai1.cif
./zig-out/bin/zfold --model chai1 --bf16 --sequence NLYIQWLKDGGPSSGRPPPS --smiles "CC(=O)Oc1ccccc1C(=O)O" -o aspirin_chai1.cif

# Protenix-2 all-atom complex folding (protein, DNA/RNA, SMILES/CCD, A3M MSA)
./zig-out/bin/zfold --model protenix2 --bf16 --sequence GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE -o 6mrr_px2.cif
./zig-out/bin/zfold --model protenix2 --bf16 --dna CGCGAATTCGCG:CGCGAATTCGCG -o dna_px2.cif

# ESMFold2 zero-MSA folding (BF16 ~12.4 GiB, Q8 ~7.0 GiB [0.05 A RMSD], Q4 ~3.9 GiB [0.64 A RMSD])
./zig-out/bin/zfold --model esmfold2 --q8 --sequence GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE -o 6mrr_ef2.cif
./zig-out/bin/zfold --model esmfold2 --q4 --sequence "CHAIN_A:CHAIN_B" -o complex_ef2.pdb

# Pre-quantize any safetensors checkpoint for 2.7x-3.9x smaller disk & faster cold loads (auto-detected)
uv run --with torch --with safetensors --with numpy python3 scripts/quantize_safetensors.py \
  ~/.cache/zfold/boltz2/model.safetensors ~/.cache/zfold/boltz2_q8/model.safetensors --bits 8
./zig-out/bin/zfold --model boltz2 --boltz2-dir ~/.cache/zfold/boltz2_q8 --sequence ... -o out.cif

# AlphaFold 2 (monomer or multimer, ~0.8 s for 68 aa on M5 Ultra)
./zig-out/bin/zfold --model af2 --bf16 --sequence GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE -o 6mrr_af2.cif
./zig-out/bin/zfold --model af2 --bf16 --fasta target.fa --msa target.a3m -o target_af2.pdb

# Boltz-2 / Chai-1 / Protenix-2 / ESMFold2 + Universal Binding Affinity (`--affinity`)
./zig-out/bin/zfold --model boltz2 --bf16 \
  --sequence AEAGITGTWYNQLGSTFIVTAGADGALTGTYESAVGNAESRYVLTGRYDSAPATDGSGTALGWTVAWKNNYRNAHSATTWSGQYVGGAEARINTQWLLTSGTTEANAWKSTLVGHDTFTKVKPSAAS \
  --smiles "OC(=O)CCCC[C@@H]1SC[C@@H]2NC(=O)N[C@H]12" --affinity -o strep_biotin.cif
./zig-out/bin/zfold --model chai1 --bf16 \
  --sequence AEAGITGTWYNQLGSTFIVTAGADGALTGTYESAVGNAESRYVLTGRYDSAPATDGSGTALGWTVAWKNNYRNAHSATTWSGQYVGGAEARINTQWLLTSGTTEANAWKSTLVGHDTFTKVKPSAAS \
  --smiles "OC(=O)CCCC[C@@H]1SC[C@@H]2NC(=O)N[C@H]12" --affinity --json-summary strep_biotin.json -o strep_biotin_chai1.cif

# Boltz-2 B-DNA duplex or Protein + RNA hairpin
./zig-out/bin/zfold --model boltz2 --bf16 --dna CGCGAATTCGCG:CGCGAATTCGCG -o dna_duplex.cif
./zig-out/bin/zfold --model boltz2 --bf16 --sequence AVPETRPN... --rna AAUCCAUUGCACUCCGGAUUU -o u1a_rna.cif

# Boltz-2 with CCD ligand (reads <CODE>.cif or streams ~/pdb/data/monomers/components.cif.gz)
./zig-out/bin/zfold --model boltz2 --bf16 --fasta target.fasta --ccd ATP --msa target.a3m -o complex.cif

# BioEmu2 equilibrium structural ensemble (5 conformational samples)
./zig-out/bin/zfold --model bioemu2 --bf16 --bioemu2-mode equilibrium \
  --sequence NLYIQWLKDGGPSSGRPPPS --num-samples 5 -o 1l2y_ens.cif

# SimpleFold2-3B heterodimer with 3 samples & Confidence ranking (zero MSA)
./zig-out/bin/zfold --model 3b --sequence "VINTFDGVADYL...:KKAVINGEQIRS..." \
  --bf16 --num-samples 3 --confidence -o complex.cif --json-summary complex.json

# PATCHR++ universal missing-loop inpainting (works on 155m/410m/850m/3b, boltz2, chai1, protenix2, esmfold2, bioemu2)
./zig-out/bin/zfold --model 155m --bf16 --sequence "$FULL_SEQ" --inpaint partial.cif -o completed_sf2.cif
./zig-out/bin/zfold --model boltz2 --bf16 --sequence "$FULL_SEQ" --inpaint partial.cif -o completed.cif
./zig-out/bin/zfold --model chai1 --q8 --sequence "$FULL_SEQ" --inpaint partial.pdb -o completed_chai1.cif

# RGI Restraint-Guided Inference (distance/angle/dihedral/RMSD/conformer JSON)
./zig-out/bin/zfold --model boltz2 --bf16 --sequence "$SEQ" --restraints restraints.json -o steered.cif

# Composed PATCHR++ + RGI ligand conformer + Boltz-2 affinity
./zig-out/bin/zfold --model boltz2 --bf16 --sequence "$STREP" --smiles "$BIOTIN" \
  --inpaint partial_pocket.cif --restraints conformer.json --affinity -o repaired_complex.cif

# Direct Boltz-2 binding affinity scoring on an existing crystal/docked complex (no diffusion; auto-extracts sequence)
./zig-out/bin/zfold --input-structure docked_complex.cif --smiles "$BIOTIN" --affinity --bf16

# ShellFold++ symmetric macromolecular assemblies (60-mer nanocage, Caspar-Klug T=3 180-mer capsid, auto-detect, D2+ligand, helix)
./zig-out/bin/zfold --model esmfold2 --q8 --symmetry I --sym-copies 5 --num-samples 2 --sequence "$LUMAZINE" -o lumazine_60mer.cif
./zig-out/bin/zfold --model esmfold2 --q8 --symmetry I --lattice 3 --sym-copies 4 --num-samples 2 --sequence "$MS2_COAT" -o ms2_T3_180mer.cif
./zig-out/bin/zfold --model esmfold2 --q8 --symmetry auto --sequence "$STREP" -o auto_strep.cif
./zig-out/bin/zfold --model boltz2 --bf16 --symmetry D2 --sym-copies 4 --sequence "$STREP" --smiles "$BIOTIN" -o strep_d2_biotin.cif
./zig-out/bin/zfold --model esmfold2 --q8 --symmetry H --helix-twist 22.03 --helix-rise 1.41 --helix-steps 7 --sequence "$TMV" -o filament.cif

# Universal fixed-target batch screening (Boltz-GenFree ultra-fast ligands, FASTA PPI/peptides, or mixed smiles+protein+dna TSV)
./zig-out/bin/zfold --sequence "$STREP" --screen ligands.csv --genfree --bf16 --screen-out genfree_out
./zig-out/bin/zfold --sequence "$LONG_REC" --crop-ref crystal_complex.cif --screen ligands.smi --genfree --recycles 3 --bf16 --screen-out pocket_screen
./zig-out/bin/zfold --model esmfold2 --q8 --sequence "$MDM2" --screen peptides.fasta --screen-out ppi_screen
./zig-out/bin/zfold --model boltz2 --bf16 --affinity --sequence "$STREP" --screen mixed.tsv --screen-out mixed_screen

# Unified YAML (zfold / Boltz-2) & Official AF3 / zafdb JSON + Multi-Model Consensus Ensemble
./zig-out/bin/zfold --input boltz_job.yaml -o out.cif
./zig-out/bin/zfold --input boltz_job.yaml --model af3 --bf16 -o af3_out.cif
./zig-out/bin/zfold --input zafdb_af3_job.json --bf16 --affinity -o af3_with_msa_and_templates.cif
./zig-out/bin/zfold --model af3 --bf16 --sequence "$SEQ" --template ref.cif -o templated.cif
./zig-out/bin/zfold --model af3 --bf16 --sequence CWKDGVPLNYCR --cyclic -o cyclic.cif
./zig-out/bin/zfold --input complex.yaml --model af3,boltz2,protenix2,esmfold2,openfold --q8 --ensemble-out ens_out

# Embedding extraction (--embed-only / --save-emb), Trunk cache reuse (--load-emb), Standalone PLMs & FASTA batch
./zig-out/bin/zfold --model af3 --bf16 --sequence "$SEQ" --embed-only --emb-dtype bf16 -o af3_trunk.safetensors
./zig-out/bin/zfold --model af3 --bf16 --sequence "$SEQ" --load-emb af3_trunk.safetensors --seed 99 -o resampled.cif
./zig-out/bin/zfold --model esmc --q8 --sequence "$SEQ" --emb-dtype bf16 -o esmc.safetensors
./zig-out/bin/zfold --model esm2 --q8 --embed-batch library.fasta --emb-dtype f16 -o esm2_embs.safetensors
./zig-out/bin/zfold --model e1 --embed-batch library.fasta --emb-dtype bf16 -o e1_embs.safetensors

# Site-directed binding pocket conditioning (native Boltz-2 ContactConditioning + universal RGI across all models)
./zig-out/bin/zfold --model boltz2 --bf16 --sequence "$PROT" --smiles "$LIG" --pocket A:35,37,67,79,88,98 -o pocket_dock.cif
./zig-out/bin/zfold --model af3 --bf16 --sequence "$PROT" --smiles "$LIG" --pocket A:1-10@B:6.0 -o af3_pocket.cif
```

## NVIDIA CUDA Support (Linux / WSL2, `--device cuda`)

- **Zero compile-time CUDA SDK dependency** (`src/cuda.zig`, `src/shaders/cuda_{common,flash,gemm,core,models}.cu`): loads `libcuda.so.1`, `libnvrtc.so`, and optional `libcublas.so` at runtime via `dlopen`, compiles all 87 kernels to PTX for the detected SM architecture with NVRTC (`~/.cache/zfold/` disk cache), and preloads `libnvrtc-builtins.so` for non-FHS loaders. Linux builds should target `-Dtarget=x86_64-linux-gnu` so system glibc resolves WSL2/CUDA libraries cleanly.
- **Pure `cuMemAlloc` VRAM + lazy host shadow** (`src/metal.zig`): WSL2 reports `CONCURRENT_MANAGED_ACCESS=0` (measured `cuMemAllocManaged` `37.7 GB/s` vs `cuMemAlloc` `804.2 GB/s`, 21× gap on RTX 5080). Weights call `freezeWeight()` once via `uploadWeightSync()` to live exclusively in VRAM; activations stay in VRAM between kernels and sync lazily on `.slice()`/`.bytes()` (including re-fetching `x_buf.slice(f32)` inside multi-layer loops in `src/esmc.zig` and `src/e1.zig` so discrete VRAM updates are never shadowed).
- **Tensor Core FlashAttention-2 (`src/shaders/cuda_flash.cu`)**: zero-header inline PTX (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, `ldmatrix`, `ex2.approx.ftz.f32`, guarded `-inf` softmax to avoid NaNs on all-masked rows) wired into `tri_attn`, `sdpa_pair_bias_gated`, `atom_window_sdpa`, `sdpa`, `af2_msa_row_attn`, `af2_msa_col_attn`, `chai_atom_window_sdpa`, and `af3_atom_window_sdpa`.
- **cuBLAS Tensor Core GEMM, batched `TriMul`, & GPU-dequantized Q8/Q4**: FP32 uses `cublasSgemm_v2`; BF16 uses `cublasGemmEx` (`CUBLAS_GEMM_DEFAULT_TENSOR_OP`) for `M >= 16`; `triMulContract` / `triMulPacked` (`T >= 32`) use `cublasGemmStridedBatchedEx` with coalesced 32×32 SMEM tile pack/unpack kernels. Q8/Q4 weights dequantize on GPU (`dequant_q8_to_bf16`, `dequant_q4_to_bf16`) into reusable VRAM scratch buffers for cuBLAS Tensor Core execution, paired with a buffer-`(id, version, off, n)`-keyed BF16 activation cache, 8-warp single-pass `float4` norms (`layer_norm_vec`, `rms_norm_vec`, `modulate_ln_vec`), and `float4` elementwise kernels.

### 1. `nsys profile` — Boltz-2 `L=262` (`r=1, steps=5`, RTX 5080 `sm_120+cuBLAS`)

| Kernel | Before (BF16) | After (BF16) | Speedup | Optimization |
|---|---:|---:|---:|---|
| `tri_attn` | `4,025.4 ms` (77.2%) | **`291.1 ms`** (27.4%) | **13.8×** | BF16 Tensor Core FA-2 |
| `sdpa_pair_bias_gated` | `196.5 ms` (3.8%) | **`14.9 ms`** (1.4%) | **13.2×** | BF16 Tensor Core FA-2 |
| `atom_window_sdpa` | `12.4 ms` (0.2%) | **`1.5 ms`** (0.1%) | **8.1×** | BF16 Tensor Core FA-2 |
| `tri_mul_packed` | `180.3 ms` (3.5%) | **`76.5 ms`** | **2.4×** | cuBLAS `gemmBf16StridedBatched` |
| `f32_to_bf16_vec` | `226.4 ms` (4.3%, 6878×) | **`91.2 ms`** (8.6%, 3790×) | **2.5×** | `float4` + versioned BF16 cache |
| `layer_norm` → `layer_norm_vec` | `106.3 ms` (2.0%) | **`71.4 ms`** | **1.5×** | 8-warp single-pass `float4` |
| `gemm_q8_nt` → `dequant_q8_to_bf16` | `751.9 ms` (13.7%, Q8) | **`11.4 ms`** (1.1%, Q8) | **66× dequant** | GPU dequant → cuBLAS BF16 Tensor Core |
| **Total GPU kernel time (BF16)** | **`5,210 ms`** | **`~1,060 ms`** | **4.9×** | Q8 total ≈ BF16 (`1.07 s` vs `1.06 s`) |

### 2. Longer-Sequence `L=262` Before vs After (`3 recycles, 50 steps`, RTX 5080 vs M5 Ultra)

| Model & Precision | RTX 5080 Before | **RTX 5080 After** | Speedup (wall / trunk) | M5 Ultra Metal | Accuracy (After vs Before / Metal) |
|---|---:|---:|---:|---:|---|
| **Boltz-2 `L=262` BF16** | `13.41 s` (`trunk 9849 ms, diff 2212 ms`) | **`3.69 s`** (`trunk 2132 ms, diff 652 ms, conf 220 ms`) | **3.6× / 4.6×** | `5.60 s` (`trunk 3692 ms, diff 1525 ms`) | **`1.52× faster than M5 Ultra`**; `pLDDT=38.42 vs 38.35 / 38.28`, `pTM=0.4011 vs 0.3985 / 0.3993` |
| **Boltz-2 `L=262` Q8** | `15.35 s` (`trunk 10155 ms, diff 2612 ms`) | **`5.49 s`** (`trunk 2160 ms, diff 983 ms, conf 212 ms`) | **2.8× / 4.7×** | — | `543.7 MiB` (-44%), `pLDDT=38.71, pTM=0.4052` (`load 2102 ms`) |
| **Boltz-2 `L=262` Q4** | `16.45 s` (`trunk 10740 ms, diff 3956 ms`) | **`4.67 s`** (`trunk 2158 ms, diff 873 ms, conf 217 ms`) | **3.5× / 5.0×** | — | `302.5 MiB` (-69%), `pLDDT=34.62, pTM=0.3268` |
| **AF2 `L=262` BF16** | `8.38 s` (`fold 8125 ms`) | **`2.41 s`** (`fold 2223 ms`) | **3.5× / 3.7×** | — | `176.7 MiB`, `pLDDT=35.07 vs 34.99`, `pTM=0.2766 vs 0.2744` |
| **AF3 `L=262` BF16** | `10.22 s` (`trunk 7694 ms, diff+conf 2059 ms`) | **`2.93 s`** (`trunk 1730 ms, diff+conf 732 ms`) | **3.5× / 4.4×** | — | `701.6 MiB`, `pLDDT=46.19 vs 46.32`, `pTM=0.3786 vs 0.3807` |

### 3. All 9 Folding Models — Post-Opt RTX 5080 CUDA vs Apple M5 Ultra Metal (`1UBQ` `L=76` / `1L2Y` `L=20`)

| Model & Target | **RTX 5080 CUDA (After)** | **M5 Ultra Metal** | Notes / Parity |
|---|---|---|---|
| **ESMFold2** `1UBQ` BF16 (`12,441.3 MiB`) | **`3.88 s`** (`load 3297 ms, trunk 259 ms, diff+conf 182 ms`, `pLDDT=82.08, pTM=0.7689`) | — | Fits in 16 GB VRAM |
| **ESMFold2** `1UBQ` Q8 (`6,999.9 MiB`) | **`8.13 s`** (`load 7449 ms, trunk 327 ms, diff+conf 200 ms`, `pLDDT=82.14, pTM=0.7697`) | `load 1565 ms, trunk 406 ms, diff+conf 137 ms` (`pLDDT=82.14, pTM=0.7699`) | `ΔpLDDT=0.00, ΔpTM=0.0002`; trunk **1.24× faster** than M5 Ultra |
| **ESMFold2** `1UBQ` Q4 (`3,890.6 MiB`) | **`5.01 s`** (`load 4384 ms, trunk 302 ms, diff+conf 184 ms`, `pLDDT=79.84, pTM=0.7288`) | `load 1514 ms, trunk 512 ms, diff+conf 122 ms` (`pLDDT=79.93, pTM=0.7298`) | `ΔpLDDT=0.09, ΔpTM=0.0010`; trunk **1.70× faster** than M5 Ultra |
| **Chai-1** `1UBQ` BF16 (`5,999.7 MiB`, 50s) | **`3.25 s`** (`load 2193 ms, trunk 238 ms, diff+conf 749 ms`, `pLDDT=90.69, pTM=0.9081`) | `2.51 s` (`load 908 ms, trunk 517 ms, diff+conf 1069 ms`, `pLDDT=90.71, pTM=0.9081`) | `ΔpLDDT=0.02, ΔpTM=0.0000`; trunk **2.17× / diff 1.43× faster** |
| **Chai-1** `1UBQ` Q8 (`3,376.2 MiB`, 50s) | **`6.69 s`** (`load 5673 ms, trunk 295 ms, diff+conf 683 ms`, `pLDDT=90.75, pTM=0.9089`) | `2.56 s` (`load 941 ms, trunk 525 ms, diff+conf 1074 ms`, `pLDDT=90.75, pTM=0.9088`) | `ΔpLDDT=0.00, ΔpTM=0.0001`; compute **1.64× faster** |
| **Chai-1** `1L2Y + Aspirin` BF16 (50s) | **`3.17 s`** (`trunk 232 ms, diff+conf 684 ms`, `pLDDT=94.17, pTM=0.7418, ipTM=0.5118, PB 10/10`) | — | `min_prot_d=3.32 Å, vol_ov=0.00%` |
| **SimpleFold2-155M** `1UBQ` Q8 (`7,747.2 MiB`, 50s) | **`8.58 s`** (`E1: 914+57 ms, ESMC-6B: 6614+159 ms, SF2: 298+336 ms`) | `E1: 150+51 ms, ESMC-6B: 1458+211 ms, SF2: 62+378 ms` | `Core(1–70) dRMSD=0.125 Å` (`Full=0.218 Å`); `ESMC-6B` infer **1.33×** / `SF2` sample **1.13×** faster |
| **AF2** `1UBQ` BF16 (`176.7 MiB`) | **`0.51 s`** (`fold 294 ms`, `pLDDT=49.04, pTM=0.4088`) | `0.47 s` (`48.77, 0.4073`) | Pre-opt `0.76 s` → **1.5× faster** (9950X 32T CPU: `75.65 s`) |
| **OpenFold** `1UBQ` BF16 (`176.2 MiB`) | **`0.60 s`** (`fold 424 ms`, `pLDDT=75.76, pTM=0.5507`) | `0.41 s` (`74.50, 0.5413`) | Pre-opt `0.74 s` → **1.2× faster** |
| **Boltz-2** `1UBQ` BF16 (`965.6 MiB`, 50s) | **`1.49 s`** (`trunk 387 ms, diff 483 ms, conf 29 ms`, `pLDDT=91.46, pTM=0.8937`) | `1.62 s` (`91.40, 0.8927`) | Pre-opt `2.37 s` → **1.6× faster** (`1.09×` faster than M5 Ultra; 9950X CPU: `200.97 s`) |
| **Boltz-2** `1UBQ` Q8 (`543.7 MiB`, 50s) | **`3.33 s`** (`trunk 441 ms, diff 735 ms, conf 30 ms`, `pLDDT=91.47, pTM=0.8933`) | `1.78 s` (`91.40, 0.8920`) | Pre-opt `4.63 s` → **1.4× faster** (`load 2109 ms`) |
| **Boltz-2 + Aspirin + Aff** `1L2Y` (50s) | **`1.67 s`** (`trunk 378 ms, diff 571 ms, aff 41 ms`, `dG=-7.70, P=0.1909, PB 10/10`) | `1.14 s` (`dG=-7.68, P=0.1911, PB 10/10`) | Pre-opt `2.04 s` → **1.2× faster** |
| **AF3** `1UBQ` BF16 (`701.6 MiB`, 50s) | **`1.37 s`** (`trunk 371 ms, diff+conf 521 ms`, `pLDDT=90.11, pTM=0.8330`) | `1.24 s` (`90.10, 0.8329`) | Pre-opt `1.86 s` → **1.4× faster** |
| **AF3 + RNA** `1L2Y` (`AAUCCAUUGCACUCCGGAUUU`, 50s) | **`1.24 s`** (`trunk 233 ms, diff+conf 564 ms`, `pLDDT=74.79, pTM=0.4603, ipTM=0.2956, ipSAE=0.1184, LIS=0.3926`) | `1.07 s` (`trunk 236 ms, diff+conf 724 ms`, `pLDDT=73.89, pTM=0.4533, ipTM=0.2763, ipSAE=0.1049, LIS=0.3538`) | Matches M5 Ultra on same RNA sequence |
| **Protenix-2** `1UBQ` BF16 (`885.2 MiB`, 50s) | **`1.95 s`** (`trunk 358 ms, diff+conf 775 ms`, `pLDDT=68.45, pTM=0.6262`) | `1.67 s` (`68.75, 0.6295`) | Pre-opt `2.53 s` → **1.3× faster** |
| **BioEmu2** `1L2Y` BF16 (`973.4 MiB`, 50s) | **`1.88 s`** (`trunk 227 ms, diff 700 ms`) | `1.29 s` (`107 ms, 1013 ms`) | Pre-opt `2.17 s` → `diff` **2.1× faster** |

*Caveats & Limitations*: On-the-fly CPU quantization + synchronous `cuMemcpyHtoD` currently dominates cold-start `load` time for Q8/Q4 on WSL2 (e.g., `ESMC-6B Q8` `6.6 s` vs M5 Ultra `1.46 s`), even though RTX 5080 compute itself exceeds M5 Ultra across most models. Pre-quantizing checkpoints (`scripts/quantize_safetensors.py`) avoids the CPU quantization overhead. Minor metric deltas (e.g., `ΔpLDDT ≤ 0.9` on short stochastic `AF3+RNA` runs, `0.125 Å` core dRMSD on 80-layer `SimpleFold2-155M`) reflect BF16 Tensor Core MMA + `ex2.approx.ftz.f32` rounding versus Metal. `SimpleFold2-Confidence` weights were not synced to WSL2 during this run, so `SimpleFold2-155M` parity was verified directly via Cα distance RMSD against M5 Ultra. CUDA unit/parity tests (`zig build test -Dtarget=x86_64-linux-gnu`) pass on RTX 5080 (`40/43` pass, `3` Metal skip; re-run exit 0 after `esmc.zig`/`e1.zig` fix).

## License

MIT (see [LICENSE](LICENSE)). Reference architectures and pretrained model weights are copyright their respective authors (Google DeepMind AlphaFold 2 CC BY 4.0, MIT Boltz team, Microsoft Research BioEmu team, ByteDance Protenix team, Chai Discovery Inc., Apple Inc., Profluent Bio, Chan Zuckerberg Biohub).
