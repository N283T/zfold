# Models & Oracle Parity

`zfold` runs **9 structure prediction model families** and **3 standalone protein language models (PLMs)** inside a single native Zig binary (`~1.5 MB`), with [`zchem`](https://github.com/N283T/zchem) as its only Zig dependency for pure-Zig cheminformatics.

## Supported Folding Models

| Model | Flag | Parameters | Capabilities |
|---|---|---:|---|
| **Apple SimpleFold2** | `--model 155m\|410m\|850m\|3b` | up to **9.6B** | Protein monomers & multimers, A3M MSA (`E1-600M` + `ESMC-6B` + `BioMoleculeFlowTransformer` + `ConfidenceHead`) |
| **Boltz-2** | `--model boltz2` (+ `--affinity`) | **521M** (+ **8.4M** aff) | Proteins, DNA, RNA, SMILES & wwPDB CCD ligands (pure-Zig 3D ETKDGv3/UFF conformers via `zchem`), A3M MSA, `TemplateV2Module` (`--template`, 81 weights), native `cyclic_period` / `cyclic_conditioning_init` (`--cyclic`), 64-block Pairformer trunk + EDM `AtomDiffusion` + 8-block `ConfidenceModule` + universal `--affinity` binding affinity head (`boltz2_aff`, works across `boltz2`, `chai1`, `protenix2`, `esmfold2`, `bioemu2`) |
| **Microsoft BioEmu2** (`bioemu2-preview`) | `--model bioemu2` | **512M** | Equilibrium structural ensembles & structure prediction (`--bioemu2-mode equilibrium\|structure`, `--num-samples K`) across proteins, DNA/RNA, and SMILES/CCD ligands; `PairMixerSequenceEmbedder` (4 MSA + 48 PairMixer blocks) + 16-layer dual-stream EDM denoiser |
| **DeepMind AlphaFold 2** (`model_1_ptm`, `model_1_multimer_v3`) | `--model af2\|af2-multimer` | **93M** | Fast single-pass Evoformer + Invariant Point Attention (IPA) Structure Module (monomer & multimer v3 auto-detected from `.safetensors`), `TemplateEmbedding` (`--template`, including Multimer v3 blank template), `nearest_neighbor_clusters` per-chain A3M MSA + ExtraMSA stack, rigid-body torsion all-atom (`atom14 -> atom37`) reconstruction, `pLDDT`, `pTM`, `ipTM`, `ipSAE` |
| **OpenFold** (`finetuning_no_templ_ptm_1.pt`) | `--model openfold\|of` | **93M** | Template-free OpenFold Evoformer + IPA Structure Module (`scripts/export_openfold_safetensors.py` → native `af2.zig` backend), A3M MSA + ExtraMSA stack, `pLDDT`, `pTM` (`0.37 s` fold on `1UBQ`, `99.9 MiB` in Q8) |
| **DeepMind AlphaFold 3** (`af3.bin.zst`) | `--model af3` | **368M** | Official AlphaFold 3 all-atom biomolecular predictor (proteins, multimers, DNA, RNA, SMILES/CCD ligands via `zchem`, A3M MSA); clamped `W_q=32/W_k=128` `AtomCrossAttEncoder` + 2-block `TemplateEmbedding` + 4-block `MSAStack` + 48-block `Pairformer` + 24-block `DiffusionHead` (Karras EDM) + 4-block `ConfidenceHead` (`pLDDT`, `pTM`, `ipTM`, `ipSAE`, `PoseBusters`, `--affinity`, `--inpaint`, `--restraints`, `--symmetry`, `--screen`) |
| **Biohub ESMFold2** (`ESMFold2-Experimental-Fast` + `ESMC-6B`) | `--model esmfold2\|ef2` | **6.2B** | Ultra-fast zero-MSA all-atom folding (proteins, multimers, DNA/RNA, SMILES/CCD ligands via `zchem`); `ESMC-6B` + `LanguageModelShim` + 3-block SWA 3D-RoPE atom encoder + 24-block pair-only trunk (×4 passes) + 10-step Karras EDM diffusion + 4-block `ConfidenceHead` (`pLDDT`, `pTM`, `ipTM`) |
| **ByteDance Protenix-2** (`protenix_base_default_v2.0.0`) | `--model protenix2\|px2` | **464M** | Scaled AlphaFold 3 (`c_z=256`, `c_m=128`) all-atom complex predictor (proteins, multimers, DNA/RNA, SMILES/CCD ligands via `zchem`, A3M MSA); 4-block `MSAModule` + 48-block `PairformerStack` + 24-block `DiffusionModule` (Karras EDM) + 4-block `ConfidenceHead` (`pLDDT`, `pTM`, `ipTM`) |
| **Chai Discovery Chai-1** (`models_v2` + `ESM2-3B`) | `--model chai1` | **3.1B** | `ESM2-3B`-augmented all-atom biomolecular predictor (proteins, multimers, DNA/RNA, SMILES/CCD ligands via `zchem`, A3M MSA); `ESM2-3B` + `FeatureEmbedding` + `TokenEmbedder` + 4-block `MSAModule` + 48-block parallel `PairformerStack` + 16-block `DiffusionModule` (2nd-order Heun EDM) + 4-block `ConfidenceHead` (`pLDDT`, `pTM`, `ipTM`) |

## Standalone Protein Language Models (PLMs)

| PLM | Flag | Architecture | Notes |
|---|---|---|---|
| **Biohub ESMC-6B** | `--model esmc` | 80 layers, 81 output states, 6-shard `mmap` | Shared resident slot with `esmfold2` & `SimpleFold2`; homomer dedup; `embedSequenceWithEmbed` |
| **Meta FAIR ESM2-3B** | `--model esm2` | 36 layers, `C=2560, H=40, D=64`, split-half RoPE, exact GELU | Shared with `chai1` |
| **Profluent-Bio E1-600M** | `--model e1` | 30 layers, 31 output states | Single-sequence + multi-sequence MSA context, homomer dedup |

All three support `--bf16` / `--q8` / `--q4`, `--emb-dtype f32|bf16|f16`, and 1×-load FASTA batch extraction (`--embed-batch seqs.fasta`).

## Core Architecture Modules

1. **Biomolecular Featurization & Cheminformatics** (`src/featurize.zig`, `src/aa_templates.zig`, `src/nucleic_templates.zig`, `src/ligand.zig`, `src/msa.zig`)
   - Embedded wwPDB CCD ideal heavy-atom templates for all 20 standard amino acids, 4 RNA nucleotides (`A/G/C/U`), and 4 DNA nucleotides (`DA/DG/DC/DT`).
   - Pure-Zig ligand pipeline via `zchem`: SMILES parsing + ETKDGv3/UFF 3D conformers (`--smiles`), standalone `.cif` or streaming `components.cif.gz` CCD lookup (`--ccd`, `--ccd-dir`), aromaticity perception, and bond-type encoding (`token_bonds`, `type_bonds`).
   - Native `.a3m` MSA parser tracking per-column lowercase deletion counts (`has_deletion`, `deletion_value`, `deletion_mean`, profile) for Boltz-2/BioEmu2 and homolog sampling for E1-600M.
2. **Reusable Pairformer / PairMixer Stack** (`src/pairformer.zig`): `LayerNorm`, `Transition` (SwiGLU), `TriMul` (Outgoing & Incoming packed), `TriAttn` (Starting & Ending Node), `AttentionPairBias`, `PairformerNoSeqLayer`, and `PairformerLayer`.
3. **Boltz-2 & Universal Binding Affinity** (`src/boltz2.zig`, `src/affinity.zig`): Full `InputEmbedder`, `RelativePositionEncoder`, `ContactConditioning`, `token_bonds` / `token_bonds_type`, 4-block `MSAModule`, 64-block `PairformerModule` with recycling, `DistogramModule`, `DiffusionConditioning`, EDM `AtomDiffusion` (SO(3) augmentation + pure-Zig 3×3 Jacobi SVD Kabsch `weightedRigidAlign`), 8-block `ConfidenceModule` (dynamic nonpolymer frames + `ligand_iptm`), and `AffinityCropper` (`neighborhood_size=10`, `max_tokens_protein=200`, `max_tokens=256`, `max_atoms=2048`) + `affinity_module1` (8 layers) + `affinity_module2` (4 layers) FP32 ensemble (`--affinity-pose input|rediffuse`, `--affinity-mw-correction`).
4. **BioEmu2** (`src/bioemu2.zig`): `InputEmbedder` (`s_inputs [T, 455]`), `PairMixerSequenceEmbedder` (method conditioning `4=equilibrium` / `7=structure`, 4 MSA + 48 PairMixer blocks × 4 passes), 64-bin `DistogramModule`, and 16-layer dual-stream `BioMoaCModel` EDM denoiser (`q [N, 128]`, `a [T, 768]`, bidirectional adaLN-Zero SwiGLU coupling `896 -> 128/768`).
5. **AlphaFold 2 & OpenFold** (`src/af2.zig`, `src/af2_constants.zig`): Unified monomer (`model_1..5_ptm`), OpenFold (`finetuning_no_templ_ptm_1.pt`), and multimer (`model_1..5_multimer_v3`) graph: `InputEmbedder` + `RecyclingEmbedder` (15-bin pseudo-beta distogram), 4-block `ExtraMSAStack`, 48-block `EvoformerStack`, 8-iteration shared-weight IPA + `QuatRigid` Structure Module, torsion `AngleResnet` + canonical `atom14 -> atom37` reconstruction, and `pLDDT` / `PAE` / `pTM` / `ipTM` / `ipSAE` heads.
6. **AlphaFold 3** (`src/af3.zig`): Official `af3.bin.zst` (368.38M params, 405/405 record coverage): clamped-window (`W_q=32, W_k=128`) `AtomCrossAttEncoder` (`c_s_inputs=447`), 2-block `TemplateEmbedding` (`c_t=64`), 4-block `MSAStack` (`c_m=64`), 48-block `TrunkPairformer` (`c_s=384, c_z=128`, exact `GridSelfAttention` pre-transpose bias), `DiffusionHead` (256-dim Fourier noise embeddings, 24-block flattened `DiffusionTransformer`, 3-block encoder/decoder `CrossAttTransformer`), and 4-block `ConfidenceHead`.
7. **ESMFold2** (`src/esmfold2.zig`, `src/esmfold2_constants.zig`): `ESMC-6B` (slot 0 = raw embed, 1..79 = block 0..78, 80 = final_norm) + `LanguageModelShim` (`SingleToPair([a*b | a-b])` + GELU MLP), 3-block SWA 3D+UID RoPE atom transformer, 4-pass × 24-block pair-only `FoldingTrunk`, 12-block pair-biased `DiffusionModule` (10-step Karras EDM capped at `σ ≤ 256`), and 4-block `ConfidenceHead`.
8. **Protenix-2** (`src/protenix2.zig`): Scaled AF3 (`c_s=384, c_z=256, c_m=128, c_token=768`): chained cross-attention `AtomAttentionEncoder` (`W_q=32/W_k=128`), 4-block `MSAModule`, 48-block `PairformerStack` (`H_tri=8, D_tri=32, H_apb=16, D_apb=24`), invariant-precomputed `DiffusionConditioning` + 24-block `DiffusionTransformer` + `AtomAttentionDecoder` (Karras EDM), and 4-block `ConfidenceHead`.
9. **Chai-1** (`src/esm2.zig`, `src/chai1.zig`): Standalone 36-layer `ESM2-3B` + `FeatureEmbedding` (`ATOM`, `ATOM_PAIR`, `TOKEN`, `TOKEN_PAIR`, `MSA` + ligand bond projection) + `TokenEmbedder` (3-block parallel `AtomTransformer` with same-ref-space mask) + recycled Trunk (4-block `MSAModule` + 48-block parallel `PairformerStack`) + 16-block `DiffusionModule` (2nd-order Heun EDM) + 4-block `ConfidenceHead` (ATOM37 per-atom `pLDDT`, `PAE`, `pTM`, `ipTM`).
10. **SimpleFold2 Stack** (`src/e1.zig`, `src/esmc.zig`, `src/sf2.zig`, `src/confidence.zig`): `E1-600M`, `ESMC-6B`, `BioMoleculeFlowTransformer` (`155m..3b`), and `SimpleFold2-Confidence`.
11. **Structure Output** (`src/cif_writer.zig`, `src/af2.zig`): Standard mmCIF (`.cif`) and PDB (`.pdb`) all-atom coordinates for proteins (`ATOM`), DNA/RNA (`ATOM` with `DA/DG/DC/DT/A/G/C/U`), and small-molecule ligands (`HETATM` with element symbols and per-atom pLDDT B-factors).

## Stage-by-Stage FP32 Numerical Parity vs Official PyTorch CPU

Measured on Apple M5 Ultra (96 GiB) against upstream FP32 CPU references, with bitwise `0.0` determinism across repeated runs:

| Model / Target | `s_inputs` `rel_L2` | `s_trunk` `rel_L2` | `z_trunk` `rel_L2` | `step0_denoised` `rel_L2` (RMSE) | Confidence / Notes |
|---|---:|---:|---:|---:|---|
| **Boltz-2** (`1L2Y`, 3 recycles) | `6.40e-8` | `1.07e-6` | `3.30e-7` | **`1.95e-6`** (`0.000019 Å`) | `pLDDT 96.14 vs 96.14`, `pTM 0.5007 vs 0.5007` |
| **Boltz-2 4-Entity Complex** (`Prot + DNA + RNA + CCD GOL`) | `1.37e-7` | `1.02e-6` | `4.58e-7` | **`2.08e-6`** (`0.000018 Å`) | `pLDDT 68.33 vs 68.33`, `pTM 0.3076`, `ipTM 0.2042`, `gPDE 0.4923` (exact 4-digit match) |
| **Boltz-2 Affinity (`boltz2_aff`)** (`1L2Y` + Aspirin) | — | — | `1.03e-6` (`z_mod1`) / `5.40e-7` (`z_mod2`) | — | `ens_val abs_err 3.49e-7`, `ens_prob abs_err 7.51e-8`, `prob2 abs_err 9.13e-10`, `mw_corr abs_err 3.28e-7` |
| **BioEmu2** (`1L2Y`, equilibrium, 2 passes) | `1.49e-7` | `3.22e-8` | `2.92e-7` | **`6.52e-6`** (`0.000038 Å`) | `ctx_q0 = 0.00e+00`, bitwise `0`-byte diff across runs |
| **AlphaFold 2 Monomer** (`model_1_ptm`, `1L2Y`, 4 passes) | `3.94e-8` (`m_init`) | `3.13e-7` (`single`) | `3.77e-7` (`pair`) | **`1.73e-6`** (`pos37`, `0.000004 Å`) | `pLDDT 88.42 vs 88.42`, `pTM 0.1142 vs 0.1142` (`0.64 s`) |
| **AlphaFold 2 Multimer** (`model_1_multimer_v3`, `1L2Y`, 4 passes) | `3.21e-8` (`m_init`) | `4.27e-7` (`single`) | `5.42e-7` (`pair`) | **`6.26e-7`** (`pos37`, `0.000001 Å`) | `pLDDT 66.96 vs 66.96`, `pTM 0.0656 vs 0.0656` (`0.63 s`) |
| **ESMFold2** (`Experimental-Fast`, `1L2Y`, 4 passes) | `4.67e-5` (RMSE) | `8.31e-6` (`lm_z`) | `2.00e-3` (RMSE) | **`0.0018 Å`** (`t=20`) | `pLDDT 89.97 vs 89.97`, `pTM 0.3278 vs 0.3278`, `plddt_atom RMSE 5.05e-6`, `pae RMSE 1.14e-4` |
| **Protenix-2** (`v2.0.0`, `1L2Y`, 2 cycles) | `1.37e-8` | `2.39e-7` | `7.18e-7` | **`1.41e-6`** (`0.000007 Å`) | `pLDDT 91.24 vs 91.24`, `pTM 0.3348 vs 0.3348`, `plddt_atom rel 1.03e-7` |
| **Chai-1** (`models_v2` + `ESM2-3B`, `1L2Y`, 3 recycles) | `9.08e-7` (`esm`) / `1.38e-6` (`s_init`) | `6.28e-7` | `6.40e-7` | **`3.35e-7`** (`0.000008 Å`) | `pLDDT 91.90 vs 91.90`, `pTM 0.5576 vs 0.5576`, `plddt_atom rel 1.14e-7`, `pae rel 4.69e-7` |
| **SimpleFold2-155M** (`1L2Y` vs IEEE FP32) | — | — | — | `6.33e-6` (vel0) | 20-step Kabsch RMSD **`0.00053 Å`**, `pLDDT` RMSE `0.0030` |

See [Benchmarks](benchmarks.md) for crystal/NMR accuracy, throughput, quantization, and CUDA parity.
