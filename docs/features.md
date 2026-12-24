# Features & CLI Recipes

## Unified YAML & Official AF3 JSON Input (`--input`)

`src/input_spec.zig` parses three formats with zero external libraries and lets you override the target architecture with `--model`:

- **Unified zfold YAML**
- **Boltz-2 YAML** (`sequences`, `constraints: [bond, contact, pocket]`, `templates`, `properties: [affinity]`)
- **Official AlphaFold 3 JSON** (`dialect: "alphafold3"`, including inline `unpairedMsa`/`pairedMsa`, inline `mmcif` templates + `queryIndices`/`templateIndices`, and `bondedAtomPairs`)

```bash
./zig-out/bin/zfold --input boltz_job.yaml -o out.cif
./zig-out/bin/zfold --input boltz_job.yaml --model af3 --bf16 -o af3_out.cif
./zig-out/bin/zfold --input af3_job.json --bf16 --affinity -o af3_with_msa_and_templates.cif
```

## Real Templates (`--template`), Cyclic Peptides (`--cyclic`), & Covalent Bonds

- **`--template ref.cif`** (or YAML `templates:` / AF3 JSON `templates`): Exact AF3 squared Cβ distograms (`39` bins), `pseudo_beta_mask`, `aatype_i/j`, `Rot3Array.from_two_vectors(C-CA, N-CA)` backbone unit vectors, and 2-block `c_t=64` Pairformer across arbitrary multi-template sets (`AF3`, `Boltz-2`, `AF2`/`AF2-Multimer`).
- **`--cyclic`** (or `cyclic: true`) and **covalent bonds** (`bondedAtomPairs` / `constraints.bond`): Injects covalent token-bond features into AF3/Boltz-2 trunks and activates analytical RGI bond/contact/pocket restraints across all generative models.

```bash
./zig-out/bin/zfold --model af3 --bf16 --sequence "$SEQ" --template ref.cif -o templated.cif
./zig-out/bin/zfold --model af3 --bf16 --sequence CWKDGVPLNYCR --cyclic -o cyclic.cif
```

## Pocket & Contact Conditioning (`--pocket`, `--contact`)

- `--pocket CHAIN:RES1,RES2-RES3[@BINDER][:MAX_DIST]` and `--contact C1:R1-C2:R2[:MAX_DIST]` (plus YAML `constraints:`):
  - Drives **exact native Boltz-2 trunk + confidence `ContactConditioning`** (`POCKET>BINDER`, `BINDER>POCKET`, `CONTACT`, `FourierEmbedding` + `Linear(132->128)`).
  - Drives **universal RGI analytical pocket steering** across all other generative models (and Boltz-2 when `--pocket-force` is set).

```bash
./zig-out/bin/zfold --model boltz2 --bf16 --sequence "$PROT" --smiles "$LIG" --pocket A:35,37,67,79,88,98 -o pocket_dock.cif
./zig-out/bin/zfold --model af3 --bf16 --sequence "$PROT" --smiles "$LIG" --pocket A:1-10@B:6.0 -o af3_pocket.cif
```

## PATCHR++ Inpainting (`--inpaint`)

Pure-Zig generalized Template-Constrained Diffusion (TCD) (`src/inpaint.zig`, `src/structure_io.zig`) with Gotoh affine-gap template mapping, direct clean-template-to-denoised Kabsch frame synchronization, Stage-2 Local Refinement Diffusion (LRD, ±3 boundary residues from `σ = 1.5 Å`), and local junction peptide geometry CG relaxation (`< 5 ms`, zero OpenMM). Composes freely across generative models (`155m/410m/850m/3b`, `boltz2`, `chai1`, `protenix2`, `esmfold2`, `bioemu2`) and quantization modes.

```bash
./zig-out/bin/zfold --model 155m --bf16 --sequence "$FULL_SEQ" --inpaint partial.cif -o completed_sf2.cif
./zig-out/bin/zfold --model boltz2 --bf16 --sequence "$FULL_SEQ" --inpaint partial.cif -o completed.cif
./zig-out/bin/zfold --model chai1 --q8 --sequence "$FULL_SEQ" --inpaint partial.pdb -o completed_chai1.cif
```

## RGI Restraints (`--restraints`)

`cddlab/rgi_toolkit`-compatible Restraint-Guided Inference (`src/rgi.zig`) with atom-selection DSL (`chain`, `resid`, `name`, `resname`, `backbone`, `protein`, `ligand`, `and`/`or`/`not`), analytical-gradient Distance / Angle / Blondel-Karplus Dihedral / Kabsch Reference-RMSD / `zchem` Ligand-Conformer restraints, `[stop_sigma, start_sigma]` gating, and sparse active-atom PR+ Nonlinear CG (`+2–4 ms` total across 100 steps).

```bash
./zig-out/bin/zfold --model boltz2 --bf16 --sequence "$SEQ" --restraints restraints.json -o steered.cif

# Composed PATCHR++ + RGI ligand conformer + Boltz-2 affinity
./zig-out/bin/zfold --model boltz2 --bf16 --sequence "$STREP" --smiles "$BIOTIN" \
  --inpaint partial_pocket.cif --restraints conformer.json --affinity -o repaired_complex.cif
```

## Direct Complex Binding Affinity (`--input-structure --affinity`)

Scores existing crystal or docked protein–ligand complexes directly with Boltz-2 `AffinityModule` without running diffusion, auto-extracting polymer chains when `--sequence` is omitted:

```bash
./zig-out/bin/zfold --input-structure docked_complex.cif --smiles "$BIOTIN" --affinity --bf16
```

## ShellFold++ Symmetric Assemblies (`--symmetry`)

Pure-Zig symmetry-guided assembly (`src/shellfold.zig`) supporting Cyclic (`C<n>`), Dihedral (`D<n>`), Tetrahedral (`T`, 12), Octahedral (`O`, 24), Icosahedral (`I`, 60), Helical (`H`, `--helix-twist`, `--helix-rise`, `--helix-order`, `--helix-dyad`, `--helix-steps`), **Caspar–Klug viral capsids** (`--symmetry I --lattice T --hand laevo|dextro`, `60 × T` copies for `T = h² + hk + k²`), and **automatic point-group detection (`--symmetry auto`)**. Uses a closed-form 2-axis + multi-start SE(3) Gauss-Newton solver + permutation-invariant `SymmetryGlue` guided diffusion refinement + 60–420+ chain mmCIF expansion (`A..Z, AA..ZZ`).

```bash
./zig-out/bin/zfold --model esmfold2 --q8 --symmetry I --sym-copies 5 --num-samples 2 --sequence "$LUMAZINE" -o lumazine_60mer.cif
./zig-out/bin/zfold --model esmfold2 --q8 --symmetry I --lattice 3 --sym-copies 4 --num-samples 2 --sequence "$MS2_COAT" -o ms2_T3_180mer.cif
./zig-out/bin/zfold --model esmfold2 --q8 --symmetry auto --sequence "$STREP" -o auto_strep.cif
./zig-out/bin/zfold --model boltz2 --bf16 --symmetry D2 --sym-copies 4 --sequence "$STREP" --smiles "$BIOTIN" -o strep_d2_biotin.cif
./zig-out/bin/zfold --model esmfold2 --q8 --symmetry H --helix-twist 22.03 --helix-rise 1.41 --helix-steps 7 --sequence "$TMV" -o filament.cif
```

## Universal Fixed-Target Batch Screening (`--screen` & `--genfree`)

Screen a fixed receptor against a `.csv`, `.tsv`, `.smi`, or `.fa`/`.fasta` candidate library with **one-time model weight loading** (`src/screen.zig`), outputting ranked `scores.csv`, `screen_summary.json`, and optional per-hit `.cif` structures.

- **Boltz-GenFree (`--genfree`)**: Structure-generation-free (`zero_distogram_features`) affinity screening inspired by [`N283T/boltz-genfree`](https://github.com/N283T/boltz-genfree). Skips diffusion completely (`recycles = 0` default or `--recycles 3`; optional `--crop-ref complex.cif` pocket cropping for receptors `> 200` aa).
- **Full-structure screening**: Supports `smiles`/`ccd` (with optional `--affinity`), PPI/peptide FASTA libraries, DNA/RNA libraries, or mixed-modality TSV/CSV (`id,kind,value`).

```bash
./zig-out/bin/zfold --sequence "$STREP" --screen ligands.csv --genfree --bf16 --screen-out genfree_out
./zig-out/bin/zfold --sequence "$LONG_REC" --crop-ref crystal_complex.cif --screen ligands.smi --genfree --recycles 3 --bf16 --screen-out pocket_screen
./zig-out/bin/zfold --model esmfold2 --q8 --sequence "$MDM2" --screen peptides.fasta --screen-out ppi_screen
./zig-out/bin/zfold --model boltz2 --bf16 --affinity --sequence "$STREP" --screen mixed.tsv --screen-out mixed_screen
```

## Multi-Model Consensus Ensemble (`--model m1,m2,...`)

Runs multiple models sequentially on the same input spec, computes the full all-vs-all pairwise Kabsch Cα RMSD & Zhang–Skolnick TM-score matrix (`src/ensemble.zig`), ranks by composite self-confidence + structural consensus, and writes `ensemble_ranking.csv`, `ensemble_summary.json`, and `best.cif`:

```bash
./zig-out/bin/zfold --input complex.yaml --model af3,boltz2,protenix2,esmfold2,openfold --q8 --ensemble-out ens_out
```

## Built-In Quality Metrics: ipSAE & PoseBusters

- **ipSAE + pDockQ / pDockQ2 / LIS (`src/ipsae.zig`)**: Pure-Zig implementation of [DunbrackLab/IPSAE v4](https://github.com/DunbrackLab/IPSAE), computed automatically from PAE + Cβ + pLDDT across all 7 PAE-capable models (`af2-multimer`, `af3`, `simplefold2 --confidence`, `boltz2`, `esmfold2`, `protenix2`, `chai1`) and `--screen`.
- **PoseBusters (`src/posebusters.zig`)**: Zero-RDKit, `zchem`-powered 10-check validator (connectivity, bond lengths ±20%, 1,3-bond angles ±20%, internal vdW clash, 5/6-membered aromatic ring flatness ≤ 0.10 Å, sp² C=C flatness ≤ 0.10 Å, tetrahedral chirality, ligand–protein distance ≤ 5.0 Å, steric clash `d/(r_i+r_j) ≥ 0.75`, and 3D voxel `ShapeTversky(α=1,β=0,vdw=0.8) ≤ 0.05`). Auto-runs on every predicted protein–ligand complex (`< 1 ms`).

## Embeddings, Trunk Cache Reuse, & FASTA Batch (`src/embeddings.zig`)

- `--save-emb out.safetensors` & `--embed-only` (skips Diffusion / Structure Module / Confidence) across all 9 folding models with `--emb-dtype f32|bf16|f16` and `--no-pair-emb`.
- `--load-emb trunk.safetensors` on `af3`, `boltz2`, `protenix2`, `chai1`: skips the entire 48–64 block Pairformer trunk and runs Diffusion + Confidence in `< 1 s`.
- `--model esmc|esm2|e1` + `--embed-batch library.fasta` for 1×-load PLM batch embedding extraction.

```bash
./zig-out/bin/zfold --model af3 --bf16 --sequence "$SEQ" --embed-only --emb-dtype bf16 -o af3_trunk.safetensors
./zig-out/bin/zfold --model af3 --bf16 --sequence "$SEQ" --load-emb af3_trunk.safetensors --seed 99 -o resampled.cif
./zig-out/bin/zfold --model esmc --q8 --sequence "$SEQ" --emb-dtype bf16 -o esmc.safetensors
./zig-out/bin/zfold --model esm2 --q8 --embed-batch library.fasta --emb-dtype f16 -o esm2_embs.safetensors
./zig-out/bin/zfold --model e1 --embed-batch library.fasta --emb-dtype bf16 -o e1_embs.safetensors
```

## Resident Multi-Model Server (`--serve`, `--serve-http`)

`src/serve.zig` keeps models resident in unified GPU memory with shared `ModelPool` slots across all 9 folding models, `affinity`, and 3 PLMs — eliminating weight load and lazy `mmap` page-wiring on request #2+:

```bash
# Newline-delimited JSON-over-stdio daemon
./zig-out/bin/zfold --serve --model boltz2 --bf16 --affinity

# Pure-Zig HTTP/1.1 REST API (GET /health, /v1/models; POST /v1/{fold,embed,preload,unload,quit})
./zig-out/bin/zfold --serve-http 127.0.0.1:18765 --model openfold,esmfold2 --q8
curl -sS -X POST http://127.0.0.1:18765/v1/fold -H 'Content-Type: application/json' \
  -d '{"model":"esmfold2","sequence":"MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG","return_cif":true}'
```

## Standard Folding CLI Examples

```bash
# Chai-1 (protein, DNA duplex, protein + SMILES)
./zig-out/bin/zfold --model chai1 --bf16 --sequence NLYIQWLKDGGPSSGRPPPS -o 1l2y_chai1.cif
./zig-out/bin/zfold --model chai1 --bf16 --dna CGCGAATTCGCG:CGCGAATTCGCG -o dna_chai1.cif
./zig-out/bin/zfold --model chai1 --bf16 --sequence NLYIQWLKDGGPSSGRPPPS --smiles "CC(=O)Oc1ccccc1C(=O)O" -o aspirin_chai1.cif

# Protenix-2
./zig-out/bin/zfold --model protenix2 --bf16 --sequence GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE -o 6mrr_px2.cif
./zig-out/bin/zfold --model protenix2 --bf16 --dna CGCGAATTCGCG:CGCGAATTCGCG -o dna_px2.cif

# ESMFold2 (zero-MSA; Q8 ~7.0 GiB, Q4 ~3.9 GiB)
./zig-out/bin/zfold --model esmfold2 --q8 --sequence GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE -o 6mrr_ef2.cif
./zig-out/bin/zfold --model esmfold2 --q4 --sequence "CHAIN_A:CHAIN_B" -o complex_ef2.pdb

# AlphaFold 2 (monomer or multimer)
./zig-out/bin/zfold --model af2 --bf16 --sequence GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE -o 6mrr_af2.cif
./zig-out/bin/zfold --model af2 --bf16 --fasta target.fa --msa target.a3m -o target_af2.pdb

# Boltz-2 / Chai-1 + Universal Affinity
./zig-out/bin/zfold --model boltz2 --bf16 \
  --sequence AEAGITGTWYNQLGSTFIVTAGADGALTGTYESAVGNAESRYVLTGRYDSAPATDGSGTALGWTVAWKNNYRNAHSATTWSGQYVGGAEARINTQWLLTSGTTEANAWKSTLVGHDTFTKVKPSAAS \
  --smiles "OC(=O)CCCC[C@@H]1SC[C@@H]2NC(=O)N[C@H]12" --affinity -o strep_biotin.cif

# Boltz-2 B-DNA, Protein + RNA, or CCD ligand
./zig-out/bin/zfold --model boltz2 --bf16 --dna CGCGAATTCGCG:CGCGAATTCGCG -o dna_duplex.cif
./zig-out/bin/zfold --model boltz2 --bf16 --sequence AVPETRPN... --rna AAUCCAUUGCACUCCGGAUUU -o u1a_rna.cif
./zig-out/bin/zfold --model boltz2 --bf16 --fasta target.fasta --ccd ATP --msa target.a3m -o complex.cif

# BioEmu2 equilibrium structural ensemble
./zig-out/bin/zfold --model bioemu2 --bf16 --bioemu2-mode equilibrium \
  --sequence NLYIQWLKDGGPSSGRPPPS --num-samples 5 -o 1l2y_ens.cif

# SimpleFold2-3B heterodimer with Confidence ranking
./zig-out/bin/zfold --model 3b --sequence "VINTFDGVADYL...:KKAVINGEQIRS..." \
  --bf16 --num-samples 3 --confidence -o complex.cif --json-summary complex.json
```
