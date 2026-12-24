# Benchmarks & Caveats

All measurements below were collected with `ReleaseFast` builds on **Apple M5 Ultra (96 GiB unified memory)** and **NVIDIA RTX 5080 (16 GiB GDDR7, `sm_120`, WSL2)**. For stage-by-stage FP32 oracle parity, see [Models & Parity](models.md).

## 1. Biomolecular Complexes & Universal Binding Affinity (M5 Ultra, `--bf16 --affinity`)

| Complex | Model / Mode | Wall (Aff) | Structure / Crop | Affinity (`pred_value`, `IC50`, `ΔG`, `P(binder)`) |
|---|---|---:|---|---|
| **Streptavidin + D-Biotin** | `boltz2 --affinity` | **6.43 s** (**0.11 s**) | `lig_ipTM=0.9719`, full (`143 tok`) | `val=+0.156`, `IC50=1.43 µM`, `ΔG=-7.97 kcal/mol`, **`P=0.849`** |
| **Streptavidin + Aspirin** (decoy) | `boltz2 --affinity` | **6.41 s** (**0.07 s**) | `lig_ipTM=0.9401`, full (`140 tok`) | `val=+1.780`, `IC50=60.3 µM`, `ΔG=-5.76 kcal/mol`, **`P=0.488`** |
| **Streptavidin + D-Biotin** | `chai1 --affinity` | **10.46 s** (**1.21 s**) | `ipTM=0.9857`, `pLDDT=96.74` | `val=+0.192`, `IC50=1.56 µM`, `ΔG=-7.92 kcal/mol`, **`P=0.841`** |
| **Streptavidin + D-Biotin** | `esmfold2 --affinity` | **9.46 s** (**1.24 s**) | `ipTM=0.9824`, `pLDDT=96.31` | `val=+0.235`, `IC50=1.72 µM`, `ΔG=-7.86 kcal/mol`, **`P=0.842`** |
| **Streptavidin + D-Biotin** | `protenix2 --affinity` | **9.15 s** (**1.21 s**) | full (`143 tok`, zero MSA) | `val=+0.175`, `IC50=1.50 µM`, `ΔG=-7.94 kcal/mol`, **`P=0.856`** |
| **CA-II (260 aa) + Acetazolamide** | `boltz2 --affinity` | **13.49 s** (**2.40 s**) | `lig_ipTM=0.9633`, cropped `212/273 tok` | `val=-0.766`, `IC50=171 nM`, `ΔG=-9.23 kcal/mol`, **`P=0.982`** |
| **CA-II (260 aa) + Acetazolamide** | `protenix2 --affinity` | **19.26 s** (**4.10 s**) | cropped `213/273 tok` (zero MSA) | `val=-0.226`, `IC50=594 nM`, `ΔG=-8.49 kcal/mol`, **`P=0.966`** |
| **Drew-Dickerson B-DNA 12-bp duplex** | `boltz2` (`--dna ...`) | **13.3 s** | `pLDDT=98.29`, `score=0.8760` | 12/12 Watson-Crick `C1'-C1'` mean **`10.53 Å`** (ideal ~10.6 Å) |
| **U1A Protein + U1 snRNA Hairpin** | `boltz2` (`--rna ...`) | **19.9 s** | `pLDDT=87.48`, `pTM=0.7972`, `ipTM=0.6978` | 82 protein–RNA interface atoms `< 4 Å` |

## 2. Experimental Crystal / NMR Folding (M5 Ultra, `--bf16 --steps 200 --seed 42`)

| Target | Len | Mode | **ESMFold2 Cα RMSD (TM)** | **AlphaFold 2 Cα RMSD (TM)** | **Boltz-2 Cα RMSD (TM)** | **BioEmu2 Cα RMSD (TM)** | **SF2-3B Cα RMSD (TM)** |
|---|---:|---|---:|---:|---:|---:|---:|
| `1L2Y` (Trp-cage) | 20 | zero MSA | **0.70 Å** (`pLDDT=89.8`, **0.85 s**) | **0.61 Å** (`pLDDT=88.4`, **1.0 s**) | **0.55 Å (0.527)** (13.2 s) | **0.30 Å (0.765)** (14.5 s); eq 5-sample `0.58–1.94 Å` | 0.67 Å (0.485) (41.0 s) |
| `6MRR` (de novo NTF2) | 68 | zero MSA | **1.18 Å (0.934)** (`pLDDT=81.2`, **1.0 s**) | **1.89 Å (0.857)** (`pLDDT=85.1`, **0.83 s**); multimer **1.84 Å** | **0.46 Å (0.978)** (15.3 s) | **1.61 Å (0.912)** (16.8 s) | **0.32 Å (0.988)** (44.5 s) |
| `2GB1` (Protein G) | 56 | zero MSA | **0.93 Å (0.885)** (`pLDDT=83.1`, **1.1 s**) | — | **1.00 Å (0.870)** (17.8 s) | 3.06 Å (0.627) (19.0 s) | **0.96 Å (0.876)** (47.8 s) |
| `1UBQ` (Ubiquitin) | 76 | zero MSA | — | — | **1.84 Å (0.937)** (15.5 s) | — | 1.96 Å (0.924) (30.2 s) |
| `1QYS` (Top7) | 91 | zero MSA | **2.95 Å (0.740)** (`pTM=0.809`, **1.2 s**) | — | 3.36 Å (0.692) (15.9 s) | — | **1.19 Å (0.919)** (29.7 s) |
| `1BRS` (Barnase–Barstar) | 195 | zero MSA (2 chains) | **0.59 Å (0.990)** (`ipTM=0.946`, **3.1 s**) | — | 15.50 Å (needs MSA) | — | **0.37 Å (0.995)** (35.8 s) |
| `5CAJ` + `5caj-a.a3m` | 261 | A3M MSA | — | **1.81 Å (0.962)** (`pLDDT=94.0`, `pTM=0.906`, **5.35 s**) | **1.66 Å (0.965)** (`pTM=0.912`, 35.8 s) | — | 1.79 Å (0.968, 155M, 11.3 s) |

## 3. Apple M5 Ultra Metal Throughput (`--bf16`)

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

## 4. Metal 4 TensorOps MPP & Boltz-2 v5 vs `colabfold-metal` (`6891dfd`, INT8)

### Kernel Microbenchmarks (`zfold --device metal --bench-kernels`, median GPU µs)

- **BF16 GEMM (`bfloat×bfloat → float`)**: `[256×2560]×[6912×2560]^T`: `1110.8 → 110.9 µs` (**`81.7 TFLOP/s`**); `[512×2560]×[2560×2560]^T`: `386.1 → 93.0 µs` (**`72.2 TFLOP/s`**); `[256×2560]×[2560×2560]^T`: `227.1 → 65.6 µs` (`51.1 TFLOP/s`). Pairformer tall-skinny tiles: `[56644×128]×[512×128]^T`: `345.6 → 132.2 µs` (`64×64`, **`2.61×`**); `[147456×128]×[256×128]^T`: `484.6 → 285.8 µs` (**`1.70×`**); `[147456×128]×[128×128]^T`: `251.1 → 190.7 µs` (**`1.32×`**).
- **Zero-SMEM Register-Only `TriAttn v3` (`H=4, D=32`)**: `T=128`: `265.0 (msl) → 104.4 (v3 qkvg) →` **`31.3 µs`** (`16×64`, **`8.47×` vs MSL**); `T=238`: `1630.5 → 633.6 →` **`121.7 µs`** (`16×64`, **`13.40×` vs MSL**; `32×32` gated at `T >= 320`); `T=384`: `5893.3 → 2330.5 →` **`441.0 µs`** (`32×32`, **`13.36×` vs MSL**).
- **Fused Register `SwiGLU GEMM`**: `M=56644 K=128 H=512`: `357.8 →` **`153.5 µs` (`2.33×`)**; `M=147456 K=128 H=512`: `998.1 →` **`387.4 µs` (`2.58×`)**.
- **Batched TriMul (`C=128`) & Fused v4**: `T=128`: `151.1 → 41.0 µs` (`mpp_bf16`), full v4 **`89.7 µs`**; `T=238`: full v4 **`297.5 µs`**; `T=384`: full v4 **`788.4 µs`**.
- **MPP BF16 `sdpa_pair_bias_gated` (`H=16, D=32`)**: `T=128`: `39.3 → 29.2 µs` (`1.34×`); `T=238`: `66.4 → 46.4 µs` (`1.43×`); `T=384`: `104.7 → 70.0 µs` (`1.50×`).
- **SDPA FlashAttention-2**: `L=256 H=40 D=64`: `1237.7 → 64.3 µs` (`msl_fa2`, `19.2×`) / **`58.2 µs`** (`mpp_bf16_fa2`, **`21.3×`**); `L=512 H=16 D=64`: `2285.5 → 99.6 / 95.2 µs` (**`24.0×`**); `L=256 H=20 D=128`: `1326.7 → 92.1 µs` (`14.4×`); `L=512 H=20 D=128`: `4604.3 → 315.2 / 217.7 µs` (**`21.1×`**).

### Real-Model A/B vs `--no-mpp` & `colabfold-metal` (`cf-af3` `6891dfd`, INT8)

- **E1-600M** (`126 res`, bf16): `76 → 41 ms` (**`1.85×`**).
- **ESMC-6B** (`126 res` / `252 res`, bf16): `294 → 178 ms` (**`1.65×`**) / `626 → 243 ms` infer+save (**`2.58×`**; `L=504` vs `--no-mpp`: `591 → 336 ms`, **`1.76×`**). Embedding parity: `pooled cos=0.999999` (`rel_L2=1.0–1.2e-3`), `single cos=0.999993` (`rel_L2=3.7e-3`).
- **SimpleFold2-155M** (`126 res`, 20 steps, bf16): sample `211 → 90 ms` (**`2.34×`**).
- **Boltz-2 FP32 exact** (`64 res`, `r=1, steps=5`): `Trunk 148 → 133 ms`, `Diffusion 83 → 73 ms`, **`0.000000e+00 Å`** raw RMSD (`1.45e-13 Å` Kabsch) and `0.000000e+00` mean `|ΔpLDDT|` vs `--no-mpp`.
- **Boltz-2 (`r=3`, BF16 MPP v5 + warm `WeightCache` vs uncached & `cf-af3` INT8)**:

| Target | `zfold` v5 Uncached (Trunk / Diff / Conf / Compute) | **`zfold` v5 + Warm Cache** (Load / Compute / Total) | `cf-af3` `6891dfd` INT8 (Load / Trunk / Diff / Conf / Total) | Comparison & Parity |
|---|---:|---:|---:|---|
| **`1UBQ`** (`L=76, 200 steps`) | `157 / 1233 / 9 / 1407 ms` (wall `1.64 s`) | `17 / 1473 /` **`1490 ms`** (`real 1.53 s`) | `138 / 135.1 / 1427.4 / 8.9 / 1714 ms` | **`1.15×` faster** total (Diff **`1.16×`**); `pLDDT=90.36, pTM=0.8937` vs `cf-af3` `50.09 / 0.3537`; `0.0326 Å` vs `--no-mpp` |
| **`GFP`** (`L=238, 50 steps`) | `591 / 416 / 50 / 1096 ms` (wall `1.34 s`) | `17 / 1185 /` **`1202 ms`** (`real 1.25 s`) | `137 / 594.5 / 520.2 / 31.1 / 1308 ms` | **`1.09×` faster** total (Diff **`1.25×`**); `pLDDT=75.09, pTM=0.8650` vs `cf-af3` `39.38 / 0.1431`; `0.1766 Å` vs v2 |
| **`L=384`** (`50 steps`) | `1459 / 468 / 127 / 2139 ms` (wall `2.38 s`) | `17 / 2225 /` **`2242 ms`** (`real 2.30 s`) | `147 / 1436.6 / 543.4 / 83.0 / 2271 ms` | **`1.013×` faster** total (Diff **`1.16×`**); `pLDDT=63.12, pTM=0.3023` vs `cf-af3` `41.04 / 0.1814` |

- **Caveats**: `zfold` uses **BF16 weights** whereas `cf-af3` uses INT8 weights. Confidence remains slightly slower at `L=238/384` (`50 vs 31 ms`, `127 vs 83 ms`). On the synthetic zero-MSA `L=384` concatenation (`GFP+UBQ+UBQ70`), `v5` lands in the same low-confidence basin as `--no-mpp` (`pLDDT=63.12, pTM=0.3023` vs `63.93 / 0.3191`). `cf-af3`'s `core/gemm_tensor.metal` uses the same `get_left_input_cooperative_tensor` + `Q.load(mQ)` pattern on `half` that caused corruption on Apple Metal 4 in our `D=48` kernel, which is a plausible contributor to its lower single-sequence `pLDDT`/`pTM`, though we did not patch `cf-af3` to verify that directly.

## 5. Cross-Model Warm `WeightCache` Speedups (M5 Ultra, `ReleaseFast`)

Compared against warm-OS-cache `ZFOLD_NO_WEIGHT_CACHE=1` baseline; **18/18** cold & warm `.cif` comparisons are exact `0.000000e+00 Å` / `0.000000e+00` `|ΔB|`:

| Model & Precision (Target) | Uncached Load → Warm Load | Uncached Wall → **Warm Wall** | Speedup | Cache Size |
|---|---|---|---:|---:|
| **ESMFold2 + ESMC-6B Q8** (`1UBQ`) | `2414 →` **`75 ms`** | `2.95 →` **`0.95 s`** (cold SSD `7.91 s`) | **`3.11×`** | `6.7G + 196M` |
| **Chai-1 + ESM2-3B Q8** (`1UBQ, 20s`) | `3303 →` **`434 ms`** | `3.98 →` **`1.07 s`** | **`3.72×`** | `3.0G + 340M` |
| **SimpleFold2-155M Q8** (`1UBQ, 20s`) | `471+1537+274 →` **`11+66+5 ms`** | `2.67 →` **`0.96 s`** | **`2.78×`** | `686M + 256M` (reuses `ESMC-6B Q8`) |
| **Boltz-2 + Affinity BF16** (`1L2Y+Asp, r=1, 10s`) | `234 →` **`23 ms`** (aff `14 → 11 ms`) | `0.51 →` **`0.36 s`** | **`1.42×`** | `1.5G + 28M` |
| **BioEmu2 BF16** (`1L2Y, 10s`) | `174 →` **`17 ms`** | `0.48 →` **`0.36 s`** | **`1.33×`** | `1.1G` |
| **Protenix-2 BF16** (`1UBQ, 20s`) | `192 →` **`30 ms`** | `0.79 →` **`0.67 s`** | **`1.18×`** | `889M` |
| **AlphaFold 3 BF16** (`1UBQ, 20s`) | `100 →` **`11 ms`** | `0.57 →` **`0.51 s`** | **`1.12×`** | `703M` |
| **AlphaFold 2 BF16** (`1UBQ`) | `49 →` **`11 ms`** | `0.38 →` **`0.34 s`** | **`1.12×`** | `179M` |
| **OpenFold BF16** (`1UBQ`) | `47 →` **`10 ms`** | `0.37 →` **`0.33 s`** | **`1.12×`** | `178M` |

## 6. Fused INT8 (`--q8`) & INT4 (`--q4`) Quantization (M5 Ultra)

| Model & Target | BF16 VRAM | **Q8 VRAM** | **Q8 vs BF16 Cα RMSD** | **Q4 VRAM** | **Q4 vs BF16 Cα RMSD** | Notes |
|---|---:|---:|---:|---:|---:|---|
| **ESMFold2 + ESMC-6B** (`6MRR`) | 12,441 MiB | **7,000 MiB** | **`0.054 Å`** (`pLDDT 81.16`) | **3,891 MiB** | **`0.635 Å`** (`pLDDT 79.56`) | **3.2× less VRAM**, trunk `472 → 366 ms`, wall `2.00 s` |
| **Chai-1 + ESM2-3B** (`6MRR`, 50 steps) | 6,000 MiB | **3,376 MiB** | **`0.052 Å`** (`pLDDT 72.43`) | **1,877 MiB** | `2.200 Å` (`pLDDT 68.87`) | **3.2× less VRAM**, wall `3.69 → 2.19 s` |
| **Boltz-2** (`6MRR`, 50 steps) | 965 MiB | **543 MiB** | **`0.066 Å`** (`pLDDT 95.05`) | **302 MiB** | **`0.226 Å`** (`pLDDT 94.77`) | Pre-quantized disk: `2.03 GB → 742 MB (Q8) / 518 MB (Q4)` |
| **Boltz-2 + Strep/Biotin + `--affinity`** | 993 MiB | **571 MiB** | **`0.034 Å`** (`lig_ipTM 0.973`) | **331 MiB** | `2.359 Å` (`lig_ipTM 0.962`) | Q8 affinity `0.132 / P=0.862` vs BF16 `0.140 / P=0.854` |
| **AlphaFold 2** (`6MRR`) | 176 MiB | **100 MiB** | **`0.015 Å`** (`pLDDT 85.05`) | 56 MiB | `3.335 Å` | Q8 is lossless (`0.41 s` total); use Q8 for AF2 |
| **OpenFold** (`1UBQ`, zero MSA) | 176 MiB | **100 MiB** | `pLDDT 74.02` (`1.98 Å` core vs Boltz-2) | — | — | `380 ms` fold in 99.9 MiB VRAM |
| **AlphaFold 3** (`1UBQ`, 200 steps) | 702 MiB | **396 MiB** | **`0.625 Å`** (`pLDDT 87.34`, `3.80 s`) | **222 MiB** | **`0.702 Å`** (`pLDDT 86.59`, `3.70 s`) | Core(1–70) vs Boltz-2: BF16 `0.321 Å` (`r=9: 0.282 Å`) |
| **SimpleFold2-155M + E1/ESMC-6B** (`GCN4`, 50 steps) | 13,674 MiB | **7,747 MiB** | `pLDDT 88.9` (`C2 fit 0.34 Å`) | — | — | **1.8× less VRAM**, `365 ms` sampling |

## 7. PATCHR++, RGI, ShellFold++, Screening, & Server Latency (M5 Ultra)

### PATCHR++ 8-Residue Missing-Loop Inpainting (`1UBQ` `res 33–40` deleted)

| Model & Precision | Core Template Drift | Rebuilt Loop Cα RMSD (`33–40`) | Junction C–N Err (pre → post) | Max Chain C–N Err | Quality |
|---|---:|---:|---:|---:|---|
| **Boltz-2** (BF16, 100 steps) | **`0.0000 Å`** | **`0.125 Å`** | `0.055 → 0.000 Å` | `0.027 Å` | `pLDDT 91.22, pTM 0.891` |
| **Chai-1** (INT8 `--q8`, 100 steps) | **`0.0000 Å`** | **`0.225 Å`** | `0.006 → 0.000 Å` | `0.027 Å` | `pLDDT 90.84, pTM 0.913` |
| **BioEmu2** (`structure`, INT8 `--q8`) | **`0.0000 Å`** | **`0.278 Å`** | `0.012 → 0.000 Å` | `0.027 Å` | `3.49 s` total |
| **Protenix-2** (BF16, 100 steps) | **`0.0000 Å`** | **`0.305 Å`** | `0.005 → 0.000 Å` | `0.027 Å` | `3.00 s` total |
| **SimpleFold2-155M** (BF16, 100 steps, `res 30–39` 10-aa) | **`0.0000 Å`** | **`0.382 Å`** | `0.023 → 0.000 Å` | `0.034 Å` | `902 ms` sample, full RMSD `0.158 Å` |
| **ESMFold2** (INT8 `--q8`) | **`0.0000 Å`** | **`0.502 Å`** | `0.024 → 0.000 Å` | `0.285 Å` | `pLDDT 81.09, 2.40 s` |
| **Composed Strep+Biotin** (`--inpaint` + `--restraints` + `--affinity`) | **`0.0000 Å`** | **`0.125 Å`** (`res 45–50`) | `0.028 → 0.000 Å` | `0.027 Å` | `lig_ipTM 0.970, ΔG -7.93 kcal/mol` |

- **RGI Distance Steering** (`CA(8)–CA(48)`: `15.864 → 24.000 Å`): Boltz-2 `23.999 Å` (`err 0.001 Å`, `pLDDT 91.20`), Protenix-2 `24.000 Å` (`err 0.000 Å`), Chai-1 Q8 `23.994 Å` (`err 0.006 Å`, `pLDDT 90.71`), ESMFold2 Q8 `23.992 Å` (`err 0.008 Å`, `pLDDT 81.66`).
- **Direct `--input-structure strep_biotin.cif --smiles <BIOTIN> --affinity`**: `pred_value = 0.1884`, `ΔG = -7.93 kcal/mol`, `P(binder) = 0.8332` in **`1.26 s`** (zero diffusion).

### ShellFold++ Symmetric Assemblies

| Assembly Target | Symmetry & Size | Model & Precision | Fit RMSD | Clashes | Connected (`weakest`) | Shell Radius | Confidence | Wall Time |
|---|---|---|---:|---:|---:|---:|---|---:|
| **Lumazine Synthase** (`1HQK`) | `I` (60-mer, 9,240 aa, 70,560 atoms) | ESMFold2 `--q8` | **`0.21 Å`** | **`0.0%`** | Yes (`27`) | `68.0 ± 9.7 Å` | `pLDDT 92.53, pTM 0.926, ipTM 0.910` | **`33.91 s`** |
| **MS2 Coat Protein** (`2MS2`) | `I` Caspar–Klug `T=3` (180-mer, 23,220 aa, 173,520 atoms) | ESMFold2 `--q8` | `8.65 Å` | **`0.0%`** | — | `141.5 ± 7.5 Å` | `pLDDT 79.13` | **`18.30 s`** |
| **HBV Core Protein** (`1QGT`) | `I` Caspar–Klug `T=4` (240-mer, 35,760 aa, 284,160 atoms) | ESMFold2 `--q8` | `8.02 Å` | `23.5%` | — | `123.7 ± 11.8 Å` | `pLDDT 82.58` | **`22.43 s`** |
| **Human H-Ferritin** (`2FHA`) | `O` (24-mer, 4,248 aa, 34,824 atoms) | ESMFold2 `--q8` | `8.42 Å` | `2.8%` | Yes (`138`) | `56.3 ± 6.4 Å` | `pLDDT 72.16` | **`27.74 s`** |
| **E. coli Dps** (`1DPS`) | `T` (12-mer, 2,004 aa, 15,768 atoms) | ESMFold2 `--q8` | `2.83 Å` | `2.4%` | Yes (`201`) | `34.4 ± 6.8 Å` | `pLDDT 77.46, pTM 0.523` | **`27.19 s`** |
| **Streptavidin** (`--symmetry auto`) | Auto → `D2` (4-mer, 512 aa, 3,788 atoms) | ESMFold2 `--q8` | **`0.31 Å`** | **`0.0%`** | Yes (`57`) | `21.4 ± 6.2 Å` | `pLDDT 89.28, pTM 0.936, ipTM 0.930` | **`11.97 s`** |
| **Streptavidin + 4× Biotin** | `D2` + Ligand (4-mer, 508 aa, 3,820 atoms) | Boltz-2 `--bf16` | **`0.16 Å`** | **`0.0%`** | Yes (`97`) | `20.9 ± 5.9 Å` | `pLDDT 76.01, pTM 0.639, ipTM 0.587` | **`36.57 s`** |
| **GCN4 Leucine Zipper** | `C2` (2-mer, 66 aa, 558 atoms) | SimpleFold2-155M `--q8` | **`0.34 Å`** | **`0.0%`** | Yes (`137`) | `5.4 ± 1.9 Å` | Round-1 SymmetryGlue | **`2.64 s`** |

### Fixed-Target Batch Screening (`--screen` & `--genfree`)

| Screening Benchmark | Mode & Model | Weight Load (1×) | Throughput / Candidate | Top Ranked Result |
|---|---|---:|---:|---|
| **Streptavidin × 8 Ligands** (`--genfree`, `recycles=0`) | Boltz-GenFree `--bf16` | `1.68 s` (`993 MiB`) | **`0.32 s / ligand`** (~3.1 lig/s) | `#1 desthiobiotin`, `#2 iminobiotin` (`4.29 s` total) |
| **Streptavidin × 8 Ligands** (`--genfree --recycles 3`) | Boltz-GenFree `--bf16` | `1.71 s` (`993 MiB`) | **`1.04 s / ligand`** | `#1 biotin` (`val=0.462, P=0.878, ΔG=-7.55 kcal/mol`, `10.05 s`) |
| **MDM2 × 4 Peptides** (FASTA PPI) | ESMFold2 `--q8` | `7.24 s` (`7.0 GiB`) | **`0.73 s / complex`** | `#1 PMI_superbinder` (`ipTM 0.940, pLDDT 92.0`) vs `polyG` (`0.126`) |
| **GCN4 × 3 Peptides** (FASTA PPI) | SimpleFold2-155M `--q8 --confidence` | `2.69 s` | **`0.63 s / complex`** | `ipTM 0.698, ipSAE 0.376, pDockQ2 0.831, LIS 0.696` (`4.64 s`) |
| **Streptavidin × Mixed** (`smiles`+`protein`+`dna`) | Boltz-2 `--bf16 --steps 50 --affinity` | `1.68 s` (`993 MiB`) | **`2.36 s / complex`** | `#1 biotin` (`ipTM 0.974, ΔG=-7.71`), `#2 Strep-tag II` (`ipTM 0.892, pLDDT 90.3`) |

### Resident Server Steady-State Latency (`--serve` / `--serve-http`)

Verified bit-exact `0.000000e+00 Å` raw RMSD and `0.000000e+00` `mean|ΔB|` vs CLI for `boltz2`:

| Mode & Model (Target) | Req #1 (incl. 1× GPU page-wire) | **Req #2+ (steady-state)** | Notes |
|---|---:|---:|---|
| **`--serve` Boltz-2 BF16** (`1UBQ, r=3, 50s`) | `656.7 ms` | **`467.4 ms`** | Preload `41 ms [cache hit]`; `1.84×` faster than warm-cache CLI |
| **`--serve` Boltz-2 BF16 + Affinity** (`1L2Y+Asp, r=1, 10s`) | — | **`149.0 ms`** | Preload `1 ms`; `dG=-7.790 kcal/mol`, `P=0.1883` |
| **`--serve-http` ESMFold2 + ESMC-6B Q8** (`1UBQ`) | `2331.2 ms` | **`383.0 ms`** | 6.2B params in `0.38 s/seq` (`2.48×` faster than warm CLI, `7.7×` vs warm-OS uncached) |
| **`--serve-http` ESMC-6B Q8 Embed** (`1UBQ, 2560-d`) | — | **`97.0 ms`** | Reuses resident `esmc` slot shared with `esmfold2` |
| **`--serve-http` OpenFold Q8** (`1UBQ, return_cif=true`) | `449.7 ms` | **`437.3 ms`** | Returns `40.3 KB` inline mmCIF JSON |

## 8. Cross-Platform CPU Backend (M5 Ultra, 30 CPU Threads, `ReleaseFast`)

CPU optimization before vs after (`opt_nc vs base` RMSD `3.4e-4 – 4.4e-4 Å`, `cached vs uncached` bit-exact `0.000000e+00 Å`):

| Model & Target (CPU) | Before `real` (Load / Trunk / Diff+Conf) | After Uncached `real` | **After + CPU Cache `real`** | Speedup |
|---|---:|---:|---:|---:|
| **AlphaFold 3 Q4** (`1UBQ, r=1, 10s`) | `3.77 s` (`293 / 1497 / 1970 ms`) | `2.72 s` | **`2.46 s`** (`8 / 1094 / 1355 ms`) | **`1.53×`** |
| **Boltz-2 BF16** (`1UBQ, r=1, 10s`) | `4.41 s` (`197 / 1919 / 2129+118 ms`) | `3.12 s` | **`2.92 s`** (`20 / 1360 / 1424+90 ms`) | **`1.51×`** |
| **OpenFold BF16** (`1UBQ, r=1`) | `1.73 s` (`39 / 1682 ms`) | `1.65 s` | **`1.38 s`** (`11 / 1362 ms`) | **`1.25×`** |
| **Boltz-2 Q8** (`1L2Y, r=1, 20s`) | `3.11 s` (`338 / 810 / 1882+48 ms`) | `2.93 s` | **`2.62 s`** (`18 / 576 / 1976+37 ms`) | **`1.19×`** |

| Model & Target (M5 Ultra, 30 CPU threads) | Precision | Metal Wall | **CPU Wall** | **CPU vs Metal Parity** |
|---|---|---:|---:|---|
| **OpenFold** (`1L2Y, r=1`) | FP32 / Q8 | `0.60 s` | **`0.97 s`** (`876 ms` fold) | FP32 raw Cα RMSD **`0.00022 Å`**, Q8 `dRMSD 0.0040 Å` |
| **E1-600M** (`1UBQ`, `--embed-only`) | Q8 | `0.20 s` | **`0.42 s`** (`274 ms` infer) | `single cos = 0.999989`, `pooled cos = 0.999997` |
| **SimpleFold2-155M** (`1L2Y`, 50 steps) | Q8 | `8.01 s` (cold) | **`4.04 s`** (`E1 113ms + ESMC-6B 627ms + SF2 1.55s`) | Exact flow parity |
| **SimpleFold2-155M** (`1UBQ`, 50 steps) | Q8 | `2.40 s` | **`6.67 s`** (`E1 274ms + ESMC-6B 1.83s + SF2 2.82s`) | `dRMSD = 0.0119 Å` |
| **Boltz-2** (`1L2Y, r=1`, 50 steps) | Q8 | `2.63 s` | **`5.90 s`** (`trunk 828ms + diff 4.73s + conf 46ms`) | `dRMSD = 0.0201 Å`, `pLDDT 89.61 vs 89.57` |
| **AlphaFold 3** (`1L2Y, r=1`, 50 steps) | Q4 (`222 MiB`) | `1.46 s` | **`5.53 s`** (`trunk 648ms + diff 4.66s`) | `dRMSD = 0.0302 Å`, `pLDDT 93.45 vs 93.41` |

## 9. NVIDIA RTX 5080 CUDA (`sm_120`, WSL2, cuBLAS + Tensor Core FA-2)

### `nsys profile` — Boltz-2 `L=262` (`r=1, steps=5`)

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

### `L=262` Before vs After (`3 recycles, 50 steps`, RTX 5080 vs M5 Ultra)

| Model & Precision | RTX 5080 Before | **RTX 5080 After** | Speedup (wall / trunk) | M5 Ultra Metal | Accuracy (After vs Before / Metal) |
|---|---:|---:|---:|---:|---|
| **Boltz-2 `L=262` BF16** | `13.41 s` | **`3.69 s`** (`trunk 2132 ms, diff 652 ms, conf 220 ms`) | **3.6× / 4.6×** | `5.60 s` | **`1.52× faster than M5 Ultra`**; `pLDDT=38.42 vs 38.35 / 38.28`, `pTM=0.4011 vs 0.3985 / 0.3993` |
| **Boltz-2 `L=262` Q8** | `15.35 s` | **`5.49 s`** (`trunk 2160 ms, diff 983 ms, conf 212 ms`) | **2.8× / 4.7×** | — | `543.7 MiB` (-44%), `pLDDT=38.71, pTM=0.4052` |
| **Boltz-2 `L=262` Q4** | `16.45 s` | **`4.67 s`** (`trunk 2158 ms, diff 873 ms, conf 217 ms`) | **3.5× / 5.0×** | — | `302.5 MiB` (-69%), `pLDDT=34.62, pTM=0.3268` |
| **AF2 `L=262` BF16** | `8.38 s` | **`2.41 s`** (`fold 2223 ms`) | **3.5× / 3.7×** | — | `176.7 MiB`, `pLDDT=35.07 vs 34.99`, `pTM=0.2766 vs 0.2744` |
| **AF3 `L=262` BF16** | `10.22 s` | **`2.93 s`** (`trunk 1730 ms, diff+conf 732 ms`) | **3.5× / 4.4×** | — | `701.6 MiB`, `pLDDT=46.19 vs 46.32`, `pTM=0.3786 vs 0.3807` |

### All 9 Folding Models — Post-Opt RTX 5080 CUDA vs M5 Ultra Metal (`1UBQ` / `1L2Y`)

| Model & Target | **RTX 5080 CUDA (After)** | **M5 Ultra Metal** | Notes / Parity |
|---|---|---|---|
| **ESMFold2** `1UBQ` BF16 (`12,441.3 MiB`) | **`3.88 s`** (`load 3297 ms, trunk 259 ms, diff+conf 182 ms`) | — | Fits in 16 GB VRAM (`pLDDT=82.08, pTM=0.7689`) |
| **ESMFold2** `1UBQ` Q8 (`6,999.9 MiB`) | **`8.13 s`** (`load 7449 ms, trunk 327 ms, diff+conf 200 ms`) | `load 1565 ms, trunk 406 ms, diff+conf 137 ms` | `ΔpLDDT=0.00, ΔpTM=0.0002`; trunk **1.24× faster** |
| **ESMFold2** `1UBQ` Q4 (`3,890.6 MiB`) | **`5.01 s`** (`load 4384 ms, trunk 302 ms, diff+conf 184 ms`) | `load 1514 ms, trunk 512 ms, diff+conf 122 ms` | `ΔpLDDT=0.09, ΔpTM=0.0010`; trunk **1.70× faster** |
| **Chai-1** `1UBQ` BF16 (`5,999.7 MiB`, 50s) | **`3.25 s`** (`load 2193 ms, trunk 238 ms, diff+conf 749 ms`) | `2.51 s` (`load 908 ms, trunk 517 ms, diff+conf 1069 ms`) | `ΔpLDDT=0.02, ΔpTM=0.0000`; trunk **2.17× / diff 1.43× faster** |
| **Chai-1** `1UBQ` Q8 (`3,376.2 MiB`, 50s) | **`6.69 s`** (`load 5673 ms, trunk 295 ms, diff+conf 683 ms`) | `2.56 s` (`load 941 ms, trunk 525 ms, diff+conf 1074 ms`) | `ΔpLDDT=0.00, ΔpTM=0.0001`; compute **1.64× faster** |
| **Chai-1** `1L2Y + Aspirin` BF16 (50s) | **`3.17 s`** (`trunk 232 ms, diff+conf 684 ms`) | — | `pLDDT=94.17, pTM=0.7418, ipTM=0.5118, PB 10/10` |
| **SimpleFold2-155M** `1UBQ` Q8 (`7,747.2 MiB`, 50s) | **`8.58 s`** (`E1 971 ms, ESMC-6B 6773 ms, SF2 634 ms`) | `E1 201 ms, ESMC-6B 1669 ms, SF2 440 ms` | `Core(1–70) dRMSD=0.125 Å` (`Full=0.218 Å`) |
| **AF2** `1UBQ` BF16 (`176.7 MiB`) | **`0.51 s`** (`fold 294 ms`) | `0.47 s` | Pre-opt `0.76 s` → **1.5× faster** (9950X 32T CPU: `75.65 s`) |
| **OpenFold** `1UBQ` BF16 (`176.2 MiB`) | **`0.60 s`** (`fold 424 ms`) | `0.41 s` | Pre-opt `0.74 s` → **1.2× faster** |
| **Boltz-2** `1UBQ` BF16 (`965.6 MiB`, 50s) | **`1.49 s`** (`trunk 387 ms, diff 483 ms, conf 29 ms`) | `1.62 s` | Pre-opt `2.37 s` → **1.6× faster** (`1.09×` faster than M5 Ultra; 9950X CPU: `200.97 s`) |
| **Boltz-2** `1UBQ` Q8 (`543.7 MiB`, 50s) | **`3.33 s`** (`trunk 441 ms, diff 735 ms, conf 30 ms`) | `1.78 s` | Pre-opt `4.63 s` → **1.4× faster** |
| **Boltz-2 + Aspirin + Aff** `1L2Y` (50s) | **`1.67 s`** (`trunk 378 ms, diff 571 ms, aff 41 ms`) | `1.14 s` | `dG=-7.70, P=0.1909, PB 10/10` vs M5 Ultra `-7.68, 0.1911` |
| **AF3** `1UBQ` BF16 (`701.6 MiB`, 50s) | **`1.37 s`** (`trunk 371 ms, diff+conf 521 ms`) | `1.24 s` | Pre-opt `1.86 s` → **1.4× faster** (`pLDDT=90.11 vs 90.10`) |
| **AF3 + RNA** `1L2Y` (50s) | **`1.24 s`** (`trunk 233 ms, diff+conf 564 ms`) | `1.07 s` | `pLDDT=74.79, pTM=0.4603, ipTM=0.2956` vs `73.89, 0.4533, 0.2763` |
| **Protenix-2** `1UBQ` BF16 (`885.2 MiB`, 50s) | **`1.95 s`** (`trunk 358 ms, diff+conf 775 ms`) | `1.67 s` | Pre-opt `2.53 s` → **1.3× faster** (`pLDDT=68.45 vs 68.75`) |
| **BioEmu2** `1L2Y` BF16 (`973.4 MiB`, 50s) | **`1.88 s`** (`trunk 227 ms, diff 700 ms`) | `1.29 s` | `diff` **2.1× faster** than pre-opt |

*CUDA caveats*: On-the-fly CPU quantization + synchronous `cuMemcpyHtoD` currently dominates cold-start `load` time for Q8/Q4 on WSL2. `SimpleFold2-Confidence` weights were not synced to WSL2 during this run, so `SimpleFold2-155M` parity was verified via Cα distance RMSD against M5 Ultra. CUDA unit/parity tests (`zig build test -Dtarget=x86_64-linux-gnu`) pass on RTX 5080 (`40/43` pass, `3` Metal skip).
