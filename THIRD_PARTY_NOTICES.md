# Third-Party Notices

`zfold` itself is licensed under the [MIT License](LICENSE). It contains **no bundled pretrained model weights** and **no copied upstream source files**; all model architectures, kernels, featurizers, and utilities are implemented independently in Zig.

Users are solely responsible for obtaining model checkpoints from their official upstream sources and complying with each checkpoint's license and acceptable-use terms.

## Zig Dependency

| Dependency | Repository | License | Usage |
|---|---|---|---|
| **zchem** | [`N283T/zchem`](https://github.com/N283T/zchem) | MIT | Pure-Zig cheminformatics (SMILES parsing, ETKDGv3/UFF 3D conformers, molecular descriptors, aromaticity) |

## Upstream Model Architectures & Weights

Code licenses and pretrained weight licenses frequently differ. Commercial users in particular must verify the **weights** license below.

| Model | Upstream Source | Code License | Pretrained Weights License / Terms | Commercial Use (Weights) |
|---|---|---|---|---|
| **Apple SimpleFold2** (`155m`/`410m`/`850m`/`3b`, `ConfidenceHead`) | [`apple-aiml-research/ml-simplefold`](https://github.com/apple-aiml-research/ml-simplefold) / `apple/SimpleFold2` | MIT | **Apple Machine Learning Research Model License** | **No** (non-commercial research only) |
| **Boltz-2** (`boltz2_conf.ckpt`, `boltz2_aff.ckpt`) | [`jwohlwend/boltz`](https://github.com/jwohlwend/boltz) / `boltz-community/boltz-2` | MIT | MIT | Yes |
| **Microsoft BioEmu2** (`bioemu2-preview`) | [`microsoft/bioemu2`](https://github.com/microsoft/bioemu2) | MIT | MIT (subject to Microsoft acceptable-use / safety terms) | Yes (with terms) |
| **DeepMind AlphaFold 2** (`model_1_ptm`, `model_1_multimer_v3`) | [`google-deepmind/alphafold`](https://github.com/google-deepmind/alphafold) (safetensors via [`biofold-jl/alphafold2`](https://huggingface.co/biofold-jl/alphafold2)) | Apache 2.0 | **CC BY 4.0** (attribution required) | Yes (with attribution) |
| **OpenFold** (`finetuning_no_templ_ptm_1.pt`) | [`aqlaboratory/openfold`](https://github.com/aqlaboratory/openfold) | Apache 2.0 | Apache 2.0 | Yes |
| **DeepMind AlphaFold 3** (`af3.bin.zst`) | [`google-deepmind/alphafold3`](https://github.com/google-deepmind/alphafold3) | Apache 2.0 (originally CC BY-NC-SA 4.0) | **AlphaFold 3 Model Parameters Terms of Use** + Prohibited Use Policy (requires approval; no redistribution or distillation) | **No** (non-commercial only; commercial access via Google Cloud / Vertex AI) |
| **Biohub ESMFold2** (`ESMFold2-Experimental-Fast`) | [`biohub/ESMFold2-Experimental-Fast`](https://huggingface.co/biohub/ESMFold2-Experimental-Fast) | MIT | MIT + Biohub Acceptable Use Policy | Yes (with AUP) |
| **Biohub / EvolutionaryScale ESMC-6B** | [`biohub/ESMC-6B`](https://huggingface.co/biohub/ESMC-6B) | MIT | MIT on `biohub/ESMC-6B`; **note:** legacy EvolutionaryScale releases use the custom **EvolutionaryScale Cambrian Open License Agreement** | Verify exact checkpoint source |
| **Meta FAIR ESM2-3B** (`esm2_t36_3B_UR50D`) | [`facebookresearch/esm`](https://github.com/facebookresearch/esm) | MIT | MIT | Yes |
| **Profluent-Bio E1-600M** | [`Profluent-Bio/E1`](https://github.com/Profluent-Bio/E1) / [`Profluent-Bio/E1-600m`](https://huggingface.co/Profluent-Bio/E1-600m) | Apache 2.0 | **Profluent-E1 Clickthrough License Agreement** (mandatory attribution & notices) | Yes (with attribution & clickthrough terms) |
| **ByteDance Protenix-2** (`protenix_base_default_v2.0.0`) | [`bytedance/Protenix`](https://github.com/bytedance/Protenix) | Apache 2.0 | **Proprietary / Restricted** for Protenix-v2 checkpoints (Protenix-v1 weights were Apache 2.0) | **Verify upstream terms / written consent** |
| **Chai Discovery Chai-1** (`models_v2`) | [`chaidiscovery/chai-lab`](https://github.com/chaidiscovery/chai-lab) | Apache 2.0 | Apache 2.0 (since `v0.4.2`, Nov 2024; initial preprint weights were non-commercial) | Yes (for `v0.4.2+` weights) |

## Algorithmic & Tooling References

| Method / Module | Reference | License / Note |
|---|---|---|
| **PATCHR++** (`src/inpaint.zig`) | Template-Constrained Diffusion (TCD) + Local Refinement Diffusion (LRD) inspired by PATCHR | Independent pure-Zig implementation |
| **RGI** (`src/rgi.zig`) | [`cddlab/rgi_toolkit`](https://github.com/cddlab/rgi_toolkit) | MIT (restraint JSON DSL & guidance semantics; independent pure-Zig implementation) |
| **ShellFold++** (`src/shellfold.zig`) | Symmetry-guided macromolecular assembly inspired by Anthropic ShellFold & Caspar–Klug quasi-equivalence | Independent pure-Zig implementation |
| **Boltz-GenFree** (`--genfree`, `src/screen.zig`) | [`N283T/boltz-genfree`](https://github.com/N283T/boltz-genfree) | Structure-generation-free (`zero_distogram_features`) affinity screening method |
| **ipSAE / pDockQ2 / LIS** (`src/ipsae.zig`) | [`DunbrackLab/IPSAE`](https://github.com/DunbrackLab/IPSAE) (v4) | MIT (independent pure-Zig implementation) |
| **PoseBusters** (`src/posebusters.zig`) | [`maabuu/posebusters`](https://github.com/maabuu/posebusters) | BSD-3-Clause (independent zero-RDKit pure-Zig implementation using `zchem`) |
| **wwPDB Chemical Component Dictionary (CCD)** | [wwPDB CCD](https://www.wwpdb.org/data/ccd) | Public domain (CC0 1.0) |

## Disclaimer

This file is provided for informational convenience and does not constitute legal advice. Always inspect the official license files inside each upstream repository and Hugging Face model card before redistribution or commercial deployment.
