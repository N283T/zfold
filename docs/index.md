# zfold Documentation

> **Status: Alpha / Active Development.** CLI flags, cache formats, and internal Zig APIs may change between commits.

`zfold` is a standalone multi-model biomolecular structure prediction and equilibrium ensemble engine written in pure **Zig 0.17.1** with native **Apple Metal GPU** (MSL 3.1 + Metal 4 TensorOps MPP), **NVIDIA CUDA GPU** (runtime `dlopen` + NVRTC + cuBLAS + inline-PTX Tensor Core FA-2), and **cross-platform multi-threaded SIMD CPU** backends.

## Contents

- [Models & Parity](models.md) — All 9 folding models + 3 standalone PLMs, flags, architectures, and stage-by-stage FP32 oracle parity.
- [Compute Backends & Caching](backends.md) — Metal 4 MPP, CUDA/NVRTC/cuBLAS/FA-2, SIMD/AMX CPU, fused Q8/Q4 quantization, and zero-copy `WeightCache`.
- [Features & CLI Recipes](features.md) — YAML/AF3-JSON input, templates, cyclic/covalent bonds, pocket conditioning, PATCHR++, RGI, ShellFold++, `--screen` / `--genfree`, consensus ensembles, ipSAE, PoseBusters, embeddings, and `--serve` / `--serve-http`.
- [Benchmarks](benchmarks.md) — Verified Apple M5 Ultra (Metal & CPU) and NVIDIA RTX 5080 (CUDA) throughput, accuracy, quantization, and server latency tables, plus honest caveats.
- [Weights & Licenses](weights-and-licenses.md) — Checkpoint setup, export scripts, cache environment variables, and upstream model licensing & attribution.

## Quick Links

- [README](../README.md)
- [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)
- [LICENSE](../LICENSE)
