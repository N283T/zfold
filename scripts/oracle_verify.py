#!/usr/bin/env python3
"""Stage-by-stage tensor & structure parity verifier: zfold (Zig+Metal) vs official SimpleFold2 (MLX)."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from simplefold2.data.build import build_structure
from simplefold2.data.featurize import featurize, model_inputs
from simplefold2.data.query import load_queries
from simplefold2.model.build import load_config
from simplefold2.model.mlx.build import build_architecture, load_weights
from simplefold2.model.mlx.plm.e1 import load_e1
from simplefold2.model.mlx.plm.esmc import load_esmc
from simplefold2.model.mlx.processor import batch_to_mlx, pooling_tables
from simplefold2.model.mlx.sampler import build_sampler


def compare(name: str, ref: np.ndarray, got: np.ndarray):
    ref = ref.astype(np.float64)
    got = got.astype(np.float64)
    assert ref.shape == got.shape, f"{name}: shape mismatch {ref.shape} vs {got.shape}"
    diff = np.abs(ref - got)
    max_abs = float(diff.max())
    rmse = float(np.sqrt(np.mean(diff**2)))
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(ref) + 1e-12))
    cos = float(np.dot(ref.ravel(), got.ravel()) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
    print(f"[{name}] shape={ref.shape} max_abs={max_abs:.3e} rmse={rmse:.3e} rel_L2={rel_l2:.3e} cos={cos:.7f}")
    return max_abs, rel_l2


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    P = P - P.mean(axis=0)
    Q = Q - Q.mean(axis=0)
    H = P.T @ Q
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, np.sign(d)])
    R = Vt.T @ D @ U.T
    P_rot = P @ R.T
    return float(np.sqrt(np.mean(np.sum((P_rot - Q) ** 2, axis=1))))


def parse_cif_coords(path: Path) -> np.ndarray:
    coords = []
    for line in path.read_text().splitlines():
        if line.startswith("ATOM "):
            parts = line.split()
            coords.append([float(parts[10]), float(parts[11]), float(parts[12])])
    return np.array(coords, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="NLYIQWLKDGGPSSGRPPPS", help="Protein sequence (default: 1L2Y Trp-cage)")
    ap.add_argument("--zfold", default="./zig-out/bin/zfold")
    ap.add_argument("--cache-dir", default=os.path.expanduser("~/.cache/simplefold2"))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--cpu-sf2", action="store_true", help="Run MLX SF2-155M on IEEE fp32 CPU (bypasses M5 GPU TF32 matmul)")
    ap.add_argument("--skip-esmc", action="store_true", help="Test SF2-155M with synthetic ESMC states (before ESMC download finishes)")
    args = ap.parse_args()

    cache = Path(args.cache_dir)
    seq = args.seq

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fa = td / "target.fasta"
        fa.write_text(f">A|protein\n{seq}\n")
        q = load_queries(fa)[0]
        built = build_structure(q)
        data = featurize(built)
        inp = model_inputs(data)
        n_tokens = int(inp["restype"].shape[0])
        n_atoms = int(inp["coords"].shape[1])

        # 1. Official MLX E1-600M
        print("=== Stage 1: E1-600M ===")
        from E1.batch_preparer import E1BatchPreparer
        e1_model = load_e1(str(cache / "e1-600m"))
        prep = E1BatchPreparer(device=torch.device("cpu"))
        enc = prep.get_batch_kwargs([seq])
        q_pos = np.arange(2, 2 + len(seq), dtype=np.int32)[None, :]
        e1_states = e1_model(
            enc["input_ids"].numpy(),
            enc["within_seq_position_ids"].numpy(),
            enc["global_position_ids"].numpy(),
            enc["sequence_ids"].numpy(),
            gather=q_pos,
        )
        e1_ref = np.array(mx.stack(e1_states, axis=2))[0]  # (L, 31, 1280)
        del e1_model
        mx.clear_cache()

        # 2. Official MLX ESMC-6B (or synthetic if --skip-esmc)
        if args.skip_esmc:
            print("=== Stage 2: ESMC-6B (SYNTHETIC mode) ===")
            rng = np.random.default_rng(123)
            esmc_ref = rng.standard_normal((n_tokens, 81, 2560)).astype(np.float32) * 0.5
        else:
            print("=== Stage 2: ESMC-6B ===")
            from esm.tokenization import get_esmc_model_tokenizers
            from esm.utils.encoding import tokenize_sequence
            esmc_model = load_esmc(str(cache / "esmc-6b"))
            tok = get_esmc_model_tokenizers()
            ids = tokenize_sequence(seq, tok, add_special_tokens=True)[None, :]
            hidden, final = esmc_model(ids.numpy(), tok.pad_token_id)
            h_np = np.array(hidden)[:, 0, 1:-1, :]  # (80, L, 2560)
            f_np = np.array(final)[0, 1:-1, :]      # (L, 2560)
            esmc_ref = np.concatenate([np.transpose(h_np, (1, 0, 2)), f_np[:, None, :]], axis=1)  # (L, 81, 2560)
            del esmc_model
            mx.clear_cache()

        # 3. Official MLX SimpleFold2-155M with recorded Gaussian noise stream
        print(f"=== Stage 3: SimpleFold2-155M ({args.steps} steps, seed={args.seed}, cpu={args.cpu_sf2}) ===")
        if args.cpu_sf2:
            mx.set_default_device(mx.cpu)
        sf2_dir = cache / "simplefold2_155m"
        cfg = load_config(sf2_dir / "config.yaml")
        w_dtype = mx.bfloat16 if args.bf16 else mx.float32
        arch = load_weights(build_architecture(cfg), sf2_dir, w_dtype)

        batch = dict(inp)
        batch["coords"] = batch["coords"].float() / 16.0
        batch["ref_pos"] = batch["ref_pos"].float() / 5.0
        batch["token_chiral_feats"] = torch.zeros(n_tokens, 4, dtype=torch.float32)
        batch["esm_layers"] = [
            torch.from_numpy(e1_ref[None, ...]),
            torch.from_numpy(esmc_ref[None, ...]),
        ]
        mlx_batch = batch_to_mlx(batch)
        mlx_batch["atom_pad_mask"] = mx.ones((1, n_atoms), dtype=mx.bool_)
        mlx_batch.update(pooling_tables(inp["atom_to_token_map"], n_tokens))

        # Generate deterministic noise stream [steps + 1, n_atoms, 3]
        gen = torch.Generator().manual_seed(args.seed)
        noises = [torch.randn((1, n_atoms, 3), generator=gen, dtype=torch.float32).numpy() for _ in range(args.steps + 1)]
        noise_arr = np.concatenate(noises, axis=0).astype(np.float32)  # (steps+1, N, 3)
        noise_path = td / "noise.bin"
        noise_arr.tofile(noise_path)

        # Capture step-0 velocity and full sampled coords from MLX
        step_counter = [0]
        vel0_ref = [None]
        orig_call = arch.__call__

        def wrapped_call(noised_pos, t, feats, latent=None, self_cond_pos=None):
            out = orig_call(noised_pos, t, feats, latent=latent, self_cond_pos=self_cond_pos)
            if step_counter[0] == 0:
                vel0_ref[0] = np.array(out["predict_velocity"])[0]
            step_counter[0] += 1
            return out

        sampler = build_sampler(num_timesteps=args.steps, compile=False, progress=False, **cfg["sampler"])
        sampler.setup(arch)
        sampler.model_fn = wrapped_call
        noise_idx = [0]

        def noise_fn(shape):
            arr = noises[noise_idx[0]]
            noise_idx[0] += 1
            return mx.array(arr)

        out = sampler.sample(noise_fn((1, n_atoms, 3)), mlx_batch, noise_fn)
        mlx_coords = np.array(out["denoised_coords"])[0]
        mlx_coords = (mlx_coords - mlx_coords.mean(axis=0, keepdims=True)) * 16.0

        # 4. Run zfold (Zig + Metal)
        plm_dir = td / "plm"
        plm_dir.mkdir()
        vel0_path = td / "vel0.bin"
        zfold_cif = td / "zfold.cif"

        if args.skip_esmc:
            # First test SF2-155M directly with MLX's PLM embeddings
            e1_ref.astype(np.float32).tofile(plm_dir / "e1.bin")
            esmc_ref.astype(np.float32).tofile(plm_dir / "esmc.bin")
            cmd = [
                args.zfold, "--sequence", seq, "-o", str(zfold_cif),
                "--steps", str(args.steps), "--seed", str(args.seed),
                "--load-plm", str(plm_dir), "--noise-bin", str(noise_path),
                "--dump-vel0", str(vel0_path), "--cache-dir", str(cache),
            ]
            if args.bf16:
                cmd.append("--bf16")
            subprocess.run(cmd, check=True)
            vel0_got = np.fromfile(vel0_path, dtype=np.float32).reshape(n_atoms, 3)
            compare("SF2-155M step-0 velocity (Zig+Metal vs MLX)", vel0_ref[0], vel0_got)
            zfold_coords = parse_cif_coords(zfold_cif)
            rmsd = kabsch_rmsd(mlx_coords, zfold_coords)
            compare("SF2-155M final coords (raw)", mlx_coords, zfold_coords)
            print(f"[SF2-155M {args.steps}-step Kabsch all-atom RMSD vs MLX] {rmsd:.5f} Å")
        else:
            # Full end-to-end Zig+Metal run (E1 + ESMC + SF2) AND dump PLMs for stage-by-stage comparison!
            cmd = [
                args.zfold, "--sequence", seq, "-o", str(zfold_cif),
                "--steps", str(args.steps), "--seed", str(args.seed),
                "--dump-plm", str(plm_dir), "--noise-bin", str(noise_path),
                "--dump-vel0", str(vel0_path), "--cache-dir", str(cache),
            ]
            if args.bf16:
                cmd.append("--bf16")
            subprocess.run(cmd, check=True)
            e1_got = np.fromfile(plm_dir / "e1.bin", dtype=np.float32).reshape(n_tokens, 31, 1280)
            esmc_got = np.fromfile(plm_dir / "esmc.bin", dtype=np.float32).reshape(n_tokens, 81, 2560)
            vel0_got = np.fromfile(vel0_path, dtype=np.float32).reshape(n_atoms, 3)
            compare("E1-600M 31-layer states (Zig+Metal vs MLX)", e1_ref, e1_got)
            compare("ESMC-6B 81-layer states (Zig+Metal vs MLX)", esmc_ref, esmc_got)
            compare("SF2-155M step-0 velocity (Zig+Metal vs MLX)", vel0_ref[0], vel0_got)
            zfold_coords = parse_cif_coords(zfold_cif)
            rmsd = kabsch_rmsd(mlx_coords, zfold_coords)
            print(f"[END-TO-END {args.steps}-step Kabsch all-atom RMSD vs MLX] {rmsd:.5f} Å")


if __name__ == "__main__":
    main()
