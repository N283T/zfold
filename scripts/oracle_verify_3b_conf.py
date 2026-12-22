#!/usr/bin/env python3
"""Verify SimpleFold2-3B and SimpleFold2-Confidence (pLDDT, pTM, ipTM, gPDE) against official Apple MLX."""

import argparse
import os
import re
import subprocess
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from simplefold2.confidence.mlx.scorer import MLXConfidenceScorer
from simplefold2.data.build import build_structure
from simplefold2.data.featurize import featurize, model_inputs
from simplefold2.data.query import load_queries
from simplefold2.model.build import load_config
from simplefold2.model.mlx.build import build_architecture, load_weights
from simplefold2.model.mlx.plm.e1 import load_e1
from simplefold2.model.mlx.plm.esmc import load_esmc
from simplefold2.model.mlx.processor import batch_to_mlx, pooling_tables
from simplefold2.model.mlx.sampler import build_sampler


def parse_cif_coords_and_bf(path: Path):
    coords, bfs = [], []
    for line in path.read_text().splitlines():
        if line.startswith("ATOM "):
            parts = line.split()
            coords.append([float(parts[10]), float(parts[11]), float(parts[12])])
            bfs.append(float(parts[14]))
    return np.array(coords, dtype=np.float32), np.array(bfs, dtype=np.float32)


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    P = P - P.mean(axis=0)
    Q = Q - Q.mean(axis=0)
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return float(np.sqrt(np.mean(np.sum((P @ R.T - Q) ** 2, axis=1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="NLYIQWLKDGGPSSGRPPPS")
    ap.add_argument("--zfold", default="./zig-out/bin/zfold")
    ap.add_argument("--cache-dir", default=os.path.expanduser("~/.cache/simplefold2"))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bf16", action="store_true")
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

        # 1. Run zfold (SimpleFold2-3B + Confidence Head!) and capture PLMs + structure + pLDDT B-factors
        plm_dir = td / "plm"
        plm_dir.mkdir()
        vel0_path = td / "vel0.bin"
        zfold_cif = td / "zfold_3b.cif"

        gen = torch.Generator().manual_seed(args.seed)
        noises = [torch.randn((1, n_atoms, 3), generator=gen, dtype=torch.float32).numpy() for _ in range(args.steps + 1)]
        noise_path = td / "noise.bin"
        np.concatenate(noises, axis=0).astype(np.float32).tofile(noise_path)

        cmd = [
            args.zfold, "--sequence", seq, "-o", str(zfold_cif),
            "--model", "3b", "--confidence",
            "--steps", str(args.steps), "--seed", str(args.seed),
            "--dump-plm", str(plm_dir), "--noise-bin", str(noise_path),
            "--dump-vel0", str(vel0_path), "--cache-dir", str(cache),
        ]
        if args.bf16:
            cmd.append("--bf16")
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(res.stderr)

        zfold_coords, zfold_plddt = parse_cif_coords_and_bf(zfold_cif)
        vel0_got = np.fromfile(vel0_path, dtype=np.float32).reshape(n_atoms, 3)
        e1_z = np.fromfile(plm_dir / "e1.bin", dtype=np.float32).reshape(n_tokens, 31, 1280)
        esmc_z = np.fromfile(plm_dir / "esmc.bin", dtype=np.float32).reshape(n_tokens, 81, 2560)

        # 2. Official MLX SimpleFold2-3B using same PLMs & noise stream
        print("=== Official MLX SimpleFold2-3B ===")
        sf2_dir = cache / "simplefold2_3b"
        cfg = load_config(sf2_dir / "config.yaml")
        w_dtype = mx.bfloat16 if args.bf16 else mx.float32
        arch = load_weights(build_architecture(cfg), sf2_dir, w_dtype)

        batch = dict(inp)
        batch["coords"] = batch["coords"].float() / 16.0
        batch["ref_pos"] = batch["ref_pos"].float() / 5.0
        batch["token_chiral_feats"] = torch.zeros(n_tokens, 4, dtype=torch.float32)
        batch["esm_layers"] = [torch.from_numpy(e1_z[None]), torch.from_numpy(esmc_z[None])]
        mlx_batch = batch_to_mlx(batch)
        mlx_batch["atom_pad_mask"] = mx.ones((1, n_atoms), dtype=mx.bool_)
        mlx_batch.update(pooling_tables(inp["atom_to_token_map"], n_tokens))

        step_i = [0]
        vel0_ref = [None]
        orig_call = arch.__call__
        def wrapped(noised_pos, t, feats, latent=None, self_cond_pos=None):
            out = orig_call(noised_pos, t, feats, latent=latent, self_cond_pos=self_cond_pos)
            if step_i[0] == 0:
                vel0_ref[0] = np.array(out["predict_velocity"])[0]
            step_i[0] += 1
            return out

        sampler = build_sampler(num_timesteps=args.steps, compile=False, progress=False, **cfg["sampler"])
        sampler.setup(arch)
        sampler.model_fn = wrapped
        ni = [0]
        def noise_fn(shape):
            arr = noises[ni[0]]
            ni[0] += 1
            return mx.array(arr)
        out = sampler.sample(noise_fn((1, n_atoms, 3)), mlx_batch, noise_fn)
        mlx_coords = np.array(out["denoised_coords"])[0]
        mlx_coords = (mlx_coords - mlx_coords.mean(axis=0, keepdims=True)) * 16.0
        del arch
        mx.clear_cache()

        v_diff = np.abs(vel0_ref[0] - vel0_got)
        v_rel = float(np.linalg.norm(v_diff) / (np.linalg.norm(vel0_ref[0]) + 1e-12))
        v_cos = float(np.dot(vel0_ref[0].ravel(), vel0_got.ravel()) / (np.linalg.norm(vel0_ref[0]) * np.linalg.norm(vel0_got) + 1e-12))
        rmsd = kabsch_rmsd(mlx_coords, zfold_coords)
        print(f"[SF2-3B step-0 velocity vs MLX] rel_L2={v_rel:.3e} cos={v_cos:.7f}")
        print(f"[SF2-3B {args.steps}-step Kabsch all-atom RMSD vs MLX] {rmsd:.5f} Å")

        # 3. Official MLX SimpleFold2-Confidence scoring the EXACT same zfold_coords!
        print("=== Official MLX SimpleFold2-Confidence ===")
        from simplefold2.confidence.head import distance_bin_index
        from simplefold2.confidence.metrics import calculate_ptm, compute_gpde
        from simplefold2.confidence.scorer import _position_in_token

        conf_dir = cache / "simplefold2_confidence"
        conf_cfg = load_config(conf_dir / "config.yaml")
        c_arch = load_weights(build_architecture(conf_cfg), conf_dir, w_dtype)
        from simplefold2.model.build import instantiate
        from simplefold2.model.mlx.build import MLX_TARGETS
        c_head = load_weights(instantiate(conf_cfg["confidence"]["head"], MLX_TARGETS), conf_dir, files=["confidence.safetensors"])

        batch2 = dict(inp)
        batch2["coords"] = batch2["coords"].float() / 16.0
        batch2["ref_pos"] = batch2["ref_pos"].float() / 5.0
        batch2["token_chiral_feats"] = torch.zeros(n_tokens, 4, dtype=torch.float32)
        batch2["esm_layers"] = [torch.from_numpy(e1_z[None]), torch.from_numpy(esmc_z[None])]
        mb2 = batch_to_mlx(batch2)
        mb2["atom_pad_mask"] = mx.ones((1, n_atoms), dtype=mx.bool_)
        mb2.update(pooling_tables(inp["atom_to_token_map"], n_tokens))

        x_t = torch.from_numpy(zfold_coords)
        c_out = c_arch(mx.array((x_t / 16.0)[None].numpy()), mx.ones((1,)), mb2)
        rep_oh = torch.nn.functional.one_hot(inp["token_rep_atom_idxs"].long(), num_classes=n_atoms).float()[None]
        bins = distance_bin_index(x_t[None], rep_oh, torch.from_numpy(np.array(c_head.distance_bins)))
        head_feats = {
            "atom_to_token_map": mx.array(inp["atom_to_token_map"].numpy().astype(np.int32)),
            "atom_to_tokatom_idx": mx.array(_position_in_token(inp["atom_to_token_map"]).numpy().astype(np.int32)),
            **{k: mb2[k] for k in ("residue_index", "entity_id", "asym_id", "sym_id")},
        }
        conf = c_head(c_out["latent"], c_out["flow_latent"], mx.array(bins.numpy().astype(np.int32)), head_feats)
        mx.eval(conf)

        plddt_ref = np.array(conf["plddt"])[0] * 100.0
        pae_prob = torch.softmax(torch.from_numpy(np.array(conf["pae_logits"])), dim=-1)
        has_frame = torch.ones(n_tokens, dtype=torch.bool)
        ptm_ref = float(calculate_ptm(pae_prob, has_frame)[0])
        gpde_ref, _, _ = compute_gpde(torch.from_numpy(np.array(conf["pde_logits"])), torch.from_numpy(np.array(conf["distogram_logits"])))
        gpde_ref = float(gpde_ref[0])

        pl_diff = np.abs(plddt_ref - zfold_plddt)
        print(f"[Confidence pLDDT vs MLX] mean_ref={plddt_ref.mean():.2f} mean_zig={zfold_plddt.mean():.2f} max_abs={pl_diff.max():.3f} rmse={np.sqrt(np.mean(pl_diff**2)):.3f}")
        print(f"[Confidence pTM/gPDE MLX] pTM={ptm_ref:.4f} gPDE={gpde_ref:.2f}")


if __name__ == "__main__":
    main()
