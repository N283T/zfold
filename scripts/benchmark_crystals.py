#!/usr/bin/env python3
"""Fold real experimental PDB/mmCIF structures with pure-Zig zfold and compute Ca RMSD & TM-score."""

import gzip
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

AA3 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}


def read_pdb_ca(path: Path, chains: list[str]):
    seqs = {c: [] for c in chains}
    coords = {c: [] for c in chains}
    seen = set()
    for line in path.read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
            alt = line[16]
            if alt not in (" ", "A"):
                continue
            ch = line[21]
            if ch not in seqs:
                continue
            rn = line[17:20].strip()
            if rn not in AA3:
                continue
            key = (ch, line[22:27].strip())
            if key in seen:
                continue
            seen.add(key)
            seqs[ch].append(AA3[rn])
            coords[ch].append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    seq_spec = ":".join("".join(seqs[c]) for c in chains)
    xyz = np.concatenate([np.array(coords[c], dtype=np.float64) for c in chains], axis=0)
    return seq_spec, xyz


def read_cif_ca(path: Path, chains: list[str]):
    opener = gzip.open if path.suffix == ".gz" else open
    cols = []
    rows = []
    in_atom = False
    with opener(path, "rt") as f:
        for line in f:
            s = line.strip()
            if s.startswith("_atom_site."):
                cols.append(s.split(".", 1)[1])
                in_atom = True
            elif in_atom:
                if s.startswith("ATOM "):
                    rows.append(s.split())
                elif s.startswith("#") or s.startswith("loop_") or s.startswith("_"):
                    if rows:
                        break
    idx = {name: i for i, name in enumerate(cols)}
    i_model = idx.get("pdbx_PDB_model_num")
    i_atom = idx["label_atom_id"]
    i_alt = idx["label_alt_id"]
    i_comp = idx["label_comp_id"]
    i_asym = idx.get("auth_asym_id", idx["label_asym_id"])
    i_seq = idx.get("label_seq_id", idx.get("auth_seq_id"))
    i_x, i_y, i_z = idx["Cartn_x"], idx["Cartn_y"], idx["Cartn_z"]

    seqs = {c: [] for c in chains}
    coords = {c: [] for c in chains}
    seen = set()
    for r in rows:
        if i_model is not None and r[i_model] != "1":
            continue
        if r[i_atom] != "CA":
            continue
        if r[i_alt] not in (".", "?", "A"):
            continue
        ch = r[i_asym]
        if ch not in seqs:
            continue
        rn = r[i_comp]
        if rn not in AA3:
            continue
        key = (ch, r[i_seq])
        if key in seen:
            continue
        seen.add(key)
        seqs[ch].append(AA3[rn])
        coords[ch].append([float(r[i_x]), float(r[i_y]), float(r[i_z])])
    seq_spec = ":".join("".join(seqs[c]) for c in chains)
    xyz = np.concatenate([np.array(coords[c], dtype=np.float64) for c in chains], axis=0)
    return seq_spec, xyz


def kabsch_metrics(pred: np.ndarray, ref: np.ndarray):
    assert pred.shape == ref.shape, f"shape mismatch {pred.shape} vs {ref.shape}"
    P = pred - pred.mean(axis=0)
    Q = ref - ref.mean(axis=0)
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    P_rot = P @ R.T
    d2 = np.sum((P_rot - Q) ** 2, axis=1)
    rmsd = float(np.sqrt(np.mean(d2)))
    L = len(ref)
    d0 = max(0.5, 1.24 * (max(L - 15, 1) ** (1.0 / 3.0)) - 1.8)
    tm = float(np.mean(1.0 / (1.0 + d2 / (d0 * d0))))
    return rmsd, tm


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="155m")
    ap.add_argument("--confidence", action="store_true")
    ap.add_argument("--num-samples", type=int, default=1)
    args = ap.parse_args()

    zfold = Path("./zig-out/bin/zfold")
    pdb_root = Path(os.path.expanduser(os.environ.get("ZFOLD_PDB_DIR", "~/pdb/data/structures/divided/mmCIF")))
    fix_root = Path(os.path.expanduser(os.environ.get("ZFOLD_FIXTURES_DIR", "./fixtures")))

    targets = [
        ("1L2Y (Trp-cage)", pdb_root / "l2/1l2y.cif.gz", ["A"], "cif"),
        ("2GB1 (Protein G)", pdb_root / "gb/2gb1.cif.gz", ["A"], "cif"),
        ("6MRR (de novo)", fix_root / "6mrr-crystal.pdb", ["A"], "pdb"),
        ("1UBQ (Ubiquitin)", pdb_root / "ub/1ubq.cif.gz", ["A"], "cif"),
        ("1QYS (Top7)", fix_root / "1qys-crystal.pdb", ["A"], "pdb"),
        ("1BRS (Barnase-Barstar)", fix_root / "1brs-crystal.pdb", ["C", "F"], "pdb"),
    ]

    model_label = "Boltz-2" if args.model == "boltz2" else f"SimpleFold2-{args.model}"
    print(f"Model: {model_label} (samples={args.num_samples}, confidence={args.confidence})")
    print(f"{'Target':<24} {'Len':>5} {'Chains':>6} {'Ca RMSD':>9} {'TM-score':>9} {'Wall (s)':>9}")
    print("-" * 68)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for name, path, chains, fmt in targets:
            if not path.exists():
                print(f"{name:<24} MISSING {path}")
                continue
            seq_spec, ref_ca = read_cif_ca(path, chains) if fmt == "cif" else read_pdb_ca(path, chains)
            out_cif = td / f"{name.split()[0].lower()}.cif"
            t0 = time.perf_counter()
            cmd = [
                str(zfold), "--sequence", seq_spec, "-o", str(out_cif),
                "--model", args.model, "--bf16", "--steps", "200", "--seed", "42",
                "--num-samples", str(args.num_samples), "--quiet",
            ]
            if args.confidence:
                cmd.append("--confidence")
            subprocess.run(cmd, check=True)
            dt = time.perf_counter() - t0
            out_chains = [chr(ord("A") + i) for i in range(len(chains))]
            _, pred_ca = read_cif_ca(out_cif, out_chains)
            rmsd, tm = kabsch_metrics(pred_ca, ref_ca)
            print(f"{name:<24} {len(ref_ca):>5} {len(chains):>6} {rmsd:>8.2f}A {tm:>9.4f} {dt:>8.2f}s", flush=True)


if __name__ == "__main__":
    main()
