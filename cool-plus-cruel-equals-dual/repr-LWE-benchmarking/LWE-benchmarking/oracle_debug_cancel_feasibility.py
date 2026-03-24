#!/usr/bin/env python3
"""
Oracle-only diagnostic: cancellation feasibility in train/reduced space.

Computes (per seed):
  - score_uniform = q/sqrt(12)
  - score_true_full_orig (should be ~sigma)
  - score_true_cruel_only_train (typically ~uniform; shows why Stage-1 is non-separating)
  - score_true_after_cancel_noncruel_train (NEW)

Where:
  - noncruel indices are (Ichill ∪ Icool) from varcut.json
  - b_cancel = (train_b - train_A @ s_true_noncruel) mod q
  - score_true_after_cancel_noncruel_train = std(center(train_A @ s_true_cruel - b_cancel, q))

Thesis cleanliness:
  - writes outputs under runs/<exp_id>/ccc_stepF/oracle_debug/
  - uses TRUE secret; never use for real attack tables.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def _center_mod_q(x: np.ndarray, q: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.int64)
    return (x + q // 2) % q - q // 2


def _std_centered(err_mod_q: np.ndarray, q: int) -> float:
    return float(np.std(_center_mod_q(err_mod_q, q).astype(np.float64)))


def _sum_A_cols_bits(A: np.ndarray, idxs: List[int], bits01: np.ndarray) -> np.ndarray:
    if not idxs:
        return np.zeros((int(A.shape[0]),), dtype=np.int64)
    idxs_arr = np.asarray(idxs, dtype=int)
    on = idxs_arr[np.asarray(bits01[idxs_arr] != 0, dtype=bool)]
    if on.size == 0:
        return np.zeros((int(A.shape[0]),), dtype=np.int64)
    return np.asarray(A[:, on], dtype=np.int64).sum(axis=1)


def _parse_seeds(seeds: str, secret_dir: Path, h: int) -> List[int]:
    s = str(seeds).strip().lower()
    if s in ("all", "*"):
        out = []
        for p in sorted(secret_dir.glob(f"secret_{h}_*.npy")):
            try:
                out.append(int(p.stem.split("_")[-1]))
            except Exception:
                continue
        return sorted(set(out))
    parts = [x.strip() for x in str(seeds).split(",") if x.strip()]
    return [int(x) for x in parts] if parts else []


def main() -> None:
    ap = argparse.ArgumentParser(description="Oracle cancellation feasibility diagnostics (train/reduced space).")
    ap.add_argument("--exp_dir", required=True, help="runs/<exp_id> root (materialized)")
    ap.add_argument("--secret_dir", required=True, help=".../group*/binary_secrets_h{h}_{h}")
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--seeds", default="all")
    ap.add_argument("--out_subdir", default="ccc_stepF/oracle_debug", help="Subdir under exp_dir for oracle outputs")
    ap.add_argument("--tag", default=None, help="Optional tag appended to output filename")
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir).expanduser().resolve()
    secret_dir = Path(args.secret_dir).expanduser().resolve()
    if not exp_dir.is_dir():
        raise SystemExit(f"--exp_dir not found: {exp_dir}")
    if not secret_dir.is_dir():
        raise SystemExit(f"--secret_dir not found: {secret_dir}")
    if exp_dir not in secret_dir.parents:
        raise SystemExit(f"--secret_dir must be under --exp_dir ({secret_dir} not under {exp_dir})")

    h = int(args.h)
    sample_dir = secret_dir.parent
    params = json.loads((secret_dir / "params.json").read_text())
    q = int(params.get("q") or params.get("Q") or 0)
    if q <= 0:
        raise SystemExit(f"Could not infer q from {secret_dir}/params.json")
    sigma = float(params.get("sigma") or params.get("SIGMA") or float("nan"))

    varcut = json.loads((sample_dir / "varcut.json").read_text())
    if varcut.get("index_space") != "train_A_profile":
        raise SystemExit(f"varcut.index_space mismatch: {varcut.get('index_space')}")
    Icruel = list(map(int, varcut.get("Icruel", [])))
    Ichill = list(map(int, varcut.get("Ichill", [])))
    Icool = list(map(int, varcut.get("Icool", [])))
    Inoncruel = sorted(set(Ichill + Icool))

    trainA = np.load(sample_dir / "train_A.npy", mmap_mode="r")
    origA = np.load(sample_dir / "orig_A.npy").astype(np.int64)

    seeds = _parse_seeds(str(args.seeds), secret_dir, h)
    if not seeds:
        raise SystemExit(f"No seeds found for h={h} under {secret_dir}")

    out_dir = exp_dir / str(args.out_subdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tag = str(args.tag or "").strip()
    tag = ("_" + tag) if tag else ""
    out_path = out_dir / f"cancel_feasibility_h{h}_seed{seeds[0]}-{seeds[-1]}{tag}.json"

    std_uniform = float(q / math.sqrt(12.0))

    per_seed: List[Dict[str, Any]] = []
    for seed in seeds:
        seed = int(seed)
        s_true = np.load(secret_dir / f"secret_{h}_{seed}.npy").astype(np.int64).reshape(-1)
        b_train = np.load(secret_dir / f"train_b_{h}_{seed}.npy").astype(np.int64).reshape(-1)
        b_orig = np.load(secret_dir / f"orig_b_{h}_{seed}.npy").astype(np.int64).reshape(-1)

        bits01 = (s_true != 0).astype(np.int64)
        s_cruel = np.zeros_like(bits01)
        s_noncruel = np.zeros_like(bits01)
        if Icruel:
            s_cruel[np.asarray(Icruel, dtype=int)] = bits01[np.asarray(Icruel, dtype=int)]
        if Inoncruel:
            s_noncruel[np.asarray(Inoncruel, dtype=int)] = bits01[np.asarray(Inoncruel, dtype=int)]

        w_true_cruel = int(np.sum(s_cruel != 0))
        w_true_noncruel = int(np.sum(s_noncruel != 0))

        # Full orig-space score (should be ~sigma)
        score_true_full_orig = _std_centered((origA @ bits01 - b_orig) % q, q)

        # Train-space scores (using same semantics as Stage-1 scorer)
        As_cruel = _sum_A_cols_bits(trainA, Icruel, s_cruel)
        As_noncruel = _sum_A_cols_bits(trainA, Inoncruel, s_noncruel)
        As_full = As_cruel + As_noncruel

        score_true_cruel_only_train = _std_centered((As_cruel - b_train) % q, q)
        score_true_full_train = _std_centered((As_full - b_train) % q, q)

        # NEW: cancel non-cruel contribution then score cruel-only against that b_cancel
        b_cancel = (b_train - As_noncruel) % q
        score_true_after_cancel_noncruel_train = _std_centered((As_cruel - b_cancel) % q, q)

        per_seed.append(
            {
                "seed": seed,
                "Icruel_len": int(len(Icruel)),
                "Inoncruel_len": int(len(Inoncruel)),
                "w_true_cruel": w_true_cruel,
                "w_true_noncruel": w_true_noncruel,
                "score_uniform_q_over_sqrt12": std_uniform,
                "score_true_full_orig": float(score_true_full_orig),
                "score_true_cruel_only_train": float(score_true_cruel_only_train),
                "score_true_after_cancel_noncruel_train": float(score_true_after_cancel_noncruel_train),
                # Cross-check: after-cancel should equal full train score (up to float noise)
                "score_true_full_train": float(score_true_full_train),
                "delta_after_cancel_minus_full_train": float(score_true_after_cancel_noncruel_train - score_true_full_train),
            }
        )

    out = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "exp_dir": str(exp_dir),
        "secret_dir": str(secret_dir),
        "sample_dir": str(sample_dir),
        "h": int(h),
        "seeds": seeds,
        "q": int(q),
        "sigma": float(sigma) if sigma == sigma else None,
        "std_uniform_q_over_sqrt12": std_uniform,
        "varcut_sizes": varcut.get("sizes"),
        "Icruel_len": int(len(Icruel)),
        "Ichill_len": int(len(Ichill)),
        "Icool_len": int(len(Icool)),
        "per_seed": per_seed,
    }

    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote: {out_path}")
    for r in per_seed:
        print(
            f"seed={r['seed']} w_cruel={r['w_true_cruel']} w_noncruel={r['w_true_noncruel']} "
            f"cruel_only_train={r['score_true_cruel_only_train']:.3f} "
            f"after_cancel_noncruel_train={r['score_true_after_cancel_noncruel_train']:.3f} "
            f"full_orig={r['score_true_full_orig']:.3f}"
        )


if __name__ == "__main__":
    main()


