#!/usr/bin/env python3
"""
Task-2 Step C correctness sanity: does the TRUE secret score like sigma?

For 1–2 random materialized items, verify:
  std(center((orig_A @ s_true - orig_b_true) % q, q)) ≈ sigma
and also <= 2*sigma (default "success" sanity threshold).

If this fails, it's almost always an IO / mapping bug (high severity).

Usage:
  python3 check_stepC_true_secret_score.py --exp_dir runs/<exp_id> --num_items 2
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def _center_mod_q(x: np.ndarray, q: int) -> np.ndarray:
    """
    Center mod q into (-q/2, q/2] for even q (matches our repo semantics).
    """
    y = np.asarray(x, dtype=np.int64) % int(q)
    half = int(q) // 2
    y = y.copy()
    y[y > half] -= int(q)
    return y


def _pick_existing_secret_pair(secret_dir: Path, *, h: int, seed_i: int) -> Tuple[Path, Path]:
    s_path = secret_dir / f"secret_{h}_{seed_i}.npy"
    b_path = secret_dir / f"orig_b_{h}_{seed_i}.npy"
    return s_path, b_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Check Step-C true-secret scoring sanity.")
    ap.add_argument("--exp_dir", required=True, help="Path to runs/<exp_id> (must contain INDEX.json)")
    ap.add_argument("--num_items", type=int, default=2, help="How many random items to check")
    ap.add_argument("--rng_seed", type=int, default=0, help="Deterministic RNG seed for sampling")
    ap.add_argument(
        "--sigma_tol",
        type=float,
        default=1.0,
        help="Absolute tolerance for |std - sigma| (in original units).",
    )
    ap.add_argument(
        "--success_mult",
        type=float,
        default=2.0,
        help="Also require std <= success_mult*sigma (sanity threshold).",
    )
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir).expanduser().resolve()
    idx_path = exp_dir / "INDEX.json"
    if not idx_path.exists():
        raise SystemExit(f"Missing INDEX.json at {idx_path}")
    index = _load_json(idx_path)

    fixed = index.get("fixed_params") or {}
    try:
        q = int(fixed.get("q"))
        sigma = float(fixed.get("sigma"))
    except Exception as exc:
        raise SystemExit(f"INDEX.json missing fixed_params.q/sigma: {exc}")

    items = index.get("items", [])
    if not isinstance(items, list) or not items:
        raise SystemExit("INDEX.json has no items[] to check")

    secret_seeds = int(index.get("secret_seeds", 1) or 1)
    if secret_seeds <= 0:
        secret_seeds = 1

    rng = random.Random(int(args.rng_seed))
    k = min(int(args.num_items), len(items))
    chosen = rng.sample(items, k=k)

    failures: List[str] = []

    print(f"exp_dir: {exp_dir}")
    print(f"Checking {k} item(s) with rng_seed={args.rng_seed}")
    print(f"q={q} sigma={sigma} success_threshold={args.success_mult}*sigma={args.success_mult*sigma:.3f}")
    print("")

    for it in chosen:
        n = int(it.get("n"))
        h = int(it.get("h"))
        g = int(it.get("group"))

        group_dir = Path(str(it.get("group_dir"))).resolve()
        secret_dir = Path(str(it.get("secret_dir"))).resolve()
        if not secret_dir.exists():
            # Fallback to conventional name if index is missing it.
            secret_type = str(fixed.get("secret_type", "binary"))
            secret_dir = group_dir / f"{secret_type}_secrets_h{h}_{h}"

        origA_path = group_dir / "orig_A.npy"
        if not origA_path.exists():
            failures.append(f"(n={n},h={h},g={g}) missing orig_A.npy at {origA_path}")
            continue

        seed_i = rng.randrange(secret_seeds)
        s_path, b_path = _pick_existing_secret_pair(secret_dir, h=h, seed_i=seed_i)
        if not s_path.exists() or not b_path.exists():
            failures.append(
                f"(n={n},h={h},g={g}) missing secret/orig_b for seed={seed_i}: {s_path.exists()=}, {b_path.exists()=}"
            )
            continue

        A = np.asarray(np.load(origA_path), dtype=np.int64)
        s = np.asarray(np.load(s_path), dtype=np.int64).reshape(-1)
        b = np.asarray(np.load(b_path), dtype=np.int64).reshape(-1)

        if A.shape[1] != s.shape[0]:
            failures.append(f"(n={n},h={h},g={g}) shape mismatch: orig_A {A.shape} vs secret {s.shape}")
            continue
        if A.shape[0] != b.shape[0]:
            failures.append(f"(n={n},h={h},g={g}) shape mismatch: orig_A rows {A.shape[0]} vs orig_b {b.shape[0]}")
            continue

        Ax = (A @ s) % q
        err = _center_mod_q((Ax - b) % q, q).astype(np.float64)
        std = float(err.std())

        ok_sigma = abs(std - sigma) <= float(args.sigma_tol)
        ok_success = std <= float(args.success_mult) * sigma

        print(f"- (n={n},h={h},g={g},seed={seed_i}) true_err_std={std:.4f} |std-sigma|={abs(std-sigma):.4f}")

        if not ok_sigma:
            failures.append(
                f"(n={n},h={h},g={g},seed={seed_i}) true_err_std={std:.4f} not within sigma_tol={args.sigma_tol} of sigma={sigma}"
            )
        if not ok_success:
            failures.append(
                f"(n={n},h={h},g={g},seed={seed_i}) true_err_std={std:.4f} exceeds {args.success_mult}*sigma={args.success_mult*sigma:.4f}"
            )

    print("")
    if failures:
        print("FAILED true-secret sanity:")
        for s in failures:
            print("-", s)
        raise SystemExit(1)
    print("OK: true-secret sanity passed for sampled items.")


if __name__ == "__main__":
    main()

