#!/usr/bin/env python3
"""
Oracle-only diagnostic: Stage-1 separation test (centered vs uncentered std).

We compute two score variants on train/reduced space:
  S_center = std(center((A@s - b) % q, q))
  S_uncent = std((A*s - b) % q)    # Cool&Cruel style (no centering)

Evaluate for:
  (1) s_true_full
  (2) s_true_cruel_only (truth on Icruel, zeros elsewhere)
  (3) s_zero
  (4) several s_rand_cruel_only with weight w_true_cruel on Icruel

We print mean/std of random baseline and deltas/ratios of (2) vs random.

Optionally, we also parse a multi-b candidate NPZ (with b_cruel_per_cand) and
confirm that b=w_true_cruel has candidates, and report best recall/hamming for that b.

Thesis cleanliness:
  - writes JSON under runs/<exp_id>/ccc_stepF/oracle_debug/
  - uses TRUE secret; never use for real attack tables.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _center_mod_q(x: np.ndarray, q: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.int64)
    return (x + q // 2) % q - q // 2


def _score_center(err_mod_q: np.ndarray, q: int) -> float:
    return float(np.std(_center_mod_q(err_mod_q, q).astype(np.float64)))


def _score_uncent(err_mod_q: np.ndarray) -> float:
    return float(np.std(np.asarray(err_mod_q, dtype=np.float64)))


def _sum_cols(A: np.ndarray, cols: np.ndarray) -> np.ndarray:
    if cols.size == 0:
        return np.zeros((int(A.shape[0]),), dtype=np.int64)
    return np.asarray(A[:, cols], dtype=np.int64).sum(axis=1)


def _infer_group_id(secret_dir: Path) -> Optional[int]:
    try:
        gd = secret_dir.parent
        if gd.name.startswith("group"):
            return int(gd.name.replace("group", ""))
    except Exception:
        return None
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Oracle Stage-1 separation diagnostics (centered vs uncentered std).")
    ap.add_argument("--exp_dir", required=True, help="runs/<exp_id> root (materialized)")
    ap.add_argument("--secret_dir", required=True, help=".../group*/binary_secrets_h{h}_{h}")
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument(
        "--cruel_dim",
        type=int,
        default=None,
        help="Restrict diagnostics to top-D indices of Icruel (varcut order). Default: full Icruel.",
    )
    ap.add_argument(
        "--score_mode",
        default="score_centered_min",
        choices=["score_centered_min", "score_uncentered_max"],
        help="Which Stage-1 objective we are diagnosing (controls separation summary sign).",
    )
    ap.add_argument("--n_rand", type=int, default=64, help="Number of random cruel-only baselines")
    ap.add_argument("--rng_seed", type=int, default=0, help="RNG seed for random baselines")
    ap.add_argument("--candidate_npz", default=None, help="Optional: multi-b candidate npz to summarize per-b (must include b_cruel_per_cand)")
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
    seed = int(args.seed)
    sample_dir = secret_dir.parent

    params = json.loads((secret_dir / "params.json").read_text())
    q = int(params.get("q") or params.get("Q") or 0)
    if q <= 0:
        raise SystemExit(f"Could not infer q from {secret_dir}/params.json")

    varcut = json.loads((sample_dir / "varcut.json").read_text())
    if varcut.get("index_space") != "train_A_profile":
        raise SystemExit(f"varcut.index_space mismatch: {varcut.get('index_space')}")
    Icruel_full = list(map(int, varcut.get("Icruel", [])))
    if not Icruel_full:
        raise SystemExit("Icruel is empty; cannot run Stage-1 separation diagnostics.")
    cruel_dim = None
    Icruel = list(Icruel_full)
    if args.cruel_dim is not None:
        cruel_dim = int(args.cruel_dim)
        cruel_dim = max(1, min(cruel_dim, len(Icruel_full)))
        Icruel = Icruel_full[:cruel_dim]

    # Load data
    A = np.load(sample_dir / "train_A.npy", mmap_mode="r")
    b = np.load(secret_dir / f"train_b_{h}_{seed}.npy").astype(np.int64).reshape(-1)
    s_true = np.load(secret_dir / f"secret_{h}_{seed}.npy").astype(np.int64).reshape(-1)
    if s_true.shape[0] != int(A.shape[1]):
        raise SystemExit(f"secret N={s_true.shape[0]} but train_A N={A.shape[1]}")
    if b.shape[0] != int(A.shape[0]):
        raise SystemExit(f"train_b m={b.shape[0]} but train_A m={A.shape[0]}")

    bits = (s_true != 0).astype(np.int64)
    Icr = np.asarray(Icruel, dtype=int)
    true_cruel_cols = Icr[np.asarray(bits[Icr] != 0, dtype=bool)]
    w_true_cruel = int(true_cruel_cols.size)

    # Preload A_cruel for fast random baselines (m x |Icruel|)
    A_cruel = np.asarray(A[:, Icr], dtype=np.int64)

    def eval_cols(cols: np.ndarray) -> Tuple[float, float]:
        As = _sum_cols(A, cols)
        err = (As - b) % q
        return _score_center(err, q), _score_uncent(err)

    # (1) s_true_full
    full_cols = np.where(bits != 0)[0].astype(int)
    s_full_center, s_full_uncent = eval_cols(full_cols)

    # (2) s_true_cruel_only
    if w_true_cruel:
        # Map true_cruel_cols (global indices) into column positions of A_cruel
        pos = np.searchsorted(Icr, true_cruel_cols)
        As_cruel_true = np.asarray(A_cruel[:, pos], dtype=np.int64).sum(axis=1)
    else:
        As_cruel_true = np.zeros((A.shape[0],), dtype=np.int64)
    err_cruel_true = (As_cruel_true - b) % q
    s_cruel_center = _score_center(err_cruel_true, q)
    s_cruel_uncent = _score_uncent(err_cruel_true)

    # (3) s_zero
    err_zero = (-b) % q
    s_zero_center = _score_center(err_zero, q)
    s_zero_uncent = _score_uncent(err_zero)

    # (4) random cruel-only with same weight
    rng = np.random.default_rng(int(args.rng_seed))
    rand_center: List[float] = []
    rand_uncent: List[float] = []
    n_rand = int(max(1, int(args.n_rand)))
    for _ in range(n_rand):
        if w_true_cruel == 0:
            As = np.zeros((A.shape[0],), dtype=np.int64)
        else:
            pick_pos = rng.choice(len(Icr), size=w_true_cruel, replace=False)
            As = np.asarray(A_cruel[:, pick_pos], dtype=np.int64).sum(axis=1)
        err = (As - b) % q
        rand_center.append(_score_center(err, q))
        rand_uncent.append(_score_uncent(err))

    def _mean_std(xs: List[float]) -> Tuple[Optional[float], Optional[float]]:
        if not xs:
            return None, None
        x = np.asarray(xs, dtype=np.float64)
        return float(np.mean(x)), float(np.std(x))

    m_c, s_c = _mean_std(rand_center)
    m_u, s_u = _mean_std(rand_uncent)

    # Optional: per-b candidate diagnostics
    per_b = None
    cand_summary = None
    if args.candidate_npz:
        cand_path = Path(str(args.candidate_npz)).expanduser().resolve()
        if not cand_path.exists():
            raise SystemExit(f"--candidate_npz not found: {cand_path}")
        pack = np.load(cand_path, allow_pickle=False)
        cands = np.asarray(pack["cands"])
        b_per = np.asarray(pack["b_cruel_per_cand"], dtype=int).reshape(-1) if "b_cruel_per_cand" in pack.files else None
        scores_red = np.asarray(pack["scores_red"], dtype=float).reshape(-1) if "scores_red" in pack.files else None
        if b_per is None:
            raise SystemExit(f"--candidate_npz must contain b_cruel_per_cand: {cand_path}")
        if cands.shape[0] != b_per.shape[0]:
            raise SystemExit(f"candidate_npz shape mismatch: cands {cands.shape} vs b_per {b_per.shape} at {cand_path}")

        true_bits_cruel = (bits[Icr] != 0)
        n_true = int(np.sum(true_bits_cruel))

        per_b = {}
        for i in range(int(cands.shape[0])):
            bval = int(b_per[i])
            pred = (np.asarray(cands[i], dtype=np.int64).reshape(-1)[Icr] != 0)
            ham = int(np.sum(pred != true_bits_cruel))
            rec = float(np.sum(pred & true_bits_cruel) / n_true) if n_true > 0 else None
            e = per_b.get(str(bval)) or {"b": bval, "n_cands": 0, "best_hamming": None, "best_recall": None, "exact_rank": None}
            e["n_cands"] = int(e["n_cands"]) + 1
            if e["best_hamming"] is None or ham < int(e["best_hamming"]):
                e["best_hamming"] = ham
            if rec is not None and (e["best_recall"] is None or rec > float(e["best_recall"])):
                e["best_recall"] = rec
            if ham == 0 and e["exact_rank"] is None:
                e["exact_rank"] = i + 1
            per_b[str(bval)] = e

        cand_summary = {
            "candidate_npz": str(cand_path),
            "B": int(cands.shape[0]),
            "b_values": sorted(set(int(x) for x in b_per.tolist())),
            "w_true_cruel": int(w_true_cruel),
            "per_b_at_w_true_cruel": per_b.get(str(int(w_true_cruel))),
            "scores_red_first5": [float(x) for x in (scores_red[:5].tolist() if scores_red is not None and len(scores_red) else [])],
        }

    # Separation summary for the chosen score_mode (stage-1 objective)
    score_mode = str(args.score_mode)
    if score_mode == "score_centered_min":
        true_score = float(s_cruel_center)
        rand_mean = m_c
        rand_std = s_c
        # smaller is better
        delta = (float(rand_mean) - true_score) if rand_mean is not None else None
        z = (delta / float(rand_std)) if (delta is not None and rand_std is not None and rand_std != 0.0) else None
        objective = "min std(center((A@s-b)%q, q))"
    elif score_mode == "score_uncentered_max":
        true_score = float(s_cruel_uncent)
        rand_mean = m_u
        rand_std = s_u
        # larger is better
        delta = (true_score - float(rand_mean)) if rand_mean is not None else None
        z = (delta / float(rand_std)) if (delta is not None and rand_std is not None and rand_std != 0.0) else None
        objective = "max std((A@s-b)%q)"
    else:
        raise SystemExit(f"Unknown --score_mode: {score_mode}")

    out_root = exp_dir / str(args.out_subdir)
    g = _infer_group_id(secret_dir)
    d_tag = "full" if cruel_dim is None else str(int(cruel_dim))
    tag = str(args.tag or "").strip()
    tag = ("_" + tag) if tag else ""
    report_dir = out_root / "stage1_separation" / f"n{int(A.shape[1])}_h{h}_g{g if g is not None else 'na'}_seed{seed}_D{d_tag}_{score_mode}{tag}"
    report_dir.mkdir(parents=True, exist_ok=True)
    out_path = report_dir / "stage1_separation_report.json"

    out: Dict[str, Any] = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "exp_dir": str(exp_dir),
        "secret_dir": str(secret_dir),
        "sample_dir": str(sample_dir),
        "h": int(h),
        "seed": int(seed),
        "q": int(q),
        "std_uniform_q_over_sqrt12": float(q / math.sqrt(12.0)),
        "score_mode": score_mode,
        "objective": objective,
        "cruel_dim": int(cruel_dim) if cruel_dim is not None else None,
        "Icruel_len": int(len(Icruel)),
        "Icruel_full_len": int(len(Icruel_full)),
        "w_true_cruel": int(w_true_cruel),
        "scores": {
            "s_true_full": {"S_center": float(s_full_center), "S_uncent": float(s_full_uncent)},
            "s_true_cruel_only": {"S_center": float(s_cruel_center), "S_uncent": float(s_cruel_uncent)},
            "s_zero": {"S_center": float(s_zero_center), "S_uncent": float(s_zero_uncent)},
        },
        "rand_baseline": {
            "n": int(len(rand_center)),
            "S_center_mean": m_c,
            "S_center_std": s_c,
            "S_uncent_mean": m_u,
            "S_uncent_std": s_u,
        },
        "separation_for_score_mode": {
            "score_mode": score_mode,
            "objective": objective,
            "true_score": float(true_score),
            "rand_mean": rand_mean,
            "rand_std": rand_std,
            "delta": delta,
            "z": z,
        },
        "comparison_true_cruel_only_vs_rand": {
            "S_center_delta": (float(s_cruel_center) - float(m_c)) if m_c is not None else None,
            "S_center_ratio": (float(s_cruel_center) / float(m_c)) if (m_c is not None and m_c != 0) else None,
            "S_uncent_delta": (float(s_cruel_uncent) - float(m_u)) if m_u is not None else None,
            "S_uncent_ratio": (float(s_cruel_uncent) / float(m_u)) if (m_u is not None and m_u != 0) else None,
        },
        "candidate_per_b": per_b,
        "candidate_summary": cand_summary,
    }
    out_path.write_text(json.dumps(out, indent=2))

    print(f"Wrote: {out_path}")
    print(f"Icruel_len={len(Icruel)} w_true_cruel={w_true_cruel} std_uniform={out['std_uniform_q_over_sqrt12']:.3f}")
    print(f"s_true_cruel_only: S_center={s_cruel_center:.3f} S_uncent={s_cruel_uncent:.3f}")
    if m_c is not None and s_c is not None:
        print(f"rand cruel-only:   S_center mean={m_c:.3f} std={s_c:.3f} delta={s_cruel_center - m_c:+.3f} ratio={s_cruel_center/m_c:.3f}")
    if m_u is not None and s_u is not None:
        print(f"rand cruel-only:   S_uncent mean={m_u:.3f} std={s_u:.3f} delta={s_cruel_uncent - m_u:+.3f} ratio={s_cruel_uncent/m_u:.3f}")
    if cand_summary is not None:
        print(f"candidate_npz: {cand_summary['candidate_npz']}")
        print(f"b=w_true_cruel={w_true_cruel} per_b: {cand_summary.get('per_b_at_w_true_cruel')}")


if __name__ == "__main__":
    main()


