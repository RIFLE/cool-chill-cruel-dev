#!/usr/bin/env python3
"""
Oracle-only Stage-1 diagnosis for CCC (metric vs enumeration vs partition).

Consumes one CCC run output (`ccc_run.json`) or a directory containing seed*/ccc_run.json
and computes:

1) Separation inside the *used* cruel prefix:
   - Let Icruel_use = first D indices of varcut.Icruel (deterministic order)
   - Let w_true_use = ||s_true[Icruel_use]||_0
   - Compare score(true_subset) against random subsets of size w_true_use for BOTH:
       * score_centered_min  (min std(center((A@s-b)%q, q)))
       * score_uncentered_max (max std((A*s-b)%q))
   - Report objective-z and objective-percentile (fraction of random subsets beaten).

2) “Small-D exact check” (near-brute):
   - For each D in D_list, sample many random subsets at weight w_true_use and estimate
     where truth sits (percentile and rough rank estimate among C(D,w_true_use)).

Thesis cleanliness:
  - Uses TRUE secret (oracle), and writes outputs ONLY under:
      runs/<exp_id>/ccc_stepF/oracle_debug/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np


def _center_mod_q(x: np.ndarray, q: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.int64)
    return (x + q // 2) % q - q // 2


def _parse_int_list(s: str) -> List[int]:
    out: List[int] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def _is_within(root: Path, p: Path) -> bool:
    try:
        p = p.resolve()
        root = root.resolve()
        return p == root or root in p.parents
    except Exception:
        return False


def _infer_group_id(secret_dir: Path) -> Optional[int]:
    try:
        gd = secret_dir.parent
        if gd.name.startswith("group"):
            return int(gd.name.replace("group", ""))
    except Exception:
        return None
    return None


def _stable_u32_from_str(s: str) -> int:
    h = hashlib.md5(str(s).encode("utf-8")).digest()
    return int.from_bytes(h[:4], byteorder="little", signed=False)


def _score_std(err_mod_q: np.ndarray, q: int, score_mode: str) -> float:
    if score_mode == "score_uncentered_max":
        return float(np.std(np.asarray(err_mod_q, dtype=np.float64)))
    if score_mode == "score_centered_min":
        return float(np.std(_center_mod_q(err_mod_q, q).astype(np.float64)))
    raise ValueError(f"Unknown score_mode: {score_mode}")


def _objective_is_max(score_mode: str) -> bool:
    return bool(score_mode == "score_uncentered_max")


def _objective_z_percentile(true_score: float, rand_scores: np.ndarray, score_mode: str) -> Dict[str, Any]:
    rand_scores = np.asarray(rand_scores, dtype=np.float64).reshape(-1)
    m = float(np.mean(rand_scores)) if rand_scores.size else float("nan")
    s = float(np.std(rand_scores)) if rand_scores.size else float("nan")
    want_max = _objective_is_max(score_mode)
    # z: positive means "true is better" under this objective.
    if s == 0.0 or not np.isfinite(s):
        z = None
    else:
        z = float((true_score - m) / s) if want_max else float((m - true_score) / s)
    # objective_percentile: fraction of random subsets that truth beats (higher is better)
    if rand_scores.size == 0:
        obj_pct = None
        frac_better = None
        frac_worse = None
    else:
        if want_max:
            frac_better = float(np.mean(rand_scores > true_score))
            frac_worse = float(np.mean(rand_scores < true_score))
            obj_pct = float(np.mean(rand_scores <= true_score))
        else:
            frac_better = float(np.mean(rand_scores < true_score))
            frac_worse = float(np.mean(rand_scores > true_score))
            obj_pct = float(np.mean(rand_scores >= true_score))
    return {
        "rand_mean": m,
        "rand_std": s,
        "z_objective": z,
        "objective_percentile": obj_pct,
        "frac_rand_strictly_better": frac_better,
        "frac_rand_strictly_worse": frac_worse,
    }


def _random_masks_fixed_weight(D: int, w: int, n: int, rng: np.random.Generator, *, forbid_mask: Optional[int] = None) -> np.ndarray:
    """
    Generate n random bitmasks in [0,2^D) with popcount==w.
    D <= 64 is expected (we represent masks as uint64).
    """
    if w < 0 or w > D:
        return np.zeros((0,), dtype=np.uint64)
    if n <= 0:
        return np.zeros((0,), dtype=np.uint64)
    if w == 0:
        m = np.zeros((n,), dtype=np.uint64)
        if forbid_mask is not None and int(forbid_mask) == 0:
            # impossible to avoid, but harmless
            pass
        return m
    if w == D:
        m = np.full((n,), (1 << D) - 1, dtype=np.uint64)
        if forbid_mask is not None and int(forbid_mask) == int((1 << D) - 1):
            pass
        return m
    out: List[int] = []
    # simple rejection sampler by drawing permutations (cheap for D<=24).
    # runtime is dominated by scoring anyway.
    while len(out) < n:
        perm = rng.permutation(D)
        pick = perm[:w].tolist()
        mask = 0
        for p in pick:
            mask |= (1 << int(p))
        if forbid_mask is not None and int(mask) == int(forbid_mask):
            continue
        out.append(int(mask))
    return np.asarray(out, dtype=np.uint64)


def _score_masks_batch(
    *,
    A_sub_T_f32: np.ndarray,  # (D, m)
    b_i64: np.ndarray,  # (m,)
    q: int,
    masks_u64: np.ndarray,  # (B,)
    score_mode: str,
) -> np.ndarray:
    D = int(A_sub_T_f32.shape[0])
    m = int(A_sub_T_f32.shape[1])
    if D > 64:
        raise ValueError(f"D={D} too large for uint64 mask scoring")
    masks_u64 = np.asarray(masks_u64, dtype=np.uint64).reshape(-1)
    if masks_u64.size == 0:
        return np.zeros((0,), dtype=np.float64)
    # (B,D) bits
    bits = ((masks_u64[:, None] >> np.arange(D, dtype=np.uint64)[None, :]) & 1).astype(np.float32)
    As = bits @ A_sub_T_f32  # (B,m) float32
    err = np.remainder(As.astype(np.int64) - b_i64.reshape(1, m), q).astype(np.int64)
    if score_mode == "score_uncentered_max":
        return np.std(err.astype(np.float64), axis=1)
    if score_mode == "score_centered_min":
        return np.std(_center_mod_q(err, q).astype(np.float64), axis=1)
    raise ValueError(f"Unknown score_mode: {score_mode}")


def _score_masks(
    *,
    A_sub_T_f32: np.ndarray,
    b_i64: np.ndarray,
    q: int,
    masks_u64: np.ndarray,
    score_mode: str,
    batch_size: int,
) -> np.ndarray:
    masks_u64 = np.asarray(masks_u64, dtype=np.uint64).reshape(-1)
    batch_size = int(max(1, batch_size))
    out: List[np.ndarray] = []
    for i in range(0, int(masks_u64.size), batch_size):
        out.append(
            _score_masks_batch(
                A_sub_T_f32=A_sub_T_f32,
                b_i64=b_i64,
                q=q,
                masks_u64=masks_u64[i : i + batch_size],
                score_mode=score_mode,
            )
        )
    return np.concatenate(out, axis=0) if out else np.zeros((0,), dtype=np.float64)


def _run_one_ccc_run_json(run_json: Path, args: argparse.Namespace) -> Path:
    o = _load_json(run_json)
    paths = o.get("paths") or {}
    stage1 = o.get("stage1") or {}
    meta = stage1.get("cruel_guess_meta") or {}

    secret_dir = Path(str(paths.get("secret_dir"))).expanduser().resolve()
    varcut_path = Path(str(paths.get("varcut"))).expanduser().resolve()
    train_a_path = Path(str(paths.get("train_A"))).expanduser().resolve()
    train_b_path = Path(str(paths.get("train_b"))).expanduser().resolve()

    h = int((o.get("instance") or {}).get("h"))
    seed = int((o.get("instance") or {}).get("seed"))
    q = int((o.get("instance") or {}).get("q"))
    train_A_md5 = str((o.get("instance") or {}).get("train_A_md5") or "")
    g = _infer_group_id(secret_dir)

    if not _is_within(args.exp_dir, secret_dir):
        raise SystemExit(f"ccc_run.json secret_dir not under exp_dir: {secret_dir}")

    varcut = json.loads(varcut_path.read_text())
    Icruel_full = list(map(int, varcut.get("Icruel", [])))
    Ichill_full = list(map(int, varcut.get("Ichill", [])))
    Icool_full = list(map(int, varcut.get("Icool", [])))
    if not Icruel_full:
        raise SystemExit(f"varcut.Icruel empty for {run_json}")

    s_path = secret_dir / f"secret_{h}_{seed}.npy"
    if not s_path.exists():
        raise SystemExit(f"Missing secret file for oracle debug: {s_path}")
    s_true = np.load(s_path).astype(np.int64).reshape(-1)
    s_bits = (s_true != 0).astype(np.int64) if str((o.get("instance") or {}).get("secret_type")) != "binary" else s_true.astype(np.int64)

    A = np.load(train_a_path, mmap_mode="r")
    b = np.load(train_b_path).astype(np.int64).reshape(-1)
    if b.shape[0] != int(A.shape[0]):
        raise SystemExit(f"train_b length mismatch: b={b.shape} A_rows={A.shape} at {run_json}")

    # deterministic RNG per instance/seed so reruns reproduce
    rng = np.random.default_rng(_stable_u32_from_str(f"{train_A_md5}:{h}:{seed}:used_set_diag"))

    D_list = [int(x) for x in args.D_list]
    D_list = [d for d in D_list if d > 0]
    D_list = sorted(set(D_list))
    if not D_list:
        D_list = [int(meta.get("cruel_dim") or 0) or 20]

    # output dir
    out_root = args.exp_dir / "ccc_stepF" / "oracle_debug" / "stage1_used_set_diagnose"
    out_dir = out_root / f"n{int(A.shape[1])}_h{h}_g{g if g is not None else 'na'}_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = str(getattr(args, "tag", "") or "").strip()
    if not tag:
        tag = "D" + "-".join(str(int(x)) for x in D_list)
    tag = "".join(ch if (ch.isalnum() or ch in "-_=.") else "_" for ch in tag)
    out_path = out_dir / f"stage1_used_set_diagnose_{tag}.json"

    report: Dict[str, Any] = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ccc_run_json": str(run_json),
        "exp_dir": str(args.exp_dir),
        "secret_dir": str(secret_dir),
        "h": int(h),
        "seed": int(seed),
        "group": int(g) if g is not None else None,
        "q": int(q),
        "N": int(A.shape[1]),
        "m_rows": int(A.shape[0]),
        "train_A_md5": train_A_md5,
        "stage1_from_run": {"cruel_guess_mode": stage1.get("cruel_guess_mode"), "cruel_guess_meta": meta},
        "cancel_modes": [str(x) for x in args.cancel_modes],
        "diagnostics": [],
    }

    # Precompute full s_bits once (support bits for non-binary, 0/1 for binary).
    s_bits_i64 = np.asarray(s_bits, dtype=np.int64).reshape(-1)

    for D in D_list:
        D = int(min(int(D), len(Icruel_full)))
        Icruel_use = Icruel_full[:D]
        use_bits = (np.asarray(s_bits, dtype=np.int64)[np.asarray(Icruel_use, dtype=int)] != 0)
        w_true_use = int(np.sum(use_bits))

        # true mask in [0,2^D)
        true_mask = 0
        for i in range(D):
            if bool(use_bits[i]):
                true_mask |= (1 << int(i))

        n_total = int(math.comb(D, w_true_use)) if (0 <= w_true_use <= D) else 0

        # Preload A_sub^T as float32 for fast matmul
        A_sub_T_f32 = np.asarray(A[:, np.asarray(Icruel_use, dtype=int)], dtype=np.int64).T.astype(np.float32)  # (D,m)

        def score_mask(mask: int, score_mode: str) -> float:
            # one mask -> batch of size 1
            sc = _score_masks_batch(
                A_sub_T_f32=A_sub_T_f32,
                b_i64=b,
                q=q,
                masks_u64=np.asarray([mask], dtype=np.uint64),
                score_mode=score_mode,
            )
            return float(sc[0])

        entry: Dict[str, Any] = {
            "D": int(D),
            "Icruel_use_len": int(D),
            "Icruel_full_len": int(len(Icruel_full)),
            "w_true_use": int(w_true_use),
            "n_total_subsets_at_w_true_use": int(n_total),
            "true_mask_u64": int(true_mask),
            "b_list_used_from_run": meta.get("b_cruel_list"),
            "w_true_use_in_b_list_used": (int(w_true_use) in [int(x) for x in (meta.get("b_cruel_list") or [])]) if isinstance(meta.get("b_cruel_list"), list) else None,
            "k_scaled_round_hD_over_N": int(round(float(h) * float(D) / float(int(A.shape[1])))),
            "k_full_round_hIcruel_over_N_capped_to_D": int(min(D, int(round(float(h) * float(len(Icruel_full)) / float(int(A.shape[1])))))),
            "by_cancel_mode": {},
        }

        N_total = int(A.shape[1])
        all_idx = np.arange(N_total, dtype=int)
        Icruel_use_set = set(int(x) for x in Icruel_use)

        for cancel_mode in args.cancel_modes:
            cancel_mode = str(cancel_mode)
            if cancel_mode == "none":
                b_eff = np.asarray(b, dtype=np.int64).reshape(-1)
                cancel_idxs: List[int] = []
            elif cancel_mode == "oracle_cancel_noncruel":
                cancel_idxs = sorted(set(int(x) for x in (Ichill_full + Icool_full)))
                if cancel_idxs:
                    dot = np.asarray(A[:, np.asarray(cancel_idxs, dtype=int)], dtype=np.int64) @ s_bits_i64[np.asarray(cancel_idxs, dtype=int)]
                    b_eff = np.remainder(b - dot, q).astype(np.int64).reshape(-1)
                else:
                    b_eff = np.asarray(b, dtype=np.int64).reshape(-1)
            elif cancel_mode == "oracle_cancel_not_in_Icruel_use":
                cancel_idxs = [int(j) for j in all_idx.tolist() if int(j) not in Icruel_use_set]
                if cancel_idxs:
                    dot = np.asarray(A[:, np.asarray(cancel_idxs, dtype=int)], dtype=np.int64) @ s_bits_i64[np.asarray(cancel_idxs, dtype=int)]
                    b_eff = np.remainder(b - dot, q).astype(np.int64).reshape(-1)
                else:
                    b_eff = np.asarray(b, dtype=np.int64).reshape(-1)
            else:
                raise SystemExit(f"Unknown --cancel_mode: {cancel_mode}")

            cm_entry: Dict[str, Any] = {
                "cancel_mode": cancel_mode,
                "cancel_len": int(len(cancel_idxs)),
                "cancel_idxs_preview": cancel_idxs[:25],
                "scores": {},
                "rand_separation": {},
                "near_bruteforce_rank_estimate": {},
            }

            for score_mode in ("score_centered_min", "score_uncentered_max"):
                true_score = _score_masks_batch(
                    A_sub_T_f32=A_sub_T_f32,
                    b_i64=b_eff,
                    q=q,
                    masks_u64=np.asarray([true_mask], dtype=np.uint64),
                    score_mode=score_mode,
                )[0]
                true_score = float(true_score)
                cm_entry["scores"][score_mode] = {"true_score": float(true_score)}

                # separation baseline: n_rand_sep random subsets at same weight
                rand_masks = _random_masks_fixed_weight(D, w_true_use, int(args.n_rand_sep), rng, forbid_mask=true_mask)
                rand_scores = _score_masks(
                    A_sub_T_f32=A_sub_T_f32,
                    b_i64=b_eff,
                    q=q,
                    masks_u64=rand_masks,
                    score_mode=score_mode,
                    batch_size=int(args.batch_size),
                )
                cm_entry["rand_separation"][score_mode] = {
                    "n": int(rand_scores.size),
                    **_objective_z_percentile(true_score, rand_scores, score_mode),
                }

                # near-bruteforce: more random samples to estimate truth percentile/rank at w_true_use
                n_rank = int(args.n_rand_rank)
                if n_rank > 0:
                    rank_masks = _random_masks_fixed_weight(D, w_true_use, n_rank, rng, forbid_mask=true_mask)
                    rank_scores = _score_masks(
                        A_sub_T_f32=A_sub_T_f32,
                        b_i64=b_eff,
                        q=q,
                        masks_u64=rank_masks,
                        score_mode=score_mode,
                        batch_size=int(args.batch_size),
                    )
                    want_max = _objective_is_max(score_mode)
                    if want_max:
                        n_better = int(np.sum(rank_scores > true_score))
                        obj_pct = float(np.mean(rank_scores <= true_score))
                    else:
                        n_better = int(np.sum(rank_scores < true_score))
                        obj_pct = float(np.mean(rank_scores >= true_score))
                    # estimated rank among all C(D,w) (1=best)
                    rank_est = (
                        1.0 + (float(n_better) / float(rank_scores.size)) * float(max(0, n_total - 1))
                        if (rank_scores.size and n_total)
                        else None
                    )
                    cm_entry["near_bruteforce_rank_estimate"][score_mode] = {
                        "n_sample": int(rank_scores.size),
                        "n_better_in_sample": int(n_better),
                        "objective_percentile_est": float(obj_pct) if rank_scores.size else None,
                        "rank_est_among_all_subsets": float(rank_est) if rank_est is not None else None,
                    }

            entry["by_cancel_mode"][cancel_mode] = cm_entry

        report["diagnostics"].append(entry)

    out_path.write_text(json.dumps(report, indent=2))
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Oracle Stage-1 diagnosis on used cruel set (metric vs enumeration vs partition).")
    ap.add_argument("--exp_dir", required=True, help="runs/<exp_id> root (materialized)")
    ap.add_argument("--ccc_run_path", required=True, help="Path to ccc_run.json OR a directory containing seed*/ccc_run.json")
    ap.add_argument("--D_list", default="16,20,24", help="Comma list of D values to test (default 16,20,24)")
    ap.add_argument("--n_rand_sep", type=int, default=256, help="Random subsets for separation z/percentile (per D, per score_mode)")
    ap.add_argument("--n_rand_rank", type=int, default=2048, help="Random subsets for near-brute rank estimate (per D, per score_mode)")
    ap.add_argument("--batch_size", type=int, default=32, help="Batch size for scoring masks (memory/speed tradeoff)")
    ap.add_argument(
        "--cancel_modes",
        default="none",
        help="Comma list: none,oracle_cancel_noncruel,oracle_cancel_not_in_Icruel_use (oracle-only!). Default: none.",
    )
    ap.add_argument("--tag", default=None, help="Optional suffix tag to avoid overwriting outputs (default derives from D_list)")
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir).expanduser().resolve()
    if not exp_dir.is_dir():
        raise SystemExit(f"--exp_dir not found: {exp_dir}")
    args.exp_dir = exp_dir
    args.D_list = _parse_int_list(str(args.D_list))
    args.cancel_modes = [x.strip() for x in str(args.cancel_modes).split(",") if x.strip()]
    if not args.cancel_modes:
        args.cancel_modes = ["none"]

    p = Path(args.ccc_run_path).expanduser().resolve()
    runs: List[Path] = []
    if p.is_dir():
        runs = sorted(p.glob("seed*/ccc_run.json"))
        if not runs:
            raise SystemExit(f"No seed*/ccc_run.json found under: {p}")
    else:
        if not p.exists():
            raise SystemExit(f"--ccc_run_path not found: {p}")
        runs = [p]

    out_paths: List[Path] = []
    for r in runs:
        out_paths.append(_run_one_ccc_run_json(r, args))

    for op in out_paths:
        print(f"Wrote: {op}")


if __name__ == "__main__":
    main()


