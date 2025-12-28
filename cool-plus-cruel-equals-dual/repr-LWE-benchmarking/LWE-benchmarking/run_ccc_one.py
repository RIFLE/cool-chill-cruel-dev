#!/usr/bin/env python3
"""
CCC single-instance runner (cache-only, no BKZ).

Loads a cached instance:
  - train_A.npy, varcut.json, orig_A.npy (from sample dump dir)
  - train_b_{h}_{seed}.npy, orig_b_{h}_{seed}.npy, secret_{h}_{seed}.npy (from secret dir)
  - trained Chill model artifact: chill_lr.joblib (sklearn LR + StandardScaler)

Stages:
  - Stage-1: (optional) cruel guess (default oracle using secret on Icruel)
  - Stage-2: compute residual, features via build_trainchill_X_v1, predict p_j, select chill support
  - Stage-3:
      * off (stage2-only evaluation), OR
      * complete-and-verify: complete Icool (remaining HW) then verify using repo std(error) scorer

Writes:
  - runs/<run_id>/seed<k>/ccc_run.json
  - runs/<run_id>/stage2_metrics.jsonl (one line per secret seed)

This is intended as a lightweight wiring tool for CCC plumbing (not yet a full CCC attack).
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from src.ccc.chill_features import build_trainchill_X_v1


def _center_mod_q(x: np.ndarray, q: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.int64)
    return (x + q // 2) % q - q // 2


def _md5_file(path: Path) -> str:
    import hashlib

    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_params_from_secret_dir(secret_dir: Path) -> Dict[str, Any]:
    # generate_A_b.py writes both params.pkl and params.json; prefer json if present.
    p_json = secret_dir / "params.json"
    p_pkl = secret_dir / "params.pkl"
    if p_json.exists():
        return json.loads(p_json.read_text())
    if p_pkl.exists():
        with open(p_pkl, "rb") as f:
            obj = pickle.load(f)
        return obj if isinstance(obj, dict) else vars(obj)
    raise FileNotFoundError(f"Missing params.json/params.pkl in {secret_dir}")


def _score_std_error(origA: np.ndarray, origB: np.ndarray, s_cand: np.ndarray, q: int) -> float:
    err = (origA @ s_cand - origB) % q
    err = _center_mod_q(err, q).astype(np.float64)
    return float(np.std(err))


def _budget_b_chill(h_total: int, h_cruel_guess: int, *, ichill: int, icool: int) -> int:
    h_rem = max(0, int(h_total) - int(h_cruel_guess))
    denom = int(ichill) + int(icool)
    if denom <= 0:
        return 0
    b = int(round(h_rem * (int(ichill) / denom)))
    return max(0, min(b, int(ichill)))


def _budget_b_cool(h_total: int, h_cruel_guess: int, b_chill: int) -> int:
    return max(0, int(h_total) - int(h_cruel_guess) - int(b_chill))


def _complete_icool_greedy_by_orig_score(
    *,
    origA: np.ndarray,
    origB: np.ndarray,
    q: int,
    s_base: np.ndarray,
    Icool: List[int],
    b_cool: int,
) -> Tuple[np.ndarray, List[int], List[Dict[str, Any]]]:
    """
    Greedy completion on Icool that *minimizes* the repo std(error) scorer on (origA, origB).
    Returns (full_candidate, chosen_cool_idxs, trace).
    """
    if b_cool <= 0 or not Icool:
        return s_base.copy(), [], []

    remaining = list(map(int, Icool))
    chosen: List[int] = []
    trace: List[Dict[str, Any]] = []
    s_cur = s_base.copy()
    # Ensure base entries are 0/1
    s_cur = (s_cur != 0).astype(np.int64)

    for step in range(int(b_cool)):
        best_j = None
        best_score = float("inf")
        for j in remaining:
            s_try = s_cur.copy()
            s_try[int(j)] = 1
            sc = _score_std_error(origA, origB, s_try, q)
            if sc < best_score:
                best_score = float(sc)
                best_j = int(j)
        if best_j is None:
            break
        s_cur[best_j] = 1
        remaining.remove(best_j)
        chosen.append(best_j)
        trace.append({"step": step, "picked_j": best_j, "score_std_error": best_score})
        if not remaining:
            break
    return s_cur, chosen, trace


@dataclass
class Candidate:
    chill_idxs: List[int]
    cool_idxs: List[int]
    score: float
    success: bool


def _stage2_topk(Ichill: List[int], p: np.ndarray, b_chill: int) -> List[List[int]]:
    if b_chill <= 0 or len(Ichill) == 0:
        return [[]]
    idx = np.argsort(-p)[:b_chill]
    return [[int(Ichill[i]) for i in idx.tolist()]]


def _stage2_beam(
    Ichill: List[int],
    p: np.ndarray,
    b_chill: int,
    *,
    beam_width: int,
    pool_size: int,
) -> List[List[int]]:
    """
    Simple beam over support subsets of fixed size b_chill.
    We restrict expansions to the top `pool_size` indices by p.
    """
    if b_chill <= 0 or len(Ichill) == 0:
        return [[]]
    pool_size = max(b_chill, min(int(pool_size), len(Ichill)))
    order = np.argsort(-p)[:pool_size].tolist()
    # Use log-prob score to rank partials.
    eps = 1e-12

    # Each state: (score, last_pos, chosen_positions_in_order_list)
    beam: List[Tuple[float, int, Tuple[int, ...]]] = [(0.0, -1, tuple())]
    for _depth in range(b_chill):
        new_beam: List[Tuple[float, int, Tuple[int, ...]]] = []
        for score, last_pos, chosen in beam:
            for pos in range(last_pos + 1, pool_size):
                pj = float(p[order[pos]])
                pj = min(max(pj, eps), 1.0 - eps)
                new_score = score + float(np.log(pj))
                new_beam.append((new_score, pos, chosen + (pos,)))
        # Keep top beam_width
        new_beam.sort(key=lambda t: t[0], reverse=True)
        beam = new_beam[: max(1, int(beam_width))]
        if not beam:
            break
    out: List[List[int]] = []
    for _score, _last, chosen in beam:
        out.append([int(Ichill[order[pos]]) for pos in chosen])
    # Deduplicate (beam can repeat if pool small)
    uniq = []
    seen = set()
    for c in out:
        key = tuple(sorted(c))
        if key not in seen:
            seen.add(key)
            uniq.append(list(key))
    return uniq


def _parse_seeds(arg_seed: int, arg_seeds: str | None, secret_dir: Path, h: int) -> List[int]:
    if arg_seeds is None:
        return [int(arg_seed)]
    s = str(arg_seeds).strip().lower()
    if s in ("all", "*"):
        out = []
        for p in sorted(secret_dir.glob(f"secret_{h}_*.npy")):
            try:
                out.append(int(p.stem.split("_")[-1]))
            except Exception:
                continue
        return sorted(set(out)) if out else [int(arg_seed)]
    parts = [x.strip() for x in s.split(",") if x.strip()]
    return [int(x) for x in parts] if parts else [int(arg_seed)]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run CCC on one cached instance (no BKZ).")
    ap.add_argument("--secret_dir", required=True, help="Path to <...>/lwe_samples/<secret_type>_secrets_hX_Y/")
    ap.add_argument("--h", type=int, default=None, help="Hamming weight to load (for train_b/secret/orig_b filenames)")
    ap.add_argument("--seed", type=int, default=0, help="Secret seed index to load (default)")
    ap.add_argument("--seeds", type=str, default=None, help="Comma list of seeds or 'all' (default uses --seed)")
    ap.add_argument("--model_joblib", required=True, help="Path to chill_lr.joblib from train_chill_lr.py")
    ap.add_argument("--stage2", choices=["topk", "beam"], default="topk")
    ap.add_argument("--beam_width", type=int, default=64)
    ap.add_argument("--beam_pool", type=int, default=32)
    ap.add_argument("--b_chill", type=int, default=None, help="Override chill budget (otherwise computed from zone sizes)")
    ap.add_argument("--cruel_guess", choices=["oracle", "zeros"], default="oracle")
    ap.add_argument("--stage3", choices=["off", "complete_verify"], default="complete_verify")
    ap.add_argument("--stage3_max_candidates", type=int, default=32, help="Max Stage-2 candidates to complete/verify (beam safety)")
    ap.add_argument("--runs_dir", default="runs", help="Root output directory (default ./runs)")
    ap.add_argument("--run_id", default=None, help="Run id (subdir under runs/). Default is UTC timestamp.")
    args = ap.parse_args()

    t0_all = time.perf_counter()

    secret_dir = Path(args.secret_dir).expanduser().resolve()
    if not secret_dir.is_dir():
        raise SystemExit(f"--secret_dir not found: {secret_dir}")
    sample_dump_dir = secret_dir.parent

    # Load params to get q/sigma/secret_type, etc.
    params = _load_params_from_secret_dir(secret_dir)
    q = int(params.get("Q", params.get("q", 0)))
    if q <= 0:
        raise SystemExit(f"Could not infer q from {secret_dir}/params.*")
    sigma = float(params.get("sigma", params.get("SIGMA", 0.0)))
    if sigma <= 0:
        # allow override-less run (still score candidates)
        sigma = float("nan")
    secret_type = str(params.get("secret_type", params.get("SECR_DISTR", "binary")))

    # Load instance artifacts
    train_A_path = sample_dump_dir / "train_A.npy"
    varcut_path = sample_dump_dir / "varcut.json"
    origA_path = sample_dump_dir / "orig_A.npy"
    if not train_A_path.exists():
        raise SystemExit(f"Missing train_A.npy at {train_A_path}")
    if not varcut_path.exists():
        raise SystemExit(f"Missing varcut.json at {varcut_path}")
    if not origA_path.exists():
        raise SystemExit(f"Missing orig_A.npy at {origA_path}")

    A_red = np.load(train_A_path, mmap_mode="r")
    origA = np.load(origA_path)
    varcut = json.loads(varcut_path.read_text())

    if varcut.get("index_space") != "train_A_profile":
        raise SystemExit(f"varcut.index_space mismatch: {varcut.get('index_space')}")

    Icruel = list(map(int, varcut.get("Icruel", [])))
    Ichill = list(map(int, varcut.get("Ichill", [])))
    Icool = list(map(int, varcut.get("Icool", [])))
    if not Ichill:
        raise SystemExit("Ichill is empty; CCC Stage-2 cannot run.")

    # Files in secret dir
    h = args.h if args.h is not None else int(params.get("min_hamming", params.get("hamming", 0)))
    if h <= 0:
        # fall back to any secret_*.npy
        raise SystemExit("Please pass --h (could not infer h from params.pkl).")
    seeds = _parse_seeds(int(args.seed), args.seeds, secret_dir, int(h))

    # Runs layout
    run_id = args.run_id or time.strftime("%Y-%m-%d_%H-%M-%S", time.gmtime())
    runs_root = Path(args.runs_dir).expanduser().resolve() / run_id
    runs_root.mkdir(parents=True, exist_ok=True)
    stage2_metrics_path = runs_root / "stage2_metrics.jsonl"

    # Load model once
    t_model0 = time.perf_counter()
    import joblib

    model_path = Path(args.model_joblib).expanduser().resolve()
    pack = joblib.load(model_path)
    clf = pack["model"]
    scaler = pack["scaler"]
    n_features_expected = int(getattr(scaler, "n_features_in_", 0) or getattr(clf, "n_features_in_", 0) or 0)
    t_model_load = time.perf_counter() - t_model0

    # Build features: choose f4_mode based on expected feature dimension
    v_raw = np.asarray(varcut.get("v_raw", []), dtype=float)
    v_smooth = np.asarray(varcut.get("v_smooth", []), dtype=float)

    def build_X_for_mode(f4_mode: str) -> Tuple[np.ndarray, np.ndarray]:
        return build_trainchill_X_v1(
            A_red=np.asarray(A_red, dtype=np.int64),
            b_red=b_red,
            q=q,
            Ichill=Ichill,
            r=r,
            v_raw=v_raw if len(v_raw) else None,
            v_smooth=v_smooth if len(v_smooth) else None,
            f4_mode=f4_mode,
        )

    # Process each secret seed
    for seed_i in seeds:
        t0 = time.perf_counter()
        seed_i = int(seed_i)

        train_b_path = secret_dir / f"train_b_{h}_{seed_i}.npy"
        orig_b_path = secret_dir / f"orig_b_{h}_{seed_i}.npy"
        secret_path = secret_dir / f"secret_{h}_{seed_i}.npy"

        if not train_b_path.exists():
            raise SystemExit(f"Missing train_b at {train_b_path}")
        if not orig_b_path.exists():
            raise SystemExit(f"Missing orig_b at {orig_b_path}")
        if not secret_path.exists():
            raise SystemExit(f"Missing secret at {secret_path}")

        b_red = np.load(train_b_path).astype(np.int64).reshape(-1)
        origB = np.load(orig_b_path).astype(np.int64).reshape(-1)
        s_true = np.load(secret_path).astype(np.int64).reshape(-1)

        # Interpret labels / secret bits
        if secret_type != "binary":
            s_bits = (s_true != 0).astype(np.int64)
        else:
            s_bits = s_true.astype(np.int64)

        # Stage-1 cruel guess
        s_hat_cruel = np.zeros_like(s_bits, dtype=np.int64)
        if args.cruel_guess == "oracle":
            s_hat_cruel[np.asarray(Icruel, dtype=int)] = s_bits[np.asarray(Icruel, dtype=int)]

        # Residual
        t1 = time.perf_counter()
        Icr = np.asarray(Icruel, dtype=int)
        dot = np.asarray(A_red[:, Icr], dtype=np.int64) @ s_hat_cruel[Icr] if len(Icr) else np.zeros_like(b_red)
        r = _center_mod_q(b_red - dot, q)
        t_residual = time.perf_counter() - t1

        # Features + predict
        t3 = time.perf_counter()
        X, j_order = build_X_for_mode("std_delta")
        f4_mode_used = "std_delta"
        if n_features_expected and X.shape[1] != n_features_expected:
            X2, j2 = build_X_for_mode("none")
            if X2.shape[1] == n_features_expected:
                X, j_order = X2, j2
                f4_mode_used = "none"
            else:
                raise SystemExit(
                    f"Model expects {n_features_expected} features, but got X dims {X.shape[1]} (std_delta) and {X2.shape[1]} (none). "
                    "Make sure you pass the matching model (drop_f4 vs f4)."
                )
        t_feat = time.perf_counter() - t3

        t4 = time.perf_counter()
        p = clf.predict_proba(scaler.transform(X))[:, 1].astype(float)
        t_pred = time.perf_counter() - t4

        # Budget + stage2 metrics (top-k)
        h_total = int(np.sum(s_bits != 0))
        h_cruel_guess = int(np.sum(s_hat_cruel[np.asarray(Icruel, dtype=int)] != 0)) if Icruel else 0
        b_chill = int(args.b_chill) if args.b_chill is not None else _budget_b_chill(
            h_total,
            h_cruel_guess,
            ichill=len(Ichill),
            icool=len(Icool),
        )
        y_true_chill = s_bits[np.asarray(Ichill, dtype=int)]
        n_pos = int(np.sum(y_true_chill != 0))
        if b_chill <= 0 or n_pos == 0:
            recall = None
            hit_rate = None
        else:
            top_idx = np.argsort(-p)[:b_chill]
            tp = int(np.sum(y_true_chill[top_idx] != 0))
            recall = float(tp / n_pos) if n_pos else None
            hit_rate = float(tp / b_chill) if b_chill else None

        # Stage-2 candidate supports
        t5 = time.perf_counter()
        if args.stage2 == "topk":
            chill_cands = _stage2_topk(Ichill, p, b_chill)
        else:
            chill_cands = _stage2_beam(Ichill, p, b_chill, beam_width=args.beam_width, pool_size=args.beam_pool)
        t_stage2 = time.perf_counter() - t5

        # Limit stage3 work on beam
        chill_cands_eval = chill_cands[: max(1, int(args.stage3_max_candidates))] if chill_cands else [[]]

        # Stage-3: off or complete-and-verify
        t6 = time.perf_counter()
        candidates: List[Candidate] = []
        success_any = False
        best_score = float("inf")
        best_pair = {"chill": [], "cool": []}

        if args.stage3 == "off":
            t_stage3 = 0.0
        else:
            for chill_idxs in chill_cands_eval:
                # base candidate = cruel + chill
                s_base = np.zeros_like(s_bits, dtype=np.int64)
                s_base[np.asarray(Icruel, dtype=int)] = s_hat_cruel[np.asarray(Icruel, dtype=int)]
                if chill_idxs:
                    s_base[np.asarray(chill_idxs, dtype=int)] = 1
                b_cool = _budget_b_cool(h_total, h_cruel_guess, len(chill_idxs))
                s_full, cool_idxs, trace = _complete_icool_greedy_by_orig_score(
                    origA=origA.astype(np.int64),
                    origB=origB,
                    q=q,
                    s_base=s_base,
                    Icool=Icool,
                    b_cool=b_cool,
                )
                score = _score_std_error(origA.astype(np.int64), origB, s_full, q)
                ok = bool(np.isfinite(sigma) and (score < 2.0 * sigma)) if np.isfinite(sigma) else False
                candidates.append(
                    Candidate(
                        chill_idxs=sorted(map(int, chill_idxs)),
                        cool_idxs=sorted(map(int, cool_idxs)),
                        score=float(score),
                        success=ok,
                    )
                )
                if score < best_score:
                    best_score = float(score)
                    best_pair = {"chill": sorted(map(int, chill_idxs)), "cool": sorted(map(int, cool_idxs))}
                if ok:
                    success_any = True
            t_stage3 = time.perf_counter() - t6

        t_total = time.perf_counter() - t0

        # Write per-seed output
        seed_dir = runs_root / f"seed{seed_i}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        out_path = seed_dir / "ccc_run.json"
        out = {
            "run": {
                "run_id": run_id,
                "runs_dir": str(runs_root),
            },
            "paths": {
                "secret_dir": str(secret_dir),
                "sample_dump_dir": str(sample_dump_dir),
                "train_A": str(train_A_path),
                "train_b": str(train_b_path),
                "orig_A": str(origA_path),
                "orig_b": str(orig_b_path),
                "varcut": str(varcut_path),
                "model_joblib": str(model_path),
            },
            "instance": {
                "exp_name": sample_dump_dir.parent.name if sample_dump_dir.parent else None,
                "q": q,
                "N": int(A_red.shape[1]),
                "m_rows": int(A_red.shape[0]),
                "h": int(h),
                "seed": int(seed_i),
                "secret_type": secret_type,
                "sigma": sigma,
                "train_A_md5": _md5_file(train_A_path),
            },
            "varcut": {
                "index_space": varcut.get("index_space"),
                "sizes": varcut.get("sizes"),
                "Icruel": Icruel,
                "Ichill": Ichill,
                "Icool": Icool,
            },
            "stage1": {
                "cruel_guess_mode": args.cruel_guess,
                "h_total_true": h_total,
                "h_cruel_guess": h_cruel_guess,
                "h_rem_guess": max(0, h_total - h_cruel_guess),
            },
            "stage2": {
                "model_features": int(X.shape[1]),
                "f4_mode_used": f4_mode_used,
                "stage2_mode": args.stage2,
                "beam_width": int(args.beam_width) if args.stage2 == "beam" else None,
                "beam_pool": int(args.beam_pool) if args.stage2 == "beam" else None,
                "b_chill": int(b_chill),
                "n_candidates": int(len(chill_cands)),
                "top_predictions": [
                    {"j": int(j_order[i]), "p": float(p[i])}
                    for i in np.argsort(-p)[: min(20, len(p))].tolist()
                ],
                "metrics": {
                    "n_pos_in_chill": n_pos,
                    "recall_at_b_chill": recall,
                    "hit_rate_at_b_chill": hit_rate,
                },
            },
            "stage3": {
                "mode": args.stage3,
                "success_any": bool(success_any) if args.stage3 != "off" else None,
                "success_threshold": float(2.0 * sigma) if (args.stage3 != "off" and np.isfinite(sigma)) else None,
                "best_score_std_error": float(best_score) if args.stage3 != "off" else None,
                "best_chill_idxs": best_pair["chill"] if args.stage3 != "off" else None,
                "best_cool_idxs": best_pair["cool"] if args.stage3 != "off" else None,
                "all_candidates": [
                    {"chill_idxs": c.chill_idxs, "cool_idxs": c.cool_idxs, "score_std_error": c.score, "success": c.success}
                    for c in candidates
                ],
            },
            "runtime_s": {
                "total": float(t_total),
                "model_load": float(t_model_load),
                "residual": float(t_residual),
                "features": float(t_feat),
                "predict": float(t_pred),
                "stage2": float(t_stage2),
                "stage3": float(t_stage3),
            },
            "notes": {
                "support_only_for_nonbinary": bool(secret_type != "binary"),
                "stage3_note": "complete_verify uses greedy selection on Icool minimizing std(error) on (origA,origB)"
                if args.stage3 == "complete_verify"
                else "stage3 disabled (stage2-only evaluation)",
            },
        }
        out_path.write_text(json.dumps(out, indent=2))

        # Append per-seed stage2 metrics log
        stage2_line = {
            "run_id": run_id,
            "seed": int(seed_i),
            "h": int(h),
            "train_A_md5": out["instance"]["train_A_md5"],
            "b_chill": int(b_chill),
            "n_pos_in_chill": n_pos,
            "recall_at_b_chill": recall,
            "hit_rate_at_b_chill": hit_rate,
            "stage2_mode": args.stage2,
            "f4_mode_used": f4_mode_used,
            "model_joblib": str(model_path),
        }
        with open(stage2_metrics_path, "a") as f:
            f.write(json.dumps(stage2_line) + "\n")

        print(f"Wrote: {out_path}")

    print(f"Done. Runs written under: {runs_root} (elapsed {time.perf_counter() - t0_all:.3f}s)")


if __name__ == "__main__":
    main()

