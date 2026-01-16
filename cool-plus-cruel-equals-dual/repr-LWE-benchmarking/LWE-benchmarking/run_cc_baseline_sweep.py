#!/usr/bin/env python3
"""
Run the original Cool&Cruel baseline (src/cruel_cool) on materialized runs/ paths.

This is thesis-facing:
- runs only from materialized exp_dir paths (optional --require_exp_dir guard)
- writes per-seed JSON (cc_run.json) and a sweep summary JSON/CSV
- records runtime, success/exact, and simple zone metrics (BF prefix vs rest)

Notes:
- This baseline always scores brute-force on a small modulus (Q_use=10) internally,
  matching src/cruel_cool/single_worker_attack.py.
- Timing is attack-only (no preprocessing / BKZ).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _stable_u32_from_str(s: str) -> int:
    h = hashlib.sha256(s.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little", signed=False)


def _center_mod_q(x: np.ndarray, q: int) -> np.ndarray:
    """Map integers to (-q/2, q/2] elementwise."""
    x = np.asarray(x, dtype=np.int64)
    r = np.remainder(x, int(q))
    half = int(q) // 2
    r[r > half] -= int(q)
    return r


def _std_error(origA: np.ndarray, origB: np.ndarray, s: np.ndarray, q: int) -> float:
    err = np.remainder(origA.astype(np.int64) @ s.astype(np.int64) - origB.astype(np.int64), int(q)).astype(np.int64)
    return float(np.std(_center_mod_q(err, q).astype(np.float64)))


def _eval_bits(gt: np.ndarray, pred: np.ndarray, idxs: np.ndarray) -> Dict[str, Any]:
    gt = np.asarray(gt).reshape(-1)
    pred = np.asarray(pred).reshape(-1)
    gt_bits = (gt != 0)
    pred_bits = (pred != 0)
    m = np.zeros_like(gt_bits, dtype=bool)
    m[idxs] = True
    m2 = ~m

    def acc(mask: np.ndarray) -> float:
        if int(mask.sum()) == 0:
            return float("nan")
        return float(np.mean(gt_bits[mask] == pred_bits[mask]))

    def ones_recall(mask: np.ndarray) -> float:
        gt1 = gt_bits[mask]
        denom = int(gt1.sum())
        if denom == 0:
            return 0.0
        return float(int(np.sum(pred_bits[mask] & gt1)) / denom)

    out = {
        "accuracy_all": acc(np.ones_like(m, dtype=bool)),
        "accuracy_cruel": acc(m),
        "accuracy_cool": acc(m2),
        "ones_recall_all": ones_recall(np.ones_like(m, dtype=bool)),
        "ones_recall_cruel": ones_recall(m),
        "ones_recall_cool": ones_recall(m2),
    }
    return out


def _parse_seeds(arg_seed: int, seeds: Optional[str], secret_dir: Path, h: int) -> List[int]:
    if not seeds:
        return [int(arg_seed)]
    s = str(seeds).strip().lower()
    if s in ("all", "*"):
        out: List[int] = []
        for p in sorted(secret_dir.glob(f"secret_{int(h)}_*.npy")):
            try:
                out.append(int(p.stem.split("_")[-1]))
            except Exception:
                continue
        return sorted(set(out)) if out else [int(arg_seed)]
    parts = [x.strip() for x in s.split(",") if x.strip()]
    return [int(x) for x in parts] if parts else [int(arg_seed)]


def _materialized_guard(secret_dir: Path, require_exp_dir: Optional[Path]) -> None:
    if require_exp_dir is None:
        return
    exp_dir = require_exp_dir.resolve()
    sd = secret_dir.resolve()
    if exp_dir not in sd.parents and sd != exp_dir:
        raise SystemExit(f"--require_exp_dir={exp_dir} but --secret_dir={sd} is not under it.")
    bad_parts = {"store", "sample_cache", "preproc_cache"}
    if any(part in bad_parts for part in sd.parts):
        raise SystemExit(f"Refusing baseline: --secret_dir contains forbidden component (store/sample_cache/preproc_cache): {sd}")
    sample_dir = sd.parent
    need = [sample_dir / "train_A.npy", sample_dir / "orig_A.npy", sample_dir / "varcut.json"]
    for p in need:
        if not p.exists():
            raise SystemExit(f"--require_exp_dir: missing required materialized file next to secret_dir: {p}")
        if exp_dir not in p.resolve().parents and p.resolve() != exp_dir:
            raise SystemExit(f"--require_exp_dir: required file is not under exp_dir: {p}")


def _infer_context_from_secret_dir(secret_dir: Path) -> Dict[str, Any]:
    # Expected .../runs/<exp_id>/n{n}q{q}_h{h}/group{g}/binary_secrets_h{h}_{h}
    out: Dict[str, Any] = {}
    try:
        group_dir = secret_dir.parent
        out["group"] = int(group_dir.name.replace("group", ""))
        nh_dir = group_dir.parent.name  # n128q1024_h15
        if nh_dir.startswith("n") and "q" in nh_dir and "_h" in nh_dir:
            n_part, rest = nh_dir.split("q", 1)
            out["n"] = int(n_part[1:])
            q_part, h_part = rest.split("_h", 1)
            out["q"] = int(q_part)
            out["h_dir"] = int(h_part)
    except Exception:
        pass
    return out


def _load_true_secret(secret_dir: Path, h: int, seed: int) -> np.ndarray:
    p = secret_dir / f"secret_{int(h)}_{int(seed)}.npy"
    if not p.exists():
        raise SystemExit(f"Missing secret file: {p}")
    return np.load(p).astype(np.int64).reshape(-1)


def run_one(
    *,
    secret_dir: Path,
    h: int,
    seed: int,
    completion: str,
    bf_dim: int,
    min_bf_hw: int,
    max_bf_hw: int,
    bf_max_data: int,
    greedy_max_data: int,
    keep_n_tops: int,
    check_every_n_batches: int,
    batch_size: int,
    device: str,
    compile_bf: int,
) -> Dict[str, Any]:
    # Late imports so unit environments without torch can still import this file.
    import torch

    # src/cruel_cool is not a Python package; import by adding its directory to sys.path.
    import sys

    cc_dir = (Path(__file__).resolve().parent / "src" / "cruel_cool").resolve()
    if str(cc_dir) not in sys.path:
        sys.path.insert(0, str(cc_dir))
    from data import Data  # type: ignore
    from single_worker_attack import Attacker  # type: ignore

    ctx = _infer_context_from_secret_dir(secret_dir)
    sample_dir = secret_dir.parent
    q = int((ctx.get("q") or 0) or 1024)

    # Deterministic subsampling in baseline Attacker (torch.randperm)
    seed_u32 = _stable_u32_from_str(f"{sample_dir}:{int(h)}:{int(seed)}:baseline_cc")
    np.random.seed(seed_u32)
    torch.manual_seed(seed_u32)

    # Ensure baseline's Data.from_files can load params.pkl (materialized runs store params.json).
    params_pkl = secret_dir / "params.pkl"
    if not params_pkl.exists():
        params_json = secret_dir / "params.json"
        if params_json.exists():
            import pickle

            obj = json.loads(params_json.read_text())
            with open(params_pkl, "wb") as f:
                pickle.dump(obj, f)

    # Load data via baseline loader (train_A/train_b/orig_A/orig_b)
    data = Data.from_files(path=str(secret_dir), hamming_weight=int(h), seed=int(seed))
    q = int(getattr(data.params, "Q", q))
    sigma = float(getattr(data.params, "sigma", float("nan")))

    gt = _load_true_secret(secret_dir, h=h, seed=seed)

    attacker = Attacker(
        data,
        brute_force_dim=int(bf_dim),
        n_data_for_brute_force=int(bf_max_data),
        n_data_for_greedy=int(greedy_max_data),
        keep_n_tops=int(keep_n_tops),
        check_every_n_batches=int(check_every_n_batches),
        batch_size=int(batch_size),
        use_tqdm=False,
        compile_bf=bool(int(compile_bf)),
        secret_type=str(getattr(data.params, "secret_type", "binary")),
        mlwe_k=int(getattr(data.params, "mlwe_k", 0)) if hasattr(data.params, "mlwe_k") else 0,
        secret_window=int(getattr(data.params, "secret_window", 0)) if hasattr(data.params, "secret_window") else 0,
    )

    # MARK: fairness follow-up — allow switching completion backend without editing baseline code.
    # The original baseline Attacker uses check_partial_candidates(which="linear") inside brute_force_worker.
    # Here we can force which="greedy" by monkey-patching the bound method.
    completion = str(completion).strip().lower()
    if completion not in ("linear", "greedy"):
        raise ValueError(f"Unknown completion={completion!r} (expected 'linear' or 'greedy')")
    if completion == "greedy":
        orig_check = attacker.check_partial_candidates

        def patched_check_partial_candidates(cands, RAs_G, RBs_G, which="linear", possible_values=[1, 2, 3]):
            return orig_check(cands, RAs_G, RBs_G, which="greedy", possible_values=possible_values)

        attacker.check_partial_candidates = patched_check_partial_candidates  # type: ignore[assignment]

    t0 = time.perf_counter()
    found, cands_partial, bf_indices, full_cand = attacker.brute_force_worker(
        int(min_bf_hw), int(max_bf_hw), 0, -1, device=str(device)
    )
    elapsed = time.perf_counter() - t0

    bf_indices = np.asarray(bf_indices, dtype=int).reshape(-1)
    best_full = None
    if full_cand is not None:
        try:
            best_full = full_cand.detach().cpu().numpy().astype(np.int64).reshape(-1)
        except Exception:
            best_full = None
    if best_full is None:
        best_full = np.zeros_like(gt, dtype=np.int64)

    # Basic eval
    ham = int(np.sum((gt != 0) != (best_full != 0)))
    exact = bool(ham == 0)
    score_best = _std_error(np.asarray(data.origA), np.asarray(data.origB).reshape(-1), best_full, q)
    score_true = _std_error(np.asarray(data.origA), np.asarray(data.origB).reshape(-1), gt, q)

    w_true_bf = int(np.sum(gt[bf_indices] != 0)) if bf_indices.size else 0
    w_true_out = int(np.sum(gt != 0)) - w_true_bf
    truth_enumerable = bool(int(min_bf_hw) <= int(w_true_bf) <= int(max_bf_hw))

    return {
        "context": ctx,
        "instance": {
            "q": int(q),
            "N": int(gt.shape[0]),
            "m_rows": int(np.asarray(data.RA).shape[0]),
            "h": int(h),
            "seed": int(seed),
            "sigma": float(sigma),
        },
        "baseline": {
            "bf_dim": int(bf_dim),
            "min_bf_hw": int(min_bf_hw),
            "max_bf_hw": int(max_bf_hw),
            "completion": str(completion),
            "bf_max_data": int(bf_max_data),
            "greedy_max_data": int(greedy_max_data),
            "keep_n_tops": int(keep_n_tops),
            "check_every_n_batches": int(check_every_n_batches),
            "batch_size": int(batch_size),
            "device": str(device),
            "compile_bf": int(compile_bf),
            "note": "Baseline is Cool&Cruel (no Chill). Brute-force scoring uses internal Q_use=10 scaling.",
        },
        "stage1": {
            "bf_indices_len": int(bf_indices.size),
            "w_true_in_bf": int(w_true_bf),
            "w_true_outside_bf": int(w_true_out),
            "truth_enumerable_in_bf_range": bool(truth_enumerable),
        },
        "scores": {
            "score_true_std_error": float(score_true),
            "score_best_std_error": float(score_best),
            "success_threshold": float(2.0 * sigma) if np.isfinite(sigma) else None,
        },
        "result": {
            "success": bool(found),
            "exact": bool(exact),
            "hamming": int(ham),
            "metrics": _eval_bits(gt, best_full, bf_indices),
        },
        "runtime_s": {
            "total": float(elapsed),
        },
    }


def _summarize(objs: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = int(len(objs))
    succ = sum(1 for o in objs if bool((o.get("result") or {}).get("success")))
    exact = sum(1 for o in objs if bool((o.get("result") or {}).get("exact")))
    times = [float((o.get("runtime_s") or {}).get("total") or 0.0) for o in objs]
    scores = [float((o.get("scores") or {}).get("score_best_std_error") or float("nan")) for o in objs]
    hams = [int((o.get("result") or {}).get("hamming") or 0) for o in objs]

    def pct(x: int) -> float:
        return float(x / n) if n else 0.0

    def qtile(xs: List[float], q: float) -> float:
        xs2 = [float(x) for x in xs if np.isfinite(x)]
        if not xs2:
            return float("nan")
        xs2.sort()
        k = int(round(q * (len(xs2) - 1)))
        return float(xs2[max(0, min(len(xs2) - 1, k))])

    return {
        "n": n,
        "success_rate": pct(succ),
        "exact_rate": pct(exact),
        "median_runtime_s": qtile(times, 0.5),
        "p90_runtime_s": qtile(times, 0.9),
        "mean_score_best_std_error": float(np.nanmean(np.asarray(scores, dtype=float))) if scores else None,
        "mean_hamming": float(np.mean(np.asarray(hams, dtype=float))) if hams else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Cool&Cruel baseline sweep on one materialized secret_dir.")
    ap.add_argument("--secret_dir", required=True)
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=str, default=None, help="Comma list of seeds or 'all' (default uses --seed)")
    ap.add_argument("--require_exp_dir", default=None, help="If set, refuse to run unless secret_dir is under this exp_dir.")

    # Baseline knobs
    ap.add_argument("--bf_dim", type=int, default=20)
    ap.add_argument("--min_bf_hw", type=int, default=1)
    ap.add_argument("--max_bf_hw", type=int, default=5)
    ap.add_argument("--completion", choices=["linear", "greedy"], default="linear", help="Completion backend inside baseline attacker.")
    ap.add_argument("--bf_max_data", type=int, default=20000)
    ap.add_argument("--greedy_max_data", type=int, default=20000)
    ap.add_argument("--keep_n_tops", type=int, default=256)
    ap.add_argument("--check_every_n_batches", type=int, default=10000)
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--compile_bf", type=int, default=0)

    # Output
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--sweep_id", default=None)
    args = ap.parse_args()

    secret_dir = Path(args.secret_dir).expanduser().resolve()
    if not secret_dir.is_dir():
        raise SystemExit(f"--secret_dir not found: {secret_dir}")
    exp_guard = Path(args.require_exp_dir).expanduser().resolve() if args.require_exp_dir else None
    _materialized_guard(secret_dir, exp_guard)

    h = int(args.h)
    seeds = _parse_seeds(int(args.seed), args.seeds, secret_dir, h)

    sweep_id = args.sweep_id or time.strftime("%Y-%m-%d_%H-%M-%S", time.gmtime())
    out_root = Path(args.runs_dir).expanduser().resolve() / sweep_id
    out_root.mkdir(parents=True, exist_ok=True)

    objs: List[Dict[str, Any]] = []
    for seed in seeds:
        seed = int(seed)
        seed_dir = out_root / f"seed{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        out_path = seed_dir / "cc_run.json"

        o = run_one(
            secret_dir=secret_dir,
            h=h,
            seed=seed,
            completion=str(args.completion),
            bf_dim=int(args.bf_dim),
            min_bf_hw=int(args.min_bf_hw),
            max_bf_hw=int(args.max_bf_hw),
            bf_max_data=int(args.bf_max_data),
            greedy_max_data=int(args.greedy_max_data),
            keep_n_tops=int(args.keep_n_tops),
            check_every_n_batches=int(args.check_every_n_batches),
            batch_size=int(args.batch_size),
            device=str(args.device),
            compile_bf=int(args.compile_bf),
        )
        out_path.write_text(json.dumps(o, indent=2))
        objs.append(o)
        print(f"Wrote: {out_path}")

    summ = _summarize(objs)
    summ_out = {
        "sweep_id": sweep_id,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "secret_dir": str(secret_dir),
        "h": int(h),
        "seeds": str(args.seeds) if args.seeds is not None else str(args.seed),
        "require_exp_dir": str(exp_guard) if exp_guard else None,
        "baseline_config": {
            "bf_dim": int(args.bf_dim),
            "min_bf_hw": int(args.min_bf_hw),
            "max_bf_hw": int(args.max_bf_hw),
            "completion": str(args.completion),
            "bf_max_data": int(args.bf_max_data),
            "greedy_max_data": int(args.greedy_max_data),
            "keep_n_tops": int(args.keep_n_tops),
            "check_every_n_batches": int(args.check_every_n_batches),
            "batch_size": int(args.batch_size),
            "device": str(args.device),
            "compile_bf": int(args.compile_bf),
        },
        "summary": summ,
    }
    (out_root / "cc_sweep_summary.json").write_text(json.dumps(summ_out, indent=2))

    # Also write a small CSV for tables.
    csv_path = out_root / "cc_sweep_summary.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "sweep_id",
                "h",
                "bf_dim",
                "min_bf_hw",
                "max_bf_hw",
                "completion",
                "bf_max_data",
                "greedy_max_data",
                "keep_n_tops",
                "check_every_n_batches",
                "batch_size",
                "device",
                "compile_bf",
                "n",
                "success_rate",
                "exact_rate",
                "median_runtime_s",
                "p90_runtime_s",
                "mean_score_best_std_error",
                "mean_hamming",
            ],
        )
        w.writeheader()
        row = {
            "sweep_id": sweep_id,
            "h": int(h),
            **summ_out["baseline_config"],
            **summ,
        }
        w.writerow(row)

    print(f"Wrote summary: {out_root/'cc_sweep_summary.json'}")
    print(f"Wrote CSV: {csv_path}")


if __name__ == "__main__":
    main()

