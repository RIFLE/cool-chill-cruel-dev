#!/usr/bin/env python3
"""
Export non-oracle cruel guesses for CCC sweeps.

Given a `secret_dir` (containing secret_{h}_{seed}.npy, train_b_{h}_{seed}.npy, orig_b_{h}_{seed}.npy),
and the corresponding cached instance artifacts under `secret_dir.parent` (train_A.npy, orig_A.npy, varcut.json),
this script produces, for each seed:

  - cruel_guess_h{h}_seed{seed}.npy   (length N, train_A_profile index space)
  - updates cruel_guess_meta.json     (aggregated metadata / provenance)

Default method is a deterministic greedy selection on Icruel in *reduced/train* space
minimizing std(center(train_A @ s - train_b, q)), with budget b_cruel ≈ round(h * |Icruel| / N).
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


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
    p_json = secret_dir / "params.json"
    p_pkl = secret_dir / "params.pkl"
    if p_json.exists():
        return json.loads(p_json.read_text())
    if p_pkl.exists():
        with open(p_pkl, "rb") as f:
            obj = pickle.load(f)
        return obj if isinstance(obj, dict) else vars(obj)
    raise FileNotFoundError(f"Missing params.json/params.pkl in {secret_dir}")


def _parse_seeds(arg_seeds: str, secret_dir: Path, h: int) -> List[int]:
    s = str(arg_seeds).strip().lower()
    if s in ("all", "*"):
        out = []
        for p in sorted(secret_dir.glob(f"secret_{h}_*.npy")):
            try:
                out.append(int(p.stem.split("_")[-1]))
            except Exception:
                continue
        return sorted(set(out))
    parts = [x.strip() for x in s.split(",") if x.strip()]
    return [int(x) for x in parts] if parts else []


def _score_std_error(A: np.ndarray, b: np.ndarray, s: np.ndarray, q: int) -> float:
    err = (A @ s - b) % q
    err = _center_mod_q(err, q).astype(np.float64)
    return float(np.std(err))


def _greedy_cruel_guess_train(
    *,
    A_train: np.ndarray,
    b_train: np.ndarray,
    q: int,
    Icruel: List[int],
    b_cruel: int,
) -> Tuple[np.ndarray, List[int], float]:
    """
    Greedy selection of b_cruel indices from Icruel minimizing std(error) on (A_train,b_train).
    Returns (s_guess, chosen_idxs, score_train_final).

    Assumes binary secret values {0,1} for the guess.
    """
    n = int(A_train.shape[1])
    m = int(A_train.shape[0])
    if b_cruel <= 0 or not Icruel:
        s0 = np.zeros(n, dtype=np.int64)
        sc0 = float(np.std(_center_mod_q(-np.asarray(b_train, dtype=np.int64), q).astype(np.float64)))
        return s0, [], sc0

    b_cruel = int(min(int(b_cruel), len(Icruel)))
    remaining = list(map(int, Icruel))
    chosen: List[int] = []

    # Maintain dot = sum_{j in chosen} A[:,j] (binary selector), so each candidate eval is O(m).
    dot = np.zeros(m, dtype=np.int64)
    bvec = np.asarray(b_train, dtype=np.int64).reshape(-1)

    for _step in range(b_cruel):
        best_j = None
        best_sc = float("inf")
        for j in remaining:
            col = np.asarray(A_train[:, int(j)], dtype=np.int64).reshape(-1)
            err = _center_mod_q((dot + col) - bvec, q)
            sc = float(np.std(err.astype(np.float64)))
            if sc < best_sc:
                best_sc = sc
                best_j = int(j)
        if best_j is None:
            break
        # commit
        dot += np.asarray(A_train[:, best_j], dtype=np.int64).reshape(-1)
        remaining.remove(best_j)
        chosen.append(best_j)
        if not remaining:
            break

    s = np.zeros(n, dtype=np.int64)
    if chosen:
        s[np.asarray(chosen, dtype=int)] = 1
    # final score (with dot already updated)
    err_final = _center_mod_q(dot - bvec, q).astype(np.float64)
    sc_final = float(np.std(err_final))
    return s, sorted(chosen), sc_final


def main() -> None:
    ap = argparse.ArgumentParser(description="Export cruel guesses (non-oracle) into secret_dir.")
    ap.add_argument("--secret_dir", required=True)
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--seeds", default="all", help="Comma list or 'all' (default)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing cruel_guess_*.npy")
    ap.add_argument("--b_cruel", type=int, default=None, help="Override number of ones to place in Icruel")
    ap.add_argument("--method", choices=["greedy_train_std"], default="greedy_train_std")
    args = ap.parse_args()

    secret_dir = Path(args.secret_dir).expanduser().resolve()
    if not secret_dir.is_dir():
        raise SystemExit(f"--secret_dir not found: {secret_dir}")
    h = int(args.h)

    params = _load_params_from_secret_dir(secret_dir)
    q = int(params.get("Q", params.get("q", 0)))
    if q <= 0:
        raise SystemExit(f"Could not infer q from {secret_dir}/params.*")
    sigma = float(params.get("sigma", params.get("SIGMA", 0.0))) or float("nan")
    secret_type = str(params.get("secret_type", params.get("SECR_DISTR", "binary")))

    sample_dump_dir = secret_dir.parent
    train_A_path = sample_dump_dir / "train_A.npy"
    orig_A_path = sample_dump_dir / "orig_A.npy"
    varcut_path = sample_dump_dir / "varcut.json"
    if not train_A_path.exists():
        raise SystemExit(f"Missing train_A.npy at {train_A_path}")
    if not orig_A_path.exists():
        raise SystemExit(f"Missing orig_A.npy at {orig_A_path}")
    if not varcut_path.exists():
        raise SystemExit(f"Missing varcut.json at {varcut_path}")

    varcut = json.loads(varcut_path.read_text())
    if varcut.get("index_space") != "train_A_profile":
        raise SystemExit(f"varcut.index_space mismatch: {varcut.get('index_space')}")
    Icruel = list(map(int, varcut.get("Icruel", [])))

    A_train = np.load(train_A_path, mmap_mode="r")
    origA = np.load(orig_A_path)
    n = int(A_train.shape[1])
    m = int(A_train.shape[0])
    if origA.shape[1] != n:
        raise SystemExit(f"orig_A has N={origA.shape[1]} but train_A has N={n}")

    seeds = _parse_seeds(str(args.seeds), secret_dir, h)
    if not seeds:
        raise SystemExit(f"No seeds found for h={h} under {secret_dir} (use --seeds or check secret files)")

    train_A_md5 = _md5_file(train_A_path)

    meta_path = secret_dir / "cruel_guess_meta.json"
    meta: Dict[str, Any]
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            meta = {}
    else:
        meta = {}
    entries = meta.get("entries", {})
    if not isinstance(entries, dict):
        entries = {}

    meta_base = {
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "secret_dir": str(secret_dir),
        "sample_dump_dir": str(sample_dump_dir),
        "q": int(q),
        "sigma": float(sigma),
        "secret_type": secret_type,
        "train_A_md5": train_A_md5,
        "N": n,
        "m_rows": m,
        "varcut_index_space": varcut.get("index_space"),
        "Icruel_len": int(len(Icruel)),
        "method": str(args.method),
        "space_selection": "train",
        "space_scoring": ["train", "orig"],
        "b_cruel_rule": (
            f"override={int(args.b_cruel)}" if args.b_cruel is not None else "round(h*|Icruel|/N)"
        ),
    }

    for seed in seeds:
        seed = int(seed)
        guess_path = secret_dir / f"cruel_guess_h{h}_seed{seed}.npy"
        key = f"h{h}_seed{seed}"

        train_b_path = secret_dir / f"train_b_{h}_{seed}.npy"
        orig_b_path = secret_dir / f"orig_b_{h}_{seed}.npy"
        if not train_b_path.exists() or not orig_b_path.exists():
            entries[key] = {
                "h": h,
                "seed": seed,
                "status": "missing_b_files",
                "train_b_path": str(train_b_path),
                "orig_b_path": str(orig_b_path),
            }
            continue

        if guess_path.exists() and not bool(args.overwrite):
            entries[key] = {
                "h": h,
                "seed": seed,
                "status": "exists",
                "guess_path": str(guess_path),
            }
            continue

        t0 = time.perf_counter()
        b_train = np.load(train_b_path).astype(np.int64).reshape(-1)
        b_orig = np.load(orig_b_path).astype(np.int64).reshape(-1)
        if b_train.shape[0] != m:
            raise SystemExit(f"train_b rows {b_train.shape[0]} != train_A rows {m} for seed={seed}")
        if b_orig.shape[0] != origA.shape[0]:
            raise SystemExit(f"orig_b rows {b_orig.shape[0]} != orig_A rows {origA.shape[0]} for seed={seed}")

        # Determine budget b_cruel deterministically if not provided.
        if args.b_cruel is not None:
            b_cruel = int(args.b_cruel)
        else:
            b_cruel = int(round(float(h) * (float(len(Icruel)) / float(max(1, n)))))
        b_cruel = max(0, min(b_cruel, len(Icruel)))

        if args.method != "greedy_train_std":
            raise SystemExit(f"Unknown method: {args.method}")

        s_guess, chosen, score_train = _greedy_cruel_guess_train(
            A_train=A_train,
            b_train=b_train,
            q=q,
            Icruel=Icruel,
            b_cruel=b_cruel,
        )

        # Always store as 0/1 vector; CCC runner will interpret as bits for binary, support for non-binary.
        s_guess = s_guess.astype(np.int64, copy=False).reshape(-1)
        guess_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(guess_path, s_guess)

        score_orig = _score_std_error(origA.astype(np.int64), b_orig, s_guess, q)
        runtime_s = float(time.perf_counter() - t0)

        entries[key] = {
            "h": h,
            "seed": seed,
            "status": "ok",
            "guess_path": str(guess_path),
            "b_cruel": int(b_cruel),
            "chosen_Icruel": chosen,
            "train_std_error": float(score_train),
            "orig_std_error": float(score_orig),
            "train_success": bool(score_train < 2.0 * sigma) if np.isfinite(sigma) else None,
            "orig_success": bool(score_orig < 2.0 * sigma) if np.isfinite(sigma) else None,
            "runtime_s": runtime_s,
        }

    meta_out = dict(meta_base)
    meta_out["entries"] = entries
    meta_path.write_text(json.dumps(meta_out, indent=2))
    print(f"Wrote/updated: {meta_path}")


if __name__ == "__main__":
    main()


