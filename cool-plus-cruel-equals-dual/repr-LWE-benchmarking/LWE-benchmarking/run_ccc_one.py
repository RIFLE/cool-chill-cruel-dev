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


def _stable_u32_from_str(s: str) -> int:
    import hashlib

    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)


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


def _complete_icool_rank_red_one_step(
    *,
    A_red: np.ndarray,
    q: int,
    r_after_base: np.ndarray,
    Icool: List[int],
    b_cool: int,
    chunk_cols: int = 16,
) -> Tuple[List[int], List[Dict[str, Any]]]:
    """
    Complete Icool by ranking each cool column independently in *reduced* space:
      pick b_cool indices that minimize std(center(r - center(A_col,q), q)).

    This is a fast heuristic (one-step / non-greedy) and serves as a baseline backend.
    Returns (chosen_cool_idxs, ranking_topk_debug).
    """
    if b_cool <= 0 or not Icool:
        return [], []
    Icool_arr = np.asarray(Icool, dtype=int)
    m_rows = int(r_after_base.shape[0])
    rcol = np.asarray(r_after_base, dtype=np.int64).reshape(m_rows, 1)

    stds = np.empty(len(Icool_arr), dtype=np.float64)
    for start in range(0, len(Icool_arr), int(chunk_cols)):
        cols = Icool_arr[start : start + int(chunk_cols)]
        Ach = np.asarray(A_red[:, cols], dtype=np.int64)
        Ac = _center_mod_q(Ach, q)
        r_new = _center_mod_q(rcol - Ac, q)
        stds[start : start + len(cols)] = r_new.astype(np.float64).std(axis=0)

    pick = int(min(int(b_cool), len(Icool_arr)))
    best_pos = np.argsort(stds)[:pick]
    chosen = sorted(map(int, Icool_arr[best_pos].tolist()))

    # lightweight debug: top-10 ranked cool indices by std
    topk = min(10, len(Icool_arr))
    top_pos = np.argsort(stds)[:topk]
    debug = [{"j": int(Icool_arr[i]), "std_red_after_add": float(stds[i])} for i in top_pos.tolist()]
    return chosen, debug


def _complete_pool_cc_greedy_qsmall(
    *,
    A_red: np.ndarray,
    b_red: np.ndarray,
    q: int,
    s_base: np.ndarray,
    pool_idxs: List[int],
    b_add_cap: int,
    q_small: int = 10,
    max_rows: int = 20000,
    rng: np.random.Generator,
) -> Tuple[List[int], Dict[str, Any]]:
    """
    Cool&Cruel-style greedy completion using the *uncentered* std score on a small modulus.

    This mirrors the C&C idea:
      score(s) = std((A@s - b) mod Q_small)
    and greedily flips bits if the score increases.

    Differences vs C&C:
      - We operate on materialized train_A/train_b (reduced space), not the original RA/RB pipeline.
      - We enforce an optional cap `b_add_cap` (stop once we added this many bits).

    Returns (chosen_idxs, debug_dict).
    """
    q = int(q)
    q_small = int(q_small)
    if q_small <= 0:
        raise ValueError("q_small must be positive")
    if not pool_idxs or int(b_add_cap) <= 0:
        return [], {"q_small": q_small, "rows_used": 0, "chosen": []}

    A = np.asarray(A_red, dtype=np.int64)
    b = np.asarray(b_red, dtype=np.int64).reshape(-1)
    s = (np.asarray(s_base, dtype=np.int64).reshape(-1) != 0).astype(np.int8)
    m = int(A.shape[0])
    if b.shape[0] != m:
        raise ValueError(f"b_red rows {b.shape[0]} != A_red rows {m}")

    # Deterministic row subsample for speed (C&C uses random subsets too).
    max_rows = int(max_rows)
    if max_rows > 0 and max_rows < m:
        rows = np.sort(rng.choice(m, size=max_rows, replace=False).astype(int))
    else:
        rows = np.arange(m, dtype=int)

    pool = list(map(int, pool_idxs))
    # Scale A/b into [0,q_small) in the same spirit as C&C's Q=10 scaling.
    scale = float(q_small) / float(q)
    A_sub = (np.asarray(A[np.asarray(rows, dtype=int)][:, np.asarray(pool, dtype=int)], dtype=np.float32) * scale)  # (r,|pool|)
    b_sub = (np.asarray(b[np.asarray(rows, dtype=int)], dtype=np.float32) * scale)  # (r,)

    # Compute base error in Q_small space: err = (A@s_base - b) % q_small (uncentered).
    # MARK: include contributions from s_base OUTSIDE pool (e.g., cruel bits).
    active = np.flatnonzero(s != 0)
    if active.size:
        A_act = (np.asarray(A[np.asarray(rows, dtype=int)][:, active], dtype=np.float32) * scale)  # (r,|active|)
        As = A_act.sum(axis=1)
    else:
        As = np.zeros((int(rows.shape[0]),), dtype=np.float32)
    err = np.remainder(As - b_sub, float(q_small)).astype(np.float32)
    cur = float(np.std(err.astype(np.float64)))

    chosen: List[int] = []
    # Iterate in deterministic pool order
    for pos, j in enumerate(pool):
        if int(s[j]) != 0:
            continue
        if len(chosen) >= int(b_add_cap):
            break
        col = A_sub[:, pos]
        err2 = np.remainder(err + col, float(q_small)).astype(np.float32)
        sc = float(np.std(err2.astype(np.float64)))
        if sc > cur:
            # accept
            err = err2
            cur = sc
            chosen.append(int(j))

    dbg = {
        "q_small": int(q_small),
        "rows_used": int(rows.shape[0]),
        "b_add_cap": int(b_add_cap),
        "score_final_uncentered_std": float(cur),
        "w_base_active": int(active.size),
        "chosen": chosen,
    }
    return chosen, dbg


def _center_mod_q_float(x: np.ndarray, q: int) -> np.ndarray:
    """
    Center modulo for float arrays: map to (-q/2, q/2].
    """
    qf = float(q)
    half = qf / 2.0
    y = np.remainder(x, qf).astype(np.float32)
    # Put ties at +half into +half (matches int centering used elsewhere, up to float noise).
    y = np.where(y > half, y - qf, y)
    return y


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """
    Numerically stable sigmoid for float64 arrays.
    """
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _lr_predict_proba_fallback(clf, Xs: np.ndarray) -> np.ndarray:
    """
    Fallback LR predict_proba when sklearn version mismatch breaks clf.predict_proba().

    Assumes binary LogisticRegression with coef_ shape (1, d) and intercept_ shape (1,).
    Returns p(y=1) as float64 shape (n,).
    """
    coef = getattr(clf, "coef_", None)
    intercept = getattr(clf, "intercept_", None)
    if coef is None:
        raise RuntimeError("LR fallback: missing clf.coef_")
    coef = np.asarray(coef, dtype=np.float64)
    if coef.ndim == 2 and coef.shape[0] == 1:
        coef = coef.reshape(-1)
    if coef.ndim != 1:
        raise RuntimeError(f"LR fallback: unexpected coef_ shape {coef.shape}")
    if intercept is None:
        b0 = 0.0
    else:
        intercept = np.asarray(intercept, dtype=np.float64).reshape(-1)
        b0 = float(intercept[0]) if intercept.size else 0.0
    logits = np.asarray(Xs, dtype=np.float64) @ coef + b0
    return _sigmoid(logits)


def _complete_pool_cc_linear_qsmall(
    *,
    A_red: np.ndarray,
    b_red: np.ndarray,
    q: int,
    s_base: np.ndarray,
    pool_idxs: List[int],
    q_small: int = 10,
    max_rows: int = 20000,
    rng: np.random.Generator,
    possible_values: Tuple[int, ...] = (1,),
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Cool&Cruel-style linear completion:

      - scale (A,b) into a small modulus Q_small (default 10),
      - fit LinearRegression on centered residual y and centered columns X over `pool_idxs`,
      - normalize coefficients by max |coef|,
      - try a small set of `scales` derived from `possible_values`,
      - pick the candidate minimizing std(center(residual)).

    Returns (full_candidate_vector, debug_dict).
    """
    q = int(q)
    q_small = int(q_small)
    if q_small <= 0:
        raise ValueError("q_small must be positive")

    A = np.asarray(A_red, dtype=np.int64)
    b = np.asarray(b_red, dtype=np.int64).reshape(-1)
    s0 = np.asarray(s_base, dtype=np.int64).reshape(-1)
    n = int(A.shape[1])
    m = int(A.shape[0])
    if s0.shape[0] != n:
        raise ValueError(f"s_base length {s0.shape[0]} != n {n}")
    if b.shape[0] != m:
        raise ValueError(f"b_red rows {b.shape[0]} != A_red rows {m}")

    pool = list(map(int, pool_idxs))
    if not pool:
        return s0.copy(), {"q_small": q_small, "rows_used": 0, "pool_dim": 0}

    max_rows = int(max_rows)
    if max_rows > 0 and max_rows < m:
        rows = np.sort(rng.choice(m, size=max_rows, replace=False).astype(int))
    else:
        rows = np.arange(m, dtype=int)

    # Scale into small modulus domain
    scale = float(q_small) / float(q)
    A_rows = (np.asarray(A[np.asarray(rows, dtype=int)], dtype=np.float32) * scale)  # (r,n)
    b_rows = (np.asarray(b[np.asarray(rows, dtype=int)], dtype=np.float32) * scale)  # (r,)

    # Partial candidate (float32 for matmul)
    partial = np.asarray(s0, dtype=np.float32)
    pred_partial = A_rows @ partial

    # y_ = center((b - A@partial) % Q_small, Q_small)   (matches C&C sign convention)
    y_ = _center_mod_q_float(np.remainder(b_rows - pred_partial, float(q_small)), q_small).astype(np.float32)

    # X_ = center(A[:, pool] % Q_small, Q_small)
    X_ = _center_mod_q_float(np.remainder(A_rows[:, np.asarray(pool, dtype=int)], float(q_small)), q_small).astype(np.float32)

    sigma = float(np.std(X_.reshape(-1).astype(np.float64)))
    if not np.isfinite(sigma) or sigma == 0.0:
        return s0.copy(), {"q_small": q_small, "rows_used": int(rows.shape[0]), "pool_dim": int(len(pool)), "sigma": float(sigma)}

    X = (X_.astype(np.float64) / sigma)
    y = (y_.astype(np.float64) / sigma)

    # Lazy import (keeps startup light)
    from sklearn.linear_model import LinearRegression

    model = LinearRegression()
    model.fit(X, y)
    coefs = np.asarray(model.coef_, dtype=np.float64).reshape(-1)
    max_coef = float(np.max(np.abs(coefs))) if coefs.size else 0.0
    if not np.isfinite(max_coef) or max_coef == 0.0:
        return s0.copy(), {
            "q_small": q_small,
            "rows_used": int(rows.shape[0]),
            "pool_dim": int(len(pool)),
            "sigma": float(sigma),
            "max_coef": float(max_coef),
        }

    coefs = coefs / max_coef
    scales = sorted(set(int(abs(int(v))) for v in possible_values if int(v) != 0)) or [1]

    best_std = float("inf")
    best_full = None
    tried: List[Dict[str, Any]] = []
    for sc in scales:
        full = partial.copy()
        full[np.asarray(pool, dtype=int)] = np.round(coefs * float(sc)).astype(np.float32)
        pred = A_rows @ full
        res = _center_mod_q_float(np.remainder(b_rows - pred, float(q_small)), q_small).astype(np.float64)
        s = float(np.std(res))
        tried.append({"scale": int(sc), "std_centered_qsmall": s})
        if s < best_std:
            best_std = s
            best_full = full.copy()

    if best_full is None:
        best_full = partial.copy()

    out = np.round(best_full).astype(np.int64)
    dbg = {
        "q_small": int(q_small),
        "rows_used": int(rows.shape[0]),
        "pool_dim": int(len(pool)),
        "sigma": float(sigma),
        "max_coef": float(max_coef),
        "tried": tried,
        "best_std_centered_qsmall": float(best_std),
    }
    return out, dbg


def _sample_nearmiss_cruel_guess(
    *,
    secret: np.ndarray,
    Icruel: List[int],
    swaps: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Near-miss cruel guess: swap `swaps` ones<->zeros within cruel indices (keeps weight on cruel fixed).
    Mirrors reproduce.py semantics (zeros become +1).
    """
    s = np.asarray(secret, dtype=np.int64).reshape(-1).copy()
    I = np.asarray(Icruel, dtype=int)
    ones = I[s[I] != 0]
    zeros = I[s[I] == 0]
    swaps = int(swaps)
    swaps = max(0, min(swaps, int(len(ones)), int(len(zeros))))
    flipped: Dict[str, Any] = {"swaps": swaps, "one_to_zero": [], "zero_to_one": []}
    if swaps == 0:
        return s, flipped
    pick_ones = rng.choice(ones, size=swaps, replace=False)
    pick_zeros = rng.choice(zeros, size=swaps, replace=False)
    s[pick_ones] = 0
    s[pick_zeros] = 1
    flipped["one_to_zero"] = pick_ones.tolist()
    flipped["zero_to_one"] = pick_zeros.tolist()
    return s, flipped


def _zone_pr_metrics(
    *,
    true_bits: np.ndarray,
    pred_bits: np.ndarray,
    idxs: Iterable[int],
) -> Dict[str, Any]:
    """
    Precision/recall over a subset of indices, treating "positive" as bit==1.
    Also returns per-zone Hamming mismatch count.
    """
    idx = np.asarray(list(idxs), dtype=int)
    if idx.size == 0:
        return {
            "n": 0,
            "n_true_pos": 0,
            "n_pred_pos": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "precision": None,
            "recall": None,
            "hamming": 0,
        }

    tb = np.asarray(true_bits[idx], dtype=bool)
    pb = np.asarray(pred_bits[idx], dtype=bool)
    tp = int(np.sum(tb & pb))
    n_pred = int(np.sum(pb))
    n_true = int(np.sum(tb))
    fp = int(n_pred - tp)
    fn = int(n_true - tp)
    precision = float(tp / n_pred) if n_pred else None
    recall = float(tp / n_true) if n_true else None
    hamming = int(np.sum(tb != pb))
    return {
        "n": int(idx.size),
        "n_true_pos": n_true,
        "n_pred_pos": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "hamming": hamming,
    }


def _eval_candidate_against_truth(
    *,
    s_true_bits: np.ndarray,
    s_pred_bits: np.ndarray,
    Icruel: List[int],
    Ichill: List[int],
    Icool: List[int],
) -> Dict[str, Any]:
    n = int(s_true_bits.shape[0])
    ham = int(np.sum(np.asarray(s_true_bits, dtype=bool) != np.asarray(s_pred_bits, dtype=bool)))
    all_metrics = _zone_pr_metrics(true_bits=s_true_bits, pred_bits=s_pred_bits, idxs=range(n))
    return {
        "hamming": ham,
        "hamming_frac": float(ham / n) if n else None,
        "exact_recovery": bool(ham == 0),
        "all": all_metrics,
        "zones": {
            "cruel": _zone_pr_metrics(true_bits=s_true_bits, pred_bits=s_pred_bits, idxs=Icruel),
            "chill": _zone_pr_metrics(true_bits=s_true_bits, pred_bits=s_pred_bits, idxs=Ichill),
            "cool": _zone_pr_metrics(true_bits=s_true_bits, pred_bits=s_pred_bits, idxs=Icool),
        },
    }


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


def _stage2_topk_one(Ichill: List[int], p: np.ndarray, k: int) -> List[int]:
    if int(k) <= 0 or len(Ichill) == 0:
        return []
    idx = np.argsort(-p)[: int(k)]
    return [int(Ichill[i]) for i in idx.tolist()]


def _stage2_pick_k_list(*, b_chill: int, ichill: int, h_rem_guess: int, k_delta: int) -> List[int]:
    """
    Choose which chill support sizes (k) to try.
    - Always starts with the nominal b_chill (so L=1 behavior is preserved).
    - If k_delta>0, also tries sizes in [b-d..b+d] clipped to [0..min(ichill,h_rem_guess)] and includes k=0.
    """
    b = int(max(0, b_chill))
    cap = int(max(0, min(int(ichill), int(h_rem_guess))))
    b = int(min(b, cap))
    ks: List[int] = [b]
    d = int(max(0, k_delta))
    if d > 0:
        for k in range(max(0, b - d), min(cap, b + d) + 1):
            if k not in ks:
                ks.append(int(k))
        if 0 not in ks:
            ks.append(0)
        # order by closeness to b (b first already), then smaller k first
        ks_rest = sorted([k for k in ks if k != b], key=lambda k: (abs(int(k) - b), int(k)))
        ks = [b] + ks_rest
    return ks


def _stage2_dedup(cands: List[List[int]]) -> List[List[int]]:
    out: List[List[int]] = []
    seen = set()
    for c in cands:
        key = tuple(sorted(int(x) for x in c))
        if key not in seen:
            seen.add(key)
            out.append(list(key))
    return out


def _stage2_generate_candidates(
    *,
    Ichill: List[int],
    p: np.ndarray,
    b_chill: int,
    h_rem_guess: int,
    mode: str,
    k_delta: int,
    beam_width: int,
    beam_pool: int,
) -> Tuple[List[List[int]], List[int]]:
    """
    Generate chill support candidates.

    Default behavior (k_delta=0): identical to previous implementation (exactly one candidate of size b_chill).
    With k_delta>0: also tries nearby sizes and includes k=0 (empty set).

    Returns (candidates, k_list_used).
    """
    ks = _stage2_pick_k_list(b_chill=b_chill, ichill=len(Ichill), h_rem_guess=h_rem_guess, k_delta=k_delta)
    out: List[List[int]] = []
    if str(mode) == "topk":
        for k in ks:
            out.append(_stage2_topk_one(Ichill, p, int(k)))
    elif str(mode) == "beam":
        # Generate per-k candidate lists and then interleave them.
        #
        # Motivation: b_chill is often small (e.g., 1) but true chill weight can be 0/1/2.
        # If we simply concatenate all k=b candidates first, a small --stage3_max_candidates
        # can starve larger-k candidates (e.g., k=2) and make Stage-2 brittle.
        per_k: List[List[List[int]]] = []
        for k in ks:
            # Current beam enumerator is fixed-size; reuse it per k.
            per_k.append(_stage2_beam(Ichill, p, int(k), beam_width=int(beam_width), pool_size=int(beam_pool)))
        # Round-robin merge: take rank-0 of each k, then rank-1, etc. (ks already ordered by closeness to b_chill).
        i = 0
        while True:
            any_added = False
            for lst in per_k:
                if i < len(lst):
                    out.append(lst[i])
                    any_added = True
            if not any_added:
                break
            i += 1
    else:
        raise ValueError(f"Unknown stage2 mode: {mode}")
    out = _stage2_dedup(out)
    return out, ks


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
    ap.add_argument("--model_joblib", default=None, help="Path to chill_lr.joblib from train_chill_lr.py (required for stage2_policy=lr/shuffle)")
    ap.add_argument("--stage2", choices=["topk", "beam"], default="topk")
    ap.add_argument(
        "--stage2_policy",
        choices=["lr", "shuffle", "random", "slope", "empty"],
        default="lr",
        help="How to score Ichill columns (lr=model p_j, shuffle=shuffle lr p_j, random=uniform, slope=|dv| from varcut, empty=select none)",
    )
    ap.add_argument("--beam_width", type=int, default=64)
    ap.add_argument("--beam_pool", type=int, default=32)
    ap.add_argument(
        "--stage2_k_delta",
        type=int,
        default=0,
        help=(
            "If >0, Stage-2 will also try chill support sizes in [b_chill-d..b_chill+d] (clipped) and include k=0. "
            "This helps when true chill weight varies (prevents LR from harming vs empty-baseline)."
        ),
    )
    ap.add_argument("--b_chill", type=int, default=None, help="Override chill budget (otherwise computed from zone sizes)")
    ap.add_argument("--cruel_guess", choices=["oracle", "zeros", "from_npy", "near_miss", "cruel_topB", "cruel_stream"], default="oracle")
    # Alias (for thesis writeups / convenience)
    ap.add_argument(
        "--cruel_guess_mode",
        choices=["oracle", "zeros", "from_npy", "near_miss", "cruel_topB", "cruel_stream"],
        default=None,
        help="Alias for --cruel_guess",
    )
    ap.add_argument("--cruel_guess_npy", default=None, help="When --cruel_guess=from_npy: path to .npy (may contain {seed} and/or {h})")
    ap.add_argument(
        "--cruel_candidates_npz",
        default=None,
        help="When --cruel_guess=cruel_topB: path/template to cruel_candidates_h{h}_seed{seed}.npz (may contain {seed}/{h})",
    )
    ap.add_argument("--cruel_B_use", type=int, default=None, help="When --cruel_guess=cruel_topB: limit number of candidates evaluated (<=B_out)")
    ap.add_argument(
        "--cruel_dim",
        type=int,
        default=None,
        help="When --cruel_guess=cruel_stream: restrict Stage-1 search to top-D indices of Icruel (varcut order). Default: full Icruel.",
    )
    ap.add_argument(
        "--score_mode",
        default="score_centered_min",
        choices=["score_centered_min", "score_uncentered_max"],
        help="When --cruel_guess=cruel_stream: Stage-1 score objective used to rank candidates.",
    )
    ap.add_argument("--check_every", type=int, default=0, help="When --cruel_guess=cruel_stream: check cadence in Stage-1 batches (0=disabled).")
    ap.add_argument("--topK", type=int, default=64, help="When --cruel_guess=cruel_stream: maintain and check top-K Stage-1 candidates.")
    ap.add_argument("--stage1_batch_size", type=int, default=256, help="When --cruel_guess=cruel_stream: number of candidates per scoring batch.")
    ap.add_argument("--cruel_b_list", default=None, help="When --cruel_guess=cruel_stream: comma list of b (weight) values to enumerate over.")
    ap.add_argument("--cruel_b_delta", type=int, default=0, help="When --cruel_guess=cruel_stream: b range [k0-d..k0+d] around k0=round(h*D/N).")
    ap.add_argument(
        "--oracle_stage1_trace",
        type=int,
        default=0,
        help=(
            "Oracle/debug only: when --cruel_guess=cruel_stream, write a JSONL trace under the per-seed output dir "
            "logging whether the true cruel-prefix mask is in Top-K at each check, with its rank/score. "
            "This uses the cached true secret, so keep it for debugging only."
        ),
    )
    ap.add_argument("--near_miss_swaps", type=int, default=1, help="When --cruel_guess=near_miss: number of 1<->0 swaps inside Icruel")
    ap.add_argument("--near_miss_variant", type=int, default=0, help="When --cruel_guess=near_miss: variant id (affects RNG seed)")
    ap.add_argument(
        "--stage3",
        choices=["off", "complete_verify", "cool_rank_red", "cc_greedy_qsmall", "cc_linear_qsmall"],
        default="complete_verify",
    )
    ap.add_argument("--stage3_max_candidates", type=int, default=32, help="Max Stage-2 candidates to complete/verify (beam safety)")
    ap.add_argument("--chill_topL", type=int, default=None, help="Alias for --stage3_max_candidates (how many Stage-2 candidates to try).")
    ap.add_argument(
        "--cc_q_small",
        type=int,
        default=10,
        help="When --stage3=cc_greedy_qsmall: small modulus used for C&C-style scoring (default 10).",
    )
    ap.add_argument(
        "--cc_max_rows",
        type=int,
        default=20000,
        help="When --stage3=cc_greedy_qsmall: row subsample size for greedy scoring (0=all).",
    )
    ap.add_argument("--runs_dir", default="runs", help="Root output directory (default ./runs)")
    ap.add_argument("--run_id", default=None, help="Run id (subdir under runs/). Default is UTC timestamp.")
    args = ap.parse_args()
    if args.cruel_guess_mode is not None:
        args.cruel_guess = args.cruel_guess_mode
    if args.chill_topL is not None:
        args.stage3_max_candidates = int(args.chill_topL)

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

    train_A_md5 = _md5_file(train_A_path)
    A_red = np.load(train_A_path, mmap_mode="r")
    origA = np.load(origA_path)
    varcut = json.loads(varcut_path.read_text())

    if varcut.get("index_space") != "train_A_profile":
        raise SystemExit(f"varcut.index_space mismatch: {varcut.get('index_space')}")

    Icruel = list(map(int, varcut.get("Icruel", [])))
    Ichill = list(map(int, varcut.get("Ichill", [])))
    Icool = list(map(int, varcut.get("Icool", [])))
    # Allow a 2-zone "C&C baseline" run where Ichill is empty, but only if stage2_policy=empty.
    if (not Ichill) and str(args.stage2_policy) != "empty":
        raise SystemExit(
            "Ichill is empty; CCC Stage-2 has no columns to score.\n"
            "Fix: recompute varcut with a non-empty chill region, or run a 2-zone baseline with --stage2_policy empty."
        )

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

    needs_model = bool(args.stage2_policy in ("lr", "shuffle"))
    clf = None
    scaler = None
    n_features_expected = 0
    t_model_load = 0.0
    model_path = None
    if needs_model:
        if not args.model_joblib:
            raise SystemExit("--model_joblib is required for --stage2_policy=lr/shuffle")
        t_model0 = time.perf_counter()
        import joblib

        model_path = Path(args.model_joblib).expanduser().resolve()
        pack = joblib.load(model_path)
        clf = pack["model"] if isinstance(pack, dict) and "model" in pack else pack
        scaler = (pack.get("scaler") if isinstance(pack, dict) else None) or None
        n_features_expected = int(
            getattr(scaler, "n_features_in_", 0) if scaler is not None else (getattr(clf, "n_features_in_", 0) or 0)
        )
        t_model_load = time.perf_counter() - t_model0

    # Build features: choose f4_mode based on expected feature dimension
    v_raw = np.asarray(varcut.get("v_raw", []), dtype=float)
    v_smooth = np.asarray(varcut.get("v_smooth", []), dtype=float)

    def build_X_for_mode(f4_mode: str, *, b_red: np.ndarray, r: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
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
        seed_dir = runs_root / f"seed{seed_i}"
        seed_dir.mkdir(parents=True, exist_ok=True)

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

        # Baseline sanity scores on (origA, origB)
        score_true = _score_std_error(origA.astype(np.int64), origB, s_true.astype(np.int64), q)
        score_zero = _score_std_error(origA.astype(np.int64), origB, np.zeros_like(s_true, dtype=np.int64), q)

        # Shared per-seed stats (used for Stage-2 budgets/metrics)
        h_total = int(np.sum(s_bits != 0))
        n_pos = int(np.sum(s_bits[np.asarray(Ichill, dtype=int)] != 0)) if Ichill else 0

        # Streaming/eval accumulators (so cruel_stream can check while enumerating)
        best_overall: Dict[str, Any] = {}
        best_cruel_rank: int | None = None
        success_any_over_B = False
        verify_count = 0
        t_residual = 0.0
        t_feat = 0.0
        t_pred = 0.0
        t_stage2 = 0.0
        t_stage3 = 0.0
        cruel_summary: List[Dict[str, Any]] = []
        evaluated_keys: set[tuple[int, ...]] = set()
        # If Stage-1 candidates were generated by an external exporter (bf/beam),
        # record its metadata so timing is comparable vs baselines.
        stage1_export_elapsed_s: float | None = None
        stage1_export_meta_compact: Dict[str, Any] | None = None
        # If we run Stage-1 on only a prefix of Icruel (cruel_stream with --cruel_dim < |Icruel|),
        # the *remaining* cruel indices must be completable later, otherwise exact recovery is impossible.
        Icruel_rest_for_completion: List[int] = []
        if str(args.cruel_guess) == "cruel_stream" and args.cruel_dim is not None:
            try:
                D0 = int(args.cruel_dim)
                if 0 < D0 < int(len(Icruel)):
                    Icruel_rest_for_completion = list(map(int, Icruel[D0:]))
            except Exception:
                Icruel_rest_for_completion = []

        def _cand_key(s_hat_cruel: np.ndarray) -> tuple[int, ...]:
            return tuple(np.flatnonzero(np.asarray(s_hat_cruel, dtype=np.int64) != 0).tolist())

        def _eval_one_candidate(cand: Dict[str, Any]) -> bool:
            """
            Evaluate one cruel candidate via Stage-2 (chill) and optional Stage-3 (cool completion).
            Returns True if we should stop early (first verified success).
            """
            nonlocal best_overall, best_cruel_rank, success_any_over_B, verify_count
            nonlocal t_residual, t_feat, t_pred, t_stage2, t_stage3, cruel_summary, evaluated_keys

            rank = int(cand.get("rank", 0) or 0)
            s_hat_cruel = np.asarray(cand["s_hat"], dtype=np.int64).reshape(-1)
            key = _cand_key(s_hat_cruel)
            if key in evaluated_keys:
                return False
            evaluated_keys.add(key)

            # Residual for this cruel candidate
            t1 = time.perf_counter()
            Icr = np.asarray(Icruel, dtype=int)
            dot = np.asarray(A_red[:, Icr], dtype=np.int64) @ s_hat_cruel[Icr] if len(Icr) else np.zeros_like(b_red)
            r = _center_mod_q(b_red - dot, q)
            t_residual += time.perf_counter() - t1

            # Stage-2 scoring over Ichill for this residual
            t3 = time.perf_counter()
            f4_mode_used = None
            j_order = np.asarray(Ichill, dtype=int)
            X = None
            p = None
            model_features = None
            if args.stage2_policy in ("lr", "shuffle"):
                assert clf is not None
                X0, j0 = build_X_for_mode("std_delta", b_red=b_red, r=r)
                f4_mode_used = "std_delta"
                if n_features_expected and X0.shape[1] != n_features_expected:
                    X2, j2 = build_X_for_mode("none", b_red=b_red, r=r)
                    if X2.shape[1] == n_features_expected:
                        X0, j0 = X2, j2
                        f4_mode_used = "none"
                    else:
                        raise SystemExit(
                            f"Model expects {n_features_expected} features, but got X dims {X0.shape[1]} (std_delta) and {X2.shape[1]} (none). "
                            "Make sure you pass the matching model (drop_f4 vs f4)."
                        )
                X = X0
                j_order = j0.astype(int)
                model_features = int(X0.shape[1])
                t_feat += time.perf_counter() - t3
                t4 = time.perf_counter()
                Xs = scaler.transform(X0) if scaler is not None else X0
                try:
                    p0 = clf.predict_proba(Xs)[:, 1].astype(float)
                except Exception:
                    # Common failure mode: sklearn version mismatch (e.g., model trained under 1.8, inferred under 1.5)
                    # where LogisticRegression.multi_class was removed/added.
                    if getattr(getattr(clf, "__class__", None), "__name__", "") == "LogisticRegression":
                        p0 = _lr_predict_proba_fallback(clf, Xs).astype(float)
                    else:
                        raise
                if args.stage2_policy == "shuffle":
                    rng = np.random.default_rng(_stable_u32_from_str(f"{train_A_md5}:{int(seed_i)}:shuffle:{rank}"))
                    p0 = p0[rng.permutation(len(p0))]
                p = p0
                t_pred += time.perf_counter() - t4
            elif args.stage2_policy == "random":
                t_feat += time.perf_counter() - t3
                rng = np.random.default_rng(_stable_u32_from_str(f"{train_A_md5}:{int(seed_i)}:random:{rank}"))
                p = rng.random(len(Ichill)).astype(float)
                p = np.clip(p, 1e-6, 1.0 - 1e-6)
            elif args.stage2_policy == "slope":
                t_feat += time.perf_counter() - t3
                vs = v_smooth if len(v_smooth) == int(A_red.shape[1]) else (v_raw if len(v_raw) == int(A_red.shape[1]) else None)
                if vs is None:
                    raise SystemExit("stage2_policy=slope requires varcut v_smooth or v_raw arrays of length N")
                vs = np.asarray(vs, dtype=float).reshape(-1)
                dv = np.zeros_like(vs, dtype=float)
                if len(vs) >= 2:
                    dv[0] = vs[1] - vs[0]
                    dv[-1] = vs[-1] - vs[-2]
                if len(vs) >= 3:
                    dv[1:-1] = 0.5 * (vs[2:] - vs[:-2])
                raw = np.abs(dv[np.asarray(Ichill, dtype=int)]).astype(float)
                mx = float(np.max(raw)) if raw.size else 0.0
                p = (raw / mx) if mx > 0 else np.ones_like(raw, dtype=float) * 1e-3
                p = np.clip(p, 1e-6, 1.0 - 1e-6)
            elif args.stage2_policy == "empty":
                t_feat += time.perf_counter() - t3
                p = np.zeros(0, dtype=float)
                j_order = np.zeros(0, dtype=int)
            else:
                raise SystemExit(f"Unknown stage2_policy: {args.stage2_policy}")

            h_cruel_guess = int(np.sum(s_hat_cruel[np.asarray(Icruel, dtype=int)] != 0)) if Icruel else 0
            h_rem_guess = max(0, int(h_total) - int(h_cruel_guess))
            b_chill = int(args.b_chill) if args.b_chill is not None else _budget_b_chill(
                h_total,
                h_cruel_guess,
                ichill=len(Ichill),
                icool=len(Icool),
            )
            if args.stage2_policy == "empty":
                b_chill = 0

            y_true_chill = s_bits[np.asarray(Ichill, dtype=int)]
            if b_chill <= 0 or n_pos == 0 or p is None or len(p) == 0:
                recall = None
                hit_rate = None
            else:
                top_idx = np.argsort(-p)[:b_chill]
                tp = int(np.sum(y_true_chill[top_idx] != 0))
                recall = float(tp / n_pos) if n_pos else None
                hit_rate = float(tp / b_chill) if b_chill else None

            # Stage-2 candidate supports
            t5 = time.perf_counter()
            if args.stage2_policy == "empty":
                chill_cands = [[]]
                k_list_used = [0]
            else:
                chill_cands, k_list_used = _stage2_generate_candidates(
                    Ichill=Ichill,
                    p=p if p is not None else np.zeros(0, dtype=float),
                    b_chill=b_chill,
                    h_rem_guess=h_rem_guess,
                    mode=str(args.stage2),
                    k_delta=int(args.stage2_k_delta),
                    beam_width=int(args.beam_width),
                    beam_pool=int(args.beam_pool),
                )
            t_stage2 += time.perf_counter() - t5

            # Build base candidate: cruel + chosen chill (first candidate only)
            chill_idxs0 = chill_cands[0] if chill_cands else []
            s_base_for_score = np.zeros_like(s_true, dtype=np.int64)
            if Icruel:
                s_base_for_score[np.asarray(Icruel, dtype=int)] = s_hat_cruel[np.asarray(Icruel, dtype=int)]
            if chill_idxs0:
                s_base_for_score[np.asarray(chill_idxs0, dtype=int)] = 1
            score_base = _score_std_error(origA.astype(np.int64), origB, s_base_for_score, q)
            base_success = bool(np.isfinite(sigma) and (score_base < 2.0 * sigma)) if np.isfinite(sigma) else False

            # Stage-3 completion (optional)
            success_any = False
            best_pair = {"chill": [], "cool": []}
            best_score = float("inf")
            candidates: List[Candidate] = []
            cool_rank_red_top = None
            t6 = time.perf_counter()
            if args.stage3 != "off":
                chill_cands_eval = chill_cands[: max(1, int(args.stage3_max_candidates))] if chill_cands else [[]]
                # Baseline mode: if stage2_policy=empty, treat the whole noncruel region as "cool completion"
                # (equivalent to disabling Chill and completing over (Ichill ∪ Icool)).
                # IMPORTANT: if we used only a prefix of Icruel for brute-force (cruel_dim < |Icruel|),
                # include the remaining cruel indices in the completion pool (C&C-style bf_dim vs complement).
                if str(args.stage2_policy) != "empty":
                    completion_pool = sorted(set(map(int, Icruel_rest_for_completion + Icool)))
                else:
                    completion_pool = sorted(set(map(int, Icruel_rest_for_completion + Ichill + Icool)))
                for chill_idxs in chill_cands_eval:
                    # Candidate-specific completion budget: enforce total weight (when feasible).
                    b_cool = max(0, h_total - h_cruel_guess - int(len(chill_idxs)))
                    s_base = np.zeros_like(s_true, dtype=np.int64)
                    if Icruel:
                        s_base[np.asarray(Icruel, dtype=int)] = s_hat_cruel[np.asarray(Icruel, dtype=int)]
                    if chill_idxs:
                        s_base[np.asarray(chill_idxs, dtype=int)] = 1
                    if args.stage3 == "complete_verify":
                        s_full, cool_idxs, trace = _complete_icool_greedy_by_orig_score(
                            origA=origA.astype(np.int64),
                            origB=origB,
                            q=q,
                            s_base=s_base,
                            Icool=completion_pool,
                            b_cool=b_cool,
                        )
                    elif args.stage3 == "cool_rank_red":
                        Icr = np.asarray(Icruel, dtype=int)
                        r_base = _center_mod_q(
                            b_red
                            - (np.asarray(A_red[:, Icr], dtype=np.int64) @ s_hat_cruel[Icr] if len(Icr) else 0)
                            - (np.asarray(A_red[:, np.asarray(chill_idxs, dtype=int)], dtype=np.int64).sum(axis=1) if chill_idxs else 0),
                            q,
                        )
                        cool_idxs, top_dbg = _complete_icool_rank_red_one_step(
                            A_red=np.asarray(A_red, dtype=np.int64),
                            q=q,
                            r_after_base=r_base,
                            Icool=completion_pool,
                            b_cool=b_cool,
                        )
                        if cool_rank_red_top is None:
                            cool_rank_red_top = top_dbg
                        s_full = s_base.copy()
                        if cool_idxs:
                            s_full[np.asarray(cool_idxs, dtype=int)] = 1
                        trace = []
                    elif args.stage3 == "cc_greedy_qsmall":
                        # C&C-style greedy completion on small modulus (uncentered std, maximize).
                        seed_u32 = _stable_u32_from_str(
                            f"{train_A_md5}:{int(seed_i)}:cc_greedy_qsmall:{int(args.cc_q_small)}:{int(args.cc_max_rows)}"
                        )
                        rng_cc = np.random.default_rng(seed_u32)
                        cool_idxs, cc_dbg = _complete_pool_cc_greedy_qsmall(
                            A_red=np.asarray(A_red, dtype=np.int64),
                            b_red=np.asarray(b_red, dtype=np.int64),
                            q=q,
                            s_base=s_base,
                            pool_idxs=completion_pool,
                            b_add_cap=b_cool,
                            q_small=int(args.cc_q_small),
                            max_rows=int(args.cc_max_rows),
                            rng=rng_cc,
                        )
                        trace = [cc_dbg]
                        s_full = s_base.copy()
                        if cool_idxs:
                            s_full[np.asarray(cool_idxs, dtype=int)] = 1
                    elif args.stage3 == "cc_linear_qsmall":
                        # C&C-style linear regression completion on small modulus.
                        seed_u32 = _stable_u32_from_str(
                            f"{train_A_md5}:{int(seed_i)}:cc_linear_qsmall:{int(args.cc_q_small)}:{int(args.cc_max_rows)}"
                        )
                        rng_cc = np.random.default_rng(seed_u32)
                        s_full, cc_dbg = _complete_pool_cc_linear_qsmall(
                            A_red=np.asarray(A_red, dtype=np.int64),
                            b_red=np.asarray(b_red, dtype=np.int64),
                            q=q,
                            s_base=s_base,
                            pool_idxs=completion_pool,
                            q_small=int(args.cc_q_small),
                            max_rows=int(args.cc_max_rows),
                            rng=rng_cc,
                            possible_values=(1,) if secret_type == "binary" else (1,),
                        )
                        cool_idxs = sorted(int(j) for j in completion_pool if int(s_full[int(j)]) != 0)
                        trace = [cc_dbg]
                    else:
                        raise SystemExit(f"Unknown stage3 backend: {args.stage3}")
                    score = _score_std_error(origA.astype(np.int64), origB, s_full, q)
                    verify_count += 1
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
            t_stage3 += time.perf_counter() - t6

            # Evaluation-only metrics for this cruel candidate's base/final
            s_true_bits_eval = (np.asarray(s_bits, dtype=np.int64) != 0)
            s_base_bits_eval = (np.asarray(s_base_for_score, dtype=np.int64) != 0)
            eval_base = _eval_candidate_against_truth(
                s_true_bits=s_true_bits_eval,
                s_pred_bits=s_base_bits_eval,
                Icruel=Icruel,
                Ichill=Ichill,
                Icool=Icool,
            )
            eval_final = None
            if args.stage3 != "off":
                s_final_for_eval = np.zeros_like(s_true, dtype=np.int64)
                if Icruel:
                    s_final_for_eval[np.asarray(Icruel, dtype=int)] = s_hat_cruel[np.asarray(Icruel, dtype=int)]
                if best_pair.get("chill"):
                    s_final_for_eval[np.asarray(best_pair["chill"], dtype=int)] = 1
                if best_pair.get("cool"):
                    s_final_for_eval[np.asarray(best_pair["cool"], dtype=int)] = 1
                s_final_bits_eval = (np.asarray(s_final_for_eval, dtype=np.int64) != 0)
                eval_final = _eval_candidate_against_truth(
                    s_true_bits=s_true_bits_eval,
                    s_pred_bits=s_final_bits_eval,
                    Icruel=Icruel,
                    Ichill=Ichill,
                    Icool=Icool,
                )

            # Determine "success" for this cruel candidate (based on stage3 mode)
            cand_success = bool(success_any) if args.stage3 != "off" else bool(base_success)

            cruel_summary.append(
                {
                    "rank": rank,
                    "score_red": cand.get("score_red"),
                    "score_orig": cand.get("score_orig"),
                    "cruel_recall_Icruel": cand.get("cruel_recall_Icruel"),
                    "cruel_hamming_Icruel": cand.get("cruel_hamming_Icruel"),
                    "h_cruel_guess": h_cruel_guess,
                    "b_chill": int(b_chill),
                    "stage2_recall_at_b_chill": recall,
                    "stage2_hit_rate_at_b_chill": hit_rate,
                    "score_base_std_error": float(score_base),
                    "base_success": bool(base_success) if np.isfinite(sigma) else None,
                    "stage3_success_any": bool(success_any) if args.stage3 != "off" else None,
                    "stage3_best_score_std_error": float(best_score) if args.stage3 != "off" else None,
                }
            )

            # Update best-overall record (best score for stage3, else best base score)
            if args.stage3 == "off":
                metric_score = float(score_base)
            else:
                metric_score = float(best_score) if np.isfinite(best_score) else float("inf")
            if (not best_overall) or (metric_score < float(best_overall.get("metric_score", float("inf")))):
                best_overall = {
                    "rank": rank,
                    "metric_score": metric_score,
                    "s_hat_cruel": s_hat_cruel,
                    "f4_mode_used": f4_mode_used,
                    "model_features": model_features,
                    "n_stage2_candidates": int(len(chill_cands)) if chill_cands is not None else None,
                    "k_list_used": k_list_used if "k_list_used" in locals() else None,
                    "p": p,
                    "j_order": j_order,
                    "b_chill": int(b_chill),
                    "recall": recall,
                    "hit_rate": hit_rate,
                    "score_base": float(score_base),
                    "base_chill": chill_idxs0,
                    "candidates": candidates,
                    "best_pair": best_pair,
                    "best_score": best_score,
                    "cool_rank_red_top": cool_rank_red_top,
                    "eval_base": eval_base,
                    "eval_final": eval_final,
                }

            if cand_success and (best_cruel_rank is None):
                best_cruel_rank = int(rank)
                success_any_over_B = True
                # Ensure the "best_overall" candidate we report corresponds to the first success.
                best_overall = {
                    "rank": rank,
                    "metric_score": metric_score,
                    "s_hat_cruel": s_hat_cruel,
                    "f4_mode_used": f4_mode_used,
                    "model_features": model_features,
                    "n_stage2_candidates": int(len(chill_cands)) if chill_cands is not None else None,
                    "k_list_used": k_list_used if "k_list_used" in locals() else None,
                    "p": p,
                    "j_order": j_order,
                    "b_chill": int(b_chill),
                    "recall": recall,
                    "hit_rate": hit_rate,
                    "score_base": float(score_base),
                    "base_chill": chill_idxs0,
                    "candidates": candidates,
                    "best_pair": best_pair,
                    "best_score": best_score,
                    "cool_rank_red_top": cool_rank_red_top,
                    "eval_base": eval_base,
                    "eval_final": eval_final,
                }
                # Stop early at first success
                return True

            return False

        # Stage-1: build a *list* of cruel candidates to try (ranked).
        # Each entry: {"rank": 1-based, "s_hat": np.ndarray(N,), "meta": {...}, "score_red": float|None, "score_orig": float|None}
        cruel_candidates: List[Dict[str, Any]] = []
        cruel_meta: Dict[str, Any] = {"mode": args.cruel_guess}
        stage1_exporter_meta: Dict[str, Any] | None = None

        def _load_single_guess(path: Path) -> np.ndarray:
            g0 = np.load(path)
            g0 = np.asarray(g0)
            if g0.ndim == 2 and g0.shape[1] == s_true.shape[0]:
                g0 = g0[0]
            g0 = np.asarray(g0, dtype=np.int64).reshape(-1)
            if g0.shape[0] != s_true.shape[0]:
                raise SystemExit(f"cruel guess length {g0.shape[0]} != N {s_true.shape[0]} at {path}")
            if secret_type == "binary":
                g0 = (g0 != 0).astype(np.int64)
            # enforce support-only outside Icruel
            g = np.zeros_like(g0, dtype=np.int64)
            if Icruel:
                idx = np.asarray(Icruel, dtype=int)
                g[idx] = g0[idx]
            return g

        if args.cruel_guess == "oracle":
            s_hat = np.zeros_like(s_true, dtype=np.int64)
            if Icruel:
                s_hat[np.asarray(Icruel, dtype=int)] = s_true[np.asarray(Icruel, dtype=int)]
            cruel_candidates = [{"rank": 1, "s_hat": s_hat, "meta": {"mode": "oracle"}, "score_red": None, "score_orig": None}]
        elif args.cruel_guess == "zeros":
            s_hat = np.zeros_like(s_true, dtype=np.int64)
            cruel_candidates = [{"rank": 1, "s_hat": s_hat, "meta": {"mode": "zeros"}, "score_red": None, "score_orig": None}]
        elif args.cruel_guess == "from_npy":
            if not args.cruel_guess_npy:
                raise SystemExit("--cruel_guess_npy is required when --cruel_guess=from_npy")
            templ = str(args.cruel_guess_npy)
            path_str = templ.format(seed=int(seed_i), h=int(h)) if ("{seed}" in templ or "{h}" in templ) else templ
            guess_path = Path(path_str).expanduser().resolve()
            if not guess_path.exists():
                raise SystemExit(f"--cruel_guess_npy not found: {guess_path}")
            # Optional safety: if meta exists, ensure this guess matches this instance's train_A.
            try:
                meta_path = secret_dir / "cruel_guess_meta.json"
                if meta_path.exists():
                    meta = json.loads(meta_path.read_text())
                    md5m = meta.get("train_A_md5")
                    if md5m and str(md5m) != str(train_A_md5):
                        raise SystemExit(
                            "cruel_guess_meta.json train_A_md5 mismatch (likely mixing guesses across instances).\n"
                            f"meta train_A_md5: {md5m}\n"
                            f"this train_A_md5: {train_A_md5}\n"
                            f"meta path: {meta_path}\n"
                            f"guess path: {guess_path}"
                        )
            except SystemExit:
                raise
            except Exception:
                pass
            s_hat = _load_single_guess(guess_path)
            cruel_candidates = [
                {"rank": 1, "s_hat": s_hat, "meta": {"mode": "from_npy", "path": str(guess_path)}, "score_red": None, "score_orig": None}
            ]
        elif args.cruel_guess == "near_miss":
            # Deterministic per (instance, seed, variant) so sweeps are reproducible.
            seed_u32 = _stable_u32_from_str(f"{train_A_md5}:{int(seed_i)}:{int(args.near_miss_variant)}")
            rng = np.random.default_rng(seed_u32)
            s_nm, flips = _sample_nearmiss_cruel_guess(secret=s_true, Icruel=Icruel, swaps=int(args.near_miss_swaps), rng=rng)
            s_hat = np.zeros_like(s_true, dtype=np.int64)
            if Icruel:
                idx = np.asarray(Icruel, dtype=int)
                s_hat[idx] = s_nm[idx]
            cruel_candidates = [
                {
                    "rank": 1,
                    "s_hat": s_hat,
                    "meta": {"mode": "near_miss", "near_miss_swaps": int(args.near_miss_swaps), "near_miss_variant": int(args.near_miss_variant), "flips": flips},
                    "score_red": None,
                    "score_orig": None,
                }
            ]
        elif args.cruel_guess == "cruel_topB":
            templ = args.cruel_candidates_npz
            if templ is None:
                templ = str(secret_dir / "cruel_candidates_h{h}_seed{seed}.npz")
            templ = str(templ)
            path_str = templ.format(seed=int(seed_i), h=int(h)) if ("{seed}" in templ or "{h}" in templ) else templ
            cand_path = Path(path_str).expanduser().resolve()
            if not cand_path.exists():
                raise SystemExit(f"--cruel_candidates_npz not found: {cand_path}")
            pack = np.load(cand_path, allow_pickle=False)
            cands = np.asarray(pack["cands"])
            scores_red = np.asarray(pack["scores_red"], dtype=float).reshape(-1)
            scores_orig = np.asarray(pack["scores_orig"], dtype=float).reshape(-1) if ("scores_orig" in pack.files) else None
            b_per = np.asarray(pack["b_cruel_per_cand"], dtype=int).reshape(-1) if ("b_cruel_per_cand" in pack.files) else None
            meta_json = pack["meta_json"].item() if ("meta_json" in pack.files) else None
            meta_obj = json.loads(meta_json) if meta_json else {}
            stage1_exporter_meta = meta_obj
            md5m = meta_obj.get("train_A_md5")
            if md5m and str(md5m) != str(train_A_md5):
                raise SystemExit(
                    "cruel_candidates train_A_md5 mismatch (likely mixing candidates across instances).\n"
                    f"meta train_A_md5: {md5m}\n"
                    f"this train_A_md5: {train_A_md5}\n"
                    f"cand path: {cand_path}"
                )
            if cands.ndim != 2 or cands.shape[1] != s_true.shape[0]:
                raise SystemExit(f"cruel_candidates cands shape must be (B,N); got {cands.shape} at {cand_path}")
            # Candidate ordering:
            # - Default: sort by scores_red in the intended direction (deterministic).
            # - If exporter already produced a *meaningful mixed-b ordering* (e.g., per-b balanced round-robin),
            #   preserve the file order to avoid reintroducing large-b domination.
            candidate_order = str(meta_obj.get("candidate_order") or "").strip().lower()
            merge_mode = str(meta_obj.get("merge_mode") or "").strip().lower()
            preserve_order = candidate_order in {"as_exported", "balanced_round_robin", "per_b_balanced"} or merge_mode in {"per_b_balanced"}
            if not preserve_order:
                score_mode = str(meta_obj.get("score_mode") or "score_centered_min")
                if score_mode == "score_uncentered_max":
                    order = np.lexsort((np.arange(len(scores_red)), -scores_red))
                else:
                    order = np.lexsort((np.arange(len(scores_red)), scores_red))
                cands = cands[order]
                scores_red = scores_red[order]
                if scores_orig is not None:
                    scores_orig = scores_orig[order]
                if b_per is not None and b_per.shape[0] == cands.shape[0]:
                    b_per = b_per[order]
            B_total = int(cands.shape[0])
            B_use = int(args.cruel_B_use) if args.cruel_B_use is not None else B_total
            B_use = max(1, min(B_use, B_total))
            # Stash exporter metadata (timing + budget) for provenance/timing comparability.
            try:
                if isinstance(meta_obj, dict) and meta_obj:
                    # NOTE: keep this compact; full meta is stored inside the candidates NPZ.
                    stage1_export_meta_compact = {
                        "method": meta_obj.get("method"),
                        "q_small": meta_obj.get("q_small"),
                        "Q_use": meta_obj.get("Q_use"),
                        "rows_used": meta_obj.get("rows_used"),
                        "max_rows": meta_obj.get("max_rows"),
                        "batch_size": meta_obj.get("batch_size"),
                        "device": meta_obj.get("device"),
                        "compile_bf": meta_obj.get("compile_bf"),
                        "merge_mode": meta_obj.get("merge_mode"),
                        "candidate_order": meta_obj.get("candidate_order"),
                        "b_cruel_list": meta_obj.get("b_cruel_list"),
                        "b_cruel": meta_obj.get("b_cruel"),
                        "elapsed_sec": meta_obj.get("elapsed_sec"),
                        "total_batches": meta_obj.get("total_batches"),
                    }
                    if isinstance(meta_obj.get("elapsed_sec"), (int, float)):
                        stage1_export_elapsed_s = float(meta_obj.get("elapsed_sec"))
            except Exception:
                stage1_export_meta_compact = None
                stage1_export_elapsed_s = None
            cruel_meta.update(
                {
                    "mode": "cruel_topB",
                    "candidates_path": str(cand_path),
                    "B_out": B_total,
                    "B_use": B_use,
                    "candidates_meta": {
                        "b_cruel": meta_obj.get("b_cruel"),
                        "b_cruel_list": meta_obj.get("b_cruel_list"),
                        "b_cruel_k0": meta_obj.get("b_cruel_k0"),
                        "cancel_noncruel": meta_obj.get("cancel_noncruel"),
                        "out_tag": meta_obj.get("out_tag"),
                        "out_dir": meta_obj.get("out_dir"),
                    },
                    "exporter_meta": stage1_export_meta_compact,
                }
            )
            for i in range(B_use):
                s_hat = np.asarray(cands[i], dtype=np.int64).reshape(-1)
                # enforce bits/support on Icruel only
                s2 = np.zeros_like(s_hat, dtype=np.int64)
                if Icruel:
                    idx = np.asarray(Icruel, dtype=int)
                    s2[idx] = (s_hat[idx] != 0).astype(np.int64) if secret_type == "binary" else (s_hat[idx] != 0).astype(np.int64)
                cruel_candidates.append(
                    {
                        "rank": i + 1,
                        "s_hat": s2,
                        "meta": {"mode": "cruel_topB", "rank": i + 1, "b_cruel": int(b_per[i]) if b_per is not None else None},
                        "score_red": float(scores_red[i]) if i < len(scores_red) else None,
                        "score_orig": float(scores_orig[i]) if (scores_orig is not None and i < len(scores_orig)) else None,
                    }
                )
        elif args.cruel_guess == "cruel_stream":
            # Streaming Stage-1: enumerate candidates in batches over a restricted cruel prefix and
            # periodically run Chill->Cool verification on the current topK (Cool&Cruel-style cadence).
            if not Icruel:
                raise SystemExit("Icruel is empty; cannot run cruel_stream.")
            Icruel_full = list(map(int, Icruel))
            D = int(args.cruel_dim) if args.cruel_dim is not None else int(len(Icruel_full))
            D = max(1, min(D, int(len(Icruel_full))))
            Icruel_use = Icruel_full[:D]

            score_mode = str(args.score_mode)
            if score_mode not in ("score_centered_min", "score_uncentered_max"):
                raise SystemExit(f"Unknown --score_mode: {score_mode}")
            want_max = bool(score_mode == "score_uncentered_max")

            # Determine b list (weight range) on the restricted Icruel prefix.
            N = int(s_true.shape[0])
            k0 = int(round(float(h) * float(D) / float(N))) if N > 0 else 0
            b_list: List[int] = []
            if args.cruel_b_list:
                for part in str(args.cruel_b_list).split(","):
                    part = part.strip()
                    if part:
                        b_list.append(int(part))
            elif int(args.cruel_b_delta) > 0:
                d = int(args.cruel_b_delta)
                b_list = list(range(max(0, k0 - d), min(D, k0 + d) + 1))
            else:
                b_list = [k0]
            b_list = [int(max(0, min(D, bb))) for bb in b_list]
            b_list = sorted(set(int(x) for x in b_list))
            if not b_list:
                b_list = [int(max(0, min(D, k0)))]

            topK = int(max(1, int(args.topK)))
            batch_size = int(max(1, int(args.stage1_batch_size)))
            check_every = int(max(0, int(args.check_every)))

            # Preload A restricted to Icruel_use (as float32 for fast matmul; safe for small magnitudes).
            A_sub_T = np.asarray(A_red[:, np.asarray(Icruel_use, dtype=int)], dtype=np.int64).T.astype(np.float32)  # (D, m)
            bvec = np.asarray(b_red, dtype=np.int64).reshape(-1)
            D_u32 = np.arange(D, dtype=np.uint32)

            def _score_masks(masks: np.ndarray) -> np.ndarray:
                masks = np.asarray(masks, dtype=np.uint32).reshape(-1)
                bits_mat = ((masks[:, None] >> D_u32) & 1).astype(np.float32)  # (B, D)
                As = bits_mat @ A_sub_T  # (B, m)
                err = np.remainder(As.astype(np.int64) - bvec, q).astype(np.int64)
                if want_max:
                    return np.std(err.astype(np.float64), axis=1)
                return np.std(_center_mod_q(err, q).astype(np.float64), axis=1)

            def _batched(it, n: int):
                batch: List[np.uint32] = []
                for x in it:
                    batch.append(x)
                    if len(batch) >= n:
                        yield batch
                        batch = []
                if batch:
                    yield batch

            import itertools

            def _iter_masks(dim: int, w: int):
                for comb in itertools.combinations(range(dim), w):
                    m = 0
                    for p in comb:
                        m |= (1 << int(p))
                    yield np.uint32(m)

            best_masks = np.zeros((0,), dtype=np.uint32)
            best_scores = np.zeros((0,), dtype=np.float64)
            n_batches_scored = 0
            n_cands_scored = 0
            stop = False

            def _update_topK(new_masks: np.ndarray, new_scores: np.ndarray) -> None:
                nonlocal best_masks, best_scores
                comb_masks = np.concatenate([best_masks, np.asarray(new_masks, dtype=np.uint32).reshape(-1)])
                comb_scores = np.concatenate([best_scores, np.asarray(new_scores, dtype=np.float64).reshape(-1)])
                if comb_scores.size <= topK:
                    sel = np.arange(comb_scores.size)
                else:
                    if want_max:
                        sel = np.argpartition(-comb_scores, topK - 1)[:topK]
                    else:
                        sel = np.argpartition(comb_scores, topK - 1)[:topK]
                sel_masks = comb_masks[sel]
                sel_scores = comb_scores[sel]
                # determinism: sort by score (best first) then mask
                if want_max:
                    ord2 = np.lexsort((sel_masks, -sel_scores))
                else:
                    ord2 = np.lexsort((sel_masks, sel_scores))
                best_masks = sel_masks[ord2]
                best_scores = sel_scores[ord2]

            # Precompute oracle-only truth bits on Icruel for per-candidate annotations (debug only; not used for search).
            Icr_idx_eval = np.asarray(Icruel, dtype=int)
            true_cruel_bits = (np.asarray(s_bits, dtype=np.int64)[Icr_idx_eval] != 0) if len(Icr_idx_eval) else np.zeros(0, dtype=bool)
            n_true_pos_cruel = int(np.sum(true_cruel_bits))

            # MARK: oracle truth-in-topK trace for streaming Stage-1 (debug only)
            oracle_trace_enabled = bool(int(getattr(args, "oracle_stage1_trace", 0)))
            trace_f = None
            trace_path = None
            true_use_mask_u32 = None
            w_true_use = None
            score_true_use = None
            if oracle_trace_enabled:
                # Truth mask on the *restricted* cruel prefix Icruel_use (positions 0..D-1)
                Icr_use_idx = np.asarray(Icruel_use, dtype=int)
                true_use_bits = (np.asarray(s_bits, dtype=np.int64)[Icr_use_idx] != 0) if len(Icr_use_idx) else np.zeros((0,), dtype=bool)
                m = 0
                for pos in range(int(D)):
                    if pos < int(true_use_bits.size) and bool(true_use_bits[pos]):
                        m |= (1 << int(pos))
                true_use_mask_u32 = np.uint32(m)
                w_true_use = int(int(m).bit_count())
                # Score of the true mask under the streaming Stage-1 objective (centered-min or uncentered-max on q)
                try:
                    score_true_use = float(_score_masks(np.asarray([true_use_mask_u32], dtype=np.uint32))[0])
                except Exception:
                    score_true_use = None
                trace_path = seed_dir / "oracle_stage1_truth_trace.jsonl"
                trace_f = open(trace_path, "w")
                header = {
                    "event": "header",
                    "seed": int(seed_i),
                    "h": int(h),
                    "q": int(q),
                    "score_mode": str(score_mode),
                    "D": int(D),
                    "topK": int(topK),
                    "check_every": int(check_every),
                    "batch_size": int(batch_size),
                    "w_true_use": int(w_true_use) if w_true_use is not None else None,
                    "true_use_mask_u32": int(true_use_mask_u32) if true_use_mask_u32 is not None else None,
                    "score_true_use": float(score_true_use) if isinstance(score_true_use, (int, float)) else None,
                }
                trace_f.write(json.dumps(header) + "\n")

            def _s_hat_from_mask(mask: int) -> np.ndarray:
                s_hat = np.zeros_like(s_true, dtype=np.int64)
                if mask:
                    idxs: List[int] = []
                    for pos in range(D):
                        if (mask >> pos) & 1:
                            idxs.append(int(Icruel_use[pos]))
                    if idxs:
                        s_hat[np.asarray(idxs, dtype=int)] = 1
                return s_hat

            def _check_topK() -> None:
                nonlocal stop
                # Record whether the true prefix mask is currently in Top-K (oracle/debug only).
                if trace_f is not None and true_use_mask_u32 is not None:
                    pos = np.where(best_masks == true_use_mask_u32)[0]
                    rank = int(pos[0]) + 1 if pos.size else None
                    rec = {
                        "event": "check",
                        "n_batches_scored": int(n_batches_scored),
                        "n_cands_scored": int(n_cands_scored),
                        "true_in_topK": bool(rank is not None),
                        "true_rank_in_topK": int(rank) if rank is not None else None,
                        "true_score": float(best_scores[int(rank) - 1]) if (rank is not None and int(rank) - 1 < int(best_scores.size)) else None,
                        "best_score": float(best_scores[0]) if best_scores.size else None,
                        "worst_score_in_topK": float(best_scores[-1]) if best_scores.size else None,
                    }
                    trace_f.write(json.dumps(rec) + "\n")
                for i in range(int(best_masks.shape[0])):
                    mask = int(best_masks[i])
                    s_hat = _s_hat_from_mask(mask)
                    cand: Dict[str, Any] = {
                        "rank": i + 1,
                        "s_hat": s_hat,
                        "meta": {"mode": "cruel_stream", "rank": i + 1, "b_cruel": int(mask).bit_count()},
                        "score_red": float(best_scores[i]) if i < len(best_scores) else None,
                        "score_orig": None,
                    }
                    if len(Icr_idx_eval):
                        cand_bits = (s_hat[Icr_idx_eval] != 0)
                        ham = int(np.sum(true_cruel_bits != cand_bits))
                        rec = (float(np.sum(true_cruel_bits & cand_bits) / n_true_pos_cruel) if n_true_pos_cruel > 0 else None)
                        cand["cruel_hamming_Icruel"] = ham
                        cand["cruel_recall_Icruel"] = rec
                    if _eval_one_candidate(cand):
                        stop = True
                        break

            # Enumerate candidates and periodically check current topK.
            try:
                for bb in b_list:
                    if stop:
                        break
                    bb = int(bb)
                    for batch in _batched(_iter_masks(D, bb), batch_size):
                        masks = np.asarray(batch, dtype=np.uint32)
                        scores = _score_masks(masks)
                        _update_topK(masks, scores)
                        n_batches_scored += 1
                        n_cands_scored += int(masks.shape[0])
                        if check_every > 0 and (n_batches_scored % check_every == 0):
                            _check_topK()
                            if stop:
                                break
            finally:
                if trace_f is not None:
                    # Always write a final snapshot of truth-in-topK after enumeration ends.
                    try:
                        pos = np.where(best_masks == true_use_mask_u32)[0] if true_use_mask_u32 is not None else np.zeros((0,), dtype=int)
                        rank = int(pos[0]) + 1 if pos.size else None
                        rec = {
                            "event": "final",
                            "n_batches_scored": int(n_batches_scored),
                            "n_cands_scored": int(n_cands_scored),
                            "true_in_topK": bool(rank is not None),
                            "true_rank_in_topK": int(rank) if rank is not None else None,
                            "true_score": float(best_scores[int(rank) - 1]) if (rank is not None and int(rank) - 1 < int(best_scores.size)) else None,
                            "best_score": float(best_scores[0]) if best_scores.size else None,
                            "worst_score_in_topK": float(best_scores[-1]) if best_scores.size else None,
                        }
                        trace_f.write(json.dumps(rec) + "\n")
                    except Exception:
                        pass
                    try:
                        trace_f.close()
                    except Exception:
                        pass

            # Final Stage-1 candidate list is current topK (best-first by objective).
            cruel_meta.update(
                {
                    "mode": "cruel_stream",
                    "cruel_dim": int(D),
                    "Icruel_full_len": int(len(Icruel_full)),
                    "Icruel_use_len": int(len(Icruel_use)),
                    "score_mode": score_mode,
                    "check_every": int(check_every),
                    "topK": int(topK),
                    "stage1_batch_size": int(batch_size),
                    "b_cruel_k0": int(k0),
                    "b_cruel_list": [int(x) for x in b_list],
                    "n_batches_scored": int(n_batches_scored),
                    "n_cands_scored": int(n_cands_scored),
                }
            )
            if oracle_trace_enabled:
                cruel_meta["oracle_truth_prefix"] = {
                    "w_true_use": int(w_true_use) if w_true_use is not None else None,
                    "true_use_mask_u32": int(true_use_mask_u32) if true_use_mask_u32 is not None else None,
                    "score_true_use": float(score_true_use) if isinstance(score_true_use, (int, float)) else None,
                    "truth_trace_jsonl": str(trace_path) if trace_path is not None else None,
                }
            for i in range(int(best_masks.shape[0])):
                mask = int(best_masks[i])
                cruel_candidates.append(
                    {
                        "rank": i + 1,
                        "s_hat": _s_hat_from_mask(mask),
                        "meta": {"mode": "cruel_stream", "rank": i + 1, "b_cruel": int(mask).bit_count()},
                        "score_red": float(best_scores[i]) if i < len(best_scores) else None,
                        "score_orig": None,
                    }
                )
            # One last check on the final topK (for small runs / check_every=0).
            if (not stop) and (best_cruel_rank is None) and int(best_masks.shape[0]) > 0:
                _check_topK()
        else:
            raise SystemExit(f"Unknown cruel_guess mode: {args.cruel_guess}")

        # Stage-1 oracle-only evaluation: cruel recovery stats on Icruel (train_A_profile order).
        Icr_idx_eval = np.asarray(Icruel, dtype=int)
        true_cruel_bits = (np.asarray(s_bits, dtype=np.int64)[Icr_idx_eval] != 0) if len(Icr_idx_eval) else np.zeros(0, dtype=bool)
        n_true_pos_cruel = int(np.sum(true_cruel_bits))
        cruel_recalls = []
        cruel_hammings = []
        exact_cruel_best_rank = None
        exact_cruel_best_score_red = None
        exact_cruel_best_score_orig = None
        per_b_eval: Dict[str, Any] = {}
        within_b_seen: Dict[int, int] = {}
        for cand in cruel_candidates:
            s_hat = np.asarray(cand["s_hat"], dtype=np.int64).reshape(-1)
            cand_bits = (s_hat[Icr_idx_eval] != 0) if len(Icr_idx_eval) else np.zeros(0, dtype=bool)
            ham = int(np.sum(true_cruel_bits != cand_bits))
            cruel_hammings.append(ham)
            rec = None
            if n_true_pos_cruel > 0:
                rec = float(np.sum(true_cruel_bits & cand_bits) / n_true_pos_cruel)
                cruel_recalls.append(rec)
            cand["cruel_hamming_Icruel"] = ham
            cand["cruel_recall_Icruel"] = rec
            if ham == 0 and exact_cruel_best_rank is None:
                exact_cruel_best_rank = int(cand.get("rank", 0)) or None
                exact_cruel_best_score_red = cand.get("score_red")
                exact_cruel_best_score_orig = cand.get("score_orig")

            # Per-b oracle diagnostics when exporter provides b_cruel.
            bmeta = (cand.get("meta") or {}).get("b_cruel")
            if isinstance(bmeta, int):
                b = int(bmeta)
                within_b_seen[b] = int(within_b_seen.get(b, 0)) + 1
                k = str(b)
                e = per_b_eval.get(k)
                if not isinstance(e, dict):
                    e = {
                        "b_cruel": int(b),
                        "n_cands": 0,
                        "best_hamming_over_B": None,
                        "best_recall_over_B": None,
                        "true_cruel_rank_in_topB": None,  # global rank (1..B)
                        "true_cruel_rank_within_b": None,  # 1..n_cands for this b
                    }
                e["n_cands"] = int(e.get("n_cands", 0)) + 1
                if isinstance(ham, int):
                    if e["best_hamming_over_B"] is None or int(ham) < int(e["best_hamming_over_B"]):
                        e["best_hamming_over_B"] = int(ham)
                if isinstance(rec, float):
                    if e["best_recall_over_B"] is None or float(rec) > float(e["best_recall_over_B"]):
                        e["best_recall_over_B"] = float(rec)
                if ham == 0:
                    rnk = int(cand.get("rank", 0)) or None
                    if rnk is not None and e["true_cruel_rank_in_topB"] is None:
                        e["true_cruel_rank_in_topB"] = int(rnk)
                    if e["true_cruel_rank_within_b"] is None:
                        e["true_cruel_rank_within_b"] = int(within_b_seen[b])
                per_b_eval[k] = e

        # If candidates carry b_cruel metadata (from exporter), expose "best b" diagnostics.
        best_b_by_hamming = None
        if cruel_hammings:
            min_ham = int(min(cruel_hammings))
            for cand in cruel_candidates:
                if int(cand.get("cruel_hamming_Icruel", 10**9)) == min_ham:
                    b = (cand.get("meta") or {}).get("b_cruel")
                    if isinstance(b, int):
                        best_b_by_hamming = int(b)
                        break
        best_b_by_recall = None
        if cruel_recalls:
            max_rec = float(max(cruel_recalls))
            for cand in cruel_candidates:
                rec = cand.get("cruel_recall_Icruel")
                if isinstance(rec, float) and abs(rec - max_rec) <= 1e-12:
                    b = (cand.get("meta") or {}).get("b_cruel")
                    if isinstance(b, int):
                        best_b_by_recall = int(b)
                        break

        stage1_oracle_eval = {
            "Icruel_len": int(len(Icruel)),
            "n_true_pos_cruel": int(n_true_pos_cruel),
            "max_cruel_recall_over_B": float(max(cruel_recalls)) if cruel_recalls else None,
            "best_cruel_hamming_over_B": int(min(cruel_hammings)) if cruel_hammings else None,
            "best_cruel_hamming_frac_over_B": (float(min(cruel_hammings)) / float(len(Icruel))) if (cruel_hammings and len(Icruel)) else None,
            "exact_cruel_best_rank": int(exact_cruel_best_rank) if exact_cruel_best_rank is not None else None,
            "exact_cruel_score_red": float(exact_cruel_best_score_red) if isinstance(exact_cruel_best_score_red, (int, float)) else None,
            "exact_cruel_score_orig": float(exact_cruel_best_score_orig) if isinstance(exact_cruel_best_score_orig, (int, float)) else None,
            "cruel_recall_at_best_rank": None,  # filled after best_cruel_rank is known
            # Aliases for thesis tables / clarity (same values as above keys).
            "true_cruel_rank_in_topB": int(exact_cruel_best_rank) if exact_cruel_best_rank is not None else None,
            "true_cruel_hamming_best_over_B": int(min(cruel_hammings)) if cruel_hammings else None,
            "true_cruel_recall_best_over_B": float(max(cruel_recalls)) if cruel_recalls else None,
            "best_b_cruel_by_hamming_over_B": int(best_b_by_hamming) if best_b_by_hamming is not None else None,
            "best_b_cruel_by_recall_over_B": int(best_b_by_recall) if best_b_by_recall is not None else None,
            "per_b": per_b_eval if per_b_eval else None,
        }
        # Oracle-only: record whether the true cruel weight is even in the enumerated b-list.
        # If false, exact_cruel_best_rank must be None (impossible for Stage-1 to hit truth).
        try:
            b_list_used = None
            if isinstance(stage1_exporter_meta, dict) and stage1_exporter_meta:
                b_list_used = stage1_exporter_meta.get("b_cruel_list")
            if b_list_used is None and isinstance(cruel_meta, dict):
                b_list_used = cruel_meta.get("b_cruel_list")
                if b_list_used is None:
                    cm = cruel_meta.get("candidates_meta") if isinstance(cruel_meta.get("candidates_meta"), dict) else None
                    if isinstance(cm, dict):
                        b_list_used = cm.get("b_cruel_list")
            if isinstance(b_list_used, list):
                bset = set(int(x) for x in b_list_used if isinstance(x, int))
                stage1_oracle_eval["truth_enumerable_in_b_list"] = bool(int(n_true_pos_cruel) in bset)
            else:
                stage1_oracle_eval["truth_enumerable_in_b_list"] = None
        except Exception:
            stage1_oracle_eval["truth_enumerable_in_b_list"] = None
        # If a torch-bf exporter was used, also score the *true* cruel support under that same metric
        # (even if the true candidate was not exported into Top-B).
        oracle_true_cruel_score_red = None
        oracle_true_cruel_score_meta = None
        if isinstance(stage1_exporter_meta, dict) and stage1_exporter_meta:
            try:
                q_small = int(stage1_exporter_meta.get("q_small") or 0)
                Q_use = int(stage1_exporter_meta.get("Q_use") or (q_small if q_small > 0 else q))
                max_rows = int(stage1_exporter_meta.get("max_rows") or 0)
                m = int(A_red.shape[0])
                if max_rows > 0 and max_rows < m:
                    rng = np.random.default_rng(_stable_u32_from_str(f"{train_A_md5}:{int(h)}:{int(seed_i)}:bf_rows:{max_rows}"))
                    rows = rng.choice(m, size=max_rows, replace=False)
                    rows = np.sort(rows.astype(int))
                else:
                    rows = np.arange(m, dtype=int)
                Icr_exp = np.asarray(stage1_exporter_meta.get("Icruel") or Icruel, dtype=int)
                if Icr_exp.size and Icr_exp.size <= int(A_red.shape[1]):
                    s_true_bits_Icr = (np.asarray(s_bits, dtype=np.int64)[Icr_exp] != 0).astype(np.float64)
                    A_sub = np.asarray(np.asarray(A_red, dtype=np.int64)[np.asarray(rows, dtype=int)][:, Icr_exp], dtype=np.float64)
                    b_sub = np.asarray(np.asarray(b_red, dtype=np.int64)[np.asarray(rows, dtype=int)], dtype=np.float64)
                    if q_small > 0:
                        scale = float(q_small) / float(q)
                        A_sub = A_sub * scale
                        b_sub = b_sub * scale
                    err = np.remainder(A_sub @ s_true_bits_Icr - b_sub, float(Q_use))
                    oracle_true_cruel_score_red = float(np.std(err.astype(np.float64)))
                    oracle_true_cruel_score_meta = {
                        "q_small": int(q_small),
                        "Q_use": int(Q_use),
                        "max_rows": int(max_rows),
                        "rows_used": int(rows.size),
                    }
            except Exception:
                oracle_true_cruel_score_red = None
                oracle_true_cruel_score_meta = None
        stage1_oracle_eval["oracle_true_cruel_score_red"] = float(oracle_true_cruel_score_red) if isinstance(oracle_true_cruel_score_red, (int, float)) else None
        stage1_oracle_eval["oracle_true_cruel_score_red_meta"] = oracle_true_cruel_score_meta

        # Evaluate candidates (skip those already checked in cruel_stream).
        if not best_overall:
            for cand in cruel_candidates:
                if _eval_one_candidate(cand):
                    break

        # Legacy per-candidate loop retained but disabled.
        for cand in []:
            rank = int(cand["rank"])
            s_hat_cruel = np.asarray(cand["s_hat"], dtype=np.int64).reshape(-1)
            # Residual for this cruel candidate
            t1 = time.perf_counter()
            Icr = np.asarray(Icruel, dtype=int)
            dot = np.asarray(A_red[:, Icr], dtype=np.int64) @ s_hat_cruel[Icr] if len(Icr) else np.zeros_like(b_red)
            r = _center_mod_q(b_red - dot, q)
            t_residual += time.perf_counter() - t1

            # Stage-2 scoring over Ichill for this residual
            t3 = time.perf_counter()
            f4_mode_used = None
            j_order = np.asarray(Ichill, dtype=int)
            X = None
            p = None
            if args.stage2_policy in ("lr", "shuffle"):
                assert clf is not None and scaler is not None
                X0, j0 = build_X_for_mode("std_delta", b_red=b_red, r=r)
                f4_mode_used = "std_delta"
                if n_features_expected and X0.shape[1] != n_features_expected:
                    X2, j2 = build_X_for_mode("none", b_red=b_red, r=r)
                    if X2.shape[1] == n_features_expected:
                        X0, j0 = X2, j2
                        f4_mode_used = "none"
                    else:
                        raise SystemExit(
                            f"Model expects {n_features_expected} features, but got X dims {X0.shape[1]} (std_delta) and {X2.shape[1]} (none). "
                            "Make sure you pass the matching model (drop_f4 vs f4)."
                        )
                X = X0
                j_order = j0.astype(int)
                model_features = int(X0.shape[1])
                t_feat += time.perf_counter() - t3
                t4 = time.perf_counter()
                p0 = clf.predict_proba(scaler.transform(X0))[:, 1].astype(float)
                if args.stage2_policy == "shuffle":
                    rng = np.random.default_rng(_stable_u32_from_str(f"{train_A_md5}:{int(seed_i)}:shuffle:{rank}"))
                    p0 = p0[rng.permutation(len(p0))]
                p = p0
                t_pred += time.perf_counter() - t4
            elif args.stage2_policy == "random":
                t_feat += time.perf_counter() - t3
                rng = np.random.default_rng(_stable_u32_from_str(f"{train_A_md5}:{int(seed_i)}:random:{rank}"))
                p = rng.random(len(Ichill)).astype(float)
                p = np.clip(p, 1e-6, 1.0 - 1e-6)
                model_features = None
            elif args.stage2_policy == "slope":
                t_feat += time.perf_counter() - t3
                vs = v_smooth if len(v_smooth) == int(A_red.shape[1]) else (v_raw if len(v_raw) == int(A_red.shape[1]) else None)
                if vs is None:
                    raise SystemExit("stage2_policy=slope requires varcut v_smooth or v_raw arrays of length N")
                vs = np.asarray(vs, dtype=float).reshape(-1)
                dv = np.zeros_like(vs, dtype=float)
                if len(vs) >= 2:
                    dv[0] = vs[1] - vs[0]
                    dv[-1] = vs[-1] - vs[-2]
                if len(vs) >= 3:
                    dv[1:-1] = 0.5 * (vs[2:] - vs[:-2])
                raw = np.abs(dv[np.asarray(Ichill, dtype=int)]).astype(float)
                mx = float(np.max(raw)) if raw.size else 0.0
                p = (raw / mx) if mx > 0 else np.ones_like(raw, dtype=float) * 1e-3
                p = np.clip(p, 1e-6, 1.0 - 1e-6)
                model_features = None
            elif args.stage2_policy == "empty":
                t_feat += time.perf_counter() - t3
                p = np.zeros(0, dtype=float)
                j_order = np.zeros(0, dtype=int)
                model_features = None
            else:
                raise SystemExit(f"Unknown stage2_policy: {args.stage2_policy}")

            h_cruel_guess = int(np.sum(s_hat_cruel[np.asarray(Icruel, dtype=int)] != 0)) if Icruel else 0
            h_rem_guess = max(0, int(h_total) - int(h_cruel_guess))
            b_chill = int(args.b_chill) if args.b_chill is not None else _budget_b_chill(
                h_total,
                h_cruel_guess,
                ichill=len(Ichill),
                icool=len(Icool),
            )
            if args.stage2_policy == "empty":
                b_chill = 0

            y_true_chill = s_bits[np.asarray(Ichill, dtype=int)]
            if b_chill <= 0 or n_pos == 0 or p is None or len(p) == 0:
                recall = None
                hit_rate = None
            else:
                top_idx = np.argsort(-p)[:b_chill]
                tp = int(np.sum(y_true_chill[top_idx] != 0))
                recall = float(tp / n_pos) if n_pos else None
                hit_rate = float(tp / b_chill) if b_chill else None

            # Stage-2 candidate supports
            t5 = time.perf_counter()
            if args.stage2_policy == "empty":
                chill_cands = [[]]
                k_list_used = [0]
            else:
                chill_cands, k_list_used = _stage2_generate_candidates(
                    Ichill=Ichill,
                    p=p if p is not None else np.zeros(0, dtype=float),
                    b_chill=b_chill,
                    h_rem_guess=h_rem_guess,
                    mode=str(args.stage2),
                    k_delta=int(args.stage2_k_delta),
                    beam_width=int(args.beam_width),
                    beam_pool=int(args.beam_pool),
                )
            t_stage2 += time.perf_counter() - t5
            n_stage2_candidates = int(len(chill_cands))

            # Limit stage3 work on beam
            chill_cands_eval = chill_cands[: max(1, int(args.stage3_max_candidates))] if chill_cands else [[]]

            # Score base candidate (cruel + best chill) before any cool completion.
            base_chill = chill_cands[0] if chill_cands else []
            s_base_for_score = np.zeros_like(s_true, dtype=np.int64)
            if Icruel:
                s_base_for_score[np.asarray(Icruel, dtype=int)] = s_hat_cruel[np.asarray(Icruel, dtype=int)]
            if base_chill:
                s_base_for_score[np.asarray(base_chill, dtype=int)] = 1
            score_base = _score_std_error(origA.astype(np.int64), origB, s_base_for_score, q)
            base_success = bool(np.isfinite(sigma) and (score_base < 2.0 * sigma)) if np.isfinite(sigma) else False

            # Stage-3: off or complete-and-verify
            t6 = time.perf_counter()
            candidates: List[Candidate] = []
            success_any = False
            best_score = float("inf")
            best_pair = {"chill": [], "cool": []}
            cool_rank_red_top = None

            if args.stage3 != "off":
                for chill_idxs in chill_cands_eval:
                    # base candidate = cruel + chill
                    s_base = np.zeros_like(s_bits, dtype=np.int64)
                    if Icruel:
                        s_base[np.asarray(Icruel, dtype=int)] = s_hat_cruel[np.asarray(Icruel, dtype=int)]
                    if chill_idxs:
                        s_base[np.asarray(chill_idxs, dtype=int)] = 1
                    b_cool = max(0, int(h_total) - int(h_cruel_guess) - int(len(chill_idxs)))
                    if args.stage3 == "complete_verify":
                        s_full, cool_idxs, trace = _complete_icool_greedy_by_orig_score(
                            origA=origA.astype(np.int64),
                            origB=origB,
                            q=q,
                            s_base=s_base,
                            Icool=Icool,
                            b_cool=b_cool,
                        )
                    elif args.stage3 == "cool_rank_red":
                        # Complete Icool in reduced space using one-step std ranking on the *reduced* residual
                        # after applying the base (cruel+chill) candidate.
                        Icr = np.asarray(Icruel, dtype=int)
                        r_base = _center_mod_q(
                            b_red
                            - (np.asarray(A_red[:, Icr], dtype=np.int64) @ s_hat_cruel[Icr] if len(Icr) else 0)
                            - (np.asarray(A_red[:, np.asarray(chill_idxs, dtype=int)], dtype=np.int64).sum(axis=1) if chill_idxs else 0),
                            q,
                        )
                        cool_idxs, top_dbg = _complete_icool_rank_red_one_step(
                            A_red=np.asarray(A_red, dtype=np.int64),
                            q=q,
                            r_after_base=r_base,
                            Icool=Icool,
                            b_cool=b_cool,
                        )
                        if cool_rank_red_top is None:
                            cool_rank_red_top = top_dbg
                        s_full = s_base.copy()
                        if cool_idxs:
                            s_full[np.asarray(cool_idxs, dtype=int)] = 1
                        trace = []
                    else:
                        raise SystemExit(f"Unknown stage3 backend: {args.stage3}")
                    score = _score_std_error(origA.astype(np.int64), origB, s_full, q)
                    verify_count += 1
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
            t_stage3 += time.perf_counter() - t6

            # Evaluation-only metrics for this cruel candidate's base/final
            s_true_bits_eval = (np.asarray(s_bits, dtype=np.int64) != 0)
            s_base_bits_eval = (np.asarray(s_base_for_score, dtype=np.int64) != 0)
            eval_base = _eval_candidate_against_truth(
                s_true_bits=s_true_bits_eval,
                s_pred_bits=s_base_bits_eval,
                Icruel=Icruel,
                Ichill=Ichill,
                Icool=Icool,
            )
            eval_final = None
            if args.stage3 != "off":
                s_final_for_eval = np.zeros_like(s_true, dtype=np.int64)
                if Icruel:
                    s_final_for_eval[np.asarray(Icruel, dtype=int)] = s_hat_cruel[np.asarray(Icruel, dtype=int)]
                if best_pair.get("chill"):
                    s_final_for_eval[np.asarray(best_pair["chill"], dtype=int)] = 1
                if best_pair.get("cool"):
                    s_final_for_eval[np.asarray(best_pair["cool"], dtype=int)] = 1
                s_final_bits_eval = (np.asarray(s_final_for_eval, dtype=np.int64) != 0)
                eval_final = _eval_candidate_against_truth(
                    s_true_bits=s_true_bits_eval,
                    s_pred_bits=s_final_bits_eval,
                    Icruel=Icruel,
                    Ichill=Ichill,
                    Icool=Icool,
                )

            # Determine "success" for this cruel candidate (based on stage3 mode)
            cand_success = bool(success_any) if args.stage3 != "off" else bool(base_success)

            cruel_summary.append(
                {
                    "rank": rank,
                    "score_red": cand.get("score_red"),
                    "score_orig": cand.get("score_orig"),
                    "cruel_recall_Icruel": cand.get("cruel_recall_Icruel"),
                    "cruel_hamming_Icruel": cand.get("cruel_hamming_Icruel"),
                    "h_cruel_guess": h_cruel_guess,
                    "b_chill": int(b_chill),
                    "stage2_recall_at_b_chill": recall,
                    "stage2_hit_rate_at_b_chill": hit_rate,
                    "score_base_std_error": float(score_base),
                    "base_success": bool(base_success) if np.isfinite(sigma) else None,
                    "stage3_success_any": bool(success_any) if args.stage3 != "off" else None,
                    "stage3_best_score_std_error": float(best_score) if args.stage3 != "off" else None,
                }
            )

            # Update best-overall record (best score for stage3, else best base score)
            if args.stage3 == "off":
                metric_score = float(score_base)
            else:
                metric_score = float(best_score) if np.isfinite(best_score) else float("inf")
            if (not best_overall) or (metric_score < float(best_overall.get("metric_score", float("inf")))):
                best_overall = {
                    "rank": rank,
                    "metric_score": metric_score,
                    "s_hat_cruel": s_hat_cruel,
                    "f4_mode_used": f4_mode_used,
                    "model_features": model_features,
                    "n_stage2_candidates": n_stage2_candidates,
                    "k_list_used": k_list_used if "k_list_used" in locals() else None,
                    "p": p,
                    "j_order": j_order,
                    "b_chill": int(b_chill),
                    "recall": recall,
                    "hit_rate": hit_rate,
                    "score_base": float(score_base),
                    "base_chill": base_chill,
                    "candidates": candidates,
                    "best_pair": best_pair,
                    "best_score": best_score,
                    "cool_rank_red_top": cool_rank_red_top,
                    "eval_base": eval_base,
                    "eval_final": eval_final,
                }

            if cand_success and (best_cruel_rank is None):
                best_cruel_rank = int(rank)
                success_any_over_B = True
                # Ensure the "best_overall" candidate we report corresponds to the first success.
                best_overall = {
                    "rank": rank,
                    "metric_score": metric_score,
                    "s_hat_cruel": s_hat_cruel,
                    "f4_mode_used": f4_mode_used,
                    "model_features": model_features,
                    "n_stage2_candidates": n_stage2_candidates,
                    "k_list_used": k_list_used if "k_list_used" in locals() else None,
                    "p": p,
                    "j_order": j_order,
                    "b_chill": int(b_chill),
                    "recall": recall,
                    "hit_rate": hit_rate,
                    "score_base": float(score_base),
                    "base_chill": base_chill,
                    "candidates": candidates,
                    "best_pair": best_pair,
                    "best_score": best_score,
                    "cool_rank_red_top": cool_rank_red_top,
                    "eval_base": eval_base,
                    "eval_final": eval_final,
                }
                # Stop early at first success (ranks are sorted for cruel_topB; other modes have only rank=1)
                break

        # Unpack best-overall
        if not best_overall:
            raise SystemExit("Internal error: no cruel candidates evaluated")
        s_hat_cruel_best = np.asarray(best_overall["s_hat_cruel"], dtype=np.int64)
        f4_mode_used = best_overall.get("f4_mode_used")
        model_features = best_overall.get("model_features")
        n_stage2_candidates = best_overall.get("n_stage2_candidates")
        p = best_overall.get("p")
        j_order = best_overall.get("j_order")
        b_chill = int(best_overall.get("b_chill", 0))
        recall = best_overall.get("recall")
        hit_rate = best_overall.get("hit_rate")
        score_base = float(best_overall.get("score_base", float("nan")))
        best_pair = best_overall.get("best_pair", {"chill": [], "cool": []})
        best_score = float(best_overall.get("best_score", float("inf")))
        cool_rank_red_top = best_overall.get("cool_rank_red_top")
        candidates = best_overall.get("candidates", [])
        eval_base = best_overall.get("eval_base")
        eval_final = best_overall.get("eval_final")

        # Finish stage1 oracle-eval metrics now that best_cruel_rank is known.
        if best_cruel_rank is not None:
            for cand in cruel_candidates:
                if int(cand.get("rank", -1)) == int(best_cruel_rank):
                    stage1_oracle_eval["cruel_recall_at_best_rank"] = cand.get("cruel_recall_Icruel")
                    break

        # for legacy stage3 fields
        success_any = bool(success_any_over_B) if args.stage3 != "off" else None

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
                "model_joblib": str(model_path) if model_path is not None else None,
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
                "train_A_md5": train_A_md5,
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
                "cruel_guess_meta": cruel_meta,
                "h_total_true": h_total,
                "h_cruel_guess": int(np.sum(s_hat_cruel_best[np.asarray(Icruel, dtype=int)] != 0)) if Icruel else 0,
                "h_rem_guess": max(0, h_total - (int(np.sum(s_hat_cruel_best[np.asarray(Icruel, dtype=int)] != 0)) if Icruel else 0)),
                "B_out": int(len(cruel_candidates)),
                "best_cruel_rank": int(best_cruel_rank) if best_cruel_rank is not None else None,
                "success_any_over_B": bool(success_any_over_B) if args.stage3 != "off" else bool(success_any_over_B),
                "verify_count": int(verify_count),
                "cruel_oracle_eval": stage1_oracle_eval,
                "cruel_candidates_summary": cruel_summary[: min(50, len(cruel_summary))],
            },
            "stage2": {
                "stage2_policy": args.stage2_policy,
                "model_features": int(model_features) if model_features is not None else None,
                "f4_mode_used": f4_mode_used,
                "stage2_mode": args.stage2,
                "beam_width": int(args.beam_width) if args.stage2 == "beam" else None,
                "beam_pool": int(args.beam_pool) if args.stage2 == "beam" else None,
                "b_chill": int(b_chill),
                "stage2_k_delta": int(args.stage2_k_delta),
                "k_list_used": best_overall.get("k_list_used") if isinstance(best_overall, dict) else None,
                "n_candidates": int(n_stage2_candidates) if n_stage2_candidates is not None else None,
                "top_predictions": [
                    {"j": int(j_order[i]), "p": float(p[i])}
                    for i in (np.argsort(-p)[: min(20, len(p))].tolist() if (p is not None and len(p)) else [])
                ],
                "metrics": {
                    "n_pos_in_chill": n_pos,
                    "recall_at_b_chill": recall,
                    "hit_rate_at_b_chill": hit_rate,
                },
            },
            "sanity_scores": {
                "score_true_std_error": float(score_true),
                "score_zero_std_error": float(score_zero),
                "score_base_std_error": float(score_base),
                "score_true_success": bool(score_true < 2.0 * sigma) if np.isfinite(sigma) else None,
                "score_zero_success": bool(score_zero < 2.0 * sigma) if np.isfinite(sigma) else None,
                "score_base_success": bool(score_base < 2.0 * sigma) if np.isfinite(sigma) else None,
            },
            "stage3": {
                "mode": args.stage3,
                "success_any": bool(success_any) if args.stage3 != "off" else None,
                "success_threshold": float(2.0 * sigma) if (args.stage3 != "off" and np.isfinite(sigma)) else None,
                "best_score_std_error": float(best_score) if args.stage3 != "off" else None,
                "best_chill_idxs": best_pair["chill"] if args.stage3 != "off" else None,
                "best_cool_idxs": best_pair["cool"] if args.stage3 != "off" else None,
                "cool_rank_red_top10": cool_rank_red_top,
                "all_candidates": [
                    {"chill_idxs": c.chill_idxs, "cool_idxs": c.cool_idxs, "score_std_error": c.score, "success": c.success}
                    for c in candidates
                ],
            },
            "evaluation": {
                "bit_mode": "support_nonzero" if secret_type != "binary" else "binary_0_1",
                "base_candidate": eval_base,
                "final_candidate": eval_final,
            },
            "runtime_s": {
                "total": float(t_total),
                "model_load": float(t_model_load),
                "residual": float(t_residual),
                "features": float(t_feat),
                "predict": float(t_pred),
                "stage2": float(t_stage2),
                "stage3": float(t_stage3),
                # For comparisons vs Cool&Cruel (which includes brute-force enumeration inside its runtime),
                # optionally add the exporter time if Stage-1 candidates were generated by an external exporter.
                "stage1_export": float(stage1_export_elapsed_s) if stage1_export_elapsed_s is not None else None,
                "total_including_stage1_export": (
                    float(t_total + stage1_export_elapsed_s) if stage1_export_elapsed_s is not None else None
                ),
            },
            "notes": {
                "support_only_for_nonbinary": bool(secret_type != "binary"),
                "stage3_note": (
                    "complete_verify uses greedy selection on Icool minimizing std(error) on (origA,origB)"
                    if args.stage3 == "complete_verify"
                    else (
                        "cool_rank_red ranks completion pool using reduced residual std (one-step) then verifies on (origA,origB). "
                        "Note: completion pool is Icool, except when stage2_policy=empty where it becomes (Ichill ∪ Icool)."
                        if args.stage3 == "cool_rank_red"
                        else (
                            "cc_greedy_qsmall uses C&C-style greedy completion (maximize uncentered std on small modulus) "
                            "then verifies on (origA,origB)"
                            if args.stage3 == "cc_greedy_qsmall"
                            else (
                                "cc_linear_qsmall uses C&C-style linear regression completion on a small modulus, "
                                "then verifies on (origA,origB)"
                                if args.stage3 == "cc_linear_qsmall"
                                else "stage3 disabled (stage2-only evaluation)"
                            )
                        )
                    )
                ),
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
            "stage2_policy": args.stage2_policy,
            "f4_mode_used": f4_mode_used,
            "model_joblib": str(model_path) if model_path is not None else None,
        }
        with open(stage2_metrics_path, "a") as f:
            f.write(json.dumps(stage2_line) + "\n")

        print(f"Wrote: {out_path}")

    print(f"Done. Runs written under: {runs_root} (elapsed {time.perf_counter() - t0_all:.3f}s)")


if __name__ == "__main__":
    main()


