#!/usr/bin/env python3
"""
Export TOP-B cruel candidates for CCC Stage-1 (non-oracle).

Artifacts (written into secret_dir by default; see --out_dir/--out_tag):
  - cruel_candidates_h{h}_seed{seed}_B{B_out}{out_tag}.npz
      * cands: (B, N) int8 in train_A_profile index space (0/1)
      * scores_red: (B,) float64  reduced/train score (std of centered error)
      * scores_orig: (B,) float64 optional orig score (std of centered error)
      * meta_json: JSON string with train_A_md5, Icruel, b_cruel, beam params, etc.
      * b_cruel_per_cand: (B,) int16, which b_cruel produced this candidate (useful when multi-b is enabled)

This is a deterministic beam search on Icruel:
  - Restrict search to a per-seed "pool" of size --cruel_beam_pool chosen by best 1-step scores.
  - Beam-search subsets of size b_cruel (default round(h*|Icruel|/N)), or a list/range via --b_cruel_list/--b_cruel_list_delta.
  - Objective: minimize std(center(train_A[:,I]@s - train_b, q)).

Optional residual-cancellation scoring (for diagnosis / advanced pipelines):
  - --cancel_noncruel_mode=oracle_cancel_noncruel (ORACLE DEBUG ONLY; requires --oracle_debug)
  - --cancel_noncruel_mode=pred_cancel_noncruel (non-oracle; consumes a per-seed npy guess)
In these modes, scoring uses b_eff = (train_b - train_A @ s_hat_noncruel) mod q, restricted to (Ichill ∪ Icool).
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def _std_i16(x_i16: np.ndarray) -> float:
    # x_i16 is centered into (-q/2, q/2] and fits in int16 for typical q.
    return float(np.std(np.asarray(x_i16, dtype=np.float64)))


def _score_std_error(A: np.ndarray, b: np.ndarray, s: np.ndarray, q: int) -> float:
    err = (A @ s - b) % q
    err = _center_mod_q(err, q).astype(np.float64)
    return float(np.std(err))


def _select_pool_by_one_step_score(
    *,
    A: np.ndarray,
    b: np.ndarray,
    q: int,
    Icruel: List[int],
    pool_size: int,
    score_mode: str,
) -> Tuple[List[int], List[float]]:
    """
    Choose a deterministic pool of Icruel indices by best 1-step score.
    Returns (pool_idxs_sorted_by_score, pool_scores).
    """
    if pool_size <= 0 or not Icruel:
        return [], []
    pool_size = int(min(int(pool_size), len(Icruel)))

    bvec = np.asarray(b, dtype=np.int64).reshape(-1)
    if str(score_mode) == "score_centered_min":
        base_err = _center_mod_q(-bvec, q).astype(np.int16)
        want_max = False
    elif str(score_mode) == "score_uncentered_max":
        base_err = np.remainder(-bvec, q).astype(np.int16)
        want_max = True
    else:
        raise SystemExit(f"Unknown score_mode: {score_mode}")

    scores: List[Tuple[float, int]] = []
    for j in map(int, Icruel):
        col = np.asarray(A[:, j], dtype=np.int64).reshape(-1)
        if want_max:
            col_eff = np.remainder(col, q).astype(np.int16)
            err = ((base_err + col_eff) % int(q)).astype(np.int16)
        else:
            col_eff = _center_mod_q(col, q).astype(np.int16)
            err = _center_mod_q(base_err.astype(np.int64) + col_eff.astype(np.int64), q).astype(np.int16)
        sc = _std_i16(err)
        scores.append((float(sc), int(j)))

    # Deterministic tie-break: score then index (ascending for min, descending for max)
    scores.sort(key=(lambda t: (-t[0], t[1])) if want_max else (lambda t: (t[0], t[1])))
    picked = scores[:pool_size]
    return [j for _sc, j in picked], [float(sc) for sc, _j in picked]


def _beam_search_topB_cruel(
    *,
    A: np.ndarray,
    b: np.ndarray,
    q: int,
    pool: List[int],
    b_cruel: int,
    beam_width: int,
    B_out: int,
    score_mode: str,
) -> Tuple[np.ndarray, np.ndarray, List[List[int]]]:
    """
    Beam search subsets of size b_cruel over `pool` indices.
    Returns (scores_red, cands_bits, chosen_lists) where:
      - scores_red: (B,) reduced-space std scores (ascending)
      - cands_bits: (B, N) int8 bit vectors (0/1)
      - chosen_lists: chosen index lists per candidate (Icruel indices)
    """
    n = int(A.shape[1])
    b_cruel = int(b_cruel)
    want_max = str(score_mode) == "score_uncentered_max"
    if str(score_mode) not in ("score_centered_min", "score_uncentered_max"):
        raise SystemExit(f"Unknown score_mode: {score_mode}")

    if b_cruel <= 0 or not pool:
        bvec = np.asarray(b, dtype=np.int64).reshape(-1)
        if want_max:
            base_err = np.remainder(-bvec, q).astype(np.int16)
        else:
            base_err = _center_mod_q(-bvec, q).astype(np.int16)
        scores = np.array([_std_i16(base_err)], dtype=np.float64)
        cands = np.zeros((1, n), dtype=np.int8)
        return scores, cands, [[]]

    pool = list(map(int, pool))
    pool_size = int(len(pool))
    beam_width = int(max(1, beam_width))
    B_out = int(max(1, B_out))
    if beam_width < B_out:
        beam_width = B_out

    # Preload pool columns into int16 for speed:
    #  - centered_min: center_mod_q(A[:,j], q) in (-q/2,q/2]
    #  - uncentered_max: (A[:,j] mod q) in [0,q)
    Ach = np.asarray(A[:, pool], dtype=np.int64)
    if want_max:
        Ac_pool = np.remainder(Ach, q).astype(np.int16)
    else:
        Ac_pool = _center_mod_q(Ach, q).astype(np.int16)

    bvec = np.asarray(b, dtype=np.int64).reshape(-1)
    if want_max:
        base_err = np.remainder(-bvec, q).astype(np.int16)
    else:
        base_err = _center_mod_q(-bvec, q).astype(np.int16)

    # Beam state: (priority, chosen_pos_tuple, err_i16) where larger priority is better.
    base_score = _std_i16(base_err)
    base_prio = float(base_score) if want_max else -float(base_score)
    beam: List[Tuple[float, Tuple[int, ...], np.ndarray]] = [(base_prio, tuple(), base_err)]

    counter = 0
    for _depth in range(b_cruel):
        # Keep K smallest by score, but while streaming expansions.
        # Use heap on (-score) so heap[0] is worst among kept.
        import heapq

        heap: List[Tuple[float, Tuple[int, ...], int, np.ndarray]] = []
        for _prio, chosen_pos, err_i16 in beam:
            last_pos = chosen_pos[-1] if chosen_pos else -1
            for pos in range(last_pos + 1, pool_size):
                col = Ac_pool[:, pos]
                if want_max:
                    new_err = ((err_i16 + col) % int(q)).astype(np.int16)
                else:
                    new_err = _center_mod_q(err_i16.astype(np.int64) + col.astype(np.int64), q).astype(np.int16)
                sc = _std_i16(new_err)
                prio = float(sc) if want_max else -float(sc)
                item = (prio, chosen_pos + (pos,), counter, new_err)
                counter += 1
                if len(heap) < beam_width:
                    heapq.heappush(heap, item)
                else:
                    # replace worst if better
                    if prio > heap[0][0]:
                        heapq.heapreplace(heap, item)

        tmp = list(heap)
        # tie-break deterministically using actual indices, not pool positions
        tmp2 = [(prio, ch, err) for (prio, ch, _ctr, err) in tmp]
        tmp2.sort(key=lambda t: (-t[0], tuple(pool[p] for p in t[1])))
        beam = [(float(prio), tuple(ch), err) for (prio, ch, err) in tmp2[:beam_width]]
        if not beam:
            break

    # Final candidates: take top B_out from beam
    beam.sort(key=lambda t: (-t[0], tuple(pool[p] for p in t[1])))
    take = min(B_out, len(beam))
    scores_out = np.zeros((take,), dtype=np.float64)
    cands = np.zeros((take, n), dtype=np.int8)
    chosen_lists: List[List[int]] = []
    for i in range(take):
        prio, chosen_pos, _err = beam[i]
        idxs = [int(pool[p]) for p in chosen_pos]
        chosen_lists.append(sorted(idxs))
        if idxs:
            cands[i, np.asarray(idxs, dtype=int)] = 1
        # Convert back to score
        scores_out[i] = float(prio) if want_max else float(-prio)
    return scores_out, cands, chosen_lists


def _parse_int_list(s: Optional[str]) -> Optional[List[int]]:
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    out: List[int] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out if out else None


def _beam_search_collect_depths(
    *,
    A: np.ndarray,
    b: np.ndarray,
    q: int,
    pool: List[int],
    depths: List[int],
    beam_width: int,
    B_each: int,
    score_mode: str,
) -> Dict[int, List[Tuple[float, List[int]]]]:
    """
    Single beam-search run up to max(depths), collecting top-B_each candidates at selected depths.
    Returns: depth -> list of (score, chosen_idx_list_in_Icruel_index_space).
    """
    depths = sorted(set(int(d) for d in depths if int(d) >= 0))
    if not depths:
        return {}
    pool = list(map(int, pool))
    pool_size = int(len(pool))
    if pool_size == 0:
        return {}
    max_depth = int(max(depths))
    beam_width = int(max(1, beam_width))
    B_each = int(max(1, B_each))
    if beam_width < B_each:
        beam_width = B_each

    want_max = str(score_mode) == "score_uncentered_max"
    if str(score_mode) not in ("score_centered_min", "score_uncentered_max"):
        raise SystemExit(f"Unknown score_mode: {score_mode}")

    # Preload pool columns into int16 for speed:
    Ach = np.asarray(A[:, pool], dtype=np.int64)
    if want_max:
        Ac_pool = np.remainder(Ach, q).astype(np.int16)
    else:
        Ac_pool = _center_mod_q(Ach, q).astype(np.int16)

    bvec = np.asarray(b, dtype=np.int64).reshape(-1)
    if want_max:
        base_err = np.remainder(-bvec, q).astype(np.int16)
    else:
        base_err = _center_mod_q(-bvec, q).astype(np.int16)

    # Beam state: (priority, chosen_pos_tuple, err_i16) where larger priority is better.
    base_score = _std_i16(base_err)
    base_prio = float(base_score) if want_max else -float(base_score)
    beam: List[Tuple[float, Tuple[int, ...], np.ndarray]] = [(base_prio, tuple(), base_err)]

    out: Dict[int, List[Tuple[float, List[int]]]] = {}
    if 0 in depths:
        out[0] = [(float(base_score), [])]

    counter = 0
    for depth in range(1, max_depth + 1):
        import heapq

        heap: List[Tuple[float, Tuple[int, ...], int, np.ndarray]] = []
        for _prio, chosen_pos, err_i16 in beam:
            last_pos = chosen_pos[-1] if chosen_pos else -1
            for pos in range(last_pos + 1, pool_size):
                col = Ac_pool[:, pos]
                if want_max:
                    new_err = ((err_i16 + col) % int(q)).astype(np.int16)
                else:
                    new_err = _center_mod_q(err_i16.astype(np.int64) + col.astype(np.int64), q).astype(np.int16)
                sc = _std_i16(new_err)
                prio = float(sc) if want_max else -float(sc)
                item = (prio, chosen_pos + (pos,), counter, new_err)
                counter += 1
                if len(heap) < beam_width:
                    heapq.heappush(heap, item)
                else:
                    if prio > heap[0][0]:
                        heapq.heapreplace(heap, item)

        tmp = list(heap)
        tmp2 = [(prio, ch, err) for (prio, ch, _ctr, err) in tmp]
        tmp2.sort(key=lambda t: (-t[0], tuple(pool[p] for p in t[1])))
        beam = [(float(prio), tuple(ch), err) for (prio, ch, err) in tmp2[:beam_width]]
        if not beam:
            break

        if depth in depths:
            take = min(B_each, len(beam))
            rows: List[Tuple[float, List[int]]] = []
            for i in range(take):
                prio, chosen_pos, _err = beam[i]
                idxs = [int(pool[p]) for p in chosen_pos]
                score = float(prio) if want_max else float(-prio)
                rows.append((score, sorted(idxs)))
            out[int(depth)] = rows

    return out


def _sum_A_cols_bits(A: np.ndarray, idxs: List[int], bits: np.ndarray) -> np.ndarray:
    """
    Compute A @ bits, assuming bits are 0/1 and only non-zero on idxs.
    Uses column-sum for speed (A may be memmap).
    """
    if not idxs:
        return np.zeros((int(A.shape[0]),), dtype=np.int64)
    idxs_arr = np.asarray(idxs, dtype=int)
    on = idxs_arr[np.asarray(bits[idxs_arr] != 0, dtype=bool)]
    if on.size == 0:
        return np.zeros((int(A.shape[0]),), dtype=np.int64)
    return np.asarray(A[:, on], dtype=np.int64).sum(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export TOP-B cruel candidates (beam search) into secret_dir.")
    ap.add_argument("--secret_dir", required=True)
    ap.add_argument("--out_dir", default=None, help="Where to write candidates/meta (default: secret_dir)")
    ap.add_argument("--out_tag", default="", help="Optional suffix appended to output filenames (e.g., '_resid_oracle').")
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--seeds", default="all", help="Comma list or 'all' (default)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing cruel_candidates_*.npz")
    ap.add_argument(
        "--cruel_dim",
        type=int,
        default=None,
        help="Restrict Stage-1 search to top-D indices of Icruel (deterministic order from varcut). Default: full Icruel.",
    )
    ap.add_argument(
        "--score_mode",
        default="score_centered_min",
        choices=["score_centered_min", "score_uncentered_max"],
        help=(
            "Stage-1 scoring objective. "
            "score_centered_min: minimize std(center((A@s-b)%q, q)) (default). "
            "score_uncentered_max: maximize std(((A@s-b)%q)) (Cool&Cruel-style)."
        ),
    )
    ap.add_argument("--b_cruel", type=int, default=None, help="Override number of ones to place in Icruel")
    ap.add_argument("--b_cruel_list", default=None, help="Comma list of b_cruel values; if set, candidates are merged across these b's.")
    ap.add_argument("--b_cruel_list_delta", type=int, default=0, help="If >0, use b_cruel range [k-d..k+d] around k (default/--b_cruel).")
    ap.add_argument(
        "--probe_b_cruel_delta",
        type=int,
        default=0,
        help=(
            "Diagnostic only. If >0, for each seed also probes b_cruel in [k-d..k+d] around the default k "
            "(or around --b_cruel if provided) and writes a JSON report with truth-rank/hamming on Icruel. "
            "Does not change the exported candidates unless you also pass an explicit --b_cruel."
        ),
    )
    ap.add_argument("--cruel_beam_width", type=int, default=64)
    ap.add_argument("--cruel_beam_pool", type=int, default=32)
    ap.add_argument("--B_out", type=int, default=32)
    ap.add_argument(
        "--cancel_noncruel_mode",
        default="none",
        choices=["none", "oracle_cancel_noncruel", "pred_cancel_noncruel"],
        help=(
            "Optional residual-cancellation scoring. "
            "none: score on train_b (default). "
            "oracle_cancel_noncruel: score on b_eff = train_b - train_A@s_true[Ichill∪Icool] (ORACLE; requires --oracle_debug). "
            "pred_cancel_noncruel: score on b_eff = train_b - train_A@s_hat_noncruel (loads from --cancel_noncruel_npy)."
        ),
    )
    ap.add_argument(
        "--cancel_noncruel_npy",
        default=None,
        help="When --cancel_noncruel_mode=pred_cancel_noncruel: template path to per-seed npy (may contain {h}/{seed}).",
    )
    ap.add_argument("--oracle_debug", action="store_true", help="Allow oracle-only modes (writes should go under oracle_debug/).")
    ap.add_argument("--skip_scores_orig", action="store_true", help="Skip orig-space scoring (faster)")
    args = ap.parse_args()

    secret_dir = Path(args.secret_dir).expanduser().resolve()
    if not secret_dir.is_dir():
        raise SystemExit(f"--secret_dir not found: {secret_dir}")
    out_root = Path(args.out_dir).expanduser().resolve() if args.out_dir else secret_dir
    out_root.mkdir(parents=True, exist_ok=True)
    out_tag = str(args.out_tag or "")
    # keep tag filesystem-friendly
    out_tag = "".join(ch if (ch.isalnum() or ch in "-_=.") else "_" for ch in out_tag)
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
    Icruel_full = list(Icruel)
    if not Icruel:
        raise SystemExit("varcut.Icruel is empty; cannot export cruel candidates.")
    cruel_dim = None
    if args.cruel_dim is not None:
        cruel_dim = int(args.cruel_dim)
        cruel_dim = max(1, min(cruel_dim, len(Icruel)))
        Icruel = Icruel[:cruel_dim]
    Ichill = list(map(int, varcut.get("Ichill", [])))
    Icool = list(map(int, varcut.get("Icool", [])))
    Inoncruel = sorted(set(Ichill + Icool))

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

    # Optional aggregate meta
    meta_path = out_root / "cruel_candidates_meta.json"
    meta: Dict[str, Any] = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            meta = {}
    entries = meta.get("entries", {})
    if not isinstance(entries, dict):
        entries = {}

    score_mode = str(args.score_mode)
    if score_mode == "score_centered_min":
        objective = "min std(center((train_A@cand - train_b) mod q))"
    elif score_mode == "score_uncentered_max":
        objective = "max std((train_A@cand - train_b) mod q)"
    else:
        raise SystemExit(f"Unknown --score_mode: {score_mode}")

    base_meta = {
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "secret_dir": str(secret_dir),
        "out_dir": str(out_root),
        "out_tag": out_tag,
        "sample_dump_dir": str(sample_dump_dir),
        "q": int(q),
        "sigma": float(sigma),
        "secret_type": secret_type,
        "train_A_md5": train_A_md5,
        "N": n,
        "m_rows": m,
        "varcut_index_space": varcut.get("index_space"),
        "cruel_dim": int(cruel_dim) if cruel_dim is not None else None,
        "Icruel": Icruel,
        "Icruel_len": int(len(Icruel)),
        "Icruel_full_len": int(len(Icruel_full)),
        "Inoncruel_len": int(len(Inoncruel)),
        "cruel_beam_width": int(args.cruel_beam_width),
        "cruel_beam_pool": int(args.cruel_beam_pool),
        "B_out": int(args.B_out),
        "b_cruel_rule": f"override={int(args.b_cruel)}" if args.b_cruel is not None else "round(h*|Icruel|/N)",
        "score_mode": score_mode,
        "objective": objective,
        "index_space": "train_A_profile",
        "cancel_noncruel_mode": str(args.cancel_noncruel_mode),
    }

    if str(args.cancel_noncruel_mode) == "oracle_cancel_noncruel" and not bool(args.oracle_debug):
        raise SystemExit("--cancel_noncruel_mode=oracle_cancel_noncruel is ORACLE-ONLY; pass --oracle_debug to allow it.")
    if str(args.cancel_noncruel_mode) == "pred_cancel_noncruel" and not args.cancel_noncruel_npy:
        raise SystemExit("--cancel_noncruel_mode=pred_cancel_noncruel requires --cancel_noncruel_npy template/path.")

    for seed in seeds:
        seed = int(seed)
        key = f"h{h}_seed{seed}_B{int(args.B_out)}{out_tag}"
        out_path = out_root / f"cruel_candidates_h{h}_seed{seed}_B{int(args.B_out)}{out_tag}.npz"
        exists_and_skip = bool(out_path.exists() and (not bool(args.overwrite)))
        want_probe = int(args.probe_b_cruel_delta) > 0
        if exists_and_skip and not want_probe:
            entries[key] = {"h": h, "seed": seed, "status": "exists", "path": str(out_path)}
            print(f"using existing candidates: B_out={int(args.B_out)} file={out_path}")
            continue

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

        t0 = time.perf_counter()
        b_train = np.load(train_b_path).astype(np.int64).reshape(-1)
        b_orig = np.load(orig_b_path).astype(np.int64).reshape(-1)
        if b_train.shape[0] != m:
            raise SystemExit(f"train_b rows {b_train.shape[0]} != train_A rows {m} for seed={seed}")

        # Optional residual-cancellation: build effective b for scoring in train/reduced space.
        b_eff = b_train
        cancel_meta: Dict[str, Any] = {"mode": str(args.cancel_noncruel_mode)}
        if str(args.cancel_noncruel_mode) != "none":
            s_noncruel_bits = np.zeros((n,), dtype=np.int64)
            if str(args.cancel_noncruel_mode) == "oracle_cancel_noncruel":
                secret_path = secret_dir / f"secret_{h}_{seed}.npy"
                if not secret_path.exists():
                    raise SystemExit(f"--cancel_noncruel_mode=oracle_cancel_noncruel requires secret at {secret_path}")
                s_true = np.load(secret_path).astype(np.int64).reshape(-1)
                if s_true.shape[0] != n:
                    raise SystemExit(f"secret has N={s_true.shape[0]} but train_A has N={n} at {secret_path}")
                if Inoncruel:
                    idx_nc = np.asarray(Inoncruel, dtype=int)
                    s_noncruel_bits[idx_nc] = (s_true[idx_nc] != 0).astype(np.int64)
                cancel_meta["source"] = "secret_true"
                cancel_meta["secret_path"] = str(secret_path)
                cancel_meta["w_true_noncruel"] = int(np.sum(s_noncruel_bits != 0))
            elif str(args.cancel_noncruel_mode) == "pred_cancel_noncruel":
                templ = str(args.cancel_noncruel_npy)
                path_str = templ.format(seed=int(seed), h=int(h)) if ("{seed}" in templ or "{h}" in templ) else templ
                p = Path(path_str).expanduser().resolve()
                if not p.exists():
                    raise SystemExit(f"--cancel_noncruel_npy not found: {p}")
                s_hat = np.load(p).astype(np.int64).reshape(-1)
                if s_hat.shape[0] != n:
                    raise SystemExit(f"--cancel_noncruel_npy must have shape (N,) with N={n}, got {s_hat.shape} at {p}")
                if Inoncruel:
                    idx_nc = np.asarray(Inoncruel, dtype=int)
                    s_noncruel_bits[idx_nc] = (s_hat[idx_nc] != 0).astype(np.int64)
                cancel_meta["source"] = "npy"
                cancel_meta["npy_path"] = str(p)
                cancel_meta["w_hat_noncruel"] = int(np.sum(s_noncruel_bits != 0))
            else:
                raise SystemExit(f"Unknown cancel_noncruel_mode: {args.cancel_noncruel_mode}")

            contrib = _sum_A_cols_bits(A_train, Inoncruel, s_noncruel_bits)
            b_eff = ((b_train - contrib) % q).astype(np.int64)
            cancel_meta["b_eff_desc"] = "b_eff = (train_b - train_A@s_noncruel) mod q"

        # Determine b_cruel (ones in Icruel)
        if args.b_cruel is not None:
            b_cruel = int(args.b_cruel)
        else:
            b_cruel = int(round(float(h) * (float(len(Icruel)) / float(max(1, n)))))
        b_cruel = max(0, min(b_cruel, len(Icruel)))

        # Optional multi-b search: merge candidates across several b_cruel values.
        b_list = _parse_int_list(args.b_cruel_list)
        if b_list is None and int(args.b_cruel_list_delta) > 0:
            d = int(args.b_cruel_list_delta)
            b_list = list(range(max(0, b_cruel - d), min(len(Icruel), b_cruel + d) + 1))
        if b_list is None:
            b_list = [int(b_cruel)]
        b_list = [int(max(0, min(len(Icruel), x))) for x in b_list]
        b_list = sorted(set(b_list))

        pool, pool_scores = _select_pool_by_one_step_score(
            A=A_train,
            b=b_eff,
            q=q,
            Icruel=Icruel,
            pool_size=int(args.cruel_beam_pool),
            score_mode=score_mode,
        )

        scores_red = None
        cands = None
        chosen_lists = None
        b_per = None
        if exists_and_skip:
            entries[key] = {"h": h, "seed": seed, "status": "exists", "path": str(out_path)}
            print(f"using existing candidates: B_out={int(args.B_out)} file={out_path}")
        else:
            if len(b_list) == 1:
                scores_red, cands, chosen_lists = _beam_search_topB_cruel(
                    A=A_train,
                    b=b_eff,
                    q=q,
                    pool=pool,
                    b_cruel=int(b_list[0]),
                    beam_width=int(args.cruel_beam_width),
                    B_out=int(args.B_out),
                    score_mode=score_mode,
                )
                b_per = np.full((int(cands.shape[0]),), int(b_list[0]), dtype=np.int16)
            else:
                by_b = _beam_search_collect_depths(
                    A=A_train,
                    b=b_eff,
                    q=q,
                    pool=pool,
                    depths=b_list,
                    beam_width=int(args.cruel_beam_width),
                    B_each=int(args.B_out),
                    score_mode=score_mode,
                )
                merged: List[Tuple[float, int, Tuple[int, ...]]] = []
                for bb in b_list:
                    for sc, idxs in by_b.get(int(bb), []):
                        merged.append((float(sc), int(bb), tuple(int(x) for x in idxs)))
                merged.sort(key=(lambda t: (-t[0], t[1], t[2])) if (score_mode == "score_uncentered_max") else (lambda t: (t[0], t[1], t[2])))
                merged = merged[: int(args.B_out)]
                scores_red = np.array([t[0] for t in merged], dtype=np.float64)
                cands = np.zeros((len(merged), n), dtype=np.int8)
                chosen_lists = []
                b_per = np.zeros((len(merged),), dtype=np.int16)
                for i, (_sc, bb, idxs) in enumerate(merged):
                    chosen = list(idxs)
                    chosen_lists.append(chosen)
                    b_per[i] = int(bb)
                    if chosen:
                        cands[i, np.asarray(chosen, dtype=int)] = 1

        scores_orig = None
        if (cands is not None) and (not bool(args.skip_scores_orig)):
            so = np.zeros(len(scores_red), dtype=np.float64)
            for i in range(len(scores_red)):
                so[i] = float(_score_std_error(origA.astype(np.int64), b_orig, np.asarray(cands[i], dtype=np.int64), q))
            scores_orig = so

        if cands is not None:
            if b_per is None:
                b_per = np.full((int(cands.shape[0]),), int(b_cruel), dtype=np.int16)
            meta_json = json.dumps(
                {
                    **base_meta,
                    "h": h,
                    "seed": seed,
                    "b_cruel": int(b_list[0]) if len(b_list) == 1 else None,
                    "b_cruel_list": b_list if len(b_list) > 1 else None,
                    "b_cruel_k0": int(b_cruel),
                    "pool": pool,
                    "pool_one_step_scores": pool_scores,
                    "B_out_actual": int(cands.shape[0]),
                    "cancel_noncruel": cancel_meta if (str(args.cancel_noncruel_mode) != "none") else None,
                    "export_runtime_s": float(time.perf_counter() - t0),
                }
            )

            if scores_orig is None:
                np.savez_compressed(out_path, cands=cands, scores_red=scores_red, b_cruel_per_cand=b_per, meta_json=np.array(meta_json))
            else:
                np.savez_compressed(
                    out_path,
                    cands=cands,
                    scores_red=scores_red,
                    scores_orig=scores_orig,
                    b_cruel_per_cand=b_per,
                    meta_json=np.array(meta_json),
                )

            print(f"exported candidates: B_out={int(args.B_out)} file={out_path}")

            entries[key] = {
                "h": h,
                "seed": seed,
                "status": "ok",
                "path": str(out_path),
                "b_cruel": int(b_list[0]) if len(b_list) == 1 else None,
                "b_cruel_list": b_list if len(b_list) > 1 else None,
                "cancel_noncruel_mode": str(args.cancel_noncruel_mode),
                "B_out": int(cands.shape[0]),
                "best_score_red": float(scores_red[0]) if len(scores_red) else None,
                "best_score_orig": float(scores_orig[0]) if (scores_orig is not None and len(scores_orig)) else None,
                "runtime_s": float(time.perf_counter() - t0),
            }

        # Optional diagnostic probe: try a small b_cruel range and report oracle truth-rank/hamming on Icruel.
        # This does NOT modify the exported candidates unless the user explicitly sets --b_cruel.
        if int(args.probe_b_cruel_delta) > 0:
            try:
                secret_path = secret_dir / f"secret_{h}_{seed}.npy"
                if secret_path.exists():
                    s_true = np.load(secret_path).astype(np.int64).reshape(-1)
                    true_bits = (s_true != 0)
                    idx = np.asarray(Icruel, dtype=int)
                    true_cruel = true_bits[idx] if len(idx) else np.zeros(0, dtype=bool)
                    n_true_pos = int(np.sum(true_cruel))
                    # k0 = current b_cruel choice
                    k0 = int(b_cruel)
                    d = int(args.probe_b_cruel_delta)
                    cand_bs = sorted(set(int(max(0, min(len(Icruel), x))) for x in range(k0 - d, k0 + d + 1)))
                    probe = {
                        "h": int(h),
                        "seed": int(seed),
                        "N": int(n),
                        "Icruel_len": int(len(Icruel)),
                        "n_true_pos_Icruel": int(n_true_pos),
                        "k0": int(k0),
                        "delta": int(d),
                        "B_out": int(args.B_out),
                        "beam_width": int(args.cruel_beam_width),
                        "beam_pool": int(args.cruel_beam_pool),
                        "candidates": [],
                        "best_by_hamming": None,
                    }
                    for bb in cand_bs:
                        sc_red_b, c_b, _chosen = _beam_search_topB_cruel(
                            A=A_train,
                            b=b_eff,
                            q=q,
                            pool=pool,
                            b_cruel=int(bb),
                            beam_width=int(args.cruel_beam_width),
                            B_out=int(args.B_out),
                            score_mode=score_mode,
                        )
                        # Order is already 'better-first' but keep it explicit.
                        if score_mode == "score_uncentered_max":
                            order = np.lexsort((np.arange(len(sc_red_b)), -sc_red_b))
                        else:
                            order = np.lexsort((np.arange(len(sc_red_b)), sc_red_b))
                        c_b = np.asarray(c_b)[order]
                        # Oracle eval on Icruel: exact rank + best hamming + best recall
                        best_ham = None
                        exact_rank = None
                        best_rec = None
                        for i in range(int(c_b.shape[0])):
                            pred = (np.asarray(c_b[i], dtype=np.int64).reshape(-1)[idx] != 0) if len(idx) else np.zeros(0, dtype=bool)
                            ham = int(np.sum(pred != true_cruel))
                            if best_ham is None or ham < best_ham:
                                best_ham = ham
                            if ham == 0 and exact_rank is None:
                                exact_rank = i + 1
                            if n_true_pos > 0:
                                rec = float(np.sum(pred & true_cruel) / n_true_pos)
                                best_rec = rec if (best_rec is None or rec > best_rec) else best_rec
                        row = {
                            "b_cruel": int(bb),
                            "true_cruel_rank_in_topB": int(exact_rank) if exact_rank is not None else None,
                            "true_cruel_hamming_best_over_B": int(best_ham) if best_ham is not None else None,
                            "true_cruel_recall_best_over_B": float(best_rec) if best_rec is not None else None,
                        }
                        probe["candidates"].append(row)
                        if best_ham is not None:
                            if probe["best_by_hamming"] is None or int(best_ham) < int(probe["best_by_hamming"]["true_cruel_hamming_best_over_B"]):
                                probe["best_by_hamming"] = dict(row)
                    probe_path = out_root / f"cruel_probe_bcruel_h{h}_seed{seed}_B{int(args.B_out)}{out_tag}.json"
                    probe_path.write_text(json.dumps(probe, indent=2))
                    bb = probe.get("best_by_hamming") or {}
                    print(
                        f"probe_b_cruel: seed={seed} best_b={bb.get('b_cruel')} "
                        f"best_ham={bb.get('true_cruel_hamming_best_over_B')} exact_rank={bb.get('true_cruel_rank_in_topB')}"
                    )
                else:
                    print(f"probe_b_cruel: seed={seed} skipped (missing secret at {secret_path})")
            except Exception as e:
                print(f"probe_b_cruel: seed={seed} failed: {type(e).__name__}: {e}")

    meta_out = dict(base_meta)
    meta_out["entries"] = entries
    meta_path.write_text(json.dumps(meta_out, indent=2))
    print(f"Wrote/updated: {meta_path}")


if __name__ == "__main__":
    main()


