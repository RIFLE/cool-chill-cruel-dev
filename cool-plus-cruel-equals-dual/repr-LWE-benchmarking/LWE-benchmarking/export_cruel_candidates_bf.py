#!/usr/bin/env python3
"""
Export TOP-B cruel candidates using Cool&Cruel-style *brute-force scoring* (torch matmul).

This is a heavier but higher-fidelity Stage-1 generator than the beam-search exporter.
It is meant to help align CCC Stage-1 with the C&C reference when beam search is too myopic.

Writes (into --out_dir):
  - cruel_candidates_h{h}_seed{seed}_B{B_out}{out_tag}.npz
      * cands: (B, N) int8 in train_A_profile index space (0/1)
      * scores_red: (B,) float64  torch BF score (std of (A@s-b) mod Q_use), larger is better
      * b_cruel_per_cand: (B,) int16 weight within Icruel (after expansion)
      * meta_json: JSON string with train_A_md5, Icruel, q/q_use, rows_used, batch_size, etc.

Notes:
  - This exporter does NOT use any oracle/truth information.
  - Optional C&C-style scaling is supported via --q_small (default 10) which maps values by (x/q)*q_small.
  - Runtime can explode for large (|Icruel| choose b); use --max_batches or --max_seconds for capped runs.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def _stable_u32_from_str(s: str) -> int:
    import hashlib

    h = hashlib.md5(s.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little", signed=False)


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
        import pickle

        with open(p_pkl, "rb") as f:
            obj = pickle.load(f)
        return obj if isinstance(obj, dict) else vars(obj)
    raise FileNotFoundError(f"Missing params.json/params.pkl in {secret_dir}")


def _parse_seeds(arg_seeds: str, secret_dir: Path, h: int) -> List[int]:
    s = str(arg_seeds).strip().lower()
    if s in ("all", "*"):
        out: List[int] = []
        for p in sorted(secret_dir.glob(f"secret_{h}_*.npy")):
            try:
                out.append(int(p.stem.split("_")[-1]))
            except Exception:
                continue
        return sorted(set(out))
    parts = [x.strip() for x in s.split(",") if x.strip()]
    return [int(x) for x in parts] if parts else []


def _parse_int_list(s: Optional[str]) -> List[int]:
    if not s:
        return []
    out: List[int] = []
    for part in str(s).split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return out


def _batched(it, n: int):
    batch: List[Any] = []
    for x in it:
        batch.append(x)
        if len(batch) >= n:
            yield batch
            batch = []
    if batch:
        yield batch


def main() -> None:
    ap = argparse.ArgumentParser(description="Export TOP-B cruel candidates (torch brute-force scorer).")
    ap.add_argument("--secret_dir", required=True)
    ap.add_argument("--out_dir", default=None, help="Where to write candidates (default: secret_dir)")
    ap.add_argument("--out_tag", default="", help="Optional suffix appended to output filenames.")
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--seeds", default="all", help="Comma list or 'all' (default)")
    ap.add_argument("--overwrite", action="store_true")

    ap.add_argument("--B_out", type=int, default=64)
    ap.add_argument("--b_cruel_list", default=None, help="Comma list of b values to enumerate (recommended).")
    ap.add_argument("--b_cruel_delta", type=int, default=0, help="If >0, uses [k0-d..k0+d] around k0=round(h*|Icruel|/N).")
    ap.add_argument(
        "--merge_mode",
        default="auto",
        choices=["auto", "global_topk", "per_b_balanced"],
        help=(
            "How to merge candidates when b_cruel_list has multiple values. "
            "auto=per_b_balanced if multi-b else global_topk. "
            "global_topk keeps one global Top-B across all b (can drown small b). "
            "per_b_balanced keeps a fair Top-(~B/|b_list|) per b and merges in a balanced order."
        ),
    )
    ap.add_argument("--batch_size", type=int, default=2048, help="Number of combinations per torch batch.")

    ap.add_argument("--max_rows", type=int, default=20000, help="Row subsample size for scoring (0=all rows).")
    ap.add_argument("--q_small", type=int, default=10, help="C&C-style score modulus after scaling (0 disables scaling).")
    ap.add_argument("--device", default="cuda:0", help="torch device, e.g. 'cuda:0' or 'cpu'")
    ap.add_argument("--compile_bf", type=int, default=0, help="Use torch.compile for brute force kernel (0/1).")

    ap.add_argument("--max_batches", type=int, default=0, help="Cap batches per b (0=unlimited).")
    ap.add_argument("--max_seconds", type=float, default=0.0, help="Cap seconds per b (0=unlimited).")
    args = ap.parse_args()

    import torch

    from src.cruel_cool.single_worker_attack import brute_force_one_batch

    secret_dir = Path(args.secret_dir).expanduser().resolve()
    if not secret_dir.is_dir():
        raise SystemExit(f"--secret_dir not found: {secret_dir}")
    out_root = Path(args.out_dir).expanduser().resolve() if args.out_dir else secret_dir
    out_root.mkdir(parents=True, exist_ok=True)
    out_tag = str(args.out_tag or "")
    out_tag = "".join(ch if (ch.isalnum() or ch in "-_=.") else "_" for ch in out_tag)
    h = int(args.h)

    params = _load_params_from_secret_dir(secret_dir)
    q = int(params.get("Q", params.get("q", 0)))
    if q <= 0:
        raise SystemExit(f"Could not infer q from {secret_dir}/params.*")

    sample_dump_dir = secret_dir.parent
    train_A_path = sample_dump_dir / "train_A.npy"
    varcut_path = sample_dump_dir / "varcut.json"
    if not train_A_path.exists():
        raise SystemExit(f"Missing train_A.npy at {train_A_path}")
    if not varcut_path.exists():
        raise SystemExit(f"Missing varcut.json at {varcut_path}")

    varcut = json.loads(varcut_path.read_text())
    if varcut.get("index_space") != "train_A_profile":
        raise SystemExit(f"varcut.index_space mismatch: {varcut.get('index_space')}")
    Icruel = list(map(int, varcut.get("Icruel", [])))
    if not Icruel:
        raise SystemExit("varcut.Icruel is empty; cannot brute-force.")

    A_train = np.load(train_A_path, mmap_mode="r")
    train_A_md5 = _md5_file(train_A_path)
    m = int(A_train.shape[0])
    N = int(A_train.shape[1])
    D = int(len(Icruel))

    B_out = int(max(1, int(args.B_out)))
    batch_size = int(max(1, int(args.batch_size)))
    max_rows = int(args.max_rows)
    q_small = int(args.q_small)
    Q_use = int(q_small) if q_small > 0 else int(q)

    # Determine b list
    b_list = _parse_int_list(args.b_cruel_list)
    if not b_list:
        k0 = int(round(float(h) * float(D) / float(N))) if N > 0 else 0
        if int(args.b_cruel_delta) > 0:
            d = int(args.b_cruel_delta)
            b_list = list(range(max(0, k0 - d), min(D, k0 + d) + 1))
        else:
            b_list = [k0]
    b_list = sorted(set(int(max(0, min(D, bb))) for bb in b_list))
    if not b_list:
        b_list = [0]

    seeds = _parse_seeds(str(args.seeds), secret_dir, h)
    if not seeds:
        raise SystemExit(f"No seeds found for h={h} under {secret_dir}")

    # Optional compilation (can be slow to start)
    brute_force_fn = brute_force_one_batch
    if int(args.compile_bf):
        brute_force_fn = torch.compile(brute_force_one_batch)

    for seed in seeds:
        seed = int(seed)
        out_path = out_root / f"cruel_candidates_h{h}_seed{seed}_B{B_out}{out_tag}.npz"
        if out_path.exists() and (not bool(args.overwrite)):
            print(f"using existing candidates: B_out={B_out} file={out_path}")
            continue

        train_b_path = secret_dir / f"train_b_{h}_{seed}.npy"
        if not train_b_path.exists():
            raise SystemExit(f"Missing train_b for seed={seed}: {train_b_path}")
        b_train = np.load(train_b_path).astype(np.float64).reshape(-1)
        if b_train.shape[0] != m:
            raise SystemExit(f"train_b rows {b_train.shape[0]} != train_A rows {m} for seed={seed}")

        # Deterministic row subsample for scoring.
        if max_rows > 0 and max_rows < m:
            rng = np.random.default_rng(_stable_u32_from_str(f"{train_A_md5}:{h}:{seed}:bf_rows:{max_rows}"))
            rows = rng.choice(m, size=max_rows, replace=False)
            rows = np.sort(rows.astype(int))
        else:
            rows = np.arange(m, dtype=int)

        # Materialize A[:,Icruel] on chosen rows.
        A_sub = np.asarray(A_train[np.asarray(rows, dtype=int)][:, np.asarray(Icruel, dtype=int)], dtype=np.float64)
        b_sub = np.asarray(b_train[np.asarray(rows, dtype=int)], dtype=np.float64)

        if q_small > 0:
            # C&C-style scaling to smaller modulus for scoring.
            scale = float(q_small) / float(q)
            A_sub = A_sub * scale
            b_sub = b_sub * scale

        device = str(args.device)
        RAs = torch.tensor(A_sub, dtype=torch.float16, device=device)
        RBs = torch.tensor(b_sub, dtype=torch.float16, device=device)

        # Decide merge strategy (MARK: multi-b Top-K bias fix)
        merge_mode = str(args.merge_mode)
        if merge_mode == "auto":
            merge_mode = "per_b_balanced" if len(b_list) > 1 else "global_topk"

        possible_values = (1,)  # binary support (0/1)
        t_seed0 = time.perf_counter()
        total_batches = 0

        # Storage for final candidates (in Icruel-profile space)
        out_scores: List[float] = []
        out_bits_D: List[np.ndarray] = []
        out_b: List[int] = []

        if merge_mode == "global_topk":
            # Legacy behavior: keep one global top_n across all b values (can drown small b).
            top_n = [
                torch.zeros(B_out, device=device, dtype=torch.float16),
                torch.zeros((B_out, D), device=device, dtype=torch.float16),
            ]
            for b_cruel in b_list:
                b_cruel = int(b_cruel)
                if b_cruel <= 0 or b_cruel > D:
                    continue
                n_total = math.comb(D, b_cruel)
                print(
                    f"[bf] h={h} seed={seed} D={D} b={b_cruel} total={n_total} "
                    f"rows={int(rows.size)} Q_use={Q_use} batch={batch_size} device={device}"
                )
                t_b0 = time.perf_counter()
                combs = _batched(__import__("itertools").combinations(range(D), b_cruel), batch_size)
                for bi, batch in enumerate(combs, start=1):
                    total_batches += 1
                    if int(args.max_batches) > 0 and bi > int(args.max_batches):
                        break
                    if float(args.max_seconds) > 0.0 and (time.perf_counter() - t_b0) > float(args.max_seconds):
                        break
                    secret_combs = torch.tensor(batch, device=device, dtype=torch.int64)
                    top_n = brute_force_fn(
                        secret_combs,
                        RAs,
                        RBs,
                        top_n,
                        int(Q_use),
                        int(D),
                        possible_values=possible_values,
                    )
                    if bi % 200 == 0:
                        elapsed = time.perf_counter() - t_b0
                        print(f"  ... batches={bi} elapsed={elapsed:.1f}s")

            top_vals = top_n[0].detach().cpu().numpy().astype(np.float64).reshape(-1)
            top_part = top_n[1].detach().cpu().numpy()
            top_bits = (top_part != 0).astype(np.int8)  # (B,D)
            out_scores = [float(x) for x in top_vals.tolist()]
            out_bits_D = [np.asarray(top_bits[i], dtype=np.int8) for i in range(int(top_bits.shape[0]))]
            out_b = [int(np.sum(out_bits_D[i] != 0)) for i in range(len(out_bits_D))]
        else:
            # MARK: per-b balanced export to prevent large-b domination when b_list is wide.
            # Keep a fair Top-(~B/|b_list|) per b (within-Icruel weight), then merge candidates in a balanced order.
            b_list_enum = [int(bb) for bb in b_list if 1 <= int(bb) <= int(D)]
            b_list_enum = sorted(set(b_list_enum))
            if not b_list_enum:
                b_list_enum = [0]

            # k0 is the "expected" cruel weight under a uniform secret spread.
            k0 = int(round(float(h) * float(D) / float(max(1, N))))
            k0 = max(0, min(int(D), int(k0)))

            # If too many b values for B_out, keep the closest ones to k0.
            if len(b_list_enum) > int(B_out):
                b_list_enum = sorted(b_list_enum, key=lambda bb: (abs(int(bb) - int(k0)), int(bb)))[: int(B_out)]
                b_list_enum = sorted(set(int(bb) for bb in b_list_enum))

            # Allocate B_out slots across b values.
            # Use a Hypergeometric prior for w_true_cruel ~ Hypergeom(N, D=|Icruel|, h),
            # but still keep at least 1 per b in the requested range (when possible).
            # This avoids both:
            #  - large-b domination under raw score, and
            #  - wasting most of B_out on extremely unlikely b values.
            def _logC(n: int, k: int) -> float:
                if k < 0 or k > n:
                    return float("-inf")
                return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)

            logs: List[float] = []
            for bb in b_list_enum:
                bb = int(bb)
                # Hypergeom support: 0<=bb<=D and 0<=h-bb<=N-D
                if (int(h) - bb) < 0 or (int(h) - bb) > (int(N) - int(D)):
                    logs.append(float("-inf"))
                else:
                    logs.append(_logC(int(D), bb) + _logC(int(N) - int(D), int(h) - bb))
            mx = max((x for x in logs if x != float("-inf")), default=float("-inf"))
            ws = [0.0 if x == float("-inf") else math.exp(float(x - mx)) for x in logs]
            sw = float(sum(ws))
            if sw <= 0.0:
                ws = [1.0 for _ in b_list_enum]
                sw = float(len(ws))
            ws = [float(w / sw) for w in ws]

            min_each = 1 if int(B_out) >= int(len(b_list_enum)) else 0
            keep = [int(min_each) for _ in b_list_enum]
            remB = int(B_out) - int(sum(keep))
            raw = [float(w) * float(remB) for w in ws]
            extra = [int(math.floor(x)) for x in raw]
            keep = [int(k + e) for (k, e) in zip(keep, extra)]
            left = int(B_out) - int(sum(keep))
            frac = [float(x - math.floor(x)) for x in raw]
            order = sorted(range(len(b_list_enum)), key=lambda i: (-frac[i], abs(int(b_list_enum[i]) - int(k0)), int(b_list_enum[i])))
            for i in order:
                if left <= 0:
                    break
                keep[i] += 1
                left -= 1

            b_to_keep: Dict[int, int] = {int(b_list_enum[i]): int(keep[i]) for i in range(len(b_list_enum))}

            # Collect top candidates for each b separately.
            per_b: Dict[int, Dict[str, Any]] = {}
            for b_cruel in b_list_enum:
                b_cruel = int(b_cruel)
                if b_cruel == 0:
                    # Only one candidate: all-zero on Icruel.
                    # Compute score in the same uncentered mod space: std((-b) mod Q_use).
                    err0 = torch.remainder(-RBs, float(int(Q_use))).to(dtype=torch.float32)
                    sc0 = float(torch.std(err0).detach().cpu().item())
                    per_b[b_cruel] = {
                        "scores": np.array([sc0], dtype=np.float64),
                        "bits": np.zeros((1, D), dtype=np.int8),
                    }
                    continue

                keep = int(b_to_keep.get(b_cruel, 0))
                if keep <= 0:
                    continue
                # Can't keep more than the total number of combinations at this b.
                n_total = int(math.comb(D, b_cruel))
                keep = int(min(keep, n_total))
                if keep <= 0:
                    continue

                print(
                    f"[bf] h={h} seed={seed} D={D} b={b_cruel} total={n_total} "
                    f"rows={int(rows.size)} Q_use={Q_use} batch={batch_size} device={device} keep={keep}"
                )
                top_n_b = [
                    torch.zeros(int(keep), device=device, dtype=torch.float16),
                    torch.zeros((int(keep), D), device=device, dtype=torch.float16),
                ]
                t_b0 = time.perf_counter()
                combs = _batched(__import__("itertools").combinations(range(D), b_cruel), batch_size)
                for bi, batch in enumerate(combs, start=1):
                    total_batches += 1
                    if int(args.max_batches) > 0 and bi > int(args.max_batches):
                        break
                    if float(args.max_seconds) > 0.0 and (time.perf_counter() - t_b0) > float(args.max_seconds):
                        break
                    secret_combs = torch.tensor(batch, device=device, dtype=torch.int64)
                    top_n_b = brute_force_fn(
                        secret_combs,
                        RAs,
                        RBs,
                        top_n_b,
                        int(Q_use),
                        int(D),
                        possible_values=possible_values,
                    )
                    if bi % 200 == 0:
                        elapsed = time.perf_counter() - t_b0
                        print(f"  ... b={b_cruel} batches={bi} elapsed={elapsed:.1f}s")

                vals = top_n_b[0].detach().cpu().numpy().astype(np.float64).reshape(-1)
                part = top_n_b[1].detach().cpu().numpy()
                bits = (part != 0).astype(np.int8)
                # Filter out any unfilled rows (shouldn't happen when keep <= n_total, but safe).
                b_per_row = bits.sum(axis=1).astype(int)
                ok = (b_per_row == int(b_cruel))
                vals = vals[ok]
                bits = bits[ok]
                # Sort within-b by score desc (deterministic tie-break by row index).
                if vals.size:
                    order = np.lexsort((np.arange(int(vals.size)), -vals))
                    vals = vals[order]
                    bits = bits[order]
                per_b[b_cruel] = {"scores": vals, "bits": bits}

            # Merge in a balanced order; prioritize b near k0 first to help early success checks.
            b_order = sorted(per_b.keys(), key=lambda bb: (abs(int(bb) - int(k0)), int(bb)))
            ptr: Dict[int, int] = {int(bb): 0 for bb in b_order}
            # Round-robin merge
            while len(out_scores) < int(B_out):
                added = False
                for bb in b_order:
                    i = int(ptr[int(bb)])
                    scores_bb = per_b[int(bb)]["scores"]
                    bits_bb = per_b[int(bb)]["bits"]
                    if i < int(scores_bb.shape[0]):
                        out_scores.append(float(scores_bb[i]))
                        out_bits_D.append(np.asarray(bits_bb[i], dtype=np.int8))
                        out_b.append(int(bb))
                        ptr[int(bb)] = i + 1
                        added = True
                        if len(out_scores) >= int(B_out):
                            break
                if not added:
                    break

            # If still short (due to caps/timeouts), fill remaining by descending score from leftovers.
            if len(out_scores) < int(B_out):
                leftovers: List[Tuple[float, int, np.ndarray]] = []
                for bb in b_order:
                    i0 = int(ptr[int(bb)])
                    scores_bb = per_b[int(bb)]["scores"]
                    bits_bb = per_b[int(bb)]["bits"]
                    for i in range(i0, int(scores_bb.shape[0])):
                        leftovers.append((float(scores_bb[i]), int(bb), np.asarray(bits_bb[i], dtype=np.int8)))
                leftovers.sort(key=lambda t: (-t[0], t[1]))
                for sc, bb, bits in leftovers:
                    if len(out_scores) >= int(B_out):
                        break
                    out_scores.append(float(sc))
                    out_bits_D.append(np.asarray(bits, dtype=np.int8))
                    out_b.append(int(bb))

        # Expand to full N (train_A_profile index space).
        scores_arr = np.asarray(out_scores, dtype=np.float64).reshape(-1)
        bits_arr = np.asarray(out_bits_D, dtype=np.int8)
        if bits_arr.ndim != 2 or bits_arr.shape[1] != int(D):
            raise SystemExit(f"internal error: bits_arr shape {bits_arr.shape} != (B,D)=(*,{D})")
        cands = np.zeros((int(bits_arr.shape[0]), N), dtype=np.int8)
        cands[:, np.asarray(Icruel, dtype=int)] = bits_arr
        # Prefer b from merge list (more robust under filtering); fallback to computed weight.
        if len(out_b) == int(bits_arr.shape[0]):
            b_per = np.asarray(out_b, dtype=np.int16).reshape(-1)
        else:
            b_per = bits_arr.sum(axis=1).astype(np.int16)

        meta = {
            "method": "torch_bruteforce",
            "train_A_md5": train_A_md5,
            "index_space": "train_A_profile",
            "q": int(q),
            "q_small": int(q_small),
            "Q_use": int(Q_use),
            "rows_used": int(rows.size),
            "max_rows": int(max_rows),
            "device": device,
            "batch_size": int(batch_size),
            "compile_bf": bool(int(args.compile_bf)),
            "B_out": int(B_out),
            "B_out_actual": int(cands.shape[0]),
            "Icruel": Icruel,
            "Icruel_len": int(D),
            # Align with run_ccc_one.py sorting conventions (bigger score is better here).
            "score_mode": "score_uncentered_max",
            "objective": "max std((train_A@cand - train_b) mod Q_use)  # brute-force torch scorer",
            "b_cruel_list": [int(x) for x in b_list],
            "b_cruel": int(b_list[0]) if (len(b_list) == 1) else None,
            "merge_mode": str(merge_mode),
            # If merge_mode=per_b_balanced, candidates are already ordered (best-first within each b, then round-robin across b).
            # run_ccc_one.py should preserve this ordering (do not re-sort globally by score).
            "candidate_order": "as_exported" if str(merge_mode) == "per_b_balanced" else "global_score",
            "out_dir": str(out_root),
            "out_tag": out_tag,
            "max_batches": int(args.max_batches),
            "max_seconds": float(args.max_seconds),
            "elapsed_sec": float(time.perf_counter() - t_seed0),
            "total_batches": int(total_batches),
        }

        np.savez_compressed(
            out_path,
            cands=cands,
            scores_red=scores_arr,
            b_cruel_per_cand=b_per,
            meta_json=json.dumps(meta),
        )
        print(f"exported candidates: B_out={B_out} file={out_path}")


if __name__ == "__main__":
    main()

