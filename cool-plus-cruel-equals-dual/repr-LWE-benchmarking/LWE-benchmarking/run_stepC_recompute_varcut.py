#!/usr/bin/env python3
"""
Step C helper: recompute varcut.json for already-materialized runs (no BKZ).

This is for iterating on VarCut zoning parameters (including optional CNC_CRUEL_MAX_SIZE)
without re-running preprocessing/reduction.

It reads runs/<exp_id>/INDEX.json and overwrites (or skips) each item's:
  - <group_dir>/varcut.json

Note:
  - If you change VarCut zoning, you MUST re-run Step D (TrainChill export) and Step E (LR training),
    since Ichill and features depend on varcut.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def _import_compute_varcut() -> Any:
    """
    Import compute_varcut_for_trainA from ../reproduce.py (repo root of repr-LWE-benchmarking).
    """
    here = Path(__file__).resolve()
    repro_path = (here.parent.parent / "reproduce.py").resolve()
    if not repro_path.exists():
        raise SystemExit(f"Could not locate reproduce.py at {repro_path}")
    spec = importlib.util.spec_from_file_location("ccc_reproduce", str(repro_path))
    if spec is None or spec.loader is None:
        raise SystemExit(f"Failed to import reproduce.py from {repro_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    fn = getattr(mod, "compute_varcut_for_trainA", None)
    if fn is None:
        raise SystemExit("compute_varcut_for_trainA not found in reproduce.py")
    return fn


def main() -> None:
    ap = argparse.ArgumentParser(description="Recompute varcut.json for materialized runs/<exp_id> (fast, no BKZ).")
    ap.add_argument("--exp_dir", required=True, help="runs/<exp_id> root (materialized)")
    ap.add_argument("--overwrite", type=int, default=0, help="Overwrite existing varcut.json (0/1)")
    ap.add_argument("--only_h", type=int, default=None, help="If set, recompute only this h")
    ap.add_argument("--only_group", type=int, default=None, help="If set, recompute only this group")

    # VarCut knobs (defaults match reproduce.py env defaults)
    ap.add_argument("--smooth_w", type=int, default=None)
    ap.add_argument("--plateau_p", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--chill_min", type=int, default=None)
    ap.add_argument("--chill_max", type=int, default=None, help="Absolute cap on |Ichill| (default uses fraction)")
    ap.add_argument("--chill_max_frac", type=float, default=None, help="If --chill_max is None: cap = round(frac*N)")
    ap.add_argument("--adjust_step", type=float, default=None)
    ap.add_argument("--adjust_max_iter", type=int, default=None)
    ap.add_argument("--cruel_max", type=int, default=None, help="Optional cap on |Icruel| (moves tail into chill)")
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir).expanduser().resolve()
    idx_path = exp_dir / "INDEX.json"
    if not idx_path.exists():
        raise SystemExit(f"Missing INDEX.json at {idx_path}")
    index = _load_json(idx_path)
    fixed = index.get("fixed_params") or {}
    q = int(fixed.get("q") or 0)
    if q <= 0:
        raise SystemExit(f"Could not infer q from INDEX.json fixed_params: {fixed}")

    items = index.get("items") or []
    if not isinstance(items, list) or not items:
        raise SystemExit("INDEX.json items[] missing/empty")

    compute_varcut_for_trainA = _import_compute_varcut()

    n_done = 0
    n_skip = 0
    n_err = 0

    for it in items:
        try:
            h = int(it.get("h"))
            g = int(it.get("group"))
            if args.only_h is not None and int(args.only_h) != h:
                continue
            if args.only_group is not None and int(args.only_group) != g:
                continue
            group_dir = Path(str(it.get("group_dir"))).expanduser().resolve()
            train_a = group_dir / "train_A.npy"
            if not train_a.exists():
                raise FileNotFoundError(f"Missing train_A.npy at {train_a}")
            out_path = group_dir / "varcut.json"
            if out_path.exists() and not bool(int(args.overwrite)):
                n_skip += 1
                continue

            # Determine N for chill_max default if needed.
            import numpy as np

            A = np.load(train_a, mmap_mode="r")
            N = int(A.shape[1])

            smooth_w = int(args.smooth_w) if args.smooth_w is not None else int(os.environ.get("CNC_VARCUT_SMOOTH_W", 5))
            plateau_p = int(args.plateau_p) if args.plateau_p is not None else int(os.environ.get("CNC_VARCUT_PLATEAU_P", 10))
            alpha = float(args.alpha) if args.alpha is not None else float(os.environ.get("CNC_VARCUT_ALPHA", 0.7))
            beta = float(args.beta) if args.beta is not None else float(os.environ.get("CNC_VARCUT_BETA", 0.2))
            chill_min = int(args.chill_min) if args.chill_min is not None else int(os.environ.get("CNC_CHILL_MIN_SIZE", 5))
            chill_max = None
            if args.chill_max is not None:
                chill_max = int(args.chill_max)
            else:
                frac = float(args.chill_max_frac) if args.chill_max_frac is not None else float(os.environ.get("CNC_CHILL_MAX_FRAC", 0.5))
                chill_max_env = os.environ.get("CNC_CHILL_MAX_SIZE")
                chill_max = int(chill_max_env) if chill_max_env else max(chill_min, int(round(frac * N)))
            adjust_step = float(args.adjust_step) if args.adjust_step is not None else float(os.environ.get("CNC_CHILL_ADJUST_STEP", 0.02))
            adjust_max_iter = int(args.adjust_max_iter) if args.adjust_max_iter is not None else int(os.environ.get("CNC_CHILL_ADJUST_MAX_ITER", 50))

            cruel_max = int(args.cruel_max) if args.cruel_max is not None else None

            varcut = compute_varcut_for_trainA(
                str(train_a),
                int(q),
                smooth_w=smooth_w,
                plateau_p=plateau_p,
                alpha=alpha,
                beta=beta,
                chill_min=chill_min,
                chill_max=int(chill_max),
                cruel_max=cruel_max,
                adjust_step=adjust_step,
                adjust_max_iter=adjust_max_iter,
            )

            out_path.write_text(json.dumps(varcut, indent=2))
            n_done += 1
            print(f"[varcut] wrote: h={h} group={g} -> {out_path} (sizes={varcut.get('sizes')})")
        except Exception as exc:
            n_err += 1
            print(f"[varcut] ERROR on item={it}: {exc}")

    print("")
    print(f"Done. wrote={n_done} skipped={n_skip} errors={n_err}")
    if n_err:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

