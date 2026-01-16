#!/usr/bin/env python3
"""
Task-2 orchestrator: many-A groups (leakage-safe generalization) + thesis-friendly outputs.

This script is intentionally "override-safe + cache-aware":
  - It will create a run directory layout under runs/<exp_id>/...
  - It will (later) materialize group datasets by varying CNC_PREPROC_SEED per group.

Step 1 implementation (this file):
  - Define the experiment grid (Sweep A / Sweep B / custom)
  - Parse group split spec (train/val/test group indices)
  - Create the directory layout and write a planned INDEX.json (dry-run friendly)

Subsequent steps (C–F, manifests, CCC/LR) will be added incrementally.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


# ---- Fixed global parameters for Task 2 (do not vary here) ----
Q_FIXED = 1024
SIGMA_FIXED = 3.2
M_PARAM_FIXED = 67
SECRET_TYPE_FIXED = "binary"


def _parse_int_list(s: str) -> List[int]:
    parts = [p.strip() for p in str(s).split(",")]
    out: List[int] = []
    for p in parts:
        if not p:
            continue
        out.append(int(p))
    return out


def _parse_range_token(tok: str) -> List[int]:
    tok = tok.strip()
    if "-" not in tok:
        return [int(tok)]
    a, b = tok.split("-", 1)
    lo, hi = int(a), int(b)
    if hi < lo:
        raise ValueError(f"Bad range '{tok}': hi < lo")
    return list(range(lo, hi + 1))


def parse_split_spec(spec: str, *, G: int) -> Dict[str, List[int]]:
    """
    Parse: "train:0-14,val:15-16,test:17-19" into dict of lists of group indices.
    """
    if not spec:
        raise ValueError("Empty --split spec")
    out: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    for part in parts:
        if ":" not in part:
            raise ValueError(f"Bad split token '{part}' (expected name:range)")
        name, rng = part.split(":", 1)
        name = name.strip().lower()
        if name not in out:
            raise ValueError(f"Unknown split name '{name}' (expected train/val/test)")
        tokens = [t.strip() for t in rng.split("+") if t.strip()]
        idxs: List[int] = []
        for t in tokens:
            idxs.extend(_parse_range_token(t))
        out[name].extend(idxs)

    # normalize: unique + sorted
    for k in list(out.keys()):
        out[k] = sorted(set(int(x) for x in out[k]))

    # validate range and disjointness
    all_idxs: List[Tuple[str, int]] = []
    for name, idxs in out.items():
        for i in idxs:
            if i < 0 or i >= int(G):
                raise ValueError(f"Split index out of range: {name}:{i} (G={G})")
            all_idxs.append((name, i))
    seen = {}
    for name, i in all_idxs:
        if i in seen:
            raise ValueError(f"Group index {i} appears in both '{seen[i]}' and '{name}' splits")
        seen[i] = name
    return out


@dataclass(frozen=True)
class GridItem:
    n: int
    h: int


def build_grid(grid: str, *, n_list: Sequence[int], h_list: Sequence[int]) -> List[GridItem]:
    grid = str(grid).strip().lower()
    if grid == "sweepa":
        n = 128
        hs = [15, 18, 22, 25]
        return [GridItem(n=n, h=h) for h in hs]
    if grid == "sweepb":
        pairs = [(128, 15), (160, 18), (192, 22)]
        return [GridItem(n=n, h=h) for (n, h) in pairs]
    if grid == "custom":
        if not n_list or not h_list:
            raise ValueError("--grid custom requires non-empty --n_list and --h_list")
        out: List[GridItem] = []
        for n in n_list:
            for h in h_list:
                out.append(GridItem(n=int(n), h=int(h)))
        return out
    raise ValueError(f"Unknown --grid '{grid}' (expected sweepA|sweepB|custom)")


def _git_version(repo_root: Path) -> Dict[str, Any]:
    """
    Best-effort git provenance. Returns {commit, dirty}.
    """
    out: Dict[str, Any] = {"commit": None, "dirty": None}
    try:
        commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_root)).decode("utf-8").strip()
        )
        out["commit"] = commit
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=str(repo_root)).decode("utf-8").strip())
        out["dirty"] = dirty
    except Exception:
        pass
    return out


def _file_md5(path: Path) -> str:
    import hashlib

    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_reproduce_module(reproduce_path: Path):
    spec = importlib.util.spec_from_file_location("cnc_reproduce", str(reproduce_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import reproduce module at {reproduce_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    return mod


def _has_fpylll() -> bool:
    try:
        import fpylll  # noqa: F401

        return True
    except Exception:
        return False


def _read_atk_params(params_path: Path) -> Dict[str, Any]:
    obj = json.loads(params_path.read_text())
    if not isinstance(obj, list) or not obj:
        raise ValueError(f"Expected list in params file, got {type(obj)} at {params_path}")
    if not isinstance(obj[0], dict):
        raise ValueError(f"Expected dict in params file[0], got {type(obj[0])} at {params_path}")
    return obj[0]


def _input_s_guard(
    *,
    atk: Dict[str, Any],
    script_dir: Path,
    rel_path_to_inputs: Path,
    strict: bool,
) -> None:
    """
    INPUT_S guard (cheap + helpful).

    generate_A_b.py treats --secret_path as an *input*: if that path exists, it will
    load the secret from disk. That can silently fix secrets across groups/h and
    make results thesis-invalid (leakage / hidden coupling).

    Default: warn loudly and continue.
    Strict: abort iff a configured secret path exists on disk.
    """
    warnings: List[str] = []
    danger = False

    # Params-file INPUT_S (most common)
    params_input_s = str(atk.get("INPUT_S") or "").strip()
    if params_input_s:
        p = (script_dir / rel_path_to_inputs / params_input_s).resolve()
        exists = p.is_file()
        warnings.append(f"params_file INPUT_S='{params_input_s}' (resolved='{p}', exists={exists})")
        danger = danger or exists

    # Env var(s) that might also be used in custom scripts / wrappers
    for env_name in ["CNC_INPUT_S", "CNC_SECRET_PATH", "CNC_SECRET_FILE", "INPUT_S"]:
        v = str(os.environ.get(env_name) or "").strip()
        if not v:
            continue
        pv = Path(v).expanduser()
        pv = (script_dir / pv).resolve() if not pv.is_absolute() else pv.resolve()
        exists = pv.is_file()
        warnings.append(f"${env_name}='{v}' (resolved='{pv}', exists={exists})")
        danger = danger or exists

    if not warnings:
        return

    print("WARNING: Potential secret coupling risk (INPUT_S guard):")
    for w in warnings:
        print(f"  - {w}")
    print(
        "  Why risky: if a secret file exists at that path, generate_A_b.py will LOAD it,\n"
        "  potentially fixing secrets across runs (leakage / thesis-invalid).\n"
        "  Safe pattern: keep INPUT_S as a non-existent sentinel path (do NOT create that file)."
    )

    if strict and danger:
        raise SystemExit(
            "Refusing to continue: --strict 1 / $CNC_STRICT_INPUT_S=1 is set and a configured secret path EXISTS.\n"
            "This would fix secrets across runs and can invalidate results.\n"
            "Fix: delete/unset the secret file, or point INPUT_S to a non-existent '__GENERATE_SECRET...' sentinel."
        )


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _materialized_ok(group_dir: Path, *, secret_dir_name: str) -> bool:
    want = [
        group_dir / "train_A.npy",
        group_dir / "orig_A.npy",
        group_dir / "varcut.json",
        group_dir / secret_dir_name / "params.json",
    ]
    return all(p.exists() for p in want)


def _dir_has_any(root: Path, filename: str) -> bool:
    try:
        if not root.is_dir():
            return False
        for _p in root.rglob(filename):
            return True
        return False
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Task-2 orchestrator: many-A groups + thesis-friendly outputs.")
    ap.add_argument("--grid", choices=["sweepA", "sweepB", "custom"], default="sweepA")
    ap.add_argument("--n_list", default="", help="Comma list of n values (for --grid custom)")
    ap.add_argument("--h_list", default="", help="Comma list of h values (for --grid custom)")
    ap.add_argument("--groups", type=int, default=5, help="Number of A-groups (distinct train_A via CNC_PREPROC_SEED=0..G-1)")
    ap.add_argument("--secret_seeds", type=int, default=10, help="Number of secret seeds per group (CNC_NUM_SECRET_SEEDS)")
    ap.add_argument("--split", default="train:0-2,val:3-3,test:4-4", help="Group index split spec (train/val/test)")
    ap.add_argument("--overwrite", choices=["none", "missing", "all"], default="missing")
    ap.add_argument("--cache_required", type=int, default=0, help="If 1, require caches to exist (fail fast)")
    ap.add_argument(
        "--strict",
        type=int,
        default=0,
        help="If 1 (or CNC_STRICT_INPUT_S=1), abort when a configured INPUT_S/secret path exists (leakage guardrail).",
    )
    ap.add_argument("--params_file", default=None, help="CNC_PARAMS_FILE (json under ../../src/cnc/). Defaults to $CNC_PARAMS_FILE or atk_params.json.")
    ap.add_argument("--max_samples", type=int, default=50_000, help="Pilot CNC_MAX_SAMPLES (frozen; stamped in index/manifest).")
    ap.add_argument("--ab_seed_base", type=int, default=12345, help="Base CNC_AB_SEED. Actual seed is base+group_idx (stable).")
    ap.add_argument("--runs_dir", default="runs", help="Root runs directory")
    ap.add_argument("--exp_id", default=None, help="Experiment id (subdir under runs_dir). Default UTC timestamp.")
    ap.add_argument("--dry_run", type=int, default=1, help="If 1, only plan and write INDEX.json + dirs (no generation/training).")
    ap.add_argument("--max_groups_runtime_min", type=float, default=None, help="Optional: warn if estimated runtime seems too large")
    args = ap.parse_args()

    # Repo layout:
    # - this file lives at .../repr-LWE-benchmarking/LWE-benchmarking/run_groups_experiment.py
    # - reproduce.py lives at .../repr-LWE-benchmarking/reproduce.py
    script_dir = Path(__file__).resolve().parent
    reproduce_path = script_dir.parent / "reproduce.py"
    repo_root = script_dir.parents[2]  # .../cool-chill-cruel-dev

    exp_id = args.exp_id or time.strftime("%Y-%m-%d_%H-%M-%S", time.gmtime())
    runs_root = Path(args.runs_dir).expanduser().resolve() / exp_id
    runs_root.mkdir(parents=True, exist_ok=True)

    G = int(args.groups)
    if G <= 0:
        raise SystemExit("--groups must be >= 1")

    n_list = _parse_int_list(args.n_list) if args.n_list.strip() else []
    h_list = _parse_int_list(args.h_list) if args.h_list.strip() else []
    grid_items = build_grid(args.grid, n_list=n_list, h_list=h_list)

    split = parse_split_spec(str(args.split), G=G)

    # Resolve params file path and read attack params (single-entry pilot).
    rel_path_to_inputs = Path("../../src/cnc")
    params_file = args.params_file or os.environ.get("CNC_PARAMS_FILE") or "atk_params.json"
    params_path = (script_dir / rel_path_to_inputs / params_file).resolve()
    if not params_path.exists():
        raise SystemExit(f"Params file not found: {params_path} (set --params_file or $CNC_PARAMS_FILE)")
    atk = _read_atk_params(params_path)

    # INPUT_S guard (warn by default; strict abort if a configured secret file exists).
    strict_input_s = bool(int(args.strict)) or bool(int(os.environ.get("CNC_STRICT_INPUT_S", "0")))
    _input_s_guard(atk=atk, script_dir=script_dir, rel_path_to_inputs=rel_path_to_inputs, strict=strict_input_s)

    # Enforce fixed params
    if int(atk.get("Q")) != int(Q_FIXED) or float(atk.get("SIGMA")) != float(SIGMA_FIXED) or int(atk.get("M")) != int(M_PARAM_FIXED):
        raise SystemExit(
            "Task-2 fixed params mismatch.\n"
            f"Expected: Q={Q_FIXED}, SIGMA={SIGMA_FIXED}, M={M_PARAM_FIXED}\n"
            f"Got:      Q={atk.get('Q')}, SIGMA={atk.get('SIGMA')}, M={atk.get('M')}\n"
            f"At: {params_path}"
        )
    if str(atk.get("SECR_DISTR", "")).strip().lower() != SECRET_TYPE_FIXED:
        raise SystemExit(
            f"Task-2 fixed secret_type mismatch: expected {SECRET_TYPE_FIXED}, got {atk.get('SECR_DISTR')} at {params_path}"
        )

    # Enforce grid n matches params (for pilot Sweep A).
    ns_in_grid = sorted({gi.n for gi in grid_items})
    if len(ns_in_grid) != 1:
        raise SystemExit("For now, run_groups_experiment.py supports one n per run (pilot). Use --grid custom with one n.")
    if int(atk.get("N")) != int(ns_in_grid[0]):
        raise SystemExit(f"Params N={atk.get('N')} does not match grid n={ns_in_grid[0]} (use matching params_file)")

    # origA rows (stamp) = actual file rows (expected ~2*n)
    input_a_rel = str(atk.get("INPUT_A"))
    input_a_path = (script_dir / rel_path_to_inputs / input_a_rel).resolve()
    orig_rows = None
    orig_cols = None
    if input_a_path.exists():
        try:
            import numpy as np

            A0 = np.load(input_a_path, mmap_mode="r")
            orig_rows = int(A0.shape[0])
            orig_cols = int(A0.shape[1])
        except Exception:
            pass

    # Reproduce helpers (cache keys)
    if not reproduce_path.exists():
        raise SystemExit(f"Missing reproduce.py at {reproduce_path}")
    reproduce = _load_reproduce_module(reproduce_path)

    # Common knobs that affect train_A / caching
    reduction_knobs = {
        "LLL_PENALTY": int(atk.get("LLL_PENALTY")),
        "THRESHOLDS": str(atk.get("THRESHOLDS")),
        "FLOAT_TYPE": str(atk.get("FLOAT_TYPE")),
        "BKZ_BLOCK_SIZE": int(atk.get("BKZ_BLOCK_SIZE")),
        "BKZ_BLOCK_SIZE2": int(atk.get("BKZ_BLOCK_SIZE2")),
        "MLWE_k": int(atk.get("MLWE_k", 0)),
    }

    # Planned index file (will be appended with materialized paths later)
    index = {
        "exp_id": exp_id,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fixed_params": {
            "q": int(Q_FIXED),
            "sigma": float(SIGMA_FIXED),
            "M_param": int(M_PARAM_FIXED),
            "secret_type": SECRET_TYPE_FIXED,
            "max_samples": int(args.max_samples),
        },
        "params_file": str(params_file),
        "origA": {
            "path": str(input_a_path) if input_a_path.exists() else str(input_a_path),
            "shape": [orig_rows, orig_cols] if (orig_rows is not None and orig_cols is not None) else None,
            "orig_rows_expected": int(2 * ns_in_grid[0]),
        },
        "reduction_knobs": reduction_knobs,
        "code_version": {
            **_git_version(repo_root),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "grid": args.grid,
        "grid_items": [{"n": gi.n, "h": gi.h} for gi in grid_items],
        "groups": int(G),
        "secret_seeds": int(args.secret_seeds),
        "split": split,
        "overwrite": str(args.overwrite),
        "cache_required": bool(int(args.cache_required)),
        "layout": {
            "root": str(runs_root),
            "per_item": "runs/<exp_id>/n{n}q{q}_h{h}/group{g}/...",
        },
        "items": [],  # filled after materialization
    }

    # Create directory layout now (even in dry-run) so user can inspect.
    for gi in grid_items:
        root_nh = runs_root / f"n{gi.n}q{Q_FIXED}_h{gi.h}"
        root_nh.mkdir(parents=True, exist_ok=True)
        for g in range(G):
            (root_nh / f"group{g}").mkdir(parents=True, exist_ok=True)

    dry = bool(int(args.dry_run))
    cache_required = bool(int(args.cache_required))

    index_path = runs_root / "INDEX.json"

    def write_index() -> None:
        index_path.write_text(json.dumps(index, indent=2))

    # Always write early so partial runs are traceable.
    write_index()

    # Soft runtime guard (placeholder heuristic)
    if args.max_groups_runtime_min is not None:
        est = float(len(grid_items) * G)  # 1 minute per (h,group) is a coarse placeholder
        if est > float(args.max_groups_runtime_min):
            print(
                f"WARNING: coarse runtime estimate {est:.1f} min exceeds --max_groups_runtime_min={args.max_groups_runtime_min}."
            )

    # Materialize groups (Step C) if not dry-run.
    # We materialize per (n,h,group): copy sample_cache contents into runs/.../group{g}/.
    if not dry:
        # Ensure internal `python3` calls in reproduce use our interpreter.
        bin_dir = runs_root / "bin"
        _ensure_dir(bin_dir)
        py3 = bin_dir / "python3"
        try:
            if py3.exists() or py3.is_symlink():
                py3.unlink()
            py3.symlink_to(Path(sys.executable))
        except Exception:
            pass

        for gi in grid_items:
            for g in range(G):
                preproc_seed = int(g)
                ab_seed = int(args.ab_seed_base) + int(g)
                for_h = int(gi.h)

                # Compute cache dirs deterministically (must match reproduce semantics).
                INPUT_A = os.path.join("../../src/cnc", str(atk.get("INPUT_A")))
                INPUT_S = os.path.join("../../src/cnc", str(atk.get("INPUT_S")))
                preproc_key = reproduce.compute_preproc_cache_key(
                    INPUT_A=INPUT_A,
                    N=int(gi.n),
                    Q=int(Q_FIXED),
                    M=int(M_PARAM_FIXED),
                    preproc_seed=preproc_seed,
                    LLL_PENALTY=int(reduction_knobs["LLL_PENALTY"]),
                    THRESHOLDS=str(reduction_knobs["THRESHOLDS"]),
                    FLOAT_TYPE=str(reduction_knobs["FLOAT_TYPE"]),
                    BKZ_BLOCK_SIZE=int(reduction_knobs["BKZ_BLOCK_SIZE"]),
                    BKZ_BLOCK_SIZE2=int(reduction_knobs["BKZ_BLOCK_SIZE2"]),
                )
                sample_key = reproduce.compute_sample_cache_key(
                    preproc_cache_key=preproc_key,
                    secret_path_for_ab=INPUT_S,
                    MIN_HW=for_h,
                    MAX_HW=for_h,
                    SECR_DISTR=SECRET_TYPE_FIXED,
                    SIGMA=float(SIGMA_FIXED),
                    num_secret_seeds=int(args.secret_seeds),
                    ab_seed=ab_seed,
                    max_samples=str(int(args.max_samples)),
                )
                exp_name = f"n{gi.n}q{Q_FIXED}"
                preproc_cache_dir = (script_dir / f"./preproc_cache/{exp_name}/{preproc_key}").resolve()
                sample_cache_dir = (script_dir / f"./sample_cache/{exp_name}/{sample_key}").resolve()

                # If cache_required, fail early if missing.
                if cache_required and (not _dir_has_any(preproc_cache_dir, "params.pkl")):
                    raise SystemExit(f"--cache_required=1 but preproc_cache missing: {preproc_cache_dir}")
                if cache_required and (not (sample_cache_dir.is_dir() and (sample_cache_dir / "train_A.npy").exists())):
                    raise SystemExit(f"--cache_required=1 but sample_cache missing: {sample_cache_dir}")

                # If sample cache missing, run reproduce.py once to create it (dataset-only).
                # Also treat empty/partial cache dirs as missing (common after interrupted runs).
                if sample_cache_dir.is_dir() and (not (sample_cache_dir / "train_A.npy").exists()):
                    shutil.rmtree(sample_cache_dir)
                if not (sample_cache_dir.is_dir() and (sample_cache_dir / "train_A.npy").exists()):
                    # If preprocessing will be required (no valid preproc cache), ensure fpylll exists up front.
                    if not _dir_has_any(preproc_cache_dir, "params.pkl"):
                        if not _has_fpylll():
                            raise SystemExit(
                                "Missing dependency: fpylll (required for preprocessing / BKZ/LLL).\n"
                                "You are trying to build a new group (CNC_PREPROC_SEED not cached).\n"
                                "Fix: run this command from the conda env that has fpylll, or install it.\n"
                                "Quick check: python -c \"import fpylll\".\n"
                                "Conda (recommended): conda install -c conda-forge fpylll"
                            )
                    env = os.environ.copy()
                    env.update(
                        {
                            "CNC_PARAMS_FILE": str(params_file),
                            "CNC_MAX_RUNS": "1",
                            "CNC_SKIP_ATTACK": "1",
                            "CNC_EXPORT_TRAINCHILL": "0",
                            "CNC_SKIP_DESCRIBE": "1",
                            "CNC_KEEP_STORE": "1",
                            "CNC_PREPROC_SEED": str(preproc_seed),
                            "CNC_AB_SEED": str(ab_seed),
                            "CNC_MIN_HW": str(for_h),
                            "CNC_MAX_HW": str(for_h),
                            "CNC_NUM_SECRET_SEEDS": str(int(args.secret_seeds)),
                            "CNC_MAX_SAMPLES": str(int(args.max_samples)),
                            "CNC_FORCE_NEW_SECRET": "0",
                        }
                    )
                    # Ensure internal calls use our interpreter
                    env["PATH"] = f"{bin_dir}:{env.get('PATH','')}"
                    cmd = [sys.executable, str(reproduce_path)]
                    print(f"[materialize] n={gi.n} h={for_h} group={g} -> building cache (preproc_seed={preproc_seed}, ab_seed={ab_seed})")
                    subprocess.run(cmd, cwd=str(script_dir), env=env, check=True)
                    if not sample_cache_dir.is_dir():
                        raise SystemExit(f"Expected sample_cache to exist after reproduce, but missing: {sample_cache_dir}")

                # Copy sample cache into run group dir (override-safe)
                nh_root = runs_root / f"n{gi.n}q{Q_FIXED}_h{for_h}"
                group_dir = nh_root / f"group{g}"
                secret_dir_name = f"{SECRET_TYPE_FIXED}_secrets_h{for_h}_{for_h}"

                # IMPORTANT: even if the item is already materialized, still record it in INDEX.json.
                # Otherwise, resumed runs with --overwrite missing can produce thesis-unusable INDEX files
                # (data exists on disk but is absent from INDEX.json items[]).
                already_ok = _materialized_ok(group_dir, secret_dir_name=secret_dir_name)
                if (args.overwrite in ("none", "missing")) and already_ok:
                    train_A_md5 = None
                    try:
                        mf_path = group_dir / "manifest.json"
                        if mf_path.exists():
                            mf = json.loads(mf_path.read_text())
                            v = mf.get("instance_group_id")
                            if v:
                                train_A_md5 = str(v)
                    except Exception:
                        train_A_md5 = None
                    if not train_A_md5:
                        try:
                            train_A_md5 = _file_md5(group_dir / "train_A.npy")
                        except Exception:
                            train_A_md5 = None

                    index["items"].append(
                        {
                            "n": int(gi.n),
                            "h": int(for_h),
                            "group": int(g),
                            "group_dir": str(group_dir),
                            "secret_dir": str(group_dir / secret_dir_name),
                            "instance_group_id": train_A_md5,
                            "preproc_seed": int(preproc_seed),
                            "ab_seed": int(ab_seed),
                            "preproc_cache_dir": str(preproc_cache_dir),
                            "sample_cache_dir": str(sample_cache_dir),
                        }
                    )
                    write_index()
                    continue
                if args.overwrite == "all":
                    # remove group_dir contents but keep directory
                    for child in list(group_dir.iterdir()):
                        if child.is_dir():
                            shutil.rmtree(child)
                        else:
                            child.unlink()

                # copytree into existing group_dir
                shutil.copytree(sample_cache_dir, group_dir, dirs_exist_ok=True)

                # varcut.json is not part of sample_cache (reproduce computes it after caching),
                # so compute it here deterministically from train_A.npy.
                varcut_path = group_dir / "varcut.json"
                if (not varcut_path.exists()) or (args.overwrite == "all"):
                    try:
                        smooth_w = int(os.environ.get("CNC_VARCUT_SMOOTH_W", 5))
                        plateau_p = int(os.environ.get("CNC_VARCUT_PLATEAU_P", 10))
                        alpha = float(os.environ.get("CNC_VARCUT_ALPHA", 0.7))
                        beta = float(os.environ.get("CNC_VARCUT_BETA", 0.2))
                        chill_min = int(os.environ.get("CNC_CHILL_MIN_SIZE", 5))
                        chill_max_frac = float(os.environ.get("CNC_CHILL_MAX_FRAC", 0.5))
                        chill_max = max(chill_min, int(round(chill_max_frac * int(gi.n))))
                        adjust_step = float(os.environ.get("CNC_CHILL_ADJUST_STEP", 0.02))
                        adjust_max_iter = int(os.environ.get("CNC_CHILL_ADJUST_MAX_ITER", 50))
                        varcut_obj = reproduce.compute_varcut_for_trainA(
                            str(group_dir / "train_A.npy"),
                            int(Q_FIXED),
                            smooth_w=smooth_w,
                            plateau_p=plateau_p,
                            alpha=alpha,
                            beta=beta,
                            chill_min=chill_min,
                            chill_max=chill_max,
                            adjust_step=adjust_step,
                            adjust_max_iter=adjust_max_iter,
                        )
                        varcut_path.write_text(json.dumps(varcut_obj, indent=2))
                    except Exception as exc:
                        raise SystemExit(f"Failed to compute varcut.json at {varcut_path}: {exc}")

                # Validate expected artifacts
                if not _materialized_ok(group_dir, secret_dir_name=secret_dir_name):
                    raise SystemExit(f"Materialization incomplete at {group_dir} (expected train_A.npy, orig_A.npy, varcut.json, {secret_dir_name}/params.json)")

                # Compute instance_group_id (md5(train_A.npy))
                train_A_md5 = _file_md5(group_dir / "train_A.npy")

                # Manifest (Step G subset for now)
                manifest = {
                    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "paths": {
                        "group_dir": str(group_dir),
                        "sample_cache_dir": str(sample_cache_dir),
                        "preproc_cache_dir": str(preproc_cache_dir),
                        "secret_dir": str(group_dir / secret_dir_name),
                    },
                    "lwe": {
                        "n": int(gi.n),
                        "q": int(Q_FIXED),
                        "sigma": float(SIGMA_FIXED),
                        "M_param": int(M_PARAM_FIXED),
                        "max_samples": int(args.max_samples),
                        "secret_type": SECRET_TYPE_FIXED,
                        "h": int(for_h),
                        "error_distribution": f"rounded_gaussian(sigma={SIGMA_FIXED})",
                    },
                    "seeds": {
                        "CNC_PREPROC_SEED": int(preproc_seed),
                        "CNC_AB_SEED": int(ab_seed),
                        "CNC_NUM_SECRET_SEEDS": int(args.secret_seeds),
                    },
                    "reduction_knobs": reduction_knobs,
                    "origA": {
                        "path": str(input_a_path),
                        "shape": [orig_rows, orig_cols] if (orig_rows is not None and orig_cols is not None) else None,
                    },
                    "shapes": {},
                    "varcut": {},
                    "instance_group_id": train_A_md5,
                    "instance_group_id_source": "md5(train_A.npy)",
                    "provenance": {
                        "params_file": str(params_file),
                        "code_version": index["code_version"],
                        "python_executable": sys.executable,
                    },
                }

                try:
                    import numpy as np

                    A_red = np.load(group_dir / "train_A.npy", mmap_mode="r")
                    A_orig = np.load(group_dir / "orig_A.npy", mmap_mode="r")
                    manifest["shapes"] = {
                        "orig_A_shape": [int(A_orig.shape[0]), int(A_orig.shape[1])],
                        "train_A_shape": [int(A_red.shape[0]), int(A_red.shape[1])],
                    }
                except Exception:
                    pass

                try:
                    varcut_obj = json.loads(varcut_path.read_text())
                    # keep full varcut for now (contains v_raw/v_smooth arrays)
                    manifest["varcut"] = varcut_obj
                except Exception:
                    pass

                (group_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

                index["items"].append(
                    {
                        "n": int(gi.n),
                        "h": int(for_h),
                        "group": int(g),
                        "group_dir": str(group_dir),
                        "secret_dir": str(group_dir / secret_dir_name),
                        "instance_group_id": train_A_md5,
                        "preproc_seed": int(preproc_seed),
                        "ab_seed": int(ab_seed),
                        "preproc_cache_dir": str(preproc_cache_dir),
                        "sample_cache_dir": str(sample_cache_dir),
                    }
                )
                # Persist progress after each item so failures/timeouts are resumable.
                write_index()

    print(f"Wrote planned index: {index_path}")
    print(f"Dry-run: {dry} (no generation/training yet)" if dry else "Materialized Step C (datasets) + wrote INDEX.json")
    print(f"Grid items: {len(grid_items)} | Groups: {G} | Secret seeds: {int(args.secret_seeds)}")
    print(f"Split: train={split['train']} val={split['val']} test={split['test']}")


if __name__ == "__main__":
    main()

