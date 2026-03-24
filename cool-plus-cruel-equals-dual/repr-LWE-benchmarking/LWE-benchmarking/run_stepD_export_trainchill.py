#!/usr/bin/env python3
"""
Step D: Export TrainChill instances from *materialized* Step-C runs (no BKZ).

Input:
  runs/<exp_id>/INDEX.json  (produced by run_groups_experiment.py Step C)

For each (n,h,group) item in INDEX.json:
  - Load train_A.npy + varcut.json + secrets/train_b for all secret seeds
  - Compute oracle residual r = center(b - A[:,Icruel] @ s[Icruel], q)
  - Build TrainChill X via src.ccc.chill_features.build_trainchill_X_v1
  - Write outputs into:
      <group_dir>/trainchill/trainchill_oracle_h{h}_seed{seed}.npz (+ .json meta)

Also writes a global index:
  runs/<exp_id>/TRAINCHILL_INDEX.jsonl
Each line contains (at least):
  (n,h,group,seed,paths,instance_group_id,feature_version,f4_mode)

This is thesis-facing plumbing: deterministic filenames, stable grouping,
and consistent feature stamping.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Ensure we can import `src.*` regardless of cwd.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from src.ccc.chill_features import FEATURE_VERSION_V1, build_trainchill_X_v1, feature_names_v1  # noqa: E402


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _center_mod_q(x: np.ndarray, q: int) -> np.ndarray:
    """Map Z_q representative to (-q/2, q/2] as int64."""
    q = int(q)
    return (np.asarray(x, dtype=np.int64) + q // 2) % q - q // 2


def _compute_residual_oracle(
    *,
    train_a_path: Path,
    train_b_path: Path,
    secret: np.ndarray,
    Icruel: List[int],
    q: int,
    chunk_rows: int,
) -> np.ndarray:
    A = np.load(train_a_path, mmap_mode="r")
    b = np.asarray(np.load(train_b_path), dtype=np.int64).reshape(-1)
    s = np.asarray(secret, dtype=np.int64).reshape(-1)
    if A.shape[0] != b.shape[0]:
        raise ValueError(f"train_A rows {A.shape[0]} != train_b rows {b.shape[0]}")
    if s.shape[0] != A.shape[1]:
        raise ValueError(f"secret length {s.shape[0]} != N {A.shape[1]}")
    if not Icruel:
        return _center_mod_q(b, q).astype(np.int64, copy=False)

    Icr = np.asarray(Icruel, dtype=int)
    s_cr = s[Icr]
    r = np.empty(A.shape[0], dtype=np.int64)
    for start in range(0, A.shape[0], int(chunk_rows)):
        stop = min(start + int(chunk_rows), A.shape[0])
        Ach = np.asarray(A[start:stop, Icr], dtype=np.int64)
        dot = Ach @ s_cr
        r[start:stop] = _center_mod_q(b[start:stop] - dot, q)
    return r


def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.write_text(json.dumps(obj, indent=2))


def _git_version(repo_root: Path) -> Dict[str, Any]:
    """
    Best-effort git provenance (commit + dirty).
    """
    out: Dict[str, Any] = {"commit": None, "dirty": None}
    try:
        import subprocess

        commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_root)).decode("utf-8").strip()
        )
        out["commit"] = commit
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=str(repo_root)).decode("utf-8").strip())
        out["dirty"] = dirty
    except Exception:
        pass
    return out


def _sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Step D: export TrainChill from Step-C materialized runs.")
    ap.add_argument("--exp_dir", required=True, help="Path to runs/<exp_id> (must contain INDEX.json)")
    ap.add_argument("--out_subdir", default="trainchill", help="Subfolder under each group_dir to write outputs")
    ap.add_argument(
        "--index_name",
        default="TRAINCHILL_INDEX.jsonl",
        help="Filename under exp_dir for the global TrainChill index (default: TRAINCHILL_INDEX.jsonl).",
    )
    ap.add_argument("--overwrite", type=int, default=0, help="If 1, overwrite existing trainchill outputs")
    ap.add_argument("--chunk_rows", type=int, default=50000, help="Chunk rows for residual/features computations")
    ap.add_argument("--feat_window", type=int, default=2, help="Local window for mu_win/var_win features")
    ap.add_argument(
        "--feature_version",
        default=FEATURE_VERSION_V1,
        help="Feature schema version to stamp (default: trainchill_f_v1)",
    )
    ap.add_argument(
        "--f4_mode",
        default="none",
        choices=["none", "std_delta"],
        help="Optional F4 family (default: none).",
    )
    ap.add_argument("--max_items", type=int, default=0, help="If >0, only process first K INDEX items (debug)")
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir).expanduser().resolve()
    idx_path = exp_dir / "INDEX.json"
    if not idx_path.exists():
        raise SystemExit(f"Missing INDEX.json at {idx_path}")
    index = _load_json(idx_path)

    fixed = index.get("fixed_params") or {}
    q = int(fixed.get("q"))
    secret_type = str(fixed.get("secret_type"))
    if secret_type != "binary":
        raise SystemExit(f"Step D exporter currently expects binary secrets, got secret_type={secret_type!r}")

    secret_seeds = int(index.get("secret_seeds") or 0)
    if secret_seeds <= 0:
        raise SystemExit(f"INDEX.json has invalid secret_seeds={secret_seeds}")

    items = index.get("items", [])
    if not isinstance(items, list) or not items:
        raise SystemExit("INDEX.json has no items[]")
    if int(args.max_items) > 0:
        items = items[: int(args.max_items)]

    out_index_path = exp_dir / str(args.index_name)
    # Rewrite from scratch (thesis-friendly determinism).
    if out_index_path.exists():
        out_index_path.unlink()
    # Always (re)create the file, even if we end up skipping all instances.
    out_index_path.write_text("")

    feature_version = str(args.feature_version).strip()
    f4_mode = str(args.f4_mode).strip().lower()
    dataset_features = feature_names_v1(f4_mode=f4_mode)

    n_exported = 0
    n_skipped = 0
    n_index = 0
    started = time.time()

    # Provenance
    code_version = index.get("code_version") or _git_version(SCRIPT_DIR.parents[2])
    export_mode_obj = {
        # IMPORTANT: oracle residual is an upper bound (uses true cruel bits)
        "mode": "oracle_residual",
        "why": "upper_bound",
        "uses_true_cruel": True,
    }

    with open(out_index_path, "a") as f_index:
        for it in items:
            try:
                n = int(it["n"])
                h = int(it["h"])
                g = int(it["group"])
                group_dir = Path(str(it["group_dir"])).resolve()
            except Exception as exc:
                raise SystemExit(f"Bad INDEX item: {it} ({exc})")

            train_a_path = group_dir / "train_A.npy"
            varcut_path = group_dir / "varcut.json"
            if not train_a_path.exists():
                raise SystemExit(f"Missing train_A.npy at {train_a_path}")
            if not varcut_path.exists():
                raise SystemExit(f"Missing varcut.json at {varcut_path}")

            varcut = _load_json(varcut_path)
            if varcut.get("index_space") != "train_A_profile":
                raise SystemExit(f"(n={n},h={h},g={g}) varcut index_space={varcut.get('index_space')} (expected train_A_profile)")
            Icruel = list(varcut.get("Icruel") or [])
            Ichill = list(varcut.get("Ichill") or [])
            if not Ichill:
                raise SystemExit(f"(n={n},h={h},g={g}) Ichill is empty; cannot export TrainChill")

            v_raw = np.asarray(varcut.get("v_raw"), dtype=float) if varcut.get("v_raw") is not None else None
            v_smooth = np.asarray(varcut.get("v_smooth"), dtype=float) if varcut.get("v_smooth") is not None else None

            instance_group_id = _md5_file(train_a_path)
            group_id_source = "md5(train_A.npy)"

            # Materialized secret dir
            secret_dir = group_dir / f"{secret_type}_secrets_h{h}_{h}"
            if not secret_dir.exists():
                # fallback to INDEX secret_dir if present
                secret_dir = Path(str(it.get("secret_dir", secret_dir))).resolve()
            if not secret_dir.exists():
                raise SystemExit(f"(n={n},h={h},g={g}) missing secret_dir at {secret_dir}")

            out_dir = group_dir / str(args.out_subdir)
            out_dir.mkdir(parents=True, exist_ok=True)

            # Export all seeds
            for seed_i in range(secret_seeds):
                secret_path = secret_dir / f"secret_{h}_{seed_i}.npy"
                train_b_path = secret_dir / f"train_b_{h}_{seed_i}.npy"
                if not secret_path.exists() or not train_b_path.exists():
                    raise SystemExit(
                        f"(n={n},h={h},g={g}) missing secret/train_b for seed={seed_i}: "
                        f"{secret_path.exists()=}, {train_b_path.exists()=}"
                    )

                instance_id = f"n{n}q{q}_h{h}_group{g}_seed{seed_i}_oracle"
                out_npz = out_dir / f"trainchill_{instance_id}.npz"
                out_json = out_dir / f"trainchill_{instance_id}.json"

                # If already exported, keep outputs but still (re)write TRAINCHILL_INDEX.jsonl.
                if (not int(args.overwrite)) and out_npz.exists() and out_json.exists():
                    meta_existing = _load_json(out_json)
                    # Hard-stamp oracle residual mode for thesis clarity (safe: metadata only).
                    if meta_existing.get("export_mode") != export_mode_obj:
                        meta_existing["export_mode"] = dict(export_mode_obj)
                        _write_json(out_json, meta_existing)
                    feat_ver_existing = meta_existing.get("feature_version") or meta_existing.get("dataset", {}).get("feature_version") or feature_version
                    f4_existing = meta_existing.get("f4_mode") or meta_existing.get("dataset", {}).get("f4_mode") or f4_mode
                    gid_existing = str(meta_existing.get("instance_group_id") or instance_group_id)
                    gid_src_existing = str(meta_existing.get("instance_group_id_source") or group_id_source)
                    entry_existing = {
                        "exp_dir": str(exp_dir),
                        "n": int(n),
                        "h": int(h),
                        "group": int(g),
                        "seed": int(seed_i),
                        "instance_id": instance_id,
                        "instance_group_id": gid_existing,
                        "instance_group_id_source": gid_src_existing,
                        "feature_version": feat_ver_existing,
                        "f4_mode": f4_existing,
                        "export_mode": dict(meta_existing.get("export_mode") or export_mode_obj),
                        "code_version": code_version,
                        "paths": {
                            "group_dir": str(group_dir),
                            "trainchill_npz": str(out_npz),
                            "trainchill_json": str(out_json),
                            "train_A": str(train_a_path),
                            "varcut": str(varcut_path),
                            "secret_dir": str(secret_dir),
                            "secret": str(secret_path),
                            "train_b": str(train_b_path),
                        },
                    }
                    f_index.write(json.dumps(entry_existing) + "\n")
                    n_index += 1
                    n_skipped += 1
                    continue

                s = np.asarray(np.load(secret_path), dtype=np.int64).reshape(-1)
                if s.shape[0] != int(n):
                    raise SystemExit(f"(n={n},h={h},g={g},seed={seed_i}) secret length {s.shape[0]} != n={n}")

                # residual (oracle cruel guess)
                r = _compute_residual_oracle(
                    train_a_path=train_a_path,
                    train_b_path=train_b_path,
                    secret=s,
                    Icruel=Icruel,
                    q=q,
                    chunk_rows=int(args.chunk_rows),
                )

                A_mm = np.load(train_a_path, mmap_mode="r")
                X, j_order = build_trainchill_X_v1(
                    A_mm,
                    None,
                    q,
                    Ichill,
                    r,
                    v_raw=v_raw,
                    v_smooth=v_smooth,
                    feat_window=int(args.feat_window),
                    f4_mode=f4_mode,
                    chunk_rows=int(args.chunk_rows),
                )
                if j_order.shape[0] != len(Ichill):
                    raise SystemExit(f"(n={n},h={h},g={g},seed={seed_i}) j_order length mismatch")

                # Labels: binary bits on chill indices in j_order
                y = s[j_order.astype(int)].astype(np.int8, copy=False)

                # Sample weights (class imbalance); stored per-row for simplicity
                pos = float(np.mean(y == 1)) if len(y) else 0.0
                w_pos = 1.0 / (pos + 1e-9) if pos > 0 else 1.0
                w_neg = 1.0 / (1.0 - pos + 1e-9) if pos < 1 else 1.0
                w = np.where(y == 1, w_pos, w_neg).astype(np.float32)

                # Save npz
                np.savez_compressed(out_npz, X=X.astype(np.float32, copy=False), y=y, j=j_order.astype(np.int32, copy=False), w=w)

                # Cruel weights (for recall@b_chill budgets)
                Icr_arr = np.asarray(Icruel, dtype=int)
                h_total = int(np.count_nonzero(s))
                h_cruel_true = int(np.count_nonzero(s[Icr_arr])) if Icr_arr.size else 0
                # oracle cruel guess => true
                h_cruel_guess = h_cruel_true
                h_rem_guess = max(0, int(h) - h_cruel_guess)

                meta: Dict[str, Any] = {
                    "instance_id": instance_id,
                    "instance_group_id": instance_group_id,
                    "instance_group_id_source": group_id_source,
                    "export_mode": dict(export_mode_obj),
                    "feature_version": feature_version,
                    "f4_mode": f4_mode,
                    "label_semantics": "bit",
                    "paths": {
                        "group_dir": str(group_dir),
                        "train_A": str(train_a_path),
                        "train_b": str(train_b_path),
                        "secret": str(secret_path),
                        "npz": str(out_npz),
                        "json": str(out_json),
                    },
                    "params": {"n": int(n), "q": int(q), "h": int(h), "seed": int(seed_i), "secret_type": secret_type},
                    "varcut": {
                        "index_space": varcut.get("index_space"),
                        "Icruel": varcut.get("Icruel"),
                        "Ichill": varcut.get("Ichill"),
                        "Icool": varcut.get("Icool"),
                    },
                    "dataset": {
                        "feature_version": feature_version,
                        "features": list(dataset_features),
                        "n_rows": int(len(y)),
                        "pos_rate": pos,
                        "w_pos": float(w_pos),
                        "w_neg": float(w_neg),
                        "h_total_true": h_total,
                        "h_cruel_true": h_cruel_true,
                        "h_cruel_guess": h_cruel_guess,
                        "h_rem_guess": h_rem_guess,
                        "f4_mode": f4_mode,
                    },
                }
                _write_json(out_json, meta)

                # Append to global index
                entry = {
                    "exp_dir": str(exp_dir),
                    "n": int(n),
                    "h": int(h),
                    "group": int(g),
                    "seed": int(seed_i),
                    "instance_id": instance_id,
                    "instance_group_id": instance_group_id,
                    "instance_group_id_source": group_id_source,
                    "feature_version": feature_version,
                    "f4_mode": f4_mode,
                    "export_mode": dict(export_mode_obj),
                    "code_version": code_version,
                    "paths": {
                        "group_dir": str(group_dir),
                        "trainchill_npz": str(out_npz),
                        "trainchill_json": str(out_json),
                        "train_A": str(train_a_path),
                        "varcut": str(varcut_path),
                        "secret_dir": str(secret_dir),
                        "secret": str(secret_path),
                        "train_b": str(train_b_path),
                    },
                }
                f_index.write(json.dumps(entry) + "\n")
                n_index += 1
                n_exported += 1

    # Append a terminal meta/checksum record (hash of entries-only content).
    # Note: this hash does NOT include the meta line itself.
    raw_entries = out_index_path.read_bytes()
    sha_entries = _sha256_bytes(raw_entries)
    meta_line = {
        "_meta": True,
        "type": "TRAINCHILL_INDEX_META",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "exp_dir": str(exp_dir),
        "n_entries": int(n_index),
        "sha256_entries": sha_entries,
        "feature_version": feature_version,
        "f4_mode": f4_mode,
        "dataset_features": list(dataset_features),
        "export_mode": dict(export_mode_obj),
        "code_version": code_version,
    }
    with open(out_index_path, "a") as f_index:
        f_index.write(json.dumps(meta_line) + "\n")

    dt = time.time() - started
    print(f"Wrote: {out_index_path}")
    print(f"Index entries: {n_index} | recomputed: {n_exported} | skipped existing: {n_skipped} | time: {dt:.1f}s")


if __name__ == "__main__":
    main()

