#!/usr/bin/env python3
"""
Step D invariants checker (fast, thesis-critical).

Verifies:
  - All exported TrainChill instances share identical feature_version and dataset.features
  - varcut.index_space == "train_A_profile"
  - npz["j"] == Ichill (order exact) and X.shape[0] == len(Ichill)
  - instance_group_id == md5(train_A.npy) for each exported instance

Usage:
  python3 check_stepD_invariants.py --exp_dir runs/<exp_id>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        # allow terminal meta/checksum records
        if isinstance(obj, dict) and obj.get("_meta"):
            continue
        out.append(obj)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Check Step-D invariants for exported TrainChill instances.")
    ap.add_argument("--exp_dir", required=True, help="Path to runs/<exp_id> (must contain TRAINCHILL_INDEX.jsonl)")
    ap.add_argument("--max_report", type=int, default=30, help="Max violations to print")
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir).expanduser().resolve()
    idx_path = exp_dir / "TRAINCHILL_INDEX.jsonl"
    if not idx_path.exists():
        raise SystemExit(f"Missing TRAINCHILL_INDEX.jsonl at {idx_path} (run Step D exporter first)")

    entries = _read_jsonl(idx_path)
    if not entries:
        raise SystemExit(f"No entries in {idx_path}")

    errs: List[str] = []

    expected_feat_ver = None
    expected_feats = None

    expected_export_mode = {"mode": "oracle_residual", "why": "upper_bound", "uses_true_cruel": True}

    def _is_within(root: Path, p: Path) -> bool:
        try:
            p = p.resolve()
            root = root.resolve()
            return p == root or root in p.parents
        except Exception:
            return False

    for e in entries:
        try:
            n = int(e["n"])
            h = int(e["h"])
            g = int(e["group"])
            seed = int(e["seed"])
            p = e["paths"]
            meta_path = Path(str(p["trainchill_json"])).expanduser().resolve()
            npz_path = Path(str(p["trainchill_npz"])).expanduser().resolve()
            group_dir = Path(str(p["group_dir"])).expanduser().resolve()
            train_a_path = Path(str(p["train_A"])).expanduser().resolve()
        except Exception as exc:
            errs.append(f"Bad entry row (missing keys): {e} ({exc})")
            continue

        if not meta_path.exists():
            errs.append(f"(n={n},h={h},g={g},seed={seed}) missing meta json at {meta_path}")
            continue
        if not npz_path.exists():
            errs.append(f"(n={n},h={h},g={g},seed={seed}) missing npz at {npz_path}")
            continue

        meta = _load_json(meta_path)
        feat_ver = meta.get("feature_version") or meta.get("dataset", {}).get("feature_version")
        feats = meta.get("dataset", {}).get("features")
        if feat_ver is None:
            errs.append(f"(n={n},h={h},g={g},seed={seed}) missing feature_version in meta {meta_path}")
        if feats is None:
            errs.append(f"(n={n},h={h},g={g},seed={seed}) missing dataset.features in meta {meta_path}")

        if expected_feat_ver is None and feat_ver is not None:
            expected_feat_ver = feat_ver
        if expected_feats is None and feats is not None:
            expected_feats = list(feats)

        if expected_feat_ver is not None and feat_ver is not None and feat_ver != expected_feat_ver:
            errs.append(
                f"(n={n},h={h},g={g},seed={seed}) feature_version mismatch: expected {expected_feat_ver} got {feat_ver} ({meta_path})"
            )
        if expected_feats is not None and feats is not None and list(feats) != expected_feats:
            errs.append(
                f"(n={n},h={h},g={g},seed={seed}) dataset.features mismatch ({meta_path})"
            )

        # varcut invariants
        vc = meta.get("varcut", {}) or {}
        if vc.get("index_space") != "train_A_profile":
            errs.append(
                f"(n={n},h={h},g={g},seed={seed}) varcut.index_space={vc.get('index_space')} (expected train_A_profile) ({meta_path})"
            )
        Ichill = vc.get("Ichill") or []
        if not isinstance(Ichill, list) or not Ichill:
            errs.append(f"(n={n},h={h},g={g},seed={seed}) missing/empty varcut.Ichill ({meta_path})")
            continue

        data = np.load(npz_path)
        X = data["X"]
        j = data["j"]
        if int(X.shape[0]) != int(len(Ichill)):
            errs.append(
                f"(n={n},h={h},g={g},seed={seed}) X rows {X.shape[0]} != len(Ichill) {len(Ichill)}"
            )
        j_list = [int(x) for x in np.asarray(j).reshape(-1).tolist()]
        if j_list != [int(x) for x in Ichill]:
            errs.append(f"(n={n},h={h},g={g},seed={seed}) npz j != Ichill (ordering drift)")

        # group id invariants
        gid = str(meta.get("instance_group_id"))
        gid_src = str(meta.get("instance_group_id_source", ""))
        if gid_src != "md5(train_A.npy)":
            errs.append(f"(n={n},h={h},g={g},seed={seed}) instance_group_id_source={gid_src} (expected md5(train_A.npy))")
        if not train_a_path.exists():
            # fallback to group_dir/train_A.npy
            train_a_path = group_dir / "train_A.npy"
        if train_a_path.exists():
            want = _md5_file(train_a_path)
            if gid != want:
                errs.append(
                    f"(n={n},h={h},g={g},seed={seed}) instance_group_id mismatch: meta={gid} md5(train_A)={want}"
                )
        else:
            errs.append(f"(n={n},h={h},g={g},seed={seed}) missing train_A.npy at {train_a_path}")

        # Export mode / provenance sanity
        em = meta.get("export_mode")
        if em != expected_export_mode:
            errs.append(f"(n={n},h={h},g={g},seed={seed}) export_mode={em} (expected {expected_export_mode})")

        # Ensure exported sources point inside exp_dir (NOT store/ or caches)
        pmeta = meta.get("paths", {}) or {}
        for k in ("group_dir", "train_A", "train_b", "secret", "npz", "json"):
            v = pmeta.get(k)
            if not v:
                errs.append(f"(n={n},h={h},g={g},seed={seed}) meta.paths missing '{k}'")
                continue
            pv = Path(str(v)).expanduser()
            if not pv.is_absolute():
                pv = (meta_path.parent / pv).resolve()
            if not _is_within(exp_dir, pv):
                errs.append(f"(n={n},h={h},g={g},seed={seed}) meta.paths.{k} not under exp_dir: {pv}")

    if errs:
        print("FAILED Step-D invariants:")
        for s in errs[: int(args.max_report)]:
            print("-", s)
        if len(errs) > int(args.max_report):
            print(f"... {len(errs) - int(args.max_report)} more")
        raise SystemExit(1)

    print(f"OK: Step-D invariants passed for {len(entries)} exported instances.")


if __name__ == "__main__":
    main()

