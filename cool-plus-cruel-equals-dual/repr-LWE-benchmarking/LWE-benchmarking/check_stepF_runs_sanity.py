#!/usr/bin/env python3
"""
Step F sanity checker (thesis-critical guardrail).

Fails if:
  - any ccc_run.json under exp_dir/ccc_stepF points to store/ or cache dirs
  - any ccc_run.json has paths outside exp_dir
  - instance.train_A_md5 != md5(paths.train_A)
  - (cruel_topB) cruel_candidates meta train_A_md5 mismatches instance.train_A_md5
  - (lr/shuffle) model_joblib is not under exp_dir/lr_models or seems mismatched to (n,h)

Usage:
  python3 check_stepF_runs_sanity.py --exp_dir runs/<exp_id>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_within(root: Path, p: Path) -> bool:
    try:
        p = p.resolve()
        root = root.resolve()
        return p == root or root in p.parents
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Check Step-F CCC run outputs for provenance + md5 consistency.")
    ap.add_argument("--exp_dir", required=True, help="runs/<exp_id> root")
    ap.add_argument("--max_report", type=int, default=50)
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir).expanduser().resolve()
    root = exp_dir / "ccc_stepF"
    if not root.exists():
        raise SystemExit(f"Missing Step-F output root at {root} (run Step F first)")

    bad: List[str] = []
    forbidden = {"store", "sample_cache", "preproc_cache"}

    runs = sorted(root.rglob("ccc_run.json"))
    if not runs:
        raise SystemExit(f"No ccc_run.json found under {root}")

    for pjson in runs:
        out = _load_json(pjson)
        paths = out.get("paths", {}) or {}
        inst = out.get("instance", {}) or {}
        stage1 = out.get("stage1", {}) or {}
        stage2 = out.get("stage2", {}) or {}

        # Path checks: under exp_dir and no forbidden components
        for k, v in paths.items():
            if not v:
                continue
            pp = Path(str(v)).expanduser()
            if not pp.is_absolute():
                pp = (pjson.parent / pp).resolve()
            if not _is_within(exp_dir, pp):
                bad.append(f"{pjson}: paths.{k} not under exp_dir: {pp}")
            if any(part in forbidden for part in pp.parts):
                bad.append(f"{pjson}: paths.{k} contains forbidden component: {pp}")

        # md5(train_A) matches instance.train_A_md5
        train_a = Path(str(paths.get("train_A", ""))).expanduser()
        if train_a and not train_a.is_absolute():
            train_a = (pjson.parent / train_a).resolve()
        if train_a.exists():
            md5 = _md5_file(train_a)
            want = str(inst.get("train_A_md5"))
            if want and md5 != want:
                bad.append(f"{pjson}: train_A_md5 mismatch: json={want} md5(train_A)={md5}")
        else:
            bad.append(f"{pjson}: missing paths.train_A or file not found: {train_a}")

        # Candidate md5 sanity for cruel_topB
        if str(stage1.get("cruel_guess_mode")) == "cruel_topB":
            meta = stage1.get("cruel_guess_meta", {}) or {}
            cand_path = meta.get("candidates_path")
            if cand_path:
                cp = Path(str(cand_path)).expanduser()
                if not cp.is_absolute():
                    cp = (pjson.parent / cp).resolve()
                if cp.exists():
                    pack = np.load(cp, allow_pickle=False)
                    mj = pack["meta_json"].item() if ("meta_json" in pack.files) else None
                    mo = json.loads(mj) if mj else {}
                    md5m = str(mo.get("train_A_md5") or "")
                    want = str(inst.get("train_A_md5") or "")
                    if md5m and want and md5m != want:
                        bad.append(f"{pjson}: cruel_candidates train_A_md5 mismatch: meta={md5m} instance={want}")
                else:
                    bad.append(f"{pjson}: cruel_candidates_npz missing at {cp}")

        # Model path sanity when lr/shuffle policy
        pol = str(stage2.get("stage2_policy"))
        if pol in ("lr", "shuffle"):
            mp = paths.get("model_joblib")
            if not mp:
                bad.append(f"{pjson}: stage2_policy={pol} but paths.model_joblib is missing")
            else:
                mpp = Path(str(mp)).expanduser()
                if not mpp.is_absolute():
                    mpp = (pjson.parent / mpp).resolve()
                if not _is_within(exp_dir / "lr_models", mpp):
                    bad.append(f"{pjson}: model_joblib not under exp_dir/lr_models: {mpp}")
                # check it matches n/h in path
                n = inst.get("N")
                h = inst.get("h")
                if n is not None and h is not None:
                    expect_dir = exp_dir / "lr_models" / f"n{int(n)}_h{int(h)}"
                    if expect_dir not in mpp.parents:
                        bad.append(f"{pjson}: model_joblib path does not match expected (n,h) dir {expect_dir}: {mpp}")

    if bad:
        print("FAILED Step-F sanity:")
        for s in bad[: int(args.max_report)]:
            print("-", s)
        if len(bad) > int(args.max_report):
            print(f"... {len(bad) - int(args.max_report)} more")
        raise SystemExit(1)

    print(f"OK: Step-F sanity passed for {len(runs)} ccc_run.json files under {root}")


if __name__ == "__main__":
    main()

