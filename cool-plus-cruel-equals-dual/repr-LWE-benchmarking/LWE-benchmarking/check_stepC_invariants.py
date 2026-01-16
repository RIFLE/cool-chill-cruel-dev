#!/usr/bin/env python3
"""
Fast invariants checker for Task-2 Step C outputs.

Checks (thesis-critical):
  1) Same train_A within (n, group) across h
  2) Different train_b across secret seeds (and across h)
  3) VarCut reproducibility + index space + non-degenerate zones + knobs stamped in manifest

Usage:
  python3 check_stepC_invariants.py --exp_dir runs/<exp_id>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description="Check Step-C invariants for Task-2 runs.")
    ap.add_argument("--exp_dir", required=True, help="Path to runs/<exp_id> (must contain INDEX.json)")
    ap.add_argument("--allow_partial", type=int, default=1, help="If 1, allow missing items (in-progress run).")
    ap.add_argument("--max_report", type=int, default=20, help="Max violations to print per category.")
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir).expanduser().resolve()
    idx_path = exp_dir / "INDEX.json"
    if not idx_path.exists():
        raise SystemExit(f"Missing INDEX.json at {idx_path}")
    index = _load_json(idx_path)
    items = index.get("items", [])
    if not isinstance(items, list):
        raise SystemExit("INDEX.json items must be a list")
    secret_seeds = int(index.get("secret_seeds", 0) or 0)
    allow_partial = bool(int(args.allow_partial))

    errors: List[str] = []

    # 1) Same A within (n,group) across h
    by_group: Dict[Tuple[int, int], List[Tuple[int, Path]]] = {}
    for it in items:
        try:
            n = int(it["n"])
            h = int(it["h"])
            g = int(it["group"])
            gd = Path(str(it["group_dir"]))
        except Exception:
            continue
        by_group.setdefault((n, g), []).append((h, gd))

    a_mismatch: List[str] = []
    for (n, g), lst in sorted(by_group.items()):
        lst2 = sorted(lst, key=lambda t: t[0])
        md5s = []
        for h, gd in lst2:
            p = gd / "train_A.npy"
            if not p.exists():
                if not allow_partial:
                    a_mismatch.append(f"(n={n},g={g},h={h}) missing train_A.npy at {p}")
                continue
            md5s.append((h, _md5_file(p)))
        if len(md5s) >= 2:
            base = md5s[0][1]
            for h, m in md5s[1:]:
                if m != base:
                    a_mismatch.append(f"(n={n},g={g}) train_A md5 mismatch across h: {md5s}")
                    break
    if a_mismatch:
        errors.append("Invariant 1 failed: train_A differs across h within a group.")

    # 2) Different b across secret_seeds (and across h)
    b_bad: List[str] = []
    for it in items:
        try:
            h = int(it["h"])
            gd = Path(str(it["group_dir"]))
            sd = Path(str(it["secret_dir"]))
        except Exception:
            continue
        if not sd.exists():
            if not allow_partial:
                b_bad.append(f"(h={h}) missing secret_dir {sd}")
            continue
        # per h, compare train_b files across seeds
        md5s = []
        for seed in range(secret_seeds):
            p = sd / f"train_b_{h}_{seed}.npy"
            if not p.exists():
                if not allow_partial:
                    b_bad.append(f"(h={h}) missing {p}")
                continue
            md5s.append((seed, _md5_file(p)))
        if len(md5s) >= 2:
            uniq = {m for _s, m in md5s}
            if len(uniq) == 1:
                b_bad.append(f"(h={h}) train_b identical across seeds (md5={md5s[0][1]}) at {sd}")

    # cross-h sanity: for same (group, seed=0), ensure different h produce different train_b
    # (this catches accidental 'h forced to 15' bugs)
    by_g_seed0: Dict[Tuple[int, int], List[Tuple[int, str]]] = {}
    for it in items:
        try:
            g = int(it["group"])
            h = int(it["h"])
            sd = Path(str(it["secret_dir"]))
        except Exception:
            continue
        p0 = sd / f"train_b_{h}_0.npy"
        if not p0.exists():
            continue
        by_g_seed0.setdefault((g, 0), []).append((h, _md5_file(p0)))
    for (g, _seed0), lst in sorted(by_g_seed0.items()):
        if len(lst) >= 2:
            uniq = {m for _h, m in lst}
            if len(uniq) == 1:
                b_bad.append(f"(group={g},seed=0) train_b identical across h: {sorted(lst)}")

    if b_bad:
        errors.append("Invariant 2 failed: train_b does not vary across seeds and/or h.")

    # 3) VarCut reproducibility + index space + knobs stamped
    v_bad: List[str] = []
    for it in items:
        try:
            n = int(it["n"])
            h = int(it["h"])
            g = int(it["group"])
            gd = Path(str(it["group_dir"]))
        except Exception:
            continue
        varcut_path = gd / "varcut.json"
        manifest_path = gd / "manifest.json"
        if not varcut_path.exists():
            if not allow_partial:
                v_bad.append(f"(n={n},h={h},g={g}) missing varcut.json at {varcut_path}")
            continue
        vc = _load_json(varcut_path)
        if vc.get("index_space") != "train_A_profile":
            v_bad.append(f"(n={n},h={h},g={g}) varcut index_space={vc.get('index_space')} (expected train_A_profile)")
        Ich = vc.get("Ichill") or []
        Icr = vc.get("Icruel") or []
        Ico = vc.get("Icool") or []
        if not Ich or not Icr or not Ico:
            v_bad.append(f"(n={n},h={h},g={g}) degenerate zones: |Icruel|={len(Icr)} |Ichill|={len(Ich)} |Icool|={len(Ico)}")

        if manifest_path.exists():
            mf = _load_json(manifest_path)
            mvc = mf.get("varcut") or {}
            # knobs we care about
            for k in ("smooth_w", "plateau_p", "alpha_init", "beta_init", "guardrail"):
                if k not in mvc:
                    v_bad.append(f"(n={n},h={h},g={g}) manifest missing varcut.{k}")
        else:
            if not allow_partial:
                v_bad.append(f"(n={n},h={h},g={g}) missing manifest.json at {manifest_path}")

    if v_bad:
        errors.append("Invariant 3 failed: VarCut missing/incorrect/unstamped or degenerate.")

    # Report
    if a_mismatch:
        print("## Invariant 1 violations (same A across h)")
        for s in a_mismatch[: int(args.max_report)]:
            print("-", s)
        if len(a_mismatch) > int(args.max_report):
            print(f"... {len(a_mismatch) - int(args.max_report)} more")
        print("")

    if b_bad:
        print("## Invariant 2 violations (b diversity across seeds/h)")
        for s in b_bad[: int(args.max_report)]:
            print("-", s)
        if len(b_bad) > int(args.max_report):
            print(f"... {len(b_bad) - int(args.max_report)} more")
        print("")

    if v_bad:
        print("## Invariant 3 violations (varcut/index space/knobs)")
        for s in v_bad[: int(args.max_report)]:
            print("-", s)
        if len(v_bad) > int(args.max_report):
            print(f"... {len(v_bad) - int(args.max_report)} more")
        print("")

    if errors:
        raise SystemExit("FAILED invariants:\n- " + "\n- ".join(errors))
    print("All checked invariants passed.")


if __name__ == "__main__":
    main()

