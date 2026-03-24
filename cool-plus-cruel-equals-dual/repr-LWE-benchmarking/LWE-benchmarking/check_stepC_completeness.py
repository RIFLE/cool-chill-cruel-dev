#!/usr/bin/env python3
"""
Task-2 Step C completeness checker (thesis-critical).

Goal:
  - Read runs/<exp_id>/INDEX.json
  - Compute expected (n,h,group) from INDEX.grid_items × [0..groups-1]
  - Compare to INDEX.items and print missing/extra explicitly
  - Exit non-zero if incomplete (unless --allow_incomplete 1)

This is intentionally cheap and does not run any BKZ / heavy compute.

Usage:
  python3 check_stepC_completeness.py --exp_dir runs/<exp_id>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple


Key = Tuple[int, int, int]  # (n,h,group)


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def _materialized_ok(group_dir: Path, *, secret_dir_name: str) -> bool:
    want = [
        group_dir / "train_A.npy",
        group_dir / "orig_A.npy",
        group_dir / "varcut.json",
        group_dir / secret_dir_name / "params.json",
    ]
    return all(p.exists() for p in want)


def main() -> None:
    ap = argparse.ArgumentParser(description="Check Step-C completeness for Task-2 runs.")
    ap.add_argument("--exp_dir", required=True, help="Path to runs/<exp_id> (must contain INDEX.json)")
    ap.add_argument("--max_report", type=int, default=200, help="Max missing/extra items to print")
    ap.add_argument(
        "--allow_incomplete",
        type=int,
        default=0,
        help="If 1, exit 0 even if incomplete (still prints + optional stamping).",
    )
    ap.add_argument(
        "--stamp",
        type=int,
        default=0,
        help="If 1, stamp completeness summary into INDEX.json under index['completeness'].",
    )
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir).expanduser().resolve()
    idx_path = exp_dir / "INDEX.json"
    if not idx_path.exists():
        raise SystemExit(f"Missing INDEX.json at {idx_path}")
    index = _load_json(idx_path)

    fixed = index.get("fixed_params") or {}
    try:
        q = int(fixed.get("q"))
        secret_type = str(fixed.get("secret_type"))
    except Exception as exc:
        raise SystemExit(f"INDEX.json missing fixed_params.q/secret_type: {exc}")

    try:
        groups = int(index.get("groups"))
    except Exception as exc:
        raise SystemExit(f"INDEX.json missing 'groups': {exc}")
    if groups <= 0:
        raise SystemExit(f"Invalid groups={groups} in INDEX.json")

    grid_items = index.get("grid_items") or []
    if not isinstance(grid_items, list) or not grid_items:
        raise SystemExit("INDEX.json missing non-empty 'grid_items'")

    expected: Set[Key] = set()
    for gi in grid_items:
        try:
            n = int(gi["n"])
            h = int(gi["h"])
        except Exception:
            continue
        for g in range(groups):
            expected.add((n, h, g))

    items = index.get("items", [])
    if not isinstance(items, list):
        raise SystemExit("INDEX.json 'items' must be a list")

    present: Set[Key] = set()
    dups: List[Key] = []
    bad_rows: int = 0
    for it in items:
        try:
            k = (int(it["n"]), int(it["h"]), int(it["group"]))
        except Exception:
            bad_rows += 1
            continue
        if k in present:
            dups.append(k)
        present.add(k)

    missing = sorted(expected - present)
    extra = sorted(present - expected)

    # Disk cross-check for "missing": is it truly missing or just absent from INDEX?
    missing_on_disk: List[Key] = []
    missing_but_materialized: List[Key] = []
    for (n, h, g) in missing:
        group_dir = exp_dir / f"n{n}q{q}_h{h}" / f"group{g}"
        secret_dir_name = f"{secret_type}_secrets_h{h}_{h}"
        if _materialized_ok(group_dir, secret_dir_name=secret_dir_name):
            missing_but_materialized.append((n, h, g))
        else:
            missing_on_disk.append((n, h, g))

    present_but_missing_on_disk: List[Key] = []
    for (n, h, g) in sorted(present):
        group_dir = exp_dir / f"n{n}q{q}_h{h}" / f"group{g}"
        secret_dir_name = f"{secret_type}_secrets_h{h}_{h}"
        if not _materialized_ok(group_dir, secret_dir_name=secret_dir_name):
            present_but_missing_on_disk.append((n, h, g))

    # Report
    exp_ct = len(expected)
    pres_ct = len(present)
    print(f"exp_dir: {exp_dir}")
    print(f"Expected items: {exp_ct} (= |grid_items|={len(grid_items)} × groups={groups})")
    print(f"Present in INDEX.json items[]: {pres_ct} (bad_rows_skipped={bad_rows}, dups={len(dups)})")
    print(f"Missing from INDEX.json: {len(missing)}")
    print(f"Extra (in INDEX.json but not expected): {len(extra)}")
    print("")

    if missing:
        print("## Missing (expected but not present in INDEX.json items[])")
        for k in missing[: int(args.max_report)]:
            print("-", {"n": k[0], "h": k[1], "group": k[2]})
        if len(missing) > int(args.max_report):
            print(f"... {len(missing) - int(args.max_report)} more")
        print("")

    if missing_but_materialized:
        print("## NOTE: Missing in INDEX.json, but materialized on disk (INDEX bookkeeping issue)")
        for k in missing_but_materialized[: int(args.max_report)]:
            print("-", {"n": k[0], "h": k[1], "group": k[2]})
        if len(missing_but_materialized) > int(args.max_report):
            print(f"... {len(missing_but_materialized) - int(args.max_report)} more")
        print("")

    if missing_on_disk:
        print("## Missing on disk (expected item not materialized)")
        for k in missing_on_disk[: int(args.max_report)]:
            print("-", {"n": k[0], "h": k[1], "group": k[2]})
        if len(missing_on_disk) > int(args.max_report):
            print(f"... {len(missing_on_disk) - int(args.max_report)} more")
        print("")

    if present_but_missing_on_disk:
        print("## ERROR: Present in INDEX.json but missing required files on disk")
        for k in present_but_missing_on_disk[: int(args.max_report)]:
            print("-", {"n": k[0], "h": k[1], "group": k[2]})
        if len(present_but_missing_on_disk) > int(args.max_report):
            print(f"... {len(present_but_missing_on_disk) - int(args.max_report)} more")
        print("")

    if extra:
        print("## Extra items (in INDEX.json but not expected from grid_items/groups)")
        for k in extra[: int(args.max_report)]:
            print("-", {"n": k[0], "h": k[1], "group": k[2]})
        if len(extra) > int(args.max_report):
            print(f"... {len(extra) - int(args.max_report)} more")
        print("")

    if dups:
        print("## WARNING: Duplicate (n,h,group) entries in INDEX.json items[]")
        for k in dups[: int(args.max_report)]:
            print("-", {"n": k[0], "h": k[1], "group": k[2]})
        if len(dups) > int(args.max_report):
            print(f"... {len(dups) - int(args.max_report)} more")
        print("")

    complete = (not missing) and (not extra) and (not present_but_missing_on_disk) and (not dups)

    if int(args.stamp):
        index["completeness"] = {
            "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "expected_count": exp_ct,
            "present_count": pres_ct,
            "missing_count": len(missing),
            "extra_count": len(extra),
            "duplicate_count": len(dups),
            "missing_items": [{"n": n, "h": h, "group": g} for (n, h, g) in missing],
            "extra_items": [{"n": n, "h": h, "group": g} for (n, h, g) in extra],
            "complete": bool(complete),
        }
        idx_path.write_text(json.dumps(index, indent=2))
        print(f"Stamped completeness into: {idx_path}")

    if complete:
        print("OK: Step-C grid is complete and INDEX.json is self-consistent.")
        return

    msg = "INCOMPLETE: Step-C grid missing and/or INDEX.json inconsistent."
    if bool(int(args.allow_incomplete)):
        print("WARNING:", msg, "(--allow_incomplete=1 => exit 0)")
        return
    raise SystemExit(msg)


if __name__ == "__main__":
    main()

