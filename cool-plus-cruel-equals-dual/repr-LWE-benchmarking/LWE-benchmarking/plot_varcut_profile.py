#!/usr/bin/env python3
"""
Plot VarCut variance profile from an existing varcut.json.

This is intentionally lightweight and does NOT depend on reproduce.py's global
plot counter logic. It's meant for sanity-checking after recomputing varcut.json
via run_stepC_recompute_varcut.py.

Usage examples:
  PYTHONPATH=.. python3 plot_varcut_profile.py --group_dir runs/<exp>/n128q1024_h25/group4
  PYTHONPATH=.. python3 plot_varcut_profile.py --varcut_json runs/<exp>/.../varcut.json --out_png /tmp/var.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _segments(idxs: List[int]) -> List[Tuple[int, int]]:
    if not idxs:
        return []
    s = sorted(int(x) for x in idxs)
    out: List[Tuple[int, int]] = []
    a = b = s[0]
    for x in s[1:]:
        if x == b + 1:
            b = x
        else:
            out.append((a, b))
            a = b = x
    out.append((a, b))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot varcut variance profile (v_raw/v_smooth + thresholds).")
    ap.add_argument("--group_dir", default=None, help="Directory containing varcut.json (writes var_profile.png there by default).")
    ap.add_argument("--varcut_json", default=None, help="Path to varcut.json (alternative to --group_dir).")
    ap.add_argument("--out_png", default=None, help="Output PNG path (default: <group_dir>/var_profile.png).")
    ap.add_argument("--title", default=None, help="Optional plot title.")
    ap.add_argument("--dpi", type=int, default=140)
    args = ap.parse_args()

    if (args.group_dir is None) and (args.varcut_json is None):
        raise SystemExit("Provide --group_dir or --varcut_json")

    if args.group_dir is not None:
        group_dir = Path(args.group_dir).expanduser().resolve()
        varcut_path = group_dir / "varcut.json"
        if args.out_png is None:
            out_png = group_dir / "var_profile.png"
        else:
            out_png = Path(args.out_png).expanduser().resolve()
    else:
        varcut_path = Path(args.varcut_json).expanduser().resolve()
        if args.out_png is None:
            raise SystemExit("When using --varcut_json, you must pass --out_png")
        out_png = Path(args.out_png).expanduser().resolve()

    if not varcut_path.exists():
        raise SystemExit(f"Missing varcut.json: {varcut_path}")
    vc: Dict[str, Any] = json.loads(varcut_path.read_text())

    v_raw = np.asarray(vc.get("v_raw", []), dtype=float).reshape(-1)
    v_sm = np.asarray(vc.get("v_smooth", []), dtype=float).reshape(-1)
    if v_raw.size == 0 or v_sm.size == 0:
        raise SystemExit("varcut.json missing v_raw/v_smooth")
    if v_raw.shape != v_sm.shape:
        raise SystemExit(f"v_raw shape {v_raw.shape} != v_smooth shape {v_sm.shape}")

    Icr = [int(x) for x in (vc.get("Icruel") or [])]
    Ich = [int(x) for x in (vc.get("Ichill") or [])]
    Ico = [int(x) for x in (vc.get("Icool") or [])]
    tc = vc.get("t_c")
    th = vc.get("t_h")

    # Plot
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise SystemExit(f"matplotlib is required for plotting: {exc}")

    n = int(v_raw.size)
    xs = np.arange(n, dtype=int)

    fig, ax = plt.subplots(figsize=(10, 4), dpi=int(args.dpi))
    ax.plot(xs, v_raw, lw=1.0, alpha=0.35, label="v_raw = std(center(A[:,j],q))/q")
    ax.plot(xs, v_sm, lw=1.5, alpha=0.95, label="v_smooth")

    if isinstance(tc, (int, float)):
        ax.axhline(float(tc), color="#d62728", lw=1.2, ls="--", label=f"t_c={float(tc):.4f}")
    if isinstance(th, (int, float)):
        ax.axhline(float(th), color="#2ca02c", lw=1.2, ls="--", label=f"t_h={float(th):.4f}")

    # Shade zones (supports multiple segments just in case)
    def shade(idxs: List[int], color: str, name: str) -> None:
        for a, b in _segments(idxs):
            ax.axvspan(a - 0.5, b + 0.5, color=color, alpha=0.08)
        if idxs:
            ax.plot([], [], color=color, lw=6, alpha=0.25, label=f"{name} (|I|={len(idxs)})")

    shade(Icr, "#d62728", "Icruel")
    shade(Ich, "#1f77b4", "Ichill")
    shade(Ico, "#2ca02c", "Icool")

    ttl = args.title
    if not ttl:
        ttl = f"VarCut profile: {varcut_path}"
    ax.set_title(ttl)
    ax.set_xlabel("column index j (train_A_profile)")
    ax.set_ylabel("v_j = std(center(A[:,j],q)) / q")
    ax.set_xlim(-0.5, n - 0.5)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)

    print(f"Wrote: {out_png}")


if __name__ == "__main__":
    main()

