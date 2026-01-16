#!/usr/bin/env python3
"""
Create thesis-facing Step-F tables from existing run artifacts.

This script is intentionally *read-only*: it does not re-run attacks.

It aggregates:
  - Cool&Cruel baseline sweeps:
      runs/<exp>/ccc_baseline_cc/<sweep_id>/seed*/cc_run.json
  - CCC Step-F sweeps:
      runs/<exp>/ccc_stepF/B256/<sweep_id>/<config_id>/seed*/ccc_run.json

Outputs:
  - One CSV + one Markdown table per h under <exp_dir>/thesis_tables/

Notes / limitations:
  - The baseline JSON currently only stores a 2-zone split (BF prefix vs rest).
    It does NOT store separate chill vs cool accuracies, so baseline chill_accuracy is blank.
  - For CCC rows, we use evaluation.final_candidate.zones (cruel/chill/cool) from ccc_run.json.

Example:
  PYTHONPATH=.. python3 make_thesis_tables_stepF.py --exp_dir runs/task2_hscan_n128 --group 4 --hs 13,14,15
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def _mean(xs: Iterable[Optional[float]]) -> Optional[float]:
    ys = [float(x) for x in xs if x is not None]
    if not ys:
        return None
    return float(sum(ys) / len(ys))


def _fmt_float(x: Optional[float], *, nd: int = 3) -> str:
    if x is None:
        return ""
    return f"{float(x):.{int(nd)}f}"


def _tex_escape(s: str) -> str:
    # Minimal escaping for algorithm labels (underscores, percent).
    return str(s).replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%")


def _tex_cell(x: Optional[float], *, nd: int = 3) -> str:
    return _fmt_float(x, nd=nd) if x is not None else "--"


def _write_tex_table(
    *,
    out_path: Path,
    h: int,
    group: int,
    sample_set_size: int,
    hw_true: Dict[str, float],
    rows: List[Dict[str, Any]],
) -> None:
    # Requires booktabs in thesis preamble.
    label = f"tab:stepf-h{int(h)}-g{int(group)}"
    # MARK: thesis-facing caption uses sample_set_size (not group id), with a manual line-break to reduce width.
    cap_line1 = (
        f"Step-F recovery results on $n=128$, $q=1024$, $h={int(h)}$; $sample\\_set\\_size={int(sample_set_size)}$."
    )
    cap_line2 = (
        f"True HW split (avg.): cruel={hw_true['cruel']:.2f}, chill={hw_true['chill']:.2f}, cool={hw_true['cool']:.2f}."
    )

    lines: List[str] = []
    # MARK: Use [H] (non-floating) so tables stay exactly where inserted in Chapter 6.
    # This prevents the common LaTeX behavior where a [t] float is placed *above* the
    # section heading on the same page.
    lines.append(r"\begin{table}[H]")
    lines.append(r"    \centering")
    lines.append(r"    \small")
    # Match the hand-tuned layout used in thesis materials.
    lines.append(r"    \setlength{\tabcolsep}{3pt}        % tighter columns (optional but helpful)")
    lines.append(r"    \renewcommand{\arraystretch}{1.05} % a bit more vertical air (optional)")
    lines.append(r"    ")
    lines.append(rf"    \caption{{{cap_line1}")
    lines.append(rf"    {cap_line2}}}")
    lines.append(rf"    \label{{{label}}}")
    lines.append(r"    \begin{tabular}{l cc@{\hspace{2.5mm}}cc@{\hspace{2.5mm}}cc@{\hspace{2.5mm}}ccc@{}}")
    lines.append(r"    \toprule")
    lines.append(r"    & \multicolumn{2}{c@{\hspace{0.5mm}}}{Time (s)}")
    lines.append(r"    & \multicolumn{2}{c@{\hspace{3.5mm}}}{Stage 1}")
    lines.append(r"    & \multicolumn{2}{c@{\hspace{3.5mm}}}{Stage 2 (Chill)}")
    lines.append(r"    & \multicolumn{3}{c@{\hspace{1.5mm}}}{Accuracy} \\")
    lines.append(r"    \cmidrule(lr{2.5mm}r{2.5mm}){2-3}")
    lines.append(r"    \cmidrule(r{2.5mm}r{2.5mm}){4-5}")
    lines.append(r"    \cmidrule(r{2.5mm}r{3.5mm}){6-7}")
    lines.append(r"    \cmidrule(r{0.5mm}){8-10}")
    lines.append(r"    Algorithm")
    lines.append(r"    & \shortstack{average\\success}")
    lines.append(r"    & \shortstack{average\\timeout}")
    lines.append(r"    & \shortstack{success\\rate}")
    lines.append(r"    & \shortstack{$p(\mathrm{true~cru}$\\$\mathrm{el}$ $\in\mathrm{topB})$}")
    lines.append(r"    & \shortstack{recall@\\$b_{\text{chill}}$}")
    lines.append(r"    & \shortstack{hit@\\$b_{\text{chill}}$}")
    lines.append(r"    & \shortstack{cruel}")
    lines.append(r"    & \shortstack{chill}")
    lines.append(r"    & \shortstack{cool} \\")
    lines.append(r"    \midrule")

    for r in rows:
        algo = r"\texttt{" + _tex_escape(str(r.get("algo") or "")) + "}"
        lines.append(
            "    {} & {} & {} & {} & {} & {} & {} & {} & {} & {} \\\\".format(
                algo,
                _tex_cell(r.get("avg_recovery_time_s")),
                _tex_cell(r.get("avg_time_fail_s")),
                _tex_cell(r.get("success_rate"), nd=3),
                _tex_cell(r.get("p_true_cruel_in_topB"), nd=3),
                _tex_cell(r.get("mean_stage2_recall_at_b_chill"), nd=3),
                _tex_cell(r.get("mean_stage2_hit_rate_at_b_chill"), nd=3),
                _tex_cell(r.get("cruel_accuracy"), nd=3),
                _tex_cell(r.get("chill_accuracy"), nd=3),
                _tex_cell(r.get("cool_accuracy"), nd=3),
            )
        )

    lines.append(r"    \bottomrule")
    lines.append(r"    \end{tabular}")
    lines.append(r"    ")

    lines.append(r"\end{table}")
    lines.append(r"    ")
    out_path.write_text("\n".join(lines))


def _zone_accuracy_from_hamming(*, n: int, hamming: int) -> Optional[float]:
    if int(n) <= 0:
        return None
    return float(1.0 - (int(hamming) / int(n)))


def _find_baseline_sweep_dirs(exp_dir: Path, *, h: int, group: int) -> List[Path]:
    """
    Return baseline sweep dirs to include in the table.

    We intentionally include both:
      - the default baseline run (linear completion; older sweeps may not stamp it),
      - the fairness follow-up baseline (greedy completion).
    """
    out: List[Path] = []
    base = exp_dir / "ccc_baseline_cc"

    # Default (linear) baseline.
    cand_linear1 = base / f"thesis_cc_n128_h{int(h)}_g{int(group)}_bf55_hw4-6_b46"
    cand_linear2 = base / f"thesis_cc_n128_h{int(h)}_g{int(group)}_bf55_hw4-6"
    cand_linear = cand_linear1 if cand_linear1.is_dir() else (cand_linear2 if cand_linear2.is_dir() else None)
    if cand_linear is not None:
        out.append(cand_linear)

    # Greedy baseline (fairness follow-up).
    cand_greedy = base / f"thesis_cc_greedy_n128_h{int(h)}_g{int(group)}_bf55_hw4-6"
    if cand_greedy.is_dir():
        out.append(cand_greedy)

    return out


def _find_ccc_sweep_dir(
    exp_dir: Path,
    *,
    model_kind: str,
    h: int,
    group: int,
    B_out: int,
    sweep_prefix: str,
) -> Optional[Path]:
    # Example:
    # thesis_cmp_b46_mlr-vc55_n128_h13_g4_B256_Dfull_uncmax_b4-6_kd2_s2-beam_bw256_bp32_s1-topB_expbf_L4
    base = exp_dir / "ccc_stepF" / f"B{int(B_out)}"
    if not base.is_dir():
        return None
    pat = f"{sweep_prefix}_m{model_kind}-vc55_n128_h{int(h)}_g{int(group)}_B{int(B_out)}_*"
    matches = sorted(base.glob(pat))
    if not matches:
        return None
    for m in matches:
        if "_b4-6_" in m.name:
            return m
    return matches[0]


def _infer_group_dir(exp_dir: Path, *, h: int, group: int) -> Optional[Path]:
    # runs/<exp>/n128q1024_h{h}/group{g}/...
    q = 1024
    gd = exp_dir / f"n128q{int(q)}_h{int(h)}" / f"group{int(group)}"
    return gd if gd.is_dir() else None


def _avg_true_hw_by_zone(group_dir: Path, *, h: int) -> Dict[str, float]:
    """
    Average (over seeds) true HW in each VarCut zone.
    """
    varcut = _load_json(group_dir / "varcut.json")
    Icr = [int(x) for x in (varcut.get("Icruel") or [])]
    Ich = [int(x) for x in (varcut.get("Ichill") or [])]
    Ico = [int(x) for x in (varcut.get("Icool") or [])]
    secret_dir = group_dir / f"binary_secrets_h{int(h)}_{int(h)}"
    if not secret_dir.is_dir():
        cands = list(group_dir.glob(f"*secrets_h{int(h)}_*"))
        secret_dir = cands[0] if cands else secret_dir
    seeds: List[int] = []
    for p in sorted(secret_dir.glob(f"secret_{int(h)}_*.npy")):
        try:
            seeds.append(int(p.stem.split("_")[-1]))
        except Exception:
            continue
    if not seeds:
        return {"cruel": 0.0, "chill": 0.0, "cool": 0.0}

    import numpy as np

    Icr_a = np.asarray(Icr, dtype=int)
    Ich_a = np.asarray(Ich, dtype=int)
    Ico_a = np.asarray(Ico, dtype=int)
    w_cr: List[int] = []
    w_ch: List[int] = []
    w_co: List[int] = []
    for seed in seeds:
        s = np.load(secret_dir / f"secret_{int(h)}_{int(seed)}.npy").astype(np.int64).reshape(-1)
        bits = (s != 0).astype(np.int64)  # safe for binary and ternary
        w_cr.append(int(bits[Icr_a].sum()) if Icr_a.size else 0)
        w_ch.append(int(bits[Ich_a].sum()) if Ich_a.size else 0)
        w_co.append(int(bits[Ico_a].sum()) if Ico_a.size else 0)

    return {
        "cruel": float(sum(w_cr) / len(w_cr)),
        "chill": float(sum(w_ch) / len(w_ch)),
        "cool": float(sum(w_co) / len(w_co)),
    }


def _read_baseline_rows(baseline_dir: Path) -> Dict[str, Any]:
    runs: List[Dict[str, Any]] = []
    for p in sorted(baseline_dir.glob("seed*/cc_run.json")):
        runs.append(_load_json(p))
    if not runs:
        raise SystemExit(f"No baseline runs found under: {baseline_dir}")

    completion = None
    summ_path = baseline_dir / "cc_sweep_summary.json"
    if summ_path.exists():
        try:
            completion = str((_load_json(summ_path).get("baseline_config") or {}).get("completion") or "").strip() or None
        except Exception:
            completion = None

    succ_times = [float(o["runtime_s"]["total"]) for o in runs if bool(o.get("result", {}).get("success"))]
    fail_times = [float(o["runtime_s"]["total"]) for o in runs if not bool(o.get("result", {}).get("success"))]

    cruel_acc = _mean([float((o.get("result") or {}).get("metrics", {}).get("accuracy_cruel")) for o in runs])
    noncruel_acc = _mean([float((o.get("result") or {}).get("metrics", {}).get("accuracy_cool")) for o in runs])

    # Older baseline sweeps (created before we added the completion stamp) are assumed to use the released default.
    completion = completion or "linear"
    algo = f"baseline_cc_{completion}"
    note = "baseline cool_accuracy is on (noncruel = BF complement); chill not reported; completion={}".format(completion)

    return {
        "algo": algo,
        "success_rate": float(sum(1 for o in runs if bool(o.get("result", {}).get("success"))) / len(runs)),
        "avg_recovery_time_s": _mean(succ_times),
        "avg_time_fail_s": _mean(fail_times),
        "cruel_accuracy": cruel_acc,
        "chill_accuracy": None,
        # NOTE: baseline cool_accuracy is on (Ichill ∪ Icool) (BF complement), not on Icool alone.
        "cool_accuracy": noncruel_acc,
        "note": note,
    }


def _read_ccc_rows(sweep_dir: Path, *, stage2_policy: str, stage3_mode: str = "cool_rank_red") -> Dict[str, Any]:
    summ_path = sweep_dir / "ccc_sweep_summary.json"
    if not summ_path.exists():
        raise SystemExit(f"Missing ccc_sweep_summary.json at {summ_path}")
    summ = _load_json(summ_path)
    configs = summ.get("configs") or []
    cfg = None
    for c in configs:
        if str(c.get("stage2_policy")) == str(stage2_policy) and str(c.get("stage3_mode")) == str(stage3_mode):
            cfg = c
            break
    if cfg is None:
        raise SystemExit(f"Could not find config stage2_policy={stage2_policy} stage3_mode={stage3_mode} in {summ_path}")

    config_id = str(cfg.get("config_id"))
    cfg_dir = sweep_dir / config_id
    if not cfg_dir.is_dir():
        raise SystemExit(f"Missing CCC config dir: {cfg_dir}")

    runs: List[Dict[str, Any]] = []
    for p in sorted(cfg_dir.glob("seed*/ccc_run.json")):
        runs.append(_load_json(p))
    if not runs:
        raise SystemExit(f"No CCC per-seed runs found under: {cfg_dir}")

    def is_success(o: Dict[str, Any]) -> bool:
        return bool((o.get("stage3") or {}).get("success_any"))

    def t_total(o: Dict[str, Any]) -> float:
        rt = o.get("runtime_s") or {}
        if "total_including_stage1_export" in rt:
            return float(rt["total_including_stage1_export"])
        return float(rt.get("total") or 0.0)

    succ_times = [t_total(o) for o in runs if is_success(o)]
    fail_times = [t_total(o) for o in runs if not is_success(o)]

    cruel_accs: List[float] = []
    chill_accs: List[float] = []
    cool_accs: List[float] = []
    for o in runs:
        ev = (o.get("evaluation") or {}).get("final_candidate") or {}
        zones = ev.get("zones") or {}
        for zname, accs in (("cruel", cruel_accs), ("chill", chill_accs), ("cool", cool_accs)):
            z = zones.get(zname) or {}
            try:
                acc = _zone_accuracy_from_hamming(n=int(z.get("n")), hamming=int(z.get("hamming")))
                if acc is not None:
                    accs.append(float(acc))
            except Exception:
                continue

    return {
        "algo": None,  # filled by caller
        "success_rate": float(sum(1 for o in runs if is_success(o)) / len(runs)),
        "avg_recovery_time_s": _mean(succ_times),
        "avg_time_fail_s": _mean(fail_times),
        # Stage-1 quality (diagnostic)
        "p_true_cruel_in_topB": cfg.get("p_true_cruel_in_topB"),
        # Stage-2 quality (diagnostic; None for stage2_policy=empty)
        "mean_stage2_recall_at_b_chill": cfg.get("mean_stage2_recall_at_b_chill"),
        "mean_stage2_hit_rate_at_b_chill": cfg.get("mean_stage2_hit_rate_at_b_chill"),
        "cruel_accuracy": _mean(cruel_accs),
        "chill_accuracy": _mean(chill_accs),
        "cool_accuracy": _mean(cool_accs),
        "note": "",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Make thesis Step-F tables from run artifacts.")
    ap.add_argument("--exp_dir", required=True, help="runs/<exp_id> root (materialized)")
    ap.add_argument("--group", type=int, default=4, help="Group id to tabulate (default 4 = test group in INDEX.json)")
    ap.add_argument("--hs", default="13,14,15", help="Comma list of h values (default 13,14,15)")
    ap.add_argument("--B_out", type=int, default=256, help="CCC B_out directory (default 256)")
    ap.add_argument("--ccc_prefix", default="thesis_cmp_b46", help="CCC sweep prefix to match (default thesis_cmp_b46)")
    ap.add_argument("--out_dir", default=None, help="Output directory (default: <exp_dir>/thesis_tables)")
    ap.add_argument("--emit_tex", type=int, default=0, help="If 1, also write a LaTeX table (.tex) per h.")
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (exp_dir / "thesis_tables")
    out_dir.mkdir(parents=True, exist_ok=True)

    hs = [int(x.strip()) for x in str(args.hs).split(",") if x.strip()]
    if not hs:
        raise SystemExit("--hs is empty")

    for h in hs:
        group_dir = _infer_group_dir(exp_dir, h=h, group=int(args.group))
        if group_dir is None:
            raise SystemExit(f"Could not locate group_dir for h={h}, group={args.group} under {exp_dir}")
        hw_true = _avg_true_hw_by_zone(group_dir, h=h)

        rows: List[Dict[str, Any]] = []

        # Baseline C&C (include both default + greedy if present).
        baseline_dirs = _find_baseline_sweep_dirs(exp_dir, h=h, group=int(args.group))
        if not baseline_dirs:
            raise SystemExit(f"Missing baseline sweep(s) for h={h}, group={args.group} under {exp_dir}/ccc_baseline_cc/")
        sample_set_size = int(max(len(sorted(d.glob('seed*/cc_run.json'))) for d in baseline_dirs))
        for baseline_dir in baseline_dirs:
            b = _read_baseline_rows(baseline_dir)
            b["cruel_hw_true"] = hw_true["cruel"]
            b["chill_hw_true"] = hw_true["chill"]
            b["cool_hw_true"] = hw_true["cool"]
            b["p_true_cruel_in_topB"] = None
            b["mean_stage2_recall_at_b_chill"] = None
            b["mean_stage2_hit_rate_at_b_chill"] = None
            rows.append(b)

        # CCC sweeps
        sweep_lr = _find_ccc_sweep_dir(
            exp_dir,
            model_kind="lr",
            h=h,
            group=int(args.group),
            B_out=int(args.B_out),
            sweep_prefix=str(args.ccc_prefix),
        )
        if sweep_lr is None:
            raise SystemExit(f"Missing CCC LR sweep for h={h}, group={args.group}")

        c_empty = _read_ccc_rows(sweep_lr, stage2_policy="empty", stage3_mode="cool_rank_red")
        # MARK: thesis-facing label (avoid "(empty)" in the row label).
        c_empty["algo"] = "cool_rank_red"
        c_empty["cruel_hw_true"] = hw_true["cruel"]
        c_empty["chill_hw_true"] = hw_true["chill"]
        c_empty["cool_hw_true"] = hw_true["cool"]
        c_empty["note"] = "cool_rank_red row uses stage2_policy=empty (no Chill model); completion pool is (Ichill union Icool)"
        rows.append(c_empty)

        c_lr = _read_ccc_rows(sweep_lr, stage2_policy="lr", stage3_mode="cool_rank_red")
        c_lr["algo"] = "ccc_lr"
        c_lr["cruel_hw_true"] = hw_true["cruel"]
        c_lr["chill_hw_true"] = hw_true["chill"]
        c_lr["cool_hw_true"] = hw_true["cool"]
        rows.append(c_lr)

        sweep_hgb = _find_ccc_sweep_dir(
            exp_dir,
            model_kind="hgb",
            h=h,
            group=int(args.group),
            B_out=int(args.B_out),
            sweep_prefix=str(args.ccc_prefix),
        )
        if sweep_hgb is None:
            raise SystemExit(f"Missing CCC HGB sweep for h={h}, group={args.group}")
        c_hgb = _read_ccc_rows(sweep_hgb, stage2_policy="lr", stage3_mode="cool_rank_red")
        c_hgb["algo"] = "ccc_hgb"
        c_hgb["cruel_hw_true"] = hw_true["cruel"]
        c_hgb["chill_hw_true"] = hw_true["chill"]
        c_hgb["cool_hw_true"] = hw_true["cool"]
        rows.append(c_hgb)

        # Write CSV
        csv_path = out_dir / f"stepF_table_h{h}_g{int(args.group)}.csv"
        fields = [
            "h",
            "group",
            "algo",
            "avg_recovery_time_s",
            "avg_time_fail_s",
            "success_rate",
            "p_true_cruel_in_topB",
            "mean_stage2_recall_at_b_chill",
            "mean_stage2_hit_rate_at_b_chill",
            "cruel_accuracy",
            "cruel_hw_true",
            "chill_accuracy",
            "chill_hw_true",
            "cool_accuracy",
            "cool_hw_true",
            "note",
        ]
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                row = dict(r)
                row["h"] = int(h)
                row["group"] = int(args.group)
                w.writerow(row)

        # Write Markdown
        md_path = out_dir / f"stepF_table_h{h}_g{int(args.group)}.md"
        lines: List[str] = []
        lines.append(f"## Step-F summary table (h={h}, group={int(args.group)})")
        lines.append("")
        lines.append(
            f"- True HW by VarCut zone (avg over seeds): cruel={hw_true['cruel']:.2f}, chill={hw_true['chill']:.2f}, cool={hw_true['cool']:.2f}"
        )
        lines.append("")
        lines.append(
            "| algo | avg_succ_time_s | avg_fail_time_s | success | p_true_cruel_in_topB | stage2_recall@b_chill | stage2_hit@b_chill | cruel acc | chill acc | cool acc |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            lines.append(
                "| {algo} | {t_succ} | {t_fail} | {succ} | {p1} | {r2} | {h2} | {cr_acc} | {ch_acc} | {co_acc} |".format(
                    algo=str(r.get("algo") or ""),
                    t_succ=_fmt_float(r.get("avg_recovery_time_s")),
                    t_fail=_fmt_float(r.get("avg_time_fail_s")),
                    succ=_fmt_float(r.get("success_rate"), nd=3),
                    p1=_fmt_float(r.get("p_true_cruel_in_topB"), nd=3),
                    r2=_fmt_float(r.get("mean_stage2_recall_at_b_chill"), nd=3),
                    h2=_fmt_float(r.get("mean_stage2_hit_rate_at_b_chill"), nd=3),
                    cr_acc=_fmt_float(r.get("cruel_accuracy"), nd=3),
                    ch_acc=_fmt_float(r.get("chill_accuracy"), nd=3),
                    co_acc=_fmt_float(r.get("cool_accuracy"), nd=3),
                )
            )
        notes = [str(r.get("note") or "").strip() for r in rows if str(r.get("note") or "").strip()]
        if notes:
            lines.append("")
            lines.append("Notes:")
            for n in notes:
                lines.append(f"- {n}")
        md_path.write_text("\n".join(lines) + "\n")

        print(f"Wrote: {csv_path}")
        print(f"Wrote: {md_path}")

        if bool(int(args.emit_tex)):
            tex_path = out_dir / f"stepF_table_h{h}_g{int(args.group)}.tex"
            _write_tex_table(
                out_path=tex_path,
                h=h,
                group=int(args.group),
                sample_set_size=sample_set_size,
                hw_true=hw_true,
                rows=rows,
            )
            print(f"Wrote: {tex_path}")


if __name__ == "__main__":
    main()




