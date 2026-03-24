#!/usr/bin/env python3
"""
Step F: Run CCC sweeps on TEST groups only (thesis-clean, provenance-safe).

Reads runs/<exp_id>/INDEX.json and:
  - determines test group indices
  - for each (n,h) in grid, runs CCC sweep for each test group only
  - enforces materialized provenance via run_ccc_sweep.py --require_exp_dir
  - uses Step E LR model: runs/<exp_id>/lr_models/n{n}_h{h}/chill_lr.joblib
  - runs a preflight (single seed) before the full sweep

Outputs are written under:
  runs/<exp_id>/ccc_stepF/B{B_out}/...
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def _btag_for_id(export_b_cruel_list: object, export_b_cruel_list_delta: int) -> str:
    """
    Short, filesystem-friendly tag for the Stage-1 b-range config, used in run_id/sweep_id.
    """
    if export_b_cruel_list is not None:
        try:
            parts = [p.strip() for p in str(export_b_cruel_list).split(",") if p.strip()]
            vals = sorted(set(int(x) for x in parts))
            if not vals:
                return ""
            if len(vals) == 1:
                return f"b{vals[0]}"
            contiguous = vals == list(range(vals[0], vals[-1] + 1))
            return f"b{vals[0]}-{vals[-1]}" if contiguous else f"b{vals[0]}-{vals[-1]}n{len(vals)}"
        except Exception:
            raw = "".join(ch if (ch.isalnum() or ch in "-_=.") else "_" for ch in str(export_b_cruel_list))
            return f"b{raw}"
    if int(export_b_cruel_list_delta) > 0:
        return f"bd{int(export_b_cruel_list_delta)}"
    return ""


def _parse_b_range_to_list_str(s: object) -> str | None:
    """
    Parse a human-friendly range like '4-6' or '4..6' into a comma list '4,5,6'.
    If the input already looks like a comma list, it's normalized and returned.
    """
    if s is None:
        return None
    t = str(s).strip()
    if not t:
        return None
    if "," in t:
        parts = [p.strip() for p in t.split(",") if p.strip()]
        return ",".join(parts) if parts else None
    for sep in ("..", "-"):
        if sep in t:
            a, b = t.split(sep, 1)
            a_i = int(a.strip())
            b_i = int(b.strip())
            if b_i < a_i:
                a_i, b_i = b_i, a_i
            return ",".join(str(x) for x in range(a_i, b_i + 1))
    try:
        int(t)
        return t
    except Exception:
        return t


def main() -> None:
    ap = argparse.ArgumentParser(description="Step F runner: CCC sweeps on test groups only.")
    ap.add_argument("--exp_dir", required=True, help="runs/<exp_id> root (materialized)")
    ap.add_argument(
        "--model_kind",
        choices=["lr", "hgb"],
        default="lr",
        help=(
            "Which Step-E model family to use by default. "
            "This controls the default model path under exp_dir (lr_models/ or hgb_models/)."
        ),
    )
    ap.add_argument(
        "--model_tag",
        default="default",
        help=(
            "Model tag/suffix. For lr: 'default' uses chill_lr.joblib, otherwise chill_lr_<tag>.joblib. "
            "For hgb: 'default' uses chill_hgb.joblib, otherwise chill_hgb_<tag>.joblib."
        ),
    )
    ap.add_argument(
        "--model_joblib_tpl",
        default=None,
        help=(
            "Optional format string to override model path selection. "
            "Supports {exp_dir},{n},{h}. Example: {exp_dir}/hgb_models/n{n}_h{h}/chill_hgb_vc55.joblib"
        ),
    )
    ap.add_argument("--B_out", type=int, default=8)
    ap.add_argument("--cruel_beam_width", type=int, default=128)
    ap.add_argument("--cruel_beam_pool", type=int, default=32)
    ap.add_argument("--stage1_mode", default="cruel_topB", choices=["cruel_topB", "cruel_stream"], help="Stage-1 mode for Step F.")
    ap.add_argument(
        "--cruel_topB_exporter",
        default="beam",
        choices=["beam", "bf"],
        help=(
            "When stage1_mode=cruel_topB: exporter to materialize Stage-1 candidates. "
            "beam=export_cruel_candidates.py (fast, heuristic). "
            "bf=export_cruel_candidates_bf.py (torch brute-force scorer; heavier but closer to C&C)."
        ),
    )
    ap.add_argument(
        "--cruel_dim",
        type=int,
        default=None,
        help="Restrict Stage-1 search to top-D indices of Icruel (varcut order). Default: full Icruel.",
    )
    ap.add_argument(
        "--score_mode",
        default="score_centered_min",
        choices=["score_centered_min", "score_uncentered_max"],
        help="Stage-1 score objective (passed to exporter via run_ccc_sweep/check_stepF_preflight).",
    )
    ap.add_argument("--check_every", type=int, default=0, help="When stage1_mode=cruel_stream: Stage-1 check cadence in scoring batches.")
    ap.add_argument("--topK", type=int, default=64, help="When stage1_mode=cruel_stream: maintain/check top-K candidates.")
    ap.add_argument("--stage1_batch_size", type=int, default=256, help="When stage1_mode=cruel_stream: Stage-1 scoring batch size.")
    ap.add_argument("--chill_topL", type=int, default=1, help="How many Stage-2 chill candidates to try in Stage-3.")
    ap.add_argument("--export_cruel_candidates_overwrite", action="store_true", help="Force re-export of cruel candidates")
    ap.add_argument("--export_b_cruel_list", default=None, help="Comma list of b_cruel values for Stage-1 export (merged).")
    ap.add_argument(
        "--export_b_cruel_range",
        default=None,
        help=(
            "Convenience b range like '4-6' (inclusive). "
            "Overrides --export_b_cruel_list and disables --export_b_cruel_list_delta."
        ),
    )
    ap.add_argument("--export_b_cruel_list_delta", type=int, default=0, help="If >0, export b_cruel in [k-d..k+d] around default k.")
    # Brute-force exporter knobs (only used when --cruel_topB_exporter=bf)
    ap.add_argument("--bf_batch_size", type=int, default=2048)
    ap.add_argument("--bf_max_rows", type=int, default=20000)
    ap.add_argument("--bf_q_small", type=int, default=10)
    ap.add_argument("--bf_device", default="cuda:0")
    ap.add_argument("--bf_compile", type=int, default=0)
    ap.add_argument("--bf_max_batches", type=int, default=0)
    ap.add_argument("--bf_max_seconds", type=float, default=0.0)
    ap.add_argument("--stage2_policies", default="lr,shuffle,random,slope,empty")
    ap.add_argument("--stage3_modes", default="off,cool_rank_red")
    ap.add_argument("--seeds", default="all")
    ap.add_argument("--stage2_k_delta", type=int, default=0, help="Forwarded to run_ccc_sweep/run_ccc_one (0 disables).")
    ap.add_argument("--stage2", choices=["topk", "beam"], default="topk", help="Stage-2 candidate generation mode (forwarded).")
    ap.add_argument("--stage2_beam_width", type=int, default=64, help="When --stage2=beam: forwarded to run_ccc_sweep (--stage2_beam_width).")
    ap.add_argument("--stage2_beam_pool", type=int, default=32, help="When --stage2=beam: forwarded to run_ccc_sweep (--stage2_beam_pool).")
    ap.add_argument("--preflight_seed", type=int, default=0)
    ap.add_argument("--skip_preflight", type=int, default=0)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--sweep_prefix", default="stepF")
    ap.add_argument("--only_h", type=int, default=None, help="If set, run only this h (still test groups only).")
    ap.add_argument("--only_group", type=int, default=None, help="If set, run only this test group id.")
    args = ap.parse_args()

    # Convenience: allow '4-6' style b-range input.
    if args.export_b_cruel_range is not None:
        b_list_str = _parse_b_range_to_list_str(args.export_b_cruel_range)
        if b_list_str:
            args.export_b_cruel_list = str(b_list_str)
            args.export_b_cruel_list_delta = 0

    exp_dir = Path(args.exp_dir).expanduser().resolve()
    idx_path = exp_dir / "INDEX.json"
    if not idx_path.exists():
        raise SystemExit(f"Missing INDEX.json at {idx_path}")
    index = _load_json(idx_path)
    fixed = index.get("fixed_params") or {}
    q = int(fixed.get("q"))
    secret_type = str(fixed.get("secret_type"))
    if secret_type != "binary":
        raise SystemExit(f"Step F runner currently assumes binary secrets, got {secret_type!r}")

    # Enforce C&C-style scoring for the bf exporter (uncentered std, maximize).
    # This keeps Step-F runs stable and avoids a confusing runtime failure inside the preflight/exporter.
    effective_score_mode = str(args.score_mode)
    if str(args.stage1_mode) == "cruel_topB" and str(args.cruel_topB_exporter) == "bf":
        if effective_score_mode != "score_uncentered_max":
            print(
                f"[StepF] NOTE: overriding --score_mode={effective_score_mode} -> score_uncentered_max "
                f"because --cruel_topB_exporter=bf is C&C-style."
            )
        effective_score_mode = "score_uncentered_max"

    split = index.get("split") or {}
    test_groups = [int(x) for x in (split.get("test") or [])]
    if not test_groups:
        raise SystemExit("INDEX.json split.test is empty; nothing to run")
    if args.only_group is not None:
        og = int(args.only_group)
        if og not in test_groups:
            raise SystemExit(f"--only_group={og} is not in INDEX.json split.test={test_groups}")
        test_groups = [og]

    grid_items = index.get("grid_items") or []
    nhs: List[Tuple[int, int]] = []
    for gi in grid_items:
        try:
            nhs.append((int(gi["n"]), int(gi["h"])))
        except Exception:
            continue
    nhs = sorted(set(nhs))
    if not nhs:
        raise SystemExit("INDEX.json grid_items missing/empty")
    if args.only_h is not None:
        oh = int(args.only_h)
        nhs = [(n, h) for (n, h) in nhs if int(h) == oh]
        if not nhs:
            raise SystemExit(f"--only_h={oh} did not match any (n,h) in INDEX.json grid_items")

    script_dir = Path(__file__).resolve().parent
    preflight = script_dir / "check_stepF_preflight.py"
    sweep = script_dir / "run_ccc_sweep.py"
    if not preflight.exists():
        raise SystemExit(f"Missing preflight script: {preflight}")
    if not sweep.exists():
        raise SystemExit(f"Missing sweep runner: {sweep}")

    out_root = exp_dir / "ccc_stepF" / f"B{int(args.B_out)}"
    out_root.mkdir(parents=True, exist_ok=True)

    for (n, h) in nhs:
        for g in test_groups:
            group_dir = exp_dir / f"n{n}q{q}_h{h}" / f"group{int(g)}"
            secret_dir = group_dir / f"{secret_type}_secrets_h{h}_{h}"
            if not secret_dir.is_dir():
                raise SystemExit(f"Missing secret_dir for (n={n},h={h},g={g}): {secret_dir}")

            model_tag = str(args.model_tag).strip() if args.model_tag is not None else "default"
            if args.model_joblib_tpl is not None:
                model_joblib = Path(str(args.model_joblib_tpl).format(exp_dir=str(exp_dir), n=int(n), h=int(h))).expanduser().resolve()
            else:
                if str(args.model_kind) == "hgb":
                    models_dir = exp_dir / "hgb_models" / f"n{n}_h{h}"
                    fname = "chill_hgb.joblib" if model_tag in ("default", "") else f"chill_hgb_{model_tag}.joblib"
                else:
                    models_dir = exp_dir / "lr_models" / f"n{n}_h{h}"
                    fname = "chill_lr.joblib" if model_tag in ("default", "") else f"chill_lr_{model_tag}.joblib"
                model_joblib = (models_dir / fname).resolve()
            if not model_joblib.exists():
                raise SystemExit(f"Missing Step-E model for (n={n},h={h}) at {model_joblib}")

            print("")
            print(f"[StepF] (n={n},h={h},test_group={g}) secret_dir={secret_dir}")

            # Preflight
            if not bool(int(args.skip_preflight)):
                pf_cmd = [
                    sys.executable,
                    str(preflight),
                    "--secret_dir",
                    str(secret_dir),
                    "--h",
                    str(int(h)),
                    "--seed",
                    str(int(args.preflight_seed)),
                    "--exp_dir",
                    str(exp_dir),
                    "--model_joblib",
                    str(model_joblib),
                    "--B_out",
                    str(int(args.B_out)),
                    "--cruel_beam_width",
                    str(int(args.cruel_beam_width)),
                    "--cruel_beam_pool",
                    str(int(args.cruel_beam_pool)),
                    "--stage1_mode",
                    str(args.stage1_mode),
                    "--cruel_topB_exporter",
                    str(args.cruel_topB_exporter),
                    "--stage2_policy",
                    "lr",
                    "--stage2",
                    str(args.stage2),
                    "--stage3",
                    "off",
                ]
                d_tag = "full" if args.cruel_dim is None else str(int(args.cruel_dim))
                sm_tag = "centmin" if str(effective_score_mode) == "score_centered_min" else "uncmax"
                exp_tag = str(args.cruel_topB_exporter) if str(args.stage1_mode) == "cruel_topB" else "na"
                b_tag = _btag_for_id(args.export_b_cruel_list, int(args.export_b_cruel_list_delta))
                s2_tag = str(args.stage2)
                s2b_tag = (
                    f"_bw{int(args.stage2_beam_width)}_bp{int(args.stage2_beam_pool)}" if str(args.stage2) == "beam" else ""
                )
                pf_cmd += [
                    "--run_id",
                    f"preflight_m{str(args.model_kind)}-{model_tag}_h{int(h)}_seed{int(args.preflight_seed)}_D{d_tag}_{sm_tag}{'_' + b_tag if b_tag else ''}_kd{int(args.stage2_k_delta)}_s2-{s2_tag}{s2b_tag}_s1exp{exp_tag}",
                ]
                if args.cruel_dim is not None:
                    pf_cmd += ["--cruel_dim", str(int(args.cruel_dim))]
                pf_cmd += ["--score_mode", str(effective_score_mode)]
                pf_cmd += ["--chill_topL", str(int(args.chill_topL))]
                pf_cmd += ["--stage2_k_delta", str(int(args.stage2_k_delta))]
                if str(args.stage2) == "beam":
                    pf_cmd += ["--stage2_beam_width", str(int(args.stage2_beam_width)), "--stage2_beam_pool", str(int(args.stage2_beam_pool))]
                if str(args.stage1_mode) == "cruel_stream":
                    pf_cmd += ["--check_every", str(int(args.check_every))]
                    pf_cmd += ["--topK", str(int(args.topK))]
                    pf_cmd += ["--stage1_batch_size", str(int(args.stage1_batch_size))]
                elif str(args.stage1_mode) == "cruel_topB" and str(args.cruel_topB_exporter) == "bf":
                    pf_cmd += ["--bf_batch_size", str(int(args.bf_batch_size))]
                    pf_cmd += ["--bf_max_rows", str(int(args.bf_max_rows))]
                    pf_cmd += ["--bf_q_small", str(int(args.bf_q_small))]
                    pf_cmd += ["--bf_device", str(args.bf_device)]
                    pf_cmd += ["--bf_compile", str(int(args.bf_compile))]
                    pf_cmd += ["--bf_max_batches", str(int(args.bf_max_batches))]
                    pf_cmd += ["--bf_max_seconds", str(float(args.bf_max_seconds))]
                if bool(args.export_cruel_candidates_overwrite):
                    pf_cmd.append("--export_cruel_candidates_overwrite")
                # Always forward b-range config so preflight uses the same candidate filenames/strategy as the sweep.
                if args.export_b_cruel_list is not None:
                    pf_cmd += ["--export_b_cruel_list", str(args.export_b_cruel_list)]
                if int(args.export_b_cruel_list_delta) > 0:
                    pf_cmd += ["--export_b_cruel_list_delta", str(int(args.export_b_cruel_list_delta))]
                if args.dry_run:
                    pf_cmd.append("--dry_run")
                    print("DRY RUN (preflight):", " ".join(pf_cmd))
                else:
                    subprocess.run(pf_cmd, check=True)

            # Full sweep (test group only)
            d_tag = "full" if args.cruel_dim is None else str(int(args.cruel_dim))
            sm_tag = "centmin" if str(effective_score_mode) == "score_centered_min" else "uncmax"
            b_tag = _btag_for_id(args.export_b_cruel_list, int(args.export_b_cruel_list_delta))
            s2_tag = str(args.stage2)
            s2b_tag = (
                f"_bw{int(args.stage2_beam_width)}_bp{int(args.stage2_beam_pool)}" if str(args.stage2) == "beam" else ""
            )
            base = (
                f"{args.sweep_prefix}_m{str(args.model_kind)}-{model_tag}_n{n}_h{h}_g{int(g)}_B{int(args.B_out)}_D{d_tag}_{sm_tag}"
                f"{'_' + b_tag if b_tag else ''}_kd{int(args.stage2_k_delta)}_s2-{s2_tag}{s2b_tag}"
            )
            if str(args.stage1_mode) == "cruel_stream":
                sweep_id = f"{base}_s1-stream_K{int(args.topK)}_ce{int(args.check_every)}_L{int(args.chill_topL)}"
            else:
                sweep_id = f"{base}_s1-topB_exp{str(args.cruel_topB_exporter)}_L{int(args.chill_topL)}"
            runs_dir = out_root
            sweep_cmd = [
                sys.executable,
                str(sweep),
                "--secret_dir",
                str(secret_dir),
                "--h",
                str(int(h)),
                "--seeds",
                str(args.seeds),
                "--require_exp_dir",
                str(exp_dir),
                "--cruel_guess_modes",
                str(args.stage1_mode),
                "--cruel_topB_exporter",
                str(args.cruel_topB_exporter),
                "--B_out",
                str(int(args.B_out)),
                "--cruel_beam_width",
                str(int(args.cruel_beam_width)),
                "--cruel_beam_pool",
                str(int(args.cruel_beam_pool)),
                "--chill_topL",
                str(int(args.chill_topL)),
                "--stage2",
                str(args.stage2),
                "--stage2_beam_width",
                str(int(args.stage2_beam_width)),
                "--stage2_beam_pool",
                str(int(args.stage2_beam_pool)),
                "--stage2_policies",
                str(args.stage2_policies),
                "--stage2_k_delta",
                str(int(args.stage2_k_delta)),
                "--model_joblib",
                str(model_joblib),
                "--stage3_modes",
                str(args.stage3_modes),
                "--runs_dir",
                str(runs_dir),
                "--sweep_id",
                str(sweep_id),
            ]
            if args.cruel_dim is not None:
                sweep_cmd += ["--cruel_dim", str(int(args.cruel_dim))]
            sweep_cmd += ["--score_mode", str(effective_score_mode)]
            if str(args.stage1_mode) == "cruel_stream":
                sweep_cmd += ["--check_every", str(int(args.check_every))]
                sweep_cmd += ["--topK", str(int(args.topK))]
                sweep_cmd += ["--stage1_batch_size", str(int(args.stage1_batch_size))]
            elif str(args.stage1_mode) == "cruel_topB" and str(args.cruel_topB_exporter) == "bf":
                sweep_cmd += ["--bf_batch_size", str(int(args.bf_batch_size))]
                sweep_cmd += ["--bf_max_rows", str(int(args.bf_max_rows))]
                sweep_cmd += ["--bf_q_small", str(int(args.bf_q_small))]
                sweep_cmd += ["--bf_device", str(args.bf_device)]
                sweep_cmd += ["--bf_compile", str(int(args.bf_compile))]
                sweep_cmd += ["--bf_max_batches", str(int(args.bf_max_batches))]
                sweep_cmd += ["--bf_max_seconds", str(float(args.bf_max_seconds))]
            if bool(args.export_cruel_candidates_overwrite):
                sweep_cmd.append("--export_cruel_candidates_overwrite")
            if args.export_b_cruel_list is not None:
                sweep_cmd += ["--export_b_cruel_list", str(args.export_b_cruel_list)]
            if int(args.export_b_cruel_list_delta) > 0:
                sweep_cmd += ["--export_b_cruel_list_delta", str(int(args.export_b_cruel_list_delta))]
            if args.dry_run:
                sweep_cmd.append("--dry_run")
                print("DRY RUN (sweep):", " ".join(sweep_cmd))
            else:
                t0 = time.perf_counter()
                subprocess.run(sweep_cmd, check=True)
                print(f"[StepF] sweep done in {time.perf_counter() - t0:.2f}s: {runs_dir / sweep_id}")

    print("")
    print(f"Done Step F. Outputs under: {out_root}")


if __name__ == "__main__":
    main()

