#!/usr/bin/env python3
"""
Step F preflight: run ONE CCC instance and assert thesis-critical sanity.

Checks:
  - sanity_scores.score_true_std_error is finite, approx sigma, and < 2*sigma
  - all paths in output JSON are under exp_dir (materialized runs only)
  - prints b_chill and chill pos_rate (n_pos_in_chill / |Ichill|)

This is intended as a cheap "before sweeping everything" guardrail.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def _is_within(root: Path, p: Path) -> bool:
    try:
        p = p.resolve()
        root = root.resolve()
        return p == root or root in p.parents
    except Exception:
        return False


def _bf_btag(export_b_cruel_list: object, export_b_cruel_list_delta: int) -> str:
    """
    Build a short, filename-safe tag for the Stage-1 b-range config.
    This prevents accidental reuse of candidates across different b sweeps.
    """
    if export_b_cruel_list is not None:
        try:
            parts = [p.strip() for p in str(export_b_cruel_list).split(",") if p.strip()]
            vals = sorted(set(int(x) for x in parts))
            if not vals:
                return ""
            if len(vals) == 1:
                return f"_b{vals[0]}"
            contiguous = vals == list(range(vals[0], vals[-1] + 1))
            return f"_b{vals[0]}-{vals[-1]}" if contiguous else f"_b{vals[0]}-{vals[-1]}_n{len(vals)}"
        except Exception:
            # fallback: sanitize raw string
            raw = "".join(ch if (ch.isalnum() or ch in "-_=.") else "_" for ch in str(export_b_cruel_list))
            return f"_b{raw}"
    if int(export_b_cruel_list_delta) > 0:
        return f"_bd{int(export_b_cruel_list_delta)}"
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
    ap = argparse.ArgumentParser(description="Step F preflight: single CCC run + provenance checks.")
    ap.add_argument("--secret_dir", required=True, help="Materialized secret_dir under runs/<exp_id>/.../group*/")
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exp_dir", required=True, help="runs/<exp_id> root (materialized)")
    ap.add_argument("--model_joblib", required=True, help="Step E model for stage2_policy=lr")
    ap.add_argument("--B_out", type=int, default=8)
    ap.add_argument("--cruel_beam_width", type=int, default=128)
    ap.add_argument("--cruel_beam_pool", type=int, default=32)
    ap.add_argument("--stage1_mode", default="cruel_topB", choices=["cruel_topB", "cruel_stream"], help="Stage-1 mode for preflight.")
    ap.add_argument(
        "--cruel_topB_exporter",
        default="beam",
        choices=["beam", "bf"],
        help=(
            "When stage1_mode=cruel_topB: exporter to materialize cruel candidates. "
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
        help="Stage-1 score objective passed to export_cruel_candidates.py.",
    )
    ap.add_argument("--check_every", type=int, default=0, help="When stage1_mode=cruel_stream: check cadence in Stage-1 scoring batches (0=disabled).")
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
    ap.add_argument("--bf_batch_size", type=int, default=2048, help="When cruel_topB_exporter=bf: torch batch size (#combos per batch).")
    ap.add_argument("--bf_max_rows", type=int, default=20000, help="When cruel_topB_exporter=bf: row subsample size for scoring (0=all).")
    ap.add_argument("--bf_q_small", type=int, default=10, help="When cruel_topB_exporter=bf: score modulus after scaling (0 disables scaling).")
    ap.add_argument("--bf_device", default="cuda:0", help="When cruel_topB_exporter=bf: torch device (e.g. cuda:0 or cpu).")
    ap.add_argument("--bf_compile", type=int, default=0, help="When cruel_topB_exporter=bf: torch.compile brute force kernel (0/1).")
    ap.add_argument("--bf_max_batches", type=int, default=0, help="When cruel_topB_exporter=bf: cap batches per b (0=unlimited).")
    ap.add_argument("--bf_max_seconds", type=float, default=0.0, help="When cruel_topB_exporter=bf: cap seconds per b (0=unlimited).")
    ap.add_argument("--stage2_policy", default="lr", choices=["lr", "shuffle", "random", "slope", "empty"])
    ap.add_argument("--stage2", choices=["topk", "beam"], default="topk", help="Stage-2 candidate generation mode (forwarded to run_ccc_one.py).")
    ap.add_argument("--stage3", default="off", choices=["off", "cool_rank_red", "complete_verify", "cc_greedy_qsmall", "cc_linear_qsmall"])
    ap.add_argument("--stage2_k_delta", type=int, default=0, help="Forwarded to run_ccc_one.py (0 disables).")
    ap.add_argument("--stage2_beam_width", type=int, default=64, help="When --stage2=beam: forwarded to run_ccc_one.py as --beam_width.")
    ap.add_argument("--stage2_beam_pool", type=int, default=32, help="When --stage2=beam: forwarded to run_ccc_one.py as --beam_pool.")
    ap.add_argument("--cc_q_small", type=int, default=10, help="When --stage3=cc_greedy_qsmall: small modulus (default 10).")
    ap.add_argument("--cc_max_rows", type=int, default=20000, help="When --stage3=cc_greedy_qsmall: row subsample size (0=all).")
    ap.add_argument("--sigma_tol", type=float, default=1.0, help="Require |score_true_std_error - sigma| <= tol")
    ap.add_argument("--runs_subdir", default="ccc_stepF_preflight", help="Subdir under exp_dir to write run outputs")
    ap.add_argument("--run_id", default=None, help="Run id subdir (default: preflight_h{h}_seed{seed})")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    # Convenience: allow '4-6' style b-range input.
    if args.export_b_cruel_range is not None:
        b_list_str = _parse_b_range_to_list_str(args.export_b_cruel_range)
        if b_list_str:
            args.export_b_cruel_list = str(b_list_str)
            args.export_b_cruel_list_delta = 0

    exp_dir = Path(args.exp_dir).expanduser().resolve()
    secret_dir = Path(args.secret_dir).expanduser().resolve()
    if not exp_dir.is_dir():
        raise SystemExit(f"--exp_dir not found: {exp_dir}")
    if not secret_dir.is_dir():
        raise SystemExit(f"--secret_dir not found: {secret_dir}")

    # Refuse non-materialized paths
    bad_parts = {"store", "sample_cache", "preproc_cache"}
    if any(part in bad_parts for part in secret_dir.parts):
        raise SystemExit(f"Refusing preflight: --secret_dir contains forbidden component (store/sample_cache/preproc_cache): {secret_dir}")
    if not _is_within(exp_dir, secret_dir):
        raise SystemExit(f"Refusing preflight: --secret_dir is not under --exp_dir ({secret_dir} not under {exp_dir})")

    # Require sibling artifacts
    sample_dir = secret_dir.parent
    need = [sample_dir / "train_A.npy", sample_dir / "varcut.json", sample_dir / "orig_A.npy"]
    for p in need:
        if not p.exists():
            raise SystemExit(f"Missing required file next to secret_dir: {p}")
        if not _is_within(exp_dir, p):
            raise SystemExit(f"Required file is not under exp_dir: {p}")

    # Ensure cruel candidates exist for this seed (only for stage1_mode=cruel_topB)
    script_dir = Path(__file__).resolve().parent
    d_tag = "full" if args.cruel_dim is None else str(int(args.cruel_dim))
    sm_tag = "centmin" if str(args.score_mode) == "score_centered_min" else "uncmax"
    if str(args.stage1_mode) == "cruel_topB":
        if str(args.cruel_topB_exporter) == "bf":
            # Current bf exporter is fixed to score_uncentered_max on full Icruel.
            if args.cruel_dim is not None:
                raise SystemExit("--cruel_topB_exporter=bf currently does not support --cruel_dim (must be full Icruel).")
            if str(args.score_mode) != "score_uncentered_max":
                raise SystemExit("--cruel_topB_exporter=bf requires --score_mode=score_uncentered_max (C&C-style).")
            exporter = script_dir / "export_cruel_candidates_bf.py"
            if not exporter.exists():
                raise SystemExit(f"Missing bf exporter script: {exporter}")
            out_tag = f"_bfq{int(args.bf_q_small)}_r{int(args.bf_max_rows)}_bs{int(args.bf_batch_size)}{_bf_btag(args.export_b_cruel_list, int(args.export_b_cruel_list_delta))}"
            export_cmd = [
                sys.executable,
                str(exporter),
                "--secret_dir",
                str(secret_dir),
                "--out_dir",
                str(secret_dir),
                "--h",
                str(int(args.h)),
                "--seeds",
                str(int(args.seed)),
                "--B_out",
                str(int(args.B_out)),
                "--batch_size",
                str(int(args.bf_batch_size)),
                "--max_rows",
                str(int(args.bf_max_rows)),
                "--q_small",
                str(int(args.bf_q_small)),
                "--device",
                str(args.bf_device),
                "--compile_bf",
                str(int(args.bf_compile)),
                "--out_tag",
                str(out_tag),
            ]
            if args.export_b_cruel_list is not None:
                export_cmd += ["--b_cruel_list", str(args.export_b_cruel_list)]
            if int(args.export_b_cruel_list_delta) > 0:
                export_cmd += ["--b_cruel_delta", str(int(args.export_b_cruel_list_delta))]
            if int(args.bf_max_batches) > 0:
                export_cmd += ["--max_batches", str(int(args.bf_max_batches))]
            if float(args.bf_max_seconds) > 0.0:
                export_cmd += ["--max_seconds", str(float(args.bf_max_seconds))]
            if bool(args.export_cruel_candidates_overwrite):
                export_cmd.append("--overwrite")
        else:
            exporter = script_dir / "export_cruel_candidates.py"
            if not exporter.exists():
                raise SystemExit(f"Missing exporter script: {exporter}")
            out_tag = f"_D{d_tag}_{sm_tag}"
            export_cmd = [
                sys.executable,
                str(exporter),
                "--secret_dir",
                str(secret_dir),
                "--h",
                str(int(args.h)),
                "--seeds",
                str(int(args.seed)),
                "--B_out",
                str(int(args.B_out)),
                "--cruel_beam_width",
                str(int(args.cruel_beam_width)),
                "--cruel_beam_pool",
                str(int(args.cruel_beam_pool)),
                "--out_tag",
                str(out_tag),
                "--score_mode",
                str(args.score_mode),
            ]
            if args.cruel_dim is not None:
                export_cmd += ["--cruel_dim", str(int(args.cruel_dim))]
            if bool(args.export_cruel_candidates_overwrite):
                export_cmd.append("--overwrite")
            if args.export_b_cruel_list is not None:
                export_cmd += ["--b_cruel_list", str(args.export_b_cruel_list)]
            if int(args.export_b_cruel_list_delta) > 0:
                export_cmd += ["--b_cruel_list_delta", str(int(args.export_b_cruel_list_delta))]
        if args.dry_run:
            print("DRY RUN (export candidates):", " ".join(export_cmd))
        else:
            subprocess.run(export_cmd, check=True)

    # Run CCC once
    runner = script_dir / "run_ccc_one.py"
    if not runner.exists():
        raise SystemExit(f"Missing runner: {runner}")

    runs_root = exp_dir / str(args.runs_subdir)
    runs_root.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or f"preflight_h{int(args.h)}_seed{int(args.seed)}"

    cmd = [
        sys.executable,
        str(runner),
        "--secret_dir",
        str(secret_dir),
        "--h",
        str(int(args.h)),
        "--seed",
        str(int(args.seed)),
        "--seeds",
        str(int(args.seed)),
        "--stage2",
        str(args.stage2),
        "--stage2_policy",
        str(args.stage2_policy),
        "--stage2_k_delta",
        str(int(args.stage2_k_delta)),
        "--stage3",
        str(args.stage3),
        "--cruel_guess",
        str(args.stage1_mode),
        "--model_joblib",
        str(Path(args.model_joblib).expanduser().resolve()),
        "--runs_dir",
        str(runs_root),
        "--run_id",
        str(run_id),
    ]
    if str(args.stage3) == "cc_greedy_qsmall":
        cmd += ["--cc_q_small", str(int(args.cc_q_small))]
        cmd += ["--cc_max_rows", str(int(args.cc_max_rows))]
    if int(args.chill_topL) > 0:
        cmd += ["--chill_topL", str(int(args.chill_topL))]
    if str(args.stage2) == "beam":
        cmd += ["--beam_width", str(int(args.stage2_beam_width)), "--beam_pool", str(int(args.stage2_beam_pool))]
    if str(args.stage1_mode) == "cruel_topB":
        if str(args.cruel_topB_exporter) == "bf":
            bf_tag = f"_bfq{int(args.bf_q_small)}_r{int(args.bf_max_rows)}_bs{int(args.bf_batch_size)}{_bf_btag(args.export_b_cruel_list, int(args.export_b_cruel_list_delta))}"
            cmd += ["--cruel_candidates_npz", str(secret_dir / f"cruel_candidates_h{{h}}_seed{{seed}}_B{int(args.B_out)}{bf_tag}.npz")]
        else:
            cmd += ["--cruel_candidates_npz", str(secret_dir / f"cruel_candidates_h{{h}}_seed{{seed}}_B{int(args.B_out)}_D{d_tag}_{sm_tag}.npz")]
    else:
        if args.cruel_dim is not None:
            cmd += ["--cruel_dim", str(int(args.cruel_dim))]
        cmd += ["--score_mode", str(args.score_mode)]
        cmd += ["--check_every", str(int(args.check_every))]
        cmd += ["--topK", str(int(args.topK))]
        cmd += ["--stage1_batch_size", str(int(args.stage1_batch_size))]
        if args.export_b_cruel_list is not None:
            cmd += ["--cruel_b_list", str(args.export_b_cruel_list)]
        if int(args.export_b_cruel_list_delta) > 0:
            cmd += ["--cruel_b_delta", str(int(args.export_b_cruel_list_delta))]
    if args.dry_run:
        print("DRY RUN (ccc):", " ".join(cmd))
        return

    subprocess.run(cmd, check=True)

    out_path = runs_root / run_id / f"seed{int(args.seed)}" / "ccc_run.json"
    if not out_path.exists():
        raise SystemExit(f"Expected CCC output missing: {out_path}")
    out = _load_json(out_path)

    sigma = float(out.get("instance", {}).get("sigma", float("nan")))
    score_true = float(out.get("sanity_scores", {}).get("score_true_std_error", float("nan")))
    ok_success = bool(out.get("sanity_scores", {}).get("score_true_success")) if (sigma == sigma) else None
    if not (score_true == score_true) or not (sigma == sigma):
        raise SystemExit(f"Preflight failed: non-finite sigma/score_true (sigma={sigma}, score_true={score_true})")
    if not (score_true < 2.0 * sigma):
        raise SystemExit(f"Preflight failed: score_true_std_error={score_true:.4f} not < 2*sigma={2.0*sigma:.4f}")
    if abs(score_true - sigma) > float(args.sigma_tol):
        raise SystemExit(f"Preflight failed: |score_true-sigma|={abs(score_true-sigma):.4f} > tol={args.sigma_tol}")

    # Path provenance: all paths must be under exp_dir
    paths = out.get("paths", {}) or {}
    bad: List[str] = []
    for k, v in sorted(paths.items()):
        if not v:
            continue
        p = Path(str(v)).expanduser()
        if not p.is_absolute():
            p = (out_path.parent / p).resolve()
        if not _is_within(exp_dir, p):
            bad.append(f"{k}={p}")
    if bad:
        raise SystemExit("Preflight failed: output paths not under exp_dir:\n- " + "\n- ".join(bad))

    # Print chill stats
    Ichill = out.get("varcut", {}).get("Ichill") or []
    n_pos = int(out.get("stage2", {}).get("metrics", {}).get("n_pos_in_chill") or 0)
    b_chill = int(out.get("stage2", {}).get("b_chill") or 0)
    pos_rate = (float(n_pos) / float(len(Ichill))) if Ichill else None

    print("")
    print("OK preflight:")
    print(f"- score_true_std_error={score_true:.4f} (sigma={sigma:.4f}, 2*sigma={2.0*sigma:.4f})")
    print(f"- b_chill={b_chill} | n_pos_in_chill={n_pos} | |Ichill|={len(Ichill)} | pos_rate_chill={pos_rate}")
    print(f"- model_joblib_used={paths.get('model_joblib')}")
    print(f"- all input paths under exp_dir={exp_dir}")
    print(f"- output: {out_path}")


if __name__ == "__main__":
    main()

