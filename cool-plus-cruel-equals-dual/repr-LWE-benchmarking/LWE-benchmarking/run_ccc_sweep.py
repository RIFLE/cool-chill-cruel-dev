#!/usr/bin/env python3
"""
Batch runner for CCC sweeps over secret seeds.

Runs `run_ccc_one.py` for multiple configurations and aggregates success rates.

Success definition:
  - stage3=off: use sanity_scores.score_base_success (std(error)<2*sigma)
  - stage3!=off: use stage3.success_any (best candidate under threshold)

Also reports exact-recovery rates (bit_mode-dependent; see per-run JSON).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def _parse_csv_list(s: Optional[str], *, default: List[str]) -> List[str]:
    if s is None:
        return list(default)
    parts = [p.strip() for p in str(s).split(",")]
    out = [p for p in parts if p]
    return out if out else list(default)


def _safe_config_id(**parts: str) -> str:
    items = [f"{k}-{v}" for k, v in parts.items() if v is not None]
    raw = "__".join(items)
    # keep filesystem-friendly
    return "".join(ch if (ch.isalnum() or ch in "-_=.") else "_" for ch in raw)


def _mean(xs: List[float]) -> Optional[float]:
    return float(sum(xs) / len(xs)) if xs else None


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def _infer_context_from_secret_dir(secret_dir: Path) -> Dict[str, Any]:
    """
    Best-effort parse of (n, q, h, group) from materialized secret_dir path:
      .../runs/<exp_id>/n{n}q{q}_h{h}/group{g}/<secret_type>_secrets_h{h}_{h}
    """
    out: Dict[str, Any] = {"n": None, "q": None, "h_dir": None, "group": None}
    try:
        # group dir name: group{g}
        gd = secret_dir.parent
        if gd.name.startswith("group"):
            out["group"] = int(gd.name.replace("group", ""))
        # nh dir name: n{n}q{q}_h{h}
        nh = gd.parent.name
        if nh.startswith("n") and "_h" in nh and "q" in nh:
            # n{n}q{q}_h{h}
            left, hpart = nh.split("_h", 1)
            out["h_dir"] = int(hpart)
            left = left[1:]  # drop 'n'
            n_str, q_str = left.split("q", 1)
            out["n"] = int(n_str)
            out["q"] = int(q_str)
    except Exception:
        return out
    return out


def _model_tag_from_path(model_joblib: Optional[str]) -> Optional[str]:
    if not model_joblib:
        return None
    name = Path(str(model_joblib)).name.lower()
    if "dropf4" in name:
        return "dropf4"
    if "default" in name or name == "chill_lr.joblib":
        return "default"
    # fallback: stem
    return Path(str(model_joblib)).stem


def _bf_btag(export_b_cruel_list: Optional[str], export_b_cruel_list_delta: int) -> str:
    """
    Short, filename-safe tag for Stage-1 b-range config.
    Prevents accidental reuse of candidates across different b sweeps.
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
            raw = "".join(ch if (ch.isalnum() or ch in "-_=.") else "_" for ch in str(export_b_cruel_list))
            return f"_b{raw}"
    if int(export_b_cruel_list_delta) > 0:
        return f"_bd{int(export_b_cruel_list_delta)}"
    return ""


def _parse_b_range_to_list_str(s: Optional[str]) -> Optional[str]:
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
    # single value
    try:
        int(t)
        return t
    except Exception:
        return t


def _summarize_runs(objs: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not objs:
        return {"n": 0}
    stage3_mode = objs[0].get("stage3", {}).get("mode")
    if stage3_mode == "off":
        succs = [o.get("sanity_scores", {}).get("score_base_success") for o in objs]
        exacts = [o.get("evaluation", {}).get("base_candidate", {}).get("exact_recovery") for o in objs]
        scores = [o.get("sanity_scores", {}).get("score_base_std_error") for o in objs]
        hamm = [o.get("evaluation", {}).get("base_candidate", {}).get("hamming") for o in objs]
    else:
        succs = [o.get("stage3", {}).get("success_any") for o in objs]
        exacts = [o.get("evaluation", {}).get("final_candidate", {}).get("exact_recovery") for o in objs]
        scores = [o.get("stage3", {}).get("best_score_std_error") for o in objs]
        hamm = [o.get("evaluation", {}).get("final_candidate", {}).get("hamming") for o in objs]

    succ_b = [bool(x) for x in succs if isinstance(x, bool)]
    exact_b = [bool(x) for x in exacts if isinstance(x, bool)]
    score_f = [float(x) for x in scores if isinstance(x, (int, float))]
    ham_i = [int(x) for x in hamm if isinstance(x, int)]

    recall_f = []
    hit_f = []
    best_ranks = []
    b_outs = []
    cruel_max_rec = []
    cruel_best_ham = []
    cruel_recall_at_best_rank = []
    cruel_exact_best_rank = []
    true_cruel_rank = []
    best_b_by_hamming = []
    best_b_by_recall = []
    truth_enumerable = []
    for o in objs:
        m = (o.get("stage2", {}) or {}).get("metrics", {}) or {}
        r = m.get("recall_at_b_chill")
        h = m.get("hit_rate_at_b_chill")
        if isinstance(r, (int, float)):
            recall_f.append(float(r))
        if isinstance(h, (int, float)):
            hit_f.append(float(h))
        st1 = (o.get("stage1", {}) or {})
        br = st1.get("best_cruel_rank")
        bo = st1.get("B_out")
        if isinstance(bo, int):
            b_outs.append(int(bo))
        if isinstance(br, int):
            best_ranks.append(int(br))

        st1_eval = (st1.get("cruel_oracle_eval") or {}) if isinstance(st1, dict) else {}
        v = st1_eval.get("max_cruel_recall_over_B")
        if isinstance(v, (int, float)):
            cruel_max_rec.append(float(v))
        v = st1_eval.get("best_cruel_hamming_over_B")
        if isinstance(v, int):
            cruel_best_ham.append(int(v))
        v = st1_eval.get("cruel_recall_at_best_rank")
        if isinstance(v, (int, float)):
            cruel_recall_at_best_rank.append(float(v))
        v = st1_eval.get("exact_cruel_best_rank")
        if isinstance(v, int):
            cruel_exact_best_rank.append(int(v))
            true_cruel_rank.append(int(v))
        v = st1_eval.get("best_b_cruel_by_hamming_over_B")
        if isinstance(v, int):
            best_b_by_hamming.append(int(v))
        v = st1_eval.get("best_b_cruel_by_recall_over_B")
        if isinstance(v, int):
            best_b_by_recall.append(int(v))
        v = st1_eval.get("truth_enumerable_in_b_list")
        if isinstance(v, bool):
            truth_enumerable.append(bool(v))

    max_B = max(b_outs) if b_outs else None
    success_at_B = None
    mean_best_rank = None
    if max_B and max_B > 1:
        grid = [1, 2, 4, 8, 16, 32, 64, 128]
        grid = [b for b in grid if b <= int(max_B)]
        if grid:
            # best_ranks are 1-based ranks of first success; success@B = P(best_rank <= B)
            success_at_B = {}
            for B in grid:
                ok = 0
                for o in objs:
                    br = (o.get("stage1", {}) or {}).get("best_cruel_rank")
                    if isinstance(br, int) and br <= B:
                        ok += 1
                success_at_B[str(B)] = float(ok / len(objs)) if objs else None
    if best_ranks:
        mean_best_rank = float(sum(best_ranks) / len(best_ranks))

    # Stage-1 quality: exact cruel recovery curve and aggregate recall/hamming stats.
    cruel_success_at_k = None
    if max_B and max_B > 1:
        grid = [1, 2, 4, 8, 16, 32, 64]
        grid = [k for k in grid if k <= int(max_B)]
        if grid:
            cruel_success_at_k = {}
            for k in grid:
                ok = 0
                for o in objs:
                    rk = (o.get("stage1", {}) or {}).get("cruel_oracle_eval", {}).get("exact_cruel_best_rank")
                    if isinstance(rk, int) and rk <= k:
                        ok += 1
                cruel_success_at_k[str(k)] = float(ok / len(objs)) if objs else None

    # Stage-1 truth-rank diagnostics (oracle-only; uses exact_cruel_best_rank as "truth rank").
    p_true_cruel_in_topB = None
    mean_true_cruel_rank_in_topB = None
    if objs:
        n_has = 0
        for o in objs:
            rk = (o.get("stage1", {}) or {}).get("cruel_oracle_eval", {}).get("exact_cruel_best_rank")
            if isinstance(rk, int):
                n_has += 1
        p_true_cruel_in_topB = float(n_has / len(objs)) if objs else None
    if true_cruel_rank:
        mean_true_cruel_rank_in_topB = float(sum(true_cruel_rank) / len(true_cruel_rank))

    # Stage-1 (oracle-only): is the true cruel weight even in the enumerated b-list?
    p_truth_enumerable_in_b_list = None
    if truth_enumerable:
        p_truth_enumerable_in_b_list = float(sum(1 for x in truth_enumerable if x) / len(truth_enumerable))

    return {
        "n": int(len(objs)),
        "stage3_mode": stage3_mode,
        "success_rate": float(sum(succ_b) / len(succ_b)) if succ_b else None,
        "exact_rate": float(sum(exact_b) / len(exact_b)) if exact_b else None,
        "mean_score": _mean(score_f),
        "mean_hamming": _mean([float(x) for x in ham_i]) if ham_i else None,
        "mean_stage2_recall_at_b_chill": _mean(recall_f),
        "mean_stage2_hit_rate_at_b_chill": _mean(hit_f),
        "max_B_out": int(max_B) if max_B is not None else None,
        "mean_best_cruel_rank_success": mean_best_rank,
        "success_at_Bcruel": success_at_B,
        # Stage-1 oracle-only quality (cruel recovery)
        "mean_max_cruel_recall_over_B": _mean(cruel_max_rec),
        "mean_best_cruel_hamming_over_B": _mean([float(x) for x in cruel_best_ham]) if cruel_best_ham else None,
        "mean_cruel_recall_at_best_rank": _mean(cruel_recall_at_best_rank),
        "cruel_exact_success_at_k": cruel_success_at_k,
        "p_truth_enumerable_in_b_list": p_truth_enumerable_in_b_list,
        "p_true_cruel_in_topB": p_true_cruel_in_topB,
        "mean_true_cruel_rank_in_topB": mean_true_cruel_rank_in_topB,
        # Aliases for thesis tables / clarity (same values as above keys).
        "mean_true_cruel_hamming_best_over_B": _mean([float(x) for x in cruel_best_ham]) if cruel_best_ham else None,
        "mean_true_cruel_recall_best_over_B": _mean(cruel_max_rec),
        "mean_best_b_cruel_by_hamming_over_B": _mean([float(x) for x in best_b_by_hamming]) if best_b_by_hamming else None,
        "mean_best_b_cruel_by_recall_over_B": _mean([float(x) for x in best_b_by_recall]) if best_b_by_recall else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Sweep CCC over seeds and configurations.")
    ap.add_argument("--secret_dir", required=True)
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--seeds", default="all", help="Comma list of seeds or 'all' (default)")
    ap.add_argument("--runs_dir", default="runs", help="Where run outputs are written (default ./runs)")
    ap.add_argument("--sweep_id", default=None, help="Sweep id (dir under runs_dir). Default UTC timestamp.")
    ap.add_argument(
        "--require_exp_dir",
        default=None,
        help=(
            "If set, refuse to run unless secret_dir (and its sibling train_A/varcut/orig_A) are under this exp_dir. "
            "This enforces 'materialized runs only' provenance (no store/, sample_cache/, preproc_cache/)."
        ),
    )

    ap.add_argument("--stage2", choices=["topk", "beam"], default="topk")
    ap.add_argument("--stage2_policies", default="lr,shuffle,random,slope,empty")
    ap.add_argument("--model_joblib", default=None, help="Required if stage2_policies contains lr or shuffle")
    ap.add_argument(
        "--stage2_k_delta",
        type=int,
        default=0,
        help="Forwarded to run_ccc_one.py: also try chill sizes in [b-d..b+d] and include k=0 (0 disables).",
    )
    ap.add_argument(
        "--stage2_beam_width",
        type=int,
        default=64,
        help="When --stage2=beam: forwarded to run_ccc_one.py as --beam_width (default 64).",
    )
    ap.add_argument(
        "--stage2_beam_pool",
        type=int,
        default=32,
        help="When --stage2=beam: forwarded to run_ccc_one.py as --beam_pool (default 32).",
    )

    ap.add_argument("--stage3_modes", default="off,complete_verify,cool_rank_red")

    ap.add_argument("--cruel_guess_modes", default="oracle", help="Comma list: oracle,zeros,near_miss,from_npy,cruel_topB,cruel_stream")
    ap.add_argument(
        "--cruel_guess_npy",
        default=None,
        help=(
            "Template path for from_npy (may contain {seed} and/or {h}). "
            "If omitted, defaults to <secret_dir>/cruel_guess_h{h}_seed{seed}.npy and will be auto-exported."
        ),
    )
    ap.add_argument("--near_miss_swaps", type=int, default=1)
    ap.add_argument("--near_miss_variant", type=int, default=0)
    ap.add_argument("--export_cruel_overwrite", action="store_true", help="When from_npy: overwrite existing cruel_guess_*.npy")
    ap.add_argument(
        "--cruel_candidates_npz",
        default=None,
        help=(
            "Template path for cruel_topB (may contain {seed}/{h}). "
            "If omitted, defaults to <secret_dir>/cruel_candidates_h{h}_seed{seed}.npz and will be auto-exported."
        ),
    )
    ap.add_argument("--cruel_beam_width", type=int, default=64)
    ap.add_argument("--cruel_beam_pool", type=int, default=32)
    ap.add_argument("--B_out", type=int, default=32)
    ap.add_argument(
        "--cruel_topB_exporter",
        default="beam",
        choices=["beam", "bf"],
        help=(
            "When cruel_topB: which exporter to use for Stage-1 candidates. "
            "beam=export_cruel_candidates.py (fast, heuristic). "
            "bf=export_cruel_candidates_bf.py (torch brute-force scorer; heavier but closer to C&C)."
        ),
    )
    ap.add_argument(
        "--cruel_dim",
        type=int,
        default=None,
        help="When cruel_topB: restrict Stage-1 search to top-D indices of Icruel (varcut order). Default: full Icruel.",
    )
    ap.add_argument(
        "--score_mode",
        default="score_centered_min",
        choices=["score_centered_min", "score_uncentered_max"],
        help="When cruel_topB: Stage-1 score objective passed to export_cruel_candidates.py.",
    )
    ap.add_argument("--check_every", type=int, default=0, help="When cruel_stream: Stage-1 check cadence in scoring batches (0=disabled).")
    ap.add_argument("--topK", type=int, default=64, help="When cruel_stream: maintain/check top-K candidates.")
    ap.add_argument("--stage1_batch_size", type=int, default=256, help="When cruel_stream: Stage-1 scoring batch size.")
    ap.add_argument("--chill_topL", type=int, default=1, help="How many Stage-2 chill candidates to try in Stage-3 (passed to run_ccc_one).")
    ap.add_argument("--cruel_B_use", type=int, default=None, help="Limit number of cruel candidates evaluated (<=B_out)")
    ap.add_argument("--export_cruel_candidates_overwrite", action="store_true", help="When cruel_topB: overwrite existing cruel_candidates_*.npz")
    ap.add_argument("--export_b_cruel_list", default=None, help="When cruel_topB: comma list of b_cruel values (merged into one pool).")
    ap.add_argument(
        "--export_b_cruel_range",
        default=None,
        help=(
            "When cruel_topB: convenience b range like '4-6' (inclusive). "
            "Overrides --export_b_cruel_list and disables --export_b_cruel_list_delta."
        ),
    )
    ap.add_argument("--export_b_cruel_list_delta", type=int, default=0, help="When cruel_topB: use b_cruel range [k-d..k+d] around default k.")
    ap.add_argument(
        "--export_cancel_noncruel_mode",
        default="none",
        choices=["none", "pred_cancel_noncruel"],
        help="When cruel_topB: optional residual cancellation mode for scoring (non-oracle only).",
    )
    ap.add_argument(
        "--export_cancel_noncruel_npy",
        default=None,
        help="When --export_cancel_noncruel_mode=pred_cancel_noncruel: template path to per-seed npy guess (may contain {h}/{seed}).",
    )

    # Stage-1 brute-force exporter knobs (only when --cruel_topB_exporter=bf).
    ap.add_argument("--bf_batch_size", type=int, default=2048, help="When cruel_topB_exporter=bf: torch batch size (#combos per batch).")
    ap.add_argument("--bf_max_rows", type=int, default=20000, help="When cruel_topB_exporter=bf: row subsample size for scoring (0=all).")
    ap.add_argument("--bf_q_small", type=int, default=10, help="When cruel_topB_exporter=bf: score modulus after scaling (0 disables scaling).")
    ap.add_argument("--bf_device", default="cuda:0", help="When cruel_topB_exporter=bf: torch device (e.g. cuda:0 or cpu).")
    ap.add_argument("--bf_compile", type=int, default=0, help="When cruel_topB_exporter=bf: torch.compile brute force kernel (0/1).")
    ap.add_argument("--bf_max_batches", type=int, default=0, help="When cruel_topB_exporter=bf: cap batches per b (0=unlimited).")
    ap.add_argument("--bf_max_seconds", type=float, default=0.0, help="When cruel_topB_exporter=bf: cap seconds per b (0=unlimited).")

    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    # Convenience: allow '4-6' style b-range input.
    if args.export_b_cruel_range is not None:
        b_list_str = _parse_b_range_to_list_str(args.export_b_cruel_range)
        if b_list_str:
            args.export_b_cruel_list = str(b_list_str)
            args.export_b_cruel_list_delta = 0

    script_dir = Path(__file__).resolve().parent
    runner = script_dir / "run_ccc_one.py"
    if not runner.exists():
        raise SystemExit(f"Missing runner script: {runner}")

    stage2_policies = _parse_csv_list(args.stage2_policies, default=["lr"])
    stage3_modes = _parse_csv_list(args.stage3_modes, default=["off"])
    cruel_modes = _parse_csv_list(args.cruel_guess_modes, default=["oracle"])

    sweep_id = args.sweep_id or time.strftime("%Y-%m-%d_%H-%M-%S", time.gmtime())
    runs_root = Path(args.runs_dir).expanduser().resolve()
    sweep_root = runs_root / sweep_id
    sweep_root.mkdir(parents=True, exist_ok=True)

    configs: List[Dict[str, Any]] = []
    export_candidates_elapsed_s: float | None = None
    export_candidates_cmd: List[str] | None = None

    print(f"Sweep id: {sweep_id}")
    print(f"Output dir: {sweep_root}")
    print(f"Seeds: {args.seeds}")
    print("")

    secret_dir_abs = str(Path(args.secret_dir).expanduser().resolve())
    secret_dir_path = Path(secret_dir_abs).resolve()
    ctx = _infer_context_from_secret_dir(secret_dir_path)
    model_tag = _model_tag_from_path(str(args.model_joblib) if args.model_joblib else None)

    # Optional provenance guardrail: materialized runs only.
    if args.require_exp_dir:
        exp_dir = Path(str(args.require_exp_dir)).expanduser().resolve()
        sd = Path(secret_dir_abs).resolve()
        if exp_dir not in sd.parents and sd != exp_dir:
            raise SystemExit(
                f"--require_exp_dir={exp_dir} but --secret_dir={sd} is not under it. "
                "Refusing to run CCC sweep from non-materialized paths."
            )
        # Also forbid common non-provenance roots even if nested weirdly.
        bad_parts = {"store", "sample_cache", "preproc_cache"}
        if any(part in bad_parts for part in sd.parts):
            raise SystemExit(f"Refusing CCC sweep: --secret_dir path contains a forbidden component (store/sample_cache/preproc_cache): {sd}")
        # Require sibling artifacts next to secret_dir.
        sample_dir = sd.parent
        need = [sample_dir / "train_A.npy", sample_dir / "varcut.json", sample_dir / "orig_A.npy"]
        for p in need:
            if not p.exists():
                raise SystemExit(f"--require_exp_dir: missing required materialized file next to secret_dir: {p}")
            if exp_dir not in p.resolve().parents and p.resolve() != exp_dir:
                raise SystemExit(f"--require_exp_dir: required file is not under exp_dir: {p}")

    # If from_npy is requested, ensure guess files exist by running exporter once.
    cruel_guess_template = args.cruel_guess_npy
    if "from_npy" in cruel_modes:
        if cruel_guess_template is None:
            cruel_guess_template = str(Path(secret_dir_abs) / "cruel_guess_h{h}_seed{seed}.npy")
        exporter = script_dir / "export_cruel_guesses.py"
        if not exporter.exists():
            raise SystemExit(f"Missing exporter script: {exporter}")
        export_cmd = [
            sys.executable,
            str(exporter),
            "--secret_dir",
            secret_dir_abs,
            "--h",
            str(int(args.h)),
            "--seeds",
            str(args.seeds),
        ]
        if bool(args.export_cruel_overwrite):
            export_cmd.append("--overwrite")
        if args.dry_run:
            print("DRY RUN (export):", " ".join(export_cmd))
        else:
            t0 = time.perf_counter()
            subprocess.run(export_cmd, check=True)
            export_candidates_elapsed_s = float(time.perf_counter() - t0)
            export_candidates_cmd = [str(x) for x in export_cmd]

    # If cruel_topB is requested, ensure candidate sets exist by running exporter once.
    cruel_candidates_template = args.cruel_candidates_npz
    if "cruel_topB" in cruel_modes:
        out_tag = None
        if cruel_candidates_template is None:
            # Include B_out in filename to prevent B8/B64 collisions.
            d_tag = "full" if args.cruel_dim is None else str(int(args.cruel_dim))
            sm_tag = "centmin" if str(args.score_mode) == "score_centered_min" else "uncmax"
            if str(args.cruel_topB_exporter) == "bf":
                # brute-force exporter: always uncentered-max, full Icruel (no D restriction)
                bf_tag = f"_bfq{int(args.bf_q_small)}_r{int(args.bf_max_rows)}_bs{int(args.bf_batch_size)}{_bf_btag(args.export_b_cruel_list, int(args.export_b_cruel_list_delta))}"
                cruel_candidates_template = str(
                    Path(secret_dir_abs) / f"cruel_candidates_h{{h}}_seed{{seed}}_B{int(args.B_out)}{bf_tag}.npz"
                )
                out_tag = bf_tag
            else:
                cruel_candidates_template = str(
                    Path(secret_dir_abs) / f"cruel_candidates_h{{h}}_seed{{seed}}_B{int(args.B_out)}_D{d_tag}_{sm_tag}.npz"
                )
                out_tag = f"_D{d_tag}_{sm_tag}"

        if str(args.cruel_topB_exporter) == "bf":
            # Guardrails: current bf exporter is fixed to score_uncentered_max and does not support D restriction/cancellation.
            if args.cruel_dim is not None:
                raise SystemExit("--cruel_topB_exporter=bf currently does not support --cruel_dim (must be full Icruel).")
            if str(args.score_mode) != "score_uncentered_max":
                raise SystemExit("--cruel_topB_exporter=bf requires --score_mode=score_uncentered_max (C&C-style).")
            if str(args.export_cancel_noncruel_mode) != "none":
                raise SystemExit("--cruel_topB_exporter=bf does not support --export_cancel_noncruel_mode (use beam exporter).")
            exporter = script_dir / "export_cruel_candidates_bf.py"
            if not exporter.exists():
                raise SystemExit(f"Missing bf exporter script: {exporter}")
            export_cmd = [
                sys.executable,
                str(exporter),
                "--secret_dir",
                secret_dir_abs,
                "--out_dir",
                str(Path(secret_dir_abs)),
                "--h",
                str(int(args.h)),
                "--seeds",
                str(args.seeds),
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
            ]
            if out_tag:
                export_cmd += ["--out_tag", str(out_tag)]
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
            export_cmd = [
                sys.executable,
                str(exporter),
                "--secret_dir",
                secret_dir_abs,
                "--h",
                str(int(args.h)),
                "--seeds",
                str(args.seeds),
                "--B_out",
                str(int(args.B_out)),
                "--cruel_beam_width",
                str(int(args.cruel_beam_width)),
                "--cruel_beam_pool",
                str(int(args.cruel_beam_pool)),
            ]
            # Keep export filename collision-free across D/score_mode via out_tag (when using the default template).
            if out_tag:
                export_cmd += ["--out_tag", str(out_tag)]
            if args.cruel_dim is not None:
                export_cmd += ["--cruel_dim", str(int(args.cruel_dim))]
            export_cmd += ["--score_mode", str(args.score_mode)]
            if args.export_b_cruel_list is not None:
                export_cmd += ["--b_cruel_list", str(args.export_b_cruel_list)]
            if int(args.export_b_cruel_list_delta) > 0:
                export_cmd += ["--b_cruel_list_delta", str(int(args.export_b_cruel_list_delta))]
            if str(args.export_cancel_noncruel_mode) != "none":
                if str(args.export_cancel_noncruel_mode) != "pred_cancel_noncruel":
                    raise SystemExit(f"Unsupported --export_cancel_noncruel_mode={args.export_cancel_noncruel_mode!r}")
                if not args.export_cancel_noncruel_npy:
                    raise SystemExit("--export_cancel_noncruel_mode=pred_cancel_noncruel requires --export_cancel_noncruel_npy")
                export_cmd += ["--cancel_noncruel_mode", "pred_cancel_noncruel", "--cancel_noncruel_npy", str(args.export_cancel_noncruel_npy)]
            if bool(args.export_cruel_candidates_overwrite):
                export_cmd.append("--overwrite")
        if args.dry_run:
            print("DRY RUN (export candidates):", " ".join(export_cmd))
        else:
            t0 = time.perf_counter()
            subprocess.run(export_cmd, check=True)
            export_candidates_elapsed_s = float(time.perf_counter() - t0)
            export_candidates_cmd = [str(x) for x in export_cmd]

    for cruel in cruel_modes:
        for pol in stage2_policies:
            for s3 in stage3_modes:
                if pol in ("lr", "shuffle") and not args.model_joblib:
                    raise SystemExit("--model_joblib is required when sweeping lr/shuffle policies")
                d_tag = "full" if args.cruel_dim is None else str(int(args.cruel_dim))
                sm_tag = "centmin" if str(args.score_mode) == "score_centered_min" else "uncmax"
                l_tag = str(int(args.chill_topL)) if (str(s3) != "off" and int(args.chill_topL) > 0) else None
                kd_tag = str(int(args.stage2_k_delta))
                s2bw_tag = str(int(args.stage2_beam_width)) if str(args.stage2) == "beam" else None
                s2bp_tag = str(int(args.stage2_beam_pool)) if str(args.stage2) == "beam" else None
                cfg_id = _safe_config_id(
                    cruel=cruel,
                    pol=pol,
                    s2=args.stage2,
                    s3=s3,
                    s2bw=s2bw_tag,
                    s2bp=s2bp_tag,
                    B=str(int(args.B_out)) if cruel == "cruel_topB" else None,
                    D=d_tag if cruel in ("cruel_topB", "cruel_stream") else None,
                    sm=sm_tag if cruel in ("cruel_topB", "cruel_stream") else None,
                    s1exp=str(args.cruel_topB_exporter) if cruel == "cruel_topB" else None,
                    K=str(int(args.topK)) if cruel == "cruel_stream" else None,
                    ce=str(int(args.check_every)) if cruel == "cruel_stream" else None,
                    L=l_tag,
                    kd=kd_tag,
                    nm=f"sw{int(args.near_miss_swaps)}v{int(args.near_miss_variant)}" if cruel == "near_miss" else "na",
                )
                cfg_id_full = _safe_config_id(
                    n=str(ctx.get("n")) if ctx.get("n") is not None else None,
                    h=str(int(args.h)),
                    g=str(ctx.get("group")) if ctx.get("group") is not None else None,
                    B=str(int(args.B_out)) if cruel == "cruel_topB" else None,
                    D=d_tag if cruel in ("cruel_topB", "cruel_stream") else None,
                    sm=sm_tag if cruel in ("cruel_topB", "cruel_stream") else None,
                    K=str(int(args.topK)) if cruel == "cruel_stream" else None,
                    ce=str(int(args.check_every)) if cruel == "cruel_stream" else None,
                    L=l_tag,
                    kd=kd_tag,
                    pol=pol,
                    s3=s3,
                    model=model_tag,
                    cruel=cruel,
                    s2=args.stage2,
                    s2bw=s2bw_tag,
                    s2bp=s2bp_tag,
                )
                run_id = f"{sweep_id}/{cfg_id}"
                cmd = [
                    sys.executable,
                    str(runner),
                    "--secret_dir",
                    secret_dir_abs,
                    "--h",
                    str(int(args.h)),
                    "--seed",
                    "0",
                    "--seeds",
                    str(args.seeds),
                    "--stage2",
                    str(args.stage2),
                    "--stage2_policy",
                    str(pol),
                    "--stage2_k_delta",
                    str(int(args.stage2_k_delta)),
                    "--stage3",
                    str(s3),
                    "--cruel_guess",
                    str(cruel),
                    "--runs_dir",
                    str(runs_root),
                    "--run_id",
                    str(run_id),
                ]
                if int(args.chill_topL) > 0:
                    cmd += ["--chill_topL", str(int(args.chill_topL))]
                if str(args.stage2) == "beam":
                    cmd += [
                        "--beam_width",
                        str(int(args.stage2_beam_width)),
                        "--beam_pool",
                        str(int(args.stage2_beam_pool)),
                    ]
                if pol in ("lr", "shuffle"):
                    cmd += ["--model_joblib", str(Path(args.model_joblib).expanduser().resolve())]
                if cruel == "from_npy":
                    cmd += ["--cruel_guess_npy", str(cruel_guess_template)]
                if cruel == "cruel_topB":
                    cmd += ["--cruel_candidates_npz", str(cruel_candidates_template)]
                    if args.cruel_B_use is not None:
                        cmd += ["--cruel_B_use", str(int(args.cruel_B_use))]
                if cruel == "cruel_stream":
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
                if cruel == "near_miss":
                    cmd += ["--near_miss_swaps", str(int(args.near_miss_swaps)), "--near_miss_variant", str(int(args.near_miss_variant))]

                cfg_root = runs_root / run_id
                if args.dry_run:
                    print("DRY RUN:", " ".join(cmd))
                    continue

                t0 = time.perf_counter()
                subprocess.run(cmd, check=True)
                elapsed = time.perf_counter() - t0

                seed_jsons = sorted(cfg_root.glob("seed*/ccc_run.json"))
                objs = [_load_json(p) for p in seed_jsons]
                summ = _summarize_runs(objs)
                summ["elapsed_s"] = float(elapsed)
                # Export time is shared across all configs in this sweep invocation.
                summ["export_candidates_elapsed_s"] = float(export_candidates_elapsed_s) if export_candidates_elapsed_s is not None else None
                summ["config_id"] = cfg_id
                summ["config_id_full"] = cfg_id_full
                summ["run_id"] = run_id
                summ["stage2_policy"] = pol
                summ["stage2_mode"] = args.stage2
                summ["stage2_k_delta"] = int(args.stage2_k_delta)
                summ["stage2_beam_width"] = int(args.stage2_beam_width) if str(args.stage2) == "beam" else None
                summ["stage2_beam_pool"] = int(args.stage2_beam_pool) if str(args.stage2) == "beam" else None
                summ["stage3_mode"] = s3
                summ["cruel_guess_mode"] = cruel
                summ["B_out"] = int(args.B_out) if cruel == "cruel_topB" else None
                summ["model_joblib"] = str(Path(args.model_joblib).expanduser().resolve()) if args.model_joblib else None
                summ["model_tag"] = model_tag
                summ["context"] = ctx
                configs.append(summ)

                print(
                    f"{cfg_id} | n={summ['n']} | success={summ['success_rate']} | exact={summ['exact_rate']} | "
                    f"mean_score={summ['mean_score']} | mean_recall={summ['mean_stage2_recall_at_b_chill']} | {elapsed:.2f}s"
                )

    out = {
        "sweep_id": sweep_id,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "secret_dir": str(Path(args.secret_dir).expanduser().resolve()),
        "h": int(args.h),
        "seeds": str(args.seeds),
        "require_exp_dir": str(Path(args.require_exp_dir).expanduser().resolve()) if args.require_exp_dir else None,
        "B_out": int(args.B_out) if "cruel_topB" in cruel_modes else None,
        "context": ctx,
        "model_joblib": str(Path(args.model_joblib).expanduser().resolve()) if args.model_joblib else None,
        "model_tag": model_tag,
        "benchmark_config": {
            "cruel_guess_modes": str(args.cruel_guess_modes),
            "cruel_topB_exporter": str(args.cruel_topB_exporter),
            "score_mode": str(args.score_mode),
            "cruel_dim": int(args.cruel_dim) if args.cruel_dim is not None else None,
            "topK": int(args.topK),
            "check_every": int(args.check_every),
            "stage1_batch_size": int(args.stage1_batch_size),
            "B_out_param": int(args.B_out),
            "export_b_cruel_list": str(args.export_b_cruel_list) if args.export_b_cruel_list is not None else None,
            "export_b_cruel_list_delta": int(args.export_b_cruel_list_delta),
            "bf_batch_size": int(args.bf_batch_size),
            "bf_max_rows": int(args.bf_max_rows),
            "bf_q_small": int(args.bf_q_small),
            "bf_device": str(args.bf_device),
            "bf_compile": int(args.bf_compile),
            "bf_max_batches": int(args.bf_max_batches),
            "bf_max_seconds": float(args.bf_max_seconds),
            "stage2_policies": str(args.stage2_policies),
            "stage2_mode": str(args.stage2),
            "stage2_k_delta": int(args.stage2_k_delta),
            "stage2_beam_width": int(args.stage2_beam_width) if str(args.stage2) == "beam" else None,
            "stage2_beam_pool": int(args.stage2_beam_pool) if str(args.stage2) == "beam" else None,
            "stage3_modes": str(args.stage3_modes),
            "chill_topL": int(args.chill_topL),
            "cruel_B_use": int(args.cruel_B_use) if args.cruel_B_use is not None else None,
        },
        "export_candidates": {
            "elapsed_s": float(export_candidates_elapsed_s) if export_candidates_elapsed_s is not None else None,
            "cmd": export_candidates_cmd,
            "note": (
                "export_candidates.elapsed_s is the wall time to export candidates once for this sweep run. "
                "If you run multiple configs (policies/stage3) in one sweep, this cost is shared."
            ),
        },
        "configs": configs,
    }
    out_path = sweep_root / "ccc_sweep_summary.json"
    out_path.write_text(json.dumps(out, indent=2))
    print("")
    print(f"Wrote summary: {out_path}")

    # Also write a thesis-friendly CSV (one row per config).
    csv_path = sweep_root / "ccc_sweep_summary.csv"
    # fixed keys we care about
    curve_keys = [1, 2, 4, 8, 16, 32, 64]
    fieldnames = [
        "sweep_id",
        "n",
        "h",
        "test_group",
        "model_tag",
        "model_joblib",
        "config_id",
        "config_id_full",
        "stage2_policy",
        "stage2_mode",
        "stage2_k_delta",
        "stage2_beam_width",
        "stage2_beam_pool",
        "stage3_mode",
        "cruel_guess_mode",
        "B_out",
        "success_rate",
        "exact_rate",
        "mean_score",
        "mean_hamming",
        "mean_stage2_recall_at_b_chill",
        "mean_stage2_hit_rate_at_b_chill",
        # Stage-1 quality aggregates
        "mean_max_cruel_recall_over_B",
        "mean_best_cruel_hamming_over_B",
        "mean_cruel_recall_at_best_rank",
        "p_truth_enumerable_in_b_list",
        "p_true_cruel_in_topB",
        "mean_true_cruel_rank_in_topB",
        "mean_true_cruel_hamming_best_over_B",
        "mean_true_cruel_recall_best_over_B",
        "mean_best_b_cruel_by_hamming_over_B",
        "mean_best_b_cruel_by_recall_over_B",
        "export_candidates_elapsed_s",
        # Curves (flattened)
        *[f"cruel_exact_success_at_k_{k}" for k in curve_keys],
        *[f"success_at_Bcruel_{k}" for k in curve_keys],
        # Extra provenance
        "max_B_out",
        "mean_best_cruel_rank_success",
        "elapsed_s",
        "run_id",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for c in configs:
            row: Dict[str, Any] = {}
            for k in fieldnames:
                row[k] = None
            row["sweep_id"] = sweep_id
            row["n"] = (c.get("context") or {}).get("n")
            row["h"] = int(args.h)
            row["test_group"] = (c.get("context") or {}).get("group")
            row["model_tag"] = c.get("model_tag")
            row["model_joblib"] = c.get("model_joblib")
            row["config_id"] = c.get("config_id")
            row["config_id_full"] = c.get("config_id_full")
            row["stage2_policy"] = c.get("stage2_policy")
            row["stage2_mode"] = c.get("stage2_mode")
            row["stage2_k_delta"] = c.get("stage2_k_delta")
            row["stage2_beam_width"] = c.get("stage2_beam_width")
            row["stage2_beam_pool"] = c.get("stage2_beam_pool")
            row["stage3_mode"] = c.get("stage3_mode")
            row["cruel_guess_mode"] = c.get("cruel_guess_mode")
            row["B_out"] = c.get("B_out")
            row["success_rate"] = c.get("success_rate")
            row["exact_rate"] = c.get("exact_rate")
            row["mean_score"] = c.get("mean_score")
            row["mean_hamming"] = c.get("mean_hamming")
            row["mean_stage2_recall_at_b_chill"] = c.get("mean_stage2_recall_at_b_chill")
            row["mean_stage2_hit_rate_at_b_chill"] = c.get("mean_stage2_hit_rate_at_b_chill")
            row["mean_max_cruel_recall_over_B"] = c.get("mean_max_cruel_recall_over_B")
            row["mean_best_cruel_hamming_over_B"] = c.get("mean_best_cruel_hamming_over_B")
            row["mean_cruel_recall_at_best_rank"] = c.get("mean_cruel_recall_at_best_rank")
            row["p_truth_enumerable_in_b_list"] = c.get("p_truth_enumerable_in_b_list")
            row["p_true_cruel_in_topB"] = c.get("p_true_cruel_in_topB")
            row["mean_true_cruel_rank_in_topB"] = c.get("mean_true_cruel_rank_in_topB")
            row["mean_true_cruel_hamming_best_over_B"] = c.get("mean_true_cruel_hamming_best_over_B")
            row["mean_true_cruel_recall_best_over_B"] = c.get("mean_true_cruel_recall_best_over_B")
            row["mean_best_b_cruel_by_hamming_over_B"] = c.get("mean_best_b_cruel_by_hamming_over_B")
            row["mean_best_b_cruel_by_recall_over_B"] = c.get("mean_best_b_cruel_by_recall_over_B")
            row["export_candidates_elapsed_s"] = c.get("export_candidates_elapsed_s")
            row["max_B_out"] = c.get("max_B_out")
            row["mean_best_cruel_rank_success"] = c.get("mean_best_cruel_rank_success")
            row["elapsed_s"] = c.get("elapsed_s")
            row["run_id"] = c.get("run_id")

            curve1 = c.get("cruel_exact_success_at_k") or {}
            curve2 = c.get("success_at_Bcruel") or {}
            for k in curve_keys:
                row[f"cruel_exact_success_at_k_{k}"] = curve1.get(str(k))
                row[f"success_at_Bcruel_{k}"] = curve2.get(str(k))
            w.writerow(row)

    print(f"Wrote CSV: {csv_path}")


if __name__ == "__main__":
    main()


