#!/usr/bin/env python3
"""
Step E (model upgrade): Train a HistGradientBoostingClassifier Chill model per (n,h),
split by group (leakage-safe).

This is the highest-ROI "stronger than LR" baseline for tabular features:
it captures non-linear interactions and is fast to train/infer.

Inputs:
  - runs/<exp_id>/INDEX.json
  - a TrainChill index jsonl (default: runs/<exp_id>/TRAINCHILL_INDEX.jsonl)

Outputs:
  - hgb_metrics_split_<tag>.json/.csv (under exp_dir)
  - hgb_models/n{n}_h{h}/chill_hgb{_tag}.joblib (model artifact for run_ccc_one.py)
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def _read_trainchill_index_jsonl(path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any] | None]:
    entries: List[Dict[str, Any]] = []
    meta: Dict[str, Any] | None = None
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if isinstance(obj, dict) and obj.get("_meta"):
            meta = obj
            continue
        entries.append(obj)
    return entries, meta


def ece_score(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = y.astype(int)
    p = p.astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if int(mask.sum()) == 0:
            continue
        acc = float(y[mask].mean())
        conf = float(p[mask].mean())
        ece += abs(acc - conf) * (mask.sum() / len(p))
    return float(ece)


@dataclass
class Instance:
    n: int
    h: int
    group: int
    seed: int
    instance_group_id: str
    meta: Dict[str, Any]
    X: np.ndarray
    y: np.ndarray
    w: np.ndarray


def _load_instance(entry: Dict[str, Any]) -> Instance:
    n = int(entry["n"])
    h = int(entry["h"])
    group = int(entry["group"])
    seed = int(entry["seed"])
    ig = str(entry.get("instance_group_id"))
    p = entry["paths"]
    meta_path = Path(str(p["trainchill_json"])).expanduser().resolve()
    npz_path = Path(str(p["trainchill_npz"])).expanduser().resolve()
    meta = _load_json(meta_path)
    data = np.load(npz_path)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int8)
    w = data["w"].astype(np.float32)
    return Instance(n=n, h=h, group=group, seed=seed, instance_group_id=ig, meta=meta, X=X, y=y, w=w)


def _stack(insts: List[Instance]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not insts:
        return np.zeros((0, 1), dtype=np.float32), np.zeros((0,), dtype=np.int8), np.ones((0,), dtype=np.float32)
    X = np.concatenate([i.X for i in insts], axis=0)
    y = np.concatenate([i.y for i in insts], axis=0)
    w = np.concatenate([i.w for i in insts], axis=0)
    return X, y, w


def _b_chill_from_meta(meta: Dict[str, Any]) -> Optional[int]:
    vc = meta.get("varcut", {}) or {}
    Ichill = vc.get("Ichill") or []
    Icool = vc.get("Icool") or []
    if not Ichill:
        return None
    ds = meta.get("dataset", {}) or {}
    h_rem = ds.get("h_rem_guess")
    if h_rem is None:
        return None
    h_rem = int(h_rem)
    denom = int(len(Ichill) + len(Icool))
    if denom <= 0:
        return None
    b_chill = int(round(h_rem * (len(Ichill) / denom)))
    b_chill = max(0, min(b_chill, len(Ichill)))
    return int(b_chill)


def _topk_recall_b_chill(ins: Instance, p: np.ndarray) -> Tuple[Optional[float], Optional[int]]:
    b_chill = _b_chill_from_meta(ins.meta)
    if b_chill is None or b_chill <= 0:
        return None, b_chill
    y = ins.y.astype(int)
    n_pos = int(y.sum())
    if n_pos <= 0:
        return None, b_chill
    idx = np.argsort(-p)[:b_chill]
    tp = int(y[idx].sum())
    return float(tp / n_pos), b_chill


def _mean_median_min_max(xs: List[int]) -> Dict[str, Any]:
    if not xs:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    arr = np.asarray(xs, dtype=float)
    return {
        "n": int(len(xs)),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "min": int(np.min(arr)),
        "max": int(np.max(arr)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Step E: HistGradientBoosting training by group split for TrainChill exports.")
    ap.add_argument("--exp_dir", required=True, help="Path to runs/<exp_id>")
    ap.add_argument(
        "--trainchill_index",
        default=None,
        help="Path to TRAINCHILL_INDEX.jsonl to consume (default: <exp_dir>/TRAINCHILL_INDEX.jsonl).",
    )
    ap.add_argument("--seed", type=int, default=0, help="RNG seed (repro only; split is fixed)")
    ap.add_argument("--drop_f4", type=int, default=0, help="If 1, drop all f4_* features (ablation)")
    ap.add_argument("--tag", default=None, help="Output tag (default: 'default' or 'dropf4')")
    # HGB hyperparams (small, stable defaults)
    ap.add_argument("--max_iter", type=int, default=200, help="HGB max_iter")
    ap.add_argument("--learning_rate", type=float, default=0.1, help="HGB learning_rate")
    ap.add_argument("--max_depth", type=int, default=3, help="HGB max_depth")
    ap.add_argument("--max_leaf_nodes", type=int, default=31, help="HGB max_leaf_nodes")
    ap.add_argument("--min_samples_leaf", type=int, default=20, help="HGB min_samples_leaf")
    ap.add_argument("--l2_regularization", type=float, default=0.0, help="HGB l2_regularization")
    ap.add_argument("--only_h", type=int, default=None, help="If set, train only this h")
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir).expanduser().resolve()
    idx_path = exp_dir / "INDEX.json"
    tch_path = (
        Path(str(args.trainchill_index)).expanduser().resolve()
        if args.trainchill_index is not None
        else (exp_dir / "TRAINCHILL_INDEX.jsonl")
    )
    if not idx_path.exists():
        raise SystemExit(f"Missing INDEX.json at {idx_path}")
    if not tch_path.exists():
        raise SystemExit(f"Missing TrainChill index at {tch_path} (run Step D exporter first)")

    stepC = _load_json(idx_path)
    split = stepC.get("split") or {}
    train_groups = set(int(x) for x in (split.get("train") or []))
    val_groups = set(int(x) for x in (split.get("val") or []))
    test_groups = set(int(x) for x in (split.get("test") or []))
    if (train_groups & val_groups) or (train_groups & test_groups) or (val_groups & test_groups):
        raise SystemExit(f"Split groups overlap in INDEX.json: {split}")

    entries, tch_meta = _read_trainchill_index_jsonl(tch_path)
    if not entries:
        raise SystemExit(f"No entries in {tch_path}")

    # group entries by (n,h)
    by_nh: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    for e in entries:
        n = int(e["n"])
        h = int(e["h"])
        if args.only_h is not None and int(h) != int(args.only_h):
            continue
        by_nh.setdefault((n, h), []).append(e)
    if not by_nh:
        raise SystemExit("No (n,h) entries selected from TrainChill index (check --only_h)")

    # Lazy imports (so script can print a clean message if sklearn missing)
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.metrics import log_loss, roc_auc_score
        import joblib
    except Exception as exc:
        raise SystemExit(f"Missing dependency for Step E HGB: {exc}\nInstall: pip install -U scikit-learn joblib")

    tag = str(args.tag).strip() if args.tag is not None else ("dropf4" if int(args.drop_f4) == 1 else "default")

    models_root = exp_dir / "hgb_models"
    models_root.mkdir(parents=True, exist_ok=True)

    out_rows: List[Dict[str, Any]] = []
    started = time.time()

    for (n, h), rows in sorted(by_nh.items()):
        insts = [_load_instance(e) for e in rows]

        # Feature consistency checks (hard-fail)
        feat_ver = insts[0].meta.get("feature_version") or insts[0].meta.get("dataset", {}).get("feature_version")
        feats = insts[0].meta.get("dataset", {}).get("features")
        for ins in insts[1:]:
            fv_i = ins.meta.get("feature_version") or ins.meta.get("dataset", {}).get("feature_version")
            f_i = ins.meta.get("dataset", {}).get("features")
            if fv_i != feat_ver:
                raise SystemExit(f"(n={n},h={h}) feature_version mismatch across instances")
            if list(f_i or []) != list(feats or []):
                raise SystemExit(f"(n={n},h={h}) dataset.features mismatch across instances")

        # Optional ablation: drop f4_*
        used_features = list(feats or [])
        if int(args.drop_f4) == 1 and feats:
            keep = [i for i, f in enumerate(feats) if not str(f).startswith("f4_")]
            used_features = [str(f) for f in feats if not str(f).startswith("f4_")]
            for ins in insts:
                ins.X = ins.X[:, keep]

        # Split by group index (leakage-safe)
        train = [i for i in insts if i.group in train_groups]
        val = [i for i in insts if i.group in val_groups]
        test = [i for i in insts if i.group in test_groups]
        if not train or not val or not test:
            raise SystemExit(f"(n={n},h={h}) missing instances in one of splits: train={len(train)} val={len(val)} test={len(test)}")

        # Hard fail if instance_group_id overlaps (leakage)
        def gids(xs: List[Instance]) -> set[str]:
            return set(str(i.instance_group_id) for i in xs)

        if gids(train) & gids(val) or gids(train) & gids(test) or gids(val) & gids(test):
            raise SystemExit(f"(n={n},h={h}) leakage: instance_group_id overlaps across splits")

        Xtr, ytr, wtr = _stack(train)
        Xva, yva, wva = _stack(val)
        Xte, yte, wte = _stack(test)

        clf = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=float(args.learning_rate),
            max_iter=int(args.max_iter),
            max_depth=int(args.max_depth),
            max_leaf_nodes=int(args.max_leaf_nodes),
            min_samples_leaf=int(args.min_samples_leaf),
            l2_regularization=float(args.l2_regularization),
            random_state=int(args.seed),
        )
        clf.fit(Xtr, ytr, sample_weight=wtr)

        def eval_split(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> Dict[str, Any]:
            if len(y) == 0:
                return {"rows": 0, "pos_rate": None, "logloss": None, "auc": None, "ece": None, "recall_bchill": None, "n_scored": 0}
            p = clf.predict_proba(X)[:, 1]
            out = {
                "rows": int(len(y)),
                "pos_rate": float(y.mean()),
                "logloss": float(log_loss(y, p, sample_weight=w)),
                "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None,
                "ece": float(ece_score(y, p)),
            }
            return out

        m_tr = eval_split(Xtr, ytr, wtr)
        m_va = eval_split(Xva, yva, wva)
        m_te = eval_split(Xte, yte, wte)

        # attack-realistic recall@b_chill on each split (mean over instances)
        def recall_bchill(insts_split: List[Instance]) -> Tuple[Optional[float], int, Dict[str, Any]]:
            vals: List[float] = []
            budgets: List[int] = []
            for ins in insts_split:
                p_i = clf.predict_proba(ins.X)[:, 1]
                rec, b = _topk_recall_b_chill(ins, p_i)
                if rec is None or b is None or b <= 0:
                    continue
                vals.append(float(rec))
                budgets.append(int(b))
            return (float(np.mean(vals)) if vals else None, int(len(vals)), _mean_median_min_max(budgets))

        rec_tr, n_sc_tr, bstats_tr = recall_bchill(train)
        rec_va, n_sc_va, bstats_va = recall_bchill(val)
        rec_te, n_sc_te, bstats_te = recall_bchill(test)

        # Save model artifact for run_ccc_one.py (scaler is optional; HGB does not need one)
        out_dir = models_root / f"n{n}_h{h}"
        out_dir.mkdir(parents=True, exist_ok=True)
        model_path = out_dir / ("chill_hgb.joblib" if tag == "default" else f"chill_hgb_{tag}.joblib")
        joblib.dump(
            {
                "model": clf,
                "scaler": None,
                "feature_version": feat_ver,
                "features": feats,
                "used_features": used_features,
                "f4_mode": insts[0].meta.get("f4_mode") or insts[0].meta.get("dataset", {}).get("f4_mode"),
                "tag": tag,
                "trainchill_index": str(tch_path),
            },
            model_path,
        )
        if tag == "default":
            joblib.dump(
                {
                    "model": clf,
                    "scaler": None,
                    "feature_version": feat_ver,
                    "features": feats,
                    "used_features": used_features,
                    "f4_mode": insts[0].meta.get("f4_mode") or insts[0].meta.get("dataset", {}).get("f4_mode"),
                    "tag": tag,
                    "trainchill_index": str(tch_path),
                },
                out_dir / "chill_hgb_default.joblib",
            )

        out_rows.append(
            {
                "tag": tag,
                "n": int(n),
                "h": int(h),
                "feature_version": feat_ver,
                "drop_f4": int(args.drop_f4),
                "used_features": used_features,
                "trainchill_index": str(tch_path),
                "n_instances_total": int(len(insts)),
                "n_instances_train": int(len(train)),
                "n_instances_val": int(len(val)),
                "n_instances_test": int(len(test)),
                "rows_train": m_tr["rows"],
                "rows_val": m_va["rows"],
                "rows_test": m_te["rows"],
                "pos_rate_train": m_tr["pos_rate"],
                "pos_rate_val": m_va["pos_rate"],
                "pos_rate_test": m_te["pos_rate"],
                "logloss_train": m_tr["logloss"],
                "logloss_val": m_va["logloss"],
                "logloss_test": m_te["logloss"],
                "auc_train": m_tr["auc"],
                "auc_val": m_va["auc"],
                "auc_test": m_te["auc"],
                "ece_train": m_tr["ece"],
                "ece_val": m_va["ece"],
                "ece_test": m_te["ece"],
                "recall_bchill_train": rec_tr,
                "recall_bchill_val": rec_va,
                "recall_bchill_test": rec_te,
                "n_scored_train": n_sc_tr,
                "n_scored_val": n_sc_va,
                "n_scored_test": n_sc_te,
                "b_chill_stats_train": bstats_tr,
                "b_chill_stats_val": bstats_va,
                "b_chill_stats_test": bstats_te,
                "model_path": str(model_path),
                "hgb_max_iter": int(args.max_iter),
                "hgb_learning_rate": float(args.learning_rate),
                "hgb_max_depth": int(args.max_depth),
                "hgb_max_leaf_nodes": int(args.max_leaf_nodes),
                "hgb_min_samples_leaf": int(args.min_samples_leaf),
                "hgb_l2_regularization": float(args.l2_regularization),
            }
        )

        print(
            f"(n={n},h={h}) wrote {model_path.name} | "
            f"val_logloss={m_va['logloss']:.4f} val_auc={m_va['auc']} val_recall@b={rec_va}"
        )

    dt = time.time() - started
    out_json = exp_dir / ("hgb_metrics_split.json" if tag == "default" else f"hgb_metrics_split_{tag}.json")
    out_csv = exp_dir / ("hgb_metrics_split.csv" if tag == "default" else f"hgb_metrics_split_{tag}.csv")
    out = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "exp_dir": str(exp_dir),
        "trainchill_index": str(tch_path),
        "tag": tag,
        "rows": out_rows,
        "trainchill_meta": tch_meta,
        "elapsed_s": float(dt),
    }
    out_json.write_text(json.dumps(out, indent=2))
    with open(out_csv, "w", newline="") as f:
        # flatten a minimal table for thesis
        cols = [
            "tag",
            "n",
            "h",
            "rows_train",
            "rows_val",
            "rows_test",
            "pos_rate_train",
            "pos_rate_val",
            "pos_rate_test",
            "logloss_val",
            "auc_val",
            "ece_val",
            "recall_bchill_val",
            "logloss_test",
            "auc_test",
            "ece_test",
            "recall_bchill_test",
            "model_path",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in out_rows:
            row = {c: r.get(c) for c in cols}
            w.writerow(row)

    print(f"Wrote: {out_json}")
    print(f"Wrote: {out_csv}")


if __name__ == "__main__":
    main()

