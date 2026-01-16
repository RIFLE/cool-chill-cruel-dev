#!/usr/bin/env python3
"""
Step E (enhancement): Group-rotated CV over A-groups (thesis-friendly).

Runs K folds over groups (default: all groups):
  - each group is test once
  - val group is (test_group + val_offset) mod G
  - remaining groups are train

Per (n,h) trains LR and evaluates on train/val/test for each fold.
Writes:
  - lr_metrics_cv_folds_<tag>.csv/.json   (one row per fold per (n,h))
  - lr_metrics_cv_<tag>.csv/.json        (mean/std across folds per (n,h))
And for tag=default also writes convenience alias:
  - lr_metrics_cv.csv

Inputs:
  - runs/<exp_id>/INDEX.json
  - runs/<exp_id>/TRAINCHILL_INDEX.jsonl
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


def _mean_std(xs: List[float]) -> Tuple[Optional[float], Optional[float], int]:
    vals = [float(x) for x in xs if x is not None]
    if not vals:
        return None, None, 0
    arr = np.asarray(vals, dtype=float)
    if len(arr) == 1:
        return float(arr.mean()), 0.0, 1
    return float(arr.mean()), float(arr.std(ddof=1)), int(len(arr))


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


def _eval_split(
    *,
    scaler,
    clf,
    insts: List[Instance],
) -> Dict[str, Any]:
    # local import to keep dependency errors readable
    from sklearn.metrics import log_loss, roc_auc_score

    X, y, w = _stack(insts)
    if len(y) == 0:
        return {
            "rows": 0,
            "pos_rate": None,
            "logloss": None,
            "auc": None,
            "ece": None,
            "recall_bchill": None,
            "n_scored": 0,
            "b_chill_stats": _mean_median_min_max([]),
        }
    Xs = scaler.transform(X)
    p = clf.predict_proba(Xs)[:, 1]
    out = {
        "rows": int(len(y)),
        "pos_rate": float(y.mean()),
        "logloss": float(log_loss(y, p, sample_weight=w)),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None,
        "ece": float(ece_score(y, p)),
    }
    # recall@b_chill averaged over instances (attack-realistic budget)
    vals: List[float] = []
    budgets: List[int] = []
    for ins in insts:
        Xs_i = scaler.transform(ins.X)
        p_i = clf.predict_proba(Xs_i)[:, 1]
        b = _b_chill_from_meta(ins.meta)
        if b is None or b <= 0:
            continue
        y_i = ins.y.astype(int)
        n_pos = int(y_i.sum())
        if n_pos <= 0:
            continue
        idx = np.argsort(-p_i)[:b]
        tp = int(y_i[idx].sum())
        vals.append(float(tp / n_pos))
        budgets.append(int(b))
    out["recall_bchill"] = float(np.mean(vals)) if vals else None
    out["n_scored"] = int(len(vals))
    out["b_chill_stats"] = _mean_median_min_max(budgets)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Step E CV: rotate held-out groups for LR (thesis-friendly).")
    ap.add_argument("--exp_dir", required=True, help="Path to runs/<exp_id>")
    ap.add_argument(
        "--trainchill_index",
        default=None,
        help="Path to TRAINCHILL_INDEX.jsonl to consume (default: <exp_dir>/TRAINCHILL_INDEX.jsonl).",
    )
    ap.add_argument("--C", type=float, default=1.0, help="Inverse regularization strength for LR")
    ap.add_argument("--max_iter", type=int, default=200, help="LR max_iter")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed (repro only)")
    ap.add_argument("--val_offset", type=int, default=1, help="val_group = (test_group + val_offset) mod G")
    ap.add_argument("--drop_f4", type=int, default=0, help="If 1, drop f4_* features")
    ap.add_argument("--tag", default=None, help="Output tag (default: default or dropf4)")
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
    G = int(stepC.get("groups") or 0)
    if G <= 1:
        raise SystemExit(f"Need >=2 groups for CV, got groups={G}")

    entries, tch_meta = _read_trainchill_index_jsonl(tch_path)
    if not entries:
        raise SystemExit(f"No entries in {tch_path}")

    tag = str(args.tag).strip() if args.tag is not None else ("dropf4" if int(args.drop_f4) == 1 else "default")

    # Load all instances once
    insts_all = [_load_instance(e) for e in entries]

    # group by (n,h)
    by_nh: Dict[Tuple[int, int], List[Instance]] = {}
    for ins in insts_all:
        by_nh.setdefault((ins.n, ins.h), []).append(ins)

    # Lazy imports for sklearn
    try:
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import log_loss, roc_auc_score
    except Exception as exc:
        raise SystemExit(f"Missing dependency for Step E CV: {exc}\nInstall: pip install -U scikit-learn")

    fold_rows: List[Dict[str, Any]] = []

    for fold_test in range(G):
        fold_val = (int(fold_test) + int(args.val_offset)) % G
        train_groups = [g for g in range(G) if g not in (fold_test, fold_val)]

        for (n, h), insts_nh in sorted(by_nh.items()):
            # Optional feature ablation: drop f4_*
            feats = insts_nh[0].meta.get("dataset", {}).get("features") or []
            used_features = list(feats)
            insts_use = insts_nh
            if int(args.drop_f4) == 1 and feats:
                keep = [i for i, f in enumerate(feats) if not str(f).startswith("f4_")]
                used_features = [str(f) for f in feats if not str(f).startswith("f4_")]
                insts_use = []
                for ins in insts_nh:
                    insts_use.append(
                        Instance(
                            n=ins.n,
                            h=ins.h,
                            group=ins.group,
                            seed=ins.seed,
                            instance_group_id=ins.instance_group_id,
                            meta=ins.meta,
                            X=ins.X[:, keep],
                            y=ins.y,
                            w=ins.w,
                        )
                    )

            train = [i for i in insts_use if i.group in train_groups]
            val = [i for i in insts_use if i.group == fold_val]
            test = [i for i in insts_use if i.group == fold_test]

            # leakage hard-fail by instance_group_id
            train_ids = {i.instance_group_id for i in train}
            val_ids = {i.instance_group_id for i in val}
            test_ids = {i.instance_group_id for i in test}
            if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
                raise SystemExit(
                    f"(n={n},h={h}) leakage in fold test={fold_test} val={fold_val}: "
                    f"|train∩val|={len(train_ids & val_ids)} |train∩test|={len(train_ids & test_ids)} |val∩test|={len(val_ids & test_ids)}"
                )

            Xtr, ytr, wtr = _stack(train)
            if len(ytr) == 0:
                raise SystemExit(f"(n={n},h={h}) fold test={fold_test}: empty train split")

            scaler = StandardScaler(with_mean=True, with_std=True)
            Xtr_s = scaler.fit_transform(Xtr)
            clf = LogisticRegression(
                C=float(args.C),
                solver="lbfgs",
                max_iter=int(args.max_iter),
                random_state=int(args.seed),
            )
            clf.fit(Xtr_s, ytr, sample_weight=wtr)

            m_tr = _eval_split(scaler=scaler, clf=clf, insts=train)
            m_va = _eval_split(scaler=scaler, clf=clf, insts=val)
            m_te = _eval_split(scaler=scaler, clf=clf, insts=test)

            fold_rows.append(
                {
                    "tag": tag,
                    "drop_f4": int(args.drop_f4),
                    "n": int(n),
                    "h": int(h),
                    "fold": int(fold_test),
                    "test_group": int(fold_test),
                    "val_group": int(fold_val),
                    "train_groups": ",".join(map(str, train_groups)),
                    "n_instances_train": int(len(train)),
                    "n_instances_val": int(len(val)),
                    "n_instances_test": int(len(test)),
                    "feature_version": insts_nh[0].meta.get("feature_version") or insts_nh[0].meta.get("dataset", {}).get("feature_version"),
                    "used_features": used_features,
                    # Train metrics
                    "rows_train": m_tr["rows"],
                    "pos_rate_train": m_tr["pos_rate"],
                    "logloss_train": m_tr["logloss"],
                    "auc_train": m_tr["auc"],
                    "ece_train": m_tr["ece"],
                    "recall_bchill_train": m_tr["recall_bchill"],
                    "recall_bchill_n_scored_train": m_tr["n_scored"],
                    "b_chill_train_mean": m_tr["b_chill_stats"]["mean"],
                    "b_chill_train_median": m_tr["b_chill_stats"]["median"],
                    "b_chill_train_min": m_tr["b_chill_stats"]["min"],
                    "b_chill_train_max": m_tr["b_chill_stats"]["max"],
                    # Val metrics
                    "rows_val": m_va["rows"],
                    "pos_rate_val": m_va["pos_rate"],
                    "logloss_val": m_va["logloss"],
                    "auc_val": m_va["auc"],
                    "ece_val": m_va["ece"],
                    "recall_bchill_val": m_va["recall_bchill"],
                    "recall_bchill_n_scored_val": m_va["n_scored"],
                    "b_chill_val_mean": m_va["b_chill_stats"]["mean"],
                    "b_chill_val_median": m_va["b_chill_stats"]["median"],
                    "b_chill_val_min": m_va["b_chill_stats"]["min"],
                    "b_chill_val_max": m_va["b_chill_stats"]["max"],
                    # Test metrics
                    "rows_test": m_te["rows"],
                    "pos_rate_test": m_te["pos_rate"],
                    "logloss_test": m_te["logloss"],
                    "auc_test": m_te["auc"],
                    "ece_test": m_te["ece"],
                    "recall_bchill_test": m_te["recall_bchill"],
                    "recall_bchill_n_scored_test": m_te["n_scored"],
                    "b_chill_test_mean": m_te["b_chill_stats"]["mean"],
                    "b_chill_test_median": m_te["b_chill_stats"]["median"],
                    "b_chill_test_min": m_te["b_chill_stats"]["min"],
                    "b_chill_test_max": m_te["b_chill_stats"]["max"],
                }
            )

    # Aggregate across folds per (n,h)
    by_nh_tag: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = {}
    for r in fold_rows:
        by_nh_tag.setdefault((str(r["tag"]), int(r["n"]), int(r["h"])), []).append(r)

    summary_rows: List[Dict[str, Any]] = []
    for (tag0, n, h), rows in sorted(by_nh_tag.items()):
        # mean/std across folds for val+test key metrics
        def ms(key: str) -> Tuple[Optional[float], Optional[float], int]:
            return _mean_std([r.get(key) for r in rows if r.get(key) is not None])

        ll_val_m, ll_val_s, ll_val_k = ms("logloss_val")
        ll_test_m, ll_test_s, ll_test_k = ms("logloss_test")
        auc_val_m, auc_val_s, auc_val_k = ms("auc_val")
        auc_test_m, auc_test_s, auc_test_k = ms("auc_test")
        ece_val_m, ece_val_s, ece_val_k = ms("ece_val")
        ece_test_m, ece_test_s, ece_test_k = ms("ece_test")
        rec_val_m, rec_val_s, rec_val_k = ms("recall_bchill_val")
        rec_test_m, rec_test_s, rec_test_k = ms("recall_bchill_test")

        summary_rows.append(
            {
                "tag": tag0,
                "n": int(n),
                "h": int(h),
                "n_folds": int(len(rows)),
                "logloss_val_mean": ll_val_m,
                "logloss_val_std": ll_val_s,
                "logloss_val_n": ll_val_k,
                "logloss_test_mean": ll_test_m,
                "logloss_test_std": ll_test_s,
                "logloss_test_n": ll_test_k,
                "auc_val_mean": auc_val_m,
                "auc_val_std": auc_val_s,
                "auc_val_n": auc_val_k,
                "auc_test_mean": auc_test_m,
                "auc_test_std": auc_test_s,
                "auc_test_n": auc_test_k,
                "ece_val_mean": ece_val_m,
                "ece_val_std": ece_val_s,
                "ece_val_n": ece_val_k,
                "ece_test_mean": ece_test_m,
                "ece_test_std": ece_test_s,
                "ece_test_n": ece_test_k,
                "recall_bchill_val_mean": rec_val_m,
                "recall_bchill_val_std": rec_val_s,
                "recall_bchill_val_n": rec_val_k,
                "recall_bchill_test_mean": rec_test_m,
                "recall_bchill_test_std": rec_test_s,
                "recall_bchill_test_n": rec_test_k,
            }
        )

    # Write outputs
    out_folds_json = exp_dir / f"lr_metrics_cv_folds_{tag}.json"
    out_folds_csv = exp_dir / f"lr_metrics_cv_folds_{tag}.csv"
    out_sum_json = exp_dir / f"lr_metrics_cv_{tag}.json"
    out_sum_csv = exp_dir / f"lr_metrics_cv_{tag}.csv"

    out_folds_json.write_text(
        json.dumps(
            {
                "exp_dir": str(exp_dir),
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "tag": tag,
                "config": {
                    "C": float(args.C),
                    "max_iter": int(args.max_iter),
                    "seed": int(args.seed),
                    "val_offset": int(args.val_offset),
                    "drop_f4": int(args.drop_f4),
                },
                "trainchill_index_meta": tch_meta,
                "fold_rows": fold_rows,
            },
            indent=2,
        )
    )
    if fold_rows:
        fieldnames = list(fold_rows[0].keys())
        with open(out_folds_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in fold_rows:
                w.writerow(r)

    out_sum_json.write_text(
        json.dumps(
            {
                "exp_dir": str(exp_dir),
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "tag": tag,
                "summary_rows": summary_rows,
            },
            indent=2,
        )
    )
    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with open(out_sum_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in summary_rows:
                w.writerow(r)

    print(f"Wrote: {out_folds_json}")
    print(f"Wrote: {out_folds_csv}")
    print(f"Wrote: {out_sum_json}")
    print(f"Wrote: {out_sum_csv}")

    if tag == "default":
        (exp_dir / "lr_metrics_cv.csv").write_text(out_sum_csv.read_text())


if __name__ == "__main__":
    main()

