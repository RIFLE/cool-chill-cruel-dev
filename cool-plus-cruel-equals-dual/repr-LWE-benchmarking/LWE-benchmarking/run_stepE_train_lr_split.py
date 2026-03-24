#!/usr/bin/env python3
"""
Step E: Train Logistic Regression Chill model per (n,h), split by group (leakage-safe).

Inputs:
  - runs/<exp_id>/INDEX.json              (contains split: train/val/test group indices)
  - runs/<exp_id>/TRAINCHILL_INDEX.jsonl  (from Step D exporter)

For each (n,h):
  - train on instances whose `group` is in split.train
  - evaluate on split.val and split.test
  - hard fail if instance_group_id overlaps across splits (leakage)

Outputs (in exp_dir):
  - lr_metrics_split.json  (all (n,h) rows + config/provenance)
  - lr_metrics_split.csv   (table for thesis)
  - lr_models/n{n}_h{h}/chill_lr.joblib   (model+scaler for later CCC runs)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def _read_trainchill_index_jsonl(path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any] | None]:
    """
    Read TRAINCHILL_INDEX.jsonl allowing an optional terminal meta record:
      {"_meta": true, "type": "TRAINCHILL_INDEX_META", ...}
    """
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
    """
    recall@b_chill for one instance, using meta budgets (oracle: h_rem_guess exists).
    """
    meta = ins.meta
    b_chill = _b_chill_from_meta(meta)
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
    ap = argparse.ArgumentParser(description="Step E: LR training by group split for TrainChill exports.")
    ap.add_argument("--exp_dir", required=True, help="Path to runs/<exp_id>")
    ap.add_argument(
        "--trainchill_index",
        default=None,
        help="Path to TRAINCHILL_INDEX.jsonl to consume (default: <exp_dir>/TRAINCHILL_INDEX.jsonl).",
    )
    ap.add_argument("--C", type=float, default=1.0, help="Inverse regularization strength for LR")
    ap.add_argument("--max_iter", type=int, default=200, help="LR max_iter")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed (for reproducibility only; split is fixed)")
    ap.add_argument("--drop_f4", type=int, default=0, help="If 1, drop all f4_* features (minimal ablation)")
    ap.add_argument("--tag", default=None, help="Output tag (default: 'default' or 'dropf4')")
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
        by_nh.setdefault((n, h), []).append(e)

    out_rows: List[Dict[str, Any]] = []
    per_group_rows: List[Dict[str, Any]] = []

    # Lazy imports (so script can print a clean message if sklearn missing)
    try:
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import log_loss, roc_auc_score
        import joblib
    except Exception as exc:
        raise SystemExit(f"Missing dependency for Step E: {exc}\nInstall: pip install -U scikit-learn joblib")

    models_root = exp_dir / "lr_models"
    models_root.mkdir(parents=True, exist_ok=True)

    tag = str(args.tag).strip() if args.tag is not None else ("dropf4" if int(args.drop_f4) == 1 else "default")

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

        # Minimal ablation: drop f4_* features
        used_features = list(feats or [])
        if int(args.drop_f4) == 1 and feats:
            keep = [i for i, f in enumerate(feats) if not str(f).startswith("f4_")]
            used_features = [str(f) for f in feats if not str(f).startswith("f4_")]
            for ins in insts:
                ins.X = ins.X[:, keep]

        # Split by group index
        train = [i for i in insts if i.group in train_groups]
        val = [i for i in insts if i.group in val_groups]
        test = [i for i in insts if i.group in test_groups]
        if not train:
            raise SystemExit(f"(n={n},h={h}) no train instances for groups={sorted(train_groups)}")

        # Leakage hard-fail: instance_group_id must be disjoint across splits
        train_ids = {i.instance_group_id for i in train}
        val_ids = {i.instance_group_id for i in val}
        test_ids = {i.instance_group_id for i in test}
        if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
            raise SystemExit(
                f"(n={n},h={h}) leakage: instance_group_id overlaps across splits. "
                f"|train∩val|={len(train_ids & val_ids)} |train∩test|={len(train_ids & test_ids)} |val∩test|={len(val_ids & test_ids)}"
            )

        print(
            f"[n={n} h={h} tag={tag}] instances: train={len(train)} val={len(val)} test={len(test)} | "
            f"groups train={sorted(train_groups)} val={sorted(val_groups)} test={sorted(test_groups)}"
        )

        Xtr, ytr, wtr = _stack(train)
        Xva, yva, wva = _stack(val)
        Xte, yte, wte = _stack(test)

        scaler = StandardScaler(with_mean=True, with_std=True)
        Xtr_s = scaler.fit_transform(Xtr)
        Xva_s = scaler.transform(Xva) if len(yva) else Xva
        Xte_s = scaler.transform(Xte) if len(yte) else Xte

        clf = LogisticRegression(
            C=float(args.C),
            solver="lbfgs",
            max_iter=int(args.max_iter),
            random_state=int(args.seed),
        )
        clf.fit(Xtr_s, ytr, sample_weight=wtr)

        def proba(Xs: np.ndarray) -> np.ndarray:
            if Xs.shape[0] == 0:
                return np.zeros((0,), dtype=float)
            return clf.predict_proba(Xs)[:, 1]

        ptr = proba(Xtr_s)
        pva = proba(Xva_s)
        pte = proba(Xte_s)

        # Scalar metrics
        ll_tr = float(log_loss(ytr, ptr, sample_weight=wtr)) if len(ytr) else None
        ll_va = float(log_loss(yva, pva, sample_weight=wva)) if len(yva) else None
        ll_te = float(log_loss(yte, pte, sample_weight=wte)) if len(yte) else None

        auc_tr = float(roc_auc_score(ytr, ptr)) if len(np.unique(ytr)) > 1 else None
        auc_va = float(roc_auc_score(yva, pva)) if len(yva) and len(np.unique(yva)) > 1 else None
        auc_te = float(roc_auc_score(yte, pte)) if len(yte) and len(np.unique(yte)) > 1 else None

        ece_tr = ece_score(ytr, ptr) if len(ytr) else None
        ece_va = ece_score(yva, pva) if len(yva) else None
        ece_te = ece_score(yte, pte) if len(yte) else None

        # recall@b_chill (mean over instances with defined recall)
        def mean_recall(inst_list: List[Instance]) -> Tuple[Optional[float], int, Dict[str, Any]]:
            vals: List[float] = []
            budgets: List[int] = []
            for ins in inst_list:
                Xs = scaler.transform(ins.X)
                p = clf.predict_proba(Xs)[:, 1]
                r, b = _topk_recall_b_chill(ins, p)
                if r is not None:
                    vals.append(float(r))
                    if b is not None:
                        budgets.append(int(b))
            return (float(np.mean(vals)) if vals else None, int(len(vals)), _mean_median_min_max(budgets))

        rec_tr, rec_tr_n, bstats_tr = mean_recall(train)
        rec_va, rec_va_n, bstats_va = mean_recall(val)
        rec_te, rec_te_n, bstats_te = mean_recall(test)

        # Per-group metrics on val/test (robustness / error bars)
        def metrics_for_instances(inst_list: List[Instance]) -> Dict[str, Any]:
            X, y, w = _stack(inst_list)
            if len(y) == 0:
                return {"rows": 0, "pos_rate": None, "logloss": None, "auc": None, "ece": None, "recall_bchill": None, "n_scored": 0, "b_chill_stats": _mean_median_min_max([])}
            Xs = scaler.transform(X)
            p = clf.predict_proba(Xs)[:, 1]
            out = {
                "rows": int(len(y)),
                "pos_rate": float(y.mean()),
                "logloss": float(log_loss(y, p, sample_weight=w)),
                "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None,
                "ece": float(ece_score(y, p)),
            }
            # recall averaged over instances
            r_mean, r_n, bstats = mean_recall(inst_list)
            out["recall_bchill"] = r_mean
            out["n_scored"] = int(r_n)
            out["b_chill_stats"] = bstats
            return out

        # group-level (val/test)
        for split_name, gset in (("val", val_groups), ("test", test_groups)):
            for gg in sorted(gset):
                inst_g = [i for i in insts if i.group == int(gg)]
                if not inst_g:
                    continue
                m = metrics_for_instances(inst_g)
                per_group_rows.append(
                    {
                        "tag": tag,
                        "n": int(n),
                        "h": int(h),
                        "split": split_name,
                        "group": int(gg),
                        "n_instances": int(len(inst_g)),
                        **m,
                    }
                )

        # summarize std over groups (val/test) if multiple groups
        def group_std(split_name: str, key: str) -> Optional[float]:
            vals = [r[key] for r in per_group_rows if r["tag"] == tag and r["n"] == int(n) and r["h"] == int(h) and r["split"] == split_name and (r.get(key) is not None)]
            if len(vals) < 2:
                return None
            arr = np.asarray(vals, dtype=float)
            return float(arr.std(ddof=1))

        # Save model for later CCC runs
        out_dir = models_root / f"n{n}_h{h}"
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": clf,
                "scaler": scaler,
                "feature_version": feat_ver,
                "features": feats,
                "used_features": used_features,
                "f4_mode": insts[0].meta.get("f4_mode") or insts[0].meta.get("dataset", {}).get("f4_mode"),
                "tag": tag,
            },
            out_dir / ("chill_lr.joblib" if tag == "default" else f"chill_lr_{tag}.joblib"),
        )

        if tag == "default":
            # convenience alias for CCC stage2_policy=lr
            joblib.dump(
                {
                    "model": clf,
                    "scaler": scaler,
                    "feature_version": feat_ver,
                    "features": feats,
                    "used_features": used_features,
                    "f4_mode": insts[0].meta.get("f4_mode") or insts[0].meta.get("dataset", {}).get("f4_mode"),
                    "tag": tag,
                },
                out_dir / "chill_lr_default.joblib",
            )

        # Metric sanity warnings
        if auc_va is not None and auc_va >= 0.999:
            print(f"WARNING: very high val AUC={auc_va:.4f} (rows_val={len(yva)}, pos_rate_val={float(yva.mean()) if len(yva) else None})")
        if ll_va is not None and ll_va <= 0.05:
            print(f"WARNING: very low val logloss={ll_va:.4f} (rows_val={len(yva)}, pos_rate_val={float(yva.mean()) if len(yva) else None})")

        out_rows.append(
            {
                "tag": tag,
                "n": n,
                "h": h,
                "feature_version": feat_ver,
                "drop_f4": int(args.drop_f4),
                "used_features": used_features,
                "n_instances_total": len(insts),
                "n_instances_train": len(train),
                "n_instances_val": len(val),
                "n_instances_test": len(test),
                "rows_train": int(len(ytr)),
                "rows_val": int(len(yva)),
                "rows_test": int(len(yte)),
                "pos_rate_train": float(ytr.mean()) if len(ytr) else None,
                "pos_rate_val": float(yva.mean()) if len(yva) else None,
                "pos_rate_test": float(yte.mean()) if len(yte) else None,
                "logloss_train": ll_tr,
                "logloss_val": ll_va,
                "logloss_test": ll_te,
                "auc_train": auc_tr,
                "auc_val": auc_va,
                "auc_test": auc_te,
                "ece_train": ece_tr,
                "ece_val": ece_va,
                "ece_test": ece_te,
                "recall_bchill_train": rec_tr,
                "recall_bchill_val": rec_va,
                "recall_bchill_test": rec_te,
                "recall_bchill_n_scored_train": rec_tr_n,
                "recall_bchill_n_scored_val": rec_va_n,
                "recall_bchill_n_scored_test": rec_te_n,
                "b_chill_train_mean": bstats_tr["mean"],
                "b_chill_train_median": bstats_tr["median"],
                "b_chill_train_min": bstats_tr["min"],
                "b_chill_train_max": bstats_tr["max"],
                "b_chill_val_mean": bstats_va["mean"],
                "b_chill_val_median": bstats_va["median"],
                "b_chill_val_min": bstats_va["min"],
                "b_chill_val_max": bstats_va["max"],
                "b_chill_test_mean": bstats_te["mean"],
                "b_chill_test_median": bstats_te["median"],
                "b_chill_test_min": bstats_te["min"],
                "b_chill_test_max": bstats_te["max"],
                "logloss_val_group_std": group_std("val", "logloss"),
                "logloss_test_group_std": group_std("test", "logloss"),
                "auc_val_group_std": group_std("val", "auc"),
                "auc_test_group_std": group_std("test", "auc"),
                "ece_val_group_std": group_std("val", "ece"),
                "ece_test_group_std": group_std("test", "ece"),
                "recall_bchill_val_group_std": group_std("val", "recall_bchill"),
                "recall_bchill_test_group_std": group_std("test", "recall_bchill"),
                "model_path": str(out_dir / ("chill_lr.joblib" if tag == "default" else f"chill_lr_{tag}.joblib")),
            }
        )

    # Write outputs
    out_json = exp_dir / f"lr_metrics_split_{tag}.json"
    out_csv = exp_dir / f"lr_metrics_split_{tag}.csv"
    payload = {
        "exp_dir": str(exp_dir),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split_groups": {"train": sorted(train_groups), "val": sorted(val_groups), "test": sorted(test_groups)},
        "config": {"C": float(args.C), "max_iter": int(args.max_iter), "seed": int(args.seed), "drop_f4": int(args.drop_f4), "tag": tag},
        "trainchill_index": {
            "path": str(tch_path),
            "meta": tch_meta,
        },
        "rows": out_rows,
    }
    out_json.write_text(json.dumps(payload, indent=2))

    if out_rows:
        fieldnames = list(out_rows[0].keys())
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in out_rows:
                w.writerow(r)

    print(f"Wrote: {out_json}")
    print(f"Wrote: {out_csv}")

    # Per-group metrics files (val/test)
    out_pg_json = exp_dir / f"lr_metrics_per_group_{tag}.json"
    out_pg_csv = exp_dir / f"lr_metrics_per_group_{tag}.csv"
    pg_payload = {
        "exp_dir": str(exp_dir),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tag": tag,
        "rows": per_group_rows,
    }
    out_pg_json.write_text(json.dumps(pg_payload, indent=2))
    if per_group_rows:
        fieldnames = list(per_group_rows[0].keys())
        with open(out_pg_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in per_group_rows:
                w.writerow(r)
    print(f"Wrote: {out_pg_json}")
    print(f"Wrote: {out_pg_csv}")

    # Legacy outputs for convenience (default tag)
    if tag == "default":
        (exp_dir / "lr_metrics_split.json").write_text(out_json.read_text())
        (exp_dir / "lr_metrics_split.csv").write_text(out_csv.read_text())


if __name__ == "__main__":
    main()

