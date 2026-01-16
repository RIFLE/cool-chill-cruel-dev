#!/usr/bin/env python3
"""
Baseline Chill predictor training: logistic regression (Θ) + basic metrics.

Reads per-instance TrainChill exports produced by reproduce.py:
  ./trainchill_data/<exp>/<timestamp>/trainchill_<instance_id>.npz (+ .json)

Key property: split by `instance_group_id` to avoid leakage when many secrets share the same A_red.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def ece_score(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = y.astype(int)
    p = p.astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if mask.sum() == 0:
            continue
        acc = float(y[mask].mean())
        conf = float(p[mask].mean())
        ece += abs(acc - conf) * (mask.sum() / len(p))
    return float(ece)


@dataclass
class Instance:
    meta: Dict[str, Any]
    X: np.ndarray
    y: np.ndarray
    w: np.ndarray


def load_instances(root: Path, *, mode_filter: str | None = None) -> List[Instance]:
    metas = sorted(root.rglob("trainchill_*.json"))
    instances: List[Instance] = []
    expected_features = None
    expected_feature_version = None
    for meta_path in metas:
        npz_path = meta_path.with_suffix(".npz")
        if not npz_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        if mode_filter:
            mode = str(meta.get("export_mode", {}).get("mode", "")).lower()
            if mode != mode_filter.lower():
                continue
        data = np.load(npz_path)
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int8)
        w = data["w"].astype(np.float32)

        # Prevent accidental mixing of datasets (feature order/meaning must match).
        feats = meta.get("dataset", {}).get("features")
        if feats is None:
            raise SystemExit(f"Missing dataset.features in {meta_path}")
        if expected_features is None:
            expected_features = list(feats)
        elif list(feats) != expected_features:
            raise SystemExit(
                "Feature list mismatch across instances; refusing to mix datasets.\n"
                f"Expected: {expected_features}\n"
                f"Got:      {list(feats)}\n"
                f"At: {meta_path}"
            )

        feat_ver = meta.get("feature_version") or meta.get("dataset", {}).get("feature_version")
        if expected_feature_version is None:
            expected_feature_version = feat_ver
        elif feat_ver != expected_feature_version:
            raise SystemExit(
                "feature_version mismatch across instances; refusing to mix datasets.\n"
                f"Expected: {expected_feature_version}\n"
                f"Got:      {feat_ver}\n"
                f"At: {meta_path}"
            )

        instances.append(Instance(meta=meta, X=X, y=y, w=w))
    return instances


def split_by_group(
    instances: List[Instance],
    *,
    seed: int,
    train_frac: float,
    val_frac: float,
) -> Tuple[List[Instance], List[Instance], List[Instance], Dict[str, List[str]]]:
    rng = np.random.default_rng(seed)
    group_ids = sorted({str(ins.meta.get("instance_group_id")) for ins in instances})
    rng.shuffle(group_ids)
    n = len(group_ids)
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))
    train_g = set(group_ids[:n_train])
    val_g = set(group_ids[n_train : n_train + n_val])
    test_g = set(group_ids[n_train + n_val :])

    train = [i for i in instances if str(i.meta.get("instance_group_id")) in train_g]
    val = [i for i in instances if str(i.meta.get("instance_group_id")) in val_g]
    test = [i for i in instances if str(i.meta.get("instance_group_id")) in test_g]

    split = {
        "train_groups": sorted(train_g),
        "val_groups": sorted(val_g),
        "test_groups": sorted(test_g),
    }
    return train, val, test, split


def stack(instances: List[Instance]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.concatenate([i.X for i in instances], axis=0) if instances else np.zeros((0, 1), dtype=np.float32)
    y = np.concatenate([i.y for i in instances], axis=0) if instances else np.zeros((0,), dtype=np.int8)
    w = np.concatenate([i.w for i in instances], axis=0) if instances else np.ones((0,), dtype=np.float32)
    return X, y, w


def topk_recall_per_instance(ins: Instance, p: np.ndarray) -> Dict[str, Any]:
    """
    Compute recall@b_chill using thesis Eq(3.1)-style budget with oracle h_rem from true secret.
    """
    meta = ins.meta
    varcut = meta.get("varcut", {})
    Ichill = varcut.get("Ichill", [])
    Icool = varcut.get("Icool", [])
    Icruel = varcut.get("Icruel", [])

    if not Ichill:
        return {"skip": True, "reason": "Ichill empty"}

    secret_path = meta.get("paths", {}).get("secret")
    if not secret_path or not os.path.exists(secret_path):
        return {"skip": True, "reason": "missing secret path"}

    s = np.asarray(np.load(secret_path), dtype=np.int64).reshape(-1)
    h = int(meta.get("params", {}).get("h", int(np.count_nonzero(s))))
    ds = meta.get("dataset", {})
    h_rem_guess = ds.get("h_rem_guess")
    if h_rem_guess is not None:
        h_rem = int(h_rem_guess)
        h_cr = int(ds.get("h_cruel_guess", h - h_rem))
        budget_source = "cruel_guess"
    else:
        h_cr = int(np.count_nonzero(s[np.asarray(Icruel, dtype=int)])) if Icruel else 0
        h_rem = max(0, h - h_cr)
        budget_source = "true_secret"
    denom = (len(Ichill) + len(Icool))
    if denom <= 0:
        return {"skip": True, "reason": "bad zone sizes"}
    b_chill = int(round(h_rem * (len(Ichill) / denom)))
    b_chill = max(0, min(b_chill, len(Ichill)))

    y = ins.y.astype(int)
    n_pos = int(y.sum())
    if n_pos == 0 or b_chill == 0:
        return {"b_chill": b_chill, "h": h, "h_cruel": h_cr, "h_rem": h_rem, "recall": None, "n_pos": n_pos}

    # top b_chill by probability
    idx = np.argsort(-p)[:b_chill]
    tp = int(y[idx].sum())
    recall = float(tp / n_pos)
    return {"b_chill": b_chill, "h": h, "h_cruel": h_cr, "h_rem": h_rem, "budget_source": budget_source, "recall": recall, "n_pos": n_pos}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="./trainchill_data", help="Root directory containing TrainChill exports")
    ap.add_argument("--mode", default="oracle", choices=["oracle", "near_miss", "all"], help="Which residual mode to train on")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_frac", type=float, default=0.8)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--C", type=float, default=1.0, help="Inverse regularization strength for LR")
    ap.add_argument("--max_iter", type=int, default=200)
    ap.add_argument("--out_dir", default="./chill_lr_out", help="Output directory for model + metrics")
    ap.add_argument("--drop_f4", type=int, default=0, help="If 1, drop f4_* features for ablation (train F1–F3 only).")
    args = ap.parse_args()

    data_root = Path(args.data_root).expanduser().resolve()
    if args.mode == "all":
        mode_filter = None
    else:
        mode_filter = args.mode

    instances = load_instances(data_root, mode_filter=mode_filter)
    if not instances:
        raise SystemExit(f"No TrainChill instances found under {data_root}")

    # Optional ablation: drop f4_* features
    used_features = None
    if int(args.drop_f4) == 1:
        feats = instances[0].meta.get("dataset", {}).get("features")
        if feats:
            used_features = [f for f in feats if not str(f).startswith("f4_")]
            keep = [i for i, f in enumerate(feats) if not str(f).startswith("f4_")]
            for ins in instances:
                feats_i = ins.meta.get("dataset", {}).get("features")
                if feats_i and feats_i != feats:
                    raise SystemExit("Feature list mismatch across instances; cannot drop_f4 safely.")
                ins.X = ins.X[:, keep]

    train, val, test, split = split_by_group(instances, seed=args.seed, train_frac=args.train_frac, val_frac=args.val_frac)
    Xtr, ytr, wtr = stack(train)
    Xva, yva, wva = stack(val)
    Xte, yte, wte = stack(test)

    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss, roc_auc_score
    import joblib

    scaler = StandardScaler(with_mean=True, with_std=True)
    Xtr_s = scaler.fit_transform(Xtr)
    Xva_s = scaler.transform(Xva) if len(Xva) else Xva
    Xte_s = scaler.transform(Xte) if len(Xte) else Xte

    clf = LogisticRegression(
        penalty="l2",
        C=float(args.C),
        solver="lbfgs",
        max_iter=int(args.max_iter),
        n_jobs=1,
    )
    clf.fit(Xtr_s, ytr, sample_weight=wtr)

    def predict_proba(Xs: np.ndarray) -> np.ndarray:
        if Xs.shape[0] == 0:
            return np.zeros((0,), dtype=float)
        return clf.predict_proba(Xs)[:, 1]

    ptr = predict_proba(Xtr_s)
    pva = predict_proba(Xva_s)
    pte = predict_proba(Xte_s)

    metrics: Dict[str, Any] = {
        "counts": {
            "instances_total": len(instances),
            "instances_train": len(train),
            "instances_val": len(val),
            "instances_test": len(test),
            "rows_train": int(len(ytr)),
            "rows_val": int(len(yva)),
            "rows_test": int(len(yte)),
            "pos_rate_train": float(ytr.mean()) if len(ytr) else None,
        },
        "log_loss": {
            "train": float(log_loss(ytr, ptr, sample_weight=wtr)) if len(ytr) else None,
            "val": float(log_loss(yva, pva, sample_weight=wva)) if len(yva) else None,
            "test": float(log_loss(yte, pte, sample_weight=wte)) if len(yte) else None,
        },
        "auc": {
            "train": float(roc_auc_score(ytr, ptr)) if len(np.unique(ytr)) > 1 else None,
            "val": float(roc_auc_score(yva, pva)) if len(yva) and len(np.unique(yva)) > 1 else None,
            "test": float(roc_auc_score(yte, pte)) if len(yte) and len(np.unique(yte)) > 1 else None,
        },
        "ece": {
            "train": ece_score(ytr, ptr) if len(ytr) else None,
            "val": ece_score(yva, pva) if len(yva) else None,
            "test": ece_score(yte, pte) if len(yte) else None,
        },
        "config": {
            "mode": args.mode,
            "seed": args.seed,
            "C": args.C,
            "max_iter": args.max_iter,
            "drop_f4": int(args.drop_f4),
        },
        "split": split,
    }
    if used_features is not None:
        metrics["used_features"] = used_features

    # Instance-level top-k recall (on val/test) using per-instance budgets
    per_inst = []
    # Build per-instance predictions for recall
    def eval_list(inst_list: List[Instance]) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for ins in inst_list:
            Xs = scaler.transform(ins.X)
            p = clf.predict_proba(Xs)[:, 1]
            r = topk_recall_per_instance(ins, p)
            r["instance_id"] = ins.meta.get("instance_id")
            r["group"] = ins.meta.get("instance_group_id")
            r["mode"] = ins.meta.get("export_mode", {}).get("mode")
            rows.append(r)
        return rows

    metrics["topk_recall_train"] = eval_list(train)
    metrics["topk_recall_val"] = eval_list(val)
    metrics["topk_recall_test"] = eval_list(test)

    def summarize_recall(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        vals = [float(r["recall"]) for r in rows if (r.get("recall") is not None)]
        return {
            "n_instances": int(len(rows)),
            "n_scored": int(len(vals)),
            "mean_recall": float(np.mean(vals)) if vals else None,
        }

    metrics["topk_recall_summary"] = {
        "train": summarize_recall(metrics["topk_recall_train"]),
        "val": summarize_recall(metrics["topk_recall_val"]),
        "test": summarize_recall(metrics["topk_recall_test"]),
    }

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "scaler": scaler}, out_dir / "chill_lr.joblib")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics["log_loss"], indent=2))
    print(f"Wrote: {out_dir / 'chill_lr.joblib'}")
    print(f"Wrote: {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()


