""""
Copyright (c) Meta Platforms, Inc. and affiliates.
All rights reserved.

This source code is licensed under the license found in the
LICENSE file in the root directory of this source tree.
"""

import argparse
import getpass
import json
import logging
import math
import os
from multiprocessing import Pool
from time import time

import numpy as np

from single_worker_attack import Attacker
from data import Data, MLWEData

from src.utils import initialize_exp

logger = logging.getLogger(__name__)


# MARK: metrics helpers
def _expand_candidate(partial, full_dim, bf_indices):
    full = np.zeros(full_dim, dtype=np.float16)
    full[bf_indices] = partial
    return full


def _section_metrics(gt, cand, bf_indices):
    gt = np.asarray(gt).reshape(-1)
    cand = np.asarray(cand).reshape(-1)
    gt_bits = (gt != 0)
    cand_bits = (cand != 0)

    mask_bf = np.zeros_like(gt, dtype=bool)
    mask_bf[bf_indices] = True
    mask_cool = ~mask_bf

    def acc(mask):
        # bitwise accuracy (0 vs non-zero), per user request
        return (gt_bits[mask] == cand_bits[mask]).mean() if mask.sum() else 0.0

    def ones_recall(mask):
        gt_ones = gt_bits[mask]
        if gt_ones.sum() == 0:
            return 0.0
        return (cand_bits[mask] & gt_ones).sum() / gt_ones.sum()

    return {
        "overall_acc": acc(np.ones_like(gt, dtype=bool)),
        "overall_ones_recall": ones_recall(np.ones_like(gt, dtype=bool)),
        "cruel_acc": acc(mask_bf),
        "cruel_ones_recall": ones_recall(mask_bf),
        "cool_acc": acc(mask_cool),
        "cool_ones_recall": ones_recall(mask_cool),
    }


def _summarize_candidates(gt, candidates, bf_indices):
    gt = np.asarray(gt).reshape(-1)
    candidates = np.asarray(candidates)
    full_dim = len(gt)
    # If candidates are already full length, use them directly; otherwise expand.
    partial_dim = candidates.shape[1]
    if len(bf_indices) == 0 or partial_dim == full_dim:
        expanded = candidates.astype(np.float16)
    else:
        expanded = np.stack(
            [_expand_candidate(row.astype(np.float16), full_dim, bf_indices) for row in candidates],
            axis=0,
        )

    best_full = expanded[0]
    avg_full = np.rint(expanded.mean(axis=0)) if len(expanded) else np.zeros(full_dim, dtype=np.float16)

    def fmt(val, denom):
        return f"{val*100:.1f}% ({int(round(val*denom))}/{denom})"

    metrics_best = _section_metrics(gt, best_full, bf_indices)
    metrics_avg = _section_metrics(gt, avg_full, bf_indices)

    denom_all = len(gt)
    denom_cruel = len(bf_indices)
    denom_cool = denom_all - denom_cruel

    table = {
        "best": {
            "ALL": fmt(metrics_best["overall_acc"], denom_all),
            "CRUEL": fmt(metrics_best["cruel_acc"], denom_cruel),
            "COOL": fmt(metrics_best["cool_acc"], denom_cool),
            "ONES_ALL": fmt(metrics_best["overall_ones_recall"], (gt != 0).sum()),
            "ONES_CRUEL": fmt(metrics_best["cruel_ones_recall"], (gt[bf_indices] != 0).sum() or denom_cruel),
            "ONES_COOL": fmt(metrics_best["cool_ones_recall"], (gt[np.where(~np.isin(np.arange(denom_all), bf_indices))] != 0).sum() or max(denom_cool,1)),
        },
        "avg": {
            "ALL": fmt(metrics_avg["overall_acc"], denom_all),
            "CRUEL": fmt(metrics_avg["cruel_acc"], denom_cruel),
            "COOL": fmt(metrics_avg["cool_acc"], denom_cool),
            "ONES_ALL": fmt(metrics_avg["overall_ones_recall"], (gt != 0).sum()),
            "ONES_CRUEL": fmt(metrics_avg["cruel_ones_recall"], (gt[bf_indices] != 0).sum() or denom_cruel),
            "ONES_COOL": fmt(metrics_avg["cool_ones_recall"], (gt[np.where(~np.isin(np.arange(denom_all), bf_indices))] != 0).sum() or max(denom_cool,1)),
        },
        "best_vec": best_full,
        "avg_vec": avg_full,
    }
    return table


def parse_args(default_args=None):
    parser = argparse.ArgumentParser(description="Cool&Cruel bits")
    parser.add_argument("--path", type=str, help="load the data from")
    user = getpass.getuser()
    parser.add_argument("--dump_path", default=f"/checkpoint/{user}/dumped")
    parser.add_argument(
        "--secret_type",
        type=str,
        help="secret type",
        default="binary",
        choices=["binary", "ternary", "binomial", "gaussian"],
    )
    parser.add_argument(
        "--full_hw", type=int, help="full secret hamming weight", default=20
    )
    parser.add_argument(
        "--min_bf_hw",
        type=int,
        help="minimum brute force hamming weight (going in order)",
        default=1,
    )
    parser.add_argument(
        "--max_bf_hw",
        type=int,
        help="maximum brute force hamming weight (going in order)",
        default=5,
    )
    parser.add_argument("--seed", type=int, help="seed", default=0)
    parser.add_argument("--bf_max_data", type=int, help="max data", default=20000)
    parser.add_argument("--greedy_max_data", type=int, help="max data", default=None)
    parser.add_argument("--bf_dim", type=int, help="brute force dim", default=20)
    parser.add_argument("--keep_n_tops", type=int, help="keep n tops", default=10)
    parser.add_argument(
        "--check_every_n_batches", type=int, help="check every n batches", default=10000
    )
    parser.add_argument("--batch_size", type=int, help="batch size", default=4000)
    parser.add_argument(
        "--device",
        type=str,
        help="device, if multiple, work is split among them",
        default="cuda:0",
    )
    parser.add_argument(
        "--work_split_into",
        type=int,
        help="work split into how many workers?",
        default=1,
    )
    parser.add_argument(
        "--which_worker_am_i", type=int, help="which worker am i?", default=0
    )
    parser.add_argument("--tqdm", type=int, help="use tqdm", default=1)
    parser.add_argument("--exp_name", type=str, help="experiment name", default="test")
    parser.add_argument("--exp_id", type=str, default="", help="Experiment ID")
    parser.add_argument("--compile_bf", type=int, help="compile bf", default=1)
    parser.add_argument(
        "--mlwe_k",
        type=int,
        help="k=0 for LWE, k=1 for RLWE and k=2,3 for MLWE",
        default=0,
    )
    parser.add_argument(
        "--secret_window",
        type=int,
        help="If RLWE/MLWE, which window to bruteforce",
        default=0,
    )
    # You can use src/salsa/compute_optimal_mlwe_shift.py or use a random window in [0,n-1].
    args = parser.parse_args(default_args)
    return args


def worker(args, device, start, stop):
    if args.mlwe_k:
        data = MLWEData.from_files(
            path=args.path,
            hamming_weight=args.full_hw,
            seed=args.seed,
            mlwe_k=args.mlwe_k,
            secret_window=args.secret_window,
            bf_dim=args.bf_dim,
        )
        args.secret_window = data.secret_window
    else:
        data = Data.from_files(
            path=args.path,
            hamming_weight=args.full_hw,
            seed=args.seed,
        )
    if args.bf_max_data is None:
        args.bf_max_data = data.RA.shape[0]
    if args.greedy_max_data is None:
        args.greedy_max_data = data.RA.shape[0]

    attacker = Attacker(
        data,
        args.bf_dim,
        args.bf_max_data,
        args.greedy_max_data,
        keep_n_tops=args.keep_n_tops,
        check_every_n_batches=args.check_every_n_batches,
        batch_size=args.batch_size,
        use_tqdm=bool(args.tqdm),
        compile_bf=bool(args.compile_bf),
        secret_type=args.secret_type,
        mlwe_k=args.mlwe_k,
        secret_window=args.secret_window,
    )

    found_secret, candidates, bf_indices, full_cand = attacker.brute_force_worker(
        args.min_bf_hw, args.max_bf_hw, start, stop, device
    )

    # MARK: metrics logging
    try:
        # Prefer per-(h,seed) secret file (1D); secret.npy may contain many secrets (2D).
        gt_single_path = os.path.join(args.path, f"secret_{args.full_hw}_{args.seed}.npy")
        if os.path.isfile(gt_single_path):
            gt_secret = np.load(gt_single_path)
        else:
            gt_secret = np.load(os.path.join(args.path, "secret.npy"))
            if getattr(gt_secret, "ndim", 1) == 2:
                gt_secret = gt_secret[:, 0]
        if full_cand is not None:
            cand_array = full_cand.numpy().reshape(1, -1)
        else:
            cand_array = candidates.numpy()
        metrics = _summarize_candidates(gt_secret, cand_array, bf_indices)
        best_vec = metrics["best_vec"]
        logger.info(f"BEST ACCURACY - ALL/CRUEL/COOL: {metrics['best']['ALL']} / {metrics['best']['CRUEL']} / {metrics['best']['COOL']}")
        logger.info(f"AVERAGE ACCURACY - ALL/CRUEL/COOL: {metrics['avg']['ALL']} / {metrics['avg']['CRUEL']} / {metrics['avg']['COOL']}")
        logger.info(f"BEST ONES RECALL - ALL/CRUEL/COOL: {metrics['best']['ONES_ALL']} / {metrics['best']['ONES_CRUEL']} / {metrics['best']['ONES_COOL']}")
        logger.info(f"AVERAGE ONES RECALL - ALL/CRUEL/COOL: {metrics['avg']['ONES_ALL']} / {metrics['avg']['ONES_CRUEL']} / {metrics['avg']['ONES_COOL']}")

        # split display string
        def split_str(vec, bf_idx):
            cruel_mask = np.zeros(len(vec), dtype=bool)
            cruel_mask[bf_idx] = True
            cruel_part = "".join(map(lambda x: "1" if x != 0 else "0", vec[cruel_mask].astype(int)))
            cool_part = "".join(map(lambda x: "1" if x != 0 else "0", vec[~cruel_mask].astype(int)))
            return cruel_part, cool_part

        gt_cruel, gt_cool = split_str(gt_secret, bf_indices)
        best_cruel, best_cool = split_str(best_vec, bf_indices)
        logger.info(f"GROUND TRUTH | CRUEL: {gt_cruel} | COOL: {gt_cool}")
        logger.info(f"BEST CANDIDATE | CRUEL: {best_cruel} | COOL: {best_cool}")
        avg_vec = metrics["avg_vec"]
        avg_cruel, avg_cool = split_str(avg_vec, bf_indices)
        logger.info(f"AVERAGE CANDIDATE | CRUEL: {avg_cruel} | COOL: {avg_cool}")

        # Helpful debugging / tracking
        gt_bits = (np.asarray(gt_secret).reshape(-1) != 0)
        cand_bits = (np.asarray(best_vec).reshape(-1) != 0)
        mismatch = np.where(gt_bits != cand_bits)[0].tolist()
        logger.info(f"MISMATCH bits count: {len(mismatch)} (first 30 idx): {mismatch[:30]}")
        logger.info(f"GROUND TRUTH nonzeros idx: {np.where(gt_bits)[0].tolist()}")
        logger.info(f"BEST CANDIDATE nonzeros idx: {np.where(cand_bits)[0].tolist()}")

        def diff_bits(a: str, b: str) -> str:
            return "".join("^" if x != y else " " for x, y in zip(a, b))

        logger.info(
            f"DIFF | CRUEL: {diff_bits(gt_cruel, best_cruel)} | COOL: {diff_bits(gt_cool, best_cool)}"
        )
        logger.info(
            f"DIFF_AVG | CRUEL: {diff_bits(gt_cruel, avg_cruel)} | COOL: {diff_bits(gt_cool, avg_cool)}"
        )
    except Exception as e:
        logger.warning(f"metrics computation failed: {e}")

    if found_secret:
        # write a file
        with open("found_secret.txt", "w") as f:
            import json

            f.write(json.dumps(vars(args)))
    return found_secret


def calculate_work_idxs(args):
    n_work_full = sum(
        math.comb(args.bf_dim, hw) for hw in range(args.min_bf_hw, args.max_bf_hw + 1)
    )
    n_work_per_worker = math.ceil(n_work_full / args.work_split_into)
    assert args.which_worker_am_i < args.work_split_into
    start = args.which_worker_am_i * n_work_per_worker
    stop = min(start + n_work_per_worker, n_work_full)
    total_in_this_process = stop - start

    # split this work into devices
    devices = args.device.split(",")
    thresholds = [
        start + total_in_this_process * i // len(devices)
        for i in range(len(devices) + 1)
    ]
    return devices, thresholds, start, stop


def main(args):
    devices, thresholds, start, stop = calculate_work_idxs(args)
    global logger
    logger = initialize_exp(args)
    logger.info(
        f"It's me, worker {args.which_worker_am_i} out of {args.work_split_into} total workers"
    )
    logger.info(
        f"I have to do work from {start} to {stop}, split into {len(devices)} devices"
    )
    logger.info(f"Thresholds are {thresholds}")

    if "binary" in args.path:
        assert args.secret_type == "binary"
    elif "ternary" in args.path:
        assert args.secret_type == "ternary"
    elif "binomial" in args.path:
        assert args.secret_type == "binomial"
    elif "gaussian" in args.path:
        assert args.secret_type == "gaussian"

    start_time = time()
    success = False
    if len(devices) == 1:
        success = worker(args, devices[0], thresholds[0], thresholds[1])
    else:
        with Pool(len(devices)) as p:
            p.starmap(
                worker,
                [
                    (args, device, thresholds[i], thresholds[i + 1])
                    for i, device in enumerate(devices)
                ],
            )
    end_time = time()
    logger.info(f"Attack took {end_time - start_time} seconds")
    return success, end_time - start_time


if __name__ == "__main__":
    args = parse_args()
    main(args)
