#!/usr/bin/env python3
"""
Helper to create custom C&C parameter files and (optionally) new A/secret inputs.

This writes a JSON file into cool-plus-cruel-equals-dual/src/cnc/ that can be used via:

  export CNC_PARAMS_FILE=<the-json-you-created>
  cd repr-LWE-benchmarking/LWE-benchmarking
  python3 ../reproduce.py

The intent is to make it easy to:
- generate a fresh A (matrix) for a chosen N,Q (dimension/modulus),
- force generate_A_b.py to generate a fresh secret of your chosen HW by passing a
  non-existent secret_path (see CNC_FORCE_NEW_SECRET too).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Optional

import numpy as np


def _resolve_into_cnc_dir(cnc_dir: Path, p: str) -> Path:
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = (cnc_dir / path).resolve()
    return path


def _ensure_under_custom_dir(src: Path, custom_dir: Path) -> Path:
    """
    If src is outside custom_dir, copy it in so params stay portable.
    Returns the final path.
    """
    src = src.resolve()
    try:
        src.relative_to(custom_dir.resolve())
        return src
    except ValueError:
        custom_dir.mkdir(parents=True, exist_ok=True)
        dst = custom_dir / src.name
        if dst.exists():
            # avoid overwriting existing files
            stem = dst.stem
            suffix = dst.suffix
            i = 1
            while True:
                cand = custom_dir / f"{stem}_{i}{suffix}"
                if not cand.exists():
                    dst = cand
                    break
                i += 1
        shutil.copy2(src, dst)
        return dst


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create custom atk_params JSON + inputs.")

    parser.add_argument("--out", default="atk_params_custom.json", help="Output JSON filename (written into src/cnc/).")
    parser.add_argument("--tag", default="", help="Optional tag appended to generated filenames.")

    parser.add_argument("--N", type=int, required=True, help="Secret dimension (N).")
    q_group = parser.add_mutually_exclusive_group(required=True)
    q_group.add_argument("--Q", type=int, help="Modulus Q.")
    q_group.add_argument("--logq", type=int, help="log2(Q). Q will be computed as 2**logq.")

    parser.add_argument("--M", type=int, default=-1, help="Preprocess sample count m (passed to preprocess.py).")
    parser.add_argument("--mlwe-k", type=int, default=0, dest="mlwe_k", help="MLWE_k (0 for LWE).")

    # Secret distribution / difficulty knobs
    parser.add_argument("--hw", type=int, required=True, help="Target Hamming weight (used by generate_A_b.py).")
    # Default to sparse-binary (0/1) as used in CCC thesis notes; override if needed.
    parser.add_argument("--secret-type", default="binary", choices=["binary", "ternary", "gaussian", "binomial"])
    parser.add_argument("--sigma", type=float, default=3.2, help="Noise sigma for generate_A_b.py.")
    parser.add_argument("--num-secret-seeds", type=int, default=1, help="Number of secret seeds to generate.")

    # Reduction / preprocessing knobs
    parser.add_argument("--float-type", default="double", help="FPLLL float type (e.g. double, dd, mpfr_...).")
    parser.add_argument("--lll-penalty", type=int, default=10, help="LLL penalty (omega).")
    parser.add_argument("--thresholds", default="0.783,0.783001,0.7831", help="Preprocess thresholds string.")
    parser.add_argument("--bkz1", type=int, default=30, help="BKZ block size (phase 1).")
    parser.add_argument("--bkz2", type=int, default=40, help="BKZ block size (phase 2).")

    parser.add_argument("--preproc-timeout", type=int, default=900, help="Preprocess timeout seconds.")
    parser.add_argument("--cnc-timeout", type=int, default=900, help="Attack timeout seconds.")

    # Input A handling
    parser.add_argument("--use-existing-a", default="", help="Path to existing origA .npy (absolute or relative to src/cnc/).")
    parser.add_argument("--a-rows", type=int, default=0, help="Rows for generated A (0 => default 2*N).")
    parser.add_argument("--a-seed", type=int, default=-1, help="Seed for generated A (-1 => random).")

    # Secret handling
    parser.add_argument(
        "--secret-mode",
        default="generate",
        choices=["generate", "existing"],
        help="If 'generate', write a non-existent INPUT_S so generate_A_b.py makes a new secret.",
    )
    parser.add_argument("--use-existing-s", default="", help="Path to existing secret .npy (absolute or relative to src/cnc/).")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Layout:
    # .../cool-plus-cruel-equals-dual/repr-LWE-benchmarking/make_cnc_params.py
    # repo_root = .../cool-plus-cruel-equals-dual
    repo_root = Path(__file__).resolve().parents[1]
    cnc_dir = (repo_root / "src" / "cnc").resolve()
    custom_dir = cnc_dir / "custom"
    custom_dir.mkdir(parents=True, exist_ok=True)

    Q = args.Q if args.Q is not None else (2 ** int(args.logq))
    N = int(args.N)

    # --- Prepare INPUT_A
    input_a_path: Optional[Path] = None
    if args.use_existing_a:
        candidate = _resolve_into_cnc_dir(cnc_dir, args.use_existing_a)
        if not candidate.exists():
            raise SystemExit(f"ERROR: --use-existing-a not found: {candidate}")
        input_a_path = _ensure_under_custom_dir(candidate, custom_dir)
    else:
        a_seed = args.a_seed
        if a_seed < 0:
            a_seed = int.from_bytes(np.random.bytes(4), "little")
        rows = int(args.a_rows) if int(args.a_rows) > 0 else 2 * N
        if args.M and args.M > 0:
            rows = max(rows, int(args.M))

        rng = np.random.default_rng(a_seed)
        A = rng.integers(0, Q, size=(rows, N), dtype=np.int64)
        tag = f"_{args.tag}" if args.tag else ""
        a_name = f"origA_custom_N{N}_Q{Q}_rows{rows}_seed{a_seed}{tag}.npy"
        input_a_path = custom_dir / a_name
        np.save(input_a_path, A)

    # --- Prepare INPUT_S
    if args.secret_mode == "existing":
        if not args.use_existing_s:
            raise SystemExit("ERROR: --secret-mode existing requires --use-existing-s")
        candidate = _resolve_into_cnc_dir(cnc_dir, args.use_existing_s)
        if not candidate.exists():
            raise SystemExit(f"ERROR: --use-existing-s not found: {candidate}")
        input_s_path = _ensure_under_custom_dir(candidate, custom_dir)
        input_s_rel = str(input_s_path.relative_to(cnc_dir))
    else:
        # Force secret generation by pointing to a non-existent file.
        tag = f"_{args.tag}" if args.tag else ""
        input_s_rel = f"custom/__GENERATE_SECRET_N{N}_Q{Q}_hw{args.hw}{tag}.npy"
        # (Do not create the file.)

    input_a_rel = str(input_a_path.relative_to(cnc_dir))

    out_path = Path(args.out).expanduser()
    if not out_path.is_absolute():
        out_path = cnc_dir / out_path
    out_path = out_path.resolve()

    param = {
        "N": N,
        "Q": int(Q),
        "MLWE_k": int(args.mlwe_k),
        "HW": int(args.hw),
        "SECR_DISTR": args.secret_type,
        "SIGMA": float(args.sigma),
        "FLOAT_TYPE": args.float_type,
        "LLL_PENALTY": int(args.lll_penalty),
        "THRESHOLDS": args.thresholds,
        "BKZ_BLOCK_SIZE": int(args.bkz1),
        "BKZ_BLOCK_SIZE2": int(args.bkz2),
        "PREPROC_TIMEOUT": int(args.preproc_timeout),
        "CNC_TIMEOUT": int(args.cnc_timeout),
        "INPUT_A": input_a_rel,
        "INPUT_S": input_s_rel,
        "M": int(args.M),
        "NUM_SECRET_SEEDS": int(args.num_secret_seeds),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump([param], f, indent=2)

    print("Wrote:")
    print(f"  params: {out_path}")
    print(f"  INPUT_A: {cnc_dir / input_a_rel}")
    print(f"  INPUT_S: {cnc_dir / input_s_rel} ({args.secret_mode})")
    print()
    print("Run:")
    print(f"  export CNC_PARAMS_FILE={out_path.name}")
    if args.secret_mode == "generate":
        print("  export CNC_FORCE_NEW_SECRET=1   # ignore any existing secret file")
        print("  export CNC_AB_SEED=-1           # new secret each run")
    print("  cd repr-LWE-benchmarking/LWE-benchmarking")
    print("  python3 ../reproduce.py")


if __name__ == "__main__":
    main()


