#!/usr/bin/env bash
set -euo pipefail

# Generates (and caches) reduced samples + secrets, then stops before the attack.
# This is useful for building training datasets.

# conda activate lattice_env

# Which params JSON to use (under cool-plus-cruel-equals-dual/src/cnc/)
export CNC_PARAMS_FILE="${CNC_PARAMS_FILE:-atk_params_custom_128_hw12.json}"

# Run only first entry by default
export CNC_MAX_RUNS="${CNC_MAX_RUNS:-1}"

# Keep artifacts for inspection
export CNC_KEEP_STORE="${CNC_KEEP_STORE:-1}"

# Don’t run attack
export CNC_SKIP_ATTACK=1

# Export TrainChill dataset (Alg.2 Set1)
export CNC_EXPORT_TRAINCHILL="${CNC_EXPORT_TRAINCHILL:-1}"
export CNC_TRAINCHILL_RESIDUAL_MODE="${CNC_TRAINCHILL_RESIDUAL_MODE:-oracle}"

# Secret generation knobs (edit as needed)
export CNC_FORCE_NEW_SECRET="${CNC_FORCE_NEW_SECRET:-1}"
export CNC_AB_SEED="${CNC_AB_SEED:-12345}"          # fixed -> reproducible dataset
export CNC_NUM_SECRET_SEEDS="${CNC_NUM_SECRET_SEEDS:-5}"
export CNC_MIN_HW="${CNC_MIN_HW:-12}"
export CNC_MAX_HW="${CNC_MAX_HW:-12}"
export CNC_MAX_SAMPLES="${CNC_MAX_SAMPLES:-200000}"

# Preprocessing knobs (seed=0 is stable/cachable)
export CNC_PREPROC_SEED="${CNC_PREPROC_SEED:-0}"

# Optional safety: refuse to recompute if cache missing
# export CNC_REQUIRE_PREPROC_CACHE=1

export PATH="$PATH:/path/to/flatter/build/bin"

python3 ../reproduce.py


