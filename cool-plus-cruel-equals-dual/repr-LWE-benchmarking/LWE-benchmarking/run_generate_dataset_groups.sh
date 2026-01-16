#!/usr/bin/env bash
set -euo pipefail

# Generate many TrainChill groups (distinct reduced A / train_A.npy) for proper
# leakage-safe train/val/test splitting.
#
# Strategy: vary CNC_PREPROC_SEED to force distinct preprocessing outputs -> distinct train_A.npy.
# Each run exports TrainChill (oracle by default) and keeps store artifacts.
#
# Usage (from LWE-benchmarking/):
#   bash run_generate_dataset_groups.sh
#
# Overrides:
#   CNC_PARAMS_FILE=...                     (under ../../src/cnc/)
#   CNC_PREPROC_SEED_START=0
#   CNC_PREPROC_SEED_COUNT=20              (>=20 recommended)
#   CNC_TRAINCHILL_RESIDUAL_MODE=oracle|near_miss

export CNC_PARAMS_FILE="${CNC_PARAMS_FILE:-atk_params_custom_128_hw12.json}"
export CNC_MAX_RUNS="${CNC_MAX_RUNS:-1}"
export CNC_KEEP_STORE="${CNC_KEEP_STORE:-1}"

# dataset-only
export CNC_SKIP_ATTACK=1

# TrainChill export
export CNC_EXPORT_TRAINCHILL="${CNC_EXPORT_TRAINCHILL:-1}"
export CNC_TRAINCHILL_RESIDUAL_MODE="${CNC_TRAINCHILL_RESIDUAL_MODE:-oracle}"
export CNC_TRAINCHILL_EXPORT_ALL_SEEDS="${CNC_TRAINCHILL_EXPORT_ALL_SEEDS:-1}"
export CNC_TRAINCHILL_ENABLE_F4="${CNC_TRAINCHILL_ENABLE_F4:-1}"
export CNC_TRAINCHILL_F4_MODE="${CNC_TRAINCHILL_F4_MODE:-std_delta}"
export CNC_TRAINCHILL_FEATURE_VERSION="${CNC_TRAINCHILL_FEATURE_VERSION:-trainchill_f_v1}"

start="${CNC_PREPROC_SEED_START:-0}"
count="${CNC_PREPROC_SEED_COUNT:-20}"

echo "Generating ${count} groups starting at preproc_seed=${start}"
echo "Params: ${CNC_PARAMS_FILE}"
echo "Residual mode: ${CNC_TRAINCHILL_RESIDUAL_MODE}"

for ((i=0; i<count; i++)); do
  seed=$((start + i))
  echo
  echo "=== GROUP ${i}/${count} | CNC_PREPROC_SEED=${seed} ==="
  # Deterministic secrets per group unless overridden
  CNC_PREPROC_SEED="${seed}" CNC_AB_SEED="$((100000 + seed))" python3 ../reproduce.py
done


