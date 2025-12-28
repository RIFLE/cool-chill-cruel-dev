#!/usr/bin/env bash
set -euo pipefail

# Runs the full pipeline (preproc + sample gen + attack) for a small sweep.
# Use caches to avoid rerunning preprocessing when possible.

conda activate lattice_env

export CNC_PARAMS_FILE="${CNC_PARAMS_FILE:-atk_params_custom_128_hw12.json}"
export CNC_MAX_RUNS="${CNC_MAX_RUNS:-1}"
export CNC_MIN_TIMEOUT="${CNC_MIN_TIMEOUT:-900}"
export CNC_KEEP_STORE="${CNC_KEEP_STORE:-1}"

# GPU safety knobs (tune for your GPU)
export CNC_BATCH_SIZE="${CNC_BATCH_SIZE:-4000}"
export CNC_GREEDY_MAX_DATA="${CNC_GREEDY_MAX_DATA:-50000}"
# export CNC_BF_MAX_DATA=20000

# Secret generation (change for new instances / harder cases)
export CNC_FORCE_NEW_SECRET="${CNC_FORCE_NEW_SECRET:-1}"
export CNC_NUM_SECRET_SEEDS="${CNC_NUM_SECRET_SEEDS:-1}"
export CNC_MIN_HW="${CNC_MIN_HW:-12}"
export CNC_MAX_HW="${CNC_MAX_HW:-12}"

# Preprocess seed stable by default so preproc is cacheable
export CNC_PREPROC_SEED="${CNC_PREPROC_SEED:-0}"

export PATH="$PATH:/path/to/flatter/build/bin"

# Sweep over AB seeds (change range as needed)
for SEED in 1 2 3; do
  export CNC_AB_SEED="$SEED"
  echo "=== Running AB seed: $CNC_AB_SEED ==="
  python3 ../reproduce.py
done


