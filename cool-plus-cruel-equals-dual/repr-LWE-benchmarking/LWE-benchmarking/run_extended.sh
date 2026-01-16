#!/usr/bin/env bash
# Extended batch: harder params (~8 entries), ~30 min cap per run => ~4h total worst-case.

set -eo pipefail

# Ensure conda is initialized (define the shell function if missing)
if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found on PATH; please load it manually."
  exit 1
fi
if ! type conda 2>/dev/null | grep -q "shell function"; then
  if [ -f "$HOME/Applications/miniconda3/etc/profile.d/conda.sh" ]; then
    . "$HOME/Applications/miniconda3/etc/profile.d/conda.sh"
  else
    eval "$("$(command -v conda)" shell.bash hook)"
  fi
fi

# Avoid MKL unbound variable issues during activation under set -u; temporarily relax it.
set +u
conda activate lattice_env
set -u
export CNC_PARAMS_FILE=atk_params_diverse.json
export CNC_MAX_RUNS=6  # or fewer if you want to subset
bash run_extended.sh   # or run_sets_save.sh, etc.


# export CNC_PARAMS_FILE=atk_params_extended.json
# export CNC_MAX_RUNS=8           # run all extended entries
export CNC_MIN_TIMEOUT=900      # 15 min guardrail per stage
export CNC_KEEP_STORE=1         # retain store outputs
export CNC_BATCH_SIZE=4000      # GPU-safe defaults
export CNC_GREEDY_MAX_DATA=50000
# export CNC_BF_MAX_DATA=20000   # optionally uncomment to clamp further
export PATH="$PATH:/path/to/flatter/build/bin"

cd ~/Documents/SCIS2026/cool-chill-cruel-dev/cool-plus-cruel-equals-dual/repr-LWE-benchmarking/LWE-benchmarking
python3 ../reproduce.py
