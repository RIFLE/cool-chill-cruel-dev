#!/usr/bin/env bash
# Retry a single heavy entry with longer timeouts (e.g., HW=16 case).

set -eo pipefail

# Ensure conda is initialized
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

set +u
conda activate lattice_env
set -u

# Point to the extended params; limit to first entry or adjust below.
export CNC_PARAMS_FILE=atk_params_extended.json
export CNC_MAX_RUNS=8          # run all extended entries with the longer cap
export CNC_MIN_TIMEOUT=3600    # 1 hour cap per stage
export CNC_KEEP_STORE=1        # keep store outputs
export CNC_BATCH_SIZE=3000
export CNC_GREEDY_MAX_DATA=40000
export CNC_BF_MAX_DATA=20000
export CNC_DISABLE_CACHE=1     # force fresh preprocess/samples

export PATH="$PATH:/path/to/flatter/build/bin"

cd ~/Documents/SCIS2026/cool-chill-cruel-dev/cool-plus-cruel-equals-dual/repr-LWE-benchmarking/LWE-benchmarking
python3 ../reproduce.py
