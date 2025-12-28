  conda activate lattice_env
  export CNC_MAX_RUNS=12       # iterate over more seeds to populate cache
  export CNC_MIN_TIMEOUT=720   # ~12 min guardrail per stage
  export CNC_KEEP_STORE=1      # keep full store outputs (preproc + samples) for inspection
  export PATH="$PATH:/path/to/flatter/build/bin"
  cd ~/Documents/SCIS2026/cool-chill-cruel-dev/cool-plus-cruel-equals-dual/repr-LWE-benchmarking/LWE-benchmarking
  python3 ../reproduce.py
