  conda activate lattice_env
  export CNC_PARAMS_FILE=atk_params_fail.json  # heavier/harder params
  export CNC_MAX_RUNS=12                       # run up to 12 entries from fail list
  export CNC_MIN_TIMEOUT=240                   # shorter guardrail (~4 min) to surface fails
  export CNC_KEEP_STORE=1                      # keep store outputs for inspection/diagrams
  export PATH="$PATH:/path/to/flatter/build/bin"
  cd ~/Documents/SCIS2026/cool-chill-cruel-dev/cool-plus-cruel-equals-dual/repr-LWE-benchmarking/LWE-benchmarking
  python3 ../reproduce.py
