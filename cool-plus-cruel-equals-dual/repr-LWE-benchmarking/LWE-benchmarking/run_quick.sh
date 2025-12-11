  conda activate lattice_env
  export CNC_MAX_RUNS=1      # first param only
  export CNC_MIN_TIMEOUT=1200 # kill preprocessing/attack after 10 min
  export PATH="$PATH:/path/to/flatter/build/bin"
  cd ~/Documents/SCIS2026/cool-chill-cruel-dev/cool-plus-cruel-equals-dual/repr-LWE-benchmarking/LWE-benchmarking
  python3 ../reproduce.py