## Cool & Cruel experiment procedure (quick notes)

This folder contains a wrapper (`reproduce.py`) that runs the full pipeline:

1) **Preprocess / reduce** a tiny-`A` matrix (`origA_*.npy`) → writes `data_*.prefix` / `data.prefix`
2) **Generate reduced samples + secrets** (`train_A.npy`, `train_b_*`, `secret_*`) using `generate_A_b.py`
3) **Run Cool&Cruel attack** (`src/cruel_cool/main.py`) and log metrics

### Where to run from
Run from:

```bash
cd cool-plus-cruel-equals-dual/repr-LWE-benchmarking/LWE-benchmarking
python3 ../reproduce.py
```

### Choosing which experiment to run
`reproduce.py` reads its experiment list from:

- `cool-plus-cruel-equals-dual/src/cnc/atk_params.json` (default)
- or override: `export CNC_PARAMS_FILE=<your_file>.json`

### Making a custom experiment (new A / new HW)
From `cool-plus-cruel-equals-dual/repr-LWE-benchmarking/`:

```bash
python3 make_cnc_params.py --out atk_params_custom.json --N 128 --logq 10 --hw 12 --sigma 3.2 --M 67 --num-secret-seeds 5
```

Then:

```bash
export CNC_PARAMS_FILE=atk_params_custom.json
python3 ../reproduce.py
```

### Key environment flags (most-used)
- **General**
  - `CNC_MAX_RUNS=1`: run only first entry in params file
  - `CNC_MIN_TIMEOUT=900`: minimum timeout (seconds) for preprocessing/attack
  - `CNC_KEEP_STORE=1`: keep `./store/<timestamp>/...` instead of deleting
  - `CNC_DISABLE_CACHE=1`: disable cache reuse

- **Secret generation controls**
  - `CNC_MIN_HW`, `CNC_MAX_HW`: override secret hamming range used by sample generation
  - `CNC_NUM_SECRET_SEEDS`: how many secret seeds to generate
  - `CNC_MAX_SAMPLES`: cap number of reduced samples generated (`train_A.npy` rows)
  - `CNC_AB_SEED`: seed passed to `generate_A_b.py` (set fixed for reproducibility)
  - `CNC_FORCE_NEW_SECRET=1`: force a fresh secret even if `INPUT_S` exists

- **Preprocess controls**
  - `CNC_PREPROC_SEED`: seed passed to preprocessing (default 0 is stable/cachable)
  - `CNC_CACHE_OVERWRITE=1`: allow overwriting existing cache entries (default: no overwrite)
  - `CNC_REQUIRE_PREPROC_CACHE=1`: fail fast if preproc cache is missing (safety)
  - `CNC_REQUIRE_SAMPLE_CACHE=1`: fail fast if sample cache is missing (safety)
  - **VarCut plot-limit behavior**
    - VarCut plotting uses a **persistent global counter** (`varcut_plot_counter.txt`), so plots may stop appearing once `counter >= CNC_VARCUT_PLOT_LIMIT`.
    - This is intentional (avoid spamming plots), but can surprise you across multiple runs.
    - Controls:
      - `CNC_VARCUT_PLOT_LIMIT` (default 50): maximum number of plots to emit
      - `CNC_VARCUT_RESET_PLOT_COUNTER=1`: reset the counter to 0 (next run will produce plots again)
      - `CNC_VARCUT_PLOT_COUNTER_SCOPE=global|per_run` (default global): store the counter in cwd vs per-run output dir
      - `CNC_VARCUT_PLOT_COUNTER_PATH=/path/to/file`: explicit counter path override
    - Note: we use a best-effort file lock, but avoid many parallel wrappers if you need exactly “first N” plots.

- **Attack safety knobs (GPU)**
  - `CNC_BATCH_SIZE` (default 4000)
  - `CNC_GREEDY_MAX_DATA` (default 50000)
  - `CNC_BF_MAX_DATA` (optional override; otherwise uses `bf_max_data` default in `cruel_cool/main.py`)
  - `CNC_SKIP_ATTACK=1`: stop after dataset generation/describe (useful for model training data)

- **TrainChill exporter**
  - `CNC_EXPORT_TRAINCHILL=1`: export per-instance chill dataset (`.npz` + `.json`) into `./trainchill_data/`
  - `CNC_TRAINCHILL_RESIDUAL_MODE=oracle|near_miss`: whether residual uses oracle cruel guess or near-miss
  - `CNC_TRAINCHILL_EXPORT_ALL_SEEDS=1`: export all generated secret seeds (default exports seed 0 only)
  - `instance_group_id`: stored in each meta json for leakage-safe splitting; derived as **md5 of `train_A.npy` contents** (stable across machines)
  - `CNC_TRAINCHILL_ENABLE_F4=1`: add optional F4-like **score-delta** features (note: thesis dual-bank scorer not implemented yet)
  - `CNC_TRAINCHILL_TFEAT=8|16|32`: probe-bank size used only when `CNC_TRAINCHILL_F4_MODE=rademacher` (default 16)
  - `CNC_TRAINCHILL_F4_MODE=std_delta|rademacher` (default `std_delta`)
    - `std_delta`: **no RNG**, exports direct scorer deltas using residual std under \(r \pm A_{:,j}\)
    - `rademacher`: RNG-derived ±1 probe bank, exports distance-to-integer summaries (experimental)
  - `CNC_TRAINCHILL_FEATURE_VERSION`: written into every meta json to prevent mixing datasets (default `trainchill_f_v1`)

### Baseline LR training
From `LWE-benchmarking/`:

```bash
python3 train_chill_lr.py --data_root ./trainchill_data --mode oracle --out_dir ./chill_lr_out
```

For a proper leakage-safe val/test split, you need many groups (distinct `train_A.npy`), e.g.:

```bash
# generates >=20 groups by varying CNC_PREPROC_SEED
./run_generate_dataset_groups.sh

# then train over all generated timestamps under that exp
python3 train_chill_lr.py --data_root ./trainchill_data/n128q1024 --mode oracle --out_dir ./chill_lr_out
```

Run ablation on the *same* exported dataset:

```bash
# F1–F4 (full)
python3 train_chill_lr.py --data_root ./trainchill_data --mode oracle --out_dir ./chill_lr_out_f4

# F1–F3 (drop f4_* columns)
python3 train_chill_lr.py --data_root ./trainchill_data --mode oracle --drop_f4 1 --out_dir ./chill_lr_out_f3
```

### Re-running only the attack (no preprocessing)
If you ran with `CNC_KEEP_STORE=1`, you can re-run the attack directly (same samples):

1. Find the command in `./log.txt` (it prints the `python3 src/cruel_cool/main.py ... --path ./store/.../ternary_secrets_hX_Y/ ...` line)
2. Re-run that command. This does **not** redo preprocessing or sample generation.

### Output files
- `./log.txt`: full wrapper log + attack output
- `./results_log.txt`: append-only verbose JSON dump (includes captured logs)
- `./results_summary.jsonl`: append-only minimal JSON lines (good for plotting later)
- `./preproc_cache/`: cached preprocessing results
- `./sample_cache/`: cached generated reduced samples / secrets
- `./store/<timestamp>/...`: per-run artifacts (only kept when `CNC_KEEP_STORE=1`)


