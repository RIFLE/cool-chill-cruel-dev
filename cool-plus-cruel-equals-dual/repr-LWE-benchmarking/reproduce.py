"""
conda activate lattice_env
need flatter in PATH
"""

import multiprocessing
import subprocess
from subprocess import PIPE
from io import StringIO
from time import time, sleep
import os
import json
import signal
import sys
import shutil
import re
import hashlib
import glob
import numpy as np


NPROC = int(multiprocessing.cpu_count()) - 2
LOGFILE = "./log.txt"
RESULTS_LOGFILE = "./results_log.txt"
SUMMARY_LOGFILE = "./results_summary.jsonl"


# MARK: CCC VarCut (per-instance, smoothed v_j) helpers
def _center_mod_q(x: np.ndarray, q: int) -> np.ndarray:
    """Map Z_q representative to (-q/2, q/2] as int64."""
    return (x + q // 2) % q - q // 2


def _moving_average_edge(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x.astype(float)
    w = int(w)
    pad = w // 2
    xpad = np.pad(x.astype(float), (pad, pad), mode="edge")
    kernel = np.ones(w, dtype=float) / float(w)
    return np.convolve(xpad, kernel, mode="valid")


def _std_per_col_centered_memmap(npy_path: str, q: int, chunk_rows: int = 50000) -> np.ndarray:
    """
    Compute per-column stddev of centered train_A.npy without loading everything into RAM.
    Uses a chunked parallel-variance combine (ddof=0).
    """
    X = np.load(npy_path, mmap_mode="r")
    if X.ndim != 2:
        raise ValueError(f"expected 2D array in {npy_path}, got shape {getattr(X, 'shape', None)}")
    n_rows, n_cols = X.shape
    count = 0
    mean = np.zeros(n_cols, dtype=np.float64)
    M2 = np.zeros(n_cols, dtype=np.float64)

    for start in range(0, n_rows, chunk_rows):
        stop = min(start + chunk_rows, n_rows)
        chunk = np.asarray(X[start:stop], dtype=np.int64)
        k = chunk.shape[0]
        if k == 0:
            continue
        centered = _center_mod_q(chunk, q).astype(np.float64)
        chunk_mean = centered.mean(axis=0)
        chunk_M2 = ((centered - chunk_mean) ** 2).sum(axis=0)
        if count == 0:
            mean = chunk_mean
            M2 = chunk_M2
            count = k
        else:
            tot = count + k
            delta = chunk_mean - mean
            mean = mean + delta * (k / tot)
            M2 = M2 + chunk_M2 + (delta ** 2) * (count * k / tot)
            count = tot

    if count == 0:
        raise ValueError(f"no rows in {npy_path}")
    var = M2 / float(count)
    return np.sqrt(var)


def _segments(idxs: list[int]) -> list[list[int]]:
    if not idxs:
        return []
    idxs = sorted(idxs)
    segs: list[list[int]] = []
    s = p = idxs[0]
    for i in idxs[1:]:
        if i == p + 1:
            p = i
        else:
            segs.append([s, p])
            s = p = i
    segs.append([s, p])
    return segs


def compute_varcut_for_trainA(
    train_a_npy: str,
    q: int,
    *,
    smooth_w: int,
    plateau_p: int,
    alpha: float,
    beta: float,
    chill_min: int,
    chill_max: int,
    cruel_max: int | None = None,
    adjust_step: float,
    adjust_max_iter: int,
) -> dict:
    """
    Returns a dict with v_raw/v_smooth, thresholds, and index sets.
    """
    # Guard small-n parameters
    smooth_w = int(max(1, smooth_w))
    plateau_p = int(max(1, plateau_p))

    std_cols = _std_per_col_centered_memmap(train_a_npy, q)
    v_raw = std_cols / float(q)
    n = int(v_raw.shape[0])
    if smooth_w > n:
        smooth_w = n if (n % 2 == 1) else max(1, n - 1)
    v_smooth = _moving_average_edge(v_raw, smooth_w)

    p = max(1, min(int(plateau_p), n))
    v_head = float(np.median(v_raw[:p]))
    v_tail = float(np.median(v_raw[-p:]))
    delta = v_head - v_tail

    alpha0, beta0 = float(alpha), float(beta)

    def build_sets(a: float, b: float):
        if delta <= 1e-12:
            tc = v_head
            th = v_head
        else:
            tc = v_tail + a * delta
            th = v_tail + b * delta
        cruel = np.where(v_smooth >= tc)[0].tolist()
        cool = np.where(v_smooth <= th)[0].tolist()
        chill = sorted(list(set(range(n)) - set(cruel) - set(cool)))
        return tc, th, cruel, chill, cool

    tc, th, Icr, Ich, Ico = build_sets(alpha, beta)

    guardrail = {"tiny_chill": False, "huge_chill": False, "alpha_beta_adjusted": False}

    # Tiny chill => degrade to 2-zone by merging chill into cool
    if len(Ich) < int(chill_min):
        guardrail["tiny_chill"] = True
        Ich = []
        Ico = sorted(list(set(range(n)) - set(Icr)))

    # Huge chill => tighten by shrinking band (alpha down, beta up) until within cap
    if len(Ich) > int(chill_max):
        guardrail["huge_chill"] = True
        min_gap = 0.05
        for _ in range(int(adjust_max_iter)):
            a2 = alpha - float(adjust_step)
            b2 = beta + float(adjust_step)
            if a2 <= b2 + min_gap:
                break
            alpha, beta = a2, b2
            tc, th, Icr2, Ich2, Ico2 = build_sets(alpha, beta)
            if len(Ich2) < int(chill_min):
                # would collapse chill; stop and use 2-zone degrade
                Ich = []
                Icr = Icr2
                Ico = sorted(list(set(range(n)) - set(Icr)))
                guardrail["alpha_beta_adjusted"] = True
                break
            Icr, Ich, Ico = Icr2, Ich2, Ico2
            guardrail["alpha_beta_adjusted"] = True
            if len(Ich) <= int(chill_max):
                break

    # MARK: optional cap on Icruel size (Stage-1 feasibility guardrail)
    # This is *disabled by default*; enable via CNC_CRUEL_MAX_SIZE / CNC_VARCUT_CRUEL_MAX_SIZE.
    icruel_before_cap = None
    if cruel_max is not None:
        cruel_max = int(max(1, cruel_max))
        if len(Icr) > cruel_max:
            guardrail["huge_cruel"] = True
            guardrail["cruel_capped"] = True
            icruel_before_cap = sorted(Icr)
            moved = icruel_before_cap[cruel_max:]
            Icr = icruel_before_cap[:cruel_max]
            # push the tail into chill (so Chill model can learn/predict it), then re-partition.
            Ich = sorted(set(Ich).union(moved))
            Ico = sorted(list(set(range(n)) - set(Icr) - set(Ich)))
        else:
            guardrail["cruel_capped"] = False
    else:
        guardrail["cruel_capped"] = False

    # If non-contiguous chill, trim to largest contiguous "middle" segment (CCC assumption).
    old_Ich = Ich[:]
    segs = _segments(Ich)
    non_contiguous = len(segs) > 1
    trimmed_non_contiguous = False
    if non_contiguous:
        # pick largest segment; tie-break by closeness to middle
        mid = (n - 1) / 2.0
        def seg_key(seg):
            a, b = seg
            length = b - a + 1
            center = (a + b) / 2.0
            return (length, -abs(center - mid))
        best_seg = max(segs, key=seg_key)
        a, b = best_seg
        Ich = [i for i in Ich if a <= i <= b]
        removed = sorted(set(old_Ich) - set(Ich))
        if removed:
            trimmed_non_contiguous = True
            # reassign removed chill indices to cruel/cool based on side of kept segment
            for idx in removed:
                if idx < a:
                    Icr.append(idx)
                else:
                    Ico.append(idx)
            Icr = sorted(set(Icr))
            Ico = sorted(set(Ico))
        segs = _segments(Ich)
        non_contiguous = len(segs) > 1  # should now be False unless empty/singletons

    # Build an explicit permutation that groups zones: [cruel | chill | cool]
    perm_zoned = sorted(Icr) + sorted(Ich) + sorted(Ico)
    perm_zoned_inv = [0] * n
    for new_pos, old_idx in enumerate(perm_zoned):
        perm_zoned_inv[old_idx] = new_pos

    return {
        "q": int(q),
        "n": n,
        "smooth_w": int(smooth_w),
        "plateau_p": int(p),
        "alpha_init": alpha0,
        "beta_init": beta0,
        "alpha_final": float(alpha),
        "beta_final": float(beta),
        "adjusted_alpha_beta": bool(guardrail.get("alpha_beta_adjusted")),
        "cruel_max": int(cruel_max) if cruel_max is not None else None,
        "icruel_before_cap": icruel_before_cap,
        "v_head": v_head,
        "v_tail": v_tail,
        # thresholds in v-space (dimensionless) and q-space
        "t_c": float(tc),
        "t_h": float(th),
        "T_c": float(tc) * float(q),
        "T_h": float(th) * float(q),
        # index-space convention: all I* are in the current column order of train_A.npy ("profile order")
        "index_space": "train_A_profile",
        "Icruel": sorted(Icr),
        "Ichill": sorted(Ich),
        "Icool": sorted(Ico),
        "sizes": {"cruel": len(Icr), "chill": len(Ich), "cool": len(Ico)},
        "guardrail": guardrail,
        "non_contiguous_chill": non_contiguous,
        "trimmed_non_contiguous_chill": trimmed_non_contiguous,
        "ichill_before_trim": old_Ich if trimmed_non_contiguous else None,
        "chill_segments": segs,
        "perm_zoned": perm_zoned,
        "perm_zoned_inv": perm_zoned_inv,
        "v_raw": v_raw.tolist(),
        "v_smooth": v_smooth.tolist(),
    }


def maybe_write_varcut_outputs(
    varcut: dict,
    *,
    exp_output_dir: str,
    sample_dump_dir: str,
    logfile,
    timestamp: str,
) -> None:
    """
    Write varcut.json always. Write var_profile.png for first N instances globally.
    """
    os.makedirs(exp_output_dir, exist_ok=True)
    os.makedirs(sample_dump_dir, exist_ok=True)

    # Always write JSON
    varcut_path_root = os.path.join(exp_output_dir, "varcut.json")
    varcut_path_sample = os.path.join(sample_dump_dir, "varcut.json")
    for p in (varcut_path_root, varcut_path_sample):
        try:
            with open(p, "w") as f:
                json.dump(varcut, f, indent=2)
            logfile.writelines([f"Wrote varcut.json at {p}\n"])
        except Exception as exc:
            logfile.writelines([f"Warning: failed to write varcut.json at {p}: {exc}\n"])

    # Plot only for first N instances (persistent counter in cwd)
    limit = int(os.environ.get("CNC_VARCUT_PLOT_LIMIT", 50))
    # Global plot counter is persistent across runs; this is intentional to avoid spamming plots,
    # but can surprise users when no plots appear after reaching the limit.
    #
    # Controls:
    # - CNC_VARCUT_PLOT_COUNTER_SCOPE=global|per_run (default global)
    # - CNC_VARCUT_PLOT_COUNTER_PATH=/path/to/file (overrides scope)
    # - CNC_VARCUT_RESET_PLOT_COUNTER=1 (reset counter to 0 before applying limit)
    counter_path = os.environ.get("CNC_VARCUT_PLOT_COUNTER_PATH")
    if not counter_path:
        scope = str(os.environ.get("CNC_VARCUT_PLOT_COUNTER_SCOPE", "global")).strip().lower()
        if scope in ("per_run", "run", "local"):
            counter_path = os.path.join(exp_output_dir, "varcut_plot_counter.txt")
        else:
            counter_path = os.path.join(os.getcwd(), "varcut_plot_counter.txt")

    reset_counter = bool(int(os.environ.get("CNC_VARCUT_RESET_PLOT_COUNTER", "0")))

    # Note: under parallel runs, a naive counter can race; use a best-effort file lock on Linux.
    count = 0
    try:
        import fcntl  # linux-only
        if reset_counter:
            try:
                with open(counter_path, "a+") as f:
                    fcntl.flock(f, fcntl.LOCK_EX)
                    f.seek(0)
                    f.truncate()
                    f.write("0")
                    f.flush()
                    fcntl.flock(f, fcntl.LOCK_UN)
                logfile.writelines([f"VarCut plot counter reset at {counter_path}\n"])
            except Exception as exc:
                logfile.writelines([f"Warning: failed to reset VarCut plot counter: {exc}\n"])
        with open(counter_path, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            raw = f.read().strip()
            count = int(raw) if raw else 0
            if count >= limit:
                logfile.writelines([f"VarCut plot skipped (counter {count} >= limit {limit})\n"])
                return
            # reserve a slot now (prevents races)
            f.seek(0)
            f.truncate()
            f.write(str(count + 1))
            f.flush()
            fcntl.flock(f, fcntl.LOCK_UN)
    except Exception:
        # fallback (may race)
        if reset_counter:
            try:
                with open(counter_path, "w") as f:
                    f.write("0")
                logfile.writelines([f"VarCut plot counter reset at {counter_path}\n"])
            except Exception as exc:
                logfile.writelines([f"Warning: failed to reset VarCut plot counter: {exc}\n"])
        try:
            with open(counter_path, "r") as f:
                count = int(f.read().strip() or "0")
        except Exception:
            count = 0
        if count >= limit:
            logfile.writelines([f"VarCut plot skipped (counter {count} >= limit {limit})\n"])
            return

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa

        v_raw = np.asarray(varcut.get("v_raw", []), dtype=float)
        v_smooth = np.asarray(varcut.get("v_smooth", []), dtype=float)
        n = int(varcut.get("n", len(v_raw)))
        x = np.arange(n)

        plt.figure(figsize=(10, 4))
        if len(v_raw):
            plt.plot(x, v_raw, label="v_j raw", linewidth=1.0, alpha=0.6)
        if len(v_smooth):
            plt.plot(x, v_smooth, label="v_j smooth", linewidth=1.5)
        tc = float(varcut.get("t_c", 0.0))
        th = float(varcut.get("t_h", 0.0))
        plt.axhline(tc, linestyle="--", linewidth=1.0, label=f"t_c={tc:.4f}")
        plt.axhline(th, linestyle="--", linewidth=1.0, label=f"t_h={th:.4f}")
        plt.title(f"VarCut profile ({timestamp})")
        plt.xlabel("column j")
        plt.ylabel("v_j = sd(center(A_red[:,j])) / q")
        plt.legend(loc="best", fontsize=8)
        plt.tight_layout()

        png_path = os.path.join(exp_output_dir, "var_profile.png")
        plt.savefig(png_path, dpi=200)
        plt.close()
        logfile.writelines([f"Wrote var_profile.png at {png_path}\n"])
    except Exception as exc:
        logfile.writelines([f"Warning: failed to write var_profile.png: {exc}\n"])


# MARK: TrainChill (Alg.2) exporter helpers
def _file_md5(path: str, *, chunk_bytes: int = 1 << 20) -> str:
    """
    Return md5 hex digest of file contents, streamed in chunks.
    Used for leakage-safe grouping by *data* (not filesystem paths).
    """
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(int(chunk_bytes))
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _cache_md5(parts: list) -> str:
    """
    Stable md5 cache-key helper.
    IMPORTANT: keep delimiter and stringification stable; tests rely on this.
    """
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()


def _cache_has_file(root: str, filename: str) -> bool:
    """
    Best-effort cache completeness check (recursive).
    Used to avoid treating partially-created cache dirs as valid.
    """
    try:
        pat = os.path.join(str(root), "**", str(filename))
        return bool(glob.glob(pat, recursive=True))
    except Exception:
        return False


def compute_preproc_cache_key(
    *,
    INPUT_A: str,
    N: int,
    Q: int,
    M: int,
    preproc_seed: int,
    LLL_PENALTY: int,
    THRESHOLDS: str,
    FLOAT_TYPE: str,
    BKZ_BLOCK_SIZE: int,
    BKZ_BLOCK_SIZE2: int,
) -> str:
    """
    Preprocessing cache key: depends on A + reduction params.
    """
    return _cache_md5(
        [
            INPUT_A,
            N,
            Q,
            M,
            preproc_seed,
            LLL_PENALTY,
            THRESHOLDS,
            FLOAT_TYPE,
            BKZ_BLOCK_SIZE,
            BKZ_BLOCK_SIZE2,
        ]
    )


def compute_sample_cache_key(
    *,
    preproc_cache_key: str,
    secret_path_for_ab: str,
    MIN_HW: int,
    MAX_HW: int,
    SECR_DISTR: str,
    SIGMA: float,
    num_secret_seeds: int,
    ab_seed: int,
    max_samples: str | None,
) -> str:
    """
    Sample cache key: depends on preprocessing + secret-generation params.
    """
    return _cache_md5(
        [
            preproc_cache_key,
            secret_path_for_ab,
            MIN_HW,
            MAX_HW,
            SECR_DISTR,
            SIGMA,
            num_secret_seeds,
            ab_seed,
            max_samples or "",
        ]
    )


def _compute_residual_oracle(
    train_a_path: str,
    train_b_path: str,
    secret: np.ndarray,
    Icruel: list[int],
    q: int,
    *,
    chunk_rows: int = 50000,
) -> np.ndarray:
    A = np.load(train_a_path, mmap_mode="r")
    b = np.asarray(np.load(train_b_path), dtype=np.int64).reshape(-1)
    if A.shape[0] != b.shape[0]:
        raise ValueError(f"train_A rows {A.shape[0]} != train_b rows {b.shape[0]}")
    s = np.asarray(secret, dtype=np.int64).reshape(-1)
    if s.shape[0] != A.shape[1]:
        raise ValueError(f"secret length {s.shape[0]} != N {A.shape[1]}")
    s_cr = s[Icruel]
    # residual is centered to (-q/2, q/2]
    r = np.empty(A.shape[0], dtype=np.int64)
    for start in range(0, A.shape[0], chunk_rows):
        stop = min(start + chunk_rows, A.shape[0])
        Ach = np.asarray(A[start:stop, :], dtype=np.int64)
        dot = Ach[:, Icruel] @ s_cr
        r[start:stop] = _center_mod_q(b[start:stop] - dot, q)
    return r


def _sample_nearmiss_cruel_guess(
    secret: np.ndarray,
    Icruel: list[int],
    *,
    swaps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    """
    Swap `swaps` ones<->zeros within cruel indices (keeps weight on cruel fixed).
    Returns modified secret (copy) and a small log dict.
    """
    s = np.asarray(secret, dtype=np.int64).reshape(-1).copy()
    I = np.array(Icruel, dtype=int)
    ones = I[s[I] != 0]
    zeros = I[s[I] == 0]
    swaps = int(swaps)
    swaps = max(0, min(swaps, len(ones), len(zeros)))
    flipped = {"swaps": swaps, "one_to_zero": [], "zero_to_one": []}
    if swaps == 0:
        return s, flipped
    pick_ones = rng.choice(ones, size=swaps, replace=False)
    pick_zeros = rng.choice(zeros, size=swaps, replace=False)
    s[pick_ones] = 0
    s[pick_zeros] = 1
    flipped["one_to_zero"] = pick_ones.tolist()
    flipped["zero_to_one"] = pick_zeros.tolist()
    return s, flipped


def export_trainchill_instance(
    *,
    sample_dump_dir: str,
    exp_name: str,
    timestamp: str,
    q: int,
    N: int,
    min_hw: int,
    max_hw: int,
    secret_type: str,
    num_secret_seeds: int,
    varcut: dict,
    preproc_cfg: dict,
    logfile,
) -> None:
    """
    Export per-instance TrainChill data (Set1 oracle, optionally near-miss).
    Splitting by instance is done by storing a stable `instance_id` and `instance_group_id`.
    """
    if not bool(int(os.environ.get("CNC_EXPORT_TRAINCHILL", "0"))):
        return

    train_a_path = os.path.join(sample_dump_dir, "train_A.npy")
    if not os.path.exists(train_a_path):
        logfile.writelines([f"TrainChill export skipped: missing {train_a_path}\n"])
        return

    Icr = varcut.get("Icruel", [])
    Ich = varcut.get("Ichill", [])
    if not Ich:
        logfile.writelines(["TrainChill export skipped: Ichill is empty\n"])
        return

    mode = os.environ.get("CNC_TRAINCHILL_RESIDUAL_MODE", "oracle").strip().lower()
    export_all_seeds = bool(int(os.environ.get("CNC_TRAINCHILL_EXPORT_ALL_SEEDS", "0")))
    seeds = list(range(int(num_secret_seeds))) if export_all_seeds else [0]

    # MARK: TrainChill schema/versioning (prevents accidental dataset mixing)
    feature_version = str(os.environ.get("CNC_TRAINCHILL_FEATURE_VERSION", "trainchill_f_v1")).strip()

    # imbalance / sampling handling (store weights; training can use them)
    out_root = os.environ.get("CNC_TRAINCHILL_OUT_DIR", "./trainchill_data")
    os.makedirs(out_root, exist_ok=True)

    # MARK: group id for leakage-safe splitting (derive from data, not cache paths)
    # To avoid accidental leakage across machines / directory layouts, derive group id from the
    # contents of train_A.npy (reduced A for this instance).
    group_id = _file_md5(train_a_path)
    group_id_source = "md5(train_A.npy)"

    rng = np.random.default_rng(int.from_bytes(os.urandom(4), "little"))
    swaps = int(os.environ.get("CNC_TRAINCHILL_NEARMISS_SWAPS", 1))
    variants = int(os.environ.get("CNC_TRAINCHILL_NEARMISS_VARIANTS", 1))

    # Optional F4 score-delta summaries.
    #
    # IMPORTANT: Do NOT use RNG for Wfeat unless explicitly requested.
    # The CCC thesis-style F4 uses the *same* bank as the scorer; this repo does
    # not yet expose a true dual-bank scorer, so we provide a deterministic
    # scorer-aligned baseline (std-deltas) as the default F4 mode.
    enable_f4 = bool(int(os.environ.get("CNC_TRAINCHILL_ENABLE_F4", "0")))
    f4_mode = str(os.environ.get("CNC_TRAINCHILL_F4_MODE", "std_delta")).strip().lower()
    tfeat = int(os.environ.get("CNC_TRAINCHILL_TFEAT", 16))
    wfeat_seed_env = os.environ.get("CNC_TRAINCHILL_WFEAT_SEED")
    wfeat_seed: int | None = None
    if f4_mode not in ("std_delta", "rademacher"):
        logfile.writelines([f"TrainChill: unsupported F4_MODE={f4_mode}; using std_delta\n"])
        f4_mode = "std_delta"
    if f4_mode == "rademacher":
        # NOTE: this is a placeholder probe-bank (Rademacher). It is deterministic
        # if seeded, but still RNG-derived. Prefer std_delta unless you explicitly
        # want this.
        if tfeat not in (8, 16, 32):
            logfile.writelines([f"TrainChill: unsupported TFEAT={tfeat}; using 16\n"])
            tfeat = 16
        if wfeat_seed_env is not None:
            wfeat_seed = int(wfeat_seed_env)
        else:
            # stable per reduced instance (group)
            wfeat_seed = int(hashlib.md5(group_id.encode()).hexdigest()[:8], 16)
    else:
        # std_delta: no Wfeat bank at all (scorer deltas computed directly)
        tfeat = 0

    # Precompute F1 profile features arrays
    v_raw = np.asarray(varcut.get("v_raw", []), dtype=float)
    v_sm = np.asarray(varcut.get("v_smooth", []), dtype=float)
    eps = 1e-9
    dv = np.zeros_like(v_sm)
    ddv = np.zeros_like(v_sm)
    dv[:-1] = v_sm[1:] - v_sm[:-1]
    ddv[1:-1] = v_sm[2:] - 2 * v_sm[1:-1] + v_sm[:-2]

    feat_w = int(os.environ.get("CNC_TRAINCHILL_FEAT_WINDOW", 2))  # +/-w window

    def local_mean_var(arr: np.ndarray, j: int, w: int) -> tuple[float, float]:
        a = max(0, j - w)
        b = min(len(arr), j + w + 1)
        win = arr[a:b]
        mu = float(np.mean(win))
        var = float(np.var(win))
        return mu, var

    # Compute per-column stats of centered A_red once (F2 core pieces)
    # We will also compute dot/corr with residual per variant (F3) separately to avoid storing full A in RAM.
    A_mm = np.load(train_a_path, mmap_mode="r")
    m_rows = int(A_mm.shape[0])

    # Precompute centered-column moments (mean, std, l2, linf, skew, kurt)
    chunk_rows = int(os.environ.get("CNC_TRAINCHILL_CHUNK_ROWS", 50000))
    count = 0
    s1 = np.zeros(N, dtype=np.float64)
    s2 = np.zeros(N, dtype=np.float64)
    s3 = np.zeros(N, dtype=np.float64)
    s4 = np.zeros(N, dtype=np.float64)
    maxabs = np.zeros(N, dtype=np.float64)
    for start in range(0, m_rows, chunk_rows):
        stop = min(start + chunk_rows, m_rows)
        Ach = np.asarray(A_mm[start:stop, :], dtype=np.int64)
        Ac = _center_mod_q(Ach, q).astype(np.float64)
        s1 += Ac.sum(axis=0)
        s2 += (Ac ** 2).sum(axis=0)
        s3 += (Ac ** 3).sum(axis=0)
        s4 += (Ac ** 4).sum(axis=0)
        maxabs = np.maximum(maxabs, np.max(np.abs(Ac), axis=0))
        count += Ac.shape[0]
    m1 = s1 / float(count)
    m2 = s2 / float(count)
    m3 = s3 / float(count)
    m4 = s4 / float(count)
    mu2 = np.maximum(m2 - m1 ** 2, 0.0)
    std = np.sqrt(mu2)
    mu3 = m3 - 3 * m2 * m1 + 2 * (m1 ** 3)
    mu4 = m4 - 4 * m3 * m1 + 6 * m2 * (m1 ** 2) - 3 * (m1 ** 4)
    skew = mu3 / (np.power(mu2 + eps, 1.5))
    kurt = (mu4 / ((mu2 + eps) ** 2)) - 3.0
    skew = np.clip(skew, -10.0, 10.0)
    kurt = np.clip(kurt, -10.0, 10.0)
    l2 = np.sqrt(s2)
    linf = maxabs

    # iterate secrets
    for h in range(int(min_hw), int(max_hw) + 1):
        secret_dir = os.path.join(sample_dump_dir, f"{secret_type}_secrets_h{min_hw}_{max_hw}")
        for seed_i in seeds:
            secret_path = os.path.join(secret_dir, f"secret_{h}_{seed_i}.npy")
            train_b_path = os.path.join(secret_dir, f"train_b_{h}_{seed_i}.npy")
            if not os.path.exists(secret_path) or not os.path.exists(train_b_path):
                logfile.writelines([f"TrainChill export: missing secret/train_b for h={h}, seed={seed_i}\n"])
                continue
            s = np.asarray(np.load(secret_path), dtype=np.int64).reshape(-1)
            # label semantics: binary (0/1) or support for non-binary
            y_bits = (s != 0).astype(np.int64) if secret_type != "binary" else s.astype(np.int64)

            variant_cfgs = []
            if mode == "oracle":
                variant_cfgs = [("oracle", s, {"mode": "oracle"})]
            elif mode == "near_miss":
                for k in range(max(1, variants)):
                    s_hat, flips = _sample_nearmiss_cruel_guess(s, Icr, swaps=swaps, rng=rng)
                    # Include k in variant name so multiple variants do not overwrite outputs.
                    variant_cfgs.append((f"near_miss{k}", s_hat, {"mode": "near_miss", "flips": flips, "k": k}))
            else:
                logfile.writelines([f"TrainChill export: unknown mode {mode}, defaulting to oracle\n"])
                variant_cfgs = [("oracle", s, {"mode": "oracle"})]

            for variant_name, s_hat, vmeta in variant_cfgs:
                # residual uses oracle or near-miss cruel guess; labels remain true y_bits
                r = _compute_residual_oracle(train_a_path, train_b_path, s_hat, Icr, q, chunk_rows=chunk_rows).astype(np.float64)
                r_norm = float(np.sqrt(np.sum(r ** 2)) + eps)

                # MARK: TrainChill speedup - compute F3 only on Ichill
                # TrainChill exports only chill rows, so computing dot/corr for all N columns is wasted work.
                dot_chill = np.zeros(len(Ich), dtype=np.float64) if len(Ich) else np.zeros(0, dtype=np.float64)

                # Optional F4-like score-delta features:
                # - rademacher: probe-bank distance-to-integer summaries (RNG-derived; NOT thesis dual-bank)
                # - std_delta: exact deltas for the *current* std-based score used by this repo's baseline
                #   attacker (no Wfeat bank). This is NOT the thesis "dual near-integer" scorer.
                if enable_f4 and len(Ich):
                    if f4_mode == "rademacher":
                        assert wfeat_seed is not None
                        rng_w = np.random.default_rng(int(wfeat_seed))
                        W = rng_w.integers(0, 2, size=(tfeat, m_rows), dtype=np.int8)
                        W = (2 * W - 1).astype(np.int8)  # ±1
                        z = (W @ r) / float(q)  # shape (tfeat,)
                        base_dist = np.abs(z - np.rint(z))
                        u = np.zeros((tfeat, len(Ich)), dtype=np.float64)
                    else:
                        # std_delta accumulators for chill columns only
                        base_std = float(np.std(r))
                        sum_rm = np.zeros(len(Ich), dtype=np.float64)
                        sumsq_rm = np.zeros(len(Ich), dtype=np.float64)
                        sum_rp = np.zeros(len(Ich), dtype=np.float64)
                        sumsq_rp = np.zeros(len(Ich), dtype=np.float64)
                        cnt_r = 0
                if len(Ich):
                    for start in range(0, m_rows, chunk_rows):
                        stop = min(start + chunk_rows, m_rows)
                        # Only load/center chill columns
                        Ach_ch_raw = np.asarray(A_mm[start:stop, Ich], dtype=np.int64)
                        Ac_ch = _center_mod_q(Ach_ch_raw, q).astype(np.float64)
                        rc = r[start:stop].reshape(-1, 1)
                        dot_chill += (Ac_ch * rc).sum(axis=0)
                        if enable_f4:
                            if f4_mode == "rademacher":
                                Wc = W[:, start:stop].astype(np.float64)  # (tfeat, k)
                                u += Wc @ Ac_ch
                            else:
                                # Compute rm/rp in this chunk and update per-chill-column moments
                                rch = r[start:stop].astype(np.int64, copy=False)
                                Ach_ch = _center_mod_q(Ach_ch_raw, q)
                                rm = _center_mod_q(rch.reshape(-1, 1) - Ach_ch, q).astype(np.float64)
                                rp = _center_mod_q(rch.reshape(-1, 1) + Ach_ch, q).astype(np.float64)
                                sum_rm += rm.sum(axis=0)
                                sumsq_rm += (rm ** 2).sum(axis=0)
                                sum_rp += rp.sum(axis=0)
                                sumsq_rp += (rp ** 2).sum(axis=0)
                                cnt_r += rm.shape[0]

                corr_chill = dot_chill / ((l2[Ich] + eps) * r_norm) if len(Ich) else np.zeros(0, dtype=np.float64)
                dot_scaled_chill = dot_chill / (float(q) * float(q) * float(m_rows) + eps) if len(Ich) else np.zeros(0, dtype=np.float64)
                if enable_f4 and len(Ich) and f4_mode == "rademacher":
                    u = u / float(q)  # scale to match z-space
                if enable_f4 and len(Ich) and f4_mode == "std_delta":
                    # finalize stds
                    cnt = float(max(1, cnt_r))
                    mu_rm = sum_rm / cnt
                    mu_rp = sum_rp / cnt
                    var_rm = np.maximum(sumsq_rm / cnt - (mu_rm ** 2), 0.0)
                    var_rp = np.maximum(sumsq_rp / cnt - (mu_rp ** 2), 0.0)
                    std_rm = np.sqrt(var_rm)
                    std_rp = np.sqrt(var_rp)

                # Build X/y for chill indices only
                X_rows = []
                y_rows = []
                j_rows = []
                for idx_in_chill, j in enumerate(Ich):
                    mu_win, var_win = local_mean_var(v_sm, j, feat_w)
                    row = [
                        float(v_raw[j]),
                        float(np.log(v_raw[j] + 1e-6)),
                        float(v_sm[j]),
                        float(dv[j]),
                        float(ddv[j]),
                        float(mu_win),
                        float(var_win),
                        float(l2[j] / (float(q) * np.sqrt(float(m_rows)) + eps)),
                        float(linf[j] / float(q)),
                        float(std[j] / float(q)),
                        float(skew[j]),
                        float(kurt[j]),
                        float(dot_scaled_chill[idx_in_chill]),
                        float(corr_chill[idx_in_chill]),
                    ]
                    if enable_f4 and len(Ich):
                        if f4_mode == "rademacher":
                            uj = u[:, idx_in_chill]
                            dist_minus = np.abs((z - uj) - np.rint(z - uj))
                            dist_plus = np.abs((z + uj) - np.rint(z + uj))
                            row.extend([
                                float(base_dist.mean()),
                                float(dist_minus.mean()),
                                float(dist_plus.mean()),
                                float((dist_minus - base_dist).mean()),
                                float((dist_plus - base_dist).mean()),
                            ])
                        else:
                            # std-delta features (normalized by q for scale-invariance)
                            j_std_m = float(std_rm[idx_in_chill])
                            j_std_p = float(std_rp[idx_in_chill])
                            row.extend([
                                float(base_std / float(q)),
                                float(j_std_m / float(q)),
                                float(j_std_p / float(q)),
                                float((j_std_m - base_std) / float(q)),
                                float((j_std_p - base_std) / float(q)),
                            ])
                    X_rows.append(row)
                    y_rows.append(int(y_bits[j]))
                    j_rows.append(int(j))

                X = np.asarray(X_rows, dtype=np.float32)
                y = np.asarray(y_rows, dtype=np.int8)
                j_idx = np.asarray(j_rows, dtype=np.int32)

                pos = float(np.mean(y == 1)) if len(y) else 0.0
                w_pos = 1.0 / (pos + 1e-9) if pos > 0 else 1.0
                w_neg = 1.0 / (1.0 - pos + 1e-9) if pos < 1 else 1.0
                sample_w = np.where(y == 1, w_pos, w_neg).astype(np.float32)

                instance_id = f"{exp_name}_{timestamp}_h{h}_seed{seed_i}_{variant_name}"
                out_dir = os.path.join(out_root, exp_name, timestamp)
                os.makedirs(out_dir, exist_ok=True)
                out_npz = os.path.join(out_dir, f"trainchill_{instance_id}.npz")
                out_json = os.path.join(out_dir, f"trainchill_{instance_id}.json")
                np.savez_compressed(out_npz, X=X, y=y, j=j_idx, w=sample_w)

                # record cruel weights for recall@b_chill computations (attack-realistic budget)
                Icr_arr = np.asarray(Icr, dtype=int)
                h_cruel_true = int(np.count_nonzero(s[Icr_arr])) if len(Icr_arr) else 0
                h_cruel_guess = int(np.count_nonzero(s_hat[Icr_arr])) if len(Icr_arr) else 0

                meta = {
                    "instance_id": instance_id,
                    "instance_group_id": group_id,
                    "instance_group_id_source": group_id_source,
                    "export_mode": vmeta,
                    "feature_version": feature_version,
                    "f4_mode": f4_mode if enable_f4 else "none",
                    "label_semantics": "support" if secret_type != "binary" else "bit",
                    "paths": {
                        "train_A": train_a_path,
                        "train_b": train_b_path,
                        "secret": secret_path,
                    },
                    "params": {
                        "N": int(N),
                        "q": int(q),
                        "h": int(h),
                        "seed": int(seed_i),
                        "secret_type": secret_type,
                    },
                    "preproc": preproc_cfg,
                    "varcut": {
                        "index_space": varcut.get("index_space"),
                        "alpha_final": varcut.get("alpha_final"),
                        "beta_final": varcut.get("beta_final"),
                        "t_c": varcut.get("t_c"),
                        "t_h": varcut.get("t_h"),
                        "T_c": varcut.get("T_c"),
                        "T_h": varcut.get("T_h"),
                        "sizes": varcut.get("sizes"),
                        "guardrail": varcut.get("guardrail"),
                        "non_contiguous_chill": varcut.get("non_contiguous_chill"),
                        "trimmed_non_contiguous_chill": varcut.get("trimmed_non_contiguous_chill"),
                        "chill_segments": varcut.get("chill_segments"),
                        "Icruel": varcut.get("Icruel"),
                        "Ichill": varcut.get("Ichill"),
                        "Icool": varcut.get("Icool"),
                        "perm_zoned": varcut.get("perm_zoned"),
                    },
                    "dataset": {
                        "feature_version": feature_version,
                        "n_rows": int(len(y)),
                        "pos_rate": pos,
                        "w_pos": w_pos,
                        "w_neg": w_neg,
                        "h_cruel_true": h_cruel_true,
                        "h_cruel_guess": h_cruel_guess,
                        "h_rem_guess": max(0, int(h) - h_cruel_guess),
                        "f4_enabled": enable_f4,
                        "f4_mode": f4_mode if enable_f4 else "none",
                        "tfeat": int(tfeat) if (enable_f4 and f4_mode == "rademacher") else 0,
                        "wfeat_seed": int(wfeat_seed) if (enable_f4 and f4_mode == "rademacher" and wfeat_seed is not None) else None,
                        "features": [
                            "v_raw", "log_v_raw", "v_smooth", "dv", "ddv", "mu_win", "var_win",
                            "col_l2_norm_norm", "col_linf_norm", "col_std_norm", "col_skew", "col_kurt",
                            "dot_scaled", "corr",
                        ] + ([
                            # rademacher mode (probe-bank distance-to-integer summaries)
                            "f4_base_mean_dist",
                            "f4_minus_mean_dist",
                            "f4_plus_mean_dist",
                            "f4_minus_delta_mean",
                            "f4_plus_delta_mean",
                        ] if (enable_f4 and f4_mode == "rademacher") else [
                            # std_delta mode (direct scorer deltas; no Wfeat)
                            "f4_base_std_norm",
                            "f4_minus_std_norm",
                            "f4_plus_std_norm",
                            "f4_minus_delta_std_norm",
                            "f4_plus_delta_std_norm",
                        ] if enable_f4 else []),
                    },
                }
                with open(out_json, "w") as f:
                    json.dump(meta, f, indent=2)

                logfile.writelines([f"TrainChill exported: {out_npz}\n"])


def signal_handler(sig, frame):
    print('You pressed Ctrl+C!')
    p = subprocess.Popen("killall python3", shell=True, start_new_session=True)
    p.wait()
    sys.exit(0)


def cnc_attack(
        INPUT_A: str,
        INPUT_S:str,
        N: int,
        Q: int,
        M: int,
        SIGMA: float,
        MLWE_k: int,
        HW: int,
        SECR_DISTR: str,
        LLL_PENALTY: int,
        THRESHOLDS: str,
        FLOAT_TYPE: str,
        WORKERS: int,
        STEP_BY_STEP: bool,
        PREPROC_TIMEOUT: int,
        CNC_TIMEOUT: int,
        BKZ_BLOCK_SIZE: int=32,
        BKZ_BLOCK_SIZE2: int=38,
        NUM_SECRET_SEEDS: int=1,
        ):

    signal.signal(signal.SIGINT, signal_handler)
    logfile = open(LOGFILE, "a")

    from time import gmtime, strftime
    DATETIME = strftime("%Y-%m-%d_%H-%M-%S", gmtime())

    # MARK: allow overriding secret generation range via env vars
    MIN_HW = int(os.environ.get("CNC_MIN_HW", HW))
    MAX_HW = int(os.environ.get("CNC_MAX_HW", HW))
    EXP_NAME=f"n{N}q{Q}"
    EXP_OUTPUT_DIR=f"./store/{DATETIME}/{EXP_NAME}"
    PREPROC_DUMP_DIR=f"{EXP_OUTPUT_DIR}/preproc/{EXP_NAME}"
    SAMPLE_DUMP_DIR=f"{EXP_OUTPUT_DIR}/lwe_samples"
    DISABLE_CACHE = bool(int(os.environ.get("CNC_DISABLE_CACHE", "0")))

    # MARK: seed / secret controls
    ab_seed = int(os.environ.get("CNC_AB_SEED", -1))  # -1 => randomize per run
    if ab_seed < 0:
        ab_seed = int.from_bytes(os.urandom(4), "little")
    num_secret_seeds = int(os.environ.get("CNC_NUM_SECRET_SEEDS", NUM_SECRET_SEEDS))
    max_samples = os.environ.get("CNC_MAX_SAMPLES")
    max_samples_flag = f" --max_samples {int(max_samples)}" if max_samples else ""
    preproc_seed = int(os.environ.get("CNC_PREPROC_SEED", 0))  # <0 => randomize per run
    if preproc_seed < 0:
        preproc_seed = int.from_bytes(os.urandom(4), "little")
    force_new_secret = bool(int(os.environ.get("CNC_FORCE_NEW_SECRET", "0")))
    cache_overwrite = bool(int(os.environ.get("CNC_CACHE_OVERWRITE", "0")))
    require_preproc_cache = bool(int(os.environ.get("CNC_REQUIRE_PREPROC_CACHE", "0")))
    require_sample_cache = bool(int(os.environ.get("CNC_REQUIRE_SAMPLE_CACHE", "0")))
    secret_path_for_ab = INPUT_S
    if force_new_secret:
        # Pass a non-existent path so generate_A_b.py creates a fresh secret.
        secret_path_for_ab = os.path.join(SAMPLE_DUMP_DIR, f"__generated_secret_{DATETIME}.npy")

    # MARK: cache keys
    # - preprocessing (R-matrices / data.prefix) depends on A + reduction params
    # - sample generation depends on preprocessing + secret params
    preproc_cache_key = compute_preproc_cache_key(
        INPUT_A=INPUT_A,
        N=N,
        Q=Q,
        M=M,
        preproc_seed=preproc_seed,
        LLL_PENALTY=LLL_PENALTY,
        THRESHOLDS=THRESHOLDS,
        FLOAT_TYPE=FLOAT_TYPE,
        BKZ_BLOCK_SIZE=BKZ_BLOCK_SIZE,
        BKZ_BLOCK_SIZE2=BKZ_BLOCK_SIZE2,
    )
    sample_cache_key = compute_sample_cache_key(
        preproc_cache_key=preproc_cache_key,
        secret_path_for_ab=secret_path_for_ab,
        MIN_HW=MIN_HW,
        MAX_HW=MAX_HW,
        SECR_DISTR=SECR_DISTR,
        SIGMA=SIGMA,
        num_secret_seeds=num_secret_seeds,
        ab_seed=ab_seed,
        max_samples=max_samples,
    )

    PREPROC_CACHE_DIR = os.path.join("./preproc_cache", EXP_NAME, preproc_cache_key)
    SAMPLE_CACHE_DIR = os.path.join("./sample_cache", EXP_NAME, sample_cache_key)
    preproc_cache_hit = False
    sample_cache_hit = False
    actual_hw = None
    varcut = None

    print(f"About to preprocess A = {INPUT_A} using {WORKERS} workers.")
    if STEP_BY_STEP:
        input("Press enter to continue")
        print("Preprocessing...")

    os.makedirs(PREPROC_DUMP_DIR, exist_ok=True)
    if (not DISABLE_CACHE) and os.path.isdir(PREPROC_CACHE_DIR):
        if not _cache_has_file(PREPROC_CACHE_DIR, "params.pkl"):
            # Corrupt / incomplete cache (e.g. created then interrupted). Ignore it.
            preproc_cache_hit = False
            logfile.writelines([f"Preproc cache incomplete (missing params.pkl); ignoring: {PREPROC_CACHE_DIR}\n"])
        else:
            try:
                shutil.copytree(PREPROC_CACHE_DIR, PREPROC_DUMP_DIR, dirs_exist_ok=True)
                preproc_cache_hit = True
                preproc_wall_time = 0.0
                print(f"Reusing cached preprocessing from {PREPROC_CACHE_DIR}")
                logfile.writelines([f"Reusing cached preprocessing from {PREPROC_CACHE_DIR}\n"])
            except Exception as exc:
                print(f"Cache reuse failed ({exc}), falling back to preprocessing.")
                preproc_cache_hit = False
    elif require_preproc_cache:
        raise RuntimeError(
            f"CNC_REQUIRE_PREPROC_CACHE=1 but preproc cache not found: {PREPROC_CACHE_DIR}"
        )

    if not preproc_cache_hit:
        preproc_cmd = f"/usr/bin/time timeout {PREPROC_TIMEOUT} python3 src/generate/preprocess.py " \
            + f" --N {N} " \
            + f" --Q {Q} " \
            + f" --m {M} " \
            + f" --env_base_seed {preproc_seed} " \
            + f" --exp_name {EXP_NAME} " \
            + f" --num_workers {WORKERS} " \
            + f" --thresholds \"{THRESHOLDS}\" " \
            + f" --lll_penalty {LLL_PENALTY} " \
            + f" --reload_data {INPUT_A} " \
            + f" --float_type {FLOAT_TYPE} " \
            + f" --bkz_block_size {BKZ_BLOCK_SIZE} " \
            + f" --bkz_block_size2 {BKZ_BLOCK_SIZE2} " \
            + f" --dump_path {EXP_OUTPUT_DIR}/preproc/"

        print(f"-> {preproc_cmd}")
        logfile.writelines([f"-> {preproc_cmd}\n"])

        T0 = time()
        with subprocess.Popen(
            preproc_cmd,
            stdout=PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            universal_newlines=True,
            shell=True,
        ) as p, StringIO() as outbuf:
            for line in p.stdout:
                print(line, end='')
                outbuf.write(line)
            output = outbuf.getvalue()
        rc = p.returncode
        preproc_wall_time = time() - T0

        # NOTE: preprocess.py is a generator that is commonly run under a wall-time budget.
        # GNU `timeout` returns 124 when the time budget is hit. That is *not* necessarily an error
        # for our pipeline as long as it produced usable data_*.prefix + params.pkl.
        if rc == 124:
            logfile.writelines([f"preprocess.py hit timeout (rc=124) after {PREPROC_TIMEOUT}s; proceeding with partial output.\n"])
            print(f"preprocess.py hit timeout (rc=124) after {PREPROC_TIMEOUT}s; proceeding with partial output.")
        elif rc != 0:
            if "No module named 'fpylll'" in output:
                raise RuntimeError(
                    "preprocess.py failed because fpylll is missing in this Python environment.\n"
                    "Fix: install it (recommended: `conda install -c conda-forge fpylll`) or run reproduce.py from the env that has it."
                )
            raise RuntimeError(f"preprocess.py failed (rc={rc}). See log for details.")

        print("preprocessing timings")
        print(f"wall: {preproc_wall_time}")
        print()

        logfile.write(output)

        logfile.writelines([
            "preprocessing timings\n",
            f"wall: {preproc_wall_time}\n"
        ])

        # Save a copy to cache for reuse in future runs.
        try:
            # If cache dir exists but is incomplete, remove it so we can overwrite safely.
            if os.path.isdir(PREPROC_CACHE_DIR) and (not _cache_has_file(PREPROC_CACHE_DIR, "params.pkl")):
                shutil.rmtree(PREPROC_CACHE_DIR)
            if cache_overwrite and os.path.isdir(PREPROC_CACHE_DIR):
                shutil.rmtree(PREPROC_CACHE_DIR)
            if cache_overwrite or (not os.path.isdir(PREPROC_CACHE_DIR)):
                shutil.copytree(PREPROC_DUMP_DIR, PREPROC_CACHE_DIR)
                logfile.writelines([f"Cached preprocessing at {PREPROC_CACHE_DIR}\n"])
            else:
                logfile.writelines([f"Preproc cache exists; not overwriting: {PREPROC_CACHE_DIR}\n"])
        except Exception as exc:
            logfile.writelines([f"Warning: failed to cache preprocessing: {exc}\n"])

    sleep(2.)

    # If we have cached LWE samples, reuse them; otherwise generate.
    if (not DISABLE_CACHE) and os.path.isdir(SAMPLE_CACHE_DIR):
        if not os.path.exists(os.path.join(SAMPLE_CACHE_DIR, "train_A.npy")):
            sample_cache_hit = False
            logfile.writelines([f"Sample cache incomplete (missing train_A.npy); ignoring: {SAMPLE_CACHE_DIR}\n"])
        else:
            try:
                shutil.copytree(SAMPLE_CACHE_DIR, SAMPLE_DUMP_DIR, dirs_exist_ok=True)
                sample_cache_hit = True
                print(f"Reusing cached LWE samples from {SAMPLE_CACHE_DIR}")
                logfile.writelines([f"Reusing cached LWE samples from {SAMPLE_CACHE_DIR}\n"])
            except Exception as exc:
                print(f"Sample cache reuse failed ({exc}), falling back to generation.")
                sample_cache_hit = False
    elif require_sample_cache:
        raise RuntimeError(
            f"CNC_REQUIRE_SAMPLE_CACHE=1 but sample cache not found: {SAMPLE_CACHE_DIR}"
        )

    if not sample_cache_hit:
        print(f"About to generate LWE samples using a secret s = {secret_path_for_ab}.")
        if STEP_BY_STEP:
            input("Press enter to continue")
            print("Generating samples...")

        gen_b_cmd = f"python3 src/generate/generate_A_b.py " \
            + f" --actions secrets " \
            + f" --seed {ab_seed} " \
            + f" --N {N} " \
            + f" --rlwe {MLWE_k} " \
            + f" --secret_path {secret_path_for_ab} " \
            + f" --min_hamming {MIN_HW} --max_hamming {MAX_HW} --secret_type {SECR_DISTR} --num_secret_seeds {num_secret_seeds} " \
            + f" --sigma {SIGMA} " \
            + max_samples_flag \
            + f" --processed_dump_path {EXP_OUTPUT_DIR}/preproc/{EXP_NAME} " \
            + f" --dump_path {EXP_OUTPUT_DIR}/lwe_samples/"

        print(f"-> {gen_b_cmd}")
        logfile.writelines([f"-> {gen_b_cmd}\n"])

        with subprocess.Popen(
            gen_b_cmd,
            stdout=PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            universal_newlines=True,
            shell=True,
        ) as p, StringIO() as outbuf:
            for line in p.stdout:
                print(line, end='')
                outbuf.write(line)
            output = outbuf.getvalue()
        rc = p.returncode

        logfile.writelines(output)
        if rc != 0:
            raise RuntimeError(f"generate_A_b.py (actions secrets) failed (rc={rc}). See log for details.")

        # Save samples to cache for reuse.
        try:
            if os.path.isdir(SAMPLE_CACHE_DIR) and (not os.path.exists(os.path.join(SAMPLE_CACHE_DIR, "train_A.npy"))):
                shutil.rmtree(SAMPLE_CACHE_DIR)
            if cache_overwrite and os.path.isdir(SAMPLE_CACHE_DIR):
                shutil.rmtree(SAMPLE_CACHE_DIR)
            if cache_overwrite or (not os.path.isdir(SAMPLE_CACHE_DIR)):
                shutil.copytree(SAMPLE_DUMP_DIR, SAMPLE_CACHE_DIR)
                logfile.writelines([f"Cached LWE samples at {SAMPLE_CACHE_DIR}\n"])
            else:
                logfile.writelines([f"Sample cache exists; not overwriting: {SAMPLE_CACHE_DIR}\n"])
        except Exception as exc:
            logfile.writelines([f"Warning: failed to cache LWE samples: {exc}\n"])

    # Inspect generated/loaded secret to record actual Hamming weight.
    try:
        secret_path = os.path.join(
            SAMPLE_DUMP_DIR,
            f"{SECR_DISTR}_secrets_h{MIN_HW}_{MAX_HW}",
            "secret.npy",
        )
        if os.path.exists(secret_path):
            secrets = np.load(secret_path)
            if secrets.ndim > 1:
                # secret.npy may contain many secrets as columns; take the first one
                actual_hw = int(np.count_nonzero(secrets[:, 0]))
            else:
                actual_hw = int(np.count_nonzero(secrets))
            logfile.writelines([f"actual_hw: {actual_hw}\n"])
            print(f"actual_hw: {actual_hw}")
    except Exception as exc:
        logfile.writelines([f"Warning: failed to compute actual_hw: {exc}\n"])

    # MARK: per-instance VarCut (CCC zoning) + optional first-50 profile plots
    try:
        train_a_path = os.path.join(SAMPLE_DUMP_DIR, "train_A.npy")
        if os.path.exists(train_a_path):
            smooth_w = int(os.environ.get("CNC_VARCUT_SMOOTH_W", 5))
            plateau_p = int(os.environ.get("CNC_VARCUT_PLATEAU_P", 10))
            alpha = float(os.environ.get("CNC_VARCUT_ALPHA", 0.7))
            beta = float(os.environ.get("CNC_VARCUT_BETA", 0.2))
            chill_min = int(os.environ.get("CNC_CHILL_MIN_SIZE", 5))
            chill_max_env = os.environ.get("CNC_CHILL_MAX_SIZE")
            chill_max_frac = float(os.environ.get("CNC_CHILL_MAX_FRAC", 0.5))
            chill_max = int(chill_max_env) if chill_max_env else max(chill_min, int(round(chill_max_frac * N)))
            cruel_max_env = os.environ.get("CNC_CRUEL_MAX_SIZE") or os.environ.get("CNC_VARCUT_CRUEL_MAX_SIZE")
            cruel_max = int(cruel_max_env) if cruel_max_env else None
            adjust_step = float(os.environ.get("CNC_CHILL_ADJUST_STEP", 0.02))
            adjust_max_iter = int(os.environ.get("CNC_CHILL_ADJUST_MAX_ITER", 50))

            varcut = compute_varcut_for_trainA(
                train_a_path,
                Q,
                smooth_w=smooth_w,
                plateau_p=plateau_p,
                alpha=alpha,
                beta=beta,
                chill_min=chill_min,
                chill_max=chill_max,
                cruel_max=cruel_max,
                adjust_step=adjust_step,
                adjust_max_iter=adjust_max_iter,
            )
            # MARK: sanity check for uniform head level (dimensionless)
            # v_head should be close to sd(U(-1/2,1/2)) = 1/sqrt(12) when columns are uniform-like.
            expected_head = float(1.0 / np.sqrt(12.0))
            warn_tol = float(os.environ.get("CNC_VARCUT_UNIFORM_HEAD_WARN_TOL", 0.08))
            fail_tol = float(os.environ.get("CNC_VARCUT_UNIFORM_HEAD_FAIL_TOL", 0.20))
            disable_assert = bool(int(os.environ.get("CNC_VARCUT_DISABLE_UNIFORM_HEAD_ASSERT", "0")))
            v_head = float(varcut.get("v_head", float("nan")))
            head_err = abs(v_head - expected_head) if np.isfinite(v_head) else float("inf")
            varcut["uniform_head_expected"] = expected_head
            varcut["uniform_head_error"] = head_err
            varcut["uniform_head_warn_tol"] = warn_tol
            varcut["uniform_head_fail_tol"] = fail_tol
            varcut["uniform_head_ok"] = bool(head_err <= warn_tol)
            if head_err > warn_tol:
                logfile.writelines([
                    f"Warning: v_head={v_head:.4f} differs from 1/sqrt(12)={expected_head:.4f} by {head_err:.4f}\n"
                ])
            if (head_err > fail_tol) and (not disable_assert):
                raise RuntimeError(
                    f"VarCut sanity failed: v_head={v_head:.4f} vs expected {expected_head:.4f} (err {head_err:.4f} > {fail_tol}). "
                    f"Set CNC_VARCUT_DISABLE_UNIFORM_HEAD_ASSERT=1 to bypass."
                )
            if varcut.get("non_contiguous_chill"):
                logfile.writelines([f"Warning: non-contiguous chill segments: {varcut.get('chill_segments')}\n"])
            maybe_write_varcut_outputs(
                varcut,
                exp_output_dir=EXP_OUTPUT_DIR,
                sample_dump_dir=SAMPLE_DUMP_DIR,
                logfile=logfile,
                timestamp=DATETIME,
            )
            # Optional TrainChill export (Alg.2 Set1/Set3). Split by instance id in downstream training.
            preproc_cfg = {
                "exp_name": EXP_NAME,
                "preproc_seed": preproc_seed,
                "thresholds": THRESHOLDS,
                "lll_penalty": LLL_PENALTY,
                "float_type": FLOAT_TYPE,
                "bkz_block_size": BKZ_BLOCK_SIZE,
                "bkz_block_size2": BKZ_BLOCK_SIZE2,
                "m": M,
                "preproc_cache_dir": PREPROC_CACHE_DIR,
                "sample_cache_dir": SAMPLE_CACHE_DIR,
            }
            export_trainchill_instance(
                sample_dump_dir=SAMPLE_DUMP_DIR,
                exp_name=EXP_NAME,
                timestamp=DATETIME,
                q=Q,
                N=N,
                min_hw=MIN_HW,
                max_hw=MAX_HW,
                secret_type=SECR_DISTR,
                num_secret_seeds=num_secret_seeds,
                varcut=varcut,
                preproc_cfg=preproc_cfg,
                logfile=logfile,
            )
        else:
            logfile.writelines([f"Warning: {train_a_path} missing; skipping VarCut\n"])
    except Exception as exc:
        logfile.writelines([f"Warning: VarCut computation failed: {exc}\n"])

    skip_describe = bool(int(os.environ.get("CNC_SKIP_DESCRIBE", "0")))
    cruel_bits = None
    max_hamming, max_brute = None, None
    descr_lines = []
    if skip_describe:
        logfile.writelines(["CNC_SKIP_DESCRIBE=1: skipping describe stage\n"])
        print("CNC_SKIP_DESCRIBE=1: skipping describe stage")
    else:
        print("About to display statistics on LWE samples generated.")
        if STEP_BY_STEP:
            input("Press enter to continue")
            print("Measuring statistics...")

        descr_cmd = f"python3 src/generate/generate_A_b.py " \
            + f" --actions describe " \
            + f" --seed {ab_seed} " \
            + f" --N {N} " \
            + f" --rlwe {MLWE_k} " \
            + f" --secret_path {secret_path_for_ab} " \
            + f" --min_hamming {MIN_HW} --max_hamming {MAX_HW} --secret_type {SECR_DISTR} --num_secret_seeds {num_secret_seeds} " \
            + f" --processed_dump_path {EXP_OUTPUT_DIR}/preproc/{EXP_NAME} " \
            + f" --dump_path {EXP_OUTPUT_DIR}/lwe_samples/"

        print(f"-> {descr_cmd}")
        logfile.writelines([f"-> {descr_cmd}\n"])

        with subprocess.Popen(
            descr_cmd,
            stdout=PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            universal_newlines=True,
            shell=True,
        ) as p, StringIO() as outbuf:
            for line in p.stdout:
                print(line, end='')
                outbuf.write(line)
            output = outbuf.getvalue()
        rc = p.returncode
        if rc != 0:
            raise RuntimeError(f"generate_A_b.py (actions describe) failed (rc={rc}). See log for details.")

        descr_lines = output.split("\n")

        for line in descr_lines:
            if "Cruel bits:" in line:
                cruel_bits = int(line.split("Cruel bits:")[1].split(',')[0].strip())
            if 'max brute force bits:' in line:
                max_brute = int(line.split("max brute force bits:")[1].split(',')[0].strip())
            if 'Recommended max hamming:' in line:
                max_hamming = int(line.split("Recommended max hamming:")[1].split(',')[0].strip())
            logfile.writelines([line + "\n"])

        print("cruel_bits:", cruel_bits)
        print("max_hamming:", max_hamming)
        print("max_brute:", max_brute)

    skip_attack = bool(int(os.environ.get("CNC_SKIP_ATTACK", "0")))
    if skip_attack:
        logfile.writelines(["CNC_SKIP_ATTACK=1: skipping attack stage\n"])
        print("CNC_SKIP_ATTACK=1: skipping attack stage")
        succs = None
        times = None
        cnc_lines = []
    else:
        print("About to run Cool and Cruel on LWE samples generated.")
        if STEP_BY_STEP:
            input("Press enter to continue")
            print("Running the attack...")

        batch_size = int(os.environ.get("CNC_BATCH_SIZE", 4000))
        greedy_max_data = int(os.environ.get("CNC_GREEDY_MAX_DATA", 50000))
        bf_max_data = os.environ.get("CNC_BF_MAX_DATA")
        bf_max_flag = f" --bf_max_data {int(bf_max_data)}" if bf_max_data else ""

        cnc_cmd=f"/usr/bin/time timeout {CNC_TIMEOUT} python3 src/cruel_cool/main.py" \
            + f" --mlwe_k {MLWE_k}" \
            + f" --exp_name {EXP_NAME}" \
            + f" --seed 0" \
            + f" --batch_size {batch_size}" \
            + f" --greedy_max_data {greedy_max_data}" \
            + f" --secret_type {SECR_DISTR}" \
            + f" --full_hw {MIN_HW}" \
            + f" --keep_n_tops 1" \
            + f" --compile_bf 0" \
            + f" --secret_window -1" \
            + f" --bf_dim {cruel_bits}" \
            + f" --min_bf_hw 1" \
            + f" --max_bf_hw {max_brute}" \
            + bf_max_flag \
            + f" --path {EXP_OUTPUT_DIR}/lwe_samples/{SECR_DISTR}_secrets_h{MIN_HW}_{MAX_HW}/" \
            + f" --dump_path {EXP_OUTPUT_DIR}/cc_attack_logs"

        print(f"-> {cnc_cmd}")
        logfile.writelines([f"-> {cnc_cmd}\n"])

        print("Starting an actual attack:")
        sleep(0.8)
        
        with subprocess.Popen(
            cnc_cmd,
            stdout=PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            universal_newlines=True,
            shell=True,
        ) as p, StringIO() as outbuf:
            for line in p.stdout:
                print(line, end='')
                outbuf.write(line)
            output = outbuf.getvalue()
        rc = p.returncode
        if rc != 0 and rc != 124:
            raise RuntimeError(f"src/cruel_cool/main.py failed (rc={rc}). See log for details.")

        succs = False
        times = -1.0

        cnc_lines = output.split("\n")
        for line in cnc_lines:
            if "SUCCESS!" in line:
                succs = True
            elif "Attack took" in line:
                times = float(line.split("Attack took")[1].strip().split(" ")[0])
            logfile.writelines([line + "\n"])

        print(f"succs: {succs}")
        print(f"times: {times}")

    # Collect structured snippets from the logs so we can inspect secrets/metrics later.
    to_ascii = lambda ln: ln.encode("ascii", "ignore").decode()
    attack_log_lines = [to_ascii(ln) for ln in cnc_lines if ln.strip()]
    describe_log_lines = [to_ascii(ln) for ln in descr_lines if ln.strip()]
    attack_log_text = "\n".join(attack_log_lines)
    describe_log_text = "\n".join(describe_log_lines)

    secret_positions = None
    for ln in cnc_lines:
        if "SUCCESS! secret non zeros" in ln:
            try:
                payload = ln.split("secret non zeros", 1)[1]
                nums = re.findall(r"\d+", payload)
                secret_positions = [int(x) for x in nums]
            except Exception:
                secret_positions = None
            break

    # Parse best/avg accuracy and candidate strings even on failure for post-mortem.
    best_acc = None
    avg_acc = None
    best_ones = None
    avg_ones = None
    best_cand_cruel = None
    best_cand_cool = None
    for ln in cnc_lines:
        if "BEST ACCURACY" in ln:
            best_acc = ln.strip()
        elif "AVERAGE ACCURACY" in ln:
            avg_acc = ln.strip()
        elif "BEST ONES RECALL" in ln:
            best_ones = ln.strip()
        elif "AVERAGE ONES RECALL" in ln:
            avg_ones = ln.strip()
        elif "BEST CANDIDATE | CRUEL" in ln:
            try:
                parts = ln.split("|")
                best_cand_cruel = parts[1].split("CRUEL:")[1].strip()
                best_cand_cool = parts[2].split("COOL:")[1].strip()
            except Exception:
                pass

    # Append a compact, append-only run summary for quick comparisons.
    results_entry = {
        "timestamp": DATETIME,
        "exp_name": EXP_NAME,
        "inputs": {"A": INPUT_A, "S": secret_path_for_ab},
        "params": {
            "N": N,
            "Q": Q,
            "M": M,
            "SIGMA": SIGMA,
            "MLWE_k": MLWE_k,
            "HW": HW,
            "MIN_HW": MIN_HW,
            "MAX_HW": MAX_HW,
            "SECR_DISTR": SECR_DISTR,
            "NUM_SECRET_SEEDS": num_secret_seeds,
            "AB_SEED": ab_seed,
            "PREPROC_SEED": preproc_seed,
            "MAX_SAMPLES": int(max_samples) if max_samples else None,
            "FORCE_NEW_SECRET": force_new_secret,
            "LLL_PENALTY": LLL_PENALTY,
            "THRESHOLDS": THRESHOLDS,
            "FLOAT_TYPE": FLOAT_TYPE,
            "WORKERS": WORKERS,
            "PREPROC_TIMEOUT": PREPROC_TIMEOUT,
            "CNC_TIMEOUT": CNC_TIMEOUT,
            "BKZ_BLOCK_SIZE": BKZ_BLOCK_SIZE,
            "BKZ_BLOCK_SIZE2": BKZ_BLOCK_SIZE2,
        },
        "results": {
            "success": succs,
            "preproc_wall_time": preproc_wall_time,
        "cnc_wall_time": times,
        "cruel_bits": cruel_bits,
        "max_hamming": max_hamming,
        "max_brute": max_brute,
        "preproc_cache_hit": preproc_cache_hit,
        "sample_cache_hit": sample_cache_hit,
        "preproc_cache_dir": PREPROC_CACHE_DIR,
        "sample_cache_dir": SAMPLE_CACHE_DIR,
        },
        "logs": {
            "describe": describe_log_lines,
            "attack": attack_log_lines,
            "describe_text": describe_log_text,
            "attack_text": attack_log_text,
        },
        "parsed": {
            "secret_positions": secret_positions,
            "best_accuracy": best_acc,
            "avg_accuracy": avg_acc,
            "best_ones_recall": best_ones,
            "avg_ones_recall": avg_ones,
            "best_candidate_cruel": best_cand_cruel,
            "best_candidate_cool": best_cand_cool,
            "actual_hw": actual_hw,
        },
    }
    try:
        with open(RESULTS_LOGFILE, "a") as results_log:
            results_log.write(
                "\n"
                + "=" * 80 + "\n"
                + f"=== RUN {DATETIME} | {EXP_NAME} ===\n"
                + "-" * 80 + "\n"
                + json.dumps(results_entry, indent=2)
                + "\n" + "=" * 80 + "\n\n"
            )
    except OSError as exc:
        print(f"Warning: failed to append results to {RESULTS_LOGFILE}: {exc}")

    # Also append a minimal JSONL summary (easy to parse / plot later).
    summary_entry = {
        "timestamp": DATETIME,
        "exp_name": EXP_NAME,
        "params": {
            "N": N,
            "Q": Q,
            "M": M,
            "SIGMA": SIGMA,
            "MLWE_k": MLWE_k,
            "HW": HW,
            "MIN_HW": MIN_HW,
            "MAX_HW": MAX_HW,
            "SECR_DISTR": SECR_DISTR,
            "NUM_SECRET_SEEDS": num_secret_seeds,
            "AB_SEED": ab_seed,
            "PREPROC_SEED": preproc_seed,
            "MAX_SAMPLES": int(max_samples) if max_samples else None,
            "FORCE_NEW_SECRET": force_new_secret,
            "LLL_PENALTY": LLL_PENALTY,
            "THRESHOLDS": THRESHOLDS,
            "FLOAT_TYPE": FLOAT_TYPE,
            "BKZ_BLOCK_SIZE": BKZ_BLOCK_SIZE,
            "BKZ_BLOCK_SIZE2": BKZ_BLOCK_SIZE2,
            "PREPROC_TIMEOUT": PREPROC_TIMEOUT,
            "CNC_TIMEOUT": CNC_TIMEOUT,
        },
        "cache": {
            "preproc_cache_hit": preproc_cache_hit,
            "sample_cache_hit": sample_cache_hit,
            "preproc_cache_dir": PREPROC_CACHE_DIR,
            "sample_cache_dir": SAMPLE_CACHE_DIR,
        },
        "results": {
            "success": succs,
            "preproc_wall_time": preproc_wall_time,
            "cnc_wall_time": times,
            "cruel_bits": cruel_bits,
            "max_hamming": max_hamming,
            "max_brute": max_brute,
            "actual_hw": actual_hw,
        },
        "metrics": {
            "best_accuracy": best_acc,
            "avg_accuracy": avg_acc,
            "best_ones_recall": best_ones,
            "avg_ones_recall": avg_ones,
        },
    }
    try:
        with open(SUMMARY_LOGFILE, "a") as summary:
            summary.write(json.dumps(summary_entry) + "\n")
    except OSError as exc:
        print(f"Warning: failed to append summary to {SUMMARY_LOGFILE}: {exc}")

    # delete unnecessary data unless user wants to inspect/retain
    if not os.environ.get("CNC_KEEP_STORE"):
        shutil.rmtree(f"./store/{DATETIME}")

    return {
        "EXP_OUTPUT_DIR": EXP_OUTPUT_DIR,
        "preproc_wall_time": preproc_wall_time,
        "NPROC": NPROC,
        "cruel_bits": cruel_bits,
        "max_hamming": max_hamming,
        "max_brute": max_brute,
        "success": succs,
        "cnc_wall_time": times,
        "timestamp": DATETIME,
        "preproc_cache_hit": preproc_cache_hit,
        "sample_cache_hit": sample_cache_hit,
        "preproc_cache_dir": PREPROC_CACHE_DIR,
        "sample_cache_dir": SAMPLE_CACHE_DIR,
        "actual_hw": actual_hw,
    }


def main():

    rel_path_to_inputs="../../src/cnc/"
    params_file = os.environ.get("CNC_PARAMS_FILE", "atk_params.json")
    results_path = os.environ.get("CNC_RESULTS_PATH", "../results.json")
    all_results = []

    with open(os.path.join(rel_path_to_inputs, params_file), "r") as f:
        atk_params = json.load(f)

    # MARK: added guardrail timeouts and optional slicing for smoke tests
    # MARK2: default to a quick smoke run (first param) with shorter timeout unless overridden
    min_timeout = int(os.environ.get("CNC_MIN_TIMEOUT", 900))
    max_runs = os.environ.get("CNC_MAX_RUNS", "1")
    for param in atk_params:
        param['PREPROC_TIMEOUT'] = max(param.get('PREPROC_TIMEOUT', 0), min_timeout)
        param['CNC_TIMEOUT'] = max(param.get('CNC_TIMEOUT', 0), min_timeout)
    if max_runs:
        try:
            atk_params = atk_params[:int(max_runs)]
        except ValueError:
            pass  # ignore invalid override and run all

    for param in atk_params:
        results = cnc_attack(
            INPUT_A=os.path.join(rel_path_to_inputs, param['INPUT_A']),
            INPUT_S=os.path.join(rel_path_to_inputs, param['INPUT_S']),
            N=param['N'],
            Q=param['Q'],
            M=param['M'],
            SIGMA=param['SIGMA'],
            MLWE_k=param['MLWE_k'],
            HW=param['HW'],
            SECR_DISTR=param['SECR_DISTR'],
            LLL_PENALTY=param['LLL_PENALTY'],
            THRESHOLDS=param['THRESHOLDS'],
            FLOAT_TYPE=param['FLOAT_TYPE'],
            PREPROC_TIMEOUT=param['PREPROC_TIMEOUT'],
            CNC_TIMEOUT=param['CNC_TIMEOUT'],
            WORKERS=NPROC,
            STEP_BY_STEP=False,
            BKZ_BLOCK_SIZE=param['BKZ_BLOCK_SIZE'],
            BKZ_BLOCK_SIZE2=param['BKZ_BLOCK_SIZE2'],
            NUM_SECRET_SEEDS=param.get('NUM_SECRET_SEEDS', 1),
        )
        param['results'] = results
        all_results.append(param)
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2)


if __name__ == "__main__":
    main()
