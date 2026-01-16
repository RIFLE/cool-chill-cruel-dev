"""
Fast end-to-end integration smoke tests (no BKZ / no preprocessing).

We drive the real entrypoints via subprocess:
  - repr-LWE-benchmarking/reproduce.py (dataset-only path)
  - LWE-benchmarking/train_chill_lr.py

Note: pytest runs quiet (`-q`) via pytest.ini, so “no logs” is expected unless
you run `pytest -s`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.ccc.chill_features import build_trainchill_X_v1


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_ccc_reproduce_module() -> object:
    """
    Load the parent wrapper reproduce.py (repr-LWE-benchmarking/reproduce.py) explicitly.
    This avoids confusion with LWE-benchmarking/reproduce.py when PYTHONPATH is set.
    """
    lwe_root = Path(__file__).resolve().parents[1]
    repr_root = lwe_root.parent
    reproduce_py = repr_root / "reproduce.py"
    spec = importlib.util.spec_from_file_location("ccc_reproduce", str(reproduce_py))
    assert spec and spec.loader, f"Failed to load spec for {reproduce_py}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    return mod


@pytest.fixture()
def integration_export(tmp_path: Path) -> dict:
    """
    Prepare cache-backed tiny fixture and run reproduce.py (dataset-only) as a subprocess.
    Returns paths to the produced artifacts.
    """
    # Repo paths
    lwe_root = Path(__file__).resolve().parents[1]  # .../LWE-benchmarking
    repr_root = lwe_root.parent  # .../repr-LWE-benchmarking
    reproduce_py = repr_root / "reproduce.py"
    train_lr_py = lwe_root / "train_chill_lr.py"
    assert reproduce_py.exists()
    assert train_lr_py.exists()

    # Temp working directory with a symlinked src/ so reproduce.py can run from here.
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    (work / "src").symlink_to(lwe_root / "src")
    # Ensure reproduce.py's internal `python3 ...` calls use the *same* interpreter
    # as pytest (important when `python` != `python3` on PATH).
    bin_dir = work / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    py3_link = bin_dir / "python3"
    if not py3_link.exists():
        py3_link.symlink_to(sys.executable)

    # Tiny synthetic instance (crafted to yield a non-empty contiguous Ichill under VarCut)
    q = 32
    N = 10
    m_rows = 32
    h = 2
    secret_type = "binary"

    # Orig A path (used only for cache keys / describe metadata)
    origA_path = work / "origA.npy"
    np.save(origA_path, np.random.default_rng(123).integers(0, q, size=(16, N), dtype=np.int64))

    # Secret input path (used for cache keys / describe arg)
    secret_input_path = work / "secret_input.npy"
    secret_input = np.zeros((N, 1), dtype=np.int64)
    secret_input[[0, 2], 0] = 1
    np.save(secret_input_path, secret_input)

    # Build reduced A with head(high)/mid(chill)/tail(low) variance profile
    hi = np.arange(-q // 2, q // 2, dtype=np.int64)  # [-16..15]
    mid = np.concatenate([np.zeros(m_rows // 2, dtype=np.int64), np.full(m_rows // 2, 8, dtype=np.int64)])
    lo = np.zeros(m_rows, dtype=np.int64)
    A_red = np.zeros((m_rows, N), dtype=np.int64)
    A_red[:, 0] = hi
    A_red[:, 1] = hi[::-1]
    A_red[:, 2] = mid
    A_red[:, 3] = mid
    A_red[:, 4] = mid
    A_red[:, 5] = mid
    A_red[:, 6] = lo
    A_red[:, 7] = lo
    A_red[:, 8] = lo
    A_red[:, 9] = lo

    # Secret has one 1 in cruel head and one 1 in chill band to ensure both classes in y over Ichill
    s = np.zeros(N, dtype=np.int64)
    s[0] = 1
    s[2] = 1
    noise = np.zeros(m_rows, dtype=np.int64)
    b_red = (A_red @ s + noise) % q

    # --- Compute the exact cache keys reproduce.py expects ---
    exp_name = f"n{N}q{q}"
    preproc_seed = 0
    ab_seed = 0
    lll_penalty = 10
    thresholds = "0.5,0.5,0.5"
    float_type = "double"
    bkz1 = 2
    bkz2 = 2
    m_param = 4
    num_secret_seeds = 1
    sigma = 1.0

    # Use reproduce.py helpers to prevent key drift.
    ccc_reproduce = _load_ccc_reproduce_module()
    preproc_cache_key = ccc_reproduce.compute_preproc_cache_key(
        INPUT_A=str(origA_path),
        N=N,
        Q=q,
        M=m_param,
        preproc_seed=preproc_seed,
        LLL_PENALTY=lll_penalty,
        THRESHOLDS=thresholds,
        FLOAT_TYPE=float_type,
        BKZ_BLOCK_SIZE=bkz1,
        BKZ_BLOCK_SIZE2=bkz2,
    )
    sample_cache_key = ccc_reproduce.compute_sample_cache_key(
        preproc_cache_key=preproc_cache_key,
        secret_path_for_ab=str(secret_input_path),
        MIN_HW=h,
        MAX_HW=h,
        SECR_DISTR=secret_type,
        SIGMA=sigma,
        num_secret_seeds=num_secret_seeds,
        ab_seed=ab_seed,
        max_samples="",
    )

    preproc_cache_dir = work / "preproc_cache" / exp_name / preproc_cache_key
    sample_cache_dir = work / "sample_cache" / exp_name / sample_cache_key
    preproc_cache_dir.mkdir(parents=True, exist_ok=True)
    sample_cache_dir.mkdir(parents=True, exist_ok=True)

    # Minimal params.pkl for generate_A_b.py --actions describe
    loaded_params = {
        "N": N,
        "Q": q,
        "lll_penalty": lll_penalty,
        "bkz_block_size": bkz1,
        "m": m_param,
        "reload_data": str(origA_path),
        "write_threshold": 1.0,
    }
    with open(preproc_cache_dir / "params.pkl", "wb") as f:
        pickle.dump(loaded_params, f)

    # Sample cache payload (what will become SAMPLE_DUMP_DIR after copytree)
    np.save(sample_cache_dir / "train_A.npy", A_red)
    np.save(sample_cache_dir / "orig_A.npy", A_red.copy())
    np.save(sample_cache_dir / "test_A.npy", A_red.copy())
    np.save(sample_cache_dir / "orig_b.npy", b_red.copy())

    secret_dir = sample_cache_dir / f"{secret_type}_secrets_h{h}_{h}"
    secret_dir.mkdir(parents=True, exist_ok=True)
    np.save(secret_dir / "secret.npy", s.reshape(N, 1))
    np.save(secret_dir / f"secret_{h}_0.npy", s)
    np.save(secret_dir / f"train_b_{h}_0.npy", b_red)
    np.save(secret_dir / f"orig_b_{h}_0.npy", b_red)

    # Params JSON for reproduce.py entrypoint (absolute paths so rel_path_to_inputs is irrelevant)
    params_json = [
        {
            "N": N,
            "Q": q,
            "MLWE_k": 0,
            "HW": h,
            "SECR_DISTR": secret_type,
            "SIGMA": sigma,
            "FLOAT_TYPE": float_type,
            "LLL_PENALTY": lll_penalty,
            "THRESHOLDS": thresholds,
            "BKZ_BLOCK_SIZE": bkz1,
            "BKZ_BLOCK_SIZE2": bkz2,
            "PREPROC_TIMEOUT": 1,
            "CNC_TIMEOUT": 1,
            "INPUT_A": str(origA_path),
            "INPUT_S": str(secret_input_path),
            "M": m_param,
            "NUM_SECRET_SEEDS": num_secret_seeds,
        }
    ]
    params_file = work / "params_tiny.json"
    params_file.write_text(json.dumps(params_json))

    # TrainChill output root
    out_root = work / "trainchill_data"
    results_path = work / "results.json"

    env = os.environ.copy()
    env.update(
        {
            "CNC_PARAMS_FILE": str(params_file),
            "CNC_RESULTS_PATH": str(results_path),
            "CNC_MAX_RUNS": "1",
            "CNC_SKIP_ATTACK": "1",
            # Keep store/<timestamp>/... so we can assert artifacts exist.
            "CNC_KEEP_STORE": "1",
            # Ensure we do NOT run BKZ/preprocess/samplegen in tests
            "CNC_REQUIRE_PREPROC_CACHE": "1",
            "CNC_REQUIRE_SAMPLE_CACHE": "1",
            # Make cache keys deterministic and immune to user shell exports.
            "CNC_FORCE_NEW_SECRET": "0",
            "CNC_MAX_SAMPLES": "",
            "CNC_PREPROC_SEED": str(preproc_seed),
            "CNC_AB_SEED": str(ab_seed),
            "CNC_NUM_SECRET_SEEDS": str(num_secret_seeds),
            "CNC_MIN_HW": str(h),
            "CNC_MAX_HW": str(h),
            # VarCut tuning for tiny fixture + no plotting
            "CNC_VARCUT_SMOOTH_W": "1",
            "CNC_VARCUT_PLATEAU_P": "2",
            "CNC_CHILL_MIN_SIZE": "1",
            "CNC_VARCUT_PLOT_LIMIT": "0",
            # TrainChill export
            "CNC_EXPORT_TRAINCHILL": "1",
            "CNC_TRAINCHILL_OUT_DIR": str(out_root),
            "CNC_TRAINCHILL_RESIDUAL_MODE": "oracle",
            "CNC_TRAINCHILL_EXPORT_ALL_SEEDS": "0",
            "CNC_TRAINCHILL_ENABLE_F4": "1",
            "CNC_TRAINCHILL_F4_MODE": "std_delta",
            "CNC_TRAINCHILL_FEATURE_VERSION": "trainchill_f_v1",
        }
    )
    env["PATH"] = f"{bin_dir}:{env.get('PATH','')}"

    # Run reproduce.py (dataset-only)
    proc = subprocess.run(
        [sys.executable, str(reproduce_py)],
        cwd=str(work),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, (
        "reproduce.py failed in dataset-only integration smoke.\n"
        f"exit_code={proc.returncode}\n"
        f"output:\n{proc.stdout}"
    )

    # Locate produced store + dataset dirs (timestamped)
    store_root = work / "store"
    assert store_root.is_dir(), f"Missing store/ directory under {work}"
    ts_dirs = [p for p in store_root.iterdir() if p.is_dir()]
    assert len(ts_dirs) == 1, f"Expected exactly one timestamp dir in store/, got {len(ts_dirs)}"
    ts = ts_dirs[0].name
    exp_dir = store_root / ts / exp_name
    sample_dump_dir = exp_dir / "lwe_samples"
    assert sample_dump_dir.is_dir(), f"Missing sample dump dir at {sample_dump_dir}"

    dataset_dir = out_root / exp_name / ts
    assert dataset_dir.is_dir(), f"Missing TrainChill dataset dir at {dataset_dir}"
    meta_files = sorted(dataset_dir.glob("trainchill_*.json"))
    npz_files = sorted(dataset_dir.glob("trainchill_*.npz"))
    assert meta_files and npz_files, "Missing TrainChill export artifacts (trainchill_*.json/.npz)."

    return {
        "work": work,
        "reproduce_py": reproduce_py,
        "train_lr_py": train_lr_py,
        "exp_name": exp_name,
        "ts": ts,
        "exp_dir": exp_dir,
        "sample_dump_dir": sample_dump_dir,
        "dataset_dir": dataset_dir,
        "meta_path": meta_files[0],
        "npz_path": npz_files[0],
        "out_root": out_root,
    }


def test_dataset_only_export_integration_smoke(integration_export: dict):
    """
    A) Dataset-only export integration smoke (no BKZ).
    Verifies reproduce.py produces expected artifacts and consistent metadata.
    """
    sample_dump_dir = integration_export["sample_dump_dir"]
    dataset_dir = integration_export["dataset_dir"]
    meta_path = integration_export["meta_path"]

    # Artifacts
    assert (sample_dump_dir / "train_A.npy").exists(), "artifact missing: train_A.npy"
    assert (sample_dump_dir / "varcut.json").exists(), "artifact missing: varcut.json"
    secret_dir = next(sample_dump_dir.glob("binary_secrets_h*_*/"), None)
    assert secret_dir is not None, "artifact missing: binary_secrets_h*/ directory"
    assert list(secret_dir.glob("train_b_*.npy")), "artifact missing: train_b_*.npy"
    assert list(dataset_dir.glob("trainchill_*.json")), "artifact missing: trainchill_*.json"
    assert list(dataset_dir.glob("trainchill_*.npz")), "artifact missing: trainchill_*.npz"

    meta = json.loads(Path(meta_path).read_text())

    # Meta invariants
    assert meta.get("varcut", {}).get("index_space") == "train_A_profile", (
        "index-space mismatch: expected train_A_profile.\n"
        f"Got: {meta.get('varcut', {}).get('index_space')}"
    )
    assert meta.get("feature_version") is not None, "Missing feature_version in TrainChill meta."
    assert meta.get("dataset", {}).get("feature_version") == meta.get("feature_version"), (
        "feature_version mismatch between top-level and dataset.feature_version.\n"
        f"top={meta.get('feature_version')} dataset={meta.get('dataset', {}).get('feature_version')}"
    )
    feats = meta.get("dataset", {}).get("features")
    assert isinstance(feats, list) and len(feats) > 0, "dataset.features missing/empty in TrainChill meta."
    assert meta.get("f4_mode") == "std_delta", (
        "f4_mode mismatch: expected std_delta (from env).\n"
        f"Got: {meta.get('f4_mode')}"
    )
    assert meta.get("instance_group_id_source") == "md5(train_A.npy)", (
        "instance_group_id_source mismatch: expected md5(train_A.npy).\n"
        f"Got: {meta.get('instance_group_id_source')}"
    )


@pytest.fixture()
def trained_lr(integration_export: dict, tmp_path: Path) -> dict:
    """
    TrainChill LR training integration smoke: run train_chill_lr.py via subprocess.
    """
    dataset_dir = integration_export["dataset_dir"]
    train_lr_py = integration_export["train_lr_py"]
    work = integration_export["work"]

    out_dir = work / "lr_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(train_lr_py),
            "--data_root",
            str(dataset_dir),
            "--mode",
            "oracle",
            "--seed",
            "0",
            "--out_dir",
            str(out_dir),
        ],
        cwd=str(work),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, (
        "train_chill_lr.py failed integration smoke.\n"
        f"exit_code={proc.returncode}\n"
        f"output:\n{proc.stdout}"
    )
    model_path = out_dir / "chill_lr.joblib"
    metrics_path = out_dir / "metrics.json"
    assert model_path.exists(), "Missing model artifact: chill_lr.joblib"
    assert metrics_path.exists(), "Missing metrics artifact: metrics.json"
    return {"out_dir": out_dir, "model_path": model_path, "metrics_path": metrics_path}


def test_lr_training_integration_smoke(trained_lr: dict):
    """
    B) LR training integration smoke.
    Just checks the script runs and writes expected outputs.
    """
    assert trained_lr["model_path"].exists()
    assert trained_lr["metrics_path"].exists()


def test_toy_ccc_e2e_hook_smoke(integration_export: dict, trained_lr: dict):
    """
    C) Optional toy E2E CCC hook smoke (minimal wiring check).
    """
    import joblib

    meta = json.loads(Path(integration_export["meta_path"]).read_text())
    q = int(meta["params"]["q"])

    A_path = (integration_export["work"] / meta["paths"]["train_A"]).resolve()
    b_path = (integration_export["work"] / meta["paths"]["train_b"]).resolve()
    s_path = (integration_export["work"] / meta["paths"]["secret"]).resolve()
    vc_path = A_path.parent / "varcut.json"

    assert A_path.exists(), f"Missing train_A at {A_path}"
    assert b_path.exists(), f"Missing train_b at {b_path}"
    assert s_path.exists(), f"Missing secret at {s_path}"
    assert vc_path.exists(), f"Missing varcut.json at {vc_path}"

    A = np.load(A_path, mmap_mode="r")
    b = np.load(b_path).astype(np.int64).reshape(-1)
    s = np.load(s_path).astype(np.int64).reshape(-1)
    vc = json.loads(vc_path.read_text())

    Icruel = list(meta["varcut"]["Icruel"])
    Ichill = list(meta["varcut"]["Ichill"])
    assert len(Ichill) > 0, "Ichill is empty; cannot run CCC hook smoke."

    # Oracle cruel guess (wiring only)
    Icr = np.asarray(Icruel, dtype=int)
    r = (b - (np.asarray(A[:, Icr], dtype=np.int64) @ s[Icr]))  # raw
    r = (r + q // 2) % q - q // 2  # center

    X, j_order = build_trainchill_X_v1(
        A_red=np.asarray(A, dtype=np.int64),
        b_red=b,
        q=q,
        Ichill=Ichill,
        r=r,
        v_raw=np.asarray(vc["v_raw"], dtype=float),
        v_smooth=np.asarray(vc["v_smooth"], dtype=float),
        f4_mode=str(meta.get("f4_mode", "none")),
    )
    assert len(j_order) == len(Ichill), "len(j_order) != len(Ichill)"
    assert np.array_equal(j_order.astype(int), np.asarray(Ichill, dtype=int)), "j_order != Ichill (alignment broken)"

    pack = joblib.load(trained_lr["model_path"])
    clf = pack["model"]
    scaler = pack["scaler"]
    p = clf.predict_proba(scaler.transform(X))[:, 1]
    assert len(p) == len(Ichill), "len(p_j) != len(Ichill)"

    b_chill = min(2, len(Ichill))
    top = np.argsort(-p)[:b_chill]
    chosen = [int(Ichill[i]) for i in top.tolist()]
    assert len(set(chosen)) == b_chill, "candidate support size != b_chill"

    # Optional: compute recall@b_chill (non-negative)
    y_true = s[np.asarray(Ichill, dtype=int)]
    n_pos = int(np.sum(y_true != 0))
    if n_pos > 0:
        hit = int(np.sum(s[np.asarray(chosen, dtype=int)] != 0))
        recall = hit / n_pos
        assert recall >= 0.0


