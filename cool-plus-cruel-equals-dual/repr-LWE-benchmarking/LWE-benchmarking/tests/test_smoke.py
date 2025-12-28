"""
Fast CCC integrity smoke-suite (no BKZ / no preprocessing).

Note: pytest is configured to run quiet (`-q`) via pytest.ini, so “no logs” is
expected unless you run `pytest -s`.
"""

import io
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest


# Load the *correct* reproduce.py (the parent repo wrapper) explicitly by filepath.
# This avoids accidental shadowing by LWE-benchmarking/reproduce.py when running with PYTHONPATH.
_REPR_ROOT = Path(__file__).resolve().parents[2]  # .../repr-LWE-benchmarking
_REPRODUCE_PY = _REPR_ROOT / "reproduce.py"
assert _REPRODUCE_PY.exists(), f"Expected reproduce.py at {_REPRODUCE_PY}"
_spec = importlib.util.spec_from_file_location("ccc_reproduce", str(_REPRODUCE_PY))
assert _spec and _spec.loader
reproduce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reproduce)  # type: ignore[attr-defined]

from src.ccc.chill_features import build_trainchill_X_v1  # noqa: E402
from train_chill_lr import Instance, load_instances, split_by_group  # noqa: E402


def test_pytest_smoke():
    assert True


@pytest.fixture()
def tiny_trainchill_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """
    Tiny, self-contained TrainChill export fixture created on-the-fly.
    This avoids any BKZ/preprocessing and runs in milliseconds.
    """
    # Tiny parameters
    q = 32
    N = 6
    m_rows = 25
    secret_type = "binary"
    h = 2
    seed_i = 0

    # Filesystem layout expected by export_trainchill_instance()
    sample_dump_dir = tmp_path / "lwe_samples"
    sample_dump_dir.mkdir(parents=True, exist_ok=True)
    secret_dir = sample_dump_dir / f"{secret_type}_secrets_h{h}_{h}"
    secret_dir.mkdir(parents=True, exist_ok=True)

    # Deterministic toy data
    rng = np.random.default_rng(0)
    A = rng.integers(0, q, size=(m_rows, N), dtype=np.int64)
    s = np.zeros(N, dtype=np.int64)
    s[[0, 2]] = 1  # HW=2
    e = rng.integers(-1, 2, size=m_rows, dtype=np.int64)
    b = (A @ s + e) % q

    np.save(sample_dump_dir / "train_A.npy", A)
    np.save(secret_dir / f"secret_{h}_{seed_i}.npy", s)
    np.save(secret_dir / f"train_b_{h}_{seed_i}.npy", b)

    # Minimal, explicit zoning in train_A_profile index space.
    Icruel = [0, 1]
    Ichill = [2, 3]
    Icool = [4, 5]

    # Provide profile arrays used by F1 (avoid relying on full VarCut here).
    Ac = reproduce._center_mod_q(A, q).astype(np.float64)
    std_cols = Ac.std(axis=0)
    v_raw = (std_cols / float(q)).astype(float)
    v_smooth = v_raw.copy()

    varcut = {
        "index_space": "train_A_profile",
        "Icruel": Icruel,
        "Ichill": Ichill,
        "Icool": Icool,
        "sizes": {"cruel": len(Icruel), "chill": len(Ichill), "cool": len(Icool)},
        "perm_zoned": Icruel + Ichill + Icool,
        "perm_zoned_inv": list(range(N)),
        "v_raw": v_raw.tolist(),
        "v_smooth": v_smooth.tolist(),
    }

    # Force export into tmp dir
    out_root = tmp_path / "trainchill_out"
    monkeypatch.setenv("CNC_EXPORT_TRAINCHILL", "1")
    monkeypatch.setenv("CNC_TRAINCHILL_OUT_DIR", str(out_root))
    monkeypatch.setenv("CNC_TRAINCHILL_RESIDUAL_MODE", "oracle")
    monkeypatch.setenv("CNC_TRAINCHILL_ENABLE_F4", "1")
    monkeypatch.setenv("CNC_TRAINCHILL_F4_MODE", "std_delta")
    monkeypatch.setenv("CNC_TRAINCHILL_FEATURE_VERSION", "trainchill_f_v1")

    # Run exporter directly (no BKZ)
    logfile = io.StringIO()
    reproduce.export_trainchill_instance(
        sample_dump_dir=str(sample_dump_dir),
        exp_name="toy",
        timestamp="t0",
        q=q,
        N=N,
        min_hw=h,
        max_hw=h,
        secret_type=secret_type,
        num_secret_seeds=1,
        varcut=varcut,
        preproc_cfg={"preproc_cache_dir": "dummy", "sample_cache_dir": "dummy"},
        logfile=logfile,
    )

    out_dir = out_root / "toy" / "t0"
    meta_path = out_dir / f"trainchill_toy_t0_h{h}_seed{seed_i}_oracle.json"
    npz_path = meta_path.with_suffix(".npz")
    assert meta_path.exists(), f"Exporter did not write meta json at {meta_path}"
    assert npz_path.exists(), f"Exporter did not write npz at {npz_path}"

    meta = json.loads(meta_path.read_text())
    data = np.load(npz_path)
    X = data["X"]
    j = data["j"]

    return {
        "q": q,
        "N": N,
        "A": A,
        "b": b,
        "s": s,
        "varcut": varcut,
        "meta": meta,
        "X": X,
        "j": j,
    }


def test_instance_group_id_md5_content_invariant(tiny_trainchill_export: dict, tmp_path: Path):
    """
    Test 1: Group-id invariance (md5 content hash).

    Invariant:
      - instance_group_id == md5(train_A.npy contents)
      - same content written under a different path => same id
      - different content => different id

    Failure means: leakage risk / split invalid / non-portable grouping across machines.
    """
    meta = tiny_trainchill_export["meta"]
    train_a_path = Path(meta["paths"]["train_A"])
    gid = str(meta["instance_group_id"])

    # Same-path check
    md5_1 = reproduce._file_md5(str(train_a_path))
    assert gid == md5_1, (
        "instance_group_id does not equal md5(train_A.npy).\n"
        f"instance_group_id={gid}\n"
        f"md5(train_A.npy)={md5_1}\n"
        "Root cause: grouping derived from paths/params instead of file contents (leakage risk)."
    )

    # Copy same bytes to a different path => same id
    copy_path = tmp_path / "copy_train_A.npy"
    copy_path.write_bytes(train_a_path.read_bytes())
    md5_2 = reproduce._file_md5(str(copy_path))
    assert md5_2 == md5_1 == gid, (
        "md5(train_A.npy) changed after copying identical contents.\n"
        "Root cause: hash is not content-based or file read is inconsistent."
    )

    # Mutate contents => different id
    A2 = np.load(train_a_path).copy()
    A2[0, 0] = int(A2[0, 0] + 1)
    diff_path = tmp_path / "diff_train_A.npy"
    np.save(diff_path, A2)
    md5_3 = reproduce._file_md5(str(diff_path))
    assert md5_3 != gid, (
        "md5(train_A.npy) did not change after modifying the file contents.\n"
        "Root cause: group id is not actually derived from train_A.npy content."
    )


@pytest.fixture()
def noncontig_varcut(tmp_path: Path) -> dict:
    """
    Build a deterministic A whose variance profile creates a non-contiguous Ichill,
    triggering VarCut trimming logic.
    """
    q = 32
    m_rows = 32
    n = 10

    # Deterministic columns:
    # - high variance (cruel): uniform-ish values in [-16..15] => v ~ 0.288
    hi = np.arange(-q // 2, q // 2, dtype=np.int64)  # [-16..15], length 32
    # - medium variance (chill): {0, 8} equally likely => std=4 => v=0.125
    mid = np.concatenate([np.zeros(m_rows // 2, dtype=np.int64), np.full(m_rows // 2, 8, dtype=np.int64)])
    # - low variance (cool): all zeros => v=0
    lo = np.zeros(m_rows, dtype=np.int64)

    A = np.zeros((m_rows, n), dtype=np.int64)
    A[:, 0] = hi
    A[:, 1] = hi[::-1]
    A[:, 2] = mid
    A[:, 3] = mid
    A[:, 4] = lo  # cool dip splits chill
    A[:, 5] = mid
    A[:, 6] = mid
    A[:, 7] = mid
    A[:, 8] = lo
    A[:, 9] = lo

    train_a_path = tmp_path / "train_A.npy"
    np.save(train_a_path, A)

    varcut = reproduce.compute_varcut_for_trainA(
        str(train_a_path),
        q,
        smooth_w=1,  # no smoothing => preserve the cool dip
        plateau_p=2,
        alpha=0.7,
        beta=0.2,
        chill_min=1,
        chill_max=100,
        adjust_step=0.01,
        adjust_max_iter=50,
    )
    return {"q": q, "A": A, "train_a_path": train_a_path, "varcut": varcut}


def _segments(idxs: list[int]) -> list[tuple[int, int]]:
    if not idxs:
        return []
    idxs = sorted(idxs)
    segs: list[tuple[int, int]] = []
    s = p = idxs[0]
    for i in idxs[1:]:
        if i == p + 1:
            p = i
        else:
            segs.append((s, p))
            s = p = i
    segs.append((s, p))
    return segs


def test_varcut_index_space_and_trim_metadata(noncontig_varcut: dict):
    """
    Test 2a: VarCut metadata invariants (index space + trimming flags).

    Failure means: zoning inconsistent with stored metadata; features trained on wrong columns.
    """
    vc = noncontig_varcut["varcut"]

    assert vc.get("index_space") == "train_A_profile", (
        "VarCut index_space mismatch.\n"
        f"Expected 'train_A_profile', got {vc.get('index_space')!r}.\n"
        "Root cause: zone indices not aligned with train_A.npy column order."
    )

    assert bool(vc.get("trimmed_non_contiguous_chill")) is True, (
        "Expected trimmed_non_contiguous_chill=True for this fixture (non-contiguous chill not detected)."
    )
    assert vc.get("ichill_before_trim") is not None, (
        "trimmed_non_contiguous_chill=True but ichill_before_trim missing.\n"
        "Root cause: metadata not recording pre-trim chill set; hard to audit zoning."
    )

    old_Ich = list(vc["ichill_before_trim"])
    new_Ich = list(vc["Ichill"])

    assert len(_segments(old_Ich)) > 1, (
        "Fixture construction failed: expected pre-trim Ichill to be non-contiguous.\n"
        f"ichill_before_trim={old_Ich}"
    )
    assert len(_segments(new_Ich)) <= 1, (
        "Post-trim Ichill is still non-contiguous.\n"
        f"Ichill={new_Ich}"
    )
    if len(new_Ich) >= 2:
        assert max(new_Ich) - min(new_Ich) + 1 == len(new_Ich), (
            "Post-trim Ichill is not contiguous.\n"
            f"Ichill={new_Ich}"
        )

    # Specific expected trim: keep the larger middle segment [5..7]
    assert new_Ich == [5, 6, 7], (
        "VarCut trimming kept an unexpected chill segment.\n"
        "Expected Ichill=[5,6,7] (largest segment), got:\n"
        f"Ichill={new_Ich}\n"
        "Root cause: trimming tie-break/segment logic changed."
    )

    # Removed indices must be reassigned to cruel/cool based on side of kept segment
    removed = sorted(set(old_Ich) - set(new_Ich))
    assert removed == [2, 3], f"Unexpected removed indices: {removed}"
    a = min(new_Ich)
    Icr = set(vc["Icruel"])
    Ico = set(vc["Icool"])
    for idx in removed:
        if idx < a:
            assert idx in Icr, f"Removed chill idx {idx} (<{a}) should be reassigned to Icruel."
        else:
            assert idx in Ico, f"Removed chill idx {idx} (>{a}) should be reassigned to Icool."


def test_varcut_perm_inverse(noncontig_varcut: dict):
    """
    Test 2b: Permutation invertibility.

    Failure means: zone grouping/unpermute broken (high severity for CCC wiring).
    """
    vc = noncontig_varcut["varcut"]
    perm = list(vc["perm_zoned"])
    inv = list(vc["perm_zoned_inv"])
    n = int(vc["n"])

    assert sorted(perm) == list(range(n)), (
        "perm_zoned is not a valid permutation of [0..n-1].\n"
        f"perm_zoned (sorted)={sorted(perm)}"
    )
    assert sorted(inv) == list(range(n)), (
        "perm_zoned_inv is not a valid permutation of [0..n-1].\n"
        f"perm_zoned_inv (sorted)={sorted(inv)}"
    )

    for i in range(n):
        pi = perm[i]
        assert inv[pi] == i, (
            "Permutation inverse property failed: perm_zoned_inv[perm_zoned[i]] != i\n"
            f"i={i} perm_zoned[i]={pi} perm_zoned_inv[perm_zoned[i]]={inv[pi]}"
        )


def test_center_mod_q_idempotent_and_range():
    """
    Test 3a: Centering invariants.

    Failure means: scorer/features inconsistent; silent quality degradation likely.
    """
    for q in (31, 32, 127, 128):
        half = q // 2
        xs = np.array(
            [
                -3 * q,
                -q,
                -half - 1,
                -half,
                -half + 1,
                -1,
                0,
                1,
                half - 1,
                half,
                half + 1,
                q,
                3 * q,
            ],
            dtype=np.int64,
        )
        xs = np.concatenate([xs, np.random.default_rng(q).integers(-10_000, 10_000, size=200, dtype=np.int64)])
        y = reproduce._center_mod_q(xs, q)
        y2 = reproduce._center_mod_q(y, q)
        assert np.array_equal(y2, y), f"_center_mod_q not idempotent for q={q}"
        assert int(y.min()) >= -half and int(y.max()) <= half, (
            "Centered values out of expected range.\n"
            f"q={q} half={half} y.min={int(y.min())} y.max={int(y.max())}"
        )


def test_residual_recompute_matches_export(tiny_trainchill_export: dict):
    """
    Test 3b: Residual recompute matches exporter semantics.

    Failure means: scorer/features inconsistent; silent degradation very likely.
    """
    meta = tiny_trainchill_export["meta"]
    q = int(tiny_trainchill_export["q"])
    A = np.asarray(tiny_trainchill_export["A"], dtype=np.int64)
    b = np.asarray(tiny_trainchill_export["b"], dtype=np.int64).reshape(-1)
    s = np.asarray(tiny_trainchill_export["s"], dtype=np.int64).reshape(-1)
    Icr = np.asarray(meta["varcut"]["Icruel"], dtype=int)

    r_direct = reproduce._center_mod_q(b - (A[:, Icr] @ s[Icr]), q)
    r_oracle = reproduce._compute_residual_oracle(
        meta["paths"]["train_A"],
        meta["paths"]["train_b"],
        s,
        list(Icr.astype(int)),
        q,
        chunk_rows=7,
    )
    assert np.array_equal(r_direct, r_oracle), (
        "Residual recompute mismatch.\n"
        "Root causes: centering semantics drift or cruel-index slicing mismatch."
    )


def test_f4_std_delta_matches_direct_definition_random_js(tiny_trainchill_export: dict):
    """
    Test 5: F4(std_delta) spot-check against direct definition.

    Failure means: F4 feature is wrong; LR conclusions unreliable.
    """
    meta = tiny_trainchill_export["meta"]
    assert meta.get("f4_mode") == "std_delta", "Fixture must export std_delta for this test."

    q = int(tiny_trainchill_export["q"])
    A = np.asarray(tiny_trainchill_export["A"], dtype=np.int64)
    b = np.asarray(tiny_trainchill_export["b"], dtype=np.int64).reshape(-1)
    s = np.asarray(tiny_trainchill_export["s"], dtype=np.int64).reshape(-1)
    X = np.asarray(tiny_trainchill_export["X"], dtype=np.float32)

    feats = list(meta["dataset"]["features"])
    i_base = feats.index("f4_base_std_norm")
    i_m = feats.index("f4_minus_std_norm")
    i_p = feats.index("f4_plus_std_norm")
    i_dm = feats.index("f4_minus_delta_std_norm")
    i_dp = feats.index("f4_plus_delta_std_norm")

    Ichill = list(meta["varcut"]["Ichill"])
    Icr = np.asarray(meta["varcut"]["Icruel"], dtype=int)

    r = reproduce._center_mod_q(b - (A[:, Icr] @ s[Icr]), q)
    r = reproduce._center_mod_q(r, q)  # ensure centered
    base = float(np.std(r.astype(np.float64)) / float(q))

    rng = np.random.default_rng(0)
    pick = rng.choice(len(Ichill), size=min(5, len(Ichill)), replace=False)
    for row_idx in pick:
        j = int(Ichill[row_idx])
        a = reproduce._center_mod_q(A[:, j], q)
        minus = reproduce._center_mod_q(r - a, q)
        plus = reproduce._center_mod_q(r + a, q)
        m = float(np.std(minus.astype(np.float64)) / float(q))
        p = float(np.std(plus.astype(np.float64)) / float(q))

        tol = 1e-6
        assert abs(float(X[row_idx, i_base]) - base) <= tol
        assert abs(float(X[row_idx, i_m]) - m) <= tol
        assert abs(float(X[row_idx, i_p]) - p) <= tol
        assert abs(float(X[row_idx, i_dm]) - (m - base)) <= tol, (
            "f4_minus_delta_std_norm mismatch.\n"
            f"j={j} expected={(m-base)} got={float(X[row_idx, i_dm])}"
        )
        assert abs(float(X[row_idx, i_dp]) - (p - base)) <= tol, (
            "f4_plus_delta_std_norm mismatch.\n"
            f"j={j} expected={(p-base)} got={float(X[row_idx, i_dp])}"
        )


def test_dataset_mixing_guardrail_refuses_mismatched_features(tmp_path: Path):
    """
    Optional: Dataset mixing guardrail.

    Invariant: load_instances() refuses to load instances with different dataset.features or feature_version.
    """
    root = tmp_path / "mix"
    root.mkdir()

    def write_instance(name: str, *, features: list[str], feature_version: str):
        meta = {
            "instance_id": name,
            "instance_group_id": "g",
            "export_mode": {"mode": "oracle"},
            "feature_version": feature_version,
            "dataset": {"features": features, "feature_version": feature_version},
        }
        (root / f"trainchill_{name}.json").write_text(json.dumps(meta))
        np.savez_compressed(
            root / f"trainchill_{name}.npz",
            X=np.zeros((1, len(features)), dtype=np.float32),
            y=np.zeros((1,), dtype=np.int8),
            j=np.zeros((1,), dtype=np.int32),
            w=np.ones((1,), dtype=np.float32),
        )

    write_instance("a", features=["x1", "x2"], feature_version="trainchill_f_v1")
    write_instance("b", features=["x1", "x2", "x3"], feature_version="trainchill_f_v1")  # mismatch

    with pytest.raises(SystemExit):
        load_instances(root)

def test_inference_helper_reproduces_exported_X_bitexact(tiny_trainchill_export: dict):
    """
    Test 4: Exporter vs inference helper match (highest severity).

    Failure means: training/inference mismatch (catastrophic).
    """
    q = int(tiny_trainchill_export["q"])
    A = np.asarray(tiny_trainchill_export["A"], dtype=np.int64)
    b = np.asarray(tiny_trainchill_export["b"], dtype=np.int64).reshape(-1)
    s = np.asarray(tiny_trainchill_export["s"], dtype=np.int64).reshape(-1)
    meta = tiny_trainchill_export["meta"]
    varcut = tiny_trainchill_export["varcut"]
    X_exp = np.asarray(tiny_trainchill_export["X"])

    Ichill = list(meta["varcut"]["Ichill"])
    Icruel = list(meta["varcut"]["Icruel"])

    # Recompute residual r with exact exporter semantics.
    Icr = np.asarray(Icruel, dtype=int)
    r = reproduce._center_mod_q(b - (A[:, Icr] @ s[Icr]), q)

    X_inf, j_order = build_trainchill_X_v1(
        A_red=A,
        b_red=b,
        q=q,
        Ichill=Ichill,
        r=r,
        v_raw=np.asarray(varcut["v_raw"], dtype=float),
        v_smooth=np.asarray(varcut["v_smooth"], dtype=float),
        f4_mode=str(meta.get("f4_mode", "none")),
    )

    assert np.array_equal(j_order.astype(int), np.asarray(Ichill, dtype=int)), (
        "Inference helper returned a different j_order than meta['varcut']['Ichill'].\n"
        "This breaks alignment p_j ↔ Ichill.\n"
        f"Expected Ichill: {Ichill}\nGot j_order: {j_order.tolist()}"
    )
    assert X_inf.shape == X_exp.shape, (
        "Feature vector shape drift between exporter and inference helper.\n"
        f"Exporter X.shape={X_exp.shape}, inference X.shape={X_inf.shape}"
    )
    diff = float(np.max(np.abs(X_inf.astype(np.float64) - X_exp.astype(np.float64))))
    assert diff <= 1e-12, (
        "Exporter/inference feature mismatch detected.\n"
        f"max_abs_diff={diff}\n"
        "Likely root causes: feature ordering drift, centering mismatch, or Ichill alignment bug."
    )


def test_split_by_instance_group_no_overlap():
    """
    Test 6: Leakage-safe split: no overlap by group.

    Failure means: metrics are meaningless / inflated.
    """
    # Build a small synthetic dataset with multiple instances per group.
    groups = [f"g{i}" for i in range(5)]
    instances = []
    for gid in groups:
        for k in range(2):
            instances.append(
                Instance(
                    meta={"instance_group_id": gid, "instance_id": f"{gid}_{k}"},
                    X=np.zeros((1, 1), dtype=np.float32),
                    y=np.zeros((1,), dtype=np.int8),
                    w=np.ones((1,), dtype=np.float32),
                )
            )

    train, val, test, split = split_by_group(instances, seed=0, train_frac=0.6, val_frac=0.2)

    train_g = set(split["train_groups"])
    val_g = set(split["val_groups"])
    test_g = set(split["test_groups"])

    assert train_g.isdisjoint(val_g) and train_g.isdisjoint(test_g) and val_g.isdisjoint(test_g), (
        "Group overlap across splits.\n"
        f"train∩val={sorted(train_g & val_g)}\n"
        f"train∩test={sorted(train_g & test_g)}\n"
        f"val∩test={sorted(val_g & test_g)}"
    )
    assert train_g | val_g | test_g == set(groups), (
        "Split does not cover all groups.\n"
        f"Expected groups={sorted(groups)}\n"
        f"Got union={sorted(train_g | val_g | test_g)}"
    )

    # Every instance belongs to exactly one split (no duplicates / no drops).
    all_ids = {id(i) for i in instances}
    tr_ids = {id(i) for i in train}
    va_ids = {id(i) for i in val}
    te_ids = {id(i) for i in test}
    assert tr_ids.isdisjoint(va_ids) and tr_ids.isdisjoint(te_ids) and va_ids.isdisjoint(te_ids), (
        "An instance appears in multiple splits (duplication/leakage)."
    )
    assert tr_ids | va_ids | te_ids == all_ids, (
        "Some instances were lost or duplicated during splitting.\n"
        f"total={len(all_ids)} train={len(tr_ids)} val={len(va_ids)} test={len(te_ids)}"
    )

    # Sanity: membership by group id agrees with split groups
    for ins in train:
        assert ins.meta["instance_group_id"] in train_g
    for ins in val:
        assert ins.meta["instance_group_id"] in val_g
    for ins in test:
        assert ins.meta["instance_group_id"] in test_g