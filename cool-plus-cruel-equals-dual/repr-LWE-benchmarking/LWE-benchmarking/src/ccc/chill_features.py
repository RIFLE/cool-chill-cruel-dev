"""
TrainChill feature extraction for inference-time use.

Goal: given (A_red, b_red, q, Ichill, residual r), return (X, j_order) such that
row i in X corresponds to column j_order[i] (and j_order matches Ichill order).

This mirrors the TrainChill exporter feature semantics (feature_version v1).
"""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import numpy as np


FEATURE_VERSION_V1 = "trainchill_f_v1"


def _center_mod_q(x: np.ndarray, q: int) -> np.ndarray:
    """Map Z_q representative to (-q/2, q/2] as int64 (matches reproduce.py)."""
    return (x + q // 2) % q - q // 2


def _moving_average_edge(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x.astype(float)
    w = int(w)
    pad = w // 2
    xpad = np.pad(x.astype(float), (pad, pad), mode="edge")
    kernel = np.ones(w, dtype=float) / float(w)
    return np.convolve(xpad, kernel, mode="valid")


def feature_names_v1(*, f4_mode: str = "none") -> list[str]:
    """
    Return feature name list for v1.

    f4_mode:
      - "none": F1–F3 only
      - "std_delta": add std-based score deltas (repo scorer-aligned; not thesis dual-bank)
    """
    base = [
        # F1: variance profile (v_j) and its local shape
        "v_raw",
        "log_v_raw",
        "v_smooth",
        "dv",
        "ddv",
        "mu_win",
        "var_win",
        # F2: per-column centered moments
        "col_l2_norm_norm",
        "col_linf_norm",
        "col_std_norm",
        "col_skew",
        "col_kurt",
        # F3: coupling with residual r
        "dot_scaled",
        "corr",
    ]
    f4_mode = str(f4_mode).strip().lower()
    if f4_mode == "std_delta":
        base += [
            "f4_base_std_norm",
            "f4_minus_std_norm",
            "f4_plus_std_norm",
            "f4_minus_delta_std_norm",
            "f4_plus_delta_std_norm",
        ]
    elif f4_mode not in ("none", ""):
        raise ValueError(f"unsupported f4_mode={f4_mode!r} for v1")
    return base


def build_trainchill_X_v1(
    A_red: np.ndarray,
    b_red: np.ndarray | None,
    q: int,
    Ichill: Sequence[int],
    r: np.ndarray,
    *,
    # profile options (used only if v_raw/v_smooth not provided)
    smooth_w: int = 5,
    # local window for mu_win/var_win
    feat_window: int = 2,
    # allow reusing cached profile arrays (e.g., from varcut.json)
    v_raw: np.ndarray | None = None,
    v_smooth: np.ndarray | None = None,
    # optional F4-like family
    f4_mode: str = "none",
    # chunking for large m
    chunk_rows: int = 50000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute TrainChill v1 features for the chill indices.

    Args:
      A_red: reduced A (m_rows, N), usually int64 in [0,q)
      b_red: unused (kept for minimal CCC interface symmetry)
      q: modulus
      Ichill: indices in the *train_A_profile* column order
      r: centered residual vector (m_rows,), integer-like in (-q/2, q/2]

    Returns:
      X: (len(Ichill), d) float32 feature matrix
      j_order: (len(Ichill),) int32 == Ichill (preserves input order)
    """
    del b_red  # not needed if r is provided

    A = A_red
    if A.ndim != 2:
        raise ValueError(f"A_red must be 2D, got shape {getattr(A, 'shape', None)}")
    m_rows, N = map(int, A.shape)

    j_order = np.asarray(list(Ichill), dtype=np.int32)
    if j_order.size == 0:
        return np.zeros((0, 0), dtype=np.float32), j_order

    # Residual: use float64 for math; ensure integer-centering semantics
    r_arr = np.asarray(r)
    if r_arr.shape[0] != m_rows:
        raise ValueError(f"r length {r_arr.shape[0]} != A rows {m_rows}")
    if np.issubdtype(r_arr.dtype, np.integer):
        r_center = _center_mod_q(r_arr.astype(np.int64, copy=False), int(q)).astype(np.float64)
    else:
        # assume already centered (typically exporter casts int residual to float64)
        r_center = r_arr.astype(np.float64, copy=False)

    eps = 1e-9

    # Profile arrays (v_raw/v_smooth) for dv/ddv and local mean/var
    if v_raw is None or v_smooth is None:
        # compute per-column std of centered A
        count = 0
        mean = np.zeros(N, dtype=np.float64)
        M2 = np.zeros(N, dtype=np.float64)
        for start in range(0, m_rows, int(chunk_rows)):
            stop = min(start + int(chunk_rows), m_rows)
            Ach = np.asarray(A[start:stop, :], dtype=np.int64)
            k = int(Ach.shape[0])
            if k == 0:
                continue
            centered = _center_mod_q(Ach, int(q)).astype(np.float64)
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
        if count <= 0:
            raise ValueError("no rows in A_red")
        std_cols = np.sqrt(np.maximum(M2 / float(count), 0.0))
        v_raw_arr = std_cols / float(q)
        v_sm_arr = _moving_average_edge(v_raw_arr, int(smooth_w))
    else:
        v_raw_arr = np.asarray(v_raw, dtype=float).reshape(-1)
        v_sm_arr = np.asarray(v_smooth, dtype=float).reshape(-1)
        if v_raw_arr.shape[0] != N or v_sm_arr.shape[0] != N:
            raise ValueError(f"v_raw/v_smooth length mismatch: got {v_raw_arr.shape[0]}/{v_sm_arr.shape[0]}, expected {N}")

    dv = np.zeros_like(v_sm_arr)
    ddv = np.zeros_like(v_sm_arr)
    dv[:-1] = v_sm_arr[1:] - v_sm_arr[:-1]
    ddv[1:-1] = v_sm_arr[2:] - 2 * v_sm_arr[1:-1] + v_sm_arr[:-2]

    def local_mean_var(arr: np.ndarray, j: int, w: int) -> tuple[float, float]:
        a = max(0, j - w)
        b = min(len(arr), j + w + 1)
        win = arr[a:b]
        return float(np.mean(win)), float(np.var(win))

    # Per-column moments for chill columns only (F2)
    s1 = np.zeros(len(j_order), dtype=np.float64)
    s2 = np.zeros(len(j_order), dtype=np.float64)
    s3 = np.zeros(len(j_order), dtype=np.float64)
    s4 = np.zeros(len(j_order), dtype=np.float64)
    maxabs = np.zeros(len(j_order), dtype=np.float64)
    count = 0
    for start in range(0, m_rows, int(chunk_rows)):
        stop = min(start + int(chunk_rows), m_rows)
        Ach = np.asarray(A[start:stop, j_order], dtype=np.int64)
        Ac = _center_mod_q(Ach, int(q)).astype(np.float64)
        s1 += Ac.sum(axis=0)
        s2 += (Ac ** 2).sum(axis=0)
        s3 += (Ac ** 3).sum(axis=0)
        s4 += (Ac ** 4).sum(axis=0)
        maxabs = np.maximum(maxabs, np.max(np.abs(Ac), axis=0))
        count += int(Ac.shape[0])
    if count <= 0:
        raise ValueError("no rows in A_red (moments)")
    m1 = s1 / float(count)
    m2 = s2 / float(count)
    m3 = s3 / float(count)
    m4 = s4 / float(count)
    mu2 = np.maximum(m2 - m1 ** 2, 0.0)
    col_std = np.sqrt(mu2)
    mu3 = m3 - 3 * m2 * m1 + 2 * (m1 ** 3)
    mu4 = m4 - 4 * m3 * m1 + 6 * m2 * (m1 ** 2) - 3 * (m1 ** 4)
    col_skew = mu3 / (np.power(mu2 + eps, 1.5))
    col_kurt = (mu4 / ((mu2 + eps) ** 2)) - 3.0
    col_skew = np.clip(col_skew, -10.0, 10.0)
    col_kurt = np.clip(col_kurt, -10.0, 10.0)
    col_l2 = np.sqrt(s2)
    col_linf = maxabs

    # F3 dot/corr with residual (centered columns, centered residual)
    dot = np.zeros(len(j_order), dtype=np.float64)
    for start in range(0, m_rows, int(chunk_rows)):
        stop = min(start + int(chunk_rows), m_rows)
        Ach = np.asarray(A[start:stop, j_order], dtype=np.int64)
        Ac = _center_mod_q(Ach, int(q)).astype(np.float64)
        rc = r_center[start:stop].reshape(-1, 1)
        dot += (Ac * rc).sum(axis=0)
    r_norm = float(np.sqrt(np.sum(r_center ** 2)) + eps)
    corr = dot / ((col_l2 + eps) * r_norm)
    dot_scaled = dot / (float(q) * float(q) * float(m_rows) + eps)

    # Optional F4 std_delta (repo scorer-aligned)
    f4_mode_n = str(f4_mode).strip().lower()
    base_std = float(np.std(r_center))
    if f4_mode_n == "std_delta":
        sum_rm = np.zeros(len(j_order), dtype=np.float64)
        sumsq_rm = np.zeros(len(j_order), dtype=np.float64)
        sum_rp = np.zeros(len(j_order), dtype=np.float64)
        sumsq_rp = np.zeros(len(j_order), dtype=np.float64)
        cnt = 0
        for start in range(0, m_rows, int(chunk_rows)):
            stop = min(start + int(chunk_rows), m_rows)
            rch = r_center[start:stop].astype(np.int64, copy=False)
            Ach = np.asarray(A[start:stop, j_order], dtype=np.int64)
            Ach_c = _center_mod_q(Ach, int(q))
            rm = _center_mod_q(rch.reshape(-1, 1) - Ach_c, int(q)).astype(np.float64)
            rp = _center_mod_q(rch.reshape(-1, 1) + Ach_c, int(q)).astype(np.float64)
            sum_rm += rm.sum(axis=0)
            sumsq_rm += (rm ** 2).sum(axis=0)
            sum_rp += rp.sum(axis=0)
            sumsq_rp += (rp ** 2).sum(axis=0)
            cnt += int(rm.shape[0])
        cnt_f = float(max(1, cnt))
        mu_rm = sum_rm / cnt_f
        mu_rp = sum_rp / cnt_f
        var_rm = np.maximum(sumsq_rm / cnt_f - (mu_rm ** 2), 0.0)
        var_rp = np.maximum(sumsq_rp / cnt_f - (mu_rp ** 2), 0.0)
        std_rm = np.sqrt(var_rm)
        std_rp = np.sqrt(var_rp)
    elif f4_mode_n in ("none", ""):
        std_rm = std_rp = None
    else:
        raise ValueError(f"unsupported f4_mode={f4_mode!r} for inference helper")

    # Build X in the exact Ichill order
    X_rows = []
    for idx, j in enumerate(j_order.astype(int)):
        mu_win, var_win = local_mean_var(v_sm_arr, int(j), int(feat_window))
        row = [
            float(v_raw_arr[j]),
            float(np.log(v_raw_arr[j] + 1e-6)),
            float(v_sm_arr[j]),
            float(dv[j]),
            float(ddv[j]),
            float(mu_win),
            float(var_win),
            float(col_l2[idx] / (float(q) * np.sqrt(float(m_rows)) + eps)),
            float(col_linf[idx] / float(q)),
            float(col_std[idx] / float(q)),
            float(col_skew[idx]),
            float(col_kurt[idx]),
            float(dot_scaled[idx]),
            float(corr[idx]),
        ]
        if f4_mode_n == "std_delta":
            assert std_rm is not None and std_rp is not None
            row.extend(
                [
                    float(base_std / float(q)),
                    float(std_rm[idx] / float(q)),
                    float(std_rp[idx] / float(q)),
                    float((std_rm[idx] - base_std) / float(q)),
                    float((std_rp[idx] - base_std) / float(q)),
                ]
            )
        X_rows.append(row)

    X = np.asarray(X_rows, dtype=np.float32)
    return X, j_order


