## CCC (Cool–Chill–Cruel) implementation / training checklist

This is the working checklist derived from:
- `materials-for-implementations/CCC_Cool–Chill–Cruel_Training_Data_Generation_+_Next_Steps_shareable.pdf`
- `materials-for-implementations/progressing-mykola-thesis-en.pdf` (Ch. 3–4, Alg. 1–2, F1–F4)

### A) Lock the “on-distribution” pipeline (must not drift)
- **Parameters**: `(N, Q, m, HW, secret_type, sigma)` (and any rounding / centering conventions).
- **Preprocessing**: stacking/BKZ/flatter schedule + thresholds.
- **Partition rule**: `VarCut({σ_j}, Tc, Th)` producing `(Icruel, Ichill, Icool)`.
- **Dual bank (if used)**: fixed `Wfeat` definition and size `Tfeat`.

### B) Implement VarCut + partitions (CCC Stage 0)
- Compute per-column stddev `σ_j = sd(A_red[:,j])`.
- Define thresholds `(Tc > Th)` (see thesis around Ch.3):  
  `Icruel = {j: σ_j ≥ Tc}`, `Icool = {j: σ_j ≤ Th}`, `Ichill = {j: Th < σ_j < Tc}`.
- Persist `(σ, Icruel, Ichill, Icool, permutation)` to disk per instance for reproducibility.

### C) Dataset generation for Chill model Θ (Alg. 2)
**Set 1 (must-have)**: Stage-1 success residual
- For each instance:
  - run `preproc(A,b)` → `(A_red, b_red)`
  - partition via VarCut
  - simulate Stage-1 success: set `ŝ_cruel := s_cruel`
  - compute centered residual `r := ⟨b_red − A_cruel ŝ_cruel⟩_Q`
  - for each `j ∈ Ichill`: compute `x_j = Feat(A_red, r, σ, Wfeat; j)` and label `y_j`
  - **split train/val/test by instance**, not by column

**Set 2**: profile-stratified instances
- Stratify by profile stats: `|Ichill|`, boundary cases near thresholds, “slope width”.

**Set 3**: residual-contaminated (near-miss Stage 1)
- Flip 1–2 bits in cruel support (or small beam), recompute `r`, keep true labels.

### D) Feature map Feat (F1–F4)
- **F1 variance-profile**: `σ_j/Q`, `log`, local slope/curvature, local window mean/var.
- **F2 column shape**: norms, sd, skew, kurtosis (on centered column values).
- **F3 residual coupling**: raw + normalized correlation `⟨a_j, r⟩`.
- **F4 dual flip summaries (optional)**: one-bit residual probes `r ± a_j` scored by a small dual bank.

### E) Train Θ and validate metrics
- Baseline: **logistic regression** + (optional) temperature scaling calibration.
- Report: log-loss, calibration error, **top-k recall of ones in chill**, and “beam success proxy”.

### F) Integrate into CCC solver (online)
- Cruel enumeration → residual `r`.
- Chill: compute `p_j = Θ(x_j)` for `j ∈ Ichill`, seed pattern + small beam search.
- Cool: solve remaining with rounding / cheap completion.
- Verify: dual/stat score (same acceptance criterion as baseline).

### Current repo status (what’s already there)
- `repr-LWE-benchmarking/reproduce.py`: caching + safe controls, dataset gen + attack wrapper, append-only logs.
- `LWE-benchmarking/src/cruel_cool/*`: now logs candidate vs ground truth metrics (bitwise) and diffs.
- Helper scripts:
  - `LWE-benchmarking/run_generate_dataset.sh` (generate+cache, skip attack)
  - `LWE-benchmarking/run_attack_sweep.sh` (attack sweep)

