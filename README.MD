## Cool–Chill–Cruel (CCC): code + thesis materials

This repo contains:

- **Thesis (sources + compiled PDF)**: `thesis-2026/master-thesis-en-utf8/`
  - Main file: `mykola-revised-1.1-thesis-en.tex`
  - Compiled PDF: `mykola-revised-1.1-thesis-en.pdf`
  - Figures/tables inputs: `materials/`
- **CCC experimental pipeline (modified baseline tree)**: `cool-plus-cruel-equals-dual/repr-LWE-benchmarking/LWE-benchmarking/`
  - CCC scripts live next to baseline code under `src/ccc/` and `run_step*` / `run_ccc_*` scripts.
- **C+C baseline reproduction wrapper**: `cool-and-cruel-ref-ext/repr-LWE-benchmarking/` (fetches upstream + applies patch)

### Upstream provenance

This work builds on upstream research code releases:

- `facebookresearch/LWE-benchmarking`: `https://github.com/facebookresearch/LWE-benchmarking`
- `fvirdia/cool-plus-cruel-equals-dual`: `https://gitlab.com/fvirdia/cool-plus-cruel-equals-dual`

### Reproducibility note

Large generated artifacts (caches, per-seed runs, `.npy/.npz` dumps, etc.) are intentionally excluded via `.gitignore` and must be regenerated locally.
