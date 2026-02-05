Step-F tables (n=70 seeds) – provenance notes
============================================

Files:
  - stepF_table_h12_g4.tex
  - stepF_table_h13_g4.tex
  - stepF_table_h14_g4.tex
  - stepF_table_h15_g4.tex

These tables were updated to reflect the 70-seed evaluation over seeds 0..69 on the held-out test group g=4.

Numbers were computed from materialized run JSONs under:
  cool-plus-cruel-equals-dual/repr-LWE-benchmarking/LWE-benchmarking/runs/task2_hscan_n128_100/

Baseline (C+C GR):
  suite_cc_greedy_n128_h{h}_g4_bf55_hw4-6/seed{seed}/cc_run.json
  - success_rate is mean(result.success) over seeds 0..69.

CCC variants (Stage-1 topB + Stage-3 greedy completion backend):
  ccc_stepF/B256/<sweep_id>/<config_id>/seed{seed}/ccc_run.json
  - success_rate is mean(stage3.success_any) over seeds 0..69.
  - p(true cruel in topB) is mean( stage1.cruel_oracle_eval.true_cruel_rank_in_topB != null ).
  - recall@b_chill and hit@b_chill are means over seeds where the metric is defined (Stage 2 enabled and |T|>0).

Important note on h=14:
  The CCC h=14 entries are currently left blank (“--”) because the thesis-like Stage-1 exporter
  (bf/torch+CUDA) could not be run on this machine due to a CUDA driver/library mismatch.
  A CPU beam-exporter fallback exists but yields p(true cruel in topB)=0 on this setup and is not comparable.

