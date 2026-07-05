# Mesh-APIT: Adaptive Triangular-Mesh Localization with Per-Candidate RSSI Filtering

Reference implementation, evaluation pipeline, and per-seed results for the paper
"Mesh-APIT: Adaptive Triangular-Mesh Localization with Per-Candidate RSSI Filtering
for Sparse Vehicular IoT Networks" (Main and Corresponding Author: Ananta Ranjan; Supervisor: V. K. Jha).

## Contents
- `mesh_apit_benchmark.py`  — synthetic benchmark (SUMO/ns-3 pipeline, 5×600 cycles)
- `aernouts_eval.py`        — evaluation on the Aernouts et al. LoRaWAN dataset (Antwerp 2019)
- `stats_analysis.py`       — paired t-test, Wilcoxon, confidence intervals, effective-sample-size correction
- `results/`               — per-seed numerical outputs (CSV) reproducing Tables 5–10 and Figs 3–7

## Results files (machine-readable, CSV)
- `results/table5_synthetic_comparison.csv`  — synthetic benchmark: mean/P95/CPU, absolute and normalized (Table 5, Fig 3)
- `results/table6_significance.csv`          — 95% confidence intervals per method (Table 6)
- `results/table6_paired_tests.csv`          — paired t-test and Wilcoxon results (Table 6)
- `results/table7_ablation.csv`              — ablation configurations (Table 7, Fig 4)
- `results/table8_channel_sensitivity.csv`   — σ × n channel sweep (Table 8)
- `results/table9_anchor_sensitivity.csv`    — HCV anchor-count sweep (Table 9)
- `results/table10_aernouts_realdata.csv`    — real-data evaluation (Table 10, Fig 7)

## Requirements
Python 3.11. Install dependencies:

    pip install -r requirements.txt

(numpy, scipy, pandas, matplotlib — pin the versions you actually used)

## Reproducing the results

    python mesh_apit_benchmark.py     # synthetic Tables 5,6; Figs 3,4
    python aernouts_eval.py           # real-data Table 10; Fig 7  (see note below)
    python stats_analysis.py          # significance tests in Table 6

## Third-party data
The Aernouts et al. LoRaWAN dataset is NOT redistributed here. Download separately from
https://zenodo.org/record/1298479 and set the path in `aernouts_eval.py`
(variable `DATA_DIR`).

## Citation
If you use this code, please cite the paper (Ranjan & Jha) and this archived repository
via its Zenodo DOI.

## License
MIT
