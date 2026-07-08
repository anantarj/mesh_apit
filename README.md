# Mesh-APIT: Adaptive Triangular-Mesh Localization with Per-Candidate RSSI Filtering

## Title
Mesh-APIT: Adaptive Triangular-Mesh Localization with Per-Candidate RSSI Filtering
for Sparse Vehicular IoT Networks — reference implementation, evaluation pipeline,
and per-seed numerical results.

## Description
This repository contains the complete code and numerical results supporting the paper
"Mesh-APIT: Adaptive Triangular-Mesh Localization with Per-Candidate RSSI Filtering for
Sparse Vehicular IoT Networks" (Ranjan & Jha). Mesh-APIT is a range-free localization
method for sparse vehicular and low-power wide-area network (LPWAN) IoT deployments. It
replaces the dense interior scan of the classical Approximate Point-in-Triangulation Test
(APIT) with an adaptive triangular mesh and a per-candidate received-signal-strength-
indicator (RSSI) consistency gate. The repository allows full reproduction of every table
and figure in the paper.

## Dataset Information
Two categories of data are involved:

1. Generated (synthetic) data — produced by `mesh_apit_benchmark.py`. A Monte Carlo
   benchmark over an approximately 25 km^2 synthetic urban region: 12 fixed gateways,
   4 quasi-static heavy-vehicle (HCV) anchors, 30 moving service vehicles, 5 random
   seeds x 600 localization cycles. Mobility via SUMO, wireless propagation via ns-3
   (log-distance path loss with log-normal shadowing). No external download required;
   generated at runtime.

2. Third-party real-world data — the Aernouts et al. (2018) Sigfox/LoRaWAN dataset
   (Antwerp, 2019). This dataset is NOT redistributed in this repository. Download it
   separately from https://zenodo.org/record/1298479 and point `aernouts_eval.py`
   (variable `DATA_DIR`) at the local copy.

The `results/` directory contains machine-readable CSV outputs reproducing Tables 5-10
and the data underlying Figures 3-7 of the paper.

## Code Information
- `mesh_apit_benchmark.py` — synthetic Monte Carlo benchmark. Implements Mesh-APIT
  (coarse and full), Classical APIT, Adaptive-grid APIT, optimization-augmented APIT,
  weighted-centroid, and DV-Hop baselines. Produces Tables 5-9 and Figures 3-6.
- `aernouts_eval.py` — evaluation on the Aernouts LoRaWAN dataset. Produces Table 10
  and Figure 7. Gateway positions are estimated via RSSI-weighted centroid (documented
  in Section 6.5 of the paper).
- `stats_analysis.py` — statistical analysis: paired t-test, Wilcoxon signed-rank test,
  and confidence intervals reported in Table 6.

## Usage Instructions
1. Install dependencies (see Requirements).
2. Reproduce the synthetic results:

       python mesh_apit_benchmark.py

3. Reproduce the real-data results (after downloading the Aernouts dataset and setting
   `DATA_DIR` in the script):

       python aernouts_eval.py

4. Reproduce the significance tests:

       python stats_analysis.py

Outputs are written to `results/` as CSV files, one per table.

## Requirements
- Python 3.11
- numpy >= 1.24
- scipy >= 1.10
- pandas >= 2.0
- matplotlib >= 3.7

Install with:

    pip install -r requirements.txt

External tools used to generate mobility and channel traces (optional; only needed to
regenerate raw traces rather than use the provided outputs):
- SUMO (Simulation of Urban MObility)
- ns-3 network simulator

## Methodology
The synthetic pipeline: (1) SUMO generates vehicular mobility over an urban road layout;
(2) ns-3 applies a log-distance path-loss model with log-normal shadowing to produce RSSI
observations; (3) each localization method estimates positions of the moving service
vehicles from anchor/gateway observations; (4) errors (mean, 95th-percentile, CPU time)
are aggregated over 5 seeds x 600 cycles. The real-data pipeline applies the same
estimators to the Aernouts LoRaWAN measurements, with gateway positions estimated by
RSSI-weighted centroid. Statistical significance is assessed by paired t-test and Wilcoxon
signed-rank test across seeds.

## Citations
If you use this code or data, please cite:

Ranjan A, Jha VK. Mesh-APIT: Adaptive Triangular-Mesh Localization with Per-Candidate RSSI
Filtering for Sparse Vehicular IoT Networks. (Under review, PeerJ Computer Science.)

Third-party dataset:
Aernouts M, Berkvens R, Van Vlaenderen K, Weyn M. 2018. Sigfox and LoRaWAN datasets for
fingerprint localization in large urban and rural areas. Data 3(2):13.
DOI: 10.3390/data3020013.

## License & Contribution Guidelines
Released under the MIT License (see `LICENSE`). Contributions and issue reports are
welcome via the repository's issue tracker. The third-party Aernouts dataset is subject
to its own license as stated on its Zenodo record.
