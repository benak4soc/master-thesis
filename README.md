# Master Thesis — EVSE Attack Detection (CICEVSE2024)

**Title:** A Supervised Dimensionality-Reduction and Temporal Deep-Learning Framework for Attack Detection in EV Charging Infrastructure

**Repository flow (run / read in numbered order):**

| Step | Folder | Contents |
|------|--------|----------|
| 01 | `01_documentation/` | Thesis reference, methodology algorithm, architecture, results draft |
| 02 | `02_preprocessing/` | Host / network / power cleaning scripts |
| 03 | `03_sequence_preparation/` | Windowing + PCA/LDA preparation |
| 04 | `04_model_training/` | Pipelines A–E trainers + shared LSTM module + tuning |
| 05 | `05_evaluation_plotting/` | Confusion matrix, ROC, loss, publication plots, CSV export |
| 06 | `06_edge_deployment/` | ONNX export, Jetson inference package |
| 07 | `07_results_and_models/` | Trained checkpoints, JSON metrics, `all_pipeline_results.csv` |
| 08 | `08_figures/` | All generated figures |
| 09 | `09_processed_datasets/` | Cleaned/processed datasets & sequences |
| 10 | `10_raw_data/` | Host + power raw data; network samples + download notes |
| 11 | `11_jetson_nano_demo/` | Jetson Nano setup TODO + Pipeline C inference and desktop GUI |
| 12 | `12_evse_live_dashboard/` | Browser dashboard: Benign / DoS / RomCom / Cryptojacking replay on Pipeline C |
| 13 | `13_rpi4_algorithm_dashboard/` | Raspberry Pi 4 discussion: NumPy LDA-LSTM runtime, on-device results, and the demo dashboard |
| 14 | `14_robustness_fixes/` | Leakage/classical/generalisation/multi-seed/edge benches + `FIX_GUIDE.md` / `fixes_out/` |

## Pipelines
- **A** LSTM (no DR)
- **B** PCA-LSTM
- **C** LDA-LSTM
- **D** LDA-BiLSTM
- **E** CNN-BiLSTM + Attention

Modalities: Host HPC/Kernel, Network EVSE-A, Power EVSE-B.

## Quick start
All scripts resolve paths from their own location, so they can be run from the repo root (or anywhere).

1. `pip install -r requirements.txt`
2. Place full CICEVSE2024 raw files as described in `10_raw_data/README_DATA.md`.
3. Run preprocessing scripts in `02_preprocessing/`.
4. Run sequence scripts in `03_sequence_preparation/`.
5. Train with scripts in `04_model_training/`.
6. Plot/export with `05_evaluation_plotting/` (writes to `07_results_and_models/` and `08_figures/`).
7. Deploy with `06_edge_deployment/`.
8. Demonstrate on Jetson with `11_jetson_nano_demo/` (`python jetson_demo_gui.py`).
9. Open the scenario dashboard with `12_evse_live_dashboard/` (`python evse_dashboard.py`). Only the Benign/Attack score is model output; families and telemetry are simulated (see its README).
10. Read the Raspberry Pi 4 runtime discussion in `13_rpi4_algorithm_dashboard/` and run `python rpi4_dashboard.py`.

## Note on large files
Files larger than ~95MB (especially full cleaned network CSV and large network attack CSVs) are omitted due to GitHub limits. Regenerate them with the preprocessing scripts after downloading the official dataset.

## Key result files
- `07_results_and_models/all_pipeline_results.csv`: single-seed A–E test results (host, network without leaky columns, power)
- `14_robustness_fixes/fixes_out/multiseed_*_summary.csv`: the same pipelines over 10 seeds (mean ± std)
- `14_robustness_fixes/fixes_out/generalisation_tests_summary.csv`: cross-state, leave-one-family-out, non-overlapping windows

## Network results
The network models in `07_results_and_models/models/network_EVSE_A_noleak/` are trained on flows
**without** absolute timestamps and port/tunnel IDs, which leaked the label, and on a split rebuilt from
the full raw EVSE-A data: window 1 (one flow per window), the 144 background flows inside attack captures
that do not involve the attacker relabelled as benign (226 benign flows in total), and benign flows split
60/20/20 inside each capture. The test set now has **46 benign** flows (was 7). Over 10 seeds the
pipelines detect ≥ 99.8% of attacks but flag 4–8% of benign flows (LDA pipelines C/D the most), so
network is still a supporting modality. Earlier models (leaky, and the first 7-benign retrain) are in
`07_results_and_models/models/superseded/` for reference only. The raw EVSE-A CSVs go in
`10_raw_data/network_traffic_EVSE_A/` (git-ignored, 228 MB). Each step and its justification for the
thesis report: `01_documentation/NETWORK_DATA_REBUILD_RATIONALE.md`.

## Robustness fixes (required for thesis claims)
See `14_robustness_fixes/FIX_GUIDE.md`. Scripts in `14_robustness_fixes/fixes/` write only to `14_robustness_fixes/fixes_out/`.

```bash
F=14_robustness_fixes/fixes
python $F/01_leakage_audit.py
python $F/02_network_drop_leaky.py
python $F/03_classical_baselines.py
python $F/04_generalisation_tests.py                       # 5 seeds for LDA-LSTM
python $F/05_multiseed_pipelines.py --modality host         # 10 seeds by default
python $F/05_multiseed_pipelines.py --modality power        # slow on CPU; can be split with --pipelines/--part
python $F/05_multiseed_pipelines.py --modality network_noleak
# On Jetson Nano / RPi4:
python $F/06_edge_benchmark.py --model-dir 11_jetson_nano_demo/pipeline_C_lda_lstm \
  --raw-windows 11_jetson_nano_demo/pipeline_C_lda_lstm/test_windows_raw.npz --device-name "Jetson Nano 4GB"
```

**Thesis framing supported by the current results:** in-distribution accuracy saturates (on host, logistic regression
matches every deep pipeline; on power, gradient boosting beats them). LDA's value is efficiency on high-dimensional data
(220 → 3 host features, a 1,378-parameter LSTM at 1.8 ms on Jetson Nano and 3.6 ms on Raspberry Pi 4), but it
significantly lowers F1 on the 4-feature power data and about doubles the false-positive rate on network. Generalisation across operating states (idle ↔ charging) and to
unseen Recon/DoS/Backdoor families is the open problem.
