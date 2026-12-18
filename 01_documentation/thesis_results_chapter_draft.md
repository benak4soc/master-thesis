# Results Chapter Draft (Short)
# Master's Thesis:
# A Supervised Dimensionality-Reduction and Temporal Deep-Learning
# Framework for Attack Detection in EV Charging Infrastructure
#
# Status: draft text for Chapter "Results and Discussion"
# Based on CICEVSE2024 EVSE-B host HPC/kernel experiments (Pipelines A–E), the power and
# network modalities, the robustness checks in 14_robustness_fixes/, and on-device measurements.
# All numbers refer to the host data after the Attack-name-first label fix.

---

## X Results and Discussion

### X.1 Experimental Setup

The primary experimental modality was the CICEVSE2024 EVSE-B host HPC/kernel event stream. After cleaning invalid and corrupted rows, the processed host dataset contained 6,166 labelled observations with 220 informative numerical features. Binary labels distinguished Benign and Attack traffic. For supervised dimensionality reduction, Attack_Group labels were derived as Benign, Recon, DoS and Cryptojacking from the specific attack name (the raw file labels one idle tcp-flood run with Scenario = Recon; it was mapped to DoS). Backdoor is not present in the host HPC file; it appears in the power-consumption modality.

Temporal windows of length 10 (stride 1) were constructed. A hybrid split was used to reduce leakage: session-aware assignment for Recon and DoS sessions, and chronological within-session splitting for Benign and Cryptojacking, which have only two sessions each (one idle, one charging). **Benign and Cryptojacking test windows therefore come from the same recordings as their training windows**, separated in time; Recon and DoS test sessions are unseen. The StandardScaler, PCA and LDA transformers were fitted on training data only and then applied to validation and test partitions. The host test set contains 808 windows (330 benign, 478 attack).

Five pipelines were evaluated under a common protocol:

| Pipeline | Dimensionality reduction | Temporal model |
|---|---|---|
| A | None | LSTM |
| B | PCA (95% variance → 21 components) | LSTM |
| C | Multi-class LDA (→ 3 components) | LSTM |
| D | Multi-class LDA (→ 3 components) | BiLSTM |
| E | None | CNN–BiLSTM + Attention |

Evaluation metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC, false-positive rate (with a 95% Wilson interval), training time and parameter count. Every pipeline was trained with 10 random seeds; tables report mean ± standard deviation. Classical baselines (Logistic Regression, Random Forest, HistGradientBoosting, LDA as a classifier) were trained on the same windows.

### X.2 Comparative Detection Performance (Pipelines A–E)

**Table X.1.** Host test performance and efficiency of Pipelines A–E (10 seeds).

| Pipeline | Features | Parameters | F1 | FPR | ROC-AUC | Train time (s) |
|---|---:|---:|---:|---:|---:|---:|
| A LSTM | 220 | 73,346 | 1.0000 ± 0.0000 | 0.000 | 1.000 | 6.2 ± 4.8 |
| B PCA-LSTM | 21 | 22,402 | 0.9999 ± 0.0003 | 0.000 | 1.000 | 2.3 ± 0.8 |
| C LDA-LSTM | 3 | 17,794 | 1.0000 ± 0.0000 | 0.000 | 1.000 | 1.9 ± 0.4 |
| D LDA-BiLSTM | 3 | 35,586 | 1.0000 ± 0.0000 | 0.000 | 1.000 | 2.7 ± 0.1 |
| E CNN-BiLSTM+Attn | 220 | 125,762 | 0.9999 ± 0.0003 | 0.000 | 1.000 | 6.4 ± 0.4 |
| LogReg (raw window, classical) | 220 × 10 | 2,201 | 1.000 | 0.000 [0, 0.012] | 1.000 | – |

All five pipelines, and a plain logistic regression, achieve saturated metrics on the held-out host windows. Discrimination performance alone therefore does not differentiate the architectures on this split, and the deep models do not outperform a linear classifier. The comparative value of the study shifts to computational efficiency and to robustness (X.6).

Two observations are relevant:

1. **Dimensionality reduction preserves detection quality on host.** PCA reduced the feature space from 220 to 21 components (≈95% explained variance), and multi-class LDA to three components, without degrading F1 or ROC-AUC.
2. **Architectural complexity did not yield additional detection benefit on host.** BiLSTM (D) and CNN + attention (E) increased parameter count and training time without improving test metrics relative to the LDA-LSTM.

**Table X.2.** Power modality (4 sensor features, 4,418 test windows, 10 seeds).

| Pipeline | Features | Parameters | F1 | FPR | F1 difference vs C [95% CI] |
|---|---:|---:|---:|---:|---:|
| A LSTM | 4 | 18,050 | 0.9895 ± 0.0010 | 0.039 ± 0.007 | +0.0054 [+0.0038, +0.0070] |
| **B PCA-LSTM** | **1** | 17,282 | **0.9900 ± 0.0008** | **0.026 ± 0.002** | +0.0060 [+0.0044, +0.0075] |
| C LDA-LSTM | 4 | 18,050 | 0.9841 ± 0.0021 | 0.084 ± 0.014 | – |
| D LDA-BiLSTM | 4 | 36,098 | 0.9835 ± 0.0025 | 0.082 ± 0.016 | −0.0006 [−0.0026, +0.0013] |
| E CNN-BiLSTM+Attn | 4 | 67,490 | 0.9894 ± 0.0009 | 0.038 ± 0.009 | +0.0054 [+0.0038, +0.0070] |
| HGB (raw, classical) | 4 | – | **0.996** | **0.021** [0.014, 0.033] | – |

On power, the LDA pipelines (C, D) are significantly worse than A, B and E (paired Wilcoxon p = 0.002 over 10 seeds), with roughly three times the false-positive rate. With only four input features LDA cannot reduce dimensionality (4 → 4) and its supervised re-projection removes useful variation. A gradient-boosted tree ensemble outperforms every temporal model.

The network modality (EVSE-A) was evaluated after removing absolute flow timestamps and port/tunnel identifiers, which a leakage audit showed to identify the capture file and hence the label. EVSE-A contains only 82 flows in its two benign captures. Each attack capture, however, also records the charger's normal background traffic (TLS to its cloud backend, DNS and DHCP to the gateway); the 144 flows that do not involve the attacker host were relabelled as benign, since the file-level label had marked them as attacks. Flows were used individually (window length 1), and benign flows were split chronologically 60/20/20 inside each capture, giving 46 benign and 1,769 attack test flows.

**Table X.2b.** Network modality (58 flow features, 46 benign / 1,769 attack test flows, 10 seeds).

| Pipeline | Features | Parameters | F1 | FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| A LSTM | 58 | 31,874 | 0.9992 ± 0.0000 | **0.043** ± 0.000 | 0.998 ± 0.003 |
| B PCA-LSTM | 14 | 20,610 | 0.9989 ± 0.0002 | 0.057 ± 0.011 | 0.999 ± 0.003 |
| C LDA-LSTM | 2 | 17,538 | 0.9981 ± 0.0001 | 0.083 ± 0.009 | 0.992 ± 0.000 |
| D LDA-BiLSTM | 2 | 35,074 | 0.9981 ± 0.0001 | 0.085 ± 0.007 | 0.992 ± 0.000 |
| E CNN-BiLSTM+Attn | 58 | 94,658 | 0.9992 ± 0.0000 | **0.043** ± 0.000 | 0.986 ± 0.002 |
| LogReg (raw, classical) | 58 | – | 0.9989 | 0.043 [0.012, 0.145] | – |

Attack recall stays at or above 0.998 for every pipeline, but two to four of the 46 benign flows are flagged. The false positives are all charger flows recorded during SYN and UDP floods; none of the 17 test flows from the benign captures is flagged. LDA (58 → 2) roughly doubles the false-positive rate compared with A and E (paired Wilcoxon p = 0.002), so on network the compact LDA representation trades a few points of FPR for size. With 46 benign flows the FPR interval is still wide (Wilson 95% CI 1.2–14.5% for 2/46), so network remains a supporting modality.

### X.3 Effect of PCA versus LDA

PCA retained more components on host (21) because it optimises variance rather than class separability. Multi-class LDA, trained on Attack_Group labels (Benign / Recon / DoS / Cryptojacking), produced at most \(C-1 = 3\) components; the first LDA axis accounts for about 98.8% of the between-class scatter, indicating strong linear class structure in the host feature space.

For the primary binary IDS task, LDA features were consumed by an LSTM predicting Benign versus Attack. This separates (i) supervised projection using fine-grained family labels from (ii) the operational binary decision. A classical binary LDA baseline (\(C-1 = 1\)) was prepared for the limitation discussion.

The benefit of LDA is modality-specific: on the 220-dimensional host data it gives a 73× smaller input at no loss in F1; on the 58-dimensional network data it keeps attack recall but about doubles the false-positive rate; on the 4-dimensional power data it lowers F1 (X.2).

### X.4 Model Selection for Edge Deployment

Because host detection metrics were saturated, Pipelines A–E were compared with a lexicographic rule: equal F1 (within one standard deviation), then fewest input features, then fewest parameters. **Pipeline C (LDA-LSTM)** was selected. Its hyperparameters were then tuned on validation data (72 configurations; score = 100·F1_val − 0.5·params/10⁵ − 0.5·latency_ms/10 − 0.1·train_s/60).

**Table X.3.** Tuned Pipeline C deployed to the edge devices.

| Item | Value |
|---|---|
| Hidden size | 16 |
| LSTM layers | 1 |
| Dropout | 0.2 |
| Learning rate | \(10^{-3}\) |
| Batch size | 64 |
| Parameters | 1,378 |
| Test F1 / ROC-AUC | 1.000 / 1.000 (808 windows) |
| ONNX model size | ≈ 7.0 KB |

Re-running the tuning grid on the corrected labels selects a two-layer variant (3,554 parameters, validation F1 0.9991 vs 0.9943); both reach test F1 = 1.000. The one-layer model is the one packaged and measured on the devices.

The model was exported to ONNX and packaged with the training-time StandardScaler and LDA transforms (also as fused NumPy arrays), so edge inference applies the same preprocessing chain as training.

**Table X.4.** End-to-end edge measurements (raw 220 counters → scaler → LDA → LSTM; 808 held-out windows; batch 1).

| Device | Runtime | Latency p50 / p99 (ms) | Throughput (windows/s) | Peak RAM | On-device accuracy |
|---|---|---:|---:|---:|---:|
| NVIDIA Jetson Nano 4GB (MAXN) | PyTorch 1.10 | 1.83 / 1.95 | 549 | not recorded | 1.000 |
| Raspberry Pi 4 4GB | NumPy | 3.55 / 3.71 | 281 | 43 MB | 1.000 |

At batch size 64, both devices exceed 5,000 windows/s. Power consumption and Jetson GPU utilisation were not recorded.

### X.5 Supporting Modalities and Multi-class Analysis

The power modality is important for multi-class completeness: unlike the host HPC file, it contains Backdoor samples alongside Recon, DoS and Cryptojacking. A supplementary multi-class LSTM on power LDA features reaches 0.80 accuracy and 0.79 macro-F1; DoS is mostly confused with Recon (447 of 882 DoS windows predicted as Recon), whereas Cryptojacking and Backdoor are well separated. Binary detection can therefore be near-perfect while fine-grained family classification on power sensors alone remains hard. On host, the multi-class LSTM is perfect on the test split.

### X.6 Robustness and Generalisation

The saturated in-distribution scores were tested in four ways (`14_robustness_fixes/`):

1. **Operating-state shift.** Trained on idle only and tested on charging, the host LDA-LSTM flags every benign charging window as an attack (FPR 1.00; F1 0.79 ± 0.01). Trained on charging and tested on idle, it misses nearly all idle Recon (recall 0.03) and most idle DoS (0.22 ± 0.35). Power behaves the same way (idle→charging FPR ≈ 1.00; charging→idle F1 0.41). The models learn what an operating state looks like, not only the attack.
2. **Unseen attack families (leave-one-family-out).** Unseen host Cryptojacking is always detected (recall 1.00), but unseen host Recon (0.10 ± 0.15) and DoS (0.36 ± 0.15) are mostly missed; HistGradientBoosting generalises better there (0.81 and 0.92). On power, unseen Backdoor is mostly missed (0.14 ± 0.03).
3. **Non-overlapping windows.** With stride = window length, host results hold (F1 0.994 ± 0.009, FPR 0), but the power LDA-LSTM false-positive rate rises from about 8% to 20%, showing that stride-1 overlap inflates the power results.
4. **Seeds.** Ten seeds per pipeline confirm that host saturation is stable and that the power differences in Table X.2 are systematic.

These results, together with the within-recording split for Benign and Cryptojacking, mean that the perfect host scores demonstrate feasibility and an efficiency ranking under a controlled protocol, not robust zero-day detection in production EVSE networks.

### X.7 Summary of Findings

1. On host, Pipelines A–E and a logistic regression all reach F1 ≈ 1.000 (10 seeds); deep models do not win on accuracy.
2. Multi-class LDA reduces host input from 220 to 3 features with no loss, enabling a 1,378-parameter LSTM that runs end-to-end in 1.8 ms on a Jetson Nano and 3.6 ms on a Raspberry Pi 4.
3. On the 4-feature power modality, LDA significantly lowers F1 and triples false positives; PCA-LSTM and gradient boosting are better. On network, LDA about doubles the false-positive rate (8% vs 4%).
4. BiLSTM and CNN–BiLSTM–Attention add complexity without measurable gain on host or network.
5. Detection does not transfer across operating states (idle ↔ charging) or to unseen Recon, DoS and Backdoor families; this, and the small network benign set (46 test flows), are the main open problems.

---

*Numbers from `07_results_and_models/all_pipeline_results.csv`, `14_robustness_fixes/fixes_out/multiseed_*_summary.csv`, `classical_baselines.csv`, `generalisation_tests_summary.csv` and `edge_benchmark_*.json`. Adjust chapter numbering to the final thesis outline.*
