# Master’s Thesis Experimental Reference Guide

**Title:** A Supervised Dimensionality-Reduction and Temporal Deep-Learning Framework for Attack Detection in EV Charging Infrastructure  

**Dataset:** CICEVSE2024 (Canadian Institute for Cybersecurity, University of New Brunswick)  
**Student focus:** EVSE attack detection using host HPC/kernel events, network traffic, and power consumption, with edge-oriented model selection  

This document explains **every major step** of the implemented work, maps results to **research gaps, objectives and questions**, and collects **tables + figures** for thesis writing.

Figures are stored in: `08_figures/thesis_figures/` (and `08_figures/figures/`)  
Key result JSON files are stored under: `models/`

---

## Table of contents

1. [Thesis aim in one paragraph](#1-thesis-aim-in-one-paragraph)
2. [End-to-end workflow (what was done)](#2-end-to-end-workflow-what-was-done)
3. [Datasets and preprocessing (step-by-step)](#3-datasets-and-preprocessing-step-by-step)
4. [Temporal windows, split strategy and scaling](#4-temporal-windows-split-strategy-and-scaling)
5. [Dimensionality reduction (PCA vs LDA)](#5-dimensionality-reduction-pca-vs-lda)
6. [Proposed pipelines A–E](#6-proposed-pipelines-ae)
7. [Hyperparameter tables](#7-hyperparameter-tables)
8. [Binary detection results (all modalities)](#8-binary-detection-results-all-modalities)
9. [Confusion matrices (binary)](#9-confusion-matrices-binary)
10. [Multi-class / attack-category results](#10-multi-class--attack-category-results)
11. [Training & validation loss and ROC plots](#11-training--validation-loss-and-roc-plots)
12. [Edge selection and Jetson packaging](#12-edge-selection-and-jetson-packaging)
13. [How research gaps are fulfilled](#13-how-research-gaps-are-fulfilled)
14. [How research objectives are met](#14-how-research-objectives-are-met)
15. [How research questions are answered](#15-how-research-questions-are-answered)
16. [Limitations and interpretation](#16-limitations-and-interpretation)
17. [Final conclusion](#17-final-conclusion)
18. [File map (where everything lives)](#18-file-map-where-everything-lives)

---

## 1. Thesis aim in one paragraph

EV charging stations (EVSE) produce high-dimensional cyber and cyber-physical telemetry. Attacks can unfold over time, so a single snapshot is often insufficient. This thesis therefore compares **five temporal deep-learning pipelines**, with and without **PCA/LDA**, across **three CICEVSE2024 modalities** (host HPC/kernel, network traffic, power). The goal is not only high detection scores, but a model that is **accurate enough and small/fast enough** for **edge deployment** (NVIDIA Jetson Nano).

---

## 2. End-to-end workflow (what was done)

```text
CICEVSE2024 raw CSVs
        │
        ▼
 Preprocessing (clean labels, features, Attack_Group)
        │
        ▼
 Session-aware / chronological split
        │
        ▼
 Train-only StandardScaler
        │
        ▼
 Sliding temporal windows
        │
        ├── Pipeline A: LSTM (no DR)
        ├── Pipeline B: PCA → LSTM
        ├── Pipeline C: multi-class LDA → LSTM
        ├── Pipeline D: multi-class LDA → BiLSTM
        └── Pipeline E: CNN-BiLSTM + Attention (no DR)
        │
        ▼
 Compare Acc / Prec / Rec / F1 / ROC-AUC / train time / params
        │
        ▼
 Select best efficiency trade-off (mainly host Pipeline C)
        │
        ▼
 Hyperparameter tuning → ONNX export → Jetson package
```

### Why this workflow matches the proposal

| Proposal stage | What it means | What was implemented |
|---|---|---|
| Preprocessing | Remove leakage/noise; define labels | Host / network / power cleaners |
| Dimensionality reduction | PCA & LDA on train only | Variance PCA + Attack_Group LDA |
| Temporal modelling | Sequences for LSTM-family models | Sliding windows |
| Controlled comparison | Same split/metrics for A–E | Shared trainer `lstm_common.py` |
| Edge focus | Deploy practical model | Tuned LDA-LSTM + ONNX package |

---

## 3. Datasets and preprocessing (step-by-step)

### 3.1 Three modalities used

| Modality | Source folder | Clean output | Main role in thesis |
|---|---|---|---|
| **Host HPC/kernel** | `host events/` | `processed_EVSE_B_Host/` | **Primary** high-dimensional DR study (~220 features) |
| **Network traffic** | `network traffic/EVSE A/` | `processed_EVSE_A/` | Network-level Recon/DoS view |
| **Power consumption** | `power consumption/` | `processed_EVSE_B_Power/` | Cyber-physical view; **includes Backdoor** |

### 3.2 Host preprocessing (`hosteventspreprocessing.py`)

**Problem in raw file:** mixed/invalid labels (`0`, `NaN`, repeated header rows), ~900 columns with many zero-variance counters.

**Steps:**
1. Drop `Unnamed:*` artifact columns and garbage rows  
2. Keep only `Label ∈ {benign, attack}`  
3. Derive `Attack_Group` from the `Attack` name (`Scenario` only as fallback; the raw file labels the idle tcp-flood run Scenario = Recon, which is DoS)  
4. Create:
   - `target` (binary: 0/1)
   - `target_multiclass` (Benign/Recon/DoS/Cryptojacking/Backdoor)
5. Convert HPC features to numeric; remove zero-variance features  
6. Save clean CSV + attack-family subset  

**Result:**
- Rows: **6,166**
- Features: **220**
- Labels: Benign 2,302 / Attack 3,864  
- Groups present: Benign, Recon, DoS, Cryptojacking (**Backdoor = 0** in host file)

### 3.3 Network preprocessing (`nwtrafficpreprocessing.py`)

**Problem:** NFStream CSVs had **no Label column**; labels taken from filenames.

**Steps:**
1. Read all EVSE-A charging/idle CSVs  
2. Derive Label/Attack from filename (`benign` vs attack names)  
3. **Relabel background flows in attack captures as benign.** Every attack capture also holds the
   charger's normal traffic (TLS to its cloud backend, DNS/DHCP to the gateway, mDNS/SSDP from other LAN
   hosts). A flow is kept as attack only if it involves an attacker host (`192.168.137.85`, or
   `192.168.137.48` for the UDP flood) or is a self-addressed LAND / "synonymous IP" packet
   (src = dst); the other **144** flows are benign background (`Label_source = attack_capture_background`).
   Before this step they were labelled "attack" only because of the file name.
4. Remove IDs/IPs/MACs (leakage / non-generalizable identifiers)  
5. Keep numeric flow features; binary target  

**Result:**
- Rows: **547,854**
- Features: **71** in the clean CSV; **58** go into the models. The 13 capture-specific columns
  (absolute `*_first_seen_ms` / `*_last_seen_ms` timestamps, ports, VLAN/tunnel IDs, IP version, nDPI meta)
  are excluded because a leakage audit showed they identify the capture file and thus the label
  (`14_robustness_fixes/FIX_GUIDE.md` §1).
- Extreme imbalance: Benign **226** (82 from the two benign captures + 144 background) / Attack **547,628**

For training A–E, attacks were **undersampled** (all benign kept; 4,000 Recon + 4,000 DoS) because full attack volume is unnecessary for a controlled comparison and would dominate training.

### 3.4 Power preprocessing (`powerpreprocessing.py`)

**Steps:**
1. Normalize Label / Attack / Attack-Group / State  
2. Map power `Attack-Group` + `Attack` into thesis families  
   - especially `host-attack` → **Backdoor** or **Cryptojacking** via Attack name  
3. Create binary + multi-class targets  
4. Keep 4 numeric sensors  

**Result:**
- Clean rows: **114,198**
- Features: `shunt_voltage`, `bus_voltage_V`, `current_mA`, `power_mW`
- Full 5-class family set including **Backdoor (21,090)**

### 3.5 Attack_Group definition (shared thesis taxonomy)

| Attack_Group | Typical examples | Present in |
|---|---|---|
| Benign | normal idle/charging | Host, Network, Power |
| Recon | portscan, vuln-scan, syn-stealth, fingerprinting | Host, Network, Power |
| DoS | syn/tcp/udp/icmp floods | Host, Network, Power |
| Cryptojacking | cryptojacking | Host, Power |
| Backdoor | backdoor | **Power only** |

This directly supports Gap 3 (attack scope beyond DDoS-only).

---

## 4. Temporal windows, split strategy and scaling

### 4.1 Why windows?

LSTM/BiLSTM/CNN-BiLSTM need sequences:

\[
(x_{t-w+1},\ldots,x_t) \rightarrow y_t
\]

where \(y_t\) is the label of the **last** timestep in the window (common IDS practice).

| Modality | Window size | Stride | Reason |
|---|---:|---:|---|
| Host | 10 | 1 | Enough temporal context; sessions are long enough |
| Network | 1 | 1 | Flow-level. Benign data is tiny (226 flows), so every flow is its own window; at window 5 the test set had only 7 benign windows |
| Power | 10 | 1 | Dense sampling; long sessions |

### 4.2 Leakage-aware split (important)

A random row split would leak near-duplicate samples from the same attack session into train and test.

**Used strategy:**
- Prefer **session-aware** split when enough sessions exist  
- For rare groups (≤3 sessions): **chronological** within-session 70/15/15 split  

**Network exception (benign):** benign flows are split **chronologically 60/20/20 inside every capture**
(captures with fewer than 5 benign flows go to one split as a whole, drawn 60/20/20). Attack flows keep the
session-aware 70/15/15 split by capture file. Network test set: **46 benign** (17 from the benign captures,
29 background) / 1,769 attack flows; train 134 / 5,085; val 46 / 1,146.

**Consequence to state in the thesis:** on host, Benign and Cryptojacking have only two sessions each
(idle, charging), so their train, validation and test windows come from the **same recordings**, separated
in time. Only Recon and DoS test sessions are unseen. This is a large part of why host scores saturate.

### 4.3 Train-only scaling / DR fitting

To avoid information leakage:
1. Fit `StandardScaler` on **train rows only**
2. Fit PCA / LDA on **train timesteps only**
3. Transform val/test with frozen train parameters  

This follows thesis methodology §11.

---

## 5. Dimensionality reduction (PCA vs LDA)

### 5.1 PCA (unsupervised)

- Goal: keep components explaining ~**95%** variance  
- Does **not** use class labels  

| Modality | Input features | PCA components |
|---|---:|---:|
| Host | 220 | **21** |
| Network (no leaky columns) | 58 | **14** |
| Power | 4 | **1** |

### 5.2 Multi-class LDA (supervised; plan B)

- Uses `Attack_Group` labels  
- Maximum components = \(C-1\)  
- Then LSTM still performs **binary** Benign vs Attack (primary IDS task)  
- Separate **multi-class LSTM** was also trained as a supplementary experiment for attack-category analysis  

| Modality | Classes in LDA fit | LDA components |
|---|---|---:|
| Host | Benign, Recon, DoS, Cryptojacking | **3** |
| Network (58 features) | Benign, Recon, DoS | **2** |
| Power | Benign, Recon, DoS, Cryptojacking, Backdoor | **4** |

### 5.3 Binary LDA (limitation discussion)

Classical binary LDA yields at most **1** component. It was exported for discussion, but multi-class LDA is the main supervised DR contribution.

---

## 6. Proposed pipelines A–E

| Pipeline | Dimensionality reduction | Model | Purpose |
|---|---|---|---|
| **A** | None | LSTM | Baseline temporal model |
| **B** | PCA | LSTM | Unsupervised compression + LSTM |
| **C** | Multi-class LDA | LSTM | Supervised compact features + LSTM |
| **D** | Multi-class LDA | BiLSTM | Does bidirectional context help? |
| **E** | None | CNN-BiLSTM + Attention | Most complex temporal architecture |

### Architecture intuition (short)

- **LSTM:** remembers temporal dependencies in one direction  
- **BiLSTM:** forward + backward context inside each window  
- **CNN-BiLSTM+Attention:** CNN finds local patterns; BiLSTM models sequence; attention weights informative timesteps  

All pipelines share the same split, metrics and early-stopping protocol where applicable (`lstm_common.py`).

---

## 7. Hyperparameter tables

### 7.1 Common training hyperparameters (Pipelines A–E default)

| Hyperparameter | Value | Meaning |
|---|---|---|
| Optimizer | Adam | Adaptive gradient method |
| Learning rate | \(1\times10^{-3}\) | Step size |
| Weight decay | \(1\times10^{-5}\) | Mild L2 regularization |
| Batch size | 64 | Sequences per update |
| Max epochs | 40 | Upper training limit |
| Early stopping patience | 8 | Stop if val F1 does not improve |
| Hidden size | 64 | LSTM units (per direction for BiLSTM) |
| LSTM layers | 1 | Depth |
| Dropout | 0.2 | Regularization |
| Loss | Weighted Cross-Entropy | Handles class imbalance |
| Selection metric | Validation F1 | Security-relevant balance of P/R |

### 7.2 Pipeline-specific settings

| Pipeline | Extra settings |
|---|---|
| A | Full features → LSTM |
| B | PCA 95% variance → LSTM |
| C | Multi-class LDA → LSTM |
| D | Same LDA features as C → BiLSTM |
| E | Conv channels 64 (host/network) / 32 (power), kernel 3 → BiLSTM → attention |

### 7.3 Tuned edge model (Host Pipeline C selected for Jetson)

After 72-config search on host LDA-LSTM:

| Hyperparameter | Default C | Tuned C (edge) |
|---|---:|---:|
| Hidden size | 64 | **16** |
| Layers | 1 | 1 |
| Dropout | 0.2 | 0.2 |
| Learning rate | 0.001 | 0.001 |
| Batch size | 64 | 64 |
| Parameters | 17,794 | **1,378** |
| ONNX size | — | **~7.0 KB** |
| PyTorch latency (PC CPU) | — | **~0.40 ms/window** |

The 72-config grid was first run before the label fix. Re-running it on the fixed data selects
hidden 16 / **2 layers** (3,554 params, val F1 0.9991 vs 0.9943 for the 1-layer model). Both reach test
F1 = ROC-AUC = 1.000; the deployed and benchmarked model is the 1-layer one
(`pipeline_C_lda_lstm_tuned/tuning_results_recheck_fixed_labels.json`).

---

## 8. Binary detection results (all modalities)

Primary task: **Benign (0) vs Attack (1)**.

### 8.1 Host HPC/kernel (main high-dimensional modality)

| Pipeline | Features | Params | Accuracy | Precision | Recall | F1 | ROC-AUC | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A LSTM | 220 | 73,346 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 18.33 |
| B PCA-LSTM | 21 | 22,402 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 16.52 |
| **C LDA-LSTM** | **3** | **17,794** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | **14.24** |
| D LDA-BiLSTM | 3 | 35,586 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 16.98 |
| E CNN-BiLSTM+Attn | 220 | 125,762 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 33.76 |

Single seed, host data after the Attack-name-first label fix (test: 330 benign / 478 attack windows).
Train times are wall-clock and vary between runs; for comparisons use the 10-seed times
(`14_robustness_fixes/fixes_out/multiseed_host_summary.csv`: A 6.2 ± 4.8 s, B 2.3 ± 0.8 s, C 1.9 ± 0.4 s,
D 2.7 ± 0.1 s, E 6.4 ± 0.4 s; F1 ≥ 0.9999 and FPR 0 for every pipeline).

**Interpretation:** scores are saturated; ranking is by **efficiency**. Host **C** is the best compact candidate. Classical LogReg / HGB also reach F1 = 1.0 on the same split (`fixes_out/classical_baselines.csv`), so deep models do not win on accuracy—only on the efficiency story when paired with LDA (220→3).

### 8.2 Network EVSE-A

| Pipeline | Features | Params | Accuracy | Precision | Recall | F1 | ROC-AUC | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A LSTM** | 58 | 31,874 | 0.9983 | 0.9989 | 0.9994 | **0.9992** | **0.9973** | 8.28 |
| B PCA-LSTM | 14 | 20,610 | 0.9972 | 0.9983 | 0.9989 | 0.9986 | 0.9925 | 5.99 |
| C LDA-LSTM | **2** | **17,538** | 0.9967 | 0.9983 | 0.9983 | 0.9983 | 0.9914 | 6.80 |
| D LDA-BiLSTM | 2 | 35,074 | 0.9967 | 0.9983 | 0.9983 | 0.9983 | 0.9915 | 11.66 |
| E CNN-BiLSTM+Attn | 58 | 94,658 | 0.9983 | 0.9989 | 0.9994 | 0.9992 | 0.9853 | 13.67 |

Trained **without** the leaky timestamp/port columns, on the flow-level split rebuilt from the full raw
EVSE-A data (`07_results_and_models/models/network_EVSE_A_noleak/`). Test: **46 benign / 1,769 attack**
flows (was 7 / 924). The 71-feature leaky models and the first no-leak models on the 7-benign split are
in `models/superseded/` and must not be cited.

**10 seeds** (`14_robustness_fixes/fixes_out/multiseed_network_noleak_summary.csv`):

| Pipeline | Feat. | Params | F1 | ROC-AUC | FPR (of 46 benign) | ΔF1 vs C [95% CI] | Wilcoxon p |
|---|---:|---:|---|---|---|---|---|
| A LSTM | 58 | 31,874 | 0.9992 ± 0.0000 | 0.998 ± 0.003 | **0.043 ± 0.000** | +0.0011 [+0.0010, +0.0012] | 0.002 |
| B PCA-LSTM | 14 | 20,610 | 0.9989 ± 0.0002 | 0.999 ± 0.003 | 0.057 ± 0.011 | +0.0008 [+0.0006, +0.0010] | 0.002 |
| C LDA-LSTM | 2 | 17,538 | 0.9981 ± 0.0001 | 0.992 ± 0.000 | 0.083 ± 0.009 | – | – |
| D LDA-BiLSTM | 2 | 35,074 | 0.9981 ± 0.0001 | 0.992 ± 0.000 | 0.085 ± 0.007 | −0.0000 [−0.0001, +0.0000] | 1.00 |
| E CNN-BiLSTM-Attn | 58 | 94,658 | 0.9992 ± 0.0000 | 0.986 ± 0.002 | **0.043 ± 0.000** | +0.0011 [+0.0010, +0.0012] | 0.002 |

**Interpretation:** with a usable benign test set the network modality is no longer saturated. Attack
recall stays ≥ 0.998 (DoS 1.000, Recon 0.995–0.998), but **2–4 of 46 benign flows are flagged** (FPR
4–8%; Wilson 95% CI for 2/46 is 1.2–14.5%). LDA (58 → 2) costs benign accuracy here: C and D have about
twice the FPR of A and E. Classical LogReg on the raw 58 features matches the best deep pipelines
(F1 0.9989, FPR 0.043). The false positives are charger background flows recorded during floods (§9.2).

### 8.3 Power EVSE-B (most realistic numeric separation)

| Pipeline | Features | Params | Accuracy | Precision | Recall | F1 | ROC-AUC | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A LSTM | 4 | 18,050 | 0.9835 | 0.9887 | 0.9907 | 0.9897 | 0.9981 | 95.71 |
| **B PCA-LSTM** | **1** | **17,282** | **0.9853** | **0.9915** | 0.9901 | **0.9908** | 0.9984 | 99.13 |
| C LDA-LSTM | 4 | 18,050 | 0.9724 | 0.9784 | 0.9873 | 0.9828 | 0.9918 | **73.58** |
| D LDA-BiLSTM | 4 | 36,098 | 0.9778 | 0.9837 | 0.9887 | 0.9862 | 0.9894 | 92.64 |
| E CNN-BiLSTM+Attn | 4 | 67,490 | 0.9837 | 0.9906 | 0.9890 | 0.9898 | **0.9987** | 109.14 |

**Interpretation:** with only 4 sensors, PCA (1-D) works very well; complex E gives tiny AUC gain at much higher cost. Classical **HGB on raw power (F1 0.996, FPR 0.021)** beats every deep pipeline—temporal deep learning is not the limiting factor on this modality.

**10-seed power (`fixes_out/multiseed_power_summary.csv`):**

| Pipeline | F1 | FPR | ΔF1 vs C [95% CI] | Wilcoxon p |
|---|---|---|---|---|
| A LSTM | 0.9895 ± 0.0010 | 0.039 ± 0.007 | +0.0054 [+0.0038, +0.0070] | 0.002 |
| **B PCA-LSTM** | **0.9900 ± 0.0008** | **0.026 ± 0.002** | +0.0060 [+0.0044, +0.0075] | 0.002 |
| C LDA-LSTM | 0.9841 ± 0.0021 | 0.084 ± 0.014 | – | – |
| D LDA-BiLSTM | 0.9835 ± 0.0025 | 0.082 ± 0.016 | −0.0006 [−0.0026, +0.0013] | 0.70 |
| E CNN-BiLSTM+Attn | 0.9894 ± 0.0009 | 0.038 ± 0.009 | +0.0054 [+0.0038, +0.0070] | 0.002 |

A, B and E are **significantly better** than C (and D) on power; LDA roughly triples the FPR here.
(The earlier 5-seed result "p = 0.0625" was the smallest p a 5-pair Wilcoxon test can give, not evidence
of equality.) Prefer B on power: best F1, lowest FPR, 1 feature.

### 8.4 Robustness summary (see `14_robustness_fixes/FIX_GUIDE.md`, `fixes_out/`)

| Test | Finding |
|---|---|
| Leakage audit (network) | Timestamps/ports identify capture file; after drop 71→58 and the rebuilt split, no single feature reaches 0.99 balanced accuracy (best: packet-size features, 0.945). |
| Network benign set | 226 benign flows (82 benign-capture + 144 background relabelled); test 46 benign. FPR 4–8% over 10 seeds; LDA pipelines C/D have the highest FPR. |
| Classical baselines | Host LogReg F1=1.0; power HGB F1=0.996 > deep. |
| Cross-condition idle→charging | Host LDA-LSTM F1 0.79 ± 0.01 with **FPR 1.00** (every benign charging window flagged). |
| Cross-condition charging→idle | Host LDA-LSTM F1 0.70 ± 0.08; idle Recon recall 0.03, DoS 0.22 ± 0.35. |
| Leave-one-family-out (5 seeds) | Host unseen Cryptojacking recall 1.00, DoS 0.36 ± 0.15, Recon 0.10 ± 0.15; power Backdoor 0.14 ± 0.03. |
| Non-overlapping windows | Host F1 0.994 ± 0.009, FPR 0; power LSTM FPR ~8% → ~20%. |
| 10 seeds (host) | All pipelines F1 ≥ 0.9999, FPR 0. |
| 10 seeds (power) | A/B/E significantly better than C (p = 0.002); B best. |
| Edge bench (Jetson Nano MAXN, Torch, fixed) | p50/p95/p99 = 1.83/1.90/1.95 ms; ~549 win/s; on-device acc 1.0 (808). |
| Edge bench (RPi4 4GB, NumPy, fixed) | p50/p95/p99 = 3.55/3.60/3.71 ms; ~281 win/s; weights ~9 KB; acc 1.0 (808). Dashboard :8080. |

---

## 9. Confusion matrices (binary)

Format: \(\begin{bmatrix} TN & FP \\ FN & TP \end{bmatrix}\)

### 9.1 Host (all pipelines identical on this split)

| | Predicted Benign | Predicted Attack |
|---|---:|---:|
| **Actual Benign** | 330 | 0 |
| **Actual Attack** | 0 | 478 |

Figure example: `08_figures/thesis_figures/cm_binary_host_C.png`

### 9.2 Network Pipelines A and C (no leaky columns, rebuilt split)

| Pipeline A | Predicted Benign | Predicted Attack |
|---|---:|---:|
| **Actual Benign** | 44 | 2 |
| **Actual Attack** | 1 | 1768 |

| Pipeline C | Predicted Benign | Predicted Attack |
|---|---:|---:|
| **Actual Benign** | 43 | 3 |
| **Actual Attack** | 3 | 1766 |

All false positives are background flows of the charger recorded **during SYN/UDP floods**
(`EVSE-A-{charging,idle}-syn-flood`, `charging-udp-flood`); none of the 17 benign-capture test flows is
flagged (`14_robustness_fixes/fixes_out/network_benign_breakdown.csv`). The missed attacks are
OS-fingerprinting flows.

Figures: `thesis_figures/cm_binary_network_A.png`, `thesis_figures/cm_binary_network_C.png`

### 9.3 Power Pipeline B (best F1 on power)

| | Predicted Benign | Predicted Attack |
|---|---:|---:|
| **Actual Benign** | 854 | 30 |
| **Actual Attack** | 35 | 3499 |

Figure: `thesis_figures/cm_binary_power_B.png`

Additional binary CMs were generated for key pipelines under `thesis_figures/cm_binary_*.png`.

---

## 10. Multi-class / attack-category results

Primary pipelines answer **binary IDS**.  
For thesis Gap 3 / plan B, a **supplementary multi-class LSTM** was trained on **LDA features** to predict Attack_Group.

### 10.1 Host multi-class (Benign / Recon / DoS / Cryptojacking)

| Metric | Value |
|---|---:|
| Accuracy | 1.000 |
| Precision (macro) | 1.000 |
| Recall (macro) | 1.000 |
| F1 (macro) | 1.000 |
| Macro-OVR ROC-AUC | 1.000 |

**Confusion matrix (rows = true, cols = predicted):**

|  | Benign | Recon | DoS | Cryptojacking |
|---|---:|---:|---:|---:|
| Benign | 330 | 0 | 0 | 0 |
| Recon | 0 | 122 | 0 | 0 |
| DoS | 0 | 0 | 103 | 0 |
| Cryptojacking | 0 | 0 | 0 | 253 |

Figures:
- `thesis_figures/cm_multiclass_host.png`
- `thesis_figures/roc_multiclass_host.png`
- `thesis_figures/loss_multiclass_host.png`

> Note: host has **no Backdoor** samples.

### 10.2 Network multi-class (Benign / Recon / DoS)

On the 58 non-leaky features:

| Metric | Value |
|---|---:|
| Accuracy | 0.996 |
| F1 macro | 0.972 |
| Macro-OVR ROC-AUC | 0.996 |

|  | Benign | Recon | DoS |
|---|---:|---:|---:|
| Benign | 42 | 4 | 0 |
| Recon | 3 | 618 | 0 |
| DoS | 0 | 0 | 1148 |

Benign recall 0.91 (42/46): with a realistic number of benign test flows, Benign is the weakest class.

Figures: `cm_multiclass_network.png`, `roc_multiclass_network.png`

### 10.3 Power multi-class (full 5 classes including Backdoor)

This is the **most informative multi-class result**.

| Metric | Value |
|---|---:|
| Accuracy | 0.802 |
| Precision (macro) | 0.821 |
| Recall (macro) | 0.802 |
| F1 (macro) | 0.791 |
| Macro-OVR ROC-AUC | **0.954** |

**Confusion matrix:**

|  | Benign | Recon | DoS | Cryptojacking | Backdoor |
|---|---:|---:|---:|---:|---:|
| Benign | 742 | 79 | 2 | 0 | 61 |
| Recon | 7 | 743 | 86 | 0 | 48 |
| DoS | 1 | 447 | 325 | 30 | 79 |
| Cryptojacking | 0 | 0 | 7 | 877 | 0 |
| Backdoor | 14 | 11 | 3 | 0 | 856 |

**Per-class OvR ROC-AUC (power):**

| Class | AUC |
|---|---:|
| Benign | 0.989 |
| Recon | 0.912 |
| DoS | 0.884 |
| Cryptojacking | 0.999 |
| Backdoor | 0.986 |

Figures:
- `thesis_figures/cm_multiclass_power.png`
- `thesis_figures/roc_multiclass_power.png`
- `thesis_figures/loss_multiclass_power.png`

**Reading the matrix:** DoS is most confused with Recon (447 DoS→Recon). Cryptojacking and Backdoor are comparatively well separated. This is a useful thesis discussion: binary detection can be near-perfect while fine-grained family classification remains harder on power sensors alone.

---

## 11. Training & validation loss and ROC plots

### 11.1 Where to find plots

All generated under `08_figures/thesis_figures/` (and per-pipeline plots under `08_figures/figures/`):

| Type | Pattern | Examples |
|---|---|---|
| Train/Val loss (binary) | `loss_{modality}_{pipeline}.png` | `loss_host_C.png`, `loss_power_B.png` |
| Binary ROC | `roc_binary_{modality}_{pipeline}.png` | `roc_binary_host_A.png` |
| Binary CM | `cm_binary_{modality}_{pipeline}.png` | `cm_binary_power_E.png` |
| Multi-class ROC | `roc_multiclass_{modality}.png` | `roc_multiclass_power.png` |
| Multi-class CM | `cm_multiclass_{modality}.png` | `cm_multiclass_host.png` |
| Multi-class loss | `loss_multiclass_{modality}.png` | `loss_multiclass_power.png` |

### 11.2 How to discuss loss curves in the thesis

- **Host/network binary losses** fall very quickly and validation F1 saturates early → strong class separation and/or optimistic split effects.  
- **Power binary losses** decrease more gradually over many epochs → more realistic learning dynamics.  
- Early stopping prevents overfitting when validation F1 plateaus.

### 11.3 How to discuss ROC plots

- Binary ROC-AUC near 1.0 means ranking of attack vs benign scores is excellent on the tested windows.  
- Multi-class OvR ROC (especially power) shows class-wise separability; DoS has the lowest AUC (0.884), matching the confusion with Recon.

---

## 12. Edge selection and Jetson packaging

### 12.1 Selection rule (thesis §16)

Do **not** choose by accuracy alone. Prefer:

Detection (F1/Recall/AUC) **+** low feature count **+** low parameters **+** low train/inference cost **+** Jetson compatibility

### 12.2 Selected model

**Host tuned Pipeline C (LDA-LSTM)**  
Reason: on the main high-dimensional modality, it preserved saturated detection while using only **3 LDA features** and, after tuning, only **1,378 parameters**.

### 12.3 Deployment package

Folder: `11_jetson_nano_demo/pipeline_C_lda_lstm/` (identical copies in `06_edge_deployment/jetson_deploy/` and `13_rpi4_algorithm_dashboard/host_lda_lstm/`)

Contains:
- `lda_lstm.onnx`
- `scaler.joblib`, `lda.joblib`, `preprocess_numpy.npz` (fused scaler+LDA, no scikit-learn needed)
- `feature_columns.txt`
- `model_meta.json`
- `best_lstm.pt`

Run locally/on Jetson:
```bash
python jetson_infer.py --demo
```

Optional TensorRT:
```bash
trtexec --onnx=lda_lstm.onnx --saveEngine=lda_lstm.trt --fp16
```

### 12.4 Jetson on-device metrics (MAXN + `jetson_clocks`, Torch backend)

`fixes_out/edge_benchmark_Jetson_Nano_4GB_MAXN_fixed.json` — ORT not used (Illegal instruction on this Nano); path is raw→scaler→LDA→`best_lstm.pt`.
`fixes_out/edge_benchmark_RPi4_4GB.json` — NumPy runtime.

| Metric | Jetson Nano 4GB MAXN (Torch) | Raspberry Pi 4 4GB (NumPy) | Cloud x86 ORT ref |
|---|---|---|---|
| Latency p50 / p95 / p99 (ms) | **1.83 / 1.90 / 1.95** | **3.55 / 3.60 / 3.71** | 0.028 / 0.044 / 0.069 |
| Throughput batch-1 / batch-64 (win/s) | **549 / 5,011** | **281 / 5,271** | 32,062 / – |
| Model size | ONNX 7.0 KB / PT 8.6 KB (h16, 1,378 params) | weights 9.3 KB | ONNX 7.0 KB |
| On-device test accuracy | **1.000** (808 windows) | **1.000** (808 windows) | 1.0 |
| Cold start | ~6 ms | ~22 ms | ~8 ms |
| Peak RSS | not recorded | 43 MB | 108 MB |
| Power (W) / GPU util / TensorRT | not recorded | not recorded | — |

This closes Objective 5 / RQ4 with measured latency on both devices; power draw remains optional.

---

## 13. How research gaps are fulfilled

### Gap 1 — No systematic PCA/LDA comparison before temporal DL

**Fulfilled by:** Pipelines A (none), B (PCA), C (LDA) under identical splits/metrics on three modalities.  

**Evidence:** Host 220→21 (PCA) and 220→3 (LDA) with no binary F1 loss on the evaluated split; on power, PCA-1 gives the best F1 and LDA (4→4) is significantly worse (10 seeds). This answers whether supervised LDA or unsupervised PCA is more useful: **LDA is best for aggressive compression on high-dimensional host data; on low-dimensional power, PCA is better and LDA hurts.**

### Gap 2 — No controlled comparison of LSTM / PCA-LSTM / LDA-LSTM / LDA-BiLSTM / CNN-BiLSTM+Attention

**Fulfilled by:** Full A–E comparison on host, network and power with shared trainer and metrics.  

**Evidence:** Tables in §8. BiLSTM/Attention rarely improve binary F1 enough to justify complexity when LDA/PCA already separate classes well.

### Gap 3 — Limited attack scope (DDoS-only)

**Fulfilled by:** Attack_Group covering Recon, DoS, Cryptojacking and Backdoor; multi-class evaluation on power includes all four attack families. Network/host cover Recon+DoS(+Cryptojacking on host).  

**Evidence:** §3.5 and §10.3.

### Gap 4 — No edge deployment prototype

**Fulfilled by:** Multi-criteria selection, hyperparameter compression, ONNX export, preprocessing artifact packaging, inference script and Jetson README.  

**Evidence:** §12, including measured latency on Jetson Nano and Raspberry Pi 4. Power draw was not measured.

---

## 14. How research objectives are met

| Objective | Status | How |
|---|---|---|
| **O1** Preprocess CICEVSE2024 for temporal DL | **Met** | Host/network/power cleaners + windows + leakage-aware splits |
| **O2** Investigate PCA and LDA | **Met** | Train-only PCA/LDA; component counts and pipeline impact reported |
| **O3** Develop/compare A–E | **Met** | All five pipelines on all three modalities |
| **O4** Evaluate with Acc/P/R/F1/AUC/time and select by performance+cost | **Met** | Full tables; selection prefers compact LDA-LSTM |
| **O5** Optimize/deploy on Jetson Nano | **Met (measured)** | Tuned model + package; Jetson MAXN e2e **1.83 ms** p50, RPi4 3.55 ms, acc 1.0 |

---

## 15. How research questions are answered

### RQ1 — How do PCA and LDA affect performance and cost?

**Answer:**  
On host, both preserve binary detection while cutting features sharply; LDA compresses most (220 → 3) and trains fastest. On network (58 → 14 PCA / 2 LDA), attack recall is unchanged but benign accuracy drops with LDA: FPR 8.3% for C vs 4.3% for A and 5.7% for B (10 seeds, 46 benign test flows; F1 0.9981 vs 0.9992, p = 0.002). On power (already 4-D), PCA to 1-D gave the best binary F1, while LDA (4-D supervised projection) was **significantly** weaker (F1 0.984 vs 0.990, FPR 8% vs 3%, 10 seeds, p = 0.002). **DR reduces cost without hurting detection when the input is high-dimensional and class structure is strong; on low-dimensional data LDA can hurt.**

### RQ2 — How do LSTM, BiLSTM and CNN-BiLSTM+Attention compare?

**Answer:**  
LSTM with good features is already strong. BiLSTM and CNN-BiLSTM+Attention increase parameters/time; binary gains are none on host, and on network E only matches the plain LSTM A (both F1 0.9992, FPR 4.3%) at three times the parameters, while D equals C. On power, E matches A and B but does not beat them (10 seeds). **Complexity is not automatically better for this dataset.**

### RQ3 — Which pipeline has the best performance–efficiency trade-off?

**Answer:**  
- **Host (main DR story):** Pipeline **C LDA-LSTM**, then tuned to 1,378 params.  
- **Network:** **A LSTM** (lowest FPR, 4.3%) if false alarms matter most; **C** (2 features, smallest model) costs about 4 points of FPR.  
- **Power:** **B PCA-LSTM** (best F1 and FPR, 1 feature); C is significantly worse here.  

Overall thesis recommendation for edge IDS prototype: **tuned Host LDA-LSTM (C)**.

### RQ4 — Can the selected model be optimized/deployed on Jetson Nano?

**Answer:**  
Yes: model was reduced, exported (~7 KB ONNX / ~9 KB PT), packaged with train-time scaler/LDA, and measured on Jetson Nano MAXN at **1.83 ms median** end-to-end (Torch; 549 win/s; test acc 1.0) and on a Raspberry Pi 4 at 3.55 ms (NumPy; 281 win/s). Power draw remains an optional extra.

---

## 16. Limitations and interpretation

1. **In-distribution accuracy saturates.** On host, logistic regression also reaches F1 = 1.0; on power, HistGradientBoosting (F1 0.996, FPR 2.1%) beats every deep pipeline (best deep F1 0.990 ± 0.001, FPR 2.6%). Deep models do not win on accuracy alone.  
2. **Cross-condition generalisation fails.** Train idle → test charging: host LDA-LSTM flags every benign window (FPR 1.00, F1 0.79); train charging → test idle: F1 0.70, idle Recon recall 0.03. The 100% in-distribution score does **not** carry to an unseen operating state.  
2b. **Host Benign/Cryptojacking test windows share recordings with training** (chronological within-session split; only two sessions each).  
3. **Network benign data is small and partly relabelled.** EVSE-A has only 82 flows in its benign captures. Adding the 144 background flows inside the attack captures (no attacker IP) and splitting benign flows 60/20/20 inside each capture gives **46 benign test flows** (was 7). Network FPR is now measurable: 4–8% over 10 seeds (Wilson 95% CI for 2/46: 1.2–14.5%), still a wide interval. All false positives are charger flows recorded during floods; none of the 17 benign-capture test flows is flagged. Absolute timestamps/ports were leaky (removed: 71→58 features).  
4. **Leave-one-family-out is uneven** (5 seeds). Host LDA-LSTM catches unseen Cryptojacking at 100% recall but only 36 ± 15% of DoS and 10 ± 15% of Recon (HGB: 92% and 81%); power Backdoor recall 14 ± 3%.  
5. **Window overlap inflated power FPR.** Non-overlapping windows: host F1 0.994, FPR 0; power LSTM FPR rises ~8% → ~20%.  
6. **LDA on power is not a reduction** (4→4) and lowers F1 there; the efficiency claim applies to host (220→3). On network (58→2) LDA reduces cost but roughly doubles the FPR.  
7. **Edge latency is measured** (Jetson Nano Torch 1.83 ms p50; RPi4 NumPy 3.55 ms p50); watts were not measured (cloud x86 ORT reference: 0.028 ms/window).  
8. Results are for CICEVSE2024 testbed conditions; not automatic proof of zero-day production detection.

---

## 17. Final conclusion

This work built a complete experimental framework for EVSE attack detection on CICEVSE2024 using **host, network and power** modalities, plus classical baselines and robustness tests. The study shows that:

1. **Detection quality saturates in-distribution** for linear and non-linear models alike on host; classical HGB outperforms deep models on power.  
2. **LDA’s contribution is efficiency on high-dimensional data**, not accuracy: 220 → 3 host features and a compact LSTM with no loss in in-distribution F1 (stable across 10 seeds). On 4-feature power data LDA lowers F1.  
3. **Heavier architectures are not justified** on accuracy; BiLSTM / CNN-BiLSTM+Attention add cost without reliable gains.  
4. **Generalising across operating states and to unseen families is the open problem** (idle→charging FPR 1.00; unseen host Recon/DoS mostly missed). Train on both states, or normalise per state.  
5. **An edge-ready prototype** (host LDA-LSTM → Torch/ONNX/NumPy) runs at **~1.83 ms/window** on Jetson Nano (MAXN) and **~3.55 ms/window** on a Raspberry Pi 4.

Therefore the thesis claim that holds up under review is: a **supervised DR + temporal framework** yields an efficient edge candidate, while **cross-state generalisation**—not raw accuracy—is the scientifically interesting remaining gap.

---

## 18. File map (where everything lives)

### Preprocessing
- `hosteventspreprocessing.py`
- `nwtrafficpreprocessing.py`
- `powerpreprocessing.py`

### Sequence / DR preparation
- Host: `prepare_host_sequences.py`, `prepare_dr_sequences.py`
- Network: `prepare_network_sequences.py`, `prepare_network_dr_sequences.py`
- Power: `prepare_power_sequences.py`, `prepare_power_dr_sequences.py`

### Training
- Shared: `lstm_common.py`
- Host A–E scripts / models under `07_results_and_models/models/pipeline_*`
- Network: `train_network_pipelines_A_to_E.py` → `07_results_and_models/models/network_EVSE_A_noleak/` (old leaky models and the first 7-benign no-leak models: `models/superseded/`)
- Power: `train_power_pipelines_A_to_E.py` → `07_results_and_models/models/power_EVSE_B/`

### Edge
- `tune_lda_lstm.py`
- `export_onnx.py`
- `jetson_infer.py`, `rebuild_edge_package.py`
- `11_jetson_nano_demo/pipeline_C_lda_lstm/`

### Figures / this guide
- `05_evaluation_plotting/generate_thesis_figures.py`
- `08_figures/` (PNG + multiclass JSON)
- `01_documentation/MASTER_THESIS_EXPERIMENTAL_REFERENCE.md` *(this file)*
- `14_robustness_fixes/FIX_GUIDE.md` + `fixes/` → `fixes_out/` (leakage, classical, generalisation, multi-seed, edge bench)

### Quick result JSON / CSV pointers
- `07_results_and_models/` comparison JSONs and `all_pipeline_results.csv`
- `14_robustness_fixes/fixes_out/classical_baselines.csv`
- `14_robustness_fixes/fixes_out/generalisation_tests.csv` and `generalisation_tests_summary.csv` (5 seeds)
- `14_robustness_fixes/fixes_out/leakage_audit_*.csv`
- `14_robustness_fixes/fixes_out/multiseed_{host,power,network_noleak}_summary.csv` (10 seeds)
- `14_robustness_fixes/fixes_out/network_benign_breakdown.csv` (network FPR by benign source)
- `14_robustness_fixes/fixes_out/edge_benchmark_*.json` (Jetson Nano, RPi4, cloud reference)

---

*All numbers refer to the host data after the tcp-flood label fix and to network models without the leaky columns, re-run from the full raw EVSE-A data with window 1, background relabelling and the 60/20/20 benign split (46 benign test flows). Still open: power-draw measurements.*
