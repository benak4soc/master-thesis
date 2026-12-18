# Robustness Fix Guide — EVSE Attack Detection Thesis

This guide closes the evaluation gaps in the repo. Every fix has a script in `fixes/`, the exact
command, the result it gives **on the data currently in the repo**, and what to write in the thesis.

> All scripts live in `14_robustness_fixes/fixes/`, read `09_processed_datasets/`, and write only to
> `14_robustness_fixes/fixes_out/`. They resolve paths from their own location.
>
> ```bash
> pip install -r requirements.txt
> python 14_robustness_fixes/fixes/01_leakage_audit.py
> ```

**Data version.** All numbers below were produced on the host data *after* the Attack-name-first label
fix (§8): host test = 330 benign / 478 attack windows (808), host PCA = 21 components. Earlier versions
of this guide quoted results from the pre-fix data (843 windows, PCA 26) and single seeds; several of
those numbers changed and are corrected here.

| # | Gap | Severity | Status | Script / change |
|---|-----|----------|--------|-----------------|
| 1 | Network timestamps leak the label | 🔴 critical | ✅ fixed; network A–E retrained without them | `02_network_drop_leaky.py`, patch in `prepare_network_sequences.py` |
| 2 | Network test has only 7 benign windows | 🔴 critical | ✅ fixed: rebuilt from full raw EVSE-A, 46 benign test flows | `nwtrafficpreprocessing.py` §8b, `prepare_network_sequences.py`, `07_network_benign_breakdown.py` |
| 3 | No classical baselines | 🔴 critical | ✅ | `03_classical_baselines.py` |
| 4 | Single-session benign → test = same recording | 🔴 critical | ✅ measured (state it as a limitation) | `04_generalisation_tests.py` |
| 5 | One seed only | 🟠 major | ✅ 10 seeds, all modalities | `05_multiseed_pipelines.py` |
| 6 | No per-family results | 🟠 major | ✅ | built into 03/04/05 |
| 7 | Stride-1 window overlap | 🟠 major | ✅ measured | part (c) of 04, `--non-overlap` in 05 |
| 8 | `tcp-flood` labelled Recon | 🟡 minor | ✅ fixed and data regenerated | `hosteventspreprocessing.py` |
| 9 | LDA on power does not reduce (4→4) | 🟡 wording | thesis text only | – |
| 10 | No on-device numbers | 🟠 major | ✅ Jetson Nano + RPi4 measured | `06_edge_benchmark*.py` |
| 11 | Reproducibility (paths, deps, raw data) | 🟡 minor | ✅ | `requirements.txt`, repo-relative paths |

---

## 1. Network: remove leaky columns

**Problem.** A decision stump on `dst2src_first_seen_ms` alone gets 100% test accuracy (22 single
features reach ≥ 99% balanced accuracy, `fixes_out/leakage_audit_network.csv`). Absolute timestamps
tell the model which capture file a flow came from, and each file is one label.

**Fix.** The 13 columns are in `METADATA` in `03_sequence_preparation/prepare_network_sequences.py`
(still used for sorting, never as model input):

```python
"bidirectional_first_seen_ms", "bidirectional_last_seen_ms",
"src2dst_first_seen_ms", "src2dst_last_seen_ms",
"dst2src_first_seen_ms", "dst2src_last_seen_ms",
"src_port", "dst_port", "vlan_id", "tunnel_id", "ip_version",
"application_is_guessed", "application_confidence",
```

The network sequences are now rebuilt from the full raw EVSE-A data (§2), so the columns never enter
`feature_columns`. `fixes/02_network_drop_leaky.py` still produces `fixes_out/network_noleak/` (the input
of the training and plotting scripts): on the rebuilt windows it drops nothing and only re-fits PCA/LDA on
train (58 features; PCA 14, LDA 2 components). On the old windows it dropped the 13 columns directly
(identical result, since StandardScaler works per column).

**Network A–E were retrained** (`python 04_model_training/train_network_pipelines_A_to_E.py`)
→ `07_results_and_models/models/network_EVSE_A_noleak/`. The old leaky models, and the first no-leak
models on the 7-benign split, are kept only for reference in `07_results_and_models/models/superseded/` and
are excluded from `all_pipeline_results.csv`. (`fixes_out/leakage_audit_network.csv` is the audit of the
old leaky windows and documents the finding.)

**Result.** No single feature reaches 0.99 balanced accuracy any more; the strongest are packet-size
features (`bidirectional_mean_ps`, `src2dst_max_ps`: 0.945; `fixes_out/leakage_audit_network_noleak.csv`).

**Thesis text.**
> "Absolute flow timestamps and port/tunnel identifiers were excluded from the model input because a
> leakage audit (single-feature decision stumps) showed that they identify the capture file and thus
> the label. After exclusion, the strongest single features are reply-direction packet counts, which
> reflect attack behaviour."

Include the audit tables (`fixes_out/leakage_audit_*.csv`) as an appendix.

---

## 2. Network: too few benign windows (fixed)

**Problem.** Test = 7 benign vs 924 attack windows, all 7 from `EVSE-A-idle-benign.csv`. A FPR of 0/7
has a 95% Wilson CI of **[0%, 35%]**. No claim about false alarms is possible.

**Why more raw data alone does not help.** The full EVSE-A capture (`10_raw_data/network_traffic_EVSE_A/`,
not in git, 228 MB) has only **82** flows in its two benign files (14 charging, 68 idle).

**Fix (three parts).**
1. **Background relabelling** (`02_preprocessing/nwtrafficpreprocessing.py`, section 8b). Every attack
   capture also contains the charger's own traffic: TLS to its cloud backend (162.159.140.98,
   172.66.0.96), DNS/DHCP to the gateway (192.168.137.1), and some mDNS/SSDP from other LAN hosts. A flow is
   kept as attack only if it involves an attacker (`192.168.137.85`; `192.168.137.48` for the UDP flood)
   or is self-addressed (src = dst, the LAND / "synonymous IP" attack). The other **144** flows were
   labelled attack only because of the file name; they are now benign (`Label_source =
   attack_capture_background`). Benign total: **226** flows. Set `RELABEL_BACKGROUND = False` to get the
   old labels back.
2. **Window 1** (flow-level) in `prepare_network_sequences.py`.
3. **Benign split 60/20/20, chronological inside each capture** (captures with < 5 benign flows go to one
   split as a whole, drawn 60/20/20). Attack flows keep the session-aware 70/15/15 split by capture file.

**Result** (`09_processed_datasets/processed_EVSE_A/sequences/sequence_config.json`):

| Split | Benign (benign capture + background) | Attack |
|---|---|---|
| train | 134 (48 + 86) | 5,085 |
| val | 46 (17 + 29) | 1,146 |
| test | **46 (17 + 29)** | 1,769 |

10 seeds (`fixes_out/multiseed_network_noleak_summary.csv`): F1 0.998–0.999, attack recall ≥ 0.998, but
**FPR 4.3% (A, E), 5.7% (B), 8.3–8.5% (C, D)**; Wilson 95% CI for 2/46 = [1.2%, 14.5%].
`fixes/07_network_benign_breakdown.py` → `fixes_out/network_benign_breakdown.csv`: every false positive is
a background flow from a flood capture (`*-syn-flood`, `charging-udp-flood`); 0/17 benign-capture flows
are flagged. That is plausible (normal TLS sessions degraded by the flood) but it also means the relabelled
flows are the harder benign class, so report both rows.

The old 7-benign outputs are in `fixes_out/superseded_7benign/` and `models/superseded/network_EVSE_A_noleak_7benign/`.

**Thesis text.**
> "EVSE-A provides only 82 benign flows. Background flows inside the attack captures that do not involve
> the attacker host (n = 144) were relabelled as benign, and benign flows were split chronologically
> 60/20/20 within each capture, giving 46 benign test flows. All pipelines detect ≥ 99.8% of attack flows,
> but flag 4–8% of benign flows (95% CI for 2/46: 1.2–14.5%), all of them charger traffic recorded during
> flooding attacks. Network false-positive rates therefore remain imprecise, and the modality is reported
> as supporting evidence."

---

## 3. Classical baselines

`python 14_robustness_fixes/fixes/03_classical_baselines.py` → `fixes_out/classical_baselines.csv`

Models: LDA used as the classifier, Logistic Regression, Random Forest, HistGradientBoosting.
Feature spaces: raw / PCA / LDA, all fitted on train only. Same test windows as A–E.

| Modality | Best classical | F1 | FPR [95% CI] | Best deep (10 seeds) | F1 | FPR |
|---|---|---|---|---|---|---|
| Host | LogReg (raw 220), also LDA-clf on LDA(3) | **1.000** | 0.000 [0, 0.012] | A, C, D | 1.0000 ± 0 | 0 |
| Power | **HGB (raw 4)** | **0.996** | **0.021** [0.014, 0.033] | B PCA-LSTM | 0.9900 ± 0.0008 | 0.026 ± 0.002 |
| Network (no leak, 46 benign) | LogReg (raw 58; also PCA 14) | 0.9989 | 0.043 [0.012, 0.145] | A, E | 0.9992 ± 0 | 0.043 |

**What this means.**
- On host, linear models are already perfect, so the deep models do not win on accuracy.
- On power, gradient boosting beats every deep pipeline on F1 and FPR.
- On network, LogReg matches the best deep pipelines; HGB gets the top F1 (0.9992) with FPR 0.065, and
  LDA used as the classifier has the highest FPR (0.13).

**How to frame it:**
> "Detection quality saturates for linear and non-linear models alike on the host modality; the
> contribution of LDA is therefore efficiency: 220 → 3 input features and a 1.4k-parameter LSTM with no
> loss in F1. On the low-dimensional power modality, tree ensembles outperform the temporal models,
> indicating that temporal modelling is not the limiting factor there."

Add the classical rows to every results table, next to A–E.

---

## 4. Generalisation tests (the most important new chapter)

`python 14_robustness_fixes/fixes/04_generalisation_tests.py`
→ `fixes_out/generalisation_tests.csv` (every run) and `fixes_out/generalisation_tests_summary.csv`
(mean ± std). LDA is re-fitted on each training set. The LDA-LSTM (h16) runs over **5 seeds**
(`--seeds`); LogReg and HGB are deterministic. A single seed was not enough: one-seed results moved by
up to ±0.3 in recall between runs, so always quote the 5-seed mean ± std.

### (a) Cross-condition: train on one operating state, test on the other

| Host | F1 | FPR | Recon | DoS | Crypto |
|---|---|---|---|---|---|
| LDA-LSTM idle→charging | 0.79 ± 0.01 | **1.00** | 0.96 | 0.95 | 1.00 |
| LogReg idle→charging | 0.54 | 0.00 | 0.57 | 1.00 | **0.01** |
| HGB idle→charging | 0.80 | **1.00** | 1.00 | 1.00 | 1.00 |
| LDA-LSTM charging→idle | 0.70 ± 0.08 | 0.00 | **0.03** | **0.22 ± 0.35** | 0.99 |
| HGB charging→idle | 0.62 | 0.02 | 0.17 | 0.41 | 0.64 |

| Power | F1 | FPR |
|---|---|---|
| all models idle→charging | 0.85 | **≈ 1.00** (charging current looks like an attack) |
| all models charging→idle | 0.41 | 0.00 (Recon 0%, Backdoor 2–4%) |

→ **The 100% does not carry over to an unseen operating state.** Trained on idle only, the host
LDA-LSTM flags *every* benign charging window as an attack; trained on charging only, it misses almost
all idle Recon and most idle DoS. The models learn "what this state looks like", not just the attack.
Main honest finding: *train on both states, or normalise per state*.

**Follow-up worth doing:** per-state normalisation (one scaler per `State`, or `State` as an input
feature) and rerun test (a).

### (b) Leave-one-family-out (closest to zero-day)

Recall on the never-seen family (LDA-LSTM: mean ± std over 5 seeds):

| Unseen family | Host LDA-LSTM | Host HGB | Power LDA-LSTM | Power HGB |
|---|---|---|---|---|
| Recon | **0.10 ± 0.15** | 0.81 | 0.89 ± 0.11 | 1.00 |
| DoS | 0.36 ± 0.15 | 0.92 | 1.00 | 1.00 |
| Cryptojacking | **1.00** | 0.87 | 1.00 | 1.00 |
| Backdoor | – | – | **0.14 ± 0.03** | 0.34 |

Benign FPR for LDA-LSTM and HGB stays ≤ 3% on host and ≤ 11% on power in every run (LogReg reaches 33% on power).

→ Unseen host Cryptojacking is always detected (LogReg: 0%), and most unseen power attacks are detected.
Unseen host Recon and DoS, and unseen power Backdoor, are mostly missed. On host, HGB generalises better
than LDA-LSTM to unseen Recon/DoS. Report this table as is.

### (c) Non-overlapping windows (stride = window)

| | Host F1 / FPR | Power F1 / FPR |
|---|---|---|
| LDA-LSTM | 0.994 ± 0.009 / 0.000 | **0.918 ± 0.012 / 0.196 ± 0.034** |
| HGB | 1.000 / 0.000 | 0.989 / 0.067 |

→ Host is essentially unaffected (overlap is not why host is ~100%). On power, the LSTM FPR rises from
~8% (overlapping, 10 seeds) to ~20% with 10× fewer, independent windows: stride-1 overlap inflates the
power results.

---

## 5. Multiple seeds

```bash
F=14_robustness_fixes/fixes
python $F/05_multiseed_pipelines.py --modality host            # 10 seeds by default
python $F/05_multiseed_pipelines.py --modality power           # ~1 h on 2 CPU cores
python $F/05_multiseed_pipelines.py --modality network_noleak
# split a slow modality over processes; the summary merges all parts:
python $F/05_multiseed_pipelines.py --modality power --pipelines A_LSTM B_PCA-LSTM C_LDA-LSTM --part _p1
python $F/05_multiseed_pipelines.py --modality power --pipelines D_LDA-BiLSTM E_CNN-BiLSTM-Attn --part _p2
```

Outputs `multiseed_<modality>_runs*.csv` and `multiseed_<modality>_summary.csv` (mean ± std, per-family
recall, FPR, train time, latency, and a paired comparison with Pipeline C on F1).
Architectures match the single-seed runs in `04_model_training/` (power E uses `cnn_channels=32`, 67,490 params).

**Why 10 seeds.** With *n* paired runs, the smallest two-sided Wilcoxon p-value is 2/2ⁿ. With 5 seeds
that is 0.0625, so p < 0.05 is impossible: the earlier "p = 0.0625, no significant difference" was the
test's floor, not evidence of equality. The summary now also reports the mean paired F1 difference vs C
with a 95% t-interval, which is informative at any *n*.

**Host (10 seeds):** every pipeline F1 = 1.0000 (B and E: 0.9999 ± 0.0003), FPR 0. Saturation is
stable. Train time per run: C 1.9 ± 0.4 s vs E 6.4 ± 0.4 s.

**Power (10 seeds):**

| Pipeline | Feat. | Params | F1 | FPR | ΔF1 vs C [95% CI] | Wilcoxon p |
|---|---|---|---|---|---|---|
| A LSTM | 4 | 18,050 | 0.9895 ± 0.0010 | 0.039 ± 0.007 | +0.0054 [+0.0038, +0.0070] | 0.002 |
| **B PCA-LSTM** | **1** | 17,282 | **0.9900 ± 0.0008** | **0.026 ± 0.002** | +0.0060 [+0.0044, +0.0075] | 0.002 |
| C LDA-LSTM | 4 | 18,050 | 0.9841 ± 0.0021 | 0.084 ± 0.014 | – | – |
| D LDA-BiLSTM | 4 | 36,098 | 0.9835 ± 0.0025 | 0.082 ± 0.016 | −0.0006 [−0.0026, +0.0013] | 0.70 |
| E CNN-BiLSTM-Attn | 4 | 67,490 | 0.9894 ± 0.0009 | 0.038 ± 0.009 | +0.0054 [+0.0038, +0.0070] | 0.002 |

→ On power, **LDA hurts**: C and D are significantly worse than A, B and E (≈ 0.5 F1 points, and about
three times the FPR). B (PCA, 1 feature) is best and cheapest. Write this plainly; it supports the
point that LDA's benefit is specific to the high-dimensional host modality (§9).

**Network, no leak, rebuilt split (10 seeds, 46 benign test flows):**

| Pipeline | Feat. | Params | F1 | FPR | ΔF1 vs C [95% CI] | Wilcoxon p |
|---|---|---|---|---|---|---|
| A LSTM | 58 | 31,874 | 0.9992 ± 0.0000 | **0.043 ± 0.000** | +0.0011 [+0.0010, +0.0012] | 0.002 |
| B PCA-LSTM | 14 | 20,610 | 0.9989 ± 0.0002 | 0.057 ± 0.011 | +0.0008 [+0.0006, +0.0010] | 0.002 |
| C LDA-LSTM | 2 | 17,538 | 0.9981 ± 0.0001 | 0.083 ± 0.009 | – | – |
| D LDA-BiLSTM | 2 | 35,074 | 0.9981 ± 0.0001 | 0.085 ± 0.007 | −0.0000 [−0.0001, +0.0000] | 1.00 |
| E CNN-BiLSTM-Attn | 58 | 94,658 | 0.9992 ± 0.0000 | **0.043 ± 0.000** | +0.0011 [+0.0010, +0.0012] | 0.002 |

→ As on power, the LDA pipelines are significantly worse, and the gap is in benign flows (FPR about twice
that of A and E). E only matches the plain LSTM. (On the old 7-benign split all pipelines showed FPR 0.)

Table format for the thesis:

| Pipeline | Feat. | Params | F1 (mean ± std) | FPR (mean ± std) | Train s |
|---|---|---|---|---|---|

---

## 6. Per-family results

Scripts 03, 04 and 05 output `recall_Recon`, `recall_DoS`, `recall_Cryptojacking`, `recall_Backdoor`,
and `tnr_Benign`. Add one table per modality. Binary F1 alone hides that, e.g., Backdoor is the weak
family on power and unseen Recon/DoS on host.

---

## 7. Window overlap

Covered by 4(c) and `--non-overlap` in script 05. In the methodology, state:
"Overlapping windows (stride 1) were used for training; robustness was verified with non-overlapping
windows (stride = w)."

---

## 8. Label bug: idle `tcp-flood` labelled as Recon (fixed)

The raw host file has `Scenario = Recon` for the idle tcp-flood run. `map_attack_group()` used Scenario
first, so this DoS run became Recon. **Fixed** in `02_preprocessing/hosteventspreprocessing.py` (Attack
name first, Scenario only as fallback). Host preprocessing, sequences, DR, Pipelines A–E, the tuned edge
model and all edge packages were regenerated: the session now appears as DoS in
`09_processed_datasets/processed_EVSE_B_Host/sequences/split_summary.txt` (train split).

**Tuning re-check.** Re-running the 72-config grid on the fixed data
(`TUNE_OUT_DIR=/tmp/x python 04_model_training/tune_lda_lstm.py`) now selects hidden 16 / **2 layers**
(3,554 params, val F1 0.9991) instead of hidden 16 / 1 layer (1,378 params, val F1 0.9943). Both reach
test F1 = ROC-AUC = 1.000. The deployed and benchmarked edge model is the 1-layer one; say so, or
redeploy the 2-layer winner and re-run the edge benchmarks
(`07_results_and_models/models/pipeline_C_lda_lstm_tuned/tuning_results_recheck_fixed_labels.json`).

---

## 9. LDA on power is not a reduction

4 raw features, 5 classes → LDA gives min(C−1, d) = 4 components: **4 → 4**. PCA keeps 1 component.
> "For the 4-dimensional power modality, LDA acts as a supervised linear re-projection rather than a
> reduction (4 → 4), and it lowered F1 relative to no reduction (10 seeds, §5); the
> dimensionality-reduction argument applies to the host (220 → 3) and network (58 → 2) modalities."

---

## 10. On-device measurement (Jetson Nano + Raspberry Pi 4)

Measured with the fixed-label edge package (808 held-out windows):

| Device | Backend | Latency p50 / p95 / p99 (ms) | Throughput b=1 / b=64 (win/s) | RAM | Acc |
|---|---|---|---|---|---|
| Jetson Nano 4GB, MAXN | PyTorch 1.10 | 1.83 / 1.90 / 1.95 | 549 / 5,011 | n/a | 1.000 |
| Raspberry Pi 4 4GB | NumPy | 3.55 / 3.60 / 3.71 | 281 / 5,271 | 43 MB peak RSS | 1.000 |
| Cloud x86 (reference) | ONNX Runtime | 0.028 / 0.044 / 0.069 | 32,062 / – | 108 MB | 1.000 |

Files: `fixes_out/edge_benchmark_*.json`. Power draw (W) and Jetson GPU utilisation were not recorded;
use `tegrastats` and a USB power meter if they are needed.

To repeat on a device:

```bash
pip install numpy onnxruntime psutil
sudo nvpmodel -m 0 && sudo jetson_clocks              # Jetson only
sudo tegrastats --interval 500 --logfile tegrastats.log
python 06_edge_benchmark.py --model-dir pipeline_C_lda_lstm \
   --raw-windows pipeline_C_lda_lstm/test_windows_raw.npz --device-name "Jetson Nano 4GB MAXN"
```

(`06_edge_benchmark_torch.py` and `06_edge_benchmark_rpi_numpy.py` are the Torch and NumPy variants used
on the Nano and the Pi.)

---

## 11. Reproducibility

- `requirements.txt` at the repo root (with the tested versions).
- All scripts build paths from their own location (`09_processed_datasets/`, `07_results_and_models/models/`),
  so they run from the repo root or anywhere. No cwd junctions are needed.
- Result files store repo-relative paths with forward slashes.
- `10_raw_data/README_DATA.md` lists the CICEVSE2024 files.
- The selection rule (Phase G) and tuning score are written out in `01_documentation/METHODOLOGY_ALGORITHM.md`.

---

## Suggested thesis structure for results

1. Main comparison A–E **+ classical baselines**, mean ± std over 10 seeds
2. Per-family recall table
3. Leakage audit (appendix)
4. **Robustness:** cross-condition, leave-one-family-out, non-overlapping windows
5. Edge benchmark on Jetson Nano and RPi4
6. Discussion: accuracy saturates in-distribution; LDA helps on host (efficiency) but hurts on power;
   generalisation across operating states and to unseen Recon/DoS/Backdoor is the open problem

## Run everything

```bash
pip install -r requirements.txt
# network data (needs the full EVSE-A CSVs in 10_raw_data/network_traffic_EVSE_A/)
python 02_preprocessing/nwtrafficpreprocessing.py
python 03_sequence_preparation/prepare_network_sequences.py
python 03_sequence_preparation/prepare_network_dr_sequences.py
F=14_robustness_fixes/fixes
python $F/01_leakage_audit.py
python $F/02_network_drop_leaky.py
python $F/01_leakage_audit.py --seq-dir 14_robustness_fixes/fixes_out/network_noleak
python $F/03_classical_baselines.py                 # --modalities network_noleak to redo one modality
python $F/04_generalisation_tests.py
for m in host power network_noleak; do python $F/05_multiseed_pipelines.py --modality $m; done
python 04_model_training/train_network_pipelines_A_to_E.py
python $F/07_network_benign_breakdown.py
python 05_evaluation_plotting/export_pipeline_results_csv.py
python 05_evaluation_plotting/generate_thesis_figures.py   # --only network to redo one modality
```
