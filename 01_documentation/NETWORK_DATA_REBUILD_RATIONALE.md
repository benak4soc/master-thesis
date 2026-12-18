# Network modality (EVSE-A): what was changed and why

This note explains each step taken to repair the network evaluation, in the order it was done, with the
reason for it and what to write in the thesis. Numbers come from
`09_processed_datasets/processed_EVSE_A/sequences/sequence_config.json`,
`14_robustness_fixes/fixes_out/multiseed_network_noleak_summary.csv`,
`14_robustness_fixes/fixes_out/classical_baselines.csv` and
`14_robustness_fixes/fixes_out/network_benign_breakdown.csv`.

---

## Starting point: two problems

1. **Leaky features.** The first network models used absolute flow timestamps, ports, VLAN/tunnel IDs and
   nDPI metadata. Each CICEVSE2024 capture file holds one scenario, so a timestamp identifies the file and
   therefore the label: one threshold on `dst2src_first_seen_ms` gave 100% test accuracy. These 13 columns
   were removed (71 → 58 features).
2. **Too few benign test samples.** After undersampling and windows of 5 flows, the test set held only
   **7 benign windows** against 924 attack windows. A false-positive rate of 0/7 has a 95% Wilson interval
   of 0–35%, so nothing could be said about false alarms, which is the main practical cost of an IDS.

This note is about problem 2.

---

## Step 1: Use the full raw EVSE-A capture

**What.** The 28 NFStream CSV files of EVSE-A (15 charging, 13 idle; 547,854 flows) were placed in
`10_raw_data/network_traffic_EVSE_A/` and the whole network chain was re-run from preprocessing.

**Why.** The repository only held processed windows, so the split could not be changed without the raw
flows.

**Finding.** The full capture still has only **82 benign flows** (14 charging + 68 idle). More data
therefore does not solve the shortage by itself; the benign class is small in the dataset itself.

**Thesis text.**
> "The EVSE-A network data contains 547,854 flows, of which only 82 come from the two benign captures."

---

## Step 2: Relabel background flows inside attack captures as benign

**What.** In `02_preprocessing/nwtrafficpreprocessing.py` (section 8b), a flow inside an attack capture
is kept as *attack* only if

- its source or destination is an attacker host (`192.168.137.85` for scans and TCP/SYN/ICMP floods,
  `192.168.137.48` for the UDP flood), or
- it is self-addressed (source IP = destination IP), which is the LAND / "synonymous IP" attack.

Every other flow (144 in total) is relabelled *benign* and marked `Label_source = attack_capture_background`.

**Why.** CICEVSE2024 gives one label per file, taken from the file name. But each attack capture also
records the charger's normal traffic that runs at the same time:

| Background traffic in attack captures | Example |
|---|---|
| TLS from the charger to its cloud back-end | `192.168.137.34 → 162.159.140.98`, `→ 172.66.0.96` |
| DNS / DHCP to the gateway | `→ 192.168.137.1` |
| mDNS / SSDP broadcasts from other LAN devices | `→ 255.255.255.255` |

These flows never involve the attacker, and they are the same kind of traffic as the flows in the two
benign files (the benign captures contain only TLS to `162.159.140.98` / `172.66.0.96` and DNS to
`192.168.137.1`). Calling them "attack" was label noise inherited from file-level labelling. Correcting it:

- removes wrong labels from the attack class,
- increases the benign class from 82 to **226 flows**, and
- adds benign traffic recorded on the same days and under the same conditions as the attacks, so the
  model cannot separate the classes just by "which recording day is this".

**Limits to state.** The rule is based on IP addresses taken from the capture setup, not on a ground-truth
label from the dataset authors. A few background flows recorded during floods may themselves be disturbed
by the attack (see Step 5). The rule can be switched off (`RELABEL_BACKGROUND = False`) to reproduce the
file-level labels.

**Thesis text.**
> "CICEVSE2024 labels network flows per capture file. Each attack capture, however, also contains the
> charger's normal background traffic (TLS sessions to its cloud back-end, DNS and DHCP). Flows that
> neither originate from nor target the attacker host and are not self-addressed (n = 144) were therefore
> relabelled as benign, raising the benign class from 82 to 226 flows."

---

## Step 3: Use one flow per window (window length 1)

**What.** `WINDOW_SIZE = 1` in `03_sequence_preparation/prepare_network_sequences.py`.

**Why.** With windows of 5 consecutive flows, the 82 benign flows produced very few windows, and
overlapping windows are not independent samples. A single flow is the natural unit of an NFStream record,
and every flow becomes one independent test sample. The LSTM-based pipelines still run unchanged (a
sequence of length 1).

**Thesis text.**
> "Because benign network data is scarce, network flows were classified individually (window length 1),
> so that every flow is an independent sample."

---

## Step 4: Split benign flows 60/20/20 by time inside each capture

**What.**
- **Benign flows:** within each capture, sorted by time, the first 60% go to training, the next 20% to
  validation and the last 20% to test. Captures with fewer than 5 benign flows (most attack captures have a
  single background flow) are assigned to one split as a whole, drawn with the same 60/20/20 probabilities.
- **Attack flows:** unchanged; undersampled to 4,000 Recon + 4,000 DoS and split 70/15/15 by capture file,
  so test attack captures are never seen in training.
- Benign and attack flows of the same file are kept in separate sessions.

**Why.**
- *Chronological*, not random: neighbouring flows in time (for example, repeated TLS sessions to the same
  server) are very similar. A random split would put near-duplicates in train and test and inflate the
  scores.
- *Inside each capture*: both benign files (idle and charging) and the background flows appear in every
  split, so the test set covers both operating states.
- *20% test instead of 15%*: the benign class is the bottleneck for measuring false alarms, so it gets a
  larger test share; 60% still leaves 134 benign flows for training.

**Result.**

| Split | Benign (benign files + background) | Attack |
|---|---|---|
| Train | 134 (48 + 86) | 5,085 |
| Validation | 46 (17 + 29) | 1,146 |
| Test | **46 (17 + 29)** | 1,769 |

**Thesis text.**
> "Benign flows were split chronologically 60/20/20 within each capture, while attack flows were split
> 70/15/15 by capture file. The network test set contains 46 benign and 1,769 attack flows (previously 7
> benign windows)."

---

## Step 5: Retrain and re-evaluate everything that depends on the network data

**What.** In order: PCA/LDA re-fitted on the training flows only (58 → 14 PCA components, 58 → 2 LDA
components); leakage audit; Pipelines A–E (single seed); Pipelines A–E over 10 seeds; classical baselines;
a breakdown of false positives by benign source (`14_robustness_fixes/fixes/07_network_benign_breakdown.py`);
network figures and the results CSV. Host and power results were not touched.

**Why.** Every network number in the thesis came from the old 7-benign split and had to be replaced. Ten
seeds show whether differences between pipelines are systematic; the classical baselines show what a
simple model achieves on the same flows.

**Results (10 seeds).**

| Pipeline | Features | F1 | False-positive rate | ROC-AUC |
|---|---:|---|---|---|
| A LSTM | 58 | 0.9992 ± 0.0000 | 0.043 | 0.998 |
| B PCA-LSTM | 14 | 0.9989 ± 0.0002 | 0.057 | 0.999 |
| C LDA-LSTM | 2 | 0.9981 ± 0.0001 | 0.083 | 0.992 |
| D LDA-BiLSTM | 2 | 0.9981 ± 0.0001 | 0.085 | 0.992 |
| E CNN-BiLSTM+Attn | 58 | 0.9992 ± 0.0000 | 0.043 | 0.986 |
| LogReg (classical) | 58 | 0.9989 | 0.043 [0.012, 0.145] | – |

**What the results mean.**
- **Attacks are still detected** (recall ≥ 0.998; DoS 1.000, Recon 0.995–0.998).
- **False alarms are now measurable:** 2–4 of 46 benign flows are flagged (4–8%). The old "FPR 0" was an
  artefact of having only 7 benign windows.
- **The interval is still wide** (95% CI for 2/46: 1.2–14.5%), so network remains a supporting modality.
- **LDA costs benign accuracy on network:** C and D have about twice the false-positive rate of A and E
  (paired Wilcoxon p = 0.002). The best network pipeline is A; C is the smallest.
- **Heavier models do not help:** E only matches the plain LSTM A.
- **Where the false alarms come from:** all are background flows recorded during SYN or UDP floods
  (`*-syn-flood`, `charging-udp-flood`); none of the 17 test flows from the benign files is flagged. A
  likely explanation is that the flood disturbs the charger's normal TLS sessions so they look abnormal.
  Report both benign sources separately.
- **No shortcut feature remains:** no single feature reaches 0.99 balanced accuracy (best 0.945,
  packet-size statistics).

**Thesis text.**
> "On the rebuilt split, all pipelines detect at least 99.8% of attack flows, but flag 4–8% of benign flows
> (10 seeds; 95% CI for 2/46: 1.2–14.5%). All false positives are background flows recorded during flooding
> attacks; none of the flows from the benign captures is misclassified. LDA-based pipelines show roughly
> twice the false-positive rate of the uncompressed LSTM, so on the network modality the 58 → 2 reduction
> trades false alarms for model size."

---

## Step 6: Keep the old results, but mark them as superseded

**What.** The previous network models and tables were moved to
`07_results_and_models/models/superseded/network_EVSE_A_noleak_7benign/` and
`14_robustness_fixes/fixes_out/superseded_7benign/`; the leaky models stay in
`models/superseded/network_EVSE_A_leaky/`. The large raw and cleaned CSVs are excluded from git.

**Why.** The change from "FPR 0" to "FPR 4–8%" is itself a finding worth reporting (it shows why a small
benign test set is misleading), and keeping the old files makes it reproducible.

---

## How to reproduce

```bash
python 02_preprocessing/nwtrafficpreprocessing.py
python 03_sequence_preparation/prepare_network_sequences.py
python 03_sequence_preparation/prepare_network_dr_sequences.py
F=14_robustness_fixes/fixes
python $F/02_network_drop_leaky.py
python $F/01_leakage_audit.py --seq-dir 14_robustness_fixes/fixes_out/network_noleak
python 04_model_training/train_network_pipelines_A_to_E.py
python $F/05_multiseed_pipelines.py --modality network_noleak
python $F/03_classical_baselines.py --modalities network_noleak
python $F/07_network_benign_breakdown.py
python 05_evaluation_plotting/export_pipeline_results_csv.py
python 05_evaluation_plotting/generate_thesis_figures.py --only network
```
