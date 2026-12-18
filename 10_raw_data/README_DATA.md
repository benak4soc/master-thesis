# Raw CICEVSE2024 data

Large raw network CSVs are not stored here (GitHub 100MB limit).

Download the official dataset:
https://www.unb.ca/cic/datasets/evse-dataset-2024.html

Expected folders:
- `host_events/`
- `network_traffic_EVSE_A/` (charging/idle)
- `power_consumption/`

Then run scripts starting from `02_preprocessing/`.

`network_traffic_EVSE_A/` must hold the 28 NFStream CSVs (`charging/` 15 files, `idle/` 13 files,
228 MB in total). The folder is git-ignored; `network_traffic_EVSE_A_samples/` keeps only the two
benign files (82 flows). The preprocessing also relabels the 144 background flows inside the attack
captures as benign (see `02_preprocessing/nwtrafficpreprocessing.py`, section 8b).
