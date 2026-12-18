# 14 — Robustness fixes

Scripts and regenerated results for the thesis evaluation gaps (leakage audit, classical baselines,
generalisation, multi-seed, edge benches). This folder is the only copy; the scripts resolve their
paths from their own location, so run them from the repo root (or anywhere):

```bash
F=14_robustness_fixes/fixes
python $F/01_leakage_audit.py
python $F/02_network_drop_leaky.py
python $F/03_classical_baselines.py
python $F/04_generalisation_tests.py                 # LDA-LSTM over 5 seeds
python $F/05_multiseed_pipelines.py --modality host  # 10 seeds by default
```

See `FIX_GUIDE.md` for the status of each gap, the current numbers and thesis wording.
All outputs are written to `fixes_out/`. Dependencies: `requirements.txt` at the repo root.
