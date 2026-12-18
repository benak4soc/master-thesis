# Superseded results (do not cite as main results)

`network_EVSE_A_leaky/` holds the original network Pipelines A–E. They were trained on
windows that still contained absolute flow timestamps (`*_first_seen_ms`, `*_last_seen_ms`)
and port/tunnel identifiers. A leakage audit showed that a single threshold on
`dst2src_first_seen_ms` alone reaches 100% test accuracy, because each capture file has
one label (see `14_robustness_fixes/FIX_GUIDE.md` §1).

`network_EVSE_A_noleak_7benign/` holds the first retrain without those 13 columns. It
still used the old window-5 split, whose test set had only **7 benign windows**
(FPR 95% CI 0–35%), so its "F1 = 1.000, FPR = 0" is not an estimate of false alarms
(FIX_GUIDE §2). The matching 10-seed and leakage-audit tables are in
`14_robustness_fixes/fixes_out/superseded_7benign/`.

The current models, trained on the rebuilt flow-level split from the full raw EVSE-A data
(46 benign test flows), are in `../network_EVSE_A_noleak/`. These old files are kept only so
the earlier findings can be reproduced; `05_evaluation_plotting/export_pipeline_results_csv.py`
skips this folder.
