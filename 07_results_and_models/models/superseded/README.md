# Superseded results (do not cite as main results)

`network_EVSE_A_leaky/` holds the original network Pipelines A–E. They were trained on
windows that still contained absolute flow timestamps (`*_first_seen_ms`, `*_last_seen_ms`)
and port/tunnel identifiers. A leakage audit showed that a single threshold on
`dst2src_first_seen_ms` alone reaches 100% test accuracy, because each capture file has
one label (see `14_robustness_fixes/FIX_GUIDE.md` §1).

The replacement models, trained on the same windows with those 13 columns removed,
are in `../network_EVSE_A_noleak/`. These old files are kept only so the leakage
finding can be reproduced; `05_evaluation_plotting/export_pipeline_results_csv.py`
skips this folder.
