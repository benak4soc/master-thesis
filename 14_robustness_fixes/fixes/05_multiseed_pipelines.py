"""
FIX 4 — Pipelines A–E with 5 seeds -> mean ± std (and per-family recall, FPR CI).

One seed (42) cannot tell whether C vs E on power (F1 0.983 vs 0.990) is a real
difference or noise. This re-trains every pipeline with seeds 0..4 using the
same recipe as lstm_common (weighted CE, Adam 1e-3, early stop on val F1, patience 8)
and reports mean ± std plus a paired Wilcoxon test vs Pipeline C.

Run:
    python 14_robustness_fixes/fixes/05_multiseed_pipelines.py --modality power
    python 14_robustness_fixes/fixes/05_multiseed_pipelines.py --modality host --non-overlap
    python 14_robustness_fixes/fixes/05_multiseed_pipelines.py --modality network_noleak --seeds 0 1 2
Output:
    14_robustness_fixes/fixes_out/multiseed_<modality>[_nonoverlap]_runs.csv     (one row per run)
    14_robustness_fixes/fixes_out/multiseed_<modality>[_nonoverlap]_summary.csv  (mean ± std table for the thesis)
"""

import argparse
import os
import time

import numpy as np
import pandas as pd

from fx_common import (OUT, SEQ_DIRS, binary_report, fit_dr, latency_ms, load_all, n_params,
                       non_overlapping, predict_torch, save_rows, train_torch)

PIPELINES = {          # letter: (DR, model_type)
    "A_LSTM": ("none", "lstm"),
    "B_PCA-LSTM": ("pca", "lstm"),
    "C_LDA-LSTM": ("lda", "lstm"),
    "D_LDA-BiLSTM": ("lda", "bilstm"),
    "E_CNN-BiLSTM-Attn": ("none", "cnn_bilstm_attention"),
}

# Keep the architectures identical to the single-seed runs in 04_model_training/,
# so mean ± std belongs to the same models as the main results table.
# (train_power_pipelines_A_to_E.py uses cnn_channels=32 for Pipeline E.)
MODEL_KWARGS = {
    "power": {"E_CNN-BiLSTM-Attn": {"cnn_channels": 32, "cnn_kernel": 3}},
}


def main(mod, seeds, non_overlap, epochs, pipelines=None, part=""):
    seq_dir = os.path.join(OUT, "network_noleak") if mod == "network_noleak" else SEQ_DIRS[mod]
    d = load_all(None, seq_dir)
    tr, va, te = d["train"], d["val"], d["test"]
    if non_overlap:
        W = tr[0].shape[1]
        tr, va, te = (non_overlapping(s, W) for s in (tr, va, te))
    tag = mod + ("_nonoverlap" if non_overlap else "")
    rows = []
    for pname, (dr, mtype) in PIPELINES.items():
        if pipelines and pname not in pipelines:
            continue
        tf, dim = fit_dr(dr, tr[0], tr[2])          # DR is deterministic -> fit once
        Xtr, Xva, Xte = tf(tr[0]), tf(va[0]), tf(te[0])
        for s in seeds:
            t0 = time.time()
            kw = MODEL_KWARGS.get(mod, {}).get(pname, {})
            model = train_torch(mtype, Xtr, tr[1], Xva, va[1], seed=s, epochs=epochs, **kw)
            secs = time.time() - t0
            p, pr = predict_torch(model, Xte)
            r = binary_report(te[1], p, pr, te[2])
            med, p95 = latency_ms(lambda x: predict_torch(model, x), Xte[:1], reps=100)
            r.update(modality=tag, pipeline=pname, seed=s, features_per_step=dim,
                     n_params=n_params(model), train_seconds=secs,
                     latency_ms_median=med, latency_ms_p95=p95)
            rows.append(r)
            print(f"{tag} {pname:18s} seed={s} F1={r['f1']:.4f} FPR={r['fpr']:.4f} ({secs:.0f}s)",
                  flush=True)
    save_rows(rows, f"multiseed_{tag}_runs{part}.csv")
    summarise(tag)


def summarise(tag):
    """Mean ± std per pipeline from every multiseed_<tag>_runs*.csv (parts are merged)."""
    import glob
    files = sorted(glob.glob(os.path.join(OUT, f"multiseed_{tag}_runs*.csv")))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(subset=["pipeline", "seed"], keep="last")
    order = [p for p in PIPELINES if p in set(df.pipeline)]
    metrics = [c for c in ("f1", "roc_auc", "fpr", "recall", "train_seconds", "latency_ms_median")
               if c in df] + [c for c in df if c.startswith(("recall_", "tnr_"))]
    c_runs = df[df.pipeline == "C_LDA-LSTM"].set_index("seed")
    summ = []
    for pname in order:
        g = df[df.pipeline == pname]
        row = {"pipeline": pname, "features_per_step": int(g.features_per_step.iloc[0]),
               "n_params": int(g.n_params.iloc[0]), "n_seeds": len(g)}
        for m in metrics:
            v = g[m].dropna()
            if len(v):
                row[m] = f"{v.mean():.4f} ± {v.std(ddof=1):.4f}"
        # Paired comparison with Pipeline C on F1 over the SAME seeds.
        # With n pairs the smallest two-sided Wilcoxon p is 2/2^n (n=5 -> 0.0625,
        # so p<0.05 is impossible). We therefore require n >= 6 and also report
        # the mean paired difference with a 95% t-interval, which is informative at any n.
        if pname != "C_LDA-LSTM" and len(c_runs):
            common = sorted(set(g.seed) & set(c_runs.index))
            x = g.set_index("seed").loc[common, "f1"].values
            c = c_runs.loc[common, "f1"].values
            diff = x - c
            row["n_paired"] = len(common)
            row["f1_diff_vs_C_mean"] = float(diff.mean()) if len(diff) else np.nan
            if len(diff) > 1:
                from scipy.stats import t
                half = t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
                row["f1_diff_vs_C_ci95_low"] = float(diff.mean() - half)
                row["f1_diff_vs_C_ci95_high"] = float(diff.mean() + half)
            if len(common) >= 6:
                from scipy.stats import wilcoxon
                try:
                    row["wilcoxon_p_vs_C"] = float(wilcoxon(x, c).pvalue)
                except ValueError:      # all differences zero (saturated metrics)
                    row["wilcoxon_p_vs_C"] = 1.0
        summ.append(row)
    path = save_rows(summ, f"multiseed_{tag}_summary.csv")
    print(pd.read_csv(path).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", default="power",
                    choices=list(SEQ_DIRS) + ["network_noleak"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--non-overlap", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--pipelines", nargs="+", choices=list(PIPELINES),
                    help="train only these pipelines (to split work over several processes)")
    ap.add_argument("--part", default="",
                    help="suffix for the runs file, e.g. _p1; the summary merges all parts")
    ap.add_argument("--summarise-only", action="store_true")
    a = ap.parse_args()
    tag = a.modality + ("_nonoverlap" if a.non_overlap else "")
    if a.summarise_only:
        summarise(tag)
    else:
        main(a.modality, a.seeds, a.non_overlap, a.epochs, a.pipelines, a.part)
