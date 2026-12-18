"""
FIX 2 check: false positives of the network Pipelines A-E by benign source.

The network test split now holds benign flows from two sources (see
02_preprocessing/nwtrafficpreprocessing.py, section 8b):
  - benign_capture            : the two EVSE-A benign captures
  - attack_capture_background : flows without the attacker inside attack captures
This script loads the saved single-seed models and reports FPR (Wilson 95% CI)
overall and per source, so the thesis can show that the relabelled background
flows do not behave differently from the benign captures.

Run:
    python 14_robustness_fixes/fixes/07_network_benign_breakdown.py
Output:
    14_robustness_fixes/fixes_out/network_benign_breakdown.csv
"""

import os

import numpy as np
import torch

from fx_common import REPO, OUT, load_split, save_rows, wilson_ci
from lstm_common import build_model

SEQ = os.path.join(OUT, "network_noleak")
MODELS = os.path.join(REPO, "07_results_and_models", "models", "network_EVSE_A_noleak")
PIPES = {
    "A": ("pipeline_A_lstm", ""),
    "B": ("pipeline_B_pca_lstm", "pca"),
    "C": ("pipeline_C_lda_lstm", "lda_multiclass"),
    "D": ("pipeline_D_lda_bilstm", "lda_multiclass"),
    "E": ("pipeline_E_cnn_bilstm_attention", ""),
}

rows = []
for letter, (mdir, sub) in PIPES.items():
    ck = torch.load(os.path.join(MODELS, mdir, "best_lstm.pt"), map_location="cpu", weights_only=False)
    model = build_model(ck["model_type"], ck["n_features"], hidden_size=ck["hidden_size"],
                        num_layers=ck["num_layers"], dropout=ck["dropout"], **(ck["model_kwargs"] or {}))
    model.load_state_dict(ck["model_state"])
    model.eval()
    X, yb, _, meta = load_split(os.path.join(SEQ, sub) if sub else SEQ, "test")
    with torch.no_grad():
        pred = model(torch.from_numpy(X)).argmax(1).numpy()
    src = np.array([m.get("Label_source", "?") for m in meta])
    for name, mask in [("all_benign", yb == 0),
                       ("benign_capture", (yb == 0) & (src == "benign_capture")),
                       ("attack_capture_background", (yb == 0) & (src == "attack_capture_background"))]:
        n, fp = int(mask.sum()), int((pred[mask] == 1).sum())
        lo, hi = wilson_ci(fp, n)
        rows.append({"pipeline": letter, "benign_source": name, "n_benign_test": n, "FP": fp,
                     "fpr": fp / max(1, n), "fpr_ci95_low": lo, "fpr_ci95_high": hi})
        print(f"{letter} {name:27s} FP={fp}/{n}  FPR={fp / max(1, n):.3f}  CI=[{lo:.3f}, {hi:.3f}]")
save_rows(rows, "network_benign_breakdown.csv")
