# Export all pipeline test results to a single CSV
import os
import json
import csv

import numpy as np
import torch

# Repo-root-aware paths (works from any working directory).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(_REPO_ROOT, "07_results_and_models")
MODELS = os.path.join(RESULTS, "models")


def _rel_posix(path):
    """Path with forward slashes, trimmed to the repo-relative part when absolute."""
    if not path:
        return path
    path = str(path).replace("\\", "/")
    for marker in ("09_processed_datasets/", "07_results_and_models/", "14_robustness_fixes/"):
        if marker in path:
            return path[path.index(marker):]
    return path


def infer_modality_and_folder(model_dir):
    rel = os.path.relpath(model_dir, MODELS)
    segs = rel.split(os.sep)
    if segs[0] == "network_EVSE_A_noleak":
        return "network", segs[1] if len(segs) > 1 else segs[0]
    if segs[0] == "power_EVSE_B":
        return "power", segs[1] if len(segs) > 1 else segs[0]
    return "host", segs[0]


def pipeline_letter(pipe_folder):
    name = pipe_folder.lower()
    for letter in ["a", "b", "c", "d", "e"]:
        if f"pipeline_{letter}_" in name or name.startswith(f"pipeline_{letter}"):
            return letter.upper()
    return ""


def dim_reduction(pipe_folder, description):
    text = f"{pipe_folder} {description}".lower()
    if "pca" in text:
        return "PCA"
    if "lda" in text:
        return "LDA"
    return "None"


def model_type_from_folder(pipe_folder, explicit=None):
    if explicit:
        return explicit
    name = pipe_folder.lower()
    if "cnn" in name:
        return "cnn_bilstm_attention"
    if "bilstm" in name:
        return "bilstm"
    return "lstm"


def count_params_from_ckpt(model_dir):
    ckpt_path = os.path.join(model_dir, "best_lstm.pt")
    if not os.path.isfile(ckpt_path):
        return None
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ckpt.get("n_params") is not None:
            return int(ckpt["n_params"])
        if "model_state" in ckpt:
            return int(
                sum(
                    int(np.prod(v.shape))
                    for v in ckpt["model_state"].values()
                )
            )
    except Exception:
        return None
    return None


def main():
    result_files = []
    for root, dirs, files in os.walk(MODELS):
        dirs[:] = [d for d in dirs if d != "superseded"]   # leaky network runs, kept for reference only
        if "test_results.json" in files:
            result_files.append(os.path.join(root, "test_results.json"))
    result_files = sorted(result_files)

    rows = []
    for path in result_files:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)

        model_dir = os.path.dirname(path)
        modality, pipe_folder = infer_modality_and_folder(model_dir)
        description = data.get("pipeline", pipe_folder)
        metrics = data.get("test_metrics", {})
        hp = data.get("hyperparameters", {})
        shape = data.get("window_features_shape", {})
        cm = data.get("confusion_matrix", [[None, None], [None, None]])

        n_params = data.get("n_params")
        if n_params is None:
            n_params = count_params_from_ckpt(model_dir)

        rows.append(
            {
                "modality": modality,
                "pipeline_folder": pipe_folder,
                "pipeline_letter": pipeline_letter(pipe_folder),
                "pipeline_description": description,
                "model_type": model_type_from_folder(
                    pipe_folder, data.get("model_type")
                ),
                "dim_reduction": dim_reduction(pipe_folder, description),
                "n_timesteps": shape.get("timesteps"),
                "n_features": shape.get("features"),
                "n_params": n_params,
                "accuracy": metrics.get("accuracy"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1": metrics.get("f1"),
                "roc_auc": metrics.get("roc_auc"),
                "test_loss": metrics.get("loss"),
                "train_seconds": data.get("training_time_seconds"),
                "best_val_f1": data.get("best_val_f1"),
                "best_epoch": hp.get("best_epoch"),
                "epochs_run": hp.get("epochs_run"),
                "epochs_max": hp.get("epochs_max"),
                "hidden_size": hp.get("hidden_size"),
                "num_layers": hp.get("num_layers"),
                "dropout": hp.get("dropout"),
                "batch_size": hp.get("batch_size"),
                "learning_rate": hp.get("learning_rate"),
                "patience": hp.get("patience"),
                "cm_TN": cm[0][0],
                "cm_FP": cm[0][1],
                "cm_FN": cm[1][0],
                "cm_TP": cm[1][1],
                "device": data.get("device"),
                "seq_dir": _rel_posix(data.get("seq_dir")),
                "results_path": os.path.relpath(path, _REPO_ROOT).replace(os.sep, "/"),
            }
        )

    out_csv = os.path.join(MODELS, "all_pipeline_results.csv")
    fieldnames = list(rows[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # also save a compact copy at project root
    root_csv = os.path.join(RESULTS, "all_pipeline_results.csv")
    with open(root_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    write_host_comparisons(rows)

    print(f"Saved {len(rows)} rows")
    print(f"  {out_csv}")
    print(f"  {root_csv}")
    for row in rows:
        print(
            f"{row['modality']:8s} {row['pipeline_folder']:40s} "
            f"F1={row['f1']:.4f} Acc={row['accuracy']:.4f} "
            f"feats={row['n_features']} params={row['n_params']}"
        )


def write_host_comparisons(rows):
    """Regenerate the host comparison JSONs from the same test_results.json files as the CSV."""
    names = {"A": "A LSTM", "B": "B PCA-LSTM", "C": "C LDA-LSTM",
             "D": "D LDA-BiLSTM", "E": "E CNN-BiLSTM+Attn"}
    host = sorted(
        (r for r in rows if r["modality"] == "host" and r["pipeline_letter"]
         and not r["pipeline_folder"].endswith("_tuned")),
        key=lambda r: r["pipeline_letter"],
    )
    comp = [{
        "pipeline": names[r["pipeline_letter"]],
        "architecture": r["model_type"],
        "dim_reduction": r["dim_reduction"],
        "features": r["n_features"],
        "params": r["n_params"],
        "accuracy": r["accuracy"], "precision": r["precision"], "recall": r["recall"],
        "f1": r["f1"], "roc_auc": r["roc_auc"],
        "train_seconds": round(r["train_seconds"], 2) if r["train_seconds"] else None,
        "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
        "test_benign": r["cm_TN"] + r["cm_FP"], "test_attack": r["cm_FN"] + r["cm_TP"],
    } for r in host]
    note = ("Generated by 05_evaluation_plotting/export_pipeline_results_csv.py from the "
            "test_results.json files (single seed). All host pipelines saturate on this split; "
            "see 14_robustness_fixes/fixes_out/multiseed_host_summary.csv for 10-seed mean ± std. "
            "Train times are wall-clock on the training PC and vary between runs.")
    with open(os.path.join(MODELS, "comparison_A_to_E.json"), "w", encoding="utf-8") as fh:
        json.dump({"modality": "host", "comparison": comp, "selection_note": note}, fh, indent=2)
    with open(os.path.join(MODELS, "comparison_A_B_C.json"), "w", encoding="utf-8") as fh:
        json.dump({"modality": "host", "comparison": [c for c in comp if c["pipeline"][0] in "ABC"],
                   "note": note}, fh, indent=2)


if __name__ == "__main__":
    main()
