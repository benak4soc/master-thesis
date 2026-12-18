# ============================================================
# CICEVSE2024 - Pipeline D: LDA-BiLSTM
# Master's Thesis
#
# Dimensionality reduction:
#   Multi-class LDA on Attack_Group (same features as Pipeline C)
#
# Model:
#   Bidirectional LSTM for binary Benign vs Attack detection
# ============================================================

import os

from lstm_common import train_binary_lstm

# Repo-root-aware paths (scripts work from any working directory).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED = os.path.join(_REPO_ROOT, "09_processed_datasets")
MODELS = os.path.join(_REPO_ROOT, "07_results_and_models", "models")



SEQ_DIR = os.path.join(
    PROCESSED,
    "processed_EVSE_B_Host",
    "sequences",
    "lda_multiclass",
)

MODEL_DIR = os.path.join(
    MODELS,
    "pipeline_D_lda_bilstm",
)


if __name__ == "__main__":
    train_binary_lstm(
        pipeline_name=(
            "PIPELINE D — LDA-BiLSTM "
            "(multi-class LDA features)"
        ),
        seq_dir=SEQ_DIR,
        model_dir=MODEL_DIR,
        model_type="bilstm",
    )
    print("\nPipeline D complete.")
