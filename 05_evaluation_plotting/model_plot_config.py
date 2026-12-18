# ============================================================
# Shared registry: trained models -> sequence folders
# Used by the three plotting scripts.
# ============================================================

import os

# Repo-root-aware paths (scripts work from any working directory).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED = os.path.join(_REPO_ROOT, "09_processed_datasets")
MODELS = os.path.join(_REPO_ROOT, "07_results_and_models", "models")
# Network uses the windows WITHOUT leaky timestamp/port columns (FIX_GUIDE §1).
NETWORK_SEQ = os.path.join(_REPO_ROOT, "14_robustness_fixes", "fixes_out", "network_noleak")


# (display_name, model_dir, seq_dir, model_type_hint)
# model_type is also read from checkpoint when available.
MODEL_REGISTRY = [
    # Host HPC / Kernel
    (
        "host_A_lstm",
        os.path.join(MODELS, "pipeline_A_lstm"),
        os.path.join(PROCESSED, "processed_EVSE_B_Host", "sequences"),
        "lstm",
    ),
    (
        "host_B_pca_lstm",
        os.path.join(MODELS, "pipeline_B_pca_lstm"),
        os.path.join(PROCESSED, "processed_EVSE_B_Host", "sequences", "pca"),
        "lstm",
    ),
    (
        "host_C_lda_lstm",
        os.path.join(MODELS, "pipeline_C_lda_lstm"),
        os.path.join(
            PROCESSED,
            "processed_EVSE_B_Host", "sequences", "lda_multiclass"
        ),
        "lstm",
    ),
    (
        "host_D_lda_bilstm",
        os.path.join(MODELS, "pipeline_D_lda_bilstm"),
        os.path.join(
            PROCESSED,
            "processed_EVSE_B_Host", "sequences", "lda_multiclass"
        ),
        "bilstm",
    ),
    (
        "host_E_cnn_bilstm_attention",
        os.path.join(MODELS, "pipeline_E_cnn_bilstm_attention"),
        os.path.join(PROCESSED, "processed_EVSE_B_Host", "sequences"),
        "cnn_bilstm_attention",
    ),
    # Network EVSE-A
    (
        "network_A_lstm",
        os.path.join(MODELS, "network_EVSE_A_noleak", "pipeline_A_lstm"),
        NETWORK_SEQ,
        "lstm",
    ),
    (
        "network_B_pca_lstm",
        os.path.join(
            MODELS, "network_EVSE_A_noleak", "pipeline_B_pca_lstm"
        ),
        os.path.join(NETWORK_SEQ, "pca"),
        "lstm",
    ),
    (
        "network_C_lda_lstm",
        os.path.join(
            MODELS, "network_EVSE_A_noleak", "pipeline_C_lda_lstm"
        ),
        os.path.join(NETWORK_SEQ, "lda_multiclass"),
        "lstm",
    ),
    (
        "network_D_lda_bilstm",
        os.path.join(
            MODELS, "network_EVSE_A_noleak", "pipeline_D_lda_bilstm"
        ),
        os.path.join(NETWORK_SEQ, "lda_multiclass"),
        "bilstm",
    ),
    (
        "network_E_cnn_bilstm_attention",
        os.path.join(
            MODELS,
            "network_EVSE_A_noleak",
            "pipeline_E_cnn_bilstm_attention",
        ),
        NETWORK_SEQ,
        "cnn_bilstm_attention",
    ),
    # Power EVSE-B
    (
        "power_A_lstm",
        os.path.join(MODELS, "power_EVSE_B", "pipeline_A_lstm"),
        os.path.join(PROCESSED, "processed_EVSE_B_Power", "sequences"),
        "lstm",
    ),
    (
        "power_B_pca_lstm",
        os.path.join(
            MODELS, "power_EVSE_B", "pipeline_B_pca_lstm"
        ),
        os.path.join(PROCESSED, "processed_EVSE_B_Power", "sequences", "pca"),
        "lstm",
    ),
    (
        "power_C_lda_lstm",
        os.path.join(
            MODELS, "power_EVSE_B", "pipeline_C_lda_lstm"
        ),
        os.path.join(
            PROCESSED,
            "processed_EVSE_B_Power", "sequences", "lda_multiclass"
        ),
        "lstm",
    ),
    (
        "power_D_lda_bilstm",
        os.path.join(
            MODELS, "power_EVSE_B", "pipeline_D_lda_bilstm"
        ),
        os.path.join(
            PROCESSED,
            "processed_EVSE_B_Power", "sequences", "lda_multiclass"
        ),
        "bilstm",
    ),
    (
        "power_E_cnn_bilstm_attention",
        os.path.join(
            MODELS,
            "power_EVSE_B",
            "pipeline_E_cnn_bilstm_attention",
        ),
        os.path.join(PROCESSED, "processed_EVSE_B_Power", "sequences"),
        "cnn_bilstm_attention",
    ),
]


def iter_available_models():
    """Yield registry entries that have a checkpoint on disk."""
    for name, model_dir, seq_dir, model_type in MODEL_REGISTRY:
        ckpt = os.path.join(model_dir, "best_lstm.pt")
        if os.path.isfile(ckpt):
            yield name, model_dir, seq_dir, model_type, ckpt
