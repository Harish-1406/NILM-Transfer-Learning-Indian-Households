"""Configuration and hyperparameters matching the paper methodology."""

SEED = 42
SAMPLE_PERIOD_SECONDS = 6
WINDOW_SIZE = 599
HALF_WINDOW = WINDOW_SIZE // 2

# Training hyperparameters
BATCH_SIZE = 1000
PRETRAIN_EPOCHS = 50
PRETRAIN_LR = 1e-3

FINETUNE_EPOCHS = 10
FINETUNE_LR = 1e-4

BASELINE_EPOCHS = 10
BASELINE_LR = 1e-4

# Target appliances present in both REDD and iAWE
TARGET_APPLIANCES = [
    "air conditioner",
    "refrigerator",
    "geyser",
    "washing machine",
]

# Typical ON-state thresholds (Watts) for classification metrics
ON_THRESHOLDS = {
    "air conditioner": 150.0,
    "refrigerator": 30.0,
    "geyser": 200.0,
    "washing machine": 50.0,
}

# Dataset paths
REDD_PATH = "data/redd/redd.h5"
IAWE_PATH = "data/iawe/iawe.h5"

# Output directories
PRETRAINED_DIR = "models/pretrained"
FINETUNED_DIR = "models/finetuned"
BASELINE_DIR = "models/baseline"
FIGURES_DIR = "results/figures"
TABLES_DIR = "results/tables"
