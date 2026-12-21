"""Step 2: Cross-Domain Transfer Learning (CTL) fine-tuning on iAWE."""

import argparse
import os
import numpy as np
import tensorflow as tf
import config
from model import build_seq2point_cnn
from data_loader import load_nilmtk_pair, normalize_max_power, create_sliding_windows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--appliance", type=str, required=True, choices=config.TARGET_APPLIANCES)
    parser.add_argument("--building", type=int, default=1)
    args = parser.parse_args()

    np.random.seed(config.SEED)
    tf.random.set_seed(config.SEED)
    os.makedirs(config.FINETUNED_DIR, exist_ok=True)

    safe_name = args.appliance.replace(" ", "_")
    pretrain_weights = os.path.join(config.PRETRAINED_DIR, f"redd_{safe_name}.h5")

    print(f"[CTL Fine-tune] Loading iAWE for '{args.appliance}'...")
    mains, app = load_nilmtk_pair(config.IAWE_PATH, args.building, args.appliance, config.SAMPLE_PERIOD_SECONDS)

    split_raw = int(0.7 * len(mains))
    mains_norm, _ = normalize_max_power(mains, max_power=np.max(mains[:split_raw]))
    app_norm, _ = normalize_max_power(app, max_power=np.max(app[:split_raw]))

    X, y = create_sliding_windows(mains_norm, app_norm, config.WINDOW_SIZE)
    split = int(0.7 * len(X))
    X_train, y_train = X[:split], y[:split]

    model = build_seq2point_cnn(config.WINDOW_SIZE, config.FINETUNE_LR)
    if os.path.exists(pretrain_weights):
        model.load_weights(pretrain_weights)
        print(f"[CTL Fine-tune] Loaded pre-trained REDD weights from {pretrain_weights}")
    else:
        raise FileNotFoundError(f"Pre-trained weights not found at {pretrain_weights}. Run train_pretrain.py first.")

    model.fit(
        X_train,
        y_train,
        epochs=config.FINETUNE_EPOCHS,
        batch_size=config.BATCH_SIZE,
        verbose=1,
    )

    out_path = os.path.join(config.FINETUNED_DIR, f"iawe_ctl_{safe_name}.h5")
    model.save_weights(out_path)
    print(f"[CTL Fine-tune] Saved fine-tuned model weights to {out_path}")


if __name__ == "__main__":
    main()
