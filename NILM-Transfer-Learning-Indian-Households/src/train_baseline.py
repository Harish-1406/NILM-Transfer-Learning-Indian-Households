"""Step 3: Train Baseline seq2point CNN from scratch on the same limited iAWE split."""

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
    os.makedirs(config.BASELINE_DIR, exist_ok=True)

    safe_name = args.appliance.replace(" ", "_")

    print(f"[Baseline] Loading iAWE for '{args.appliance}'...")
    mains, app = load_nilmtk_pair(config.IAWE_PATH, args.building, args.appliance, config.SAMPLE_PERIOD_SECONDS)

    split_raw = int(0.7 * len(mains))
    mains_norm, _ = normalize_max_power(mains, max_power=np.max(mains[:split_raw]))
    app_norm, _ = normalize_max_power(app, max_power=np.max(app[:split_raw]))

    X, y = create_sliding_windows(mains_norm, app_norm, config.WINDOW_SIZE)
    split = int(0.7 * len(X))
    X_train, y_train = X[:split], y[:split]

    # Identical architecture & seed, randomly initialised weights
    model = build_seq2point_cnn(config.WINDOW_SIZE, config.BASELINE_LR)
    model.fit(
        X_train,
        y_train,
        epochs=config.BASELINE_EPOCHS,
        batch_size=config.BATCH_SIZE,
        verbose=1,
    )

    out_path = os.path.join(config.BASELINE_DIR, f"iawe_baseline_{safe_name}.h5")
    model.save_weights(out_path)
    print(f"[Baseline] Saved baseline weights to {out_path}")


if __name__ == "__main__":
    main()
