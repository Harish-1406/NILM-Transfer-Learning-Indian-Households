"""Step 1: Pre-train seq2point CNN on the source domain (REDD)."""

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
    os.makedirs(config.PRETRAINED_DIR, exist_ok=True)

    print(f"[Pre-train] Loading REDD building {args.building} for '{args.appliance}'...")
    mains, app = load_nilmtk_pair(config.REDD_PATH, args.building, args.appliance, config.SAMPLE_PERIOD_SECONDS)

    mains_norm, mains_max = normalize_max_power(mains)
    app_norm, app_max = normalize_max_power(app)

    X, y = create_sliding_windows(mains_norm, app_norm, config.WINDOW_SIZE)

    split = int(0.8 * len(X))
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    model = build_seq2point_cnn(config.WINDOW_SIZE, config.PRETRAIN_LR)
    safe_name = args.appliance.replace(" ", "_")
    ckpt_path = os.path.join(config.PRETRAINED_DIR, f"redd_{safe_name}.h5")

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        ckpt_path, monitor="val_loss", save_best_only=True, save_weights_only=True, verbose=1
    )

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=config.PRETRAIN_EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=[checkpoint],
    )
    print(f"[Pre-train] Best weights saved to {ckpt_path}")


if __name__ == "__main__":
    main()
