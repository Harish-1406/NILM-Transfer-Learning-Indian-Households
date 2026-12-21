"""Step 4: Evaluate CTL vs Baseline on held-out iAWE test split."""

import argparse
import os
import numpy as np
import config
from model import build_seq2point_cnn
from data_loader import load_nilmtk_pair, normalize_max_power, create_sliding_windows
from metrics import compute_mae, compute_sae, compute_classification_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--appliance", type=str, required=True, choices=config.TARGET_APPLIANCES)
    parser.add_argument("--building", type=int, default=1)
    args = parser.parse_args()

    safe_name = args.appliance.replace(" ", "_")
    ctl_weights = os.path.join(config.FINETUNED_DIR, f"iawe_ctl_{safe_name}.h5")
    base_weights = os.path.join(config.BASELINE_DIR, f"iawe_baseline_{safe_name}.h5")

    mains, app = load_nilmtk_pair(config.IAWE_PATH, args.building, args.appliance, config.SAMPLE_PERIOD_SECONDS)
    split_raw = int(0.7 * len(mains))
    app_max = float(np.max(app[:split_raw])) if np.max(app[:split_raw]) > 0 else 1.0

    mains_norm, _ = normalize_max_power(mains, max_power=np.max(mains[:split_raw]))
    app_norm, _ = normalize_max_power(app, max_power=app_max)

    X, y = create_sliding_windows(mains_norm, app_norm, config.WINDOW_SIZE)
    split = int(0.7 * len(X))
    X_test, y_test = X[split:], y[split:] * app_max

    # Load CTL model
    ctl_model = build_seq2point_cnn(config.WINDOW_SIZE, config.FINETUNE_LR)
    ctl_model.load_weights(ctl_weights)
    y_pred_ctl = np.clip(ctl_model.predict(X_test).flatten() * app_max, 0, None)

    # Load Baseline model
    base_model = build_seq2point_cnn(config.WINDOW_SIZE, config.BASELINE_LR)
    base_model.load_weights(base_weights)
    y_pred_base = np.clip(base_model.predict(X_test).flatten() * app_max, 0, None)

    threshold = config.ON_THRESHOLDS.get(args.appliance, 50.0)

    ctl_mae = compute_mae(y_test, y_pred_ctl)
    base_mae = compute_mae(y_test, y_pred_base)
    mae_red = ((base_mae - ctl_mae) / base_mae * 100.0) if base_mae > 0 else 0.0

    ctl_sae = compute_sae(y_test, y_pred_ctl)
    base_sae = compute_sae(y_test, y_pred_base)

    print(f"\n=== Evaluation Results: {args.appliance.title()} ===")
    print(f"CTL MAE:      {ctl_mae:.2f} W | Baseline MAE: {base_mae:.2f} W | Reduction: {mae_red:.1f}%")
    print(f"CTL SAE:      {ctl_sae:.4f}   | Baseline SAE: {base_sae:.4f}")
    print("CTL ON/OFF:     ", compute_classification_metrics(y_test, y_pred_ctl, threshold))
    print("Baseline ON/OFF:", compute_classification_metrics(y_test, y_pred_base, threshold))


if __name__ == "__main__":
    main()
