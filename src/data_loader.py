"""Data loading, resampling (6s), max-power normalisation, and 599-windowing using NILMTK."""

import numpy as np
from typing import Tuple


def create_sliding_windows(
    aggregate: np.ndarray,
    appliance: np.ndarray,
    window_size: int = 599,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate sliding windows of aggregate power mapped to midpoint appliance power."""
    half = window_size // 2
    n_samples = len(aggregate) - window_size + 1

    if n_samples <= 0:
        raise ValueError(f"Signal length ({len(aggregate)}) must exceed window_size ({window_size}).")

    X = np.zeros((n_samples, window_size, 1), dtype=np.float32)
    y = np.zeros(n_samples, dtype=np.float32)

    for i in range(n_samples):
        X[i, :, 0] = aggregate[i : i + window_size]
        y[i] = appliance[i + half]

    return X, y


def normalize_max_power(series: np.ndarray, max_power: float = None) -> Tuple[np.ndarray, float]:
    """Normalise signal by maximum power computed from the training split."""
    if max_power is None:
        max_power = float(np.max(series)) if np.max(series) > 0 else 1.0
    return series / max_power, max_power


def load_nilmtk_pair(dataset_path: str, building_id: int, appliance_name: str, sample_period: int = 6):
    """Load aggregate and target appliance power series via NILMTK.

    Note: Requires `nilmtk` and the corresponding HDF5 dataset file.
    """
    from nilmtk import DataSet

    ds = DataSet(dataset_path)
    elec = ds.buildings[building_id].elec

    mains = next(elec.mains().load(sample_period=sample_period, physical_quantity="power", ac_type="active"))
    app = next(elec[appliance_name].load(sample_period=sample_period, physical_quantity="power", ac_type="active"))

    mains_vals = mains.iloc[:, 0].fillna(0).values
    app_vals = app.iloc[:, 0].fillna(0).values

    min_len = min(len(mains_vals), len(app_vals))
    ds.store.close()
    return mains_vals[:min_len], app_vals[:min_len]
