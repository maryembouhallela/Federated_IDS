import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]
PREPROCESSING_DIR = BASE_DIR / "results" / "preprocessing"
sys.path.insert(0, str(BASE_DIR))


def main() -> None:
    train = pd.read_csv(BASE_DIR / "results" / "train.csv", low_memory=False)
    test = pd.read_csv(BASE_DIR / "results" / "test.csv", low_memory=False)

    train_processed = np.load(PREPROCESSING_DIR / "train_processed.npz")
    test_processed = np.load(PREPROCESSING_DIR / "test_processed.npz")
    pipeline = joblib.load(PREPROCESSING_DIR / "preprocessing_pipeline.joblib")

    with open(PREPROCESSING_DIR / "preprocessing_manifest.json", "r", encoding="utf-8") as file:
        manifest = json.load(file)

    train_x = train_processed["X"]
    train_y = train_processed["y"]
    test_x = test_processed["X"]
    test_y = test_processed["y"]

    assert train_x.shape[0] == len(train)
    assert test_x.shape[0] == len(test)
    assert train_x.shape[1] == test_x.shape[1] == manifest["feature_count"]
    assert train_x.dtype == np.float32
    assert test_x.dtype == np.float32
    assert not np.isnan(train_x).any()
    assert not np.isnan(test_x).any()
    assert not np.isinf(train_x).any()
    assert not np.isinf(test_x).any()
    assert set(np.unique(train_y)).issubset(set(manifest["label_mapping"].values()))
    assert set(np.unique(test_y)).issubset(set(manifest["label_mapping"].values()))
    assert pipeline is not None

    numeric_columns = manifest["numeric_columns"]
    original_numeric = train.drop(columns=["Label", "Timestamp"], errors="ignore").select_dtypes(include=np.number)
    original_numeric = original_numeric.drop(columns=["Protocol"], errors="ignore")
    assert numeric_columns == original_numeric.columns.tolist()

    print("=" * 70)
    print("TEST 20: PREPROCESSING VALIDATION")
    print("=" * 70)
    print("Train shape:", train_x.shape)
    print("Test shape :", test_x.shape)
    print("Feature count:", manifest["feature_count"])
    print("Train NaN:", np.isnan(train_x).sum())
    print("Test NaN :", np.isnan(test_x).sum())
    print("Train Inf:", np.isinf(train_x).sum())
    print("Test Inf :", np.isinf(test_x).sum())
    print("Label mapping:", manifest["label_mapping"])
    print("Timestamp excluded:", manifest["timestamp_excluded"])
    print("PREPROCESSING TEST PASSED")


if __name__ == "__main__":
    main()
