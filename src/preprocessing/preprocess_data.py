import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parents[2]
TRAIN_PATH = BASE_DIR / "results" / "train.csv"
TEST_PATH = BASE_DIR / "results" / "test.csv"
OUTPUT_DIR = BASE_DIR / "results" / "preprocessing"

LABEL_COLUMN = "Label"
TIMESTAMP_COLUMN = "Timestamp"
PROTOCOL_COLUMN = "Protocol"

LABEL_MAPPING = {
    "Benign": 0,
    "FTP-BruteForce": 1,
    "SSH-Bruteforce": 2,
}


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(TRAIN_PATH, low_memory=False)
    test = pd.read_csv(TEST_PATH, low_memory=False)

    if train.columns.tolist() != test.columns.tolist():
        raise ValueError("Train and test columns are inconsistent.")
    if set(train[LABEL_COLUMN]) != set(LABEL_MAPPING):
        raise ValueError("Unexpected labels found in train.")
    if set(test[LABEL_COLUMN]) != set(LABEL_MAPPING):
        raise ValueError("Unexpected labels found in test.")

    return train, test


def build_feature_pipeline(train_features: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_columns = [
        column
        for column in train_features.select_dtypes(include=np.number).columns
        if column != PROTOCOL_COLUMN
    ]
    categorical_columns = [PROTOCOL_COLUMN]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            dtype="float32",
        )),
    ])

    pipeline = ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, categorical_columns),
            ("numeric", numeric_pipeline, numeric_columns),
        ],
        remainder="drop",
    )
    return pipeline, numeric_columns, categorical_columns


def main() -> None:
    train, test = load_splits()

    train_features = train.drop(columns=[LABEL_COLUMN, TIMESTAMP_COLUMN], errors="ignore")
    test_features = test.drop(columns=[LABEL_COLUMN, TIMESTAMP_COLUMN], errors="ignore")

    if train_features.columns.tolist() != test_features.columns.tolist():
        raise ValueError("Train and test feature columns are inconsistent.")

    pipeline, numeric_columns, categorical_columns = build_feature_pipeline(train_features)

    train_x = pipeline.fit_transform(train_features).astype(np.float32)
    test_x = pipeline.transform(test_features).astype(np.float32)

    train_y = train[LABEL_COLUMN].map(LABEL_MAPPING).to_numpy(dtype=np.int64)
    test_y = test[LABEL_COLUMN].map(LABEL_MAPPING).to_numpy(dtype=np.int64)

    if np.isnan(train_x).any() or np.isnan(test_x).any():
        raise ValueError("NaN remains after preprocessing.")
    if np.isinf(train_x).any() or np.isinf(test_x).any():
        raise ValueError("Infinite value remains after preprocessing.")

    one_hot_names = pipeline.named_transformers_["categorical"].named_steps["encoder"].get_feature_names_out(
        categorical_columns
    ).tolist()
    feature_names = one_hot_names + numeric_columns

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_DIR / "train_processed.npz",
        X=train_x,
        y=train_y,
    )
    np.savez_compressed(
        OUTPUT_DIR / "test_processed.npz",
        X=test_x,
        y=test_y,
    )
    joblib.dump(pipeline, OUTPUT_DIR / "preprocessing_pipeline.joblib")

    manifest = {
        "train_rows": int(train_x.shape[0]),
        "test_rows": int(test_x.shape[0]),
        "feature_count": int(train_x.shape[1]),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "feature_names": feature_names,
        "label_mapping": LABEL_MAPPING,
        "timestamp_excluded": TIMESTAMP_COLUMN,
        "train_only_fitted": True,
        "missing_train": int(train_features.isna().sum().sum()),
        "missing_test": int(test_features.isna().sum().sum()),
    }
    with open(OUTPUT_DIR / "preprocessing_manifest.json", "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    print("=" * 70)
    print("PREPROCESSING COMPLETED")
    print("=" * 70)
    print("Train shape:", train_x.shape)
    print("Test shape :", test_x.shape)
    print("Features   :", train_x.shape[1])
    print("NaN train  :", int(np.isnan(train_x).sum()))
    print("NaN test   :", int(np.isnan(test_x).sum()))
    print("Output     :", OUTPUT_DIR)


if __name__ == "__main__":
    main()
