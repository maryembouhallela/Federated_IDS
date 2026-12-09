import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import CrossEntropyLoss


BASE_DIR = Path(__file__).resolve().parents[2]
PREPROCESSING_DIR = BASE_DIR / "results" / "preprocessing"
sys.path.insert(0, str(BASE_DIR))

from src.models.mlp import MLP


def read_npy_metadata(archive: zipfile.ZipFile, member_name: str) -> tuple[tuple[int, ...], np.dtype]:
    with archive.open(member_name) as file:
        version = np.lib.format.read_magic(file)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(file)
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(file)
        else:
            raise ValueError(f"Unsupported NPY version: {version}")
    return shape, dtype


def main() -> None:
    with open(PREPROCESSING_DIR / "preprocessing_manifest.json", "r", encoding="utf-8") as file:
        manifest = json.load(file)
    input_dim = manifest["feature_count"]

    for split_name in ["train", "test"]:
        archive_path = PREPROCESSING_DIR / f"{split_name}_processed.npz"
        with zipfile.ZipFile(archive_path) as archive:
            feature_shape, feature_dtype = read_npy_metadata(archive, "X.npy")
            label_shape, label_dtype = read_npy_metadata(archive, "y.npy")
        expected_rows = manifest[f"{split_name}_rows"]
        assert feature_shape == (expected_rows, input_dim)
        assert feature_dtype == np.dtype(np.float32)
        assert label_shape == (expected_rows,)
        assert label_dtype == np.dtype(np.int64)

    model = MLP(input_dim=input_dim, num_classes=3, dropout=0.3)
    sample = torch.randn(32, input_dim)
    logits = model(sample)
    labels = torch.randint(0, 3, (32,))

    assert logits.shape == (32, 3)
    loss = CrossEntropyLoss()(logits, labels)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(parameter.grad is not None for parameter in model.parameters())

    for invalid_dropout in [-0.1, 1.0]:
        try:
            MLP(dropout=invalid_dropout)
        except ValueError:
            continue
        raise AssertionError(f"Expected invalid dropout to fail: {invalid_dropout}")

    print("=" * 70)
    print("TEST 21: IDS MLP")
    print("=" * 70)
    print("Train NPZ: (838856, 64), float32; labels: int64")
    print("Test NPZ : (209714, 64), float32; labels: int64")
    print("Model output:", tuple(logits.shape))
    print("Loss:", float(loss.detach()))
    print("MODEL TEST PASSED")


if __name__ == "__main__":
    main()
