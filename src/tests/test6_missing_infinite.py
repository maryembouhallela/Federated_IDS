
import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 60)
print("TEST 6 : MISSING AND INFINITE VALUES")
print("=" * 60)

df = pd.read_csv("dataset/cic.csv", low_memory=False)

numeric_df = df.select_dtypes(include=np.number)

# Count missing values
missing = df.isnull().sum()

# Count infinite values
infinite = np.isinf(numeric_df).sum()

# Combine results
quality_report = pd.DataFrame({
    "Missing values": missing,
    "Infinite values": infinite
}).fillna(0).astype(int)

# Keep only problematic columns
quality_report = quality_report[
    (quality_report["Missing values"] > 0) |
    (quality_report["Infinite values"] > 0)
]

print("\n1. DETAILED REPORT")
print(quality_report.to_string())

# Count rows containing at least one missing value
rows_with_missing = df.isnull().any(axis=1).sum()

# Count rows containing at least one infinite value
rows_with_infinite = np.isinf(numeric_df).any(axis=1).sum()

# Count rows containing both
rows_with_both = (
    df.isnull().any(axis=1) &
    np.isinf(numeric_df).any(axis=1)
).sum()

print("\n2. AFFECTED ROWS")
print(f"Rows with missing values: {rows_with_missing:,}")
print(f"Rows with infinite values: {rows_with_infinite:,}")
print(f"Rows with both problems: {rows_with_both:,}")

print("\n" + "=" * 60)
print("TEST 6 COMPLETED")
print("=" * 60)
