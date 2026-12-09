
import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 60)
print("TEST 5 : DATA QUALITY CHECK")
print("=" * 60)

dataset_path = Path("dataset/cic.csv")
df = pd.read_csv(dataset_path, low_memory=False)

# 1. Missing values
print("\n1. MISSING VALUES")
missing_values = df.isnull().sum()
missing_columns = missing_values[missing_values > 0]

if missing_columns.empty:
    print("No missing values found.")
else:
    print(missing_columns.to_string())
    print(f"\nTotal missing values: {missing_values.sum():,}")

# 2. Infinite values
print("\n2. INFINITE VALUES")

numeric_df = df.select_dtypes(include=np.number)
infinite_values = np.isinf(numeric_df).sum()
infinite_columns = infinite_values[infinite_values > 0]

if infinite_columns.empty:
    print("No infinite values found.")
else:
    print(infinite_columns.to_string())
    print(f"\nTotal infinite values: {infinite_values.sum():,}")

# 3. Duplicate rows
print("\n3. DUPLICATE ROWS")

duplicate_count = df.duplicated().sum()

print(f"Number of duplicate rows: {duplicate_count:,}")
print(f"Percentage of duplicate rows: "
      f"{duplicate_count / len(df) * 100:.2f}%")

print("\n" + "=" * 60)
print("TEST 5 COMPLETED")
print("=" * 60)
