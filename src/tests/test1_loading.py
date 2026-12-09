
import pandas as pd
from pathlib import Path

# ==========================================
# TEST 1 : CHARGEMENT ET TAILLE DU DATASET
# ==========================================

print("=" * 60)
print("TEST 1 : DATASET LOADING AND DIMENSIONS")
print("=" * 60)

# 1. Dataset path
dataset_path = Path("dataset/cic.csv")

# 2. Check if file exists
if not dataset_path.exists():
    raise FileNotFoundError("Dataset not found!")

print("\n1. DATASET FILES")

csv_files = list(Path("dataset").glob("*.csv"))

print("Number of CSV files:", len(csv_files))

for file in csv_files:
    size_mb = file.stat().st_size / (1024 ** 2)
    print(f"{file.name} : {size_mb:.2f} MB")

# 3. Read column names
columns = pd.read_csv(
    dataset_path,
    nrows=0
).columns.tolist()

print("\n2. NUMBER OF COLUMNS")
print("Total columns:", len(columns))

# 4. Display feature names
print("\n3. FEATURE NAMES")

for i, column in enumerate(columns, start=1):
    print(f"{i}. {column}")

# 5. Display first observations
print("\n4. FIRST 5 OBSERVATIONS")

first_rows = pd.read_csv(
    dataset_path,
    nrows=5
)

print(first_rows.to_string(index=False))

# 6. Count total rows using chunks
print("\n5. COUNTING TOTAL ROWS...")

total_rows = 0

for chunk in pd.read_csv(
    dataset_path,
    chunksize=100_000,
    low_memory=False
):
    total_rows += len(chunk)

print("Total number of rows:", total_rows)
# 7. Summary
print("\n" + "=" * 60)
print("TEST 1 COMPLETED")
print("=" * 60)
print("Number of CSV files:", len(csv_files))
print("Total observations:", total_rows)
print("Total columns:", len(columns))