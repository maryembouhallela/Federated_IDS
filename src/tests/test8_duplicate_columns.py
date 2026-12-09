
import pandas as pd
from pathlib import Path

print("=" * 60)
print("TEST 8 : DUPLICATE COLUMNS")
print("=" * 60)

df = pd.read_csv("dataset/cic.csv", low_memory=False)

# Store pairs of duplicate columns
duplicate_pairs = []

columns = df.columns.tolist()

# Compare each column with the following columns
for i in range(len(columns)):
    for j in range(i + 1, len(columns)):
        col1 = columns[i]
        col2 = columns[j]

        if df[col1].equals(df[col2]):
            duplicate_pairs.append((col1, col2))

# Display results
print("\n1. DUPLICATE COLUMN PAIRS")

if not duplicate_pairs:
    print("No duplicate columns found.")
else:
    for col1, col2 in duplicate_pairs:
        print(f"{col1} == {col2}")

print(f"\n2. NUMBER OF DUPLICATE COLUMN PAIRS: {len(duplicate_pairs)}")

# Save results
output_path = Path("results/duplicate_columns.csv")

duplicate_df = pd.DataFrame(
    duplicate_pairs,
    columns=["Column 1", "Column 2"]
)

duplicate_df.to_csv(output_path, index=False)

print(f"\nResults saved to: {output_path}")

print("\n" + "=" * 60)
print("TEST 8 COMPLETED")
print("=" * 60)
