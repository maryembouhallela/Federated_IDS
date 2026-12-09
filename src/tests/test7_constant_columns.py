
import pandas as pd
from pathlib import Path

print("=" * 60)
print("TEST 7 : CONSTANT COLUMNS")
print("=" * 60)

df = pd.read_csv("dataset/cic.csv", low_memory=False)

# Calculate the number of unique values in each column
unique_counts = df.nunique(dropna=False)

# Identify constant columns
constant_columns = unique_counts[unique_counts == 1]

print("\n1. CONSTANT COLUMNS")

if constant_columns.empty:
    print("No constant columns found.")
else:
    for column, count in constant_columns.items():
        unique_value = df[column].iloc[0]
        print(f"{column}: unique value = {unique_value}")

print(f"\n2. NUMBER OF CONSTANT COLUMNS: {len(constant_columns)}")

print("\n3. CONSTANT COLUMNS SUMMARY")
print(constant_columns.to_string())

# Save results
output_path = Path("results/constant_columns.csv")
constant_columns.to_csv(output_path, header=["Unique values"])

print(f"\nResults saved to: {output_path}")

print("\n" + "=" * 60)
print("TEST 7 COMPLETED")
print("=" * 60)
