
import pandas as pd
from pathlib import Path

print("=" * 70)
print("TEST 3 : DESCRIPTIVE STATISTICS")
print("=" * 70)

# 1. Load dataset
dataset_path = Path("dataset/cic.csv")
df = pd.read_csv(dataset_path, low_memory=False)

# 2. Select numeric columns
numeric_df = df.select_dtypes(include="number")

# 3. Calculate descriptive statistics
print("\n1. DESCRIPTIVE STATISTICS")
statistics = numeric_df.describe().T
print(statistics.to_string())

# 4. Check the mean of each feature
print("\n2. MEAN VALUES")
print(numeric_df.mean().to_string())

# 5. Check standard deviation
print("\n3. STANDARD DEVIATION")
print(numeric_df.std().to_string())

# 6. Check minimum and maximum values
print("\n4. MINIMUM VALUES")
print(numeric_df.min().to_string())

print("\n5. MAXIMUM VALUES")
print(numeric_df.max().to_string())

# 7. Save statistics in CSV
output_path = Path("results/descriptive_statistics.csv")
statistics.to_csv(output_path)

print("\nStatistics saved to:", output_path)

print("\n" + "=" * 70)
print("TEST 3 COMPLETED")
print("=" * 70)
