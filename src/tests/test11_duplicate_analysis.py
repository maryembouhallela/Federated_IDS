
import pandas as pd

print("=" * 70)
print("TEST 11: DUPLICATE ANALYSIS BY CLASS")
print("=" * 70)

df = pd.read_csv("dataset/cic.csv", low_memory=False)

# 1. Count duplicate rows
duplicate_mask = df.duplicated(keep=False)

print("\n1. GLOBAL DUPLICATE ANALYSIS")
print(f"Total rows: {len(df):,}")
print(f"Rows involved in duplicates: {duplicate_mask.sum():,}")
print(f"Unique rows: {len(df.drop_duplicates()):,}")

# 2. Compare original and duplicate distributions
print("\n2. ORIGINAL CLASS DISTRIBUTION")

print(
    df["Label"].value_counts().to_string()
)

print("\n3. CLASS DISTRIBUTION AMONG DUPLICATE ROWS")

print(
    df.loc[duplicate_mask, "Label"]
    .value_counts()
    .to_string()
)

# 4. Compare exact duplicate removals
deduplicated_df = df.drop_duplicates(keep="first")

print("\n4. CLASS DISTRIBUTION AFTER DEDUPLICATION")

print(
    deduplicated_df["Label"]
    .value_counts()
    .to_string()
)

# 5. Compare percentages
comparison = pd.DataFrame({
    "Before": df["Label"].value_counts(normalize=True) * 100,
    "After": deduplicated_df["Label"].value_counts(normalize=True) * 100
})

print("\n5. CLASS DISTRIBUTION COMPARISON (%)")
print(comparison.round(3).to_string())

# 6. Number of rows removed by class
removed_indices = df.index.difference(deduplicated_df.index)

removed = df.loc[removed_indices]

print("\n6. ROWS THAT WOULD BE REMOVED BY CLASS")

print(
    removed["Label"].value_counts().to_string()
)

print("\n" + "=" * 70)
print("TEST 11 COMPLETED")
print("=" * 70)
