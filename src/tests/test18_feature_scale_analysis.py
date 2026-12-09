
import pandas as pd
import numpy as np

# ============================================================
# TEST 18: FEATURE SCALE AND DISTRIBUTION ANALYSIS
# ============================================================

DATA_PATH = "results/train.csv"

df = pd.read_csv(DATA_PATH)

# Exclude target and Timestamp from model features
X = df.drop(columns=["Label", "Timestamp"], errors="ignore")

# Select numerical features
numeric = X.select_dtypes(include=np.number)

print("=" * 70)
print("TEST 18: FEATURE SCALE AND DISTRIBUTION ANALYSIS")
print("=" * 70)

print("\n1. GENERAL INFORMATION")
print("Training observations:", len(df))
print("Total model features:", X.shape[1])
print("Numerical features:", numeric.shape[1])
print("Non-numerical features:", X.shape[1] - numeric.shape[1])

# ------------------------------------------------------------
# 2. Missing and infinite values
# ------------------------------------------------------------

print("\n2. MISSING AND INFINITE VALUES")

missing = numeric.isna().sum()
infinite = pd.Series(
    np.isinf(numeric).sum(),
    index=numeric.columns
)

print("Total missing values:", missing.sum())
print("Total infinite values:", infinite.sum())

quality = pd.DataFrame({
    "Missing": missing,
    "Infinite": infinite
})

print("\nFeatures containing missing values:")
print(quality[quality["Missing"] > 0])

# ------------------------------------------------------------
# 3. Descriptive statistics
# ------------------------------------------------------------

print("\n3. DESCRIPTIVE STATISTICS")

stats = numeric.describe(
    percentiles=[0.25, 0.50, 0.75, 0.95, 0.99]
).T

stats["Missing"] = missing
stats["Skewness"] = numeric.skew()

print(stats.round(3).to_string())

# ------------------------------------------------------------
# 4. Features with largest numerical ranges
# ------------------------------------------------------------

print("\n4. TOP 15 FEATURES WITH LARGEST RANGES")

stats["Range"] = stats["max"] - stats["min"]

print(
    stats.sort_values("Range", ascending=False)[
        ["min", "max", "Range", "mean", "50%", "99%"]
    ].head(15).round(3).to_string()
)

# ------------------------------------------------------------
# 5. Features with strongest skewness
# ------------------------------------------------------------

print("\n5. TOP 15 FEATURES WITH STRONGEST SKEWNESS")

print(
    stats.reindex(
        stats["Skewness"].abs().sort_values(
            ascending=False
        ).index
    )[
        ["mean", "50%", "95%", "99%", "max", "Skewness"]
    ].head(15).round(3).to_string()
)

# ------------------------------------------------------------
# 6. Negative values
# ------------------------------------------------------------

print("\n6. NEGATIVE VALUES")

negative_counts = numeric.lt(0).sum()
negative_counts = negative_counts[negative_counts > 0]

if len(negative_counts) == 0:
    print("No negative values found.")
else:
    print(negative_counts.sort_values(ascending=False))

# ------------------------------------------------------------
# 7. Save complete report
# ------------------------------------------------------------

stats.to_csv("results/feature_scale_analysis.csv")

print("\n7. REPORT")
print("Saved: results/feature_scale_analysis.csv")

print("\nAnalysis completed.")
