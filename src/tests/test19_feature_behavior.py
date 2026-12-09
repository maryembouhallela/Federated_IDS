
import pandas as pd
import numpy as np

# ============================================================
# TEST 19: FEATURE BEHAVIOR ANALYSIS
# ============================================================

df = pd.read_csv("results/train.csv")

X = df.drop(columns=["Label", "Timestamp"], errors="ignore")
numeric = X.select_dtypes(include=np.number)

results = []

for col in numeric.columns:
    s = numeric[col].dropna()

    unique_values = s.nunique()
    min_value = s.min()
    max_value = s.max()
    skewness = s.skew()
    zero_pct = (s == 0).mean() * 100
    negative_pct = (s < 0).mean() * 100
    q25 = s.quantile(0.25)
    q75 = s.quantile(0.75)
    iqr = q75 - q25

    # Classify feature behavior
    if unique_values <= 2:
        category = "Binary"
    elif col in ["Protocol"]:
        category = "Categorical"
    elif negative_pct > 0:
        category = "Contains negative values"
    elif skewness > 1:
        category = "Highly right-skewed"
    else:
        category = "Other numerical"

    results.append({
        "Feature": col,
        "Unique Values": unique_values,
        "Zero (%)": round(zero_pct, 2),
        "Negative (%)": round(negative_pct, 2),
        "Skewness": round(skewness, 3),
        "IQR": round(iqr, 3),
        "Category": category
    })

report = pd.DataFrame(results)

print("=" * 75)
print("TEST 19: FEATURE BEHAVIOR ANALYSIS")
print("=" * 75)

for category, group in report.groupby("Category"):
    print(f"\n--- {category} ({len(group)} features) ---")
    print(group.to_string(index=False))

print("\nTOTAL FEATURES:", len(report))

report.to_csv(
    "results/feature_behavior_analysis.csv",
    index=False
)

print("\nSaved: results/feature_behavior_analysis.csv")
