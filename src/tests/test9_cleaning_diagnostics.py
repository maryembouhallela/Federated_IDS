
import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 70)
print("PREPROCESSING - STEP 1: ADVANCED DATA DIAGNOSTICS")
print("=" * 70)

# Load original dataset
df = pd.read_csv("dataset/cic.csv", low_memory=False)

print(f"\nDataset shape: {df.shape}")

# --------------------------------------------------
# 1. NEGATIVE VALUES ANALYSIS
# --------------------------------------------------

print("\n1. NEGATIVE VALUES ANALYSIS")

numeric_df = df.select_dtypes(include=np.number)

negative_report = []

for column in numeric_df.columns:

    count = (numeric_df[column] < 0).sum()

    if count > 0:

        negative_report.append({
            "Column": column,
            "Negative_Count": int(count),
            "Percentage": round(count / len(df) * 100, 4),
            "Minimum": numeric_df[column].min(),
            "Maximum": numeric_df[column].max()
        })

negative_df = pd.DataFrame(negative_report)

if not negative_df.empty:
    print(negative_df.to_string(index=False))
else:
    print("No negative values found.")

# --------------------------------------------------
# 2. INITIAL TCP WINDOW ANALYSIS
# --------------------------------------------------

print("\n2. TCP WINDOW VALUES")

tcp_columns = [
    "Init Fwd Win Byts",
    "Init Bwd Win Byts"
]

for column in tcp_columns:

    if column in df.columns:

        print(f"\n{column}")
        print(df[column].value_counts().head(10).to_string())

# --------------------------------------------------
# 3. LABEL VALIDATION
# --------------------------------------------------

print("\n3. LABEL VALIDATION")

print("Unique labels:")
print(df["Label"].value_counts(dropna=False).to_string())

print("\nLabels with leading/trailing spaces:")

labels = df["Label"].astype("string")

invalid_labels = labels[
    labels.ne(labels.str.strip()).fillna(False)
]

print(f"Number of affected rows: {len(invalid_labels):,}")

# --------------------------------------------------
# 4. TIMESTAMP ANALYSIS
# --------------------------------------------------

print("\n4. TIMESTAMP ANALYSIS")

print("Data type:", df["Timestamp"].dtype)

print("\nFirst 5 timestamp values:")
print(df["Timestamp"].head().to_string(index=False))

parsed_timestamp = pd.to_datetime(
    df["Timestamp"],
    errors="coerce"
)

print(
    "\nUnparseable timestamps:",
    parsed_timestamp.isna().sum()
)

print("\nTimestamp range:")
print("Minimum:", parsed_timestamp.min())
print("Maximum:", parsed_timestamp.max())

# --------------------------------------------------
# 5. DUPLICATE LABEL CONSISTENCY
# --------------------------------------------------

print("\n5. DUPLICATE LABEL CONSISTENCY")

feature_columns = [
    column for column in df.columns
    if column != "Label"
]

duplicate_features = df.duplicated(
    subset=feature_columns,
    keep=False
)

print(
    "Rows sharing identical features:",
    f"{duplicate_features.sum():,}"
)

if duplicate_features.any():

    conflicting = (
        df.loc[duplicate_features]
        .groupby(feature_columns, dropna=False)["Label"]
        .nunique()
    )

    conflict_count = (conflicting > 1).sum()

    print(
        "Feature combinations associated with "
        "different labels:",
        f"{conflict_count:,}"
    )

# --------------------------------------------------
# 6. SAVE DIAGNOSTIC REPORTS
# --------------------------------------------------

output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

negative_df.to_csv(
    output_dir / "negative_values_report.csv",
    index=False
)

print("\nDiagnostic report saved.")

print("\n" + "=" * 70)
print("DIAGNOSTIC STEP COMPLETED")
print("=" * 70)
