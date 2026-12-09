
import pandas as pd
import numpy as np

print("=" * 70)
print("TEST 10: TEMPORAL ANOMALIES ANALYSIS")
print("=" * 70)

df = pd.read_csv("dataset/cic.csv", low_memory=False)

temporal_columns = [
    "Flow Duration",
    "Flow IAT Mean",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Tot",
    "Fwd IAT Mean",
    "Fwd IAT Max",
    "Fwd IAT Min"
]

# 1. Identify rows containing negative temporal values
negative_mask = (df[temporal_columns] < 0).any(axis=1)

anomalous_rows = df.loc[negative_mask].copy()

print("\n1. TEMPORAL ANOMALOUS ROWS")
print("Number of affected rows:", len(anomalous_rows))

print("\n2. NEGATIVE VALUES PER COLUMN")
print((df[temporal_columns] < 0).sum().to_string())

# 3. Display anomalous observations
print("\n3. ANOMALOUS OBSERVATIONS")

display_columns = temporal_columns + [
    "Init Fwd Win Byts",
    "Init Bwd Win Byts",
    "Label"
]

print(
    anomalous_rows[display_columns].to_string(
        index=True
    )
)

# 4. Distribution of anomalous rows by label
print("\n4. ANOMALIES BY CLASS")

print(
    anomalous_rows["Label"]
    .value_counts(dropna=False)
    .to_string()
)

# 5. Check whether all negative values occur in the same rows
print("\n5. NEGATIVE VALUES PER ROW")

negative_counts_per_row = (
    df[temporal_columns] < 0
).sum(axis=1)

print(
    negative_counts_per_row[
        negative_counts_per_row > 0
    ].value_counts().sort_index().to_string()
)

# 6. Save anomalous observations
anomalous_rows.to_csv(
    "results/temporal_anomalies.csv",
    index=True
)

print("\nReport saved: results/temporal_anomalies.csv")

print("\n" + "=" * 70)
print("TEST 10 COMPLETED")
print("=" * 70)
