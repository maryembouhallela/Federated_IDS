import pandas as pd
from pathlib import Path

FILE = Path("results/cic_cleaned.csv")
LABEL = "Label"

df = pd.read_csv(FILE)

y = df[LABEL].copy()
X = df.drop(columns=[LABEL]).copy()

# Reproduire exactement la transformation temporelle
date_columns = []

for column in X.columns:

    if (
        pd.api.types.is_object_dtype(X[column])
        or pd.api.types.is_string_dtype(X[column])
    ):

        dates = pd.to_datetime(
            X[column],
            format="%d/%m/%Y %H:%M:%S",
            errors="coerce"
        )

        non_missing = X[column].notna()

        if non_missing.any() and dates[non_missing].notna().all():

            date_columns.append(column)

            X[f"{column}_hour"] = dates.dt.hour
            X[f"{column}_day"] = dates.dt.day
            X[f"{column}_month"] = dates.dt.month
            X[f"{column}_weekday"] = dates.dt.dayofweek

if date_columns:
    X.drop(columns=date_columns, inplace=True)

for column in X.columns:
    X[column] = pd.to_numeric(X[column], errors="raise")

# Empreinte des caractéristiques réellement utilisées par le modèle
feature_hash = pd.util.hash_pandas_object(
    X,
    index=False
)

audit = pd.DataFrame({
    "feature_hash": feature_hash,
    "Label": y
})

groups = audit.groupby("feature_hash")

duplicate_groups = groups.size()
conflicting_groups = groups["Label"].nunique()

print("=" * 70)
print("AUDIT APRES TRANSFORMATION TEMPORELLE")
print("=" * 70)

print("Nombre total de lignes :", len(X))
print("Nombre de caractéristiques :", len(X.columns))

print(
    "Groupes de caractéristiques présents plusieurs fois :",
    (duplicate_groups > 1).sum()
)

print(
    "Lignes appartenant à ces groupes :",
    duplicate_groups[duplicate_groups > 1].sum()
)

print(
    "Groupes avec des labels contradictoires :",
    (conflicting_groups > 1).sum()
)

print("\nDistribution des labels :")
print(y.value_counts())

print("\nAUDIT TERMINE")
