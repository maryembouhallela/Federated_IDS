import pandas as pd
from pathlib import Path

df = pd.read_csv("results/cic_cleaned.csv")

LABEL = "Label"

y = df[LABEL].copy()
X = df.drop(columns=[LABEL]).copy()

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
            X[f"{column}_weekday"] = dates.dt.day_of_week

if date_columns:
    X = X.drop(columns=date_columns)

for column in X.columns:
    X[column] = pd.to_numeric(X[column], errors="raise")

hashes = pd.util.hash_pandas_object(X, index=False)

groups = pd.DataFrame({
    "group_id": hashes,
    "Label": y
})

print("=" * 70)
print("TAILLE DES GROUPES PAR CLASSE")
print("=" * 70)

for label, data in groups.groupby("Label"):

    sizes = data.groupby("group_id").size()

    print("\nClasse :", label)
    print("Nombre de groupes :", len(sizes))
    print("Observations :", int(sizes.sum()))
    print("Groupes singleton :", int((sizes == 1).sum()))
    print("Groupes de 2 observations :", int((sizes == 2).sum()))
    print("Groupes de plus de 2 :", int((sizes > 2).sum()))
    print("Taille maximale d'un groupe :", int(sizes.max()))

print("\nAUDIT TERMINE")
