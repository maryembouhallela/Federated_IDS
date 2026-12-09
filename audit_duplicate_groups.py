import pandas as pd
from pathlib import Path

FILE = Path("results/cic_cleaned.csv")

df = pd.read_csv(FILE)

print("=" * 70)
print("AUDIT DES GROUPES DE DOUBLONS DU DATASET ORIGINAL")
print("=" * 70)

for label, group in df.groupby("Label"):

    duplicates = group.duplicated(keep=False)
    duplicate_rows = group[duplicates]
    unique_groups = duplicate_rows.drop_duplicates()

    print("\nClasse :", label)
    print("Total observations :", len(group))
    print("Lignes appartenant à un groupe dupliqué :", len(duplicate_rows))
    print("Groupes distincts concernés :", len(unique_groups))
    print(
        "Observations uniques après déduplication :",
        len(group.drop_duplicates())
    )

print("\nAUDIT TERMINE")
