
import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = BASE_DIR / "results" / "cic_cleaned.csv"

EXPECTED_LABELS = {
    "Benign",
    "FTP-BruteForce",
    "SSH-Bruteforce"
}

print("=" * 75)
print("TEST 13 : VALIDATION DU DATASET NETTOYE")
print("=" * 75)

# ============================================================
# 1. CHARGEMENT
# ============================================================

df = pd.read_csv(DATASET_PATH, low_memory=False)

print("\n1. DIMENSIONS")
print("Nombre de lignes :", f"{len(df):,}")
print("Nombre de colonnes :", len(df.columns))
print("Taille mémoire :", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# ============================================================
# 2. TYPES DE DONNEES
# ============================================================

print("\n2. TYPES DE DONNEES")
print(df.dtypes.value_counts().to_string())

print("\nColonnes non numériques :")
print(df.select_dtypes(exclude=np.number).columns.tolist())

# ============================================================
# 3. VALEURS MANQUANTES
# ============================================================

print("\n3. VALEURS MANQUANTES")

missing = df.isna().sum()
missing = missing[missing > 0]

if len(missing) > 0:
    print(missing.to_string())
else:
    print("Aucune valeur manquante.")

print("Total NaN :", f"{df.isna().sum().sum():,}")
print("Lignes concernées :", f"{df.isna().any(axis=1).sum():,}")

# ============================================================
# 4. VALEURS INFINIES
# ============================================================

print("\n4. VALEURS INFINIES")

numeric_cols = df.select_dtypes(include=np.number).columns

infinity_count = np.isinf(
    df[numeric_cols].to_numpy()
).sum()

print("Nombre total de valeurs infinies :", int(infinity_count))

# ============================================================
# 5. VALEURS NEGATIVES
# ============================================================

print("\n5. VALEURS NEGATIVES")

negative_counts = {}

for col in numeric_cols:
    count = int((df[col] < 0).sum())

    if count > 0:
        negative_counts[col] = count

if negative_counts:
    for col, count in negative_counts.items():
        print(f"{col}: {count:,}")
else:
    print("Aucune valeur négative.")

print("\nVérification des valeurs sentinelles TCP :")

for col in ["Init Fwd Win Byts", "Init Bwd Win Byts"]:
    if col in df.columns:
        print(f"\n{col}")
        print(df[col].value_counts().head(5).to_string())

# ============================================================
# 6. COLONNES CONSTANTES
# ============================================================

print("\n6. COLONNES CONSTANTES")

constant_cols = [
    col for col in df.columns
    if df[col].nunique(dropna=False) <= 1
]

if constant_cols:
    print("Colonnes constantes restantes :", constant_cols)
else:
    print("Aucune colonne constante.")

# ============================================================
# 7. DOUBLONS DE LIGNES
# ============================================================

print("\n7. DOUBLONS DE LIGNES")

duplicate_count = int(df.duplicated().sum())

print("Occurrences supplémentaires dupliquées :",
      f"{duplicate_count:,}")

print("Décision : doublons conservés dans la version principale.")

# ============================================================
# 8. DISTRIBUTION DES CLASSES
# ============================================================

print("\n8. DISTRIBUTION DES CLASSES")

print(df["Label"].value_counts().to_string())

print("\nPourcentages :")
print(
    (df["Label"].value_counts(normalize=True) * 100)
    .round(3)
    .to_string()
)

found_labels = set(df["Label"].dropna().unique())

print("\nLabels attendus :", EXPECTED_LABELS)
print("Labels trouvés :", found_labels)
print("Labels cohérents :", found_labels == EXPECTED_LABELS)

# ============================================================
# 9. VALIDATION DU TIMESTAMP
# ============================================================

print("\n9. VALIDATION DU TIMESTAMP")

if "Timestamp" in df.columns:

    parsed_dates = pd.to_datetime(
        df["Timestamp"],
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce"
    )

    print("Dates non interprétables :", parsed_dates.isna().sum())
    print("Date minimale :", parsed_dates.min())
    print("Date maximale :", parsed_dates.max())

else:
    print("Colonne Timestamp absente.")

# ============================================================
# 10. VALIDATION DES COLONNES DUPLIQUEES
# ============================================================

print("\n10. COLONNES DUPLIQUEES")

duplicate_column_pairs = []

columns = df.columns.tolist()

for i in range(len(columns)):
    for j in range(i + 1, len(columns)):
        col1 = columns[i]
        col2 = columns[j]

        if df[col1].equals(df[col2]):
            duplicate_column_pairs.append((col1, col2))

if duplicate_column_pairs:
    for pair in duplicate_column_pairs:
        print(pair)
else:
    print("Aucune paire de colonnes identiques.")

# ============================================================
# 11. SYNTHESE
# ============================================================

print("\n" + "=" * 75)
print("SYNTHESE DE VALIDATION")
print("=" * 75)

print("Dimensions :", df.shape)
print("NaN :", int(df.isna().sum().sum()))
print("Inf :", int(infinity_count))
print("Colonnes constantes :", len(constant_cols))
print("Paires de colonnes identiques :", len(duplicate_column_pairs))
print("Doublons de lignes :", f"{duplicate_count:,}")
print("Labels cohérents :", found_labels == EXPECTED_LABELS)

print("\nTEST 13 TERMINE")
print("=" * 75)
