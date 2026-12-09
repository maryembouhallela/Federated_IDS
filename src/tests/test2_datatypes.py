
import pandas as pd
from pathlib import Path

print("=" * 60)
print("TEST 2 : DATA TYPES ANALYSIS")
print("=" * 60)

# 1. Charger le dataset
dataset_path = Path("dataset/cic.csv")
df = pd.read_csv(dataset_path, low_memory=False)

# 2. Afficher le type de chaque colonne
print("\n1. DATA TYPE OF EACH COLUMN")
print(df.dtypes.to_string())

# 3. Compter les colonnes par type
print("\n2. NUMBER OF COLUMNS PER DATA TYPE")
print(df.dtypes.value_counts())

# 4. Identifier les colonnes numériques
numeric_columns = df.select_dtypes(include="number").columns.tolist()

print("\n3. NUMERIC COLUMNS")
print("Number of numeric columns:", len(numeric_columns))
print(numeric_columns)

# 5. Identifier les colonnes textuelles
text_columns = df.select_dtypes(include=["object", "string"]).columns.tolist()

print("\n4. TEXT COLUMNS")
print("Number of text columns:", len(text_columns))
print(text_columns)

# 6. Vérifier les types de la colonne cible
print("\n5. TARGET COLUMN")
print("Column name: Label")
print("Data type:", df["Label"].dtype)
print("Unique labels:", df["Label"].nunique())
print("Examples:", df["Label"].unique()[:10])

print("\n" + "=" * 60)
print("TEST 2 COMPLETED")
print("=" * 60)
