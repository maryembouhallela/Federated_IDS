import pandas as pd
from pathlib import Path

BASE = Path("results/preprocessed")

for agent in [1, 2, 3]:

    print("\n" + "=" * 65)
    print(f"AUDIT DES DOUBLONS - AGENT {agent}")
    print("=" * 65)

    train_path = BASE / f"agent_{agent}" / "train_final.csv"
    test_path = BASE / f"agent_{agent}" / "test.csv"

    train = pd.read_csv(train_path, low_memory=False)
    test = pd.read_csv(test_path, low_memory=False)

    print(f"Train : {train.shape}")
    print(f"Test  : {test.shape}")

    if list(train.columns) != list(test.columns):
        print("ERREUR : les colonnes Train et Test sont différentes.")
        continue

    # Identifier la colonne cible
    possible_labels = ["Label", "label", "Class", "class"]
    label_col = next(
        (c for c in possible_labels if c in train.columns),
        None
    )

    if label_col is None:
        print("ERREUR : colonne cible introuvable.")
        print("Colonnes :", train.columns.tolist())
        continue

    # Comparaison exacte de toutes les colonnes
    train_hash = pd.util.hash_pandas_object(
        train, index=False
    )
    test_hash = pd.util.hash_pandas_object(
        test, index=False
    )

    train_hash_set = set(train_hash)
    test_hash_set = set(test_hash)

    shared_full = train_hash_set.intersection(test_hash_set)
    test_full_matches = test_hash.isin(train_hash_set).sum()

    # Comparaison des features uniquement, sans le label
    features = [c for c in train.columns if c != label_col]

    train_features_hash = pd.util.hash_pandas_object(
        train[features], index=False
    )
    test_features_hash = pd.util.hash_pandas_object(
        test[features], index=False
    )

    train_features_set = set(train_features_hash)
    shared_features = train_features_set.intersection(
        set(test_features_hash)
    )
    test_feature_matches = test_features_hash.isin(
        train_features_set
    ).sum()

    print("\n--- Doublons exacts (features + label) ---")
    print("Valeurs distinctes communes :", len(shared_full))
    print("Lignes du test correspondantes :", test_full_matches)

    print("\n--- Doublons de features (sans le label) ---")
    print("Valeurs distinctes communes :", len(shared_features))
    print("Lignes du test correspondantes :", test_feature_matches)

    print("\n--- Doublons internes ---")
    print("Doublons dans Train :", train.duplicated().sum())
    print("Doublons dans Test  :", test.duplicated().sum())

    print("\n--- Distribution des classes dans Test ---")
    print(test[label_col].value_counts().to_string())

print("\nAUDIT TERMINE")
