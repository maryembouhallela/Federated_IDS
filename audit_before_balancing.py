import pandas as pd
from pathlib import Path

BASE = Path("results/preprocessed")

for agent in [1, 2, 3]:

    print("\n" + "=" * 60)
    print(f"AUDIT AVANT EQUILIBRAGE - AGENT {agent}")
    print("=" * 60)

    train = pd.read_csv(
        BASE / f"agent_{agent}" / "train.csv"
    )

    test = pd.read_csv(
        BASE / f"agent_{agent}" / "test.csv"
    )

    train_hash = pd.util.hash_pandas_object(
        train, index=False
    )

    test_hash = pd.util.hash_pandas_object(
        test, index=False
    )

    train_set = set(train_hash)

    matches = test_hash.isin(train_set)

    print("Train :", len(train))
    print("Test  :", len(test))
    print("Lignes de Test identiques à Train :", matches.sum())
    print("Pourcentage :", round(matches.mean() * 100, 2), "%")

    print("Doublons internes Train :", train.duplicated().sum())
    print("Doublons internes Test :", test.duplicated().sum())

print("\nAUDIT TERMINE")
