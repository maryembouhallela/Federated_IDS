import pandas as pd
from pathlib import Path

BASE = Path("results/agents")

for agent in [1, 2, 3]:

    df = pd.read_csv(BASE / f"agent_{agent}.csv")

    print("\n" + "=" * 60)
    print(f"AUDIT DATASET ORIGINAL - AGENT {agent}")
    print("=" * 60)

    print("Nombre de lignes :", len(df))
    print("Doublons exacts complets :", df.duplicated().sum())

    if "Timestamp" in df.columns:
        print(
            "Doublons sans Timestamp :",
            df.drop(columns=["Timestamp"]).duplicated().sum()
        )

print("\nAUDIT ORIGINAL TERMINE")
