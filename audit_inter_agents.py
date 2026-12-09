import pandas as pd
from pathlib import Path

BASE = Path("results/agents")

agents = {
    i: pd.read_csv(BASE / f"agent_{i}.csv")
    for i in [1, 2, 3]
}

for a, b in [(1, 2), (1, 3), (2, 3)]:

    df_a = agents[a]
    df_b = agents[b]

    common = set(
        pd.util.hash_pandas_object(df_a, index=False)
    ) & set(
        pd.util.hash_pandas_object(df_b, index=False)
    )

    print("\n" + "=" * 60)
    print(f"AGENT {a} VS AGENT {b}")
    print("=" * 60)
    print("Enregistrements distincts communs :", len(common))

print("\nAUDIT INTER-AGENTS TERMINE")
