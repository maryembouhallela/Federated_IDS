import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "results" / "experiment_B" / "agents"

AGENTS = ["agent_1", "agent_2", "agent_3"]
LABEL = "Label"

def transform(df):

    df = df.copy()

    timestamp_columns = [
        c for c in df.columns
        if "timestamp" in c.lower() or "date" in c.lower()
    ]

    for col in timestamp_columns:

        dates = pd.to_datetime(
            df[col],
            errors="coerce",
            dayfirst=True
        )

        if dates.notna().mean() >= 0.80:
            df["hour"] = dates.dt.hour
            df["day"] = dates.dt.day
            df["month"] = dates.dt.month
            df["weekday"] = dates.dt.day_of_week
            df = df.drop(columns=[col])

    labels = df[LABEL].astype(str).str.strip()

    X = df.drop(columns=[LABEL])

    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(-999999999999.0)

    return X, labels


def main():

    print("=" * 75)
    print("AUDIT DES TAILLES DE GROUPES - EXPERIMENT B")
    print("=" * 75)

    for agent in AGENTS:

        print("\n" + "=" * 75)
        print(agent)
        print("=" * 75)

        df = pd.read_csv(
            INPUT_DIR / f"{agent}.csv",
            low_memory=False
        )

        X, labels = transform(df)

        hashes = pd.util.hash_pandas_object(
            X,
            index=False
        ).to_numpy(dtype=np.uint64)

        groups = pd.DataFrame({
            "hash": hashes,
            "label": labels.to_numpy()
        })

        groups = (
            groups.groupby(["hash", "label"])
            .size()
            .reset_index(name="count")
        )

        for label in sorted(labels.unique()):

            subset = groups[
                groups["label"] == label
            ].sort_values(
                "count",
                ascending=False
            )

            total = int(subset["count"].sum())

            print(f"\nClasse : {label}")
            print(f"Observations : {total:,}")
            print(f"Groupes uniques : {len(subset):,}")
            print(
                f"Plus grand groupe : "
                f"{int(subset['count'].max()):,}"
            )

            print("10 plus grands groupes :")
            print(
                subset["count"]
                .head(10)
                .to_list()
            )

if __name__ == "__main__":
    main()
