import pandas as pd
from pathlib import Path
from itertools import combinations

# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    ROOT_DIR
    / "results"
    / "experiment_A"
    / "preprocessed"
)

OUTPUT_FILE = (
    ROOT_DIR
    / "results"
    / "experiment_A"
    / "feature_overlap_audit.csv"
)

AGENTS = ["agent_1", "agent_2", "agent_3"]

LABEL_COLUMN = "Label"

# ============================================================
# CHARGEMENT ET HASH DES CARACTÉRISTIQUES
# ============================================================

def load_split(agent, split):

    path = DATA_DIR / agent / f"{split}.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path, low_memory=False)

    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"Label absent : {path}")

    features = df.drop(columns=[LABEL_COLUMN])

    if features.shape[1] != 66:
        raise ValueError(
            f"{agent}/{split}: {features.shape[1]} features au lieu de 66"
        )

    hashes = pd.util.hash_pandas_object(
        features,
        index=False
    ).astype("uint64")

    result = pd.DataFrame({
        "hash": hashes.to_numpy(),
        "label": df[LABEL_COLUMN].astype(str).str.strip().to_numpy()
    })

    return result


# ============================================================
# AUDIT
# ============================================================

def main():

    print("=" * 75)
    print("EXPERIMENT A - AUDIT DES DOUBLONS AU NIVEAU DES 66 FEATURES")
    print("=" * 75)

    datasets = {}

    for agent in AGENTS:

        for split in ["train", "test"]:

            name = f"{agent}_{split}"

            print(f"\nChargement : {name}")

            data = load_split(agent, split)

            datasets[name] = data

            print(f"Observations : {len(data):,}")
            print(
                f"Vecteurs de caractéristiques uniques : "
                f"{data['hash'].nunique():,}"
            )

    # --------------------------------------------------------
    # Préparation des ensembles de hash
    # --------------------------------------------------------

    hash_sets = {
        name: set(data["hash"].unique())
        for name, data in datasets.items()
    }

    # --------------------------------------------------------
    # Comparaison de toutes les paires
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("RECOUVREMENTS ENTRE LES ENSEMBLES")
    print("=" * 75)

    report_rows = []

    for name_a, name_b in combinations(datasets.keys(), 2):

        common = hash_sets[name_a] & hash_sets[name_b]

        rows_a = int(
            datasets[name_a]["hash"].isin(common).sum()
        )

        rows_b = int(
            datasets[name_b]["hash"].isin(common).sum()
        )

        labels_a = (
            datasets[name_a]
            .drop_duplicates("hash")
            .set_index("hash")["label"]
        )

        labels_b = (
            datasets[name_b]
            .drop_duplicates("hash")
            .set_index("hash")["label"]
        )

        conflicting = sum(
            labels_a[h] != labels_b[h]
            for h in common
        )

        print(f"\n{name_a} VS {name_b}")
        print(f"Vecteurs communs uniques : {len(common):,}")
        print(f"Lignes concernées dans {name_a} : {rows_a:,}")
        print(f"Lignes concernées dans {name_b} : {rows_b:,}")
        print(f"Conflits de labels : {conflicting:,}")

        report_rows.append({
            "Ensemble_A": name_a,
            "Ensemble_B": name_b,
            "Vecteurs_communs_uniques": len(common),
            "Lignes_concernees_A": rows_a,
            "Lignes_concernees_B": rows_b,
            "Conflits_labels": conflicting
        })

    # --------------------------------------------------------
    # Vérification globale des labels pour chaque vecteur
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("AUDIT GLOBAL DES CONFLITS DE LABELS")
    print("=" * 75)

    all_data = pd.concat(
        [
            data.assign(dataset=name)
            for name, data in datasets.items()
        ],
        ignore_index=True
    )

    label_counts = (
        all_data
        .groupby("hash")["label"]
        .nunique()
    )

    conflicting_hashes = label_counts[
        label_counts > 1
    ]

    print(
        f"Vecteurs uniques globaux : "
        f"{all_data['hash'].nunique():,}"
    )

    print(
        f"Vecteurs avec plusieurs labels : "
        f"{len(conflicting_hashes):,}"
    )

    # --------------------------------------------------------
    # Contrôle spécifique Train/Test par agent
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("CONTRÔLE TRAIN VS TEST PAR AGENT")
    print("=" * 75)

    for agent in AGENTS:

        train_name = f"{agent}_train"
        test_name = f"{agent}_test"

        common = (
            hash_sets[train_name] &
            hash_sets[test_name]
        )

        print(
            f"{agent}: {len(common):,} vecteurs communs "
            "entre Train et Test"
        )

    # --------------------------------------------------------
    # Sauvegarde
    # --------------------------------------------------------

    report = pd.DataFrame(report_rows)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 75)
    print("AUDIT TERMINÉ")
    print("=" * 75)

    print(f"Rapport : {OUTPUT_FILE}")

    if len(conflicting_hashes) > 0:
        print(
            "\nATTENTION : des vecteurs identiques possèdent "
            "des labels différents."
        )
    else:
        print(
            "\nAucun conflit de labels détecté "
            "pour les vecteurs identiques."
        )


if __name__ == "__main__":
    main()
