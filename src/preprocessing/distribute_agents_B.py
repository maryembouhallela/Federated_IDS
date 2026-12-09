import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "results" / "cic_cleaned.csv"
OUTPUT_DIR = ROOT / "results" / "experiment_B" / "agents"
REPORT_DIR = ROOT / "results" / "experiment_B"

LABEL = "Label"
SENTINEL = -999999999999.0

AGENTS = ["agent_1", "agent_2", "agent_3"]

# Objectifs initiaux : on essaie de conserver cette distribution Non-IID.
TARGETS = {
    "Benign": {
        "agent_1": 279619,
        "agent_2": 271494,
        "agent_3": 116508,
    },
    "FTP-BruteForce": {
        "agent_1": 52429,
        "agent_2": 24423,
        "agent_3": 116508,
    },
    "SSH-Bruteforce": {
        "agent_1": 17476,
        "agent_2": 53606,
        "agent_3": 116507,
    },
}


def transform_features(df):
    """
    Construit exactement la représentation de 66 features
    utilisée pour l'Experiment B.
    """
    df = df.copy()

    timestamp_columns = [
        col for col in df.columns
        if "timestamp" in col.lower() or "date" in col.lower()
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

    X = df.drop(columns=[LABEL]).copy()

    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan)

    if (X == SENTINEL).any().any():
        raise ValueError(
            "La valeur SENTINEL existe déjà dans les données."
        )

    X = X.fillna(SENTINEL)

    if X.shape[1] != 66:
        raise ValueError(
            f"Nombre de features incorrect : {X.shape[1]} au lieu de 66."
        )

    return X, labels


def find_best_seed_assignment(largest_groups, targets):
    """
    Affecte les trois plus grands groupes aux trois agents.
    On choisit la permutation qui minimise l'écart relatif
    avec les objectifs de distribution.
    """
    best_permutation = None
    best_score = float("inf")

    for permutation in itertools.permutations(AGENTS):
        score = 0.0

        for group_size, agent in zip(largest_groups, permutation):
            target = max(targets[agent], 1)
            score += ((group_size - target) / target) ** 2

        if score < best_score:
            best_score = score
            best_permutation = permutation

    return best_permutation




def distribute_one_class(groups, label):
    """
    Distribution des groupes par taux de remplissage normalis?.
    Chaque groupe reste enti?rement dans un seul agent.
    """

    groups = groups.sort_values(
        "count",
        ascending=False
    ).reset_index(drop=True)

    if len(groups) < 3:
        raise ValueError(f"Pas assez de groupes pour {label}.")

    targets = TARGETS[label]

    records = [
        (int(h), int(c))
        for h, c in zip(groups["hash"], groups["count"])
    ]

    assignments = {}
    current_counts = {agent: 0 for agent in AGENTS}
    support_counts = {agent: 0 for agent in AGENTS}

    # Affecter les trois plus grands groupes.
    import itertools

    largest = records[:3]
    best_permutation = None
    best_score = float("inf")

    for permutation in itertools.permutations(AGENTS):
        temporary = {agent: 0 for agent in AGENTS}

        for (_, count), agent in zip(largest, permutation):
            temporary[agent] += count

        score = sum(
            (temporary[a] / targets[a]) ** 2
            for a in AGENTS
        )

        if score < best_score:
            best_score = score
            best_permutation = permutation

    for (group_hash, count), agent in zip(
        largest, best_permutation
    ):
        assignments[group_hash] = agent
        current_counts[agent] += count

    # R?partir tous les autres groupes.
    for group_hash, count in records[3:]:
        agent = min(
            AGENTS,
            key=lambda a: current_counts[a] / targets[a]
        )

        assignments[group_hash] = agent
        current_counts[agent] += count

    # V?rifier le nombre de groupes par agent.
    for agent in AGENTS:
        number_groups = sum(
            1 for assigned in assignments.values()
            if assigned == agent
        )

        if number_groups < 2:
            raise ValueError(
                f"{agent} poss?de moins de 2 groupes pour {label}."
            )

    return assignments, current_counts, support_counts


def main():
    print("=" * 75)
    print("EXPERIMENT B - NOUVELLE DISTRIBUTION PAR GROUPES DE 66 FEATURES")
    print("=" * 75)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE, low_memory=False)

    print(f"\nDataset chargé : {len(df):,} lignes")
    print(f"Colonnes originales : {len(df.columns)}")

    if LABEL not in df.columns:
        raise ValueError(f"Colonne {LABEL} introuvable.")

    X, labels = transform_features(df)

    print(f"Nombre de features : {X.shape[1]}")

    # Hash identique pour deux vecteurs de 66 features identiques.
    hashes = pd.util.hash_pandas_object(
        X,
        index=False
    ).to_numpy(dtype=np.uint64)

    group_data = pd.DataFrame({
        "hash": hashes,
        "label": labels.to_numpy()
    })

    # Un même vecteur de features ne doit jamais avoir
    # plusieurs labels différents.
    conflicts = (
        group_data.groupby("hash")["label"]
        .nunique()
    )

    conflicts = conflicts[conflicts > 1]

    if len(conflicts) > 0:
        raise ValueError(
            f"{len(conflicts)} vecteurs ont des labels contradictoires."
        )

    groups = (
        group_data.groupby(["hash", "label"])
        .size()
        .reset_index(name="count")
    )

    print(f"Groupes uniques : {len(groups):,}")
    print(f"Observations : {groups['count'].sum():,}")

    all_assignments = {}
    distribution_rows = []

    print("\n" + "=" * 75)
    print("AFFECTATION DES GROUPES")
    print("=" * 75)

    for label in TARGETS:
        class_groups = groups[
            groups["label"] == label
        ].copy()

        if class_groups.empty:
            raise ValueError(f"Aucun groupe pour la classe {label}.")

        assignments, counts, support = distribute_one_class(
            class_groups,
            label
        )

        all_assignments.update(assignments)

        print(f"\nClasse : {label}")
        print(f"Groupes uniques : {len(class_groups):,}")

        for agent in AGENTS:
            agent_groups = sum(
                1 for value in assignments.values()
                if value == agent
            )

            print(
                f"{agent}: "
                f"{counts[agent]:,} observations | "
                f"{agent_groups:,} groupes | "
                f"{support[agent]:,} observations de soutien"
            )

            distribution_rows.append({
                "label": label,
                "agent": agent,
                "observations": counts[agent],
                "unique_groups": agent_groups,
                "support_observations": support[agent],
                "target_initial": TARGETS[label][agent],
            })

    # --------------------------------------------------
    # AFFECTATION DES LIGNES AUX AGENTS
    # --------------------------------------------------

    df = df.copy()
    df[LABEL] = labels
    df["__group_hash"] = hashes

    df["__agent"] = (
        df["__group_hash"]
        .map(all_assignments)
    )

    if df["__agent"].isna().any():
        raise ValueError(
            "Certaines lignes n'ont pas reçu d'agent."
        )

    # --------------------------------------------------
    # VERIFICATIONS
    # --------------------------------------------------

    total_distributed = 0

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 75)
    print("SAUVEGARDE ET VERIFICATION")
    print("=" * 75)

    for agent in AGENTS:
        agent_df = df[df["__agent"] == agent].copy()

        agent_df = agent_df.drop(
            columns=["__group_hash", "__agent"]
        )

        output_file = OUTPUT_DIR / f"{agent}.csv"

        agent_df.to_csv(output_file, index=False)

        total_distributed += len(agent_df)

        print(f"\n{agent}")
        print(f"Lignes : {len(agent_df):,}")
        print(f"Fichier : {output_file}")

        print(
            agent_df[LABEL]
            .value_counts()
            .to_string()
        )

    if total_distributed != len(df):
        raise ValueError(
            "ERREUR : le nombre total de lignes distribuées est incorrect."
        )

    # Vérifier que chaque hash appartient à un seul agent.
    unique_agent_per_group = (
        df.groupby("__group_hash")["__agent"]
        .nunique()
    )

    if (unique_agent_per_group > 1).any():
        raise ValueError(
            "ERREUR : certains groupes sont partagés entre agents."
        )

    report = pd.DataFrame(distribution_rows)

    report.to_csv(
        REPORT_DIR / "distribution_report.csv",
        index=False
    )

    print("\n" + "=" * 75)
    print("DISTRIBUTION TERMINEE AVEC SUCCES")
    print("=" * 75)

    print(f"Total original : {len(df):,}")
    print(f"Total distribué : {total_distributed:,}")
    print(f"Groupes uniques : {len(groups):,}")
    print("Lignes perdues : 0")
    print("Groupes partagés entre agents : 0")
    print("Labels contradictoires : 0")


if __name__ == "__main__":
    main()
