import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT_DIR / "results" / "cic_cleaned.csv"
OUTPUT_DIR = ROOT_DIR / "results" / "experiment_A" / "agents"

RANDOM_STATE = 42
LABEL_COLUMN = "Label"

AGENTS = ["Agent 1", "Agent 2", "Agent 3"]

TARGET_DISTRIBUTION = {
    "Agent 1": {
        "Benign": 279619,
        "FTP-BruteForce": 52429,
        "SSH-Bruteforce": 17476
    },
    "Agent 2": {
        "Benign": 271494,
        "FTP-BruteForce": 24423,
        "SSH-Bruteforce": 53606
    },
    "Agent 3": {
        "Benign": 116508,
        "FTP-BruteForce": 116508,
        "SSH-Bruteforce": 116507
    }
}


def main():

    print("=" * 75)
    print("EXPERIMENT A - DISTRIBUTION SANS DOUBLONS ENTRE AGENTS")
    print("=" * 75)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Dataset introuvable : {INPUT_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ========================================================
    # 1. CHARGEMENT
    # ========================================================

    print("\n[1] Chargement du dataset...")

    df = pd.read_csv(INPUT_FILE, low_memory=False)

    print(f"Lignes : {len(df):,}")
    print(f"Colonnes : {len(df.columns)}")

    if LABEL_COLUMN not in df.columns:
        raise ValueError("Colonne Label introuvable.")

    if df[LABEL_COLUMN].isna().any():
        raise ValueError("La colonne Label contient des valeurs manquantes.")

    expected_classes = set(
        TARGET_DISTRIBUTION[AGENTS[0]].keys()
    )

    actual_classes = set(df[LABEL_COLUMN].unique())

    if actual_classes != expected_classes:
        raise ValueError(
            f"Classes incorrectes.\n"
            f"Attendu : {expected_classes}\n"
            f"Trouvé : {actual_classes}"
        )

    for label in expected_classes:
        expected_total = sum(
            TARGET_DISTRIBUTION[a][label] for a in AGENTS
        )
        actual_total = int((df[LABEL_COLUMN] == label).sum())

        if expected_total != actual_total:
            raise ValueError(
                f"Nombre incorrect pour {label}: "
                f"{actual_total} au lieu de {expected_total}"
            )

    # ========================================================
    # 2. IDENTIFICATION DES GROUPES
    # ========================================================

    print("\n[2] Identification des doublons exacts...")
    print("Toutes les colonnes sont utilisées, Timestamp et Label inclus.")

    row_hashes = pd.util.hash_pandas_object(
        df,
        index=False
    ).astype("uint64")

    unique_hashes = int(row_hashes.nunique())
    unique_rows = int(df.drop_duplicates().shape[0])

    if unique_hashes != unique_rows:
        raise RuntimeError("Collision de hash détectée.")

    print(f"Lignes originales : {len(df):,}")
    print(f"Groupes uniques : {unique_hashes:,}")
    print(f"Occurrences supplémentaires : {len(df)-unique_hashes:,}")

    # Nom sans underscore pour éviter le problème itertuples()
    group_table = pd.DataFrame({
        "group_hash": row_hashes.to_numpy(),
        "label": df[LABEL_COLUMN].to_numpy()
    })

    group_table = (
        group_table
        .groupby(["label", "group_hash"], sort=False)
        .size()
        .reset_index(name="group_size")
    )

    print(f"Nombre total de groupes : {len(group_table):,}")

    # ========================================================
    # 3. DISTRIBUTION DES GROUPES
    # ========================================================

    print("\n[3] Distribution des groupes entre les agents...")

    rng = np.random.default_rng(RANDOM_STATE)

    group_to_agent = {}
    report_rows = []

    for label in sorted(expected_classes):

        print(f"\nClasse : {label}")

        class_groups = group_table[
            group_table["label"] == label
        ].copy()

        class_groups["random_value"] = rng.random(
            len(class_groups)
        )

        class_groups = class_groups.sort_values(
            ["group_size", "random_value"],
            ascending=[False, True],
            kind="stable"
        )

        targets = np.array([
            TARGET_DISTRIBUTION[a][label] for a in AGENTS
        ], dtype=np.int64)

        current_counts = np.zeros(3, dtype=np.int64)

        for row in class_groups.itertuples(index=False):

            group_hash = int(row.group_hash)
            group_size = int(row.group_size)

            deficits = (targets - current_counts) / targets

            selected_index = int(np.argmax(deficits))
            selected_agent = AGENTS[selected_index]

            group_to_agent[group_hash] = selected_agent

            current_counts[selected_index] += group_size

        # Calcul efficace des groupes affectés
        class_groups["assigned_agent"] = (
            class_groups["group_hash"].map(group_to_agent)
        )

        group_counts = (
            class_groups.groupby("assigned_agent")
            .agg(
                Groupes_affectes=("group_hash", "size"),
                Nombre_observations=("group_size", "sum")
            )
        )

        for i, agent in enumerate(AGENTS):

            target = int(targets[i])
            actual = int(current_counts[i])

            n_groups = int(
                group_counts.loc[agent, "Groupes_affectes"]
            ) if agent in group_counts.index else 0

            report_rows.append({
                "Agent": agent,
                "Classe": label,
                "Objectif_initial": target,
                "Nombre_reel": actual,
                "Difference": actual - target,
                "Groupes_affectes": n_groups
            })

            print(
                f"{agent}: {actual:,} observations | "
                f"Objectif: {target:,} | "
                f"Différence: {actual-target:+,} | "
                f"Groupes: {n_groups:,}"
            )

    # ========================================================
    # 4. AFFECTATION DES OBSERVATIONS
    # ========================================================

    print("\n[4] Affectation des observations...")

    agent_assignment = row_hashes.map(group_to_agent)

    if agent_assignment.isna().any():
        raise RuntimeError("Certaines observations ne sont pas affectées.")

    # ========================================================
    # 5. SAUVEGARDE
    # ========================================================

    print("\n[5] Sauvegarde des datasets...")

    total_distributed = 0

    for index, agent in enumerate(AGENTS, start=1):

        agent_df = df.loc[
            agent_assignment == agent
        ].copy()

        agent_df = agent_df.sample(
            frac=1,
            random_state=RANDOM_STATE
        ).reset_index(drop=True)

        output_file = OUTPUT_DIR / f"agent_{index}.csv"

        agent_df.to_csv(output_file, index=False)

        total_distributed += len(agent_df)

        print(
            f"{agent} : {len(agent_df):,} observations sauvegardées."
        )

        for label in sorted(expected_classes):
            count = int((agent_df[LABEL_COLUMN] == label).sum())
            print(f"   {label}: {count:,}")

        del agent_df

    # ========================================================
    # 6. VÉRIFICATION DES DOUBLONS ENTRE AGENTS
    # ========================================================

    print("\n[6] Vérification des doublons entre agents...")

    agent_hash_sets = {}

    for index, agent in enumerate(AGENTS, start=1):

        file_path = OUTPUT_DIR / f"agent_{index}.csv"

        check_df = pd.read_csv(file_path, low_memory=False)

        hashes = pd.util.hash_pandas_object(
            check_df,
            index=False
        ).astype("uint64")

        agent_hash_sets[agent] = set(hashes.unique())

        del check_df

    all_valid = True

    for i in range(len(AGENTS)):
        for j in range(i + 1, len(AGENTS)):

            a = AGENTS[i]
            b = AGENTS[j]

            common = agent_hash_sets[a] & agent_hash_sets[b]

            print(f"{a} vs {b}: {len(common):,} groupes communs")

            if len(common) > 0:
                all_valid = False

    if not all_valid:
        raise RuntimeError("Des doublons existent entre les agents.")

    # ========================================================
    # 7. VERIFICATION FINALE
    # ========================================================

    print("\n[7] Vérification de conservation des données...")

    if total_distributed != len(df):
        raise RuntimeError(
            f"Perte de données : {total_distributed} / {len(df)}"
        )

    # ========================================================
    # 8. RAPPORT
    # ========================================================

    report = pd.DataFrame(report_rows)

    report_file = (
        ROOT_DIR / "results" / "experiment_A"
        / "distribution_report.csv"
    )

    report.to_csv(report_file, index=False)

    print("\n" + "=" * 75)
    print("DISTRIBUTION TERMINEE AVEC SUCCES")
    print("=" * 75)

    print(f"Dataset original : {len(df):,}")
    print(f"Total distribué : {total_distributed:,}")
    print(f"Groupes uniques : {unique_hashes:,}")
    print("Doublons entre agents : 0")
    print("Observations perdues : 0")

    print(f"\nDossier : {OUTPUT_DIR}")
    print(f"Rapport : {report_file}")


if __name__ == "__main__":
    main()
