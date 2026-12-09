
from pathlib import Path

import pandas as pd
import numpy as np


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42

# Racine du projet Federated_IDS
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "results" / "cic_cleaned.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "agents"

LABEL_COLUMN = "Label"

# Répartition exacte des classes
AGENT_DISTRIBUTION = {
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


# ============================================================
# 2. CHARGEMENT DU DATASET
# ============================================================

def load_dataset():

    print("\n" + "=" * 65)
    print("PHASE 1 : CHARGEMENT DU DATASET")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    # Identifier automatiquement la colonne Label
    matching_columns = [
        col for col in df.columns
        if col.strip().lower() == "label"
    ]

    if not matching_columns:
        raise ValueError(
            "La colonne Label est introuvable dans le dataset."
        )

    label_column = matching_columns[0]

    if label_column != LABEL_COLUMN:
        df.rename(
            columns={label_column: LABEL_COLUMN},
            inplace=True
        )

    print(f"Nombre de lignes : {len(df):,}")
    print(f"Nombre de colonnes : {len(df.columns)}")

    print("\nDistribution initiale :")
    print(df[LABEL_COLUMN].value_counts())

    return df


# ============================================================
# 3. VERIFICATION DES QUANTITES DISPONIBLES
# ============================================================

def verify_available_data(df):

    print("\n" + "=" * 65)
    print("PHASE 2 : VERIFICATION DES DONNEES")
    print("=" * 65)

    expected_classes = {
        "Benign",
        "FTP-BruteForce",
        "SSH-Bruteforce"
    }

    actual_classes = set(df[LABEL_COLUMN].dropna().unique())

    if actual_classes != expected_classes:
        raise ValueError(
            f"Classes inattendues.\n"
            f"Classes attendues : {expected_classes}\n"
            f"Classes trouvées : {actual_classes}"
        )

    available_counts = df[LABEL_COLUMN].value_counts().to_dict()

    required_counts = {}

    for agent_data in AGENT_DISTRIBUTION.values():
        for class_name, count in agent_data.items():
            required_counts[class_name] = (
                required_counts.get(class_name, 0) + count
            )

    for class_name in expected_classes:

        available = int(available_counts.get(class_name, 0))
        required = int(required_counts.get(class_name, 0))

        print(
            f"{class_name}: "
            f"{required:,} nécessaires / {available:,} disponibles"
        )

        if required > available:
            raise ValueError(
                f"Pas assez de données pour la classe {class_name}."
            )

        if required != available:
            raise ValueError(
                f"Toutes les données de {class_name} ne sont pas "
                f"attribuées. Vérifie la configuration."
            )

    print("\nVérification réussie : toutes les données seront utilisées.")


# ============================================================
# 4. DISTRIBUTION DES DONNEES
# ============================================================

def distribute_data(df):

    print("\n" + "=" * 65)
    print("PHASE 3 : DISTRIBUTION ENTRE LES AGENTS")
    print("=" * 65)

    rng = np.random.default_rng(RANDOM_STATE)

    # Identifiant temporaire pour vérifier que chaque observation
    # est attribuée à un seul agent.
    working_df = df.copy()
    working_df["_original_row_id"] = np.arange(len(working_df))

    agent_datasets = {
        agent_name: []
        for agent_name in AGENT_DISTRIBUTION
    }

    # Distribuer séparément les données de chaque classe
    for class_name in AGENT_DISTRIBUTION["Agent 1"]:

        class_df = working_df[
            working_df[LABEL_COLUMN] == class_name
        ].copy()

        # Mélange aléatoire reproductible
        class_df = class_df.iloc[
            rng.permutation(len(class_df))
        ].reset_index(drop=True)

        start = 0

        for agent_name, distribution in AGENT_DISTRIBUTION.items():

            number_of_rows = distribution[class_name]
            end = start + number_of_rows

            selected_data = class_df.iloc[start:end].copy()

            agent_datasets[agent_name].append(selected_data)

            start = end

        if start != len(class_df):
            raise RuntimeError(
                f"Erreur de distribution pour la classe {class_name}."
            )

    # Combiner les classes pour chaque agent
    final_agents = {}

    for agent_name, class_parts in agent_datasets.items():

        agent_df = pd.concat(
            class_parts,
            ignore_index=True
        )

        # Mélanger les lignes pour éviter un classement par classe
        agent_df = agent_df.sample(
            frac=1,
            random_state=RANDOM_STATE
        ).reset_index(drop=True)

        final_agents[agent_name] = agent_df

    print("Distribution terminée.")

    return final_agents


# ============================================================
# 5. VERIFICATION DE LA DISTRIBUTION
# ============================================================

def verify_distribution(df, agent_datasets):

    print("\n" + "=" * 65)
    print("PHASE 4 : VERIFICATION DE LA DISTRIBUTION")
    print("=" * 65)

    original_ids = set(df.index)

    distributed_ids = []

    for agent_name, agent_df in agent_datasets.items():

        expected_total = sum(
            AGENT_DISTRIBUTION[agent_name].values()
        )

        if len(agent_df) != expected_total:
            raise RuntimeError(
                f"Nombre de lignes incorrect pour {agent_name}."
            )

        for class_name, expected_count in (
            AGENT_DISTRIBUTION[agent_name].items()
        ):

            actual_count = int(
                (agent_df[LABEL_COLUMN] == class_name).sum()
            )

            if actual_count != expected_count:
                raise RuntimeError(
                    f"Erreur pour {agent_name}, classe {class_name} : "
                    f"{actual_count} au lieu de {expected_count}."
                )

        distributed_ids.extend(
            agent_df["_original_row_id"].tolist()
        )

        print(
            f"{agent_name} : {len(agent_df):,} lignes - OK"
        )

    # Vérifier qu'aucune observation n'a été perdue ou répétée
    if len(distributed_ids) != len(original_ids):
        raise RuntimeError(
            "Le nombre total de lignes distribuées est incorrect."
        )

    if len(set(distributed_ids)) != len(distributed_ids):
        raise RuntimeError(
            "Une observation a été attribuée à plusieurs agents."
        )

    if set(distributed_ids) != original_ids:
        raise RuntimeError(
            "Certaines observations sont perdues ou manquantes."
        )

    print("\nToutes les vérifications sont réussies.")


# ============================================================
# 6. SAUVEGARDE DES DATASETS
# ============================================================

def save_agents(agent_datasets):

    print("\n" + "=" * 65)
    print("PHASE 5 : SAUVEGARDE DES DATASETS")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_rows = []

    for agent_name, agent_df in agent_datasets.items():

        # Supprimer uniquement l'identifiant temporaire
        output_df = agent_df.drop(
            columns=["_original_row_id"]
        )

        agent_number = agent_name.split()[-1]

        output_file = OUTPUT_DIR / f"agent_{agent_number}.csv"

        output_df.to_csv(
            output_file,
            index=False
        )

        print(f"{agent_name} sauvegardé : {output_file}")

        total = len(output_df)

        for class_name in AGENT_DISTRIBUTION[agent_name]:

            count = int(
                (output_df[LABEL_COLUMN] == class_name).sum()
            )

            percentage = (count / total) * 100

            report_rows.append({
                "Agent": agent_name,
                "Class": class_name,
                "Count": count,
                "Percentage": round(percentage, 2),
                "Total": total
            })

    # Rapport global de distribution
    report_df = pd.DataFrame(report_rows)

    report_file = OUTPUT_DIR / "distribution_report.csv"

    report_df.to_csv(
        report_file,
        index=False
    )

    print(f"\nRapport sauvegardé : {report_file}")

    return report_df


# ============================================================
# 7. AFFICHAGE DU RAPPORT FINAL
# ============================================================

def display_report(report_df):

    print("\n" + "=" * 65)
    print("RAPPORT FINAL DE DISTRIBUTION")
    print("=" * 65)

    for agent_name in AGENT_DISTRIBUTION:

        agent_report = report_df[
            report_df["Agent"] == agent_name
        ]

        total = int(agent_report["Total"].iloc[0])

        print(f"\n{agent_name} - {total:,} lignes")

        for _, row in agent_report.iterrows():

            print(
                f"  {row['Class']:<20} "
                f"{row['Count']:>10,} "
                f"({row['Percentage']} %)"
            )

    print("\n" + "=" * 65)
    print("DISTRIBUTION TERMINEE AVEC SUCCES")
    print("=" * 65)


# ============================================================
# 8. PROGRAMME PRINCIPAL
# ============================================================

def main():

    df = load_dataset()

    verify_available_data(df)

    agent_datasets = distribute_data(df)

    verify_distribution(df, agent_datasets)

    report_df = save_agents(agent_datasets)

    display_report(report_df)


if __name__ == "__main__":
    main()
