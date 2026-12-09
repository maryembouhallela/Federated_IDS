
from pathlib import Path
import re

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# Chemins
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = ROOT / "results" / "experiment_B"
FED_DIR = RESULTS_DIR / "federated"
FIG_DIR = RESULTS_DIR / "figures"

FIG_DIR.mkdir(parents=True, exist_ok=True)

ROUND_FILE = FED_DIR / "round_metrics.csv"
FINAL_FILE = FED_DIR / "final_results.csv"


# --------------------------------------------------
# Fonctions utilitaires
# --------------------------------------------------

def normalize_name(name):
    """Normalise les noms de colonnes pour faciliter leur détection."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_column(df, candidates):
    """Recherche une colonne parmi plusieurs noms possibles."""
    columns = {
        normalize_name(col): col
        for col in df.columns
    }

    for candidate in candidates:
        key = normalize_name(candidate)
        if key in columns:
            return columns[key]

    return None


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(
        FIG_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print(f"Figure créée : {filename}")


# --------------------------------------------------
# 1. Chargement des résultats
# --------------------------------------------------

if not ROUND_FILE.exists():
    raise FileNotFoundError(ROUND_FILE)

rounds = pd.read_csv(ROUND_FILE)

print("\nColonnes de round_metrics.csv :")
print(rounds.columns.tolist())

round_col = find_column(rounds, ["Round"])
agent_col = find_column(rounds, ["Agent", "Client"])

if round_col is None or agent_col is None:
    raise ValueError("Colonnes Round ou Agent introuvables.")


# --------------------------------------------------
# 2. Courbe Accuracy par agent
# --------------------------------------------------

accuracy_col = find_column(
    rounds,
    ["Accuracy", "Acc"]
)

if accuracy_col is not None:
    plt.figure(figsize=(8, 5))

    for agent, data in rounds.groupby(agent_col):
        data = data.sort_values(round_col)

        plt.plot(
            data[round_col],
            data[accuracy_col] * 100,
            marker="o",
            linewidth=2,
            label=f"Agent {agent}"
        )

    plt.xlabel("Round")
    plt.ylabel("Accuracy (%)")
    plt.title("Évolution de l'Accuracy par agent")
    plt.xticks(sorted(rounds[round_col].unique()))
    plt.grid(True, alpha=0.3)
    plt.legend()

    save_figure("accuracy_by_round.png")


# --------------------------------------------------
# 3. Courbe Macro F1 par agent
# --------------------------------------------------

f1_col = find_column(
    rounds,
    ["F1_Macro", "Macro_F1", "F1-Score_Macro", "F1"]
)

if f1_col is not None:
    plt.figure(figsize=(8, 5))

    for agent, data in rounds.groupby(agent_col):
        data = data.sort_values(round_col)

        plt.plot(
            data[round_col],
            data[f1_col] * 100,
            marker="s",
            linewidth=2,
            label=f"Agent {agent}"
        )

    plt.xlabel("Round")
    plt.ylabel("Macro F1-score (%)")
    plt.title("Évolution du Macro F1-score par agent")
    plt.xticks(sorted(rounds[round_col].unique()))
    plt.grid(True, alpha=0.3)
    plt.legend()

    save_figure("macro_f1_by_round.png")
else:
    print("Macro F1 non trouvé dans round_metrics.csv.")


# --------------------------------------------------
# 4. Courbe Loss, uniquement si disponible
# --------------------------------------------------

loss_col = find_column(
    rounds,
    ["Loss", "Train_Loss", "Global_Loss", "Local_Loss"]
)

if loss_col is not None:
    plt.figure(figsize=(8, 5))

    for agent, data in rounds.groupby(agent_col):
        data = data.sort_values(round_col)

        plt.plot(
            data[round_col],
            data[loss_col],
            marker="o",
            linewidth=2,
            label=f"Agent {agent}"
        )

    plt.xlabel("Round")
    plt.ylabel("Loss")
    plt.title("Évolution de la Loss par agent")
    plt.xticks(sorted(rounds[round_col].unique()))
    plt.grid(True, alpha=0.3)
    plt.legend()

    save_figure("loss_by_round.png")
else:
    print("Aucune Loss par round disponible : courbe ignorée.")


# --------------------------------------------------
# 5. Comparaison des métriques finales
# --------------------------------------------------

if FINAL_FILE.exists():
    final = pd.read_csv(FINAL_FILE)

    print("\nColonnes de final_results.csv :")
    print(final.columns.tolist())

    final_agent = find_column(
        final, ["Agent", "Client"]
    )

    metrics = {
        "Accuracy": find_column(final, ["Accuracy"]),
        "Precision": find_column(
            final, ["Precision_Macro", "Macro_Precision"]
        ),
        "Recall": find_column(
            final, ["Recall_Macro", "Macro_Recall"]
        ),
        "Macro F1": find_column(
            final, ["F1_Macro", "Macro_F1", "F1"]
        )
    }

    metrics = {
        name: col
        for name, col in metrics.items()
        if col is not None
    }

    if final_agent is not None and metrics:
        plt.figure(figsize=(9, 5))

        x = range(len(final))
        width = 0.8 / len(metrics)

        for i, (name, col) in enumerate(metrics.items()):
            values = final[col] * 100

            positions = [
                value + i * width
                for value in x
            ]

            plt.bar(
                positions,
                values,
                width=width,
                label=name
            )

        centers = [
            value + width * (len(metrics) - 1) / 2
            for value in x
        ]

        plt.xticks(
            centers,
            [f"Agent {a}" for a in final[final_agent]]
        )

        plt.ylabel("Score (%)")
        plt.ylim(0, 105)
        plt.title("Comparaison des performances finales")
        plt.legend()
        plt.grid(axis="y", alpha=0.3)

        save_figure("final_metrics_comparison.png")


print("\nGénération des figures terminée.")
print(f"Résultats enregistrés dans : {FIG_DIR}")
