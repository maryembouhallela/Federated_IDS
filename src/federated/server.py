
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .model import (
    create_model,
    clone_state_dict,
    create_zero_control
)

from .client import FederatedClient


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    BASE_DIR
    / "results"
    / "experiment_B"
    / "preprocessed"
)

OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / "experiment_B"
    / "federated"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

LABEL_COLUMN = "Label"

LABEL_MAPPING = {
    "Benign": 0,
    "FTP-BruteForce": 1,
    "SSH-Bruteforce": 2
}

CLASS_NAMES = [
    "Benign",
    "FTP-BruteForce",
    "SSH-Bruteforce"
]

INPUT_SIZE = 66
NUM_CLASSES = 3

BATCH_SIZE = 512
LOCAL_EPOCHS = 2
LEARNING_RATE = 0.01
NUM_ROUNDS = 10
NUM_CLIENTS = 3

DEVICE = torch.device("cpu")


# ============================================================
# CHARGEMENT DES DONNEES
# ============================================================

def load_agent_data(agent_number):

    agent_dir = DATA_DIR / f"agent_{agent_number}"

    train_path = agent_dir / "train_final.csv"
    test_path = agent_dir / "test.csv"

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not test_path.exists():
        raise FileNotFoundError(test_path)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    if LABEL_COLUMN not in train_df.columns:
        raise ValueError(
            f"Colonne {LABEL_COLUMN} absente du train "
            f"Agent {agent_number}"
        )

    if LABEL_COLUMN not in test_df.columns:
        raise ValueError(
            f"Colonne {LABEL_COLUMN} absente du test "
            f"Agent {agent_number}"
        )

    feature_columns = [
        column
        for column in train_df.columns
        if column != LABEL_COLUMN
    ]

    test_features = [
        column
        for column in test_df.columns
        if column != LABEL_COLUMN
    ]

    if feature_columns != test_features:
        raise ValueError(
            f"Les colonnes train/test ne correspondent pas "
            f"pour Agent {agent_number}"
        )

    if len(feature_columns) != INPUT_SIZE:
        raise ValueError(
            f"Agent {agent_number}: {len(feature_columns)} "
            f"features au lieu de {INPUT_SIZE}"
        )

    X_train = train_df[feature_columns].to_numpy(
        dtype=np.float32
    )

    X_test = test_df[feature_columns].to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(X_train).all():
        raise ValueError(
            f"Valeurs NaN ou infinies dans le train "
            f"de l'Agent {agent_number}"
        )

    if not np.isfinite(X_test).all():
        raise ValueError(
            f"Valeurs NaN ou infinies dans le test "
            f"de l'Agent {agent_number}"
        )

    train_labels = (
        train_df[LABEL_COLUMN]
        .astype(str)
        .str.strip()
    )

    test_labels = (
        test_df[LABEL_COLUMN]
        .astype(str)
        .str.strip()
    )

    unknown_train = (
        set(train_labels.unique())
        - set(LABEL_MAPPING)
    )

    unknown_test = (
        set(test_labels.unique())
        - set(LABEL_MAPPING)
    )

    if unknown_train or unknown_test:
        raise ValueError(
            f"Labels inconnus Agent {agent_number}: "
            f"{unknown_train | unknown_test}"
        )

    y_train = train_labels.map(
        LABEL_MAPPING
    ).to_numpy(dtype=np.int64)

    y_test = test_labels.map(
        LABEL_MAPPING
    ).to_numpy(dtype=np.int64)

    print(f"\nAgent {agent_number}")
    print(f"Train : {len(X_train):,} observations")
    print(f"Test  : {len(X_test):,} observations")
    print(f"Features : {len(feature_columns)}")

    print("Distribution du train :")
    print(train_labels.value_counts().to_dict())

    print("Distribution du test :")
    print(test_labels.value_counts().to_dict())

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "feature_columns": feature_columns
    }


# ============================================================
# EVALUATION DU MODELE GLOBAL
# ============================================================

def evaluate_model(model, X_test, y_test):

    model.eval()

    X_tensor = torch.tensor(
        X_test,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y_test,
        dtype=torch.long
    )

    dataset = TensorDataset(
        X_tensor,
        y_tensor
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(DEVICE)

            outputs = model(X_batch)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                y_batch.numpy()
            )

    all_labels = np.asarray(all_labels)
    all_predictions = np.asarray(all_predictions)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "macro_f1": macro_f1,
        "y_true": all_labels,
        "y_pred": all_predictions
    }


# ============================================================
# MATRICE DE CONFUSION
# ============================================================

def save_confusion_matrix(
    y_true,
    y_pred,
    agent_number
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASS_NAMES
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title(
        f"Agent {agent_number} - Confusion Matrix"
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / f"agent_{agent_number}_confusion_matrix.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"Matrice sauvegardée : {output_path.name}"
    )


# ============================================================
# ALGORITHME SCAFFOLD
# ============================================================

def run_federated_learning():

    torch.manual_seed(42)
    np.random.seed(42)

    torch.set_num_threads(4)

    print("\n" + "=" * 70)
    print("FEDERATED LEARNING - SCAFFOLD")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Chargement des données
    # --------------------------------------------------------

    agent_data = {}

    for agent_number in range(
        1,
        NUM_CLIENTS + 1
    ):

        agent_data[agent_number] = load_agent_data(
            agent_number
        )

    reference_columns = (
        agent_data[1]["feature_columns"]
    )

    for agent_number in range(2, NUM_CLIENTS + 1):

        if (
            agent_data[agent_number]["feature_columns"]
            != reference_columns
        ):
            raise ValueError(
                "Les trois agents doivent avoir "
                "les mêmes features."
            )

    # --------------------------------------------------------
    # 2. Initialisation des clients
    # --------------------------------------------------------

    clients = []

    for agent_number in range(
        1,
        NUM_CLIENTS + 1
    ):

        data = agent_data[agent_number]

        client = FederatedClient(
            client_id=agent_number,
            X_train=data["X_train"],
            y_train=data["y_train"],
            input_size=INPUT_SIZE,
            batch_size=BATCH_SIZE,
            local_epochs=LOCAL_EPOCHS,
            learning_rate=LEARNING_RATE
        )

        clients.append(client)

    # --------------------------------------------------------
    # 3. Initialisation du modèle global
    # --------------------------------------------------------

    global_model = create_model(
        input_size=INPUT_SIZE,
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    global_state = clone_state_dict(
        global_model.state_dict()
    )

    
    # --------------------------------------------------------
    # 3. Initialisation du modèle global
    # --------------------------------------------------------

    global_model = create_model(
        input_size=INPUT_SIZE,
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    global_state = clone_state_dict(
        global_model.state_dict()
    )

    global_control = create_zero_control(
        global_model
    )

    # Initialisation des contrôles locaux SCAFFOLD
    for client in clients:

        client.control_local = {
            name: torch.zeros_like(value)
            for name, value in global_control.items()
        }

    metrics_history = []

    # --------------------------------------------------------
    # 4. Boucles fédérées
    # --------------------------------------------------------

    for round_number in range(
        1,
        NUM_ROUNDS + 1
    ):

        print("\n" + "=" * 70)
        print(
            f"ROUND {round_number}/{NUM_ROUNDS}"
        )
        print("=" * 70)

        local_results = []

        # Sauvegarde des anciens contrôles locaux
        old_controls = []

        for client in clients:

            old_control = {
                name: value.detach().clone()
                for name, value in client.control_local.items()
            }

            old_controls.append(old_control)

        # ----------------------------------------------------
        # 4.1 Entraînement local
        # ----------------------------------------------------

        for client in clients:

            print(
                f"\nEntraînement Agent {client.client_id}..."
            )

            result = client.train(
                global_state=global_state,
                global_control=global_control,
                round_number=round_number
            )

            local_results.append(result)

            print(
                f"Loss locale : {result['train_loss']:.6f}"
            )

            print(
                f"Accuracy locale : "
                f"{result['train_accuracy'] * 100:.2f}%"
            )

        # ----------------------------------------------------
        # 4.2 Agrégation du modèle global
        # ----------------------------------------------------
        # Les trois agents possèdent le même nombre
        # d'observations d'entraînement.
        # On conserve donc la moyenne simple des deltas.
        # ----------------------------------------------------

        new_global_state = {}

        for name in global_state:

            average_delta = torch.stack([
                result["model_state"][name]
                - global_state[name]
                for result in local_results
            ]).mean(dim=0)

            new_global_state[name] = (
                global_state[name]
                + average_delta
            ).detach().clone()

        global_state = new_global_state

        # ----------------------------------------------------
        # 4.3 Mise à jour du contrôle global SCAFFOLD
        # ----------------------------------------------------

        new_global_control = {}

        for name in global_control:

            average_control_delta = torch.stack([
                client.control_local[name]
                - old_controls[index][name]
                for index, client in enumerate(clients)
            ]).mean(dim=0)

            new_global_control[name] = (
                global_control[name]
                + average_control_delta
            ).detach().clone()

        global_control = new_global_control

        # ----------------------------------------------------
        # 4.4 Évaluation du modèle global
        # ----------------------------------------------------

        global_model.load_state_dict(global_state)
        global_model.eval()

        print("\n--- Evaluation du modèle global ---")

        for agent_number in range(
            1,
            NUM_CLIENTS + 1
        ):

            data = agent_data[agent_number]

            evaluation = evaluate_model(
                global_model,
                data["X_test"],
                data["y_test"]
            )

            row = {
                "Round": round_number,
                "Agent": agent_number,
                "Accuracy": evaluation["accuracy"],
                "Precision_Macro": evaluation["precision"],
                "Recall_Macro": evaluation["recall"],
                "Macro_F1": evaluation["macro_f1"]
            }

            metrics_history.append(row)

            print(f"\nAgent {agent_number}:")
            print(
                f"Accuracy  : "
                f"{evaluation['accuracy'] * 100:.4f}%"
            )
            print(
                f"Precision : "
                f"{evaluation['precision'] * 100:.4f}%"
            )
            print(
                f"Recall    : "
                f"{evaluation['recall'] * 100:.4f}%"
            )
            print(
                f"Macro F1  : "
                f"{evaluation['macro_f1'] * 100:.4f}%"
            )

    # ========================================================
    # 5. EVALUATION FINALE
    # ========================================================

    print("\n" + "=" * 70)
    print("EVALUATION FINALE")
    print("=" * 70)

    global_model.load_state_dict(global_state)
    global_model.eval()

    final_results = []

    for agent_number in range(
        1,
        NUM_CLIENTS + 1
    ):

        data = agent_data[agent_number]

        evaluation = evaluate_model(
            global_model,
            data["X_test"],
            data["y_test"]
        )

        final_results.append({
            "Agent": agent_number,
            "Accuracy": evaluation["accuracy"],
            "Precision_Macro": evaluation["precision"],
            "Recall_Macro": evaluation["recall"],
            "Macro_F1": evaluation["macro_f1"]
        })

        # Rapport de classification
        report = classification_report(
            evaluation["y_true"],
            evaluation["y_pred"],
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            zero_division=0
        )

        report_path = (
            OUTPUT_DIR
            / f"agent_{agent_number}_classification_report.txt"
        )

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(report)

        # Matrice de confusion
        save_confusion_matrix(
            evaluation["y_true"],
            evaluation["y_pred"],
            agent_number
        )

    # --------------------------------------------------------
    # 6. Sauvegarde des métriques
    # --------------------------------------------------------

    metrics_df = pd.DataFrame(metrics_history)

    metrics_df.to_csv(
        OUTPUT_DIR / "round_metrics.csv",
        index=False
    )

    final_df = pd.DataFrame(final_results)

    final_df.to_csv(
        OUTPUT_DIR / "final_results.csv",
        index=False
    )

    # --------------------------------------------------------
    # 7. Sauvegarde du modèle global
    # --------------------------------------------------------

    torch.save(
        {
            "model_state_dict": global_state,
            "global_control": global_control,
            "feature_columns": reference_columns,
            "label_mapping": LABEL_MAPPING,
            "input_size": INPUT_SIZE,
            "num_classes": NUM_CLASSES,
            "rounds": NUM_ROUNDS,
            "algorithm": "SCAFFOLD"
        },
        OUTPUT_DIR / "global_model.pt"
    )

    # --------------------------------------------------------
    # 8. Résultats finaux
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("RESULTATS FINAUX")
    print("=" * 70)

    print(
        final_df.to_string(index=False)
    )

    print("\nFichiers sauvegardés dans :")
    print(OUTPUT_DIR)

    print(
        "\nEntraînement SCAFFOLD terminé avec succès !"
    )


if __name__ == "__main__":
    run_federated_learning()
