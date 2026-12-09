
import pandas as pd
from pathlib import Path
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]
PREPROCESSED_DIR = BASE_DIR / "results" / "preprocessed"

TARGET_COUNT = 93206

LABEL_COLUMN = "Label"

CLASS_NAMES = [
    "Benign",
    "FTP-BruteForce",
    "SSH-Bruteforce"
]

RANDOM_STATE = 42

# ============================================================
# FONCTION D'EQUILIBRAGE
# ============================================================

def rebalance_agent(agent_number):

    agent_dir = PREPROCESSED_DIR / f"agent_{agent_number}"

    input_file = agent_dir / "train.csv"
    output_file = agent_dir / "train_final.csv"

    print("\n" + "=" * 65)
    print(f"AGENT {agent_number}")
    print("=" * 65)

    # Charger les données d'entraînement originales
    df = pd.read_csv(input_file)

    if LABEL_COLUMN not in df.columns:
        raise ValueError(
            f"Colonne '{LABEL_COLUMN}' introuvable dans {input_file}"
        )

    X = df.drop(columns=[LABEL_COLUMN])
    y = df[LABEL_COLUMN]

    print("\nAvant équilibrage :")
    print(y.value_counts().reindex(CLASS_NAMES, fill_value=0))

    # 1. Random Undersampling :
    # Réduire uniquement Benign à 93 206 exemples
    undersampler = RandomUnderSampler(
        sampling_strategy={"Benign": TARGET_COUNT},
        random_state=RANDOM_STATE
    )

    X_under, y_under = undersampler.fit_resample(X, y)

    print("\nAprès réduction de Benign :")
    print(y_under.value_counts().reindex(CLASS_NAMES, fill_value=0))

    # 2. Random Oversampling :
    # Augmenter FTP et SSH à 93 206 exemples
    oversampler = RandomOverSampler(
        sampling_strategy={
            "FTP-BruteForce": TARGET_COUNT,
            "SSH-Bruteforce": TARGET_COUNT
        },
        random_state=RANDOM_STATE
    )

    X_final, y_final = oversampler.fit_resample(
        X_under, y_under
    )

    # Reconstruire le DataFrame
    final_df = pd.DataFrame(
        X_final,
        columns=X.columns
    )

    final_df[LABEL_COLUMN] = y_final

    # Mélanger les lignes
    final_df = final_df.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    # Vérification
    final_counts = final_df[LABEL_COLUMN].value_counts()

    expected_total = TARGET_COUNT * 3

    assert len(final_df) == expected_total
    assert all(
        final_counts.get(class_name, 0) == TARGET_COUNT
        for class_name in CLASS_NAMES
    )

    # Sauvegarder
    final_df.to_csv(output_file, index=False)

    print("\nAprès équilibrage final :")
    print(final_counts.reindex(CLASS_NAMES))
    print(f"\nTotal final : {len(final_df):,}")
    print(f"Fichier sauvegardé : {output_file}")


# ============================================================
# AGENTS 1 ET 2 : REDUCTION + AUGMENTATION
# ============================================================

rebalance_agent(1)
rebalance_agent(2)


# ============================================================
# AGENT 3 : AUCUNE MODIFICATION
# ============================================================

agent_3_dir = PREPROCESSED_DIR / "agent_3"

agent_3_train = pd.read_csv(agent_3_dir / "train.csv")

agent_3_output = agent_3_dir / "train_final.csv"

agent_3_train.to_csv(agent_3_output, index=False)

print("\n" + "=" * 65)
print("AGENT 3 : CONSERVE SES DONNEES ORIGINALES")
print("=" * 65)

print(
    agent_3_train[LABEL_COLUMN]
    .value_counts()
    .reindex(CLASS_NAMES, fill_value=0)
)

print(f"Total : {len(agent_3_train):,}")
print(f"Fichier sauvegardé : {agent_3_output}")


# ============================================================
# RAPPORT GLOBAL
# ============================================================

print("\n" + "=" * 65)
print("RESULTAT FINAL DES TROIS AGENTS")
print("=" * 65)

for agent_number in [1, 2, 3]:

    file_path = (
        PREPROCESSED_DIR
        / f"agent_{agent_number}"
        / "train_final.csv"
    )

    data = pd.read_csv(file_path)

    print(f"\nAgent {agent_number}")
    print(data[LABEL_COLUMN].value_counts().reindex(
        CLASS_NAMES, fill_value=0
    ))
    print(f"Total : {len(data):,}")

print("\nEquilibrage termine avec succes !")
