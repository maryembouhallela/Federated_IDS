
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import RandomOverSampler


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "results" / "agents"
OUTPUT_DIR = PROJECT_ROOT / "results" / "preprocessed"

LABEL_COLUMN = "Label"

AGENTS = ["agent_1", "agent_2", "agent_3"]

EXPECTED_CLASSES = [
    "Benign",
    "FTP-BruteForce",
    "SSH-Bruteforce"
]


# ============================================================
# 2. CHARGEMENT DES DONNEES
# ============================================================

def load_agent_data(agent_name):

    print("\n" + "=" * 70)
    print(f"CHARGEMENT : {agent_name.upper()}")
    print("=" * 70)

    input_file = INPUT_DIR / f"{agent_name}.csv"

    if not input_file.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {input_file}"
        )

    df = pd.read_csv(input_file)

    if LABEL_COLUMN not in df.columns:
        raise ValueError(
            f"Colonne {LABEL_COLUMN} introuvable dans {agent_name}."
        )

    if df[LABEL_COLUMN].isna().any():
        raise ValueError(
            f"Des labels manquants existent dans {agent_name}."
        )

    actual_classes = set(df[LABEL_COLUMN].unique())

    if actual_classes != set(EXPECTED_CLASSES):
        raise ValueError(
            f"Classes inattendues dans {agent_name} : "
            f"{actual_classes}"
        )

    print(f"Nombre de lignes : {len(df):,}")
    print(f"Nombre de colonnes : {len(df.columns)}")

    print("\nDistribution initiale :")
    print(df[LABEL_COLUMN].value_counts())

    return df


# ============================================================
# 3. SEPARATION DES FEATURES ET DU LABEL
# ============================================================


def separate_features_and_labels(df):

    X = df.drop(columns=[LABEL_COLUMN]).copy()
    y = df[LABEL_COLUMN].copy()

    print("\nVérification et conversion des caractéristiques...")

    # Détection automatique des colonnes de type date/heure
    date_columns = []

    for column in X.columns:

        if (
            pd.api.types.is_object_dtype(X[column])
            or pd.api.types.is_string_dtype(X[column])
        ):

            converted_dates = pd.to_datetime(
                X[column],
                format="%d/%m/%Y %H:%M:%S",
                errors="coerce"
            )

            # Si toutes les valeurs non manquantes sont des dates
            non_missing = X[column].notna()

            if (
                non_missing.any()
                and converted_dates[non_missing].notna().all()
            ):

                date_columns.append(column)

                # Extraction de caractéristiques temporelles
                X[f"{column}_hour"] = converted_dates.dt.hour
                X[f"{column}_day"] = converted_dates.dt.day
                X[f"{column}_month"] = converted_dates.dt.month
                X[f"{column}_weekday"] = converted_dates.dt.dayofweek

    # Suppression des colonnes de dates originales
    if date_columns:

        print("\nColonnes de dates détectées :")

        for column in date_columns:
            print(f"  - {column}")

        X.drop(columns=date_columns, inplace=True)

    # Conversion des autres colonnes en numérique
    for column in X.columns:

        X[column] = pd.to_numeric(
            X[column],
            errors="raise"
        )

    # Vérification des valeurs infinies
    if np.isinf(X.to_numpy(dtype=np.float64)).any():

        raise ValueError(
            "Des valeurs infinies sont présentes dans les caractéristiques."
        )

    print(f"\nNombre final de caractéristiques : {len(X.columns)}")

    return X, y

    X = df.drop(columns=[LABEL_COLUMN]).copy()
    y = df[LABEL_COLUMN].copy()

    # Toutes les caractéristiques doivent être numériques
    for column in X.columns:

        X[column] = pd.to_numeric(
            X[column],
            errors="raise"
        )

    # Vérifier les valeurs infinies
    if np.isinf(X.to_numpy(dtype=np.float64)).any():
        raise ValueError(
            "Des valeurs infinies sont présentes. "
            "Vérifier le dataset nettoyé."
        )

    return X, y


# ============================================================
# 4. SPLIT LOCAL : 80% TRAIN / 20% TEST
# ============================================================

def split_agent_data(X, y):

    print("\n" + "-" * 70)
    print("SPLIT LOCAL : 80% TRAIN / 20% TEST")
    print("-" * 70)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(f"Train : {len(X_train):,} lignes")
    print(f"Test  : {len(X_test):,} lignes")

    print("\nDistribution du Train avant équilibrage :")
    print(y_train.value_counts())

    print("\nDistribution du Test :")
    print(y_test.value_counts())

    return X_train, X_test, y_train, y_test


# ============================================================
# 5. IMPUTATION DES VALEURS MANQUANTES
# ============================================================

def impute_missing_values(X_train, X_test):

    print("\n" + "-" * 70)
    print("IMPUTATION DES VALEURS MANQUANTES")
    print("-" * 70)

    missing_before = int(X_train.isna().sum().sum())

    print(
        f"Valeurs manquantes dans Train avant imputation : "
        f"{missing_before:,}"
    )

    # L'imputeur apprend uniquement sur le Train
    imputer = SimpleImputer(strategy="median")

    X_train_imputed = imputer.fit_transform(X_train)

    # Le Test utilise les médianes apprises sur le Train
    X_test_imputed = imputer.transform(X_test)

    X_train_imputed = pd.DataFrame(
        X_train_imputed,
        columns=X_train.columns,
        index=X_train.index
    )

    X_test_imputed = pd.DataFrame(
        X_test_imputed,
        columns=X_test.columns,
        index=X_test.index
    )

    if X_train_imputed.isna().any().any():
        raise ValueError(
            "Des NaN subsistent dans le Train après imputation."
        )

    if X_test_imputed.isna().any().any():
        raise ValueError(
            "Des NaN subsistent dans le Test après imputation."
        )

    print("Imputation terminée.")
    print("Stratégie : médiane.")
    print("Aucune information du Test utilisée pour apprendre l'imputeur.")

    return X_train_imputed, X_test_imputed, imputer


# ============================================================
# 6. NORMALISATION DES DONNEES
# ============================================================

def scale_features(X_train, X_test):

    print("\n" + "-" * 70)
    print("NORMALISATION DES CARACTERISTIQUES")
    print("-" * 70)

    scaler = StandardScaler()

    # Apprentissage uniquement sur Train
    X_train_scaled = scaler.fit_transform(X_train)

    # Transformation du Test avec le même scaler
    X_test_scaled = scaler.transform(X_test)

    X_train_scaled = pd.DataFrame(
        X_train_scaled,
        columns=X_train.columns,
        index=X_train.index
    )

    X_test_scaled = pd.DataFrame(
        X_test_scaled,
        columns=X_test.columns,
        index=X_test.index
    )

    print("Normalisation terminée avec StandardScaler.")

    return X_train_scaled, X_test_scaled, scaler


# ============================================================
# 7. EQUILIBRAGE DU TRAIN UNIQUEMENT
# ============================================================

def balance_training_data(X_train, y_train):

    print("\n" + "-" * 70)
    print("EQUILIBRAGE DES DONNEES D'ENTRAINEMENT")
    print("-" * 70)

    print("\nDistribution avant équilibrage :")
    print(y_train.value_counts())

    # RandomOverSampler : duplication aléatoire des exemples
    # minoritaires, uniquement dans le Train.
    sampler = RandomOverSampler(
        sampling_strategy="not majority",
        random_state=RANDOM_STATE
    )

    X_train_balanced, y_train_balanced = sampler.fit_resample(
        X_train,
        y_train
    )

    X_train_balanced = pd.DataFrame(
        X_train_balanced,
        columns=X_train.columns
    )

    y_train_balanced = pd.Series(
        y_train_balanced,
        name=LABEL_COLUMN
    )

    print("\nDistribution après équilibrage :")
    print(y_train_balanced.value_counts())

    print(
        f"\nNombre de lignes avant : {len(X_train):,}"
    )

    print(
        f"Nombre de lignes après : {len(X_train_balanced):,}"
    )

    return X_train_balanced, y_train_balanced


# ============================================================
# 8. SAUVEGARDE DES DONNEES
# ============================================================

def save_agent_data(
    agent_name,
    X_train,
    y_train,
    X_train_balanced,
    y_train_balanced,
    X_test,
    y_test
):

    print("\n" + "-" * 70)
    print("SAUVEGARDE DES DONNEES")
    print("-" * 70)

    agent_output_dir = OUTPUT_DIR / agent_name

    agent_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Train avant équilibrage
    train_df = X_train.copy()
    train_df[LABEL_COLUMN] = y_train.values

    train_df.to_csv(
        agent_output_dir / "train.csv",
        index=False
    )

    # Train après équilibrage
    balanced_train_df = X_train_balanced.copy()
    balanced_train_df[LABEL_COLUMN] = y_train_balanced.values

    balanced_train_df.to_csv(
        agent_output_dir / "train_balanced.csv",
        index=False
    )

    # Test : jamais équilibré
    test_df = X_test.copy()
    test_df[LABEL_COLUMN] = y_test.values

    test_df.to_csv(
        agent_output_dir / "test.csv",
        index=False
    )

    print(f"Train sauvegardé : {agent_output_dir / 'train.csv'}")
    print(
        f"Train équilibré sauvegardé : "
        f"{agent_output_dir / 'train_balanced.csv'}"
    )
    print(f"Test sauvegardé : {agent_output_dir / 'test.csv'}")


# ============================================================
# 9. RAPPORT DE PRETRAITEMENT
# ============================================================

def create_agent_report(
    agent_name,
    y_train,
    y_train_balanced,
    y_test
):

    rows = []

    for class_name in EXPECTED_CLASSES:

        rows.append({
            "Agent": agent_name,
            "Class": class_name,
            "Train_Before_Balancing": int(
                (y_train == class_name).sum()
            ),
            "Train_After_Balancing": int(
                (y_train_balanced == class_name).sum()
            ),
            "Test": int(
                (y_test == class_name).sum()
            )
        })

    return rows


# ============================================================
# 10. TRAITEMENT COMPLET D'UN AGENT
# ============================================================

def preprocess_agent(agent_name):

    print("\n\n")
    print("#" * 70)
    print(f"PRETRAITEMENT DE {agent_name.upper()}")
    print("#" * 70)

    # Chargement
    df = load_agent_data(agent_name)

    # Séparation X / y
    X, y = separate_features_and_labels(df)

    # Split
    X_train, X_test, y_train, y_test = split_agent_data(X, y)

    # Imputation
    X_train, X_test, imputer = impute_missing_values(
        X_train,
        X_test
    )

    # Normalisation
    X_train, X_test, scaler = scale_features(
        X_train,
        X_test
    )

    # Équilibrage uniquement du Train
    X_train_balanced, y_train_balanced = balance_training_data(
        X_train,
        y_train
    )

    # Sauvegarde
    save_agent_data(
        agent_name,
        X_train,
        y_train,
        X_train_balanced,
        y_train_balanced,
        X_test,
        y_test
    )

    # Rapport
    report = create_agent_report(
        agent_name,
        y_train,
        y_train_balanced,
        y_test
    )

    print(f"\nPRETRAITEMENT DE {agent_name.upper()} TERMINE.")

    return report


# ============================================================
# 11. PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("PRETRAITEMENT LOCAL DES TROIS AGENTS")
    print("=" * 70)

    all_reports = []

    for agent_name in AGENTS:

        report = preprocess_agent(agent_name)

        all_reports.extend(report)

    # Rapport global
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_df = pd.DataFrame(all_reports)

    report_file = OUTPUT_DIR / "preprocessing_report.csv"

    report_df.to_csv(
        report_file,
        index=False
    )

    print("\n" + "=" * 70)
    print("PRETRAITEMENT GLOBAL TERMINE AVEC SUCCES")
    print("=" * 70)

    print(f"\nRapport final : {report_file}")

    print("\nRésumé du prétraitement :")

    print(
        report_df.to_string(index=False)
    )


if __name__ == "__main__":
    main()
