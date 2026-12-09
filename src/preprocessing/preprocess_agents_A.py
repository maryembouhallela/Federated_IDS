
import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT_DIR / "results" / "experiment_A" / "agents"
OUTPUT_DIR = ROOT_DIR / "results" / "experiment_A" / "preprocessed"
TEMP_DIR = ROOT_DIR / "results" / "experiment_A" / "intermediate"

AGENTS = ["agent_1", "agent_2", "agent_3"]

LABEL_COLUMN = "Label"

EXPECTED_CLASSES = [
    "Benign",
    "FTP-BruteForce",
    "SSH-Bruteforce"
]

TEST_SIZE = 0.20
RANDOM_STATE = 42
BALANCED_COUNT = 93206

# ============================================================
# 1. DÉTECTION DES COLONNES TEMPORELLES
# ============================================================

def detect_date_columns(df):

    date_columns = []

    for col in df.columns:

        if col == LABEL_COLUMN:
            continue

        name = col.lower()

        if "timestamp" not in name and "date" not in name:
            continue

        parsed = pd.to_datetime(
            df[col],
            dayfirst=True,
            errors="coerce"
        )

        non_missing = df[col].notna().sum()

        if non_missing == 0:
            continue

        valid_ratio = parsed.notna().sum() / non_missing

        if valid_ratio >= 0.80:
            date_columns.append(col)

    return date_columns


# ============================================================
# 2. TRANSFORMATION DES CARACTÉRISTIQUES
# ============================================================

def transform_features(df, date_columns):

    result = df.drop(columns=[LABEL_COLUMN]).copy()

    for col in date_columns:

        dates = pd.to_datetime(
            result[col],
            dayfirst=True,
            errors="coerce"
        )

        result[f"{col}_hour"] = dates.dt.hour
        result[f"{col}_day"] = dates.dt.day
        result[f"{col}_month"] = dates.dt.month
        result[f"{col}_weekday"] = dates.dt.day_of_week

        result = result.drop(columns=[col])

    for col in result.columns:

        result[col] = pd.to_numeric(
            result[col],
            errors="coerce"
        )

    result = result.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return result


# ============================================================
# 3. SPLIT PAR GROUPES
# ============================================================

def split_groups(group_table, random_state):

    rng = np.random.default_rng(random_state)

    test_group_ids = set()

    for label in EXPECTED_CLASSES:

        class_groups = group_table[
            group_table["label"] == label
        ].copy()

        if len(class_groups) < 2:
            raise ValueError(
                f"Pas assez de groupes pour {label}"
            )

        class_groups["random_value"] = rng.random(
            len(class_groups)
        )

        class_groups = class_groups.sort_values(
            ["group_size", "random_value"],
            ascending=[False, True],
            kind="stable"
        )

        total_rows = int(class_groups["group_size"].sum())

        target_test_rows = round(
            total_rows * TEST_SIZE
        )

        current_test_rows = 0

        for row in class_groups.itertuples(index=False):

            group_hash = int(row.group_hash)
            group_size = int(row.group_size)

            current_error = abs(
                target_test_rows - current_test_rows
            )

            new_error = abs(
                target_test_rows -
                (current_test_rows + group_size)
            )

            if new_error < current_error:

                test_group_ids.add(group_hash)
                current_test_rows += group_size

        print(
            f"  {label}: {current_test_rows:,} / "
            f"{total_rows:,} lignes Test "
            f"({current_test_rows / total_rows * 100:.2f}%)"
        )

    return test_group_ids


# ============================================================
# 4. PHASE LOCALE : SPLIT ET TRANSFORMATION
# ============================================================

def prepare_agent(agent_name, agent_index):

    print("\n" + "=" * 75)
    print(f"PHASE LOCALE : {agent_name.upper()}")
    print("=" * 75)

    input_file = INPUT_DIR / f"{agent_name}.csv"

    temp_agent_dir = TEMP_DIR / agent_name
    temp_agent_dir.mkdir(parents=True, exist_ok=True)

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    df = pd.read_csv(
        input_file,
        low_memory=False
    )

    print(f"Observations : {len(df):,}")
    print(f"Colonnes : {len(df.columns)}")

    if LABEL_COLUMN not in df.columns:
        raise ValueError("Colonne Label introuvable.")

    if df[LABEL_COLUMN].isna().any():
        raise ValueError("Labels manquants détectés.")

    if set(df[LABEL_COLUMN].unique()) != set(EXPECTED_CLASSES):
        raise ValueError(
            f"Classes incorrectes pour {agent_name}"
        )

    # --------------------------------------------------------
    # Groupes exacts
    # --------------------------------------------------------

    row_hashes = pd.util.hash_pandas_object(
        df,
        index=False
    ).astype("uint64")

    unique_hashes = int(row_hashes.nunique())
    unique_rows = int(df.drop_duplicates().shape[0])

    if unique_hashes != unique_rows:
        raise RuntimeError("Incohérence des hash.")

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

    print(f"Groupes uniques : {unique_hashes:,}")

    # --------------------------------------------------------
    # Split par groupes
    # --------------------------------------------------------

    test_group_ids = split_groups(
        group_table,
        RANDOM_STATE + agent_index
    )

    is_test = row_hashes.isin(test_group_ids)

    train_raw = df.loc[~is_test].copy()
    test_raw = df.loc[is_test].copy()

    train_hashes = set(row_hashes.loc[~is_test].unique())
    test_hashes = set(row_hashes.loc[is_test].unique())

    common_groups = train_hashes & test_hashes

    if common_groups:
        raise RuntimeError(
            f"{len(common_groups)} groupes communs Train/Test."
        )

    print(f"Train brut : {len(train_raw):,}")
    print(f"Test brut  : {len(test_raw):,}")
    print(f"Groupes communs : {len(common_groups)}")

    # --------------------------------------------------------
    # Transformation temporelle
    # --------------------------------------------------------

    date_columns = detect_date_columns(df)

    print(f"Colonnes temporelles : {date_columns}")

    if not date_columns:
        raise ValueError(
            "Aucune colonne temporelle valide détectée."
        )

    X_train = transform_features(
        train_raw,
        date_columns
    )

    X_test = transform_features(
        test_raw,
        date_columns
    )

    # Garder le même ordre de colonnes
    X_test = X_test.reindex(
        columns=X_train.columns
    )

    y_train = train_raw[LABEL_COLUMN].reset_index(drop=True)
    y_test = test_raw[LABEL_COLUMN].reset_index(drop=True)

    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)

    if X_train.columns.tolist() != X_test.columns.tolist():
        raise RuntimeError("Colonnes Train/Test différentes.")

    print(f"Features avant filtrage : {X_train.shape[1]}")

    # --------------------------------------------------------
    # Sauvegarde temporaire des données non normalisées
    # --------------------------------------------------------

    train_raw_features = X_train.copy()
    test_raw_features = X_test.copy()

    train_raw_features[LABEL_COLUMN] = y_train.values
    test_raw_features[LABEL_COLUMN] = y_test.values

    train_raw_features.to_csv(
        temp_agent_dir / "train_unscaled.csv",
        index=False
    )

    test_raw_features.to_csv(
        temp_agent_dir / "test_unscaled.csv",
        index=False
    )

    print("Données locales transformées et sauvegardées.")

    return {
        "agent": agent_name,
        "train_rows": len(train_raw_features),
        "test_rows": len(test_raw_features),
        "features": X_train.columns.tolist(),
        "date_columns": date_columns
    }


# ============================================================
# 5. AGRÉGATION DES STATISTIQUES FÉDÉRÉES
# ============================================================

def calculate_global_statistics(agent_metadata):

    print("\n" + "=" * 75)
    print("AGRÉGATION FÉDÉRÉE DES STATISTIQUES")
    print("=" * 75)

    reference_features = agent_metadata[0]["features"]

    for metadata in agent_metadata[1:]:

        if metadata["features"] != reference_features:
            raise ValueError(
                "Les agents n'ont pas les mêmes caractéristiques."
            )

    global_sum = pd.Series(
        0.0,
        index=reference_features,
        dtype=np.float64
    )

    global_sum_squares = pd.Series(
        0.0,
        index=reference_features,
        dtype=np.float64
    )

    global_count = pd.Series(
        0,
        index=reference_features,
        dtype=np.int64
    )

    total_train_rows = 0

    # Chaque agent contribue uniquement avec ses statistiques
    for metadata in agent_metadata:

        agent_name = metadata["agent"]

        train_path = (
            TEMP_DIR / agent_name / "train_unscaled.csv"
        )

        train_df = pd.read_csv(
            train_path,
            low_memory=False
        )

        X = train_df[reference_features]

        local_sum = X.sum(
            axis=0,
            skipna=True
        )

        local_sum_squares = X.pow(2).sum(
            axis=0,
            skipna=True
        )

        local_count = X.count(
            axis=0
        )

        global_sum += local_sum.astype(np.float64)
        global_sum_squares += local_sum_squares.astype(np.float64)
        global_count += local_count.astype(np.int64)

        total_train_rows += len(X)

        print(
            f"{agent_name}: statistiques locales calculées "
            f"sur {len(X):,} observations."
        )

        del train_df, X

    # --------------------------------------------------------
    # Moyenne globale
    # --------------------------------------------------------

    valid_features = global_count[global_count > 0].index.tolist()

    removed_features = [
        col for col in reference_features
        if col not in valid_features
    ]

    if removed_features:
        print(
            "\nCaractéristiques entièrement manquantes "
            f"supprimées : {removed_features}"
        )

    global_mean = (
        global_sum[valid_features] /
        global_count[valid_features]
    )

    # --------------------------------------------------------
    # Variance globale après imputation par moyenne
    # --------------------------------------------------------

    missing_counts = (
        total_train_rows - global_count[valid_features]
    )

    adjusted_sum_squares = (
        global_sum_squares[valid_features] +
        missing_counts * global_mean.pow(2)
    )

    global_variance = (
        adjusted_sum_squares / total_train_rows
    ) - global_mean.pow(2)

    global_variance = global_variance.clip(lower=0)

    global_scale = np.sqrt(global_variance)

    # Éviter la division par zéro pour les colonnes constantes
    global_scale = global_scale.replace(0, 1.0)

    stats = pd.DataFrame({
        "Feature": valid_features,
        "Observed_Count": global_count[valid_features].values,
        "Global_Mean": global_mean.values,
        "Global_Variance": global_variance.values,
        "Global_Scale": global_scale.values
    })

    stats_path = (
        ROOT_DIR
        / "results"
        / "experiment_A"
        / "global_preprocessing_stats.csv"
    )

    stats.to_csv(
        stats_path,
        index=False
    )

    print("\nStatistiques globales calculées.")
    print(f"Observations Train agrégées : {total_train_rows:,}")
    print(f"Features conservées : {len(valid_features)}")
    print(f"Features supprimées : {len(removed_features)}")
    print(f"Statistiques sauvegardées : {stats_path}")

    return {
        "features": valid_features,
        "means": global_mean,
        "scales": global_scale,
        "total_train_rows": total_train_rows,
        "removed_features": removed_features
    }


# ============================================================
# 6. ÉQUILIBRAGE DU TRAIN UNIQUEMENT
# ============================================================

def balance_training_data(train_df, random_state):

    balanced_parts = []

    print("\nÉquilibrage du Train :")

    for label in EXPECTED_CLASSES:

        class_df = train_df[
            train_df[LABEL_COLUMN] == label
        ]

        current_count = len(class_df)

        if current_count == 0:
            raise ValueError(
                f"Aucune observation pour {label}"
            )

        if current_count >= BALANCED_COUNT:

            selected = class_df.sample(
                n=BALANCED_COUNT,
                replace=False,
                random_state=random_state
            )

        else:

            extra = class_df.sample(
                n=BALANCED_COUNT - current_count,
                replace=True,
                random_state=random_state
            )

            selected = pd.concat(
                [class_df, extra],
                ignore_index=True
            )

        balanced_parts.append(selected)

        print(
            f"  {label}: {current_count:,} -> "
            f"{len(selected):,}"
        )

    balanced_df = pd.concat(
        balanced_parts,
        ignore_index=True
    )

    balanced_df = balanced_df.sample(
        frac=1,
        random_state=random_state
    ).reset_index(drop=True)

    return balanced_df


# ============================================================
# 7. APPLICATION DES PARAMÈTRES GLOBAUX
# ============================================================

def apply_global_preprocessing(metadata, global_stats, agent_index):

    agent_name = metadata["agent"]

    print("\n" + "=" * 75)
    print(f"NORMALISATION GLOBALE : {agent_name.upper()}")
    print("=" * 75)

    temp_agent_dir = TEMP_DIR / agent_name
    output_agent_dir = OUTPUT_DIR / agent_name

    output_agent_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    features = global_stats["features"]
    means = global_stats["means"]
    scales = global_stats["scales"]

    train_df = pd.read_csv(
        temp_agent_dir / "train_unscaled.csv",
        low_memory=False
    )

    test_df = pd.read_csv(
        temp_agent_dir / "test_unscaled.csv",
        low_memory=False
    )

    y_train = train_df[LABEL_COLUMN].copy()
    y_test = test_df[LABEL_COLUMN].copy()

    X_train = train_df.reindex(columns=features)
    X_test = test_df.reindex(columns=features)

    # Imputation avec les moyennes globales
    X_train = X_train.fillna(means)
    X_test = X_test.fillna(means)

    # Normalisation avec les mêmes paramètres pour tous
    X_train = (X_train - means) / scales
    X_test = (X_test - means) / scales

    X_train = X_train.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X_test = X_test.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if X_train.isna().any().any():
        raise ValueError(
            f"NaN détecté après normalisation dans {agent_name} Train."
        )

    if X_test.isna().any().any():
        raise ValueError(
            f"NaN détecté après normalisation dans {agent_name} Test."
        )

    if not np.isfinite(X_train.to_numpy()).all():
        raise ValueError(
            f"Valeurs infinies dans {agent_name} Train."
        )

    if not np.isfinite(X_test.to_numpy()).all():
        raise ValueError(
            f"Valeurs infinies dans {agent_name} Test."
        )

    train_processed = X_train.copy()
    test_processed = X_test.copy()

    train_processed[LABEL_COLUMN] = y_train.values
    test_processed[LABEL_COLUMN] = y_test.values

    # Sauvegarder Train et Test naturels
    train_file = output_agent_dir / "train.csv"
    test_file = output_agent_dir / "test.csv"

    train_processed.to_csv(
        train_file,
        index=False
    )

    test_processed.to_csv(
        test_file,
        index=False
    )

    # Équilibrage du Train seulement
    train_final = balance_training_data(
        train_processed,
        RANDOM_STATE + agent_index
    )

    train_final_file = output_agent_dir / "train_final.csv"

    train_final.to_csv(
        train_final_file,
        index=False
    )

    report_rows = []

    for label in EXPECTED_CLASSES:

        report_rows.append({
            "Agent": agent_name,
            "Classe": label,
            "Train_avant_equilibrage": int(
                (train_processed[LABEL_COLUMN] == label).sum()
            ),
            "Test": int(
                (test_processed[LABEL_COLUMN] == label).sum()
            ),
            "Train_final": int(
                (train_final[LABEL_COLUMN] == label).sum()
            )
        })

    report = pd.DataFrame(report_rows)

    print("\nRésumé :")
    print(report.to_string(index=False))

    print(f"\nTrain : {train_file}")
    print(f"Test : {test_file}")
    print(f"Train final : {train_final_file}")

    return report


# ============================================================
# 8. PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 75)
    print("EXPERIMENT A - PRETRAITEMENT FEDERE")
    print("=" * 75)

    if not INPUT_DIR.exists():
        raise FileNotFoundError(INPUT_DIR)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # PHASE 1 : préparation locale des trois agents
    # --------------------------------------------------------

    all_metadata = []

    for index, agent_name in enumerate(AGENTS):

        metadata = prepare_agent(
            agent_name,
            index
        )

        all_metadata.append(metadata)

    # --------------------------------------------------------
    # PHASE 2 : agrégation des statistiques
    # --------------------------------------------------------

    global_stats = calculate_global_statistics(
        all_metadata
    )

    # --------------------------------------------------------
    # PHASE 3 : application des paramètres globaux
    # --------------------------------------------------------

    all_reports = []

    for index, metadata in enumerate(all_metadata):

        report = apply_global_preprocessing(
            metadata,
            global_stats,
            index
        )

        all_reports.append(report)

    # --------------------------------------------------------
    # RAPPORT FINAL
    # --------------------------------------------------------

    final_report = pd.concat(
        all_reports,
        ignore_index=True
    )

    report_file = (
        ROOT_DIR
        / "results"
        / "experiment_A"
        / "preprocessing_report.csv"
    )

    final_report.to_csv(
        report_file,
        index=False
    )

    print("\n" + "=" * 75)
    print("VÉRIFICATION FINALE")
    print("=" * 75)

    for agent in AGENTS:

        folder = OUTPUT_DIR / agent

        train = pd.read_csv(
            folder / "train_final.csv",
            low_memory=False
        )

        test = pd.read_csv(
            folder / "test.csv",
            low_memory=False
        )

        print(
            f"{agent}: "
            f"Train final = {len(train):,} | "
            f"Test = {len(test):,}"
        )

        if len(train) != 3 * BALANCED_COUNT:
            raise RuntimeError(
                f"Taille incorrecte du Train final : {agent}"
            )

        expected_distribution = {
            label: BALANCED_COUNT
            for label in EXPECTED_CLASSES
        }

        actual_distribution = (
            train[LABEL_COLUMN].value_counts().to_dict()
        )

        if actual_distribution != expected_distribution:
            raise RuntimeError(
                f"Équilibrage incorrect : {agent}"
            )

        if not np.isfinite(
            train.drop(columns=[LABEL_COLUMN]).to_numpy()
        ).all():
            raise RuntimeError(
                f"Valeurs non finies dans le Train final : {agent}"
            )

        if not np.isfinite(
            test.drop(columns=[LABEL_COLUMN]).to_numpy()
        ).all():
            raise RuntimeError(
                f"Valeurs non finies dans le Test : {agent}"
            )

    print("\nPrétraitement fédéré terminé avec succès.")
    print(f"Rapport : {report_file}")
    print(f"Statistiques globales : "
          f"{ROOT_DIR / 'results' / 'experiment_A' / 'global_preprocessing_stats.csv'}")
    print(f"Données : {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
