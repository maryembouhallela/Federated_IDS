import pandas as pd
import numpy as np
from pathlib import Path
from itertools import combinations

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "results" / "experiment_B" / "agents"

INTERMEDIATE_DIR = (
    ROOT / "results" / "experiment_B" / "intermediate"
)

OUTPUT_DIR = (
    ROOT / "results" / "experiment_B" / "preprocessed"
)

REPORT_DIR = ROOT / "results" / "experiment_B"

LABEL = "Label"
AGENTS = ["agent_1", "agent_2", "agent_3"]

RANDOM_STATE = 42
TEST_RATIO = 0.20
TARGET_PER_CLASS = 93206

# Valeur utilisée uniquement pour identifier les vecteurs
# contenant des valeurs manquantes.
MISSING_SENTINEL = -999999999999.0

# ============================================================
# 1. TRANSFORMATION DES FEATURES
# ============================================================

def transform_features(df):

    df = df.copy()

    timestamp_columns = [
        col for col in df.columns
        if "timestamp" in col.lower()
        or "date" in col.lower()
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

    if LABEL not in df.columns:
        raise ValueError("Colonne Label introuvable.")

    labels = df[LABEL].astype(str).str.strip()

    features = df.drop(columns=[LABEL])

    for col in features.columns:
        features[col] = pd.to_numeric(
            features[col],
            errors="coerce"
        )

    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return features, labels


# ============================================================
# 2. HASH DES VECTEURS
# ============================================================

def calculate_hashes(features):

    hash_features = features.fillna(
        MISSING_SENTINEL
    )

    hashes = pd.util.hash_pandas_object(
        hash_features,
        index=False
    )

    return hashes.to_numpy(dtype=np.uint64)


# ============================================================
# 3. SPLIT PAR GROUPES
# ============================================================

def split_by_groups(features, labels, agent):

    print("\n" + "-" * 70)
    print(f"SPLIT PAR GROUPES : {agent}")
    print("-" * 70)

    hashes = calculate_hashes(features)

    group_data = pd.DataFrame({
        "group_hash": hashes,
        "label": labels.to_numpy()
    })

    # Vérification des conflits de labels
    conflicts = (
        group_data.groupby("group_hash")["label"]
        .nunique()
    )

    conflicts = conflicts[conflicts > 1]

    if len(conflicts) > 0:
        raise ValueError(
            f"{agent}: {len(conflicts)} vecteurs ont "
            "plusieurs labels."
        )

    groups = (
        group_data.groupby(
            ["group_hash", "label"],
            as_index=False
        )
        .size()
        .rename(columns={"size": "count"})
    )

    rng = np.random.default_rng(
        RANDOM_STATE + AGENTS.index(agent)
    )

    test_hashes = set()

    for label in sorted(labels.unique()):

        class_groups = groups[
            groups["label"] == label
        ].copy()

        total_rows = int(class_groups["count"].sum())

        target_test = round(
            total_rows * TEST_RATIO
        )

        # Mélange pour départager les groupes de même taille
        class_groups = class_groups.sample(
            frac=1,
            random_state=RANDOM_STATE
        )

        class_groups = class_groups.sort_values(
            "count",
            ascending=False,
            kind="stable"
        )

        current_test = 0

        for row in class_groups.itertuples(index=False):

            group_hash = row.group_hash
            count = int(row.count)

            before = abs(target_test - current_test)
            after = abs(target_test - (current_test + count))

            if after < before:
                test_hashes.add(group_hash)
                current_test += count

        print(
            f"{label}: total={total_rows:,} | "
            f"test={current_test:,} | "
            f"train={total_rows - current_test:,} | "
            f"cible test={target_test:,}"
        )

    test_mask = np.isin(
        hashes,
        np.array(list(test_hashes), dtype=np.uint64)
    )

    train_mask = ~test_mask

    train_features = features.loc[train_mask].copy()
    test_features = features.loc[test_mask].copy()

    train_labels = labels.loc[train_mask].copy()
    test_labels = labels.loc[test_mask].copy()

    train_hashes = set(hashes[train_mask])
    test_hashes_set = set(hashes[test_mask])

    overlap = train_hashes & test_hashes_set

    if overlap:
        raise ValueError(
            f"{agent}: recouvrement Train/Test détecté."
        )

    train = train_features.copy()
    train[LABEL] = train_labels.to_numpy()

    test = test_features.copy()
    test[LABEL] = test_labels.to_numpy()

    print(f"\nTrain : {len(train):,}")
    print(f"Test  : {len(test):,}")
    print(f"Groupes Train : {len(train_hashes):,}")
    print(f"Groupes Test  : {len(test_hashes_set):,}")
    print(f"Recouvrement : {len(overlap)}")

    return train, test


# ============================================================
# 4. SAUVEGARDE DES DONNEES INTERMEDIAIRES
# ============================================================

def save_intermediate(agent, train, test):

    agent_dir = INTERMEDIATE_DIR / agent
    agent_dir.mkdir(parents=True, exist_ok=True)

    train.to_csv(
        agent_dir / "train_unscaled.csv",
        index=False
    )

    test.to_csv(
        agent_dir / "test_unscaled.csv",
        index=False
    )


# ============================================================
# 5. CALCUL DES STATISTIQUES GLOBALES
# ============================================================

def calculate_global_statistics(feature_columns):

    print("\n" + "=" * 75)
    print("CALCUL DES STATISTIQUES GLOBALES")
    print("=" * 75)

    n_features = len(feature_columns)

    global_sum = np.zeros(n_features, dtype=np.float64)
    global_squared_sum = np.zeros(n_features, dtype=np.float64)
    global_count = np.zeros(n_features, dtype=np.int64)

    total_train_rows = 0

    for agent in AGENTS:

        path = (
            INTERMEDIATE_DIR
            / agent
            / "train_unscaled.csv"
        )

        df = pd.read_csv(path, low_memory=False)

        X = df[feature_columns].to_numpy(
            dtype=np.float64
        )

        total_train_rows += len(X)

        valid = np.isfinite(X)

        global_sum += np.where(
            valid, X, 0.0
        ).sum(axis=0)

        global_squared_sum += np.where(
            valid, X * X, 0.0
        ).sum(axis=0)

        global_count += valid.sum(axis=0)

        print(
            f"{agent}: {len(df):,} observations Train utilisées"
        )

    if np.any(global_count == 0):
        missing_features = [
            feature_columns[i]
            for i in np.where(global_count == 0)[0]
        ]

        raise ValueError(
            f"Features entièrement manquantes : {missing_features}"
        )

    # Moyennes globales
    means = global_sum / global_count

    # Variance avec imputation des valeurs manquantes
    # par la moyenne globale.
    variances = (
        global_squared_sum
        - 2 * means * global_sum
        + (means ** 2) * total_train_rows
    ) / total_train_rows

    variances = np.maximum(variances, 0.0)

    scales = np.sqrt(variances)

    # Protection contre les features constantes
    scales[scales == 0] = 1.0

    stats = pd.DataFrame({
        "Feature": feature_columns,
        "Global_Mean": means,
        "Global_Std": scales,
        "Observed_Count": global_count
    })

    stats.to_csv(
        REPORT_DIR / "global_preprocessing_stats.csv",
        index=False
    )

    print(f"\nNombre total de lignes Train : {total_train_rows:,}")
    print(f"Nombre de features : {n_features}")
    print("Statistiques globales sauvegardées.")

    return means, scales


# ============================================================
# 6. IMPUTATION ET NORMALISATION
# ============================================================

def normalize_dataframe(df, feature_columns, means, scales):

    result = df.copy()

    # Convertir toutes les features en float64
    result[feature_columns] = (
        result[feature_columns].astype("float64")
    )

    X = result[feature_columns].to_numpy(
        dtype=np.float64
    )

    means_matrix = means.reshape(1, -1)

    X = np.where(
        np.isfinite(X),
        X,
        means_matrix
    )

    X = (
        (X - means_matrix)
        / scales.reshape(1, -1)
    )

    if not np.isfinite(X).all():
        raise ValueError(
            "NaN ou infini détecté après normalisation."
        )

    result[feature_columns] = X

    return result
    result = df.copy()

    X = result[feature_columns].to_numpy(
        dtype=np.float64
    )

    means_matrix = means.reshape(1, -1)

    X = np.where(
        np.isfinite(X),
        X,
        means_matrix
    )

    X = (X - means_matrix) / scales.reshape(1, -1)

    if not np.isfinite(X).all():
        raise ValueError(
            "NaN ou infini détecté après normalisation."
        )

    result.loc[:, feature_columns] = X

    return result


# ============================================================
# 7. EQUILIBRAGE DU TRAIN UNIQUEMENT
# ============================================================

def balance_training_data(train, agent):

    print(f"\nÉquilibrage : {agent}")

    rng_seed = RANDOM_STATE + AGENTS.index(agent)

    balanced_parts = []

    classes = sorted(train[LABEL].unique())

    for label in classes:

        class_df = train[
            train[LABEL] == label
        ]

        current_count = len(class_df)

        if current_count > TARGET_PER_CLASS:

            sampled = class_df.sample(
                n=TARGET_PER_CLASS,
                replace=False,
                random_state=rng_seed
            )

        elif current_count < TARGET_PER_CLASS:

            sampled = class_df.sample(
                n=TARGET_PER_CLASS,
                replace=True,
                random_state=rng_seed
            )

        else:
            sampled = class_df.copy()

        balanced_parts.append(sampled)

        print(
            f"{label}: {current_count:,} -> "
            f"{len(sampled):,}"
        )

    balanced = pd.concat(
        balanced_parts,
        ignore_index=True
    )

    balanced = balanced.sample(
        frac=1,
        random_state=rng_seed
    ).reset_index(drop=True)

    return balanced


# ============================================================
# 8. AUDIT FINAL DES SIX ENSEMBLES
# ============================================================

def final_overlap_audit(feature_columns):

    print("\n" + "=" * 75)
    print("AUDIT FINAL DES RECOUVREMENTS")
    print("=" * 75)

    datasets = {}

    for agent in AGENTS:

        for split in ["train", "test"]:

            path = OUTPUT_DIR / agent / f"{split}.csv"

            df = pd.read_csv(path, low_memory=False)

            hashes = calculate_hashes(
                df[feature_columns]
            )

            datasets[f"{agent}_{split}"] = {
                "hashes": set(hashes),
                "data": pd.DataFrame({
                    "hash": hashes,
                    "label": df[LABEL].astype(str).to_numpy()
                })
            }

    report = []

    for name_a, name_b in combinations(datasets.keys(), 2):

        data_a = datasets[name_a]
        data_b = datasets[name_b]

        common = (
            data_a["hashes"] &
            data_b["hashes"]
        )

        conflicts = 0

        if common:

            labels_a = (
                data_a["data"]
                .drop_duplicates("hash")
                .set_index("hash")["label"]
            )

            labels_b = (
                data_b["data"]
                .drop_duplicates("hash")
                .set_index("hash")["label"]
            )

            conflicts = sum(
                labels_a[h] != labels_b[h]
                for h in common
            )

        print(
            f"{name_a} VS {name_b}: "
            f"{len(common):,} vecteurs communs | "
            f"conflits labels: {conflicts}"
        )

        report.append({
            "Ensemble_A": name_a,
            "Ensemble_B": name_b,
            "Vecteurs_communs": len(common),
            "Conflits_labels": conflicts
        })

    report_df = pd.DataFrame(report)

    report_df.to_csv(
        REPORT_DIR / "final_overlap_audit.csv",
        index=False
    )

    if (report_df["Vecteurs_communs"] > 0).any():
        raise ValueError(
            "ATTENTION : recouvrement détecté après preprocessing. "
            "Ne pas lancer SCAFFOLD."
        )

    if (report_df["Conflits_labels"] > 0).any():
        raise ValueError(
            "Conflits de labels détectés après preprocessing."
        )

    print("\nAucun recouvrement entre les six ensembles.")


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("=" * 75)
    print("EXPERIMENT B - PREPROCESSING GLOBAL")
    print("=" * 75)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # PHASE 1 : SPLIT PAR GROUPES
    # --------------------------------------------------------

    print("\nPHASE 1 : SPLIT PAR GROUPES")

    feature_columns = None
    preprocessing_report = []

    for agent in AGENTS:

        print("\n" + "=" * 75)
        print(f"CHARGEMENT : {agent}")
        print("=" * 75)

        input_file = INPUT_DIR / f"{agent}.csv"

        if not input_file.exists():
            raise FileNotFoundError(input_file)

        df = pd.read_csv(
            input_file,
            low_memory=False
        )

        print(f"Observations : {len(df):,}")

        features, labels = transform_features(df)

        if feature_columns is None:
            feature_columns = list(features.columns)

        elif list(features.columns) != feature_columns:
            raise ValueError(
                f"Colonnes différentes pour {agent}."
            )

        if len(feature_columns) != 66:
            raise ValueError(
                f"Nombre de features incorrect : "
                f"{len(feature_columns)} au lieu de 66."
            )

        train, test = split_by_groups(
            features,
            labels,
            agent
        )

        save_intermediate(
            agent,
            train,
            test
        )

        for label in sorted(labels.unique()):

            train_count = int(
                (train[LABEL] == label).sum()
            )

            test_count = int(
                (test[LABEL] == label).sum()
            )

            preprocessing_report.append({
                "Agent": agent,
                "Classe": label,
                "Train_Avant_Equilibrage": train_count,
                "Test_Naturel": test_count
            })

    # --------------------------------------------------------
    # PHASE 2 : STATISTIQUES GLOBALES
    # --------------------------------------------------------

    means, scales = calculate_global_statistics(
        feature_columns
    )

    # --------------------------------------------------------
    # PHASE 3 : NORMALISATION ET EQUILIBRAGE
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("PHASE 3 : NORMALISATION ET EQUILIBRAGE")
    print("=" * 75)

    for agent in AGENTS:

        print("\n" + "-" * 70)
        print(f"TRAITEMENT FINAL : {agent}")
        print("-" * 70)

        intermediate = INTERMEDIATE_DIR / agent

        train = pd.read_csv(
            intermediate / "train_unscaled.csv",
            low_memory=False
        )

        test = pd.read_csv(
            intermediate / "test_unscaled.csv",
            low_memory=False
        )

        # Même imputation et même normalisation pour les agents
        train_normalized = normalize_dataframe(
            train,
            feature_columns,
            means,
            scales
        )

        test_normalized = normalize_dataframe(
            test,
            feature_columns,
            means,
            scales
        )

        agent_output = OUTPUT_DIR / agent
        agent_output.mkdir(parents=True, exist_ok=True)

        # Train non équilibré
        train_normalized.to_csv(
            agent_output / "train.csv",
            index=False
        )

        # Test naturel, jamais équilibré
        test_normalized.to_csv(
            agent_output / "test.csv",
            index=False
        )

        # Equilibrage uniquement du Train
        train_final = balance_training_data(
            train_normalized,
            agent
        )

        train_final.to_csv(
            agent_output / "train_final.csv",
            index=False
        )

        print("\nTailles finales :")
        print(f"Train original : {len(train_normalized):,}")
        print(f"Train équilibré : {len(train_final):,}")
        print(f"Test naturel : {len(test_normalized):,}")

        if len(train_final) != TARGET_PER_CLASS * 3:
            raise ValueError(
                f"{agent}: taille finale incorrecte."
            )

    # --------------------------------------------------------
    # PHASE 4 : RAPPORTS
    # --------------------------------------------------------

    pd.DataFrame(preprocessing_report).to_csv(
        REPORT_DIR / "preprocessing_report.csv",
        index=False
    )

    # --------------------------------------------------------
    # PHASE 5 : AUDIT FINAL
    # --------------------------------------------------------

    final_overlap_audit(feature_columns)

    # --------------------------------------------------------
    # FIN
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("PREPROCESSING EXPERIMENT B TERMINE")
    print("=" * 75)

    print("\nFichiers générés :")

    for agent in AGENTS:
        print(f"\n{agent}:")
        print(f"  {OUTPUT_DIR / agent / 'train.csv'}")
        print(f"  {OUTPUT_DIR / agent / 'test.csv'}")
        print(f"  {OUTPUT_DIR / agent / 'train_final.csv'}")

    print(
        f"\nStatistiques globales : "
        f"{REPORT_DIR / 'global_preprocessing_stats.csv'}"
    )

    print(
        f"Rapport preprocessing : "
        f"{REPORT_DIR / 'preprocessing_report.csv'}"
    )

    print(
        f"Audit final : "
        f"{REPORT_DIR / 'final_overlap_audit.csv'}"
    )

    print("\nVERIFICATION TERMINEE.")


if __name__ == "__main__":
    main()
