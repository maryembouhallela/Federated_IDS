
from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT_DIR / "dataset" / "cic.csv"
OUTPUT_DIR = ROOT_DIR / "results"

CLEANED_FILE = OUTPUT_DIR / "cic_cleaned.csv"
AUDIT_FILE = OUTPUT_DIR / "cleaning_audit.csv"
REPORT_FILE = OUTPUT_DIR / "cleaning_report.txt"

EXPECTED_LABELS = {
    "Benign",
    "FTP-BruteForce",
    "SSH-Bruteforce"
}

# Colonnes contenant des durées ou des intervalles temporels.
DURATION_KEYWORDS = (
    "duration",
    "iat",
    "active",
    "idle"
)

# Colonnes de débit : les valeurs négatives sont invalides.
RATE_COLUMNS = [
    "Flow Byts/s",
    "Flow Pkts/s",
    "Fwd Pkts/s",
    "Bwd Pkts/s"
]


# ============================================================
# OUTILS
# ============================================================

audit = []
report = []


def log(message):
    print(message)
    report.append(str(message))


def record(action, column="", details=""):
    audit.append({
        "Action": action,
        "Colonne": column,
        "Details": details
    })


# ============================================================
# NETTOYAGE
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log("=" * 65)
    log("NETTOYAGE GLOBAL DU DATASET CIC-IDS-2018")
    log("=" * 65)

    # --------------------------------------------------------
    # 1. CHARGEMENT
    # --------------------------------------------------------

    log("\n1. CHARGEMENT DU DATASET")

    df = pd.read_csv(INPUT_FILE, low_memory=False)

    initial_rows, initial_columns = df.shape

    log(f"Lignes initiales : {initial_rows:,}")
    log(f"Colonnes initiales : {initial_columns}")

    # --------------------------------------------------------
    # 2. NOMS DES COLONNES
    # --------------------------------------------------------

    log("\n2. NETTOYAGE DES NOMS")

    df.columns = df.columns.astype(str).str.strip()

    if df.columns.duplicated().any():
        duplicated_names = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(
            f"Noms de colonnes dupliqués après nettoyage : {duplicated_names}"
        )

    record("Nettoyage des noms", details="Espaces superflus supprimés")

    # --------------------------------------------------------
    # 3. VALIDATION DES LABELS
    # --------------------------------------------------------

    log("\n3. VALIDATION DES LABELS")

    if "Label" not in df.columns:
        raise ValueError("La colonne Label est absente.")

    df["Label"] = df["Label"].astype("string").str.strip()

    invalid_labels = df.loc[
        ~df["Label"].isin(EXPECTED_LABELS), "Label"
    ]

    if not invalid_labels.empty:
        raise ValueError(
            f"Labels inconnus détectés : "
            f"{invalid_labels.value_counts().to_dict()}"
        )

    log("Labels valides.")
    log(str(df["Label"].value_counts()))

    # --------------------------------------------------------
    # 4. VALIDATION DU TIMESTAMP
    # --------------------------------------------------------

    log("\n4. VALIDATION DU TIMESTAMP")

    if "Timestamp" in df.columns:

        timestamps = pd.to_datetime(
            df["Timestamp"],
            dayfirst=True,
            errors="coerce"
        )

        invalid_timestamps = int(timestamps.isna().sum())

        log(f"Dates non interprétables : {invalid_timestamps}")

        if invalid_timestamps > 0:
            log("Attention : les valeurs Timestamp invalides sont conservées.")

        record(
            "Validation Timestamp",
            "Timestamp",
            f"{invalid_timestamps} dates non interprétables"
        )

    # --------------------------------------------------------
    # 5. VALEURS INFINIES
    # --------------------------------------------------------

    log("\n5. TRAITEMENT DES VALEURS INFINIES")

    numeric_columns = df.select_dtypes(include=np.number).columns

    infinity_count = int(
        np.isinf(df[numeric_columns]).sum().sum()
    )

    log(f"Valeurs infinies détectées : {infinity_count}")

    if infinity_count > 0:

        for column in numeric_columns:

            count = int(np.isinf(df[column]).sum())

            if count > 0:

                df[column] = df[column].replace(
                    [np.inf, -np.inf],
                    np.nan
                )

                log(f"{column} : {count} valeurs remplacées par NaN")

                record(
                    "Remplacement des infinis",
                    column,
                    f"{count} valeurs remplacées par NaN"
                )

    # --------------------------------------------------------
    # 6. VALEURS NEGATIVES DANS LES DUREES
    # --------------------------------------------------------

    log("\n6. VERIFICATION DES DUREES NEGATIVES")

    duration_columns = [
        column for column in df.select_dtypes(include=np.number).columns
        if any(keyword in column.lower() for keyword in DURATION_KEYWORDS)
    ]

    rows_to_remove = pd.Series(False, index=df.index)

    for column in duration_columns:

        negative_count = int((df[column] < 0).sum())

        if negative_count > 0:

            log(f"{column} : {negative_count} valeurs négatives")

            rows_to_remove |= df[column] < 0

            record(
                "Durée négative détectée",
                column,
                f"{negative_count} valeurs négatives"
            )

    removed_rows = int(rows_to_remove.sum())

    if removed_rows > 0:

        df = df.loc[~rows_to_remove].copy()

        log(f"Lignes supprimées : {removed_rows}")

        record(
            "Suppression de lignes",
            details=f"{removed_rows} lignes avec durées négatives"
        )

    else:
        log("Aucune durée négative.")

    # --------------------------------------------------------
   
    # --------------------------------------------------------
    # 7. VALEURS NEGATIVES DANS LES DEBITS ET FENETRES TCP
    # --------------------------------------------------------

    log("\n7. VERIFICATION DES VALEURS NEGATIVES")

    # Débits : les valeurs négatives sont invalides.
    for column in RATE_COLUMNS:

        if column not in df.columns:
            continue

        negative_count = int((df[column] < 0).sum())

        if negative_count > 0:
            df.loc[df[column] < 0, column] = np.nan

            log(
                f"{column} : {negative_count} valeurs négatives "
                "remplacées par NaN"
            )

            record(
                "Débit négatif remplacé par NaN",
                column,
                f"{negative_count} valeurs"
            )

    # Fenêtres TCP : -1 est une valeur spéciale,
    # indiquant une information indisponible.
    window_columns = [
        "Init Fwd Win Byts",
        "Init Bwd Win Byts"
    ]

    for column in window_columns:

        if column not in df.columns:
            continue

        sentinel_count = int((df[column] == -1).sum())

        # Remplacer uniquement -1, pas toutes les valeurs négatives.
        df.loc[df[column] == -1, column] = np.nan

        log(
            f"{column} : {sentinel_count} valeurs -1 "
            "remplacées par NaN"
        )

        record(
            "Valeur spéciale -1 convertie en NaN",
            column,
            f"{sentinel_count} valeurs"
        )

        other_negative = int((df[column] < 0).sum())

        if other_negative > 0:
            log(
                f"ATTENTION : {column} contient encore "
                f"{other_negative} valeurs négatives autres que -1."
            )

    # --------------------------------------------------------
    # 8. SUPPRESSION DES COLONNES CONSTANTES
    # --------------------------------------------------------

    log("\n8. SUPPRESSION DES COLONNES CONSTANTES")

    protected_columns = {"Label", "Timestamp"}

    constant_columns = []

    for column in df.columns:

        if column in protected_columns:
            continue

        if df[column].nunique(dropna=False) <= 1:
            constant_columns.append(column)

    if constant_columns:

        df = df.drop(columns=constant_columns)

        for column in constant_columns:
            log(f"Colonne constante supprimée : {column}")
            record("Suppression colonne constante", column)

    log(f"Total supprimé : {len(constant_columns)}")

    # --------------------------------------------------------
    # 9. SUPPRESSION DES COLONNES EXACTEMENT IDENTIQUES
    # --------------------------------------------------------

    log("\n9. SUPPRESSION DES COLONNES STRICTEMENT IDENTIQUES")

    duplicate_columns = []
    kept_columns = []

    # On conserve Label et Timestamp.
    # Les colonnes restantes sont comparées uniquement
    # à des colonnes de même type et avec les mêmes valeurs.

    for column in df.columns:

        if column in protected_columns:
            kept_columns.append(column)
            continue

        duplicate_of = None

        for previous in kept_columns:

            if previous in protected_columns:
                continue

            if df[column].dtype != df[previous].dtype:
                continue

            if df[column].equals(df[previous]):
                duplicate_of = previous
                break

        if duplicate_of is not None:

            duplicate_columns.append(column)

            log(
                f"Colonne supprimée : {column} "
                f"| Identique à : {duplicate_of}"
            )

            record(
                "Suppression colonne identique",
                column,
                f"Identique à {duplicate_of}"
            )

        else:
            kept_columns.append(column)

    if duplicate_columns:
        df = df.drop(columns=duplicate_columns)

    log(f"Total supprimé : {len(duplicate_columns)}")

    # --------------------------------------------------------
    # 10. DOUBLONS DE LIGNES
    # --------------------------------------------------------

    log("\n10. CONTROLE DES DOUBLONS DE LIGNES")

    duplicate_rows = int(df.duplicated().sum())

    log(f"Occurrences supplémentaires dupliquées : {duplicate_rows}")
    log("Les doublons de lignes sont conservés.")

    record(
        "Contrôle des doublons de lignes",
        details=f"{duplicate_rows} occurrences conservées"
    )

    # --------------------------------------------------------
    # 11. VALEURS MANQUANTES
    # --------------------------------------------------------

    log("\n11. ANALYSE DES VALEURS MANQUANTES")

    missing_by_column = df.isna().sum()
    missing_by_column = missing_by_column[missing_by_column > 0]

    if missing_by_column.empty:
        log("Aucune valeur manquante.")

    else:

        for column, count in missing_by_column.items():
            log(f"{column} : {count}")

            record(
                "Valeurs manquantes conservées",
                column,
                f"{count} valeurs"
            )

    total_missing = int(df.isna().sum().sum())
    rows_with_missing = int(df.isna().any(axis=1).sum())

    log(f"Total des valeurs manquantes : {total_missing}")
    log(f"Lignes concernées : {rows_with_missing}")
    log("Aucune imputation globale effectuée.")

    # --------------------------------------------------------
    # 12. VALIDATION FINALE
    # --------------------------------------------------------

    log("\n12. VALIDATION FINALE")

    final_rows, final_columns = df.shape

    remaining_infinities = int(
        np.isinf(
            df.select_dtypes(include=np.number)
        ).sum().sum()
    )

    log(f"Dimensions initiales : {initial_rows:,} x {initial_columns}")
    log(f"Dimensions finales : {final_rows:,} x {final_columns}")
    log(f"Lignes supprimées : {initial_rows - final_rows:,}")
    log(f"Colonnes supprimées : {initial_columns - final_columns}")
    log(f"Valeurs manquantes : {total_missing:,}")
    log(f"Infinis restants : {remaining_infinities}")

    if remaining_infinities != 0:
        raise ValueError("Des valeurs infinies sont encore présentes.")

    if not df.columns.is_unique:
        raise ValueError("Des noms de colonnes sont dupliqués.")

    if not df["Label"].isin(EXPECTED_LABELS).all():
        raise ValueError("Des labels invalides sont présents.")

    log("\nDistribution finale des classes :")
    log(str(df["Label"].value_counts()))

    log("\nVALIDATION STRUCTURELLE REUSSIE")
    log("Les valeurs manquantes sont conservées pour le traitement local.")

    # --------------------------------------------------------
    # 13. EXPORT
    # --------------------------------------------------------

    log("\n13. EXPORT DES RESULTATS")

    df.to_csv(CLEANED_FILE, index=False)

    pd.DataFrame(audit).to_csv(
        AUDIT_FILE,
        index=False
    )

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    log(f"Dataset nettoyé : {CLEANED_FILE}")
    log(f"Journal d'audit : {AUDIT_FILE}")
    log(f"Rapport : {REPORT_FILE}")

    log("\nNETTOYAGE TERMINE AVEC SUCCES.")


if __name__ == "__main__":
    main()
