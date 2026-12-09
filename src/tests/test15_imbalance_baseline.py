
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ============================================================
# TEST 15: BASELINE ANALYSIS OF CLASS IMBALANCE
# ============================================================

DATA_PATH = "results/cic_cleaned.csv"

df = pd.read_csv(DATA_PATH)

y_true = df["Label"]

# Hypothetical classifier: always predicts Benign
y_pred = ["Benign"] * len(y_true)

print("=" * 65)
print("TEST 15: BASELINE ANALYSIS OF CLASS IMBALANCE")
print("=" * 65)

print("\n1. BASELINE ACCURACY")
print("Accuracy:", round(accuracy_score(y_true, y_pred) * 100, 2), "%")

print("\n2. CLASSIFICATION REPORT")
print(classification_report(
    y_true,
    y_pred,
    labels=["Benign", "FTP-BruteForce", "SSH-Bruteforce"],
    zero_division=0
))

print("\n3. CONFUSION MATRIX")
labels = ["Benign", "FTP-BruteForce", "SSH-Bruteforce"]

cm = confusion_matrix(y_true, y_pred, labels=labels)

print(pd.DataFrame(
    cm,
    index=[f"Actual {label}" for label in labels],
    columns=[f"Predicted {label}" for label in labels]
))

print("\n4. INTERPRETATION")
print("This classifier predicts Benign for every observation.")
print("It cannot detect FTP-BruteForce or SSH-Bruteforce attacks.")
print("Its accuracy illustrates why accuracy alone is insufficient.")
