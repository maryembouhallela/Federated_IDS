
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

# ============================================================
# TEST 17: CALCULATE CLASS WEIGHTS
# ============================================================

DATA_PATH = "results/train.csv"

df = pd.read_csv(DATA_PATH)

y_train = df["Label"]

classes = np.array([
    "Benign",
    "FTP-BruteForce",
    "SSH-Bruteforce"
])

# Calculate weights using training data only
weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

# Display results
print("=" * 65)
print("TEST 17: CLASS WEIGHTS")
print("=" * 65)

counts = y_train.value_counts().reindex(classes)

results = pd.DataFrame({
    "Class": classes,
    "Samples": counts.values,
    "Percentage": (counts.values / len(y_train) * 100).round(2),
    "Class Weight": weights.round(4)
})

print("\n1. CLASS DISTRIBUTION IN TRAINING SET")
print(results.to_string(index=False))

print("\n2. CLASS WEIGHTS")
for class_name, weight in zip(classes, weights):
    print(f"{class_name}: {weight:.4f}")

print("\n3. INTERPRETATION")
print("Higher weights give more importance to minority classes.")
print("Weights are calculated using training data only.")

# Save results
results.to_csv(
    "results/class_weights.csv",
    index=False
)

print("\nSaved: results/class_weights.csv")
