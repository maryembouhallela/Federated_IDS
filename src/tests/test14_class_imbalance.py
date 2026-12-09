
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = BASE_DIR / "results" / "cic_cleaned.csv"
RESULTS_DIR = BASE_DIR / "results"

df = pd.read_csv(DATASET_PATH, low_memory=False)

print("=" * 70)
print("TEST 14 : ANALYSE DU DESIQUILIBRE DES CLASSES")
print("=" * 70)

# 1. Distribution
counts = df["Label"].value_counts()
percentages = df["Label"].value_counts(normalize=True) * 100

distribution = pd.DataFrame({
    "Count": counts,
    "Percentage": percentages
})

print("\n1. DISTRIBUTION DES CLASSES")
print(distribution.round(3).to_string())

# 2. Imbalance ratio
majority_count = counts.max()
minority_count = counts.min()

imbalance_ratio = majority_count / minority_count

print("\n2. IMBALANCE RATIO")
print(f"Majority class : {counts.idxmax()}")
print(f"Minority class : {counts.idxmin()}")
print(f"Imbalance Ratio : {imbalance_ratio:.3f}")

# 3. Difference between classes
print("\n3. DIFFERENCE BETWEEN CLASSES")

for label, count in counts.items():
    print(
        f"{label}: {count:,} observations "
        f"({count / len(df) * 100:.2f}%)"
    )

# 4. Graph
plt.figure(figsize=(10, 6))

bars = plt.bar(
    counts.index,
    counts.values
)

plt.title("Class Distribution - CIC-IDS Dataset")
plt.xlabel("Traffic Class")
plt.ylabel("Number of Observations")
plt.xticks(rotation=15)

for bar, count in zip(bars, counts.values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{count:,}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

output_path = RESULTS_DIR / "class_distribution.png"
plt.savefig(output_path, dpi=300)
plt.show()

# 5. Export report
distribution.to_csv(
    RESULTS_DIR / "class_distribution.csv"
)

print("\nGraph :", output_path)
print("Distribution :", RESULTS_DIR / "class_distribution.csv")

print("\nTEST 14 COMPLETED")
print("=" * 70)
