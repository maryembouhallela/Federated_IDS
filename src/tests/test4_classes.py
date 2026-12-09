
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

print("=" * 60)
print("TEST 4 : CLASS DISTRIBUTION")
print("=" * 60)

# 1. Load dataset
dataset_path = Path("dataset/cic.csv")
df = pd.read_csv(dataset_path, low_memory=False)

# 2. Count observations per class
class_counts = df["Label"].value_counts(dropna=False)

print("\n1. NUMBER OF OBSERVATIONS PER CLASS")
print(class_counts.to_string())

# 3. Calculate percentages
class_percentages = df["Label"].value_counts(
    normalize=True, dropna=False
) * 100

print("\n2. CLASS DISTRIBUTION IN PERCENTAGE")
print(class_percentages.round(2).to_string())

# 4. Create a summary table
distribution = pd.DataFrame({
    "Number of observations": class_counts,
    "Percentage (%)": class_percentages
})

print("\n3. CLASS DISTRIBUTION SUMMARY")
print(distribution.to_string())

# 5. Save the results
output_csv = Path("results/class_distribution.csv")
distribution.to_csv(output_csv)

# 6. Create a bar chart
plt.figure(figsize=(10, 6))

bars = plt.bar(
    class_counts.index.astype(str),
    class_counts.values
)

plt.title("Distribution of Network Traffic Classes")
plt.xlabel("Traffic Class")
plt.ylabel("Number of Observations")
plt.xticks(rotation=15)
plt.grid(axis="y", linestyle="--", alpha=0.5)

# Display values above bars
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{int(height):,}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

# Save figure
output_figure = Path("results/figures/class_distribution.png")
plt.savefig(output_figure, dpi=300)
plt.show()

print("\nResults saved:")
print(output_csv)
print(output_figure)

print("\n" + "=" * 60)
print("TEST 4 COMPLETED")
print("=" * 60)
