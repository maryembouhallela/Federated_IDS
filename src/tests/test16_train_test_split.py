
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedGroupKFold

# ============================================================
# TEST 16: GROUP-AWARE TRAIN / TEST SPLIT
# ============================================================

DATA_PATH = "results/cic_cleaned.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 65)
print("TEST 16: TRAIN / TEST SPLIT")
print("=" * 65)

# Separate target and features
X = df.drop(columns=["Label"])
y = df["Label"]

# Create a group ID for identical observations.
# Timestamp is excluded from the group definition so that
# identical traffic features cannot leak across the split.
# Group identical observations using ALL features,
# including Timestamp, but excluding the target Label.

groups = pd.util.hash_pandas_object(
    X,
    index=False
)

# Check whether identical feature groups have conflicting labels
group_labels = pd.DataFrame({
    "group": groups,
    "label": y
})

conflicting_groups = (
    group_labels.groupby("group")["label"].nunique() > 1
).sum()

print("\n1. DUPLICATE GROUP VALIDATION")
print("Number of groups with conflicting labels:", conflicting_groups)

if conflicting_groups > 0:
    raise ValueError(
        "Some identical feature groups have different labels. "
        "Review them before splitting."
    )

# Stratified group split: 5 folds, use one fold as test
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx].copy()
X_test = X.iloc[test_idx].copy()

y_train = y.iloc[train_idx].copy()
y_test = y.iloc[test_idx].copy()

# ============================================================
# RESULTS
# ============================================================

print("\n2. DATASET SIZES")
print("Original:", df.shape)
print("Training:", X_train.shape)
print("Testing:", X_test.shape)

print("\n3. ACTUAL SPLIT PERCENTAGES")
print("Training:", round(len(X_train) / len(df) * 100, 2), "%")
print("Testing:", round(len(X_test) / len(df) * 100, 2), "%")

print("\n4. CLASS DISTRIBUTION")

distribution = pd.DataFrame({
    "Original": y.value_counts(normalize=True) * 100,
    "Training": y_train.value_counts(normalize=True) * 100,
    "Testing": y_test.value_counts(normalize=True) * 100
}).fillna(0)

print(distribution.round(2))

print("\n5. DUPLICATE GROUP LEAKAGE CHECK")

train_groups = set(groups.iloc[train_idx])
test_groups = set(groups.iloc[test_idx])

overlap = train_groups.intersection(test_groups)

print("Groups shared between train and test:", len(overlap))

assert len(overlap) == 0, "Data leakage detected!"

print("\n6. MISSING VALUES")
print("Training:", X_train.isna().sum().sum())
print("Testing:", X_test.isna().sum().sum())

print("\n7. FINAL VALIDATION")
print("No group leakage:", len(overlap) == 0)
print("All training classes present:", y_train.nunique() == 3)
print("All testing classes present:", y_test.nunique() == 3)

# Save the split
train_df = X_train.copy()
train_df["Label"] = y_train

test_df = X_test.copy()
test_df["Label"] = y_test

train_df.to_csv("results/train.csv", index=False)
test_df.to_csv("results/test.csv", index=False)

print("\nFiles saved:")
print("results/train.csv")
print("results/test.csv")
