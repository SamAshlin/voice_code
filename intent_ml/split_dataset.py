
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold

df = pd.read_csv("intent_ml/data/intents.csv")

X = df["text"]
y = df["label"]
groups = df["group_id"]

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# First fold becomes the final test set.
train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

development_df = df.iloc[train_idx].copy()
test_df = df.iloc[test_idx].copy()

# Verify no group leakage.
assert set(development_df["group_id"]).isdisjoint(
    set(test_df["group_id"])
)

development_df.to_csv(
    "intent_ml/data/development.csv",
    index=False
)

test_df.to_csv(
    "intent_ml/data/final_test.csv",
    index=False
)

print("Development:", len(development_df))
print("Final test:", len(test_df))

print("\nDevelopment distribution:")
print(development_df["label"].value_counts())

print("\nFinal test distribution:")
print(test_df["label"].value_counts())

print("\nGroup leakage check passed.")
