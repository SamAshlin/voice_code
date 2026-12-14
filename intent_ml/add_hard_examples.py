import pandas as pd

master = pd.read_csv("intent_ml/data/intents.csv")
dev = pd.read_csv("intent_ml/data/development.csv")
test = pd.read_csv("intent_ml/data/final_test.csv")

# Identify examples not already in development or final test
existing_ids = set(dev["example_id"]) | set(test["example_id"])
new_examples = master[~master["example_id"].isin(existing_ids)].copy()

print("New examples found:", len(new_examples))

# Never allow a group from final_test into development
test_groups = set(test["group_id"])
blocked = new_examples[new_examples["group_id"].isin(test_groups)]
safe_new = new_examples[~new_examples["group_id"].isin(test_groups)]

print("Excluded due to final-test group overlap:", len(blocked))
print("Examples being added:", len(safe_new))

# Add safe examples to development
updated_dev = pd.concat([dev, safe_new], ignore_index=True)

# Verify no group leakage
assert set(updated_dev["group_id"]).isdisjoint(test_groups)

updated_dev.to_csv("intent_ml/data/development.csv", index=False)

print("Updated development size:", len(updated_dev))
print("\nUpdated label distribution:")
print(updated_dev["label"].value_counts())