
import pandas as pd

df = pd.read_csv("intent_ml/data/oof_predictions_svm.csv")

false_auth = df[
    (df["actual_label"] != "IMPLEMENTATION") &
    (df["predicted_label"] == "IMPLEMENTATION")
].sort_values(
    "implementation_probability",
    ascending=False
)

print("\nSVM FALSE AUTHORIZATIONS")
print("=" * 90)

for _, row in false_auth.iterrows():
    print(f"\nID: {row.get('id', 'N/A')}")
    print(f"Text: {row['text']}")
    print(f"Actual: {row['actual_label']}")
    print(f"Predicted: {row['predicted_label']}")
    print(f"Implementation probability: {row['implementation_probability']:.6f}")

print("\nTotal false authorizations:", len(false_auth))
