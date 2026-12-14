
import pandas as pd

df = pd.read_csv(
    "intent_ml/data/oof_predictions.csv"
)

dangerous = df[
    (df["actual_label"] != "IMPLEMENTATION") &
    (df["predicted_label"] == "IMPLEMENTATION")
]

print("\nDANGEROUS PREDICTIONS")
print("=" * 70)

columns = [
    "example_id",
    "text",
    "actual_label",
    "predicted_label",
    "implementation_probability"
]

print(
    dangerous[columns].to_string(index=False)
)

print("\nTOTAL:", len(dangerous))

print("\nSCORE DISTRIBUTION")
print(
    dangerous["implementation_probability"].describe()
)
