
import pandas as pd
import numpy as np

df = pd.read_csv(
    "intent_ml/data/oof_predictions_svm.csv"
)

actual = df["actual_label"].to_numpy()
predicted = df["predicted_label"].to_numpy()

scores = df[
    "implementation_probability"
].to_numpy()

thresholds = [
    0.30, 0.35, 0.40, 0.45,
    0.50, 0.55, 0.60, 0.65,
    0.70, 0.75, 0.80, 0.85,
    0.90, 0.95
]

classes = [
    "AMBIGUOUS",
    "EXPLANATION",
    "PROBLEM_LEVEL"
]

print("\nTHRESHOLD SAFETY ANALYSIS")
print("=" * 100)

for threshold in thresholds:

    authorized = (
        (predicted == "IMPLEMENTATION") &
        (scores >= threshold)
    )

    print(f"\nTHRESHOLD: {threshold}")

    for label in classes:

        mask = actual == label

        false_authorizations = np.sum(
            authorized & mask
        )

        total = np.sum(mask)

        rate = false_authorizations / total

        print(
            f"{label}: "
            f"{false_authorizations}/{total} "
            f"({rate:.4%})"
        )

    valid_implementations = actual == "IMPLEMENTATION"

    accepted_implementations = np.sum(
        authorized & valid_implementations
    )

    total_implementations = np.sum(
        valid_implementations
    )

    recall = (
        accepted_implementations /
        total_implementations
    )

    total_authorized = np.sum(authorized)

    true_authorized = np.sum(
        authorized & valid_implementations
    )

    precision = (
        true_authorized / total_authorized
        if total_authorized else 0
    )

    print(f"Implementation recall: {recall:.4f}")
    print(f"Implementation precision: {precision:.4f}")
