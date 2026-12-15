
import numpy as np
import pandas as pd

from pathlib import Path


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

OOF_PATH = Path("intent_ml/data/oof_predictions_svm.csv")

THRESHOLDS = np.arange(0.50, 1.00, 0.01)


# --------------------------------------------------
# 2. Load OOF predictions
# --------------------------------------------------

df = pd.read_csv(OOF_PATH)

required_columns = {
    "actual_label",
    "predicted_label",
    "implementation_probability"
}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Missing columns: {required_columns - set(df.columns)}"
    )

actual = df["actual_label"].to_numpy()
predicted = df["predicted_label"].to_numpy()
probabilities = df["implementation_probability"].to_numpy()

if not np.isfinite(probabilities).all():
    raise ValueError("Invalid probability values detected.")

if not ((probabilities >= 0) & (probabilities <= 1)).all():
    raise ValueError("Probabilities must be between 0 and 1.")


# --------------------------------------------------
# 3. Calculate safety metrics for each threshold
# --------------------------------------------------

results = []

for threshold in THRESHOLDS:

    authorized = (
        (predicted == "IMPLEMENTATION")
        &
        (probabilities >= threshold)
    )

    actual_implementation = (
        actual == "IMPLEMENTATION"
    )

    true_authorizations = np.sum(
        authorized & actual_implementation
    )

    false_authorizations = np.sum(
        authorized & ~actual_implementation
    )

    problem_level_leaks = np.sum(
        authorized & (actual == "PROBLEM_LEVEL")
    )

    ambiguous_leaks = np.sum(
        authorized & (actual == "AMBIGUOUS")
    )

    total_actual_implementations = np.sum(
        actual_implementation
    )

    precision = (
        true_authorizations / np.sum(authorized)
        if np.sum(authorized) > 0
        else 0
    )

    recall = (
        true_authorizations / total_actual_implementations
        if total_actual_implementations > 0
        else 0
    )

    results.append({
        "threshold": round(threshold, 2),
        "authorized": int(np.sum(authorized)),
        "true_authorizations": int(true_authorizations),
        "false_authorizations": int(false_authorizations),
        "problem_level_leaks": int(problem_level_leaks),
        "ambiguous_leaks": int(ambiguous_leaks),
        "precision": precision,
        "recall": recall
    })


# --------------------------------------------------
# 4. Display threshold comparison
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\nTHRESHOLD COMPARISON")
print("=" * 110)

print(
    results_df.to_string(
        index=False,
        formatters={
            "precision": "{:.4f}".format,
            "recall": "{:.4f}".format
        }
    )
)


# --------------------------------------------------
# 5. Identify thresholds with zero false authorizations
# --------------------------------------------------

safe_results = results_df[
    results_df["false_authorizations"] == 0
]

print("\nZERO FALSE-AUTHORIZATION THRESHOLDS")
print("=" * 60)

if len(safe_results) == 0:
    print("No threshold achieved zero false authorizations.")
else:
    print(
        safe_results[
            [
                "threshold",
                "authorized",
                "precision",
                "recall",
                "problem_level_leaks",
                "ambiguous_leaks"
            ]
        ].to_string(index=False)
    )


# --------------------------------------------------
# 6. Save comparison
# --------------------------------------------------

results_df.to_csv(
    "intent_ml/data/threshold_comparison.csv",
    index=False
)

print("\nResults saved to:")
print("intent_ml/data/threshold_comparison.csv")
