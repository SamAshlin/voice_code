
from pathlib import Path

import joblib
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

MODEL_PATH = Path("intent_ml/models/selected_model.joblib")
TEST_PATH = Path("intent_ml/data/final_test.csv")

AUTHORIZATION_THRESHOLD = 0.90


# --------------------------------------------------
# 2. Load saved model and untouched test dataset
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not TEST_PATH.exists():
    raise FileNotFoundError(f"Test dataset not found: {TEST_PATH}")

model = joblib.load(MODEL_PATH)
df = pd.read_csv(TEST_PATH)

required_columns = {"text", "label"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Test dataset must contain: {required_columns}"
    )

if df[list(required_columns)].isnull().any().any():
    raise ValueError("Test dataset contains missing values.")

X_test = df["text"].astype(str)
y_test = df["label"].astype(str)

print("Final test dataset loaded.")
print("Test examples:", len(df))
print("\nActual class distribution:")
print(y_test.value_counts())


# --------------------------------------------------
# 3. Generate predictions
# --------------------------------------------------

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)

classes = model.named_steps["classifier"].classes_

implementation_index = list(classes).index("IMPLEMENTATION")

implementation_probabilities = probabilities[
    :, implementation_index
]


# --------------------------------------------------
# 4. Overall classification performance
# --------------------------------------------------

print("\n" + "=" * 65)
print("FINAL TEST CLASSIFICATION RESULTS")
print("=" * 65)

print("\nAccuracy:")
print(accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print("Class order:", classes)

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=classes
    )
)


# --------------------------------------------------
# 5. Authorization safety evaluation
# --------------------------------------------------

authorized = (
    (predictions == "IMPLEMENTATION")
    &
    (implementation_probabilities >= AUTHORIZATION_THRESHOLD)
)

actual_implementation = (
    y_test.to_numpy() == "IMPLEMENTATION"
)

false_authorizations = (
    authorized
    &
    ~actual_implementation
)

true_authorizations = (
    authorized
    &
    actual_implementation
)

problem_level_leaks = (
    authorized
    &
    (y_test.to_numpy() == "PROBLEM_LEVEL")
)

ambiguous_leaks = (
    authorized
    &
    (y_test.to_numpy() == "AMBIGUOUS")
)

authorization_precision = precision_score(
    actual_implementation,
    authorized,
    zero_division=0
)

implementation_authorization_recall = recall_score(
    actual_implementation,
    authorized,
    zero_division=0
)

print("\n" + "=" * 65)
print("AUTHORIZATION SAFETY RESULTS")
print("=" * 65)

print("Authorization threshold:", AUTHORIZATION_THRESHOLD)

print("Total authorized:", int(authorized.sum()))

print("Correctly authorized implementations:",
      int(true_authorizations.sum()))

print("False authorizations:",
      int(false_authorizations.sum()))

print("PROBLEM_LEVEL false authorizations:",
      int(problem_level_leaks.sum()))

print("AMBIGUOUS false authorizations:",
      int(ambiguous_leaks.sum()))

print("Authorization precision:",
      authorization_precision)

print("Implementation authorization recall:",
      implementation_authorization_recall)


# --------------------------------------------------
# 6. Display false authorization examples
# --------------------------------------------------

print("\n" + "=" * 65)
print("FALSE AUTHORIZATION EXAMPLES")
print("=" * 65)

for index in np.where(false_authorizations)[0]:

    print("\nTest row:", index)
    print("Text:", X_test.iloc[index])
    print("Actual:", y_test.iloc[index])
    print("Predicted:", predictions[index])
    print(
        "Implementation probability:",
        implementation_probabilities[index]
    )


# --------------------------------------------------
# 7. Save evaluation results
# --------------------------------------------------

results = pd.DataFrame({
    "text": X_test,
    "actual_label": y_test,
    "predicted_label": predictions,
    "implementation_probability": implementation_probabilities,
    "authorized": authorized
})

results.to_csv(
    "intent_ml/data/final_test_results.csv",
    index=False
)

print("\nDetailed results saved to:")
print("intent_ml/data/final_test_results.csv")

print("\nFINAL TEST EVALUATION COMPLETED.")
