
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# 1. Load development data only
# --------------------------------------------------

df = pd.read_csv("intent_ml/data/development.csv")

X = df["text"].astype(str)
y = df["label"]
groups = df["group_id"]

labels = [
    "AMBIGUOUS",
    "EXPLANATION",
    "IMPLEMENTATION",
    "PROBLEM_LEVEL"
]


# --------------------------------------------------
# 2. Build a fresh feature pipeline
# --------------------------------------------------

def build_model(inner_cv):

    features = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True
            )
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True
            )
        )
    ])

    svm = LinearSVC(
        class_weight="balanced",
        C=1.0
    )

    calibrated_svm = CalibratedClassifierCV(
        estimator=svm,
        method="sigmoid",
        cv=inner_cv
    )

    return Pipeline([
        ("features", features),
        ("classifier", calibrated_svm)
    ])


# --------------------------------------------------
# 3. Outer grouped cross-validation
# --------------------------------------------------

outer_cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_predictions = np.empty(len(df), dtype=object)
oof_probabilities = np.zeros((len(df), len(labels)))

for fold, (train_idx, val_idx) in enumerate(
    outer_cv.split(X, y, groups)
):

    print(f"\nOUTER FOLD {fold + 1}")

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]

    y_train = y.iloc[train_idx]
    groups_train = groups.iloc[train_idx]

    y_val = y.iloc[val_idx]

    # --------------------------------------------------
    # 4. Inner group-aware calibration
    # --------------------------------------------------

    inner_cv_generator = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=100 + fold
    )

    inner_splits = list(
        inner_cv_generator.split(
            X_train,
            y_train,
            groups_train
        )
    )

    # Check that no group crosses inner train/validation.
    for inner_train_idx, inner_val_idx in inner_splits:

        train_groups = set(
            groups_train.iloc[inner_train_idx]
        )

        val_groups = set(
            groups_train.iloc[inner_val_idx]
        )

        assert train_groups.isdisjoint(val_groups), (
            "Group leakage detected in inner calibration!"
        )

    # --------------------------------------------------
    # 5. Train calibrated SVM
    # --------------------------------------------------

    model = build_model(inner_splits)

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)

    # Store out-of-fold predictions at original indices.
    oof_predictions[val_idx] = predictions

    model_classes = model.named_steps[
        "classifier"
    ].classes_

    for class_index, class_name in enumerate(model_classes):

        target_index = labels.index(class_name)

        oof_probabilities[
            val_idx,
            target_index
        ] = probabilities[:, class_index]

    print("Validation rows:", len(val_idx))
    print("Accuracy:", np.mean(predictions == y_val))


# --------------------------------------------------
# 6. Save SVM OOF results separately
# --------------------------------------------------

implementation_index = labels.index(
    "IMPLEMENTATION"
)

results = df.copy()

results["actual_label"] = y.to_numpy()
results["predicted_label"] = oof_predictions

results["implementation_probability"] = (
    oof_probabilities[:, implementation_index]
)

results.to_csv(
    "intent_ml/data/oof_predictions_svm.csv",
    index=False
)


# --------------------------------------------------
# 7. Final safety evaluation
# --------------------------------------------------

print("\nLINEAR SVM CONFUSION MATRIX")
print(labels)

print(
    confusion_matrix(
        y,
        oof_predictions,
        labels=labels
    )
)

print("\nLINEAR SVM CLASSIFICATION REPORT")

print(
    classification_report(
        y,
        oof_predictions,
        labels=labels,
        zero_division=0
    )
)

print("\nSVM OOF predictions saved.")
