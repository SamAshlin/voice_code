
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold


# --------------------------------------------------
# 1. Load development dataset only
# --------------------------------------------------

DATA_PATH = Path("intent_ml/data/development.csv")
MODEL_PATH = Path("intent_ml/models/selected_model.joblib")
METADATA_PATH = Path("intent_ml/models/model_metadata.json")

df = pd.read_csv(DATA_PATH)

required_columns = {"text", "label", "group_id"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Dataset must contain these columns: {required_columns}"
    )

if df[list(required_columns)].isnull().any().any():
    raise ValueError("Dataset contains missing text, label, or group_id values.")

X = df["text"].astype(str)
y = df["label"]
groups = df["group_id"]

print("Development dataset loaded.")
print("Rows:", len(df))
print("Groups:", groups.nunique())
print("\nClass distribution:")
print(y.value_counts())


# --------------------------------------------------
# 2. Create group-aware calibration folds
# --------------------------------------------------

calibration_cv = StratifiedGroupKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

calibration_splits = list(
    calibration_cv.split(X, y, groups)
)

# Confirm that related examples do not cross
# calibration training and validation folds.

for fold_number, (train_idx, validation_idx) in enumerate(
    calibration_splits, start=1
):
    train_groups = set(groups.iloc[train_idx])
    validation_groups = set(groups.iloc[validation_idx])

    if train_groups.intersection(validation_groups):
        raise ValueError(
            f"Group leakage detected in calibration fold {fold_number}"
        )

    print(
        f"Calibration fold {fold_number}: "
        f"train={len(train_idx)}, validation={len(validation_idx)}"
    )


# --------------------------------------------------
# 3. Build the TF-IDF feature extractor
# --------------------------------------------------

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


# --------------------------------------------------
# 4. Build calibrated Linear SVM
# --------------------------------------------------

svm = LinearSVC(
    class_weight="balanced",
    C=1.0
)

calibrated_svm = CalibratedClassifierCV(
    estimator=svm,
    method="sigmoid",
    cv=calibration_splits
)

model = Pipeline([
    ("features", features),
    ("classifier", calibrated_svm)
])


# --------------------------------------------------
# 5. Train using all development data
# --------------------------------------------------

print("\nTraining final Linear SVM...")

model.fit(X, y)

print("Training completed.")

classes = model.named_steps["classifier"].classes_

print("\nModel classes:")
print(classes)


# --------------------------------------------------
# 6. Save the trained model
# --------------------------------------------------

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_PATH)

print("\nModel saved to:", MODEL_PATH)


# --------------------------------------------------
# 7. Save model metadata
# --------------------------------------------------

metadata = {
    "model_name": "Calibrated Linear SVM",
    "model_type": "LinearSVC",
    "feature_extraction": {
        "type": "FeatureUnion",
        "word_tfidf": {
            "ngram_range": [1, 2],
            "sublinear_tf": True
        },
        "character_tfidf": {
            "analyzer": "char_wb",
            "ngram_range": [3, 5],
            "sublinear_tf": True
        }
    },
    "classifier": {
        "C": 1.0,
        "class_weight": "balanced"
    },
    "calibration": {
        "method": "sigmoid",
        "cv": "StratifiedGroupKFold",
        "n_splits": 3,
        "random_state": 42
    },
    "authorization_threshold": 0.85,
    "training_dataset": str(DATA_PATH),
    "training_rows": len(df),
    "unique_groups": int(groups.nunique()),
    "classes": [str(label) for label in classes],
    "sklearn_version": sklearn.__version__
}

with open(METADATA_PATH, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

print("Metadata saved to:", METADATA_PATH)
print("\nFINAL MODEL TRAINING SUCCESSFUL.")
