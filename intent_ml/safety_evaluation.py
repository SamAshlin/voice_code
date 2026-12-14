
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.model_selection import cross_val_predict

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

# Load development data only
df = pd.read_csv("intent_ml/data/development.csv")

X = df["text"]
y = df["label"]
groups = df["group_id"]

# Feature extraction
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

# Logistic Regression pipeline
model = Pipeline([
    ("features", features),
    (
        "classifier",
        LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            C=1.0
        )
    )
])

# Five-fold grouped validation
sgkf = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

folds = list(sgkf.split(X, y, groups))

# Out-of-fold predictions
oof_predictions = cross_val_predict(
    model,
    X,
    y,
    cv=folds,
    method="predict",
    n_jobs=-1
)

# Out-of-fold probabilities
oof_probabilities = cross_val_predict(
    model,
    X,
    y,
    cv=folds,
    method="predict_proba",
    n_jobs=-1
)

# Get class order from a fitted model
model.fit(X, y)
classes = model.classes_

implementation_index = list(classes).index(
    "IMPLEMENTATION"
)

implementation_scores = oof_probabilities[
    :, implementation_index
]

# Save results
results = df.copy()

results["actual_label"] = y.to_numpy()
results["predicted_label"] = oof_predictions
results["implementation_probability"] = implementation_scores

results.to_csv(
    "intent_ml/data/oof_predictions.csv",
    index=False
)

# Confusion matrix
print("\nCONFUSION MATRIX")
print(classes)

print(confusion_matrix(
    y,
    oof_predictions,
    labels=classes
))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y,
    oof_predictions,
    zero_division=0
))

print("\nOOF predictions saved.")
