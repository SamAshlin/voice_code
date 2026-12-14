
import pandas as pd
import numpy as np
import joblib

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report
)

df = pd.read_csv(
    "intent_ml/data/development.csv"
)

X = df["text"]
y = df["label"]
groups = df["group_id"]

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

lr_pipeline = Pipeline([
    ("features", features),
    (
        "classifier",
        LogisticRegression(
            max_iter=4000,
            class_weight="balanced",
            C=1.0
        )
    )
])

svm_pipeline = Pipeline([
    ("features", features),
    (
        "classifier",
        CalibratedClassifierCV(
            estimator=LinearSVC(
                class_weight="balanced",
                C=1.0
            ),
            method="sigmoid",
            cv=3
        )
    )
])

sgkf = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

models = {
    "Logistic Regression": lr_pipeline,
    "Linear SVM": svm_pipeline
}

for name, model in models.items():

    print("\n", "=" * 50)
    print(name)
    print("=" * 50)

    accuracies = []
    macro_f1s = []
    balanced_accs = []

    for fold, (train_idx, val_idx) in enumerate(
        sgkf.split(X, y, groups)
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        accuracies.append(
            accuracy_score(y_val, predictions)
        )

        macro_f1s.append(
            f1_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0
            )
        )

        balanced_accs.append(
            balanced_accuracy_score(y_val, predictions)
        )

        print(f"\nFold {fold + 1}")
        print("Accuracy:", accuracies[-1])
        print("Macro F1:", macro_f1s[-1])
        print("Balanced accuracy:", balanced_accs[-1])

    print("\nFINAL CV RESULTS")

    print(
        "Mean accuracy:",
        np.mean(accuracies)
    )

    print(
        "Mean macro F1:",
        np.mean(macro_f1s)
    )

    print(
        "Mean balanced accuracy:",
        np.mean(balanced_accs)
    )

    print(
        "Macro F1 standard deviation:",
        np.std(macro_f1s)
    )
