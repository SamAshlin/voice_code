
import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report


# File locations
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "intents.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)


# 1. Load dataset
df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["text", "label"])

X = df["text"].astype(str)
y = df["label"].astype(str)

classes = sorted(y.unique())

print("Dataset size:", len(df))
print("Classes:", classes)

print("\nClass distribution:")
print(y.value_counts())


# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


# 3. Create common TF-IDF configuration
def create_vectorizer():
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=10000,
        sublinear_tf=True
    )


# 4. Define Logistic Regression pipeline
logistic_model = Pipeline([
    ("tfidf", create_vectorizer()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])


# 5. Define SVM pipeline
svm_model = Pipeline([
    ("tfidf", create_vectorizer()),
    ("classifier", CalibratedClassifierCV(
        estimator=LinearSVC(
            class_weight="balanced",
            random_state=42
        ),
        method="sigmoid",
        cv=3
    ))
])


models = {
    "logistic_regression": logistic_model,
    "svm": svm_model
}


# 6. Train and evaluate both models
results = {}

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    report = classification_report(
        y_test,
        predictions,
        labels=classes,
        output_dict=True,
        zero_division=0
    )

    macro_f1 = report["macro avg"]["f1-score"]

    implementation_precision = report.get(
        "IMPLEMENTATION", {}
    ).get("precision", 0)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=classes,
        zero_division=0
    ))

    print("Macro F1:", macro_f1)
    print("Implementation Precision:", implementation_precision)

    # Save individual model
    model_path = os.path.join(
        MODEL_DIR,
        f"{name}.joblib"
    )

    joblib.dump(model, model_path)

    results[name] = {
        "macro_f1": macro_f1,
        "implementation_precision": implementation_precision,
        "model_path": model_path
    }


# 7. Select model based on macro F1
best_model_name = max(
    results,
    key=lambda name: results[name]["macro_f1"]
)

best_model = models[best_model_name]

joblib.dump(
    best_model,
    os.path.join(MODEL_DIR, "selected_model.joblib")
)

# Save comparison results
with open(
    os.path.join(MODEL_DIR, "metrics.json"),
    "w"
) as file:
    json.dump(results, file, indent=4)


print("\n==============================")
print("MODEL COMPARISON")
print("==============================")

for name, metrics in results.items():
    print(name, metrics)

print("\nSelected model:", best_model_name)
