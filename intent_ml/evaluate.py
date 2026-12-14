
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(
    os.path.join(BASE_DIR, "data", "intents.csv")
)

X = df["text"].astype(str)
y = df["label"].astype(str)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

models = {
    "Logistic Regression": "logistic_regression.joblib",
    "SVM": "svm.joblib"
}

for name, filename in models.items():

    model_path = os.path.join(
        BASE_DIR, "models", filename
    )

    model = joblib.load(model_path)

    predictions = model.predict(X_test)

    print("\n", "=" * 40)
    print(name)
    print("=" * 40)

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        xticks_rotation="vertical",
        cmap="Blues"
    )

    plt.title(name)
    plt.tight_layout()

    output_path = os.path.join(
        BASE_DIR,
        "models",
        name.lower().replace(" ", "_") + "_confusion.png"
    )

    plt.savefig(output_path)
    plt.close()

    print("Saved:", output_path)
