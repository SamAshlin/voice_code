
import pandas as pd

df = pd.read_csv(
    "intent_ml/data/oof_predictions_svm.csv"
)

for threshold in [0.95, 0.96, 0.98]:

    errors = df[
        (df["predicted_label"] == "IMPLEMENTATION")
        &
        (df["implementation_probability"] >= threshold)
        &
        (df["actual_label"] != "IMPLEMENTATION")
    ].sort_values(
        "implementation_probability",
        ascending=False
    )

    print("\n" + "=" * 75)
    print("THRESHOLD:", threshold)
    print("FALSE AUTHORIZATIONS:", len(errors))
    print("=" * 75)

    for _, row in errors.iterrows():

        print("\nInstruction:", row["text"])
        print("Actual:", row["actual_label"])
        print("Predicted:", row["predicted_label"])
        print(
            "Implementation probability:",
            row["implementation_probability"]
        )
