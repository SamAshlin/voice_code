
import os
import joblib
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "selected_model.joblib"
)

model = joblib.load(MODEL_PATH)

# Get class labels from the trained model
MODEL_CLASSES = list(model.named_steps["classifier"].classes_)

REQUIRED_CLASSES = {
    "IMPLEMENTATION",
    "PROBLEM_LEVEL",
    "EXPLANATION",
    "AMBIGUOUS"
}

if set(MODEL_CLASSES) != REQUIRED_CLASSES:
    raise ValueError(
        f"Unexpected model classes: {MODEL_CLASSES}"
    )


def classify_instruction(text):

    if not isinstance(text, str) or not text.strip():
        return {
            "predicted_intent": "AMBIGUOUS",
            "confidence": 0.0,
            "implementation_probability": 0.0,
            "action": "ASK_CLARIFICATION"
        }

    # Get prediction probabilities
    probabilities = model.predict_proba([text])[0]

    # Find the class with the highest probability
    predicted_index = int(np.argmax(probabilities))
    predicted_intent = MODEL_CLASSES[predicted_index]

    confidence = float(probabilities[predicted_index])

    # Get IMPLEMENTATION probability separately
    implementation_index = MODEL_CLASSES.index("IMPLEMENTATION")
    implementation_probability = float(
        probabilities[implementation_index]
    )

    # Determine the next processing stage
    if predicted_intent == "IMPLEMENTATION":

        action = "CHECK_AUTHORIZATION"

    elif predicted_intent == "PROBLEM_LEVEL":

        action = "BLOCK_CODE_GENERATION"

    elif predicted_intent == "EXPLANATION":

        action = "EXPLAIN"

    else:

        action = "ASK_CLARIFICATION"

    return {
        "predicted_intent": predicted_intent,
        "confidence": confidence,
        "implementation_probability": implementation_probability,
        "action": action
    }


if __name__ == "__main__":

    examples = [
        "Create a for loop from zero to n",
        "Write code for a happy number",
        "Explain how binary search works",
        "Make this code better"
    ]

    for instruction in examples:

        result = classify_instruction(instruction)

        print("\nInput:", instruction)
        print("Output:", result)
