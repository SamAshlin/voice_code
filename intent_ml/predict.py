
import os
import joblib


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "selected_model.joblib"
)

model = joblib.load(MODEL_PATH)


# Initial experimental threshold.
# Calibrate this using validation data before deployment.
CONFIDENCE_THRESHOLD = 0.80


def classify_instruction(text):

    if not text or not text.strip():
        return {
            "predicted_intent": "AMBIGUOUS",
            "confidence": 0.0,
            "action": "ASK_CLARIFICATION"
        }

    # Predict class
    prediction = model.predict([text])[0]

    # Get probabilities
    probabilities = model.predict_proba([text])[0]

    # Highest probability
    confidence = float(max(probabilities))

    if confidence < CONFIDENCE_THRESHOLD:
        return {
            "predicted_intent": prediction,
            "confidence": round(confidence, 4),
            "action": "ASK_CLARIFICATION"
        }

    # Route based on intent
    if prediction == "IMPLEMENTATION":

        action = "CHECK_AUTHORIZATION"

    elif prediction == "PROBLEM_LEVEL":

        action = "BLOCK_CODE_GENERATION"

    elif prediction == "EXPLANATION":

        action = "EXPLAIN"

    else:

        action = "ASK_CLARIFICATION"

    return {
        "predicted_intent": prediction,
        "confidence": round(confidence, 4),
        "action": action
    }


# Test examples
if __name__ == "__main__":

    examples = [
        "Create a for loop from zero to n",
        "Write code for a happy number",
        "Explain how binary search works",
        "Make this code better"
    ]

    for text in examples:

        result = classify_instruction(text)

        print("\nInput:", text)
        print("Output:", result)
