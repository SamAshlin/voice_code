
from intent_ml.predict import classify_instruction
from intent_ml.authorization import authorize_request


def process_instruction(
    instruction,
    editor_context,
    editor_context_available,
    local_edit_is_clear,
    llm_generator
):
    # Stage 1: Classify the instruction
    prediction = classify_instruction(instruction)

    predicted_label = prediction["predicted_intent"]
    implementation_probability = prediction[
        "implementation_probability"
    ]

    # Stage 2: Check authorization
    authorization = authorize_request(
        predicted_label=predicted_label,
        implementation_probability=implementation_probability,
        editor_context_available=editor_context_available,
        local_edit_is_clear=local_edit_is_clear
    )

    # Stage 3: Stop if authorization fails
    if not authorization["authorized"]:
        return {
            "prediction": prediction,
            "authorized": False,
            "reason": authorization["reason"],
            "llm_called": False,
            "generated_result": None
        }

    # Stage 4: Only authorized requests reach the LLM
    generated_result = llm_generator(
        instruction,
        editor_context
    )

    return {
        "prediction": prediction,
        "authorized": True,
        "reason": "AUTHORIZED",
        "llm_called": True,
        "generated_result": generated_result
    }
