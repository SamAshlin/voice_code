
IMPLEMENTATION_THRESHOLD = 0.70

def authorize_request(
    predicted_label,
    implementation_probability,
    editor_context_available,
    local_edit_is_clear
):
    # Only implementation requests can proceed.
    if predicted_label != "IMPLEMENTATION":
        return {
            "authorized": False,
            "reason": "NOT_IMPLEMENTATION"
        }

    # Confidence gate.
    if implementation_probability < IMPLEMENTATION_THRESHOLD:
        return {
            "authorized": False,
            "reason": "LOW_CONFIDENCE"
        }

    # Existing editor code must be available.
    if not editor_context_available:
        return {
            "authorized": False,
            "reason": "NO_EDITOR_CONTEXT"
        }

    # The requested local change must be identifiable.
    if not local_edit_is_clear:
        return {
            "authorized": False,
            "reason": "CLARIFICATION_REQUIRED"
        }

    return {
        "authorized": True,
        "reason": "AUTHORIZED"
    }
