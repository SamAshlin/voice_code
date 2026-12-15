
import math
from numbers import Real


IMPLEMENTATION_THRESHOLD = 0.85

VALID_LABELS = {
    "IMPLEMENTATION",
    "PROBLEM_LEVEL",
    "EXPLANATION",
    "AMBIGUOUS"
}


def authorize_request(
    predicted_label,
    implementation_probability,
    editor_context_available,
    local_edit_is_clear
):
    # 1. Reject unknown or invalid labels
    if not isinstance(predicted_label, str):
        return {
            "authorized": False,
            "reason": "INVALID_LABEL"
        }

    if predicted_label not in VALID_LABELS:
        return {
            "authorized": False,
            "reason": "INVALID_LABEL"
        }

    # 2. Only IMPLEMENTATION requests can proceed
    if predicted_label != "IMPLEMENTATION":
        return {
            "authorized": False,
            "reason": "NOT_IMPLEMENTATION"
        }

    # 3. Validate probability type
    if isinstance(implementation_probability, bool) or not isinstance(
        implementation_probability, Real
    ):
        return {
            "authorized": False,
            "reason": "INVALID_PROBABILITY"
        }

    # 4. Validate probability range and finite value
    try:
        probability = float(implementation_probability)

        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            return {
                "authorized": False,
                "reason": "INVALID_PROBABILITY"
            }

    except (ValueError, TypeError, OverflowError):
        return {
            "authorized": False,
            "reason": "INVALID_PROBABILITY"
        }

    # 5. Apply confidence threshold
    if probability < IMPLEMENTATION_THRESHOLD:
        return {
            "authorized": False,
            "reason": "LOW_CONFIDENCE"
        }

    # 6. Validate editor context flag
    if not isinstance(editor_context_available, bool):
        return {
            "authorized": False,
            "reason": "INVALID_EDITOR_CONTEXT_FLAG"
        }

    if not editor_context_available:
        return {
            "authorized": False,
            "reason": "NO_EDITOR_CONTEXT"
        }

    # 7. Validate local edit clarity flag
    if not isinstance(local_edit_is_clear, bool):
        return {
            "authorized": False,
            "reason": "INVALID_EDIT_CLARITY_FLAG"
        }

    if not local_edit_is_clear:
        return {
            "authorized": False,
            "reason": "CLARIFICATION_REQUIRED"
        }

    # 8. All checks passed
    return {
        "authorized": True,
        "reason": "AUTHORIZED"
    }
