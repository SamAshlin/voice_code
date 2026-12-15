
from intent_ml.patch_validator import validate_patch


def create_patch_preview(
    proposal,
    editor_code,
    current_editor_revision,
    expected_language
):
    validation = validate_patch(
        proposal,
        editor_code,
        current_editor_revision,
        expected_language
    )

    if not validation["valid"]:
        return {
            "valid": False,
            "reason": validation["reason"],
            "preview": None
        }

    patch = validation["proposal"]
    anchor = patch.target.anchor

    if editor_code.count(anchor) != 1:
        return {
            "valid": False,
            "reason": "ANCHOR_NOT_UNIQUE",
            "preview": None
        }

    start = editor_code.index(anchor)
    end = start + len(anchor)

    if patch.operation == "INSERT":
        new_code = (
            editor_code[:end]
            + "\n"
            + patch.code
            + editor_code[end:]
        )

    elif patch.operation == "REPLACE":
        new_code = (
            editor_code[:start]
            + patch.code
            + editor_code[end:]
        )

    elif patch.operation == "DELETE":
        new_code = (
            editor_code[:start]
            + editor_code[end:]
        )

    else:
        return {
            "valid": False,
            "reason": "UNSUPPORTED_OPERATION",
            "preview": None
        }

    return {
        "valid": True,
        "reason": "PREVIEW_READY",
        "preview": {
            "original_code": editor_code,
            "proposed_code": new_code,
            "operation": patch.operation,
            "explanation": patch.explanation,
            "expected_editor_revision": current_editor_revision
        }
    }


def apply_accepted_patch(
    preview,
    current_editor_revision,
    user_accepted
):
    if not isinstance(preview, dict):
        return {
            "applied": False,
            "reason": "INVALID_PREVIEW"
        }

    if user_accepted is not True:
        return {
            "applied": False,
            "reason": "USER_APPROVAL_REQUIRED"
        }

    required_fields = {
        "original_code",
        "proposed_code",
        "expected_editor_revision"
    }

    if not required_fields.issubset(preview):
        return {
            "applied": False,
            "reason": "INVALID_PREVIEW"
        }

    if not isinstance(current_editor_revision, str):
        return {
            "applied": False,
            "reason": "INVALID_EDITOR_REVISION"
        }

    if preview["expected_editor_revision"] != current_editor_revision:
        return {
            "applied": False,
            "reason": "STALE_EDITOR_REVISION"
        }

    if not isinstance(preview["original_code"], str):
        return {
            "applied": False,
            "reason": "INVALID_PREVIEW"
        }

    if not isinstance(preview["proposed_code"], str):
        return {
            "applied": False,
            "reason": "INVALID_PREVIEW"
        }

    if preview["proposed_code"] == preview["original_code"]:
        return {
            "applied": False,
            "reason": "NO_CHANGES"
        }

    return {
        "applied": True,
        "reason": "PATCH_APPLIED",
        "updated_code": preview["proposed_code"]
    }
