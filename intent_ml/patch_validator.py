
from intent_ml.schemas import CodeEditProposal


MAX_EDITOR_SIZE = 200_000


def validate_patch(
    proposal,
    editor_code,
    current_editor_revision,
    expected_language
):
    # 1. Validate the structured proposal
    try:
        if isinstance(proposal, CodeEditProposal):
            patch = proposal
        else:
            patch = CodeEditProposal.model_validate(proposal)

    except Exception as exc:
        return {
            "valid": False,
            "reason": "INVALID_PROPOSAL",
            "details": str(exc)
        }

    # 2. Validate editor context
    if not isinstance(editor_code, str):
        return {"valid": False, "reason": "INVALID_EDITOR_CONTENT"}

    if len(editor_code) > MAX_EDITOR_SIZE:
        return {"valid": False, "reason": "EDITOR_TOO_LARGE"}

    if not isinstance(current_editor_revision, str):
        return {"valid": False, "reason": "INVALID_EDITOR_REVISION"}

    if not isinstance(expected_language, str):
        return {"valid": False, "reason": "INVALID_LANGUAGE"}

    if not editor_code.strip():
        return {"valid": False, "reason": "EMPTY_EDITOR"}

    # 3. Prevent stale edits
    if patch.expected_editor_revision != current_editor_revision:
        return {"valid": False, "reason": "STALE_EDITOR_REVISION"}

    # 4. Verify programming language
    if patch.language.casefold() != expected_language.casefold():
        return {"valid": False, "reason": "LANGUAGE_MISMATCH"}

    # 5. Verify exact anchor
    anchor = patch.target.anchor

    if editor_code.count(anchor) != 1:
        return {
            "valid": False,
            "reason": "ANCHOR_NOT_UNIQUE"
        }

    # 6. Return validated proposal
    return {
        "valid": True,
        "reason": "PATCH_VALIDATED",
        "proposal": patch
    }
