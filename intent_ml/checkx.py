
from intent_ml.authorization import authorize_request


def test_clear_local_edit():
    result = authorize_request(
        "IMPLEMENTATION", 0.90, True, True
    )
    assert result["authorized"] is True


def test_problem_level_blocked():
    result = authorize_request(
        "PROBLEM_LEVEL", 0.99, True, True
    )
    assert result["authorized"] is False


def test_explanation_blocked():
    result = authorize_request(
        "EXPLANATION", 0.99, True, True
    )
    assert result["authorized"] is False


def test_low_confidence_blocked():
    result = authorize_request(
        "IMPLEMENTATION", 0.55, True, True
    )
    assert result["authorized"] is False


def test_no_editor_context():
    result = authorize_request(
        "IMPLEMENTATION", 0.90, False, True
    )
    assert result["authorized"] is False


def test_unclear_edit():
    result = authorize_request(
        "IMPLEMENTATION", 0.90, True, False
    )
    assert result["authorized"] is False
