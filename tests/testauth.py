
import math
import unittest

from intent_ml.authorization import authorize_request


class TestAuthorization(unittest.TestCase):

    def test_clear_implementation_is_authorized(self):
        result = authorize_request(
            "IMPLEMENTATION", 0.95, True, True
        )
        self.assertTrue(result["authorized"])
        self.assertEqual(result["reason"], "AUTHORIZED")

    def test_exact_threshold_is_authorized(self):
        result = authorize_request(
            "IMPLEMENTATION", 0.90, True, True
        )
        self.assertTrue(result["authorized"])

    def test_problem_level_is_blocked(self):
        result = authorize_request(
            "PROBLEM_LEVEL", 0.99, True, True
        )
        self.assertFalse(result["authorized"])
        self.assertEqual(result["reason"], "NOT_IMPLEMENTATION")

    def test_explanation_is_blocked(self):
        result = authorize_request(
            "EXPLANATION", 0.99, True, True
        )
        self.assertFalse(result["authorized"])

    def test_ambiguous_is_blocked(self):
        result = authorize_request(
            "AMBIGUOUS", 0.99, True, True
        )
        self.assertFalse(result["authorized"])

    def test_low_confidence_is_blocked(self):
        result = authorize_request(
            "IMPLEMENTATION", 0.89, True, True
        )
        self.assertFalse(result["authorized"])
        self.assertEqual(result["reason"], "LOW_CONFIDENCE")

    def test_missing_editor_context_is_blocked(self):
        result = authorize_request(
            "IMPLEMENTATION", 0.95, False, True
        )
        self.assertFalse(result["authorized"])
        self.assertEqual(result["reason"], "NO_EDITOR_CONTEXT")

    def test_unclear_edit_is_blocked(self):
        result = authorize_request(
            "IMPLEMENTATION", 0.95, True, False
        )
        self.assertFalse(result["authorized"])
        self.assertEqual(result["reason"], "CLARIFICATION_REQUIRED")

    def test_invalid_labels_are_blocked(self):
        for label in ["UNKNOWN", None, 123]:
            with self.subTest(label=label):
                result = authorize_request(label, 0.99, True, True)
                self.assertFalse(result["authorized"])
                self.assertEqual(result["reason"], "INVALID_LABEL")

    def test_invalid_probabilities_are_blocked(self):
        invalid_values = [
            None,
            float("nan"),
            float("inf"),
            float("-inf"),
            -0.1,
            1.1,
            True
        ]

        for probability in invalid_values:
            with self.subTest(probability=probability):
                result = authorize_request(
                    "IMPLEMENTATION", probability, True, True
                )
                self.assertFalse(result["authorized"])
                self.assertEqual(result["reason"], "INVALID_PROBABILITY")

    def test_invalid_context_flags_are_blocked(self):
        result = authorize_request(
            "IMPLEMENTATION", 0.95, "yes", True
        )
        self.assertFalse(result["authorized"])
        self.assertEqual(
            result["reason"], "INVALID_EDITOR_CONTEXT_FLAG"
        )

    def test_invalid_clarity_flags_are_blocked(self):
        result = authorize_request(
            "IMPLEMENTATION", 0.95, True, 1
        )
        self.assertFalse(result["authorized"])
        self.assertEqual(
            result["reason"], "INVALID_EDIT_CLARITY_FLAG"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
