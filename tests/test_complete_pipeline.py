
import unittest
from unittest.mock import Mock

from intent_ml.request_pipeline import process_instruction


class TestCompletePipeline(unittest.TestCase):

    def setUp(self):
        self.llm = Mock(return_value={"status": "generated"})
        self.editor_context = {
            "language": "python",
            "code": "count = 0"
        }

    def test_problem_level_never_calls_llm(self):
        result = process_instruction(
            "Write code for a happy number",
            self.editor_context,
            True,
            True,
            self.llm
        )

        self.assertFalse(result["authorized"])
        self.assertFalse(result["llm_called"])
        self.llm.assert_not_called()

    def test_explanation_never_calls_llm(self):
        result = process_instruction(
            "Explain how binary search works",
            self.editor_context,
            True,
            True,
            self.llm
        )

        self.assertFalse(result["authorized"])
        self.llm.assert_not_called()

    def test_ambiguous_never_calls_llm(self):
        result = process_instruction(
            "Make this code better",
            self.editor_context,
            True,
            True,
            self.llm
        )

        self.assertFalse(result["authorized"])
        self.llm.assert_not_called()

    def test_low_confidence_implementation_never_calls_llm(self):
        result = process_instruction(
            "Create a for loop from zero to n",
            self.editor_context,
            True,
            True,
            self.llm
        )

        self.assertFalse(result["authorized"])
        self.assertEqual(result["reason"], "LOW_CONFIDENCE")
        self.llm.assert_not_called()


if __name__ == "__main__":
    unittest.main()
