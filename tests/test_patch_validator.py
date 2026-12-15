
import unittest

from intent_ml.patch_validator import validate_patch


class TestPatchValidator(unittest.TestCase):

    def setUp(self):
        self.editor_code = "count = 0\nprint(count)"
        self.revision = "revision-123"

        self.proposal = {
            "operation": "INSERT",
            "language": "python",
            "target": {"anchor": "count = 0"},
            "code": "for i in range(n):\n    count += 1",
            "explanation": "Adds a loop.",
            "expected_editor_revision": self.revision,
            "requires_preview": True
        }

    def validate(self, proposal=None, code=None, revision=None,
                 language="python"):
        return validate_patch(
            proposal or self.proposal,
            self.editor_code if code is None else code,
            self.revision if revision is None else revision,
            language
        )

    def test_valid_patch(self):
        result = self.validate()
        self.assertTrue(result["valid"])

    def test_stale_revision(self):
        result = self.validate(revision="revision-456")
        self.assertEqual(result["reason"], "STALE_EDITOR_REVISION")

    def test_anchor_missing(self):
        result = self.validate(
            code="print('hello')"
        )
        self.assertEqual(result["reason"], "ANCHOR_NOT_UNIQUE")

    def test_duplicate_anchor(self):
        result = self.validate(
            code="count = 0\ncount = 0"
        )
        self.assertEqual(result["reason"], "ANCHOR_NOT_UNIQUE")

    def test_language_mismatch(self):
        result = self.validate(language="java")
        self.assertEqual(result["reason"], "LANGUAGE_MISMATCH")

    def test_invalid_proposal(self):
        data = self.proposal.copy()
        data["operation"] = "EXECUTE"

        result = self.validate(proposal=data)
        self.assertFalse(result["valid"])

    def test_empty_editor(self):
        result = self.validate(code="")
        self.assertEqual(result["reason"], "EMPTY_EDITOR")

    def test_editor_too_large(self):
        result = self.validate(code="x" * 200001)
        self.assertEqual(result["reason"], "EDITOR_TOO_LARGE")


if __name__ == "__main__":
    unittest.main()
