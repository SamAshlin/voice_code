
import os
import json

from dotenv import load_dotenv
from groq import Groq

from intent_ml.schemas import CodeEditProposal


load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)

if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is missing from .env")

client = Groq(api_key=GROQ_API_KEY)


def generate_code_edit(
    instruction: str,
    editor_code: str,
    language: str,
    editor_revision: str
):
    system_prompt = """
You are a code editing assistant.

Your job is to make ONLY the specific local code change
requested by the user.

Rules:
1. Never solve an entire programming problem.
2. Do not rewrite unrelated code.
3. Use only INSERT, REPLACE, or DELETE.
4. The target anchor must be copied exactly from the editor.
5. The anchor must occur exactly once in the editor.
6. INSERT means insert code immediately after the anchor.
7. REPLACE means replace the anchor.
8. DELETE means remove the anchor.
9. Return only valid JSON.
10. Always set requires_preview to true.

JSON structure:
{
  "operation": "INSERT",
  "language": "python",
  "target": {
    "anchor": "exact existing editor code"
  },
  "code": "generated code",
  "explanation": "brief explanation",
  "expected_editor_revision": "provided revision",
  "requires_preview": true
}
"""

    user_prompt = f"""
User instruction:
{instruction}

Programming language:
{language}

Editor revision:
{editor_revision}

Existing editor code:
{editor_code}
"""

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0,
        response_format={"type": "json_object"}
    )

    raw_result = response.choices[0].message.content

    try:
        result = json.loads(raw_result)

        # The backend owns the editor revision.
        # Never trust the revision returned by the LLM.
        result["expected_editor_revision"] = editor_revision

        proposal = CodeEditProposal.model_validate(result)
        
        return proposal.model_dump()
    except Exception as exc:
        raise ValueError(
            f"Groq returned an invalid code-edit proposal: {exc}"
        ) from exc
