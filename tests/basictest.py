
from intent_ml.llm_service import generate_code_edit

result = generate_code_edit(
    instruction="Insert a variable initialization for count",
    editor_code="n = 10",
    language="python",
    editor_revision="1"
)

print(result)
