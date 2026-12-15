
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from intent_ml.request_pipeline import process_instruction
from intent_ml.llm_service import generate_code_edit
from intent_ml.patch_service import create_patch_preview


app = FastAPI(title="Voice Coding Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class InstructionRequest(BaseModel):
    instruction: str = Field(min_length=1)
    editor_code: str = Field(min_length=1)
    language: str = Field(min_length=1)
    editor_revision: str = Field(min_length=1)
    local_edit_is_clear: bool = False


@app.get("/")
def home():
    return {
        "message": "Voice Coding Assistant API is running"
    }


@app.post("/api/process-instruction")
def process_voice_instruction(request: InstructionRequest):

    try:
        # Capture editor information for the Groq call.
        def llm_generator(instruction, editor_context):
            return generate_code_edit(
                instruction=instruction,
                editor_code=request.editor_code,
                language=request.language,
                editor_revision=request.editor_revision
            )

        # Run the ML classifier and authorization first.
        result = process_instruction(
            instruction=request.instruction,
            editor_context=request.editor_code,
            editor_context_available=bool(request.editor_code.strip()),
            local_edit_is_clear=request.local_edit_is_clear,
            llm_generator=llm_generator
        )

        # Rejected instructions must never reach Groq.
        if not result["authorized"]:
            return {
                "success": False,
                "prediction": result["prediction"],
                "reason": result["reason"],
                "llm_called": False,
                "preview": None
            }

        # Validate the generated proposal and prepare a preview.
        preview = create_patch_preview(
            proposal=result["generated_result"],
            editor_code=request.editor_code,
            current_editor_revision=request.editor_revision,
            expected_language=request.language
        )

        if not preview.get("valid"):
            return {
                "success": False,
                "prediction": result["prediction"],
                "reason": preview.get("reason", "INVALID_PATCH"),
                "llm_called": True,
                "preview": None
            }

        return {
            "success": True,
            "prediction": result["prediction"],
            "reason": "AUTHORIZED",
            "llm_called": True,
            "preview": preview
        }

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )
