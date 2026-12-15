
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PatchTarget(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    anchor: str = Field(
        min_length=1,
        max_length=2000
    )


class CodeEditProposal(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    operation: Literal["INSERT", "REPLACE", "DELETE"]

    language: str = Field(
        min_length=1,
        max_length=50
    )

    target: PatchTarget

    code: str = Field(
        max_length=10000
    )

    explanation: str = Field(
        min_length=1,
        max_length=500
    )

    expected_editor_revision: str = Field(
        min_length=1,
        max_length=128
    )

    requires_preview: Literal[True]

    @model_validator(mode="after")
    def validate_operation(self):

        if self.operation in {"INSERT", "REPLACE"}:
            if not self.code.strip():
                raise ValueError(
                    "INSERT and REPLACE require non-empty code."
                )

        if self.operation == "DELETE":
            if self.code.strip():
                raise ValueError(
                    "DELETE must not contain replacement code."
                )

        return self
