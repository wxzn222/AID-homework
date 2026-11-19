"""One schema is shared by local OCR and online VLM paths."""

from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DocumentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    document_type: Literal["receipt", "course_schedule"]
    invoice_no: str | None = None
    course_name: str | None = None
    date: str | None = None
    vendor: str | None = None
    teacher: str | None = None
    total: Decimal | None = Field(default=None, ge=0)
    time: str | None = None
    currency: str | None = None
    location: str | None = None

    @field_validator("date")
    @classmethod
    def valid_date(cls, value: str | None) -> str | None:
        if value is not None:
            datetime.strptime(value, "%Y-%m-%d")
        return value

    @model_validator(mode="after")
    def required_by_type(self) -> "DocumentRecord":
        if self.document_type == "receipt":
            required = (
                self.invoice_no,
                self.vendor,
                self.total,
                self.currency,
            )
        else:
            required = (self.course_name, self.teacher, self.time)
        if any(value is None for value in required):
            raise ValueError(
                f"missing required field for {self.document_type}"
            )
        return self


class GroundedAnswer(BaseModel):
    """A short answer must carry exact visible evidence lines."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    answer: str = Field(min_length=1)
    evidence_lines: list[str] = Field(min_length=1)
