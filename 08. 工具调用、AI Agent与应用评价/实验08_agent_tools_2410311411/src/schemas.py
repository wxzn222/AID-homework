"""工具参数、规划决策与运行结果的数据契约。"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CalculatorArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    expression: str = Field(min_length=1, max_length=120)


class CSVQueryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    filename: str = Field(pattern=r"^[\w.-]+\.csv$", max_length=80)
    operation: Literal["filter", "count", "sum", "mean", "min", "max"]
    target_column: str | None = Field(default=None, max_length=40)
    where_column: str | None = Field(default=None, max_length=40)
    where_value: str | None = Field(default=None, max_length=80)
    select_columns: list[str] = Field(default_factory=list, max_length=5)
    limit: int = Field(default=10, ge=1, le=20)

    @model_validator(mode="after")
    def check_cross_fields(self) -> "CSVQueryArgs":
        if (self.where_column is None) != (self.where_value is None):
            raise ValueError("where_column 与 where_value 必须同时提供")
        if (
            self.operation in {"sum", "mean", "min", "max"}
            and not self.target_column
        ):
            raise ValueError(
                f"{self.operation} 操作必须提供 target_column"
            )
        return self


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str = Field(min_length=1, max_length=64)
    arguments: dict[str, Any]


class PlannerDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    kind: Literal["tool", "final"]
    call: ToolCall | None = None
    answer: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def check_decision(self) -> "PlannerDecision":
        if self.kind == "tool" and self.call is None:
            raise ValueError("tool 决策必须包含 call")
        if self.kind == "final" and self.answer is None:
            raise ValueError("final 决策必须包含 answer")
        return self


class AgentResult(BaseModel):
    run_id: str
    status: Literal["completed", "blocked", "failed"]
    final_answer: str
    steps: int
    tool_calls: list[dict[str, Any]]
    tool_results: list[dict[str, Any]] = Field(default_factory=list)
    error_type: str | None = None
