"""工具白名单：模型只能看到并调用显式注册的工具。"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from .csv_tool import query_csv
from .errors import AgentLabError, ToolArgumentError, ToolExecutionError, ToolNotFoundError
from .safe_calculator import calculate
from .schemas import CSVQueryArgs, CalculatorArgs

MAX_RESULT_CHARS = 2_000


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    function: Callable[..., dict[str, Any]]

    def api_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        # 注册表本身就是允许执行的工具白名单。
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"工具重复注册：{spec.name}")
        self._tools[spec.name] = spec

    def api_tools(self) -> list[dict[str, Any]]:
        return [spec.api_schema() for spec in self._tools.values()]

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        spec = self._tools.get(name)
        if spec is None:
            raise ToolNotFoundError(f"工具未在白名单中：{name}")
        try:
            validated = spec.args_model.model_validate(arguments)
        except ValidationError as exc:
            first = exc.errors(include_url=False)[0]
            raise ToolArgumentError(
                f"参数校验失败：{first['loc']} {first['msg']}"
            ) from exc
        try:
            result = spec.function(**validated.model_dump())
        except AgentLabError:
            raise
        except Exception as exc:
            raise ToolExecutionError(
                f"工具执行失败：{type(exc).__name__}"
            ) from exc
        try:
            encoded = json.dumps(result, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ToolExecutionError("工具结果无法序列化为 JSON") from exc
        if len(encoded) > MAX_RESULT_CHARS:
            raise ToolExecutionError("工具结果超过 2000 字符限制")
        return result


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ToolSpec(
        name="safe_calculator",
        description="计算只含数字、括号和基本算术运算符的表达式。",
        args_model=CalculatorArgs,
        function=calculate,
    ))
    registry.register(ToolSpec(
        name="query_sales_csv",
        description="只读查询 data 目录中的小型销售 CSV，可筛选、计数和数值聚合。",
        args_model=CSVQueryArgs,
        function=query_csv,
    ))
    return registry
