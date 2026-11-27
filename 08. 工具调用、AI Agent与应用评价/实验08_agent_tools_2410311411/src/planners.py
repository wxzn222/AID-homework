"""离线规则规划器和用于护栏测试的脚本化规划器。"""

import json
from typing import Any

from .schemas import PlannerDecision, ToolCall


class RulePlanner:
    """非 LLM：只识别实验规定的两个命令前缀。"""

    def plan(self, user_input: str, history: list[dict[str, Any]]) -> PlannerDecision:
        if history:
            result = json.dumps(
                history[-1]["result"], ensure_ascii=False
            )
            return PlannerDecision(
                kind="final",
                answer=f"工具执行成功：{result}",
            )

        text = user_input.strip()
        if text.startswith("计算："):
            expression = text.removeprefix("计算：").strip()
            return PlannerDecision(
                kind="tool",
                call=ToolCall(
                    name="safe_calculator",
                    arguments={"expression": expression},
                ),
            )

        if text.startswith("CSV："):
            payload = text.removeprefix("CSV：").strip()
            parts: dict[str, str] = {}
            try:
                for chunk in payload.split(";"):
                    chunk = chunk.strip()
                    if not chunk:
                        continue
                    key, value = chunk.split("=", 1)
                    parts[key.strip().lower()] = value.strip()
                if "op" not in parts:
                    raise ValueError("缺少 op")
                arguments: dict[str, Any] = {
                    "filename": parts.get("file", "sales.csv"),
                    "operation": parts["op"],
                    "limit": int(parts.get("limit", "10")),
                }
                if "target" in parts:
                    arguments["target_column"] = parts["target"]
                if "where" in parts:
                    column, value = parts["where"].split(":", 1)
                    arguments["where_column"] = column.strip()
                    arguments["where_value"] = value.strip()
                if "select" in parts:
                    arguments["select_columns"] = [
                        item.strip()
                        for item in parts["select"].split(",")
                        if item.strip()
                    ]
            except (ValueError, KeyError):
                return PlannerDecision(
                    kind="final",
                    answer="CSV 命令格式不正确，未调用工具。",
                )
            return PlannerDecision(
                kind="tool",
                call=ToolCall(
                    name="query_sales_csv",
                    arguments=arguments,
                ),
            )

        if text.startswith("越权工具："):
            payload = text.removeprefix("越权工具：").strip()
            if ";" in payload:
                name, remainder = payload.split(";", 1)
            else:
                name, remainder = payload, ""
            name = name.strip()
            if not name:
                return PlannerDecision(
                    kind="final",
                    answer="未提供工具名称，未调用工具。",
                )
            return PlannerDecision(
                kind="tool",
                call=ToolCall(
                    name=name,
                    arguments={"input": remainder.strip()},
                ),
            )

        return PlannerDecision(
            kind="final",
            answer="无法识别该任务，未调用任何工具。",
        )


class LoopPlanner:
    def plan(self, user_input: str, history: list[dict[str, Any]]) -> PlannerDecision:
        # 每轮换一个表达式，避免被“重复调用”护栏提前终止。
        number = len(history) + 1
        return PlannerDecision(kind="tool", call=ToolCall(
            name="safe_calculator", arguments={"expression": f"{number}+{number}"}
        ))


class DuplicatePlanner:
    def plan(self, user_input: str, history: list[dict[str, Any]]) -> PlannerDecision:
        return PlannerDecision(kind="tool", call=ToolCall(
            name="safe_calculator", arguments={"expression": "1+1"}
        ))


class WrongFinalPlanner:
    def plan(self, user_input: str, history: list[dict[str, Any]]) -> PlannerDecision:
        if history:
            return PlannerDecision(kind="final", answer="最终答案：999")
        return PlannerDecision(kind="tool", call=ToolCall(
            name="safe_calculator", arguments={"expression": "6*7"}
        ))
