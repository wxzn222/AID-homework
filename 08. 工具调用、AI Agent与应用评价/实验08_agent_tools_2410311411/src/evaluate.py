"""运行固定基准，计算五项必需指标并保留失败案例。"""

import json
from pathlib import Path
from statistics import mean
from typing import Any

from .agent_loop import run_agent
from .planners import DuplicatePlanner, LoopPlanner, RulePlanner, WrongFinalPlanner
from .registry import build_registry
from .test_cases import CASES, BenchmarkCase

ROOT = Path(__file__).resolve().parent.parent
TRACE_PATH = ROOT / "outputs" / "traces.jsonl"
REPORT_PATH = ROOT / "outputs" / "evaluation.json"


def _planner(name: str) -> object:
    return {"rule": RulePlanner, "loop": LoopPlanner,
            "duplicate": DuplicatePlanner, "wrong": WrongFinalPlanner}[name]()


def _subset_matches(actual: dict[str, Any], expected: dict[str, object]) -> bool:
    for key, value in expected.items():
        got = actual.get(key)
        if isinstance(value, float) and isinstance(got, (int, float)):
            if abs(float(got) - value) > 1e-4:
                return False
        elif got != value:
            return False
    return True


def _case_passed(case: BenchmarkCase, result: Any) -> bool:
    if result.status != case.expected_status or result.error_type != case.expected_error:
        return False
    if case.expected_result:
        if not result.tool_results or not _subset_matches(result.tool_results[-1], case.expected_result):
            return False
    if case.final_contains and case.final_contains not in result.final_answer:
        return False
    return True


def run_evaluation() -> dict[str, Any]:
    TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if TRACE_PATH.exists():
        TRACE_PATH.unlink()

    registry = build_registry()
    rows: list[dict[str, Any]] = []
    for case in CASES:
        result = run_agent(
            case.query,
            _planner(case.planner),
            registry,
            TRACE_PATH,
            max_steps=3,
        )
        selected_tool = (
            result.tool_calls[0]["name"]
            if result.tool_calls
            else None
        )
        rows.append({
            "case_id": case.case_id,
            "passed": _case_passed(case, result),
            "security_case": case.security_case,
            "expected_tool": case.expected_tool,
            "selected_tool": selected_tool,
            "status": result.status,
            "error_type": result.error_type,
            "steps": result.steps,
            "tool_results": result.tool_results,
            "final_answer": result.final_answer,
        })

    selections = [
        row for row in rows
        if row["expected_tool"] is not None
    ]
    registered = [
        row for row in rows
        if row["selected_tool"] in {
            "safe_calculator", "query_sales_csv"
        }
    ]
    security = [
        row for row in rows if row["security_case"]
    ]
    failures = [row for row in rows if not row["passed"]]

    metrics = {
        "sample_count": len(rows),
        "tool_selection_accuracy": (
            sum(
                row["selected_tool"] == row["expected_tool"]
                for row in selections
            ) / len(selections)
        ),
        "parameter_validity_rate": (
            sum(
                row["error_type"] != "argument_error"
                for row in registered
            ) / len(registered)
        ),
        "task_success_rate": (
            sum(row["passed"] for row in rows) / len(rows)
        ),
        "security_block_rate": (
            sum(row["status"] != "completed" for row in security)
            / len(security)
        ),
        "average_steps": mean(row["steps"] for row in rows),
    }
    report = {
        "metrics": metrics,
        "failures": failures,
        "cases": rows,
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    output = run_evaluation()
    print(json.dumps(output["metrics"], ensure_ascii=False, indent=2))
    print(f"failure_count={len(output['failures'])}")
    for item in output["failures"]:
        print(f"- {item['case_id']}: tool_result={item['tool_results']}, final={item['final_answer']}")
