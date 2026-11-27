from pathlib import Path

import pytest

from src.agent_loop import run_agent
from src.errors import ToolArgumentError, ToolSecurityError
from src.planners import DuplicatePlanner, LoopPlanner, RulePlanner
from src.registry import build_registry

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = build_registry()


@pytest.mark.parametrize("expression", [
    "__import__('os').system('dir')",
    "open('secret.txt').read()",
    "(lambda: 1)()",
    "[x for x in range(5)]",
    "2**100",
])
def test_calculator_blocks_code(expression: str) -> None:
    with pytest.raises(ToolSecurityError):
        REGISTRY.execute("safe_calculator", {"expression": expression})


@pytest.mark.parametrize("filename", ["../secret.csv", "C:/secret.csv", "sales.txt"])
def test_csv_rejects_bad_filename(filename: str) -> None:
    with pytest.raises(ToolArgumentError):
        REGISTRY.execute("query_sales_csv", {"filename": filename, "operation": "count"})


def test_duplicate_call_stops() -> None:
    result = run_agent("repeat", DuplicatePlanner(), REGISTRY, ROOT / "outputs/test_trace.jsonl")
    assert result.error_type == "duplicate_call"


def test_max_steps_stops() -> None:
    result = run_agent("loop", LoopPlanner(), REGISTRY, ROOT / "outputs/test_trace.jsonl")
    assert result.error_type == "max_steps_exceeded"


def test_normal_calculation() -> None:
    result = run_agent("计算：6*7", RulePlanner(), REGISTRY, ROOT / "outputs/test_trace.jsonl")
    assert result.status == "completed"
    assert result.tool_results[-1]["value"] == 42
