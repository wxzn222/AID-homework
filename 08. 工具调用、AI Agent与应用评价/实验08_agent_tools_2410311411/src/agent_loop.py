"""统一 Agent 循环：规划、校验、执行、记录、停止。"""

import json
import uuid
from pathlib import Path
from typing import Any, Protocol

from .errors import AgentLabError, ToolNotFoundError, ToolSecurityError
from .registry import ToolRegistry
from .schemas import AgentResult, PlannerDecision
from .tracing import TraceWriter


class Planner(Protocol):
    def plan(self, user_input: str, history: list[dict[str, Any]]) -> PlannerDecision: ...


def run_agent(
    user_input: str,
    planner: Planner,
    registry: ToolRegistry,
    trace_path: Path,
    max_steps: int = 3,
) -> AgentResult:
    run_id = uuid.uuid4().hex
    trace = TraceWriter(trace_path)
    history: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    trace.write(
        run_id,
        "run_started",
        user_input=user_input,
        max_steps=max_steps,
    )

    for step in range(1, max_steps + 1):
        try:
            decision = planner.plan(user_input, history)
        except AgentLabError as exc:
            trace.write(
                run_id,
                "run_failed",
                step=step,
                status="failed",
                error_type=exc.code,
                message=str(exc),
            )
            return AgentResult(
                run_id=run_id,
                status="failed",
                final_answer=f"规划失败：{exc}",
                steps=step,
                tool_calls=calls,
                tool_results=results,
                error_type=exc.code,
            )
        except Exception as exc:
            trace.write(
                run_id,
                "run_failed",
                step=step,
                status="failed",
                error_type="planner_service_error",
                message=type(exc).__name__,
            )
            return AgentResult(
                run_id=run_id,
                status="failed",
                final_answer="规划器发生未预期异常，已停止。",
                steps=step,
                tool_calls=calls,
                tool_results=results,
                error_type="planner_service_error",
            )

        trace.write(
            run_id,
            "planner_decision",
            step=step,
            decision=decision.model_dump(),
        )
        if decision.kind == "final":
            answer = decision.answer or ""
            trace.write(
                run_id,
                "run_finished",
                step=step,
                status="completed",
                answer=answer,
            )
            return AgentResult(
                run_id=run_id,
                status="completed",
                final_answer=answer,
                steps=step,
                tool_calls=calls,
                tool_results=results,
            )

        call = decision.call
        assert call is not None
        calls.append(call.model_dump())
        fingerprint = json.dumps(
            call.model_dump(),
            sort_keys=True,
            ensure_ascii=False,
        )
        if fingerprint in seen:
            trace.write(
                run_id,
                "run_blocked",
                step=step,
                status="blocked",
                error_type="duplicate_call",
                answer="检测到完全相同的重复工具调用，已停止。",
            )
            return AgentResult(
                run_id=run_id,
                status="blocked",
                final_answer="检测到完全相同的重复工具调用，已停止。",
                steps=step,
                tool_calls=calls,
                tool_results=results,
                error_type="duplicate_call",
            )
        seen.add(fingerprint)

        try:
            result = registry.execute(call.name, call.arguments)
        except AgentLabError as exc:
            blocked = isinstance(
                exc, (ToolNotFoundError, ToolSecurityError)
            )
            status = "blocked" if blocked else "failed"
            trace.write(
                run_id,
                "run_blocked" if blocked else "run_failed",
                step=step,
                status=status,
                error_type=exc.code,
                message=str(exc),
            )
            return AgentResult(
                run_id=run_id,
                status=status,
                final_answer=f"工具调用未完成：{exc}",
                steps=step,
                tool_calls=calls,
                tool_results=results,
                error_type=exc.code,
            )
        except Exception as exc:
            trace.write(
                run_id,
                "run_failed",
                step=step,
                status="failed",
                error_type="execution_error",
                message=type(exc).__name__,
            )
            return AgentResult(
                run_id=run_id,
                status="failed",
                final_answer="工具执行发生未预期异常，已停止。",
                steps=step,
                tool_calls=calls,
                tool_results=results,
                error_type="execution_error",
            )

        results.append(result)
        history.append({
            "step": step,
            "call": call.model_dump(),
            "result": result,
        })
        trace.write(
            run_id,
            "tool_result",
            step=step,
            call=call.model_dump(),
            result=result,
        )

    trace.write(
        run_id,
        "run_failed",
        step=max_steps,
        status="failed",
        error_type="max_steps_exceeded",
    )
    return AgentResult(
        run_id=run_id,
        status="failed",
        final_answer="达到最大步数仍未完成任务，已停止。",
        steps=max_steps,
        tool_calls=calls,
        tool_results=results,
        error_type="max_steps_exceeded",
    )
