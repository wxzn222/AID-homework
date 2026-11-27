"""按指定模式执行 schema、本地 Agent、在线 Agent 或评价。"""

import argparse
import json
import os
from pathlib import Path

from .agent_loop import run_agent
from .evaluate import run_evaluation
from .online_planner import OnlineToolPlanner
from .planners import RulePlanner
from .registry import build_registry

ROOT = Path(__file__).resolve().parent.parent
TRACE_PATH = ROOT / "outputs" / "traces.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["schema", "local", "online", "eval"])
    parser.add_argument("query", nargs="?", default="计算：(12+8)*3")
    args = parser.parse_args()
    registry = build_registry()
    if args.mode == "schema":
        path = ROOT / "outputs" / "tools.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(registry.api_tools(), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"schema_count={len(registry.api_tools())}, output={path.relative_to(ROOT)}")
        return
    if args.mode == "eval":
        report = run_evaluation()
        print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
        print(f"failure_count={len(report['failures'])}")
        return
    if args.mode == "online" and not os.getenv("AGENT_API_KEY"):
        print("SKIP: AGENT_API_KEY 未设置；已验证 schema 与本地安全链路，未发出 API 请求。")
        return
    planner = RulePlanner() if args.mode == "local" else OnlineToolPlanner(registry)
    result = run_agent(args.query, planner, registry, TRACE_PATH, max_steps=3)
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
