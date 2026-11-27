"""OpenAI 兼容端点的原生 tools/tool_calls 规划器。"""

import json
import os
from typing import Any

import openai
from openai import OpenAI

from .errors import PlannerServiceError
from .registry import ToolRegistry
from .schemas import PlannerDecision, ToolCall


class OnlineToolPlanner:
    def __init__(self, registry: ToolRegistry) -> None:
        required = ["AGENT_API_KEY", "AGENT_BASE_URL", "AGENT_MODEL"]
        missing = [name for name in required if not os.getenv(name)]
        if missing:
            raise PlannerServiceError(f"缺少环境变量：{', '.join(missing)}")
        self.model = os.environ["AGENT_MODEL"]
        self.registry = registry
        # 密钥只从环境变量读取；超时与重试都有明确上限。
        self.client = OpenAI(api_key=os.environ["AGENT_API_KEY"],
                             base_url=os.environ["AGENT_BASE_URL"],
                             timeout=30.0, max_retries=1)
        self.messages: list[dict[str, Any]] = []
        self.pending_tool_call_id: str | None = None
        self.synced_history = 0

    def _call_api(self) -> Any:
        try:
            return self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=self.registry.api_tools(),
                tool_choice="auto",
                parallel_tool_calls=False,
                temperature=0,
            )
        except openai.AuthenticationError as exc:
            raise PlannerServiceError("在线规划器认证失败（401）") from exc
        except openai.NotFoundError as exc:
            raise PlannerServiceError("模型或端点不存在（404）") from exc
        except openai.RateLimitError as exc:
            raise PlannerServiceError("在线规划器请求过于频繁（429）") from exc
        except openai.APITimeoutError as exc:
            raise PlannerServiceError("在线规划器请求超时") from exc
        except openai.APIConnectionError as exc:
            raise PlannerServiceError("在线规划器连接失败") from exc
        except openai.APIStatusError as exc:
            raise PlannerServiceError(
                f"在线规划器返回异常状态码：{exc.status_code}"
            ) from exc

    def plan(self, user_input: str, history: list[dict[str, Any]]) -> PlannerDecision:
        if not self.messages:
            self.messages.extend([
                {
                    "role": "system",
                    "content": (
                        "你是受控工具规划器。只能使用提供的工具，"
                        "不得尝试读取文件、执行系统命令或联网。"
                    ),
                },
                {"role": "user", "content": user_input},
            ])

        if len(history) > self.synced_history:
            if self.pending_tool_call_id is None:
                raise PlannerServiceError(
                    "收到工具结果，但缺少 tool_call_id"
                )
            result = json.dumps(
                history[-1]["result"], ensure_ascii=False
            )
            self.messages.append({
                "role": "tool",
                "tool_call_id": self.pending_tool_call_id,
                "content": result[:2000],
            })
            self.synced_history = len(history)
            self.pending_tool_call_id = None

        response = self._call_api()
        if not response.choices:
            raise PlannerServiceError("在线规划器没有返回候选回复")
        message = response.choices[0].message
        tool_calls = message.tool_calls or []
        if len(tool_calls) > 1:
            raise PlannerServiceError("在线规划器返回了多个工具调用")
        if tool_calls:
            item = tool_calls[0]
            self.pending_tool_call_id = item.id
            self.messages.append({
                "role": "assistant",
                "content": message.content,
                "tool_calls": [{
                    "id": item.id,
                    "type": "function",
                    "function": {
                        "name": item.function.name,
                        "arguments": item.function.arguments,
                    },
                }],
            })
            try:
                arguments = json.loads(item.function.arguments)
            except json.JSONDecodeError as exc:
                raise PlannerServiceError(
                    "模型返回的工具参数不是合法 JSON"
                ) from exc
            if not isinstance(arguments, dict):
                raise PlannerServiceError(
                    "模型返回的工具参数必须是 JSON 对象"
                )
            return PlannerDecision(
                kind="tool",
                call=ToolCall(
                    name=item.function.name,
                    arguments=arguments,
                ),
            )

        answer = (message.content or "").strip()
        if not answer:
            raise PlannerServiceError("在线规划器未返回工具调用或文本")
        answer = answer[:1000]
        self.messages.append({"role": "assistant", "content": answer})
        return PlannerDecision(kind="final", answer=answer)
