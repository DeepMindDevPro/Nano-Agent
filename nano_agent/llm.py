"""极简的 LLM 客户端（OpenAI 兼容协议）。

使用标准 openai SDK，兼容 OpenAI / DeepSeek / Qwen / MiniMax / SiliconFlow 等
所有实现 OpenAI Chat Completions 协议的服务。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI


@dataclass
class FunctionCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolCall:
    id: str
    function: FunctionCall
    type: str = "function"


@dataclass
class LLMResponse:
    """LLM 返回的标准化结果。"""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient:
    """OpenAI 协议的异步 LLM 客户端。"""

    def __init__(
        self,
        api_key: str,
        api_base: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
    ) -> None:
        self.api_key = api_key
        self.api_base = api_base
        self.model = model
        self.temperature = temperature
        self.client = AsyncOpenAI(api_key=api_key, base_url=api_base)

    async def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
    ) -> LLMResponse:
        """调用 chat.completions，返回统一的 LLMResponse。

        Args:
            messages: OpenAI 格式的 messages 列表（包含 system/user/assistant/tool）
            tools: 工具列表，可以是 Tool 对象（带 to_openai_schema）或 dict
        """
        params: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }

        if tools:
            params["tools"] = [
                t.to_openai_schema() if hasattr(t, "to_openai_schema") else t
                for t in tools
            ]

        resp = await self.client.chat.completions.create(**params)
        choice = resp.choices[0]
        msg = choice.message

        tool_calls: list[ToolCall] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except Exception:
                    args = {"_raw": tc.function.arguments}
                tool_calls.append(
                    ToolCall(
                        id=tc.id,
                        function=FunctionCall(name=tc.function.name, arguments=args),
                    )
                )

        usage = getattr(resp, "usage", None)
        return LLMResponse(
            content=msg.content or "",
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason or "stop",
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )

    @staticmethod
    def assistant_message_from_response(resp: LLMResponse) -> dict[str, Any]:
        """将 LLMResponse 转换为一条 OpenAI 格式的 assistant message。

        这是 ReAct 循环保持多轮一致的关键：assistant 消息必须完整保留 tool_calls。
        """
        m: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
        if resp.tool_calls:
            m["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": json.dumps(tc.function.arguments, ensure_ascii=False),
                    },
                }
                for tc in resp.tool_calls
            ]
            # OpenAI 规范: 当存在 tool_calls 时 content 可为 None
            if not m["content"]:
                m["content"] = None
        return m

    @staticmethod
    def tool_result_message(tool_call_id: str, name: str, content: str) -> dict[str, Any]:
        """构造一条 OpenAI 格式的 tool role 消息(Observation)。"""
        return {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": name,
            "content": content,
        }