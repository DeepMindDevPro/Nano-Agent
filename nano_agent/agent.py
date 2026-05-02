"""Nano-Agent 核心：ReAct 循环。

ReAct (Reasoning + Acting) 范式:
    Thought  ->  Action  ->  Observation  ->  Thought  ->  ...  ->  Final Answer

本实现借助 OpenAI function calling 把 ReAct 的三个角色编码到消息流中：
  - Thought:      assistant.content         （模型的自然语言思考）
  - Action:       assistant.tool_calls      （模型决定调用哪个工具/参数）
  - Observation:  role="tool" 的消息        （工具执行后的返回结果）

循环在「模型不再发起 tool_calls」时结束，此时 assistant.content 即为 Final Answer。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .llm import LLMClient
from .tools import Tool, ToolResult


DEFAULT_SYSTEM_PROMPT = """你是 Nano-Agent，一个遵循 ReAct 思想的极简智能体。

你的工作循环严格遵循以下范式:
  1. Thought(思考): 先在自然语言中简要推理当前状态与下一步计划；
  2. Action(行动):  如果需要信息或操作环境，就调用一个可用工具(function call)；
  3. Observation(观察): 收到工具的结果后，结合它继续思考；
  4. 重复 1-3，直到你能给出最终答案；
  5. 给出最终答案时，不要再调用工具，直接用自然语言回答用户。

规则:
- 每轮最多只调用 1 个工具，除非必要。
- 工具返回的是真实结果，不要臆造；若失败要分析原因并调整方案。
- 文件操作使用工作区的相对路径更安全。
- 回答要简洁、可验证。"""


# ANSI 颜色
class C:
    RESET = "\033[0m"
    DIM = "\033[2m"
    BOLD = "\033[1m"
    CYAN = "\033[36m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    RED = "\033[31m"
    MAGENTA = "\033[35m"
    BLUE = "\033[34m"


class NanoAgent:
    """一个实现 ReAct 循环的极简 Agent。"""

    def __init__(
        self,
        llm: LLMClient,
        tools: list[Tool],
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_steps: int = 10,
        workspace_dir: str | Path = "./workspace",
        verbose: bool = True,
    ) -> None:
        self.llm = llm
        self.tools: dict[str, Tool] = {t.name: t for t in tools}
        self.max_steps = max_steps
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose

        # 注入工作区信息到 system prompt
        workspace_note = (
            f"\n\n## 当前工作区\n你工作在: `{self.workspace_dir}`\n"
            f"所有相对路径都相对于该目录解析。"
        )
        self.system_prompt = system_prompt + workspace_note

        # messages 使用 OpenAI 原生 dict 格式，保持极简
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt}
        ]

    # ---------- 公共 API ----------

    def add_user_message(self, text: str) -> None:
        """追加一条用户消息。"""
        self.messages.append({"role": "user", "content": text})

    async def run(self, task: str | None = None) -> str:
        """运行 ReAct 循环直到任务完成或达到最大步数。

        Args:
            task: 若提供，则作为新的用户消息追加。
        Returns:
            最终的文本答案（或错误/终止信息）。
        """
        if task is not None:
            self.add_user_message(task)

        for step in range(1, self.max_steps + 1):
            self._print_step_header(step)

            resp = await self.llm.generate(
                messages=self.messages,
                tools=list(self.tools.values()),
            )

            # ---- 记录 assistant 消息 (Thought + 可选 Action) ----
            assistant_msg = LLMClient.assistant_message_from_response(resp)
            self.messages.append(assistant_msg)

            # 打印 Thought
            if resp.content:
                self._print(f"{C.BOLD}{C.BLUE}🧠 Thought:{C.RESET}\n{resp.content}")

            # ---- 终止条件: 无 tool_calls -> 最终答案 ----
            if not resp.tool_calls:
                self._print(
                    f"\n{C.DIM}✓ 任务结束 | prompt_tokens={resp.prompt_tokens} "
                    f"completion_tokens={resp.completion_tokens}{C.RESET}"
                )
                return resp.content

            # ---- 执行工具 (Action -> Observation) ----
            for tc in resp.tool_calls:
                name = tc.function.name
                args = tc.function.arguments
                self._print(
                    f"\n{C.BOLD}{C.YELLOW}🔧 Action:{C.RESET} {C.CYAN}{name}{C.RESET}"
                    f"\n{C.DIM}   args={json.dumps(args, ensure_ascii=False)[:300]}{C.RESET}"
                )

                result = await self._invoke_tool(name, args)

                # 构造 Observation 消息
                obs_content = result.content if result.success else f"[ERROR] {result.error}"
                self.messages.append(
                    LLMClient.tool_result_message(tc.id, name, obs_content)
                )

                # 打印 Observation
                preview = obs_content
                if len(preview) > 400:
                    preview = preview[:400] + "..."
                icon = "✓" if result.success else "✗"
                color = C.GREEN if result.success else C.RED
                self._print(
                    f"{color}{icon} Observation:{C.RESET} {preview}"
                )

        # 步数耗尽
        msg = f"已达到最大步数 {self.max_steps}，任务未完成。"
        self._print(f"\n{C.YELLOW}⚠ {msg}{C.RESET}")
        return msg

    def get_history(self) -> list[dict[str, Any]]:
        """返回完整消息历史（用于调试/序列化）。"""
        return list(self.messages)

    # ---------- 内部方法 ----------

    async def _invoke_tool(self, name: str, args: dict[str, Any]) -> ToolResult:
        """调度工具执行，统一异常处理。"""
        tool = self.tools.get(name)
        if tool is None:
            return ToolResult(success=False, error=f"未知工具: {name}")
        try:
            return await tool.execute(**args)
        except TypeError as e:
            return ToolResult(success=False, error=f"参数错误: {e}")
        except Exception as e:
            import traceback

            return ToolResult(
                success=False,
                error=f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
            )

    def _print(self, text: str) -> None:
        if self.verbose:
            print(text)

    def _print_step_header(self, step: int) -> None:
        if not self.verbose:
            return
        print(
            f"\n{C.DIM}{'─' * 60}{C.RESET}\n"
            f"{C.BOLD}{C.MAGENTA}▶ Step {step}/{self.max_steps}{C.RESET}"
        )