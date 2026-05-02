"""Nano-Agent 快速开始示例。

演示 ReAct 循环: 让 Agent 在项目 workspace 目录内创建一个 Python 脚本并运行它。

LLM 配置通过 `.env` 文件加载（放在项目根 `Nano-Agent/.env`）:
    LOCAL_MODEL_API_KEY=xxxxxx            # API Key
    API_LLM_BASE_URL=http://host:port/v1  # OpenAI 兼容的 Base URL
    LLM_MODEL=qwen2.5-7b-instruct         # 模型名称

为了与 Mini-Agent 保持一致，这三个变量名**与** Mini-Agent 的 `.env` 完全兼容，
因此可直接复用同一份 `.env`。如果你也想用 NANO_* 前缀，也同时支持。

使用方法:
    cd /Users/gechunfa1/Documents/ai-code/Nano-Agent
    python examples/quickstart.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from nano_agent import BashTool, LLMClient, NanoAgent, ReadTool, WriteTool


# ---------------- 路径与 .env 加载 ----------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = PROJECT_ROOT / "workspace"
ENV_FILE = PROJECT_ROOT / ".env"

# override=False: 已经在 shell 里导出的变量优先；.env 作为兜底
load_dotenv(dotenv_path=ENV_FILE, override=False)


def _pick(*names: str, default: str = "") -> str:
    """按顺序从环境变量里取第一个非空值。"""
    for n in names:
        v = os.getenv(n, "").strip()
        if v:
            return v
    return default


# ---------------- LLM 配置 ----------------
# 兼容两套命名: Mini-Agent 原命名 + Nano-Agent 前缀命名
LLM_API_KEY = _pick("LOCAL_MODEL_API_KEY", "NANO_API_KEY", "OPENAI_API_KEY")
LLM_BASE_URL = _pick("API_LLM_BASE_URL", "NANO_API_BASE", default="https://api.openai.com/v1")
LLM_MODEL = _pick("LLM_MODEL", "NANO_MODEL", default="gpt-4o-mini")


async def main() -> None:
    if not LLM_API_KEY:
        print("❌ 未检测到 API Key。")
        print(f"   请在 {ENV_FILE} 中配置以下任意一组变量：")
        print("     LOCAL_MODEL_API_KEY / API_LLM_BASE_URL / LLM_MODEL")
        print("     或 NANO_API_KEY / NANO_API_BASE / NANO_MODEL")
        sys.exit(1)

    # 确保工作区存在
    WORKSPACE.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("🚀 Nano-Agent 快速开始")
    print("=" * 60)
    print(f"📁 工作区 : {WORKSPACE}")
    print(f"🌐 Base   : {LLM_BASE_URL}")
    print(f"🧠 Model  : {LLM_MODEL}")
    print(f"🔑 ApiKey : {LLM_API_KEY[:4]}***{LLM_API_KEY[-4:] if len(LLM_API_KEY) >= 8 else ''}")
    print("=" * 60 + "\n")

    llm = LLMClient(api_key=LLM_API_KEY, api_base=LLM_BASE_URL, model=LLM_MODEL)

    tools = [
        ReadTool(workspace_dir=WORKSPACE),
        WriteTool(workspace_dir=WORKSPACE),
        BashTool(workspace_dir=WORKSPACE),
    ]

    agent = NanoAgent(
        llm=llm,
        tools=tools,
        max_steps=8,
        workspace_dir=WORKSPACE,
    )

    task = (
        "请完成以下任务：\n"
        "1. 在工作区创建文件 `hello.py`，内容是一个打印 'Hello from Nano-Agent!' 的 Python 脚本；\n"
        "2. 使用 bash 工具运行 `python hello.py`，确认输出正确；\n"
        "3. 最后用一句话总结你做了什么。"
    )

    print("📝 任务:")
    print(task)
    print()

    answer = await agent.run(task)

    print("\n" + "=" * 60)
    print("✅ Final Answer:")
    print("=" * 60)
    print(answer)
    print(f"\n💡 任务产物保留在: {WORKSPACE}")


if __name__ == "__main__":
    asyncio.run(main())