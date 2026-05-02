# Nano-Agent

> 一个约 **630 行代码**、实现 **ReAct** 思想的极简 Agent。

参考 [Mini-Agent](https://github.com/MiniMax-AI/Mini-Agent) 剥离所有非核心功能（MCP / ACP / Skills / 日志 / 重试 / 配置系统 / token 总结……），只保留 ReAct 的本质：

```
Thought  →  Action  →  Observation  →  Thought  →  …  →  Final Answer
```

---

## 项目结构

```
Nano-Agent/
├── nano_agent/
│   ├── __init__.py       (17)  # 包导出
│   ├── agent.py         (189)  # NanoAgent: ReAct 主循环
│   ├── llm.py           (137)  # OpenAI 兼容异步 LLM 客户端
│   └── tools.py         (183)  # Tool 基类 + Read/Write/Bash
├── examples/
│   └── quickstart.py    (110)  # 入门示例
├── workspace/                  # Agent 运行产物（.gitignore）
├── .env                        # LLM 配置（.gitignore）
├── .env.example                # 配置模板
├── .gitignore
└── README.md
```

---

## ReAct 怎么落地？

把 ReAct 三角色**原生映射**到 OpenAI Chat Completions 消息结构：

| ReAct       | 映射字段                            |
| ----------- | ----------------------------------- |
| Thought     | `assistant.content`                 |
| Action      | `assistant.tool_calls` (function)   |
| Observation | `role="tool"` 消息                  |

主循环（`nano_agent/agent.py`）：

```python
for step in range(1, max_steps + 1):
    resp = await llm.generate(messages, tools=tools)   # Thought + 可选 Action
    messages.append(assistant_message(resp))
    if not resp.tool_calls:                            # 无新 Action → 结束
        return resp.content                            # = Final Answer
    for tc in resp.tool_calls:                         # 执行 Action
        result = await tools[tc.name].execute(**tc.args)
        messages.append(tool_message(tc.id, result))   # 写回 Observation
```

---

## 快速开始

### 1. 安装依赖

```bash
pip install openai python-dotenv
```

### 2. 配置 LLM

复制模板并填写（兼容 OpenAI / DeepSeek / Qwen / MiniMax 等任何 OpenAI 协议服务）：

```bash
cp .env.example .env
# 编辑 .env
```

`.env` 字段（与 Mini-Agent 完全兼容，可共用同一份）：

```ini
LOCAL_MODEL_API_KEY=sk-xxx
API_LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

### 3. 运行

```bash
python examples/quickstart.py
```

你会看到 Agent 在 `workspace/` 里写出 `hello.py`、用 bash 运行它、再给出总结，全流程以 `Thought → Action → Observation` 打印。

---

## 作为库使用

```python
import asyncio
from nano_agent import NanoAgent, LLMClient, BashTool, ReadTool, WriteTool

async def main():
    llm = LLMClient(api_key="sk-xxx", model="gpt-4o-mini")
    agent = NanoAgent(
        llm=llm,
        tools=[ReadTool("./ws"), WriteTool("./ws"), BashTool("./ws")],
        max_steps=10,
        workspace_dir="./ws",
    )
    print(await agent.run("统计当前目录下 .py 文件的行数"))

asyncio.run(main())
```

## 扩展自定义工具

继承 `Tool`，实现 4 个属性/方法：

```python
from nano_agent import Tool, ToolResult

class WebSearchTool(Tool):
    name = "web_search"
    description = "搜索关键字并返回摘要"
    parameters = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    async def execute(self, **kwargs) -> ToolResult:
        return ToolResult(success=True, content="...")
```

加入 `NanoAgent(tools=[...])` 即可被模型自动调用。