"""极简工具集实现。

每个工具都继承 Tool 基类，提供:
- name/description/parameters: 用于生成 OpenAI function-calling schema
- execute(**kwargs): 实际执行逻辑，返回 ToolResult
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ToolResult:
    """工具执行结果。"""

    success: bool
    content: str = ""
    error: str | None = None


class Tool:
    """工具基类。"""

    name: str = ""
    description: str = ""
    parameters: dict[str, Any] = {}

    async def execute(self, **kwargs: Any) -> ToolResult:  # pragma: no cover
        raise NotImplementedError

    def to_openai_schema(self) -> dict[str, Any]:
        """转为 OpenAI function calling schema。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _resolve_path(workspace: Path, path: str) -> Path:
    """将路径解析为工作区内的绝对路径；若为相对路径则拼接 workspace。"""
    p = Path(path)
    if not p.is_absolute():
        p = workspace / p
    return p.resolve()


class ReadTool(Tool):
    """读取文本文件。"""

    name = "read_file"
    description = "读取指定路径的文本文件内容。路径可以是相对工作区的路径或绝对路径。"
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "要读取的文件路径",
            },
        },
        "required": ["path"],
    }

    def __init__(self, workspace_dir: str | Path = "./workspace") -> None:
        self.workspace = Path(workspace_dir).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

    async def execute(self, **kwargs: Any) -> ToolResult:
        path = kwargs.get("path", "")
        try:
            fp = _resolve_path(self.workspace, path)
            if not fp.exists():
                return ToolResult(success=False, error=f"文件不存在: {fp}")
            if not fp.is_file():
                return ToolResult(success=False, error=f"路径不是文件: {fp}")
            text = fp.read_text(encoding="utf-8")
            return ToolResult(success=True, content=text)
        except Exception as e:
            return ToolResult(success=False, error=f"{type(e).__name__}: {e}")


class WriteTool(Tool):
    """写入/覆盖文本文件。"""

    name = "write_file"
    description = "将内容写入指定路径的文件（存在则覆盖，不存在则创建，会自动创建父目录）。"
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "目标文件路径",
            },
            "content": {
                "type": "string",
                "description": "要写入的文本内容",
            },
        },
        "required": ["path", "content"],
    }

    def __init__(self, workspace_dir: str | Path = "./workspace") -> None:
        self.workspace = Path(workspace_dir).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

    async def execute(self, **kwargs: Any) -> ToolResult:
        path = kwargs.get("path", "")
        content = kwargs.get("content", "")
        try:
            fp = _resolve_path(self.workspace, path)
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")
            return ToolResult(success=True, content=f"已写入 {fp} ({len(content)} chars)")
        except Exception as e:
            return ToolResult(success=False, error=f"{type(e).__name__}: {e}")


class BashTool(Tool):
    """在 shell 中执行命令。"""

    name = "bash"
    description = (
        "在用户工作区中执行一条 shell 命令，返回 stdout/stderr。"
        "禁止执行交互式或危险命令(例如 rm -rf /)。默认 30 秒超时。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "要执行的 shell 命令",
            },
            "timeout": {
                "type": "integer",
                "description": "超时时间(秒)，默认 30",
                "default": 30,
            },
        },
        "required": ["command"],
    }

    def __init__(self, workspace_dir: str | Path = "./workspace") -> None:
        self.workspace = Path(workspace_dir).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

    async def execute(self, **kwargs: Any) -> ToolResult:
        command = kwargs.get("command", "")
        timeout = int(kwargs.get("timeout", 30))
        if not command.strip():
            return ToolResult(success=False, error="command 不能为空")
        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                cwd=str(self.workspace),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except asyncio.TimeoutError:
                proc.kill()
                return ToolResult(success=False, error=f"命令超时({timeout}s)")

            out = stdout.decode("utf-8", errors="replace")
            err = stderr.decode("utf-8", errors="replace")
            ok = proc.returncode == 0
            body = ""
            if out:
                body += f"[stdout]\n{out}"
            if err:
                body += f"\n[stderr]\n{err}"
            body += f"\n[exit_code] {proc.returncode}"
            if ok:
                return ToolResult(success=True, content=body.strip())
            return ToolResult(success=False, error=body.strip())
        except Exception as e:
            return ToolResult(success=False, error=f"{type(e).__name__}: {e}")