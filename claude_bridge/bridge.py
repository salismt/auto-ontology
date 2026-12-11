# /// script
# requires-python = ">=3.11"
# dependencies = ["claude-agent-sdk==0.2.191"]
# ///
"""OpenAI-compatible chat endpoint backed by the Claude Agent SDK.

Lets Auto Ontology use Claude through a local Claude Code login (or
ANTHROPIC_API_KEY) instead of a hosted OpenAI-compatible endpoint. Run on the
host:  BRIDGE_API_KEY=... uv run claude_bridge/bridge.py

Point a model triplet at it with a name that starts with ``openai/`` and
contains ``claude`` (e.g. ``openai/claude-sonnet-5-5``): Auto Ontology then uses
its OpenAI client and tool-calling structured output (utils/llm_invoke.py).

Only POST /v1/chat/completions (non-streaming, optional ``tools``) and
GET /health are served. Each request is stateless: the conversation is
rendered into one prompt. Tool calls come back as JSON constrained by a schema
built from the caller's tools, then reshaped into OpenAI ``tool_calls``.
Claude Code's own tools, settings, hooks, plugins and MCP servers are all off.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from contextlib import aclosing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

HOST = os.environ.get("BRIDGE_HOST", "127.0.0.1")
PORT = int(os.environ.get("BRIDGE_PORT", "4010"))
API_KEY = os.environ.get("BRIDGE_API_KEY", "")
CONCURRENCY = int(os.environ.get("BRIDGE_CONCURRENCY", "3"))
TIMEOUT_S = float(os.environ.get("BRIDGE_TIMEOUT_S", "110"))
# The SDK runs structured output through this tool; nothing else may be live.
ALLOWED_LIVE_TOOLS = {"StructuredOutput"}

_slots = threading.BoundedSemaphore(CONCURRENCY)
_workdir = tempfile.mkdtemp(prefix="claude-bridge-")


class BridgeError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


# --------------------------------------------------------------------------
# Request -> prompt
# --------------------------------------------------------------------------


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # OpenAI content parts
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content)


def render(messages: list[dict[str, Any]]) -> tuple[str, str]:
    """Split OpenAI messages into (system prompt, transcript prompt)."""
    system: list[str] = []
    turns: list[str] = []
    for m in messages:
        role = m.get("role")
        if role in ("system", "developer"):
            system.append(_text(m.get("content")))
        elif role == "user":
            turns.append(f"<user>\n{_text(m.get('content'))}\n</user>")
        elif role == "assistant":
            body = _text(m.get("content"))
            calls = [
                {
                    "id": c.get("id"),
                    "name": c["function"]["name"],
                    "arguments": json.loads(c["function"].get("arguments") or "{}"),
                }
                for c in m.get("tool_calls") or []
            ]
            if calls:
                body += ("\n" if body else "") + "tool_calls: " + json.dumps(calls)
            turns.append(f"<assistant>\n{body}\n</assistant>")
        elif role == "tool":
            turns.append(
                f'<tool_result tool_call_id="{m.get("tool_call_id")}">\n'
                f"{_text(m.get('content'))}\n</tool_result>"
            )
    return "\n\n".join(system), "\n\n".join(turns)


def forced_tool(tool_choice: Any) -> str | None:
    if isinstance(tool_choice, dict):
        return tool_choice.get("function", {}).get("name")
    return None


def call_required(
    tools: list[dict[str, Any]], tool_choice: Any, parallel_tool_calls: Any = None
) -> bool:
    """Whether the reply must call a tool.

    True when a tool is forced or ``tool_choice`` is "required", and when one tool
    is offered with ``parallel_tool_calls: false``. That last pair is what
    LangChain's ``with_structured_output(method="function_calling")`` sends; Auto
    Ontology also drops ``tool_choice`` for Claude (llm_invoke.py), so it is the
    only signal left. A plain one-tool agent loop sends neither and may answer
    in text.
    """
    return (
        bool(forced_tool(tool_choice))
        or tool_choice in ("required", "any")
        or (len(tools) == 1 and parallel_tool_calls is False)
    )


def tool_schema(
    tools: list[dict[str, Any]],
    tool_choice: Any = None,
    parallel_tool_calls: Any = None,
) -> dict[str, Any]:
    """JSON schema for a reply that is text and/or calls to the given tools.

    The constraint, not the prompt, enforces the call rules: ``minItems: 1`` when
    a call is required, ``maxItems: 1`` when parallel calls are off.
    """
    forced = forced_tool(tool_choice)
    if forced:
        tools = [t for t in tools if t["function"]["name"] == forced] or tools
    variants = [
        {
            "type": "object",
            "properties": {
                "name": {"const": t["function"]["name"]},
                "arguments": t["function"].get("parameters") or {"type": "object"},
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        }
        for t in tools
    ]
    calls: dict[str, Any] = {"type": "array", "items": {"anyOf": variants}}
    if call_required(tools, tool_choice, parallel_tool_calls):
        calls["minItems"] = 1
    if parallel_tool_calls is False:
        calls["maxItems"] = 1
    return {
        "type": "object",
        "properties": {
            "content": {"type": "string"},
            "tool_calls": calls,
        },
        "required": ["content", "tool_calls"],
        "additionalProperties": False,
    }


def tool_instructions(
    tools: list[dict[str, Any]], tool_choice: Any, parallel_tool_calls: Any = None
) -> str:
    lines = [
        "You can call these tools. Reply with JSON: `content` holds any text "
        "for the user, `tool_calls` lists the calls to make now."
    ]
    for t in tools:
        f = t["function"]
        lines.append(f"- {f['name']}: {f.get('description', '').strip()}")
    forced = forced_tool(tool_choice)
    if forced:
        lines.append(f"You must call `{forced}`.")
    elif call_required(tools, tool_choice, parallel_tool_calls):
        lines.append("You must call a tool.")
    else:
        lines.append("Leave `tool_calls` empty when no call is needed.")
    return "\n".join(lines)


def model_name(requested: str) -> str:
    return requested.split("/", 1)[1] if requested.startswith("openai/") else requested


# --------------------------------------------------------------------------
# Claude call (the only part that touches the SDK)
# --------------------------------------------------------------------------


def call_claude(
    system: str, prompt: str, model: str, schema: dict[str, Any] | None
) -> tuple[Any, dict[str, int]]:
    """Return (text or structured object, usage). Raises BridgeError."""
    import anyio
    from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, SystemMessage, query
    from claude_agent_sdk._errors import ClaudeSDKError

    options = ClaudeAgentOptions(
        model=model,
        system_prompt=system or None,
        tools=[],
        setting_sources=[],
        strict_mcp_config=True,
        mcp_servers={},
        plugins=[],
        cwd=_workdir,
        max_turns=6,  # each failed structured-output check uses a turn
        permission_mode="default",
        output_format={"type": "json_schema", "schema": schema} if schema else None,
    )

    async def run() -> tuple[Any, dict[str, int]]:
        with anyio.fail_after(TIMEOUT_S):
            return await _consume()

    async def _consume() -> tuple[Any, dict[str, int]]:
        # aclosing: leaving the loop early (return or raise) must close the
        # stream here, in this task, so the CLI subprocess is shut down now.
        async with aclosing(query(prompt=prompt, options=options)) as stream:
            return await _read(stream)

    async def _read(stream: Any) -> tuple[Any, dict[str, int]]:
        async for m in stream:
            if isinstance(m, SystemMessage) and m.subtype == "init":
                live = set(m.data.get("tools") or [])
                if live - ALLOWED_LIVE_TOOLS or m.data.get("mcp_servers"):
                    raise BridgeError(500, f"refusing: live tools {sorted(live)}")
            if isinstance(m, ResultMessage):
                if m.is_error:
                    # result is empty for errors such as max turns; name the subtype.
                    msg = m.result or f"Claude run ended with {m.subtype}"
                    print(f"claude error: {msg} (turns {m.num_turns})", flush=True)
                    raise BridgeError(_status_for(msg), msg)
                u = m.usage or {}
                usage = {
                    "prompt_tokens": int(u.get("input_tokens", 0))
                    + int(u.get("cache_read_input_tokens", 0))
                    + int(u.get("cache_creation_input_tokens", 0)),
                    "completion_tokens": int(u.get("output_tokens", 0)),
                }
                if schema:
                    if m.structured_output is None:
                        raise BridgeError(502, "no structured output returned")
                    return m.structured_output, usage
                return m.result or "", usage
        raise BridgeError(502, "no result from Claude")

    try:
        return anyio.run(run)
    except BridgeError:
        raise
    except TimeoutError as e:
        raise BridgeError(504, "Claude call timed out") from e
    except ClaudeSDKError as e:
        raise BridgeError(_status_for(str(e)), str(e)) from e


def _status_for(message: str) -> int:
    low = message.lower()
    if "not logged in" in low or "login" in low or "auth" in low:
        return 401
    if "limit" in low or "quota" in low or "overloaded" in low or "429" in low:
        return 429
    return 502


# --------------------------------------------------------------------------
# Response shaping
# --------------------------------------------------------------------------


def complete(body: dict[str, Any]) -> dict[str, Any]:
    messages = body.get("messages") or []
    tools = [t for t in body.get("tools") or [] if t.get("type") == "function"]
    system, prompt = render(messages)
    schema = None
    if tools and body.get("tool_choice") != "none":
        choice, parallel = body.get("tool_choice"), body.get("parallel_tool_calls")
        system = (system + "\n\n" if system else "") + tool_instructions(
            tools, choice, parallel
        )
        schema = tool_schema(tools, choice, parallel)
    model = model_name(body.get("model", ""))

    with _slots:
        out, usage = call_claude(system, prompt, model, schema)

    message: dict[str, Any] = {
        "role": "assistant",
        "content": out if not schema else None,
    }
    finish = "stop"
    if schema:
        message["content"] = out.get("content") or None
        calls = out.get("tool_calls") or []
        if calls:
            message["tool_calls"] = [
                {
                    "id": f"call_{uuid.uuid4().hex[:24]}",
                    "type": "function",
                    "function": {
                        "name": c["name"],
                        "arguments": json.dumps(c["arguments"]),
                    },
                }
                for c in calls
            ]
            finish = "tool_calls"
    usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model", model),
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": usage,
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") == "/health":
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": {"message": "not found"}})

    def do_POST(self) -> None:  # noqa: N802
        if API_KEY and self.headers.get("authorization") != f"Bearer {API_KEY}":
            return self._send(401, {"error": {"message": "bad bridge key"}})
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self._send(404, {"error": {"message": "not found"}})
        try:
            body = json.loads(
                self.rfile.read(int(self.headers.get("content-length", 0)))
            )
            self._send(200, complete(body))
        except BridgeError as e:
            self._send(e.status, {"error": {"message": str(e), "type": "bridge_error"}})
        except Exception as e:  # noqa: BLE001
            self._send(500, {"error": {"message": f"{type(e).__name__}: {e}"}})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        print(f"{self.address_string()} {format % args}", flush=True)


if __name__ == "__main__":
    if not API_KEY:
        raise SystemExit("Set BRIDGE_API_KEY: the bridge spends your Claude allowance.")
    print(
        f"claude-bridge on http://{HOST}:{PORT} (concurrency {CONCURRENCY})", flush=True
    )
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
