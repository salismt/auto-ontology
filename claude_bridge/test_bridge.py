"""Bridge contract tests: Auto Ontology's own LangChain client against the bridge,
with the Claude call stubbed. Run: uv run pytest claude_bridge -q"""

from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer

import pytest
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from auto_ontology.utils.llm_invoke import (
    StrictLLMOutputModel,
    _build_client,
    invoke_with_structured_output,
)
from claude_bridge import bridge

KEY = "test-key"
SQL = "SELECT id\nFROM orders\nWHERE status = 'open'\n  AND note = 'it''s \"quoted\"'"


class TermName(StrictLLMOutputModel):
    name: str
    synonyms: list[str]


@pytest.fixture
def server(monkeypatch):
    calls: list[dict] = []
    replies: list = []

    def fake(system, prompt, model, schema):
        calls.append(
            {"system": system, "prompt": prompt, "model": model, "schema": schema}
        )
        return replies.pop(0), {"prompt_tokens": 11, "completion_tokens": 7}

    monkeypatch.setattr(bridge, "call_claude", fake)
    monkeypatch.setattr(bridge, "API_KEY", KEY)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), bridge.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1", calls, replies
    srv.shutdown()


def client(url: str, key: str = KEY):
    return _build_client(
        model="openai/claude-sonnet-5-5",
        api_key=key,
        base_url=url,
        temperature=0.0,
        max_tokens=256,
    )


def test_structured_output_round_trip(server):
    url, calls, replies = server
    replies.append(
        {
            "content": "",
            "tool_calls": [
                {
                    "name": "TermName",
                    "arguments": {"name": "Block Entry", "synonyms": ["blocklist"]},
                }
            ],
        }
    )

    out = invoke_with_structured_output(
        client(url),
        [SystemMessage("Name the term."), HumanMessage("table orders")],
        TermName,
    )

    assert out == TermName(name="Block Entry", synonyms=["blocklist"])
    assert calls[0]["model"] == "claude-sonnet-5-5"
    assert calls[0]["schema"]["properties"]["tool_calls"]["minItems"] == 1
    assert "Name the term." in calls[0]["system"]
    variant = calls[0]["schema"]["properties"]["tool_calls"]["items"]["anyOf"][0]
    assert variant["properties"]["name"] == {"const": "TermName"}


def test_multi_turn_tools_keep_multiline_sql(server):
    url, calls, replies = server
    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_sql",
                "description": "Run SQL",
                "parameters": {
                    "type": "object",
                    "properties": {"sql": {"type": "string"}},
                    "required": ["sql"],
                },
            },
        }
    ]
    llm = client(url).bind_tools(tools)

    replies.append(
        {
            "content": "Checking.",
            "tool_calls": [{"name": "run_sql", "arguments": {"sql": SQL}}],
        }
    )
    first = llm.invoke([HumanMessage("which keys are blocked?")])
    assert first.tool_calls[0]["name"] == "run_sql"
    assert first.tool_calls[0]["args"]["sql"] == SQL

    replies.append({"content": "Two keys are blocked.", "tool_calls": []})
    second = llm.invoke(
        [
            HumanMessage("which keys are blocked?"),
            first,
            ToolMessage(
                "key\n198.51.100.7\n203.0.113.9", tool_call_id=first.tool_calls[0]["id"]
            ),
        ]
    )
    assert second.content == "Two keys are blocked." and not second.tool_calls
    prompt = calls[1]["prompt"]
    assert "<tool_result" in prompt and "198.51.100.7" in prompt
    assert json.dumps(SQL)[1:-1] in prompt  # the earlier call is replayed verbatim


def test_plain_chat_has_no_schema(server):
    url, calls, replies = server
    replies.append("Plain answer.")
    reply = client(url).invoke([HumanMessage("hello")])
    assert reply.content == "Plain answer." and calls[0]["schema"] is None


def test_wrong_key_is_rejected(server):
    url, _, _ = server
    with pytest.raises(Exception, match="401|bad bridge key"):
        client(url, key="wrong").invoke([HumanMessage("hi")])


def test_claude_errors_are_not_200(server, monkeypatch):
    url, _, _ = server

    def boom(*_a):
        raise bridge.BridgeError(429, "usage limit reached")

    monkeypatch.setattr(bridge, "call_claude", boom)
    with pytest.raises(Exception, match="429|usage limit"):
        client(url).invoke([HumanMessage("hi")])


def _tool(name):
    return {
        "type": "function",
        "function": {"name": name, "parameters": {"type": "object"}},
    }


def test_structured_output_requires_exactly_one_call():
    # One tool + parallel_tool_calls=false is LangChain's structured-output request
    # (Auto Ontology drops tool_choice for Claude). An empty list must be impossible,
    # or the parser returns None and the caller gets nothing.
    calls = bridge.tool_schema([_tool("Terms")], None, False)["properties"][
        "tool_calls"
    ]
    assert calls["minItems"] == 1 and calls["maxItems"] == 1


def test_missing_tool_choice_requires_a_call():
    # The ReAct loop sends several tools and no tool_choice, and gives up on text.
    calls = bridge.tool_schema([_tool("retrieve"), _tool("run_sql")])["properties"][
        "tool_calls"
    ]
    assert calls["minItems"] == 1


def test_auto_allows_a_text_answer():
    schema = bridge.tool_schema([_tool("retrieve"), _tool("run_sql")], "auto")
    assert "minItems" not in schema["properties"]["tool_calls"]


def test_forced_tool_narrows_the_schema():
    choice = {"type": "function", "function": {"name": "run_sql"}}
    calls = bridge.tool_schema([_tool("retrieve"), _tool("run_sql")], choice)[
        "properties"
    ]["tool_calls"]
    assert calls["minItems"] == 1
    assert [v["properties"]["name"]["const"] for v in calls["items"]["anyOf"]] == [
        "run_sql"
    ]
