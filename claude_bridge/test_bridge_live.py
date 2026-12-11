"""Live checks against a running bridge and real Claude. Skipped unless
BRIDGE_LIVE_URL and BRIDGE_API_KEY are set:
  BRIDGE_LIVE_URL=http://127.0.0.1:4010/v1 BRIDGE_API_KEY=... uv run pytest claude_bridge -q -s
"""

from __future__ import annotations

import os
import time

import pytest
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from auto_ontology.utils.llm_invoke import (
    StrictLLMOutputModel,
    _build_client,
    invoke_with_structured_output,
)

URL = os.environ.get("BRIDGE_LIVE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="BRIDGE_LIVE_URL not set")


def client(model: str):
    return _build_client(
        model=model,
        api_key=os.environ.get("BRIDGE_API_KEY", ""),
        base_url=URL,
        temperature=0.0,
        max_tokens=1024,
    )


class ColumnDescription(StrictLLMOutputModel):
    description: str
    is_identifier: bool


def test_structured_output_on_haiku():
    t = time.time()
    out = invoke_with_structured_output(
        client("openai/claude-haiku-5-5"),
        [
            SystemMessage("Describe the database column in one sentence."),
            HumanMessage(
                "Table block_entries, column list_type, values: block, allow. "
                "Rows with block stop a key; rows with allow exempt it."
            ),
        ],
        ColumnDescription,
    )
    print(f"\nstructured: {out!r} ({time.time() - t:.1f}s)")
    assert out is not None and out.description and out.is_identifier is False


def test_tool_loop_on_sonnet():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_sql",
                "description": "Run one read-only SQL query on Postgres and see the rows.",
                "parameters": {
                    "type": "object",
                    "properties": {"sql": {"type": "string"}},
                    "required": ["sql"],
                },
            },
        }
    ]
    llm = client("openai/claude-sonnet-5-5").bind_tools(tools)
    question = [
        SystemMessage(
            "Table block_entries(key text, list_type text, note text). "
            "list_type is 'block' or 'allow'. Use run_sql, then answer."
        ),
        HumanMessage("Which keys are blocked? Put each SQL clause on its own line."),
    ]
    t = time.time()
    first = llm.invoke(question)
    sql = first.tool_calls[0]["args"]["sql"]
    print(f"\nturn 1 ({time.time() - t:.1f}s) sql:\n{sql}")
    assert first.tool_calls[0]["name"] == "run_sql"
    assert "\n" in sql and "list_type" in sql and "'block'" in sql

    t = time.time()
    second = llm.invoke(
        [
            *question,
            first,
            ToolMessage(
                "key\n198.51.100.7\n203.0.113.9",
                tool_call_id=first.tool_calls[0]["id"],
            ),
        ]
    )
    print(f"turn 2 ({time.time() - t:.1f}s): {second.content!r}")
    assert not second.tool_calls
    assert "198.51.100.7" in second.content and "203.0.113.9" in second.content
